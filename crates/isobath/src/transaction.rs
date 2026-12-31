//! Multi-file publication: staged data first, completion manifest last.
//! Consumers must require the manifest; a collection of output files alone is not a completed run.
use anyhow::{ensure, Context, Result};
use serde::Serialize;
use serde_json::{json, Value};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
static NEXT_RUN: std::sync::atomic::AtomicU64=std::sync::atomic::AtomicU64::new(0);
static ACTIVE_TX: OnceLock<Mutex<Option<(PathBuf, PathBuf)>>> = OnceLock::new();

fn active_tx() -> &'static Mutex<Option<(PathBuf, PathBuf)>> {
    ACTIVE_TX.get_or_init(|| Mutex::new(None))
}

/// Register a Ctrl-C / SIGTERM handler that cleans up any in-progress staging directory and
/// lock file before exiting with code 130 (interrupted), so users are never stranded with
/// stale lock files after aborting a run.
pub fn install_ctrlc_handler() {
    let _ = ctrlc::set_handler(|| {
        if let Ok(mut slot) = active_tx().lock() {
            if let Some((stage, lock)) = slot.take() {
                let _ = fs::remove_dir_all(&stage);
                let _ = fs::remove_file(&lock);
            }
        }
        eprintln!("\nInterrupted — cleaned up temporary files.");
        std::process::exit(130);
    });
}

fn now_ms() -> u128 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis() }
fn append(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_os_string(); name.push(suffix); PathBuf::from(name)
}
fn absolute_output(path: &Path) -> Result<PathBuf> {
    let name = path.file_name().context("output must name a file or prefix")?;
    ensure!(!name.is_empty(), "output must name a file or prefix");
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    fs::create_dir_all(parent).with_context(|| format!("create output parent {}",parent.display()))?;
    Ok(fs::canonicalize(parent)?.join(name))
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct Fingerprint {
    pub(crate) path: PathBuf,
    pub(crate) bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) blake3: Option<String>,
    pub(crate) modified_unix_ns: u128,
}

fn modified(meta: &fs::Metadata) -> u128 {
    meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0,|d|d.as_nanos())
}

pub(crate) fn fingerprint_metadata(path: &Path) -> Result<Fingerprint> {
    let meta = fs::metadata(path).with_context(|| format!("stat {}", path.display()))?;
    ensure!(meta.is_file(), "input/output must be a regular file: {}", path.display());
    Ok(Fingerprint { path: path.to_path_buf(), bytes: meta.len(), blake3: None, modified_unix_ns: modified(&meta) })
}

pub(crate) fn fingerprint(path: &Path) -> Result<Fingerprint> {
    let mut file = File::open(path).with_context(|| format!("open for BLAKE3 {}",path.display()))?;
    let before = file.metadata()?;
    ensure!(before.is_file(), "input/output must be a regular file: {}",path.display());
    let mut hasher = blake3::Hasher::new();
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 { break; }
        if n >= 256 * 1024 {
            hasher.update_rayon(&buffer[..n]);
        } else {
            hasher.update(&buffer[..n]);
        }
    }
    let after = file.metadata()?;
    ensure!(before.len()==after.len() && modified(&before)==modified(&after), "file changed while hashing: {}",path.display());
    Ok(Fingerprint { path:path.to_path_buf(),bytes:after.len(),blake3:Some(hasher.finalize().to_hex().to_string()),modified_unix_ns:modified(&after) })
}

fn write_json(path: &Path, value: &Value) -> Result<()> {
    let mut file=File::create(path)?;
    serde_json::to_writer_pretty(&mut file,value)?; file.write_all(b"\n")?; file.sync_all()?; Ok(())
}

fn leaf_files(path: &Path, files: &mut Vec<PathBuf>) -> Result<()> {
    ensure!(!path.is_symlink(), "staged output cannot be a symlink: {}",path.display());
    if path.is_dir() {
        for entry in fs::read_dir(path)? { leaf_files(&entry?.path(),files)?; }
    } else { ensure!(path.is_file(),"missing staged output {}",path.display()); files.push(path.to_path_buf()); }
    Ok(())
}

pub struct Transaction {
    primary: PathBuf,
    manifest: PathBuf,
    lock: PathBuf,
    stage: PathBuf,
    mappings: Vec<(PathBuf,PathBuf)>,
    prefix: bool,
    force: bool,
    started: u128,
    context: Value,
    inputs: Vec<Fingerprint>,
    checksum_inputs: bool,
    input_hash_seconds: f64,
    keep_stage: bool,
    journal: crate::recovery::Journal,
    _guard: crate::recovery::Guard,
}

impl Transaction {
    /// For prefixes, every file generated below the staged prefix is published with the same
    /// suffix; for explicit files, use stage_file for every output. Only this prefix is locked.
    pub fn new(primary: &Path, prefix: bool, force: bool, context: Value) -> Result<Self> {
        let primary=absolute_output(primary)?;
        let manifest=append(&primary,".manifest.json");
        let guard=crate::recovery::guard(&manifest)?;
        ensure!(force || !manifest.exists(), "completed run already exists: {}; use --force to replace it",manifest.display());
        if crate::recovery::try_cleanup_stale_computing_lock(&manifest) {
            tracing::warn!(manifest=%manifest.display(),"cleaned up stale lock from a previously interrupted run");
        }
        let run_id=format!("{}-{}-{}",std::process::id(),now_ms(),NEXT_RUN.fetch_add(1,std::sync::atomic::Ordering::Relaxed));
        let stage=primary.parent().unwrap().join(format!(".isobath-stage-{run_id}"));
        let lock=append(&manifest,".lock");
        let record=crate::recovery::LockRecord{version:2,run_id,primary:primary.clone(),manifest:manifest.clone(),stage:stage.clone(),prefix,owner:crate::recovery::Owner::current()?,outputs:Vec::new()};
        let journal=crate::recovery::Journal::new(record.clone())?;
        let mut lock_file=OpenOptions::new().write(true).create_new(true).open(&lock)
            .with_context(|| format!("acquire output lock {}; inspect an interrupted run with isobath recover --manifest {}",lock.display(),manifest.display()))?;
        serde_json::to_writer_pretty(&mut lock_file,&record)?;lock_file.write_all(b"\n")?;lock_file.sync_all()?;
        if let Err(error)=fs::create_dir(&stage) { let _=fs::remove_file(&lock); return Err(error.into()); }
        let mut tx=Self { primary,manifest,lock,stage,mappings:Vec::new(),prefix,force,started:now_ms(),context,inputs:Vec::new(),checksum_inputs:false,input_hash_seconds:0.0,keep_stage:false,journal,_guard:guard };
        tx.journal.save()?;crate::recovery::sync_parent(&tx.lock)?;
        if prefix { tx.mappings.push((tx.stage.join("result"),tx.primary.clone())); }
        if let Ok(mut slot) = active_tx().lock() {
            *slot = Some((tx.stage.clone(), tx.lock.clone()));
        }
        Ok(tx)
    }

    pub fn stage_prefix(&self) -> PathBuf { self.stage.join("result") }

    pub fn stage_file(&mut self, final_path: &Path) -> Result<PathBuf> {
        ensure!(!self.prefix,"cannot add explicit output to prefix transaction");
        let target=absolute_output(final_path)?;
        ensure!(target!=self.manifest && target!=self.lock,"output collides with reserved manifest/lock path: {}",target.display());
        ensure!(!target.is_dir(),"file output is an existing directory: {}",target.display());
        ensure!(self.mappings.iter().all(|(_,p)|p!=&target),"output paths must be distinct: {}",target.display());
        ensure!(self.force || !target.exists(),"output already exists: {}; use --force to replace it",target.display());
        let staged_suffix = {
            let lower = target
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            [
                ".loci.bin.zst",
                ".loci.bin.gz",
                ".loci.bin",
                ".bin.zst",
                ".bin.gz",
                ".jsonl.zst",
                ".jsonl.gz",
            ]
            .iter()
            .find(|&&sfx| lower.ends_with(sfx))
            .map(|sfx| sfx.trim_start_matches('.').to_string())
            .or_else(|| {
                target
                    .extension()
                    .and_then(|e| e.to_str())
                    .filter(|ext| !ext.is_empty() && ext.chars().all(|c| c.is_ascii_alphanumeric()))
                    .map(str::to_string)
            })
        };
        let staged = match staged_suffix {
            Some(ext) => self.stage.join(format!("file{}.{ext}", self.mappings.len())),
            None => self.stage.join(format!("file{}", self.mappings.len())),
        };
        self.mappings.push((staged.clone(),target.clone()));
        self.journal.lock.outputs.push((staged.clone(),target));
        crate::recovery::write_atomic(&self.lock,&self.journal.lock)?;self.journal.save()?;Ok(staged)
    }

    #[allow(dead_code)]
    pub fn record_inputs(&mut self, paths: &[PathBuf]) -> Result<()> {
        self.record_inputs_with_checksum(paths, false)
    }

    pub fn record_inputs_with_checksum(&mut self, paths: &[PathBuf], checksum: bool) -> Result<()> {
        use rayon::prelude::*;
        let start=Instant::now();
        self.checksum_inputs |= checksum;
        let paths:Vec<PathBuf>=paths.iter().map(|p|fs::canonicalize(p).with_context(||format!("input {}",p.display())))
            .collect::<Result<_>>()?;
        for path in &paths {
            ensure!(*path!=self.primary && *path!=self.manifest && self.mappings.iter().all(|(_,p)| p!=path),
                "input and output paths overlap: {}",path.display());
        }
        let fps: Vec<Fingerprint> = if checksum {
            if paths.len() > 1 {
                paths.par_iter().map(|p| fingerprint(p)).collect::<Result<_>>()?
            } else {
                paths.iter().map(|p| fingerprint(p)).collect::<Result<_>>()?
            }
        } else {
            paths.iter().map(|p| fingerprint_metadata(p)).collect::<Result<_>>()?
        };
        self.inputs.extend(fps);
        self.input_hash_seconds=start.elapsed().as_secs_f64();
        if checksum {
            tracing::debug!(seconds=self.input_hash_seconds,bytes=self.inputs.iter().map(|f|f.bytes).sum::<u64>(),
                "full input BLAKE3 pass completed before computation");
        }
        Ok(())
    }

    fn output_mappings(&self) -> Result<Vec<(PathBuf,PathBuf)>> {
        if !self.prefix { return Ok(self.mappings.clone()); }
        let mut files=Vec::new();
        for entry in fs::read_dir(&self.stage)? {
            let entry=entry?; let name=entry.file_name(); let name=name.to_str().context("non-UTF8 staged output name")?;
            if name=="journal.json" {continue}
            ensure!(name.starts_with("result."),"unexpected staged output {name}");
            files.push((entry.path(),append(&self.primary,&name["result".len()..])));
        }
        files.sort_by(|a,b|a.1.cmp(&b.1)); Ok(files)
    }

    pub fn execute(mut self, run: impl FnOnce()->Result<Value>) -> Result<()> {
        let start=Instant::now();
        let result=run().and_then(|summary| self.commit(summary,start.elapsed().as_secs_f64()));
        if let Err(error)=&result {
            let failure=append(&self.primary,&format!(".failed.{}.json",self.started));
            let _=write_json(&failure,&json!({"status":"failed","error":format!("{error:#}"),"started_unix_ms":self.started,
                "context":self.context,"staging_preserved":self.keep_stage,"staging_path":if self.keep_stage { Some(&self.stage) } else { None }}));
        }
        result
    }

    fn commit(&mut self, summary: Value, computation_seconds: f64) -> Result<()> {
        let publication=Instant::now();
        let verification=Instant::now();
        {
            use rayon::prelude::*;
            let verify_content = self.checksum_inputs;
            let check_one = |input: &Fingerprint| -> Result<()> {
                let meta=fs::metadata(&input.path)?;
                ensure!(meta.len()==input.bytes && modified(&meta)==input.modified_unix_ns,
                    "input changed during computation: {}",input.path.display());
                if verify_content {
                    let current=fingerprint(&input.path)?;
                    ensure!(current.bytes==input.bytes && current.blake3==input.blake3,
                        "input BLAKE3 changed during computation: {}",input.path.display());
                }
                Ok(())
            };
            if verify_content && self.inputs.len() > 1 {
                self.inputs.par_iter().try_for_each(check_one)?;
            } else {
                self.inputs.iter().try_for_each(check_one)?;
            }
        }
        let input_verification_seconds=verification.elapsed().as_secs_f64();
        let input_verification_bytes=self.inputs.iter().map(|f|f.bytes).sum::<u64>();
        if self.checksum_inputs {
            tracing::debug!(seconds=input_verification_seconds,bytes=input_verification_bytes,
                "fresh full input BLAKE3 pass matched before publication");
        }
        let mappings=self.output_mappings()?;
        ensure!(!mappings.is_empty(),"successful run produced no outputs");
        let mut obsolete=Vec::<PathBuf>::new();
        if self.force && self.prefix && self.manifest.is_file() {
            if let Ok(old)=serde_json::from_reader::<_,Value>(File::open(&self.manifest)?) {
                if let Some(outputs)=old.get("outputs").and_then(Value::as_array) {
                    let parent=self.primary.parent().unwrap();
                    let stem=format!("{}.",self.primary.file_name().unwrap().to_string_lossy());
                    for value in outputs {
                        let Some(path)=value.get("path").and_then(Value::as_str) else { continue };
                        let Ok(relative)=Path::new(path).strip_prefix(parent) else { continue };
                        let Some(std::path::Component::Normal(first))=relative.components().next() else { continue };
                        if !first.to_string_lossy().starts_with(&stem) { continue; }
                        let root=parent.join(first);
                        if root==self.manifest || root==self.lock || mappings.iter().any(|(_,p)|p==&root) || obsolete.contains(&root) { continue; }
                        ensure!(self.inputs.iter().all(|i|!i.path.starts_with(&root)),"retired output is also an input: {}",root.display());
                        if root.exists() || root.is_symlink() { obsolete.push(root); }
                    }
                }
            }
        }
        let mut outputs=Vec::new();
        for (source,target) in &mappings {
            ensure!(self.force || !target.exists(),"output already exists: {}; use --force to replace it",target.display());
            let mut files=Vec::new(); leaf_files(source,&mut files)?; files.sort();
            for file in files {
                File::open(&file)?.sync_all()?;
                let mut hash=fingerprint(&file)?;
                hash.path=if source.is_dir() { target.join(file.strip_prefix(source)?) } else { target.clone() };
                ensure!(self.inputs.iter().all(|i|i.path!=hash.path),"output would overwrite an input: {}",hash.path.display());
                outputs.push(hash);
            }
        }
        let binary_start=Instant::now();
        let exe_path=std::env::current_exe()?;
        let mut binary=fingerprint(&exe_path)?;
        binary.path=exe_path;
        let binary_hash_seconds=binary_start.elapsed().as_secs_f64();
        let new_manifest=self.stage.join("completion.json");
        let provenance_policy = if self.checksum_inputs {
            "full_input_blake3_before_computation_and_before_publication; full_output_blake3_before_publication"
        } else {
            "input_metadata_check_before_and_after_computation; full_output_blake3_before_publication"
        };
        let verification_status = if self.checksum_inputs { "matched" } else { "metadata_matched" };
        let mut completion=json!({"manifest_version":1,"status":"complete","transaction_run_id":self.journal.lock.run_id,"started_unix_ms":self.started,"completed_unix_ms":now_ms(),
            "isobath_version":env!("CARGO_PKG_VERSION"),"binary":binary,"context":self.context,"inputs":self.inputs,"outputs":outputs,"summary":summary,
            "provenance_policy":provenance_policy,
            "input_verification":{"status":verification_status,"bytes":input_verification_bytes},
            "timing_seconds":{"input_hash":self.input_hash_seconds,"input_verification":input_verification_seconds,"computation":computation_seconds,"binary_hash":binary_hash_seconds,"publication_preparation":publication.elapsed().as_secs_f64()}});
        write_json(&new_manifest,&completion)?;
        self.journal.prepare(&mappings,&obsolete,&completion)?;
        // Once publication starts, do not let Ctrl-C delete staging mid-rename; recovery owns it.
        if let Ok(mut slot) = active_tx().lock() { *slot = None; }
        self.keep_stage=true;
        let publication_result=(|| -> Result<()> {
            // The manifest is entry zero. Hide the old marker before replacing data.
            for i in 0..self.journal.entries.len() {
                let entry=self.journal.entries[i].clone();
                ensure!(crate::recovery::artifact(&entry.target)?==entry.old,"output changed before publication: {}",entry.target.display());
                if entry.old.is_some() {
                    self.journal.boundary(&format!("before_backup_{i}"))?;
                    ensure!(crate::recovery::artifact(&entry.target)?==entry.old,"old output changed before backup");
                    crate::recovery::rename_durable(&entry.target,&entry.backup)?;
                    self.journal.boundary(&format!("backed_up_{i}"))?;
                }
                if i>0 {if let Some(source)=&entry.staged {
                    self.journal.boundary(&format!("before_publish_{i}"))?;
                    ensure!(crate::recovery::artifact(source)?==entry.new,"staged output changed before publication");
                    crate::recovery::rename_durable(source,&entry.target)?;
                    self.journal.boundary(&format!("published_{i}"))?;
                }}
            }
            completion["completed_unix_ms"]=json!(now_ms());
            completion["timing_seconds"]["publication"]=json!(publication.elapsed().as_secs_f64());
            write_json(&new_manifest,&completion)?;
            self.journal.refresh_completion(&completion)?;
            crate::recovery::rename_durable(&new_manifest,&self.manifest)?;
            self.journal.boundary("new_manifest_published")?;
            Ok(())
        })();
        if let Err(error)=publication_result {
            match crate::recovery::rollback(&mut self.journal) {
                Ok("already_complete")=>anyhow::bail!("{error:#}; new completed outputs remain valid; recovery journal preserved in {}",self.stage.display()),
                Ok(_)=>self.keep_stage=false,
                Err(recovery_error)=>anyhow::bail!("{error:#}; rollback requires inspection: {recovery_error:#}; recovery files preserved in {}",self.stage.display()),
            }
            return Err(error);
        }
        self.keep_stage=false;
        tracing::info!(manifest=%self.manifest.display(),seconds=publication.elapsed().as_secs_f64(),"outputs published with completion manifest");
        Ok(())
    }
}

impl Drop for Transaction {
    fn drop(&mut self) {
        if let Ok(mut slot) = active_tx().lock() {
            if slot.as_ref().is_some_and(|(s, _)| s == &self.stage) {
                *slot = None;
            }
        }
        if !self.keep_stage {
            if let Err(error)=crate::recovery::cleanup_stage(&self.journal,&self.mappings) {
                tracing::warn!(stage=%self.stage.display(),error=%format!("{error:#}"),"staging cleanup preserved unexpected content; inspect with isobath recover");
                return;
            }
            // The stable OS guard is still held until this object is dropped.
            let _=fs::remove_file(&self.lock);let _=crate::recovery::sync_parent(&self.lock);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Fixture(PathBuf);
    impl Fixture {
        fn new()->Self {
            let p=Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cache/revision_r1/transaction_tests")
                .join(format!("{}-{}",std::process::id(),NEXT_RUN.fetch_add(1,std::sync::atomic::Ordering::Relaxed)));
            fs::create_dir_all(&p).unwrap(); Self(fs::canonicalize(p).unwrap())
        }
    }
    impl Drop for Fixture { fn drop(&mut self) { let _=fs::remove_dir_all(&self.0); } }

    #[test]
    fn computation_failure_cleans_stage_and_keeps_prior_complete_run() {
        let f=Fixture::new(); let output=f.0.join("result");
        let mut tx=Transaction::new(&output,false,false,json!({"argv":["test"]})).unwrap();
        let stage=tx.stage_file(&output).unwrap();
        tx.execute(||{fs::write(&stage,b"old")?;Ok(json!({"n":1}))}).unwrap();
        let original=fs::read(append(&output,".manifest.json")).unwrap();
        assert!(Transaction::new(&output,false,false,json!({})).is_err());
        let mut tx=Transaction::new(&output,false,true,json!({})).unwrap(); let stage=tx.stage_file(&output).unwrap();
        let staging_dir=tx.stage.clone();
        assert!(tx.execute(||{fs::write(&stage,b"new")?;anyhow::bail!("injected compute failure")}).is_err());
        assert_eq!(fs::read(&output).unwrap(),b"old");
        assert_eq!(fs::read(append(&output,".manifest.json")).unwrap(),original);
        assert!(!staging_dir.exists()); assert!(!append(&output,".manifest.json.lock").exists());
    }

    #[test]
    fn partial_publication_error_rolls_back_data_and_manifest() {
        let f=Fixture::new();let output=f.0.join("result");
        let mut tx=Transaction::new(&output,false,false,json!({})).unwrap();let stage=tx.stage_file(&output).unwrap();
        tx.execute(||{fs::write(&stage,b"old")?;Ok(json!({}))}).unwrap();
        let old_manifest=fs::read(append(&output,".manifest.json")).unwrap();
        let mut tx=Transaction::new(&output,false,true,json!({})).unwrap();
        let stage=tx.stage_file(&output).unwrap();let second_parent=f.0.join("secondary");
        let second=tx.stage_file(&second_parent.join("stats")).unwrap();
        assert!(tx.execute(||{
            fs::write(&stage,b"new")?;fs::write(&second,b"stats")?;
            fs::remove_dir(&second_parent)?;fs::write(&second_parent,b"not a directory")?;
            Ok(json!({}))
        }).is_err());
        assert_eq!(fs::read(&output).unwrap(),b"old");
        assert_eq!(fs::read(append(&output,".manifest.json")).unwrap(),old_manifest);
    }

    #[test]
    fn input_mutation_and_concurrent_prefix_ownership_are_rejected() {
        let f=Fixture::new();let output=f.0.join("result");let input=f.0.join("input");fs::write(&input,b"abc").unwrap();
        let mut tx=Transaction::new(&output,true,false,json!({})).unwrap();tx.record_inputs(std::slice::from_ref(&input)).unwrap();
        assert!(Transaction::new(&output,true,true,json!({})).is_err());
        let stage=append(&tx.stage_prefix(),".gtf");
        assert!(tx.execute(||{fs::write(&stage,b"output")?;fs::write(&input,b"changed input")?;Ok(json!({}))}).is_err());
        assert!(!append(&output,".gtf").exists()); assert!(!append(&output,".manifest.json").exists());
    }

    #[test]
    fn same_size_input_mutation_with_preserved_mtime_keeps_prior_run() {
        let f=Fixture::new();let output=f.0.join("result");let input=f.0.join("input");
        fs::write(&input,b"abc").unwrap();
        let original_meta=fs::metadata(&input).unwrap();
        let mut tx=Transaction::new(&output,false,false,json!({})).unwrap();
        let stage=tx.stage_file(&output).unwrap();tx.record_inputs_with_checksum(std::slice::from_ref(&input),true).unwrap();
        tx.execute(||{fs::write(&stage,b"old")?;Ok(json!({}))}).unwrap();
        let old_manifest=fs::read(append(&output,".manifest.json")).unwrap();
        let manifest:Value=serde_json::from_slice(&old_manifest).unwrap();
        assert_eq!(manifest["input_verification"],json!({"status":"matched","bytes":3}));
        assert!(manifest["timing_seconds"]["input_verification"].as_f64().unwrap()>=0.0);

        let mut tx=Transaction::new(&output,false,true,json!({})).unwrap();
        let stage=tx.stage_file(&output).unwrap();tx.record_inputs_with_checksum(std::slice::from_ref(&input),true).unwrap();
        let staging_dir=tx.stage.clone();
        let error=tx.execute(||{
            fs::write(&stage,b"new")?;fs::write(&input,b"xyz")?;
            File::options().write(true).open(&input)?.set_times(
                fs::FileTimes::new().set_modified(original_meta.modified()?))?;
            let current=fs::metadata(&input)?;
            assert_eq!(current.len(),original_meta.len());
            assert_eq!(modified(&current),modified(&original_meta));
            Ok(json!({}))
        }).unwrap_err();
        assert!(error.to_string().contains("input BLAKE3 changed"),"{error:#}");
        assert_eq!(fs::read(&output).unwrap(),b"old");
        assert_eq!(fs::read(append(&output,".manifest.json")).unwrap(),old_manifest);
        assert!(!staging_dir.exists());assert!(!append(&output,".manifest.json.lock").exists());
    }

    #[test]
    fn stage_file_preserves_gzip_and_binary_zstd_extensions() {
        let f=Fixture::new();
        let output=f.0.join("sample.loci.jsonl.gz");
        let mut tx=Transaction::new(&output,false,false,json!({})).unwrap();
        let stage=tx.stage_file(&output).unwrap();
        assert_eq!(stage.extension().and_then(|e| e.to_str()), Some("gz"));
        tx.execute(|| {
            let mut w = crate::validation::create_loci_writer(&stage)?;
            w.write_all(b"{\"ok\":true}\n")?;
            w.finish()?;
            Ok(json!({}))
        }).unwrap();
        let bytes = fs::read(&output).unwrap();
        assert!(bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b, "published .gz must carry gzip magic bytes");

        let zst_out = f.0.join("sample.loci.bin.zst");
        let mut tx2 = Transaction::new(&zst_out, false, false, json!({})).unwrap();
        let zst_stage = tx2.stage_file(&zst_out).unwrap();
        assert!(crate::validation::is_binary_loci_path(&zst_stage), "staged path must preserve .loci.bin.zst: {}", zst_stage.display());
        tx2.execute(|| {
            let w = crate::validation::create_loci_writer(&zst_stage)?;
            w.finish()?;
            Ok(json!({}))
        }).unwrap();
        let zbytes = fs::read(&zst_out).unwrap();
        assert!(zbytes.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]), "published .zst must carry zstd magic bytes");
        let reader = crate::validation::LociRecordReader::open(&zst_out).unwrap();
        assert!(reader.is_binary(), "published .loci.bin.zst must decode as ISOBATH_BIN1");
    }

    #[test]
    fn full_blake3_and_input_output_alias_guard() {
        let f=Fixture::new();let input=f.0.join("input");fs::write(&input,b"abc").unwrap();
        assert_eq!(fingerprint(&input).unwrap().blake3.as_deref(),Some("6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"));
        let mut tx=Transaction::new(&input,false,true,json!({})).unwrap();
        tx.stage_file(&input).unwrap(); assert!(tx.record_inputs(&[input]).is_err());
    }
}
