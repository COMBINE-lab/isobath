//! Cross-platform Unix transaction inspection and rollback. Recovery never publishes a new fit.
use anyhow::{ensure,Context,Result};
use clap::{Args as ClapArgs,ValueEnum};
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use std::fs::{self,File,OpenOptions};
use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{MetadataExt,OpenOptionsExt};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path,PathBuf};

#[derive(Clone,Copy,Debug,PartialEq,Eq,ValueEnum)]
pub enum Action { Inspect,Rollback }
#[derive(ClapArgs,Debug)]
pub struct Args {
    /// Completion-manifest path of the interrupted transaction.
    #[arg(long)] pub manifest:PathBuf,
    /// Read-only inspection is the default; rollback requires the exact reported run ID.
    #[arg(long,value_enum,default_value="inspect")] pub action:Action,
    #[arg(long)] pub run_id:Option<String>,
    /// Attest that an owner on an unverifiable/remote host has stopped. Cannot override a live local owner.
    #[arg(long,default_value_t=false)] pub owner_stopped:bool,
}
impl Args {
    pub fn validate(&self)->Result<()> {
        ensure!(self.action!=Action::Rollback || self.run_id.is_some(),"rollback requires --run-id from inspection");
        if let Some(id)=&self.run_id {ensure!(!id.is_empty() && id.bytes().all(|c|c.is_ascii_alphanumeric() || c==b'-' || c==b'_'),"run ID must contain only letters, digits, hyphens or underscores");}
        ensure!(!self.owner_stopped || self.action==Action::Rollback,"--owner-stopped applies only to explicit rollback");Ok(())
    }
}
pub(crate) fn append(p:&Path,s:&str)->PathBuf {let mut x=p.as_os_str().to_os_string();x.push(s);PathBuf::from(x)}
pub(crate) fn sync_parent(p:&Path)->Result<()> {File::open(p.parent().context("path has no parent")?)?.sync_all()?;Ok(())}
pub(crate) fn write_atomic(p:&Path,v:&impl Serialize)->Result<()> {
    ensure!(!p.is_symlink(),"refuse to replace a symlink journal/lock: {}",p.display());
    let nonce=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
    let next=append(p,&format!(".next-{}-{nonce}",std::process::id()));
    let mut f=OpenOptions::new().write(true).create_new(true).open(&next).with_context(||format!("create journal update {}; preserve any unexpected existing update",next.display()))?;
    serde_json::to_writer_pretty(&mut f,v)?;f.write_all(b"\n")?;f.sync_all()?;
    fs::rename(&next,p)?;sync_parent(p)
}
/// The stable guard inode is retained. Unlinking an advisory-lock file can split
/// ownership between old and new inodes. The kernel releases this lock on SIGKILL.
pub(crate) struct Guard(File);
unsafe extern "C" {fn flock(fd:i32,operation:i32)->i32;}
impl Drop for Guard {fn drop(&mut self){
    // Explicit unlock also releases a briefly inherited descriptor in a concurrent
    // fork; close alone would retain the lock until that child reaches exec.
    let _=unsafe{flock(self.0.as_raw_fd(),8)};
}}
pub(crate) fn guard(manifest:&Path)->Result<Guard> {
    let p=append(manifest,".guard");
    #[cfg(target_os = "macos")]
    const O_NOFOLLOW: i32 = 0x0100;
    #[cfg(not(target_os = "macos"))]
    const O_NOFOLLOW: i32 = 0x20000;
    let f=OpenOptions::new().read(true).write(true).create(true).custom_flags(O_NOFOLLOW).open(&p)
        .with_context(||format!("open transaction guard {} (symlinks are forbidden)",p.display()))?;
    // LOCK_EX (2) | LOCK_NB (4) on both Linux and macOS.
    if unsafe{flock(f.as_raw_fd(),2|4)}!=0 {return Err(std::io::Error::last_os_error()).context("another transaction or recovery owns this output guard");}
    Ok(Guard(f))
}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq,Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Owner {pub host:String,pub boot:String,pub pid:u32,pub start_ticks:String}
#[cfg(target_os = "linux")]
fn read_trim(p:&str)->Result<String>{Ok(fs::read_to_string(p)?.trim().to_string())}
#[cfg(target_os = "linux")]
fn process_start(pid:u32)->Result<String>{
    let s=fs::read_to_string(format!("/proc/{pid}/stat"))?;
    Ok(s.rsplit_once(") ").context("malformed process stat")?.1.split_whitespace().nth(19).context("missing process start token")?.to_string())
}
impl Owner {
    #[cfg(target_os = "linux")]
    pub(crate) fn current()->Result<Self>{Ok(Self{host:read_trim("/proc/sys/kernel/hostname")?,boot:read_trim("/proc/sys/kernel/random/boot_id")?,pid:std::process::id(),start_ticks:process_start(std::process::id())?})}
    #[cfg(not(target_os = "linux"))]
    pub(crate) fn current()->Result<Self>{
        let host = std::env::var("HOSTNAME").unwrap_or_else(|_| "localhost".into());
        Ok(Self{host,boot:"non-linux".into(),pid:std::process::id(),start_ticks:"0".into()})
    }
    #[cfg(target_os = "linux")]
    pub(crate) fn status(&self)->&'static str {
        let Ok(current)=Self::current() else{return "unknown"};
        if self.host!=current.host{return "unknown"}
        if self.boot!=current.boot{return "stopped"}
        match process_start(self.pid) {Ok(s) if s==self.start_ticks=>"active",Ok(_)=>"stopped",Err(_) if !Path::new(&format!("/proc/{}",self.pid)).exists()=>"stopped",Err(_)=>"unknown"}
    }
    #[cfg(not(target_os = "linux"))]
    pub(crate) fn status(&self)->&'static str {
        let Ok(current)=Self::current() else{return "unknown"};
        if self.host!=current.host{return "unknown"}
        unsafe extern "C" { fn kill(pid: i32, sig: i32) -> i32; }
        let alive = unsafe { kill(self.pid as i32, 0) } == 0;
        if alive { "active" } else { "stopped" }
    }
}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq,Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct LockRecord {
    pub version:u32,pub run_id:String,pub primary:PathBuf,pub manifest:PathBuf,pub stage:PathBuf,
    pub prefix:bool,pub owner:Owner,pub outputs:Vec<(PathBuf,PathBuf)>,
}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq,Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Leaf {pub relative:PathBuf,pub bytes:u64,pub blake3:String}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq,Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Artifact {pub directory:bool,pub directories:Vec<PathBuf>,pub files:Vec<Leaf>}
pub(crate) fn artifact(path:&Path)->Result<Option<Artifact>> {
    let meta=match fs::symlink_metadata(path){Ok(m)=>m,Err(e) if e.kind()==std::io::ErrorKind::NotFound=>return Ok(None),Err(e)=>return Err(e).with_context(||format!("inspect {}",path.display()))};
    ensure!(!meta.file_type().is_symlink(),"unrecognized symlink {}; preserve it",path.display());
    fn visit(root:&Path,p:&Path,out:&mut Artifact)->Result<()> {
        let m=fs::symlink_metadata(p)?;ensure!(!m.file_type().is_symlink(),"unrecognized symlink {}",p.display());
        if m.is_dir(){out.directories.push(p.strip_prefix(root)?.to_path_buf());for child in fs::read_dir(p)?{visit(root,&child?.path(),out)?;}}
        else {ensure!(m.is_file(),"unrecognized special file {}",p.display());let f=crate::transaction::fingerprint(p)?;out.files.push(Leaf{relative:p.strip_prefix(root)?.to_path_buf(),bytes:f.bytes,blake3:f.blake3.unwrap_or_default()});}
        Ok(())
    }
    let mut out=Artifact{directory:meta.is_dir(),directories:Vec::new(),files:Vec::new()};visit(path,path,&mut out)?;
    out.directories.sort();out.files.sort_by(|a,b|a.relative.cmp(&b.relative));Ok(Some(out))
}
pub(crate) fn rename_durable(from:&Path,to:&Path)->Result<()> {
    ensure!(!to.exists() && !to.is_symlink(),"refuse to overwrite unexpected recovery destination {}",to.display());
    #[cfg(target_os = "linux")]
    {
        let source=std::ffi::CString::new(from.as_os_str().as_bytes())?;let target=std::ffi::CString::new(to.as_os_str().as_bytes())?;
        unsafe extern "C" {fn renameat2(from_fd:i32,from:*const std::ffi::c_char,to_fd:i32,to:*const std::ffi::c_char,flags:u32)->i32;}
        if unsafe{renameat2(-100,source.as_ptr(),-100,target.as_ptr(),1)}!=0 {
            return Err(std::io::Error::last_os_error()).with_context(||format!("rename without replacement {} to {}",from.display(),to.display()));
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        fs::rename(from, to).with_context(||format!("rename {} to {}",from.display(),to.display()))?;
    }
    sync_parent(from)?;sync_parent(to)
}
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Entry {pub target:PathBuf,pub staged:Option<PathBuf>,pub backup:PathBuf,pub quarantine:PathBuf,pub old:Option<Artifact>,pub new:Option<Artifact>}
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Journal {
    pub version:u32,pub lock:LockRecord,pub phase:String,pub sequence:u64,
    pub manifest_before:Option<Artifact>,pub entries:Vec<Entry>,pub new_completion:Option<Value>,pub old_completion:Option<Value>,
}
impl Journal {
    pub(crate) fn new(lock:LockRecord)->Result<Self>{let before=artifact(&lock.manifest)?;Ok(Self{version:1,lock,phase:"computing".into(),sequence:0,manifest_before:before,entries:Vec::new(),new_completion:None,old_completion:None})}
    pub(crate) fn path(&self)->PathBuf {self.lock.stage.join("journal.json")}
    pub(crate) fn save(&self)->Result<()>{write_atomic(&self.path(),self)}
    pub(crate) fn boundary(&mut self,name:&str)->Result<()> {self.phase=name.into();self.sequence+=1;self.save()?;fault(name);Ok(())}
    pub(crate) fn prepare(&mut self,mappings:&[(PathBuf,PathBuf)],retired:&[PathBuf],completion:&Value)->Result<()> {
        let mut prepared=self.clone();prepared.prepare_inner(mappings,retired,completion)?;*self=prepared;Ok(())
    }
    fn prepare_inner(&mut self,mappings:&[(PathBuf,PathBuf)],retired:&[PathBuf],completion:&Value)->Result<()> {
        let backup=self.lock.stage.join("backup");let quarantine=self.lock.stage.join("quarantine");
        fs::create_dir(&backup)?;fs::create_dir(&quarantine)?;sync_parent(&backup)?;
        let mut plans=vec![(Some(self.lock.stage.join("completion.json")),self.lock.manifest.clone())];
        plans.extend(mappings.iter().map(|(s,t)|(Some(s.clone()),t.clone())));plans.extend(retired.iter().map(|t|(None,t.clone())));
        let device=fs::metadata(&self.lock.stage)?.dev();
        let mut seen=std::collections::HashSet::new();
        for (i,(staged,target)) in plans.into_iter().enumerate(){
            ensure!(seen.insert(target.clone()),"duplicate transaction target {}",target.display());
            ensure!(fs::canonicalize(target.parent().context("target parent")?)?==target.parent().unwrap(),"output parent changed or contains a symlink: {}",target.display());
            ensure!(fs::metadata(target.parent().unwrap())?.dev()==device,"crash-safe publication requires outputs on the staging filesystem; place {} beside the main output",target.display());
            let old=artifact(&target)?;
            if let Some(a)=&old {
                for leaf in &a.files {let p=if leaf.relative.as_os_str().is_empty(){target.clone()}else{target.join(&leaf.relative)};File::open(p)?.sync_all()?;}
                for dir in a.directories.iter().rev(){let p=if dir.as_os_str().is_empty(){target.clone()}else{target.join(dir)};File::open(p)?.sync_all()?;}
                sync_parent(&target)?;
            }
            self.entries.push(Entry{old,new:match &staged{Some(p)=>artifact(p)?,None=>None},target,staged,backup:backup.join(i.to_string()),quarantine:quarantine.join(i.to_string())});
        }
        self.new_completion=Some(completion.clone());
        self.old_completion=if self.manifest_before.is_some(){Some(serde_json::from_reader(File::open(&self.lock.manifest)?).context("previous completion manifest is invalid")?)}else{None};
        if let Some(old)=&self.old_completion {verify_completion(old)?;}
        ensure!(self.entries[0].old==self.manifest_before,"previous completion manifest changed during computation");
        self.boundary("prepared")
    }
    pub(crate) fn refresh_completion(&mut self,completion:&Value)->Result<()> {
        self.new_completion=Some(completion.clone());self.entries[0].new=artifact(&self.lock.stage.join("completion.json"))?;self.boundary("new_manifest_ready")
    }
}
#[cfg(not(test))] pub(crate) fn fault(_name:&str){}
#[cfg(test)] pub(crate) fn fault(name:&str){
    if std::env::var("ISOBATH_TEST_KILL_BOUNDARY").ok().as_deref()==Some(name){
        if let Ok(path)=std::env::var("ISOBATH_TEST_READY"){fs::write(path,name).unwrap();loop{std::thread::sleep(std::time::Duration::from_millis(10));}}
    }
}
fn verify_completion(v:&Value)->Result<()> {
    ensure!(v["status"]=="complete","completion marker does not declare complete");
    let outputs=v["outputs"].as_array().context("completion outputs missing")?;ensure!(!outputs.is_empty(),"empty completed output inventory");
    let mut paths=std::collections::HashSet::new();
    for f in outputs {let p=Path::new(f["path"].as_str().context("invalid completion path")?);ensure!(paths.insert(p.to_path_buf()),"duplicate completion output");
        let a=artifact(p)?.context("completed output missing")?;ensure!(!a.directory && a.files.len()==1 && Some(a.files[0].bytes)==f["bytes"].as_u64() && Some(a.files[0].blake3.as_str())==f["blake3"].as_str(),"completed output content changed: {}",p.display());}
    Ok(())
}
fn valid_path(p:&Path)->bool {p.is_absolute() && p.components().all(|x|!matches!(x,std::path::Component::ParentDir|std::path::Component::CurDir))}
fn validate(j:&Journal,lock:&LockRecord,manifest:&Path)->Result<()> {
    ensure!(j.version==1 && lock.version==2 && j.lock.version==2,"unsupported recovery journal/lock version");
    ensure!(j.lock.run_id==lock.run_id && j.lock.owner==lock.owner && j.lock.stage==lock.stage && j.lock.primary==lock.primary && j.lock.prefix==lock.prefix && &j.lock.manifest==manifest && &lock.manifest==manifest,"journal/lock identity mismatch");
    ensure!(lock.run_id.bytes().all(|b|b.is_ascii_alphanumeric()||b==b'-'||b==b'_'),"invalid run ID");
    ensure!(manifest==append(&lock.primary,".manifest.json"),"manifest does not belong to primary output");
    ensure!(valid_path(&lock.primary) && valid_path(&lock.stage) && lock.stage.parent()==lock.primary.parent() && lock.stage.file_name().unwrap().to_string_lossy()==format!(".isobath-stage-{}",lock.run_id),"invalid stage path");
    ensure!(fs::canonicalize(&lock.stage)?==lock.stage,"stage path resolves through a symlink");
    ensure!(!j.path().is_symlink(),"journal is a symlink; preserve it");
    let mut targets=std::collections::HashSet::new();
    for (i,e) in j.entries.iter().enumerate(){
        ensure!(valid_path(&e.target) && targets.insert(e.target.clone()),"invalid/duplicate journal target");
        ensure!(e.backup==lock.stage.join("backup").join(i.to_string()) && e.quarantine==lock.stage.join("quarantine").join(i.to_string()),"invalid recovery backup/quarantine path");
        ensure!(fs::canonicalize(e.target.parent().unwrap())?==e.target.parent().unwrap(),"target parent changed or resolves through a symlink");
        if i==0 {ensure!(&e.target==manifest && e.staged==Some(lock.stage.join("completion.json")),"invalid manifest entry");}
        else if lock.prefix {
            let stem=format!("{}.",lock.primary.file_name().unwrap().to_string_lossy());
            ensure!(e.target.parent()==lock.primary.parent() && e.target.file_name().unwrap().to_string_lossy().starts_with(&stem) && e.target!=append(manifest,".lock") && e.target!=append(manifest,".guard"),"journal output escapes prefix");
            if let Some(s)=&e.staged {let name=e.target.file_name().unwrap().to_string_lossy();let suffix=&name[stem.len()-1..];ensure!(*s==lock.stage.join(format!("result{suffix}")),"invalid staged prefix output");}
        } else {ensure!(lock.outputs.iter().any(|(s,t)| t==&e.target && e.staged.as_ref()==Some(s)),"undeclared explicit output");}
        for a in [&e.old,&e.new].into_iter().flatten(){
            for p in a.directories.iter().chain(a.files.iter().map(|f|&f.relative)){ensure!(!p.is_absolute() && p.components().all(|x|matches!(x,std::path::Component::Normal(_))),"invalid artifact relative path");}
        }
    }
    for p in [lock.stage.join("backup"),lock.stage.join("quarantine")] {if p.exists() || p.is_symlink(){ensure!(fs::canonicalize(&p)?==p,"recovery directory is a symlink");}}
    Ok(())
}
/// Check container inventories too: an unrecorded child must not disappear in
/// recursive cleanup. Interrupted journal-write drafts are retained, never deleted.
fn stage_inventory(j:&Journal)->Result<()> {
    let mut allowed=std::collections::HashSet::from(["journal.json".to_string(),"backup".to_string(),"quarantine".to_string()]);
    for e in &j.entries {if let Some(p)=&e.staged{allowed.insert(p.file_name().unwrap().to_string_lossy().into_owned());}}
    for child in fs::read_dir(&j.lock.stage)? {let p=child?.path();let name=p.file_name().unwrap().to_string_lossy();
        ensure!(allowed.contains(name.as_ref()) || name.starts_with("journal.json.next-"),"unrecognized stage child {}; preserve it",p.display());}
    for container in ["backup","quarantine"] {let p=j.lock.stage.join(container);if p.exists(){
        for child in fs::read_dir(&p)? {let path=child?.path();ensure!((0..j.entries.len()).any(|i|path.file_name().unwrap()==i.to_string().as_str()),"unrecognized recovery container child {}; preserve it",path.display());}
    }}Ok(())
}
/// Remove only an exact recorded inventory, never recursively erase arbitrary
/// children. An unexpected new child makes remove_dir fail and remains intact.
pub(crate) fn remove_artifact(path:&Path,expected:&Artifact)->Result<()> {
    ensure!(artifact(path)?.as_ref()==Some(expected),"cleanup content changed: {}; preserve it",path.display());
    for leaf in &expected.files {let p=if leaf.relative.as_os_str().is_empty(){path.to_path_buf()}else{path.join(&leaf.relative)};
        let current=crate::transaction::fingerprint(&p)?;ensure!(current.blake3.as_deref()==Some(leaf.blake3.as_str()) && current.bytes==leaf.bytes,"cleanup file changed");fs::remove_file(&p)?;sync_parent(&p)?;}
    let mut dirs=expected.directories.clone();dirs.sort_by_key(|p|std::cmp::Reverse(p.components().count()));
    for dir in dirs {let p=if dir.as_os_str().is_empty(){path.to_path_buf()}else{path.join(dir)};fs::remove_dir(&p)?;sync_parent(&p)?;}Ok(())
}
/// Normal completion/error cleanup. Recovery itself retains its entire stage.
pub(crate) fn cleanup_stage(j:&Journal,explicit:&[(PathBuf,PathBuf)])->Result<()> {
    let mut recognized=Vec::<(PathBuf,Artifact)>::new();
    if !j.entries.is_empty(){
        stage_inventory(j)?;
        for e in &j.entries {
            for (p,expected) in [(Some(&e.backup),&e.old),(Some(&e.quarantine),&e.new),(e.staged.as_ref(),&e.new)] {
                if let Some(p)=p {if let Some(actual)=artifact(p)?{ensure!(expected.as_ref()==Some(&actual),"unknown stage content {}; preserve it",p.display());recognized.push((p.clone(),actual));}}
            }
        }
    } else {
        for child in fs::read_dir(&j.lock.stage)? {let p=child?.path();let name=p.file_name().unwrap().to_string_lossy();
            if name=="journal.json" {continue}
            if name=="completion.json" {recognized.push((p.clone(),artifact(&p)?.context("completion disappeared")?));continue}
            if name=="backup" || name=="quarantine" {ensure!(p.is_dir() && fs::read_dir(&p)?.next().is_none(),"unplanned backup/quarantine content");continue}
            let declared=if j.lock.prefix{name.starts_with("result.")}else{explicit.iter().any(|(s,_)|s==&p)};
            ensure!(declared,"unrecognized staged file {}; preserve it",p.display());recognized.push((p.clone(),artifact(&p)?.context("stage disappeared")?));
        }
    }
    let journal=j.path();
    // write_atomic uses this exact serialization and trailing newline. Comparing
    // parsed floats can reject our own unchanged journal after a one-ULP parse
    // difference; compare bytes to preserve stricter tamper detection instead.
    let mut expected_journal=serde_json::to_vec_pretty(j)?;expected_journal.push(b'\n');
    ensure!(fs::read(&journal)?==expected_journal,"journal changed; preserve stage");
    let journal_artifact=artifact(&journal)?.context("journal missing")?;
    for (p,a) in recognized {remove_artifact(&p,&a)?;}
    for name in ["backup","quarantine"] {let p=j.lock.stage.join(name);if p.exists(){fs::remove_dir(&p)?;}}
    let remaining=fs::read_dir(&j.lock.stage)?.map(|p|p.map(|p|p.path())).collect::<std::io::Result<Vec<_>>>()?;
    ensure!(remaining==vec![journal.clone()],"unrecognized stage contents remain; keep journal for inspection");
    remove_artifact(&journal,&journal_artifact)?;fs::remove_dir(&j.lock.stage)?;sync_parent(&j.lock.stage)
}
fn classified(observed:&Option<Artifact>,old:&Option<Artifact>,new:&Option<Artifact>)->&'static str {
    if observed.is_none(){"missing"}else if observed==old{"old"}else if observed==new{"new"}else{"unknown"}
}
fn states(j:&Journal)->Result<Vec<Value>> {
    j.entries.iter().map(|e|Ok(json!({"path":e.target,"target":classified(&artifact(&e.target)?,&e.old,&e.new),
        "backup":classified(&artifact(&e.backup)?,&e.old,&None),"quarantine":classified(&artifact(&e.quarantine)?,&None,&e.new),
        "staged":match &e.staged {Some(p)=>classified(&artifact(p)?,&None,&e.new),None=>"not_planned"}}))).collect()
}
fn expected_old(j:&Journal)->Result<bool>{for e in &j.entries {if artifact(&e.target)?!=e.old{return Ok(false)}}Ok(true)}
fn expected_new(j:&Journal)->Result<bool>{for e in &j.entries {if artifact(&e.target)?!=e.new{return Ok(false)}}Ok(true)}
/// Used under the stable guard by both handled-error rollback and explicit recovery.
pub(crate) fn rollback(j:&mut Journal)->Result<&'static str> {
    if j.entries.is_empty(){ensure!(artifact(&j.lock.manifest)?==j.manifest_before,"previous manifest changed; preserve interrupted stage");if j.manifest_before.is_some(){verify_completion(&serde_json::from_reader(File::open(&j.lock.manifest)?)?)?;}j.boundary("aborted_before_publication")?;return Ok("aborted_before_publication")}
    let m=artifact(&j.lock.manifest)?;
    if m.is_some() && m==j.entries[0].new {
        ensure!(expected_new(j)?,"new completion marker exists but its planned output inventory changed; preserve all files");
        verify_completion(j.new_completion.as_ref().context("new completion absent")?)?;
        j.boundary("already_complete")?;return Ok("already_complete")
    }
    stage_inventory(j)?;
    if let Some(old)=&j.old_completion {
        let untouched:Vec<Value>=old["outputs"].as_array().context("old output inventory absent")?.iter().filter(|f| {
            let p=Path::new(f["path"].as_str().unwrap_or(""));!j.entries.iter().skip(1).any(|e|p==e.target || e.old.as_ref().is_some_and(|a|a.directory) && p.starts_with(&e.target))
        }).cloned().collect();
        if !untouched.is_empty(){verify_completion(&json!({"status":"complete","outputs":untouched}))?;}
    }
    let old_intact=expected_old(j)?;
    ensure!(m.is_none() || old_intact,"unexpected or premature completion marker; preserve it");
    // Complete preflight before any recovery mutation. Unknown content is never deleted.
    for e in &j.entries {
        let t=artifact(&e.target)?;let b=artifact(&e.backup)?;let q=artifact(&e.quarantine)?;
        ensure!(t.is_none() || t==e.old || t==e.new,"unknown target content {}; preserve it",e.target.display());
        ensure!(b.is_none() || b==e.old,"unknown backup content {}; preserve it",e.backup.display());
        ensure!(q.is_none() || q==e.new,"unknown quarantine content {}; preserve it",e.quarantine.display());
        if let Some(s)=&e.staged {let a=artifact(s)?;ensure!(a.is_none() || a==e.new,"unknown staged content {}; preserve it",s.display());}
        ensure!(e.old.is_none() || t==e.old || b==e.old,"missing old backup for {}",e.target.display());
        ensure!(!(t.is_some() && t==e.new && t!=e.old && q.is_some()),"both new target and quarantine exist; preserve both");
    }
    if old_intact {if let Some(v)=&j.old_completion{verify_completion(v)?;}j.boundary("rollback_complete")?;return Ok("rolled_back")}
    for i in (1..j.entries.len()).chain(std::iter::once(0)) {
        if i==0 {
            for e in j.entries.iter().skip(1){ensure!(artifact(&e.target)?==e.old,"old data changed before restoring its completion marker");}
            if let Some(old)=&j.old_completion{verify_completion(old)?;}
        }
        let e=j.entries[i].clone();let t=artifact(&e.target)?;
        if t==e.old {continue}
        if t.is_some(){ensure!(t==e.new,"target changed during recovery");j.boundary(&format!("before_quarantine_{i}"))?;ensure!(artifact(&e.target)?==e.new,"target changed before quarantine");rename_durable(&e.target,&e.quarantine)?;j.boundary(&format!("quarantined_{i}"))?;}
        if e.old.is_some(){ensure!(artifact(&e.backup)?==e.old,"backup changed during recovery");j.boundary(&format!("before_restore_{i}"))?;ensure!(artifact(&e.backup)?==e.old,"backup changed before restoration");rename_durable(&e.backup,&e.target)?;j.boundary(&format!("restored_{i}"))?;}
    }
    ensure!(expected_old(j)?,"restored inventory failed verification");if let Some(old)=&j.old_completion{verify_completion(old)?;}
    j.boundary("rollback_complete")?;Ok("rolled_back")
}
fn canonical_manifest(p:&Path)->Result<PathBuf>{let name=p.file_name().context("manifest must name a file")?;let parent=p.parent().filter(|x|!x.as_os_str().is_empty()).unwrap_or(Path::new("."));Ok(fs::canonicalize(parent)?.join(name))}
fn read_lock(manifest:&Path)->Result<LockRecord>{serde_json::from_reader(File::open(append(manifest,".lock"))?).context("lock has no supported recovery identity; preserve legacy lock/stage and inspect manually")}
fn load(manifest:&Path)->Result<(LockRecord,Journal)>{let lock=read_lock(manifest)?;ensure!(valid_path(&lock.stage) && lock.stage.parent()==manifest.parent(),"lock stage escapes output parent");let j:Journal=serde_json::from_reader(File::open(lock.stage.join("journal.json"))?).context("no valid durable journal; preserve files for manual inspection")?;validate(&j,&lock,manifest)?;Ok((lock,j))}
/// If an interrupted transaction died during the pure `computing` phase (before publication
/// touched any destination) and its local owner process is confirmed stopped, remove its
/// stale stage directory and lock file so the user can immediately retry without manual recovery.
pub(crate) fn try_cleanup_stale_computing_lock(manifest: &Path) -> bool {
    let lock_path = append(manifest, ".lock");
    if !lock_path.exists() { return false; }
    let Ok((lock, j)) = load(manifest) else { return false; };
    if j.phase != "computing" || !j.entries.is_empty() { return false; }
    if lock.owner.status() != "stopped" { return false; }
    if cleanup_stage(&j, &lock.outputs).is_err() { return false; }
    let _ = fs::remove_file(&lock_path);
    let _ = sync_parent(&lock_path);
    true
}
fn release(lock:&LockRecord,outcome:&str)->Result<()> {
    let receipt=append(&lock.manifest,&format!(".recovered.{}.json",lock.run_id));
    let record=json!({"version":1,"run_id":lock.run_id,"manifest":lock.manifest,"stage":lock.stage,"outcome":outcome,"staging_preserved":true});
    if receipt.exists(){ensure!(serde_json::from_reader::<_,Value>(File::open(&receipt)?)?==record,"unrecognized recovery receipt; preserve it");}else{write_atomic(&receipt,&record)?;}
    ensure!(read_lock(&lock.manifest)?==*lock,"transaction lock changed during recovery");fs::remove_file(append(&lock.manifest,".lock"))?;sync_parent(&lock.manifest)
}
pub fn run(args:&Args)->Result<()> {let v=execute(args)?;println!("{}",serde_json::to_string_pretty(&v)?);Ok(())}
pub(crate) fn execute(args:&Args)->Result<Value> {
    args.validate()?;let manifest=canonical_manifest(&args.manifest)?;
    let _guard=if args.action==Action::Rollback{Some(guard(&manifest)?)}else{None};
    if !append(&manifest,".lock").exists(){
        if let Some(id)=&args.run_id {let receipt=append(&manifest,&format!(".recovered.{id}.json"));if receipt.exists(){let v:Value=serde_json::from_reader(File::open(receipt)?)?;ensure!(v["run_id"]==*id && v["manifest"]==manifest.to_string_lossy().as_ref(),"recovery receipt identity mismatch");let stage=PathBuf::from(v["stage"].as_str().context("receipt stage missing")?);let j:Journal=serde_json::from_reader(File::open(stage.join("journal.json"))?)?;validate(&j,&j.lock,&manifest)?;ensure!(if v["outcome"]=="already_complete" {expected_new(&j)?}else{expected_old(&j)?},"previously recovered outputs changed");return Ok(json!({"status":"recovery_already_applied","receipt":v}));}}
        if manifest.exists(){let v:Value=serde_json::from_reader(File::open(&manifest)?)?;verify_completion(&v)?;if let Some(id)=&args.run_id{ensure!(v["transaction_run_id"]==*id,"run ID does not match this completed run");}return Ok(json!({"status":"complete_no_interrupted_transaction","manifest":manifest}));}
        return Ok(json!({"status":"no_transaction_lock_or_completion","manifest":manifest}));
    }
    let (lock,mut j)=load(&manifest)?;let owner=lock.owner.status();
    if let Some(id)=&args.run_id{ensure!(*id==lock.run_id,"run ID mismatch; inspect the current transaction");}
    let mut out=json!({"status":"interrupted_transaction_inspection","run_id":lock.run_id,"manifest":manifest,"stage":lock.stage,"phase":j.phase,"owner":lock.owner,"owner_status":owner,"paths":states(&j)?,"mutated":false,"finish_supported":false});
    if args.action==Action::Rollback {
        ensure!(owner!="active","recorded local process is still active; recovery never kills a process");
        ensure!(owner=="stopped" || args.owner_stopped,"owner cannot be verified; --owner-stopped explicitly attests it has stopped");
        let outcome=rollback(&mut j)?;release(&lock,outcome)?;
        out["status"]=json!(outcome);out["mutated"]=json!(true);out["staging_preserved"]=json!(true);out["paths"]=json!(states(&j)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transaction::Transaction;
    use std::process::{Child,Command,Stdio};
    use std::sync::atomic::{AtomicU64,Ordering};
    static CASE:AtomicU64=AtomicU64::new(0);
    fn fixture(name:&str)->PathBuf {
        let root=Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cache/revision_r1/recovery_tests");
        fs::create_dir_all(&root).unwrap();let root=fs::canonicalize(root).unwrap();
        let ns=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos();
        let path=root.join(format!("{}-{ns}-{}-{name}",std::process::id(),CASE.fetch_add(1,Ordering::Relaxed)));fs::create_dir(&path).unwrap();path
    }
    fn publish(root:&Path,old:bool)->Result<()> {
        let prefix=root.join("result");let tx=Transaction::new(&prefix,true,!old,json!({"test_only":true}))?;
        let staged=tx.stage_prefix();tx.execute(||{
            fs::write(append(&staged,".a"),if old {b"OLD-a"}else{b"NEW-a"})?;
            fs::write(append(&staged,if old{".retired"}else{".new"}),if old {b"OLD-b"}else{b"NEW-b"})?;
            let tree=append(&staged,".tree");fs::create_dir_all(tree.join("nested/empty"))?;
            fs::write(tree.join("nested/data"),if old {b"OLD-tree"}else{b"NEW-tree"})?;Ok(json!({"old":old}))
        })
    }
    fn spawn(root:&Path,boundary:&str,mode:&str)->Child {
        let ready=root.join(format!("{mode}.ready"));let _=fs::remove_file(&ready);
        Command::new(std::env::current_exe().unwrap()).args(["--exact","recovery::tests::killed_child","--ignored","--nocapture"])
            .env("ISOBATH_TEST_CASE",root).env("ISOBATH_TEST_MODE",mode).env("ISOBATH_TEST_KILL_BOUNDARY",boundary).env("ISOBATH_TEST_READY",ready)
            .stdout(File::create(root.join(format!("{mode}.log"))).unwrap()).stderr(Stdio::inherit()).spawn().unwrap()
    }
    fn wait_ready(child:&mut Child,root:&Path,mode:&str) {
        let start=std::time::Instant::now();let ready=root.join(format!("{mode}.ready"));
        while !ready.exists(){if let Some(status)=child.try_wait().unwrap(){panic!("fixture child exited early {status}: {}",root.display())};if start.elapsed().as_secs()>15 {child.kill().unwrap();child.wait().unwrap();panic!("fixture boundary timed out: {}",root.display())}std::thread::sleep(std::time::Duration::from_millis(5));}
    }
    fn kill_at(root:&Path,boundary:&str,mode:&str) {let mut child=spawn(root,boundary,mode);wait_ready(&mut child,root,mode);child.kill().unwrap();let status=child.wait().unwrap();assert!(!status.success());}
    fn args(root:&Path,action:Action)->Args {let manifest=root.join("result.manifest.json");let lock=read_lock(&manifest).unwrap();Args{manifest,action,run_id:Some(lock.run_id),owner_stopped:false}}
    fn assert_old(root:&Path,manifest:&[u8]) {
        assert_eq!(fs::read(root.join("result.manifest.json")).unwrap(),manifest);
        assert_eq!(fs::read(root.join("result.a")).unwrap(),b"OLD-a");
        assert_eq!(fs::read(root.join("result.retired")).unwrap(),b"OLD-b");
        assert_eq!(fs::read(root.join("result.tree/nested/data")).unwrap(),b"OLD-tree");
        assert!(root.join("result.tree/nested/empty").is_dir());assert!(!root.join("result.new").exists());
    }
    #[test]
    #[ignore="subprocess fixture helper; invoked only by the bounded crash tests"]
    fn killed_child() {
        let root=PathBuf::from(std::env::var("ISOBATH_TEST_CASE").expect("owned fixture path"));
        assert!(root.to_string_lossy().contains("/cache/revision_r1/recovery_tests/"));
        match std::env::var("ISOBATH_TEST_MODE").unwrap().as_str(){"publish"=>publish(&root,false).unwrap(),"rollback"=>{execute(&args(&root,Action::Rollback)).unwrap();},_=>panic!("unknown fixture mode")}
    }
    #[test]
    fn successful_publication_releases_lock_with_non_roundtripping_journal_numbers() {
        for bits in [0x3ff1457a7533802c_u64, 0x3ff1b07f8ffa80dc_u64] {
            let root=fixture("journal_float_cleanup");
            let prefix=root.join("result");
            let tx=Transaction::new(&prefix,true,false,json!({"roundtrip_probe":f64::from_bits(bits)})).unwrap();
            let staged=tx.stage_prefix();
            let stage_root=staged.parent().unwrap().to_owned();
            tx.execute(|| {
                fs::write(append(&staged,".a"),b"complete")?;
                Ok(json!({"roundtrip_probe":f64::from_bits(bits)}))
            }).unwrap();
            assert!(root.join("result.manifest.json").is_file());
            assert_eq!(fs::read(root.join("result.a")).unwrap(),b"complete");
            assert!(!root.join("result.manifest.json.lock").exists(),"successful publication left a stale lock for float bits {bits:x}");
            assert!(!stage_root.exists(),"unchanged journal prevented stage cleanup");
            let next=Transaction::new(&prefix,true,true,json!({"next":true})).expect("a completed transaction must allow immediate reacquisition");
            drop(next);
            assert!(!root.join("result.manifest.json.lock").exists());
        }
    }
    #[test]
    fn killed_publication_restores_old_or_retains_complete_new() {
        for boundary in ["prepared","before_backup_0","backed_up_0","backed_up_1","published_1","published_2","backed_up_3","published_3","backed_up_4","new_manifest_ready","new_manifest_published"] {
            let root=fixture(boundary);publish(&root,true).unwrap();let old=fs::read(root.join("result.manifest.json")).unwrap();
            kill_at(&root,boundary,"publish");let before=artifact(&root).unwrap();
            let inspection=execute(&args(&root,Action::Inspect)).unwrap();assert_eq!(inspection["mutated"],false);assert_eq!(artifact(&root).unwrap(),before);
            let request=args(&root,Action::Rollback);let result=execute(&request).unwrap();
            if boundary=="new_manifest_published" {assert_eq!(result["status"],"already_complete");let v:Value=serde_json::from_reader(File::open(root.join("result.manifest.json")).unwrap()).unwrap();verify_completion(&v).unwrap();assert_eq!(fs::read(root.join("result.a")).unwrap(),b"NEW-a");assert!(!root.join("result.retired").exists());}
            else{assert_eq!(result["status"],"rolled_back");assert_old(&root,&old);}
            assert!(Path::new(result["stage"].as_str().unwrap()).is_dir());assert!(!root.join("result.manifest.json.lock").exists());
            let once=artifact(&root).unwrap();assert_eq!(execute(&request).unwrap()["status"],"recovery_already_applied");assert_eq!(artifact(&root).unwrap(),once);
        }
    }
    #[test]
    fn killed_rollback_is_idempotent_and_keeps_manifest_last() {
        for boundary in ["quarantined_1","restored_1","quarantined_2","restored_3","restored_0","rollback_complete"] {
            let root=fixture(boundary);publish(&root,true).unwrap();let old=fs::read(root.join("result.manifest.json")).unwrap();kill_at(&root,"published_3","publish");
            kill_at(&root,boundary,"rollback");
            if root.join("result.manifest.json").exists(){assert_old(&root,&old)}
            let request=args(&root,Action::Rollback);assert_eq!(execute(&request).unwrap()["status"],"rolled_back");assert_old(&root,&old);
            assert_eq!(execute(&request).unwrap()["status"],"recovery_already_applied");
        }
    }
    #[test]
    fn unknown_target_or_backup_content_is_preserved_without_partial_rollback() {
        for where_ in ["target","backup","staged","unexpected_child","unknown_stage","unknown_backup_child"] {
            let root=fixture(where_);publish(&root,true).unwrap();kill_at(&root,"published_3","publish");let request=args(&root,Action::Rollback);let (_,j)=load(&request.manifest).unwrap();
            let path=match where_ {"target"=>root.join("result.a"),"backup"=>j.entries[1].backup.clone(),"staged"=>j.entries[0].staged.clone().unwrap(),"unknown_stage"=>j.lock.stage.join("foreign"),"unknown_backup_child"=>j.lock.stage.join("backup/foreign"),_=>root.join("result.tree/nested/foreign")};fs::write(&path,b"FOREIGN").unwrap();
            let before=artifact(&root).unwrap();assert!(execute(&request).is_err());assert_eq!(artifact(&root).unwrap(),before);assert_eq!(fs::read(path).unwrap(),b"FOREIGN");
        }
    }
    #[test]
    fn no_previous_run_and_active_owner_and_run_id_guards() {
        let root=fixture("active");let mut child=spawn(&root,"published_1","publish");wait_ready(&mut child,&root,"publish");
        let mut request=args(&root,Action::Rollback);request.owner_stopped=true;assert!(execute(&request).is_err());
        child.kill().unwrap();child.wait().unwrap();request.owner_stopped=false;
        let real=request.run_id.clone();request.run_id=Some("wrong-id".into());assert!(execute(&request).is_err());request.run_id=real;
        let result=execute(&request).unwrap();assert_eq!(result["status"],"rolled_back");assert!(!root.join("result.a").exists());assert!(!root.join("result.manifest.json").exists());
        assert_eq!(execute(&request).unwrap()["status"],"recovery_already_applied");
    }
    #[test]
    fn normal_error_cleanup_preserves_unrecognized_stage_children() {
        let root=fixture("unknown_cleanup");publish(&root,true).unwrap();let old=fs::read(root.join("result.manifest.json")).unwrap();
        let tx=Transaction::new(&root.join("result"),true,true,json!({})).unwrap();let record=read_lock(&root.join("result.manifest.json")).unwrap();
        let foreign=record.stage.join("unrecognized-user-file");
        assert!(tx.execute(||{fs::write(&foreign,b"DO NOT DELETE")?;anyhow::bail!("handled fixture error")}).is_err());
        assert_eq!(fs::read(&foreign).unwrap(),b"DO NOT DELETE");assert_eq!(fs::read(root.join("result.manifest.json")).unwrap(),old);assert!(record.stage.join("journal.json").exists());
    }
    #[test]
    fn recovery_cli_defaults_to_inspection_and_requires_explicit_rollback_id() {
        use clap::Parser;
        let crate::Cmd::Recover(a)=crate::Cli::try_parse_from(["isobath","recover","--manifest","result.manifest.json"]).unwrap().cmd else {unreachable!()};
        assert_eq!(a.action,Action::Inspect);a.validate().unwrap();
        let crate::Cmd::Recover(a)=crate::Cli::try_parse_from(["isobath","recover","--manifest","result.manifest.json","--action","rollback"]).unwrap().cmd else {unreachable!()};
        assert!(a.validate().is_err());
        let crate::Cmd::Recover(a)=crate::Cli::try_parse_from(["isobath","recover","--manifest","result.manifest.json","--action","rollback","--run-id","valid-123"]).unwrap().cmd else {unreachable!()};a.validate().unwrap();
    }
    #[test]
    fn advisory_guard_releases_even_with_an_inherited_descriptor() {
        let root=fixture("inherited_guard");let path=root.join("result.manifest.json");
        let held=guard(&path).unwrap();let inherited=held.0.try_clone().unwrap();assert!(guard(&path).is_err());
        drop(held);let next=guard(&path).unwrap();drop(inherited);assert!(guard(&path).is_err());drop(next);assert!(guard(&path).is_ok());
    }
    #[test]
    fn symlink_recovery_paths_and_concurrent_guard_are_rejected() {
        let root=fixture("symlink");publish(&root,true).unwrap();kill_at(&root,"published_1","publish");let request=args(&root,Action::Rollback);let (_,j)=load(&request.manifest).unwrap();
        let held=guard(&request.manifest).unwrap();assert!(execute(&request).is_err());drop(held);
        let path=j.entries[1].backup.clone();fs::remove_file(&path).unwrap();let unrelated=root.join("unrelated");fs::write(&unrelated,b"FOREIGN").unwrap();std::os::unix::fs::symlink(&unrelated,&path).unwrap();
        assert!(execute(&request).is_err());assert!(path.is_symlink());assert_eq!(fs::read(unrelated).unwrap(),b"FOREIGN");
    }
    #[test]
    fn foreign_owner_needs_attestation_and_bad_paths_are_rejected() {
        let root=fixture("foreign");publish(&root,true).unwrap();kill_at(&root,"published_1","publish");let request=args(&root,Action::Rollback);let (mut lock,mut j)=load(&request.manifest).unwrap();
        lock.owner.host.push_str("-other");j.lock.owner=lock.owner.clone();write_atomic(&append(&request.manifest,".lock"),&lock).unwrap();j.save().unwrap();assert!(execute(&request).is_err());
        let bad=j.entries[1].backup.clone();j.entries[1].backup=root.join("unrelated");j.save().unwrap();assert!(execute(&Args{owner_stopped:true,..request}).is_err());j.entries[1].backup=bad;j.save().unwrap();
        let request=args(&root,Action::Rollback);assert_eq!(execute(&Args{owner_stopped:true,..request}).unwrap()["status"],"rolled_back");
    }
}
