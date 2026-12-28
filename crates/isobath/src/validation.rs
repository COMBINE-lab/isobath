use anyhow::{bail, ensure, Context, Result};
use isobath_graph::{EdgeKind, SpliceGraph};
use isobath_locus::BuiltLocus;
use std::collections::HashSet;

pub fn number(name: &str, value: f64, min: f64, max: f64) -> Result<()> {
    ensure!(value.is_finite() && value >= min && value <= max,
        "--{name} must be finite and in [{min}, {max}], got {value}");
    Ok(())
}

pub fn choice(name: &str, value: &str, choices: &[&str]) -> Result<()> {
    ensure!(choices.contains(&value), "--{name}: unknown value {value:?}; expected {}", choices.join(", "));
    Ok(())
}

pub fn list(name: &str, value: &str, empty: bool) -> Result<Vec<f64>> {
    if value.trim().is_empty() && empty { return Ok(Vec::new()); }
    let mut values = Vec::new();
    for item in value.split(',') {
        let v: f64 = item.trim().parse().with_context(|| format!("--{name}: expected comma-separated numbers, got {item:?}"))?;
        number(name, v, 0.0, f64::MAX)?;
        ensure!(!values.contains(&v), "--{name}: duplicate operating point {v}");
        values.push(v);
    }
    Ok(values)
}

pub fn identifier(name: &str, value: &str) -> Result<()> {
    ensure!(!value.is_empty() && !value.chars().any(|c| c.is_control() || matches!(c, '"' | '\\')),
        "{name} must be nonempty and contain no control characters, quotes or backslashes");
    Ok(())
}

/// Validate external JSON before graph constructors or indexing code can panic.
pub fn graph(l: &BuiltLocus) -> Result<()> {
    identifier("locus id", &l.spec.id)?;
    ensure!(!l.spec.id.contains('/') && l.spec.id != "." && l.spec.id != "..", "locus id cannot contain path separators or dot components");
    identifier("chromosome", &l.spec.chrom)?;
    ensure!(matches!(l.spec.strand, '+' | '-'), "locus strand must be + or -");
    ensure!(l.spec.start >= 0 && l.spec.end > l.spec.start, "invalid locus coordinates");
    ensure!(l.n_paths.is_finite() && l.n_paths >= 0.0, "n_paths must be finite and nonnegative");
    let n = l.graph.segments.len();
    let valid_id = |id: u32| (id as usize) < n;
    for (i, s) in l.graph.segments.iter().enumerate() {
        ensure!(s.id as usize == i, "segment ids must be unique and consecutive in transcript order; expected {i}, got {}", s.id);
        ensure!(s.start >= 0 && s.end > s.start, "segment {} has invalid coordinates", s.id);
        if i > 0 {
            let prev = &l.graph.segments[i - 1];
            ensure!(if l.spec.strand == '+' { prev.end <= s.start } else { s.end <= prev.start },
                "segments {} and {} overlap or disagree with transcript orientation", prev.id, s.id);
        }
    }
    let mut edges = HashSet::new();
    for &(a, b, kind) in &l.graph.edges {
        ensure!(valid_id(a) && valid_id(b) && a < b, "edge {a}->{b} has an invalid endpoint or violates DAG order");
        ensure!(edges.insert((a,b)), "duplicate edge {a}->{b}");
        let x = &l.graph.segments[a as usize]; let y = &l.graph.segments[b as usize];
        let gap = if l.spec.strand == '+' { y.start - x.end } else { x.start - y.end };
        ensure!(match kind { EdgeKind::Adjacent => gap == 0, EdgeKind::Junction { .. } => gap > 0 },
            "edge {a}->{b} has a kind inconsistent with its genomic gap {gap}");
    }
    for (name, ends) in [("source", &l.graph.sources), ("sink", &l.graph.sinks)] {
        let mut seen = HashSet::new();
        for &(p,_) in ends { ensure!(valid_id(p) && seen.insert(p), "invalid or duplicate {name} segment {p}"); }
    }
    let graph = SpliceGraph::from_export(&l.graph);
    let mut annotations = HashSet::new();
    for (id,p) in &l.annotated_paths {
        identifier("annotated transcript id", id)?;
        ensure!(annotations.insert(id), "duplicate annotated transcript id {id}");
        ensure!(p.0.iter().all(|&p| valid_id(p)) && graph.contains_path(p), "annotated transcript {id} is not a complete graph path");
    }
    Ok(())
}

pub fn locus(l: &BuiltLocus) -> Result<()> {
    ensure!(l.observation_version == 2, "observation_version must be 2; rebuild loci with this executable");
    ensure!(l.end_overhang_tol >= 0,"end_overhang_tol must be nonnegative");
    if let Some(c)=&l.junction_correction {
        c.validate().map_err(anyhow::Error::msg)?;
        ensure!(c.corrected_reads_accepted<=l.n_reads,"accepted junction-corrected reads exceed locus read count");
    }
    graph(l)?;
    let n=l.graph.segments.len();
    let valid_id=|id:u32| (id as usize)<n;
    let edges:HashSet<(u32,u32)>=l.graph.edges.iter().map(|&(a,b,_)|(a,b)).collect();
    let mut reads = 0_u64;
    for (i,c) in l.classes.iter().enumerate() {
        let check = || -> Result<()> {
            ensure!(!c.chain.is_empty() && c.chain.iter().all(|&p| valid_id(p)), "empty chain or invalid segment id");
            ensure!(c.chain.windows(2).all(|w| edges.contains(&(w[0],w[1]))), "read chain uses a missing graph edge");
            ensure!(c.count.is_finite() && c.count >= 0.0, "count must be finite and nonnegative");
            ensure!((c.count - c.n_reads as f64).abs() < 1e-8, "physical-cell count differs from n_reads");
            ensure!(c.alts.is_empty() && c.err_alts.is_empty() && c.junction_error == 0.0,
                "physical observations require primary chains and zero junction-error weight");
            ensure!(c.gstart_q >= 0 && c.gend_q >= c.gstart_q, "invalid genomic read quantiles");
            Ok(())
        };
        check().with_context(|| format!("read class {}", i + 1))?;
        reads += c.n_reads as u64;
    }
    ensure!(reads == l.n_reads as u64, "class read total {reads} differs from locus n_reads {}", l.n_reads);
    let Some(support) = &l.end_support else { bail!("missing independent end_support; rebuild loci with this executable") };
    let mut seen = HashSet::new();
    for &(p,start,reads,polya) in support {
        ensure!(valid_id(p) && seen.insert((p,start)) && polya <= reads, "invalid/duplicate end-support target or poly(A) count at segment {p}");
    }
    if let Some(refinements)=&l.end_refinements {
        let mut targets=HashSet::new();
        // Snapping metadata may cross an edge absent from the physical graph. It is ancillary:
        // only exact contiguous candidate subchains can contribute to reported refinement.
        for r in refinements {
            ensure!(!r.chain.is_empty() && r.chain.iter().all(|&p|valid_id(p)) && r.chain.windows(2).all(|w|w[0]<w[1]), "invalid snapped endpoint-refinement chain");
            ensure!(Some(&r.target)==if r.is_start {r.chain.first()} else {r.chain.last()}, "endpoint-refinement target differs from snapped chain endpoint");
            ensure!(r.n_reads>0 && r.raw_quantile>=0 && targets.insert((r.chain.clone(),r.target,r.is_start)), "invalid or duplicate endpoint refinement");
        }
    }
    for &(old,new) in &l.end_refine { ensure!(old >= 0 && new >= 0, "negative end-refinement coordinate"); }
    Ok(())
}


/// Open a BuiltLocus JSONL file transparently supporting plain text or gzip (`.gz` / magic bytes).
pub fn open_loci_reader(path: &std::path::Path) -> Result<Box<dyn std::io::BufRead>> {
    use std::io::{BufRead, BufReader};
    let file = std::fs::File::open(path).with_context(|| format!("open loci {}", path.display()))?;
    let mut br = BufReader::new(file);
    let is_gz = {
        let buf = br.fill_buf().with_context(|| format!("peek loci {}", path.display()))?;
        buf.len() >= 2 && buf[0] == 0x1f && buf[1] == 0x8b
    };
    if is_gz {
        Ok(Box::new(BufReader::new(flate2::read::MultiGzDecoder::new(br))))
    } else {
        Ok(Box::new(br))
    }
}

/// Create a BuiltLocus JSONL writer; writes fast gzip when `path` ends with `.gz`.
pub fn create_loci_writer(path: &std::path::Path) -> Result<Box<dyn std::io::Write>> {
    let file = std::fs::File::create(path).with_context(|| format!("create loci {}", path.display()))?;
    let is_gz = path.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("gz")).unwrap_or(false);
    if is_gz {
        let enc = flate2::write::GzEncoder::new(std::io::BufWriter::new(file), flate2::Compression::fast());
        Ok(Box::new(enc))
    } else {
        Ok(Box::new(std::io::BufWriter::new(file)))
    }
}

/// Stream a `.loci.jsonl` or `.loci.jsonl.gz` file in parallel-parsed chunks of up to `chunk_size`
/// loci without materializing the entire file in memory.
pub fn for_each_loci_chunk<F>(
    path: &std::path::Path,
    physical: bool,
    validate: bool,
    chunk_size: usize,
    mut on_chunk: F,
) -> Result<usize>
where
    F: FnMut(usize, Vec<BuiltLocus>) -> Result<()>,
{
    use rayon::prelude::*;
    use std::io::BufRead;
    let chunk_size = chunk_size.max(1);
    let mut file = open_loci_reader(path)?;
    let mut chunk: Vec<(usize, String)> = Vec::with_capacity(chunk_size);
    let mut line_no = 0usize;
    let mut total = 0usize;
    loop {
        chunk.clear();
        let start_idx = total;
        for _ in 0..chunk_size {
            let mut s = String::new();
            let n = file.read_line(&mut s).with_context(|| format!("{}:{}: read line", path.display(), line_no + 1))?;
            if n == 0 {
                break;
            }
            line_no += 1;
            chunk.push((line_no, s));
        }
        if chunk.is_empty() {
            break;
        }
        let parsed: Result<Vec<BuiltLocus>> = chunk
            .par_iter()
            .map(|(ln, raw)| {
                let l: BuiltLocus = serde_json::from_str(raw)
                    .with_context(|| format!("{}:{}: invalid locus JSON", path.display(), ln))?;
                if validate {
                    (if physical { locus(&l) } else { graph(&l) })
                        .with_context(|| format!("{}:{}: locus {}", path.display(), ln, l.spec.id))?;
                }
                Ok(l)
            })
            .collect();
        let loci_chunk = parsed?;
        total += loci_chunk.len();
        on_chunk(start_idx, loci_chunk)?;
    }
    Ok(total)
}

pub fn read_loci(path: &std::path::Path, physical: bool) -> Result<Vec<BuiltLocus>> {
    let mut ids = rustc_hash::FxHashSet::default();
    let mut out = Vec::new();
    for_each_loci_chunk(path, physical, true, 2048, |start_idx, chunk| {
        for (offset, l) in chunk.into_iter().enumerate() {
            ensure!(ids.insert(l.spec.id.clone()), "{}:{}: duplicate locus id {}", path.display(), start_idx + offset + 1, l.spec.id);
            out.push(l);
        }
        Ok(())
    })?;
    Ok(out)
}

pub fn end_model(text: &str)->Result<isobath_likelihood::EndModel> {
    let v:Vec<f64>=text.split(',').map(|x|x.trim().parse()).collect::<std::result::Result<_,_>>()
        .context("--end-model expects 4 or 6 finite numbers")?;
    ensure!(v.len()==4 || v.len()==6,"--end-model expects t5,t3,polya_sensitivity,polya_false_positive[,scale5,scale3]");
    let em=isobath_likelihood::EndModel {t5:v[0],t3:v[1],polya_sens:v[2],polya_fp:v[3],scale5:*v.get(4).unwrap_or(&1000.0),
        scale3:*v.get(5).unwrap_or(&1000.0),k5:None,k3:None,case_weights:None,mixture5:None};
    em.validate_joint().map_err(anyhow::Error::msg).context("--end-model")?; Ok(em)
}

#[cfg(test)]
mod loci_io_tests {
    use super::*;
    use std::io::Write;
    #[test]
    fn loci_reader_writer_roundtrip_plain_and_gzip() {
        let dir = std::env::temp_dir().join(format!("isobath_loci_io_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let payload = "{\"test\":1}\n{\"test\":2}\n";
        for name in ["test.loci.jsonl", "test.loci.jsonl.gz"] {
            let p = dir.join(name);
            {
                let mut w = create_loci_writer(&p).unwrap();
                w.write_all(payload.as_bytes()).unwrap();
                w.flush().unwrap();
            }
            let mut s = String::new();
            let mut r = open_loci_reader(&p).unwrap();
            r.read_to_string(&mut s).unwrap();
            assert_eq!(s, payload, "mismatch for {name}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
