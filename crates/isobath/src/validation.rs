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


/// Magic header for `isobath` binary locus streams (`.loci.bin`, `.loci.bin.zst`, `.loci.bin.gz`):
/// 12-byte ASCII magic followed by `[u32 little-endian payload_len][postcard payload]` records.
pub const LOCI_BIN_MAGIC: &[u8; 12] = b"ISOBATH_BIN1";

/// Returns `true` when `path` selects the compact binary locus format (`.bin`, `.bin.zst`, or `.bin.gz`).
pub fn is_binary_loci_path(path: &std::path::Path) -> bool {
    let lower = path.to_string_lossy().to_ascii_lowercase();
    lower.ends_with(".bin") || lower.ends_with(".bin.zst") || lower.ends_with(".bin.gz")
}

/// Binary wire DTO for `ReadClass` (explicit field order with zero `skip_serializing_if` so
/// non-self-describing `postcard` serialization is 100% lossless while JSONL stays byte-identical).
/// `termini` coordinates are stored relative to `spec.start` for compact ZigZag varint coding.
#[derive(serde::Serialize)]
struct ReadClassBinRef<'a> {
    chain: &'a [u32],
    polya: bool,
    count: f64,
    gstart_q: i64,
    gend_q: i64,
    n_reads: u32,
    alts: &'a [Vec<u32>],
    err_alts: &'a [Vec<u32>],
    junction_error: f64,
    at_start: bool,
    at_end: bool,
    start_off: u32,
    end_off: u32,
    termini_rel: Vec<(i64, i64)>,
}

#[derive(serde::Deserialize)]
struct ReadClassBinOwned {
    chain: Vec<u32>,
    polya: bool,
    count: f64,
    gstart_q: i64,
    gend_q: i64,
    n_reads: u32,
    alts: Vec<Vec<u32>>,
    err_alts: Vec<Vec<u32>>,
    junction_error: f64,
    at_start: bool,
    at_end: bool,
    start_off: u32,
    end_off: u32,
    termini_rel: Vec<(i64, i64)>,
}

#[derive(serde::Serialize)]
struct BuiltLocusBinRef<'a> {
    observation_version: u32,
    end_overhang_tol: i64,
    n_end_overhang_corrected: usize,
    junction_correction: &'a Option<isobath_locus::JunctionCorrectionAudit>,
    spec: &'a isobath_locus::LocusSpec,
    end_support: &'a Option<Vec<(u32, bool, u32, u32)>>,
    end_refinements: &'a Option<Vec<isobath_locus::EndRefinement>>,
    graph: &'a isobath_graph::GraphExport,
    classes: Vec<ReadClassBinRef<'a>>,
    annotated_paths: &'a [(String, isobath_graph::Path)],
    annotated_original_exons: &'a Option<isobath_locus::AnnotatedOriginalExons>,
    n_reads: usize,
    n_unassignable: usize,
    n_paths: f64,
    end_refine: &'a [(i64, i64)],
    junction_seq_meta: &'a Option<Vec<isobath_locus::JunctionSeqMeta>>,
    end_seq_meta: &'a Option<Vec<isobath_locus::EndSeqMeta>>,
    phased_junction_pairs: &'a Option<Vec<isobath_locus::PhasedJunctionPair>>,
}

#[derive(serde::Deserialize)]
struct BuiltLocusBinOwned {
    observation_version: u32,
    end_overhang_tol: i64,
    n_end_overhang_corrected: usize,
    junction_correction: Option<isobath_locus::JunctionCorrectionAudit>,
    spec: isobath_locus::LocusSpec,
    end_support: Option<Vec<(u32, bool, u32, u32)>>,
    end_refinements: Option<Vec<isobath_locus::EndRefinement>>,
    graph: isobath_graph::GraphExport,
    classes: Vec<ReadClassBinOwned>,
    annotated_paths: Vec<(String, isobath_graph::Path)>,
    annotated_original_exons: Option<isobath_locus::AnnotatedOriginalExons>,
    n_reads: usize,
    n_unassignable: usize,
    n_paths: f64,
    end_refine: Vec<(i64, i64)>,
    junction_seq_meta: Option<Vec<isobath_locus::JunctionSeqMeta>>,
    end_seq_meta: Option<Vec<isobath_locus::EndSeqMeta>>,
    phased_junction_pairs: Option<Vec<isobath_locus::PhasedJunctionPair>>,
}

/// Encode one `BuiltLocus` as either a length-prefixed `postcard` binary frame (`binary == true`)
/// or a newline-terminated JSON line (`binary == false`).
pub fn encode_locus_record(l: &BuiltLocus, binary: bool) -> Result<Vec<u8>> {
    if !binary {
        let mut buf = serde_json::to_vec(l).context("serialize BuiltLocus JSON")?;
        buf.push(b'\n');
        return Ok(buf);
    }
    let origin = l.spec.start;
    let classes: Vec<ReadClassBinRef<'_>> = l
        .classes
        .iter()
        .map(|c| ReadClassBinRef {
            chain: &c.chain,
            polya: c.polya,
            count: c.count,
            gstart_q: c.gstart_q,
            gend_q: c.gend_q,
            n_reads: c.n_reads,
            alts: &c.alts,
            err_alts: &c.err_alts,
            junction_error: c.junction_error,
            at_start: c.at_start,
            at_end: c.at_end,
            start_off: c.start_off,
            end_off: c.end_off,
            termini_rel: c.termini.iter().map(|&(s, e)| (s - origin, e - origin)).collect(),
        })
        .collect();
    let dto = BuiltLocusBinRef {
        observation_version: l.observation_version,
        end_overhang_tol: l.end_overhang_tol,
        n_end_overhang_corrected: l.n_end_overhang_corrected,
        junction_correction: &l.junction_correction,
        spec: &l.spec,
        end_support: &l.end_support,
        end_refinements: &l.end_refinements,
        graph: &l.graph,
        classes,
        annotated_paths: &l.annotated_paths,
        annotated_original_exons: &l.annotated_original_exons,
        n_reads: l.n_reads,
        n_unassignable: l.n_unassignable,
        n_paths: l.n_paths,
        end_refine: &l.end_refine,
        junction_seq_meta: &l.junction_seq_meta,
        end_seq_meta: &l.end_seq_meta,
        phased_junction_pairs: &l.phased_junction_pairs,
    };
    let payload = postcard::to_stdvec(&dto).context("serialize BuiltLocus binary")?;
    let len = u32::try_from(payload.len()).context("binary locus frame exceeds 4 GiB")?;
    let mut out = Vec::with_capacity(4 + payload.len());
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

fn decode_locus_bin(bytes: &[u8]) -> Result<BuiltLocus> {
    let dto: BuiltLocusBinOwned = postcard::from_bytes(bytes).context("deserialize BuiltLocus binary")?;
    let origin = dto.spec.start;
    let classes = dto
        .classes
        .into_iter()
        .map(|c| isobath_reads::ReadClass {
            chain: c.chain,
            polya: c.polya,
            count: c.count,
            gstart_q: c.gstart_q,
            gend_q: c.gend_q,
            n_reads: c.n_reads,
            alts: c.alts,
            err_alts: c.err_alts,
            junction_error: c.junction_error,
            at_start: c.at_start,
            at_end: c.at_end,
            start_off: c.start_off,
            end_off: c.end_off,
            termini: c.termini_rel.into_iter().map(|(s, e)| (s + origin, e + origin)).collect(),
        })
        .collect();
    Ok(BuiltLocus {
        observation_version: dto.observation_version,
        end_overhang_tol: dto.end_overhang_tol,
        n_end_overhang_corrected: dto.n_end_overhang_corrected,
        junction_correction: dto.junction_correction,
        spec: dto.spec,
        end_support: dto.end_support,
        end_refinements: dto.end_refinements,
        graph: dto.graph,
        classes,
        annotated_paths: dto.annotated_paths,
        annotated_original_exons: dto.annotated_original_exons,
        n_reads: dto.n_reads,
        n_unassignable: dto.n_unassignable,
        n_paths: dto.n_paths,
        end_refine: dto.end_refine,
        junction_seq_meta: dto.junction_seq_meta,
        end_seq_meta: dto.end_seq_meta,
        phased_junction_pairs: dto.phased_junction_pairs,
    })
}

/// One undecoded raw locus record read from either JSONL (`.loci.jsonl[.zst|.gz]`) or binary
/// (`ISOBATH_BIN1`, `.loci.bin[.zst|.gz]`), suitable for parallel decoding across Rayon workers.
pub enum RawLociRecord {
    Json(String),
    Bin(Vec<u8>),
}

impl RawLociRecord {
    pub fn decode(&self) -> Result<BuiltLocus> {
        match self {
            RawLociRecord::Json(s) => serde_json::from_str(s).context("invalid locus JSON"),
            RawLociRecord::Bin(b) => decode_locus_bin(b),
        }
    }
}

/// Streaming record reader transparently auto-detecting plain/zstd/gzip JSONL and
/// plain/zstd/gzip `ISOBATH_BIN1` binary (`.loci.bin[.zst|.gz]`) via stream magic bytes.
pub struct LociRecordReader {
    inner: Box<dyn std::io::BufRead>,
    is_binary: bool,
}

impl LociRecordReader {
    pub fn open(path: &std::path::Path) -> Result<Self> {
        use std::io::Read;
        let mut inner = open_loci_reader(path)?;
        let buf = inner
            .fill_buf()
            .with_context(|| format!("peek loci format {}", path.display()))?;
        let is_binary = buf.len() >= LOCI_BIN_MAGIC.len() && &buf[..LOCI_BIN_MAGIC.len()] == LOCI_BIN_MAGIC;
        if is_binary {
            let mut hdr = [0u8; 12];
            inner
                .read_exact(&mut hdr)
                .with_context(|| format!("read binary loci magic {}", path.display()))?;
        }
        Ok(Self { inner, is_binary })
    }

    pub fn is_binary(&self) -> bool {
        self.is_binary
    }

    /// Read the next raw record, returning `Ok(None)` at clean EOF.
    pub fn read_record(&mut self) -> Result<Option<RawLociRecord>> {
        use std::io::{ErrorKind, Read};
        if !self.is_binary {
            let mut s = String::new();
            let n = self.inner.read_line(&mut s)?;
            if n == 0 {
                return Ok(None);
            }
            return Ok(Some(RawLociRecord::Json(s)));
        }
        let mut len_buf = [0u8; 4];
        let mut read = 0usize;
        while read < 4 {
            match self.inner.read(&mut len_buf[read..]) {
                Ok(0) if read == 0 => return Ok(None),
                Ok(0) => bail!("truncated binary locus frame length at EOF"),
                Ok(k) => read += k,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        }
        let payload_len = u32::from_le_bytes(len_buf) as usize;
        let mut payload = vec![0u8; payload_len];
        self.inner.read_exact(&mut payload)?;
        Ok(Some(RawLociRecord::Bin(payload)))
    }

    /// Skip one record without allocating a decoded `BuiltLocus`. Returns `false` at EOF.
    pub fn skip_record(&mut self) -> Result<bool> {
        Ok(self.read_record()?.is_some())
    }
}

/// Open a BuiltLocus file transparently supporting plain, gzip (`.gz`), and zstd (`.zst`)
/// via stream magic bytes (`1f 8b` for gzip, `28 b5 2f fd` for zstd).
pub fn open_loci_reader(path: &std::path::Path) -> Result<Box<dyn std::io::BufRead>> {
    use std::io::{BufRead, BufReader};
    let file = std::fs::File::open(path).with_context(|| format!("open loci {}", path.display()))?;
    let mut br = BufReader::with_capacity(256 * 1024, file);
    let (is_gz, is_zst) = {
        let buf = br.fill_buf().with_context(|| format!("peek loci {}", path.display()))?;
        let gz = buf.len() >= 2 && buf[0] == 0x1f && buf[1] == 0x8b;
        let zst = buf.len() >= 4 && buf[0] == 0x28 && buf[1] == 0xb5 && buf[2] == 0x2f && buf[3] == 0xfd;
        (gz, zst)
    };
    if is_zst {
        let dec = zstd::stream::read::Decoder::new(br)
            .with_context(|| format!("open zstd loci {}", path.display()))?;
        Ok(Box::new(BufReader::with_capacity(256 * 1024, dec)))
    } else if is_gz {
        Ok(Box::new(BufReader::with_capacity(256 * 1024, flate2::read::MultiGzDecoder::new(br))))
    } else {
        Ok(Box::new(br))
    }
}

/// Checked streaming writer for locus files supporting plain, fast gzip (`.gz`), and zstd level-1 (`.zst`).
pub enum LociWriter {
    Plain(std::io::BufWriter<std::fs::File>),
    Gzip(flate2::write::GzEncoder<std::io::BufWriter<std::fs::File>>),
    Zstd(zstd::stream::write::Encoder<'static, std::io::BufWriter<std::fs::File>>),
}

impl std::io::Write for LociWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            LociWriter::Plain(w) => w.write(buf),
            LociWriter::Gzip(w) => w.write(buf),
            LociWriter::Zstd(w) => w.write(buf),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            LociWriter::Plain(w) => w.flush(),
            LociWriter::Gzip(w) => w.flush(),
            LociWriter::Zstd(w) => w.flush(),
        }
    }
}

impl LociWriter {
    /// Flush and finalize any compression frame, propagating I/O errors explicitly.
    pub fn finish(self) -> Result<()> {
        use std::io::Write;
        match self {
            LociWriter::Plain(mut w) => {
                w.flush()?;
                Ok(())
            }
            LociWriter::Gzip(w) => {
                let mut inner = w.finish()?;
                inner.flush()?;
                Ok(())
            }
            LociWriter::Zstd(w) => {
                let mut inner = w.finish()?;
                inner.flush()?;
                Ok(())
            }
        }
    }
}

/// Create a BuiltLocus writer: writes `ISOBATH_BIN1` binary framing when `path` ends with
/// `.bin`, `.bin.zst`, or `.bin.gz`; compresses with zstd level 1 on `.zst`, fast gzip on `.gz`,
/// and writes uncompressed otherwise.
pub fn create_loci_writer(path: &std::path::Path) -> Result<LociWriter> {
    use std::io::Write;
    let file = std::fs::File::create(path).with_context(|| format!("create loci {}", path.display()))?;
    let bw = std::io::BufWriter::with_capacity(256 * 1024, file);
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    let mut writer = if ext.eq_ignore_ascii_case("zst") {
        let enc = zstd::stream::write::Encoder::new(bw, 1)
            .with_context(|| format!("init zstd encoder {}", path.display()))?;
        LociWriter::Zstd(enc)
    } else if ext.eq_ignore_ascii_case("gz") {
        LociWriter::Gzip(flate2::write::GzEncoder::new(bw, flate2::Compression::fast()))
    } else {
        LociWriter::Plain(bw)
    };
    if is_binary_loci_path(path) {
        writer.write_all(LOCI_BIN_MAGIC).with_context(|| format!("write binary loci header {}", path.display()))?;
    }
    Ok(writer)
}

/// Stream a `.loci.jsonl[.zst|.gz]` or `.loci.bin[.zst|.gz]` file in parallel-decoded chunks of up to
/// `chunk_size` loci without materializing the entire file in memory.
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
    let chunk_size = chunk_size.max(1);
    let mut reader = LociRecordReader::open(path)?;
    let mut chunk: Vec<(usize, RawLociRecord)> = Vec::with_capacity(chunk_size);
    let mut rec_no = 0usize;
    let mut total = 0usize;
    loop {
        chunk.clear();
        let start_idx = total;
        for _ in 0..chunk_size {
            let Some(rec) = reader
                .read_record()
                .with_context(|| format!("{}:{}: read locus record", path.display(), rec_no + 1))?
            else {
                break;
            };
            rec_no += 1;
            chunk.push((rec_no, rec));
        }
        if chunk.is_empty() {
            break;
        }
        let parsed: Result<Vec<BuiltLocus>> = chunk
            .par_iter()
            .map(|(rn, raw)| {
                let l: BuiltLocus = raw
                    .decode()
                    .with_context(|| format!("{}:{}: invalid locus record", path.display(), rn))?;
                if validate {
                    (if physical { locus(&l) } else { graph(&l) })
                        .with_context(|| format!("{}:{}: locus {}", path.display(), rn, l.spec.id))?;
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
    fn loci_reader_writer_roundtrip_plain_gzip_and_zstd() {
        let dir = std::env::temp_dir().join(format!("isobath_loci_io_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let payload = "{\"test\":1}\n{\"test\":2}\n";
        for name in ["test.loci.jsonl", "test.loci.jsonl.gz", "test.loci.jsonl.zst"] {
            let p = dir.join(name);
            {
                let mut w = create_loci_writer(&p).unwrap();
                w.write_all(payload.as_bytes()).unwrap();
                w.finish().unwrap();
            }
            if name.ends_with(".zst") {
                let raw = std::fs::read(&p).unwrap();
                assert!(raw.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]), "missing zstd magic for {name}");
            }
            let mut s = String::new();
            let mut r = open_loci_reader(&p).unwrap();
            r.read_to_string(&mut s).unwrap();
            assert_eq!(s, payload, "mismatch for {name}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
