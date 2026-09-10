//! GTF and BAM ingestion (noodles).

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path as FsPath;

use anyhow::{anyhow, Context, Result};
use bstr::ByteSlice;
use noodles::gff::feature::record::Strand;
use noodles::sam::alignment::record::cigar::op::Kind;
use noodles::sam::alignment::record::data::field::{Tag, Value};
use noodles::{bam, gtf};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

/// An annotated transcript with 0-based half-open exons sorted by start.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Transcript {
    pub id: String,
    pub gene: String,
    pub chrom: String,
    pub strand: char,
    pub exons: Vec<(i64, i64)>,
}

impl Transcript {
    pub fn span(&self) -> (i64, i64) {
        (self.exons[0].0, self.exons.last().unwrap().1)
    }
    /// Introns as (donor end, acceptor start) in genomic coordinates.
    pub fn introns(&self) -> Vec<(i64, i64)> {
        self.exons.windows(2).map(|w| (w[0].1, w[1].0)).collect()
    }
}

fn open_maybe_gz(path: &FsPath) -> Result<Box<dyn Read>> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    if path.extension().map(|e| e == "gz").unwrap_or(false) {
        Ok(Box::new(flate2::read::MultiGzDecoder::new(f)))
    } else {
        Ok(Box::new(f))
    }
}

fn attr_string(attrs: &gtf::record::Attributes<'_>, key: &[u8]) -> Option<String> {
    let v = attrs.get(key)?.ok()?;
    v.iter().next().map(|s| s.to_str_lossy().into_owned())
}

/// Reads exon records from a (possibly gzipped) GTF into transcripts, in file order.
pub fn read_gtf(path: &FsPath) -> Result<Vec<Transcript>> {
    let mut reader = gtf::io::Reader::new(BufReader::new(open_maybe_gz(path)?));
    let mut idx: FxHashMap<String, usize> = FxHashMap::default();
    let mut out: Vec<Transcript> = Vec::new();
    for line in reader.lines() {
        let line = line?;
        let Some(rec) = line.as_record() else { continue };
        let rec = rec?;
        if rec.ty().as_bytes() != b"exon" {
            continue;
        }
        let attrs = rec.attributes()?;
        let tid = attr_string(&attrs, b"transcript_id").ok_or_else(|| anyhow!("exon without transcript_id"))?;
        let start = usize::from(rec.start()?) as i64 - 1;
        let end = usize::from(rec.end()?) as i64;
        let i = match idx.get(&tid) {
            Some(&i) => i,
            None => {
                let strand = match rec.strand()? {
                    Strand::Forward => '+',
                    Strand::Reverse => '-',
                    _ => '.',
                };
                out.push(Transcript {
                    id: tid.clone(),
                    gene: attr_string(&attrs, b"gene_id").unwrap_or_default(),
                    chrom: rec.reference_sequence_name().to_str_lossy().into_owned(),
                    strand,
                    exons: Vec::new(),
                });
                idx.insert(tid, out.len() - 1);
                out.len() - 1
            }
        };
        out[i].exons.push((start, end));
    }
    for t in out.iter_mut() {
        t.exons.sort_unstable();
    }
    Ok(out)
}

/// One primary alignment reduced to its exon blocks and end evidence, in genomic orientation.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct AlignedRead {
    pub chrom_id: usize,
    pub is_reverse: bool,
    /// Raw minimap2 `ts:A` tag ('+' / '-') when present.
    pub ts: Option<char>,
    /// 0-based half-open aligned blocks (introns = gaps between blocks).
    pub blocks: Vec<(i64, i64)>,
    pub mapq: u8,
    pub clip_left: usize,
    pub clip_right: usize,
    /// T-rich soft clip on the left (poly(A) of a reverse-strand transcript).
    pub polya_left: bool,
    /// A-rich soft clip on the right.
    pub polya_right: bool,
    /// Last ≤ 30 soft-clipped bases on the left (reference orientation), for clipped-exon checks.
    #[serde(default)]
    pub clip_left_seq: Vec<u8>,
    /// First ≤ 30 soft-clipped bases on the right.
    #[serde(default)]
    pub clip_right_seq: Vec<u8>,
}

impl AlignedRead {
    pub fn span(&self) -> (i64, i64) {
        (self.blocks[0].0, self.blocks.last().unwrap().1)
    }
    pub fn is_spliced(&self) -> bool {
        self.blocks.len() > 1
    }
    /// Transcript strand in genomic terms, given how the `ts` tag is to be read.
    /// `ts_is_relative_to_read`: true if `ts:+` means "transcript on the same strand as the read".
    pub fn strand(&self, ts_is_relative_to_read: bool) -> Option<char> {
        let ts = self.ts?;
        let same = ts == '+';
        let read_forward = !self.is_reverse;
        let forward = if ts_is_relative_to_read { same == read_forward } else { same };
        Some(if forward { '+' } else { '-' })
    }
}

pub struct BamReads {
    pub chroms: Vec<String>,
    pub reads: Vec<AlignedRead>,
    pub n_skipped: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct PolyAParams {
    pub min_clip: usize,
    pub min_frac: f64,
}

impl Default for PolyAParams {
    fn default() -> Self {
        Self { min_clip: 8, min_frac: 0.8 }
    }
}

fn is_homopolymer(bases: impl Iterator<Item = u8>, base: u8, p: &PolyAParams) -> bool {
    let (mut n, mut hit) = (0usize, 0usize);
    for b in bases {
        n += 1;
        if b.to_ascii_uppercase() == base {
            hit += 1;
        }
    }
    n >= p.min_clip && (hit as f64) >= p.min_frac * n as f64
}

/// Reads all primary alignments with MAPQ ≥ `min_mapq`.
pub fn read_bam(path: &FsPath, min_mapq: u8, polya: PolyAParams) -> Result<BamReads> {
    read_bam_with_threads(path, min_mapq, polya, 0)
}

/// Reads a BAM, decompressing on `threads` worker threads (0 = all available).
///
/// Nearly all of the cost of reading a BAM is bgzf decompression, which is embarrassingly parallel
/// across blocks. Record parsing stays on this thread, so the speedup saturates once decompression
/// is no longer the bottleneck.
pub fn read_bam_with_threads(path: &FsPath, min_mapq: u8, polya: PolyAParams, threads: usize) -> Result<BamReads> {
    let mut reads = Vec::new();
    let (chroms, n_skipped) = for_each_read(path, min_mapq, polya, threads, |r| reads.push(r))?;
    Ok(BamReads { chroms, reads, n_skipped })
}

/// Reference sequence names of a BAM, without reading any alignments.
pub fn bam_chroms(path: &FsPath) -> Result<Vec<String>> {
    let mut reader = bam::io::reader::Builder::default().build_from_path(path).with_context(|| format!("open {}", path.display()))?;
    let header = reader.read_header()?;
    Ok(header.reference_sequences().keys().map(|k| k.to_str_lossy().into_owned()).collect())
}

/// Streams a BAM, handing each retained alignment to `f` in file order.
///
/// The collecting form above holds every alignment of the library at once, which sets the peak
/// memory of graph construction and grows with sequencing depth. Callers that consume alignments in
/// coordinate order can use this instead and keep only what they still need. Returns the reference
/// names and the number of alignments skipped.
pub fn for_each_read<F: FnMut(AlignedRead)>(path: &FsPath, min_mapq: u8, polya: PolyAParams, threads: usize, mut f: F) -> Result<(Vec<String>, usize)> {
    let workers = if threads == 0 {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    } else {
        threads
    };
    let workers = std::num::NonZeroUsize::new(workers.max(1)).unwrap();
    let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let decoder = noodles::bgzf::io::MultithreadedReader::with_worker_count(workers, file);
    let mut reader = bam::io::Reader::from(decoder);
    let header = reader.read_header()?;
    let chroms: Vec<String> = header.reference_sequences().keys().map(|k| k.to_str_lossy().into_owned()).collect();
    let ts_tag = Tag::from(*b"ts");
    let mut n_skipped = 0usize;
    for rec in reader.records() {
        let rec = rec?;
        let flags = rec.flags();
        if flags.is_unmapped() || flags.is_secondary() || flags.is_supplementary() {
            n_skipped += 1;
            continue;
        }
        let mapq = rec.mapping_quality().map(u8::from).unwrap_or(255);
        if mapq < min_mapq {
            n_skipped += 1;
            continue;
        }
        let (Some(chrom_id), Some(start)) = (rec.reference_sequence_id(), rec.alignment_start()) else {
            n_skipped += 1;
            continue;
        };
        let chrom_id = chrom_id?;
        let mut pos = usize::from(start?) as i64 - 1;
        let mut blocks = Vec::new();
        let mut cur = pos;
        let (mut clip_left, mut clip_right) = (0usize, 0usize);
        let ops: Vec<_> = rec.cigar().iter().collect::<std::io::Result<Vec<_>>>()?;
        for (k, op) in ops.iter().enumerate() {
            let len = op.len();
            match op.kind() {
                Kind::Match | Kind::SequenceMatch | Kind::SequenceMismatch | Kind::Deletion => pos += len as i64,
                Kind::Skip => {
                    blocks.push((cur, pos));
                    pos += len as i64;
                    cur = pos;
                }
                Kind::SoftClip => {
                    if k == 0 {
                        clip_left = len;
                    } else {
                        clip_right = len;
                    }
                }
                Kind::Insertion | Kind::HardClip | Kind::Pad => {}
            }
        }
        blocks.push((cur, pos));
        let seq = rec.sequence();
        let n = seq.len();
        let polya_left = clip_left > 0 && is_homopolymer(seq.iter().take(clip_left), b'T', &polya);
        let polya_right = clip_right > 0 && n >= clip_right && is_homopolymer(seq.iter().skip(n - clip_right), b'A', &polya);
        const KEEP: usize = 30;
        let clip_left_seq: Vec<u8> = if clip_left > 0 { seq.iter().take(clip_left).skip(clip_left.saturating_sub(KEEP)).map(|b| b.to_ascii_uppercase()).collect() } else { Vec::new() };
        let clip_right_seq: Vec<u8> = if clip_right > 0 && n >= clip_right { seq.iter().skip(n - clip_right).take(KEEP).map(|b| b.to_ascii_uppercase()).collect() } else { Vec::new() };
        let ts = match rec.data().get(&ts_tag) {
            Some(Ok(Value::Character(c))) => Some(c as char),
            _ => None,
        };
        f(AlignedRead {
            chrom_id,
            is_reverse: flags.is_reverse_complemented(),
            ts,
            blocks,
            mapq,
            clip_left,
            clip_right,
            polya_left,
            polya_right,
            clip_left_seq,
            clip_right_seq,
        });
    }
    Ok((chroms, n_skipped))
}
