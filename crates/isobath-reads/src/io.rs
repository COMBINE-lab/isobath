//! GTF and BAM ingestion (noodles).

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path as FsPath;

use anyhow::{anyhow, Context, Result};
use bstr::ByteSlice;
use noodles::gff::feature::record::Strand;
use noodles::sam::alignment::record::cigar::{op::Kind, Op};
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
    read_gtf_records(BufReader::new(open_maybe_gz(path)?),&path.display().to_string())
}

fn read_gtf_records(input:impl std::io::BufRead,source:&str)->Result<Vec<Transcript>> {
    let mut reader=gtf::io::Reader::new(input);
    let mut idx:FxHashMap<String,usize>=FxHashMap::default();
    let mut out:Vec<Transcript>=Vec::new();
    for (line_number,line) in reader.lines().enumerate() {
        (||->Result<()> {
            let line=line?;
            let Some(rec)=line.as_record() else {return Ok(())};
            let rec=rec?;
            if rec.ty().as_bytes()!=b"exon" {return Ok(());}
            let attrs=rec.attributes()?;
            let tid=attr_string(&attrs,b"transcript_id").filter(|s|!s.is_empty()).ok_or_else(||anyhow!("exon without a nonempty transcript_id"))?;
            let gene=attr_string(&attrs,b"gene_id").unwrap_or_default();
            let chrom=rec.reference_sequence_name().to_str_lossy().into_owned();
            let strand=match rec.strand()? {Strand::Forward=>'+',Strand::Reverse=>'-',_=>'.'};
            let start=i64::try_from(usize::from(rec.start()?)).context("GTF start exceeds supported coordinate range")?-1;
            let end=i64::try_from(usize::from(rec.end()?)).context("GTF end exceeds supported coordinate range")?;
            anyhow::ensure!(start>=0 && end>start,"transcript {tid}: invalid exon coordinates");
            let i=match idx.get(&tid) {
                Some(&i)=>{
                    let previous=&mut out[i];
                    anyhow::ensure!(previous.chrom==chrom && previous.strand==strand,
                        "transcript {tid}: conflicting contig/strand ({}:{} versus {chrom}:{strand})",previous.chrom,previous.strand);
                    anyhow::ensure!(previous.gene.is_empty() || gene.is_empty() || previous.gene==gene,
                        "transcript {tid}: conflicting gene_id ({} versus {gene})",previous.gene);
                    if previous.gene.is_empty() {previous.gene=gene;}
                    i
                },
                None=>{let i=out.len();out.push(Transcript{id:tid.clone(),gene,chrom,strand,exons:Vec::new()});idx.insert(tid,i);i},
            };
            out[i].exons.push((start,end));Ok(())
        })().with_context(||format!("{source}:{}: GTF exon record",line_number+1))?;
    }
    for t in &mut out {t.exons.sort_unstable();}
    Ok(out)
}

/// Compact per-intron read sequence window around a splice junction, extracted during BAM
/// ingestion for read-level Myers/Hyyrö junction mending and flanking base-match scoring.
///
/// Flanking window geometry (`WIDE = 42 bp`, `RIGHT = 10 bp`) follows WEFT's `Reads::outwards` /
/// `Reads::right` design (Alexander Tarashansky, OpenEvidence, https://github.com/openevidence/weft,
/// MIT License).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct IntronFlank {
    /// Genomic start of the left aligned anchor (`<= donor`, at most `WIDE` bp before donor).
    pub left_ref: i64,
    /// Genomic end of the right aligned anchor (`>= acceptor`, at most `WIDE` bp after acceptor).
    pub right_ref: i64,
    /// Uppercase read bases spanning `[left_ref .. donor) ++ [acceptor .. right_ref)` (`<= 128` bp).
    pub piece: Vec<u8>,
    /// Offset in `piece` separating the left exon bases from the right exon bases.
    pub split: u8,
    /// Contiguous ungapped `M/=/X` read bases immediately left of the junction (capped at 10).
    pub left_clean: u8,
    /// Contiguous ungapped `M/=/X` read bases immediately right of the junction (capped at 10).
    pub right_clean: u8,
}

/// One primary alignment reduced to its exon blocks and end evidence, in genomic orientation.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct AlignedRead {
    pub chrom_id: usize,
    pub is_reverse: bool,
    /// Raw minimap2 `ts:A` tag ('+' / '-') when present (read-relative by default).
    pub ts: Option<char>,
    /// Genomic transcript strand from `XS:A` ('+' / '-') when present (e.g., Spearfish, STAR, HISAT2, uLTRA).
    #[serde(default)]
    pub xs: Option<char>,
    /// 0-based half-open aligned blocks (introns = gaps between blocks).
    pub blocks: Vec<(i64, i64)>,
    pub mapq: u8,
    pub clip_left: usize,
    pub clip_right: usize,
    /// T-rich soft clip on the left (poly(A) of a reverse-strand transcript).
    pub polya_left: bool,
    /// A-rich soft clip on the right.
    pub polya_right: bool,
    /// Last ≤ 64 soft-clipped bases on the left (reference orientation), for clipped-exon checks
    /// and banded-DP soft-clip tail rescue.
    #[serde(default)]
    pub clip_left_seq: Vec<u8>,
    /// First ≤ 64 soft-clipped bases on the right.
    #[serde(default)]
    pub clip_right_seq: Vec<u8>,
    /// First ≤ 12 aligned read bases at the left end of the alignment (for overhang-tolerant tail rescue).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub end_left_seq: Vec<u8>,
    /// Last ≤ 12 aligned read bases at the right end of the alignment.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub end_right_seq: Vec<u8>,
    /// Per-intron flanking read windows (`len == blocks.len().saturating_sub(1)` when sequence is present).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub intron_flanks: Vec<IntronFlank>,
}

impl AlignedRead {
    pub fn span(&self) -> (i64, i64) {
        (self.blocks[0].0, self.blocks.last().unwrap().1)
    }
    pub fn is_spliced(&self) -> bool {
        self.blocks.len() > 1
    }
    /// Transcript strand in genomic terms from alignment strand tags (`ts:A` or `XS:A`).
    ///
    /// When `ts:A` is present (minimap2), `ts_is_relative_to_read` interprets `ts:+` as "transcript
    /// on the same strand as the read". Otherwise, when `XS:A` is present (Spearfish, STAR, HISAT2,
    /// uLTRA), its value (`'+'` / `'-'`) is already the genomic transcript strand directly.
    /// Returns `None` when neither tag is present.
    pub fn strand(&self, ts_is_relative_to_read: bool) -> Option<char> {
        if let Some(ts) = self.ts {
            if matches!(ts, '+' | '-') {
                let same = ts == '+';
                let read_forward = !self.is_reverse;
                let forward = if ts_is_relative_to_read { same == read_forward } else { same };
                return Some(if forward { '+' } else { '-' });
            }
        }
        if let Some(xs) = self.xs {
            if matches!(xs, '+' | '-') {
                return Some(xs);
            }
        }
        None
    }

    /// W3 (plan M3): transcript strand for locus assignment, resolved in three steps.
    /// 1. the `ts` tag (spliced reads), via [`Self::strand`];
    /// 2. else poly(A) evidence for a `ts`-absent read: a right poly(A) clip implies a forward-strand
    ///    transcript (`+`), a left poly(T) clip a reverse-strand transcript (`-`); if both or neither
    ///    are present the poly(A) evidence is ambiguous and this step yields nothing;
    /// 3. else, only for a `forward`-oriented library, the read's own alignment orientation.
    ///
    /// Returns `None` (unknown) when no step resolves the strand.
    pub fn resolved_strand(&self, ts_is_relative_to_read: bool, forward_orientation: bool) -> Option<char> {
        if let Some(st) = self.strand(ts_is_relative_to_read) {
            return Some(st);
        }
        match (self.polya_right, self.polya_left) {
            (true, false) => return Some('+'),
            (false, true) => return Some('-'),
            _ => {}
        }
        if forward_orientation {
            return Some(if self.is_reverse { '-' } else { '+' });
        }
        None
    }
}

pub struct BamReads {
    pub chroms: Vec<String>,
    pub reads: Vec<AlignedRead>,
    pub n_skipped: usize,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct BamReadStats {
    pub skipped_total: usize,
    pub skipped_zero_reference_blocks: usize,
    pub block_level_alignment: bool,
}

#[derive(Debug)]
struct ZeroReferenceBlock;
impl std::fmt::Display for ZeroReferenceBlock {
    fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result {
        write!(f,"CIGAR contains an unsupported zero-reference exon block")
    }
}
impl std::error::Error for ZeroReferenceBlock {}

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

/// W4(a): poly(A)/poly(T) evidence in the soft-clip window adjacent to the alignment.
///
/// `window` is the up-to-30 bp of soft clip immediately next to the aligned segment: `clip_right_seq`
/// (first bases of the right clip) for a 3' poly(A), `clip_left_seq` (last bases of the left clip) for
/// a 5' poly(T). Untrimmed sequencing adapter, when present, lies *further* from the alignment, so it
/// occupies the distal end of the window (or beyond it). Evidence is flagged when the longest
/// alignment-adjacent prefix of the window whose `base` fraction is at least `min_frac` is at least
/// `min_clip` long. This detects a genuine terminal homopolymer run even when the window also catches
/// a few adapter bases past the run (e.g. a 20 bp tail inside the 30 bp window), which the old
/// whole-soft-clip fraction test missed: on ONT, 50+ bp of untrimmed adapter dilutes the whole-clip
/// `base` fraction far below `min_frac` on all but ~0.1% of reads.
fn polya_evidence(window: &[u8], base: u8, p: &PolyAParams) -> bool {
    let mut hit = 0usize;
    let mut best = 0usize;
    for (i, b) in window.iter().enumerate() {
        if b.to_ascii_uppercase() == base {
            hit += 1;
        }
        let len = i + 1;
        if hit as f64 >= p.min_frac * len as f64 {
            best = len;
        }
    }
    best >= p.min_clip
}

/// Reads all primary alignments with MAPQ ≥ `min_mapq` from a coordinate-sorted BAM.
pub fn read_bam(path: &FsPath, min_mapq: u8, polya: PolyAParams) -> Result<BamReads> {
    read_bam_with_threads(path, min_mapq, polya, 0)
}

/// Reads a sorted BAM, using `threads` BGZF inflater workers (0 = synchronous).
/// Parallel decoding also uses one input helper thread, in addition to the caller.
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
    let mut reader = bam::io::reader::Builder.build_from_path(path).with_context(|| format!("open {}", path.display()))?;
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
    let (chroms,stats)=for_each_read_with_stats(path,min_mapq,polya,threads,&mut f)?;
    Ok((chroms,stats.skipped_total))
}

pub fn for_each_read_with_stats<F: FnMut(AlignedRead)>(path: &FsPath, min_mapq: u8, polya: PolyAParams, threads: usize, mut f: F) -> Result<(Vec<String>, BamReadStats)> {
    try_for_each_read_with_stats(path,min_mapq,polya,threads,|r|{f(r);Ok(())})
}

/// Fallible consumer: stop ingestion immediately on the first downstream failure.
pub fn try_for_each_read_with_stats<F: FnMut(AlignedRead)->Result<()>>(path:&FsPath,min_mapq:u8,polya:PolyAParams,threads:usize,mut f:F)->Result<(Vec<String>,BamReadStats)> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    if let Some(workers) = std::num::NonZeroUsize::new(threads) {
        let decoder = noodles::bgzf::io::MultithreadedReader::with_worker_count(workers, file);
        read_alignments(bam::io::Reader::from(decoder), min_mapq, polya, &mut f)
    } else {
        let decoder = noodles::bgzf::io::Reader::new(file);
        read_alignments(bam::io::Reader::from(decoder), min_mapq, polya, &mut f)
    }.with_context(|| format!("read coordinate-sorted BAM {}", path.display()))
}

/// Check every mapped record before MAPQ/primary filtering. The header's sort-order
/// claim is insufficient: the locus sweep cannot recover reads after retiring a locus.
fn read_alignments<R: Read, F: FnMut(AlignedRead)->Result<()>>(mut reader: bam::io::Reader<R>, min_mapq: u8, polya: PolyAParams, f: &mut F) -> Result<(Vec<String>, BamReadStats)> {
    let header = reader.read_header()?;
    let block_level = detect_block_level_alignment(&header);
    if block_level {
        tracing::info!("detected block-level CIGAR alignment in BAM header; using block-boundary intron flank extraction");
    }
    let chroms: Vec<String> = header.reference_sequences().keys().map(|k| k.to_str_lossy().into_owned()).collect();
    let ts_tag = Tag::from(*b"ts");
    let xs_tag = Tag::from(*b"XS");
    let mut n_skipped = 0usize;
    let mut n_zero_reference = 0usize;
    let mut previous: Option<(usize, i64)> = None;
    for (record_index, rec) in reader.records().enumerate() {
        let rec = rec?;
        let flags = rec.flags();
        if flags.is_unmapped() {
            n_skipped += 1;
            continue;
        }
        let chrom_id = rec.reference_sequence_id().transpose()?.ok_or_else(|| anyhow!("mapped BAM record {} has no reference sequence", record_index + 1))?;
        let start = rec.alignment_start().transpose()?.ok_or_else(|| anyhow!("mapped BAM record {} has no alignment start", record_index + 1))?;
        anyhow::ensure!(chrom_id < chroms.len(), "mapped BAM record {} has unknown reference index {chrom_id}", record_index + 1);
        let start = usize::from(start) as i64 - 1;
        if let Some((prev_chrom, prev_start)) = previous {
            anyhow::ensure!((chrom_id, start) >= (prev_chrom, prev_start),
                "BAM is not coordinate sorted at record {} ({:?}): {}:{} follows {}:{}; sort the BAM by coordinate before build-loci",
                record_index + 1, rec.name(), chroms[chrom_id], start + 1, chroms[prev_chrom], prev_start + 1);
        }
        previous = Some((chrom_id, start));
        if flags.is_secondary() || flags.is_supplementary() {
            n_skipped += 1;
            continue;
        }
        let mapq = rec.mapping_quality().map(u8::from).unwrap_or(255);
        if mapq < min_mapq {
            n_skipped += 1;
            continue;
        }
        let ops: Vec<_> = rec.cigar().iter().collect::<std::io::Result<Vec<_>>>()?;
        let (blocks, clip_left, clip_right) = match alignment_geometry(&ops, start) {
            Ok(value)=>value,
            Err(error) if error.is::<ZeroReferenceBlock>() => {
                n_zero_reference+=1; n_skipped+=1;
                if n_zero_reference <= 3 {
                    tracing::warn!(record=record_index+1,read=?rec.name(),cigar=?ops,
                        "skipping unsupported zero-reference exon block; splice chains are not merged or invented");
                }
                continue;
            }
            Err(error)=>return Err(error).with_context(|| format!("BAM record {} ({:?})", record_index+1,rec.name())),
        };
        let seq = rec.sequence();
        let n = seq.len();
        anyhow::ensure!(n == 0 || clip_left + clip_right <= n, "BAM record {} has soft clips longer than its sequence", record_index + 1);
        const KEEP_CLIP: usize = 64;
        const KEEP_POLYA: usize = 30;
        const KEEP_END_IN: usize = 12;
        let seq_bytes: Vec<u8> = if n > 0 && (clip_left > 0 || clip_right > 0 || blocks.len() > 1) {
            seq.iter().map(|b| b.to_ascii_uppercase()).collect()
        } else {
            Vec::new()
        };
        let clip_left_seq: Vec<u8> = if clip_left > 0 && !seq_bytes.is_empty() {
            seq_bytes[clip_left.saturating_sub(KEEP_CLIP)..clip_left].to_vec()
        } else {
            Vec::new()
        };
        let clip_right_seq: Vec<u8> = if clip_right > 0 && n >= clip_right && !seq_bytes.is_empty() {
            let start_r = n - clip_right;
            seq_bytes[start_r..(start_r + KEEP_CLIP).min(n)].to_vec()
        } else {
            Vec::new()
        };
        let end_left_seq: Vec<u8> = if !seq_bytes.is_empty() && clip_left < n.saturating_sub(clip_right) {
            let aligned_end = n - clip_right;
            seq_bytes[clip_left..(clip_left + KEEP_END_IN).min(aligned_end)].to_vec()
        } else {
            Vec::new()
        };
        let end_right_seq: Vec<u8> = if !seq_bytes.is_empty() && clip_left < n.saturating_sub(clip_right) {
            let aligned_end = n - clip_right;
            let lo = aligned_end.saturating_sub(KEEP_END_IN).max(clip_left);
            seq_bytes[lo..aligned_end].to_vec()
        } else {
            Vec::new()
        };
        let intron_flanks = if blocks.len() > 1 && !seq_bytes.is_empty() {
            if block_level {
                extract_intron_flanks_block_level(&ops, start, &seq_bytes)
            } else {
                extract_intron_flanks(&ops, start, &seq_bytes)
            }
        } else {
            Vec::new()
        };
        // W4(a): test poly(A)/poly(T) on the <=KEEP_POLYA bp clip window adjacent to the alignment,
        // not the whole soft clip. See polya_evidence.
        let polya_left_win = &clip_left_seq[clip_left_seq.len().saturating_sub(KEEP_POLYA)..];
        let polya_right_win = &clip_right_seq[..clip_right_seq.len().min(KEEP_POLYA)];
        let polya_left = polya_evidence(polya_left_win, b'T', &polya);
        let polya_right = polya_evidence(polya_right_win, b'A', &polya);
        let ts = parse_strand_tag(rec.data().get(&ts_tag));
        let xs = parse_strand_tag(rec.data().get(&xs_tag));
        f(AlignedRead {
            chrom_id,
            is_reverse: flags.is_reverse_complemented(),
            ts,
            xs,
            blocks,
            mapq,
            clip_left,
            clip_right,
            polya_left,
            polya_right,
            clip_left_seq,
            clip_right_seq,
            end_left_seq,
            end_right_seq,
            intron_flanks,
        }).with_context(||format!("consume BAM record {} ({:?})",record_index+1,rec.name()))?;
    }
    if n_zero_reference > 0 { tracing::warn!(skipped_zero_reference_blocks=n_zero_reference,"unsupported alignment summary"); }
    Ok((chroms, BamReadStats { skipped_total:n_skipped,skipped_zero_reference_blocks:n_zero_reference, block_level_alignment: block_level }))
}

/// Parse a SAM `ts` or `XS` strand tag, accepting both standard `A` (char, e.g. `ts:A:+`) and
/// `Z` (1-byte string, e.g. `ts:Z:+` as emitted in several ENCODE long-read BAMs).
fn parse_strand_tag(val: Option<std::io::Result<Value<'_>>>) -> Option<char> {
    match val {
        Some(Ok(Value::Character(c))) if matches!(c as char, '+' | '-') => Some(c as char),
        Some(Ok(Value::String(s))) if s.len() == 1 && matches!(s[0] as char, '+' | '-') => {
            Some(s[0] as char)
        }
        _ => None,
    }
}

/// Lightweight Pass-1 probe of the first `max_spliced` primary spliced reads in a BAM for
/// library-level splice-strand contamination detection (e.g. unoriented cDNA aligned with
/// `minimap2 -u f`, adapted from Confluence v2.1 `src/sketch/long_read.rs`, MIT License).
pub struct SplicedProbeRead {
    pub chrom_id: usize,
    pub is_reverse: bool,
    pub ts: Option<char>,
    pub xs: Option<char>,
    pub blocks: Vec<(i64, i64)>,
}

pub fn sample_spliced_reads_for_strand_probe(
    path: &FsPath,
    min_mapq: u8,
    max_spliced: usize,
) -> Result<Vec<SplicedProbeRead>> {
    if max_spliced == 0 {
        return Ok(Vec::new());
    }
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut reader = bam::io::Reader::new(BufReader::new(file));
    let header = reader.read_header()?;
    // If the reference has primary chromosomes (>= 1 Mb), skip small spike-in contigs (< 500 kb)
    // during the Pass-1 probe so SIRV/ERCC contigs placed first in the header never skew it.
    let ref_lens: Vec<usize> = header
        .reference_sequences()
        .values()
        .map(|rs| usize::from(rs.length()))
        .collect();
    let skip_small = ref_lens.iter().any(|&l| l >= 1_000_000);
    let ts_tag = Tag::from(*b"ts");
    let xs_tag = Tag::from(*b"XS");
    let mut out = Vec::with_capacity(max_spliced.min(4096));
    for rec in reader.records() {
        let rec = rec?;
        let flags = rec.flags();
        if flags.is_unmapped() || flags.is_secondary() || flags.is_supplementary() {
            continue;
        }
        let mapq = rec.mapping_quality().map(u8::from).unwrap_or(255);
        if mapq < min_mapq {
            continue;
        }
        let Some(Ok(chrom_id)) = rec.reference_sequence_id() else { continue };
        if skip_small && ref_lens.get(chrom_id).copied().unwrap_or(0) < 500_000 {
            continue;
        }
        let Some(Ok(start_pos)) = rec.alignment_start() else { continue };
        let start = usize::from(start_pos) as i64 - 1;
        let ops: Vec<_> = rec.cigar().iter().collect::<std::io::Result<Vec<_>>>()?;
        let Ok((blocks, _, _)) = alignment_geometry(&ops, start) else { continue };
        if blocks.len() < 2 {
            continue;
        }
        let ts = parse_strand_tag(rec.data().get(&ts_tag));
        let xs = parse_strand_tag(rec.data().get(&xs_tag));
        out.push(SplicedProbeRead {
            chrom_id,
            is_reverse: flags.is_reverse_complemented(),
            ts,
            xs,
            blocks,
        });
        if out.len() >= max_spliced {
            break;
        }
    }
    Ok(out)
}

/// Detect whether the BAM carries block-level exon CIGARs (e.g. `spearfish map-spliced --base-level blocks`),
/// where each exon block's net length difference is emitted as a single trailing `I`/`D` before `N`.
///
/// Primary signal: any `@PG` header record whose `DS` (description) field contains the token
/// `base-level=blocks` (explicitly returning `false` if `base-level=edits` or `base-level=affine`).
/// Fallback for legacy `spearfish map-spliced` BAMs written before `DS:base-level=...` existed:
/// a `spearfish` `@PG` record whose `CL` invokes `map-spliced` without `--base-level edits|affine`.
pub fn detect_block_level_alignment(header: &noodles::sam::Header) -> bool {
    use noodles::sam::header::record::value::map::program::tag as pg_tag;

    let mut saw_explicit_base_level = false;
    let mut legacy_spearfish_blocks = false;

    for (id, pg) in header.programs().as_ref().iter() {
        let id_str = id.to_str_lossy();
        let name_str = pg
            .other_fields()
            .get(&pg_tag::NAME)
            .map(|v| v.to_str_lossy())
            .unwrap_or_default();
        let desc_str = pg
            .other_fields()
            .get(&pg_tag::DESCRIPTION)
            .map(|v| v.to_str_lossy())
            .unwrap_or_default();
        let cl_str = pg
            .other_fields()
            .get(&pg_tag::COMMAND_LINE)
            .map(|v| v.to_str_lossy())
            .unwrap_or_default();

        // 1. Authoritative `@PG` `DS:` declaration (e.g. `DS:base-level=blocks`).
        for tok in desc_str.split(|c: char| c.is_whitespace() || c == ';' || c == ',') {
            let t = tok.trim();
            if t.eq_ignore_ascii_case("base-level=blocks") {
                return true;
            }
            if t.eq_ignore_ascii_case("base-level=edits")
                || t.eq_ignore_ascii_case("base-level=affine")
            {
                saw_explicit_base_level = true;
            }
        }

        // 2. Fallback for pre-DS `spearfish map-spliced` BAM headers.
        let is_spearfish = id_str.to_ascii_lowercase().starts_with("spearfish")
            || name_str.to_ascii_lowercase().starts_with("spearfish");
        if is_spearfish && !cl_str.is_empty() {
            let tokens: Vec<&str> = cl_str.split_whitespace().collect();
            if tokens.contains(&"map-spliced") {
                let mut mode: Option<&str> = None;
                for i in 0..tokens.len() {
                    if let Some(val) = tokens[i].strip_prefix("--base-level=") {
                        mode = Some(val);
                    } else if tokens[i] == "--base-level" {
                        if let Some(val) = tokens.get(i + 1) {
                            mode = Some(val);
                        }
                    }
                }
                match mode {
                    None => legacy_spearfish_blocks = true,
                    Some(m) if m.eq_ignore_ascii_case("blocks") => legacy_spearfish_blocks = true,
                    Some(_) => saw_explicit_base_level = true,
                }
            }
        }
    }

    !saw_explicit_base_level && legacy_spearfish_blocks
}

type AlignmentGeometry = (Vec<(i64, i64)>, usize, usize);

/// CIGAR clips are in reference orientation. Hard clipping can enclose a soft
/// clip at either end and consumes no stored sequence bases.
fn alignment_geometry(ops: &[Op], start: i64) -> Result<AlignmentGeometry> {
    let left_index = ops.iter().position(|op| op.kind() != Kind::HardClip);
    let right_index = ops.iter().rposition(|op| op.kind() != Kind::HardClip);
    let (mut clip_left, mut clip_right) = (0, 0);
    let (mut pos, mut cur) = (start, start);
    let mut blocks = Vec::new();
    for (k, op) in ops.iter().enumerate() {
        match op.kind() {
            Kind::Match | Kind::SequenceMatch | Kind::SequenceMismatch | Kind::Deletion => pos += op.len() as i64,
            Kind::Skip => {
                if pos <= cur { return Err(ZeroReferenceBlock.into()); }
                blocks.push((cur, pos));
                pos += op.len() as i64;
                cur = pos;
            }
            Kind::SoftClip if Some(k) == left_index => clip_left = op.len(),
            Kind::SoftClip if Some(k) == right_index => clip_right = op.len(),
            Kind::SoftClip => anyhow::bail!("CIGAR has an internal soft clip"),
            Kind::Insertion | Kind::HardClip | Kind::Pad => {}
        }
    }
    if pos <= cur { return Err(ZeroReferenceBlock.into()); }
    blocks.push((cur, pos));
    Ok((blocks, clip_left, clip_right))
}

/// Extract per-intron flanking read windows for Myers/Hyyrö junction mending and flanking base-match
/// scoring (window geometry adapted from WEFT `reads.hpp`, MIT License).
fn extract_intron_flanks(ops: &[Op], start: i64, seq: &[u8]) -> Vec<IntronFlank> {
    const WIDE: i64 = 42; // NEAR (32) + BESIDE (10)
    const MAX_HALF_READ: usize = 64; // ensures left + right <= 128 (u128 Myers limit)
    const RIGHT_CAP: usize = 10;

    let mut skips: Vec<(usize, i64, i64, usize)> = Vec::new();
    let (mut rx, mut ry) = (start, 0usize);
    for (k, op) in ops.iter().enumerate() {
        let len = op.len();
        match op.kind() {
            Kind::Match | Kind::SequenceMatch | Kind::SequenceMismatch => {
                rx += len as i64;
                ry += len;
            }
            Kind::Deletion => rx += len as i64,
            Kind::Insertion | Kind::SoftClip => ry += len,
            Kind::Skip => {
                skips.push((k, rx, rx + len as i64, ry));
                rx += len as i64;
            }
            Kind::HardClip | Kind::Pad => {}
        }
    }

    let mut out = Vec::with_capacity(skips.len());
    let nseq = seq.len();
    for &(op_idx, donor, acceptor, junc_y) in &skips {
        // Walk left from `op_idx - 1` up to WIDE genomic bp (tracking the last aligned M/=/X anchor).
        let (mut cx, mut cy) = (donor, junc_y as i64);
        let (mut lx, mut ly) = (donor, junc_y);
        let target_l = donor - WIDE;
        let mut left_clean = 0usize;
        let mut still_clean_l = true;
        for j in (0..op_idx).rev() {
            if cx <= target_l {
                break;
            }
            let len = ops[j].len();
            match ops[j].kind() {
                Kind::Match | Kind::SequenceMatch | Kind::SequenceMismatch => {
                    if still_clean_l {
                        left_clean = (left_clean + len).min(RIGHT_CAP);
                    }
                    let step = (len as i64).min(cx - target_l);
                    cx -= step;
                    cy -= step;
                    if cx >= 0 && cy >= 0 && (junc_y as i64 - cy) as usize <= MAX_HALF_READ {
                        lx = cx;
                        ly = cy as usize;
                    } else {
                        break;
                    }
                }
                Kind::Deletion => {
                    still_clean_l = false;
                    cx -= len as i64;
                }
                Kind::Insertion => {
                    still_clean_l = false;
                    cy -= len as i64;
                }
                Kind::Skip | Kind::SoftClip | Kind::HardClip => break,
                Kind::Pad => {}
            }
        }

        // Walk right from `op_idx + 1` up to WIDE genomic bp.
        let (mut cx, mut cy) = (acceptor, junc_y as i64);
        let (mut rx_end, mut ry_end) = (acceptor, junc_y);
        let target_r = acceptor + WIDE;
        let mut right_clean = 0usize;
        let mut still_clean_r = true;
        for op in &ops[(op_idx + 1)..] {
            if cx >= target_r {
                break;
            }
            let len = op.len();
            match op.kind() {
                Kind::Match | Kind::SequenceMatch | Kind::SequenceMismatch => {
                    if still_clean_r {
                        right_clean = (right_clean + len).min(RIGHT_CAP);
                    }
                    let step = (len as i64).min(target_r - cx);
                    cx += step;
                    cy += step;
                    if cy <= nseq as i64 && (cy - junc_y as i64) as usize <= MAX_HALF_READ {
                        rx_end = cx;
                        ry_end = cy as usize;
                    } else {
                        break;
                    }
                }
                Kind::Deletion => {
                    still_clean_r = false;
                    cx += len as i64;
                }
                Kind::Insertion => {
                    still_clean_r = false;
                    cy += len as i64;
                }
                Kind::Skip | Kind::SoftClip | Kind::HardClip => break,
                Kind::Pad => {}
            }
        }

        let (piece, split) = if ly <= junc_y && junc_y <= ry_end && ry_end <= nseq && ry_end - ly <= 128 {
            (seq[ly..ry_end].to_vec(), (junc_y - ly) as u8)
        } else {
            (Vec::new(), 0)
        };
        let lc = left_clean.min(split as usize) as u8;
        let rc = right_clean.min(piece.len().saturating_sub(split as usize)) as u8;
        out.push(IntronFlank {
            left_ref: lx,
            right_ref: rx_end,
            piece,
            split,
            left_clean: lc,
            right_clean: rc,
        });
    }
    out
}

/// Extract per-intron flanking read windows from block-level CIGARs (e.g. `spearfish map-spliced
/// --base-level blocks`), where each exon block emits one `M` run followed by a single trailing `I`
/// or `D` for the block's net length difference. Because the cumulative query/reference offsets at
/// every splice skip (`N`) are exact, we slice up to `WIDE` bases immediately left and right of the
/// splice junction in both reference and read coordinates without letting the synthetic block-end
/// `I`/`D` zero out `left_clean` or shift the donor sequence window.
fn extract_intron_flanks_block_level(ops: &[Op], start: i64, seq: &[u8]) -> Vec<IntronFlank> {
    const WIDE: usize = 42;
    const MAX_HALF_READ: usize = 64;
    const RIGHT_CAP: usize = 10;

    // Partition CIGAR into exon blocks `(ref_start, ref_end, query_start, query_end)`.
    let mut exon_blocks: Vec<(i64, i64, usize, usize)> = Vec::new();
    let (mut rx, mut ry) = (start, 0usize);
    let mut b_rs = start;
    let mut b_qs: Option<usize> = None;
    for op in ops {
        let len = op.len();
        match op.kind() {
            Kind::SoftClip => {
                ry += len;
            }
            Kind::Match | Kind::SequenceMatch | Kind::SequenceMismatch => {
                if b_qs.is_none() {
                    b_qs = Some(ry);
                }
                rx += len as i64;
                ry += len;
            }
            Kind::Deletion => {
                if b_qs.is_none() {
                    b_qs = Some(ry);
                }
                rx += len as i64;
            }
            Kind::Insertion => {
                if b_qs.is_none() {
                    b_qs = Some(ry);
                }
                ry += len;
            }
            Kind::Skip => {
                let qs = b_qs.unwrap_or(ry);
                exon_blocks.push((b_rs, rx, qs, ry));
                rx += len as i64;
                b_rs = rx;
                b_qs = Some(ry);
            }
            Kind::HardClip | Kind::Pad => {}
        }
    }
    let qs = b_qs.unwrap_or(ry);
    exon_blocks.push((b_rs, rx, qs, ry));

    if exon_blocks.len() < 2 {
        return Vec::new();
    }
    let nseq = seq.len();
    let mut out = Vec::with_capacity(exon_blocks.len() - 1);
    for w in exon_blocks.windows(2) {
        let (l_rs, donor, l_qs, l_qe) = w[0];
        let (acceptor, r_re, r_qs, r_qe) = w[1];
        let junc_y = l_qe;
        if junc_y != r_qs || junc_y > nseq || donor <= l_rs || r_re <= acceptor {
            out.push(IntronFlank {
                left_ref: donor,
                right_ref: acceptor,
                piece: Vec::new(),
                split: 0,
                left_clean: 0,
                right_clean: 0,
            });
            continue;
        }
        let lt_l = (donor - l_rs) as usize;
        let lq_l = l_qe - l_qs;
        let lt_r = (r_re - acceptor) as usize;
        let lq_r = r_qe - r_qs;

        let w_l = WIDE.min(lt_l).min(lq_l).min(MAX_HALF_READ).min(junc_y);
        let w_r = WIDE.min(lt_r).min(lq_r).min(MAX_HALF_READ).min(nseq - junc_y);
        let ly = junc_y - w_l;
        let ry_end = junc_y + w_r;
        let (piece, split) = if ry_end <= nseq && ry_end - ly <= 128 {
            (seq[ly..ry_end].to_vec(), w_l as u8)
        } else {
            (Vec::new(), 0)
        };
        let lc = w_l.min(RIGHT_CAP).min(split as usize) as u8;
        let rc = w_r.min(RIGHT_CAP).min(piece.len().saturating_sub(split as usize)) as u8;
        out.push(IntronFlank {
            left_ref: donor - w_l as i64,
            right_ref: acceptor + w_r as i64,
            piece,
            split,
            left_clean: lc,
            right_clean: rc,
        });
    }
    out
}

#[cfg(test)]
mod ingestion_tests {
    #[test]
    fn transcript_ids_cannot_merge_different_loci_strands_or_genes() {
        let exon=|chrom:&str,strand:&str,gene:&str,start:u32|format!("{chrom}\ttest\texon\t{start}\t{}\t.\t{strand}\t.\ttranscript_id \"tx\"; {gene}\n",start+10);
        let first=exon("chr1","+","gene_id \"g1\";",101);
        for second in [exon("chr2","+","gene_id \"g1\";",301),exon("chr1","-","gene_id \"g1\";",301),exon("chr1","+","gene_id \"g2\";",301)] {
            let text=first.clone()+&second;
            let error=format!("{:#}",super::read_gtf_records(text.as_bytes(),"fixture.gtf").unwrap_err());
            assert!(error.contains("fixture.gtf:2") && error.contains("transcript tx") && error.contains("conflicting"),"{error}");
        }
        // Missing optional gene attributes do not fabricate a conflict; exon order remains genomic.
        let text=exon("chr1","+","",301)+&first;
        let got=super::read_gtf_records(text.as_bytes(),"fixture.gtf").unwrap();
        assert_eq!(got.len(),1);assert_eq!(got[0].gene,"g1");assert_eq!(got[0].exons,vec![(100,111),(300,311)]);
    }

    use super::*;
    use noodles::sam::{self, alignment::{RecordBuf, record::{Flags, MappingQuality}, record_buf::Sequence}};
    use noodles::sam::alignment::io::Write as _;
    use noodles::sam::header::record::value::{Map, map::ReferenceSequence};

    fn record(chrom: usize, start: usize, mapq: u8, flags: Flags, ops: &[Op], seq: &[u8]) -> RecordBuf {
        RecordBuf::builder()
            .set_reference_sequence_id(chrom)
            .set_alignment_start(noodles::core::Position::new(start).unwrap())
            .set_mapping_quality(MappingQuality::new(mapq).unwrap())
            .set_flags(flags)
            .set_cigar(ops.iter().copied().collect())
            .set_sequence(Sequence::from(seq))
            .build()
    }

    fn ingest(records: &[RecordBuf]) -> Result<Vec<AlignedRead>> {
        Ok(ingest_counted(records)?.0)
    }

    fn ingest_counted(records: &[RecordBuf]) -> Result<(Vec<AlignedRead>,BamReadStats)> {
        let header = sam::Header::builder()
            .add_reference_sequence("chr1", Map::<ReferenceSequence>::new(10000.try_into().unwrap()))
            .add_reference_sequence("chr2", Map::<ReferenceSequence>::new(10000.try_into().unwrap()))
            .build();
        let mut writer = bam::io::Writer::from(Vec::new());
        writer.write_header(&header)?;
        for rec in records {
            writer.write_alignment_record(&header, rec)?;
        }
        let bytes = writer.into_inner();
        let mut out = Vec::new();
        let (_,stats)=read_alignments(bam::io::Reader::from(bytes.as_slice()), 10, PolyAParams::default(), &mut |r| {out.push(r);Ok(())})?;
        Ok((out,stats))
    }

    #[test]
    fn fallible_consumer_stops_before_reading_the_next_record() {
        let header=sam::Header::builder().add_reference_sequence("chr1",Map::<ReferenceSequence>::new(std::num::NonZeroUsize::new(10_000).unwrap())).build();
        let mut writer=bam::io::Writer::from(Vec::new());writer.write_header(&header).unwrap();
        let ops=[Op::new(Kind::Match,100)];
        for r in [record(0,1001,60,Flags::empty(),&ops,&[b'C';100]),record(0,101,60,Flags::empty(),&ops,&[b'C';100])] {writer.write_alignment_record(&header,&r).unwrap();}
        let bytes=writer.into_inner();let mut calls=0;
        let error=read_alignments(bam::io::Reader::from(bytes.as_slice()),0,PolyAParams::default(),&mut |_| {calls+=1;anyhow::bail!("downstream reference failure")}).unwrap_err();
        let text=format!("{error:#}");assert_eq!(calls,1);assert!(text.contains("downstream reference failure") && !text.contains("not coordinate sorted"));
    }

    #[test]
    fn hard_clips_enclose_soft_clips_on_both_ends() {
        let ops = [Op::new(Kind::HardClip, 5), Op::new(Kind::SoftClip, 10), Op::new(Kind::Match, 100),
            Op::new(Kind::SoftClip, 12), Op::new(Kind::HardClip, 7)];
        let seq = [vec![b'T'; 10], vec![b'C'; 100], vec![b'A'; 12]].concat();
        for flags in [Flags::empty(), Flags::REVERSE_COMPLEMENTED] {
            let reads = ingest(&[record(0, 101, 60, flags, &ops, &seq)]).unwrap();
            let r = &reads[0];
            assert_eq!(r.blocks, vec![(100, 200)]);
            assert_eq!((r.clip_left, r.clip_right), (10, 12));
            assert!(r.polya_left && r.polya_right);
            assert_eq!(r.clip_left_seq, vec![b'T'; 10]);
            assert_eq!(r.clip_right_seq, vec![b'A'; 12]);
        }
    }

    #[test]
    fn polya_window_flags_adjacent_tail_diluted_by_adapter() {
        // W4(a): poly(A) is detected on the clip window adjacent to the alignment, not the whole
        // soft clip. Right clip = 20 A's (the 3' poly(A) tail) then 60 bp of non-A adapter.
        let p = PolyAParams::default(); // min_clip 8, min_frac 0.8
        let mut clip = vec![b'A'; 20];
        clip.extend(std::iter::repeat_n(b'C', 60));
        // Regression case: the OLD whole-soft-clip rule tested all 80 bases, 20/80 = 0.25 < 0.8, so
        // it missed this genuine tail. (This is exactly the ONT failure the change fixes.)
        let whole_frac = clip.iter().filter(|&&b| b == b'A').count() as f64 / clip.len() as f64;
        assert!(whole_frac < p.min_frac, "the whole-clip fraction is below min_frac (the old rule missed it)");
        // NEW rule: test the <=30 bp window adjacent to the alignment (clip_right_seq keeps it).
        const KEEP: usize = 30;
        let window: Vec<u8> = clip.iter().copied().take(KEEP).collect();
        assert!(polya_evidence(&window, b'A', &p), "adjacent poly(A) tail must be flagged");
        // An adapter-only window carries no poly(A) evidence.
        let adapter: Vec<u8> = std::iter::repeat_n(b'C', KEEP).collect();
        assert!(!polya_evidence(&adapter, b'A', &p));
        // Poly(T) on a left window, diluted by downstream non-T bases, is flagged for T.
        let left: Vec<u8> = std::iter::repeat_n(b'T', 12).chain(std::iter::repeat_n(b'G', 18)).collect();
        assert!(polya_evidence(&left, b'T', &p));
        // A run shorter than min_clip is not evidence.
        let short: Vec<u8> = std::iter::repeat_n(b'A', 5).chain(std::iter::repeat_n(b'C', 25)).collect();
        assert!(!polya_evidence(&short, b'A', &p));
    }

    #[test]
    fn resolved_strand_uses_ts_then_polya_then_orientation() {
        // Helper: a read with the given ts / poly(A) / orientation flags.
        let mk = |ts: Option<char>, is_reverse: bool, polya_right: bool, polya_left: bool| AlignedRead {
            chrom_id: 0, is_reverse, ts, xs: None, blocks: vec![(100, 200)], mapq: 60, clip_left: 0, clip_right: 0,
            polya_right, polya_left, clip_left_seq: vec![], clip_right_seq: vec![],
            end_left_seq: vec![], end_right_seq: vec![], intron_flanks: vec![],
        };
        // ts present wins over everything (ts relative to read; forward read, ts:+ -> '+').
        assert_eq!(mk(Some('+'), false, false, true).resolved_strand(true, false), Some('+'));
        assert_eq!(mk(Some('-'), false, true, false).resolved_strand(true, false), Some('-'));
        // ts absent: right poly(A) -> '+', left poly(T) -> '-'.
        assert_eq!(mk(None, false, true, false).resolved_strand(true, false), Some('+'));
        assert_eq!(mk(None, true, false, true).resolved_strand(true, false), Some('-'));
        // ts absent, poly(A) on both ends or neither -> ambiguous -> unknown under unstranded.
        assert_eq!(mk(None, false, true, true).resolved_strand(true, false), None);
        assert_eq!(mk(None, false, false, false).resolved_strand(true, false), None);
        // forward-oriented library resolves a still-unknown read by alignment orientation.
        assert_eq!(mk(None, false, false, false).resolved_strand(true, true), Some('+'));
        assert_eq!(mk(None, true, false, false).resolved_strand(true, true), Some('-'));
        assert_eq!(mk(None, false, true, true).resolved_strand(true, true), Some('+')); // both -> orientation
        // poly(A) evidence still beats orientation when it is unambiguous.
        assert_eq!(mk(None, false, false, true).resolved_strand(true, true), Some('-'));
        // XS:A genomic strand tag (Spearfish, STAR, HISAT2, uLTRA) works directly regardless of read orientation.
        for is_rev in [false, true] {
            let r_plus = AlignedRead { xs: Some('+'), ..mk(None, is_rev, false, false) };
            let r_minus = AlignedRead { xs: Some('-'), ..mk(None, is_rev, false, false) };
            assert_eq!(r_plus.strand(true), Some('+'));
            assert_eq!(r_plus.resolved_strand(true, false), Some('+'));
            assert_eq!(r_minus.strand(true), Some('-'));
            assert_eq!(r_minus.resolved_strand(true, false), Some('-'));
        }
    }

    #[test]
    fn xs_tag_ingested_from_bam_records() {
        use noodles::sam::alignment::record_buf::data::field::Value as BufValue;
        let ops = [Op::new(Kind::Match, 50), Op::new(Kind::Skip, 200), Op::new(Kind::Match, 50)];
        let mut rec_fwd = record(0, 101, 60, Flags::empty(), &ops, &[b'A'; 100]);
        rec_fwd.data_mut().insert(Tag::from(*b"XS"), BufValue::Character(b'-'));
        let mut rec_rev = record(0, 201, 60, Flags::REVERSE_COMPLEMENTED, &ops, &[b'A'; 100]);
        rec_rev.data_mut().insert(Tag::from(*b"XS"), BufValue::Character(b'+'));
        let reads = ingest(&[rec_fwd, rec_rev]).unwrap();
        assert_eq!(reads.len(), 2);
        assert_eq!(reads[0].ts, None);
        assert_eq!(reads[0].xs, Some('-'));
        assert_eq!(reads[0].strand(true), Some('-'));
        assert_eq!(reads[1].ts, None);
        assert_eq!(reads[1].xs, Some('+'));
        assert_eq!(reads[1].strand(true), Some('+'));
    }

    #[test]
    fn ts_z_and_xs_z_string_strand_tags_are_parsed() {
        use noodles::sam::alignment::record_buf::data::field::Value as BufValue;
        let ops = [Op::new(Kind::Match, 50), Op::new(Kind::Skip, 200), Op::new(Kind::Match, 50)];
        let mut r1 = record(0, 101, 60, Flags::empty(), &ops, &[b'A'; 100]);
        r1.data_mut().insert(Tag::from(*b"ts"), BufValue::from("+"));
        let mut r2 = record(0, 201, 60, Flags::REVERSE_COMPLEMENTED, &ops, &[b'A'; 100]);
        r2.data_mut().insert(Tag::from(*b"ts"), BufValue::from("+"));
        let mut r3 = record(0, 301, 60, Flags::empty(), &ops, &[b'A'; 100]);
        r3.data_mut().insert(Tag::from(*b"XS"), BufValue::from("-"));
        let reads = ingest(&[r1, r2, r3]).unwrap();
        assert_eq!(reads[0].ts, Some('+'));
        assert_eq!(reads[0].strand(true), Some('+'));
        assert_eq!(reads[1].ts, Some('+'));
        assert_eq!(reads[1].strand(true), Some('-'));
        assert_eq!(reads[2].xs, Some('-'));
        assert_eq!(reads[2].strand(true), Some('-'));
    }

    #[test]
    fn descending_coordinate_is_rejected_before_any_alignment_filter() {
        let ops = [Op::new(Kind::Match, 100)];
        for (mapq, flags) in [(60, Flags::empty()), (0, Flags::empty()),
            (60, Flags::SECONDARY), (60, Flags::SUPPLEMENTARY)] {
            let records = [record(0, 1001, 60, Flags::empty(), &ops, &[b'C'; 100]),
                record(0, 101, mapq, flags, &ops, &[b'C'; 100])];
            assert!(ingest(&records).unwrap_err().to_string().contains("not coordinate sorted"));
            let ascending = [records[1].clone(), records[0].clone()];
            assert!(ingest(&ascending).is_ok());
        }
    }

    #[test]
    fn mapq0_primary_kept_secondary_and_supplementary_always_excluded() {
        // W1 (plan M1): the default --min-mapq is 0, so a MAPQ-0 primary alignment (e.g. a paralog
        // multi-mapper) is retained, while secondary and supplementary alignments are excluded no
        // matter their MAPQ. Raising --min-mapq to 1 drops the MAPQ-0 primary again.
        let ops=[Op::new(Kind::Match,100)];
        let ingest_at=|min_mapq:u8|->Vec<AlignedRead> {
            let header=sam::Header::builder()
                .add_reference_sequence("chr1",Map::<ReferenceSequence>::new(10000.try_into().unwrap()))
                .build();
            let mut writer=bam::io::Writer::from(Vec::new());
            writer.write_header(&header).unwrap();
            for rec in [record(0,101,0,Flags::empty(),&ops,&[b'C';100]),          // MAPQ-0 primary
                        record(0,201,60,Flags::SECONDARY,&ops,&[b'C';100]),        // secondary, high MAPQ
                        record(0,301,60,Flags::SUPPLEMENTARY,&ops,&[b'C';100]),    // supplementary, high MAPQ
                        record(0,401,60,Flags::empty(),&ops,&[b'C';100])] {        // MAPQ-60 primary control
                writer.write_alignment_record(&header,&rec).unwrap();
            }
            let bytes=writer.into_inner();
            let mut out=Vec::new();
            read_alignments(bam::io::Reader::from(bytes.as_slice()),min_mapq,PolyAParams::default(),&mut |r| {out.push(r);Ok(())}).unwrap();
            out
        };
        // Default: keep both primaries (one at MAPQ 0), exclude the secondary and supplementary.
        let kept=ingest_at(0);
        assert_eq!(kept.len(),2,"MAPQ-0 primary and MAPQ-60 primary are kept; secondary/supplementary dropped");
        assert_eq!(kept.iter().filter(|r| r.mapq==0).count(),1,"the MAPQ-0 primary is retained at min_mapq 0");
        assert!(kept.iter().all(|r| r.blocks==vec![(100,200)] || r.blocks==vec![(400,500)]));
        // min_mapq 1 drops the MAPQ-0 primary; secondary/supplementary still excluded.
        let strict=ingest_at(1);
        assert_eq!(strict.len(),1,"only the MAPQ-60 primary survives min_mapq 1");
        assert_eq!(strict[0].mapq,60);
    }

    #[test]
    fn reference_order_uses_header_and_equal_positions_are_valid() {
        let ops = [Op::new(Kind::Match, 100)];
        let a = record(0, 101, 60, Flags::empty(), &ops, &[b'C'; 100]);
        let b = record(1, 1, 60, Flags::empty(), &ops, &[b'C'; 100]);
        assert_eq!(ingest(&[a.clone(), a.clone(), b.clone()]).unwrap().len(), 3);
        assert!(ingest(&[b, a]).unwrap_err().to_string().contains("not coordinate sorted"));
    }

    #[test]
    fn only_reference_skip_splits_exon_blocks() {
        let ops = [Op::new(Kind::Match, 20), Op::new(Kind::Deletion, 10), Op::new(Kind::Match, 20),
            Op::new(Kind::Skip, 100), Op::new(Kind::Match, 30)];
        assert_eq!(alignment_geometry(&ops, 100).unwrap(), (vec![(100, 150), (250, 280)], 0, 0));
        assert!(alignment_geometry(&[Op::new(Kind::SoftClip, 10)], 0).is_err());
        assert!(alignment_geometry(&[Op::new(Kind::Match, 5), Op::new(Kind::SoftClip, 10), Op::new(Kind::Match, 5)], 0).is_err());
    }

    #[test]
    fn insertion_only_exon_is_counted_and_skipped_without_merging_junctions() {
        // Valid CIGAR pattern observed in ONT_simulated_read_9502671: N100IN.
        let ops=[Op::new(Kind::Match,10),Op::new(Kind::Skip,50),Op::new(Kind::Insertion,100),Op::new(Kind::Skip,25),Op::new(Kind::Match,10)];
        let bad=record(0,101,60,Flags::empty(),&ops,&[b'C';120]);
        let good=record(0,1001,60,Flags::empty(),&[Op::new(Kind::Match,100)],&[b'C';100]);
        let (reads,stats)=ingest_counted(&[bad.clone(),good.clone()]).unwrap();
        assert_eq!(reads.len(),1); assert_eq!(reads[0].blocks,vec![(1000,1100)]);
        assert_eq!(stats.skipped_zero_reference_blocks,1); assert_eq!(stats.skipped_total,1);
        assert!(ingest_counted(&[good,bad]).unwrap_err().to_string().contains("not coordinate sorted"));
    }

    #[test]
    fn detect_block_level_alignment_from_pg_ds_and_legacy_cl() {
        use noodles::sam::header::record::value::map::{Program, program::tag as pg_tag};

        let make_header = |id: &str, pn: &str, cl: Option<&str>, ds: Option<&str>| -> sam::Header {
            let mut b = Map::<Program>::builder();
            b = b.insert(pg_tag::NAME, pn);
            if let Some(c) = cl {
                b = b.insert(pg_tag::COMMAND_LINE, c);
            }
            if let Some(d) = ds {
                b = b.insert(pg_tag::DESCRIPTION, d);
            }
            sam::Header::builder()
                .add_reference_sequence("chr1", Map::<ReferenceSequence>::new(10000.try_into().unwrap()))
                .add_program(id, b.build().unwrap())
                .build()
        };

        // Authoritative DS:base-level=... declarations
        assert!(detect_block_level_alignment(&make_header("spearfish", "spearfish", Some("spearfish map-spliced"), Some("base-level=blocks"))));
        assert!(!detect_block_level_alignment(&make_header("spearfish", "spearfish", Some("spearfish map-spliced"), Some("base-level=edits"))));
        assert!(!detect_block_level_alignment(&make_header("spearfish", "spearfish", Some("spearfish map-spliced"), Some("base-level=affine"))));
        // DS works even with empty CL (library API)
        assert!(detect_block_level_alignment(&make_header("spearfish", "spearfish", None, Some("base-level=blocks"))));
        // Legacy spearfish map-spliced CL fallback (before DS existed)
        assert!(detect_block_level_alignment(&make_header("spearfish", "spearfish", Some("spearfish map-spliced --preset hifi idx fq"), None)));
        assert!(detect_block_level_alignment(&make_header("spearfish", "spearfish", Some("spearfish map-spliced --base-level blocks idx fq"), None)));
        assert!(!detect_block_level_alignment(&make_header("spearfish", "spearfish", Some("spearfish map-spliced --base-level affine idx fq"), None)));
        assert!(!detect_block_level_alignment(&make_header("spearfish", "spearfish", Some("spearfish map-spliced --base-level=edits idx fq"), None)));
        // Non-spearfish aligners default to base-level
        assert!(!detect_block_level_alignment(&make_header("minimap2", "minimap2", Some("minimap2 -ax splice ref.fa reads.fq"), None)));
    }

    #[test]
    fn block_level_intron_flanks_ignore_trailing_block_indels() {
        use noodles::sam::header::record::value::map::{Program, program::tag as pg_tag};

        // Construct a spliced read with spearfish `--base-level blocks` CIGAR:
        // 10S 80M 3I 200N 60M 2D 5S (total query len = 10 + 80 + 3 + 60 + 5 = 158; junc_y = 93).
        // Donor = 100 + 80 = 180; Acceptor = 180 + 200 = 380.
        let ops = [
            Op::new(Kind::SoftClip, 10),
            Op::new(Kind::Match, 80),
            Op::new(Kind::Insertion, 3),
            Op::new(Kind::Skip, 200),
            Op::new(Kind::Match, 60),
            Op::new(Kind::Deletion, 2),
            Op::new(Kind::SoftClip, 5),
        ];
        // Fill sequence with recognizable bases around junc_y = 93:
        // [51..93] = 'C' (42 bases left of donor, with last 3 bases = "GGG" to verify no 3 bp shift!)
        // [93..135] = 'T' (42 bases right of acceptor)
        let mut seq = vec![b'A'; 158];
        for b in &mut seq[51..90] { *b = b'C'; }
        for b in &mut seq[90..93] { *b = b'G'; }
        for b in &mut seq[93..135] { *b = b'T'; }
        let rec = record(0, 101, 60, Flags::empty(), &ops, &seq);

        let run_with_ds = |ds: &str| -> (Vec<AlignedRead>, BamReadStats) {
            let pg = Map::<Program>::builder()
                .insert(pg_tag::NAME, "spearfish")
                .insert(pg_tag::DESCRIPTION, ds)
                .build()
                .unwrap();
            let header = sam::Header::builder()
                .add_reference_sequence("chr1", Map::<ReferenceSequence>::new(10000.try_into().unwrap()))
                .add_program("spearfish", pg)
                .build();
            let mut writer = bam::io::Writer::from(Vec::new());
            writer.write_header(&header).unwrap();
            writer.write_alignment_record(&header, &rec).unwrap();
            let bytes = writer.into_inner();
            let mut out = Vec::new();
            let (_, stats) = read_alignments(
                bam::io::Reader::from(bytes.as_slice()),
                0,
                PolyAParams::default(),
                &mut |r| { out.push(r); Ok(()) },
            ).unwrap();
            (out, stats)
        };

        // Under base-level mode, the 3I immediately before 200N zeroes left_clean and shifts donor flank.
        let (reads_base, stats_base) = run_with_ds("base-level=affine");
        assert!(!stats_base.block_level_alignment);
        assert_eq!(reads_base[0].intron_flanks[0].left_clean, 0);

        // Under block-level mode, isobath detects DS:base-level=blocks and extracts exact unshifted
        // donor/acceptor flanks directly around junc_y = 93 with full left_clean = right_clean = 10.
        let (reads_blk, stats_blk) = run_with_ds("base-level=blocks");
        assert!(stats_blk.block_level_alignment);
        let f = &reads_blk[0].intron_flanks[0];
        assert_eq!(f.left_ref, 180 - 42);
        assert_eq!(f.right_ref, 380 + 42);
        assert_eq!(f.split, 42);
        assert_eq!(f.left_clean, 10);
        assert_eq!(f.right_clean, 10);
        assert_eq!(&f.piece[39..42], b"GGG", "donor-adjacent bases must not be shifted by trailing 3I");
        assert_eq!(&f.piece[42..45], b"TTT", "acceptor-adjacent bases must start at junc_y");
    }
}
