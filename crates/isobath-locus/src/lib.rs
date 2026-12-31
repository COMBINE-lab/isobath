//! Real-locus construction: annotated transcripts + aligned reads → segment graph, read chains,
//! read classes, and annotated paths, all in transcript orientation (segment 0 is 5'-most).

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use isobath_graph::{EdgeKind, GraphExport, Path, SegId, Segment, SpliceGraph};
use isobath_reads::io::{AlignedRead, Transcript};
use isobath_reads::{collapse, collapse_cells_ext, ReadClass, ReadObs};

pub type ExonCoords = Vec<(i64, i64)>;
pub type AnnotatedOriginalExons = Vec<(String, ExonCoords)>;
pub type PhasedJunctionPair = (SegId, SegId, SegId, SegId, u32, bool);

mod junction_correction;
pub mod cohort;
pub mod mend;
pub mod slide;
pub mod splice_cal;
pub mod tails;
pub use junction_correction::{JunctionCorrectionAudit,JunctionCorrectionMapping};
fn default_junction_correction_ratio()->f64 {5.0}

fn legacy_observation_version() -> u32 { 1 }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LocusParams {
    /// 2 preserves physical endpoint cells for the normalized joint likelihood; 1 is legacy.
    #[serde(default = "legacy_observation_version")]
    pub observation_version: u32,
    /// Optional alignment preprocessing: clip only outward terminal overruns inward to a nearby
    /// admissible transcript end. Does not change original coordinate summaries. 0 disables.
    #[serde(default)]
    pub end_overhang_tol: i64,
    /// Optional whole-junction correction on original mapped reads, before independent site snapping.
    #[serde(default)]
    pub junction_correction_tol:i64,
    /// A target needs at least this multiple of original source support (source minimum two reads).
    #[serde(default = "default_junction_correction_ratio")]
    pub junction_correction_ratio:f64,
    /// R4.1: gate whole-junction correction by splice-site dinucleotide motifs (requires genome
    /// sequence). Non-canonical sources merge into canonical/annotated targets at
    /// `junction_correction_ratio`; canonical sources require `junction_correction_canonical_ratio`.
    #[serde(default)]
    pub junction_correction_motif_gated: bool,
    /// R4.1: target/source raw-read support ratio required when both source and target carry
    /// canonical splice dinucleotides under `junction_correction_motif_gated` (default 20.0, <5%).
    #[serde(default = "default_junction_correction_canonical_ratio")]
    pub junction_correction_canonical_ratio: f64,
    /// Reads required for an unannotated junction to enter the graph.
    pub min_junction_reads: u32,
    /// Additionally, an unannotated junction needs at least this fraction of the locus's spliced
    /// reads (guards against alignment noise at high depth).
    pub min_junction_frac: f64,
    /// Reads required for a read-start cluster to become an admissible 5' end.
    pub min_start_reads: u32,
    /// A read-end peak becomes an admissible end when its count is at least this many times the
    /// local background (read ends per window within ±`bg_span` bp, the peak window excluded).
    pub min_peak_enrichment: f64,
    /// Half-width (bp) of the local background window around a peak.
    pub bg_span: i64,
    /// Half-width (bp) excluded around the peak when measuring the background (a genuine TSS has a
    /// downstream tail of short truncations that must not count as background).
    pub bg_exclude: i64,
    /// Admissibility rule for read-end peaks: "fraction" (peak count ≥ `min_start_frac` /
    /// `min_end_frac` of the largest peak in the locus; the v14 rule) or "enrichment" (peak count
    /// ≥ `min_peak_enrichment` × local background per window).
    pub end_rule: String,
    /// Fraction of the largest start peak required under the "fraction" rule.
    pub min_start_frac: f64,
    /// Poly(A)-tailed reads required for a read-end cluster to become an admissible 3' end.
    pub min_polya_reads: u32,
    /// Poly(A) fraction of the largest poly(A) end cluster required for a read-end cluster.
    pub min_polya_frac: f64,
    /// Read-end clusters without poly(A) evidence become admissible 3' ends with at least this
    /// many reads and `min_end_frac` of the largest end cluster (protocols without poly(A) tails).
    pub min_end_reads: u32,
    pub min_end_frac: f64,
    /// Maximum shift when snapping a read junction to a known splice site.
    pub snap_tol: i64,
    /// Window for clustering read ends.
    pub end_window: i64,
    /// Read 5'/3' ends within this distance of an admissible transcript end are snapped to it, so
    /// that a read ending a few bases short of a TES counts as ending at the TES.
    pub end_snap_tol: i64,
    /// Distance at which a read-end cluster is treated as the same site as an annotated transcript
    /// end, and so discarded in favour of the annotated coordinate. Kept separate from
    /// `end_snap_tol`, which absorbs alignment jitter when attaching a read to an admissible end:
    /// that wants to be generous, while this wants to be strict, because a novel isoform whose end
    /// lies a little way from an annotated one is exactly the case worth keeping.
    pub end_cluster_tol: i64,
    /// Whether `ts:+` means "transcript on the same strand as the read".
    pub ts_relative_to_read: bool,
    /// A read junction (d, a) is treated as ambiguous with any annotated junction (d+δ, a+δ),
    /// 0 < |δ| ≤ `ambig_shift`, i.e. the same intron placed a few bases away. 0 disables.
    pub ambig_shift: i64,
    /// A soft clip of at least this many bases at a read end that lies on a splice site (excluding
    /// poly(A) clips at the 3' end) marks a clipped short terminal exon: the end is neither a
    /// transcript-end observation nor evidence for an end cluster.
    pub min_clip_continues: usize,
    /// A read's terminal segment is dropped from its chain when the read covers it by fewer than
    /// this many bases and the read end is not at an annotated transcript end (alignment overrun
    /// into a neighbouring micro-segment). 0 disables.
    #[serde(default)]
    pub min_terminal_overlap: i64,
    /// Read-end clusters within this distance of a splice site do not become admissible ends
    /// (reads that lost a short terminal exon pile up at the next splice site). 0 disables.
    #[serde(default)]
    pub end_splice_tol: i64,
    /// Probability that an observed unannotated junction is an alignment error rather than a real
    /// intron. When positive, every read carrying such a junction also gets the chain it would have
    /// had if the aligner had read through instead, weighted by this rate, so the read supports the
    /// transcripts it would support under the corrected alignment instead of falling to the
    /// background. 0 disables.
    #[serde(default)]
    pub junction_error: f64,
    /// Tolerance (bp) for the clipped-exon test: a clipped read end up to this far into the intron
    /// next to a splice site is tested against the exon on the other side of that junction, with
    /// the intronic overhang taken into account. 0 = use `snap_tol` and exact positions.
    #[serde(default)]
    pub clip_site_tol: i64,
    /// W2a: normalize a raw read intron to a slide-equivalent annotated intron before independent
    /// site snapping (requires the genome). A slide is not a distinct splice event, so this needs no
    /// support threshold. On by default; disable only for ablation.
    #[serde(default = "default_true")]
    pub slide_equivalent: bool,
    /// W2b: a raw splice site within this many bp of an annotated site snaps to it regardless of
    /// support, unless the raw site is itself annotated. 0 disables (annotation-preferred snapping off).
    #[serde(default)]
    pub annot_snap_tol: i64,
    /// W2c: annotated introns shorter than this (bp) cannot be produced by the aligner; collapse them
    /// into the flanking exon for graph construction and read compatibility, emitting the original
    /// annotated coordinates on output. 0 disables.
    #[serde(default)]
    pub min_intron: i64,
    /// W3: `forward`-oriented library. When true, a read with no `ts` tag and no unambiguous poly(A)
    /// evidence takes its alignment orientation as the transcript strand; when false (unstranded,
    /// the default) such a read stays unknown. See `AlignedRead::resolved_strand`.
    #[serde(default)]
    pub library_forward: bool,
    /// R3 phase-4 E1. "legacy" (default) keeps the v14 read-end admission (locus-max `min_start_frac`
    /// / `min_end_frac` fraction rule). "read-anchored" admits any read-end cluster with at least
    /// `end_atom_m` reads (the locus-max fraction rule is dropped for admission), so a real transcript
    /// end supported by a modest pile-up in a deep locus becomes a graph source/sink and its path is
    /// constructible; annotated ends are always admitted and clusters within `end_cluster_tol` of an
    /// annotated end still merge into it. Bit-identical to legacy when "legacy".
    #[serde(default = "default_legacy")]
    pub end_model_kind: String,
    /// R3 phase-4 E1: minimum reads for a read-end cluster to be admitted under "read-anchored".
    #[serde(default = "default_end_atom_m")]
    pub end_atom_m: u32,
    /// R3 phase-7 (Bayesian end model, `--end-anchor bayes`): which graph-source/sink admission the
    /// bayes build uses. "read-anchored" (default) admits read-end clusters exactly as the read-anchored
    /// E1 rule (so bayes on PacBio uses the PacBio discovery graph); "legacy" keeps the v14 fraction
    /// rule (so bayes on ONT uses the same legacy graph as ont-anchored). Only consulted when
    /// `end_model_kind == "bayes"`; every non-bayes build is bit-identical regardless of this field.
    #[serde(default = "default_read_anchored")]
    pub bayes_graph: String,
    /// R4: emit sequence-aware splice motifs, near-slip distance/ratio, 3' downstream genomic
    /// A-richness (internal priming), and consecutive-junction phasing pairs on BuiltLocus.
    /// Default false preserves exact R3 loci.jsonl bit-identity.
    #[serde(default)]
    pub seq_meta: bool,
    /// R4.3: annotation-free de novo mode flag. Enables terminal-exon boundary-end completeness
    /// fallback on unannotated loci without altering novel-locus behavior in guided runs.
    #[serde(default)]
    pub denovo_boundary_fallback: bool,
    /// v0.3: read-level 128-bit Myers/Hyyrö annotated junction mending and micro-exon rescue
    /// (adapted from WEFT `mend.hpp`, MIT License).
    #[serde(default)]
    pub mend_junctions: bool,
    /// v0.3: sequence-aware splice-junction calibration using flanking base matches, direct-repeat
    /// microhomology, and sibling-slip denoising (adapted from WEFT `likeness.hpp`/`slips.hpp`, MIT License).
    #[serde(default)]
    pub splice_cal: bool,
    /// v0.3: banded-DP soft-clipped terminal-exon rescue across supported introns
    /// (adapted from WEFT `tails.hpp`, MIT License).
    #[serde(default)]
    pub rescue_tails: bool,
    /// v0.3: admit a fallback boundary end for any spliced novel terminal exon with >= 2 unclipped
    /// reads and no admitted end cluster on that exon (extends `denovo_boundary_fallback` to guided
    /// novel terminal exons).
    #[serde(default)]
    pub novel_terminal_end_fallback: bool,
    /// v0.4: require spliced overhangs to beat unspliced continuation into the intron on
    /// both sides (adapted from WEFT v0.16.0 `reads.hpp::beyond`, MIT License).
    #[serde(default)]
    pub check_unspliced_beyond: bool,
    /// v0.5: set automatically by Pass-1 library splice-strand probing when non-canonical
    /// (`>= 8%`) or antisense-flipped (`>= 5%`) junction contamination is detected
    /// (adapted from Confluence v2.1, MIT License).
    #[serde(default)]
    pub library_noncanon_noise: bool,
}

fn default_true() -> bool { true }
fn default_legacy() -> String { "legacy".to_string() }
fn default_read_anchored() -> String { "read-anchored".to_string() }
fn default_end_atom_m() -> u32 { 3 }
fn default_junction_correction_canonical_ratio() -> f64 { 20.0 }

impl Default for LocusParams {
    fn default() -> Self {
        Self { observation_version: 2, end_overhang_tol: 0, junction_correction_tol:0, junction_correction_ratio:5.0, junction_correction_motif_gated: false, junction_correction_canonical_ratio: 20.0, min_junction_reads: 2, min_junction_frac: 0.002, min_start_reads: 5, min_start_frac: 0.05, end_rule: "fraction".to_string(), min_peak_enrichment: 5.0, bg_span: 600, bg_exclude: 100, min_polya_reads: 3, min_polya_frac: 0.01, min_end_reads: 5, min_end_frac: 0.05, snap_tol: 5, end_window: 20, end_snap_tol: 50, end_cluster_tol: 50, ts_relative_to_read: true, ambig_shift: 0, min_clip_continues: 10, min_terminal_overlap: 0, end_splice_tol: 0, clip_site_tol: 0, junction_error: 0.0, slide_equivalent: true, annot_snap_tol: 0, min_intron: 0, library_forward: false, end_model_kind: "legacy".to_string(), end_atom_m: 3, bayes_graph: "read-anchored".to_string(), seq_meta: false, denovo_boundary_fallback: false, mend_junctions: false, splice_cal: false, rescue_tails: false, novel_terminal_end_fallback: false, check_unspliced_beyond: false, library_noncanon_noise: false }
    }
}

/// A strand-specific cluster of overlapping annotated transcripts.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LocusSpec {
    pub id: String,
    pub chrom: String,
    pub strand: char,
    pub start: i64,
    pub end: i64,
    /// Indices into the transcript list.
    pub transcripts: Vec<usize>,
}

/// Clusters transcripts into loci by span overlap on the same (chrom, strand).
pub fn cluster_loci(transcripts: &[Transcript]) -> Vec<LocusSpec> {
    let mut by_key: FxHashMap<(String, char), Vec<usize>> = FxHashMap::default();
    for (i, t) in transcripts.iter().enumerate() {
        if t.exons.is_empty() || t.strand == '.' {
            continue;
        }
        by_key.entry((t.chrom.clone(), t.strand)).or_default().push(i);
    }
    let mut keys: Vec<_> = by_key.keys().cloned().collect();
    keys.sort();
    let mut out = Vec::new();
    for key in keys {
        let mut idx = by_key.remove(&key).unwrap();
        idx.sort_by_key(|&i| transcripts[i].span());
        let mut cur: Option<LocusSpec> = None;
        for i in idx {
            let (s, e) = transcripts[i].span();
            match cur.as_mut() {
                Some(l) if s < l.end => {
                    l.end = l.end.max(e);
                    l.transcripts.push(i);
                }
                _ => {
                    if let Some(l) = cur.take() {
                        out.push(l);
                    }
                    cur = Some(LocusSpec { id: String::new(), chrom: key.0.clone(), strand: key.1, start: s, end: e, transcripts: vec![i] });
                }
            }
        }
        if let Some(l) = cur.take() {
            out.push(l);
        }
    }
    for (k, l) in out.iter_mut().enumerate() {
        l.id = format!("L{k}_{}_{}_{}_{}", l.chrom, l.strand, l.start, l.end);
    }
    out
}

/// Ancillary raw-coordinate evidence attached to the endpoint it actually snapped to. The chain
/// is the snapped chain, not the physical fitting chain; neither this record nor its quantile
/// changes a likelihood cell. Quantiles are p10 at genomic-low ends and p90 at genomic-high ends.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct EndRefinement {
    pub chain: Vec<SegId>,
    pub target: SegId,
    pub is_start: bool,
    pub n_reads: u32,
    pub raw_quantile: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct JunctionSeqMeta {
    pub from: SegId,
    pub to: SegId,
    /// Strand-aware splice dinucleotide class: 0=GT-AG, 1=GC-AG, 2=AT-AC, 3=NonCanonical, 4=Unknown.
    pub motif: u8,
    /// Genomic bp distance |d-d'| + |a-a'| to the nearest annotated junction (0 if annotated, u16::MAX if none).
    pub nearest_annot_dist: u16,
    /// Support of nearest annotated junction divided by this junction's support (0.0 if annotated or none).
    pub nearest_annot_ratio: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct EndSeqMeta {
    pub seg: SegId,
    /// Fraction of genomic A ('+' strand) or T ('-' strand) in the 20 bp immediately downstream of the 3' end.
    pub downstream_a_frac: f32,
    /// Longest contiguous genomic A (or T on '-') homopolymer run in that 20 bp downstream window.
    pub max_a_run: u8,
    /// Zero-parameter upstream [-40, -10] bp canonical poly(A) signal hexamer log-odds
    /// (`AATAAA`: +2.2, `ATTAAA`: +1.6, 11 canonical variants: +0.8, else 0.0).
    /// Adapted from Confluence `FastaPriors` (MIT License) / Beaudoing et al. (2000) / Tian et al. (2005).
    #[serde(default)]
    pub pas_logodds: f32,
    /// True when downstream [0, +25] bp contains >= 6 A in an 8 bp window or >= 12 A in an 18 bp
    /// window (T on '-' strand) AND no canonical upstream PAS hexamer is present (internal priming).
    /// Adapted from Confluence `FastaPriors::internal_priming_atract_penalty` (MIT License).
    #[serde(default)]
    pub internal_priming_atract: bool,
}

/// Classify a genomic intron `(d, a)` (0-based half-open, `d < a`) on `forward` strand.
/// Returns 0=GT-AG, 1=GC-AG, 2=AT-AC, 3=NonCanonical, 4=Unknown.
pub fn classify_splice_motif(g: &LocusSequence, d: i64, a: i64, forward: bool) -> u8 {
    if a - d < 4 { return 4; }
    let (Some(b0), Some(b1), Some(b2), Some(b3)) = (g.base(d), g.base(d + 1), g.base(a - 2), g.base(a - 1)) else {
        return 4;
    };
    if b0 == b'N' || b1 == b'N' || b2 == b'N' || b3 == b'N' { return 4; }
    if forward {
        match (b0, b1, b2, b3) {
            (b'G', b'T', b'A', b'G') => 0,
            (b'G', b'C', b'A', b'G') => 1,
            (b'A', b'T', b'A', b'C') => 2,
            _ => 3,
        }
    } else {
        // Minus strand: revcomp(GT-AG)=CT-AC, revcomp(GC-AG)=CT-GC, revcomp(AT-AC)=GT-AT.
        match (b0, b1, b2, b3) {
            (b'C', b'T', b'A', b'C') => 0,
            (b'C', b'T', b'G', b'C') => 1,
            (b'G', b'T', b'A', b'T') => 2,
            _ => 3,
        }
    }
}

/// Measure downstream genomic A-richness (20 bp immediately downstream of 3' end) to detect internal priming.
/// Returns `Some((a_frac, max_a_run))` when at least 5 genomic bases are available in `g`.
pub fn measure_downstream_a(g: &LocusSequence, pos3: i64, forward: bool) -> Option<(f32, u8)> {
    let target = if forward { b'A' } else { b'T' };
    let (mut n_valid, mut n_a, mut run, mut max_run) = (0u8, 0u8, 0u8, 0u8);
    for k in 0..20i64 {
        let coord = if forward { pos3 + k } else { pos3 - 1 - k };
        if let Some(b) = g.base(coord) {
            if b != b'N' {
                n_valid += 1;
                if b == target {
                    n_a += 1;
                    run += 1;
                    if run > max_run { max_run = run; }
                } else {
                    run = 0;
                }
            } else {
                run = 0;
            }
        } else {
            run = 0;
        }
    }
    if n_valid >= 5 { Some((n_a as f32 / n_valid as f32, max_run)) } else { None }
}

const POLYA_PAS_VARIANTS: [&[u8; 6]; 11] = [
    b"AGTAAA", b"TATAAA", b"CATAAA", b"GATAAA", b"AATATA", b"AATACA", b"AATAGA", b"ACTAAA",
    b"AAGAAA", b"AATGAA", b"TTTAAA",
];

#[inline]
fn rc_base(b: u8) -> u8 {
    match b {
        b'A' => b'T',
        b'T' => b'A',
        b'C' => b'G',
        b'G' => b'C',
        _ => b'N',
    }
}

/// Measure zero-parameter FASTA 3'-end poly(A) signal (PAS) hexamer log-odds in `[-40, -10]` bp
/// upstream of `pos3` on the transcript strand, and upstream-PAS-gated internal-priming A-tract
/// flag in `[0, +25]` bp downstream (`>= 6 A` in 8 bp or `>= 12 A` in 18 bp, only when no canonical
/// upstream PAS hexamer is present).
///
/// # Attribution
/// Hexamer weights (`AATAAA`: `+2.2`, `ATTAAA`: `+1.6`, 11 canonical variants: `+0.8`) and the
/// upstream-PAS-gated `[0, +25]` bp A-tract rule are adapted from **Confluence**
/// (`src/boundary/priors.rs::FastaPriors`, Carlos Guzman, <https://github.com/allthingsgenome/confluence>,
/// MIT License), grounded in Beaudoing et al. (2000, *Genome Res.* 10:1001–1010) and Tian et al.
/// (2005, *Nucleic Acids Res.* 33:201–212).
pub fn measure_pas_and_atract(g: &LocusSequence, pos3: i64, forward: bool) -> (f32, bool) {
    let mut up = [0u8; 30];
    let mut up_len = 0usize;
    let mut up_ok = true;
    for k in 0..30i64 {
        let b = if forward {
            g.base(pos3 - 40 + k)
        } else {
            g.base(pos3 + 39 - k).map(rc_base)
        };
        match b {
            Some(base) => {
                up[up_len] = base;
                up_len += 1;
            }
            None => {
                up_ok = false;
                break;
            }
        }
    }
    let mut pas_logodds = 0.0f32;
    if up_ok && up_len >= 6 {
        for w in up[..up_len].windows(6) {
            if w == b"AATAAA" {
                pas_logodds = 2.2;
                break;
            } else if w == b"ATTAAA" {
                pas_logodds = pas_logodds.max(1.6);
            } else if POLYA_PAS_VARIANTS.iter().any(|&v| v == w) {
                pas_logodds = pas_logodds.max(0.8);
            }
        }
    }
    if pas_logodds > 0.0 {
        return (pas_logodds, false);
    }

    let target = if forward { b'A' } else { b'T' };
    let mut down = [0u8; 25];
    let mut n_down = 0usize;
    for k in 0..25i64 {
        let coord = if forward { pos3 + k } else { pos3 - 1 - k };
        if let Some(b) = g.base(coord) {
            down[n_down] = u8::from(b == target);
            n_down += 1;
        } else {
            break;
        }
    }
    let mut is_atract = false;
    if n_down >= 8 {
        for w in down[..n_down].windows(8) {
            if w.iter().copied().sum::<u8>() >= 6 {
                is_atract = true;
                break;
            }
        }
    }
    if !is_atract && n_down >= 18 {
        for w in down[..n_down].windows(18) {
            if w.iter().copied().sum::<u8>() >= 12 {
                is_atract = true;
                break;
            }
        }
    }
    (0.0, is_atract)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BuiltLocus {
    /// Observation/graph schema. Legacy files cannot be fitted by the corrected endpoint model.
    #[serde(default = "legacy_observation_version")]
    pub observation_version: u32,
    /// Directional terminal-overhang preprocessing tolerance used for the fitting coordinates.
    #[serde(default)]
    pub end_overhang_tol: i64,
    /// Number of accepted reads whose fitting endpoint was clipped by that preprocessing.
    #[serde(default)]
    pub n_end_overhang_corrected: usize,
    /// Original raw-support map and outcome of optional whole-junction preprocessing.
    /// None means disabled or absent in an older graph; fitting/calibration use the corrected classes.
    #[serde(default,skip_serializing_if = "Option::is_none")]
    pub junction_correction:Option<JunctionCorrectionAudit>,
    pub spec: LocusSpec,
    /// Exact ancillary read support keyed by the snapped target segment, independently of the
    /// physical fitting chain: (segment, is_5prime, reads, polyA_reads). None marks old exports.
    #[serde(default)]
    pub end_support: Option<Vec<(SegId, bool, u32, u32)>>,
    /// Endpoint-identity-safe raw refinement evidence. None marks older exports whose physical
    /// class flags cannot identify the target endpoint and must not drive coordinate refinement.
    #[serde(default)]
    pub end_refinements: Option<Vec<EndRefinement>>,
    /// Segments in transcript order with genomic coordinates.
    pub graph: GraphExport,
    pub classes: Vec<ReadClass>,
    /// (transcript id, path) for annotated transcripts representable in the graph.
    pub annotated_paths: Vec<(String, Path)>,
    /// W2c: for annotated transcripts whose intron chain was collapsed (a sub-`min_intron` intron
    /// removed) for graph construction, the original annotated exon coordinates, so output can emit
    /// them verbatim. None (and omitted) when no micro-intron collapse applied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotated_original_exons: Option<AnnotatedOriginalExons>,
    pub n_reads: usize,
    pub n_unassignable: usize,
    pub n_paths: f64,
    /// Refined coordinates for read-derived transcript ends, as (position in the graph, position the
    /// reads agree on). The graph is built on the first so that clustering stays robust; a reported
    /// transcript ending here is emitted at the second, which is the better estimate of where the
    /// molecule ended. Annotated ends are exact already and do not appear.
    #[serde(default)]
    pub end_refine: Vec<(i64, i64)>,
    /// R4: per-junction splice motif and near-slip metadata (present when built with --seq-meta).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub junction_seq_meta: Option<Vec<JunctionSeqMeta>>,
    /// R4: per-sink downstream genomic A-richness metadata (present when built with --seq-meta).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_seq_meta: Option<Vec<EndSeqMeta>>,
    /// R4: consecutive junction pairs `(u1, v1, u2, v2, read_support, annotated)` co-observed in
    /// reads or annotated transcripts (present when built with --seq-meta).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phased_junction_pairs: Option<Vec<PhasedJunctionPair>>,
}

impl BuiltLocus {
    /// Maps genomic exons (sorted, half-open) onto this locus's segments, in transcript order.
    /// Returns None if an internal exon boundary is not a segment boundary or a base is uncovered.
    pub fn path_for_exons(&self, exons: &[(i64, i64)]) -> Option<Path> {
        let forward = self.spec.strand == '+';
        // Segments in genomic order.
        let mut segs: Vec<(i64, i64, SegId)> = self.graph.segments.iter().map(|s| (s.start, s.end, s.id)).collect();
        segs.sort_unstable();
        let seg_at = |pos: i64| -> Option<usize> {
            let i = segs.partition_point(|c| c.1 <= pos);
            if i < segs.len() && segs[i].0 <= pos && pos < segs[i].1 { Some(i) } else { None }
        };
        let mut ids: Vec<SegId> = Vec::new();
        for (k, &(s, e)) in exons.iter().enumerate() {
            let i0 = seg_at(s)?;
            let i1 = seg_at(e - 1)?;
            if k > 0 && segs[i0].0 != s {
                return None;
            }
            if k + 1 < exons.len() && segs[i1].1 != e {
                return None;
            }
            for i in i0..=i1 {
                // Segments must be contiguous in coordinates within an exon.
                if i > i0 && segs[i].0 != segs[i - 1].1 {
                    return None;
                }
                ids.push(segs[i].2);
            }
        }
        if !forward {
            ids.reverse();
        }
        Some(Path(ids))
    }
}

#[derive(Default, Debug, Clone)]
struct EndCluster {
    /// Anchor of the best-scoring window. Segment boundaries and the graph are built on this.
    pos: i64,
    /// Position within the cluster that the most reads share. Reported as the transcript's end,
    /// where it is a better estimate than the window anchor without perturbing the graph.
    mode: i64,
    n: u32,
    n_polya: u32,
    /// Local background: read ends per window within ±bg_span bp, excluding the peak window.
    bg_per_window: f64,
}

/// Peak-based clustering of read-end positions: repeatedly take the position with the most reads,
/// form a cluster from all reads within ±window/2 of it, remove them, and continue while the peak
/// holds at least `min_peak` reads. Unlike single-linkage chaining, a diffuse continuum of
/// truncated ends does not merge into one large pseudo-cluster.
fn cluster_positions(xs: Vec<(i64, bool)>, window: i64, min_peak: u32, bg_span: i64, bg_exclude: i64) -> Vec<EndCluster> {
    let half = (window / 2).max(1);
    let mut counts: FxHashMap<i64, (u32, u32)> = FxHashMap::default();
    for (p, pa) in xs {
        let e = counts.entry(p).or_insert((0, 0));
        e.0 += 1;
        if pa {
            e.1 += 1;
        }
    }
    let mut positions: Vec<i64> = counts.keys().copied().collect();
    positions.sort_unstable();
    let mut alive: Vec<bool> = vec![true; positions.len()];
    let mut out: Vec<EndCluster> = Vec::new();
    loop {
        // Window sums around every alive position; pick the best peak.
        let mut best: Option<(u32, usize)> = None;
        for (i, &p) in positions.iter().enumerate() {
            if !alive[i] {
                continue;
            }
            let mut n = 0u32;
            let mut j = i;
            while j > 0 && positions[j - 1] >= p - half {
                j -= 1;
            }
            while j < positions.len() && positions[j] <= p + half {
                if alive[j] {
                    n += counts[&positions[j]].0;
                }
                j += 1;
            }
            let key = (n, i);
            if best.map(|b| key.0 > b.0 || (key.0 == b.0 && counts[&p].0 > counts[&positions[b.1]].0)).unwrap_or(true) {
                best = Some(key);
            }
        }
        let Some((n, i)) = best else { break };
        if n < min_peak.max(1) {
            break;
        }
        let p = positions[i];
        let mut n_polya = 0u32;
        let mut j = i;
        while j > 0 && positions[j - 1] >= p - half {
            j -= 1;
        }
        // The window sum locates the cluster robustly, but the position the reads most agree on is
        // the better estimate of where the transcript ends, so both are kept: `pos` anchors the
        // segment boundary and the graph, `mode` is the coordinate reported for a transcript ending
        // here. Moving the graph itself onto the mode was measured and costs discovery accuracy.
        let mut mode = p;
        let mut mode_n = 0u32;
        while j < positions.len() && positions[j] <= p + half {
            if alive[j] {
                let (cn, cpa) = counts[&positions[j]];
                n_polya += cpa;
                if cn > mode_n {
                    mode_n = cn;
                    mode = positions[j];
                }
                alive[j] = false;
            }
            j += 1;
        }
        // Local background from all ends (alive or not) within ±bg_span, excluding ±bg_exclude.
        let excl = bg_exclude.max(half);
        let mut bg = 0u32;
        let mut k = positions.partition_point(|&x| x < p - bg_span);
        while k < positions.len() && positions[k] <= p + bg_span {
            let x = positions[k];
            if (x - p).abs() > excl {
                bg += counts[&x].0;
            }
            k += 1;
        }
        let n_windows = ((2 * (bg_span - excl)) as f64 / window as f64).max(1.0);
        out.push(EndCluster { pos: p, mode, n, n_polya, bg_per_window: bg as f64 / n_windows });
    }
    out
}

/// Genomic sequence of a locus region (uppercase), used to recognise clipped terminal exons.
#[derive(Clone, Debug)]
pub struct LocusSequence {
    pub start: i64,
    pub seq: Vec<u8>,
}

impl LocusSequence {
    /// Uppercase genome base at absolute coordinate `i`, or `None` outside the region.
    fn base(&self, i: i64) -> Option<u8> {
        let j = i - self.start;
        if j < 0 || j as usize >= self.seq.len() { None } else { Some(self.seq[j as usize]) }
    }
    fn slice(&self, s: i64, e: i64) -> Option<&[u8]> {
        let (a, b) = (s - self.start, e - self.start);
        if a < 0 || b > self.seq.len() as i64 || a >= b {
            return None;
        }
        Some(&self.seq[a as usize..b as usize])
    }
}

/// Identity between two byte strings of equal length (case-insensitive).
fn identity(a: &[u8], b: &[u8]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let m = a.iter().zip(b).filter(|(x, y)| x.eq_ignore_ascii_case(y)).count();
    m as f64 / a.len() as f64
}

/// Builds one locus. `reads` must already be assigned to this locus (same chrom and strand).
/// `genome`, when given, lets clipped read ends on splice sites be tested against the adjacent
/// exon sequence (clipped short terminal exon vs genuine transcript end).
pub fn build_locus(spec: &LocusSpec, transcripts: &[Transcript], reads: &[&AlignedRead], p: &LocusParams, genome: Option<&LocusSequence>) -> BuiltLocus {
    assert!(p.end_overhang_tol>=0 && (p.end_overhang_tol==0 || p.observation_version==2), "terminal-overhang preprocessing requires a nonnegative tolerance and physical observation version2");
    let original_annotated: Vec<&Transcript> = spec.transcripts.iter().map(|&i| &transcripts[i]).collect();
    // W2c: collapse annotated introns shorter than `min_intron` for graph construction and read
    // compatibility; the original coordinates are retained for verbatim output.
    let collapsed_store: Vec<Transcript> = if p.min_intron > 0 {
        original_annotated.iter().map(|t| Transcript { exons: slide::collapse_short_introns(&t.exons, p.min_intron), ..(*t).clone() }).collect()
    } else { Vec::new() };
    let annotated: Vec<&Transcript> = if p.min_intron > 0 { collapsed_store.iter().collect() } else { original_annotated.clone() };
    let annotated_original_exons: Option<AnnotatedOriginalExons> = if p.min_intron > 0 {
        Some(original_annotated.iter().zip(&collapsed_store)
            .filter(|(o, c)| o.exons != c.exons)
            .map(|(o, _)| (o.id.clone(), o.exons.clone()))
            .collect())
    } else { None };
    let forward = spec.strand == '+';

    // 1. Splice sites and junction support.
    let mut ann_junctions: FxHashSet<(i64, i64)> = FxHashSet::default();
    let mut sites: FxHashSet<i64> = FxHashSet::default();
    for t in &annotated {
        for (d, a) in t.introns() {
            ann_junctions.insert((d, a));
            sites.insert(d);
            sites.insert(a);
        }
    }
    // v0.3: read-level 128-bit Myers/Hyyrö annotated junction mending and micro-exon rescue
    // (adapted from WEFT `mend.hpp`, MIT License).
    let mend_outcome = if p.mend_junctions && !annotated.is_empty() {
        genome.map(|g| mend::LocusMender::new(&annotated).mend_reads(reads, g, true))
    } else {
        None
    };
    let mended_refs = mend_outcome.as_ref().map(|m| {
        reads.iter().zip(&m.reads).map(|(orig, mr)| mr.as_ref().unwrap_or(orig)).collect::<Vec<_>>()
    });
    let reads = mended_refs.as_deref().unwrap_or(reads);

    // v0.3: sequence-aware splice-junction calibration (flanking match bases, direct-repeat
    // microhomology, and sibling-slip denoising; adapted from WEFT `likeness.hpp`/`slips.hpp`, MIT).
    // When enabled with a genome, supersedes blind whole-junction correction.
    let cal_outcome = if p.splice_cal {
        genome.map(|g| {
            let cal_params = splice_cal::CalParams {
                canon_clean_ratio: p.junction_correction_canonical_ratio.max(p.junction_correction_ratio),
                check_unspliced_beyond: p.check_unspliced_beyond,
                library_noncanon_noise: p.library_noncanon_noise,
                ..splice_cal::CalParams::default()
            };
            splice_cal::calibrate_locus_junctions(
                reads,
                mend_outcome.as_ref().map(|m| m.mended_rights.as_slice()),
                &ann_junctions,
                g,
                forward,
                &cal_params,
            )
        })
    } else {
        None
    };
    let cal_refs = cal_outcome.as_ref().map(|c| {
        reads.iter().zip(&c.reads).map(|(orig, cr)| cr.as_ref().unwrap_or(orig)).collect::<Vec<_>>()
    });
    let reads = cal_refs.as_deref().unwrap_or(reads);

    assert!(p.junction_correction_tol>=0 && p.junction_correction_tol<=i64::MAX/4,"junction correction tolerance must be nonnegative and bounded");
    assert!(p.junction_correction_ratio.is_finite() && p.junction_correction_ratio>1.0,"junction correction ratio must be finite and greater than one");
    let correction=if cal_outcome.is_none() && p.junction_correction_tol>0 {
        let motif_gate = if p.junction_correction_motif_gated {
            genome.map(|g| (g, forward, p.junction_correction_canonical_ratio.max(p.junction_correction_ratio)))
        } else {
            None
        };
        Some(junction_correction::correct_with_motifs(reads,&ann_junctions,p.junction_correction_tol,p.junction_correction_ratio,motif_gate))
    } else {None};
    let corrected_refs=correction.as_ref().map(|c|reads.iter().zip(&c.reads).map(|(original,corrected)|corrected.as_ref().unwrap_or(original)).collect::<Vec<_>>());
    let reads=corrected_refs.as_deref().unwrap_or(reads);
    // W2a: slide-equivalent normalization. Rewrite raw read introns that are slide-equivalent to an
    // annotated intron onto the annotated coordinates, before independent site snapping. A slide is
    // provably not a distinct splice event (identical read sequence), so no support threshold applies.
    let ann_junction_vec: Vec<(i64, i64)> = ann_junctions.iter().copied().collect();
    let slid: Option<Vec<Option<AlignedRead>>> = match (p.slide_equivalent, genome) {
        (true, Some(g)) if !ann_junction_vec.is_empty() => Some(reads.iter().map(|r| {
            slide::normalize_blocks(&r.blocks, &ann_junction_vec, |i| g.base(i))
                .map(|blocks| { let mut c = (**r).clone(); c.blocks = blocks; c })
        }).collect()),
        _ => None,
    };
    let slid_refs = slid.as_ref().map(|s| s.iter().zip(reads.iter()).map(|(s, o)| s.as_ref().unwrap_or(*o)).collect::<Vec<_>>());
    let reads: &[&AlignedRead] = slid_refs.as_deref().unwrap_or(reads);
    let (mut corrected_accepted_reads,mut corrected_accepted_junctions)=(0,0);
    // Canonicalize splice sites: every raw read junction side snaps to the annotated site within
    // `snap_tol` if there is one, else to the most-supported raw site within `snap_tol` (ties to the
    // smallest position). Junction support is then counted on canonical junctions.
    let mut raw_counts: FxHashMap<i64, u32> = FxHashMap::default();
    for r in reads {
        for w in r.blocks.windows(2) {
            let j = (w[0].1, w[1].0);
            if cal_outcome.as_ref().is_some_and(|c| c.rejected.contains(&j)) {
                continue;
            }
            *raw_counts.entry(j.0).or_insert(0) += 1;
            *raw_counts.entry(j.1).or_insert(0) += 1;
        }
    }
    // Splice-site canonicalization. A raw site keeps its own position if it is annotated or has at
    // least `min_junction_reads` reads on its own (distinct sites a few bases apart can both be
    // real). Otherwise it snaps to the best site within `snap_tol`: annotated first, then the most
    // supported, then the smallest position, so that scattered weak sites merge onto one.
    let mut site_list: Vec<(i64, u32, bool)> = sites.iter().map(|&x| (x, raw_counts.get(&x).copied().unwrap_or(0), true)).collect();
    for (&x, &n) in &raw_counts {
        if !sites.contains(&x) {
            site_list.push((x, n, false));
        }
    }
    site_list.sort_unstable();
    // Sorted annotated site positions, for W2b annotation-preferred snapping.
    let ann_sites_sorted: Vec<i64> = { let mut v: Vec<i64> = sites.iter().copied().collect(); v.sort_unstable(); v };
    let snap = |x: i64| -> i64 {
        // An annotated site keeps its own coordinate.
        if sites.contains(&x) {
            return x;
        }
        // W2b: a raw site within `annot_snap_tol` of an annotated site snaps to the nearest one,
        // regardless of read support (trades NAGNAG-type alternatives for agreement with annotation).
        if p.annot_snap_tol > 0 {
            let i = ann_sites_sorted.partition_point(|&s| s < x);
            let mut best: Option<i64> = None;
            for cand in [i.checked_sub(1).map(|k| ann_sites_sorted[k]), ann_sites_sorted.get(i).copied()].into_iter().flatten() {
                if (cand - x).abs() <= p.annot_snap_tol && best.map(|b| (cand - x).abs() < (b - x).abs()).unwrap_or(true) {
                    best = Some(cand);
                }
            }
            if let Some(b) = best {
                return b;
            }
        }
        // A strongly supported raw site keeps its own coordinate (distinct sites a few bases apart
        // can both be real).
        if raw_counts.get(&x).copied().unwrap_or(0) >= p.min_junction_reads {
            return x;
        }
        let lo = site_list.partition_point(|s| s.0 < x - p.snap_tol);
        let mut best: Option<(bool, u32, i64)> = None;
        let mut i = lo;
        while i < site_list.len() && site_list[i].0 <= x + p.snap_tol {
            let (pos, n, ann) = site_list[i];
            let key = (ann, n, -pos);
            if best.map(|b| key > b).unwrap_or(true) {
                best = Some(key);
            }
            i += 1;
        }
        best.map(|b| -b.2).unwrap_or(x)
    };
    let mut jsupport: FxHashMap<(i64, i64), u32> = FxHashMap::default();
    for r in reads {
        for w in r.blocks.windows(2) {
            let raw_j = (w[0].1, w[1].0);
            if cal_outcome.as_ref().is_some_and(|c| c.rejected.contains(&raw_j)) {
                continue;
            }
            *jsupport.entry((snap(raw_j.0), snap(raw_j.1))).or_insert(0) += 1;
        }
    }
    let n_spliced = reads.iter().filter(|r| r.blocks.len() > 1).count() as f64;
    let mut supported: FxHashSet<(i64, i64)> = ann_junctions.clone();
    for (j, n) in &jsupport {
        if let Some(ref cal) = cal_outcome {
            if cal.rejected.contains(j) {
                continue;
            }
            if cal.clean_canonical.contains(j) && *n >= p.min_junction_reads {
                supported.insert(*j);
                continue;
            }
        }
        // In severely non-canonical libraries, never allow independent site snapping to synthesize
        // a brand-new unannotated non-canonical junction pair.
        if p.library_noncanon_noise && !ann_junctions.contains(j) {
            if let Some(g) = genome {
                if classify_splice_motif(g, j.0, j.1, forward) == 3 {
                    continue;
                }
            }
        }
        if *n >= p.min_junction_reads && (*n as f64) >= p.min_junction_frac * n_spliced {
            supported.insert(*j);
        }
    }
    let site_list: Vec<i64> = {
        let mut v: Vec<i64> = sites.iter().copied().collect();
        for (d, a) in &supported {
            v.push(*d);
            v.push(*a);
        }
        v.sort_unstable();
        v.dedup();
        v
    };

    // 2. Snap read junctions; drop reads with unsupported or calibration-rejected junctions.
    let mut snapped: Vec<Option<Vec<(i64, i64)>>> = Vec::with_capacity(reads.len());
    let mut n_unassignable = 0usize;
    for r in reads {
        let mut blocks = r.blocks.clone();
        let mut ok = true;
        for k in 0..blocks.len().saturating_sub(1) {
            let (d, a) = (blocks[k].1, blocks[k + 1].0);
            if cal_outcome.as_ref().is_some_and(|c| c.rejected.contains(&(d, a))) {
                ok = false;
                break;
            }
            let (d2, a2) = (snap(d), snap(a));
            if supported.contains(&(d2, a2)) {
                blocks[k].1 = d2;
                blocks[k + 1].0 = a2;
            } else {
                ok = false;
                break;
            }
        }
        if ok && blocks.iter().all(|b| b.1 > b.0) {
            snapped.push(Some(blocks));
        } else {
            snapped.push(None);
            n_unassignable += 1;
        }
    }

    // 2b. v0.3: banded-DP soft-clipped terminal-exon rescue across supported introns (adapted from
    // WEFT `tails.hpp`, MIT License). Extended terminal ends are marked so they do not fabricate
    // partial end clusters inside the rescued terminal exon.
    let mut tail_rescued: Vec<(bool, bool)> = vec![(false, false); reads.len()];
    if p.rescue_tails {
        if let Some(g) = genome {
            let rescuer = tails::TailRescuer::new(g, &jsupport, &supported);
            for (ri, (r, bopt)) in reads.iter().zip(snapped.iter_mut()).enumerate() {
                if let Some(ref mut blocks) = bopt {
                    let (el, er) = rescuer.rescue_read(r, blocks);
                    if el || er {
                        tail_rescued[ri] = (el, er);
                    }
                }
            }
        }
    }

    // 3. Boundaries: sites, annotated exon ends, and admissible end clusters.
    let mut boundaries: FxHashSet<i64> = site_list.iter().copied().collect();
    for t in &annotated {
        for (s, e) in &t.exons {
            boundaries.insert(*s);
            boundaries.insert(*e);
        }
    }
    // Read 5' starts and 3' ends in genomic coordinates.
    let near = |v: &[i64], x: i64, tol: i64| -> Option<i64> {
        let i = v.partition_point(|&s| s < x);
        let mut best: Option<i64> = None;
        for cand in [i.checked_sub(1).map(|k| v[k]), v.get(i).copied()].into_iter().flatten() {
            if (cand - x).abs() <= tol && best.map(|b| (cand - x).abs() < (b - x).abs()).unwrap_or(true) {
                best = Some(cand);
            }
        }
        best
    };
    // Per read: a soft-clipped end (not poly(A)) that sits on a splice site is the signature of a
    // clipped short terminal exon; such an end is neither a transcript-end observation nor evidence
    // for an end cluster. Clipped ends away from splice sites are kept (adapters, unaligned novel
    // sequence) and treated like any other read end.
    let clip_tol = if p.clip_site_tol > 0 { p.clip_site_tol } else { p.snap_tol };
    let at_splice_site = |pos: i64| near(&site_list, pos, clip_tol).is_some();
    // Junctions (annotated or supported) indexed by acceptor and by donor, for the clipped-exon test.
    let mut by_acceptor: FxHashMap<i64, Vec<i64>> = FxHashMap::default();
    let mut by_donor: FxHashMap<i64, Vec<i64>> = FxHashMap::default();
    for (d, a) in &supported {
        by_acceptor.entry(*a).or_default().push(*d);
        by_donor.entry(*d).or_default().push(*a);
    }
    // Does a soft clip adjacent to `pos` look like the remnant of an exon on the other side of a
    // junction at `pos`? `clip_before` = clipped bases immediately left of `pos` (last bases of a
    // left clip), `clip_after` = clipped bases immediately right of `pos` (first bases of a right
    // clip). With no genome, any clip on a splice site counts as a clipped exon.
    // Sites of the given kind within `clip_tol` of `pos`, with the intronic overhang of the
    // alignment past the site (0 at the site itself; only overhangs INTO the intron are considered
    // when `clip_site_tol` is set, i.e. the read end lies between the exon and the clip).
    let acceptors_near = |pos: i64| -> Vec<(i64, i64)> {
        if p.clip_site_tol == 0 {
            return if by_acceptor.contains_key(&pos) { vec![(pos, 0)] } else { Vec::new() };
        }
        by_acceptor.keys().filter(|&&a| a >= pos && a - pos <= clip_tol).map(|&a| (a, a - pos)).collect()
    };
    let donors_near = |pos: i64| -> Vec<(i64, i64)> {
        if p.clip_site_tol == 0 {
            return if by_donor.contains_key(&pos) { vec![(pos, 0)] } else { Vec::new() };
        }
        by_donor.keys().filter(|&&d| d <= pos && pos - d <= clip_tol).map(|&d| (d, pos - d)).collect()
    };
    let clip_is_exon = |pos: i64, clip_before: Option<&[u8]>, clip_after: Option<&[u8]>| -> bool {
        let Some(g) = genome else { return true };
        if let Some(c) = clip_before {
            // pos is (near) an acceptor a: upstream exons end at donors d; the last `o` aligned bases
            // before `a` are intronic overhang, so the clip's tail should match genome[d-o-k, d-o).
            let k = c.len().min(20);
            if k >= 8 {
                for (a, o) in acceptors_near(pos) {
                    for d in by_acceptor.get(&a).into_iter().flatten() {
                        if let Some(gs) = g.slice(*d - o - k as i64, *d - o) {
                            if identity(&c[c.len() - k..], gs) >= 0.8 {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        if let Some(c) = clip_after {
            // pos is (near) a donor d: downstream exons start at acceptors a; compare the clip's head
            // with genome[a+o, a+o+k).
            let k = c.len().min(20);
            if k >= 8 {
                for (d, o) in donors_near(pos) {
                    for a in by_donor.get(&d).into_iter().flatten() {
                        if let Some(gs) = g.slice(*a + o, *a + o + k as i64) {
                            if identity(&c[..k], gs) >= 0.8 {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    };
    let clipped: Vec<(bool, bool)> = reads
        .iter()
        .zip(&snapped)
        .zip(&tail_rescued)
        .map(|((r, b), &(ext_l, ext_r))| {
            let Some(b) = b else { return (false, false) };
            let (gs, ge) = (b[0].0, b[b.len() - 1].1);
            // In genomic terms: the left end of the alignment is preceded by the left clip, the right
            // end followed by the right clip. A tail-rescued end is a partial extension into the
            // rescued terminal exon and must not seed a false interior end cluster.
            let left_clipped_exon = ext_l || (r.clip_left >= p.min_clip_continues && at_splice_site(gs) && clip_is_exon(gs, Some(&r.clip_left_seq), None));
            let right_clipped_exon = ext_r || (r.clip_right >= p.min_clip_continues && at_splice_site(ge) && clip_is_exon(ge, None, Some(&r.clip_right_seq)));
            if forward {
                (left_clipped_exon, right_clipped_exon && !r.polya_right)
            } else {
                (right_clipped_exon, left_clipped_exon && !r.polya_left)
            }
        })
        .collect();
    let mut starts5: Vec<(i64, bool)> = Vec::new();
    let mut ends3: Vec<(i64, bool)> = Vec::new();
    for ((r, b), &(c5, c3)) in reads.iter().zip(&snapped).zip(&clipped) {
        let Some(b) = b else { continue };
        let (gs, ge) = (b[0].0, b.last().unwrap().1);
        let (s5, e3, pa) = if forward { (gs, ge, r.polya_right) } else { (ge, gs, r.polya_left) };
        if !c5 {
            starts5.push((s5, false));
        }
        if !c3 {
            ends3.push((e3, pa));
        }
    }
    // Annotated 5' and 3' end positions (genomic coordinates of the transcript start / end).
    let mut ann_starts: Vec<i64> = annotated.iter().map(|t| if forward { t.span().0 } else { t.span().1 }).collect();
    let mut ann_ends: Vec<i64> = annotated.iter().map(|t| if forward { t.span().1 } else { t.span().0 }).collect();
    ann_starts.sort_unstable();
    ann_starts.dedup();
    ann_ends.sort_unstable();
    ann_ends.dedup();
    // Read-end clusters that are not already explained by an annotated end.
    let all_starts = cluster_positions(starts5, p.end_window, 2, p.bg_span, p.bg_exclude);
    let all_ends = cluster_positions(ends3, p.end_window, 2, p.bg_span, p.bg_exclude);
    let max_start = all_starts.iter().map(|c| c.n).max().unwrap_or(0) as f64;
    let max_end = all_ends.iter().map(|c| c.n).max().unwrap_or(0) as f64;
    let max_polya = all_ends.iter().map(|c| c.n_polya).max().unwrap_or(0) as f64;
    let use_enrichment = p.end_rule == "enrichment";
    let enriched = |c: &EndCluster| (c.n as f64) >= p.min_peak_enrichment * c.bg_per_window.max(0.5);
    // R3 phase-4 E1: under "read-anchored" admit any cluster with at least `end_atom_m` reads,
    // dropping the locus-max fraction gate; the per-chain fraction rule (E1 `f`) is applied later in
    // the solver where read-to-chain assignment is known. Annotated-merge and splice-site exclusion
    // are unchanged. "legacy" preserves the v14 rule exactly (bit-identical).
    // R3 phase-7: bayes reuses the read-anchored E1 admission when `bayes_graph == "read-anchored"`
    // (PacBio discovery graph) and the legacy fraction rule when `bayes_graph == "legacy"` (so bayes on
    // ONT matches the ont-anchored/legacy graph). Non-bayes builds are unchanged.
    let read_anchored = p.end_model_kind == "read-anchored"
        || (p.end_model_kind == "bayes" && p.bayes_graph == "read-anchored");
    let mut start_clusters: Vec<EndCluster> = all_starts
        .into_iter()
        .filter(|c| {
            let admit = if read_anchored {
                c.n >= p.end_atom_m
            } else {
                let ok = if use_enrichment { enriched(c) } else { (c.n as f64) >= p.min_start_frac * max_start };
                c.n >= p.min_start_reads && ok
            };
            admit && near(&ann_starts, c.pos, p.end_cluster_tol).is_none() && (p.end_splice_tol == 0 || near(&site_list, c.pos, p.end_splice_tol).is_none())
        })
        .collect();
    let mut end_clusters: Vec<EndCluster> = all_ends
        .into_iter()
        .filter(|c| {
            let admit = if read_anchored {
                // Poly(A)-confirmed OR a bulk cluster of at least `end_atom_m` reads.
                let polya_ok = c.n_polya >= p.min_polya_reads;
                polya_ok || c.n >= p.end_atom_m
            } else {
                let polya_ok = c.n_polya >= p.min_polya_reads && (use_enrichment || (c.n_polya as f64) >= p.min_polya_frac * max_polya);
                let bulk_ok = c.n >= p.min_end_reads && (if use_enrichment { enriched(c) } else { (c.n as f64) >= p.min_end_frac * max_end });
                polya_ok || bulk_ok
            };
            admit && near(&ann_ends, c.pos, p.end_cluster_tol).is_none() && (p.end_splice_tol == 0 || near(&site_list, c.pos, p.end_splice_tol).is_none())
        })
        .collect();
    let mut end_refine: Vec<(i64, i64)> = start_clusters
        .iter()
        .chain(end_clusters.iter())
        .filter(|c| c.mode != c.pos)
        .map(|c| (c.pos, c.mode))
        .collect();
    end_refine.sort_unstable();
    end_refine.dedup();
    let mut start_positions: Vec<i64> = ann_starts.clone();
    start_positions.extend(start_clusters.iter().map(|c| c.pos));
    start_positions.sort_unstable();
    start_positions.dedup();
    let mut end_positions: Vec<i64> = ann_ends.clone();
    end_positions.extend(end_clusters.iter().map(|c| c.pos));
    end_positions.sort_unstable();
    end_positions.dedup();
    // De novo boundary-exon completeness (only in pure annotation-free runs):
    // Without annotated ends, dispersed 5'/3' truncation or low-depth (2-4 read) genes can leave a
    // supported terminal exon with zero clusters reaching `end_atom_m`, yielding `n_paths == 0`.
    // For each terminal exon (keyed by its adjacent splice coordinate, or None for mono-exons) with
    // >= 2 unclipped reads and no admitted end on that exon, admit the outermost >=2-read 50-bp
    // cluster (or, if all ends are dispersed >50 bp apart, the outermost / 2nd-outermost read end).
    let run_denovo_fb = p.denovo_boundary_fallback && annotated.is_empty();
    // Apply spliced terminal-exon boundary fallback to ALL loci (both guided novel exons AND
    // unannotated `NL*` loci discovered during guided/sparse-GTF runs). Mono-exon fallback
    // (`key.is_none()`) remains restricted to pure de novo runs (`run_denovo_fb`).
    let run_novel_term_fb = p.novel_terminal_end_fallback;
    if run_denovo_fb || run_novel_term_fb {
        let pick_fallback_end = |pts: &[(i64, bool)], outward_hi: bool, prefer_polya: bool| -> Option<i64> {
            if pts.is_empty() { return None; }
            let mut sorted: Vec<(i64, bool)> = pts.to_vec();
            sorted.sort_unstable_by_key(|&(pos, _)| pos);
            // Try 50-bp clusters with >= 2 reads (outermost first; prefer poly(A) on 3' if present).
            let mut best_cluster: Option<(bool, usize, i64)> = None;
            let mut i = 0usize;
            while i < sorted.len() {
                let mut j = i + 1;
                while j < sorted.len() && sorted[j].0 - sorted[i].0 <= p.end_snap_tol.max(20) {
                    j += 1;
                }
                let cnt = j - i;
                if cnt >= 2 {
                    let has_pa = prefer_polya && sorted[i..j].iter().any(|&(_, pa)| pa);
                    let rep = sorted[i + cnt / 2].0;
                    let better = match best_cluster {
                        None => true,
                        Some((bpa, _, bpos)) => {
                            (has_pa && !bpa)
                                || (has_pa == bpa && if outward_hi { rep > bpos } else { rep < bpos })
                        }
                    };
                    if better { best_cluster = Some((has_pa, cnt, rep)); }
                }
                i = j;
            }
            if let Some((_, _, pos)) = best_cluster {
                return Some(pos);
            }
            // All reads dispersed >50 bp apart: use outermost (or 2nd-outermost when >= 4 reads to
            // avoid a single extreme outlier read).
            let idx = if sorted.len() >= 4 {
                if outward_hi { sorted.len() - 2 } else { 1 }
            } else if outward_hi {
                sorted.len() - 1
            } else {
                0
            };
            Some(sorted[idx].0)
        };
        let mut s_by_exon: std::collections::BTreeMap<Option<i64>, Vec<(i64, bool)>> = std::collections::BTreeMap::new();
        let mut e_by_exon: std::collections::BTreeMap<Option<i64>, Vec<(i64, bool)>> = std::collections::BTreeMap::new();
        for ((r, b), &(c5, c3)) in reads.iter().zip(&snapped).zip(&clipped) {
            let Some(b) = b else { continue };
            let (gs, ge) = (b[0].0, b.last().unwrap().1);
            let spliced = b.len() > 1;
            let (s5, e3, pa, s_key, e_key) = if forward {
                (gs, ge, r.polya_right, spliced.then_some(b[0].1), spliced.then_some(b.last().unwrap().0))
            } else {
                (ge, gs, r.polya_left, spliced.then_some(b.last().unwrap().0), spliced.then_some(b[0].1))
            };
            if !c5 { s_by_exon.entry(s_key).or_default().push((s5, false)); }
            if !c3 { e_by_exon.entry(e_key).or_default().push((e3, pa)); }
        }
        let mut added_s = false;
        for (key, pts) in &s_by_exon {
            if run_novel_term_fb && key.is_none() { continue; }
            if pts.len() < 2 && !start_positions.is_empty() { continue; }
            let lo = pts.iter().map(|x| x.0).min().unwrap();
            let hi = pts.iter().map(|x| x.0).max().unwrap();
            let covered = start_positions.iter().any(|&pos| {
                pos >= lo - p.end_snap_tol && pos <= hi + p.end_snap_tol
                    && key.is_none_or(|bnd| if forward { pos < bnd } else { pos > bnd })
            });
            if !covered {
                if let Some(pos) = pick_fallback_end(pts, !forward, false) {
                    start_positions.push(pos);
                    start_clusters.push(EndCluster { pos, mode: pos, n: pts.len() as u32, n_polya: 0, bg_per_window: 0.0 });
                    added_s = true;
                }
            }
        }
        if added_s {
            start_positions.sort_unstable();
            start_positions.dedup();
        }
        let mut added_e = false;
        for (key, pts) in &e_by_exon {
            if run_novel_term_fb && key.is_none() { continue; }
            if pts.len() < 2 && !end_positions.is_empty() { continue; }
            let lo = pts.iter().map(|x| x.0).min().unwrap();
            let hi = pts.iter().map(|x| x.0).max().unwrap();
            let covered = end_positions.iter().any(|&pos| {
                pos >= lo - p.end_snap_tol && pos <= hi + p.end_snap_tol
                    && key.is_none_or(|bnd| if forward { pos > bnd } else { pos < bnd })
            });
            if !covered {
                if let Some(pos) = pick_fallback_end(pts, forward, true) {
                    end_positions.push(pos);
                    let npa = pts.iter().filter(|&&(_, pa)| pa).count() as u32;
                    end_clusters.push(EndCluster { pos, mode: pos, n: pts.len() as u32, n_polya: npa, bg_per_window: 0.0 });
                    added_e = true;
                }
            }
        }
        if added_e {
            end_positions.sort_unstable();
            end_positions.dedup();
        }
    }
    // Snap read ends to admissible ends within `end_snap_tol` (terminal blocks must stay non-empty)
    // and record whether each read's 5' / 3' end coincides with an admissible transcript end.
    let mut physical = snapped.clone();
    let mut overhang_corrected = vec![false; snapped.len()];
    let mut end_flags: Vec<(bool, bool)> = vec![(false, false); snapped.len()];
    // Where each read actually ended, before snapping moves it onto an admissible end. Snapping is
    // right for the graph, which needs a shared set of ends, but it erases the evidence a reported
    // transcript's own ends should be estimated from.
    let mut raw_span: Vec<(i64, i64)> = vec![(0, 0); snapped.len()];
    for (((b, flags), &(c5, c3)), raw) in snapped.iter_mut().zip(end_flags.iter_mut()).zip(&clipped).zip(raw_span.iter_mut()) {
        let Some(b) = b else { continue };
        let n_b = b.len();
        let (gs, ge) = (b[0].0, b[n_b - 1].1);
        *raw = (gs, ge);
        let (s_set, e_set) = if forward { (&start_positions, &end_positions) } else { (&end_positions, &start_positions) };
        let mut left_hit = false;
        let mut right_hit = false;
        if let Some(x) = near(s_set, gs, p.end_snap_tol) {
            if x < b[0].1 {
                b[0].0 = x;
                left_hit = true;
            }
        }
        if let Some(x) = near(e_set, ge, p.end_snap_tol) {
            if x > b[n_b - 1].0 {
                b[n_b - 1].1 = x;
                right_hit = true;
            }
        }
        let (s_hit, e_hit) = if forward { (left_hit, right_hit) } else { (right_hit, left_hit) };
        *flags = (s_hit && !c5, e_hit && !c3);
    }
    if p.end_overhang_tol>0 {
        // Explicit alignment preprocessing, not latent-error marginalization. Each endpoint can
        // only move inward, stays in its terminal aligned block, and leaves at least one base.
        // `raw_span`, ordinary snapping and its ancillary support retain the original observations.
        let (left_targets,right_targets)=if forward {(&start_positions,&end_positions)} else {(&end_positions,&start_positions)};
        for (blocks,changed) in physical.iter_mut().zip(&mut overhang_corrected) {
            let Some(b)=blocks else {continue;};
            let last=b.len()-1;
            let before=(b[0].0,b[last].1);
            let i=left_targets.partition_point(|&x|x<b[0].0);
            if let Some(&x)=left_targets.get(i) {
                if x-b[0].0<=p.end_overhang_tol && x<b[0].1 {b[0].0=x;}
            }
            let i=right_targets.partition_point(|&x|x<=b[last].1);
            if let Some(i)=i.checked_sub(1) {
                let x=right_targets[i];
                if b[last].1-x<=p.end_overhang_tol && x>b[last].0 {b[last].1=x;}
            }
            *changed=before!=(b[0].0,b[last].1);
        }
    }
    for c in start_clusters.iter().chain(end_clusters.iter()) {
        boundaries.insert(c.pos);
    }
    if p.observation_version == 2 {
        // Preserve the observed envelope, without making every noisy read end a graph boundary.
        if let Some(s) = physical.iter().flatten().map(|b| b[0].0).min() {
            if boundaries.iter().min().is_none_or(|&lo| s < lo) { boundaries.insert(s); }
        }
        if let Some(e) = physical.iter().flatten().map(|b| b.last().unwrap().1).max() {
            if boundaries.iter().max().is_none_or(|&hi| e > hi) { boundaries.insert(e); }
        }
    }
    let mut bl: Vec<i64> = boundaries.into_iter().collect();
    bl.sort_unstable();

    // 4. Candidate segments covered by an annotated exon or a read block.
    let mut cand: Vec<(i64, i64)> = bl.windows(2).map(|w| (w[0], w[1])).collect();
    let mut covered = vec![false; cand.len()];
    let mark = |blocks: &[(i64, i64)], cand: &[(i64, i64)], covered: &mut Vec<bool>| {
        for &(s, e) in blocks {
            let i0 = cand.partition_point(|c| c.1 <= s);
            let mut i = i0;
            while i < cand.len() && cand[i].0 < e {
                covered[i] = true;
                i += 1;
            }
        }
    };
    for t in &annotated {
        mark(&t.exons, &cand, &mut covered);
    }
    for b in snapped.iter().flatten() {
        mark(b, &cand, &mut covered);
    }
    if p.observation_version == 2 {
        for b in physical.iter().flatten() { mark(b, &cand, &mut covered); }
    }
    cand = cand.into_iter().zip(covered).filter(|(_, c)| *c).map(|(c, _)| c).collect();
    let n = cand.len();
    // Genomic index → transcript-order id.
    let to_id = |gi: usize| -> SegId { if forward { gi as SegId } else { (n - 1 - gi) as SegId } };
    let seg_at = |pos: i64| -> Option<usize> {
        let i = cand.partition_point(|c| c.1 <= pos);
        if i < n && cand[i].0 <= pos && pos < cand[i].1 { Some(i) } else { None }
    };
    // `trim_terminal`: apply the terminal-overlap rule (reads only): a terminal segment covered by
    // fewer than `min_terminal_overlap` bases is dropped unless the read end is at an annotated end.
    let (ann_left, ann_right): (&Vec<i64>, &Vec<i64>) = if forward { (&ann_starts, &ann_ends) } else { (&ann_ends, &ann_starts) };
    let chain_of_impl = |blocks: &[(i64, i64)], trim_terminal: bool| -> Option<Vec<SegId>> {
        let mut ids: Vec<SegId> = Vec::new();
        let nb = blocks.len();
        for (k, &(s, e)) in blocks.iter().enumerate() {
            let mut i0 = seg_at(s)?;
            let mut i1 = seg_at(e - 1)?;
            // Internal block boundaries must coincide with segment boundaries.
            if k > 0 && cand[i0].0 != s {
                return None;
            }
            if k + 1 < nb && cand[i1].1 != e {
                return None;
            }
            if trim_terminal && p.min_terminal_overlap > 0 {
                if k == 0 && i1 > i0 && cand[i0].1 - s < p.min_terminal_overlap && near(ann_left, s, p.end_snap_tol).is_none() {
                    i0 += 1;
                }
                if k + 1 == nb && i1 > i0 && e - cand[i1].0 < p.min_terminal_overlap && near(ann_right, e, p.end_snap_tol).is_none() {
                    i1 -= 1;
                }
            }
            for i in i0..=i1 {
                ids.push(to_id(i));
            }
        }
        if !forward {
            ids.reverse();
        }
        Some(ids)
    };
    let chain_of = |blocks: &[(i64, i64)]| -> Option<Vec<SegId>> { chain_of_impl(blocks, false) };
    let chain_of_read = |blocks: &[(i64, i64)]| -> Option<Vec<SegId>> { chain_of_impl(blocks, p.observation_version == 1) };

    // 5. Graph.
    let segments: Vec<Segment> = (0..n)
        .map(|k| {
            let gi = if forward { k } else { n - 1 - k };
            Segment { id: k as SegId, start: cand[gi].0, end: cand[gi].1 }
        })
        .collect();
    let mut graph = SpliceGraph::new(segments);
    let mut annotated_paths = Vec::new();
    for t in &annotated {
        if let Some(ids) = chain_of(&t.exons) {
            let path = Path(ids);
            graph.add_transcript(&path, true);
            annotated_paths.push((t.id.clone(), path));
        }
    }
    // Alternative junction placements: the same intron shifted by δ onto an annotated junction.
    let ann_junction_list: Vec<(i64, i64)> = {
        let mut v: Vec<(i64, i64)> = ann_junctions.iter().copied().collect();
        v.sort_unstable();
        v
    };
    let alt_junctions = |d: i64, a: i64| -> Vec<(i64, i64)> {
        let mut out = Vec::new();
        if p.ambig_shift <= 0 {
            return out;
        }
        for delta in -p.ambig_shift..=p.ambig_shift {
            if delta == 0 {
                continue;
            }
            let j = (d + delta, a + delta);
            if ann_junction_list.binary_search(&j).is_ok() && j != (d, a) {
                out.push(j);
            }
        }
        out
    };
    let mut obs: Vec<ReadObs> = Vec::new();
    let mut n_end_overhang_corrected=0;
    let mut end_counts: FxHashMap<(SegId, bool), (u32, u32)> = FxHashMap::default();
    let mut refinement_coords: FxHashMap<(Vec<SegId>, SegId, bool), Vec<i64>> = FxHashMap::default();
    let fitting_blocks = if p.observation_version == 2 { &physical } else { &snapped };
    for (ri, (((r, b), &(at_start, at_end)), &(raw_s, raw_e))) in reads.iter().zip(fitting_blocks).zip(&end_flags).zip(&raw_span).enumerate() {
        let Some(b) = b else { continue };
        let Some(ids) = chain_of_read(b) else {
            n_unassignable += 1;
            continue;
        };
        n_end_overhang_corrected+=usize::from(overhang_corrected[ri]);
        for w in ids.windows(2) {
            let a = &graph.g[graph.node(w[0])];
            let b = &graph.g[graph.node(w[1])];
            let junction = if forward { (a.end, b.start) } else { (b.end, a.start) };
            let kind = if graph.contiguous(w[0], w[1]) { EdgeKind::Adjacent } else { EdgeKind::Junction { annotated: ann_junctions.contains(&junction) } };
            graph.add_edge(w[0], w[1], kind);
        }
        // Alternatives: shift one ambiguous junction at a time (at most 3 alternatives per read).
        let mut alts: Vec<Vec<SegId>> = Vec::new();
        for k in 0..b.len().saturating_sub(1) {
            let (d, a) = (b[k].1, b[k + 1].0);
            for (d2, a2) in alt_junctions(d, a) {
                if alts.len() >= 3 {
                    break;
                }
                let mut b2 = b.clone();
                b2[k].1 = d2;
                b2[k + 1].0 = a2;
                if b2[k].1 > b2[k].0 && b2[k + 1].1 > b2[k + 1].0 {
                    if let Some(alt_ids) = chain_of_read(&b2) {
                        if alt_ids != ids && !alts.contains(&alt_ids) {
                            alts.push(alt_ids);
                        }
                    }
                }
            }
        }
        // Junction-error corrections: for each unannotated junction of the read, the chain it would
        // have if the aligner had read through that junction instead of splicing.
        let mut err_alts: Vec<Vec<SegId>> = Vec::new();
        if p.junction_error > 0.0 {
            for k in 0..b.len().saturating_sub(1) {
                if err_alts.len() >= 3 {
                    break;
                }
                if ann_junctions.contains(&(b[k].1, b[k + 1].0)) {
                    continue;
                }
                let mut b2: Vec<(i64, i64)> = Vec::with_capacity(b.len() - 1);
                b2.extend_from_slice(&b[..k]);
                b2.push((b[k].0, b[k + 1].1));
                b2.extend_from_slice(&b[k + 2..]);
                if let Some(alt_ids) = chain_of_read(&b2) {
                    if alt_ids != ids && !err_alts.contains(&alt_ids) && !alts.contains(&alt_ids) {
                        err_alts.push(alt_ids);
                    }
                }
            }
        }
        let polya = if forward { r.polya_right } else { r.polya_left };
        if let Some(targets) = snapped[ri].as_ref().and_then(|b| chain_of(b)) {
            for (hit, seg, is_start) in [(at_start, targets[0], true), (at_end, *targets.last().unwrap(), false)] {
                if hit {
                    let counts = end_counts.entry((seg, is_start)).or_default();
                    counts.0 += 1;
                    counts.1 += u32::from(polya);
                    let genomic_low = is_start == forward;
                    refinement_coords.entry((targets.clone(),seg,is_start)).or_default()
                        .push(if genomic_low {raw_s} else {raw_e});
                }
            }
        }
        // Offsets of the read ends inside the terminal segments, in transcript orientation.
        let (gs, ge) = (b[0].0, b[b.len() - 1].1);
        // Terminal segments of the chain (transcript order), possibly trimmed by the overlap rule.
        let gi_of = |id: SegId| -> usize { if forward { id as usize } else { n - 1 - id as usize } };
        let first_gi = gi_of(ids[0]);
        let last_gi = gi_of(*ids.last().unwrap());
        let start_off = if forward { gs - cand[first_gi].0 } else { cand[first_gi].1 - ge };
        let end_off = if forward { cand[last_gi].1 - ge } else { gs - cand[last_gi].0 };
        if let Some(c)=&correction {
            corrected_accepted_reads+=usize::from(c.changed_junctions[ri]>0);
            corrected_accepted_junctions+=c.changed_junctions[ri];
        }
        obs.push(ReadObs { chain: ids, polya, weight: 1.0, truth: None, alts, err_alts, junction_error: p.junction_error, gstart: raw_s, gend: raw_e, at_start, at_end, start_off: start_off.max(0) as u32, end_off: end_off.max(0) as u32 });
    }
    for c in &start_clusters {
        if let Some(gi) = seg_at(if forward { c.pos } else { c.pos - 1 }) {
            graph.add_source(to_id(gi), false);
        }
    }
    for c in &end_clusters {
        if let Some(gi) = seg_at(if forward { c.pos - 1 } else { c.pos }) {
            graph.add_sink(to_id(gi), false);
        }
    }
    let n_paths = graph.count_paths();
    let mut end_support: Vec<_> = end_counts.into_iter().map(|((seg,start),(n,pa))| (seg,start,n,pa)).collect();
    end_support.sort_unstable();
    let mut end_refinements: Vec<_> = refinement_coords.into_iter().map(|((chain,target,is_start),mut coords)| {
        coords.sort_unstable();
        let numerator=if is_start==forward {1} else {9};
        let raw_quantile=coords[(coords.len()-1)*numerator/10];
        EndRefinement{chain,target,is_start,n_reads:coords.len() as u32,raw_quantile}
    }).collect();
    end_refinements.sort_unstable_by(|a,b| (&a.chain,a.target,a.is_start).cmp(&(&b.chain,b.target,b.is_start)));
    let junction_correction=correction.map(|mut c| {
        c.audit.corrected_reads_accepted=corrected_accepted_reads;c.audit.corrected_junctions_accepted=corrected_accepted_junctions;c.audit
    });
    let (junction_seq_meta, end_seq_meta, phased_junction_pairs) = if p.seq_meta {
        let mut jmeta = Vec::new();
        for e in graph.g.edge_indices() {
            if let Some((na, nb)) = graph.g.edge_endpoints(e) {
                if let EdgeKind::Junction { annotated: is_ann } = graph.g[e] {
                    let sa = &graph.g[na];
                    let sb = &graph.g[nb];
                    let (d, acc) = if forward { (sa.end, sb.start) } else { (sb.end, sa.start) };
                    let motif = genome.map_or(4, |g| classify_splice_motif(g, d, acc, forward));
                    let (nearest_annot_dist, nearest_annot_ratio) = if is_ann || ann_junctions.is_empty() {
                        (if is_ann { 0 } else { u16::MAX }, 0.0f32)
                    } else {
                        let this_sup = jsupport.get(&(d, acc)).copied().unwrap_or(0).max(1) as f32;
                        let mut best_d = u16::MAX;
                        let mut best_sup = 0u32;
                        for &(ad, aa) in &ann_junctions {
                            let dist = ((d - ad).abs() + (acc - aa).abs()).min(u16::MAX as i64) as u16;
                            let sup = jsupport.get(&(ad, aa)).copied().unwrap_or(0);
                            if dist < best_d || (dist == best_d && sup > best_sup) {
                                best_d = dist;
                                best_sup = sup;
                            }
                        }
                        (best_d, best_sup as f32 / this_sup)
                    };
                    jmeta.push(JunctionSeqMeta { from: sa.id, to: sb.id, motif, nearest_annot_dist, nearest_annot_ratio });
                }
            }
        }
        jmeta.sort_unstable_by_key(|m| (m.from, m.to));
        let mut emeta = Vec::new();
        if let Some(g) = genome {
            let mut sink_ids: Vec<SegId> = graph.sinks.keys().map(|&n| graph.g[n].id).collect();
            sink_ids.sort_unstable();
            for sid in sink_ids {
                let s = &graph.g[graph.node(sid)];
                let pos3 = if forward { s.end } else { s.start };
                if let Some((downstream_a_frac, max_a_run)) = measure_downstream_a(g, pos3, forward) {
                    let (pas_logodds, internal_priming_atract) = measure_pas_and_atract(g, pos3, forward);
                    emeta.push(EndSeqMeta { seg: sid, downstream_a_frac, max_a_run, pas_logodds, internal_priming_atract });
                }
            }
        }
        let mut pair_map: FxHashMap<(SegId, SegId, SegId, SegId), (u32, bool)> = FxHashMap::default();
        let is_jxn = |u: SegId, v: SegId| matches!(graph.edge_kind(u, v), Some(EdgeKind::Junction { .. }));
        for (_, ap) in &annotated_paths {
            let jxns: Vec<(SegId, SegId)> = ap.0.windows(2).filter(|w| is_jxn(w[0], w[1])).map(|w| (w[0], w[1])).collect();
            for pw in jxns.windows(2) {
                pair_map.entry((pw[0].0, pw[0].1, pw[1].0, pw[1].1)).or_insert((0, false)).1 = true;
            }
        }
        for r in &obs {
            let jxns: Vec<(SegId, SegId)> = r.chain.windows(2).filter(|w| is_jxn(w[0], w[1])).map(|w| (w[0], w[1])).collect();
            for pw in jxns.windows(2) {
                pair_map.entry((pw[0].0, pw[0].1, pw[1].0, pw[1].1)).or_insert((0, false)).0 += 1;
            }
        }
        let mut pairs: Vec<(SegId, SegId, SegId, SegId, u32, bool)> = pair_map
            .into_iter()
            .map(|((u1, v1, u2, v2), (cnt, ann))| (u1, v1, u2, v2, cnt, ann))
            .collect();
        pairs.sort_unstable();
        (Some(jmeta), Some(emeta), Some(pairs))
    } else {
        (None, None, None)
    };
    BuiltLocus {
        junction_correction,
        observation_version: p.observation_version,
        end_overhang_tol:p.end_overhang_tol,
        n_end_overhang_corrected,
        end_support: Some(end_support),
        end_refinements: Some(end_refinements),
        spec: spec.clone(),
        graph: graph.export(),
        classes: if p.observation_version == 2 { collapse_cells_ext(&obs, p.end_model_kind == "ont-anchored" || p.end_model_kind == "bayes") } else { collapse(&obs) },
        annotated_paths,
        annotated_original_exons,
        n_reads: obs.len(),
        n_unassignable,
        n_paths,
        end_refine,
        junction_seq_meta,
        end_seq_meta,
        phased_junction_pairs,
    }
}

/// Assigns each read to at most one locus: the same-strand locus with the largest overlap of the
/// read span. Unstranded reads are assigned when exactly one locus (either strand) overlaps.
pub fn assign_reads<'a>(loci: &[LocusSpec], chroms: &[String], reads: &'a [AlignedRead], p: &LocusParams) -> Vec<Vec<&'a AlignedRead>> {
    // Keyed by reference index rather than name: the read loop runs once per alignment, and cloning
    // a chromosome name there costs an allocation per read.
    let chrom_id: FxHashMap<&str, usize> = chroms.iter().enumerate().map(|(i, c)| (c.as_str(), i)).collect();
    type SpanByStrand = FxHashMap<(usize, char), Vec<(i64, i64, usize)>>;
    let mut by_key: SpanByStrand = FxHashMap::default();
    for (i, l) in loci.iter().enumerate() {
        let Some(&ci) = chrom_id.get(l.chrom.as_str()) else { continue };
        by_key.entry((ci, l.strand)).or_default().push((l.start, l.end, i));
    }
    for v in by_key.values_mut() {
        v.sort_unstable();
    }
    let overlaps = |key: &(usize, char), s: i64, e: i64| -> Vec<(i64, usize)> {
        let Some(v) = by_key.get(key) else { return vec![] };
        // Loci on one strand are disjoint and sorted; scan the neighbourhood.
        let i = v.partition_point(|x| x.1 <= s);
        let mut out = Vec::new();
        let mut k = i;
        while k < v.len() && v[k].0 < e {
            out.push((e.min(v[k].1) - s.max(v[k].0), v[k].2));
            k += 1;
        }
        out
    };
    let mut out: Vec<Vec<&AlignedRead>> = vec![Vec::new(); loci.len()];
    for r in reads {
        let (s, e) = r.span();
        let ci = r.chrom_id;
        let cands: Vec<(i64, usize)> = match r.resolved_strand(p.ts_relative_to_read, p.library_forward) {
            Some(st) => overlaps(&(ci, st), s, e),
            None => {
                let mut a = overlaps(&(ci, '+'), s, e);
                a.extend(overlaps(&(ci, '-'), s, e));
                if a.len() == 1 { a } else { vec![] }
            }
        };
        if let Some(&(_, li)) = cands.iter().max_by_key(|x| x.0) {
            out[li].push(r);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refinement_preserves_snapped_target_when_physical_cell_is_in_another_terminal_segment() {
        for strand in ['+','-'] {
            let short=if strand=='+' {(330,400)} else {(100,170)};
            let txs=vec![tx("long",strand,vec![(100,400)]),tx("short",strand,vec![short])];
            let loci=cluster_loci(&txs);
            let mut reads=vec![read(vec![(100,400)],strand=='-',false,false)];
            for d in 20..24 {
                let b=if strand=='+' {(330-d,400)} else {(100,170+d)};
                reads.push(read(vec![b],strand=='-',false,false));
            }
            let refs=reads.iter().collect::<Vec<_>>();
            let l=build_locus(&loci[0],&txs,&refs,&LocusParams::default(),None);
            let long=&l.annotated_paths.iter().find(|(id,_)|id=="long").unwrap().1;
            let short=&l.annotated_paths.iter().find(|(id,_)|id=="short").unwrap().1;
            assert_ne!(long.first(),short.first());
            assert!(l.classes.iter().any(|c|c.at_start && c.chain[0]==long.first() && c.start_off>100));
            let records=l.end_refinements.as_ref().unwrap();
            let r=records.iter().find(|r|r.is_start && r.target==short.first()).unwrap();
            assert_eq!(r.chain,short.0);
            assert_eq!(r.n_reads,4);
            assert_eq!(r.raw_quantile,if strand=='+' {307} else {192});
            let r=records.iter().find(|r|r.is_start && r.target==long.first()).unwrap();
            assert_eq!(r.n_reads,1);
            assert_eq!(r.raw_quantile,if strand=='+' {100} else {400});
        }
    }

    #[test]
    fn overhang_preprocessing_is_directional_and_preserves_original_end_evidence() {
        for strand in ['+','-'] {
            let txs=vec![tx("known",strand,vec![(100,200),(300,400)])];
            let loci=cluster_loci(&txs);
            let mut reads=vec![read(vec![(98,200),(300,402)],strand=='-',strand=='-',strand=='+');5];
            reads.extend(vec![read(vec![(125,200),(300,375)],strand=='-',strand=='-',strand=='+');5]);
            let refs=reads.iter().collect::<Vec<_>>();
            let old=build_locus(&loci[0],&txs,&refs,&LocusParams::default(),None);
            let corrected=build_locus(&loci[0],&txs,&refs,&LocusParams{end_overhang_tol:2,..LocusParams::default()},None);
            assert_eq!(old.n_end_overhang_corrected,0);
            assert_eq!(corrected.n_end_overhang_corrected,5);
            assert_eq!(corrected.end_overhang_tol,2);
            assert_eq!(corrected.n_reads,10);
            for c in &corrected.classes {
                assert!(corrected.annotated_paths[0].1.contains_chain(&c.chain));
                if c.gstart_q==98 {
                    assert_eq!(c.gend_q,402); // original raw span retained for GTF refinement
                    assert_eq!((c.start_off,c.end_off),(10,10));
                } else {
                    assert_eq!((c.gstart_q,c.gend_q),(125,375));
                    assert_eq!((c.start_off,c.end_off),(30,30)); // actual truncation is untouched
                }
            }
            assert!(old.classes.iter().any(|c|!old.annotated_paths[0].1.contains_chain(&c.chain)));
            let support=corrected.end_support.as_ref().unwrap();
            assert_eq!(support.iter().filter(|x|x.1).map(|x|x.2).sum::<u32>(),10);
            assert_eq!(support.iter().filter(|x|!x.1).map(|x|x.2).sum::<u32>(),10);
        }
    }

    #[test]
    fn overhang_tolerance_is_bounded_and_single_base_blocks_remain_nonempty() {
        let txs=vec![tx("short",'+',vec![(100,101)])];let loci=cluster_loci(&txs);
        let reads=vec![read(vec![(99,102)],false,false,true);5];let refs=reads.iter().collect::<Vec<_>>();
        let corrected=build_locus(&loci[0],&txs,&refs,&LocusParams{end_overhang_tol:2,..LocusParams::default()},None);
        assert_eq!(corrected.n_reads,5);assert_eq!(corrected.n_end_overhang_corrected,5);
        assert_eq!(corrected.graph.segments.len(),1);
        assert_eq!(corrected.graph.segments[0].end-corrected.graph.segments[0].start,1);
        let reads=vec![read(vec![(97,104)],false,false,true);5];let refs=reads.iter().collect::<Vec<_>>();
        let too_far=build_locus(&loci[0],&txs,&refs,&LocusParams{end_overhang_tol:2,..LocusParams::default()},None);
        assert_eq!(too_far.n_end_overhang_corrected,0);
        assert!(!too_far.annotated_paths[0].1.contains_chain(&too_far.classes[0].chain));
    }

    fn tx(id: &str, strand: char, exons: Vec<(i64, i64)>) -> Transcript {
        Transcript { id: id.into(), gene: "g".into(), chrom: "chr1".into(), strand, exons }
    }
    fn read(blocks: Vec<(i64, i64)>, is_reverse: bool, polya_left: bool, polya_right: bool) -> AlignedRead {
        AlignedRead { chrom_id: 0, is_reverse, ts: Some('+'), xs: None, blocks, mapq: 60, clip_left: 0, clip_right: 0, polya_left, polya_right, clip_left_seq: vec![], clip_right_seq: vec![], end_left_seq: vec![], end_right_seq: vec![], intron_flanks: vec![] }
    }

    #[test]
    fn antisense_mono_exon_gets_strand_from_polya_and_an_identifiable_annotated_path() {
        // W3 (M3): a '-'-strand mono-exon gene inside the span of a '+'-strand multi-exon gene
        // (the SIRV205/206/311/512/617/618 case). Its unspliced reads carry no `ts` tag and overlap
        // both strands, so under the old unstranded rule they were dropped and the mono-exon got no
        // locus. Poly(T) evidence now gives them the '-' strand.
        let txs = vec![tx("multi", '+', vec![(100, 300), (700, 1000)]), tx("mono", '-', vec![(400, 600)])];
        let loci = cluster_loci(&txs);
        assert_eq!(loci.len(), 2, "opposite-strand genes form two loci");
        let chroms = vec!["chr1".to_string()];
        let mono_read = |polya_left: bool, polya_right: bool| AlignedRead {
            chrom_id: 0, is_reverse: true, ts: None, xs: None, blocks: vec![(400, 600)], mapq: 60,
            clip_left: 12, clip_right: 0, polya_left, polya_right,
            clip_left_seq: if polya_left { vec![b'T'; 12] } else { vec![] }, clip_right_seq: vec![],
            end_left_seq: vec![], end_right_seq: vec![], intron_flanks: vec![],
        };
        let mut reads: Vec<AlignedRead> = (0..6).map(|_| mono_read(true, false)).collect();
        // A read with no ts and no poly(A) evidence overlaps both strand loci and is still dropped.
        reads.push(mono_read(false, false));
        let assigned = assign_reads(&loci, &chroms, &reads, &LocusParams::default());
        let mono_i = loci.iter().position(|l| l.strand == '-').unwrap();
        let plus_i = loci.iter().position(|l| l.strand == '+').unwrap();
        assert_eq!(assigned[mono_i].len(), 6, "poly(T) reads route to the antisense mono-exon locus");
        assert_eq!(assigned[plus_i].len(), 0, "none leak to the sense multi-exon locus");
        // Build the mono-exon locus; its annotated path must be a single segment that is both an
        // (annotated) source and an (annotated) sink, and the reads must be compatible with it.
        let refs: Vec<&AlignedRead> = assigned[mono_i].to_vec();
        let built = build_locus(&loci[mono_i], &txs, &refs, &LocusParams::default(), None);
        let (_, path) = built.annotated_paths.iter().find(|(id, _)| id == "mono").expect("mono annotated path present");
        assert_eq!(path.first(), path.last(), "mono-exon path is a single segment");
        let seg = path.first();
        assert!(built.graph.sources.iter().any(|(s, a)| *s == seg && *a), "mono-exon segment is an annotated source");
        assert!(built.graph.sinks.iter().any(|(s, a)| *s == seg && *a), "mono-exon segment is an annotated sink");
        assert_eq!(built.n_reads, 6);
        assert!(built.classes.iter().any(|c| path.contains_chain(&c.chain)), "reads are compatible with the mono-exon chain");
    }

    #[test]
    fn builds_forward_locus_with_novel_junction_and_ends() {
        let txs = vec![tx("t1", '+', vec![(100, 200), (300, 400), (500, 600)]), tx("t2", '+', vec![(100, 200), (500, 600)])];
        let loci = cluster_loci(&txs);
        assert_eq!(loci.len(), 1);
        let mut reads = Vec::new();
        for _ in 0..5 {
            reads.push(read(vec![(120, 200), (300, 400), (500, 590)], false, false, true));
        }
        for _ in 0..3 {
            reads.push(read(vec![(150, 200), (500, 560)], false, false, false));
        }
        // Novel junction 350->500 supported by 2 reads, one of them shifted by 2 bp at the donor.
        reads.push(read(vec![(300, 350), (500, 600)], false, false, true));
        reads.push(read(vec![(300, 352), (500, 600)], false, false, true));
        // Unsupported junction (1 read).
        reads.push(read(vec![(100, 180), (500, 600)], false, false, false));
        let rs: Vec<&AlignedRead> = reads.iter().collect();
        let p = LocusParams::default();
        let b = build_locus(&loci[0], &txs, &rs, &p, None);
        assert_eq!(b.n_unassignable, 1);
        assert_eq!(b.n_reads, 10);
        assert_eq!(b.annotated_paths.len(), 2);
        let g = SpliceGraph::from_export(&b.graph);
        // Read starts at 120/150 and poly(A) ends at 590 lie within end_snap_tol of the annotated
        // ends (100 / 600) and are snapped to them; the 560 cluster has no poly(A) support.
        // Segments: [100,200),[300,350),[350,400),[500,600).
        assert_eq!(g.n_segments(), 4);
        assert!(g.contains_path(&b.annotated_paths[0].1));
        assert_eq!(g.edge_kind(1, 3), Some(EdgeKind::Junction { annotated: false }));
        assert!(g.count_paths() >= 3.0);
        // Snapped reads now span the full first segment: the 5-read class is the full path.
        assert!(b.classes.iter().any(|c| c.chain == vec![0, 1, 2, 3] && c.polya && c.n_reads == 5));
    }

    #[test]
    fn annotation_preferred_snapping_pulls_a_strong_offset_site_onto_annotation() {
        // W2b / 053-like: an annotated intron (200,300) whose acceptor the aligner places 2 bp away
        // (302) with strong support (20 reads). Slide is off here (no genome), isolating (b).
        let txs = vec![tx("t1", '+', vec![(100, 200), (300, 400)])];
        let loci = cluster_loci(&txs);
        let mut reads = Vec::new();
        for _ in 0..20 { reads.push(read(vec![(100, 200), (302, 400)], false, false, true)); }
        let rs: Vec<&AlignedRead> = reads.iter().collect();
        // Default (annot_snap_tol 0): the strongly supported raw acceptor 302 keeps its coordinate,
        // so the 20 reads form a novel junction and are NOT the annotated chain.
        let base = build_locus(&loci[0], &txs, &rs, &LocusParams { slide_equivalent: false, ..LocusParams::default() }, None);
        assert!(!base.classes.iter().any(|c| c.n_reads == 20 && base.annotated_paths[0].1.contains_chain(&c.chain)),
                "without annotation-preferred snapping the strong off-site stays novel");
        // With annot_snap_tol 10 the acceptor snaps to the annotated 300 and the 20 reads become the
        // annotated chain.
        let snapped = build_locus(&loci[0], &txs, &rs, &LocusParams { slide_equivalent: false, annot_snap_tol: 10, ..LocusParams::default() }, None);
        assert!(snapped.classes.iter().any(|c| c.n_reads == 20 && snapped.annotated_paths[0].1.contains_chain(&c.chain)),
                "annotation-preferred snapping makes the reads compatible with the annotated chain");
    }

    #[test]
    fn micro_intron_collapse_makes_reads_compatible_and_keeps_original_coords() {
        // W2c / 098-like: an annotated transcript with a 2 bp intron and a 3 bp exon that the aligner
        // spans as one exon. Reads: [(100,205),(400,500)]. min_intron 0 leaves the reads incompatible
        // with the annotated chain; min_intron 30 collapses the 2 bp intron, makes them compatible,
        // and records the original coordinates for verbatim output.
        let txs = vec![tx("t1", '+', vec![(100, 200), (202, 205), (400, 500)])];
        let loci = cluster_loci(&txs);
        let mut reads = Vec::new();
        for _ in 0..20 { reads.push(read(vec![(100, 205), (400, 500)], false, false, true)); }
        let rs: Vec<&AlignedRead> = reads.iter().collect();
        let base = build_locus(&loci[0], &txs, &rs, &LocusParams { slide_equivalent: false, ..LocusParams::default() }, None);
        assert!(!base.classes.iter().any(|c| c.n_reads == 20 && base.annotated_paths[0].1.contains_chain(&c.chain)),
                "without micro-intron collapse the reads span the 2 bp intron and are not the annotated chain");
        assert!(base.annotated_original_exons.is_none());
        let collapsed = build_locus(&loci[0], &txs, &rs, &LocusParams { slide_equivalent: false, min_intron: 30, ..LocusParams::default() }, None);
        assert!(collapsed.classes.iter().any(|c| c.n_reads == 20 && collapsed.annotated_paths[0].1.contains_chain(&c.chain)),
                "collapsing the 2 bp intron makes the reads the annotated chain");
        let orig = collapsed.annotated_original_exons.expect("original coordinates recorded");
        assert_eq!(orig, vec![("t1".to_string(), vec![(100, 200), (202, 205), (400, 500)])],
                   "the original micro-intron coordinates are kept for verbatim output");
    }

    #[test]
    fn clipped_read_starts_do_not_make_transcript_ends() {
        // Annotated 2-exon transcript; 20 reads whose alignment starts exactly at exon 2's acceptor
        // with a 40 bp 5' soft clip (a clipped short first exon). They must not become a TSS.
        let txs = vec![tx("t1", '+', vec![(100, 200), (300, 400)])];
        let loci = cluster_loci(&txs);
        let mut reads = Vec::new();
        for _ in 0..20 {
            let mut r = read(vec![(300, 400)], false, false, true);
            r.clip_left = 40;
            reads.push(r);
        }
        for _ in 0..5 {
            reads.push(read(vec![(100, 200), (300, 400)], false, false, true));
        }
        let rs: Vec<&AlignedRead> = reads.iter().collect();
        let b = build_locus(&loci[0], &txs, &rs, &LocusParams::default(), None);
        let g = SpliceGraph::from_export(&b.graph);
        // Only the annotated start is admissible; clipped reads are not "at start".
        assert_eq!(b.graph.sources.len(), 1);
        assert!(g.is_source(0));
        let clipped: Vec<_> = b.classes.iter().filter(|c| c.chain == vec![1]).collect();
        assert_eq!(clipped.len(), 1);
        assert!(!clipped[0].at_start);
        assert!(clipped[0].at_end);
        assert_eq!(clipped[0].n_reads, 20);
    }

    #[test]
    fn genome_distinguishes_clipped_exon_from_novel_start() {
        // Exon 1 = [100,200), exon 2 = [300,400). Genome: exon-1 tail is "ACGTACGTACGT", elsewhere "N".
        let mut seq = vec![b'N'; 500];
        let tail = b"ACGTACGTACGTACGTACGT";
        seq[180..200].copy_from_slice(tail);
        let genome = LocusSequence { start: 0, seq };
        let txs = vec![tx("t1", '+', vec![(100, 200), (300, 400)])];
        let loci = cluster_loci(&txs);
        let mut reads = Vec::new();
        // 20 reads clipped at exon 2's acceptor whose clip matches exon 1's tail: clipped exon.
        for _ in 0..20 {
            let mut r = read(vec![(300, 400)], false, false, true);
            r.clip_left = 20;
            r.clip_left_seq = tail.to_vec();
            reads.push(r);
        }
        // 20 reads clipped at the same acceptor with unrelated sequence: a genuine start.
        for _ in 0..20 {
            let mut r = read(vec![(300, 400)], false, false, true);
            r.clip_left = 20;
            r.clip_left_seq = b"TTTTTTTTTTGGGGGGGGGG".to_vec();
            reads.push(r);
        }
        for _ in 0..5 {
            reads.push(read(vec![(100, 200), (300, 400)], false, false, true));
        }
        let rs: Vec<&AlignedRead> = reads.iter().collect();
        let b = build_locus(&loci[0], &txs, &rs, &LocusParams::default(), Some(&genome));
        let exon_clipped: Vec<_> = b.classes.iter().filter(|c| c.chain == vec![1] && !c.at_start).collect();
        let genuine: Vec<_> = b.classes.iter().filter(|c| c.chain == vec![1] && c.at_start).collect();
        assert_eq!(exon_clipped.iter().map(|c| c.n_reads).sum::<u32>(), 20);
        assert_eq!(genuine.iter().map(|c| c.n_reads).sum::<u32>(), 20);
    }

    #[test]
    fn reverse_strand_is_transcript_oriented() {
        let txs = vec![tx("t1", '-', vec![(100, 200), (300, 400)])];
        let loci = cluster_loci(&txs);
        let mut reads = Vec::new();
        for _ in 0..4 {
            // Genomic left end carries the poly(T) clip: transcript 3' end.
            reads.push(read(vec![(100, 200), (300, 380)], true, true, false));
        }
        let rs: Vec<&AlignedRead> = reads.iter().collect();
        let b = build_locus(&loci[0], &txs, &rs, &LocusParams::default(), None);
        let g = SpliceGraph::from_export(&b.graph);
        // Read 5' ends at 380 snap to the annotated start at 400: segments [300,400) (id 0), [100,200) (id 1).
        assert_eq!(g.n_segments(), 2);
        assert_eq!(b.annotated_paths[0].1, Path(vec![0, 1]));
        assert_eq!(b.classes.len(), 1);
        assert_eq!(b.classes[0].chain, vec![0, 1]);
        assert!(b.classes[0].polya);
        assert_eq!(b.observation_version, 2);
        assert_eq!(b.classes[0].start_off, 30); // physical 20bp loss, centre of [20,40)
        assert_eq!(g.edge_kind(0, 1), Some(EdgeKind::Junction { annotated: true }));
    }

    #[test]
    fn physical_cells_preserve_near_end_losses_and_novel_consecutive_junctions() {
        let txs = vec![tx("known", '+', vec![(100, 400)])];
        let loci = cluster_loci(&txs);
        let reads = vec![read(vec![(125, 200), (300, 385)], false, false, true); 5];
        let refs = reads.iter().collect::<Vec<_>>();
        let b = build_locus(&loci[0], &txs, &refs, &LocusParams::default(), None);
        let g = SpliceGraph::from_export(&b.graph);
        let c = &b.classes[0];
        assert_eq!(c.start_off, 30);
        assert_eq!(c.end_off, 10);
        assert_eq!(g.edge_kind(c.chain[0], c.chain[1]), Some(EdgeKind::Junction { annotated: false }));
        assert!(c.at_start && c.at_end); // ancillary snapping must not erase physical offsets
    }

    #[test]
    fn old_json_is_explicitly_legacy() {
        let txs = vec![tx("t", '+', vec![(100, 200)])];
        let l = cluster_loci(&txs);
        let b = build_locus(&l[0], &txs, &[], &LocusParams::default(), None);
        let mut value = serde_json::to_value(b).unwrap();
        value.as_object_mut().unwrap().remove("observation_version");
        let old: BuiltLocus = serde_json::from_value(value).unwrap();
        assert_eq!(old.observation_version, 1);
    }

    #[test]
    fn snapping_support_keeps_its_target_when_physical_chain_starts_before_it() {
        for (strand, inner, blocks) in [('+', (200, 300), (195, 300)), ('-', (100, 200), (100, 205))] {
            let txs = vec![tx("outer", strand, vec![(100, 300)]), tx("inner", strand, vec![inner])];
            let loci = cluster_loci(&txs);
            let reads = vec![read(vec![blocks], strand == '-', strand == '-', strand == '+'); 5];
            let refs = reads.iter().collect::<Vec<_>>();
            let b = build_locus(&loci[0], &txs, &refs, &LocusParams::default(), None);
            assert_eq!(b.classes[0].chain[0], 0); // physical start remains on the upstream segment
            assert!(b.classes[0].at_start);
            assert!(b.end_support.as_ref().unwrap().contains(&(1, true, 5, 5))); // target is downstream
            assert!(!b.end_support.as_ref().unwrap().iter().any(|&(s,start,_,_)| s==0 && start));
        }
    }

    // R3 phase-4 E1: a weak novel read-end cluster (>= end_atom_m reads but below the locus-max
    // fraction gate) is admitted as a graph source ONLY under --end-anchor read-anchored; legacy keeps
    // the v14 min_start_frac / min_start_reads rule so it is not admitted.
    #[test]
    fn e1_read_anchored_admits_weak_novel_end_below_locus_max() {
        // First exon spans 100..400 so distinct 5' starts can sit >50 bp apart inside it.
        let txs = vec![tx("t1", '+', vec![(100, 400), (600, 700), (900, 1000)])];
        let loci = cluster_loci(&txs);
        let mut reads = Vec::new();
        // Dominant novel 5' start at 200 (100 reads): well above every admission bar.
        for _ in 0..100 { reads.push(read(vec![(200, 400), (600, 700), (900, 1000)], false, false, true)); }
        // Weak novel 5' start at 350 (3 reads): 3 < min_start_reads(5) and 3 < min_start_frac*max(=5).
        for _ in 0..3 { reads.push(read(vec![(350, 400), (600, 700), (900, 1000)], false, false, true)); }
        let refs: Vec<&AlignedRead> = reads.iter().collect();
        let src_at = |b: &BuiltLocus, pos: i64| -> bool {
            b.graph.sources.iter().any(|&(s, _)| b.graph.segments.iter().any(|seg| seg.id == s && seg.start == pos))
        };
        let legacy = build_locus(&loci[0], &txs, &refs, &LocusParams::default(), None);
        assert!(src_at(&legacy, 200), "legacy admits the dominant novel start");
        assert!(!src_at(&legacy, 350), "legacy rejects the weak novel start (below locus-max)");
        let ra = build_locus(&loci[0], &txs, &refs, &LocusParams { end_model_kind: "read-anchored".into(), end_atom_m: 3, ..LocusParams::default() }, None);
        assert!(src_at(&ra, 200), "read-anchored admits the dominant novel start");
        assert!(src_at(&ra, 350), "read-anchored admits the weak novel start (>= end_atom_m reads)");
        // R3 phase-7: bayes with bayes_graph "read-anchored" reuses the E1 admission (PacBio graph);
        // with bayes_graph "legacy" it keeps the v14 fraction rule (ONT/legacy graph). In both cases
        // the additive raw termini are emitted (like ont-anchored).
        let bra = build_locus(&loci[0], &txs, &refs, &LocusParams { end_model_kind: "bayes".into(), end_atom_m: 3, ..LocusParams::default() }, None);
        assert!(src_at(&bra, 350), "bayes+read-anchored graph admits the weak novel start");
        assert!(bra.classes.iter().any(|c| !c.termini.is_empty()), "bayes emits raw termini");
        let bleg = build_locus(&loci[0], &txs, &refs, &LocusParams { end_model_kind: "bayes".into(), bayes_graph: "legacy".into(), end_atom_m: 3, ..LocusParams::default() }, None);
        assert!(!src_at(&bleg, 350), "bayes+legacy graph rejects the weak novel start (locus-max rule)");
        assert!(bleg.classes.iter().any(|c| !c.termini.is_empty()), "bayes emits raw termini under legacy graph too");
    }

    // R3 phase-4 off bit-identity (builder side): the default LocusParams is "legacy" and produces a
    // graph identical to explicitly-legacy; the read-anchored branch is not taken.
    #[test]
    fn e1_default_is_legacy_no_op() {
        assert_eq!(LocusParams::default().end_model_kind, "legacy");
        assert_eq!(LocusParams::default().end_atom_m, 3);
        let txs = vec![tx("t1", '+', vec![(100, 400), (600, 700), (900, 1000)])];
        let loci = cluster_loci(&txs);
        let mut reads = Vec::new();
        for _ in 0..100 { reads.push(read(vec![(200, 400), (600, 700), (900, 1000)], false, false, true)); }
        for _ in 0..3 { reads.push(read(vec![(350, 400), (600, 700), (900, 1000)], false, false, true)); }
        let refs: Vec<&AlignedRead> = reads.iter().collect();
        let a = build_locus(&loci[0], &txs, &refs, &LocusParams::default(), None);
        let b = build_locus(&loci[0], &txs, &refs, &LocusParams { end_model_kind: "legacy".into(), ..LocusParams::default() }, None);
        assert_eq!(a.graph.sources, b.graph.sources);
        assert_eq!(a.graph.sinks, b.graph.sinks);
        assert_eq!(a.classes.len(), b.classes.len());
    }

    #[test]
    fn seq_meta_classifies_splice_motifs_and_downstream_a_both_strands() {
        // Build a synthetic 250-bp genome starting at 0.
        // Plus strand intron 50..100: GT..AG; intron 120..170: GC..AG; non-canon 170..190: AA..TT.
        // Downstream of 210: 15 A's in 20 bp (a_frac = 0.75, max_run = 10).
        let mut seq = vec![b'C'; 250];
        seq[50] = b'G'; seq[51] = b'T'; seq[98] = b'A'; seq[99] = b'G';
        seq[120] = b'G'; seq[121] = b'C'; seq[168] = b'A'; seq[169] = b'G';
        seq[170] = b'A'; seq[171] = b'A'; seq[188] = b'T'; seq[189] = b'T';
        seq[210..220].fill(b'A');
        seq[222..227].fill(b'A');
        let g = LocusSequence { start: 0, seq };
        assert_eq!(classify_splice_motif(&g, 50, 100, true), 0); // GT-AG
        assert_eq!(classify_splice_motif(&g, 120, 170, true), 1); // GC-AG
        assert_eq!(classify_splice_motif(&g, 170, 190, true), 3); // NonCanonical
        let (frac, run) = measure_downstream_a(&g, 210, true).unwrap();
        assert!((frac - 0.75).abs() < 1e-6);
        assert_eq!(run, 10);

        // Minus strand: revcomp(GT-AG)=CT-AC, revcomp(GC-AG)=CT-GC, revcomp(AT-AC)=GT-AT.
        let mut seqm = vec![b'G'; 250];
        seqm[50] = b'C'; seqm[51] = b'T'; seqm[98] = b'A'; seqm[99] = b'C';
        seqm[120] = b'C'; seqm[121] = b'T'; seqm[168] = b'G'; seqm[169] = b'C';
        seqm[170] = b'G'; seqm[171] = b'T'; seqm[198] = b'A'; seqm[199] = b'T';
        // Downstream of 3' end at pos3=30 on '-' strand is coords 10..30 (target = 'T').
        seqm[18..30].fill(b'T');
        let gm = LocusSequence { start: 0, seq: seqm };
        assert_eq!(classify_splice_motif(&gm, 50, 100, false), 0);
        assert_eq!(classify_splice_motif(&gm, 120, 170, false), 1);
        assert_eq!(classify_splice_motif(&gm, 170, 200, false), 2);
        let (fracm, runm) = measure_downstream_a(&gm, 30, false).unwrap();
        assert!((fracm - 0.60).abs() < 1e-6);
        assert_eq!(runm, 12);
    }

    #[test]
    fn seq_meta_emits_phased_pairs_and_is_none_by_default() {
        let txs = vec![tx("t1", '+', vec![(100, 200), (300, 400), (500, 600)])];
        let loci = cluster_loci(&txs);
        let rs = vec![read(vec![(100, 200), (300, 400), (500, 600)], false, false, true); 4];
        let refs: Vec<&AlignedRead> = rs.iter().collect();
        let off = build_locus(&loci[0], &txs, &refs, &LocusParams::default(), None);
        assert!(off.junction_seq_meta.is_none());
        assert!(off.phased_junction_pairs.is_none());
        let mut seq = vec![b'C'; 700];
        seq[200] = b'G'; seq[201] = b'T'; seq[298] = b'A'; seq[299] = b'G';
        seq[400] = b'G'; seq[401] = b'T'; seq[498] = b'A'; seq[499] = b'G';
        seq[600..612].fill(b'A');
        let g = LocusSequence { start: 0, seq };
        let on = build_locus(&loci[0], &txs, &refs, &LocusParams { seq_meta: true, ..LocusParams::default() }, Some(&g));
        let jmeta = on.junction_seq_meta.as_ref().unwrap();
        assert_eq!(jmeta.len(), 2);
        assert!(jmeta.iter().all(|m| m.motif == 0 && m.nearest_annot_dist == 0));
        let emeta = on.end_seq_meta.as_ref().unwrap();
        assert_eq!(emeta.len(), 1);
        assert!((emeta[0].downstream_a_frac - 0.6).abs() < 1e-6 && emeta[0].max_a_run == 12);
        let pairs = on.phased_junction_pairs.as_ref().unwrap();
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0], (0, 1, 1, 2, 4, true));
    }

    #[test]
    fn pas_hexamer_and_upstream_gated_atract_work_on_both_strands() {
        let mut seq = vec![b'C'; 200];
        seq[100..107].fill(b'A');
        let g = LocusSequence { start: 0, seq: seq.clone() };
        let (pas, atract) = measure_pas_and_atract(&g, 100, true);
        assert_eq!(pas, 0.0);
        assert!(atract);

        let mut seq_pas = seq.clone();
        seq_pas[75..81].copy_from_slice(b"AATAAA");
        let g_pas = LocusSequence { start: 0, seq: seq_pas };
        let (pas, atract) = measure_pas_and_atract(&g_pas, 100, true);
        assert!((pas - 2.2).abs() < 1e-6);
        assert!(!atract);

        let mut seq_minus = vec![b'G'; 200];
        seq_minus[90..97].fill(b'T');
        let g_m0 = LocusSequence { start: 0, seq: seq_minus.clone() };
        assert_eq!(measure_pas_and_atract(&g_m0, 100, false), (0.0, true));
        seq_minus[120..126].copy_from_slice(b"TTTAAT");
        let g_m1 = LocusSequence { start: 0, seq: seq_minus };
        let (pas_m, atract_m) = measure_pas_and_atract(&g_m1, 100, false);
        assert!((pas_m - 1.6).abs() < 1e-6);
        assert!(!atract_m);
    }
}
