//! Read observations at segment resolution and their collapse into equivalence classes.
//!
//! BAM ingestion (noodles) is added in Phase 2; Phase 1 consumes observations produced by the
//! simulator.

pub mod io;

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use isobath_graph::SegId;

/// One aligned read reduced to the segments it covers, in order, plus end evidence.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ReadObs {
    pub chain: Vec<SegId>,
    /// Soft-clipped poly(A) (or poly(T) on the reverse strand) observed at the 3' end.
    pub polya: bool,
    /// Optional per-read weight (alignment confidence). 1.0 by default.
    pub weight: f64,
    /// Simulator-only: index of the source transcript (None for real data or injected artifacts).
    pub truth: Option<u32>,
    /// Alternative chains the read could equally have produced (ambiguous junction placement),
    /// excluding `chain` itself. The likelihood averages over `chain` and these alternatives.
    #[serde(default)]
    pub alts: Vec<Vec<SegId>>,
    /// Chains the read would have if one of its junctions were an alignment error (a spurious
    /// skip over one or more segments). Unlike `alts` these are not equally likely: they carry the
    /// junction-error rate `junction_error` between them, the primary chain and `alts` the rest.
    #[serde(default)]
    pub err_alts: Vec<Vec<SegId>>,
    /// Probability that this read's chain contains at least one erroneous junction (0 disables the
    /// error component).
    #[serde(default)]
    pub junction_error: f64,
    /// Genomic coordinates of the read's aligned span, before it is snapped to an admissible end.
    /// Kept so that a reported transcript's ends can be re-estimated from the reads assigned to it.
    #[serde(default)]
    pub gstart: i64,
    #[serde(default)]
    pub gend: i64,
    /// The read's 5' end coincides (after snapping) with an admissible transcript start.
    #[serde(default = "default_true")]
    pub at_start: bool,
    /// The read's 3' end coincides (after snapping) with an admissible transcript end.
    #[serde(default = "default_true")]
    pub at_end: bool,
    /// Distance (bp, transcript orientation) from the 5' boundary of `chain[0]` to the read's 5' end.
    #[serde(default)]
    pub start_off: u32,
    /// Distance (bp) from the read's 3' end to the 3' boundary of the last chain segment.
    #[serde(default)]
    pub end_off: u32,
}

fn default_true() -> bool {
    true
}

impl ReadObs {
    pub fn new(chain: Vec<SegId>, polya: bool) -> Self {
        Self { chain, polya, weight: 1.0, truth: None, alts: Vec::new(), err_alts: Vec::new(), junction_error: 0.0, gstart: 0, gend: 0, at_start: true, at_end: true, start_off: 0, end_off: 0 }
    }
}

/// Bin width (bp) used when collapsing end offsets into read classes.
pub const OFFSET_BIN: u32 = 20;

/// Reads with identical observable features, with their summed weight.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ReadClass {
    pub chain: Vec<SegId>,
    pub polya: bool,
    pub count: f64,
    /// Order statistics of the genomic span of the reads in this class: the 20th percentile of their
    /// starts and the 80th percentile of their ends, before any snapping. A transcript's admissible
    /// end is shared across its locus and so cannot separate two transcripts whose ends differ by
    /// less than the clustering window; these let a reported transcript's ends be re-estimated from
    /// the reads actually assigned to it. Zero when unavailable.
    #[serde(default)]
    pub gstart_q: i64,
    #[serde(default)]
    pub gend_q: i64,
    /// Number of raw reads collapsed into this class.
    pub n_reads: u32,
    /// Alternative chains (see `ReadObs::alts`).
    #[serde(default)]
    pub alts: Vec<Vec<SegId>>,
    /// Junction-error alternatives (see `ReadObs::err_alts`).
    #[serde(default)]
    pub err_alts: Vec<Vec<SegId>>,
    #[serde(default)]
    pub junction_error: f64,
    #[serde(default = "default_true")]
    pub at_start: bool,
    #[serde(default = "default_true")]
    pub at_end: bool,
    /// Bin-centre offsets (bp) of the read ends inside the terminal segments (see `ReadObs`).
    #[serde(default)]
    pub start_off: u32,
    #[serde(default)]
    pub end_off: u32,
    /// R3 phase-5 (ONT end model): the RAW genomic termini of every read collapsed into this class,
    /// as (gstart, gend) pairs in read order, before any snapping or quantile summarisation. The
    /// quantized `gstart_q`/`gend_q` order statistics drop the rare outermost full-length reads an
    /// ONT end rule needs (ledger "R3 ONT end model: step 0" Q3, ~0.2 recall); this field keeps every
    /// terminus so the ONT end re-decision can place ends from raw reads. Emitted only when the
    /// builder is asked to (under `--end-anchor ont-anchored`); empty and OMITTED otherwise, so legacy
    /// and read-anchored `loci.jsonl` stay byte-identical and older readers are unaffected.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub termini: Vec<(i64, i64)>,
}

impl ReadClass {
    /// All chains with their weights: the observed chain and its ambiguous placements share
    /// `1 − junction_error`, the junction-error corrections share `junction_error`. With no error
    /// alternatives this is the uniform average over the observed chain and its ambiguous variants.
    pub fn weighted_chains(&self) -> Vec<(&[SegId], f64)> {
        let rho = if self.err_alts.is_empty() { 0.0 } else { self.junction_error.clamp(0.0, 0.9) };
        let k = 1 + self.alts.len();
        let w = (1.0 - rho) / k as f64;
        let mut v: Vec<(&[SegId], f64)> = vec![(&self.chain, w)];
        v.extend(self.alts.iter().map(|a| (a.as_slice(), w)));
        if rho > 0.0 {
            let we = rho / self.err_alts.len() as f64;
            v.extend(self.err_alts.iter().map(|a| (a.as_slice(), we)));
        }
        v
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Key {
    chain: Vec<SegId>,
    polya: bool,
    alts: Vec<Vec<SegId>>,
    err_alts: Vec<Vec<SegId>>,
    at_start: bool,
    at_end: bool,
    start_bin: u32,
    end_bin: u32,
}

/// Collapses reads into classes; class order is deterministic (sorted by chain, then poly(A)).
pub fn collapse(reads: &[ReadObs]) -> Vec<ReadClass> {
    collapse_impl(reads, false, false)
}

/// Collapse physical endpoint cells for observation version 2. Snapping flags partition rows for
/// ancillary end diagnostics; the likelihood ignores them and offsets never depend on them.
pub fn collapse_cells(reads: &[ReadObs]) -> Vec<ReadClass> {
    collapse_impl(reads, true, false)
}

/// Like `collapse_cells`, but when `emit_termini` is set each class additionally carries the RAW
/// genomic (gstart, gend) termini of the reads collapsed into it (R3 phase-5 ONT end model). The
/// class partition, ordering, counts and quantiles are IDENTICAL to `collapse_cells` regardless of
/// `emit_termini`, so with `emit_termini = false` this is byte-for-byte the same as `collapse_cells`.
pub fn collapse_cells_ext(reads: &[ReadObs], emit_termini: bool) -> Vec<ReadClass> {
    collapse_impl(reads, true, emit_termini)
}

fn collapse_impl(reads: &[ReadObs], physical_cells: bool, emit_termini: bool) -> Vec<ReadClass> {
    let mut map: FxHashMap<Key, (f64, u32)> = FxHashMap::default();
    let mut spans: FxHashMap<Key, (Vec<i64>, Vec<i64>)> = FxHashMap::default();
    for r in reads {
        if r.chain.is_empty() {
            continue;
        }
        let mut alts = r.alts.clone();
        alts.sort();
        let alts2 = alts.clone();
        let start_bin = if r.at_start && !physical_cells { 0 } else { r.start_off / OFFSET_BIN };
        let end_bin = if r.at_end && !physical_cells { 0 } else { r.end_off / OFFSET_BIN };
        let at_start = r.at_start;
        let at_end = r.at_end;
        let mut err_alts = r.err_alts.clone();
        err_alts.sort();
        let err_alts2 = err_alts.clone();
        let e = map.entry(Key { chain: r.chain.clone(), polya: r.polya, alts, err_alts, at_start, at_end, start_bin, end_bin }).or_insert((0.0, 0));
        e.0 += r.weight;
        e.1 += 1;
        if r.gstart != 0 || r.gend != 0 {
            let k2 = Key { chain: r.chain.clone(), polya: r.polya, alts: alts2, err_alts: err_alts2, at_start, at_end, start_bin, end_bin };
            let v = spans.entry(k2).or_insert((Vec::new(), Vec::new()));
            v.0.push(r.gstart);
            v.1.push(r.gend);
        }
    }
    // The same order statistics Bambu uses for a read class: robust to a minority of alignments that
    // over-reach at either end, while tracking where the bulk of the reads actually stop.
    let quantile = |v: &mut Vec<i64>, num: usize, den: usize| -> i64 {
        v.sort_unstable();
        let i = ((v.len() * num).div_ceil(den)).clamp(1, v.len()) - 1;
        v[i]
    };
    let mut out: Vec<ReadClass> = map
        .into_iter()
        .map(|(k, (count, n_reads))| {
            // Build the raw termini (paired gstart,gend per read) BEFORE `quantile` sorts the two
            // vectors independently and destroys the pairing. Populated only when requested, so the
            // default path is unchanged.
            let (gstart_q, gend_q, termini) = match spans.get_mut(&k) {
                Some((a, b)) if !a.is_empty() => {
                    let term: Vec<(i64, i64)> = if emit_termini {
                        a.iter().zip(b.iter()).map(|(&s, &e)| (s, e)).collect()
                    } else {
                        Vec::new()
                    };
                    (quantile(a, 1, 5), quantile(b, 4, 5), term)
                }
                _ => (0, 0, Vec::new()),
            };
            ReadClass {
            chain: k.chain.clone(),
            polya: k.polya,
            gstart_q,
            gend_q,
            count,
            n_reads,
            alts: k.alts,
            err_alts: k.err_alts,
            junction_error: reads.first().map(|r| r.junction_error).unwrap_or(0.0),
            at_start: k.at_start,
            at_end: k.at_end,
            start_off: k.start_bin * OFFSET_BIN + OFFSET_BIN / 2,
            end_off: k.end_bin * OFFSET_BIN + OFFSET_BIN / 2,
            termini,
        }})
        .collect();
    out.sort_by(|a, b| {
        a.chain
            .cmp(&b.chain)
            .then(a.polya.cmp(&b.polya))
            .then(a.alts.cmp(&b.alts))
            .then(a.err_alts.cmp(&b.err_alts))
            .then(a.at_start.cmp(&b.at_start))
            .then(a.at_end.cmp(&b.at_end))
            .then(a.start_off.cmp(&b.start_off))
            .then(a.end_off.cmp(&b.end_off))
    });
    out
}

/// Junction support: number of reads whose chain contains the (from, to) pair consecutively.
pub fn junction_support(reads: &[ReadObs]) -> FxHashMap<(SegId, SegId), u32> {
    let mut m = FxHashMap::default();
    for r in reads {
        for w in r.chain.windows(2) {
            *m.entry((w[0], w[1])).or_insert(0) += 1;
        }
    }
    m
}

/// Number of reads starting at / ending at each segment, and poly(A)-tailed ends.
#[derive(Default, Debug)]
pub struct EndSupport {
    pub starts: FxHashMap<SegId, u32>,
    pub ends: FxHashMap<SegId, u32>,
    pub polya_ends: FxHashMap<SegId, u32>,
    /// Starts / ends of reads whose end coincides with a transcript end (`at_start` / `at_end`);
    /// truncated reads do not count as evidence for a transcript end.
    pub flagged_starts: FxHashMap<SegId, u32>,
    pub flagged_ends: FxHashMap<SegId, u32>,
    pub flagged_polya_ends: FxHashMap<SegId, u32>,
}

pub fn end_support(reads: &[ReadObs]) -> EndSupport {
    let mut s = EndSupport::default();
    for r in reads {
        if r.chain.is_empty() {
            continue;
        }
        *s.starts.entry(r.chain[0]).or_insert(0) += 1;
        let last = *r.chain.last().unwrap();
        *s.ends.entry(last).or_insert(0) += 1;
        if r.polya {
            *s.polya_ends.entry(last).or_insert(0) += 1;
        }
        if r.at_start {
            *s.flagged_starts.entry(r.chain[0]).or_insert(0) += 1;
        }
        if r.at_end {
            *s.flagged_ends.entry(last).or_insert(0) += 1;
            if r.polya {
                *s.flagged_polya_ends.entry(last).or_insert(0) += 1;
            }
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collapse_merges_identical_observations() {
        let reads = vec![
            ReadObs::new(vec![0, 1, 2], true),
            ReadObs::new(vec![0, 1, 2], true),
            ReadObs::new(vec![0, 1, 2], false),
            ReadObs::new(vec![1, 2], false),
        ];
        let cls = collapse(&reads);
        assert_eq!(cls.len(), 3);
        assert_eq!(cls[0], ReadClass { chain: vec![0, 1, 2], gstart_q: 0, gend_q: 0, polya: false, count: 1.0, n_reads: 1, alts: vec![], err_alts: vec![], junction_error: 0.0, at_start: true, at_end: true, start_off: 10, end_off: 10, termini: vec![] });
        assert_eq!(cls[1], ReadClass { chain: vec![0, 1, 2], gstart_q: 0, gend_q: 0, polya: true, count: 2.0, n_reads: 2, alts: vec![], err_alts: vec![], junction_error: 0.0, at_start: true, at_end: true, start_off: 10, end_off: 10, termini: vec![] });
        let js = junction_support(&reads);
        assert_eq!(js[&(0, 1)], 3);
        assert_eq!(js[&(1, 2)], 4);
        let es = end_support(&reads);
        assert_eq!(es.polya_ends[&2], 2);
        assert_eq!(es.starts[&1], 1);
    }

    // R3 phase-5 (N5): the builder emits RAW assigned read termini per observation class ONLY when
    // asked to. `collapse_cells_ext(_, false)` is byte-identical to `collapse_cells` (termini empty);
    // `collapse_cells_ext(_, true)` carries every read's paired (gstart, gend) in read order, while
    // the class partition, counts and quantiles are unchanged.
    #[test]
    fn collapse_cells_ext_emits_raw_termini_only_when_requested() {
        let mk = |gs: i64, ge: i64, pa: bool| {
            let mut r = ReadObs::new(vec![0, 1, 2], pa);
            r.gstart = gs; r.gend = ge; r.at_start = false; r.at_end = false;
            r.start_off = 5; r.end_off = 5;
            r
        };
        // Three reads in one class (same chain/polya/bins) with distinct outer termini.
        let reads = vec![mk(100, 900, false), mk(150, 880, false), mk(80, 950, false)];
        let off = collapse_cells_ext(&reads, false);
        let on = collapse_cells_ext(&reads, true);
        // Same partition/counts/quantiles regardless of emit_termini.
        assert_eq!(off.len(), on.len());
        assert_eq!(off[0].n_reads, 3);
        assert_eq!((off[0].gstart_q, off[0].gend_q), (on[0].gstart_q, on[0].gend_q));
        assert_eq!(collapse_cells(&reads)[0].termini, Vec::<(i64, i64)>::new());
        assert!(off[0].termini.is_empty(), "emit_termini=false leaves termini empty (byte-identical loci.jsonl)");
        // With emit_termini, every raw paired terminus is kept, including the outermost read (80,950)
        // that the p20/p80 quantiles drop.
        let mut got = on[0].termini.clone(); got.sort();
        assert_eq!(got, vec![(80, 950), (100, 900), (150, 880)],
            "raw termini keep every read's paired (gstart, gend), including the outermost (80,950)");
        // The outermost read (80,950) is present in termini but need not be an order statistic:
        // gstart_q/gend_q are the p20/p80 summaries the ONT rule cannot rely on.
        assert!(on[0].termini.iter().any(|&(s, e)| s == 80 && e == 950));
    }
}
