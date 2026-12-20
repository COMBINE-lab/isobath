//! Locus-level evaluation of a selected transcript set against truth.

use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};
use isobath_graph::{Path, PathNovelty, SegId, SpliceGraph};
use isobath_reads::ReadObs;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TruthTx {
    pub path: Path,
    pub abundance: f64,
    pub annotated: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TxEval {
    pub path: Path,
    pub annotated: bool,
    pub abundance: f64,
    pub recovered: bool,
    pub theta: f64,
    /// Reads simulated from this transcript (excluding injected artifacts).
    pub n_reads: u32,
    pub full_length_reads: u32,
    /// Max over its reads of |chain| / |path|.
    pub max_single_read_cov: f64,
    /// Fraction of the path's segments covered by the union of its reads.
    pub collective_cov: f64,
    /// True when the inference graph contains the truth path at all.
    pub in_graph: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FpEval {
    pub path: Path,
    pub novelty: PathNovelty,
    pub theta: f64,
    /// Reads whose chain is contained in this path.
    pub n_compatible_reads: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct LocusEval {
    pub tx: Vec<TxEval>,
    pub fp: Vec<FpEval>,
}

impl LocusEval {
    pub fn tp(&self) -> usize {
        self.tx.iter().filter(|t| t.recovered).count()
    }
    pub fn n_truth(&self) -> usize {
        self.tx.len()
    }
    pub fn n_fp(&self) -> usize {
        self.fp.len()
    }
}

fn coverage(path: &[SegId], reads: &[&ReadObs]) -> (f64, f64, u32) {
    let m = path.len().max(1) as f64;
    let mut covered: FxHashSet<SegId> = FxHashSet::default();
    let mut max_single = 0.0f64;
    let mut full = 0u32;
    for r in reads {
        for &s in &r.chain {
            covered.insert(s);
        }
        let f = r.chain.len() as f64 / m;
        max_single = max_single.max(f);
        if r.chain.len() == path.len() && r.at_start && r.at_end {
            full += 1;
        }
    }
    (max_single, covered.len() as f64 / m, full)
}

/// `selected` are (path, θ) pairs; `graph` is the inference graph (for novelty and containment).
pub fn evaluate(truth: &[TruthTx], reads: &[ReadObs], selected: &[(Path, f64)], graph: &SpliceGraph) -> LocusEval {
    let mut out = LocusEval::default();
    for (ti, t) in truth.iter().enumerate() {
        let own: Vec<&ReadObs> = reads.iter().filter(|r| r.truth == Some(ti as u32)).collect();
        let (max_single, coll, full) = coverage(&t.path.0, &own);
        let hit = selected.iter().find(|(p, _)| *p == t.path);
        out.tx.push(TxEval {
            path: t.path.clone(),
            annotated: t.annotated,
            abundance: t.abundance,
            recovered: hit.is_some(),
            theta: hit.map(|h| h.1).unwrap_or(0.0),
            n_reads: own.len() as u32,
            full_length_reads: full,
            max_single_read_cov: max_single,
            collective_cov: coll,
            in_graph: graph.contains_path(&t.path),
        });
    }
    for (p, theta) in selected {
        if truth.iter().any(|t| t.path == *p) {
            continue;
        }
        let n_compatible = reads.iter().filter(|r| p.contains_chain(&r.chain)).count() as u32;
        out.fp.push(FpEval { path: p.clone(), novelty: graph.path_novelty(p), theta: *theta, n_compatible_reads: n_compatible });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use isobath_graph::linear_segments;

    #[test]
    fn evaluates_recovery_and_coverage() {
        let mut g = SpliceGraph::new(linear_segments(4, 100));
        let truth = vec![TruthTx { path: Path(vec![0, 1, 2, 3]), abundance: 1.0, annotated: true }];
        g.add_transcript(&truth[0].path, true);
        g.add_sink(2, false);
        let mut r1 = ReadObs::new(vec![0, 1, 2], false);
        r1.truth = Some(0);
        let mut r2 = ReadObs::new(vec![1, 2, 3], true);
        r2.truth = Some(0);
        let reads = vec![r1, r2];
        let sel = vec![(Path(vec![0, 1, 2, 3]), 0.9), (Path(vec![0, 1, 2]), 0.1)];
        let e = evaluate(&truth, &reads, &sel, &g);
        assert_eq!(e.tp(), 1);
        assert_eq!(e.n_fp(), 1);
        let t = &e.tx[0];
        assert_eq!(t.full_length_reads, 0);
        assert!((t.max_single_read_cov - 0.75).abs() < 1e-12);
        assert!((t.collective_cov - 1.0).abs() < 1e-12);
        assert!(t.in_graph);
        assert_eq!(e.fp[0].n_compatible_reads, 1);
        assert_eq!(e.fp[0].novelty.novel_ends, 1);
    }
}
