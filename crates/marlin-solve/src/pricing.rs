//! Pricing oracle: `argmax_p Σ_c w_c L_cp − λ_J·(novel junctions of p)` over all source-to-sink
//! paths of a locus, without enumerating paths.
//!
//! This is the linear-minimization oracle of the Frank-Wolfe / column-generation solver: with
//! `w_c = n_c (1−ε) / y_c` the objective is the gradient of the log-likelihood in the direction of
//! a new transcript, so a path whose value exceeds the current average improves the fit.
//!
//! # Why a DP works
//!
//! For a class `c` (chain `h`, flags `a5`/`a3`, bin offsets `d5`/`d3`, poly(A) `π`) occurring in a
//! path `p` at positions `i..=j`, the L1 likelihood factorises into
//!
//! * a 5' factor: `1−t5` if `a5 ∧ i = 0` ("anchored"), else `κ5 · e^{−U/σ5} / z5(T)` where
//!   `U = T_i` is the transcript length before the chain and `κ5 = t5 (1−e^{−20/σ5}) e^{−d5/σ5}`;
//! * a 3' factor: `1−t3` if `a3 ∧ j = m−1`, else `κ3 · e^{−V/σ3} / z3(T)` where `V` is the length
//!   after the chain;
//! * a poly(A) factor depending only on whether the 3' end is the transcript end;
//!
//! with `z(T) = 1 − e^{−T/σ}` and `T` the path length. The position-dependent parts are therefore
//! *log-additive along the path* (each segment contributes `−ℓ/σ`), the anchoring flags depend only
//! on the first and last segment, and the normalisers depend only on the total length, which is
//! known at the sink. Walking the path through an Aho-Corasick automaton over the class chains
//! (`crate::trie`) tells us exactly which classes complete at each segment, so a forward DP over
//! `(segment, automaton state, anchored flag, novel junctions, prefix length)` accumulates the
//! whole objective. Two accumulators suffice: one for classes that are 5'-anchored (no `e^{−U/σ5}`
//! factor) and one for the rest.
//!
//! # Exactness
//!
//! The DP evaluates the same expression as `EndModel::prob` except for two clamps in
//! `trunc_exp_mass`: the integration window is not clipped at the transcript end, and the mass is
//! not floored at 1e−12. The first makes the DP an upper bound, the second a lower bound by at
//! most `1e−12 · Σ_c w_c`; both vanish unless a class ends within one bin of the opposite
//! transcript end. The returned path is always rescored exactly (`exact_value`), and the DP value
//! is used as a bound, so neither affects correctness of the solver.

use std::ops::Range;

use rustc_hash::FxHashMap;
use marlin_graph::{GraphExport, Path, SegId};
use marlin_likelihood::{path_layout, EndModel, LikelihoodModel};
use marlin_reads::ReadClass;

use crate::trie::ChainTrie;

/// The DAG in the form the DP needs: CSR successors, segment lengths, sources and sinks.
#[derive(Clone, Debug)]
pub struct PricingGraph {
    pub n_nodes: usize,
    out_start: Vec<u32>,
    out_target: Vec<u32>,
    out_novel: Vec<bool>,
    pub seg_len: Vec<f64>,
    pub is_source: Vec<bool>,
    pub is_sink: Vec<bool>,
}

impl PricingGraph {
    /// Builds from a graph export. Segment ids are the node indices and increase along every path,
    /// so ascending id order is a topological order.
    pub fn from_export(g: &GraphExport) -> Self {
        let n = g.segments.iter().map(|s| s.id as usize + 1).max().unwrap_or(0);
        let mut seg_len = vec![0.0; n];
        for s in &g.segments {
            seg_len[s.id as usize] = (s.end - s.start) as f64;
        }
        let mut edges: Vec<(u32, u32, bool)> = g.edges.iter().map(|(a, b, k)| (*a, *b, k.is_novel_junction())).collect();
        edges.sort_unstable_by_key(|e| (e.0, e.1));
        let mut out_start = vec![0u32; n + 1];
        for (a, _, _) in &edges {
            out_start[*a as usize + 1] += 1;
        }
        for i in 0..n {
            out_start[i + 1] += out_start[i];
        }
        let out_target: Vec<u32> = edges.iter().map(|e| e.1).collect();
        let out_novel: Vec<bool> = edges.iter().map(|e| e.2).collect();
        let mut is_source = vec![false; n];
        let mut is_sink = vec![false; n];
        for (s, _) in &g.sources {
            is_source[*s as usize] = true;
        }
        for (s, _) in &g.sinks {
            is_sink[*s as usize] = true;
        }
        Self { n_nodes: n, out_start, out_target, out_novel, seg_len, is_source, is_sink }
    }

    #[inline]
    fn out_range(&self, v: u32) -> Range<usize> {
        self.out_start[v as usize] as usize..self.out_start[v as usize + 1] as usize
    }
    pub fn n_edges(&self) -> usize {
        self.out_target.len()
    }
}

/// One chain of one read class (the primary chain or one of its alternatives).
#[derive(Clone, Debug)]
pub struct ChainVariant {
    /// Automaton node at which this chain ends.
    pub node: u32,
    pub class: u32,
    /// Weight share of the class (1/(1+#alternatives)).
    pub share: f64,
    /// Exonic length of the chain (bp).
    pub span: f64,
    /// Coefficients of the four (anchored?, transcript-end?) cases, without the class weight.
    pub u0: f64,
    pub u1: f64,
    pub u2: f64,
    pub u3: f64,
    pub a5: bool,
    pub a3: bool,
}

/// Everything a locus needs for repeated pricing calls at different weights.
pub struct PricingCtx {
    pub graph: PricingGraph,
    pub trie: ChainTrie,
    pub variants: Vec<ChainVariant>,
    /// Variants ending exactly at each automaton node (flat ranges into `own_flat`).
    own_at: Vec<Range<u32>>,
    own_flat: Vec<u32>,
    pub sigma5: f64,
    pub sigma3: f64,
    pub n_classes: usize,
    /// Every class chain occurs in the graph (otherwise it can never be priced).
    pub em: EndModel,
}

impl PricingCtx {
    pub fn new(graph: &GraphExport, classes: &[ReadClass], em: &EndModel) -> Self {
        let g = PricingGraph::from_export(graph);
        // Chain variants, with their exonic spans.
        let mut chains: Vec<Vec<SegId>> = Vec::new();
        let mut meta: Vec<(u32, f64, bool, bool, bool)> = Vec::new(); // class, share, polya, a5, a3
        for (ci, c) in classes.iter().enumerate() {
            for (ch, share) in c.weighted_chains() {
                chains.push(ch.to_vec());
                meta.push((ci as u32, share, c.polya, c.at_start, c.at_end));
            }
        }
        let refs: Vec<&[SegId]> = chains.iter().map(|c| c.as_slice()).collect();
        let trie = ChainTrie::build(&refs);
        let (t5, t3) = (em.t5, em.t3);
        let bin = marlin_reads::OFFSET_BIN as f64;
        let variants: Vec<ChainVariant> = chains
            .iter()
            .zip(&meta)
            .enumerate()
            .map(|(k, (ch, &(class, share, polya, a5, a3)))| {
                let c = &classes[class as usize];
                let span: f64 = ch.iter().map(|&s| g.seg_len[s as usize]).sum();
                let kap5 = t5 * (1.0 - (-bin / em.scale5).exp()) * (-(c.start_off as f64) / em.scale5).exp();
                let kap3 = t3 * (1.0 - (-bin / em.scale3).exp()) * (-(c.end_off as f64) / em.scale3).exp();
                let pa_e = if polya { em.polya_sens } else { 1.0 - em.polya_sens };
                let pa_ne = if polya { em.polya_fp } else { 1.0 - em.polya_fp };
                ChainVariant {
                    node: trie.chain_node[k],
                    class,
                    share,
                    span,
                    u0: kap5 * kap3 * pa_ne,
                    u1: (1.0 - t5) * kap3 * pa_ne,
                    u2: kap5 * (1.0 - t3) * pa_e,
                    u3: (1.0 - t5) * (1.0 - t3) * pa_e,
                    a5,
                    a3,
                }
            })
            .collect();
        // Variants grouped by their terminal automaton node.
        let mut by_node: Vec<Vec<u32>> = vec![Vec::new(); trie.len()];
        for (k, v) in variants.iter().enumerate() {
            by_node[v.node as usize].push(k as u32);
        }
        let mut own_flat = Vec::new();
        let mut own_at = Vec::with_capacity(trie.len());
        for list in by_node {
            let start = own_flat.len() as u32;
            own_flat.extend(list);
            own_at.push(start..own_flat.len() as u32);
        }
        Self { graph: g, trie, variants, own_at, own_flat, sigma5: em.scale5, sigma3: em.scale3, n_classes: classes.len(), em: *em }
    }

    /// Variants whose chain ends exactly at automaton node `q` (these are the ones that can be
    /// 5'-anchored when the path so far equals the node's string).
    #[inline]
    fn own(&self, q: u32) -> &[u32] {
        let r = &self.own_at[q as usize];
        &self.own_flat[r.start as usize..r.end as usize]
    }

    /// Exact objective of a path, `Σ_c w_c L_cp − λ_J J_p`, via the shipped likelihood.
    pub fn exact_value(&self, path: &Path, w: &[f64], classes: &[ReadClass], lambda_j: f64, novel_junctions: u32) -> f64 {
        let model = LikelihoodModel::L1(self.em);
        let (prefix, total) = path_layout(path, &|s| self.graph.seg_len[s as usize]);
        let mut acc = 0.0;
        for (ci, c) in classes.iter().enumerate() {
            if w[ci] == 0.0 {
                continue;
            }
            let l: f64 = c
                .weighted_chains()
                .iter()
                .map(|(ch, share)| share * model.prob(ch, c.polya, c.at_start, c.at_end, c.start_off as f64, c.end_off as f64, path, &prefix, total))
                .sum();
            acc += w[ci] * l;
        }
        acc - lambda_j * novel_junctions as f64
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PriceConfig {
    /// Penalty (nats) per novel junction, subtracted from the path value.
    pub lambda_j: f64,
    /// Novel junctions are counted up to this value (paths beyond it are indistinguishable).
    pub j_cap: u32,
    /// Abort and report `truncated` when the state arena exceeds this many entries.
    pub state_budget: usize,
    /// Drop dominated states (exact; disable only for testing).
    pub dominance: bool,
}

impl Default for PriceConfig {
    fn default() -> Self {
        Self { lambda_j: 1.0, j_cap: 8, state_budget: 50_000_000, dominance: true }
    }
}

#[derive(Clone, Debug)]
pub struct Priced {
    /// DP value of the best path (an upper bound on its exact value; see the module docs).
    pub value: f64,
    pub path: Path,
    pub novel_junctions: u32,
    pub states: usize,
    pub truncated: bool,
}

#[derive(Clone, Copy, Debug)]
struct St {
    q: u32,
    beta: bool,
    j: u32,
    l: f64,
    s0: f64,
    s1: f64,
    back: u32,
    node: u32,
}

const NO_BACK: u32 = u32::MAX;

/// Best path under the linear objective `Σ_c w_c L_cp − λ_J J_p`.
///
/// `w` has one entry per read class (as given to [`PricingCtx::new`]).
pub fn price(ctx: &PricingCtx, w: &[f64], cfg: PriceConfig) -> Option<Priced> {
    price_k(ctx, w, cfg, 1).into_iter().next()
}

/// The best path ending at each admissible sink, the `k` highest-valued first. The overall best is
/// exact (see [`price`]); the rest are a diverse shortlist for the column-generation loop, not the
/// k best paths overall.
pub fn price_k(ctx: &PricingCtx, w: &[f64], cfg: PriceConfig, k: usize) -> Vec<Priced> {
    assert_eq!(w.len(), ctx.n_classes);
    let g = &ctx.graph;
    let (s5, s3) = (ctx.sigma5, ctx.sigma3);
    let mut arena: Vec<St> = Vec::new();
    // Per node: Pareto-pruned states keyed by (q, beta, j).
    let mut at: Vec<FxHashMap<(u32, bool, u32), Vec<u32>>> = vec![FxHashMap::default(); g.n_nodes];
    let mut truncated = false;

    // Contribution of the classes completing at automaton state `q` with prefix length `l`, when
    // the path continues past this node (so no class can be at the transcript end).
    let book = |q: u32, beta: bool, l: f64| -> (f64, f64) {
        let (mut d0, mut d1) = (0.0, 0.0);
        let mut node = q;
        let mut first = true;
        loop {
            for &vi in ctx.own(node) {
                let v = &ctx.variants[vi as usize];
                let wv = w[v.class as usize] * v.share;
                if wv == 0.0 {
                    continue;
                }
                if first && beta && v.a5 {
                    d1 += wv * v.u1;
                } else {
                    d0 += wv * v.u0 * (-(l - v.span) / s5).exp();
                }
            }
            first = false;
            let d = ctx.trie.dict[node as usize];
            // The first node in the chain of suffix links that is itself a chain end.
            node = if d == crate::trie::NONE { break } else { d };
        }
        (d0, d1)
    };
    // Value at a sink of length `t`, given the accumulators and the classes completing there.
    let close = |q: u32, beta: bool, t: f64, s0: f64, s1: f64| -> f64 {
        let (mut a0, mut a1, mut a2, mut a3v) = (s0, s1, 0.0, 0.0);
        let mut node = q;
        let mut first = true;
        loop {
            for &vi in ctx.own(node) {
                let v = &ctx.variants[vi as usize];
                let wv = w[v.class as usize] * v.share;
                if wv == 0.0 {
                    continue;
                }
                let anchored = first && beta && v.a5;
                let decay5 = (-(t - v.span) / s5).exp();
                match (anchored, v.a3) {
                    (true, true) => a3v += wv * v.u3,
                    (false, true) => a2 += wv * v.u2 * decay5,
                    (true, false) => a1 += wv * v.u1,
                    (false, false) => a0 += wv * v.u0 * decay5,
                }
            }
            first = false;
            let d = ctx.trie.dict[node as usize];
            node = if d == crate::trie::NONE { break } else { d };
        }
        let z5 = 1.0 - (-t.max(marlin_reads::OFFSET_BIN as f64) / s5).exp();
        let z3 = 1.0 - (-t.max(marlin_reads::OFFSET_BIN as f64) / s3).exp();
        a0 / (z5 * z3) + a1 / z3 + a2 / z5 + a3v
    };

    // Seed the sources.
    for v in 0..g.n_nodes as u32 {
        if !g.is_source[v as usize] {
            continue;
        }
        let q = ctx.trie.goto(0, v);
        let st = St { q, beta: ctx.trie.depth[q as usize] == 1, j: 0, l: g.seg_len[v as usize], s0: 0.0, s1: 0.0, back: NO_BACK, node: v };
        let idx = arena.len() as u32;
        arena.push(st);
        at[v as usize].entry((st.q, st.beta, st.j)).or_default().push(idx);
    }

    // Best state per sink node: (value, state index, novel junctions).
    let mut best_at: Vec<Option<(f64, u32, u32)>> = vec![None; g.n_nodes];
    for v in 0..g.n_nodes as u32 {
        if at[v as usize].is_empty() {
            continue;
        }
        let groups = std::mem::take(&mut at[v as usize]);
        for ((q, beta, j), mut idxs) in groups {
            if cfg.dominance && idxs.len() > 1 {
                prune(&mut idxs, &arena);
            }
            for &si in &idxs {
                let st = arena[si as usize];
                if g.is_sink[v as usize] {
                    let val = close(q, beta, st.l, st.s0, st.s1) - cfg.lambda_j * j as f64;
                    let slot = &mut best_at[v as usize];
                    if slot.map(|b| val > b.0).unwrap_or(true) {
                        *slot = Some((val, si, j));
                    }
                }
                let range = g.out_range(v);
                if range.is_empty() {
                    continue;
                }
                let (d0, d1) = book(q, beta, st.l);
                let (b0, b1) = (st.s0 + d0, st.s1 + d1);
                for e in range {
                    let to = g.out_target[e];
                    let novel = g.out_novel[e];
                    let len = g.seg_len[to as usize];
                    let decay = (-len / s3).exp();
                    let q2 = ctx.trie.goto(q, to);
                    let next = St {
                        q: q2,
                        beta: beta && ctx.trie.depth[q2 as usize] == ctx.trie.depth[q as usize] + 1,
                        j: (j + novel as u32).min(cfg.j_cap),
                        l: st.l + len,
                        s0: b0 * decay,
                        s1: b1 * decay,
                        back: si,
                        node: to,
                    };
                    if arena.len() >= cfg.state_budget {
                        truncated = true;
                        continue;
                    }
                    let idx = arena.len() as u32;
                    arena.push(next);
                    at[to as usize].entry((next.q, next.beta, next.j)).or_default().push(idx);
                }
            }
        }
    }

    let mut tops: Vec<(f64, u32, u32)> = best_at.into_iter().flatten().collect();
    tops.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let mut out = Vec::new();
    for (value, si, j) in tops {
        if out.len() >= k.max(1) {
            break;
        }
        // Reconstruct the path.
        let mut segs = Vec::new();
        let mut cur = si;
        loop {
            let st = arena[cur as usize];
            segs.push(st.node as SegId);
            if st.back == NO_BACK {
                break;
            }
            cur = st.back;
        }
        segs.reverse();
        let path = Path(segs);
        if out.iter().any(|p: &Priced| p.path == path) {
            continue;
        }
        out.push(Priced { value, path, novel_junctions: j, states: arena.len(), truncated });
    }
    out
}

/// Removes dominated states: at equal `(node, q, beta, j)`, a state with a shorter prefix and at
/// least as much accumulated mass in both components can be extended at least as well, because
/// every remaining factor (`e^{−L/σ5}` on later completions, `1/z(T)` at the sink) is
/// non-increasing in the prefix length.
fn prune(idxs: &mut Vec<u32>, arena: &[St]) {
    // Sorting through the index indirection makes every comparison two random reads into the state
    // arena, which on the largest loci holds tens of millions of entries and dominates the whole
    // solve. Decorating with the sort key first puts every comparison on contiguous memory. The
    // state index is the last key, so the order is total and the surviving set no longer depends on
    // how the sort happens to break ties.
    let mut keyed: Vec<(f64, f64, f64, u32)> = idxs
        .iter()
        .map(|&i| {
            let s = &arena[i as usize];
            (s.l, -s.s0, -s.s1, i)
        })
        .collect();
    keyed.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    idxs.clear();
    idxs.extend(keyed.iter().map(|k| k.3));
    let mut kept: Vec<u32> = Vec::with_capacity(idxs.len());
    for &i in idxs.iter() {
        let s = &arena[i as usize];
        // Dominated iff some kept state (with l ≤ s.l, by the sort) has both components ≥.
        if kept.iter().any(|&k| {
            let t = &arena[k as usize];
            t.s0 >= s.s0 && t.s1 >= s.s1
        }) {
            continue;
        }
        kept.push(i);
    }
    *idxs = kept;
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use marlin_graph::{EdgeKind, Segment, SpliceGraph};

    fn class(chain: Vec<SegId>, polya: bool, at_start: bool, at_end: bool, s: u32, e: u32) -> ReadClass {
        ReadClass { chain, gstart_q: 0, gend_q: 0, polya, count: 1.0, n_reads: 1, alts: vec![], err_alts: vec![], junction_error: 0.0, at_start, at_end, start_off: s, end_off: e }
    }

    /// Brute force: value of the best enumerated path under the exact likelihood.
    fn brute(graph: &GraphExport, classes: &[ReadClass], em: &EndModel, w: &[f64], lambda_j: f64) -> Option<(f64, Path)> {
        let g = SpliceGraph::from_export(graph);
        let paths = g.enumerate_paths(200_000)?;
        let ctx = PricingCtx::new(graph, classes, em);
        let mut best: Option<(f64, Path)> = None;
        for p in paths {
            let nj = g.path_novelty(&p).novel_junctions;
            let v = ctx.exact_value(&p, w, classes, lambda_j, nj);
            if best.as_ref().map(|b| v > b.0).unwrap_or(true) {
                best = Some((v, p));
            }
        }
        best
    }

    /// A chain of `n` segments of `len` bp with skip edges, all sources/sinks as given.
    fn linear_graph(n: usize, len: i64, skips: &[(SegId, SegId)], sources: &[SegId], sinks: &[SegId]) -> GraphExport {
        let segs: Vec<Segment> = (0..n).map(|i| Segment { id: i as SegId, start: i as i64 * (len + 500), end: i as i64 * (len + 500) + len }).collect();
        let mut g = SpliceGraph::new(segs);
        for i in 0..n as SegId - 1 {
            g.add_edge(i, i + 1, EdgeKind::Junction { annotated: true });
        }
        for &(a, b) in skips {
            g.add_edge(a, b, EdgeKind::Junction { annotated: false });
        }
        for &s in sources {
            g.add_source(s, true);
        }
        for &s in sinks {
            g.add_sink(s, true);
        }
        g.export()
    }

    #[test]
    fn matches_brute_force_on_a_hand_locus() {
        let g = linear_graph(6, 300, &[(0, 2), (2, 5), (1, 4)], &[0, 1], &[4, 5]);
        let em = EndModel { t5: 0.5, t3: 0.3, polya_sens: 0.8, polya_fp: 0.05, scale5: 600.0, scale3: 900.0, k5: None, k3: None };
        let classes = vec![
            class(vec![0, 1, 2], false, true, false, 10, 30),
            class(vec![2, 3, 4], true, false, true, 50, 10),
            class(vec![0, 2], false, true, true, 10, 10),
            class(vec![1, 4], false, false, false, 30, 70),
            class(vec![3, 4, 5], true, true, true, 10, 10),
        ];
        let w = vec![3.0, 5.0, 1.0, 2.0, 4.0];
        let ctx = PricingCtx::new(&g, &classes, &em);
        for lj in [0.0, 2.0] {
            let cfg = PriceConfig { lambda_j: lj, ..PriceConfig::default() };
            let got = price(&ctx, &w, cfg).expect("a path");
            let (bv, bp) = brute(&g, &classes, &em, &w, lj).unwrap();
            let exact = ctx.exact_value(&got.path, &w, &classes, lj, got.novel_junctions);
            assert!((got.value - bv).abs() < 1e-9, "lj {lj}: dp {} brute {} (dp path {:?}, brute path {:?})", got.value, bv, got.path, bp);
            assert!((exact - bv).abs() < 1e-9, "rescoring: {exact} vs {bv}");
        }
    }

    #[test]
    fn dominance_does_not_change_the_optimum() {
        let g = linear_graph(8, 200, &[(0, 3), (1, 5), (3, 7), (2, 6)], &[0, 1, 2], &[6, 7]);
        let em = EndModel { t5: 0.7, t3: 0.4, polya_sens: 0.9, polya_fp: 0.02, scale5: 400.0, scale3: 1200.0, k5: None, k3: None };
        let classes = vec![
            class(vec![0, 3], false, true, false, 10, 50),
            class(vec![3, 7], true, false, true, 30, 10),
            class(vec![1, 5, 6], false, false, true, 70, 10),
            class(vec![2, 3], false, true, false, 10, 10),
        ];
        let w = vec![2.0, 6.0, 3.0, 1.0];
        let ctx = PricingCtx::new(&g, &classes, &em);
        let a = price(&ctx, &w, PriceConfig { dominance: true, ..PriceConfig::default() }).unwrap();
        let b = price(&ctx, &w, PriceConfig { dominance: false, ..PriceConfig::default() }).unwrap();
        assert!((a.value - b.value).abs() < 1e-9, "{} vs {}", a.value, b.value);
        assert!(a.states <= b.states);
        let (bv, _) = brute(&g, &classes, &em, &w, 1.0).unwrap();
        assert!((a.value - bv).abs() < 1e-9);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]
        #[test]
        fn dp_equals_enumeration(
            n in 4usize..9,
            seg_len in 150i64..500,
            skips in prop::collection::vec((0u32..7, 1u32..8), 0..5),
            chains in prop::collection::vec(prop::collection::btree_set(0u32..8, 1..4), 1..7),
            flags in prop::collection::vec((any::<bool>(), any::<bool>(), any::<bool>()), 1..7),
            weights in prop::collection::vec(0.5f64..8.0, 1..7),
            lambda_j in prop::sample::select(vec![0.0f64, 1.5]),
        ) {
            let skips: Vec<(SegId, SegId)> = skips.into_iter().filter(|(a, b)| *b > *a + 1 && (*b as usize) < n).collect();
            let sources: Vec<SegId> = (0..n as SegId).filter(|s| s % 3 == 0).collect();
            let sinks: Vec<SegId> = (0..n as SegId).filter(|s| s % 3 == 2 || *s as usize == n - 1).collect();
            let g = linear_graph(n, seg_len, &skips, &sources, &sinks);
            // Chains must be walks in the graph to be priceable; keep those that are.
            let sg = SpliceGraph::from_export(&g);
            let all: Vec<Path> = match sg.enumerate_paths(200_000) { Some(p) => p, None => return Ok(()) };
            prop_assume!(!all.is_empty());
            let mut classes = Vec::new();
            let mut w = Vec::new();
            for (k, ch) in chains.iter().enumerate() {
                let ch: Vec<SegId> = ch.iter().copied().filter(|&s| (s as usize) < n).collect();
                if ch.is_empty() || !all.iter().any(|p| p.contains_chain(&ch)) {
                    continue;
                }
                let (pa, a5, a3) = flags[k % flags.len()];
                classes.push(class(ch, pa, a5, a3, 10, 10));
                w.push(weights[k % weights.len()]);
            }
            prop_assume!(!classes.is_empty());
            let em = EndModel { t5: 0.6, t3: 0.35, polya_sens: 0.85, polya_fp: 0.03, scale5: 700.0, scale3: 1100.0, k5: None, k3: None };
            let ctx = PricingCtx::new(&g, &classes, &em);
            let cfg = PriceConfig { lambda_j, ..PriceConfig::default() };
            let got = price(&ctx, &w, cfg).expect("a path");
            let (bv, _) = brute(&g, &classes, &em, &w, lambda_j).unwrap();
            prop_assert!((got.value - bv).abs() <= 1e-9 * bv.abs().max(1.0), "dp {} brute {}", got.value, bv);
            // The returned path attains the optimum under the exact likelihood too.
            let nj = sg.path_novelty(&got.path).novel_junctions;
            let exact = ctx.exact_value(&got.path, &w, &classes, lambda_j, nj);
            prop_assert!((exact - bv).abs() <= 1e-9 * bv.abs().max(1.0), "exact {} brute {}", exact, bv);
            prop_assert!(sg.contains_path(&got.path), "returned path is not a source-to-sink walk");
        }
    }
}
