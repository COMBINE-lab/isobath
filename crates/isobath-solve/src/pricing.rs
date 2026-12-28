//! Pricing oracle for `argmax_p sum_c w_c L_cp - lambda_J J_p` on an implicit splice DAG.
//!
//! The shared joint endpoint coefficients integrate physical cells exactly. A completed chain
//! contributes `[u0 exp(-U/s5) + u1 I(source)] exp(-V/s3)`; transcript-end atom terms are added
//! only at a sink. Every term shares the joint survival normalizer C(T), so one accumulator
//! suffices. No endpoint-window or artificial-floor approximation is required.
//!
//! At equal (node, automaton, anchored flag, exact novel-junction count), a shorter prefix with
//! at least the same accumulator dominates: future prefix factors decrease with length, while
//! C(T) increases. No ordering between s5 and s3 is assumed. The proof and observation contract
//! are in `docs/revision_model_design.md`.
//!
//! Exactness over paths with positive acceptance probability requires finite nonnegative weights,
//! supported exponential kernels, valid DAG input, and no state-budget truncation. Counts are never
//! saturated. Floating-point roundoff remains;
//! explicit scoring and pricing use identical physical-cell integrals.

use std::ops::Range;

use rustc_hash::FxHashMap;
use isobath_graph::{GraphExport, Path, SegId};
use isobath_likelihood::{path_layout, CellJitterChannel, EndModel, LikelihoodModel};
use isobath_reads::ReadClass;

use crate::trie::ChainTrie;

/// The DAG in the form the DP needs: CSR successors, segment lengths, sources and sinks.
#[derive(Clone, Debug)]
pub struct PricingGraph {
    pub n_nodes: usize,
    out_start: Vec<u32>,
    out_target: Vec<u32>,
    out_novel: Vec<bool>,
    /// Compact junction edge ID (`u32::MAX` for Adjacent edges, `0..n_jxns` for Junction edges).
    out_jxn_id: Vec<u32>,
    /// Sorted list of allowed next junction IDs after each junction ID (`None` = unphased).
    allowed_next_jxn: Option<Vec<Vec<u32>>>,
    /// Map from `(from, to)` segment pair to compact junction edge ID.
    jxn_id_map: FxHashMap<(SegId, SegId), u32>,
    pub seg_len: Vec<f64>,
    pub is_source: Vec<bool>,
    pub is_sink: Vec<bool>,
}

const NO_JXN: u32 = u32::MAX;

impl PricingGraph {
    /// Builds from a graph export. Segment ids are the node indices and increase along every path,
    /// so ascending id order is a topological order.
    pub fn from_export(g: &GraphExport) -> Self {
        let n = g.segments.iter().map(|s| s.id as usize + 1).max().unwrap_or(0);
        let mut seg_len = vec![0.0; n];
        for s in &g.segments {
            seg_len[s.id as usize] = (s.end - s.start) as f64;
        }
        let mut edges: Vec<(u32, u32, bool, bool)> = g
            .edges
            .iter()
            .map(|(a, b, k)| (*a, *b, k.is_novel_junction(), matches!(k, isobath_graph::EdgeKind::Junction { .. })))
            .collect();
        edges.sort_unstable_by_key(|e| (e.0, e.1));
        let mut out_start = vec![0u32; n + 1];
        for (a, _, _, _) in &edges {
            out_start[*a as usize + 1] += 1;
        }
        for i in 0..n {
            out_start[i + 1] += out_start[i];
        }
        let out_target: Vec<u32> = edges.iter().map(|e| e.1).collect();
        let out_novel: Vec<bool> = edges.iter().map(|e| e.2).collect();
        let mut out_jxn_id = Vec::with_capacity(edges.len());
        let mut jxn_id_map: FxHashMap<(SegId, SegId), u32> = FxHashMap::default();
        let mut next_jid = 0u32;
        for &(a, b, _, is_jxn) in &edges {
            if is_jxn {
                out_jxn_id.push(next_jid);
                jxn_id_map.insert((a, b), next_jid);
                next_jid += 1;
            } else {
                out_jxn_id.push(NO_JXN);
            }
        }
        let mut is_source = vec![false; n];
        let mut is_sink = vec![false; n];
        for (s, _) in &g.sources {
            is_source[*s as usize] = true;
        }
        for (s, _) in &g.sinks {
            is_sink[*s as usize] = true;
        }
        Self { n_nodes: n, out_start, out_target, out_novel, out_jxn_id, allowed_next_jxn: None, jxn_id_map, seg_len, is_source, is_sink }
    }

    /// Enable consecutive-junction phasing on this pricing graph.
    pub fn set_phased_pairs(&mut self, pairs: &[isobath_graph::JxnPair]) {
        let n_jxns = self.jxn_id_map.len();
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n_jxns];
        for &(j1, j2) in pairs {
            if let (Some(&id1), Some(&id2)) = (self.jxn_id_map.get(&j1), self.jxn_id_map.get(&j2)) {
                adj[id1 as usize].push(id2);
            }
        }
        for v in &mut adj {
            v.sort_unstable();
            v.dedup();
        }
        self.allowed_next_jxn = Some(adj);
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
    pub u0_alt: f64,
    pub u1: f64,
    pub u2: f64,
    pub u2_alt: f64,
    pub u3: f64,
    pub a5: bool,
    pub a3: bool,
}

/// Everything a locus needs for repeated pricing calls at different weights.
pub struct PricingCtx {
    pub graph: PricingGraph,
    pub trie: ChainTrie,
    pub variants: Vec<ChainVariant>,
    pub sigma5: f64,
    pub sigma3: f64,
    pub n_classes: usize,
    /// Every class chain occurs in the graph (otherwise it can never be priced).
    pub em: EndModel,
    pub channel: Option<CellJitterChannel>,
}

impl PricingCtx {
    pub fn new(graph: &GraphExport, classes: &[ReadClass], em: &EndModel) -> Self {
        Self::new_impl(graph,classes,em,None)
    }

    pub fn new_with_channel(graph:&GraphExport,classes:&[ReadClass],em:&EndModel,channel:&CellJitterChannel)->Self {
        assert_eq!(classes.len(),channel.rows.len());
        Self::new_impl(graph,classes,em,Some(channel))
    }

    /// Restrict pricing to pairwise-phased consecutive junction pairs.
    pub fn with_phased_pairs(mut self, pairs: &[isobath_graph::JxnPair]) -> Self {
        self.graph.set_phased_pairs(pairs);
        self
    }

    fn new_impl(graph:&GraphExport,classes:&[ReadClass],em:&EndModel,channel:Option<&CellJitterChannel>)->Self {
        em.validate_joint().expect("unsupported joint endpoint model for pricing");
        assert!(classes.iter().all(|c| c.alts.is_empty() && c.err_alts.is_empty()), "joint pricing requires primary-chain observations");
        let g = PricingGraph::from_export(graph);
        // Chain variants, with their exonic spans.
        let mut chains: Vec<Vec<SegId>> = Vec::new();
        let mut meta: Vec<(u32, f64, bool, u32, u32)> = Vec::new(); // class, share, polya, offsets
        for (ci, c) in classes.iter().enumerate() {
            if let Some(h)=channel {
                for z in &h.rows[ci] {chains.push(z.chain.clone());meta.push((ci as u32,z.weight,c.polya,z.start_off,z.end_off));}
                continue;
            }
            for (ch, share) in c.weighted_chains() {
                chains.push(ch.to_vec());
                meta.push((ci as u32, share, c.polya, c.start_off, c.end_off));
            }
        }
        let refs: Vec<&[SegId]> = chains.iter().map(|c| c.as_slice()).collect();
        let trie = ChainTrie::build(&refs);
        let variants: Vec<ChainVariant> = chains
            .iter()
            .zip(&meta)
            .enumerate()
            .map(|(k, (ch, &(class, share, polya, start_off, end_off)))| {
                let span: f64 = ch.iter().map(|&s| g.seg_len[s as usize]).sum();
                let jc = em.joint_coefficients(g.seg_len[ch[0] as usize], g.seg_len[*ch.last().unwrap() as usize], span, start_off as f64, end_off as f64, polya);
                ChainVariant {
                    node: trie.chain_node[k],
                    class,
                    share,
                    span,
                    u0: jc.tt,
                    u0_alt: jc.tt_alt,
                    u1: jc.a5,
                    u2: jc.a3,
                    u2_alt: jc.a3_alt,
                    u3: jc.aa,
                    a5: start_off < isobath_reads::OFFSET_BIN,
                    a3: end_off < isobath_reads::OFFSET_BIN,
                }
            })
            .collect();
        Self { graph: g, trie, variants, sigma5: em.scale5, sigma3: em.scale3, n_classes: classes.len(), em: *em,channel:channel.cloned() }
    }

    /// Exact objective of a path, `Σ_c w_c L_cp − λ_J J_p`, via the shipped likelihood.
    pub fn exact_value(&self, path: &Path, w: &[f64], classes: &[ReadClass], lambda_j: f64, novel_junctions: u32) -> f64 {
        self.likelihood_column(path,classes).iter().zip(w).map(|(p,w)|p*w).sum::<f64>()-lambda_j*novel_junctions as f64
    }

    /// Direct joint scoring with the exact same optional H-adjoint used by pricing. The column
    /// generator must use this for proposal gains, rather than an unjittered raw-chain column.
    pub fn likelihood_column(&self,path:&Path,classes:&[ReadClass])->Vec<f64> {
        let model = LikelihoodModel::L1(self.em);
        let (prefix, total) = path_layout(path, &|s| self.graph.seg_len[s as usize]);
        classes.iter().enumerate().map(|(ci,c)| {
            if let Some(h)=&self.channel {return h.prob(&model,ci,c.polya,path,&prefix,total);}
            c
                .weighted_chains()
                .iter()
                .map(|(ch, share)| share * model.prob(ch, c.polya, c.at_start, c.at_end, c.start_off as f64, c.end_off as f64, path, &prefix, total))
                .sum()
        }).collect()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PriceConfig {
    /// Penalty (nats) per novel junction, subtracted from the path value.
    pub lambda_j: f64,
    /// Abort and report `truncated` when the state arena exceeds this many entries.
    pub state_budget: usize,
    /// Drop dominated states (exact; disable only for testing).
    pub dominance: bool,
}

impl Default for PriceConfig {
    fn default() -> Self {
        Self { lambda_j: 1.0, state_budget: 50_000_000, dominance: true }
    }
}

#[derive(Clone, Debug)]
pub struct Priced {
    /// Joint-likelihood score of the best path, up to floating-point roundoff.
    pub value: f64,
    pub path: Path,
    pub novel_junctions: u32,
    pub states: usize,
    pub truncated: bool,
}

/// Oracle diagnostics remain available even when a budget prevents reaching any sink.
#[derive(Clone, Debug)]
pub struct PricingResult {
    pub candidates: Vec<Priced>,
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
    back: u32,
    node: u32,
}

#[derive(Clone, Copy, Default)]
struct WeightedChain {
    span: f64,
    u0: f64,
    u1: f64,
    u2: f64,
    u3: f64,
    u0_alt: f64,
    u2_alt: f64,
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
    price_k_result(ctx, w, cfg, k).candidates
}

/// Best-per-sink candidates and aggregate completion diagnostics.
pub fn price_k_result(ctx: &PricingCtx, w: &[f64], cfg: PriceConfig, k: usize) -> PricingResult {
    assert_eq!(w.len(), ctx.n_classes);
    assert!(w.iter().all(|x| x.is_finite() && *x >= 0.0), "pricing weights must be finite and nonnegative");
    assert!(cfg.lambda_j.is_finite() && cfg.lambda_j >= 0.0, "junction penalty must be finite and nonnegative");
    let g = &ctx.graph;
    let (s5, s3) = (ctx.sigma5, ctx.sigma3);
    let mut arena: Vec<St> = Vec::new();
    // Per node: Pareto-pruned states keyed by (q, beta, j, last_jxn).
    type StateBucket = FxHashMap<(u32, bool, u32, u32), Vec<u32>>;
    let mut at: Vec<StateBucket> = vec![FxHashMap::default(); g.n_nodes];
    let mut truncated = false;
    // Endpoint-bin/poly(A) variants of one chain share all path-dependent factors. Aggregate
    // their weighted coefficients once per oracle call, not once per visited DP state.
    let mut summed=vec![WeightedChain::default();ctx.trie.len()];
    for v in &ctx.variants {
        let a=&mut summed[v.node as usize];
        let wv=w[v.class as usize]*v.share;
        debug_assert!(a.span==0.0 || a.span==v.span);
        a.span=v.span;
        a.u0+=wv*v.u0;a.u1+=wv*v.u1;a.u2+=wv*v.u2;a.u3+=wv*v.u3;
        a.u0_alt+=wv*v.u0_alt;a.u2_alt+=wv*v.u2_alt;
    }

    // Contribution of the classes completing at automaton state `q` with prefix length `l`, when
    // the path continues past this node (so no class can be at the transcript end).
    let book = |q: u32, beta: bool, l: f64| -> f64 {
        let mut d0 = 0.0;
        let mut node = q;
        let mut first = true;
        loop {
            let v=&summed[node as usize];
            if v.span>0.0 {
                if first && beta {d0+=v.u1;}
                d0 += v.u0 * (-(l - v.span) / s5).exp();
                if let Some(m) = ctx.em.mixture5 {
                    d0 += v.u0_alt * (-(l - v.span) / m.scale).exp();
                }
            }
            first = false;
            let d = ctx.trie.dict[node as usize];
            // The first node in the chain of suffix links that is itself a chain end.
            node = if d == crate::trie::NONE { break } else { d };
        }
        d0
    };
    // Value at a sink of length `t`, given the accumulators and the classes completing there.
    let close = |q: u32, beta: bool, t: f64, s0: f64| -> f64 {
        let mut acc = s0;
        let mut node = q;
        let mut first = true;
        loop {
            let v=&summed[node as usize];
            if v.span>0.0 {
                let anchored = first && beta;
                let decay5 = (-(t - v.span) / s5).exp();
                acc += v.u0 * decay5;
                if anchored { acc += v.u1; }
                acc += v.u2 * decay5;
                if let Some(m) = ctx.em.mixture5 {
                    let decay_alt = (-(t - v.span) / m.scale).exp();
                    acc += v.u0_alt * decay_alt;
                    acc += v.u2_alt * decay_alt;
                }
                if anchored { acc += v.u3; }
            }
            first = false;
            let d = ctx.trie.dict[node as usize];
            node = if d == crate::trie::NONE { break } else { d };
        }
        let z = ctx.em.joint_normalizer(t);
        if z > 0.0 { acc / z } else { f64::NEG_INFINITY }
    };

    // Seed the sources.
    for v in 0..g.n_nodes as u32 {
        if !g.is_source[v as usize] {
            continue;
        }
        if arena.len() >= cfg.state_budget { truncated = true; continue; }
        let q = ctx.trie.goto(0, v);
        let st = St { q, beta: ctx.trie.depth[q as usize] == 1, j: 0, l: g.seg_len[v as usize], s0: 0.0, back: NO_BACK, node: v };
        let idx = arena.len() as u32;
        arena.push(st);
        at[v as usize].entry((st.q, st.beta, st.j, NO_JXN)).or_default().push(idx);
    }

    // Best state per sink node: (value, state index, novel junctions).
    let mut best_at: Vec<Option<(f64, u32, u32)>> = vec![None; g.n_nodes];
    for v in 0..g.n_nodes as u32 {
        if at[v as usize].is_empty() {
            continue;
        }
        let groups = std::mem::take(&mut at[v as usize]);
        for ((q, beta, j, last_jxn), mut idxs) in groups {
            if cfg.dominance && idxs.len() > 1 {
                prune(&mut idxs, &arena, &ctx.em);
            }
            for &si in &idxs {
                let st = arena[si as usize];
                if g.is_sink[v as usize] {
                    let val = close(q, beta, st.l, st.s0) - cfg.lambda_j * j as f64;
                    let slot = &mut best_at[v as usize];
                    if val.is_finite() && slot.map(|b| val > b.0).unwrap_or(true) {
                        *slot = Some((val, si, j));
                    }
                }
                let range = g.out_range(v);
                if range.is_empty() {
                    continue;
                }
                let b0 = st.s0 + book(q, beta, st.l);
                for e in range {
                    let next_jxn = if let Some(ref adj) = g.allowed_next_jxn {
                        let je = g.out_jxn_id[e];
                        if je != NO_JXN {
                            if last_jxn != NO_JXN && adj[last_jxn as usize].binary_search(&je).is_err() {
                                continue;
                            }
                            je
                        } else {
                            last_jxn
                        }
                    } else {
                        NO_JXN
                    };
                    let to = g.out_target[e];
                    let novel = g.out_novel[e];
                    let len = g.seg_len[to as usize];
                    let decay = (-len / s3).exp();
                    let q2 = ctx.trie.goto(q, to);
                    let next = St {
                        q: q2,
                        beta: beta && ctx.trie.depth[q2 as usize] == ctx.trie.depth[q as usize] + 1,
                        j: j + novel as u32,
                        l: st.l + len,
                        s0: b0 * decay,
                        back: si,
                        node: to,
                    };
                    if arena.len() >= cfg.state_budget {
                        truncated = true;
                        continue;
                    }
                    let idx = arena.len() as u32;
                    arena.push(next);
                    at[to as usize].entry((next.q, next.beta, next.j, next_jxn)).or_default().push(idx);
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
    PricingResult { candidates: out, states: arena.len(), truncated }
}

/// Removes dominated states: at equal `(node, q, beta, j)`, a state with a shorter prefix and at
/// least as much accumulated mass can be extended at least as well, because
/// every remaining factor (`e^{−L/σ5}` on later completions, `1/C(T)` at the sink) is
/// non-increasing in the prefix length. A zero-normalizer prefix remains extendable but is never
/// used as a dominator, since it cannot itself close at a sink.
fn prune(idxs: &mut Vec<u32>, arena: &[St], em: &EndModel) {
    // Sorting through the index indirection makes every comparison two random reads into the state
    // arena, which on the largest loci holds tens of millions of entries and dominates the whole
    // solve. Decorating with the sort key first puts every comparison on contiguous memory. The
    // state index is the last key, so the order is total and the surviving set no longer depends on
    // how the sort happens to break ties.
    let mut keyed: Vec<(f64, f64, u32)> = idxs
        .iter()
        .map(|&i| {
            let s = &arena[i as usize];
            (s.l, -s.s0, i)
        })
        .collect();
    keyed.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    idxs.clear();
    idxs.extend(keyed.iter().map(|k| k.2));
    let mut kept: Vec<u32> = Vec::with_capacity(idxs.len());
    let mut max_mass = f64::NEG_INFINITY;
    // A positive atom/atom weight guarantees C(L)>0 for every positive-length prefix.
    // Otherwise a zero-C prefix may still become valid after extension, but cannot dominate:
    // at a sink it is rejected, while a longer prefix it would remove can already be valid.
    let positive_atom = em.joint_cases().aa > 0.0;
    for &i in idxs.iter() {
        let s = &arena[i as usize];
        if !positive_atom && em.joint_normalizer(s.l) <= 0.0 {
            kept.push(i);
            continue;
        }
        // With one accumulator, a running maximum computes the exact skyline in linear time.
        if max_mass >= s.s0 {
            continue;
        }
        max_mass = s.s0;
        kept.push(i);
    }
    *idxs = kept;
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use isobath_graph::{EdgeKind, Segment, SpliceGraph};

    #[test]
    fn aggregated_endpoint_variants_match_direct_cell_objective() {
        let g=linear_graph(4,63,&[(0,2)],&[0,1],&[2,3]);
        let mut classes=Vec::new();
        for chain in [vec![1],vec![1,2],vec![2,3]] {
            for start in [10,30,50,70] {for end in [10,30,50,70] {for pa in [false,true] {for flag in [false,true] {
                classes.push(class(chain.clone(),pa,flag,!flag,start,end));
            }}}}
        }
        let w:Vec<f64>=(0..classes.len()).map(|i|if i%13==0 {0.0}else{((i%17)+1) as f64/7.0}).collect();
        for mixture5 in [None,Some(isobath_likelihood::ExpMixture5{weight:0.65,scale:700.0})] {
            let em=EndModel{scale5:12.0,scale3:80.0,mixture5,..EndModel::default()};
            let ctx=PricingCtx::new(&g,&classes,&em);
            let best=brute(&g,&classes,&em,&w,1.0).unwrap().0;
            for dominance in [false,true] {
                let got=price_k_result(&ctx,&w,PriceConfig{dominance,..PriceConfig::default()},8);
                assert!(!got.truncated);
                assert!((got.candidates[0].value-best).abs()<1e-10*best.abs().max(1.0));
                for cand in got.candidates {
                    let exact=ctx.exact_value(&cand.path,&w,&classes,1.0,cand.novel_junctions);
                    assert!((cand.value-exact).abs()<1e-10*exact.abs().max(1.0));
                }
            }
        }
    }

    #[test]
    fn aggregate_status_preserves_truncation_when_no_sink_is_reached() {
        let g=linear_graph(2,100,&[],&[0],&[1]);
        let classes=vec![class(vec![0,1],false,false,false,10,10)];
        let ctx=PricingCtx::new(&g,&classes,&EndModel::default());
        for budget in [0,1] {
            let got=price_k_result(&ctx,&[1.0],PriceConfig{state_budget:budget,..PriceConfig::default()},8);
            assert!(got.candidates.is_empty());
            assert!(got.truncated);
            assert_eq!(got.states,budget);
        }
        let full=price_k_result(&ctx,&[1.0],PriceConfig::default(),8);
        assert!(!full.truncated);
        assert_eq!(full.candidates.len(),1);
    }

    fn class(chain: Vec<SegId>, polya: bool, at_start: bool, at_end: bool, s: u32, e: u32) -> ReadClass {
        ReadClass { chain, gstart_q: 0, gend_q: 0, polya, count: 1.0, n_reads: 1, alts: vec![], err_alts: vec![], junction_error: 0.0, at_start, at_end, start_off: s, end_off: e, termini: vec![] }
    }

    #[test]
    fn cell_jitter_adjoint_pricing_matches_direct_matrix_enumeration(){
        use isobath_likelihood::{CellJitterChannel,ExpMixture5,LikMatrix};
        for seed in 0..12 {
            let lengths:Vec<i64>=(0..5).map(|i|1+((seed*17+i*13)%43) as i64).collect();
            let total:i64=lengths.iter().sum();let mut x=0;
            let segs=lengths.iter().enumerate().map(|(i,&n)|{let(start,end)=if seed%2==0{(x,x+n)}else{(total-x-n,total-x)};x+=n;Segment{id:i as u32,start,end}}).collect();
            let mut g=SpliceGraph::new(segs);
            for i in 0..4 {g.add_edge(i,i+1,EdgeKind::Adjacent);}
            g.add_edge(0,2,EdgeKind::Junction{annotated:false});
            if seed%3!=0 {g.add_edge(1,4,EdgeKind::Junction{annotated:false});}
            for i in [0,1]{g.add_source(i,true);}for i in [3,4]{g.add_sink(i,true);}
            let ex=g.export();let paths=g.enumerate_paths(1000).unwrap();
            let mut observed=std::collections::BTreeSet::new();
            for p in &paths {for a in 0..p.len(){for b in a..p.len(){
                let h=p.0[a..=b].to_vec();let span:i64=h.iter().map(|&s|lengths[s as usize]).sum();
                for x in (0..lengths[h[0] as usize]).step_by(20){for y in (0..lengths[*h.last().unwrap() as usize]).step_by(20){
                    if x+y<span {for pa in [false,true]{observed.insert((h.clone(),pa,x as u32+10,y as u32+10));}}
                }}
            }}}
            let classes:Vec<_>=observed.into_iter().enumerate().map(|(i,(h,pa,x,y))|class(h,pa,i%2==0,i%3==0,x,y)).collect();
            let w:Vec<f64>=(0..classes.len()).map(|i|if i%17==0{0.}else{((i*11+seed)%31) as f64/3.}).collect();
            for alpha in [0.,0.4,1.] {
                let h=CellJitterChannel::new(&ex,&classes,alpha).unwrap();
                let em=EndModel{t5:0.7,t3:0.4,scale5:15.,scale3:75.,mixture5:if seed%2==0{None}else{Some(ExpMixture5{weight:0.35,scale:220.})},..EndModel::default()};
                for dependent in [false,true] {
                let em=if dependent {em.with_case_weights(isobath_likelihood::EndCaseWeights{aa:0.4,a5_t3:0.05,t5_a3:0.1,tt:0.45}).unwrap()}else{em};
                let ctx=PricingCtx::new_with_channel(&ex,&classes,&em,&h);
                let mat=LikMatrix::build_with_channel(&LikelihoodModel::L1(em),&classes,&paths,&|s|lengths[s as usize] as f64,&h);
                for dominance in [false,true] {
                    let lambda_j=if seed%2==0{0.}else{1.3};
                    let mut scores:Vec<f64>=paths.iter().map(|p|-lambda_j*g.path_novelty(p).novel_junctions as f64).collect();
                    for (ci,row) in mat.mat.outer_iterator().enumerate(){for(pi,l)in row.iter(){scores[pi]+=w[ci]*l;}}
                    let want=scores.iter().copied().fold(f64::NEG_INFINITY,f64::max);
                    let got=price_k_result(&ctx,&w,PriceConfig{lambda_j,dominance,state_budget:100_000},10);
                    assert!(!got.truncated);
                    assert!((got.candidates[0].value-want).abs()<1e-10*(1.+want.abs()),"seed{seed},alpha{alpha}");
                    for p in got.candidates {let i=paths.iter().position(|v|v==&p.path).unwrap();assert!((p.value-scores[i]).abs()<1e-10*(1.+scores[i].abs()));}
                }
                let empty=price_k_result(&ctx,&w,PriceConfig{state_budget:0,..PriceConfig::default()},10);
                assert!(empty.truncated&&empty.candidates.is_empty()&&empty.states==0);
                }
            }
        }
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
        let em = EndModel { t5: 0.5, t3: 0.3, polya_sens: 0.8, polya_fp: 0.05, scale5: 600.0, scale3: 900.0, case_weights:None,mixture5: None, k5: None, k3: None };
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
        let em = EndModel { t5: 0.7, t3: 0.4, polya_sens: 0.9, polya_fp: 0.02, scale5: 400.0, scale3: 1200.0, case_weights:None,mixture5: None, k5: None, k3: None };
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

    #[test]
    fn prices_actual_junction_counts_above_eight() {
        let segs: Vec<Segment> = (0..12).map(|i| Segment { id: i, start: i as i64 * 300, end: i as i64 * 300 + 200 }).collect();
        let mut g = SpliceGraph::new(segs);
        for i in 0..11 { g.add_edge(i, i + 1, EdgeKind::Junction { annotated: false }); }
        g.add_edge(0, 3, EdgeKind::Junction { annotated: false });
        g.add_source(0, true);
        g.add_sink(11, true);
        let classes = vec![class((0..12).collect(), false, true, true, 10, 10)];
        let em = EndModel::default();
        let ctx = PricingCtx::new(&g.export(), &classes, &em);
        let full = Path((0..12).collect());
        let full_l = ctx.exact_value(&full, &[1.0], &classes, 0.0, 11);
        let got = price(&ctx, &[1.0 / full_l], PriceConfig::default()).unwrap();
        assert_eq!(got.novel_junctions, 9);
        assert!((got.value + 9.0).abs() < 1e-9);
        assert_eq!(got.path, Path(vec![0, 3, 4, 5, 6, 7, 8, 9, 10, 11]));
    }

    #[test]
    #[should_panic(expected = "unsupported joint endpoint model")]
    fn histogram_pricing_is_rejected() {
        let em = EndModel { k5: Some(isobath_likelihood::TruncKernel::exponential(100.0)), ..EndModel::default() };
        let g = linear_graph(2, 200, &[], &[0], &[1]);
        let _ = PricingCtx::new(&g, &[class(vec![0, 1], false, true, true, 10, 10)], &em);
    }

    #[test]
    fn tiny_unequal_segments_and_reversed_scales_match_enumeration() {
        let lens = [1, 3, 17, 43, 200];
        let segs: Vec<Segment> = lens.iter().enumerate().map(|(i, &n)| Segment { id: i as u32, start: i as i64 * 300, end: i as i64 * 300 + n }).collect();
        let mut g = SpliceGraph::new(segs);
        for i in 0..4 { g.add_edge(i, i + 1, EdgeKind::Junction { annotated: true }); }
        g.add_edge(0, 3, EdgeKind::Junction { annotated: false });
        for i in 0..5 { g.add_source(i, true); g.add_sink(i, true); }
        let classes = vec![class(vec![0], false, false, false, 10, 10), class(vec![1, 2, 3], true, true, false, 10, 30), class(vec![3], false, false, true, 30, 10), class(vec![4], true, false, false, 190, 10)];
        let em = EndModel { scale5: 800.0, scale3: 20.0, ..EndModel::default() };
        let w = [5.0, 9.0, 40.0, 3.0];
        let ctx = PricingCtx::new(&g.export(), &classes, &em);
        let best = brute(&g.export(), &classes, &em, &w, 1.0).unwrap().0;
        for dominance in [false, true] {
            let got = price(&ctx, &w, PriceConfig { dominance, ..PriceConfig::default() }).unwrap();
            assert!((got.value - best).abs() < 1e-9);
            let exact = ctx.exact_value(&got.path, &w, &classes, 1.0, got.novel_junctions);
            assert!((exact - best).abs() < 1e-9);
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]
        #[test]
        fn dp_equals_enumeration(
            n in 4usize..9,
            seg_len in 1i64..500,
            skips in prop::collection::vec((0u32..7, 1u32..8), 0..5),
            chains in prop::collection::vec(prop::collection::btree_set(0u32..8, 1..4), 1..7),
            flags in prop::collection::vec((any::<bool>(), any::<bool>(), any::<bool>()), 1..7),
            weights in prop::collection::vec(0.5f64..8.0, 1..7),
            lambda_j in prop::sample::select(vec![0.0f64, 1.5]),
            scale5 in 1.0f64..2000.0,
            scale3 in 1.0f64..2000.0,
            mix_weight in prop::option::of(0.0f64..1.0),
            mix_scale in 1.0f64..2000.0,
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
            let em = EndModel { t5: 0.6, t3: 0.35, polya_sens: 0.85, polya_fp: 0.03, scale5, scale3, case_weights:None, mixture5:mix_weight.map(|weight|isobath_likelihood::ExpMixture5{weight,scale:mix_scale}), k5: None, k3: None };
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

    #[test]
    fn phased_pricing_matches_phased_brute_force_and_blocks_higher_scoring_chimera() {
        // Two alternative isoforms: [0, 2, 3, 4] and [1, 2, 3, 5] (seg 2-3 adjacent).
        // Put huge weight on [0, 2] and [3, 5] so the UNPHASED optimum is the chimera [0, 2, 3, 5],
        // while PHASED pricing must return the best phased path ([0, 2, 3, 4] or [1, 2, 3, 5]).
        let mut sg = SpliceGraph::new(vec![
            Segment { id: 0, start: 0, end: 100 },
            Segment { id: 1, start: 200, end: 300 },
            Segment { id: 2, start: 500, end: 600 },
            Segment { id: 3, start: 600, end: 700 },
            Segment { id: 4, start: 900, end: 1000 },
            Segment { id: 5, start: 1200, end: 1300 },
        ]);
        sg.add_transcript(&Path(vec![0, 2, 3, 4]), true);
        sg.add_transcript(&Path(vec![1, 2, 3, 5]), true);
        let g = sg.export();
        let classes = vec![
            class(vec![0, 2], false, true, false, 0, 0),
            class(vec![3, 5], true, false, true, 0, 0),
            class(vec![0, 2, 3, 4], true, true, true, 0, 0),
        ];
        let w = vec![50.0, 50.0, 0.01];
        let em = EndModel::default();
        let unphased_ctx = PricingCtx::new(&g, &classes, &em);
        let unphased = price(&unphased_ctx, &w, PriceConfig::default()).unwrap();
        assert_eq!(unphased.path, Path(vec![0, 2, 3, 5]), "unphased picks the chimeric recombination");

        let pairs = vec![((0, 2), (3, 4)), ((1, 2), (3, 5))];
        let mut allowed = rustc_hash::FxHashSet::default();
        for &p in &pairs { allowed.insert(p); }
        let phased_ctx = PricingCtx::new(&g, &classes, &em).with_phased_pairs(&pairs);
        let phased = price(&phased_ctx, &w, PriceConfig::default()).unwrap();
        assert!(sg.is_path_phased(&phased.path, &allowed), "phased pricing returned unphased path {:?}", phased.path);
        // Check exact match against brute force over phased paths.
        let phased_paths = sg.enumerate_paths_phased(100, &allowed).unwrap();
        let best_brute = phased_paths.iter().map(|p| {
            let nj = sg.path_novelty(p).novel_junctions;
            (phased_ctx.exact_value(p, &w, &classes, PriceConfig::default().lambda_j, nj), p.clone())
        }).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
        assert_eq!(phased.path, best_brute.1);
        assert!((phased.value - best_brute.0).abs() < 1e-11, "phased {} vs brute {}", phased.value, best_brute.0);
    }
}
