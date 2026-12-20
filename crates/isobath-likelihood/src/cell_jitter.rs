//! Explicit observation-cell error channel, not a base-coordinate jitter model.
//!
//! Each of four endpoint-cell moves has probability alpha/4. A move crosses only adjacency
//! edges, preserves internal splice boundaries, and must leave a valid (at least one-base)
//! physical cell. Rejected moves emit the unchanged cell. Allowed moves are reciprocal, so H
//! is symmetric and normalized on the complete graph-cell universe, including unobserved cells.
//! Its adjoint rows can therefore be constructed locally without enumerating transcript paths.

use isobath_graph::{EdgeKind, GraphExport, SegId};
use isobath_reads::{ReadClass, OFFSET_BIN};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// One nonnegative latent-cell contribution to an observed cell's likelihood.
#[derive(Clone, Debug)]
pub struct LatentCell {
    pub chain: Vec<SegId>,
    pub start_off: u32,
    pub end_off: u32,
    pub weight: f64,
}

/// Fixed-graph H-adjoint for observed physical cells; metadata labels and poly(A) do not move.
/// Alpha zero is identity. Calibration of EndModel is deliberately separate from this channel.
#[derive(Clone, Debug)]
pub struct CellJitterChannel {
    pub alpha: f64,
    pub rows: Arc<Vec<Vec<LatentCell>>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Cell {
    chain: Vec<SegId>,
    start: u32,
    end: u32,
}

struct Geometry {
    lengths: Vec<u32>,
    previous: Vec<Option<SegId>>,
    next: Vec<Option<SegId>>,
    edges: HashSet<(SegId, SegId)>,
}
impl Geometry {
    fn new(g: &GraphExport) -> Result<Self, String> {
        let n = g.segments.len();
        let mut lengths = vec![0; n];
        for s in &g.segments {
            if s.id as usize >= n
                || lengths[s.id as usize] != 0
                || s.end <= s.start
                || s.end - s.start > u32::MAX as i64
            {
                return Err(
                    "cell jitter requires unique contiguous segment IDs and positive u32 lengths"
                        .into(),
                );
            }
            lengths[s.id as usize] = (s.end - s.start) as u32;
        }
        let mut previous = vec![None; n];
        let mut next = vec![None; n];
        for &(a, b, k) in &g.edges {
            if a as usize >= n || b as usize >= n || a >= b {
                return Err("cell jitter requires a DAG in segment-ID order".into());
            }
            if k != EdgeKind::Adjacent {
                continue;
            }
            let sa = g.segments.iter().find(|s| s.id == a).unwrap();
            let sb = g.segments.iter().find(|s| s.id == b).unwrap();
            if sa.end != sb.start && sb.end != sa.start {
                return Err("cell jitter adjacency must join contiguous genomic segments".into());
            }
            if next[a as usize].is_some_and(|v| v != b)
                || previous[b as usize].is_some_and(|v| v != a)
            {
                return Err("cell jitter needs unique adjacent predecessor and successor".into());
            }
            next[a as usize] = Some(b);
            previous[b as usize] = Some(a);
        }
        Ok(Self {
            lengths,
            previous,
            next,
            edges: g.edges.iter().map(|e| (e.0, e.1)).collect(),
        })
    }
    fn valid(&self, c: &Cell) -> bool {
        let Some(&first) = c.chain.first() else {
            return false;
        };
        let last = *c.chain.last().unwrap();
        if c.chain.iter().any(|&s| s as usize >= self.lengths.len()) {
            return false;
        }
        if c.chain
            .windows(2)
            .any(|w| !self.edges.contains(&(w[0], w[1])))
        {
            return false;
        }
        let x = c.start as u64 * OFFSET_BIN as u64;
        let y = c.end as u64 * OFFSET_BIN as u64;
        let span: u64 = c
            .chain
            .iter()
            .map(|&s| self.lengths[s as usize] as u64)
            .sum();
        x < self.lengths[first as usize] as u64
            && y < self.lengths[last as usize] as u64
            && x + y < span
    }
    /// 0/1 move the start inward/outward; 2/3 move the end inward/outward. Inverses use d^1.
    fn moved(&self, c: &Cell, d: usize) -> Option<Cell> {
        let mut z = c.clone();
        let first = c.chain[0] as usize;
        let last = *c.chain.last().unwrap() as usize;
        match d {
            0 => {
                if (c.start as u64 + 1) * (OFFSET_BIN as u64) < self.lengths[first] as u64 {
                    z.start += 1;
                } else if c.chain.len() > 1 && self.next[first] == Some(c.chain[1]) {
                    z.chain.remove(0);
                    z.start = 0;
                } else {
                    return None;
                }
            }
            1 => {
                if c.start > 0 {
                    z.start -= 1;
                } else {
                    let v = self.previous[first]?;
                    z.chain.insert(0, v);
                    z.start = (self.lengths[v as usize] - 1) / OFFSET_BIN;
                }
            }
            2 => {
                if (c.end as u64 + 1) * (OFFSET_BIN as u64) < self.lengths[last] as u64 {
                    z.end += 1;
                } else if c.chain.len() > 1
                    && self.previous[last] == Some(c.chain[c.chain.len() - 2])
                {
                    z.chain.pop();
                    z.end = 0;
                } else {
                    return None;
                }
            }
            3 => {
                if c.end > 0 {
                    z.end -= 1;
                } else {
                    let v = self.next[last]?;
                    z.chain.push(v);
                    z.end = (self.lengths[v as usize] - 1) / OFFSET_BIN;
                }
            }
            _ => unreachable!(),
        }
        self.valid(&z).then_some(z)
    }
    fn row(&self, c: &Cell, alpha: f64) -> Vec<LatentCell> {
        let mut terms = Vec::new();
        let step = alpha / 4.;
        let mut stay = 1.;
        if step > 0. {
            for d in 0..4 {
                if let Some(z) = self.moved(c, d) {
                    debug_assert_eq!(self.moved(&z, d ^ 1).as_ref(), Some(c));
                    terms.push((z, step));
                    stay -= step;
                }
            }
        }
        if stay > 0. {
            terms.push((c.clone(), stay));
        }
        terms.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        terms
            .into_iter()
            .map(|(z, weight)| LatentCell {
                chain: z.chain,
                start_off: z.start * OFFSET_BIN + OFFSET_BIN / 2,
                end_off: z.end * OFFSET_BIN + OFFSET_BIN / 2,
                weight,
            })
            .collect()
    }
}

impl CellJitterChannel {
    pub fn new(graph: &GraphExport, classes: &[ReadClass], alpha: f64) -> Result<Self, String> {
        if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
            return Err("cell jitter alpha must be finite and in [0,1]".into());
        }
        let geometry = Geometry::new(graph)?;
        let mut cache = HashMap::new();
        let mut rows = Vec::with_capacity(classes.len());
        for c in classes {
            if !c.alts.is_empty() || !c.err_alts.is_empty() {
                return Err("cell jitter requires primary physical observations".into());
            }
            let cell = Cell {
                chain: c.chain.clone(),
                start: c.start_off / OFFSET_BIN,
                end: c.end_off / OFFSET_BIN,
            };
            if !geometry.valid(&cell) {
                return Err("cell jitter received an invalid physical observation cell".into());
            }
            rows.push(
                cache
                    .entry(cell.clone())
                    .or_insert_with(|| geometry.row(&cell, alpha))
                    .clone(),
            );
        }
        Ok(Self {
            alpha,
            rows: Arc::new(rows),
        })
    }

    /// Apply H to the latent signal probabilities. No normalization over observed rows occurs.
    pub fn prob(
        &self,
        model: &crate::LikelihoodModel,
        class: usize,
        polya: bool,
        path: &isobath_graph::Path,
        prefix: &[f64],
        total: f64,
    ) -> f64 {
        self.rows[class]
            .iter()
            .map(|z| {
                z.weight
                    * model.prob(
                        &z.chain,
                        polya,
                        false,
                        false,
                        z.start_off as f64,
                        z.end_off as f64,
                        path,
                        prefix,
                        total,
                    )
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EndModel, ExpMixture5, LikMatrix, LikelihoodModel};
    use isobath_graph::Segment;
    fn graph(lengths: &[i64], reverse: bool) -> GraphExport {
        let total: i64 = lengths.iter().sum();
        let mut at = 0;
        let segments = lengths
            .iter()
            .enumerate()
            .map(|(i, &n)| {
                let (start, end) = if reverse {
                    (total - at - n, total - at)
                } else {
                    (at, at + n)
                };
                at += n;
                Segment {
                    id: i as u32,
                    start,
                    end,
                }
            })
            .collect();
        GraphExport {
            segments,
            edges: (1..lengths.len())
                .map(|i| (i as u32 - 1, i as u32, EdgeKind::Adjacent))
                .collect(),
            sources: vec![(0, true)],
            sinks: vec![(lengths.len() as u32 - 1, true)],
        }
    }
    fn cells(g: &Geometry) -> Vec<Cell> {
        let mut out = Vec::new();
        for a in 0..g.lengths.len() {
            for b in a..g.lengths.len() {
                for x in 0..g.lengths[a].div_ceil(OFFSET_BIN) {
                    for y in 0..g.lengths[b].div_ceil(OFFSET_BIN) {
                        let c = Cell {
                            chain: (a as u32..=b as u32).collect(),
                            start: x,
                            end: y,
                        };
                        if g.valid(&c) {
                            out.push(c);
                        }
                    }
                }
            }
        }
        out
    }
    fn class(c: &Cell, polya: bool) -> ReadClass {
        ReadClass {
            chain: c.chain.clone(),
            gstart_q: 0,
            gend_q: 0,
            polya,
            count: 1.,
            n_reads: 1,
            alts: vec![],
            err_alts: vec![],
            junction_error: 0.,
            at_start: false,
            at_end: false,
            start_off: c.start * OFFSET_BIN + OFFSET_BIN / 2,
            end_off: c.end * OFFSET_BIN + OFFSET_BIN / 2,
            termini: vec![],
        }
    }
    #[test]
    fn kernel_is_symmetric_and_normalized_with_rejected_boundary_and_crossed_moves() {
        for reverse in [false, true] {
            for lengths in [&[1][..], &[1, 3][..], &[23, 1, 42][..]] {
                let g = Geometry::new(&graph(lengths, reverse)).unwrap();
                let all = cells(&g);
                for alpha in [0., 0.3, 1.] {
                    let mut incoming = vec![0.; all.len()];
                    for (i, c) in all.iter().enumerate() {
                        let row = g.row(c, alpha);
                        assert!((row.iter().map(|r| r.weight).sum::<f64>() - 1.).abs() < 1e-14);
                        for r in row {
                            let z = Cell {
                                chain: r.chain,
                                start: r.start_off / OFFSET_BIN,
                                end: r.end_off / OFFSET_BIN,
                            };
                            let j = all.iter().position(|v| v == &z).unwrap();
                            incoming[j] += r.weight;
                            let back = g
                                .row(&z, alpha)
                                .into_iter()
                                .find(|r| {
                                    r.chain == c.chain
                                        && r.start_off / OFFSET_BIN == c.start
                                        && r.end_off / OFFSET_BIN == c.end
                                })
                                .unwrap();
                            assert!(
                                (back.weight - r.weight).abs() < 1e-14,
                                "asymmetry at {i}/{j}"
                            );
                        }
                    }
                    assert!(incoming.iter().all(|s| (s - 1.).abs() < 1e-14));
                }
            }
        }
    }
    #[test]
    fn jitter_never_removes_a_terminal_exon_or_adds_a_splice() {
        let mut ex = graph(&[3, 3], false);
        ex.edges[0].2 = EdgeKind::Junction { annotated: true };
        let g = Geometry::new(&ex).unwrap();
        let c = Cell {
            chain: vec![0, 1],
            start: 0,
            end: 0,
        };
        let r = g.row(&c, 1.);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].weight, 1.);
    }

    #[test]
    fn convolved_columns_normalize_and_emit_outside_the_latent_transcript() {
        for reverse in [false, true] {
            for lengths in [&[1][..], &[20, 1, 20][..], &[23, 3, 42][..]] {
                let ex = graph(lengths, reverse);
                let g = Geometry::new(&ex).unwrap();
                let classes: Vec<_> = cells(&g)
                    .iter()
                    .flat_map(|c| [class(c, false), class(c, true)])
                    .collect();
                let paths: Vec<_> = (0..lengths.len())
                    .flat_map(|a| {
                        (a..lengths.len())
                            .map(move |b| isobath_graph::Path((a as u32..=b as u32).collect()))
                    })
                    .collect();
                for alpha in [0., 0.3, 1.] {
                    for mixture in [
                        None,
                        Some(ExpMixture5 {
                            weight: 0.4,
                            scale: 180.,
                        }),
                    ] {
                        for dependent in [false,true] {
                        let h = CellJitterChannel::new(&ex, &classes, alpha).unwrap();
                        let em = EndModel {
                            t5: 0.6,
                            t3: 0.3,
                            scale5: 15.,
                            scale3: 40.,
                            mixture5: mixture,
                            ..EndModel::default()
                        };
                        let em=if dependent {em.with_case_weights(crate::EndCaseWeights{aa:0.35,a5_t3:0.10,t5_a3:0.15,tt:0.40}).unwrap()}else{em};
                        let model=LikelihoodModel::L1(em);
                        let lik = LikMatrix::build_with_channel(
                            &model,
                            &classes,
                            &paths,
                            &|s| lengths[s as usize] as f64,
                            &h,
                        );
                        let mut sums = vec![0.; paths.len()];
                        for row in lik.mat.outer_iterator() {
                            for (p, v) in row.iter() {
                                sums[p] += v;
                            }
                        }
                        assert!(sums.iter().all(|s| (s - 1.).abs() < 1e-12), "{sums:?}");
                        if lengths == [20, 1, 20] && alpha > 0. {
                            let ci = classes
                                .iter()
                                .position(|c| {
                                    c.chain == [0, 1]
                                        && c.start_off == 10
                                        && c.end_off == 10
                                        && !c.polya
                                })
                                .unwrap();
                            let pi = paths.iter().position(|p| p.0 == [1]).unwrap();
                            assert!(
                                lik.mat.get(ci, pi).copied().unwrap_or(0.) > 0.,
                                "outward jitter must have positive probability"
                            );
                        }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn splitting_at_existing_cell_boundaries_preserves_the_cell_channel() {
        // This property is intentionally restricted to aligned cell boundaries. Arbitrary splits
        // change the cell partition and therefore the declared cell-space channel.
        for reverse in [false, true] {
            let mut probabilities = Vec::new();
            for lengths in [&[40][..], &[20, 20][..]] {
                let ex = graph(lengths, reverse);
                let g = Geometry::new(&ex).unwrap();
                let classes: Vec<_> = cells(&g)
                    .iter()
                    .flat_map(|c| [class(c, false), class(c, true)])
                    .collect();
                let h = CellJitterChannel::new(&ex, &classes, 0.7).unwrap();
                let p = isobath_graph::Path((0..lengths.len() as u32).collect());
                let m = LikelihoodModel::L1(EndModel::default());
                let lik = LikMatrix::build_with_channel(
                    &m,
                    &classes,
                    &[p],
                    &|s| lengths[s as usize] as f64,
                    &h,
                );
                let mut result = std::collections::BTreeMap::new();
                for (i, c) in classes.iter().enumerate() {
                    let x = lengths[..c.chain[0] as usize].iter().sum::<i64>()
                        + (c.start_off / OFFSET_BIN * OFFSET_BIN) as i64;
                    let y = lengths[c.chain.last().unwrap().to_owned() as usize + 1..]
                        .iter()
                        .sum::<i64>()
                        + (c.end_off / OFFSET_BIN * OFFSET_BIN) as i64;
                    result.insert((x, y, c.polya), lik.mat.get(i, 0).copied().unwrap_or(0.));
                }
                probabilities.push(result);
            }
            assert_eq!(probabilities[0].len(), probabilities[1].len());
            for (k, p) in &probabilities[0] {
                assert!((p - probabilities[1][k]).abs() < 1e-12);
            }
        }
    }
}
