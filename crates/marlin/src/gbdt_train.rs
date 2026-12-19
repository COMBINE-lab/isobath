//! Pure-Rust histogram-based binary log-loss GBDT trainer.
//!
//! Produces [`crate::novel_prior::GbdtModel`] directly (zero train/serve skew, zero Python
//! dependencies). Uses 255-bin quantile discretization with dedicated NaN handling (evaluating both
//! `default_left = true` and `default_left = false` on every split), Newton second-order leaf-wise
//! best-first growth, L2 leaf regularization, and exact sample-weight support.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use rayon::prelude::*;

use crate::novel_prior::{GbdtModel, GbdtTree};

const NAN_BIN: u8 = 255;
const MAX_FINITE_BINS: usize = 255; // finite bins 0..=254

/// Hyperparameters for binary log-loss histogram GBDT training.
#[derive(Clone, Debug)]
pub struct GbdtTrainConfig {
    pub max_iter: usize,
    pub max_depth: usize,
    pub max_leaf_nodes: usize,
    pub min_samples_leaf: usize,
    pub max_bins: usize,
    pub learning_rate: f64,
    pub l2_regularization: f64,
    pub scale: f64,
    pub min_prob: f64,
}

impl Default for GbdtTrainConfig {
    fn default() -> Self {
        Self {
            max_iter: 100,
            max_depth: 5,
            max_leaf_nodes: 24,
            min_samples_leaf: 30,
            max_bins: 255,
            learning_rate: 0.06,
            l2_regularization: 2.0,
            scale: 22.0,
            min_prob: 0.2,
        }
    }
}

struct BinnedFeature {
    /// Sorted split thresholds `thr[b]` such that bin `b` holds values `<= thr[b]` (for `b < thr.len()`)
    /// and the last finite bin `thr.len()` holds values `> thr.last()`.
    thresholds: Vec<f64>,
    /// Number of finite bins (`thresholds.len() + 1`, at most 255; 0 if all values are NaN).
    n_bins: usize,
    /// Per-sample bin index (`0..n_bins` for finite values, `NAN_BIN = 255` for NaN).
    bins: Vec<u8>,
}

fn bin_feature(col: &[f64], max_bins: usize) -> BinnedFeature {
    let max_b = max_bins.clamp(2, MAX_FINITE_BINS);
    let mut finite: Vec<f64> = col.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return BinnedFeature {
            thresholds: Vec::new(),
            n_bins: 0,
            bins: vec![NAN_BIN; col.len()],
        };
    }
    finite.sort_unstable_by(|a, b| a.total_cmp(b));
    let mut uniq = finite.clone();
    uniq.dedup();
    let thresholds: Vec<f64> = if uniq.len() <= max_b {
        // Exact midpoints between consecutive unique values.
        uniq.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect()
    } else {
        // Quantile thresholds from sorted finite values.
        let mut thrs = Vec::with_capacity(max_b - 1);
        for q in 1..max_b {
            let pos = (q * finite.len()) / max_b;
            let idx = pos.min(finite.len() - 1);
            let v = finite[idx];
            if thrs.last().map_or(true, |&prev| v > prev) {
                thrs.push(v);
            }
        }
        // Drop any trailing threshold >= max value so the rightmost bin is non-empty.
        let max_val = *finite.last().unwrap();
        while thrs.last().is_some_and(|&t| t >= max_val) {
            thrs.pop();
        }
        thrs
    };
    let n_bins = thresholds.len() + 1;
    let bins: Vec<u8> = col
        .iter()
        .map(|&v| {
            if !v.is_finite() {
                NAN_BIN
            } else {
                // First threshold >= v gives bin b where v <= thr[b].
                let b = thresholds.partition_point(|&t| t < v);
                b.min(n_bins - 1) as u8
            }
        })
        .collect();
    BinnedFeature { thresholds, n_bins, bins }
}

#[derive(Clone, Debug)]
struct BestSplit {
    gain: f64,
    feature: usize,
    bin: u8,
    threshold: f64,
    default_left: bool,
    g_left: f64,
    h_left: f64,
    c_left: usize,
    g_right: f64,
    h_right: f64,
    c_right: usize,
}

impl BestSplit {
    fn better_than(&self, other: &Self) -> bool {
        if (self.gain - other.gain).abs() > 1e-12 {
            self.gain > other.gain
        } else {
            (self.feature, self.bin, self.default_left) < (other.feature, other.bin, other.default_left)
        }
    }
}

fn find_best_split_for_node(
    features: &[BinnedFeature],
    indices: &[usize],
    grad: &[f64],
    hess: &[f64],
    g_tot: f64,
    h_tot: f64,
    cfg: &GbdtTrainConfig,
) -> Option<BestSplit> {
    let n_tot = indices.len();
    if n_tot < 2 * cfg.min_samples_leaf {
        return None;
    }
    let l2 = cfg.l2_regularization;
    let parent_score = (g_tot * g_tot) / (h_tot + l2);
    let min_leaf = cfg.min_samples_leaf;

    let eval_feat = |fi: usize| -> Option<BestSplit> {
        let bf = &features[fi];
        if bf.thresholds.is_empty() || bf.n_bins < 2 {
            return None;
        }
        let nb = bf.n_bins;
        let mut g_bin = [0.0f64; MAX_FINITE_BINS];
        let mut h_bin = [0.0f64; MAX_FINITE_BINS];
        let mut c_bin = [0usize; MAX_FINITE_BINS];
        let mut g_nan = 0.0f64;
        let mut h_nan = 0.0f64;
        let mut c_nan = 0usize;

        for &idx in indices {
            let b = bf.bins[idx];
            if b == NAN_BIN {
                g_nan += grad[idx];
                h_nan += hess[idx];
                c_nan += 1;
            } else {
                let bi = b as usize;
                g_bin[bi] += grad[idx];
                h_bin[bi] += hess[idx];
                c_bin[bi] += 1;
            }
        }

        let mut best: Option<BestSplit> = None;
        let mut gl_fin = 0.0f64;
        let mut hl_fin = 0.0f64;
        let mut cl_fin = 0usize;

        // Try splitting after each finite bin b in 0..nb-1 (values <= thresholds[b] go left).
        for b in 0..(nb - 1) {
            gl_fin += g_bin[b];
            hl_fin += h_bin[b];
            cl_fin += c_bin[b];

            // Case A: NaN -> right (default_left = false), or no NaNs present.
            let dirs: &[bool] = if c_nan > 0 { &[false, true] } else { &[true] };
            for &def_left in dirs {
                let (gl, hl, cl) = if def_left && c_nan > 0 {
                    (gl_fin + g_nan, hl_fin + h_nan, cl_fin + c_nan)
                } else {
                    (gl_fin, hl_fin, cl_fin)
                };
                let cr = n_tot - cl;
                if cl < min_leaf || cr < min_leaf {
                    continue;
                }
                let hr = h_tot - hl;
                if hl < 1e-6 || hr < 1e-6 {
                    continue;
                }
                let gr = g_tot - gl;
                let gain = 0.5 * ((gl * gl) / (hl + l2) + (gr * gr) / (hr + l2) - parent_score);
                if gain <= 1e-7 || !gain.is_finite() {
                    continue;
                }
                let cand = BestSplit {
                    gain,
                    feature: fi,
                    bin: b as u8,
                    threshold: bf.thresholds[b],
                    default_left: def_left,
                    g_left: gl,
                    h_left: hl,
                    c_left: cl,
                    g_right: gr,
                    h_right: hr,
                    c_right: cr,
                };
                if best.as_ref().map_or(true, |cur| cand.better_than(cur)) {
                    best = Some(cand);
                }
            }
        }
        best
    };

    // Parallelize across features when node has enough samples to amortize Rayon overhead.
    if n_tot >= 2048 {
        (0..features.len())
            .into_par_iter()
            .filter_map(eval_feat)
            .reduce_with(|a, b| if a.better_than(&b) { a } else { b })
    } else {
        let mut best: Option<BestSplit> = None;
        for fi in 0..features.len() {
            if let Some(cand) = eval_feat(fi) {
                if best.as_ref().map_or(true, |cur| cand.better_than(cur)) {
                    best = Some(cand);
                }
            }
        }
        best
    }
}

struct HeapItem {
    node_id: usize,
    split: BestSplit,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.node_id == other.node_id
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        if (self.split.gain - other.split.gain).abs() > 1e-12 {
            self.split.gain.total_cmp(&other.split.gain)
        } else {
            // Reverse node_id so smaller node_id breaks ties deterministically.
            other.node_id.cmp(&self.node_id)
        }
    }
}

fn fit_one_tree(
    features: &[BinnedFeature],
    grad: &[f64],
    hess: &[f64],
    preds: &mut [f64],
    cfg: &GbdtTrainConfig,
) -> GbdtTree {
    let n = grad.len();
    let l2 = cfg.l2_regularization;
    let lr = cfg.learning_rate;
    let max_nodes = 2 * cfg.max_leaf_nodes + 1;

    let mut feat_arr: Vec<i16> = Vec::with_capacity(max_nodes);
    let mut thr_arr: Vec<f64> = Vec::with_capacity(max_nodes);
    let mut left_arr: Vec<u16> = Vec::with_capacity(max_nodes);
    let mut right_arr: Vec<u16> = Vec::with_capacity(max_nodes);
    let mut def_left_arr: Vec<bool> = Vec::with_capacity(max_nodes);
    let mut val_arr: Vec<f64> = Vec::with_capacity(max_nodes);

    // Each active leaf stores its contiguous slice [start..end) inside `order`.
    let mut order: Vec<usize> = (0..n).collect();
    let mut node_range: Vec<(usize, usize)> = Vec::with_capacity(max_nodes);
    let mut node_depth: Vec<usize> = Vec::with_capacity(max_nodes);

    let g0: f64 = grad.iter().sum();
    let h0: f64 = hess.iter().sum();
    let v0 = (-g0 / (h0 + l2)) * lr;

    feat_arr.push(-1);
    thr_arr.push(0.0);
    left_arr.push(0);
    right_arr.push(0);
    def_left_arr.push(true);
    val_arr.push(v0);
    node_range.push((0, n));
    node_depth.push(0);

    let mut heap = BinaryHeap::new();
    if cfg.max_depth > 0 && cfg.max_leaf_nodes > 1 {
        if let Some(sp) = find_best_split_for_node(features, &order[0..n], grad, hess, g0, h0, cfg) {
            heap.push(HeapItem { node_id: 0, split: sp });
        }
    }

    let mut n_leaves = 1usize;
    let mut scratch: Vec<usize> = Vec::new();
    while n_leaves < cfg.max_leaf_nodes {
        let Some(item) = heap.pop() else { break };
        let nid = item.node_id;
        let sp = item.split;
        let (lo, hi) = node_range[nid];
        let depth = node_depth[nid];

        // Stable in-order partition of `order[lo..hi]` into left and right children.
        let bf = &features[sp.feature];
        scratch.clear();
        let mut write_left = lo;
        for pos in lo..hi {
            let idx = order[pos];
            let b = bf.bins[idx];
            let go_left = if b == NAN_BIN { sp.default_left } else { b <= sp.bin };
            if go_left {
                order[write_left] = idx;
                write_left += 1;
            } else {
                scratch.push(idx);
            }
        }
        let mid = write_left;
        order[mid..hi].copy_from_slice(&scratch);
        debug_assert_eq!(mid - lo, sp.c_left);
        debug_assert_eq!(hi - mid, sp.c_right);

        let left_id = feat_arr.len();
        let right_id = left_id + 1;
        feat_arr[nid] = sp.feature as i16;
        thr_arr[nid] = sp.threshold;
        left_arr[nid] = left_id as u16;
        right_arr[nid] = right_id as u16;
        def_left_arr[nid] = sp.default_left;
        val_arr[nid] = 0.0;

        let vl = (-sp.g_left / (sp.h_left + l2)) * lr;
        let vr = (-sp.g_right / (sp.h_right + l2)) * lr;

        for (v, range) in [(vl, (lo, mid)), (vr, (mid, hi))] {
            feat_arr.push(-1);
            thr_arr.push(0.0);
            left_arr.push(0);
            right_arr.push(0);
            def_left_arr.push(true);
            val_arr.push(v);
            node_range.push(range);
            node_depth.push(depth + 1);
        }
        n_leaves += 1;

        if depth + 1 < cfg.max_depth && n_leaves < cfg.max_leaf_nodes {
            if let Some(lsp) = find_best_split_for_node(
                features, &order[lo..mid], grad, hess, sp.g_left, sp.h_left, cfg,
            ) {
                heap.push(HeapItem { node_id: left_id, split: lsp });
            }
            if let Some(rsp) = find_best_split_for_node(
                features, &order[mid..hi], grad, hess, sp.g_right, sp.h_right, cfg,
            ) {
                heap.push(HeapItem { node_id: right_id, split: rsp });
            }
        }
    }

    // Update predictions for every leaf node directly from its partitioned index slice.
    for nid in 0..feat_arr.len() {
        if feat_arr[nid] < 0 {
            let v = val_arr[nid];
            let (lo, hi) = node_range[nid];
            for &idx in &order[lo..hi] {
                preds[idx] += v;
            }
        }
    }

    GbdtTree {
        feature: feat_arr,
        threshold: thr_arr,
        left: left_arr,
        right: right_arr,
        default_left: def_left_arr,
        value: val_arr,
    }
}

/// Train a binary log-loss histogram GBDT on column-major features `x_cols[feature][sample]`.
pub fn train_gbdt_binary(
    x_cols: &[Vec<f64>],
    y: &[u8],
    weights: &[f64],
    cfg: &GbdtTrainConfig,
) -> anyhow::Result<GbdtModel> {
    let n = y.len();
    anyhow::ensure!(n > 0, "cannot train GBDT on 0 samples");
    anyhow::ensure!(!x_cols.is_empty(), "cannot train GBDT with 0 features");
    anyhow::ensure!(weights.len() == n, "weights length mismatch");
    for (fi, col) in x_cols.iter().enumerate() {
        anyhow::ensure!(col.len() == n, "feature column {fi} length mismatch");
    }

    let mut w_pos = 0.0f64;
    let mut w_neg = 0.0f64;
    for i in 0..n {
        if y[i] != 0 { w_pos += weights[i]; } else { w_neg += weights[i]; }
    }
    anyhow::ensure!(w_pos > 0.0 && w_neg > 0.0, "training data must contain both positive and negative examples");

    let base_score = (w_pos / w_neg).ln();
    let features: Vec<BinnedFeature> = x_cols
        .par_iter()
        .map(|col| bin_feature(col, cfg.max_bins))
        .collect();

    let mut preds = vec![base_score; n];
    let mut grad = vec![0.0f64; n];
    let mut hess = vec![0.0f64; n];
    let mut trees = Vec::with_capacity(cfg.max_iter);

    for _ in 0..cfg.max_iter {
        for i in 0..n {
            let p = 1.0 / (1.0 + (-preds[i]).exp());
            let yi = if y[i] != 0 { 1.0 } else { 0.0 };
            let wi = weights[i];
            grad[i] = wi * (p - yi);
            hess[i] = (wi * p * (1.0 - p)).max(1e-12);
        }
        let tree = fit_one_tree(&features, &grad, &hess, &mut preds, cfg);
        let is_trivial = tree.feature.len() == 1 && tree.value[0].abs() < 1e-12;
        trees.push(tree);
        if is_trivial {
            break;
        }
    }

    Ok(GbdtModel {
        base_score,
        scale: cfg.scale,
        min_prob: cfg.min_prob,
        trees,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gbdt_learns_nonlinear_separable_problem_and_nan_routing() {
        // 400 samples, 3 features:
        //   f0 > 0.5 & f1 < 0.5 -> positive; f2 = NaN strongly indicates positive when f0 is ambiguous.
        let n = 400usize;
        let mut f0 = vec![0.0; n];
        let mut f1 = vec![0.0; n];
        let mut f2 = vec![0.0; n];
        let mut y = vec![0u8; n];
        for i in 0..n {
            let u = (i as f64) / (n as f64);
            let v = ((i * 73) % n) as f64 / (n as f64);
            f0[i] = u;
            f1[i] = v;
            let pos = (u > 0.5 && v < 0.6) || (u <= 0.5 && i % 5 == 0);
            y[i] = u8::from(pos);
            f2[i] = if pos && u <= 0.5 { f64::NAN } else { (i % 11) as f64 * 0.1 };
        }
        let w = vec![1.0; n];
        let cfg = GbdtTrainConfig {
            max_iter: 40,
            max_depth: 4,
            max_leaf_nodes: 12,
            min_samples_leaf: 10,
            learning_rate: 0.1,
            l2_regularization: 1.0,
            scale: 1.0,
            min_prob: 0.0,
            ..GbdtTrainConfig::default()
        };
        let model = train_gbdt_binary(&[f0.clone(), f1.clone(), f2.clone()], &y, &w, &cfg).unwrap();
        assert!(!model.trees.is_empty());

        let mut correct = 0usize;
        for i in 0..n {
            let x = [f0[i], f1[i], f2[i]];
            let lo: f64 = model.base_score + model.trees.iter().map(|t| t.eval(&x)).sum::<f64>();
            let pred = u8::from(lo > 0.0);
            if pred == y[i] { correct += 1; }
        }
        let acc = correct as f64 / n as f64;
        assert!(acc >= 0.96, "expected >=96% accuracy, got {acc:.4}");
    }

    #[test]
    fn gbdt_respects_sample_weights_for_class_prior() {
        // Pure-noise features: predicted probability must match weighted class prior.
        let n = 200usize;
        let f0 = vec![1.0; n]; // constant -> no splits possible
        let mut y = vec![0u8; n];
        let mut w = vec![1.0; n];
        for i in 0..20 { y[i] = 1; } // 20 pos (w=1), 180 neg (w=5 -> effective neg=900)
        for i in 20..n { w[i] = 5.0; }
        let cfg = GbdtTrainConfig { max_iter: 10, ..GbdtTrainConfig::default() };
        let m = train_gbdt_binary(&[f0], &y, &w, &cfg).unwrap();
        let expected_lo = (20.0f64 / 900.0f64).ln();
        let lo = m.base_score + m.trees.iter().map(|t| t.eval(&[1.0])).sum::<f64>();
        assert!((lo - expected_lo).abs() < 1e-4, "lo={lo} vs expected={expected_lo}");
    }
}
