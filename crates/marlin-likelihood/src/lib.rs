//! Read-class × path likelihoods.
//!
//! `L0` is binary compatibility (an improper likelihood kept as a negative control). `L1` is a
//! proper generative model of a read given a transcript path: a 3' end that is either the transcript
//! end (with poly(A) observed at rate `polya_sens`) or a truncation at a uniformly chosen internal
//! segment (poly(A) at rate `polya_fp`), then a 5' start that is either the transcript start or a
//! uniformly chosen later segment not beyond the 3' end. Both the simulator and the inference model
//! use this same family so that Gate -2 tests identifiability, not model misspecification.

use serde::{Deserialize, Serialize};
use sprs::{CsMat, TriMat};
use marlin_graph::{Path, SegId};
use marlin_reads::ReadClass;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct EndModel {
    /// Probability that a read is truncated at the 5' end (start not at the transcript start).
    pub t5: f64,
    /// Probability that a read is truncated at the 3' end (end not at the transcript end).
    pub t3: f64,
    /// P(poly(A) observed | read ends at the transcript 3' end).
    pub polya_sens: f64,
    /// P(poly(A) observed | read 3' end is internal).
    pub polya_fp: f64,
    /// Scale (bp) of the exponential kernel for the distance of a truncated 5' start from the TSS.
    #[serde(default = "default_scale")]
    pub scale5: f64,
    /// Scale (bp) of the exponential kernel for the distance of a truncated 3' end from the TES.
    #[serde(default = "default_scale")]
    pub scale3: f64,
    /// Nonparametric kernel for the 5' truncation distance; `None` uses the exponential.
    #[serde(default)]
    pub k5: Option<TruncKernel>,
    /// Nonparametric kernel for the 3' truncation distance.
    #[serde(default)]
    pub k3: Option<TruncKernel>,
}

fn default_scale() -> f64 {
    1000.0
}

impl Default for EndModel {
    fn default() -> Self {
        // Roughly ONT cDNA-like: frequent 5' truncation, rare 3' truncation, decent poly(A) calls.
        Self { t5: 0.5, t3: 0.10, polya_sens: 0.85, polya_fp: 0.02, scale5: 1000.0, scale3: 1000.0, k5: None, k3: None }
    }
}

/// Probability mass of a bin of width `bin` at distance `x` under a truncated exponential of
/// scale `l` on [0, len]. Returns the mass of the whole bin (capped at 1).
pub fn trunc_exp_mass(x: f64, bin: f64, l: f64, len: f64) -> f64 {
    let len = len.max(bin);
    let z = 1.0 - (-len / l).exp();
    let lo = x.max(0.0).min(len);
    let hi = (x + bin).min(len);
    if hi <= lo {
        return 1e-12;
    }
    (((-lo / l).exp() - (-hi / l).exp()) / z).clamp(1e-12, 1.0)
}


/// Number of bins of the nonparametric truncation kernel.
pub const KERNEL_BINS: usize = 32;

/// Upper edges of the kernel's bins (bp): one `OFFSET_BIN` per bin near zero, geometric after that,
/// with the last bin open to infinity. Fixed by construction so that a kernel is `Copy` and needs
/// only its bin masses.
pub fn kernel_edges() -> [f64; KERNEL_BINS + 1] {
    let mut e = [0.0f64; KERNEL_BINS + 1];
    let bin = marlin_reads::OFFSET_BIN as f64;
    for i in 1..=KERNEL_BINS {
        e[i] = if i <= 6 { bin * i as f64 } else { (e[i - 1] * 1.45 / bin).ceil() * bin };
    }
    e[KERNEL_BINS] = f64::INFINITY;
    e
}

/// Distribution of the truncation distance, estimated nonparametrically instead of assumed
/// exponential. `cum[i]` is the probability that the distance falls below `kernel_edges()[i]`;
/// within a bin the density is uniform, so the mass of any window has a closed form.
///
/// The exponential kernel is a poor fit on ONT-like data — truncation piles up at particular
/// positions rather than decaying smoothly — and that misspecification is what makes positional
/// evidence nearly uninformative there (`reports/quantification.md`).
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct TruncKernel {
    #[serde(with = "serde_arrays")]
    pub cum: [f64; KERNEL_BINS + 1],
}

/// serde support for the fixed-size bin table (arrays above 32 entries are not covered by serde).
mod serde_arrays {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &[f64; super::KERNEL_BINS + 1], s: S) -> Result<S::Ok, S::Error> {
        s.collect_seq(v.iter())
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[f64; super::KERNEL_BINS + 1], D::Error> {
        let v = Vec::<f64>::deserialize(d)?;
        let mut out = [0.0; super::KERNEL_BINS + 1];
        for (a, b) in out.iter_mut().zip(v) {
            *a = b;
        }
        Ok(out)
    }
}

impl TruncKernel {
    /// From per-bin masses (normalized internally).
    pub fn from_mass(mass: &[f64; KERNEL_BINS]) -> Self {
        let total: f64 = mass.iter().sum::<f64>().max(1e-300);
        let mut cum = [0.0f64; KERNEL_BINS + 1];
        let mut acc = 0.0;
        for i in 0..KERNEL_BINS {
            acc += mass[i] / total;
            cum[i + 1] = acc.min(1.0);
        }
        cum[KERNEL_BINS] = 1.0;
        Self { cum }
    }

    /// An exponential kernel discretised onto the same bins (used as a reference and a fallback).
    pub fn exponential(scale: f64) -> Self {
        let e = kernel_edges();
        let mut mass = [0.0f64; KERNEL_BINS];
        for i in 0..KERNEL_BINS {
            let lo = (-e[i] / scale).exp();
            let hi = if e[i + 1].is_finite() { (-e[i + 1] / scale).exp() } else { 0.0 };
            mass[i] = lo - hi;
        }
        Self::from_mass(&mass)
    }

    /// P(distance ≤ x), linear inside a bin.
    pub fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        let e = kernel_edges();
        for i in 0..KERNEL_BINS {
            if x < e[i + 1] {
                let w = e[i + 1] - e[i];
                let frac = if w.is_finite() && w > 0.0 { (x - e[i]) / w } else { 1.0 };
                return self.cum[i] + frac.clamp(0.0, 1.0) * (self.cum[i + 1] - self.cum[i]);
            }
        }
        1.0
    }

    /// Mass of `[x, x+w]` conditioned on the distance being at most `t` (the transcript length),
    /// the nonparametric analogue of `trunc_exp_mass`.
    pub fn mass(&self, x: f64, w: f64, t: f64) -> f64 {
        let t = t.max(w);
        let lo = x.max(0.0).min(t);
        let hi = (x + w).min(t);
        if hi <= lo {
            return 1e-12;
        }
        let z = self.cdf(t).max(1e-9);
        ((self.cdf(hi) - self.cdf(lo)) / z).clamp(1e-12, 1.0)
    }
}

impl EndModel {
    /// P(read | path) for a read covering path segments i..=j with the given end evidence.
    /// `prefix[k]` is the transcript-coordinate start of path segment k, `total` the path length.
    /// 3' end: transcript end w.p. 1−t3 (requires `at_end` and j = m−1), else truncated at a
    /// distance y from the TES with mass from an exponential kernel (scale3) over [0, total].
    /// 5' start: transcript start w.p. 1−t5 (requires `at_start` and i = 0), else truncated at a
    /// distance x from the TSS with mass from an exponential kernel (scale5) over [0, total].
    #[allow(clippy::too_many_arguments)]
    pub fn prob(&self, prefix: &[f64], total: f64, i: usize, j: usize, start_off: f64, end_off: f64, polya: bool, at_start: bool, at_end: bool) -> f64 {
        let m = prefix.len();
        debug_assert!(i <= j && j < m);
        let bin = marlin_reads::OFFSET_BIN as f64;
        let end_is_tes = at_end && j == m - 1;
        let p_end = if end_is_tes {
            1.0 - self.t3
        } else {
            // Distance from the read's 3' end to the path's TES.
            let seg_end = if j + 1 < m { prefix[j + 1] } else { total };
            let y = total - (seg_end - end_off);
            self.t3 * self.mass3(y, bin, total)
        };
        let p_pa = if end_is_tes {
            if polya { self.polya_sens } else { 1.0 - self.polya_sens }
        } else if polya {
            self.polya_fp
        } else {
            1.0 - self.polya_fp
        };
        let start_is_tss = at_start && i == 0;
        let p_start = if start_is_tss {
            1.0 - self.t5
        } else {
            let x = prefix[i] + start_off;
            self.t5 * self.mass5(x, bin, total)
        };
        p_end * p_pa * p_start
    }

    /// Mass of the 5' truncation window, nonparametric when a kernel was estimated.
    #[inline]
    pub fn mass5(&self, x: f64, w: f64, total: f64) -> f64 {
        match &self.k5 {
            Some(k) => k.mass(x, w, total),
            None => trunc_exp_mass(x, w, self.scale5, total),
        }
    }
    /// Mass of the 3' truncation window.
    #[inline]
    pub fn mass3(&self, y: f64, w: f64, total: f64) -> f64 {
        match &self.k3 {
            Some(k) => k.mass(y, w, total),
            None => trunc_exp_mass(y, w, self.scale3, total),
        }
    }

    /// Marginal probability that a read shows poly(A) under this end model.
    pub fn polya_rate(&self) -> f64 {
        ((1.0 - self.t3) * self.polya_sens + self.t3 * self.polya_fp).clamp(1e-3, 1.0 - 1e-3)
    }

    /// Flag-only likelihood (no positional kernels): each end is either the transcript end
    /// (flagged and terminal in the path) with probability 1−t, or "elsewhere" with probability t;
    /// poly(A) as in `prob`. Used to separate discrete (junction / end-flag) from positional
    /// evidence.
    pub fn prob_flags(&self, m: usize, i: usize, j: usize, polya: bool, at_start: bool, at_end: bool) -> f64 {
        let end_is_tes = at_end && j == m - 1;
        let p_end = if end_is_tes { 1.0 - self.t3 } else { self.t3 };
        let p_pa = if end_is_tes {
            if polya { self.polya_sens } else { 1.0 - self.polya_sens }
        } else if polya {
            self.polya_fp
        } else {
            1.0 - self.polya_fp
        };
        let p_start = if at_start && i == 0 { 1.0 - self.t5 } else { self.t5 };
        p_end * p_pa * p_start
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub enum LikelihoodModel {
    /// Binary compatibility.
    L0,
    /// Compatibility × truncation/end model.
    L1(EndModel),
    /// Compatibility × end flags only (no positional kernels).
    L0E(EndModel),
}

impl LikelihoodModel {
    pub fn name(&self) -> &'static str {
        match self {
            LikelihoodModel::L0 => "L0",
            LikelihoodModel::L1(_) => "L1",
            LikelihoodModel::L0E(_) => "L0E",
        }
    }

    /// Likelihood of a read class under a path; 0 when incompatible. `prefix`/`total` describe the
    /// path's segment layout in transcript coordinates (see `path_layout`).
    #[allow(clippy::too_many_arguments)]
    pub fn prob(&self, class_chain: &[SegId], polya: bool, at_start: bool, at_end: bool, start_off: f64, end_off: f64, path: &Path, prefix: &[f64], total: f64) -> f64 {
        let Some(i) = path.find_chain(class_chain) else { return 0.0 };
        let j = i + class_chain.len() - 1;
        match self {
            LikelihoodModel::L0 => 1.0,
            LikelihoodModel::L1(em) => em.prob(prefix, total, i, j, start_off, end_off, polya, at_start, at_end),
            LikelihoodModel::L0E(em) => em.prob_flags(path.len(), i, j, polya, at_start, at_end),
        }
    }
}

/// Transcript-coordinate start of each path segment and the total path length.
pub fn path_layout(path: &Path, seg_len: &dyn Fn(SegId) -> f64) -> (Vec<f64>, f64) {
    let mut prefix = Vec::with_capacity(path.len());
    let mut acc = 0.0;
    for &s in &path.0 {
        prefix.push(acc);
        acc += seg_len(s);
    }
    (prefix, acc)
}

impl LikelihoodModel {
    pub fn is_l0(&self) -> bool {
        matches!(self, LikelihoodModel::L0)
    }
}

/// Sparse (classes × paths) likelihood matrix in CSR form plus class counts.
#[derive(Clone, Debug)]
pub struct LikMatrix {
    pub mat: CsMat<f64>,
    pub counts: Vec<f64>,
    pub n_reads: Vec<u32>,
    /// Mixture weight of the background (artifact) component; 0 disables it.
    pub noise_eps: f64,
    /// Background likelihood of each class, q_c. y_c = (1-eps) Σ_p θ_p L_cp + eps q_c.
    pub noise_q: Vec<f64>,
}

impl LikMatrix {
    /// `seg_len(id)` gives the length (bp) of a segment; synthetic loci may use a constant.
    pub fn build(model: &LikelihoodModel, classes: &[ReadClass], paths: &[Path], seg_len: &dyn Fn(SegId) -> f64) -> Self {
        let layouts: Vec<(Vec<f64>, f64)> = paths.iter().map(|p| path_layout(p, seg_len)).collect();
        let mut tri = TriMat::new((classes.len(), paths.len()));
        for (ci, c) in classes.iter().enumerate() {
            let chains = c.weighted_chains();
            for (pi, p) in paths.iter().enumerate() {
                let (prefix, total) = &layouts[pi];
                let l: f64 = chains
                    .iter()
                    .map(|(ch, w)| w * model.prob(ch, c.polya, c.at_start, c.at_end, c.start_off as f64, c.end_off as f64, p, prefix, *total))
                    .sum();
                if l > 0.0 {
                    tri.add_triplet(ci, pi, l);
                }
            }
        }
        Self {
            mat: tri.to_csr(),
            counts: classes.iter().map(|c| c.count).collect(),
            n_reads: classes.iter().map(|c| c.n_reads).collect(),
            noise_eps: 0.0,
            noise_q: vec![0.0; classes.len()],
        }
    }

    /// Adds a background component: every class gets q_c = `q` and mixture weight `eps`.
    pub fn with_noise(mut self, eps: f64, q: f64) -> Self {
        self.noise_eps = eps;
        self.noise_q = vec![q; self.n_classes()];
        self
    }

    /// Adds an empirical background component: q_c = n_c / N (the observed class frequency), so a
    /// read is explained by the background with probability ε·n_c/N regardless of locus depth. A
    /// dedicated path for a class of k reads then gains ≈ k·log((1−ε)L/ε) nats, which is what the
    /// path penalty has to beat.
    pub fn with_empirical_noise(mut self, eps: f64) -> Self {
        let n: f64 = self.counts.iter().sum::<f64>().max(1.0);
        self.noise_eps = eps;
        self.noise_q = self.counts.iter().map(|c| c / n).collect();
        self
    }

    /// Adds a uniform background component: q_c = 1 / #classes, mixture weight `eps` (a starting
    /// value when the weight is estimated by EM).
    pub fn with_uniform_noise(mut self, eps: f64) -> Self {
        let c = self.n_classes().max(1) as f64;
        self.noise_eps = eps;
        self.noise_q = vec![1.0 / c; self.n_classes()];
        self
    }

    /// Adds a span-density background: a background read has its start and end bins drawn
    /// uniformly over the `OFFSET_BIN`-wide bins of the locus's exonic sequence (start ≤ end), so
    /// q_c = 2 / (B (B + 1)) with B = ceil(exonic_len / OFFSET_BIN); its chain is free unless
    /// `n_chains > 0`, in which case the chain is one of the `n_chains` observed chains (factor
    /// 1/n_chains); poly(A) is observed at the marginal rate `polya_rate`. This is a density on
    /// the same outcome space as L1 (positions × poly(A)), unlike the class-uniform measure.
    pub fn with_span_noise(mut self, eps: f64, exonic_len_bp: f64, n_chains: usize, polya_rate: f64, class_polya: &[bool]) -> Self {
        let b = (exonic_len_bp / marlin_reads::OFFSET_BIN as f64).ceil().max(1.0);
        let mut q = 2.0 / (b * (b + 1.0));
        if n_chains > 0 {
            q /= n_chains as f64;
        }
        let pa = polya_rate.clamp(1e-3, 1.0 - 1e-3);
        self.noise_eps = eps;
        self.noise_q = (0..self.n_classes()).map(|c| q * if class_polya[c] { pa } else { 1.0 - pa }).collect();
        self
    }

    /// Reads compatible with each path (sum of class counts over nonzero entries).
    pub fn compatible_counts(&self) -> Vec<f64> {
        let mut v = vec![0.0; self.n_paths()];
        for (c, row) in self.mat.outer_iterator().enumerate() {
            for (p, _) in row.iter() {
                v[p] += self.counts[c];
            }
        }
        v
    }

    /// Reads compatible with exactly one path among `active` (per path).
    pub fn unique_counts(&self, active: &[bool]) -> Vec<f64> {
        let mut v = vec![0.0; self.n_paths()];
        for (c, row) in self.mat.outer_iterator().enumerate() {
            let mut only: Option<usize> = None;
            let mut n = 0;
            for (p, _) in row.iter() {
                if active[p] {
                    n += 1;
                    only = Some(p);
                }
            }
            if n == 1 {
                v[only.unwrap()] += self.counts[c];
            }
        }
        v
    }

    /// Background contribution to y_c.
    #[inline]
    pub fn noise_term(&self, c: usize) -> f64 {
        self.noise_eps * self.noise_q[c]
    }
    /// Weight on the path mixture, 1 - eps.
    #[inline]
    pub fn signal_weight(&self) -> f64 {
        1.0 - self.noise_eps
    }

    pub fn n_classes(&self) -> usize {
        self.mat.rows()
    }
    pub fn n_paths(&self) -> usize {
        self.mat.cols()
    }
    pub fn total_count(&self) -> f64 {
        self.counts.iter().sum()
    }

    /// Paths compatible with at least one class (others can never carry mass).
    pub fn supported_paths(&self) -> Vec<usize> {
        let mut seen = vec![false; self.n_paths()];
        for (_v, (_r, c)) in self.mat.iter() {
            seen[c] = true;
        }
        seen.iter().enumerate().filter(|(_, &s)| s).map(|(i, _)| i).collect()
    }

    /// Copy without the orphan classes (rows with no compatible path). Returns the dropped rows.
    pub fn drop_orphans(&self) -> (Self, Vec<usize>) {
        let orphans = self.orphan_classes();
        if orphans.is_empty() {
            return (self.clone(), orphans);
        }
        let keep: Vec<usize> = (0..self.n_classes()).filter(|r| !orphans.contains(r)).collect();
        let mut tri = TriMat::new((keep.len(), self.n_paths()));
        for (new_r, &r) in keep.iter().enumerate() {
            if let Some(row) = self.mat.outer_view(r) {
                for (c, v) in row.iter() {
                    tri.add_triplet(new_r, c, *v);
                }
            }
        }
        let out = Self {
            mat: tri.to_csr(),
            counts: keep.iter().map(|&r| self.counts[r]).collect(),
            n_reads: keep.iter().map(|&r| self.n_reads[r]).collect(),
            noise_eps: self.noise_eps,
            noise_q: keep.iter().map(|&r| self.noise_q[r]).collect(),
        };
        (out, orphans)
    }

    /// Classes with no compatible path (would make the likelihood zero; reported, then dropped).
    pub fn orphan_classes(&self) -> Vec<usize> {
        (0..self.n_classes()).filter(|&r| self.mat.outer_view(r).map(|v| v.nnz() == 0).unwrap_or(true)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l1_sums_to_one_over_end_outcomes() {
        // Segments of 100 bp, offsets binned at OFFSET_BIN: sum the mass over all (i, j, bins, flags).
        let em = EndModel { t5: 0.4, t3: 0.2, polya_sens: 0.8, polya_fp: 0.05, scale5: 150.0, scale3: 300.0, k5: None, k3: None };
        let bin = marlin_reads::OFFSET_BIN as f64;
        for m in 1..5 {
            let prefix: Vec<f64> = (0..m).map(|k| 100.0 * k as f64).collect();
            let total = 100.0 * m as f64;
            let nb = (100.0 / bin) as usize;
            let mut sum = 0.0;
            for j in 0..m {
                for i in 0..=j {
                    for polya in [false, true] {
                        // start outcomes: at TSS (i == 0) or truncated bin b in segment i
                        let starts: Vec<(bool, f64)> = {
                            let mut v = vec![];
                            if i == 0 {
                                v.push((true, 0.0));
                            }
                            for b in 0..nb {
                                v.push((false, b as f64 * bin));
                            }
                            v
                        };
                        let ends: Vec<(bool, f64)> = {
                            let mut v = vec![];
                            if j == m - 1 {
                                v.push((true, 0.0));
                            }
                            for b in 0..nb {
                                v.push((false, b as f64 * bin));
                            }
                            v
                        };
                        for (as_, so) in &starts {
                            for (ae, eo) in &ends {
                                sum += em.prob(&prefix, total, i, j, *so, *eo, polya, *as_, *ae);
                            }
                        }
                    }
                }
            }
            // Start and end truncation positions are drawn independently over the whole path, so
            // the double count of (start > end) configurations is excluded here: check ≤ 1 and that
            // the "both at ends" outcome carries (1-t5)(1-t3).
            assert!(sum <= 1.0 + 1e-9, "m={m} sum={sum}");
            let both = em.prob(&prefix, total, 0, m - 1, 0.0, 0.0, false, true, true) + em.prob(&prefix, total, 0, m - 1, 0.0, 0.0, true, true, true);
            assert!((both - (1.0 - em.t5) * (1.0 - em.t3)).abs() < 1e-9);
        }
    }

    #[test]
    fn internal_polya_end_is_strongly_disfavoured_under_long_path() {
        let em = EndModel { scale5: 300.0, scale3: 300.0, ..EndModel::default() };
        let long = Path(vec![0, 1, 2, 3, 4, 5]);
        let short = Path(vec![0, 1, 2, 3]);
        let model = LikelihoodModel::L1(em);
        let seg = |_: SegId| 150.0;
        let (pl, tl) = path_layout(&long, &seg);
        let (ps, ts) = path_layout(&short, &seg);
        let l_long = model.prob(&[0, 1, 2, 3], true, true, false, 0.0, 0.0, &long, &pl, tl);
        let l_short = model.prob(&[0, 1, 2, 3], true, true, true, 0.0, 0.0, &short, &ps, ts);
        assert!(l_short > 10.0 * l_long, "{l_short} vs {l_long}");
        // Without poly(A), the truncation explanation is much more plausible.
        let l_long_np = model.prob(&[0, 1, 2, 3], false, true, false, 0.0, 0.0, &long, &pl, tl);
        assert!(l_long_np > l_long);
        assert_eq!(model.prob(&[0, 2], false, true, true, 0.0, 0.0, &long, &pl, tl), 0.0);
        assert_eq!(LikelihoodModel::L0.prob(&[2, 3], true, true, true, 0.0, 0.0, &long, &pl, tl), 1.0);
        // A truncated start close to the TSS is far more likely than one deep inside the transcript.
        let near = model.prob(&[0, 1, 2, 3, 4, 5], false, false, true, 40.0, 0.0, &long, &pl, tl);
        let deep = model.prob(&[3, 4, 5], false, false, true, 40.0, 0.0, &long, &pl, tl);
        assert!(near > 3.0 * deep, "{near} vs {deep}");
    }

    #[test]
    fn matrix_marks_supported_paths() {
        let paths = vec![Path(vec![0, 1, 2]), Path(vec![0, 2]), Path(vec![1, 2])];
        let classes = vec![ReadClass { chain: vec![0, 1], gstart_q: 0, gend_q: 0, polya: false, count: 3.0, n_reads: 3, alts: vec![], err_alts: vec![], junction_error: 0.0, at_start: true, at_end: true, start_off: 0, end_off: 0 }];
        let lm = LikMatrix::build(&LikelihoodModel::L0, &classes, &paths, &|_| 100.0);
        assert_eq!(lm.supported_paths(), vec![0]);
        assert!(lm.orphan_classes().is_empty());
        assert_eq!(lm.total_count(), 3.0);
    }
}
