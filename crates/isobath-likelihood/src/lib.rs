//! Read-class × path likelihoods.
//!
//! `L1` draws global endpoint losses (atoms at zero plus exponential tails), with optional
//! joint atom/tail case weights and independent cases by default,
//! conditions jointly on retaining at least one base, and integrates the resulting distribution
//! over physical endpoint cells. Cells contain both the endpoint atom and the tail when applicable;
//! ancillary snapping flags are not latent endpoint labels. `LegacyL1` preserves the previous score
//! solely for explicit ablations. See `docs/revision_model_design.md` for the observation contract.

use serde::{Deserialize, Serialize};
use sprs::{CsMat, TriMat};
use isobath_graph::{GraphExport, Path, SegId};
use isobath_reads::ReadClass;

mod cell_jitter;
pub use cell_jitter::{CellJitterChannel,LatentCell};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct EndModel {
    /// Marginal 5' tail probability before conditioning on a retained read.
    pub t5: f64,
    /// Marginal 3' tail probability before conditioning on a retained read.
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
    /// Optional second positive exponential component of the 5' tail; explicit ablation only.
    #[serde(default)]
    pub mixture5: Option<ExpMixture5>,
    /// Optional pre-retention joint atom/tail probabilities. None uses independent marginals.
    #[serde(default)]
    pub case_weights: Option<EndCaseWeights>,
    /// Nonparametric kernel for the 5' truncation distance; `None` uses the exponential.
    #[serde(default)]
    pub k5: Option<TruncKernel>,
    /// Nonparametric kernel for the 3' truncation distance.
    #[serde(default)]
    pub k3: Option<TruncKernel>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct ExpMixture5 {
    /// Fraction of the truncated 5' tail in this second component.
    pub weight: f64,
    pub scale: f64,
}

/// Four nonnegative case probabilities before conditioning on a retained read.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct EndCaseWeights {
    pub aa: f64,
    pub a5_t3: f64,
    pub t5_a3: f64,
    pub tt: f64,
}
impl EndCaseWeights {
    pub fn validate(&self) -> Result<(), String> {
        let values = [self.aa, self.a5_t3, self.t5_a3, self.tt];
        if values.iter().any(|v| !v.is_finite() || *v < 0.0)
            || (values.iter().sum::<f64>() - 1.0).abs() > 1e-10 {
            return Err("endpoint case weights must be finite, nonnegative and sum to one".into());
        }
        Ok(())
    }
    pub fn log_odds_ratio(&self) -> Option<f64> {
        if [self.aa,self.a5_t3,self.t5_a3,self.tt].iter().all(|v| *v > 0.0) {
            Some(self.aa.ln() + self.tt.ln() - self.a5_t3.ln() - self.t5_a3.ln())
        } else { None }
    }
}

fn default_scale() -> f64 {
    1000.0
}

/// Minimum retained aligned span in the joint coordinate model.
pub const MIN_READ_SPAN: f64 = 1.0;

/// Nonnegative coefficients shared by explicit likelihood evaluation and implicit pricing.
/// A chain with prefix U and suffix V contributes
/// `tt exp(-U/s5-V/s3) + a5 exp(-V/s3) + a3 exp(-U/s5) + aa`, where atom
/// terms additionally require the chain to reach the corresponding transcript endpoint.
#[derive(Clone, Copy, Debug, Default)]
pub struct JointCoefficients {
    pub tt: f64,
    pub tt_alt: f64,
    pub a5: f64,
    pub a3: f64,
    pub a3_alt: f64,
    pub aa: f64,
}

/// Unconditional exponential mass; unlike the legacy helper, this has no artificial floor.
pub fn exp_window_mass(lo: f64, hi: f64, scale: f64) -> f64 {
    if hi <= lo { 0.0 } else { (-lo / scale).exp() * (-((lo - hi) / scale).exp_m1()) }
}

/// CDF of the sum of two independent exponentials, including equal scales.
pub fn exp_sum_cdf(t: f64, scale5: f64, scale3: f64) -> f64 {
    if t <= 0.0 { return 0.0; }
    let a = (1.0 / scale5).min(1.0 / scale3);
    let b = (1.0 / scale5).max(1.0 / scale3);
    let x = a * t;
    let z = (b - a) * t;
    let phi = if z == 0.0 { 1.0 } else { -(-z).exp_m1() / z };
    (-(-x).exp_m1() - (-x).exp() * x * phi).clamp(0.0, 1.0)
}

fn exp_cross_mass(t: f64, scale5: f64, scale3: f64) -> f64 {
    let (a, b) = (1.0 / scale5, 1.0 / scale3);
    let z = (a - b).abs() * t;
    let phi = if z == 0.0 { 1.0 } else { -(-z).exp_m1() / z };
    a * t * (-a.min(b) * t).exp() * phi
}

/// Integral of two exponential densities over a rectangle intersected with x+y <= limit.
/// Splitting into a full rectangle and a triangular strip avoids cancellation between four CDFs.
pub fn exp_rectangle_mass(lo5: f64, hi5: f64, lo3: f64, hi3: f64, limit: f64, scale5: f64, scale3: f64) -> f64 {
    let stop = hi5.min(limit - lo3);
    if stop <= lo5 || hi3 <= lo3 { return 0.0; }
    let full_stop = stop.min(limit - hi3);
    let mut out = exp_window_mass(lo5, full_stop, scale5) * exp_window_mass(lo3, hi3, scale3);
    let start = lo5.max(full_stop);
    if stop > start {
        let width = stop - start;
        let slack = (limit - start - lo3 - width).max(0.0);
        let strip = exp_sum_cdf(width, scale5, scale3)
            + exp_cross_mass(width, scale5, scale3) * (-(-slack / scale3).exp_m1());
        out += (-start / scale5 - lo3 / scale3).exp() * strip;
    }
    out
}

/// The centre is stored even for a partial terminal cell; its edges are clipped to the segment.
pub fn endpoint_cell(center: f64, segment_len: f64) -> (f64, f64) {
    let bin = isobath_reads::OFFSET_BIN as f64;
    let lo = (center / bin).floor().max(0.0) * bin;
    (lo, (lo + bin).min(segment_len))
}

/// Normalized contamination model on physical endpoint cells, conditional on the fixed graph.
/// A starting base is uniform over exonic bases. After each base the walk stops with probability
/// `1-exp(-1/length_scale)`; outgoing graph edges are uniform, and dead ends force termination.
/// Splitting a segment inserts a deterministic edge and leaves this distribution unchanged.
pub fn graph_walk_noise(graph: &GraphExport, classes: &[ReadClass], length_scale: f64, polya_rate: f64) -> Result<Vec<f64>, String> {
    if !length_scale.is_finite() || length_scale <= 0.0 {
        return Err("background length scale must be finite and positive".into());
    }
    if !polya_rate.is_finite() || !(0.0..=1.0).contains(&polya_rate) {
        return Err("background poly(A) rate must be finite and in [0, 1]".into());
    }
    let bg = GraphWalkBackground::new(graph, length_scale)?;
    classes.iter().map(|c| {
        if !c.alts.is_empty() || !c.err_alts.is_empty() {
            return Err("graph-walk background requires primary-chain observations; alternate-chain weights are not a normalized forward error channel".into());
        }
        let Some(&first) = c.chain.first() else { return Err("empty read chain in graph-walk background".into()); };
        let last = *c.chain.last().unwrap();
        if first as usize >= bg.lengths.len() || last as usize >= bg.lengths.len() {
            return Err("read chain refers to an unknown segment".into());
        }
        let (lo5, hi5) = endpoint_cell(c.start_off as f64, bg.lengths[first as usize] as f64);
        let (lo3, hi3) = endpoint_cell(c.end_off as f64, bg.lengths[last as usize] as f64);
        if hi5 <= lo5 || hi3 <= lo3 { return Err("endpoint cell lies outside its terminal segment".into()); }
        let q = bg.window_prob(&c.chain, lo5 as u64, hi5 as u64, lo3 as u64, hi3 as u64)?;
        Ok(q * if c.polya { polya_rate } else { 1.0 - polya_rate })
    }).collect()
}

struct GraphWalkBackground {
    lengths: Vec<u64>,
    outgoing: Vec<Vec<SegId>>,
    total: f64,
    scale: f64,
}

impl GraphWalkBackground {
    fn new(graph: &GraphExport, scale: f64) -> Result<Self, String> {
        let n = graph.segments.iter().map(|s| s.id as usize + 1).max().unwrap_or(0);
        let mut lengths = vec![0; n];
        for s in &graph.segments {
            if s.end <= s.start || lengths[s.id as usize] != 0 {
                return Err("graph background requires unique, positive-length segments".into());
            }
            lengths[s.id as usize] = (s.end - s.start) as u64;
        }
        if lengths.is_empty() || lengths.contains(&0) {
            return Err("graph background requires contiguous segment IDs and at least one base".into());
        }
        let mut outgoing = vec![Vec::new(); n];
        for &(a, b, _) in &graph.edges {
            if a >= b || b as usize >= n {
                return Err("graph background requires a DAG in increasing segment-ID order".into());
            }
            outgoing[a as usize].push(b);
        }
        for edges in &mut outgoing { edges.sort_unstable(); edges.dedup(); }
        let total = lengths.iter().map(|&n| n as f64).sum();
        Ok(Self { lengths, outgoing, total, scale })
    }

    /// Arbitrary half-open integer endpoint windows; used by the cell wrapper and invariance tests.
    fn window_prob(&self, chain: &[SegId], lo5: u64, hi5: u64, lo3: u64, hi3: u64) -> Result<f64, String> {
        if chain.is_empty() || chain.iter().any(|&s| s as usize >= self.lengths.len()) {
            return Err("invalid chain in graph background".into());
        }
        if lo5 >= hi5 || lo3 >= hi3 || hi5 > self.lengths[chain[0] as usize] || hi3 > self.lengths[*chain.last().unwrap() as usize] {
            return Err("invalid endpoint interval in graph background".into());
        }
        let mut transition = 1.0;
        for edge in chain.windows(2) {
            let next = &self.outgoing[edge[0] as usize];
            if next.binary_search(&edge[1]).is_err() {
                return Err("read chain is not a walk in the fixed graph".into());
            }
            transition /= next.len() as f64;
        }
        let span: u64 = chain.iter().map(|&s| self.lengths[s as usize]).sum();
        let dead_end = self.outgoing[*chain.last().unwrap() as usize].is_empty();
        let mut sum = 0.0;
        for x in lo5..hi5 {
            // y <= span-x-1 ensures at least one traversed base.
            let max_y = (hi3 - 1).min(span - x - 1);
            if max_y < lo3 { continue; }
            let n_y = max_y - lo3 + 1;
            let min_len = span - x - max_y;
            sum += (-((min_len - 1) as f64) / self.scale).exp() * (-(-(n_y as f64) / self.scale).exp_m1());
            if dead_end && lo3 == 0 {
                // Interior stopping already charges (1-r); at the dead end add the residual r.
                sum += (-((span - x) as f64) / self.scale).exp();
            }
        }
        Ok(transition * sum / self.total)
    }
}

impl Default for EndModel {
    fn default() -> Self {
        // Roughly ONT cDNA-like: frequent 5' truncation, rare 3' truncation, decent poly(A) calls.
        Self { t5: 0.5, t3: 0.10, polya_sens: 0.85, polya_fp: 0.02, scale5: 1000.0, scale3: 1000.0, case_weights:None,mixture5: None, k5: None, k3: None }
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
    let bin = isobath_reads::OFFSET_BIN as f64;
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
    pub fn joint_cases(&self) -> EndCaseWeights {
        self.case_weights.unwrap_or(EndCaseWeights {
            aa:(1.0-self.t5)*(1.0-self.t3), a5_t3:(1.0-self.t5)*self.t3,
            t5_a3:self.t5*(1.0-self.t3), tt:self.t5*self.t3,
        })
    }

    /// Set joint case weights and keep the public marginal truncation summaries consistent.
    pub fn with_case_weights(mut self, cases: EndCaseWeights) -> Result<Self,String> {
        cases.validate()?;
        self.t5=cases.t5_a3+cases.tt;
        self.t3=cases.a5_t3+cases.tt;
        self.case_weights=Some(cases);
        Ok(self)
    }

    /// Validate the supported joint model before fitting or constructing a pricing oracle.
    pub fn validate_joint(&self) -> Result<(), String> {
        if self.k5.is_some() || self.k3.is_some() {
            return Err("joint endpoint likelihood requires exponential kernels; histogram kernels are supported only by explicit LegacyL1 ablations".into());
        }
        for (name, p) in [("t5", self.t5), ("t3", self.t3), ("polya_sens", self.polya_sens), ("polya_fp", self.polya_fp)] {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(format!("{name} must be finite and in [0, 1]"));
            }
        }
        for (name, scale) in [("scale5", self.scale5), ("scale3", self.scale3)] {
            if !scale.is_finite() || scale <= 0.0 {
                return Err(format!("{name} must be finite and positive"));
            }
        }
        if let Some(m) = self.mixture5 {
            if !m.weight.is_finite() || !(0.0..=1.0).contains(&m.weight) || !m.scale.is_finite() || m.scale <= 0.0 {
                return Err("5' mixture requires a finite weight in [0,1] and a finite positive scale".into());
            }
        }
        if let Some(w) = self.case_weights {
            w.validate()?;
            if (self.t5-w.t5_a3-w.tt).abs()>1e-10 || (self.t3-w.a5_t3-w.tt).abs()>1e-10 {
                return Err("t5/t3 must equal the optional joint case-weight marginals".into());
            }
        }
        Ok(())
    }

    pub fn tail5_components(&self) -> [(f64, f64); 2] {
        match self.mixture5 {
            Some(m) => [(1.0 - m.weight, self.scale5), (m.weight, m.scale)],
            None => [(1.0, self.scale5), (0.0, self.scale5)],
        }
    }

    /// P(X5+X3 <= T-1) under global atom-plus-exponential endpoint losses.
    /// This is nondecreasing in T, which is required by the pricing dominance proof.
    pub fn joint_normalizer(&self, total: f64) -> f64 {
        if total < MIN_READ_SPAN { return 0.0; }
        let t = total - MIN_READ_SPAN;
        let cases = self.joint_cases();
        let mut z = cases.aa + cases.a5_t3 * exp_window_mass(0.0, t, self.scale3);
        for (weight, scale) in self.tail5_components() {
            if weight == 0.0 { continue; }
            z += weight * cases.t5_a3 * exp_window_mass(0.0, t, scale);
            z += weight * cases.tt * exp_sum_cdf(t, scale, self.scale3);
        }
        z
    }

    /// Integrate a physical endpoint-cell observation once; U/V dependence is factored out.
    /// Snap flags are ancillary metadata and must never select an atom instead of a tail.
    pub fn joint_coefficients(&self, first_len: f64, last_len: f64, span: f64, center5: f64, center3: f64, polya: bool) -> JointCoefficients {
        let (lo5, hi5) = endpoint_cell(center5, first_len);
        let (lo3, hi3) = endpoint_cell(center3, last_len);
        if hi5 <= lo5 || hi3 <= lo3 || span < MIN_READ_SPAN {
            return JointCoefficients::default();
        }
        let limit = span - MIN_READ_SPAN;
        let pa_end = if polya { self.polya_sens } else { 1.0 - self.polya_sens };
        let pa_trunc = if polya { self.polya_fp } else { 1.0 - self.polya_fp };
        let cases = self.joint_cases();
        let terms = self.tail5_components().map(|(weight, scale)| {
            if weight == 0.0 { return (0.0, 0.0); }
            (weight * cases.tt * pa_trunc * exp_rectangle_mass(lo5, hi5, lo3, hi3, limit, scale, self.scale3),
             if lo3 == 0.0 { weight * cases.t5_a3 * pa_end * exp_window_mass(lo5, hi5.min(limit), scale) } else { 0.0 })
        });
        JointCoefficients {
            tt: terms[0].0,
            tt_alt: terms[1].0,
            a5: if lo5 == 0.0 { cases.a5_t3 * pa_trunc * exp_window_mass(lo3, hi3.min(limit), self.scale3) } else { 0.0 },
            a3: terms[0].1,
            a3_alt: terms[1].1,
            aa: if lo5 == 0.0 && lo3 == 0.0 { cases.aa * pa_end } else { 0.0 },
        }
    }

    /// Unnormalized joint mass for the chain's prefix/suffix; shared with nuisance fitting.
    pub fn joint_numerator(&self, c: JointCoefficients, prefix: f64, suffix: f64) -> f64 {
        let d5 = (-prefix / self.scale5).exp();
        let d3 = (-suffix / self.scale3).exp();
        let mut p = c.tt * d5 * d3;
        if prefix == 0.0 { p += c.a5 * d3; }
        if suffix == 0.0 { p += c.a3 * d5; }
        if let Some(m) = self.mixture5 {
            let d5_alt = (-prefix / m.scale).exp();
            p += c.tt_alt * d5_alt * d3;
            if suffix == 0.0 { p += c.a3_alt * d5_alt; }
        }
        if prefix == 0.0 && suffix == 0.0 { p += c.aa; }
        p
    }

    /// Normalized physical-cell likelihood, conditional on a retained span of at least one base.
    #[allow(clippy::too_many_arguments)]
    pub fn prob(&self, prefix: &[f64], total: f64, i: usize, j: usize, start_off: f64, end_off: f64, polya: bool, _at_start: bool, _at_end: bool) -> f64 {
        assert!(self.k5.is_none() && self.k3.is_none(), "histogram kernels require LegacyL1; no exact joint histogram oracle is implemented");
        let m = prefix.len();
        debug_assert!(i <= j && j < m);
        let first_end = if i + 1 < m { prefix[i + 1] } else { total };
        let last_end = if j + 1 < m { prefix[j + 1] } else { total };
        let c = self.joint_coefficients(first_end - prefix[i], last_end - prefix[j], last_end - prefix[i], start_off, end_off, polya);
        let z = self.joint_normalizer(total);
        if z <= 0.0 { return 0.0; }
        self.joint_numerator(c, prefix[i], total - last_end) / z
    }

    /// P(read | path) for a read covering path segments i..=j with the given end evidence.
    /// `prefix[k]` is the transcript-coordinate start of path segment k, `total` the path length.
    /// 3' end: transcript end w.p. 1−t3 (requires `at_end` and j = m−1), else truncated at a
    /// distance y from the TES with mass from an exponential kernel (scale3) over [0, total].
    /// 5' start: transcript start w.p. 1−t5 (requires `at_start` and i = 0), else truncated at a
    /// distance x from the TSS with mass from an exponential kernel (scale5) over [0, total].
    #[allow(clippy::too_many_arguments)]
    pub fn prob_legacy(&self, prefix: &[f64], total: f64, i: usize, j: usize, start_off: f64, end_off: f64, polya: bool, at_start: bool, at_end: bool) -> f64 {
        assert!(self.mixture5.is_none(), "5' exponential mixtures require joint L1");
        let m = prefix.len();
        debug_assert!(i <= j && j < m);
        let bin = isobath_reads::OFFSET_BIN as f64;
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
    /// Normalized joint endpoint likelihood for observation-v2 physical cells.
    L1(EndModel),
    /// Previous independently truncated score, only for explicit legacy ablations.
    LegacyL1(EndModel),
    /// Compatibility × end flags only (no positional kernels).
    L0E(EndModel),
}

impl LikelihoodModel {
    pub fn name(&self) -> &'static str {
        match self {
            LikelihoodModel::L0 => "L0",
            LikelihoodModel::L1(_) => "L1",
            LikelihoodModel::LegacyL1(_) => "LegacyL1",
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
            LikelihoodModel::LegacyL1(em) => {
                assert!(em.case_weights.is_none(), "dependent endpoint cases require normalized L1");
                em.prob_legacy(prefix, total, i, j, start_off, end_off, polya, at_start, at_end)
            },
            LikelihoodModel::L0E(em) => {
                assert!(em.case_weights.is_none(), "dependent endpoint cases require normalized L1");
                em.prob_flags(path.len(), i, j, polya, at_start, at_end)
            },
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
    /// Attach probabilities on the same modeled observation categories. Rows may be repeated
    /// ancillary partitions, so their probabilities must not be renormalized by the observed sum.
    pub fn with_background(mut self, eps: f64, q: Vec<f64>) -> Result<Self, String> {
        if !eps.is_finite() || !(0.0..=1.0).contains(&eps) {
            return Err("background weight must be finite and in [0, 1]".into());
        }
        if q.len() != self.n_classes() || q.iter().any(|p| !p.is_finite() || !(0.0..=1.0).contains(p)) {
            return Err("background requires one finite probability in [0, 1] per row".into());
        }
        self.noise_eps = eps;
        self.noise_q = q;
        Ok(self)
    }

    /// `seg_len(id)` gives the length (bp) of a segment; synthetic loci may use a constant.
    pub fn build(model: &LikelihoodModel, classes: &[ReadClass], paths: &[Path], seg_len: &dyn Fn(SegId) -> f64) -> Self {
        Self::build_impl(model,classes,paths,seg_len,None)
    }

    /// Normalized cell-channel ablation. Background probabilities can be attached separately and
    /// need not undergo the signal's error channel; they remain a law on the same outcome space.
    pub fn build_with_channel(model:&LikelihoodModel,classes:&[ReadClass],paths:&[Path],seg_len:&dyn Fn(SegId)->f64,channel:&CellJitterChannel)->Self {
        assert!(matches!(model,LikelihoodModel::L1(_)),"cell jitter supports only the joint physical-cell model");
        assert_eq!(classes.len(),channel.rows.len());
        Self::build_impl(model,classes,paths,seg_len,Some(channel))
    }

    fn build_impl(model:&LikelihoodModel,classes:&[ReadClass],paths:&[Path],seg_len:&dyn Fn(SegId)->f64,channel:Option<&CellJitterChannel>)->Self {
        if let LikelihoodModel::L1(em) = model {
            em.validate_joint().expect("unsupported joint endpoint likelihood");
            assert!(classes.iter().all(|c| c.alts.is_empty() && c.err_alts.is_empty()), "joint likelihood requires primary chains; use an explicit legacy ablation for unnormalized alternative-chain scores");
        }
        let layouts: Vec<(Vec<f64>, f64)> = paths.iter().map(|p| path_layout(p, seg_len)).collect();
        let mut tri = TriMat::new((classes.len(), paths.len()));
        if paths.len() <= 32 {
            for (ci, c) in classes.iter().enumerate() {
                let chains = c.weighted_chains();
                for (pi, p) in paths.iter().enumerate() {
                    let (prefix, total) = &layouts[pi];
                    let l: f64 = if let Some(h) = channel {
                        h.prob(model, ci, c.polya, p, prefix, *total)
                    } else {
                        chains
                            .iter()
                            .map(|(ch, w)| w * model.prob(ch, c.polya, c.at_start, c.at_end, c.start_off as f64, c.end_off as f64, p, prefix, *total))
                            .sum()
                    };
                    if l > 0.0 {
                        tri.add_triplet(ci, pi, l);
                    }
                }
            }
        } else {
            // Exact inverted segment index + 128-bit Bloom filter over path segments.
            // A path can have positive probability for class `ci` only if it contains every
            // segment of at least one latent/weighted chain of `ci`.
            let max_seg = paths.iter().flat_map(|p| p.0.iter().copied()).max().map_or(0, |s| s as usize + 1);
            let mut seg_paths: Vec<Vec<usize>> = vec![Vec::new(); max_seg];
            let mut masks: Vec<(u64, u64)> = Vec::with_capacity(paths.len());
            for (pi, p) in paths.iter().enumerate() {
                let (mut m0, mut m1) = (0u64, 0u64);
                for &s in &p.0 {
                    seg_paths[s as usize].push(pi);
                    m0 |= 1u64 << (s & 63);
                    m1 |= 1u64 << ((s.wrapping_mul(31)) & 63);
                }
                masks.push((m0, m1));
            }
            let mut seen_stamp: Vec<u32> = vec![0; paths.len()];
            let mut stamp: u32 = 0;
            let mut cand_pis: Vec<usize> = Vec::new();
            let collect_chain_cands = |ch: &[SegId], seg_paths: &[Vec<usize>], masks: &[(u64, u64)], seen_stamp: &mut [u32], stamp: u32, cand_pis: &mut Vec<usize>| {
                if ch.is_empty() {
                    return;
                }
                let mut rarest_s = ch[0] as usize;
                if rarest_s >= seg_paths.len() {
                    return;
                }
                let mut rarest_len = seg_paths[rarest_s].len();
                let (mut cm0, mut cm1) = (0u64, 0u64);
                for &s in ch {
                    let su = s as usize;
                    if su >= seg_paths.len() {
                        return;
                    }
                    let len = seg_paths[su].len();
                    if len == 0 {
                        return;
                    }
                    if len < rarest_len {
                        rarest_len = len;
                        rarest_s = su;
                    }
                    cm0 |= 1u64 << (s & 63);
                    cm1 |= 1u64 << ((s.wrapping_mul(31)) & 63);
                }
                for &pi in &seg_paths[rarest_s] {
                    if seen_stamp[pi] == stamp {
                        continue;
                    }
                    let (pm0, pm1) = masks[pi];
                    if (pm0 & cm0) == cm0 && (pm1 & cm1) == cm1 {
                        seen_stamp[pi] = stamp;
                        cand_pis.push(pi);
                    }
                }
            };
            for (ci, c) in classes.iter().enumerate() {
                stamp = stamp.wrapping_add(1);
                if stamp == 0 {
                    seen_stamp.fill(0);
                    stamp = 1;
                }
                cand_pis.clear();
                if let Some(h) = channel {
                    for lc in &h.rows[ci] {
                        collect_chain_cands(&lc.chain, &seg_paths, &masks, &mut seen_stamp, stamp, &mut cand_pis);
                    }
                    cand_pis.sort_unstable();
                    for &pi in &cand_pis {
                        let (prefix, total) = &layouts[pi];
                        let l = h.prob(model, ci, c.polya, &paths[pi], prefix, *total);
                        if l > 0.0 {
                            tri.add_triplet(ci, pi, l);
                        }
                    }
                } else {
                    let chains = c.weighted_chains();
                    for (ch, _) in &chains {
                        collect_chain_cands(ch, &seg_paths, &masks, &mut seen_stamp, stamp, &mut cand_pis);
                    }
                    cand_pis.sort_unstable();
                    for &pi in &cand_pis {
                        let (prefix, total) = &layouts[pi];
                        let l: f64 = chains
                            .iter()
                            .map(|(ch, w)| w * model.prob(ch, c.polya, c.at_start, c.at_end, c.start_off as f64, c.end_off as f64, &paths[pi], prefix, *total))
                            .sum();
                        if l > 0.0 {
                            tri.add_triplet(ci, pi, l);
                        }
                    }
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

    /// Return a copy of this matrix with one additional likelihood column appended (e.g., a
    /// temporary unspliced pre-mRNA sink during quantification). Preserves counts and background.
    pub fn with_extra_column(&self, col_vals: &[f64]) -> Self {
        assert_eq!(col_vals.len(), self.n_classes());
        let rows = self.n_classes();
        let cols = self.n_paths();
        let mut tri = TriMat::new((rows, cols + 1));
        for (val, (r, c)) in self.mat.iter() {
            tri.add_triplet(r, c, *val);
        }
        for (r, &v) in col_vals.iter().enumerate() {
            if v > 0.0 && v.is_finite() {
                tri.add_triplet(r, cols, v);
            }
        }
        Self {
            mat: tri.to_csr(),
            counts: self.counts.clone(),
            n_reads: self.n_reads.clone(),
            noise_eps: self.noise_eps,
            noise_q: self.noise_q.clone(),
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
        let b = (exonic_len_bp / isobath_reads::OFFSET_BIN as f64).ceil().max(1.0);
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
    fn mixture5_normalizes_and_conditions_components_jointly() {
        let m=EndModel{t5:0.85,t3:0.6,scale5:15.0,scale3:90.0,mixture5:Some(ExpMixture5{weight:0.65,scale:900.0}),..EndModel::default()};
        for lengths in [vec![1.0],vec![7.0,19.0,33.0],vec![41.0,2.0,157.0]] {
            let mut prefix=vec![0.0];
            for d in lengths.iter().take(lengths.len()-1){prefix.push(prefix.last().unwrap()+d);}
            let total:f64=lengths.iter().sum();
            let one=EndModel{mixture5:None,..m};
            let two=EndModel{mixture5:None,scale5:900.0,..m};
            let z1=one.joint_normalizer(total);let z2=two.joint_normalizer(total);
            let mut sum=0.0;
            for i in 0..lengths.len(){for j in i..lengths.len(){
                for lo5 in (0..lengths[i] as usize).step_by(20){for lo3 in (0..lengths[j] as usize).step_by(20){for pa in [false,true]{
                    let (a,b)=(lo5 as f64+10.0,lo3 as f64+10.0);
                    let got=m.prob(&prefix,total,i,j,a,b,pa,false,false);
                    let expected=(0.35*z1*one.prob(&prefix,total,i,j,a,b,pa,false,false)+0.65*z2*two.prob(&prefix,total,i,j,a,b,pa,false,false))/(0.35*z1+0.65*z2);
                    assert!((got-expected).abs()<1e-12,"mixture joint conditioning mismatch {got} {expected}");
                    sum+=got;
                }}}
            }}
            assert!((sum-1.0).abs()<1e-12,"length {total}, mass {sum}");
        }
        assert!(EndModel{mixture5:Some(ExpMixture5{weight:-0.1,scale:10.0}),..m}.validate_joint().is_err());
    }

    #[test]
    fn legacy_score_retains_its_documented_subprobability() {
        // Segments of 100 bp, offsets binned at OFFSET_BIN: sum the mass over all (i, j, bins, flags).
        let em = EndModel { t5: 0.4, t3: 0.2, polya_sens: 0.8, polya_fp: 0.05, scale5: 150.0, scale3: 300.0, case_weights:None,mixture5: None, k5: None, k3: None };
        let bin = isobath_reads::OFFSET_BIN as f64;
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
                                sum += em.prob_legacy(&prefix, total, i, j, *so, *eo, polya, *as_, *ae);
                            }
                        }
                    }
                }
            }
            // Start and end truncation positions are drawn independently over the whole path, so
            // the double count of (start > end) configurations is excluded here: check ≤ 1 and that
            // the "both at ends" outcome carries (1-t5)(1-t3).
            assert!(sum <= 1.0 + 1e-9, "m={m} sum={sum}");
            let both = em.prob_legacy(&prefix, total, 0, m - 1, 0.0, 0.0, false, true, true) + em.prob_legacy(&prefix, total, 0, m - 1, 0.0, 0.0, true, true, true);
            assert!((both - (1.0 - em.t5) * (1.0 - em.t3)).abs() < 1e-9);
        }
    }

    #[test]
    fn joint_cells_sum_to_one_including_partial_cells_and_short_reads() {
        for lens in [vec![1.0], vec![3.0, 17.0, 43.0], vec![20.0, 20.0], vec![1.0, 1.0, 1.0], vec![200.0, 1.0, 3.0]] {
            let mut prefix = Vec::new();
            let mut total = 0.0;
            for &len in &lens { prefix.push(total); total += len; }
            for (t5, t3, scale5, scale3) in [(0.4, 0.2, 150.0, 300.0), (0.98, 0.97, 40.0, 40.0), (0.6, 0.9, 800.0, 30.0), (0.0, 0.0, 30.0, 70.0), (1.0, 1.0, 90.0, 120.0)] {
                let em = EndModel { t5, t3, scale5, scale3, ..EndModel::default() };
                if em.joint_normalizer(total) == 0.0 { continue; }
                let mut sum = 0.0;
                for i in 0..lens.len() {
                    for j in i..lens.len() {
                        for b5 in 0..(lens[i] / 20.0).ceil() as usize {
                            for b3 in 0..(lens[j] / 20.0).ceil() as usize {
                                for pa in [false, true] {
                                    sum += em.prob(&prefix, total, i, j, b5 as f64 * 20.0 + 10.0, b3 as f64 * 20.0 + 10.0, pa, false, false);
                                }
                            }
                        }
                    }
                }
                assert!((sum - 1.0).abs() < 1e-9, "lengths={lens:?}, model={em:?}, sum={sum}");
            }
        }
    }

    #[test]
    fn joint_cells_add_atoms_and_tails_and_ignore_snap_metadata() {
        let em = EndModel::default();
        let p = em.prob(&[0.0], 100.0, 0, 0, 10.0, 10.0, true, true, true);
        let p_unflagged = em.prob(&[0.0], 100.0, 0, 0, 10.0, 10.0, true, false, false);
        assert_eq!(p, p_unflagged);
        let atom = (1.0 - em.t5) * (1.0 - em.t3) * em.polya_sens / em.joint_normalizer(100.0);
        assert!(p > atom, "the first/last cell also contains truncated outcomes");
        assert_eq!(endpoint_cell(10.0, 3.0), (0.0, 3.0));
        assert_eq!(endpoint_cell(30.0, 23.0), (20.0, 23.0));
        assert_eq!(endpoint_cell(50.0, 100.0), (40.0, 60.0));
    }

    #[test]
    fn joint_normalizer_is_monotone_for_either_rate_ordering() {
        for (scale5, scale3) in [(20.0, 800.0), (800.0, 20.0), (200.0, 200.0)] {
            let em = EndModel { t5: 0.95, t3: 0.97, scale5, scale3, ..EndModel::default() };
            let mut prev = 0.0;
            for len in 1..10_000 {
                let z = em.joint_normalizer(len as f64);
                assert!(z + 1e-14 >= prev && z <= 1.0 + 1e-14);
                prev = z;
            }
        }
    }

    #[test]
    fn joint_rejects_unsupported_or_invalid_parameters() {
        assert!(EndModel { k5: Some(TruncKernel::exponential(100.0)), ..EndModel::default() }.validate_joint().is_err());
        assert!(EndModel { scale5: 0.0, ..EndModel::default() }.validate_joint().is_err());
        assert!(EndModel { t3: f64::NAN, ..EndModel::default() }.validate_joint().is_err());
        let base=EndModel::default();
        assert!(base.with_case_weights(EndCaseWeights{aa:0.2,a5_t3:0.1,t5_a3:0.1,tt:0.7}).is_err());
        assert!(base.with_case_weights(EndCaseWeights{aa:-0.1,a5_t3:0.1,t5_a3:0.1,tt:0.9}).is_err());
        let dependent=base.with_case_weights(EndCaseWeights{aa:0.4,a5_t3:0.1,t5_a3:0.1,tt:0.4}).unwrap();
        assert!(dependent.validate_joint().is_ok());
        assert!(EndModel{t5:0.3,..dependent}.validate_joint().is_err());
    }

    #[test]
    fn graph_background_normalizes_over_all_walks_and_physical_cells() {
        use isobath_graph::{EdgeKind, Segment, SpliceGraph};
        for lens in [vec![1], vec![3, 17, 43], vec![20, 23, 1, 9]] {
            let segs: Vec<_> = lens.iter().enumerate().map(|(i, &n)| Segment { id: i as u32, start: i as i64 * 100, end: i as i64 * 100 + n }).collect();
            let mut g = SpliceGraph::new(segs);
            for i in 0..lens.len() as u32 {
                g.add_source(i, true); g.add_sink(i, true);
                if i + 1 < lens.len() as u32 { g.add_edge(i, i + 1, EdgeKind::Junction { annotated: true }); }
                if i + 2 < lens.len() as u32 { g.add_edge(i, i + 2, EdgeKind::Junction { annotated: false }); }
            }
            let paths = g.enumerate_paths(1000).unwrap();
            let mut classes = Vec::new();
            for path in &paths {
                for b5 in 0..((lens[path.first() as usize] as f64 / 20.0).ceil() as u32) {
                    for b3 in 0..((lens[path.last() as usize] as f64 / 20.0).ceil() as u32) {
                        for pa in [false, true] {
                            classes.push(ReadClass { chain: path.0.clone(), polya: pa, count: 1.0, n_reads: 1, alts: vec![], err_alts: vec![], junction_error: 0.0, gstart_q: 0, gend_q: 0, at_start: false, at_end: false, start_off: b5 * 20 + 10, end_off: b3 * 20 + 10, termini: vec![] });
                        }
                    }
                }
            }
            for scale in [0.1, 10.0, 1000.0, 20_000.0] {
                let q = graph_walk_noise(&g.export(), &classes, scale, 0.3).unwrap();
                let sum: f64 = q.iter().sum();
                assert!((sum - 1.0).abs() < 1e-12, "lens={lens:?} scale={scale} sum={sum}");
            }
        }
    }

    #[test]
    fn graph_background_is_invariant_to_segment_splitting() {
        use isobath_graph::{EdgeKind, Segment, SpliceGraph};
        let whole = SpliceGraph::new(vec![Segment { id: 0, start: 0, end: 43 }]);
        let mut split = SpliceGraph::new(vec![Segment { id: 0, start: 0, end: 17 }, Segment { id: 1, start: 17, end: 43 }]);
        split.add_edge(0, 1, EdgeKind::Adjacent);
        for scale in [0.5, 1000.0] {
            let a = GraphWalkBackground::new(&whole.export(), scale).unwrap();
            let b = GraphWalkBackground::new(&split.export(), scale).unwrap();
            // Match every physical start/end pair, regardless of how cells partition it.
            for start in 0..43u64 {
                for end in start + 1..=43u64 {
                    let x = a.window_prob(&[0], start, start + 1, 43 - end, 44 - end).unwrap();
                    let (chain, lo5, lo3) = if end <= 17 { (vec![0], start, 17 - end) }
                        else if start >= 17 { (vec![1], start - 17, 43 - end) }
                        else { (vec![0, 1], start, 43 - end) };
                    let y = b.window_prob(&chain, lo5, lo5 + 1, lo3, lo3 + 1).unwrap();
                    assert!((x - y).abs() < 1e-14, "start={start}, end={end}: {x} vs {y}");
                }
            }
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
        let classes = vec![ReadClass { chain: vec![0, 1], gstart_q: 0, gend_q: 0, polya: false, count: 3.0, n_reads: 3, alts: vec![], err_alts: vec![], junction_error: 0.0, at_start: true, at_end: true, start_off: 0, end_off: 0, termini: vec![] }];
        let lm = LikMatrix::build(&LikelihoodModel::L0, &classes, &paths, &|_| 100.0);
        assert_eq!(lm.supported_paths(), vec![0]);
        assert!(lm.orphan_classes().is_empty());
        assert_eq!(lm.total_count(), 3.0);
    }
}
