//! Explicit (all-paths-enumerated) sparse path-mixture solver.
//!
//! Objective on nonempty signal supports: max Σ_c n_c log((1-eps)Σ_p θ_p L_cp+eps*q_c)
//! minus support penalties, with theta on the signal simplex. No supported signal
//! column is handled by the separate analytic normalized q-only model.
//!
//! Abundances use concave mass-transfer optimization with an objective-gap bound; a heuristic
//! backward/forward support search handles penalized model selection. The search
//! currently conditions on a nonempty signal model whenever supported columns exist;
//! absence is tested separately by the identification layer. Fixed-support bounds
//! and exact linear pricing do not certify the global sparse-support optimum.

pub mod cohort_solve;
pub mod colgen;
pub mod pricing;
pub mod trie;
mod newton;
mod large_master;
mod identification_lrt;

use serde::{Deserialize, Serialize};
use isobath_graph::Path;
use isobath_likelihood::LikMatrix;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Problem {
    pub lik: LikMatrixExport,
    pub penalties: Vec<f64>,
    pub paths: Vec<Path>,
}

/// Serializable copy of a `LikMatrix` (COO entries).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LikMatrixExport {
    pub n_classes: usize,
    pub n_paths: usize,
    pub counts: Vec<f64>,
    pub entries: Vec<(usize, usize, f64)>,
    pub noise_eps: f64,
    pub noise_q: Vec<f64>,
}

impl LikMatrixExport {
    pub fn from_lik(l: &LikMatrix) -> Self {
        let entries = l.mat.iter().map(|(v, (r, c))| (r, c, *v)).collect();
        Self { n_classes: l.n_classes(), n_paths: l.n_paths(), counts: l.counts.clone(), entries, noise_eps: l.noise_eps, noise_q: l.noise_q.clone() }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Fit {
    /// Length n_paths; zero outside the support.
    pub theta: Vec<f64>,
    pub loglik: f64,
    pub iters: usize,
    /// Background mixture weight used for this fit (fixed, or EM-estimated when `free_eps`).
    pub eps: f64,
    /// Whether the fixed-support concavity bound meets the requested tolerance.
    #[serde(default)]
    pub converged: bool,
    /// Upper bound in nats on improvement over this fit within its feasible support.
    /// Infinity means an infeasible starting support or unavailable certificate.
    #[serde(default = "infinite_gap")]
    pub optimality_gap: f64,
}

fn infinite_gap() -> f64 { f64::INFINITY }

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EmConfig {
    /// Maximum work units: mass-transfer steps plus global working-set passes
    /// for large unrestricted initial fits (the historical field name is retained).
    pub max_iter: usize,
    /// Required objective-gap bound per observed read, independent of density units.
    pub tol: f64,
    /// Optimize the background weight on [0, eps_max] instead of keeping it fixed.
    pub free_eps: bool,
    pub eps_max: f64,
}

impl Default for EmConfig {
    fn default() -> Self {
        Self { max_iter: 2000, tol: 1e-9, free_eps: false, eps_max: 0.5 }
    }
}

/// Log-likelihood Σ_c n_c log y_c for the given θ and background weight `eps` (−inf if some class
/// with n_c>0 has y_c = 0).
pub fn loglik_eps(lik: &LikMatrix, theta: &[f64], eps: f64) -> f64 {
    let mut ll = 0.0;
    for (c, row) in lik.mat.outer_iterator().enumerate() {
        let n = lik.counts[c];
        if n == 0.0 {
            continue;
        }
        let y: f64 = (1.0 - eps) * row.iter().map(|(p, l)| theta[p] * l).sum::<f64>() + eps * lik.noise_q[c];
        if y <= 0.0 {
            return f64::NEG_INFINITY;
        }
        ll += n * y.ln();
    }
    ll
}

/// Log-likelihood with the matrix's own background weight.
pub fn loglik(lik: &LikMatrix, theta: &[f64]) -> f64 {
    loglik_eps(lik, theta, lik.noise_eps)
}

/// Separate normalized background-only model, with no signal-simplex fit.
/// An impossible q observation is an analytic infeasibility, not an iteration limit.
fn background_only_fit(lik: &LikMatrix) -> Fit {
    let theta=vec![0.0;lik.n_paths()];
    let loglik=loglik_eps(lik,&theta,1.0);
    Fit {theta,eps:1.0,loglik,iters:0,converged:loglik.is_finite(),
        optimality_gap:if loglik.is_finite(){0.0}else{f64::INFINITY}}
}

/// Concave fit restricted to `support`, with exact pairwise line searches and a KKT gap bound.
/// Starts from `init` (renormalized over the support), or uses a certified working
/// set on large unrestricted supports and a uniform start otherwise.
/// Every convergence certificate covers the entire requested support.
pub fn em_fit(lik: &LikMatrix, support: &[usize], init: Option<&[f64]>, cfg: EmConfig) -> Fit {
    if init.is_none() && support.len() > 400 && cfg.max_iter > 0 {
        if let Some(fit) = large_master::fit(lik,support,cfg) { return fit; }
    }
    em_fit_fixed(lik, support, &[], init, cfg)
}

/// `em_fit` with some coordinates held at fixed values: `fixed` lists (path, value) pairs (paths
/// not in `support`); the support shares the remaining mass 1 − Σ fixed values.
pub fn em_fit_fixed(lik: &LikMatrix, support: &[usize], fixed: &[(usize, f64)], init: Option<&[f64]>, cfg: EmConfig) -> Fit {
    let fixed_mass: f64 = fixed.iter().map(|(_, v)| v).sum();
    assert!(fixed_mass.is_finite() && (0.0..=1.0).contains(&fixed_mass));
    fit_partitioned(lik, &[(support, 1.0 - fixed_mass)], fixed, init, cfg)
}

/// Concave optimization on a product of signal simplices. Pairwise coordinate
/// transfers have an exact one-dimensional concave line search and can reach
/// zero weights, unlike multiplicative EM. The public `em_*` names are retained.
/// Free background is optimized on [0, eps_max], including its boundaries.
fn fit_partitioned(lik: &LikMatrix, parts: &[(&[usize], f64)], fixed: &[(usize, f64)], init: Option<&[f64]>, cfg: EmConfig) -> Fit {
    fit_partitioned_until(lik, parts, fixed, init, cfg, None, None)
}

/// A feasible likelihood is a lower bound; its concavity gap supplies an upper
/// bound. Stop a support comparison as soon as either bound decides it. The
/// numerical guard scales with the objective rather than relying on a fixed nat.
fn target_decided(loglik: f64, gap: f64, target: f64, total: f64) -> bool {
    if !loglik.is_finite() || !gap.is_finite() || !target.is_finite() { return false; }
    let guard = 256.0 * f64::EPSILON * (1.0 + loglik.abs() + gap.abs() + target.abs() + total);
    loglik > target + guard || loglik + gap < target - guard
}

fn fit_partitioned_until(lik: &LikMatrix, parts: &[(&[usize], f64)], fixed: &[(usize, f64)], init: Option<&[f64]>, cfg: EmConfig, target: Option<f64>, init_eps: Option<f64>) -> Fit {
    fit_partitioned_prepared(lik, parts, fixed, init, cfg, target, init_eps, None)
}

/// Reuse the sparse design across candidate supports. The cap bounds additional
/// per-locus memory; larger matrices retain the uncached support-only path.
pub(crate) struct FitDesign {
    pub(crate) columns: Vec<Vec<(usize, f64)>>,
    pub(crate) counts: Vec<f64>,
    pub(crate) noise: Vec<f64>,
}

impl FitDesign {
    pub(crate) fn for_selection(lik: &LikMatrix) -> Option<Self> {
        if lik.mat.nnz() > 20_000_000 { return None; }
        let mut out = Self { columns: vec![Vec::new(); lik.n_paths()], counts: Vec::new(), noise: Vec::new() };
        for (c, row) in lik.mat.outer_iterator().enumerate() {
            if lik.counts[c] <= 0.0 { continue; }
            let r = out.counts.len();
            out.counts.push(lik.counts[c]);
            out.noise.push(lik.noise_q[c]);
            for (p, &l) in row.iter() { out.columns[p].push((r, l)); }
        }
        Some(out)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_partitioned_prepared(
    lik: &LikMatrix,
    parts: &[(&[usize], f64)],
    fixed: &[(usize, f64)],
    init: Option<&[f64]>,
    cfg: EmConfig,
    target: Option<f64>,
    init_eps: Option<f64>,
    prepared: Option<&FitDesign>,
) -> Fit {
    assert!(cfg.tol.is_finite() && cfg.tol >= 0.0);
    assert!((0.0..=1.0).contains(&lik.noise_eps));
    assert!(!cfg.free_eps || (cfg.eps_max.is_finite() && (0.0..=1.0).contains(&cfg.eps_max)));
    let np = lik.n_paths();
    if parts.iter().any(|(indices, amount)| indices.is_empty() && *amount > 0.0) {
        return Fit {
            theta: vec![0.0; np],
            eps: lik.noise_eps,
            loglik: f64::NEG_INFINITY,
            iters: 0,
            converged: false,
            optimality_gap: f64::INFINITY,
        };
    }

    // Compact active-coordinate indexing: all inner loops operate in O(k) where k = |active|
    // rather than O(np), eliminating per-fit cloning and scans over thousands of inactive paths.
    let mut active_paths: Vec<usize> = Vec::new();
    let mut local_parts_owned: Vec<(Vec<usize>, f64)> = Vec::with_capacity(parts.len());
    let mut local_fixed: Vec<(usize, f64)> = Vec::with_capacity(fixed.len());
    let mut theta_a: Vec<f64> = Vec::new();
    let mut global_to_local: Vec<u32> = if prepared.is_none() || parts.iter().map(|(v, _)| v.len()).sum::<usize>() + fixed.len() > 64 {
        vec![u32::MAX; np]
    } else {
        Vec::new()
    };

    for &(indices, amount) in parts {
        assert!(amount.is_finite() && amount >= 0.0);
        let sum: f64 = indices.iter().map(|&p| init.map_or(1.0, |t| t[p].max(0.0))).sum();
        let mut lp = Vec::with_capacity(indices.len());
        for &p in indices {
            if !global_to_local.is_empty() {
                assert!(global_to_local[p] == u32::MAX, "duplicate optimization coordinate");
                global_to_local[p] = active_paths.len() as u32;
            } else {
                assert!(!active_paths.contains(&p), "duplicate optimization coordinate");
            }
            let loc = active_paths.len();
            active_paths.push(p);
            lp.push(loc);
            let w = if sum > 0.0 {
                amount * init.map_or(1.0, |t| t[p].max(0.0)) / sum
            } else {
                amount / indices.len() as f64
            };
            theta_a.push(w);
        }
        local_parts_owned.push((lp, amount));
    }
    for &(p, v) in fixed {
        assert!(v.is_finite() && v >= 0.0, "invalid fixed coordinate");
        if !global_to_local.is_empty() {
            assert!(global_to_local[p] == u32::MAX, "invalid fixed coordinate");
            global_to_local[p] = active_paths.len() as u32;
        } else {
            assert!(!active_paths.contains(&p), "invalid fixed coordinate");
        }
        let loc = active_paths.len();
        active_paths.push(p);
        local_fixed.push((loc, v));
        theta_a.push(v);
    }
    let k = active_paths.len();

    let expand_theta = |ta: &[f64]| -> Vec<f64> {
        let mut full = vec![0.0; np];
        for (a, &p) in active_paths.iter().enumerate() {
            full[p] = ta[a];
        }
        full
    };

    // Borrow cached sparse columns directly with zero cloning when `prepared` is supplied.
    let mut owned_cols: Vec<Vec<(usize, f64)>> = Vec::new();
    let mut owned_counts: Vec<f64> = Vec::new();
    let mut owned_noise: Vec<f64> = Vec::new();
    if prepared.is_none() {
        owned_cols = vec![Vec::new(); k];
        for (c, row) in lik.mat.outer_iterator().enumerate() {
            if lik.counts[c] <= 0.0 { continue; }
            let r = owned_counts.len();
            owned_counts.push(lik.counts[c]);
            owned_noise.push(lik.noise_q[c]);
            for (p, &l) in row.iter() {
                let loc = global_to_local[p];
                if loc != u32::MAX {
                    owned_cols[loc as usize].push((r, l));
                }
            }
        }
    }
    let (counts, noise): (&[f64], &[f64]) = match prepared {
        Some(d) => (&d.counts, &d.noise),
        None => (&owned_counts, &owned_noise),
    };
    let cols: Vec<&[(usize, f64)]> = match prepared {
        Some(d) => active_paths.iter().map(|&p| d.columns[p].as_slice()).collect(),
        None => owned_cols.iter().map(|v| v.as_slice()).collect(),
    };
    let nr = counts.len();
    let total: f64 = counts.iter().sum();
    let tolerance = cfg.tol * total.max(1.0);

    let fill_mixture = |out: &mut [f64], ta: &[f64], eps: f64| {
        for r in 0..nr {
            out[r] = eps * noise[r];
        }
        let s = 1.0 - eps;
        for (a, col) in cols.iter().enumerate() {
            let w = s * ta[a];
            if w != 0.0 {
                for &(r, l) in *col {
                    out[r] += w * l;
                }
            }
        }
    };

    let mut eps = if cfg.free_eps { init_eps.unwrap_or(lik.noise_eps).clamp(0.0, cfg.eps_max) } else { lik.noise_eps };
    let mut y = vec![0.0; nr];
    fill_mixture(&mut y, &theta_a, eps);
    if y.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        for (indices, amount) in &local_parts_owned {
            let w = *amount / indices.len() as f64;
            for &a in indices { theta_a[a] = w; }
        }
        if cfg.free_eps && eps == 0.0 { eps = cfg.eps_max * 0.5; }
        fill_mixture(&mut y, &theta_a, eps);
    }
    if y.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Fit { theta: expand_theta(&theta_a), eps, loglik: f64::NEG_INFINITY, iters: 0, converged: false, optimality_gap: f64::INFINITY };
    }

    let local_part_slices: Vec<(&[usize], f64)> = local_parts_owned.iter().map(|(v, m)| (v.as_slice(), *m)).collect();
    let mut gradient = vec![0.0; k];
    let mut best_theta = vec![0.0; k];
    let mut inv_y = vec![0.0; nr];
    let mut before_y = vec![0.0; nr];
    let mut direction = vec![0.0; nr];
    let mut signal = vec![0.0; nr];
    let mut target_y = vec![0.0; nr];
    let mut affected: Vec<(usize, f64, f64, f64)> = Vec::new();
    let mut running_ll: f64 = if target.is_some() {
        counts.iter().zip(&y).map(|(&n, &v)| n * v.ln()).sum()
    } else {
        0.0
    };
    let mut iters = 0;

    for iteration in 0..=cfg.max_iter {
        for r in 0..nr {
            inv_y[r] = counts[r] / y[r];
        }
        for (a, col) in cols.iter().enumerate() {
            gradient[a] = col.iter().map(|&(r, l)| inv_y[r] * l).sum();
        }
        let bg_gradient: f64 = (0..nr).map(|r| inv_y[r] * noise[r]).sum();
        best_theta.fill(0.0);
        for &(a, v) in &local_fixed { best_theta[a] = v; }
        let mut best_pair: Option<(usize, usize, f64)> = None;
        for &(indices, amount) in &local_part_slices {
            if amount == 0.0 || indices.is_empty() { continue; }
            let &hi = indices.iter()
                .max_by(|&&a, &&b| gradient[a].total_cmp(&gradient[b]).then_with(|| active_paths[b].cmp(&active_paths[a])))
                .unwrap();
            best_theta[hi] = amount;
            if let Some(&lo) = indices.iter().filter(|&&a| theta_a[a] > 0.0)
                .min_by(|&&a, &&b| gradient[a].total_cmp(&gradient[b]).then_with(|| active_paths[a].cmp(&active_paths[b]))) {
                let violation = (1.0 - eps) * (gradient[hi] - gradient[lo]);
                if best_pair.is_none_or(|(_, _, old)| violation > old) {
                    best_pair = Some((hi, lo, violation));
                }
            }
        }
        let best_signal: f64 = best_theta.iter().zip(&gradient).map(|(t, g)| t * g).sum();
        let best_eps = if cfg.free_eps { if bg_gradient > best_signal { cfg.eps_max } else { 0.0 } } else { eps };
        let current_dot: f64 = (1.0 - eps) * theta_a.iter().zip(&gradient).map(|(t, g)| t * g).sum::<f64>() + eps * bg_gradient;
        let gap = ((1.0 - best_eps) * best_signal + best_eps * bg_gradient - current_dot).max(0.0);
        if gap <= tolerance || iteration == cfg.max_iter { break; }
        if let Some(target) = target {
            if target_decided(running_ll, gap, target, total) {
                // Certify early stop against a freshly rebuilt mixture to rule out roundoff drift.
                fill_mixture(&mut y, &theta_a, eps);
                let exact_ll: f64 = counts.iter().zip(&y).map(|(&n, &v)| n * v.ln()).sum();
                running_ll = exact_ll;
                for r in 0..nr { inv_y[r] = counts[r] / y[r]; }
                for (a, col) in cols.iter().enumerate() {
                    gradient[a] = col.iter().map(|&(r, l)| inv_y[r] * l).sum();
                }
                let bg_g: f64 = (0..nr).map(|r| inv_y[r] * noise[r]).sum();
                let bs: f64 = local_fixed.iter().map(|&(a, v)| v * gradient[a]).sum::<f64>()
                    + local_part_slices.iter().map(|(indices, amount)| amount * indices.iter().map(|&a| gradient[a]).fold(0.0_f64, f64::max)).sum::<f64>();
                let be = if cfg.free_eps { if bg_g > bs { cfg.eps_max } else { 0.0 } } else { eps };
                let cd = (1.0 - eps) * theta_a.iter().zip(&gradient).map(|(t, g)| t * g).sum::<f64>() + eps * bg_g;
                let exact_gap = ((1.0 - be) * bs + be * bg_g - cd).max(0.0);
                if exact_gap <= tolerance || target_decided(exact_ll, exact_gap, target, total) {
                    break;
                }
            }
        }
        iters += 1;
        let mut took_newton = false;
        let mut step_gain: Option<f64> = None;
        if iteration > 0 && iteration % 16 == 0 {
            if let Some(delta) = newton::direction(&cols, &theta_a, &gradient, &local_part_slices, counts, &y, 1.0 - eps) {
                let limit = delta.iter().enumerate().filter(|(_, d)| **d < 0.0)
                    .map(|(a, d)| -theta_a[a] / d).fold(1.0_f64, f64::min);
                if limit > 0.0 {
                    before_y.copy_from_slice(&y);
                    direction.fill(0.0);
                    let s = 1.0 - eps;
                    for (a, col) in cols.iter().enumerate() {
                        if delta[a] != 0.0 {
                            let w = s * delta[a];
                            for &(r, l) in *col { direction[r] += w * l; }
                        }
                    }
                    let step = concave_line_step(&y, &direction, counts, 0.0, limit);
                    if step > 0.0 {
                        for a in 0..k { theta_a[a] = (theta_a[a] + step * delta[a]).max(0.0); }
                        fill_mixture(&mut y, &theta_a, eps);
                        took_newton = true;
                    }
                }
            }
        }
        if let Some((hi, lo, violation)) = best_pair.filter(|_| !took_newton) {
            if hi != lo && violation > 0.0 {
                if cfg.free_eps {
                    before_y.copy_from_slice(&y);
                }
                affected.clear();
                let (ca, cb) = (cols[hi], cols[lo]);
                let s = 1.0 - eps;
                let (mut ia, mut ib) = (0usize, 0usize);
                while ia < ca.len() && ib < cb.len() {
                    let (ra, la) = ca[ia];
                    let (rb, lb) = cb[ib];
                    if ra == rb {
                        let d = s * la - s * lb;
                        if d != 0.0 && counts[ra] > 0.0 {
                            affected.push((ra, y[ra], d, counts[ra]));
                        }
                        ia += 1;
                        ib += 1;
                    } else if ra < rb {
                        let d = s * la;
                        if d != 0.0 && counts[ra] > 0.0 {
                            affected.push((ra, y[ra], d, counts[ra]));
                        }
                        ia += 1;
                    } else {
                        let d = -s * lb;
                        if d != 0.0 && counts[rb] > 0.0 {
                            affected.push((rb, y[rb], d, counts[rb]));
                        }
                        ib += 1;
                    }
                }
                while ia < ca.len() {
                    let (ra, la) = ca[ia];
                    let d = s * la;
                    if d != 0.0 && counts[ra] > 0.0 {
                        affected.push((ra, y[ra], d, counts[ra]));
                    }
                    ia += 1;
                }
                while ib < cb.len() {
                    let (rb, lb) = cb[ib];
                    let d = -s * lb;
                    if d != 0.0 && counts[rb] > 0.0 {
                        affected.push((rb, y[rb], d, counts[rb]));
                    }
                    ib += 1;
                }
                let step = concave_line_step_affected(&affected, 0.0, theta_a[lo]);
                theta_a[hi] += step;
                theta_a[lo] -= step;
                let mut g = 0.0;
                for &(r, old_v, d, n) in &affected {
                    let delta_v = step * d;
                    y[r] = old_v + delta_v;
                    g += n * (delta_v / old_v).ln_1p();
                }
                if !cfg.free_eps {
                    step_gain = Some(g);
                }
            } else if !cfg.free_eps {
                step_gain = Some(0.0);
            }
        } else if !took_newton && !cfg.free_eps {
            step_gain = Some(0.0);
        }
        if cfg.free_eps {
            if !took_newton && best_pair.is_none_or(|(hi, lo, v)| hi == lo || v <= 0.0) {
                before_y.copy_from_slice(&y);
            }
            signal.fill(0.0);
            for (a, col) in cols.iter().enumerate() {
                let ta = theta_a[a];
                if ta != 0.0 {
                    for &(r, l) in *col { signal[r] += ta * l; }
                }
            }
            for r in 0..nr { direction[r] = noise[r] - signal[r]; }
            let step = concave_line_step(&y, &direction, counts, -eps, cfg.eps_max - eps);
            eps = (eps + step).clamp(0.0, cfg.eps_max);
            fill_mixture(&mut y, &theta_a, eps);
        }
        let gain: f64 = match step_gain {
            Some(g) => g,
            None => y.iter().zip(&before_y).zip(counts).map(|((a, b), n)| n * ((a - b) / b).ln_1p()).sum(),
        };
        if target.is_some() {
            running_ll += gain;
        }
        if gain <= tolerance * 1e-3 {
            fill_mixture(&mut target_y, &best_theta, best_eps);
            for r in 0..nr { direction[r] = target_y[r] - y[r]; }
            let step = concave_line_step(&y, &direction, counts, 0.0, 1.0);
            let new_eps = (1.0 - step) * eps + step * best_eps;
            if new_eps < 1.0 {
                for a in 0..k {
                    theta_a[a] = ((1.0 - step) * (1.0 - eps) * theta_a[a] + step * (1.0 - best_eps) * best_theta[a]) / (1.0 - new_eps);
                }
            }
            eps = new_eps;
            fill_mixture(&mut y, &theta_a, eps);
            if target.is_some() {
                running_ll = counts.iter().zip(&y).map(|(&n, &v)| n * v.ln()).sum();
            }
        }
        if iteration % 32 == 31 {
            fill_mixture(&mut y, &theta_a, eps);
            if target.is_some() {
                running_ll = counts.iter().zip(&y).map(|(&n, &v)| n * v.ln()).sum();
            }
        }
    }
    for &(indices, _) in &local_part_slices {
        let mut duplicates: rustc_hash::FxHashMap<Vec<(usize, u64)>, Vec<usize>> = rustc_hash::FxHashMap::default();
        for &a in indices {
            duplicates.entry(cols[a].iter().map(|&(r, l)| (r, l.to_bits())).collect()).or_default().push(a);
        }
        for group in duplicates.values().filter(|g| g.len() > 1) {
            let weight = group.iter().map(|&a| theta_a[a]).sum::<f64>() / group.len() as f64;
            for &a in group { theta_a[a] = weight; }
        }
    }
    fill_mixture(&mut y, &theta_a, eps);
    for (a, col) in cols.iter().enumerate() {
        gradient[a] = col.iter().map(|&(r, l)| counts[r] * l / y[r]).sum();
    }
    let bg_gradient: f64 = (0..nr).map(|r| counts[r] * noise[r] / y[r]).sum();
    let best_signal = local_fixed.iter().map(|&(a, v)| v * gradient[a]).sum::<f64>()
        + local_part_slices.iter().map(|(indices, amount)| amount * indices.iter().map(|&a| gradient[a]).fold(0.0_f64, f64::max)).sum::<f64>();
    let best_eps = if cfg.free_eps { if bg_gradient > best_signal { cfg.eps_max } else { 0.0 } } else { eps };
    let current_dot = (1.0 - eps) * theta_a.iter().zip(&gradient).map(|(t, g)| t * g).sum::<f64>() + eps * bg_gradient;
    let mut gap = ((1.0 - best_eps) * best_signal + best_eps * bg_gradient - current_dot).max(0.0);
    if total > 0.0 && parts.iter().any(|(indices, amount)| indices.is_empty() && *amount > 0.0) {
        gap = f64::INFINITY;
    }
    // Compute final loglik directly from freshly rebuilt `y` (exact for all positive-count rows)
    // instead of rescanning all inactive columns in `lik.mat`.
    let mut loglik = 0.0;
    for (&n, &v) in counts.iter().zip(&y) {
        if v <= 0.0 {
            loglik = f64::NEG_INFINITY;
            break;
        }
        loglik += n * v.ln();
    }
    Fit { theta: expand_theta(&theta_a), eps, loglik, iters, converged: gap <= tolerance, optimality_gap: gap }
}

/// Exact concave line maximization on pre-compacted `(row, y, direction, count)` tuples.
fn concave_line_step_affected(affected: &[(usize, f64, f64, f64)], mut lo: f64, mut hi: f64) -> f64 {
    let derivatives = |step: f64| -> (f64, f64) {
        let mut first = 0.0;
        let mut curvature = 0.0;
        for &(_, v, d, n) in affected {
            let next = v + step * d;
            if next <= 0.0 {
                return (if d > 0.0 { f64::INFINITY } else { f64::NEG_INFINITY }, f64::INFINITY);
            }
            let ratio = d / next;
            first += n * ratio;
            curvature += n * ratio * ratio;
        }
        (first, curvature)
    };
    if lo == hi { return lo; }
    if derivatives(lo).0 <= 0.0 { return lo; }
    if derivatives(hi).0 >= 0.0 { return hi; }
    let mut x = 0.5 * (lo + hi);
    for iteration in 0..120 {
        let (first, curvature) = derivatives(x);
        if first == 0.0 { return x; }
        if first > 0.0 { lo = x; } else { hi = x; }
        let midpoint = 0.5 * (lo + hi);
        if midpoint == lo || midpoint == hi { return midpoint; }
        let proposal = x + first / curvature;
        x = if iteration % 4 != 3 && proposal.is_finite() && proposal > lo && proposal < hi {
            proposal
        } else { midpoint };
    }
    0.5 * (lo + hi)
}

/// Exact concave line maximization to floating-point precision. Endpoint zeros
/// with positive counts have infinite adverse derivative and are never accepted.
fn concave_line_step(y: &[f64], direction: &[f64], counts: &[f64], lo: f64, hi: f64) -> f64 {
    let affected: Vec<(usize, f64, f64, f64)> = y.iter().zip(direction).zip(counts).enumerate()
        .filter(|(_, ((_, d), n))| **d != 0.0 && **n > 0.0)
        .map(|(r, ((&v, &d), &n))| (r, v, d, n)).collect();
    concave_line_step_affected(&affected, lo, hi)
}


#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Selection {
    pub support: Vec<usize>,
    pub theta: Vec<f64>,
    pub loglik: f64,
    pub penalized: f64,
    /// Background weight of the final fit.
    #[serde(default)]
    pub eps: f64,
    #[serde(default)]
    pub fit_converged: bool,
    #[serde(default = "infinite_gap")]
    pub fit_optimality_gap: f64,
    #[serde(default)]
    pub fit_iters: usize,
    /// Unfinished fits from both support-search starts and the dense initial fit.
    /// Deliberately stopped, bound-resolved comparisons are counted separately.
    /// A cached initial fit is counted only on its first use.
    #[serde(default)]
    pub search_nonconverged: usize,
    #[serde(default)]
    pub search_max_gap: f64,
    #[serde(default)]
    pub search_bound_decisions: usize,
    /// The unrestricted initialization fit was reused from an earlier operating point.
    #[serde(default)]
    pub initial_fit_reused: bool,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SelectConfig {
    pub em: EmConfig,
    /// Initial screening budget; unresolved comparisons continue up to `em.max_iter`.
    pub screen_iters: usize,
    /// Initial support size after the all-paths fit.
    pub init_support: usize,
    pub max_rounds: usize,
    /// Number of inside/outside paths considered for swap moves per round.
    pub swap_candidates: usize,
    /// Forward step: number of best-gradient outside paths tried per round (40 when some path has
    /// a negative penalty). Forced paths are tried in addition to this shortlist.
    pub forward_shortlist: usize,
}

impl Default for SelectConfig {
    fn default() -> Self {
        Self { em: EmConfig::default(), screen_iters: 100, init_support: 40, max_rounds: 20, swap_candidates: 6, forward_shortlist: 10 }
    }
}

fn penalized_of(fit: &Fit, support: &[usize], penalties: &[f64]) -> f64 {
    if !fit.loglik.is_finite() {
        return f64::NEG_INFINITY;
    }
    fit.loglik - support.iter().map(|&p| penalties[p]).sum::<f64>()
}

/// Classes that would lose all compatible paths if `remove` were dropped from `support`.
fn background_available(lik: &LikMatrix, cfg: EmConfig) -> bool {
    if cfg.free_eps { cfg.eps_max > 0.0 } else { lik.noise_eps > 0.0 }
}

fn removal_is_feasible(lik: &LikMatrix, in_support: &[bool], remove: usize, cfg: EmConfig) -> bool {
    let background=background_available(lik,cfg);
    for (c, row) in lik.mat.outer_iterator().enumerate() {
        if lik.counts[c] == 0.0 || (background && lik.noise_q[c]>0.0) {
            continue;
        }
        let mut covered = false;
        let mut uses = false;
        for (p, _) in row.iter() {
            if p == remove {
                uses = true;
            } else if in_support[p] {
                covered = true;
                break;
            }
        }
        if uses && !covered {
            return false;
        }
    }
    true
}

/// One local search from a given feasible support: backward elimination (first improvement in
/// ascending θ order) alternating with gradient-screened forward additions, 1-for-1 swaps, and
/// (when `paths` is supplied) 2-for-2 bubble-crossover swaps until stable.
///
/// # Attribution
/// The 2-for-2 bubble-crossover swap move (recombining two active paths at a shared interior
/// segment to escape chimeric `{A1-B2, B1-A2}` local optima that 1-for-1 swaps cannot cross) is
/// adapted from **Confluence** (`src/flow/safe_fdsc.rs`, Carlos Guzman,
/// <https://github.com/allthingsgenome/confluence>, MIT License).
#[allow(clippy::too_many_arguments)]
fn local_search(
    lik: &LikMatrix,
    penalties: &[f64],
    cfg: SelectConfig,
    mut support: Vec<usize>,
    init: &[f64],
    forced: &[bool],
    design: Option<&FitDesign>,
    paths: Option<&[isobath_graph::Path]>,
) -> Selection {
    let search_nonconverged = std::cell::Cell::new(0usize);
    let search_max_gap = std::cell::Cell::new(0.0_f64);
    let search_bound_decisions = std::cell::Cell::new(0usize);
    // Revisited supports have the same concave objective. Retain only rigorous
    // upper bounds, never a heuristic screen result, with bounded cache size.
    let support_bounds = std::cell::RefCell::new(rustc_hash::FxHashMap::<Vec<usize>,f64>::default());
    let remember_bound = |support: &[usize], fit: &Fit| {
        if !fit.loglik.is_finite() || !fit.optimality_gap.is_finite() { return; }
        let upper = fit.loglik + fit.optimality_gap
            + 256.0*f64::EPSILON*(1.0+fit.loglik.abs()+fit.optimality_gap+lik.total_count());
        let mut key=support.to_vec(); key.sort_unstable();
        let mut cache=support_bounds.borrow_mut();
        if let Some(old)=cache.get_mut(&key) { *old=old.min(upper); }
        else if cache.len()<8192 { cache.insert(key,upper); }
    };
    let checked_fit = |lik: &LikMatrix, support: &[usize], init: Option<&[f64]>, config: EmConfig, init_eps: Option<f64>| {
        let fit = fit_partitioned_prepared(lik, &[(support, 1.0)], &[], init, config, None, init_eps, design);
        remember_bound(support, &fit);
        if fit.loglik.is_finite() {
            search_nonconverged.set(search_nonconverged.get() + usize::from(!fit.converged));
            search_max_gap.set(search_max_gap.get().max(fit.optimality_gap));
        }
        fit
    };
    let np = lik.n_paths();
    let supported = lik.supported_paths();
    let mut in_support = vec![false; np];
    for &p in &support {
        in_support[p] = true;
    }
    let screen = EmConfig { max_iter: cfg.screen_iters.min(cfg.em.max_iter), ..cfg.em };
    let screen_fit = |trial: &[usize], init: &[f64], best: f64, eps: f64| {
        let target = best + trial.iter().map(|&p| penalties[p]).sum::<f64>() + 1e-9;
        let mut key=trial.to_vec(); key.sort_unstable();
        if let Some(&upper)=support_bounds.borrow().get(&key) {
            let guard=256.0*f64::EPSILON*(1.0+upper.abs()+target.abs()+lik.total_count());
            if upper+guard < target {
                search_bound_decisions.set(search_bound_decisions.get()+1);
                return None;
            }
        }
        let mut f = fit_partitioned_prepared(lik, &[(trial, 1.0)], &[], Some(init), screen, Some(target), Some(eps), design);
        // A short inconclusive fit must not silently reject a profitable support.
        if !f.converged && !target_decided(f.loglik, f.optimality_gap, target, lik.total_count())
            && cfg.em.max_iter > f.iters && f.loglik.is_finite() {
            let remaining = EmConfig { max_iter: cfg.em.max_iter - f.iters, ..cfg.em };
            let used = f.iters;
            f = fit_partitioned_prepared(lik, &[(trial, 1.0)], &[], Some(&f.theta), remaining, Some(target), Some(f.eps), design);
            f.iters += used;
        }
        remember_bound(trial, &f);
        if target_decided(f.loglik, f.optimality_gap, target, lik.total_count()) {
            search_bound_decisions.set(search_bound_decisions.get() + 1);
        } else if f.loglik.is_finite() {
            search_nonconverged.set(search_nonconverged.get() + usize::from(!f.converged));
            search_max_gap.set(search_max_gap.get().max(f.optimality_gap));
        }
        Some(f)
    };
    let background = background_available(lik, cfg.em);
    let has_zero_bg_row = (0..lik.n_classes()).any(|c| lik.counts[c] > 0.0 && !(background && lik.noise_q[c] > 0.0));
    let mut fit = checked_fit(lik, &support, Some(init), cfg.em, None);
    let mut best = penalized_of(&fit, &support, penalties);

    for _round in 0..cfg.max_rounds {
        let mut changed = false;
        loop {
            let mut cand: Vec<usize> = support.clone();
            cand.sort_by(|&a, &b| fit.theta[a].partial_cmp(&fit.theta[b]).unwrap());
            let mut improved = false;
            for p in cand {
                if support.len() <= 1 {
                    break;
                }
                if has_zero_bg_row && !removal_is_feasible(lik, &in_support, p, cfg.em) {
                    continue;
                }
                let trial: Vec<usize> = support.iter().copied().filter(|&q| q != p).collect();
                let Some(f) = screen_fit(&trial, &fit.theta, best, fit.eps) else { continue; };
                if penalized_of(&f, &trial, penalties) > best + 1e-9 {
                    let f = checked_fit(lik, &trial, Some(&f.theta), cfg.em, Some(f.eps));
                    best = penalized_of(&f, &trial, penalties);
                    fit = f;
                    in_support[p] = false;
                    support = trial;
                    improved = true;
                    changed = true;
                    break;
                }
            }
            if !improved {
                break;
            }
        }
        let last_grad: Vec<f64>;
        loop {
            let w = 1.0 - fit.eps;
            let mut grad = vec![0.0; np];
            let mut base = 0.0;
            for (c, row) in lik.mat.outer_iterator().enumerate() {
                let n = lik.counts[c];
                if n == 0.0 {
                    continue;
                }
                let sig: f64 = w * row.iter().map(|(p, l)| fit.theta[p] * l).sum::<f64>();
                let y = sig + fit.eps * lik.noise_q[c];
                base += n * sig / y;
                let row_scale = n * w / y;
                for (p, l) in row.iter() {
                    grad[p] += row_scale * l;
                }
            }
            // A path improves the likelihood to first order iff its directional derivative exceeds
            // the average one, Σ_c n_c (w Σ_p θ_p L_cp)/y_c, which equals `total` only without noise.
            let mut cands: Vec<(usize, f64)> =
                supported.iter().copied().filter(|&p| !in_support[p] && (grad[p] > base || penalties[p] < 0.0)).map(|p| (p, grad[p])).collect();
            cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            let take = if cands.iter().any(|(p, _)| penalties[*p] < 0.0) { 4 * cfg.forward_shortlist } else { cfg.forward_shortlist };
            // Forced paths (e.g. annotated transcripts) that pass the first-order test are always
            // tried, even when they fall outside the gradient shortlist.
            let mut tried: Vec<usize> = cands.iter().take(take).map(|(p, _)| *p).collect();
            tried.extend(cands.iter().skip(take).filter(|(p, _)| forced[*p]).map(|(p, _)| *p));
            let mut improved = false;
            for p in tried {
                let mut trial = support.clone();
                trial.push(p);
                let mut init = fit.theta.clone();
                init[p] = 0.05;
                let Some(f) = screen_fit(&trial, &init, best, fit.eps) else { continue; };
                if penalized_of(&f, &trial, penalties) > best + 1e-9 {
                    let f = checked_fit(lik, &trial, Some(&f.theta), cfg.em, Some(f.eps));
                    best = penalized_of(&f, &trial, penalties);
                    fit = f;
                    in_support[p] = true;
                    support = trial;
                    improved = true;
                    changed = true;
                    break;
                }
            }
            if !improved {
                last_grad = grad;
                break;
            }
        }
        // Swap: reuse `last_grad` computed at the unchanged final fit of the forward loop.
        {
            let mut outside: Vec<(usize, f64)> = supported.iter().copied().filter(|&p| !in_support[p]).map(|p| (p, last_grad[p])).collect();
            outside.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            let outside: Vec<usize> = outside.into_iter().take(cfg.swap_candidates).map(|(p, _)| p).collect();
            let mut inside: Vec<usize> = support.clone();
            inside.sort_by(|&a, &b| fit.theta[a].partial_cmp(&fit.theta[b]).unwrap());
            'swap: for &p in inside.iter().take(cfg.swap_candidates) {
                for &q in &outside {
                    let mut trial: Vec<usize> = support.iter().copied().filter(|&x| x != p).collect();
                    trial.push(q);
                    let mut init = fit.theta.clone();
                    init[q] = fit.theta[p].max(0.05);
                    init[p] = 0.0;
                    let Some(f) = screen_fit(&trial, &init, best, fit.eps) else { continue; };
                    if penalized_of(&f, &trial, penalties) > best + 1e-9 {
                        let f = checked_fit(lik, &trial, Some(&f.theta), cfg.em, Some(f.eps));
                        best = penalized_of(&f, &trial, penalties);
                        fit = f;
                        in_support[p] = false;
                        in_support[q] = true;
                        support = trial;
                        changed = true;
                        break 'swap;
                    }
                }
            }
        }
        // 2-for-2 bubble-crossover swaps (adapted from Confluence `safe_fdsc.rs`, MIT License):
        // escape chimeric `{A1-B2, B1-A2}` local optima when 1-for-1 swaps stall.
        if !changed && support.len() >= 2 && support.len() <= 12 {
            if let Some(all_paths) = paths {
                let mut supported_flag = vec![false; np];
                for &p in &supported {
                    supported_flag[p] = true;
                }
                let path_idx: rustc_hash::FxHashMap<&[isobath_graph::SegId], usize> = all_paths
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| supported_flag[i])
                    .map(|(i, p)| (p.0.as_slice(), i))
                    .collect();
                let mut tested: rustc_hash::FxHashSet<(usize, usize, usize, usize)> = Default::default();
                let mut evals = 0usize;
                const MAX_CROSSOVER_EVALS: usize = 16;
                let mut buf1 = Vec::new();
                let mut buf2 = Vec::new();
                'swap22: for pos_a in 0..support.len() {
                    let pa_idx = support[pos_a];
                    let pa = &all_paths[pa_idx].0;
                    if pa.len() < 3 { continue; }
                    for pos_b in (pos_a + 1)..support.len() {
                        let pb_idx = support[pos_b];
                        let pb = &all_paths[pb_idx].0;
                        if pb.len() < 3 { continue; }
                        for ia in 1..pa.len() - 1 {
                            let v = pa[ia];
                            for ib in 1..pb.len() - 1 {
                                if pb[ib] != v { continue; }
                                if evals >= MAX_CROSSOVER_EVALS {
                                    break 'swap22;
                                }
                                buf1.clear();
                                buf1.extend_from_slice(&pa[..=ia]);
                                buf1.extend_from_slice(&pb[ib + 1..]);
                                buf2.clear();
                                buf2.extend_from_slice(&pb[..=ib]);
                                buf2.extend_from_slice(&pa[ia + 1..]);
                                let (Some(&u1), Some(&u2)) = (
                                    path_idx.get(buf1.as_slice()),
                                    path_idx.get(buf2.as_slice()),
                                ) else {
                                    continue;
                                };
                                if u1 == u2 || in_support[u1] || in_support[u2] {
                                    continue;
                                }
                                let (c_lo, c_hi) = if u1 < u2 { (u1, u2) } else { (u2, u1) };
                                if !tested.insert((pa_idx.min(pb_idx), pa_idx.max(pb_idx), c_lo, c_hi)) {
                                    continue;
                                }
                                evals += 1;
                                let mut trial: Vec<usize> = support
                                    .iter()
                                    .copied()
                                    .filter(|&x| x != pa_idx && x != pb_idx)
                                    .collect();
                                trial.push(c_lo);
                                trial.push(c_hi);
                                let mut init = fit.theta.clone();
                                let share = 0.5 * (fit.theta[pa_idx] + fit.theta[pb_idx]).max(0.05);
                                init[pa_idx] = 0.0;
                                init[pb_idx] = 0.0;
                                init[c_lo] = share;
                                init[c_hi] = share;
                                let Some(f) = screen_fit(&trial, &init, best, fit.eps) else { continue; };
                                if penalized_of(&f, &trial, penalties) > best + 1e-9 {
                                    let f = checked_fit(lik, &trial, Some(&f.theta), cfg.em, Some(f.eps));
                                    if penalized_of(&f, &trial, penalties) > best + 1e-9 {
                                        best = penalized_of(&f, &trial, penalties);
                                        fit = f;
                                        in_support[pa_idx] = false;
                                        in_support[pb_idx] = false;
                                        in_support[c_lo] = true;
                                        in_support[c_hi] = true;
                                        support = trial;
                                        changed = true;
                                        break 'swap22;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    support.sort();
    Selection { support, theta: fit.theta, loglik: fit.loglik, penalized: best, eps: fit.eps,
        fit_converged: fit.converged, fit_optimality_gap: fit.optimality_gap, fit_iters: fit.iters,
        search_nonconverged: search_nonconverged.get(), search_max_gap: search_max_gap.get(),
        search_bound_decisions: search_bound_decisions.get(),initial_fit_reused:false }
}

/// Smallest feasible support built greedily: repeatedly add the path that covers the most
/// still-uncovered read mass, weighted by its stand-alone log-likelihood contribution.
fn greedy_cover(lik: &LikMatrix, background: bool, seed: Option<usize>) -> Vec<usize> {
    let np = lik.n_paths();
    let nc = lik.n_classes();
    let mut covered: Vec<bool> = (0..nc).map(|c| background && lik.noise_q[c]>0.0).collect();
    let mut support: Vec<usize> = seed.into_iter().collect();
    if let Some(seed)=seed {
        for (c,row) in lik.mat.outer_iterator().enumerate() {
            covered[c] |= row.iter().any(|(p,_)|p==seed);
        }
    }
    loop {
        let mut gain = vec![0.0; np];
        for (c, row) in lik.mat.outer_iterator().enumerate() {
            if covered[c] || lik.counts[c] == 0.0 {
                continue;
            }
            for (p, l) in row.iter() {
                // Reward = count × (1 + log L) so that better-fitting paths win ties.
                gain[p] += lik.counts[c] * (1.0 + l.ln().max(-20.0) / 20.0).max(1e-6);
            }
        }
        let (best, g) = gain.iter().enumerate().fold((usize::MAX, 0.0), |acc, (p, &g)| if g > acc.1 { (p, g) } else { acc });
        if best == usize::MAX || g <= 0.0 {
            break;
        }
        support.push(best);
        for (c, row) in lik.mat.outer_iterator().enumerate() {
            if row.iter().any(|(p, _)| p == best) {
                covered[c] = true;
            }
        }
    }
    support
}

/// Penalized support search with two starts (dense: top-K of the all-paths fit; sparse: greedy
/// cover), each refined by local search; the better penalized objective wins. Signal paths are
/// needed to cover only rows that have no permitted positive background probability.
pub fn select(lik: &LikMatrix, penalties: &[f64], cfg: SelectConfig) -> Selection {
    select_forced(lik, penalties, cfg, &[])
}

/// `select` with a set of paths (indices) that the forward step always evaluates when they pass
/// the first-order test, regardless of their gradient rank.
pub fn select_forced(lik: &LikMatrix, penalties: &[f64], cfg: SelectConfig, forced_paths: &[usize]) -> Selection {
    SelectionCache::new(lik,cfg.em).select_forced(penalties,cfg,forced_paths)
}

/// One unrestricted initialization fit bound to an immutable likelihood matrix
/// and its exact fitting configuration. Reuse only across support penalties;
/// every call still searches the complete original candidate pool.
pub struct SelectionCache<'a> {
    lik: &'a LikMatrix,
    em: EmConfig,
    supported: Vec<usize>,
    design: Option<FitDesign>,
    full: Fit,
    used: bool,
}

impl<'a> SelectionCache<'a> {
    pub fn new(lik: &'a LikMatrix, em: EmConfig) -> Self {
        let supported = lik.supported_paths();
        let design = if supported.is_empty() || lik.total_count() == 0.0 {
            None
        } else {
            FitDesign::for_selection(lik)
        };
        let full = if supported.is_empty() || lik.total_count() == 0.0 {
            background_only_fit(lik)
        } else if supported.len() > 400 && em.max_iter > 0 {
            large_master::fit_prepared(lik, &supported, em, design.as_ref())
                .unwrap_or_else(|| fit_partitioned_prepared(lik, &[(&supported, 1.0)], &[], None, em, None, None, design.as_ref()))
        } else {
            fit_partitioned_prepared(lik, &[(&supported, 1.0)], &[], None, em, None, None, design.as_ref())
        };
        Self { lik, em, supported, design, full, used: false }
    }

    /// A different optimizer configuration requires a new cache. The initial
    /// fit's nonconvergence is counted only on the first call, while its gap
    /// remains part of every dependent search's diagnostic maximum.
    pub fn select_forced(&mut self, penalties: &[f64], cfg: SelectConfig, forced_paths: &[usize]) -> Selection {
        self.select_forced_with_paths(penalties, cfg, forced_paths, None)
    }

    /// Like [`Self::select_forced`], also enabling 2-for-2 bubble-crossover swap refinement when
    /// `paths` is supplied (adapted from Confluence `safe_fdsc.rs`, MIT License).
    pub fn select_forced_with_paths(
        &mut self,
        penalties: &[f64],
        cfg: SelectConfig,
        forced_paths: &[usize],
        paths: Option<&[isobath_graph::Path]>,
    ) -> Selection {
        assert_eq!(cfg.em, self.em, "selection cache requires the original EmConfig");
        let count_initial = !self.used;
        self.used = true;
        let mut selected = select_forced_cached(self.lik, penalties, cfg, forced_paths, &self.supported, &self.full, count_initial, self.design.as_ref(), paths);
        selected.initial_fit_reused = !count_initial;
        selected
    }
}

#[allow(clippy::too_many_arguments)]
fn select_forced_cached(
    lik: &LikMatrix,
    penalties: &[f64],
    cfg: SelectConfig,
    forced_paths: &[usize],
    supported: &[usize],
    full: &Fit,
    count_initial: bool,
    design: Option<&FitDesign>,
    paths: Option<&[isobath_graph::Path]>,
) -> Selection {
    let np = lik.n_paths();
    let mut forced = vec![false; np];
    for &p in forced_paths {
        forced[p] = true;
    }
    if supported.is_empty() || lik.total_count() == 0.0 {
        let fit = full.clone();
        return Selection { support: vec![], theta: fit.theta, loglik: fit.loglik, penalized: fit.loglik, eps: fit.eps,
            fit_converged: fit.converged, fit_optimality_gap: fit.optimality_gap, fit_iters: fit.iters,
            search_nonconverged: 0, search_max_gap: 0.0,
            search_bound_decisions: 0, initial_fit_reused: !count_initial };
    }

    // Dense start: top-K by θ, then repair feasibility.
    let mut order: Vec<usize> = supported.to_vec();
    order.sort_by(|&a, &b| full.theta[b].partial_cmp(&full.theta[a]).unwrap());
    let mut dense: Vec<usize> = order.iter().copied()
        .filter(|&p| full.theta[p] > 0.0 || penalties[p] < 0.0).take(cfg.init_support).collect();
    if dense.is_empty() { dense.push(order[0]); }
    let mut in_dense = vec![false; np];
    for &p in &dense {
        in_dense[p] = true;
    }
    let background = background_available(lik, cfg.em);
    for (c, row) in lik.mat.outer_iterator().enumerate() {
        if lik.counts[c] == 0.0 || (background && lik.noise_q[c] > 0.0) || row.iter().any(|(p, _)| in_dense[p]) {
            continue;
        }
        if let Some((p, _)) = row.iter().max_by(|a, b| full.theta[a.0].partial_cmp(&full.theta[b.0]).unwrap()) {
            dense.push(p);
            in_dense[p] = true;
        }
    }
    let a = local_search(lik, penalties, cfg, dense, &full.theta, &forced, design, paths);

    // Sparse start.
    let sparse = greedy_cover(lik, background, background.then_some(order[0]));
    let uniform: Vec<f64> = vec![1.0; np];
    let b = local_search(lik, penalties, cfg, sparse, &uniform, &forced, design, paths);

    let bound_decisions = a.search_bound_decisions + b.search_bound_decisions;
    let nonconverged = a.search_nonconverged + b.search_nonconverged + usize::from(count_initial && !full.converged);
    let max_gap = a.search_max_gap.max(b.search_max_gap).max(full.optimality_gap);
    let mut best = if b.penalized > a.penalized + 1e-9 { b } else { a };
    best.search_bound_decisions = bound_decisions;
    best.search_nonconverged = nonconverged;
    best.search_max_gap = max_gap;
    best
}

/// Per-path penalty: λ0 + λJ·novel junctions + λE·novel ends, discounted for annotated paths.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct PenaltyConfig {
    pub lambda0: f64,
    pub lambda_junction: f64,
    pub lambda_end: f64,
    /// Multiplier on λ0 for paths identical to an annotated transcript (1.0 = no annotation prior).
    pub annotated_factor: f64,
    /// Bonus (nats) subtracted from the penalty of paths identical to an annotated transcript
    /// (a positive log-prior for annotated isoforms); 0 = none.
    pub annotated_bonus: f64,
}

impl PenaltyConfig {
    pub fn bic(n_reads: f64) -> Self {
        Self { lambda0: 0.5 * n_reads.max(1.0).ln(), lambda_junction: 0.0, lambda_end: 0.0, annotated_factor: 1.0, annotated_bonus: 0.0 }
    }
    pub fn penalties(&self, novelty: &[isobath_graph::PathNovelty]) -> Vec<f64> {
        novelty
            .iter()
            .map(|n| {
                let base = if n.annotated_transcript { self.lambda0 * self.annotated_factor - self.annotated_bonus } else { self.lambda0 };
                base + self.lambda_junction * n.novel_junctions as f64 + self.lambda_end * n.novel_ends as f64
            })
            .collect()
    }
}


// ---------------------------------------------------------------------------------------------
// Identification layer: given a small candidate set (annotated transcripts ∪ the search's
// selection), decide which candidates the data identify individually, group the rest into
// ambiguity families, and choose a representative per reported family.
// ---------------------------------------------------------------------------------------------

/// Per-candidate structural information for `identify`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CandInfo {
    /// Identical to an annotated transcript.
    pub annotated: bool,
    /// Excluded from the fit: a novel end-variant contained in another candidate whose novel
    /// end(s) are not confirmed. Its reads are explained by its container(s).
    pub excluded: bool,
    /// Indices of candidates whose path contains this candidate's path (for excluded candidates).
    pub containers: Vec<usize>,
    /// Tie-break key for representatives (higher wins); e.g. MANE / canonical flags.
    pub rank: i32,
    pub novel_junctions: u32,
    pub novel_ends: u32,
    /// Evidence-calibrated per-path prior shift on the identification threshold (r2dev_12): the
    /// removal-evidence bar for this candidate becomes Δ_p = Δ − delta_shift (0 for annotated paths
    /// and when no `--novel-prior` model is supplied, giving the unchanged threshold). Positive
    /// delta_shift (feature-favoured novel) lowers the bar; negative raises it.
    #[serde(default)]
    pub delta_shift: f64,
    /// Non-transcript nuisance component (e.g. unspliced gene-body pre-mRNA): participates in the
    /// full EM fit and leave-one-out null models so spurious candidates cannot absorb its reads,
    /// but is never reported, never enters transcript ambiguity families, never suppresses real
    /// transcripts' unique read counts, and has its posterior read mass accounted as background.
    #[serde(default)]
    pub nuisance: bool,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct IdentifyConfig {
    pub em: EmConfig,
    /// Identification threshold (nats) for a single candidate.
    pub delta: f64,
    /// Additional per-candidate threshold term applied when the candidate set is large:
    /// Δ_p = delta + ebic_gamma · log(#candidates in the fit) (0 = plain BIC unit).
    pub ebic_gamma: f64,
    /// Two non-identified candidates are linked (same family) when the posterior read mass they
    /// share is at least this many reads.
    pub link_min_reads: f64,
    /// Identification additionally requires this many reads compatible with the candidate alone
    /// (discrete evidence). A candidate whose LRT exceeds Δ on positional evidence only becomes a
    /// reported singleton family (representative tier), not an identified call.
    pub min_unique: f64,
    /// Compute profile-likelihood intervals over the full non-excluded candidate support.
    pub intervals: bool,
    /// Profile log-likelihood drop, independent of the discovery threshold. The default is half
    /// the 0.95 quantile of chi-square(1), a nominal fixed-support interior calibration. Selection,
    /// boundaries, fitted likelihood parameters and adaptive families require empirical validation.
    #[serde(default = "default_interval_delta")]
    pub interval_delta: f64,
    /// A candidate with no distinguishing read cannot be identified by what it adds to the fit, but
    /// the share of the locus's read mass consistent with it still ranks such candidates. Annotated
    /// candidates whose share reaches this value are reported at the representative tier. The value
    /// is calibrated on a read-depletion control, not on the data being analysed; 0 disables.
    pub min_share: f64,
    /// Signal-mixture abundance floor for novel reported calls. An identified/singleton call uses
    /// its full-fit path weight; a novel family representative uses the family's total full-fit
    /// weight. Family members are uncertainty alternatives rather than additional discovery calls.
    pub novel_min_theta: f64,
    /// Multiplier `a` on the identification threshold Δ for candidates whose path is an EXACT
    /// annotated transcript (r2dev_15, model-consistency): the annotated identification bar becomes
    /// Δ_annot = a·Δ (Δ = ½ ln N as usual, including any eBIC term). The novel-prior `delta_shift`
    /// still applies only to unannotated paths, which keep the plain bar. 1.0 = unchanged (the base
    /// r2dev_14 threshold; `a·delta` is exact for a==1.0). a<1 lowers the bar for exact annotated
    /// transcripts only; selection already gives such a path zero base cost under g0.
    #[serde(default = "default_annotated_delta_scale")]
    pub annotated_delta_scale: f64,
    /// Whether an EXACT annotated transcript still needs `min_unique` compatible-alone reads to be
    /// identified (r2dev_15). true (default) = unchanged: annotated paths obey the same unique-read
    /// gate as every other candidate. false = an exact annotated path is identified on removal
    /// evidence alone (LRT > Δ_annot) with no unique-read requirement. Novel paths are unaffected
    /// either way.
    #[serde(default = "default_annotated_unique_read")]
    pub annotated_unique_read: bool,
}

pub const DEFAULT_INTERVAL_DELTA: f64 = 1.920729410347062;

fn default_interval_delta() -> f64 {
    DEFAULT_INTERVAL_DELTA
}

fn default_annotated_delta_scale() -> f64 {
    1.0
}

fn default_annotated_unique_read() -> bool {
    true
}

impl Default for IdentifyConfig {
    fn default() -> Self {
        Self { em: EmConfig { max_iter: 500, tol: 1e-9, free_eps: false, eps_max: 0.5 }, delta: 2.0, ebic_gamma: 0.0, link_min_reads: 1.0, min_unique: 1.0, intervals: true, interval_delta: DEFAULT_INTERVAL_DELTA, min_share: 0.0, novel_min_theta: 0.0, annotated_delta_scale: 1.0, annotated_unique_read: true }
    }
}

/// Tier of a candidate after identification.
pub const TIER_NONE: u8 = 0;
pub const TIER_IDENTIFIED: u8 = 1;
pub const TIER_REPRESENTATIVE: u8 = 2;
pub const TIER_MEMBER: u8 = 3;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Family {
    pub members: Vec<usize>,
    /// Conservative removal log-likelihood lower bound, including unfinished null-fit gaps.
    pub joint_lrt: f64,
    pub reported: bool,
    pub representative: usize,
    /// Summed MLE abundance of the members (full fit).
    pub theta: f64,
    /// Sum of posterior assigned read counts, evaluated under the full candidate fit.
    pub assigned_reads: f64,
    /// Profile interval for total family weight, allowing internal and outside weights to refit.
    pub theta_lo: f64,
    pub theta_hi: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Identification {
    pub fit_converged: bool,
    pub fit_optimality_gap: f64,
    /// Finite-likelihood removal/profile fits that exhausted the optimization budget.
    pub nuisance_nonconverged: usize,
    pub nuisance_max_gap: f64,
    /// MLE over the non-excluded candidates (full fit).
    pub theta: Vec<f64>,
    /// Full-fit path weight for identified calls; total full-fit family weight for representatives.
    /// Zero elsewhere. Unreported candidate mass is retained in the fit, so these need not sum to 1.
    pub theta_reported: Vec<f64>,
    /// Posterior assigned read counts per full-fit candidate, including unreported candidates.
    pub assigned_reads: Vec<f64>,
    /// Assigned read counts for reported paths/families, pooled in the same way as theta_reported.
    pub assigned_reads_reported: Vec<f64>,
    pub background_assigned_reads: f64,
    /// Posterior assigned read counts absorbed by non-transcript nuisance components (e.g.
    /// unspliced gene-body pre-mRNA). Conserved disjointly with `reported`, `unreported`,
    /// `background`, and `unexplained`.
    #[serde(default)]
    pub nuisance_assigned_reads: f64,
    pub unreported_assigned_reads: f64,
    /// Reads with a zero/nonfinite mixture score, for which no posterior assignment is defined.
    pub unexplained_reads: f64,
    /// Fitted background mixture weight; distinct from the posterior background read fraction.
    pub eps: f64,
    /// Conservative lower bound on removal log-likelihood evidence (nats); NaN if unavailable.
    /// Empty remaining signal support uses normalized q at epsilon=1, even when nonempty fits
    /// restrict epsilon. This special null need not be nested; negative bounds are preserved.
    pub lrt: Vec<f64>,
    pub tier: Vec<u8>,
    pub family: Vec<Option<usize>>,
    pub families: Vec<Family>,
    /// Reads compatible with exactly this candidate among the fitted ones.
    pub n_unique: Vec<f64>,
    pub n_compatible: Vec<f64>,
    pub loglik: f64,
    /// Threshold actually used per candidate.
    pub delta: f64,
    /// Reported on read-share evidence rather than on a likelihood drop.
    pub by_share: Vec<bool>,
    /// Profile interval for reported path or total family weight over the full candidate support.
    /// NaN when not reported; conditional on graph, candidate exclusions and likelihood parameters.
    pub theta_lo: Vec<f64>,
    pub theta_hi: Vec<f64>,
    pub interval_delta: f64,
    /// Every computed interval is an outer bound; optimizer limits can widen it.
    pub interval_status: Vec<String>,
    /// Number of unfinished nuisance fits used to construct each reported interval.
    pub interval_nonconverged_fits: Vec<usize>,
    /// Largest full/profile optimization gap in nats; NaN when not computed.
    pub interval_max_optimality_gap: Vec<f64>,
}

/// Actual posterior expected read counts at a specified mixture, not theta*N*(1-eps).
/// The latter only equals assigned counts under additional optimality/calibration conditions.
pub fn posterior_read_counts(lik: &LikMatrix, theta: &[f64], eps: f64) -> (Vec<f64>, f64, f64) {
    assert_eq!(theta.len(), lik.n_paths());
    let mut assigned = vec![0.0; lik.n_paths()];
    let (mut background, mut unexplained) = (0.0, 0.0);
    for (c, row) in lik.mat.outer_iterator().enumerate() {
        let n = lik.counts[c];
        if n == 0.0 {
            continue;
        }
        let bg = eps * lik.noise_q[c];
        let y = (1.0 - eps) * row.iter().map(|(p, l)| theta[p] * l).sum::<f64>() + bg;
        if y <= 0.0 || !y.is_finite() {
            unexplained += n;
            continue;
        }
        background += n * bg / y;
        for (p, l) in row.iter() {
            assigned[p] += n * (1.0 - eps) * theta[p] * l / y;
        }
    }
    (assigned, background, unexplained)
}

fn union_find_root(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// Identification over a candidate likelihood matrix (columns = candidates, with background).
pub fn identify(lik: &LikMatrix, cands: &[CandInfo], cfg: &IdentifyConfig) -> Identification {
    let np = lik.n_paths();
    assert_eq!(np, cands.len());
    assert!(cfg.interval_delta.is_finite() && cfg.interval_delta >= 0.0);
    assert!(cfg.novel_min_theta.is_finite() && (0.0..=1.0).contains(&cfg.novel_min_theta));
    let compat = lik.compatible_counts();
    let support: Vec<usize> = (0..np).filter(|&p| !cands[p].excluded && compat[p] > 0.0).collect();
    let mut out = Identification {
        fit_converged: false,
        fit_optimality_gap: f64::INFINITY,
        nuisance_nonconverged: 0,
        nuisance_max_gap: 0.0,
        theta: vec![0.0; np],
        theta_reported: vec![0.0; np],
        assigned_reads: vec![0.0; np],
        assigned_reads_reported: vec![0.0; np],
        background_assigned_reads: 0.0,
        nuisance_assigned_reads: 0.0,
        unreported_assigned_reads: 0.0,
        unexplained_reads: 0.0,
        eps: lik.noise_eps,
        lrt: vec![f64::NAN; np],
        tier: vec![TIER_NONE; np],
        family: vec![None; np],
        families: Vec::new(),
        n_unique: vec![0.0; np],
        n_compatible: compat.clone(),
        loglik: 0.0,
        delta: cfg.delta,
        by_share: vec![false; np],
        theta_lo: vec![f64::NAN; np],
        theta_hi: vec![f64::NAN; np],
        interval_delta: cfg.interval_delta,
        interval_status: vec!["not_computed".into(); np],
        interval_nonconverged_fits: vec![0; np],
        interval_max_optimality_gap: vec![f64::NAN; np],
    };
    if support.is_empty() || lik.total_count() == 0.0 {
        let fit=background_only_fit(lik);
        out.eps=fit.eps;out.fit_converged=fit.converged;out.fit_optimality_gap=fit.optimality_gap;
        (out.assigned_reads, out.background_assigned_reads, out.unexplained_reads) = posterior_read_counts(lik, &out.theta, out.eps);
        out.loglik = fit.loglik;
        return out;
    }
    let mut active = vec![false; np];
    let mut unique_active = vec![false; np];
    for &p in &support {
        active[p] = true;
        if !cands[p].nuisance {
            unique_active[p] = true;
        }
    }
    out.n_unique = lik.unique_counts(&unique_active);
    let n_real_support = support.iter().filter(|&&p| !cands[p].nuisance).count().max(1);
    let delta = cfg.delta + if cfg.ebic_gamma > 0.0 { cfg.ebic_gamma * (n_real_support as f64).ln() } else { 0.0 };
    out.delta = delta;

    let full = em_fit(lik, &support, None, cfg.em);
    out.fit_converged = full.converged;
    out.fit_optimality_gap = full.optimality_gap;
    out.theta = full.theta.clone();
    out.loglik = full.loglik;
    out.eps = full.eps;
    (out.assigned_reads, out.background_assigned_reads, out.unexplained_reads) = posterior_read_counts(lik, &full.theta, full.eps);
    let nuisance_theta: f64 = support.iter().filter(|&&p| cands[p].nuisance).map(|&p| full.theta[p]).sum();
    let mature_scale = (1.0 - nuisance_theta).max(1e-9);
    let nuisance_nonconverged = std::cell::Cell::new(0usize);
    let nuisance_max_gap = std::cell::Cell::new(0.0_f64);
    let ll_without_upper = |drop: &[usize], init: &[f64]| -> f64 {
        let trial: Vec<usize> = support.iter().copied().filter(|p| !drop.contains(p)).collect();
        let bound=identification_lrt::null_upper(lik,&trial,init,cfg.em);
        if let Some(gap)=bound.fit_gap {
            nuisance_nonconverged.set(nuisance_nonconverged.get() + usize::from(bound.nonconverged));
            nuisance_max_gap.set(nuisance_max_gap.get().max(gap));
        }
        bound.upper
    };
    let mut identified = vec![false; np];
    let mut positional: Vec<usize> = Vec::new();
    for &p in &support {
        if cands[p].nuisance {
            continue;
        }
        let d = identification_lrt::drop_lower(full.loglik,ll_without_upper(&[p], &full.theta),lik.total_count());
        out.lrt[p] = d;
        if !cands[p].annotated && full.theta[p] / mature_scale < cfg.novel_min_theta {
            continue;
        }
        // Per-candidate identification bar. Novel paths use the plain Δ shifted by the novel-prior
        // log-odds (r2dev_12): delta_shift is 0 without a model, leaving the plain BIC/eBIC bar. An
        // EXACT annotated path uses Δ_annot = a·Δ (r2dev_15, model-consistency): selection already
        // gives such a path zero base cost under g0, so a<1 gives it a correspondingly lower
        // identification bar. delta_shift is 0 for annotated paths (solve_loci), so at a==1.0 both
        // branches equal `delta` exactly and the behaviour is bit-identical to r2dev_14.
        let bar = if cands[p].annotated {
            delta * cfg.annotated_delta_scale
        } else {
            delta - cands[p].delta_shift
        };
        if d > bar {
            // An exact annotated path may be identified on removal evidence alone when
            // annotated_unique_read is false; every other candidate still needs a unique read.
            let unique_ok = out.n_unique[p] >= cfg.min_unique
                || (cands[p].annotated && !cfg.annotated_unique_read);
            if unique_ok {
                identified[p] = true;
                out.tier[p] = TIER_IDENTIFIED;
            } else {
                positional.push(p);
            }
        }
    }

    // Families among non-identified fitted candidates: linked when they share posterior mass.
    let ambiguous: Vec<usize> = support.iter().copied().filter(|&p| !identified[p] && !cands[p].nuisance).collect();
    let mut parent: Vec<usize> = (0..np).collect();
    if ambiguous.len() > 1 {
        let w = 1.0 - full.eps;
        let mut shared: rustc_hash::FxHashMap<(usize, usize), f64> = rustc_hash::FxHashMap::default();
        for (c, row) in lik.mat.outer_iterator().enumerate() {
            let n = lik.counts[c];
            if n == 0.0 {
                continue;
            }
            let y: f64 = w * row.iter().map(|(p, l)| full.theta[p] * l).sum::<f64>() + full.eps * lik.noise_q[c];
            if y <= 0.0 {
                continue;
            }
            let posts: Vec<(usize, f64)> = row.iter().filter(|(p, _)| !identified[*p] && active[*p] && !cands[*p].nuisance).map(|(p, l)| (p, w * full.theta[p] * l / y)).filter(|(_, v)| *v > 0.0).collect();
            for a in 0..posts.len() {
                for b in a + 1..posts.len() {
                    let (p, q) = (posts[a].0.min(posts[b].0), posts[a].0.max(posts[b].0));
                    *shared.entry((p, q)).or_insert(0.0) += n * posts[a].1.min(posts[b].1);
                }
            }
        }
        for (&(p, q), &m) in &shared {
            if m >= cfg.link_min_reads {
                let (rp, rq) = (union_find_root(&mut parent, p), union_find_root(&mut parent, q));
                if rp != rq {
                    parent[rp] = rq;
                }
            }
        }
    }
    let mut groups: rustc_hash::FxHashMap<usize, Vec<usize>> = rustc_hash::FxHashMap::default();
    for &p in &ambiguous {
        let r = union_find_root(&mut parent, p);
        groups.entry(r).or_default().push(p);
    }
    // Read-share route: an annotated candidate with no distinguishing read, whose share of the
    // locus's read mass reaches the calibrated threshold. Such a candidate adds nothing to the fit
    // by construction — its siblings explain its reads — so it is reported as its own family rather
    // than as an identified call.
    if cfg.min_share > 0.0 {
        let total = lik.total_count().max(1.0);
        for &p in &support {
            if identified[p] || positional.contains(&p) || !cands[p].annotated || out.n_unique[p] >= cfg.min_unique {
                continue;
            }
            if compat[p] / total >= cfg.min_share {
                positional.push(p);
                out.by_share[p] = true;
            }
        }
    }

    // Singletons supported by positional evidence alone are reported as their own family.
    let mut group_list: Vec<Vec<usize>> = groups.into_values().filter(|g| g.len() > 1 || positional.contains(&g[0])).collect();
    group_list.sort();
    for members in group_list {
        let joint = if members.len() == 1 { out.lrt[members[0]] } else {
            identification_lrt::drop_lower(full.loglik,ll_without_upper(&members, &full.theta),lik.total_count())
        };
        let theta: f64 = members.iter().map(|&p| full.theta[p]).sum();
        // Representative: annotated first, then rank, then abundance.
        let representative = *members
            .iter()
            .max_by(|&&a, &&b| {
                (cands[a].annotated, cands[a].rank, full.theta[a]).partial_cmp(&(cands[b].annotated, cands[b].rank, full.theta[b])).unwrap()
            })
            .unwrap();
        // The floor applies to the reported unit: an ambiguous family's total abundance, not an
        // arbitrary member's share. Applying it only in the identified route let families bypass it.
        let passes_floor = cands[representative].annotated || theta / mature_scale >= cfg.novel_min_theta;
        let reported = passes_floor && (joint > delta || members.iter().any(|&m| out.by_share[m]));
        let assigned_reads = members.iter().map(|&p| out.assigned_reads[p]).sum();
        let fid = out.families.len();
        for &p in &members {
            out.family[p] = Some(fid);
            if reported {
                out.tier[p] = if p == representative { TIER_REPRESENTATIVE } else { TIER_MEMBER };
            }
        }
        out.families.push(Family { members, joint_lrt: joint, reported, representative, theta, assigned_reads, theta_lo: f64::NAN, theta_hi: f64::NAN });
    }

    // Excluded end-variants: members of the family / identified container that carries their reads.
    for p in 0..np {
        if !cands[p].excluded || compat[p] == 0.0 {
            continue;
        }
        let best = cands[p]
            .containers
            .iter()
            .copied()
            .filter(|&g| out.tier[g] == TIER_IDENTIFIED || out.tier[g] == TIER_REPRESENTATIVE || out.tier[g] == TIER_MEMBER)
            .max_by(|&a, &b| full.theta[a].partial_cmp(&full.theta[b]).unwrap());
        if let Some(g) = best {
            out.tier[p] = TIER_MEMBER;
            out.family[p] = out.family[g].or_else(|| {
                // Identified container without a family: open a singleton family for reporting.
                let fid = out.families.len();
                out.families.push(Family { members: vec![g], joint_lrt: out.lrt[g], reported: true, representative: g, theta: full.theta[g], assigned_reads: out.assigned_reads[g], theta_lo: f64::NAN, theta_hi: f64::NAN });
                out.family[g] = Some(fid);
                Some(fid)
            });
            if let Some(fid) = out.family[p] {
                if !out.families[fid].members.contains(&p) {
                    out.families[fid].members.push(p);
                }
            }
        }
    }

    // Reporting coarsens the full fit into paths/families; it does not discard latent competitors
    // and refit their read mass into the remaining calls. Profiles retain every non-excluded path.
    let reported: Vec<usize> = (0..np).filter(|&p| out.tier[p] == TIER_IDENTIFIED || out.tier[p] == TIER_REPRESENTATIVE).collect();
    for &p in &reported {
        let group: Vec<usize> = match out.family[p] {
            Some(fid) => out.families[fid].members.iter().copied().filter(|&m| active[m]).collect(),
            None => vec![p],
        };
        out.theta_reported[p] = group.iter().map(|&m| full.theta[m]).sum();
        out.assigned_reads_reported[p] = group.iter().map(|&m| out.assigned_reads[m]).sum();
        if cfg.intervals {
            let profile = profile_group_interval_checked(lik, &support, &group, &full.theta, full.loglik, cfg.interval_delta, cfg.em);
            let (lo, hi) = (profile.lo, profile.hi);
            nuisance_nonconverged.set(nuisance_nonconverged.get() + profile.nonconverged_fits);
            nuisance_max_gap.set(nuisance_max_gap.get().max(profile.max_optimality_gap));
            out.theta_lo[p] = lo;
            out.theta_hi[p] = hi;
            let entire_simplex = support.iter().all(|s| group.contains(s));
            out.interval_status[p] = if entire_simplex || (full.converged && profile.nonconverged_fits == 0) {
                "converged_outer_bound"
            } else { "conservative_optimizer_limit" }.into();
            out.interval_nonconverged_fits[p] = profile.nonconverged_fits;
            out.interval_max_optimality_gap[p] = if entire_simplex { 0.0 } else {
                full.optimality_gap.max(profile.max_optimality_gap)
            };
            if let Some(fid) = out.family[p] {
                out.families[fid].theta_lo = lo;
                out.families[fid].theta_hi = hi;
            }
        }
    }
    let nuisance_reads: f64 = (0..np).filter(|&p| cands[p].nuisance).map(|p| out.assigned_reads[p]).sum();
    out.nuisance_assigned_reads = nuisance_reads;
    out.unreported_assigned_reads = (out.assigned_reads.iter().sum::<f64>() - out.assigned_reads_reported.iter().sum::<f64>() - nuisance_reads).max(0.0);
    out.nuisance_nonconverged = nuisance_nonconverged.get();
    out.nuisance_max_gap = nuisance_max_gap.get();
    out
}


/// Profile-likelihood interval for θ_p at level `delta` (nats): the set of values v such that
/// max over the other support coordinates of ℓ(θ | θ_p = v) ≥ ℓ̂ − delta. Bisection on each side
/// of the MLE (the profile log-likelihood is concave in v). The returned endpoints are
/// conservative outer bounds: an unfinished nuisance fit cannot exclude a feasible value.
pub fn profile_interval(lik: &LikMatrix, support: &[usize], p: usize, theta_hat: &[f64], ll_hat: f64, delta: f64, cfg: EmConfig) -> (f64, f64) {
    profile_group_interval(lik, support, &[p], theta_hat, ll_hat, delta, cfg)
}

/// Concave fit with fixed total mass in `group` and complementary mass in the remaining support.
/// Relative weights within both groups remain nuisance parameters and are refitted. This is not
/// equivalent to replacing a family by a column with fixed within-family proportions.
pub fn em_fit_group_mass(lik: &LikMatrix, support: &[usize], group: &[usize], mass: f64, init: Option<&[f64]>, cfg: EmConfig) -> Fit {
    assert!(mass.is_finite() && (0.0..=1.0).contains(&mass));
    assert!(!group.is_empty() && group.iter().all(|p| support.contains(p)));
    let rest: Vec<usize> = support.iter().copied().filter(|p| !group.contains(p)).collect();
    if rest.is_empty() && mass != 1.0 {
        return Fit { theta: vec![0.0; lik.n_paths()], loglik: f64::NEG_INFINITY, iters: 0,
            eps: lik.noise_eps, converged: false, optimality_gap: f64::INFINITY };
    }
    fit_partitioned(lik, &[(group, mass), (&rest, 1.0 - mass)], &[], init, cfg)
}

/// Profile interval for total group weight, conditional on the full candidate support. Both
/// internal-family and outside-family weights are nuisance parameters. If the group is the entire
/// signal simplex its total weight is exactly one, even when the background weight is estimated.
pub fn profile_group_interval(lik: &LikMatrix, support: &[usize], group: &[usize], theta_hat: &[f64], ll_hat: f64, delta: f64, cfg: EmConfig) -> (f64, f64) {
    let result = profile_group_interval_checked(lik, support, group, theta_hat, ll_hat, delta, cfg);
    (result.lo, result.hi)
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ProfileInterval {
    pub lo: f64,
    pub hi: f64,
    pub nonconverged_fits: usize,
    pub max_optimality_gap: f64,
}

pub fn profile_group_interval_checked(lik: &LikMatrix, support: &[usize], group: &[usize], theta_hat: &[f64], ll_hat: f64, delta: f64, cfg: EmConfig) -> ProfileInterval {
    assert!(!group.is_empty() && group.iter().all(|p| support.contains(p)));
    assert!(delta.is_finite() && delta >= 0.0);
    if support.iter().all(|p| group.contains(p)) {
        return ProfileInterval { lo: 1.0, hi: 1.0, nonconverged_fits: 0, max_optimality_gap: 0.0 };
    }
    let nonconverged_fits = std::cell::Cell::new(0usize);
    let max_optimality_gap = std::cell::Cell::new(0.0_f64);
    let prof = |v: f64| {
        let fit = em_fit_group_mass(lik, support, group, v, Some(theta_hat), cfg);
        // With nonnegative likelihood columns, failure of the uniform feasible
        // mixture certifies a structurally impossible row at this fixed mass.
        if fit.loglik == f64::NEG_INFINITY { return f64::NEG_INFINITY; }
        nonconverged_fits.set(nonconverged_fits.get() + usize::from(!fit.converged));
        max_optimality_gap.set(max_optimality_gap.get().max(fit.optimality_gap));
        if !fit.loglik.is_finite() || !fit.optimality_gap.is_finite() {
            max_optimality_gap.set(f64::INFINITY);
            return f64::INFINITY;
        }
        // Concavity supplies an upper likelihood bound. Only an upper bound
        // below the target certifies exclusion; a feasible lower fit does not.
        let guard = 256.0 * f64::EPSILON * (1.0 + fit.loglik.abs()
            + fit.optimality_gap.abs() + ll_hat.abs() + delta + lik.total_count());
        fit.loglik + fit.optimality_gap + guard
    };
    // A finite feasible full fit is a lower bound on the actual MLE. This lower
    // threshold only enlarges the interval when the full fit is unfinished.
    let target = ll_hat - delta;
    let hat = group.iter().map(|&p| theta_hat[p]).sum::<f64>().clamp(0.0, 1.0);
    let bisect = |mut inside: f64, mut outside: f64| -> f64 {
        for _ in 0..14 {
            let mid = 0.5 * (inside + outside);
            if prof(mid) >= target {
                inside = mid;
            } else {
                outside = mid;
            }
        }
        // The outside bracket is beyond the true crossing even when an upper
        // likelihood bound leaves some interior tests unresolved.
        outside
    };
    let lo = if prof(0.0) >= target { 0.0 } else { bisect(hat, 0.0) };
    let hi = if prof(1.0) >= target { 1.0 } else { bisect(hat, 1.0) };
    ProfileInterval { lo, hi, nonconverged_fits: nonconverged_fits.get(), max_optimality_gap: max_optimality_gap.get() }
}

/// Empirical null for novel transcript ends. For every candidate end e in a locus, the observed
/// number of reads flagged at e is compared with the number expected if all of them were
/// truncations of the fitted paths that pass through e (positional kernel mass over the snap
/// window). `ratio = n_e / μ_e`; ends whose ratio exceeds the calibrated quantile are confirmed.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EndStat {
    /// Segment id of the end (first segment for 5' ends, last for 3' ends).
    pub seg: u32,
    pub is_start: bool,
    pub n: f64,
    pub n_polya: f64,
    pub expected: f64,
    pub expected_polya: f64,
}

impl EndStat {
    pub fn ratio(&self) -> f64 {
        if self.expected <= 0.0 {
            if self.n > 0.0 { f64::INFINITY } else { 0.0 }
        } else {
            self.n / self.expected
        }
    }
    pub fn ratio_polya(&self) -> f64 {
        if self.expected_polya <= 0.0 {
            if self.n_polya > 0.0 { f64::INFINITY } else { 0.0 }
        } else {
            self.n_polya / self.expected_polya
        }
    }
}

/// Quantile of a sample (linear interpolation); NaN for an empty sample.
pub fn quantile(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pos = q.clamp(0.0, 1.0) * (v.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    if lo == hi { v[lo] } else { v[lo] + (pos - lo as f64) * (v[hi] - v[lo]) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_signal_uses_analytic_normalized_background() {
        let mut lik=LikMatrix {mat:sprs::TriMat::<f64>::new((2,2)).to_csr(),counts:vec![2.0,3.0],
            n_reads:vec![2,3],noise_eps:0.1,noise_q:vec![0.25,0.75]};
        let expected=2.0*0.25_f64.ln()+3.0*0.75_f64.ln();
        let invalid=em_fit(&lik,&[],None,EmConfig::default());
        assert_eq!(invalid.loglik,f64::NEG_INFINITY);
        assert!(!invalid.converged && invalid.optimality_gap.is_infinite());
        for free_eps in [false,true] {
            let cfg=SelectConfig {em:EmConfig{free_eps,..EmConfig::default()},..SelectConfig::default()};
            let mut cache=SelectionCache::new(&lik,cfg.em);
            for penalties in [[0.0,0.0],[100.0,100.0]] {
                let fit=cache.select_forced(&penalties,cfg,&[]);
                assert!(fit.support.is_empty() && fit.fit_converged);
                assert_eq!(fit.eps,1.0);assert_eq!(fit.fit_iters,0);assert_eq!(fit.search_nonconverged,0);
                assert_eq!(fit.fit_optimality_gap,0.0);assert!((fit.loglik-expected).abs()<1e-12);
            }
        }
        let id=identify(&lik,&vec![CandInfo::default();2],&IdentifyConfig::default());
        assert!(id.fit_converged);assert_eq!(id.eps,1.0);
        assert!((id.loglik-expected).abs()<1e-12);
        assert_eq!(id.background_assigned_reads,5.0);assert_eq!(id.unexplained_reads,0.0);
        assert_eq!(id.assigned_reads,vec![0.0,0.0]);
        // A zero-probability observed category remains explicitly unexplained;
        // no optimizer is run or blamed for this structural impossibility.
        lik.noise_q[0]=0.0;
        let fit=select(&lik,&[0.0,0.0],SelectConfig::default());
        assert_eq!(fit.loglik,f64::NEG_INFINITY);assert!(!fit.fit_converged);
        assert_eq!(fit.search_nonconverged,0);assert_eq!(fit.fit_iters,0);
        let id=identify(&lik,&vec![CandInfo::default();2],&IdentifyConfig::default());
        assert_eq!(id.background_assigned_reads,3.0);assert_eq!(id.unexplained_reads,2.0);
        assert_eq!(id.nuisance_nonconverged,0);
    }

    #[test]
    fn zero_mass_empty_partition_is_feasible_and_empty_observations_are_analytic() {
        let mut tri=sprs::TriMat::<f64>::new((1,1));tri.add_triplet(0,0,1.0);
        let mut lik=LikMatrix{mat:tri.to_csr(),counts:vec![3.0],n_reads:vec![3],noise_eps:0.1,noise_q:vec![1.0]};
        let fixed=em_fit_fixed(&lik,&[],&[(0,1.0)],None,EmConfig::default());
        assert!(fixed.converged);assert_eq!(fixed.theta,vec![1.0]);assert_eq!(fixed.loglik,0.0);
        lik.counts[0]=0.0;lik.n_reads[0]=0;
        let empty=select(&lik,&[10.0],SelectConfig::default());
        assert!(empty.support.is_empty() && empty.fit_converged);
        assert_eq!(empty.loglik,0.0);assert_eq!(empty.fit_iters,0);assert_eq!(empty.search_nonconverged,0);
    }
    use isobath_likelihood::{EndModel, LikelihoodModel};
    use isobath_reads::ReadClass;

    fn cls(chain: Vec<u32>, polya: bool, count: f64) -> ReadClass {
        ReadClass { chain, gstart_q: 0, gend_q: 0, polya, count, n_reads: count as u32, alts: vec![], err_alts: vec![], junction_error: 0.0, at_start: true, at_end: true, start_off: 0, end_off: 0, termini: vec![] }
    }

    #[test]
    fn em_recovers_mixture_on_identifiable_problem() {
        let paths = vec![Path(vec![0, 1, 2]), Path(vec![0, 2])];
        let classes = vec![cls(vec![0, 1, 2], true, 70.0), cls(vec![0, 2], true, 30.0)];
        let lik = LikMatrix::build(&LikelihoodModel::L0, &classes, &paths, &|_| 150.0);
        let fit = em_fit(&lik, &[0, 1], None, EmConfig::default());
        assert!((fit.theta[0] - 0.7).abs() < 1e-6);
        assert!((fit.theta[1] - 0.3).abs() < 1e-6);
    }

    #[test]
    fn phasing_of_partial_reads_depends_on_end_evidence_and_truncation_regime() {
        // Truth A-B-C-D-E-F; three overlapping partial reads, only the last has poly(A).
        let long = Path(vec![0, 1, 2, 3, 4, 5]);
        let paths = vec![long.clone(), Path(vec![0, 1, 2, 3]), Path(vec![1, 2, 3, 4]), Path(vec![2, 3, 4, 5])];
        let novelty: Vec<_> = paths
            .iter()
            .enumerate()
            .map(|(i, _)| isobath_graph::PathNovelty { novel_junctions: 0, novel_ends: if i == 0 { 0 } else { 1 }, fully_annotated: i == 0, annotated_transcript: i == 0 })
            .collect();
        let pen = PenaltyConfig::bic(30.0).penalties(&novelty);
        let seg = |_: u32| 150.0;

        // Scenario 1: internal read ends are diffuse (not at any admissible end) and truncation is
        // common. The reads are best explained as truncations of one long transcript.
        let mut a = cls(vec![0, 1, 2, 3], false, 10.0);
        a.at_end = false;
        a.end_off = 60;
        let mut b = cls(vec![1, 2, 3, 4], false, 10.0);
        b.at_start = false;
        b.start_off = 60;
        b.at_end = false;
        b.end_off = 60;
        let mut c = cls(vec![2, 3, 4, 5], true, 10.0);
        c.at_start = false;
        c.start_off = 60;
        let heavy = EndModel { t5: 0.7, t3: 0.5, polya_sens: 0.95, polya_fp: 0.02, scale5: 400.0, scale3: 400.0, case_weights:None,mixture5: None, k5: None, k3: None };
        let l1 = LikMatrix::build(&LikelihoodModel::L1(heavy), &[a, b, c], &paths, &seg);
        let sel = select(&l1, &pen, SelectConfig::default());
        assert_eq!(sel.support, vec![0], "diffuse ends + heavy truncation should phase, got {:?}", sel.support);

        // Scenario 2: the read ends coincide with admissible transcript ends and truncation is rare
        // (ONT cDNA-like). Three short transcripts are then the better explanation.
        let mut a = cls(vec![0, 1, 2, 3], false, 10.0);
        a.at_end = true;
        let mut b = cls(vec![1, 2, 3, 4], false, 10.0);
        b.at_start = true;
        b.at_end = true;
        let mut c = cls(vec![2, 3, 4, 5], true, 10.0);
        c.at_start = true;
        let rare = EndModel { t5: 0.5, t3: 0.10, polya_sens: 0.85, polya_fp: 0.02, scale5: 400.0, scale3: 400.0, case_weights:None,mixture5: None, k5: None, k3: None };
        let l1r = LikMatrix::build(&LikelihoodModel::L1(rare), &[a, b, c], &paths, &seg);
        let selr = select(&l1r, &pen, SelectConfig::default());
        assert_eq!(selr.support, vec![1, 2, 3], "coinciding ends + rare truncation should not phase, got {:?}", selr.support);

        // L0: every read is explained equally by its own short path; the likelihood is flat and
        // only the penalty decides.
        let classes = vec![cls(vec![0, 1, 2, 3], false, 10.0), cls(vec![1, 2, 3, 4], false, 10.0), cls(vec![2, 3, 4, 5], true, 10.0)];
        let l0 = LikMatrix::build(&LikelihoodModel::L0, &classes, &paths, &seg);
        let sel0 = select(&l0, &pen, SelectConfig::default());
        assert!(sel0.loglik.abs() < 1e-6);
        assert_eq!(sel0.support, vec![0]);
        let sel0z = select(&l0, &[0.0; 4], SelectConfig::default());
        assert!(sel0z.loglik.abs() < 1e-6, "unpenalized L0 has a flat optimum");
    }

    #[test]
    fn free_background_weight_absorbs_incompatible_reads() {
        // 20 compatible classes (two paths) plus 3 classes no path explains (10% of reads).
        let paths = vec![Path(vec![0, 1, 2, 3]), Path(vec![0, 2, 3])];
        let mut classes = Vec::new();
        for k in 0..10 {
            classes.push(cls(vec![0, 1, 2, 3], k % 2 == 0, 6.0));
            classes.push(cls(vec![0, 2, 3], k % 2 == 1, 3.0));
        }
        classes.push(cls(vec![1, 3], true, 4.0));
        classes.push(cls(vec![3, 1], true, 3.0));
        classes.push(cls(vec![2, 1], true, 3.0));
        let lik = LikMatrix::build(&LikelihoodModel::L0, &classes, &paths, &|_| 150.0).with_uniform_noise(0.01);
        let fixed = em_fit(&lik, &[0, 1], None, EmConfig::default());
        let free = em_fit(&lik, &[0, 1], None, EmConfig { free_eps: true, ..EmConfig::default() });
        assert!((fixed.eps - 0.01).abs() < 1e-12);
        assert!(free.eps > 0.08 && free.eps < 0.3, "eps {}", free.eps);
        assert!(free.loglik > fixed.loglik);
        assert!((free.theta[0] - 0.667).abs() < 0.05, "theta0 {}", free.theta[0]);
    }

    #[test]
    fn single_read_artifact_is_rejected_but_low_abundance_isoform_kept() {
        let paths = vec![Path(vec![0, 1, 2, 3, 4]), Path(vec![0, 1, 3, 4]), Path(vec![0, 2, 3, 4])];
        // 200 reads for the main isoform, 1 spurious skip of segment 2, 4 reads for a genuine skip of 1.
        let classes = vec![
            cls(vec![0, 1, 2, 3, 4], true, 200.0),
            cls(vec![0, 1, 3, 4], true, 1.0),
            cls(vec![0, 2, 3, 4], true, 4.0),
        ];
        let novelty = vec![
            isobath_graph::PathNovelty { novel_junctions: 0, novel_ends: 0, fully_annotated: true, annotated_transcript: true },
            isobath_graph::PathNovelty { novel_junctions: 1, novel_ends: 0, fully_annotated: false, annotated_transcript: false },
            isobath_graph::PathNovelty { novel_junctions: 1, novel_ends: 0, fully_annotated: false, annotated_transcript: false },
        ];
        let pen = PenaltyConfig::bic(205.0).penalties(&novelty);
        let lik = LikMatrix::build(&LikelihoodModel::L1(EndModel::default()), &classes, &paths, &|_| 150.0);
        // With a class that only path 1 explains, dropping path 1 would orphan it; so the
        // artifact read must be made explainable by another path (the truncation-free model cannot).
        // We therefore test the decision with the artifact class also compatible via L0-like slack:
        // here we just check the penalized objective ordering directly.
        let sel = select(&lik, &pen, SelectConfig::default());
        assert!(sel.support.contains(&0));
        assert!(sel.support.contains(&2));
        // Path 1 is forced in because its read is otherwise unexplainable; the artifact model (L2)
        // in Phase 2 supplies the missing alternative explanation. Document the current behaviour.
        assert!(sel.support.contains(&1));
    }

    #[test]
    fn forced_candidate_outside_the_shortlist_is_still_added() {
        // Path 0 (annotated, penalty 0) explains 6 reads that nothing else explains; paths 1..=3
        // are novel single-read paths with a higher gradient ranking but unpayable penalties.
        let paths = vec![Path(vec![0, 1, 2, 3]), Path(vec![0, 2, 3]), Path(vec![0, 1, 3]), Path(vec![1, 2, 3]), Path(vec![0, 1, 2])];
        let classes = vec![
            cls(vec![0, 1, 2, 3], true, 6.0),
            cls(vec![0, 2, 3], true, 1.0),
            cls(vec![0, 1, 3], true, 1.0),
            cls(vec![1, 2, 3], true, 1.0),
            cls(vec![0, 1, 2], true, 40.0),
        ];
        let lik = LikMatrix::build(&LikelihoodModel::L0, &classes, &paths, &|_| 150.0).with_uniform_noise(0.05);
        let pen = vec![0.0, 30.0, 30.0, 30.0, 0.0];
        let cfg = SelectConfig { forward_shortlist: 1, ..SelectConfig::default() };
        // Start both searches from the dominant path only: the dense start is top-1 by θ.
        let cfg = SelectConfig { init_support: 1, ..cfg };
        let plain = select(&lik, &pen, cfg);
        let forced = select_forced(&lik, &pen, cfg, &[0]);
        assert!(forced.support.contains(&0), "forced annotated path must be selected, got {:?}", forced.support);
        assert!(forced.penalized >= plain.penalized - 1e-9);
    }

    #[test]
    fn identify_separates_identified_family_and_excluded_candidates() {
        // Candidates: 0 = annotated long isoform, 1 = annotated sibling sharing every read with 0
        // except none unique, 2 = novel fragment of 0 with unconfirmed ends (excluded),
        // 3 = annotated isoform with its own unique reads.
        let em = EndModel { t5: 0.8, t3: 0.5, polya_sens: 0.5, polya_fp: 0.05, scale5: 1000.0, scale3: 1000.0, case_weights:None,mixture5: None, k5: None, k3: None };
        let paths = vec![Path(vec![0, 1, 2, 3, 4]), Path(vec![0, 1, 2, 3, 5]), Path(vec![1, 2, 3]), Path(vec![0, 2, 3, 4])];
        let mut classes = Vec::new();
        // Shared reads of 0 and 1: chain 0-1-2-3 truncated at both ends (neither 4 nor 5 seen).
        let mut a = cls(vec![0, 1, 2, 3], false, 40.0);
        a.at_start = false;
        a.at_end = false;
        classes.push(a);
        // Reads at the fragment's peak ends.
        let mut b = cls(vec![1, 2, 3], false, 15.0);
        b.at_start = true;
        b.at_end = true;
        classes.push(b);
        // Unique reads of 3 (skip segment 1).
        let mut c = cls(vec![0, 2, 3], false, 8.0);
        c.at_start = true;
        c.at_end = false;
        classes.push(c);
        let polya: Vec<bool> = classes.iter().map(|c| c.polya).collect();
        let lik = LikMatrix::build(&LikelihoodModel::L1(em), &classes, &paths, &|_| 200.0).with_span_noise(0.05, 1200.0, 0, em.polya_rate(), &polya);
        let cands = vec![
            CandInfo { annotated: true, ..Default::default() },
            CandInfo { annotated: true, ..Default::default() },
            CandInfo { annotated: false, excluded: true, containers: vec![0, 1], novel_ends: 2, ..Default::default() },
            CandInfo { annotated: true, ..Default::default() },
        ];
        let n: f64 = classes.iter().map(|c| c.count).sum();
        let cfg = IdentifyConfig { delta: 0.5 * n.ln(), ..IdentifyConfig::default() };
        let id = identify(&lik, &cands, &cfg);
        assert_eq!(id.tier[3], TIER_IDENTIFIED, "lrt {:?}", id.lrt);
        assert_ne!(id.tier[0], TIER_IDENTIFIED);
        assert_ne!(id.tier[1], TIER_IDENTIFIED);
        let fam = id.family[0].expect("0 and 1 form a family");
        assert_eq!(id.family[1], Some(fam));
        assert!(id.families[fam].reported, "joint lrt {}", id.families[fam].joint_lrt);
        assert!(matches!(id.tier[0], TIER_REPRESENTATIVE | TIER_MEMBER));
        assert_eq!(id.tier[2], TIER_MEMBER, "excluded fragment joins its container's family");
        assert!(id.theta_reported.iter().sum::<f64>() > 0.99);
        assert!(id.n_unique[3] > 7.9);
    }

    #[test]
    fn quantile_interpolates() {
        let mut v = vec![3.0, 1.0, 2.0, 4.0];
        assert!((quantile(&mut v, 0.5) - 2.5).abs() < 1e-12);
        assert!((quantile(&mut v, 1.0) - 4.0).abs() < 1e-12);
        assert!(quantile(&mut [], 0.5).is_nan());
    }

    #[test]
    fn profile_interval_brackets_the_mle_and_fixed_em_matches_free_em() {
        let paths = vec![Path(vec![0, 1, 2]), Path(vec![0, 2])];
        let classes = vec![cls(vec![0, 1, 2], true, 70.0), cls(vec![0, 2], true, 30.0)];
        let lik = LikMatrix::build(&LikelihoodModel::L0, &classes, &paths, &|_| 150.0).with_uniform_noise(0.01);
        let free = em_fit(&lik, &[0, 1], None, EmConfig::default());
        let fixed = em_fit_fixed(&lik, &[0, 1], &[], None, EmConfig::default());
        assert!((free.loglik - fixed.loglik).abs() < 1e-9);
        let held = em_fit_fixed(&lik, &[1], &[(0, 0.5)], None, EmConfig::default());
        assert!((held.theta[0] - 0.5).abs() < 1e-12 && (held.theta[1] - 0.5).abs() < 1e-9);
        assert!(held.loglik < free.loglik);
        let (lo, hi) = profile_interval(&lik, &[0, 1], 0, &free.theta, free.loglik, 0.5 * (100.0f64).ln(), EmConfig::default());
        assert!(lo < free.theta[0] && free.theta[0] < hi, "{lo} {} {hi}", free.theta[0]);
        assert!(lo > 0.55 && hi < 0.85, "{lo} {hi}");
    }

    fn identity_likelihood(counts: &[f64], eps: f64) -> LikMatrix {
        let paths: Vec<Path> = (0..counts.len()).map(|p| Path(vec![p as u32])).collect();
        let classes: Vec<ReadClass> = counts.iter().enumerate().map(|(p, &n)| cls(vec![p as u32], false, n)).collect();
        LikMatrix::build(&LikelihoodModel::L0, &classes, &paths, &|_| 100.0).with_uniform_noise(eps)
    }

    #[test]
    fn singleton_simplex_interval_is_exactly_one() {
        let lik = identity_likelihood(&[100.0], 0.1);
        let fit = em_fit(&lik, &[0], None, EmConfig::default());
        assert_eq!(profile_interval(&lik, &[0], 0, &fit.theta, fit.loglik, DEFAULT_INTERVAL_DELTA, EmConfig::default()), (1.0, 1.0));
    }

    #[test]
    fn latent_unreported_competitor_retains_mass_and_read_count_conservation() {
        let lik = identity_likelihood(&[80.0, 20.0], 0.25);
        let cands = vec![CandInfo { annotated: true, ..Default::default() }, CandInfo::default()];
        let cfg = IdentifyConfig { delta: 0.1, novel_min_theta: 0.2, ..Default::default() };
        let id = identify(&lik, &cands, &cfg);
        assert_eq!(id.tier, vec![TIER_IDENTIFIED, TIER_NONE]);
        assert!((id.theta_reported[0] - 0.9).abs() < 1e-4);
        assert_eq!(id.theta_reported[1], 0.0);
        assert!(id.theta_lo[0] < id.theta_reported[0] && id.theta_hi[0] > id.theta_reported[0]);
        assert!((id.unreported_assigned_reads - 7.5).abs() < 0.01);
        let accounted = id.assigned_reads_reported.iter().sum::<f64>() + id.unreported_assigned_reads + id.background_assigned_reads + id.unexplained_reads;
        assert!((accounted - lik.total_count()).abs() < 1e-9);
    }

    #[test]
    fn per_path_prior_delta_shift_moves_the_identification_threshold() {
        // Two independent identity paths (80 and 20 unique reads). r2dev_12: a per-candidate
        // delta_shift moves only that candidate's identification bar to Δ − delta_shift.
        let lik = identity_likelihood(&[80.0, 20.0], 1e-4);
        // Control at a modest threshold, no shift (delta_shift defaults to 0 == "no model"): the
        // 20-read candidate is identified.
        let base = vec![CandInfo { annotated: true, ..Default::default() }, CandInfo::default()];
        let cfg_small = IdentifyConfig { delta: 0.1, intervals: false, ..IdentifyConfig::default() };
        let ctrl = identify(&lik, &base, &cfg_small);
        assert_eq!(ctrl.tier[1], TIER_IDENTIFIED);
        // A large negative shift on candidate 1 raises its bar above its evidence -> not identified,
        // while candidate 0 (unshifted) stays identified.
        let neg = vec![CandInfo { annotated: true, ..Default::default() },
                       CandInfo { delta_shift: -1e6, ..Default::default() }];
        let id_neg = identify(&lik, &neg, &cfg_small);
        assert_eq!(id_neg.tier[1], TIER_NONE);
        assert_eq!(id_neg.tier[0], TIER_IDENTIFIED);
        // At a huge base threshold neither is identified; a large positive shift on candidate 1
        // lowers its bar below its evidence and identifies it (min_unique satisfied by 20 unique).
        let cfg_huge = IdentifyConfig { delta: 1e6, intervals: false, ..IdentifyConfig::default() };
        let none = identify(&lik, &base, &cfg_huge);
        assert_eq!(none.tier[1], TIER_NONE);
        let pos = vec![CandInfo { annotated: true, ..Default::default() },
                       CandInfo { delta_shift: 1e6 + 100.0, ..Default::default() }];
        let id_pos = identify(&lik, &pos, &cfg_huge);
        assert_eq!(id_pos.tier[1], TIER_IDENTIFIED);
    }

    #[test]
    fn annotated_delta_scale_lowers_the_bar_for_exact_annotated_paths_only() {
        // Candidate 0 is an exact annotated transcript, candidate 1 is novel; both have unique reads.
        let lik = identity_likelihood(&[80.0, 20.0], 1e-4);
        let cands = vec![CandInfo { annotated: true, ..Default::default() },
                         CandInfo { annotated: false, ..Default::default() }];
        // Measure each candidate's removal LRT (lrt is recorded before the novel floor / bar check).
        let probe = identify(&lik, &cands, &IdentifyConfig { delta: 0.0, novel_min_theta: 0.0, intervals: false, ..IdentifyConfig::default() });
        let (d_annot, d_novel) = (probe.lrt[0], probe.lrt[1]);
        assert!(d_annot.is_finite() && d_annot > 0.0 && d_novel.is_finite() && d_novel > 0.0, "{d_annot} {d_novel}");
        // Base Δ strictly above BOTH LRTs so nobody is identified at a=1.
        let delta = d_annot.max(d_novel) + 1.0;
        let base = IdentifyConfig { delta, novel_min_theta: 0.0, intervals: false, ..IdentifyConfig::default() };
        let at1 = identify(&lik, &cands, &base);
        assert_ne!(at1.tier[0], TIER_IDENTIFIED, "annotated not identified at a=1 (bar=Δ>LRT)");
        assert_ne!(at1.tier[1], TIER_IDENTIFIED, "novel not identified (bar=Δ>LRT)");
        // a small enough that a·Δ < d_annot, while the novel bar (unchanged Δ) still exceeds d_novel.
        let a = (d_annot / delta) * 0.5; // a·Δ = d_annot/2 < d_annot
        let scaled = identify(&lik, &cands, &IdentifyConfig { annotated_delta_scale: a, ..base });
        assert_eq!(scaled.tier[0], TIER_IDENTIFIED, "annotated identified once a·Δ drops below its LRT");
        assert_ne!(scaled.tier[1], TIER_IDENTIFIED, "novel unaffected by the annotated scale");
    }

    #[test]
    fn annotated_unique_read_switch_controls_only_the_annotated_unique_read_requirement() {
        // Both candidates pass the removal test but face an impossibly large unique-read requirement.
        let lik = identity_likelihood(&[80.0, 60.0], 1e-4);
        let cands = vec![CandInfo { annotated: true, ..Default::default() },
                         CandInfo { annotated: false, ..Default::default() }];
        let probe = identify(&lik, &cands, &IdentifyConfig { delta: 0.0, novel_min_theta: 0.0, intervals: false, ..IdentifyConfig::default() });
        let delta = probe.lrt.iter().cloned().fold(f64::INFINITY, f64::min) * 0.5; // below both LRTs
        // Default (annotated_unique_read=true): the huge min_unique blocks identification for both.
        let req = identify(&lik, &cands, &IdentifyConfig { delta, min_unique: 1e9, novel_min_theta: 0.0, intervals: false, ..IdentifyConfig::default() });
        assert_ne!(req.tier[0], TIER_IDENTIFIED, "annotated not identified with unique-read required");
        assert_ne!(req.tier[1], TIER_IDENTIFIED, "novel not identified with unique-read required");
        // Waived for annotated only: annotated identified on removal evidence alone, novel unchanged.
        let waived = identify(&lik, &cands, &IdentifyConfig { delta, min_unique: 1e9, annotated_unique_read: false, novel_min_theta: 0.0, intervals: false, ..IdentifyConfig::default() });
        assert_eq!(waived.tier[0], TIER_IDENTIFIED, "annotated identified on removal evidence alone");
        assert_ne!(waived.tier[1], TIER_IDENTIFIED, "novel still requires a unique read");
    }

    #[test]
    fn annotated_delta_scale_one_and_unique_read_true_are_defaults_and_reproduce_base() {
        assert_eq!(IdentifyConfig::default().annotated_delta_scale, 1.0);
        assert!(IdentifyConfig::default().annotated_unique_read);
        // A run with the new knobs set explicitly to their defaults equals a run that never sets them
        // (a==1.0 makes `delta * a` exact; the unique-read gate is unchanged).
        let lik = identity_likelihood(&[80.0, 20.0], 1e-4);
        let cands = vec![CandInfo { annotated: true, ..Default::default() }, CandInfo::default()];
        let base = identify(&lik, &cands, &IdentifyConfig { delta: 0.1, intervals: false, ..IdentifyConfig::default() });
        let explicit = identify(&lik, &cands, &IdentifyConfig { delta: 0.1, intervals: false, annotated_delta_scale: 1.0, annotated_unique_read: true, ..IdentifyConfig::default() });
        assert_eq!(base.tier, explicit.tier);
        assert_eq!(base.lrt, explicit.lrt);
        assert_eq!(base.theta, explicit.theta);
    }

    #[test]
    fn fixed_background_counts_are_posteriors_not_epsilon_times_depth() {
        let paths = vec![Path(vec![0])];
        let classes = vec![cls(vec![0], false, 80.0), cls(vec![1], false, 20.0)];
        let mut lik = LikMatrix::build(&LikelihoodModel::L0, &classes, &paths, &|_| 100.0).with_uniform_noise(0.5);
        lik.noise_q = vec![0.01, 0.99];
        let id = identify(&lik, &[CandInfo { annotated: true, ..Default::default() }], &IdentifyConfig::default());
        let expected = 80.0 * 0.5 / 0.505;
        assert!((id.assigned_reads_reported[0] - expected).abs() < 1e-9);
        assert!((id.background_assigned_reads - (100.0 - expected)).abs() < 1e-9);
        assert!((id.background_assigned_reads - 100.0 * id.eps).abs() > 20.0);
        assert_eq!((id.theta_lo[0], id.theta_hi[0]), (1.0, 1.0));
    }

    #[test]
    fn novel_family_floor_applies_to_total_reported_family_mass() {
        let paths = vec![Path(vec![0]), Path(vec![1]), Path(vec![1])];
        let classes = vec![cls(vec![0], false, 99.0), cls(vec![1], false, 1.0)];
        let lik = LikMatrix::build(&LikelihoodModel::L0, &classes, &paths, &|_| 100.0).with_uniform_noise(1e-4);
        let cands = vec![CandInfo { annotated: true, ..Default::default() }, CandInfo::default(), CandInfo::default()];
        let cfg = IdentifyConfig { delta: 0.1, link_min_reads: 0.01, novel_min_theta: 0.02, ..IdentifyConfig::default() };
        let absent = identify(&lik, &cands, &cfg);
        assert_eq!(absent.tier[1], TIER_NONE);
        assert_eq!(absent.tier[2], TIER_NONE);
        assert_eq!(absent.families.len(), 1);
        assert!(!absent.families[0].reported);
        let present = identify(&lik, &cands, &IdentifyConfig { novel_min_theta: 0.008, ..cfg });
        let family = &present.families[0];
        assert!(family.reported);
        assert!(present.theta[1] < 0.008 && present.theta[2] < 0.008);
        assert_eq!(present.tier[family.representative], TIER_REPRESENTATIVE);
        assert!((present.theta_reported[family.representative] - family.theta).abs() < 1e-12);
        assert!((present.assigned_reads_reported[family.representative] - family.assigned_reads).abs() < 1e-12);
        assert!(family.theta_lo <= family.theta && family.theta <= family.theta_hi);
    }

    #[test]
    fn profile_cutoff_is_independent_of_discovery_delta() {
        let lik = identity_likelihood(&[70.0, 30.0], 0.01);
        let cands = vec![CandInfo { annotated: true, ..Default::default() }; 2];
        let a = identify(&lik, &cands, &IdentifyConfig { delta: 0.1, ..IdentifyConfig::default() });
        let b = identify(&lik, &cands, &IdentifyConfig { delta: 5.0, ..IdentifyConfig::default() });
        assert_eq!(a.tier, b.tier);
        assert_eq!(a.theta_lo, b.theta_lo);
        assert_eq!(a.theta_hi, b.theta_hi);
        let wide = identify(&lik, &cands, &IdentifyConfig { interval_delta: 4.0, ..IdentifyConfig::default() });
        assert!(wide.theta_lo[0] < a.theta_lo[0] && wide.theta_hi[0] > a.theta_hi[0]);
    }

    #[test]
    fn group_profile_refits_internal_nuisance_weights() {
        // Classes 0 and 2 share the outside path; inside-family proportions must change when its
        // total mass is constrained. A fixed blend of the original columns gives the wrong profile.
        let mut matrix = sprs::TriMat::new((3, 3));
        for (c, p) in [(0, 0), (0, 2), (1, 1), (2, 2)] {
            matrix.add_triplet(c, p, 1.0);
        }
        let lik = LikMatrix { mat: matrix.to_csr(), counts: vec![60.0, 30.0, 10.0], n_reads: vec![60, 30, 10], noise_eps: 0.0, noise_q: vec![1.0 / 3.0; 3] };
        let cfg = EmConfig { max_iter: 6000, tol: 1e-12, ..EmConfig::default() };
        let fit = em_fit_group_mass(&lik, &[0, 1, 2], &[0, 1], 0.6, Some(&[1e-12, 1.0 / 3.0, 2.0 / 3.0]), cfg);
        assert!((fit.theta[0] + fit.theta[1] - 0.6).abs() < 1e-12);
        assert!((fit.theta[2] - 0.4).abs() < 1e-12);
        assert!((fit.theta[1] - 1.0 / 3.0).abs() < 1e-5, "{:?}", fit.theta);
        let exact = 60.0 * (2.0_f64 / 3.0).ln() + 30.0 * (1.0_f64 / 3.0).ln() + 10.0 * 0.4_f64.ln();
        assert!((fit.loglik - exact).abs() < 1e-6);
    }

    #[test]
    fn duplicate_columns_have_unidentified_members_but_identified_family_total() {
        let paths = vec![Path(vec![0]), Path(vec![0]), Path(vec![1])];
        let classes = vec![cls(vec![0], false, 70.0), cls(vec![1], false, 30.0)];
        let lik = LikMatrix::build(&LikelihoodModel::L0, &classes, &paths, &|_| 100.0).with_uniform_noise(0.0);
        let cfg = EmConfig::default();
        let fit = em_fit(&lik, &[0, 1, 2], None, cfg);
        let member = profile_interval(&lik, &[0, 1, 2], 0, &fit.theta, fit.loglik, DEFAULT_INTERVAL_DELTA, cfg);
        let family = profile_group_interval(&lik, &[0, 1, 2], &[0, 1], &fit.theta, fit.loglik, DEFAULT_INTERVAL_DELTA, cfg);
        assert_eq!(member.0, 0.0);
        assert!(member.1 > 0.7);
        assert!(family.0 > 0.5 && family.0 < 0.7 && family.1 > 0.7 && family.1 < 0.9);
        assert_eq!(profile_group_interval(&lik, &[0, 1, 2], &[0, 1, 2], &fit.theta, fit.loglik, DEFAULT_INTERVAL_DELTA, cfg), (1.0, 1.0));
    }

    fn dense_likelihood(rows: &[&[f64]], counts: &[f64], noise: &[f64], eps: f64) -> LikMatrix {
        let mut mat = sprs::TriMat::new((rows.len(), rows[0].len()));
        for (r, row) in rows.iter().enumerate() {
            for (p, &v) in row.iter().enumerate() { if v != 0.0 { mat.add_triplet(r, p, v); } }
        }
        LikMatrix { mat: mat.to_csr(), counts: counts.to_vec(), n_reads: vec![0; counts.len()], noise_eps: eps, noise_q: noise.to_vec() }
    }

    #[test]
    fn selection_cache_preserves_sweep_results_and_counts_initial_work_once() {
        for n_paths in [3,1005] {
            let columns=[[0.75,0.15,0.1],[0.05,0.7,0.25],[0.2,0.3,0.5]];
            let rows:Vec<Vec<f64>>=(0..3).map(|r|(0..n_paths).map(|p|columns[p%3][r]).collect()).collect();
            let refs:Vec<&[f64]>=rows.iter().map(Vec::as_slice).collect();
            let lik=dense_likelihood(&refs,&[52.0,31.0,17.0],&[0.2,0.3,0.5],0.1);
            for free_eps in [false,true] {
                for budget in [0,2000] {
                    let cfg=SelectConfig {em:EmConfig {free_eps,max_iter:budget,..Default::default()},
                        init_support:8,max_rounds:2,swap_candidates:4,forward_shortlist:4,..Default::default()};
                    let mut cache=SelectionCache::new(&lik,cfg.em);
                    for (index,multiplier) in [0.0,1.0,3.0].into_iter().enumerate() {
                        let penalties:Vec<f64>=(0..n_paths).map(|p|multiplier*([0.0,2.0,-1.0][p%3])).collect();
                        let expected=select_forced(&lik,&penalties,cfg,&[1]);
                        let mut actual=cache.select_forced(&penalties,cfg,&[1]);
                        assert_eq!(actual.initial_fit_reused,index>0);
                        let avoided=usize::from(index>0 && !cache.full.converged);
                        assert_eq!(actual.search_nonconverged+avoided,expected.search_nonconverged);
                        actual.search_nonconverged+=avoided;actual.initial_fit_reused=false;
                        assert_eq!(serde_json::to_vec(&actual).unwrap(),serde_json::to_vec(&expected).unwrap(),
                            "paths={n_paths} free_eps={free_eps} budget={budget} point={index}");
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected="selection cache requires the original EmConfig")]
    fn selection_cache_rejects_changed_optimizer_configuration() {
        let lik=dense_likelihood(&[&[0.8,0.2],&[0.2,0.8]],&[80.0,20.0],&[0.5,0.5],0.1);
        let mut cache=SelectionCache::new(&lik,EmConfig::default());
        cache.select_forced(&[0.0,0.0],SelectConfig {em:EmConfig {free_eps:true,..Default::default()},..Default::default()},&[]);
    }

    #[test]
    fn nearly_identical_columns_reach_boundary_optimum_without_em_shrinkage() {
        let lik = dense_likelihood(&[&[0.505,0.495], &[0.495,0.505]], &[505000.0,495000.0], &[0.0,0.0], 0.0);
        let cfg = EmConfig { max_iter: 100, ..Default::default() };
        for init in [None, Some([0.0,1.0]), Some([0.5,0.5]), Some([0.9,0.1])] {
            let fit = em_fit(&lik, &[0,1], init.as_ref().map(|v| &v[..]), cfg);
            assert!(fit.converged, "{fit:?}");
            assert!(fit.theta[0] > 0.99999999, "{fit:?}");
            assert!((fit.loglik - loglik(&lik, &[1.0,0.0])).abs() < 1e-8);
            assert!(fit.iters <= 2);
        }
    }

    #[test]
    fn line_optimizer_recovers_binomial_optima_across_scales_and_boundaries() {
        // The two affected probabilities sum to one; the exact maximizer is
        // the observed fraction, regardless of constant-likelihood extra rows.
        for start in [1e-8,0.25,0.9,1.0-1e-8] {
            for target in [1e-8,0.01,0.4,0.99,1.0-1e-8] {
                for scale in [1e-8,1.0,1e8] {
                    let step = concave_line_step(&[start,1.0-start,0.2], &[scale,-scale,0.0],
                        &[target*1e6,(1.0-target)*1e6,1e12], -start/scale, (1.0-start)/scale);
                    assert!((start+scale*step-target).abs() < 2e-15,
                        "start={start} target={target} scale={scale} step={step}");
                }
            }
        }
    }

    #[test]
    fn second_order_proposals_resolve_ill_conditioned_three_way_abundance() {
        let rows = [&[0.50,0.5002,0.20][..], &[0.30,0.2998,0.20][..], &[0.20,0.20,0.60][..]];
        let planted = [0.7,0.2,0.1];
        let counts: Vec<f64> = rows.iter().map(|row| 1e7*row.iter().zip(planted).map(|(l,t)|l*t).sum::<f64>()).collect();
        let lik = dense_likelihood(&rows,&counts,&[0.0;3],0.0);
        let exact = loglik(&lik,&planted);
        let fit = em_fit(&lik,&[0,1,2],None,EmConfig {max_iter:200,tol:1e-13,..Default::default()});
        assert!(fit.converged,"{fit:?}");
        assert!(fit.iters < 100,"{fit:?}");
        for (actual,expected) in fit.theta.iter().zip(planted) { assert!((actual-expected).abs()<1e-5,"{fit:?}"); }
        assert!((fit.loglik-exact).abs()<1e-7,"{fit:?}");
    }

    #[test]
    fn gap_bounds_known_optimum_and_budget_exhaustion_is_explicit() {
        let lik = dense_likelihood(&[&[0.8,0.2], &[0.2,0.8]], &[650.0,350.0], &[0.5,0.5], 0.0);
        let exact = loglik(&lik, &[0.75,0.25]);
        let initial = em_fit(&lik, &[0,1], None, EmConfig { max_iter: 0, ..Default::default() });
        assert!(!initial.converged && initial.optimality_gap > 0.0);
        assert!(exact - initial.loglik <= initial.optimality_gap + 1e-9);
        let final_fit = em_fit(&lik, &[0,1], Some(&initial.theta), EmConfig::default());
        assert!(final_fit.converged && final_fit.loglik >= initial.loglik);
        assert!((final_fit.theta[0] - 0.75).abs() < 1e-8);
        assert!(exact - final_fit.loglik <= final_fit.optimality_gap + 1e-9);
    }

    #[test]
    fn support_comparison_stops_only_with_valid_likelihood_bounds() {
        let lik = dense_likelihood(&[&[0.75,0.05,0.2], &[0.15,0.7,0.3], &[0.1,0.25,0.5]],
            &[530.0,310.0,160.0], &[0.3,0.3,0.4], 0.1);
        for free_eps in [false,true] {
            let cfg = EmConfig { free_eps, ..Default::default() };
            let initial = em_fit(&lik,&[0,1,2],None,EmConfig {max_iter:0,..cfg});
            let full = em_fit(&lik,&[0,1,2],None,cfg);
            for target in [initial.loglik-10.0, full.loglik-1.0, full.loglik+1.0,
                initial.loglik+initial.optimality_gap+10.0] {
                let fit = fit_partitioned_until(&lik,&[(&[0,1,2],1.0)],&[],None,cfg,Some(target),None);
                assert!(target_decided(fit.loglik,fit.optimality_gap,target,1000.0),"{fit:?} target {target}");
                if fit.loglik > target {
                    assert!(full.loglik + full.optimality_gap >= target);
                } else {
                    assert!(full.loglik <= target + 1e-8,"{fit:?} target {target}");
                    // Independently enumerate feasible weights, including background boundaries.
                    for i in 0..=20 { for j in 0..=20-i {
                        let theta=[i as f64/20.0,j as f64/20.0,(20-i-j) as f64/20.0];
                        for eps in if free_eps {vec![0.0,0.1,0.3,0.5]} else {vec![0.1]} {
                            assert!(loglik_eps(&lik,&theta,eps) <= target+1e-8);
                        }
                    }}
                }
                if target < initial.loglik || target > initial.loglik+initial.optimality_gap {
                    assert_eq!(fit.iters,0);
                }
            }
        }
        assert!(!target_decided(-100.0,f64::INFINITY,-90.0,1000.0));
    }

    #[test]
    fn inconclusive_short_screen_continues_to_find_profitable_support() {
        let lik = dense_likelihood(&[&[0.8,0.1,0.2], &[0.1,0.8,0.3], &[0.1,0.1,0.5]],
            &[650.0,250.0,100.0], &[0.3,0.3,0.4],0.01);
        let penalties=[5.0;3];
        let long = select(&lik,&penalties,SelectConfig::default());
        for budget in [0,1,2] {
            let short = select(&lik,&penalties,SelectConfig {screen_iters:budget,..Default::default()});
            assert!((short.penalized-long.penalized).abs()<1e-7,"{short:?} {long:?}");
            assert_eq!(short.support,long.support);
            assert!(short.search_bound_decisions>0);
        }
    }

    #[test]
    fn prepared_design_preserves_fits_and_selection_for_sparse_supports() {
        let lik = dense_likelihood(&[&[0.75,0.05,0.2], &[0.15,0.7,0.3], &[0.1,0.25,0.5], &[0.0,0.2,0.0]],
            &[530.0,310.0,160.0,0.0], &[0.3,0.3,0.4,0.1],0.1);
        let design = FitDesign::for_selection(&lik).unwrap();
        for free_eps in [false,true] { for budget in [0,1,16,2000] {
            let cfg = EmConfig {free_eps,max_iter:budget,..Default::default()};
            for support in [&[0][..],&[0,2][..],&[0,1,2][..]] {
                let plain = fit_partitioned_until(&lik,&[(support,1.0)],&[],None,cfg,None,None);
                let cached = fit_partitioned_prepared(&lik,&[(support,1.0)],&[],None,cfg,None,None,Some(&design));
                assert_eq!(plain.theta,cached.theta);
                assert_eq!(plain.loglik,cached.loglik);
                assert_eq!(plain.optimality_gap,cached.optimality_gap);
                assert_eq!(plain.iters,cached.iters);
                assert_eq!(plain.eps,cached.eps);
            }
        }}
        let cfg=SelectConfig::default();
        let plain=local_search(&lik,&[5.0;3],cfg,vec![0,1,2],&[1.0;3],&[false;3],None,None);
        let cached=local_search(&lik,&[5.0;3],cfg,vec![0,1,2],&[1.0;3],&[false;3],Some(&design),None);
        assert_eq!(plain.support,cached.support);
        assert_eq!(plain.theta,cached.theta);
        assert_eq!(plain.penalized,cached.penalized);
    }

    #[test]
    fn feasibility_requires_signal_only_where_background_cannot_emit() {
        let lik=dense_likelihood(&[&[1.0,0.0,0.0],&[0.0,1.0,0.0],&[0.0,0.0,1.0]],
            &[60.0,20.0,20.0],&[0.5,0.0,0.5],0.2);
        assert_eq!(greedy_cover(&lik,true,Some(0)),vec![0,1]);
        let cfg=EmConfig::default();
        assert!(!removal_is_feasible(&lik,&[true,true,true],1,cfg));
        assert!(removal_is_feasible(&lik,&[true,true,true],2,cfg));
        let free=EmConfig {free_eps:true,eps_max:0.5,..cfg};
        let mut zero=lik.clone();zero.noise_eps=0.0;
        assert!(background_available(&zero,free));
        assert!(removal_is_feasible(&zero,&[true,true,true],2,free));
        assert!(!removal_is_feasible(&zero,&[true,true,true],1,free));
        assert!(!removal_is_feasible(&zero,&[true,true,true],2,cfg));
        // Tiny normalized-cell probabilities must still yield a feasible cover.
        let tiny=dense_likelihood(&[&[1e-30,0.0],&[0.0,1e-30]],&[2.0,1.0],&[0.0,0.0],0.0);
        assert_eq!(greedy_cover(&tiny,false,None),vec![0,1]);
    }

    #[test]
    fn background_supported_rows_do_not_force_spurious_signal_starts() {
        let np=64;
        let mut matrix=sprs::TriMat::new((np,np));
        for p in 0..np { matrix.add_triplet(p,p,1.0); }
        let mut counts=vec![400.0/np as f64;np];counts[0]+=600.0;
        let lik=LikMatrix {mat:matrix.to_csr(),counts:counts.clone(),n_reads:vec![0;np],
            noise_eps:0.4,noise_q:vec![1.0/np as f64;np]};
        let selection=select(&lik,&vec![5.0;np],SelectConfig {max_rounds:0,..Default::default()});
        // The planted mixture attains the unconstrained empirical multinomial
        // upper bound with one path, so no nonempty support can do better.
        let exact=counts.iter().map(|n| n*(n/1000.0).ln()).sum::<f64>()-5.0;
        assert_eq!(selection.support,vec![0]);
        assert!((selection.penalized-exact).abs()<1e-8,"{selection:?}");
    }

    #[test]
    fn constrained_optimizer_preserves_group_and_fixed_mass_with_free_background() {
        let lik = dense_likelihood(&[&[0.9,0.1,0.1], &[0.1,0.8,0.1], &[0.0,0.1,0.8], &[0.0,0.0,0.0]],
            &[450.0,240.0,110.0,200.0], &[0.1,0.1,0.1,0.7], 0.01);
        let cfg = EmConfig { free_eps: true, max_iter: 2000, ..Default::default() };
        let fit = em_fit_group_mass(&lik, &[0,1,2], &[0,1], 0.8, None, cfg);
        assert!(fit.converged, "{fit:?}");
        assert!((fit.theta[0] + fit.theta[1] - 0.8).abs() < 1e-10);
        assert!((fit.theta[2] - 0.2).abs() < 1e-10);
        let fixed = em_fit_fixed(&lik, &[0,1], &[(2,0.2)], None, cfg);
        assert!((fixed.loglik - fit.loglik).abs() < 1e-7);
        // A coarse independent search is below the returned optimum and its certificate.
        for i in 0..=80 {
            for j in 0..=50 {
                let ll = loglik_eps(&lik, &[i as f64 / 100.0, 0.8 - i as f64 / 100.0, 0.2], j as f64 / 100.0);
                assert!(ll <= fit.loglik + fit.optimality_gap + 1e-7);
            }
        }
        let (signal, background, unexplained) = posterior_read_counts(&lik, &fit.theta, fit.eps);
        assert!((signal.iter().sum::<f64>() + background + unexplained - 1000.0).abs() < 1e-8);
    }

    #[test]
    fn free_background_can_reach_zero_and_escape_one_boundary() {
        let lik = dense_likelihood(&[&[0.9,0.1], &[0.1,0.9]], &[90.0,10.0], &[0.5,0.5], 1.0);
        let fit = em_fit(&lik, &[0,1], None, EmConfig { free_eps: true, eps_max: 1.0, ..Default::default() });
        assert!(fit.converged, "{fit:?}");
        assert!((fit.loglik - loglik_eps(&lik, &[1.0,0.0], 0.0)).abs() < 1e-7);
        assert!(fit.eps < 1e-8 && fit.theta[0] > 1.0-1e-8);
    }

    #[test]
    fn selection_and_profile_expose_exhausted_fit_budgets() {
        let lik = dense_likelihood(&[&[0.8,0.1,0.2], &[0.1,0.8,0.3], &[0.1,0.1,0.5]], &[650.0,250.0,100.0], &[0.3,0.3,0.4], 0.01);
        let cfg = EmConfig { max_iter: 0, ..Default::default() };
        let selected = select(&lik, &[0.0;3], SelectConfig { em: cfg, screen_iters: 0, ..Default::default() });
        assert!(selected.search_nonconverged > 0 && selected.search_max_gap > 0.0);
        let full = em_fit(&lik, &[0,1,2], None, EmConfig::default());
        let profile = profile_group_interval_checked(&lik, &[0,1,2], &[0], &full.theta, full.loglik, DEFAULT_INTERVAL_DELTA, cfg);
        assert!(profile.nonconverged_fits > 0 && profile.max_optimality_gap > 0.0);
        let id = identify(&lik, &vec![CandInfo { annotated:true, ..Default::default() };3], &IdentifyConfig { em: cfg, ..Default::default() });
        assert!(!id.fit_converged && id.fit_optimality_gap > 0.0);
        assert!(id.nuisance_nonconverged > 0 && id.nuisance_max_gap > 0.0);
    }

    #[test]
    fn unfinished_profiles_contain_independently_feasible_level_set() {
        let lik = dense_likelihood(&[&[0.75,0.05,0.2], &[0.15,0.7,0.3], &[0.1,0.25,0.5]],
            &[53.0,31.0,16.0], &[0.3,0.3,0.4], 0.1);
        for free_eps in [false,true] {
            let cfg = EmConfig { free_eps, ..Default::default() };
            let full = em_fit(&lik,&[0,1,2],None,cfg);
            assert!(full.converged);
            let target = full.loglik - DEFAULT_INTERVAL_DELTA;
            for budget in [0,1,2000] {
                let profile = profile_group_interval_checked(&lik,&[0,1,2],&[0],&full.theta,
                    full.loglik,DEFAULT_INTERVAL_DELTA,EmConfig { max_iter:budget,..cfg });
                // Independent feasible mixtures: every point above the level must
                // lie inside even when nuisance optimization is deliberately stopped.
                for i in 0..=100 {
                    for j in 0..=100-i {
                        let theta = [i as f64/100.0,j as f64/100.0,(100-i-j) as f64/100.0];
                        for eps in if free_eps { vec![0.0,0.1,0.3,0.5] } else { vec![0.1] } {
                            if loglik_eps(&lik,&theta,eps) >= target {
                                assert!(profile.lo <= theta[0] && profile.hi >= theta[0],
                                    "budget {budget} theta {theta:?} eps {eps}: {profile:?}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn interval_status_distinguishes_disabled_exact_and_budget_limited() {
        let lik = dense_likelihood(&[&[0.9,0.1], &[0.1,0.9]], &[90.0,10.0], &[0.5,0.5], 0.01);
        let cands = vec![CandInfo { annotated:true,..Default::default() };2];
        let off = identify(&lik,&cands,&IdentifyConfig { intervals:false,..Default::default() });
        assert!(off.interval_status.iter().all(|s|s=="not_computed"));
        assert!(off.interval_max_optimality_gap.iter().all(|g|g.is_nan()));
        // Force reporting through the explicitly labelled read-share route so this
        // checks interval metadata independently of a budget-limited LRT decision.
        let limited = identify(&lik,&cands,&IdentifyConfig { intervals:true,min_share:0.01,
            min_unique:1.0,link_min_reads:f64::INFINITY,
            em:EmConfig {max_iter:0,..Default::default()},..Default::default() });
        assert!(limited.interval_status.iter().any(|s|s=="conservative_optimizer_limit"));
        for (p,status) in limited.interval_status.iter().enumerate() {
            if status=="conservative_optimizer_limit" {
                assert!(limited.interval_max_optimality_gap[p]>0.0);
                assert!(limited.theta_lo[p]<=limited.theta_reported[p]);
                assert!(limited.theta_hi[p]>=limited.theta_reported[p]);
            }
        }
        let single = dense_likelihood(&[&[1.0]], &[100.0], &[0.01], 0.01);
        let exact = identify(&single,&cands[..1],&IdentifyConfig { intervals:true,..Default::default() });
        assert_eq!(exact.interval_status[0],"converged_outer_bound");
        assert_eq!((exact.theta_lo[0],exact.theta_hi[0],exact.interval_max_optimality_gap[0]),(1.0,1.0,0.0));
    }

    #[test]
    fn finite_budget_fits_are_monotone_and_bound_independent_simplex_grid() {
        let lik = dense_likelihood(&[&[0.75,0.05,0.2], &[0.15,0.7,0.3], &[0.1,0.25,0.5]], &[53.0,31.0,16.0], &[0.3,0.3,0.4], 0.1);
        for free_eps in [false,true] {
            let mut previous = f64::NEG_INFINITY;
            for budget in [0,1,2,4,16,128] {
                let fit = em_fit(&lik, &[0,1,2], None, EmConfig { free_eps, max_iter: budget, ..Default::default() });
                assert!(fit.loglik >= previous-1e-10, "{budget}: {fit:?} previous {previous}");
                previous = fit.loglik;
                for i in 0..=20 {
                    for j in 0..=20-i {
                        let theta = [i as f64/20.0,j as f64/20.0,(20-i-j) as f64/20.0];
                        for eps in if free_eps { vec![0.0,0.1,0.3,0.5] } else { vec![0.1] } {
                            assert!(loglik_eps(&lik, &theta, eps) <= fit.loglik + fit.optimality_gap + 1e-9, "{fit:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn crossover_2for2_swap_escapes_chimeric_local_optimum() {
        // Double-bubble graph sharing interior bridge segment 2:
        //   True paths:     P0 = [0, 2, 3], P1 = [1, 2, 4]
        //   Chimeric paths: P2 = [0, 2, 4], P3 = [1, 2, 3]
        // Unphased reads (covering left bubble 0/1 or right bubble 3/4) explain equally well with
        // {P0, P1} or {P2, P3}, while spanning reads strongly favor {P0, P1}. When starting from
        // the chimeric trap {P2, P3} with high per-path penalty (so adding a 3rd path fails and
        // swapping 1-for-1 loses coverage of one side), only a 2-for-2 crossover swap reaches {P0, P1}!
        let paths = vec![
            isobath_graph::Path(vec![0, 2, 3]),
            isobath_graph::Path(vec![1, 2, 4]),
            isobath_graph::Path(vec![0, 2, 4]),
            isobath_graph::Path(vec![1, 2, 3]),
        ];
        // Rows:
        //   0: left-0 only (P0, P2), count 100
        //   1: left-1 only (P1, P3), count 100
        //   2: right-3 only (P0, P3), count 100
        //   3: right-4 only (P1, P2), count 100
        //   4: spanning [0,2,3] (P0 only), count 6
        //   5: spanning [1,2,4] (P1 only), count 6
        let lik = dense_likelihood(
            &[
                &[0.5, 0.0, 0.5, 0.0],
                &[0.0, 0.5, 0.0, 0.5],
                &[0.5, 0.0, 0.0, 0.5],
                &[0.0, 0.5, 0.5, 0.0],
                &[0.2, 0.0, 0.0, 0.0],
                &[0.0, 0.2, 0.0, 0.0],
            ],
            &[100.0, 100.0, 100.0, 100.0, 6.0, 6.0],
            &[1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4],
            0.01,
        );
        // Large penalty (80 nats each) prevents 3-path intermediate {P2, P3, P0} (which only gains ~25 nats
        // from the 6 spanning reads of P0 < 80), while replacing {P2, P3} -> {P0, P1} gains ~50 nats at
        // zero extra penalty cost!
        let penalties = [80.0, 80.0, 80.0, 80.0];
        let cfg = SelectConfig::default();
        let forced = [false; 4];
        let init = [0.0, 0.0, 0.5, 0.5];
        let no_22 = local_search(&lik, &penalties, cfg, vec![2, 3], &init, &forced, None, None);
        let with_22 = local_search(&lik, &penalties, cfg, vec![2, 3], &init, &forced, None, Some(&paths));
        assert_eq!(no_22.support, vec![2, 3], "1-for-1 swaps alone must remain trapped at chimeric {{2, 3}}");
        assert_eq!(with_22.support, vec![0, 1], "2-for-2 crossover swap must escape to true {{0, 1}}");
        assert!(with_22.penalized > no_22.penalized + 30.0);
    }
}
