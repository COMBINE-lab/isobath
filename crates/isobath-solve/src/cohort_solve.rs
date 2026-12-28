//! Joint multi-sample & cross-platform cohort inference solver (`isobath solve-cohort`).
//!
//! Models a shared transcript catalog $S \subseteq \mathcal{P}$ across $K$ samples with
//! per-sample abundance simplices $\theta^{(k)} \in \Delta(S)$ and per-sample calibrated
//! likelihood matrices $L^{(k)}$ (distinct end models, background weights, and channels).
//!
//! Key mathematical properties:
//! 1. **Exact decomposition for fixed support:** $\max_{\{\theta^{(k)}\}} \sum_k \mathcal{L}_k(S; \theta^{(k)})
//!    = \sum_k \max_{\theta^{(k)} \in \Delta(S)} \mathcal{L}_k(S; \theta^{(k)})$, with exact concavity
//!    certificates summed over samples.
//! 2. **Exact K=1 equivalence:** when $K = 1$, `cohort_fit`, `cohort_select`, and `cohort_identify`
//!    reduce identically to single-sample `em_fit`, `select_forced`, and `identify`.
//! 3. **Unbiased differential usage:** keeping $\theta^{(k)}$ free per sample preserves exact
//!    per-sample isoform abundance while pooling structural discovery evidence across samples.

use rustc_hash::FxHashMap;
use isobath_likelihood::LikMatrix;
use crate::identification_lrt;
use crate::{
    em_fit, fit_partitioned_prepared, loglik_eps, posterior_read_counts, CandInfo, EmConfig, Fit,
    FitDesign, IdentifyConfig, SelectConfig, TIER_IDENTIFIED, TIER_MEMBER, TIER_NONE,
    TIER_REPRESENTATIVE,
};

/// Result of a fixed-support joint cohort fit across $K$ samples.
/// Output of cohort support selection.
#[derive(Clone, Debug)]
pub struct CohortFit {
    pub sample_fits: Vec<Fit>,
    pub total_loglik: f64,
    pub converged: bool,
    pub max_gap: f64,
}

/// Per-sample zero-signal likelihood when a nonempty cohort support has no compatible
/// paths in sample $k$.
fn sample_incompatible_fit(lik: &LikMatrix, cfg: EmConfig) -> Fit {
    let np = lik.n_paths();
    let theta = vec![0.0; np];
    if lik.total_count() == 0.0 {
        return Fit { theta, eps: lik.noise_eps, loglik: 0.0, iters: 0, converged: true, optimality_gap: 0.0 };
    }
    let eps = if cfg.free_eps { cfg.eps_max } else { lik.noise_eps };
    let ll = loglik_eps(lik, &theta, eps);
    Fit { theta, eps, loglik: ll, iters: 0, converged: ll.is_finite(), optimality_gap: if ll.is_finite() { 0.0 } else { f64::INFINITY } }
}

fn fit_sample_on_support_prepared(
    lik: &LikMatrix,
    compat: &[f64],
    support: &[usize],
    init: Option<&[f64]>,
    cfg: EmConfig,
    design: Option<&FitDesign>,
) -> Fit {
    let np = lik.n_paths();
    if lik.total_count() == 0.0 {
        return Fit { theta: vec![0.0; np], eps: lik.noise_eps, loglik: 0.0, iters: 0, converged: true, optimality_gap: 0.0 };
    }
    if support.is_empty() {
        let theta = vec![0.0; np];
        let ll = loglik_eps(lik, &theta, 1.0);
        return Fit { theta, eps: 1.0, loglik: ll, iters: 0, converged: ll.is_finite(), optimality_gap: if ll.is_finite() { 0.0 } else { f64::INFINITY } };
    }
    let sk: Vec<usize> = support.iter().copied().filter(|&p| compat[p] > 0.0).collect();
    if sk.is_empty() {
        return sample_incompatible_fit(lik, cfg);
    }
    if init.is_none() && sk.len() > 400 && cfg.max_iter > 0 {
        if let Some(fit) = crate::large_master::fit_prepared(lik, &sk, cfg, design) {
            return fit;
        }
    }
    if design.is_some() {
        fit_partitioned_prepared(lik, &[(&sk, 1.0)], &[], init, cfg, None, None, design)
    } else {
        em_fit(lik, &sk, init, cfg)
    }
}

/// Joint fixed-support concave fit across $K$ samples sharing candidate catalog `support`.
pub fn cohort_fit(
    liks: &[&LikMatrix],
    support: &[usize],
    inits: Option<&[Vec<f64>]>,
    cfg: EmConfig,
) -> CohortFit {
    let compats: Vec<Vec<f64>> = liks.iter().map(|l| l.compatible_counts()).collect();
    cohort_fit_with_compat(liks, &compats, support, inits, cfg, None)
}

fn cohort_fit_with_compat(
    liks: &[&LikMatrix],
    compats: &[Vec<f64>],
    support: &[usize],
    inits: Option<&[Vec<f64>]>,
    cfg: EmConfig,
    designs: Option<&[Option<FitDesign>]>,
) -> CohortFit {
    let mut sample_fits = Vec::with_capacity(liks.len());
    let mut total_loglik = 0.0;
    let mut converged = true;
    let mut max_gap = 0.0_f64;
    for (k, lik) in liks.iter().enumerate() {
        let init_k = inits.and_then(|v| v.get(k)).map(|v| v.as_slice());
        let design_k = designs.and_then(|d| d[k].as_ref());
        let f = fit_sample_on_support_prepared(lik, &compats[k], support, init_k, cfg, design_k);
        total_loglik += f.loglik;
        converged &= f.converged;
        if f.optimality_gap.is_finite() {
            max_gap = max_gap.max(f.optimality_gap);
        }
        sample_fits.push(f);
    }
    CohortFit { sample_fits, total_loglik, converged, max_gap }
}

/// Refit only samples where `changed_paths` have positive compatibility; unaffected samples
/// reuse their exact `prev` fit verbatim with zero work.
#[allow(clippy::too_many_arguments)]
fn cohort_fit_incremental(
    liks: &[&LikMatrix],
    compats: &[Vec<f64>],
    support: &[usize],
    inits: Option<&[Vec<f64>]>,
    cfg: EmConfig,
    designs: Option<&[Option<FitDesign>]>,
    prev: &CohortFit,
    changed_paths: &[usize],
) -> CohortFit {
    let mut sample_fits = Vec::with_capacity(liks.len());
    let mut total_loglik = 0.0;
    let mut converged = true;
    let mut max_gap = 0.0_f64;
    for (k, lik) in liks.iter().enumerate() {
        let affected = changed_paths.iter().any(|&p| compats[k][p] > 0.0);
        let f = if !affected {
            prev.sample_fits[k].clone()
        } else {
            let init_k = inits.and_then(|v| v.get(k)).map(|v| v.as_slice());
            let design_k = designs.and_then(|d| d[k].as_ref());
            fit_sample_on_support_prepared(lik, &compats[k], support, init_k, cfg, design_k)
        };
        total_loglik += f.loglik;
        converged &= f.converged;
        if f.optimality_gap.is_finite() {
            max_gap = max_gap.max(f.optimality_gap);
        }
        sample_fits.push(f);
    }
    CohortFit { sample_fits, total_loglik, converged, max_gap }
}
/// Output of cohort support selection.
#[derive(Clone, Debug)]
pub struct CohortSelection {
    pub support: Vec<usize>,
    pub sample_thetas: Vec<Vec<f64>>,
    pub sample_eps: Vec<f64>,
    pub total_loglik: f64,
    pub penalized: f64,
    pub fit_converged: bool,
    pub max_gap: f64,
}

fn cohort_penalized(fit: &CohortFit, support: &[usize], penalties: &[f64]) -> f64 {
    if !fit.total_loglik.is_finite() {
        return f64::NEG_INFINITY;
    }
    fit.total_loglik - support.iter().map(|&p| penalties[p]).sum::<f64>()
}

fn sample_background_available(lik: &LikMatrix, cfg: EmConfig) -> bool {
    if cfg.free_eps { cfg.eps_max > 0.0 } else { lik.noise_eps > 0.0 }
}

fn cohort_removal_feasible(liks: &[&LikMatrix], in_support: &[bool], remove: usize, cfg: EmConfig) -> bool {
    for lik in liks {
        if lik.total_count() == 0.0 { continue; }
        let bg = sample_background_available(lik, cfg);
        for (c, row) in lik.mat.outer_iterator().enumerate() {
            if lik.counts[c] == 0.0 || (bg && lik.noise_q[c] > 0.0) {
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
    }
    true
}

/// Weighted mass of each path across all samples, used to order backward elimination & dense start.
fn pooled_mass(liks: &[&LikMatrix], fits: &[Fit], np: usize) -> Vec<f64> {
    let mut mass = vec![0.0; np];
    for (lik, f) in liks.iter().zip(fits) {
        let n = lik.total_count();
        if n <= 0.0 { continue; }
        for (m, &th) in mass.iter_mut().zip(&f.theta) {
            *m += n * th;
        }
    }
    mass
}

fn cohort_greedy_cover(liks: &[&LikMatrix], cfg: EmConfig, seed: Option<usize>) -> Vec<usize> {
    let np = liks.first().map(|l| l.n_paths()).unwrap_or(0);
    let mut covered: Vec<Vec<bool>> = liks.iter().map(|lik| {
        let bg = sample_background_available(lik, cfg);
        (0..lik.n_classes()).map(|c| lik.counts[c] == 0.0 || (bg && lik.noise_q[c] > 0.0)).collect()
    }).collect();
    let mut support: Vec<usize> = seed.into_iter().collect();
    if let Some(s) = seed {
        for (k, lik) in liks.iter().enumerate() {
            for (c, row) in lik.mat.outer_iterator().enumerate() {
                covered[k][c] |= row.iter().any(|(p, _)| p == s);
            }
        }
    }
    loop {
        let mut gain = vec![0.0; np];
        for (k, lik) in liks.iter().enumerate() {
            for (c, row) in lik.mat.outer_iterator().enumerate() {
                if covered[k][c] || lik.counts[c] == 0.0 { continue; }
                for (p, l) in row.iter() {
                    gain[p] += lik.counts[c] * (1.0 + l.ln().max(-20.0) / 20.0).max(1e-6);
                }
            }
        }
        let (best, g) = gain.iter().enumerate().fold((usize::MAX, 0.0), |acc, (p, &g)| if g > acc.1 { (p, g) } else { acc });
        if best == usize::MAX || g <= 0.0 { break; }
        support.push(best);
        for (k, lik) in liks.iter().enumerate() {
            for (c, row) in lik.mat.outer_iterator().enumerate() {
                if row.iter().any(|(p, _)| p == best) {
                    covered[k][c] = true;
                }
            }
        }
    }
    support
}

#[allow(clippy::too_many_arguments)]
fn cohort_local_search(
    liks: &[&LikMatrix],
    compats: &[Vec<f64>],
    designs: &[Option<FitDesign>],
    supported: &[usize],
    penalties: &[f64],
    cfg: SelectConfig,
    mut support: Vec<usize>,
    init: &[Vec<f64>],
    forced: &[bool],
    paths: Option<&[isobath_graph::Path]>,
) -> CohortSelection {
    let np = liks.first().map(|l| l.n_paths()).unwrap_or(0);
    let total_reads: f64 = liks.iter().map(|l| l.total_count()).sum();
    let mut in_support = vec![false; np];
    for &p in &support { in_support[p] = true; }
    let screen = EmConfig { max_iter: cfg.screen_iters.min(cfg.em.max_iter), ..cfg.em };
    let has_zero_bg_row = liks.iter().any(|lik| {
        if lik.total_count() == 0.0 { return false; }
        let bg = sample_background_available(lik, cfg.em);
        (0..lik.n_classes()).any(|c| lik.counts[c] > 0.0 && !(bg && lik.noise_q[c] > 0.0))
    });
    let mut support_bounds: FxHashMap<Vec<usize>, f64> = FxHashMap::default();
    let remember_bound = |bounds: &mut FxHashMap<Vec<usize>, f64>, sup: &[usize], f: &CohortFit| {
        if !f.total_loglik.is_finite() { return; }
        let gap_sum: f64 = f.sample_fits.iter().map(|sf| sf.optimality_gap).sum();
        if !gap_sum.is_finite() { return; }
        let upper = f.total_loglik + gap_sum + 256.0 * f64::EPSILON * (1.0 + f.total_loglik.abs() + gap_sum.abs() + total_reads);
        let mut key = sup.to_vec();
        key.sort_unstable();
        if let Some(old) = bounds.get_mut(&key) {
            *old = old.min(upper);
        } else if bounds.len() < 8192 {
            bounds.insert(key, upper);
        }
    };

    let mut fit = cohort_fit_with_compat(liks, compats, &support, Some(init), cfg.em, Some(designs));
    remember_bound(&mut support_bounds, &support, &fit);
    let mut best = cohort_penalized(&fit, &support, penalties);
    let current_thetas = |f: &CohortFit| -> Vec<Vec<f64>> {
        f.sample_fits.iter().map(|sf| sf.theta.clone()).collect()
    };

    for _round in 0..cfg.max_rounds {
        let mut changed = false;
        // 1. Backward elimination in ascending pooled read-mass order.
        loop {
            let mass = pooled_mass(liks, &fit.sample_fits, np);
            let mut cand = support.clone();
            cand.sort_by(|&a, &b| mass[a].total_cmp(&mass[b]));
            let mut improved = false;
            for p in cand {
                if support.len() <= 1 { break; }
                if has_zero_bg_row && !cohort_removal_feasible(liks, &in_support, p, cfg.em) { continue; }
                let trial: Vec<usize> = support.iter().copied().filter(|&q| q != p).collect();
                let target = best + trial.iter().map(|&q| penalties[q]).sum::<f64>() + 1e-9;
                let mut key = trial.clone();
                key.sort_unstable();
                if let Some(&upper) = support_bounds.get(&key) {
                    let guard = 256.0 * f64::EPSILON * (1.0 + upper.abs() + target.abs() + total_reads);
                    if upper + guard < target { continue; }
                }
                let inits = current_thetas(&fit);
                let sf = cohort_fit_incremental(liks, compats, &trial, Some(&inits), screen, Some(designs), &fit, &[p]);
                remember_bound(&mut support_bounds, &trial, &sf);
                if cohort_penalized(&sf, &trial, penalties) > best + 1e-9 {
                    let f = if sf.converged { sf } else {
                        let t2 = current_thetas(&sf);
                        cohort_fit_incremental(liks, compats, &trial, Some(&t2), cfg.em, Some(designs), &fit, &[p])
                    };
                    remember_bound(&mut support_bounds, &trial, &f);
                    let val = cohort_penalized(&f, &trial, penalties);
                    if val > best + 1e-9 {
                        best = val;
                        fit = f;
                        in_support[p] = false;
                        support = trial;
                        improved = true;
                        changed = true;
                        break;
                    }
                }
            }
            if !improved { break; }
        }
        // 2. Gradient-screened forward additions (summed gradients across samples).
        let last_grad: Vec<f64>;
        loop {
            let mut grad = vec![0.0; np];
            let mut base = 0.0;
            for (k, lik) in liks.iter().enumerate() {
                if lik.total_count() == 0.0 { continue; }
                let sf = &fit.sample_fits[k];
                let w = 1.0 - sf.eps;
                for (c, row) in lik.mat.outer_iterator().enumerate() {
                    let n = lik.counts[c];
                    if n == 0.0 { continue; }
                    let sig: f64 = w * row.iter().map(|(p, l)| sf.theta[p] * l).sum::<f64>();
                    let y = sig + sf.eps * lik.noise_q[c];
                    if y <= 0.0 || !y.is_finite() { continue; }
                    base += n * sig / y;
                    let row_scale = n * w / y;
                    for (p, l) in row.iter() {
                        grad[p] += row_scale * l;
                    }
                }
            }
            let mut cands: Vec<(usize, f64)> = supported.iter().copied()
                .filter(|&p| !in_support[p] && (grad[p] > base || penalties[p] < 0.0))
                .map(|p| (p, grad[p]))
                .collect();
            cands.sort_by(|a, b| b.1.total_cmp(&a.1));
            let take = if cands.iter().any(|(p, _)| penalties[*p] < 0.0) { 4 * cfg.forward_shortlist } else { cfg.forward_shortlist };
            let mut tried: Vec<usize> = cands.iter().take(take).map(|(p, _)| *p).collect();
            tried.extend(cands.iter().skip(take).filter(|(p, _)| forced[*p]).map(|(p, _)| *p));
            let mut improved = false;
            for p in tried {
                let mut trial = support.clone();
                trial.push(p);
                let target = best + trial.iter().map(|&q| penalties[q]).sum::<f64>() + 1e-9;
                let mut key = trial.clone();
                key.sort_unstable();
                if let Some(&upper) = support_bounds.get(&key) {
                    let guard = 256.0 * f64::EPSILON * (1.0 + upper.abs() + target.abs() + total_reads);
                    if upper + guard < target { continue; }
                }
                let mut inits = current_thetas(&fit);
                for t in &mut inits { t[p] = 0.05; }
                let sf = cohort_fit_incremental(liks, compats, &trial, Some(&inits), screen, Some(designs), &fit, &[p]);
                remember_bound(&mut support_bounds, &trial, &sf);
                if cohort_penalized(&sf, &trial, penalties) > best + 1e-9 {
                    let f = if sf.converged { sf } else {
                        let t2 = current_thetas(&sf);
                        cohort_fit_incremental(liks, compats, &trial, Some(&t2), cfg.em, Some(designs), &fit, &[p])
                    };
                    remember_bound(&mut support_bounds, &trial, &f);
                    let val = cohort_penalized(&f, &trial, penalties);
                    if val > best + 1e-9 {
                        best = val;
                        fit = f;
                        in_support[p] = true;
                        support = trial;
                        improved = true;
                        changed = true;
                        break;
                    }
                }
            }
            if !improved {
                last_grad = grad;
                break;
            }
        }
        // 3. Swap moves: reuse `last_grad` computed at the unchanged final fit of forward search.
        {
            let mut outside: Vec<(usize, f64)> = supported.iter().copied()
                .filter(|&p| !in_support[p])
                .map(|p| (p, last_grad[p]))
                .collect();
            outside.sort_by(|a, b| b.1.total_cmp(&a.1));
            let outside: Vec<usize> = outside.into_iter().take(cfg.swap_candidates).map(|(p, _)| p).collect();
            let mass = pooled_mass(liks, &fit.sample_fits, np);
            let mut inside = support.clone();
            inside.sort_by(|&a, &b| mass[a].total_cmp(&mass[b]));
            'swap: for &p in inside.iter().take(cfg.swap_candidates) {
                for &q in &outside {
                    let mut trial: Vec<usize> = support.iter().copied().filter(|&x| x != p).collect();
                    trial.push(q);
                    let target = best + trial.iter().map(|&x| penalties[x]).sum::<f64>() + 1e-9;
                    let mut key = trial.clone();
                    key.sort_unstable();
                    if let Some(&upper) = support_bounds.get(&key) {
                        let guard = 256.0 * f64::EPSILON * (1.0 + upper.abs() + target.abs() + total_reads);
                        if upper + guard < target { continue; }
                    }
                    let mut inits = current_thetas(&fit);
                    for t in &mut inits {
                        t[q] = t[p].max(0.05);
                        t[p] = 0.0;
                    }
                    let sf = cohort_fit_incremental(liks, compats, &trial, Some(&inits), screen, Some(designs), &fit, &[p, q]);
                    remember_bound(&mut support_bounds, &trial, &sf);
                    if cohort_penalized(&sf, &trial, penalties) > best + 1e-9 {
                        let f = if sf.converged { sf } else {
                            let t2 = current_thetas(&sf);
                            cohort_fit_incremental(liks, compats, &trial, Some(&t2), cfg.em, Some(designs), &fit, &[p, q])
                        };
                        remember_bound(&mut support_bounds, &trial, &f);
                        let val = cohort_penalized(&f, &trial, penalties);
                        if val > best + 1e-9 {
                            best = val;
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
        }
        // 4. 2-for-2 bubble-crossover swaps (adapted from Confluence `safe_fdsc.rs`, MIT License).
        if !changed && support.len() >= 2 && support.len() <= 12 {
            if let Some(all_paths) = paths {
                let mut supported_flag = vec![false; np];
                for &p in supported { supported_flag[p] = true; }
                let path_idx: FxHashMap<&[isobath_graph::SegId], usize> = all_paths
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
                                if evals >= MAX_CROSSOVER_EVALS { break 'swap22; }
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
                                if u1 == u2 || in_support[u1] || in_support[u2] { continue; }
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
                                let target = best + trial.iter().map(|&x| penalties[x]).sum::<f64>() + 1e-9;
                                let mut key = trial.clone();
                                key.sort_unstable();
                                if let Some(&upper) = support_bounds.get(&key) {
                                    let guard = 256.0 * f64::EPSILON * (1.0 + upper.abs() + target.abs() + total_reads);
                                    if upper + guard < target { continue; }
                                }
                                let mut inits = current_thetas(&fit);
                                for t in &mut inits {
                                    let share = 0.5 * (t[pa_idx] + t[pb_idx]).max(0.05);
                                    t[pa_idx] = 0.0;
                                    t[pb_idx] = 0.0;
                                    t[c_lo] = share;
                                    t[c_hi] = share;
                                }
                                let sf = cohort_fit_incremental(liks, compats, &trial, Some(&inits), screen, Some(designs), &fit, &[pa_idx, pb_idx, c_lo, c_hi]);
                                remember_bound(&mut support_bounds, &trial, &sf);
                                if cohort_penalized(&sf, &trial, penalties) > best + 1e-9 {
                                    let f = if sf.converged { sf } else {
                                        let t2 = current_thetas(&sf);
                                        cohort_fit_incremental(liks, compats, &trial, Some(&t2), cfg.em, Some(designs), &fit, &[pa_idx, pb_idx, c_lo, c_hi])
                                    };
                                    remember_bound(&mut support_bounds, &trial, &f);
                                    let val = cohort_penalized(&f, &trial, penalties);
                                    if val > best + 1e-9 {
                                        best = val;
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
        if !changed { break; }
    }
    support.sort_unstable();
    CohortSelection {
        support,
        sample_thetas: fit.sample_fits.iter().map(|sf| sf.theta.clone()).collect(),
        sample_eps: fit.sample_fits.iter().map(|sf| sf.eps).collect(),
        total_loglik: fit.total_loglik,
        penalized: best,
        fit_converged: fit.converged,
        max_gap: fit.max_gap,
    }
}

/// Joint cohort penalized support selection across $K$ samples.
pub fn cohort_select(
    liks: &[&LikMatrix],
    penalties: &[f64],
    cfg: SelectConfig,
    forced_paths: &[usize],
) -> CohortSelection {
    cohort_select_with_paths(liks, penalties, cfg, forced_paths, None)
}

/// Like [`cohort_select`], also enabling 2-for-2 bubble-crossover swap refinement when `paths`
/// is supplied (adapted from Confluence `safe_fdsc.rs`, MIT License).
pub fn cohort_select_with_paths(
    liks: &[&LikMatrix],
    penalties: &[f64],
    cfg: SelectConfig,
    forced_paths: &[usize],
    paths: Option<&[isobath_graph::Path]>,
) -> CohortSelection {
    let np = liks.first().map(|l| l.n_paths()).unwrap_or(0);
    let k_samples = liks.len();
    let compats: Vec<Vec<f64>> = liks.iter().map(|l| l.compatible_counts()).collect();
    let mut forced = vec![false; np];
    for &p in forced_paths { forced[p] = true; }
    let supported: Vec<usize> = (0..np).filter(|&p| compats.iter().any(|c| c[p] > 0.0)).collect();
    let total_reads: f64 = liks.iter().map(|l| l.total_count()).sum();
    if supported.is_empty() || total_reads == 0.0 {
        let fit = cohort_fit_with_compat(liks, &compats, &[], None, cfg.em, None);
        return CohortSelection {
            support: vec![],
            sample_thetas: fit.sample_fits.iter().map(|sf| sf.theta.clone()).collect(),
            sample_eps: fit.sample_fits.iter().map(|sf| sf.eps).collect(),
            total_loglik: fit.total_loglik,
            penalized: fit.total_loglik,
            fit_converged: fit.converged,
            max_gap: fit.max_gap,
        };
    }

    let designs: Vec<Option<FitDesign>> = liks.iter().map(|l| {
        if l.total_count() == 0.0 { None } else { FitDesign::for_selection(l) }
    }).collect();
    let full = cohort_fit_with_compat(liks, &compats, &supported, None, cfg.em, Some(&designs));
    let mass = pooled_mass(liks, &full.sample_fits, np);
    let mut order = supported.clone();
    order.sort_by(|&a, &b| mass[b].total_cmp(&mass[a]));

    // Dense start: top-K by pooled read mass, repaired for any uncovered rows without background.
    let mut dense: Vec<usize> = order.iter().copied()
        .filter(|&p| mass[p] > 0.0 || penalties[p] < 0.0)
        .take(cfg.init_support)
        .collect();
    if dense.is_empty() { dense.push(order[0]); }
    let mut in_dense = vec![false; np];
    for &p in &dense { in_dense[p] = true; }
    for lik in liks {
        if lik.total_count() == 0.0 { continue; }
        let bg = sample_background_available(lik, cfg.em);
        for (c, row) in lik.mat.outer_iterator().enumerate() {
            if lik.counts[c] == 0.0 || (bg && lik.noise_q[c] > 0.0) || row.iter().any(|(p, _)| in_dense[p]) {
                continue;
            }
            if let Some((p, _)) = row.iter().max_by(|a, b| mass[a.0].total_cmp(&mass[b.0])) {
                dense.push(p);
                in_dense[p] = true;
            }
        }
    }
    let full_thetas: Vec<Vec<f64>> = full.sample_fits.iter().map(|sf| sf.theta.clone()).collect();
    let a = cohort_local_search(liks, &compats, &designs, &supported, penalties, cfg, dense, &full_thetas, &forced, paths);

    let all_bg = liks.iter().all(|l| l.total_count() == 0.0 || sample_background_available(l, cfg.em));
    let sparse = cohort_greedy_cover(liks, cfg.em, all_bg.then_some(order[0]));
    let uniform = vec![vec![1.0; np]; k_samples];
    let b = cohort_local_search(liks, &compats, &designs, &supported, penalties, cfg, sparse, &uniform, &forced, paths);

    if b.penalized > a.penalized + 1e-9 { b } else { a }
}

/// Affinity-gated Dirichlet-MAP EM abundance coupling across biological replicates on a fixed
/// identified cohort support.
///
/// For each sample `s` whose `affinity_weights[s]` list is non-empty (pairs `(s_prime, eta)` where
/// `eta > 0` only when both junction-expression and within-locus PSI correlations exceed `0.85`),
/// shrinks sample `s`'s simplex abundances toward its high-affinity neighbors via exact concave
/// Dirichlet-MAP EM while preserving exact per-sample read-count conservation. Samples with empty
/// `affinity_weights[s]` (e.g., distinct tissues / DTU conditions) remain 100% untouched.
///
/// # Attribution
/// The `r > 0.85` affinity-gated replicate coupling principle (strictly zero coupling for
/// `r <= 0.85` to protect differential transcript usage) is adapted from **Confluence**
/// (`src/flow/irls.rs`, Carlos Guzman, <https://github.com/allthingsgenome/confluence>, MIT License),
/// formulated here as exact simplex Dirichlet-MAP EM.
pub fn apply_replicate_map_em(
    liks: &[&LikMatrix],
    id: &mut CohortIdentification,
    affinity_weights: &[Vec<(usize, f64)>],
    max_iter: usize,
) {
    let k_samples = liks.len();
    let np = id.pooled_theta.len();
    if k_samples < 2 || np < 2 || affinity_weights.len() != k_samples {
        return;
    }
    let any_coupled = affinity_weights.iter().any(|nbrs| !nbrs.is_empty());
    if !any_coupled {
        return;
    }

    let mle_thetas = id.sample_theta.clone();
    let sample_totals: Vec<f64> = liks.iter().map(|l| l.total_count()).collect();
    let compats: Vec<Vec<f64>> = liks.iter().map(|l| l.compatible_counts()).collect();

    for s in 0..k_samples {
        if affinity_weights[s].is_empty() || sample_totals[s] <= 0.0 {
            continue;
        }
        let lik = liks[s];
        let eps = id.sample_eps[s];
        let mut prior = vec![0.0f64; np];
        let mut prior_sum = 0.0f64;
        for &(sp, eta) in &affinity_weights[s] {
            if sp == s || sp >= k_samples || eta <= 0.0 || sample_totals[sp] <= 0.0 {
                continue;
            }
            let depth_scale = (sample_totals[sp] / 10.0).min(1.0);
            let w = eta * depth_scale;
            for p in 0..np {
                if compats[s][p] > 0.0 && mle_thetas[sp][p] > 0.0 {
                    prior[p] += w * mle_thetas[sp][p];
                    prior_sum += w * mle_thetas[sp][p];
                }
            }
        }
        if prior_sum <= 1e-12 {
            continue;
        }
        let active: Vec<usize> = (0..np)
            .filter(|&p| compats[s][p] > 0.0 && (mle_thetas[s][p] > 0.0 || prior[p] > 0.0))
            .collect();
        if active.len() < 2 {
            continue;
        }
        let mut theta = vec![0.0f64; np];
        let mut init_sum = 0.0f64;
        for &p in &active {
            theta[p] = mle_thetas[s][p] + 1e-4 * prior[p];
            init_sum += theta[p];
        }
        if init_sum <= 0.0 {
            continue;
        }
        for &p in &active {
            theta[p] /= init_sum;
        }

        let mut post = vec![0.0f64; np];
        for _ in 0..max_iter.max(1) {
            for &p in &active {
                post[p] = prior[p];
            }
            for (c, row) in lik.mat.outer_iterator().enumerate() {
                let nc = lik.counts[c];
                if nc <= 0.0 {
                    continue;
                }
                let mut sig = 0.0f64;
                for (p, &val) in row.iter() {
                    if theta[p] > 0.0 {
                        sig += theta[p] * val;
                    }
                }
                let denom = (1.0 - eps) * sig + eps * lik.noise_q[c];
                if denom <= 0.0 {
                    continue;
                }
                let scale = nc * (1.0 - eps) / denom;
                for (p, &val) in row.iter() {
                    if theta[p] > 0.0 {
                        post[p] += scale * theta[p] * val;
                    }
                }
            }
            let total: f64 = active.iter().map(|&p| post[p]).sum();
            if total <= 0.0 || !total.is_finite() {
                break;
            }
            let mut max_diff = 0.0f64;
            for &p in &active {
                let nt = post[p] / total;
                max_diff = max_diff.max((nt - theta[p]).abs());
                theta[p] = nt;
            }
            if max_diff < 1e-8 {
                break;
            }
        }

        let (ar, bg, _) = posterior_read_counts(lik, &theta, eps);
        id.sample_theta[s] = theta;
        id.sample_assigned_reads[s] = ar;
        id.sample_background_reads[s] = bg;
    }

    // Recompute reported views (preserving family representative pooling) and pooled totals.
    for s in 0..k_samples {
        id.sample_theta_reported[s].fill(0.0);
        id.sample_assigned_reads_reported[s].fill(0.0);
        for p in 0..np {
            if id.tier[p] == TIER_IDENTIFIED {
                id.sample_theta_reported[s][p] = id.sample_theta[s][p];
                id.sample_assigned_reads_reported[s][p] = id.sample_assigned_reads[s][p];
            }
        }
        for f in &mut id.families {
            let f_ar: f64 = f.members.iter().map(|&m| id.sample_assigned_reads[s][m]).sum();
            let f_th: f64 = f.members.iter().map(|&m| id.sample_theta[s][m]).sum();
            f.sample_assigned_reads[s] = f_ar;
            f.sample_theta[s] = f_th;
            if f.reported {
                id.sample_assigned_reads_reported[s][f.representative] = f_ar;
                id.sample_theta_reported[s][f.representative] = f_th;
            }
        }
    }
    for f in &mut id.families {
        f.assigned_reads_total = f.sample_assigned_reads.iter().sum();
    }
    let total_sig: f64 = (0..k_samples).map(|s| id.sample_assigned_reads[s].iter().sum::<f64>()).sum();
    for p in 0..np {
        let pa: f64 = (0..k_samples).map(|s| id.sample_assigned_reads[s][p]).sum();
        let par: f64 = (0..k_samples).map(|s| id.sample_assigned_reads_reported[s][p]).sum();
        id.pooled_assigned_reads[p] = pa;
        id.pooled_assigned_reads_reported[p] = par;
        id.pooled_theta[p] = if total_sig > 0.0 { pa / total_sig } else { 0.0 };
    }
}

/// Cohort ambiguity family.
/// Output of cohort support selection.
#[derive(Clone, Debug)]
pub struct CohortFamily {
    pub members: Vec<usize>,
    pub joint_lrt: f64,
    pub reported: bool,
    pub representative: usize,
    pub assigned_reads_total: f64,
    pub sample_assigned_reads: Vec<f64>,
    pub sample_theta: Vec<f64>,
}

/// Joint cohort identification output across $K$ samples.
/// Output of cohort support selection.
#[derive(Clone, Debug)]
pub struct CohortIdentification {
    pub fit_converged: bool,
    pub max_gap: f64,
    /// Per-sample full-fit simplex weights `[sample][cand]`.
    pub sample_theta: Vec<Vec<f64>>,
    /// Per-sample reported weights (identified own, representative family sum, else 0).
    pub sample_theta_reported: Vec<Vec<f64>>,
    /// Per-sample full-fit member-view posterior assigned read counts `[sample][cand]`.
    pub sample_assigned_reads: Vec<Vec<f64>>,
    /// Per-sample reported posterior assigned read counts (pooled onto representative).
    pub sample_assigned_reads_reported: Vec<Vec<f64>>,
    pub sample_background_reads: Vec<f64>,
    pub sample_eps: Vec<f64>,
    /// Read-weighted mean theta across active samples.
    pub pooled_theta: Vec<f64>,
    pub pooled_assigned_reads: Vec<f64>,
    pub pooled_assigned_reads_reported: Vec<f64>,
    /// Pooled conservative removal LRT lower bound across all samples (nats).
    pub lrt: Vec<f64>,
    /// Per-sample removal LRT breakdown `[sample][cand]`.
    pub sample_lrt: Vec<Vec<f64>>,
    pub tier: Vec<u8>,
    pub family: Vec<Option<usize>>,
    pub families: Vec<CohortFamily>,
    pub n_unique_total: Vec<f64>,
    pub n_compatible_total: Vec<f64>,
    pub n_samples_compat: Vec<usize>,
    pub total_loglik: f64,
    pub delta: f64,
}

fn union_find_root(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// Joint cohort removal-LRT identification across $K$ samples.
///
/// `sample_df_penalty` is added per extra sample ($K_p - 1$) in which candidate $p$ has compatible
/// reads (recommended `0.5` nats per extra sample = Wilks/AIC 1 df; `0.0` for pure pooled BIC).
/// For $K = 1$, $K_p \le 1$, so the threshold is bit-identical to single-sample `identify`.
pub fn cohort_identify(
    liks: &[&LikMatrix],
    cands: &[CandInfo],
    cfg: &IdentifyConfig,
    sample_df_penalty: f64,
) -> CohortIdentification {
    let k_samples = liks.len();
    let np = cands.len();
    let compats: Vec<Vec<f64>> = liks.iter().map(|l| l.compatible_counts()).collect();
    let n_compatible_total: Vec<f64> = (0..np).map(|p| compats.iter().map(|c| c[p]).sum()).collect();
    let n_samples_compat: Vec<usize> = (0..np).map(|p| compats.iter().filter(|c| c[p] > 0.0).count()).collect();
    let support: Vec<usize> = (0..np).filter(|&p| !cands[p].excluded && n_compatible_total[p] > 0.0).collect();

    let mut out = CohortIdentification {
        fit_converged: true,
        max_gap: 0.0,
        sample_theta: vec![vec![0.0; np]; k_samples],
        sample_theta_reported: vec![vec![0.0; np]; k_samples],
        sample_assigned_reads: vec![vec![0.0; np]; k_samples],
        sample_assigned_reads_reported: vec![vec![0.0; np]; k_samples],
        sample_background_reads: vec![0.0; k_samples],
        sample_eps: liks.iter().map(|l| l.noise_eps).collect(),
        pooled_theta: vec![0.0; np],
        pooled_assigned_reads: vec![0.0; np],
        pooled_assigned_reads_reported: vec![0.0; np],
        lrt: vec![f64::NAN; np],
        sample_lrt: vec![vec![0.0; np]; k_samples],
        tier: vec![TIER_NONE; np],
        family: vec![None; np],
        families: Vec::new(),
        n_unique_total: vec![0.0; np],
        n_compatible_total,
        n_samples_compat,
        total_loglik: 0.0,
        delta: cfg.delta,
    };
    let total_reads: f64 = liks.iter().map(|l| l.total_count()).sum();
    if support.is_empty() || total_reads == 0.0 {
        return out;
    }

    let mut active = vec![false; np];
    for &p in &support { active[p] = true; }
    for lik in liks {
        if lik.total_count() == 0.0 { continue; }
        let u = lik.unique_counts(&active);
        for (dst, &val) in out.n_unique_total.iter_mut().zip(&u) { *dst += val; }
    }
    let delta = cfg.delta + if cfg.ebic_gamma > 0.0 { cfg.ebic_gamma * (support.len() as f64).ln() } else { 0.0 };
    out.delta = delta;

    let full = cohort_fit_with_compat(liks, &compats, &support, None, cfg.em, None);
    out.fit_converged = full.converged;
    out.max_gap = full.max_gap;
    out.total_loglik = full.total_loglik;

    let mut sum_sample_reads = 0.0;
    for (k, (lik, sf)) in liks.iter().zip(&full.sample_fits).enumerate() {
        out.sample_theta[k] = sf.theta.clone();
        out.sample_eps[k] = sf.eps;
        let nk = lik.total_count();
        if nk > 0.0 {
            sum_sample_reads += nk;
            let (assigned, bg, _unexp) = posterior_read_counts(lik, &sf.theta, sf.eps);
            out.sample_background_reads[k] = bg;
            for (p, &a) in assigned.iter().enumerate() {
                out.pooled_theta[p] += nk * sf.theta[p];
                out.pooled_assigned_reads[p] += a;
            }
            out.sample_assigned_reads[k] = assigned;
        }
    }
    if sum_sample_reads > 0.0 {
        for p in 0..np { out.pooled_theta[p] /= sum_sample_reads; }
    }

    // Helper: conservative cohort LRT lower bound when dropping `drop` from `support`.
    let cohort_drop_lrt = |drop: &[usize]| -> (f64, Vec<f64>) {
        let mut total_drop = 0.0;
        let mut per_sample = vec![0.0; k_samples];
        for (k, (lik, sf)) in liks.iter().zip(&full.sample_fits).enumerate() {
            let nk = lik.total_count();
            if nk == 0.0 { continue; }
            // Skip sample k if none of the dropped candidates had compatible reads in sample k.
            if !drop.iter().any(|&p| compats[k][p] > 0.0) {
                continue;
            }
            let trial_k: Vec<usize> = support.iter().copied()
                .filter(|p| compats[k][*p] > 0.0 && !drop.contains(p))
                .collect();
            let bound = identification_lrt::null_upper(lik, &trial_k, &sf.theta, cfg.em);
            let dk = identification_lrt::drop_lower(sf.loglik, bound.upper, nk);
            per_sample[k] = dk;
            total_drop += dk;
        }
        (total_drop, per_sample)
    };

    let mut identified = vec![false; np];
    let mut positional: Vec<usize> = Vec::new();
    for &p in &support {
        let (d, per_s) = cohort_drop_lrt(&[p]);
        out.lrt[p] = d;
        for (row, &val) in out.sample_lrt.iter_mut().zip(&per_s) { row[p] = val; }
        // Novel abundance floor: pass if EITHER pooled theta OR any individual sample's theta clears it
        // (so a real condition-specific isoform expressed in 1 of K samples is never suppressed by K).
        let max_sample_theta = (0..k_samples).map(|k| out.sample_theta[k][p]).fold(0.0_f64, f64::max);
        if !cands[p].annotated && out.pooled_theta[p].max(max_sample_theta) < cfg.novel_min_theta {
            continue;
        }
        let kp = out.n_samples_compat[p].max(1);
        let delta_p = delta + sample_df_penalty * (kp - 1) as f64;
        let bar = if cands[p].annotated {
            delta_p * cfg.annotated_delta_scale
        } else {
            delta_p - cands[p].delta_shift
        };
        if d > bar {
            let unique_ok = out.n_unique_total[p] >= cfg.min_unique
                || (cands[p].annotated && !cfg.annotated_unique_read);
            if unique_ok {
                identified[p] = true;
                out.tier[p] = TIER_IDENTIFIED;
            } else {
                positional.push(p);
            }
        }
    }

    // Ambiguity families among non-identified fitted candidates, linked by summed shared posterior mass.
    let ambiguous: Vec<usize> = support.iter().copied().filter(|&p| !identified[p]).collect();
    let mut parent: Vec<usize> = (0..np).collect();
    if ambiguous.len() > 1 {
        let mut shared: FxHashMap<(usize, usize), f64> = FxHashMap::default();
        for (k, (lik, sf)) in liks.iter().zip(&full.sample_fits).enumerate() {
            if lik.total_count() == 0.0 { continue; }
            let w = 1.0 - sf.eps;
            for (c, row) in lik.mat.outer_iterator().enumerate() {
                let n = lik.counts[c];
                if n == 0.0 { continue; }
                let y: f64 = w * row.iter().map(|(p, l)| sf.theta[p] * l).sum::<f64>() + sf.eps * lik.noise_q[c];
                if y <= 0.0 || !y.is_finite() { continue; }
                let posts: Vec<(usize, f64)> = row.iter()
                    .filter(|(p, _)| !identified[*p] && active[*p])
                    .map(|(p, l)| (p, w * sf.theta[p] * l / y))
                    .filter(|(_, v)| *v > 0.0)
                    .collect();
                for a in 0..posts.len() {
                    for b in a + 1..posts.len() {
                        let (p, q) = (posts[a].0.min(posts[b].0), posts[a].0.max(posts[b].0));
                        *shared.entry((p, q)).or_insert(0.0) += n * posts[a].1.min(posts[b].1);
                    }
                }
            }
            let _ = k;
        }
        for (&(p, q), &m) in &shared {
            if m >= cfg.link_min_reads {
                let (rp, rq) = (union_find_root(&mut parent, p), union_find_root(&mut parent, q));
                if rp != rq { parent[rp] = rq; }
            }
        }
    }

    let mut groups: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    for &p in &ambiguous {
        let r = union_find_root(&mut parent, p);
        groups.entry(r).or_default().push(p);
    }
    let mut group_list: Vec<Vec<usize>> = groups.into_values().collect();
    for g in &mut group_list { g.sort_unstable(); }
    group_list.sort_by_key(|g| g[0]);

    for members in group_list {
        let (joint_lrt, _) = if members.len() == 1 {
            (out.lrt[members[0]], Vec::new())
        } else {
            cohort_drop_lrt(&members)
        };
        let rep = *members.iter().max_by(|&&a, &&b| {
            let ka = (cands[a].annotated, cands[a].rank, out.pooled_assigned_reads[a].to_bits(), -(cands[a].novel_junctions as i64), -(cands[a].novel_ends as i64));
            let kb = (cands[b].annotated, cands[b].rank, out.pooled_assigned_reads[b].to_bits(), -(cands[b].novel_junctions as i64), -(cands[b].novel_ends as i64));
            ka.0.cmp(&kb.0)
                .then_with(|| ka.1.cmp(&kb.1))
                .then_with(|| out.pooled_assigned_reads[a].total_cmp(&out.pooled_assigned_reads[b]))
                .then_with(|| ka.3.cmp(&kb.3))
                .then_with(|| ka.4.cmp(&kb.4))
                .then_with(|| b.cmp(&a))
        }).unwrap();
        let kp_fam = (0..k_samples).filter(|&k| members.iter().any(|&m| compats[k][m] > 0.0)).count().max(1);
        let delta_fam = delta + sample_df_penalty * (kp_fam - 1) as f64;
        let bar = if cands[rep].annotated {
            delta_fam * cfg.annotated_delta_scale
        } else {
            delta_fam - cands[rep].delta_shift
        };
        let fam_assigned_total: f64 = members.iter().map(|&m| out.pooled_assigned_reads[m]).sum();
        let fam_sample_assigned: Vec<f64> = (0..k_samples)
            .map(|k| members.iter().map(|&m| out.sample_assigned_reads[k][m]).sum())
            .collect();
        let fam_sample_theta: Vec<f64> = (0..k_samples)
            .map(|k| members.iter().map(|&m| out.sample_theta[k][m]).sum())
            .collect();
        let max_fam_theta = fam_sample_theta.iter().copied().fold(0.0_f64, f64::max);
        let theta_ok = cands[rep].annotated || max_fam_theta >= cfg.novel_min_theta;
        let reported = (joint_lrt > bar && theta_ok) || (members.len() == 1 && positional.contains(&members[0]) && theta_ok);
        let fid = out.families.len();
        if reported {
            for &m in &members {
                out.family[m] = Some(fid);
                out.tier[m] = if m == rep { TIER_REPRESENTATIVE } else { TIER_MEMBER };
            }
            out.pooled_assigned_reads_reported[rep] = fam_assigned_total;
            for k in 0..k_samples {
                out.sample_assigned_reads_reported[k][rep] = fam_sample_assigned[k];
                out.sample_theta_reported[k][rep] = fam_sample_theta[k];
            }
        }
        out.families.push(CohortFamily {
            members,
            joint_lrt,
            reported,
            representative: rep,
            assigned_reads_total: fam_assigned_total,
            sample_assigned_reads: fam_sample_assigned,
            sample_theta: fam_sample_theta,
        });
    }

    for &p in &support {
        if out.tier[p] == TIER_IDENTIFIED {
            out.pooled_assigned_reads_reported[p] = out.pooled_assigned_reads[p];
            for k in 0..k_samples {
                out.sample_assigned_reads_reported[k][p] = out.sample_assigned_reads[k][p];
                out.sample_theta_reported[k][p] = out.sample_theta[k][p];
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{identify, select_forced};
    use sprs::TriMat;

    fn mk_lik(cols: &[&[f64]], counts: &[f64], eps: f64, bg: &[f64]) -> LikMatrix {
        let mut tri = TriMat::new((counts.len(), cols.len()));
        for (p, col) in cols.iter().enumerate() {
            for (c, &v) in col.iter().enumerate() {
                if v > 0.0 { tri.add_triplet(c, p, v); }
            }
        }
        LikMatrix {
            mat: tri.to_csr(),
            counts: counts.to_vec(),
            n_reads: counts.iter().map(|n| *n as u32).collect(),
            noise_eps: eps,
            noise_q: bg.to_vec(),
        }
    }

    #[test]
    fn cohort_k1_matches_single_sample_exactly() {
        let lik = mk_lik(&[&[0.8, 0.2, 0.0], &[0.1, 0.4, 0.5], &[0.0, 0.0, 0.9]], &[50.0, 30.0, 20.0], 0.02, &[0.33, 0.33, 0.34]);
        let pens = [0.0, 4.0, 6.0];
        let scfg = SelectConfig::default();
        let s1 = select_forced(&lik, &pens, scfg, &[0]);
        let sc = cohort_select(&[&lik], &pens, scfg, &[0]);
        assert_eq!(s1.support, sc.support);
        assert!((s1.loglik - sc.total_loglik).abs() < 1e-8);

        let cands = vec![
            CandInfo { annotated: true, ..CandInfo::default() },
            CandInfo { annotated: false, ..CandInfo::default() },
            CandInfo { annotated: false, ..CandInfo::default() },
        ];
        let icfg = IdentifyConfig { intervals: false, delta: 2.3, ..IdentifyConfig::default() };
        let id1 = identify(&lik, &cands, &icfg);
        let idc = cohort_identify(&[&lik], &cands, &icfg, 0.5);
        assert_eq!(id1.tier, idc.tier);
        for p in 0..3 {
            assert!((id1.lrt[p] - idc.lrt[p]).abs() < 1e-7);
            assert!((id1.assigned_reads[p] - idc.sample_assigned_reads[0][p]).abs() < 1e-7);
        }
    }

    #[test]
    fn cohort_k2_pools_weak_replicates_and_preserves_differential_usage() {
        // Two replicates: isoform 0 is major, isoform 1 has weak signal in each replicate individually
        // (LRT ~ 2.0 < delta = 3.0), but together LRT ~ 4.0 > 3.5 -> cohort identifies both!
        // Isoform 1 also has different abundance in sample 0 vs sample 1 (DTU preserved).
        let bg = [0.5, 0.5];
        let l0 = mk_lik(&[&[0.95, 0.05], &[0.10, 0.90]], &[89.0, 11.0], 0.02, &bg);
        let l1 = mk_lik(&[&[0.95, 0.05], &[0.10, 0.90]], &[86.0, 14.0], 0.02, &bg);
        let cands = vec![
            CandInfo { annotated: true, ..CandInfo::default() },
            CandInfo { annotated: false, ..CandInfo::default() },
        ];
        let icfg = IdentifyConfig { intervals: false, delta: 4.5, min_unique: 0.0, ..IdentifyConfig::default() };
        let id0 = identify(&l0, &cands, &icfg);
        let id1 = identify(&l1, &cands, &icfg);
        assert_eq!(id0.tier[1], TIER_NONE, "single replicate 0 alone does not call isoform 1");
        assert_eq!(id1.tier[1], TIER_NONE, "single replicate 1 alone does not call isoform 1");

        let idc = cohort_identify(&[&l0, &l1], &cands, &icfg, 0.5);
        assert_eq!(idc.tier[0], TIER_IDENTIFIED);
        assert_eq!(idc.tier[1], TIER_IDENTIFIED, "cohort pools LRT across replicates to identify isoform 1");
        // Verify differential usage is preserved (sample 1 has higher theta[1] than sample 0).
        assert!(idc.sample_theta[1][1] > idc.sample_theta[0][1] + 0.02);
    }

    #[test]
    fn cohort_k2_handles_condition_specific_isoform_cleanly() {
        // Isoform 1 is expressed ONLY in sample 0 (zero compatible reads in sample 1).
        let l0 = mk_lik(&[&[1.0, 0.0], &[0.0, 1.0]], &[50.0, 50.0], 0.01, &[0.5, 0.5]);
        let l1 = mk_lik(&[&[1.0], &[0.0]], &[100.0], 0.01, &[1.0]);
        let cands = vec![
            CandInfo { annotated: true, ..CandInfo::default() },
            CandInfo { annotated: false, ..CandInfo::default() },
        ];
        let icfg = IdentifyConfig { intervals: false, delta: 2.5, novel_min_theta: 0.01, ..IdentifyConfig::default() };
        let idc = cohort_identify(&[&l0, &l1], &cands, &icfg, 0.5);
        assert_eq!(idc.tier[0], TIER_IDENTIFIED);
        assert_eq!(idc.tier[1], TIER_IDENTIFIED);
        assert!(idc.sample_assigned_reads[0][1] > 45.0);
        assert_eq!(idc.sample_assigned_reads[1][1], 0.0);
    }

    #[test]
    fn replicate_map_em_stabilizes_noisy_replicate_and_leaves_uncoupled_untouched() {
        // True ratio is 50/50. Sample 0 is deep (500/500), Sample 1 is shallow & noisy (8/2),
        // Sample 2 is a distinct condition (10/90) with empty affinity list -> must stay untouched!
        let bg = [0.5, 0.5];
        let l0 = mk_lik(&[&[0.99, 0.01], &[0.01, 0.99]], &[500.0, 500.0], 0.01, &bg);
        let l1 = mk_lik(&[&[0.99, 0.01], &[0.01, 0.99]], &[8.0, 2.0], 0.01, &bg);
        let l2 = mk_lik(&[&[0.99, 0.01], &[0.01, 0.99]], &[10.0, 90.0], 0.01, &bg);
        let cands = vec![
            CandInfo { annotated: true, ..CandInfo::default() },
            CandInfo { annotated: true, ..CandInfo::default() },
        ];
        let icfg = IdentifyConfig { intervals: false, delta: 2.0, ..IdentifyConfig::default() };
        let mut id = cohort_identify(&[&l0, &l1, &l2], &cands, &icfg, 0.5);
        let s1_before = id.sample_theta[1][0];
        let s2_before = id.sample_theta[2][0];
        // Sample 0 & 1 coupled with eta=5.0; Sample 2 has empty affinity (distinct condition).
        let aff = vec![vec![(1, 5.0)], vec![(0, 5.0)], vec![]];
        apply_replicate_map_em(&[&l0, &l1, &l2], &mut id, &aff, 200);
        // Sample 1 should shrink toward 0.5 from ~0.80 (closer to true 0.50).
        assert!(id.sample_theta[1][0] < s1_before - 0.05 && id.sample_theta[1][0] > 0.55);
        // Sample 2 (distinct condition, empty affinity) must be strictly untouched!
        assert!((id.sample_theta[2][0] - s2_before).abs() < 1e-12);
        // Per-sample read conservation holds cleanly.
        let sum1: f64 = id.sample_assigned_reads[1].iter().sum::<f64>() + id.sample_background_reads[1];
        assert!((sum1 - 10.0).abs() < 1e-6);
    }
}
