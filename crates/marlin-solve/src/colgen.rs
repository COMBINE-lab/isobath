//! Column generation: builds a small set of candidate transcripts for a locus by repeatedly
//! pricing (`crate::pricing`) at the current fit, instead of enumerating every source-to-sink path.
//!
//! The master problem is the same penalized mixture as the explicit solver, restricted to the
//! generated columns; the pricing oracle answers "is there any path outside the active set whose
//! inclusion improves the fit", which is the linear-minimization oracle of Frank-Wolfe. A candidate
//! is accepted only if the exact one-dimensional gain along the Frank-Wolfe direction exceeds its
//! structural penalty, so a column is never added on the strength of the DP's upper bound alone.
//!
//! The active set is then handed to the ordinary model selection (`select_forced`), so everything
//! downstream of candidate generation is identical to the enumerated solver.

use marlin_graph::{Path, SpliceGraph};
use marlin_likelihood::{path_layout, EndModel, LikMatrix, LikelihoodModel};
use marlin_reads::ReadClass;

use crate::pricing::{price, price_k, PriceConfig, PricingCtx};
use crate::{em_fit, select_forced, EmConfig, SelectConfig};

#[derive(Clone, Copy, Debug)]
pub struct ColgenConfig {
    /// Maximum pricing rounds.
    pub max_rounds: usize,
    /// Candidates examined per round (the DP's best path per sink, by value).
    pub k_best: usize,
    /// EM budget for the master problem between rounds.
    pub em: EmConfig,
    /// Hard cap on the number of columns.
    pub max_columns: usize,
    /// Minimum exact Frank-Wolfe gain (nats) for a column to enter the active set during the
    /// unpenalized phase. The penalized model selection trims the set afterwards, so this is a
    /// numerical floor, not a model decision.
    pub min_gain: f64,
    /// Repair phase: a column priced at the *penalized* solution enters when its gain exceeds this
    /// fraction of its own penalty (the penalized objective then improves by adding it).
    pub repair_frac: f64,
    /// Maximum pricing calls in one repair round (1 at the solution plus one per dropped path).
    pub max_swap_prices: usize,
    pub price: PriceConfig,
}

impl Default for ColgenConfig {
    fn default() -> Self {
        Self {
            max_rounds: 64,
            k_best: 8,
            em: EmConfig { max_iter: 300, tol: 1e-9, free_eps: false, eps_max: 0.5 },
            max_columns: 400,
            min_gain: 1e-3,
            repair_frac: 0.5,
            max_swap_prices: 12,
            price: PriceConfig::default(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ColgenStats {
    pub rounds: usize,
    pub pricing_calls: usize,
    pub max_states: usize,
    pub truncated: bool,
    /// Final first-order gap `max_p (g_p − λ_J J_p) − base`, in nats per unit of θ mass. A value
    /// at or below the per-column penalty certifies (to first order, up to the DP's clipping
    /// slack) that no further single column improves the penalized objective.
    pub final_gap: f64,
    /// Largest exact gain that was rejected because it did not pay its penalty.
    pub best_rejected_gain: f64,
    /// Columns added by the repair phase (priced at the penalized solution).
    pub repaired: usize,
}

/// Result of the generation phase: the active set plus diagnostics.
pub struct Columns {
    pub paths: Vec<Path>,
    pub stats: ColgenStats,
}

/// Generates candidate transcripts for one locus.
///
/// * `seed` — paths that are always in the active set (annotated transcripts).
/// * `make_lik` — builds the likelihood matrix with the locus's background for a given path set.
/// * `penalty_of` — structural penalty of a path (λ0 plus λ_J per novel junction), used as the
///   acceptance threshold.
#[allow(clippy::too_many_arguments)]
pub fn generate_columns(
    graph: &SpliceGraph,
    ctx: &PricingCtx,
    classes: &[ReadClass],
    em: &EndModel,
    seed: &[Path],
    make_lik: &dyn Fn(&[Path]) -> LikMatrix,
    penalty_of: &dyn Fn(&Path) -> f64,
    cfg: ColgenConfig,
) -> Columns {
    let mut paths: Vec<Path> = seed.to_vec();
    let mut stats = ColgenStats::default();
    let counts: Vec<f64> = classes.iter().map(|c| c.count).collect();
    let seg_len = |s: u32| ctx.graph.seg_len[s as usize];
    let model = LikelihoodModel::L1(*em);
    // Column of the likelihood matrix for one path.
    let column = |p: &Path| -> Vec<f64> {
        let (prefix, total) = path_layout(p, &seg_len);
        classes
            .iter()
            .map(|c| {
                c.weighted_chains()
                    .iter()
                    .map(|(ch, share)| share * model.prob(ch, c.polya, c.at_start, c.at_end, c.start_off as f64, c.end_off as f64, p, &prefix, total))
                    .sum()
            })
            .collect()
    };

    // Weights and mixture density of a fit; `theta` is indexed like `paths`.
    let weights = |lik: &LikMatrix, theta: &[f64]| -> (Vec<f64>, Vec<f64>, f64) {
        let eps = lik.noise_eps;
        let mut y = vec![0.0; classes.len()];
        let mut base = 0.0;
        for c in 0..lik.n_classes() {
            let sig: f64 = (1.0 - eps) * lik.mat.outer_view(c).map(|r| r.iter().map(|(p, v)| theta[p] * v).sum::<f64>()).unwrap_or(0.0);
            y[c] = sig + eps * lik.noise_q[c];
            if y[c] > 0.0 {
                base += counts[c] * sig / y[c];
            }
        }
        let w: Vec<f64> = (0..classes.len()).map(|c| if y[c] > 0.0 { counts[c] * (1.0 - eps) / y[c] } else { 0.0 }).collect();
        (w, y, base)
    };

    for round in 0..cfg.max_rounds {
        stats.rounds = round + 1;
        let lik = make_lik(&paths);
        let eps = lik.noise_eps;
        let support: Vec<usize> = if paths.is_empty() { Vec::new() } else { lik.supported_paths() };
        let theta_u = if support.is_empty() { vec![0.0; paths.len()] } else { em_fit(&lik, &support, None, cfg.em).theta };
        let (w, y, base) = weights(&lik, &theta_u);

        // Three pricing directions per round. The Frank-Wolfe weights `n_c (1−ε)/y_c` are the
        // gradient, but they are dominated by classes the current mixture barely explains, so on
        // their own they propose fragments that fit one rare class and never the abundant
        // transcript that explains many. The coverage direction (`n_c`, the best single transcript
        // for the whole locus) and the residual direction (`n_c` weighted by the posterior share
        // still attributed to the background) supply exactly those.
        let w_cov: Vec<f64> = counts.clone();
        let w_res: Vec<f64> = (0..classes.len()).map(|c| if y[c] > 0.0 { counts[c] * eps * lik.noise_q[c] / y[c] } else { counts[c] }).collect();
        let mut added = 0usize;
        let mut round_gap = f64::NEG_INFINITY;
        for (di, wv) in [&w, &w_cov, &w_res].into_iter().enumerate() {
            if di > 0 && round > 0 && added > 0 {
                break; // the gradient direction is doing the work; save the extra DP calls
            }
            let priced = price_k(ctx, wv, cfg.price, cfg.k_best);
            stats.pricing_calls += 1;
            for cand in &priced {
                stats.max_states = stats.max_states.max(cand.states);
                stats.truncated |= cand.truncated;
                if di == 0 {
                    round_gap = round_gap.max(cand.value - base);
                }
                if paths.contains(&cand.path) || paths.len() >= cfg.max_columns {
                    continue;
                }
                let gain = fw_gain(&counts, &y, &column(&cand.path), eps, &lik.noise_q);
                if gain > cfg.min_gain {
                    paths.push(cand.path.clone());
                    added += 1;
                } else {
                    stats.best_rejected_gain = stats.best_rejected_gain.max(gain);
                }
            }
        }
        if round_gap.is_finite() {
            stats.final_gap = round_gap;
        }
        if added > 0 {
            continue;
        }

        // Repair phase. The unpenalized active set need not contain the penalized optimum's
        // support: a path can be worth its penalty only once a *different* path is dropped. So we
        // price at the penalized solution, and additionally at each leave-one-out refit of that
        // solution — the latter asks "what is the best replacement for this transcript over the
        // whole path space", which is the swap move of the local search, priced exactly.
        let pens: Vec<f64> = paths.iter().map(penalty_of).collect();
        let sel = select_forced(&lik, &pens, SelectConfig { init_support: paths.len().clamp(40, 200), ..SelectConfig::default() }, &[]);
        let mut fits: Vec<Vec<f64>> = vec![sel.theta.clone()];
        for &drop in &sel.support {
            let rest: Vec<usize> = sel.support.iter().copied().filter(|&p| p != drop).collect();
            if rest.is_empty() {
                fits.push(vec![0.0; paths.len()]);
            } else {
                fits.push(em_fit(&lik, &rest, Some(&sel.theta), cfg.em).theta);
            }
            if fits.len() > cfg.max_swap_prices {
                break;
            }
        }
        for (k, theta_s) in fits.iter().enumerate() {
            let (w_s, y_s, _) = weights(&lik, theta_s);
            let priced_s = price_k(ctx, &w_s, cfg.price, cfg.k_best);
            stats.pricing_calls += 1;
            for cand in &priced_s {
                stats.max_states = stats.max_states.max(cand.states);
                stats.truncated |= cand.truncated;
                if paths.contains(&cand.path) || paths.len() >= cfg.max_columns {
                    continue;
                }
                let gain = fw_gain(&counts, &y_s, &column(&cand.path), eps, &lik.noise_q);
                // At the penalized solution a column must pay its way; a replacement for a dropped
                // transcript only has to be a real improvement over the reduced fit.
                let bar = if k == 0 { cfg.repair_frac * penalty_of(&cand.path).max(0.0) } else { cfg.min_gain };
                if gain > bar {
                    paths.push(cand.path.clone());
                    added += 1;
                    stats.repaired += 1;
                } else {
                    stats.best_rejected_gain = stats.best_rejected_gain.max(gain);
                }
            }
        }
        if added == 0 {
            break;
        }
    }
    // Keep only paths the graph actually contains (seeds are already checked by the caller) and
    // deduplicate, preserving order so that the seeds come first.
    paths.retain(|p| graph.contains_path(p));
    Columns { paths, stats }
}

/// Maximum over `t ∈ [0, 1]` of `Σ_c n_c log(1 + t δ_c / y_c)` with
/// `δ_c = (1−ε) L_cp − (y_c − ε q_c)`: the exact log-likelihood gain of moving mass `t` from the
/// current mixture onto a single new column. The function is concave with a closed-form
/// derivative, so a short bisection on the derivative is exact to machine precision.
pub fn fw_gain(counts: &[f64], y: &[f64], col: &[f64], eps: f64, noise_q: &[f64]) -> f64 {
    let d: Vec<f64> = (0..counts.len()).map(|c| if y[c] > 0.0 { ((1.0 - eps) * col[c] - (y[c] - eps * noise_q[c])) / y[c] } else { 0.0 }).collect();
    let g = |t: f64| -> f64 {
        let mut s = 0.0;
        for c in 0..counts.len() {
            if counts[c] == 0.0 {
                continue;
            }
            let z = 1.0 + t * d[c];
            if z <= 0.0 {
                return f64::NEG_INFINITY;
            }
            s += counts[c] * z.ln();
        }
        s
    };
    let dg = |t: f64| -> f64 {
        let mut s = 0.0;
        for c in 0..counts.len() {
            if counts[c] == 0.0 {
                continue;
            }
            let z = 1.0 + t * d[c];
            if z <= 0.0 {
                return f64::NEG_INFINITY;
            }
            s += counts[c] * d[c] / z;
        }
        s
    };
    if dg(0.0) <= 0.0 {
        return 0.0;
    }
    // Largest feasible step (every 1 + t d_c must stay positive).
    let mut hi = 1.0f64;
    for c in 0..counts.len() {
        if counts[c] > 0.0 && d[c] < 0.0 {
            hi = hi.min(-1.0 / d[c] * (1.0 - 1e-9));
        }
    }
    if dg(hi) >= 0.0 {
        return g(hi).max(0.0);
    }
    let (mut lo, mut hi) = (0.0f64, hi);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if dg(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    g(0.5 * (lo + hi)).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{select_forced, PenaltyConfig, SelectConfig};
    use marlin_graph::{EdgeKind, Segment};

    fn class(chain: Vec<u32>, count: f64, at_start: bool, at_end: bool) -> ReadClass {
        ReadClass { chain, gstart_q: 0, gend_q: 0, polya: false, count, n_reads: count as u32, alts: vec![], err_alts: vec![], junction_error: 0.0, at_start, at_end, start_off: 10, end_off: 10 }
    }

    /// A locus whose exhaustive path set is small enough to compare against.
    fn locus() -> (SpliceGraph, Vec<ReadClass>) {
        let segs: Vec<Segment> = (0..7).map(|i| Segment { id: i, start: i as i64 * 700, end: i as i64 * 700 + 400 }).collect();
        let mut g = SpliceGraph::new(segs);
        for i in 0..6u32 {
            g.add_edge(i, i + 1, EdgeKind::Junction { annotated: true });
        }
        g.add_edge(0, 2, EdgeKind::Junction { annotated: false });
        g.add_edge(2, 5, EdgeKind::Junction { annotated: false });
        g.add_edge(1, 3, EdgeKind::Junction { annotated: false });
        g.add_source(0, true);
        g.add_source(1, false);
        g.add_sink(5, false);
        g.add_sink(6, true);
        // Reads from 0-1-2-3-4-5-6 (dominant) and from the skip path 0-2-5-6.
        let classes = vec![
            class(vec![0, 1, 2, 3], 40.0, true, false),
            class(vec![3, 4, 5, 6], 35.0, false, true),
            class(vec![0, 1, 2, 3, 4, 5, 6], 20.0, true, true),
            class(vec![0, 2, 5], 18.0, true, false),
            class(vec![0, 2, 5, 6], 12.0, true, true),
            class(vec![1, 3, 4], 3.0, false, false),
        ];
        (g, classes)
    }

    #[test]
    fn columns_reproduce_the_enumerated_selection() {
        let (g, classes) = locus();
        let export = g.export();
        let em = EndModel { t5: 0.4, t3: 0.2, polya_sens: 0.8, polya_fp: 0.05, scale5: 800.0, scale3: 1200.0, k5: None, k3: None };
        let seg_len: Vec<f64> = (0..7).map(|_| 400.0).collect();
        let make_lik = |ps: &[Path]| LikMatrix::build(&LikelihoodModel::L1(em), &classes, ps, &|s| seg_len[s as usize]).with_uniform_noise(0.02);
        let n: f64 = classes.iter().map(|c| c.count).sum();
        let pen = PenaltyConfig { lambda_junction: 1.0, ..PenaltyConfig::bic(n) };
        let penalty_of = |p: &Path| {
            let nv = g.path_novelty(p);
            pen.lambda0 + pen.lambda_junction * nv.novel_junctions as f64
        };
        let ctx = PricingCtx::new(&export, &classes, &em);
        // Seed with the annotated transcript only.
        let annotated = vec![Path(vec![0, 1, 2, 3, 4, 5, 6])];
        let cols = generate_columns(&g, &ctx, &classes, &em, &annotated, &make_lik, &penalty_of, ColgenConfig::default());
        assert!(cols.paths.len() >= 2, "column generation found nothing: {:?}", cols.paths);
        assert!(cols.paths.contains(&Path(vec![0, 2, 5, 6])), "missed the skip isoform: {:?}", cols.paths);

        // Selection on the generated columns must match selection on the full enumeration.
        let all = g.enumerate_paths(10_000).unwrap();
        let sel_full = {
            let lik = make_lik(&all);
            let pens: Vec<f64> = all.iter().map(&penalty_of).collect();
            let s = select_forced(&lik, &pens, SelectConfig::default(), &[]);
            let mut v: Vec<Path> = s.support.iter().map(|&i| all[i].clone()).collect();
            v.sort();
            v
        };
        let sel_cols = {
            let lik = make_lik(&cols.paths);
            let pens: Vec<f64> = cols.paths.iter().map(&penalty_of).collect();
            let s = select_forced(&lik, &pens, SelectConfig::default(), &[]);
            let mut v: Vec<Path> = s.support.iter().map(|&i| cols.paths[i].clone()).collect();
            v.sort();
            v
        };
        assert_eq!(sel_cols, sel_full, "columns {:?}", cols.paths);
        assert!(cols.paths.len() < all.len());
    }

    #[test]
    fn fw_gain_is_zero_for_a_column_already_explained() {
        let counts = vec![10.0, 5.0];
        let y = vec![0.5, 0.25];
        let noise_q = vec![0.1, 0.1];
        let eps = 0.0;
        // A column equal to the current mixture gives no gain.
        let col = vec![0.5, 0.25];
        assert!(fw_gain(&counts, &y, &col, eps, &noise_q) < 1e-12);
        // A column that explains class 0 much better does.
        let col2 = vec![0.9, 0.1];
        assert!(fw_gain(&counts, &y, &col2, eps, &noise_q) > 0.1);
    }
}

/// An upper bound on what any transcript outside the active set could contribute.
#[derive(Clone, Copy, Debug, Default)]
pub struct Certificate {
    /// Upper bound on `max_p [gain(p) − λ_J J_p]` over *every* path of the graph, where `gain(p)`
    /// is the exact increase in log-likelihood from admitting `p` at its best mixture weight.
    pub bound: f64,
    /// The bar a new transcript must clear to be selected.
    pub lambda0: f64,
    /// True when `bound ≤ lambda0`: no transcript outside the active set, enumerated or not, can
    /// improve the penalized objective.
    pub certified: bool,
    /// Tangent point that produced the bound, as a fraction of the way from the fitted mixture's
    /// per-class likelihood to the largest one attainable.
    pub tangent: f64,
    /// Number of pricing calls spent on the certificate.
    pub calls: usize,
}

/// Certifies that no path outside the active set improves the penalized objective.
///
/// Admitting a path `p` at weight `γ` changes the log-likelihood by
/// `Σ_c n_c log(1 + γ u_c)` with `u_c = (1−ε)(L_cp − S_c) / y_c`, where `S_c` is the fitted
/// mixture's likelihood for class `c`. Dropping the classes the new path explains *worse* and
/// taking `γ = 1` gives `gain(p) ≤ Σ_c φ_c(L_cp)` with `φ_c(L) = n_c log(1 + (1−ε)(L − S_c)/y_c)`
/// for `L > S_c` and zero below, a sum of concave increasing functions of the per-class likelihood.
///
/// The pricing dynamic program maximizes objectives *linear* in those likelihoods, exactly and over
/// the whole path space. A concave function lies below each of its tangents, so for any tangent
/// point `L0_c` the affine function `a_c + b_c L` with `b_c = φ'_c(L0_c)` and
/// `a_c = max(0, φ_c(L0_c) − b_c L0_c)` majorizes `φ_c` everywhere on `[0, Lmax]`. Hence
///
/// ```text
/// max_p [gain(p) − λ_J J_p]  ≤  Σ_c a_c  +  max_p [Σ_c b_c L_cp − λ_J J_p]
/// ```
///
/// and the right-hand side is one pricing call plus a constant. Every tangent point yields a valid
/// bound, so several are tried and the smallest is kept. The tangent at `L0_c = S_c` reproduces the
/// first-order Frank-Wolfe gap, which is valid but weak because it ignores the saturation of the
/// logarithm; tangents nearer the largest attainable likelihood are far tighter.
///
/// `sig[c]` is `(1−ε) S_c` and `y[c]` is the fitted mixture density, both as used by the pricing
/// weights. `l_max` is an upper bound on any single class likelihood (1.0 is always safe).
pub fn certify(
    ctx: &PricingCtx,
    counts: &[f64],
    sig: &[f64],
    y: &[f64],
    eps: f64,
    lambda0: f64,
    l_max: f64,
    cfg: PriceConfig,
) -> Certificate {
    let n = counts.len();
    let mut best = Certificate { bound: f64::INFINITY, lambda0, certified: false, tangent: f64::NAN, calls: 0 };
    let w = 1.0 - eps;
    for &t in &[0.0f64, 0.05, 0.15, 0.35, 0.6, 1.0] {
        let mut a_sum = 0.0;
        let mut b = vec![0.0; n];
        for c in 0..n {
            if counts[c] <= 0.0 || y[c] <= 0.0 || w <= 0.0 {
                continue;
            }
            let s_c = sig[c] / w; // the fitted mixture's likelihood for this class
            if s_c >= l_max {
                continue; // nothing can explain this class better
            }
            let l0 = s_c + t * (l_max - s_c);
            // φ_c(L0) and φ'_c(L0).
            let denom = y[c] + w * (l0 - s_c);
            if denom <= 0.0 {
                continue;
            }
            let phi = counts[c] * (denom / y[c]).ln();
            let slope = counts[c] * w / denom;
            let a = phi - slope * l0;
            // The affine majorant `a_c + b_c L` must be turned into one through the origin, because
            // the dynamic program accumulates a weight times the likelihood for each class the path
            // explains and has no place to put a per-class constant. A negative intercept folds into
            // the slope without loss, since `L ≤ l_max` gives `a_c ≤ (a_c / l_max) L`. This is what
            // recovers the subtraction of the current fit's own contribution, and it is the
            // difference between a bound that certifies nothing and one that certifies most loci.
            // A positive intercept has no such rewriting and is charged to the constant term.
            if a < 0.0 {
                b[c] = slope + a / l_max;
            } else {
                b[c] = slope;
                a_sum += a;
            }
        }
        let priced = price(ctx, &b, cfg);
        best.calls += 1;
        let Some(p) = priced else { continue };
        if p.truncated {
            continue; // a truncated DP is not an upper bound over the whole space
        }
        let bound = a_sum + p.value;
        if bound < best.bound {
            best.bound = bound;
            best.tangent = t;
        }
    }
    best.certified = best.bound <= lambda0;
    best
}
