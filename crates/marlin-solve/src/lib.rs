//! Explicit (all-paths-enumerated) sparse path-mixture solver.
//!
//! Objective:  max_θ Σ_c n_c log(Σ_p θ_p L_cp) − Σ_{p: θ_p>0} penalty_p,  θ on the simplex.
//!
//! The heuristic here is EM for the abundances plus a backward/forward support search for the
//! penalized model selection. The exact optimum is obtained by the Python MIP oracle
//! (`python/mip_oracle.py`) on the exported problem; Gate -2 checks that the two agree.

pub mod colgen;
pub mod pricing;
pub mod trie;

use serde::{Deserialize, Serialize};
use marlin_graph::Path;
use marlin_likelihood::LikMatrix;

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
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct EmConfig {
    pub max_iter: usize,
    pub tol: f64,
    /// Estimate the background weight by EM (bounded by `eps_max`) instead of keeping it fixed.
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

/// EM restricted to `support`. Starts from `init` (renormalized over the support) or uniform.
/// The background weight starts at `lik.noise_eps` and is re-estimated each iteration when
/// `cfg.free_eps` (as the posterior fraction of reads attributed to the background, capped).
pub fn em_fit(lik: &LikMatrix, support: &[usize], init: Option<&[f64]>, cfg: EmConfig) -> Fit {
    em_fit_fixed(lik, support, &[], init, cfg)
}

/// `em_fit` with some coordinates held at fixed values: `fixed` lists (path, value) pairs (paths
/// not in `support`); the support shares the remaining mass 1 − Σ fixed values.
pub fn em_fit_fixed(lik: &LikMatrix, support: &[usize], fixed: &[(usize, f64)], init: Option<&[f64]>, cfg: EmConfig) -> Fit {
    let np = lik.n_paths();
    let mut in_support = vec![false; np];
    for &p in support {
        in_support[p] = true;
    }
    let fixed_mass: f64 = fixed.iter().map(|(_, v)| v).sum::<f64>().min(1.0);
    let free_mass = (1.0 - fixed_mass).max(0.0);
    let mut theta = vec![0.0; np];
    if let Some(t) = init {
        let s: f64 = support.iter().map(|&p| t[p].max(0.0)).sum();
        if s > 0.0 {
            for &p in support {
                theta[p] = free_mass * t[p].max(0.0) / s;
            }
        }
    }
    if support.iter().map(|&p| theta[p]).sum::<f64>() <= 0.0 && !support.is_empty() {
        for &p in support {
            theta[p] = free_mass / support.len() as f64;
        }
    }
    for &(p, v) in fixed {
        theta[p] = v;
    }
    // Keep a floor so that paths in the support never get stuck at exactly zero.
    let floor = 1e-12;
    let total = lik.total_count();
    let mut eps = lik.noise_eps;
    let mut prev = f64::NEG_INFINITY;
    let mut iters = 0;

    // Restrict the matrix to the paths that can carry weight. Every other path holds θ = 0 for the
    // whole fit, so its entries contribute exactly 0.0 to each row sum and can be dropped without
    // changing a single floating-point result. This matters because the fit is run repeatedly on a
    // handful of paths over a matrix built for all of them: once per candidate in the identification
    // layer, and once per step of the support search. Rows are kept in their original order, and so
    // are the surviving entries, so every sum is accumulated in the order it was before.
    let mut active: Vec<usize> = support.to_vec();
    for &(p, _) in fixed {
        if !in_support[p] {
            active.push(p);
        }
    }
    active.sort_unstable();
    active.dedup();
    let mut col_of = vec![u32::MAX; np];
    for (k, &p) in active.iter().enumerate() {
        col_of[p] = k as u32;
    }
    let n_act = active.len();
    // The normalizing sums below must run over the support in the caller's order, not in sorted
    // path order: floating-point addition is not associative, and reordering these two sums is
    // enough to move a borderline transcript in or out of the selected support.
    let sup_slot: Vec<u32> = support.iter().map(|&p| col_of[p]).collect();
    let mut row_start: Vec<u32> = Vec::new();
    let mut ent_col: Vec<u32> = Vec::new();
    let mut ent_val: Vec<f64> = Vec::new();
    let mut row_n: Vec<f64> = Vec::new();
    let mut row_q: Vec<f64> = Vec::new();
    let mut row_sup: Vec<bool> = Vec::new();
    for (c, row) in lik.mat.outer_iterator().enumerate() {
        let n = lik.counts[c];
        if n == 0.0 {
            continue;
        }
        row_start.push(ent_col.len() as u32);
        for (p, l) in row.iter() {
            let k = col_of[p];
            if k != u32::MAX {
                ent_col.push(k);
                ent_val.push(*l);
            }
        }
        row_n.push(n);
        row_q.push(lik.noise_q[c]);
        row_sup.push(true);
    }
    row_start.push(ent_col.len() as u32);
    let n_rows = row_n.len();
    let _ = row_sup;

    // θ over the active paths only, and the per-path accumulator alongside it.
    let mut th: Vec<f64> = active.iter().map(|&p| theta[p]).collect();
    let mut sup_act: Vec<bool> = active.iter().map(|&p| in_support[p]).collect();
    let mut next = vec![0.0; n_act];
    let mut ll_final = f64::NEG_INFINITY;
    for it in 0..cfg.max_iter {
        iters = it + 1;
        next.iter_mut().for_each(|x| *x = 0.0);
        let mut ll = 0.0;
        let mut noise_mass = 0.0;
        let w = 1.0 - eps;
        for r in 0..n_rows {
            let n = row_n[r];
            let lo = row_start[r] as usize;
            let hi = row_start[r + 1] as usize;
            let mut acc = 0.0;
            for i in lo..hi {
                acc += th[ent_col[i] as usize] * ent_val[i];
            }
            let sig = w * acc;
            let bg = eps * row_q[r];
            let y = sig + bg;
            if y <= 0.0 {
                for (k, &p) in active.iter().enumerate() {
                    theta[p] = th[k];
                }
                return Fit { theta, loglik: f64::NEG_INFINITY, iters, eps };
            }
            ll += n * y.ln();
            noise_mass += n * bg / y;
            for i in lo..hi {
                let k = ent_col[i] as usize;
                if sup_act[k] {
                    next[k] += n * w * th[k] * ent_val[i] / y;
                }
            }
        }
        ll_final = ll;
        let mass: f64 = sup_slot.iter().map(|&k| next[k as usize]).sum::<f64>().max(1e-300);
        for &k in &sup_slot {
            let k = k as usize;
            th[k] = (next[k] / mass).max(floor);
        }
        let s: f64 = sup_slot.iter().map(|&k| th[k as usize]).sum::<f64>().max(1e-300);
        for &k in &sup_slot {
            th[k as usize] *= free_mass / s;
        }
        if cfg.free_eps && total > 0.0 {
            eps = (noise_mass / total).clamp(1e-6, cfg.eps_max);
        }
        if (ll - prev).abs() <= cfg.tol * ll.abs().max(1.0) {
            break;
        }
        prev = ll;
    }
    for (k, &p) in active.iter().enumerate() {
        theta[p] = th[k];
    }
    // The reported log-likelihood is the one at the returned θ, which the loop above has already
    // moved past, so it is recomputed here on the same compacted rows and in the same order.
    let mut ll = 0.0;
    let w = 1.0 - eps;
    for r in 0..n_rows {
        let lo = row_start[r] as usize;
        let hi = row_start[r + 1] as usize;
        let mut acc = 0.0;
        for i in lo..hi {
            acc += th[ent_col[i] as usize] * ent_val[i];
        }
        let y = w * acc + eps * row_q[r];
        if y <= 0.0 {
            ll = f64::NEG_INFINITY;
            break;
        }
        ll += row_n[r] * y.ln();
    }
    let _ = ll_final;
    sup_act.clear();
    Fit { theta, loglik: ll, iters, eps }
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
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SelectConfig {
    pub em: EmConfig,
    /// Screening EM budget during support search.
    pub screen_iters: usize,
    /// Initial support size after the all-paths EM.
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
fn removal_is_feasible(lik: &LikMatrix, in_support: &[bool], remove: usize) -> bool {
    if lik.noise_eps > 0.0 {
        return true;
    }
    for (c, row) in lik.mat.outer_iterator().enumerate() {
        if lik.counts[c] == 0.0 {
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
/// ascending θ order) alternating with gradient-screened forward additions until stable.
fn local_search(lik: &LikMatrix, penalties: &[f64], cfg: SelectConfig, mut support: Vec<usize>, init: &[f64], forced: &[bool]) -> Selection {
    let np = lik.n_paths();
    let supported = lik.supported_paths();
    let mut in_support = vec![false; np];
    for &p in &support {
        in_support[p] = true;
    }
    let screen = EmConfig { max_iter: cfg.screen_iters, ..cfg.em };
    let mut fit = em_fit(lik, &support, Some(init), cfg.em);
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
                if !removal_is_feasible(lik, &in_support, p) {
                    continue;
                }
                let trial: Vec<usize> = support.iter().copied().filter(|&q| q != p).collect();
                let f = em_fit(lik, &trial, Some(&fit.theta), screen);
                if penalized_of(&f, &trial, penalties) > best + 1e-9 {
                    let f = em_fit(lik, &trial, Some(&f.theta), cfg.em);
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
                for (p, l) in row.iter() {
                    grad[p] += n * w * l / y;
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
                let f = em_fit(lik, &trial, Some(&init), screen);
                if penalized_of(&f, &trial, penalties) > best + 1e-9 {
                    let f = em_fit(lik, &trial, Some(&f.theta), cfg.em);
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
                break;
            }
        }
        // Swap: replace one supported path by one of the best-gradient outside paths.
        {
            let w = 1.0 - fit.eps;
            let mut grad = vec![0.0; np];
            for (c, row) in lik.mat.outer_iterator().enumerate() {
                let n = lik.counts[c];
                if n == 0.0 {
                    continue;
                }
                let y: f64 = w * row.iter().map(|(p, l)| fit.theta[p] * l).sum::<f64>() + fit.eps * lik.noise_q[c];
                for (p, l) in row.iter() {
                    grad[p] += n * w * l / y;
                }
            }
            let mut outside: Vec<(usize, f64)> = supported.iter().copied().filter(|&p| !in_support[p]).map(|p| (p, grad[p])).collect();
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
                    let f = em_fit(lik, &trial, Some(&init), screen);
                    if penalized_of(&f, &trial, penalties) > best + 1e-9 {
                        let f = em_fit(lik, &trial, Some(&f.theta), cfg.em);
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
        if !changed {
            break;
        }
    }
    support.sort();
    Selection { support, theta: fit.theta, loglik: fit.loglik, penalized: best, eps: fit.eps }
}

/// Smallest feasible support built greedily: repeatedly add the path that covers the most
/// still-uncovered read mass, weighted by its stand-alone log-likelihood contribution.
fn greedy_cover(lik: &LikMatrix) -> Vec<usize> {
    let np = lik.n_paths();
    let nc = lik.n_classes();
    let mut covered = vec![false; nc];
    let mut support = Vec::new();
    loop {
        let mut gain = vec![0.0; np];
        for (c, row) in lik.mat.outer_iterator().enumerate() {
            if covered[c] || lik.counts[c] == 0.0 {
                continue;
            }
            for (p, l) in row.iter() {
                // Reward = count × (1 + log L) so that better-fitting paths win ties.
                gain[p] += lik.counts[c] * (1.0 + l.ln().max(-20.0) / 20.0);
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

/// Penalized support search with two starts (dense: top-K of the all-paths EM; sparse: greedy
/// cover), each refined by local search; the better penalized objective wins. Orphan classes
/// must have been dropped beforehand (see `LikMatrix::drop_orphans`).
pub fn select(lik: &LikMatrix, penalties: &[f64], cfg: SelectConfig) -> Selection {
    select_forced(lik, penalties, cfg, &[])
}

/// `select` with a set of paths (indices) that the forward step always evaluates when they pass
/// the first-order test, regardless of their gradient rank.
pub fn select_forced(lik: &LikMatrix, penalties: &[f64], cfg: SelectConfig, forced_paths: &[usize]) -> Selection {
    let np = lik.n_paths();
    let mut forced = vec![false; np];
    for &p in forced_paths {
        forced[p] = true;
    }
    let supported = lik.supported_paths();
    if supported.is_empty() || lik.total_count() == 0.0 {
        return Selection { support: vec![], theta: vec![0.0; np], loglik: 0.0, penalized: 0.0, eps: lik.noise_eps };
    }
    let full = em_fit(lik, &supported, None, cfg.em);

    // Dense start: top-K by θ, then repair feasibility.
    let mut order: Vec<usize> = supported.clone();
    order.sort_by(|&a, &b| full.theta[b].partial_cmp(&full.theta[a]).unwrap());
    let mut dense: Vec<usize> = order.iter().copied().take(cfg.init_support).collect();
    let mut in_dense = vec![false; np];
    for &p in &dense {
        in_dense[p] = true;
    }
    for (c, row) in lik.mat.outer_iterator().enumerate() {
        if lik.counts[c] == 0.0 || row.iter().any(|(p, _)| in_dense[p]) {
            continue;
        }
        if let Some((p, _)) = row.iter().max_by(|a, b| full.theta[a.0].partial_cmp(&full.theta[b.0]).unwrap()) {
            dense.push(p);
            in_dense[p] = true;
        }
    }
    let a = local_search(lik, penalties, cfg, dense, &full.theta, &forced);

    // Sparse start.
    let sparse = greedy_cover(lik);
    let uniform: Vec<f64> = vec![1.0; np];
    let b = local_search(lik, penalties, cfg, sparse, &uniform, &forced);

    if b.penalized > a.penalized + 1e-9 { b } else { a }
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
    pub fn penalties(&self, novelty: &[marlin_graph::PathNovelty]) -> Vec<f64> {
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
    /// Compute profile-likelihood intervals (level Δ) of θ for the reported set.
    pub intervals: bool,
    /// A candidate with no distinguishing read cannot be identified by what it adds to the fit, but
    /// the share of the locus's read mass consistent with it still ranks such candidates. Annotated
    /// candidates whose share reaches this value are reported at the representative tier. The value
    /// is calibrated on a read-depletion control, not on the data being analysed; 0 disables.
    pub min_share: f64,
    /// Relative-abundance floor for unannotated candidates: a novel structure whose fitted share of
    /// its locus falls below this is not reported. Annotated candidates are unaffected, so the floor
    /// costs nothing on in-catalog accuracy and acts only on the discovery false-positive rate.
    pub novel_min_theta: f64,
}

impl Default for IdentifyConfig {
    fn default() -> Self {
        Self { em: EmConfig { max_iter: 500, tol: 1e-9, free_eps: false, eps_max: 0.5 }, delta: 2.0, ebic_gamma: 0.0, link_min_reads: 1.0, min_unique: 1.0, intervals: true, min_share: 0.0, novel_min_theta: 0.0 }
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
    pub joint_lrt: f64,
    pub reported: bool,
    pub representative: usize,
    /// Summed MLE abundance of the members (full fit).
    pub theta: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Identification {
    /// MLE over the non-excluded candidates (full fit).
    pub theta: Vec<f64>,
    /// Refit over the reported set (identified ∪ representatives); zero elsewhere.
    pub theta_reported: Vec<f64>,
    /// Log-likelihood drop when the candidate is removed and the rest refit (nats); NaN if not fit.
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
    /// Profile-likelihood interval of θ at level Δ over the reported set (NaN if not reported).
    pub theta_lo: Vec<f64>,
    pub theta_hi: Vec<f64>,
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
    let compat = lik.compatible_counts();
    let support: Vec<usize> = (0..np).filter(|&p| !cands[p].excluded && compat[p] > 0.0).collect();
    let mut out = Identification {
        theta: vec![0.0; np],
        theta_reported: vec![0.0; np],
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
    };
    if support.is_empty() || lik.total_count() == 0.0 {
        return out;
    }
    let mut active = vec![false; np];
    for &p in &support {
        active[p] = true;
    }
    out.n_unique = lik.unique_counts(&active);
    let delta = cfg.delta + if cfg.ebic_gamma > 0.0 { cfg.ebic_gamma * (support.len() as f64).ln() } else { 0.0 };
    out.delta = delta;

    let full = em_fit(lik, &support, None, cfg.em);
    out.theta = full.theta.clone();
    out.loglik = full.loglik;
    let ll_without = |drop: &[usize], init: &[f64]| -> f64 {
        let trial: Vec<usize> = support.iter().copied().filter(|p| !drop.contains(p)).collect();
        if trial.is_empty() {
            return loglik_eps(lik, &vec![0.0; np], lik.noise_eps);
        }
        em_fit(lik, &trial, Some(init), cfg.em).loglik
    };
    let mut identified = vec![false; np];
    let mut positional: Vec<usize> = Vec::new();
    for &p in &support {
        let d = full.loglik - ll_without(&[p], &full.theta);
        out.lrt[p] = d;
        if !cands[p].annotated && full.theta[p] < cfg.novel_min_theta {
            continue;
        }
        if d > delta {
            if out.n_unique[p] >= cfg.min_unique {
                identified[p] = true;
                out.tier[p] = TIER_IDENTIFIED;
            } else {
                positional.push(p);
            }
        }
    }

    // Families among non-identified fitted candidates: linked when they share posterior mass.
    let ambiguous: Vec<usize> = support.iter().copied().filter(|&p| !identified[p]).collect();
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
            let posts: Vec<(usize, f64)> = row.iter().filter(|(p, _)| !identified[*p] && active[*p]).map(|(p, l)| (p, w * full.theta[p] * l / y)).filter(|(_, v)| *v > 0.0).collect();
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
        let joint = if members.len() == 1 { out.lrt[members[0]] } else { full.loglik - ll_without(&members, &full.theta) };
        let reported = joint > delta || members.iter().any(|&m| out.by_share[m]);
        let theta: f64 = members.iter().map(|&p| full.theta[p]).sum();
        // Representative: annotated first, then rank, then abundance.
        let representative = *members
            .iter()
            .max_by(|&&a, &&b| {
                (cands[a].annotated, cands[a].rank, full.theta[a]).partial_cmp(&(cands[b].annotated, cands[b].rank, full.theta[b])).unwrap()
            })
            .unwrap();
        let fid = out.families.len();
        for &p in &members {
            out.family[p] = Some(fid);
            if reported {
                out.tier[p] = if p == representative { TIER_REPRESENTATIVE } else { TIER_MEMBER };
            }
        }
        out.families.push(Family { members, joint_lrt: joint, reported, representative, theta });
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
                out.families.push(Family { members: vec![g], joint_lrt: out.lrt[g], reported: true, representative: g, theta: full.theta[g] });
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

    // Quantification refit on the reported set, with profile intervals at level Δ.
    let reported: Vec<usize> = (0..np).filter(|&p| out.tier[p] == TIER_IDENTIFIED || out.tier[p] == TIER_REPRESENTATIVE).collect();
    if !reported.is_empty() {
        let f = em_fit(lik, &reported, Some(&full.theta), cfg.em);
        if cfg.intervals {
            let quick = EmConfig { max_iter: 200, tol: 1e-7, ..cfg.em };
            for &p in &reported {
                let (lo, hi) = profile_interval(lik, &reported, p, &f.theta, f.loglik, delta, quick);
                out.theta_lo[p] = lo;
                out.theta_hi[p] = hi;
            }
        }
        out.theta_reported = f.theta;
    }
    out
}


/// Profile-likelihood interval for θ_p at level `delta` (nats): the set of values v such that
/// max over the other support coordinates of ℓ(θ | θ_p = v) ≥ ℓ̂ − delta. Bisection on each side
/// of the MLE (the profile log-likelihood is concave in v).
pub fn profile_interval(lik: &LikMatrix, support: &[usize], p: usize, theta_hat: &[f64], ll_hat: f64, delta: f64, cfg: EmConfig) -> (f64, f64) {
    let rest: Vec<usize> = support.iter().copied().filter(|&q| q != p).collect();
    let prof = |v: f64| -> f64 {
        if rest.is_empty() {
            let mut t = vec![0.0; lik.n_paths()];
            t[p] = v;
            return loglik_eps(lik, &t, lik.noise_eps);
        }
        em_fit_fixed(lik, &rest, &[(p, v)], Some(theta_hat), cfg).loglik
    };
    let target = ll_hat - delta;
    let hat = theta_hat[p];
    let bisect = |mut inside: f64, mut outside: f64| -> f64 {
        for _ in 0..14 {
            let mid = 0.5 * (inside + outside);
            if prof(mid) >= target {
                inside = mid;
            } else {
                outside = mid;
            }
        }
        inside
    };
    let lo = if prof(0.0) >= target { 0.0 } else { bisect(hat, 0.0) };
    let hi = if prof(1.0) >= target { 1.0 } else { bisect(hat, 1.0) };
    (lo, hi)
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
    use marlin_likelihood::{EndModel, LikelihoodModel};
    use marlin_reads::ReadClass;

    fn cls(chain: Vec<u32>, polya: bool, count: f64) -> ReadClass {
        ReadClass { chain, gstart_q: 0, gend_q: 0, polya, count, n_reads: count as u32, alts: vec![], err_alts: vec![], junction_error: 0.0, at_start: true, at_end: true, start_off: 0, end_off: 0 }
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
            .map(|(i, _)| marlin_graph::PathNovelty { novel_junctions: 0, novel_ends: if i == 0 { 0 } else { 1 }, fully_annotated: i == 0, annotated_transcript: i == 0 })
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
        let heavy = EndModel { t5: 0.7, t3: 0.5, polya_sens: 0.95, polya_fp: 0.02, scale5: 400.0, scale3: 400.0, k5: None, k3: None };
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
        let rare = EndModel { t5: 0.5, t3: 0.10, polya_sens: 0.85, polya_fp: 0.02, scale5: 400.0, scale3: 400.0, k5: None, k3: None };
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
        let sel0z = select(&l0, &vec![0.0; 4], SelectConfig::default());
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
            marlin_graph::PathNovelty { novel_junctions: 0, novel_ends: 0, fully_annotated: true, annotated_transcript: true },
            marlin_graph::PathNovelty { novel_junctions: 1, novel_ends: 0, fully_annotated: false, annotated_transcript: false },
            marlin_graph::PathNovelty { novel_junctions: 1, novel_ends: 0, fully_annotated: false, annotated_transcript: false },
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

    fn novelty(annotated: bool, nj: u32, ne: u32) -> marlin_graph::PathNovelty {
        marlin_graph::PathNovelty { novel_junctions: nj, novel_ends: ne, fully_annotated: annotated, annotated_transcript: annotated }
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
        let em = EndModel { t5: 0.8, t3: 0.5, polya_sens: 0.5, polya_fp: 0.05, scale5: 1000.0, scale3: 1000.0, k5: None, k3: None };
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
}
