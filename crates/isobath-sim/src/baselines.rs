//! Caricature baselines for Gate -2. They are controls for the identifiability question, not
//! substitutes for the real tools (StringTie3, IsoQuant, Bambu, FLAIR, LRAA).

use isobath_graph::{Path, SpliceGraph};
use isobath_likelihood::{LikMatrix, LikelihoodModel};
use isobath_reads::ReadClass;
use isobath_solve::{em_fit, EmConfig};

/// Greedy heaviest-path extraction with read down-weighting (StringTie / LRAA-trellis-like), over
/// the enumerated path set. Returns selected path indices.
pub fn greedy(lik_l0: &LikMatrix, min_support: f64) -> Vec<usize> {
    let np = lik_l0.n_paths();
    let mut w: Vec<f64> = lik_l0.counts.clone();
    let mut chosen = Vec::new();
    let mut used = vec![false; np];
    loop {
        let mut score = vec![0.0; np];
        for (c, row) in lik_l0.mat.outer_iterator().enumerate() {
            if w[c] <= 0.0 {
                continue;
            }
            for (p, _) in row.iter() {
                score[p] += w[c];
            }
        }
        let (best, s) = score
            .iter()
            .enumerate()
            .filter(|(p, _)| !used[*p])
            .fold((usize::MAX, 0.0), |acc, (p, &s)| if s > acc.1 { (p, s) } else { acc });
        if best == usize::MAX || s < min_support {
            break;
        }
        used[best] = true;
        chosen.push(best);
        if let Some(col) = lik_l0.mat.to_csc().outer_view(best) {
            for (c, _) in col.iter() {
                w[c] = 0.0;
            }
        } else {
            for (c, row) in lik_l0.mat.outer_iterator().enumerate() {
                if row.iter().any(|(p, _)| p == best) {
                    w[c] = 0.0;
                }
            }
        }
    }
    chosen.sort();
    chosen
}

/// Candidate-first: candidates are the annotated paths plus every read chain that is itself a
/// complete source-to-sink path in the graph ("full-length reads define isoforms"); EM under
/// `model`; iteratively drop candidates below `min_fraction` (Bambu / IsoQuant / LRAA-filter-like).
#[allow(clippy::too_many_arguments)]
pub fn candidate_first(
    classes: &[ReadClass],
    paths: &[Path],
    annotated: &[Path],
    graph: &SpliceGraph,
    model: &LikelihoodModel,
    min_fraction: f64,
    noise_eps: f64,
    noise_q: f64,
) -> Vec<usize> {
    let index = |p: &Path| paths.iter().position(|q| q == p);
    let mut cands: Vec<usize> = annotated.iter().filter_map(index).collect();
    for c in classes {
        let p = Path(c.chain.clone());
        if graph.contains_path(&p) {
            if let Some(i) = index(&p) {
                if !cands.contains(&i) {
                    cands.push(i);
                }
            }
        }
    }
    if cands.is_empty() {
        return vec![];
    }
    let cand_paths: Vec<Path> = cands.iter().map(|&i| paths[i].clone()).collect();
    let lik = LikMatrix::build(model, classes, &cand_paths, &|_| crate::SEG_LEN as f64);
    let lik = if noise_q <= 0.0 { lik.with_empirical_noise(noise_eps) } else { lik.with_noise(noise_eps, noise_q) };
    let mut support: Vec<usize> = (0..cand_paths.len()).collect();
    // Without a background component, drop classes that no candidate explains.
    let lik = if noise_eps > 0.0 { lik } else { lik.drop_orphans().0 };
    loop {
        let fit = em_fit(&lik, &support, None, EmConfig::default());
        let mut next: Vec<usize> = support.iter().copied().filter(|&p| fit.theta[p] >= min_fraction).collect();
        if next.is_empty() {
            if let Some(&best) = support.iter().max_by(|&&a, &&b| fit.theta[a].partial_cmp(&fit.theta[b]).unwrap()) {
                next.push(best);
            }
        }
        if next.len() == support.len() {
            break;
        }
        support = next;
    }
    let mut out: Vec<usize> = support.iter().map(|&i| cands[i]).collect();
    out.sort();
    out
}
