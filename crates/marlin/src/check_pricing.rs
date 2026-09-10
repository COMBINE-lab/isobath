//! `marlin check-pricing`: validates the pricing oracle against exhaustive enumeration on real
//! loci (Gate 1, validation step §4.1). For each locus below the path cap it enumerates all paths,
//! computes `Σ_c w_c L_cp − λ_J J_p` for every one of them with the shipped likelihood, and
//! compares the maximum with the DP's answer at several weight vectors: uniform weights, the
//! weights implied by an annotated-only fit, and the weights implied by the full-enumeration fit.

use anyhow::Context;
use clap::Args as ClapArgs;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use marlin_graph::{Path, SpliceGraph};
use marlin_likelihood::{LikMatrix, LikelihoodModel};
use marlin_locus::BuiltLocus;
use marlin_solve::pricing::{price, PriceConfig, PricingCtx};
use marlin_solve::{em_fit, EmConfig};

use crate::solve_loci::{estimate_end_model, estimate_noise_eps};

#[derive(ClapArgs, Debug, Clone)]
pub struct Args {
    /// JSONL from `build-loci`.
    #[arg(long)]
    pub loci: PathBuf,
    /// Output TSV (one row per locus × weight setting).
    #[arg(long)]
    pub out: PathBuf,
    /// Check at most this many loci (largest path counts first, under the cap).
    #[arg(long, default_value_t = 200)]
    pub n: usize,
    /// Only consider loci with at least this many enumerable paths.
    #[arg(long, default_value_t = 10)]
    pub min_paths: usize,
    /// Enumeration cap (loci above it cannot be checked exhaustively).
    #[arg(long, default_value_t = 20000)]
    pub path_cap: usize,
    #[arg(long, default_value_t = 20)]
    pub min_reads: usize,
    #[arg(long, default_value_t = 1.0)]
    pub lambda_junction: f64,
    /// Relative tolerance for the value comparison.
    #[arg(long, default_value_t = 1e-9)]
    pub tol: f64,
    #[arg(long, default_value_t = 20)]
    pub em_min_reads: usize,
}

struct Row {
    locus: String,
    setting: &'static str,
    n_paths: usize,
    n_classes: usize,
    n_segments: usize,
    trie: usize,
    states: usize,
    dp: f64,
    brute: f64,
    exact_of_dp_path: f64,
    same_path: bool,
    ok: bool,
    micros: u128,
}

pub fn run(a: Args) -> anyhow::Result<()> {
    let f = BufReader::new(File::open(&a.loci).context("open loci")?);
    let loci: Vec<BuiltLocus> = f.lines().map(|l| Ok(serde_json::from_str(&l?)?)).collect::<anyhow::Result<_>>()?;
    let (em, used) = estimate_end_model(&loci, a.em_min_reads);
    let (eps, _) = estimate_noise_eps(&loci, a.em_min_reads);
    tracing::info!("{} loci; end model from {} single-isoform loci; eps {:.4}", loci.len(), used, eps);

    let mut cand: Vec<&BuiltLocus> = loci
        .iter()
        .filter(|l| l.n_reads >= a.min_reads && l.n_paths >= a.min_paths as f64 && l.n_paths <= a.path_cap as f64 && !l.classes.is_empty())
        .collect();
    cand.sort_by(|x, y| y.n_paths.partial_cmp(&x.n_paths).unwrap());
    cand.truncate(a.n);
    tracing::info!("checking {} loci", cand.len());

    let rows: Vec<Row> = cand
        .par_iter()
        .flat_map(|l| {
            let graph = SpliceGraph::from_export(&l.graph);
            let Some(paths) = graph.enumerate_paths(a.path_cap) else { return Vec::new() };
            if paths.is_empty() {
                return Vec::new();
            }
            let seg_lens: Vec<f64> = {
                let mut v = vec![0.0; l.graph.segments.len().max(l.graph.segments.iter().map(|s| s.id as usize + 1).max().unwrap_or(0))];
                for sg in &l.graph.segments {
                    v[sg.id as usize] = (sg.end - sg.start) as f64;
                }
                v
            };
            let lik = LikMatrix::build(&LikelihoodModel::L1(em), &l.classes, &paths, &|s| seg_lens[s as usize]).with_uniform_noise(eps);
            let ctx = PricingCtx::new(&l.graph, &l.classes, &em);
            let cfg = PriceConfig { lambda_j: a.lambda_junction, ..PriceConfig::default() };
            let novelty: Vec<u32> = paths.iter().map(|p| graph.path_novelty(p).novel_junctions).collect();

            // Weight settings: uniform (cold start), annotated-only fit, all-paths fit.
            let mut settings: Vec<(&'static str, Vec<f64>)> = Vec::new();
            let n_total: f64 = l.classes.iter().map(|c| c.count).sum();
            settings.push(("cold", l.classes.iter().map(|c| c.count * (1.0 - eps) / (eps * (1.0 / l.classes.len() as f64) + (1.0 - eps) * 1e-3)).collect()));
            let weights_of = |theta: &[f64]| -> Vec<f64> {
                (0..lik.n_classes())
                    .map(|c| {
                        let row = lik.mat.outer_view(c).unwrap();
                        let y: f64 = (1.0 - eps) * row.iter().map(|(p, v)| theta[p] * v).sum::<f64>() + eps * lik.noise_q[c];
                        if y > 0.0 { lik.counts[c] * (1.0 - eps) / y } else { 0.0 }
                    })
                    .collect()
            };
            let ann: Vec<usize> = l.annotated_paths.iter().filter_map(|(_, p)| paths.iter().position(|q| q == p)).collect();
            if !ann.is_empty() {
                let fit = em_fit(&lik, &ann, None, EmConfig { max_iter: 500, ..EmConfig::default() });
                settings.push(("annotated_fit", weights_of(&fit.theta)));
            }
            let supported = lik.supported_paths();
            if !supported.is_empty() {
                let fit = em_fit(&lik, &supported, None, EmConfig { max_iter: 300, ..EmConfig::default() });
                settings.push(("full_fit", weights_of(&fit.theta)));
            }
            let _ = n_total;

            settings
                .into_iter()
                .filter_map(|(name, w)| {
                    let t0 = std::time::Instant::now();
                    let got = price(&ctx, &w, cfg)?;
                    let micros = t0.elapsed().as_micros();
                    let mut best = f64::NEG_INFINITY;
                    let mut best_p: Option<Path> = None;
                    for (pi, p) in paths.iter().enumerate() {
                        let v = ctx.exact_value(p, &w, &l.classes, cfg.lambda_j, novelty[pi]);
                        if v > best {
                            best = v;
                            best_p = Some(p.clone());
                        }
                    }
                    let nj = graph.path_novelty(&got.path).novel_junctions;
                    let exact = ctx.exact_value(&got.path, &w, &l.classes, cfg.lambda_j, nj);
                    let scale = best.abs().max(1.0);
                    Some(Row {
                        locus: l.spec.id.clone(),
                        setting: name,
                        n_paths: paths.len(),
                        n_classes: l.classes.len(),
                        n_segments: l.graph.segments.len(),
                        trie: ctx.trie.len(),
                        states: got.states,
                        dp: got.value,
                        brute: best,
                        exact_of_dp_path: exact,
                        same_path: best_p.as_ref() == Some(&got.path),
                        ok: (got.value - best).abs() <= a.tol * scale && (exact - best).abs() <= a.tol * scale,
                        micros,
                    })
                })
                .collect::<Vec<_>>()
        })
        .collect();

    let mut w = BufWriter::new(File::create(&a.out)?);
    writeln!(w, "locus\tsetting\tn_paths\tn_classes\tn_segments\ttrie\tstates\tdp\tbrute\texact_of_dp_path\tsame_path\tok\tmicros")?;
    for r in &rows {
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.10}\t{:.10}\t{:.10}\t{}\t{}\t{}",
            r.locus, r.setting, r.n_paths, r.n_classes, r.n_segments, r.trie, r.states, r.dp, r.brute, r.exact_of_dp_path, r.same_path, r.ok, r.micros
        )?;
    }
    let n = rows.len();
    let ok = rows.iter().filter(|r| r.ok).count();
    let same = rows.iter().filter(|r| r.same_path).count();
    let max_states = rows.iter().map(|r| r.states).max().unwrap_or(0);
    let max_ratio = rows.iter().map(|r| r.states as f64 / r.n_paths as f64).fold(0.0f64, f64::max);
    let med_micros = {
        let mut v: Vec<u128> = rows.iter().map(|r| r.micros).collect();
        v.sort_unstable();
        v.get(v.len() / 2).copied().unwrap_or(0)
    };
    tracing::info!("checks {n}: value ok {ok}, same argmax {same}, max states {max_states}, max states/paths {max_ratio:.3}, median {med_micros} µs");
    println!("checks {n}: value ok {ok}/{n}, same argmax {same}/{n}, max states {max_states}, max states/paths {max_ratio:.3}, median {med_micros} us");
    if ok < n {
        for r in rows.iter().filter(|r| !r.ok).take(5) {
            println!("MISMATCH {} {} dp {:.9} brute {:.9} exact {:.9}", r.locus, r.setting, r.dp, r.brute, r.exact_of_dp_path);
        }
        anyhow::bail!("{} of {} pricing checks failed", n - ok, n);
    }
    Ok(())
}
