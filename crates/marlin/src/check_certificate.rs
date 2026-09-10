//! `marlin check-certificate`: validates the optimality certificate against exhaustive enumeration.
//!
//! The certificate claims an upper bound on what *any* transcript in the graph could add to the
//! penalized objective, computed without enumerating the graph. On loci small enough to enumerate,
//! the claim can be checked directly: compute the exact gain of every path outside the active set
//! and confirm that none exceeds the bound. The same run measures how much slack the bound carries,
//! which is what decides whether it certifies anything useful in practice.

use anyhow::Context;
use clap::Args as ClapArgs;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use marlin_graph::SpliceGraph;
use marlin_likelihood::{LikMatrix, LikelihoodModel};
use marlin_locus::BuiltLocus;
use marlin_solve::colgen::certify;
use marlin_solve::pricing::{PriceConfig, PricingCtx};
use marlin_solve::{colgen::fw_gain, em_fit, EmConfig};

use crate::solve_loci::{estimate_end_model, estimate_noise_eps};

#[derive(ClapArgs, Debug, Clone)]
pub struct Args {
    #[arg(long)]
    pub loci: PathBuf,
    #[arg(long)]
    pub out: PathBuf,
    #[arg(long, default_value_t = 200)]
    pub n: usize,
    #[arg(long, default_value_t = 10)]
    pub min_paths: usize,
    #[arg(long, default_value_t = 20000)]
    pub path_cap: usize,
    #[arg(long, default_value_t = 20)]
    pub min_reads: usize,
    #[arg(long, default_value_t = 1.0)]
    pub lambda_junction: f64,
    #[arg(long, default_value_t = 20)]
    pub em_min_reads: usize,
    /// Upper bound on any single class likelihood.
    #[arg(long, default_value_t = 1.0)]
    pub l_max: f64,
}

struct Row {
    locus: String,
    setting: &'static str,
    n_paths: usize,
    n_reads: f64,
    lambda0: f64,
    bound: f64,
    true_max_gain: f64,
    tangent: f64,
    valid: bool,
    certified: bool,
    truly_optimal: bool,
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
            let mut seg_lens = vec![0.0; l.graph.segments.iter().map(|s| s.id as usize + 1).max().unwrap_or(0)];
            for sg in &l.graph.segments {
                seg_lens[sg.id as usize] = (sg.end - sg.start) as f64;
            }
            let lik = LikMatrix::build(&LikelihoodModel::L1(em), &l.classes, &paths, &|s| seg_lens[s as usize]).with_uniform_noise(eps);
            let ctx = PricingCtx::new(&l.graph, &l.classes, &em);
            let cfg = PriceConfig { lambda_j: a.lambda_junction, ..PriceConfig::default() };
            let novelty: Vec<u32> = paths.iter().map(|p| graph.path_novelty(p).novel_junctions).collect();
            let counts = lik.counts.clone();
            let n_reads: f64 = counts.iter().sum();
            let lambda0 = 0.5 * n_reads.max(2.0).ln();

            // Per-path likelihood columns, for the exact gain of each candidate.
            let mut cols: Vec<Vec<f64>> = vec![vec![0.0; paths.len()]; lik.n_classes()];
            for c in 0..lik.n_classes() {
                if let Some(row) = lik.mat.outer_view(c) {
                    for (p, v) in row.iter() {
                        cols[c][p] = *v;
                    }
                }
            }
            let column = |p: usize| -> Vec<f64> { (0..lik.n_classes()).map(|c| cols[c][p]).collect() };

            // Two active sets: the annotated transcripts, and the full unpenalized fit.
            let ann: Vec<usize> = l.annotated_paths.iter().filter_map(|(_, p)| paths.iter().position(|q| q == p)).collect();
            let supported = lik.supported_paths();
            let mut settings: Vec<(&'static str, Vec<usize>)> = Vec::new();
            if !ann.is_empty() {
                settings.push(("annotated_active_set", ann));
            }
            if !supported.is_empty() {
                settings.push(("full_active_set", supported));
            }

            settings
                .into_iter()
                .filter_map(|(name, active)| {
                    let fit = em_fit(&lik, &active, None, EmConfig { max_iter: 500, ..EmConfig::default() });
                    let theta = &fit.theta;
                    let mut sig = vec![0.0; lik.n_classes()];
                    let mut y = vec![0.0; lik.n_classes()];
                    for c in 0..lik.n_classes() {
                        let s: f64 = (1.0 - eps) * cols[c].iter().enumerate().map(|(p, v)| theta[p] * v).sum::<f64>();
                        sig[c] = s;
                        y[c] = s + eps * lik.noise_q[c];
                    }
                    let t0 = std::time::Instant::now();
                    let cert = certify(&ctx, &counts, &sig, &y, eps, lambda0, a.l_max, cfg);
                    let micros = t0.elapsed().as_micros();
                    if !cert.bound.is_finite() {
                        return None;
                    }
                    // Exhaustive: the best any path outside the active set could do.
                    let mut true_max = f64::NEG_INFINITY;
                    for p in 0..paths.len() {
                        if active.contains(&p) {
                            continue;
                        }
                        let g = fw_gain(&counts, &y, &column(p), eps, &lik.noise_q) - cfg.lambda_j * novelty[p] as f64;
                        if g > true_max {
                            true_max = g;
                        }
                    }
                    if !true_max.is_finite() {
                        return None;
                    }
                    Some(Row {
                        locus: l.spec.id.clone(),
                        setting: name,
                        n_paths: paths.len(),
                        n_reads,
                        lambda0,
                        bound: cert.bound,
                        true_max_gain: true_max,
                        tangent: cert.tangent,
                        valid: cert.bound >= true_max - 1e-6 * cert.bound.abs().max(1.0),
                        certified: cert.certified,
                        truly_optimal: true_max <= lambda0,
                        micros,
                    })
                })
                .collect::<Vec<_>>()
        })
        .collect();

    let mut w = BufWriter::new(File::create(&a.out)?);
    writeln!(w, "locus\tsetting\tn_paths\tn_reads\tlambda0\tbound\ttrue_max_gain\ttangent\tvalid\tcertified\ttruly_optimal\tmicros")?;
    for r in &rows {
        writeln!(
            w,
            "{}\t{}\t{}\t{:.1}\t{:.4}\t{:.6}\t{:.6}\t{:.2}\t{}\t{}\t{}\t{}",
            r.locus, r.setting, r.n_paths, r.n_reads, r.lambda0, r.bound, r.true_max_gain, r.tangent, r.valid, r.certified, r.truly_optimal, r.micros
        )?;
    }
    let n = rows.len();
    let invalid = rows.iter().filter(|r| !r.valid).count();
    let cert = rows.iter().filter(|r| r.certified).count();
    let opt = rows.iter().filter(|r| r.truly_optimal).count();
    let cert_and_opt = rows.iter().filter(|r| r.certified && r.truly_optimal).count();
    println!("checks {n}: bound valid {}/{n}, certified {cert}/{n}, actually optimal {opt}/{n}, certified and optimal {cert_and_opt}", n - invalid);
    if invalid > 0 {
        for r in rows.iter().filter(|r| !r.valid).take(5) {
            println!("INVALID {} {} bound {:.6} < true max gain {:.6}", r.locus, r.setting, r.bound, r.true_max_gain);
        }
        anyhow::bail!("{invalid} of {n} certificates were not upper bounds");
    }
    Ok(())
}
