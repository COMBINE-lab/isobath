//! Archived Gate -2 model-mismatch stress driver. Its sequential-clipping generator is
//! not normalized joint L1, and its oracle end flags and read-removal regimes add further
//! mismatch. These outputs are not calibration evidence under the fitted probability model.

use anyhow::Context;
use clap::Args as ClapArgs;
use rand::SeedableRng;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use isobath_eval::{evaluate, LocusEval};
use isobath_graph::Path;
use isobath_likelihood::{EndModel, LikMatrix, LikelihoodModel};
use isobath_reads::collapse;
use isobath_sim::baselines;
use isobath_sim::{annotated_paths, inference_graph, simulate, EndMode, SimConfig};
use isobath_solve::{em_fit, select, EmConfig, LikMatrixExport, PenaltyConfig, Problem, SelectConfig};

#[derive(ClapArgs, Debug, Clone, serde::Serialize)]
pub struct Args {
    /// Output directory (tx.tsv, fp.tsv, locus.tsv, problems/).
    #[arg(long)]
    pub out: PathBuf,
    #[arg(long, default_value_t = 100)]
    pub n_loci: usize,
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    #[arg(long, default_value_t = 10)]
    pub n_segments: usize,
    #[arg(long, default_value_t = 4)]
    pub n_annot: usize,
    #[arg(long, default_value_t = 2)]
    pub n_novel: usize,
    #[arg(long, default_value_t = 300)]
    pub depth: usize,
    #[arg(long, default_value_t = 0.01)]
    pub artifact_rate: f64,
    /// Path-enumeration cap; loci above it are skipped and counted.
    #[arg(long, default_value_t = 20000)]
    pub path_cap: usize,
    /// Export the first K loci (L1, restricted, BIC) as JSON problems for the MIP oracle.
    #[arg(long, default_value_t = 0)]
    pub export_problems: usize,
    /// Background (artifact) mixture weight for the joint model and candidate-first (0 = off).
    #[arg(long, default_value_t = 0.02)]
    pub noise_eps: f64,
    /// Background per-class likelihood q_c.
    #[arg(long, default_value_t = 1e-4)]
    pub noise_q: f64,
    /// Background model: "const" (q_c = noise_q), "empirical" (q_c = n_c / N), or "uniform" (q_c = 1 / #classes).
    #[arg(long, default_value = "uniform")]
    pub noise_model: String,
    /// Estimate the background weight per locus by EM (capped by --noise-max).
    #[arg(long, default_value_t = false)]
    pub noise_free: bool,
    #[arg(long, default_value_t = 0.5)]
    pub noise_max: f64,
    /// Extra penalty (nats) per novel junction in a selected path.
    #[arg(long, default_value_t = 1.0)]
    pub lambda_junction: f64,
    /// Extra penalty (nats) per novel transcript end in a selected path.
    #[arg(long, default_value_t = 0.0)]
    pub lambda_end: f64,
    /// Comma-separated read regimes (pb, ont, deg, heavy, lowpa; add -nofl to drop full-length reads)
    #[arg(long, default_value = "pb,pb-nofl,ont,ont-nofl,deg,deg-nofl,heavy,heavy-nofl,lowpa,lowpa-nofl")]
    pub regimes: String,
}

impl Args {
    pub fn validate(&self)->anyhow::Result<()> {
        anyhow::ensure!(self.n_loci>0 && self.n_segments>=2 && self.n_segments<=u32::MAX as usize && self.n_annot>0 && self.depth>0 && self.path_cap>0,"legacy gate2 requires positive loci, annotation count, depth and path cap, and 2..u32::MAX segments");
        crate::validation::choice("noise-model",&self.noise_model,&["const","empirical","uniform"])?;
        for (name,value) in [("artifact-rate",self.artifact_rate),("noise-eps",self.noise_eps),("noise-q",self.noise_q),("noise-max",self.noise_max)] {crate::validation::number(name,value,0.0,1.0)?;}
        for (name,value) in [("lambda-junction",self.lambda_junction),("lambda-end",self.lambda_end)] {crate::validation::number(name,value,0.0,f64::MAX)?;}
        regimes(&self.regimes)?;Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
struct Regime {
    name: &'static str,
    end_model: EndModel,
    drop_full_length: bool,
}

fn regimes(spec: &str) -> anyhow::Result<Vec<Regime>> {
    // name -> (t5, t3, polya_sens, scale5, scale3); "-nofl" additionally removes full-length reads.
    let table: &[(&str, f64, f64, f64, f64, f64)] = &[
        ("pb", 0.20, 0.05, 0.98, 150.0, 150.0),
        ("ont", 0.50, 0.10, 0.85, 800.0, 800.0),
        ("deg", 0.85, 0.30, 0.85, 800.0, 800.0),
        ("heavy", 0.85, 0.50, 0.90, 800.0, 800.0),
        ("lowpa", 0.85, 0.30, 0.60, 800.0, 800.0),
    ];
    spec.split(',')
        .map(|s| {
            let s = s.trim();
            let (base, nofl) = match s.strip_suffix("-nofl") {
                Some(b) => (b, true),
                None => (s, false),
            };
            let (name, t5, t3, pa, s5, s3) = table.iter().find(|r| r.0 == base).ok_or_else(||anyhow::anyhow!("unknown legacy regime {s}"))?;
            let leaked: &'static str = Box::leak(if nofl { format!("{name}-nofl") } else { name.to_string() }.into_boxed_str());
            Ok(Regime { name: leaked, end_model: EndModel { t5: *t5, t3: *t3, polya_sens: *pa, polya_fp: 0.02, scale5: *s5, scale3: *s3, case_weights:None,mixture5: None, k5: None, k3: None }, drop_full_length: nofl })
        })
        .collect()
}

struct Row {
    locus: usize,
    regime: &'static str,
    end_mode: &'static str,
    method: String,
    param: f64,
    eval: LocusEval,
}

struct LocusRow {
    locus: usize,
    regime: &'static str,
    end_mode: &'static str,
    n_paths: f64,
    n_classes: usize,
    n_reads: usize,
    n_truth: usize,
    n_truth_in_graph: usize,
    skipped: bool,
    n_orphan_classes: usize,
}

pub fn run(a: Args) -> anyhow::Result<()> {
    a.validate()?;
    std::fs::create_dir_all(&a.out)?;
    let regs = regimes(&a.regimes)?;
    tracing::warn!("Gate2 is a legacy sequential-clipping model-mismatch stress study, not normalized joint-L1 calibration");
    std::fs::write(a.out.join("study.json"),serde_json::to_vec_pretty(&serde_json::json!({"study_scope":"legacy_sequential_clipping_model_mismatch_stress","generator":"isobath_sim::simulate","normalized_joint_model_sample":false,"completion_marker":false,"options":a}))?)?;
    let end_modes = [EndMode::Restricted { min_start_reads: 3, min_polya_reads: 3 }, EndMode::AllReadEnds];
    let lambda_mult = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0];
    let greedy_support = [1.0, 2.0, 3.0, 5.0, 10.0, 20.0];
    let cand_fraction = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1];

    let jobs: Vec<(usize, Regime)> = (0..a.n_loci).flat_map(|l| regs.iter().map(move |r| (l, *r))).collect();
    let results: Vec<(Vec<Row>, Vec<LocusRow>)> = jobs
        .par_iter()
        .map(|&(locus, reg)| {
            let cfg = SimConfig {
                n_segments: a.n_segments,
                n_annot: a.n_annot,
                n_novel: a.n_novel,
                depth: a.depth,
                artifact_rate: a.artifact_rate,
                end_model: reg.end_model,
                drop_full_length: reg.drop_full_length,
                ..Default::default()
            };
            // Same locus structure across regimes: seed the structure from (seed, locus) and the
            // reads from (seed, locus, regime).
            let mut rng = rand::rngs::StdRng::seed_from_u64(a.seed.wrapping_mul(1_000_003).wrapping_add(locus as u64));
            let sim = simulate(&cfg, &mut rng);
            let classes = collapse(&sim.reads);
            let annotated = annotated_paths(&sim);
            let mut rows = Vec::new();
            let mut lrows = Vec::new();
            for em in end_modes {
                let graph = inference_graph(&sim, em, 1);
                let n_paths = graph.count_paths();
                let n_in = sim.truth.iter().filter(|t| graph.contains_path(&t.path)).count();
                let Some(paths) = graph.enumerate_paths(a.path_cap) else {
                    lrows.push(LocusRow { locus, regime: reg.name, end_mode: em.name(), n_paths, n_classes: classes.len(), n_reads: sim.reads.len(), n_truth: sim.truth.len(), n_truth_in_graph: n_in, skipped: true, n_orphan_classes: 0 });
                    continue;
                };
                lrows.push(LocusRow { locus, regime: reg.name, end_mode: em.name(), n_paths, n_classes: classes.len(), n_reads: sim.reads.len(), n_truth: sim.truth.len(), n_truth_in_graph: n_in, skipped: false, n_orphan_classes: 0 });
                let novelty: Vec<_> = paths
                    .iter()
                    .map(|p| {
                        let mut n = graph.path_novelty(p);
                        n.annotated_transcript = annotated.contains(p);
                        n
                    })
                    .collect();
                let l0_all = LikMatrix::build(&LikelihoodModel::L0, &classes, &paths, &|_| isobath_sim::SEG_LEN as f64);
                let orphans = l0_all.orphan_classes();
                lrows.last_mut().unwrap().n_orphan_classes = orphans.len();
                // Without a background component, orphan classes would zero the likelihood.
                let classes: Vec<_> = if a.noise_eps > 0.0 {
                    classes.clone()
                } else {
                    classes.iter().enumerate().filter(|(i, _)| !orphans.contains(i)).map(|(_, c)| c.clone()).collect()
                };
                let noise = |m: LikMatrix| match a.noise_model.as_str() {
                    "empirical" => m.with_empirical_noise(a.noise_eps),
                    "uniform" => m.with_uniform_noise(a.noise_eps),
                    _ => m.with_noise(a.noise_eps, a.noise_q),
                };
                let sel_cfg = SelectConfig { em: EmConfig { free_eps: a.noise_free, eps_max: a.noise_max, ..EmConfig::default() }, ..SelectConfig::default() };
                let seg_len = |_: isobath_graph::SegId| isobath_sim::SEG_LEN as f64;
                let l0 = noise(LikMatrix::build(&LikelihoodModel::L0, &classes, &paths, &seg_len));
                let l1 = noise(LikMatrix::build(&LikelihoodModel::L1(reg.end_model), &classes, &paths, &seg_len));
                let n_reads = l1.total_count();
                let bic = PenaltyConfig { lambda_junction: a.lambda_junction, lambda_end: a.lambda_end, ..PenaltyConfig::bic(n_reads) };
                let selected_paths = |support: &[usize], theta: &[f64]| -> Vec<(Path, f64)> {
                    support.iter().map(|&i| (paths[i].clone(), theta[i])).collect()
                };
                // Joint model, L0 and L1, annotation-free and annotation-guided penalties.
                for (mname, lik) in [("oracle-L0", &l0), ("oracle-L1", &l1)] {
                    for &mult in &lambda_mult {
                        for (prior_name, factor) in [("free", 1.0), ("guided", 0.25)] {
                            let pen = PenaltyConfig { lambda0: bic.lambda0 * mult, annotated_factor: factor, ..bic }.penalties(&novelty);
                            let sel = select(lik, &pen, sel_cfg);
                            let e = evaluate(&sim.truth, &sim.reads, &selected_paths(&sel.support, &sel.theta), &graph);
                            rows.push(Row { locus, regime: reg.name, end_mode: em.name(), method: format!("{mname}-{prior_name}"), param: mult, eval: e });
                        }
                    }
                }
                // Greedy heaviest path.
                for &ms in &greedy_support {
                    let sup = baselines::greedy(&l0, ms);
                    let fit = if sup.is_empty() { None } else { Some(em_fit(&l1, &sup, None, EmConfig::default())) };
                    let theta = fit.map(|f| f.theta).unwrap_or_else(|| vec![0.0; paths.len()]);
                    let e = evaluate(&sim.truth, &sim.reads, &selected_paths(&sup, &theta), &graph);
                    rows.push(Row { locus, regime: reg.name, end_mode: em.name(), method: "greedy".into(), param: ms, eval: e });
                }
                // Candidate-first.
                for &mf in &cand_fraction {
                    let sup = baselines::candidate_first(&classes, &paths, &annotated, &graph, &LikelihoodModel::L1(reg.end_model), mf, a.noise_eps, if a.noise_model == "const" { a.noise_q } else { 0.0 });
                    let fit = if sup.is_empty() { None } else { Some(em_fit(&l1, &sup, None, EmConfig::default())) };
                    let theta = fit.map(|f| f.theta).unwrap_or_else(|| vec![0.0; paths.len()]);
                    let e = evaluate(&sim.truth, &sim.reads, &selected_paths(&sup, &theta), &graph);
                    rows.push(Row { locus, regime: reg.name, end_mode: em.name(), method: "candidate-first".into(), param: mf, eval: e });
                }
                // Problem export for the exact MIP oracle.
                if locus < a.export_problems && matches!(em, EndMode::Restricted { .. }) {
                    let pen = bic.penalties(&novelty);
                    let sel = select(&l1, &pen, sel_cfg);
                    let prob = Problem { lik: LikMatrixExport::from_lik(&l1), penalties: pen, paths: paths.clone() };
                    let dir = a.out.join("problems");
                    std::fs::create_dir_all(&dir).ok();
                    let f = File::create(dir.join(format!("locus{locus}_{}.json", reg.name))).unwrap();
                    serde_json::to_writer(BufWriter::new(f), &serde_json::json!({
                        "problem": prob,
                        "heuristic": {"support": sel.support, "theta": sel.theta, "loglik": sel.loglik, "penalized": sel.penalized},
                        "truth": sim.truth.iter().map(|t| t.path.0.clone()).collect::<Vec<_>>(),
                    }))
                    .unwrap();
                }
            }
            (rows, lrows)
        })
        .collect();

    let mut tx = BufWriter::new(File::create(a.out.join("tx.tsv")).context("tx.tsv")?);
    writeln!(tx, "locus\tregime\tend_mode\tmethod\tparam\tpath\tannotated\tabundance\trecovered\ttheta\tn_reads\tfull_length_reads\tmax_single_read_cov\tcollective_cov\tin_graph")?;
    let mut fp = BufWriter::new(File::create(a.out.join("fp.tsv")).context("fp.tsv")?);
    writeln!(fp, "locus\tregime\tend_mode\tmethod\tparam\tpath\tnovel_junctions\tnovel_ends\ttheta\tn_compatible_reads")?;
    let mut lo = BufWriter::new(File::create(a.out.join("locus.tsv")).context("locus.tsv")?);
    writeln!(lo, "locus\tregime\tend_mode\tn_paths\tn_classes\tn_reads\tn_truth\tn_truth_in_graph\tskipped\tn_orphan_classes")?;
    for (rows, lrows) in results {
        for r in rows {
            for t in &r.eval.tx {
                writeln!(tx, "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{}\t{:.6}\t{}\t{}\t{:.4}\t{:.4}\t{}", r.locus, r.regime, r.end_mode, r.method, r.param, fmt_path(&t.path), t.annotated, t.abundance, t.recovered, t.theta, t.n_reads, t.full_length_reads, t.max_single_read_cov, t.collective_cov, t.in_graph)?;
            }
            for f in &r.eval.fp {
                writeln!(fp, "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{}", r.locus, r.regime, r.end_mode, r.method, r.param, fmt_path(&f.path), f.novelty.novel_junctions, f.novelty.novel_ends, f.theta, f.n_compatible_reads)?;
            }
        }
        for l in lrows {
            writeln!(lo, "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", l.locus, l.regime, l.end_mode, l.n_paths, l.n_classes, l.n_reads, l.n_truth, l.n_truth_in_graph, l.skipped, l.n_orphan_classes)?;
        }
    }
    tx.flush()?;fp.flush()?;lo.flush()?;
    Ok(())
}

fn fmt_path(p: &Path) -> String {
    p.0.iter().map(|s| s.to_string()).collect::<Vec<_>>().join("-")
}
