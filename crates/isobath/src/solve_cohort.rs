//! `isobath solve-cohort`: multi-sample and cross-platform joint transcript discovery & quantification.
//!
//! Calibrates per-sample truncation/background/completeness parameters (`EndModel_k`, `eps_k`,
//! `BayesPhat_k`), merges per-sample locus graphs into unified `CohortLocus` coordinate spaces,
//! runs joint penalized cohort support selection and multi-sample removal-LRT identification,
//! applies pooled-odds Bayesian end re-decision, and emits a unified cohort GTF plus per-sample
//! count and abundance matrices.

use anyhow::Context;
use clap::Args as ClapArgs;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use isobath_graph::{EdgeKind, Path, SegId, SpliceGraph};
use isobath_likelihood::{graph_walk_noise, CellJitterChannel, EndModel, LikMatrix, LikelihoodModel};
use isobath_locus::cohort::{merge_cohort_locus, plan_cohort_groups, CohortLocus, CohortLocusStub, PlannedCohortGroup};
use isobath_locus::BuiltLocus;
use isobath_reads::ReadClass;
use isobath_solve::cohort_solve::{apply_replicate_map_em, cohort_identify, cohort_select_with_paths};
use isobath_solve::colgen::{generate_columns, ColgenConfig};
use isobath_solve::pricing::{PriceConfig, PricingCtx};
use isobath_solve::{
    CandInfo, EmConfig, IdentifyConfig, SelectConfig, TIER_IDENTIFIED, TIER_MEMBER,
    TIER_REPRESENTATIVE,
};
use crate::solve_loci::{
    accumulate_bayes_phat_annot, accumulate_bayes_phat_denovo, bayes_select_target,
    calibrate_end_null, end_stats, estimate_end_model_with, estimate_noise_eps,
    finalize_bayes_phat, intron_chain, is_contig_sub, merge_bayes_counts, path_to_exons,
    seed_observed_chains, seg_path_introns, tid_of, unannotated_locus_lambda, BayesPhat, OntTerm,
};

#[derive(ClapArgs, Debug, Clone, serde::Serialize)]
pub struct Args {
    /// Per-sample built loci files (`.loci.bin[.zst|.gz]` or `.loci.jsonl[.zst|.gz]`, comma-separated or repeated `-l`).
    #[arg(short = 'l', long, value_delimiter = ',', help_heading = "Inputs")]
    pub loci: Vec<PathBuf>,
    /// Optional 2-column TSV sample sheet (`name<TAB>loci_path`, alternative to `--loci`/`--names`).
    #[arg(short = 's', long, help_heading = "Inputs")]
    pub samples: Option<PathBuf>,
    /// Optional sample names (comma-separated or repeated `-n`; defaults to file stems).
    #[arg(short = 'n', long, value_delimiter = ',', help_heading = "Inputs")]
    pub names: Vec<String>,
    /// Output prefix; writes {prefix}.gtf, {prefix}.id.gtf, {prefix}.counts_matrix.tsv,
    /// {prefix}.member_counts_matrix.tsv, {prefix}.theta_matrix.tsv, {prefix}.cohort_identify.tsv.
    #[arg(short = 'o', long, help_heading = "Output")]
    pub out: PathBuf,
    /// BIC penalty multiplier for novel selection.
    #[arg(long, default_value_t = 64.0)]
    pub lambda: f64,
    /// Annotated transcript selection factor (0 = free annotated inclusion).
    #[arg(long, default_value_t = 0.0)]
    pub guided_factor: f64,
    /// Extra penalty (nats) per novel splice junction.
    #[arg(long, default_value_t = 1.0)]
    pub lambda_junction: f64,
    /// Cell-jitter channel alpha (0.4 = R3/R4 default).
    #[arg(long, default_value_t = 0.4)]
    pub cell_jitter_alpha: f64,
    /// Candidate pool mode: "observed-chain" (default), "observed", or "auto".
    #[arg(long, default_value = "observed-chain")]
    pub candidates: String,
    /// Constrain candidates to pairwise-phased consecutive junctions (recommended for cohorts).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub phase_junction_pairs: bool,
    /// Minimum pooled read support for an unannotated consecutive junction pair.
    #[arg(long, default_value_t = 1)]
    pub min_phase_pair_reads: u32,
    /// Path cap for enumeration under --candidates auto.
    #[arg(long, default_value_t = 20000)]
    pub path_cap: usize,
    /// Novel prior model: "embedded-r4" (default R4.1 36-feature GBDT), "embedded-denovo",
    /// "embedded", "none", or path to JSON model.
    #[arg(long, default_value = "embedded-r4")]
    pub novel_prior: String,
    /// Routing for unannotated cohort loci (`CNL*`): "auto" (Empirical-Bayes lambda + prior
    /// blending, default), "legacy", or "denovo".
    #[arg(long, default_value = "auto")]
    pub unannotated_locus_mode: String,
    /// Apply prior log-odds shift to identification threshold as well.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub novel_prior_identify_shift: bool,
    /// Extra penalty per non-canonical novel junction (0 = off).
    #[arg(long, default_value_t = 0.0)]
    pub noncanon_penalty: f64,
    /// Extra penalty for A-rich internal priming 3' ends (0 = off).
    #[arg(long, default_value_t = 0.0)]
    pub internal_priming_penalty: f64,
    /// End-anchoring mode: "bayes" (default, pooled-odds Bayesian end rule) or "legacy".
    #[arg(long, default_value = "bayes")]
    pub end_anchor: String,
    /// Bayesian end-rule target: "adaptive" (default) or "b2".
    #[arg(long, default_value = "adaptive")]
    pub bayes_target: String,
    /// Prior probability that an annotated end is wrong (>50 bp from truth).
    #[arg(long, default_value_t = 0.25)]
    pub end_prior_err: f64,
    /// End-cluster tolerance (bp).
    #[arg(long, default_value_t = 50)]
    pub end_cluster_tol: i64,
    /// Annotated identification threshold multiplier.
    #[arg(long, default_value_t = 0.5)]
    pub annotated_delta_scale: f64,
    /// Extra threshold penalty (nats) per additional compatible sample (K_p - 1).
    #[arg(long, default_value_t = 0.5)]
    pub sample_df_penalty: f64,
    /// Minimum signal fraction (pooled or max-sample) for novel reported calls.
    #[arg(long, default_value_t = 0.01)]
    pub novel_min_theta: f64,
    /// Minimum pooled unique reads for identified tier.
    #[arg(long, default_value_t = 1.0)]
    pub min_unique: f64,
    /// Minimum shared posterior mass across samples to link an ambiguity family.
    #[arg(long, default_value_t = 1.0)]
    pub link_min_reads: f64,
    /// Minimum single-isoform locus read count for per-sample calibration.
    #[arg(long, default_value_t = 20)]
    pub em_min_reads: usize,
    /// De-duplicate same-intron-chain zero-unique representative siblings within --end-cluster-tol.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub dedup_end_variants: bool,
    /// Optional catalog-tier promotion of annotated fitted candidates with pooled assigned count >= threshold (0 = off).
    #[arg(long, default_value_t = 0.0)]
    pub catalog_min_count: f64,
    /// Confirm novel transcript ends against the per-sample truncation null before identification ("ratio" or "none").
    #[arg(long, default_value = "ratio")]
    pub end_confirm: String,
    #[arg(long, default_value_t = 0.05)]
    pub end_alpha: f64,
    #[arg(long, default_value_t = 100.0)]
    pub snap_window: f64,
    #[arg(long, default_value_t = 100.0)]
    pub end_min_dist: f64,
    #[arg(long, default_value_t = 10)]
    pub end_splice_tol: i64,
    #[arg(long, default_value_t = 3.0)]
    pub end_min_polya: f64,
    #[arg(long, default_value_t = 3.0)]
    pub end_ratio_floor: f64,
    #[arg(long, default_value_t = 20.0)]
    pub end_ratio_max_calibrated: f64,
    /// Affinity-gated Dirichlet-MAP EM replicate coupling strength (pseudo-reads at r=1.0; 0 = off).
    /// Strictly zero coupling when junction-expression or within-locus PSI correlation <= 0.85,
    /// protecting differential transcript usage across tissues (adapted from Confluence `irls.rs`, MIT License).
    #[arg(long, default_value_t = 0.0)]
    pub replicate_coupling: f64,
}

impl Args {
    fn parse_sample_sheet(sheet: &std::path::Path) -> anyhow::Result<Vec<(String, PathBuf)>> {
        use std::io::{BufRead, BufReader};
        let f = File::open(sheet).with_context(|| format!("open --samples {}", sheet.display()))?;
        let mut rows = Vec::new();
        for (idx, line) in BufReader::new(f).lines().enumerate() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = trimmed.split('\t').map(str::trim).collect();
            anyhow::ensure!(
                cols.len() >= 2,
                "{}:{}: expected tab-separated `<name>\\t<loci_path>`",
                sheet.display(),
                idx + 1
            );
            // Skip an optional header row such as `name\tloci` or `sample\tpath`.
            if rows.is_empty()
                && matches!(cols[0].to_ascii_lowercase().as_str(), "name" | "sample" | "sample_name")
                && matches!(cols[1].to_ascii_lowercase().as_str(), "loci" | "path" | "loci_path" | "file")
            {
                continue;
            }
            rows.push((cols[0].to_string(), PathBuf::from(cols[1])));
        }
        anyhow::ensure!(!rows.is_empty(), "--samples {} contains no sample rows", sheet.display());
        Ok(rows)
    }

    pub fn loci_paths(&self) -> anyhow::Result<Vec<PathBuf>> {
        if let Some(ref sheet) = self.samples {
            anyhow::ensure!(self.loci.is_empty(), "specify either --samples or --loci, not both");
            return Ok(Self::parse_sample_sheet(sheet)?.into_iter().map(|(_, p)| p).collect());
        }
        let paths: Vec<PathBuf> = self
            .loci
            .iter()
            .filter(|p| !p.as_os_str().is_empty())
            .cloned()
            .collect();
        anyhow::ensure!(
            !paths.is_empty(),
            "provide at least one sample via --loci <p1,p2,...> or --samples <samples.tsv>"
        );
        Ok(paths)
    }

    pub fn sample_names(&self, n: usize, paths: &[PathBuf]) -> anyhow::Result<Vec<String>> {
        if let Some(ref sheet) = self.samples {
            anyhow::ensure!(self.names.is_empty(), "cannot combine --names with --samples (names come from the sheet)");
            let names: Vec<String> = Self::parse_sample_sheet(sheet)?.into_iter().map(|(nm, _)| nm).collect();
            anyhow::ensure!(names.len() == n, "internal sample sheet length mismatch");
            return Ok(names);
        }
        if !self.names.is_empty() {
            let names: Vec<String> = self.names.iter().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
            anyhow::ensure!(names.len() == n, "--names count ({}) must match --loci count ({})", names.len(), n);
            Ok(names)
        } else {
            Ok(paths.iter().enumerate().map(|(i, p)| {
                p.file_stem()
                    .and_then(|s| s.to_str())
                    .map(|s| {
                        s.trim_end_matches(".loci.jsonl")
                            .trim_end_matches(".loci.bin")
                            .trim_end_matches(".loci")
                            .trim_end_matches(".bin")
                            .to_string()
                    })
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("sample_{i}"))
            }).collect())
        }
    }

    pub fn validate(&self) -> anyhow::Result<()> {
        use crate::validation::{choice, number};
        let paths = self.loci_paths()?;
        self.sample_names(paths.len(), &paths)?;
        choice("candidates", &self.candidates, &["observed-chain", "observed", "auto"])?;
        choice("end-anchor", &self.end_anchor, &["bayes", "legacy"])?;
        choice("bayes-target", &self.bayes_target, &["adaptive", "b2"])?;
        choice("end-confirm", &self.end_confirm, &["ratio", "none"])?;
        choice("unannotated-locus-mode", &self.unannotated_locus_mode, &["legacy", "auto", "denovo"])?;
        number("lambda", self.lambda, 0.0, f64::MAX)?;
        number("guided-factor", self.guided_factor, 0.0, f64::MAX)?;
        number("cell-jitter-alpha", self.cell_jitter_alpha, 0.0, 1.0)?;
        number("end-prior-err", self.end_prior_err, 0.0, 0.999999)?;
        number("annotated-delta-scale", self.annotated_delta_scale, 0.0, f64::MAX)?;
        number("sample-df-penalty", self.sample_df_penalty, 0.0, f64::MAX)?;
        number("novel-min-theta", self.novel_min_theta, 0.0, 1.0)?;
        number("min-unique", self.min_unique, 0.0, f64::MAX)?;
        number("catalog-min-count", self.catalog_min_count, 0.0, f64::MAX)?;
        number("replicate-coupling", self.replicate_coupling, 0.0, f64::MAX)?;
        Ok(())
    }
}

struct SampleCalib {
    name: String,
    n_loci: usize,
    em: EndModel,
    used_em: usize,
    eps: f64,
    used_eps: usize,
    bayes_phat: BayesPhat,
    ratio_star: f64,
    ratio_pa_star: f64,
}

#[derive(Clone)]
struct LocusJxnSummary {
    spliced_reads: f64,
    jxns: Vec<((i64, i64), f64)>,
}

fn extract_locus_jxn_summary(l: &BuiltLocus) -> Option<LocusJxnSummary> {
    if l.classes.is_empty() || l.graph.segments.is_empty() {
        return None;
    }
    let mut seg_coords: FxHashMap<SegId, (i64, i64)> = FxHashMap::default();
    for s in &l.graph.segments {
        seg_coords.insert(s.id, (s.start, s.end));
    }
    let jxn_edges: FxHashSet<(SegId, SegId)> = l
        .graph
        .edges
        .iter()
        .filter_map(|&(u, v, k)| matches!(k, EdgeKind::Junction { .. }).then_some((u, v)))
        .collect();
    if jxn_edges.is_empty() {
        return None;
    }
    let forward = l.spec.strand == '+';
    let mut by_jxn: FxHashMap<(i64, i64), f64> = FxHashMap::default();
    let mut spliced_reads = 0.0f64;
    for c in &l.classes {
        let mut any_j = false;
        for w in c.chain.windows(2) {
            if jxn_edges.contains(&(w[0], w[1])) {
                any_j = true;
                if let (Some(&(s0, e0)), Some(&(s1, e1))) = (seg_coords.get(&w[0]), seg_coords.get(&w[1])) {
                    let key = if forward { (e0, s1) } else { (e1, s0) };
                    *by_jxn.entry(key).or_insert(0.0) += c.count;
                }
            }
        }
        if any_j {
            spliced_reads += c.count;
        }
    }
    if by_jxn.is_empty() {
        return None;
    }
    let mut jxns: Vec<((i64, i64), f64)> = by_jxn.into_iter().collect();
    jxns.sort_unstable_by_key(|&(k, _)| k);
    Some(LocusJxnSummary { spliced_reads, jxns })
}

#[derive(Clone)]
struct CohortCall {
    locus: String,
    chrom: String,
    strand: char,
    path: Path,
    exons: Vec<(i64, i64)>,
    annotated_id: Option<String>,
    tier: u8,
    lrt: f64,
    sample_lrt: Vec<f64>,
    n_unique_total: f64,
    n_compatible_total: f64,
    n_samples_compat: usize,
    pooled_assigned: f64,
    pooled_assigned_reported: f64,
    sample_assigned: Vec<f64>,
    sample_assigned_reported: Vec<f64>,
    _sample_theta: Vec<f64>,
    sample_theta_reported: Vec<f64>,
    novel_junctions: u32,
    novel_ends: u32,
}

/// Pooled-odds Bayesian end re-decision across $K$ samples for a `CohortLocus`.
///
/// For each reported known chain, combines exact Bayesian posterior odds across samples:
/// `odds(ann wrong) = [pi/(1-pi)] * prod_k (1 - phat_k(L))^(-n_k)`.
/// PacBio samples (high `phat_k`) automatically carry high per-read evidence while truncated
/// ONT samples (low `phat_k`) stay conservative. Novel chains use pooled read-anchored ends.
fn cohort_bayes_end_redecision(
    cl: &CohortLocus,
    graph: &SpliceGraph,
    calibs: &[SampleCalib],
    tol: i64,
    pi: f64,
    adaptive: bool,
    calls: &mut [CohortCall],
) {
    let forward = cl.spec.strand == '+';
    let k_samples = calibs.len();
    let seg_lo: FxHashMap<SegId, (i64, i64)> = cl.graph.segments.iter().map(|s| (s.id, (s.start, s.end))).collect();
    let reported_tier = |t: u8| t == TIER_IDENTIFIED || t == TIER_REPRESENTATIVE;

    let mut groups: std::collections::BTreeMap<Vec<(i64, i64)>, Vec<usize>> = Default::default();
    for (i, c) in calls.iter().enumerate() {
        let k = intron_chain(&c.exons);
        if k.is_empty() { continue; }
        groups.entry(k).or_default().push(i);
    }
    type ChainRepEntry = (Vec<(i64, i64)>, Vec<f64>);
    let mut chain_rep: Vec<ChainRepEntry> = Vec::new();
    for (k, idxs) in &groups {
        let mut ts = vec![0.0; k_samples];
        let mut any = false;
        for &i in idxs {
            if reported_tier(calls[i].tier) {
                any = true;
                for (dst, &v) in ts.iter_mut().zip(&calls[i].sample_theta_reported) {
                    *dst += v.max(0.0);
                }
            }
        }
        if any { chain_rep.push((k.clone(), ts)); }
    }
    if chain_rep.is_empty() { return; }
    let chain_bounds: Vec<(i64, i64)> = chain_rep.iter().map(|(k, _)| (k[0].0, k[k.len() - 1].1)).collect();

    // Per-chain, per-sample raw assigned termini on genomic left & right.
    let mut left_by_sample: Vec<FxHashMap<usize, Vec<OntTerm>>> = (0..k_samples).map(|_| FxHashMap::default()).collect();
    let mut right_by_sample: Vec<FxHashMap<usize, Vec<OntTerm>>> = (0..k_samples).map(|_| FxHashMap::default()).collect();
    for s in 0..k_samples {
        for c in &cl.sample_classes[s] {
            if c.termini.is_empty() { continue; }
            let ci = seg_path_introns(&c.chain, &seg_lo);
            let comp: Vec<usize> = (0..chain_rep.len()).filter(|&i| is_contig_sub(&ci, &chain_rep[i].0)).collect();
            if comp.is_empty() { continue; }
            let tot_theta: f64 = comp.iter().map(|&i| chain_rep[i].1[s]).sum();
            for &idx in &comp {
                let frac = if comp.len() == 1 { 1.0 }
                    else if tot_theta > 0.0 { chain_rep[idx].1[s] / tot_theta }
                    else { 1.0 / comp.len() as f64 };
                let (first_donor, last_acc) = chain_bounds[idx];
                for &(gs, ge) in &c.termini {
                    if gs < first_donor { left_by_sample[s].entry(idx).or_default().push(OntTerm { pos: gs, w: frac, polya: c.polya }); }
                    if ge > last_acc { right_by_sample[s].entry(idx).or_default().push(OntTerm { pos: ge, w: frac, polya: c.polya }); }
                }
            }
        }
    }

    let decide_side = |per_s_terms: &[&[OntTerm]], ann: Option<i64>, side_idx: usize, outward_hi: bool, length: f64| -> Option<i64> {
        let mut all_terms: Vec<OntTerm> = Vec::new();
        for ts in per_s_terms {
            for t in *ts {
                all_terms.push(OntTerm { pos: t.pos, w: t.w, polya: t.polya });
            }
        }
        if all_terms.is_empty() { return None; }
        let plateau_all: f64 = all_terms.iter().map(|t| t.w).sum();
        let best_phat = per_s_terms.iter().enumerate()
            .filter(|(_, ts)| !ts.is_empty())
            .map(|(s, _)| calibs[s].bayes_phat.phat(side_idx, length))
            .fold(0.5_f64, f64::max);

        match ann {
            Some(a) => {
                let near_ann_w: f64 = all_terms.iter().filter(|t| (t.pos - a).abs() <= tol).map(|t| t.w).sum();
                let target_opt = bayes_select_target(&all_terms, outward_hi, plateau_all, tol, best_phat, adaptive);
                let target_is_outward = target_opt.is_some_and(|t| if outward_hi { t > a + tol } else { t < a - tol });
                // B1: keep `ann` when corroborated by >= 2 reads or >= 5% of cohort termini, or by
                // any read when no supported cluster extends strictly outward past `ann` (preventing
                // a single stray read in a deep locus from locking onto a jittered guide end).
                let b1_corroborated = near_ann_w >= 2.0
                    || (near_ann_w > 0.0 && near_ann_w >= 0.05 * plateau_all)
                    || (near_ann_w > 0.0 && !target_is_outward && !(best_phat >= 0.65 && plateau_all >= 20.0));
                if b1_corroborated {
                    return None;
                }
                let target = target_opt?;
                // B2: accept directly ONLY when the supported cluster itself extends outward past `ann`.
                if target_is_outward {
                    return Some(target);
                }
                // B3: inward shortening requires both a sharp cliff outward of `target` (adapted from
                // Confluence v2.1 `hybrid.rs`, MIT License) and positive pooled posterior log-odds.
                let trailing_w: f64 = all_terms
                    .iter()
                    .filter(|t| if outward_hi { t.pos > target + tol } else { t.pos < target - tol })
                    .map(|t| t.w)
                    .sum();
                let inward_cliff_ok = trailing_w <= 0.05 * plateau_all
                    || (best_phat >= 0.65 && trailing_w <= 0.10 * plateau_all);
                if !inward_cliff_ok {
                    return None;
                }
                let mut log_odds = (pi / (1.0 - pi)).ln();
                for (s, ts) in per_s_terms.iter().enumerate() {
                    if ts.is_empty() { continue; }
                    let nk: f64 = ts.iter().map(|t| t.w).sum();
                    let ph = calibs[s].bayes_phat.phat(side_idx, length);
                    log_odds -= nk * (1.0 - ph).max(1e-12).ln();
                }
                if log_odds > 0.0 { Some(target) } else { None }
            }
            None => {
                // Novel chain: re-place to outermost clean read-supported cluster when corroborating reads exist.
                bayes_select_target(&all_terms, outward_hi, plateau_all, tol, best_phat, adaptive)
            }
        }
    };

    let empty_slice: &[OntTerm] = &[];
    for (cidx, (k, _)) in chain_rep.iter().enumerate() {
        let idxs = &groups[k];
        let lt: Vec<&[OntTerm]> = (0..k_samples).map(|s| left_by_sample[s].get(&cidx).map(|v| v.as_slice()).unwrap_or(empty_slice)).collect();
        let rt: Vec<&[OntTerm]> = (0..k_samples).map(|s| right_by_sample[s].get(&cidx).map(|v| v.as_slice()).unwrap_or(empty_slice)).collect();
        let mut ann_left: Option<i64> = None;
        let mut ann_right: Option<i64> = None;
        for (_tid, ap) in &cl.annotated_paths {
            let ex = path_to_exons(graph, ap);
            if ex.len() >= 2 && intron_chain(&ex) == *k {
                ann_left = Some(ann_left.map_or(ex[0].0, |v: i64| v.min(ex[0].0)));
                ann_right = Some(ann_right.map_or(ex.last().unwrap().1, |v: i64| v.max(ex.last().unwrap().1)));
            }
        }
        for &vi in idxs {
            if !reported_tier(calls[vi].tier) { continue; }
            let length: f64 = calls[vi].exons.iter().map(|&(s, e)| (e - s) as f64).sum();
            // For novel chains, only move ends that are NOT corroborated by >=1 assigned read within tol.
            let is_novel = ann_left.is_none() && ann_right.is_none();
            let cl_pos = calls[vi].exons[0].0;
            let cr_pos = calls[vi].exons.last().unwrap().1;
            let nl = if is_novel && lt.iter().flat_map(|v| v.iter()).any(|t| (t.pos - cl_pos).abs() <= tol) {
                cl_pos
            } else {
                let side_idx = if forward { 0 } else { 1 };
                decide_side(&lt, ann_left, side_idx, false, length).unwrap_or(cl_pos)
            };
            let nr = if is_novel && rt.iter().flat_map(|v| v.iter()).any(|t| (t.pos - cr_pos).abs() <= tol) {
                cr_pos
            } else {
                let side_idx = if forward { 1 } else { 0 };
                decide_side(&rt, ann_right, side_idx, true, length).unwrap_or(cr_pos)
            };
            if nl == cl_pos && nr == cr_pos { continue; }
            let ex = &mut calls[vi].exons;
            let nlast = ex.len() - 1;
            if nl < ex[0].1 && nr > ex[nlast].0 {
                ex[0].0 = nl;
                ex[nlast].1 = nr;
            }
        }
    }
}

/// De-duplicate same-intron-chain zero-unique representative siblings within `tol`, and absorb
/// subordinate unannotated same-chain end-variants strictly within `end_min_dist` of an
/// already-reported annotated transcript, conserving per-sample and pooled reported counts/thetas.
fn dedup_cohort_calls(calls: &mut [CohortCall], tol: i64, end_min_dist: i64) -> FxHashSet<usize> {
    let mut suppressed: FxHashSet<usize> = FxHashSet::default();
    let mut chains: FxHashMap<Vec<(i64, i64)>, Vec<usize>> = FxHashMap::default();
    for (i, c) in calls.iter().enumerate() {
        if c.tier == TIER_IDENTIFIED || c.tier == TIER_REPRESENTATIVE {
            chains.entry(intron_chain(&c.exons)).or_default().push(i);
        }
    }
    let mut merges: Vec<(usize, usize)> = Vec::new();
    for (_, mut group) in chains {
        if group.len() < 2 { continue; }
        group.sort_by(|&a, &b| {
            let ka = (calls[a].annotated_id.is_some(), calls[a].pooled_assigned_reported);
            let kb = (calls[b].annotated_id.is_some(), calls[b].pooled_assigned_reported);
            kb.partial_cmp(&ka).unwrap()
                .then_with(|| tid_of(&calls[a].locus, &calls[a].path).cmp(&tid_of(&calls[b].locus, &calls[b].path)))
        });
        let mut done: FxHashSet<usize> = FxHashSet::default();
        for gi in 0..group.len() {
            let seed = group[gi];
            if done.contains(&seed) { continue; }
            done.insert(seed);
            let (ss, se) = (calls[seed].exons[0].0, calls[seed].exons.last().unwrap().1);
            for &other in group.iter().skip(gi + 1) {
                if done.contains(&other) { continue; }
                let (os, oe) = (calls[other].exons[0].0, calls[other].exons.last().unwrap().1);
                let near_positional = (ss - os).abs() <= tol
                    && (se - oe).abs() <= tol
                    && calls[other].tier == TIER_REPRESENTATIVE
                    && calls[other].n_unique_total < 1.0;
                let near_ann_novel_end = end_min_dist > 0
                    && calls[seed].annotated_id.is_some()
                    && calls[other].annotated_id.is_none()
                    && calls[other].pooled_assigned_reported <= calls[seed].pooled_assigned_reported
                    && (ss - os).abs() < end_min_dist
                    && (se - oe).abs() < end_min_dist;
                if near_positional || near_ann_novel_end {
                    done.insert(other);
                    suppressed.insert(other);
                    merges.push((seed, other));
                }
            }
        }
    }
    for (seed, other) in merges {
        let add_p = calls[other].pooled_assigned_reported;
        let add_sa = calls[other].sample_assigned_reported.clone();
        let add_st = calls[other].sample_theta_reported.clone();
        calls[seed].pooled_assigned_reported += add_p;
        for s in 0..add_sa.len() {
            calls[seed].sample_assigned_reported[s] += add_sa[s];
            calls[seed].sample_theta_reported[s] += add_st[s];
        }
    }
    suppressed
}

pub fn run(a: Args) -> anyhow::Result<serde_json::Value> {
    a.validate()?;
    let t_start = std::time::Instant::now();
    let loci_paths = a.loci_paths()?;
    let k_samples = loci_paths.len();
    let sample_names = a.sample_names(k_samples, &loci_paths)?;
    let need_affinity = a.replicate_coupling > 0.0 && k_samples >= 2;

    // 1. Pass 1: stream each sample sequentially (chunk-parallel inside each sample) to calibrate
    //    EndModel, eps, BayesPhat, and end-confirmation null while retaining only lightweight
    //    `CohortLocusStub` metadata (+ optional junction summaries when `--replicate-coupling > 0`).
    //    Peak Pass 1 memory is O(1) in K samples instead of O(K * full transcriptome).
    let cal_sp = crate::ui::spinner("Calibrating cohort samples");
    let mut calibs: Vec<SampleCalib> = Vec::with_capacity(k_samples);
    let mut all_stubs: Vec<CohortLocusStub> = Vec::new();
    let mut sample_n_lines: Vec<usize> = vec![0; k_samples];
    let mut sample_jxn_summaries: Vec<FxHashMap<usize, LocusJxnSummary>> = if need_affinity {
        (0..k_samples).map(|_| FxHashMap::default()).collect()
    } else {
        Vec::new()
    };

    for (k, path) in loci_paths.iter().enumerate() {
        cal_sp.set_message(format!("{}/{}: {}...", k + 1, k_samples, sample_names[k]));
        let mut seen_ids: FxHashSet<String> = FxHashSet::default();
        let zero_bayes = [[(0.0f64, 0.0f64); 5]; 2];
        let mut bayes_annot = zero_bayes;
        let mut bayes_denovo = zero_bayes;
        let mut annot_calib_loci: Vec<BuiltLocus> = Vec::new();
        let mut denovo_calib_loci: Vec<BuiltLocus> = Vec::new();
        let mut n_loci = 0usize;

        crate::validation::for_each_loci_chunk(path, true, true, 1024, |start_idx, chunk| {
            let ba = chunk
                .par_iter()
                .map(|l| accumulate_bayes_phat_annot(l, a.end_cluster_tol))
                .reduce(|| zero_bayes, merge_bayes_counts);
            bayes_annot = merge_bayes_counts(bayes_annot, ba);
            let annot_den: f64 = (0..2).flat_map(|s| (0..5).map(move |b| bayes_annot[s][b].1)).sum();
            if annot_den < 200.0 {
                let bd = chunk
                    .par_iter()
                    .map(|l| accumulate_bayes_phat_denovo(l, a.end_cluster_tol))
                    .reduce(|| zero_bayes, merge_bayes_counts);
                bayes_denovo = merge_bayes_counts(bayes_denovo, bd);
            }
            if need_affinity {
                let chunk_jxns: Vec<Option<LocusJxnSummary>> = chunk
                    .par_iter()
                    .map(extract_locus_jxn_summary)
                    .collect();
                for (offset, summary) in chunk_jxns.into_iter().enumerate() {
                    if let Some(s) = summary {
                        sample_jxn_summaries[k].insert(start_idx + offset, s);
                    }
                }
            }
            for (offset, mut l) in chunk.into_iter().enumerate() {
                let line_idx = start_idx + offset;
                anyhow::ensure!(
                    seen_ids.insert(l.spec.id.clone()),
                    "{}:{}: duplicate locus id {}",
                    path.display(),
                    line_idx + 1,
                    l.spec.id
                );
                anyhow::ensure!(
                    l.observation_version == 2,
                    "{}: solve-cohort requires observation_version=2 loci",
                    path.display()
                );
                n_loci += 1;
                all_stubs.push(CohortLocusStub {
                    sample_idx: k,
                    line_idx,
                    id: l.spec.id.clone(),
                    chrom: l.spec.chrom.clone(),
                    strand: l.spec.strand,
                    start: l.spec.start,
                    end: l.spec.end,
                    is_novel: l.spec.transcripts.is_empty(),
                });
                if l.annotated_paths.len() == 1 && l.n_reads >= a.em_min_reads {
                    l.end_refinements = None;
                    l.phased_junction_pairs = None;
                    l.junction_seq_meta = None;
                    l.end_seq_meta = None;
                    for c in &mut l.classes {
                        c.termini = Vec::new();
                    }
                    annot_calib_loci.push(l);
                    if annot_calib_loci.len() >= crate::calibration::MIN_ANNOT_CALIB_LOCI && !denovo_calib_loci.is_empty() {
                        denovo_calib_loci.clear();
                        denovo_calib_loci.shrink_to_fit();
                    }
                } else if annot_calib_loci.len() < crate::calibration::MIN_ANNOT_CALIB_LOCI
                    && crate::calibration::denovo_calibration_path(&l, a.em_min_reads).is_some()
                {
                    l.end_refinements = None;
                    l.phased_junction_pairs = None;
                    l.end_seq_meta = None;
                    for c in &mut l.classes {
                        c.termini = Vec::new();
                    }
                    denovo_calib_loci.push(l);
                }
            }
            Ok(())
        })?;
        drop(seen_ids);
        sample_n_lines[k] = n_loci;

        let calib_loci: Vec<BuiltLocus> = if annot_calib_loci.len() >= crate::calibration::MIN_ANNOT_CALIB_LOCI {
            drop(denovo_calib_loci);
            annot_calib_loci
        } else {
            annot_calib_loci.extend(denovo_calib_loci);
            annot_calib_loci
        };

        let (mut em, used_em) = estimate_end_model_with(&calib_loci, a.em_min_reads, "exp", crate::calibration::CalibEndReference::Mode);
        if used_em < 5 {
            tracing::warn!(sample=%sample_names[k], used_em, "few single-isoform loci; falling back to default EndModel");
            em = EndModel::default();
        }
        em.validate_joint().map_err(anyhow::Error::msg)?;
        let (eps, used_eps) = estimate_noise_eps(&calib_loci, a.em_min_reads);
        let bayes_phat = finalize_bayes_phat(bayes_annot, bayes_denovo);
        let end_confirm_on = a.end_confirm != "none";
        let (rc, rpa, _, _) = if end_confirm_on {
            calibrate_end_null(&calib_loci, a.em_min_reads, &em, eps, a.snap_window, a.end_alpha)
        } else {
            (f64::NAN, f64::NAN, 0, 0)
        };
        drop(calib_loci);

        let degen = |q: f64| !q.is_finite() || q > a.end_ratio_max_calibrated;
        let ratio_star = if end_confirm_on && degen(rc) { a.end_ratio_floor } else { rc.max(a.end_ratio_floor) };
        let ratio_pa_star = if end_confirm_on && degen(rpa) { a.end_ratio_floor } else { rpa.max(a.end_ratio_floor) };
        tracing::info!(
            sample=%sample_names[k], loci=n_loci, used_em, eps,
            t5=em.t5, t3=em.t3, phat5=bayes_phat.pooled[0], phat3=bayes_phat.pooled[1],
            ratio_star, ratio_pa_star,
            "sample calibrated (streaming)"
        );
        calibs.push(SampleCalib {
            name: sample_names[k].clone(),
            n_loci,
            em,
            used_em,
            eps,
            used_eps,
            bayes_phat,
            ratio_star,
            ratio_pa_star,
        });
    }
    cal_sp.finish_and_clear();
    crate::ui::step_done(
        "Calibrated cohort samples",
        &format!(
            "{} samples ({})",
            k_samples,
            crate::ui::fmt_secs(t_start.elapsed().as_secs_f64())
        ),
    );

    // Write calibration summary.
    {
        let mut cw = BufWriter::new(File::create(format!("{}.calibration.tsv", a.out.display()))?);
        writeln!(cw, "sample\tn_loci\tused_em\tt5\tt3\tscale5\tscale3\tpolya_sens\tpolya_fp\teps\tused_eps\tphat5_pooled\tphat3_pooled")?;
        for c in &calibs {
            writeln!(
                cw,
                "{}\t{}\t{}\t{:.6}\t{:.6}\t{:.2}\t{:.2}\t{:.6}\t{:.6}\t{:.6}\t{}\t{:.6}\t{:.6}",
                c.name, c.n_loci, c.used_em, c.em.t5, c.em.t3, c.em.scale5, c.em.scale3,
                c.em.polya_sens, c.em.polya_fp, c.eps, c.used_eps, c.bayes_phat.pooled[0], c.bayes_phat.pooled[1]
            )?;
        }
        cw.flush()?;
    }

    // Load novel prior model once (plus embedded-denovo for `--unannotated-locus-mode auto|denovo`).
    let (novel_prior_model, novel_prior_source) = match a.novel_prior.as_str() {
        "" | "none" => (None, "none".to_string()),
        "embedded" => (Some(crate::novel_prior::NovelPriorModel::embedded()?), "embedded".to_string()),
        "embedded-r4" => (Some(crate::novel_prior::NovelPriorModel::embedded_r4()?), "embedded-r4".to_string()),
        "embedded-denovo" => (Some(crate::novel_prior::NovelPriorModel::embedded_denovo()?), "embedded-denovo".to_string()),
        path => {
            let text = std::fs::read_to_string(path).with_context(|| format!("reading --novel-prior {path}"))?;
            (Some(crate::novel_prior::NovelPriorModel::parse(&text).map_err(|e| anyhow::anyhow!("{e}"))?), format!("file:{path}"))
        }
    };
    let unannot_denovo_prior_model = if novel_prior_model.is_some()
        && a.unannotated_locus_mode != "legacy"
        && a.novel_prior != "embedded-denovo"
    {
        Some(crate::novel_prior::NovelPriorModel::embedded_denovo()?)
    } else {
        None
    };
    let novel_prior_shift = if a.novel_prior_identify_shift { 1.0 } else { 0.0 };

    // 2. Plan deterministic cohort groups from lightweight stubs (tiny RAM, identical to `group_cohort_loci`).
    let t_plan = std::time::Instant::now();
    let plan = plan_cohort_groups(&all_stubs);
    let total_loci = plan.len();
    let n_annot_groups = plan.iter().filter(|g| g.novel_idx.is_none()).count();
    let n_unannot_groups = total_loci.saturating_sub(n_annot_groups);
    let unannot_model_active = n_annot_groups > 0 && a.unannotated_locus_mode != "legacy";

    // Assign chromosome appearance rank and per-line genomic coordinates for K-way lockstep streaming.
    let mut chrom_rank: FxHashMap<String, usize> = FxHashMap::default();
    let mut sample_coords: Vec<Vec<(usize, i64, i64)>> = sample_n_lines
        .iter()
        .map(|&n| vec![(usize::MAX, i64::MAX, i64::MAX); n])
        .collect();
    for st in &all_stubs {
        let next_r = chrom_rank.len();
        let cr = *chrom_rank.entry(st.chrom.clone()).or_insert(next_r);
        sample_coords[st.sample_idx][st.line_idx] = (cr, st.end, st.start);
    }
    drop(all_stubs);
    drop(chrom_rank);

    let mut line_to_slot: Vec<Vec<Option<(usize, usize)>>> = sample_n_lines
        .iter()
        .map(|&n| vec![None; n])
        .collect();
    for g in &plan {
        for (slot, &(si, li)) in g.members.iter().enumerate() {
            line_to_slot[si][li] = Some((g.group_id, slot));
        }
    }

    crate::ui::step_done(
        "Planned cohort groups",
        &format!(
            "{} unified loci across {} samples ({})",
            crate::ui::fmt_int(total_loci as u64),
            k_samples,
            crate::ui::fmt_secs(t_plan.elapsed().as_secs_f64())
        ),
    );
    tracing::info!(
        n_samples = k_samples,
        cohort_loci = total_loci,
        plan_seconds = t_plan.elapsed().as_secs_f64(),
        novel_prior = %novel_prior_source,
        "planned cohort loci (streaming)"
    );

    // 2b. Compute junction-expression + within-locus PSI affinity matrix from lightweight summaries.
    let affinity_weights: Vec<Vec<(usize, f64)>> = if need_affinity {
        let (weights, corrs) = compute_cohort_affinity_from_summaries(&plan, &sample_jxn_summaries, k_samples, a.replicate_coupling);
        for s in 0..k_samples {
            for sp in (s + 1)..k_samples {
                let (r_jxn, r_psi) = corrs[s][sp];
                let eta = weights[s].iter().find(|&&(j, _)| j == sp).map(|&(_, e)| e).unwrap_or(0.0);
                tracing::info!(
                    sample_a = %sample_names[s], sample_b = %sample_names[sp],
                    r_jxn, r_psi, eta,
                    "cohort replicate affinity"
                );
            }
        }
        weights
    } else {
        vec![Vec::new(); k_samples]
    };
    drop(sample_jxn_summaries);

    // 3. Pass 2: K-way streaming merge -> bounded continuous parallel solve -> canonical ordered writer.
    let mut gtf_rep = BufWriter::new(File::create(format!("{}.gtf", a.out.display()))?);
    let mut gtf_id = BufWriter::new(File::create(format!("{}.id.gtf", a.out.display()))?);
    let mut cnt_rep = BufWriter::new(File::create(format!("{}.counts_matrix.tsv", a.out.display()))?);
    let mut cnt_mem = BufWriter::new(File::create(format!("{}.member_counts_matrix.tsv", a.out.display()))?);
    let mut theta_rep = BufWriter::new(File::create(format!("{}.theta_matrix.tsv", a.out.display()))?);
    let mut id_tsv = BufWriter::new(File::create(format!("{}.cohort_identify.tsv", a.out.display()))?);

    let sample_hdr = sample_names.join("\t");
    writeln!(cnt_rep, "transcript_id\tlocus\ttier\tannotated_id\tn_samples_compat\tpooled_reads\t{sample_hdr}")?;
    writeln!(cnt_mem, "transcript_id\tlocus\ttier\tannotated_id\tn_samples_compat\tpooled_reads\t{sample_hdr}")?;
    writeln!(theta_rep, "transcript_id\tlocus\ttier\tannotated_id\t{sample_hdr}")?;
    let lrt_hdr = sample_names.iter().map(|n| format!("lrt_{n}")).collect::<Vec<_>>().join("\t");
    writeln!(id_tsv, "transcript_id\tlocus\tchrom\tstrand\ttier\tannotated_id\tnovel_junctions\tnovel_ends\tn_samples_compat\tn_unique_total\tn_compatible_total\tcohort_lrt\tpooled_assigned\tpooled_assigned_reported\t{lrt_hdr}\texons")?;

    let t_solve = std::time::Instant::now();
    let completed = std::sync::atomic::AtomicUsize::new(0);
    let cohort_pb = crate::ui::progress_bar(total_loci as u64, "Solving cohort loci", "loci");
    let (mut n_reported, mut n_identified, mut n_novel_reported) = (0usize, 0usize, 0usize);

    if total_loci > 0 {
        struct WorkItem {
            gid: usize,
            novel_idx: Option<usize>,
            /// Ordered `(sample_idx, line_idx, raw_record)` matching `plan[gid].members`.
            raw_members: Vec<(usize, usize, crate::validation::RawLociRecord)>,
        }
        let n_workers = rayon::current_num_threads().max(1);
        let chan_cap = (n_workers * 2).max(4);
        let (tx_work, rx_work) = std::sync::mpsc::sync_channel::<WorkItem>(chan_cap);
        let rx_work = std::sync::Mutex::new(rx_work);
        let (tx_done, rx_done) = std::sync::mpsc::sync_channel::<anyhow::Result<(usize, Vec<CohortCall>)>>(chan_cap);

        let plan_ref = &plan;
        let loci_paths_ref = &loci_paths;
        let sample_n_lines_ref = &sample_n_lines;
        let sample_coords_ref = &sample_coords;
        let line_to_slot_ref = &line_to_slot;
        let calibs_ref = &calibs;
        let novel_prior_ref = novel_prior_model.as_ref();
        let unannot_denovo_prior_ref = unannot_denovo_prior_model.as_ref();
        let affinity_ref = &affinity_weights;
        let a_ref = &a;
        let completed_ref = &completed;
        let cohort_pb_ref = &cohort_pb;

        std::thread::scope(|tscope| -> anyhow::Result<()> {
            // Reader thread: K-way coordinate-ordered streaming over all K sample files
            // (supports `.loci.bin[.gz]` and `.loci.jsonl[.gz]` transparently).
            let reader_handle = tscope.spawn(move || -> anyhow::Result<usize> {
                let mut readers: Vec<crate::validation::LociRecordReader> = loci_paths_ref
                    .iter()
                    .map(|p| crate::validation::LociRecordReader::open(p))
                    .collect::<anyhow::Result<_>>()?;
                let mut next_line: Vec<usize> = vec![0; k_samples];
                // gid -> (filled_count, slots of Option<RawLociRecord>)
                let mut pending: FxHashMap<usize, (usize, Vec<Option<crate::validation::RawLociRecord>>)> =
                    FxHashMap::default();
                let mut max_pending = 0usize;

                loop {
                    // 1. Skip any dropped duplicate novel lines immediately without buffering.
                    let mut skipped_any = false;
                    for s in 0..k_samples {
                        while next_line[s] < sample_n_lines_ref[s] && line_to_slot_ref[s][next_line[s]].is_none() {
                            let ok = readers[s].skip_record().with_context(|| {
                                format!("{}:{}: read locus record", loci_paths_ref[s].display(), next_line[s] + 1)
                            })?;
                            anyhow::ensure!(ok, "{}: unexpected EOF at record {}", loci_paths_ref[s].display(), next_line[s] + 1);
                            next_line[s] += 1;
                            skipped_any = true;
                        }
                    }
                    if skipped_any {
                        continue;
                    }

                    // 2. Prefer advancing a sample whose head line belongs to an already-open pending group
                    //    (fewest remaining members first) to drain the frontier immediately.
                    let mut chosen: Option<usize> = None;
                    let mut best_rem = usize::MAX;
                    for s in 0..k_samples {
                        let li = next_line[s];
                        if li >= sample_n_lines_ref[s] {
                            continue;
                        }
                        if let Some((gid, _)) = line_to_slot_ref[s][li] {
                            if let Some((filled, slots)) = pending.get(&gid) {
                                let rem = slots.len() - filled;
                                if rem < best_rem {
                                    best_rem = rem;
                                    chosen = Some(s);
                                    if rem == 1 {
                                        break;
                                    }
                                }
                            }
                        }
                    }

                    // 3. Otherwise advance the non-exhausted sample at the earliest genomic coordinate.
                    if chosen.is_none() {
                        let mut best_coord = (usize::MAX, i64::MAX, i64::MAX);
                        for s in 0..k_samples {
                            let li = next_line[s];
                            if li >= sample_n_lines_ref[s] {
                                continue;
                            }
                            let coord = sample_coords_ref[s][li];
                            if coord < best_coord {
                                best_coord = coord;
                                chosen = Some(s);
                            }
                        }
                    }

                    let Some(s) = chosen else {
                        break;
                    };
                    let li = next_line[s];
                    let raw = readers[s]
                        .read_record()
                        .with_context(|| {
                            format!("{}:{}: read locus record", loci_paths_ref[s].display(), li + 1)
                        })?
                        .with_context(|| {
                            format!("{}: unexpected EOF at record {}", loci_paths_ref[s].display(), li + 1)
                        })?;
                    next_line[s] += 1;

                    let (gid, slot) = line_to_slot_ref[s][li].expect("non-skipped line has slot");
                    let g = &plan_ref[gid];
                    if g.members.len() == 1 {
                        let item = WorkItem {
                            gid,
                            novel_idx: g.novel_idx,
                            raw_members: vec![(s, li, raw)],
                        };
                        if tx_work.send(item).is_err() {
                            break;
                        }
                    } else {
                        let entry = pending
                            .entry(gid)
                            .or_insert_with(|| {
                                let mut v = Vec::with_capacity(g.members.len());
                                v.resize_with(g.members.len(), || None);
                                (0, v)
                            });
                        if entry.1[slot].is_none() {
                            entry.0 += 1;
                        }
                        entry.1[slot] = Some(raw);
                        if entry.0 == g.members.len() {
                            let (_, slots) = pending.remove(&gid).unwrap();
                            let raw_members: Vec<(usize, usize, crate::validation::RawLociRecord)> = g
                                .members
                                .iter()
                                .zip(slots)
                                .map(|(&(ms, ml), opt_raw)| (ms, ml, opt_raw.expect("complete cohort group slot")))
                                .collect();
                            let item = WorkItem {
                                gid,
                                novel_idx: g.novel_idx,
                                raw_members,
                            };
                            if tx_work.send(item).is_err() {
                                break;
                            }
                        } else if pending.len() > max_pending {
                            max_pending = pending.len();
                        }
                    }
                }
                drop(tx_work);
                anyhow::ensure!(
                    pending.is_empty(),
                    "internal error: {} incomplete cohort groups at EOF",
                    pending.len()
                );
                Ok(max_pending)
            });

            // Writer thread: reorder completed cohort groups by canonical `gid` and stream to disk.
            let gtf_rep_ref = &mut gtf_rep;
            let gtf_id_ref = &mut gtf_id;
            let cnt_rep_ref = &mut cnt_rep;
            let cnt_mem_ref = &mut cnt_mem;
            let theta_rep_ref = &mut theta_rep;
            let id_tsv_ref = &mut id_tsv;
            let writer_handle = tscope.spawn(move || -> anyhow::Result<(usize, usize, usize)> {
                let tier_label = |t: u8| match t {
                    TIER_IDENTIFIED => "identified",
                    TIER_REPRESENTATIVE => "representative",
                    TIER_MEMBER => "member",
                    _ => "none",
                };
                let mut reorder: std::collections::BTreeMap<usize, Vec<CohortCall>> = std::collections::BTreeMap::new();
                let mut next_write = 0usize;
                let (mut rep_cnt, mut id_cnt, mut nov_cnt) = (0usize, 0usize, 0usize);

                let mut write_group = |mut calls: Vec<CohortCall>| -> anyhow::Result<()> {
                    let suppressed = if a_ref.dedup_end_variants {
                        dedup_cohort_calls(&mut calls, a_ref.end_cluster_tol, a_ref.end_min_dist.round() as i64)
                    } else {
                        FxHashSet::default()
                    };
                    for (idx, c) in calls.iter().enumerate() {
                        let tid = tid_of(&c.locus, &c.path);
                        let ann = c.annotated_id.as_deref().unwrap_or(".");
                        let tlab = tier_label(c.tier);
                        let exons_str = c.exons.iter().map(|(s, e)| format!("{s}-{e}")).collect::<Vec<_>>().join(",");
                        let lrt_cols = c.sample_lrt.iter().map(|v| format!("{v:.4}")).collect::<Vec<_>>().join("\t");
                        let mem_cols = c.sample_assigned.iter().map(|v| format!("{v:.4}")).collect::<Vec<_>>().join("\t");
                        writeln!(
                            cnt_mem_ref,
                            "{tid}\t{}\t{tlab}\t{ann}\t{}\t{:.4}\t{mem_cols}",
                            c.locus, c.n_samples_compat, c.pooled_assigned
                        )?;
                        writeln!(
                            id_tsv_ref,
                            "{tid}\t{}\t{}\t{}\t{tlab}\t{ann}\t{}\t{}\t{}\t{:.2}\t{:.2}\t{:.4}\t{:.4}\t{:.4}\t{lrt_cols}\t{exons_str}",
                            c.locus, c.chrom, c.strand, c.novel_junctions, c.novel_ends, c.n_samples_compat,
                            c.n_unique_total, c.n_compatible_total, c.lrt, c.pooled_assigned, c.pooled_assigned_reported
                        )?;
                        let is_rep = (c.tier == TIER_IDENTIFIED || c.tier == TIER_REPRESENTATIVE) && !suppressed.contains(&idx);
                        if !is_rep { continue; }
                        rep_cnt += 1;
                        if c.tier == TIER_IDENTIFIED { id_cnt += 1; }
                        if c.annotated_id.is_none() { nov_cnt += 1; }

                        let rep_cols = c.sample_assigned_reported.iter().map(|v| format!("{v:.4}")).collect::<Vec<_>>().join("\t");
                        let th_cols = c.sample_theta_reported.iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join("\t");
                        writeln!(
                            cnt_rep_ref,
                            "{tid}\t{}\t{tlab}\t{ann}\t{}\t{:.4}\t{rep_cols}",
                            c.locus, c.n_samples_compat, c.pooled_assigned_reported
                        )?;
                        writeln!(theta_rep_ref, "{tid}\t{}\t{tlab}\t{ann}\t{th_cols}", c.locus)?;

                        write_gtf_entry(gtf_rep_ref, c, &tid, tlab)?;
                        if c.tier == TIER_IDENTIFIED {
                            write_gtf_entry(gtf_id_ref, c, &tid, tlab)?;
                        }
                    }
                    Ok(())
                };

                for msg in rx_done {
                    let (gid, calls) = msg?;
                    reorder.insert(gid, calls);
                    while let Some(ready) = reorder.remove(&next_write) {
                        write_group(ready)?;
                        next_write += 1;
                    }
                }
                for (_, ready) in reorder {
                    write_group(ready)?;
                }
                Ok((rep_cnt, id_cnt, nov_cnt))
            });

            // Rayon workers: parse JSON, merge per-sample graphs, solve, and drop immediately.
            let rx_work_ref = &rx_work;
            rayon::scope(|rscope| {
                for _ in 0..n_workers {
                    let tx = tx_done.clone();
                    rscope.spawn(move |_| loop {
                        let item = match rx_work_ref.lock().unwrap().recv() {
                            Ok(it) => it,
                            Err(_) => break,
                        };
                        let res = (|| -> anyhow::Result<(usize, Vec<CohortCall>)> {
                            let mut parsed: Vec<(usize, BuiltLocus)> = Vec::with_capacity(item.raw_members.len());
                            for (si, li, raw) in item.raw_members {
                                let l: BuiltLocus = raw.decode().with_context(|| {
                                    format!("{}:{}: invalid locus record", loci_paths_ref[si].display(), li + 1)
                                })?;
                                parsed.push((si, l));
                            }
                            let refs: Vec<(usize, &BuiltLocus)> = parsed.iter().map(|(si, l)| (*si, l)).collect();
                            let mut cl = merge_cohort_locus(k_samples, &refs);
                            drop(parsed);
                            if let Some(nl_idx) = item.novel_idx {
                                cl.spec.id = format!(
                                    "CNL{}_{}_{}_{}_{}",
                                    nl_idx, cl.spec.chrom, cl.spec.strand, cl.spec.start, cl.spec.end
                                );
                            }
                            let calls = solve_one_cohort_locus(
                                &cl,
                                calibs_ref,
                                novel_prior_ref,
                                unannot_denovo_prior_ref,
                                unannot_model_active,
                                n_annot_groups,
                                n_unannot_groups,
                                novel_prior_shift,
                                affinity_ref,
                                a_ref,
                            );
                            let done = completed_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                            cohort_pb_ref.inc(1);
                            if done.is_multiple_of(2000) || done == total_loci {
                                tracing::info!(
                                    completed = done,
                                    total = total_loci,
                                    elapsed_seconds = t_solve.elapsed().as_secs_f64(),
                                    "cohort solve progress"
                                );
                            }
                            Ok((item.gid, calls))
                        })();
                        let is_err = res.is_err();
                        if tx.send(res).is_err() || is_err {
                            break;
                        }
                    });
                }
            });
            drop(tx_done);

            let max_pending = reader_handle
                .join()
                .map_err(|_| anyhow::anyhow!("streaming cohort reader thread panicked"))??;
            let (rep_cnt, id_cnt, nov_cnt) = writer_handle
                .join()
                .map_err(|_| anyhow::anyhow!("streaming cohort writer thread panicked"))??;
            n_reported = rep_cnt;
            n_identified = id_cnt;
            n_novel_reported = nov_cnt;
            tracing::info!(max_pending_groups = max_pending, "streaming cohort merge frontier peak");
            Ok(())
        })?;
    }

    cohort_pb.finish_and_clear();
    crate::ui::step_done(
        "Solved cohort loci",
        &format!(
            "{} loci ({})",
            crate::ui::fmt_int(total_loci as u64),
            crate::ui::fmt_secs(t_solve.elapsed().as_secs_f64())
        ),
    );
    gtf_rep.flush()?;
    gtf_id.flush()?;
    cnt_rep.flush()?;
    cnt_mem.flush()?;
    theta_rep.flush()?;
    id_tsv.flush()?;

    let total_secs = t_start.elapsed().as_secs_f64();
    tracing::info!(
        n_samples = k_samples,
        cohort_loci = total_loci,
        n_reported,
        n_identified,
        n_novel_reported,
        seconds = total_secs,
        "solve-cohort finished"
    );
    Ok(serde_json::json!({
        "n_samples": k_samples,
        "samples": sample_names,
        "cohort_loci": total_loci,
        "n_reported": n_reported,
        "n_identified": n_identified,
        "n_novel_reported": n_novel_reported,
        "elapsed_seconds": total_secs,
    }))
}

fn write_gtf_entry(w: &mut impl Write, c: &CohortCall, tid: &str, tier: &str) -> anyhow::Result<()> {
    if c.exons.is_empty() { return Ok(()); }
    let start = c.exons.first().unwrap().0 + 1;
    let end = c.exons.last().unwrap().1;
    let ann_attr = match &c.annotated_id {
        Some(id) => format!(" reference_id \"{id}\";"),
        None => String::new(),
    };
    writeln!(
        w,
        "{}\tisobath_cohort\ttranscript\t{start}\t{end}\t.\t{}\t.\tgene_id \"{}\"; transcript_id \"{tid}\"; tier \"{tier}\"; cohort_lrt \"{:.4}\"; n_samples_compat \"{}\"; assigned_reads \"{:.4}\";{ann_attr}",
        c.chrom, c.strand, c.locus, c.lrt, c.n_samples_compat, c.pooled_assigned_reported
    )?;
    for (ei, &(s, e)) in c.exons.iter().enumerate() {
        writeln!(
            w,
            "{}\tisobath_cohort\texon\t{}\t{e}\t.\t{}\t.\tgene_id \"{}\"; transcript_id \"{tid}\"; exon_number \"{}\";",
            c.chrom, s + 1, c.strand, c.locus, ei + 1
        )?;
    }
    Ok(())
}

fn pearson_corr(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len().min(ys.len());
    if n < 3 {
        return 0.0;
    }
    let mx = xs[..n].iter().sum::<f64>() / n as f64;
    let my = ys[..n].iter().sum::<f64>() / n as f64;
    let (mut num, mut vx, mut vy) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let dx = xs[i] - mx;
        let dy = ys[i] - my;
        num += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    let den = (vx * vy).sqrt();
    if den > 1e-12 { (num / den).clamp(-1.0, 1.0) } else { 0.0 }
}

type AffinityOutput = (Vec<Vec<(usize, f64)>>, Vec<Vec<(f64, f64)>>);

fn finalize_cohort_affinity(
    jxn_vecs: &[Vec<f64>],
    psi_vecs: &[Vec<f64>],
    k_samples: usize,
    tau: f64,
) -> AffinityOutput {
    let mut weights: Vec<Vec<(usize, f64)>> = vec![Vec::new(); k_samples];
    let mut corrs: Vec<Vec<(f64, f64)>> = vec![vec![(0.0, 0.0); k_samples]; k_samples];
    for s in 0..k_samples {
        corrs[s][s] = (1.0, 1.0);
        for sp in (s + 1)..k_samples {
            let r_jxn = pearson_corr(&jxn_vecs[s], &jxn_vecs[sp]);
            let r_psi = if psi_vecs[s].len() >= 5 {
                pearson_corr(&psi_vecs[s], &psi_vecs[sp])
            } else {
                r_jxn
            };
            corrs[s][sp] = (r_jxn, r_psi);
            corrs[sp][s] = (r_jxn, r_psi);
            let r_min = r_jxn.min(r_psi);
            if r_min > 0.85 {
                let eta = tau * ((r_min - 0.85) / 0.15).min(1.0);
                weights[s].push((sp, eta));
                weights[sp].push((s, eta));
            }
        }
    }
    (weights, corrs)
}

/// Streaming cohort affinity: computes the exact same pairwise junction-expression (`r_jxn`) and
/// within-locus PSI (`r_psi`) affinity matrix from lightweight per-sample `LocusJxnSummary` maps
/// without retaining any `CohortLocus` structs in RAM (adapted from Confluence `irls.rs`, MIT License).
fn compute_cohort_affinity_from_summaries(
    plan: &[PlannedCohortGroup],
    summaries: &[FxHashMap<usize, LocusJxnSummary>],
    k_samples: usize,
    tau: f64,
) -> AffinityOutput {
    let mut jxn_vecs: Vec<Vec<f64>> = vec![Vec::new(); k_samples];
    let mut psi_vecs: Vec<Vec<f64>> = vec![Vec::new(); k_samples];

    for g in plan {
        let mut by_jxn: std::collections::BTreeMap<(i64, i64), Vec<f64>> = std::collections::BTreeMap::new();
        let mut locus_spliced = vec![0.0f64; k_samples];
        for &(s, li) in &g.members {
            if let Some(sum) = summaries[s].get(&li) {
                locus_spliced[s] += sum.spliced_reads;
                for &(jxn, cnt) in &sum.jxns {
                    by_jxn.entry(jxn).or_insert_with(|| vec![0.0; k_samples])[s] += cnt;
                }
            }
        }
        let multi_jxn = by_jxn.len() >= 2;
        for counts in by_jxn.values() {
            let pooled: f64 = counts.iter().sum();
            if pooled < 5.0 {
                continue;
            }
            for s in 0..k_samples {
                jxn_vecs[s].push(counts[s].ln_1p());
            }
            if multi_jxn && locus_spliced.iter().all(|&t| t >= 5.0) {
                for s in 0..k_samples {
                    psi_vecs[s].push((counts[s] / locus_spliced[s]).min(1.0));
                }
            }
        }
    }
    finalize_cohort_affinity(&jxn_vecs, &psi_vecs, k_samples, tau)
}

/// Compute pairwise sample affinity directly from materialized `CohortLocus` slices (used by unit tests).
#[cfg(test)]
fn compute_cohort_affinity(
    cohort_loci: &[CohortLocus],
    k_samples: usize,
    tau: f64,
) -> AffinityOutput {
    let mut jxn_vecs: Vec<Vec<f64>> = vec![Vec::new(); k_samples];
    let mut psi_vecs: Vec<Vec<f64>> = vec![Vec::new(); k_samples];

    for cl in cohort_loci {
        let graph = SpliceGraph::from_export(&cl.graph);
        let mut by_jxn: std::collections::BTreeMap<(SegId, SegId), Vec<f64>> = std::collections::BTreeMap::new();
        let mut locus_spliced = vec![0.0f64; k_samples];
        for (s, sc) in cl.sample_classes.iter().enumerate() {
            for c in sc {
                let mut any_j = false;
                for w in c.chain.windows(2) {
                    if matches!(graph.edge_kind(w[0], w[1]), Some(EdgeKind::Junction { .. })) {
                        any_j = true;
                        by_jxn
                            .entry((w[0], w[1]))
                            .or_insert_with(|| vec![0.0; k_samples])[s] += c.count;
                    }
                }
                if any_j {
                    locus_spliced[s] += c.count;
                }
            }
        }
        let multi_jxn = by_jxn.len() >= 2;
        for counts in by_jxn.values() {
            let pooled: f64 = counts.iter().sum();
            if pooled < 5.0 {
                continue;
            }
            for s in 0..k_samples {
                jxn_vecs[s].push(counts[s].ln_1p());
            }
            if multi_jxn && locus_spliced.iter().all(|&t| t >= 5.0) {
                for s in 0..k_samples {
                    psi_vecs[s].push((counts[s] / locus_spliced[s]).min(1.0));
                }
            }
        }
    }
    finalize_cohort_affinity(&jxn_vecs, &psi_vecs, k_samples, tau)
}

#[allow(clippy::too_many_arguments)]
fn solve_one_cohort_locus(
    cl: &CohortLocus,
    calibs: &[SampleCalib],
    novel_prior_model: Option<&crate::novel_prior::NovelPriorModel>,
    unannot_denovo_prior_model: Option<&crate::novel_prior::NovelPriorModel>,
    unannot_model_active: bool,
    n_annot_groups: usize,
    n_unannot_groups: usize,
    novel_prior_shift: f64,
    affinity_weights: &[Vec<(usize, f64)>],
    a: &Args,
) -> Vec<CohortCall> {
    let k_samples = calibs.len();
    if cl.graph.segments.is_empty() || cl.sample_classes.iter().all(|sc| sc.is_empty()) {
        return Vec::new();
    }
    let graph = SpliceGraph::from_export(&cl.graph);
    let mut seg_lens = vec![0.0; cl.graph.segments.len()];
    for sg in &cl.graph.segments {
        seg_lens[sg.id as usize] = (sg.end - sg.start) as f64;
    }

    // Build pairwise-phased allowed junction pairs across the cohort.
    let phased_allowed: Option<FxHashSet<isobath_graph::JxnPair>> = if a.phase_junction_pairs {
        let mut set = FxHashSet::default();
        for &(u1, v1, u2, v2, cnt, is_ann) in &cl.phased_junction_pairs {
            if is_ann || cnt >= a.min_phase_pair_reads {
                set.insert(((u1, v1), (u2, v2)));
            }
        }
        Some(set)
    } else { None };

    // Build merged read-class list for candidate seeding & novel-prior feature extraction.
    let mut pooled_classes: Vec<ReadClass> = Vec::new();
    for sc in &cl.sample_classes {
        pooled_classes.extend(sc.iter().cloned());
    }

    // Generate union candidate pool.
    let observed = a.candidates == "observed" || a.candidates == "observed-chain";
    let observed_chain = a.candidates == "observed-chain";
    let mut paths: Vec<Path> = if !observed {
        let enumerated = if let Some(ref allowed) = phased_allowed {
            graph.enumerate_paths_phased(a.path_cap, allowed)
        } else {
            graph.enumerate_paths(a.path_cap)
        };
        if let Some(p) = enumerated {
            p
        } else {
            // Over-cap fallback: annotated + observed chains + phased pricing on highest-depth sample.
            let mut seed: Vec<Path> = cl.annotated_paths.iter().map(|(_, p)| p.clone()).filter(|p| graph.contains_path(p)).collect();
            for c in &pooled_classes {
                if c.at_start && c.at_end {
                    let p = Path(c.chain.clone());
                    if graph.contains_path(&p) && !seed.contains(&p) { seed.push(p); }
                }
            }
            seed_observed_chains(&graph, &pooled_classes, None, &mut seed);
            if let Some((best_k, _)) = cl.sample_n_reads.iter().enumerate().max_by_key(|&(_, &n)| n) {
                if !cl.sample_classes[best_k].is_empty() {
                    let em = calibs[best_k].em;
                    let eps = calibs[best_k].eps;
                    let qk = graph_walk_noise(&cl.graph, &cl.sample_classes[best_k], 1000.0, em.polya_rate()).unwrap_or_default();
                    let ch = if a.cell_jitter_alpha > 0.0 {
                        CellJitterChannel::new(&cl.graph, &cl.sample_classes[best_k], a.cell_jitter_alpha).ok()
                    } else { None };
                    let mut ctx = match ch.as_ref() {
                        Some(c) => PricingCtx::new_with_channel(&cl.graph, &cl.sample_classes[best_k], &em, c),
                        None => PricingCtx::new(&cl.graph, &cl.sample_classes[best_k], &em),
                    };
                    if let Some(ref allowed) = phased_allowed {
                        let pairs_vec: Vec<_> = allowed.iter().copied().collect();
                        ctx = ctx.with_phased_pairs(&pairs_vec);
                    }
                    let build_k = |ps: &[Path]| -> LikMatrix {
                        let lik = match ch.as_ref() {
                            Some(c) => LikMatrix::build_with_channel(&LikelihoodModel::L1(em), &cl.sample_classes[best_k], ps, &|s| seg_lens[s as usize], c),
                            None => LikMatrix::build(&LikelihoodModel::L1(em), &cl.sample_classes[best_k], ps, &|s| seg_lens[s as usize]),
                        };
                        lik.with_background(eps, qk.clone()).expect("validated background")
                    };
                    let n_tot: f64 = cl.sample_classes[best_k].iter().map(|c| c.count).sum();
                    let bic0 = 0.5 * n_tot.max(1.0).ln() * a.lambda;
                    let penalty_of = |p: &Path| -> f64 { bic0 + a.lambda_junction * graph.path_novelty(p).novel_junctions as f64 };
                    let cfg = ColgenConfig {
                        max_rounds: 32,
                        k_best: 8,
                        max_columns: 400,
                        price: PriceConfig { lambda_j: a.lambda_junction, ..PriceConfig::default() },
                        ..ColgenConfig::default()
                    };
                    let cols = generate_columns(&graph, &ctx, &cl.sample_classes[best_k], &em, &seed, &build_k, &penalty_of, cfg);
                    cols.paths
                } else { seed }
            } else { seed }
        }
    } else {
        let mut seed: Vec<Path> = cl.annotated_paths.iter().map(|(_, p)| p.clone()).filter(|p| graph.contains_path(p)).collect();
        for c in &pooled_classes {
            if c.at_start && c.at_end {
                let p = Path(c.chain.clone());
                if graph.contains_path(&p) && !seed.contains(&p) { seed.push(p); }
            }
        }
        if observed_chain {
            seed_observed_chains(&graph, &pooled_classes, None, &mut seed);
        }
        seed
    };

    // Enforce pairwise phasing and prune unwitnessed terminal-segment grafts on `auto` pools.
    let annotated_set: FxHashSet<&Path> = cl.annotated_paths.iter().map(|(_, p)| p).collect();
    if let Some(ref allowed) = phased_allowed {
        paths.retain(|p| annotated_set.contains(p) || graph.is_path_phased(p, allowed));
    }
    if !observed {
        crate::solve_loci::filter_terminal_grafts(&graph, &pooled_classes, &cl.annotated_paths, &mut paths);
    }
    if paths.is_empty() {
        return Vec::new();
    }

    // Build per-sample background q and jitter channels once for this locus.
    let mut sample_qs: Vec<Vec<f64>> = Vec::with_capacity(k_samples);
    let mut sample_chs: Vec<Option<CellJitterChannel>> = Vec::with_capacity(k_samples);
    for (s, sc) in cl.sample_classes.iter().enumerate() {
        if sc.is_empty() {
            sample_qs.push(Vec::new());
            sample_chs.push(None);
        } else {
            let em = calibs[s].em;
            let q = graph_walk_noise(&cl.graph, sc, 1000.0, em.polya_rate())
                .unwrap_or_else(|_| vec![1.0 / sc.len().max(1) as f64; sc.len()]);
            let ch = if a.cell_jitter_alpha > 0.0 {
                CellJitterChannel::new(&cl.graph, sc, a.cell_jitter_alpha).ok()
            } else { None };
            sample_qs.push(q);
            sample_chs.push(ch);
        }
    }

    let build_sample_liks = |ps: &[Path]| -> Vec<LikMatrix> {
        (0..k_samples).map(|s| {
            let em = calibs[s].em;
            let lik = match sample_chs[s].as_ref() {
                Some(ch) => LikMatrix::build_with_channel(&LikelihoodModel::L1(em), &cl.sample_classes[s], ps, &|id| seg_lens[id as usize], ch),
                None => LikMatrix::build(&LikelihoodModel::L1(em), &cl.sample_classes[s], ps, &|id| seg_lens[id as usize]),
            };
            if cl.sample_classes[s].is_empty() {
                lik
            } else {
                lik.with_background(calibs[s].eps, sample_qs[s].clone()).expect("validated background")
            }
        }).collect()
    };

    let novelty: Vec<_> = paths.iter().map(|p| {
        let mut n = graph.path_novelty(p);
        n.annotated_transcript = annotated_set.contains(p);
        n
    }).collect();
    let liks = build_sample_liks(&paths);
    let lik_refs: Vec<&LikMatrix> = liks.iter().collect();
    let n_total: f64 = liks.iter().map(|l| l.total_count()).sum();
    if n_total <= 0.0 {
        return Vec::new();
    }

    // Compute per-sample and pooled compatible/unique read counts across the cohort.
    let mut compat_pooled = vec![0.0; paths.len()];
    let mut unique_pooled = vec![0.0; paths.len()];
    let all_active = vec![true; paths.len()];
    let mut sample_compats: Vec<Vec<f64>> = Vec::with_capacity(k_samples);
    let mut sample_uniques: Vec<Vec<f64>> = Vec::with_capacity(k_samples);
    for l in &liks {
        if l.total_count() == 0.0 {
            sample_compats.push(vec![0.0; paths.len()]);
            sample_uniques.push(vec![0.0; paths.len()]);
            continue;
        }
        let c = l.compatible_counts();
        let u = l.unique_counts(&all_active);
        for p in 0..paths.len() {
            compat_pooled[p] += c[p];
            unique_pooled[p] += u[p];
        }
        sample_compats.push(c);
        sample_uniques.push(u);
    }

    let is_unannot_locus = cl.annotated_paths.is_empty();
    let (m_eff, unannot_pi_u) = if is_unannot_locus && unannot_model_active {
        unannotated_locus_lambda(a.lambda, n_annot_groups, n_unannot_groups, &a.unannotated_locus_mode)
    } else {
        (a.lambda, 0.0)
    };
    let active_prior_model = if is_unannot_locus && unannot_model_active && a.unannotated_locus_mode == "denovo" {
        unannot_denovo_prior_model.or(novel_prior_model)
    } else {
        novel_prior_model
    };
    let blend_prior_on = is_unannot_locus && unannot_model_active && a.unannotated_locus_mode == "auto";
    let eval_prior_ell = |f: &crate::novel_prior::CandidateFeatures| -> f64 {
        if let (true, Some(gm), Some(dm)) = (blend_prior_on, novel_prior_model, unannot_denovo_prior_model) {
            crate::novel_prior::NovelPriorModel::blend_log_odds(gm, dm, f, unannot_pi_u)
        } else if let Some(model) = active_prior_model {
            model.log_odds(f)
        } else {
            0.0
        }
    };

    let need_features = active_prior_model.is_some() || a.noncanon_penalty > 0.0 || a.internal_priming_penalty > 0.0;
    let mut ell = vec![0.0; paths.len()];
    if need_features {
        let mut seg_start = std::collections::HashMap::new();
        let mut seg_end = std::collections::HashMap::new();
        for s in graph.segments() { seg_start.insert(s.id, s.start); seg_end.insert(s.id, s.end); }
        let ann_flags: Vec<bool> = novelty.iter().map(|n| n.annotated_transcript).collect();
        let comp_fn = |len: f64| -> (f64, f64) {
            let mut w_tot = 0.0;
            let mut p5 = 0.0;
            let mut p3 = 0.0;
            for s in 0..k_samples {
                let w = liks[s].total_count();
                if w > 0.0 {
                    w_tot += w;
                    p5 += w * calibs[s].bayes_phat.phat(0, len);
                    p3 += w * calibs[s].bayes_phat.phat(1, len);
                }
            }
            if w_tot > 0.0 { (p5 / w_tot, p3 / w_tot) } else { (f64::NAN, f64::NAN) }
        };
        let feats = crate::novel_prior::compute_locus_features(
            &graph, &pooled_classes, &paths, &novelty, &ann_flags,
            &compat_pooled, &unique_pooled, &seg_start, &seg_end, &seg_lens,
            &cl.annotated_paths, cl.spec.strand,
            cl.junction_seq_meta.as_deref(), cl.end_seq_meta.as_deref(),
            Some(&cl.phased_junction_pairs),
            Some(&comp_fn),
        );
        if active_prior_model.is_some() {
            for (p, f) in feats.iter().enumerate() {
                if !novelty[p].annotated_transcript {
                    ell[p] = eval_prior_ell(f);
                }
            }
            // P1.1 (1-of-N cell-type-specific preservation): in multi-sample cohorts, evaluate
            // novel-prior features per active sample and keep the strongest per-sample log-odds
            // so a genuine isoform expressed strongly in 1 of N cell types is not diluted to a
            // trace fraction by pooled depth from the other N - 1 samples.
            if k_samples > 1 {
                for s in 0..k_samples {
                    if liks[s].total_count() <= 0.0 || cl.sample_classes[s].is_empty() {
                        continue;
                    }
                    let has_active_novel = (0..paths.len()).any(|p| {
                        !novelty[p].annotated_transcript
                            && (sample_compats[s][p] >= 2.0 || sample_uniques[s][p] >= 1.0)
                    });
                    if !has_active_novel {
                        continue;
                    }
                    let comp_s = |len: f64| -> (f64, f64) {
                        (calibs[s].bayes_phat.phat(0, len), calibs[s].bayes_phat.phat(1, len))
                    };
                    let feats_s = crate::novel_prior::compute_locus_features(
                        &graph, &cl.sample_classes[s], &paths, &novelty, &ann_flags,
                        &sample_compats[s], &sample_uniques[s], &seg_start, &seg_end, &seg_lens,
                        &cl.annotated_paths, cl.spec.strand,
                        cl.junction_seq_meta.as_deref(), cl.end_seq_meta.as_deref(),
                        Some(&cl.phased_junction_pairs),
                        Some(&comp_s),
                    );
                    for (p, fs) in feats_s.iter().enumerate() {
                        if !novelty[p].annotated_transcript
                            && (sample_compats[s][p] >= 2.0 || sample_uniques[s][p] >= 1.0)
                        {
                            let es = eval_prior_ell(fs);
                            if es > ell[p] {
                                ell[p] = es;
                            }
                        }
                    }
                }
            }
        }
        if a.noncanon_penalty > 0.0 || a.internal_priming_penalty > 0.0 {
            for (p, f) in feats.iter().enumerate() {
                if novelty[p].annotated_transcript { continue; }
                if a.noncanon_penalty > 0.0 {
                    let nc = f.get("n_noncanon").unwrap_or(0.0);
                    if nc.is_finite() && nc > 0.0 { ell[p] -= a.noncanon_penalty * nc; }
                }
                if a.internal_priming_penalty > 0.0 {
                    let e3_ann = f.get("end3_annot").unwrap_or(1.0) > 0.5;
                    let a_frac = f.get("genomic_a_frac_3p").unwrap_or(0.0);
                    let a_run = f.get("max_a_run_3p").unwrap_or(0.0);
                    if !e3_ann && ((a_frac.is_finite() && a_frac >= 0.70) || (a_run.is_finite() && a_run >= 8.0)) {
                        ell[p] -= a.internal_priming_penalty;
                    }
                }
            }
        }
    }

    let sample_bics: Vec<f64> = liks.iter().map(|l| 0.5 * l.total_count().max(1.0).ln()).collect();
    // For unannotated paths, count a sample as active only when it carries unique reads or >= 2
    // compatible reads (falling back to compat > 0 if no sample meets that floor), preventing a
    // stray ambiguous exon fragment in another cell type from inflating BIC or K_p.
    let active_kp_and_bic = |p: usize| -> (usize, f64) {
        let mut kp = 0usize;
        let mut bic_sum = 0.0f64;
        if novelty[p].annotated_transcript {
            for s in 0..k_samples {
                if liks[s].total_count() > 0.0 && sample_compats[s][p] > 0.0 {
                    kp += 1;
                    bic_sum += sample_bics[s];
                }
            }
        } else {
            for s in 0..k_samples {
                if liks[s].total_count() > 0.0
                    && (sample_uniques[s][p] > 0.0 || sample_compats[s][p] >= 2.0)
                {
                    kp += 1;
                    bic_sum += sample_bics[s];
                }
            }
            if kp == 0 {
                for s in 0..k_samples {
                    if liks[s].total_count() > 0.0 && sample_compats[s][p] > 0.0 {
                        kp += 1;
                        bic_sum += sample_bics[s];
                    }
                }
            }
        }
        (kp.max(1), bic_sum.max(0.5 * n_total.max(1.0).ln()))
    };
    let mut pen: Vec<f64> = (0..paths.len()).map(|p| {
        let (_, bic_p) = active_kp_and_bic(p);
        let base = if novelty[p].annotated_transcript {
            bic_p * m_eff * a.guided_factor
        } else {
            bic_p * m_eff
        };
        base + a.lambda_junction * novelty[p].novel_junctions as f64
    }).collect();
    if let Some(model) = active_prior_model {
        for p in 0..paths.len() {
            if !novelty[p].annotated_transcript {
                let (kp_u, _) = active_kp_and_bic(p);
                // Scale positive multi-sample prior evidence by K_p to keep pace with K_p * BIC,
                // but NEVER multiply negative prior log-odds by K_p (protects 1-of-N isoforms).
                let eff_ell = if ell[p] >= 0.0 { (kp_u as f64) * ell[p] } else { ell[p] };
                pen[p] = model.cost(pen[p], eff_ell, 0.0);
            }
        }
    } else if a.noncanon_penalty > 0.0 || a.internal_priming_penalty > 0.0 {
        for p in 0..paths.len() {
            if !novelty[p].annotated_transcript {
                let (kp_u, _) = active_kp_and_bic(p);
                let eff_ell = if ell[p] >= 0.0 { (kp_u as f64) * ell[p] } else { ell[p] };
                pen[p] = (pen[p] - eff_ell).max(1.0);
            }
        }
    }

    let sel_cfg = SelectConfig {
        em: EmConfig::default(),
        init_support: paths.len().clamp(40, 200),
        ..SelectConfig::default()
    };
    let forced: Vec<usize> = (0..paths.len()).filter(|&p| novelty[p].annotated_transcript).collect();
    let sel = cohort_select_with_paths(&lik_refs, &pen, sel_cfg, &forced, Some(&paths));

    // Identification candidate set: annotated paths ∪ cohort-selected paths.
    let mut id_paths: Vec<Path> = Vec::new();
    let mut id_cands: Vec<CandInfo> = Vec::new();
    let mut id_ann_ids: Vec<Option<String>> = Vec::new();
    let mut seen: FxHashMap<Path, usize> = FxHashMap::default();
    for (tid, p) in &cl.annotated_paths {
        if !graph.contains_path(p) || seen.contains_key(p) { continue; }
        let idx = id_paths.len();
        seen.insert(p.clone(), idx);
        id_paths.push(p.clone());
        id_ann_ids.push(Some(tid.clone()));
        let nov = graph.path_novelty(p);
        id_cands.push(CandInfo {
            annotated: true,
            excluded: false,
            containers: Vec::new(),
            rank: 0,
            novel_junctions: nov.novel_junctions,
            novel_ends: nov.novel_ends,
            delta_shift: 0.0,
            nuisance: false,
        });
    }
    for &pi in &sel.support {
        let p = &paths[pi];
        if seen.contains_key(p) { continue; }
        let idx = id_paths.len();
        seen.insert(p.clone(), idx);
        id_paths.push(p.clone());
        id_ann_ids.push(None);
        id_cands.push(CandInfo {
            annotated: false,
            excluded: false,
            containers: Vec::new(),
            rank: 0,
            novel_junctions: novelty[pi].novel_junctions,
            novel_ends: novelty[pi].novel_ends,
            delta_shift: novel_prior_shift * ell[pi],
            nuisance: false,
        });
    }
    if id_paths.is_empty() {
        return Vec::new();
    }

    // Contained-end-variant confirmation & exclusion (mirrors solve_loci.rs:1217-1335 across K samples).
    let end_confirm_on = a.end_confirm != "none";
    let novel_start = |p: &Path| !graph.sources.get(&graph.node(p.first())).map(|e| e.annotated).unwrap_or(true);
    let novel_end = |p: &Path| !graph.sinks.get(&graph.node(p.last())).map(|e| e.annotated).unwrap_or(true);
    let cand_refs: Vec<&Path> = id_paths.iter().collect();
    let null_paths: Vec<&Path> = cand_refs.iter().copied().filter(|p| !novel_start(p) && !novel_end(p)).collect();
    let mut confirmed_ends: FxHashSet<(SegId, bool)> = FxHashSet::default();
    if end_confirm_on && cand_refs.iter().any(|p| novel_start(p) || novel_end(p)) {
        let null_owned: Vec<Path> = null_paths.iter().map(|p| (*p).clone()).collect();
        let null_liks = if null_owned.is_empty() { Vec::new() } else { build_sample_liks(&null_owned) };
        let null_sup: Vec<usize> = (0..null_owned.len()).collect();
        let mut pooled_stat: FxHashMap<(SegId, bool), (f64, f64, f64, f64)> = FxHashMap::default();
        for s in 0..k_samples {
            if cl.sample_classes[s].is_empty() { continue; }
            let ns: f64 = cl.sample_classes[s].iter().map(|c| c.count).sum();
            let theta0 = if null_owned.is_empty() {
                Vec::new()
            } else {
                isobath_solve::em_fit(&null_liks[s], &null_sup, None, EmConfig { max_iter: 500, ..EmConfig::default() }).theta
            };
            let stats = end_stats(
                &graph, &cl.sample_classes[s], None, &cand_refs, &null_paths, &theta0,
                &calibs[s].em, &seg_lens, ns, calibs[s].eps, a.snap_window,
            );
            for st in stats {
                let e = pooled_stat.entry((st.seg, st.is_start)).or_insert((0.0, 0.0, 0.0, 0.0));
                e.0 += st.n;
                e.1 += st.expected;
                e.2 += st.n_polya;
                e.3 += st.expected_polya;
            }
        }
        let mut r_vals: Vec<f64> = calibs.iter().map(|c| c.ratio_star).filter(|v| v.is_finite()).collect();
        let mut rpa_vals: Vec<f64> = calibs.iter().map(|c| c.ratio_pa_star).filter(|v| v.is_finite()).collect();
        r_vals.sort_by(|x, y| x.total_cmp(y));
        rpa_vals.sort_by(|x, y| x.total_cmp(y));
        let med_r = r_vals.get(r_vals.len() / 2).copied().unwrap_or(a.end_ratio_floor).max(a.end_ratio_floor);
        let med_rpa = rpa_vals.get(rpa_vals.len() / 2).copied().unwrap_or(a.end_ratio_floor).max(a.end_ratio_floor);
        for ((seg, is_start), (n_obs, n_exp, pa_obs, pa_exp)) in pooled_stat {
            let ok = if n_exp <= 0.0 {
                n_obs > 0.0
            } else {
                (n_obs / n_exp > med_r)
                    || (pa_obs >= a.end_min_polya && pa_exp > 0.0 && pa_obs / pa_exp > med_rpa)
            };
            if ok { confirmed_ends.insert((seg, is_start)); }
        }
    }
    if end_confirm_on {
        let forward = cl.spec.strand == '+';
        let seg_by_id: FxHashMap<SegId, (i64, i64)> = cl.graph.segments.iter().map(|s| (s.id, (s.start, s.end))).collect();
        let splice_sites = |g: &Path| -> Vec<i64> {
            let mut v = Vec::new();
            for w in g.0.windows(2) {
                let (a, b) = (seg_by_id[&w[0]], seg_by_id[&w[1]]);
                let contiguous = if forward { a.1 == b.0 } else { b.1 == a.0 };
                if !contiguous {
                    if forward { v.push(a.1); v.push(b.0); } else { v.push(a.0); v.push(b.1); }
                }
            }
            v
        };
        let end_pos = |p: &Path, is_start: bool| -> i64 {
            let sg = seg_by_id[&if is_start { p.first() } else { p.last() }];
            match (is_start, forward) {
                (true, true) | (false, false) => sg.0,
                _ => sg.1,
            }
        };
        for k in 0..id_paths.len() {
            if id_cands[k].annotated { continue; }
            let p = &id_paths[k];
            let ne = [novel_start(p), novel_end(p)];
            if !(ne[0] || ne[1]) { continue; }
            let mut containers = Vec::new();
            let mut excluded = false;
            for (g, gp) in id_paths.iter().enumerate() {
                if g == k { continue; }
                let Some(idx) = gp.find_chain(&p.0) else { continue };
                containers.push(g);
                let sites = splice_sites(gp);
                let mut internal = 0u32;
                let mut unconf = 0u32;
                for (is_start, is_nov) in [(true, ne[0]), (false, ne[1])] {
                    if !is_nov { continue; }
                    let seg = if is_start { p.first() } else { p.last() };
                    let inside = if is_start { idx > 0 } else { idx + p.len() < gp.len() };
                    let mut ok = confirmed_ends.contains(&(seg, is_start));
                    if inside {
                        internal += 1;
                        let dist: f64 = if is_start {
                            gp.0[..idx].iter().map(|&s| seg_lens[s as usize]).sum()
                        } else {
                            gp.0[idx + p.len()..].iter().map(|&s| seg_lens[s as usize]).sum()
                        };
                        let pos = end_pos(p, is_start);
                        let near_splice = a.end_splice_tol > 0 && sites.iter().any(|&x| (x - pos).abs() <= a.end_splice_tol);
                        ok = ok && dist >= a.end_min_dist && !near_splice;
                    }
                    if !ok { unconf += 1; }
                }
                if internal == 0 || unconf > 0 {
                    excluded = true;
                }
            }
            id_cands[k].containers = containers;
            id_cands[k].excluded = excluded;
        }
    }

    let id_liks = build_sample_liks(&id_paths);
    let id_lik_refs: Vec<&LikMatrix> = id_liks.iter().collect();
    let id_cfg = IdentifyConfig {
        em: EmConfig { max_iter: 500, tol: 1e-9, free_eps: false, eps_max: 0.5 },
        delta: 0.5 * n_total.max(1.0).ln(),
        ebic_gamma: 0.0,
        link_min_reads: a.link_min_reads,
        min_unique: a.min_unique,
        intervals: false,
        interval_delta: isobath_solve::DEFAULT_INTERVAL_DELTA,
        min_share: 0.0,
        novel_min_theta: a.novel_min_theta,
        annotated_delta_scale: a.annotated_delta_scale,
        annotated_unique_read: true,
    };
    let mut id = cohort_identify(&id_lik_refs, &id_cands, &id_cfg, a.sample_df_penalty);
    if a.replicate_coupling > 0.0 && affinity_weights.iter().any(|w| !w.is_empty()) {
        apply_replicate_map_em(&id_lik_refs, &mut id, affinity_weights, 200);
    }

    // R4.2: BIC-penalized same-intron-chain end-profile rescue for singleton annotated cohort loci.
    if n_total > 0.0 {
        let active_cands: Vec<usize> = (0..id_paths.len())
            .filter(|&i| !id_cands[i].excluded && id.n_compatible_total[i] > 0.0)
            .collect();
        if active_cands.len() == 1 {
            let k = active_cands[0];
            let unique_ok = id.n_unique_total[k] >= id_cfg.min_unique
                || (id_cands[k].annotated && !id_cfg.annotated_unique_read);
            if id_cands[k].annotated && id.tier[k] == isobath_solve::TIER_NONE && unique_ok {
                let sub_cands = crate::solve_loci::same_chain_profile_subpaths(&graph, &id_paths[k], &pooled_classes);
                if !sub_cands.is_empty() {
                    let sub_paths: Vec<Path> = sub_cands.iter().map(|(sp, _)| sp.clone()).collect();
                    let sub_liks = build_sample_liks(&sub_paths);
                    let guard = |ll: f64, n: f64| 256.0 * f64::EPSILON * (1.0 + ll.abs() + n);
                    let zeros = vec![0.0; sub_paths.len()];
                    let sample_null_upper: Vec<f64> = (0..k_samples).map(|s| {
                        let ns = sub_liks[s].total_count();
                        if ns <= 0.0 { return 0.0; }
                        let ll = isobath_solve::loglik_eps(&sub_liks[s], &zeros, 1.0);
                        if ll.is_finite() { ll + guard(ll, ns) } else { ll }
                    }).collect();
                    let end_bic = 0.5 * n_total.max(2.0).ln();
                    let mut best: Option<(usize, f64, Vec<f64>)> = None;
                    let mut unit = vec![0.0; sub_paths.len()];
                    for (m, &(_, n_shifted)) in sub_cands.iter().enumerate() {
                        unit[m] = 1.0;
                        let mut sum_lrt = 0.0;
                        let mut per_s = vec![0.0; k_samples];
                        let mut ok = true;
                        for s in 0..k_samples {
                            let ns = sub_liks[s].total_count();
                            if ns <= 0.0 { continue; }
                            let full_ll = isobath_solve::loglik_eps(&sub_liks[s], &unit, calibs[s].eps);
                            if !full_ll.is_finite() { ok = false; break; }
                            let nu = sample_null_upper[s];
                            let d = if nu == f64::NEG_INFINITY {
                                f64::INFINITY
                            } else if nu.is_finite() {
                                full_ll - guard(full_ll, ns) - nu
                            } else {
                                ok = false; break;
                            };
                            per_s[s] = d;
                            sum_lrt += d;
                        }
                        unit[m] = 0.0;
                        if !ok { continue; }
                        let prof_lrt = sum_lrt - (n_shifted as f64) * end_bic;
                        if best.as_ref().is_none_or(|b| prof_lrt > b.1) {
                            best = Some((m, prof_lrt, per_s));
                        }
                    }
                    let kp = id.n_samples_compat[k].max(1);
                    let delta_p = id.delta + a.sample_df_penalty * (kp - 1) as f64;
                    let bar = delta_p * id_cfg.annotated_delta_scale;
                    if let Some((best_m, best_lrt, per_s)) = best {
                        if best_lrt > bar {
                            id.tier[k] = TIER_IDENTIFIED;
                            id.lrt[k] = best_lrt;
                            id.pooled_theta[k] = 1.0;
                            id.pooled_assigned_reads[k] = 0.0;
                            id.pooled_assigned_reads_reported[k] = 0.0;
                            unit[best_m] = 1.0;
                            for s in 0..k_samples {
                                id.sample_lrt[s][k] = per_s[s];
                                if sub_liks[s].total_count() > 0.0 {
                                    let (ar, _, _) = isobath_solve::posterior_read_counts(&sub_liks[s], &unit, calibs[s].eps);
                                    id.sample_theta[s][k] = 1.0;
                                    id.sample_theta_reported[s][k] = 1.0;
                                    id.sample_assigned_reads[s][k] = ar[best_m];
                                    id.sample_assigned_reads_reported[s][k] = ar[best_m];
                                    id.pooled_assigned_reads[k] += ar[best_m];
                                    id.pooled_assigned_reads_reported[k] += ar[best_m];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Optional catalog-tier promotion for annotated candidates with strong pooled support.
    if a.catalog_min_count > 0.0 {
        for (p, cand) in id_cands.iter().enumerate() {
            if cand.annotated && id.tier[p] != TIER_IDENTIFIED && id.tier[p] != TIER_REPRESENTATIVE
                && id.pooled_assigned_reads[p] >= a.catalog_min_count
            {
                // If promoting a member out of a reported family, subtract its own counts from its representative.
                if let Some(fid) = id.family[p] {
                    let rep = id.families[fid].representative;
                    if rep != p && id.families[fid].reported {
                        id.pooled_assigned_reads_reported[rep] = (id.pooled_assigned_reads_reported[rep] - id.pooled_assigned_reads[p]).max(0.0);
                        for s in 0..k_samples {
                            id.sample_assigned_reads_reported[s][rep] = (id.sample_assigned_reads_reported[s][rep] - id.sample_assigned_reads[s][p]).max(0.0);
                            id.sample_theta_reported[s][rep] = (id.sample_theta_reported[s][rep] - id.sample_theta[s][p]).max(0.0);
                        }
                    }
                }
                id.tier[p] = TIER_REPRESENTATIVE;
                id.pooled_assigned_reads_reported[p] = id.pooled_assigned_reads[p];
                for s in 0..k_samples {
                    id.sample_assigned_reads_reported[s][p] = id.sample_assigned_reads[s][p];
                    id.sample_theta_reported[s][p] = id.sample_theta[s][p];
                }
            }
        }
    }

    let mut calls: Vec<CohortCall> = (0..id_paths.len()).map(|p| {
        let mut exons = path_to_exons(&graph, &id_paths[p]);
        if let Some(ref tid) = id_ann_ids[p] {
            if let Some(ref orig) = cl.annotated_original_exons {
                if let Some((_, oe)) = orig.iter().find(|(id_s, _)| id_s == tid) {
                    exons = oe.clone();
                }
            }
        }
        CohortCall {
            locus: cl.spec.id.clone(),
            chrom: cl.spec.chrom.clone(),
            strand: cl.spec.strand,
            path: id_paths[p].clone(),
            exons,
            annotated_id: id_ann_ids[p].clone(),
            tier: id.tier[p],
            lrt: id.lrt[p],
            sample_lrt: (0..k_samples).map(|s| id.sample_lrt[s][p]).collect(),
            n_unique_total: id.n_unique_total[p],
            n_compatible_total: id.n_compatible_total[p],
            n_samples_compat: id.n_samples_compat[p],
            pooled_assigned: id.pooled_assigned_reads[p],
            pooled_assigned_reported: id.pooled_assigned_reads_reported[p],
            sample_assigned: (0..k_samples).map(|s| id.sample_assigned_reads[s][p]).collect(),
            sample_assigned_reported: (0..k_samples).map(|s| id.sample_assigned_reads_reported[s][p]).collect(),
            _sample_theta: (0..k_samples).map(|s| id.sample_theta[s][p]).collect(),
            sample_theta_reported: (0..k_samples).map(|s| id.sample_theta_reported[s][p]).collect(),
            novel_junctions: id_cands[p].novel_junctions,
            novel_ends: id_cands[p].novel_ends,
        }
    }).collect();

    if a.end_anchor == "bayes" {
        cohort_bayes_end_redecision(cl, &graph, calibs, a.end_cluster_tol, a.end_prior_err, a.bayes_target == "adaptive", &mut calls);
    }
    // Suppress unused import warning when EdgeKind is only used conditionally.
    let _ = EdgeKind::Adjacent;
    calls
}

#[cfg(test)]
mod affinity_tests {
    use super::*;
    use isobath_graph::Segment;
    use isobath_locus::LocusSpec;

    fn mk_dtu_locus(id: &str, c_s0: (f64, f64), c_s1: (f64, f64), c_s2: (f64, f64)) -> CohortLocus {
        // 4 segments: 0 -> 1 -> 3 (inclusion) and 0 -> 2 -> 3 (alternative exon).
        let mut g = SpliceGraph::new(vec![
            Segment { id: 0, start: 100, end: 200 },
            Segment { id: 1, start: 300, end: 400 },
            Segment { id: 2, start: 500, end: 600 },
            Segment { id: 3, start: 700, end: 800 },
        ]);
        g.add_edge(0, 1, EdgeKind::Junction { annotated: true });
        g.add_edge(1, 3, EdgeKind::Junction { annotated: true });
        g.add_edge(0, 2, EdgeKind::Junction { annotated: true });
        g.add_edge(2, 3, EdgeKind::Junction { annotated: true });
        g.add_source(0, true);
        g.add_sink(3, true);
        let mk_classes = |(n_a, n_b): (f64, f64)| -> Vec<ReadClass> {
            vec![
                ReadClass {
                    chain: vec![0, 1, 3], polya: true, count: n_a, gstart_q: 100, gend_q: 800,
                    n_reads: n_a as u32, alts: vec![], err_alts: vec![], junction_error: 0.0,
                    at_start: true, at_end: true, start_off: 0, end_off: 0, termini: vec![],
                },
                ReadClass {
                    chain: vec![0, 2, 3], polya: true, count: n_b, gstart_q: 100, gend_q: 800,
                    n_reads: n_b as u32, alts: vec![], err_alts: vec![], junction_error: 0.0,
                    at_start: true, at_end: true, start_off: 0, end_off: 0, termini: vec![],
                },
            ]
        };
        CohortLocus {
            spec: LocusSpec {
                id: id.into(), chrom: "chr1".into(), strand: '+',
                start: 100, end: 800, transcripts: vec![],
            },
            graph: g.export(),
            annotated_paths: vec![],
            annotated_original_exons: None,
            sample_classes: vec![mk_classes(c_s0), mk_classes(c_s1), mk_classes(c_s2)],
            sample_n_reads: vec![(c_s0.0 + c_s0.1) as usize, (c_s1.0 + c_s1.1) as usize, (c_s2.0 + c_s2.1) as usize],
            sample_present: vec![true; 3],
            junction_seq_meta: None,
            end_seq_meta: None,
            phased_junction_pairs: vec![],
        }
    }

    #[test]
    fn affinity_gate_couples_replicates_and_blocks_dtu_condition() {
        // Sample 0 & 1 are biological replicates (same isoform usage across 6 loci with varied expression).
        // Sample 2 has identical gene-level expression to Sample 0/1, but inverted isoform ratios (pure DTU!).
        let loci = vec![
            mk_dtu_locus("L1", (90.0, 10.0), (88.0, 12.0), (10.0, 90.0)),
            mk_dtu_locus("L2", (20.0, 80.0), (22.0, 78.0), (80.0, 20.0)),
            mk_dtu_locus("L3", (180.0, 20.0), (175.0, 25.0), (20.0, 180.0)),
            mk_dtu_locus("L4", (40.0, 160.0), (44.0, 156.0), (160.0, 40.0)),
            mk_dtu_locus("L5", (450.0, 50.0), (440.0, 60.0), (50.0, 450.0)),
            mk_dtu_locus("L6", (15.0, 85.0), (14.0, 86.0), (85.0, 15.0)),
        ];
        let (weights, corrs) = compute_cohort_affinity(&loci, 3, 5.0);
        // Samples 0 & 1 (replicates): high r_jxn & r_psi -> coupled!
        assert!(corrs[0][1].0 > 0.95 && corrs[0][1].1 > 0.95);
        assert!(weights[0].iter().any(|&(sp, eta)| sp == 1 && eta > 3.5));
        assert!(weights[1].iter().any(|&(sp, eta)| sp == 0 && eta > 3.5));
        // Sample 2 (pure DTU despite identical gene totals): r_psi strongly negative -> strictly ZERO coupling!
        assert!(corrs[0][2].1 < 0.0, "DTU pair must have negative PSI correlation, got {:?}", corrs[0][2]);
        assert!(weights[2].is_empty(), "DTU sample must receive strictly zero replicate coupling");
        assert!(weights[0].iter().all(|&(sp, _)| sp != 2));
    }
}
