//! `marlin solve-loci`: explicit joint inference on built loci → GTF per λ0 multiplier + TSV,
//! followed by the identification layer (annotated transcripts ∪ selected paths → identified /
//! family-represented / member tiers) with its own tiered GTFs and tables.

use anyhow::Context;
use clap::Args as ClapArgs;
use rayon::prelude::*;
use rustc_hash::FxHashSet;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use marlin_graph::{Path, SegId, SpliceGraph};
use marlin_likelihood::{kernel_edges, path_layout, trunc_exp_mass, EndModel, LikMatrix, LikelihoodModel, TruncKernel, KERNEL_BINS};
use marlin_locus::BuiltLocus;
use marlin_reads::ReadClass;
use marlin_solve::colgen::{generate_columns, ColgenConfig, ColgenStats};
use marlin_solve::pricing::{PriceConfig, PricingCtx};
use marlin_solve::{
    em_fit, identify, quantile, select_forced, CandInfo, EmConfig, EndStat, IdentifyConfig, LikMatrixExport, PenaltyConfig, Problem, SelectConfig, TIER_IDENTIFIED, TIER_MEMBER,
    TIER_NONE, TIER_REPRESENTATIVE,
};

#[derive(ClapArgs, Debug, Clone)]
pub struct Args {
    /// JSONL from `build-loci`.
    #[arg(long)]
    pub loci: PathBuf,
    /// Output prefix; writes {prefix}.lambda{m}.{prior}.gtf and {prefix}.paths.tsv, {prefix}.endmodel.txt
    #[arg(long)]
    pub out: PathBuf,
    /// Comma-separated λ0 multipliers of the BIC penalty ½·log N.
    #[arg(long, default_value = "128,256,512")]
    pub lambda: String,
    /// Comma-separated λ0 multipliers for paths identical to an annotated transcript ("guided"
    /// modes); 1 = annotation-free. Output prior labels: free, guided (0.25), g{factor} otherwise.
    #[arg(long, default_value = "0.25,0")]
    pub guided_factors: String,
    /// Background weight (0 = estimate from single-isoform loci for the uniform model).
    #[arg(long, default_value_t = 0.0)]
    pub noise_eps: f64,
    #[arg(long, default_value_t = 1e-4)]
    pub noise_q: f64,
    /// Background model of the search: "const" (q_c = noise_q), "empirical" (q_c = n_c / N),
    /// "uniform" (q_c = 1 / #classes), or "span-k" / "span" (the identification layer's density
    /// measure). The weight is estimated from single-isoform loci unless --noise-eps is given (> 0).
    #[arg(long, default_value = "span-k")]
    pub noise_model: String,
    /// Estimate the uniform background weight per locus by EM instead (capped by --noise-max).
    #[arg(long, default_value_t = false)]
    pub noise_free: bool,
    /// Upper bound of the EM-estimated background weight.
    #[arg(long, default_value_t = 0.5)]
    pub noise_max: f64,
    /// Extra penalty (nats) per novel junction in a selected path.
    #[arg(long, default_value_t = 1.0)]
    pub lambda_junction: f64,
    /// Extra penalty (nats) per novel transcript end in a selected path.
    #[arg(long, default_value_t = 0.0)]
    pub lambda_end: f64,
    /// Comma-separated bonuses (nats) for paths identical to an annotated transcript; each value
    /// adds a prior mode labelled b{bonus} (applied with annotated factor 0).
    #[arg(long, default_value = "")]
    pub annotation_bonus: String,
    /// Skip loci with more paths than this (reported).
    #[arg(long, default_value_t = 20000)]
    pub path_cap: usize,
    /// Candidate generation: "enumerate" (all source-to-sink paths, loci above --path-cap get
    /// annotated-only identification), "colgen" (column generation with the pricing oracle), or
    /// "auto" (enumerate below the cap, column generation above it).
    #[arg(long, default_value = "auto")]
    pub solver: String,
    /// Column generation: maximum pricing rounds, candidates per round, and column cap.
    #[arg(long, default_value_t = 48)]
    pub colgen_rounds: usize,
    #[arg(long, default_value_t = 8)]
    pub colgen_k: usize,
    #[arg(long, default_value_t = 400)]
    pub colgen_max_columns: usize,
    /// Multiplier applied to λ0 in loci solved by column generation (above --path-cap). Those loci
    /// have path spaces inflated by alignment noise, and the dev split puts their operating point at
    /// a larger penalty than the enumerable ones on ONT-like data (8) though not on PacBio (1).
    #[arg(long, default_value_t = 1.0)]
    pub over_cap_lambda_scale: f64,
    /// Minimum Frank-Wolfe gain (nats) for a column to enter the active set.
    #[arg(long, default_value_t = 1e-3)]
    pub colgen_min_gain: f64,
    /// Abort column generation for a locus when the pricing DP exceeds this many states.
    #[arg(long, default_value_t = 50_000_000)]
    pub colgen_state_budget: usize,
    /// Upper bound on the dense start of the support search (the search starts from the top-θ
    /// paths of the all-candidates fit, plus a covering path per uncovered class).
    #[arg(long, default_value_t = 200)]
    pub init_support: usize,
    /// Run column generation a second time from an empty active set and take the union. The two
    /// trajectories reach different representations of the same fit (the unpenalized optimum is
    /// degenerate), which is what the penalized selection needs to choose between. Off by default:
    /// it raises objective agreement with the enumerated solver by about one point at 2.6x the cost.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub colgen_multistart: bool,
    /// Also write every generated column to {prefix}.columns.tsv (diagnostics).
    #[arg(long, default_value_t = false)]
    pub colgen_dump_columns: bool,
    /// Override the estimated end model as t5,t3,polya_sens,polya_fp[,scale5,scale3].
    #[arg(long)]
    pub end_model: Option<String>,
    /// Truncation kernel: "exp" (one exponential scale per end, as fitted) or "hist" (a
    /// nonparametric distribution over fixed bins, estimated from the same single-isoform loci with
    /// an at-risk correction for transcripts too short to show a given distance).
    #[arg(long, default_value = "exp")]
    pub trunc_kernel: String,
    /// Minimum reads for a single-isoform locus to contribute to end-model estimation.
    #[arg(long, default_value_t = 20)]
    pub em_min_reads: usize,
    /// Export up to this many loci (λ0 = BIC, free) as JSON problems for the exact MIP oracle,
    /// choosing loci with the most paths that still fit the cap.
    #[arg(long, default_value_t = 0)]
    pub export_problems: usize,
    /// Always evaluate annotated paths in the forward step of the support search (they are no
    /// longer cut by the gradient shortlist).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub forced_annotated: bool,
    /// Run the identification layer (annotated ∪ selected candidates) and write tiered GTFs.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub identify: bool,
    /// Background measure of the identification layer: "span" (uniform over start/end bins of the
    /// locus's exonic sequence × poly(A) rate), "span-k" (span ÷ number of observed chains), or
    /// "classes" (the search's class-uniform measure; negative control).
    #[arg(long, default_value = "span-k")]
    pub identify_noise: String,
    /// Background weight of the identification layer: "chain" (the search's estimate: median
    /// fraction of chain-inconsistent reads in single-isoform loci), "free" (median free-ε EM
    /// estimate under the layer's measure on single-isoform loci; reported as a diagnostic in
    /// either case), or a number.
    #[arg(long, default_value = "chain")]
    pub identify_eps: String,
    /// Identification threshold: "bic" (½·log N), "ebic" (½·log N + log #candidates), or a
    /// multiplier of ½·log N.
    #[arg(long, default_value = "bic")]
    pub identify_delta: String,
    /// Confirmation of novel transcript ends: "ratio" (observed / expected-from-truncation pile-up
    /// above the (1 − α) quantile of the same ratio in single-isoform loci) or "none" (all novel
    /// ends confirmed; end-variants are then judged by likelihood only).
    #[arg(long, default_value = "ratio")]
    pub end_confirm: String,
    #[arg(long, default_value_t = 0.05)]
    pub end_alpha: f64,
    /// Poly(A)-supported confirmation of a novel 3' end additionally requires this many poly(A)
    /// reads at the end.
    #[arg(long, default_value_t = 3.0)]
    pub end_min_polya: f64,
    /// A calibrated end-confirmation ratio above this value means the truncation kernel predicts
    /// essentially no reads at interior peaks (degenerate null, e.g. PacBio); the fixed
    /// --end-ratio-floor is then used instead.
    #[arg(long, default_value_t = 20.0)]
    pub end_ratio_max_calibrated: f64,
    #[arg(long, default_value_t = 3.0)]
    pub end_ratio_floor: f64,
    /// A contained end-variant's internal end must lie at least this many transcript bp inside
    /// its container's end to count as confirmed (peaks inside the truncation tail never do).
    #[arg(long, default_value_t = 100.0)]
    pub end_min_dist: f64,
    /// A contained end-variant whose internal end lies within this many bp of one of its
    /// container's splice sites is merged unconditionally (reads that lost a short terminal exon
    /// pile up at the next splice site); 0 disables.
    #[arg(long, default_value_t = 10)]
    pub end_splice_tol: i64,
    /// Width (bp) of the window over which reads were snapped onto an admissible end (2 × the
    /// locus builder's end_snap_tol); the expected truncation pile-up is integrated over it.
    #[arg(long, default_value_t = 100.0)]
    pub snap_window: f64,
    /// Identify among annotated transcripts only in loci above the path cap.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub identify_over_cap: bool,
    /// Family linkage: minimum shared posterior read mass between two ambiguous candidates.
    #[arg(long, default_value_t = 1.0)]
    pub link_min_reads: f64,
    /// Reads compatible with a candidate alone (among the fitted candidates) required for an
    /// identified call; positional-only support is reported at the representative tier.
    #[arg(long, default_value_t = 1.0)]
    pub min_unique: f64,
    /// Report annotated candidates with no distinguishing read whose share of the locus's read mass
    /// reaches this value (calibrated on a read-depletion control; 0 disables).
    #[arg(long, default_value_t = 0.0)]
    pub identify_min_share: f64,
    /// Relative-abundance floor applied to novel calls only (0 disables it).
    #[arg(long, default_value_t = 0.01)]
    pub novel_min_theta: f64,
    /// Profile-likelihood intervals of θ (level Δ) for reported transcripts.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub intervals: bool,
}

/// Method-of-moments end model from loci with exactly one annotated path, using the per-read
/// at_start / at_end flags (read end coincides with an admissible transcript end at bp resolution).
pub fn estimate_end_model(loci: &[BuiltLocus], min_reads: usize) -> (EndModel, usize) {
    estimate_end_model_with(loci, min_reads, "exp")
}

/// `kind`: "exp" for the exponential kernels, "hist" for the nonparametric ones.
pub fn estimate_end_model_with(loci: &[BuiltLocus], min_reads: usize, kind: &str) -> (EndModel, usize) {
    let (mut n_all, mut n_start, mut n_end, mut pa_end, mut n_int, mut pa_int) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut sum_x5, mut n_x5, mut sum_y3, mut n_y3) = (0.0, 0.0, 0.0, 0.0);
    // Nonparametric kernels: observed mass per bin, and the mass "at risk" in each bin (reads from
    // transcripts long enough for the whole bin to be observable). Dividing corrects the truncation
    // of the distance at the transcript length.
    let edges = kernel_edges();
    let mut hist5 = [0.0f64; KERNEL_BINS];
    let mut hist3 = [0.0f64; KERNEL_BINS];
    let mut risk5 = [0.0f64; KERNEL_BINS];
    let mut risk3 = [0.0f64; KERNEL_BINS];
    let bin_of = |x: f64| -> usize {
        let mut b = KERNEL_BINS - 1;
        for i in 0..KERNEL_BINS {
            if x < edges[i + 1] {
                b = i;
                break;
            }
        }
        b
    };
    let mut used = 0usize;
    for l in loci {
        if l.annotated_paths.len() != 1 || l.n_reads < min_reads {
            continue;
        }
        let path = &l.annotated_paths[0].1;
        let m = path.len();
        let seg_len = |id: u32| -> f64 { l.graph.segments.iter().find(|s| s.id == id).map(|s| (s.end - s.start) as f64).unwrap_or(0.0) };
        let (prefix, total) = marlin_likelihood::path_layout(path, &seg_len);
        let mut any = false;
        for c in &l.classes {
            let Some(i) = path.find_chain(&c.chain) else { continue };
            let j = i + c.chain.len() - 1;
            any = true;
            n_all += c.count;
            if i == 0 && c.at_start {
                n_start += c.count;
            } else {
                let x = prefix[i] + c.start_off as f64;
                sum_x5 += c.count * x;
                n_x5 += c.count;
                hist5[bin_of(x)] += c.count;
                for b in 0..KERNEL_BINS {
                    if edges[b + 1] <= total || b + 1 == KERNEL_BINS {
                        risk5[b] += c.count;
                    }
                }
            }
            if !(j == m - 1 && c.at_end) {
                let seg_end = if j + 1 < m { prefix[j + 1] } else { total };
                let y = (total - (seg_end - c.end_off as f64)).max(0.0);
                sum_y3 += c.count * y;
                n_y3 += c.count;
                hist3[bin_of(y)] += c.count;
                for b in 0..KERNEL_BINS {
                    if edges[b + 1] <= total || b + 1 == KERNEL_BINS {
                        risk3[b] += c.count;
                    }
                }
            }
            if j == m - 1 && c.at_end {
                n_end += c.count;
                if c.polya {
                    pa_end += c.count;
                }
            } else {
                n_int += c.count;
                if c.polya {
                    pa_int += c.count;
                }
            }
        }
        if any {
            used += 1;
        }
    }
    let clamp = |x: f64| x.clamp(0.005, 0.995);
    // At-risk correction plus a Laplace floor, then normalisation.
    let kernel = |hist: &[f64; KERNEL_BINS], risk: &[f64; KERNEL_BINS]| -> TruncKernel {
        let total: f64 = hist.iter().sum();
        let alpha = (total / KERNEL_BINS as f64).max(1.0) * 1e-3;
        let mut mass = [0.0f64; KERNEL_BINS];
        for b in 0..KERNEL_BINS {
            mass[b] = (hist[b] + alpha) / (risk[b] + alpha * KERNEL_BINS as f64).max(1.0);
        }
        TruncKernel::from_mass(&mass)
    };
    let em = EndModel {
        t5: clamp(1.0 - n_start / n_all.max(1.0)),
        t3: clamp(1.0 - n_end / n_all.max(1.0)),
        polya_sens: clamp(pa_end / n_end.max(1.0)),
        polya_fp: clamp(pa_int / n_int.max(1.0)),
        scale5: (sum_x5 / n_x5.max(1.0)).clamp(50.0, 20000.0),
        scale3: (sum_y3 / n_y3.max(1.0)).clamp(50.0, 20000.0),
        k5: if kind == "hist" && n_x5 > 100.0 { Some(kernel(&hist5, &risk5)) } else { None },
        k3: if kind == "hist" && n_y3 > 100.0 { Some(kernel(&hist3, &risk3)) } else { None },
    };
    (em, used)
}

/// Background weight estimate: median over single-isoform loci (≥ `min_reads` reads) of the
/// fraction of reads whose chain (or any alternative) is not a sub-chain of the annotated path.
pub fn estimate_noise_eps(loci: &[BuiltLocus], min_reads: usize) -> (f64, usize) {
    let mut fracs: Vec<f64> = Vec::new();
    for l in loci {
        if l.annotated_paths.len() != 1 || l.n_reads < min_reads {
            continue;
        }
        let path = &l.annotated_paths[0].1;
        let (mut n, mut bad) = (0.0, 0.0);
        for c in &l.classes {
            n += c.count;
            let ok = std::iter::once(&c.chain).chain(c.alts.iter()).any(|ch| path.contains_chain(ch));
            if !ok {
                bad += c.count;
            }
        }
        if n > 0.0 {
            fracs.push(bad / n);
        }
    }
    if fracs.is_empty() {
        return (0.02, 0);
    }
    fracs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (fracs[fracs.len() / 2].clamp(0.005, 0.5), fracs.len())
}

/// Segment lengths indexed by segment id, and the locus's exonic length.
fn segment_lengths(l: &BuiltLocus) -> (Vec<f64>, f64) {
    let mut v = vec![0.0; l.graph.segments.len()];
    for sg in &l.graph.segments {
        v[sg.id as usize] = (sg.end - sg.start) as f64;
    }
    let total = v.iter().sum();
    (v, total)
}

fn n_distinct_chains(classes: &[ReadClass]) -> usize {
    classes.iter().map(|c| &c.chain).collect::<FxHashSet<_>>().len()
}

/// Likelihood matrix of the identification layer over `paths`.
fn layer_matrix(measure: &str, em: &EndModel, classes: &[ReadClass], paths: &[Path], seg_lens: &[f64], exonic_len: f64, eps: f64) -> LikMatrix {
    let lik = LikMatrix::build(&LikelihoodModel::L1(*em), classes, paths, &|s| seg_lens[s as usize]);
    let polya: Vec<bool> = classes.iter().map(|c| c.polya).collect();
    match measure {
        "classes" => lik.with_uniform_noise(eps),
        "span-k" => lik.with_span_noise(eps, exonic_len, n_distinct_chains(classes), em.polya_rate(), &polya),
        _ => lik.with_span_noise(eps, exonic_len, 0, em.polya_rate(), &polya),
    }
}

/// Background weight under the layer's measure: median over single-isoform loci of the free-ε EM
/// estimate with the annotated path as the only candidate.
fn estimate_layer_eps(loci: &[BuiltLocus], min_reads: usize, measure: &str, em: &EndModel, eps0: f64) -> (f64, usize) {
    let mut v: Vec<f64> = loci
        .par_iter()
        .filter(|l| l.annotated_paths.len() == 1 && l.n_reads >= min_reads)
        .map(|l| {
            let (seg_lens, exonic) = segment_lengths(l);
            let lik = layer_matrix(measure, em, &l.classes, std::slice::from_ref(&l.annotated_paths[0].1), &seg_lens, exonic, eps0);
            em_fit(&lik, &[0], None, EmConfig { free_eps: true, eps_max: 0.9, ..EmConfig::default() }).eps
        })
        .collect();
    if v.is_empty() {
        return (eps0, 0);
    }
    let n = v.len();
    (quantile(&mut v, 0.5).clamp(1e-4, 0.9), n)
}

/// Observed and expected read pile-ups at the novel ends used by `cands`, with the expectation
/// taken under a truncation-only null: `theta0` over `null_paths` (paths with annotated ends).
#[allow(clippy::too_many_arguments)]
fn end_stats(graph: &SpliceGraph, classes: &[ReadClass], cand_paths: &[&Path], null_paths: &[&Path], theta0: &[f64], em: &EndModel, seg_lens: &[f64], n_total: f64, eps: f64, snap_window: f64) -> Vec<EndStat> {
    let mut ends: Vec<(SegId, bool)> = Vec::new();
    for p in cand_paths {
        let s = p.first();
        if !graph.sources.get(&graph.node(s)).map(|e| e.annotated).unwrap_or(true) && !ends.contains(&(s, true)) {
            ends.push((s, true));
        }
        let t = p.last();
        if !graph.sinks.get(&graph.node(t)).map(|e| e.annotated).unwrap_or(true) && !ends.contains(&(t, false)) {
            ends.push((t, false));
        }
    }
    let layouts: Vec<(Vec<f64>, f64)> = null_paths.iter().map(|p| path_layout(p, &|s| seg_lens[s as usize])).collect();
    ends.into_iter()
        .map(|(seg, is_start)| {
            let (mut n, mut n_pa) = (0.0, 0.0);
            for c in classes {
                let at = if is_start { c.at_start && c.chain[0] == seg } else { c.at_end && *c.chain.last().unwrap() == seg };
                if at {
                    n += c.count;
                    if c.polya {
                        n_pa += c.count;
                    }
                }
            }
            let mut expected = 0.0;
            for (k, p) in null_paths.iter().enumerate() {
                if theta0[k] <= 0.0 {
                    continue;
                }
                let Some(idx) = p.0.iter().position(|&x| x == seg) else { continue };
                let (prefix, total) = &layouts[k];
                let mass = if is_start {
                    if idx == 0 {
                        continue;
                    }
                    em.t5 * trunc_exp_mass(prefix[idx] - snap_window / 2.0, snap_window, em.scale5, *total)
                } else {
                    if idx == p.len() - 1 {
                        continue;
                    }
                    let y = total - (prefix[idx] + seg_lens[seg as usize]);
                    em.t3 * trunc_exp_mass(y - snap_window / 2.0, snap_window, em.scale3, *total)
                };
                expected += (1.0 - eps) * n_total * theta0[k] * mass;
            }
            EndStat { seg, is_start, n, n_polya: n_pa, expected, expected_polya: if is_start { 0.0 } else { expected * em.polya_fp } }
        })
        .collect()
}

/// Calibration of the end-confirmation ratios on single-isoform loci: (1 − α) quantiles of the
/// pile-up ratio and of the poly(A) pile-up ratio over the interior novel ends of those loci.
fn calibrate_end_null(loci: &[BuiltLocus], min_reads: usize, em: &EndModel, eps: f64, snap_window: f64, alpha: f64) -> (f64, f64, usize, usize) {
    let stats: Vec<Vec<EndStat>> = loci
        .par_iter()
        .filter(|l| l.annotated_paths.len() == 1 && l.n_reads >= min_reads)
        .map(|l| {
            let graph = SpliceGraph::from_export(&l.graph);
            let (seg_lens, _) = segment_lengths(l);
            let ann = &l.annotated_paths[0].1;
            // Candidate ends: every novel source/sink interior to the annotated path.
            let interior: Vec<Path> = graph
                .sources
                .iter()
                .filter(|(_, e)| !e.annotated)
                .map(|(n, _)| graph.seg(*n))
                .filter(|s| ann.0.iter().position(|x| x == s).map(|i| i > 0).unwrap_or(false))
                .map(|s| Path(vec![s, ann.last()]))
                .chain(
                    graph.sinks.iter().filter(|(_, e)| !e.annotated).map(|(n, _)| graph.seg(*n)).filter(|s| ann.0.iter().position(|x| x == s).map(|i| i + 1 < ann.len()).unwrap_or(false)).map(|s| Path(vec![ann.first(), s])),
                )
                .collect();
            let refs: Vec<&Path> = interior.iter().collect();
            let n_total: f64 = l.classes.iter().map(|c| c.count).sum();
            end_stats(&graph, &l.classes, &refs, &[ann], &[1.0], em, &seg_lens, n_total, eps, snap_window)
        })
        .collect();
    let mut ratios: Vec<f64> = Vec::new();
    let mut ratios_pa: Vec<f64> = Vec::new();
    for s in stats.iter().flatten() {
        if s.expected > 0.0 {
            ratios.push(s.ratio());
        }
        if s.expected_polya > 0.0 {
            ratios_pa.push(s.ratio_polya());
        }
    }
    let (n1, n2) = (ratios.len(), ratios_pa.len());
    (quantile(&mut ratios, 1.0 - alpha), quantile(&mut ratios_pa, 1.0 - alpha), n1, n2)
}

/// Segments of a path in transcript order → merged genomic exons.
/// Emits a transcript at the coordinates the reads agree on.
///
/// Segment boundaries come from a windowed clustering of read ends, which locates a cluster robustly
/// but whose anchor can sit up to half a window from the position the reads actually share. Building
/// the graph on the anchor and reporting the mode keeps discovery unchanged while making the reported
/// end an estimate of the molecule's end; building the graph on the mode instead was measured and
/// costs both novel precision and recall.
/// Re-estimates a reported transcript's ends from the reads assigned to it.
///
/// An admissible end is shared across a locus, which is what keeps the path space finite, but it
/// cannot separate two transcripts whose true ends differ by less than the end-clustering window:
/// both are offered the same coordinate. Once a path is selected, the reads compatible with it are
/// known, and their own span is a better estimate of where that transcript ended. This uses the read
/// class anchored at the end in question that carries the most reads, and its order statistics.
/// Nothing here touches the graph or the fit, so discovery is unaffected.
fn refine_from_reads(exons: &mut [(i64, i64)], path: &Path, l: &BuiltLocus, forward: bool) {
    if exons.is_empty() {
        return;
    }
    let on_path = |chain: &[SegId]| -> bool {
        if chain.is_empty() || chain.len() > path.0.len() {
            return false;
        }
        path.0.windows(chain.len()).any(|w| w == chain)
    };
    let first = *path.0.first().unwrap();
    let last = *path.0.last().unwrap();
    // Anchoring is in transcript orientation; the genomic-lower end is the transcript's 5' end on
    // the forward strand and its 3' end on the reverse.
    let (lo_anchor_start, hi_anchor_start) = if forward { (true, false) } else { (false, true) };
    let mut best_lo: Option<(u32, i64)> = None;
    let mut best_hi: Option<(u32, i64)> = None;
    for c in &l.classes {
        if !on_path(&c.chain) {
            continue;
        }
        let terminal = *c.chain.first().unwrap();
        let terminal_end = *c.chain.last().unwrap();
        let anchored_lo = if lo_anchor_start { c.at_start && terminal == first } else { c.at_end && terminal_end == last };
        let anchored_hi = if hi_anchor_start { c.at_start && terminal == first } else { c.at_end && terminal_end == last };
        if anchored_lo && c.gstart_q != 0 && best_lo.map_or(true, |(n, _)| c.n_reads > n) {
            best_lo = Some((c.n_reads, c.gstart_q));
        }
        if anchored_hi && c.gend_q != 0 && best_hi.map_or(true, |(n, _)| c.n_reads > n) {
            best_hi = Some((c.n_reads, c.gend_q));
        }
    }
    let n = exons.len();
    if let Some((_, v)) = best_lo {
        if v < exons[0].1 {
            exons[0].0 = v;
        }
    }
    if let Some((_, v)) = best_hi {
        if v > exons[n - 1].0 {
            exons[n - 1].1 = v;
        }
    }
}

fn refine_ends(exons: &mut [(i64, i64)], refine: &[(i64, i64)]) {
    if exons.is_empty() || refine.is_empty() {
        return;
    }
    let look = |x: i64| refine.binary_search_by_key(&x, |r| r.0).ok().map(|i| refine[i].1);
    let n = exons.len();
    if let Some(v) = look(exons[0].0) {
        if v < exons[0].1 {
            exons[0].0 = v;
        }
    }
    if let Some(v) = look(exons[n - 1].1) {
        if v > exons[n - 1].0 {
            exons[n - 1].1 = v;
        }
    }
}

pub fn path_to_exons(graph: &SpliceGraph, path: &Path) -> Vec<(i64, i64)> {
    let mut iv: Vec<(i64, i64)> = path.0.iter().map(|&s| {
        let seg = graph.segments().find(|x| x.id == s).unwrap();
        (seg.start, seg.end)
    }).collect();
    iv.sort_unstable();
    let mut out: Vec<(i64, i64)> = Vec::new();
    for (s, e) in iv {
        if let Some(last) = out.last_mut() {
            if last.1 == s {
                last.1 = e;
                continue;
            }
        }
        out.push((s, e));
    }
    out
}

struct ObjRow {
    locus: String,
    lambda: f64,
    prior: String,
    penalized: f64,
    loglik: f64,
    n_selected: usize,
    n_candidates: usize,
}

struct PathCall {
    locus: String,
    chrom: String,
    strand: char,
    lambda: f64,
    prior: String,
    path: Path,
    exons: Vec<(i64, i64)>,
    theta: f64,
    novel_junctions: u32,
    novel_ends: u32,
    annotated_id: Option<String>,
    n_compatible: f64,
}

/// One candidate of the identification layer.
struct LayerCall {
    locus: String,
    chrom: String,
    strand: char,
    lambda: f64,
    prior: String,
    path: Path,
    exons: Vec<(i64, i64)>,
    annotated_id: Option<String>,
    in_selection: bool,
    excluded: bool,
    tier: u8,
    lrt: f64,
    theta: f64,
    theta_reported: f64,
    n_compatible: f64,
    n_unique: f64,
    novel_junctions: u32,
    novel_ends: u32,
    unconfirmed_ends: u32,
    family: Option<usize>,
    over_cap: bool,
    delta: f64,
    by_share: bool,
    theta_lo: f64,
    theta_hi: f64,
}

struct FamilyRow {
    locus: String,
    lambda: f64,
    prior: String,
    id: usize,
    members: String,
    representative: String,
    joint_lrt: f64,
    reported: bool,
    theta: f64,
}

struct EndRow {
    locus: String,
    lambda: f64,
    prior: String,
    seg: SegId,
    is_start: bool,
    n: f64,
    n_polya: f64,
    expected: f64,
    expected_polya: f64,
    confirmed: bool,
}

struct LayerParams<'a> {
    measure: &'a str,
    eps: f64,
    delta_mult: f64,
    ebic_gamma: f64,
    end_confirm: bool,
    ratio_star: f64,
    ratio_pa_star: f64,
    snap_window: f64,
    link_min_reads: f64,
    end_min_polya: f64,
    min_unique: f64,
    intervals: bool,
    min_share: f64,
    novel_min_theta: f64,
    end_min_dist: f64,
    end_splice_tol: i64,
}

struct LocusLayerOut {
    calls: Vec<LayerCall>,
    families: Vec<FamilyRow>,
    ends: Vec<EndRow>,
}

/// One row of the column-generation diagnostics (Gate 1).
struct ColgenRow {
    locus: String,
    n_paths: f64,
    n_columns: usize,
    n_annotated: usize,
    rounds: usize,
    pricing_calls: usize,
    max_states: usize,
    truncated: bool,
    final_gap: f64,
    best_rejected_gain: f64,
    repaired: usize,
    micros: u128,
    columns: Vec<String>,
}

/// Identification layer on one locus for one (λ, prior): candidates = annotated paths ∪
/// `selected` (indices into `paths`).
#[allow(clippy::too_many_arguments)]
fn identify_locus(l: &BuiltLocus, graph: &SpliceGraph, paths: &[Path], selected: &[usize], lambda: f64, prior: &str, em: &EndModel, seg_lens: &[f64], exonic_len: f64, lp: &LayerParams, over_cap: bool) -> LocusLayerOut {
    // Candidate set: annotated paths first (in annotation order), then selected novel paths.
    let mut cand_idx: Vec<usize> = Vec::new();
    let mut cand_ann: Vec<Option<String>> = Vec::new();
    for (id, p) in &l.annotated_paths {
        if let Some(i) = paths.iter().position(|q| q == p) {
            if !cand_idx.contains(&i) {
                cand_idx.push(i);
                cand_ann.push(Some(id.clone()));
            }
        }
    }
    let n_ann = cand_idx.len();
    for &s in selected {
        if !cand_idx.contains(&s) {
            cand_idx.push(s);
            cand_ann.push(None);
        }
    }
    let mut out = LocusLayerOut { calls: Vec::new(), families: Vec::new(), ends: Vec::new() };
    if cand_idx.is_empty() || l.classes.is_empty() {
        return out;
    }
    let cand_paths: Vec<&Path> = cand_idx.iter().map(|&i| &paths[i]).collect();
    let novelty: Vec<_> = cand_paths.iter().map(|p| graph.path_novelty(p)).collect();
    let n_total: f64 = l.classes.iter().map(|c| c.count).sum();
    let bic = 0.5 * n_total.max(1.0).ln();

    // Novel ends and their confirmation under the truncation null (candidates with annotated ends).
    let novel_start = |p: &Path| !graph.sources.get(&graph.node(p.first())).map(|e| e.annotated).unwrap_or(true);
    let novel_end = |p: &Path| !graph.sinks.get(&graph.node(p.last())).map(|e| e.annotated).unwrap_or(true);
    let null_paths: Vec<&Path> = cand_paths.iter().copied().filter(|p| !novel_start(p) && !novel_end(p)).collect();
    let mut confirmed: FxHashSet<(SegId, bool)> = FxHashSet::default();
    let any_novel_end = cand_paths.iter().any(|p| novel_start(p) || novel_end(p));
    if any_novel_end {
        let theta0: Vec<f64> = if null_paths.is_empty() {
            Vec::new()
        } else {
            let owned: Vec<Path> = null_paths.iter().map(|p| (*p).clone()).collect();
            let lik0 = layer_matrix(lp.measure, em, &l.classes, &owned, seg_lens, exonic_len, lp.eps);
            let sup: Vec<usize> = (0..owned.len()).collect();
            em_fit(&lik0, &sup, None, EmConfig { max_iter: 500, ..EmConfig::default() }).theta
        };
        let stats = end_stats(graph, &l.classes, &cand_paths, &null_paths, &theta0, em, seg_lens, n_total, lp.eps, lp.snap_window);
        for s in stats {
            let ok = if !lp.end_confirm {
                true
            } else if s.expected <= 0.0 {
                s.n > 0.0
            } else {
                (lp.ratio_star.is_finite() && s.ratio() > lp.ratio_star)
                    || (s.n_polya >= lp.end_min_polya && s.expected_polya > 0.0 && lp.ratio_pa_star.is_finite() && s.ratio_polya() > lp.ratio_pa_star)
            };
            if ok {
                confirmed.insert((s.seg, s.is_start));
            }
            out.ends.push(EndRow { locus: l.spec.id.clone(), lambda, prior: prior.to_string(), seg: s.seg, is_start: s.is_start, n: s.n, n_polya: s.n_polya, expected: s.expected, expected_polya: s.expected_polya, confirmed: ok });
        }
    }

    // Candidate information: a novel candidate is a fragment of a container g when any of its novel
    // ends is unconfirmed relative to g, or when it has no novel end inside g at all (an end-variant
    // of g by annotated ends only). An end
    // is confirmed relative to g when its pile-up passes the calibrated ratio test, lies at least
    // `end_min_dist` transcript bp inside g's end, and is not within `end_splice_tol` bp of one of
    // g's splice sites (reads that lost a short terminal exon pile up at the next splice site).
    let forward = l.spec.strand == '+';
    let seg_of = |s: SegId| l.graph.segments.iter().find(|x| x.id == s).unwrap();
    let splice_sites = |g: &Path| -> Vec<i64> {
        let mut v = Vec::new();
        for w in g.0.windows(2) {
            let (a, b) = (seg_of(w[0]), seg_of(w[1]));
            let contiguous = if forward { a.end == b.start } else { b.end == a.start };
            if !contiguous {
                if forward {
                    v.push(a.end);
                    v.push(b.start);
                } else {
                    v.push(a.start);
                    v.push(b.end);
                }
            }
        }
        v
    };
    let end_pos = |p: &Path, is_start: bool| -> i64 {
        let sg = seg_of(if is_start { p.first() } else { p.last() });
        match (is_start, forward) {
            (true, true) | (false, false) => sg.start,
            _ => sg.end,
        }
    };
    let mut infos: Vec<CandInfo> = Vec::with_capacity(cand_idx.len());
    let mut unconfirmed_ends: Vec<u32> = Vec::with_capacity(cand_idx.len());
    for (k, p) in cand_paths.iter().enumerate() {
        let annotated = k < n_ann;
        let novel_ends_of_p: Vec<bool> = vec![novel_start(p), novel_end(p)]; // [5', 3']
        let mut containers: Vec<usize> = Vec::new();
        let mut fragment_of: Option<(usize, u32)> = None;
        if !annotated && (novel_ends_of_p[0] || novel_ends_of_p[1]) {
            for g in 0..cand_paths.len() {
                if g == k {
                    continue;
                }
                let Some(idx) = cand_paths[g].find_chain(&p.0) else { continue };
                containers.push(g);
                let gp = cand_paths[g];
                let sites = splice_sites(gp);
                let mut internal = 0u32;
                let mut unconf = 0u32;
                for (is_start, novel) in [(true, novel_ends_of_p[0]), (false, novel_ends_of_p[1])] {
                    if !novel {
                        continue;
                    }
                    let seg = if is_start { p.first() } else { p.last() };
                    // Internal to g: g extends beyond p at this end. A novel end shared with g must
                    // pass the pile-up test; an internal one must also lie ≥ end_min_dist inside g
                    // and away from g's splice sites.
                    let inside = if is_start { idx > 0 } else { idx + p.len() < gp.len() };
                    let mut ok = confirmed.contains(&(seg, is_start));
                    if inside {
                        internal += 1;
                        let dist: f64 = if is_start { gp.0[..idx].iter().map(|&s| seg_lens[s as usize]).sum() } else { gp.0[idx + p.len()..].iter().map(|&s| seg_lens[s as usize]).sum() };
                        let pos = end_pos(p, is_start);
                        let near_splice = lp.end_splice_tol > 0 && sites.iter().any(|&x| (x - pos).abs() <= lp.end_splice_tol);
                        ok = ok && dist >= lp.end_min_dist && !near_splice;
                    }
                    if !ok {
                        unconf += 1;
                    }
                }
                // A fragment of g: some novel end is unconfirmed, or the candidate has no novel end
                // of its own inside g (an end-variant of g by annotated ends only), in which case
                // only positional evidence could separate it from g.
                if (internal == 0 || unconf > 0) && fragment_of.is_none() {
                    fragment_of = Some((g, unconf));
                }
            }
        }
        let excluded = fragment_of.is_some();
        infos.push(CandInfo { annotated, excluded, containers, rank: 0, novel_junctions: novelty[k].novel_junctions, novel_ends: novelty[k].novel_ends });
        unconfirmed_ends.push(fragment_of.map(|(_, u)| u).unwrap_or(0));
    }

    let owned: Vec<Path> = cand_paths.iter().map(|p| (*p).clone()).collect();
    let lik = layer_matrix(lp.measure, em, &l.classes, &owned, seg_lens, exonic_len, lp.eps);
    let cfg = IdentifyConfig { delta: bic * lp.delta_mult, ebic_gamma: lp.ebic_gamma, link_min_reads: lp.link_min_reads, min_unique: lp.min_unique, intervals: lp.intervals, min_share: lp.min_share, novel_min_theta: lp.novel_min_theta, ..IdentifyConfig::default() };
    let id = identify(&lik, &infos, &cfg);

    for (k, p) in cand_paths.iter().enumerate() {
        if id.tier[k] == TIER_NONE && id.n_compatible[k] == 0.0 {
            continue;
        }
        out.calls.push(LayerCall {
            locus: l.spec.id.clone(),
            chrom: l.spec.chrom.clone(),
            strand: l.spec.strand,
            lambda,
            prior: prior.to_string(),
            path: (*p).clone(),
            exons: { let mut e = path_to_exons(graph, p); refine_ends(&mut e, &l.end_refine); if !std::env::var("MARLIN_NO_READ_ENDS").is_ok() { refine_from_reads(&mut e, p, l, l.spec.strand != '-'); } e },
            annotated_id: cand_ann[k].clone(),
            in_selection: selected.contains(&cand_idx[k]),
            excluded: infos[k].excluded,
            tier: id.tier[k],
            lrt: id.lrt[k],
            theta: id.theta[k],
            theta_reported: id.theta_reported[k],
            n_compatible: id.n_compatible[k],
            n_unique: id.n_unique[k],
            novel_junctions: novelty[k].novel_junctions,
            novel_ends: novelty[k].novel_ends,
            unconfirmed_ends: unconfirmed_ends[k],
            family: id.family[k],
            over_cap,
            delta: id.delta,
            by_share: id.by_share[k],
            theta_lo: id.theta_lo[k],
            theta_hi: id.theta_hi[k],
        });
    }
    let path_str = |p: &Path| p.0.iter().map(|s| s.to_string()).collect::<Vec<_>>().join("-");
    for (fid, f) in id.families.iter().enumerate() {
        out.families.push(FamilyRow {
            locus: l.spec.id.clone(),
            lambda,
            prior: prior.to_string(),
            id: fid,
            members: f.members.iter().map(|&m| path_str(cand_paths[m])).collect::<Vec<_>>().join(","),
            representative: path_str(cand_paths[f.representative]),
            joint_lrt: f.joint_lrt,
            reported: f.reported,
            theta: f.theta,
        });
    }
    out
}

fn tid_of(locus: &str, path: &Path) -> String {
    format!("{}.{}", locus, path.0.iter().map(|s| s.to_string()).collect::<Vec<_>>().join("_"))
}

pub fn run(a: Args) -> anyhow::Result<()> {
    let t_start = std::time::Instant::now();
    let f = BufReader::new(File::open(&a.loci).context("open loci")?);
    let loci: Vec<BuiltLocus> = f.lines().map(|l| Ok(serde_json::from_str(&l?)?)).collect::<anyhow::Result<_>>()?;
    tracing::info!("{} loci parsed in {:.1}s", loci.len(), t_start.elapsed().as_secs_f64());
    let (em, used) = match &a.end_model {
        Some(s) => {
            let v: Vec<f64> = s.split(',').map(|x| x.trim().parse().unwrap()).collect();
            (EndModel { t5: v[0], t3: v[1], polya_sens: v[2], polya_fp: v[3], scale5: *v.get(4).unwrap_or(&1000.0), scale3: *v.get(5).unwrap_or(&1000.0), k5: None, k3: None }, 0)
        }
        None => {
            let (em, used) = estimate_end_model_with(&loci, a.em_min_reads, &a.trunc_kernel);
            if used < 5 {
                tracing::warn!("only {used} single-isoform loci; falling back to the default end model");
                (EndModel::default(), used)
            } else {
                (em, used)
            }
        }
    };
    tracing::info!("end model {:?} (from {} single-isoform loci)", em, used);
    {
        let edges = kernel_edges();
        let mut txt = format!("{em:?}\nsingle_isoform_loci\t{used}\nkernel\t{}\n", a.trunc_kernel);
        for (name, k) in [("k5", em.k5.as_ref()), ("k3", em.k3.as_ref())] {
            if let Some(k) = k {
                let exp_scale = if name == "k5" { em.scale5 } else { em.scale3 };
                let e = TruncKernel::exponential(exp_scale);
                txt.push_str(&format!("{name}_edge_mass_vs_exponential\n"));
                for b in 0..KERNEL_BINS.min(16) {
                    txt.push_str(&format!("  [{:.0},{:.0})\t{:.5}\t{:.5}\n", edges[b], edges[b + 1], k.cum[b + 1] - k.cum[b], e.cum[b + 1] - e.cum[b]));
                }
            }
        }
        std::fs::write(format!("{}.endmodel.txt", a.out.display()), txt)?;
    }
    let (noise_eps, n_eps) = if a.noise_eps > 0.0 { (a.noise_eps, 0) } else { estimate_noise_eps(&loci, a.em_min_reads) };
    tracing::info!("background weight eps = {noise_eps:.4} (from {n_eps} single-isoform loci; 0 = fixed by flag)");
    std::fs::write(format!("{}.noise.txt", a.out.display()), format!("eps\t{noise_eps}\nsingle_isoform_loci\t{n_eps}\nmodel\t{}\n", a.noise_model))?;

    // Identification-layer parameters.
    let (free_eps, n_free_eps) = if a.identify { estimate_layer_eps(&loci, a.em_min_reads, &a.identify_noise, &em, noise_eps) } else { (f64::NAN, 0) };
    let layer_eps = match a.identify_eps.as_str() {
        "chain" => noise_eps,
        "free" => free_eps,
        s => s.parse::<f64>().context("--identify-eps")?,
    };
    let n_layer_eps = n_free_eps;
    let (delta_mult, ebic_gamma) = match a.identify_delta.as_str() {
        "bic" => (1.0, 0.0),
        "ebic" => (1.0, 1.0),
        s => (s.parse::<f64>().context("--identify-delta")?, 0.0),
    };
    let end_confirm = a.end_confirm != "none";
    let (ratio_cal, ratio_pa_cal, n_ratio, n_ratio_pa) = if a.identify && end_confirm { calibrate_end_null(&loci, a.em_min_reads, &em, layer_eps, a.snap_window, a.end_alpha) } else { (f64::NAN, f64::NAN, 0, 0) };
    // A calibrated quantile far above 1 means the kernel predicts ~0 reads at interior peaks and the
    // calibration set is dominated by genuine ends; fall back to the fixed floor.
    let degenerate = |q: f64| !q.is_finite() || q > a.end_ratio_max_calibrated;
    let ratio_star = if end_confirm && degenerate(ratio_cal) { a.end_ratio_floor } else { ratio_cal };
    let ratio_pa_star = if end_confirm && degenerate(ratio_pa_cal) { a.end_ratio_floor } else { ratio_pa_cal };
    if end_confirm && a.identify {
        tracing::info!("end-confirmation ratio: calibrated {:.2} (poly(A) {:.2}); used {:.2} (poly(A) {:.2}); floor applies when calibrated > {}", ratio_cal, ratio_pa_cal, ratio_star, ratio_pa_star, a.end_ratio_max_calibrated);
    }
    if a.identify {
        tracing::info!("identification layer: measure {} eps {:.4} ({}; free-eps diagnostic {:.4} from {} loci), delta {} (mult {} gamma {}), end null ratio* {:.2} (n={}) polyA ratio* {:.2} (n={})", a.identify_noise, layer_eps, a.identify_eps, free_eps, n_layer_eps, a.identify_delta, delta_mult, ebic_gamma, ratio_star, n_ratio, ratio_pa_star, n_ratio_pa);
        std::fs::write(
            format!("{}.identify.txt", a.out.display()),
            format!(
                "measure\t{}\neps\t{}\neps_mode\t{}\nfree_eps\t{}\nfree_eps_loci\t{}\ndelta\t{}\ndelta_mult\t{}\nebic_gamma\t{}\nend_confirm\t{}\nend_alpha\t{}\nend_min_polya\t{}\nratio_calibrated\t{}\nratio_star\t{}\nratio_star_n\t{}\nratio_polya_calibrated\t{}\nratio_polya_star\t{}\nratio_polya_star_n\t{}\nend_min_dist\t{}\nend_splice_tol\t{}\nsnap_window\t{}\nforced_annotated\t{}\nmin_unique\t{}\n",
                a.identify_noise, layer_eps, a.identify_eps, free_eps, n_layer_eps, a.identify_delta, delta_mult, ebic_gamma, a.end_confirm, a.end_alpha, a.end_min_polya, ratio_cal, ratio_star, n_ratio, ratio_pa_cal, ratio_pa_star, n_ratio_pa, a.end_min_dist, a.end_splice_tol, a.snap_window, a.forced_annotated, a.min_unique
            ),
        )?;
    }
    let lp = LayerParams { measure: &a.identify_noise, eps: layer_eps, delta_mult, ebic_gamma, end_confirm, ratio_star, ratio_pa_star, snap_window: a.snap_window, link_min_reads: a.link_min_reads, end_min_polya: a.end_min_polya, min_unique: a.min_unique, intervals: a.intervals, min_share: a.identify_min_share, novel_min_theta: a.novel_min_theta, end_min_dist: a.end_min_dist, end_splice_tol: a.end_splice_tol };

    let lambdas: Vec<f64> = a.lambda.split(',').map(|x| x.trim().parse().unwrap()).collect();
    // (label, annotated factor, annotated bonus)
    let mut priors: Vec<(String, f64, f64)> = vec![("free".to_string(), 1.0, 0.0)];
    for f in a.guided_factors.split(',').filter(|x| !x.trim().is_empty()) {
        let f: f64 = f.trim().parse().unwrap();
        let name = if (f - 0.25).abs() < 1e-12 { "guided".to_string() } else { format!("g{}", f) };
        priors.push((name, f, 0.0));
    }
    for b in a.annotation_bonus.split(',').filter(|x| !x.trim().is_empty()) {
        let b: f64 = b.trim().parse().unwrap();
        priors.push((format!("b{}", b), 0.0, b));
    }
    // Loci selected for exact-oracle export: largest path counts under the cap, with reads.
    let export_set: std::collections::HashSet<String> = {
        let mut v: Vec<(f64, &str)> = loci.iter().filter(|l| l.n_paths <= a.path_cap as f64 && l.n_paths >= 10.0 && l.n_reads >= 20).map(|l| (l.n_paths, l.spec.id.as_str())).collect();
        v.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap());
        v.into_iter().take(a.export_problems).map(|(_, id)| id.to_string()).collect()
    };
    if !export_set.is_empty() {
        std::fs::create_dir_all(format!("{}.problems", a.out.display()))?;
    }

    type LocusResult = (Vec<PathCall>, Vec<LocusLayerOut>, (String, f64, bool), Option<ColgenRow>, Vec<ObjRow>);
    let t_solve = std::time::Instant::now();
    // Cost per locus spans several orders of magnitude, and the few most expensive loci of a human
    // transcriptome each take longer than a whole thread's share of everything else. Whichever
    // thread picks one up late sets the wall clock, so the handful of worst offenders are moved to
    // the front. The rest keep genomic order deliberately: sorting everything by cost concentrates
    // the expensive work in one contiguous block, and the work splitter hands out contiguous ranges,
    // so a full sort measures slower than no sorting at all. Genomic order mixes cheap and expensive
    // loci, which is what the splitter wants. Results are put back into input order before anything
    // is written, so output is unaffected either way.
    let n_front = rayon::current_num_threads().max(1);
    let mut by_cost: Vec<usize> = (0..loci.len()).collect();
    by_cost.sort_by(|&x, &y| loci[y].n_paths.partial_cmp(&loci[x].n_paths).unwrap_or(std::cmp::Ordering::Equal));
    let front: Vec<usize> = by_cost.into_iter().take(n_front).collect();
    let in_front: std::collections::HashSet<usize> = front.iter().copied().collect();
    let mut order: Vec<usize> = front;
    order.extend((0..loci.len()).filter(|i| !in_front.contains(i)));
    let mut tagged: Vec<(usize, LocusResult)> = order
        .par_iter()
        .map(|&li| (li, {
            let l = &loci[li];
            let graph = SpliceGraph::from_export(&l.graph);
            let mut calls = Vec::new();
            let mut layers = Vec::new();
            let mut objs: Vec<ObjRow> = Vec::new();
            let mut colgen_row = None;
            let (seg_lens, exonic_len) = segment_lengths(l);
            let build_lik = |ps: &[Path]| -> LikMatrix {
                let lik = LikMatrix::build(&LikelihoodModel::L1(em), &l.classes, ps, &|s| seg_lens[s as usize]);
                match a.noise_model.as_str() {
                    "empirical" => lik.with_empirical_noise(noise_eps),
                    "uniform" => lik.with_uniform_noise(noise_eps),
                    "span-k" | "span" => {
                        let polya: Vec<bool> = l.classes.iter().map(|c| c.polya).collect();
                        let k = if a.noise_model == "span-k" { n_distinct_chains(&l.classes) } else { 0 };
                        lik.with_span_noise(noise_eps, exonic_len, k, em.polya_rate(), &polya)
                    }
                    _ => lik.with_noise(noise_eps, a.noise_q),
                }
            };
            let enumerated = if a.solver == "colgen" { None } else { graph.enumerate_paths(a.path_cap) };
            let use_colgen = enumerated.is_none() && (a.solver == "colgen" || a.solver == "auto");
            if enumerated.is_none() && !use_colgen {
                if a.identify && a.identify_over_cap && !l.classes.is_empty() && !l.annotated_paths.is_empty() {
                    // Annotated-only identification: the candidate list is the annotated paths.
                    let ann_paths: Vec<Path> = l.annotated_paths.iter().map(|(_, p)| p.clone()).collect();
                    for &m in &lambdas {
                        for (prior, _, _) in &priors {
                            layers.push(identify_locus(l, &graph, &ann_paths, &[], m, prior, &em, &seg_lens, exonic_len, &lp, true));
                        }
                    }
                }
                return (li, (calls, layers, (l.spec.id.clone(), l.n_paths, true), None, objs));
            }
            if l.classes.is_empty() {
                return (li, (calls, layers, (l.spec.id.clone(), l.n_paths, false), None, objs));
            }
            let paths: Vec<Path> = match enumerated {
                Some(p) => p,
                None => {
                    // Column generation: seed with the annotated transcripts, price at the fit.
                    let t0 = std::time::Instant::now();
                    let n_total: f64 = l.classes.iter().map(|c| c.count).sum();
                    let bic0 = 0.5 * n_total.max(1.0).ln() * lambdas.iter().cloned().fold(f64::INFINITY, f64::min) * a.over_cap_lambda_scale;
                    let ctx = PricingCtx::new(&l.graph, &l.classes, &em);
                    let seed: Vec<Path> = l.annotated_paths.iter().map(|(_, p)| p.clone()).filter(|p| graph.contains_path(p)).collect();
                    let penalty_of = |p: &Path| -> f64 { bic0 + a.lambda_junction * graph.path_novelty(p).novel_junctions as f64 };
                    let cfg = ColgenConfig {
                        max_rounds: a.colgen_rounds,
                        k_best: a.colgen_k,
                        max_columns: a.colgen_max_columns,
                        min_gain: a.colgen_min_gain,
                        price: PriceConfig { lambda_j: a.lambda_junction, state_budget: a.colgen_state_budget, ..PriceConfig::default() },
                        ..ColgenConfig::default()
                    };
                    let mut cols = generate_columns(&graph, &ctx, &l.classes, &em, &seed, &build_lik, &penalty_of, cfg);
                    if a.colgen_multistart {
                        let alt = generate_columns(&graph, &ctx, &l.classes, &em, &[], &build_lik, &penalty_of, cfg);
                        for p in alt.paths {
                            if !cols.paths.contains(&p) && cols.paths.len() < cfg.max_columns * 2 {
                                cols.paths.push(p);
                            }
                        }
                        cols.stats.pricing_calls += alt.stats.pricing_calls;
                        cols.stats.rounds = cols.stats.rounds.max(alt.stats.rounds);
                        cols.stats.max_states = cols.stats.max_states.max(alt.stats.max_states);
                        cols.stats.truncated |= alt.stats.truncated;
                        cols.stats.repaired += alt.stats.repaired;
                    }
                    let ColgenStats { rounds, pricing_calls, max_states, truncated, final_gap, best_rejected_gain, repaired } = cols.stats;
                    colgen_row = Some(ColgenRow {
                        locus: l.spec.id.clone(),
                        n_paths: l.n_paths,
                        n_columns: cols.paths.len(),
                        n_annotated: seed.len(),
                        rounds,
                        pricing_calls,
                        max_states,
                        truncated,
                        final_gap,
                        best_rejected_gain,
                        repaired,
                        micros: t0.elapsed().as_micros(),
                        columns: if a.colgen_dump_columns { cols.paths.iter().map(|p| p.0.iter().map(|s| s.to_string()).collect::<Vec<_>>().join("-")).collect() } else { Vec::new() },
                    });
                    cols.paths
                }
            };
            if paths.is_empty() {
                return (li, (calls, layers, (l.spec.id.clone(), l.n_paths, false), None, objs));
            }
            let annotated_set: std::collections::HashSet<&Path> = l.annotated_paths.iter().map(|(_, p)| p).collect();
            let novelty: Vec<_> = paths
                .iter()
                .map(|p| {
                    let mut n = graph.path_novelty(p);
                    n.annotated_transcript = annotated_set.contains(p);
                    n
                })
                .collect();
            let lik = build_lik(&paths);
            let n = lik.total_count();
            let over_cap = colgen_row.is_some();
            let lambda_scale = if over_cap { a.over_cap_lambda_scale } else { 1.0 };
            let bic = PenaltyConfig { lambda_junction: a.lambda_junction, lambda_end: a.lambda_end, ..PenaltyConfig::bic(n) };
            // The dense start must be able to hold the whole candidate set when it is small (as
            // after column generation), otherwise the search never sees columns ranked below 40.
            let sel_cfg = SelectConfig {
                em: EmConfig { free_eps: a.noise_free, eps_max: a.noise_max, ..EmConfig::default() },
                init_support: paths.len().clamp(40, a.init_support),
                ..SelectConfig::default()
            };
            let forced: Vec<usize> = if a.forced_annotated { (0..paths.len()).filter(|&p| novelty[p].annotated_transcript).collect() } else { Vec::new() };
            let compat = lik.compatible_counts();
            for &m in &lambdas {
                for (prior, factor, bonus) in priors.iter().map(|(n, f, b)| (n.as_str(), *f, *b)) {
                    let pen = PenaltyConfig { lambda0: bic.lambda0 * m * lambda_scale, annotated_factor: factor, annotated_bonus: bonus, ..bic }.penalties(&novelty);
                    let sel = select_forced(&lik, &pen, sel_cfg, &forced);
                    objs.push(ObjRow {
                        locus: l.spec.id.clone(),
                        lambda: m,
                        prior: prior.to_string(),
                        penalized: sel.penalized,
                        loglik: sel.loglik,
                        n_selected: sel.support.len(),
                        n_candidates: paths.len(),
                    });
                    if m == 1.0 && prior == "free" && export_set.contains(&l.spec.id) {
                        let prob = Problem { lik: LikMatrixExport::from_lik(&lik), penalties: pen.clone(), paths: paths.clone() };
                        if let Ok(f) = File::create(format!("{}.problems/{}.json", a.out.display(), l.spec.id)) {
                            let _ = serde_json::to_writer(BufWriter::new(f), &serde_json::json!({
                                "problem": prob,
                                "heuristic": {"support": sel.support, "theta": sel.theta, "loglik": sel.loglik, "penalized": sel.penalized},
                                "truth": Vec::<Vec<u32>>::new(),
                            }));
                        }
                    }
                    for &pi in &sel.support {
                        let path = &paths[pi];
                        calls.push(PathCall {
                            locus: l.spec.id.clone(),
                            chrom: l.spec.chrom.clone(),
                            strand: l.spec.strand,
                            lambda: m,
                            prior: prior.to_string(),
                            path: path.clone(),
                            exons: path_to_exons(&graph, path),
                            theta: sel.theta[pi],
                            novel_junctions: novelty[pi].novel_junctions,
                            novel_ends: novelty[pi].novel_ends,
                            annotated_id: l.annotated_paths.iter().find(|(_, p)| p == path).map(|(id, _)| id.clone()),
                            n_compatible: compat[pi],
                        });
                    }
                    if a.identify {
                        layers.push(identify_locus(l, &graph, &paths, &sel.support, m, prior, &em, &seg_lens, exonic_len, &lp, false));
                    }
                }
            }
            (calls, layers, (l.spec.id.clone(), l.n_paths, false), colgen_row, objs)
        }))
        .collect();
    tagged.sort_by_key(|&(li, _)| li);
    let results: Vec<LocusResult> = tagged.into_iter().map(|(_, r)| r).collect();
    tracing::info!("solved {} loci in {:.1}s (setup took {:.1}s)", results.len(), t_solve.elapsed().as_secs_f64(), t_start.elapsed().as_secs_f64() - t_solve.elapsed().as_secs_f64());

    {
        let mut ow = BufWriter::new(File::create(format!("{}.objective.tsv", a.out.display()))?);
        writeln!(ow, "locus\tlambda\tprior\tpenalized\tloglik\tn_selected\tn_candidates")?;
        for r in results.iter().flat_map(|r| r.4.iter()) {
            writeln!(ow, "{}\t{}\t{}\t{:.6}\t{:.6}\t{}\t{}", r.locus, r.lambda, r.prior, r.penalized, r.loglik, r.n_selected, r.n_candidates)?;
        }
    }

    let mut tsv = BufWriter::new(File::create(format!("{}.paths.tsv", a.out.display()))?);
    writeln!(tsv, "locus\tchrom\tstrand\tlambda\tprior\tpath\ttheta\tnovel_junctions\tnovel_ends\tannotated_id\tn_compatible\texons")?;
    let mut skipped = BufWriter::new(File::create(format!("{}.loci.tsv", a.out.display()))?);
    writeln!(skipped, "locus\tn_paths\tskipped")?;
    let mut gtfs: std::collections::BTreeMap<(String, String), BufWriter<File>> = Default::default();
    let open_gtf = |gtfs: &mut std::collections::BTreeMap<(String, String), BufWriter<File>>, key: (String, String)| -> anyhow::Result<()> {
        if !gtfs.contains_key(&key) {
            let f = File::create(format!("{}.lambda{}.{}.gtf", a.out.display(), key.0, key.1))?;
            gtfs.insert(key, BufWriter::new(f));
        }
        Ok(())
    };
    if results.iter().any(|r| r.3.is_some()) {
        let mut cw = BufWriter::new(File::create(format!("{}.colgen.tsv", a.out.display()))?);
        writeln!(cw, "locus\tn_paths\tn_columns\tn_annotated\trounds\tpricing_calls\tmax_states\ttruncated\tfinal_gap\tbest_rejected_gain\trepaired\tmicros")?;
        for r in results.iter().filter_map(|r| r.3.as_ref()) {
            writeln!(
                cw,
                "{}\t{:.6e}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{}\t{}",
                r.locus, r.n_paths, r.n_columns, r.n_annotated, r.rounds, r.pricing_calls, r.max_states, r.truncated, r.final_gap, r.best_rejected_gain, r.repaired, r.micros
            )?;
        }
    }
    if a.colgen_dump_columns {
        let mut cw = BufWriter::new(File::create(format!("{}.columns.tsv", a.out.display()))?);
        writeln!(cw, "locus\tpath")?;
        for r in results.iter().filter_map(|r| r.3.as_ref()) {
            for p in &r.columns {
                writeln!(cw, "{}\t{}", r.locus, p)?;
            }
        }
    }
    for (calls, _, (id, np, sk), _, _) in &results {
        writeln!(skipped, "{id}\t{np}\t{sk}")?;
        for c in calls {
            let key = (format!("{}", c.lambda), c.prior.clone());
            open_gtf(&mut gtfs, key.clone())?;
            let w = gtfs.get_mut(&key).unwrap();
            let tid = tid_of(&c.locus, &c.path);
            let (s0, e0) = (c.exons[0].0, c.exons.last().unwrap().1);
            writeln!(w, "{}\tmarlin\ttranscript\t{}\t{}\t.\t{}\t.\tgene_id \"{}\"; transcript_id \"{}\"; theta \"{:.6}\";", c.chrom, s0 + 1, e0, c.strand, c.locus, tid, c.theta)?;
            for (s, e) in &c.exons {
                writeln!(w, "{}\tmarlin\texon\t{}\t{}\t.\t{}\t.\tgene_id \"{}\"; transcript_id \"{}\";", c.chrom, s + 1, e, c.strand, c.locus, tid)?;
            }
            writeln!(
                tsv,
                "{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{}\t{}\t{}\t{:.1}\t{}",
                c.locus,
                c.chrom,
                c.strand,
                c.lambda,
                c.prior,
                c.path.0.iter().map(|s| s.to_string()).collect::<Vec<_>>().join("-"),
                c.theta,
                c.novel_junctions,
                c.novel_ends,
                c.annotated_id.clone().unwrap_or_else(|| ".".into()),
                c.n_compatible,
                c.exons.iter().map(|(s, e)| format!("{s}-{e}")).collect::<Vec<_>>().join(",")
            )?;
        }
    }
    drop(tsv);

    if a.identify {
        let mut itsv = BufWriter::new(File::create(format!("{}.identify.tsv", a.out.display()))?);
        writeln!(itsv, "locus\tchrom\tstrand\tlambda\tprior\tpath\tannotated_id\tin_selection\texcluded\ttier\tevidence\tlrt\tdelta\ttheta\ttheta_reported\ttheta_lo\ttheta_hi\tn_compatible\tn_unique\tnovel_junctions\tnovel_ends\tunconfirmed_ends\tfamily\tover_cap\texons")?;
        let mut ftsv = BufWriter::new(File::create(format!("{}.families.tsv", a.out.display()))?);
        writeln!(ftsv, "locus\tlambda\tprior\tfamily\tmembers\trepresentative\tjoint_lrt\treported\ttheta")?;
        let mut etsv = BufWriter::new(File::create(format!("{}.ends.tsv", a.out.display()))?);
        writeln!(etsv, "locus\tlambda\tprior\tseg\tis_start\tn\tn_polya\texpected\texpected_polya\tratio\tconfirmed")?;
        for (_, layers, _, _, _) in &results {
            for lo in layers {
                for c in &lo.calls {
                    let tier_name = match c.tier {
                        TIER_IDENTIFIED => "identified",
                        TIER_REPRESENTATIVE => "representative",
                        TIER_MEMBER => "member",
                        _ => "none",
                    };
                    let evidence = match c.tier {
                        TIER_IDENTIFIED => "discrete",
                        TIER_REPRESENTATIVE if c.by_share => "read share",
                        TIER_REPRESENTATIVE if c.n_unique < 1.0 && c.lrt > c.delta => "positional",
                        TIER_REPRESENTATIVE => "family",
                        TIER_MEMBER => "member",
                        _ => ".",
                    };
                    let tid = tid_of(&c.locus, &c.path);
                    let (s0, e0) = (c.exons[0].0, c.exons.last().unwrap().1);
                    let attrs = format!(
                        "gene_id \"{}\"; transcript_id \"{}\"; theta \"{:.6}\"; theta_lo \"{:.6}\"; theta_hi \"{:.6}\"; tier \"{}\"; evidence \"{}\"; lrt \"{:.2}\"; delta \"{:.2}\"; n_unique \"{:.0}\"; annotated_id \"{}\"; family \"{}\";",
                        c.locus,
                        tid,
                        if c.tier == TIER_MEMBER { c.theta } else { c.theta_reported },
                        c.theta_lo,
                        c.theta_hi,
                        tier_name,
                        evidence,
                        c.lrt,
                        c.delta,
                        c.n_unique,
                        c.annotated_id.clone().unwrap_or_else(|| ".".into()),
                        c.family.map(|f| format!("{}.{}", c.locus, f)).unwrap_or_else(|| ".".into())
                    );
                    let suffixes: &[&str] = match c.tier {
                        TIER_IDENTIFIED => &["id", "rep", "fam"],
                        TIER_REPRESENTATIVE => &["rep", "fam"],
                        TIER_MEMBER => &["fam"],
                        _ => &[],
                    };
                    for suf in suffixes {
                        let key = (format!("{}", c.lambda), format!("{}-{}", c.prior, suf));
                        open_gtf(&mut gtfs, key.clone())?;
                        let w = gtfs.get_mut(&key).unwrap();
                        writeln!(w, "{}\tmarlin\ttranscript\t{}\t{}\t.\t{}\t.\t{}", c.chrom, s0 + 1, e0, c.strand, attrs)?;
                        for (s, e) in &c.exons {
                            writeln!(w, "{}\tmarlin\texon\t{}\t{}\t.\t{}\t.\tgene_id \"{}\"; transcript_id \"{}\";", c.chrom, s + 1, e, c.strand, c.locus, tid)?;
                        }
                    }
                    writeln!(
                        itsv,
                        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{:.6}\t{:.6}\t{:.4}\t{:.4}\t{:.1}\t{:.1}\t{}\t{}\t{}\t{}\t{}\t{}",
                        c.locus,
                        c.chrom,
                        c.strand,
                        c.lambda,
                        c.prior,
                        c.path.0.iter().map(|s| s.to_string()).collect::<Vec<_>>().join("-"),
                        c.annotated_id.clone().unwrap_or_else(|| ".".into()),
                        c.in_selection,
                        c.excluded,
                        tier_name,
                        evidence,
                        c.lrt,
                        c.delta,
                        c.theta,
                        c.theta_reported,
                        c.theta_lo,
                        c.theta_hi,
                        c.n_compatible,
                        c.n_unique,
                        c.novel_junctions,
                        c.novel_ends,
                        c.unconfirmed_ends,
                        c.family.map(|f| f.to_string()).unwrap_or_else(|| ".".into()),
                        c.over_cap,
                        c.exons.iter().map(|(s, e)| format!("{s}-{e}")).collect::<Vec<_>>().join(",")
                    )?;
                }
                for f in &lo.families {
                    writeln!(ftsv, "{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{}\t{:.6}", f.locus, f.lambda, f.prior, f.id, f.members, f.representative, f.joint_lrt, f.reported, f.theta)?;
                }
                for e in &lo.ends {
                    let ratio = if e.expected > 0.0 { e.n / e.expected } else { f64::INFINITY };
                    writeln!(etsv, "{}\t{}\t{}\t{}\t{}\t{:.1}\t{:.1}\t{:.3}\t{:.3}\t{:.3}\t{}", e.locus, e.lambda, e.prior, e.seg, e.is_start, e.n, e.n_polya, e.expected, e.expected_polya, ratio, e.confirmed)?;
                }
            }
        }
    }
    Ok(())
}
