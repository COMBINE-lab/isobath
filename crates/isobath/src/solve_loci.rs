//! `isobath solve-loci`: explicit joint inference on built loci → GTF per λ0 multiplier + TSV,
//! followed by the identification layer (annotated transcripts ∪ selected paths → identified /
//! family-represented / member tiers) with its own tiered GTFs and tables.

use anyhow::Context;
use clap::Args as ClapArgs;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use isobath_graph::{GraphExport, Path, SegId, SpliceGraph};
use isobath_likelihood::{exp_rectangle_mass, exp_window_mass, graph_walk_noise, kernel_edges, path_layout, CellJitterChannel, EndModel, LikMatrix, LikelihoodModel, TruncKernel, KERNEL_BINS};
use isobath_locus::BuiltLocus;
use isobath_reads::ReadClass;
use isobath_solve::colgen::{generate_columns, ColgenConfig, ColgenStats};
use isobath_solve::pricing::{PriceConfig, PricingCtx};
use isobath_solve::{
    em_fit, identify, quantile, SelectionCache, CandInfo, EmConfig, EndStat, IdentifyConfig, LikMatrixExport, PenaltyConfig, Problem, SelectConfig, TIER_IDENTIFIED, TIER_MEMBER,
    TIER_NONE, TIER_REPRESENTATIVE,
};

#[derive(ClapArgs, Debug, Clone, serde::Serialize)]
pub struct Args {
    /// Fit two positive 5' exponential tail components; retains the exact one-accumulator oracle.
    #[arg(long, default_value_t = false)]
    pub five_prime_mixture: bool,
    /// Experimental probability of one-cell endpoint reporting jitter; 0 is the identity channel.
    #[arg(long, default_value_t = 0.0)]
    pub cell_jitter_alpha: f64,
    /// Fit nuisance parameters using all calibration rows with the cell channel and fixed background.
    #[arg(long, default_value_t = false)]
    pub fit_cell_jitter: bool,
    /// Compare joint endpoint atom/tail dependence during --fit-cell-jitter (one extra parameter).
    #[arg(long, default_value_t = false)]
    pub dependent_ends: bool,
    /// Alpha grid for --fit-cell-jitter; one alpha fits a fixed specification, several use held-out loci.
    #[arg(long, default_value = "0,0.1,0.4,0.8")]
    pub cell_jitter_alphas: String,
    /// Hash-ranked calibration locus cap for --fit-cell-jitter; 0 includes all eligible loci.
    #[arg(long, default_value_t = 256)]
    pub channel_calibration_max_loci: usize,
    /// Fixed graph-walk background weight used in calibration and all downstream fits.
    #[arg(long, default_value_t = 0.02)]
    pub channel_calibration_noise_eps: f64,
    /// Input `.loci.bin[.zst|.gz]` or `.loci.jsonl[.zst|.gz]` from `build-loci`.
    #[arg(short = 'l', long, help_heading = "Inputs")]
    pub loci: PathBuf,
    /// Output file prefix.
    #[arg(short = 'o', long, help_heading = "Output")]
    pub out: PathBuf,
    /// Maximum simultaneous locus solves in the existing thread pool; 0 uses the thread budget.
    /// Limits concurrent locus work, not the memory used by the loaded library and calibration.
    #[arg(long, default_value_t = 0)]
    pub locus_jobs: usize,
    /// Comma-separated λ0 multipliers of the BIC penalty ½·log N.
    #[arg(long, default_value = "256")]
    pub lambda: String,
    /// Comma-separated λ0 multipliers for paths identical to an annotated transcript ("guided"
    /// modes); 1 = annotation-free. Output prior labels: free, guided (0.25), g{factor} otherwise.
    #[arg(long, default_value = "0")]
    pub guided_factors: String,
    /// Also run the annotation-free prior. Default runs only the requested guided/bonus modes.
    #[arg(long, default_value_t = false)]
    pub include_free: bool,
    /// Refine reported endpoints using exact snapped-target read metadata. False emits graph endpoints.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub refine_ends: bool,
    /// Search background weight; 0 requests the single-isoform chain-inconsistency estimate.
    #[arg(long, default_value_t = 0.0)]
    pub noise_eps: f64,
    #[arg(long, default_value_t = 1e-4)]
    pub noise_q: f64,
    /// Search background: graph-walk (default) is a normalized physical-cell model.
    /// const, empirical, uniform, span-k and span are explicit working-measure ablations.
    /// --noise-eps > 0 fixes its weight; 0 requests calibration.
    #[arg(long, default_value = "graph-walk")]
    pub noise_model: String,
    /// Fit the selected background weight per locus, capped by --noise-max.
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
    /// Path-count threshold for enumeration; --solver determines how larger loci are handled.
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
    /// Optional λ0 multiplier in loci solved by column generation above --path-cap.
    /// The default applies the same multiplier in enumerable and larger loci.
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
    /// Run column generation a second time from an empty active set and take the candidate union.
    /// This optional search ablation adds work and can change the selected support.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub colgen_multistart: bool,
    /// Also write every generated column to {prefix}.columns.tsv (diagnostics).
    #[arg(long, default_value_t = false)]
    pub colgen_dump_columns: bool,
    /// Override the estimated end model as t5,t3,polya_sens,polya_fp[,scale5,scale3].
    #[arg(long)]
    pub end_model: Option<String>,
    /// Truncation kernel: exp is the supported normalized joint kernel. Histogram kernels
    /// remain available only through explicit legacy library experiments.
    #[arg(long, default_value = "exp")]
    pub trunc_kernel: String,
    /// Minimum reads for a single-isoform locus to contribute to end-model estimation.
    #[arg(long, default_value_t = 20)]
    pub em_min_reads: usize,
    /// r2dev_15c: which admissible end each calibration read is measured against on its single
    /// annotated path. "mode" (r2dev_16 default): the r2dev_14 single most-supported end per locus with
    /// modal offset re-centring (bit-identical to r2dev_14). "nearest": the nearest in-path admissible
    /// source (5') / sink (3') -- annotated ends plus admitted end clusters -- so a read at a genuine
    /// internal APA/TSS end is modelled full-length there (r2dev_15c, REJECTED as a downstream
    /// regression; carried as the tested alternative). "annotated": always the annotated termini
    /// (pre-03c behaviour, for the record).
    #[arg(long, default_value = "mode")]
    pub calib_end_reference: String,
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
    /// Identification background: graph-walk (default) uses the same physical cells as signal.
    /// span, span-k and classes are explicit working-measure ablations.
    #[arg(long, default_value = "graph-walk")]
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
    /// Window width for the end-confirmation null, normally 2 × builder end_snap_tol.
    /// Observed support uses independent exact snapped targets; the fitted likelihood uses raw cells.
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
    /// Minimum full-fit signal fraction for every novel call; a family uses its total fraction.
    #[arg(long, default_value_t = 0.01)]
    pub novel_min_theta: f64,
    /// Compute certified conditional 95% profile-likelihood intervals for reported transcripts and families.
    #[arg(long, default_value_t = false, num_args = 0..=1, default_missing_value = "true")]
    pub intervals: bool,
    /// Profile likelihood drop in nats, separate from the discovery penalty.
    #[arg(long, default_value_t = 1.920729410347062)]
    pub interval_delta: f64,
    /// Reporting-time de-duplication of same-intron-chain end variants (W5b/07a, narrowed to an
    /// evidence rule in 08): when two or more reported transcripts (identified or representative tier)
    /// in one locus share the exact intron chain and both their 5' and both their 3' ends lie within
    /// --end-cluster-tol of each other, the cluster seed (the annotated one if any, else the larger
    /// assigned count) is kept, and a within-tolerance sibling is merged into it ONLY if the sibling
    /// is a representative-tier call with zero unique reads (a positional family representative). An
    /// identified-tier sibling, or any sibling with a unique read, is genuine end evidence and is
    /// kept. Merged siblings' assigned counts and theta are summed into the seed, so total reported
    /// mass per locus is unchanged. Variants whose ends differ by more than the tolerance (real
    /// alternative ends) are never merged.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub dedup_end_variants: bool,
    /// End-cluster tolerance (bp) for --dedup-end-variants; matches the builder end_cluster_tol.
    #[arg(long, default_value_t = 50)]
    pub end_cluster_tol: i64,
    /// R3 phase-4 read-anchored end model (E2/E3/E4). "legacy" (default) is bit-identical to
    /// r2dev_16: the reported chain's ends are the selected graph path's ends, unchanged.
    /// "read-anchored" re-decides the ends of every already-reported chain from the reads assigned to
    /// it, with the annotation as a prior (a0 pseudo-count) rather than a snap target: candidate end
    /// atoms A5(c)/A3(c) are the chain's annotated ends and its assigned read-end clusters; each atom
    /// is reported iff its assigned pile-up beats the fitted truncation-law expectation (Poisson tail
    /// p < --alpha-end), holds at least --end-atom-frac of the chain's assigned end mass, and its
    /// Poisson likelihood gain covers the BIC-scale end penalty rho_end = kappa_end*0.5*ln(N_locus);
    /// the annotated atom competes under the same gate carrying an a0-read prior, so it wins on exact
    /// annotation (J-0) and is dropped for a clearly read-supported end (J-emp). Chain existence,
    /// pricing and the fixed-support fit are unchanged.
    #[arg(long, default_value = "legacy")]
    pub end_anchor: String,
    /// R3 phase-4 E2: end penalty scale rho_end = kappa_end * 0.5 * ln(N_locus) nats per non-annotated
    /// emitted end atom (BIC-scale, not lambda-scale). Swept over {1,2,4}.
    #[arg(long, default_value_t = 2.0)]
    pub kappa_end: f64,
    /// R3 phase-4 E3: Poisson upper-tail significance for admitting a read-anchored end atom. {1e-3,1e-6}.
    #[arg(long, default_value_t = 1e-3)]
    pub alpha_end: f64,
    /// R3 phase-4 E3: prior pseudo-count (reads) on a chain's annotated end atom. {2,5,10}.
    #[arg(long, default_value_t = 5.0)]
    pub a0_end: f64,
    /// R3 phase-4 E1/E3: minimum assigned reads for a read-anchored end atom of a chain.
    #[arg(long, default_value_t = 3)]
    pub end_atom_m: u32,
    /// R3 phase-4 E1/E3: minimum share of a chain's assigned end mass for a read-anchored end atom.
    #[arg(long, default_value_t = 0.02)]
    pub end_atom_frac: f64,
    /// R3 phase-5 (ONT end model, `--end-anchor ont-anchored`): minimum assigned reads in a 50-bp
    /// terminus window for a read cluster to be an admissible end (N2/N4). Swept over {2,3,5}.
    #[arg(long, default_value_t = 3)]
    pub k_ont: u32,
    /// R3 phase-5 (ONT end model): a terminus cluster is the end of the span (not an interior
    /// truncation pile-up) only if the per-base assigned coverage BEYOND it is <= eps_ont of the
    /// chain plateau (N2/N4 coverage-drop test). Swept over {0.02,0.05,0.10}.
    #[arg(long, default_value_t = 0.05)]
    pub eps_ont: f64,
    /// R3 phase-5 (ONT end model): minimum poly(A)-flagged assigned reads for a poly(A) terminus
    /// cluster to override an uncorroborated annotated 3' end (N3) or to be preferred on a novel 3'
    /// end (N4). Default 3.
    #[arg(long, default_value_t = 3)]
    pub k_pa: u32,
    /// R3 phase-5b (ONT end model, `--end-anchor ont-anchored`): how NOVEL chains (no annotated
    /// transcript shares their intron chain) get their reported ends. "graph" (default) DISABLES the
    /// N4 novel-chain re-placement: novel chains keep their graph-derived ends exactly as legacy
    /// (byte-identical). "anchored" applies the phase-5 N4 rule (re-place to the outermost supported /
    /// poly(A) read cluster). Known-chain rules N1-N3 are unaffected by this flag.
    #[arg(long, default_value = "graph")]
    pub ont_novel_ends: String,
    /// Candidate-first ablation (ported from r2dev_09_ablate A1): candidate pool. "auto" (default) =
    /// the --solver behaviour (enumerate below the path cap, else column generation). "observed" =
    /// candidate-first: force the colgen code path for every locus, seed = annotated paths ∪ observed
    /// complete read chains (a ReadClass with both ends admissible whose segment chain is a valid graph
    /// source-to-sink path), and run zero pricing rounds (no oracle). Everything downstream (fixed-support
    /// fit, identification, families, reporting, the embedded prior, over-cap scaling) is unchanged.
    /// Flag-off ("auto") is bit-identical to the r2dev_16 default.
    #[arg(long, default_value = "auto")]
    pub candidates: String,
    /// R4: extra penalty (nats per non-canonical novel junction) subtracted from prior log-odds
    /// when --seq-meta is present (0 = off, bit-identical to R3).
    #[arg(long, default_value_t = 0.0)]
    pub noncanon_penalty: f64,
    /// R4: extra penalty (nats) applied to novel-3'-end candidates whose downstream 20 bp genomic
    /// window is A-rich (a_frac >= 0.70 or max_a_run >= 8; internal priming). 0 = off.
    #[arg(long, default_value_t = 0.0)]
    pub internal_priming_penalty: f64,
    /// v0.3: upstream-PAS-gated downstream A-tract internal-priming penalty (-4.0 nats) applied to
    /// unannotated 3'-end candidates lacking a canonical upstream [-40, -10] bp PAS hexamer
    /// (adapted from Confluence `FastaPriors`, MIT License; Beaudoing et al. 2000; Tian et al. 2005).
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub pas_priors: bool,
    /// v0.4: model an explicit uniform-span, non-poly(A) unspliced gene-body pre-mRNA component
    /// inside multi-exon locus mixtures (selection, identification, and quantification) whenever
    /// intronic unspliced reads are present, and decouple global contamination `eps` from
    /// intron-overlapping unspliced reads.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub pre_mrna_model: bool,
    /// v0.4: routing for unannotated loci (`annotated_paths.is_empty()`) in guided runs:
    /// "legacy" keeps guided prior/lambda; "auto" uses the annotation-free prior and `over_cap=1`
    /// on unannotated loci, pools annotated and single-chain unannotated calibration targets, and
    /// sets the unannotated-locus BIC multiplier smoothly via Empirical-Bayes surprisal
    /// `min(lambda, m_dn * (1 - ln(pi_u)))` from expressed spliced loci; "denovo" always uses
    /// `m_dn = min(lambda, 16)` on unannotated loci.
    #[arg(long, default_value = "legacy")]
    pub unannotated_locus_mode: String,
    /// R4 WS2: constrain candidate enumeration and column-generation pricing to pairwise-phased
    /// consecutive junction pairs (observed in >= --min-phase-pair-reads reads or annotated).
    /// Eliminates chimeric junction recombinations and accelerates ONT loci. Default false = R3 bit-identical.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub phase_junction_pairs: bool,
    /// R4 WS2: minimum read support for an unannotated consecutive junction pair under --phase-junction-pairs.
    #[arg(long, default_value_t = 1)]
    pub min_phase_pair_reads: u32,
    /// Evidence-calibrated per-path prior (r2dev_12/14): a JSON logistic model that replaces the
    /// constant novel-λ penalty for unannotated candidates (selection cost c_p = clip(c_base - ℓ_p,
    /// c_min, c_max) and a matching identification-threshold shift). "embedded" (the default) uses the
    /// model compiled into the binary (r2dev_14); "none" (or "") disables it and is bit-identical to
    /// the base r2dev_11 behaviour; any other value is a path to an external model file.
    #[arg(long, default_value = "embedded")]
    pub novel_prior: String,
    /// Apply the prior's per-path log-odds as a shift on the identification threshold as well (s=1),
    /// so selection and identification agree. false (s=0) applies the prior to selection cost only.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub novel_prior_identify_shift: bool,
    /// Depth-aware variant: scale the prior cost clip's upper bound with locus depth per the model's
    /// depth_aware block (no effect when the model omits it or when no --novel-prior is given).
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub novel_prior_depth_aware: bool,
    /// Emit {prefix}.candidates.tsv (one row per candidate path with its per-path features) for
    /// training the prior. Off by default, so ordinary runs and bit-identity are unaffected.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub emit_candidates: bool,
    /// Internal fast path used by `train-prior` / `--novel-prior self`: compute and emit
    /// `{prefix}.candidates.tsv`, skipping discrete support selection, identification, and GTF output.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set, hide = true)]
    pub emit_candidates_only: bool,
    /// Annotation-aware identification threshold (r2dev_15, model-consistency): the removal-evidence
    /// bar for a candidate whose path is an EXACT annotated transcript becomes Δ_annot = a·Δ
    /// (Δ = ½ ln N; the novel-prior shift applies only to unannotated paths). Selection already gives
    /// an exact annotated path zero base cost under g0, so a<1 gives it a matching lower
    /// identification bar. The r2dev_16 compiled default is 0.5 (adopted at the conservative setting,
    /// with disclosure); a=1.0 is bit-identical to r2dev_14.
    #[arg(long, default_value_t = 0.5)]
    pub annotated_delta_scale: f64,
    /// Whether an EXACT annotated transcript still requires a unique compatible read to be identified
    /// (r2dev_15). true (default) = unchanged. false = an exact annotated path is identified on
    /// removal evidence alone (LRT > Δ_annot) with no unique-read requirement. Novel paths unaffected.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub annotated_unique_read: bool,
    /// R3 candidate-17 per-platform preset. `pacbio` resolves the read-anchored PacBio solve
    /// (`--lambda 64 --cell-jitter-alpha 0.4 --refine-ends false --end-anchor read-anchored
    /// --candidates observed --alpha-end 1e-6 --over-cap-lambda-scale 1`); `ont` resolves the
    /// ont-anchored ONT solve (`--lambda 64 --cell-jitter-alpha 0.4 --refine-ends false --end-anchor
    /// ont-anchored --over-cap-lambda-scale 16 --k-ont 5 --eps-ont 0.10`, novel ends graph-derived).
    /// Any option given explicitly overrides the preset; `--end-anchor legacy` reproduces r2dev_16.
    #[arg(long, value_enum)]
    pub platform: Option<crate::build_loci::Platform>,
    /// R3 phase-6a annotated-chain catalog tier (C5). `on` promotes to the reported set every
    /// annotated chain present in the fitted support (any tier: member, none, excluded) that is not
    /// already reported and whose full-fit assigned count >= `--catalog-min-count` and theta >=
    /// `--catalog-min-theta`, emitted at Isobath's own fitted ends with its own full-fit abundance.
    /// Superset: shipped identified/representative calls are unchanged; member-view totals are
    /// conserved (a promoted member's own count is pulled out of its family representative). `off`
    /// (the default) is bit-identical to r3dev_17b. `--platform ont` resolves this to `on`;
    /// `--platform pacbio` to `off`; an explicit `--catalog-tier` always overrides the preset.
    #[arg(long, default_value = "off")]
    pub catalog_tier: String,
    /// Minimum fitted (full-fit) assigned read count for an annotated chain to be promoted by the
    /// catalog tier (`--catalog-tier on`). Default 2.
    #[arg(long, default_value_t = 2.0)]
    pub catalog_min_count: f64,
    /// Minimum fitted theta for an annotated chain to be promoted by the catalog tier
    /// (`--catalog-tier on`). Default 0.
    #[arg(long, default_value_t = 0.0)]
    pub catalog_min_theta: f64,
    /// R3 phase-7 (Bayesian end model, `--end-anchor bayes`): the prior probability π that a supplied
    /// annotated end is wrong (>50 bp from the true end). Used only in the B3 (annotation-unreached)
    /// posterior-odds test: odds(annotation wrong) = [π/(1−π)] / (1−p̂(L))^n, where n = assigned reads
    /// reaching the chain's terminal exon on that side and p̂(L) is the self-calibrated per-run,
    /// per-side, per-length-bin probability that such a read ends within 50 bp of a correct end. Default
    /// 0.25 (≈ fraction of annotated ends >50 bp from WTC11 CAGE/PolyASite). π→0 keeps every unreached
    /// end; π→1 moves every unreached end for which a read-supported target exists.
    #[arg(long, default_value_t = 0.25)]
    pub end_prior_err: f64,
    /// R3 phase-7 (`--end-anchor bayes`): how NOVEL chains (no annotated transcript shares their intron
    /// chain) get their reported ends. "read-anchored" (default) re-places them exactly as the PacBio
    /// read-anchored per-call rule (keep an end the reads corroborate, else move to the outermost
    /// read-supported atom) — what the PacBio platform preset does today. "graph" keeps their
    /// graph-derived ends unchanged — what the ONT platform preset does today. Known-chain B1–B3 rules
    /// are unaffected by this flag.
    #[arg(long, default_value = "read-anchored")]
    pub bayes_novel_ends: String,
    /// Bayesian end-rule target (`adaptive` or `b2`).
    #[arg(long, default_value = "b2")]
    pub bayes_target: String,
    /// Emit clean single-operating-point filenames (`{prefix}.gtf`, `{prefix}.identified.gtf`,
    /// `{prefix}.all_members.gtf`, `{prefix}.counts.tsv`); enabled automatically by `assemble`.
    #[arg(long, default_value_t = false, num_args = 0..=1, default_missing_value = "true", hide = true)]
    pub clean_names: bool,
}

impl Args {
    /// Apply the per-platform candidate-17 preset to any solve-loci field the user did not set
    /// explicitly. `given(field)` reports whether the clap arg (snake_case id) came from the command
    /// line, so explicit flags always win. No-op when `--platform` is absent.
    pub fn apply_platform(&mut self, given: &dyn Fn(&str) -> bool) {
        use crate::build_loci::Platform;
        let Some(p) = self.platform else { return };
        if !given("lambda") { self.lambda = "64".into(); }
        if !given("cell_jitter_alpha") { self.cell_jitter_alpha = 0.4; }
        if !given("refine_ends") { self.refine_ends = false; }
        match p {
            Platform::Pacbio => {
                if !given("end_anchor") { self.end_anchor = "read-anchored".into(); }
                if !given("candidates") { self.candidates = "observed".into(); }
                if !given("alpha_end") { self.alpha_end = 1e-6; }
                if !given("over_cap_lambda_scale") { self.over_cap_lambda_scale = 1.0; }
                // R3 phase-6a: the catalog tier is a per-platform gate, OFF for PacBio (its added set
                // is tiny and floor-safe, and REPLACE semantics would break the SIRV guard).
                if !given("catalog_tier") { self.catalog_tier = "off".into(); }
            }
            Platform::Ont => {
                if !given("end_anchor") { self.end_anchor = "ont-anchored".into(); }
                if !given("over_cap_lambda_scale") { self.over_cap_lambda_scale = 4.0; }
                if !given("k_ont") { self.k_ont = 5; }
                if !given("eps_ont") { self.eps_ont = 0.10; }
                // R3 phase-6a: the catalog tier is ON for ONT (closes ~45-51% of the annotated
                // full-50 gap to Bambu at flat FP mass; see ledger "R3 ONT identification calibration").
                if !given("catalog_tier") { self.catalog_tier = "on".into(); }
            }
        }
    }

    fn calib_reference(&self) -> anyhow::Result<crate::calibration::CalibEndReference> {
        crate::calibration::CalibEndReference::parse(&self.calib_end_reference)
            .ok_or_else(|| anyhow::anyhow!("--calib-end-reference must be one of nearest, mode, annotated"))
    }

    fn explicit_end_model(&self) -> anyhow::Result<Option<EndModel>> {
        let Some(s) = &self.end_model else { return Ok(None) };
        let v: Vec<f64> = s.split(',').map(|x| x.trim().parse()).collect::<Result<_,_>>()
            .context("--end-model expects 4 or 6 finite numbers")?;
        anyhow::ensure!(v.len() == 4 || v.len() == 6, "--end-model expects t5,t3,polya_sensitivity,polya_false_positive[,scale5,scale3]");
        let em = EndModel { t5:v[0],t3:v[1],polya_sens:v[2],polya_fp:v[3],scale5:*v.get(4).unwrap_or(&1000.0),
            scale3:*v.get(5).unwrap_or(&1000.0),k5:None,k3:None,case_weights:None,mixture5:None };
        em.validate_joint().map_err(anyhow::Error::msg).context("--end-model")?;
        Ok(Some(em))
    }

    pub fn validate(&self) -> anyhow::Result<()> {
        use crate::validation::{choice, list, number};
        choice("solver",&self.solver,&["auto","enumerate","colgen"])?;
        choice("candidates",&self.candidates,&["auto","observed","observed-chain"])?;
        anyhow::ensure!(self.noncanon_penalty.is_finite() && self.noncanon_penalty >= 0.0, "--noncanon-penalty must be finite and nonnegative");
        anyhow::ensure!(self.internal_priming_penalty.is_finite() && self.internal_priming_penalty >= 0.0, "--internal-priming-penalty must be finite and nonnegative");
        choice("end-anchor",&self.end_anchor,&["legacy","read-anchored","ont-anchored","bayes"])?;
        choice("ont-novel-ends",&self.ont_novel_ends,&["graph","anchored"])?;
        choice("bayes-novel-ends",&self.bayes_novel_ends,&["read-anchored","graph"])?;
        choice("bayes-target",&self.bayes_target,&["b2","adaptive"])?;
        anyhow::ensure!(self.end_prior_err.is_finite() && self.end_prior_err >= 0.0 && self.end_prior_err < 1.0, "--end-prior-err must be in [0,1)");
        choice("catalog-tier",&self.catalog_tier,&["off","on","evidence"])?;
        anyhow::ensure!(self.catalog_min_count.is_finite() && self.catalog_min_count >= 0.0, "--catalog-min-count must be finite and nonnegative");
        anyhow::ensure!(self.catalog_min_theta.is_finite() && self.catalog_min_theta >= 0.0, "--catalog-min-theta must be finite and nonnegative");
        anyhow::ensure!(self.kappa_end.is_finite() && self.kappa_end >= 0.0, "--kappa-end must be finite and nonnegative");
        anyhow::ensure!(self.alpha_end.is_finite() && self.alpha_end > 0.0 && self.alpha_end < 1.0, "--alpha-end must lie strictly in (0,1)");
        anyhow::ensure!(self.a0_end.is_finite() && self.a0_end >= 0.0, "--a0-end must be finite and nonnegative");
        anyhow::ensure!(self.end_atom_m >= 1, "--end-atom-m must be at least one");
        number("end-atom-frac", self.end_atom_frac, 0.0, 1.0)?;
        anyhow::ensure!(self.k_ont >= 1, "--k-ont must be at least one");
        anyhow::ensure!(self.k_pa >= 1, "--k-pa must be at least one");
        number("eps-ont", self.eps_ont, 0.0, 1.0)?;
        choice("noise-model",&self.noise_model,&["graph-walk","const","empirical","uniform","span-k","span"])?;
        choice("identify-noise",&self.identify_noise,&["graph-walk","classes","span-k","span"])?;
        choice("trunc-kernel",&self.trunc_kernel,&["exp"])?;
        choice("calib-end-reference",&self.calib_end_reference,&["nearest","mode","annotated"])?;
        choice("end-confirm",&self.end_confirm,&["ratio","none"])?;
        let alphas=list("cell-jitter-alphas",&self.cell_jitter_alphas,false)?;
        anyhow::ensure!(alphas.iter().all(|&v|v<=1.0),"--cell-jitter-alphas must lie in [0,1]");
        number("channel-calibration-noise-eps",self.channel_calibration_noise_eps,0.0,1.0)?;
        anyhow::ensure!(self.channel_calibration_noise_eps>0.0 && self.channel_calibration_noise_eps<1.0,"--channel-calibration-noise-eps must be strictly between zero and one");
        if self.fit_cell_jitter {
            anyhow::ensure!(self.end_model.is_none() && !self.five_prime_mixture,"--fit-cell-jitter conflicts with --end-model and --five-prime-mixture (six-parameter calibration prototype)");
            anyhow::ensure!(self.cell_jitter_alpha==0.0,"--fit-cell-jitter uses --cell-jitter-alphas; remove the conflicting --cell-jitter-alpha");
            anyhow::ensure!(self.noise_model=="graph-walk" && self.identify_noise=="graph-walk","--fit-cell-jitter requires graph-walk search and identification backgrounds");
            anyhow::ensure!(self.noise_eps==0.0 && !self.noise_free && self.identify_eps=="chain","--fit-cell-jitter requires default --noise-eps 0, --noise-free false and --identify-eps chain; the explicit --channel-calibration-noise-eps fixes all background weights");
        } else {
            anyhow::ensure!(!self.dependent_ends,"--dependent-ends requires --fit-cell-jitter");
            anyhow::ensure!(self.cell_jitter_alphas=="0,0.1,0.4,0.8" && self.channel_calibration_max_loci==256 && self.channel_calibration_noise_eps==0.02,"channel calibration options require --fit-cell-jitter");
        }
        let lambdas = list("lambda",&self.lambda,false)?;
        let guided = list("guided-factors",&self.guided_factors,true)?;
        let bonuses = list("annotation-bonus",&self.annotation_bonus,true)?;
        anyhow::ensure!(self.include_free || !guided.is_empty() || !bonuses.is_empty(),
            "no operating point requested: provide --guided-factors, --annotation-bonus, or --include-free");
        anyhow::ensure!(self.export_problems == 0 || (self.include_free && lambdas.contains(&1.0)),
            "--export-problems requires --include-free and --lambda containing 1 (the exported BIC oracle problem)");
        for (name,value) in [("cell-jitter-alpha",self.cell_jitter_alpha),("noise-eps",self.noise_eps),("noise-max",self.noise_max),("noise-q",self.noise_q),
            ("end-alpha",self.end_alpha),("identify-min-share",self.identify_min_share),("novel-min-theta",self.novel_min_theta)] {
            number(name,value,0.0,1.0)?;
        }
        for (name,value) in [("lambda-junction",self.lambda_junction),("lambda-end",self.lambda_end),
            ("over-cap-lambda-scale",self.over_cap_lambda_scale),("colgen-min-gain",self.colgen_min_gain),
            ("end-min-polya",self.end_min_polya),("end-ratio-max-calibrated",self.end_ratio_max_calibrated),
            ("end-ratio-floor",self.end_ratio_floor),("end-min-dist",self.end_min_dist),("snap-window",self.snap_window),
            ("link-min-reads",self.link_min_reads),("min-unique",self.min_unique),("interval-delta",self.interval_delta),
            ("annotated-delta-scale",self.annotated_delta_scale)] {
            number(name,value,0.0,f64::MAX)?;
        }
        anyhow::ensure!(self.snap_window > 0.0, "--snap-window must be positive");
        anyhow::ensure!(self.end_splice_tol >= 0 && self.end_splice_tol <= i64::MAX / 4, "--end-splice-tol must be nonnegative and bounded");
        for (name,value) in [("path-cap",self.path_cap),("colgen-rounds",self.colgen_rounds),("colgen-k",self.colgen_k),
            ("colgen-max-columns",self.colgen_max_columns),("colgen-state-budget",self.colgen_state_budget),
            ("init-support",self.init_support),("em-min-reads",self.em_min_reads)] {
            anyhow::ensure!(value > 0 && value <= usize::MAX / 4, "--{name} must be positive and at most {}", usize::MAX / 4);
        }
        if !matches!(self.identify_eps.as_str(), "chain" | "free") {
            let value = self.identify_eps.parse().context("--identify-eps expects chain, free, or a number in [0,1]")?;
            number("identify-eps",value,0.0,1.0)?;
        }
        if !matches!(self.identify_delta.as_str(), "bic" | "ebic") {
            let value = self.identify_delta.parse().context("--identify-delta expects bic, ebic, or a nonnegative multiplier")?;
            number("identify-delta",value,0.0,f64::MAX)?;
        }
        anyhow::ensure!(
            matches!(self.unannotated_locus_mode.as_str(), "legacy" | "auto" | "denovo"),
            "--unannotated-locus-mode must be legacy, auto, or denovo"
        );
        self.explicit_end_model()?;
        Ok(())
    }
}

/// Method-of-moments end model from loci with exactly one annotated path, using the per-read
/// at_start / at_end flags (read end coincides with an admissible transcript end at bp resolution).
pub fn estimate_end_model(loci: &[BuiltLocus], min_reads: usize) -> (EndModel, usize) {
    estimate_end_model_with(loci, min_reads, "exp", crate::calibration::CalibEndReference::Mode)
}

/// `kind`: "exp" for the exponential kernels, "hist" for the nonparametric ones.
/// `reference` selects which admissible end each calibration read is measured against (r2dev_15c):
/// Nearest (per-read nearest in-path source/sink), Mode (the r2dev_14 single-mode-per-locus path,
/// bit-identical to 14), or Annotated (always the annotated termini, pre-03c).
pub fn estimate_end_model_with(loci: &[BuiltLocus], min_reads: usize, kind: &str, reference: crate::calibration::CalibEndReference) -> (EndModel, usize) {
    use crate::calibration::CalibEndReference;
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
    let targets = crate::calibration::calibration_targets(loci, min_reads);
    let mut used = 0usize;
    for (li, ref_path) in &targets {
        let l = &loci[*li];
        let path = ref_path;
        let m = path.len();
        let seg_len = |id: u32| -> f64 { l.graph.segments.iter().find(|s| s.id == id).map(|s| (s.end - s.start) as f64).unwrap_or(0.0) };
        let (prefix, total) = isobath_likelihood::path_layout(path, &seg_len);
        let mut any = false;
        if reference == CalibEndReference::Nearest {
            // r2dev_15c: reference each read to its nearest in-path admissible source/sink (the same
            // moment structure as the annotated-reference loop below, generalized to >1 admitted end).
            let mut in_sources: Vec<usize> = l.graph.sources.iter().filter_map(|(s,_)| path.0.iter().position(|x| x == s)).collect();
            in_sources.sort_unstable(); in_sources.dedup();
            if in_sources.is_empty() { in_sources.push(0); }
            let mut in_sinks: Vec<usize> = l.graph.sinks.iter().filter_map(|(s,_)| path.0.iter().position(|x| x == s)).collect();
            in_sinks.sort_unstable(); in_sinks.dedup();
            if in_sinks.is_empty() { in_sinks.push(m - 1); }
            let seg_end_at = |k: usize| prefix[k] + seg_len(path.0[k]);
            for c in &l.classes {
                let Some(i) = path.find_chain(&c.chain) else { continue };
                let j = i + c.chain.len() - 1;
                any = true;
                let k5 = in_sources.iter().copied().filter(|&k| k <= i).max().unwrap_or(0);
                let k3 = in_sinks.iter().copied().filter(|&k| k >= j).min().unwrap_or(m - 1);
                let cell_prefix = prefix[i] - prefix[k5];
                let cell_total = seg_end_at(k3) - prefix[k5];
                let cell_suffix = seg_end_at(k3) - seg_end_at(j);
                n_all += c.count;
                if cell_prefix == 0.0 && c.at_start {
                    n_start += c.count;
                } else {
                    let x = cell_prefix + c.start_off as f64;
                    sum_x5 += c.count * x;
                    n_x5 += c.count;
                    hist5[bin_of(x)] += c.count;
                    for b in 0..KERNEL_BINS {
                        if edges[b + 1] <= cell_total || b + 1 == KERNEL_BINS {
                            risk5[b] += c.count;
                        }
                    }
                }
                if !(cell_suffix == 0.0 && c.at_end) {
                    let y = (cell_suffix + c.end_off as f64).max(0.0);
                    sum_y3 += c.count * y;
                    n_y3 += c.count;
                    hist3[bin_of(y)] += c.count;
                    for b in 0..KERNEL_BINS {
                        if edges[b + 1] <= cell_total || b + 1 == KERNEL_BINS {
                            risk3[b] += c.count;
                        }
                    }
                }
                if cell_suffix == 0.0 && c.at_end {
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
        } else {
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
        case_weights: None,
        mixture5: None,
        t5: clamp(1.0 - n_start / n_all.max(1.0)),
        t3: clamp(1.0 - n_end / n_all.max(1.0)),
        polya_sens: clamp(pa_end / n_end.max(1.0)),
        polya_fp: clamp(pa_int / n_int.max(1.0)),
        scale5: (sum_x5 / n_x5.max(1.0)).clamp(50.0, 20000.0),
        scale3: (sum_y3 / n_y3.max(1.0)).clamp(50.0, 20000.0),
        k5: if kind == "hist" && n_x5 > 100.0 { Some(kernel(&hist5, &risk5)) } else { None },
        k3: if kind == "hist" && n_y3 > 100.0 { Some(kernel(&hist3, &risk3)) } else { None },
    };
    if loci.iter().all(|l| l.observation_version == 2) && kind == "exp" {
        crate::calibration::fit_joint(loci, min_reads, em, reference)
    } else {
        (em, used)
    }
}

/// Background weight estimate: median over single-isoform loci (≥ `min_reads` reads) of the
/// fraction of reads whose chain (or any alternative) is not a sub-chain of the annotated path
/// (extended outward along `Adjacent` terminal-exon edges only so shifted/jittered TSS/TES
/// coordinates do not inflate the contamination estimate).
pub fn estimate_noise_eps(loci: &[BuiltLocus], min_reads: usize) -> (f64, usize) {
    let targets = crate::calibration::calibration_targets(loci, min_reads);
    let mut fracs: Vec<f64> = Vec::new();
    for (li, ref_path) in &targets {
        let l = &loci[*li];
        let path = ref_path;
        let path_ext: Path = if path.0.is_empty() {
            path.clone()
        } else {
            let graph = SpliceGraph::from_export(&l.graph);
            let mut left_rev: Vec<SegId> = Vec::new();
            let mut cur = path.first();
            while let Some(prev) = graph.adjacent_prev(cur) {
                cur = prev;
                left_rev.push(cur);
            }
            let mut right_fwd: Vec<SegId> = Vec::new();
            let mut cur = path.last();
            while let Some(next) = graph.adjacent_next(cur) {
                cur = next;
                right_fwd.push(cur);
            }
            if left_rev.is_empty() && right_fwd.is_empty() {
                path.clone()
            } else {
                let mut v = Vec::with_capacity(left_rev.len() + path.0.len() + right_fwd.len());
                v.extend(left_rev.iter().rev().copied());
                v.extend_from_slice(&path.0);
                v.extend_from_slice(&right_fwd);
                Path(v)
            }
        };
        let (mut n, mut bad) = (0.0, 0.0);
        for c in &l.classes {
            n += c.count;
            let ok = std::iter::once(&c.chain).chain(c.alts.iter()).any(|ch| path_ext.contains_chain(ch));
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

/// Background weight estimate decoupled from unspliced intronic pre-mRNA: on multi-exon
/// single-isoform calibration loci, unspliced reads incompatible with the spliced reference path
/// whose genomic span overlaps an intron of `ref_path` (intronic / exon-intron nascent pre-mRNA)
/// are tracked separately rather than counted as splice/alignment contamination `bad`. Non-intronic
/// mismatches still count toward `bad`, leaving clean exonic libraries unchanged. Returns
/// `(eps, n_loci, median_pre_mrna_frac)`.
pub fn estimate_noise_eps_decoupled(loci: &[BuiltLocus], min_reads: usize) -> (f64, usize, f64) {
    let targets = crate::calibration::calibration_targets(loci, min_reads);
    let mut fracs: Vec<f64> = Vec::new();
    let mut pre_fracs: Vec<f64> = Vec::new();
    for (li, ref_path) in &targets {
        let l = &loci[*li];
        let path = ref_path;
        let graph = SpliceGraph::from_export(&l.graph);
        let forward = l.spec.strand == '+';
        let seg_coords: FxHashMap<SegId, (i64, i64)> =
            l.graph.segments.iter().map(|s| (s.id, (s.start, s.end))).collect();
        let mut ref_introns: Vec<(i64, i64)> = Vec::new();
        for w in path.0.windows(2) {
            if matches!(graph.edge_kind(w[0], w[1]), Some(isobath_graph::EdgeKind::Junction { .. })) {
                if let (Some(&(s0, e0)), Some(&(s1, e1))) = (seg_coords.get(&w[0]), seg_coords.get(&w[1])) {
                    let (d, a) = if forward { (e0, s1) } else { (e1, s0) };
                    if d < a {
                        ref_introns.push((d, a));
                    }
                }
            }
        }
        let path_ext: Path = if path.0.is_empty() {
            path.clone()
        } else {
            let mut left_rev: Vec<SegId> = Vec::new();
            let mut cur = path.first();
            while let Some(prev) = graph.adjacent_prev(cur) {
                cur = prev;
                left_rev.push(cur);
            }
            let mut right_fwd: Vec<SegId> = Vec::new();
            let mut cur = path.last();
            while let Some(next) = graph.adjacent_next(cur) {
                cur = next;
                right_fwd.push(cur);
            }
            if left_rev.is_empty() && right_fwd.is_empty() {
                path.clone()
            } else {
                let mut v = Vec::with_capacity(left_rev.len() + path.0.len() + right_fwd.len());
                v.extend(left_rev.iter().rev().copied());
                v.extend_from_slice(&path.0);
                v.extend_from_slice(&right_fwd);
                Path(v)
            }
        };
        let (mut n_all, mut n_non_intronic, mut bad, mut n_pre) = (0.0, 0.0, 0.0, 0.0);
        for c in &l.classes {
            n_all += c.count;
            let ok = std::iter::once(&c.chain).chain(c.alts.iter()).any(|ch| path_ext.contains_chain(ch));
            if ok {
                n_non_intronic += c.count;
            } else {
                let is_spliced = c.chain.windows(2).any(|w| {
                    matches!(graph.edge_kind(w[0], w[1]), Some(isobath_graph::EdgeKind::Junction { .. }))
                });
                let overlaps_ref_intron = if !is_spliced && !ref_introns.is_empty() {
                    let (mut lo, mut hi) = (i64::MAX, i64::MIN);
                    for s in &c.chain {
                        if let Some(&(s0, e0)) = seg_coords.get(s) {
                            lo = lo.min(s0);
                            hi = hi.max(e0);
                        }
                    }
                    lo < hi && ref_introns.iter().any(|&(d, a)| lo < a && hi > d)
                } else {
                    false
                };
                if overlaps_ref_intron {
                    n_pre += c.count;
                } else {
                    n_non_intronic += c.count;
                    bad += c.count;
                }
            }
        }
        if n_all > 0.0 {
            pre_fracs.push(n_pre / n_all);
        }
        if n_non_intronic >= 5.0 {
            fracs.push(bad / n_non_intronic);
        }
    }
    let pre_med = if pre_fracs.is_empty() {
        0.0
    } else {
        pre_fracs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        pre_fracs[pre_fracs.len() / 2]
    };
    if fracs.is_empty() {
        return (0.02, 0, pre_med);
    }
    fracs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (fracs[fracs.len() / 2].clamp(0.005, 0.5), fracs.len(), pre_med)
}

/// Build the normalized uniform-span, non-poly(A) unspliced pre-mRNA likelihood column for a
/// multi-exon locus. Returns `None` if the locus has no splice junctions or fewer than 2.0
/// unspliced intronic / exon-intron boundary reads (so clean poly(A) mRNA loci are untouched).
fn pre_mrna_column(l: &BuiltLocus, graph: &SpliceGraph, em: &EndModel) -> Option<Vec<f64>> {
    if l.classes.is_empty() || l.graph.segments.is_empty() {
        return None;
    }
    let forward = l.spec.strand == '+';
    let seg_coords: FxHashMap<SegId, (i64, i64)> =
        l.graph.segments.iter().map(|s| (s.id, (s.start, s.end))).collect();
    let mut introns: Vec<(i64, i64)> = Vec::new();
    for &(u, v, kind) in &l.graph.edges {
        if matches!(kind, isobath_graph::EdgeKind::Junction { .. }) {
            if let (Some(&(s0, e0)), Some(&(s1, e1))) = (seg_coords.get(&u), seg_coords.get(&v)) {
                let (d, a) = if forward { (e0, s1) } else { (e1, s0) };
                if d < a {
                    introns.push((d, a));
                }
            }
        }
    }
    if introns.is_empty() {
        return None;
    }
    introns.sort_unstable();
    introns.dedup();

    let mut n_intronic_unspliced = 0.0f64;
    let mut is_unspliced_class = vec![false; l.classes.len()];
    for (ci, c) in l.classes.iter().enumerate() {
        let is_spliced = c.chain.windows(2).any(|w| {
            matches!(graph.edge_kind(w[0], w[1]), Some(isobath_graph::EdgeKind::Junction { .. }))
        });
        if is_spliced {
            continue;
        }
        is_unspliced_class[ci] = true;
        let (mut lo, mut hi) = (i64::MAX, i64::MIN);
        for s in &c.chain {
            if let Some(&(s0, e0)) = seg_coords.get(s) {
                lo = lo.min(s0);
                hi = hi.max(e0);
            }
        }
        if lo < hi && introns.iter().any(|&(d, a)| lo < a && hi > d) {
            n_intronic_unspliced += c.count;
        }
    }
    if n_intronic_unspliced < 2.0 {
        return None;
    }

    let span_lo = l.graph.segments.iter().map(|s| s.start).min().unwrap_or(0);
    let span_hi = l.graph.segments.iter().map(|s| s.end).max().unwrap_or(span_lo + 1);
    let span_len = (span_hi - span_lo).max(1) as f64;
    let cell_w = isobath_reads::OFFSET_BIN as f64;
    let scale_u = em.scale5.max(1000.0);
    let p_end3 = (cell_w / span_len).min(1.0);
    let z_len = exp_window_mass(0.0, span_len, scale_u).max(1e-12);

    let mut col = vec![0.0f64; l.classes.len()];
    let mut any_pos = false;
    for (ci, c) in l.classes.iter().enumerate() {
        if !is_unspliced_class[ci] {
            continue;
        }
        let r_len = ((c.gend_q - c.gstart_q).max(1) as f64).clamp(cell_w, span_len);
        let p_len = (exp_window_mass((r_len - cell_w).max(0.0), r_len, scale_u) / z_len).max(1e-12);
        let p_pa = if c.polya { em.polya_fp } else { 1.0 - em.polya_fp };
        let val = p_end3 * p_len * p_pa;
        if val > 0.0 && val.is_finite() {
            col[ci] = val;
            any_pos = true;
        }
    }
    any_pos.then_some(col)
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
#[allow(clippy::too_many_arguments)]
fn layer_matrix(measure: &str, em: &EndModel, classes: &[ReadClass], paths: &[Path], seg_lens: &[f64], exonic_len: f64, eps: f64, graph: &GraphExport, cached_q: Option<&[f64]>, channel:Option<&CellJitterChannel>) -> LikMatrix {
    let lik = match channel {Some(channel)=>LikMatrix::build_with_channel(&LikelihoodModel::L1(*em), classes, paths, &|s|seg_lens[s as usize],channel),None=>LikMatrix::build(&LikelihoodModel::L1(*em), classes, paths, &|s| seg_lens[s as usize])};
    let polya: Vec<bool> = classes.iter().map(|c| c.polya).collect();
    match measure {
        "graph-walk" => lik.with_background(eps, cached_q.map(|q|q.to_vec()).unwrap_or_else(||graph_walk_noise(graph, classes, 1000.0, em.polya_rate()).expect("validated physical-cell graph"))).expect("validated background parameters"),
        "classes" => lik.with_uniform_noise(eps),
        "span-k" => lik.with_span_noise(eps, exonic_len, n_distinct_chains(classes), em.polya_rate(), &polya),
        "span" => lik.with_span_noise(eps, exonic_len, 0, em.polya_rate(), &polya),
        _ => unreachable!("validated identification background"),
    }
}

/// Background weight under the layer's measure: median over single-isoform loci of the free-ε EM
/// estimate with the annotated path as the only candidate.
fn estimate_layer_eps(loci: &[BuiltLocus], min_reads: usize, measure: &str, em: &EndModel, eps0: f64, cached_q: &[Vec<f64>], channels:&[Option<CellJitterChannel>]) -> (f64, usize) {
    let targets = crate::calibration::calibration_targets(loci, min_reads);
    let mut v: Vec<f64> = targets
        .par_iter()
        .map(|(i, ref_path)| {
            let l = &loci[*i];
            let (seg_lens, exonic) = segment_lengths(l);
            let lik = layer_matrix(measure, em, &l.classes, std::slice::from_ref(ref_path), &seg_lens, exonic, eps0, &l.graph, Some(&cached_q[*i]),channels[*i].as_ref());
            em_fit(&lik, &[0], None, EmConfig { free_eps: true, eps_max: 0.9, ..EmConfig::default() }).eps
        })
        .collect();
    if v.is_empty() {
        return (eps0, 0);
    }
    let n = v.len();
    (quantile(&mut v, 0.5).clamp(1e-4, 0.9), n)
}

/// Joint-model marginal for a truncated end in a diagnostic window. The symmetric window is an
/// empirical end-confirmation statistic; nearest-site Voronoi and clipping rules make it an
/// approximation to the complete snapping channel, not a likelihood-ratio test.
fn joint_truncation_window(em: &EndModel, is_start: bool, lo: f64, hi: f64, total: f64) -> f64 {
    let limit=(total-1.0).max(0.0);
    let lo=lo.max(0.0);
    let hi=hi.min(limit);
    if hi<=lo {return 0.0;}
    let (mix_weight,mix_scale)=em.mixture5.map(|m|(m.weight,m.scale)).unwrap_or((0.0,em.scale5));
    let mut numerator=0.0;
    let cases=em.joint_cases();
    for (weight,scale) in [(1.0-mix_weight,em.scale5),(mix_weight,mix_scale)] {
        if weight==0.0 {continue;}
        numerator += weight * if is_start {
            cases.t5_a3*exp_window_mass(lo,hi,scale)
                +cases.tt*exp_rectangle_mass(lo,hi,0.0,limit,limit,scale,em.scale3)
        } else {
            cases.a5_t3*exp_window_mass(lo,hi,em.scale3)
                +cases.tt*exp_rectangle_mass(0.0,limit,lo,hi,limit,scale,em.scale3)
        };
    }
    numerator/em.joint_normalizer(total)
}

/// Observed and expected read pile-ups at the novel ends used by `cands`, with the expectation
/// taken under a truncation-only null: `theta0` over `null_paths` (paths with annotated ends).
#[allow(clippy::too_many_arguments)]
pub(crate) fn end_stats(graph: &SpliceGraph, classes: &[ReadClass], observed: Option<&[(SegId, bool, u32, u32)]>, cand_paths: &[&Path], null_paths: &[&Path], theta0: &[f64], em: &EndModel, seg_lens: &[f64], n_total: f64, eps: f64, snap_window: f64) -> Vec<EndStat> {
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
            if let Some(support) = observed {
                let row = support.iter().find(|(s,start,_,_)| *s == seg && *start == is_start);
                n = row.map(|x| x.2 as f64).unwrap_or(0.0);
                n_pa = row.map(|x| x.3 as f64).unwrap_or(0.0);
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
                    joint_truncation_window(em, true, prefix[idx] - snap_window / 2.0, prefix[idx] + snap_window / 2.0, *total)
                } else {
                    if idx == p.len() - 1 {
                        continue;
                    }
                    let y = total - (prefix[idx] + seg_lens[seg as usize]);
                    joint_truncation_window(em, false, y - snap_window / 2.0, y + snap_window / 2.0, *total)
                };
                expected += (1.0 - eps) * n_total * theta0[k] * mass;
            }
            EndStat { seg, is_start, n, n_polya: n_pa, expected, expected_polya: if is_start { 0.0 } else { expected * em.polya_fp } }
        })
        .collect()
}

/// Resolve the end-confirmation ratio threshold from the calibrated null quantile:
/// non-finite values (empty calibration set) fall back to `floor`; finite values are clamped to
/// `[floor, max_calibrated]` rather than resetting `> max_calibrated` down to `floor`.
fn resolve_end_ratio_star(calibrated: f64, floor: f64, max_calibrated: f64) -> f64 {
    if !calibrated.is_finite() {
        floor
    } else {
        calibrated.clamp(floor, max_calibrated.max(floor))
    }
}

/// Empirical-Bayes unannotated-locus penalty multiplier for guided runs:
/// estimates missing-gene probability `pi_u = (n_unannot_spliced + 1) / (n_annot_spliced + n_unannot_spliced + 200)`
/// under a conservative guided `Beta(1, 199)` prior (preventing tiny targeted or spike-in panels
/// from slashing the unannotated penalty on a handful of antisense artifact loci while converging
/// immediately on sparse-GTF genomes) and scales the de novo baseline `m_dn = (base_lambda / 4)`
/// smoothly by its surprisal `1 - ln(pi_u)`, clamped to `[m_dn, base_lambda]`.
/// Returns `(m_eff, pi_u)`.
pub(crate) fn unannotated_locus_lambda(
    base_lambda: f64,
    n_annot_spliced: usize,
    n_unannot_spliced: usize,
    mode: &str,
) -> (f64, f64) {
    let pi_u = (n_unannot_spliced as f64 + 1.0)
        / (n_annot_spliced as f64 + n_unannot_spliced as f64 + 200.0);
    let m_dn = (base_lambda / 4.0).min(base_lambda);
    let m_eff = match mode {
        "denovo" => base_lambda.min(16.0),
        "auto" => (m_dn * (1.0 - pi_u.ln())).clamp(m_dn, base_lambda),
        _ => base_lambda,
    };
    (m_eff, pi_u)
}

/// Calibration of the end-confirmation ratios on single-isoform loci: (1 − α) quantiles of the
/// pile-up ratio and of the poly(A) pile-up ratio over the interior novel ends of those loci.
pub(crate) fn calibrate_end_null(loci: &[BuiltLocus], min_reads: usize, em: &EndModel, eps: f64, snap_window: f64, alpha: f64) -> (f64, f64, usize, usize) {
    let targets = crate::calibration::calibration_targets(loci, min_reads);
    let stats: Vec<Vec<EndStat>> = targets
        .par_iter()
        .map(|(li, ref_path)| {
            let l = &loci[*li];
            let graph = SpliceGraph::from_export(&l.graph);
            let (seg_lens, _) = segment_lengths(l);
            let ann = ref_path;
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
            end_stats(&graph, &l.classes, l.end_support.as_deref(), &refs, &[ann], &[1.0], em, &seg_lens, n_total, eps, snap_window)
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

/// Post-fit endpoint estimate from reads snapped to this exact candidate endpoint.
/// The physical observation chain and its flags must never stand in for the snapped target.
fn refine_from_reads(exons: &mut [(i64, i64)], path: &Path, records: &[isobath_locus::EndRefinement], forward: bool) {
    if exons.is_empty() || path.0.is_empty() { return; }
    let mut best_lo: Option<(u32,i64)> = None;
    let mut best_hi: Option<(u32,i64)> = None;
    for r in records {
        let endpoint=if r.is_start {path.0.first()} else {path.0.last()};
        if endpoint!=Some(&r.target) || r.chain.is_empty() || !path.0.windows(r.chain.len()).any(|w|w==r.chain) { continue; }
        let best=if r.is_start==forward {&mut best_lo} else {&mut best_hi};
        // Stable tie break keeps endpoint output independent of metadata ordering.
        if best.is_none_or(|(n,v)|r.n_reads>n || (r.n_reads==n && r.raw_quantile<v)) {
            *best=Some((r.n_reads,r.raw_quantile));
        }
    }
    let n=exons.len();
    if let Some((_,v))=best_lo { if v>=0 && v<exons[0].1 {exons[0].0=v;} }
    if let Some((_,v))=best_hi { if v>exons[n-1].0 {exons[n-1].1=v;} }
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
        let seg = &graph.g[graph.node(s)];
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
    fit_converged: bool, fit_optimality_gap: f64, fit_iters: usize,
    search_nonconverged: usize, search_max_gap: f64, search_bound_decisions:usize,
    initial_fit_reused:bool,
}

impl ObjRow {
    fn fit_status(&self)->&'static str {
        if self.n_selected==0 {
            if self.fit_converged {"analytic_background_only_no_supported_signal"}
            else {"infeasible_background_only_no_supported_signal"}
        } else if self.fit_converged {"converged_nonempty_signal"}
        else {"unfinished_or_infeasible_nonempty_signal"}
    }
}

/// One candidate path with its per-path features, written to {prefix}.candidates.tsv (r2dev_12) when
/// --emit-candidates is set. Independent of (λ, prior): one row per candidate path per locus.
struct CandidateRow {
    locus: String,
    chrom: String,
    strand: char,
    path: String,
    exons: String,
    ell: f64,
    feat: crate::novel_prior::CandidateFeatures,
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
#[derive(Clone)]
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
    assigned_reads: f64,
    assigned_reads_reported: f64,
    interval_delta: f64,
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
    interval_status: String,
    interval_nonconverged_fits: usize,
    interval_max_optimality_gap: f64,
    // R3 phase-6a: set when the annotated-chain catalog tier promoted this (otherwise unreported)
    // annotated call into the reported set. Always false unless `--catalog-tier on`.
    catalog_promoted: bool,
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
    assigned_reads: f64,
    theta_lo: f64,
    theta_hi: f64,
    interval_status: String,
    interval_nonconverged_fits: usize,
    interval_max_optimality_gap: f64,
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
    refine_ends: bool,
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
    interval_delta: f64,
    min_share: f64,
    novel_min_theta: f64,
    end_min_dist: f64,
    end_splice_tol: i64,
    annotated_delta_scale: f64,
    annotated_unique_read: bool,
    // R3 phase-4 read-anchored end model (E2/E3/E4).
    end_anchor: bool,
    a0_end: f64,
    end_atom_m: u32,
    end_cell_tol: i64,
    // R3 phase-5 ONT end model (N1-N5). `ont_anchored` selects it; the others are its parameters.
    ont_anchored: bool,
    k_ont: u32,
    eps_ont: f64,
    k_pa: u32,
    // R3 phase-5b: apply the N4 novel-chain re-placement (true) or keep novel chains' graph-derived
    // ends exactly as legacy (false = default `--ont-novel-ends graph`).
    ont_novel_ends_anchored: bool,
    // R3 phase-6a annotated-chain catalog tier (C5). `catalog_tier` gates it ("off"|"on"|"evidence").
    catalog_tier: bool,
    catalog_evidence: bool,
    catalog_min_count: f64,
    catalog_min_theta: f64,
    // R3 phase-7 Bayesian end model (`--end-anchor bayes`). `bayes` selects it; `bayes_pi` = π
    // (--end-prior-err); `bayes_novel_read_anchored` = novel chains re-placed by the read-anchored
    // per-call rule (true) vs kept at graph ends (false); `bayes_phat` = the run-level self-calibrated
    // p̂ model (per side, per length bin), None off the bayes path.
    bayes: bool,
    bayes_pi: f64,
    bayes_novel_read_anchored: bool,
    bayes_adaptive_target: bool,
    bayes_phat: Option<&'a BayesPhat>,
    pre_mrna_model: bool,
}

struct MassRow {
    locus: String, lambda: f64, prior: String,
    total: f64, reported: f64, unreported: f64, pre_mrna: f64, background: f64, unexplained: f64, eps: f64,
    fit_converged: bool, fit_optimality_gap: f64, nuisance_nonconverged: usize, nuisance_max_gap: f64,
    fit_status: &'static str,
}

struct LocusLayerOut {
    mass: MassRow,
    calls: Vec<LayerCall>,
    families: Vec<FamilyRow>,
    ends: Vec<EndRow>,
}

/// Disjoint elapsed-time categories within a locus; calibration and final file I/O are outside.
#[derive(Default)]
struct LocusTiming {
    candidate_generation_micros:u128, selection_setup_micros:u128, support_selection_micros:u128,
    identification_micros:u128, total_micros:u128, n_candidates:usize, selection_runs:usize, identification_runs:usize,
}
impl LocusTiming {
    fn other_micros(&self)->u128 {self.total_micros.saturating_sub(self.candidate_generation_micros+self.selection_setup_micros+self.support_selection_micros+self.identification_micros)}
}

/// One row of the column-generation diagnostics (Gate 1).
struct ColgenRow {
    locus: String,
    n_paths: f64,
    n_columns: usize,
    matrix_micros:u128, master_micros:u128, pricing_micros:u128,
    master_nonconverged: usize,
    master_max_gap: f64,
    final_master_converged: bool,
    final_master_gap: f64,
    n_annotated: usize,
    rounds: usize,
    pricing_calls: usize,
    max_states: usize,
    truncated: bool,
    termination: String,
    final_gap_valid: bool,
    final_gap: f64,
    best_rejected_gain: f64,
    repaired: usize,
    micros: u128,
    columns: Vec<String>,
}

/// Identification layer on one locus for one (λ, prior): candidates = annotated paths ∪
/// `selected` (indices into `paths`).
#[allow(clippy::too_many_arguments)]
fn identify_locus(l: &BuiltLocus, graph: &SpliceGraph, paths: &[Path], selected: &[usize], lambda: f64, prior: &str, em: &EndModel, seg_lens: &[f64], exonic_len: f64, lp: &LayerParams, cached_q:&[f64], channel:Option<&CellJitterChannel>, over_cap: bool, prior_ell: &[f64], prior_shift: f64) -> LocusLayerOut {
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
    let mut out = LocusLayerOut { calls: Vec::new(), families: Vec::new(), ends: Vec::new(), mass: MassRow { locus: l.spec.id.clone(), lambda, prior: prior.to_owned(), total: l.classes.iter().map(|c| c.count).sum(), reported:0.0, unreported:0.0, pre_mrna:0.0, background:0.0, unexplained:0.0, eps:lp.eps, fit_converged:false, fit_optimality_gap:f64::NAN, nuisance_nonconverged:0, nuisance_max_gap:0.0,fit_status:if l.classes.is_empty(){"no_reads"}else{"no_signal_candidate"} } };
    if cand_idx.is_empty() || l.classes.is_empty() {
        let lik=layer_matrix(lp.measure,em,&l.classes,&[],seg_lens,exonic_len,lp.eps,&l.graph,Some(cached_q),channel);
        let id=identify(&lik,&[],&IdentifyConfig{intervals:false,..IdentifyConfig::default()});
        out.mass.background=id.background_assigned_reads;out.mass.unexplained=id.unexplained_reads;
        out.mass.eps=id.eps;out.mass.fit_converged=id.fit_converged;out.mass.fit_optimality_gap=id.fit_optimality_gap;
        if !id.loglik.is_finite(){out.mass.fit_status="infeasible_background_only";}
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
            let lik0 = layer_matrix(lp.measure, em, &l.classes, &owned, seg_lens, exonic_len, lp.eps, &l.graph, Some(cached_q),channel);
            let sup: Vec<usize> = (0..owned.len()).collect();
            em_fit(&lik0, &sup, None, EmConfig { max_iter: 500, ..EmConfig::default() }).theta
        };
        let stats = end_stats(graph, &l.classes, l.end_support.as_deref(), &cand_paths, &null_paths, &theta0, em, seg_lens, n_total, lp.eps, lp.snap_window);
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
    let seg_of = |s: SegId| &l.graph.segments[s as usize];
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
            for (g, gp) in cand_paths.iter().enumerate() {
                if g == k {
                    continue;
                }
                let Some(idx) = gp.find_chain(&p.0) else { continue };
                containers.push(g);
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
        // r2dev_12: per-path prior threshold shift. prior_ell is indexed by the path index in `paths`;
        // cand_idx[k] maps candidate k back to it. 0 for annotated candidates and when no model is set
        // (prior_ell all zero / empty), leaving the plain threshold.
        let delta_shift = if annotated { 0.0 } else { prior_ell.get(cand_idx[k]).copied().unwrap_or(0.0) * prior_shift };
        infos.push(CandInfo { annotated, excluded, containers, rank: 0, novel_junctions: novelty[k].novel_junctions, novel_ends: novelty[k].novel_ends, delta_shift, nuisance: false });
        unconfirmed_ends.push(fragment_of.map(|(_, u)| u).unwrap_or(0));
    }

    let owned: Vec<Path> = cand_paths.iter().map(|p| (*p).clone()).collect();
    let base_lik = layer_matrix(lp.measure, em, &l.classes, &owned, seg_lens, exonic_len, lp.eps, &l.graph, Some(cached_q),channel);
    let pre_col = if lp.pre_mrna_model { pre_mrna_column(l, graph, em) } else { None };
    let sink_idx = pre_col.as_ref().map(|_| cand_paths.len());
    let lik = match pre_col.as_ref() {
        Some(col) => base_lik.with_extra_column(col),
        None => base_lik,
    };
    let mut id_infos = infos.clone();
    if sink_idx.is_some() {
        // Explicit gene-body unspliced pre-mRNA nuisance component competes directly against
        // intronic mono-exon candidates in full fit and leave-one-out LRTs, while never entering
        // transcript families or suppressing real transcripts' unique read counts.
        id_infos.push(CandInfo { nuisance: true, ..CandInfo::default() });
    }
    let cfg = IdentifyConfig { delta: bic * lp.delta_mult, ebic_gamma: lp.ebic_gamma, link_min_reads: lp.link_min_reads, min_unique: lp.min_unique, intervals: lp.intervals, interval_delta: lp.interval_delta, min_share: lp.min_share, novel_min_theta: lp.novel_min_theta, annotated_delta_scale: lp.annotated_delta_scale, annotated_unique_read: lp.annotated_unique_read, ..IdentifyConfig::default() };
    // v0.2: In guided loci (n_ann > 0), a short combinatorial unannotated candidate with zero
    // unique reads can absorb 5'-truncated reads during the full fit, fail its novel-prior bar
    // (tier == TIER_NONE), yet stay in the support and silence annotated transcripts to lrt == 0.
    // Drop rejected zero-unique unannotated ghosts and run one clean refit on the remaining set.
    let has_ann_and_novel = n_ann > 0 && cand_paths.len() > n_ann;
    let pass1_cfg = if has_ann_and_novel && cfg.intervals {
        IdentifyConfig { intervals: false, ..cfg }
    } else {
        cfg
    };
    let mut id = identify(&lik, &id_infos, &pass1_cfg);
    let mut dropped_ghost = vec![false; cand_paths.len()];
    if has_ann_and_novel {
        let has_ann_compat = (0..n_ann).any(|k| !infos[k].excluded && id.n_compatible[k] > 0.0);
        if has_ann_compat {
            let mut any_dropped = false;
            for k in n_ann..cand_paths.len() {
                if !infos[k].excluded
                    && id.n_compatible[k] > 0.0
                    && id.tier[k] == TIER_NONE
                    && id.n_unique[k] < cfg.min_unique
                {
                    dropped_ghost[k] = true;
                    any_dropped = true;
                }
            }
            if any_dropped {
                let mut kept: Vec<usize> = Vec::with_capacity(cand_paths.len());
                let mut old_to_new: Vec<Option<usize>> = vec![None; cand_paths.len()];
                for k in 0..cand_paths.len() {
                    if !dropped_ghost[k] {
                        old_to_new[k] = Some(kept.len());
                        kept.push(k);
                    }
                }
                let kept_owned: Vec<Path> = kept.iter().map(|&k| owned[k].clone()).collect();
                let mut kept_infos: Vec<CandInfo> = kept.iter().map(|&k| {
                    let mut ci = infos[k].clone();
                    ci.containers = ci.containers.iter().filter_map(|&g| old_to_new[g]).collect();
                    ci
                }).collect();
                let kept_base = layer_matrix(lp.measure, em, &l.classes, &kept_owned, seg_lens, exonic_len, lp.eps, &l.graph, Some(cached_q), channel);
                let kept_sink_new = pre_col.as_ref().map(|_| kept.len());
                let kept_lik = match pre_col.as_ref() {
                    Some(col) => {
                        kept_infos.push(CandInfo { nuisance: true, ..CandInfo::default() });
                        kept_base.with_extra_column(col)
                    }
                    None => kept_base,
                };
                let id2 = identify(&kept_lik, &kept_infos, &cfg);
                let np = id_infos.len();
                id.fit_converged = id2.fit_converged;
                id.fit_optimality_gap = id2.fit_optimality_gap;
                id.nuisance_nonconverged = id2.nuisance_nonconverged;
                id.nuisance_max_gap = id2.nuisance_max_gap;
                id.theta = vec![0.0; np];
                id.theta_reported = vec![0.0; np];
                id.assigned_reads = vec![0.0; np];
                id.assigned_reads_reported = vec![0.0; np];
                id.background_assigned_reads = id2.background_assigned_reads;
                id.nuisance_assigned_reads = id2.nuisance_assigned_reads;
                id.unreported_assigned_reads = id2.unreported_assigned_reads;
                id.unexplained_reads = id2.unexplained_reads;
                id.eps = id2.eps;
                id.lrt = vec![f64::NAN; np];
                id.tier = vec![TIER_NONE; np];
                id.family = vec![None; np];
                id.n_unique = vec![0.0; np];
                id.loglik = id2.loglik;
                id.delta = id2.delta;
                id.by_share = vec![false; np];
                id.theta_lo = vec![f64::NAN; np];
                id.theta_hi = vec![f64::NAN; np];
                id.interval_delta = id2.interval_delta;
                id.interval_status = vec!["not_computed".into(); np];
                id.interval_nonconverged_fits = vec![0; np];
                id.interval_max_optimality_gap = vec![f64::NAN; np];
                let copy_slot = |id: &mut isobath_solve::Identification, old_k: usize, new_k: usize| {
                    id.theta[old_k] = id2.theta[new_k];
                    id.theta_reported[old_k] = id2.theta_reported[new_k];
                    id.assigned_reads[old_k] = id2.assigned_reads[new_k];
                    id.assigned_reads_reported[old_k] = id2.assigned_reads_reported[new_k];
                    id.lrt[old_k] = id2.lrt[new_k];
                    id.tier[old_k] = id2.tier[new_k];
                    id.family[old_k] = id2.family[new_k];
                    id.n_unique[old_k] = id2.n_unique[new_k];
                    id.n_compatible[old_k] = id2.n_compatible[new_k];
                    id.by_share[old_k] = id2.by_share[new_k];
                    id.theta_lo[old_k] = id2.theta_lo[new_k];
                    id.theta_hi[old_k] = id2.theta_hi[new_k];
                    id.interval_status[old_k] = id2.interval_status[new_k].clone();
                    id.interval_nonconverged_fits[old_k] = id2.interval_nonconverged_fits[new_k];
                    id.interval_max_optimality_gap[old_k] = id2.interval_max_optimality_gap[new_k];
                };
                for (new_k, &old_k) in kept.iter().enumerate() {
                    copy_slot(&mut id, old_k, new_k);
                }
                if let (Some(old_s), Some(new_s)) = (sink_idx, kept_sink_new) {
                    copy_slot(&mut id, old_s, new_s);
                }
                let remap_idx = |m: usize| -> usize {
                    if Some(m) == kept_sink_new { sink_idx.unwrap() } else { kept[m] }
                };
                id.families = id2.families.into_iter().map(|mut f| {
                    f.members = f.members.into_iter().map(remap_idx).collect();
                    f.representative = remap_idx(f.representative);
                    f
                }).collect();
            } else if cfg.intervals && !pass1_cfg.intervals {
                id = identify(&lik, &id_infos, &cfg);
            }
        } else if cfg.intervals && !pass1_cfg.intervals {
            id = identify(&lik, &id_infos, &cfg);
        }
    }
    // Renormalize `theta_reported` over real transcripts so mature isoform shares exclude the
    // nuisance unspliced pre-mRNA component (its assigned reads are already accounted as
    // background inside `identify`).
    if let Some(sidx) = sink_idx {
        let mature_scale = (1.0 - id.theta[sidx]).max(1e-9);
        if id.theta[sidx] > 0.0 {
            for k in 0..cand_paths.len() {
                id.theta_reported[k] = (id.theta_reported[k] / mature_scale).min(1.0);
            }
        }
    }
    // R4.2: BIC-penalized same-intron-chain end-profile rescue for singleton annotated loci.
    // On a singleton locus (support = {p}, empty null = pure GraphWalkBackground q), an annotated
    // transcript whose biological 5'/3' ends are shifted (APA or annotation jitter) can lose to q
    // under rigid annotated corners before bayes_end_redecision runs. Profiling (TSS in first exon,
    // TES in last exon) strictly preserves the intron chain and charges 0.5*ln(N) per shifted end.
    if n_total > 0.0 {
        let active_cands: Vec<usize> = (0..cand_paths.len())
            .filter(|&i| !infos[i].excluded && !dropped_ghost[i] && id.n_compatible[i] > 0.0)
            .collect();
        if active_cands.len() == 1 {
            let k = active_cands[0];
            let unique_ok = id.n_unique[k] >= cfg.min_unique
                || (infos[k].annotated && !cfg.annotated_unique_read);
            if infos[k].annotated && id.tier[k] == TIER_NONE && unique_ok {
                // Exact 1-D strictly concave nested-epsilon singleton LRT:
                // H1: (1 - e) * L_{c,k} + e * q_c for e in [lp.eps, 1.0] vs H0: q_c (e = 1.0).
                // Prevents asymmetric empty-null promotion (e: lp.eps -> 1.0) from penalizing a
                // real annotated singleton on long interior-truncated transcripts or loci with an
                // unselected withheld sibling, while charging 0.5*ln(N) for the free parameter e.
                let bar = id.delta * cfg.annotated_delta_scale;
                if let Some((e_star, nested_lrt)) = nested_eps_singleton_lrt(&lik, k, lp.eps, n_total) {
                    if nested_lrt > bar {
                        id.tier[k] = TIER_IDENTIFIED;
                        id.lrt[k] = nested_lrt;
                        id.theta[k] = 1.0;
                        id.theta_reported[k] = 1.0;
                        id.eps = e_star;
                        let mut unit = vec![0.0; lik.n_paths()];
                        unit[k] = 1.0;
                        let (ar, bg, unexp) = isobath_solve::posterior_read_counts(&lik, &unit, e_star);
                        id.assigned_reads[k] = ar[k];
                        id.assigned_reads_reported[k] = ar[k];
                        id.unreported_assigned_reads = 0.0;
                        id.nuisance_assigned_reads = 0.0;
                        id.background_assigned_reads = bg;
                        id.unexplained_reads = unexp;
                    }
                }
            }
            if infos[k].annotated && id.tier[k] == TIER_NONE && unique_ok {
                let sub_cands = same_chain_profile_subpaths(graph, cand_paths[k], &l.classes);
                if !sub_cands.is_empty() {
                    let sub_paths: Vec<Path> = sub_cands.iter().map(|(sp, _)| sp.clone()).collect();
                    let sub_lik = layer_matrix(lp.measure, em, &l.classes, &sub_paths, seg_lens, exonic_len, lp.eps, &l.graph, Some(cached_q), channel);
                    let null_ll = isobath_solve::loglik_eps(&sub_lik, &vec![0.0; sub_paths.len()], 1.0);
                    let guard = |ll: f64| 256.0 * f64::EPSILON * (1.0 + ll.abs() + n_total);
                    let null_upper = if null_ll.is_finite() { null_ll + guard(null_ll) } else { null_ll };
                    let end_bic = 0.5 * n_total.max(2.0).ln();
                    let mut best: Option<(usize, f64)> = None;
                    let mut unit = vec![0.0; sub_paths.len()];
                    for (m, &(_, n_shifted)) in sub_cands.iter().enumerate() {
                        unit[m] = 1.0;
                        let full_ll = isobath_solve::loglik_eps(&sub_lik, &unit, lp.eps);
                        unit[m] = 0.0;
                        if !full_ll.is_finite() { continue; }
                        let raw_lrt = if null_upper == f64::NEG_INFINITY {
                            f64::INFINITY
                        } else if null_upper.is_finite() {
                            full_ll - guard(full_ll) - null_upper
                        } else {
                            continue;
                        };
                        let prof_lrt = raw_lrt - (n_shifted as f64) * end_bic;
                        if best.is_none_or(|(_, bl)| prof_lrt > bl) {
                            best = Some((m, prof_lrt));
                        }
                    }
                    let bar = id.delta * cfg.annotated_delta_scale;
                    if let Some((best_m, best_lrt)) = best {
                        if best_lrt > bar {
                            id.tier[k] = TIER_IDENTIFIED;
                            id.lrt[k] = best_lrt;
                            id.theta[k] = 1.0;
                            id.theta_reported[k] = 1.0;
                            unit[best_m] = 1.0;
                            let (ar, bg, unexp) = isobath_solve::posterior_read_counts(&sub_lik, &unit, lp.eps);
                            id.assigned_reads[k] = ar[best_m];
                            id.assigned_reads_reported[k] = ar[best_m];
                            id.unreported_assigned_reads = 0.0;
                            id.nuisance_assigned_reads = 0.0;
                            id.background_assigned_reads = bg;
                            id.unexplained_reads = unexp;
                        }
                    }
                }
            }
        }
    }
    let fit_status=if n_total==0.0 {"no_reads"}
        else if !infos.iter().enumerate().any(|(i,c)|!c.excluded && !dropped_ghost[i] && id.n_compatible[i]>0.0) {
            if id.loglik.is_finite(){"no_signal_candidate"}else{"infeasible_background_only"}
        }
        else if !id.loglik.is_finite() {"infeasible"}
        else if id.fit_converged {"converged"} else {"iteration_limit"};
    out.mass = MassRow { locus:l.spec.id.clone(), lambda, prior:prior.to_owned(), total:n_total, reported:id.assigned_reads_reported.iter().sum(), unreported:id.unreported_assigned_reads, pre_mrna:id.nuisance_assigned_reads, background:id.background_assigned_reads, unexplained:id.unexplained_reads, eps:id.eps, fit_converged:id.fit_converged, fit_optimality_gap:id.fit_optimality_gap, nuisance_nonconverged:id.nuisance_nonconverged, nuisance_max_gap:id.nuisance_max_gap,fit_status };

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
            exons: {
                // W2c: an annotated transcript whose micro-intron was collapsed for the graph is
                // emitted with its original annotated coordinates (verbatim), not the collapsed path.
                let original = cand_ann[k].as_ref().and_then(|id| l.annotated_original_exons.as_ref()
                    .and_then(|m| m.iter().find(|(i, _)| i == id)).map(|(_, ex)| ex.clone()));
                let mut e = original.unwrap_or_else(|| path_to_exons(graph, p));
                if lp.refine_ends { refine_ends(&mut e, &l.end_refine); refine_from_reads(&mut e, p, l.end_refinements.as_deref().expect("validated endpoint refinement metadata"), l.spec.strand != '-'); } e },
            annotated_id: cand_ann[k].clone(),
            in_selection: selected.contains(&cand_idx[k]),
            excluded: infos[k].excluded,
            tier: id.tier[k],
            lrt: id.lrt[k],
            theta: id.theta[k],
            theta_reported: id.theta_reported[k],
            assigned_reads: id.assigned_reads[k],
            assigned_reads_reported: id.assigned_reads_reported[k],
            interval_delta: id.interval_delta,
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
            interval_status: id.interval_status[k].clone(),
            interval_nonconverged_fits: id.interval_nonconverged_fits[k],
            interval_max_optimality_gap: id.interval_max_optimality_gap[k],
            catalog_promoted: false,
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
            assigned_reads: f.assigned_reads,
            theta_lo: f.theta_lo,
            theta_hi: f.theta_hi,
            interval_status: id.interval_status[f.representative].clone(),
            interval_nonconverged_fits: id.interval_nonconverged_fits[f.representative],
            interval_max_optimality_gap: id.interval_max_optimality_gap[f.representative],
        });
    }
    // R3 phase-4: read-anchored end re-decision (E2/E3/E4). No-op under --end-anchor legacy.
    if lp.end_anchor {
        read_anchored_end_redecision(l, graph, lp, false, &mut out.calls);
    }
    // R3 phase-5: ONT end re-decision (N1-N4) on RAW assigned read termini. Only under
    // --end-anchor ont-anchored; a separate, platform-specific rule from the PacBio path above.
    if lp.ont_anchored {
        ont_end_redecision(l, graph, lp.eps, lp, &mut out.calls);
    }
    // R3 phase-7: Bayesian end re-decision (B1-B3) on RAW assigned termini with the self-calibrated
    // p̂ and prior π. Only under --end-anchor bayes. Known chains: B1/B2/B3. Novel chains: the
    // read-anchored per-call rule (default) or graph-derived (`--bayes-novel-ends graph`).
    if lp.bayes {
        if lp.bayes_novel_read_anchored {
            read_anchored_end_redecision(l, graph, lp, true, &mut out.calls);
        }
        bayes_end_redecision(l, graph, lp, &mut out.calls);
    }
    // R3 phase-6a: annotated-chain catalog tier (C5). Applied last, after both end-redecision passes,
    // so promoted paths carry their final fitted ends. It never runs under `--catalog-tier off`, so
    // the OFF path is bit-identical to r3dev_17b.
    if lp.catalog_tier {
        if lp.catalog_evidence {
            apply_catalog_tier_evidence(l, graph, &mut out.calls, lp.catalog_min_count, lp.catalog_min_theta);
        } else {
            apply_catalog_tier(&mut out.calls, lp.catalog_min_count, lp.catalog_min_theta);
        }
    }
    out
}

/// R3 phase-6a annotated-chain catalog tier (C5, the shipped ∪ catalog superset from ledger
/// "R3 ONT identification calibration"). Promote to the reported set every annotated chain in the
/// fitted support that is (a) not already reported (its tier is not identified/representative — i.e.
/// a member, none, or excluded candidate), (b) has a full-fit assigned read count >= `min_count`,
/// and (c) has full-fit theta >= `min_theta`. This is a SUPERSET rule: the shipped
/// identified/representative calls are never dropped or altered in their own reported value except
/// for the member-view rebalance below.
///
/// Reporting of a promoted path: it is emitted at its own fitted ends (its `exons`, unchanged by this
/// pass) with its OWN full-fit count and theta — `assigned_reads_reported`/`theta_reported` are set
/// to the path's own `assigned_reads`/`theta`, exactly the counterfactual's per-path `own` values,
/// not any family-pooled total. Its `tier` field is intentionally left as-is (member/none) so the
/// later `dedup_reported` pass — which only ever touches identified/representative calls — never sees
/// a promoted path; `catalog_promoted` is the reporting flag the writer keys on.
///
/// Member-view conservation: the binary's family pooling makes a reported representative's reported
/// count the sum of its family members' own counts. When a MEMBER is promoted out to report its own
/// count, that own count is subtracted from its family representative's reported count, so each read
/// is still counted exactly once (member-view totals conserved). A promoted NONE/EXCLUDED path
/// carries no family (it was never pooled into a representative), so its own count is previously
/// unreported competitor mass surfaced without any double counting.
fn apply_catalog_tier(calls: &mut [LayerCall], min_count: f64, min_theta: f64) {
    let reported = |t: u8| t == TIER_IDENTIFIED || t == TIER_REPRESENTATIVE;
    // family index -> call index of its reported representative (one per family).
    let mut fam_rep: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for (i, c) in calls.iter().enumerate() {
        if reported(c.tier) && !c.excluded {
            if let Some(f) = c.family { fam_rep.entry(f).or_insert(i); }
        }
    }
    let promote: Vec<usize> = calls.iter().enumerate()
        .filter(|(_, c)| !reported(c.tier)
            && c.annotated_id.is_some()
            && c.assigned_reads >= min_count
            && c.theta >= min_theta)
        .map(|(i, _)| i)
        .collect();
    for &i in &promote {
        let own = calls[i].assigned_reads;
        let is_member = calls[i].tier == TIER_MEMBER;
        let fam = calls[i].family;
        calls[i].assigned_reads_reported = own;
        calls[i].theta_reported = calls[i].theta;
        calls[i].catalog_promoted = true;
        if is_member {
            if let Some(f) = fam {
                if let Some(&ri) = fam_rep.get(&f) {
                    if ri != i { calls[ri].assigned_reads_reported -= own; }
                }
            }
        }
    }
}

/// R4 WS2 evidence-gated annotated-chain catalog tier (`--catalog-tier evidence`).
/// Promotes an unreported annotated chain only when every intron has >=2 raw supporting reads AND
/// every consecutive intron pair is co-spanned by >=1 read, preventing promotion of unexpressed
/// decoy annotations while recovering genuine fragmented ONT isoforms.
fn apply_catalog_tier_evidence(
    l: &BuiltLocus,
    graph: &SpliceGraph,
    calls: &mut [LayerCall],
    min_count: f64,
    min_theta: f64,
) {
    use isobath_graph::EdgeKind;
    let is_jxn = |u: isobath_graph::SegId, v: isobath_graph::SegId| {
        matches!(graph.edge_kind(u, v), Some(EdgeKind::Junction { .. }))
    };
    let mut jxn_reads: FxHashMap<isobath_graph::JxnEdge, f64> = FxHashMap::default();
    let mut pair_reads: FxHashMap<isobath_graph::JxnPair, f64> = FxHashMap::default();
    for c in &l.classes {
        let jxns: Vec<(isobath_graph::SegId, isobath_graph::SegId)> = c
            .chain
            .windows(2)
            .filter(|w| is_jxn(w[0], w[1]))
            .map(|w| (w[0], w[1]))
            .collect();
        for &j in &jxns {
            *jxn_reads.entry(j).or_insert(0.0) += c.count;
        }
        for pw in jxns.windows(2) {
            *pair_reads.entry((pw[0], pw[1])).or_insert(0.0) += c.count;
        }
    }
    let reported = |t: u8| t == TIER_IDENTIFIED || t == TIER_REPRESENTATIVE;
    let mut fam_rep: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for (i, c) in calls.iter().enumerate() {
        if reported(c.tier) && !c.excluded {
            if let Some(f) = c.family { fam_rep.entry(f).or_insert(i); }
        }
    }
    let promote: Vec<usize> = calls.iter().enumerate()
        .filter(|(_, c)| {
            if reported(c.tier) || c.annotated_id.is_none() || c.assigned_reads < min_count || c.theta < min_theta {
                return false;
            }
            let jxns: Vec<(isobath_graph::SegId, isobath_graph::SegId)> = c
                .path
                .0
                .windows(2)
                .filter(|w| is_jxn(w[0], w[1]))
                .map(|w| (w[0], w[1]))
                .collect();
            if jxns.is_empty() {
                return c.n_unique >= 1.0;
            }
            let all_jxns_ok = jxns.iter().all(|j| jxn_reads.get(j).copied().unwrap_or(0.0) >= 2.0);
            let all_pairs_ok = jxns.windows(2).all(|pw| pair_reads.get(&(pw[0], pw[1])).copied().unwrap_or(0.0) >= 1.0);
            all_jxns_ok && all_pairs_ok
        })
        .map(|(i, _)| i)
        .collect();
    for &i in &promote {
        let own = calls[i].assigned_reads;
        let is_member = calls[i].tier == TIER_MEMBER;
        let fam = calls[i].family;
        calls[i].assigned_reads_reported = own;
        calls[i].theta_reported = calls[i].theta;
        calls[i].catalog_promoted = true;
        if is_member {
            if let Some(f) = fam {
                if let Some(&ri) = fam_rep.get(&f) {
                    if ri != i { calls[ri].assigned_reads_reported -= own; }
                }
            }
        }
    }
}

/// Genomic introns (donor, acceptor) of a segment path, from segment coordinates (gap detection).
pub(crate) fn seg_path_introns(path: &[SegId], seg_lo: &FxHashMap<SegId, (i64, i64)>) -> Vec<(i64, i64)> {
    let mut iv: Vec<(i64, i64)> = path.iter().filter_map(|s| seg_lo.get(s).copied()).collect();
    iv.sort_unstable();
    let mut out = Vec::new();
    for w in iv.windows(2) {
        if w[1].0 > w[0].1 {
            out.push((w[0].1, w[1].0));
        }
    }
    out
}

/// Is `sub` an exact match or a contiguous sub-run of `sup`?
pub(crate) fn is_contig_sub(sub: &[(i64, i64)], sup: &[(i64, i64)]) -> bool {
    if sub.is_empty() { return true; }
    if sub.len() > sup.len() { return false; }
    sup.windows(sub.len()).any(|w| w == sub)
}

/// Accumulated genomic read-ends of one chain: pos -> (weight, polyA weight), plus totals.
struct ChainEnds {
    left: FxHashMap<i64, (f64, f64)>,
    right: FxHashMap<i64, (f64, f64)>,
    n: f64,
    m_left: f64,
    m_right: f64,
}
impl ChainEnds {
    fn near(map: &FxHashMap<i64, (f64, f64)>, p: i64, tol: i64) -> f64 {
        map.iter().filter(|(&q, _)| (q - p).abs() <= tol).map(|(_, &(w, _))| w).sum()
    }
    fn left_near(&self, p: i64, tol: i64) -> f64 { Self::near(&self.left, p, tol) }
    fn right_near(&self, p: i64, tol: i64) -> f64 { Self::near(&self.right, p, tol) }
}

/// One candidate end atom on a side: (pos, pileup incl. a0 prior for annotated, has_read).
#[derive(Clone, Copy)]
struct EndAtom { pos: i64, pileup: f64, has_read: bool }

/// Collapse a single-linkage cluster of read-end cells to (mode position, total weight, polyA weight).
fn collapse_cluster(cells: &[(i64, f64, f64)]) -> (i64, f64, f64) {
    let pos = cells.iter().max_by(|a, b| a.1.partial_cmp(&b.1).unwrap()).map(|c| c.0).unwrap_or(0);
    let w: f64 = cells.iter().map(|c| c.1).sum();
    let pa: f64 = cells.iter().map(|c| c.2).sum();
    (pos, w, pa)
}

/// Candidate end atoms on one side: read clusters ∪ annotated ends; a read cluster within `tol` of an
/// annotated end merges into it (annotated position kept), and every annotated end carries an a0-read
/// prior. `has_read` is true only when >=1 real read supports the atom.
fn build_atoms(read_clusters: &[(i64, f64, f64)], ann: &[i64], tol: i64, a0: f64) -> Vec<EndAtom> {
    let mut atoms: Vec<EndAtom> = Vec::new();
    let mut ann_read: FxHashMap<i64, f64> = FxHashMap::default();
    let mut used = vec![false; read_clusters.len()];
    for (i, &(pos, w, _pa)) in read_clusters.iter().enumerate() {
        if let Some(&ap) = ann.iter().min_by_key(|&&ap| (ap - pos).abs()) {
            if (ap - pos).abs() <= tol {
                *ann_read.entry(ap).or_insert(0.0) += w;
                used[i] = true;
            }
        }
    }
    for &ap in ann {
        let r = ann_read.get(&ap).copied().unwrap_or(0.0);
        atoms.push(EndAtom { pos: ap, pileup: r + a0, has_read: r >= 1.0 });
    }
    for (i, &(pos, w, _pa)) in read_clusters.iter().enumerate() {
        if !used[i] {
            atoms.push(EndAtom { pos, pileup: w, has_read: w >= 1.0 });
        }
    }
    atoms
}

/// R3 phase-4 E2/E3/E4: re-decide the ends of every already-reported chain from the reads assigned to
/// it, with the annotation as a prior. Chain existence, pricing and the fit are untouched. Operates on
/// the finished `calls` of one locus/operating point: for each reported (identified/representative)
/// intron chain it selects which of the chain's already-generated end-variant paths (A5(c) x A3(c)) to
/// report — promoting the read-anchored variant(s) that pass the gate and demoting the annotated-end
/// variant when a clearly read-supported end wins — preserving the chain's reported mass. Only runs
/// under --end-anchor read-anchored (legacy leaves `calls` untouched: bit-identical to r2dev_16).
fn read_anchored_end_redecision(
    l: &BuiltLocus,
    graph: &SpliceGraph,
    lp: &LayerParams,
    novel_only: bool,
    calls: &mut [LayerCall],
) {
    let forward = l.spec.strand == '+';
    let tol = lp.end_cell_tol;
    let a0 = lp.a0_end;
    let m = lp.end_atom_m as f64;
    let seg_lo: FxHashMap<SegId, (i64, i64)> = l.graph.segments.iter().map(|s| (s.id, (s.start, s.end))).collect();
    let reported_tier = |t: u8| t == TIER_IDENTIFIED || t == TIER_REPRESENTATIVE;

    // Group call indices by intron chain (genomic). Skip mono.
    let mut groups: std::collections::BTreeMap<Vec<(i64, i64)>, Vec<usize>> = Default::default();
    for (i, c) in calls.iter().enumerate() {
        let k = intron_chain(&c.exons);
        if k.is_empty() { continue; }
        groups.entry(k).or_default().push(i);
    }
    // Reported chains and their reported theta (for splitting shared classes).
    let mut chain_rep: Vec<(Vec<(i64, i64)>, f64)> = Vec::new();
    for (k, idxs) in &groups {
        let t: f64 = idxs.iter().filter(|&&i| reported_tier(calls[i].tier) && !calls[i].excluded)
            .map(|&i| calls[i].theta_reported.max(0.0)).sum();
        if t > 0.0 { chain_rep.push((k.clone(), t)); }
    }
    if chain_rep.is_empty() { return; }
    let chain_bounds: Vec<(i64, i64)> = chain_rep.iter().map(|(k, _)| (k[0].0, k[k.len() - 1].1)).collect();

    // Assign classes to compatible reported chains, accumulating per-chain end pile-ups.
    let mut acc: FxHashMap<usize, ChainEnds> = FxHashMap::default();
    for c in &l.classes {
        let ci = seg_path_introns(&c.chain, &seg_lo);
        let comp: Vec<usize> = (0..chain_rep.len()).filter(|&i| is_contig_sub(&ci, &chain_rep[i].0)).collect();
        if comp.is_empty() { continue; }
        let tot_theta: f64 = comp.iter().map(|&i| chain_rep[i].1).sum();
        for &idx in &comp {
            let w = if comp.len() == 1 { c.count }
                else if tot_theta > 0.0 { c.count * chain_rep[idx].1 / tot_theta }
                else { c.count / comp.len() as f64 };
            let (first_donor, last_acc) = chain_bounds[idx];
            let e = acc.entry(idx).or_insert_with(|| ChainEnds { left: FxHashMap::default(), right: FxHashMap::default(), n: 0.0, m_left: 0.0, m_right: 0.0 });
            e.n += w;
            let pa = if c.polya { w } else { 0.0 };
            if c.gstart_q < first_donor {
                let extra = if !forward { pa } else { 0.0 }; // genomic-left is 3' on minus strand
                let cell = e.left.entry(c.gstart_q).or_insert((0.0, 0.0));
                cell.0 += w + extra; cell.1 += pa; e.m_left += w + extra;
            }
            if c.gend_q > last_acc {
                let extra = if forward { pa } else { 0.0 }; // genomic-right is 3' on plus strand
                let cell = e.right.entry(c.gend_q).or_insert((0.0, 0.0));
                cell.0 += w + extra; cell.1 += pa; e.m_right += w + extra;
            }
        }
    }

    let link = (lp.end_cell_tol / 2).max(1);
    let cluster = |cells: &FxHashMap<i64, (f64, f64)>| -> Vec<(i64, f64, f64)> {
        let mut v: Vec<(i64, f64, f64)> = cells.iter().map(|(&p, &(w, pa))| (p, w, pa)).collect();
        v.sort_unstable_by_key(|x| x.0);
        let mut out: Vec<(i64, f64, f64)> = Vec::new();
        let mut cur: Vec<(i64, f64, f64)> = Vec::new();
        for x in v {
            if let Some(last) = cur.last() { if x.0 - last.0 > link { out.push(collapse_cluster(&cur)); cur.clear(); } }
            cur.push(x);
        }
        if !cur.is_empty() { out.push(collapse_cluster(&cur)); }
        out
    };
    let sum_intron: i64 = 0; // placeholder, per-chain below
    let _ = sum_intron;

    for (cidx, (k, _)) in chain_rep.iter().enumerate() {
        let idxs = &groups[k];
        let Some(e) = acc.get(&cidx) else { continue };
        if e.n <= 0.0 { continue; }
        // Full-length read atom per side of the chain (outermost read-supported cluster): the target for
        // an end the reads do not corroborate.
        let mut ann_left: Vec<i64> = Vec::new();
        let mut ann_right: Vec<i64> = Vec::new();
        for (_tid, ap) in &l.annotated_paths {
            let ex = path_to_exons(graph, ap);
            if ex.len() >= 2 && intron_chain(&ex) == *k { ann_left.push(ex[0].0); ann_right.push(ex.last().unwrap().1); }
        }
        // R3 phase-7: when called from the bayes path with `novel_only`, re-place only NOVEL chains
        // (no annotated transcript shares this intron chain); known chains are re-decided by B1–B3.
        if novel_only && !(ann_left.is_empty() && ann_right.is_empty()) { continue; }
        let left_atoms = build_atoms(&cluster(&e.left), &ann_left, tol, a0);
        let right_atoms = build_atoms(&cluster(&e.right), &ann_right, tol, a0);
        let reference = |atoms: &[EndAtom], leftmost: bool| -> Option<i64> {
            let strong: Vec<&EndAtom> = atoms.iter().filter(|a| a.has_read && a.pileup >= m).collect();
            let with_read: Vec<&EndAtom> = atoms.iter().filter(|a| a.has_read).collect();
            let pool = if !strong.is_empty() { strong } else if !with_read.is_empty() { with_read } else { return None };
            Some(if leftmost { pool.iter().min_by_key(|a| a.pos).unwrap().pos } else { pool.iter().max_by_key(|a| a.pos).unwrap().pos })
        };
        let ref_left = reference(&left_atoms, true);
        let ref_right = reference(&right_atoms, false);
        // R3 phase-4b (per-call): re-place EACH reported transcript's ends independently. Keep an end when
        // the reads assigned to the chain corroborate it (>= 1 read within the 50-bp scorer cell) -- this
        // covers every exact-annotation (J-0) end and genuine APA end, so the chain's transcript count and
        // the J-0 output are untouched. Move only ends the reads do NOT support (jittered annotated ends)
        // to the chain's full-length read atom. Same-chain duplicates that result are merged by
        // dedup_reported at report time. Replaces the r3dev_06 promote-existing-only rule (which left 73%
        // of jittered ends at the annotation because no candidate path was generated). Abundance unchanged.
        for &vi in idxs {
            if !reported_tier(calls[vi].tier) || calls[vi].excluded { continue; }
            let cl = calls[vi].exons[0].0;
            let cr = calls[vi].exons.last().unwrap().1;
            let newl = if e.left_near(cl, tol) >= 1.0 { cl } else if let Some(r) = ref_left { r } else { cl };
            let newr = if e.right_near(cr, tol) >= 1.0 { cr } else if let Some(r) = ref_right { r } else { cr };
            if newl == cl && newr == cr { continue; }
            let ex = &mut calls[vi].exons;
            let nlast = ex.len() - 1;
            if newl < ex[0].1 && newr > ex[nlast].0 { ex[0].0 = newl; ex[nlast].1 = newr; }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// R3 phase-5 ONT end model (N1-N5). A different, platform-specific end rule from the PacBio
// read-anchored path: it works on RAW assigned read termini (not Isobath's quantized observation
// cells, which drop the outermost full-length reads an ONT rule needs, ledger step-0 Q3), and it is
// per-side independent because ONT reads reach the two true ends independently but a single read
// spans both only ~12% of the time (step-0 Q4). Keeps the annotation as a genuine prior (N1/N3-5'),
// so exact annotation (J-0) is preserved, and overrides it toward the outermost adequately-supported
// read terminus with a coverage-drop / poly(A) test under jitter (N2/N3-3'/N4).
// ---------------------------------------------------------------------------------------------
/// A raw genomic read terminus assigned to a chain on one genomic side, with its theta-split weight
/// and the read's 3' poly(A) flag (meaningful only on whichever genomic side is the transcript's 3').
pub(crate) struct OntTerm { pub pos: i64, pub w: f64, pub polya: bool }

/// Weight of termini strictly more OUTWARD than `p` (= per-base assigned coverage at the base just
/// outside a cluster at `p`; `outward_hi` = outward is the higher genomic coordinate).
fn ont_cov_beyond(terms: &[OntTerm], p: i64, outward_hi: bool) -> f64 {
    terms.iter().filter(|t| if outward_hi { t.pos > p } else { t.pos < p }).map(|t| t.w).sum()
}
/// Weight (poly(A) only when `pa_only`) within +/- win/2 of `p` (a 50-bp support window).
fn ont_win_wt(terms: &[OntTerm], p: i64, win: i64, pa_only: bool) -> f64 {
    let h = win / 2;
    terms.iter().filter(|t| (t.pos - p).abs() <= h && (!pa_only || t.polya)).map(|t| t.w).sum()
}
/// Peak position within +/- win/2 of `p` (the terminus carrying the most weight; ties -> smaller pos).
fn ont_win_mode(terms: &[OntTerm], p: i64, win: i64, pa_only: bool) -> i64 {
    let h = win / 2;
    let mut agg: FxHashMap<i64, f64> = FxHashMap::default();
    for t in terms.iter().filter(|t| (t.pos - p).abs() <= h && (!pa_only || t.polya)) { *agg.entry(t.pos).or_insert(0.0) += t.w; }
    agg.into_iter().max_by(|a, b| a.1.partial_cmp(&b.1).unwrap().then(b.0.cmp(&a.0))).map(|x| x.0).unwrap_or(p)
}
/// Distinct candidate positions, OUTERMOST first.
fn ont_ordered(terms: &[OntTerm], outward_hi: bool) -> Vec<i64> {
    let mut ps: Vec<i64> = terms.iter().map(|t| t.pos).collect();
    ps.sort_unstable(); ps.dedup();
    if outward_hi { ps.reverse(); }
    ps
}
/// N2/N4 support-with-coverage-drop: the OUTERMOST position whose 50-bp window holds >= k_ont reads
/// AND whose coverage beyond it is <= eps * plateau (an end of the span, not an interior pile-up).
fn ont_select_end(terms: &[OntTerm], outward_hi: bool, plateau: f64, k_ont: f64, eps: f64, win: i64) -> Option<i64> {
    for p in ont_ordered(terms, outward_hi) {
        if ont_win_wt(terms, p, win, false) >= k_ont && ont_cov_beyond(terms, p, outward_hi) <= eps * plateau {
            return Some(ont_win_mode(terms, p, win, false));
        }
    }
    None
}
/// N3/N4 poly(A) end: the OUTERMOST position whose 50-bp window holds >= k_pa poly(A) reads.
fn ont_select_polya(terms: &[OntTerm], outward_hi: bool, k_pa: f64, win: i64) -> Option<i64> {
    for p in ont_ordered(terms, outward_hi) {
        if ont_win_wt(terms, p, win, true) >= k_pa { return Some(ont_win_mode(terms, p, win, true)); }
    }
    None
}
/// The full per-side rule (N1-N4). Returns Some(new genomic pos) or None (keep the reported boundary).
#[allow(clippy::too_many_arguments)]
fn ont_decide(terms: &[OntTerm], ann: Option<i64>, is_three_prime: bool, outward_hi: bool,
    tol: i64, win: i64, k_ont: f64, k_pa: f64, eps: f64) -> Option<i64> {
    if terms.is_empty() { return None; }
    let plateau: f64 = terms.iter().map(|t| t.w).sum();
    match ann {
        Some(a) => {
            // N1: an assigned terminus within the 50-bp cell corroborates the annotation -> keep it.
            if terms.iter().any(|t| (t.pos - a).abs() <= tol) { return None; }
            let outermost = terms.iter().map(|t| t.pos)
                .reduce(|q, p| if outward_hi { p.max(q) } else { p.min(q) }).unwrap();
            let ann_inside_span = if outward_hi { outermost > a } else { outermost < a };
            if ann_inside_span {
                ont_select_end(terms, outward_hi, plateau, k_ont, eps, win) // N2 (refuted: reads beyond)
            } else if is_three_prime {
                ont_select_polya(terms, outward_hi, k_pa, win)              // N3 (3': poly(A) override)
            } else {
                None                                                       // N3 (5': keep annotation)
            }
        }
        None => {
            if is_three_prime {
                ont_select_polya(terms, outward_hi, k_pa, win)
                    .or_else(|| ont_select_end(terms, outward_hi, plateau, k_ont, eps, win)) // N4 (3')
            } else {
                ont_select_end(terms, outward_hi, plateau, k_ont, eps, win)                  // N4 (5')
            }
        }
    }
}

/// R3 phase-5 ONT end re-decision (N1-N4): re-place every reported multi-exon chain's ends, per side
/// independently, from the RAW genomic termini of the reads assigned to it (theta-split where a class
/// is compatible with several reported chains), with the annotation as a prior. Chain existence,
/// pricing and the fixed-support fit are untouched; same-chain duplicates are merged by dedup_reported
/// at report time; abundance is untouched. Only runs under --end-anchor ont-anchored.
#[allow(clippy::too_many_arguments)]
fn ont_end_redecision(l: &BuiltLocus, graph: &SpliceGraph, _eps_layer: f64, lp: &LayerParams, calls: &mut [LayerCall]) {
    let forward = l.spec.strand == '+';
    let tol = lp.end_cell_tol;   // 50-bp scorer cell (corroboration + jitter tolerance)
    let win = lp.end_cell_tol;   // 50-bp support window
    let k_ont = lp.k_ont as f64;
    let k_pa = lp.k_pa as f64;
    let eps = lp.eps_ont;
    let seg_lo: FxHashMap<SegId, (i64, i64)> = l.graph.segments.iter().map(|s| (s.id, (s.start, s.end))).collect();
    let reported_tier = |t: u8| t == TIER_IDENTIFIED || t == TIER_REPRESENTATIVE;

    // Reported chains (multi-exon), grouped by exact genomic intron chain, with reported theta.
    let mut groups: std::collections::BTreeMap<Vec<(i64, i64)>, Vec<usize>> = Default::default();
    for (i, c) in calls.iter().enumerate() {
        let k = intron_chain(&c.exons);
        if k.is_empty() { continue; }
        groups.entry(k).or_default().push(i);
    }
    let mut chain_rep: Vec<(Vec<(i64, i64)>, f64)> = Vec::new();
    for (k, idxs) in &groups {
        let t: f64 = idxs.iter().filter(|&&i| reported_tier(calls[i].tier) && !calls[i].excluded)
            .map(|&i| calls[i].theta_reported.max(0.0)).sum();
        if t > 0.0 { chain_rep.push((k.clone(), t)); }
    }
    if chain_rep.is_empty() { return; }
    let chain_bounds: Vec<(i64, i64)> = chain_rep.iter().map(|(k, _)| (k[0].0, k[k.len() - 1].1)).collect();

    // Accumulate the RAW assigned termini reaching each terminal exon, theta-split across compatible
    // reported chains. left = genomic-low ends (pos = gstart); right = genomic-high ends (pos = gend).
    let mut left: FxHashMap<usize, Vec<OntTerm>> = FxHashMap::default();
    let mut right: FxHashMap<usize, Vec<OntTerm>> = FxHashMap::default();
    for c in &l.classes {
        if c.termini.is_empty() { continue; }
        let ci = seg_path_introns(&c.chain, &seg_lo);
        let comp: Vec<usize> = (0..chain_rep.len()).filter(|&i| is_contig_sub(&ci, &chain_rep[i].0)).collect();
        if comp.is_empty() { continue; }
        let tot_theta: f64 = comp.iter().map(|&i| chain_rep[i].1).sum();
        for &idx in &comp {
            let frac = if comp.len() == 1 { 1.0 }
                else if tot_theta > 0.0 { chain_rep[idx].1 / tot_theta }
                else { 1.0 / comp.len() as f64 };
            let (first_donor, last_acc) = chain_bounds[idx];
            for &(gs, ge) in &c.termini {
                if gs < first_donor { left.entry(idx).or_default().push(OntTerm { pos: gs, w: frac, polya: c.polya }); }
                if ge > last_acc { right.entry(idx).or_default().push(OntTerm { pos: ge, w: frac, polya: c.polya }); }
            }
        }
    }

    for (cidx, (k, _)) in chain_rep.iter().enumerate() {
        let idxs = groups[k].clone();
        let empty: Vec<OntTerm> = Vec::new();
        let lt = left.get(&cidx).unwrap_or(&empty);
        let rt = right.get(&cidx).unwrap_or(&empty);
        // Annotated genomic ends of this chain (outermost across annotated transcripts sharing it).
        let mut ann_left: Option<i64> = None;
        let mut ann_right: Option<i64> = None;
        for (_tid, ap) in &l.annotated_paths {
            let ex = path_to_exons(graph, ap);
            if ex.len() >= 2 && intron_chain(&ex) == *k {
                ann_left = Some(ann_left.map_or(ex[0].0, |v: i64| v.min(ex[0].0)));
                ann_right = Some(ann_right.map_or(ex.last().unwrap().1, |v: i64| v.max(ex.last().unwrap().1)));
            }
        }
        // R3 phase-5b: a chain with no annotated transcript sharing its intron chain is NOVEL (both
        // annotated ends are None; they are set together). Under `--ont-novel-ends graph` (default)
        // the N4 novel-chain re-placement is DISABLED, so such a chain keeps its graph-derived ends
        // exactly as legacy. N1-N3 (known-chain rules) are unaffected. `anchored` restores phase-5 N4.
        if ann_left.is_none() && ann_right.is_none() && !lp.ont_novel_ends_anchored { continue; }
        // Transcript 5'/3' sides -> genomic sides. On '+': 5'=left (outward=low), 3'=right (outward=hi).
        // On '-': 5'=right (outward=hi), 3'=left (outward=low). p5/p3 are genomic coordinates.
        let (p5, p3) = if forward {
            (ont_decide(lt, ann_left, false, false, tol, win, k_ont, k_pa, eps),
             ont_decide(rt, ann_right, true, true, tol, win, k_ont, k_pa, eps))
        } else {
            (ont_decide(rt, ann_right, false, true, tol, win, k_ont, k_pa, eps),
             ont_decide(lt, ann_left, true, false, tol, win, k_ont, k_pa, eps))
        };
        if p5.is_none() && p3.is_none() { continue; }
        let new_left = if forward { p5 } else { p3 };
        let new_right = if forward { p3 } else { p5 };
        for &vi in &idxs {
            if !reported_tier(calls[vi].tier) || calls[vi].excluded { continue; }
            let cl = calls[vi].exons[0].0;
            let cr = calls[vi].exons.last().unwrap().1;
            let nl = new_left.unwrap_or(cl);
            let nr = new_right.unwrap_or(cr);
            if nl == cl && nr == cr { continue; }
            let ex = &mut calls[vi].exons;
            let nlast = ex.len() - 1;
            if nl < ex[0].1 && nr > ex[nlast].0 { ex[0].0 = nl; ex[nlast].1 = nr; }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// R3 phase-7 Bayesian end model (`--end-anchor bayes`). One rule for both platforms: keep the
// annotation as a prior and, per side, decide B1 corroborated (keep) / B2 refuted (move to the
// read-supported cluster beyond) / B3 unreached (posterior odds vs the self-calibrated completeness
// p̂(L)). p̂ is estimated once per run from B1-corroborated annotated chains — no truth, no platform
// constant — so p̂ small (heavily-truncated LRGASP-sim ONT) keeps the annotation (≈ ont-anchored) and
// p̂ large (PacBio, real ONT) moves toward the reads (≈ read-anchored). Uses the same raw assigned
// termini as the ONT model. Novel chains are handled by `bayes_novel_ends` (default read-anchored).
// ---------------------------------------------------------------------------------------------
/// Self-calibrated end-completeness p̂(side, length bin): among reads reaching a B1-corroborated
/// annotated chain's terminal exon on one transcript side, the fraction whose terminus is within `tol`
/// of that (correct) end. Side 0 = 5', 1 = 3'. Length bins (kb): ≤1, 1–2, 2–3, 3–5, >5.
pub(crate) struct BayesPhat {
    pub counts: [[(f64, f64); 5]; 2], // [side][bin] -> (numerator, denominator) read weights
    pub pooled: [f64; 2],             // per-side rate pooled over bins (fallback for an empty bin)
}
fn bayes_len_bin(l: f64) -> usize {
    if l <= 1000.0 { 0 } else if l <= 2000.0 { 1 } else if l <= 3000.0 { 2 } else if l <= 5000.0 { 3 } else { 4 }
}
impl BayesPhat {
    /// p̂ for one side and transcript length, clamped away from 0/1 to keep the odds finite.
    pub(crate) fn phat(&self, side: usize, l: f64) -> f64 {
        let b = bayes_len_bin(l);
        let (num, den) = self.counts[side][b];
        let raw = if den >= 1.0 { num / den } else { self.pooled[side] };
        raw.clamp(1e-6, 1.0 - 1e-6)
    }
}
pub(crate) fn accumulate_bayes_phat_annot(l: &BuiltLocus, tol: i64) -> [[(f64, f64); 5]; 2] {
    let mut acc = [[(0.0f64, 0.0f64); 5]; 2];
    if l.annotated_paths.is_empty() {
        return acc;
    }
    let graph = SpliceGraph::from_export(&l.graph);
    let forward = l.spec.strand == '+';
    let seg_lo: FxHashMap<SegId, (i64, i64)> = l.graph.segments.iter().map(|s| (s.id, (s.start, s.end))).collect();
    for (_tid, ap) in &l.annotated_paths {
        let ex = path_to_exons(&graph, ap);
        if ex.len() < 2 { continue; }
        let k = intron_chain(&ex);
        if k.is_empty() { continue; }
        let (first_donor, last_acc) = (k[0].0, k[k.len() - 1].1);
        let length: f64 = ex.iter().map(|&(s, e)| (e - s) as f64).sum();
        let bin = bayes_len_bin(length);
        let mut left: Vec<(i64, f64)> = Vec::new();
        let mut right: Vec<(i64, f64)> = Vec::new();
        for c in &l.classes {
            let has_terms = !c.termini.is_empty();
            let has_q = c.gstart_q > 0 || c.gend_q > 0;
            if !has_terms && !has_q { continue; }
            let ci = seg_path_introns(&c.chain, &seg_lo);
            if !is_contig_sub(&ci, &k) { continue; }
            if has_terms {
                for &(gs, ge) in &c.termini {
                    if gs < first_donor { left.push((gs, 1.0)); }
                    if ge > last_acc { right.push((ge, 1.0)); }
                }
            } else {
                if c.gstart_q < first_donor { left.push((c.gstart_q, c.count)); }
                if c.gend_q > last_acc { right.push((c.gend_q, c.count)); }
            }
        }
        let ann_left = ex[0].0;
        let ann_right = ex.last().unwrap().1;
        type SideTermRef<'a> = (usize, &'a [(i64, f64)], i64);
        let sides: [SideTermRef<'_>; 2] = if forward {
            [(0, &left, ann_left), (1, &right, ann_right)]
        } else {
            [(0, &right, ann_right), (1, &left, ann_left)]
        };
        for (side, terms, ann) in sides {
            if terms.is_empty() { continue; }
            if !terms.iter().any(|&(p, _)| (p - ann).abs() <= tol) { continue; }
            let num: f64 = terms.iter().filter(|&&(p, _)| (p - ann).abs() <= tol).map(|&(_, w)| w).sum();
            let den: f64 = terms.iter().map(|&(_, w)| w).sum();
            acc[side][bin].0 += num;
            acc[side][bin].1 += den;
        }
    }
    acc
}

pub(crate) fn accumulate_bayes_phat_denovo(l: &BuiltLocus, tol: i64) -> [[(f64, f64); 5]; 2] {
    let mut acc = [[(0.0f64, 0.0f64); 5]; 2];
    let Some(ap) = crate::calibration::denovo_calibration_path(l, 20) else { return acc; };
    let graph = SpliceGraph::from_export(&l.graph);
    let forward = l.spec.strand == '+';
    let seg_lo: FxHashMap<SegId, (i64, i64)> = l.graph.segments.iter().map(|s| (s.id, (s.start, s.end))).collect();
    let ex = path_to_exons(&graph, &ap);
    if ex.len() < 2 { return acc; }
    let k = intron_chain(&ex);
    if k.is_empty() { return acc; }
    let (first_donor, last_acc) = (k[0].0, k[k.len() - 1].1);
    let length: f64 = ex.iter().map(|&(s, e)| (e - s) as f64).sum();
    let bin = bayes_len_bin(length);
    let mut left: Vec<OntTerm> = Vec::new();
    let mut right: Vec<OntTerm> = Vec::new();
    for c in &l.classes {
        let has_terms = !c.termini.is_empty();
        let has_q = c.gstart_q > 0 || c.gend_q > 0;
        if !has_terms && !has_q { continue; }
        let ci = seg_path_introns(&c.chain, &seg_lo);
        if !is_contig_sub(&ci, &k) { continue; }
        if has_terms {
            for &(gs, ge) in &c.termini {
                if gs < first_donor { left.push(OntTerm { pos: gs, w: 1.0, polya: c.polya }); }
                if ge > last_acc { right.push(OntTerm { pos: ge, w: 1.0, polya: c.polya }); }
            }
        } else {
            if c.gstart_q < first_donor { left.push(OntTerm { pos: c.gstart_q, w: c.count, polya: c.polya }); }
            if c.gend_q > last_acc { right.push(OntTerm { pos: c.gend_q, w: c.count, polya: c.polya }); }
        }
    }
    let sides: [(usize, &Vec<OntTerm>, bool); 2] = if forward {
        [(0, &left, false), (1, &right, true)]
    } else {
        [(0, &right, true), (1, &left, false)]
    };
    for (side, terms, outward_hi) in sides {
        let den: f64 = terms.iter().map(|t| t.w).sum();
        if den < 5.0 { continue; }
        let emp = ont_select_end(terms, outward_hi, den, 3.0, 0.10, tol)
            .or_else(|| {
                let mut by_bin: std::collections::BTreeMap<i64, f64> = std::collections::BTreeMap::new();
                for t in terms { *by_bin.entry(t.pos.div_euclid(20)).or_insert(0.0) += t.w; }
                by_bin.into_iter().max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(b, _)| b * 20 + 10)
            });
        let Some(emp_pos) = emp else { continue };
        let num: f64 = terms.iter().filter(|t| (t.pos - emp_pos).abs() <= tol).map(|t| t.w).sum();
        acc[side][bin].0 += num;
        acc[side][bin].1 += den;
    }
    acc
}

pub(crate) fn merge_bayes_counts(mut a: [[(f64, f64); 5]; 2], b: [[(f64, f64); 5]; 2]) -> [[(f64, f64); 5]; 2] {
    for s in 0..2 {
        for bi in 0..5 {
            a[s][bi].0 += b[s][bi].0;
            a[s][bi].1 += b[s][bi].1;
        }
    }
    a
}

pub(crate) fn finalize_bayes_phat(mut counts: [[(f64, f64); 5]; 2], denovo_counts: [[(f64, f64); 5]; 2]) -> BayesPhat {
    let annot_den: f64 = (0..2).flat_map(|s| (0..5).map(move |b| counts[s][b].1)).sum();
    if annot_den < 200.0 {
        counts = merge_bayes_counts(counts, denovo_counts);
    }
    let mut pooled = [0.0f64; 2];
    for s in 0..2 {
        let num: f64 = counts[s].iter().map(|c| c.0).sum();
        let den: f64 = counts[s].iter().map(|c| c.1).sum();
        pooled[s] = if den >= 1.0 { num / den } else { 0.5 };
    }
    BayesPhat { counts, pooled }
}

/// Estimate `BayesPhat` from the built loci. For each annotated transcript, gather the raw termini of
/// reads whose intron chain is a contiguous sub-chain of the annotated chain and that reach its terminal
/// exon on a side; if that annotated end is corroborated (≥1 such terminus within `tol`), add the
/// terminus counts (numerator within `tol`, denominator all) to the side's length bin.
#[cfg(test)]
pub(crate) fn estimate_bayes_phat(loci: &[BuiltLocus], tol: i64) -> BayesPhat {
    let zero = [[(0.0f64, 0.0f64); 5]; 2];
    let counts = loci.par_iter().map(|l| accumulate_bayes_phat_annot(l, tol)).reduce(|| zero, merge_bayes_counts);
    let annot_den: f64 = (0..2).flat_map(|s| (0..5).map(move |b| counts[s][b].1)).sum();
    let denovo_counts = if annot_den < 200.0 {
        loci.par_iter().map(|l| accumulate_bayes_phat_denovo(l, tol)).reduce(|| zero, merge_bayes_counts)
    } else {
        zero
    };
    finalize_bayes_phat(counts, denovo_counts)
}
/// Per-side Bayesian end decision for a KNOWN (annotated) chain. `ann` is the annotated end. Returns
/// Some(new pos) or None (keep ann). B1: a terminus within `tol` corroborates → keep. B2: reads extend
/// beyond ann → move to the outermost supported cluster (k=3, ε=0.10 coverage-drop, the N2 target). B3:
/// reads fall short of ann → move iff [π/(1−π)]/(1−p̂)^n > 1 AND a B2-valid target exists, else keep.
pub(crate) fn bayes_select_target(terms: &[OntTerm], outward_hi: bool, plateau: f64, win: i64, phat: f64, adaptive: bool) -> Option<i64> {
    const K: f64 = 3.0;
    const EPS: f64 = 0.10;
    if let Some(pos) = ont_select_end(terms, outward_hi, plateau, K, EPS, win) {
        return Some(pos);
    }
    if adaptive && phat >= 0.65 {
        // High-completeness regime: allow a clean coverage-drop cluster down to k=2, but never
        // override an annotated boundary on a single truncated read (k=1).
        ont_select_end(terms, outward_hi, plateau, 2.0, EPS, win)
    } else {
        None
    }
}

/// Exact 1-D strictly concave nested-epsilon singleton LRT for a single active candidate `k`:
/// maximizes `sum_c n_c ln((1 - e) L_{c,k} + e q_c)` over `e in [eps_floor, 1.0]` against the
/// nested background-only null `e = 1.0`, subtracting `0.5 * ln(N)` for the free local `e`.
/// Returns `Some((e_star, nested_lrt))` when `e_star < 1.0`, or `None` when pure background wins.
fn nested_eps_singleton_lrt(lik: &LikMatrix, k: usize, eps_floor: f64, n_total: f64) -> Option<(f64, f64)> {
    let mut col_k = vec![0.0_f64; lik.counts.len()];
    for (c, row) in lik.mat.outer_iterator().enumerate() {
        if let Some(&v) = row.get(k) {
            col_k[c] = v;
        }
    }
    nested_eps_singleton_lrt_cols(&col_k, &lik.noise_q, &lik.counts, eps_floor, n_total)
}

fn nested_eps_singleton_lrt_cols(col_k: &[f64], noise_q: &[f64], counts: &[f64], eps_floor: f64, n_total: f64) -> Option<(f64, f64)> {
    let eval_ll = |e: f64| -> f64 {
        let mut s = 0.0_f64;
        for c in 0..counts.len() {
            let n = counts[c];
            if n <= 0.0 { continue; }
            let y = (1.0 - e) * col_k[c] + e * noise_q[c];
            if y <= 0.0 || !y.is_finite() { return f64::NEG_INFINITY; }
            s += n * y.ln();
        }
        s
    };
    let eval_grad = |e: f64| -> f64 {
        let mut g = 0.0_f64;
        for c in 0..counts.len() {
            let n = counts[c];
            if n <= 0.0 { continue; }
            let num = noise_q[c] - col_k[c];
            let den = (1.0 - e) * col_k[c] + e * noise_q[c];
            if den > 0.0 { g += n * num / den; }
        }
        g
    };
    let null_ll = eval_ll(1.0);
    let guard = |ll: f64| 256.0 * f64::EPSILON * (1.0 + ll.abs() + n_total);
    let null_upper = if null_ll.is_finite() { null_ll + guard(null_ll) } else { null_ll };
    let lo_init = eps_floor.clamp(1e-6, 1.0 - 1e-6);
    let e_star = if eval_grad(1.0 - 1e-12) >= 0.0 {
        1.0
    } else if eval_grad(lo_init) <= 0.0 {
        lo_init
    } else {
        let (mut lo, mut hi) = (lo_init, 1.0 - 1e-12);
        for _ in 0..48 {
            let mid = 0.5 * (lo + hi);
            if eval_grad(mid) > 0.0 { lo = mid; } else { hi = mid; }
        }
        0.5 * (lo + hi)
    };
    if e_star >= 1.0 {
        return None;
    }
    let full_ll = eval_ll(e_star);
    if !full_ll.is_finite() {
        return None;
    }
    let raw_lrt = if null_upper == f64::NEG_INFINITY {
        f64::INFINITY
    } else if null_upper.is_finite() {
        full_ll - guard(full_ll) - null_upper
    } else {
        return None;
    };
    let eps_bic = 0.5 * n_total.max(2.0).ln();
    Some((e_star, raw_lrt - eps_bic))
}

#[allow(clippy::too_many_arguments)]
fn bayes_decide_ext(terms: &[OntTerm], ann: i64, outward_hi: bool, tol: i64, win: i64, pi: f64, phat: f64, adaptive: bool, b3_seq_logodds: Option<&dyn Fn(i64) -> f64>) -> Option<i64> {
    if terms.is_empty() { return None; }
    let plateau: f64 = terms.iter().map(|t| t.w).sum();
    let near_ann_w: f64 = terms.iter().filter(|t| (t.pos - ann).abs() <= tol).map(|t| t.w).sum();
    let target_opt = bayes_select_target(terms, outward_hi, plateau, win, phat, adaptive);
    let target_is_outward = target_opt.is_some_and(|t| if outward_hi { t > ann + tol } else { t < ann - tol });
    // B1 corroborated: keep `ann` when corroborated by >= 2 reads or >= 5% of termini, or by any
    // read when no supported read cluster extends strictly outward past `ann` (preventing a single
    // stray truncated read in a deep locus from locking onto a jittered interior guide end).
    let b1_corroborated = near_ann_w >= 2.0
        || (near_ann_w > 0.0 && near_ann_w >= 0.05 * plateau)
        || (near_ann_w > 0.0 && !target_is_outward && !(phat >= 0.65 && plateau >= 20.0));
    if b1_corroborated {
        return None;
    }
    let target = target_opt?;
    // B2 refuted: accept directly ONLY when the selected supported cluster itself extends strictly
    // outward past `ann` (prevents a single chimeric overhang outlier from bypassing B3 and picking
    // an inward cluster without posterior-odds or cliff verification).
    if target_is_outward {
        return Some(target);
    }
    // B3 unreached (inward shortening): require a sharp cliff outward of `target` (adapted from
    // Confluence v2.1 `src/graph/hybrid.rs`, MIT License) so 5' degradation or proximal APA tails
    // do not truncate a genuine distal annotation, while outward-jittered guides override cleanly.
    let trailing_w: f64 = terms
        .iter()
        .filter(|t| if outward_hi { t.pos > target + tol } else { t.pos < target - tol })
        .map(|t| t.w)
        .sum();
    let inward_cliff_ok = trailing_w <= 0.05 * plateau
        || (phat >= 0.65 && trailing_w <= 0.10 * plateau);
    if !inward_cliff_ok {
        return None;
    }
    let n = plateau; // assigned reads reaching the terminal exon on this side
    let delta_seq = b3_seq_logodds.map_or(0.0, |f| f(target));
    let log_odds = (pi / (1.0 - pi)).ln() - n * (1.0 - phat).max(1e-12).ln() + delta_seq;
    if log_odds > 0.0 { Some(target) } else { None }
}

#[cfg(test)]
fn bayes_decide(terms: &[OntTerm], ann: i64, outward_hi: bool, tol: i64, win: i64, pi: f64, phat: f64) -> Option<i64> {
    bayes_decide_ext(terms, ann, outward_hi, tol, win, pi, phat, false, None)
}
/// R3 phase-7 Bayesian end re-decision (B1–B3): re-place every reported KNOWN (annotated) multi-exon
/// chain's ends, per side independently, from the raw assigned termini (theta-split), using the run's
/// self-calibrated p̂ and prior π. Novel chains are skipped (handled by the read-anchored novel pass or
/// left graph-derived per `--bayes-novel-ends`). Abundance/chain/fit untouched; dedup at report time.
fn bayes_end_redecision(l: &BuiltLocus, graph: &SpliceGraph, lp: &LayerParams, calls: &mut [LayerCall]) {
    let forward = l.spec.strand == '+';
    let tol = lp.end_cell_tol;
    let win = lp.end_cell_tol;
    let pi = lp.bayes_pi;
    let default_phat = BayesPhat { counts: [[(0.0, 0.0); 5]; 2], pooled: [0.5; 2] };
    let phat_model = lp.bayes_phat.unwrap_or(&default_phat);
    let seg_lo: FxHashMap<SegId, (i64, i64)> = l.graph.segments.iter().map(|s| (s.id, (s.start, s.end))).collect();
    let reported_tier = |t: u8| t == TIER_IDENTIFIED || t == TIER_REPRESENTATIVE;

    let mut groups: std::collections::BTreeMap<Vec<(i64, i64)>, Vec<usize>> = Default::default();
    for (i, c) in calls.iter().enumerate() {
        let k = intron_chain(&c.exons);
        if k.is_empty() { continue; }
        groups.entry(k).or_default().push(i);
    }
    let mut chain_rep: Vec<(Vec<(i64, i64)>, f64)> = Vec::new();
    for (k, idxs) in &groups {
        let t: f64 = idxs.iter().filter(|&&i| reported_tier(calls[i].tier) && !calls[i].excluded)
            .map(|&i| calls[i].theta_reported.max(0.0)).sum();
        if t > 0.0 { chain_rep.push((k.clone(), t)); }
    }
    if chain_rep.is_empty() { return; }
    let chain_bounds: Vec<(i64, i64)> = chain_rep.iter().map(|(k, _)| (k[0].0, k[k.len() - 1].1)).collect();

    let mut left: FxHashMap<usize, Vec<OntTerm>> = FxHashMap::default();
    let mut right: FxHashMap<usize, Vec<OntTerm>> = FxHashMap::default();
    for c in &l.classes {
        if c.termini.is_empty() { continue; }
        let ci = seg_path_introns(&c.chain, &seg_lo);
        let comp: Vec<usize> = (0..chain_rep.len()).filter(|&i| is_contig_sub(&ci, &chain_rep[i].0)).collect();
        if comp.is_empty() { continue; }
        let tot_theta: f64 = comp.iter().map(|&i| chain_rep[i].1).sum();
        for &idx in &comp {
            let frac = if comp.len() == 1 { 1.0 } else if tot_theta > 0.0 { chain_rep[idx].1 / tot_theta } else { 1.0 / comp.len() as f64 };
            let (first_donor, last_acc) = chain_bounds[idx];
            for &(gs, ge) in &c.termini {
                if gs < first_donor { left.entry(idx).or_default().push(OntTerm { pos: gs, w: frac, polya: c.polya }); }
                if ge > last_acc { right.entry(idx).or_default().push(OntTerm { pos: ge, w: frac, polya: c.polya }); }
            }
        }
    }

    for (cidx, (k, _)) in chain_rep.iter().enumerate() {
        let idxs = groups[k].clone();
        let empty: Vec<OntTerm> = Vec::new();
        let lt = left.get(&cidx).unwrap_or(&empty);
        let rt = right.get(&cidx).unwrap_or(&empty);
        let mut ann_left: Option<i64> = None;
        let mut ann_right: Option<i64> = None;
        for (_tid, ap) in &l.annotated_paths {
            let ex = path_to_exons(graph, ap);
            if ex.len() >= 2 && intron_chain(&ex) == *k {
                ann_left = Some(ann_left.map_or(ex[0].0, |v: i64| v.min(ex[0].0)));
                ann_right = Some(ann_right.map_or(ex.last().unwrap().1, |v: i64| v.max(ex.last().unwrap().1)));
            }
        }
        // NOVEL chain: skipped (both annotated ends None). Handled by the read-anchored novel pass or
        // left graph-derived under `--bayes-novel-ends graph`.
        let (Some(al), Some(ar)) = (ann_left, ann_right) else { continue };
        for &vi in &idxs {
            if !reported_tier(calls[vi].tier) || calls[vi].excluded { continue; }
            let length: f64 = calls[vi].exons.iter().map(|&(s, e)| (e - s) as f64).sum();
            let phat5 = phat_model.phat(0, length);
            let phat3 = phat_model.phat(1, length);
            let (p5, p3) = if forward {
                (bayes_decide_ext(lt, al, false, tol, win, pi, phat5, lp.bayes_adaptive_target, None),
                 bayes_decide_ext(rt, ar, true, tol, win, pi, phat3, lp.bayes_adaptive_target, None))
            } else {
                (bayes_decide_ext(rt, ar, true, tol, win, pi, phat5, lp.bayes_adaptive_target, None),
                 bayes_decide_ext(lt, al, false, tol, win, pi, phat3, lp.bayes_adaptive_target, None))
            };
            let new_left = if forward { p5 } else { p3 };
            let new_right = if forward { p3 } else { p5 };
            let cl = calls[vi].exons[0].0;
            let cr = calls[vi].exons.last().unwrap().1;
            let nl = new_left.unwrap_or(cl);
            let nr = new_right.unwrap_or(cr);
            if nl == cl && nr == cr { continue; }
            let ex = &mut calls[vi].exons;
            let nlast = ex.len() - 1;
            if nl < ex[0].1 && nr > ex[nlast].0 { ex[0].0 = nl; ex[nlast].1 = nr; }
        }
    }
}

pub(crate) fn tid_of(locus: &str, path: &Path) -> String {
    format!("{}.{}", locus, path.0.iter().map(|s| s.to_string()).collect::<Vec<_>>().join("_"))
}

/// The exact genomic intron chain of a reported call, from its emitted exon blocks: the ordered list
/// of (donor, acceptor) coordinates between consecutive exons. Empty for a mono-exon call.
pub(crate) fn intron_chain(exons: &[(i64, i64)]) -> Vec<(i64, i64)> {
    exons.windows(2).map(|w| (w[0].1, w[1].0)).collect()
}

/// Reporting-time de-duplication of same-intron-chain end variants within one locus/operating point
/// (07a, narrowed to an evidence rule in 08). Among the reported (identified or representative tier)
/// calls, group by exact intron chain; within each chain group greedily seed clusters by preference
/// (annotated first, then larger assigned reported count, then deterministic transcript id) and
/// consider every other member whose genomic 5' start AND 3' end both lie within `tol` of the seed.
///
/// 08 evidence rule: a within-tolerance same-chain variant is *suppressed* (its assigned reported
/// count and reported theta summed into the seed) ONLY if it is a representative-tier call carrying
/// zero unique reads (`n_unique < 1`) — i.e. a positional family representative with no read unique
/// to its end. An identified-tier variant, or any variant with `n_unique >= 1`, is genuine end
/// evidence and is KEPT (never marked done, so it may seed its own cluster and absorb its own
/// zero-unique positional siblings). This narrows 07a, which suppressed every within-tolerance
/// same-chain sibling regardless of tier or unique support and thereby collapsed distinct
/// simulation truth pairs whose lost member happened to be the seed's identified/unique counterpart.
///
/// Real alternative ends (ends farther than `tol`) start their own cluster and are never merged.
/// The suppressed set is a strict subset of 07a's, so total reported mass per locus is conserved.
/// Returns (suppressed indices, extra (assigned, theta) per kept index, merged tids per kept index,
/// merged_into: suppressed index -> seed index whose reported count absorbed it). The suppressed rows
/// are NOT dropped from the abundance ledger (r2dev_09 change 2): each keeps its own full-fit count and
/// records its keeper via `merged_into`; only the reported counts.tsv / -id.gtf / -rep.gtf omit them.
/// Generate candidate same-intron-chain sub-paths of `p` by varying the 5' start within `p`'s
/// first exon (contiguous Adjacent prefix) and the 3' end within `p`'s last exon (contiguous
/// Adjacent suffix). Strictly preserves every splice junction of `p`. Returns `(sub_path, n_shifted)`
/// for all pairs other than the full path `(0, p.len()-1)`, capping each end to the annotated
/// terminus plus the top 8 read-supported segments in that terminal exon.
pub(crate) fn same_chain_profile_subpaths(
    graph: &SpliceGraph,
    p: &Path,
    classes: &[isobath_reads::ReadClass],
) -> Vec<(Path, usize)> {
    let m = p.len();
    if m <= 1 {
        return Vec::new();
    }
    let mut a_max = 0usize;
    while a_max + 1 < m && matches!(graph.edge_kind(p.0[a_max], p.0[a_max + 1]), Some(isobath_graph::EdgeKind::Adjacent)) {
        a_max += 1;
    }
    let mut b_min = m - 1;
    while b_min > 0 && matches!(graph.edge_kind(p.0[b_min - 1], p.0[b_min]), Some(isobath_graph::EdgeKind::Adjacent)) {
        b_min -= 1;
    }
    if a_max == 0 && b_min == m - 1 {
        return Vec::new();
    }
    let mut start_cnt: FxHashMap<SegId, f64> = FxHashMap::default();
    let mut end_cnt: FxHashMap<SegId, f64> = FxHashMap::default();
    for c in classes {
        if let (Some(&f), Some(&l)) = (c.chain.first(), c.chain.last()) {
            *start_cnt.entry(f).or_insert(0.0) += c.count;
            *end_cnt.entry(l).or_insert(0.0) += c.count;
        }
    }
    let pick_indices = |range: std::ops::RangeInclusive<usize>, fixed: usize, cnts: &FxHashMap<SegId, f64>| -> Vec<usize> {
        let mut ranked: Vec<(f64, usize)> = range
            .filter(|&i| i != fixed)
            .filter_map(|i| {
                let c = cnts.get(&p.0[i]).copied().unwrap_or(0.0);
                (c > 0.0).then_some((c, i))
            })
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut out = vec![fixed];
        out.extend(ranked.into_iter().take(8).map(|(_, i)| i));
        out.sort_unstable();
        out.dedup();
        out
    };
    let cand_a = pick_indices(0..=a_max, 0, &start_cnt);
    let cand_b = pick_indices(b_min..=(m - 1), m - 1, &end_cnt);
    let mut res = Vec::new();
    for &a in &cand_a {
        for &b in &cand_b {
            if a > b || (a == 0 && b == m - 1) {
                continue;
            }
            let n_shifted = usize::from(a > 0) + usize::from(b + 1 < m);
            res.push((Path(p.0[a..=b].to_vec()), n_shifted));
        }
    }
    res
}

type DedupResult = (
    std::collections::HashSet<usize>,
    std::collections::HashMap<usize, (f64, f64)>,
    std::collections::HashMap<usize, Vec<String>>,
    std::collections::HashMap<usize, usize>,
);

fn dedup_reported(
    calls: &[LayerCall],
    tol: i64,
    end_min_dist: i64,
    collapse_denovo_chain: bool,
) -> DedupResult {
    use std::collections::{HashMap, HashSet};
    let mut suppressed: HashSet<usize> = HashSet::new();
    let mut extra: HashMap<usize, (f64, f64)> = HashMap::new();
    let mut merged: HashMap<usize, Vec<String>> = HashMap::new();
    // Inverse of `merged`: suppressed call index -> seed call index whose reported count absorbed it.
    // Written verbatim into the abundance.tsv `merged_into` column so that ledger stays complete (the
    // suppressed row keeps its OWN full-fit count) while pointing at the keeper that carries its
    // reported mass. Change 2 (r2dev_09): the abundance ledger is no longer pruned of suppressed rows.
    let mut merged_into: HashMap<usize, usize> = HashMap::new();
    // Eligible reported calls, grouped by exact intron chain.
    let mut chains: HashMap<Vec<(i64, i64)>, Vec<usize>> = HashMap::new();
    for (i, c) in calls.iter().enumerate() {
        if c.tier == TIER_IDENTIFIED || c.tier == TIER_REPRESENTATIVE {
            chains.entry(intron_chain(&c.exons)).or_default().push(i);
        }
    }
    for (chain_key, mut group) in chains {
        if group.len() < 2 {
            continue;
        }
        // In unannotated (de novo) loci, collapse duplicate multi-exon same-intron-chain end
        // variants (typically 5'/3' truncation pileups on the same splice structure) to the longest
        // well-supported (>=15% of chain max count) representative, conserving 100% of reported mass.
        if collapse_denovo_chain && !chain_key.is_empty() {
            let max_cov = group.iter().map(|&i| calls[i].assigned_reads_reported).fold(0.0f64, f64::max);
            let floor = 0.15 * max_cov;
            let span_of = |i: usize| calls[i].exons.last().unwrap().1 - calls[i].exons[0].0;
            let seed = *group.iter().max_by(|&&a, &&b| {
                let ea = calls[a].assigned_reads_reported >= floor;
                let eb = calls[b].assigned_reads_reported >= floor;
                ea.cmp(&eb)
                    .then_with(|| span_of(a).cmp(&span_of(b)))
                    .then_with(|| calls[a].assigned_reads_reported.total_cmp(&calls[b].assigned_reads_reported))
                    .then_with(|| tid_of(&calls[b].locus, &calls[b].path).cmp(&tid_of(&calls[a].locus, &calls[a].path)))
            }).unwrap();
            for &other in &group {
                if other == seed { continue; }
                suppressed.insert(other);
                merged_into.insert(other, seed);
                let e = extra.entry(seed).or_insert((0.0, 0.0));
                e.0 += calls[other].assigned_reads_reported;
                e.1 += calls[other].theta_reported;
                merged.entry(seed).or_default().push(tid_of(&calls[other].locus, &calls[other].path));
            }
            continue;
        }
        // Deterministic seed preference: annotated first, then larger assigned reported count, then
        // smaller transcript id (so the kept record is stable and matches the spec's keep rule).
        group.sort_by(|&a, &b| {
            let ka = (calls[a].annotated_id.is_some(), calls[a].assigned_reads_reported);
            let kb = (calls[b].annotated_id.is_some(), calls[b].assigned_reads_reported);
            kb.partial_cmp(&ka)
                .unwrap()
                .then_with(|| tid_of(&calls[a].locus, &calls[a].path).cmp(&tid_of(&calls[b].locus, &calls[b].path)))
        });
        let mut done: HashSet<usize> = HashSet::new();
        for gi in 0..group.len() {
            let seed = group[gi];
            if done.contains(&seed) {
                continue;
            }
            done.insert(seed);
            let (ss, se) = (calls[seed].exons[0].0, calls[seed].exons.last().unwrap().1);
            for &other in group.iter().skip(gi + 1) {
                if done.contains(&other) {
                    continue;
                }
                let (os, oe) = (calls[other].exons[0].0, calls[other].exons.last().unwrap().1);
                let near_positional = (ss - os).abs() <= tol
                    && (se - oe).abs() <= tol
                    && calls[other].tier == TIER_REPRESENTATIVE
                    && calls[other].n_unique < 1.0;
                // v0.2 symmetric end_min_dist guard: mirror the inward fragment rule by also
                // absorbing a subordinate unannotated same-chain end-variant whose 5' and 3' ends
                // both lie strictly within `end_min_dist` (default 100 bp) of an already-reported
                // annotated transcript, conserving 100% of its reported mass onto the annotated
                // keeper. Requiring `other <= seed` in assigned reads preserves dominant novel
                // ends when an annotated TSS/TES is itself displaced (empirical end jitter or
                // genuine promoter/APA shift).
                let near_ann_novel_end = end_min_dist > 0
                    && calls[seed].annotated_id.is_some()
                    && calls[other].annotated_id.is_none()
                    && calls[other].assigned_reads_reported <= calls[seed].assigned_reads_reported
                    && (ss - os).abs() < end_min_dist
                    && (se - oe).abs() < end_min_dist;
                if near_positional || near_ann_novel_end {
                    done.insert(other);
                    suppressed.insert(other);
                    merged_into.insert(other, seed);
                    let e = extra.entry(seed).or_insert((0.0, 0.0));
                    e.0 += calls[other].assigned_reads_reported;
                    e.1 += calls[other].theta_reported;
                    merged.entry(seed).or_default().push(tid_of(&calls[other].locus, &calls[other].path));
                }
            }
        }
    }
    (suppressed, extra, merged, merged_into)
}

/// Keep conservative intervals conservative after text serialization. A small
/// outward guard covers multiplication roundoff at exact decimal boundaries.
fn interval_decimal(value: f64, digits: usize, upper: bool) -> String {
    if !value.is_finite() { return value.to_string(); }
    let scale = 10_u64.pow(digits as u32);
    let guarded = if value == 0.0 || value == 1.0 { value } else {
        (value + if upper { 4.0*f64::EPSILON } else { -4.0*f64::EPSILON }).clamp(0.0,1.0)
    } * scale as f64;
    let units = if upper { guarded.ceil() } else { guarded.floor() } as u64;
    format!("{}.{:0digits$}", units/scale, units%scale)
}

/// A fixed number of worker iterators dynamically claim whole loci. This bounds
/// expensive simultaneous fits without allocating another thread pool or assigning
/// one potentially unbalanced static chunk to each worker.
#[cfg(test)]
fn bounded_locus_map<T: Send>(order: &[usize], jobs: usize, compute: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let workers = jobs.min(rayon::current_num_threads()).min(order.len());
    assert!(order.is_empty() || workers > 0);
    (0..workers).into_par_iter().flat_map_iter(|_| {
        std::iter::from_fn(|| {
            let slot = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            order.get(slot).map(|&li| compute(li))
        })
    }).collect()
}

/// v0.2: Prune redundant and unwitnessed terminal-segment grafts from enumerated or priced
/// candidate pools before mixture fitting and discrete selection.
///
/// Drops an unannotated path `p` when either:
/// 1. `p` is multi-exon, shares an annotated multi-exon intron chain, and explains zero read
///    classes beyond the annotated transcript(s) of that intron chain (pure trimmed/grafted decoy),
/// 2. `p` is mono-exon, overlaps an annotated mono-exon transcript in the locus, and explains zero
///    read classes beyond the annotated mono-exon transcript(s) of the locus, or
/// 3. `p` has length >= 2 and starts or ends with an `Adjacent` terminal segment that is not
///    touched by any compatible read class of `p` (unwitnessed terminal-exon graft).
///
/// Annotated transcripts are always retained.
pub(crate) fn filter_terminal_grafts(
    graph: &SpliceGraph,
    classes: &[isobath_reads::ReadClass],
    annotated_paths: &[(String, Path)],
    paths: &mut Vec<Path>,
) {
    if paths.is_empty() {
        return;
    }
    use isobath_graph::{EdgeKind, SegId};
    let jxn_sig = |segs: &[SegId]| -> Vec<(SegId, SegId)> {
        segs.windows(2)
            .filter(|w| matches!(graph.edge_kind(w[0], w[1]), Some(EdgeKind::Junction { .. })))
            .map(|w| (w[0], w[1]))
            .collect()
    };

    // Index read classes by their first segment for O(|p|) exact compatibility scans (DAG property).
    let mut classes_by_first: FxHashMap<SegId, Vec<usize>> = FxHashMap::default();
    for (ci, c) in classes.iter().enumerate() {
        if let Some(&s0) = c.chain.first() {
            classes_by_first.entry(s0).or_default().push(ci);
        }
    }

    let mut annotated_set: FxHashSet<&Path> = FxHashSet::default();
    let mut ann_covered_by_ic: FxHashMap<Vec<(SegId, SegId)>, FxHashSet<usize>> = FxHashMap::default();
    let mut ann_mono_segs: FxHashSet<SegId> = FxHashSet::default();
    let mut ann_mono_cov: FxHashSet<usize> = FxHashSet::default();
    for (_, ap) in annotated_paths {
        annotated_set.insert(ap);
        let sig = jxn_sig(&ap.0);
        let is_mono = sig.is_empty();
        if is_mono {
            for &s in &ap.0 {
                ann_mono_segs.insert(s);
            }
        }
        let cov = if is_mono {
            &mut ann_mono_cov
        } else {
            ann_covered_by_ic.entry(sig).or_default()
        };
        for (i, &seg) in ap.0.iter().enumerate() {
            if let Some(cis) = classes_by_first.get(&seg) {
                for &ci in cis {
                    let ch = &classes[ci].chain;
                    if ap.0.len() - i >= ch.len() && &ap.0[i..i + ch.len()] == ch.as_slice() {
                        cov.insert(ci);
                    }
                }
            }
        }
    }

    paths.retain(|p| {
        if annotated_set.contains(p) || p.0.is_empty() {
            return true;
        }
        let sig = jxn_sig(&p.0);
        let is_mono = sig.is_empty();
        let ann_cov: Option<&FxHashSet<usize>> = if is_mono {
            if !ann_mono_segs.is_empty() && p.0.iter().any(|s| ann_mono_segs.contains(s)) {
                Some(&ann_mono_cov)
            } else {
                None
            }
        } else {
            ann_covered_by_ic.get(&sig)
        };
        let first_adj = p.0.len() >= 2 && matches!(graph.edge_kind(p.0[0], p.0[1]), Some(EdgeKind::Adjacent));
        let last_adj = p.0.len() >= 2 && matches!(
            graph.edge_kind(p.0[p.0.len() - 2], p.0[p.0.len() - 1]),
            Some(EdgeKind::Adjacent)
        );
        let mut touches_first = false;
        let mut touches_last = false;
        let mut adds_overhang = false;
        for (i, &seg) in p.0.iter().enumerate() {
            if let Some(cis) = classes_by_first.get(&seg) {
                for &ci in cis {
                    let ch = &classes[ci].chain;
                    if p.0.len() - i >= ch.len() && &p.0[i..i + ch.len()] == ch.as_slice() {
                        if i == 0 {
                            touches_first = true;
                        }
                        if i + ch.len() == p.0.len() {
                            touches_last = true;
                        }
                        if let Some(cov) = ann_cov {
                            if !cov.contains(&ci) {
                                adds_overhang = true;
                            }
                        }
                    }
                }
            }
        }
        if ann_cov.is_some() && !adds_overhang {
            return false;
        }
        if (first_adj && !touches_first) || (last_adj && !touches_last) {
            return false;
        }
        true
    });
}

/// True iff the locus actually exceeded `--path-cap` and ran column generation (not an
/// `--candidates observed` / `observed-chain` diagnostic pool row).
#[inline]
fn is_over_cap_colgen(colgen_row: Option<&ColgenRow>) -> bool {
    colgen_row.is_some_and(|r| r.termination != "observed_pool")
}

/// R4 `--candidates observed-chain`: extend witnessed multi-exon read chains along `Adjacent`
/// edges only to admitted graph sources/sinks, recovering witnessed isoforms whose reads did not
/// simultaneously hit both locus-level endpoints without introducing unwitnessed intron chains.
pub(crate) fn seed_observed_chains(
    graph: &SpliceGraph,
    classes: &[isobath_reads::ReadClass],
    end_support: Option<&[(isobath_graph::SegId, bool, u32, u32)]>,
    seed: &mut Vec<Path>,
) {
    use isobath_graph::EdgeKind;
    let jxn_sig = |segs: &[isobath_graph::SegId]| -> Vec<(isobath_graph::SegId, isobath_graph::SegId)> {
        segs.windows(2)
            .filter(|w| matches!(graph.edge_kind(w[0], w[1]), Some(EdgeKind::Junction { .. })))
            .map(|w| (w[0], w[1]))
            .collect()
    };
    let mut seen_sigs: FxHashSet<Vec<(isobath_graph::SegId, isobath_graph::SegId)>> = FxHashSet::default();
    for p in seed.iter() {
        let sig = jxn_sig(&p.0);
        if !sig.is_empty() {
            seen_sigs.insert(sig);
        }
    }
    let mut sup_start: FxHashMap<isobath_graph::SegId, u32> = FxHashMap::default();
    let mut sup_end: FxHashMap<isobath_graph::SegId, u32> = FxHashMap::default();
    if let Some(es) = end_support {
        for &(seg, is_start, n, _pa) in es {
            if is_start { sup_start.insert(seg, n); } else { sup_end.insert(seg, n); }
        }
    }
    // Group read classes by exact multi-exon intron chain, keeping total count and outermost segments.
    type JxnSig = Vec<isobath_graph::JxnEdge>;
    let mut by_sig: FxHashMap<JxnSig, (f64, Vec<isobath_graph::SegId>)> = FxHashMap::default();
    for c in classes {
        if c.chain.len() < 2 { continue; }
        let sig = jxn_sig(&c.chain);
        if sig.is_empty() || seen_sigs.contains(&sig) { continue; }
        // Verify all internal edges exist in the graph.
        if !c.chain.windows(2).all(|w| graph.edge_kind(w[0], w[1]).is_some()) { continue; }
        let entry = by_sig.entry(sig).or_insert_with(|| (0.0, c.chain.clone()));
        entry.0 += c.count;
        // Prefer longer terminal coverage (earlier first seg, later last seg) as starting point.
        if c.chain[0] < entry.1[0] || (c.chain[0] == entry.1[0] && c.chain.last() > entry.1.last()) {
            entry.1 = c.chain.clone();
        }
    }
    let mut items: Vec<_> = by_sig.into_iter().collect();
    items.sort_by(|a, b| b.1.0.total_cmp(&a.1.0).then_with(|| a.0.cmp(&b.0)));

    // Walk along Adjacent edges only (unique predecessor/successor in a linear exon) to find the best
    // admitted source (walking backward) or sink (walking forward).
    let find_prefix = |start_seg: isobath_graph::SegId| -> Option<Vec<isobath_graph::SegId>> {
        let mut cur = start_seg;
        let mut chain_rev = vec![cur];
        let mut best: Option<((bool, u32, usize), Vec<isobath_graph::SegId>)> = None;
        loop {
            let n = graph.node(cur);
            if let Some(info) = graph.sources.get(&n) {
                let key = (info.annotated, sup_start.get(&cur).copied().unwrap_or(0), usize::MAX - chain_rev.len());
                if best.as_ref().is_none_or(|(bk, _)| key > *bk) {
                    let mut p = chain_rev.clone();
                    p.reverse();
                    best = Some((key, p));
                }
            }
            let Some(p) = graph.adjacent_prev(cur) else { break };
            cur = p;
            chain_rev.push(cur);
        }
        best.map(|(_, p)| p)
    };
    let find_suffix = |end_seg: isobath_graph::SegId| -> Option<Vec<isobath_graph::SegId>> {
        let mut cur = end_seg;
        let mut chain = vec![cur];
        let mut best: Option<((bool, u32, usize), Vec<isobath_graph::SegId>)> = None;
        loop {
            let n = graph.node(cur);
            if let Some(info) = graph.sinks.get(&n) {
                let key = (info.annotated, sup_end.get(&cur).copied().unwrap_or(0), usize::MAX - chain.len());
                if best.as_ref().is_none_or(|(bk, _)| key > *bk) {
                    best = Some((key, chain.clone()));
                }
            }
            let Some(nx) = graph.adjacent_next(cur) else { break };
            cur = nx;
            chain.push(cur);
        }
        best.map(|(_, s)| s)
    };

    let mut seed_set: FxHashSet<Path> = seed.iter().cloned().collect();
    let mut base_chains: Vec<(JxnSig, f64, Vec<isobath_graph::SegId>)> = Vec::new();
    for (sig, (cnt, chain)) in items {
        if sig.len() >= 2 && base_chains.len() < 128 {
            base_chains.push((sig.clone(), cnt, chain.clone()));
        }
        let Some(pref) = find_prefix(chain[0]) else { continue };
        let Some(suff) = find_suffix(*chain.last().unwrap()) else { continue };
        let mut full = pref;
        if chain.len() > 1 {
            full.extend_from_slice(&chain[1..chain.len() - 1]);
            full.extend_from_slice(&suff);
        } else {
            full.extend_from_slice(&suff[1..]);
        }
        let p = Path(full);
        if graph.contains_path(&p) && seed_set.insert(p.clone()) {
            seed.push(p);
            seen_sigs.insert(sig);
        }
    }

    // R4.1 phased-bridge stitching: iteratively stitch overlapping witnessed multi-exon chains
    // sharing >= 2 consecutive splice junctions (up to 3 rounds, bounded at 64 bridged chains per
    // locus) so long truncated isoforms lacking a single end-to-end read enter the candidate pool.
    if base_chains.len() >= 2 {
        const MAX_BRIDGES: usize = 64;
        const MAX_ROUNDS: usize = 3;
        let mut n_added = 0usize;
        for _round in 0..MAX_ROUNDS {
            if n_added >= MAX_BRIDGES { break; }
            let mut by_prefix2: FxHashMap<isobath_graph::JxnPair, Vec<usize>> = FxHashMap::default();
            for (bi, (bsig, _, _)) in base_chains.iter().enumerate() {
                if bsig.len() >= 2 {
                    by_prefix2.entry((bsig[0], bsig[1])).or_default().push(bi);
                }
            }
            let mut candidates: FxHashMap<JxnSig, (f64, Vec<isobath_graph::SegId>)> = FxHashMap::default();
            for (ai, (asig, acnt, achain)) in base_chains.iter().enumerate() {
                let alen = asig.len();
                if alen < 2 { continue; }
                let max_ov = alen.min(8);
                for ov in (2..=max_ov).rev() {
                    let key = (asig[alen - ov], asig[alen - ov + 1]);
                    let Some(targets) = by_prefix2.get(&key) else { continue };
                    for &bi in targets {
                        if bi == ai { continue; }
                        let (bsig, bcnt, bchain) = &base_chains[bi];
                        if bsig.len() <= ov || bsig[..ov] != asig[alen - ov..] { continue; }
                        let mut msig = Vec::with_capacity(alen + bsig.len() - ov);
                        msig.extend_from_slice(asig);
                        msig.extend_from_slice(&bsig[ov..]);
                        if seen_sigs.contains(&msig) { continue; }
                        // Splice segment chains at the first shared junction bsig[0] = (u0, v0).
                        let (u0, v0) = bsig[0];
                        let Some(pa) = achain.windows(2).position(|w| w[0] == u0 && w[1] == v0) else { continue };
                        let Some(pb) = bchain.windows(2).position(|w| w[0] == u0 && w[1] == v0) else { continue };
                        let mut mchain = Vec::with_capacity(pa + bchain.len() - pb);
                        mchain.extend_from_slice(&achain[..pa]);
                        mchain.extend_from_slice(&bchain[pb..]);
                        if !mchain.windows(2).all(|w| graph.edge_kind(w[0], w[1]).is_some()) { continue; }
                        let score = acnt.min(*bcnt);
                        let ent = candidates.entry(msig).or_insert((score, mchain.clone()));
                        if score > ent.0 {
                            *ent = (score, mchain);
                        }
                    }
                }
            }
            if candidates.is_empty() { break; }
            let mut cvec: Vec<_> = candidates.into_iter().collect();
            cvec.sort_by(|a, b| b.1.0.total_cmp(&a.1.0).then_with(|| a.0.cmp(&b.0)));
            let mut round_added = 0usize;
            for (msig, (score, mchain)) in cvec {
                if n_added >= MAX_BRIDGES { break; }
                seen_sigs.insert(msig.clone());
                let Some(pref) = find_prefix(mchain[0]) else { continue };
                let Some(suff) = find_suffix(*mchain.last().unwrap()) else { continue };
                let mut full = pref;
                if mchain.len() > 1 {
                    full.extend_from_slice(&mchain[1..mchain.len() - 1]);
                    full.extend_from_slice(&suff);
                } else {
                    full.extend_from_slice(&suff[1..]);
                }
                let p = Path(full);
                if graph.contains_path(&p) && seed_set.insert(p.clone()) {
                    seed.push(p);
                    if base_chains.len() < 192 {
                        base_chains.push((msig, score, mchain));
                    }
                    n_added += 1;
                    round_added += 1;
                }
            }
            if round_added == 0 { break; }
        }
    }
}

pub fn run(a: Args) -> anyhow::Result<serde_json::Value> {
    run_with_loci(a, None)
}

/// Solve loci either from disk (`in_memory == None`) or directly from an in-memory `Vec<BuiltLocus>`
/// handed off by `isobath assemble` (skipping gzip decompression and JSON parsing on both passes).
pub(crate) fn run_with_loci(
    a: Args,
    in_memory: Option<Vec<BuiltLocus>>,
) -> anyhow::Result<serde_json::Value> {
    a.validate()?;
    anyhow::ensure!(std::env::var_os("ISOBATH_NO_READ_ENDS").is_none(), "ISOBATH_NO_READ_ENDS is no longer supported; use explicit --refine-ends false");
    anyhow::ensure!(a.trunc_kernel == "exp", "joint likelihood supports --trunc-kernel exp; histogram scores require an explicit legacy ablation");
    let t_start = std::time::Instant::now();
    let cal_sp = if !a.emit_candidates_only {
        let sp = crate::ui::spinner("Calibrating model");
        sp.set_message("scanning loci & estimating library parameters...");
        Some(sp)
    } else {
        None
    };

    // Pass 1 (streaming calibration scan): stream loci in bounded chunks, validate every locus,
    // accumulate exact BayesPhat count tables (160 bytes), keep only the top `locus_jobs_capacity`
    // heaviest loci by `n_paths` for zero-barrier heavy-first scheduling in Pass 2, and retain only
    // stripped single-isoform calibration loci so peak RAM stays small on whole-genome libraries.
    const STREAM_CHUNK_SIZE: usize = 512;
    let thread_budget = rayon::current_num_threads();
    let locus_jobs_capacity = if a.locus_jobs == 0 { thread_budget } else { a.locus_jobs.min(thread_budget) };
    let need_phat = a.end_anchor == "bayes" || a.emit_candidates || (a.novel_prior != "none" && !a.novel_prior.is_empty());
    let zero_bayes = [[(0.0f64, 0.0f64); 5]; 2];
    let mut bayes_annot = zero_bayes;
    let mut bayes_denovo = zero_bayes;
    let mut seen_ids: FxHashSet<String> = FxHashSet::default();
    let mut n_total_loci = 0usize;
    let mut n_annot_spliced = 0usize;
    let mut n_unannot_spliced = 0usize;
    let mut denovo_run = true;
    let mut export_cands: Vec<(f64, String)> = Vec::new();
    let mut annot_calib_loci: Vec<BuiltLocus> = Vec::new();
    let mut denovo_calib_loci: Vec<BuiltLocus> = Vec::new();
    let mut heavy_loci: Vec<(f64, usize, BuiltLocus)> = Vec::with_capacity(locus_jobs_capacity);
    let mut heavy_mem_idx: Vec<(f64, usize)> = Vec::with_capacity(locus_jobs_capacity);

    if let Some(ref mem_loci) = in_memory {
        for (chunk_i, chunk) in mem_loci.chunks(STREAM_CHUNK_SIZE).enumerate() {
            let start_idx = chunk_i * STREAM_CHUNK_SIZE;
            if need_phat {
                let ba = chunk.par_iter().map(|l| accumulate_bayes_phat_annot(l, a.end_cluster_tol)).reduce(|| zero_bayes, merge_bayes_counts);
                bayes_annot = merge_bayes_counts(bayes_annot, ba);
                let annot_den: f64 = (0..2).flat_map(|s| (0..5).map(move |b| bayes_annot[s][b].1)).sum();
                if annot_den < 200.0 || a.unannotated_locus_mode != "legacy" {
                    let bd = chunk.par_iter().map(|l| accumulate_bayes_phat_denovo(l, a.end_cluster_tol)).reduce(|| zero_bayes, merge_bayes_counts);
                    bayes_denovo = merge_bayes_counts(bayes_denovo, bd);
                }
            }
            for (offset, l) in chunk.iter().enumerate() {
                let global_idx = start_idx + offset;
                anyhow::ensure!(
                    seen_ids.insert(l.spec.id.clone()),
                    "in-memory locus {}: duplicate locus id {}",
                    global_idx + 1,
                    l.spec.id
                );
                anyhow::ensure!(l.observation_version == 2,
                    "solve-loci requires observation_version=2; rebuild loci from BAM with this executable.");
                anyhow::ensure!(!a.refine_ends || l.end_refinements.is_some(), "--refine-ends true requires exact snapped-target end_refinements metadata");
                anyhow::ensure!(l.end_support.is_some(), "loci lack independent snapped-target end support");
                anyhow::ensure!(l.classes.iter().all(|c| c.alts.is_empty() && c.err_alts.is_empty()),
                    "joint likelihood requires primary physical chains");

                n_total_loci += 1;
                let has_junction = l.graph.edges.iter().any(|&(_, _, k)| {
                    matches!(k, isobath_graph::EdgeKind::Junction { .. })
                });
                if l.annotated_paths.is_empty() {
                    if has_junction { n_unannot_spliced += 1; }
                } else {
                    if has_junction { n_annot_spliced += 1; }
                    denovo_run = false;
                }
                if a.export_problems > 0 && l.n_paths <= a.path_cap as f64 && l.n_paths >= 10.0 && l.n_reads >= 20 {
                    export_cands.push((l.n_paths, l.spec.id.clone()));
                }
                if locus_jobs_capacity > 0 && l.n_paths > 1.0 {
                    if heavy_mem_idx.len() < locus_jobs_capacity {
                        heavy_mem_idx.push((l.n_paths, global_idx));
                    } else if let Some((min_pos, &(min_np, _))) = heavy_mem_idx
                        .iter()
                        .enumerate()
                        .min_by(|a, b| a.1.0.partial_cmp(&b.1.0).unwrap_or(std::cmp::Ordering::Equal))
                    {
                        if l.n_paths > min_np {
                            heavy_mem_idx[min_pos] = (l.n_paths, global_idx);
                        }
                    }
                }
                if l.annotated_paths.len() == 1 && l.n_reads >= a.em_min_reads {
                    let mut lc = l.clone();
                    lc.end_refinements = None;
                    lc.phased_junction_pairs = None;
                    lc.junction_seq_meta = None;
                    lc.end_seq_meta = None;
                    for c in &mut lc.classes { c.termini = Vec::new(); }
                    annot_calib_loci.push(lc);
                    if a.unannotated_locus_mode == "legacy"
                        && annot_calib_loci.len() >= crate::calibration::MIN_ANNOT_CALIB_LOCI
                        && !denovo_calib_loci.is_empty()
                    {
                        denovo_calib_loci.clear();
                        denovo_calib_loci.shrink_to_fit();
                    }
                } else if (annot_calib_loci.len() < crate::calibration::MIN_ANNOT_CALIB_LOCI
                    || (a.unannotated_locus_mode != "legacy" && denovo_calib_loci.len() < 2048))
                    && crate::calibration::denovo_calibration_path(l, a.em_min_reads).is_some()
                {
                    let mut lc = l.clone();
                    lc.end_refinements = None;
                    lc.phased_junction_pairs = None;
                    lc.end_seq_meta = None;
                    for c in &mut lc.classes { c.termini = Vec::new(); }
                    denovo_calib_loci.push(lc);
                }
            }
        }
    } else {
        crate::validation::for_each_loci_chunk(&a.loci, true, true, STREAM_CHUNK_SIZE, |start_idx, chunk| {
            if need_phat {
                let ba = chunk.par_iter().map(|l| accumulate_bayes_phat_annot(l, a.end_cluster_tol)).reduce(|| zero_bayes, merge_bayes_counts);
                bayes_annot = merge_bayes_counts(bayes_annot, ba);
                let annot_den: f64 = (0..2).flat_map(|s| (0..5).map(move |b| bayes_annot[s][b].1)).sum();
                if annot_den < 200.0 || a.unannotated_locus_mode != "legacy" {
                    let bd = chunk.par_iter().map(|l| accumulate_bayes_phat_denovo(l, a.end_cluster_tol)).reduce(|| zero_bayes, merge_bayes_counts);
                    bayes_denovo = merge_bayes_counts(bayes_denovo, bd);
                }
            }
            for (offset, mut l) in chunk.into_iter().enumerate() {
                let global_idx = start_idx + offset;
                anyhow::ensure!(
                    seen_ids.insert(l.spec.id.clone()),
                    "{}:{}: duplicate locus id {}",
                    a.loci.display(),
                    global_idx + 1,
                    l.spec.id
                );
                anyhow::ensure!(l.observation_version == 2,
                    "solve-loci requires observation_version=2; rebuild loci from BAM with this executable. Use the archived executable for legacy ablations.");
                anyhow::ensure!(!a.refine_ends || l.end_refinements.is_some(), "--refine-ends true requires exact snapped-target end_refinements metadata; rebuild loci or use --refine-ends false for graph endpoints");
                anyhow::ensure!(l.end_support.is_some(), "loci lack independent snapped-target end support; rebuild with the current builder");
                anyhow::ensure!(l.classes.iter().all(|c| c.alts.is_empty() && c.err_alts.is_empty()),
                    "joint likelihood requires primary physical chains; rebuild with --ambig-shift 0 --junction-error 0");

                n_total_loci += 1;
                let has_junction = l.graph.edges.iter().any(|&(_, _, k)| {
                    matches!(k, isobath_graph::EdgeKind::Junction { .. })
                });
                if l.annotated_paths.is_empty() {
                    if has_junction {
                        n_unannot_spliced += 1;
                    }
                } else {
                    if has_junction {
                        n_annot_spliced += 1;
                    }
                    denovo_run = false;
                }
                if a.export_problems > 0 && l.n_paths <= a.path_cap as f64 && l.n_paths >= 10.0 && l.n_reads >= 20 {
                    export_cands.push((l.n_paths, l.spec.id.clone()));
                }
                // Keep the top `locus_jobs_capacity` loci by descending `n_paths` so Pass 2 launches
                // the heaviest loci at t = 0 with zero chunk barriers.
                if locus_jobs_capacity > 0 && l.n_paths > 1.0 {
                    if heavy_loci.len() < locus_jobs_capacity {
                        heavy_loci.push((l.n_paths, global_idx, l.clone()));
                    } else if let Some((min_pos, &(min_np, _, _))) = heavy_loci
                        .iter()
                        .enumerate()
                        .min_by(|a, b| a.1.0.partial_cmp(&b.1.0).unwrap_or(std::cmp::Ordering::Equal))
                    {
                        if l.n_paths > min_np {
                            heavy_loci[min_pos] = (l.n_paths, global_idx, l.clone());
                        }
                    }
                }
                if l.annotated_paths.len() == 1 && l.n_reads >= a.em_min_reads {
                    // Strip read-level/metadata vectors unused by end-model & noise calibration.
                    l.end_refinements = None;
                    l.phased_junction_pairs = None;
                    l.junction_seq_meta = None;
                    l.end_seq_meta = None;
                    for c in &mut l.classes {
                        c.termini = Vec::new();
                    }
                    annot_calib_loci.push(l);
                    if a.unannotated_locus_mode == "legacy"
                        && annot_calib_loci.len() >= crate::calibration::MIN_ANNOT_CALIB_LOCI
                        && !denovo_calib_loci.is_empty()
                    {
                        denovo_calib_loci.clear();
                        denovo_calib_loci.shrink_to_fit();
                    }
                } else if (annot_calib_loci.len() < crate::calibration::MIN_ANNOT_CALIB_LOCI
                    || (a.unannotated_locus_mode != "legacy" && denovo_calib_loci.len() < 2048))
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
    }
    drop(seen_ids);
    let pool_calib = a.unannotated_locus_mode != "legacy";
    let calib_loci: Vec<BuiltLocus> = if pool_calib {
        let mut pooled = annot_calib_loci;
        pooled.extend(denovo_calib_loci);
        pooled
    } else if annot_calib_loci.len() >= crate::calibration::MIN_ANNOT_CALIB_LOCI {
        drop(denovo_calib_loci);
        annot_calib_loci
    } else {
        annot_calib_loci.extend(denovo_calib_loci);
        annot_calib_loci
    };
    tracing::info!("{} loci scanned in {:.1}s ({} retained for calibration)", n_total_loci, t_start.elapsed().as_secs_f64(), calib_loci.len());
    let mut effective_alpha=a.cell_jitter_alpha;
    let mut fitted_channel_background:Option<(f64,f64)>=None;
    let mut channel_calibration_summary=serde_json::Value::Null;
    let (mut em, used) = if a.fit_cell_jitter {
        let config=crate::calibration::ChannelCalibrationConfig{alphas:crate::validation::list("cell-jitter-alphas",&a.cell_jitter_alphas,false)?,background_eps:a.channel_calibration_noise_eps,max_loci:a.channel_calibration_max_loci,dependent_ends:a.dependent_ends};
        let (model,alpha,report)=crate::calibration::fit_joint_channel(&calib_loci,a.em_min_reads,&config).map_err(anyhow::Error::msg).context("all-row channel nuisance calibration")?;
        effective_alpha=alpha;
        fitted_channel_background=Some((report.background_eps,report.final_background_polya_rate));
        channel_calibration_summary=serde_json::json!({"mode":"all_selected_physical_rows_fixed_graph_walk_contamination","selected_alpha":alpha,"selected_dependent_ends":report.selected_dependent_ends,"case_weights":model.joint_cases(),"case_log_odds_ratio":model.joint_cases().log_odds_ratio(),"background_eps":report.background_eps,"background_polya_rate":report.final_background_polya_rate,"loci":report.loci.len(),"dropped_selected_rows":report.dropped_selected_rows,"coordinate_converged":report.final_coordinate_converged});
        std::fs::write(format!("{}.channel_calibration.json",a.out.display()),serde_json::to_vec_pretty(&report)?)?;
        (model,report.loci.len())
    } else { match a.explicit_end_model()? {
        Some(em) => (em, 0),
        None => {
            let (em, used) = estimate_end_model_with(&calib_loci, a.em_min_reads, &a.trunc_kernel, a.calib_reference()?);
            if used < 5 {
                tracing::warn!("only {used} single-isoform loci; falling back to the default end model");
                (EndModel::default(), used)
            } else {
                (em, used)
            }
        }
    }};
    em.validate_joint().map_err(anyhow::Error::msg)?;
    if a.five_prime_mixture {
        let (fitted, report) = crate::calibration::fit_joint_mixture(&calib_loci, a.em_min_reads, em);
        std::fs::write(format!("{}.mixture5.json", a.out.display()), serde_json::to_vec_pretty(&report)?)?;
        em = fitted;
    }
    em.validate_joint().map_err(anyhow::Error::msg)?;
    let background_polya_rate=fitted_channel_background.map_or(em.polya_rate(),|(_,pa)|pa);
    let calib_background_q:Vec<Vec<f64>>=calib_loci.par_iter().map(|l| {
        if l.classes.is_empty() && l.graph.segments.is_empty() { return Ok(Vec::new()); }
        graph_walk_noise(&l.graph,&l.classes,1000.0,background_polya_rate).map_err(anyhow::Error::msg)
            .with_context(||format!("invalid physical observations in {}",l.spec.id))
    }).collect::<anyhow::Result<_>>()?;
    let calib_channels:Vec<Option<CellJitterChannel>>=calib_loci.par_iter().map(|l| {
        if effective_alpha==0.0 || (l.classes.is_empty() && l.graph.segments.is_empty()) {Ok(None)} else {CellJitterChannel::new(&l.graph,&l.classes,effective_alpha).map(Some).map_err(anyhow::Error::msg).with_context(||format!("cell-jitter channel for locus {}",l.spec.id))}
    }).collect::<anyhow::Result<_>>()?;
    if effective_alpha>0.0 || a.fit_cell_jitter {tracing::info!(alpha=effective_alpha,all_row_channel_calibration=a.fit_cell_jitter,background_polya_rate,"experimental endpoint-cell channel and resolved calibration scope");}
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
    let (noise_eps, n_eps) = if let Some((eps,_))=fitted_channel_background {
        (eps,0)
    } else if a.noise_eps > 0.0 {
        (a.noise_eps, 0)
    } else if a.pre_mrna_model {
        let (eps, n_e, pre_med) = estimate_noise_eps_decoupled(&calib_loci, a.em_min_reads);
        tracing::info!(
            eps,
            single_isoform_loci = n_e,
            median_unspliced_pre_mrna_frac = pre_med,
            "decoupled contamination eps from unspliced intronic pre-mRNA"
        );
        (eps, n_e)
    } else {
        estimate_noise_eps(&calib_loci, a.em_min_reads)
    };
    tracing::info!("background weight eps = {noise_eps:.4} (from {n_eps} single-isoform loci; 0 = fixed by flag)");
    std::fs::write(format!("{}.noise.txt", a.out.display()), format!("eps\t{noise_eps}\nsingle_isoform_loci\t{n_eps}\nmodel\t{}\ncalibration_source\t{}\nbackground_polya_rate\t{}\n", a.noise_model,if a.fit_cell_jitter {"fixed_channel_calibration"}else{"identity_calibration_or_explicit"},background_polya_rate))?;

    // Identification-layer parameters.
    let (free_eps, n_free_eps) = if a.identify { estimate_layer_eps(&calib_loci, a.em_min_reads, &a.identify_noise, &em, noise_eps, &calib_background_q, &calib_channels) } else { (f64::NAN, 0) };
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
    let (ratio_cal, ratio_pa_cal, n_ratio, n_ratio_pa) = if a.identify && end_confirm { calibrate_end_null(&calib_loci, a.em_min_reads, &em, layer_eps, a.snap_window, a.end_alpha) } else { (f64::NAN, f64::NAN, 0, 0) };
    // Release calibration memory completely before Pass 2 begins.
    drop(calib_loci);
    drop(calib_background_q);
    drop(calib_channels);

    let ratio_star = if end_confirm {
        resolve_end_ratio_star(ratio_cal, a.end_ratio_floor, a.end_ratio_max_calibrated)
    } else {
        ratio_cal.max(a.end_ratio_floor)
    };
    let ratio_pa_star = if end_confirm {
        resolve_end_ratio_star(ratio_pa_cal, a.end_ratio_floor, a.end_ratio_max_calibrated)
    } else {
        ratio_pa_cal.max(a.end_ratio_floor)
    };
    if end_confirm && a.identify {
        tracing::info!("end-confirmation ratio: calibrated {:.2} (poly(A) {:.2}); used {:.2} (poly(A) {:.2}); clamped to [{}, {}]", ratio_cal, ratio_pa_cal, ratio_star, ratio_pa_star, a.end_ratio_floor, a.end_ratio_max_calibrated);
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
    let bayes_phat: Option<BayesPhat> = if need_phat {
        let ph = if pool_calib {
            finalize_bayes_phat(merge_bayes_counts(bayes_annot, bayes_denovo), zero_bayes)
        } else {
            finalize_bayes_phat(bayes_annot, bayes_denovo)
        };
        if a.end_anchor == "bayes" {
            let bin_labels = ["<=1kb", "1-2kb", "2-3kb", "3-5kb", ">5kb"];
            let side_labels = ["5prime", "3prime"];
            let mut txt = String::from("# R3 phase-7 self-calibrated end-completeness p_hat (B1-corroborated annotated ends)\n");
            txt.push_str(&format!("end_prior_err_pi\t{}\n", a.end_prior_err));
            txt.push_str("side\tlen_bin\tnum_within_50bp\tdenom_terminal_exon_reads\tphat\n");
            for (s, side_label) in side_labels.iter().enumerate() {
                for (b, bin_label) in bin_labels.iter().enumerate() {
                    let (num, den) = ph.counts[s][b];
                    let p = if den >= 1.0 { num / den } else { ph.pooled[s] };
                    txt.push_str(&format!("{side_label}\t{bin_label}\t{num:.1}\t{den:.1}\t{p:.6}\n"));
                }
                txt.push_str(&format!("{side_label}\tpooled\t-\t-\t{:.6}\n", ph.pooled[s]));
            }
            std::fs::write(format!("{}.bayes_phat.txt", a.out.display()), txt)?;
            tracing::info!(pi=a.end_prior_err, phat5_pooled=ph.pooled[0], phat3_pooled=ph.pooled[1], "bayes end model: self-calibrated p_hat");
        }
        Some(ph)
    } else { None };
    let lp = LayerParams { refine_ends:a.refine_ends, measure: &a.identify_noise, eps: layer_eps, delta_mult, ebic_gamma, end_confirm, ratio_star, ratio_pa_star, snap_window: a.snap_window, link_min_reads: a.link_min_reads, end_min_polya: a.end_min_polya, min_unique: a.min_unique, intervals: a.intervals, interval_delta: a.interval_delta, min_share: a.identify_min_share, novel_min_theta: a.novel_min_theta, end_min_dist: a.end_min_dist, end_splice_tol: a.end_splice_tol, annotated_delta_scale: a.annotated_delta_scale, annotated_unique_read: a.annotated_unique_read, end_anchor: a.end_anchor == "read-anchored", a0_end: a.a0_end, end_atom_m: a.end_atom_m, end_cell_tol: a.end_cluster_tol, ont_anchored: a.end_anchor == "ont-anchored", k_ont: a.k_ont, eps_ont: a.eps_ont, k_pa: a.k_pa, ont_novel_ends_anchored: a.ont_novel_ends == "anchored", catalog_tier: a.catalog_tier == "on" || a.catalog_tier == "evidence", catalog_evidence: a.catalog_tier == "evidence", catalog_min_count: a.catalog_min_count, catalog_min_theta: a.catalog_min_theta, bayes: a.end_anchor == "bayes", bayes_pi: a.end_prior_err, bayes_novel_read_anchored: a.bayes_novel_ends == "read-anchored", bayes_adaptive_target: a.bayes_target == "adaptive", bayes_phat: bayes_phat.as_ref(), pre_mrna_model: a.pre_mrna_model };

    let lambdas = crate::validation::list("lambda",&a.lambda,false)?;
    let mut priors: Vec<(String, f64, f64)> = if a.include_free { vec![("free".to_string(), 1.0, 0.0)] } else { Vec::new() };
    for f in crate::validation::list("guided-factors",&a.guided_factors,true)? {
        let name = if f == 0.25 { "guided".to_string() } else { format!("g{}", f) };
        priors.push((name, f, 0.0));
    }
    for b in crate::validation::list("annotation-bonus",&a.annotation_bonus,true)? {
        priors.push((format!("b{}", b), 0.0, b));
    }
    let (novel_prior_model, novel_prior_source, novel_prior_model_sha256) = match a.novel_prior.as_str() {
        "" | "none" => (None, "none".to_string(), None),
        "embedded" => (
            Some(crate::novel_prior::NovelPriorModel::embedded()?),
            "embedded".to_string(),
            Some(crate::novel_prior::EMBEDDED_MODEL_SHA256.to_string()),
        ),
        "embedded-r4" => (
            Some(crate::novel_prior::NovelPriorModel::embedded_r4()?),
            "embedded-r4".to_string(),
            Some(crate::novel_prior::EMBEDDED_R4_MODEL_SHA256.to_string()),
        ),
        "embedded-denovo" => (
            Some(crate::novel_prior::NovelPriorModel::embedded_denovo()?),
            "embedded-denovo".to_string(),
            Some(crate::novel_prior::EMBEDDED_DENOVO_MODEL_SHA256.to_string()),
        ),
        path => {
            let text = std::fs::read_to_string(path)
                .map_err(|e| anyhow::anyhow!("reading --novel-prior {path}: {e}"))?;
            let m = crate::novel_prior::NovelPriorModel::parse(&text)
                .map_err(|e| anyhow::anyhow!("--novel-prior {path}: {e}"))?;
            (Some(m), format!("file:{path}"), Some(crate::novel_prior::model_sha256(&text)))
        }
    };
    let novel_prior_shift = if a.novel_prior_identify_shift { 1.0 } else { 0.0 };
    let unannot_model_active = !denovo_run && a.unannotated_locus_mode != "legacy";
    let unannot_use_denovo_prior = unannot_model_active && novel_prior_source == "embedded-r4";
    let unannot_denovo_prior_model: Option<crate::novel_prior::NovelPriorModel> =
        if unannot_use_denovo_prior {
            Some(crate::novel_prior::NovelPriorModel::embedded_denovo()?)
        } else {
            None
        };
    if unannot_model_active {
        let (sample_m, pi_u) = unannotated_locus_lambda(
            lambdas.first().copied().unwrap_or(64.0),
            n_annot_spliced,
            n_unannot_spliced,
            &a.unannotated_locus_mode,
        );
        tracing::info!(
            mode = a.unannotated_locus_mode.as_str(),
            n_annot_spliced,
            n_unannot_spliced,
            pi_u,
            unannot_lambda = sample_m,
            "empirical-Bayes unannotated-locus routing configured"
        );
    }
    if let Some(m) = novel_prior_model.as_ref() {
        tracing::info!(features = m.features.len(), c_min = m.c_min, c_max = m.c_max,
            source = novel_prior_source.as_str(), sha256 = novel_prior_model_sha256.as_deref().unwrap_or(""),
            identify_shift = novel_prior_shift, depth_aware = a.novel_prior_depth_aware,
            "novel-prior enabled");
    }
    let export_set: std::collections::HashSet<String> = {
        export_cands.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap());
        export_cands.into_iter().take(a.export_problems).map(|(_, id)| id).collect()
    };
    if !export_set.is_empty() {
        std::fs::create_dir_all(format!("{}.problems", a.out.display()))?;
    }

    type LocusResult = (Vec<PathCall>, Vec<LocusLayerOut>, (String, f64, bool), Option<ColgenRow>, Vec<ObjRow>, Vec<CandidateRow>);
    let t_solve = std::time::Instant::now();
    if let Some(sp) = cal_sp {
        sp.finish_and_clear();
        let cal_detail = if let Some(ref ph) = bayes_phat {
            format!(
                "5' {:.0}% · 3' {:.0}% complete · ε = {:.3} ({})",
                100.0 * ph.pooled[0],
                100.0 * ph.pooled[1],
                noise_eps,
                crate::ui::fmt_secs(t_start.elapsed().as_secs_f64())
            )
        } else {
            format!(
                "ε = {:.3} ({})",
                noise_eps,
                crate::ui::fmt_secs(t_start.elapsed().as_secs_f64())
            )
        };
        crate::ui::step_done("Calibrated model", &cal_detail);
    }
    let locus_jobs_resolved = locus_jobs_capacity.min(n_total_loci);
    tracing::info!(requested=a.locus_jobs,resolved=locus_jobs_resolved,thread_budget,
        "concurrent whole-locus solve limit (bounded continuous streaming pipeline)");
    let completed = std::sync::atomic::AtomicUsize::new(0);
    let solve_pb = if !a.emit_candidates_only {
        crate::ui::progress_bar(n_total_loci as u64, "Solving loci", "loci")
    } else {
        indicatif::ProgressBar::hidden()
    };

    // Open streaming output writers before Pass 2 so every chunk is flushed and released immediately.
    let use_clean_names = a.clean_names && lambdas.len() == 1 && priors.len() == 1 && a.identify;
    let mut cand_writer = if a.emit_candidates || a.emit_candidates_only {
        let mut cw = BufWriter::new(File::create(format!("{}.candidates.tsv", a.out.display()))?);
        write!(cw, "locus\tchrom\tstrand\tpath\tis_annotated\tis_multiexon\tell")?;
        for name in crate::novel_prior::FEATURE_NAMES { write!(cw, "\t{name}")?; }
        writeln!(cw, "\texons")?;
        Some(cw)
    } else {
        None
    };
    let mut timing_writer = if !a.emit_candidates_only {
        let mut w = BufWriter::new(File::create(format!("{}.timing.tsv", a.out.display()))?);
        writeln!(w, "locus\tn_classes\tn_graph_paths\tn_candidates\tselection_runs\tidentification_runs\tcandidate_generation_micros\tselection_setup_micros\tsupport_selection_micros\tidentification_micros\tother_micros\ttotal_micros")?;
        Some(w)
    } else {
        None
    };
    let mut obj_writer = if !a.emit_candidates_only {
        let mut w = BufWriter::new(File::create(format!("{}.objective.tsv", a.out.display()))?);
        writeln!(w, "locus\tlambda\tprior\tpenalized\tloglik\tn_selected\tn_candidates\tfit_converged\tfit_optimality_gap\tfit_iters\tsearch_nonconverged\tsearch_max_gap\tsearch_bound_decisions\tinitial_fit_reused\tfit_status")?;
        Some(w)
    } else {
        None
    };
    let mut tsv = if !a.emit_candidates_only {
        let mut w = BufWriter::new(File::create(format!("{}.paths.tsv", a.out.display()))?);
        writeln!(w, "locus\tchrom\tstrand\tlambda\tprior\tpath\ttheta\tnovel_junctions\tnovel_ends\tannotated_id\tn_compatible\texons")?;
        Some(w)
    } else {
        None
    };
    let mut skipped = if !a.emit_candidates_only {
        let mut w = BufWriter::new(File::create(format!("{}.loci.tsv", a.out.display()))?);
        writeln!(w, "locus\tn_paths\tskipped")?;
        Some(w)
    } else {
        None
    };
    let mut gtfs: std::collections::BTreeMap<(String, String), BufWriter<File>> = Default::default();
    let gtf_path_for = |key: &(String, String)| -> String {
        if use_clean_names {
            if key.1.ends_with("-rep") {
                return format!("{}.gtf", a.out.display());
            } else if key.1.ends_with("-id") {
                return format!("{}.identified.gtf", a.out.display());
            } else if key.1.ends_with("-fam") {
                return format!("{}.all_members.gtf", a.out.display());
            }
        }
        format!("{}.lambda{}.{}.gtf", a.out.display(), key.0, key.1)
    };
    let open_gtf = |gtfs: &mut std::collections::BTreeMap<(String, String), BufWriter<File>>, key: (String, String)| -> anyhow::Result<()> {
        if let std::collections::btree_map::Entry::Vacant(e) = gtfs.entry(key) {
            let f = File::create(gtf_path_for(e.key()))?;
            e.insert(BufWriter::new(f));
        }
        Ok(())
    };
    if !a.emit_candidates_only {
        for &lambda in &lambdas {
            for (prior, _, _) in &priors {
                if !use_clean_names {
                    open_gtf(&mut gtfs, (lambda.to_string(), prior.clone()))?;
                }
                if a.identify {
                    for tier in ["id", "rep", "fam"] {
                        open_gtf(&mut gtfs, (lambda.to_string(), format!("{prior}-{tier}")))?;
                    }
                }
            }
        }
    }
    let mut colgen_writer: Option<BufWriter<File>> = None;
    let mut columns_writer = if !a.emit_candidates_only && a.colgen_dump_columns {
        let mut w = BufWriter::new(File::create(format!("{}.columns.tsv", a.out.display()))?);
        writeln!(w, "locus\tpath")?;
        Some(w)
    } else {
        None
    };
    let mut counts_writers: std::collections::BTreeMap<String, BufWriter<File>> = Default::default();
    let mut id_writers = if !a.emit_candidates_only && a.identify {
        for &lambda in &lambdas {
            for (prior, _, _) in &priors {
                let key = format!("lambda{lambda}.{prior}");
                let counts_path = if use_clean_names {
                    format!("{}.counts.tsv", a.out.display())
                } else {
                    format!("{}.{}.counts.tsv", a.out.display(), key)
                };
                let mut file = BufWriter::new(File::create(counts_path)?);
                writeln!(file, "transcript_id\tassigned_read_count\tquantification_target\tfamily_id\tlocus\ttheta\ttheta_lo\ttheta_hi\tinterval_delta\tinterval_scope\tinterval_status\tinterval_nonconverged_fits\tinterval_max_optimality_gap\tmerged_end_variant_ids")?;
                counts_writers.insert(key, file);
            }
        }
        let mut mtsv = BufWriter::new(File::create(format!("{}.mass.tsv", a.out.display()))?);
        writeln!(mtsv, "locus\tlambda\tprior\ttotal_modeled_reads\treported_assigned_reads\tunreported_assigned_reads\tpre_mrna_assigned_reads\tbackground_assigned_reads\tunexplained_reads\teps\tfit_converged\tfit_optimality_gap\tnuisance_nonconverged\tnuisance_max_gap\tfit_status")?;
        let mut atsv = BufWriter::new(File::create(format!("{}.abundance.tsv", a.out.display()))?);
        writeln!(atsv, "transcript_id\tlocus\tlambda\tprior\ttheta\tassigned_read_count\ttier\tfamily_id\tquantification_target\tmerged_into")?;
        let mut itsv = BufWriter::new(File::create(format!("{}.identify.tsv", a.out.display()))?);
        writeln!(itsv, "locus\tchrom\tstrand\tlambda\tprior\tpath\tannotated_id\tin_selection\texcluded\ttier\tevidence\tlrt\tdelta\ttheta\ttheta_reported\ttheta_lo\ttheta_hi\tn_compatible\tn_unique\tnovel_junctions\tnovel_ends\tunconfirmed_ends\tfamily\tover_cap\texons\tlrt_scope\tinterval_status\tinterval_nonconverged_fits\tinterval_max_optimality_gap")?;
        let mut ftsv = BufWriter::new(File::create(format!("{}.families.tsv", a.out.display()))?);
        writeln!(ftsv, "locus\tlambda\tprior\tfamily\tmembers\trepresentative\tjoint_lrt\treported\ttheta\tassigned_read_count\ttheta_lo\ttheta_hi\tquantification_target\tlrt_scope\tinterval_status\tinterval_nonconverged_fits\tinterval_max_optimality_gap")?;
        let mut etsv = BufWriter::new(File::create(format!("{}.ends.tsv", a.out.display()))?);
        writeln!(etsv, "locus\tlambda\tprior\tseg\tis_start\tn\tn_polya\texpected\texpected_polya\tratio\tconfirmed")?;
        Some((mtsv, atsv, itsv, ftsv, etsv))
    } else {
        None
    };

    #[derive(Default)]
    struct SolveCounters {
        n_loci: usize,
        n_cand: usize,
        slow_loci: usize,
        reported_total: usize,
        reported_annotated: usize,
        reported_novel: usize,
        families_reported: usize,
        selection_nonconverged: usize,
        selection_no_supported_signal: usize,
        selection_infeasible_background_only: usize,
        initial_fit_runs: usize,
        initial_fit_reuses: usize,
        initial_analytic_bg_evals: usize,
        initial_analytic_bg_reuses: usize,
        search_bound_decisions: usize,
        search_nonconverged_fits: usize,
        id_nonconverged: usize,
        id_no_signal: usize,
        id_infeasible: usize,
        id_infeasible_bg_only: usize,
        nuisance_nonconverged: usize,
        pricing_truncated: usize,
        pricing_master_nonconverged: usize,
        skipped_over_cap: usize,
    }
    let mut ctrs = SolveCounters::default();

    // Pass 2 (bounded continuous streaming pipeline with heavy-first pre-seed and zero chunk barriers):
    //   Reader thread -> sync_channel(2 * workers) -> Rayon workers -> done channel -> Writer thread (BTreeMap reorder).
    heavy_loci.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.1.cmp(&b.1)));
    heavy_mem_idx.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.1.cmp(&b.1)));
    let heavy_indices: FxHashSet<usize> = heavy_loci.iter().map(|(_, idx, _)| *idx).collect();

    enum WorkItem {
        Heavy(usize, Box<BuiltLocus>),
        Raw(usize, crate::validation::RawLociRecord),
    }
    struct DoneItem {
        idx: usize,
        locus_id: String,
        n_classes: usize,
        n_paths: f64,
        is_unannotated: bool,
        result: LocusResult,
        timing: LocusTiming,
    }

    let n_workers = locus_jobs_capacity.max(1);
    let (tx_work, rx_work) = std::sync::mpsc::sync_channel::<WorkItem>(n_workers * 2);
    let rx_work = std::sync::Mutex::new(rx_work);
    let (tx_done, rx_done) = std::sync::mpsc::channel::<anyhow::Result<DoneItem>>();
    let export_errors = std::sync::Mutex::new(Vec::<String>::new());

    let loci_path_ref = &a.loci;
    let a_ref = &a;
    let lp_ref = &lp;
    let lambdas_ref = &lambdas;
    let priors_ref = &priors;
    let novel_prior_ref = novel_prior_model.as_ref();
    let export_set_ref = &export_set;
    let completed_ref = &completed;
    let solve_pb_ref = &solve_pb;
    let export_errors_ref = &export_errors;

    std::thread::scope(|scope| -> anyhow::Result<()> {
        let reader_handle = scope.spawn(move || -> anyhow::Result<()> {
            if let Some(mem_loci) = in_memory {
                let mut slots: Vec<Option<BuiltLocus>> = mem_loci.into_iter().map(Some).collect();
                for (_, idx) in heavy_mem_idx {
                    if let Some(locus) = slots[idx].take() {
                        if tx_work.send(WorkItem::Heavy(idx, Box::new(locus))).is_err() {
                            return Ok(());
                        }
                    }
                }
                for (idx, slot) in slots.into_iter().enumerate() {
                    if let Some(locus) = slot {
                        if tx_work.send(WorkItem::Heavy(idx, Box::new(locus))).is_err() {
                            break;
                        }
                    }
                }
                return Ok(());
            }
            for (_, idx, locus) in heavy_loci {
                if tx_work.send(WorkItem::Heavy(idx, Box::new(locus))).is_err() {
                    return Ok(());
                }
            }
            let mut reader = crate::validation::LociRecordReader::open(loci_path_ref)?;
            let mut idx = 0usize;
            while let Some(raw) = reader
                .read_record()
                .with_context(|| format!("{}:{}: read locus record", loci_path_ref.display(), idx + 1))?
            {
                if !heavy_indices.contains(&idx) && tx_work.send(WorkItem::Raw(idx, raw)).is_err() {
                    break;
                }
                idx += 1;
            }
            Ok(())
        });

        let writer_handle = scope.spawn(|| -> anyhow::Result<()> {
            let mut reorder: std::collections::BTreeMap<usize, DoneItem> = std::collections::BTreeMap::new();
            let mut next_write = 0usize;
            let mut write_one = |item: DoneItem| -> anyhow::Result<()> {
                let DoneItem {
                    locus_id,
                    n_classes,
                    n_paths,
                    is_unannotated: is_unannotated_locus,
                    result: (calls, layers, (id, np, sk), colgen_row, objs, cand_rows),
                    timing: t,
                    ..
                } = item;
                ctrs.n_loci += 1;
                if t.total_micros >= 30_000_000 {
                    ctrs.slow_loci += 1;
                }
                if sk {
                    ctrs.skipped_over_cap += 1;
                }
                if let Some(cw) = cand_writer.as_mut() {
                    for c in &cand_rows {
                        write!(cw, "{}\t{}\t{}\t{}\t{}\t{}\t{:.6}", c.locus, c.chrom, c.strand, c.path,
                            c.feat.is_annotated, c.feat.is_multiexon, c.ell)?;
                        for v in &c.feat.values {
                            if v.is_finite() { write!(cw, "\t{v:.6}")?; } else { write!(cw, "\tNA")?; }
                        }
                        writeln!(cw, "\t{}", c.exons)?;
                        ctrs.n_cand += 1;
                    }
                }
                if a_ref.emit_candidates_only {
                    return Ok(());
                }
                if let Some(w) = timing_writer.as_mut() {
                    writeln!(w, "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", locus_id, n_classes, n_paths, t.n_candidates, t.selection_runs, t.identification_runs, t.candidate_generation_micros, t.selection_setup_micros, t.support_selection_micros, t.identification_micros, t.other_micros(), t.total_micros)?;
                }
                if let Some(ow) = obj_writer.as_mut() {
                    for r in &objs {
                        if r.n_selected > 0 && !r.fit_converged { ctrs.selection_nonconverged += 1; }
                        if r.n_selected == 0 {
                            ctrs.selection_no_supported_signal += 1;
                            if !r.fit_converged { ctrs.selection_infeasible_background_only += 1; }
                            if r.initial_fit_reused { ctrs.initial_analytic_bg_reuses += 1; } else { ctrs.initial_analytic_bg_evals += 1; }
                        } else if r.initial_fit_reused {
                            ctrs.initial_fit_reuses += 1;
                        } else {
                            ctrs.initial_fit_runs += 1;
                        }
                        ctrs.search_bound_decisions += r.search_bound_decisions;
                        ctrs.search_nonconverged_fits += r.search_nonconverged;
                        writeln!(ow, "{}\t{}\t{}\t{:.6}\t{:.6}\t{}\t{}\t{}\t{:.10}\t{}\t{}\t{:.10}\t{}\t{}\t{}", r.locus, r.lambda, r.prior, r.penalized, r.loglik, r.n_selected, r.n_candidates, r.fit_converged, r.fit_optimality_gap, r.fit_iters, r.search_nonconverged, r.search_max_gap, r.search_bound_decisions, r.initial_fit_reused, r.fit_status())?;
                    }
                }
                if let Some(r) = colgen_row.as_ref() {
                    if r.truncated { ctrs.pricing_truncated += 1; }
                    ctrs.pricing_master_nonconverged += r.master_nonconverged;
                    if colgen_writer.is_none() {
                        let mut cw = BufWriter::new(File::create(format!("{}.colgen.tsv", a_ref.out.display()))?);
                        writeln!(cw, "locus\tn_paths\tn_columns\tn_annotated\trounds\tpricing_calls\tmax_states\ttruncated\tfinal_gap\tbest_rejected_gain\trepaired\tmicros\ttermination\tfinal_gap_valid\tmaster_nonconverged\tmaster_max_gap\tfinal_master_converged\tfinal_master_gap\tmatrix_micros\tmaster_micros\tpricing_micros")?;
                        colgen_writer = Some(cw);
                    }
                    if let Some(cw) = colgen_writer.as_mut() {
                        writeln!(
                            cw,
                            "{}\t{:.6e}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{}\t{}\t{:.10}\t{}\t{:.10}\t{}\t{}\t{}",
                            r.locus, r.n_paths, r.n_columns, r.n_annotated, r.rounds, r.pricing_calls, r.max_states, r.truncated, r.final_gap, r.best_rejected_gain, r.repaired, r.micros, r.termination, r.final_gap_valid,
                            r.master_nonconverged, r.master_max_gap, r.final_master_converged, r.final_master_gap, r.matrix_micros, r.master_micros, r.pricing_micros
                        )?;
                    }
                    if let Some(cw) = columns_writer.as_mut() {
                        for p in &r.columns {
                            writeln!(cw, "{}\t{}", r.locus, p)?;
                        }
                    }
                }
                if let Some(sw) = skipped.as_mut() {
                    writeln!(sw, "{id}\t{np}\t{sk}")?;
                }
                if let Some(tw) = tsv.as_mut() {
                    for c in &calls {
                        if !use_clean_names {
                            let key = (format!("{}", c.lambda), c.prior.clone());
                            open_gtf(&mut gtfs, key.clone())?;
                            let w = gtfs.get_mut(&key).unwrap();
                            let tid = tid_of(&c.locus, &c.path);
                            let (s0, e0) = (c.exons[0].0, c.exons.last().unwrap().1);
                            writeln!(w, "{}\tisobath\ttranscript\t{}\t{}\t.\t{}\t.\tgene_id \"{}\"; transcript_id \"{}\"; theta \"{:.6}\";", c.chrom, s0 + 1, e0, c.strand, c.locus, tid, c.theta)?;
                            for (s, e) in &c.exons {
                                writeln!(w, "{}\tisobath\texon\t{}\t{}\t.\t{}\t.\tgene_id \"{}\"; transcript_id \"{}\";", c.chrom, s + 1, e, c.strand, c.locus, tid)?;
                            }
                        }
                        writeln!(
                            tw,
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
                if let Some((mtsv, atsv, itsv, ftsv, etsv)) = id_writers.as_mut() {
                    for lo in &layers {
                        let mass = &lo.mass;
                        match mass.fit_status {
                            "iteration_limit" => ctrs.id_nonconverged += 1,
                            "no_signal_candidate" => ctrs.id_no_signal += 1,
                            "infeasible" => ctrs.id_infeasible += 1,
                            "infeasible_background_only" => ctrs.id_infeasible_bg_only += 1,
                            _ => {}
                        }
                        ctrs.nuisance_nonconverged += mass.nuisance_nonconverged;
                        writeln!(mtsv, "{}\t{}\t{}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{}\t{:.10}\t{}\t{:.10}\t{}", mass.locus,mass.lambda,mass.prior,mass.total,mass.reported,mass.unreported,mass.pre_mrna,mass.background,mass.unexplained,mass.eps,mass.fit_converged,mass.fit_optimality_gap,mass.nuisance_nonconverged,mass.nuisance_max_gap,mass.fit_status)?;
                        let (dedup_suppressed, dedup_extra, dedup_merged, dedup_merged_into) = if a_ref.dedup_end_variants {
                            dedup_reported(
                                &lo.calls,
                                a_ref.end_cluster_tol,
                                a_ref.end_min_dist.round() as i64,
                                (denovo_run || unannot_model_active) && is_unannotated_locus,
                            )
                        } else {
                            (std::collections::HashSet::new(), std::collections::HashMap::new(), std::collections::HashMap::new(), std::collections::HashMap::new())
                        };
                        for (ci, c) in lo.calls.iter().enumerate() {
                            let is_suppressed = dedup_suppressed.contains(&ci);
                            let merged_into = if is_suppressed {
                                dedup_merged_into.get(&ci)
                                    .map(|&seed| tid_of(&lo.calls[seed].locus, &lo.calls[seed].path))
                                    .unwrap_or_else(|| ".".into())
                            } else {
                                ".".into()
                            };
                            let (extra_assigned, extra_theta) = dedup_extra.get(&ci).copied().unwrap_or((0.0, 0.0));
                            let reported_assigned = c.assigned_reads_reported + extra_assigned;
                            let reported_theta = c.theta_reported + extra_theta;
                            let merged_ids = dedup_merged.get(&ci).map(|v| v.join(",")).unwrap_or_else(|| ".".into());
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
                            let family_id = c.family.map(|f| format!("{}.{}",c.locus,f)).unwrap_or_else(||".".into());
                            let target = if c.tier == TIER_REPRESENTATIVE { "family" } else { "transcript" };
                            writeln!(atsv, "{}\t{}\t{}\t{}\t{:.10}\t{:.8}\t{}\t{}\ttranscript\t{}",tid,c.locus,c.lambda,c.prior,c.theta,c.assigned_reads,tier_name,family_id,merged_into)?;
                            if !is_suppressed && (c.tier == TIER_IDENTIFIED || c.tier == TIER_REPRESENTATIVE || c.catalog_promoted) {
                                if (c.lambda - lambdas_ref[0]).abs() < 1e-12 && c.prior == priors_ref[0].0 {
                                    ctrs.reported_total += 1;
                                    if c.annotated_id.is_some() { ctrs.reported_annotated += 1; } else { ctrs.reported_novel += 1; }
                                }
                                let w = counts_writers.get_mut(&format!("lambda{}.{}",c.lambda,c.prior)).expect("initialized count table");
                                writeln!(w,"{}\t{:.8}\t{}\t{}\t{}\t{:.10}\t{}\t{}\t{:.10}\tfull_candidate_support_conditional\t{}\t{}\t{:.10}\t{}",tid,reported_assigned,target,family_id,c.locus,reported_theta,interval_decimal(c.theta_lo,8,false),interval_decimal(c.theta_hi,8,true),c.interval_delta,c.interval_status,c.interval_nonconverged_fits,c.interval_max_optimality_gap,merged_ids)?;
                            }
                            let (s0, e0) = (c.exons[0].0, c.exons.last().unwrap().1);
                            let mut attrs = format!(
                                "gene_id \"{}\"; transcript_id \"{}\"; theta \"{:.6}\"; theta_lo \"{}\"; theta_hi \"{}\"; tier \"{}\"; evidence \"{}\"; lrt \"{:.2}\"; delta \"{:.2}\"; n_unique \"{:.0}\"; annotated_id \"{}\"; family \"{}\";",
                                c.locus,
                                tid,
                                if c.tier == TIER_MEMBER { c.theta } else { reported_theta },
                                interval_decimal(c.theta_lo,6,false),
                                interval_decimal(c.theta_hi,6,true),
                                tier_name,
                                evidence,
                                c.lrt,
                                c.delta,
                                c.n_unique,
                                c.annotated_id.clone().unwrap_or_else(|| ".".into()),
                                c.family.map(|f| format!("{}.{}", c.locus, f)).unwrap_or_else(|| ".".into())
                            );
                            attrs.push_str(&format!(" assigned_read_count \"{:.8}\"; quantification_target \"{}\"; interval_target \"{}\"; interval_delta \"{:.10}\"; interval_scope \"full_candidate_support_conditional\";", if c.tier == TIER_MEMBER {c.assigned_reads} else {reported_assigned},target,target,c.interval_delta));
                            attrs.push_str(&format!(" lrt_scope \"conservative_likelihood_drop_lower_bound\"; interval_status \"{}\"; interval_nonconverged_fits \"{}\"; interval_max_optimality_gap \"{:.10}\"; merged_end_variant_ids \"{}\";",c.interval_status,c.interval_nonconverged_fits,c.interval_max_optimality_gap,merged_ids));
                            if c.catalog_promoted { attrs.push_str(" catalog_promoted \"true\";"); }
                            let suffixes: &[&str] = if is_suppressed {
                                &["fam"]
                            } else if c.catalog_promoted {
                                &["id", "rep", "fam"]
                            } else {
                                match c.tier {
                                    TIER_IDENTIFIED => &["id", "rep", "fam"],
                                    TIER_REPRESENTATIVE => &["rep", "fam"],
                                    TIER_MEMBER => &["fam"],
                                    _ => &[],
                                }
                            };
                            for suf in suffixes {
                                let key = (format!("{}", c.lambda), format!("{}-{}", c.prior, suf));
                                open_gtf(&mut gtfs, key.clone())?;
                                let w = gtfs.get_mut(&key).unwrap();
                                writeln!(w, "{}\tisobath\ttranscript\t{}\t{}\t.\t{}\t.\t{}", c.chrom, s0 + 1, e0, c.strand, attrs)?;
                                for (s, e) in &c.exons {
                                    writeln!(w, "{}\tisobath\texon\t{}\t{}\t.\t{}\t.\tgene_id \"{}\"; transcript_id \"{}\";", c.chrom, s + 1, e, c.strand, c.locus, tid)?;
                                }
                            }
                            if !is_suppressed {
                                writeln!(
                                    itsv,
                                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{:.6}\t{:.6}\t{}\t{}\t{:.1}\t{:.1}\t{}\t{}\t{}\t{}\t{}\t{}\tconservative_likelihood_drop_lower_bound\t{}\t{}\t{:.10}",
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
                                    interval_decimal(c.theta_lo,4,false),
                                    interval_decimal(c.theta_hi,4,true),
                                    c.n_compatible,
                                    c.n_unique,
                                    c.novel_junctions,
                                    c.novel_ends,
                                    c.unconfirmed_ends,
                                    c.family.map(|f| f.to_string()).unwrap_or_else(|| ".".into()),
                                    c.over_cap,
                                    c.exons.iter().map(|(s, e)| format!("{s}-{e}")).collect::<Vec<_>>().join(","),
                                    c.interval_status, c.interval_nonconverged_fits, c.interval_max_optimality_gap
                                )?;
                            }
                        }
                        for f in &lo.families {
                            if f.reported && (f.lambda - lambdas_ref[0]).abs() < 1e-12 && f.prior == priors_ref[0].0 {
                                ctrs.families_reported += 1;
                            }
                            writeln!(ftsv, "{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{}\t{:.10}\t{:.8}\t{}\t{}\tfamily\tconservative_likelihood_drop_lower_bound\t{}\t{}\t{:.10}", f.locus, f.lambda, f.prior, f.id, f.members, f.representative, f.joint_lrt, f.reported, f.theta, f.assigned_reads, interval_decimal(f.theta_lo,8,false), interval_decimal(f.theta_hi,8,true), f.interval_status, f.interval_nonconverged_fits, f.interval_max_optimality_gap)?;
                        }
                        for e in &lo.ends {
                            let ratio = if e.expected > 0.0 { e.n / e.expected } else { f64::INFINITY };
                            writeln!(etsv, "{}\t{}\t{}\t{}\t{}\t{:.1}\t{:.1}\t{:.3}\t{:.3}\t{:.3}\t{}", e.locus, e.lambda, e.prior, e.seg, e.is_start, e.n, e.n_polya, e.expected, e.expected_polya, ratio, e.confirmed)?;
                        }
                    }
                }
                Ok(())
            };
            for msg in rx_done {
                let item = msg?;
                reorder.insert(item.idx, item);
                while let Some(ready) = reorder.remove(&next_write) {
                    write_one(ready)?;
                    next_write += 1;
                }
            }
            for (_, ready) in reorder {
                write_one(ready)?;
            }
            Ok(())
        });

        let solve_one = |idx: usize, locus: BuiltLocus| -> anyhow::Result<DoneItem> {
            let l = &locus;
            let timer = std::time::Instant::now();
            tracing::debug!(locus=%l.spec.id,classes=l.classes.len(),graph_paths=l.n_paths,"locus solve started");
            let bg_q: Vec<f64> = if l.classes.is_empty() && l.graph.segments.is_empty() {
                Vec::new()
            } else {
                graph_walk_noise(&l.graph, &l.classes, 1000.0, background_polya_rate)
                    .map_err(anyhow::Error::msg)
                    .with_context(|| format!("invalid physical observations in {}", l.spec.id))?
            };
            let channel: Option<CellJitterChannel> = if effective_alpha == 0.0 || (l.classes.is_empty() && l.graph.segments.is_empty()) {
                None
            } else {
                Some(
                    CellJitterChannel::new(&l.graph, &l.classes, effective_alpha)
                        .map_err(anyhow::Error::msg)
                        .with_context(|| format!("cell-jitter channel for locus {}", l.spec.id))?,
                )
            };
            let mut timing = LocusTiming::default();
            let mut compute = || -> LocusResult {
            let a = a_ref;
            let lp = lp_ref;
            let lambdas = lambdas_ref;
            let priors = priors_ref;
            let novel_prior_model = novel_prior_ref;
            let export_set = export_set_ref;
            let export_errors = export_errors_ref;
            let mut calls = Vec::new();
            let mut layers = Vec::new();
            let mut objs: Vec<ObjRow> = Vec::new();
            let mut colgen_row = None;
            let graph = SpliceGraph::from_export(&l.graph);
            let (seg_lens, exonic_len) = segment_lengths(l);
            let build_lik = |ps: &[Path]| -> LikMatrix {
                let lik = match channel.as_ref() {Some(ch)=>LikMatrix::build_with_channel(&LikelihoodModel::L1(em),&l.classes,ps,&|s|seg_lens[s as usize],ch),None=>LikMatrix::build(&LikelihoodModel::L1(em), &l.classes, ps, &|s| seg_lens[s as usize])};
                match a.noise_model.as_str() {
                    "graph-walk" => lik.with_background(noise_eps, bg_q.clone()).expect("validated background parameters"),
                    "empirical" => lik.with_empirical_noise(noise_eps),
                    "uniform" => lik.with_uniform_noise(noise_eps),
                    "span-k" | "span" => {
                        let polya: Vec<bool> = l.classes.iter().map(|c| c.polya).collect();
                        let k = if a.noise_model == "span-k" { n_distinct_chains(&l.classes) } else { 0 };
                        lik.with_span_noise(noise_eps, exonic_len, k, em.polya_rate(), &polya)
                    }
                    "const" => lik.with_noise(noise_eps, a.noise_q),
                    _ => unreachable!("validated noise model"),
                }
            };
            // R4 WS2: build pairwise-phased consecutive-junction set when --phase-junction-pairs is enabled.
            let phased_allowed: Option<FxHashSet<isobath_graph::JxnPair>> = if a.phase_junction_pairs {
                let mut set = FxHashSet::default();
                if let Some(ref pairs) = l.phased_junction_pairs {
                    for &(u1, v1, u2, v2, cnt, is_ann) in pairs {
                        if is_ann || cnt >= a.min_phase_pair_reads {
                            set.insert(((u1, v1), (u2, v2)));
                        }
                    }
                } else {
                    let is_jxn = |u: isobath_graph::SegId, v: isobath_graph::SegId| {
                        matches!(graph.edge_kind(u, v), Some(isobath_graph::EdgeKind::Junction { .. }))
                    };
                    for (_, ap) in &l.annotated_paths {
                        let jxns: Vec<_> = ap.0.windows(2).filter(|w| is_jxn(w[0], w[1])).map(|w| (w[0], w[1])).collect();
                        for pw in jxns.windows(2) { set.insert((pw[0], pw[1])); }
                    }
                    let mut pcnt: FxHashMap<isobath_graph::JxnPair, f64> = FxHashMap::default();
                    for c in &l.classes {
                        let jxns: Vec<_> = c.chain.windows(2).filter(|w| is_jxn(w[0], w[1])).map(|w| (w[0], w[1])).collect();
                        for pw in jxns.windows(2) { *pcnt.entry((pw[0], pw[1])).or_insert(0.0) += c.count; }
                    }
                    for (pair, cnt) in pcnt {
                        if cnt >= a.min_phase_pair_reads as f64 { set.insert(pair); }
                    }
                }
                Some(set)
            } else { None };
            let enumeration_timer=std::time::Instant::now();
            // A1 candidate-first (ported from r2dev_09_ablate): "observed" forces the colgen code path
            // for every locus (seed = annotated ∪ observed complete read chains, zero pricing rounds).
            // R4 "observed-chain": superset of "observed" that also seeds any witnessed multi-exon
            // read chain by extending its terminal exons along Adjacent edges only to admitted ends.
            let observed = a.candidates == "observed" || a.candidates == "observed-chain";
            let observed_chain = a.candidates == "observed-chain";
            let enumerated = if observed || a.solver == "colgen" {
                None
            } else if let Some(ref allowed) = phased_allowed {
                graph.enumerate_paths_phased(a.path_cap, allowed)
            } else {
                graph.enumerate_paths(a.path_cap)
            };
            timing.candidate_generation_micros+=enumeration_timer.elapsed().as_micros();
            let use_colgen = enumerated.is_none() && (observed || a.solver == "colgen" || a.solver == "auto");
            if enumerated.is_none() && !use_colgen {
                if a.identify && a.identify_over_cap && !l.classes.is_empty() && !l.annotated_paths.is_empty() {
                    // Annotated-only identification: the candidate list is the annotated paths.
                    let ann_paths: Vec<Path> = l.annotated_paths.iter().map(|(_, p)| p.clone()).collect();
                    timing.n_candidates=ann_paths.len();
                    for &m in lambdas {
                        for (prior, _, _) in priors {
                            let identification_timer=std::time::Instant::now();
                            layers.push(identify_locus(l, &graph, &ann_paths, &[], m, prior, &em, &seg_lens, exonic_len, lp, &bg_q, channel.as_ref(), true, &[], 0.0));
                            timing.identification_micros+=identification_timer.elapsed().as_micros(); timing.identification_runs+=1;
                        }
                    }
                }
                return (calls, layers, (l.spec.id.clone(), l.n_paths, true), None, objs, Vec::new());
            }
            if l.classes.is_empty() {
                return (calls, layers, (l.spec.id.clone(), l.n_paths, false), None, objs, Vec::new());
            }
            let mut paths: Vec<Path> = match enumerated {
                Some(p) => p,
                None => {
                    let t0 = std::time::Instant::now();
                    let mut seed_seen: FxHashSet<Path> = FxHashSet::default();
                    let mut seed: Vec<Path> = l.annotated_paths.iter()
                        .map(|(_, p)| p.clone())
                        .filter(|p| graph.contains_path(p) && seed_seen.insert(p.clone()))
                        .collect();
                    if observed {
                        // A1/R4 candidate-first: pool is annotated ∪ observed complete read chains
                        // (plus adjacent-extended witnessed chains under `observed-chain`), with zero
                        // pricing rounds. Skip constructing PricingCtx / redundant pre-fit / DP call.
                        for c in &l.classes {
                            if c.at_start && c.at_end {
                                let p = Path(c.chain.clone());
                                if graph.contains_path(&p) && seed_seen.insert(p.clone()) {
                                    seed.push(p);
                                }
                            }
                        }
                        if observed_chain {
                            seed_observed_chains(&graph, &l.classes, l.end_support.as_deref(), &mut seed);
                        }
                        colgen_row = Some(ColgenRow {
                            locus: l.spec.id.clone(),
                            n_paths: l.n_paths,
                            n_columns: seed.len(),
                            master_nonconverged: 0,
                            master_max_gap: 0.0,
                            final_master_converged: true,
                            final_master_gap: f64::NAN,
                            matrix_micros: 0,
                            master_micros: 0,
                            pricing_micros: 0,
                            n_annotated: seed.len(),
                            rounds: 0,
                            pricing_calls: 0,
                            max_states: 0,
                            truncated: false,
                            termination: "observed_pool".into(),
                            final_gap_valid: false,
                            final_gap: f64::NAN,
                            best_rejected_gain: 0.0,
                            repaired: 0,
                            micros: t0.elapsed().as_micros(),
                            columns: if a.colgen_dump_columns { seed.iter().map(|p| p.0.iter().map(|s| s.to_string()).collect::<Vec<_>>().join("-")).collect() } else { Vec::new() },
                        });
                        timing.candidate_generation_micros += t0.elapsed().as_micros();
                        seed
                    } else {
                        // Column generation: seed with the annotated transcripts, price at the fit.
                        let n_total: f64 = l.classes.iter().map(|c| c.count).sum();
                        let bic0 = 0.5 * n_total.max(1.0).ln() * lambdas.iter().cloned().fold(f64::INFINITY, f64::min) * a.over_cap_lambda_scale;
                        let mut ctx = match channel.as_ref() {Some(ch)=>PricingCtx::new_with_channel(&l.graph,&l.classes,&em,ch),None=>PricingCtx::new(&l.graph, &l.classes, &em)};
                        if let Some(ref allowed) = phased_allowed {
                            let pairs_vec: Vec<_> = allowed.iter().copied().collect();
                            ctx = ctx.with_phased_pairs(&pairs_vec);
                        }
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
                            cols.stats.master_nonconverged += alt.stats.master_nonconverged;
                            cols.stats.matrix_micros+=alt.stats.matrix_micros; cols.stats.master_micros+=alt.stats.master_micros; cols.stats.pricing_micros+=alt.stats.pricing_micros;
                            cols.stats.master_max_gap = cols.stats.master_max_gap.max(alt.stats.master_max_gap);
                            cols.stats.final_master_converged=false;
                            cols.stats.final_master_gap=f64::NAN;
                            cols.stats.final_gap = f64::NAN;
                            cols.stats.final_gap_valid = false;
                            cols.stats.termination = if cols.stats.truncated { "pricing_state_limit" } else { "multistart_union_not_repriced" }.into();
                        }
                        let ColgenStats { rounds, pricing_calls, max_states, truncated, termination, final_gap_valid, final_gap, best_rejected_gain, repaired,
                            master_nonconverged,master_max_gap,final_master_converged,final_master_gap,matrix_micros,master_micros,pricing_micros } = cols.stats;
                        colgen_row = Some(ColgenRow {
                            locus: l.spec.id.clone(),
                            n_paths: l.n_paths,
                            n_columns: cols.paths.len(),
                            master_nonconverged,master_max_gap,final_master_converged,final_master_gap,matrix_micros,master_micros,pricing_micros,
                            n_annotated: seed.len(),
                            rounds,
                            pricing_calls,
                            max_states,
                            truncated,
                            termination,
                            final_gap_valid,
                            final_gap,
                            best_rejected_gain,
                            repaired,
                            micros: t0.elapsed().as_micros(),
                            columns: if a.colgen_dump_columns { cols.paths.iter().map(|p| p.0.iter().map(|s| s.to_string()).collect::<Vec<_>>().join("-")).collect() } else { Vec::new() },
                        });
                        timing.candidate_generation_micros+=t0.elapsed().as_micros();
                        cols.paths
                    }
                }
            };
            if !observed {
                filter_terminal_grafts(&graph, &l.classes, &l.annotated_paths, &mut paths);
            }
            timing.n_candidates=paths.len();
            if paths.is_empty() {
                if a.identify {
                    for &m in lambdas {
                        for (prior,_,_) in priors {
                            let identification_timer=std::time::Instant::now();
                            layers.push(identify_locus(l,&graph,&paths,&[],m,prior,&em,&seg_lens,exonic_len,lp,&bg_q,channel.as_ref(),use_colgen, &[], 0.0));
                            timing.identification_micros+=identification_timer.elapsed().as_micros(); timing.identification_runs+=1;
                        }
                    }
                }
                return (calls, layers, (l.spec.id.clone(), l.n_paths, false), colgen_row, objs, Vec::new());
            }
            let setup_timer=std::time::Instant::now();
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
            let over_cap = is_over_cap_colgen(colgen_row.as_ref());
            let is_unannot_locus = l.annotated_paths.is_empty();
            let active_prior_model = if is_unannot_locus && unannot_denovo_prior_model.is_some() {
                unannot_denovo_prior_model.as_ref()
            } else {
                novel_prior_model
            };
            // Do not multiply pure de novo runs (or unannotated loci in guided runs) by
            // over_cap_lambda_scale: without an annotated g0 scaffold, every isoform is unannotated
            // and a 4x-16x multiplier collapses multi-isoform genes to a single isoform.
            let lambda_scale = if over_cap && !denovo_run && !(is_unannot_locus && unannot_model_active) {
                a.over_cap_lambda_scale
            } else {
                1.0
            };
            let bic = PenaltyConfig { lambda_junction: a.lambda_junction, lambda_end: a.lambda_end, ..PenaltyConfig::bic(n) };
            // The dense start must be able to hold the whole candidate set when it is small (as
            // after column generation), otherwise the search never sees columns ranked below 40.
            let sel_cfg = SelectConfig {
                em: EmConfig { free_eps: a.noise_free, eps_max: a.noise_max, ..EmConfig::default() },
                init_support: paths.len().clamp(40.min(a.init_support), a.init_support),
                ..SelectConfig::default()
            };
            let forced: Vec<usize> = if a.forced_annotated { (0..paths.len()).filter(|&p| novelty[p].annotated_transcript).collect() } else { Vec::new() };
            let compat = lik.compatible_counts();
            // r2dev_12: per-candidate features + prior log-odds. Computed only when a model is loaded
            // or --emit-candidates is set, so bit-identity runs pay nothing and never change output.
            let need_features = novel_prior_model.is_some() || a.emit_candidates
                || a.noncanon_penalty > 0.0 || a.internal_priming_penalty > 0.0;
            let cand_features: Vec<crate::novel_prior::CandidateFeatures> = if need_features {
                let mut seg_start = std::collections::HashMap::new();
                let mut seg_end = std::collections::HashMap::new();
                for s in graph.segments() { seg_start.insert(s.id, s.start); seg_end.insert(s.id, s.end); }
                let annotated_flags: Vec<bool> = novelty.iter().map(|n| n.annotated_transcript).collect();
                let unique_full = lik.unique_counts(&vec![true; paths.len()]);
                let comp_fn = |len: f64| -> (f64, f64) {
                    match bayes_phat.as_ref() {
                        Some(ph) => (ph.phat(0, len), ph.phat(1, len)),
                        None => (f64::NAN, f64::NAN),
                    }
                };
                crate::novel_prior::compute_locus_features(&graph, &l.classes, &paths, &novelty,
                    &annotated_flags, &compat, &unique_full, &seg_start, &seg_end, &seg_lens,
                    &l.annotated_paths, l.spec.strand,
                    l.junction_seq_meta.as_deref(), l.end_seq_meta.as_deref(),
                    l.phased_junction_pairs.as_deref(),
                    bayes_phat.as_ref().map(|_| &comp_fn as &dyn Fn(f64) -> (f64, f64)))
            } else { Vec::new() };
            let unannot_pi_u = if is_unannot_locus && unannot_model_active {
                unannotated_locus_lambda(
                    lambdas.first().copied().unwrap_or(64.0),
                    n_annot_spliced,
                    n_unannot_spliced,
                    &a.unannotated_locus_mode,
                )
                .1
            } else {
                0.0
            };
            let mut ell: Vec<f64> = if let (true, Some(guided_m), Some(denovo_m)) = (
                is_unannot_locus && unannot_model_active && a.unannotated_locus_mode == "auto",
                novel_prior_model,
                unannot_denovo_prior_model.as_ref(),
            ) {
                cand_features.iter().enumerate().map(|(p, f)| {
                    if novelty[p].annotated_transcript {
                        0.0
                    } else {
                        crate::novel_prior::NovelPriorModel::blend_log_odds(guided_m, denovo_m, f, unannot_pi_u)
                    }
                }).collect()
            } else if let Some(model) = active_prior_model {
                cand_features.iter().enumerate().map(|(p, f)|
                    if novelty[p].annotated_transcript { 0.0 } else { model.log_odds(f) }).collect()
            } else { vec![0.0; paths.len()] };
            if a.pas_priors {
                if let Some(emeta) = l.end_seq_meta.as_deref() {
                    let emeta_map: FxHashMap<SegId, &isobath_locus::EndSeqMeta> =
                        emeta.iter().map(|m| (m.seg, m)).collect();
                    for (p, path) in paths.iter().enumerate() {
                        if novelty[p].annotated_transcript {
                            continue;
                        }
                        let end3_annot = graph
                            .sinks
                            .get(&graph.node(path.last()))
                            .map(|e| e.annotated)
                            .unwrap_or(false);
                        if !end3_annot {
                            if let Some(em) = emeta_map.get(&path.last()) {
                                if em.internal_priming_atract {
                                    ell[p] -= 4.0;
                                }
                            }
                        }
                    }
                }
            }
            if a.noncanon_penalty > 0.0 || a.internal_priming_penalty > 0.0 {
                for (p, f) in cand_features.iter().enumerate() {
                    if novelty[p].annotated_transcript { continue; }
                    if a.noncanon_penalty > 0.0 {
                        let nc = f.get("n_noncanon").unwrap_or(0.0);
                        if nc.is_finite() && nc > 0.0 {
                            ell[p] -= a.noncanon_penalty * nc;
                        }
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
            let cand_rows: Vec<CandidateRow> = if a.emit_candidates || a.emit_candidates_only {
                cand_features.iter().enumerate().map(|(p, f)| CandidateRow {
                    locus: l.spec.id.clone(), chrom: l.spec.chrom.clone(), strand: l.spec.strand,
                    path: paths[p].0.iter().map(|s| s.to_string()).collect::<Vec<_>>().join("-"),
                    exons: path_to_exons(&graph, &paths[p]).iter().map(|(s, e)| format!("{s}-{e}")).collect::<Vec<_>>().join(","),
                    ell: ell[p], feat: f.clone(),
                }).collect()
            } else { Vec::new() };
            if a.emit_candidates_only {
                return (calls, layers, (l.spec.id.clone(), l.n_paths, false), colgen_row, objs, cand_rows);
            }
            let sel_pre_col = if a.pre_mrna_model { pre_mrna_column(l, &graph, &em) } else { None };
            let sel_sink_idx = sel_pre_col.as_ref().map(|_| paths.len());
            let lik_for_sel = sel_pre_col.as_ref().map(|col| lik.with_extra_column(col));
            let lik_sel_ref = lik_for_sel.as_ref().unwrap_or(&lik);
            let paths_for_sel = if sel_sink_idx.is_some() {
                let mut v = paths.clone();
                v.push(Path(Vec::new()));
                Some(v)
            } else {
                None
            };
            let mut forced_for_sel = forced.clone();
            if let Some(sidx) = sel_sink_idx {
                forced_for_sel.push(sidx);
            }
            let mut selection_cache=SelectionCache::new(lik_sel_ref,sel_cfg.em);
            timing.selection_setup_micros+=setup_timer.elapsed().as_micros();
            for &m in lambdas {
                let m_eff = if is_unannot_locus && unannot_model_active {
                    unannotated_locus_lambda(m, n_annot_spliced, n_unannot_spliced, &a.unannotated_locus_mode).0
                } else {
                    m
                };
                for (prior, factor, bonus) in priors.iter().map(|(n, f, b)| (n.as_str(), *f, *b)) {
                    let selection_timer=std::time::Instant::now();
                    let mut pen = PenaltyConfig { lambda0: bic.lambda0 * m_eff * lambda_scale, annotated_factor: factor, annotated_bonus: bonus, ..bic }.penalties(&novelty);
                    // r2dev_12: replace the constant novel penalty of each unannotated candidate with
                    // c_p = clip(c_base - ℓ_p, c_min, c_max). Annotated paths (g0) are untouched.
                    if let Some(model) = active_prior_model {
                        for p in 0..paths.len() {
                            if !novelty[p].annotated_transcript {
                                let depth = if a.novel_prior_depth_aware {
                                    cand_features[p].get("locus_depth").unwrap_or(0.0)
                                } else { 0.0 };
                                pen[p] = model.cost(pen[p], ell[p], depth);
                            }
                        }
                    } else if a.noncanon_penalty > 0.0 || a.internal_priming_penalty > 0.0 || a.pas_priors {
                        for p in 0..paths.len() {
                            if !novelty[p].annotated_transcript {
                                pen[p] = (pen[p] - ell[p]).max(1.0);
                            }
                        }
                    }
                    if sel_sink_idx.is_some() {
                        pen.push(0.0);
                    }
                    let paths_slice = paths_for_sel.as_deref().unwrap_or(&paths);
                    let mut sel = selection_cache.select_forced_with_paths(&pen, sel_cfg, &forced_for_sel, Some(paths_slice));
                    if let Some(sidx) = sel_sink_idx {
                        sel.support.retain(|&pi| pi != sidx);
                    }
                    timing.support_selection_micros+=selection_timer.elapsed().as_micros(); timing.selection_runs+=1;
                    objs.push(ObjRow {
                        locus: l.spec.id.clone(),
                        lambda: m,
                        prior: prior.to_string(),
                        penalized: sel.penalized,
                        loglik: sel.loglik,
                        n_selected: sel.support.len(),
                        n_candidates: paths.len(),
                        fit_converged: sel.fit_converged, fit_optimality_gap: sel.fit_optimality_gap, fit_iters: sel.fit_iters,
                        search_nonconverged: sel.search_nonconverged, search_max_gap: sel.search_max_gap, search_bound_decisions:sel.search_bound_decisions,initial_fit_reused:sel.initial_fit_reused,
                    });
                    if m == 1.0 && prior == "free" && export_set.contains(&l.spec.id) {
                        let prob = Problem { lik: LikMatrixExport::from_lik(&lik), penalties: pen.clone(), paths: paths.clone() };
                        let write_problem=|| -> anyhow::Result<()> {
                            let mut writer=BufWriter::new(File::create(format!("{}.problems/{}.json",a.out.display(),l.spec.id))?);
                            serde_json::to_writer(&mut writer,&serde_json::json!({
                                "problem":prob,"heuristic":{"support":sel.support,"theta":sel.theta,"loglik":sel.loglik,"penalized":sel.penalized},
                                "truth":Vec::<Vec<u32>>::new()
                            }))?;
                            writer.flush()?; Ok(())
                        };
                        if let Err(error)=write_problem() { export_errors.lock().unwrap().push(format!("locus {} problem export: {error:#}",l.spec.id)); }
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
                        let identification_timer=std::time::Instant::now();
                        layers.push(identify_locus(l, &graph, &paths, &sel.support, m, prior, &em, &seg_lens, exonic_len, lp, &bg_q, channel.as_ref(), false, &ell, novel_prior_shift));
                        timing.identification_micros+=identification_timer.elapsed().as_micros(); timing.identification_runs+=1;
                    }
                }
            }
            (calls, layers, (l.spec.id.clone(), l.n_paths, false), colgen_row, objs, cand_rows)
            };
            let result = compute();
            timing.total_micros = timer.elapsed().as_micros();
            let done = completed_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            solve_pb_ref.inc(1);
            let columns = result.4.iter().map(|r| r.n_candidates).max().unwrap_or(0);
            tracing::debug!(locus=%l.spec.id,classes=l.classes.len(),columns,seconds=timer.elapsed().as_secs_f64(),"locus solve completed");
            if done.is_multiple_of(1000) || done == n_total_loci { tracing::info!(completed=done,total=n_total_loci,elapsed_seconds=t_solve.elapsed().as_secs_f64(),"locus solve progress"); }
            if timing.total_micros >= 30_000_000 {
                tracing::info!(locus=%l.spec.id,classes=l.classes.len(),graph_paths=l.n_paths,columns=timing.n_candidates,
                    total_seconds=timing.total_micros as f64/1e6,candidate_seconds=timing.candidate_generation_micros as f64/1e6,
                    selection_setup_seconds=timing.selection_setup_micros as f64/1e6,selection_seconds=timing.support_selection_micros as f64/1e6,
                    identification_seconds=timing.identification_micros as f64/1e6,"slow locus completed");
            }
            Ok(DoneItem {
                idx,
                locus_id: l.spec.id.clone(),
                n_classes: l.classes.len(),
                n_paths: l.n_paths,
                is_unannotated: l.annotated_paths.is_empty(),
                result,
                timing,
            })
        };

        let rx_work_ref = &rx_work;
        let solve_one_ref = &solve_one;
        rayon::scope(|rscope| {
            for _ in 0..n_workers {
                let tx = tx_done.clone();
                rscope.spawn(move |_| loop {
                    let item = match rx_work_ref.lock().unwrap().recv() {
                        Ok(item) => item,
                        Err(_) => break,
                    };
                    let out = match item {
                        WorkItem::Heavy(idx, locus) => solve_one_ref(idx, *locus),
                        WorkItem::Raw(idx, raw) => raw
                            .decode()
                            .with_context(|| format!("{}:{}: invalid locus record", loci_path_ref.display(), idx + 1))
                            .and_then(|locus| solve_one_ref(idx, locus)),
                    };
                    let is_err = out.is_err();
                    if tx.send(out).is_err() || is_err {
                        break;
                    }
                });
            }
        });
        drop(tx_done);

        let reader_res = reader_handle.join().map_err(|_| anyhow::anyhow!("streaming loci reader thread panicked"))?;
        let writer_res = writer_handle.join().map_err(|_| anyhow::anyhow!("streaming loci writer thread panicked"))?;
        reader_res?;
        writer_res?;
        Ok(())
    })?;
    let errors = export_errors.into_inner().map_err(|_| anyhow::anyhow!("problem-export error collector poisoned"))?;
    anyhow::ensure!(errors.is_empty(), "{}", errors.join("; "));

    solve_pb.finish_and_clear();
    if let Some(mut cw) = cand_writer { cw.flush()?; }
    if a.emit_candidates_only {
        return Ok(serde_json::json!({"loci": ctrs.n_loci, "candidates_emitted": ctrs.n_cand, "candidates_only": true}));
    }
    if let Some(mut w) = timing_writer { w.flush()?; }
    if let Some(mut w) = obj_writer { w.flush()?; }
    if let Some(mut w) = colgen_writer { w.flush()?; }
    if let Some(mut w) = columns_writer { w.flush()?; }
    if let Some(mut w) = tsv { w.flush()?; }
    if let Some(mut w) = skipped { w.flush()?; }
    if let Some((mut mtsv, mut atsv, mut itsv, mut ftsv, mut etsv)) = id_writers {
        mtsv.flush()?; atsv.flush()?; itsv.flush()?; ftsv.flush()?; etsv.flush()?;
    }
    for writer in counts_writers.values_mut() { writer.flush()?; }
    for writer in gtfs.values_mut() { writer.flush()?; }

    crate::ui::step_done(
        "Solved loci",
        &format!(
            "{} loci ({})",
            crate::ui::fmt_int(ctrs.n_loci as u64),
            crate::ui::fmt_secs(t_solve.elapsed().as_secs_f64())
        ),
    );
    tracing::info!("solved {} loci in {:.1}s (setup took {:.1}s)", ctrs.n_loci, t_solve.elapsed().as_secs_f64(), t_start.elapsed().as_secs_f64() - t_solve.elapsed().as_secs_f64());

    Ok(serde_json::json!({
        "novel_prior":{"source":novel_prior_source,"model_sha256":novel_prior_model_sha256,
            "identify_shift":novel_prior_shift,"depth_aware":a.novel_prior_depth_aware,
            "features":novel_prior_model.as_ref().map(|m|m.features.len())},
        "locus_jobs":{"requested":a.locus_jobs,"resolved":locus_jobs_resolved,"capacity":locus_jobs_capacity,
            "thread_budget":thread_budget,"scope":"streaming_chunked_whole_locus_solves"},
        "slow_loci_ge30_seconds":ctrs.slow_loci,"timing_units":"elapsed_microseconds_per_locus; parallel_locus_times_overlap","cell_jitter_alpha":effective_alpha,"cell_jitter_end_model_calibration":if a.fit_cell_jitter {"all_selected_physical_rows_with_channel"}else{"identity_channel"},"channel_calibration":channel_calibration_summary,"background_eps":noise_eps,"background_polya_rate":background_polya_rate,"loci":ctrs.n_loci,"operating_points":lambdas.len()*priors.len(),
        "reported_total":ctrs.reported_total,"reported_annotated":ctrs.reported_annotated,"reported_novel":ctrs.reported_novel,"families_reported":ctrs.families_reported,
        "selection_nonconverged":ctrs.selection_nonconverged,
        "selection_no_supported_signal":ctrs.selection_no_supported_signal,
        "selection_infeasible_background_only":ctrs.selection_infeasible_background_only,
        "selection_domain":"Nonempty signal support when any signal column is supported; otherwise analytic normalized q-only model. Absence is not compared with the nonempty penalized objective.",
        "initial_fit_runs":ctrs.initial_fit_runs,
        "initial_fit_reuses":ctrs.initial_fit_reuses,
        "initial_analytic_background_evaluations":ctrs.initial_analytic_bg_evals,
        "initial_analytic_background_reuses":ctrs.initial_analytic_bg_reuses,
        "initial_fit_timing_scope":"included_once_per_locus_in_selection_setup_micros",
        "search_nonconverged_scope":"executed_unresolved_fits; cached_initial_fit_counted_once_on_first_use",
        "search_bound_decisions":ctrs.search_bound_decisions,
        "search_nonconverged_fits":ctrs.search_nonconverged_fits,
        "identification_nonconverged":ctrs.id_nonconverged,
        "identification_no_signal_candidate":ctrs.id_no_signal,
        "identification_infeasible":ctrs.id_infeasible,
        "identification_infeasible_background_only":ctrs.id_infeasible_bg_only,
        "nuisance_nonconverged_fits":ctrs.nuisance_nonconverged,
        "pricing_truncated_loci":ctrs.pricing_truncated,
        "pricing_master_nonconverged_fits":ctrs.pricing_master_nonconverged,
        "skipped_over_path_cap":ctrs.skipped_over_cap
    }))
}

#[cfg(test)]
mod refinement_tests {
    use super::*;
    use isobath_locus::EndRefinement;
    #[test]
    fn bounded_locus_workers_cover_every_locus_without_exceeding_cap() {
        use std::sync::atomic::{AtomicUsize,Ordering};
        let pool=rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let order:Vec<usize>=(0..24).rev().collect();
        for jobs in [1,2,4,100] {
            let active=AtomicUsize::new(0);let peak=AtomicUsize::new(0);
            let mut result=pool.install(|| bounded_locus_map(&order,jobs,|li| {
                let n=active.fetch_add(1,Ordering::SeqCst)+1;peak.fetch_max(n,Ordering::SeqCst);
                std::thread::sleep(std::time::Duration::from_millis(2));
                active.fetch_sub(1,Ordering::SeqCst);li
            }));
            result.sort_unstable();assert_eq!(result,(0..24).collect::<Vec<_>>());
            assert_eq!(active.load(Ordering::SeqCst),0);
            assert!((1..=jobs.min(4)).contains(&peak.load(Ordering::SeqCst)));
        }
        assert!(pool.install(|| bounded_locus_map::<usize>(&[],0,|_|panic!("empty work must not run"))).is_empty());
    }
    #[test]
    fn locus_jobs_cli_accepts_auto_and_caps_and_rejects_invalid_numbers() {
        use clap::Parser;
        for value in ["0","1","2","4","999"] {
            let crate::Cmd::SolveLoci(a)=crate::Cli::try_parse_from(["isobath","solve-loci","--loci","in.jsonl","--out","out","--locus-jobs",value]).unwrap().cmd else {unreachable!()};
            assert_eq!(a.locus_jobs,value.parse::<usize>().unwrap());
            a.validate().unwrap();
        }
        for value in ["-1","1.5","NaN"] {
            assert!(crate::Cli::try_parse_from(["isobath","solve-loci","--loci","in.jsonl","--out","out","--locus-jobs",value]).is_err());
            assert!(crate::Cli::try_parse_from(["isobath","assemble","--bam","r.bam","--gtf","a.gtf","--genome","g.fa","--preset","ont","--out-dir","out","--locus-jobs",value]).is_err());
        }
    }
    #[test]
    fn candidates_flag_defaults_to_auto_parses_observed_and_rejects_bogus() {
        use clap::Parser;
        // Default must equal the r2dev_16 behaviour (candidate-first off).
        let crate::Cmd::SolveLoci(a)=crate::Cli::try_parse_from(["isobath","solve-loci","--loci","in.jsonl","--out","out","--guided-factors","0"]).unwrap().cmd else {unreachable!()};
        assert_eq!(a.candidates,"auto");
        a.validate().unwrap();
        // Candidate-first is accepted.
        let crate::Cmd::SolveLoci(o)=crate::Cli::try_parse_from(["isobath","solve-loci","--loci","i","--out","o","--guided-factors","0","--candidates","observed"]).unwrap().cmd else {unreachable!()};
        assert_eq!(o.candidates,"observed");
        o.validate().unwrap();
        // An unknown value parses at clap but is rejected by validate().
        let crate::Cmd::SolveLoci(c2)=crate::Cli::try_parse_from(["isobath","solve-loci","--loci","i","--out","o","--guided-factors","0","--candidates","bogus"]).unwrap().cmd else {unreachable!()};
        assert!(c2.validate().is_err());
    }
    #[test]
    fn interval_text_rounding_is_outward_at_every_output_precision() {
        for digits in [4,6,8] {
            for value in [0.0,1.0,0.000000001,0.00009999999999999,0.1,0.123456789,0.99999999999999] {
                let lo: f64 = interval_decimal(value,digits,false).parse().unwrap();
                let hi: f64 = interval_decimal(value,digits,true).parse().unwrap();
                assert!(0.0 <= lo && lo <= value && value <= hi && hi <= 1.0);
            }
        }
        assert_eq!(interval_decimal(f64::NAN,8,false),"NaN");
    }
    #[test]
    fn exact_targets_prevent_nearby_endpoint_contamination_on_both_strands() {
        let p=Path(vec![0,1,2]);
        for forward in [true,false] {
            let mut exons=vec![(100,200),(300,400)];
            let records=vec![
                EndRefinement{chain:vec![1,2],target:1,is_start:true,n_reads:100,raw_quantile:if forward {180}else{320}},
                // Snapped ancillary geometry can cross absent physical edges; it cannot
                // contaminate this candidate even when the endpoint target itself matches.
                EndRefinement{chain:vec![0,2],target:0,is_start:true,n_reads:200,raw_quantile:if forward {190}else{310}},
                EndRefinement{chain:vec![0,1,2],target:0,is_start:true,n_reads:10,raw_quantile:if forward {105}else{395}},
                EndRefinement{chain:vec![0,1,2],target:2,is_start:false,n_reads:9,raw_quantile:if forward {395}else{105}},
            ];
            refine_from_reads(&mut exons,&p,&records,forward);
            assert_eq!(exons,vec![(105,200),(300,395)]);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn test_call_nu(path: Vec<SegId>, exons: Vec<(i64, i64)>, tier: u8, annotated: Option<&str>, assigned: f64, theta: f64, n_unique: f64) -> LayerCall {
        LayerCall {
            locus: "L".into(), chrom: "chr1".into(), strand: '+', lambda: 64.0, prior: "g0".into(),
            path: Path(path), exons, annotated_id: annotated.map(|s| s.to_string()),
            in_selection: true, excluded: false, tier, lrt: 100.0, theta, theta_reported: theta,
            assigned_reads: assigned, assigned_reads_reported: assigned, interval_delta: 0.0,
            n_compatible: assigned, n_unique, novel_junctions: 0, novel_ends: 0,
            unconfirmed_ends: 0, family: None, over_cap: false, delta: 1.0, by_share: false,
            theta_lo: f64::NAN, theta_hi: f64::NAN, interval_status: "ok".into(),
            interval_nonconverged_fits: 0, interval_max_optimality_gap: 0.0,
            catalog_promoted: false,
        }
    }

    // 08 evidence rule (i): an annotated identified seed and a positional representative end variant
    // with zero unique reads, 20 bp apart on the same intron chain (200,300), are merged (the
    // positional rep's mass is summed into the seed). A third variant 200 bp away is a real
    // alternative end and is never merged.
    #[test]
    fn dedup_merges_positional_zero_unique_variant_within_tol() {
        let calls = vec![
            test_call_nu(vec![0, 1], vec![(100, 200), (300, 400)], TIER_IDENTIFIED, Some("annA"), 40.0, 0.40, 30.0),
            test_call_nu(vec![2, 1], vec![(120, 200), (300, 400)], TIER_REPRESENTATIVE, None, 20.0, 0.20, 0.0),
            test_call_nu(vec![0, 3], vec![(100, 200), (300, 600)], TIER_REPRESENTATIVE, None, 3.0, 0.05, 0.0),
        ];
        let (suppressed, extra, merged, merged_into) = dedup_reported(&calls, 50, 100, false);
        // B (index 1, positional, n_unique=0) merged into A (index 0); C (index 2, 200 bp away) stands alone.
        assert_eq!(suppressed.iter().copied().collect::<Vec<_>>(), vec![1]);
        assert!(!suppressed.contains(&0) && !suppressed.contains(&2));
        // merged_into points the suppressed row (1) at its keeper (0), and only the suppressed row.
        assert_eq!(merged_into.get(&1).copied(), Some(0));
        assert!(!merged_into.contains_key(&0) && !merged_into.contains_key(&2));
        assert!((extra[&0].0 - 20.0).abs() < 1e-12);
        assert!((extra[&0].1 - 0.20).abs() < 1e-12);
        assert!(!extra.contains_key(&2));
        assert_eq!(merged[&0], vec![tid_of("L", &Path(vec![2, 1]))]);
        // Total reported mass conserved: A(40+20) + C(3) == 40 + 20 + 3.
        let before: f64 = calls.iter().map(|c| c.assigned_reads_reported).sum();
        let mut after = 0.0;
        for (i, c) in calls.iter().enumerate() {
            if suppressed.contains(&i) { continue; }
            after += c.assigned_reads_reported + extra.get(&i).map(|e| e.0).unwrap_or(0.0);
        }
        assert!((before - after).abs() < 1e-9, "mass not conserved: {before} vs {after}");
    }

    // 08 evidence rule (ii): two identified same-chain variants 20 bp apart, each carrying unique
    // reads, are BOTH kept — identified/unique end evidence is never suppressed (this is the case
    // 07a wrongly merged on the simulation truth pairs).
    #[test]
    fn dedup_keeps_two_identified_unique_variants_within_tol() {
        let calls = vec![
            test_call_nu(vec![0, 1], vec![(100, 200), (300, 400)], TIER_IDENTIFIED, Some("annA"), 30.0, 0.30, 12.0),
            test_call_nu(vec![2, 1], vec![(118, 200), (300, 418)], TIER_IDENTIFIED, Some("annB"), 25.0, 0.25, 9.0),
        ];
        let (suppressed, extra, merged, merged_into) = dedup_reported(&calls, 50, 100, false);
        assert!(suppressed.is_empty(), "identified/unique variants must not be suppressed");
        assert!(extra.is_empty());
        assert!(merged.is_empty());
        assert!(merged_into.is_empty());
    }

    // 08 evidence rule (iii): a positional zero-unique variant 200 bp from the seed is a real
    // alternative end (outside tolerance) and is kept.
    #[test]
    fn dedup_keeps_variant_outside_tolerance() {
        let calls = vec![
            test_call_nu(vec![0, 1], vec![(100, 200), (300, 400)], TIER_IDENTIFIED, Some("annA"), 40.0, 0.40, 25.0),
            test_call_nu(vec![2, 1], vec![(100, 200), (300, 600)], TIER_REPRESENTATIVE, None, 5.0, 0.05, 0.0),
        ];
        let (suppressed, extra, merged, merged_into) = dedup_reported(&calls, 50, 100, false);
        assert!(suppressed.is_empty(), "200 bp-distant end variant is outside tolerance");
        assert!(extra.is_empty());
        assert!(merged.is_empty());
        assert!(merged_into.is_empty());
    }

    // r2dev_09 change 2: the abundance ledger keeps the suppressed row. Verify that the dedup exposes
    // (a) which keeper absorbed the suppressed row (merged_into) and (b) that the keeper's reported
    // count equals its own full-fit count PLUS the suppressed row's own count — i.e. counts.tsv on the
    // keeper == the sum, while the suppressed row survives (in `suppressed`) to be written to
    // abundance.tsv with its own full-fit count and a merged_into pointer.
    #[test]
    fn dedup_ledger_records_merged_into_and_keeper_sum() {
        let calls = vec![
            test_call_nu(vec![0, 1], vec![(100, 200), (300, 400)], TIER_IDENTIFIED, Some("annA"), 40.0, 0.40, 30.0),
            test_call_nu(vec![2, 1], vec![(120, 200), (300, 400)], TIER_REPRESENTATIVE, None, 20.0, 0.20, 0.0),
        ];
        let (suppressed, extra, _merged, merged_into) = dedup_reported(&calls, 50, 100, false);
        // The suppressed row (1) is still present in the return so the ledger writer keeps its row.
        assert!(suppressed.contains(&1));
        // It points at its keeper (0).
        assert_eq!(merged_into.get(&1).copied(), Some(0));
        // counts.tsv value on the keeper = keeper own reported + suppressed row's own reported (the sum).
        let keeper_reported = calls[0].assigned_reads_reported + extra.get(&0).map(|e| e.0).unwrap_or(0.0);
        assert!((keeper_reported - (40.0 + 20.0)).abs() < 1e-12, "keeper counts.tsv must equal the sum: {keeper_reported}");
        // The suppressed row's OWN full-fit count is untouched (goes to abundance.tsv unchanged).
        assert!((calls[1].assigned_reads - 20.0).abs() < 1e-12);
    }

    #[test]
    fn dedup_absorbs_subordinate_short_outward_novel_extension_within_end_min_dist() {
        // Annotated call at [100, 400] with 140 reads vs subordinate novel outward extension at
        // [30, 400] (-70 bp, strictly < 100 bp) with 90 reads (identified, n_unique=20):
        // must be absorbed onto the annotated keeper with 100% mass conservation.
        let calls = vec![
            test_call_nu(vec![0, 1], vec![(100, 200), (300, 400)], TIER_IDENTIFIED, Some("annA"), 140.0, 0.60, 80.0),
            test_call_nu(vec![2, 1], vec![(30, 200), (300, 400)], TIER_IDENTIFIED, None, 90.0, 0.40, 20.0),
        ];
        let (suppressed, extra, merged, merged_into) = dedup_reported(&calls, 50, 100, false);
        assert!(suppressed.contains(&1), "subordinate <end_min_dist novel extension must be absorbed");
        assert_eq!(merged_into.get(&1).copied(), Some(0));
        assert!((extra.get(&0).unwrap().0 - 90.0).abs() < 1e-12);
        assert!((extra.get(&0).unwrap().1 - 0.40).abs() < 1e-12);
        assert_eq!(merged.get(&0).unwrap().len(), 1);
    }

    #[test]
    fn dedup_preserves_dominant_novel_end_variant_within_end_min_dist() {
        // When an annotated end is displaced 70 bp from the true TSS/TES, the novel call at the
        // true end carries more reads than the annotated call (140 vs 40) and must NOT be
        // suppressed onto the weaker displaced annotated transcript.
        let calls = vec![
            test_call_nu(vec![0, 1], vec![(100, 200), (300, 400)], TIER_IDENTIFIED, Some("annA"), 40.0, 0.22, 10.0),
            test_call_nu(vec![2, 1], vec![(30, 200), (300, 400)], TIER_IDENTIFIED, None, 140.0, 0.78, 90.0),
        ];
        let (suppressed, extra, merged, merged_into) = dedup_reported(&calls, 50, 100, false);
        assert!(suppressed.is_empty(), "dominant novel end variant must be preserved");
        assert!(extra.is_empty());
        assert!(merged.is_empty());
        assert!(merged_into.is_empty());
    }

    // R3 phase-6a catalog tier (C5). The promotion rule: an annotated chain in the fitted support
    // that is not already reported and whose own count/theta clear the floors is promoted; a novel
    // (unannotated) chain, an already-reported chain, and a sub-floor chain are not. It is a
    // superset — reported calls keep their tier and value, except a promoted member's own count is
    // pulled out of its family representative so member-view totals are conserved.
    #[test]
    fn catalog_tier_promotes_annotated_support_by_count_theta_floors() {
        // Floors used below: min_count = 2, min_theta = 0.01.
        // Index 0: shipped identified annotated (already reported)   -> unchanged, not promoted.
        // Index 1: annotated member, own 8 >= 2, theta 0.05 >= 0.01  -> promoted.
        // Index 2: annotated none,   own 3 >= 2, theta 0.03 >= 0.01  -> promoted.
        // Index 3: NOVEL member,     own 50                           -> NOT promoted (unannotated).
        // Index 4: annotated member, own 1 < 2                        -> NOT promoted (count floor).
        // Index 5: annotated member, own 5, theta 0.004 < 0.01       -> NOT promoted (theta floor).
        let mut calls = vec![
            test_call_nu(vec![0, 1], vec![(100, 200), (300, 400)], TIER_IDENTIFIED, Some("annA"), 40.0, 0.40, 30.0),
            test_call_nu(vec![2, 3], vec![(100, 200), (500, 600)], TIER_MEMBER, Some("annB"), 8.0, 0.05, 0.0),
            test_call_nu(vec![4, 5], vec![(100, 200), (700, 800)], TIER_NONE, Some("annC"), 3.0, 0.03, 0.0),
            test_call_nu(vec![6, 7], vec![(100, 200), (900, 950)], TIER_MEMBER, None, 50.0, 0.5, 4.0),
            test_call_nu(vec![8, 9], vec![(100, 200), (960, 999)], TIER_MEMBER, Some("annD"), 1.0, 0.20, 0.0),
            test_call_nu(vec![0, 9], vec![(100, 200), (300, 999)], TIER_MEMBER, Some("annE"), 5.0, 0.004, 0.0),
        ];
        apply_catalog_tier(&mut calls, 2.0, 0.01);
        assert!(!calls[0].catalog_promoted, "already-reported annotated is not re-promoted");
        assert!(calls[1].catalog_promoted, "annotated member above both floors is promoted");
        assert!(calls[2].catalog_promoted, "annotated none above count floor with theta>=0 is promoted");
        assert!(!calls[3].catalog_promoted, "a novel (unannotated) chain is never promoted");
        assert!(!calls[4].catalog_promoted, "count below floor is not promoted");
        assert!(!calls[5].catalog_promoted, "theta below floor is not promoted");
        // Promoted paths carry their OWN count/theta into the reported fields.
        assert!((calls[1].assigned_reads_reported - 8.0).abs() < 1e-12);
        assert!((calls[1].theta_reported - 0.05).abs() < 1e-12);
        assert!((calls[2].assigned_reads_reported - 3.0).abs() < 1e-12);
        // The shipped identified call is untouched (superset).
        assert_eq!(calls[0].tier, TIER_IDENTIFIED);
        assert!((calls[0].assigned_reads_reported - 40.0).abs() < 1e-12);
    }

    // Member-view conservation: a promoted member's own count is subtracted from its family
    // representative's reported (pooled) count, and a promoted none-tier path (no family) surfaces
    // previously-unreported mass without altering any representative. Total reported mass conserved.
    #[test]
    fn catalog_tier_conserves_member_view_totals() {
        // Family 7: representative (own reported = pooled 100 = rep own 60 + member M own 40) plus
        // member M (own 40). Promoting M must report M at 40 and drop the rep to 60. Total unchanged.
        let mut rep = test_call_nu(vec![0, 1], vec![(100, 200), (300, 400)], TIER_REPRESENTATIVE, None, 60.0, 0.6, 5.0);
        rep.family = Some(7); rep.assigned_reads_reported = 100.0; // pooled family count on the rep
        let mut mem = test_call_nu(vec![0, 2], vec![(100, 200), (300, 420)], TIER_MEMBER, Some("annM"), 40.0, 0.4, 0.0);
        mem.family = Some(7); mem.assigned_reads_reported = 0.0;
        // A none-tier annotated competitor with no family: surfaces its own 12 as new mass.
        let none = test_call_nu(vec![3, 4], vec![(150, 250), (600, 700)], TIER_NONE, Some("annN"), 12.0, 0.1, 0.0);
        let mut calls = vec![rep, mem, none];
        let before: f64 = calls.iter()
            .map(|c| if c.tier == TIER_IDENTIFIED || c.tier == TIER_REPRESENTATIVE { c.assigned_reads_reported } else { 0.0 })
            .sum();
        apply_catalog_tier(&mut calls, 2.0, 0.0);
        assert!(calls[1].catalog_promoted && calls[2].catalog_promoted);
        assert!((calls[0].assigned_reads_reported - 60.0).abs() < 1e-12, "rep pooled count drops by the promoted member's own");
        assert!((calls[1].assigned_reads_reported - 40.0).abs() < 1e-12, "promoted member reports its own count");
        assert!((calls[2].assigned_reads_reported - 12.0).abs() < 1e-12, "promoted none reports its own (previously unreported) count");
        // Member-view total after = rep(60) + promoted member(40) + promoted none(12) = 112 = the
        // original reported family mass (100) plus the surfaced competitor mass (12). No double count.
        let after: f64 = calls[0].assigned_reads_reported + calls[1].assigned_reads_reported + calls[2].assigned_reads_reported;
        assert!((after - (before + 12.0)).abs() < 1e-12, "before={before} after={after}");
    }

    // OFF bit-identity (unit-level): with no promotable calls the pass is a no-op, and — the real
    // guarantee — the pass is only ever invoked under `--catalog-tier on`; the OFF genome-wide
    // bit-identity is confirmed by measurement.
    #[test]
    fn catalog_tier_is_a_noop_when_nothing_qualifies() {
        let mut calls = vec![
            test_call_nu(vec![0, 1], vec![(100, 200), (300, 400)], TIER_IDENTIFIED, Some("annA"), 40.0, 0.40, 30.0),
            test_call_nu(vec![2, 3], vec![(100, 200), (500, 600)], TIER_MEMBER, None, 8.0, 0.05, 0.0),
        ];
        let snapshot: Vec<(f64, f64, bool)> = calls.iter().map(|c| (c.assigned_reads_reported, c.theta_reported, c.catalog_promoted)).collect();
        apply_catalog_tier(&mut calls, 2.0, 0.0);
        let after: Vec<(f64, f64, bool)> = calls.iter().map(|c| (c.assigned_reads_reported, c.theta_reported, c.catalog_promoted)).collect();
        assert_eq!(snapshot, after, "no annotated non-reported call qualifies -> pass leaves calls untouched");
    }
}

#[cfg(test)]
mod end_anchor_tests {
    use super::*;

    // E3 annotation-as-prior: a read cluster within tol of an annotated end merges into the annotated
    // position (a snap for the graph atom set) and the annotated end carries the a0-read prior; a read
    // cluster far from any annotated end stays its own non-annotated atom with no prior.
    #[test]
    fn e3_build_atoms_merges_near_annotation_and_applies_a0_prior() {
        let ann = vec![1000i64];
        // Read cluster at 1030 (within 50 of the annotated 1000) with 12 reads, and a far cluster at 500.
        let clusters = vec![(1030i64, 12.0f64, 0.0f64), (500i64, 40.0, 0.0)];
        let atoms = build_atoms(&clusters, &ann, 50, 5.0);
        let annotated = atoms.iter().find(|a| a.pos == 1000).expect("annotated atom kept at 1000");
        assert!(annotated.has_read, "annotated atom absorbed the nearby read cluster");
        assert!((annotated.pileup - (12.0 + 5.0)).abs() < 1e-9, "annotated pile-up = reads + a0 prior");
        assert!(!atoms.iter().any(|a| a.pos == 1030), "the near cluster merged, not a separate atom");
        let far = atoms.iter().find(|a| a.pos == 500).expect("far read cluster kept");
        assert!((far.pileup - 40.0).abs() < 1e-9, "a read cluster far from annotation gets no prior");
    }
}

// R3 phase-5 ONT end model unit tests (N1-N4) on hand-built loci / assigned-terminus sets.
#[cfg(test)]
mod ont_end_tests {
    use super::*;

    fn t(pos: i64, w: f64, polya: bool) -> OntTerm { OntTerm { pos, w, polya } }

    fn test_call_nu(path: Vec<SegId>, exons: Vec<(i64, i64)>, tier: u8, annotated: Option<&str>, assigned: f64, theta: f64, n_unique: f64) -> LayerCall {
        LayerCall {
            locus: "L".into(), chrom: "chr1".into(), strand: '+', lambda: 64.0, prior: "g0".into(),
            path: Path(path), exons, annotated_id: annotated.map(|s| s.to_string()),
            in_selection: true, excluded: false, tier, lrt: 100.0, theta, theta_reported: theta,
            assigned_reads: assigned, assigned_reads_reported: assigned, interval_delta: 0.0,
            n_compatible: assigned, n_unique, novel_junctions: 0, novel_ends: 0,
            unconfirmed_ends: 0, family: None, over_cap: false, delta: 1.0, by_share: false,
            theta_lo: f64::NAN, theta_hi: f64::NAN, interval_status: "ok".into(),
            interval_nonconverged_fits: 0, interval_max_optimality_gap: 0.0,
            catalog_promoted: false,
        }
    }

    // N1: an assigned read terminus within the 50-bp cell of the annotated end corroborates it, so the
    // annotation is KEPT (None = keep the reported boundary) even when a large outer read cluster exists.
    #[test]
    fn n1_corroborated_annotation_kept() {
        let terms = vec![t(1020, 1.0, false), t(1015, 1.0, false), t(1025, 1.0, false), t(500, 5.0, false)];
        let got = ont_decide(&terms, Some(1000), false, false, 50, 50, 3.0, 3.0, 0.05);
        assert_eq!(got, None, "N1: corroborated annotated end is kept");
    }

    // N2: the annotation lies inside the reads' span (reads extend beyond it). The end moves to the
    // OUTERMOST supported cluster with a clean coverage drop, NOT to a larger interior truncation
    // pile-up that has coverage beyond it. If the outermost true end is under-supported, the interior
    // pile-up is refused and the annotation kept.
    #[test]
    fn n2_moves_to_outermost_cluster_not_interior_pileup() {
        let mut terms = vec![t(500, 1.0, false), t(505, 1.0, false), t(498, 1.0, false)];
        for _ in 0..10 { terms.push(t(800, 1.0, false)); } // interior pile-up (bigger) with coverage beyond
        let got = ont_decide(&terms, Some(1000), false, false, 50, 50, 3.0, 3.0, 0.05);
        let p = got.expect("an outermost supported clean cluster exists");
        assert!((p - 500).abs() <= 50 && (p - 800).abs() > 50,
            "N2: moved to outermost true-end cluster ~500, NOT the interior pile-up at 800: {p}");
        // Under-supported outermost end (2 reads < k_ont=3): must not fall onto the interior pile-up.
        let mut weak = vec![t(500, 1.0, false), t(505, 1.0, false)];
        for _ in 0..10 { weak.push(t(800, 1.0, false)); }
        let got2 = ont_decide(&weak, Some(1000), false, false, 50, 50, 3.0, 3.0, 0.05);
        assert_eq!(got2, None, "N2: refuses an interior truncation pile-up with coverage beyond it");
    }

    // N3: annotation lies beyond all reads (reads truncated interior). On the 5' side the annotation is
    // KEPT; on the 3' side the end moves to a poly(A)-flagged cluster with >= k_pa reads if one exists,
    // else the annotation is kept.
    #[test]
    fn n3_five_prime_kept_three_prime_polya() {
        let terms5 = vec![t(1100, 1.0, false), t(1150, 1.0, false), t(1120, 1.0, false)];
        assert_eq!(ont_decide(&terms5, Some(1000), false, false, 50, 50, 3.0, 3.0, 0.05), None,
            "N3 5': annotation beyond reads is kept");
        let terms3 = vec![t(1900, 1.0, true), t(1905, 1.0, true), t(1895, 1.0, true), t(1600, 1.0, false)];
        let got3 = ont_decide(&terms3, Some(2000), true, true, 50, 50, 3.0, 3.0, 0.05);
        assert!(got3.map(|p| (p - 1900).abs() <= 50).unwrap_or(false), "N3 3': move to poly(A) cluster ~1900: {got3:?}");
        let terms3np = vec![t(1900, 1.0, false), t(1905, 1.0, false), t(1895, 1.0, false)];
        assert_eq!(ont_decide(&terms3np, Some(2000), true, true, 50, 50, 3.0, 3.0, 0.05), None,
            "N3 3': no poly(A) cluster -> keep annotation");
    }

    // N4: a novel chain (no annotated end) takes the outermost supported cluster on the 5' side, and on
    // the 3' side PREFERS a poly(A) cluster over an outer non-poly(A) cluster.
    #[test]
    fn n4_novel_outermost_three_prime_prefers_polya() {
        let terms5 = vec![t(300, 1.0, false), t(305, 1.0, false), t(295, 1.0, false), t(600, 1.0, false)];
        let got5 = ont_decide(&terms5, None, false, false, 50, 50, 3.0, 3.0, 0.05);
        assert!(got5.map(|p| (p - 300).abs() <= 50).unwrap_or(false), "N4 5': outermost cluster ~300: {got5:?}");
        let terms3 = vec![t(2100, 1.0, false), t(2105, 1.0, false), t(2095, 1.0, false),
                          t(2000, 1.0, true), t(2005, 1.0, true), t(1995, 1.0, true)];
        let got3 = ont_decide(&terms3, None, true, true, 50, 50, 3.0, 3.0, 0.05);
        assert!(got3.map(|p| (p - 2000).abs() <= 50).unwrap_or(false),
            "N4 3': prefers the poly(A) cluster ~2000 over the outer non-poly(A) cluster: {got3:?}");
    }

    fn lp_ont() -> LayerParams<'static> {
        LayerParams {
            refine_ends: false, measure: "classes", eps: 0.0, delta_mult: 1.0, ebic_gamma: 0.0,
            end_confirm: false, ratio_star: 0.0, ratio_pa_star: 0.0, snap_window: 50.0,
            link_min_reads: 0.0, end_min_polya: 0.0, min_unique: 0.0, intervals: false,
            interval_delta: 0.0, min_share: 0.0, novel_min_theta: 0.0, end_min_dist: 0.0,
            end_splice_tol: 0, annotated_delta_scale: 1.0, annotated_unique_read: true,
            end_anchor: false, a0_end: 5.0, end_atom_m: 3, end_cell_tol: 50,
            ont_anchored: true, k_ont: 3, eps_ont: 0.05, k_pa: 3,
            ont_novel_ends_anchored: true,
            catalog_tier: false, catalog_evidence: false, catalog_min_count: 2.0, catalog_min_theta: 0.0,
            bayes: false, bayes_pi: 0.25, bayes_novel_read_anchored: true, bayes_adaptive_target: false, bayes_phat: None, pre_mrna_model: false,
        }
    }

    // Integration on a hand-built + strand locus: two exons (segments 0 and 1), one intron (300,400).
    // The annotated 5' end is 200; three full-length reads reach a true TSS cluster at 50 (extending
    // beyond the annotation, N2), while all reads reach the annotated 3' end 500 (corroborated, N1). The
    // re-decision must rewrite the reported call's 5' boundary to ~50 and leave the 3' boundary at 500.
    #[test]
    fn ont_end_redecision_rewrites_reported_end_n2_5p_n1_3p() {
        use isobath_graph::{Segment, EdgeKind};
        let mut g = SpliceGraph::new(vec![
            Segment { id: 0, start: 200, end: 300 },
            Segment { id: 1, start: 400, end: 500 },
        ]);
        g.add_source(0, true); g.add_sink(1, true);
        g.add_edge(0, 1, EdgeKind::Junction { annotated: true });
        let export = g.export();
        let classes: Vec<ReadClass> = vec![
            // Three full-length reads: 5' terminus at 50 (beyond the annotation at 200), 3' at 500.
            ReadClass { chain: vec![0, 1], polya: true, count: 3.0, gstart_q: 50, gend_q: 500,
                n_reads: 3, alts: vec![], err_alts: vec![], junction_error: 0.0, at_start: true, at_end: true,
                start_off: 0, end_off: 0, termini: vec![(50, 500), (52, 500), (48, 500)] },
        ];
        let l = BuiltLocus {
            observation_version: 2, end_overhang_tol: 0, n_end_overhang_corrected: 0,
            junction_correction: None,
            spec: isobath_locus::LocusSpec { id: "L".into(), chrom: "chr1".into(), strand: '+', start: 0, end: 600, transcripts: vec![0] },
            end_support: Some(vec![]), end_refinements: Some(vec![]),
            graph: export, classes,
            annotated_paths: vec![("t".into(), Path(vec![0, 1]))],
            annotated_original_exons: None,
            n_reads: 3, n_unassignable: 0, n_paths: 1.0, end_refine: vec![],
            junction_seq_meta: None, end_seq_meta: None, phased_junction_pairs: None,
        };
        // Reported call currently at the annotated coordinates (200,300)-(400,500).
        let mut calls = vec![test_call_nu(vec![0, 1], vec![(200, 300), (400, 500)], TIER_IDENTIFIED, Some("t"), 3.0, 1.0, 3.0)];
        let lp = lp_ont();
        ont_end_redecision(&l, &g, 0.0, &lp, &mut calls);
        assert!((calls[0].exons[0].0 - 50).abs() <= 2, "5' boundary re-placed to the full-length read atom ~50 (N2): {}", calls[0].exons[0].0);
        assert!(calls[0].exons[0].0 != 200, "5' boundary moved off the (jittered) annotation");
        assert_eq!(calls[0].exons.last().unwrap().1, 500, "3' boundary corroborated, kept at the annotation (N1)");
    }

    // R3 phase-5b `--ont-novel-ends graph|anchored`: a NOVEL chain (no annotated transcript shares its
    // intron chain) whose reads extend well beyond its graph-derived 5' end. Under `graph` (default,
    // ont_novel_ends_anchored=false) the reported ends are byte-identical to legacy (unchanged). Under
    // `anchored` (phase-5 N4) the 5' end is re-placed to the outermost supported read cluster.
    #[test]
    fn ont_novel_ends_graph_keeps_legacy_ends_anchored_applies_n4() {
        use isobath_graph::{Segment, EdgeKind};
        let mut g = SpliceGraph::new(vec![
            Segment { id: 0, start: 200, end: 300 },
            Segment { id: 1, start: 400, end: 500 },
        ]);
        g.add_source(0, true); g.add_sink(1, true);
        g.add_edge(0, 1, EdgeKind::Junction { annotated: true });
        let export = g.export();
        // Three full-length reads: 5' terminus at 50 (well beyond the graph-derived 200), 3' at 500.
        let classes = vec![ReadClass { chain: vec![0, 1], polya: true, count: 3.0, gstart_q: 50, gend_q: 500,
            n_reads: 3, alts: vec![], err_alts: vec![], junction_error: 0.0, at_start: true, at_end: true,
            start_off: 0, end_off: 0, termini: vec![(50, 500), (52, 500), (48, 500)] }];
        // NOVEL: no annotated path shares this intron chain (annotated_paths empty).
        let l = BuiltLocus {
            observation_version: 2, end_overhang_tol: 0, n_end_overhang_corrected: 0,
            junction_correction: None,
            spec: isobath_locus::LocusSpec { id: "L".into(), chrom: "chr1".into(), strand: '+', start: 0, end: 600, transcripts: vec![] },
            end_support: Some(vec![]), end_refinements: Some(vec![]),
            graph: export, classes,
            annotated_paths: vec![],
            annotated_original_exons: None,
            n_reads: 3, n_unassignable: 0, n_paths: 1.0, end_refine: vec![],
            junction_seq_meta: None, end_seq_meta: None, phased_junction_pairs: None,
        };
        let legacy_exons = vec![(200i64, 300i64), (400, 500)];
        // `graph` mode: novel-chain re-placement disabled -> ends byte-identical to legacy.
        let mut calls_graph = vec![test_call_nu(vec![0, 1], legacy_exons.clone(), TIER_IDENTIFIED, None, 3.0, 1.0, 3.0)];
        let mut lp_graph = lp_ont(); lp_graph.ont_novel_ends_anchored = false;
        ont_end_redecision(&l, &g, 0.0, &lp_graph, &mut calls_graph);
        assert_eq!(calls_graph[0].exons, legacy_exons, "graph: novel chain ends byte-identical to legacy graph-derived ends");
        // `anchored` mode: N4 re-places the 5' end to the outermost supported read cluster (~50).
        let mut calls_anchored = vec![test_call_nu(vec![0, 1], legacy_exons.clone(), TIER_IDENTIFIED, None, 3.0, 1.0, 3.0)];
        let mut lp_anchored = lp_ont(); lp_anchored.ont_novel_ends_anchored = true;
        ont_end_redecision(&l, &g, 0.0, &lp_anchored, &mut calls_anchored);
        assert!((calls_anchored[0].exons[0].0 - 50).abs() <= 2, "anchored: N4 re-places novel 5' to ~50: {}", calls_anchored[0].exons[0].0);
        assert_ne!(calls_anchored[0].exons, legacy_exons, "anchored: novel chain ends moved off graph-derived ends");
    }

    // ---- R3 phase-7 Bayesian end model (B1-B3) unit tests ----

    // B1: a terminus within the 50-bp cell of the annotated end -> keep (None), regardless of p̂/π.
    #[test]
    fn bayes_b1_corroborated_keeps() {
        // 3' side (outward = higher coord); ann 500; a read terminus at 490 corroborates.
        assert_eq!(bayes_decide(&[t(490, 5.0, false), t(300, 1.0, false)], 500, true, 50, 50, 0.25, 0.9), None);
        // even at π->1 and p̂->1 a corroborated end is kept.
        assert_eq!(bayes_decide(&[t(510, 5.0, false)], 500, true, 50, 50, 1.0 - 1e-9, 1.0 - 1e-6), None);
    }

    // B2: reads extend beyond the annotated end by >50 bp -> move to the outermost supported cluster
    // (>= k=3 reads, coverage-drop beyond), independent of π.
    #[test]
    fn bayes_b2_refuted_moves_beyond() {
        let terms = [t(700, 1.0, false), t(700, 1.0, false), t(700, 1.0, false)];
        // ann 500, outermost terminus 700 > 500 -> refuted -> move to ~700 for any π.
        let got = bayes_decide(&terms, 500, true, 50, 50, 0.25, 0.5).expect("B2 moves");
        assert!((got - 700).abs() <= 2, "B2 moves to the read cluster ~700: {got}");
        assert!(bayes_decide(&terms, 500, true, 50, 50, 1e-9, 0.5).is_some(), "B2 moves even at π->0 (refuted is deterministic)");
    }

    // B3: reads fall short of the annotated end. High p̂ (reads normally reach the end) -> the annotation
    // is implausible -> move; low p̂ (heavy truncation) -> keep the annotation. Same n, same π.
    #[test]
    fn bayes_b3_posterior_odds_move_vs_keep() {
        let terms = [t(300, 1.0, false), t(300, 1.0, false), t(300, 1.0, false), t(300, 1.0, false), t(300, 1.0, false)];
        // ann 500, all termini at 300 < 500 (short of ann) -> B3. n=5, π=0.25 -> prior odds 1/3.
        // odds = (1/3)/(1-p̂)^5 crosses 1 at (1-p̂)^5 = 1/3 -> p̂ ≈ 0.197.
        assert_eq!(bayes_decide(&terms, 500, true, 50, 50, 0.25, 0.15), None, "low p̂: odds<1 -> keep annotation");
        let got = bayes_decide(&terms, 500, true, 50, 50, 0.25, 0.25).expect("high p̂: odds>1 -> move");
        assert!((got - 300).abs() <= 2, "B3 moves to the read cluster ~300: {got}");
    }

    // The odds threshold depends on n: with π=0.25 (prior odds 1/3) and p̂=0.5, odds = (1/3)·2^n > 1
    // iff n >= 2. A valid B2 target must also exist (>= 3 reads), so use 3 reads all at one cluster and
    // vary p̂ around the boundary p̂*=1-(1/3)^(1/3)≈0.307 for n=3.
    #[test]
    fn bayes_odds_threshold() {
        let terms = [t(300, 1.0, false), t(300, 1.0, false), t(300, 1.0, false)]; // n=3, valid target
        // (1/3)/(1-p̂)^3 = 1 -> (1-p̂)^3 = 1/3 -> p̂ ≈ 0.307.
        assert_eq!(bayes_decide(&terms, 500, true, 50, 50, 0.25, 0.25), None, "p̂ below threshold -> keep");
        assert!(bayes_decide(&terms, 500, true, 50, 50, 0.25, 0.40).is_some(), "p̂ above threshold -> move");
    }

    // π extremes: π->0 keeps every unreached (B3) end even with a valid target and high p̂; π->1 moves
    // every unreached end for which a B2-valid target exists, and keeps one where none exists.
    #[test]
    fn bayes_pi_extremes() {
        let with_target = [t(300, 1.0, false), t(300, 1.0, false), t(300, 1.0, false)]; // 3 reads: valid B2 target
        let no_target = [t(300, 1.0, false), t(300, 1.0, false)];                       // 2 reads: no valid target (<k)
        // π->0: keep every unreached end regardless of p̂/target.
        assert_eq!(bayes_decide(&with_target, 500, true, 50, 50, 1e-9, 0.99), None, "π->0 keeps unreached ends");
        // π->1: move whenever a B2-valid target exists ...
        assert!(bayes_decide(&with_target, 500, true, 50, 50, 1.0 - 1e-9, 1e-6).is_some(), "π->1 moves when a target exists");
        // ... and keep when none exists.
        assert_eq!(bayes_decide(&no_target, 500, true, 50, 50, 1.0 - 1e-9, 1e-6), None, "π->1 keeps when no valid target");
    }

    // Build a one-locus BuiltLocus for the p̂ estimator: 2 exons (200-300)/(400-500), annotated [0,1].
    fn phat_locus(termini: Vec<(i64, i64)>) -> (SpliceGraph, BuiltLocus) {
        use isobath_graph::{Segment, EdgeKind};
        let mut g = SpliceGraph::new(vec![
            Segment { id: 0, start: 200, end: 300 },
            Segment { id: 1, start: 400, end: 500 },
        ]);
        g.add_source(0, true); g.add_sink(1, true);
        g.add_edge(0, 1, EdgeKind::Junction { annotated: true });
        let n = termini.len();
        let classes = vec![ReadClass { chain: vec![0, 1], polya: false, count: n as f64, gstart_q: termini[0].0, gend_q: termini[0].1,
            n_reads: n as u32, alts: vec![], err_alts: vec![], junction_error: 0.0, at_start: true, at_end: true,
            start_off: 0, end_off: 0, termini }];
        let l = BuiltLocus {
            observation_version: 2, end_overhang_tol: 0, n_end_overhang_corrected: 0, junction_correction: None,
            spec: isobath_locus::LocusSpec { id: "L".into(), chrom: "chr1".into(), strand: '+', start: 0, end: 600, transcripts: vec![0] },
            end_support: Some(vec![]), end_refinements: Some(vec![]),
            graph: g.export(), classes,
            annotated_paths: vec![("t".into(), Path(vec![0, 1]))],
            annotated_original_exons: None, n_reads: n, n_unassignable: 0, n_paths: 1.0, end_refine: vec![],
            junction_seq_meta: None, end_seq_meta: None, phased_junction_pairs: None,
        };
        (g, l)
    }

    // p̂ estimation (hand-built): 5' side has 4 terminal-exon reads, 3 within 50 bp of the annotated
    // start 200 -> p̂5 = 0.75; 3' side all 4 within 50 bp of 500 -> p̂3 = 1.0. Both in the <=1kb bin
    // (transcript length 200). Only B1-corroborated ends contribute (the start IS corroborated here).
    #[test]
    fn bayes_phat_estimation_handbuilt() {
        // termini: (gstart, gend). gstart in {200,210,190,50} (3 near 200), gend all 500.
        let (_g, l) = phat_locus(vec![(200, 500), (210, 500), (190, 500), (50, 500)]);
        let ph = estimate_bayes_phat(std::slice::from_ref(&l), 50);
        assert_eq!(ph.counts[0][0], (3.0, 4.0), "5' bin0 (num,den) = (3,4)");
        assert_eq!(ph.counts[1][0], (4.0, 4.0), "3' bin0 (num,den) = (4,4)");
        assert!((ph.phat(0, 200.0) - 0.75).abs() < 1e-9, "p̂5 = 0.75");
        assert!((ph.phat(1, 200.0) - (1.0 - 1e-6)).abs() < 1e-6, "p̂3 clamped to ~1");
        // An empty bin falls back to the side-pooled rate.
        assert!((ph.phat(0, 8000.0) - ph.pooled[0]).abs() < 1e-9, "empty bin -> pooled fallback");
    }

    // Uncorroborated annotated ends must NOT enter p̂: a locus whose start is never reached within 50 bp
    // contributes nothing on the 5' side.
    #[test]
    fn bayes_phat_skips_uncorroborated() {
        let (_g, l) = phat_locus(vec![(50, 500), (60, 500)]); // starts far from ann 200; 3' at 500 corroborated
        let ph = estimate_bayes_phat(std::slice::from_ref(&l), 50);
        assert_eq!(ph.counts[0][0], (0.0, 0.0), "uncorroborated 5' end contributes nothing");
        assert_eq!(ph.counts[1][0], (2.0, 2.0), "3' end still corroborated");
    }

    // Integration: bayes_end_redecision rewrites a reported known chain's 5' (B2 refuted, reads beyond)
    // and keeps its 3' (B1 corroborated), exactly as the ONT test but through the Bayesian path.
    #[test]
    fn bayes_end_redecision_rewrites_reported_end_b2_5p_b1_3p() {
        use isobath_graph::{Segment, EdgeKind};
        let mut g = SpliceGraph::new(vec![
            Segment { id: 0, start: 200, end: 300 },
            Segment { id: 1, start: 400, end: 500 },
        ]);
        g.add_source(0, true); g.add_sink(1, true);
        g.add_edge(0, 1, EdgeKind::Junction { annotated: true });
        let classes = vec![ReadClass { chain: vec![0, 1], polya: false, count: 3.0, gstart_q: 50, gend_q: 500,
            n_reads: 3, alts: vec![], err_alts: vec![], junction_error: 0.0, at_start: true, at_end: true,
            start_off: 0, end_off: 0, termini: vec![(50, 500), (52, 500), (48, 500)] }];
        let l = BuiltLocus {
            observation_version: 2, end_overhang_tol: 0, n_end_overhang_corrected: 0, junction_correction: None,
            spec: isobath_locus::LocusSpec { id: "L".into(), chrom: "chr1".into(), strand: '+', start: 0, end: 600, transcripts: vec![0] },
            end_support: Some(vec![]), end_refinements: Some(vec![]),
            graph: g.export(), classes,
            annotated_paths: vec![("t".into(), Path(vec![0, 1]))],
            annotated_original_exons: None, n_reads: 3, n_unassignable: 0, n_paths: 1.0, end_refine: vec![],
            junction_seq_meta: None, end_seq_meta: None, phased_junction_pairs: None,
        };
        let mut calls = vec![test_call_nu(vec![0, 1], vec![(200, 300), (400, 500)], TIER_IDENTIFIED, Some("t"), 3.0, 1.0, 3.0)];
        let mut lp = lp_ont(); lp.ont_anchored = false; lp.bayes = true; lp.bayes_pi = 0.25; lp.bayes_phat = None;
        bayes_end_redecision(&l, &g, &lp, &mut calls);
        assert!((calls[0].exons[0].0 - 50).abs() <= 2, "5' re-placed to the full-length read atom ~50 (B2): {}", calls[0].exons[0].0);
        assert_eq!(calls[0].exons.last().unwrap().1, 500, "3' corroborated, kept at the annotation (B1)");
    }

    #[test]
    fn observed_chain_extends_witnessed_intron_chain_to_admitted_ends() {
        use isobath_graph::{Segment, EdgeKind};
        // Exon 1 split into seg 0 [100,150) (admitted annotated source) + seg 1 [150,200) (Adjacent).
        // Novel junction 1->2; Exon 2 split into seg 2 [400,450) + seg 3 [450,500) (admitted sink).
        let mut g = SpliceGraph::new(vec![
            Segment { id: 0, start: 100, end: 150 },
            Segment { id: 1, start: 150, end: 200 },
            Segment { id: 2, start: 400, end: 450 },
            Segment { id: 3, start: 450, end: 500 },
        ]);
        g.add_source(0, true);
        g.add_sink(3, true);
        g.add_edge(0, 1, EdgeKind::Adjacent);
        g.add_edge(1, 2, EdgeKind::Junction { annotated: false });
        g.add_edge(2, 3, EdgeKind::Adjacent);
        // Read class carries the full intron chain (1->2) but starts/ends inward so at_start/at_end are false.
        let classes = vec![ReadClass {
            chain: vec![1, 2], polya: true, count: 8.0, gstart_q: 160, gend_q: 440, n_reads: 8,
            alts: vec![], err_alts: vec![], junction_error: 0.0, at_start: false, at_end: false,
            start_off: 10, end_off: 10, termini: vec![],
        }];
        let mut seed = Vec::new();
        seed_observed_chains(&g, &classes, None, &mut seed);
        assert_eq!(seed, vec![Path(vec![0, 1, 2, 3])]);
    }

    #[test]
    fn bayes_adaptive_target_protects_low_phat_and_moves_clean_high_phat() {
        let two_reads = [t(300, 1.0, false), t(300, 1.0, false)];
        // Under b2 (adaptive=false), 2 reads < k=3 -> never moves even at high phat.
        assert_eq!(bayes_decide_ext(&two_reads, 500, true, 50, 50, 0.25, 0.85, false, None), None);
        // Under adaptive=true at low phat=0.35 (truncated ONT), k_eff stays 3 -> still keeps annotation!
        assert_eq!(bayes_decide_ext(&two_reads, 500, true, 50, 50, 0.25, 0.35, true, None), None);
        // Under adaptive=true at high phat=0.85 (PacBio), odds = (1/3)/(0.15)^2 = 14.8 > 1 -> moves to ~300!
        let got = bayes_decide_ext(&two_reads, 500, true, 50, 50, 0.25, 0.85, true, None).expect("high phat moves");
        assert!((got - 300).abs() <= 2);
        // With an unguarded internal-priming A-tract (-4.0 logits) at 300, B3 log-odds becomes
        // ln(14.8) - 4.0 = -1.30 < 0 -> refuses to move annotated 3' end inward onto internal priming!
        let atract = |_: i64| -4.0;
        assert_eq!(bayes_decide_ext(&two_reads, 500, true, 50, 50, 0.25, 0.85, true, Some(&atract)), None);
        // Conversely, with a canonical AATAAA PAS (+2.2 logits), borderline B3 evidence moves cleanly.
        let three_reads = [t(300, 1.0, false), t(300, 1.0, false), t(300, 1.0, false)];
        assert_eq!(bayes_decide_ext(&three_reads, 500, true, 50, 50, 0.25, 0.25, false, None), None);
        let pas = |_: i64| 2.2;
        assert!(bayes_decide_ext(&three_reads, 500, true, 50, 50, 0.25, 0.25, false, Some(&pas)).is_some());
    }

    #[test]
    fn same_chain_profile_subpaths_preserves_intron_chain_and_handles_mono_exon() {
        use isobath_graph::{Segment, EdgeKind};
        // Multi-exon: exon 1 = [0, 1], junction 1->2, exon 2 = [2, 3].
        let mut g = SpliceGraph::new(vec![
            Segment { id: 0, start: 100, end: 200 },
            Segment { id: 1, start: 200, end: 300 },
            Segment { id: 2, start: 600, end: 700 },
            Segment { id: 3, start: 700, end: 800 },
        ]);
        g.add_edge(0, 1, EdgeKind::Adjacent);
        g.add_edge(1, 2, EdgeKind::Junction { annotated: true });
        g.add_edge(2, 3, EdgeKind::Adjacent);
        let classes = vec![ReadClass {
            chain: vec![1, 2], polya: false, count: 20.0, gstart_q: 210, gend_q: 690, n_reads: 20,
            alts: vec![], err_alts: vec![], junction_error: 0.0, at_start: false, at_end: false,
            start_off: 10, end_off: 10, termini: vec![],
        }];
        let subs = same_chain_profile_subpaths(&g, &Path(vec![0, 1, 2, 3]), &classes);
        // Must include [1,2] (2 shifted), [0,1,2] (1 shifted), [1,2,3] (1 shifted); NEVER skip 1->2!
        assert_eq!(subs.len(), 3);
        for (sp, _) in &subs {
            assert!(sp.0.windows(2).any(|w| w == [1, 2]), "subpath {sp:?} must preserve junction 1->2");
        }
        // Mono-exon: [0, 1, 2] with reads ending at seg 0.
        let mut gm = SpliceGraph::new(vec![
            Segment { id: 0, start: 0, end: 2478 },
            Segment { id: 1, start: 2478, end: 4265 },
            Segment { id: 2, start: 4265, end: 5394 },
        ]);
        gm.add_edge(0, 1, EdgeKind::Adjacent);
        gm.add_edge(1, 2, EdgeKind::Adjacent);
        let mclasses = vec![ReadClass {
            chain: vec![0], polya: false, count: 22.0, gstart_q: 1000, gend_q: 2468, n_reads: 22,
            alts: vec![], err_alts: vec![], junction_error: 0.0, at_start: false, at_end: false,
            start_off: 1000, end_off: 10, termini: vec![],
        }];
        let msubs = same_chain_profile_subpaths(&gm, &Path(vec![0, 1, 2]), &mclasses);
        assert!(msubs.iter().any(|(sp, sh)| sp.0 == vec![0] && *sh == 1));
    }

    #[test]
    fn singleton_profile_rescue_recovers_apa_mono_exon_and_conserves_mass() {
        use isobath_graph::{Segment, EdgeKind};
        use isobath_locus::{BuiltLocus, LocusSpec};
        // Reproduce TIGD5 on poly(A)-trimmed PacBio Kinnex: 5.4 kb mono-exon [0,1,2] with 22 reads
        // ending at a proximal APA site (end of seg 0, 2916 bp upstream of annotated 3' end).
        let mut g = SpliceGraph::new(vec![
            Segment { id: 0, start: 0, end: 2478 },
            Segment { id: 1, start: 2478, end: 4265 },
            Segment { id: 2, start: 4265, end: 5394 },
        ]);
        g.add_source(0, true);
        g.add_sink(2, true);
        g.add_edge(0, 1, EdgeKind::Adjacent);
        g.add_edge(1, 2, EdgeKind::Adjacent);
        let classes = vec![ReadClass {
            chain: vec![0], polya: false, count: 22.0, gstart_q: 1000, gend_q: 2468, n_reads: 22,
            alts: vec![], err_alts: vec![], junction_error: 0.0, at_start: false, at_end: false,
            start_off: 1000, end_off: 10, termini: vec![],
        }];
        let em = EndModel {
            t5: 0.5871, t3: 0.2630, polya_sens: 1e-4, polya_fp: 1.54e-4,
            scale5: 2539.0, scale3: 1063.6, mixture5: None, case_weights: None, k5: None, k3: None,
        };
        let export = g.export();
        let q = graph_walk_noise(&export, &classes, 1000.0, 0.001).unwrap();
        let seg_lens: Vec<f64> = vec![2478.0, 1787.0, 1129.0];
        let full_path = Path(vec![0, 1, 2]);
        // Confirm baseline fixed-end identify() drops it with negative LRT!
        let lik0 = layer_matrix("graph-walk", &em, &classes, std::slice::from_ref(&full_path), &seg_lens, 5394.0, 0.196, &export, Some(&q), None);
        let id0 = isobath_solve::identify(&lik0, &[CandInfo { annotated: true, ..CandInfo::default() }], &IdentifyConfig { delta: 0.5 * 22.0_f64.ln(), annotated_delta_scale: 0.5, intervals: false, ..IdentifyConfig::default() });
        assert_eq!(id0.tier[0], TIER_NONE, "baseline rigid-end identify should drop APA-shifted mono-exon");
        assert!(id0.lrt[0] < 0.0, "baseline LRT should be negative, got {}", id0.lrt[0]);

        // Now verify identify_locus rescues it via BIC-penalized same-chain profiling and conserves mass!
        let locus = BuiltLocus {
            observation_version: 2,
            end_overhang_tol: 50,
            n_end_overhang_corrected: 0,
            spec: LocusSpec { id: "L_TIGD5".into(), chrom: "chr8".into(), start: 0, end: 5394, strand: '+', transcripts: vec![] },
            end_support: None,
            end_refinements: None,
            graph: export,
            classes,
            annotated_paths: vec![("ENST_TIGD5".into(), full_path.clone())],
            annotated_original_exons: None,
            n_reads: 22,
            junction_correction: None,
            n_unassignable: 0,
            n_paths: 1.0,
            end_refine: vec![],
            phased_junction_pairs: vec![].into(),
            junction_seq_meta: None,
            end_seq_meta: None,
        };
        let lp = LayerParams {
            refine_ends: false, measure: "graph-walk", eps: 0.196, delta_mult: 1.0, ebic_gamma: 0.0,
            end_confirm: false, ratio_star: 1.0, ratio_pa_star: 1.0, snap_window: 50.0,
            link_min_reads: 1.0, end_min_polya: 1.0, min_unique: 1.0, intervals: false,
            interval_delta: isobath_solve::DEFAULT_INTERVAL_DELTA, min_share: 0.0, novel_min_theta: 0.01,
            end_min_dist: 100.0, end_splice_tol: 10, annotated_delta_scale: 0.5, annotated_unique_read: true,
            end_anchor: false, a0_end: 5.0, end_atom_m: 3,
            end_cell_tol: 50, ont_anchored: false, k_ont: 5, eps_ont: 0.1,
            k_pa: 3, ont_novel_ends_anchored: false, catalog_tier: false, catalog_evidence: false,
            catalog_min_count: 5.0, catalog_min_theta: 0.01, bayes: false, bayes_pi: 0.25,
            bayes_novel_read_anchored: false, bayes_adaptive_target: true, bayes_phat: None, pre_mrna_model: false,
        };
        let out = identify_locus(
            &locus, &g, std::slice::from_ref(&full_path), &[0], 64.0, "g0", &em, &seg_lens, 5394.0,
            &lp, &q, None, false, &[], 0.0,
        );
        assert_eq!(out.calls.len(), 1);
        assert_eq!(out.calls[0].tier, TIER_IDENTIFIED, "singleton profile rescue must recover APA mono-exon");
        assert!(out.calls[0].lrt > 20.0, "rescued profile LRT should be strongly positive, got {}", out.calls[0].lrt);
        let mass_sum = out.mass.reported + out.mass.unreported + out.mass.background + out.mass.unexplained;
        assert!((mass_sum - out.mass.total).abs() < 1e-6, "mass conservation violated: {mass_sum} vs {}", out.mass.total);
    }

    #[test]
    fn terminal_graft_filter_drops_zero_overhang_and_unwitnessed_adjacent_grafts() {
        use isobath_graph::{EdgeKind, Segment, SpliceGraph};
        let mut g = SpliceGraph::new(vec![
            Segment { id: 0, start: 0, end: 100 },
            Segment { id: 1, start: 100, end: 300 },
            Segment { id: 2, start: 500, end: 700 },
            Segment { id: 3, start: 550, end: 700 },
            Segment { id: 4, start: 700, end: 900 },
        ]);
        g.add_edge(0, 1, EdgeKind::Adjacent);
        g.add_edge(1, 2, EdgeKind::Junction { annotated: true });
        g.add_edge(1, 3, EdgeKind::Junction { annotated: false });
        g.add_edge(2, 4, EdgeKind::Adjacent);
        g.add_edge(3, 4, EdgeKind::Adjacent);
        g.add_source(0, true);
        g.add_source(1, false);
        g.add_sink(2, true);
        g.add_sink(3, false);
        g.add_sink(4, false);

        let mk_class = |chain: Vec<u32>, count: f64| ReadClass {
            chain, polya: false, count, gstart_q: 0, gend_q: 0, n_reads: count as u32,
            alts: vec![], err_alts: vec![], junction_error: 0.0,
            at_start: false, at_end: false, start_off: 0, end_off: 0, termini: vec![],
        };
        let classes = vec![
            mk_class(vec![1, 2], 10.0),
            mk_class(vec![1, 3], 5.0),
            mk_class(vec![0, 1, 3], 2.0),
            mk_class(vec![0, 1], 3.0),
        ];
        let ann = Path(vec![0, 1, 2]);
        let trimmed_ann = Path(vec![1, 2]);
        let unwitnessed_ann_graft = Path(vec![0, 1, 2, 4]);
        let unwitnessed_nov_graft = Path(vec![0, 1, 3, 4]);
        let witnessed_nov = Path(vec![0, 1, 3]);
        let core_nov = Path(vec![1, 3]);
        let mono_witnessed = Path(vec![0, 1]);
        let mono_unwitnessed = Path(vec![2, 4]);

        let mut paths = vec![
            ann.clone(),
            trimmed_ann.clone(),
            unwitnessed_ann_graft.clone(),
            unwitnessed_nov_graft.clone(),
            witnessed_nov.clone(),
            core_nov.clone(),
            mono_witnessed.clone(),
            mono_unwitnessed.clone(),
        ];
        filter_terminal_grafts(&g, &classes, &[("ENST_ANN".into(), ann.clone())], &mut paths);
        assert!(paths.contains(&ann), "annotated transcript must always be retained");
        assert!(!paths.contains(&trimmed_ann), "zero-overhang trimmed annotated-IC decoy must be dropped");
        assert!(!paths.contains(&unwitnessed_ann_graft), "unwitnessed adjacent terminal graft on annotated IC must be dropped");
        assert!(!paths.contains(&unwitnessed_nov_graft), "unwitnessed adjacent terminal graft on novel IC must be dropped");
        assert!(paths.contains(&witnessed_nov), "novel IC with witnessed adjacent terminal segment must be kept");
        assert!(paths.contains(&core_nov), "novel IC without adjacent terminal segments must be kept");
        assert!(paths.contains(&mono_witnessed), "witnessed novel mono-exon path must be retained");
        assert!(!paths.contains(&mono_unwitnessed), "unwitnessed adjacent mono-exon graft must be dropped");
    }

    #[test]
    fn ghost_refit_rescues_annotated_silenced_by_zero_unique_rejected_novel() {
        use isobath_graph::{EdgeKind, Segment, SpliceGraph};
        use isobath_locus::{BuiltLocus, LocusSpec};

        let mut g = SpliceGraph::new(vec![
            Segment { id: 0, start: 0, end: 1_500 },
            Segment { id: 1, start: 2_000, end: 2_200 },
            Segment { id: 2, start: 3_000, end: 3_300 },
            Segment { id: 3, start: 4_000, end: 4_300 },
            Segment { id: 4, start: 5_000, end: 5_300 },
        ]);
        g.add_edge(0, 2, EdgeKind::Junction { annotated: true });
        g.add_edge(1, 2, EdgeKind::Junction { annotated: true });
        g.add_edge(2, 3, EdgeKind::Junction { annotated: true });
        g.add_edge(3, 4, EdgeKind::Junction { annotated: true });
        g.add_source(0, true);
        g.add_source(1, true);
        g.add_sink(4, true);

        let ann = Path(vec![0, 2, 3, 4]);
        let ghost = Path(vec![1, 2, 3, 4]);
        let classes = vec![ReadClass {
            chain: vec![2, 3, 4], polya: true, count: 4.0, gstart_q: 3_010, gend_q: 5_300, n_reads: 4,
            alts: vec![], err_alts: vec![], junction_error: 0.0,
            at_start: false, at_end: true, start_off: 10, end_off: 0, termini: vec![],
        }];
        let em = EndModel {
            t5: 0.5, t3: 0.1, polya_sens: 0.9, polya_fp: 0.01,
            scale5: 1500.0, scale3: 500.0, mixture5: None, case_weights: None, k5: None, k3: None,
        };
        let export = g.export();
        let q = graph_walk_noise(&export, &classes, 1000.0, 0.01).unwrap();
        let seg_lens = vec![1_500.0, 200.0, 300.0, 300.0, 300.0];
        let exonic_len: f64 = seg_lens.iter().sum();

        // Confirm raw single-pass identify() leaves BOTH candidates at TIER_NONE because ghost
        // wins theta=1.0 via shorter 5' truncation distance, then fails its negative novel-prior shift.
        let lik0 = layer_matrix("graph-walk", &em, &classes, &[ann.clone(), ghost.clone()], &seg_lens, exonic_len, 0.05, &export, Some(&q), None);
        let infos0 = vec![
            CandInfo { annotated: true, ..CandInfo::default() },
            CandInfo { annotated: false, delta_shift: -50.0, ..CandInfo::default() },
        ];
        let id0 = isobath_solve::identify(&lik0, &infos0, &IdentifyConfig {
            delta: 0.5 * 4.0_f64.ln(), annotated_delta_scale: 0.5, intervals: false, ..IdentifyConfig::default()
        });
        assert_eq!(id0.tier[0], TIER_NONE, "single-pass identify should have annotated silenced by ghost");
        assert_eq!(id0.tier[1], TIER_NONE, "single-pass identify should reject ghost via negative prior shift");
        assert_eq!(id0.n_unique[1], 0.0);

        let locus = BuiltLocus {
            observation_version: 2,
            end_overhang_tol: 50,
            n_end_overhang_corrected: 0,
            spec: LocusSpec { id: "L_GHOST".into(), chrom: "chr1".into(), start: 0, end: 5_300, strand: '+', transcripts: vec![] },
            end_support: None, end_refinements: None, graph: export, classes,
            annotated_paths: vec![("ENST_LONG".into(), ann.clone())],
            annotated_original_exons: None, n_reads: 4, junction_correction: None,
            n_unassignable: 0, n_paths: 2.0, end_refine: vec![], phased_junction_pairs: vec![].into(),
            junction_seq_meta: None, end_seq_meta: None,
        };
        let lp = LayerParams {
            refine_ends: false, measure: "graph-walk", eps: 0.05, delta_mult: 1.0, ebic_gamma: 0.0,
            end_confirm: false, ratio_star: 1.0, ratio_pa_star: 1.0, snap_window: 50.0,
            link_min_reads: 1.0, end_min_polya: 1.0, min_unique: 1.0, intervals: false,
            interval_delta: isobath_solve::DEFAULT_INTERVAL_DELTA, min_share: 0.0, novel_min_theta: 0.01,
            end_min_dist: 100.0, end_splice_tol: 10, annotated_delta_scale: 0.5, annotated_unique_read: true,
            end_anchor: false, a0_end: 5.0, end_atom_m: 3,
            end_cell_tol: 50, ont_anchored: false, k_ont: 5, eps_ont: 0.1,
            k_pa: 3, ont_novel_ends_anchored: false, catalog_tier: false, catalog_evidence: false,
            catalog_min_count: 5.0, catalog_min_theta: 0.01, bayes: false, bayes_pi: 0.25,
            bayes_novel_read_anchored: false, bayes_adaptive_target: true, bayes_phat: None, pre_mrna_model: false,
        };
        let out = identify_locus(
            &locus, &g, &[ann.clone(), ghost.clone()], &[1], 64.0, "g0", &em, &seg_lens, exonic_len,
            &lp, &q, None, false, &[0.0, -50.0], 1.0,
        );
        let ann_call = out.calls.iter().find(|c| c.annotated_id.as_deref() == Some("ENST_LONG")).unwrap();
        assert_eq!(ann_call.tier, TIER_IDENTIFIED, "ghost refit must rescue annotated transcript");
        assert!(ann_call.theta > 0.99 && ann_call.lrt > 0.0, "rescued annotated should carry locus mass");
        let mass_sum = out.mass.reported + out.mass.unreported + out.mass.background + out.mass.unexplained;
        assert!((mass_sum - out.mass.total).abs() < 1e-6, "mass conservation violated: {mass_sum} vs {}", out.mass.total);
    }

    #[test]
    fn ghost_refit_preserves_rejected_novel_with_unique_read() {
        use isobath_graph::{EdgeKind, Segment, SpliceGraph};
        use isobath_locus::{BuiltLocus, LocusSpec};

        let mut g = SpliceGraph::new(vec![
            Segment { id: 0, start: 0, end: 10_000 },
            Segment { id: 1, start: 10_500, end: 10_800 },
            Segment { id: 2, start: 11_000, end: 11_300 },
            Segment { id: 3, start: 12_000, end: 12_300 },
        ]);
        g.add_edge(0, 2, EdgeKind::Junction { annotated: true });
        g.add_edge(1, 2, EdgeKind::Junction { annotated: false });
        g.add_edge(2, 3, EdgeKind::Junction { annotated: true });
        g.add_source(0, true);
        g.add_source(1, false);
        g.add_sink(3, true);

        let ann = Path(vec![0, 2, 3]);
        let novel_with_unique = Path(vec![1, 2, 3]);
        let classes = vec![
            ReadClass {
                chain: vec![2, 3], polya: true, count: 4.0, gstart_q: 11_010, gend_q: 12_300, n_reads: 4,
                alts: vec![], err_alts: vec![], junction_error: 0.0,
                at_start: false, at_end: true, start_off: 10, end_off: 0, termini: vec![],
            },
            ReadClass {
                chain: vec![1, 2, 3], polya: true, count: 2.0, gstart_q: 10_500, gend_q: 12_300, n_reads: 2,
                alts: vec![], err_alts: vec![], junction_error: 0.0,
                at_start: true, at_end: true, start_off: 0, end_off: 0, termini: vec![],
            },
        ];
        let em = EndModel {
            t5: 0.5, t3: 0.1, polya_sens: 0.9, polya_fp: 0.01,
            scale5: 1000.0, scale3: 500.0, mixture5: None, case_weights: None, k5: None, k3: None,
        };
        let export = g.export();
        let q = graph_walk_noise(&export, &classes, 1000.0, em.polya_rate()).unwrap();
        let seg_lens = vec![10_000.0, 300.0, 300.0, 300.0];
        let exonic_len: f64 = seg_lens.iter().sum();

        let locus = BuiltLocus {
            observation_version: 2, end_overhang_tol: 50, n_end_overhang_corrected: 0,
            spec: LocusSpec { id: "L_UNIQ".into(), chrom: "chr1".into(), start: 0, end: 12_300, strand: '+', transcripts: vec![] },
            end_support: None, end_refinements: None, graph: export, classes,
            annotated_paths: vec![("ENST_LONG".into(), ann.clone())],
            annotated_original_exons: None, n_reads: 6, junction_correction: None,
            n_unassignable: 0, n_paths: 2.0, end_refine: vec![], phased_junction_pairs: vec![].into(),
            junction_seq_meta: None, end_seq_meta: None,
        };
        let lp = LayerParams {
            refine_ends: false, measure: "graph-walk", eps: 0.05, delta_mult: 1.0, ebic_gamma: 0.0,
            end_confirm: false, ratio_star: 1.0, ratio_pa_star: 1.0, snap_window: 50.0,
            link_min_reads: 1.0, end_min_polya: 1.0, min_unique: 1.0, intervals: false,
            interval_delta: isobath_solve::DEFAULT_INTERVAL_DELTA, min_share: 0.0, novel_min_theta: 0.01,
            end_min_dist: 100.0, end_splice_tol: 10, annotated_delta_scale: 0.5, annotated_unique_read: true,
            end_anchor: false, a0_end: 5.0, end_atom_m: 3,
            end_cell_tol: 50, ont_anchored: false, k_ont: 5, eps_ont: 0.1,
            k_pa: 3, ont_novel_ends_anchored: false, catalog_tier: false, catalog_evidence: false,
            catalog_min_count: 5.0, catalog_min_theta: 0.01, bayes: false, bayes_pi: 0.25,
            bayes_novel_read_anchored: false, bayes_adaptive_target: true, bayes_phat: None, pre_mrna_model: false,
        };
        let out = identify_locus(
            &locus, &g, &[ann.clone(), novel_with_unique.clone()], &[1], 64.0, "g0", &em, &seg_lens, exonic_len,
            &lp, &q, None, false, &[0.0, -50.0], 1.0,
        );
        let nov_call = out.calls.iter().find(|c| c.annotated_id.is_none()).unwrap();
        assert_eq!(nov_call.tier, TIER_NONE);
        assert!(nov_call.n_unique >= 1.0 && nov_call.theta > 0.5, "rejected novel with unique reads must remain in model");
        let mass_sum = out.mass.reported + out.mass.unreported + out.mass.background + out.mass.unexplained;
        assert!((mass_sum - out.mass.total).abs() < 1e-6, "mass conservation violated: {mass_sum} vs {}", out.mass.total);
    }

    #[test]
    fn observed_pool_is_not_over_cap() {
        let mk = |term: &str| ColgenRow {
            locus: "L".into(), n_paths: 10.0, n_columns: 2, master_nonconverged: 0,
            master_max_gap: 0.0, final_master_converged: true, final_master_gap: 0.0,
            matrix_micros: 0, master_micros: 0, pricing_micros: 0, n_annotated: 1,
            rounds: 0, pricing_calls: 0, max_states: 0, truncated: false,
            termination: term.into(), final_gap_valid: false, final_gap: f64::NAN,
            best_rejected_gain: 0.0, repaired: 0, micros: 0, columns: vec![],
        };
        assert!(!is_over_cap_colgen(None));
        assert!(!is_over_cap_colgen(Some(&mk("observed_pool"))));
        assert!(is_over_cap_colgen(Some(&mk("converged"))));
    }

    #[test]
    fn pre_mrna_decoupled_eps_and_nuisance_column_suppress_intronic_decoy() {
        use isobath_graph::{EdgeKind, Segment, SpliceGraph};
        use isobath_locus::{BuiltLocus, LocusSpec};

        // Multi-exon locus: exon0 [0,500) -> junction -> exon2 [5500,6000);
        // intronic unspliced segment 1 at [2000,3200).
        let mut g = SpliceGraph::new(vec![
            Segment { id: 0, start: 0, end: 500 },
            Segment { id: 1, start: 2_000, end: 3_200 },
            Segment { id: 2, start: 5_500, end: 6_000 },
        ]);
        g.add_edge(0, 2, EdgeKind::Junction { annotated: true });
        g.add_source(0, true);
        g.add_sink(2, true);
        g.add_source(1, false);
        g.add_sink(1, false);

        let ann = Path(vec![0, 2]);
        let intronic_mono = Path(vec![1]);
        let classes = vec![
            ReadClass {
                chain: vec![0, 2], polya: true, count: 10.0, gstart_q: 0, gend_q: 6_000, n_reads: 10,
                alts: vec![], err_alts: vec![], junction_error: 0.0,
                at_start: true, at_end: true, start_off: 0, end_off: 0, termini: vec![],
            },
            ReadClass {
                chain: vec![1], polya: false, count: 40.0, gstart_q: 2_000, gend_q: 3_200, n_reads: 40,
                alts: vec![], err_alts: vec![], junction_error: 0.0,
                at_start: true, at_end: true, start_off: 0, end_off: 0, termini: vec![],
            },
        ];
        let em = EndModel {
            t5: 0.5, t3: 0.1, polya_sens: 0.9, polya_fp: 0.01,
            scale5: 1000.0, scale3: 500.0, mixture5: None, case_weights: None, k5: None, k3: None,
        };
        let export = g.export();
        let locus = BuiltLocus {
            observation_version: 2, end_overhang_tol: 50, n_end_overhang_corrected: 0,
            spec: LocusSpec { id: "L_PRE".into(), chrom: "chr1".into(), start: 0, end: 6_000, strand: '+', transcripts: vec![] },
            end_support: None, end_refinements: None, graph: export.clone(), classes: classes.clone(),
            annotated_paths: vec![("ENST_ME".into(), ann.clone())],
            annotated_original_exons: None, n_reads: 50, junction_correction: None,
            n_unassignable: 0, n_paths: 2.0, end_refine: vec![], phased_junction_pairs: vec![].into(),
            junction_seq_meta: None, end_seq_meta: None,
        };

        // Mechanism 2: standard eps hits 0.50 cap on 80% unspliced intronic pre-mRNA, while
        // decoupled eps stays at the 0.005 floor and reports pre_frac = 0.80.
        let (eps_old, _) = estimate_noise_eps(std::slice::from_ref(&locus), 10);
        let (eps_new, n_cal, pre_med) = estimate_noise_eps_decoupled(std::slice::from_ref(&locus), 10);
        assert!((eps_old - 0.5).abs() < 1e-6, "expected legacy eps to hit 0.5 cap, got {eps_old}");
        assert_eq!(n_cal, 1);
        assert!(eps_new <= 0.01, "expected decoupled eps near 0.005, got {eps_new}");
        assert!((pre_med - 0.80).abs() < 1e-6, "expected pre_med 0.80, got {pre_med}");

        // Mechanism 1: clean locus without intronic reads produces None.
        let mut clean_locus = locus.clone();
        clean_locus.classes.truncate(1);
        assert!(pre_mrna_column(&clean_locus, &g, &em).is_none());

        // With intronic unspliced reads, pre_mrna_column is Some, zero on spliced class, positive on unspliced.
        let col = pre_mrna_column(&locus, &g, &em).expect("expected pre-mRNA column");
        assert_eq!(col[0], 0.0);
        assert!(col[1] > 0.0 && col[1].is_finite());

        // identify_locus with pre_mrna_model=true preserves exact mass conservation and keeps
        // mature annotated transcript reads uninflated (~10) while accounting intronic reads.
        let q = graph_walk_noise(&export, &classes, 1000.0, em.polya_rate()).unwrap();
        let seg_lens = vec![500.0, 1_200.0, 500.0];
        let exonic_len: f64 = seg_lens.iter().sum();
        let lp = LayerParams {
            refine_ends: false, measure: "graph-walk", eps: eps_new, delta_mult: 1.0, ebic_gamma: 0.0,
            end_confirm: false, ratio_star: 1.0, ratio_pa_star: 1.0, snap_window: 50.0,
            link_min_reads: 1.0, end_min_polya: 1.0, min_unique: 1.0, intervals: false,
            interval_delta: isobath_solve::DEFAULT_INTERVAL_DELTA, min_share: 0.0, novel_min_theta: 0.01,
            end_min_dist: 100.0, end_splice_tol: 10, annotated_delta_scale: 0.5, annotated_unique_read: true,
            end_anchor: false, a0_end: 5.0, end_atom_m: 3,
            end_cell_tol: 50, ont_anchored: false, k_ont: 5, eps_ont: 0.1,
            k_pa: 3, ont_novel_ends_anchored: false, catalog_tier: false, catalog_evidence: false,
            catalog_min_count: 5.0, catalog_min_theta: 0.01, bayes: false, bayes_pi: 0.25,
            bayes_novel_read_anchored: false, bayes_adaptive_target: true, bayes_phat: None, pre_mrna_model: true,
        };
        let out = identify_locus(
            &locus, &g, &[ann.clone(), intronic_mono.clone()], &[], 64.0, "g0", &em, &seg_lens, exonic_len,
            &lp, &q, None, false, &[0.0, 0.0], 0.0,
        );
        let ann_call = out.calls.iter().find(|c| c.annotated_id.as_deref() == Some("ENST_ME")).unwrap();
        assert_eq!(ann_call.tier, TIER_IDENTIFIED);
        assert!((ann_call.assigned_reads_reported - 10.0).abs() < 0.2, "mature reads should stay ~10, got {}", ann_call.assigned_reads_reported);
        assert!(out.mass.pre_mrna > 30.0 && out.mass.pre_mrna + out.mass.background >= 39.0, "intronic pre-mRNA reads should go to pre_mrna/background mass, got pre_mrna={} bg={}", out.mass.pre_mrna, out.mass.background);
        let mass_sum = out.mass.reported + out.mass.unreported + out.mass.pre_mrna + out.mass.background + out.mass.unexplained;
        assert!((mass_sum - out.mass.total).abs() < 1e-6, "mass conservation violated: {mass_sum} vs {}", out.mass.total);

        // Non-intronic unspliced mismatch (e.g. exonic artifact beyond exon 2, outside any
        // ref_path intron) must still count toward bad in estimate_noise_eps_decoupled.
        let mut g_non_int = SpliceGraph::new(vec![
            Segment { id: 0, start: 0, end: 500 },
            Segment { id: 1, start: 5_500, end: 6_000 },
            Segment { id: 2, start: 7_000, end: 7_500 },
        ]);
        g_non_int.add_edge(0, 1, EdgeKind::Junction { annotated: true });
        g_non_int.add_source(0, true);
        g_non_int.add_sink(1, true);
        g_non_int.add_source(2, false);
        g_non_int.add_sink(2, false);
        let non_int_locus = BuiltLocus {
            observation_version: 2, end_overhang_tol: 50, n_end_overhang_corrected: 0,
            spec: LocusSpec { id: "L_NONINT".into(), chrom: "chr1".into(), start: 0, end: 7_500, strand: '+', transcripts: vec![] },
            end_support: None, end_refinements: None, graph: g_non_int.export(),
            classes: vec![
                ReadClass {
                    chain: vec![0, 1], polya: true, count: 90.0, gstart_q: 0, gend_q: 6_000, n_reads: 90,
                    alts: vec![], err_alts: vec![], junction_error: 0.0,
                    at_start: true, at_end: true, start_off: 0, end_off: 0, termini: vec![],
                },
                ReadClass {
                    chain: vec![2], polya: false, count: 10.0, gstart_q: 7_000, gend_q: 7_500, n_reads: 10,
                    alts: vec![], err_alts: vec![], junction_error: 0.0,
                    at_start: true, at_end: true, start_off: 0, end_off: 0, termini: vec![],
                },
            ],
            annotated_paths: vec![("ENST_NI".into(), Path(vec![0, 1]))],
            annotated_original_exons: None, n_reads: 100, junction_correction: None,
            n_unassignable: 0, n_paths: 2.0, end_refine: vec![], phased_junction_pairs: vec![].into(),
            junction_seq_meta: None, end_seq_meta: None,
        };
        let (eps_ni, _, pre_ni) = estimate_noise_eps_decoupled(std::slice::from_ref(&non_int_locus), 10);
        assert!((eps_ni - 0.10).abs() < 1e-6, "non-intronic unspliced mismatch must still count in eps, got {eps_ni}");
        assert!((pre_ni - 0.0).abs() < 1e-6, "non-intronic mismatch must not count as pre-mRNA, got {pre_ni}");
    }

    #[test]
    fn ratio_star_clamps_finite_above_cap_and_falls_back_only_on_nonfinite() {
        assert!((resolve_end_ratio_star(f64::NAN, 3.0, 100.0) - 3.0).abs() < 1e-12);
        assert!((resolve_end_ratio_star(f64::INFINITY, 3.0, 100.0) - 3.0).abs() < 1e-12);
        assert!((resolve_end_ratio_star(1.5, 3.0, 100.0) - 3.0).abs() < 1e-12);
        assert!((resolve_end_ratio_star(17.5, 3.0, 100.0) - 17.5).abs() < 1e-12);
        assert!((resolve_end_ratio_star(154.5, 3.0, 100.0) - 100.0).abs() < 1e-12);
    }

    #[test]
    fn unannotated_locus_lambda_interpolates_smoothly_by_empirical_bayes_surprisal() {
        let (m_complete, pi_c) = unannotated_locus_lambda(64.0, 21_891, 888, "auto");
        assert!((m_complete - 64.0).abs() < 1e-12, "complete GTF should stay at 64.0, got {m_complete}");
        assert!(pi_c < 0.05);

        let (m_half, _) = unannotated_locus_lambda(64.0, 4_000, 4_000, "auto");
        assert!(m_half > 25.0 && m_half < 30.0, "50% GTF should interpolate smoothly (~27.1), got {m_half}");

        let (m_chr1, _) = unannotated_locus_lambda(64.0, 1_200, 6_500, "auto");
        assert!(m_chr1 > 16.0 && m_chr1 < 20.0, "chr1-only GTF should be near de novo (~18.7), got {m_chr1}");

        let (m_3pct, _) = unannotated_locus_lambda(64.0, 250, 7_500, "auto");
        assert!(m_3pct > 16.0 && m_3pct < 17.0, "3% GTF should be ~16.5, got {m_3pct}");

        let (m_leg, _) = unannotated_locus_lambda(64.0, 0, 1_000, "legacy");
        assert!((m_leg - 64.0).abs() < 1e-12);

        // Small targeted / spike-in panels (e.g. 7 SIRV loci + 7 antisense artifacts) must stay
        // at base_lambda under the guided Beta(1, 199) prior rather than slashing to de novo.
        let (m_panel64, _) = unannotated_locus_lambda(64.0, 7, 7, "auto");
        assert!((m_panel64 - 64.0).abs() < 1e-12, "small panel at lambda=64 must stay 64.0, got {m_panel64}");
        let (m_panel256, _) = unannotated_locus_lambda(256.0, 7, 7, "auto");
        assert!((m_panel256 - 256.0).abs() < 1e-12, "small panel at lambda=256 must stay 256.0, got {m_panel256}");

        let (m_dn, _) = unannotated_locus_lambda(64.0, 20_000, 10, "denovo");
        assert!((m_dn - 16.0).abs() < 1e-12);

        // Monotonicity across missingness grid.
        let mut prev = f64::INFINITY;
        for u in [0, 100, 500, 2_000, 5_000, 9_000, 10_000] {
            let (m, _) = unannotated_locus_lambda(64.0, 10_000 - u, u, "auto");
            assert!(m <= prev + 1e-12, "expected monotone non-increasing m_eff, got {m} > {prev}");
            prev = m;
        }
    }

    #[test]
    fn nested_eps_singleton_rescues_signal_with_incompatible_reads_and_rejects_pure_noise() {
        // 8 compatible reads (L=0.25 vs q=0.01) + 9 incompatible reads (L=0 vs q=0.05).
        // With fixed eps=0.03, the 9 incompatible reads drive fixed-eps LRT negative;
        // nested-eps finds e* ~ 9/17 and yields a strongly positive BIC-penalized LRT.
        let (e_star, lrt) = nested_eps_singleton_lrt_cols(&[0.25, 0.0], &[0.01, 0.05], &[8.0, 9.0], 0.03, 17.0)
            .expect("signal should rescue");
        assert!(e_star > 0.4 && e_star < 0.7, "expected e* near 9/17, got {e_star}");
        assert!(lrt > 10.0, "expected strongly positive nested LRT, got {lrt}");

        // Pure noise locus where L <= q for all reads: must return None (e* = 1.0).
        assert!(nested_eps_singleton_lrt_cols(&[0.005, 0.0], &[0.01, 0.05], &[10.0, 10.0], 0.03, 20.0).is_none());
    }

    #[test]
    fn bayes_decide_blocks_b2_single_outlier_inward_bypass_and_protects_trailing_tail() {
        let mut terms: Vec<OntTerm> = (0..8).map(|_| OntTerm { pos: 1500, w: 1.0, polya: false }).collect();
        terms.push(OntTerm { pos: 1700, w: 1.0, polya: false });
        terms.push(OntTerm { pos: 1800, w: 1.0, polya: false });
        terms.push(OntTerm { pos: 1850, w: 1.0, polya: false });
        terms.push(OntTerm { pos: 2080, w: 1.0, polya: false });
        assert_eq!(bayes_decide_ext(&terms, 2000, true, 50, 50, 0.25, 0.80, true, None), None);

        let sharp: Vec<OntTerm> = (0..15).map(|_| OntTerm { pos: 1500, w: 1.0, polya: false }).collect();
        assert_eq!(bayes_decide_ext(&sharp, 2000, true, 50, 50, 0.25, 0.80, true, None), Some(1500));

        let mut outward: Vec<OntTerm> = (0..25).map(|_| OntTerm { pos: 2400, w: 1.0, polya: false }).collect();
        outward.push(OntTerm { pos: 2005, w: 1.0, polya: false });
        assert_eq!(bayes_decide_ext(&outward, 2000, true, 50, 50, 0.25, 0.80, true, None), Some(2400));
    }

    #[test]
    fn bayes_select_target_requires_at_least_two_reads_at_high_completeness() {
        // Single truncated read at pos 200 must not override an annotated boundary even at phat=0.90.
        let one = vec![OntTerm { pos: 200, w: 1.0, polya: false }];
        assert_eq!(bayes_select_target(&one, false, 1.0, 50, 0.90, true), None);
        // Two reads clustering at pos 200 do form a valid high-completeness target.
        let two = vec![OntTerm { pos: 200, w: 2.0, polya: false }];
        assert_eq!(bayes_select_target(&two, false, 2.0, 50, 0.90, true), Some(200));
    }
}

#[cfg(test)]
mod platform_preset_tests {
    use super::Args;
    use clap::{CommandFactory, FromArgMatches};

    // Resolve a solve-loci argv exactly as main.rs does.
    fn resolve(argv: &[&str]) -> Args {
        let m = crate::Cli::command().get_matches_from(argv);
        let mut cli = crate::Cli::from_arg_matches(&m).unwrap();
        let (name, sub) = m.subcommand().unwrap();
        assert_eq!(name, "solve-loci");
        let given = |f: &str| sub.value_source(f) == Some(clap::parser::ValueSource::CommandLine);
        if let crate::Cmd::SolveLoci(a) = &mut cli.cmd { a.apply_platform(&given); }
        let crate::Cmd::SolveLoci(a) = cli.cmd else { unreachable!() };
        a
    }

    #[test]
    fn platform_presets_resolve_per_platform_and_explicit_wins() {
        let base = ["isobath", "solve-loci", "--loci", "l.jsonl", "--out", "o"];
        // pacbio preset: read-anchored candidate-first observed pool, alpha-end 1e-6, over-cap 1.
        let mut v = base.to_vec(); v.extend(["--platform", "pacbio"]);
        let a = resolve(&v);
        assert_eq!(a.lambda, "64");
        assert_eq!(a.cell_jitter_alpha, 0.4);
        assert!(!a.refine_ends);
        assert_eq!(a.end_anchor, "read-anchored");
        assert_eq!(a.candidates, "observed");
        assert_eq!(a.alpha_end, 1e-6);
        assert_eq!(a.over_cap_lambda_scale, 1.0);
        assert_eq!(a.catalog_tier, "off");       // R3 phase-6a: catalog tier OFF for PacBio
        // ont preset: ont-anchored known-chain ends, over-cap 4, k_ont 5, eps 0.10, novel ends graph.
        let mut v = base.to_vec(); v.extend(["--platform", "ont"]);
        let a = resolve(&v);
        assert_eq!(a.lambda, "64");
        assert_eq!(a.cell_jitter_alpha, 0.4);
        assert!(!a.refine_ends);
        assert_eq!(a.end_anchor, "ont-anchored");
        assert_eq!(a.over_cap_lambda_scale, 4.0);
        assert_eq!(a.k_ont, 5);
        assert_eq!(a.eps_ont, 0.10);
        assert_eq!(a.candidates, "auto");        // ONT keeps the auto candidate pool
        assert_eq!(a.ont_novel_ends, "graph");   // novel ends stay graph-derived (default)
        assert_eq!(a.catalog_tier, "on");        // R3 phase-6a: catalog tier ON for ONT
        assert_eq!(a.catalog_min_count, 2.0);
        assert_eq!(a.catalog_min_theta, 0.0);
        // Explicit flags override the preset.
        let mut v = base.to_vec();
        v.extend(["--platform", "pacbio", "--lambda", "32", "--candidates", "auto",
            "--end-anchor", "legacy", "--cell-jitter-alpha", "0.8"]);
        let a = resolve(&v);
        assert_eq!(a.lambda, "32");
        assert_eq!(a.candidates, "auto");
        assert_eq!(a.end_anchor, "legacy");
        assert_eq!(a.cell_jitter_alpha, 0.8);
        // An explicit --catalog-tier wins over the preset on either platform.
        let mut v = base.to_vec(); v.extend(["--platform", "ont", "--catalog-tier", "off"]);
        assert_eq!(resolve(&v).catalog_tier, "off");
        let mut v = base.to_vec(); v.extend(["--platform", "pacbio", "--catalog-tier", "on", "--catalog-min-count", "5", "--catalog-min-theta", "0.01"]);
        let a = resolve(&v);
        assert_eq!(a.catalog_tier, "on");
        assert_eq!(a.catalog_min_count, 5.0);
        assert_eq!(a.catalog_min_theta, 0.01);
        // No platform: raw advanced defaults untouched, catalog tier off (bit-identical to r3dev_17b).
        let a = resolve(&base);
        assert_eq!(a.lambda, "256");
        assert_eq!(a.candidates, "auto");
        assert_eq!(a.end_anchor, "legacy");
        assert_eq!(a.cell_jitter_alpha, 0.0);
        assert!(a.refine_ends);
        assert_eq!(a.catalog_tier, "off");
        assert_eq!(a.catalog_min_count, 2.0);
        assert_eq!(a.catalog_min_theta, 0.0);
    }
}
