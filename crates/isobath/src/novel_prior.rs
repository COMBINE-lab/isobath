//! Evidence-calibrated per-path prior for unannotated candidate paths (r2dev_12).
//!
//! Replaces the constant novel-λ penalty with a feature-informed log-odds ℓ_p that lowers the
//! selection cost and identification threshold of feature-favoured novel candidates and raises them
//! for feature-unfavoured ones. Features are computed in `solve-loci` at the point the candidate pool
//! is complete (after enumeration/column generation, before discrete support selection) from data
//! already in loci.jsonl (observation classes, graph, annotated paths) and the full-pool likelihood
//! matrix, so the emitted `solve.candidates.tsv` (training) and the served prior use identical
//! feature code (no train/serve skew). Column generation / pricing are unchanged.

use std::collections::HashMap;

use isobath_graph::{Path, PathNovelty, SegId, SpliceGraph};
use isobath_locus::{EndSeqMeta, JunctionSeqMeta};
use isobath_reads::ReadClass;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// The evidence-calibrated novel-prior model shipped inside the binary (r2dev_14). This is the exact
/// bytes of `cache/revision_r2/novel_prior/model.json` (scale=10, s=1), the r2dev_12-adopted model.
/// `--novel-prior` defaults to this embedded model; `--novel-prior none` disables it and a path loads
/// an external model instead.
pub const EMBEDDED_MODEL_JSON: &str = include_str!("novel_prior_model.json");

/// SHA256 of [`EMBEDDED_MODEL_JSON`] (the source file `novel_prior_model.json`). Verified against the
/// bytes in a unit test; recorded in the solve manifest when the embedded model is used.
pub const EMBEDDED_MODEL_SHA256: &str =
    "1e16e05467618e9c22844fa05d454f3e98305bc4fe8737b555cf76ff37f4e645";

/// The R4.1 36-feature pure-Rust GBDT platform-augmented novel-prior model (`--novel-prior embedded-r4`).
pub const EMBEDDED_R4_MODEL_JSON: &str = include_str!("novel_prior_r4_gbdt.json");
pub const EMBEDDED_R4_MODEL_SHA256: &str =
    "63db68ddc325338fe6600f56614f60f91b13089a463568a91c7b334916fd1687";

/// The R4.3 20-feature annotation-free, species-size-invariant, poly(A)-invariant pure-Rust GBDT
/// model for pure de novo assembly (`--novel-prior embedded-denovo`, `min_prob = 0.0`).
pub const EMBEDDED_DENOVO_MODEL_JSON: &str = include_str!("novel_prior_denovo_gbdt.json");
pub const EMBEDDED_DENOVO_MODEL_SHA256: &str =
    "d64730d94fe6c891a431f36180c9341ee45f9e060b01c5e7cde40d420f2cca91";

/// SHA256 of an arbitrary model text (used to record provenance of the served prior in the manifest).
pub fn model_sha256(text: &str) -> String {
    let mut h = Sha256::new();
    h.update(text.as_bytes());
    format!("{:x}", h.finalize())
}

/// Ordered, stable feature-name universe emitted to solve.candidates.tsv and understood by the model.
/// (`canon_all`/`canon_frac` from the separability study are intentionally omitted: they need the
/// genome, which solve-loci does not carry; see the ledger prespecification.)
pub const FEATURE_NAMES: &[&str] = &[
    "n_compatible", "n_unique", "frac_locus_reads", "full_chain_reads", "exact_chain_reads",
    "n_novel_junctions", "novel_ends", "n_nic", "n_nnc", "novel_splice", "min_jxn_support",
    "min_jxn_ratio", "sup5", "sup3", "polya_frac", "mad5", "mad3", "end5_annot", "end3_annot",
    "tx_length", "n_exons", "is_subchain", "is_superchain", "end_variant", "locus_depth",
    // R4 sequence-aware & phasing features (NaN when locus lacks --seq-meta; ignored by older models).
    "canon_all", "n_noncanon", "min_annot_jxn_dist", "max_annot_jxn_ratio",
    "genomic_a_frac_3p", "max_a_run_3p", "min_adj_jxn_phasing",
    // R4.1 platform-completeness & intron-chain subchain geometry (ignored by older models).
    "lib_p5_hat", "lib_p3_hat", "is_ic_subchain_pool", "ic_subchain_max_ext",
];

/// Feature values for one candidate path, plus the metadata columns of solve.candidates.tsv.
#[derive(Clone, Debug)]
pub struct CandidateFeatures {
    pub is_annotated: bool,
    pub is_multiexon: bool,
    /// Feature values in the order of [`FEATURE_NAMES`]. NaN encodes "undefined" (median-imputed by
    /// the model at serve time; emitted as NaN to the TSV so training imputes identically).
    pub values: Vec<f64>,
}

impl CandidateFeatures {
    pub fn get(&self, name: &str) -> Option<f64> {
        FEATURE_NAMES.iter().position(|&f| f == name).map(|i| self.values[i])
    }
}

/// Optional depth-aware scaling of the cost clip's upper bound.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DepthAware {
    /// Reference locus depth (reads); no scaling at or below it.
    pub ref_depth: f64,
    /// c_max_eff = c_max * (1 + beta * max(0, ln(locus_depth / ref_depth))).
    pub beta: f64,
}

/// Compact flat-array decision tree for pure-Rust GBDT novel-prior scoring.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GbdtTree {
    /// Feature index into `NovelPriorModel::features` (`-1` marks a leaf node).
    pub feature: Vec<i16>,
    /// Split threshold (`x <= threshold` goes left).
    pub threshold: Vec<f64>,
    pub left: Vec<u16>,
    pub right: Vec<u16>,
    /// Routing for NaN feature values.
    pub default_left: Vec<bool>,
    /// Leaf value (only used when `feature[node] < 0`).
    pub value: Vec<f64>,
}

impl GbdtTree {
    pub fn eval(&self, x: &[f64]) -> f64 {
        let mut idx = 0usize;
        while idx < self.feature.len() {
            let f = self.feature[idx];
            if f < 0 {
                return self.value[idx];
            }
            let v = x[f as usize];
            let go_left = if v.is_nan() { self.default_left[idx] } else { v <= self.threshold[idx] };
            idx = if go_left { self.left[idx] as usize } else { self.right[idx] as usize };
        }
        0.0
    }
}

/// Pure-Rust gradient-boosted decision tree ensemble in log-odds space.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GbdtModel {
    pub base_score: f64,
    #[serde(default = "default_one")]
    pub scale: f64,
    /// Optional probability floor for multi-exon novel candidates: when > 0 and sigmoid(raw_lo) < min_prob,
    /// log_odds returns -1e5 so high-depth loci cannot override a confident GBDT rejection.
    #[serde(default)]
    pub min_prob: f64,
    pub trees: Vec<GbdtTree>,
}

fn default_one() -> f64 { 1.0 }

/// A per-path prior (linear logistic or pure-Rust GBDT). For logistic models, coefficients are in
/// standardized space: `x_j -> (x_j - mean_j) / std_j`, NaN imputed to 0, then
/// `ℓ = clip(intercept + Σ coef_j·z_j, logodds_lo, logodds_hi)`. When `gbdt` is present, trees
/// evaluate raw features (routing NaN via `default_left`) and return `clip(scale*(base_score + Σ tree), lo, hi)`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NovelPriorModel {
    pub features: Vec<String>,
    #[serde(default)]
    pub mean: Vec<f64>,
    #[serde(default)]
    pub std: Vec<f64>,
    #[serde(default)]
    pub coef: Vec<f64>,
    #[serde(default)]
    pub intercept: f64,
    pub logodds_lo: f64,
    pub logodds_hi: f64,
    /// Cost clip [c_min, c_max]; c_min must be >= 1 nat (never a free path).
    pub c_min: f64,
    pub c_max: f64,
    #[serde(default)]
    pub depth_aware: Option<DepthAware>,
    #[serde(default)]
    pub gbdt: Option<GbdtModel>,
    /// Precomputed index of each model feature into [`FEATURE_NAMES`] for O(1) lookup.
    #[serde(skip)]
    feature_indices: Vec<usize>,
}

impl NovelPriorModel {
    /// Parse and validate a model from JSON text (train/serve identical to a file model).
    pub fn parse(text: &str) -> anyhow::Result<Self> {
        let mut m: NovelPriorModel = serde_json::from_str(text)
            .map_err(|e| anyhow::anyhow!("parsing --novel-prior model: {e}"))?;
        if let Some(g) = &m.gbdt {
            for (ti, t) in g.trees.iter().enumerate() {
                let n = t.feature.len();
                anyhow::ensure!(n > 0 && t.threshold.len() == n && t.left.len() == n && t.right.len() == n && t.default_left.len() == n && t.value.len() == n,
                    "--novel-prior gbdt tree {ti}: inconsistent node array lengths");
                for (ni, &f) in t.feature.iter().enumerate() {
                    if f >= 0 {
                        anyhow::ensure!((f as usize) < m.features.len(), "--novel-prior gbdt tree {ti} node {ni}: feature index out of bounds");
                        anyhow::ensure!((t.left[ni] as usize) < n && (t.right[ni] as usize) < n, "--novel-prior gbdt tree {ti} node {ni}: child index out of bounds");
                    }
                }
            }
        } else {
            anyhow::ensure!(m.features.len() == m.mean.len() && m.features.len() == m.std.len() && m.features.len() == m.coef.len(),
                "--novel-prior model: features/mean/std/coef length mismatch");
        }
        anyhow::ensure!(m.c_min >= 1.0, "--novel-prior model: c_min must be >= 1 nat (never a free path)");
        anyhow::ensure!(m.c_max >= m.c_min, "--novel-prior model: c_max must be >= c_min");
        anyhow::ensure!(m.logodds_hi >= m.logodds_lo, "--novel-prior model: logodds_hi must be >= logodds_lo");
        m.feature_indices.clear();
        m.feature_indices.reserve(m.features.len());
        for f in &m.features {
            let Some(pos) = FEATURE_NAMES.iter().position(|&name| name == f.as_str()) else {
                anyhow::bail!("--novel-prior model: unknown feature {f}");
            };
            m.feature_indices.push(pos);
        }
        Ok(m)
    }

    pub fn load(path: &std::path::Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| anyhow::anyhow!("reading --novel-prior {}: {e}", path.display()))?;
        Self::parse(&text).map_err(|e| anyhow::anyhow!("--novel-prior {}: {e}", path.display()))
    }

    /// The model compiled into the binary ([`EMBEDDED_MODEL_JSON`]).
    pub fn embedded() -> anyhow::Result<Self> {
        Self::parse(EMBEDDED_MODEL_JSON).map_err(|e| anyhow::anyhow!("--novel-prior embedded model: {e}"))
    }

    /// The R4 36-feature pure-Rust GBDT model compiled into the binary ([`EMBEDDED_R4_MODEL_JSON`]).
    pub fn embedded_r4() -> anyhow::Result<Self> {
        Self::parse(EMBEDDED_R4_MODEL_JSON).map_err(|e| anyhow::anyhow!("--novel-prior embedded-r4 model: {e}"))
    }

    /// The R4.3 20-feature annotation-free de novo GBDT model compiled into the binary ([`EMBEDDED_DENOVO_MODEL_JSON`]).
    pub fn embedded_denovo() -> anyhow::Result<Self> {
        Self::parse(EMBEDDED_DENOVO_MODEL_JSON).map_err(|e| anyhow::anyhow!("--novel-prior embedded-denovo model: {e}"))
    }

    /// Construct a validated GBDT [`NovelPriorModel`] directly from a trained [`GbdtModel`].
    pub fn from_gbdt(
        features: Vec<String>,
        gbdt: GbdtModel,
        logodds_lo: f64,
        logodds_hi: f64,
        c_min: f64,
        c_max: f64,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(c_min >= 1.0, "c_min must be >= 1 nat");
        anyhow::ensure!(c_max >= c_min, "c_max must be >= c_min");
        anyhow::ensure!(logodds_hi >= logodds_lo, "logodds_hi must be >= logodds_lo");
        let mut feature_indices = Vec::with_capacity(features.len());
        for f in &features {
            let Some(pos) = FEATURE_NAMES.iter().position(|&name| name == f.as_str()) else {
                anyhow::bail!("unknown feature {f}");
            };
            feature_indices.push(pos);
        }
        Ok(Self {
            features,
            mean: Vec::new(),
            std: Vec::new(),
            coef: Vec::new(),
            intercept: 0.0,
            logodds_lo,
            logodds_hi,
            c_min,
            c_max,
            depth_aware: None,
            gbdt: Some(gbdt),
            feature_indices,
        })
    }

    /// Raw GBDT log-odds before scaling, clipping, or `min_prob` gating.
    fn gbdt_raw_log_odds(&self, feat: &CandidateFeatures) -> Option<f64> {
        let g = self.gbdt.as_ref()?;
        let mut x_stack = [f64::NAN; 64];
        let raw_lo = if self.feature_indices.len() == self.features.len() && self.features.len() <= x_stack.len() {
            for (j, &idx) in self.feature_indices.iter().enumerate() {
                x_stack[j] = feat.values.get(idx).copied().unwrap_or(f64::NAN);
            }
            let x = &x_stack[..self.features.len()];
            let mut acc = g.base_score;
            for t in &g.trees { acc += t.eval(x); }
            acc
        } else {
            let mut acc = g.base_score;
            let xv: Vec<f64> = self.features.iter().map(|name| feat.get(name).unwrap_or(f64::NAN)).collect();
            for t in &g.trees { acc += t.eval(&xv); }
            acc
        };
        Some(raw_lo)
    }

    /// Raw GBDT posterior probability `sigmoid(raw_lo)` before `min_prob` gating.
    pub fn raw_prob(&self, feat: &CandidateFeatures) -> Option<f64> {
        self.gbdt_raw_log_odds(feat).map(|z| 1.0 / (1.0 + (-z).exp()))
    }

    /// Bayesian model average of a guided prior (weight `1 - pi_u`) and an annotation-free
    /// de novo prior (weight `pi_u`) in probability space:
    /// `p = (1 - pi_u) * p_guided + pi_u * p_denovo`, mapped back to scaled log-odds with
    /// interpolated scale, clipping bounds, and multi-exon probability floor.
    pub fn blend_log_odds(guided: &Self, denovo: &Self, feat: &CandidateFeatures, pi_u: f64) -> f64 {
        let w_dn = pi_u.clamp(0.0, 1.0);
        let w_g = 1.0 - w_dn;
        let (Some(p_g), Some(p_dn)) = (guided.raw_prob(feat), denovo.raw_prob(feat)) else {
            return w_g * guided.log_odds(feat) + w_dn * denovo.log_odds(feat);
        };
        let p = (w_g * p_g + w_dn * p_dn).clamp(1e-9, 1.0 - 1e-9);
        let min_p = w_g * guided.gbdt.as_ref().map_or(0.0, |g| g.min_prob)
            + w_dn * denovo.gbdt.as_ref().map_or(0.0, |g| g.min_prob);
        if feat.is_multiexon && min_p > 0.0 && p < min_p {
            return -1e5;
        }
        let scale = w_g * guided.gbdt.as_ref().map_or(16.0, |g| g.scale)
            + w_dn * denovo.gbdt.as_ref().map_or(16.0, |g| g.scale);
        let lo = w_g * guided.logodds_lo + w_dn * denovo.logodds_lo;
        let hi = w_g * guided.logodds_hi + w_dn * denovo.logodds_hi;
        let raw_lo = (p / (1.0 - p)).ln();
        (raw_lo * scale).clamp(lo, hi)
    }

    /// Log-odds ℓ_p for one candidate (evaluated only on unannotated candidates by the caller).
    pub fn log_odds(&self, feat: &CandidateFeatures) -> f64 {
        if let Some(g) = &self.gbdt {
            let raw_lo = self.gbdt_raw_log_odds(feat).unwrap();
            if feat.is_multiexon && g.min_prob > 0.0 {
                let prob = 1.0 / (1.0 + (-raw_lo).exp());
                if prob < g.min_prob {
                    return -1e5;
                }
            }
            return (raw_lo * g.scale).clamp(self.logodds_lo, self.logodds_hi);
        }
        let mut acc = self.intercept;
        if self.feature_indices.len() == self.features.len() {
            for (j, &idx) in self.feature_indices.iter().enumerate() {
                let raw = feat.values.get(idx).copied().unwrap_or(f64::NAN);
                let std = if self.std[j].abs() < 1e-12 { 1.0 } else { self.std[j] };
                let z = if raw.is_finite() { (raw - self.mean[j]) / std } else { 0.0 };
                acc += self.coef[j] * z;
            }
        } else {
            for j in 0..self.features.len() {
                let raw = feat.get(&self.features[j]).unwrap_or(f64::NAN);
                let std = if self.std[j].abs() < 1e-12 { 1.0 } else { self.std[j] };
                let z = if raw.is_finite() { (raw - self.mean[j]) / std } else { 0.0 };
                acc += self.coef[j] * z;
            }
        }
        acc.clamp(self.logodds_lo, self.logodds_hi)
    }

    /// Effective upper cost bound at a given locus depth (depth-aware scaling if configured).
    pub fn c_max_at(&self, locus_depth: f64) -> f64 {
        match &self.depth_aware {
            Some(d) if d.ref_depth > 0.0 && locus_depth > d.ref_depth => {
                self.c_max * (1.0 + d.beta * (locus_depth / d.ref_depth).ln().max(0.0))
            }
            _ => self.c_max,
        }
    }

    /// Selection cost for an unannotated path: c_p = clip(c_base - ℓ_p, c_min, c_max_eff).
    pub fn cost(&self, c_base: f64, ell: f64, locus_depth: f64) -> f64 {
        (c_base - ell).clamp(self.c_min, self.c_max_at(locus_depth))
    }
}

/// Compute per-candidate features for every path in `paths`. `seg_start`/`seg_end` are indexed by
/// SegId as usize; `unique_full` is `lik.unique_counts` over the full pool; `compat` is
/// `lik.compatible_counts`. `annotated` marks paths identical to an annotated transcript.
#[allow(clippy::too_many_arguments)]
pub fn compute_locus_features(
    graph: &SpliceGraph,
    classes: &[ReadClass],
    paths: &[Path],
    novelty: &[PathNovelty],
    annotated: &[bool],
    compat: &[f64],
    unique_full: &[f64],
    seg_start: &HashMap<SegId, i64>,
    seg_end: &HashMap<SegId, i64>,
    seg_lens: &[f64],
    annotated_paths: &[(String, Path)],
    strand: char,
    jmeta: Option<&[JunctionSeqMeta]>,
    emeta: Option<&[EndSeqMeta]>,
    phased: Option<&[isobath_locus::PhasedJunctionPair]>,
    lib_completeness: Option<&dyn Fn(f64) -> (f64, f64)>,
) -> Vec<CandidateFeatures> {
    let forward = strand != '-';
    let locus_depth: f64 = classes.iter().map(|c| c.count).sum();
    let jmeta_map: HashMap<(SegId, SegId), &JunctionSeqMeta> = jmeta
        .map(|v| v.iter().map(|m| ((m.from, m.to), m)).collect())
        .unwrap_or_default();
    let emeta_map: HashMap<SegId, &EndSeqMeta> = emeta
        .map(|v| v.iter().map(|m| (m.seg, m)).collect())
        .unwrap_or_default();
    type PhasedKey = (SegId, SegId, SegId, SegId);
    let phased_map: HashMap<PhasedKey, (u32, bool)> = phased
        .map(|v| v.iter().map(|&(u1, v1, u2, v2, c, a)| ((u1, v1, u2, v2), (c, a))).collect())
        .unwrap_or_default();

    // Junction (u,v) edges and their genomic boundary coords; junction read support in one class pass.
    // A pair (a,b) consecutive in a chain is a junction iff the graph edge is Junction (not adjacent).
    let is_junction = |u: SegId, v: SegId| matches!(graph.edge_kind(u, v), Some(isobath_graph::EdgeKind::Junction { .. }));
    let mut jxn_support: HashMap<(SegId, SegId), f64> = HashMap::new();
    for c in classes {
        for w in c.chain.windows(2) {
            if is_junction(w[0], w[1]) {
                *jxn_support.entry((w[0], w[1])).or_insert(0.0) += c.count;
            }
        }
    }
    // Annotated boundary-coord sets + best annotated support at each boundary coord (for NIC/NNC and
    // min_jxn_ratio). Annotated junctions = Junction edges with annotated=true (as flagged in the
    // graph from annotated transcripts).
    let boundary = |u: SegId, v: SegId| -> (i64, i64) {
        // Intron boundary coords, genomic-low then genomic-high (segments increase genomically).
        (seg_end[&u], seg_start[&v])
    };
    let mut ann_lo: std::collections::HashSet<i64> = Default::default();
    let mut ann_hi: std::collections::HashSet<i64> = Default::default();
    let mut coord_best: HashMap<i64, f64> = HashMap::new();
    // Iterate annotated paths to enumerate annotated junctions (their edges carry annotated=true).
    for (_, ap) in annotated_paths {
        for w in ap.0.windows(2) {
            if is_junction(w[0], w[1]) {
                let (lo, hi) = boundary(w[0], w[1]);
                ann_lo.insert(lo);
                ann_hi.insert(hi);
                let s = jxn_support.get(&(w[0], w[1])).copied().unwrap_or(0.0);
                let e = coord_best.entry(lo).or_insert(0.0);
                if s > *e { *e = s; }
                let e = coord_best.entry(hi).or_insert(0.0);
                if s > *e { *e = s; }
            }
        }
    }

    // 5'/3' genomic end coord of a path (transcript orientation).
    let path_ends = |p: &Path| -> (i64, i64) {
        let (s0, e0) = (seg_start[&p.first()], seg_end[&p.first()]);
        let (sl, el) = (seg_start[&p.last()], seg_end[&p.last()]);
        let _ = (e0, sl);
        if forward { (s0, el) } else { (el, s0) } // (5', 3')
    };
    // 5'/3' genomic end coord of a class (transcript orientation), or None when unavailable.
    let class_ends = |c: &ReadClass| -> Option<(i64, i64)> {
        if c.gstart_q == 0 && c.gend_q == 0 {
            return None;
        }
        Some(if forward { (c.gstart_q, c.gend_q) } else { (c.gend_q, c.gstart_q) })
    };

    let weighted_mad = |vals: &[(f64, f64)]| -> f64 {
        // vals = (coord, weight). Median then median-abs-dev, weighted by rounding to unit weights is
        // overkill; use the count-weighted median and count-weighted median of |x - med|.
        let total: f64 = vals.iter().map(|(_, w)| w).sum();
        if vals.len() < 2 || total < 2.0 {
            return f64::NAN;
        }
        let wmed = |mut v: Vec<(f64, f64)>| -> f64 {
            v.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            let tot: f64 = v.iter().map(|(_, w)| w).sum();
            let mut acc = 0.0;
            for (x, w) in &v {
                acc += w;
                if acc >= tot / 2.0 {
                    return *x;
                }
            }
            v.last().map(|(x, _)| *x).unwrap_or(f64::NAN)
        };
        let med = wmed(vals.to_vec());
        let dev: Vec<(f64, f64)> = vals.iter().map(|(x, w)| ((x - med).abs(), *w)).collect();
        wmed(dev)
    };

    // Exact single-pass indexing of classes -> matching paths (replacing O(|paths|*|classes|) find_subslice).
    // A path `p` matches `find_subslice(&c.chain, &p.0)` iff `p.0` equals some contiguous subslice
    // `c.chain[i..=j]` where `c.chain[i]` is the first segment of some path and `c.chain[j]` is the
    // last segment of some path. Each path's accumulated stats match the per-path class scan exactly.
    let mut path_starts: rustc_hash::FxHashSet<SegId> = Default::default();
    let mut path_ends_set: rustc_hash::FxHashSet<SegId> = Default::default();
    let mut path_lookup: rustc_hash::FxHashMap<&[SegId], Vec<usize>> = Default::default();
    let mut p5_arr: Vec<i64> = Vec::with_capacity(paths.len());
    let mut p3_arr: Vec<i64> = Vec::with_capacity(paths.len());
    for (pi, p) in paths.iter().enumerate() {
        let (p5, p3) = path_ends(p);
        p5_arr.push(p5);
        p3_arr.push(p3);
        if !p.0.is_empty() {
            path_starts.insert(p.first());
            path_ends_set.insert(p.last());
            path_lookup.entry(p.0.as_slice()).or_default().push(pi);
        }
    }
    let mut full_chain_arr = vec![0.0f64; paths.len()];
    let mut exact_chain_arr = vec![0.0f64; paths.len()];
    let mut sup5_arr = vec![0.0f64; paths.len()];
    let mut sup3_arr = vec![0.0f64; paths.len()];
    let mut near3_arr = vec![0.0f64; paths.len()];
    let mut near3_polya_arr = vec![0.0f64; paths.len()];
    let mut coords5_arr: Vec<Vec<(f64, f64)>> = vec![Vec::new(); paths.len()];
    let mut coords3_arr: Vec<Vec<(f64, f64)>> = vec![Vec::new(); paths.len()];
    let mut start_pos: Vec<usize> = Vec::new();
    let mut end_pos: Vec<usize> = Vec::new();
    for c in classes {
        start_pos.clear();
        end_pos.clear();
        for (idx, &s) in c.chain.iter().enumerate() {
            if path_starts.contains(&s) { start_pos.push(idx); }
            if path_ends_set.contains(&s) { end_pos.push(idx); }
        }
        if start_pos.is_empty() || end_pos.is_empty() { continue; }
        let ce = class_ends(c);
        for &i in &start_pos {
            for &j in &end_pos {
                if j < i { continue; }
                let sub = &c.chain[i..=j];
                let Some(pis) = path_lookup.get(sub) else { continue };
                let is_exact = i == 0 && j + 1 == c.chain.len();
                for &pi in pis {
                    full_chain_arr[pi] += c.count;
                    if is_exact { exact_chain_arr[pi] += c.count; }
                    if let Some((c5, c3)) = ce {
                        if (c5 - p5_arr[pi]).abs() <= 20 { sup5_arr[pi] += c.count; }
                        let is_near3 = (c3 - p3_arr[pi]).abs() <= 20;
                        if is_near3 {
                            sup3_arr[pi] += c.count;
                            near3_arr[pi] += c.count;
                            if c.polya { near3_polya_arr[pi] += c.count; }
                        }
                        coords5_arr[pi].push((c5 as f64, c.count));
                        coords3_arr[pi].push((c3 as f64, c.count));
                    }
                }
            }
        }
    }

    // Precompute intron chains and merged exons for multi-exon paths, plus an inverted index
    // from intron (donor, acceptor) -> container candidate indices (annotated or compat >= 2)
    // so `is_ic_subchain_pool` and `ic_subchain_max_ext` run in near-linear time.
    let mut path_ics: Vec<Vec<(i64, i64)>> = Vec::with_capacity(paths.len());
    let mut path_exons: Vec<Vec<(i64, i64)>> = Vec::with_capacity(paths.len());
    let mut containers_by_intron: rustc_hash::FxHashMap<(i64, i64), Vec<usize>> = Default::default();
    for (pi, p) in paths.iter().enumerate() {
        let mut exs: Vec<(i64, i64)> = Vec::new();
        for &s in &p.0 {
            let (st, en) = (seg_start[&s], seg_end[&s]);
            if let Some(last) = exs.last_mut() {
                if last.1 == st {
                    last.1 = en;
                    continue;
                }
            }
            exs.push((st, en));
        }
        let ics: Vec<(i64, i64)> = exs.windows(2).map(|w| (w[0].1, w[1].0)).collect();
        if ics.len() >= 2 && (annotated[pi] || compat[pi] >= 2.0) {
            for &intr in &ics {
                containers_by_intron.entry(intr).or_default().push(pi);
            }
        }
        path_ics.push(ics);
        path_exons.push(exs);
    }

    let mut out = Vec::with_capacity(paths.len());
    for (pi, p) in paths.iter().enumerate() {
        let is_ann = annotated[pi];
        let nov = &novelty[pi];
        let n_junctions = p.0.windows(2).filter(|w| is_junction(w[0], w[1])).count();
        let is_multiexon = n_junctions > 0;
        let tx_length: f64 = p.0.iter().map(|&s| seg_lens[s as usize]).sum();

        // Novel junctions of this path with their boundary coords and support.
        let mut min_jxn_support = f64::INFINITY;
        let mut min_jxn_ratio = f64::INFINITY;
        let mut n_nic = 0.0;
        let mut n_nnc = 0.0;
        for w in p.0.windows(2) {
            let (u, v) = (w[0], w[1]);
            if let Some(isobath_graph::EdgeKind::Junction { annotated: false }) = graph.edge_kind(u, v) {
                let (lo, hi) = boundary(u, v);
                let js = jxn_support.get(&(u, v)).copied().unwrap_or(0.0);
                if js < min_jxn_support { min_jxn_support = js; }
                if ann_lo.contains(&lo) && ann_hi.contains(&hi) { n_nic += 1.0; } else { n_nnc += 1.0; }
                let best = coord_best.get(&lo).copied().unwrap_or(0.0).max(coord_best.get(&hi).copied().unwrap_or(0.0));
                if best > 0.0 {
                    let r = js / best;
                    if r < min_jxn_ratio { min_jxn_ratio = r; }
                }
            }
        }
        let n_novel_junctions = nov.novel_junctions as f64;
        if !min_jxn_support.is_finite() { min_jxn_support = f64::NAN; }
        if !min_jxn_ratio.is_finite() { min_jxn_ratio = f64::NAN; }

        let full_chain = full_chain_arr[pi];
        let exact_chain = exact_chain_arr[pi];
        let sup5 = sup5_arr[pi];
        let sup3 = sup3_arr[pi];
        let near3 = near3_arr[pi];
        let near3_polya = near3_polya_arr[pi];
        let polya_frac = if near3 > 0.0 { near3_polya / near3 } else { 0.0 };
        let mad5 = weighted_mad(&coords5_arr[pi]);
        let mad3 = weighted_mad(&coords3_arr[pi]);

        // Structural relations to annotated chains.
        let mut is_sub = 0.0;
        let mut is_super = 0.0;
        for (_, ap) in annotated_paths {
            if ap.0.len() > p.0.len() && isobath_graph::find_subslice(&ap.0, &p.0).is_some() {
                is_sub = 1.0;
            }
            if !ap.0.is_empty() && ap.0.len() < p.0.len() && isobath_graph::find_subslice(&p.0, &ap.0).is_some() {
                is_super = 1.0;
            }
        }
        let end_variant = if is_sub > 0.0 && n_novel_junctions == 0.0 { 1.0 } else { 0.0 };

        let end5_annot = graph.sources.get(&graph.node(p.first())).map(|e| e.annotated).unwrap_or(false);
        let end3_annot = graph.sinks.get(&graph.node(p.last())).map(|e| e.annotated).unwrap_or(false);

        let n_compatible = compat[pi];
        let frac_locus = if locus_depth > 0.0 { n_compatible / locus_depth } else { f64::NAN };

        // R4 sequence-aware & phasing features (NaN when locus lacks --seq-meta).
        let mut canon_all = f64::NAN;
        let mut n_noncanon = f64::NAN;
        let mut min_annot_jxn_dist = f64::NAN;
        let mut max_annot_jxn_ratio = f64::NAN;
        if jmeta.is_some() && n_junctions > 0 {
            let mut nonc = 0.0;
            let mut known_any = false;
            let mut best_dist = f64::INFINITY;
            let mut worst_ratio = -1.0f64;
            for w in p.0.windows(2) {
                if let Some(isobath_graph::EdgeKind::Junction { annotated: is_ann }) = graph.edge_kind(w[0], w[1]) {
                    if let Some(m) = jmeta_map.get(&(w[0], w[1])) {
                        if m.motif <= 3 {
                            known_any = true;
                            if m.motif == 3 { nonc += 1.0; }
                        }
                        if !is_ann && m.nearest_annot_dist < u16::MAX {
                            let d = m.nearest_annot_dist as f64;
                            if d < best_dist { best_dist = d; }
                            let r = m.nearest_annot_ratio as f64;
                            if r > worst_ratio { worst_ratio = r; }
                        }
                    }
                }
            }
            if known_any {
                n_noncanon = nonc;
                canon_all = if nonc == 0.0 { 1.0 } else { 0.0 };
            }
            if best_dist.is_finite() { min_annot_jxn_dist = best_dist; }
            if worst_ratio >= 0.0 { max_annot_jxn_ratio = worst_ratio; }
        }
        let (genomic_a_frac_3p, max_a_run_3p) = if let Some(em) = emeta_map.get(&p.last()) {
            (em.downstream_a_frac as f64, em.max_a_run as f64)
        } else {
            (f64::NAN, f64::NAN)
        };
        let min_adj_jxn_phasing = if phased.is_some() && n_junctions >= 2 {
            let jxns: Vec<(SegId, SegId)> = p.0.windows(2).filter(|w| is_junction(w[0], w[1])).map(|w| (w[0], w[1])).collect();
            let mut min_p = f64::INFINITY;
            for pw in jxns.windows(2) {
                let sup = phased_map.get(&(pw[0].0, pw[0].1, pw[1].0, pw[1].1)).map(|&(c, a)| c as f64 + if a { 1.0 } else { 0.0 }).unwrap_or(0.0);
                if sup < min_p { min_p = sup; }
            }
            if min_p.is_finite() { min_p } else { f64::NAN }
        } else {
            f64::NAN
        };

        let (lib_p5_hat, lib_p3_hat) = match lib_completeness {
            Some(f) => f(tx_length),
            None => (f64::NAN, f64::NAN),
        };
        let (is_ic_subchain_pool, ic_subchain_max_ext) = if !path_ics[pi].is_empty() {
            let pic = &path_ics[pi];
            let pex = &path_exons[pi];
            let mut best_ext: Option<i64> = None;
            if let Some(cands_q) = containers_by_intron.get(&pic[0]) {
                for &qi in cands_q {
                    if qi == pi { continue; }
                    let qic = &path_ics[qi];
                    if qic.len() <= pic.len() { continue; }
                    if let Some(idx) = qic.windows(pic.len()).position(|w| w == pic.as_slice()) {
                        let qex = &path_exons[qi];
                        let mut mext = i64::MIN;
                        if idx > 0 {
                            mext = mext.max(qex[idx].0 - pex[0].0);
                        }
                        if idx + pic.len() < qic.len() {
                            mext = mext.max(pex.last().unwrap().1 - qex[idx + pic.len()].1);
                        }
                        if mext > i64::MIN {
                            best_ext = Some(best_ext.map_or(mext, |b| b.min(mext)));
                        }
                    }
                }
            }
            match best_ext {
                Some(v) => (1.0, v as f64),
                None => (0.0, f64::NAN),
            }
        } else {
            (0.0, f64::NAN)
        };

        // Assemble in FEATURE_NAMES order.
        let values = vec![
            n_compatible,
            unique_full[pi],
            frac_locus,
            full_chain,
            exact_chain,
            n_novel_junctions,
            nov.novel_ends as f64,
            n_nic,
            n_nnc,
            if n_nnc > 0.0 { 1.0 } else { 0.0 },
            min_jxn_support,
            min_jxn_ratio,
            sup5,
            sup3,
            polya_frac,
            mad5,
            mad3,
            if end5_annot { 1.0 } else { 0.0 },
            if end3_annot { 1.0 } else { 0.0 },
            tx_length,
            (n_junctions + 1) as f64,
            is_sub,
            is_super,
            end_variant,
            locus_depth,
            canon_all,
            n_noncanon,
            min_annot_jxn_dist,
            max_annot_jxn_ratio,
            genomic_a_frac_3p,
            max_a_run_3p,
            min_adj_jxn_phasing,
            lib_p5_hat,
            lib_p3_hat,
            is_ic_subchain_pool,
            ic_subchain_max_ext,
        ];
        debug_assert_eq!(values.len(), FEATURE_NAMES.len());
        out.push(CandidateFeatures { is_annotated: is_ann, is_multiexon, values });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(id: SegId, start: i64, end: i64) -> isobath_graph::Segment {
        isobath_graph::Segment { id, start, end }
    }

    /// Fixture: three exon segments 0,1,2 at [0,100),[200,300),[400,500). Annotated transcript is the
    /// two-exon [0,1] chain (junction 100->200 annotated); the candidate under test is the novel
    /// three-exon [0,1,2] super-chain with a novel junction 300->400 and novel 3' end.
    type TestFixture = (
        SpliceGraph,
        Vec<ReadClass>,
        Vec<Path>,
        Vec<PathNovelty>,
        Vec<bool>,
        std::collections::HashMap<SegId, i64>,
        std::collections::HashMap<SegId, i64>,
        Vec<f64>,
        Vec<(String, Path)>,
    );

    fn fixture() -> TestFixture {
        let mut g = SpliceGraph::new(vec![seg(0, 0, 100), seg(1, 200, 300), seg(2, 400, 500)]);
        // Annotated 2-exon transcript 0-1.
        g.add_transcript(&Path(vec![0, 1]), true);
        // Novel 3-exon transcript 0-1-2 (novel junction 1->2 and novel sink at 2).
        g.add_transcript(&Path(vec![0, 1, 2]), false);
        let mkclass = |chain: Vec<SegId>, count: f64, polya: bool, gs: i64, ge: i64| ReadClass {
            chain, polya, count, gstart_q: gs, gend_q: ge, n_reads: count as u32,
            alts: vec![], err_alts: vec![], junction_error: 0.0, at_start: true, at_end: true,
            start_off: 0, end_off: 0, termini: vec![],
        };
        let classes = vec![
            // 5 reads exactly the novel 3-exon chain, ending at 500 (3' end), 5' at 0.
            mkclass(vec![0, 1, 2], 5.0, true, 0, 500),
            // 3 reads the annotated 2-exon chain only.
            mkclass(vec![0, 1], 3.0, false, 0, 300),
        ];
        let paths = vec![Path(vec![0, 1]), Path(vec![0, 1, 2])];
        let novelty: Vec<PathNovelty> = paths.iter().map(|p| {
            let mut n = g.path_novelty(p);
            n.annotated_transcript = *p == Path(vec![0, 1]);
            n
        }).collect();
        let annotated = vec![true, false];
        let mut seg_start = std::collections::HashMap::new();
        let mut seg_end = std::collections::HashMap::new();
        for (id, s, e) in [(0u32, 0i64, 100i64), (1, 200, 300), (2, 400, 500)] {
            seg_start.insert(id, s);
            seg_end.insert(id, e);
        }
        let seg_lens = vec![100.0, 100.0, 100.0];
        let annotated_paths = vec![("t_ann".to_string(), Path(vec![0, 1]))];
        (g, classes, paths, novelty, annotated, seg_start, seg_end, seg_lens, annotated_paths)
    }

    #[test]
    fn feature_values_match_hand_computation() {
        let (g, classes, paths, novelty, annotated, seg_start, seg_end, seg_lens, ann_paths) = fixture();
        // Hand-set compatible/unique counts (isolates the feature function from likelihood build):
        // path [0,1] compatible with the 3 two-exon reads; path [0,1,2] with the 5 three-exon reads.
        let compat = vec![3.0, 5.0];
        let unique_full = vec![3.0, 5.0];
        let feats = compute_locus_features(&g, &classes, &paths, &novelty, &annotated, &compat,
            &unique_full, &seg_start, &seg_end, &seg_lens, &ann_paths, '+', None, None, None, None);
        // Candidate 1 = the novel 3-exon path.
        let f = &feats[1];
        assert!(!f.is_annotated);
        assert!(f.is_multiexon);
        // full_chain_reads: only the 3-exon class (5) contains [0,1,2]; = 5.
        assert_eq!(f.get("full_chain_reads").unwrap(), 5.0);
        assert_eq!(f.get("exact_chain_reads").unwrap(), 5.0);
        // n_compatible: reads compatible with the 3-exon path under L2 = the 5 exact reads.
        assert_eq!(f.get("n_compatible").unwrap(), 5.0);
        // 1 novel junction (1->2), novel end at 3' (sink of seg 2 not annotated).
        assert_eq!(f.get("n_novel_junctions").unwrap(), 1.0);
        assert_eq!(f.get("novel_ends").unwrap(), 1.0);
        // super-chain of the annotated 2-exon chain.
        assert_eq!(f.get("is_superchain").unwrap(), 1.0);
        assert_eq!(f.get("is_subchain").unwrap(), 0.0);
        // n_exons = 3, tx_length = 300.
        assert_eq!(f.get("n_exons").unwrap(), 3.0);
        assert_eq!(f.get("tx_length").unwrap(), 300.0);
        // sup5: 3-exon class 5' coord 0 == path 5' 0 -> 5.
        assert_eq!(f.get("sup5").unwrap(), 5.0);
        // sup3: 3-exon class 3' coord 500 == path 3' 500 -> 5.
        assert_eq!(f.get("sup3").unwrap(), 5.0);
        // polya_frac: near-3' reads all poly(A) -> 1.0.
        assert_eq!(f.get("polya_frac").unwrap(), 1.0);
        // locus_depth = 8.
        assert_eq!(f.get("locus_depth").unwrap(), 8.0);
        // junction 1->2 novel; boundary coords lo=300 (seg1.end), hi=400 (seg2.start). Not annotated
        // donor/acceptor -> NNC.
        assert_eq!(f.get("n_nnc").unwrap(), 1.0);
        assert_eq!(f.get("n_nic").unwrap(), 0.0);
        assert_eq!(f.get("novel_splice").unwrap(), 1.0);
        // min_jxn_support: novel junction 1->2 carried by the 5-read class = 5.
        assert_eq!(f.get("min_jxn_support").unwrap(), 5.0);
    }

    #[test]
    fn cost_mapping_and_clipping() {
        let model = NovelPriorModel {
            features: vec!["n_unique".into()],
            mean: vec![0.0], std: vec![1.0], coef: vec![1.0], intercept: 0.0,
            logodds_lo: -10.0, logodds_hi: 10.0, c_min: 1.0, c_max: 8.0, depth_aware: None, gbdt: None, feature_indices: vec![],
        };
        // c_base = 5, ell = 2 -> c = 3.
        assert!((model.cost(5.0, 2.0, 100.0) - 3.0).abs() < 1e-12);
        // ell hugely positive -> clipped to c_min = 1 (never free).
        assert!((model.cost(5.0, 100.0, 100.0) - 1.0).abs() < 1e-12);
        // ell hugely negative -> clipped to c_max = 8.
        assert!((model.cost(5.0, -100.0, 100.0) - 8.0).abs() < 1e-12);
    }

    #[test]
    fn logodds_clipping_and_imputation() {
        let model = NovelPriorModel {
            features: vec!["n_unique".into(), "sup5".into()],
            mean: vec![10.0, 5.0], std: vec![2.0, 1.0], coef: vec![1.0, -1.0], intercept: 0.5,
            logodds_lo: -3.0, logodds_hi: 3.0, c_min: 1.0, c_max: 8.0, depth_aware: None, gbdt: None, feature_indices: vec![],
        };
        let feat = CandidateFeatures {
            is_annotated: false, is_multiexon: true,
            values: {
                let mut v = vec![f64::NAN; FEATURE_NAMES.len()];
                // n_unique = 14 -> z = 2 ; sup5 NaN -> imputed to mean (z=0).
                v[FEATURE_NAMES.iter().position(|&f| f == "n_unique").unwrap()] = 14.0;
                v
            },
        };
        // ell = 0.5 + 1.0*2 + (-1.0)*0 = 2.5 (within clip).
        assert!((model.log_odds(&feat) - 2.5).abs() < 1e-12);
    }

    #[test]
    fn depth_aware_scales_c_max() {
        let model = NovelPriorModel {
            features: vec!["n_unique".into()], mean: vec![0.0], std: vec![1.0], coef: vec![1.0],
            intercept: 0.0, logodds_lo: -10.0, logodds_hi: 10.0, c_min: 1.0, c_max: 8.0,
            depth_aware: Some(DepthAware { ref_depth: 100.0, beta: 1.0 }), gbdt: None, feature_indices: vec![],
        };
        // depth == ref -> no scaling.
        assert!((model.c_max_at(100.0) - 8.0).abs() < 1e-12);
        // depth = 100*e -> factor (1 + 1*1) = 2 -> 16.
        assert!((model.c_max_at(100.0 * std::f64::consts::E) - 16.0).abs() < 1e-9);
    }

    #[test]
    fn embedded_model_hash_and_parse() {
        // The embedded JSON hashes to the recorded r2dev_12-adopted model SHA256.
        assert_eq!(model_sha256(EMBEDDED_MODEL_JSON), EMBEDDED_MODEL_SHA256);
        // It parses and validates, and is the scale=10 model (10 features scaled logistic, c clip).
        let m = NovelPriorModel::embedded().unwrap();
        assert!(!m.features.is_empty());
        assert!(m.c_min >= 1.0 && m.c_max >= m.c_min);
        assert!(m.logodds_hi >= m.logodds_lo);
        // embedded() and parse(EMBEDDED_MODEL_JSON) are identical (serde round-trip stable).
        let p = NovelPriorModel::parse(EMBEDDED_MODEL_JSON).unwrap();
        assert_eq!(m.features, p.features);
        assert_eq!(m.coef, p.coef);
        assert_eq!(m.intercept, p.intercept);
    }

    #[test]
    fn gbdt_model_evaluates_interactions_and_nan_routing() {
        let model = NovelPriorModel {
            features: vec!["canon_all".into(), "genomic_a_frac_3p".into()],
            mean: vec![], std: vec![], coef: vec![], intercept: 0.0,
            logodds_lo: -50.0, logodds_hi: 50.0, c_min: 1.0, c_max: 1000.0,
            depth_aware: None,
            gbdt: Some(GbdtModel {
                base_score: 0.0,
                scale: 10.0,
                min_prob: 0.0,
                trees: vec![GbdtTree {
                    // root splits on canon_all <= 0.5 -> left (-2.0); right splits on genomic_a_frac_3p <= 0.65 -> left (+1.5), right (-1.0)
                    feature: vec![0, -1, 1, -1, -1],
                    threshold: vec![0.5, 0.0, 0.65, 0.0, 0.0],
                    left: vec![1, 0, 3, 0, 0],
                    right: vec![2, 0, 4, 0, 0],
                    default_left: vec![false, true, true, true, true],
                    value: vec![0.0, -2.0, 0.0, 1.5, -1.0],
                }],
            }),
            feature_indices: vec![],
        };
        let mk = |canon: f64, afrac: f64| {
            let mut v = vec![f64::NAN; FEATURE_NAMES.len()];
            v[FEATURE_NAMES.iter().position(|&f| f == "canon_all").unwrap()] = canon;
            v[FEATURE_NAMES.iter().position(|&f| f == "genomic_a_frac_3p").unwrap()] = afrac;
            CandidateFeatures { is_annotated: false, is_multiexon: true, values: v }
        };
        // Non-canonical -> -2.0 * 10 = -20.0
        assert!((model.log_odds(&mk(0.0, 0.2)) + 20.0).abs() < 1e-12);
        // Canonical + low A-frac -> +1.5 * 10 = +15.0
        assert!((model.log_odds(&mk(1.0, 0.3)) - 15.0).abs() < 1e-12);
        // Canonical + high A-frac (internal priming) -> -1.0 * 10 = -10.0
        assert!((model.log_odds(&mk(1.0, 0.85)) + 10.0).abs() < 1e-12);
        // Canonical + NaN A-frac routes left via default_left=true -> +15.0
        assert!((model.log_odds(&mk(1.0, f64::NAN)) - 15.0).abs() < 1e-12);

        // min_prob veto applies to multi-exon candidates below threshold, not mono-exon.
        let mut veto_model = model.clone();
        veto_model.gbdt.as_mut().unwrap().min_prob = 0.20;
        // raw_lo = -2.0 -> sigmoid(-2.0) ≈ 0.119 < 0.20 -> vetoed to -1e5 on multi-exon
        assert_eq!(veto_model.log_odds(&mk(0.0, 0.2)), -1e5);
        // Same feature vector on mono-exon is NOT vetoed (-20.0)
        let mut mono = mk(0.0, 0.2);
        mono.is_multiexon = false;
        assert!((veto_model.log_odds(&mono) + 20.0).abs() < 1e-12);
        // raw_lo = -1.0 -> sigmoid(-1.0) ≈ 0.269 >= 0.20 -> not vetoed (-10.0)
        assert!((veto_model.log_odds(&mk(1.0, 0.85)) + 10.0).abs() < 1e-12);
    }

    #[test]
    fn subchain_ext_and_completeness_features_computed_cleanly() {
        let (g, classes, paths, novelty, annotated, seg_start, seg_end, seg_lens, ann_paths) = fixture();
        let compat = vec![3.0, 5.0];
        let unique_full = vec![3.0, 5.0];
        let comp_fn = |_len: f64| (0.64, 0.45);
        let feats = compute_locus_features(&g, &classes, &paths, &novelty, &annotated, &compat,
            &unique_full, &seg_start, &seg_end, &seg_lens, &ann_paths, '+', None, None, None, Some(&comp_fn));
        // Path 0 ([0,1], 1 intron) is a strict IC subchain of Path 1 ([0,1,2], 2 introns, compat=5 >= 2)
        // with 0 bp extension past seg 1's donor (end=300 vs 300).
        assert_eq!(feats[0].get("lib_p5_hat").unwrap(), 0.64);
        assert_eq!(feats[0].get("lib_p3_hat").unwrap(), 0.45);
        assert_eq!(feats[0].get("is_ic_subchain_pool").unwrap(), 1.0);
        assert_eq!(feats[0].get("ic_subchain_max_ext").unwrap(), 0.0);
        // Path 1 is not a subchain of any longer path.
        assert_eq!(feats[1].get("is_ic_subchain_pool").unwrap(), 0.0);
        assert!(feats[1].get("ic_subchain_max_ext").unwrap().is_nan());
    }

    #[test]
    fn embedded_r4_gbdt_model_hash_and_parse() {
        assert_eq!(model_sha256(EMBEDDED_R4_MODEL_JSON), EMBEDDED_R4_MODEL_SHA256);
        let m = NovelPriorModel::embedded_r4().unwrap();
        assert_eq!(m.features.len(), 36);
        let g = m.gbdt.as_ref().expect("R4 embedded prior must be a GBDT model");
        assert_eq!(g.trees.len(), 120);
        assert!((g.min_prob - 0.20).abs() < 1e-12);
    }

    #[test]
    fn embedded_denovo_gbdt_model_hash_and_parse() {
        assert_eq!(model_sha256(EMBEDDED_DENOVO_MODEL_JSON), EMBEDDED_DENOVO_MODEL_SHA256);
        let m = NovelPriorModel::embedded_denovo().unwrap();
        assert_eq!(m.features.len(), 20);
        let g = m.gbdt.as_ref().expect("de novo embedded prior must be a GBDT model");
        assert_eq!(g.trees.len(), 100);
        assert_eq!(g.min_prob, 0.0);
    }

    #[test]
    fn blend_log_odds_interpolates_in_probability_space_without_cliff_poisoning() {
        let mk = |base_score: f64, scale: f64, min_prob: f64| NovelPriorModel {
            features: vec!["n_unique".into()],
            mean: vec![], std: vec![], coef: vec![], intercept: 0.0,
            logodds_lo: -200.0, logodds_hi: 200.0, c_min: 1.0, c_max: 1000.0,
            depth_aware: None,
            gbdt: Some(GbdtModel { base_score, scale, min_prob, trees: vec![] }),
            feature_indices: vec![],
        };
        // Guided model gives raw prob ~0.018 (< min_prob 0.20 -> -1e5 alone);
        // De novo model gives raw prob ~0.953.
        let guided = mk(-4.0, 22.0, 0.20);
        let denovo = mk(3.0, 16.0, 0.0);
        let feat = CandidateFeatures {
            is_annotated: false, is_multiexon: true,
            values: vec![f64::NAN; FEATURE_NAMES.len()],
        };
        assert_eq!(NovelPriorModel::blend_log_odds(&guided, &denovo, &feat, 0.0), -1e5);
        let at_one = NovelPriorModel::blend_log_odds(&guided, &denovo, &feat, 1.0);
        assert!((at_one - denovo.log_odds(&feat)).abs() < 1e-6);
        // At pi_u = 0.5, probability average is ~0.485 >> min_p 0.10, so no -1e5 cliff poisoning.
        let at_half = NovelPriorModel::blend_log_odds(&guided, &denovo, &feat, 0.5);
        assert!(at_half.is_finite() && at_half > -5.0 && at_half < 5.0, "expected smooth mid log-odds, got {at_half}");
        // At pi_u = 0.02 (complete GTF), probability average is ~0.037 < min_p 0.196 -> gated out.
        let at_complete = NovelPriorModel::blend_log_odds(&guided, &denovo, &feat, 0.02);
        assert_eq!(at_complete, -1e5);
    }
}
