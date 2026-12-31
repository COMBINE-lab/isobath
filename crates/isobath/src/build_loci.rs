//! `isobath build-loci`: annotation + common BAM → per-locus graphs and read classes (JSONL).

use anyhow::Context;
use clap::Args as ClapArgs;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use rustc_hash::FxHashMap;
use isobath_locus::{build_locus, cluster_loci, BuiltLocus, LocusParams, LocusSequence, LocusSpec};
use isobath_reads::io::{read_gtf, AlignedRead, PolyAParams};

/// W3: how to resolve the transcript strand of a read that carries no `ts` tag and no unambiguous
/// poly(A) evidence.
#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum LibraryOrientation {
    /// Leave such a read's strand unknown (it is assigned only when exactly one locus overlaps).
    Unstranded,
    /// Take the read's alignment orientation as the transcript strand (oriented libraries, e.g. FLNC).
    Forward,
}

/// R3 candidate-17 per-platform preset selector. Resolves the current-best build-loci/solve-loci
/// settings for the platform; any explicitly given option overrides the preset (see `apply_platform`).
#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Platform {
    /// PacBio HiFi: read-anchored ends, candidate-first observed pool, annot-snap 2.
    Pacbio,
    /// ONT cDNA: known-chain ont-anchored ends (novel ends graph-derived), annot-snap 10, over-cap 16.
    Ont,
}

#[derive(ClapArgs, Debug, Clone, serde::Serialize)]
pub struct Args {
    /// Endpoint observation schema (2 = physical cells; 1 = legacy snapping ablation).
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u32).range(1..=2), hide = true)]
    pub observation_version: u32,

    /// Coordinate-sorted genome-aligned long RNA reads (BAM).
    #[arg(short = 'b', long, help_heading = "Inputs")]
    pub bam: PathBuf,

    /// Reference transcript annotation in GTF format (omit for annotation-free de novo discovery).
    #[arg(short = 'g', long, help_heading = "Inputs")]
    pub gtf: Option<PathBuf>,

    /// Reference genome FASTA (with its .fai index alongside).
    #[arg(short = 'r', long, help_heading = "Inputs")]
    pub genome: Option<PathBuf>,

    /// Output loci file (`.loci.bin.zst` recommended: compact zstd-compressed binary stream;
    /// `.loci.bin`, `.loci.bin.gz`, `.loci.jsonl.zst`, `.loci.jsonl.gz`, and `.loci.jsonl` are also supported).
    #[arg(short = 'o', long, help_heading = "Output")]
    pub out: PathBuf,

    /// Per-locus build statistics TSV (defaults to `<out_stem>.stats.tsv`).
    #[arg(long, help_heading = "Output")]
    pub stats: Option<PathBuf>,

    /// Sequencing platform preset (`pacbio`, `ont`, `ont-drna`); explicit flags override preset defaults.
    #[arg(short = 'p', long, value_enum, help_heading = "Presets & mode")]
    pub preset: Option<crate::assemble::Preset>,

    /// Minimum MAPQ for primary alignments (default 0 retains multi-mapping primaries; secondary and
    /// supplementary alignments are always excluded).
    #[arg(long, default_value_t = 0, help_heading = "Advanced tuning")]
    pub min_mapq: u8,
    #[arg(long, default_value_t = 2)]
    pub min_junction_reads: u32,
    /// Minimum fraction of the locus's spliced reads for an unannotated junction.
    #[arg(long, default_value_t = 0.002)]
    pub min_junction_frac: f64,
    #[arg(long, default_value_t = 5)]
    pub min_start_reads: u32,
    #[arg(long, default_value_t = 0.05)]
    pub min_start_frac: f64,
    /// Peak count must be at least this many times the local background per window.
    #[arg(long, default_value_t = 5.0)]
    pub min_peak_enrichment: f64,
    /// Half-width (bp) of the local background window.
    #[arg(long, default_value_t = 600)]
    pub bg_span: i64,
    /// Half-width (bp) excluded around a peak when measuring its background.
    #[arg(long, default_value_t = 100)]
    pub bg_exclude: i64,
    #[arg(long, default_value_t = 3)]
    pub min_polya_reads: u32,
    #[arg(long, default_value_t = 0.01)]
    pub min_polya_frac: f64,
    /// Read-end clusters without poly(A): reads and fraction of locus reads required.
    #[arg(long, default_value_t = 5)]
    pub min_end_reads: u32,
    #[arg(long, default_value_t = 0.05)]
    pub min_end_frac: f64,
    #[arg(long, default_value_t = 5)]
    pub snap_tol: i64,
    /// Correct an unannotated whole intron toward a stronger original raw intron within this distance at both boundaries (0 disables).
    #[arg(long, default_value_t = 0)]
    pub junction_correction_tol:i64,
    /// Target/source raw-read support ratio; source requires at least two reads. Must exceed one, including for annotated targets.
    #[arg(long, default_value_t = 5.0)]
    pub junction_correction_ratio:f64,
    /// R4.1: gate whole-junction correction by splice-site dinucleotide motifs (requires --genome).
    /// Non-canonical sources merge into canonical/annotated targets at --junction-correction-ratio;
    /// canonical sources require --junction-correction-canonical-ratio.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub junction_correction_motif_gated: bool,
    /// R4.1: target/source raw-read support ratio when both source and target carry canonical splice
    /// dinucleotides under --junction-correction-motif-gated (default 20.0, <5% relative support).
    #[arg(long, default_value_t = 20.0)]
    pub junction_correction_canonical_ratio: f64,
    #[arg(long, default_value_t = 20)]
    pub end_window: i64,
    /// Peak admissibility rule: "fraction" (of the largest peak; default) or "enrichment".
    #[arg(long, default_value = "fraction")]
    pub end_rule: String,
    /// Snap read ends to admissible transcript ends within this distance.
    #[arg(long, default_value_t = 50)]
    pub end_snap_tol: i64,
    /// Clip outward physical read endpoints inward to an admissible end within this tolerance.
    #[arg(long, default_value_t = 0)]
    pub end_overhang_tol: i64,
    /// Distance at which a read-end cluster counts as an annotated end and is dropped for it.
    /// Tightening this improves end accuracy against a simulator and costs it on real data, so it
    /// defaults to the same value as `end_snap_tol`; see docs/decision_log.md.
    #[arg(long, default_value_t = 50)]
    pub end_cluster_tol: i64,
    /// Interpret minimap2 `ts:+` as "transcript on the read's strand".
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub ts_relative_to_read: bool,
    /// Strand resolution for reads without `ts` or unambiguous poly(A) evidence (`unstranded` or `forward`).
    #[arg(long, value_enum, default_value_t = LibraryOrientation::Unstranded, help_heading = "Presets & mode")]
    pub library_orientation: LibraryOrientation,
    /// Treat a read junction as ambiguous with annotated junctions shifted by up to this many bases.
    #[arg(long, default_value_t = 0, hide = true)]
    pub ambig_shift: i64,
    /// Soft clip length (bp) beyond which a read end is treated as continuing (not a transcript end).
    #[arg(long, default_value_t = 10)]
    pub min_clip_continues: usize,
    /// Drop a read's terminal segment covered by fewer than this many bases unless the read end is
    /// at an annotated transcript end (0 = off).
    #[arg(long, default_value_t = 5)]
    pub min_terminal_overlap: i64,
    /// Read-end clusters within this distance of a splice site are not admissible ends (0 = off).
    #[arg(long, default_value_t = 0)]
    pub end_splice_tol: i64,
    /// Rate at which an unannotated junction is treated as an alignment error (legacy ablation).
    #[arg(long, default_value_t = 0.0, hide = true)]
    pub junction_error: f64,
    /// Tolerance (bp) of the clipped-exon test for alignments overhanging into the intron (0 = exact).
    #[arg(long, default_value_t = 10)]
    pub clip_site_tol: i64,
    /// W2a: normalize a raw read intron to a slide-equivalent annotated intron (needs --genome).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub slide_equivalent: bool,
    /// W2b: snap a raw splice site within this many bp of an annotated site to it regardless of
    /// support (0 disables). The raw site keeps its coordinate only if it is itself annotated.
    /// CLI default is 10 (unchanged since r2dev_02b). The owner's R2 decision made this
    /// platform-specific, so the `assemble` presets override it (PacBio 0, ONT 10; see
    /// assemble.rs) and the r2_dev_eval driver passes it per platform. This raw default is kept at
    /// 10 only for direct build-loci invocations that do not specify a platform.
    #[arg(long, default_value_t = 10)]
    pub annot_snap_tol: i64,
    /// W2c: collapse annotated introns shorter than this (bp) into the exon for graph construction
    /// and compatibility, emitting the original annotated coordinates on output (0 disables).
    #[arg(long, default_value_t = 30)]
    pub min_intron: i64,
    /// Restrict locus construction to a single chromosome (optional).
    #[arg(long, help_heading = "Inputs")]
    pub chrom: Option<String>,
    /// Skip loci with fewer reads than this.
    #[arg(long, default_value_t = 1, help_heading = "Advanced tuning")]
    pub min_reads: usize,
    /// End-atom admission mode (`bayes`, `read-anchored`, `ont-anchored`, or `legacy`).
    #[arg(long, default_value = "legacy", help_heading = "Advanced tuning")]
    pub end_anchor: String,
    /// Minimum reads for a read-end cluster to be admitted under `--end-anchor read-anchored`.
    #[arg(long, default_value_t = 3, help_heading = "Advanced tuning")]
    pub end_atom_m: u32,
    /// Graph source/sink admission mode under `--end-anchor bayes` (`read-anchored` or `legacy`).
    #[arg(long, default_value = "read-anchored", hide = true)]
    pub bayes_graph: String,
    /// Legacy R3 per-platform selector (prefer `--preset pacbio|ont|ont-drna`).
    #[arg(long, value_enum, hide = true)]
    pub platform: Option<Platform>,
    /// Extract splice-site dinucleotide motifs, 3' downstream A-richness, and consecutive-junction phasing pairs.
    #[arg(long, default_value_t = false, num_args = 0..=1, default_missing_value = "true", help_heading = "Presets & mode")]
    pub seq_meta: bool,
    /// Discover unannotated intergenic multi-exon loci outside reference gene spans.
    #[arg(long, default_value_t = false, num_args = 0..=1, default_missing_value = "true", help_heading = "Presets & mode")]
    pub discover_novel_loci: bool,
    /// Minimum total unassigned reads required to emit an unannotated locus.
    #[arg(long, default_value_t = 5, help_heading = "Advanced tuning")]
    pub min_novel_locus_reads: usize,
    /// Minimum spliced reads required to emit an unannotated locus (0 allows poly(A) mono-exons).
    #[arg(long, default_value_t = 2, help_heading = "Advanced tuning")]
    pub min_novel_locus_spliced: usize,
    /// Maximum genomic gap (bp) between consecutive unassigned reads merged into one unannotated locus.
    #[arg(long, default_value_t = 0, help_heading = "Advanced tuning")]
    pub novel_locus_gap: i64,
    /// v0.3: read-level 128-bit Myers/Hyyrö annotated junction mending and micro-exon rescue
    /// (adapted from WEFT `mend.hpp`, MIT License).
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set, help_heading = "Advanced tuning")]
    pub mend_junctions: bool,
    /// v0.3: sequence-aware splice-junction calibration (flanking match bases, microhomology,
    /// sibling-slip denoising; adapted from WEFT `likeness.hpp`/`slips.hpp`, MIT License).
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set, help_heading = "Advanced tuning")]
    pub splice_cal: bool,
    /// v0.3: banded-DP soft-clipped terminal-exon rescue across supported introns
    /// (adapted from WEFT `tails.hpp`, MIT License).
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set, help_heading = "Advanced tuning")]
    pub rescue_tails: bool,
    /// v0.3: admit fallback boundary ends for guided spliced novel terminal exons with >= 2 unclipped reads.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set, help_heading = "Advanced tuning")]
    pub novel_terminal_end_fallback: bool,
    /// v0.4: require spliced overhangs to beat unspliced straight-on continuation into the
    /// intron on both sides (adapted from WEFT v0.16.0 `reads.hpp::beyond`, MIT License).
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set, help_heading = "Advanced tuning")]
    pub check_unspliced_beyond: bool,
    /// v0.3: minimum fraction of reads with MAPQ > 0 required to emit an unannotated novel locus in
    /// guided mode (0.0 disables; suppresses paralog multi-mapper echoes, inspired by WEFT `doubt`).
    #[arg(long, default_value_t = 0.0, help_heading = "Advanced tuning")]
    pub novel_locus_min_mapq_frac: f64,
}

impl Args {
    pub fn resolved_stats_path(&self) -> PathBuf {
        if let Some(ref p) = self.stats {
            return p.clone();
        }
        let s = self.out.to_string_lossy();
        let base = s
            .strip_suffix(".loci.jsonl.zst")
            .or_else(|| s.strip_suffix(".loci.jsonl.gz"))
            .or_else(|| s.strip_suffix(".loci.jsonl"))
            .or_else(|| s.strip_suffix(".loci.bin.zst"))
            .or_else(|| s.strip_suffix(".loci.bin.gz"))
            .or_else(|| s.strip_suffix(".loci.bin"))
            .or_else(|| s.strip_suffix(".jsonl.zst"))
            .or_else(|| s.strip_suffix(".jsonl.gz"))
            .or_else(|| s.strip_suffix(".jsonl"))
            .or_else(|| s.strip_suffix(".bin.zst"))
            .or_else(|| s.strip_suffix(".bin.gz"))
            .or_else(|| s.strip_suffix(".bin"))
            .unwrap_or(&s);
        PathBuf::from(format!("{base}.stats.tsv"))
    }

    /// Apply `--preset` (modern) or legacy `--platform` to any field not explicitly passed on the CLI.
    pub fn apply_preset_and_platform(&mut self, given: &dyn Fn(&str) -> bool) {
        if let Some(p) = self.preset {
            use crate::assemble::Preset;
            if p.is_drna() && !given("library_orientation") {
                self.library_orientation = LibraryOrientation::Forward;
            }
            if !given("end_overhang_tol") {
                self.end_overhang_tol = if p.is_ont() { 20 } else { 50 };
            }
            if !given("junction_correction_tol") {
                self.junction_correction_tol = if p.is_ont() || p == Preset::Pacbio { 10 } else { 0 };
            }
            if !given("junction_correction_ratio") {
                self.junction_correction_ratio = 5.0;
            }
            if !given("annot_snap_tol") {
                self.annot_snap_tol = if p.is_modern() {
                    0
                } else if p.is_ont() {
                    10
                } else {
                    2
                };
            }
            if p.is_modern() {
                if !given("end_anchor") { self.end_anchor = "bayes".into(); }
                if !given("seq_meta") { self.seq_meta = true; }
                if !given("discover_novel_loci") { self.discover_novel_loci = true; }
                if !given("mend_junctions") { self.mend_junctions = true; }
                if !given("splice_cal") { self.splice_cal = true; }
                if !given("rescue_tails") { self.rescue_tails = true; }
                if !given("novel_terminal_end_fallback") { self.novel_terminal_end_fallback = true; }
                if !given("novel_locus_min_mapq_frac") { self.novel_locus_min_mapq_frac = 0.5; }
                if !given("check_unspliced_beyond") { self.check_unspliced_beyond = true; }
                if !given("min_novel_locus_reads") {
                    self.min_novel_locus_reads = 2;
                }
                if p == Preset::Pacbio {
                    if !given("junction_correction_motif_gated") {
                        self.junction_correction_motif_gated = true;
                    }
                    if !given("junction_correction_canonical_ratio") {
                        self.junction_correction_canonical_ratio = 20.0;
                    }
                }
            } else if !given("end_anchor") {
                self.end_anchor = if p == Preset::LegacyPacbio { "read-anchored" } else { "ont-anchored" }.into();
            }
            return;
        }
        self.apply_platform(given);
    }

    /// Legacy R3 per-platform selector.
    pub fn apply_platform(&mut self, given: &dyn Fn(&str) -> bool) {
        let Some(p) = self.platform else { return };
        if !given("end_anchor") {
            self.end_anchor = match p { Platform::Pacbio => "read-anchored", Platform::Ont => "ont-anchored" }.into();
        }
        if !given("annot_snap_tol") {
            self.annot_snap_tol = match p { Platform::Pacbio => 2, Platform::Ont => 10 };
        }
        // R3 candidate-17 build-recipe reconciliation (session_01UyD99MEyhUiF3NSYG9xbg5): the shipped
        // build recipe is the R2 recipe (PacBio --end-overhang-tol 50; ONT --end-overhang-tol 20
        // --junction-correction-tol 10), which beat the annot-snap-only build on sim_val (ONT noisy
        // r1 +0.014 / r2 +0.024 F1; PacBio HQ r1 +0.0057) by more than the prespecified 0.005 margin,
        // and does not regress SIRV complete or WTC11 both-end support. junction-correction-ratio stays
        // at its 5.0 default. See docs/r3_candidate_17_summary.md §6 and the ledger section
        // "R3 candidate 17: build-recipe reconciliation".
        if !given("end_overhang_tol") {
            self.end_overhang_tol = match p { Platform::Pacbio => 50, Platform::Ont => 20 };
        }
        if !given("junction_correction_tol") {
            self.junction_correction_tol = match p { Platform::Pacbio => 0, Platform::Ont => 10 };
        }
    }

    pub fn validate(&self) -> anyhow::Result<()> {
        use crate::validation::{choice, number};
        choice("end-rule", &self.end_rule, &["fraction", "enrichment"])?;
        choice("end-anchor", &self.end_anchor, &["legacy", "read-anchored", "ont-anchored", "bayes"])?;
        choice("bayes-graph", &self.bayes_graph, &["read-anchored", "legacy"])?;
        anyhow::ensure!(self.end_atom_m >= 1, "--end-atom-m must be at least one");
        for (name,value) in [("min-junction-frac",self.min_junction_frac),("min-start-frac",self.min_start_frac),
            ("min-polya-frac",self.min_polya_frac),("min-end-frac",self.min_end_frac),("junction-error",self.junction_error),
            ("novel-locus-min-mapq-frac",self.novel_locus_min_mapq_frac)] {
            number(name,value,0.0,1.0)?;
        }
        number("min-peak-enrichment",self.min_peak_enrichment,0.0,f64::MAX)?;
        anyhow::ensure!(self.junction_correction_ratio.is_finite() && self.junction_correction_ratio>1.0,"--junction-correction-ratio must be finite and greater than one");
        anyhow::ensure!(self.junction_correction_canonical_ratio.is_finite() && self.junction_correction_canonical_ratio>=self.junction_correction_ratio,"--junction-correction-canonical-ratio must be finite and at least --junction-correction-ratio");
        for (name,value) in [("bg-span",self.bg_span),("bg-exclude",self.bg_exclude),("snap-tol",self.snap_tol),
            ("end-window",self.end_window),("end-snap-tol",self.end_snap_tol),("end-cluster-tol",self.end_cluster_tol),
            ("end-overhang-tol",self.end_overhang_tol),("junction-correction-tol",self.junction_correction_tol),
            ("ambig-shift",self.ambig_shift),("min-terminal-overlap",self.min_terminal_overlap),
            ("end-splice-tol",self.end_splice_tol),("clip-site-tol",self.clip_site_tol),
            ("annot-snap-tol",self.annot_snap_tol),("min-intron",self.min_intron)] {
            anyhow::ensure!((0..=i64::MAX / 4).contains(&value), "--{name} must be nonnegative and at most {}", i64::MAX / 4);
        }
        anyhow::ensure!(self.bg_span > self.bg_exclude, "--bg-span must exceed --bg-exclude");
        anyhow::ensure!(self.end_window > 0,"--end-window must be positive");
        anyhow::ensure!(self.observation_version == 2 || self.end_overhang_tol == 0, "--end-overhang-tol requires --observation-version 2");
        if let Some(chrom) = &self.chrom { crate::validation::identifier("--chrom", chrom)?; }
        anyhow::ensure!(self.observation_version == 1 || (self.ambig_shift == 0 && self.junction_error == 0.0),
        "observation version 2 requires --ambig-shift 0 --junction-error 0: alternate-chain scoring has no normalized forward emission channel");
        Ok(())
    }
}

pub fn run(a: Args, bgzf_threads: usize) -> anyhow::Result<serde_json::Value> {
    let (summary, _) = run_inner(a, bgzf_threads, true, false)?;
    Ok(summary)
}

/// Build loci and retain them in memory (up to a 25M-read termini budget) for zero-copy handoff
/// inside `isobath assemble`. When `write_loci` is false and the library fits inside the budget,
/// skips `.loci.jsonl.gz` JSON serialization and gzip compression completely; if the budget is
/// exceeded, transparently spills accumulated loci to `a.out` and returns `None` so `solve-loci`
/// streams from disk with bounded RSS.
pub(crate) fn run_in_memory(
    a: Args,
    bgzf_threads: usize,
    write_loci: bool,
) -> anyhow::Result<(serde_json::Value, Option<Vec<BuiltLocus>>)> {
    run_inner(a, bgzf_threads, write_loci, true)
}

fn run_inner(
    a: Args,
    bgzf_threads: usize,
    write_loci: bool,
    collect_in_memory: bool,
) -> anyhow::Result<(serde_json::Value, Option<Vec<BuiltLocus>>)> {
    a.validate()?;
    if a.slide_equivalent && a.genome.is_none() {
        tracing::warn!("--slide-equivalent has no effect without --genome; slide-equivalent normalization skipped");
    }
    let t0 = std::time::Instant::now();
    let discover_novel_loci = a.discover_novel_loci || a.gtf.is_none();
    let transcripts = match &a.gtf {
        Some(gtf_path) => {
            let mut ts = read_gtf(gtf_path).context("read gtf")?;
            for t in &ts {
                crate::validation::identifier("transcript id", &t.id)?;
                anyhow::ensure!(matches!(t.strand,'+'|'-'),"transcript {} has unknown strand; oriented graph construction requires + or -",t.id);
                if !t.gene.is_empty() { crate::validation::identifier("gene id", &t.gene)?; }
                crate::validation::identifier("chromosome", &t.chrom)?;
                anyhow::ensure!(!t.exons.is_empty() && t.exons.iter().all(|&(s,e)| s >= 0 && e > s)
                    && t.exons.windows(2).all(|w| w[0].1 < w[1].0), "transcript {} has invalid/overlapping/duplicate exons", t.id);
            }
            if let Some(c) = &a.chrom {
                ts.retain(|t| &t.chrom == c);
            }
            ts
        }
        None => Vec::new(),
    };
    tracing::info!("{} transcripts (de_novo_mode={})", transcripts.len(), a.gtf.is_none());
    let loci = cluster_loci(&transcripts);
    tracing::info!("{} annotated loci", loci.len());
    let mut params = LocusParams {
        observation_version: a.observation_version,
        min_junction_reads: a.min_junction_reads,
        min_junction_frac: a.min_junction_frac,
        min_start_reads: a.min_start_reads,
        min_start_frac: a.min_start_frac,
        end_rule: a.end_rule.clone(),
        min_peak_enrichment: a.min_peak_enrichment,
        bg_span: a.bg_span,
        bg_exclude: a.bg_exclude,
        min_polya_reads: a.min_polya_reads,
        min_polya_frac: a.min_polya_frac,
        min_end_reads: a.min_end_reads,
        min_end_frac: a.min_end_frac,
        snap_tol: a.snap_tol,
        junction_correction_tol:a.junction_correction_tol,junction_correction_ratio:a.junction_correction_ratio,
        junction_correction_motif_gated:a.junction_correction_motif_gated,
        junction_correction_canonical_ratio:a.junction_correction_canonical_ratio,
        end_window: a.end_window,
        end_snap_tol: a.end_snap_tol,
        end_overhang_tol: a.end_overhang_tol,
        end_cluster_tol: a.end_cluster_tol,
        ts_relative_to_read: a.ts_relative_to_read,
        ambig_shift: a.ambig_shift,
        min_clip_continues: a.min_clip_continues,
        min_terminal_overlap: a.min_terminal_overlap,
        end_splice_tol: a.end_splice_tol,
        clip_site_tol: a.clip_site_tol,
        junction_error: a.junction_error,
        slide_equivalent: a.slide_equivalent,
        annot_snap_tol: a.annot_snap_tol,
        min_intron: a.min_intron,
        library_forward: a.library_orientation == LibraryOrientation::Forward,
        end_model_kind: a.end_anchor.clone(),
        end_atom_m: a.end_atom_m,
        bayes_graph: a.bayes_graph.clone(),
        seq_meta: a.seq_meta,
        denovo_boundary_fallback: a.gtf.is_none(),
        mend_junctions: a.mend_junctions,
        splice_cal: a.splice_cal,
        rescue_tails: a.rescue_tails,
        novel_terminal_end_fallback: a.novel_terminal_end_fallback,
        check_unspliced_beyond: a.check_unspliced_beyond,
        library_noncanon_noise: false,
    };

    // Coordinate sweep. The BAM is sorted and loci on one strand are disjoint intervals, so an
    // alignment can only belong to a locus that has already started and has not yet ended. Once the
    // sweep passes a locus's end, no later alignment can reach it, so the locus is built and its
    // reads are released there and then. Peak memory is set by the reads of the loci still open,
    // not by the depth of the library.
    let chroms = isobath_reads::io::bam_chroms(&a.bam).context("read bam header")?;
    let only: Option<usize> = match &a.chrom {
        Some(c) => Some(chroms.iter().position(|x| x == c).context("chrom not in BAM")?),
        None => None,
    };
    let chrom_id: FxHashMap<&str, usize> = chroms.iter().enumerate().map(|(i, c)| (c.as_str(), i)).collect();
    let mut by_key: FxHashMap<(usize, char), Vec<usize>> = FxHashMap::default();
    for (i, l) in loci.iter().enumerate() {
        let Some(&ci) = chrom_id.get(l.chrom.as_str()) else { continue };
        if only.is_some_and(|o| o != ci) {
            continue;
        }
        by_key.entry((ci, l.strand)).or_default().push(i);
    }
    let missing_contigs:std::collections::BTreeSet<_>=loci.iter().filter(|l|!chrom_id.contains_key(l.chrom.as_str())).map(|l|l.chrom.clone()).collect();
    let loci_missing_bam_contigs=loci.iter().filter(|l|!chrom_id.contains_key(l.chrom.as_str())).count();
    if !missing_contigs.is_empty() {tracing::warn!(loci=loci_missing_bam_contigs,contigs=?missing_contigs,"annotation loci absent from the BAM reference dictionary are outside this run's graph domain");}
    if a.gtf.is_some() {
        anyhow::ensure!(!by_key.is_empty(),"no annotated loci match the selected BAM contigs; check GTF/BAM chromosome names and --chrom");
    }
    for v in by_key.values_mut() {
        v.sort_by_key(|&i| (loci[i].start, loci[i].end));
    }
    let locus_exons = build_locus_exons(&loci, &transcripts);

    const MAX_INMEM_TERMINI: usize = 25_000_000;
    let out_binary = crate::validation::is_binary_loci_path(&a.out);
    let mut out: Option<crate::validation::LociWriter> = if write_loci {
        Some(crate::validation::create_loci_writer(&a.out)?)
    } else {
        None
    };
    let mut inmem_loci: Option<Vec<BuiltLocus>> = if collect_in_memory {
        Some(Vec::new())
    } else {
        None
    };
    let mut inmem_termini: usize = 0;
    let stats_path = a.resolved_stats_path();
    let mut st = BufWriter::new(File::create(&stats_path)?);
    let sp = crate::ui::spinner("Building locus graphs");
    sp.set_message("scanning BAM alignments...");
    writeln!(st, "locus\tchrom\tstrand\tstart\tend\tn_annot\tn_annot_in_graph\tn_segments\tn_reads\tn_unassignable\tn_classes\tn_paths\tjunction_correction_tol\tjunction_correction_ratio\tn_junction_correction_mappings\tn_junction_corrected_reads_before_snap\tn_junction_corrected_junctions_before_snap\tn_junction_corrected_reads_accepted\tn_junction_corrected_junctions_accepted\tn_junction_geometry_reverted_reads\tn_junction_geometry_reverted_junctions\tn_mapq0_reads\tn_polya_right_reads\tn_polyt_left_reads")?;
    let mut genome_reader = match &a.genome {
        Some(g) => Some(noodles::fasta::io::indexed_reader::Builder::default().build_from_path(g).context("open genome")?),
        None => None,
    };
    let contig_lens: FxHashMap<String, i64> = genome_reader
        .as_ref()
        .map(|r| {
            r.index()
                .as_ref()
                .iter()
                .map(|rec| (String::from_utf8_lossy(rec.name().as_ref()).into_owned(), rec.length() as i64))
                .collect()
        })
        .unwrap_or_default();

    let mut pending: FxHashMap<usize, Vec<AlignedRead>> = FxHashMap::default();
    let mut cursor: FxHashMap<(usize, char), usize> = FxHashMap::default();
    let mut batch: Vec<(LocusSpec, Vec<AlignedRead>, Option<LocusSequence>)> = Vec::new();
    let mut novel_active: FxHashMap<(usize, char), (i64, i64, Vec<AlignedRead>)> = FxHashMap::default();
    let mut n_novel_loci_built = 0usize;
    let mut n_novel_assigned = 0usize;
    let (mut n_assigned, mut n_built, mut n_seen, mut peak_open) = (0usize, 0usize, 0usize, 0usize);
    // W4(a): per-library poly(A)/poly(T) evidence over all retained primary reads (denominator n_seen).
    let (mut n_polya_left, mut n_polya_right, mut n_polya_any) = (0usize, 0usize, 0usize);
    let polya_params = PolyAParams::default();
    // W3: reads that gained a strand from poly(A)/orientation/FASTA dinucleotides because `ts` was absent.
    let mut n_strand_gained = 0usize;
    let mut n_fasta_strand_inferred = 0usize;
    let mut n_antisense_reoriented = 0usize;

    // Per-chromosome uppercase sequence cache: shared across the Pass-1 strand probe and the main
    // coordinate-sorted BAM sweep so `chr1` is loaded once and old chromosomes are released before
    // allocating the next chromosome.
    let mut cur_chrom_seq: Option<(usize, Vec<u8>)> = None;

    // Pass-1 library splice-strand contamination probe (adapted from Confluence v2.1
    // `src/sketch/long_read.rs`, MIT License): samples up to 4,000 primary spliced reads to
    // detect unoriented cDNA aligned with wrong strand flags (e.g. `minimap2 -u f`), where
    // antisense-flipped CT-AC introns exceed 5%.
    let (antisense_flip_junc_frac, noncanon_junc_frac, antisense_contaminated, library_noncanon_noise) =
        if let Some(reader) = genome_reader.as_mut() {
            probe_library_splice_strand(
                &a.bam,
                a.min_mapq,
                &chroms,
                &contig_lens,
                reader,
                &mut cur_chrom_seq,
                params.ts_relative_to_read,
                params.library_forward,
            )?
        } else {
            (0.0, 0.0, false, false)
        };
    params.library_noncanon_noise = library_noncanon_noise;
    if antisense_contaminated || library_noncanon_noise {
        tracing::warn!(
            antisense_flip_junc_frac = format!("{:.4}", antisense_flip_junc_frac),
            noncanon_junc_frac = format!("{:.4}", noncanon_junc_frac),
            antisense_contaminated,
            library_noncanon_noise,
            "detected elevated non-canonical or antisense-flipped splice junctions in BAM; enabling pre-locus strand reorientation and strict non-canonical junction pruning"
        );
    }

    // Per-chromosome buffers for confident unannotated Single-Exon (SE) locus calling
    // (active when `discover_novel_loci && a.min_novel_locus_spliced == 0`, adapted from
    // Confluence v2.1 `src/graph/hybrid.rs::build_pure_lr_single_exon_loci`, MIT License).
    let collect_se = discover_novel_loci && a.min_novel_locus_spliced == 0;
    let mut chrom_spliced_loci: Vec<SplicedLocusSummary> = Vec::new();
    let mut chrom_pending_se_stranded: Vec<(char, i64, i64, Vec<AlignedRead>)> = Vec::new();
    let mut chrom_unstranded_se: Vec<AlignedRead> = Vec::new();
    // Per-chromosome 256-bp binned exonic read depth per strand (`0 = '+'`, `1 = '-'`) for
    // opposite-strand cDNA RT/alignment shadow filtering on unannotated loci (adapted from
    // Confluence v2.1 `src/score/scorer.rs`, MIT License). Cleared on every chromosome switch.
    let opp_shadow_check = discover_novel_loci && (!params.library_forward || antisense_contaminated);
    let mut chrom_exon_bins: [FxHashMap<i64, u32>; 2] = [FxHashMap::default(), FxHashMap::default()];

    let mut correction_totals=[0usize;8];
    let mut total_mapq0=0usize;
    let seq_pad: i64 = if a.mend_junctions || a.splice_cal || a.rescue_tails {
        64
    } else if a.seq_meta {
        25
    } else {
        0
    };
    macro_rules! fetch_seq {
        ($spec:expr, $reads:expr) => {{
            let spec: &LocusSpec = $spec;
            let reads: &[AlignedRead] = $reads;
            let (mut env_s, mut env_e) = (spec.start, spec.end);
            if a.mend_junctions || a.splice_cal || a.rescue_tails {
                const MAX_FLANK_EXT: i64 = 100_000;
                for r in reads {
                    let (rs, re) = r.span();
                    if rs < env_s { env_s = rs.max(spec.start - MAX_FLANK_EXT); }
                    if re > env_e { env_e = re.min(spec.end + MAX_FLANK_EXT); }
                }
            }
            let q_start = (env_s - seq_pad).max(0);
            let q_end = match contig_lens.get(&spec.chrom) {
                Some(&clen) => (env_e + seq_pad).min(clen),
                None => env_e,
            };
            let cached = cur_chrom_seq
                .as_ref()
                .filter(|(cidx, _)| chroms.get(*cidx).map(|s| s.as_str()) == Some(spec.chrom.as_str()))
                .map(|(_, seq)| seq.as_slice());
            if let Some(cseq) = cached {
                let s0 = (q_start as usize).min(cseq.len());
                let e0 = (q_end as usize).min(cseq.len());
                Some(LocusSequence { start: q_start, seq: cseq[s0..e0].to_vec() })
            } else if let Some(reader) = genome_reader.as_mut() {
                let s = noodles::core::Position::try_from((q_start + 1) as usize).unwrap();
                let e = noodles::core::Position::try_from(q_end as usize).unwrap();
                let rec = reader.query(&noodles::core::Region::new(spec.chrom.as_str(), s..=e))
                    .with_context(|| format!("query supplied genome for locus {} ({}:{}-{}); sequence checking cannot be disabled after a reference error", spec.id, spec.chrom, q_start + 1, q_end))?;
                anyhow::ensure!(rec.sequence().len() as i64 == q_end - q_start, "supplied genome returned a short sequence for locus {}: expected {} bases, received {}", spec.id, q_end - q_start, rec.sequence().len());
                Some(LocusSequence { start: q_start, seq: rec.sequence().as_ref().iter().map(|b| b.to_ascii_uppercase()).collect() })
            } else {
                None
            }
        }};
    }
    macro_rules! flush_batch {
        () => {{
            if !batch.is_empty() {
                let need_encode_now = out.is_some();
                let built: Vec<(BuiltLocus, Option<Vec<u8>>, bool)> = batch
                    .par_iter()
                    .map(|(spec, reads, sq)| {
                        let refs: Vec<&AlignedRead> = reads.iter().collect();
                        let b = build_locus(spec, &transcripts, &refs, &params, sq.as_ref());
                        let keep = !(b.spec.transcripts.is_empty()
                            && (b.graph.segments.is_empty() || b.classes.is_empty()));
                        let encoded = if keep && need_encode_now {
                            Some(
                                crate::validation::encode_locus_record(&b, out_binary)
                                    .expect("serialize BuiltLocus"),
                            )
                        } else {
                            None
                        };
                        (b, encoded, keep)
                    })
                    .collect();
                let n_batch = built.len();
                for ((b, encoded, keep), (_spec, reads, _sq)) in built.into_iter().zip(batch.iter()) {
                    if !keep {
                        continue;
                    }
                    // MAPQ-0 primaries assigned to this locus. Secondary/supplementary alignments are
                    // already excluded during ingestion, so every read here is a retained primary.
                    let n_mapq0 = reads.iter().filter(|r| r.mapq == 0).count();
                    total_mapq0 += n_mapq0;
                    // W4(a): poly(A) (right clip) / poly(T) (left clip) evidence among this locus's reads.
                    let n_polya_right_locus = reads.iter().filter(|r| r.polya_right).count();
                    let n_polyt_left_locus = reads.iter().filter(|r| r.polya_left).count();
                    if let Some(ref mut w) = out {
                        if let Some(ref buf) = encoded {
                            w.write_all(buf)?;
                        } else {
                            let buf = crate::validation::encode_locus_record(&b, out_binary)?;
                            w.write_all(&buf)?;
                        }
                    }
                    write!(
                        st,
                        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                        b.spec.id, b.spec.chrom, b.spec.strand, b.spec.start, b.spec.end,
                        b.spec.transcripts.len(), b.annotated_paths.len(), b.graph.segments.len(),
                        b.n_reads, b.n_unassignable, b.classes.len(), b.n_paths
                    )?;
                    let values=if let Some(c)=&b.junction_correction {
                        [c.mappings.len(),c.corrected_reads_before_snap,c.corrected_junctions_before_snap,c.corrected_reads_accepted,c.corrected_junctions_accepted,
                            c.geometry_reverted_reads,c.geometry_reverted_junctions,c.raw_locus_reads]
                    } else {[0;8]};
                    for (total,value) in correction_totals.iter_mut().zip(values) {*total+=value;}
                    writeln!(st,"\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",a.junction_correction_tol,a.junction_correction_ratio,
                        values[0],values[1],values[2],values[3],values[4],values[5],values[6],n_mapq0,n_polya_right_locus,n_polyt_left_locus)?;
                    if let Some(ref mut vec) = inmem_loci {
                        let t_cnt: usize = b.classes.iter().map(|c| c.termini.len()).sum();
                        inmem_termini += t_cnt;
                        vec.push(b);
                        if inmem_termini > MAX_INMEM_TERMINI {
                            // Spill accumulated in-memory loci to disk so peak RSS stays bounded.
                            let spilled = inmem_loci.take().unwrap();
                            if out.is_none() {
                                let mut w = crate::validation::create_loci_writer(&a.out)?;
                                for chunk in spilled.chunks(256) {
                                    let bufs: Vec<Vec<u8>> = chunk
                                        .par_iter()
                                        .map(|loc| {
                                            crate::validation::encode_locus_record(loc, out_binary)
                                                .expect("serialize BuiltLocus")
                                        })
                                        .collect();
                                    for buf in bufs {
                                        w.write_all(&buf)?;
                                    }
                                }
                                out = Some(w);
                            }
                            tracing::info!(
                                termini = inmem_termini,
                                "in-memory locus budget exceeded; spilled loci to disk for streaming solve"
                            );
                        }
                    }
                }
                n_built += n_batch;
                batch.clear();
            }
        }};
    }
    macro_rules! retire_upto {
        ($key:expr, $pos:expr) => {{
            let key = $key;
            let pos = $pos;
            let len = by_key.get(&key).map_or(0, |v| v.len());
            let mut c = *cursor.get(&key).unwrap_or(&0);
            while c < len {
                let li = by_key[&key][c];
                if loci[li].end > pos {
                    break;
                }
                c += 1;
                let reads = pending.remove(&li).unwrap_or_default();
                if reads.len() < a.min_reads {
                    continue;
                }
                if collect_se {
                    if let Some(sum) = summarize_spliced_locus(loci[li].strand, &reads) {
                        chrom_spliced_loci.push(sum);
                    }
                }
                let sq = fetch_seq!(&loci[li], &reads);
                batch.push((loci[li].clone(), reads, sq));
                if batch.len() >= 64 {
                    flush_batch!();
                }
            }
            cursor.insert(key, c);
        }};
    }
    macro_rules! retire_novel {
        ($key:expr) => {{
            if let Some((ns, ne, nreads)) = novel_active.remove(&$key) {
                let n_spliced = nreads.iter().filter(|r| r.blocks.len() > 1).count();
                if collect_se && n_spliced == 0 {
                    // Defer mono-exon unannotated islands until chromosome end so unstranded
                    // cDNA reads can absorb into them and same-strand spliced-locus shadow
                    // filters see every spliced locus on the chromosome.
                    chrom_pending_se_stranded.push(($key.1, ns, ne, nreads));
                } else {
                    let n_pa = nreads.iter().filter(|r| if $key.1 == '+' { r.polya_right } else { r.polya_left }).count();
                    let mapq_ok = if a.gtf.is_some() && a.novel_locus_min_mapq_frac > 0.0 {
                        let n_mq = nreads.iter().filter(|r| r.mapq > 0).count();
                        let n_mq_spliced = nreads.iter().filter(|r| r.mapq > 0 && r.blocks.len() > 1).count();
                        (n_mq as f64) >= a.novel_locus_min_mapq_frac * (nreads.len() as f64)
                            && (n_mq_spliced >= a.min_novel_locus_spliced || (a.min_novel_locus_spliced == 0 && n_mq >= 3))
                    } else {
                        true
                    };
                    let pass = mapq_ok
                        && nreads.len() >= a.min_novel_locus_reads
                        && nreads.len() >= a.min_reads
                        && (n_spliced >= a.min_novel_locus_spliced || (a.min_novel_locus_spliced == 0 && n_pa >= 3))
                        && !(opp_shadow_check && is_opposite_strand_rt_shadow($key.1, &nreads, &chrom_exon_bins));
                    if pass {
                        if collect_se && n_spliced > 0 {
                            if let Some(sum) = summarize_spliced_locus($key.1, &nreads) {
                                chrom_spliced_loci.push(sum);
                            }
                        }
                        let chrom_name = chroms[$key.0].clone();
                        let spec = LocusSpec {
                            id: format!("NL{}_{}_{}_{}_{}", n_novel_loci_built, chrom_name, $key.1, ns, ne),
                            chrom: chrom_name,
                            strand: $key.1,
                            start: ns,
                            end: ne,
                            transcripts: Vec::new(),
                        };
                        n_novel_loci_built += 1;
                        n_novel_assigned += nreads.len();
                        let sq = fetch_seq!(&spec, &nreads);
                        batch.push((spec, nreads, sq));
                        if batch.len() >= 64 {
                            flush_batch!();
                        }
                    }
                }
            }
        }};
    }
    macro_rules! flush_chrom_se {
        ($ci:expr) => {{
            if collect_se && (!chrom_pending_se_stranded.is_empty() || !chrom_unstranded_se.is_empty()) {
                let ci_val: usize = $ci;
                let cseq_opt = cur_chrom_seq
                    .as_ref()
                    .filter(|(cidx, _)| *cidx == ci_val)
                    .map(|(_, s)| s.as_slice());
                let accepted = resolve_chrom_se_islands(
                    std::mem::take(&mut chrom_pending_se_stranded),
                    std::mem::take(&mut chrom_unstranded_se),
                    &chrom_spliced_loci,
                    cseq_opt,
                    a.novel_locus_gap,
                    a.min_novel_locus_reads.max(a.min_reads),
                    a.gtf.is_some(),
                    a.novel_locus_min_mapq_frac,
                );
                for (st, ns, ne, nreads) in accepted {
                    if opp_shadow_check && is_opposite_strand_rt_shadow(st, &nreads, &chrom_exon_bins) {
                        continue;
                    }
                    let chrom_name = chroms[ci_val].clone();
                    let spec = LocusSpec {
                        id: format!("NL{}_{}_{}_{}_{}", n_novel_loci_built, chrom_name, st, ns, ne),
                        chrom: chrom_name,
                        strand: st,
                        start: ns,
                        end: ne,
                        transcripts: Vec::new(),
                    };
                    n_novel_loci_built += 1;
                    n_novel_assigned += nreads.len();
                    let sq = fetch_seq!(&spec, &nreads);
                    batch.push((spec, nreads, sq));
                    if batch.len() >= 64 {
                        flush_batch!();
                    }
                }
            }
            chrom_spliced_loci.clear();
            chrom_pending_se_stranded.clear();
            chrom_unstranded_se.clear();
            chrom_exon_bins[0].clear();
            chrom_exon_bins[1].clear();
        }};
    }

    let mut last_ref: Option<usize> = None;
    let bam_stats;
    {
        let mut handle = |mut r: AlignedRead| -> anyhow::Result<()> {
            n_seen += 1;
            if n_seen % 50_000 == 0 {
                sp.set_message(format!(
                    "{} reads · {} loci built",
                    crate::ui::fmt_int(n_seen as u64),
                    crate::ui::fmt_int(n_built as u64)
                ));
            }
            if r.polya_left { n_polya_left += 1; }
            if r.polya_right { n_polya_right += 1; }
            if r.polya_left || r.polya_right { n_polya_any += 1; }
            let ci = r.chrom_id;
            if only.is_some_and(|o| o != ci) {
                return Ok(());
            }
            let (rs, re) = r.span();
            if last_ref != Some(ci) {
                if let Some(prev) = last_ref {
                    retire_upto!((prev, '+'), i64::MAX);
                    retire_upto!((prev, '-'), i64::MAX);
                    if discover_novel_loci {
                        retire_novel!((prev, '+'));
                        retire_novel!((prev, '-'));
                    }
                    flush_chrom_se!(prev);
                }
                last_ref = Some(ci);
                if let Some(reader) = genome_reader.as_mut() {
                    load_chrom_seq_into_cache(reader, &contig_lens, &chroms[ci], ci, &mut cur_chrom_seq)?;
                }
            }
            retire_upto!((ci, '+'), rs);
            retire_upto!((ci, '-'), rs);

            let mut resolved = r.resolved_strand(params.ts_relative_to_read, params.library_forward);
            let had_tag_strand = r.strand(params.ts_relative_to_read).is_some();

            // P0.1 / P0.2: FASTA splice-dinucleotide strand inference for tagless spliced reads
            // and pre-locus antisense-flip (CT-AC) read reorientation (adapted from Confluence v2.1
            // `src/graph/hybrid.rs`, MIT License).
            if r.blocks.len() >= 2 {
                if let Some((_, cseq)) = cur_chrom_seq.as_ref().filter(|(cidx, _)| *cidx == ci) {
                    let (pos_c, pos_s, neg_c, neg_s) = score_read_introns(cseq, &r.blocks);
                    match resolved {
                        None => {
                            if pos_c > 0 && pos_s > neg_s + 0.4 {
                                resolved = Some('+');
                                r.xs = Some('+');
                                n_fasta_strand_inferred += 1;
                            } else if neg_c > 0 && neg_s > pos_s + 0.4 {
                                resolved = Some('-');
                                r.xs = Some('-');
                                n_fasta_strand_inferred += 1;
                            }
                        }
                        Some(st) => {
                            let (fwd_c, fwd_s, rev_c, rev_s, opp) = if st == '+' {
                                (pos_c, pos_s, neg_c, neg_s, '-')
                            } else {
                                (neg_c, neg_s, pos_c, pos_s, '+')
                            };
                            let should_flip = if antisense_contaminated {
                                rev_c > fwd_c && rev_s >= fwd_s + 2.0
                            } else {
                                rev_c >= 2 && fwd_c == 0 && rev_s >= fwd_s + 4.0
                            };
                            if should_flip {
                                resolved = Some(opp);
                                r.ts = None;
                                r.xs = Some(opp);
                                if opp == '-' {
                                    r.polya_right = false;
                                } else {
                                    r.polya_left = false;
                                }
                                n_antisense_reoriented += 1;
                            }
                        }
                    }
                }
            }
            if resolved.is_some() && !had_tag_strand {
                n_strand_gained += 1;
            }
            if opp_shadow_check {
                if let Some(st) = resolved {
                    let slot = usize::from(st == '-');
                    let bins = &mut chrom_exon_bins[slot];
                    for &(bs, be) in &r.blocks {
                        if be <= bs { continue; }
                        let b0 = bs >> 8;
                        let b1 = (be - 1) >> 8;
                        for b in b0..=b1 {
                            *bins.entry(b).or_insert(0) += 1;
                        }
                    }
                }
            }
            let strands: &[char] = match resolved {
                Some('+') => &['+'],
                Some(_) => &['-'],
                None => &['+', '-'],
            };
            let mut best: Option<(i64, usize)> = None;
            let mut n_cand = 0usize;
            let mut unstranded_cands: Vec<usize> = Vec::new();
            for &strand in strands {
                let key = (ci, strand);
                let Some(order) = by_key.get(&key) else { continue };
                let from = *cursor.get(&key).unwrap_or(&0);
                for &li in &order[from..] {
                    if loci[li].start >= re {
                        break;
                    }
                    if loci[li].end <= rs {
                        continue;
                    }
                    n_cand += 1;
                    if strands.len() == 2 {
                        unstranded_cands.push(li);
                    }
                    let ov = re.min(loci[li].end) - rs.max(loci[li].start);
                    // `>=`, not `>`: when two loci overlap the alignment equally the later one
                    // wins, matching the `max_by_key` this replaces.
                    if best.is_none_or(|(b, _)| ov >= b) {
                        best = Some((ov, li));
                    }
                }
            }
            // An alignment whose transcript strand is unknown is used when exactly one locus
            // can claim it; if multiple loci overlap its span (e.g. a mono-exon gene nested inside
            // an opposite-strand gene's intron), resolve cleanly when exactly one candidate locus
            // has annotated exonic overlap with the read's aligned blocks.
            if strands.len() == 2 && n_cand != 1 {
                if n_cand > 1 {
                    if let Some(winner) = disambiguate_unstranded_by_exons(&r.blocks, &unstranded_cands, &locus_exons) {
                        best = Some((1, winner));
                    } else {
                        return Ok(());
                    }
                } else {
                    // Unstranded read overlapping zero annotated loci: retain unspliced reads for
                    // de novo / unannotated SE absorption and exclusive-PAS orientation.
                    if collect_se && r.blocks.len() == 1 && (contig_lens.is_empty() || contig_lens.contains_key(chroms[ci].as_str())) {
                        chrom_unstranded_se.push(r);
                    }
                    return Ok(());
                }
            }
            if let Some((_, li)) = best {
                pending.entry(li).or_default().push(r);
                n_assigned += 1;
                peak_open = peak_open.max(pending.len());
            } else if discover_novel_loci && (contig_lens.is_empty() || contig_lens.contains_key(chroms[ci].as_str())) {
                if let Some(st) = resolved {
                    let nkey = (ci, st);
                    let flush_prev = novel_active
                        .get(&nkey)
                        .is_some_and(|&(_, cur_e, _)| rs > cur_e + a.novel_locus_gap);
                    if flush_prev {
                        retire_novel!(nkey);
                    }
                    let entry = novel_active.entry(nkey).or_insert_with(|| (rs, re, Vec::new()));
                    if rs < entry.0 { entry.0 = rs; }
                    if re > entry.1 { entry.1 = re; }
                    entry.2.push(r);
                }
            }
            Ok(())
        };
        let (_,stats)=isobath_reads::io::try_for_each_read_with_stats(&a.bam,a.min_mapq,polya_params,bgzf_threads,&mut handle).context("read bam")?;
        tracing::info!("{} alignments ({} skipped) in {:.1}s", n_seen, stats.skipped_total, t0.elapsed().as_secs_f64());
        bam_stats=stats;
    }
    if let Some(prev) = last_ref {
        retire_upto!((prev, '+'), i64::MAX);
        retire_upto!((prev, '-'), i64::MAX);
        if discover_novel_loci {
            retire_novel!((prev, '+'));
            retire_novel!((prev, '-'));
        }
        flush_chrom_se!(prev);
    }
    let keys: Vec<(usize, char)> = by_key.keys().copied().collect();
    for key in keys {
        retire_upto!(key, i64::MAX);
    }
    if discover_novel_loci {
        let nkeys: Vec<(usize, char)> = novel_active.keys().copied().collect();
        for nk in nkeys {
            retire_novel!(nk);
        }
    }
    flush_batch!();
    let elapsed = t0.elapsed().as_secs_f64();
    sp.finish_and_clear();
    let novel_note = if n_novel_loci_built > 0 {
        format!(" ({} unannotated)", crate::ui::fmt_int(n_novel_loci_built as u64))
    } else {
        String::new()
    };
    crate::ui::step_done(
        "Built locus graphs",
        &format!(
            "{} loci{novel_note} from {} reads ({:.1}% assigned, {})",
            crate::ui::fmt_int(n_built as u64),
            crate::ui::fmt_int(n_seen as u64),
            100.0 * n_assigned as f64 / n_seen.max(1) as f64,
            crate::ui::fmt_secs(elapsed),
        ),
    );
    tracing::info!(
        "{} alignments assigned to loci ({:.1}%); built {} loci in {:.1}s (at most {} loci open at once)",
        n_assigned,
        100.0 * n_assigned as f64 / n_seen.max(1) as f64,
        n_built,
        elapsed,
        peak_open
    );
    if let Some(w) = out {
        w.finish().context("finish locus output")?;
    }
    st.flush().context("flush locus statistics")?;
    let summary = serde_json::json!({"junction_correction":{"enabled":a.junction_correction_tol>0,"tolerance":a.junction_correction_tol,"support_ratio":a.junction_correction_ratio,
        "minimum_source_reads":2,"support_scope":"original_locus_assigned_primary_mapped_reads_before_any_site_snapping",
        "application":"one_original_whole_intron_mapping_per_occurrence; whole_read_revert_on_invalid_geometry; external_ends_unchanged",
        "conditioning":"graph_likelihood_and_calibration_use_corrected_classes; raw_BAM_and_locus_assignment_unchanged",
        "mapped_junctions":correction_totals[0],"corrected_reads_before_snap":correction_totals[1],"corrected_junctions_before_snap":correction_totals[2],
        "corrected_reads_accepted":correction_totals[3],"corrected_junctions_accepted":correction_totals[4],"geometry_reverted_reads":correction_totals[5],
        "geometry_reverted_junctions":correction_totals[6],"raw_locus_reads_examined":correction_totals[7]},"annotation_loci_missing_bam_contigs":loci_missing_bam_contigs,"missing_bam_contigs":missing_contigs,"loci_built":n_built,"novel_loci_built":n_novel_loci_built,"novel_loci_reads":n_novel_assigned,"retained_alignments_seen":n_seen,"alignments_assigned":n_assigned,"peak_open_loci":peak_open,
        "mapq":{"min_mapq":a.min_mapq,"secondary_and_supplementary_excluded":true,"mapq0_primary_reads_assigned":total_mapq0},
        "polya":{"detector":"alignment_adjacent_clip_window","window_bp":30,"min_clip":polya_params.min_clip,"min_frac":polya_params.min_frac,
            "reads_with_polya_right":n_polya_right,"reads_with_polyt_left":n_polya_left,"reads_with_polya_or_polyt":n_polya_any,
            "fraction_polya_right":n_polya_right as f64/n_seen.max(1) as f64,"fraction_polyt_left":n_polya_left as f64/n_seen.max(1) as f64,
            "fraction_polya_or_polyt":n_polya_any as f64/n_seen.max(1) as f64},
        "strand_inference":{"library_orientation":a.library_orientation,"reads_strand_gained_without_ts":n_strand_gained,
            "fraction_strand_gained_without_ts":n_strand_gained as f64/n_seen.max(1) as f64,
            "reads_fasta_splice_strand_inferred":n_fasta_strand_inferred,
            "reads_antisense_reoriented":n_antisense_reoriented,
            "probe_antisense_flip_junc_frac":antisense_flip_junc_frac,
            "probe_noncanon_junc_frac":noncanon_junc_frac,
            "library_antisense_contaminated":antisense_contaminated,
            "library_noncanon_noise":library_noncanon_noise},
        "in_memory_handoff":inmem_loci.is_some(),
        "junction_reconciliation":{"slide_equivalent":a.slide_equivalent && a.genome.is_some(),"annot_snap_tol":a.annot_snap_tol,"min_intron":a.min_intron},"bam_filtering":bam_stats});
    Ok((summary, inmem_loci))
}

#[cfg(test)]
mod correction_cli_tests {
    use clap::Parser;
    #[test]
    fn correction_numeric_contract_is_shared_by_build_and_assemble() {
        for command in ["build-loci","assemble"] {
            let mut argv=vec!["isobath",command,"--bam","reads.bam","--gtf","ann.gtf"];
            if command=="assemble" {argv.extend(["--genome","ref.fa","--out-dir","out","--preset","ont"]);} else {argv.extend(["--out","loci.jsonl","--stats","stats.tsv"]);}
            for (flag,value,valid) in [("--junction-correction-tol","0",true),("--junction-correction-tol","10",true),
                ("--junction-correction-tol","-1",false),("--junction-correction-ratio","5",true),
                ("--junction-correction-ratio","NaN",false),("--junction-correction-ratio","inf",false),
                ("--junction-correction-ratio","1",false),("--junction-correction-ratio","0",false)] {
                let mut args=argv.clone();args.extend([flag,value]);
                let ok=match crate::Cli::try_parse_from(args) {
                    Ok(cli)=>match cli.cmd {crate::Cmd::BuildLoci(a)=>a.validate().is_ok(),crate::Cmd::Assemble(a)=>a.validate().is_ok(),_=>unreachable!()},
                    Err(_)=>false,
                };
                assert_eq!(ok,valid,"{command} {flag} {value}");
            }
        }
    }
}

/// Precompute sorted, merged annotated exon intervals per locus for exonic-overlap strand
/// disambiguation on unstranded reads overlapping multiple locus spans.
fn build_locus_exons(loci: &[LocusSpec], transcripts: &[isobath_reads::io::Transcript]) -> Vec<Vec<(i64, i64)>> {
    loci.iter().map(|l| {
        let mut ivs: Vec<(i64, i64)> = Vec::new();
        for &ti in &l.transcripts {
            ivs.extend_from_slice(&transcripts[ti].exons);
        }
        ivs.sort_unstable();
        let mut merged: Vec<(i64, i64)> = Vec::with_capacity(ivs.len());
        for (s, e) in ivs {
            if let Some(last) = merged.last_mut() {
                if s <= last.1 {
                    if e > last.1 { last.1 = e; }
                    continue;
                }
            }
            merged.push((s, e));
        }
        merged
    }).collect()
}

/// Resolve an unstranded read overlapping multiple locus spans when exactly one candidate locus
/// has positive annotated exonic overlap with the read's aligned blocks.
fn disambiguate_unstranded_by_exons(
    blocks: &[(i64, i64)],
    cands: &[usize],
    locus_exons: &[Vec<(i64, i64)>],
) -> Option<usize> {
    let mut winner: Option<usize> = None;
    let mut n_exonic = 0usize;
    for &li in cands {
        let exs = &locus_exons[li];
        let mut ov = 0i64;
        for &(bs, be) in blocks {
            let mut idx = exs.partition_point(|x| x.1 <= bs);
            while idx < exs.len() && exs[idx].0 < be {
                ov += be.min(exs[idx].1) - bs.max(exs[idx].0);
                idx += 1;
            }
        }
        if ov > 0 {
            n_exonic += 1;
            winner = Some(li);
            if n_exonic > 1 {
                return None;
            }
        }
    }
    if n_exonic == 1 { winner } else { None }
}

#[cfg(test)]
mod platform_preset_tests {
    use super::Args;
    use clap::{CommandFactory, FromArgMatches};

    // Resolve a build-loci argv exactly as main.rs does: parse to ArgMatches, then apply the
    // per-platform preset only to fields the command line did not set (ValueSource::CommandLine).
    fn resolve(argv: &[&str]) -> Args {
        let m = crate::Cli::command().get_matches_from(argv);
        let mut cli = crate::Cli::from_arg_matches(&m).unwrap();
        let (name, sub) = m.subcommand().unwrap();
        assert_eq!(name, "build-loci");
        let given = |f: &str| sub.value_source(f) == Some(clap::parser::ValueSource::CommandLine);
        if let crate::Cmd::BuildLoci(a) = &mut cli.cmd { a.apply_preset_and_platform(&given); }
        let crate::Cmd::BuildLoci(a) = cli.cmd else { unreachable!() };
        a
    }

    #[test]
    fn modern_presets_enable_v03_splice_calibration_and_allow_overrides() {
        let base = ["isobath", "build-loci", "--bam", "r.bam", "--gtf", "a.gtf",
            "--out", "o.jsonl", "--stats", "s.tsv"];
        for p in ["pacbio", "ont", "ont-drna"] {
            let mut v = base.to_vec();
            v.extend(["--preset", p]);
            let a = resolve(&v);
            assert_eq!(a.annot_snap_tol, 0);
            assert!(a.mend_junctions);
            assert!(a.splice_cal);
            assert!(a.rescue_tails);
            assert!(a.novel_terminal_end_fallback);
            assert!((a.novel_locus_min_mapq_frac - 0.5).abs() < 1e-12);
        }
        let mut v = base.to_vec();
        v.extend(["--preset", "ont", "--mend-junctions", "false", "--splice-cal", "false",
            "--rescue-tails", "false", "--annot-snap-tol", "10", "--novel-locus-min-mapq-frac", "0.0"]);
        let a = resolve(&v);
        assert_eq!(a.annot_snap_tol, 10);
        assert!(!a.mend_junctions);
        assert!(!a.splice_cal);
        assert!(!a.rescue_tails);
        assert_eq!(a.novel_locus_min_mapq_frac, 0.0);
    }

    #[test]
    fn platform_presets_resolve_per_platform_and_explicit_wins() {
        let base = ["isobath", "build-loci", "--bam", "r.bam", "--gtf", "a.gtf",
            "--out", "o.jsonl", "--stats", "s.tsv"];
        // pacbio preset: read-anchored ends, annot-snap 2, R2 build recipe overhang 50 / jc-tol 0.
        let mut v = base.to_vec(); v.extend(["--platform", "pacbio"]);
        let a = resolve(&v);
        assert_eq!(a.end_anchor, "read-anchored");
        assert_eq!(a.annot_snap_tol, 2);
        assert_eq!(a.end_overhang_tol, 50);
        assert_eq!(a.junction_correction_tol, 0);
        // ont preset: ont-anchored ends, annot-snap 10, R2 build recipe overhang 20 / jc-tol 10.
        let mut v = base.to_vec(); v.extend(["--platform", "ont"]);
        let a = resolve(&v);
        assert_eq!(a.end_anchor, "ont-anchored");
        assert_eq!(a.annot_snap_tol, 10);
        assert_eq!(a.end_overhang_tol, 20);
        assert_eq!(a.junction_correction_tol, 10);
        // Explicit flags override the preset, even when set to a raw default value.
        let mut v = base.to_vec();
        v.extend(["--platform", "pacbio", "--annot-snap-tol", "7", "--end-anchor", "legacy",
            "--end-overhang-tol", "0", "--junction-correction-tol", "3"]);
        let a = resolve(&v);
        assert_eq!(a.end_anchor, "legacy");
        assert_eq!(a.annot_snap_tol, 7);
        assert_eq!(a.end_overhang_tol, 0);
        assert_eq!(a.junction_correction_tol, 3);
        // No platform: raw advanced defaults untouched (annot-snap-only, no overhang / jc-tol).
        let a = resolve(&base);
        assert_eq!(a.end_anchor, "legacy");
        assert_eq!(a.annot_snap_tol, 10);
        assert_eq!(a.end_overhang_tol, 0);
        assert_eq!(a.junction_correction_tol, 0);
    }

    #[test]
    fn unstranded_intron_nested_mono_exon_resolves_to_unique_exonic_locus() {
        use isobath_reads::io::Transcript;
        // Locus 0 (-): spliced gene with intron [2000, 8000).
        // Locus 1 (+): mono-exon gene nested strictly inside the intron at [4000, 4500).
        let txs = vec![
            Transcript { id: "t_host".into(), gene: "g_host".into(), chrom: "chr1".into(), strand: '-', exons: vec![(1000, 2000), (8000, 9000)] },
            Transcript { id: "t_nest".into(), gene: "g_nest".into(), chrom: "chr1".into(), strand: '+', exons: vec![(4000, 4500)] },
        ];
        let loci = isobath_locus::cluster_loci(&txs);
        let lex = super::build_locus_exons(&loci, &txs);
        let cands: Vec<usize> = (0..loci.len()).collect();
        let nest_li = loci.iter().position(|l| l.strand == '+').unwrap();
        // Unspliced read on the nested mono-exon overlaps both locus spans, but exons of only locus nest_li.
        assert_eq!(super::disambiguate_unstranded_by_exons(&[(4050, 4480)], &cands, &lex), Some(nest_li));
        // Read spanning both an exon of host and the nested exon remains ambiguous.
        assert_eq!(super::disambiguate_unstranded_by_exons(&[(1500, 4200)], &cands, &lex), None);
        // Purely intronic read with zero exonic overlap on either strand remains unassigned.
        assert_eq!(super::disambiguate_unstranded_by_exons(&[(2500, 3000)], &cands, &lex), None);
    }

    #[test]
    fn fasta_splice_dinucleotide_scoring_and_antisense_flip_detection() {
        // Construct a 500 bp synthetic chromosome containing two `+`-strand GT-AG introns
        // [100..200) and [250..350), and one `-`-strand CT-AC intron [380..450).
        let mut seq = vec![b'A'; 500];
        // Intron 1 (+): GT at 100..102, AG at 198..200
        seq[100] = b'G'; seq[101] = b'T'; seq[198] = b'A'; seq[199] = b'G';
        // Intron 2 (+): GC at 250..252, AG at 348..350
        seq[250] = b'G'; seq[251] = b'C'; seq[348] = b'A'; seq[349] = b'G';
        let blocks = [(50, 100), (200, 250), (350, 400)];
        let (pc, ps, nc, ns) = super::score_read_introns(&seq, &blocks);
        assert_eq!((pc, nc), (2, 0));
        assert!((ps - 3.5).abs() < 1e-9 && ns == 0.0);

        // Reverse-strand CT-AC intron: CT at 380..382, AC at 448..450
        seq[380] = b'C'; seq[381] = b'T'; seq[448] = b'A'; seq[449] = b'C';
        let (pc2, ps2, nc2, ns2) = super::score_read_introns(&seq, &[(360, 380), (450, 490)]);
        assert_eq!((pc2, nc2), (0, 1));
        assert!(ps2 == 0.0 && (ns2 - 2.5).abs() < 1e-9);
    }

    #[test]
    fn se_island_absorption_pas_orientation_and_shadow_filtering() {
        use isobath_reads::io::AlignedRead;
        let mk = |s: i64, e: i64, pa_r: bool, pa_l: bool| AlignedRead {
            chrom_id: 0, is_reverse: false, ts: None, xs: None,
            blocks: vec![(s, e)], mapq: 60, clip_left: 0, clip_right: 0,
            polya_left: pa_l, polya_right: pa_r,
            clip_left_seq: vec![], clip_right_seq: vec![],
            end_left_seq: vec![], end_right_seq: vec![], intron_flanks: vec![],
        };
        // 3000 bp chromosome with canonical PAS AATAAA at 1470..1476 (24 bp upstream of + TES=1500)
        // and an A-tract at 2501..2511 (downstream of a fake priming site at 2500, no PAS).
        let mut cseq = vec![b'C'; 3000];
        cseq[1470..1476].copy_from_slice(b"AATAAA");
        cseq[2501..2511].copy_from_slice(b"AAAAAAAAAA");

        // 1) 4 unstranded reads spanning [1000, 1500) -> oriented `+` by exclusive AATAAA PAS!
        // 2) 5 unstranded reads spanning [2000, 2500) -> rejected (no PAS, downstream A-tract!).
        let mut unstranded = Vec::new();
        for _ in 0..4 { unstranded.push(mk(1000, 1500, false, false)); }
        for _ in 0..5 { unstranded.push(mk(2000, 2500, false, false)); }

        // 3) 2 stranded poly(A) seeds at [200, 600) + 3 unstranded reads overlapping -> absorbed (n=5 -> kept!)
        let stranded = vec![('+', 200, 600, vec![mk(200, 600, true, false), mk(210, 598, true, false)])];
        for _ in 0..3 { unstranded.push(mk(205, 595, false, false)); }

        // 4) Stranded SE island at [1600, 1900) nested inside a 100-read spliced host intron [1550, 1950) -> filtered!
        let mut stranded_all = stranded;
        stranded_all.push(('+', 1600, 1900, vec![
            mk(1600, 1900, true, false), mk(1605, 1900, true, false),
            mk(1610, 1900, true, false), mk(1602, 1900, true, false),
        ]));
        let spliced_hosts = vec![super::SplicedLocusSummary {
            strand: '+',
            exons: vec![(1500, 1550), (1950, 2000)],
            introns: vec![(1550, 1950)],
            n_reads: 100,
        }];

        let kept = super::resolve_chrom_se_islands(
            stranded_all, unstranded, &spliced_hosts, Some(&cseq), 0, 2, false, 0.0,
        );
        assert_eq!(kept.len(), 2, "expected absorbed poly(A) SE [200,600) and PAS-oriented SE [1000,1500), got {:?}", kept.iter().map(|x| (x.0, x.1, x.2, x.3.len())).collect::<Vec<_>>());
        assert!(kept.iter().any(|x| x.0 == '+' && x.1 == 200 && x.2 == 600 && x.3.len() == 5));
        assert!(kept.iter().any(|x| x.0 == '+' && x.1 == 1000 && x.2 == 1500 && x.3.len() == 4));
    }

    #[test]
    fn opposite_strand_rt_shadow_filters_trace_antisense_while_protecting_real_lncrnas() {
        use isobath_reads::io::AlignedRead;
        let mk = |s: i64, e: i64| AlignedRead {
            chrom_id: 0, is_reverse: false, ts: Some('-'), xs: None,
            blocks: vec![(s, e)], mapq: 60, clip_left: 0, clip_right: 0,
            polya_left: false, polya_right: false,
            clip_left_seq: vec![], clip_right_seq: vec![],
            end_left_seq: vec![], end_right_seq: vec![], intron_flanks: vec![],
        };
        let mut bins: [rustc_hash::FxHashMap<i64, u32>; 2] = Default::default();
        // Sense '+' gene has 500x coverage across bins covering [1000..2000).
        for b in (1000 >> 8)..=((1999) >> 8) {
            bins[0].insert(b, 500);
        }
        // 5 antisense '-' reads (1.0% < 2.0%, < 15 reads) -> shadow!
        let shadow = vec![mk(1100, 1800); 5];
        assert!(super::is_opposite_strand_rt_shadow('-', &shadow, &bins));
        // 12 antisense '-' reads (2.4% >= 2.0%) -> real antisense lncRNA, protected!
        let real_as = vec![mk(1100, 1800); 12];
        assert!(!super::is_opposite_strand_rt_shadow('-', &real_as, &bins));
        // 15 antisense '-' reads even opposite 2000x sense -> protected!
        for b in (1000 >> 8)..=((1999) >> 8) {
            bins[0].insert(b, 2000);
        }
        let real_deep = vec![mk(1100, 1800); 15];
        assert!(!super::is_opposite_strand_rt_shadow('-', &real_deep, &bins));
    }
}

/// Load a full chromosome's uppercase sequence into `cache` once per chromosome during the
/// coordinate-sorted BAM sweep.
fn load_chrom_seq_into_cache(
    reader: &mut noodles::fasta::io::IndexedReader<noodles::fasta::io::BufReader<File>>,
    contig_lens: &FxHashMap<String, i64>,
    chrom: &str,
    ci: usize,
    cache: &mut Option<(usize, Vec<u8>)>,
) -> anyhow::Result<()> {
    if cache.as_ref().is_some_and(|(c, _)| *c == ci) {
        return Ok(());
    }
    // Release the previous chromosome's buffer before loading the next chromosome.
    *cache = None;
    let Some(&clen) = contig_lens.get(chrom) else {
        return Ok(());
    };
    if clen <= 0 {
        return Ok(());
    }
    let s = noodles::core::Position::try_from(1usize).unwrap();
    let e = noodles::core::Position::try_from(clen as usize).unwrap();
    let rec = reader
        .query(&noodles::core::Region::new(chrom, s..=e))
        .with_context(|| format!("load chromosome {chrom} ({clen} bp) from supplied genome FASTA"))?;
    let mut seq: Vec<u8> = rec.sequence().as_ref().to_vec();
    drop(rec);
    seq.make_ascii_uppercase();
    *cache = Some((ci, seq));
    Ok(())
}

/// Score a single intron `[d, a)` (0-based half-open) on `strand` (`+` or `-`) using genomic
/// splice-site dinucleotides (`GT-AG` = 2.5, `GC-AG` = 1.0, `AT-AC` = 0.5; adapted from
/// Confluence v2.1 `src/graph/hybrid.rs`, MIT License).
#[inline]
fn intron_motif_score(cseq: &[u8], d: i64, a: i64, strand: char) -> f64 {
    if d < 0 || a - d < 4 || (a as usize) > cseq.len() {
        return 0.0;
    }
    let du = d as usize;
    let au = a as usize;
    let left = (cseq[du], cseq[du + 1]);
    let right = (cseq[au - 2], cseq[au - 1]);
    if strand == '+' {
        match (left, right) {
            ((b'G', b'T'), (b'A', b'G')) => 2.5,
            ((b'G', b'C'), (b'A', b'G')) => 1.0,
            ((b'A', b'T'), (b'A', b'C')) => 0.5,
            _ => 0.0,
        }
    } else {
        match (left, right) {
            ((b'C', b'T'), (b'A', b'C')) => 2.5,
            ((b'C', b'T'), (b'G', b'C')) => 1.0,
            ((b'G', b'T'), (b'A', b'T')) => 0.5,
            _ => 0.0,
        }
    }
}

/// Score every intron of a spliced read on `+` and `-` strands, returning
/// `(pos_canon_count, pos_score, neg_canon_count, neg_score)`.
fn score_read_introns(cseq: &[u8], blocks: &[(i64, i64)]) -> (usize, f64, usize, f64) {
    let (mut pc, mut ps, mut nc, mut ns) = (0usize, 0.0f64, 0usize, 0.0f64);
    for w in blocks.windows(2) {
        let (d, a) = (w[0].1, w[1].0);
        let sp = intron_motif_score(cseq, d, a, '+');
        let sn = intron_motif_score(cseq, d, a, '-');
        if sp >= 0.5 { pc += 1; }
        if sn >= 0.5 { nc += 1; }
        ps += sp;
        ns += sn;
    }
    (pc, ps, nc, ns)
}

/// Pass-1 library splice-strand contamination probe (adapted from Confluence v2.1
/// `src/sketch/long_read.rs`, MIT License). Samples up to 4,000 primary spliced reads and returns
/// `(antisense_flip_junc_frac, noncanon_junc_frac, antisense_contaminated, library_noncanon_noise)`.
#[allow(clippy::too_many_arguments)]
fn probe_library_splice_strand(
    bam: &std::path::Path,
    min_mapq: u8,
    chroms: &[String],
    contig_lens: &FxHashMap<String, i64>,
    reader: &mut noodles::fasta::io::IndexedReader<noodles::fasta::io::BufReader<File>>,
    cache: &mut Option<(usize, Vec<u8>)>,
    ts_relative: bool,
    library_forward: bool,
) -> anyhow::Result<(f64, f64, bool, bool)> {
    const MAX_PROBE_SPLICED: usize = 4_000;
    let sampled = isobath_reads::io::sample_spliced_reads_for_strand_probe(bam, min_mapq, MAX_PROBE_SPLICED)?;
    if sampled.is_empty() {
        return Ok((0.0, 0.0, false, false));
    }
    let (mut n_juncs, mut n_noncanon, mut n_rev_flip) = (0usize, 0usize, 0usize);
    for sr in &sampled {
        let strand = if let Some(ts) = sr.ts {
            let same = ts == '+';
            let read_fwd = !sr.is_reverse;
            let fwd = if ts_relative { same == read_fwd } else { same };
            Some(if fwd { '+' } else { '-' })
        } else if let Some(xs) = sr.xs {
            Some(xs)
        } else if library_forward {
            Some(if sr.is_reverse { '-' } else { '+' })
        } else {
            None
        };
        let Some(st) = strand else { continue };
        let Some(cname) = chroms.get(sr.chrom_id) else { continue };
        load_chrom_seq_into_cache(reader, contig_lens, cname, sr.chrom_id, cache)?;
        let Some((_, cseq)) = cache.as_ref().filter(|(c, _)| *c == sr.chrom_id) else { continue };
        let opp = if st == '+' { '-' } else { '+' };
        for w in sr.blocks.windows(2) {
            let (d, a) = (w[0].1, w[1].0);
            if d < 0 || a - d < 4 || (a as usize) > cseq.len() {
                continue;
            }
            n_juncs += 1;
            let fwd_lo = intron_motif_score(cseq, d, a, st);
            let rev_lo = intron_motif_score(cseq, d, a, opp);
            if fwd_lo < 0.5 {
                n_noncanon += 1;
                if rev_lo >= 0.5 {
                    n_rev_flip += 1;
                }
            }
        }
    }
    if n_juncs == 0 {
        return Ok((0.0, 0.0, false, false));
    }
    let flip_frac = n_rev_flip as f64 / n_juncs as f64;
    let nc_frac = n_noncanon as f64 / n_juncs as f64;
    let contaminated = n_juncs >= 50 && flip_frac >= 0.05;
    let noncanon_noise = n_juncs >= 50 && (nc_frac >= 0.08 || flip_frac >= 0.05);
    Ok((flip_frac, nc_frac, contaminated, noncanon_noise))
}

/// Compact per-chromosome summary of a spliced locus for unannotated SE shadow filtering.
struct SplicedLocusSummary {
    strand: char,
    exons: Vec<(i64, i64)>,
    introns: Vec<(i64, i64)>,
    n_reads: usize,
}

fn summarize_spliced_locus(strand: char, reads: &[AlignedRead]) -> Option<SplicedLocusSummary> {
    let n_spliced = reads.iter().filter(|r| r.blocks.len() > 1).count();
    if n_spliced == 0 {
        return None;
    }
    let mut exons: Vec<(i64, i64)> = Vec::new();
    let mut intron_counts: FxHashMap<(i64, i64), usize> = FxHashMap::default();
    for r in reads {
        if r.blocks.len() > 1 {
            exons.extend_from_slice(&r.blocks);
            for w in r.blocks.windows(2) {
                *intron_counts.entry((w[0].1, w[1].0)).or_insert(0) += 1;
            }
        }
    }
    exons.sort_unstable();
    let mut merged: Vec<(i64, i64)> = Vec::new();
    for (s, e) in exons {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                if e > last.1 { last.1 = e; }
                continue;
            }
        }
        merged.push((s, e));
    }
    let mut introns: Vec<(i64, i64)> = intron_counts
        .into_iter()
        .filter(|&(_, c)| c >= 2 || n_spliced < 4)
        .map(|(j, _)| j)
        .collect();
    introns.sort_unstable();
    Some(SplicedLocusSummary { strand, exons: merged, introns, n_reads: reads.len() })
}

/// Compute modal coordinate within `±tol` bp and fraction of values inside that window.
fn modal_end_and_conc(ends: &[i64], tol: i64) -> (i64, f64) {
    if ends.is_empty() {
        return (0, 0.0);
    }
    let mut sorted = ends.to_vec();
    sorted.sort_unstable();
    let (mut best_cnt, mut best_lo, mut best_hi) = (0usize, 0usize, 0usize);
    let mut r = 0usize;
    for l in 0..sorted.len() {
        while r < sorted.len() && sorted[r] - sorted[l] <= 2 * tol {
            r += 1;
        }
        let cnt = r - l;
        if cnt > best_cnt {
            best_cnt = cnt;
            best_lo = l;
            best_hi = r;
        }
    }
    let modal = sorted[best_lo + (best_hi - best_lo) / 2];
    let conc = best_cnt as f64 / sorted.len() as f64;
    (modal, conc)
}

/// Score upstream PAS hexamers in `[-50, +10]` around a 3' end `tes` on `strand` (`+` or `-`):
/// `2.0` for canonical `AATAAA`/`ATTAAA`, `1.0` for common near-canonical `AGTAAA`/`TATAAA`,
/// `0.0` otherwise.
fn pas_score_at_tes(cseq: &[u8], tes: i64, strand: char) -> f64 {
    let (lo, hi) = if strand == '+' {
        ((tes - 50).max(0) as usize, ((tes + 10) as usize).min(cseq.len()))
    } else {
        ((tes - 10).max(0) as usize, ((tes + 50) as usize).min(cseq.len()))
    };
    if hi < lo + 6 {
        return 0.0;
    }
    let win = &cseq[lo..hi];
    let mut best = 0.0f64;
    for h in win.windows(6) {
        let sc = if strand == '+' {
            match h {
                b"AATAAA" | b"ATTAAA" => 2.0,
                b"AGTAAA" | b"TATAAA" => 1.0,
                _ => 0.0,
            }
        } else {
            // Reverse complements of AATAAA, ATTAAA, AGTAAA, TATAAA
            match h {
                b"TTTATT" | b"TTTAAT" => 2.0,
                b"TTTACT" | b"TTTATA" => 1.0,
                _ => 0.0,
            }
        };
        if sc > best {
            best = sc;
        }
    }
    best
}

/// True if the 12 bp genomic window immediately downstream of `tes` on `strand` is an A-rich
/// internal-priming tract (`>= 7` A's, or `>= 6` contiguous A's, on the transcript strand).
fn downstream_atract(cseq: &[u8], tes: i64, strand: char) -> bool {
    let (lo, hi, target) = if strand == '+' {
        (tes.max(0) as usize, ((tes + 12) as usize).min(cseq.len()), b'A')
    } else {
        ((tes - 12).max(0) as usize, (tes.max(0) as usize).min(cseq.len()), b'T')
    };
    if hi <= lo {
        return false;
    }
    let win = &cseq[lo..hi];
    let mut total = 0usize;
    let (mut run, mut max_run) = (0usize, 0usize);
    for &b in win {
        if b == target {
            total += 1;
            run += 1;
            if run > max_run { max_run = run; }
        } else {
            run = 0;
        }
    }
    total >= 7 || max_run >= 6
}

/// Resolve chromosome-level unannotated Single-Exon (SE) islands: absorb unstranded cDNA reads
/// into poly(A)-seeded stranded islands, orient remaining intergenic unstranded islands via
/// exclusive upstream canonical PAS, and filter internal-priming and spliced-locus shadow artifacts
/// (adapted from Confluence v2.1 `src/graph/hybrid.rs::build_pure_lr_single_exon_loci`, MIT License).
#[allow(clippy::too_many_arguments)]
fn resolve_chrom_se_islands(
    mut stranded: Vec<(char, i64, i64, Vec<AlignedRead>)>,
    mut unstranded: Vec<AlignedRead>,
    spliced_hosts: &[SplicedLocusSummary],
    cseq: Option<&[u8]>,
    gap: i64,
    min_reads: usize,
    is_guided: bool,
    novel_locus_min_mapq_frac: f64,
) -> Vec<(char, i64, i64, Vec<AlignedRead>)> {
    // 1. Absorb unstranded unspliced reads into overlapping stranded SE islands when one strand
    //    dominates >= 2:1 (ov >= 30% of read length or >= 150 bp).
    stranded.sort_by_key(|x| (x.1, x.2));
    let mut leftover_unstranded: Vec<AlignedRead> = Vec::new();
    for u in unstranded.drain(..) {
        let (us, ue) = u.span();
        let ulen = (ue - us).max(1);
        let (mut pos_sup, mut neg_sup) = (0usize, 0usize);
        let mut best_pos: Option<(i64, usize)> = None;
        let mut best_neg: Option<(i64, usize)> = None;
        for (idx, &(st, ns, ne, ref nr)) in stranded.iter().enumerate() {
            if ns >= ue { break; }
            if ne <= us { continue; }
            let ov = ue.min(ne) - us.max(ns);
            if ov >= 150 || (ov as f64) >= 0.30 * (ulen as f64) {
                if st == '+' {
                    pos_sup += nr.len();
                    if best_pos.is_none_or(|(b, _)| ov > b) { best_pos = Some((ov, idx)); }
                } else {
                    neg_sup += nr.len();
                    if best_neg.is_none_or(|(b, _)| ov > b) { best_neg = Some((ov, idx)); }
                }
            }
        }
        let target_idx = if pos_sup > 0 && pos_sup >= 2 * neg_sup {
            best_pos.map(|x| x.1)
        } else if neg_sup > 0 && neg_sup >= 2 * pos_sup {
            best_neg.map(|x| x.1)
        } else {
            None
        };
        if let Some(idx) = target_idx {
            let item = &mut stranded[idx];
            if us < item.1 { item.1 = us; }
            if ue > item.2 { item.2 = ue; }
            item.3.push(u);
        } else {
            leftover_unstranded.push(u);
        }
    }

    // 2. Cluster remaining unstranded unspliced reads and orient via exclusive upstream canonical PAS.
    if let Some(seq) = cseq {
        leftover_unstranded.sort_by_key(|r| r.span());
        let mut cur_s = 0i64;
        let mut cur_e = 0i64;
        let mut cur_reads: Vec<AlignedRead> = Vec::new();
        let mut orient_cluster = |cs: i64, ce: i64, reads: Vec<AlignedRead>| {
            if reads.len() < 4 || ce - cs < 200 {
                return;
            }
            let ends_pos: Vec<i64> = reads.iter().map(|r| r.span().1).collect();
            let ends_neg: Vec<i64> = reads.iter().map(|r| r.span().0).collect();
            let (tes_p, _) = modal_end_and_conc(&ends_pos, 50);
            let (tes_n, _) = modal_end_and_conc(&ends_neg, 50);
            let pas_p = pas_score_at_tes(seq, tes_p, '+');
            let pas_n = pas_score_at_tes(seq, tes_n, '-');
            let n = reads.len();
            let oriented = if (pas_p >= 2.0 && pas_n == 0.0) || (n >= 20 && pas_p >= 1.0 && pas_n == 0.0) {
                Some('+')
            } else if (pas_n >= 2.0 && pas_p == 0.0) || (n >= 20 && pas_n >= 1.0 && pas_p == 0.0) {
                Some('-')
            } else {
                None
            };
            if let Some(st) = oriented {
                stranded.push((st, cs, ce, reads));
            }
        };
        for u in leftover_unstranded {
            let (us, ue) = u.span();
            if !cur_reads.is_empty() && us > cur_e + gap {
                let take = std::mem::take(&mut cur_reads);
                orient_cluster(cur_s, cur_e, take);
            }
            if cur_reads.is_empty() {
                cur_s = us;
                cur_e = ue;
            } else if ue > cur_e {
                cur_e = ue;
            }
            cur_reads.push(u);
        }
        if !cur_reads.is_empty() {
            orient_cluster(cur_s, cur_e, cur_reads);
        }
    }

    // 3. Apply SE quality, internal-priming, and same-strand spliced-locus shadow filters.
    let mut accepted = Vec::new();
    for (st, ns, ne, nreads) in stranded {
        let n = nreads.len();
        if n < min_reads || ne - ns < 200 {
            continue;
        }
        if is_guided && novel_locus_min_mapq_frac > 0.0 {
            let n_mq = nreads.iter().filter(|r| r.mapq > 0).count();
            if (n_mq as f64) < novel_locus_min_mapq_frac * (n as f64) || n_mq < 3 {
                continue;
            }
        }
        let n_pa = nreads.iter().filter(|r| if st == '+' { r.polya_right } else { r.polya_left }).count();
        let ends: Vec<i64> = nreads.iter().map(|r| if st == '+' { r.span().1 } else { r.span().0 }).collect();
        let (tes, tes_conc) = modal_end_and_conc(&ends, 50);
        let pas_sc = cseq.map_or(0.0, |s| pas_score_at_tes(s, tes, st));
        let has_canon_pas = pas_sc >= 2.0;
        let atract_no_pas = cseq.is_some_and(|s| !has_canon_pas && downstream_atract(s, tes, st));
        if atract_no_pas {
            continue;
        }
        let conc_ok = tes_conc >= 0.25 || n_pa >= 2 || (has_canon_pas && tes_conc >= 0.15);
        let sup_ok = n >= 4 || (n >= 3 && (n_pa >= 2 || has_canon_pas));
        if !conc_ok || !sup_ok {
            continue;
        }

        // Spliced-intron pre-mRNA shadow & spliced-exon fragment filters against same-strand hosts.
        let mut max_intron_host_sup = 0usize;
        let mut max_exon_host_sup = 0usize;
        for h in spliced_hosts {
            if h.strand != st { continue; }
            if h.introns.iter().any(|&(id, ia)| id <= ns && ne <= ia) {
                max_intron_host_sup = max_intron_host_sup.max(h.n_reads);
            }
            if h.exons.iter().any(|&(es, ee)| es < ne && ns < ee) {
                max_exon_host_sup = max_exon_host_sup.max(h.n_reads);
            }
        }
        if max_intron_host_sup > 0 {
            let shadow_override = n >= 10
                && (n_pa >= 2 || has_canon_pas)
                && tes_conc >= 0.40
                && (n as f64) >= 0.25 * (max_intron_host_sup as f64);
            if !shadow_override {
                continue;
            }
        }
        if max_exon_host_sup > 0 && !(n >= 8 && n >= 2 * max_exon_host_sup) {
            continue;
        }

        accepted.push((st, ns, ne, nreads));
    }
    accepted
}

/// Detect low-abundance opposite-strand cDNA RT / alignment shadow artifacts on unannotated loci
/// (adapted from Confluence v2.1 `src/score/scorer.rs`, MIT License): returns `true` when an
/// unannotated locus has `< 15` reads and `< 2%` of the peak opposite-strand exonic depth (`>= 100`
/// reads across overlapping 256-bp exonic bins), leaving genuine antisense lncRNAs (`>= 2%` of
/// sense or `>= 15` reads) and all annotated loci completely untouched.
fn is_opposite_strand_rt_shadow(
    strand: char,
    nreads: &[AlignedRead],
    chrom_exon_bins: &[FxHashMap<i64, u32>; 2],
) -> bool {
    let n = nreads.len();
    if n == 0 || n >= 15 {
        return false;
    }
    let opp_slot = usize::from(strand == '+');
    let opp_bins = &chrom_exon_bins[opp_slot];
    if opp_bins.is_empty() {
        return false;
    }
    let mut max_opp = 0u32;
    for r in nreads {
        for &(bs, be) in &r.blocks {
            if be <= bs { continue; }
            let b0 = bs >> 8;
            let b1 = (be - 1) >> 8;
            for b in b0..=b1 {
                if let Some(&c) = opp_bins.get(&b) {
                    if c > max_opp {
                        max_opp = c;
                    }
                }
            }
        }
    }
    max_opp >= 100 && (n as f64) < 0.02 * (max_opp as f64)
}
