//! Single-command transactional pipeline: pre-flight validation, graph construction,
//! library calibration, and joint path-space inference.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::Instant;
use clap::{Parser, ValueEnum};
use serde_json::json;

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Preset {
    /// PacBio HiFi, Kinnex, or Iso-Seq FLNC libraries.
    #[value(alias = "r4-pacbio")]
    Pacbio,
    /// Oxford Nanopore cDNA libraries (R10.4.1 or legacy).
    #[value(alias = "r4-ont")]
    Ont,
    /// Oxford Nanopore direct RNA libraries (stranded; sets --library-orientation forward).
    #[value(name = "ont-drna", alias = "drna")]
    OntDrna,
    /// Legacy R3 PacBio preset (retained for reproducibility).
    #[value(hide = true)]
    LegacyPacbio,
    /// Legacy R3 ONT preset (retained for reproducibility).
    #[value(hide = true)]
    LegacyOnt,
}

impl Preset {
    pub fn is_ont(self) -> bool {
        matches!(self, Preset::Ont | Preset::OntDrna | Preset::LegacyOnt)
    }

    pub fn is_modern(self) -> bool {
        matches!(self, Preset::Pacbio | Preset::Ont | Preset::OntDrna)
    }

    pub fn is_drna(self) -> bool {
        matches!(self, Preset::OntDrna)
    }

    pub fn label(self) -> &'static str {
        match self {
            Preset::Pacbio => "pacbio",
            Preset::Ont => "ont",
            Preset::OntDrna => "ont-drna",
            Preset::LegacyPacbio => "legacy-pacbio",
            Preset::LegacyOnt => "legacy-ont",
        }
    }
}

#[derive(clap::Args, Debug, Clone, serde::Serialize)]
pub struct Args {
    /// Coordinate-sorted genome-aligned long RNA reads (BAM).
    #[arg(short = 'b', long, help_heading = "Inputs")]
    pub bam: PathBuf,

    /// Reference transcript annotation in GTF format (omit for pure annotation-free de novo assembly).
    #[arg(short = 'g', long, help_heading = "Inputs")]
    pub gtf: Option<PathBuf>,

    /// Reference genome FASTA (with its .fai index alongside).
    #[arg(short = 'r', long, help_heading = "Inputs")]
    pub genome: PathBuf,

    /// Output directory; publishes assembly.gtf, assembly.counts.tsv, and assembly.manifest.json atomically.
    #[arg(short = 'o', long, help_heading = "Output")]
    pub out_dir: PathBuf,

    /// Sequencing platform preset (explicit flags below override preset defaults).
    #[arg(short = 'p', long, value_enum, help_heading = "Presets & mode")]
    pub preset: Preset,

    /// Strand orientation for reads without `ts` or poly(A) tags (`forward` is auto-set by `--preset ont-drna`).
    #[arg(long, value_enum, help_heading = "Presets & mode")]
    pub library_orientation: Option<crate::build_loci::LibraryOrientation>,

    /// Structural prior for unannotated candidates (`embedded-r4`, `embedded-denovo`, `self`, `none`, or JSON path).
    /// Defaults to `embedded-r4` (guided) or `embedded-denovo` (de novo). `self` trains a sample-native
    /// 36-feature GBDT via 20% in-sample GTF self-withholding (requires `--gtf`).
    #[arg(long, help_heading = "Presets & mode")]
    pub novel_prior: Option<String>,

    /// Compute certified conditional 95% profile-likelihood intervals (`theta_lo`, `theta_hi`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", help_heading = "Output")]
    pub intervals: Option<bool>,

    /// Also write `assembly.loci.jsonl.gz` to the output directory (for downstream `solve-cohort`
    /// reuse; omitted by default so `assemble` passes loci in memory without a JSON/gzip round-trip).
    #[arg(long, default_value_t = false, help_heading = "Output")]
    pub write_loci: bool,

    /// Override the BIC penalty multiplier; comma-separated values run a multi-point sweep.
    #[arg(long, help_heading = "Advanced tuning")]
    pub lambda: Option<String>,

    /// Maximum simultaneous locus solves (`0` uses the global thread budget).
    #[arg(long, help_heading = "Advanced tuning")]
    pub locus_jobs: Option<usize>,

    /// Override endpoint-cell jitter probability (default 0.4).
    #[arg(long, help_heading = "Advanced tuning")]
    pub cell_jitter_alpha: Option<f64>,

    /// Override directional endpoint-overhang clipping tolerance in bp (PacBio 50, ONT 20).
    #[arg(long, help_heading = "Advanced tuning")]
    pub end_overhang_tol: Option<i64>,

    /// Override whole-intron junction-correction tolerance in bp (`0` disables).
    #[arg(long, help_heading = "Advanced tuning")]
    pub junction_correction_tol: Option<i64>,

    /// Target/source read support ratio for junction correction (must exceed 1.0).
    #[arg(long, help_heading = "Advanced tuning")]
    pub junction_correction_ratio: Option<f64>,

    /// Override annotation-preferred junction snap tolerance in bp (0 for modern presets; legacy PacBio 2, ONT 10).
    #[arg(long, help_heading = "Advanced tuning")]
    pub annot_snap_tol: Option<i64>,

    /// Override ancillary coordinate refinement of fitted graph endpoints.
    #[arg(long, num_args = 0..=1, default_missing_value = "true", help_heading = "Advanced tuning")]
    pub refine_ends: Option<bool>,

    /// v0.3: read-level 128-bit Myers/Hyyrö annotated junction mending and micro-exon rescue.
    #[arg(long, num_args = 0..=1, default_missing_value = "true", help_heading = "Advanced tuning")]
    pub mend_junctions: Option<bool>,

    /// v0.3: sequence-aware splice-junction calibration (flanking matches, microhomology, sibling slips).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", help_heading = "Advanced tuning")]
    pub splice_cal: Option<bool>,

    /// v0.3: banded-DP soft-clipped terminal-exon rescue across supported introns.
    #[arg(long, num_args = 0..=1, default_missing_value = "true", help_heading = "Advanced tuning")]
    pub rescue_tails: Option<bool>,

    /// v0.3: admit fallback boundary ends for guided spliced novel terminal exons with >= 2 unclipped reads.
    #[arg(long, num_args = 0..=1, default_missing_value = "true", help_heading = "Advanced tuning")]
    pub novel_terminal_end_fallback: Option<bool>,

    /// v0.3: minimum fraction of MAPQ > 0 reads for guided unannotated novel loci (suppresses paralog echoes).
    #[arg(long, help_heading = "Advanced tuning")]
    pub novel_locus_min_mapq_frac: Option<f64>,

    /// Override over-cap lambda scale multiplier.
    #[arg(long, help_heading = "Advanced tuning")]
    pub over_cap_lambda_scale: Option<f64>,

    /// v0.3: zero-parameter FASTA PAS hexamer log-odds and upstream-PAS-gated A-tract 3'-end priors.
    #[arg(long, num_args = 0..=1, default_missing_value = "true", help_heading = "Advanced tuning")]
    pub pas_priors: Option<bool>,

    /// v0.4: require spliced overhangs to beat unspliced straight-on continuation into the
    /// intron on both sides (adapted from WEFT v0.16.0 `reads.hpp::beyond`, MIT License).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", help_heading = "Advanced tuning")]
    pub check_unspliced_beyond: Option<bool>,

    /// v0.4: model an explicit uniform-span, non-poly(A) unspliced gene-body pre-mRNA component
    /// inside multi-exon locus mixtures and decouple global contamination `eps` from unspliced
    /// intronic reads (default: true on modern presets).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", help_heading = "Advanced tuning")]
    pub pre_mrna_model: Option<bool>,

    /// v0.4: routing for unannotated loci (`NL*`) in guided runs (`legacy`, `auto`, `denovo`;
    /// default: `auto` on modern presets).
    #[arg(long, help_heading = "Advanced tuning")]
    pub unannotated_locus_mode: Option<String>,
}

fn append(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(suffix);
    PathBuf::from(name)
}

impl Args {
    pub fn resolved_orientation(&self) -> crate::build_loci::LibraryOrientation {
        self.library_orientation.unwrap_or_else(|| {
            if self.preset.is_drna() {
                crate::build_loci::LibraryOrientation::Forward
            } else {
                crate::build_loci::LibraryOrientation::Unstranded
            }
        })
    }

    pub fn is_single_operating_point(&self) -> bool {
        match &self.lambda {
            None => true,
            Some(s) => !s.contains(','),
        }
    }

    fn stages(&self) -> anyhow::Result<(crate::build_loci::Args, crate::solve_loci::Args)> {
        let prefix = self.out_dir.join("assembly");
        let loci = append(&prefix, if self.preset.is_modern() { ".loci.jsonl.gz" } else { ".loci.jsonl" });
        let stats = append(&prefix, ".loci.stats.tsv");
        let mut build: Vec<OsString> = vec![
            "isobath".into(),
            "build-loci".into(),
            "--bam".into(),
            self.bam.clone().into_os_string(),
            "--genome".into(),
            self.genome.clone().into_os_string(),
            "--out".into(),
            loci.clone().into_os_string(),
            "--stats".into(),
            stats.into_os_string(),
        ];
        if let Some(gtf) = &self.gtf {
            build.extend(["--gtf".into(), gtf.clone().into_os_string()]);
        } else {
            build.extend([
                "--discover-novel-loci".into(), "true".into(),
                "--min-novel-locus-reads".into(), "2".into(),
                "--min-novel-locus-spliced".into(), "0".into(),
            ]);
        }
        let ori = self.resolved_orientation();
        if ori == crate::build_loci::LibraryOrientation::Forward || self.library_orientation.is_some() {
            let s = match ori {
                crate::build_loci::LibraryOrientation::Unstranded => "unstranded",
                crate::build_loci::LibraryOrientation::Forward => "forward",
            };
            build.extend(["--library-orientation".into(), s.into()]);
        }

        let p = self.preset;
        let overhang = self.end_overhang_tol.unwrap_or(if p.is_ont() { 20 } else { 50 });
        build.extend(["--end-overhang-tol".into(), overhang.to_string().into()]);
        let junction = self.junction_correction_tol.unwrap_or(if p.is_ont() || p == Preset::Pacbio { 10 } else { 0 });
        let ratio = self.junction_correction_ratio.unwrap_or(5.0);
        let annot_snap = self.annot_snap_tol.unwrap_or(if p.is_modern() {
            0
        } else if p.is_ont() {
            10
        } else {
            2
        });
        build.extend([
            "--junction-correction-tol".into(), junction.to_string().into(),
            "--junction-correction-ratio".into(), ratio.to_string().into(),
            "--annot-snap-tol".into(), annot_snap.to_string().into(),
        ]);

        if p.is_modern() {
            build.extend([
                "--end-anchor".into(), "bayes".into(),
                "--seq-meta".into(), "true".into(),
                "--mend-junctions".into(), self.mend_junctions.unwrap_or(true).to_string().into(),
                "--splice-cal".into(), self.splice_cal.unwrap_or(true).to_string().into(),
                "--rescue-tails".into(), self.rescue_tails.unwrap_or(true).to_string().into(),
                "--novel-terminal-end-fallback".into(), self.novel_terminal_end_fallback.unwrap_or(true).to_string().into(),
                "--novel-locus-min-mapq-frac".into(), self.novel_locus_min_mapq_frac.unwrap_or(0.5).to_string().into(),
                "--check-unspliced-beyond".into(), self.check_unspliced_beyond.unwrap_or(true).to_string().into(),
            ]);
            if self.gtf.is_some() {
                build.extend([
                    "--discover-novel-loci".into(), "true".into(),
                    "--min-novel-locus-reads".into(), "2".into(),
                ]);
            }
            if p == Preset::Pacbio {
                build.extend([
                    "--junction-correction-motif-gated".into(), "true".into(),
                    "--junction-correction-canonical-ratio".into(), "20".into(),
                ]);
            }
        } else {
            build.extend([
                "--end-anchor".into(),
                if p == Preset::LegacyPacbio { "read-anchored" } else { "ont-anchored" }.into(),
            ]);
            if let Some(v) = self.mend_junctions {
                build.extend(["--mend-junctions".into(), v.to_string().into()]);
            }
            if let Some(v) = self.splice_cal {
                build.extend(["--splice-cal".into(), v.to_string().into()]);
            }
            if let Some(v) = self.rescue_tails {
                build.extend(["--rescue-tails".into(), v.to_string().into()]);
            }
            if let Some(v) = self.novel_terminal_end_fallback {
                build.extend(["--novel-terminal-end-fallback".into(), v.to_string().into()]);
            }
            if let Some(v) = self.novel_locus_min_mapq_frac {
                build.extend(["--novel-locus-min-mapq-frac".into(), v.to_string().into()]);
            }
            if let Some(v) = self.check_unspliced_beyond {
                build.extend(["--check-unspliced-beyond".into(), v.to_string().into()]);
            }
        }

        let mut solve: Vec<OsString> = vec![
            "isobath".into(),
            "solve-loci".into(),
            "--loci".into(),
            loci.into_os_string(),
            "--out".into(),
            prefix.into_os_string(),
        ];

        let default_lambda = if self.gtf.is_none() { "16" } else { "64" };
        let lambda_str = self.lambda.clone().unwrap_or_else(|| default_lambda.to_string());
        solve.extend(["--lambda".into(), lambda_str.into()]);
        if let Some(jobs) = self.locus_jobs {
            solve.extend(["--locus-jobs".into(), jobs.to_string().into()]);
        }
        let default_over_cap = self.over_cap_lambda_scale.unwrap_or(match p {
            Preset::LegacyOnt => 16.0,
            Preset::Ont | Preset::OntDrna => 4.0,
            Preset::Pacbio | Preset::LegacyPacbio => 1.0,
        });
        solve.extend([
            "--cell-jitter-alpha".into(), self.cell_jitter_alpha.unwrap_or(0.4).to_string().into(),
            "--over-cap-lambda-scale".into(), default_over_cap.to_string().into(),
            "--annotated-delta-scale".into(), "0.5".into(),
            "--annotated-unique-read".into(), "true".into(),
            "--refine-ends".into(), self.refine_ends.unwrap_or(false).to_string().into(),
            "--intervals".into(), self.intervals.unwrap_or(false).to_string().into(),
        ]);

        let pas_priors_val = self.pas_priors.unwrap_or(p.is_modern());
        if p.is_modern() || self.pas_priors.is_some() {
            solve.extend(["--pas-priors".into(), pas_priors_val.to_string().into()]);
        }
        let pre_mrna_val = self.pre_mrna_model.unwrap_or(p.is_modern());
        if p.is_modern() || self.pre_mrna_model.is_some() {
            solve.extend(["--pre-mrna-model".into(), pre_mrna_val.to_string().into()]);
        }
        if p.is_modern() {
            solve.extend(["--end-ratio-max-calibrated".into(), "100".into()]);
        }
        let unannot_mode = self.unannotated_locus_mode.clone().unwrap_or_else(|| {
            if p.is_modern() { "auto".to_string() } else { "legacy".to_string() }
        });
        if p.is_modern() || self.unannotated_locus_mode.is_some() {
            solve.extend(["--unannotated-locus-mode".into(), unannot_mode.into()]);
        }

        if self.is_single_operating_point() {
            solve.extend(["--clean-names".into(), "true".into()]);
        }

        match p {
            Preset::LegacyPacbio => solve.extend([
                "--end-anchor".into(), "read-anchored".into(),
                "--candidates".into(), "observed".into(),
                "--alpha-end".into(), "1e-6".into(),
            ]),
            Preset::LegacyOnt => solve.extend([
                "--end-anchor".into(), "ont-anchored".into(),
                "--k-ont".into(), "5".into(),
                "--eps-ont".into(), "0.10".into(),
                "--catalog-tier".into(), "on".into(),
            ]),
            Preset::Pacbio => {
                solve.extend([
                    "--end-anchor".into(), "bayes".into(),
                    "--bayes-target".into(), "adaptive".into(),
                    "--phase-junction-pairs".into(), "true".into(),
                    "--catalog-tier".into(), "off".into(),
                ]);
                if self.gtf.is_none() {
                    solve.extend(["--candidates".into(), "auto".into()]);
                } else {
                    solve.extend(["--candidates".into(), "observed-chain".into()]);
                }
            }
            Preset::Ont | Preset::OntDrna => {
                solve.extend([
                    "--end-anchor".into(), "bayes".into(),
                    "--bayes-target".into(), "adaptive".into(),
                    "--phase-junction-pairs".into(), "true".into(),
                    "--catalog-tier".into(), "off".into(),
                ]);
                if self.gtf.is_none() {
                    solve.extend(["--candidates".into(), "auto".into()]);
                }
            }
        }

        if self.novel_prior.as_deref() == Some("self") {
            anyhow::ensure!(
                self.gtf.is_some(),
                "--novel-prior self requires --gtf\nhint: for annotation-free assembly use --novel-prior embedded-denovo (the default when --gtf is omitted)"
            );
        }
        let novel_prior_resolved = self.novel_prior.clone().or_else(|| {
            if p.is_modern() {
                Some(if self.gtf.is_none() { "embedded-denovo" } else { "embedded-r4" }.to_string())
            } else {
                None
            }
        });
        if let Some(value) = novel_prior_resolved {
            solve.extend(["--novel-prior".into(), value.into()]);
        }

        let crate::Cmd::BuildLoci(build) = crate::Cli::try_parse_from(build)?.cmd else { unreachable!() };
        let crate::Cmd::SolveLoci(solve) = crate::Cli::try_parse_from(solve)?.cmd else { unreachable!() };
        build.validate()?;
        solve.validate()?;
        Ok((build, solve))
    }

    pub fn validate(&self) -> anyhow::Result<()> {
        self.stages().map(|_| ())
    }
}

pub fn run(
    args: Args,
    force: bool,
    checksum_inputs: bool,
    total_threads: usize,
    invocation: serde_json::Value,
) -> anyhow::Result<()> {
    let t_total = Instant::now();
    let (mut build, mut solve) = args.stages()?;

    // Fast header-only pre-flight checks before creating output directory or taking locks.
    crate::preflight::check_alignment_inputs(
        &build.bam,
        Some(&args.genome),
        build.gtf.as_deref(),
        args.resolved_orientation() == crate::build_loci::LibraryOrientation::Unstranded,
    )?;

    let mode = if args.gtf.is_some() { "reference-guided" } else { "annotation-free (de novo)" };
    let subtitle = format!("{mode} assembly (preset: {}, {total_threads} threads)", args.preset.label());
    let mut rows = vec![("bam", args.bam.display().to_string())];
    if let Some(gtf) = &args.gtf {
        rows.push(("gtf", gtf.display().to_string()));
    }
    rows.push(("genome", args.genome.display().to_string()));
    rows.push(("out-dir", args.out_dir.display().to_string()));
    crate::ui::banner(&subtitle, &rows);

    let metadata = json!({
        "command": "assemble",
        "invocation": invocation,
        "resolved_options": args,
        "build_resolved_options": build,
        "solve_resolved_options": solve,
    });
    let final_prefix = solve.out.clone();
    let clean_names = solve.clean_names;
    let mut transaction = crate::transaction::Transaction::new(&final_prefix, true, force, metadata)?;
    let mut inputs = vec![build.bam.clone(), args.genome.clone(), append(&args.genome, ".fai")];
    if let Some(gtf) = &build.gtf { inputs.push(gtf.clone()); }
    let gzi = append(&args.genome, ".gzi");
    if gzi.exists() { inputs.push(gzi); }
    transaction.record_inputs_with_checksum(&inputs, checksum_inputs)?;

    solve.out = transaction.stage_prefix();
    let loci_ext = if !args.write_loci {
        ".loci.bin.zst"
    } else if args.preset.is_modern() {
        ".loci.jsonl.gz"
    } else {
        ".loci.jsonl"
    };
    build.out = append(&solve.out, loci_ext);
    build.stats = Some(append(&solve.out, ".loci.stats.tsv"));
    solve.loci = build.out.clone();

    let mut summary_stats = (0.0f64, 0.0f64, 0.0f64, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    transaction.execute(|| {
        let mut self_prior_summary = serde_json::Value::Null;
        let mut train_seconds = 0.0f64;
        if solve.novel_prior == "self" {
            let t_train = Instant::now();
            let sp = crate::ui::spinner("Training self-prior");
            sp.set_message("20% in-sample GTF self-withholding...");
            let self_prior_path = append(&solve.out, ".self_prior.json");
            let tp_args = crate::train_prior::Args {
                bam: args.bam.clone(),
                gtf: args.gtf.clone().expect("validated --gtf for --novel-prior self"),
                genome: args.genome.clone(),
                preset: args.preset,
                out: self_prior_path,
                library_orientation: Some(args.resolved_orientation()),
                withhold_frac: 0.20,
                max_negatives: 50_000,
                min_positives: 300,
                seed: 42,
            };
            let outcome = crate::train_prior::train_self_withholding_prior(&tp_args, true)?;
            train_seconds = t_train.elapsed().as_secs_f64();
            sp.finish_and_clear();
            if outcome.insufficient_positives {
                crate::ui::warn(&format!(
                    "only {} expressed masked positives (< {}) for --novel-prior self; falling back to embedded-r4",
                    outcome.n_pos, tp_args.min_positives
                ));
                solve.novel_prior = "embedded-r4".to_string();
            } else {
                crate::ui::step_done(
                    "Trained self-prior",
                    &format!(
                        "{} positives, {} trees ({})",
                        crate::ui::fmt_int(outcome.n_pos as u64),
                        outcome.n_trees,
                        crate::ui::fmt_secs(train_seconds)
                    ),
                );
                solve.novel_prior = outcome.out_path.to_string_lossy().into_owned();
            }
            self_prior_summary = serde_json::to_value(&outcome)?;
        }

        let build_bgzf = if total_threads >= 4 { (total_threads / 2).clamp(2, 6) } else { 0 };
        let started = Instant::now();
        let (build_summary, in_mem_loci) =
            crate::build_loci::run_in_memory(build, build_bgzf, args.write_loci)?;
        let build_seconds = started.elapsed().as_secs_f64();

        let started = Instant::now();
        let solve_loci_path = solve.loci.clone();
        let solve_summary = crate::solve_loci::run_with_loci(solve, in_mem_loci)?;
        let solve_seconds = started.elapsed().as_secs_f64();
        if !args.write_loci {
            let _ = std::fs::remove_file(&solve_loci_path);
        }

        summary_stats = (
            train_seconds,
            build_seconds,
            solve_seconds,
            solve_summary["loci"].as_u64().unwrap_or(0) as usize,
            build_summary["novel_loci_built"].as_u64().unwrap_or(0) as usize,
            solve_summary["reported_total"].as_u64().unwrap_or(0) as usize,
            solve_summary["reported_annotated"].as_u64().unwrap_or(0) as usize,
            solve_summary["reported_novel"].as_u64().unwrap_or(0) as usize,
            solve_summary["families_reported"].as_u64().unwrap_or(0) as usize,
        );

        Ok(json!({
            "build": build_summary,
            "solve": solve_summary,
            "self_prior": self_prior_summary,
            "stage_seconds": {
                "train_prior": train_seconds,
                "build": build_seconds,
                "solve": solve_seconds,
            }
        }))
    })?;

    if clean_names {
        let primary_gtf = append(&final_prefix, ".gtf");
        let identified_gtf = append(&final_prefix, ".identified.gtf");
        let members_gtf = append(&final_prefix, ".all_members.gtf");
        let counts_tsv = append(&final_prefix, ".counts.tsv");
        let abundance_tsv = append(&final_prefix, ".abundance.tsv");
        let manifest_json = append(&final_prefix, ".manifest.json");
        crate::ui::print_assemble_summary(&crate::ui::AssembleSummary {
            total_seconds: t_total.elapsed().as_secs_f64(),
            train_seconds: summary_stats.0,
            build_seconds: summary_stats.1,
            solve_seconds: summary_stats.2,
            loci_solved: summary_stats.3,
            novel_loci: summary_stats.4,
            reported_total: summary_stats.5,
            reported_annotated: summary_stats.6,
            reported_novel: summary_stats.7,
            families_reported: summary_stats.8,
            primary_gtf: &primary_gtf,
            identified_gtf: &identified_gtf,
            members_gtf: &members_gtf,
            counts_tsv: &counts_tsv,
            abundance_tsv: &abundance_tsv,
            manifest_json: &manifest_json,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_is_required_and_short_flags_work() {
        // Missing --preset must be rejected cleanly so users never fall back to obsolete defaults.
        assert!(crate::Cli::try_parse_from([
            "isobath", "assemble", "-b", "reads.bam", "-g", "ann.gtf", "-r", "ref.fa", "-o", "demo",
        ]).is_err());

        // Short flags + bare --intervals parse cleanly.
        let crate::Cmd::Assemble(args) = crate::Cli::try_parse_from([
            "isobath", "assemble", "-b", "reads.bam", "-g", "ann.gtf", "-r", "ref.fa",
            "-p", "pacbio", "-o", "demo", "--intervals",
        ]).unwrap().cmd else { unreachable!() };
        let (build, solve) = args.stages().unwrap();
        assert_eq!(args.preset, Preset::Pacbio);
        assert!(solve.intervals);
        assert!(solve.clean_names);
        assert!(build.out.to_string_lossy().ends_with(".loci.jsonl.gz"));

        // Invalid numeric overrides are still rejected.
        let mut bad = args.clone();
        bad.cell_jitter_alpha = Some(1.1);
        assert!(bad.validate().is_err());
        bad.cell_jitter_alpha = None;
        bad.end_overhang_tol = Some(-1);
        assert!(bad.validate().is_err());
    }

    #[test]
    fn modern_presets_and_aliases_resolve_correctly() {
        for (preset, is_pb, is_drna) in [
            ("pacbio", true, false),
            ("r4-pacbio", true, false),
            ("ont", false, false),
            ("r4-ont", false, false),
            ("ont-drna", false, true),
            ("drna", false, true),
        ] {
            let crate::Cmd::Assemble(args) = crate::Cli::try_parse_from([
                "isobath", "assemble", "--bam", "reads.bam", "--gtf", "ann.gtf",
                "--genome", "ref.fa", "--out-dir", "demo", "--preset", preset,
            ]).unwrap().cmd else { unreachable!() };
            let (build, solve) = args.stages().unwrap();
            assert!(build.out.to_string_lossy().ends_with(".loci.jsonl.gz"));
            assert!(build.seq_meta);
            assert!(build.discover_novel_loci);
            assert_eq!(build.annot_snap_tol, 0);
            assert!(build.mend_junctions);
            assert!(build.splice_cal);
            assert!(build.rescue_tails);
            assert!(build.novel_terminal_end_fallback);
            assert!((build.novel_locus_min_mapq_frac - 0.5).abs() < 1e-12);
            assert_eq!(build.end_anchor, "bayes");
            assert_eq!(solve.end_anchor, "bayes");
            assert_eq!(solve.bayes_target, "adaptive");
            assert!(solve.phase_junction_pairs);
            assert!(solve.pas_priors);
            assert_eq!(solve.novel_prior, "embedded-r4");
            assert_eq!(solve.catalog_tier, "off");
            assert_eq!(solve.lambda, "64");
            assert!(solve.clean_names);
            if is_drna {
                assert_eq!(build.library_orientation, crate::build_loci::LibraryOrientation::Forward);
            } else {
                assert_eq!(build.library_orientation, crate::build_loci::LibraryOrientation::Unstranded);
            }
            if is_pb {
                assert_eq!(build.junction_correction_tol, 10);
                assert!(build.junction_correction_motif_gated);
                assert_eq!(build.junction_correction_canonical_ratio, 20.0);
                assert_eq!(solve.candidates, "observed-chain");
                assert_eq!(solve.over_cap_lambda_scale, 1.0);
            } else {
                assert_eq!(build.junction_correction_tol, 10);
                assert!(!build.junction_correction_motif_gated);
                assert_eq!(solve.candidates, "auto");
                assert_eq!(solve.over_cap_lambda_scale, 4.0);
            }
        }
    }

    #[test]
    fn denovo_presets_without_gtf_resolve_annotation_free_pipeline() {
        for preset in ["pacbio", "ont", "ont-drna"] {
            let crate::Cmd::Assemble(args) = crate::Cli::try_parse_from([
                "isobath", "assemble", "--bam", "reads.bam", "--genome", "ref.fa",
                "--out-dir", "demo", "--preset", preset,
            ]).unwrap().cmd else { unreachable!() };
            let (build, solve) = args.stages().unwrap();
            assert!(build.gtf.is_none());
            assert!(build.discover_novel_loci);
            assert_eq!(build.min_novel_locus_reads, 2);
            assert_eq!(solve.lambda, "16");
            assert_eq!(solve.candidates, "auto");
            assert_eq!(solve.novel_prior, "embedded-denovo");
        }
    }

    #[test]
    fn legacy_presets_remain_accessible_for_reproducibility() {
        for (preset, annot_snap, over_cap, anchor) in [
            ("legacy-pacbio", 2, 1.0, "read-anchored"),
            ("legacy-ont", 10, 16.0, "ont-anchored"),
        ] {
            let crate::Cmd::Assemble(args) = crate::Cli::try_parse_from([
                "isobath", "assemble", "--bam", "reads.bam", "--gtf", "ann.gtf",
                "--genome", "ref.fa", "--out-dir", "demo", "--preset", preset,
            ]).unwrap().cmd else { unreachable!() };
            let (build, solve) = args.stages().unwrap();
            assert_eq!(build.annot_snap_tol, annot_snap);
            assert!(!build.mend_junctions);
            assert!(!build.splice_cal);
            assert!(!build.rescue_tails);
            assert!(!build.novel_terminal_end_fallback);
            assert_eq!(build.novel_locus_min_mapq_frac, 0.0);
            assert_eq!(build.end_anchor, anchor);
            assert_eq!(solve.over_cap_lambda_scale, over_cap);
            assert_eq!(solve.end_anchor, anchor);
            assert_eq!(solve.novel_prior, "embedded");
        }
    }

    #[test]
    fn modern_v03_flags_can_be_overridden_explicitly() {
        let crate::Cmd::Assemble(args) = crate::Cli::try_parse_from([
            "isobath", "assemble", "-b", "reads.bam", "-g", "ann.gtf", "-r", "ref.fa",
            "-p", "ont", "-o", "demo",
            "--annot-snap-tol", "10",
            "--mend-junctions", "false",
            "--splice-cal", "false",
            "--rescue-tails", "false",
            "--novel-terminal-end-fallback", "false",
            "--novel-locus-min-mapq-frac", "0.0",
        ]).unwrap().cmd else { unreachable!() };
        let (build, _solve) = args.stages().unwrap();
        assert_eq!(build.annot_snap_tol, 10);
        assert!(!build.mend_junctions);
        assert!(!build.splice_cal);
        assert!(!build.rescue_tails);
        assert!(!build.novel_terminal_end_fallback);
        assert_eq!(build.novel_locus_min_mapq_frac, 0.0);
    }

    #[test]
    fn multi_lambda_sweep_disables_clean_names() {
        let crate::Cmd::Assemble(args) = crate::Cli::try_parse_from([
            "isobath", "assemble", "-b", "reads.bam", "-g", "ann.gtf", "-r", "ref.fa",
            "-p", "pacbio", "-o", "demo", "--lambda", "16,64,256",
        ]).unwrap().cmd else { unreachable!() };
        let (_build, solve) = args.stages().unwrap();
        assert!(!solve.clean_names);
    }

    #[test]
    fn assemble_novel_prior_override_takes_precedence_over_preset() {
        for (extra, expected) in [
            (vec!["--gtf", "ann.gtf", "--preset", "ont", "--novel-prior", "none"], "none"),
            (vec!["--gtf", "ann.gtf", "--preset", "pacbio", "--novel-prior", "embedded-denovo"], "embedded-denovo"),
            (vec!["--gtf", "ann.gtf", "--preset", "ont", "--novel-prior", "self"], "self"),
            (vec!["--preset", "ont", "--novel-prior", "/tmp/custom_prior.json"], "/tmp/custom_prior.json"),
        ] {
            let mut argv = vec!["isobath", "assemble", "--bam", "reads.bam", "--genome", "ref.fa", "--out-dir", "demo"];
            argv.extend(extra);
            let crate::Cmd::Assemble(args) = crate::Cli::try_parse_from(argv).unwrap().cmd else { unreachable!() };
            let (_build, solve) = args.stages().unwrap();
            assert_eq!(solve.novel_prior, expected);
        }
        let crate::Cmd::Assemble(bad) = crate::Cli::try_parse_from([
            "isobath", "assemble", "--bam", "reads.bam", "--genome", "ref.fa",
            "--out-dir", "demo", "--preset", "ont", "--novel-prior", "self",
        ]).unwrap().cmd else { unreachable!() };
        assert!(bad.validate().is_err());
    }
}
