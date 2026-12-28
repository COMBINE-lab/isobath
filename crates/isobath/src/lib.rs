//! Joint long-read transcript discovery, adaptive boundary placement, and abundance estimation
//! in a splice-graph path mixture.
//!
//! This crate is the reusable library facade for `isobath`. It re-exports the core modeling
//! crates ([`graph`], [`reads`], [`likelihood`], [`locus`], [`solve`], [`eval`], [`sim`])
//! alongside the high-level locus construction, calibration, structural prior, single-sample
//! assembly, and multi-sample cohort pipelines.
//!
//! For the standalone `isobath` executable (with `mimalloc`), install `isobath-cli`:
//! `cargo install isobath-cli`.

use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};

pub use isobath_eval as eval;
pub use isobath_graph as graph;
pub use isobath_likelihood as likelihood;
pub use isobath_locus as locus;
pub use isobath_reads as reads;
pub use isobath_sim as sim;
pub use isobath_solve as solve;

pub mod assemble;
pub mod build_loci;
pub mod calibration;
pub mod doctor;
pub mod gbdt_train;
pub mod novel_prior;
pub mod preflight;
pub mod recovery;
pub mod solve_cohort;
pub mod solve_loci;
pub mod train_prior;
pub mod transaction;
pub mod ui;
pub mod validation;

#[doc(hidden)]
pub mod check_certificate;
#[doc(hidden)]
pub mod check_pricing;
#[doc(hidden)]
pub mod check_truth;
#[doc(hidden)]
pub mod diagnostics;
#[doc(hidden)]
pub mod gate2;

#[derive(Parser)]
#[command(
    name = "isobath",
    version,
    about = "Joint long-read transcript discovery, boundary placement, and quantification",
    long_about = "Joint long-read transcript discovery, adaptive boundary placement, and quantification in a splice-graph path mixture.\n\nQuick start:\n  isobath assemble -b reads.bam -g annotation.gtf -r genome.fa -p pacbio -o out/\n  isobath assemble -b reads.bam -r genome.fa -p ont -o out_denovo/",
    styles = ui::clap_styles(),
    propagate_version = true,
)]
pub struct Cli {
    /// Total thread budget shared across graph work, solving, and BAM decompression
    /// (defaults to RAYON_NUM_THREADS, or min(available CPUs, 16); 1 is strictly serial).
    #[arg(short = 't', long, global = true, value_parser = parse_threads, help_heading = "Global options")]
    pub threads: Option<usize>,

    /// Replace an existing completed output directory/prefix atomically after the new run succeeds.
    #[arg(short = 'f', long, global = true, default_value_t = false, help_heading = "Global options")]
    pub force: bool,

    /// Suppress progress bars and summary output on stderr (errors are still printed).
    #[arg(short = 'q', long, global = true, default_value_t = false, help_heading = "Global options")]
    pub quiet: bool,

    /// Disable ANSI color output (also honors the NO_COLOR environment variable).
    #[arg(long, global = true, default_value_t = false, help_heading = "Global options")]
    pub no_color: bool,

    /// Compute full BLAKE3 content checksums of all input files before and after computation
    /// (default checks file size and modification time for zero startup overhead).
    #[arg(long, global = true, default_value_t = false, help_heading = "Global options")]
    pub checksum_inputs: bool,

    /// Diagnostic log verbosity (debug includes per-locus start/completion and timing).
    #[arg(long, global = true, default_value = "warn", value_parser = ["error", "warn", "info", "debug", "trace"], help_heading = "Global options")]
    pub log_level: String,

    #[command(subcommand)]
    pub cmd: Cmd,
}

fn parse_threads(value: &str) -> Result<usize, String> {
    match value.parse::<usize>() {
        Ok(n) if n > 0 => Ok(n),
        _ => Err("thread budget must be a positive integer".into()),
    }
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(16)
}

/// The Rayon pool includes the coordinator. Parallel BGZF additionally needs
/// one input thread and `bgzf` inflater threads. Their allocations sum to total.
pub fn thread_allocation(total: usize, build: bool) -> (usize, usize) {
    if build && total >= 4 {
        let bgzf = total / 4;
        (total - bgzf - 1, bgzf)
    } else {
        (total, 0)
    }
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
pub enum Cmd {
    /// Assemble and quantify transcripts from a BAM file (recommended entry point).
    Assemble(assemble::Args),
    /// Joint multi-sample and cross-platform cohort transcript discovery and quantification.
    #[command(alias = "cohort")]
    SolveCohort(solve_cohort::Args),
    /// Train a sample-native 36-feature structural prior via in-sample GTF self-withholding.
    TrainPrior(train_prior::Args),
    /// Build reusable per-locus splice graphs and read classes from a BAM (stage 1 / cohorts).
    BuildLoci(build_loci::Args),
    /// Infer transcripts and abundances from built loci (stage 2 / parameter sweeps).
    SolveLoci(solve_loci::Args),
    /// Inspect or roll back an interrupted transactional output directory.
    Recover(recovery::Args),
    /// Run a fast built-in end-to-end self-test (guided, de novo, and direct RNA).
    Doctor,
    /// Print version and build information.
    Info,
    /// Archived sequential-clipping model-mismatch study (internal).
    #[command(hide = true)]
    Gate2(gate2::Args),
    /// Check which truth transcripts are contained in built graphs (internal).
    #[command(hide = true)]
    CheckTruth(check_truth::Args),
    /// Validate the pricing oracle against exhaustive enumeration (internal).
    #[command(hide = true)]
    CheckPricing(check_pricing::Args),
    /// Validate the single-addition optimality bound against exhaustive enumeration (internal).
    #[command(hide = true)]
    CheckCertificate(check_certificate::Args),
}

/// Run the `isobath` CLI using process arguments and the default system allocator label.
pub fn run_cli() -> anyhow::Result<()> {
    run_cli_with_allocator("system")
}

/// Run the `isobath` CLI using process arguments, reporting `allocator` in `isobath doctor`.
pub fn run_cli_with_allocator(allocator: &str) -> anyhow::Result<()> {
    // Parse into ArgMatches first so preset resolution can tell an explicitly given option
    // (ValueSource::CommandLine) from a clap default — explicit flags always override presets.
    let matches = Cli::command().get_matches();
    let mut cli = Cli::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());
    if let Some((name, sub)) = matches.subcommand() {
        let given = |field: &str| sub.value_source(field) == Some(clap::parser::ValueSource::CommandLine);
        match &mut cli.cmd {
            Cmd::BuildLoci(a) if name == "build-loci" => a.apply_preset_and_platform(&given),
            Cmd::SolveLoci(a) if name == "solve-loci" => a.apply_platform(&given),
            _ => {}
        }
    }

    ui::init(cli.quiet || matches!(&cli.cmd, Cmd::Doctor), cli.no_color);
    transaction::install_ctrlc_handler();

    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_max_level(cli.log_level.parse::<tracing::Level>()?)
        .init();

    match &cli.cmd {
        Cmd::Recover(a) => {
            a.validate()?;
            anyhow::ensure!(!cli.force, "recover uses --action rollback --run-id, not --force");
        }
        Cmd::Assemble(a) => a.validate()?,
        Cmd::BuildLoci(a) => a.validate()?,
        Cmd::SolveLoci(a) => a.validate()?,
        Cmd::SolveCohort(a) => a.validate()?,
        Cmd::TrainPrior(a) => a.validate()?,
        Cmd::CheckTruth(a) => a.validate()?,
        Cmd::CheckPricing(a) => a.validate()?,
        Cmd::CheckCertificate(a) => a.validate()?,
        Cmd::Gate2(a) => {
            a.validate()?;
            anyhow::ensure!(!cli.force, "legacy gate2 does not support --force; use a fresh output directory");
        }
        Cmd::Doctor => anyhow::ensure!(!cli.force, "--force is not applicable to `doctor`"),
        Cmd::Info => anyhow::ensure!(!cli.force, "--force is not applicable to `info`"),
    }

    // Recovery and info need no worker pool.
    if let Cmd::Recover(a) = &cli.cmd {
        return recovery::run(a);
    }
    if matches!(&cli.cmd, Cmd::Info) {
        println!("isobath {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }

    let total_threads = match cli.threads {
        Some(n) => n,
        None => match std::env::var("RAYON_NUM_THREADS") {
            Ok(value) => parse_threads(&value).map_err(|e| anyhow::anyhow!("RAYON_NUM_THREADS: {e}"))?,
            Err(std::env::VarError::NotPresent) => default_threads(),
            Err(e) => return Err(anyhow::anyhow!("RAYON_NUM_THREADS: {e}")),
        },
    };
    let (rayon_threads, bgzf_threads) = thread_allocation(total_threads, matches!(&cli.cmd, Cmd::BuildLoci(_)));
    rayon::ThreadPoolBuilder::new()
        .num_threads(rayon_threads)
        .stack_size(8 * 1024 * 1024)
        .use_current_thread()
        .build_global()?;
    tracing::debug!(
        total_threads,
        rayon_threads,
        bgzf_threads,
        bgzf_input_threads = usize::from(bgzf_threads > 0),
        "shared thread allocation (Rayon includes coordinator)"
    );
    let context = serde_json::json!({
        "argv": std::env::args_os().map(|s| s.to_string_lossy().into_owned()).collect::<Vec<_>>(),
        "thread_allocation": {
            "total": total_threads,
            "rayon_including_coordinator": rayon_threads,
            "bgzf_inflaters": bgzf_threads,
            "bgzf_input": usize::from(bgzf_threads > 0),
        }
    });

    match cli.cmd {
        Cmd::Assemble(a) => assemble::run(a, cli.force, cli.checksum_inputs, total_threads, context)?,
        Cmd::Doctor => doctor::run(cli.quiet, total_threads, context, allocator)?,
        Cmd::Recover(_) | Cmd::Info => unreachable!(),
        Cmd::Gate2(a) => gate2::run(a)?,
        Cmd::BuildLoci(mut a) => {
            preflight::check_alignment_inputs(
                &a.bam,
                a.genome.as_deref(),
                a.gtf.as_deref(),
                a.library_orientation == build_loci::LibraryOrientation::Unstranded,
            )?;
            let stats_path = a.resolved_stats_path();
            a.stats = Some(stats_path.clone());
            let metadata = serde_json::json!({"invocation": context, "command": "build-loci", "resolved_options": a});
            let mut tx = transaction::Transaction::new(&a.out, false, cli.force, metadata)?;
            let output = tx.stage_file(&a.out)?;
            let stats = tx.stage_file(&stats_path)?;
            let mut inputs = vec![a.bam.clone()];
            if let Some(gtf) = &a.gtf { inputs.push(gtf.clone()); }
            if let Some(genome) = &a.genome {
                inputs.push(genome.clone());
                inputs.push(std::path::PathBuf::from(format!("{}.fai", genome.display())));
                let gzi = std::path::PathBuf::from(format!("{}.gzi", genome.display()));
                if gzi.exists() { inputs.push(gzi); }
            }
            tx.record_inputs_with_checksum(&inputs, cli.checksum_inputs)?;
            a.out = output;
            a.stats = Some(stats);
            tx.execute(|| build_loci::run(a, bgzf_threads))?;
        }
        Cmd::SolveLoci(mut a) => {
            let metadata = serde_json::json!({"invocation": context, "command": "solve-loci", "resolved_options": a});
            let mut tx = transaction::Transaction::new(&a.out, true, cli.force, metadata)?;
            tx.record_inputs_with_checksum(&[a.loci.clone()], cli.checksum_inputs)?;
            a.out = tx.stage_prefix();
            tx.execute(|| solve_loci::run(a))?;
        }
        Cmd::SolveCohort(mut a) => {
            let loci_paths = a.loci_paths()?;
            let metadata = serde_json::json!({"invocation": context, "command": "solve-cohort", "resolved_options": a});
            let mut tx = transaction::Transaction::new(&a.out, true, cli.force, metadata)?;
            tx.record_inputs_with_checksum(&loci_paths, cli.checksum_inputs)?;
            a.out = tx.stage_prefix();
            tx.execute(|| solve_cohort::run(a))?;
        }
        Cmd::TrainPrior(a) => {
            preflight::check_alignment_inputs(
                &a.bam,
                Some(&a.genome),
                Some(&a.gtf),
                a.resolved_orientation() == build_loci::LibraryOrientation::Unstranded,
            )?;
            train_prior::run(a)?;
        }
        Cmd::CheckTruth(mut a) => {
            let metadata = serde_json::json!({"invocation": context, "command": "check-truth", "resolved_options": a});
            let mut tx = transaction::Transaction::new(&a.out, false, cli.force, metadata)?;
            let output = tx.stage_file(&a.out)?;
            tx.record_inputs_with_checksum(&[a.loci.clone(), a.truth_gtf.clone()], cli.checksum_inputs)?;
            a.out = output;
            tx.execute(|| check_truth::run(a))?;
        }
        Cmd::CheckPricing(mut a) => {
            let metadata = serde_json::json!({"invocation": context, "command": "check-pricing", "resolved_options": a});
            let mut tx = transaction::Transaction::new(&a.out, false, cli.force, metadata)?;
            let output = tx.stage_file(&a.out)?;
            tx.record_inputs_with_checksum(&[a.loci.clone()], cli.checksum_inputs)?;
            a.out = output;
            let mut passed = false;
            tx.execute(|| {
                let summary = check_pricing::run(a)?;
                passed = summary["passed"].as_bool() == Some(true);
                Ok(summary)
            })?;
            anyhow::ensure!(passed, "pricing diagnostic completed with failed checks; see output rows and completion manifest summary");
        }
        Cmd::CheckCertificate(mut a) => {
            let metadata = serde_json::json!({"invocation": context, "command": "check-certificate", "resolved_options": a});
            let mut tx = transaction::Transaction::new(&a.out, false, cli.force, metadata)?;
            let output = tx.stage_file(&a.out)?;
            tx.record_inputs_with_checksum(&[a.loci.clone()], cli.checksum_inputs)?;
            a.out = output;
            let mut passed = false;
            tx.execute(|| {
                let summary = check_certificate::run(a)?;
                passed = summary["passed"].as_bool() == Some(true);
                Ok(summary)
            })?;
            anyhow::ensure!(passed, "single-addition bound diagnostic completed with failed checks; see output rows and completion manifest summary");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_allocation_includes_bgzf_input_thread() {
        for total in 1..=128 {
            let (rayon, bgzf) = thread_allocation(total, true);
            assert!(rayon >= 1);
            assert_eq!(rayon + bgzf + usize::from(bgzf > 0), total);
            assert_eq!(thread_allocation(total, false), (total, 0));
        }
        assert_eq!(thread_allocation(1, true), (1, 0));
        assert_eq!(thread_allocation(16, true), (11, 4));
    }

    #[test]
    fn explicit_threads_are_positive_and_global() {
        assert!(Cli::try_parse_from(["isobath", "--threads", "0", "info"]).is_err());
        assert!(Cli::try_parse_from(["isobath", "--threads", "-1", "info"]).is_err());
        assert_eq!(Cli::try_parse_from(["isobath", "info", "-t", "3"]).unwrap().threads, Some(3));
    }
}
