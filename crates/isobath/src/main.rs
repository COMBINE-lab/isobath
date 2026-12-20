use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};


mod build_loci;
mod assemble;
mod calibration;
mod check_certificate;
mod check_pricing;
mod check_truth;
mod gate2;
mod gbdt_train;
mod solve_cohort;
mod solve_loci;
mod novel_prior;
mod train_prior;
mod transaction;
mod recovery;
mod validation;
mod diagnostics;

#[derive(Parser)]
#[command(name = "isobath", version, about = "Joint long-read transcript discovery and quantification")]
struct Cli {
    /// Total thread budget, shared by graph work and BAM decompression. Defaults to
    /// RAYON_NUM_THREADS when set, otherwise 16. A value of 1 is fully serial.
    #[arg(long, global = true, value_parser = parse_threads)]
    threads: Option<usize>,
    /// Replace an existing completed run after the new run succeeds.
    #[arg(long, global = true, default_value_t = false)]
    force: bool,
    /// Log verbosity; debug includes per-locus start/completion and timing.
    #[arg(long, global = true, default_value = "info", value_parser = ["error","warn","info","debug","trace"])]
    log_level: String,
    #[command(subcommand)]
    cmd: Cmd,
}

fn parse_threads(value: &str) -> Result<usize, String> {
    match value.parse::<usize>() {
        Ok(n) if n > 0 => Ok(n),
        _ => Err("thread budget must be a positive integer".into()),
    }
}

/// The Rayon pool includes the coordinator. Parallel BGZF additionally needs
/// one input thread and `bgzf` inflater threads. Their allocations sum to total.
fn thread_allocation(total: usize, build: bool) -> (usize, usize) {
    if build && total >= 4 {
        let bgzf = total / 4;
        (total - bgzf - 1, bgzf)
    } else {
        (total, 0)
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Print build information.
    Info,
    /// Inspect an interrupted transaction, or explicitly roll it back using its run ID.
    Recover(recovery::Args),
    /// Build graphs and infer transcripts in one completed, versioned output directory.
    Assemble(assemble::Args),
    /// Gate -2: archived sequential-clipping model-mismatch stress study.
    Gate2(gate2::Args),
    /// Build per-locus graphs and read classes from a GTF and a BAM.
    BuildLoci(build_loci::Args),
    /// Run the explicit joint model on built loci and write GTFs.
    SolveLoci(solve_loci::Args),
    /// Joint multi-sample and cross-platform cohort transcript discovery and quantification.
    SolveCohort(solve_cohort::Args),
    /// Train a sample-native 36-feature GBDT novel-isoform prior via in-sample GTF self-withholding.
    TrainPrior(train_prior::Args),
    /// Check which truth transcripts are contained in the built graphs (post hoc).
    CheckTruth(check_truth::Args),
    /// Gate 1: validate the pricing oracle against exhaustive enumeration on real loci.
    CheckPricing(check_pricing::Args),
    CheckCertificate(check_certificate::Args),
}

fn main() -> anyhow::Result<()> {
    // Parse into ArgMatches first so per-platform preset resolution can tell an explicitly given
    // option (ValueSource::CommandLine) from a clap default — explicit flags always override the
    // preset. Behaviour is identical to Cli::parse() when no --platform is given.
    let matches = Cli::command().get_matches();
    let mut cli = Cli::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());
    if let Some((name, sub)) = matches.subcommand() {
        let given = |field: &str| sub.value_source(field) == Some(clap::parser::ValueSource::CommandLine);
        match &mut cli.cmd {
            Cmd::BuildLoci(a) if name == "build-loci" => a.apply_platform(&given),
            Cmd::SolveLoci(a) if name == "solve-loci" => a.apply_platform(&given),
            _ => {}
        }
    }
    tracing_subscriber::fmt().with_max_level(cli.log_level.parse::<tracing::Level>()?).init();
    match &cli.cmd {
        Cmd::Recover(a) => {a.validate()?;anyhow::ensure!(!cli.force,"recover uses --action rollback --run-id, not --force");},
        Cmd::Assemble(a) => a.validate()?,
        Cmd::BuildLoci(a) => a.validate()?,
        Cmd::SolveLoci(a) => a.validate()?,
        Cmd::SolveCohort(a) => a.validate()?,
        Cmd::TrainPrior(a) => a.validate()?,
        Cmd::CheckTruth(a) => a.validate()?,
        Cmd::CheckPricing(a) => a.validate()?,
        Cmd::CheckCertificate(a) => a.validate()?,
        Cmd::Gate2(a) => {a.validate()?;anyhow::ensure!(!cli.force,"legacy gate2 does not support --force; use a fresh output directory");},
        _ => anyhow::ensure!(!cli.force, "--force is supported for build-loci, solve-loci and check-* diagnostics"),
    }
    // Recovery inspects files and owns no numerical worker pool.
    if let Cmd::Recover(a)=&cli.cmd {return recovery::run(a);}
    let total_threads = match cli.threads {
        Some(n) => n,
        None => match std::env::var("RAYON_NUM_THREADS") {
            Ok(value) => parse_threads(&value).map_err(|e| anyhow::anyhow!("RAYON_NUM_THREADS: {e}"))?,
            Err(std::env::VarError::NotPresent) => 16,
            Err(e) => return Err(anyhow::anyhow!("RAYON_NUM_THREADS: {e}")),
        },
    };
    let (rayon_threads, bgzf_threads) = thread_allocation(total_threads, matches!(&cli.cmd, Cmd::BuildLoci(_)));
    rayon::ThreadPoolBuilder::new()
        .num_threads(rayon_threads)
        .use_current_thread()
        .build_global()?;
    tracing::info!(total_threads, rayon_threads, bgzf_threads,
        bgzf_input_threads = usize::from(bgzf_threads > 0), "shared thread allocation (Rayon includes coordinator)");
    let context = serde_json::json!({"argv":std::env::args_os().map(|s|s.to_string_lossy().into_owned()).collect::<Vec<_>>(),
        "thread_allocation":{"total":total_threads,"rayon_including_coordinator":rayon_threads,"bgzf_inflaters":bgzf_threads,"bgzf_input":usize::from(bgzf_threads>0)}});
    match cli.cmd {
        Cmd::Assemble(a) => assemble::run(a,cli.force,context)?,
        Cmd::Recover(_) => unreachable!("recovery handled before worker allocation"),
        Cmd::Info => println!("isobath {}", env!("CARGO_PKG_VERSION")),
        Cmd::Gate2(a) => gate2::run(a)?,
        Cmd::BuildLoci(mut a) => {
            let metadata=serde_json::json!({"invocation":context,"command":"build-loci","resolved_options":a});
            let mut tx=transaction::Transaction::new(&a.out,false,cli.force,metadata)?;
            let output=tx.stage_file(&a.out)?;
            let stats=tx.stage_file(&a.stats)?;
            let mut inputs=vec![a.bam.clone()];
            if let Some(gtf)=&a.gtf { inputs.push(gtf.clone()); }
            if let Some(genome)=&a.genome {
                inputs.push(genome.clone());
                inputs.push(std::path::PathBuf::from(format!("{}.fai",genome.display())));
                let gzi=std::path::PathBuf::from(format!("{}.gzi",genome.display()));
                if gzi.exists() { inputs.push(gzi); }
            }
            tx.record_inputs(&inputs)?;
            a.out=output; a.stats=stats;
            tx.execute(||build_loci::run(a,bgzf_threads))?;
        }
        Cmd::SolveLoci(mut a) => {
            let metadata=serde_json::json!({"invocation":context,"command":"solve-loci","resolved_options":a});
            let mut tx=transaction::Transaction::new(&a.out,true,cli.force,metadata)?;
            tx.record_inputs(&[a.loci.clone()])?;
            a.out=tx.stage_prefix();
            tx.execute(||solve_loci::run(a))?;
        }
        Cmd::SolveCohort(mut a) => {
            let metadata=serde_json::json!({"invocation":context,"command":"solve-cohort","resolved_options":a});
            let mut tx=transaction::Transaction::new(&a.out,true,cli.force,metadata)?;
            tx.record_inputs(&a.loci_paths()?)?;
            a.out=tx.stage_prefix();
            tx.execute(||solve_cohort::run(a))?;
        }
        Cmd::TrainPrior(a) => train_prior::run(a)?,
        Cmd::CheckTruth(mut a) => {
            let metadata=serde_json::json!({"invocation":context,"command":"check-truth","resolved_options":a});
            let mut tx=transaction::Transaction::new(&a.out,false,cli.force,metadata)?;
            let output=tx.stage_file(&a.out)?;
            tx.record_inputs(&[a.loci.clone(),a.truth_gtf.clone()])?;a.out=output;
            tx.execute(||check_truth::run(a))?;
        }
        Cmd::CheckPricing(mut a) => {
            let metadata=serde_json::json!({"invocation":context,"command":"check-pricing","resolved_options":a});
            let mut tx=transaction::Transaction::new(&a.out,false,cli.force,metadata)?;
            let output=tx.stage_file(&a.out)?;tx.record_inputs(&[a.loci.clone()])?;a.out=output;
            let mut passed=false;
            tx.execute(||{let summary=check_pricing::run(a)?;passed=summary["passed"].as_bool()==Some(true);Ok(summary)})?;
            anyhow::ensure!(passed,"pricing diagnostic completed with failed checks; see output rows and completion manifest summary");
        }
        Cmd::CheckCertificate(mut a) => {
            let metadata=serde_json::json!({"invocation":context,"command":"check-certificate","resolved_options":a});
            let mut tx=transaction::Transaction::new(&a.out,false,cli.force,metadata)?;
            let output=tx.stage_file(&a.out)?;tx.record_inputs(&[a.loci.clone()])?;a.out=output;
            let mut passed=false;
            tx.execute(||{let summary=check_certificate::run(a)?;passed=summary["passed"].as_bool()==Some(true);Ok(summary)})?;
            anyhow::ensure!(passed,"single-addition bound diagnostic completed with failed checks; see output rows and completion manifest summary");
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
        assert_eq!(Cli::try_parse_from(["isobath", "info", "--threads", "3"]).unwrap().threads, Some(3));
    }
}
