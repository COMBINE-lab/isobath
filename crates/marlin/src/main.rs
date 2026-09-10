use clap::{Parser, Subcommand};


mod build_loci;
mod check_certificate;
mod check_pricing;
mod check_truth;
mod gate2;
mod solve_loci;

#[derive(Parser)]
#[command(name = "marlin", version, about = "Joint long-read transcript discovery and quantification")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Print build information.
    Info,
    /// Gate -2: model-internal identifiability study on synthetic loci.
    Gate2(gate2::Args),
    /// Build per-locus graphs and read classes from a GTF and a BAM.
    BuildLoci(build_loci::Args),
    /// Run the explicit joint model on built loci and write GTFs.
    SolveLoci(solve_loci::Args),
    /// Check which truth transcripts are contained in the built graphs (post hoc).
    CheckTruth(check_truth::Args),
    /// Gate 1: validate the pricing oracle against exhaustive enumeration on real loci.
    CheckPricing(check_pricing::Args),
    CheckCertificate(check_certificate::Args),
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Info => println!("marlin {}", env!("CARGO_PKG_VERSION")),
        Cmd::Gate2(a) => gate2::run(a)?,
        Cmd::BuildLoci(a) => build_loci::run(a)?,
        Cmd::SolveLoci(a) => solve_loci::run(a)?,
        Cmd::CheckTruth(a) => check_truth::run(a)?,
        Cmd::CheckPricing(a) => check_pricing::run(a)?,
        Cmd::CheckCertificate(a) => check_certificate::run(a)?,
    }
    Ok(())
}
