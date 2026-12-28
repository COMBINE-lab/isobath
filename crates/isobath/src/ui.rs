//! Terminal UI helpers: ocean-themed styled help, TTY-aware progress bars, and clean run summaries.
//!
//! All user-facing UI writes to `stderr`, keeping `stdout` clean for structured output or piping.
//! When `stderr` is not a terminal (e.g., redirected to a log file in Snakemake/Slurm) or when
//! `--quiet` is active, progress bars are automatically disabled and ANSI colors are suppressed.

use clap::builder::styling::{AnsiColor, Effects, Styles};
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use std::io::IsTerminal;
use std::path::Path;
use std::sync::OnceLock;
use std::time::Duration;

#[derive(Clone, Copy, Debug)]
pub struct UiConfig {
    pub quiet: bool,
    pub interactive: bool,
    pub color: bool,
}

static UI: OnceLock<UiConfig> = OnceLock::new();

/// Initialize the global terminal UI configuration once at process startup.
pub fn init(quiet: bool, no_color: bool) -> UiConfig {
    let is_tty = std::io::stderr().is_terminal();
    let env_no_color = std::env::var_os("NO_COLOR").is_some();
    let cfg = UiConfig {
        quiet,
        interactive: is_tty && !quiet,
        color: is_tty && !quiet && !no_color && !env_no_color,
    };
    let _ = UI.set(cfg);
    cfg
}

pub fn config() -> UiConfig {
    UI.get().copied().unwrap_or(UiConfig {
        quiet: false,
        interactive: false,
        color: false,
    })
}

/// Ocean-inspired Clap help styling matching isobath's visual identity (safe on light & dark terminals).
pub fn clap_styles() -> Styles {
    Styles::styled()
        .header(AnsiColor::Cyan.on_default() | Effects::BOLD)
        .usage(AnsiColor::Cyan.on_default() | Effects::BOLD)
        .literal(AnsiColor::Blue.on_default() | Effects::BOLD)
        .placeholder(AnsiColor::Green.on_default())
        .valid(AnsiColor::Green.on_default() | Effects::BOLD)
        .invalid(AnsiColor::Red.on_default() | Effects::BOLD)
        .error(AnsiColor::Red.on_default() | Effects::BOLD)
}

fn paint(code: &str, text: &str) -> String {
    if config().color {
        format!("\x1b[{code}m{text}\x1b[0m")
    } else {
        text.to_string()
    }
}

pub fn bold(s: &str) -> String { paint("1", s) }
pub fn dim(s: &str) -> String { paint("2", s) }
pub fn cyan(s: &str) -> String { paint("1;36", s) }
pub fn green(s: &str) -> String { paint("1;32", s) }
pub fn yellow(s: &str) -> String { paint("1;33", s) }
pub fn red(s: &str) -> String { paint("1;31", s) }

/// Format an integer with ASCII thousands separators (`18432` -> `"18,432"`).
pub fn fmt_int(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Format a duration concisely (`0.4s`, `38.2s`, `2m 14s`).
pub fn fmt_secs(secs: f64) -> String {
    if secs < 60.0 {
        format!("{secs:.1}s")
    } else {
        let total = secs.round() as u64;
        format!("{}m {:02}s", total / 60, total % 60)
    }
}

/// Print a compact startup header on `stderr`.
pub fn banner(subtitle: &str, rows: &[(&str, String)]) {
    if config().quiet {
        return;
    }
    let title = format!("isobath v{}", env!("CARGO_PKG_VERSION"));
    eprintln!("{}  {}  {}", cyan(&title), dim("·"), bold(subtitle));
    for (k, v) in rows {
        let padded = format!("{k:<9}");
        eprintln!("  {} {}", dim(&padded), v);
    }
    eprintln!();
}

/// Print a single completed stage line on `stderr`.
pub fn step_done(label: &str, detail: &str) {
    if config().quiet {
        return;
    }
    let padded = format!("{label:<22}");
    eprintln!("{} {} {}", green("✓"), bold(&padded), detail);
}

/// Print a prominent user-facing warning on `stderr`.
pub fn warn(msg: &str) {
    if config().quiet {
        return;
    }
    eprintln!("{} {}", yellow("warning:"), msg);
}

/// Print a formatted error chain on `stderr` (with optional `hint:` highlighting).
pub fn print_error(err: &anyhow::Error) {
    let full = format!("{err:#}");
    let mut lines = full.lines();
    if let Some(first) = lines.next() {
        eprintln!("{} {}", red("error:"), bold(first));
    }
    for line in lines {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("hint:") {
            eprintln!("  {} {}", cyan("hint:"), rest.trim_start());
        } else {
            eprintln!("  {line}");
        }
    }
}

/// Create a TTY-aware spinner (hidden when non-TTY or `--quiet`).
pub fn spinner(prefix: &str) -> ProgressBar {
    if !config().interactive {
        return ProgressBar::hidden();
    }
    let pb = ProgressBar::with_draw_target(None, ProgressDrawTarget::stderr_with_hz(10));
    let style = ProgressStyle::with_template("{spinner:.cyan.bold} {prefix:.bold} {msg} {elapsed_precise:.dim}")
        .unwrap_or_else(|_| ProgressStyle::default_spinner())
        .tick_strings(&["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏", "✓"]);
    pb.set_style(style);
    pb.set_prefix(format!("{prefix:<22}"));
    pb.enable_steady_tick(Duration::from_millis(100));
    pb
}

/// Create a TTY-aware determinate progress bar (hidden when non-TTY or `--quiet`).
pub fn progress_bar(len: u64, prefix: &str, unit: &str) -> ProgressBar {
    if !config().interactive {
        return ProgressBar::hidden();
    }
    let pb = ProgressBar::with_draw_target(Some(len), ProgressDrawTarget::stderr_with_hz(10));
    let template = format!(
        "  {{prefix:.bold}} [{{bar:28.cyan/blue}}] {{pos}}/{{len}} {unit} ({{percent}}%, ETA {{eta}})"
    );
    let style = ProgressStyle::with_template(&template)
        .unwrap_or_else(|_| ProgressStyle::default_bar())
        .progress_chars("█▓░");
    pb.set_style(style);
    pb.set_prefix(format!("{prefix:<22}"));
    pb
}

/// Summary statistics displayed at the end of `isobath assemble`.
pub struct AssembleSummary<'a> {
    pub total_seconds: f64,
    pub train_seconds: f64,
    pub build_seconds: f64,
    pub solve_seconds: f64,
    pub loci_solved: usize,
    pub novel_loci: usize,
    pub reported_total: usize,
    pub reported_annotated: usize,
    pub reported_novel: usize,
    pub families_reported: usize,
    pub primary_gtf: &'a Path,
    pub identified_gtf: &'a Path,
    pub members_gtf: &'a Path,
    pub counts_tsv: &'a Path,
    pub abundance_tsv: &'a Path,
    pub manifest_json: &'a Path,
}

/// Print a crisp end-of-run summary block for `isobath assemble`.
pub fn print_assemble_summary(s: &AssembleSummary<'_>) {
    if config().quiet {
        return;
    }
    eprintln!();
    let timing = if s.train_seconds > 0.0 {
        format!(
            "total {}: train {} · build {} · solve {}",
            fmt_secs(s.total_seconds),
            fmt_secs(s.train_seconds),
            fmt_secs(s.build_seconds),
            fmt_secs(s.solve_seconds)
        )
    } else {
        format!(
            "total {}: build {} · solve {}",
            fmt_secs(s.total_seconds),
            fmt_secs(s.build_seconds),
            fmt_secs(s.solve_seconds)
        )
    };
    eprintln!("{} {}", cyan("Summary"), dim(&format!("({timing})")));
    let loci_detail = if s.novel_loci > 0 {
        format!("{} ({} unannotated)", fmt_int(s.loci_solved as u64), fmt_int(s.novel_loci as u64))
    } else {
        fmt_int(s.loci_solved as u64)
    };
    let kv = |label: &str, val: &str| {
        let padded = format!("{label:<22}");
        eprintln!("  {} {}", dim(&padded), val);
    };
    kv("Loci solved", &loci_detail);
    kv(
        "Transcripts reported",
        &format!(
            "{} ({} annotated · {} novel)",
            bold(&fmt_int(s.reported_total as u64)),
            fmt_int(s.reported_annotated as u64),
            fmt_int(s.reported_novel as u64),
        ),
    );
    kv("Ambiguity families", &fmt_int(s.families_reported as u64));
    eprintln!();
    eprintln!("{}", cyan("Primary outputs"));
    kv("Transcripts (GTF)", &s.primary_gtf.display().to_string());
    kv("Strict ID (GTF)", &s.identified_gtf.display().to_string());
    kv("All members (GTF)", &s.members_gtf.display().to_string());
    kv("Counts (rep-level)", &s.counts_tsv.display().to_string());
    kv("Abundance (all)", &s.abundance_tsv.display().to_string());
    kv("Manifest", &s.manifest_json.display().to_string());
}
