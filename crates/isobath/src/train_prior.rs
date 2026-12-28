//! Pure-Rust in-sample annotation self-withholding trainer for [`crate::novel_prior::NovelPriorModel`].
//!
//! Masks a deterministic fraction (default 20%) of transcripts from the supplied reference GTF,
//! extracts Isobath's 36 candidate features against the masked annotation (skipping discrete
//! selection/identification), labels expressed masked intron chains as positives (`y = 1`) and
//! unannotated candidates absent from the user's full GTF as negatives (`y = 0`), and trains a
//! pure-Rust histogram GBDT (`GbdtModel`) with exact sample-weighted class-prior preservation.

use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::Context;
use clap::Parser;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::assemble::Preset;
use crate::gbdt_train::{train_gbdt_binary, GbdtTrainConfig};
use crate::novel_prior::{model_sha256, NovelPriorModel, FEATURE_NAMES};

#[derive(clap::Args, Debug, Clone, serde::Serialize)]
pub struct Args {
    /// Coordinate-sorted genome-aligned long RNA reads (BAM).
    #[arg(short = 'b', long, help_heading = "Inputs")]
    pub bam: PathBuf,
    /// Reference transcript annotation in GTF format.
    #[arg(short = 'g', long, help_heading = "Inputs")]
    pub gtf: PathBuf,
    /// Reference genome FASTA (with its .fai index alongside).
    #[arg(short = 'r', long, help_heading = "Inputs")]
    pub genome: PathBuf,
    /// Sequencing platform preset (`pacbio`, `ont`, `ont-drna`).
    #[arg(short = 'p', long, value_enum, help_heading = "Presets & mode")]
    pub preset: Preset,
    /// Output path for the trained structural prior JSON.
    #[arg(short = 'o', long, help_heading = "Output")]
    pub out: PathBuf,
    /// Optional strand orientation override for libraries without ts/poly(A) tags (auto-set by `ont-drna`).
    #[arg(long, value_enum, help_heading = "Presets & mode")]
    pub library_orientation: Option<crate::build_loci::LibraryOrientation>,
    /// Fraction of reference transcripts to withhold for self-supervised positive labeling.
    #[arg(long, default_value_t = 0.20, help_heading = "Training parameters")]
    pub withhold_frac: f64,
    /// Maximum number of negative candidates used for fitting (0 = all; class prior preserved via weights).
    #[arg(long, default_value_t = 50_000, help_heading = "Training parameters")]
    pub max_negatives: usize,
    /// Minimum number of expressed withheld positive intron chains required to fit a self-prior.
    #[arg(long, default_value_t = 300, help_heading = "Training parameters")]
    pub min_positives: usize,
    /// Deterministic RNG seed for transcript withholding and negative subsampling.
    #[arg(long, default_value_t = 42, help_heading = "Training parameters")]
    pub seed: u64,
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

    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.withhold_frac > 0.0 && self.withhold_frac < 0.8,
            "--withhold-frac must be in (0, 0.8)"
        );
        anyhow::ensure!(self.min_positives >= 10, "--min-positives must be >= 10");
        Ok(())
    }
}

/// Result of in-sample self-withholding training.
#[derive(Clone, Debug, serde::Serialize)]
pub struct SelfTrainOutcome {
    pub out_path: PathBuf,
    pub sha256: String,
    pub n_pos: usize,
    pub n_neg_raw: usize,
    pub n_neg_fit: usize,
    pub n_trees: usize,
    pub elapsed_seconds: f64,
    /// True when fewer than `min_positives` expressed masked positives were found and training was skipped.
    pub insufficient_positives: bool,
}

type ChainKey = (String, char, Vec<(i64, i64)>);

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_temp_dir(anchor: &Path) -> anyhow::Result<TempDirGuard> {
    let parent = anchor
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(std::env::temp_dir);
    fs::create_dir_all(&parent)?;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let dir = parent.join(format!(".isobath_self_prior_{pid}_{nanos}"));
    fs::create_dir_all(&dir)?;
    Ok(TempDirGuard(dir))
}

fn write_gtf(transcripts: &[&isobath_reads::io::Transcript], path: &Path) -> anyhow::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    for t in transcripts {
        for &(s, e) in &t.exons {
            writeln!(
                w,
                "{}\tisobath\texon\t{}\t{}\t.\t{}\t.\tgene_id \"{}\"; transcript_id \"{}\";",
                t.chrom,
                s + 1,
                e,
                t.strand,
                t.gene,
                t.id
            )?;
        }
    }
    w.flush()?;
    Ok(())
}

fn parse_exons_introns(s: &str) -> Option<Vec<(i64, i64)>> {
    let mut exons: Vec<(i64, i64)> = Vec::new();
    for tok in s.split(',') {
        let (a, b) = tok.split_once('-')?;
        exons.push((a.parse::<i64>().ok()?, b.parse::<i64>().ok()?));
    }
    if exons.len() < 2 {
        return None;
    }
    exons.sort_unstable();
    Some(exons.windows(2).map(|w| (w[0].1, w[1].0)).collect())
}

struct DedupRow {
    y: u8,
    exact_chain_reads: f64,
    n_compatible: f64,
    values: Vec<f64>,
}

/// Run the full pure-Rust in-sample self-withholding pipeline.
///
/// When `allow_insufficient` is true (used by `assemble --novel-prior self`), returns
/// `Ok(outcome)` with `outcome.insufficient_positives = true` instead of failing when fewer than
/// `args.min_positives` expressed masked positives are observed.
pub fn train_self_withholding_prior(
    args: &Args,
    allow_insufficient: bool,
) -> anyhow::Result<SelfTrainOutcome> {
    args.validate()?;
    let t0 = Instant::now();
    let is_ont = args.preset.is_ont();
    let is_r4_pb = args.preset == Preset::Pacbio;

    // 1. Read user reference GTF and split transcripts deterministically into kept vs masked.
    let transcripts = isobath_reads::io::read_gtf(&args.gtf)
        .with_context(|| format!("read reference GTF {}", args.gtf.display()))?;
    anyhow::ensure!(!transcripts.is_empty(), "reference GTF contains no transcripts");

    let n_tx = transcripts.len();
    let mut idxs: Vec<usize> = (0..n_tx).collect();
    let mut rng = StdRng::seed_from_u64(args.seed);
    idxs.shuffle(&mut rng);
    let n_mask = ((n_tx as f64 * args.withhold_frac).round() as usize).clamp(1, n_tx - 1);
    let mut is_masked = vec![false; n_tx];
    for &i in &idxs[..n_mask] {
        is_masked[i] = true;
    }

    let mut full_user_chains: FxHashSet<ChainKey> = FxHashSet::default();
    let mut kept_chains: FxHashSet<ChainKey> = FxHashSet::default();
    let mut kept_refs: Vec<&isobath_reads::io::Transcript> = Vec::with_capacity(n_tx - n_mask);
    for (i, t) in transcripts.iter().enumerate() {
        let me = t.exons.len() >= 2;
        if me {
            full_user_chains.insert((t.chrom.clone(), t.strand, t.introns()));
        }
        if !is_masked[i] {
            kept_refs.push(t);
            if me {
                kept_chains.insert((t.chrom.clone(), t.strand, t.introns()));
            }
        }
    }
    let mut masked_chains: FxHashSet<ChainKey> = FxHashSet::default();
    for (i, t) in transcripts.iter().enumerate() {
        if is_masked[i] && t.exons.len() >= 2 {
            let ck = (t.chrom.clone(), t.strand, t.introns());
            if !kept_chains.contains(&ck) {
                masked_chains.insert(ck);
            }
        }
    }
    tracing::info!(
        n_total = n_tx,
        n_masked = n_mask,
        masked_unique_chains = masked_chains.len(),
        "self-withholding split complete"
    );

    // 2. Write masked GTF and run build-loci + fast candidates-only solve-loci in a temp dir.
    let tmp = make_temp_dir(&args.out)?;
    let kept_gtf = tmp.0.join("kept.gtf");
    write_gtf(&kept_refs, &kept_gtf)?;

    let loci_path = tmp.0.join("masked.loci.jsonl.gz");
    let stats_path = tmp.0.join("masked.stats.tsv");
    let mut bargv: Vec<OsString> = vec![
        "isobath".into(),
        "build-loci".into(),
        "--bam".into(),
        args.bam.clone().into_os_string(),
        "--gtf".into(),
        kept_gtf.into_os_string(),
        "--genome".into(),
        args.genome.clone().into_os_string(),
        "--out".into(),
        loci_path.clone().into_os_string(),
        "--stats".into(),
        stats_path.into_os_string(),
        "--end-overhang-tol".into(),
        (if is_ont { "20" } else { "50" }).into(),
        "--junction-correction-tol".into(),
        (if is_ont || is_r4_pb { "10" } else { "0" }).into(),
        "--junction-correction-ratio".into(),
        "5.0".into(),
        "--annot-snap-tol".into(),
        (if args.preset.is_modern() { "0" } else if is_ont { "10" } else { "2" }).into(),
        "--end-anchor".into(),
        "bayes".into(),
        "--seq-meta".into(),
        "true".into(),
        "--discover-novel-loci".into(),
        "true".into(),
    ];
    if args.preset.is_modern() {
        bargv.extend([
            "--mend-junctions".into(), "true".into(),
            "--splice-cal".into(), "true".into(),
            "--rescue-tails".into(), "true".into(),
            "--novel-terminal-end-fallback".into(), "true".into(),
            "--novel-locus-min-mapq-frac".into(), "0.5".into(),
        ]);
    }
    if is_r4_pb {
        bargv.extend([
            "--junction-correction-motif-gated".into(),
            "true".into(),
            "--junction-correction-canonical-ratio".into(),
            "20".into(),
        ]);
    }
    let ori = args.resolved_orientation();
    if ori == crate::build_loci::LibraryOrientation::Forward || args.library_orientation.is_some() {
        let s = match ori {
            crate::build_loci::LibraryOrientation::Unstranded => "unstranded",
            crate::build_loci::LibraryOrientation::Forward => "forward",
        };
        bargv.extend(["--library-orientation".into(), s.into()]);
    }
    let crate::Cmd::BuildLoci(build_args) = crate::Cli::try_parse_from(bargv)?.cmd else {
        unreachable!()
    };
    build_args.validate()?;
    crate::build_loci::run(build_args, 0)?;

    let emit_pref = tmp.0.join("emit");
    let mut sargv: Vec<OsString> = vec![
        "isobath".into(),
        "solve-loci".into(),
        "--loci".into(),
        loci_path.into_os_string(),
        "--out".into(),
        emit_pref.clone().into_os_string(),
        "--lambda".into(),
        "64".into(),
        "--cell-jitter-alpha".into(),
        "0.4".into(),
        "--over-cap-lambda-scale".into(),
        (if is_ont {
            if args.preset.is_modern() { "4.0" } else { "16.0" }
        } else {
            "1.0"
        }).into(),
        "--annotated-delta-scale".into(),
        "0.5".into(),
        "--annotated-unique-read".into(),
        "true".into(),
        "--refine-ends".into(),
        "false".into(),
        "--intervals".into(),
        "false".into(),
        "--end-anchor".into(),
        "bayes".into(),
        "--bayes-target".into(),
        "adaptive".into(),
        "--phase-junction-pairs".into(),
        "true".into(),
        "--catalog-tier".into(),
        "off".into(),
        "--novel-prior".into(),
        "none".into(),
        "--emit-candidates".into(),
        "true".into(),
        "--emit-candidates-only".into(),
        "true".into(),
    ];
    if !is_ont {
        sargv.extend(["--candidates".into(), "observed-chain".into()]);
    }
    let crate::Cmd::SolveLoci(solve_args) = crate::Cli::try_parse_from(sargv)?.cmd else {
        unreachable!()
    };
    solve_args.validate()?;
    crate::solve_loci::run(solve_args)?;

    // 3. Stream candidates.tsv directly in Rust, label & deduplicate by (locus, intron_chain).
    let cand_path = PathBuf::from(format!("{}.candidates.tsv", emit_pref.display()));
    let reader = BufReader::new(File::open(&cand_path)?);
    let mut lines = reader.lines();
    let header_line = lines.next().context("empty candidates.tsv")??;
    let headers: Vec<&str> = header_line.split('\t').collect();
    let n_feats = FEATURE_NAMES.len();
    let feat_col_idx: Vec<usize> = FEATURE_NAMES
        .iter()
        .map(|&name| {
            headers
                .iter()
                .position(|&h| h == name)
                .with_context(|| format!("missing feature column {name} in candidates.tsv"))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let idx_locus = headers.iter().position(|&h| h == "locus").context("missing locus col")?;
    let idx_chrom = headers.iter().position(|&h| h == "chrom").context("missing chrom col")?;
    let idx_strand = headers.iter().position(|&h| h == "strand").context("missing strand col")?;
    let idx_annot = headers.iter().position(|&h| h == "is_annotated").context("missing is_annotated col")?;
    let idx_me = headers.iter().position(|&h| h == "is_multiexon").context("missing is_multiexon col")?;
    let idx_exons = headers.iter().position(|&h| h == "exons").context("missing exons col")?;
    let idx_exact = FEATURE_NAMES.iter().position(|&f| f == "exact_chain_reads").unwrap();
    let idx_compat = FEATURE_NAMES.iter().position(|&f| f == "n_compatible").unwrap();

    let mut dedup: FxHashMap<(String, Vec<(i64, i64)>), DedupRow> = FxHashMap::default();
    for line_res in lines {
        let line = line_res?;
        if line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < headers.len() {
            continue;
        }
        if cols[idx_me] != "true" && cols[idx_me] != "1" {
            continue;
        }
        if cols[idx_annot] == "true" || cols[idx_annot] == "1" {
            continue;
        }
        let Some(introns) = parse_exons_introns(cols[idx_exons]) else {
            continue;
        };
        let strand = cols[idx_strand].chars().next().unwrap_or('.');
        let ck: ChainKey = (cols[idx_chrom].to_string(), strand, introns.clone());
        let y = if masked_chains.contains(&ck) {
            1u8
        } else if !full_user_chains.contains(&ck) {
            0u8
        } else {
            continue;
        };
        let mut vals = Vec::with_capacity(n_feats);
        for &ci in &feat_col_idx {
            let s = cols[ci];
            let v = if s == "NA" || s == "NaN" {
                f64::NAN
            } else {
                s.parse::<f64>().unwrap_or(f64::NAN)
            };
            vals.push(v);
        }
        let exact = if vals[idx_exact].is_finite() { vals[idx_exact] } else { -1.0 };
        let compat = if vals[idx_compat].is_finite() { vals[idx_compat] } else { -1.0 };
        let key = (cols[idx_locus].to_string(), introns);
        match dedup.get_mut(&key) {
            Some(prev) => {
                if (exact, compat) > (prev.exact_chain_reads, prev.n_compatible) {
                    *prev = DedupRow { y, exact_chain_reads: exact, n_compatible: compat, values: vals };
                }
            }
            None => {
                dedup.insert(key, DedupRow { y, exact_chain_reads: exact, n_compatible: compat, values: vals });
            }
        }
    }

    // Deterministic ordering by (locus, introns) before subsampling.
    type DedupKey = (String, Vec<(i64, i64)>);
    let mut items: Vec<(DedupKey, DedupRow)> = dedup.into_iter().collect();
    items.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    let mut pos_rows: Vec<DedupRow> = Vec::new();
    let mut neg_rows: Vec<DedupRow> = Vec::new();
    for (_, row) in items {
        if row.y == 1 {
            pos_rows.push(row);
        } else {
            neg_rows.push(row);
        }
    }

    let n_pos = pos_rows.len();
    let n_neg_raw = neg_rows.len();
    if n_pos < args.min_positives || n_neg_raw == 0 {
        if allow_insufficient {
            return Ok(SelfTrainOutcome {
                out_path: args.out.clone(),
                sha256: String::new(),
                n_pos,
                n_neg_raw,
                n_neg_fit: 0,
                n_trees: 0,
                elapsed_seconds: t0.elapsed().as_secs_f64(),
                insufficient_positives: true,
            });
        }
        anyhow::bail!(
            "only {} expressed masked positives and {} negatives found (< --min-positives {}); \
             use --novel-prior embedded-r4 instead",
            n_pos,
            n_neg_raw,
            args.min_positives
        );
    }

    let neg_weight = if args.max_negatives > 0 && n_neg_raw > args.max_negatives {
        let mut neg_rng = StdRng::seed_from_u64(args.seed ^ 0x9e37_79b9_7f4a_7c15);
        neg_rows.shuffle(&mut neg_rng);
        neg_rows.truncate(args.max_negatives);
        n_neg_raw as f64 / args.max_negatives as f64
    } else {
        1.0
    };
    let n_neg_fit = neg_rows.len();

    // 4. Build column-major matrix and train pure-Rust histogram GBDT.
    let n_total = n_pos + n_neg_fit;
    let mut x_cols: Vec<Vec<f64>> = (0..n_feats).map(|_| Vec::with_capacity(n_total)).collect();
    let mut y_vec: Vec<u8> = Vec::with_capacity(n_total);
    let mut w_vec: Vec<f64> = Vec::with_capacity(n_total);
    for r in pos_rows {
        for (col, &val) in x_cols.iter_mut().zip(&r.values) {
            col.push(val);
        }
        y_vec.push(1);
        w_vec.push(1.0);
    }
    for r in neg_rows {
        for (col, &val) in x_cols.iter_mut().zip(&r.values) {
            col.push(val);
        }
        y_vec.push(0);
        w_vec.push(neg_weight);
    }

    let t_fit = Instant::now();
    let cfg = GbdtTrainConfig::default();
    let gbdt = train_gbdt_binary(&x_cols, &y_vec, &w_vec, &cfg)?;
    let n_trees = gbdt.trees.len();
    tracing::info!(
        n_pos,
        n_neg_raw,
        n_neg_fit,
        n_trees,
        fit_seconds = format!("{:.2}", t_fit.elapsed().as_secs_f64()),
        "trained pure-Rust self-withholding GBDT prior"
    );

    let model = NovelPriorModel::from_gbdt(
        FEATURE_NAMES.iter().map(|s| (*s).to_string()).collect(),
        gbdt,
        -220.0,
        190.0,
        1.0,
        1e6,
    )?;
    let json_text = serde_json::to_string_pretty(&model)? + "\n";
    // Validate exact round-trip parse before publishing.
    let _ = NovelPriorModel::parse(&json_text)?;
    let sha = model_sha256(&json_text);
    if let Some(parent) = args.out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    fs::write(&args.out, &json_text)
        .with_context(|| format!("write trained prior to {}", args.out.display()))?;

    let elapsed = t0.elapsed().as_secs_f64();
    tracing::info!(
        out = %args.out.display(),
        sha256 = %sha,
        elapsed_seconds = format!("{elapsed:.1}"),
        "published self-withholding novel prior"
    );
    Ok(SelfTrainOutcome {
        out_path: args.out.clone(),
        sha256: sha,
        n_pos,
        n_neg_raw,
        n_neg_fit,
        n_trees,
        elapsed_seconds: elapsed,
        insufficient_positives: false,
    })
}

pub fn run(args: Args) -> anyhow::Result<()> {
    let outcome = train_self_withholding_prior(&args, false)?;
    println!(
        "Wrote {} (trees={}, pos={}, neg={} [fit={}], sha256={}, {:.1}s)",
        outcome.out_path.display(),
        outcome.n_trees,
        outcome.n_pos,
        outcome.n_neg_raw,
        outcome.n_neg_fit,
        &outcome.sha256[..12],
        outcome.elapsed_seconds
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_gtf_round_trips_exact_zero_based_coordinates() {
        let tx = isobath_reads::io::Transcript {
            id: "T1".into(),
            gene: "G1".into(),
            chrom: "chr1".into(),
            strand: '+',
            exons: vec![(100, 200), (500, 650), (900, 1000)],
        };
        let anchor = std::env::temp_dir().join("isobath_test_rt");
        let tmp = make_temp_dir(&anchor).unwrap();
        let p = tmp.0.join("t.gtf");
        write_gtf(&[&tx], &p).unwrap();
        let loaded = isobath_reads::io::read_gtf(&p).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].exons, tx.exons);
        assert_eq!(loaded[0].introns(), vec![(200, 500), (650, 900)]);
    }

    #[test]
    fn train_prior_cli_parses_and_validates() {
        let crate::Cmd::TrainPrior(args) = crate::Cli::try_parse_from([
            "isobath", "train-prior",
            "--bam", "reads.bam", "--gtf", "ann.gtf", "--genome", "ref.fa",
            "--preset", "r4-ont", "--out", "self_prior.json",
        ]).unwrap().cmd else { unreachable!() };
        args.validate().unwrap();
        assert_eq!(args.withhold_frac, 0.20);
        assert_eq!(args.max_negatives, 50_000);
        assert_eq!(args.min_positives, 300);
    }

    #[test]
    fn parse_exons_introns_matches_transcript_introns() {
        let introns = parse_exons_introns("100-200,500-650,900-1000").unwrap();
        assert_eq!(introns, vec![(200, 500), (650, 900)]);
        assert!(parse_exons_introns("100-200").is_none());
    }
}
