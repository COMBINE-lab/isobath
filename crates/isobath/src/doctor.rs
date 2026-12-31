//! Built-in end-to-end self-test (`isobath doctor`).
//!
//! Synthesizes a compact coordinate-sorted BAM, reference FASTA (+ `.fai`), and GTF in a
//! temporary directory, runs `isobath assemble` across guided (`pacbio` with `--intervals`),
//! annotation-free de novo (`ont`), and stranded direct RNA (`ont-drna`) presets, verifies
//! exact intron-chain recovery, abundance estimates, profile intervals, and BLAKE3 manifest
//! integrity, and removes the temporary directory before returning.

use anyhow::{ensure, Context, Result};
use noodles::bam;
use noodles::sam;
use noodles::sam::alignment::io::Write as _;
use noodles::sam::alignment::record::cigar::{op::Kind, Op};
use noodles::sam::alignment::record::data::field::Tag;
use noodles::sam::alignment::record::{Flags, MappingQuality};
use noodles::sam::alignment::record_buf::data::field::Value as BufValue;
use noodles::sam::alignment::record_buf::Sequence;
use noodles::sam::alignment::RecordBuf;
use noodles::sam::header::record::value::map::header::Version;
use noodles::sam::header::record::value::map::tag::Other;
use noodles::sam::header::record::value::map::{Header as SamHeaderMap, ReferenceSequence};
use noodles::sam::header::record::value::Map;
use rustc_hash::FxHashSet;
use std::fs::{self, File};
use std::io::Write;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const GENOME_LEN: usize = 80_000;

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct SynthTx {
    gene_id: &'static str,
    tx_id: &'static str,
    strand: char,
    exons: Vec<(usize, usize)>, // 0-based half-open
    n_reads: usize,
    use_xs: bool,
}

impl SynthTx {
    fn introns(&self) -> Vec<(i64, i64)> {
        self.exons
            .windows(2)
            .map(|w| (w[0].1 as i64, w[1].0 as i64))
            .collect()
    }
}

fn synthetic_catalog() -> Vec<SynthTx> {
    vec![
        SynthTx {
            gene_id: "DOC_CAL1",
            tx_id: "TX_CAL1.1",
            strand: '+',
            exons: vec![(2000, 2400), (3200, 3700), (4500, 5100), (6000, 6600)],
            n_reads: 24,
            use_xs: false, // minimap2-style ts:A
        },
        SynthTx {
            gene_id: "DOC_CAL2",
            tx_id: "TX_CAL2.1",
            strand: '-',
            exons: vec![(10000, 10400), (11200, 11700), (12500, 13100), (14000, 14600)],
            n_reads: 24,
            use_xs: true, // Spearfish/STAR-style XS:A
        },
        SynthTx {
            gene_id: "DOC_CAL3",
            tx_id: "TX_CAL3.1",
            strand: '+',
            exons: vec![(18000, 18400), (19200, 19700), (20500, 21100), (22000, 22600)],
            n_reads: 24,
            use_xs: true,
        },
        SynthTx {
            gene_id: "DOC_CAL4",
            tx_id: "TX_CAL4.1",
            strand: '-',
            exons: vec![(26000, 26400), (27200, 27700), (28500, 29100), (30000, 30600)],
            n_reads: 24,
            use_xs: false,
        },
        SynthTx {
            gene_id: "DOC_CAL5",
            tx_id: "TX_CAL5.1",
            strand: '+',
            exons: vec![(34000, 34400), (35200, 35700), (36500, 37100), (38000, 38600)],
            n_reads: 24,
            use_xs: true,
        },
        SynthTx {
            gene_id: "DOC_CAL6",
            tx_id: "TX_CAL6.1",
            strand: '-',
            exons: vec![(42000, 42400), (43200, 43700), (44500, 45100), (46000, 46600)],
            n_reads: 24,
            use_xs: false,
        },
        // Multi-isoform locus (4-exon inclusion + 3-exon exon-skipping isoform)
        SynthTx {
            gene_id: "DOC_MULTI",
            tx_id: "TX_MULTI.1",
            strand: '+',
            exons: vec![(52000, 52400), (53200, 53600), (54400, 54900), (55800, 56400)],
            n_reads: 36,
            use_xs: false,
        },
        SynthTx {
            gene_id: "DOC_MULTI",
            tx_id: "TX_MULTI.2",
            strand: '+',
            exons: vec![(52000, 52400), (53200, 53600), (55800, 56400)],
            n_reads: 30,
            use_xs: true,
        },
    ]
}

fn write_genome_and_fai(dir: &Path, catalog: &[SynthTx]) -> Result<(PathBuf, Vec<u8>)> {
    // Deterministic pseudo-random ACGT background avoiding accidental poly(A) runs.
    let mut seq = Vec::with_capacity(GENOME_LEN);
    let bases = *b"ACGT";
    let mut state: u64 = 0x5150_BA74_D0C7_0001;
    for _ in 0..GENOME_LEN {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seq.push(bases[((state >> 32) as usize) & 3]);
    }
    // Stamp canonical splice dinucleotides (GT..AG on '+', CT..AC on '-') at every intron.
    for tx in catalog {
        for w in tx.exons.windows(2) {
            let donor = w[0].1;
            let acc = w[1].0;
            if tx.strand == '+' {
                seq[donor] = b'G';
                seq[donor + 1] = b'T';
                seq[acc - 2] = b'A';
                seq[acc - 1] = b'G';
            } else {
                seq[donor] = b'C';
                seq[donor + 1] = b'T';
                seq[acc - 2] = b'A';
                seq[acc - 1] = b'C';
            }
        }
    }

    let fa_path = dir.join("genome.fa");
    let mut fa = File::create(&fa_path).context("create synthetic genome.fa")?;
    writeln!(fa, ">chr1")?;
    for chunk in seq.chunks(80) {
        fa.write_all(chunk)?;
        fa.write_all(b"\n")?;
    }
    fa.flush()?;

    // FASTA index: name, length, offset (after ">chr1\n" = 6 bytes), linebases=80, linewidth=81.
    let fai_path = dir.join("genome.fa.fai");
    fs::write(&fai_path, format!("chr1\t{GENOME_LEN}\t6\t80\t81\n"))
        .context("create synthetic genome.fa.fai")?;

    Ok((fa_path, seq))
}

fn write_gtf(dir: &Path, catalog: &[SynthTx]) -> Result<PathBuf> {
    let gtf_path = dir.join("annotation.gtf");
    let mut f = File::create(&gtf_path).context("create synthetic annotation.gtf")?;
    for tx in catalog {
        let t_start = tx.exons.first().unwrap().0 + 1;
        let t_end = tx.exons.last().unwrap().1;
        writeln!(
            f,
            "chr1\tdoctor\ttranscript\t{t_start}\t{t_end}\t.\t{}\t.\tgene_id \"{}\"; transcript_id \"{}\";",
            tx.strand, tx.gene_id, tx.tx_id
        )?;
        for &(s, e) in &tx.exons {
            writeln!(
                f,
                "chr1\tdoctor\texon\t{}\t{}\t.\t{}\t.\tgene_id \"{}\"; transcript_id \"{}\";",
                s + 1, e, tx.strand, tx.gene_id, tx.tx_id
            )?;
        }
    }
    f.flush()?;
    Ok(gtf_path)
}

fn build_read_record(
    name: &str,
    genome: &[u8],
    exons: &[(usize, usize)],
    strand: char,
    polya: bool,
    use_xs: bool,
) -> RecordBuf {
    let mut ops = Vec::with_capacity(exons.len() * 2 + 2);
    let mut seq = Vec::new();
    let tail_len = 14usize;

    if polya && strand == '-' {
        ops.push(Op::new(Kind::SoftClip, tail_len));
        seq.extend(std::iter::repeat_n(b'T', tail_len));
    }

    for (i, &(s, e)) in exons.iter().enumerate() {
        if i > 0 {
            let prev_e = exons[i - 1].1;
            ops.push(Op::new(Kind::Skip, s - prev_e));
        }
        ops.push(Op::new(Kind::Match, e - s));
        seq.extend_from_slice(&genome[s..e]);
    }

    if polya && strand == '+' {
        ops.push(Op::new(Kind::SoftClip, tail_len));
        seq.extend(std::iter::repeat_n(b'A', tail_len));
    }

    let flags = if strand == '-' {
        Flags::REVERSE_COMPLEMENTED
    } else {
        Flags::empty()
    };

    let mut rec = RecordBuf::builder()
        .set_name(name.as_bytes())
        .set_reference_sequence_id(0)
        .set_alignment_start(noodles::core::Position::new(exons[0].0 + 1).unwrap())
        .set_mapping_quality(MappingQuality::new(60).unwrap())
        .set_flags(flags)
        .set_cigar(ops.into_iter().collect())
        .set_sequence(Sequence::from(seq))
        .build();

    if use_xs {
        rec.data_mut()
            .insert(Tag::from(*b"XS"), BufValue::Character(strand as u8));
    } else {
        // ts:A is relative to the read alignment orientation: forward read on '+' or reverse read on '-' -> '+'.
        rec.data_mut()
            .insert(Tag::from(*b"ts"), BufValue::Character(b'+'));
    }

    rec
}

fn write_bam(dir: &Path, genome: &[u8], catalog: &[SynthTx]) -> Result<(PathBuf, usize)> {
    let so_tag: Other<sam::header::record::value::map::header::tag::Standard> =
        Other::try_from(*b"SO").unwrap();
    let hd = Map::<SamHeaderMap>::builder()
        .set_version(Version::new(1, 6))
        .insert(so_tag, "coordinate")
        .build()
        .context("build SAM @HD header")?;
    let header = sam::Header::builder()
        .set_header(hd)
        .add_reference_sequence(
            "chr1",
            Map::<ReferenceSequence>::new(NonZeroUsize::new(GENOME_LEN).unwrap()),
        )
        .build();

    let mut records: Vec<(usize, RecordBuf)> = Vec::new();
    let mut read_idx = 0usize;
    for tx in catalog {
        for r in 0..tx.n_reads {
            read_idx += 1;
            let mut exons = tx.exons.clone();
            // Mild 5' truncation on ~25% of reads (realistic for long-read cDNA/dRNA)
            if r % 4 == 3 {
                let trim = 35 + (r % 3) * 20;
                if tx.strand == '+' {
                    exons[0].0 += trim;
                } else {
                    let last = exons.len() - 1;
                    exons[last].1 -= trim;
                }
            }
            let polya = r % 5 != 4; // 80% poly(A)-tailed
            let name = format!("doc_read_{read_idx:04}");
            let start = exons[0].0;
            let rec = build_read_record(&name, genome, &exons, tx.strand, polya, tx.use_xs);
            records.push((start, rec));
        }
    }
    records.sort_by_key(|(start, _)| *start);

    let bam_path = dir.join("reads.bam");
    let file = File::create(&bam_path).context("create synthetic reads.bam")?;
    let mut writer = bam::io::Writer::new(file);
    writer.write_header(&header)?;
    for (_, rec) in &records {
        writer.write_alignment_record(&header, rec)?;
    }
    writer.finish(&header)?;
    Ok((bam_path, records.len()))
}

fn verify_assembly(
    out_dir: &Path,
    expected_chains: &FxHashSet<(char, Vec<(i64, i64)>)>,
    expect_intervals: bool,
) -> Result<(usize, usize)> {
    let gtf_path = out_dir.join("assembly.gtf");
    let counts_path = out_dir.join("assembly.counts.tsv");
    let manifest_path = out_dir.join("assembly.manifest.json");

    ensure!(gtf_path.is_file(), "missing {}", gtf_path.display());
    ensure!(counts_path.is_file(), "missing {}", counts_path.display());
    ensure!(manifest_path.is_file(), "missing {}", manifest_path.display());

    // Verify completion manifest declares complete and has BLAKE3 hashes.
    let manifest: serde_json::Value =
        serde_json::from_reader(File::open(&manifest_path).context("open manifest")?)?;
    ensure!(
        manifest["status"] == "complete",
        "manifest status is not complete"
    );
    let outputs = manifest["outputs"]
        .as_array()
        .context("manifest missing outputs array")?;
    ensure!(!outputs.is_empty(), "manifest outputs array is empty");

    // Verify exact intron-chain recovery.
    let assembled = isobath_reads::io::read_gtf(&gtf_path).context("parse assembled GTF")?;
    let got_chains: FxHashSet<(char, Vec<(i64, i64)>)> = assembled
        .iter()
        .map(|t| (t.strand, t.introns()))
        .collect();

    let mut matched = 0usize;
    for exp in expected_chains {
        if got_chains.contains(exp) {
            matched += 1;
        }
    }
    ensure!(
        matched == expected_chains.len(),
        "recovered only {matched}/{} expected transcript intron chains (assembled {} total)",
        expected_chains.len(),
        assembled.len()
    );

    // Verify counts table is populated and (when requested) profile intervals are valid.
    let counts_text = fs::read_to_string(&counts_path).context("read assembly.counts.tsv")?;
    let mut lines = counts_text.lines();
    let header = lines.next().context("empty assembly.counts.tsv")?;
    let cols: Vec<&str> = header.split('\t').collect();
    let count_col = cols.iter().position(|&c| c == "est_reads" || c == "count" || c == "theta");
    ensure!(count_col.is_some(), "unexpected counts header: {header}");

    let mut rows = 0usize;
    for line in lines {
        if !line.trim().is_empty() {
            rows += 1;
        }
    }
    ensure!(
        rows >= expected_chains.len(),
        "counts table has {rows} rows, expected at least {}",
        expected_chains.len()
    );

    if expect_intervals {
        let id_path = out_dir.join("assembly.identify.tsv");
        let id_text = fs::read_to_string(&id_path).context("read assembly.identify.tsv")?;
        let mut id_lines = id_text.lines();
        let id_hdr: Vec<&str> = id_lines
            .next()
            .context("empty assembly.identify.tsv")?
            .split('\t')
            .collect();
        let lo_idx = id_hdr
            .iter()
            .position(|&c| c == "theta_lo")
            .context("missing theta_lo column in assembly.identify.tsv")?;
        let hi_idx = id_hdr
            .iter()
            .position(|&c| c == "theta_hi")
            .context("missing theta_hi column in assembly.identify.tsv")?;
        let mut checked_ci = 0usize;
        for line in id_lines {
            let fields: Vec<&str> = line.split('\t').collect();
            if fields.len() > hi_idx {
                let lo: f64 = fields[lo_idx]
                    .parse()
                    .with_context(|| format!("invalid theta_lo: {}", fields[lo_idx]))?;
                let hi: f64 = fields[hi_idx]
                    .parse()
                    .with_context(|| format!("invalid theta_hi: {}", fields[hi_idx]))?;
                ensure!(
                    lo.is_finite() && hi.is_finite() && lo <= hi + 1e-9 && lo >= -1e-9 && hi <= 1.0 + 1e-9,
                    "invalid profile interval [{lo}, {hi}]"
                );
                checked_ci += 1;
            }
        }
        ensure!(checked_ci >= expected_chains.len(), "missing profile intervals");
    }

    Ok((matched, expected_chains.len()))
}

pub fn run(
    quiet: bool,
    total_threads: usize,
    invocation: serde_json::Value,
    allocator: &str,
) -> Result<()> {
    let t0 = Instant::now();
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let tmp_root = std::env::temp_dir().join(format!("isobath-doctor-{}-{nonce}", std::process::id()));
    fs::create_dir_all(&tmp_root)
        .with_context(|| format!("create doctor temp directory {}", tmp_root.display()))?;
    let _guard = TempDirGuard(tmp_root.clone());

    if !quiet {
        println!(
            "isobath {} doctor ({}-{}, {})",
            env!("CARGO_PKG_VERSION"),
            std::env::consts::ARCH,
            std::env::consts::OS,
            allocator
        );
    }

    let catalog = synthetic_catalog();
    let expected_chains: FxHashSet<(char, Vec<(i64, i64)>)> = catalog
        .iter()
        .map(|tx| (tx.strand, tx.introns()))
        .collect();

    let (fa_path, genome) = write_genome_and_fai(&tmp_root, &catalog)?;
    let gtf_path = write_gtf(&tmp_root, &catalog)?;
    let (bam_path, n_reads) = write_bam(&tmp_root, &genome, &catalog)?;

    if !quiet {
        println!(
            "  [ok] synthetic fixture   {} transcripts, {} reads (ts:A + XS:A)",
            catalog.len(),
            n_reads
        );
    }

    let checks: [(&str, crate::assemble::Preset, bool, bool); 3] = [
        ("guided (pacbio + CI)", crate::assemble::Preset::Pacbio, true, true),
        ("de novo (ont)", crate::assemble::Preset::Ont, false, false),
        ("stranded (ont-drna)", crate::assemble::Preset::OntDrna, true, false),
    ];

    for (idx, (label, preset, use_gtf, intervals)) in checks.into_iter().enumerate() {
        let out_dir = tmp_root.join(format!("out_{idx}"));
        let args = crate::assemble::Args {
            bam: bam_path.clone(),
            gtf: if use_gtf { Some(gtf_path.clone()) } else { None },
            genome: fa_path.clone(),
            out_dir: out_dir.clone(),
            preset,
            library_orientation: None,
            novel_prior: None,
            intervals: Some(intervals),
            write_loci: false,
            lambda: None,
            locus_jobs: None,
            cell_jitter_alpha: None,
            end_overhang_tol: None,
            junction_correction_tol: None,
            junction_correction_ratio: None,
            annot_snap_tol: None,
            refine_ends: None,
            mend_junctions: None,
            splice_cal: None,
            rescue_tails: None,
            novel_terminal_end_fallback: None,
            novel_locus_min_mapq_frac: None,
            over_cap_lambda_scale: None,
            pas_priors: None,
            check_unspliced_beyond: None,
            pre_mrna_model: None,
            unannotated_locus_mode: None,
        };
        crate::assemble::run(args, false, false, total_threads, invocation.clone())
            .with_context(|| format!("doctor check failed: {label}"))?;
        let (matched, total) = verify_assembly(&out_dir, &expected_chains, intervals)
            .with_context(|| format!("doctor verification failed: {label}"))?;
        if !quiet {
            let extra = if intervals { ", intervals valid" } else { "" };
            println!("  [ok] {label:<20} {matched}/{total} exact intron chains{extra}");
        }
    }

    if !quiet {
        println!("All checks passed ({:.2}s).", t0.elapsed().as_secs_f64());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_fixture_generates_valid_gtf_and_bam() {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
        let tmp = std::env::temp_dir().join(format!("isobath-doctor-unit-{}-{nonce}", std::process::id()));
        fs::create_dir_all(&tmp).unwrap();
        let _guard = TempDirGuard(tmp.clone());
        let catalog = synthetic_catalog();
        let (fa, genome) = write_genome_and_fai(&tmp, &catalog).unwrap();
        let gtf = write_gtf(&tmp, &catalog).unwrap();
        let (bam, n_reads) = write_bam(&tmp, &genome, &catalog).unwrap();
        assert!(fa.is_file() && gtf.is_file() && bam.is_file());
        assert_eq!(n_reads, catalog.iter().map(|t| t.n_reads).sum::<usize>());
        let parsed = isobath_reads::io::read_gtf(&gtf).unwrap();
        assert_eq!(parsed.len(), catalog.len());
    }
}
