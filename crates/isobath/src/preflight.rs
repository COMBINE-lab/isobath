//! Fast (<10 ms) pre-flight input checks that fail early with actionable remediation hints
//! before acquiring locks or running any heavy BAM/GTF I/O.

use anyhow::{bail, Context, Result};
use noodles::bam;
use noodles::sam::alignment::record::cigar::op::Kind;
use noodles::sam::alignment::record::data::field::Tag;
use rustc_hash::FxHashSet;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

/// Summary returned by fast pre-flight inspection.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct PreflightReport {
    pub bam_chroms: Vec<String>,
    pub sampled_spliced: usize,
    pub sampled_spliced_with_ts: usize,
}

fn append_ext(path: &Path, suffix: &str) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

fn strip_chr(name: &str) -> &str {
    name.strip_prefix("chr")
        .or_else(|| name.strip_prefix("CHR"))
        .unwrap_or(name)
}

fn has_chr_prefix_mismatch(a: &FxHashSet<String>, b: &FxHashSet<String>) -> Option<(String, String)> {
    let b_stripped: rustc_hash::FxHashMap<&str, &String> =
        b.iter().map(|s| (strip_chr(s.as_str()), s)).collect();
    for x in a {
        if let Some(&y) = b_stripped.get(strip_chr(x.as_str())) {
            if x != y {
                return Some((x.clone(), y.clone()));
            }
        }
    }
    None
}

/// Inspect BAM existence, header `@HD SO` sort order, contig list, and `ts` tags in the first
/// few hundred alignments.
pub fn check_bam(bam_path: &Path, warn_ts: bool) -> Result<PreflightReport> {
    if !bam_path.exists() {
        bail!(
            "BAM file not found: {}\nhint: check the --bam path",
            bam_path.display()
        );
    }
    let mut reader = bam::io::reader::Builder::default()
        .build_from_path(bam_path)
        .with_context(|| format!("failed to open BAM {}", bam_path.display()))?;
    let header = reader
        .read_header()
        .with_context(|| format!("failed to read BAM header from {}", bam_path.display()))?;

    // Fail immediately if the BAM header declares an unsupported sort order.
    if let Some(hd) = header.header() {
        if let Some(so) = hd.other_fields().get(b"SO") {
            let so_str = String::from_utf8_lossy(so.as_ref());
            if so_str != "coordinate" {
                bail!(
                    "BAM {} is not coordinate-sorted (@HD SO:{so_str})\nhint: sort it first with: samtools sort -o sorted.bam {}",
                    bam_path.display(),
                    bam_path.display()
                );
            }
        }
    }

    let bam_chroms: Vec<String> = header
        .reference_sequences()
        .keys()
        .map(|k| String::from_utf8_lossy(k.as_ref()).into_owned())
        .collect();
    if bam_chroms.is_empty() {
        bail!(
            "BAM header has no reference sequences: {}\nhint: ensure alignments were mapped to a reference genome",
            bam_path.display()
        );
    }

    // Lightly probe up to 500 primary mapped alignments to detect missing `ts`/`XS` strand tags.
    let ts_tag = Tag::from(*b"ts");
    let xs_tag = Tag::from(*b"XS");
    let mut sampled_mapped = 0usize;
    let mut sampled_spliced = 0usize;
    let mut sampled_spliced_with_strand_tag = 0usize;
    for rec in reader.records().take(1500) {
        let Ok(rec) = rec else { break };
        let flags = rec.flags();
        if flags.is_unmapped() || flags.is_secondary() || flags.is_supplementary() {
            continue;
        }
        sampled_mapped += 1;
        let is_spliced = rec
            .cigar()
            .iter()
            .filter_map(|o| o.ok())
            .any(|op| op.kind() == Kind::Skip);
        if is_spliced {
            sampled_spliced += 1;
            if rec.data().get(&ts_tag).is_some() || rec.data().get(&xs_tag).is_some() {
                sampled_spliced_with_strand_tag += 1;
            }
        }
        if sampled_mapped >= 500 {
            break;
        }
    }

    if warn_ts && sampled_spliced >= 20 && sampled_spliced_with_strand_tag == 0 {
        crate::ui::warn(&format!(
            "0 of {sampled_spliced} sampled spliced reads carry a `ts` or `XS` strand tag; ensure alignments were generated with `spearfish map-spliced` or `minimap2 -ax splice` (or pass `--library-orientation forward` for stranded libraries)"
        ));
    }

    Ok(PreflightReport {
        bam_chroms,
        sampled_spliced,
        sampled_spliced_with_ts: sampled_spliced_with_strand_tag,
    })
}

/// Check reference genome FASTA, its `.fai` index, and contig overlap with the BAM.
pub fn check_genome(genome_path: &Path, bam_chroms: &[String]) -> Result<()> {
    if !genome_path.exists() {
        bail!(
            "reference genome FASTA not found: {}\nhint: check the --genome path",
            genome_path.display()
        );
    }
    let fai_path = append_ext(genome_path, ".fai");
    if !fai_path.exists() {
        bail!(
            "FASTA index not found: {}\nhint: create it with: samtools faidx {}",
            fai_path.display(),
            genome_path.display()
        );
    }
    let f = File::open(&fai_path).with_context(|| format!("open {}", fai_path.display()))?;
    let mut fai_chroms = FxHashSet::default();
    for line in BufReader::new(f).lines() {
        let line = line?;
        if let Some(name) = line.split('\t').next() {
            if !name.is_empty() {
                fai_chroms.insert(name.to_string());
            }
        }
    }
    let bam_set: FxHashSet<String> = bam_chroms.iter().cloned().collect();
    if bam_set.intersection(&fai_chroms).next().is_none() {
        if let Some((b, g)) = has_chr_prefix_mismatch(&bam_set, &fai_chroms) {
            bail!(
                "no chromosome names match between BAM and genome FASTA (e.g., BAM has '{b}', FASTA has '{g}')\nhint: align reads against the same FASTA (matching 'chr' prefix conventions)"
            );
        }
        bail!(
            "no chromosome names match between BAM ({}) and genome FASTA ({})\nhint: verify that --bam and --genome use the same reference assembly",
            bam_chroms.first().map(String::as_str).unwrap_or("?"),
            fai_chroms.iter().next().map(String::as_str).unwrap_or("?")
        );
    }
    Ok(())
}

/// Quickly sample the first few hundred records of a GTF (plain or `.gz`) to check existence and
/// contig naming compatibility with the BAM before doing full GTF ingestion.
pub fn check_gtf(gtf_path: &Path, bam_chroms: &[String]) -> Result<()> {
    if !gtf_path.exists() {
        bail!(
            "reference GTF not found: {}\nhint: check the --gtf path (or omit --gtf for annotation-free de novo assembly)",
            gtf_path.display()
        );
    }
    let file = File::open(gtf_path).with_context(|| format!("open {}", gtf_path.display()))?;
    let reader: Box<dyn Read> = if gtf_path.extension().is_some_and(|e| e == "gz") {
        Box::new(flate2::read::MultiGzDecoder::new(file))
    } else {
        Box::new(file)
    };
    let mut gtf_chroms = FxHashSet::default();
    let mut seen_records = 0usize;
    let mut seen_exons = 0usize;
    for line in BufReader::new(reader).lines() {
        let line = line?;
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut cols = line.split('\t');
        let Some(chrom) = cols.next() else { continue };
        let _source = cols.next();
        let feature = cols.next().unwrap_or("");
        gtf_chroms.insert(chrom.to_string());
        seen_records += 1;
        if feature == "exon" {
            seen_exons += 1;
        }
        // Once we've seen plenty of contigs/exons, stop early.
        if seen_records >= 5000 && gtf_chroms.len() >= 10 {
            break;
        }
    }
    if seen_records == 0 {
        bail!(
            "GTF file contains no feature records: {}\nhint: ensure --gtf points to a valid GTF file",
            gtf_path.display()
        );
    }
    let bam_set: FxHashSet<String> = bam_chroms.iter().cloned().collect();
    if bam_set.intersection(&gtf_chroms).next().is_none() {
        // Only fail on sampled prefix if we scanned the whole file or found a clear chr-prefix mismatch.
        if let Some((b, g)) = has_chr_prefix_mismatch(&bam_set, &gtf_chroms) {
            bail!(
                "no chromosome names match between BAM and GTF (e.g., BAM has '{b}', GTF has '{g}')\nhint: use matching chromosome naming conventions (UCSC 'chr1' vs Ensembl '1')"
            );
        }
    }
    if seen_records >= 200 && seen_exons == 0 {
        crate::ui::warn(&format!(
            "no `exon` feature rows found in the first {seen_records} records of {}; isobath requires exon records with `transcript_id` attributes",
            gtf_path.display()
        ));
    }
    Ok(())
}

/// Run all pre-flight checks for an alignment-consuming command (`assemble`, `build-loci`, `train-prior`).
pub fn check_alignment_inputs(
    bam: &Path,
    genome: Option<&Path>,
    gtf: Option<&Path>,
    warn_ts: bool,
) -> Result<PreflightReport> {
    let report = check_bam(bam, warn_ts)?;
    if let Some(g) = genome {
        check_genome(g, &report.bam_chroms)?;
    }
    if let Some(ann) = gtf {
        check_gtf(ann, &report.bam_chroms)?;
    }
    Ok(report)
}
