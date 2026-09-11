//! `marlin build-loci`: annotation + common BAM → per-locus graphs and read classes (JSONL).

use anyhow::Context;
use clap::Args as ClapArgs;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use rustc_hash::FxHashMap;
use marlin_locus::{build_locus, cluster_loci, BuiltLocus, LocusParams, LocusSequence};
use marlin_reads::io::{read_gtf, AlignedRead, PolyAParams};

#[derive(ClapArgs, Debug, Clone)]
pub struct Args {
    #[arg(long)]
    pub bam: PathBuf,
    #[arg(long)]
    pub gtf: PathBuf,
    /// Output JSONL, one BuiltLocus per line.
    #[arg(long)]
    pub out: PathBuf,
    /// Per-locus statistics TSV.
    #[arg(long)]
    pub stats: PathBuf,
    #[arg(long, default_value_t = 1)]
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
    #[arg(long, default_value_t = 20)]
    pub end_window: i64,
    /// Peak admissibility rule: "fraction" (of the largest peak; default) or "enrichment".
    #[arg(long, default_value = "fraction")]
    pub end_rule: String,
    /// Snap read ends to admissible transcript ends within this distance.
    #[arg(long, default_value_t = 50)]
    pub end_snap_tol: i64,
    /// Distance at which a read-end cluster counts as an annotated end and is dropped for it.
    /// Tightening this improves end accuracy against a simulator and costs it on real data, so it
    /// defaults to the same value as `end_snap_tol`; see docs/decision_log.md.
    #[arg(long, default_value_t = 50)]
    pub end_cluster_tol: i64,
    /// Interpret minimap2 `ts:+` as "transcript on the read's strand".
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub ts_relative_to_read: bool,
    /// Treat a read junction as ambiguous with annotated junctions shifted by up to this many bases.
    #[arg(long, default_value_t = 3)]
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
    /// Rate at which an unannotated junction is treated as an alignment error: reads carrying one
    /// also get the read-through chain, weighted by this rate (0 = off; the estimated fraction of
    /// chain-inconsistent reads is a natural value).
    #[arg(long, default_value_t = 0.0)]
    pub junction_error: f64,
    /// Tolerance (bp) of the clipped-exon test for alignments overhanging into the intron (0 = exact).
    #[arg(long, default_value_t = 10)]
    pub clip_site_tol: i64,
    /// Indexed genome FASTA (.fai next to it); enables the clipped-exon sequence test.
    #[arg(long)]
    pub genome: Option<PathBuf>,
    /// Restrict to one chromosome (name) for development.
    #[arg(long)]
    pub chrom: Option<String>,
    /// Skip loci with fewer reads than this.
    #[arg(long, default_value_t = 1)]
    pub min_reads: usize,
}

pub fn run(a: Args) -> anyhow::Result<()> {
    let t0 = std::time::Instant::now();
    let mut transcripts = read_gtf(&a.gtf).context("read gtf")?;
    if let Some(c) = &a.chrom {
        transcripts.retain(|t| &t.chrom == c);
    }
    tracing::info!("{} transcripts", transcripts.len());
    let loci = cluster_loci(&transcripts);
    tracing::info!("{} loci", loci.len());
    let params = LocusParams {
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
        end_window: a.end_window,
        end_snap_tol: a.end_snap_tol,
        end_cluster_tol: a.end_cluster_tol,
        ts_relative_to_read: a.ts_relative_to_read,
        ambig_shift: a.ambig_shift,
        min_clip_continues: a.min_clip_continues,
        min_terminal_overlap: a.min_terminal_overlap,
        end_splice_tol: a.end_splice_tol,
        clip_site_tol: a.clip_site_tol,
        junction_error: a.junction_error,
    };

    // Coordinate sweep. The BAM is sorted and loci on one strand are disjoint intervals, so an
    // alignment can only belong to a locus that has already started and has not yet ended. Once the
    // sweep passes a locus's end, no later alignment can reach it, so the locus is built and its
    // reads are released there and then. Peak memory is set by the reads of the loci still open,
    // not by the depth of the library.
    let chroms = marlin_reads::io::bam_chroms(&a.bam).context("read bam header")?;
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
    for v in by_key.values_mut() {
        v.sort_by_key(|&i| (loci[i].start, loci[i].end));
    }

    let mut out = BufWriter::new(File::create(&a.out)?);
    let mut st = BufWriter::new(File::create(&a.stats)?);
    writeln!(st, "locus\tchrom\tstrand\tstart\tend\tn_annot\tn_annot_in_graph\tn_segments\tn_reads\tn_unassignable\tn_classes\tn_paths")?;
    let mut genome_reader = match &a.genome {
        Some(g) => Some(noodles::fasta::io::indexed_reader::Builder::default().build_from_path(g).context("open genome")?),
        None => None,
    };

    let mut pending: FxHashMap<usize, Vec<AlignedRead>> = FxHashMap::default();
    let mut cursor: FxHashMap<(usize, char), usize> = FxHashMap::default();
    let mut batch: Vec<(usize, Vec<AlignedRead>, Option<LocusSequence>)> = Vec::new();
    let (mut n_assigned, mut n_built, mut n_seen, mut peak_open) = (0usize, 0usize, 0usize, 0usize);

    macro_rules! flush_batch {
        () => {{
            if !batch.is_empty() {
                let built: Vec<BuiltLocus> = batch
                    .par_iter()
                    .map(|(li, reads, sq)| {
                        let refs: Vec<&AlignedRead> = reads.iter().collect();
                        build_locus(&loci[*li], &transcripts, &refs, &params, sq.as_ref())
                    })
                    .collect();
                for b in &built {
                    serde_json::to_writer(&mut out, b)?;
                    out.write_all(b"\n")?;
                    writeln!(
                        st,
                        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                        b.spec.id, b.spec.chrom, b.spec.strand, b.spec.start, b.spec.end,
                        b.spec.transcripts.len(), b.annotated_paths.len(), b.graph.segments.len(),
                        b.n_reads, b.n_unassignable, b.classes.len(), b.n_paths
                    )?;
                }
                n_built += built.len();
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
                let sq = match genome_reader.as_mut() {
                    Some(reader) => {
                        let spec = &loci[li];
                        let s = noodles::core::Position::try_from((spec.start + 1) as usize).unwrap();
                        let e = noodles::core::Position::try_from(spec.end as usize).unwrap();
                        match reader.query(&noodles::core::Region::new(spec.chrom.as_str(), s..=e)) {
                            Ok(rec) => Some(LocusSequence { start: spec.start, seq: rec.sequence().as_ref().iter().map(|b| b.to_ascii_uppercase()).collect() }),
                            Err(err) => {
                                tracing::warn!("genome query failed for {}: {err}", spec.id);
                                None
                            }
                        }
                    }
                    None => None,
                };
                batch.push((li, reads, sq));
                if batch.len() >= 256 {
                    flush_batch!();
                }
            }
            cursor.insert(key, c);
        }};
    }

    let mut last_ref: Option<usize> = None;
    let mut failure: Option<anyhow::Error> = None;
    {
        let mut handle = |r: AlignedRead| -> anyhow::Result<()> {
            n_seen += 1;
            let ci = r.chrom_id;
            if only.is_some_and(|o| o != ci) {
                return Ok(());
            }
            let (rs, re) = r.span();
            if last_ref != Some(ci) {
                if let Some(prev) = last_ref {
                    retire_upto!((prev, '+'), i64::MAX);
                    retire_upto!((prev, '-'), i64::MAX);
                }
                last_ref = Some(ci);
            }
            retire_upto!((ci, '+'), rs);
            retire_upto!((ci, '-'), rs);

            let strands: &[char] = match r.strand(params.ts_relative_to_read) {
                Some('+') => &['+'],
                Some(_) => &['-'],
                None => &['+', '-'],
            };
            let mut best: Option<(i64, usize)> = None;
            let mut n_cand = 0usize;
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
                    let ov = re.min(loci[li].end) - rs.max(loci[li].start);
                    // `>=`, not `>`: when two loci overlap the alignment equally the later one
                    // wins, matching the `max_by_key` this replaces.
                    if best.is_none_or(|(b, _)| ov >= b) {
                        best = Some((ov, li));
                    }
                }
            }
            // An alignment whose transcript strand is unknown is used only when exactly one locus
            // can claim it, matching the batch assignment this replaces.
            if strands.len() == 2 && n_cand != 1 {
                return Ok(());
            }
            if let Some((_, li)) = best {
                pending.entry(li).or_default().push(r);
                n_assigned += 1;
                peak_open = peak_open.max(pending.len());
            }
            Ok(())
        };
        let (_, n_skipped) = marlin_reads::io::for_each_read(&a.bam, a.min_mapq, PolyAParams::default(), 0, |r| {
            if failure.is_some() {
                return;
            }
            if let Err(e) = handle(r) {
                failure = Some(e);
            }
        })
        .context("read bam")?;
        if let Some(e) = failure {
            return Err(e);
        }
        tracing::info!("{} alignments ({} skipped) in {:.1}s", n_seen, n_skipped, t0.elapsed().as_secs_f64());
    }
    if let Some(prev) = last_ref {
        retire_upto!((prev, '+'), i64::MAX);
        retire_upto!((prev, '-'), i64::MAX);
    }
    let keys: Vec<(usize, char)> = by_key.keys().copied().collect();
    for key in keys {
        retire_upto!(key, i64::MAX);
    }
    flush_batch!();
    tracing::info!(
        "{} alignments assigned to loci ({:.1}%); built {} loci in {:.1}s (at most {} loci open at once)",
        n_assigned,
        100.0 * n_assigned as f64 / n_seen.max(1) as f64,
        n_built,
        t0.elapsed().as_secs_f64(),
        peak_open
    );
    Ok(())
}
