//! Real-locus construction: annotated transcripts + aligned reads → segment graph, read chains,
//! read classes, and annotated paths, all in transcript orientation (segment 0 is 5'-most).

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use marlin_graph::{EdgeKind, GraphExport, Path, SegId, Segment, SpliceGraph};
use marlin_reads::io::{AlignedRead, Transcript};
use marlin_reads::{collapse, ReadClass, ReadObs};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LocusParams {
    /// Reads required for an unannotated junction to enter the graph.
    pub min_junction_reads: u32,
    /// Additionally, an unannotated junction needs at least this fraction of the locus's spliced
    /// reads (guards against alignment noise at high depth).
    pub min_junction_frac: f64,
    /// Reads required for a read-start cluster to become an admissible 5' end.
    pub min_start_reads: u32,
    /// A read-end peak becomes an admissible end when its count is at least this many times the
    /// local background (read ends per window within ±`bg_span` bp, the peak window excluded).
    pub min_peak_enrichment: f64,
    /// Half-width (bp) of the local background window around a peak.
    pub bg_span: i64,
    /// Half-width (bp) excluded around the peak when measuring the background (a genuine TSS has a
    /// downstream tail of short truncations that must not count as background).
    pub bg_exclude: i64,
    /// Admissibility rule for read-end peaks: "fraction" (peak count ≥ `min_start_frac` /
    /// `min_end_frac` of the largest peak in the locus; the v14 rule) or "enrichment" (peak count
    /// ≥ `min_peak_enrichment` × local background per window).
    pub end_rule: String,
    /// Fraction of the largest start peak required under the "fraction" rule.
    pub min_start_frac: f64,
    /// Poly(A)-tailed reads required for a read-end cluster to become an admissible 3' end.
    pub min_polya_reads: u32,
    /// Poly(A) fraction of the largest poly(A) end cluster required for a read-end cluster.
    pub min_polya_frac: f64,
    /// Read-end clusters without poly(A) evidence become admissible 3' ends with at least this
    /// many reads and `min_end_frac` of the largest end cluster (protocols without poly(A) tails).
    pub min_end_reads: u32,
    pub min_end_frac: f64,
    /// Maximum shift when snapping a read junction to a known splice site.
    pub snap_tol: i64,
    /// Window for clustering read ends.
    pub end_window: i64,
    /// Read 5'/3' ends within this distance of an admissible transcript end are snapped to it, so
    /// that a read ending a few bases short of a TES counts as ending at the TES.
    pub end_snap_tol: i64,
    /// Distance at which a read-end cluster is treated as the same site as an annotated transcript
    /// end, and so discarded in favour of the annotated coordinate. Kept separate from
    /// `end_snap_tol`, which absorbs alignment jitter when attaching a read to an admissible end:
    /// that wants to be generous, while this wants to be strict, because a novel isoform whose end
    /// lies a little way from an annotated one is exactly the case worth keeping.
    pub end_cluster_tol: i64,
    /// Whether `ts:+` means "transcript on the same strand as the read".
    pub ts_relative_to_read: bool,
    /// A read junction (d, a) is treated as ambiguous with any annotated junction (d+δ, a+δ),
    /// 0 < |δ| ≤ `ambig_shift`, i.e. the same intron placed a few bases away. 0 disables.
    pub ambig_shift: i64,
    /// A soft clip of at least this many bases at a read end that lies on a splice site (excluding
    /// poly(A) clips at the 3' end) marks a clipped short terminal exon: the end is neither a
    /// transcript-end observation nor evidence for an end cluster.
    pub min_clip_continues: usize,
    /// A read's terminal segment is dropped from its chain when the read covers it by fewer than
    /// this many bases and the read end is not at an annotated transcript end (alignment overrun
    /// into a neighbouring micro-segment). 0 disables.
    #[serde(default)]
    pub min_terminal_overlap: i64,
    /// Read-end clusters within this distance of a splice site do not become admissible ends
    /// (reads that lost a short terminal exon pile up at the next splice site). 0 disables.
    #[serde(default)]
    pub end_splice_tol: i64,
    /// Probability that an observed unannotated junction is an alignment error rather than a real
    /// intron. When positive, every read carrying such a junction also gets the chain it would have
    /// had if the aligner had read through instead, weighted by this rate, so the read supports the
    /// transcripts it would support under the corrected alignment instead of falling to the
    /// background. 0 disables.
    #[serde(default)]
    pub junction_error: f64,
    /// Tolerance (bp) for the clipped-exon test: a clipped read end up to this far into the intron
    /// next to a splice site is tested against the exon on the other side of that junction, with
    /// the intronic overhang taken into account. 0 = use `snap_tol` and exact positions.
    #[serde(default)]
    pub clip_site_tol: i64,
}

impl Default for LocusParams {
    fn default() -> Self {
        Self { min_junction_reads: 2, min_junction_frac: 0.002, min_start_reads: 5, min_start_frac: 0.05, end_rule: "fraction".to_string(), min_peak_enrichment: 5.0, bg_span: 600, bg_exclude: 100, min_polya_reads: 3, min_polya_frac: 0.01, min_end_reads: 5, min_end_frac: 0.05, snap_tol: 5, end_window: 20, end_snap_tol: 50, end_cluster_tol: 50, ts_relative_to_read: true, ambig_shift: 3, min_clip_continues: 10, min_terminal_overlap: 0, end_splice_tol: 0, clip_site_tol: 0, junction_error: 0.0 }
    }
}

/// A strand-specific cluster of overlapping annotated transcripts.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LocusSpec {
    pub id: String,
    pub chrom: String,
    pub strand: char,
    pub start: i64,
    pub end: i64,
    /// Indices into the transcript list.
    pub transcripts: Vec<usize>,
}

/// Clusters transcripts into loci by span overlap on the same (chrom, strand).
pub fn cluster_loci(transcripts: &[Transcript]) -> Vec<LocusSpec> {
    let mut by_key: FxHashMap<(String, char), Vec<usize>> = FxHashMap::default();
    for (i, t) in transcripts.iter().enumerate() {
        if t.exons.is_empty() || t.strand == '.' {
            continue;
        }
        by_key.entry((t.chrom.clone(), t.strand)).or_default().push(i);
    }
    let mut keys: Vec<_> = by_key.keys().cloned().collect();
    keys.sort();
    let mut out = Vec::new();
    for key in keys {
        let mut idx = by_key.remove(&key).unwrap();
        idx.sort_by_key(|&i| transcripts[i].span());
        let mut cur: Option<LocusSpec> = None;
        for i in idx {
            let (s, e) = transcripts[i].span();
            match cur.as_mut() {
                Some(l) if s < l.end => {
                    l.end = l.end.max(e);
                    l.transcripts.push(i);
                }
                _ => {
                    if let Some(l) = cur.take() {
                        out.push(l);
                    }
                    cur = Some(LocusSpec { id: String::new(), chrom: key.0.clone(), strand: key.1, start: s, end: e, transcripts: vec![i] });
                }
            }
        }
        if let Some(l) = cur.take() {
            out.push(l);
        }
    }
    for (k, l) in out.iter_mut().enumerate() {
        l.id = format!("L{k}_{}_{}_{}_{}", l.chrom, l.strand, l.start, l.end);
    }
    out
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BuiltLocus {
    pub spec: LocusSpec,
    /// Segments in transcript order with genomic coordinates.
    pub graph: GraphExport,
    pub classes: Vec<ReadClass>,
    /// (transcript id, path) for annotated transcripts representable in the graph.
    pub annotated_paths: Vec<(String, Path)>,
    pub n_reads: usize,
    pub n_unassignable: usize,
    pub n_paths: f64,
    /// Refined coordinates for read-derived transcript ends, as (position in the graph, position the
    /// reads agree on). The graph is built on the first so that clustering stays robust; a reported
    /// transcript ending here is emitted at the second, which is the better estimate of where the
    /// molecule ended. Annotated ends are exact already and do not appear.
    #[serde(default)]
    pub end_refine: Vec<(i64, i64)>,
}

impl BuiltLocus {
    /// Maps genomic exons (sorted, half-open) onto this locus's segments, in transcript order.
    /// Returns None if an internal exon boundary is not a segment boundary or a base is uncovered.
    pub fn path_for_exons(&self, exons: &[(i64, i64)]) -> Option<Path> {
        let forward = self.spec.strand == '+';
        // Segments in genomic order.
        let mut segs: Vec<(i64, i64, SegId)> = self.graph.segments.iter().map(|s| (s.start, s.end, s.id)).collect();
        segs.sort_unstable();
        let seg_at = |pos: i64| -> Option<usize> {
            let i = segs.partition_point(|c| c.1 <= pos);
            if i < segs.len() && segs[i].0 <= pos && pos < segs[i].1 { Some(i) } else { None }
        };
        let mut ids: Vec<SegId> = Vec::new();
        for (k, &(s, e)) in exons.iter().enumerate() {
            let i0 = seg_at(s)?;
            let i1 = seg_at(e - 1)?;
            if k > 0 && segs[i0].0 != s {
                return None;
            }
            if k + 1 < exons.len() && segs[i1].1 != e {
                return None;
            }
            for i in i0..=i1 {
                // Segments must be contiguous in coordinates within an exon.
                if i > i0 && segs[i].0 != segs[i - 1].1 {
                    return None;
                }
                ids.push(segs[i].2);
            }
        }
        if !forward {
            ids.reverse();
        }
        Some(Path(ids))
    }
}

#[derive(Default, Debug, Clone)]
struct EndCluster {
    /// Anchor of the best-scoring window. Segment boundaries and the graph are built on this.
    pos: i64,
    /// Position within the cluster that the most reads share. Reported as the transcript's end,
    /// where it is a better estimate than the window anchor without perturbing the graph.
    mode: i64,
    n: u32,
    n_polya: u32,
    /// Local background: read ends per window within ±bg_span bp, excluding the peak window.
    bg_per_window: f64,
}

/// Peak-based clustering of read-end positions: repeatedly take the position with the most reads,
/// form a cluster from all reads within ±window/2 of it, remove them, and continue while the peak
/// holds at least `min_peak` reads. Unlike single-linkage chaining, a diffuse continuum of
/// truncated ends does not merge into one large pseudo-cluster.
fn cluster_positions(xs: Vec<(i64, bool)>, window: i64, min_peak: u32, bg_span: i64, bg_exclude: i64) -> Vec<EndCluster> {
    let half = (window / 2).max(1);
    let mut counts: FxHashMap<i64, (u32, u32)> = FxHashMap::default();
    for (p, pa) in xs {
        let e = counts.entry(p).or_insert((0, 0));
        e.0 += 1;
        if pa {
            e.1 += 1;
        }
    }
    let mut positions: Vec<i64> = counts.keys().copied().collect();
    positions.sort_unstable();
    let mut alive: Vec<bool> = vec![true; positions.len()];
    let mut out: Vec<EndCluster> = Vec::new();
    loop {
        // Window sums around every alive position; pick the best peak.
        let mut best: Option<(u32, usize)> = None;
        for (i, &p) in positions.iter().enumerate() {
            if !alive[i] {
                continue;
            }
            let mut n = 0u32;
            let mut j = i;
            while j > 0 && positions[j - 1] >= p - half {
                j -= 1;
            }
            while j < positions.len() && positions[j] <= p + half {
                if alive[j] {
                    n += counts[&positions[j]].0;
                }
                j += 1;
            }
            let key = (n, i);
            if best.map(|b| key.0 > b.0 || (key.0 == b.0 && counts[&p].0 > counts[&positions[b.1]].0)).unwrap_or(true) {
                best = Some(key);
            }
        }
        let Some((n, i)) = best else { break };
        if n < min_peak.max(1) {
            break;
        }
        let p = positions[i];
        let mut n_polya = 0u32;
        let mut j = i;
        while j > 0 && positions[j - 1] >= p - half {
            j -= 1;
        }
        // The window sum locates the cluster robustly, but the position the reads most agree on is
        // the better estimate of where the transcript ends, so both are kept: `pos` anchors the
        // segment boundary and the graph, `mode` is the coordinate reported for a transcript ending
        // here. Moving the graph itself onto the mode was measured and costs discovery accuracy.
        let mut mode = p;
        let mut mode_n = 0u32;
        while j < positions.len() && positions[j] <= p + half {
            if alive[j] {
                let (cn, cpa) = counts[&positions[j]];
                n_polya += cpa;
                if cn > mode_n {
                    mode_n = cn;
                    mode = positions[j];
                }
                alive[j] = false;
            }
            j += 1;
        }
        // Local background from all ends (alive or not) within ±bg_span, excluding ±bg_exclude.
        let excl = bg_exclude.max(half);
        let mut bg = 0u32;
        let mut k = positions.partition_point(|&x| x < p - bg_span);
        while k < positions.len() && positions[k] <= p + bg_span {
            let x = positions[k];
            if (x - p).abs() > excl {
                bg += counts[&x].0;
            }
            k += 1;
        }
        let n_windows = ((2 * (bg_span - excl)) as f64 / window as f64).max(1.0);
        out.push(EndCluster { pos: p, mode, n, n_polya, bg_per_window: bg as f64 / n_windows });
    }
    out
}

/// Genomic sequence of a locus region (uppercase), used to recognise clipped terminal exons.
#[derive(Clone, Debug)]
pub struct LocusSequence {
    pub start: i64,
    pub seq: Vec<u8>,
}

impl LocusSequence {
    fn slice(&self, s: i64, e: i64) -> Option<&[u8]> {
        let (a, b) = (s - self.start, e - self.start);
        if a < 0 || b > self.seq.len() as i64 || a >= b {
            return None;
        }
        Some(&self.seq[a as usize..b as usize])
    }
}

/// Identity between two byte strings of equal length (case-insensitive).
fn identity(a: &[u8], b: &[u8]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let m = a.iter().zip(b).filter(|(x, y)| x.eq_ignore_ascii_case(y)).count();
    m as f64 / a.len() as f64
}

/// Builds one locus. `reads` must already be assigned to this locus (same chrom and strand).
/// `genome`, when given, lets clipped read ends on splice sites be tested against the adjacent
/// exon sequence (clipped short terminal exon vs genuine transcript end).
pub fn build_locus(spec: &LocusSpec, transcripts: &[Transcript], reads: &[&AlignedRead], p: &LocusParams, genome: Option<&LocusSequence>) -> BuiltLocus {
    let annotated: Vec<&Transcript> = spec.transcripts.iter().map(|&i| &transcripts[i]).collect();
    let forward = spec.strand == '+';

    // 1. Splice sites and junction support.
    let mut ann_junctions: FxHashSet<(i64, i64)> = FxHashSet::default();
    let mut sites: FxHashSet<i64> = FxHashSet::default();
    for t in &annotated {
        for (d, a) in t.introns() {
            ann_junctions.insert((d, a));
            sites.insert(d);
            sites.insert(a);
        }
    }
    // Canonicalize splice sites: every raw read junction side snaps to the annotated site within
    // `snap_tol` if there is one, else to the most-supported raw site within `snap_tol` (ties to the
    // smallest position). Junction support is then counted on canonical junctions.
    let mut raw_counts: FxHashMap<i64, u32> = FxHashMap::default();
    for r in reads {
        for w in r.blocks.windows(2) {
            *raw_counts.entry(w[0].1).or_insert(0) += 1;
            *raw_counts.entry(w[1].0).or_insert(0) += 1;
        }
    }
    // Splice-site canonicalization. A raw site keeps its own position if it is annotated or has at
    // least `min_junction_reads` reads on its own (distinct sites a few bases apart can both be
    // real). Otherwise it snaps to the best site within `snap_tol`: annotated first, then the most
    // supported, then the smallest position, so that scattered weak sites merge onto one.
    let mut site_list: Vec<(i64, u32, bool)> = sites.iter().map(|&x| (x, raw_counts.get(&x).copied().unwrap_or(0), true)).collect();
    for (&x, &n) in &raw_counts {
        if !sites.contains(&x) {
            site_list.push((x, n, false));
        }
    }
    site_list.sort_unstable();
    let snap = |x: i64| -> i64 {
        if sites.contains(&x) || raw_counts.get(&x).copied().unwrap_or(0) >= p.min_junction_reads {
            return x;
        }
        let lo = site_list.partition_point(|s| s.0 < x - p.snap_tol);
        let mut best: Option<(bool, u32, i64)> = None;
        let mut i = lo;
        while i < site_list.len() && site_list[i].0 <= x + p.snap_tol {
            let (pos, n, ann) = site_list[i];
            let key = (ann, n, -pos);
            if best.map(|b| key > b).unwrap_or(true) {
                best = Some(key);
            }
            i += 1;
        }
        best.map(|b| -b.2).unwrap_or(x)
    };
    let mut jsupport: FxHashMap<(i64, i64), u32> = FxHashMap::default();
    for r in reads {
        for w in r.blocks.windows(2) {
            *jsupport.entry((snap(w[0].1), snap(w[1].0))).or_insert(0) += 1;
        }
    }
    let n_spliced = reads.iter().filter(|r| r.blocks.len() > 1).count() as f64;
    let mut supported: FxHashSet<(i64, i64)> = ann_junctions.clone();
    for (j, n) in &jsupport {
        if *n >= p.min_junction_reads && (*n as f64) >= p.min_junction_frac * n_spliced {
            supported.insert(*j);
        }
    }
    let site_list: Vec<i64> = {
        let mut v: Vec<i64> = sites.iter().copied().collect();
        for (d, a) in &supported {
            v.push(*d);
            v.push(*a);
        }
        v.sort_unstable();
        v.dedup();
        v
    };

    // 2. Snap read junctions; drop reads with unsupported junctions.
    let mut snapped: Vec<Option<Vec<(i64, i64)>>> = Vec::with_capacity(reads.len());
    let mut n_unassignable = 0usize;
    for r in reads {
        let mut blocks = r.blocks.clone();
        let mut ok = true;
        for k in 0..blocks.len().saturating_sub(1) {
            let (d, a) = (blocks[k].1, blocks[k + 1].0);
            let (d2, a2) = (snap(d), snap(a));
            if supported.contains(&(d2, a2)) {
                blocks[k].1 = d2;
                blocks[k + 1].0 = a2;
            } else {
                ok = false;
                break;
            }
        }
        if ok && blocks.iter().all(|b| b.1 > b.0) {
            snapped.push(Some(blocks));
        } else {
            snapped.push(None);
            n_unassignable += 1;
        }
    }

    // 3. Boundaries: sites, annotated exon ends, and admissible end clusters.
    let mut boundaries: FxHashSet<i64> = site_list.iter().copied().collect();
    for t in &annotated {
        for (s, e) in &t.exons {
            boundaries.insert(*s);
            boundaries.insert(*e);
        }
    }
    // Read 5' starts and 3' ends in genomic coordinates.
    let near = |v: &[i64], x: i64, tol: i64| -> Option<i64> {
        let i = v.partition_point(|&s| s < x);
        let mut best: Option<i64> = None;
        for cand in [i.checked_sub(1).map(|k| v[k]), v.get(i).copied()].into_iter().flatten() {
            if (cand - x).abs() <= tol && best.map(|b| (cand - x).abs() < (b - x).abs()).unwrap_or(true) {
                best = Some(cand);
            }
        }
        best
    };
    // Per read: a soft-clipped end (not poly(A)) that sits on a splice site is the signature of a
    // clipped short terminal exon; such an end is neither a transcript-end observation nor evidence
    // for an end cluster. Clipped ends away from splice sites are kept (adapters, unaligned novel
    // sequence) and treated like any other read end.
    let clip_tol = if p.clip_site_tol > 0 { p.clip_site_tol } else { p.snap_tol };
    let at_splice_site = |pos: i64| near(&site_list, pos, clip_tol).is_some();
    // Junctions (annotated or supported) indexed by acceptor and by donor, for the clipped-exon test.
    let mut by_acceptor: FxHashMap<i64, Vec<i64>> = FxHashMap::default();
    let mut by_donor: FxHashMap<i64, Vec<i64>> = FxHashMap::default();
    for (d, a) in &supported {
        by_acceptor.entry(*a).or_default().push(*d);
        by_donor.entry(*d).or_default().push(*a);
    }
    // Does a soft clip adjacent to `pos` look like the remnant of an exon on the other side of a
    // junction at `pos`? `clip_before` = clipped bases immediately left of `pos` (last bases of a
    // left clip), `clip_after` = clipped bases immediately right of `pos` (first bases of a right
    // clip). With no genome, any clip on a splice site counts as a clipped exon.
    // Sites of the given kind within `clip_tol` of `pos`, with the intronic overhang of the
    // alignment past the site (0 at the site itself; only overhangs INTO the intron are considered
    // when `clip_site_tol` is set, i.e. the read end lies between the exon and the clip).
    let acceptors_near = |pos: i64| -> Vec<(i64, i64)> {
        if p.clip_site_tol == 0 {
            return if by_acceptor.contains_key(&pos) { vec![(pos, 0)] } else { Vec::new() };
        }
        by_acceptor.keys().filter(|&&a| a >= pos && a - pos <= clip_tol).map(|&a| (a, a - pos)).collect()
    };
    let donors_near = |pos: i64| -> Vec<(i64, i64)> {
        if p.clip_site_tol == 0 {
            return if by_donor.contains_key(&pos) { vec![(pos, 0)] } else { Vec::new() };
        }
        by_donor.keys().filter(|&&d| d <= pos && pos - d <= clip_tol).map(|&d| (d, pos - d)).collect()
    };
    let clip_is_exon = |pos: i64, clip_before: Option<&[u8]>, clip_after: Option<&[u8]>| -> bool {
        let Some(g) = genome else { return true };
        if let Some(c) = clip_before {
            // pos is (near) an acceptor a: upstream exons end at donors d; the last `o` aligned bases
            // before `a` are intronic overhang, so the clip's tail should match genome[d-o-k, d-o).
            let k = c.len().min(20);
            if k >= 8 {
                for (a, o) in acceptors_near(pos) {
                    for d in by_acceptor.get(&a).into_iter().flatten() {
                        if let Some(gs) = g.slice(*d - o - k as i64, *d - o) {
                            if identity(&c[c.len() - k..], gs) >= 0.8 {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        if let Some(c) = clip_after {
            // pos is (near) a donor d: downstream exons start at acceptors a; compare the clip's head
            // with genome[a+o, a+o+k).
            let k = c.len().min(20);
            if k >= 8 {
                for (d, o) in donors_near(pos) {
                    for a in by_donor.get(&d).into_iter().flatten() {
                        if let Some(gs) = g.slice(*a + o, *a + o + k as i64) {
                            if identity(&c[..k], gs) >= 0.8 {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    };
    let clipped: Vec<(bool, bool)> = reads
        .iter()
        .zip(&snapped)
        .map(|(r, b)| {
            let Some(b) = b else { return (false, false) };
            let (gs, ge) = (b[0].0, b[b.len() - 1].1);
            // In genomic terms: the left end of the alignment is preceded by the left clip, the right
            // end followed by the right clip.
            let left_clipped_exon = r.clip_left >= p.min_clip_continues && at_splice_site(gs) && clip_is_exon(gs, Some(&r.clip_left_seq), None);
            let right_clipped_exon = r.clip_right >= p.min_clip_continues && at_splice_site(ge) && clip_is_exon(ge, None, Some(&r.clip_right_seq));
            if forward {
                (left_clipped_exon, right_clipped_exon && !r.polya_right)
            } else {
                (right_clipped_exon, left_clipped_exon && !r.polya_left)
            }
        })
        .collect();
    let mut starts5: Vec<(i64, bool)> = Vec::new();
    let mut ends3: Vec<(i64, bool)> = Vec::new();
    for ((r, b), &(c5, c3)) in reads.iter().zip(&snapped).zip(&clipped) {
        let Some(b) = b else { continue };
        let (gs, ge) = (b[0].0, b.last().unwrap().1);
        let (s5, e3, pa) = if forward { (gs, ge, r.polya_right) } else { (ge, gs, r.polya_left) };
        if !c5 {
            starts5.push((s5, false));
        }
        if !c3 {
            ends3.push((e3, pa));
        }
    }
    // Annotated 5' and 3' end positions (genomic coordinates of the transcript start / end).
    let mut ann_starts: Vec<i64> = annotated.iter().map(|t| if forward { t.span().0 } else { t.span().1 }).collect();
    let mut ann_ends: Vec<i64> = annotated.iter().map(|t| if forward { t.span().1 } else { t.span().0 }).collect();
    ann_starts.sort_unstable();
    ann_starts.dedup();
    ann_ends.sort_unstable();
    ann_ends.dedup();
    // Read-end clusters that are not already explained by an annotated end.
    let all_starts = cluster_positions(starts5, p.end_window, 2, p.bg_span, p.bg_exclude);
    let all_ends = cluster_positions(ends3, p.end_window, 2, p.bg_span, p.bg_exclude);
    let max_start = all_starts.iter().map(|c| c.n).max().unwrap_or(0) as f64;
    let max_end = all_ends.iter().map(|c| c.n).max().unwrap_or(0) as f64;
    let max_polya = all_ends.iter().map(|c| c.n_polya).max().unwrap_or(0) as f64;
    let use_enrichment = p.end_rule == "enrichment";
    let enriched = |c: &EndCluster| (c.n as f64) >= p.min_peak_enrichment * c.bg_per_window.max(0.5);
    let start_clusters: Vec<EndCluster> = all_starts
        .into_iter()
        .filter(|c| {
            let ok = if use_enrichment { enriched(c) } else { (c.n as f64) >= p.min_start_frac * max_start };
            c.n >= p.min_start_reads && ok && near(&ann_starts, c.pos, p.end_cluster_tol).is_none() && (p.end_splice_tol == 0 || near(&site_list, c.pos, p.end_splice_tol).is_none())
        })
        .collect();
    let end_clusters: Vec<EndCluster> = all_ends
        .into_iter()
        .filter(|c| {
            let polya_ok = c.n_polya >= p.min_polya_reads && (use_enrichment || (c.n_polya as f64) >= p.min_polya_frac * max_polya);
            let bulk_ok = c.n >= p.min_end_reads && (if use_enrichment { enriched(c) } else { (c.n as f64) >= p.min_end_frac * max_end });
            (polya_ok || bulk_ok) && near(&ann_ends, c.pos, p.end_cluster_tol).is_none() && (p.end_splice_tol == 0 || near(&site_list, c.pos, p.end_splice_tol).is_none())
        })
        .collect();
    let mut end_refine: Vec<(i64, i64)> = start_clusters
        .iter()
        .chain(end_clusters.iter())
        .filter(|c| c.mode != c.pos)
        .map(|c| (c.pos, c.mode))
        .collect();
    end_refine.sort_unstable();
    end_refine.dedup();
    let mut start_positions: Vec<i64> = ann_starts.clone();
    start_positions.extend(start_clusters.iter().map(|c| c.pos));
    start_positions.sort_unstable();
    start_positions.dedup();
    let mut end_positions: Vec<i64> = ann_ends.clone();
    end_positions.extend(end_clusters.iter().map(|c| c.pos));
    end_positions.sort_unstable();
    end_positions.dedup();
    // Snap read ends to admissible ends within `end_snap_tol` (terminal blocks must stay non-empty)
    // and record whether each read's 5' / 3' end coincides with an admissible transcript end.
    let mut end_flags: Vec<(bool, bool)> = vec![(false, false); snapped.len()];
    // Where each read actually ended, before snapping moves it onto an admissible end. Snapping is
    // right for the graph, which needs a shared set of ends, but it erases the evidence a reported
    // transcript's own ends should be estimated from.
    let mut raw_span: Vec<(i64, i64)> = vec![(0, 0); snapped.len()];
    for (((b, flags), &(c5, c3)), raw) in snapped.iter_mut().zip(end_flags.iter_mut()).zip(&clipped).zip(raw_span.iter_mut()) {
        let Some(b) = b else { continue };
        let n_b = b.len();
        let (gs, ge) = (b[0].0, b[n_b - 1].1);
        *raw = (gs, ge);
        let (s_set, e_set) = if forward { (&start_positions, &end_positions) } else { (&end_positions, &start_positions) };
        let mut left_hit = false;
        let mut right_hit = false;
        if let Some(x) = near(s_set, gs, p.end_snap_tol) {
            if x < b[0].1 {
                b[0].0 = x;
                left_hit = true;
            }
        }
        if let Some(x) = near(e_set, ge, p.end_snap_tol) {
            if x > b[n_b - 1].0 {
                b[n_b - 1].1 = x;
                right_hit = true;
            }
        }
        let (s_hit, e_hit) = if forward { (left_hit, right_hit) } else { (right_hit, left_hit) };
        *flags = (s_hit && !c5, e_hit && !c3);
    }
    for c in start_clusters.iter().chain(end_clusters.iter()) {
        boundaries.insert(c.pos);
    }
    let mut bl: Vec<i64> = boundaries.into_iter().collect();
    bl.sort_unstable();

    // 4. Candidate segments covered by an annotated exon or a read block.
    let mut cand: Vec<(i64, i64)> = bl.windows(2).map(|w| (w[0], w[1])).collect();
    let mut covered = vec![false; cand.len()];
    let mark = |blocks: &[(i64, i64)], cand: &[(i64, i64)], covered: &mut Vec<bool>| {
        for &(s, e) in blocks {
            let i0 = cand.partition_point(|c| c.1 <= s);
            let mut i = i0;
            while i < cand.len() && cand[i].0 < e {
                covered[i] = true;
                i += 1;
            }
        }
    };
    for t in &annotated {
        mark(&t.exons, &cand, &mut covered);
    }
    for b in snapped.iter().flatten() {
        mark(b, &cand, &mut covered);
    }
    cand = cand.into_iter().zip(covered).filter(|(_, c)| *c).map(|(c, _)| c).collect();
    let n = cand.len();
    // Genomic index → transcript-order id.
    let to_id = |gi: usize| -> SegId { if forward { gi as SegId } else { (n - 1 - gi) as SegId } };
    let seg_at = |pos: i64| -> Option<usize> {
        let i = cand.partition_point(|c| c.1 <= pos);
        if i < n && cand[i].0 <= pos && pos < cand[i].1 { Some(i) } else { None }
    };
    // `trim_terminal`: apply the terminal-overlap rule (reads only): a terminal segment covered by
    // fewer than `min_terminal_overlap` bases is dropped unless the read end is at an annotated end.
    let (ann_left, ann_right): (&Vec<i64>, &Vec<i64>) = if forward { (&ann_starts, &ann_ends) } else { (&ann_ends, &ann_starts) };
    let chain_of_impl = |blocks: &[(i64, i64)], trim_terminal: bool| -> Option<Vec<SegId>> {
        let mut ids: Vec<SegId> = Vec::new();
        let nb = blocks.len();
        for (k, &(s, e)) in blocks.iter().enumerate() {
            let mut i0 = seg_at(s)?;
            let mut i1 = seg_at(e - 1)?;
            // Internal block boundaries must coincide with segment boundaries.
            if k > 0 && cand[i0].0 != s {
                return None;
            }
            if k + 1 < nb && cand[i1].1 != e {
                return None;
            }
            if trim_terminal && p.min_terminal_overlap > 0 {
                if k == 0 && i1 > i0 && cand[i0].1 - s < p.min_terminal_overlap && near(ann_left, s, p.end_snap_tol).is_none() {
                    i0 += 1;
                }
                if k + 1 == nb && i1 > i0 && e - cand[i1].0 < p.min_terminal_overlap && near(ann_right, e, p.end_snap_tol).is_none() {
                    i1 -= 1;
                }
            }
            for i in i0..=i1 {
                ids.push(to_id(i));
            }
        }
        if !forward {
            ids.reverse();
        }
        Some(ids)
    };
    let chain_of = |blocks: &[(i64, i64)]| -> Option<Vec<SegId>> { chain_of_impl(blocks, false) };
    let chain_of_read = |blocks: &[(i64, i64)]| -> Option<Vec<SegId>> { chain_of_impl(blocks, true) };

    // 5. Graph.
    let segments: Vec<Segment> = (0..n)
        .map(|k| {
            let gi = if forward { k } else { n - 1 - k };
            Segment { id: k as SegId, start: cand[gi].0, end: cand[gi].1 }
        })
        .collect();
    let mut graph = SpliceGraph::new(segments);
    let mut annotated_paths = Vec::new();
    for t in &annotated {
        if let Some(ids) = chain_of(&t.exons) {
            let path = Path(ids);
            graph.add_transcript(&path, true);
            annotated_paths.push((t.id.clone(), path));
        }
    }
    // Alternative junction placements: the same intron shifted by δ onto an annotated junction.
    let ann_junction_list: Vec<(i64, i64)> = {
        let mut v: Vec<(i64, i64)> = ann_junctions.iter().copied().collect();
        v.sort_unstable();
        v
    };
    let alt_junctions = |d: i64, a: i64| -> Vec<(i64, i64)> {
        let mut out = Vec::new();
        if p.ambig_shift <= 0 {
            return out;
        }
        for delta in -p.ambig_shift..=p.ambig_shift {
            if delta == 0 {
                continue;
            }
            let j = (d + delta, a + delta);
            if ann_junction_list.binary_search(&j).is_ok() && j != (d, a) {
                out.push(j);
            }
        }
        out
    };
    let mut obs: Vec<ReadObs> = Vec::new();
    for (((r, b), &(at_start, at_end)), &(raw_s, raw_e)) in reads.iter().zip(&snapped).zip(&end_flags).zip(&raw_span) {
        let Some(b) = b else { continue };
        let Some(ids) = chain_of_read(b) else {
            n_unassignable += 1;
            continue;
        };
        for w in ids.windows(2) {
            let kind = if w[1] == w[0] + 1 { EdgeKind::Adjacent } else { EdgeKind::Junction { annotated: false } };
            graph.add_edge(w[0], w[1], kind);
        }
        // Alternatives: shift one ambiguous junction at a time (at most 3 alternatives per read).
        let mut alts: Vec<Vec<SegId>> = Vec::new();
        for k in 0..b.len().saturating_sub(1) {
            let (d, a) = (b[k].1, b[k + 1].0);
            for (d2, a2) in alt_junctions(d, a) {
                if alts.len() >= 3 {
                    break;
                }
                let mut b2 = b.clone();
                b2[k].1 = d2;
                b2[k + 1].0 = a2;
                if b2[k].1 > b2[k].0 && b2[k + 1].1 > b2[k + 1].0 {
                    if let Some(alt_ids) = chain_of_read(&b2) {
                        if alt_ids != ids && !alts.contains(&alt_ids) {
                            alts.push(alt_ids);
                        }
                    }
                }
            }
        }
        // Junction-error corrections: for each unannotated junction of the read, the chain it would
        // have if the aligner had read through that junction instead of splicing.
        let mut err_alts: Vec<Vec<SegId>> = Vec::new();
        if p.junction_error > 0.0 {
            for k in 0..b.len().saturating_sub(1) {
                if err_alts.len() >= 3 {
                    break;
                }
                if ann_junctions.contains(&(b[k].1, b[k + 1].0)) {
                    continue;
                }
                let mut b2: Vec<(i64, i64)> = Vec::with_capacity(b.len() - 1);
                b2.extend_from_slice(&b[..k]);
                b2.push((b[k].0, b[k + 1].1));
                b2.extend_from_slice(&b[k + 2..]);
                if let Some(alt_ids) = chain_of_read(&b2) {
                    if alt_ids != ids && !err_alts.contains(&alt_ids) && !alts.contains(&alt_ids) {
                        err_alts.push(alt_ids);
                    }
                }
            }
        }
        let polya = if forward { r.polya_right } else { r.polya_left };
        // Offsets of the read ends inside the terminal segments, in transcript orientation.
        let (gs, ge) = (b[0].0, b[b.len() - 1].1);
        // Terminal segments of the chain (transcript order), possibly trimmed by the overlap rule.
        let gi_of = |id: SegId| -> usize { if forward { id as usize } else { n - 1 - id as usize } };
        let first_gi = gi_of(ids[0]);
        let last_gi = gi_of(*ids.last().unwrap());
        let start_off = if forward { gs - cand[first_gi].0 } else { cand[first_gi].1 - ge };
        let end_off = if forward { cand[last_gi].1 - ge } else { gs - cand[last_gi].0 };
        obs.push(ReadObs { chain: ids, polya, weight: 1.0, truth: None, alts, err_alts, junction_error: p.junction_error, gstart: raw_s, gend: raw_e, at_start, at_end, start_off: start_off.max(0) as u32, end_off: end_off.max(0) as u32 });
    }
    for c in &start_clusters {
        if let Some(gi) = seg_at(if forward { c.pos } else { c.pos - 1 }) {
            graph.add_source(to_id(gi), false);
        }
    }
    for c in &end_clusters {
        if let Some(gi) = seg_at(if forward { c.pos - 1 } else { c.pos }) {
            graph.add_sink(to_id(gi), false);
        }
    }
    let n_paths = graph.count_paths();
    BuiltLocus {
        spec: spec.clone(),
        graph: graph.export(),
        classes: collapse(&obs),
        annotated_paths,
        n_reads: obs.len(),
        n_unassignable,
        n_paths,
        end_refine,
    }
}

/// Assigns each read to at most one locus: the same-strand locus with the largest overlap of the
/// read span. Unstranded reads are assigned when exactly one locus (either strand) overlaps.
pub fn assign_reads<'a>(loci: &[LocusSpec], chroms: &[String], reads: &'a [AlignedRead], p: &LocusParams) -> Vec<Vec<&'a AlignedRead>> {
    // Keyed by reference index rather than name: the read loop runs once per alignment, and cloning
    // a chromosome name there costs an allocation per read.
    let chrom_id: FxHashMap<&str, usize> = chroms.iter().enumerate().map(|(i, c)| (c.as_str(), i)).collect();
    let mut by_key: FxHashMap<(usize, char), Vec<(i64, i64, usize)>> = FxHashMap::default();
    for (i, l) in loci.iter().enumerate() {
        let Some(&ci) = chrom_id.get(l.chrom.as_str()) else { continue };
        by_key.entry((ci, l.strand)).or_default().push((l.start, l.end, i));
    }
    for v in by_key.values_mut() {
        v.sort_unstable();
    }
    let overlaps = |key: &(usize, char), s: i64, e: i64| -> Vec<(i64, usize)> {
        let Some(v) = by_key.get(key) else { return vec![] };
        // Loci on one strand are disjoint and sorted; scan the neighbourhood.
        let i = v.partition_point(|x| x.1 <= s);
        let mut out = Vec::new();
        let mut k = i;
        while k < v.len() && v[k].0 < e {
            out.push((e.min(v[k].1) - s.max(v[k].0), v[k].2));
            k += 1;
        }
        out
    };
    let mut out: Vec<Vec<&AlignedRead>> = vec![Vec::new(); loci.len()];
    for r in reads {
        let (s, e) = r.span();
        let ci = r.chrom_id;
        let cands: Vec<(i64, usize)> = match r.strand(p.ts_relative_to_read) {
            Some(st) => overlaps(&(ci, st), s, e),
            None => {
                let mut a = overlaps(&(ci, '+'), s, e);
                a.extend(overlaps(&(ci, '-'), s, e));
                if a.len() == 1 { a } else { vec![] }
            }
        };
        if let Some(&(_, li)) = cands.iter().max_by_key(|x| x.0) {
            out[li].push(r);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tx(id: &str, strand: char, exons: Vec<(i64, i64)>) -> Transcript {
        Transcript { id: id.into(), gene: "g".into(), chrom: "chr1".into(), strand, exons }
    }
    fn read(blocks: Vec<(i64, i64)>, is_reverse: bool, polya_left: bool, polya_right: bool) -> AlignedRead {
        AlignedRead { chrom_id: 0, is_reverse, ts: Some('+'), blocks, mapq: 60, clip_left: 0, clip_right: 0, polya_left, polya_right, clip_left_seq: vec![], clip_right_seq: vec![] }
    }

    #[test]
    fn builds_forward_locus_with_novel_junction_and_ends() {
        let txs = vec![tx("t1", '+', vec![(100, 200), (300, 400), (500, 600)]), tx("t2", '+', vec![(100, 200), (500, 600)])];
        let loci = cluster_loci(&txs);
        assert_eq!(loci.len(), 1);
        let mut reads = Vec::new();
        for _ in 0..5 {
            reads.push(read(vec![(120, 200), (300, 400), (500, 590)], false, false, true));
        }
        for _ in 0..3 {
            reads.push(read(vec![(150, 200), (500, 560)], false, false, false));
        }
        // Novel junction 350->500 supported by 2 reads, one of them shifted by 2 bp at the donor.
        reads.push(read(vec![(300, 350), (500, 600)], false, false, true));
        reads.push(read(vec![(300, 352), (500, 600)], false, false, true));
        // Unsupported junction (1 read).
        reads.push(read(vec![(100, 180), (500, 600)], false, false, false));
        let rs: Vec<&AlignedRead> = reads.iter().collect();
        let p = LocusParams::default();
        let b = build_locus(&loci[0], &txs, &rs, &p, None);
        assert_eq!(b.n_unassignable, 1);
        assert_eq!(b.n_reads, 10);
        assert_eq!(b.annotated_paths.len(), 2);
        let g = SpliceGraph::from_export(&b.graph);
        // Read starts at 120/150 and poly(A) ends at 590 lie within end_snap_tol of the annotated
        // ends (100 / 600) and are snapped to them; the 560 cluster has no poly(A) support.
        // Segments: [100,200),[300,350),[350,400),[500,600).
        assert_eq!(g.n_segments(), 4);
        assert!(g.contains_path(&b.annotated_paths[0].1));
        assert_eq!(g.edge_kind(1, 3), Some(EdgeKind::Junction { annotated: false }));
        assert!(g.count_paths() >= 3.0);
        // Snapped reads now span the full first segment: the 5-read class is the full path.
        assert!(b.classes.iter().any(|c| c.chain == vec![0, 1, 2, 3] && c.polya && c.n_reads == 5));
    }

    #[test]
    fn clipped_read_starts_do_not_make_transcript_ends() {
        // Annotated 2-exon transcript; 20 reads whose alignment starts exactly at exon 2's acceptor
        // with a 40 bp 5' soft clip (a clipped short first exon). They must not become a TSS.
        let txs = vec![tx("t1", '+', vec![(100, 200), (300, 400)])];
        let loci = cluster_loci(&txs);
        let mut reads = Vec::new();
        for _ in 0..20 {
            let mut r = read(vec![(300, 400)], false, false, true);
            r.clip_left = 40;
            reads.push(r);
        }
        for _ in 0..5 {
            reads.push(read(vec![(100, 200), (300, 400)], false, false, true));
        }
        let rs: Vec<&AlignedRead> = reads.iter().collect();
        let b = build_locus(&loci[0], &txs, &rs, &LocusParams::default(), None);
        let g = SpliceGraph::from_export(&b.graph);
        // Only the annotated start is admissible; clipped reads are not "at start".
        assert_eq!(b.graph.sources.len(), 1);
        assert!(g.is_source(0));
        let clipped: Vec<_> = b.classes.iter().filter(|c| c.chain == vec![1]).collect();
        assert_eq!(clipped.len(), 1);
        assert!(!clipped[0].at_start);
        assert!(clipped[0].at_end);
        assert_eq!(clipped[0].n_reads, 20);
    }

    #[test]
    fn genome_distinguishes_clipped_exon_from_novel_start() {
        // Exon 1 = [100,200), exon 2 = [300,400). Genome: exon-1 tail is "ACGTACGTACGT", elsewhere "N".
        let mut seq = vec![b'N'; 500];
        let tail = b"ACGTACGTACGTACGTACGT";
        seq[180..200].copy_from_slice(tail);
        let genome = LocusSequence { start: 0, seq };
        let txs = vec![tx("t1", '+', vec![(100, 200), (300, 400)])];
        let loci = cluster_loci(&txs);
        let mut reads = Vec::new();
        // 20 reads clipped at exon 2's acceptor whose clip matches exon 1's tail: clipped exon.
        for _ in 0..20 {
            let mut r = read(vec![(300, 400)], false, false, true);
            r.clip_left = 20;
            r.clip_left_seq = tail.to_vec();
            reads.push(r);
        }
        // 20 reads clipped at the same acceptor with unrelated sequence: a genuine start.
        for _ in 0..20 {
            let mut r = read(vec![(300, 400)], false, false, true);
            r.clip_left = 20;
            r.clip_left_seq = b"TTTTTTTTTTGGGGGGGGGG".to_vec();
            reads.push(r);
        }
        for _ in 0..5 {
            reads.push(read(vec![(100, 200), (300, 400)], false, false, true));
        }
        let rs: Vec<&AlignedRead> = reads.iter().collect();
        let b = build_locus(&loci[0], &txs, &rs, &LocusParams::default(), Some(&genome));
        let exon_clipped: Vec<_> = b.classes.iter().filter(|c| c.chain == vec![1] && !c.at_start).collect();
        let genuine: Vec<_> = b.classes.iter().filter(|c| c.chain == vec![1] && c.at_start).collect();
        assert_eq!(exon_clipped.iter().map(|c| c.n_reads).sum::<u32>(), 20);
        assert_eq!(genuine.iter().map(|c| c.n_reads).sum::<u32>(), 20);
    }

    #[test]
    fn reverse_strand_is_transcript_oriented() {
        let txs = vec![tx("t1", '-', vec![(100, 200), (300, 400)])];
        let loci = cluster_loci(&txs);
        let mut reads = Vec::new();
        for _ in 0..4 {
            // Genomic left end carries the poly(T) clip: transcript 3' end.
            reads.push(read(vec![(100, 200), (300, 380)], true, true, false));
        }
        let rs: Vec<&AlignedRead> = reads.iter().collect();
        let b = build_locus(&loci[0], &txs, &rs, &LocusParams::default(), None);
        let g = SpliceGraph::from_export(&b.graph);
        // Read 5' ends at 380 snap to the annotated start at 400: segments [300,400) (id 0), [100,200) (id 1).
        assert_eq!(g.n_segments(), 2);
        assert_eq!(b.annotated_paths[0].1, Path(vec![0, 1]));
        assert_eq!(b.classes.len(), 1);
        assert_eq!(b.classes[0].chain, vec![0, 1]);
        assert!(b.classes[0].polya);
    }
}
