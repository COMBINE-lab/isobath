//! Sequence-aware splice-junction calibration: flanking alignment-match quality (`right`),
//! direct-repeat microhomology (`alike`), and sibling-slip / artifact denoising.
//!
//! # Attribution
//! Flanking base-match quality (`RIGHT = 10`), direct-repeat microhomology scoring
//! (`AHEAD = 48`, `+1 / -2` prefix walk), nearest-stronger-sibling priority within `NEAR = 128`,
//! and gene-level `foreign` motif relaxation are adapted from **WEFT**
//! (`src/weft/csrc/ref_guided/likeness.hpp`, `slips.hpp`, `reads.hpp`,
//! Alexander Tarashansky, OpenEvidence, <https://github.com/openevidence/weft>, MIT License).
//! The non-canonical 50 bp local flanking fractional-depth guard (`>= 1.5%`) and antisense
//! `CT-AC` strand-flip suppression are adapted from **Confluence**
//! (`src/graph/filters.rs`, Carlos Guzman, <https://github.com/allthingsgenome/confluence>, MIT License).

use std::cmp::Reverse;
use std::collections::BTreeMap;

use rustc_hash::{FxHashMap, FxHashSet};
use isobath_reads::io::{AlignedRead, IntronFlank};

use crate::{classify_splice_motif, LocusSequence};

/// Maximum consecutive matching bases counted on each side of an intron (WEFT `Reads::RIGHT`).
pub const RIGHT_CAP: u8 = 10;
/// Maximum lookahead (bp) for direct-repeat microhomology scoring (WEFT `Likeness::AHEAD`).
pub const ALIKE_AHEAD: i64 = 48;
/// Maximum distance (bp) for associating a weaker junction with a stronger sibling (WEFT `Slips::NEAR`).
pub const SIBLING_NEAR: i64 = 128;

/// Check whether a read's spliced alignment across `(donor, acceptor)` fits strictly better than
/// continuing unspliced straight into the intron on BOTH sides (adapted from WEFT v0.16.0
/// `reads.hpp::beyond()`, Alexander Tarashansky, OpenEvidence, MIT License).
///
/// Annotation-guided aligners (e.g., `minimap2 --junc-bed`, `STAR --sjdbGTFfile`) can place an
/// annotated intron even when a read's overhang matches the intronic sequence equally well or
/// better than the next exon (pre-mRNA, gDNA, or direct-repeat overhang). Returns `Some(false)`
/// (WEFT `MUTE`) if either checked side fails to accumulate strictly more matches across the
/// splice than straight into the intron.
pub fn flank_beats_unspliced(
    flank: &IntronFlank,
    donor: i64,
    acceptor: i64,
    g: &LocusSequence,
) -> Option<bool> {
    if flank.piece.is_empty() || acceptor <= donor {
        return None;
    }
    let split = flank.split as usize;
    let right_len = flank.piece.len().saturating_sub(split);
    // Use the full flank when ungapped (`donor - left_ref == split`), otherwise the clean ungapped
    // prefix immediately adjacent to the splice site so indels never shift coordinate alignment.
    let l_lim = if donor - flank.left_ref == split as i64 {
        split
    } else {
        (flank.left_clean as usize).min(split)
    };
    let r_lim = if flank.right_ref - acceptor == right_len as i64 {
        right_len
    } else {
        (flank.right_clean as usize).min(right_len)
    };
    if l_lim == 0 && r_lim == 0 {
        return None;
    }
    let cap = RIGHT_CAP as i32;
    if l_lim > 0 {
        let mut more_l: i32 = 0;
        let mut compared = 0usize;
        for k in 0..l_lim {
            if more_l >= cap {
                break;
            }
            let rb = flank.piece[split - 1 - k];
            let sp = g.base(donor - 1 - k as i64);
            let un = g.base(acceptor - 1 - k as i64);
            if let (Some(sb), Some(ub)) = (sp, un) {
                if sb != b'N' && ub != b'N' {
                    compared += 1;
                    more_l += i32::from(rb == sb) - i32::from(rb == ub);
                }
            }
        }
        if compared > 0 && more_l <= 0 {
            return Some(false);
        }
    }
    if r_lim > 0 {
        let mut more_r: i32 = 0;
        let mut compared = 0usize;
        for k in 0..r_lim {
            if more_r >= cap {
                break;
            }
            let rb = flank.piece[split + k];
            let sp = g.base(acceptor + k as i64);
            let un = g.base(donor + k as i64);
            if let (Some(sb), Some(ub)) = (sp, un) {
                if sb != b'N' && ub != b'N' {
                    compared += 1;
                    more_r += i32::from(rb == sb) - i32::from(rb == ub);
                }
            }
        }
        if compared > 0 && more_r <= 0 {
            return Some(false);
        }
    }
    Some(true)
}

/// Direct-repeat microhomology score at intron boundaries `(donor, acceptor)` (0-based half-open):
/// maximum `+1` (match) / `-2` (mismatch) prefix score over up to `ALIKE_AHEAD = 48` bases
/// extending either rightward (`donor+i` vs `acceptor+i`) or leftward (`donor-1-i` vs `acceptor-1-i`).
/// Adapted from WEFT `Likeness::alike`.
pub fn alike_score(g: &LocusSequence, donor: i64, acceptor: i64) -> u8 {
    let mut best: i32 = 0;
    for side in [false, true] {
        let mut s: i32 = 0;
        for i in 0..ALIKE_AHEAD {
            let (p1, p2) = if side {
                (donor + i, acceptor + i)
            } else {
                (donor - 1 - i, acceptor - 1 - i)
            };
            let matched = matches!((g.base(p1), g.base(p2)), (Some(a), Some(b)) if a != b'N' && a == b);
            s += if matched { 1 } else { -2 };
            if s > best {
                best = s;
            }
        }
    }
    best.clamp(0, u8::MAX as i32) as u8
}

/// Count consecutive exact matching bases on the worse side of an intron (capped at `RIGHT_CAP = 10`),
/// stopping at any indel (`left_clean` / `right_clean`) or mismatch (adapted from WEFT `Reads::right`).
pub fn flank_right_matches(
    flank: &IntronFlank,
    donor: i64,
    acceptor: i64,
    g: &LocusSequence,
) -> Option<u8> {
    if flank.piece.is_empty() {
        return None;
    }
    let split = flank.split as usize;
    let lc = (flank.left_clean as usize).min(split).min(RIGHT_CAP as usize);
    let rc = (flank.right_clean as usize)
        .min(flank.piece.len().saturating_sub(split))
        .min(RIGHT_CAP as usize);
    let mut l_hit = 0usize;
    while l_hit < lc {
        let rb = flank.piece[split - 1 - l_hit];
        match g.base(donor - 1 - l_hit as i64) {
            Some(gb) if gb != b'N' && rb == gb => l_hit += 1,
            _ => break,
        }
    }
    let mut r_hit = 0usize;
    while r_hit < rc {
        let rb = flank.piece[split + r_hit];
        match g.base(acceptor + r_hit as i64) {
            Some(gb) if gb != b'N' && rb == gb => r_hit += 1,
            _ => break,
        }
    }
    Some(l_hit.min(r_hit) as u8)
}

#[derive(Clone, Debug)]
pub struct CalParams {
    /// Maximum bp displacement at both boundaries for reassigning a non-canonical slip to a
    /// canonical/annotated target (default 16 bp).
    pub noncanon_slip_tol: i64,
    /// Minimum target/source support ratio for non-canonical slip reassignment within `noncanon_slip_tol`.
    pub noncanon_slip_ratio: f64,
    /// Maximum bp displacement at both boundaries for reassigning a canonical slip to a stronger
    /// canonical/annotated target (default 10 bp).
    pub canon_slip_tol: i64,
    /// Minimum target/source support ratio for reassigning a canonical source with damaged flanks.
    pub canon_damaged_ratio: f64,
    /// Minimum target/source support ratio for reassigning a low-count canonical source even with
    /// moderate flanks (protects strong clean NAGNAG sites).
    pub canon_clean_ratio: f64,
    /// Minimum mean flanking exact-match bases to treat a junction's alignment flanks as clean.
    pub clean_mean_right: f64,
    /// Minimum reads required to retain an unannotated non-canonical junction.
    pub noncanon_min_reads: u32,
    /// Minimum fraction of locus spliced reads required to retain an unannotated non-canonical junction.
    pub noncanon_min_frac: f64,
    /// Minimum fraction of local 50 bp flanking exon depth required to retain an unannotated
    /// non-canonical junction (Confluence `filters.rs` 1.5% guard).
    pub noncanon_min_local_depth_frac: f64,
    /// Maximum `alike` direct-repeat score allowed for an unannotated non-canonical junction.
    pub noncanon_max_alike: u8,
    /// v0.4: require spliced overhangs to beat unspliced straight-on continuation into the
    /// intron on both sides (`flank_beats_unspliced`, adapted from WEFT v0.16.0 `reads.hpp::beyond`).
    pub check_unspliced_beyond: bool,
    /// v0.5: set when Pass-1 library splice-strand probing detects high non-canonical (`>= 8%`)
    /// or antisense-flipped (`>= 5%`) splice-junction contamination (e.g. unoriented cDNA aligned
    /// with wrong strand flags). Tightens unannotated non-canonical junction pruning and disables
    /// unannotated `foreign` locus relaxation (adapted from Confluence v2.1, MIT License).
    pub library_noncanon_noise: bool,
}

impl Default for CalParams {
    fn default() -> Self {
        Self {
            noncanon_slip_tol: 16,
            noncanon_slip_ratio: 3.0,
            canon_slip_tol: 10,
            canon_damaged_ratio: 5.0,
            canon_clean_ratio: 20.0,
            clean_mean_right: 4.0,
            noncanon_min_reads: 5,
            noncanon_min_frac: 0.05,
            noncanon_min_local_depth_frac: 0.015,
            noncanon_max_alike: 5,
            check_unspliced_beyond: false,
            library_noncanon_noise: false,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct JunctionEvidence {
    pub count: u32,
    pub n_mapq_gt0: u32,
    pub right_sum: u64,
    pub n_right_told: u32,
    pub n_clean_ge4: u32,
    pub n_moved: u32,
    pub n_mute: u32,
    pub motif: u8,
    pub alike: u8,
    pub annotated: bool,
}

impl JunctionEvidence {
    pub fn is_canonical(&self) -> bool {
        self.motif <= 2
    }
    pub fn is_noncanonical(&self) -> bool {
        self.motif == 3
    }
    pub fn mean_right(&self) -> f64 {
        if self.n_right_told == 0 {
            RIGHT_CAP as f64
        } else {
            self.right_sum as f64 / self.n_right_told as f64
        }
    }
    pub fn frac_clean(&self) -> f64 {
        if self.n_right_told == 0 {
            1.0
        } else {
            self.n_clean_ge4 as f64 / self.n_right_told as f64
        }
    }
}

pub struct CalOutcome {
    /// Reassigned reads (Some when at least one slip junction moved onto a stronger valid target).
    pub reads: Vec<Option<AlignedRead>>,
    /// Unannotated junctions rejected as non-canonical / microhomology / sibling-slip artifacts.
    pub rejected: FxHashSet<(i64, i64)>,
    /// Clean canonical junctions that should bypass `min_junction_frac` starvation in deep loci.
    pub clean_canonical: FxHashSet<(i64, i64)>,
    /// Count of slip junctions reassigned and artifacts rejected.
    pub n_reassigned_juncs: usize,
    pub n_rejected_juncs: usize,
}

fn valid_blocks(blocks: &[(i64, i64)]) -> bool {
    !blocks.is_empty()
        && blocks.iter().all(|&(s, e)| s >= 0 && e > s)
        && blocks.windows(2).all(|w| w[0].1 < w[1].0)
}

/// Mean per-base exon coverage over the 50 bp flanking window immediately upstream of `donor`
/// (`[donor - 50, donor)`) and downstream of `acceptor` (`[acceptor, acceptor + 50)`), returning
/// `max(left, right)` (adapted from Confluence `src/graph/filters.rs` non-canonical depth guard).
fn local_flanking_depth(reads: &[&AlignedRead], donor: i64, acceptor: i64) -> f64 {
    const WIN: i64 = 50;
    let l0 = donor - WIN;
    let l1 = donor;
    let r0 = acceptor;
    let r1 = acceptor + WIN;
    let mut lbases = 0i64;
    let mut rbases = 0i64;
    for r in reads {
        if r.blocks.is_empty() {
            continue;
        }
        let (rs, re) = (r.blocks[0].0, r.blocks.last().unwrap().1);
        if re <= l0 || rs >= r1 {
            continue;
        }
        for &(bs, be) in &r.blocks {
            if be > l0 && bs < l1 {
                lbases += be.min(l1) - bs.max(l0);
            }
            if be > r0 && bs < r1 {
                rbases += be.min(r1) - bs.max(r0);
            }
        }
    }
    (lbases.max(rbases) as f64) / (WIN as f64)
}

/// Count reads carrying a single contiguous exon block spanning strictly across `[donor, acceptor)`
/// with at least `MARGIN = 10 bp` on both sides (identifies exon-internal RT template-switching
/// deletions and trace cryptic exitrons inside deep continuous exon bodies such as *MALAT1*;
/// adapted from Confluence v2.1 `src/graph/builder.rs` and `src/score/scorer.rs`, MIT License).
fn exon_spanning_unspliced_depth(reads: &[&AlignedRead], donor: i64, acceptor: i64) -> u32 {
    const MARGIN: i64 = 10;
    let need_s = donor - MARGIN;
    let need_e = acceptor + MARGIN;
    let mut cnt = 0u32;
    for r in reads {
        if r.blocks.is_empty() {
            continue;
        }
        if r.blocks[0].0 > need_s || r.blocks.last().unwrap().1 < need_e {
            continue;
        }
        if r.blocks.iter().any(|&(bs, be)| bs <= need_s && be >= need_e) {
            cnt += 1;
        }
    }
    cnt
}

pub type MendedRightsRow = Vec<Option<(u8, bool)>>;

/// Perform sequence-aware, motif- and flanking-match-gated splice-junction calibration on a locus.
pub fn calibrate_locus_junctions(
    reads: &[&AlignedRead],
    mended_rights: Option<&[MendedRightsRow]>,
    ann_junctions: &FxHashSet<(i64, i64)>,
    genome: &LocusSequence,
    forward: bool,
    cal: &CalParams,
) -> CalOutcome {
    let mut stats: BTreeMap<(i64, i64), JunctionEvidence> = BTreeMap::new();
    let mut n_spliced_reads = 0usize;

    for (ri, r) in reads.iter().enumerate() {
        if r.blocks.len() < 2 {
            continue;
        }
        n_spliced_reads += 1;
        let has_flanks = r.intron_flanks.len() + 1 == r.blocks.len();
        let mr_row = mended_rights.and_then(|rows| rows.get(ri));
        for k in 0..r.blocks.len() - 1 {
            let j = (r.blocks[k].1, r.blocks[k + 1].0);
            let e = stats.entry(j).or_insert_with(|| JunctionEvidence {
                motif: classify_splice_motif(genome, j.0, j.1, forward),
                alike: alike_score(genome, j.0, j.1),
                annotated: ann_junctions.contains(&j),
                ..JunctionEvidence::default()
            });
            e.count += 1;
            if r.mapq > 0 {
                e.n_mapq_gt0 += 1;
            }
            let override_r = mr_row.and_then(|row| row.get(k).copied().flatten());
            let is_mute = cal.check_unspliced_beyond
                && override_r.is_none()
                && has_flanks
                && flank_beats_unspliced(&r.intron_flanks[k], j.0, j.1, genome) == Some(false);
            if is_mute {
                e.n_mute += 1;
            } else {
                let r_val = match override_r {
                    Some((rv, moved)) => {
                        if moved { e.n_moved += 1; }
                        Some(rv)
                    }
                    None if has_flanks => flank_right_matches(&r.intron_flanks[k], j.0, j.1, genome),
                    None => None,
                };
                if let Some(rv) = r_val {
                    e.right_sum += rv as u64;
                    e.n_right_told += 1;
                    if rv >= 4 {
                        e.n_clean_ge4 += 1;
                    }
                }
            }
        }
    }

    let is_predom_unspliced_locus = (n_spliced_reads as f64) < 0.25 * (reads.len().max(1) as f64);
    let ordered: Vec<((i64, i64), JunctionEvidence)> = stats.into_iter().collect();
    // Gene-level `foreign()` motif relaxation (adapted from WEFT `likeness.hpp::foreign`, MIT License):
    // if a locus's annotated junctions (or, in annotation-free mode, its clean well-supported main
    // junctions) are predominantly atypical (`>= 25%` non-canonical across `>= 2` known-motif
    // junctions, e.g. viral transcripts, synthetic SIRVs, or transgenes), relax the canonical-motif
    // rejection gate while keeping repeat-deletion and damaged-flank slip suppression active.
    let (mut n_ann_known, mut n_ann_noncanon) = (0usize, 0usize);
    let (mut n_main_known, mut n_main_noncanon) = (0usize, 0usize);
    for &(j, ref ev) in &ordered {
        if ev.motif == 4 {
            continue;
        }
        if ev.annotated {
            n_ann_known += 1;
            if ev.is_noncanonical() {
                n_ann_noncanon += 1;
            }
        } else if ev.count >= 5 && ev.mean_right() >= 6.0 && ev.alike <= 3 {
            // Do not let reverse-complement canonical (CT-AC/CT-GC/GT-AT) antisense-flipped
            // junctions masquerade as a foreign/viral/SIRV non-canonical locus.
            let is_rev_canon = ev.is_noncanonical() && classify_splice_motif(genome, j.0, j.1, !forward) <= 2;
            if !is_rev_canon {
                n_main_known += 1;
                if ev.is_noncanonical() {
                    n_main_noncanon += 1;
                }
            }
        }
    }
    let is_foreign_locus = (n_ann_known >= 2 && 4 * n_ann_noncanon >= n_ann_known)
        || (!cal.library_noncanon_noise
            && n_ann_known == 0
            && n_main_known >= 2
            && 4 * n_main_noncanon >= n_main_known);
    let has_canon_or_ann = ordered.iter().any(|(_, ev)| ev.annotated || ev.is_canonical());

    let mut reassign: FxHashMap<(i64, i64), (i64, i64)> = FxHashMap::default();
    let mut rejected: FxHashSet<(i64, i64)> = FxHashSet::default();
    let mut clean_canonical: FxHashSet<(i64, i64)> = FxHashSet::default();

    for (idx, &(src, ref ev)) in ordered.iter().enumerate() {
        if ev.annotated {
            continue;
        }
        // v0.4: if every supporting read fits equally well or better continuing unspliced
        // straight into the intron (`MUTE`), reject this unannotated junction.
        if cal.check_unspliced_beyond && ev.count > 0 && ev.n_mute == ev.count {
            rejected.insert(src);
            continue;
        }
        // Find nearest stronger canonical/annotated sibling within SIBLING_NEAR (128 bp),
        // prioritizing shared-site siblings and count / distance (WEFT Slips::relate).
        let begin = ordered.partition_point(|&(j, _)| j.0 < src.0.saturating_sub(SIBLING_NEAR));
        type CloseSibling = ((bool, u32, Reverse<u64>), (i64, i64), u64, u64, u32);
        type ParentSibling = (f64, (i64, i64), u32, u64, u64);
        let mut best_close: Option<CloseSibling> = None;
        let mut best_parent_128: Option<ParentSibling> = None;
        for (jidx, &(tgt, ref tev)) in ordered[begin..].iter().enumerate() {
            let abs_idx = begin + jidx;
            if tgt.0 > src.0.saturating_add(SIBLING_NEAR) {
                break;
            }
            if abs_idx == idx || tev.count <= ev.count {
                continue;
            }
            let dd = tgt.0.abs_diff(src.0);
            let da = tgt.1.abs_diff(src.1);
            if da > SIBLING_NEAR as u64 {
                continue;
            }
            if !tev.annotated && !tev.is_canonical() {
                continue;
            }
            let shared = dd == 0 || da == 0;
            let max_d = dd.max(da).max(1);
            let w = (tev.count as f64 / max_d as f64) * if shared { 2.0 } else { 1.0 };
            if best_parent_128.as_ref().is_none_or(|b| w > b.0) {
                best_parent_128 = Some((w, tgt, tev.count, dd, da));
            }
            let tol = if ev.is_noncanonical() { cal.noncanon_slip_tol } else { cal.canon_slip_tol } as u64;
            if dd <= tol && da <= tol {
                let key = (tev.annotated, tev.count, Reverse(dd + da));
                if best_close.as_ref().is_none_or(|b| key > b.0) {
                    best_close = Some((key, tgt, dd, da, tev.count));
                }
            }
        }

        let mean_r = ev.mean_right();
        let frac_c = ev.frac_clean();
        let damaged_flanks = ev.n_right_told > 0 && (mean_r < cal.clean_mean_right || frac_c < 0.40);

        // 1. Slip reassignment onto a close stronger canonical/annotated sibling.
        if let Some((_, tgt, _dd, _da, tcnt)) = best_close {
            let ratio = tcnt as f64 / ev.count.max(1) as f64;
            let do_reassign = if ev.is_noncanonical() {
                ratio >= cal.noncanon_slip_ratio
            } else if damaged_flanks {
                ratio >= cal.canon_damaged_ratio
            } else {
                // Canonical (or unknown-motif) source with clean flanks: protect genuine NAGNAG / alt SS!
                // Reassign ONLY if heavily outnumbered (>=20x) AND low absolute support (<5 reads)
                // or modest flank quality (<7.0).
                ratio >= cal.canon_clean_ratio && (ev.count < 5 || mean_r < 7.0)
            };
            if do_reassign {
                reassign.insert(src, tgt);
                continue;
            }
        }

        // 2. Non-canonical artifact gate (WEFT Likeness::Both + microhomology + sibling check +
        // Confluence 50 bp local flanking fractional-depth & antisense CT-AC strand-flip guard).
        // Unknown-motif junctions (`motif == 4`, e.g. N bases or out-of-window) are never treated
        // as non-canonical artifacts; `foreign` loci bypass the strict motif gate.
        if ev.is_noncanonical() && !is_foreign_locus {
            let frac = ev.count as f64 / n_spliced_reads.max(1) as f64;
            let dominated_128 = best_parent_128.is_some_and(|(_, _, tcnt, _, _)| {
                (tcnt as f64) >= 5.0 * (ev.count as f64)
            });
            let mut keep_noncanon = if cal.library_noncanon_noise {
                // Corrupted non-canonical library (adapted from Confluence v2.1 `hybrid.rs`):
                // reject ALL unannotated non-canonical junctions inside loci that already contain
                // canonical/annotated junctions (`max_nc_in_canon_locus = 0`), and enforce strict
                // support + flank + local-depth thresholds on purely non-canonical loci.
                !has_canon_or_ann
                    && ev.count >= 30
                    && frac >= 0.25
                    && ev.alike <= 2
                    && (ev.n_right_told == 0 || mean_r >= 8.0)
                    && !dominated_128
            } else {
                ev.count >= cal.noncanon_min_reads
                    && frac >= cal.noncanon_min_frac
                    && ev.alike <= cal.noncanon_max_alike
                    && (ev.n_right_told == 0 || mean_r >= 5.0)
                    && !dominated_128
            };
            if keep_noncanon {
                let local_depth = local_flanking_depth(reads, src.0, src.1);
                let min_local_frac = if cal.library_noncanon_noise {
                    0.25
                } else {
                    cal.noncanon_min_local_depth_frac
                };
                if local_depth > 0.0
                    && (ev.count as f64) < min_local_frac * local_depth
                {
                    keep_noncanon = false;
                }
                // Antisense canonical (CT-AC/CT-GC/GT-AT on sense) strand-flip guard: reject
                // reverse-complement splice artifacts unless strongly corroborated on sense.
                let opp_canon = classify_splice_motif(genome, src.0, src.1, !forward) <= 2;
                if keep_noncanon && opp_canon {
                    if cal.library_noncanon_noise {
                        keep_noncanon = false;
                    } else {
                        let strong_sense = ev.count >= 10
                            && ev.alike <= 2
                            && (local_depth <= 0.0 || (ev.count as f64) >= 0.10 * local_depth);
                        if !strong_sense {
                            keep_noncanon = false;
                        }
                    }
                }
            }
            if !keep_noncanon {
                // If it has a strong canonical parent within 128 bp and damaged flanks, reassign
                // if close enough (<=32 bp), otherwise drop as an artifact.
                if let Some((_, tgt, tcnt, dd, da)) = best_parent_128 {
                    if dd <= 32 && da <= 32 && (tcnt as f64) >= 5.0 * (ev.count as f64) {
                        reassign.insert(src, tgt);
                        continue;
                    }
                }
                rejected.insert(src);
                continue;
            }
        } else {
            // 3. Canonical junction checks:
            // (a) Repeat-mediated deletion artifact: high direct-repeat microhomology + damaged flanks + low count.
            if ev.alike >= 10 && ev.count < 5 && ev.n_right_told > 0 && mean_r < 5.0 {
                rejected.insert(src);
                continue;
            }
            // (a2) Exon-internal cryptic exitron / RT template-switching deletion guard
            // (adapted from Confluence v2.1 `builder.rs` & `scorer.rs`, MIT License):
            //   1) Trace cryptic exitron (< 2.4% PSI) strictly inside predominantly unspliced loci
            //      (>= 75% mono-exonic reads, e.g. MALAT1 / NEAT1_2) with >= 100x spanning exon body,
            //      never touching multi-exon spliced genes with genuine intron retention.
            //   2) Microhomology (alike >= 6) or damaged-flank (mean_right < 5.0) exon-internal RT
            //      template-switching deletion (<= 1000 bp, < 10% PSI) inside a >= 25x sibling exon.
            if !is_foreign_locus && (src.1 - src.0 <= 2000 || ev.alike >= 6) {
                let span_cov = exon_spanning_unspliced_depth(reads, src.0, src.1);
                let trace_deep_exitron = is_predom_unspliced_locus
                    && span_cov >= 100
                    && (ev.count as f64) < 0.024 * (span_cov as f64);
                let rt_template_switch = span_cov >= 25
                    && src.1 - src.0 <= 1000
                    && ev.count < 10
                    && (ev.count as f64) < 0.10 * (span_cov as f64)
                    && (ev.alike >= 6 || (ev.n_right_told > 0 && mean_r < 3.0));
                if trace_deep_exitron || rt_template_switch {
                    rejected.insert(src);
                    continue;
                }
            }
            // (b) Farther slip (11..128 bp) with severely damaged flanks and >=20x stronger sibling.
            if let Some((_, _tgt, tcnt, dd, da)) = best_parent_128 {
                if dd.max(da) > cal.canon_slip_tol as u64
                    && (tcnt as f64) >= 20.0 * (ev.count as f64)
                    && damaged_flanks
                    && ev.count < 5
                {
                    rejected.insert(src);
                    continue;
                }
            }
            // (c) Clean, well-flanked canonical junction (not a repeat artifact or close slip):
            //     eligible to bypass `min_junction_frac` starvation in deep loci.
            if ev.is_canonical() {
                let near_strong_10 = best_close.is_some_and(|(_, _, _, _, tcnt)| {
                    (tcnt as f64) >= 10.0 * (ev.count as f64)
                });
                if ev.alike <= 5
                    && ev.n_clean_ge4 >= 2
                    && mean_r >= 5.0
                    && !near_strong_10
                {
                    clean_canonical.insert(src);
                }
            }
        }
    }

    // Apply single-hop slip reassignments to reads (reverting whole read if geometry breaks).
    let mut out_reads = vec![None; reads.len()];
    let mut n_reassigned_juncs = 0usize;
    if !reassign.is_empty() {
        for (ri, r) in reads.iter().enumerate() {
            if r.blocks.len() < 2 {
                continue;
            }
            let mut blocks = r.blocks.clone();
            let mut changed = 0usize;
            for k in 0..blocks.len() - 1 {
                if let Some(&(td, ta)) = reassign.get(&(blocks[k].1, blocks[k + 1].0)) {
                    blocks[k].1 = td;
                    blocks[k + 1].0 = ta;
                    changed += 1;
                }
            }
            if changed > 0
                && valid_blocks(&blocks)
                && blocks[0].0 == r.blocks[0].0
                && blocks.last().unwrap().1 == r.blocks.last().unwrap().1
            {
                let mut copy = (**r).clone();
                copy.blocks = blocks;
                out_reads[ri] = Some(copy);
                n_reassigned_juncs += changed;
            }
        }
    }

    let n_rejected_juncs = rejected.len();
    CalOutcome {
        reads: out_reads,
        rejected,
        clean_canonical,
        n_reassigned_juncs,
        n_rejected_juncs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_genome_with_intron(donor: usize, acceptor: usize, d_motif: &[u8; 2], a_motif: &[u8; 2], repeat_len: usize) -> LocusSequence {
        let mut x: u64 = 0x123456789abcdef1;
        let mut seq = Vec::with_capacity(acceptor + 100);
        for _ in 0..(acceptor + 100) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            seq.push(b"ACGT"[(x & 3) as usize]);
        }
        seq[donor] = d_motif[0];
        seq[donor + 1] = d_motif[1];
        seq[acceptor - 2] = a_motif[0];
        seq[acceptor - 1] = a_motif[1];
        for i in 0..repeat_len {
            seq[acceptor + i] = seq[donor + i];
        }
        LocusSequence { start: 0, seq }
    }

    #[test]
    fn alike_score_detects_direct_repeat_microhomology() {
        let g_clean = mk_genome_with_intron(100, 300, b"GT", b"AG", 0);
        let g_rep = mk_genome_with_intron(100, 300, b"GT", b"AG", 12);
        assert!(alike_score(&g_clean, 100, 300) <= 3);
        assert!(alike_score(&g_rep, 100, 300) >= 12);
    }

    #[test]
    fn calibration_protects_clean_nagnag_while_collapsing_noncanon_and_damaged_slips() {
        let mut g = mk_genome_with_intron(100, 300, b"GT", b"AG", 0);
        // Make a genuine canonical NAGNAG acceptor 3 bp upstream at 297 (AG at 295..297).
        g.seq[295] = b'A';
        g.seq[296] = b'G';
        // Make a non-canonical slip at 302 (not AG).
        g.seq[300] = b'C';
        g.seq[301] = b'C';

        let mk_clean_read = |d: i64, a: i64, mismatch_flank: bool| -> AlignedRead {
            let mut piece = g.seq[(d - 10) as usize..d as usize].to_vec();
            piece.extend_from_slice(&g.seq[a as usize..(a + 10) as usize]);
            if mismatch_flank {
                // Corrupt 3 bases adjacent to the acceptor so right_matches == 0.
                piece[10] = if piece[10] == b'A' { b'C' } else { b'A' };
                piece[11] = if piece[11] == b'A' { b'C' } else { b'A' };
            }
            AlignedRead {
                chrom_id: 0, is_reverse: false, ts: Some('+'), xs: None,
                blocks: vec![(0, d), (a, 380)], mapq: 60,
                clip_left: 0, clip_right: 0, polya_left: false, polya_right: false,
                clip_left_seq: vec![], clip_right_seq: vec![], end_left_seq: vec![], end_right_seq: vec![],
                intron_flanks: vec![IntronFlank {
                    left_ref: d - 10, right_ref: a + 10, piece, split: 10, left_clean: 10, right_clean: 10,
                }],
            }
        };

        let mut reads = Vec::new();
        for _ in 0..100 { reads.push(mk_clean_read(100, 300, false)); } // main annotated
        for _ in 0..6 { reads.push(mk_clean_read(100, 297, false)); }   // genuine clean canonical NAGNAG (6% -> protected!)
        for _ in 0..3 { reads.push(mk_clean_read(100, 302, true)); }    // non-canonical damaged slip (reassigned to 100..300!)
        let refs: Vec<&AlignedRead> = reads.iter().collect();
        let mut ann = FxHashSet::default();
        ann.insert((100, 300));
        let out = calibrate_locus_junctions(&refs, None, &ann, &g, true, &CalParams::default());

        // The 6 genuine clean NAGNAG reads must remain untouched.
        for ri in 100..106 {
            assert!(out.reads[ri].is_none(), "clean canonical NAGNAG must not be collapsed");
        }
        assert!(!out.rejected.contains(&(100, 297)));
        // The 3 non-canonical slip reads must be reassigned to (100, 300).
        for ri in 106..109 {
            assert_eq!(out.reads[ri].as_ref().unwrap().blocks, vec![(0, 100), (300, 380)]);
        }
    }

    #[test]
    fn unknown_motif_out_of_window_is_never_rejected_as_noncanonical() {
        let g = mk_genome_with_intron(100, 300, b"GT", b"AG", 0);
        // Junction (350, 900) extends past `g.seq.len()` (~400), so `classify_splice_motif` returns 4 (Unknown).
        let read = AlignedRead {
            chrom_id: 0, is_reverse: false, ts: Some('+'), xs: None,
            blocks: vec![(50, 350), (900, 1000)], mapq: 60,
            clip_left: 0, clip_right: 0, polya_left: false, polya_right: false,
            clip_left_seq: vec![], clip_right_seq: vec![], end_left_seq: vec![], end_right_seq: vec![],
            intron_flanks: vec![],
        };
        let reads = vec![&read; 3];
        let ann = FxHashSet::default();
        let out = calibrate_locus_junctions(&reads, None, &ann, &g, true, &CalParams::default());
        assert!(!out.rejected.contains(&(350, 900)), "motif==4 (Unknown) must not be treated as non-canonical");
    }

    #[test]
    fn noncanonical_fractional_depth_guard_rejects_deep_exon_artifacts() {
        // Non-canonical intron (200, 400) inside a deep unspliced exon (500 unspliced reads covering [150..450]).
        let g = mk_genome_with_intron(200, 400, b"CA", b"TT", 0);
        let spliced_nc = AlignedRead {
            chrom_id: 0, is_reverse: false, ts: Some('+'), xs: None,
            blocks: vec![(100, 200), (400, 500)], mapq: 60,
            clip_left: 0, clip_right: 0, polya_left: false, polya_right: false,
            clip_left_seq: vec![], clip_right_seq: vec![], end_left_seq: vec![], end_right_seq: vec![],
            intron_flanks: vec![],
        };
        let unspliced = AlignedRead {
            chrom_id: 0, is_reverse: false, ts: Some('+'), xs: None,
            blocks: vec![(100, 500)], mapq: 60,
            clip_left: 0, clip_right: 0, polya_left: false, polya_right: false,
            clip_left_seq: vec![], clip_right_seq: vec![], end_left_seq: vec![], end_right_seq: vec![],
            intron_flanks: vec![],
        };
        // 6 spliced non-canonical reads (100% of spliced reads!) but only 6 / 506 = 1.19% < 1.5% local flanking depth.
        let mut reads = Vec::new();
        for _ in 0..6 { reads.push(&spliced_nc); }
        for _ in 0..500 { reads.push(&unspliced); }
        let ann = FxHashSet::default();
        let out = calibrate_locus_junctions(&reads, None, &ann, &g, true, &CalParams::default());
        assert!(out.rejected.contains(&(200, 400)), "cryptic non-canonical junction below 1.5% local depth must be rejected");
    }

    #[test]
    fn antisense_ct_ac_strand_flip_is_rejected() {
        // CT..AC on '+' strand is canonical GT..AG on '-' strand -> antisense flip artifact.
        let g = mk_genome_with_intron(100, 300, b"CT", b"AC", 0);
        let flip_read = AlignedRead {
            chrom_id: 0, is_reverse: false, ts: Some('+'), xs: None,
            blocks: vec![(20, 100), (300, 380)], mapq: 60,
            clip_left: 0, clip_right: 0, polya_left: false, polya_right: false,
            clip_left_seq: vec![], clip_right_seq: vec![], end_left_seq: vec![], end_right_seq: vec![],
            intron_flanks: vec![],
        };
        let reads = vec![&flip_read; 6];
        let ann = FxHashSet::default();
        let out = calibrate_locus_junctions(&reads, None, &ann, &g, true, &CalParams::default());
        assert!(out.rejected.contains(&(100, 300)), "low-count antisense CT-AC flip must be rejected");
    }

    #[test]
    fn foreign_locus_exempts_noncanonical_motif_rejection() {
        // Synthetic/viral locus with 2 annotated non-canonical introns + 1 unannotated clean non-canonical intron.
        let mut g = mk_genome_with_intron(100, 200, b"CA", b"TT", 0);
        g.seq.resize(800, b'G');
        // Annot 1: (100, 200) CA..TT; Annot 2: (260, 360) GA..CC; Novel: (420, 520) TA..GG.
        g.seq[260..262].copy_from_slice(b"GA"); g.seq[358..360].copy_from_slice(b"CC");
        g.seq[420..422].copy_from_slice(b"TA"); g.seq[518..520].copy_from_slice(b"GG");
        let r_ann = AlignedRead {
            chrom_id: 0, is_reverse: false, ts: Some('+'), xs: None,
            blocks: vec![(50, 100), (200, 260), (360, 600)], mapq: 60,
            clip_left: 0, clip_right: 0, polya_left: false, polya_right: false,
            clip_left_seq: vec![], clip_right_seq: vec![], end_left_seq: vec![], end_right_seq: vec![],
            intron_flanks: vec![],
        };
        let r_nov = AlignedRead {
            chrom_id: 0, is_reverse: false, ts: Some('+'), xs: None,
            blocks: vec![(50, 100), (200, 260), (360, 420), (520, 600)], mapq: 60,
            clip_left: 0, clip_right: 0, polya_left: false, polya_right: false,
            clip_left_seq: vec![], clip_right_seq: vec![], end_left_seq: vec![], end_right_seq: vec![],
            intron_flanks: vec![],
        };
        let mut reads = vec![&r_ann; 20];
        reads.extend(vec![&r_nov; 3]);
        let mut ann = FxHashSet::default();
        ann.insert((100, 200));
        ann.insert((260, 360));
        let out = calibrate_locus_junctions(&reads, None, &ann, &g, true, &CalParams::default());
        assert!(!out.rejected.contains(&(420, 520)), "foreign locus must not reject clean non-canonical junction");
    }

    #[test]
    fn unspliced_beyond_rejects_straight_on_intron_match() {
        // Construct a genome where the right 12 bp after acceptor (300..312) are identical to the
        // intronic bases after donor (100..112), mimicking an aligner forcing an intron across a
        // repeat or pre-mRNA read that fits equally well straight into the intron.
        let g = mk_genome_with_intron(100, 300, b"GT", b"AG", 12);
        let mut piece = Vec::new();
        piece.extend_from_slice(&g.seq[88..100]);
        piece.extend_from_slice(&g.seq[300..312]);
        let flank = IntronFlank {
            left_ref: 88,
            right_ref: 312,
            piece,
            split: 12,
            left_clean: 10,
            right_clean: 10,
        };
        assert_eq!(flank_beats_unspliced(&flank, 100, 300, &g), Some(false));
        let r = AlignedRead {
            chrom_id: 0, is_reverse: false, ts: Some('+'), xs: None,
            blocks: vec![(50, 100), (300, 312)], mapq: 60,
            clip_left: 0, clip_right: 0, polya_left: false, polya_right: false,
            clip_left_seq: vec![], clip_right_seq: vec![], end_left_seq: vec![], end_right_seq: vec![],
            intron_flanks: vec![flank],
        };
        let reads = vec![&r; 4];
        let ann = FxHashSet::default();
        let cal = CalParams { check_unspliced_beyond: true, ..CalParams::default() };
        let out = calibrate_locus_junctions(&reads, None, &ann, &g, true, &cal);
        assert!(out.rejected.contains(&(100, 300)), "100% MUTE unannotated junction must be rejected");
    }

    #[test]
    fn library_noncanon_noise_blocks_unannotated_foreign_relaxation_and_mixed_nc() {
        // Locus with one canonical GT-AG intron and two high-count non-canonical introns.
        // Under normal libraries unannotated foreign relaxation could trigger, whereas under
        // `library_noncanon_noise = true` all unannotated non-canonical junctions in canonical
        // loci must be rejected.
        let mut g = mk_genome_with_intron(100, 200, b"GT", b"AG", 0);
        g.seq.resize(800, b'G');
        g.seq[260..262].copy_from_slice(b"CA"); g.seq[358..360].copy_from_slice(b"TT");
        g.seq[420..422].copy_from_slice(b"GG"); g.seq[518..520].copy_from_slice(b"CA");
        let r = AlignedRead {
            chrom_id: 0, is_reverse: false, ts: Some('+'), xs: None,
            blocks: vec![(50, 100), (200, 260), (360, 420), (520, 600)], mapq: 60,
            clip_left: 0, clip_right: 0, polya_left: false, polya_right: false,
            clip_left_seq: vec![], clip_right_seq: vec![], end_left_seq: vec![], end_right_seq: vec![],
            intron_flanks: vec![],
        };
        let reads = vec![&r; 12];
        let ann = FxHashSet::default();
        let cal = CalParams { library_noncanon_noise: true, ..CalParams::default() };
        let out = calibrate_locus_junctions(&reads, None, &ann, &g, true, &cal);
        assert!(!out.rejected.contains(&(100, 200)), "canonical GT-AG must be kept");
        assert!(out.rejected.contains(&(260, 360)), "non-canonical CA-TT must be rejected under library_noncanon_noise");
        assert!(out.rejected.contains(&(420, 520)), "non-canonical GG-CA must be rejected under library_noncanon_noise");
    }

    #[test]
    fn exon_internal_trace_exitron_and_rt_template_switch_rejected() {
        // 1) Trace cryptic exitron (2 reads inside 150x continuous unspliced exon -> 1.3% < 2.4%).
        let g = mk_genome_with_intron(200, 450, b"GT", b"AG", 0);
        let spliced = AlignedRead {
            chrom_id: 0, is_reverse: false, ts: Some('+'), xs: None,
            blocks: vec![(100, 200), (450, 550)], mapq: 60,
            clip_left: 0, clip_right: 0, polya_left: false, polya_right: false,
            clip_left_seq: vec![], clip_right_seq: vec![], end_left_seq: vec![], end_right_seq: vec![],
            intron_flanks: vec![],
        };
        let unspliced = AlignedRead {
            chrom_id: 0, is_reverse: false, ts: Some('+'), xs: None,
            blocks: vec![(100, 550)], mapq: 60,
            clip_left: 0, clip_right: 0, polya_left: false, polya_right: false,
            clip_left_seq: vec![], clip_right_seq: vec![], end_left_seq: vec![], end_right_seq: vec![],
            intron_flanks: vec![],
        };
        let mut reads = vec![&spliced; 3];
        reads.extend(vec![&unspliced; 150]);
        let ann = FxHashSet::default();
        let out = calibrate_locus_junctions(&reads, None, &ann, &g, true, &CalParams::default());
        assert!(out.rejected.contains(&(200, 450)), "1.9% trace cryptic exitron inside 150x unspliced exon must be rejected");

        // Genuine 5% clean exitron inside 100x exon (alike <= 3) stays protected!
        let mut reads_real = vec![&spliced; 5];
        reads_real.extend(vec![&unspliced; 100]);
        let out_real = calibrate_locus_junctions(&reads_real, None, &ann, &g, true, &CalParams::default());
        assert!(!out_real.rejected.contains(&(200, 450)), "5% clean GT-AG exitron must stay protected");

        // 2) Microhomology RT template-switching deletion (6 bp direct repeat, 3 reads inside 50x exon = 6% < 10%).
        let g_rep = mk_genome_with_intron(200, 450, b"GT", b"AG", 6);
        let mut reads_rt = vec![&spliced; 3];
        reads_rt.extend(vec![&unspliced; 50]);
        let out_rt = calibrate_locus_junctions(&reads_rt, None, &ann, &g_rep, true, &CalParams::default());
        assert!(out_rt.rejected.contains(&(200, 450)), "microhomology RT deletion (<10% of >=25x exon) must be rejected");
    }
}
