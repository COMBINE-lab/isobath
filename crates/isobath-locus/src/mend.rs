//! Read-level annotated splice-junction mending and micro-exon rescue via 128-bit bit-parallel
//! Myers/Hyyrö edit distance.
//!
//! # Attribution
//! Algorithm and window geometry (`NEAR = 32`, `BESIDE = 10`, `MOST = 128`) adapted from **WEFT**
//! (`src/weft/csrc/ref_guided/mend.hpp` and `reads.hpp`, Alexander Tarashansky, OpenEvidence,
//! <https://github.com/openevidence/weft>, MIT License), using the bit-parallel Myers (1999) /
//! Hyyrö (2003) edit-distance recurrence:
//! - G. Myers (1999), *A fast bit-vector algorithm for approximate string matching based on
//!   dynamic programming*, J. ACM 46(3):395–415.
//! - H. Hyyrö (2003), *A bit-vector algorithm for computing Levenshtein and Damerau edit
//!   distances*, Nordic J. Computing 10(1):29–39.

use rustc_hash::{FxHashMap, FxHashSet};
use isobath_reads::io::{AlignedRead, IntronFlank, Transcript};

use crate::LocusSequence;

/// Maximum coordinate offset (bp) from an annotated intron, and maximum summed micro-exon length
/// spanned when rescuing skipped annotated micro-exons.
pub const NEAR: i64 = 32;
/// Exonic flanking bases compared beyond `NEAR` on each side of the intron.
pub const BESIDE: i64 = 10;
/// Maximum read-piece length supported by 128-bit Myers bit-parallel DP.
pub const MOST: usize = 128;

#[inline]
fn encode_base(b: u8) -> usize {
    match b.to_ascii_uppercase() {
        b'A' => 0,
        b'C' => 1,
        b'G' => 2,
        b'T' => 3,
        _ => 4,
    }
}

/// Read subsequence (`<= 128` bp) indexed as forward and reverse 128-bit base-equality bitmasks
/// for Myers (1999) / Hyyrö (2003) bit-parallel edit distance (adapted from WEFT `Piece`).
pub struct Piece<'a> {
    seq: &'a [u8],
    len: usize,
    eq_fwd: [u128; 5],
    eq_rev: [u128; 5],
}

impl<'a> Piece<'a> {
    pub fn new(seq: &'a [u8]) -> Self {
        let len = seq.len().min(MOST);
        let mut eq_fwd = [0u128; 5];
        let mut eq_rev = [0u128; 5];
        for (i, &ch) in seq[..len].iter().enumerate() {
            let b = encode_base(ch);
            if b < 4 {
                eq_fwd[b] |= 1u128 << i;
                eq_rev[b] |= 1u128 << (len - 1 - i);
            }
        }
        Self { seq: &seq[..len], len, eq_fwd, eq_rev }
    }

    /// Global edit distance between every prefix `seq[..i]` (or suffix `seq[len-i..]` when
    /// `back == true`) and `target` (reversed when `back == true`).
    pub fn differences(&self, target: &[u8], back: bool) -> Vec<i32> {
        let mut more: u128 = !0u128;
        let mut less: u128 = 0u128;
        let n = target.len();
        let eq = if back { &self.eq_rev } else { &self.eq_fwd };
        for j in 0..n {
            let ch = if back { target[n - 1 - j] } else { target[j] };
            let e = eq[encode_base(ch)];
            let x = e | less;
            let d = (((x & more).wrapping_add(more)) ^ more) | x;
            let up = ((less | !(d | more)) << 1) | 1;
            let down = (more & d) << 1;
            more = down | !(d | up);
            less = up & d;
        }
        let mut dist = vec![0i32; self.len + 1];
        dist[0] = n as i32;
        for i in 0..self.len {
            dist[i + 1] = dist[i] + (((more >> i) & 1) as i32) - (((less >> i) & 1) as i32);
        }
        dist
    }

    /// Best splice split position in `self.seq` across `target[..t]` and `target[t..]` minimizing
    /// total edit distance, breaking ties by maximizing `min(left_exact, right_exact)` up to `most`.
    /// Returns `(split_idx, min_flank_matches)`.
    pub fn crosses(&self, target: &[u8], t: usize, most: usize) -> (usize, usize) {
        let a = self.differences(&target[..t], false);
        let b = self.differences(&target[t..], true);
        let mut least = i32::MAX;
        let mut best_right = 0usize;
        let mut best_i = 0usize;
        for i in 0..=self.len {
            let d = a[i] + b[self.len - i];
            if d > least {
                continue;
            }
            let mut l = 0usize;
            while l < most && l < i && l < t {
                let sb = encode_base(self.seq[i - 1 - l]);
                let tb = encode_base(target[t - 1 - l]);
                if tb < 4 && sb == tb { l += 1; } else { break; }
            }
            let mut r = 0usize;
            while r < most && i + r < self.len && t + r < target.len() {
                let sb = encode_base(self.seq[i + r]);
                let tb = encode_base(target[t + r]);
                if tb < 4 && sb == tb { r += 1; } else { break; }
            }
            let m = l.min(r);
            if d < least || m > best_right {
                least = d;
                best_right = m;
                best_i = i;
            }
        }
        (best_i, best_right)
    }
}

/// Per-locus index of annotated transcript intron chains for fast candidate lookup within `NEAR`.
pub struct LocusMender {
    /// All annotated single introns `(d, a)`.
    ann_set: FxHashSet<(i64, i64)>,
    /// Each annotated transcript's sorted genomic intron list.
    tx_introns: Vec<Vec<(i64, i64)>>,
    /// Sorted by donor `d`: `(d, tx_idx, intron_idx)`.
    by_donor: Vec<(i64, usize, usize)>,
}

/// Audit counters for read-level Myers/Hyyrö junction mending.
#[derive(Clone, Debug, Default)]
pub struct MendStats {
    pub mended_reads: usize,
    pub mended_introns: usize,
    pub microexons_rescued: usize,
}

/// Result of read-level mending across a locus's reads.
pub struct MendOutcome {
    pub reads: Vec<Option<AlignedRead>>,
    /// Per-read per-intron override for flanking `right_bases` when an intron was mended
    /// (carrying WEFT's `MOVED` flag as `(right_bases, moved)`).
    pub mended_rights: Vec<Vec<Option<(u8, bool)>>>,
    pub stats: MendStats,
}

type MendChoice = (Vec<(i64, i64)>, Vec<u8>);

impl LocusMender {
    pub fn new(annotated: &[&Transcript]) -> Self {
        let mut ann_set = FxHashSet::default();
        let mut tx_introns = Vec::with_capacity(annotated.len());
        let mut by_donor = Vec::new();
        for t in annotated {
            let ints = t.introns();
            if ints.is_empty() {
                continue;
            }
            let ti = tx_introns.len();
            for (ii, &(d, a)) in ints.iter().enumerate() {
                ann_set.insert((d, a));
                by_donor.push((d, ti, ii));
            }
            tx_introns.push(ints);
        }
        by_donor.sort_unstable();
        Self { ann_set, tx_introns, by_donor }
    }

    pub fn is_empty(&self) -> bool {
        self.ann_set.is_empty()
    }

    /// Collect all distinct annotated intron subchains `v = [(d_0, a_0), ..., (d_r, a_r)]` whose
    /// outer span starts within `NEAR` of `d`, ends within `NEAR` of `a`, and whose summed internal
    /// micro-exon lengths do not exceed `NEAR`.
    fn candidates_near(&self, d: i64, a: i64) -> Vec<Vec<(i64, i64)>> {
        let mut out: Vec<Vec<(i64, i64)>> = Vec::new();
        let start = self.by_donor.partition_point(|&(ad, _, _)| ad < d - NEAR);
        for &(ad, ti, ii) in &self.by_donor[start..] {
            if ad > d + NEAR {
                break;
            }
            let chain = &self.tx_introns[ti];
            let mut micro_sum = 0i64;
            for end_idx in ii..chain.len() {
                if end_idx > ii {
                    let micro = chain[end_idx].0 - chain[end_idx - 1].1;
                    if micro <= 0 {
                        break;
                    }
                    micro_sum += micro;
                }
                if micro_sum > NEAR || chain[end_idx].1 > a + NEAR {
                    break;
                }
                if chain[end_idx].1 >= a - NEAR {
                    let cand = chain[ii..=end_idx].to_vec();
                    if !out.contains(&cand) {
                        out.push(cand);
                    }
                }
            }
        }
        out
    }

    /// Test whether any annotated intron (or annotated micro-exon intron pair) near `(d, a)` explains
    /// `flank.piece` with strictly fewer edit differences (or equal differences when `allow_tie` is
    /// set and the edit distance is strictly lower or identical at a shorter shift).
    /// Returns `Some((replacement_introns, right_bases_per_intron))` if mended.
    fn mend_one(
        &self,
        d: i64,
        a: i64,
        flank: &IntronFlank,
        genome: &LocusSequence,
        allow_tie: bool,
    ) -> Option<MendChoice> {
        if self.ann_set.contains(&(d, a)) || flank.piece.is_empty() || flank.piece.len() > MOST {
            return None;
        }
        let cands = self.candidates_near(d, a);
        if cands.is_empty() {
            return None;
        }
        let around = (flank.left_ref, flank.right_ref);
        if around.0 >= d || around.1 <= a {
            return None;
        }
        let build_seq = |introns: &[(i64, i64)], splits: Option<&mut Vec<usize>>| -> Option<Vec<u8>> {
            let mut s = Vec::with_capacity(flank.piece.len() + 32);
            let mut from = around.0;
            let mut sp = splits;
            for (k, &(id, ia)) in introns.iter().enumerate() {
                if id <= from || ia >= around.1 {
                    return None;
                }
                let slice = genome.slice(from, id)?;
                s.extend_from_slice(slice);
                if let Some(ref mut v) = sp {
                    v.push(s.len());
                }
                from = ia;
                let _ = k;
            }
            let tail = genome.slice(from, around.1)?;
            s.extend_from_slice(tail);
            Some(s)
        };

        let raw_seq = build_seq(&[(d, a)], None)?;
        let piece = Piece::new(&flank.piece);
        let raw_dist = *piece.differences(&raw_seq, false).last().unwrap();

        type MendCandKey = ((i32, i64, usize), Vec<(i64, i64)>);
        let mut best: Option<MendCandKey> = None;
        for cand in cands {
            if cand.len() == 1 && cand[0] == (d, a) {
                continue;
            }
            let Some(cseq) = build_seq(&cand, None) else { continue };
            let cdist = *piece.differences(&cseq, false).last().unwrap();
            let improves = if allow_tie { cdist <= raw_dist } else { cdist < raw_dist };
            if !improves {
                continue;
            }
            let shift = (cand[0].0 - d).abs() + (cand.last().unwrap().1 - a).abs();
            // Prefer lowest edit distance, then smallest total shift, then fewer introns on exact tie.
            let key = (cdist, shift, cand.len());
            if best.as_ref().is_none_or(|(bk, _)| key < *bk) {
                best = Some((key, cand));
            }
        }
        let (_, chosen) = best?;
        let mut splits = Vec::with_capacity(chosen.len());
        let chosen_seq = build_seq(&chosen, Some(&mut splits))?;
        let mut rights = Vec::with_capacity(chosen.len());
        for t in splits {
            let (_, r) = piece.crosses(&chosen_seq, t, BESIDE as usize);
            rights.push(r.min(BESIDE as usize) as u8);
        }
        Some((chosen, rights))
    }

    /// Mend all reads in a locus in parallel-friendly read-only fashion.
    ///
    /// When `allow_tie` is `true` (WEFT default), an annotated intron with equal edit distance to
    /// the aligner's placement is adopted (absorbing slide-equivalent repeats and ambiguous ties);
    /// when `false`, strictly fewer edit differences are required (letting `slide.rs` handle exact
    /// repeat slides separately).
    pub fn mend_reads(
        &self,
        reads: &[&AlignedRead],
        genome: &LocusSequence,
        allow_tie: bool,
    ) -> MendOutcome {
        let mut out_reads = vec![None; reads.len()];
        let mut out_rights: Vec<Vec<Option<(u8, bool)>>> = Vec::with_capacity(reads.len());
        let mut stats = MendStats::default();
        if self.is_empty() {
            for r in reads {
                out_rights.push(vec![None; r.blocks.len().saturating_sub(1)]);
            }
            return MendOutcome { reads: out_reads, mended_rights: out_rights, stats };
        }

        // Memoize per-locus check of whether a raw intron has any nearby annotated candidate.
        let mut has_near_cache: FxHashMap<(i64, i64), bool> = FxHashMap::default();
        let mut has_near = |d: i64, a: i64| -> bool {
            if self.ann_set.contains(&(d, a)) {
                return false;
            }
            *has_near_cache.entry((d, a)).or_insert_with(|| !self.candidates_near(d, a).is_empty())
        };

        for (ri, read) in reads.iter().enumerate() {
            let n_int = read.blocks.len().saturating_sub(1);
            if n_int == 0 || read.intron_flanks.len() != n_int {
                out_rights.push(vec![None; n_int]);
                continue;
            }
            let any_cand = (0..n_int).any(|k| has_near(read.blocks[k].1, read.blocks[k + 1].0));
            if !any_cand {
                out_rights.push(vec![None; n_int]);
                continue;
            }

            let mut new_introns: Vec<(i64, i64)> = Vec::with_capacity(n_int + 2);
            let mut new_rights: Vec<Option<(u8, bool)>> = Vec::with_capacity(n_int + 2);
            let mut new_flanks: Vec<IntronFlank> = Vec::with_capacity(n_int + 2);
            let mut changed_introns = 0usize;
            let mut rescued_micro = 0usize;

            for k in 0..n_int {
                let (d, a) = (read.blocks[k].1, read.blocks[k + 1].0);
                if has_near(d, a) {
                    if let Some((chosen, rts)) = self.mend_one(d, a, &read.intron_flanks[k], genome, allow_tie) {
                        // Ensure no overlap with the previous intron in the reconstructed chain.
                        let prev_ok = new_introns.last().is_none_or(|prev| chosen[0].0 > prev.1);
                        if prev_ok {
                            changed_introns += 1;
                            if chosen.len() > 1 {
                                rescued_micro += chosen.len() - 1;
                            }
                            for (ci, &(cd, ca)) in chosen.iter().enumerate() {
                                new_introns.push((cd, ca));
                                new_rights.push(Some((rts[ci], true)));
                                new_flanks.push(IntronFlank {
                                    left_ref: cd,
                                    right_ref: ca,
                                    piece: Vec::new(),
                                    split: 0,
                                    left_clean: 0,
                                    right_clean: 0,
                                });
                            }
                            continue;
                        }
                    }
                }
                new_introns.push((d, a));
                new_rights.push(None);
                new_flanks.push(read.intron_flanks[k].clone());
            }

            if changed_introns > 0 {
                // Reconstruct exon blocks from outer read span + mended intron list.
                let span_s = read.blocks[0].0;
                let span_e = read.blocks.last().unwrap().1;
                let mut blocks = Vec::with_capacity(new_introns.len() + 1);
                let mut cur = span_s;
                let mut valid = true;
                for &(d, a) in &new_introns {
                    if d <= cur || a <= d || a >= span_e {
                        valid = false;
                        break;
                    }
                    blocks.push((cur, d));
                    cur = a;
                }
                if valid && span_e > cur {
                    blocks.push((cur, span_e));
                    let mut copy = (**read).clone();
                    copy.blocks = blocks;
                    copy.intron_flanks = new_flanks;
                    out_reads[ri] = Some(copy);
                    out_rights.push(new_rights);
                    stats.mended_reads += 1;
                    stats.mended_introns += changed_introns;
                    stats.microexons_rescued += rescued_micro;
                    continue;
                }
            }
            out_rights.push(vec![None; n_int]);
        }

        MendOutcome { reads: out_reads, mended_rights: out_rights, stats }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_levenshtein(a: &[u8], b: &[u8]) -> i32 {
        let mut dp = vec![vec![0i32; b.len() + 1]; a.len() + 1];
        for (i, row) in dp.iter_mut().enumerate().take(a.len() + 1) { row[0] = i as i32; }
        for (j, cell) in dp[0].iter_mut().enumerate().take(b.len() + 1) { *cell = j as i32; }
        for i in 1..=a.len() {
            for j in 1..=b.len() {
                let sub = dp[i - 1][j - 1] + i32::from(a[i - 1] != b[j - 1]);
                dp[i][j] = sub.min(dp[i - 1][j] + 1).min(dp[i][j - 1] + 1);
            }
        }
        dp[a.len()][b.len()]
    }

    #[test]
    fn myers_128bit_matches_naive_dp_across_lengths_and_directions() {
        let a = b"ACGTACGTACGTTTGCAACCGGTTAAGGCCATCGATCGATCGTAGCTAGCTAGCTAACGTTAGCATCGATCG";
        let b = b"ACGTCGTACGTTTGCAACCGGTTAGGCCATCGATCGATCGTAGCTGCTAGCTAACGTTAGCATCGAT";
        let p = Piece::new(a);
        let d_fwd = p.differences(b, false);
        assert_eq!(d_fwd[a.len()], naive_levenshtein(a, b));
        let d_rev = p.differences(b, true);
        let a_rev: Vec<u8> = a.iter().rev().copied().collect();
        let b_rev: Vec<u8> = b.iter().rev().copied().collect();
        assert_eq!(d_rev[a.len()], naive_levenshtein(&a_rev, &b_rev));
        // Also test >64 bp boundary explicitly (high 64 bits of u128).
        let long_a = [a.as_slice(), b"GCTAGCTAGC"].concat();
        let long_b = [b.as_slice(), b"GCTACGTAGC"].concat();
        assert!(long_a.len() > 64 && long_a.len() <= 128);
        let pl = Piece::new(&long_a);
        assert_eq!(*pl.differences(&long_b, false).last().unwrap(), naive_levenshtein(&long_a, &long_b));
    }

    fn make_genome(len: usize) -> LocusSequence {
        // Non-repetitive deterministic pseudo-random genome.
        let mut x: u64 = 0x9e3779b97f4a7c15;
        let mut seq = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            seq.push(b"ACGT"[(x & 3) as usize]);
        }
        LocusSequence { start: 0, seq }
    }

    fn mk_read_with_flank(blocks: Vec<(i64, i64)>, left_ref: i64, right_ref: i64, piece: Vec<u8>, split: u8) -> AlignedRead {
        AlignedRead {
            chrom_id: 0, is_reverse: false, ts: Some('+'), xs: None, blocks, mapq: 60,
            clip_left: 0, clip_right: 0, polya_left: false, polya_right: false,
            clip_left_seq: vec![], clip_right_seq: vec![], end_left_seq: vec![], end_right_seq: vec![],
            intron_flanks: vec![IntronFlank { left_ref, right_ref, piece, split, left_clean: 10, right_clean: 10 }],
        }
    }

    #[test]
    fn mends_shifted_intron_and_rescues_skipped_microexon_while_preserving_true_alt_ss() {
        let g = make_genome(600);
        // Annotated transcript with a 12 bp micro-exon [250, 262) between introns (100, 250) and (262, 400).
        let t_micro = Transcript {
            id: "t_micro".into(), gene: "g".into(), chrom: "chr1".into(), strand: '+',
            exons: vec![(0, 100), (250, 262), (400, 550)],
        };
        // Annotated transcript with standard intron (100, 400).
        let t_std = Transcript {
            id: "t_std".into(), gene: "g".into(), chrom: "chr1".into(), strand: '+',
            exons: vec![(0, 100), (400, 550)],
        };

        // 1. Read actually carries the 12 bp micro-exon sequence, but aligner skipped it as one intron (100, 400)
        //    with a 12 bp insertion!
        let mut piece_micro = g.seq[60..100].to_vec();
        piece_micro.extend_from_slice(&g.seq[250..262]);
        piece_micro.extend_from_slice(&g.seq[400..440]);
        let r_micro = mk_read_with_flank(vec![(0, 100), (400, 550)], 60, 440, piece_micro, 40);
        let mender_micro = LocusMender::new(&[&t_micro]);
        let out = mender_micro.mend_reads(&[&r_micro], &g, false);
        assert_eq!(out.stats.mended_reads, 1);
        assert_eq!(out.stats.microexons_rescued, 1);
        assert_eq!(out.reads[0].as_ref().unwrap().blocks, vec![(0, 100), (250, 262), (400, 550)]);

        // 2. Read has a 4 bp shifted intron (104, 404) caused by aligner error, while its true sequence
        //    comes from the annotated intron (100, 400).
        let mut piece_err = g.seq[62..100].to_vec();
        piece_err.extend_from_slice(&g.seq[400..446]);
        let r_err = mk_read_with_flank(vec![(0, 104), (404, 550)], 62, 446, piece_err, 42);
        let mender_std = LocusMender::new(&[&t_std]);
        let out_err = mender_std.mend_reads(&[&r_err], &g, false);
        assert_eq!(out_err.stats.mended_reads, 1);
        assert_eq!(out_err.reads[0].as_ref().unwrap().blocks, vec![(0, 100), (400, 550)]);

        // 3. Genuine 3 bp NAGNAG alternative acceptor (100, 397): read sequence genuinely matches
        //    [60..100) ++ [397..440). Myers edit distance is 0 for (100, 397) vs 3 for (100, 400),
        //    so it MUST NOT be mended onto the annotated site!
        let mut piece_alt = g.seq[60..100].to_vec();
        piece_alt.extend_from_slice(&g.seq[397..440]);
        let r_alt = mk_read_with_flank(vec![(0, 100), (397, 550)], 60, 440, piece_alt, 40);
        let out_alt = mender_std.mend_reads(&[&r_alt], &g, true);
        assert_eq!(out_alt.stats.mended_reads, 0, "genuine 3 bp alt acceptor must be preserved");
    }
}
