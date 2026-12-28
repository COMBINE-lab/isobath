//! Soft-clipped terminal-exon rescue across supported splice junctions via banded DP.
//!
//! # Attribution
//! Banded dynamic programming (`NEAR = 10`, `BAND = 5`, `ENOUGH = 10`) and poly(A)/poly(T)-neutral
//! match scoring (`Tail::right`, awarding `0` for `A` on right tails and `T` on left tails) are
//! adapted from **WEFT** (`src/weft/csrc/ref_guided/tails.hpp` and `molecules.hpp`, Alexander
//! Tarashansky, OpenEvidence, <https://github.com/openevidence/weft>, MIT License).

use rustc_hash::FxHashMap;
use isobath_reads::io::AlignedRead;

use crate::LocusSequence;

/// Maximum bp distance from a read's aligned end to a splice site (WEFT `Onward::NEAR`).
pub const NEAR: i64 = 10;
/// Half-bandwidth (max indels) of the banded alignment (WEFT `Onward::BAND`).
pub const BAND: i32 = 5;
/// Minimum net alignment score gain beyond the splice site to accept an extension (WEFT `Tail::ENOUGH`).
pub const ENOUGH: i32 = 10;
/// Maximum iterative extensions on one end (guards against pathological repeat loops).
const MAX_HOPS: usize = 3;

#[inline]
fn encode_base(b: u8) -> u8 {
    match b.to_ascii_uppercase() {
        b'A' => 0,
        b'C' => 1,
        b'G' => 2,
        b'T' => 3,
        _ => 4,
    }
}

/// Poly(A)/poly(T)-neutral match score (WEFT `Tail::right`): matching `A` on a right tail or `T`
/// on a left tail scores `0` so untrimmed poly(A)/poly(T) runs can never drive a false extension.
#[inline]
fn match_score(is_right: bool, base: u8) -> i32 {
    if is_right {
        i32::from(base != 0) // A -> 0, C/G/T -> 1
    } else {
        i32::from(base != 3) // T -> 0, A/C/G -> 1
    }
}

#[derive(Clone, Copy, Debug)]
struct Way {
    at: i64,
    to: i64,
    reads: u32,
}

#[derive(Clone, Copy, Debug)]
struct Step {
    score: i32,
    bases: i64,
    used: usize,
    off: i64,
    way: Option<Way>,
}

/// Banded-DP soft-clip extender across a locus's supported/annotated introns (adapted from WEFT `Onward`).
pub struct TailRescuer<'a> {
    genome: &'a LocusSequence,
    /// Sorted by `at`: left extensions (`at = acceptor`, `to = donor`) and right extensions
    /// (`at = donor`, `to = acceptor`).
    ways_left: Vec<Way>,
    ways_right: Vec<Way>,
}

impl<'a> TailRescuer<'a> {
    pub fn new(genome: &'a LocusSequence, jsupport: &FxHashMap<(i64, i64), u32>, supported: &rustc_hash::FxHashSet<(i64, i64)>) -> Self {
        let mut ways_left = Vec::with_capacity(supported.len());
        let mut ways_right = Vec::with_capacity(supported.len());
        for &(d, a) in supported {
            let reads = jsupport.get(&(d, a)).copied().unwrap_or(1);
            ways_right.push(Way { at: d, to: a, reads });
            ways_left.push(Way { at: a, to: d, reads });
        }
        ways_left.sort_unstable_by_key(|w| (w.at, w.to));
        ways_right.sort_unstable_by_key(|w| (w.at, w.to));
        Self { genome, ways_left, ways_right }
    }

    #[inline]
    fn beyond(&self, is_right: bool, border: i64, j: i64) -> u8 {
        let coord = if is_right { border + j } else { border - 1 - j };
        self.genome.base(coord).map(encode_base).unwrap_or(4)
    }

    /// Find the best single intron step from `end` given outward-oriented tail sequence `tail`
    /// starting at aligned-boundary index `p` (`tail[..p]` are aligned bases inside the current exon,
    /// `tail[p..]` are clipped bases extending outward).
    fn step(&self, is_right: bool, end: i64, p: usize, tail: &[u8]) -> Step {
        let mut best = Step { score: 0, bases: 0, used: 0, off: 0, way: None };
        let ways = if is_right { &self.ways_right } else { &self.ways_left };
        let start = ways.partition_point(|w| w.at < end - NEAR);
        const WIDTH: usize = (2 * BAND + 1) as usize;
        let mut dp = [[-1000i32; WIDTH]; 2];

        for w in &ways[start..] {
            if w.at > end + NEAR {
                break;
            }
            let off = if is_right { w.at - end } else { end - w.at };
            let from_i64 = p as i64 + off.min(0);
            if from_i64 < 0 {
                continue;
            }
            let from = from_i64 as usize;
            let rest = off.max(0) as usize;
            if tail.len() < from + rest + ENOUGH as usize {
                continue;
            }
            let n = tail.len() - from;
            let mut before = 0i32;
            let mut cur = Step { score: 0, bases: 0, used: 0, off, way: None };

            for i in 0..=n {
                let r_cur = i & 1;
                let r_up = 1 - r_cur;
                let a = if i > 0 { tail[from + i - 1] } else { 4 };
                for d in 0..WIDTH {
                    let j = i as i32 + d as i32 - BAND;
                    let mut z = -1000i32;
                    if i == 0 && j == 0 {
                        z = 0;
                    }
                    if j > 0 && d > 0 {
                        z = z.max(dp[r_cur][d - 1] - 2);
                    }
                    if i > 0 && j >= 0 && d + 1 < WIDTH {
                        z = z.max(dp[r_up][d + 1] - 2);
                    }
                    if i > 0 && j > 0 {
                        let ju = j as usize;
                        let gbase = if ju <= rest {
                            self.beyond(is_right, end, (ju - 1) as i64)
                        } else {
                            self.beyond(is_right, w.to, (ju - 1 - rest) as i64)
                        };
                        let sc = if a < 4 && a == gbase { match_score(is_right, a) } else { -2 };
                        z = z.max(dp[r_up][d] + sc);
                    }
                    dp[r_cur][d] = z;
                    if j < 0 {
                        continue;
                    }
                    let ju = j as usize;
                    if ju <= rest {
                        if z > before { before = z; }
                    } else if z > cur.score {
                        cur.score = z;
                        cur.bases = (ju - rest) as i64;
                        cur.used = from + i;
                    }
                }
            }
            if cur.score - before < ENOUGH {
                continue;
            }
            cur.way = Some(*w);
            let better = match best.way {
                None => true,
                Some(bw) => {
                    let r_new = (cur.score, w.reads, -(w.to - w.at).abs(), cur.off);
                    let r_old = (best.score, bw.reads, -(bw.to - bw.at).abs(), best.off);
                    r_new > r_old
                }
            };
            if better {
                best = cur;
            }
        }
        best
    }

    fn extend_side(&self, blocks: &mut Vec<(i64, i64)>, is_right: bool, tail: &[u8], init_p: usize) -> usize {
        let mut p = init_p;
        let mut hops = 0usize;
        while hops < MAX_HOPS {
            let end = if is_right { blocks.last().unwrap().1 } else { blocks[0].0 };
            let st = self.step(is_right, end, p, tail);
            let Some(w) = st.way else { break };
            if st.bases <= 0 {
                break;
            }
            // Ensure adjusting the current terminal block leaves it non-empty.
            if is_right {
                let last = blocks.last_mut().unwrap();
                if w.at <= last.0 || w.to <= w.at {
                    break;
                }
                last.1 = w.at;
                blocks.push((w.to, w.to + st.bases));
            } else {
                let first = &mut blocks[0];
                if w.at >= first.1 || w.to >= w.at || w.to - st.bases < 0 {
                    break;
                }
                first.0 = w.at;
                blocks.insert(0, (w.to - st.bases, w.to));
            }
            p = st.used;
            hops += 1;
        }
        hops
    }

    /// Attempt to rescue soft-clipped terminal exons at either end of `blocks`.
    /// Returns `(extended_left, extended_right)` flags when at least one intron was added.
    pub fn rescue_read(&self, r: &AlignedRead, blocks: &mut Vec<(i64, i64)>) -> (bool, bool) {
        let mut ext_l = false;
        let mut ext_r = false;
        // Left end: skip if poly(T) tail (reverse-strand poly(A)) or insufficient clip.
        if !r.polya_left && r.clip_left_seq.len() >= ENOUGH as usize {
            // Outward-oriented left tail: reversed `end_left_seq` (inward aligned bases closest to
            // left end) followed by reversed `clip_left_seq` (bases extending leftward).
            let mut tail = Vec::with_capacity(r.end_left_seq.len() + r.clip_left_seq.len());
            for &b in r.end_left_seq.iter().rev() {
                tail.push(encode_base(b));
            }
            let init_p = tail.len();
            for &b in r.clip_left_seq.iter().rev() {
                tail.push(encode_base(b));
            }
            if self.extend_side(blocks, false, &tail, init_p) > 0 {
                ext_l = true;
            }
        }
        // Right end: skip if poly(A) tail or insufficient clip.
        if !r.polya_right && r.clip_right_seq.len() >= ENOUGH as usize {
            let mut tail = Vec::with_capacity(r.end_right_seq.len() + r.clip_right_seq.len());
            for &b in &r.end_right_seq {
                tail.push(encode_base(b));
            }
            let init_p = tail.len();
            for &b in &r.clip_right_seq {
                tail.push(encode_base(b));
            }
            if self.extend_side(blocks, true, &tail, init_p) > 0 {
                ext_r = true;
            }
        }
        (ext_l, ext_r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det_genome(len: usize) -> LocusSequence {
        let mut x: u64 = 0xf00dbabe12345678;
        let mut seq = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            seq.push(b"ACGT"[(x & 3) as usize]);
        }
        LocusSequence { start: 0, seq }
    }

    #[test]
    fn rescues_clipped_terminal_exon_with_indel_and_ignores_polya() {
        let g = det_genome(600);
        let mut sup = rustc_hash::FxHashSet::default();
        sup.insert((100, 300));
        sup.insert((400, 500));
        let mut jsup = FxHashMap::default();
        jsup.insert((100, 300), 20);
        jsup.insert((400, 500), 20);
        let rescuer = TailRescuer::new(&g, &jsup, &sup);

        // 1. Read's true spliced mRNA is exon1[300..400) ++ exon2[500..525), with a 1 bp deletion
        //    at 510; aligner overhung 2 bp into the intron (blocks=[(300, 402)]) and clipped the rest.
        let mut end_r = g.seq[390..400].to_vec();
        end_r.extend_from_slice(&g.seq[500..502]);
        let mut clip_r = g.seq[502..510].to_vec();
        clip_r.extend_from_slice(&g.seq[511..525]); // 1 bp deletion at 510
        let read = AlignedRead {
            chrom_id: 0, is_reverse: false, ts: Some('+'), xs: None,
            blocks: vec![(300, 402)], mapq: 60,
            clip_left: 0, clip_right: clip_r.len(), polya_left: false, polya_right: false,
            clip_left_seq: vec![], clip_right_seq: clip_r,
            end_left_seq: vec![], end_right_seq: end_r, intron_flanks: vec![],
        };
        let mut blocks = read.blocks.clone();
        let (el, er) = rescuer.rescue_read(&read, &mut blocks);
        assert!(!el && er, "clipped right terminal exon should be rescued");
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0], (300, 400));
        assert_eq!(blocks[1].0, 500);
        assert!(blocks[1].1 >= 518);

        // 2. Poly(A) tail on right must NEVER drive a false extension even if the next exon starts with A's.
        let mut g_a = g.clone();
        for i in 500..530 { g_a.seq[i] = b'A'; }
        let rescuer_a = TailRescuer::new(&g_a, &jsup, &sup);
        let read_pa = AlignedRead {
            clip_right_seq: vec![b'A'; 20],
            end_right_seq: g_a.seq[388..400].to_vec(),
            polya_right: false, // even if polya flag were missed, Tail::right scores A as 0!
            blocks: vec![(300, 400)],
            ..read
        };
        let mut blocks_pa = read_pa.blocks.clone();
        let (_, er_pa) = rescuer_a.rescue_read(&read_pa, &mut blocks_pa);
        assert!(!er_pa, "poly(A) bases must score 0 and never trigger false tail rescue");
    }
}
