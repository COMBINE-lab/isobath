//! Slide-equivalent intron normalization (plan W2a).
//!
//! A splice junction can be aligned at several genome positions when the exon/intron boundary sits
//! inside a short direct repeat. For an intron `[d, a)` (half-open, `d` the first intronic base,
//! `a` the first post-intron base), shifting it by `k` gives a genomically distinct placement that
//! produces the *identical read sequence* when the shifted bases match:
//!   * shift right by `k > 0` is valid iff `genome[d+i] == genome[a+i]` for all `0 <= i < k`;
//!   * shift left by `k < 0` is valid iff `genome[d-1-i] == genome[a-1-i]` for all `0 <= i < -k`.
//!
//! Such shifts are not distinct splice events. If an annotated intron lies within the slide range of
//! a raw read intron, we adopt the annotated coordinates before any independent site snapping, so
//! that the aligner's arbitrary placement does not masquerade as a novel junction.

/// Inclusive shift range `[kmin, kmax]` (`kmin <= 0 <= kmax`) over which `(d + k, a + k)` is
/// slide-equivalent to the intron `(d, a)`. `base(i)` yields the uppercase genome base at absolute
/// coordinate `i`, or `None` outside the available region (which stops the scan conservatively).
pub fn slide_range(d: i64, a: i64, base: impl Fn(i64) -> Option<u8>) -> (i64, i64) {
    let eq = |x: i64, y: i64| match (base(x), base(y)) {
        (Some(p), Some(q)) => p.eq_ignore_ascii_case(&q),
        _ => false,
    };
    let mut right = 0i64;
    while eq(d + right, a + right) {
        right += 1;
    }
    let mut left = 0i64;
    while eq(d - 1 - left, a - 1 - left) {
        left += 1;
    }
    (-left, right)
}

/// If some annotated intron is a slide-equivalent placement of the raw intron `(d, a)`, return it.
/// `annotated` is the locus's annotated introns. Among slide-equivalent annotated introns the one
/// with the smallest shift magnitude is chosen (ties to the smaller genomic coordinate), so the
/// result is deterministic. Returns `None` when no annotated intron lies in the slide range.
pub fn snap_intron_to_annotation(
    d: i64,
    a: i64,
    annotated: &[(i64, i64)],
    base: impl Fn(i64) -> Option<u8>,
) -> Option<(i64, i64)> {
    if annotated.is_empty() {
        return None;
    }
    let (kmin, kmax) = slide_range(d, a, &base);
    let mut best: Option<(i64, i64, i64)> = None; // (abs(k), donor, acceptor)
    for &(ad, aa) in annotated {
        let k = ad - d;
        if aa - a != k || k < kmin || k > kmax {
            continue;
        }
        let key = (k.abs(), ad, aa);
        if best.map(|b| key < b).unwrap_or(true) {
            best = Some(key);
        }
    }
    best.map(|(_, ad, aa)| (ad, aa))
}

/// Slide-normalize one read's exon blocks toward annotated introns. Returns the rewritten blocks
/// when at least one internal junction moved, else `None` (the caller keeps the original read). A
/// move is applied only when it keeps every exon block non-empty.
pub fn normalize_blocks(
    blocks: &[(i64, i64)],
    annotated: &[(i64, i64)],
    base: impl Fn(i64) -> Option<u8> + Copy,
) -> Option<Vec<(i64, i64)>> {
    if blocks.len() < 2 {
        return None;
    }
    let mut out = blocks.to_vec();
    let mut changed = false;
    for k in 0..out.len() - 1 {
        let (d, a) = (out[k].1, out[k + 1].0);
        if let Some((nd, na)) = snap_intron_to_annotation(d, a, annotated, base) {
            if (nd, na) != (d, a) && nd > out[k].0 && na < out[k + 1].1 {
                out[k].1 = nd;
                out[k + 1].0 = na;
                changed = true;
            }
        }
    }
    changed.then_some(out)
}

/// W2c: merge exon blocks separated by an intron shorter than `min_intron` bp. Such an intron is
/// below the spliced aligner's effective floor (minimap2 ~30 bp), so reads span it as one exon; for
/// graph construction and read compatibility the flanking exons are treated as one. The original
/// coordinates are kept elsewhere and emitted verbatim on output. `exons` must be sorted, half-open.
pub fn collapse_short_introns(exons: &[(i64, i64)], min_intron: i64) -> Vec<(i64, i64)> {
    let mut out: Vec<(i64, i64)> = Vec::with_capacity(exons.len());
    for &(s, e) in exons {
        if let Some(last) = out.last_mut() {
            if s - last.1 < min_intron {
                if e > last.1 {
                    last.1 = e;
                }
                continue;
            }
        }
        out.push((s, e));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collapse_removes_only_short_introns() {
        // 098-like: exon | 2 bp intron | 3 bp exon | long intron | exon. The 2 bp intron collapses,
        // merging the first two exons; the long intron is preserved.
        let exons = [(133205317, 133205409), (133205411, 133205414), (133205916, 133205940)];
        assert_eq!(
            collapse_short_introns(&exons, 30),
            vec![(133205317, 133205414), (133205916, 133205940)],
            "the 2 bp intron collapses into one exon; the long intron stays"
        );
        // With min_intron 0 nothing collapses; a genuine short intron above the floor is kept.
        assert_eq!(collapse_short_introns(&exons, 0), exons.to_vec());
        assert_eq!(collapse_short_introns(&[(0, 100), (140, 200)], 30), vec![(0, 100), (140, 200)]);
    }

    // Small in-memory genome: base(i) returns the byte at absolute coordinate i.
    fn genome(seq: &'static [u8], origin: i64) -> impl Fn(i64) -> Option<u8> + Copy {
        move |i: i64| {
            let j = i - origin;
            if j < 0 || j as usize >= seq.len() {
                None
            } else {
                Some(seq[j as usize])
            }
        }
    }

    // Genome with a period-3 "ACG" filler (so base(i) != base(i+20) everywhere, no accidental slide),
    // overlaid with the 8-mer "ATGACACT" at [10,18) and [30,38) to create an exact 8 bp slide window.
    fn repeat_genome() -> &'static [u8] {
        let mut seq: Vec<u8> = (0..60u8).map(|i| b"ACG"[(i % 3) as usize]).collect();
        for (off, b) in b"ATGACACT".iter().enumerate() {
            seq[10 + off] = *b;
            seq[30 + off] = *b;
        }
        Box::leak(seq.into_boxed_slice())
    }

    #[test]
    fn slide_range_spans_a_direct_repeat_at_both_boundaries() {
        // Layout (origin 0): left exon .... | intron starting at d=10 | .... acceptor a=30.
        let (kmin, kmax) = slide_range(10, 30, genome(repeat_genome(), 0));
        assert_eq!(kmax, 8, "8-base repeat allows an 8 bp rightward slide, and the filler stops it there");
        assert_eq!(kmin, 0, "no matching bases before the boundaries, so no leftward slide");
    }

    #[test]
    fn raw_intron_snaps_to_slide_equivalent_annotated_intron() {
        // 064-like: reads place the intron 8 bp to the right of the annotation because of the
        // repeat. The annotated intron (10, 30) is within the slide range of the raw intron (18, 38).
        let seq = repeat_genome();
        let annotated = [(10i64, 30i64)];
        // A read whose blocks are [0,18),[38,60): raw intron (18,38), a +8 shift of the annotation.
        let snapped = normalize_blocks(&[(0, 18), (38, 60)], &annotated, genome(seq, 0));
        assert_eq!(snapped, Some(vec![(0, 10), (30, 60)]), "raw intron adopts the annotated placement");
        // The annotated read itself is unchanged (returns None).
        assert_eq!(normalize_blocks(&[(0, 10), (30, 60)], &annotated, genome(seq, 0)), None);
    }

    #[test]
    fn non_slide_equivalent_offset_is_not_snapped() {
        // 053-like: the raw acceptor is 2 bp from the annotation but there is no repeat, so the two
        // placements are genuinely different splice sites. Slide normalization must leave it alone.
        let seq: &'static [u8] = Box::leak(vec![
            // fill with a non-repetitive pattern so no accidental slide is possible
            b'A', b'C', b'G', b'T', b'A', b'C', b'G', b'T', b'A', b'C',
            b'G', b'T', b'A', b'C', b'G', b'T', b'A', b'C', b'G', b'T',
            b'C', b'A', b'T', b'G', b'C', b'A', b'T', b'G', b'C', b'A',
            b'T', b'G', b'C', b'A', b'T', b'G', b'C', b'A', b'T', b'G',
        ].into_boxed_slice());
        let annotated = [(10i64, 30i64)];
        // raw intron (10, 32): acceptor 2 bp away, donor equal. No slide equivalence.
        assert_eq!(snap_intron_to_annotation(10, 32, &annotated, genome(seq, 0)), None);
        assert_eq!(normalize_blocks(&[(0, 10), (32, 40)], &annotated, genome(seq, 0)), None);
    }
}
