---
title: Path-space model and boundaries
description: How isobath jointly models splice-graph paths, 2D truncation geometry, Bayesian endpoint placement, and ambiguity families.
---

`isobath` replaces the conventional two-stage pipeline (heuristic candidate construction followed by fixed-catalog EM) with one generative model over the combinatorial path space of each locus splice graph.

## 1. Splice-graph path-space mixture

At each genomic locus, aligned reads (and optional reference transcripts) define a directed acyclic splice graph whose vertices are non-overlapping exonic segments and whose edges are splice junctions or adjacent exonic continuations. A transcript is a valid source-to-sink path `p` through this graph.

Because complex human loci can admit millions of source-to-sink paths, `isobath` never needs to enumerate the full path space. Instead, it maintains a sparse active support `S` and alternates three steps:

1. **Concave mixture fitting:** holds `S` fixed and maximizes the read-level log-likelihood over the abundance simplex using safeguarded pairwise mass-transfer and projected-Newton updates, certifying global optimality via the Frank–Wolfe duality gap.
2. **Exact phased DP pricing:** computes residual read weights and runs a forward dynamic program over the product of the splice graph, an Aho–Corasick automaton tracking observed read chains, and the previous splice junction (enforcing pairwise consecutive-junction phasing) to find the exact steepest-ascent unenumerated path.
3. **Penalized support selection:** removes candidates whose log-likelihood contribution fails to clear a BIC-scaled sparsity penalty shifted by the calibrated structural prior.

## 2. Two-dimensional truncation geometry and endpoint jitter

Comparing reads only by splice-junction containment cannot tell whether a cluster of short reads comes from 5' truncation of a long transcript or from a genuinely expressed shorter isoform.

`isobath` models the two-dimensional physical start and end coordinates of every read in 20-bp endpoint cells along its candidate path. Each candidate path `p` induces an upper-left truncation triangle bounded by its 5' TSS, 3' TES, and the `start = end` diagonal, with an intact-end point mass plus an exponential truncation tail on each side, combined with poly(A) tail likelihood and a symmetric 1-cell endpoint jitter channel (`--cell-jitter-alpha 0.4`).

- Staggered 5'-truncated reads from one long transcript lie smoothly along the upper boundary of that transcript's triangle and are explained by one component.
- Reads from a genuinely shorter isoform create a sharp excess density peak at the internal TSS that requires a second mixture component.

All truncation, poly(A), and background-noise parameters are calibrated directly from each library's single-isoform loci.

## 3. Self-calibrating Bayesian endpoint placement

Static endpoint rules fail in opposite regimes: always snapping to annotated coordinates misses genuine cell-type-specific TSS/TES shifts, whereas always trusting read ends fragments heavily truncated Nanopore transcripts.

`isobath` estimates the empirical length-stratified probability `p_hat(s, L)` that a read overlapping a terminal exon reaches within 50 bp of the annotated terminus on single-isoform loci. When `n` reads on a known intron chain fall short of the annotated boundary, `isobath` evaluates exact posterior odds against the reference anchor:

```text
odds(annotation misplaced | n) = (pi / (1 - pi)) * (1 - p_hat(s, L))^(-n)
```

with prior `pi = 0.25`. On high-completeness PacBio HiFi or ONT R10.4.1 / RNA004 libraries (`p_hat ~ 0.80-0.90`), a handful of shifted reads decisively favors the read-supported peak; on heavily truncated libraries (`p_hat ~ 0.15`), reference anchors are retained unless a concentrated read pileup overcomes the truncation rate.

On single-isoform annotated loci with shifted UTRs, **singleton end-profile rescue** evaluates a BIC-penalized profile likelihood across adjacent terminal-exon segments while keeping the intron chain fixed, preventing authentic APA or TSS shifts from scoring below background.

## 4. Ambiguity families and profile-likelihood intervals

After support selection, `isobath` tests every candidate by a conservative removal likelihood-ratio test (LRT):

- **Individually identified (`-id`):** candidates whose removal LRT clears the BIC threshold and that carry at least one uniquely compatible read.
- **Ambiguity families (`-rep`, `-fam`):** non-identifiable candidates that share substantial posterior read mass (for example, isoforms differing only upstream of truncated 5' ends) are grouped explicitly into an ambiguity family alongside a highest-ranked representative transcript.
- **Conditional profile-likelihood intervals (`--intervals true`):** computes certified 95% profile-likelihood bounds (`theta_lo`, `theta_hi`, `delta = 1.92`) for every individually identified transcript and every reported ambiguity family.

## 5. Sequence-aware splice-graph hygiene and provenance

Before fitting the path-space mixture, modern `isobath` presets (`pacbio`, `ont`, `ont-drna`) apply five sequence-aware calibration and filtering stages when an indexed reference genome FASTA (`-r`/`--genome`) is supplied. Always provide `-r`/`--genome` (required by `isobath assemble` and strongly recommended for `isobath build-loci`) for optimal accuracy: omitting the FASTA disables local read-level realignment, micro-exon and tail rescue, splice-motif calibration, and PAS-gated 3'-end priors. These stages suppress alignment jitter, repeat-mediated deletions, soft-clipped terminal exons, internal oligo-dT priming, and paralog multi-mapper echoes while preserving true near-annotated alternative splice sites (such as NAGNAG motifs):

1. **Bit-parallel read-level junction mending and micro-exon rescue (`--mend-junctions`):** realigns read introns within 32 bp of annotated introns and rescues skipped micro-exons (`<=32 bp`) using 128-bit Myers (1999) / Hyyrö (2003) edit distance, replacing blind 10 bp annotation snapping (`--annot-snap-tol 0`).
2. **Splice-junction calibration (`--splice-cal`):** scores flanking exact-match quality, direct-repeat microhomology across junction ends, and nearest-stronger-sibling slip reassignment within 128 bp, protecting clean canonical junctions from `min_junction_frac` starvation in deep loci while applying a 50 bp local flanking fractional-depth (`>=1.5%`) and antisense `CT-AC` strand-flip guard alongside gene-level `foreign` motif relaxation for synthetic/viral loci.
3. **Soft-clipped terminal-exon rescue (`--rescue-tails`):** extends soft-clipped read ends across supported introns via banded DP with poly(A)/poly(T)-neutral scoring, marking rescued coordinates so they never seed false internal end clusters.
4. **MAPQ-gated novel-locus filtering (`--novel-locus-min-mapq-frac 0.5`):** requires guided unannotated loci to carry at least 50% `MAPQ > 0` reads and sufficient uniquely mapped spliced reads.
5. **Upstream-PAS-gated internal-priming prior (`--pas-priors`):** penalizes unannotated 3'-end candidates carrying a downstream `[0, +25]` bp genomic A-tract (`>=6 A` in 8 bp or `>=12 A` in 18 bp) only when no canonical upstream `[-40, -10]` bp PAS hexamer (`AATAAA`, `ATTAAA`, or 11 canonical variants) is present.

*Attribution:* Stages 1–4 and gene-level `foreign` motif relaxation are adapted from **[WEFT](https://github.com/openevidence/weft)** (Alexander Tarashansky, OpenEvidence; MIT License; `mend.hpp`, `likeness.hpp`, `slips.hpp`, `tails.hpp`, and `doubt`), with the bit-parallel edit-distance kernel following Myers (1999, *J. ACM* 46(3):395–415) and Hyyrö (2003, *Nordic J. Comput.* 10(1):29–39). The 50 bp local flanking fractional-depth / antisense `CT-AC` guard and upstream-PAS-gated internal-priming prior are adapted from **[Confluence](https://github.com/allthingsgenome/confluence)** (Carlos Guzman; MIT License; `filters.rs` and `FastaPriors`), grounded in Beaudoing et al. (2000, *Genome Res.* 10:1001–1010) and Tian et al. (2005, *Nucleic Acids Res.* 33:201–212).
