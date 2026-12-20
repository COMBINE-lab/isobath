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
