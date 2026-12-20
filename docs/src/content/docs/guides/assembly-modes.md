---
title: Assembly modes and presets
description: Choosing between reference-guided and annotation-free assembly, platform presets, and strand orientation.
---

`isobath assemble` wraps locus construction (`build-loci`) and path-space solving (`solve-loci`) into one command. Every setting controlled by a preset can be overridden individually on the command line.

## Platform presets (`--preset`)

Two primary presets match the two major long-read alignment error profiles while still letting `isobath`'s Bayesian boundary model self-calibrate library completeness automatically from the reads:

| Preset | Intended libraries | Key differences |
|---|---|---|
| `r4-pacbio` | PacBio HiFi, Kinnex, Iso-Seq FLNC | Tighter annotation junction snap (`--annot-snap-tol 2`), 50 bp overhang tolerance, motif-gated junction correction (`ratio 5` non-canonical / `20` canonical), witnessed-chain candidate pool (`observed-chain`) in guided mode. |
| `r4-ont` | ONT R10.4.1 cDNA, ONT SQK-RNA004 direct RNA, legacy ONT cDNA | Wider annotation junction snap (`--annot-snap-tol 10`), 20 bp overhang tolerance, whole-junction correction (`ratio 5`), stronger over-cap column-generation penalty (`16x`). |

Both presets enable:
- **Adaptive Bayesian endpoint placement** (`--end-anchor bayes --bayes-target adaptive`), which measures each library's actual 5' and 3' completeness directly from single-isoform loci—so modern high-completeness ONT R10.4.1 / RNA004 libraries automatically receive high-completeness boundary placement without manual switches.
- **Pairwise consecutive-junction phasing** (`--phase-junction-pairs true`) to prevent chimeric exon combinations.
- **Streaming unannotated locus discovery** (`--discover-novel-loci true`) to assemble intergenic and unannotated multi-exon genes.
- **Sequence-aware metadata** (`--seq-meta true`) for splice-site dinucleotide motifs and downstream genomic A-tract (internal priming) features.
- **Embedded structural prior** (`embedded-r4` in guided mode, `embedded-denovo` in annotation-free mode).

## Reference-guided vs. annotation-free (*de novo*) mode

Supply `--gtf annotation.gtf` for reference-guided discovery, or omit `--gtf` for pure annotation-free (*de novo*) discovery.

When `--gtf` is omitted, `isobath` keeps the exact same path-space generative likelihood and automatically activates four reference-free adaptations:

1. **Single-chain self-calibration:** selects high-depth multi-exon loci dominated by one coherent intron chain (at least 75% of spliced reads) to calibrate the truncation model, background rate, end-confirmation null, and length-stratified end completeness.
2. **Terminal-exon boundary completeness:** guarantees every terminal exon supported by at least two unclipped reads has an admissible boundary, preventing path starvation on compact or shallow genes.
3. **Same-chain end-variant collapsing:** merges duplicate multi-exon end variants sharing an identical intron chain onto the longest well-supported representative while conserving 100% of posterior read mass.
4. **Annotation-free structural prior (`embedded-denovo`):** switches to the 20-feature species-size-invariant, poly(A)-invariant GBDT with no hard probability veto (`p_min = 0`), column-generation path stitching (`--candidates auto`), and a relaxed base penalty (`--lambda 16`).

## Strand orientation (`--library-orientation`)

Spliced reads inherit transcript strand from minimap2's `ts` tag (and poly(A) tail orientation when present). For reads lacking both `ts` and unambiguous poly(A) evidence (such as unspliced mono-exon reads):

- `unstranded` (default): leaves strand unknown and assigns the read only when a single locus overlaps. Appropriate for unstranded cDNA protocols.
- `forward`: takes the read's alignment orientation as transcript strand. Recommended for oriented protocols such as **ONT direct RNA** (aligned with `minimap2 -ax splice -uf`) and oriented PacBio FLNC libraries.

## Candidate pool modes (`--candidates`)

- `observed-chain` (default for guided `r4-pacbio` and `solve-cohort`): seeds each locus with annotated transcripts, observed read splice chains extended along terminal exons, and bounded phased bridges stitching overlapping chains that share at least two consecutive junctions. Matches heuristic assemblers in speed (~40 s on whole human libraries, 16 threads).
- `auto` (default for `r4-ont` and annotation-free *de novo*): enumerates all pairwise-phased source-to-sink paths up to `--path-cap` (20,000) and invokes exact phased dynamic-programming column generation above the cap.
