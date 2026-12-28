---
title: Assembly modes and presets
description: Choosing between reference-guided and annotation-free assembly, platform presets, and strand orientation.
---

`isobath assemble` wraps pre-flight validation, locus construction (`build-loci`), library calibration, and path-space solving (`solve-loci`) into one command. Every setting controlled by a preset can be overridden individually on the command line.

## Platform presets (`-p` / `--preset`)

`--preset` is required on `isobath assemble` so every run starts from a verified, platform-appropriate configuration while still letting `isobath`'s Bayesian boundary model self-calibrate library completeness automatically from the reads:

| Preset | Intended libraries | Key differences |
|---|---|---|
| `pacbio` | PacBio HiFi, Kinnex, Iso-Seq FLNC | 50 bp overhang tolerance, motif-gated junction correction (`ratio 5` non-canonical / `20` canonical), witnessed-chain candidate pool (`observed-chain`) in guided mode, over-cap scale `1x`. |
| `ont` | ONT R10.4.1 cDNA, legacy ONT cDNA | 20 bp overhang tolerance, whole-junction correction (`ratio 5`), full path-space candidate pool (`auto`), over-cap column-generation scale `4x`. |
| `ont-drna` | ONT direct RNA (SQK-RNA004, SQK-RNA002) | Same as `ont`, plus automatically sets `--library-orientation forward` for stranded direct RNA alignments (`spearfish map-spliced --preset ont-drna` or `minimap2 -ax splice -uf`). |

All three presets enable (when an indexed reference genome FASTA is supplied via `-r`/`--genome`, which is required by `isobath assemble` and strongly recommended for `isobath build-loci` for optimal accuracy):
- **Sequence-aware splice-graph calibration** (`--annot-snap-tol 0 --mend-junctions true --splice-cal true --rescue-tails true --novel-terminal-end-fallback true --novel-locus-min-mapq-frac 0.5`): bit-parallel Myers/Hyyrö read-level junction mending and micro-exon rescue, flanking-match / microhomology / sibling-slip splice denoising, poly(A)-neutral banded-DP soft-clipped terminal-exon rescue, and MAPQ-gated unannotated locus discovery (adapted from [WEFT](https://github.com/openevidence/weft), MIT License). Without `-r`/`--genome` in `build-loci`, sequence-dependent realignment, tail rescue, splice-motif calibration, and PAS-gated 3'-end priors are skipped.
- **Adaptive Bayesian endpoint placement** (`--end-anchor bayes --bayes-target adaptive`), which measures each library's actual 5' and 3' completeness directly from single-isoform loci—so modern high-completeness ONT R10.4.1 / RNA004 libraries automatically receive high-completeness boundary placement without manual switches.
- **Pairwise consecutive-junction phasing** (`--phase-junction-pairs true`) to prevent chimeric exon combinations.
- **Streaming unannotated locus discovery** (`--discover-novel-loci true`) to assemble intergenic and unannotated multi-exon genes.
- **Sequence-aware metadata** (`--seq-meta true`) for splice-site dinucleotide motifs and downstream genomic A-tract (internal priming) features.
- **Embedded structural prior** (`embedded-r4` in guided mode, `embedded-denovo` in annotation-free mode).

The default guided penalty (`--lambda 64`) balances high precision and boundary accuracy on real human and mouse transcriptomes. For maximum-sensitivity novel isoform discovery (especially on deep ONT libraries), pass `--lambda 32 --over-cap-lambda-scale 2`.

*(For script backward compatibility, `r4-pacbio`, `r4-ont`, and `drna` are accepted as aliases for `pacbio`, `ont`, and `ont-drna`.)*

## Reference-guided vs. annotation-free (*de novo*) mode

Supply `-g annotation.gtf` (`--gtf`) for reference-guided discovery, or omit `-g` for pure annotation-free (*de novo*) discovery.

When `--gtf` is omitted, `isobath` keeps the exact same path-space generative likelihood and automatically activates four reference-free adaptations:

1. **Single-chain self-calibration:** selects high-depth multi-exon loci dominated by one coherent intron chain (at least 75% of spliced reads) to calibrate the truncation model, background rate, end-confirmation null, and length-stratified end completeness.
2. **Terminal-exon boundary completeness:** guarantees every terminal exon supported by at least two unclipped reads has an admissible boundary, preventing path starvation on compact or shallow genes.
3. **Same-chain end-variant collapsing:** merges duplicate multi-exon end variants sharing an identical intron chain onto the longest well-supported representative while conserving 100% of posterior read mass.
4. **Annotation-free structural prior (`embedded-denovo`):** switches to the 20-feature species-size-invariant, poly(A)-invariant GBDT with no hard probability veto (`p_min = 0`), column-generation path stitching (`--candidates auto`), and a relaxed base penalty (`--lambda 16`).

## Strand orientation (`--library-orientation`)

Spliced reads inherit transcript strand from `ts:A` (minimap2) or `XS:A` (Spearfish, STAR, HISAT2, uLTRA), and from poly(A)/poly(T) soft-clip evidence when present. For reads lacking both splice-strand tags and unambiguous poly(A) evidence (such as unspliced mono-exon reads, especially in poly(A)-trimmed FLNC/Kinnex libraries):

- `unstranded` (default for `pacbio` and `ont`): leaves strand unknown and assigns the read only when a single locus overlaps. Appropriate for unstranded cDNA protocols.
- `forward` (default for `ont-drna`): takes the read's alignment orientation as transcript strand. Recommended for oriented protocols such as **ONT direct RNA** (`spearfish map-spliced --preset ont-drna` or `minimap2 -ax splice -uf`) and poly(A)-trimmed oriented **PacBio FLNC / Kinnex** libraries.

## Candidate pool modes (`--candidates`)

- `observed-chain` (default for guided `pacbio` and `solve-cohort`): seeds each locus with annotated transcripts, observed read splice chains extended along terminal exons, and bounded phased bridges stitching overlapping chains that share at least two consecutive junctions. Matches heuristic assemblers in speed (~40 s on whole human libraries, 16 threads).
- `auto` (default for `ont`, `ont-drna`, and annotation-free *de novo*): enumerates all pairwise-phased source-to-sink paths up to `--path-cap` (20,000) and invokes exact phased dynamic-programming column generation above the cap.
