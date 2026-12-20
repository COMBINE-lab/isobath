---
title: Multi-sample cohorts
description: Joint transcript discovery and per-sample quantification across replicates, tissues, and mixed sequencing platforms with solve-cohort.
---

Multi-sample long-read studies normally force a trade-off between two heuristic strategies:

- ***Call & Join* (independent assembly + GTF merge):** preserves per-sample specificity, but misses low-abundance shared isoforms that fall below threshold in each individual sample, and post-hoc GTF merging (such as `stringtie --merge`) often degrades transcript boundaries.
- ***Join & Call* (pooling raw BAM reads before assembly):** boosts discovery sensitivity, but forces all samples into one averaged expression profile and mixes incompatible truncation and error models across platforms.

## Exact cross-sample likelihood decomposition

`isobath solve-cohort` eliminates that trade-off by keeping each sample's calibrated truncation model, background noise rate, end completeness, and abundance simplex completely independent while pooling structural and boundary evidence over a shared union splice graph:

```text
max_{theta^(1), ..., theta^(K)}  sum_{k=1..K} L_k(S; theta^(k))
  = sum_{k=1..K}  max_{theta^(k) in Delta(S)} L_k(S; theta^(k))
```

This yields three practical benefits:
1. **No cross-sample shrinkage bias:** each sample `k` fits its own unconstrained abundance vector `theta^(k)`, preserving condition- or tissue-specific differential transcript usage.
2. **Heterogeneous platform compatibility:** PacBio HiFi/Kinnex, ONT R10.4.1 cDNA, and ONT direct RNA libraries can be combined in the same cohort without conflating their truncation profiles.
3. **Pooled structural & boundary power:** support selection, removal-LRT identification, and Bayesian 5'/3' endpoint odds pool log-likelihood evidence cleanly across all `K` samples (with a small degrees-of-freedom penalty `--sample-df-penalty 0.5` nats per additional compatible sample).

## Workflow

### Step 1: Build per-sample loci once

Run `isobath build-loci` independently on each sample using that sample's appropriate alignment tolerances and strand orientation:

```sh
# Example: 2 PacBio Kinnex replicates + 1 ONT direct RNA sample
isobath --threads 16 build-loci \
  --bam kinnex_rep1.bam --gtf annotation.gtf --genome genome.fa \
  --end-anchor bayes --seq-meta true --discover-novel-loci true \
  --annot-snap-tol 2 --end-overhang-tol 50 \
  --junction-correction-tol 10 --junction-correction-ratio 5.0 \
  --junction-correction-motif-gated true --junction-correction-canonical-ratio 20 \
  --out loci/kinnex_rep1.loci.jsonl.gz --stats loci/kinnex_rep1.stats.tsv

isobath --threads 16 build-loci \
  --bam kinnex_rep2.bam --gtf annotation.gtf --genome genome.fa \
  --end-anchor bayes --seq-meta true --discover-novel-loci true \
  --annot-snap-tol 2 --end-overhang-tol 50 \
  --junction-correction-tol 10 --junction-correction-ratio 5.0 \
  --junction-correction-motif-gated true --junction-correction-canonical-ratio 20 \
  --out loci/kinnex_rep2.loci.jsonl.gz --stats loci/kinnex_rep2.stats.tsv

isobath --threads 16 build-loci \
  --bam ont_drna.bam --gtf annotation.gtf --genome genome.fa \
  --library-orientation forward \
  --end-anchor bayes --seq-meta true --discover-novel-loci true \
  --annot-snap-tol 10 --end-overhang-tol 20 \
  --junction-correction-tol 10 --junction-correction-ratio 5.0 \
  --out loci/ont_drna.loci.jsonl.gz --stats loci/ont_drna.stats.tsv
```

:::tip
You can also reuse the `assembly.loci.jsonl.gz` files already written by `isobath assemble --preset r4-pacbio` or `--preset r4-ont` as direct inputs to `isobath solve-cohort`.
:::

### Step 2: Solve the cohort jointly

```sh
isobath --threads 16 solve-cohort \
  --loci loci/kinnex_rep1.loci.jsonl.gz,loci/kinnex_rep2.loci.jsonl.gz,loci/ont_drna.loci.jsonl.gz \
  --names kinnex_r1,kinnex_r2,ont_drna \
  --out cohort_out/uhrr_3plat
```

For high-depth or noisy multi-platform cohorts where higher discovery stringency is desired, you can raise `--lambda` (for example `--lambda 256` instead of the default `64`).

## Cohort outputs

`solve-cohort` writes a unified cohort annotation and matched per-sample matrices (see [Output files](/isobath/reference/output/) for full schemas):

- `{prefix}.gtf` — full reported cohort catalog (identified transcripts plus ambiguity-family representatives).
- `{prefix}.id.gtf` — strictly individually identified transcripts only.
- `{prefix}.counts_matrix.tsv` — representative-level estimated read counts (`transcript x sample`).
- `{prefix}.member_counts_matrix.tsv` — member-level posterior read counts across all active family members (`transcript x sample`).
- `{prefix}.theta_matrix.tsv` — per-sample within-locus relative abundances (`transcript x sample`).
- `{prefix}.cohort_identify.tsv` — per-transcript pooled LRT, sample support breakdown, and tier classification.
- `{prefix}.calibration.tsv` — per-sample calibrated truncation, background, and completeness parameters.
