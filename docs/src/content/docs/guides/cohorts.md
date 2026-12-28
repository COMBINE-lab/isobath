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
isobath build-loci -b kinnex_rep1.bam -g annotation.gtf -r genome.fa -p pacbio   -o loci/kinnex_rep1.loci.jsonl.gz -t 16
isobath build-loci -b kinnex_rep2.bam -g annotation.gtf -r genome.fa -p pacbio   -o loci/kinnex_rep2.loci.jsonl.gz -t 16
isobath build-loci -b ont_drna.bam    -g annotation.gtf -r genome.fa -p ont-drna -o loci/ont_drna.loci.jsonl.gz    -t 16
```

:::tip
You can also reuse the `assembly.loci.jsonl.gz` files already written by `isobath assemble` as direct inputs to `isobath solve-cohort`.
:::

### Step 2: Solve the cohort jointly

Pass the built loci directly via `-l`/`--loci` (comma-separated or repeated), or pass a 2-column tab-separated sample sheet (`name<TAB>loci_path`) via `-s`/`--samples`:

```sh
isobath solve-cohort \
  -l loci/kinnex_rep1.loci.jsonl.gz,loci/kinnex_rep2.loci.jsonl.gz,loci/ont_drna.loci.jsonl.gz \
  -n kinnex_r1,kinnex_r2,ont_drna \
  -o cohort_out/uhrr_3plat \
  -t 16

# Or using a 2-column sample sheet (name<TAB>loci_path):
isobath solve-cohort -s samples.tsv -o cohort_out/uhrr_3plat -t 16
```

For high-depth or noisy multi-platform cohorts where higher discovery stringency is desired, you can raise `--lambda` (for example `--lambda 256` instead of the default `64`).

### Optional affinity-gated replicate coupling

By default (`--replicate-coupling 0`), every sample's abundance simplex is fitted completely independently via MLE to guarantee zero shrinkage bias across tissues or conditions. For cohorts containing biological replicates (or matched cross-platform libraries of the same RNA), pass `--replicate-coupling 5.0` to apply Dirichlet-MAP EM shrinkage strictly between sample pairs whose junction-expression correlation (`r_jxn`) and within-locus relative junction-proportion correlation (`r_psi`) **both** exceed `0.85`. Distinct tissues or conditions with differential transcript usage (`r_psi <= 0.85`) automatically receive strictly zero coupling (adapted from [Confluence](https://github.com/allthingsgenome/confluence), MIT License).

## Cohort outputs

`solve-cohort` writes a unified cohort annotation and matched per-sample matrices (see [Output files](/isobath/reference/output/) for full schemas):

- `{prefix}.gtf` — full reported cohort catalog (identified transcripts plus ambiguity-family representatives).
- `{prefix}.id.gtf` — strictly individually identified transcripts only.
- `{prefix}.counts_matrix.tsv` — representative-level estimated read counts (`transcript x sample`).
- `{prefix}.member_counts_matrix.tsv` — member-level posterior read counts across all active family members (`transcript x sample`).
- `{prefix}.theta_matrix.tsv` — per-sample within-locus relative abundances (`transcript x sample`).
- `{prefix}.cohort_identify.tsv` — per-transcript pooled LRT, sample support breakdown, and tier classification.
- `{prefix}.calibration.tsv` — per-sample calibrated truncation, background, and completeness parameters.
