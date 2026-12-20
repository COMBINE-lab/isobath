---
title: Quantification and Oarfish
description: Representative vs. member-level abundances in isobath, and when to pair isobath's catalog with Oarfish.
---

Because `isobath` performs isoform discovery and abundance estimation inside the same path-space mixture model, every run directly outputs transcript-level read counts and within-locus relative abundances alongside the discovered GTF.

## Representative vs. member-level counts

`isobath` emits two complementary abundance views:

- **Representative counts** (`assembly.lambda64.g0.counts.tsv`, or `{prefix}.counts_matrix.tsv` in cohort mode): aggregates posterior read mass onto individually identified transcripts and one representative transcript per ambiguity family. Best when you want a non-redundant transcript catalog with clean one-to-one mapping to `{prefix}.gtf`.
- **Member-level posterior counts** (`assembly.abundance.tsv` / `{prefix}.member_counts_matrix.tsv`): retains fractional posterior read assignments across every active member of each ambiguity family (`-fam.gtf`). Slightly lowers quantification error on closely related isoforms that share partial reads.

## Native `isobath` quantification vs. post-hoc `oarfish`

[`oarfish`](https://combine-lab.github.io/oarfish/) is a dedicated long-read transcript quantifier from the COMBINE lab that models non-parametric gene-body coverage profiles (`--model-coverage`) and generates inferential bootstrap replicates (`--num-bootstraps`) for downstream differential transcript expression (DTE) tools such as Swish or fishpond.

The two tools play complementary roles:

| Scenario | Recommended workflow | Why |
|---|---|---|
| Noisy or truncated ONT reads; single-pass discovery + quantification; equimolar spike-in stability | **Native `isobath` abundances** | Coupling truncation-aware abundance estimation directly to path-space support selection produces lower error on noisy long reads than re-quantifying any competing assembler's catalog externally, and avoids structural omission errors that no downstream quantifier can repair. |
| High-accuracy or small-panel libraries with strong non-parametric body-coverage bias, or DTE workflows needing bootstrap replicates | **`isobath` discovery → `oarfish --model-coverage`** | Preserves `isobath`'s clean discovered transcript catalog while adding Oarfish's non-parametric coverage-bias model and inferential bootstrap replicates. |

### Optional post-hoc `oarfish` recipe

If you want to re-quantify `isobath`'s discovered catalog with `oarfish` (for example to generate 100 bootstrap replicates for DTE):

```sh
# 1. Discover transcripts with isobath
isobath --threads 16 assemble \
  --bam reads.bam \
  --gtf annotation.gtf \
  --genome genome.fa \
  --preset r4-pacbio \
  --out-dir isobath_out

# 2. Quantify the discovered GTF with oarfish genome-alignment mode + coverage model + bootstraps
oarfish \
  --alignments reads.bam \
  --annotated isobath_out/assembly.lambda64.g0-fam.gtf \
  --model-coverage \
  --num-bootstraps 100 \
  --threads 16 \
  --output oarfish_quant
```
