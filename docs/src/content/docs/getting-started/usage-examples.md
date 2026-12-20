---
title: Usage examples
description: Common reference-guided, annotation-free, cohort, and self-training workflows for isobath.
---

This page collects ready-to-run commands for the most common `isobath` workflows. For full details on presets and flags, see [Assembly modes and presets](/isobath/guides/assembly-modes/) and [Command-line options](/isobath/reference/command-line/).

## 1. Reference-guided assembly (single sample)

`isobath assemble` runs locus construction (`build-loci`) and path-space solving (`solve-loci`) inside a single crash-safe transaction.

### PacBio HiFi / Kinnex

```sh
isobath --threads 16 assemble \
  --bam reads.pacbio.bam \
  --gtf annotation.gtf \
  --genome genome.fa \
  --preset r4-pacbio \
  --out-dir out_pacbio
```

### Oxford Nanopore cDNA (R10.4.1 or legacy)

```sh
isobath --threads 16 assemble \
  --bam reads.ont_cdna.bam \
  --gtf annotation.gtf \
  --genome genome.fa \
  --preset r4-ont \
  --out-dir out_ont_cdna
```

### Oxford Nanopore direct RNA (SQK-RNA004 / SQK-RNA002)

For stranded direct RNA libraries aligned with `minimap2 -ax splice -uf`, pass `--library-orientation forward` so unspliced and untagged reads inherit alignment strand orientation:

```sh
isobath --threads 16 assemble \
  --bam reads.ont_drna.bam \
  --gtf annotation.gtf \
  --genome genome.fa \
  --preset r4-ont \
  --library-orientation forward \
  --out-dir out_ont_drna
```

## 2. Pure annotation-free (*de novo*) discovery

Omit `--gtf` to run pure *de novo* assembly. `isobath` automatically activates single-chain self-calibration, terminal-exon boundary completeness, same-chain end-variant collapsing, and the 20-feature annotation-free structural prior (`embedded-denovo`):

```sh
isobath --threads 16 assemble \
  --bam reads.bam \
  --genome genome.fa \
  --preset r4-ont \
  --out-dir out_denovo
```

## 3. Sample-adaptive prior training (`--novel-prior self`)

When working on a non-human organism or a novel sequencing chemistry with a reference GTF, you can adapt all 36 structural-prior features directly to your library in pure Rust (zero external training data):

```sh
isobath --threads 16 assemble \
  --bam mouse.drna.bam \
  --gtf gencode.vM39.gtf \
  --genome GRCm39.fa \
  --preset r4-ont \
  --library-orientation forward \
  --novel-prior self \
  --out-dir out_mouse_self
```

To train a reusable prior JSON once and share it across replicates or a cohort, use `isobath train-prior`:

```sh
isobath --threads 16 train-prior \
  --bam mouse.drna.bam \
  --gtf gencode.vM39.gtf \
  --genome GRCm39.fa \
  --preset r4-ont \
  --library-orientation forward \
  --out mouse_drna_prior.json

isobath --threads 16 assemble \
  --bam mouse.drna_rep2.bam \
  --gtf gencode.vM39.gtf \
  --genome GRCm39.fa \
  --preset r4-ont \
  --library-orientation forward \
  --novel-prior mouse_drna_prior.json \
  --out-dir out_mouse_rep2
```

## 4. Multi-sample and cross-platform cohorts

Build each sample's compressed locus graph once (preserving per-sample chemistry tolerances), then solve all samples jointly with `isobath solve-cohort`:

```sh
# Step 1: Build per-sample locus graphs
isobath --threads 16 build-loci \
  --bam sample_pb.bam --gtf annotation.gtf --genome genome.fa \
  --end-anchor bayes --seq-meta true --discover-novel-loci true \
  --annot-snap-tol 2 --end-overhang-tol 50 \
  --junction-correction-tol 10 --junction-correction-ratio 5.0 \
  --junction-correction-motif-gated true --junction-correction-canonical-ratio 20 \
  --out pb.loci.jsonl.gz --stats pb.stats.tsv

isobath --threads 16 build-loci \
  --bam sample_ont.bam --gtf annotation.gtf --genome genome.fa \
  --end-anchor bayes --seq-meta true --discover-novel-loci true \
  --annot-snap-tol 10 --end-overhang-tol 20 \
  --junction-correction-tol 10 --junction-correction-ratio 5.0 \
  --out ont.loci.jsonl.gz --stats ont.stats.tsv

# Step 2: Solve jointly across replicates or mixed platforms
isobath --threads 16 solve-cohort \
  --loci pb.loci.jsonl.gz,ont.loci.jsonl.gz \
  --names pacbio,ont \
  --out cohort_out/cohort
```

## 5. Conditional 95% profile-likelihood intervals

Pass `--intervals true` to `assemble` or `solve-loci` to compute certified conditional 95% profile-likelihood intervals (`theta_lo`, `theta_hi`) for every individually identified transcript and reported ambiguity family:

```sh
isobath --threads 16 assemble \
  --bam reads.bam \
  --gtf annotation.gtf \
  --genome genome.fa \
  --preset r4-pacbio \
  --intervals true \
  --out-dir out_intervals
```
