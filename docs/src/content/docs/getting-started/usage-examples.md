---
title: Usage examples
description: Common reference-guided, annotation-free, cohort, and self-training workflows for isobath.
---

This page collects ready-to-run commands for the most common `isobath` workflows. For full details on presets and flags, see [Assembly modes and presets](/isobath/guides/assembly-modes/) and [Command-line options](/isobath/reference/command-line/).

:::tip[Always supply an indexed reference FASTA (`-r` / `--genome`)]
For optimal accuracy, always pass your reference genome FASTA (with a `.fai` index alongside it). `isobath assemble` requires `-r`, and you should also pass `-r` whenever calling `isobath build-loci` directly (for example in multi-sample cohorts): the genome sequence enables local read-level splice realignment, micro-exon and clipped terminal-exon rescue, splice-motif calibration, and 3'-end internal-priming filtering.
:::

## 0. Fast alignment with Spearfish (optional)

`isobath` accepts coordinate-sorted BAMs from any spliced long-read aligner supporting `XS:A` ([`spearfish`](https://combine-lab.github.io/spearfish/) `>= 0.5.0`, recommended `>= 0.5.1` for dual `XS:A` + `ts:A` tags; STAR; HISAT2; uLTRA) or `ts:A` (`minimap2`). Using `spearfish map-spliced` in its default `--base-level blocks` mode yields virtually identical `isobath` assemblies to `minimap2` (and identical output to `--base-level affine`) while running ~17–30× faster at alignment (see [Aligning with Spearfish](/isobath/guides/spearfish-alignment/) for full details):

```sh
# Index genome once:
spearfish index --genome genome.fa -o genome.sfg

# ONT cDNA
spearfish map-spliced -t 16 --preset ont-cdna --no-unmapped --bam - genome.sfg reads.fq.gz \
  | samtools sort -@ 8 -o reads.sorted.bam -
isobath assemble -b reads.sorted.bam -g annotation.gtf -r genome.fa -p ont -o out_ont -t 16

# ONT direct RNA
spearfish map-spliced -t 16 --preset ont-drna --no-unmapped --bam - genome.sfg reads.fq.gz \
  | samtools sort -@ 8 -o reads.sorted.bam -
isobath assemble -b reads.sorted.bam -g annotation.gtf -r genome.fa -p ont-drna -o out_drna -t 16

# PacBio HiFi / Kinnex (add --library-orientation forward for poly(A)-trimmed FLNC libraries)
spearfish map-spliced -t 16 --preset hifi --no-unmapped --bam - genome.sfg reads.fq.gz \
  | samtools sort -@ 8 -o reads.sorted.bam -
isobath assemble -b reads.sorted.bam -g annotation.gtf -r genome.fa -p pacbio -o out_pb -t 16
```

## 1. Reference-guided assembly (single sample)

`isobath assemble` runs fast pre-flight input checks, locus construction (`build-loci`), library calibration, and path-space solving (`solve-loci`) inside a single crash-safe transaction.

### PacBio HiFi / Kinnex

```sh
isobath assemble \
  -b reads.pacbio.bam \
  -g annotation.gtf \
  -r genome.fa \
  -p pacbio \
  -o out_pacbio \
  -t 16
```

### Oxford Nanopore cDNA (R10.4.1 or legacy)

```sh
isobath assemble \
  -b reads.ont_cdna.bam \
  -g annotation.gtf \
  -r genome.fa \
  -p ont \
  -o out_ont_cdna \
  -t 16
```

### Oxford Nanopore direct RNA (SQK-RNA004 / SQK-RNA002)

Use `-p ont-drna` for stranded direct RNA libraries (aligned with `minimap2 -ax splice -uf`), which automatically enables `--library-orientation forward` so unspliced and untagged reads inherit alignment strand orientation:

```sh
isobath assemble \
  -b reads.ont_drna.bam \
  -g annotation.gtf \
  -r genome.fa \
  -p ont-drna \
  -o out_ont_drna \
  -t 16
```

### High-sensitivity novel isoform discovery

The default guided penalty (`--lambda 64`) balances high precision and boundary accuracy on whole transcriptomes. When maximizing novel isoform recall (for example on deep ONT datasets), relax the guided penalty and over-cap scale:

```sh
isobath assemble \
  -b reads.ont_cdna.bam \
  -g annotation.gtf \
  -r genome.fa \
  -p ont \
  --lambda 32 \
  --over-cap-lambda-scale 2 \
  -o out_ont_high_recall \
  -t 16
```

## 2. Pure annotation-free (*de novo*) discovery

Omit `-g`/`--gtf` to run pure *de novo* assembly. `isobath` automatically activates single-chain self-calibration, terminal-exon boundary completeness, same-chain end-variant collapsing, and the 20-feature annotation-free structural prior (`embedded-denovo`):

```sh
isobath assemble \
  -b reads.bam \
  -r genome.fa \
  -p ont \
  -o out_denovo \
  -t 16
```

## 3. Sample-adaptive prior training (`--novel-prior self`)

When working on a non-human organism or a novel sequencing chemistry with a reference GTF, you can adapt all 36 structural-prior features directly to your library in pure Rust (zero external training data):

```sh
isobath assemble \
  -b mouse.drna.bam \
  -g gencode.vM39.gtf \
  -r GRCm39.fa \
  -p ont-drna \
  --novel-prior self \
  -o out_mouse_self \
  -t 16
```

To train a reusable prior JSON once and share it across replicates or a cohort, use `isobath train-prior`:

```sh
isobath train-prior \
  -b mouse.drna.bam \
  -g gencode.vM39.gtf \
  -r GRCm39.fa \
  -p ont-drna \
  -o mouse_drna_prior.json \
  -t 16

isobath assemble \
  -b mouse.drna_rep2.bam \
  -g gencode.vM39.gtf \
  -r GRCm39.fa \
  -p ont-drna \
  --novel-prior mouse_drna_prior.json \
  -o out_mouse_rep2 \
  -t 16
```

## 4. Multi-sample and cross-platform cohorts

Build each sample's compressed locus graph once using its own platform preset, then solve all samples jointly with `isobath solve-cohort`:

```sh
# Step 1: Build per-sample locus graphs
isobath build-loci -b sample_pb.bam   -g annotation.gtf -r genome.fa -p pacbio   -o pb.loci.jsonl.gz   -t 16
isobath build-loci -b sample_ont.bam  -g annotation.gtf -r genome.fa -p ont-drna -o ont.loci.jsonl.gz  -t 16

# Step 2: Solve jointly across replicates or mixed platforms
isobath solve-cohort \
  -l pb.loci.jsonl.gz,ont.loci.jsonl.gz \
  -n pacbio,ont \
  -o cohort_out/cohort \
  -t 16
```

For large cohorts, you can also pass a 2-column tab-separated sample sheet (`name<TAB>loci_path`) via `-s samples.tsv`. See [Multi-sample cohorts](/isobath/guides/cohorts/) for details.

## 5. Certified 95% profile-likelihood intervals

Pass `--intervals` to compute conditional 95% profile-likelihood bounds (`theta_lo`, `theta_hi`) for every reported transcript and ambiguity family:

```sh
isobath assemble \
  -b reads.bam \
  -g annotation.gtf \
  -r genome.fa \
  -p pacbio \
  --intervals \
  -o out_intervals \
  -t 16
```
