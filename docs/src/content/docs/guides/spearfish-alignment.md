---
title: Aligning with Spearfish
description: Fast end-to-end spliced long-read alignment with Spearfish and isobath, required versions, platform recipes, and performance comparison.
---

[`spearfish`](https://combine-lab.github.io/spearfish/) (`spearfish map-spliced`) is a fast spliced long-read RNA aligner from the COMBINE lab that pairs directly with `isobath`. Because `isobath` consumes exon block coordinates, splice-strand tags, and soft-clip sequences directly from BAM records, Spearfish's fastest default `--base-level blocks` mode produces **identical** `isobath` assemblies to base-level affine alignment while cutting mapping time by ~17–30× compared to `minimap2`.

## Version requirements

| Tool | Required version | Notes |
|---|---|---|
| **`isobath`** | `>= 0.1.0` (current `main`) | Reads both `XS:A` (Spearfish, STAR, HISAT2, uLTRA) and `ts:A` (minimap2) splice-strand tags natively. |
| **`spearfish`** | `>= 0.5.0` (recommended **`>= 0.5.1`**) | `spearfish >= 0.5.0` works natively with current `isobath` via `XS:A`. `spearfish >= 0.5.1` emits **both** `XS:A` (genomic strand) and minimap2-compatible `ts:A` (read-relative strand) on SAM/BAM records for full compatibility across all versions and downstream tools. |
| **`samtools`** | any modern version (`>= 1.15`) | Needed to coordinate-sort Spearfish's streamed BAM output (`isobath` requires coordinate-sorted BAMs). |

## Step 1: Index the reference genome once

Build a reusable Spearfish genome index (`.sfg`) from your reference genome FASTA (and ensure a `.fai` index exists for `isobath`):

```sh
spearfish index --genome genome.fa -o genome.sfg
samtools faidx genome.fa
```

## Step 2: Map reads and assemble with `isobath`

Pipe `spearfish map-spliced --bam -` directly into `samtools sort` so no intermediate unsorted BAM is written to disk, then run `isobath assemble`:

### ONT cDNA (R10.4.1 or legacy)

```sh
spearfish map-spliced -t 16 --preset ont-cdna --no-unmapped --bam - genome.sfg reads.fq.gz \
  | samtools sort -@ 8 -o reads.sorted.bam -

isobath assemble \
  -b reads.sorted.bam \
  -g annotation.gtf \
  -r genome.fa \
  -p ont \
  -o out_ont \
  -t 16
```

### ONT direct RNA (SQK-RNA004 / SQK-RNA002)

```sh
spearfish map-spliced -t 16 --preset ont-drna --no-unmapped --bam - genome.sfg reads.fq.gz \
  | samtools sort -@ 8 -o reads.sorted.bam -

isobath assemble \
  -b reads.sorted.bam \
  -g annotation.gtf \
  -r genome.fa \
  -p ont-drna \
  -o out_drna \
  -t 16
```

### PacBio HiFi / Kinnex / Iso-Seq FLNC

```sh
spearfish map-spliced -t 16 --preset hifi --no-unmapped --bam - genome.sfg reads.fq.gz \
  | samtools sort -@ 8 -o reads.sorted.bam -

# Standard (unoriented cDNA / HiFi):
isobath assemble \
  -b reads.sorted.bam \
  -g annotation.gtf \
  -r genome.fa \
  -p pacbio \
  -o out_pb \
  -t 16
```

:::tip[Poly(A)-trimmed oriented PacBio FLNC / Kinnex libraries]
If your PacBio reads have been oriented to the transcript sense strand and poly(A)-trimmed (for example, Iso-Seq FLNC / Kinnex output from `isoseq refine`), pass `--library-orientation forward` to `isobath assemble`. Because `spearfish --preset hifi` maps both orientations and leaves unspliced reads untagged, `--library-orientation forward` preserves strand assignment for unspliced mono-exon genes that overlap antisense loci.
:::

### Pure annotation-free (*de novo*) discovery

Omit `-g` from `isobath assemble` (and omit `-a` from `spearfish map-spliced`) for fully annotation-free mapping and assembly:

```sh
spearfish map-spliced -t 16 --preset ont-cdna --no-unmapped --bam - genome.sfg reads.fq.gz \
  | samtools sort -@ 8 -o reads.sorted.bam -

isobath assemble -b reads.sorted.bam -r genome.fa -p ont -o out_denovo -t 16
```

## Choosing Spearfish options for `isobath`

- **Keep the default `--base-level blocks`:** `isobath` uses exon block intervals (`M`/`D`/`N`), soft-clip lengths (`S`), and clipped read sequences for poly(A) and clipped-exon detection. Benchmarks confirm `--base-level blocks` produces **identical** `isobath` assemblies to `--base-level affine`, while running faster during both mapping and `isobath` BAM ingestion (up to 2.3× faster `build-loci` on deep ONT direct RNA libraries).
- **Unguided vs. annotation-guided mapping (`-a annotation.gtf`):** Passing `-a annotation.gtf` to `spearfish map-spliced` is optional. Because `isobath` already performs annotation-aware junction reconciliation and sequence-aware junction correction, unguided `spearfish map-spliced` is already highly accurate and avoids biasing novel splice sites in discovery studies.
- **Avoid `--no-qualities`? Not required:** `isobath` does not consume base quality scores, so `--no-qualities` is safe if you want smaller BAM files and slightly faster disk I/O.

## Performance and accuracy summary

Across three full whole-human UHRR libraries (15.2 million reads total, 16 threads, GRCh38):

| Library | Spearfish map (`blocks`) | `isobath` on Spearfish vs. `minimap2` | Guided TUSCO `nrF1` (all / multi) | Novel TUSCO multi-exon `nrF1` | Quant Spearman vs. `minimap2` |
|---|---:|---:|---:|---:|---:|
| **ONT R10.4.1 cDNA** (3.38M reads) | **29.1 s** | 47.1 s vs. 51.3 s | 73.6 / 70.4 (tie) | **60.4** vs. 57.7 (+2.7) | **0.9920** |
| **ONT RNA004 dRNA** (5.66M reads) | **21.3 s** | **70.5 s** vs. 99.3 s | 73.6 / 67.9 (vs. 74.3 / 69.2) | **55.6** vs. 54.5 (+1.1) | **0.9913** |
| **PacBio Kinnex** (6.16M reads) | **29.4 s** | **41.9 s** vs. 47.3 s | 64.2 multi (tie) | **42.1** vs. 35.3 (+6.8) | **0.9822** |

In controlled 100k–120k read timing comparisons at 16 threads, `spearfish map-spliced` (`blocks`) ran **17–30× faster** than `minimap2` and **5–11× faster** end-to-end (map + sort + `isobath assemble`), bringing full whole-human mapping and transcript discovery down to **~1.5 minutes total**.
