---
title: Structural priors and self-training
description: Built-in gradient-boosted structural priors, cross-species generalization, and pure-Rust in-sample self-withholding.
---

Rather than filtering candidate transcripts with a separate post-hoc classifier, `isobath` folds a calibrated gradient-boosted decision tree (GBDT) structural prior directly into the generative likelihood-ratio trade-off. Each unannotated candidate `p` carries a BIC-scaled discovery cost shifted by its prior log-odds score `ell_p`:

```text
c_p = clip(c_base,p - ell_p, c_min, c_max)
```

Candidates with strong canonical splice motifs, clean consecutive-junction phasing, and crisp endpoint clusters need less depth to clear selection, whereas candidates with non-canonical junctions, downstream genomic A-tracts (internal priming), or near-splice truncation artifacts must overcome a much higher likelihood barrier.

## Built-in two-model architecture

`isobath` ships two pure-Rust GBDT priors compiled directly into the binary (zero Python or external runtime dependencies):

| Option value | Features | Trees | `min_prob` veto | Default when |
|---|---|---|---|---|
| `embedded-r4` | 36 | 120 (depth 5) | `0.20` | Reference-guided mode (`--gtf` provided) |
| `embedded-denovo` | 20 | 100 (depth 5) | `0.0` (off) | Pure annotation-free mode (`--gtf` omitted) |
| `self` | 36 | 100 (depth 5) | `0.20` | Opt-in in-sample self-withholding (`--gtf` required) |
| `none` | — | — | — | Disables structural prior (uses raw BIC penalty only) |
| `/path/to/model.json` | custom | custom | custom | Loads a model saved by `isobath train-prior` |

### Why two models?

The 36-feature guided model (`embedded-r4`) spans five signal families: read support, splice structure, endpoint concentration, sequence and phasing evidence (canonical dinucleotide motifs, internal priming A-tracts, consecutive-junction phasing), and library completeness paired with subchain splice overhang. Because its top splits measure universal splicing and sequencing physics, it transfers zero-shot from human to *Mus musculus*, *Danio rerio*, and *Drosophila melanogaster*.

When `--gtf` is omitted, all 11 annotation-relative features vanish simultaneously. Rather than running `embedded-r4` out of distribution or dropping the prior altogether, `isobath` automatically switches to `embedded-denovo`, which drops annotation-relative features, exon-count/length priors, and poly(A) fraction so it generalizes cleanly across compact genomes and non-poly(A) protocols.

## Sample-adaptive in-sample self-withholding (`--novel-prior self`)

For non-human species, novel sequencing chemistries, or specialized library protocols with a reference GTF, `isobath` includes a zero-dependency, Rayon-parallel pure-Rust histogram GBDT trainer (`isobath train-prior` or `isobath assemble --novel-prior self`).

How it works:
1. Deterministically masks a fraction of transcripts from the user's reference GTF (default `--withhold-frac 0.20`, `--seed 42`).
2. Extracts all 36 candidate features against the masked annotation via a fast candidate-extraction pass (skipping discrete selection and identification).
3. Labels expressed withheld multi-exon intron chains as positives (`y = 1`) and unannotated candidates absent from the full reference GTF as negatives (`y = 0`), preserving exact class priors via sample weights when subsampling negatives (`--max-negatives 50000`).
4. Fits a 100-tree histogram GBDT in seconds with zero human training data. If fewer than `--min-positives 300` expressed withheld positives are available (for instance, on a small targeted panel), `isobath` logs a warning and falls back cleanly to `embedded-r4`.

### One-step usage

```sh
isobath --threads 16 assemble \
  --bam reads.bam \
  --gtf reference.gtf \
  --genome genome.fa \
  --preset r4-ont \
  --novel-prior self \
  --out-dir out_self
```

### Train once, reuse across samples

```sh
isobath --threads 16 train-prior \
  --bam rep1.bam \
  --gtf reference.gtf \
  --genome genome.fa \
  --preset r4-ont \
  --out species_prior.json

# Reuse in single-sample assemble or multi-sample solve-cohort:
isobath --threads 16 solve-cohort \
  --loci rep1.loci.jsonl.gz,rep2.loci.jsonl.gz \
  --names rep1,rep2 \
  --novel-prior species_prior.json \
  --out cohort_out/cohort
```
