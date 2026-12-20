---
title: Command-line options
description: Reference for global options and subcommands of the isobath CLI.
---

Run `isobath --help` or `isobath <subcommand> --help` at any time to view the exact options supported by your installed binary.

## Global options

Global flags apply before any subcommand:

| Option | Default | Description |
|---|---|---|
| `--threads <N>` | `RAYON_NUM_THREADS` or `16` | Total thread budget shared across graph work, solving, and BAM decompression (`1` runs strictly serially). |
| `--force` | `false` | Atomically replace an existing completed output directory/prefix after the new run succeeds. |
| `--log-level <LEVEL>` | `info` | Log verbosity (`error`, `warn`, `info`, `debug`, `trace`). |

## `isobath assemble`

Single-command end-to-end locus construction and path-space inference inside one crash-safe transaction.

| Option | Default | Description |
|---|---|---|
| `--bam <PATH>` | *(required)* | Coordinate-sorted genome-aligned long-read BAM (with `.bai`). |
| `--genome <PATH>` | *(required)* | Reference genome FASTA (with `.fai`). |
| `--out-dir <PATH>` | *(required)* | Output directory publishing `assembly.*` and `assembly.manifest.json`. |
| `--gtf <PATH>` | *(none)* | Reference GTF annotation. Omit to run pure annotation-free (*de novo*) assembly. |
| `--preset <PRESET>` | *(none)* | Platform preset: `r4-pacbio` or `r4-ont` (recommended); explicit flags override preset defaults. |
| `--library-orientation <MODE>` | `unstranded` | Strand resolution for untagged reads: `unstranded` or `forward` (use `forward` for direct RNA / oriented FLNC). |
| `--novel-prior <SPEC>` | `embedded-r4` (guided) / `embedded-denovo` (*de novo*) | Structural prior: `embedded-r4`, `embedded-denovo`, `self` (pure-Rust in-sample self-withholding, requires `--gtf`), `none`, or a JSON model path. |
| `--lambda <VALS>` | `64` (guided) / `16` (*de novo*) | BIC penalty multiplier (comma-separated values run a sweep). |
| `--intervals <BOOL>` | `false` | Compute certified conditional 95% profile-likelihood intervals (`theta_lo`, `theta_hi`). |
| `--cell-jitter-alpha <FLOAT>` | `0.4` | Endpoint-cell jitter channel probability. |
| `--annot-snap-tol <BP>` | `2` (PacBio) / `10` (ONT) | Annotation-preferred junction snap tolerance (bp). |
| `--end-overhang-tol <BP>` | `50` (PacBio) / `20` (ONT) | Directional endpoint-overhang clipping tolerance (bp). |
| `--junction-correction-tol <BP>` | `10` | Whole-intron correction tolerance (bp; `0` disables). |
| `--junction-correction-ratio <FLOAT>` | `5.0` | Target/source support ratio for junction correction. |
| `--locus-jobs <N>` | `0` | Cap simultaneous locus solves (`0` uses thread budget). |
| `--refine-ends <BOOL>` | `false` | Optional ancillary coordinate refinement after graph end placement. |

## `isobath build-loci`

Build per-locus splice graphs and quantized physical read classes (`.loci.jsonl` or `.loci.jsonl.gz`) for `solve-loci` or `solve-cohort`.

| Option | Default | Description |
|---|---|---|
| `--bam <PATH>` | *(required)* | Coordinate-sorted input BAM. |
| `--genome <PATH>` | *(required)* | Reference genome FASTA (with `.fai`). |
| `--out <PATH>` | *(required)* | Output loci JSONL path (`.gz` writes gzip-compressed output). |
| `--stats <PATH>` | *(required)* | Per-locus build statistics TSV. |
| `--gtf <PATH>` | *(none)* | Optional reference GTF (omit for *de novo*). |
| `--discover-novel-loci <BOOL>` | `false` | Stream unannotated intergenic multi-exon loci (`true` under `r4-*` presets). |
| `--end-anchor <MODE>` | `bayes` (under `r4-*`) | End-anchoring graph mode (`bayes`, `read-anchored`, `ont-anchored`, `legacy`). |
| `--seq-meta <BOOL>` | `false` | Extract canonical splice motifs and downstream A-tract metadata (`true` under `r4-*`). |
| `--library-orientation <MODE>` | `unstranded` | `unstranded` or `forward`. |
| `--min-mapq <INT>` | `0` | Minimum MAPQ for primary alignments (secondary/supplementary always excluded). |
| `--min-junction-reads <INT>` | `2` | Minimum read count for an unannotated splice junction. |
| `--min-junction-frac <FLOAT>` | `0.002` | Minimum locus spliced-read fraction for an unannotated junction. |
| `--junction-correction-motif-gated <BOOL>` | `false` | Gate junction correction by splice-site dinucleotide motifs (`true` under `r4-pacbio`). |
| `--junction-correction-canonical-ratio <FLOAT>` | `20.0` | Target/source ratio when both junctions are canonical under motif-gated correction. |

## `isobath solve-loci`

Run calibration, path-space mixture optimization, structural-prior scoring, and identification on built loci.

| Option | Default | Description |
|---|---|---|
| `--loci <PATH>` | *(required)* | Input `.loci.jsonl` or `.loci.jsonl.gz` from `build-loci`. |
| `--out <PREFIX>` | *(required)* | Output file prefix. |
| `--lambda <VALS>` | `256` (`64` in `r4-*`) | Comma-separated BIC penalty multipliers. |
| `--candidates <MODE>` | `auto` (`observed-chain` in `r4-pacbio`) | Candidate pool mode: `observed-chain`, `observed`, or `auto`. |
| `--solver <MODE>` | `auto` | `auto` (enumerate below `--path-cap`, phased-DP column generation above), `enumerate`, or `colgen`. |
| `--path-cap <N>` | `20000` | Enumeration cap before switching to exact phased-DP column generation. |
| `--phase-junction-pairs <BOOL>` | `true` (in `r4-*`) | Enforce pairwise consecutive-junction phasing. |
| `--novel-prior <SPEC>` | `embedded-r4` | `embedded-r4`, `embedded-denovo`, `none`, or path to a JSON model. |
| `--novel-min-theta <FLOAT>` | `0.01` | Minimum within-locus abundance floor for reported unannotated calls. |
| `--intervals <BOOL>` | `false` | Compute certified conditional 95% profile-likelihood intervals. |

## `isobath solve-cohort`

Joint multi-sample and cross-platform cohort discovery and per-sample quantification.

| Option | Default | Description |
|---|---|---|
| `--loci <P1,P2,...>` | *(required)* | Comma-separated per-sample `.loci.jsonl(.gz)` paths from `build-loci`. |
| `--names <N1,N2,...>` | *(file stems)* | Optional comma-separated sample names for matrix column headers. |
| `--out <PREFIX>` | *(required)* | Output prefix for cohort GTFs and per-sample count/abundance matrices. |
| `--lambda <FLOAT>` | `64.0` | BIC penalty multiplier for novel transcript selection (use e.g. `256` for higher stringency). |
| `--candidates <MODE>` | `observed-chain` | Candidate pool mode: `observed-chain`, `observed`, or `auto`. |
| `--novel-prior <SPEC>` | `embedded-r4` | Structural prior (`embedded-r4`, `none`, or path to custom JSON prior). |
| `--sample-df-penalty <FLOAT>` | `0.5` | Extra identification threshold penalty (nats) per additional compatible sample. |
| `--phase-junction-pairs <BOOL>` | `true` | Enforce pooled pairwise consecutive-junction phasing. |
| `--novel-min-theta <FLOAT>` | `0.01` | Minimum signal fraction (pooled or max-sample) for novel reported calls. |

## `isobath train-prior`

Standalone pure-Rust in-sample GTF self-withholding trainer for custom 36-feature GBDT priors.

| Option | Default | Description |
|---|---|---|
| `--bam <PATH>` | *(required)* | Coordinate-sorted input BAM. |
| `--gtf <PATH>` | *(required)* | Reference GTF annotation. |
| `--genome <PATH>` | *(required)* | Reference genome FASTA (with `.fai`). |
| `--preset <PRESET>` | *(required)* | Platform preset (`r4-pacbio` or `r4-ont`). |
| `--out <PATH>` | *(required)* | Output path for the trained JSON prior model. |
| `--library-orientation <MODE>` | `unstranded` | `unstranded` or `forward`. |
| `--withhold-frac <FLOAT>` | `0.20` | Fraction of reference transcripts deterministically withheld as positives. |
| `--max-negatives <N>` | `50000` | Negative candidate cap (`0` uses all; exact class prior preserved via weights). |
| `--min-positives <N>` | `300` | Minimum expressed withheld positives required before falling back. |
| `--seed <U64>` | `42` | Deterministic RNG seed. |

## `isobath recover`

Inspect or roll back an interrupted transactional run directory/prefix if a cluster job was terminated mid-publication (`isobath recover --help`).
