---
title: Command-line options
description: Reference for global options and subcommands of the isobath CLI.
---

Run `isobath --help` or `isobath <subcommand> --help` at any time to view the exact options supported by your installed binary.

## Global options

Global flags can be placed anywhere on the command line:

| Option | Default | Description |
|---|---|---|
| `-t`, `--threads <N>` | `RAYON_NUM_THREADS` or `min(CPUs, 16)` | Total thread budget shared across graph work, solving, and BAM decompression (`1` runs strictly serially). |
| `-f`, `--force` | `false` | Atomically replace an existing completed output directory/prefix after the new run succeeds. |
| `-q`, `--quiet` | `false` | Suppress progress bars and summary output on `stderr` (errors are still printed). |
| `--no-color` | `false` | Disable ANSI colors (also honors the `NO_COLOR` environment variable). |
| `--checksum-inputs` | `false` | Compute full BLAKE3 content checksums of all inputs before and after computation (default verifies input size and modification time for zero startup overhead). |
| `--log-level <LEVEL>` | `warn` | Diagnostic log verbosity (`error`, `warn`, `info`, `debug`, `trace`). |

## `isobath assemble`

Recommended single-command entry point: pre-flight validation, locus construction, library calibration, and path-space inference inside one crash-safe transaction.

| Option | Default | Description |
|---|---|---|
| `-b`, `--bam <PATH>` | *(required)* | Coordinate-sorted genome-aligned long-read BAM. |
| `-r`, `--genome <PATH>` | *(required)* | Indexed reference genome FASTA (with `.fai` alongside). Enables local read-level splice realignment, micro-exon and clipped tail rescue, splice-motif calibration, and PAS-gated 3'-end priming filters. |
| `-o`, `--out-dir <PATH>` | *(required)* | Output directory publishing `assembly.gtf`, `assembly.counts.tsv`, and `assembly.manifest.json`. |
| `-p`, `--preset <PRESET>` | *(required)* | Platform preset: `pacbio`, `ont`, or `ont-drna` (aliases `r4-pacbio`, `r4-ont`, `drna`). Explicit flags override preset defaults. |
| `-g`, `--gtf <PATH>` | *(none)* | Reference GTF annotation. Omit to run pure annotation-free (*de novo*) assembly. |
| `--library-orientation <MODE>` | `unstranded` (`forward` for `ont-drna`) | Strand resolution for untagged reads: `unstranded` or `forward`. |
| `--novel-prior <SPEC>` | `embedded-r4` (guided) / `embedded-denovo` (*de novo*) | Structural prior: `embedded-r4`, `embedded-denovo`, `self` (pure-Rust in-sample self-withholding, requires `--gtf`), `none`, or a JSON model path. |
| `--intervals [<BOOL>]` | `false` | Compute certified conditional 95% profile-likelihood intervals (`theta_lo`, `theta_hi`). Accepts bare `--intervals` or `--intervals true\|false`. |
| `--lambda <VALS>` | `64` (guided) / `16` (*de novo*) | BIC penalty multiplier (comma-separated values run a multi-point sweep). For higher-sensitivity novel discovery in guided mode, try `--lambda 32 --over-cap-lambda-scale 2`. |
| `--over-cap-lambda-scale <FLOAT>` | `1.0` (PacBio) / `4.0` (ONT) | Multiplier applied to `--lambda` in column-generation loci exceeding `--path-cap`. |
| `--cell-jitter-alpha <FLOAT>` | `0.4` | Endpoint-cell jitter channel probability. |
| `--annot-snap-tol <BP>` | `0` (modern presets) | Blind annotation-preferred junction snap tolerance (bp; disabled by default when `--mend-junctions` is active). |
| `--mend-junctions [<BOOL>]` | `true` (modern presets) | Read-level 128-bit Myers/Hyyrö annotated junction mending and `<=32 bp` skipped micro-exon rescue. |
| `--splice-cal [<BOOL>]` | `true` (modern presets) | Sequence-aware splice-junction calibration (flanking exact matches, direct-repeat microhomology, sibling-slip denoising). |
| `--rescue-tails [<BOOL>]` | `true` (modern presets) | Poly(A)/poly(T)-neutral banded-DP soft-clipped terminal-exon rescue across supported introns. |
| `--novel-terminal-end-fallback [<BOOL>]` | `true` (modern presets) | Admit fallback boundary ends for guided novel spliced terminal exons with at least 2 unclipped reads. |
| `--novel-locus-min-mapq-frac <FLOAT>` | `0.5` (modern presets) | Minimum fraction of `MAPQ > 0` reads required for guided unannotated novel loci (suppresses paralog multi-mapper echoes). |
| `--pas-priors [<BOOL>]` | `true` (modern presets) | Upstream-PAS-gated downstream A-tract internal-priming penalty (`-4.0` nats) on unannotated 3'-end candidates. |
| `--end-overhang-tol <BP>` | `50` (PacBio) / `20` (ONT) | Directional endpoint-overhang clipping tolerance (bp). |
| `--junction-correction-tol <BP>` | `10` | Whole-intron correction tolerance (bp; `0` disables). |
| `--junction-correction-ratio <FLOAT>` | `5.0` | Target/source support ratio for junction correction. |
| `--locus-jobs <N>` | `0` | Cap simultaneous locus solves (`0` uses thread budget). |
| `--refine-ends [<BOOL>]` | `false` | Optional ancillary coordinate refinement after graph end placement. |

## `isobath build-loci`

Build reusable per-locus splice graphs and quantized physical read classes (`.loci.jsonl.gz`) for `solve-loci` or `solve-cohort`.

| Option | Default | Description |
|---|---|---|
| `-b`, `--bam <PATH>` | *(required)* | Coordinate-sorted input BAM. |
| `-r`, `--genome <PATH>` | *(optional, strongly recommended)* | Indexed reference genome FASTA (with `.fai`). Supplying `-r` is essential for optimal accuracy: it enables local splice realignment, micro-exon and clipped tail rescue, splice-motif calibration, and PAS-gated 3'-end priming filters. |
| `-o`, `--out <PATH>` | *(required)* | Output loci JSONL path (`.gz` writes gzip-compressed output). |
| `-g`, `--gtf <PATH>` | *(none)* | Optional reference GTF (omit for *de novo*). |
| `-p`, `--preset <PRESET>` | *(none)* | Platform preset (`pacbio`, `ont`, `ont-drna`); sets all recommended tolerances, `--end-anchor bayes`, `--seq-meta`, and `--discover-novel-loci`. |
| `--stats <PATH>` | `<out_stem>.stats.tsv` | Per-locus build statistics TSV. |
| `--library-orientation <MODE>` | `unstranded` | `unstranded` or `forward` (auto-set by `-p ont-drna`). |
| `--min-mapq <INT>` | `0` | Minimum MAPQ for primary alignments (secondary/supplementary always excluded). |
| `--min-junction-reads <INT>` | `2` | Minimum read count for an unannotated splice junction. |
| `--min-junction-frac <FLOAT>` | `0.002` | Minimum locus spliced-read fraction for an unannotated junction. |

## `isobath solve-loci`

Run calibration, path-space mixture optimization, structural-prior scoring, and identification on built loci (stage 2 / parameter sweeps).

| Option | Default | Description |
|---|---|---|
| `-l`, `--loci <PATH>` | *(required)* | Input `.loci.jsonl` or `.loci.jsonl.gz` from `build-loci`. |
| `-o`, `--out <PREFIX>` | *(required)* | Output file prefix. |
| `--lambda <VALS>` | `256` | Comma-separated BIC penalty multipliers. |
| `--candidates <MODE>` | `auto` | Candidate pool mode: `observed-chain`, `observed`, or `auto`. |
| `--solver <MODE>` | `auto` | `auto` (enumerate below `--path-cap`, phased-DP column generation above), `enumerate`, or `colgen`. |
| `--path-cap <N>` | `20000` | Enumeration cap before switching to exact phased-DP column generation. |
| `--phase-junction-pairs <BOOL>` | `false` | Enforce pairwise consecutive-junction phasing. |
| `--novel-prior <SPEC>` | `embedded` | `embedded-r4`, `embedded-denovo`, `embedded`, `none`, or path to a JSON model. |
| `--novel-min-theta <FLOAT>` | `0.01` | Minimum within-locus abundance floor for reported unannotated calls. |
| `--intervals [<BOOL>]` | `false` | Compute certified conditional 95% profile-likelihood intervals. |

## `isobath solve-cohort` (alias `cohort`)

Joint multi-sample and cross-platform cohort discovery and per-sample quantification.

| Option | Default | Description |
|---|---|---|
| `-l`, `--loci <P1,P2,...>` | *(required unless `-s`)* | Per-sample `.loci.jsonl(.gz)` paths (comma-separated or repeated `-l`). |
| `-s`, `--samples <TSV>` | *(none)* | 2-column tab-separated sample sheet (`name<TAB>loci_path`; alternative to `-l`/`-n`). |
| `-n`, `--names <N1,N2,...>` | *(file stems)* | Sample names for matrix column headers (comma-separated or repeated `-n`). |
| `-o`, `--out <PREFIX>` | *(required)* | Output prefix for cohort GTFs and per-sample count/abundance matrices. |
| `--lambda <FLOAT>` | `64.0` | BIC penalty multiplier for novel transcript selection (use e.g. `256` for higher stringency). |
| `--candidates <MODE>` | `observed-chain` | Candidate pool mode: `observed-chain`, `observed`, or `auto`. |
| `--novel-prior <SPEC>` | `embedded-r4` | Structural prior (`embedded-r4`, `none`, or path to custom JSON prior). |
| `--sample-df-penalty <FLOAT>` | `0.5` | Extra identification threshold penalty (nats) per additional compatible sample. |
| `--phase-junction-pairs <BOOL>` | `true` | Enforce pooled pairwise consecutive-junction phasing. |
| `--novel-min-theta <FLOAT>` | `0.01` | Minimum signal fraction (pooled or max-sample) for novel reported calls. |
| `--replicate-coupling <FLOAT>` | `0.0` | Optional affinity-gated Dirichlet-MAP EM replicate coupling strength (pseudo-reads at `r = 1.0`, e.g. `5.0`; strictly zero coupling whenever `r_jxn <= 0.85` or `r_psi <= 0.85`). |

## `isobath train-prior`

Standalone pure-Rust in-sample GTF self-withholding trainer for custom 36-feature GBDT priors.

| Option | Default | Description |
|---|---|---|
| `-b`, `--bam <PATH>` | *(required)* | Coordinate-sorted input BAM. |
| `-g`, `--gtf <PATH>` | *(required)* | Reference GTF annotation. |
| `-r`, `--genome <PATH>` | *(required)* | Reference genome FASTA (with `.fai`). |
| `-p`, `--preset <PRESET>` | *(required)* | Platform preset (`pacbio`, `ont`, or `ont-drna`). |
| `-o`, `--out <PATH>` | *(required)* | Output path for the trained JSON prior model. |
| `--library-orientation <MODE>` | `unstranded` (`forward` for `ont-drna`) | `unstranded` or `forward`. |
| `--withhold-frac <FLOAT>` | `0.20` | Fraction of reference transcripts deterministically withheld as positives. |
| `--max-negatives <N>` | `50000` | Negative candidate cap (`0` uses all; exact class prior preserved via weights). |
| `--min-positives <N>` | `300` | Minimum expressed withheld positives required before falling back. |
| `--seed <U64>` | `42` | Deterministic RNG seed. |

## `isobath recover`

Inspect or roll back an interrupted transactional run directory/prefix if a cluster job was terminated mid-publication (`isobath recover --help`).
