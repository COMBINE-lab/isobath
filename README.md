# Marlin

Joint catalog-free discovery and quantification of transcripts from long reads.

Marlin treats transcript discovery and abundance estimation as one problem rather than two stages. A
locus is a splice graph; a transcript is a path through it; the reads of the locus are a sparse
mixture over those paths, in which each read is a *truncated* observation of the transcript it came
from, under an explicit model of where truncation occurs and which transcript ends are admissible.
Fitting that mixture and selecting a sparse support of it answers both questions at once, and the
abundances are the parameters whose profile decides which transcripts the data can distinguish.

The path space is far too large to enumerate — half of Nanopore loci admit more than ~10^4 paths and
the largest exceeds 10^18 — so the support is found by column generation, using a dynamic program
that returns the exact maximizer of the likelihood gradient over every path of the graph without
materializing them.

## Building

```sh
cargo build --release        # binary at target/release/txpath
cargo test --release
```

Rust 1.85 or later; the toolchain is pinned in `rust-toolchain.toml`.

## Usage

Marlin consumes an existing coordinate-sorted BAM, so it can be compared against other methods on
identical alignments. Graph construction and solving are separate steps.

```sh
# 1. Per-locus splice graphs and read classes, from alignments plus an annotation.
txpath build-loci --bam reads.bam --gtf annotation.gtf --genome genome.fa \
    --min-terminal-overlap 5 --clip-site-tol 10 \
    --out loci.jsonl --stats loci.stats.tsv

# 2. Fit, select, identify, and quantify.
txpath solve-loci --loci loci.jsonl --out result \
    --lambda 256 --noise-model span-k --solver auto --novel-min-theta 0.01
```

`solve-loci` writes three call sets, in increasing order of permissiveness: transcripts the evidence
identifies individually (`-id`), those plus one representative per indistinguishable family (`-rep`),
and every family member (`-fam`). Each call carries an abundance and a profile-likelihood interval.
Per-transcript detail is in `result.identify.tsv`.

Two flags are worth knowing. `--solver` chooses between exhaustive enumeration and column generation
(`auto` picks per locus by path count). `--novel-min-theta` is a relative-abundance floor applied only
to transcripts absent from the annotation, which trades discovery precision against recall without
touching in-catalog accuracy.

## Validation commands

`txpath check-pricing` compares the pricing dynamic program against exhaustive enumeration on real
loci; `txpath check-certificate` checks the optimality bound the same way. Both are part of the test
strategy, not the analysis pipeline.

## Layout

| crate | contents |
|---|---|
| `txpath-graph` | splice graphs, paths, path counting and enumeration |
| `txpath-reads` | BAM and GTF input, alignment features, read classes |
| `txpath-likelihood` | the truncation likelihood and the class-by-path matrix |
| `txpath-locus` | locus construction: segments, admissible ends, read assignment |
| `txpath-solve` | EM, support selection, pricing, column generation, identification |
| `txpath-sim` | synthetic loci and read simulation, for tests |
| `txpath-eval` | matching and scoring against a truth annotation |
| `txpath` | the command-line binary |

Dependency choices are recorded in `docs/crate_manifest.md`, with the policy behind them in
`docs/crate_policy.md`.

## Related repositories

- [`marlin-paper`](https://github.com/COMBINE-lab/marlin-paper) — the manuscript
- [`marlin-paper-scripts`](https://github.com/COMBINE-lab/marlin-paper-scripts) — everything needed to reproduce its results
