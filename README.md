<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/COMBINE-lab/isobath/main/assets/isobath-horizontal-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/COMBINE-lab/isobath/main/assets/isobath-horizontal.svg">
    <img alt="isobath" src="https://raw.githubusercontent.com/COMBINE-lab/isobath/main/assets/isobath-horizontal.svg" width="380">
  </picture>
</p>

Joint catalog-free discovery and quantification of transcripts from long reads.

Isobath treats transcript discovery and abundance estimation as one problem rather than two stages. A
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
cargo build --release        # binary at target/release/isobath
cargo test --release
```

Rust 1.89 or later; the toolchain is pinned in `rust-toolchain.toml`.

## Documentation

Full installation guides, usage recipes, modeling walkthroughs, and CLI/output references are available on the [isobath documentation website](https://combine-lab.github.io/isobath/) (source in [`docs/`](docs/)).

## Usage

Isobath consumes an existing coordinate-sorted BAM and reference genome FASTA, so it can be compared
against other methods on identical alignments.

### Single-sample assembly (reference-guided or annotation-free)

```sh
# Reference-guided discovery, boundary placement, and quantification:
isobath assemble --bam reads.bam --gtf annotation.gtf --genome genome.fa \
    --out-dir out --threads 16

# Pure annotation-free (de novo) discovery (omit --gtf):
isobath assemble --bam reads.bam --genome genome.fa \
    --out-dir out_denovo --threads 16

# Sample-adaptive in-sample self-withholding prior (pure Rust, zero human training data):
isobath assemble --bam reads.bam --gtf annotation.gtf --genome genome.fa \
    --novel-prior self --out-dir out_self --threads 16
```

`isobath assemble` automatically runs locus construction (`build-loci`) and path-space solving
(`solve-loci`), calibrating read-end completeness and background noise from the input library
without manual platform flags. Pass `--intervals true` to compute certified conditional 95%
profile-likelihood intervals (`theta_lo`, `theta_hi`) for every reported transcript and ambiguity
family.

### Multi-sample / cross-platform cohort inference

```sh
# Build per-sample loci once, then solve jointly across replicates or platforms:
isobath build-loci --bam s1.bam --gtf annotation.gtf --genome genome.fa --out s1.loci.jsonl.gz
isobath build-loci --bam s2.bam --gtf annotation.gtf --genome genome.fa --out s2.loci.jsonl.gz
isobath solve-cohort --loci s1.loci.jsonl.gz,s2.loci.jsonl.gz --names s1,s2 --out cohort
```

### Standalone prior training

```sh
# Train a reusable dataset- or species-specific structural prior via 20% in-sample withholding:
isobath train-prior --bam reads.bam --gtf annotation.gtf --genome genome.fa \
    --out custom_prior.json --threads 16
```

### Outputs

`assemble` / `solve-loci` writes transcript calls and abundances (`assembly.lambda64.g0.gtf`,
`assembly.lambda64.g0.counts.tsv`, `assembly.abundance.tsv`), plus three nested call sets in
increasing order of permissiveness: individually identified transcripts (`-id`), identified
transcripts plus one representative per ambiguity family (`-rep`), and all family members (`-fam`).
Per-transcript identification and interval detail is written to `assembly.identify.tsv` and
`assembly.families.tsv`.

## Validation commands

`isobath check-pricing` compares the pricing dynamic program against exhaustive enumeration on real
loci; `isobath check-certificate` checks the optimality bound the same way. Both are part of the test
strategy, not the analysis pipeline.

## Layout

| crate | contents |
|---|---|
| `isobath-graph` | splice graphs, paths, path counting and enumeration |
| `isobath-reads` | BAM and GTF input, alignment features, read classes |
| `isobath-likelihood` | the truncation likelihood and the class-by-path matrix |
| `isobath-locus` | locus construction: segments, admissible ends, read assignment |
| `isobath-solve` | EM, support selection, pricing, column generation, identification |
| `isobath-sim` | synthetic loci and read simulation, for tests |
| `isobath-eval` | matching and scoring against a truth annotation |
| `isobath` | the command-line binary |

Dependency choices are recorded in `dev-notes/crate_manifest.md`, with the policy behind them in
`dev-notes/crate_policy.md`.

## Related repositories

- [`isobath-paper`](https://github.com/COMBINE-lab/isobath-paper) — the manuscript
- [`isobath-paper-scripts`](https://github.com/COMBINE-lab/isobath-paper-scripts) — scripts and evaluation code to reproduce its results
