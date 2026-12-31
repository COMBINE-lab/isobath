<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/COMBINE-lab/isobath/main/assets/isobath-horizontal-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/COMBINE-lab/isobath/main/assets/isobath-horizontal.svg">
    <img alt="isobath" src="https://raw.githubusercontent.com/COMBINE-lab/isobath/main/assets/isobath-horizontal.svg" width="380">
  </picture>
</p>

Joint catalog-free discovery, adaptive boundary placement, and quantification of transcripts from long reads.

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

## Documentation

Full installation guides, usage recipes, modeling walkthroughs, and CLI/output references are available on the [isobath documentation website](https://combine-lab.github.io/isobath/) (source in [`docs/`](docs/)).

## Building & Installation

```sh
# Install from Bioconda (Linux x86_64/ARM64, macOS x86_64/ARM64)
conda install -c bioconda isobath

# Or install the CLI from crates.io (Rust 1.89+)
cargo install isobath-cli

# Or build from source
cargo build --release        # binary at target/release/isobath
cargo test --workspace --release

# Run the built-in end-to-end self-test
isobath doctor
```

Pre-built static Linux (`x86_64`, `aarch64`) and Apple Silicon (`aarch64`) binaries are also attached to every [GitHub Release](https://github.com/COMBINE-lab/isobath/releases). To embed `isobath` as a Rust library without the CLI or global allocator, add `isobath` (`cargo add isobath`).

## Quick Start (<1 second smoke test)

Verify your installation right away on the bundled 148 KB synthetic dataset in [`examples/mini/`](examples/mini/):

```sh
isobath assemble \
  -b examples/mini/reads.bam \
  -g examples/mini/annotation.gtf \
  -r examples/mini/genome.fa \
  -p pacbio \
  -o /tmp/isobath_mini
```

## Usage

Isobath consumes an existing coordinate-sorted BAM and an indexed reference genome FASTA (`-r/--genome` with `.fai`), supporting both `XS:A` (Spearfish, STAR, HISAT2, uLTRA) and `ts:A` (minimap2) splice-strand tags.

> **Important for optimal accuracy:** Always supply the indexed reference genome FASTA (`-r genome.fa`, required by `isobath assemble` and strongly recommended for `isobath build-loci`). `isobath` uses the genome sequence for local read-level splice realignment, micro-exon and clipped terminal-exon rescue, splice-motif and repeat calibration, and upstream-PAS-gated 3'-end internal-priming filtering; omitting `-r` in `build-loci` skips all of these sequence-aware stages.

### Fast end-to-end alignment with Spearfish

[`spearfish`](https://combine-lab.github.io/spearfish/) (`>= 0.5.0`; recommended `>= 0.5.1` for dual `XS:A` + `ts:A` tags) `map-spliced` pairs directly with `isobath`—its fastest default `--base-level blocks` mode produces identical `isobath` assemblies to base-level affine alignment while cutting mapping time by ~17–30× compared to `minimap2` (see the [Spearfish alignment guide](https://combine-lab.github.io/isobath/guides/spearfish-alignment/)):

```sh
spearfish index --genome genome.fa -o genome.sfg
spearfish map-spliced -t 16 --preset ont-cdna --no-unmapped --bam - genome.sfg reads.fq.gz \
  | samtools sort -@ 8 -o reads.sorted.bam -
isobath assemble -b reads.sorted.bam -g annotation.gtf -r genome.fa -p ont -o out/ -t 16
```

*(For poly(A)-trimmed oriented PacBio FLNC/Kinnex libraries mapped with `--preset hifi`, pass `--library-orientation forward` to `isobath assemble` so unspliced mono-exon genes overlapping antisense loci retain strand orientation.)*

### Single-sample assembly (reference-guided or annotation-free)

Choose `--preset` (`-p`) to match your sequencing platform: **`pacbio`** (HiFi / Kinnex / FLNC), **`ont`** (ONT cDNA), or **`ont-drna`** (ONT direct RNA; automatically sets `--library-orientation forward`).

```sh
# Reference-guided discovery, adaptive boundary placement, and quantification:
isobath assemble -b reads.bam -g annotation.gtf -r genome.fa -p pacbio -o out/ -t 16

# Oxford Nanopore direct RNA (stranded):
isobath assemble -b reads.drna.bam -g annotation.gtf -r genome.fa -p ont-drna -o out_drna/ -t 16

# Pure annotation-free (de novo) discovery (omit -g/--gtf):
isobath assemble -b reads.bam -r genome.fa -p ont -o out_denovo/ -t 16

# Sample-adaptive in-sample self-withholding prior (pure Rust, zero human training data):
isobath assemble -b reads.bam -g annotation.gtf -r genome.fa -p ont --novel-prior self -o out_self/ -t 16
```

`isobath assemble` runs fast pre-flight input checks, constructs locus graphs, calibrates read-end completeness and background noise directly from the input library, and solves the path-space mixture atomically. Pass `--intervals` to compute certified conditional 95% profile-likelihood intervals (`theta_lo`, `theta_hi`) for every reported transcript and ambiguity family.

### Multi-sample / cross-platform cohort inference

Always pass `-r genome.fa` to `build-loci` so each sample benefits from local splice realignment, terminal-exon rescue, and sequence-aware filtering before cohort merging:

```sh
# Build per-sample loci once (`.loci.bin.zst` uses compact zstd-compressed binary streaming; `.loci.bin` and `.loci.jsonl.gz` are also supported):
isobath build-loci -b pb.bam  -g annotation.gtf -r genome.fa -p pacbio   -o pb.loci.bin.zst  -t 16
isobath build-loci -b ont.bam -g annotation.gtf -r genome.fa -p ont-drna -o ont.loci.bin.zst -t 16

# Solve jointly across replicates or mixed platforms:
isobath solve-cohort -l pb.loci.bin.zst,ont.loci.bin.zst -n pacbio,ont -o cohort/out -t 16
# (Or pass a 2-column tab-separated sample sheet: isobath solve-cohort -s samples.tsv -o cohort/out)
```

### Standalone prior training

```sh
# Train a reusable dataset- or species-specific structural prior via 20% in-sample withholding:
isobath train-prior -b reads.bam -g annotation.gtf -r genome.fa -p ont -o custom_prior.json -t 16
```

### Outputs

`isobath assemble -o out/` writes clean, predictable filenames inside `out/`:

- `out/assembly.gtf` — primary reported transcript catalog (individually identified transcripts plus one representative per ambiguity family).
- `out/assembly.identified.gtf` — strictly individually identified transcripts only.
- `out/assembly.all_members.gtf` — identified transcripts plus all active members of every reported ambiguity family.
- `out/assembly.counts.tsv` — representative-level estimated read counts and `theta` matching `assembly.gtf`.
- `out/assembly.abundance.tsv` — member-level posterior read counts across all active transcripts and family members.
- `out/assembly.mass.tsv` — per-locus read-mass conservation ledger (`reported`, `unreported`, `pre_mrna`, `background`, and `unexplained` read counts).
- `out/assembly.identify.tsv` & `out/assembly.families.tsv` — full removal-LRT, ambiguity-family, and profile-interval diagnostics.
- `out/assembly.manifest.json` — transactional provenance manifest with BLAKE3 output checksums and timing breakdown.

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
| `isobath` | high-level Rust library API (assembly, cohort, calibration, priors) |
| `isobath-cli` | the `isobath` command-line binary (with `mimalloc`) |

Dependency choices are recorded in `dev-notes/crate_manifest.md`, with the policy behind them in
`dev-notes/crate_policy.md`.

## Acknowledgments & Attribution

The upstream sequence-aware splice-graph calibration and 3'-end sequence-prior stages introduced in `v0.3.0`–`v0.4.0` draw on two open-source assemblers:

- **[WEFT](https://github.com/openevidence/weft)** (Alexander Tarashansky, OpenEvidence; MIT License): read-level annotated junction mending and micro-exon rescue (`isobath-locus::mend`, `mend.hpp`), flanking-match / direct-repeat microhomology / sibling-slip splice calibration, gene-level `foreign` motif relaxation, and spliced-overhang vs. unspliced-continuation checking (`isobath-locus::splice_cal`, `likeness.hpp`, `slips.hpp`, `reads.hpp::beyond`), banded-DP soft-clipped terminal-exon rescue (`isobath-locus::tails`, `tails.hpp`), and MAPQ-based filtering of unannotated novel loci (`doubt`). The 128-bit bit-parallel edit-distance kernel in `isobath-locus::mend` follows Myers (1999, *J. ACM* 46(3):395–415) and Hyyrö (2003, *Nordic J. Comput.* 10(1):29–39). By contrast, `isobath`'s generative unspliced gene-body pre-mRNA mixture model (`--pre-mrna-model`, replacing heuristic intron-retention penalties with a normalized nuisance component and decoupled `eps` calibration) and threshold-free Empirical-Bayes unannotated-locus routing (`--unannotated-locus-mode auto`) are native to `isobath`'s path-space mixture framework.
- **[Confluence](https://github.com/allthingsgenome/confluence)** (Carlos Guzman; MIT License): the non-canonical 50 bp local flanking fractional-depth guard (`>= 1.5%`) and antisense `CT-AC` strand-flip suppression (`filters.rs`), Pass-1 library splice-strand contamination probing, pre-locus read-level antisense-flip reorientation, non-canonical noise hardening (`src/sketch/long_read.rs`, `src/graph/hybrid.rs`), de novo / unannotated single-exon island absorption, exclusive-PAS orientation, and spliced-locus shadow filtering (`build_pure_lr_single_exon_loci`), inward-cliff sharpness verification for Bayesian 5'/3' end shortening (`hybrid.rs`), opposite-strand cDNA RT-shadow and exon-internal cryptic-exitron / RT template-switching deletion guards (`builder.rs`, `scorer.rs`), the zero-parameter upstream-PAS-gated downstream A-tract internal-priming prior (`FastaPriors`, grounded in Beaudoing et al. 2000, *Genome Res.* 10:1001–1010 and Tian et al. 2005, *Nucleic Acids Res.* 33:201–212), 2-for-2 bubble-crossover swap moves in support selection (`safe_fdsc.rs`), and the `r > 0.85` affinity-gated replicate-coupling principle in `solve-cohort` (`irls.rs`).

## Related repositories

- [`isobath-paper-scripts`](https://github.com/COMBINE-lab/isobath-paper-scripts) — scripts and evaluation code to reproduce its results
