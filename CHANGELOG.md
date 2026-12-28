# Changelog

All notable changes to `isobath` are documented in this file.

## Unreleased (v0.3 branch)

- **Sequence-aware splice-graph calibration (enabled by default in `pacbio`, `ont`, and `ont-drna` presets):**
  - **128-bit Myers/Hyyrö read-level junction mending & micro-exon rescue (`--mend-junctions true --annot-snap-tol 0`)**: locally realigns misaligned read introns within 32 bp of annotated introns and rescues skipped `<=32 bp` micro-exons, replacing blind 10 bp annotation snapping so genuine NAGNAG and near-annotated alternative splice sites are preserved while alignment errors are repaired. Adapted from [WEFT](https://github.com/openevidence/weft) (`mend.hpp`, MIT License) using Myers (1999) and Hyyrö (2003) bit-parallel edit distance.
  - **Flanking-match, microhomology & sibling-slip splice calibration (`--splice-cal true`)**: scores exact flanking match bases, direct-repeat microhomology across junction ends, and nearest-stronger-sibling slip reassignment within 128 bp, protecting clean canonical splice sites from `min_junction_frac` starvation in deep loci while suppressing non-canonical and repeat-deletion artifacts, adding gene-level `foreign` motif relaxation for atypical/synthetic/viral loci (WEFT `likeness.hpp`, `slips.hpp`, MIT License) and a 50 bp local flanking fractional-depth (`>=1.5%`) + antisense `CT-AC` strand-flip guard (Confluence `filters.rs`, MIT License).
  - **Upstream-PAS-gated internal-priming 3'-end prior (`--pas-priors true`)**: penalizes unannotated 3'-end candidates carrying a downstream `[0, +25]` bp genomic A-tract (`>=6 A` in 8 bp or `>=12 A` in 18 bp) only when no canonical upstream `[-40, -10]` bp PAS hexamer is present, suppressing internal priming without harming genuine A-rich 3' UTRs (adapted from Confluence `FastaPriors`, MIT License; Beaudoing et al. 2000; Tian et al. 2005).
  - **Standalone `build-loci` `.gz` staging fix & thread-count determinism tests**: preserves `.gz` extensions on staged files in `Transaction::stage_file` so standalone `isobath build-loci -o out.loci.jsonl.gz` writes gzip-compressed output (~7.7× smaller), and adds CLI integration tests verifying byte-identical outputs between `-t 1` and `-t 8`.
  - **Zero-barrier streaming `solve-loci` & lower-RAM `build-loci` batching**: replaces full-file deserialization in `solve-loci` with a two-pass bounded continuous streaming pipeline (`sync_channel` + heavy-first pre-seeding of the top `n_workers` loci + `BTreeMap` reorder writer) and reduces `build-loci` batching from 256 to 64 loci, cutting peak RSS by ~3.5–3.8× (2.09 GB → 591 MB on `T1_realont`, 1.40 GB → 391 MB E2E on whole-genome Human UHRR ONT R10) at flat wall time with 100% SHA-256 byte-identical outputs.
  - **Two-pass K-way streaming `solve-cohort`**: replaces loading all K samples' `BuiltLocus` and `CohortLocus` collections in memory with a two-pass streaming planner (`plan_cohort_groups`) and coordinate-ordered K-way merge pipeline (`sync_channel` + parallel JSON parse/merge/solve + canonical `BTreeMap` writer), cutting 3-platform Human UHRR cohort peak RSS by **4.0×** (3.88 GB → 970 MB across 28,477 unified loci) with 100% byte-identical outputs across all 7 cohort output files (both with and without `--replicate-coupling`) and verified `-t 1` vs `-t 4` thread determinism.
  - **2-for-2 bubble-crossover swap refinement (`isobath-solve`)**: adds strictly monotone 2-for-2 crossover swap moves across shared interior bridge segments in single-sample and cohort support selection to escape chimeric `{A1-B2, B1-A2}` local optima that 1-for-1 swaps cannot cross (adapted from Confluence `safe_fdsc.rs`, MIT License).
  - **Optional affinity-gated replicate coupling (`solve-cohort --replicate-coupling`)**: adds opt-in Dirichlet-MAP EM abundance shrinkage across cohort samples gated strictly on both junction-expression (`r_jxn > 0.85`) and within-locus PSI (`r_psi > 0.85`) correlation—reducing replicate quantification variance while enforcing strictly zero coupling across tissues/DTU conditions (adapted from Confluence `irls.rs`, MIT License).
  - **Code hygiene**: removed dead code across `isobath` and `isobath-solve` and resolved all workspace `cargo clippy --workspace --all-targets -- -D warnings` lints.
  - **Banded-DP soft-clipped terminal-exon rescue (`--rescue-tails true`)**: extends soft-clipped read ends across supported splice junctions with poly(A)/poly(T)-neutral scoring while marking rescued ends so they never seed spurious internal end clusters. Adapted from WEFT (`tails.hpp`, MIT License).
  - **Guided MAPQ-aware novel-locus gating & novel terminal-exon boundary fallback (`--novel-locus-min-mapq-frac 0.5 --novel-terminal-end-fallback true`)**: filters paralog `MAPQ=0` multi-mapper echoes from guided unannotated novel loci (inspired by WEFT `doubt`) and ensures guided novel spliced terminal exons with at least two unclipped reads receive an admissible boundary end.
  - **Read-envelope genomic sequence fetching**: extends per-locus FASTA fetches up to 100 kb around locus read spans so flanking splice motifs beyond annotated gene boundaries are evaluated accurately.
  - **Guided operating point**: retains `--lambda 64` as the default guided penalty; pass `--lambda 32 --over-cap-lambda-scale 2` for higher-sensitivity novel isoform discovery.

## 0.2.0 (2026-12-22)

- **Terminal-segment graft pruning**: prune zero-overhang terminal-exon decoys (multi-exon and mono-exon) and unwitnessed terminal-adjacency grafts from path-space candidate pools before likelihood construction, eliminating redundant paths that siphon unique reads from annotated isoforms and substantially accelerating ONT solving.
- **Clean refit after zero-unique rejected novel candidates**: in reference-guided loci, drop unannotated candidates with zero uniquely compatible reads that fail identification and perform one clean mixture refit on the remaining support, preserving exact mass conservation, optimality certificates, and profile-likelihood intervals.
- **Subordinate near-annotated end deduplication**: mirror inward fragment suppression by absorbing subordinate unannotated same-chain end-variants strictly within `--end-min-dist` (default 100 bp) of an already-reported annotated transcript (conserving 100% of reported counts/thetas in both single-sample and cohort modes), while preserving dominant shifted ends with greater read support.
- **Witnessed-chain cap fix & modern ONT complexity-cap tuning**: prevent `--candidates observed-chain` / `observed` from inheriting `--over-cap-lambda-scale`, and tune the contemporary ONT (`--preset ont` / `ont-drna`) over-cap complexity scale from `16` to `4` (keeping `16` for legacy high-truncation ONT and `1` for PacBio).

## 0.1.1 (2026-12-21)

- **Split library and CLI crates for crates.io**: `isobath` is now a pure Rust library crate (re-exporting the core `isobath-*` subcrates and high-level assembly/cohort/calibration/prior APIs without a global allocator), while `isobath-cli` provides the `isobath` binary with `mimalloc` (`cargo install isobath-cli`).
- Published the full workspace crate suite (`isobath-graph`, `isobath-reads`, `isobath-likelihood`, `isobath-locus`, `isobath-solve`, `isobath-eval`, `isobath-sim`, `isobath`, `isobath-cli`) to crates.io.

## 0.1.0 (2026-12-20)

Initial public release of `isobath` — joint catalog-free long-read transcript discovery, adaptive boundary placement, and abundance estimation in a splice-graph path mixture.

### Core modeling & inference
- **Joint path-space mixture modeling** via exact dynamic-programming column generation (pricing oracle) over the combinatorial splice-graph path space, paired with EM abundance estimation and BIC support selection (`isobath assemble`, `build-loci`, `solve-loci`).
- **Adaptive Bayesian endpoint placement** (`--end-anchor bayes`) with directional endpoint-overhang clipping and motif-gated junction correction.
- **Ambiguity-family reporting and profile-likelihood intervals** (`--intervals`), certifying individually identified transcripts versus indistinguishable isoform equivalence classes and reporting conditional 95% profile-likelihood intervals (`theta_lo`, `theta_hi`).
- **Dual structural priors & in-sample self-training**: embedded 36-feature GBDT priors for reference-guided (`embedded-r4`) and pure annotation-free (`embedded-denovo`) discovery, plus pure-Rust in-sample GTF self-withholding (`--novel-prior self` / `isobath train-prior`) for non-human species or custom libraries.
- **Multi-sample & cross-platform cohort inference** (`isobath solve-cohort` / `cohort`) with replicate-aware joint path support and per-sample abundances (`--samples <TSV>` or repeated `-l`/`-n`).

### Alignment compatibility, CLI UX & reliability
- **Broad spliced-aligner support**: ingests both `XS:A` (Spearfish, STAR, HISAT2, uLTRA) and `ts:A` (minimap2) splice-strand tags, with dedicated presets for PacBio HiFi/Kinnex/Iso-Seq (`-p pacbio`), ONT cDNA (`-p ont`), and stranded ONT direct RNA (`-p ont-drna`).
- **Crash-safe transactional output publication** with BLAKE3 output provenance manifests (`assembly.manifest.json`), `Ctrl-C`/SIGTERM staging cleanup, automatic stale computing-lock recovery, and explicit `isobath recover`.
- **Fast pre-flight validation & built-in self-test**: header-only BAM/FASTA/GTF sanity checks (`@HD SO:coordinate`, `.fai`, UCSC/Ensembl contig naming, strand tags) and `isobath doctor` end-to-end verification.
- **High-throughput parallel execution**: shared Rayon + parallel BGZF decompression thread budget (`-t`), `zlib-rs` SIMD gzip I/O, and `mimalloc` global allocator.
