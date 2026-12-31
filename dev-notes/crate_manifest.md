# Crate manifest

Decisions confirmed by the project owner on 2026-09-05 unless noted. Versions are the latest on
crates.io on that date; the committed `Cargo.lock` is authoritative.

| Need | Crate (version) | Alternatives considered | Decision / note |
|---|---|---|---|
| BAM/SAM/CRAM, GTF/GFF, BGZF | `noodles` 0.116 | rust-htslib | noodles: pure Rust, owner preference |
| FASTQ/FASTA | `paraseq` 0.5 | needletail | owner chose paraseq (parallel-first) |
| Alignment generation (Gate 2) | `rammap` (in-house mapper) | minimap2 CLI | prototype consumes existing BAMs |
| Per-locus DAG, topo order | `petgraph` 0.8 | custom CSR DAG | owner chose petgraph; revisit only if profiling demands |
| Dense numerics | `ndarray` 0.17, `ndarray-stats` 0.7 | faer, nalgebra | owner chose ndarray |
| Sparse matrices | `sprs` 0.11 | | pairs with ndarray |
| Parallelism | `rayon` 1.12 | | de facto standard |
| CLI | `clap` 4 (derive) | | de facto standard |
| Serialization | `serde` 1 | | de facto standard |
| Binary locus streaming (`.loci.bin`) | `postcard` 1.2 | bincode | postcard: actively maintained, MIT/Apache-2.0, native serde + ZigZag varints (compact without gzip); bincode v3 has maintenance/ecosystem churn |
| Fast binary locus compression (`.zst`) | `zstd` 0.14 | lz4_flex, flate2 | zstd level 1: BSD-3-Clause, 3.3× ratio on `.loci.bin` (2× smaller than `.loci.jsonl.gz`) at ~660 MB/s compress / >1.5 GB/s decompress |
| Interchange with Python | `arrow` 59, `parquet` 59 | | |
| Interval overlap | `rust-lapper` 2.0-beta / `coitrees` 0.4 | | **undecided**: ask before first use |
| Logging | `tracing` 0.1 | log | |
| Errors | `anyhow` 1, `thiserror` 2 | | |
| Hashing | `rustc-hash` 2 | ahash | fast non-cryptographic; either is fine |
| Property tests | `proptest` 1 | quickcheck | |
| Pricing automaton over u32 segment ids | in-house trie | aho-corasick, daachorse | byte-oriented crates do not match on u32 symbols; small custom trie justified |
