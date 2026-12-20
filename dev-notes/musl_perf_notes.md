# Static `musl` Build Performance Notes (2026-12-20)

This note records the benchmark and `perf` profiling results comparing dynamic `glibc` and static `musl` builds of `isobath v0.1.0`, along with the remaining avoidable `musl` overhead to investigate in a future optimization pass.

## Benchmark Summary (16 threads, warm page cache, full-human UHRR)

### ONT R10 cDNA (`uhrr_cdna_rep1.bam`, 3.38M reads)
| Variant | Wall | Build | Solve | User CPU | Sys CPU | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| `glibc` (system allocator) | 51.68s | 25.48s | 25.40s | 372.0s | 2.3s | 2.05 GB |
| `glibc + mimalloc` | **49.10s** | 24.33s | 23.99s | 352.0s | 2.0s | 1.89 GB |
| `musl` (default `mallocng`) | 466.63s | 60.43s | 405.37s | 1,139.2s | 5,625.1s | 1.29 GB |
| `musl + mimalloc` (`x86-64`) | 51.73s | 25.13s | 25.80s | 371.5s | 2.0s | 1.84 GB |
| `musl + mimalloc` (`x86-64-v3`) | 50.99s | 25.48s | 24.58s | 355.1s | 2.0s | 1.86 GB |

### PacBio Kinnex (`uhrr_kinnex_rep1.aln.bam`, 6.16M reads)
| Variant | Wall | Build | Solve | User CPU | Sys CPU | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| `glibc` (system allocator) | 47.66s | 26.35s | 20.38s | 277.4s | 3.4s | 2.28 GB |
| `glibc + mimalloc` (`x86-64`) | 45.30s | 24.22s | 20.15s | 279.6s | 2.0s | 2.44 GB |
| `glibc + mimalloc` (`x86-64-v3`) | 44.99s | 24.40s | 19.62s | 272.8s | 2.0s | — |
| `glibc + mimalloc` (`x86-64-v3` + `flate2/zlib-rs`) | **43.62s** | **23.47s** | **19.24s** | **271.0s** | **1.9s** | — |
| `musl + mimalloc` (`x86-64`) | 48.87s | 25.53s | 22.39s | 294.4s | 2.0s | 2.42 GB |
| `musl + mimalloc` (`x86-64-v3`) | 47.79s | 25.74s | 21.09s | 281.1s | 2.1s | 2.39 GB |

*(Switching `flate2` from `miniz_oxide` to `zlib-rs` saved 1.37s / 3.0% on PacBio Kinnex with zero new dependencies.)*

## What Caused the Remaining ~4–7% `musl + mimalloc` Slowdown

`perf record -F 199 -e cycles:u` on PacBio Kinnex (both binaries built with `-C target-cpu=x86-64-v3`):
- `glibc + mimalloc (v3)`: 1,204.5B cycles (44.99s wall: `build` 24.40s, `solve` 19.62s)
- `musl + mimalloc (v3)`: 1,247.1B cycles (48.10s wall: `build` 25.80s, `solve` 21.30s)

Because `rust-std-x86_64-unknown-linux-musl` links a precompiled generic `x86-64` `libc.a`, two symbol groups account for essentially all of the difference:

1. **`musl` `libm` (`expm1`, `log1p`, `log`, `exp`) — 5.24% of `musl` cycles vs. <0.5% each in `glibc` (~+1.68s in `solve`)**
   - `expm1` (2.29%), `log1p` (1.49%), `log` (0.95%), `exp` (0.51%) in `musl`.
   - Hot call sites: `crates/isobath-likelihood/src/lib.rs` (lines 102–234: `exp_window_mass`, `exp_sum_cdf`, `exp_cross_mass`, `exp_rectangle_mass`) and `crates/isobath-solve/src/lib.rs` (lines 475, 504: `ln_1p` in `concave_line_step_affected`).
   - `glibc` dispatches AVX2/FMA assembly via `libm.so.6`; `musl` runs portable scalar C.
   - Also produces tiny 1-ULP (`1e-8`) differences in `assigned_read_count` on ~16/250,000 GTF lines (zero structural transcript/exon differences).

2. **`musl` `memcpy` (1.90%) + `memcmp` (1.64%) — 3.54% of `musl` cycles vs. 0.82% in `glibc` (~+1.40s in `build`)**
   - `glibc` dispatches `__memmove_avx512_unaligned_erms` (0.82%) and AVX2 `memcmp` (<0.5%) via GNU IFUNCs.
   - `musl` uses a 1-byte-at-a-time C loop for `memcmp` and a generic prebuilt `memcpy`, hit by `std` slice copies (`Vec::clone`, `copy_from_slice`) and `HashMap<Vec<...>>` equality (`<[T] as PartialEq>::eq`).

## Candidate Follow-ups to Investigate Later

1. **Pure-Rust FMA `libm` (`pxfm` or `rlx-libm`)**:
   - `pxfm` (`0.2.x`, BSD-3-Clause / Apache-2.0, zero deps, MSRV 1.85, ≤0.5 ULP) or `rlx-libm` (pure-Rust port of glibc 2.43 FMA `libm`) at the ~20 hot call sites in `isobath-likelihood` and `isobath-solve`.
   - Expected impact: recovers ~1.5s on `musl` (most of the `solve` delta) and makes floating-point outputs bit-identical across `glibc`, `musl`, and `macOS`.
2. **`memcpy`/`memmove`/`memcmp` on `musl`**:
   - Investigate either linking LLVM's `llvm-libc` / BSD AVX2 `memcmp`/`memcpy` via `-Wl,--wrap=...` on `x86_64-unknown-linux-musl` (with thorough fuzz/unit tests for overlap and signed-byte semantics) or reducing `Vec` clones / `HashMap<Vec<...>>` comparisons in `build-loci` and `solve-loci` directly (which benefits all targets).
3. **Optional `manylinux_2_28` (`glibc 2.28`) Linux tarball**:
   - If users want a zero-overhead standalone Linux binary without Bioconda/Cargo, adding an `x86_64-unknown-linux-gnu` build inside a `glibc 2.28` container recovers 100% of host `glibc` IFUNC performance.
