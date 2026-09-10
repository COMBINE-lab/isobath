# Crate inclusion policy

1. Prefer an established, actively maintained crate over in-house code whenever one covers the need.
   "Established" means widely depended upon, recent releases, and a responsive issue tracker.
2. Every dependency is listed in `crate_manifest.md` with its purpose, version pin, and the
   alternatives considered. Adding a crate requires a one-line justification there.
3. When several good crates exist, do not pick unilaterally: ask the project owner and record the
   decision in the manifest.
4. Write in-house code only when no crate fits, and record why in the manifest.
5. Pin exact versions in the committed `Cargo.lock`; run `cargo deny check` for licenses and
   advisories; pin the toolchain in `rust-toolchain.toml`.
6. Python is permitted only for prototype instruments that are not part of the shipped tool
   (Gurobi MIP oracle, evaluation glue, plots). Rust and Python exchange data as Parquet.
