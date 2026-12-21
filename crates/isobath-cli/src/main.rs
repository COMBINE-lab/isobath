//! Command-line entrypoint for `isobath`.
//!
//! All core modeling, locus construction, path-space inference, and orchestration live in the
//! `isobath` library crate; this thin binary crate wires the global allocator (`mimalloc` by
//! default) and delegates execution to [`isobath::run_cli_with_allocator`].

#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn allocator_name() -> &'static str {
    #[cfg(feature = "mimalloc")]
    {
        "mimalloc"
    }
    #[cfg(not(feature = "mimalloc"))]
    {
        "system"
    }
}

fn main() {
    if let Err(err) = isobath::run_cli_with_allocator(allocator_name()) {
        isobath::ui::print_error(&err);
        std::process::exit(1);
    }
}
