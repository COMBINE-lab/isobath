//! End-to-end determinism and gzip staging tests for the `isobath` CLI binary.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn temp_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "isobath_cli_test_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn assemble_is_byte_identical_across_thread_counts() {
    let root = workspace_root();
    let mini = root.join("examples/mini");
    let bam = mini.join("reads.bam");
    let gtf = mini.join("annotation.gtf");
    let genome = mini.join("genome.fa");
    let bin = env!("CARGO_BIN_EXE_isobath");

    let dir = temp_dir("det");
    for (label, threads) in [("t1", "1"), ("t8", "8")] {
        let out = dir.join(label);
        let status = Command::new(bin)
            .args([
                "assemble",
                "-b", bam.to_str().unwrap(),
                "-g", gtf.to_str().unwrap(),
                "-r", genome.to_str().unwrap(),
                "-p", "ont",
                "-o", out.to_str().unwrap(),
                "-t", threads,
                "-q",
            ])
            .status()
            .expect("spawn isobath assemble");
        assert!(status.success(), "isobath assemble -t {threads} failed");
    }

    for fname in [
        "assembly.gtf",
        "assembly.identified.gtf",
        "assembly.all_members.gtf",
        "assembly.counts.tsv",
        "assembly.abundance.tsv",
        "assembly.identify.tsv",
        "assembly.families.tsv",
    ] {
        let a = fs::read(dir.join("t1").join(fname)).unwrap();
        let b = fs::read(dir.join("t8").join(fname)).unwrap();
        assert_eq!(a, b, "thread-count mismatch (-t 1 vs -t 8) in {fname}");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn standalone_build_loci_gz_output_is_gzip_compressed() {
    let root = workspace_root();
    let mini = root.join("examples/mini");
    let bam = mini.join("reads.bam");
    let gtf = mini.join("annotation.gtf");
    let genome = mini.join("genome.fa");
    let bin = env!("CARGO_BIN_EXE_isobath");

    let dir = temp_dir("gz");
    let out = dir.join("mini.loci.jsonl.gz");
    let status = Command::new(bin)
        .args([
            "build-loci",
            "-b", bam.to_str().unwrap(),
            "-g", gtf.to_str().unwrap(),
            "-r", genome.to_str().unwrap(),
            "-p", "pacbio",
            "-o", out.to_str().unwrap(),
            "-t", "2",
            "-q",
        ])
        .status()
        .expect("spawn isobath build-loci");
    assert!(status.success(), "isobath build-loci failed");
    let bytes = fs::read(&out).unwrap();
    assert!(
        bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b,
        "standalone build-loci .gz output must be gzip-compressed (got magic {:?})",
        &bytes[..bytes.len().min(4)]
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn solve_cohort_is_byte_identical_across_thread_counts() {
    let root = workspace_root();
    let mini = root.join("examples/mini");
    let bam = mini.join("reads.bam");
    let gtf = mini.join("annotation.gtf");
    let genome = mini.join("genome.fa");
    let bin = env!("CARGO_BIN_EXE_isobath");

    let dir = temp_dir("cohort_det");
    let l1 = dir.join("s1.loci.jsonl.gz");
    let l2 = dir.join("s2.loci.jsonl.gz");
    for (preset, out) in [("ont", &l1), ("pacbio", &l2)] {
        let status = Command::new(bin)
            .args([
                "build-loci",
                "-b", bam.to_str().unwrap(),
                "-g", gtf.to_str().unwrap(),
                "-r", genome.to_str().unwrap(),
                "-p", preset,
                "-o", out.to_str().unwrap(),
                "-t", "2",
                "-q",
            ])
            .status()
            .expect("spawn isobath build-loci");
        assert!(status.success(), "build-loci {preset} failed");
    }

    let loci_arg = format!("{},{}", l1.display(), l2.display());
    for (tag, tau) in [("tau0", "0.0"), ("tau5", "5.0")] {
        for (label, threads) in [("t1", "1"), ("t4", "4")] {
            let prefix = dir.join(format!("{tag}_{label}"));
            let status = Command::new(bin)
                .args([
                    "-t", threads,
                    "-q",
                    "solve-cohort",
                    "-l", &loci_arg,
                    "-n", "s1,s2",
                    "--replicate-coupling", tau,
                    "-o", prefix.to_str().unwrap(),
                ])
                .status()
                .expect("spawn isobath solve-cohort");
            assert!(status.success(), "solve-cohort {tag} -t {threads} failed");
        }
        for ext in [
            "gtf",
            "id.gtf",
            "counts_matrix.tsv",
            "member_counts_matrix.tsv",
            "theta_matrix.tsv",
            "cohort_identify.tsv",
            "calibration.tsv",
        ] {
            let a = fs::read(dir.join(format!("{tag}_t1.{ext}"))).unwrap();
            let b = fs::read(dir.join(format!("{tag}_t4.{ext}"))).unwrap();
            assert_eq!(a, b, "solve-cohort thread-count mismatch ({tag}, -t 1 vs -t 4) in .{ext}");
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn assemble_in_memory_matches_write_loci_and_disk_solve_byte_for_byte() {
    let root = workspace_root();
    let mini = root.join("examples/mini");
    let bam = mini.join("reads.bam");
    let gtf = mini.join("annotation.gtf");
    let genome = mini.join("genome.fa");
    let bin = env!("CARGO_BIN_EXE_isobath");

    let dir = temp_dir("inmem");
    let out_mem = dir.join("mem");
    let out_disk = dir.join("disk");

    let st_mem = Command::new(bin)
        .args([
            "assemble",
            "-b", bam.to_str().unwrap(),
            "-g", gtf.to_str().unwrap(),
            "-r", genome.to_str().unwrap(),
            "-p", "pacbio",
            "-o", out_mem.to_str().unwrap(),
            "-t", "4",
            "-q",
        ])
        .status()
        .expect("spawn in-memory assemble");
    assert!(st_mem.success());
    assert!(
        !out_mem.join("assembly.loci.jsonl.gz").exists(),
        "default in-memory assemble must not leave assembly.loci.jsonl.gz on disk"
    );

    let st_disk = Command::new(bin)
        .args([
            "assemble",
            "-b", bam.to_str().unwrap(),
            "-g", gtf.to_str().unwrap(),
            "-r", genome.to_str().unwrap(),
            "-p", "pacbio",
            "--write-loci",
            "-o", out_disk.to_str().unwrap(),
            "-t", "4",
            "-q",
        ])
        .status()
        .expect("spawn --write-loci assemble");
    assert!(st_disk.success());
    assert!(
        out_disk.join("assembly.loci.jsonl.gz").exists(),
        "--write-loci must write assembly.loci.jsonl.gz"
    );

    for fname in ["assembly.gtf", "assembly.counts.tsv", "assembly.abundance.tsv"] {
        assert_eq!(
            fs::read(out_mem.join(fname)).unwrap(),
            fs::read(out_disk.join(fname)).unwrap(),
            "in-memory vs --write-loci mismatch in {fname}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn binary_loci_roundtrip_and_solve_cohort_match_jsonl_byte_for_byte() {
    let root = workspace_root();
    let mini = root.join("examples/mini");
    let bam = mini.join("reads.bam");
    let gtf = mini.join("annotation.gtf");
    let genome = mini.join("genome.fa");
    let bin = env!("CARGO_BIN_EXE_isobath");

    let dir = temp_dir("bin_loci");
    let mut json_files = Vec::new();
    let mut bin_files = Vec::new();
    let mut zst_files = Vec::new();
    for (idx, preset) in [("s1", "ont"), ("s2", "pacbio")] {
        let jpath = dir.join(format!("{idx}_json.loci.jsonl.gz"));
        let bpath = dir.join(format!("{idx}_bin.loci.bin"));
        let zpath = dir.join(format!("{idx}_zst.loci.bin.zst"));
        for out in [&jpath, &bpath, &zpath] {
            let status = Command::new(bin)
                .args([
                    "build-loci",
                    "-b", bam.to_str().unwrap(),
                    "-g", gtf.to_str().unwrap(),
                    "-r", genome.to_str().unwrap(),
                    "-p", preset,
                    "-o", out.to_str().unwrap(),
                    "-t", "2",
                    "-q",
                ])
                .status()
                .expect("spawn isobath build-loci");
            assert!(status.success(), "build-loci {} failed", out.display());
        }
        let bbytes = fs::read(&bpath).unwrap();
        assert!(
            bbytes.starts_with(b"ISOBATH_BIN1"),
            "expected ISOBATH_BIN1 magic header in {}",
            bpath.display()
        );
        let zbytes = fs::read(&zpath).unwrap();
        assert!(
            zbytes.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]),
            "expected zstd magic header in {}",
            zpath.display()
        );
        json_files.push(jpath.to_str().unwrap().to_string());
        bin_files.push(bpath.to_str().unwrap().to_string());
        zst_files.push(zpath.to_str().unwrap().to_string());
    }

    let pref_json = dir.join("cohort_json");
    let pref_bin = dir.join("cohort_bin");
    let pref_zst = dir.join("cohort_zst");
    for (loci_arg, pref) in [
        (json_files.join(","), &pref_json),
        (bin_files.join(","), &pref_bin),
        (zst_files.join(","), &pref_zst),
    ] {
        let status = Command::new(bin)
            .args([
                "-t", "4",
                "-q",
                "solve-cohort",
                "-l", &loci_arg,
                "-n", "s1,s2",
                "-o", pref.to_str().unwrap(),
            ])
            .status()
            .expect("spawn isobath solve-cohort");
        assert!(status.success(), "solve-cohort {} failed", pref.display());
    }

    for ext in [
        "gtf",
        "id.gtf",
        "counts_matrix.tsv",
        "member_counts_matrix.tsv",
        "theta_matrix.tsv",
        "cohort_identify.tsv",
        "calibration.tsv",
    ] {
        let j = fs::read(dir.join(format!("cohort_json.{ext}"))).unwrap();
        assert_eq!(
            j,
            fs::read(dir.join(format!("cohort_bin.{ext}"))).unwrap(),
            ".loci.bin vs .loci.jsonl.gz solve-cohort mismatch in .{ext}"
        );
        assert_eq!(
            j,
            fs::read(dir.join(format!("cohort_zst.{ext}"))).unwrap(),
            ".loci.bin.zst vs .loci.jsonl.gz solve-cohort mismatch in .{ext}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}
