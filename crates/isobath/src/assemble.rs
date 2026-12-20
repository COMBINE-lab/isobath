//! One transaction for graph construction and inference, with the same defaults
//! and validation as the advanced build-loci and solve-loci commands.
use std::ffi::OsString;
use std::path::{Path,PathBuf};
use std::time::Instant;
use clap::{Parser,ValueEnum};
use serde_json::json;

#[derive(ValueEnum,Debug,Clone,Copy,PartialEq,Eq,serde::Serialize)]
#[serde(rename_all="kebab-case")]
pub enum Preset { Pacbio, Ont, R4Pacbio, R4Ont }

impl Preset {
    fn is_ont(self) -> bool { matches!(self, Preset::Ont | Preset::R4Ont) }
    fn is_r4(self) -> bool { matches!(self, Preset::R4Pacbio | Preset::R4Ont) }
}

#[derive(clap::Args,Debug,Clone,serde::Serialize)]
pub struct Args {
    /// Coordinate-sorted genome-aligned long RNA reads.
    #[arg(long)] pub bam: PathBuf,
    /// Reference transcript annotation in GTF format (omit for annotation-free de novo assembly).
    #[arg(long)] pub gtf: Option<PathBuf>,
    /// Reference FASTA, with its .fai index.
    #[arg(long)] pub genome: PathBuf,
    /// Output directory; publishes assembly.* and assembly.manifest.json together.
    #[arg(long)] pub out_dir: PathBuf,
    /// Development-selected platform settings; explicit options override the preset.
    #[arg(long,value_enum)] pub preset: Option<Preset>,
    /// Optional strand orientation override for libraries without ts/poly(A) tags (e.g. direct RNA).
    #[arg(long,value_enum)] pub library_orientation: Option<crate::build_loci::LibraryOrientation>,
    /// Override the solve-loci penalty multiplier; comma-separated values run a sweep.
    #[arg(long)] pub lambda: Option<String>,
    /// Maximum simultaneous locus solves; 0 uses the existing thread budget.
    #[arg(long)] pub locus_jobs: Option<usize>,
    /// Override the solve-loci endpoint-cell jitter strength.
    #[arg(long)] pub cell_jitter_alpha: Option<f64>,
    /// Override the build-loci directional endpoint-overhang tolerance.
    #[arg(long)] pub end_overhang_tol: Option<i64>,
    /// Optional correction tolerance for both raw intron boundaries; zero disables.
    #[arg(long)] pub junction_correction_tol:Option<i64>,
    /// Raw target/source junction support ratio (must exceed one).
    #[arg(long)] pub junction_correction_ratio:Option<f64>,
    /// Override the build-loci annotation-preferred snap tolerance (bp). The presets set this
    /// platform-specifically (PacBio 2, ONT 10): precise PacBio junctions snap only within 2 bp of a
    /// distinct annotated site, while imprecise ONT junctions benefit from a 10 bp snap.
    #[arg(long)] pub annot_snap_tol:Option<i64>,
    /// Override the solve-loci novel-isoform prior (`embedded-r4`, `embedded-denovo`, `embedded`,
    /// `self`, `none`, or a JSON model path). Defaults to `embedded-r4` (guided) or `embedded-denovo`
    /// (annotation-free) under R4 presets. `self` trains a sample-native 36-feature GBDT via 20%
    /// in-sample GTF self-withholding (requires `--gtf`).
    #[arg(long)] pub novel_prior: Option<String>,
    /// Override whether fitted graph endpoints receive ancillary coordinate refinement.
    #[arg(long,action=clap::ArgAction::Set)] pub refine_ends: Option<bool>,
    /// Override conditional profile-interval reporting (can substantially increase runtime).
    #[arg(long,action=clap::ArgAction::Set)] pub intervals: Option<bool>,
}

fn append(path: &Path, suffix: &str) -> PathBuf {
    let mut name=path.as_os_str().to_os_string();name.push(suffix);PathBuf::from(name)
}

impl Args {
    fn stages(&self) -> anyhow::Result<(crate::build_loci::Args,crate::solve_loci::Args)> {
        let prefix=self.out_dir.join("assembly");
        let loci=append(&prefix, if self.preset.is_some_and(Preset::is_r4) { ".loci.jsonl.gz" } else { ".loci.jsonl" });
        let stats=append(&prefix,".loci.stats.tsv");
        let mut build:Vec<OsString>=vec!["isobath".into(),"build-loci".into(),"--bam".into(),
            self.bam.clone().into_os_string(),
            "--genome".into(),self.genome.clone().into_os_string(),"--out".into(),
            loci.clone().into_os_string(),"--stats".into(),stats.into_os_string()];
        if let Some(gtf)=&self.gtf {
            build.extend(["--gtf".into(),gtf.clone().into_os_string()]);
        } else {
            build.extend(["--discover-novel-loci".into(),"true".into(),
                "--min-novel-locus-reads".into(),"2".into()]);
        }
        if let Some(ori)=self.library_orientation {
            let s = match ori {
                crate::build_loci::LibraryOrientation::Unstranded => "unstranded",
                crate::build_loci::LibraryOrientation::Forward => "forward",
            };
            build.extend(["--library-orientation".into(),s.into()]);
        }
        // R3 candidate-17 build-recipe reconciliation (session_01UyD99MEyhUiF3NSYG9xbg5): the shipped
        // build recipe is the R2 recipe (PacBio --end-overhang-tol 50; ONT --end-overhang-tol 20
        // --junction-correction-tol 10), which the prespecified A-vs-B rule selected over the
        // annot-snap-only build (recipe B beat A on sim_val by more than 0.005 on PacBio HQ r1 and both
        // ONT panels). junction-correction-ratio 5.0 is the compiled default; it is made explicit here
        // to match the recorded R2 build vectors. All remain overridable (the r2dev_16 legacy recipe
        // sets --end-overhang-tol/jc-tol explicitly alongside --end-anchor legacy).
        let overhang=self.end_overhang_tol.or(self.preset.map(|p|if p.is_ont() {20}else{50}));
        if let Some(value)=overhang {build.extend(["--end-overhang-tol".into(),value.to_string().into()]);}
        let junction=self.junction_correction_tol.or(self.preset.map(|p|if p.is_ont() || p==Preset::R4Pacbio {10}else{0}));
        let ratio=self.junction_correction_ratio.or(self.preset.map(|_|5.0));
        let annot_snap=self.annot_snap_tol.or(self.preset.map(|p|if p.is_ont() {10}else{2}));
        for (name,value) in [("--junction-correction-tol",junction.map(|v|v.to_string())),
            ("--junction-correction-ratio",ratio.map(|v|v.to_string())),
            ("--annot-snap-tol",annot_snap.map(|v|v.to_string()))] {
            if let Some(value)=value {build.extend([name.into(),value.into()]);}
        }
        if let Some(p)=self.preset {
            if p.is_r4() {
                build.extend(["--end-anchor".into(),"bayes".into(),
                    "--seq-meta".into(),"true".into()]);
                if self.gtf.is_some() {
                    build.extend(["--discover-novel-loci".into(),"true".into()]);
                }
                if p == Preset::R4Pacbio {
                    build.extend(["--junction-correction-motif-gated".into(),"true".into(),
                        "--junction-correction-canonical-ratio".into(),"20".into()]);
                }
            } else {
                build.extend(["--end-anchor".into(),
                    if p==Preset::Pacbio {"read-anchored"} else {"ont-anchored"}.into()]);
            }
        }
        let mut solve:Vec<OsString>=vec!["isobath".into(),"solve-loci".into(),"--loci".into(),
            loci.into_os_string(),"--out".into(),prefix.into_os_string()];
        // The over-cap λ0 multiplier is applied only in loci solved by column generation above the
        // path cap. The R2 presets set it platform-specifically (PacBio 1, ONT 16): ONT above-cap
        // loci over-call via column generation, so a stronger penalty there restores precision, while
        // PacBio above-cap novels are real and must not be penalised. --novel-prior defaults to the
        // embedded model for both platforms (solve-loci default), so it need not be set here.
        // The annotation-aware identification threshold (r2dev_16) is baked into both presets at the
        // conservative setting: --annotated-delta-scale 0.5 --annotated-unique-read true (the
        // precision-preserving frontier point; the unique-read gate holds dormant/decoy annotations
        // out). It is also the solve-loci compiled default, so the presets only make it explicit.
        let default_lambda = if self.gtf.is_none() { "16" } else { "64" };
        for (name,value) in [("--lambda",self.lambda.clone().or(self.preset.map(|_|default_lambda.to_string()))),
            ("--locus-jobs",self.locus_jobs.map(|v|v.to_string())),
            ("--cell-jitter-alpha",self.cell_jitter_alpha.or(self.preset.map(|_|0.4)).map(|v|v.to_string())),
            ("--over-cap-lambda-scale",self.preset.map(|p|if p.is_ont() {16.0}else{1.0}).map(|v|v.to_string())),
            ("--annotated-delta-scale",self.preset.map(|_|0.5).map(|v|v.to_string())),
            ("--annotated-unique-read",self.preset.map(|_|true).map(|v|v.to_string())),
            ("--refine-ends",self.refine_ends.or(self.preset.map(|_|false)).map(|v|v.to_string())),
            ("--intervals",self.intervals.or(self.preset.map(|_|false)).map(|v|v.to_string()))] {
            if let Some(value)=value {solve.extend([name.into(),value.into()]);}
        }
        // R3 candidate-17 end model (solve side): PacBio read-anchored candidate-first observed pool
        // with alpha-end 1e-6 (the recorded run_06b vector); ONT ont-anchored known-chain ends at
        // k_ont 5 / eps 0.10 (novel ends graph-derived, the solve default). Over-cap scale (PacBio 1,
        // ONT 16) is already set above.
        if let Some(p)=self.preset {
            match p {
                Preset::Pacbio => solve.extend(["--end-anchor".into(),"read-anchored".into(),
                    "--candidates".into(),"observed".into(),"--alpha-end".into(),"1e-6".into()]),
                Preset::Ont => solve.extend(["--end-anchor".into(),"ont-anchored".into(),
                    "--k-ont".into(),"5".into(),"--eps-ont".into(),"0.10".into(),"--catalog-tier".into(),"on".into()]),
                Preset::R4Pacbio => {
                    solve.extend(["--end-anchor".into(),"bayes".into(),
                        "--bayes-target".into(),"adaptive".into(),
                        "--phase-junction-pairs".into(),"true".into(),
                        "--catalog-tier".into(),"off".into()]);
                    if self.gtf.is_none() {
                        solve.extend(["--candidates".into(),"auto".into()]);
                    } else {
                        solve.extend(["--candidates".into(),"observed-chain".into()]);
                    }
                }
                Preset::R4Ont => {
                    solve.extend(["--end-anchor".into(),"bayes".into(),
                        "--bayes-target".into(),"adaptive".into(),
                        "--phase-junction-pairs".into(),"true".into(),
                        "--catalog-tier".into(),"off".into()]);
                    if self.gtf.is_none() {
                        solve.extend(["--candidates".into(),"auto".into()]);
                    }
                }
            }
        }
        if self.novel_prior.as_deref() == Some("self") {
            anyhow::ensure!(
                self.gtf.is_some(),
                "--novel-prior self requires --gtf; for annotation-free assembly use --novel-prior embedded-denovo"
            );
        }
        let novel_prior_resolved = self.novel_prior.clone().or_else(|| {
            self.preset.and_then(|p| {
                if p.is_r4() {
                    Some(if self.gtf.is_none() { "embedded-denovo" } else { "embedded-r4" }.to_string())
                } else {
                    None
                }
            })
        });
        if let Some(value) = novel_prior_resolved {
            solve.extend(["--novel-prior".into(), value.into()]);
        }
        let crate::Cmd::BuildLoci(build)=crate::Cli::try_parse_from(build)?.cmd else {unreachable!()};
        let crate::Cmd::SolveLoci(solve)=crate::Cli::try_parse_from(solve)?.cmd else {unreachable!()};
        build.validate()?;solve.validate()?;
        Ok((build,solve))
    }

    pub fn validate(&self) -> anyhow::Result<()> {self.stages().map(|_|())}
}

pub fn run(args:Args,force:bool,invocation:serde_json::Value) -> anyhow::Result<()> {
    let (mut build,mut solve)=args.stages()?;
    let metadata=json!({"command":"assemble","invocation":invocation,"resolved_options":args,
        "build_resolved_options":build,"solve_resolved_options":solve});
    let mut transaction=crate::transaction::Transaction::new(&solve.out,true,force,metadata)?;
    let mut inputs=vec![build.bam.clone(),args.genome.clone(),append(&args.genome,".fai")];
    if let Some(gtf)=&build.gtf { inputs.push(gtf.clone()); }
    let gzi=append(&args.genome,".gzi");if gzi.exists() {inputs.push(gzi);}
    transaction.record_inputs(&inputs)?;
    solve.out=transaction.stage_prefix();
    let loci_ext = if args.preset.is_some_and(Preset::is_r4) { ".loci.jsonl.gz" } else { ".loci.jsonl" };
    build.out=append(&solve.out, loci_ext);build.stats=append(&solve.out,".loci.stats.tsv");
    solve.loci=build.out.clone();
    transaction.execute(|| {
        let mut self_prior_summary = serde_json::Value::Null;
        let mut train_seconds = 0.0f64;
        if solve.novel_prior == "self" {
            let t_train = Instant::now();
            let self_prior_path = append(&solve.out, ".self_prior.json");
            let tp_args = crate::train_prior::Args {
                bam: args.bam.clone(),
                gtf: args.gtf.clone().expect("validated --gtf for --novel-prior self"),
                genome: args.genome.clone(),
                preset: args.preset.unwrap_or(Preset::R4Ont),
                out: self_prior_path,
                library_orientation: args.library_orientation,
                withhold_frac: 0.20,
                max_negatives: 50_000,
                min_positives: 300,
                seed: 42,
            };
            let outcome = crate::train_prior::train_self_withholding_prior(&tp_args, true)?;
            train_seconds = t_train.elapsed().as_secs_f64();
            if outcome.insufficient_positives {
                tracing::warn!(
                    n_pos = outcome.n_pos,
                    min_positives = tp_args.min_positives,
                    "too few expressed masked positives for --novel-prior self; falling back to embedded-r4"
                );
                solve.novel_prior = "embedded-r4".to_string();
            } else {
                solve.novel_prior = outcome.out_path.to_string_lossy().into_owned();
            }
            self_prior_summary = serde_json::to_value(&outcome)?;
        }
        let started=Instant::now();
        // The combined command uses the declared Rayon budget throughout;
        // decompression is serial so no second pool exceeds that budget.
        let build_summary=crate::build_loci::run(build,0)?;
        let build_seconds=started.elapsed().as_secs_f64();
        let started=Instant::now();
        let solve_summary=crate::solve_loci::run(solve)?;
        Ok(json!({"build":build_summary,"solve":solve_summary,"self_prior":self_prior_summary,
            "stage_seconds":{"train_prior":train_seconds,"build":build_seconds,"solve":started.elapsed().as_secs_f64()}}))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pipeline_inherits_stage_defaults_and_rejects_invalid_overrides() {
        let crate::Cmd::Assemble(mut args)=crate::Cli::try_parse_from(["isobath","assemble",
            "--bam","reads.bam","--gtf","ann.gtf","--genome","ref.fa","--out-dir","demo"]).unwrap().cmd else {unreachable!()};
        let (build,solve)=args.stages().unwrap();
        let crate::Cmd::SolveLoci(default)=crate::Cli::try_parse_from(["isobath","solve-loci",
            "--loci","demo/assembly.loci.jsonl","--out","demo/assembly"]).unwrap().cmd else {unreachable!()};
        assert_eq!(serde_json::to_value(solve).unwrap(),serde_json::to_value(default).unwrap());
        assert_eq!(build.out,PathBuf::from("demo/assembly.loci.jsonl"));
        args.locus_jobs=Some(2);assert_eq!(args.stages().unwrap().1.locus_jobs,2);
        args.cell_jitter_alpha=Some(1.1);assert!(args.validate().is_err());
        args.cell_jitter_alpha=None;args.end_overhang_tol=Some(-1);assert!(args.validate().is_err());
    }

    #[test]
    fn platform_presets_resolve_and_explicit_options_take_precedence() {
        // R3 candidate-17 presets: annot-snap-tol PacBio 2 / ONT 10, over-cap-lambda-scale PacBio 1 /
        // ONT 16, embedded novel prior on (solve default), PLUS the consolidated end model: PacBio
        // read-anchored / candidate-first observed / alpha-end 1e-6; ONT ont-anchored / k_ont 5 /
        // eps 0.10 (novel ends graph-derived). Build-recipe reconciliation: the presets DO inject the
        // R2 build recipe (PacBio overhang 50 / jc-tol 0; ONT overhang 20 / jc-tol 10), which the
        // A-vs-B rule selected over the annot-snap-only build.
        for (preset,annot_snap,over_cap,anchor,is_pb,overhang,jc) in
            [("pacbio",2,1.0,"read-anchored",true,50,0),("ont",10,16.0,"ont-anchored",false,20,10)] {
            let crate::Cmd::Assemble(mut args)=crate::Cli::try_parse_from(["isobath","assemble",
                "--bam","reads.bam","--gtf","ann.gtf","--genome","ref.fa","--out-dir","demo",
                "--preset",preset]).unwrap().cmd else {unreachable!()};
            let (build,solve)=args.stages().unwrap();
            // R2 build recipe: PacBio overhang 50 / jc 0; ONT overhang 20 / jc 10; ratio 5.0.
            assert_eq!((build.end_overhang_tol,build.junction_correction_tol),(overhang,jc));
            assert_eq!(build.junction_correction_ratio,5.0);
            assert_eq!(build.annot_snap_tol,annot_snap);
            assert_eq!(build.end_anchor,anchor);
            assert_eq!(solve.lambda,"64");assert_eq!(solve.cell_jitter_alpha,0.4);
            assert_eq!(solve.over_cap_lambda_scale,over_cap);
            assert_eq!(solve.end_anchor,anchor);
            if is_pb {
                assert_eq!(solve.candidates,"observed");assert_eq!(solve.alpha_end,1e-6);
                assert_eq!(solve.catalog_tier,"off");   // R3 phase-6a: catalog tier OFF for PacBio
            } else {
                assert_eq!(solve.candidates,"auto");assert_eq!((solve.k_ont,solve.eps_ont),(5,0.10));
                assert_eq!(solve.ont_novel_ends,"graph");
                assert_eq!(solve.catalog_tier,"on");    // R3 phase-6a: catalog tier ON for ONT
                assert_eq!(solve.catalog_min_count,2.0);assert_eq!(solve.catalog_min_theta,0.0);
            }
            // r2dev_16: the annotation-aware identification threshold is baked into both presets at the
            // conservative setting a=0.5 with the unique-read gate on.
            assert_eq!(solve.annotated_delta_scale,0.5);assert!(solve.annotated_unique_read);
            // The calibration end reference stays "mode" (r2dev_14 behaviour; nearest was rejected).
            assert_eq!(solve.calib_end_reference,"mode");
            // The embedded novel prior is on for both platforms with the matching identify shift.
            assert_eq!(solve.novel_prior,"embedded");assert!(solve.novel_prior_identify_shift);
            assert!(!solve.refine_ends && !solve.intervals);
            assert_eq!((solve.noise_model.as_str(),solve.identify_noise.as_str()),("graph-walk","graph-walk"));
            // Explicit assemble options override the preset (including the R2 overhang for the legacy recipe).
            args.lambda=Some("128".into());args.cell_jitter_alpha=Some(0.0);
            args.end_overhang_tol=Some(7);args.junction_correction_tol=Some(0);
            args.junction_correction_ratio=Some(9.0);args.refine_ends=Some(true);args.intervals=Some(true);
            args.annot_snap_tol=Some(3);
            let (build,solve)=args.stages().unwrap();
            assert_eq!((build.end_overhang_tol,build.junction_correction_tol),(7,0));
            assert_eq!(build.junction_correction_ratio,9.0);
            assert_eq!(build.annot_snap_tol,3);
            assert_eq!(build.end_anchor,anchor);
            assert_eq!(solve.lambda,"128");assert_eq!(solve.cell_jitter_alpha,0.0);
            // over-cap-lambda-scale, the end anchor and the novel prior remain preset-resolved.
            assert_eq!(solve.over_cap_lambda_scale,over_cap);
            assert_eq!(solve.end_anchor,anchor);
            assert_eq!(solve.novel_prior,"embedded");
            assert!(solve.refine_ends && solve.intervals);
        }
    }

    #[test]
    fn preset_expands_to_the_same_resolved_args_as_the_explicit_pipeline() {
        // Item 1 acceptance: the `pacbio`/`ont` presets resolve to exactly the explicit two-stage
        // build-loci/solve-loci argument vectors the shipped evaluation used (run_06b.sh + R2 overhang
        // for PacBio; phase-5b guards.sh + R2 overhang/jc for ONT — the R2 build recipe selected by the
        // A-vs-B rule). Any drift between the shipped preset and the measured pipeline fails here.
        for (preset,annot_snap,over_cap,anchor,overhang,jc) in
            [("pacbio","2","1","read-anchored","50","0"),("ont","10","16","ont-anchored","20","10")] {
            let crate::Cmd::Assemble(args)=crate::Cli::try_parse_from(["isobath","assemble",
                "--bam","reads.bam","--gtf","ann.gtf","--genome","ref.fa","--out-dir","demo",
                "--preset",preset]).unwrap().cmd else {unreachable!()};
            let (build,solve)=args.stages().unwrap();
            // The explicit build-loci command vector: R2 build recipe + the platform end anchor.
            let crate::Cmd::BuildLoci(exp_build)=crate::Cli::try_parse_from(["isobath","build-loci",
                "--bam","reads.bam","--gtf","ann.gtf","--genome","ref.fa",
                "--out","demo/assembly.loci.jsonl","--stats","demo/assembly.loci.stats.tsv",
                "--end-overhang-tol",overhang,"--junction-correction-tol",jc,
                "--junction-correction-ratio","5","--annot-snap-tol",annot_snap,
                "--end-anchor",anchor]).unwrap().cmd
                else {unreachable!()};
            // The explicit solve-loci command vector, with the per-platform end model appended.
            let mut sv:Vec<&str>=vec!["isobath","solve-loci",
                "--loci","demo/assembly.loci.jsonl","--out","demo/assembly",
                "--lambda","64","--guided-factors","0","--noise-model","graph-walk",
                "--identify-noise","graph-walk","--noise-eps","0","--identify-eps","chain",
                "--cell-jitter-alpha","0.4","--refine-ends","false","--solver","auto",
                "--path-cap","20000","--over-cap-lambda-scale",over_cap,
                "--annotated-delta-scale","0.5","--annotated-unique-read","true",
                "--colgen-state-budget","50000000","--locus-jobs","0","--intervals","false",
                "--novel-prior","embedded","--novel-prior-identify-shift","true",
                "--end-anchor",anchor];
            if preset=="pacbio" { sv.extend(["--candidates","observed","--alpha-end","1e-6"]); }
            else { sv.extend(["--k-ont","5","--eps-ont","0.10","--catalog-tier","on"]); }
            let crate::Cmd::SolveLoci(exp_solve)=crate::Cli::try_parse_from(sv).unwrap().cmd
                else {unreachable!()};
            // r2dev_16: the baked annotation-aware threshold (a=0.5, unique-read on) and the "mode"
            // calibration reference are the compiled defaults the pipeline relies on.
            assert_eq!(solve.annotated_delta_scale,0.5);assert!(solve.annotated_unique_read);
            assert_eq!(solve.calib_end_reference,"mode");
            assert_eq!(serde_json::to_value(&build).unwrap(),serde_json::to_value(&exp_build).unwrap(),
                "{preset}: preset build args != explicit build pipeline");
            assert_eq!(serde_json::to_value(&solve).unwrap(),serde_json::to_value(&exp_solve).unwrap(),
                "{preset}: preset solve args != explicit solve pipeline");
        }
    }

    #[test]
    fn r4_presets_enable_seq_meta_novel_loci_phased_graph_adaptive_bayes_and_gbdt() {
        for (preset, is_pb) in [("r4-pacbio", true), ("r4-ont", false)] {
            let crate::Cmd::Assemble(args) = crate::Cli::try_parse_from(["isobath", "assemble",
                "--bam", "reads.bam", "--gtf", "ann.gtf", "--genome", "ref.fa", "--out-dir", "demo",
                "--preset", preset]).unwrap().cmd else { unreachable!() };
            let (build, solve) = args.stages().unwrap();
            assert!(build.out.to_string_lossy().ends_with(".loci.jsonl.gz"));
            assert!(build.seq_meta);
            assert!(build.discover_novel_loci);
            assert_eq!(build.end_anchor, "bayes");
            assert_eq!(solve.end_anchor, "bayes");
            assert_eq!(solve.bayes_target, "adaptive");
            assert!(solve.phase_junction_pairs);
            assert_eq!(solve.novel_prior, "embedded-r4");
            assert_eq!(solve.catalog_tier, "off");
            if is_pb {
                assert_eq!(build.junction_correction_tol, 10);
                assert!(build.junction_correction_motif_gated);
                assert_eq!(build.junction_correction_canonical_ratio, 20.0);
                assert_eq!(solve.candidates, "observed-chain");
                assert_eq!(solve.over_cap_lambda_scale, 1.0);
            } else {
                assert_eq!(build.junction_correction_tol, 10);
                assert!(!build.junction_correction_motif_gated);
                assert_eq!(solve.candidates, "auto");
                assert_eq!(solve.over_cap_lambda_scale, 16.0);
            }
        }
    }

    #[test]
    fn r4_presets_without_gtf_resolve_annotation_free_denovo_pipeline() {
        for preset in ["r4-pacbio", "r4-ont"] {
            let crate::Cmd::Assemble(args) = crate::Cli::try_parse_from(["isobath", "assemble",
                "--bam", "reads.bam", "--genome", "ref.fa", "--out-dir", "demo",
                "--preset", preset]).unwrap().cmd else { unreachable!() };
            let (build, solve) = args.stages().unwrap();
            assert!(build.gtf.is_none());
            assert!(build.discover_novel_loci);
            assert_eq!(build.min_novel_locus_reads, 2);
            assert_eq!(solve.lambda, "16");
            assert_eq!(solve.candidates, "auto");
            assert_eq!(solve.novel_prior, "embedded-denovo");
        }
    }

    #[test]
    fn assemble_novel_prior_override_takes_precedence_over_preset() {
        for (extra, expected) in [
            (vec!["--gtf", "ann.gtf", "--preset", "r4-ont", "--novel-prior", "none"], "none"),
            (vec!["--gtf", "ann.gtf", "--preset", "r4-pacbio", "--novel-prior", "embedded-denovo"], "embedded-denovo"),
            (vec!["--gtf", "ann.gtf", "--preset", "r4-ont", "--novel-prior", "self"], "self"),
            (vec!["--preset", "r4-ont", "--novel-prior", "/tmp/custom_prior.json"], "/tmp/custom_prior.json"),
        ] {
            let mut argv = vec!["isobath", "assemble", "--bam", "reads.bam", "--genome", "ref.fa", "--out-dir", "demo"];
            argv.extend(extra);
            let crate::Cmd::Assemble(args) = crate::Cli::try_parse_from(argv).unwrap().cmd else { unreachable!() };
            let (_build, solve) = args.stages().unwrap();
            assert_eq!(solve.novel_prior, expected);
        }
        // --novel-prior self without --gtf must be rejected cleanly.
        let crate::Cmd::Assemble(bad) = crate::Cli::try_parse_from([
            "isobath", "assemble", "--bam", "reads.bam", "--genome", "ref.fa",
            "--out-dir", "demo", "--preset", "r4-ont", "--novel-prior", "self",
        ]).unwrap().cmd else { unreachable!() };
        assert!(bad.validate().is_err());
    }
}
