//! Exhaustively check a bound on single-column mixture directions at the current fit.
//! This does not certify globally optimal sparse support, joint additions, swaps or refits.
use anyhow::{Context,Result,ensure};
use clap::Args as ClapArgs;
use rayon::prelude::*;
use std::{fs::File,io::{BufWriter,Write},path::PathBuf};
use isobath_graph::SpliceGraph;
use isobath_likelihood::{CellJitterChannel,LikMatrix,LikelihoodModel};
use isobath_solve::{em_fit,EmConfig,colgen::{certify,fw_gain},pricing::{PriceConfig,PricingCtx}};
use serde_json::{json,Value};

#[derive(ClapArgs,Debug,Clone,serde::Serialize)]
pub struct Args {
    #[arg(long)] pub loci:PathBuf,
    #[arg(long)] pub out:PathBuf,
    #[arg(long,default_value_t=200)] pub n:usize,
    #[arg(long,default_value_t=10)] pub min_paths:usize,
    #[arg(long,default_value_t=20000)] pub path_cap:usize,
    #[arg(long,default_value_t=20)] pub min_reads:usize,
    #[arg(long,default_value_t=1.0)] pub lambda_junction:f64,
    #[arg(long,default_value_t=20)] pub em_min_reads:usize,
    /// Upper bound on every physical class probability; verified against enumerated columns.
    #[arg(long,default_value_t=1.0)] pub l_max:f64,
    #[arg(long,default_value_t=50_000_000)] pub state_budget:usize,
    #[arg(long,default_value_t=1e-6)] pub tol:f64,
    #[command(flatten)] pub model:crate::diagnostics::ModelArgs,
}
impl Args {
    pub fn validate(&self)->Result<()> {
        crate::diagnostics::limits(self.n,self.min_paths,self.path_cap,self.min_reads,self.em_min_reads,self.state_budget)?;
        crate::validation::number("lambda-junction",self.lambda_junction,0.0,f64::MAX)?;
        crate::validation::number("l-max",self.l_max,f64::MIN_POSITIVE,f64::MAX)?;
        crate::validation::number("tol",self.tol,0.0,1.0)?;self.model.validate()
    }
}
struct Row {locus:String,setting:&'static str,n_paths:usize,n_reads:f64,lambda0:f64,bound:f64,exact:f64,outside:f64,n_outside:usize,tangent:f64,valid:bool,certified:bool,no_gain:bool,micros:u128,status:&'static str,fit_converged:bool,fit_gap:f64,calls:usize}
pub fn run(a:Args)->Result<Value> {
    a.validate()?;
    let loci=crate::validation::read_loci(&a.loci,true)?;
    let (em,eps,calibration)=a.model.resolve(&loci,a.em_min_reads)?;
    let mut candidates:Vec<_>=loci.iter().filter(|l|l.n_reads>=a.min_reads && l.n_paths>=a.min_paths as f64 && l.n_paths<=a.path_cap as f64 && !l.classes.is_empty()).collect();
    candidates.sort_by(|x,y|y.n_paths.total_cmp(&x.n_paths));candidates.truncate(a.n);
    ensure!(!candidates.is_empty(),"no eligible loci for exhaustive single-addition bound checks; inspect --min-reads, --min-paths and --path-cap");
    let chunks:Vec<Result<Vec<Row>>>=candidates.par_iter().map(|l| {
        let work=||->Result<Vec<Row>> {
            let graph=SpliceGraph::from_export(&l.graph);
            let paths=graph.enumerate_paths(a.path_cap).context("stored n_paths passed cap but exhaustive enumeration exceeded it")?;
            ensure!(!paths.is_empty(),"no enumerable source-to-sink paths");
            let lengths:Vec<_>=l.graph.segments.iter().map(|s|(s.end-s.start) as f64).collect();
            let channel=if a.model.cell_jitter_alpha==0.0 {None} else {Some(CellJitterChannel::new(&l.graph,&l.classes,a.model.cell_jitter_alpha).map_err(anyhow::Error::msg)?)};
            let signal=match channel.as_ref() {Some(ch)=>LikMatrix::build_with_channel(&LikelihoodModel::L1(em),&l.classes,&paths,&|s|lengths[s as usize],ch),None=>LikMatrix::build(&LikelihoodModel::L1(em),&l.classes,&paths,&|s|lengths[s as usize])};
            let lik=a.model.background(signal,l,&em,eps)?;
            let max_cell=lik.mat.data().iter().copied().fold(0.0,f64::max);
            ensure!(max_cell<=a.l_max,"--l-max {} is below enumerated class probability {}; bound assumption fails",a.l_max,max_cell);
            let ctx=match channel.as_ref() {Some(ch)=>PricingCtx::new_with_channel(&l.graph,&l.classes,&em,ch),None=>PricingCtx::new(&l.graph,&l.classes,&em)};
            let cfg=PriceConfig{lambda_j:a.lambda_junction,state_budget:a.state_budget,..Default::default()};
            let mut columns=vec![vec![0.0;lik.n_classes()];paths.len()];
            for (c, row) in lik.mat.outer_iterator().enumerate() {for (p, &v) in row.iter() {columns[p][c] = v;}}
            let ann:Vec<_>=l.annotated_paths.iter().filter_map(|(_,p)|paths.iter().position(|q|q==p)).collect();
            let settings:Vec<_>=[("annotated_active_set",ann),("full_active_set",lik.supported_paths())].into_iter().filter(|(_,s)|!s.is_empty()).collect();
            ensure!(!settings.is_empty(),"no active signal candidates for a current-fit bound");
            Ok(settings.into_iter().map(|(setting,active)| {
                let fit=em_fit(&lik,&active,None,EmConfig::default());
                let n_reads: f64=lik.counts.iter().sum();let lambda0=0.5*n_reads.max(2.0).ln();
                let mut r=Row{locus:l.spec.id.clone(),setting,n_paths:paths.len(),n_reads,lambda0,bound:f64::NAN,exact:f64::NAN,outside:f64::NEG_INFINITY,n_outside:paths.len()-active.len(),tangent:f64::NAN,valid:false,certified:false,no_gain:false,micros:0,status:"infeasible_current_fit",fit_converged:fit.converged,fit_gap:fit.optimality_gap,calls:0};
                let sig:Vec<f64>=(0..lik.n_classes()).map(|c|(1.0-eps)*columns.iter().enumerate().map(|(p,col)|fit.theta[p]*col[c]).sum::<f64>()).collect();
                let y:Vec<f64>=sig.iter().zip(&lik.noise_q).map(|(&s,&q)|s+eps*q).collect();
                if y.iter().zip(&lik.counts).any(|(&v,&n)|n>0.0 && (!v.is_finite() || v<=0.0)) {return r;}
                let start=std::time::Instant::now();let cert=certify(&ctx,&lik.counts,&sig,&y,eps,lambda0,a.l_max,cfg);r.micros=start.elapsed().as_micros();
                r.bound=cert.bound;r.tangent=cert.tangent;r.calls=cert.calls;r.exact=f64::NEG_INFINITY;
                for (p,path) in paths.iter().enumerate() {
                    let gain=fw_gain(&lik.counts,&y,&columns[p],eps,&lik.noise_q)-cfg.lambda_j*graph.path_novelty(path).novel_junctions as f64;
                    r.exact=r.exact.max(gain);if !active.contains(&p) {r.outside=r.outside.max(gain);}
                }
                r.valid=r.bound.is_finite() && r.exact.is_finite() && r.bound>=r.exact-a.tol*r.bound.abs().max(1.0);
                r.certified=r.valid && cert.certified;r.no_gain=r.exact<=lambda0;
                r.status=if !r.bound.is_finite() {"no_untruncated_bound"} else if r.valid {"passed"} else {"bound_violation"};r
            }).collect())
        };work().with_context(||format!("single-addition bound locus {}",l.spec.id))
    }).collect();
    let rows:Vec<_>=chunks.into_iter().collect::<Result<Vec<_>>>()?.into_iter().flatten().collect();
    let mut out=BufWriter::new(File::create(&a.out)?);
    writeln!(out,"locus\tsetting\tn_paths\tn_reads\tlambda0\tsingle_addition_bound\texact_max_direction_gain\ttangent\tbound_valid\tno_single_direction_can_pay_penalty\texhaustive_no_single_direction_can_pay_penalty\tmicros\tstatus\tfit_converged\tfit_optimality_gap\tpricing_calls\tn_outside_active\texact_max_outside_active_direction_gain\tbackground\tcertificate_scope")?;
    for r in &rows {writeln!(out,"{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\tsingle_column_mixture_direction_at_current_fit",r.locus,r.setting,r.n_paths,r.n_reads,r.lambda0,r.bound,r.exact,r.tangent,r.valid,r.certified,r.no_gain,r.micros,r.status,r.fit_converged,r.fit_gap,r.calls,r.n_outside,if r.n_outside==0 {".".into()} else {r.outside.to_string()},a.model.noise_model)?;}
    out.flush()?;
    let valid=rows.iter().filter(|r|r.valid).count();
    println!("single-addition bound checks valid {valid}/{}; this does not certify globally optimal sparse support",rows.len());
    Ok(json!({"passed":!rows.is_empty() && valid==rows.len(),"checked_loci":candidates.len(),"attempted_checks":rows.len(),"valid_bounds":valid,"unavailable_bounds":rows.iter().filter(|r|r.status=="no_untruncated_bound").count(),"nonconverged_current_fits":rows.iter().filter(|r|!r.fit_converged).count(),"calibration":calibration,"certificate_scope":"single_column_mixture_direction_at_current_fit","bound_validation_domain":"every_enumerated_path_including_active_paths","not_certified":["jointly_refitted_support","swaps","joint_additions","globally_optimal_sparse_support"]}))
}
