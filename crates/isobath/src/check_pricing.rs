//! Exhaustive validation of the physical-observation pricing oracle at explicit weight vectors.
use anyhow::{Context, Result, ensure};
use clap::Args as ClapArgs;
use rayon::prelude::*;
use std::{fs::File,io::{BufWriter,Write},path::PathBuf};
use isobath_graph::SpliceGraph;
use isobath_likelihood::{CellJitterChannel,LikMatrix,LikelihoodModel};
use isobath_solve::{em_fit,EmConfig};
use isobath_solve::pricing::{price_k_result,PriceConfig,PricingCtx};
use serde_json::{json,Value};

#[derive(ClapArgs, Debug, Clone, serde::Serialize)]
pub struct Args {
    #[arg(long)] pub loci:PathBuf,
    /// Output TSV; failed and truncated oracle attempts remain explicit rows.
    #[arg(long)] pub out:PathBuf,
    #[arg(long,default_value_t=200)] pub n:usize,
    #[arg(long,default_value_t=10)] pub min_paths:usize,
    #[arg(long,default_value_t=20000)] pub path_cap:usize,
    #[arg(long,default_value_t=20)] pub min_reads:usize,
    #[arg(long,default_value_t=1.0)] pub lambda_junction:f64,
    #[arg(long,default_value_t=1e-9)] pub tol:f64,
    #[arg(long,default_value_t=20)] pub em_min_reads:usize,
    #[arg(long,default_value_t=50_000_000)] pub state_budget:usize,
    #[command(flatten)] pub model:crate::diagnostics::ModelArgs,
}
impl Args {
    pub fn validate(&self)->Result<()> {
        crate::diagnostics::limits(self.n,self.min_paths,self.path_cap,self.min_reads,self.em_min_reads,self.state_budget)?;
        crate::validation::number("lambda-junction",self.lambda_junction,0.0,f64::MAX)?;
        crate::validation::number("tol",self.tol,0.0,1.0)?; self.model.validate()
    }
}
struct Row {
    locus:String, setting:&'static str, n_paths:usize,n_classes:usize,n_segments:usize,trie:usize,states:usize,
    dp:f64,brute:f64,exact:f64,same:bool,ok:bool,micros:u128,truncated:bool,status:&'static str,
    fit_converged:Option<bool>,fit_gap:f64,
}
pub fn run(a:Args)->Result<Value> {
    a.validate()?;
    let loci=crate::validation::read_loci(&a.loci,true)?;
    let (em,eps,calibration)=a.model.resolve(&loci,a.em_min_reads)?;
    let mut candidates:Vec<_>=loci.iter().filter(|l|l.n_reads>=a.min_reads && l.n_paths>=a.min_paths as f64 && l.n_paths<=a.path_cap as f64 && !l.classes.is_empty()).collect();
    candidates.sort_by(|x,y|y.n_paths.total_cmp(&x.n_paths)); candidates.truncate(a.n);
    ensure!(!candidates.is_empty(),"no eligible loci for exhaustive pricing checks; inspect --min-reads, --min-paths and --path-cap");
    let chunks:Vec<Result<Vec<Row>>>=candidates.par_iter().map(|l| {
        let work=||->Result<Vec<Row>> {
            let graph=SpliceGraph::from_export(&l.graph);
            let paths=graph.enumerate_paths(a.path_cap).context("stored n_paths passed cap but exhaustive enumeration exceeded it")?;
            ensure!(!paths.is_empty(),"no enumerable source-to-sink paths");
            let lengths:Vec<_>=l.graph.segments.iter().map(|s|(s.end-s.start) as f64).collect();
            let channel=if a.model.cell_jitter_alpha==0.0 {None} else {Some(CellJitterChannel::new(&l.graph,&l.classes,a.model.cell_jitter_alpha).map_err(anyhow::Error::msg)?)};
            let signal=match channel.as_ref() {Some(ch)=>LikMatrix::build_with_channel(&LikelihoodModel::L1(em),&l.classes,&paths,&|s|lengths[s as usize],ch),None=>LikMatrix::build(&LikelihoodModel::L1(em),&l.classes,&paths,&|s|lengths[s as usize])};
            let lik=a.model.background(signal,l,&em,eps)?;
            let ctx=match channel.as_ref() {Some(ch)=>PricingCtx::new_with_channel(&l.graph,&l.classes,&em,ch),None=>PricingCtx::new(&l.graph,&l.classes,&em)};
            let cfg=PriceConfig{lambda_j:a.lambda_junction,state_budget:a.state_budget,..Default::default()};
            let mut settings=vec![("cold",Some(lik.counts.iter().zip(&lik.noise_q).map(|(&n,&q)|n*(1.0-eps)/(eps*q+(1.0-eps)*1e-3)).collect::<Vec<f64>>()),None,f64::NAN)];
            let ann:Vec<_>=l.annotated_paths.iter().filter_map(|(_,p)|paths.iter().position(|q|q==p)).collect();
            for (name,active) in [("annotated_fit",ann),("full_fit",lik.supported_paths())] {
                if active.is_empty() {continue;}
                let fit=em_fit(&lik,&active,None,EmConfig::default());
                let weights:Option<Vec<f64>>=(0..lik.n_classes()).map(|c| {
                    let signal=lik.mat.outer_view(c).unwrap().iter().map(|(p,v)|fit.theta[p]*v).sum::<f64>();
                    let y=(1.0-eps)*signal+eps*lik.noise_q[c];
                    if lik.counts[c]==0.0 {Some(0.0)} else if y>0.0 && y.is_finite() {Some(lik.counts[c]*(1.0-eps)/y)} else {None}
                }).collect();
                settings.push((name,weights,Some(fit.converged),fit.optimality_gap));
            }
            Ok(settings.into_iter().map(|(setting,weights,fit_converged,fit_gap)| {
                let mut r=Row{locus:l.spec.id.clone(),setting,n_paths:paths.len(),n_classes:l.classes.len(),n_segments:lengths.len(),trie:ctx.trie.len(),states:0,dp:f64::NAN,brute:f64::NAN,exact:f64::NAN,same:false,ok:false,micros:0,truncated:false,status:"infeasible_weight_fit",fit_converged,fit_gap};
                let Some(w)=weights else {return r};
                if w.iter().any(|x|!x.is_finite() || *x<0.0) {return r;}
                let start=std::time::Instant::now(); let result=price_k_result(&ctx,&w,cfg,1); r.micros=start.elapsed().as_micros();r.states=result.states;r.truncated=result.truncated;
                let values:Vec<f64>=paths.iter().map(|p|ctx.exact_value(p,&w,&l.classes,cfg.lambda_j,graph.path_novelty(p).novel_junctions)).collect();
                let best=(0..paths.len()).max_by(|&i,&j|values[i].total_cmp(&values[j])).unwrap();r.brute=values[best];
                r.status=if result.truncated {"pricing_state_limit"} else {"no_priced_path"};
                if let Some(got)=result.candidates.first() {
                    r.dp=got.value;r.exact=ctx.exact_value(&got.path,&w,&l.classes,cfg.lambda_j,graph.path_novelty(&got.path).novel_junctions);r.same=got.path==paths[best];
                    r.ok=!result.truncated && (r.dp-r.brute).abs()<=a.tol*r.brute.abs().max(1.0) && (r.exact-r.brute).abs()<=a.tol*r.brute.abs().max(1.0);
                    if !result.truncated {r.status=if r.ok {"passed"} else {"value_mismatch"};}
                }
                r
            }).collect())
        }; work().with_context(||format!("pricing locus {}",l.spec.id))
    }).collect();
    let rows:Vec<_>=chunks.into_iter().collect::<Result<Vec<_>>>()?.into_iter().flatten().collect();
    let mut out=BufWriter::new(File::create(&a.out)?);
    writeln!(out,"locus\tsetting\tn_paths\tn_classes\tn_segments\ttrie\tstates\tdp\tbrute\texact_of_dp_path\tsame_path\tok\tmicros\ttruncated\tstatus\tfit_converged\tfit_optimality_gap\tbackground\tlikelihood")?;
    for r in &rows {writeln!(out,"{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.12}\t{:.12}\t{:.12}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\tjoint_physical_cells_v2",r.locus,r.setting,r.n_paths,r.n_classes,r.n_segments,r.trie,r.states,r.dp,r.brute,r.exact,r.same,r.ok,r.micros,r.truncated,r.status,r.fit_converged.map_or(".".into(),|v|v.to_string()),r.fit_gap,a.model.noise_model)?;}
    out.flush()?;
    let passed=rows.iter().filter(|r|r.ok).count();
    println!("pricing checks passed {passed}/{}; truncated {}",rows.len(),rows.iter().filter(|r|r.truncated).count());
    Ok(json!({"passed":!rows.is_empty() && passed==rows.len(),"checked_loci":candidates.len(),"attempted_checks":rows.len(),"passed_checks":passed,"truncated_checks":rows.iter().filter(|r|r.truncated).count(),"nonconverged_weight_fits":rows.iter().filter(|r|r.fit_converged==Some(false)).count(),"calibration":calibration,"scope":"linear pricing objective at recorded weights; fit convergence is reported separately"}))
}
