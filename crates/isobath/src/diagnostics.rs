use anyhow::{ensure, Context, Result};
use isobath_likelihood::{graph_walk_noise, EndModel, LikMatrix};
use isobath_locus::BuiltLocus;
use serde_json::{json,Value};

#[derive(clap::Args, Clone, Debug, serde::Serialize)]
pub struct ModelArgs {
    /// Experimental one-cell endpoint jitter probability; 0 keeps the identity channel.
    #[arg(long,default_value_t=0.0)]
    pub cell_jitter_alpha:f64,
    /// Optional explicit t5,t3,polya_sensitivity,polya_false_positive[,scale5,scale3].
    #[arg(long)]
    pub end_model: Option<String>,
    /// Fixed background weight; otherwise estimated from eligible single-isoform loci.
    #[arg(long)]
    pub noise_eps: Option<f64>,
    /// graph-walk is the primary physical-observation background; uniform is a working diagnostic.
    #[arg(long,default_value="graph-walk",value_parser=["graph-walk","uniform"])]
    pub noise_model: String,
}

impl ModelArgs {
    pub fn validate(&self)->Result<()> {
        crate::validation::number("cell-jitter-alpha",self.cell_jitter_alpha,0.0,1.0)?;
        crate::validation::choice("noise-model",&self.noise_model,&["graph-walk","uniform"])?;
        if let Some(v)=self.noise_eps { crate::validation::number("noise-eps",v,0.0,1.0)?; }
        if let Some(s)=&self.end_model { crate::validation::end_model(s)?; }
        Ok(())
    }

    pub fn resolve(&self,loci:&[BuiltLocus],min_reads:usize)->Result<(EndModel,f64,Value)> {
        let (em,n_end)=if let Some(s)=&self.end_model { (crate::validation::end_model(s)?,0) }
            else { crate::solve_loci::estimate_end_model(loci,min_reads) };
        ensure!(self.end_model.is_some() || n_end>0,
            "no eligible single-isoform loci for end-model calibration; provide --end-model explicitly or change --em-min-reads");
        em.validate_joint().map_err(anyhow::Error::msg)?;
        let (eps,n_noise)=if let Some(eps)=self.noise_eps { (eps,0) }
            else { crate::solve_loci::estimate_noise_eps(loci,min_reads) };
        ensure!(self.noise_eps.is_some() || n_noise>0,
            "no eligible loci for background calibration; provide --noise-eps explicitly");
        for l in loci {
            graph_walk_noise(&l.graph,&l.classes,1000.0,em.polya_rate()).map_err(anyhow::Error::msg)
                .with_context(||format!("locus {} physical observations",l.spec.id))?;
        }
        if self.end_model.is_none() && n_end<5 { tracing::warn!(calibration_loci=n_end,"small end-model calibration sample"); }
        let info=json!({"cell_jitter_alpha":self.cell_jitter_alpha,"end_model_calibration_channel":"identity","background_channel":"unchanged","end_model":em,"end_model_source":if self.end_model.is_some(){"explicit"}else{"calibrated"},
            "end_calibration_loci":n_end,"noise_eps":eps,"noise_source":if self.noise_eps.is_some(){"explicit"}else{"calibrated"},
            "noise_calibration_loci":n_noise,"background":self.noise_model,"likelihood":"joint_physical_cells_v2"});
        Ok((em,eps,info))
    }

    pub fn background(&self,lik:LikMatrix,locus:&BuiltLocus,em:&EndModel,eps:f64)->Result<LikMatrix> {
        match self.noise_model.as_str() {
            "graph-walk"=>lik.with_background(eps,graph_walk_noise(&locus.graph,&locus.classes,1000.0,em.polya_rate()).map_err(anyhow::Error::msg)?)
                .map_err(anyhow::Error::msg),
            "uniform"=>Ok(lik.with_uniform_noise(eps)),
            _=>anyhow::bail!("unknown diagnostic background"),
        }
    }
}

pub fn limits(n:usize,min_paths:usize,path_cap:usize,min_reads:usize,em_min_reads:usize,state_budget:usize)->Result<()> {
    for (name,value) in [("n",n),("min-paths",min_paths),("path-cap",path_cap),("min-reads",min_reads),("em-min-reads",em_min_reads),("state-budget",state_budget)] {
        ensure!(value>0 && value<=usize::MAX/4,"--{name} must be positive and at most {}",usize::MAX/4);
    }
    ensure!(min_paths<=path_cap,"--min-paths cannot exceed --path-cap"); Ok(())
}
