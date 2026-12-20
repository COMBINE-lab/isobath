//! Conservative removal evidence under bounded nuisance optimization.
use super::{em_fit, loglik_eps, EmConfig, Fit};
use isobath_likelihood::LikMatrix;

pub(super) struct NullUpperBound {
    pub upper: f64,
    /// None for an analytically evaluated background-only or impossible null.
    pub fit_gap: Option<f64>,
    pub nonconverged: bool,
}

fn roundoff_guard(loglik: f64, gap: f64, reads: f64) -> f64 {
    256.0 * f64::EPSILON * (1.0 + loglik.abs() + gap + reads)
}

fn fitted_upper(fit: &Fit, reads: f64) -> NullUpperBound {
    let certified = fit.loglik.is_finite() && fit.optimality_gap.is_finite()
        && fit.optimality_gap >= 0.0;
    NullUpperBound {
        upper: if certified {
            fit.loglik + fit.optimality_gap + roundoff_guard(fit.loglik, fit.optimality_gap, reads)
        } else { f64::INFINITY },
        fit_gap: Some(if certified { fit.optimality_gap } else { f64::INFINITY }),
        nonconverged: !fit.converged || !certified,
    }
}

/// An empty signal support is the separate normalized background-only model q.
/// Its epsilon is one even when the fitted nonempty models restrict epsilon.
/// Never use epsilon*q as an unnormalized substitute for that null.
pub(super) fn null_upper(lik: &LikMatrix, support: &[usize], init: &[f64], cfg: EmConfig) -> NullUpperBound {
    let reads = lik.total_count();
    if support.is_empty() {
        let ll = loglik_eps(lik, &vec![0.0; lik.n_paths()], 1.0);
        return NullUpperBound {
            upper: if ll.is_finite() { ll + roundoff_guard(ll, 0.0, reads) }
                else if ll == f64::NEG_INFINITY { ll } else { f64::INFINITY },
            fit_gap: None,
            nonconverged: false,
        };
    }
    let fit = em_fit(lik, support, Some(init), cfg);
    if fit.loglik.is_finite() {
        return fitted_upper(&fit, reads);
    }
    // A uniform signal mixture and an interior allowed epsilon cover every row
    // whenever either an allowed signal column or positive background can do so.
    // Only a verified structural zero warrants an infinite removal score.
    let background_allowed = if cfg.free_eps { cfg.eps_max > 0.0 } else { lik.noise_eps > 0.0 };
    let signal_allowed = cfg.free_eps || lik.noise_eps < 1.0;
    let mut active = vec![false; lik.n_paths()];
    for &p in support { active[p] = true; }
    let impossible = lik.mat.outer_iterator().enumerate().any(|(c,row)| {
        lik.counts[c] > 0.0
            && !(background_allowed && lik.noise_q[c] > 0.0)
            && !(signal_allowed && row.iter().any(|(p,&v)| active[p] && v > 0.0))
    });
    if impossible {
        return NullUpperBound { upper: f64::NEG_INFINITY, fit_gap: None, nonconverged: false };
    }
    fitted_upper(&fit, reads)
}

/// This bound remains valid when the full fit is unfinished: a feasible full
/// likelihood is below its optimum, and the null upper bound is above its own.
pub(super) fn drop_lower(full_loglik: f64, null_upper: f64, reads: f64) -> f64 {
    if !full_loglik.is_finite() { return f64::NAN; }
    full_loglik - roundoff_guard(full_loglik, 0.0, reads) - null_upper
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{identify, CandInfo, IdentifyConfig, TIER_IDENTIFIED};
    use sprs::TriMat;
    fn matrix(columns: &[&[f64]], counts: &[f64], eps: f64, background: &[f64]) -> LikMatrix {
        let mut triplets=TriMat::new((counts.len(),columns.len()));
        for (p,col) in columns.iter().enumerate() {for(c,&v)in col.iter().enumerate(){if v>0.0{triplets.add_triplet(c,p,v);}}}
        LikMatrix{mat:triplets.to_csr(),counts:counts.to_vec(),n_reads:counts.iter().map(|n|*n as u32).collect(),noise_eps:eps,noise_q:background.to_vec()}
    }

    #[test]
    fn unfinished_null_uses_its_upper_bound_and_never_invents_infinite_evidence() {
        let fit=Fit{theta:vec![1.],loglik:-100.,iters:0,eps:0.1,converged:false,optimality_gap:40.};
        let bound=fitted_upper(&fit,100.);
        assert!(bound.upper>=-60. && bound.upper< -59.999999);
        assert!(drop_lower(-55.,bound.upper,100.)<=5.);
        for invalid in [f64::INFINITY,f64::NAN,-1.] {
            let bound=fitted_upper(&Fit{optimality_gap:invalid,..fit.clone()},100.);
            assert_eq!(drop_lower(-55.,bound.upper,100.),f64::NEG_INFINITY);
        }
        let unavailable=fitted_upper(&Fit{loglik:f64::NEG_INFINITY,..fit},100.);
        assert_eq!(unavailable.upper,f64::INFINITY);
        assert!(drop_lower(f64::NEG_INFINITY,f64::NEG_INFINITY,100.).is_nan());
    }

    #[test]
    fn empty_null_is_normalized_background_for_fixed_and_free_epsilon() {
        let lik=matrix(&[&[0.8,0.2]],&[80.,20.],0.01,&[0.5,0.5]);
        let exact=100.0*0.5_f64.ln();
        for free in [false,true] {
            let cfg=EmConfig{free_eps:free,eps_max:0.3,..EmConfig::default()};
            let bound=null_upper(&lik,&[],&[1.],cfg);
            assert!(bound.upper>=exact && bound.upper-exact<1e-9);
            let full=em_fit(&lik,&[0],None,cfg);
            let info=vec![CandInfo{annotated:true,..CandInfo::default()}];
            let result=identify(&lik,&info,&IdentifyConfig{em:cfg,intervals:false,..IdentifyConfig::default()});
            assert!(result.lrt[0]<=full.loglik-exact);
            assert!((result.lrt[0]-(full.loglik-exact)).abs()<1e-8);
        }
        // A weak singleton can lose to the normalized contamination model;
        // its negative lower bound must not be silently clamped to zero.
        let weak=matrix(&[&[0.1,0.9]],&[80.,20.],0.01,&[0.5,0.5]);
        let full=em_fit(&weak,&[0],None,EmConfig::default());
        assert!(drop_lower(full.loglik,null_upper(&weak,&[],&[1.],EmConfig::default()).upper,100.)<0.);
    }

    #[test]
    fn structural_zero_nulls_remain_exact_and_respect_free_background() {
        let lik=matrix(&[&[1.,0.],&[0.,1.]],&[5.,5.],0.,&[0.5,0.5]);
        let fixed=EmConfig::default();
        assert_eq!(null_upper(&lik,&[0],&[0.5,0.5],fixed).upper,f64::NEG_INFINITY);
        let free=EmConfig{free_eps:true,eps_max:0.5,..fixed};
        assert!(null_upper(&lik,&[0],&[0.5,0.5],free).upper.is_finite());
        let no_q=matrix(&[&[1.,0.]],&[5.,5.],0.1,&[1.,0.]);
        assert_eq!(null_upper(&no_q,&[],&[1.],free).upper,f64::NEG_INFINITY);
    }

    #[test]
    fn bounded_candidate_removal_cannot_overstate_a_well_optimized_comparison() {
        let lik=matrix(&[&[0.8,0.1,0.1],&[0.79,0.11,0.1],&[0.1,0.1,0.8]],&[80.,15.,5.],0.02,&[1./3.;3]);
        let info=vec![CandInfo{annotated:true,..CandInfo::default()};3];
        let bounded=identify(&lik,&info,&IdentifyConfig{em:EmConfig{max_iter:0,..EmConfig::default()},intervals:false,..IdentifyConfig::default()});
        let full=em_fit(&lik,&[0,1,2],None,EmConfig::default());
        for p in 0..3 {
            let support:Vec<_>=(0..3).filter(|&v|v!=p).collect();
            let null=em_fit(&lik,&support,Some(&full.theta),EmConfig::default());
            assert!(bounded.lrt[p]<=full.loglik-null.loglik+1e-7);
            if bounded.lrt[p]<=bounded.delta {assert_ne!(bounded.tier[p],TIER_IDENTIFIED);}
        }
        assert!(bounded.nuisance_nonconverged>0);
    }
}
