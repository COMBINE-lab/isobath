//! Certified active working sets for large unrestricted initial abundance fits.
//! Candidate selection is numerical: every original allowed column participates
//! in each global certificate and can reenter. No discovery candidate is removed.

use std::hash::Hasher;
use isobath_likelihood::LikMatrix;
use crate::{fit_partitioned_prepared, EmConfig, Fit, FitDesign};

const MAX_WORKING: usize = 400;
const INNER_STEPS: usize = 64;
const ADD_BATCH: usize = 16;

/// Return None when a small feasible start is unavailable; the caller then uses
/// its original full-support fit. Fixed/group-constrained fits do not enter here.
pub(crate) fn fit(lik: &LikMatrix, support: &[usize], cfg: EmConfig) -> Option<Fit> {
    fit_prepared(lik, support, cfg, None)
}

pub(crate) fn fit_prepared(lik: &LikMatrix, support: &[usize], cfg: EmConfig, design: Option<&FitDesign>) -> Option<Fit> {
    if lik.total_count() == 0.0 || !cfg.tol.is_finite() || cfg.tol < 0.0
        || !(0.0..=1.0).contains(&lik.noise_eps)
        || (cfg.free_eps && !(0.0..=1.0).contains(&cfg.eps_max)) { return None; }
    let mut allowed = vec![false;lik.n_paths()];
    for &p in support { assert!(!allowed[p],"duplicate optimization coordinate"); allowed[p]=true; }
    let mut working = feasible_seed(lik,support,&allowed,cfg)?;
    let mut theta = vec![0.0;lik.n_paths()];
    for &p in &working { theta[p] = 1.0/working.len() as f64; }
    let mut epsilon = if cfg.free_eps {lik.noise_eps.min(cfg.eps_max)} else {lik.noise_eps};
    let tolerance = cfg.tol*lik.total_count().max(1.0);
    let mut used = 0;
    let mut passes = 0;
    let mut peak = working.len();
    let mut fallback = false;
    // One global pass is charged alongside each bounded small-master chunk.
    // Final reporting/duplicate allocation, like the ordinary fitter's final
    // certificate, is outside the optimization-step budget.
    while used < cfg.max_iter {
        let inner = EmConfig {max_iter:(cfg.max_iter-used-1).min(INNER_STEPS),..cfg};
        let local = fit_partitioned_prepared(lik,&[(&working,1.0)],&[],Some(&theta),inner,None,Some(epsilon),design);
        used += local.iters;
        theta=local.theta; epsilon=local.eps;
        let (gap,_,gradient) = certificate(lik,support,&allowed,&theta,epsilon,cfg);
        used += 1; passes += 1;
        if gap <= tolerance || !gap.is_finite() || used == cfg.max_iter { break; }
        // Removing exact zero working weights changes neither the current
        // mixture nor the allowed search space. Such columns remain in scans.
        working.retain(|&p|theta[p]>0.0);
        let mut inside=vec![false;lik.n_paths()];
        for &p in &working {inside[p]=true;}
        let best_inside=working.iter().map(|&p|gradient[p]).fold(f64::NEG_INFINITY,f64::max);
        let mut outside: Vec<usize> = support.iter().copied()
            .filter(|&p|!inside[p] && gradient[p]>best_inside).collect();
        outside.sort_by(|&a,&b|gradient[b].total_cmp(&gradient[a]).then_with(||a.cmp(&b)));
        if !outside.is_empty() && working.len() < MAX_WORKING {
            working.extend(outside.into_iter().take(ADD_BATCH.min(MAX_WORKING-working.len())));
            peak=peak.max(working.len());
        } else if !outside.is_empty() || local.iters == 0 {
            // A genuinely broad optimum or numerical stall remains supported:
            // spend only the remaining budget on the original complete simplex.
            let full=fit_partitioned_prepared(lik,&[(support,1.0)],&[],Some(&theta),
                EmConfig {max_iter:cfg.max_iter-used,..cfg},None,Some(epsilon),design);
            used += full.iters; theta=full.theta; epsilon=full.eps; fallback=true;
            break;
        }
    }
    equal_duplicate_allocation(lik,support,&allowed,&mut theta,design);
    let (gap,loglik,_) = certificate(lik,support,&allowed,&theta,epsilon,cfg);
    tracing::debug!(allowed=support.len(),peak_working=peak,global_passes=passes,work_units=used,
        full_support_fallback=fallback,optimality_gap=gap,"large unrestricted master completed");
    Some(Fit {theta,eps:epsilon,loglik,iters:used,converged:gap<=tolerance,optimality_gap:gap})
}

fn feasible_seed(lik: &LikMatrix, support: &[usize], allowed: &[bool], cfg: EmConfig) -> Option<Vec<usize>> {
    let background=if cfg.free_eps {cfg.eps_max>0.0} else {lik.noise_eps>0.0};
    let eps=if cfg.free_eps {lik.noise_eps.min(cfg.eps_max).max(cfg.eps_max*0.5)} else {lik.noise_eps};
    let mut gradient=vec![0.0;lik.n_paths()];
    // Ranking at a feasible uniform mixture only chooses the starting column.
    for (r,row) in lik.mat.outer_iterator().enumerate() {
        if lik.counts[r]<=0.0 {continue;}
        let signal=row.iter().filter(|(p,_)|allowed[*p]).map(|(_,l)|l).sum::<f64>()/support.len() as f64;
        let y=(1.0-eps)*signal+eps*lik.noise_q[r];
        if !y.is_finite() || y<=0.0 {return None;}
        let row_scale = lik.counts[r] / y;
        for (p,&l) in row.iter() {if allowed[p] {gradient[p]+=row_scale*l;}}
    }
    let &seed=support.iter().max_by(|&&a,&&b|gradient[a].total_cmp(&gradient[b]).then_with(||b.cmp(&a)))?;
    let mut working=vec![seed];let mut inside=vec![false;lik.n_paths()];inside[seed]=true;
    for (r,row) in lik.mat.outer_iterator().enumerate() {
        if lik.counts[r]<=0.0 || (background && lik.noise_q[r]>0.0)
            || row.iter().any(|(p,&l)|inside[p] && l>0.0) {continue;}
        let p=row.iter().filter(|(p,l)|allowed[*p] && **l>0.0)
            .max_by(|(a,la),(b,lb)|la.total_cmp(lb).then_with(||b.cmp(a))).map(|(p,_)|p)?;
        inside[p]=true;working.push(p);
        if working.len()>MAX_WORKING {return None;}
    }
    Some(working)
}

/// The linear maximization is over all original signal weights and the permitted
/// background interval. By concavity this bounds the full original-support gain.
fn certificate(lik: &LikMatrix,support: &[usize],allowed: &[bool],theta: &[f64],eps: f64,cfg: EmConfig) -> (f64,f64,Vec<f64>) {
    let mut gradient=vec![0.0;lik.n_paths()];let mut bg=0.0;let mut ll=0.0;
    for (r,row) in lik.mat.outer_iterator().enumerate() {
        let count=lik.counts[r];if count<=0.0 {continue;}
        let signal=row.iter().filter(|(p,_)|allowed[*p]).map(|(p,l)|theta[p]*l).sum::<f64>();
        let y=(1.0-eps)*signal+eps*lik.noise_q[r];
        if !y.is_finite() || y<=0.0 {return (f64::INFINITY,f64::NEG_INFINITY,gradient);}
        let row_scale = count / y;
        ll+=count*y.ln();bg+=row_scale*lik.noise_q[r];
        for (p,&l) in row.iter() {if allowed[p] {gradient[p]+=row_scale*l;}}
    }
    if !ll.is_finite() || !bg.is_finite() || support.iter().any(|&p|!gradient[p].is_finite()) {
        return (f64::INFINITY,ll,gradient);
    }
    let best=support.iter().map(|&p|gradient[p]).fold(0.0_f64,f64::max);
    let best_eps=if cfg.free_eps {if bg>best {cfg.eps_max} else {0.0}} else {eps};
    let current=(1.0-eps)*support.iter().map(|&p|theta[p]*gradient[p]).sum::<f64>()+eps*bg;
    (((1.0-best_eps)*best+best_eps*bg-current).max(0.0),ll,gradient)
}

/// Preserve the ordinary fitter's equal allocation among EXACT equal columns,
/// including columns that were never needed by the numerical working set.
/// Sparse fingerprints find possible groups; row-by-row equality verifies every
/// member, so hash collisions cannot change the statistical model.
fn equal_duplicate_allocation(lik: &LikMatrix,support: &[usize],allowed: &[bool],theta: &mut [f64],design: Option<&FitDesign>) {
    let mut hashers:Vec<rustc_hash::FxHasher>=(0..lik.n_paths()).map(|_|Default::default()).collect();
    if let Some(d) = design {
        for &p in support {
            for &(r, l) in &d.columns[p] {
                hashers[p].write_usize(r);
                hashers[p].write_u64(l.to_bits());
            }
        }
    } else {
        for (r,row) in lik.mat.outer_iterator().enumerate() {
            if lik.counts[r]<=0.0 {continue;}
            for (p,&l) in row.iter() {if allowed[p] {hashers[p].write_usize(r);hashers[p].write_u64(l.to_bits());}}
        }
    }
    let mut buckets:rustc_hash::FxHashMap<u64,Vec<usize>>=Default::default();
    for &p in support {buckets.entry(hashers[p].finish()).or_default().push(p);}
    for mut bucket in buckets.into_values().filter(|v|v.len()>1) {
        while let Some(index)=bucket.iter().position(|&p|theta[p]>0.0) {
            let reference=bucket.remove(index);let mut same=vec![reference];
            bucket.retain(|&p| {
                let equal = if let Some(d) = design {
                    let a = &d.columns[p];
                    let b = &d.columns[reference];
                    a.len() == b.len() && a.iter().zip(b).all(|(&(ra, la), &(rb, lb))| ra == rb && la.to_bits() == lb.to_bits())
                } else {
                    lik.mat.outer_iterator().enumerate().filter(|(r,_)|lik.counts[*r]>0.0)
                        .all(|(_,row)|row.get(p).map(|x|x.to_bits())==row.get(reference).map(|x|x.to_bits()))
                };
                if equal {same.push(p);} !equal
            });
            let value=same.iter().map(|&p|theta[p]).sum::<f64>()/same.len() as f64;
            for p in same {theta[p]=value;}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{em_fit,loglik,loglik_eps,posterior_read_counts};

    fn matrix(columns: &[Vec<f64>],counts: Vec<f64>,noise: Vec<f64>,eps: f64) -> LikMatrix {
        let mut mat=sprs::TriMat::new((counts.len(),columns.len()));
        for (p,column) in columns.iter().enumerate() {
            for (r,&value) in column.iter().enumerate() {if value!=0.0 {mat.add_triplet(r,p,value);}}
        }
        LikMatrix {mat:mat.to_csr(),n_reads:vec![0;counts.len()],counts,noise_eps:eps,noise_q:noise}
    }

    fn triangle_problem() -> (LikMatrix,LikMatrix) {
        let anchors=vec![vec![0.8,0.1,0.1],vec![0.1,0.8,0.1],vec![0.1,0.1,0.8]];
        let mut columns=anchors.clone();
        // >1000 distinct normalized columns, all inside the same exact triangle.
        for i in 0..=45 {for j in 0..=45-i {
            let weights=[i as f64/45.0,j as f64/45.0,(45-i-j) as f64/45.0];
            columns.push((0..3).map(|r|(0..3).map(|p|weights[p]*anchors[p][r]).sum()).collect());
        }}
        let counts=vec![380000.0,345000.0,275000.0];
        (matrix(&columns,counts.clone(),vec![0.0;3],0.0),matrix(&anchors,counts,vec![0.0;3],0.0))
    }

    #[test]
    fn over_thousand_columns_match_known_mixture_and_independent_simplex_grid() {
        let (lik,small)=triangle_problem();let support:Vec<usize>=(0..lik.n_paths()).collect();
        assert!(support.len()>1000);
        let optimum=loglik(&small,&[0.4,0.35,0.25]);
        let mut grid=f64::NEG_INFINITY;
        for i in 0..=20 {for j in 0..=20-i {
            grid=grid.max(loglik(&small,&[i as f64/20.0,j as f64/20.0,(20-i-j) as f64/20.0]));
        }}
        assert!((grid-optimum).abs()<1e-9);
        let fit=em_fit(&lik,&support,None,EmConfig {tol:1e-12,..Default::default()});
        eprintln!("large triangle: columns={} iterations={} gap={} deficit={}",support.len(),fit.iters,fit.optimality_gap,optimum-fit.loglik);
        assert!(fit.converged,"{fit:?}");
        assert!((fit.loglik-optimum).abs()<2e-7,"{fit:?}");
        assert!(optimum-fit.loglik<=fit.optimality_gap+2e-7);
        assert!((fit.theta.iter().sum::<f64>()-1.0).abs()<1e-12);
        // Every feasible original vertex, including never-active columns, is
        // bounded by the returned original-support certificate.
        for p in support {
            let mut vertex=vec![0.0;lik.n_paths()];vertex[p]=1.0;
            assert!(loglik(&lik,&vertex)-fit.loglik<=fit.optimality_gap+2e-7);
        }
    }

    #[test]
    fn tiny_total_budget_returns_global_nonconvergence_bound() {
        let (lik,small)=triangle_problem();let support:Vec<usize>=(0..lik.n_paths()).collect();
        let optimum=loglik(&small,&[0.4,0.35,0.25]);
        let fit=em_fit(&lik,&support,None,EmConfig {max_iter:1,tol:1e-12,..Default::default()});
        assert_eq!(fit.iters,1);
        assert!(!fit.converged && fit.optimality_gap.is_finite() && fit.optimality_gap>0.0,"{fit:?}");
        assert!(optimum-fit.loglik<=fit.optimality_gap+1e-7);
        assert!(optimum-fit.loglik>1.0);
    }

    #[test]
    fn global_gap_and_returned_weights_exclude_forbidden_columns() {
        let mut columns:Vec<Vec<f64>>=(0..1001).map(|p| {
            let q=0.1+0.7*p as f64/1000.0;vec![q,1.0-q]
        }).collect();
        columns.push(vec![0.98,0.02]); // Better fitting, but explicitly forbidden.
        let lik=matrix(&columns,vec![98000.0,2000.0],vec![0.0;2],0.0);
        let support:Vec<usize>=(0..1001).collect();
        let fit=em_fit(&lik,&support,None,EmConfig::default());
        assert!(fit.converged,"{fit:?}");
        assert_eq!(fit.theta[1001],0.0);
        assert!(fit.theta[1000]>1.0-1e-12);
        assert!(loglik(&lik,&[vec![0.0;1001],vec![1.0]].concat())>fit.loglik+1000.0);
    }

    #[test]
    fn mandatory_zero_background_rows_free_epsilon_and_global_duplicates_are_preserved() {
        let mut columns=vec![vec![0.0,1.0,0.0];1001];columns[987]=vec![1.0,0.0,0.0];
        let lik=matrix(&columns,vec![27000.0,63000.0,10000.0],vec![0.0,0.0,1.0],0.0);
        let support:Vec<usize>=(0..1001).collect();
        let fit=em_fit(&lik,&support,None,EmConfig {free_eps:true,tol:1e-12,..Default::default()});
        assert!(fit.converged,"{fit:?}");
        assert!((fit.eps-0.1).abs()<1e-12);
        assert!((fit.theta[987]-0.3).abs()<1e-10);
        for p in support {if p!=987 {assert!((fit.theta[p]-0.7/1000.0).abs()<1e-12);}}
        let (assigned,background,unexplained)=posterior_read_counts(&lik,&fit.theta,fit.eps);
        assert!((assigned.iter().sum::<f64>()-90000.0).abs()<1e-7);
        assert!((background-10000.0).abs()<1e-7 && unexplained==0.0);
        assert!((fit.loglik-loglik_eps(&lik,&fit.theta,fit.eps)).abs()<1e-9);
        let infeasible=em_fit(&lik,&(0..1001).collect::<Vec<_>>(),None,EmConfig::default());
        assert!(!infeasible.converged && infeasible.loglik==f64::NEG_INFINITY);
    }

    #[test]
    fn more_than_four_hundred_mandatory_columns_fall_back_without_orphaning_rows() {
        let n=501;let mut mat=sprs::TriMat::new((n,n));
        for p in 0..n {mat.add_triplet(p,p,1.0);}
        let lik=LikMatrix {mat:mat.to_csr(),counts:(1..=n).map(|p|p as f64).collect(),n_reads:vec![0;n],noise_eps:0.0,noise_q:vec![0.0;n]};
        let support:Vec<usize>=(0..n).collect();
        assert!(feasible_seed(&lik,&support,&vec![true;n],EmConfig::default()).is_none());
        let fit=em_fit(&lik,&support,None,EmConfig {max_iter:1,..Default::default()});
        assert!(fit.loglik.is_finite() && !fit.converged);
        assert!(fit.theta.iter().all(|t|*t>0.0));
        assert_eq!(fit.iters,1);
    }

    #[test]
    fn overflowing_directional_gradient_never_becomes_a_zero_gap() {
        let lik=matrix(&[vec![0.0,1.0],vec![1.0,0.0]],vec![1000.0,1.0],vec![1e-310,1.0],0.5);
        let (gap,ll,_)=certificate(&lik,&[0,1],&[true,true],&[1.0,0.0],0.5,EmConfig::default());
        assert!(ll.is_finite());
        assert_eq!(gap,f64::INFINITY);
    }
}
