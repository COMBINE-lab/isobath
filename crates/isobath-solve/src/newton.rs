//! Bounded second-order proposals for the concave restricted master.
//! A proposal never defines convergence: the caller uses a feasible line search
//! and recomputes the ordinary simplex optimality gap.

pub(crate) fn direction(
    columns: &[&[(usize, f64)]], theta: &[f64], gradient: &[f64],
    parts: &[(&[usize], f64)], counts: &[f64], y: &[f64], signal_scale: f64,
) -> Option<Vec<f64>> {
    if signal_scale <= 0.0 { return None; }
    // Eliminate one positive coordinate per mass constraint. Fixed coordinates
    // do not enter the proposal, and every group direction sums to zero.
    let mut basis = Vec::<(usize, usize)>::new();
    for &(indices, amount) in parts {
        if amount == 0.0 || indices.len() < 2 { continue; }
        let &reference = indices.iter().max_by(|&&a, &&b| theta[a].total_cmp(&theta[b]))?;
        if theta[reference] <= 0.0 { continue; }
        let &enter = indices.iter().max_by(|&&a, &&b| gradient[a].total_cmp(&gradient[b]))?;
        for &p in indices {
            if p != reference && (theta[p] > 0.0 || p == enter) {
                basis.push((p, reference));
                if basis.len() > 400 { return None; }
            }
        }
    }
    let dim = basis.len();
    if dim < 2 { return None; }
    let solution = if dim <= 48 {
        dense_direction(columns, gradient, &basis, counts, y, signal_scale)?
    } else {
        sparse_direction(columns, gradient, &basis, counts, y, signal_scale)?
    };
    let mut delta = vec![0.0; theta.len()];
    for (&v, &(p, reference)) in solution.iter().zip(&basis) {
        delta[p] += v; delta[reference] -= v;
    }
    if delta.iter().enumerate().any(|(p,&d)| d < 0.0 && theta[p] == 0.0) { return None; }
    Some(delta)
}

fn dense_direction(
    columns: &[&[(usize, f64)]], gradient: &[f64], basis: &[(usize, usize)],
    counts: &[f64], y: &[f64], signal_scale: f64,
) -> Option<Vec<f64>> {
    let dim = basis.len();
    if dim * counts.len() > 2_000_000 { return None; }
    let mut design = vec![0.0; dim * counts.len()];
    let mut rhs = Vec::with_capacity(dim);
    for (j, &(p, reference)) in basis.iter().enumerate() {
        rhs.push(signal_scale * (gradient[p] - gradient[reference]));
        for &(r, l) in columns[p] { design[r*dim+j] += signal_scale*l; }
        for &(r, l) in columns[reference] { design[r*dim+j] -= signal_scale*l; }
    }
    let mut hessian = vec![0.0; dim*dim];
    for (r, row) in design.chunks_exact(dim).enumerate() {
        let weight = counts[r] / (y[r]*y[r]);
        if !weight.is_finite() { return None; }
        for j in 0..dim {
            if row[j] == 0.0 { continue; }
            for k in 0..=j { hessian[j*dim+k] += weight*row[j]*row[k]; }
        }
    }
    let scale = (0..dim).map(|j| hessian[j*dim+j]).fold(0.0_f64, f64::max);
    if !scale.is_finite() || scale == 0.0 { return None; }
    // A small ridge makes an ascent proposal available for collinear columns.
    // It is not added to the statistical objective; the exact line search and
    // original KKT gap determine acceptance and termination.
    for j in 0..dim { hessian[j*dim+j] += scale*1e-10; }
    for j in 0..dim {
        for k in 0..=j {
            let mut v = hessian[j*dim+k];
            for h in 0..k { v -= hessian[j*dim+h]*hessian[k*dim+h]; }
            if j == k {
                if !v.is_finite() || v <= 0.0 { return None; }
                hessian[j*dim+k] = v.sqrt();
            } else { hessian[j*dim+k] = v/hessian[k*dim+k]; }
        }
    }
    let mut solution = rhs.clone();
    for j in 0..dim {
        for k in 0..j { solution[j] -= hessian[j*dim+k]*solution[k]; }
        solution[j] /= hessian[j*dim+j];
    }
    for j in (0..dim).rev() {
        for k in j+1..dim { solution[j] -= hessian[k*dim+j]*solution[k]; }
        solution[j] /= hessian[j*dim+j];
    }
    if solution.iter().any(|v| !v.is_finite()) || solution.iter().zip(&rhs).map(|(a,b)|a*b).sum::<f64>() <= 0.0 {
        return None;
    }
    Some(solution)
}

/// Matrix-free preconditioned conjugate gradients for larger active supports.
/// These limits bound proposal overhead, independently of the master fit budget:
/// at most 400 coordinates, 200k rows, 2M participating nonzeros, 64 CG steps,
/// and 32M approximate scalar row/nonzero visits including diagonal construction.
/// Scratch storage is O(rows + coordinates), never O(rows * coordinates).
/// An early CG stop returns an ascent proposal, not a convergence certificate.
fn sparse_direction(
    columns: &[&[(usize, f64)]], gradient: &[f64], basis: &[(usize, usize)],
    counts: &[f64], y: &[f64], signal_scale: f64,
) -> Option<Vec<f64>> {
    const MAX_WORK: usize = 32_000_000;
    if counts.len() > 200_000 || basis.len() > 400 { return None; }
    let mut used: Vec<usize> = basis.iter().flat_map(|&(p,r)| [p,r]).collect();
    used.sort_unstable(); used.dedup();
    let nnz: usize = used.iter().map(|&p| columns[p].len()).sum();
    let diagonal_work: usize = basis.iter().map(|&(p,r)| columns[p].len()+columns[r].len()).sum();
    let step_work = 2*nnz + 2*counts.len() + 12*basis.len();
    if nnz > 2_000_000 || diagonal_work >= MAX_WORK || step_work == 0 { return None; }
    let max_iter = 64.min(2*basis.len()).min((MAX_WORK-diagonal_work)/step_work);
    if max_iter < 2 { return None; }
    let projected: Vec<(usize,usize)> = basis.iter().map(|&(p,r)|
        (used.binary_search(&p).unwrap(),used.binary_search(&r).unwrap())).collect();
    let weights: Vec<f64> = counts.iter().zip(y).map(|(&n,&v)| n*(signal_scale/v).powi(2)).collect();
    if weights.iter().any(|w| !w.is_finite() || *w < 0.0) { return None; }
    // Merge each sparse column with its reference to compute the exact diagonal.
    // The reference column is shared in Hessian-vector products below.
    let mut diagonal = Vec::with_capacity(basis.len());
    for &(p,reference) in basis {
        let (a,b) = (columns[p],columns[reference]);
        let (mut i,mut j,mut value) = (0,0,0.0);
        while i<a.len() || j<b.len() {
            let r = a.get(i).map_or(usize::MAX,|x|x.0).min(b.get(j).map_or(usize::MAX,|x|x.0));
            let mut diff = 0.0;
            if a.get(i).is_some_and(|x|x.0==r) { diff += a[i].1; i += 1; }
            if b.get(j).is_some_and(|x|x.0==r) { diff -= b[j].1; j += 1; }
            value += weights[r]*diff*diff;
        }
        diagonal.push(value);
    }
    let scale = diagonal.iter().copied().fold(0.0_f64,f64::max);
    if !scale.is_finite() || scale <= 0.0 { return None; }
    let ridge = scale*1e-10;
    for d in &mut diagonal { *d += ridge; }
    let rhs: Vec<f64> = basis.iter().map(|&(p,r)|signal_scale*(gradient[p]-gradient[r])).collect();
    if rhs.iter().any(|v|!v.is_finite()) { return None; }
    let mut coefficient = vec![0.0;used.len()];
    let mut transpose = vec![0.0;used.len()];
    let mut row = vec![0.0;counts.len()];
    let mut multiply = |v: &[f64], out: &mut [f64]| {
        coefficient.fill(0.0); row.fill(0.0);
        for (&x,&(p,r)) in v.iter().zip(&projected) { coefficient[p] += x; coefficient[r] -= x; }
        for (j,&p) in used.iter().enumerate() {
            if coefficient[j] != 0.0 { for &(r,l) in columns[p] { row[r] += coefficient[j]*l; } }
        }
        for (v,w) in row.iter_mut().zip(&weights) { *v *= w; }
        for (j,&p) in used.iter().enumerate() { transpose[j] = columns[p].iter().map(|&(r,l)|row[r]*l).sum(); }
        for (j,&(p,r)) in projected.iter().enumerate() { out[j] = transpose[p]-transpose[r]+ridge*v[j]; }
    };
    let mut solution = vec![0.0;basis.len()];
    let mut residual = rhs.clone();
    let mut z: Vec<f64> = residual.iter().zip(&diagonal).map(|(r,d)|r/d).collect();
    let mut search = z.clone();
    let mut product = vec![0.0;basis.len()];
    let mut rz: f64 = residual.iter().zip(&z).map(|(r,z)|r*z).sum();
    if !rz.is_finite() || rz <= 0.0 { return None; }
    let target = rz*1e-12;
    for _ in 0..max_iter {
        multiply(&search,&mut product);
        let curvature: f64 = search.iter().zip(&product).map(|(p,h)|p*h).sum();
        if !curvature.is_finite() || curvature <= 0.0 { break; }
        let step = rz/curvature;
        for j in 0..basis.len() { solution[j] += step*search[j]; residual[j] -= step*product[j]; z[j] = residual[j]/diagonal[j]; }
        let next: f64 = residual.iter().zip(&z).map(|(r,z)|r*z).sum();
        if !next.is_finite() || next <= target { break; }
        let beta = next/rz;
        for j in 0..basis.len() { search[j] = z[j]+beta*search[j]; }
        rz = next;
    }
    if solution.iter().any(|v|!v.is_finite()) || solution.iter().zip(&rhs).map(|(a,b)|a*b).sum::<f64>() <= 0.0 { return None; }
    Some(solution)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{em_fit, loglik, EmConfig};
    use isobath_likelihood::LikMatrix;

    fn planted_problem(n: usize, epsilon: f64) -> (LikMatrix,Vec<f64>) {
        let mut planted: Vec<f64> = (0..n).map(|p|1.0+(p*13%n) as f64).collect();
        let total: f64 = planted.iter().sum();
        for t in &mut planted { *t /= total; }
        let mut mat = sprs::TriMat::new((n+1,n));
        let mut counts = vec![0.0;n+1];
        for (p,&theta) in planted.iter().enumerate() {
            // Closely spaced normalized columns with heterogeneous sensitivities.
            let separation = 0.002*(1.0+(p%7) as f64/3.0);
            for (r,count) in counts[..n].iter_mut().enumerate() {
                let l = (1.0-separation)/n as f64 + if r==p {separation} else {0.0};
                mat.add_triplet(r,p,l);
                *count += 1e8*(1.0-epsilon)*theta*l;
            }
        }
        counts[n] = 1e8*epsilon;
        let mut noise = vec![0.0;n+1];noise[n]=1.0;
        (LikMatrix {mat:mat.to_csr(),counts,n_reads:vec![0;n+1],noise_eps:epsilon,noise_q:noise},planted)
    }

    #[test]
    fn sparse_proposal_matches_dense_cholesky_with_two_mass_constraints() {
        let (lik,_) = planted_problem(12,0.05);
        let theta = vec![1.0/12.0;12];
        let mut columns = vec![Vec::new();12];
        for (r,row) in lik.mat.outer_iterator().enumerate() { for (p,&l) in row.iter() { columns[p].push((r,l)); } }
        let y: Vec<f64> = lik.mat.outer_iterator().enumerate().map(|(r,row)|
            0.95*row.iter().map(|(p,l)|theta[p]*l).sum::<f64>()+0.05*lik.noise_q[r]).collect();
        let gradient: Vec<f64> = columns.iter().map(|col|col.iter().map(|&(r,l)|lik.counts[r]*l/y[r]).sum()).collect();
        let basis: Vec<(usize,usize)> = (1..6).map(|p|(p,0)).chain((7..12).map(|p|(p,6))).collect();
        let col_slices: Vec<&[(usize, f64)]> = columns.iter().map(|c| c.as_slice()).collect();
        let dense = dense_direction(&col_slices,&gradient,&basis,&lik.counts,&y,0.95).unwrap();
        let sparse = sparse_direction(&col_slices,&gradient,&basis,&lik.counts,&y,0.95).unwrap();
        for (a,b) in dense.iter().zip(sparse) { assert!((a-b).abs()<1e-7,"dense {a}, sparse {b}"); }
    }

    #[test]
    fn sixty_four_near_collinear_paths_reach_planted_optimum_with_gap() {
        for epsilon in [0.0,0.05] {
            let (lik,planted) = planted_problem(64,epsilon);
            let support: Vec<usize> = (0..64).collect();
            let initial = em_fit(&lik,&support,None,EmConfig {max_iter:0,..Default::default()});
            let fit = em_fit(&lik,&support,None,EmConfig {max_iter:256,tol:1e-12,..Default::default()});
            let optimum = loglik(&lik,&planted);
            eprintln!("64-way epsilon={epsilon}: iters={} gap={} objective_deficit={} initial_deficit={}",fit.iters,fit.optimality_gap,optimum-fit.loglik,optimum-initial.loglik);
            assert!(fit.converged,"{fit:?}");
            assert!(fit.iters<128,"{fit:?}");
            assert!(fit.loglik>=initial.loglik);
            assert!((fit.loglik-optimum).abs()<2e-6,"{fit:?}");
            assert!(optimum-fit.loglik<=fit.optimality_gap+2e-6);
            assert!((fit.theta.iter().sum::<f64>()-1.0).abs()<1e-12);
            for (a,b) in fit.theta.iter().zip(&planted) { assert!((a-b).abs()<2e-6,"{a} vs {b}"); }
        }
    }

    #[test]
    fn large_proposal_preserves_group_masses_fixed_coordinate_and_free_background() {
        let (mut lik,planted) = planted_problem(65,0.08);
        let first: Vec<usize> = (1..33).collect();
        let second: Vec<usize> = (33..65).collect();
        let mass1: f64 = first.iter().map(|&p|planted[p]).sum();
        let mass2: f64 = second.iter().map(|&p|planted[p]).sum();
        // The nuisance background starts away from its known optimum.
        lik.noise_eps = 0.03;
        let fit = crate::fit_partitioned(&lik,&[(&first,mass1),(&second,mass2)],&[(0,planted[0])],None,
            EmConfig {max_iter:256,tol:1e-12,free_eps:true,..Default::default()});
        assert!(fit.converged,"{fit:?}");
        assert!((fit.theta[0]-planted[0]).abs()<1e-15);
        assert!((first.iter().map(|&p|fit.theta[p]).sum::<f64>()-mass1).abs()<1e-12);
        assert!((second.iter().map(|&p|fit.theta[p]).sum::<f64>()-mass2).abs()<1e-12);
        assert!((fit.eps-0.08).abs()<1e-12);
        assert!(fit.theta.iter().all(|t|*t>=0.0));
    }
}
