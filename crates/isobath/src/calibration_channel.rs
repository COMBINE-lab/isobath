//! All-row contaminated likelihood calibration for the optional normalized cell channel.
use super::{decode, encode, Cell};
use isobath_likelihood::{
    graph_walk_noise, path_layout, CellJitterChannel, EndCaseWeights, EndModel,
};
use isobath_locus::BuiltLocus;
use serde::Serialize;

#[derive(Clone, Debug)]
pub struct ChannelCalibrationConfig {
    /// One value fits a fixed alpha; multiple values select by held-out predictive log score.
    pub alphas: Vec<f64>,
    /// Fixed contaminant mixture weight, identical for every compared model.
    pub background_eps: f64,
    /// Stable hash-ranked locus sample; zero means every eligible locus. All its rows are retained.
    pub max_loci: usize,
    /// Compare independent and one-extra-parameter joint endpoint cases on every alpha.
    pub dependent_ends: bool,
}
impl Default for ChannelCalibrationConfig {
    fn default() -> Self {
        Self {
            alphas: vec![0., 0.1, 0.4, 0.8],
            background_eps: 0.02,
            max_loci: 256,
            dependent_ends: false,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ChannelFitDiagnostics {
    pub alpha: f64,
    pub dependent_ends: bool,
    pub case_weights: EndCaseWeights,
    pub case_log_odds_ratio: Option<f64>,
    pub model: EndModel,
    pub training_loglik: f64,
    pub heldout_loglik: Option<f64>,
    pub heldout_loglik_per_read: Option<f64>,
    pub heldout_locus_loglik: Vec<(String, f64)>,
    pub coordinate_passes: usize,
    pub final_coordinate_step: f64,
    pub coordinate_converged: bool,
}
#[derive(Clone, Debug, Serialize)]
pub struct CalibrationLocus {
    pub id: String,
    pub hash: String,
    pub heldout: bool,
    pub rows: usize,
    pub reads: f64,
}
#[derive(Clone, Debug, Serialize)]
pub struct ChannelCalibrationReport {
    pub target: &'static str,
    pub selection_rule: &'static str,
    pub split: &'static str,
    pub n_eligible_loci: usize,
    pub max_loci: usize,
    pub loci: Vec<CalibrationLocus>,
    pub training_rows: usize,
    pub heldout_rows: usize,
    pub training_reads: f64,
    pub heldout_reads: f64,
    pub zero_count_rows: usize,
    pub dropped_selected_rows: usize,
    pub identity_incompatible_read_mass: f64,
    pub channel1_incompatible_read_mass: f64,
    pub background_eps: f64,
    pub background_length_scale: f64,
    pub training_background_polya_rate: f64,
    pub final_background_polya_rate: f64,
    pub candidates: Vec<ChannelFitDiagnostics>,
    pub selected_alpha: f64,
    pub selected_dependent_ends: bool,
    pub case_parameter_bounds: &'static str,
    pub final_model: EndModel,
    pub final_case_weights: EndCaseWeights,
    pub final_case_log_odds_ratio: Option<f64>,
    pub final_loglik: f64,
    pub final_coordinate_converged: bool,
    pub final_coordinate_passes: usize,
    pub final_coordinate_step: f64,
}

struct Row {
    direct: Option<Cell>,
    moved: Vec<Cell>,
    stay: f64,
    total: f64,
    weight: f64,
    background: f64,
}
fn hash(id: &str) -> u64 {
    id.bytes().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ b as u64).wrapping_mul(0x100000001b3)
    })
}
fn pa_rate(loci: &[&BuiltLocus]) -> f64 {
    let mut pa = 0.;
    let mut n = 0.;
    for l in loci {
        for c in &l.classes {
            n += c.count;
            if c.polya {
                pa += c.count;
            }
        }
    }
    if n > 0. {
        (pa / n).clamp(0.001, 0.999)
    } else {
        0.5
    }
}
fn rows(loci: &[&BuiltLocus], background_pa: f64) -> Result<Vec<Row>, String> {
    let mut out = Vec::new();
    for l in loci {
        let p = &l.annotated_paths[0].1;
        let lens: Vec<f64> = l
            .graph
            .segments
            .iter()
            .map(|s| (s.end - s.start) as f64)
            .collect();
        let (prefix, total) = path_layout(p, &|s| lens[s as usize]);
        let h = CellJitterChannel::new(&l.graph, &l.classes, 1.)?;
        let q = graph_walk_noise(&l.graph, &l.classes, 1000., background_pa)?;
        let term = |chain: &[u32], start: u32, end: u32, pa: bool, weight: f64| -> Option<Cell> {
            let i = p.find_chain(chain)?;
            let j = i + chain.len() - 1;
            let stop = prefix[j] + lens[p.0[j] as usize];
            Some(Cell {
                first: lens[p.0[i] as usize],
                last: lens[p.0[j] as usize],
                span: stop - prefix[i],
                total,
                prefix: prefix[i],
                suffix: total - stop,
                start: start as f64,
                end: end as f64,
                pa,
                weight,
            })
        };
        for (ci, c) in l.classes.iter().enumerate() {
            if !c.count.is_finite() || c.count < 0. {
                return Err(format!(
                    "invalid calibration count at {} row{ci}",
                    l.spec.id
                ));
            }
            if !q[ci].is_finite() || q[ci] <= 0. {
                return Err(format!("calibration requires positive graph background at {} row{ci}; no row was dropped",l.spec.id));
            }
            let direct = term(&c.chain, c.start_off, c.end_off, c.polya, 1.);
            let mut moved = Vec::new();
            let mut stay = 0.;
            for z in &h.rows[ci] {
                if z.chain == c.chain && z.start_off == c.start_off && z.end_off == c.end_off {
                    stay += z.weight;
                } else if let Some(t) = term(&z.chain, z.start_off, z.end_off, c.polya, z.weight) {
                    moved.push(t);
                }
            }
            out.push(Row {
                direct,
                moved,
                stay,
                total,
                weight: c.count,
                background: q[ci],
            });
        }
    }
    Ok(out)
}
fn objective(rows: &[Row], model: &EndModel, alpha: f64, eps: f64) -> f64 {
    let mut z = 0.;
    let mut previous = f64::NAN;
    let mut value = 0.;
    for row in rows {
        if row.weight == 0. {
            continue;
        }
        if row.total != previous {
            z = model.joint_normalizer(row.total);
            previous = row.total;
        }
        let term = |c: &Cell| {
            let q = model.joint_coefficients(c.first, c.last, c.span, c.start, c.end, c.pa);
            c.weight * model.joint_numerator(q, c.prefix, c.suffix) / z
        };
        let mut p = row
            .direct
            .as_ref()
            .map_or(0., |c| (1. - alpha * (1. - row.stay)) * term(c));
        if alpha > 0. {
            p += alpha * row.moved.iter().map(term).sum::<f64>();
        }
        value += row.weight * ((1. - eps) * p + eps * row.background).ln();
    }
    value
}
fn encode_cases(model: EndModel, dependent: bool) -> [f64; 7] {
    let old = encode(model);
    let mut x = [old[0], old[1], old[2], old[3], old[4], old[5], 0.];
    if dependent && model.case_weights.is_some() {
        let w = model.joint_cases();
        x[0] = (w.t5_a3 / w.aa).ln();
        x[1] = (w.a5_t3 / w.aa).ln();
        x[6] = w.log_odds_ratio().unwrap_or(0.);
    }
    x
}
fn decode_cases(x: [f64; 7], dependent: bool) -> EndModel {
    let model = decode([x[0], x[1], x[2], x[3], x[4], x[5]]);
    if !dependent {
        return model;
    }
    let logits = [0., x[1], x[0], x[0] + x[1] + x[6]];
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights = logits.map(|v| (v - max).exp());
    let z = weights.iter().sum::<f64>();
    model
        .with_case_weights(EndCaseWeights {
            aa: weights[0] / z,
            a5_t3: weights[1] / z,
            t5_a3: weights[2] / z,
            tt: weights[3] / z,
        })
        .unwrap()
}
fn optimize(
    rows: &[Row],
    alpha: f64,
    eps: f64,
    initial: EndModel,
    dependent: bool,
    eta_start: Option<f64>,
) -> ChannelFitDiagnostics {
    let mut x = encode_cases(initial, dependent);
    if let Some(eta) = eta_start {
        x[6] = eta;
    }
    let mut score = objective(rows, &decode_cases(x, dependent), alpha, eps);
    let mut step = 1.;
    let mut passes = 0;
    for _ in 0..160 {
        passes += 1;
        let mut changed = false;
        for i in 0..if dependent { 7 } else { 6 } {
            let mut best = x;
            for sign in [-1., 1.] {
                let mut trial = x;
                trial[i] = (trial[i] + sign * step).clamp(
                    if i < 4 || i == 6 { -9.21 } else { 10_f64.ln() },
                    if i < 4 || i == 6 {
                        9.21
                    } else {
                        100_000_f64.ln()
                    },
                );
                let score_new = objective(rows, &decode_cases(trial, dependent), alpha, eps);
                if score_new > score + 1e-9 {
                    score = score_new;
                    best = trial;
                }
            }
            changed |= best != x;
            x = best;
        }
        if !changed {
            step *= 0.5;
        }
        if step < 0.0078125 {
            break;
        }
    }
    ChannelFitDiagnostics {
        alpha,
        dependent_ends: dependent,
        case_weights: decode_cases(x, dependent).joint_cases(),
        case_log_odds_ratio: decode_cases(x, dependent).joint_cases().log_odds_ratio(),
        model: decode_cases(x, dependent),
        training_loglik: score,
        heldout_loglik: None,
        heldout_loglik_per_read: None,
        heldout_locus_loglik: vec![],
        coordinate_passes: passes,
        final_coordinate_step: step,
        coordinate_converged: step < 0.0078125,
    }
}
fn multistart(
    rows: &[Row],
    alpha: f64,
    eps: f64,
    first: EndModel,
    dependent: bool,
) -> ChannelFitDiagnostics {
    let second = EndModel {
        t5: 0.9,
        t3: 0.8,
        scale5: 1000.,
        scale3: 1000.,
        ..EndModel::default()
    };
    let mut best = optimize(rows, alpha, eps, first, dependent, None);
    for (start, eta) in if dependent {
        vec![(first, Some(-2.)), (first, Some(2.)), (second, None)]
    } else {
        vec![(second, None)]
    } {
        let fit = optimize(rows, alpha, eps, start, dependent, eta);
        if fit.training_loglik > best.training_loglik {
            best = fit;
        }
    }
    best
}

/// Fit/compare fixed-alpha models using exactly the same selected observations and a fixed
/// positive contaminant law. Only training rows determine training nuisance parameters and the
/// background PA rate used to score held-out rows. Final refitting may then use all selected rows.
pub fn fit_joint_channel(
    loci: &[BuiltLocus],
    min_reads: usize,
    cfg: &ChannelCalibrationConfig,
) -> Result<(EndModel, f64, ChannelCalibrationReport), String> {
    if cfg.alphas.is_empty()
        || cfg
            .alphas
            .iter()
            .any(|a| !a.is_finite() || !(0.0..=1.0).contains(a))
    {
        return Err("channel calibration needs alpha values in [0,1]".into());
    }
    if !cfg.background_eps.is_finite() || cfg.background_eps <= 0. || cfg.background_eps >= 1. {
        return Err("calibration background eps must be strictly between zero and one".into());
    }
    let mut chosen: Vec<&BuiltLocus> = loci
        .iter()
        .filter(|l| l.annotated_paths.len() == 1 && l.n_reads >= min_reads)
        .collect();
    let n_eligible = chosen.len();
    chosen.sort_by_key(|l| (hash(&l.spec.id), l.spec.id.as_str()));
    if cfg.max_loci > 0 {
        chosen.truncate(cfg.max_loci);
    }
    if chosen.is_empty() {
        return Err("no eligible single-annotation loci for channel calibration".into());
    }
    if chosen.iter().any(|l| l.observation_version != 2) {
        return Err("channel calibration requires physical observation version2".into());
    }
    let mut train: Vec<_> = chosen
        .iter()
        .copied()
        .filter(|l| !hash(&l.spec.id).is_multiple_of(5))
        .collect();
    let mut test: Vec<_> = chosen
        .iter()
        .copied()
        .filter(|l| hash(&l.spec.id).is_multiple_of(5))
        .collect();
    let mut alphas = cfg.alphas.clone();
    alphas.sort_by(f64::total_cmp);
    alphas.dedup();
    if train.is_empty() || test.is_empty() {
        if alphas.len() > 1 || cfg.dependent_ends {
            return Err(
                "channel model selection needs nonempty fixed training and held-out locus folds"
                    .into(),
            );
        }
        train = chosen.clone();
        test.clear();
    }
    let train_pa = pa_rate(&train);
    let train_rows = rows(&train, train_pa)?;
    let test_rows = rows(&test, train_pa)?;
    let train_reads: f64 = train_rows.iter().map(|r| r.weight).sum();
    let test_reads: f64 = test_rows.iter().map(|r| r.weight).sum();
    if train_reads <= 0. {
        return Err("channel calibration needs positive training read mass".into());
    }
    let identity = multistart(
        &train_rows,
        0.,
        cfg.background_eps,
        EndModel::default(),
        false,
    );
    let mut candidates = Vec::new();
    for alpha in alphas {
        let independent = if alpha == 0. {
            identity.clone()
        } else {
            multistart(
                &train_rows,
                alpha,
                cfg.background_eps,
                identity.model,
                false,
            )
        };
        let fits = if cfg.dependent_ends {
            let dependent = multistart(
                &train_rows,
                alpha,
                cfg.background_eps,
                independent.model,
                true,
            );
            vec![independent, dependent]
        } else {
            vec![independent]
        };
        for mut fit in fits {
            if test_reads > 0. {
                let score = objective(&test_rows, &fit.model, alpha, cfg.background_eps);
                fit.heldout_loglik = Some(score);
                fit.heldout_loglik_per_read = Some(score / test_reads);
            }
            let mut offset = 0;
            for l in &test {
                let end = offset + l.classes.len();
                fit.heldout_locus_loglik.push((
                    l.spec.id.clone(),
                    objective(
                        &test_rows[offset..end],
                        &fit.model,
                        alpha,
                        cfg.background_eps,
                    ),
                ));
                offset = end;
            }
            tracing::info!(
                "channel calibration alpha={alpha}, dependent={}: train {:.3}, heldout {:?}, coordinate_converged={}",
            fit.dependent_ends,
            fit.training_loglik,
            fit.heldout_loglik,
            fit.coordinate_converged
        );
            candidates.push(fit);
        }
    }
    let mut best = 0;
    for i in 1..candidates.len() {
        if candidates[i].heldout_loglik.unwrap_or(f64::NEG_INFINITY)
            > candidates[best].heldout_loglik.unwrap_or(f64::NEG_INFINITY) + 1e-9
        {
            best = i;
        }
    }
    let selected = &candidates[best];
    let final_pa = pa_rate(&chosen);
    let all_rows = rows(&chosen, final_pa)?;
    let final_fit = multistart(
        &all_rows,
        selected.alpha,
        cfg.background_eps,
        selected.model,
        selected.dependent_ends,
    );
    let records = chosen
        .iter()
        .map(|l| CalibrationLocus {
            id: l.spec.id.clone(),
            hash: format!("{:016x}", hash(&l.spec.id)),
            heldout: test.iter().any(|t| t.spec.id == l.spec.id),
            rows: l.classes.len(),
            reads: l.classes.iter().map(|c| c.count).sum(),
        })
        .collect();
    let report=ChannelCalibrationReport{
        target:"all observed physical cells on a fixed hash-ranked sample of single-annotation loci; one annotated signal plus fixed graph-walk contamination",
        selection_rule:"maximum held-out predictive log score among requested alpha and optional dependent-case variants; ties choose smaller alpha then independent cases; one alpha without dependence is a fixed-specification fit",
        split:if test.is_empty(){"fixed-specification fit with no held-out fold; all selected rows used for training"}else{"FNV-1a-64(locus ID)%5==0 held out; training-only PA background estimate used on both folds"},
        n_eligible_loci:n_eligible,max_loci:cfg.max_loci,loci:records,training_rows:train_rows.len(),heldout_rows:test_rows.len(),training_reads:train_reads,heldout_reads:test_reads,
        zero_count_rows:all_rows.iter().filter(|r|r.weight==0.).count(),dropped_selected_rows:0,
        identity_incompatible_read_mass:all_rows.iter().filter(|r|r.direct.is_none()).map(|r|r.weight).sum(),
        channel1_incompatible_read_mass:all_rows.iter().filter(|r|r.direct.is_none()&&r.moved.is_empty()).map(|r|r.weight).sum(),
        background_eps:cfg.background_eps,background_length_scale:1000.,training_background_polya_rate:train_pa,final_background_polya_rate:final_pa,
        selected_alpha:selected.alpha,selected_dependent_ends:selected.dependent_ends,
        case_parameter_bounds:"log-linear baseline tail logits b5,b3 and dependence log odds eta in [-9.21,9.21]; weights proportional to (1,exp(b3),exp(b5),exp(b5+b3+eta)); scale5/3 in [10,100000] bp",
        final_model:final_fit.model,final_case_weights:final_fit.model.joint_cases(),final_case_log_odds_ratio:final_fit.model.joint_cases().log_odds_ratio(),
        final_loglik:final_fit.training_loglik,final_coordinate_converged:final_fit.coordinate_converged,final_coordinate_passes:final_fit.coordinate_passes,final_coordinate_step:final_fit.final_coordinate_step,candidates,
    };
    Ok((final_fit.model, report.selected_alpha, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use isobath_graph::{EdgeKind, GraphExport, Path, Segment};
    use isobath_likelihood::{LikMatrix, LikelihoodModel};
    use isobath_reads::ReadClass;
    fn fixture(id: String) -> BuiltLocus {
        let graph = GraphExport {
            segments: vec![
                Segment {
                    id: 0,
                    start: 0,
                    end: 20,
                },
                Segment {
                    id: 1,
                    start: 20,
                    end: 21,
                },
                Segment {
                    id: 2,
                    start: 21,
                    end: 41,
                },
            ],
            edges: vec![(0, 1, EdgeKind::Adjacent), (1, 2, EdgeKind::Adjacent)],
            sources: vec![(1, true)],
            sinks: vec![(1, true)],
        };
        let mut classes = Vec::new();
        for a in 0..3 {
            for b in a..3 {
                for pa in [false, true] {
                    classes.push(ReadClass {
                        chain: (a..=b).collect(),
                        polya: pa,
                        count: 1.,
                        n_reads: 1,
                        gstart_q: 0,
                        gend_q: 0,
                        alts: vec![],
                        err_alts: vec![],
                        junction_error: 0.,
                        at_start: false,
                        at_end: false,
                        start_off: 10,
                        end_off: 10,
                        termini: vec![],
                    });
                }
            }
        }
        let p = Path(vec![1]);
        let m = EndModel {
            polya_sens: 0.8,
            ..EndModel::default()
        };
        let h = CellJitterChannel::new(&graph, &classes, 0.4).unwrap();
        let q = graph_walk_noise(&graph, &classes, 1000., 0.2).unwrap();
        let lik = LikMatrix::build_with_channel(
            &LikelihoodModel::L1(m),
            &classes,
            std::slice::from_ref(&p),
            &|s| if s == 1 { 1. } else { 20. },
            &h,
        );
        for (i, c) in classes.iter_mut().enumerate() {
            c.count = 10_000. * (0.98 * lik.mat.get(i, 0).copied().unwrap_or(0.) + 0.02 * q[i]);
        }
        BuiltLocus {
            junction_correction:None,
            observation_version: 2,
            end_overhang_tol: 0,
            n_end_overhang_corrected: 0,
            end_support: Some(vec![]),
            end_refinements: Some(vec![]),
            spec: isobath_locus::LocusSpec {
                id,
                chrom: "chr1".into(),
                strand: '+',
                start: 0,
                end: 41,
                transcripts: vec![0],
            },
            graph,
            classes,
            annotated_paths: vec![("annotation".into(), p)],
            annotated_original_exons: None,
            n_reads: 10_000,
            n_unassignable: 0,
            n_paths: 1.,
            end_refine: vec![],
            junction_seq_meta: None,
            end_seq_meta: None,
            phased_junction_pairs: None,
        }
    }
    #[test]
    fn incompatible_rows_remain_in_the_same_contaminated_likelihood_for_every_alpha() {
        let model = EndModel::default();
        let empty = Row {
            direct: None,
            moved: vec![],
            stay: 1.,
            total: 100.,
            weight: 7.,
            background: 0.01,
        };
        let expected = 7_f64 * (0.02_f64 * 0.01).ln();
        for alpha in [0., 0.4, 1.] {
            assert!(
                (objective(std::slice::from_ref(&empty), &model, alpha, 0.02) - expected).abs()
                    < 1e-12
            );
        }
    }

    #[test]
    fn zero_dependence_recovers_independent_cases_and_dependent_fit_recovers_signal() {
        let m = EndModel {
            t5: 0.3,
            t3: 0.2,
            scale5: 30.,
            scale3: 75.,
            ..EndModel::default()
        };
        let independent = encode_cases(m, false);
        let explicit = decode_cases(independent, true);
        assert!(explicit.joint_cases().log_odds_ratio().unwrap().abs() < 1e-14);
        for total in [1., 21., 1000.] {
            assert!((explicit.joint_normalizer(total) - m.joint_normalizer(total)).abs() < 1e-14);
        }
        let mut rr = Vec::new();
        for i in 0..20 {
            for j in 0..20 {
                if (i + j) * 20 >= 400 {
                    continue;
                }
                for pa in [false, true] {
                    let cell = Cell {
                        first: 400.,
                        last: 400.,
                        span: 400.,
                        total: 400.,
                        prefix: 0.,
                        suffix: 0.,
                        start: (20 * i + 10) as f64,
                        end: (20 * j + 10) as f64,
                        pa,
                        weight: 1.,
                    };
                    rr.push(Row {
                        direct: Some(cell),
                        moved: vec![],
                        stay: 1.,
                        total: 400.,
                        weight: 1.,
                        background: 0.,
                    });
                }
            }
        }
        let n_rows = rr.len() as f64;
        for r in &mut rr {
            r.background = 1. / n_rows;
        }
        // Expected counts generated by the complete convolved law, on every physical row.
        let mut x = independent;
        x[6] = 2.5;
        let truth = decode_cases(x, true);
        for r in &mut rr {
            r.weight = 1.;
            r.weight = 50_000. * objective(std::slice::from_ref(r), &truth, 0.4, 0.02).exp();
        }
        let null = multistart(&rr, 0.4, 0.02, m, false);
        let alternative = multistart(&rr, 0.4, 0.02, null.model, true);
        assert!(alternative.training_loglik > null.training_loglik + 5.);
        assert!(alternative.case_log_odds_ratio.unwrap() > 0.5);
    }

    #[test]
    fn expanded_calibration_objective_equals_the_complete_convolved_matrix() {
        let l = fixture("all_rows".into());
        let pa = 0.27;
        let rr = rows(&[&l], pa).unwrap();
        assert_eq!(rr.len(), l.classes.len());
        assert!(rr.iter().any(|r| r.direct.is_none()));
        let base_model = EndModel {
            t5: 0.6,
            t3: 0.7,
            scale5: 25.,
            scale3: 91.,
            ..EndModel::default()
        };
        let q = graph_walk_noise(&l.graph, &l.classes, 1000., pa).unwrap();
        for dependent in [false, true] {
            let model = if dependent {
                base_model
                    .with_case_weights(EndCaseWeights {
                        aa: 0.4,
                        a5_t3: 0.05,
                        t5_a3: 0.1,
                        tt: 0.45,
                    })
                    .unwrap()
            } else {
                base_model
            };
            for alpha in [0., 0.4, 1.] {
                let h = CellJitterChannel::new(&l.graph, &l.classes, alpha).unwrap();
                let lik = LikMatrix::build_with_channel(
                    &LikelihoodModel::L1(model),
                    &l.classes,
                    &[l.annotated_paths[0].1.clone()],
                    &|s| if s == 1 { 1. } else { 20. },
                    &h,
                );
                let expected = l
                    .classes
                    .iter()
                    .enumerate()
                    .map(|(i, c)| {
                        c.count
                            * (0.98 * lik.mat.get(i, 0).copied().unwrap_or(0.) + 0.02 * q[i]).ln()
                    })
                    .sum::<f64>();
                assert!((objective(&rr, &model, alpha, 0.02) - expected).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn expected_cell_cv_selects_channel_without_heldout_nuisance_leakage() {
        let mut loci: Vec<_> = (0..12)
            .map(|i| fixture(format!("calibration_{i}")))
            .collect();
        assert!(loci.iter().any(|l| hash(&l.spec.id).is_multiple_of(5)));
        let cfg = ChannelCalibrationConfig {
            alphas: vec![0., 0.4, 0.8],
            background_eps: 0.02,
            max_loci: 0,
            dependent_ends: false,
        };
        let (_, alpha, first) = fit_joint_channel(&loci, 1, &cfg).unwrap();
        assert_eq!(alpha, 0.4);
        assert_eq!(first.dropped_selected_rows, 0);
        assert_eq!(
            first.training_rows + first.heldout_rows,
            loci.iter().map(|l| l.classes.len()).sum::<usize>()
        );
        assert!(first.identity_incompatible_read_mass > first.channel1_incompatible_read_mass);
        for l in &mut loci {
            if hash(&l.spec.id).is_multiple_of(5) {
                for c in &mut l.classes {
                    if c.polya {
                        c.count *= 0.2;
                    }
                }
            }
        }
        let (_, _, second) = fit_joint_channel(&loci, 1, &cfg).unwrap();
        assert_eq!(
            first.training_background_polya_rate,
            second.training_background_polya_rate
        );
        for (a, b) in first.candidates.iter().zip(&second.candidates) {
            assert_eq!(a.model, b.model);
            assert_eq!(a.training_loglik, b.training_loglik);
            assert_ne!(a.heldout_loglik, b.heldout_loglik);
        }
    }
}
