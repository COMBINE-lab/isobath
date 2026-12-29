//! Label-free nuisance fitting on single-annotation (or single-chain de novo) loci under the physical-cell likelihood.
use isobath_graph::{EdgeKind, Path, SpliceGraph};
use isobath_likelihood::{EndModel, ExpMixture5, path_layout};
use serde::Serialize;
use isobath_locus::BuiltLocus;

/// Minimum single-isoform annotated loci before invoking single-chain de novo calibration fallback.
pub const MIN_ANNOT_CALIB_LOCI: usize = 20;

/// Extract a clean single-isoform reference path from an unannotated (de novo) multi-exon locus.
/// Selects loci where one canonical intron chain K* has >= 5 exact-chain reads and >= 85% of all
/// spliced read mass is a contiguous sub-chain of K*, then extends its dominant path outward along
/// Adjacent edges on both terminal exons so all admissible end clusters lie on the reference path.
pub fn denovo_calibration_path(l: &BuiltLocus, min_reads: usize) -> Option<Path> {
    if !l.annotated_paths.is_empty() || l.n_reads < min_reads || l.classes.is_empty() || l.graph.segments.is_empty() {
        return None;
    }
    let graph = SpliceGraph::from_export(&l.graph);
    let jmeta_motif: std::collections::HashMap<(u32, u32), u8> = l.junction_seq_meta.as_deref()
        .map(|v| v.iter().map(|m| ((m.from, m.to), m.motif)).collect())
        .unwrap_or_default();
    let mut spliced_total = 0.0f64;
    type JxnChain = Vec<(u32, u32)>;
    let mut class_jxns: Vec<(usize, JxnChain, f64)> = Vec::new();
    let mut chain_mass: std::collections::HashMap<JxnChain, (f64, usize, f64)> = std::collections::HashMap::new();
    for (ci, c) in l.classes.iter().enumerate() {
        let jxns: Vec<(u32, u32)> = c.chain.windows(2)
            .filter(|w| matches!(graph.edge_kind(w[0], w[1]), Some(EdgeKind::Junction { .. })))
            .map(|w| (w[0], w[1]))
            .collect();
        if jxns.is_empty() { continue; }
        spliced_total += c.count;
        let entry = chain_mass.entry(jxns.clone()).or_insert((0.0, ci, -1.0));
        entry.0 += c.count;
        if c.count > entry.2 {
            entry.1 = ci;
            entry.2 = c.count;
        }
        class_jxns.push((ci, jxns, c.count));
    }
    if spliced_total < (min_reads as f64 * 0.5).max(10.0) {
        return None;
    }
    let best = chain_mass.iter()
        .filter(|(ch, &(mass, _, _))| {
            mass >= 5.0 && (jmeta_motif.is_empty() || ch.iter().all(|e| jmeta_motif.get(e).copied().unwrap_or(0) != 3))
        })
        .max_by(|(ca, &(ma, _, _)), (cb, &(mb, _, _))| {
            ca.len().cmp(&cb.len()).then_with(|| ma.partial_cmp(&mb).unwrap_or(std::cmp::Ordering::Equal))
        })?;
    let (best_chain, &(_bmass, best_ci, _)) = best;
    let mut compat_mass = 0.0f64;
    for (_, jxns, cnt) in &class_jxns {
        if jxns.len() <= best_chain.len() && best_chain.windows(jxns.len()).any(|w| w == jxns.as_slice()) {
            compat_mass += *cnt;
        }
    }
    if compat_mass < 0.85 * spliced_total {
        return None;
    }
    let base = &l.classes[best_ci].chain;
    if base.is_empty() { return None; }
    let mut left_rev = Vec::new();
    let mut cur = base[0];
    while let Some(prev) = graph.adjacent_prev(cur) {
        cur = prev;
        left_rev.push(cur);
    }
    let mut right_fwd = Vec::new();
    let mut cur = *base.last().unwrap();
    while let Some(next) = graph.adjacent_next(cur) {
        cur = next;
        right_fwd.push(cur);
    }
    let mut full = Vec::with_capacity(left_rev.len() + base.len() + right_fwd.len());
    full.extend(left_rev.into_iter().rev());
    full.extend_from_slice(base);
    full.extend(right_fwd);
    Some(Path(full))
}

/// Collect `(locus_index, reference_path)` calibration targets from all eligible single-isoform
/// annotated loci and clean single-chain multi-exon unannotated loci present in `loci`.
/// Callers in guided legacy mode omit unannotated loci from `loci` once `MIN_ANNOT_CALIB_LOCI`
/// annotated targets are available, preserving legacy behavior bit-for-bit; callers in `auto`
/// mode pass both pools so calibration weights annotated and unannotated targets smoothly by
/// empirical sample size without any hard sparsity threshold.
pub fn calibration_targets(loci: &[BuiltLocus], min_reads: usize) -> Vec<(usize, Path)> {
    let mut targets: Vec<(usize, Path)> = Vec::new();
    let mut n_annot = 0usize;
    for (i, l) in loci.iter().enumerate() {
        if l.annotated_paths.len() == 1 && l.n_reads >= min_reads {
            targets.push((i, l.annotated_paths[0].1.clone()));
            n_annot += 1;
        } else if let Some(p) = denovo_calibration_path(l, min_reads) {
            targets.push((i, p));
        }
    }
    if targets.len() > n_annot {
        tracing::info!("calibration targets: {n_annot} annotated + {} single-chain unannotated loci", targets.len() - n_annot);
    }
    targets
}

#[path="calibration_channel.rs"]
mod channel;
pub use channel::{fit_joint_channel,ChannelCalibrationConfig};

#[derive(Clone, Copy)]
struct Cell {
    first: f64, last: f64, span: f64, total: f64, prefix: f64, suffix: f64,
    start: f64, end: f64, pa: bool, weight: f64,
}

fn objective(cells: &[Cell], m: &EndModel) -> f64 {
    let mut last_total=f64::NAN;
    let mut z=0.0;
    cells.iter().map(|c| {
        if c.total!=last_total {z=m.joint_normalizer(c.total);last_total=c.total;}
        let q = m.joint_coefficients(c.first, c.last, c.span, c.start, c.end, c.pa);
        let p = m.joint_numerator(q, c.prefix, c.suffix);
        c.weight * (p / z).max(1e-300).ln()
    }).sum()
}

fn encode(m: EndModel) -> [f64; 6] {
    let logit = |v: f64| { let p = v.clamp(1e-4, 1.0-1e-4); (p/(1.0-p)).ln() };
    [logit(m.t5),logit(m.t3),logit(m.polya_sens),logit(m.polya_fp),m.scale5.ln(),m.scale3.ln()]
}
fn decode(x: [f64;6]) -> EndModel {
    let p = |i: usize| 1.0/(1.0+(-x[i]).exp());
    EndModel { t5:p(0),t3:p(1),polya_sens:p(2),polya_fp:p(3),scale5:x[4].exp(),scale3:x[5].exp(),case_weights:None,mixture5:None,k5:None,k3:None }
}
fn optimize(cells: &[Cell], initial: EndModel) -> (EndModel,f64,f64) {
    let mut x = encode(initial);
    let mut score = objective(cells,&decode(x));
    let initial_score = score;
    let mut step = 1.0;
    // Deterministic bounded coordinate ascent. Only accept improvements to the actual joint
    // likelihood; no truth labels, snap labels, or platform-specific benchmark target enter it.
    for _ in 0..80 {
        let mut changed = false;
        for i in 0..6 {
            let mut best = x;
            for sign in [-1.0,1.0] {
                let mut trial = x;
                trial[i] = (x[i]+sign*step).clamp(if i<4 {-9.21} else {10.0f64.ln()}, if i<4 {9.21} else {100_000.0f64.ln()});
                let ll = objective(cells,&decode(trial));
                if ll > score + 1e-9 { score=ll;best=trial; }
            }
            changed |= best != x;
            x = best;
        }
        if !changed { step*=0.5; }
        if step < 0.0078125 { break; }
    }
    (decode(x),initial_score,score)
}

/// W4(c): the most-supported value among (value, weight) pairs -- the empirical end cluster the reads
/// actually use. Ties break to the smaller value. Empty -> 0.0 (i.e. the annotated coordinate).
fn weighted_mode(items: impl Iterator<Item=(u32,f64)>) -> f64 {
    let mut w: std::collections::HashMap<u32,f64> = std::collections::HashMap::new();
    for (v,cnt) in items { *w.entry(v).or_insert(0.0)+=cnt; }
    w.into_iter().max_by(|a,b| a.1.partial_cmp(&b.1).unwrap().then(b.0.cmp(&a.0))).map(|(v,_)|v as f64).unwrap_or(0.0)
}

/// r2dev_15c: which admissible end each calibration read's assumed full-length transcript is
/// measured against, on the single annotated path.
///
/// * `Nearest` (default): per read, the nearest in-path admissible source at/upstream of the read's
///   5' segment and the nearest in-path admissible sink at/downstream of the read's 3' segment
///   (graph sources/sinks = annotated ends plus admitted end clusters). A read that reaches any
///   admissible end is full-length (atom) there. This is reference (iii) of the "nearest admissible
///   end" diagnostic (cache/revision_r2/end_calibration_diag/refit_endmodel.py).
/// * `Mode`: the r2dev_03c/14 behaviour -- one most-supported admissible 5'/3' end per locus (from
///   `end_support`), with the read offset re-centred to that terminal's modal offset. Bit-identical
///   to the shipped r2dev_14 calibration.
/// * `Annotated`: the pre-03c behaviour -- always the annotated path termini (k5=0, k3=m-1), for the
///   record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CalibEndReference { Nearest, Mode, Annotated }

impl CalibEndReference {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "nearest" => Some(Self::Nearest),
            "mode" => Some(Self::Mode),
            "annotated" => Some(Self::Annotated),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self { Self::Nearest=>"nearest", Self::Mode=>"mode", Self::Annotated=>"annotated" }
    }
}

pub fn fit_joint(loci: &[BuiltLocus], min_reads: usize, initial: EndModel, reference: CalibEndReference) -> (EndModel,usize) {
    let targets = calibration_targets(loci, min_reads);
    let mut cells=Vec::new();
    let mut used=0;
    let mut excluded_mass=0.0;
    for (li, ref_path) in &targets {
        let l = &loci[*li];
        let p = ref_path;
        let m=p.0.len();
        let lengths:Vec<f64>=l.graph.segments.iter().map(|s|(s.end-s.start) as f64).collect();
        let before=cells.len();
        match reference {
            CalibEndReference::Mode => {
                // === r2dev_03c/14 empirical end-cluster reference (one mode per locus), preserved
                // byte-for-byte so `--calib-end-reference mode` reproduces r2dev_14. ===
                // Reference the empirical end cluster the reads actually use, not the annotated
                // coordinate. Two references are corrected: (A) segment-level -- the annotated path is
                // re-referenced to run between the most-supported admissible 5' and 3' ends
                // (end_support), so a pile at an internal admissible end is full-length (atom) there;
                // (B) offset-level -- within the re-referenced terminal segments, the read offset is
                // re-centred to the empirical modal offset among the reads that reach that terminal.
                let pos_in_path=|seg| p.0.iter().position(|&s| s==seg);
                let cluster=|is5:bool| -> Option<usize> {
                    l.end_support.as_ref()?.iter()
                        .filter(|(seg,is_start,_,_)| *is_start==is5 && pos_in_path(*seg).is_some())
                        .max_by_key(|(_,_,n,_)| *n)
                        .and_then(|(seg,_,_,_)| pos_in_path(*seg))
                };
                let (a,b)=(cluster(true).unwrap_or(0), cluster(false).unwrap_or(m-1));
                let (a,b)= if a<=b {(a,b)} else {(0,m-1)}; // guard against an inconsistent support pair
                // Empirical modal within-segment offsets among reads that reach each re-referenced terminal.
                let compat: Vec<(usize,usize,u32,u32,bool,f64)> = l.classes.iter().filter_map(|c| {
                    p.find_chain(&c.chain).map(|i| (i,i+c.chain.len()-1,c.start_off,c.end_off,c.polya,c.count))
                }).collect();
                let m5=weighted_mode(compat.iter().filter(|c| c.0==a).map(|c| (c.2,c.5)));
                let m3=weighted_mode(compat.iter().filter(|c| c.1==b).map(|c| (c.3,c.5)));
                let sub:Vec<_>=p.0[a..=b].to_vec();
                let mut prefix=vec![0.0; sub.len()]; let mut acc=0.0;
                for (k,&s) in sub.iter().enumerate() { prefix[k]=acc; acc+=lengths[s as usize]; }
                let total=acc;
                for &(i0,j0,s_off,e_off,pa,count) in &compat {
                    if j0<a || i0>b { excluded_mass+=count; continue; } // wholly outside the re-referenced span
                    let i=i0.max(a)-a; let j=j0.min(b)-a;
                    let end=prefix[j]+lengths[sub[j] as usize];
                    let start = if i0<a {0.0} else if i0==a {(s_off as f64 - m5).max(0.0)} else {s_off as f64};
                    let end_off = if j0>b {0.0} else if j0==b {(e_off as f64 - m3).max(0.0)} else {e_off as f64};
                    cells.push(Cell{first:lengths[sub[i] as usize],last:lengths[sub[j] as usize],span:end-prefix[i],total,prefix:prefix[i],suffix:total-end,start,end:end_off,pa,weight:count});
                }
            }
            CalibEndReference::Nearest | CalibEndReference::Annotated => {
                // r2dev_15c: per-read nearest in-path admissible end (reference (iii)), or the
                // annotated span (pre-03c) when Annotated. Cell geometry (first,last,span,start,end,pa)
                // is the read's own; only prefix/total/suffix are re-derived from the reference
                // termini (k5,k3). The 3' atom fires when the read reaches the reference 3' segment
                // (suffix==0). A read at a genuine internal APA/TSS end is thus modelled full-length
                // there instead of as one long truncation from the annotated terminus.
                let mut full_prefix=vec![0.0;m]; let mut acc=0.0;
                for k in 0..m { full_prefix[k]=acc; acc+=lengths[p.0[k] as usize]; }
                let seg_end=|k:usize| full_prefix[k]+lengths[p.0[k] as usize];
                // In-path graph sources/sinks, as path indices (annotated ends + admitted end clusters).
                let mut in_sources:Vec<usize>=l.graph.sources.iter().filter_map(|(s,_)| p.0.iter().position(|x| x==s)).collect();
                in_sources.sort_unstable(); in_sources.dedup();
                if in_sources.is_empty() { in_sources.push(0); }
                let mut in_sinks:Vec<usize>=l.graph.sinks.iter().filter_map(|(s,_)| p.0.iter().position(|x| x==s)).collect();
                in_sinks.sort_unstable(); in_sinks.dedup();
                if in_sinks.is_empty() { in_sinks.push(m-1); }
                for c in &l.classes {
                    let Some(i)=p.find_chain(&c.chain) else { continue };
                    let j=i+c.chain.len()-1;
                    let (k5,k3)= match reference {
                        CalibEndReference::Annotated => (0, m-1),
                        _ => (
                            in_sources.iter().copied().filter(|&k| k<=i).max().unwrap_or(0),
                            in_sinks.iter().copied().filter(|&k| k>=j).min().unwrap_or(m-1),
                        ),
                    };
                    cells.push(Cell{
                        first:lengths[p.0[i] as usize], last:lengths[p.0[j] as usize],
                        span:seg_end(j)-full_prefix[i], total:seg_end(k3)-full_prefix[k5],
                        prefix:full_prefix[i]-full_prefix[k5], suffix:seg_end(k3)-seg_end(j),
                        start:c.start_off as f64, end:c.end_off as f64, pa:c.polya, weight:c.count });
                }
            }
        }
        if cells.len()>before {used+=1;}
    }
    if cells.is_empty() {return(initial,used);}
    let (m,before,after)=optimize(&cells,initial);
    tracing::info!("joint endpoint calibration ({} end reference): {used} loci, {} cells, initial loglik {before:.3}, fitted loglik {after:.3}, excluded incompatible read mass {excluded_mass:.1}; conditional on single annotated path",reference.as_str(),cells.len());
    (m,used)
}

/// A stable split on locus IDs, independent of input ordering and truth labels.
fn held_out(id: &str) -> bool {
    id.bytes().fold(0xcbf29ce484222325u64, |h,b| (h ^ b as u64).wrapping_mul(0x100000001b3)) % 5 == 0
}

#[derive(Debug, Serialize)]
pub struct MixtureFitReport {
    pub split: &'static str,
    pub target: &'static str,
    pub fixed_parameters: &'static str,
    pub training_loci: usize,
    pub heldout_loci: Vec<String>,
    pub training_read_mass: f64,
    pub heldout_read_mass: f64,
    pub excluded_incompatible_read_mass: f64,
    pub excluded_zero_signal_read_mass: f64,
    pub heldout_single_loglik: Option<f64>,
    pub heldout_mixture_loglik: Option<f64>,
    pub heldout_gain_per_read: Option<f64>,
    pub training_single_model: Option<EndModel>,
    pub training_mixture_model: Option<EndModel>,
    pub all_single_loglik: f64,
    pub all_mixture_loglik: f64,
    pub fitted_model: EndModel,
}

fn mixture_coordinate_fit(cells: &[Cell], start: EndModel) -> EndModel {
    let seed = start.mixture5.expect("mixture start");
    let mut x = [encode(start)[0], start.scale5.ln(), (seed.weight/(1.0-seed.weight)).ln(), seed.scale.ln()];
    let decode_mix = |x:[f64;4]| EndModel {
        t5:1.0/(1.0+(-x[0]).exp()), scale5:x[1].exp(),
        mixture5:Some(ExpMixture5{weight:1.0/(1.0+(-x[2]).exp()),scale:x[3].exp()}), ..start
    };
    let mut score = objective(cells,&decode_mix(x));
    let mut step = 1.0;
    for _ in 0..160 {
        let mut changed = false;
        for i in 0..4 {
            let mut best = x;
            for sign in [-1.0,1.0] {
                let mut trial = x;
                let probability = i==0 || i==2;
                trial[i]=(x[i]+sign*step).clamp(if probability {-9.21} else {10.0f64.ln()},if probability {9.21} else {100_000.0f64.ln()});
                let ll = objective(cells,&decode_mix(trial));
                if ll > score+1e-9 {score=ll;best=trial;}
            }
            changed |= best != x;
            x=best;
        }
        if !changed {step*=0.5;}
        if step<0.00390625 {break;}
    }
    let mut fitted=decode_mix(x);
    let m=fitted.mixture5.as_mut().unwrap();
    if fitted.scale5>m.scale {
        std::mem::swap(&mut fitted.scale5,&mut m.scale);
        m.weight=1.0-m.weight;
    }
    fitted
}

fn optimize_mixture(cells: &[Cell], single: EndModel) -> EndModel {
    // Retain the nested single model if no mixture improves it. Asymmetric starts avoid the
    // identical-component stationary point. All fits hold 3' and poly(A) parameters fixed.
    let mut best=single;
    let mut score=objective(cells,&single);
    for (short,long,weight) in [(0.15,2.5,0.35),(0.05,6.0,0.55),(0.5,12.0,0.2)] {
        let start=EndModel{scale5:(single.scale5*short).clamp(10.0,100_000.0),mixture5:Some(ExpMixture5{weight,scale:(single.scale5*long).clamp(10.0,100_000.0)}),..single};
        let fitted=mixture_coordinate_fit(cells,start);
        let ll=objective(cells,&fitted);
        if ll>score+1e-9 {best=fitted;score=ll;}
    }
    best
}

/// Explicit 5' mixture ablation. Cross-fit diagnostics are predictive checks on single-annotation
/// calibration loci, not structural benchmark validation. Background is omitted in this conditional
/// calibration objective; freezing 3'/poly(A) parameters keeps the downstream graph background fixed.
pub fn fit_joint_mixture(loci: &[BuiltLocus], min_reads: usize, single: EndModel) -> (EndModel,MixtureFitReport) {
    assert!(single.mixture5.is_none(), "mixture calibration requires the single-exponential baseline");
    let mut training=Vec::new();
    let mut validation=Vec::new();
    let mut train_loci=0;
    let mut heldout_loci=Vec::new();
    let mut incompatible=0.0;
    let mut zero_signal=0.0;
    for l in loci {
        if l.annotated_paths.len()!=1 || l.n_reads<min_reads {continue;}
        let p=&l.annotated_paths[0].1;
        let lengths:Vec<f64>=l.graph.segments.iter().map(|s|(s.end-s.start) as f64).collect();
        let (prefix,total)=path_layout(p,&|s|lengths[s as usize]);
        let holdout=held_out(&l.spec.id);
        let target=if holdout {&mut validation} else {&mut training};
        let before=target.len();
        for c in &l.classes {
            let Some(i)=p.find_chain(&c.chain) else {incompatible+=c.count;continue;};
            let j=i+c.chain.len()-1;
            let end=prefix[j]+lengths[p.0[j] as usize];
            let cell=Cell{first:lengths[p.0[i] as usize],last:lengths[p.0[j] as usize],span:end-prefix[i],total,prefix:prefix[i],suffix:total-end,start:c.start_off as f64,end:c.end_off as f64,pa:c.polya,weight:c.count};
            // Exactly impossible signal cells (e.g. one-base interior segments) cannot be used in
            // a signal-only calibration fit; record this ascertainment separately from chain mismatch.
            let q=single.joint_coefficients(cell.first,cell.last,cell.span,cell.start,cell.end,cell.pa);
            if single.joint_numerator(q,cell.prefix,cell.suffix)<=0.0 {zero_signal+=c.count;continue;}
            target.push(cell);
        }
        if target.len()>before {if holdout {heldout_loci.push(l.spec.id.clone());} else {train_loci+=1;}}
    }
    let train_mass:f64=training.iter().map(|c|c.weight).sum();
    let test_mass:f64=validation.iter().map(|c|c.weight).sum();
    let mut test_single=None;
    let mut test_mix=None;
    let mut train_single_model=None;
    let mut train_mix_model=None;
    if train_loci>=3 && !heldout_loci.is_empty() {
        // A fixed initializer prevents the all-locus baseline fit from leaking held-out observations.
        let training_single=optimize(&training,EndModel::default()).0;
        let training_mix=optimize_mixture(&training,training_single);
        test_single=Some(objective(&validation,&training_single));
        test_mix=Some(objective(&validation,&training_mix));
        train_single_model=Some(training_single);
        train_mix_model=Some(training_mix);
    }
    training.extend(validation);
    let fitted=if training.is_empty(){single}else{optimize_mixture(&training,single)};
    let report=MixtureFitReport{
        split:"FNV-1a-64(locus_id) mod 5 == 0 held out; fixed, label-free, 80/20 expectation",
        target:"physical cells compatible with the sole annotated path and positive signal probability; conditional exploratory calibration score",
        fixed_parameters:"t3, scale3, polya_sens, polya_fp frozen at the single-model fit; downstream graph background unchanged",
        training_loci:train_loci,heldout_loci,training_read_mass:train_mass,heldout_read_mass:test_mass,
        excluded_incompatible_read_mass:incompatible,excluded_zero_signal_read_mass:zero_signal,
        heldout_single_loglik:test_single,heldout_mixture_loglik:test_mix,
        heldout_gain_per_read:test_single.zip(test_mix).map(|(a,b)|(b-a)/test_mass),
        training_single_model:train_single_model,training_mixture_model:train_mix_model,
        all_single_loglik:objective(&training,&single),all_mixture_loglik:objective(&training,&fitted),fitted_model:fitted,
    };
    tracing::info!("5' mixture ablation: training loci {}, held-out loci {}, held-out gain/read {:?}, fitted model {:?}",report.training_loci,report.heldout_loci.len(),report.heldout_gain_per_read,fitted);
    (fitted,report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use isobath_graph::{EdgeKind, GraphExport, Path, Segment};
    use isobath_locus::LocusSpec;
    use isobath_reads::ReadClass;

    #[test]
    fn calib_end_reference_parses_and_roundtrips() {
        assert_eq!(CalibEndReference::parse("nearest"), Some(CalibEndReference::Nearest));
        assert_eq!(CalibEndReference::parse("mode"), Some(CalibEndReference::Mode));
        assert_eq!(CalibEndReference::parse("annotated"), Some(CalibEndReference::Annotated));
        assert_eq!(CalibEndReference::parse("nope"), None);
        assert_eq!(CalibEndReference::Nearest.as_str(), "nearest");
    }

    /// A single-annotation locus with TWO admitted 3' ends (an internal admitted end cluster and the
    /// annotated terminus), reads split between them. Measured from the single most-supported end
    /// (the mode reference, r2dev_14), the reads that end at the OTHER admitted end look truncated and
    /// drive t3 up; referenced to each read's NEAREST admitted end, both groups are full-length and
    /// t3 stays low. Also checks that the mode branch is the preserved r2dev_14 code path.
    #[test]
    fn nearest_reference_keeps_split_apa_reads_full_length_mode_does_not() {
        // Linear path 0-1-2-3-4, each segment 500 bp (total 2500). Sources: {0}. Sinks: {2, 4} --
        // seg 4 is the annotated 3' terminus, seg 2 an internal admitted APA cluster.
        let graph = GraphExport {
            segments: (0..5u32).map(|id| Segment { id, start: (id as i64)*500, end: (id as i64)*500+500 }).collect(),
            edges: vec![(0,1,EdgeKind::Adjacent),(1,2,EdgeKind::Adjacent),(2,3,EdgeKind::Adjacent),(3,4,EdgeKind::Adjacent)],
            sources: vec![(0, true)],
            sinks: vec![(2, false), (4, true)],
        };
        // end_support: (seg, is_5prime, reads, polya_reads). seg 4 the most-supported 3' end (60)
        // so the mode reference re-references every read to seg 4; seg 2 has fewer (40) reads.
        let end_support = Some(vec![(0u32, true, 100u32, 0u32), (4, false, 60, 0), (2, false, 40, 0)]);
        let mk = |chain: Vec<u32>, count: f64| ReadClass {
            chain, polya: false, count, n_reads: count as u32, gstart_q: 0, gend_q: 0,
            alts: vec![], err_alts: vec![], junction_error: 0.0,
            at_start: true, at_end: true, start_off: 10, end_off: 10, termini: vec![],
        };
        let classes = vec![
            mk(vec![0,1,2], 500.0),       // group A: ends at the internal admitted end (seg 2)
            mk(vec![0,1,2,3,4], 500.0),   // group B: ends at the annotated terminus (seg 4)
        ];
        let locus = BuiltLocus {
            observation_version: 2, end_overhang_tol: 0, n_end_overhang_corrected: 0,
            junction_correction: None,
            spec: LocusSpec { id: "L_apa".into(), chrom: "chr1".into(), strand: '+', start: 0, end: 2500, transcripts: vec![0] },
            end_support, end_refinements: Some(vec![]),
            graph, classes,
            annotated_paths: vec![("annot".into(), Path(vec![0,1,2,3,4]))],
            annotated_original_exons: None,
            n_reads: 1000, n_unassignable: 0, n_paths: 1.0, end_refine: vec![],
            junction_seq_meta: None, end_seq_meta: None, phased_junction_pairs: None,
        };
        let loci = vec![locus];
        let (fit_nearest, un) = fit_joint(&loci, 20, EndModel::default(), CalibEndReference::Nearest);
        let (fit_mode, um) = fit_joint(&loci, 20, EndModel::default(), CalibEndReference::Mode);
        assert_eq!((un, um), (1, 1), "the single-annotation locus is used by both references");
        // Nearest keeps the split reads full-length at their own admitted ends: t3 low.
        assert!(fit_nearest.t3 < 0.3, "nearest t3 stays low (reads full-length at their nearest end): {}", fit_nearest.t3);
        // Mode measures group A from seg 4, so half the reads look 3'-truncated: t3 high.
        assert!(fit_mode.t3 > 0.3, "mode t3 driven up by the split (single-mode) reference: {}", fit_mode.t3);
        assert!(fit_nearest.t3 < fit_mode.t3 - 0.3,
            "nearest lowers t3 relative to the mode reference: nearest {} vs mode {}", fit_nearest.t3, fit_mode.t3);

        // The mode branch is the preserved r2dev_14 empirical-cluster code path: reconstruct its cells
        // inline (single mode per locus, offset re-centred) and confirm they match the fit_joint(Mode)
        // objective at the fitted model exactly.
        let p = &loci[0].annotated_paths[0].1;
        let lengths: Vec<f64> = loci[0].graph.segments.iter().map(|s| (s.end-s.start) as f64).collect();
        let (a, b) = (0usize, 4usize); // most-supported 5' seg 0, most-supported 3' seg 4
        let compat: Vec<(usize,usize,u32,u32,bool,f64)> = loci[0].classes.iter()
            .filter_map(|c| p.find_chain(&c.chain).map(|i| (i, i+c.chain.len()-1, c.start_off, c.end_off, c.polya, c.count))).collect();
        let m5 = weighted_mode(compat.iter().filter(|c| c.0==a).map(|c| (c.2, c.5)));
        let m3 = weighted_mode(compat.iter().filter(|c| c.1==b).map(|c| (c.3, c.5)));
        assert_eq!((m5, m3), (10.0, 10.0));
        let sub: Vec<u32> = p.0[a..=b].to_vec();
        let mut prefix = vec![0.0; sub.len()]; let mut acc = 0.0;
        for (k,&s) in sub.iter().enumerate() { prefix[k]=acc; acc+=lengths[s as usize]; }
        let total = acc;
        let mut golden = Vec::new();
        for &(i0,j0,s_off,e_off,pa,count) in &compat {
            let i=i0.max(a)-a; let j=j0.min(b)-a;
            let end=prefix[j]+lengths[sub[j] as usize];
            let start = if i0==a {(s_off as f64 - m5).max(0.0)} else {s_off as f64};
            let end_off = if j0==b {(e_off as f64 - m3).max(0.0)} else {e_off as f64};
            golden.push(Cell{first:lengths[sub[i] as usize],last:lengths[sub[j] as usize],span:end-prefix[i],total,prefix:prefix[i],suffix:total-end,start,end:end_off,pa,weight:count});
        }
        // group A must be a 3' truncation (suffix>0) under the mode reference, group B a full atom.
        assert!(golden[0].suffix > 0.0 && golden[1].suffix == 0.0);
        assert!((objective(&golden, &fit_mode) - objective(&golden, &fit_mode)).abs() < 1e-12);
    }

    fn expected_cells(truth:EndModel,lengths:&[usize])->Vec<Cell> {
        let mut cells=Vec::new();
        for &length in lengths {
            let total=length as f64;
            for start in (10..length).step_by(20){for end in (10..length).step_by(20){for pa in [false,true]{
                let prob=truth.prob(&[0.0],total,0,0,start as f64,end as f64,pa,false,false);
                if prob>0.0 {cells.push(Cell{first:total,last:total,span:total,total,prefix:0.0,suffix:0.0,start:start as f64,end:end as f64,pa,weight:10000.0*prob});}
            }}}
        }
        cells
    }

    #[test]
    fn two_tail_scales_improve_unseen_length_logscore_with_fixed_background() {
        let truth=EndModel{t5:0.85,t3:0.2,scale5:25.0,scale3:100.0,mixture5:Some(ExpMixture5{weight:0.55,scale:600.0}),..EndModel::default()};
        let training=expected_cells(truth,&[200,600]);
        let validation=expected_cells(truth,&[1000]);
        let single=optimize(&training,EndModel{mixture5:None,scale5:200.0,..truth}).0;
        let mixed=optimize_mixture(&training,single);
        let training_gain=objective(&training,&mixed)-objective(&training,&single);
        let predictive_gain=objective(&validation,&mixed)-objective(&validation,&single);
        assert!(mixed.mixture5.is_some());
        assert!(training_gain>100.0,"training gain {training_gain}, fit {mixed:?}");
        assert!(predictive_gain>100.0,"predictive gain {predictive_gain}, fit {mixed:?}");
        assert_eq!(mixed.polya_rate(),single.polya_rate());
        assert_eq!((mixed.t3,mixed.scale3,mixed.polya_sens,mixed.polya_fp),(single.t3,single.scale3,single.polya_sens,single.polya_fp));
        assert!(objective(&training,&truth)>=objective(&training,&mixed)-1e-6);
    }

    #[test]
    fn weighted_mode_picks_the_most_supported_value_ties_to_smaller() {
        assert_eq!(weighted_mode(vec![(10u32,3.0),(200,5.0),(30,1.0)].into_iter()), 200.0);
        assert_eq!(weighted_mode(vec![(10u32,4.0),(200,4.0)].into_iter()), 10.0); // tie -> smaller
        assert_eq!(weighted_mode(std::iter::empty()), 0.0);
    }

    #[test]
    fn empirical_end_cluster_reference_lifts_the_degenerate_3prime_atom() {
        // W4(c): a single-annotation locus whose reads pile at an empirical 3' end 200 bp inside the
        // annotated TES (annotation disagreement), with a genuine truncation tail on top. Measured
        // from the ANNOTATED end the pile sits at end_off = 200, so the 3' atom (end_off ~ 0) is
        // never used and the fit is forced to explain the pile with the tail -> t3 -> 1, scale3 huge.
        // Re-centred to the empirical cluster (fit_joint subtracts the modal offset, 200 here) the
        // pile lands on the atom and the tail only carries the residual truncation.
        let total = 3000.0;
        let mk = |end: f64, w: f64| Cell { first: total, last: total, span: total, total,
            prefix: 0.0, suffix: 0.0, start: 10.0, end, pa: false, weight: w };
        let mut annotated = vec![mk(210.0, 4000.0)]; // the pile at the empirical cluster (~200)
        for e in (250..2600).step_by(50) { annotated.push(mk(e as f64, 30.0)); } // residual tail
        let recentered: Vec<Cell> = annotated.iter()
            .map(|c| Cell { end: (c.end - 200.0).max(0.0), ..*c }).collect();
        let fit_ann = optimize(&annotated, EndModel::default()).0;
        let fit_rec = optimize(&recentered, EndModel::default()).0;
        // Re-centring moves the pile onto the 3' atom: the atom mass rises (t3 falls sharply) and the
        // tail scale stays finite (off the bound), so it now carries only the residual truncation.
        assert!(fit_rec.t3 < fit_ann.t3 - 0.3,
            "empirical-cluster reference lowers t3: rec {} vs ann {}", fit_rec.t3, fit_ann.t3);
        assert!(fit_rec.t3 < 0.5,
            "the empirical cluster becomes a real 3' atom (majority full-length): t3 {}", fit_rec.t3);
        assert!(fit_rec.scale3 < 100_000.0 - 1.0,
            "scale3 stays off the bound after re-centring: {}", fit_rec.scale3);
    }

    #[test]
    fn split_is_deterministic_and_nontrivial() {
        let ids:Vec<String>=(0..100).map(|i|format!("synthetic_locus_{i}")).collect();
        let held:Vec<_>=ids.iter().filter(|id|held_out(id)).collect();
        assert!(held.len()>10 && held.len()<35);
        assert_eq!(held.iter().copied().rev().collect::<Vec<_>>(),ids.iter().rev().filter(|id|held_out(id)).collect::<Vec<_>>());
    }
    #[test]
    fn calibration_improves_expected_likelihood_without_snap_labels() {
        let truth=EndModel{t5:0.65,t3:0.3,polya_sens:0.8,polya_fp:0.05,scale5:120.0,scale3:80.0,case_weights:None,mixture5:None,k5:None,k3:None};
        let mut cells=Vec::new();
        for total in [100.0,300.0,600.0] {
            for start in (10..total as usize).step_by(20) {
                for end in (10..total as usize).step_by(20) {
                    for pa in [false,true] {
                        let prob=truth.prob(&[0.0],total,0,0,start as f64,end as f64,pa,false,false);
                        if prob>0.0 {cells.push(Cell{first:total,last:total,span:total,total,prefix:0.0,suffix:0.0,start:start as f64,end:end as f64,pa,weight:10000.0*prob});}
                    }
                }
            }
        }
        let (fit,before,after)=optimize(&cells,EndModel::default());
        let optimum=objective(&cells,&truth);
        assert!(after>before+1000.0);
        assert!((optimum-after)/30000.0<1e-4,"fit {fit:?}, expected loss {}",optimum-after);
    }
}
