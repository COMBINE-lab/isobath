//! Synthetic loci and archived Gate -2 stress controls. `simulate` uses legacy sequential
//! endpoint clipping and is NOT a sample from normalized joint L1. `simulate_joint_signal`
//! and the `joint` samplers supply explicitly conditioned signal-only physical observations.

pub mod baselines;
pub mod joint;

use rand::seq::IndexedRandom;
use rand::Rng;
use rand_distr::{Distribution, LogNormal};
use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};
use isobath_eval::TruthTx;
use isobath_graph::{linear_segments, EdgeKind, Path, SegId, Segment, SpliceGraph};
use isobath_likelihood::EndModel;
use isobath_reads::{end_support, junction_support, ReadObs};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimConfig {
    pub n_segments: usize,
    pub n_annot: usize,
    pub n_novel: usize,
    /// Probability that an intermediate segment is included in a transcript.
    pub p_include: f64,
    /// Probability that a novel transcript uses a novel start or end rather than annotated ones.
    pub p_novel_end: f64,
    /// Reads per locus.
    pub depth: usize,
    /// Log-normal sigma of relative abundances.
    pub abundance_sigma: f64,
    pub end_model: EndModel,
    /// Probability that a read chain gets one internal segment deleted (spurious junction).
    pub artifact_rate: f64,
    /// Remove every read whose chain equals a full truth path (no-full-length regime).
    pub drop_full_length: bool,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            n_segments: 10,
            n_annot: 4,
            n_novel: 2,
            p_include: 0.7,
            p_novel_end: 0.3,
            depth: 300,
            abundance_sigma: 1.0,
            end_model: EndModel::default(),
            artifact_rate: 0.01,
            drop_full_length: false,
        }
    }
}

/// Segment length (bp) of synthetic loci.
pub const SEG_LEN: i64 = 150;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimLocus {
    pub segments: Vec<Segment>,
    pub truth: Vec<TruthTx>,
    pub reads: Vec<ReadObs>,
}

fn random_path<R: Rng>(rng: &mut R, n: usize, p_include: f64, ends: Option<(SegId, SegId)>) -> Path {
    let (s, t) = match ends {
        Some(e) => e,
        None => {
            let s = rng.random_range(0..n - 1) as SegId;
            let t = rng.random_range(s as usize + 1..n) as SegId;
            (s, t)
        }
    };
    let mut v = vec![s];
    for x in s + 1..t {
        if rng.random::<f64>() < p_include {
            v.push(x);
        }
    }
    v.push(t);
    Path(v)
}

/// Archived sequential-clipping stress generator. Its independent truncated draws and
/// subsequent 5′ clamp differ from the normalized current joint endpoint model.
pub fn simulate<R: Rng>(cfg: &SimConfig, rng: &mut R) -> SimLocus {
    let n = cfg.n_segments;
    let mut seen: FxHashSet<Path> = FxHashSet::default();
    let mut truth: Vec<TruthTx> = Vec::new();
    let mut tries = 0;
    while truth.len() < cfg.n_annot && tries < 10_000 {
        tries += 1;
        let p = random_path(rng, n, cfg.p_include, None);
        if seen.insert(p.clone()) {
            truth.push(TruthTx { path: p, abundance: 0.0, annotated: true });
        }
    }
    let starts: Vec<SegId> = truth.iter().map(|t| t.path.first()).collect();
    let ends: Vec<SegId> = truth.iter().map(|t| t.path.last()).collect();
    let mut novel = 0;
    tries = 0;
    while novel < cfg.n_novel && tries < 10_000 {
        tries += 1;
        let ends_choice = if rng.random::<f64>() < cfg.p_novel_end {
            None
        } else {
            let s = *starts.choose(rng).unwrap();
            let t = *ends.choose(rng).unwrap();
            if s >= t {
                continue;
            }
            Some((s, t))
        };
        let p = random_path(rng, n, cfg.p_include, ends_choice);
        if seen.insert(p.clone()) {
            truth.push(TruthTx { path: p, abundance: 0.0, annotated: false });
            novel += 1;
        }
    }
    let ln = LogNormal::new(0.0, cfg.abundance_sigma).unwrap();
    let mut total = 0.0;
    for t in truth.iter_mut() {
        t.abundance = ln.sample(rng);
        total += t.abundance;
    }
    for t in truth.iter_mut() {
        t.abundance /= total;
    }
    let cum: Vec<f64> = truth
        .iter()
        .scan(0.0, |acc, t| {
            *acc += t.abundance;
            Some(*acc)
        })
        .collect();

    let em = cfg.end_model;
    let mut reads = Vec::with_capacity(cfg.depth);
    for _ in 0..cfg.depth {
        let u = rng.random::<f64>();
        let ti = cum.iter().position(|&c| u <= c).unwrap_or(truth.len() - 1);
        let path = &truth[ti].path.0;
        let m = path.len();
        let total = SEG_LEN as f64 * m as f64;
        // Truncated-exponential sample on [0, total).
        let sample_dist = |rng: &mut R, l: f64| -> f64 {
            let z = 1.0 - (-total / l).exp();
            let u = rng.random::<f64>() * z;
            (-l * (1.0 - u).ln()).min(total - 1.0)
        };
        // 3' end: transcript end w.p. 1-t3, else truncated at distance y from the TES.
        let (j, at_end, end_off) = if rng.random::<f64>() < 1.0 - em.t3 {
            (m - 1, true, 0u32)
        } else {
            let y = sample_dist(rng, em.scale3);
            let pos = total - y; // transcript coordinate of the 3' end
            let j = ((pos / SEG_LEN as f64).floor() as usize).min(m - 1);
            let seg_end = SEG_LEN as f64 * (j + 1) as f64;
            (j, false, (seg_end - pos).max(0.0) as u32)
        };
        let polya = rng.random::<f64>() < if at_end { em.polya_sens } else { em.polya_fp };
        // 5' start: transcript start w.p. 1-t5, else truncated at distance x from the TSS (x ≤ 3' end).
        let (i, at_start, start_off) = if rng.random::<f64>() < 1.0 - em.t5 {
            (0, true, 0u32)
        } else {
            let end_pos = SEG_LEN as f64 * (j + 1) as f64 - end_off as f64;
            let x = sample_dist(rng, em.scale5).min((end_pos - 1.0).max(0.0));
            let i = ((x / SEG_LEN as f64).floor() as usize).min(j);
            (i, false, (x - SEG_LEN as f64 * i as f64).max(0.0) as u32)
        };
        let mut chain: Vec<SegId> = path[i..=j].to_vec();
        let mut truth_idx = Some(ti as u32);
        if chain.len() >= 3 && rng.random::<f64>() < cfg.artifact_rate {
            let k = rng.random_range(1..chain.len() - 1);
            chain.remove(k);
            truth_idx = None;
        }
        reads.push(ReadObs { chain, polya, weight: 1.0, truth: truth_idx, alts: Vec::new(), err_alts: Vec::new(), junction_error: 0.0, gstart: 0, gend: 0, at_start, at_end, start_off, end_off });
    }
    if cfg.drop_full_length {
        let full: FxHashSet<&Vec<SegId>> = truth.iter().map(|t| &t.path.0).collect();
        // Segment-level definition: no read may cover the complete chain of any truth transcript.
        reads.retain(|r| !full.contains(&r.chain));
    }
    SimLocus { segments: linear_segments(n, SEG_LEN), truth, reads }
}

/// Normalized joint-L1 signal-only simulation. No artifact or read-removal channel is implied.
/// Physical observations should be collapsed using `isobath_reads::collapse_cells`.
/// No oracle snapped-end flags are supplied; graph end discovery needs its own observation policy.
pub fn simulate_joint_signal<R:Rng>(cfg:&SimConfig,rng:&mut R)->Result<SimLocus,String> {
    if cfg.artifact_rate!=0.0 || cfg.drop_full_length {return Err("joint signal simulation requires artifact_rate=0 and drop_full_length=false; use the legacy generator for those stress controls".into());}
    if cfg.n_segments<2 || cfg.n_segments>u32::MAX as usize || cfg.n_annot==0 {return Err("joint signal simulation requires >=2 segments and >=1 annotated transcript".into());}
    for (name,value) in [("p_include",cfg.p_include),("p_novel_end",cfg.p_novel_end)] {if !value.is_finite() || !(0.0..=1.0).contains(&value) {return Err(format!("{name} must be in [0,1]"));}}
    if !cfg.abundance_sigma.is_finite() || cfg.abundance_sigma<0.0 {return Err("abundance_sigma must be finite and nonnegative".into());}
    cfg.end_model.validate_joint()?;
    // The unchanged legacy function with depth zero provides only its deterministic truth graph.
    let mut sim=simulate(&SimConfig{depth:0,..cfg.clone()},rng);
    let samplers:Vec<_>=sim.truth.iter().map(|t|joint::JointReadSampler::new(&t.path,&sim.segments,true,cfg.end_model)).collect::<Result<_,_>>()?;
    let cumulative:Vec<f64>=sim.truth.iter().scan(0.0,|s,t|{*s+=t.abundance;Some(*s)}).collect();
    for _ in 0..cfg.depth {
        let u=rng.random::<f64>();let ti=cumulative.partition_point(|&v|v<u).min(sim.truth.len()-1);
        let mut read=samplers[ti].sample(rng);read.truth=Some(ti as u32);sim.reads.push(read);
    }
    Ok(sim)
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub enum EndMode {
    /// Annotated ends plus read-end clusters with evidence.
    Restricted { min_start_reads: u32, min_polya_reads: u32 },
    /// Every observed read start/end segment is an admissible transcript end.
    AllReadEnds,
}

impl EndMode {
    pub fn name(&self) -> &'static str {
        match self {
            EndMode::Restricted { .. } => "restricted",
            EndMode::AllReadEnds => "allends",
        }
    }
}

/// Permissive inference graph: annotated transcripts plus read-supported edges and ends.
/// Never looks at `sim.truth` beyond the annotated subset.
pub fn inference_graph(sim: &SimLocus, mode: EndMode, min_junction_reads: u32) -> SpliceGraph {
    let mut g = SpliceGraph::new(sim.segments.clone());
    for t in sim.truth.iter().filter(|t| t.annotated) {
        g.add_transcript(&t.path, true);
    }
    for ((a, b), n) in junction_support(&sim.reads) {
        if n >= min_junction_reads {
            let kind = if b == a + 1 { EdgeKind::Adjacent } else { EdgeKind::Junction { annotated: false } };
            g.add_edge(a, b, kind);
        }
    }
    let es = end_support(&sim.reads);
    match mode {
        EndMode::Restricted { min_start_reads, min_polya_reads } => {
            // Only reads whose ends coincide with a transcript end (tight clusters in real data)
            // can make a segment an admissible end; truncated reads are diffuse and do not count.
            for (&s, &n) in &es.flagged_starts {
                if n >= min_start_reads {
                    g.add_source(s, false);
                }
            }
            for (&s, &n) in &es.flagged_polya_ends {
                if n >= min_polya_reads {
                    g.add_sink(s, false);
                }
            }
        }
        EndMode::AllReadEnds => {
            for &s in es.starts.keys() {
                g.add_source(s, false);
            }
            for &s in es.ends.keys() {
                g.add_sink(s, false);
            }
        }
    }
    g
}

/// Annotated paths of a locus (the "known annotation" handed to every method).
pub fn annotated_paths(sim: &SimLocus) -> Vec<Path> {
    sim.truth.iter().filter(|t| t.annotated).map(|t| t.path.clone()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn joint_signal_entrypoint_preserves_truth_counts_and_rejects_legacy_stress_channels() {
        let cfg=SimConfig{depth:300,artifact_rate:0.0,..SimConfig::default()};
        let mut a=rand::rngs::StdRng::seed_from_u64(127);let mut b=a.clone();
        let x=simulate_joint_signal(&cfg,&mut a).unwrap();let y=simulate_joint_signal(&cfg,&mut b).unwrap();
        assert_eq!(x.reads,y.reads);assert_eq!(x.reads.len(),300);
        assert!(x.reads.iter().all(|r|r.truth.is_some() && x.truth[r.truth.unwrap() as usize].path.contains_chain(&r.chain)));
        assert_eq!(isobath_reads::collapse_cells(&x.reads).iter().map(|c|c.n_reads).sum::<u32>(),300);
        assert!(simulate_joint_signal(&SimConfig{artifact_rate:0.01,..cfg.clone()},&mut a).is_err());
        assert!(simulate_joint_signal(&SimConfig{drop_full_length:true,..cfg},&mut a).is_err());
    }

    #[test]
    fn simulation_is_deterministic_and_graph_contains_truth_when_permissive() {
        let cfg = SimConfig { depth: 500, ..Default::default() };
        let mut r1 = rand::rngs::StdRng::seed_from_u64(7);
        let mut r2 = rand::rngs::StdRng::seed_from_u64(7);
        let a = simulate(&cfg, &mut r1);
        let b = simulate(&cfg, &mut r2);
        assert_eq!(a.reads, b.reads);
        assert_eq!(a.truth.len(), 6);
        let g = inference_graph(&a, EndMode::AllReadEnds, 1);
        // With 500 reads every truth junction should be observed at least once.
        for t in &a.truth {
            assert!(g.contains_path(&t.path), "missing {:?}", t.path);
        }
        assert!(g.count_paths() >= 6.0);
    }

    #[test]
    fn drop_full_length_removes_complete_chains() {
        let cfg = SimConfig { depth: 400, drop_full_length: true, ..Default::default() };
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        let s = simulate(&cfg, &mut rng);
        for r in &s.reads {
            assert!(!s.truth.iter().any(|t| t.path.0 == r.chain));
        }
    }
}
