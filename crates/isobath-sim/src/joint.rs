//! Exact atom/exponential endpoint losses conditional on retaining at least one base.
//! This sampler is distinct from the archived sequential-clipping `simulate` generator.
use isobath_likelihood::{exp_rectangle_mass,exp_sum_cdf,exp_window_mass,EndModel};
use rand::Rng;

#[derive(Clone,Copy,Debug)]
enum Case {Atoms,Tail5(f64),Tail3,Tails(f64)}
#[derive(Clone,Debug)]
pub struct JointEndSampler { model:EndModel,limit:f64,cases:Vec<(Case,f64)>,normalizer:f64 }
#[derive(Clone,Copy,Debug)]
pub struct JointEndDraw {pub loss5:f64,pub loss3:f64,pub atom5:bool,pub atom3:bool,pub polya:bool}
impl JointEndSampler {
    pub fn new(total:f64,model:EndModel)->Result<Self,String> {
        model.validate_joint()?;
        if !total.is_finite() || total<1.0 {return Err("joint sampler requires finite transcript length >= 1".into());}
        let limit=total-1.0;
        let weights=model.joint_cases();
        let mut cases=vec![(Case::Atoms,weights.aa),(Case::Tail3,weights.a5_t3*exp_window_mass(0.0,limit,model.scale3))];
        for (weight,scale) in model.tail5_components() {
            cases.push((Case::Tail5(scale),weight*weights.t5_a3*exp_window_mass(0.0,limit,scale)));
            cases.push((Case::Tails(scale),weight*weights.tt*exp_sum_cdf(limit,scale,model.scale3)));
        }
        cases.retain(|(_,w)|*w>0.0);
        let normalizer: f64=cases.iter().map(|x|x.1).sum();
        if !normalizer.is_finite() || normalizer<=0.0 {return Err("joint sampler has zero or nonfinite retained-read probability".into());}
        Ok(Self{model,limit,cases,normalizer})
    }
    pub fn retained_probability(&self)->f64 {self.normalizer}
    fn truncated_exp<R:Rng>(scale:f64,limit:f64,rng:&mut R)->f64 {
        if limit<=0.0 {return 0.0;}
        let probability=-(-limit/scale).exp_m1();
        (-scale*(-rng.random::<f64>()*probability).ln_1p()).clamp(0.0,limit)
    }
    pub fn sample<R:Rng>(&self,rng:&mut R)->JointEndDraw {
        let mut u=rng.random::<f64>()*self.normalizer;
        let mut selected=self.cases.last().unwrap().0;
        for &(case,weight) in &self.cases {if u<weight {selected=case;break;}u-=weight;}
        let (loss5,loss3,atom5,atom3)=match selected {
            Case::Atoms=>(0.0,0.0,true,true),
            Case::Tail5(scale)=>(Self::truncated_exp(scale,self.limit,rng),0.0,false,true),
            Case::Tail3=>(0.0,Self::truncated_exp(self.model.scale3,self.limit,rng),true,false),
            Case::Tails(scale)=>{
                let target=rng.random::<f64>()*exp_sum_cdf(self.limit,scale,self.model.scale3);
                // Invert P(X5<=x, X5+X3<=limit). No rejection loop even when C(T) is tiny.
                let (mut lo,mut hi)=(0.0,self.limit);
                for _ in 0..60 {
                    let mid=lo+(hi-lo)*0.5;
                    let cdf=exp_rectangle_mass(0.0,mid,0.0,self.limit,self.limit,scale,self.model.scale3);
                    if cdf<target {lo=mid;} else {hi=mid;}
                }
                let x=lo+(hi-lo)*0.5;
                (x,Self::truncated_exp(self.model.scale3,(self.limit-x).max(0.0),rng),false,false)
            }
        };
        let polya=rng.random::<f64>()<if atom3 {self.model.polya_sens} else {self.model.polya_fp};
        JointEndDraw{loss5,loss3,atom5,atom3,polya}
    }
}

/// Fixed transcript sampler whose output can be collapsed with `collapse_cells`.
/// Snapping flags are false: this API supplies no privileged true-end labels for graph discovery.
#[derive(Clone,Debug)]
pub struct JointReadSampler {
    path:isobath_graph::Path,segments:Vec<isobath_graph::Segment>,prefix:Vec<f64>,total:f64,forward:bool,ends:JointEndSampler,
}
impl JointReadSampler {
    pub fn new(path:&isobath_graph::Path,segments:&[isobath_graph::Segment],forward:bool,model:EndModel)->Result<Self,String> {
        if path.0.is_empty() {return Err("joint read sampler requires a nonempty path".into());}
        let mut selected=Vec::new();let mut prefix=Vec::new();let mut total=0.0;
        let mut seen=std::collections::HashSet::new();
        for id in &path.0 {
            if !seen.insert(*id) {return Err("joint read sampler path repeats a segment".into());}
            let segment=segments.iter().find(|s|s.id==*id).ok_or_else(||format!("joint read sampler missing segment {id}"))?;
            if segment.start<0 || segment.end<=segment.start || segment.end-segment.start>u32::MAX as i64 {return Err("joint sampler needs positive u32-length genomic segments".into());}
            prefix.push(total);total+=(segment.end-segment.start) as f64;selected.push(segment.clone());
        }
        if selected.windows(2).any(|w|if forward {w[0].end>w[1].start} else {w[1].end>w[0].start}) {return Err("joint sampler segments disagree with strand or overlap".into());}
        Ok(Self{path:path.clone(),segments:selected,prefix,total,forward,ends:JointEndSampler::new(total,model)?})
    }
    pub fn sample<R:Rng>(&self,rng:&mut R)->isobath_reads::ReadObs {
        let d=self.ends.sample(rng);let end=self.total-d.loss3;
        let i=self.prefix.partition_point(|&x|x<=d.loss5).saturating_sub(1);
        let j=self.prefix.partition_point(|&x|x<end).saturating_sub(1);
        let start_off=(d.loss5-self.prefix[i]).max(0.0) as u32;
        let end_off=(self.prefix[j]+self.segments[j].len() as f64-end).max(0.0) as u32;
        let (gstart,gend)=if self.forward {(self.segments[i].start+start_off as i64,self.segments[j].end-end_off as i64)}
            else {(self.segments[j].start+end_off as i64,self.segments[i].end-start_off as i64)};
        isobath_reads::ReadObs{chain:self.path.0[i..=j].to_vec(),polya:d.polya,weight:1.0,truth:None,alts:Vec::new(),err_alts:Vec::new(),junction_error:0.0,
            at_start:false,at_end:false,start_off,end_off,gstart,gend}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use isobath_likelihood::ExpMixture5;
    #[test]
    fn normalized_cells_and_atom_frequencies_match_likelihood_with_a_tail_mixture() {
        let model=EndModel{t5:0.7,t3:0.6,scale5:11.0,scale3:39.0,polya_sens:0.95,polya_fp:0.05,mixture5:Some(ExpMixture5{weight:0.3,scale:107.0}),..EndModel::default()};
        for dependent in [false,true] {
        let model=if dependent {model.with_case_weights(isobath_likelihood::EndCaseWeights{aa:0.4,a5_t3:0.05,t5_a3:0.1,tt:0.45}).unwrap()}else{model};
        let total=73.0;let sampler=JointEndSampler::new(total,model).unwrap();
        assert!((sampler.retained_probability()-model.joint_normalizer(total)).abs()<1e-14);
        let n=40_000;let mut rng=rand::rngs::StdRng::seed_from_u64(417);let mut counts=[[[0_usize;2];4];4];let mut atoms=0;
        for _ in 0..n {let d=sampler.sample(&mut rng);assert!(d.loss5+d.loss3<=total-1.0+1e-12);counts[(d.loss5/20.0) as usize][(d.loss3/20.0) as usize][d.polya as usize]+=1;atoms+=usize::from(d.atom5 && d.atom3);}
        let expected_atom=model.joint_cases().aa/sampler.retained_probability();
        assert!((atoms as f64-n as f64*expected_atom).abs()<6.0*(n as f64*expected_atom*(1.0-expected_atom)).sqrt()+10.0);
        let mut sum=0.0;
        for (i, row) in counts.iter().enumerate() {for (j, col) in row.iter().enumerate() {for (pa, &cnt) in col.iter().enumerate() {
            let probability=model.prob(&[0.0],total,0,0,(i*20+10) as f64,(j*20+10) as f64,pa==1,false,false);
            sum+=probability;let expected=n as f64*probability;
            assert!((cnt as f64-expected).abs()<6.0*(expected*(1.0-probability)).sqrt()+10.0,"cell {i} {j} {pa}: {cnt} vs {expected}");
        }}}
        assert!((sum-1.0).abs()<1e-12);
        }
    }
    #[test]
    fn tiny_acceptance_and_atom_only_cases_need_no_rejection_loop() {
        let mut rng=rand::rngs::StdRng::seed_from_u64(98);
        let tail=JointEndSampler::new(2.0,EndModel{t5:1.0,t3:1.0,scale5:1e5,scale3:1e5,..EndModel::default()}).unwrap();
        assert!(tail.retained_probability()<1e-9);
        for _ in 0..100 {let d=tail.sample(&mut rng);assert!(d.loss5>=0.0 && d.loss3>=0.0 && d.loss5+d.loss3<=1.0+1e-12);assert!(!d.atom5 && !d.atom3);}
        let atom=JointEndSampler::new(1.0,EndModel{t5:0.0,t3:0.0,..EndModel::default()}).unwrap();
        let d=atom.sample(&mut rng);assert_eq!((d.loss5,d.loss3,d.atom5,d.atom3),(0.0,0.0,true,true));
        assert!(JointEndSampler::new(1.0,EndModel{t5:1.0,t3:1.0,..EndModel::default()}).is_err());
    }
    #[test]
    fn strand_mapping_and_cell_collapse_preserve_the_same_probability_observations() {
        use isobath_graph::{Path,Segment};
        let plus=vec![Segment{id:0,start:100,end:150},Segment{id:1,start:200,end:250}];
        let minus=vec![Segment{id:0,start:200,end:250},Segment{id:1,start:100,end:150}];
        let model=EndModel{scale5:25.0,scale3:40.0,..EndModel::default()};
        let a=JointReadSampler::new(&Path(vec![0,1]),&plus,true,model).unwrap();
        let b=JointReadSampler::new(&Path(vec![0,1]),&minus,false,model).unwrap();
        let mut ra=rand::rngs::StdRng::seed_from_u64(198);let mut rb=ra.clone();let mut reads_a=Vec::new();let mut reads_b=Vec::new();
        for _ in 0..2000 {
            let x=a.sample(&mut ra);let y=b.sample(&mut rb);
            assert_eq!((&x.chain,x.start_off,x.end_off,x.polya),(&y.chain,y.start_off,y.end_off,y.polya));
            assert_eq!(x.gstart+y.gend,350);assert_eq!(x.gend+y.gstart,350);assert!(x.gstart<x.gend && y.gstart<y.gend);
            reads_a.push(x);reads_b.push(y);
        }
        let ca=isobath_reads::collapse_cells(&reads_a);let cb=isobath_reads::collapse_cells(&reads_b);
        assert_eq!(ca.len(),cb.len());
        for (a,b) in ca.iter().zip(&cb) {assert_eq!((&a.chain,a.start_off,a.end_off,a.count,a.polya),(&b.chain,b.start_off,b.end_off,b.count,b.polya));}
        assert!(ca.iter().all(|c|!c.at_start && !c.at_end));
    }

}
