//! Optional, original-coordinate paired-junction preprocessing.
//! This implementation uses raw read support and immutable source-to-target maps;
//! it does not copy a comparator's correction or graph-construction implementation.
use std::cmp::Reverse;
use std::collections::BTreeMap;
use rustc_hash::{FxHashMap,FxHashSet};
use serde::{Deserialize,Serialize};
use isobath_reads::io::AlignedRead;

type Junction=(i64,i64);

#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct JunctionCorrectionMapping {
    pub source:Junction,
    pub target:Junction,
    pub source_raw_reads:u64,
    pub target_raw_reads:u64,
    pub target_annotated:bool,
    pub corrected_occurrences_before_snap:usize,
    pub geometry_reverted_occurrences:usize,
}

#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct JunctionCorrectionAudit {
    pub tolerance:i64,
    pub support_ratio:f64,
    pub minimum_source_reads:u64,
    pub raw_locus_reads:usize,
    pub raw_spliced_reads:usize,
    pub raw_distinct_junctions:usize,
    pub eligible_unannotated_sources:usize,
    pub corrected_reads_before_snap:usize,
    pub corrected_junctions_before_snap:usize,
    pub corrected_reads_accepted:usize,
    pub corrected_junctions_accepted:usize,
    pub geometry_reverted_reads:usize,
    pub geometry_reverted_junctions:usize,
    pub mappings:Vec<JunctionCorrectionMapping>,
}

impl JunctionCorrectionAudit {
    pub fn validate(&self)->Result<(),&'static str> {
        if self.tolerance<=0 || self.tolerance>i64::MAX/4 || !self.support_ratio.is_finite() || self.support_ratio<=1.0 || self.minimum_source_reads!=2 {
            return Err("invalid junction-correction parameters");
        }
        if self.raw_spliced_reads>self.raw_locus_reads || self.eligible_unannotated_sources>self.raw_distinct_junctions || self.mappings.len()>self.eligible_unannotated_sources
            || self.corrected_reads_before_snap as u128+self.geometry_reverted_reads as u128>self.raw_spliced_reads as u128
            || self.corrected_reads_accepted>self.corrected_reads_before_snap || self.corrected_junctions_accepted>self.corrected_junctions_before_snap
            || self.corrected_reads_accepted>self.corrected_junctions_accepted || self.corrected_reads_before_snap>self.corrected_junctions_before_snap
            || self.geometry_reverted_reads>self.geometry_reverted_junctions {return Err("invalid junction-correction read totals");}
        let mut seen=FxHashSet::default();let (mut applied,mut reverted)=(0u128,0u128);
        for m in &self.mappings {
            if m.source.0<0 || m.source.1<=m.source.0 || m.target.0<0 || m.target.1<=m.target.0 || m.source==m.target || !seen.insert(m.source)
                || m.source.0.abs_diff(m.target.0)>self.tolerance as u64 || m.source.1.abs_diff(m.target.1)>self.tolerance as u64
                || m.source_raw_reads<2 || (m.target_raw_reads as f64)<self.support_ratio*m.source_raw_reads as f64
                || m.source_raw_reads>self.raw_spliced_reads as u64 || m.target_raw_reads>self.raw_spliced_reads as u64
                || m.corrected_occurrences_before_snap as u128+m.geometry_reverted_occurrences as u128!=m.source_raw_reads as u128 {
                return Err("invalid original junction-correction mapping or support");
            }
            applied+=m.corrected_occurrences_before_snap as u128;reverted+=m.geometry_reverted_occurrences as u128;
        }
        if applied!=self.corrected_junctions_before_snap as u128 || reverted!=self.geometry_reverted_junctions as u128 {
            return Err("junction-correction mapping totals disagree");
        }
        Ok(())
    }
}

pub(crate) struct CorrectionResult {
    pub reads:Vec<Option<AlignedRead>>,
    pub changed_junctions:Vec<usize>,
    pub audit:JunctionCorrectionAudit,
}

fn valid_blocks(blocks:&[(i64,i64)])->bool {
    !blocks.is_empty() && blocks.iter().all(|&(s,e)|s>=0 && e>s)
        && blocks.windows(2).all(|w|w[0].1<w[1].0)
}

/// Count original, locus-assigned mapped reads. Each source must occur in at
/// least two reads; an annotated whole intron is immutable. Targets must be
/// observed at ratio times the ORIGINAL source support, including annotated
/// targets. Mapping decisions never use counts after any correction.
///
/// When `motif_gate` is `Some((genome, forward, canonical_ratio))`, conservative
/// motif- and ratio-gated reconciliation is applied (intended for high-accuracy
/// PacBio reads):
///   - Target must be annotated or carry a canonical splice dinucleotide
///     (`GT-AG`, `GC-AG`, or `AT-AC`).
///   - Non-canonical sources merge into canonical/annotated targets at `ratio`
///     (default 5.0x).
///   - Canonical sources merge into canonical/annotated targets only at the
///     stricter `canonical_ratio` (default 20.0x, i.e. <5% relative support),
///     protecting genuine tandem alternative splice sites (e.g. NAGNAG).
#[cfg(test)]
pub(crate) fn correct(reads:&[&AlignedRead],annotated:&FxHashSet<Junction>,tolerance:i64,ratio:f64)->CorrectionResult {
    correct_with_motifs(reads, annotated, tolerance, ratio, None)
}

pub(crate) fn correct_with_motifs(
    reads: &[&AlignedRead],
    annotated: &FxHashSet<Junction>,
    tolerance: i64,
    ratio: f64,
    motif_gate: Option<(&crate::LocusSequence, bool, f64)>,
) -> CorrectionResult {
    assert!(tolerance>0 && tolerance<=i64::MAX/4,"junction correction requires a positive bounded tolerance");
    assert!(ratio.is_finite() && ratio>1.0,"junction correction support ratio must be finite and greater than one");
    if let Some((_, _, cr)) = motif_gate {
        assert!(cr.is_finite() && cr >= ratio, "canonical junction correction ratio must be >= ratio");
    }
    let mut counts=BTreeMap::<Junction,u64>::new();
    for read in reads {
        assert!(valid_blocks(&read.blocks),"junction correction requires valid original exon geometry");
        for w in read.blocks.windows(2) {*counts.entry((w[0].1,w[1].0)).or_default()+=1;}
    }
    let ordered:Vec<_>=counts.iter().map(|(&j,&n)|(j,n)).collect();
    let motif_cache: Option<FxHashMap<Junction, u8>> = motif_gate.map(|(g, forward, _)| {
        counts.keys().map(|&j| (j, crate::classify_splice_motif(g, j.0, j.1, forward))).collect()
    });
    let mut mappings=Vec::new();let mut eligible=0;
    for (&source,&source_count) in &counts {
        if source_count<2 || annotated.contains(&source) {continue;}
        eligible+=1;
        let src_is_canon = motif_cache.as_ref().is_some_and(|mc| mc.get(&source).copied().unwrap_or(4) <= 2);
        let req_ratio = match motif_gate {
            Some((_, _, cr)) if src_is_canon => cr,
            _ => ratio,
        };
        let begin=ordered.partition_point(|&(j,_)|j.0<source.0.saturating_sub(tolerance));
        let mut best=None;
        for &(target,n) in &ordered[begin..] {
            if target.0>source.0.saturating_add(tolerance) {break;}
            if target==source || target.1.abs_diff(source.1)>tolerance as u64 || (n as f64)<req_ratio*(source_count as f64) {continue;}
            let is_annotated=annotated.contains(&target);
            if let Some(ref mc) = motif_cache {
                let tgt_is_canon = mc.get(&target).copied().unwrap_or(4) <= 2;
                if !is_annotated && !tgt_is_canon {
                    continue;
                }
            }
            let displacement=target.0.abs_diff(source.0)+target.1.abs_diff(source.1);
            let rank=(n,is_annotated,Reverse(displacement),Reverse(target.0),Reverse(target.1));
            if best.as_ref().is_none_or(|(old,_)|rank>*old) {best=Some((rank,target));}
        }
        if let Some((rank,target))=best {
            mappings.push(JunctionCorrectionMapping {source,target,source_raw_reads:source_count,target_raw_reads:rank.0,target_annotated:rank.1,
                corrected_occurrences_before_snap:0,geometry_reverted_occurrences:0});
        }
    }
    let lookup:FxHashMap<_,_>=mappings.iter().enumerate().map(|(i,m)|(m.source,i)).collect();
    let mut corrected=vec![None;reads.len()];let mut changed=vec![0;reads.len()];
    let (mut corrected_reads,mut corrected_junctions,mut reverted_reads,mut reverted_junctions)=(0,0,0,0);
    for (ri,read) in reads.iter().enumerate() {
        let proposals:Vec<_>=read.blocks.windows(2).enumerate().filter_map(|(k,w)|lookup.get(&(w[0].1,w[1].0)).map(|&index|(k,index))).collect();
        if proposals.is_empty() {continue;}
        let mut blocks=read.blocks.clone();
        // Lookups all used the original blocks above. A target mapped elsewhere
        // is not corrected a second time, and neighbors never feed each other.
        for &(k,index) in &proposals {blocks[k].1=mappings[index].target.0;blocks[k+1].0=mappings[index].target.1;}
        if !valid_blocks(&blocks) || blocks[0].0!=read.blocks[0].0 || blocks.last().unwrap().1!=read.blocks.last().unwrap().1 {
            reverted_reads+=1;reverted_junctions+=proposals.len();
            for &(_,index) in &proposals {mappings[index].geometry_reverted_occurrences+=1;}
            continue;
        }
        let mut copy=(**read).clone();copy.blocks=blocks;corrected[ri]=Some(copy);changed[ri]=proposals.len();
        corrected_reads+=1;corrected_junctions+=proposals.len();
        for &(_,index) in &proposals {mappings[index].corrected_occurrences_before_snap+=1;}
    }
    CorrectionResult {reads:corrected,changed_junctions:changed,audit:JunctionCorrectionAudit {
        tolerance,support_ratio:ratio,minimum_source_reads:2,raw_locus_reads:reads.len(),raw_spliced_reads:reads.iter().filter(|r|r.blocks.len()>1).count(),
        raw_distinct_junctions:counts.len(),eligible_unannotated_sources:eligible,corrected_reads_before_snap:corrected_reads,
        corrected_junctions_before_snap:corrected_junctions,corrected_reads_accepted:0,corrected_junctions_accepted:0,
        geometry_reverted_reads:reverted_reads,geometry_reverted_junctions:reverted_junctions,mappings}}
}

#[cfg(test)]
mod tests {
    use super::*;
    fn read(blocks:&[(i64,i64)],reverse:bool)->AlignedRead {
        AlignedRead {chrom_id:0,is_reverse:reverse,ts:Some('+'),xs:None,blocks:blocks.to_vec(),mapq:60,clip_left:0,clip_right:0,
            polya_left:false,polya_right:false,clip_left_seq:vec![],clip_right_seq:vec![],
            end_left_seq:vec![],end_right_seq:vec![],intron_flanks:vec![]}
    }
    fn add(reads:&mut Vec<AlignedRead>,junction:Junction,count:usize,reverse:bool) {
        reads.extend((0..count).map(|_|read(&[(0,junction.0),(junction.1,500)],reverse)));
    }
    fn run(reads:&[AlignedRead],ann:&[Junction],tol:i64)->CorrectionResult {
        correct(&reads.iter().collect::<Vec<_>>(),&ann.iter().copied().collect(),tol,5.0)
    }
    #[test]
    fn paired_both_strand_correction_preserves_external_ends() {
        for reverse in [false,true] {
            let mut reads=Vec::new();add(&mut reads,(102,202),2,reverse);add(&mut reads,(100,200),10,reverse);
            let result=run(&reads,&[(100,200)],5);
            assert!(result.audit.validate().is_ok());
            let mut invalid=result.audit.clone();invalid.mappings[0].source_raw_reads+=1;
            assert!(invalid.validate().is_err());
            assert_eq!(result.audit.corrected_reads_before_snap,2);assert_eq!(result.audit.mappings.len(),1);
            for ri in 0..2 {let corrected=result.reads[ri].as_ref().unwrap();assert_eq!(corrected.blocks,vec![(0,100),(200,500)]);assert_eq!(corrected.is_reverse,reverse);}
            assert!(result.reads[2..].iter().all(Option::is_none));
        }
    }
    #[test]
    fn protects_whole_annotated_sources_and_requires_ratio_for_annotated_targets() {
        let mut reads=Vec::new();add(&mut reads,(102,202),2,false);add(&mut reads,(100,200),9,false);
        assert!(run(&reads,&[(100,200)],5).audit.mappings.is_empty());
        add(&mut reads,(100,200),1,false);
        assert!(run(&reads,&[(102,202),(100,200)],5).audit.mappings.is_empty());
        // Two independently annotated sites are not an annotated whole intron.
        assert_eq!(run(&reads,&[(102,300),(50,202)],5).audit.mappings[0].source,(102,202));
        let mut singleton=Vec::new();add(&mut singleton,(102,202),1,false);add(&mut singleton,(100,200),10,false);
        assert!(run(&singleton,&[],5).audit.mappings.is_empty());
    }
    #[test]
    fn both_sites_must_be_within_tolerance_and_ranking_is_deterministic() {
        let mut reads=Vec::new();add(&mut reads,(100,200),2,false);add(&mut reads,(101,210),20,false);
        assert!(run(&reads,&[],5).audit.mappings.is_empty());
        add(&mut reads,(99,199),10,false);add(&mut reads,(103,203),10,false);
        assert_eq!(run(&reads,&[(103,203)],5).audit.mappings[0].target,(103,203));
        assert_eq!(run(&reads,&[],5).audit.mappings[0].target,(99,199));
        add(&mut reads,(101,201),10,false);
        assert_eq!(run(&reads,&[],5).audit.mappings[0].target,(99,199));
        reads.reverse();assert_eq!(run(&reads,&[],5).audit.mappings[0].target,(99,199));
    }
    #[test]
    fn immutable_original_map_does_not_chain_or_aggregate_counts() {
        let mut reads=Vec::new();add(&mut reads,(100,200),2,false);add(&mut reads,(105,205),10,false);add(&mut reads,(110,210),50,false);
        let result=run(&reads,&[],5);
        assert_eq!(result.reads[0].as_ref().unwrap().blocks,vec![(0,105),(205,500)]);
        assert_eq!(result.reads[2].as_ref().unwrap().blocks,vec![(0,110),(210,500)]);
        assert_eq!(result.audit.mappings[1].source_raw_reads,10);assert_eq!(result.audit.corrected_reads_before_snap,12);
    }
    #[test]
    fn neighboring_corrections_that_collapse_an_exon_revert_the_entire_read() {
        for reverse in [false,true] {
            let mut reads=vec![read(&[(0,100),(200,204),(300,500)],reverse);2];
            add(&mut reads,(100,204),10,reverse);add(&mut reads,(200,300),10,reverse);
            let result=run(&reads,&[],5);
            assert!(result.reads[0].is_none() && result.reads[1].is_none());
            assert_eq!(result.audit.geometry_reverted_reads,2);assert_eq!(result.audit.geometry_reverted_junctions,4);
            assert_eq!(result.audit.corrected_reads_before_snap,0);
        }
    }

    #[test]
    fn builder_graph_and_physical_classes_share_corrected_junctions() {
        for strand in ['+','-'] {
            let tx=isobath_reads::io::Transcript {id:"known".into(),gene:"g".into(),chrom:"chr".into(),strand,exons:vec![(0,100),(200,500)]};
            let mut reads=Vec::new();add(&mut reads,(102,202),2,strand=='-');add(&mut reads,(100,200),10,strand=='-');
            let refs:Vec<_>=reads.iter().collect();let spec=crate::cluster_loci(std::slice::from_ref(&tx)).remove(0);
            let off=crate::build_locus(&spec,std::slice::from_ref(&tx),&refs,&crate::LocusParams::default(),None);
            assert!(off.junction_correction.is_none());
            assert!(!serde_json::to_string(&off).unwrap().contains("junction_correction"));
            let on=crate::build_locus(&spec,&[tx],&refs,&crate::LocusParams {junction_correction_tol:5,..Default::default()},None);
            let audit=on.junction_correction.as_ref().unwrap();
            assert_eq!(audit.raw_locus_reads,12);assert_eq!(audit.corrected_reads_before_snap,2);assert_eq!(audit.corrected_reads_accepted,2);
            assert_eq!(on.n_reads,12);assert_eq!(on.n_unassignable,0);assert_eq!(on.classes.len(),1);assert_eq!(on.classes[0].count,12.0);
            for &(u,v,kind) in &on.graph.edges {
                if matches!(kind,isobath_graph::EdgeKind::Junction {..}) {
                    let a=&on.graph.segments[u as usize];let b=&on.graph.segments[v as usize];
                    assert_eq!(if strand=='+' {(a.end,b.start)}else{(b.end,a.start)},(100,200));
                }
            }
            assert_eq!(reads[0].blocks,vec![(0,102),(202,500)]); // Raw input retained.
        }
    }

    #[test]
    fn motif_gated_correction_merges_noncanon_and_protects_expressed_nagnag() {
        // Build a 400 bp locus sequence starting at 0 with:
        // - canonical GT-AG intron at (100, 200)
        // - canonical GT-AG tandem NAGNAG intron at (100, 203)
        // - non-canonical AA-TT slip at (102, 201)
        let mut seq = vec![b'C'; 400];
        seq[100] = b'G'; seq[101] = b'T';
        seq[198] = b'A'; seq[199] = b'G';
        seq[201] = b'A'; seq[202] = b'G';
        seq[102] = b'A'; seq[103] = b'A';
        seq[199] = b'G'; // note 201-2=199 -> GA, non-canonical
        let g = crate::LocusSequence { start: 0, seq };
        assert_eq!(crate::classify_splice_motif(&g, 100, 200, true), 0); // GT-AG
        assert_eq!(crate::classify_splice_motif(&g, 100, 203, true), 0); // GT-AG
        assert_eq!(crate::classify_splice_motif(&g, 102, 201, true), 3); // NonCanonical

        // 20 reads at major GT-AG (100,200), 3 reads at tandem GT-AG (100,203) [ratio 6.7 < 20 -> protected!],
        // 3 reads at non-canonical slip (102,201) [ratio 6.7 >= 5 -> merged into (100,200)!].
        let mut reads = Vec::new();
        add(&mut reads, (100, 200), 20, false);
        add(&mut reads, (100, 203), 3, false);
        add(&mut reads, (102, 201), 3, false);
        let refs: Vec<_> = reads.iter().collect();
        let res = correct_with_motifs(&refs, &FxHashSet::default(), 10, 5.0, Some((&g, true, 20.0)));
        assert!(res.audit.validate().is_ok());
        assert_eq!(res.audit.mappings.len(), 1);
        assert_eq!(res.audit.mappings[0].source, (102, 201));
        assert_eq!(res.audit.mappings[0].target, (100, 200));

        // Now boost major GT-AG to 60 reads (ratio 20.0x vs 3 reads -> weak canonical slip merged).
        add(&mut reads, (100, 200), 40, false);
        let refs2: Vec<_> = reads.iter().collect();
        let res2 = correct_with_motifs(&refs2, &FxHashSet::default(), 10, 5.0, Some((&g, true, 20.0)));
        assert!(res2.audit.validate().is_ok());
        assert_eq!(res2.audit.mappings.len(), 2);
    }
}
