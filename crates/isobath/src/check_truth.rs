//! Post-hoc graph coverage. Terminal segment projection is distinct from exact endpoint recovery.
use anyhow::{ensure,Context};
use clap::Args as ClapArgs;
use rustc_hash::FxHashMap;
use std::fs::File;
use std::io::{BufWriter,Write};
use std::path::PathBuf;
use isobath_graph::{Path,SpliceGraph};
use isobath_locus::BuiltLocus;
use isobath_reads::io::{read_gtf,Transcript};

#[derive(ClapArgs,Debug,Clone,serde::Serialize)]
pub struct Args {
    #[arg(long)] pub loci:PathBuf,
    #[arg(long)] pub truth_gtf:PathBuf,
    #[arg(long)] pub out:PathBuf,
}
impl Args { pub fn validate(&self)->anyhow::Result<()> { Ok(()) } }

#[derive(Debug,Default)]
struct Projection {
    path:Option<Path>,in_graph:bool,expansion5:Option<i64>,expansion3:Option<i64>,
    chain_preserved:bool,exact_full:bool,
}
impl Projection {
    fn within(&self,tol:i64)->bool { self.in_graph && self.expansion5.is_some_and(|x|x.abs()<=tol) && self.expansion3.is_some_and(|x|x.abs()<=tol) }
}
fn projected_exons(locus:&BuiltLocus,path:&Path)->Vec<(i64,i64)> {
    let mut segments:Vec<_>=path.0.iter().map(|&p|{let s=&locus.graph.segments[p as usize];(s.start,s.end)}).collect();
    segments.sort_unstable();let mut exons:Vec<(i64,i64)>=Vec::new();
    for (start,end) in segments {
        if let Some(last)=exons.last_mut() { if last.1==start {last.1=end;continue;} }
        exons.push((start,end));
    }
    exons
}
fn projection(locus:&BuiltLocus,graph:&SpliceGraph,truth:&Transcript)->Projection {
    let Some(path)=locus.path_for_exons(&truth.exons) else {return Projection::default()};
    let exons=projected_exons(locus,&path);
    let left=truth.exons[0].0-exons[0].0;
    let right=exons.last().unwrap().1-truth.exons.last().unwrap().1;
    let (expansion5,expansion3)=if truth.strand=='+' {(left,right)}else{(right,left)};
    let chain=|exons:&[(i64,i64)]|exons.windows(2).map(|w|(w[0].1,w[1].0)).collect::<Vec<_>>();
    let in_graph=graph.contains_path(&path);
    Projection {path:Some(path),in_graph,expansion5:Some(expansion5),expansion3:Some(expansion3),
        chain_preserved:chain(&exons)==chain(&truth.exons),exact_full:in_graph && exons==truth.exons}
}

pub fn run(a:Args)->anyhow::Result<serde_json::Value> {
    let loci=crate::validation::read_loci(&a.loci,false)?;
    let truth=read_gtf(&a.truth_gtf).with_context(||format!("read truth GTF {}",a.truth_gtf.display()))?;
    ensure!(!truth.is_empty(),"truth GTF contains no exon-defined transcripts");
    for t in &truth {
        crate::validation::identifier("truth transcript id",&t.id)?;
        ensure!(matches!(t.strand,'+'|'-') && !t.exons.is_empty() && t.exons.iter().all(|&(s,e)|s>=0 && e>s)
            && t.exons.windows(2).all(|w|w[0].1<w[1].0),"truth transcript {} has invalid strand or exon coordinates",t.id);
    }
    // Prefix maxima make the interval search valid even for nested/overlapping supplied loci.
    type LocusSpanIndex = FxHashMap<(String, char), Vec<(i64, i64, usize)>>;
    let mut index: LocusSpanIndex = FxHashMap::default();
    for (i,l) in loci.iter().enumerate() {index.entry((l.spec.chrom.clone(),l.spec.strand)).or_default().push((l.spec.start,l.spec.end,i));}
    let index:FxHashMap<_,_>=index.into_iter().map(|(key,mut spans)| {
        spans.sort_unstable();let mut maximum=0;let prefix:Vec<i64>=spans.iter().map(|x|{maximum=maximum.max(x.1);maximum}).collect();
        (key,(spans,prefix))
    }).collect();
    let graphs:Vec<_>=loci.iter().map(|l|SpliceGraph::from_export(&l.graph)).collect();
    let mut writer=BufWriter::new(File::create(&a.out)?);
    writeln!(writer,"transcript\tchrom\tstrand\tn_exons\tlocus\tin_locus\tmappable\tin_graph\tannotated_in_locus\tn_paths\tn_reads\tpath\tprojected_path_in_graph\texact_endpoint_in_graph\texact_full_transcript_in_graph\tintron_chain_preserved\tend_expansion5\tend_expansion3\tendpoint_tol20_in_graph\tendpoint_tol50_in_graph\tendpoint_tol200_in_graph\tin_graph_definition\tend_coordinate_basis")?;
    let (mut projected,mut exact,mut exact_full,mut tol20,mut tol50)=(0,0,0,0,0);
    for t in &truth {
        let (start,end)=t.span();let mut chosen=None;let mut overlap=0;
        if let Some((spans,prefix))=index.get(&(t.chrom.clone(),t.strand)) {
            let first=prefix.partition_point(|&maximum|maximum<=start);
            for &(s,e,i) in spans[first..].iter().take_while(|x|x.0<end) {
                let n=end.min(e)-start.max(s);if n>overlap {overlap=n;chosen=Some(i);}
            }
        }
        let p=chosen.map(|i|projection(&loci[i],&graphs[i],t)).unwrap_or_default();
        projected+=usize::from(p.in_graph);exact+=usize::from(p.within(0));exact_full+=usize::from(p.exact_full);
        tol20+=usize::from(p.within(20));tol50+=usize::from(p.within(50));
        let (locus,annotated,n_paths,n_reads)=chosen.map(|i|(&loci[i].spec.id[..],loci[i].annotated_paths.iter().any(|(id,_)|id==&t.id),loci[i].n_paths,loci[i].n_reads))
            .unwrap_or((".",false,0.0,0));
        let path=p.path.as_ref().map(|p|p.0.iter().map(u32::to_string).collect::<Vec<_>>().join("-")).unwrap_or_else(||".".into());
        let number=|x:Option<i64>|x.map(|v|v.to_string()).unwrap_or_else(||".".into());
        writeln!(writer,"{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\tprojected_path_in_graph\tgraph_segment_bounds_before_reporting_refinement",
            t.id,t.chrom,t.strand,t.exons.len(),locus,chosen.is_some(),p.path.is_some(),p.in_graph,annotated,n_paths,n_reads,path,p.in_graph,p.within(0),p.exact_full,p.chain_preserved,
            number(p.expansion5),number(p.expansion3),p.within(20),p.within(50),p.within(200))?;
    }
    writer.flush()?;
    Ok(serde_json::json!({"truth_transcripts":truth.len(),"projected_path_in_graph":projected,"exact_endpoint_in_graph":exact,
        "exact_full_transcript_in_graph":exact_full,"endpoint_tol20_in_graph":tol20,"endpoint_tol50_in_graph":tol50,
        "legacy_in_graph_definition":"projected_path_in_graph","locus_assignment":"largest_span_overlap_on_same_chromosome_and_strand",
        "positive_end_expansion":"projected transcript extends outward beyond truth endpoint","end_coordinate_basis":"graph_segment_bounds_before_reporting_refinement"}))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture(strand:char)->BuiltLocus {
        serde_json::from_value(serde_json::json!({"observation_version":2,"spec":{"id":"locus","chrom":"chr1","strand":strand,"start":100,"end":400,"transcripts":[]},
            "graph":{"segments":if strand=='+' {serde_json::json!([{"id":0,"start":100,"end":200},{"id":1,"start":300,"end":400}])}else{serde_json::json!([{"id":0,"start":300,"end":400},{"id":1,"start":100,"end":200}])},
            "edges":[[0,1,{"Junction":{"annotated":true}}]],"sources":[[0,true]],"sinks":[[1,true]]},"classes":[],"annotated_paths":[],"n_reads":0,"n_unassignable":0,"n_paths":1.0,"end_support":[]})).unwrap()
    }
    #[test]
    fn projected_terminals_do_not_imply_exact_recovery_on_either_strand() {
        for strand in ['+','-'] {
            let l=fixture(strand);let graph=SpliceGraph::from_export(&l.graph);
            let t=Transcript{id:"t".into(),gene:"g".into(),chrom:"chr1".into(),strand,exons:vec![(110,200),(300,380)]};
            let p=projection(&l,&graph,&t);assert!(p.in_graph && p.chain_preserved && p.within(20));
            assert!(!p.within(0) && !p.exact_full);
            assert_eq!((p.expansion5,p.expansion3),if strand=='+'{(Some(10),Some(20))}else{(Some(20),Some(10))});
            let exact=Transcript{exons:vec![(100,200),(300,400)],..t};assert!(projection(&l,&graph,&exact).exact_full);
        }
    }
}
