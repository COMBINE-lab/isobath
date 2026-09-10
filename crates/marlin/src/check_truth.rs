//! `marlin check-truth`: for each truth transcript, report the locus it falls in, whether the
//! inference graph contains its path (source→sink), and locus path counts. Truth is never used
//! to build the graph; this is a post-hoc containment check (plan §A7).

use anyhow::Context;
use clap::Args as ClapArgs;
use rustc_hash::FxHashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use marlin_graph::SpliceGraph;
use marlin_locus::BuiltLocus;
use marlin_reads::io::read_gtf;

#[derive(ClapArgs, Debug, Clone)]
pub struct Args {
    #[arg(long)]
    pub loci: PathBuf,
    #[arg(long)]
    pub truth_gtf: PathBuf,
    #[arg(long)]
    pub out: PathBuf,
}

pub fn run(a: Args) -> anyhow::Result<()> {
    let f = BufReader::new(File::open(&a.loci).context("open loci")?);
    let loci: Vec<BuiltLocus> = f.lines().map(|l| Ok(serde_json::from_str(&l?)?)).collect::<anyhow::Result<_>>()?;
    let truth = read_gtf(&a.truth_gtf)?;
    // Index loci by (chrom, strand) sorted by start.
    let mut idx: FxHashMap<(String, char), Vec<(i64, i64, usize)>> = FxHashMap::default();
    for (i, l) in loci.iter().enumerate() {
        idx.entry((l.spec.chrom.clone(), l.spec.strand)).or_default().push((l.spec.start, l.spec.end, i));
    }
    for v in idx.values_mut() {
        v.sort_unstable();
    }
    let graphs: Vec<SpliceGraph> = loci.iter().map(|l| SpliceGraph::from_export(&l.graph)).collect();
    let mut out = BufWriter::new(File::create(&a.out)?);
    writeln!(out, "transcript\tchrom\tstrand\tn_exons\tlocus\tin_locus\tmappable\tin_graph\tannotated_in_locus\tn_paths\tn_reads\tpath")?;
    for t in &truth {
        let (s, e) = t.span();
        let mut locus: Option<usize> = None;
        if let Some(v) = idx.get(&(t.chrom.clone(), t.strand)) {
            let i = v.partition_point(|x| x.1 <= s);
            let mut best = (0i64, None);
            let mut k = i;
            while k < v.len() && v[k].0 < e {
                let ov = e.min(v[k].1) - s.max(v[k].0);
                if ov > best.0 {
                    best = (ov, Some(v[k].2));
                }
                k += 1;
            }
            locus = best.1;
        }
        match locus {
            None => writeln!(out, "{}\t{}\t{}\t{}\t.\tfalse\tfalse\tfalse\tfalse\t0\t0\t.", t.id, t.chrom, t.strand, t.exons.len())?,
            Some(li) => {
                let l = &loci[li];
                let path = l.path_for_exons(&t.exons);
                let in_graph = path.as_ref().map(|p| graphs[li].contains_path(p)).unwrap_or(false);
                let ann = l.annotated_paths.iter().any(|(id, _)| id == &t.id);
                writeln!(
                    out,
                    "{}\t{}\t{}\t{}\t{}\ttrue\t{}\t{}\t{}\t{}\t{}\t{}",
                    t.id,
                    t.chrom,
                    t.strand,
                    t.exons.len(),
                    l.spec.id,
                    path.is_some(),
                    in_graph,
                    ann,
                    l.n_paths,
                    l.n_reads,
                    path.map(|p| p.0.iter().map(|x| x.to_string()).collect::<Vec<_>>().join("-")).unwrap_or_else(|| ".".into())
                )?;
            }
        }
    }
    Ok(())
}
