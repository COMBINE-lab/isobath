//! Multi-sample union locus merging for joint cohort inference (`isobath solve-cohort`).
//!
//! Merges per-sample `BuiltLocus` graphs sharing the same annotated locus ID (or overlapping
//! de novo novel-locus spans on the same chromosome and strand) into a single unified segment
//! coordinate space, remapping every sample's read classes, edges, ends, and phased junction
//! pairs losslessly onto the union graph. When K = 1, the remapping is the identity.

use rustc_hash::{FxHashMap, FxHashSet};
use isobath_graph::{EdgeKind, GraphExport, Path, SegId, Segment, SpliceGraph};
use isobath_reads::ReadClass;
use crate::{BuiltLocus, EndSeqMeta, JunctionSeqMeta, LocusSpec};

/// One locus merged across `n_samples` cohort members.
#[derive(Clone, Debug)]
pub struct CohortLocus {
    pub spec: LocusSpec,
    pub graph: GraphExport,
    /// Per-sample remapped read classes (length = total cohort samples; empty if sample absent).
    pub sample_classes: Vec<Vec<ReadClass>>,
    /// Per-sample total read count in this locus.
    pub sample_n_reads: Vec<usize>,
    /// Union of annotated paths representable in the unified graph.
    pub annotated_paths: Vec<(String, Path)>,
    /// Union of original micro-intron-collapsed annotated exons, if any.
    pub annotated_original_exons: Option<crate::AnnotatedOriginalExons>,
    /// Union of consecutive-junction phasing pairs `(u1, v1, u2, v2, total_reads, annotated)`.
    pub phased_junction_pairs: Vec<crate::PhasedJunctionPair>,
    /// Union of sequence-aware junction metadata (if present in any sample).
    pub junction_seq_meta: Option<Vec<JunctionSeqMeta>>,
    /// Union of 3' downstream A-richness metadata (if present in any sample).
    pub end_seq_meta: Option<Vec<EndSeqMeta>>,
    /// Per-sample presence mask (true if sample contributed >=1 read class).
    pub sample_present: Vec<bool>,
}

/// Remap a single `BuiltLocus` onto unified genomic segment intervals `cand` (sorted ascending).
fn build_seg_map(
    locus: &BuiltLocus,
    cand: &[(i64, i64)],
    forward: bool,
) -> FxHashMap<SegId, Vec<SegId>> {
    let n_u = cand.len();
    let to_uid = |gi: usize| -> SegId { if forward { gi as SegId } else { (n_u - 1 - gi) as SegId } };
    let mut map: FxHashMap<SegId, Vec<SegId>> = FxHashMap::default();
    for seg in &locus.graph.segments {
        let mut i = cand.partition_point(|c| c.1 <= seg.start);
        let mut uids = Vec::new();
        while i < n_u && cand[i].0 < seg.end {
            uids.push(to_uid(i));
            i += 1;
        }
        if !forward {
            uids.reverse();
        }
        map.insert(seg.id, uids);
    }
    map
}

/// Merge a slice of `(sample_idx, &BuiltLocus)` belonging to the same genomic locus across a
/// cohort of `n_samples` samples.
pub fn merge_cohort_locus(n_samples: usize, members: &[(usize, &BuiltLocus)]) -> CohortLocus {
    assert!(!members.is_empty(), "merge_cohort_locus requires at least one sample locus");
    let first = members[0].1;
    let forward = first.spec.strand == '+';

    // Unified LocusSpec span across all members.
    let mut spec = first.spec.clone();
    for &(_, l) in members.iter().skip(1) {
        spec.start = spec.start.min(l.spec.start);
        spec.end = spec.end.max(l.spec.end);
    }

    // 1. Collect all genomic segment boundaries from every member and keep covered intervals.
    let mut bounds: Vec<i64> = Vec::new();
    for &(_, l) in members {
        for s in &l.graph.segments {
            bounds.push(s.start);
            bounds.push(s.end);
        }
    }
    bounds.sort_unstable();
    bounds.dedup();
    let raw_cand: Vec<(i64, i64)> = bounds.windows(2).map(|w| (w[0], w[1])).collect();
    let mut covered = vec![false; raw_cand.len()];
    for &(_, l) in members {
        for s in &l.graph.segments {
            let mut i = raw_cand.partition_point(|c| c.1 <= s.start);
            while i < raw_cand.len() && raw_cand[i].0 < s.end {
                covered[i] = true;
                i += 1;
            }
        }
    }
    let cand: Vec<(i64, i64)> = raw_cand
        .into_iter()
        .zip(covered)
        .filter_map(|(c, ok)| ok.then_some(c))
        .collect();
    let n_u = cand.len();
    let segments: Vec<Segment> = (0..n_u)
        .map(|uid| {
            let gi = if forward { uid } else { n_u - 1 - uid };
            Segment { id: uid as SegId, start: cand[gi].0, end: cand[gi].1 }
        })
        .collect();
    let mut graph = SpliceGraph::new(segments);

    let mut sample_classes: Vec<Vec<ReadClass>> = vec![Vec::new(); n_samples];
    let mut sample_n_reads: Vec<usize> = vec![0; n_samples];
    let mut sample_present: Vec<bool> = vec![false; n_samples];
    let mut ann_map: FxHashMap<String, Path> = FxHashMap::default();
    let mut ann_orig_map: FxHashMap<String, Vec<(i64, i64)>> = FxHashMap::default();
    let mut pair_map: FxHashMap<(SegId, SegId, SegId, SegId), (u32, bool)> = FxHashMap::default();
    let mut jmeta_map: FxHashMap<(SegId, SegId), JunctionSeqMeta> = FxHashMap::default();
    let mut emeta_map: FxHashMap<SegId, EndSeqMeta> = FxHashMap::default();
    let mut any_jmeta = false;
    let mut any_emeta = false;

    for &(si, l) in members {
        let smap = build_seg_map(l, &cand, forward);
        // Add intra-segment adjacent edges where an old segment was subdivided.
        for uids in smap.values() {
            for w in uids.windows(2) {
                graph.add_edge(w[0], w[1], EdgeKind::Adjacent);
            }
        }
        // Remap graph edges.
        for &(a, b, kind) in &l.graph.edges {
            if let (Some(ua), Some(ub)) = (smap.get(&a), smap.get(&b)) {
                if let (Some(&u_from), Some(&u_to)) = (ua.last(), ub.first()) {
                    if u_from < u_to {
                        graph.add_edge(u_from, u_to, kind);
                    }
                }
            }
        }
        // Remap sources & sinks.
        for &(src, ann) in &l.graph.sources {
            if let Some(u) = smap.get(&src).and_then(|v| v.first()).copied() {
                graph.add_source(u, ann);
            }
        }
        for &(snk, ann) in &l.graph.sinks {
            if let Some(u) = smap.get(&snk).and_then(|v| v.last()).copied() {
                graph.add_sink(u, ann);
            }
        }
        // Remap annotated paths.
        for (tid, p) in &l.annotated_paths {
            let mut new_p = Vec::new();
            let mut ok = true;
            for &s in &p.0 {
                if let Some(v) = smap.get(&s) {
                    new_p.extend_from_slice(v);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && !new_p.is_empty() {
                let path = Path(new_p);
                if graph.contains_path(&path) {
                    ann_map.entry(tid.clone()).or_insert(path);
                }
            }
        }
        if let Some(ref orig) = l.annotated_original_exons {
            for (tid, exs) in orig {
                ann_orig_map.entry(tid.clone()).or_insert_with(|| exs.clone());
            }
        }
        // Remap read classes (preserving physical offsets & termini verbatim; adjust offsets if
        // terminal segment was subdivided so start_off/end_off stay relative to the new terminal seg).
        let mut remapped_classes = Vec::with_capacity(l.classes.len());
        let old_segs: FxHashMap<SegId, (i64, i64)> = l.graph.segments.iter().map(|s| (s.id, (s.start, s.end))).collect();
        for c in &l.classes {
            if c.chain.is_empty() { continue; }
            let mut new_chain: Vec<SegId> = Vec::new();
            let mut ok = true;
            for &s in &c.chain {
                if let Some(v) = smap.get(&s) {
                    new_chain.extend_from_slice(v);
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok || new_chain.is_empty() { continue; }
            // Adjust terminal segment offsets if the first/last old segment was split by another sample.
            let old_first = c.chain[0];
            let old_last = *c.chain.last().unwrap();
            let mut start_off = c.start_off;
            let mut end_off = c.end_off;
            let mut trim_head = 0usize;
            if let Some(&(os, oe)) = old_segs.get(&old_first) {
                let first_sub = &smap[&old_first];
                if first_sub.len() > 1 {
                    let mut rem = start_off as i64;
                    for (k, &uid) in first_sub.iter().enumerate() {
                        let slen = graph.g[graph.node(uid)].len();
                        if rem < slen || k + 1 == first_sub.len() {
                            trim_head = k;
                            start_off = rem.clamp(0, (slen - 1).max(0)) as u32;
                            break;
                        }
                        rem -= slen;
                    }
                    let _ = (os, oe);
                }
            }
            let mut trim_tail = 0usize;
            if let Some(&(os, oe)) = old_segs.get(&old_last) {
                let last_sub = &smap[&old_last];
                if last_sub.len() > 1 {
                    let mut rem = end_off as i64;
                    for (k, &uid) in last_sub.iter().rev().enumerate() {
                        let slen = graph.g[graph.node(uid)].len();
                        if rem < slen || k + 1 == last_sub.len() {
                            trim_tail = k;
                            end_off = rem.clamp(0, (slen - 1).max(0)) as u32;
                            break;
                        }
                        rem -= slen;
                    }
                    let _ = (os, oe);
                }
            }
            if trim_head + trim_tail < new_chain.len() {
                new_chain = new_chain[trim_head..new_chain.len() - trim_tail].to_vec();
            }
            let mut rc = c.clone();
            rc.chain = new_chain;
            rc.start_off = start_off;
            rc.end_off = end_off;
            remapped_classes.push(rc);
        }
        if !remapped_classes.is_empty() {
            sample_present[si] = true;
            sample_n_reads[si] = l.n_reads;
            sample_classes[si] = remapped_classes;
        }
        // Remap phased junction pairs.
        if let Some(ref pairs) = l.phased_junction_pairs {
            for &(u1, v1, u2, v2, cnt, is_ann) in pairs {
                if let (Some(&nu1), Some(&nv1), Some(&nu2), Some(&nv2)) = (
                    smap.get(&u1).and_then(|v| v.last()),
                    smap.get(&v1).and_then(|v| v.first()),
                    smap.get(&u2).and_then(|v| v.last()),
                    smap.get(&v2).and_then(|v| v.first()),
                ) {
                    let e = pair_map.entry((nu1, nv1, nu2, nv2)).or_insert((0, false));
                    e.0 = e.0.saturating_add(cnt);
                    e.1 |= is_ann;
                }
            }
        }
        // Remap sequence metadata.
        if let Some(ref jm) = l.junction_seq_meta {
            any_jmeta = true;
            for m in jm {
                if let (Some(&nu), Some(&nv)) = (
                    smap.get(&m.from).and_then(|v| v.last()),
                    smap.get(&m.to).and_then(|v| v.first()),
                ) {
                    jmeta_map.entry((nu, nv)).or_insert_with(|| JunctionSeqMeta {
                        from: nu,
                        to: nv,
                        motif: m.motif,
                        nearest_annot_dist: m.nearest_annot_dist,
                        nearest_annot_ratio: m.nearest_annot_ratio,
                    });
                }
            }
        }
        if let Some(ref em) = l.end_seq_meta {
            any_emeta = true;
            for m in em {
                if let Some(&nu) = smap.get(&m.seg).and_then(|v| v.last()) {
                    emeta_map.entry(nu).or_insert_with(|| EndSeqMeta {
                        seg: nu,
                        downstream_a_frac: m.downstream_a_frac,
                        max_a_run: m.max_a_run,
                        pas_logodds: m.pas_logodds,
                        internal_priming_atract: m.internal_priming_atract,
                    });
                }
            }
        }
    }

    // Ensure phased_junction_pairs also covers any sample lacking --seq-meta.
    let is_jxn = |u: SegId, v: SegId| matches!(graph.edge_kind(u, v), Some(EdgeKind::Junction { .. }));
    let mut annotated_paths: Vec<(String, Path)> = ann_map.into_iter().collect();
    annotated_paths.sort_by(|a, b| a.0.cmp(&b.0));
    for (_, ap) in &annotated_paths {
        let jxns: Vec<_> = ap.0.windows(2).filter(|w| is_jxn(w[0], w[1])).map(|w| (w[0], w[1])).collect();
        for pw in jxns.windows(2) {
            pair_map.entry((pw[0].0, pw[0].1, pw[1].0, pw[1].1)).or_insert((0, false)).1 = true;
        }
    }
    if pair_map.is_empty() {
        for sc in &sample_classes {
            for c in sc {
                let jxns: Vec<_> = c.chain.windows(2).filter(|w| is_jxn(w[0], w[1])).map(|w| (w[0], w[1])).collect();
                for pw in jxns.windows(2) {
                    let e = pair_map.entry((pw[0].0, pw[0].1, pw[1].0, pw[1].1)).or_insert((0, false));
                    e.0 = e.0.saturating_add(c.count.round().max(1.0) as u32);
                }
            }
        }
    }
    let mut phased_junction_pairs: Vec<(SegId, SegId, SegId, SegId, u32, bool)> = pair_map
        .into_iter()
        .map(|((u1, v1, u2, v2), (cnt, ann))| (u1, v1, u2, v2, cnt, ann))
        .collect();
    phased_junction_pairs.sort_unstable();

    let junction_seq_meta = if any_jmeta {
        let mut v: Vec<_> = jmeta_map.into_values().collect();
        v.sort_unstable_by_key(|m| (m.from, m.to));
        Some(v)
    } else { None };
    let end_seq_meta = if any_emeta {
        let mut v: Vec<_> = emeta_map.into_values().collect();
        v.sort_unstable_by_key(|m| m.seg);
        Some(v)
    } else { None };
    let annotated_original_exons = if ann_orig_map.is_empty() {
        None
    } else {
        let mut v: Vec<_> = ann_orig_map.into_iter().collect();
        v.sort_by(|a, b| a.0.cmp(&b.0));
        Some(v)
    };

    CohortLocus {
        spec,
        graph: graph.export(),
        sample_classes,
        sample_n_reads,
        annotated_paths,
        annotated_original_exons,
        phased_junction_pairs,
        junction_seq_meta,
        end_seq_meta,
        sample_present,
    }
}

/// Lightweight locus metadata for two-pass streaming cohort grouping.
#[derive(Clone, Debug)]
pub struct CohortLocusStub {
    pub sample_idx: usize,
    pub line_idx: usize,
    pub id: String,
    pub chrom: String,
    pub strand: char,
    pub start: i64,
    pub end: i64,
    pub is_novel: bool,
}

/// Deterministic cohort group plan produced from `CohortLocusStub` metadata alone.
#[derive(Clone, Debug)]
pub struct PlannedCohortGroup {
    pub group_id: usize,
    /// When `Some(nl_idx)`, rename merged locus id to `CNL{nl_idx}_{chrom}_{strand}_{start}_{end}`.
    pub novel_idx: Option<usize>,
    /// Exact `(sample_idx, line_idx)` member list in canonical `group_cohort_loci` order.
    pub members: Vec<(usize, usize)>,
}

/// Plan deterministic cohort locus groups from lightweight per-sample metadata without holding
/// full `BuiltLocus` structs in RAM. Produces the exact same grouping, canonical order, member
/// order, and `CNL` indices as `group_cohort_loci`.
pub fn plan_cohort_groups(stubs: &[CohortLocusStub]) -> Vec<PlannedCohortGroup> {
    let mut by_id: FxHashMap<&str, Vec<(usize, usize)>> = FxHashMap::default();
    let mut novel_by_cs: FxHashMap<(&str, char), Vec<&CohortLocusStub>> = FxHashMap::default();
    for st in stubs {
        if st.is_novel {
            novel_by_cs.entry((st.chrom.as_str(), st.strand)).or_default().push(st);
        } else {
            by_id.entry(st.id.as_str()).or_default().push((st.sample_idx, st.line_idx));
        }
    }
    let mut out = Vec::with_capacity(by_id.len());
    let mut ids: Vec<&str> = by_id.keys().copied().collect();
    ids.sort_unstable();
    for id in ids {
        let members = by_id.remove(id).unwrap();
        let group_id = out.len();
        out.push(PlannedCohortGroup { group_id, novel_idx: None, members });
    }
    let mut cs_keys: Vec<(&str, char)> = novel_by_cs.keys().copied().collect();
    cs_keys.sort_unstable();
    let mut nl_idx = 0usize;
    for key in cs_keys {
        let mut items = novel_by_cs.remove(&key).unwrap();
        items.sort_by_key(|st| (st.start, st.end));
        let mut cur_end = i64::MIN;
        let mut cluster: Vec<(usize, usize)> = Vec::new();
        let mut seen_samples: FxHashSet<usize> = FxHashSet::default();
        for item in items {
            if !cluster.is_empty() && item.start >= cur_end {
                let group_id = out.len();
                out.push(PlannedCohortGroup {
                    group_id,
                    novel_idx: Some(nl_idx),
                    members: std::mem::take(&mut cluster),
                });
                nl_idx += 1;
                seen_samples.clear();
                cur_end = i64::MIN;
            }
            if seen_samples.insert(item.sample_idx) {
                cur_end = cur_end.max(item.end);
                cluster.push((item.sample_idx, item.line_idx));
            }
        }
        if !cluster.is_empty() {
            let group_id = out.len();
            out.push(PlannedCohortGroup {
                group_id,
                novel_idx: Some(nl_idx),
                members: cluster,
            });
            nl_idx += 1;
        }
    }
    out
}

/// Group per-sample built loci across `n_samples` cohorts:
/// - Annotated loci match by exact `spec.id`.
/// - De novo novel loci (`spec.transcripts.is_empty()`) cluster by `(chrom, strand)` span overlap.
pub fn group_cohort_loci(sample_loci: &[Vec<BuiltLocus>]) -> Vec<CohortLocus> {
    let n_samples = sample_loci.len();
    let mut by_id: FxHashMap<&str, Vec<(usize, &BuiltLocus)>> = FxHashMap::default();
    let mut novel_by_cs: FxHashMap<(&str, char), Vec<(usize, &BuiltLocus)>> = FxHashMap::default();
    for (si, loci) in sample_loci.iter().enumerate() {
        for l in loci {
            if l.spec.transcripts.is_empty() {
                novel_by_cs.entry((l.spec.chrom.as_str(), l.spec.strand)).or_default().push((si, l));
            } else {
                by_id.entry(l.spec.id.as_str()).or_default().push((si, l));
            }
        }
    }
    let mut out = Vec::with_capacity(by_id.len());
    let mut ids: Vec<&str> = by_id.keys().copied().collect();
    ids.sort_unstable();
    for id in ids {
        let members = &by_id[id];
        out.push(merge_cohort_locus(n_samples, members));
    }
    // Cluster overlapping de novo novel loci across samples on the same (chrom, strand).
    let mut cs_keys: Vec<(&str, char)> = novel_by_cs.keys().copied().collect();
    cs_keys.sort_unstable();
    let mut nl_idx = 0usize;
    for key in cs_keys {
        let mut items = novel_by_cs.remove(&key).unwrap();
        items.sort_by_key(|&(_, l)| (l.spec.start, l.spec.end));
        let mut cur_end = i64::MIN;
        let mut cluster: Vec<(usize, &BuiltLocus)> = Vec::new();
        let mut seen_samples: FxHashSet<usize> = FxHashSet::default();
        for item in items {
            if !cluster.is_empty() && item.1.spec.start >= cur_end {
                let mut merged = merge_cohort_locus(n_samples, &cluster);
                merged.spec.id = format!("CNL{}_{}_{}_{}_{}", nl_idx, merged.spec.chrom, merged.spec.strand, merged.spec.start, merged.spec.end);
                nl_idx += 1;
                out.push(merged);
                cluster.clear();
                seen_samples.clear();
                cur_end = i64::MIN;
            }
            if seen_samples.insert(item.0) {
                cur_end = cur_end.max(item.1.spec.end);
                cluster.push(item);
            }
        }
        if !cluster.is_empty() {
            let mut merged = merge_cohort_locus(n_samples, &cluster);
            merged.spec.id = format!("CNL{}_{}_{}_{}_{}", nl_idx, merged.spec.chrom, merged.spec.strand, merged.spec.start, merged.spec.end);
            nl_idx += 1;
            out.push(merged);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build_locus, cluster_loci, LocusParams};
    use isobath_reads::io::{AlignedRead, Transcript};

    fn tx(id: &str, strand: char, exons: Vec<(i64, i64)>) -> Transcript {
        Transcript { id: id.into(), gene: "g".into(), chrom: "chr1".into(), strand, exons }
    }
    fn mk_read(blocks: Vec<(i64, i64)>, polya_right: bool) -> AlignedRead {
        AlignedRead {
            chrom_id: 0, blocks, ts: Some('+'), xs: None, is_reverse: false, mapq: 60,
            polya_right, polya_left: false, clip_left: 0, clip_right: 0,
            clip_left_seq: Vec::new(), clip_right_seq: Vec::new(),
            end_left_seq: Vec::new(), end_right_seq: Vec::new(), intron_flanks: Vec::new(),
        }
    }

    #[test]
    fn merge_cohort_k1_preserves_graph_and_classes_identically() {
        let txs = vec![tx("t1", '+', vec![(100, 200), (400, 500)])];
        let loci = cluster_loci(&txs);
        let rs = vec![mk_read(vec![(100, 200), (400, 500)], true); 5];
        let refs: Vec<&AlignedRead> = rs.iter().collect();
        let b = build_locus(&loci[0], &txs, &refs, &LocusParams { seq_meta: true, ..LocusParams::default() }, None);
        let merged = merge_cohort_locus(1, &[(0, &b)]);
        assert_eq!(merged.graph.segments, b.graph.segments);
        assert_eq!(merged.graph.edges, b.graph.edges);
        assert_eq!(merged.sample_classes[0].len(), b.classes.len());
        assert_eq!(merged.sample_classes[0][0].chain, b.classes[0].chain);
        assert_eq!(merged.annotated_paths, b.annotated_paths);
    }

    #[test]
    fn merge_cohort_k2_unifies_disjoint_novel_exons_and_remaps_offsets() {
        let txs = vec![tx("t1", '+', vec![(100, 300), (500, 700)])];
        let loci = cluster_loci(&txs);
        // Sample 0 has a novel 5' start at 200 (splits exon 1 into [100,200) and [200,300)).
        let r0 = [
            mk_read(vec![(100, 300), (500, 700)], true),
            mk_read(vec![(200, 300), (500, 700)], true),
            mk_read(vec![(200, 300), (500, 700)], true),
            mk_read(vec![(200, 300), (500, 700)], true),
        ];
        // Sample 1 has only the full-length annotated transcript + a novel splice junction (300->600).
        let r1 = [
            mk_read(vec![(100, 300), (500, 700)], true),
            mk_read(vec![(100, 300), (600, 700)], true),
            mk_read(vec![(100, 300), (600, 700)], true),
        ];
        let p = LocusParams { end_model_kind: "read-anchored".into(), end_atom_m: 3, seq_meta: true, ..LocusParams::default() };
        let b0 = build_locus(&loci[0], &txs, &r0.iter().collect::<Vec<_>>(), &p, None);
        let b1 = build_locus(&loci[0], &txs, &r1.iter().collect::<Vec<_>>(), &p, None);
        let merged = merge_cohort_locus(2, &[(0, &b0), (1, &b1)]);
        // Unified segments must have 4 intervals: [100,200), [200,300), [500,600), [600,700).
        assert_eq!(merged.graph.segments.len(), 4);
        assert!(merged.sample_present[0] && merged.sample_present[1]);
        let ug = SpliceGraph::from_export(&merged.graph);
        // Annotated path spans all 4 segments [0,1,2,3].
        assert_eq!(merged.annotated_paths[0].1, Path(vec![0, 1, 2, 3]));
        assert!(ug.contains_path(&Path(vec![1, 2, 3])), "sample 0 novel start path valid in union graph");
        assert!(ug.contains_path(&Path(vec![0, 1, 3])), "sample 1 novel splice path valid in union graph");
    }

    #[test]
    fn plan_cohort_groups_matches_group_cohort_loci_identically() {
        let txs = vec![
            tx("t1", '+', vec![(100, 300), (500, 700)]),
            tx("t2", '+', vec![(2000, 2200), (2400, 2600)]),
        ];
        let loci = cluster_loci(&txs);
        let r_a = vec![mk_read(vec![(100, 300), (500, 700)], true); 3];
        let r_b = vec![mk_read(vec![(2000, 2200), (2400, 2600)], true); 3];
        let p = LocusParams::default();
        let b0_a = build_locus(&loci[0], &txs, &r_a.iter().collect::<Vec<_>>(), &p, None);
        let b0_b = build_locus(&loci[1], &txs, &r_b.iter().collect::<Vec<_>>(), &p, None);
        let b1_a = build_locus(&loci[0], &txs, &r_a.iter().collect::<Vec<_>>(), &p, None);

        // Add overlapping & disjoint novel loci across 2 samples + a same-sample overlapping duplicate.
        let nl0 = LocusSpec { id: "NL0".into(), chrom: "chr1".into(), strand: '+', start: 5000, end: 5500, transcripts: vec![] };
        let nl0_dup = LocusSpec { id: "NL1".into(), chrom: "chr1".into(), strand: '+', start: 5200, end: 5600, transcripts: vec![] };
        let nl1 = LocusSpec { id: "NL0".into(), chrom: "chr1".into(), strand: '+', start: 5100, end: 5700, transcripts: vec![] };
        let nl2 = LocusSpec { id: "NL1".into(), chrom: "chr1".into(), strand: '-', start: 8000, end: 8500, transcripts: vec![] };
        let rn = vec![mk_read(vec![(5000, 5200), (5300, 5500)], true); 2];
        let bn0 = build_locus(&nl0, &[], &rn.iter().collect::<Vec<_>>(), &p, None);
        let bn0_dup = build_locus(&nl0_dup, &[], &rn.iter().collect::<Vec<_>>(), &p, None);
        let bn1 = build_locus(&nl1, &[], &rn.iter().collect::<Vec<_>>(), &p, None);
        let bn2 = build_locus(&nl2, &[], &rn.iter().collect::<Vec<_>>(), &p, None);

        let sample_loci = vec![vec![b0_b, bn0, b0_a, bn0_dup], vec![bn2, b1_a, bn1]];
        let expected = group_cohort_loci(&sample_loci);

        let mut stubs = Vec::new();
        for (si, loci) in sample_loci.iter().enumerate() {
            for (li, l) in loci.iter().enumerate() {
                stubs.push(CohortLocusStub {
                    sample_idx: si,
                    line_idx: li,
                    id: l.spec.id.clone(),
                    chrom: l.spec.chrom.clone(),
                    strand: l.spec.strand,
                    start: l.spec.start,
                    end: l.spec.end,
                    is_novel: l.spec.transcripts.is_empty(),
                });
            }
        }
        let plan = plan_cohort_groups(&stubs);
        assert_eq!(plan.len(), expected.len());
        for (g, exp) in plan.iter().zip(expected.iter()) {
            let refs: Vec<(usize, &BuiltLocus)> = g.members.iter().map(|&(si, li)| (si, &sample_loci[si][li])).collect();
            let mut merged = merge_cohort_locus(sample_loci.len(), &refs);
            if let Some(nl_idx) = g.novel_idx {
                merged.spec.id = format!("CNL{}_{}_{}_{}_{}", nl_idx, merged.spec.chrom, merged.spec.strand, merged.spec.start, merged.spec.end);
            }
            assert_eq!(merged.spec.id, exp.spec.id);
            assert_eq!(merged.graph.segments, exp.graph.segments);
            assert_eq!(merged.sample_present, exp.sample_present);
        }
    }
}
