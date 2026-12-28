//! Per-locus segment/splice graph.
//!
//! Nodes are exonic segments in genomic order; edges are either adjacency between consecutive
//! segments or splice junctions (annotated or read-supported). A transcript is a path from an
//! admissible source segment to an admissible sink segment. Chains (read observations) and paths
//! are both plain sequences of segment ids so that "read is compatible with transcript" reduces to
//! "chain is a contiguous subsequence of path".

use petgraph::graph::{DiGraph, NodeIndex};
use petgraph::visit::EdgeRef;
use petgraph::Direction;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

pub type SegId = u32;
pub type JxnEdge = (SegId, SegId);
pub type JxnPair = (JxnEdge, JxnEdge);

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Segment {
    pub id: SegId,
    /// Genomic half-open interval; synthetic loci use arbitrary coordinates.
    pub start: i64,
    pub end: i64,
}

impl Segment {
    pub fn len(&self) -> i64 {
        self.end - self.start
    }

    pub fn is_empty(&self) -> bool {
        self.len() <= 0
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum EdgeKind {
    /// Consecutive segments read through (no intron between them).
    Adjacent,
    /// Splice junction skipping at least one segment.
    Junction { annotated: bool },
}

impl EdgeKind {
    pub fn is_novel_junction(&self) -> bool {
        matches!(self, EdgeKind::Junction { annotated: false })
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct EndInfo {
    pub annotated: bool,
}

/// A transcript path as a sequence of segment ids (strictly increasing).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Path(pub Vec<SegId>);

impl Path {
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn first(&self) -> SegId {
        self.0[0]
    }
    pub fn last(&self) -> SegId {
        *self.0.last().unwrap()
    }
    /// Position of `chain` as a contiguous subsequence, if any.
    pub fn find_chain(&self, chain: &[SegId]) -> Option<usize> {
        find_subslice(&self.0, chain)
    }
    pub fn contains_chain(&self, chain: &[SegId]) -> bool {
        self.find_chain(chain).is_some()
    }
}

/// Index of `needle` inside `hay` as a contiguous subslice. Segment ids inside a path are strictly
/// increasing, so a chain can occur at most once; a plain scan is adequate.
pub fn find_subslice(hay: &[SegId], needle: &[SegId]) -> Option<usize> {
    if needle.is_empty() || needle.len() > hay.len() {
        return None;
    }
    // Because both are strictly increasing, the only candidate start is the position of needle[0].
    let i = hay.iter().position(|&x| x == needle[0])?;
    if i + needle.len() <= hay.len() && hay[i..i + needle.len()] == *needle {
        Some(i)
    } else {
        None
    }
}

#[derive(Clone, Debug)]
pub struct SpliceGraph {
    pub g: DiGraph<Segment, EdgeKind>,
    pub sources: FxHashMap<NodeIndex, EndInfo>,
    pub sinks: FxHashMap<NodeIndex, EndInfo>,
    seg_to_node: FxHashMap<SegId, NodeIndex>,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct PathNovelty {
    pub novel_junctions: u32,
    pub novel_ends: u32,
    /// True when every edge and both ends are annotated (the path may still be a novel
    /// combination of annotated elements).
    pub fully_annotated: bool,
    /// True when the path is identical to an annotated transcript. Set by the caller.
    pub annotated_transcript: bool,
}

impl SpliceGraph {
    /// Segments must be supplied in transcript order with distinct ids.
    pub fn new(segments: Vec<Segment>) -> Self {
        let mut g = DiGraph::new();
        let mut seg_to_node = FxHashMap::default();
        for s in segments {
            let id = s.id;
            let n = g.add_node(s);
            seg_to_node.insert(id, n);
        }
        Self { g, sources: FxHashMap::default(), sinks: FxHashMap::default(), seg_to_node }
    }

    pub fn node(&self, seg: SegId) -> NodeIndex {
        self.seg_to_node[&seg]
    }
    pub fn seg(&self, n: NodeIndex) -> SegId {
        self.g[n].id
    }
    pub fn n_segments(&self) -> usize {
        self.g.node_count()
    }
    pub fn segments(&self) -> impl Iterator<Item = &Segment> {
        self.g.node_weights()
    }

    /// Adds (or upgrades) an edge. An existing edge keeps `annotated = true` if either call said so.
    pub fn add_edge(&mut self, from: SegId, to: SegId, kind: EdgeKind) {
        assert!(from < to, "edges must go forward in genomic order ({from} -> {to})");
        let (a, b) = (self.node(from), self.node(to));
        if let Some(e) = self.g.find_edge(a, b) {
            let cur = self.g[e];
            let merged = match (cur, kind) {
                (EdgeKind::Adjacent, _) | (_, EdgeKind::Adjacent) => EdgeKind::Adjacent,
                (EdgeKind::Junction { annotated: x }, EdgeKind::Junction { annotated: y }) => {
                    EdgeKind::Junction { annotated: x || y }
                }
            };
            self.g[e] = merged;
        } else {
            self.g.add_edge(a, b, kind);
        }
    }

    pub fn edge_kind(&self, from: SegId, to: SegId) -> Option<EdgeKind> {
        let e = self.g.find_edge(self.node(from), self.node(to))?;
        Some(self.g[e])
    }

    pub fn adjacent_prev(&self, seg: SegId) -> Option<SegId> {
        self.g.edges_directed(self.node(seg), Direction::Incoming)
            .find(|e| matches!(e.weight(), EdgeKind::Adjacent))
            .map(|e| self.seg(e.source()))
    }

    pub fn adjacent_next(&self, seg: SegId) -> Option<SegId> {
        self.g.edges_directed(self.node(seg), Direction::Outgoing)
            .find(|e| matches!(e.weight(), EdgeKind::Adjacent))
            .map(|e| self.seg(e.target()))
    }

    pub fn add_source(&mut self, seg: SegId, annotated: bool) {
        let n = self.node(seg);
        let e = self.sources.entry(n).or_insert(EndInfo { annotated });
        e.annotated |= annotated;
    }
    pub fn add_sink(&mut self, seg: SegId, annotated: bool) {
        let n = self.node(seg);
        let e = self.sinks.entry(n).or_insert(EndInfo { annotated });
        e.annotated |= annotated;
    }
    pub fn is_source(&self, seg: SegId) -> bool {
        self.sources.contains_key(&self.node(seg))
    }
    pub fn is_sink(&self, seg: SegId) -> bool {
        self.sinks.contains_key(&self.node(seg))
    }

    /// Whether two segments touch in genomic coordinates, on either strand.
    /// Consecutive segment IDs may flank an intron after uncovered intervals are removed.
    pub fn contiguous(&self, from: SegId, to: SegId) -> bool {
        let a = &self.g[self.node(from)];
        let b = &self.g[self.node(to)];
        a.end == b.start || b.end == a.start
    }

    /// Adds each pair as a genomic adjacency or splice junction and registers its ends.
    pub fn add_transcript(&mut self, path: &Path, annotated: bool) {
        for w in path.0.windows(2) {
            let kind = if self.contiguous(w[0], w[1]) { EdgeKind::Adjacent } else { EdgeKind::Junction { annotated } };
            self.add_edge(w[0], w[1], kind);
        }
        self.add_source(path.first(), annotated);
        self.add_sink(path.last(), annotated);
    }

    /// Whether `path` is a valid source-to-sink walk in this graph.
    pub fn contains_path(&self, path: &Path) -> bool {
        if path.is_empty() || !self.is_source(path.first()) || !self.is_sink(path.last()) {
            return false;
        }
        path.0.windows(2).all(|w| self.edge_kind(w[0], w[1]).is_some())
    }

    pub fn path_novelty(&self, path: &Path) -> PathNovelty {
        let mut nj = 0;
        for w in path.0.windows(2) {
            if let Some(k) = self.edge_kind(w[0], w[1]) {
                if k.is_novel_junction() {
                    nj += 1;
                }
            }
        }
        let mut ne = 0;
        if !self.sources.get(&self.node(path.first())).map(|e| e.annotated).unwrap_or(false) {
            ne += 1;
        }
        if !self.sinks.get(&self.node(path.last())).map(|e| e.annotated).unwrap_or(false) {
            ne += 1;
        }
        PathNovelty { novel_junctions: nj, novel_ends: ne, fully_annotated: nj == 0 && ne == 0, annotated_transcript: false }
    }

    /// Nodes in genomic (= topological) order.
    fn topo(&self) -> Vec<NodeIndex> {
        // Node insertion order is genomic order and edges only go forward, so this is a valid
        // topological order without running a sort.
        self.g.node_indices().collect()
    }

    /// Number of source-to-sink paths, computed by DP without enumeration (f64 to allow overflow).
    pub fn count_paths(&self) -> f64 {
        let order = self.topo();
        let mut cnt: Vec<f64> = vec![0.0; self.g.node_count()];
        for &n in order.iter().rev() {
            let mut c = if self.sinks.contains_key(&n) { 1.0 } else { 0.0 };
            for e in self.g.edges_directed(n, Direction::Outgoing) {
                c += cnt[e.target().index()];
            }
            cnt[n.index()] = c;
        }
        self.sources.keys().map(|s| cnt[s.index()]).sum()
    }

    /// All source-to-sink paths, or `None` when more than `cap` would be produced.
    pub fn enumerate_paths(&self, cap: usize) -> Option<Vec<Path>> {
        if self.count_paths() > cap as f64 {
            return None;
        }
        let mut out = Vec::new();
        let mut stack: Vec<SegId> = Vec::new();
        let mut sources: Vec<NodeIndex> = self.sources.keys().copied().collect();
        sources.sort();
        for s in sources {
            self.dfs(s, &mut stack, &mut out);
        }
        out.sort();
        Some(out)
    }

    fn dfs(&self, n: NodeIndex, stack: &mut Vec<SegId>, out: &mut Vec<Path>) {
        stack.push(self.seg(n));
        if self.sinks.contains_key(&n) {
            out.push(Path(stack.clone()));
        }
        let mut next: Vec<NodeIndex> = self.g.neighbors_directed(n, Direction::Outgoing).collect();
        next.sort();
        for m in next {
            self.dfs(m, stack, out);
        }
        stack.pop();
    }

    /// Whether `path` satisfies the consecutive-junction phasing constraint `allowed`.
    /// 0-intron and 1-intron paths have no consecutive junction pairs and are always valid.
    pub fn is_path_phased(&self, path: &Path, allowed: &FxHashSet<JxnPair>) -> bool {
        let mut prev: Option<JxnEdge> = None;
        for w in path.0.windows(2) {
            if matches!(self.edge_kind(w[0], w[1]), Some(EdgeKind::Junction { .. })) {
                let cur = (w[0], w[1]);
                if let Some(p) = prev {
                    if !allowed.contains(&(p, cur)) {
                        return false;
                    }
                }
                prev = Some(cur);
            }
        }
        true
    }

    /// Number of pairwise-phased source-to-sink paths, computed by exact DP over `(node, last_jxn)`.
    pub fn count_paths_phased(&self, allowed: &FxHashSet<JxnPair>) -> f64 {
        let order = self.topo();
        let n = self.g.node_count();
        let mut dp: Vec<FxHashMap<Option<JxnEdge>, f64>> = vec![FxHashMap::default(); n];
        for &s in self.sources.keys() {
            *dp[s.index()].entry(None).or_insert(0.0) += 1.0;
        }
        let mut total = 0.0;
        for &v in &order {
            let states = std::mem::take(&mut dp[v.index()]);
            if states.is_empty() {
                continue;
            }
            let u_seg = self.seg(v);
            if self.sinks.contains_key(&v) {
                for &c in states.values() {
                    total += c;
                }
            }
            for e in self.g.edges_directed(v, Direction::Outgoing) {
                let to = e.target();
                let to_seg = self.seg(to);
                let is_jxn = matches!(e.weight(), EdgeKind::Junction { .. });
                for (&prev, &cnt) in &states {
                    let next_prev = if is_jxn {
                        let cur = (u_seg, to_seg);
                        if let Some(p) = prev {
                            if !allowed.contains(&(p, cur)) {
                                continue;
                            }
                        }
                        Some(cur)
                    } else {
                        prev
                    };
                    *dp[to.index()].entry(next_prev).or_insert(0.0) += cnt;
                }
            }
        }
        total
    }

    /// All pairwise-phased source-to-sink paths, or `None` when more than `cap` would be produced.
    pub fn enumerate_paths_phased(
        &self,
        cap: usize,
        allowed: &FxHashSet<JxnPair>,
    ) -> Option<Vec<Path>> {
        if self.count_paths_phased(allowed) > cap as f64 {
            return None;
        }
        let mut out = Vec::new();
        let mut stack: Vec<SegId> = Vec::new();
        let mut sources: Vec<NodeIndex> = self.sources.keys().copied().collect();
        sources.sort();
        for s in sources {
            self.dfs_phased(s, None, allowed, &mut stack, &mut out);
        }
        out.sort();
        Some(out)
    }

    fn dfs_phased(
        &self,
        n: NodeIndex,
        prev_jxn: Option<JxnEdge>,
        allowed: &FxHashSet<JxnPair>,
        stack: &mut Vec<SegId>,
        out: &mut Vec<Path>,
    ) {
        let u = self.seg(n);
        stack.push(u);
        if self.sinks.contains_key(&n) {
            out.push(Path(stack.clone()));
        }
        let mut next: Vec<(NodeIndex, bool)> = self
            .g
            .edges_directed(n, Direction::Outgoing)
            .map(|e| (e.target(), matches!(e.weight(), EdgeKind::Junction { .. })))
            .collect();
        next.sort_unstable_by_key(|&(m, _)| m);
        for (m, is_jxn) in next {
            let next_prev = if is_jxn {
                let cur = (u, self.seg(m));
                if let Some(p) = prev_jxn {
                    if !allowed.contains(&(p, cur)) {
                        continue;
                    }
                }
                Some(cur)
            } else {
                prev_jxn
            };
            self.dfs_phased(m, next_prev, allowed, stack, out);
        }
        stack.pop();
    }

    /// Segments reachable from a source and co-reachable to a sink (the "live" part of the graph).
    pub fn live_segments(&self) -> FxHashSet<SegId> {
        let order = self.topo();
        let n = self.g.node_count();
        let mut fwd = vec![false; n];
        for &v in &order {
            if self.sources.contains_key(&v) {
                fwd[v.index()] = true;
            }
            if fwd[v.index()] {
                for e in self.g.edges_directed(v, Direction::Outgoing) {
                    fwd[e.target().index()] = true;
                }
            }
        }
        let mut bwd = vec![false; n];
        for &v in order.iter().rev() {
            if self.sinks.contains_key(&v) {
                bwd[v.index()] = true;
            }
            if bwd[v.index()] {
                for e in self.g.edges_directed(v, Direction::Incoming) {
                    bwd[e.source().index()] = true;
                }
            }
        }
        order.into_iter().filter(|v| fwd[v.index()] && bwd[v.index()]).map(|v| self.seg(v)).collect()
    }
}

/// Serializable form of a graph.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GraphExport {
    pub segments: Vec<Segment>,
    pub edges: Vec<(SegId, SegId, EdgeKind)>,
    pub sources: Vec<(SegId, bool)>,
    pub sinks: Vec<(SegId, bool)>,
}

impl SpliceGraph {
    pub fn export(&self) -> GraphExport {
        let mut edges: Vec<(SegId, SegId, EdgeKind)> =
            self.g.edge_references().map(|e| (self.seg(e.source()), self.seg(e.target()), *e.weight())).collect();
        edges.sort_by_key(|e| (e.0, e.1));
        let mut sources: Vec<(SegId, bool)> = self.sources.iter().map(|(n, i)| (self.seg(*n), i.annotated)).collect();
        sources.sort();
        let mut sinks: Vec<(SegId, bool)> = self.sinks.iter().map(|(n, i)| (self.seg(*n), i.annotated)).collect();
        sinks.sort();
        GraphExport { segments: self.segments().cloned().collect(), edges, sources, sinks }
    }

    pub fn from_export(e: &GraphExport) -> Self {
        let mut g = SpliceGraph::new(e.segments.clone());
        for (a, b, k) in &e.edges {
            g.add_edge(*a, *b, *k);
        }
        for (s, a) in &e.sources {
            g.add_source(*s, *a);
        }
        for (s, a) in &e.sinks {
            g.add_sink(*s, *a);
        }
        g
    }
}

/// Convenience: a linear locus with `n` segments of length `seg_len`.
pub fn linear_segments(n: usize, seg_len: i64) -> Vec<Segment> {
    (0..n)
        .map(|i| Segment { id: i as SegId, start: i as i64 * (seg_len + 1000), end: i as i64 * (seg_len + 1000) + seg_len })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn abcdef() -> SpliceGraph {
        let mut g = SpliceGraph::new(linear_segments(6, 100));
        g.add_transcript(&Path(vec![0, 1, 2, 3, 4, 5]), true);
        g
    }

    #[test]
    fn subslice_finds_contiguous_chain_only() {
        assert_eq!(find_subslice(&[0, 1, 2, 3], &[1, 2]), Some(1));
        assert_eq!(find_subslice(&[0, 1, 2, 3], &[1, 3]), None);
        assert_eq!(find_subslice(&[0, 2, 3], &[0, 2, 3]), Some(0));
        assert_eq!(find_subslice(&[0, 2, 3], &[]), None);
    }

    #[test]
    fn single_transcript_counts_one_path() {
        let g = abcdef();
        assert_eq!(g.count_paths(), 1.0);
        let ps = g.enumerate_paths(10).unwrap();
        assert_eq!(ps, vec![Path(vec![0, 1, 2, 3, 4, 5])]);
        assert!(g.path_novelty(&ps[0]).fully_annotated);
    }

    #[test]
    fn genomic_gaps_are_junctions_even_with_consecutive_ids_on_either_strand() {
        for coordinates in [vec![(100, 200), (300, 400), (400, 450)], vec![(400, 450), (300, 400), (100, 200)]] {
            let segments = coordinates.iter().enumerate().map(|(i, &(start, end))| Segment { id: i as u32, start, end }).collect();
            let mut g = SpliceGraph::new(segments);
            g.add_transcript(&Path(vec![0, 1, 2]), false);
            assert_eq!(g.path_novelty(&Path(vec![0, 1, 2])).novel_junctions, 1);
            for i in 0..2 {
                let expected = if g.contiguous(i, i + 1) { EdgeKind::Adjacent } else { EdgeKind::Junction { annotated: false } };
                assert_eq!(g.edge_kind(i, i + 1), Some(expected));
            }
        }
    }

    #[test]
    fn adding_read_ends_grows_path_space() {
        let mut g = abcdef();
        // Every internal segment becomes an admissible start and end: the classic "all read ends" mode.
        for s in 0..6 {
            g.add_source(s, false);
            g.add_sink(s, false);
        }
        // Paths are all intervals [i..j]: 6*7/2 = 21.
        assert_eq!(g.count_paths(), 21.0);
        assert_eq!(g.enumerate_paths(100).unwrap().len(), 21);
        assert!(g.enumerate_paths(5).is_none());
        let nov = g.path_novelty(&Path(vec![1, 2, 3]));
        assert_eq!(nov.novel_ends, 2);
        assert_eq!(nov.novel_junctions, 0);
    }

    #[test]
    fn skipping_junction_is_novel_unless_annotated() {
        let mut g = abcdef();
        g.add_edge(1, 3, EdgeKind::Junction { annotated: false });
        assert_eq!(g.count_paths(), 2.0);
        let p = Path(vec![0, 1, 3, 4, 5]);
        assert!(g.contains_path(&p));
        assert_eq!(g.path_novelty(&p).novel_junctions, 1);
        g.add_edge(1, 3, EdgeKind::Junction { annotated: true });
        assert_eq!(g.path_novelty(&p).novel_junctions, 0);
    }

    #[test]
    fn live_segments_excludes_dead_ends() {
        let mut g = SpliceGraph::new(linear_segments(4, 100));
        g.add_transcript(&Path(vec![0, 1, 3]), true);
        // Segment 2 has no edges at all.
        let live = g.live_segments();
        assert!(live.contains(&0) && live.contains(&1) && live.contains(&3));
        assert!(!live.contains(&2));
    }

    #[test]
    fn phased_enumeration_eliminates_chimeric_junction_recombinations() {
        // Two alternative 3-exon isoforms sharing middle exon 2:
        //   Isoform A: 0 -> 2 -> 4  (junctions (0,2), (2,4))
        //   Isoform B: 1 -> 2 -> 5  (junctions (1,2), (2,5))
        // Unphased graph admits 4 paths (including chimeric 0->2->5 and 1->2->4).
        let mut g = SpliceGraph::new(vec![
            Segment { id: 0, start: 0, end: 100 },
            Segment { id: 1, start: 200, end: 300 },
            Segment { id: 2, start: 500, end: 600 },
            Segment { id: 3, start: 600, end: 700 }, // adjacent to 2!
            Segment { id: 4, start: 900, end: 1000 },
            Segment { id: 5, start: 1200, end: 1300 },
        ]);
        g.add_transcript(&Path(vec![0, 2, 3, 4]), true);
        g.add_transcript(&Path(vec![1, 2, 3, 5]), true);
        assert_eq!(g.count_paths(), 4.0);
        assert_eq!(g.enumerate_paths(100).unwrap().len(), 4);

        let mut allowed = FxHashSet::default();
        allowed.insert(((0, 2), (3, 4)));
        allowed.insert(((1, 2), (3, 5)));
        assert_eq!(g.count_paths_phased(&allowed), 2.0);
        let phased = g.enumerate_paths_phased(100, &allowed).unwrap();
        assert_eq!(phased, vec![Path(vec![0, 2, 3, 4]), Path(vec![1, 2, 3, 5])]);
        assert!(g.is_path_phased(&Path(vec![0, 2, 3, 4]), &allowed));
        assert!(!g.is_path_phased(&Path(vec![0, 2, 3, 5]), &allowed));
    }
}
