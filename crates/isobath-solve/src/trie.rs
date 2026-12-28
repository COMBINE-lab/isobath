//! Aho-Corasick automaton over read-class chains (sequences of segment ids).
//!
//! A read class is compatible with a transcript path iff its chain occurs as a contiguous
//! sub-array of the path. Walking a path through this automaton one segment at a time, the
//! state after segment `v` identifies every chain that ends at `v` (the "output set" of the
//! state), which is what the pricing DP needs to book completed classes along the path without
//! enumerating paths. Symbols are `u32` segment ids, so the byte-oriented crates (`aho-corasick`,
//! `daachorse`) do not apply (see `docs/crate_manifest.md`).

use rustc_hash::FxHashMap;
use isobath_graph::SegId;

pub const NONE: u32 = u32::MAX;

#[derive(Clone, Debug)]
pub struct ChainTrie {
    /// Sorted (symbol, child) per node.
    child: Vec<Vec<(u32, u32)>>,
    /// Depth of each node = length of its string.
    pub depth: Vec<u32>,
    /// Failure link (longest proper suffix of the node's string that is a trie node); root → root.
    pub fail: Vec<u32>,
    /// Dictionary link: nearest proper suffix that is the end of a chain, or NONE.
    pub dict: Vec<u32>,
    /// Chain id ending exactly at this node (the first one given, for duplicates), or NONE.
    pub term: Vec<u32>,
    /// Last symbol of the node's string (NONE at the root).
    pub last_sym: Vec<u32>,
    /// Node at which each input chain ends (duplicates share a node).
    pub chain_node: Vec<u32>,
}

impl ChainTrie {
    /// Builds the automaton. Empty chains are not allowed.
    pub fn build(chains: &[&[SegId]]) -> Self {
        let mut child: Vec<Vec<(u32, u32)>> = vec![Vec::new()];
        let mut depth: Vec<u32> = vec![0];
        let mut term: Vec<u32> = vec![NONE];
        let mut last_sym: Vec<u32> = vec![NONE];
        let mut chain_node = Vec::with_capacity(chains.len());
        for (id, ch) in chains.iter().enumerate() {
            assert!(!ch.is_empty(), "empty chain");
            let mut q = 0u32;
            for &s in ch.iter() {
                let next = match child[q as usize].binary_search_by_key(&s, |e| e.0) {
                    Ok(k) => child[q as usize][k].1,
                    Err(k) => {
                        let n = child.len() as u32;
                        child.push(Vec::new());
                        depth.push(depth[q as usize] + 1);
                        term.push(NONE);
                        last_sym.push(s);
                        child[q as usize].insert(k, (s, n));
                        n
                    }
                };
                q = next;
            }
            if term[q as usize] == NONE {
                term[q as usize] = id as u32;
            }
            chain_node.push(q);
        }
        let n = child.len();
        let mut fail = vec![0u32; n];
        let mut dict = vec![NONE; n];
        // BFS for failure links.
        let mut order: Vec<u32> = Vec::with_capacity(n);
        let mut queue = std::collections::VecDeque::new();
        for &(_, c) in &child[0] {
            fail[c as usize] = 0;
            queue.push_back(c);
        }
        while let Some(q) = queue.pop_front() {
            order.push(q);
            let f = fail[q as usize];
            dict[q as usize] = if term[f as usize] != NONE { f } else { dict[f as usize] };
            for &(s, c) in &child[q as usize] {
                // Follow failure links of q until a node with an s-child (or the root).
                let mut r = f;
                let target = loop {
                    if let Ok(k) = child[r as usize].binary_search_by_key(&s, |e| e.0) {
                        let t = child[r as usize][k].1;
                        if t != c {
                            break t;
                        }
                    }
                    if r == 0 {
                        break 0;
                    }
                    r = fail[r as usize];
                };
                fail[c as usize] = target;
                queue.push_back(c);
            }
        }
        Self { child, depth, fail, dict, term, last_sym, chain_node }
    }

    pub fn len(&self) -> usize {
        self.child.len()
    }
    pub fn is_empty(&self) -> bool {
        self.child.len() <= 1
    }

    /// Direct child on symbol `s`, if any.
    #[inline]
    pub fn child(&self, q: u32, s: SegId) -> Option<u32> {
        self.child[q as usize].binary_search_by_key(&s, |e| e.0).ok().map(|k| self.child[q as usize][k].1)
    }

    /// Automaton transition: longest suffix of string(q)·s that is a trie node.
    pub fn goto(&self, mut q: u32, s: SegId) -> u32 {
        loop {
            if let Some(c) = self.child(q, s) {
                return c;
            }
            if q == 0 {
                return 0;
            }
            q = self.fail[q as usize];
        }
    }

    /// Chain ids whose string is a suffix of string(q): the output set of state q.
    pub fn outputs(&self, q: u32) -> Outputs<'_> {
        let start = if self.term[q as usize] != NONE { q } else { self.dict[q as usize] };
        Outputs { trie: self, node: start }
    }

    /// Whether the string of `q` equals the whole input consumed so far can only be known by the
    /// caller (β flag); `depth` supports that check: β' = β ∧ depth(q') = depth(q) + 1.
    pub fn is_root(q: u32) -> bool {
        q == 0
    }

    /// Dense goto table restricted to the successor symbols each node can be followed by:
    /// `table[q][k]` = goto(q, succ[k]) where `succ` lists, for the last symbol of q (or every
    /// symbol at the root), the allowed next symbols. `successors(sym)` gives that list.
    pub fn goto_table(&self, n_symbols: usize, successors: &dyn Fn(u32) -> Vec<u32>) -> GotoTable {
        let mut offsets = Vec::with_capacity(self.len() + 1);
        let mut targets = Vec::new();
        let mut symbols = Vec::new();
        offsets.push(0u32);
        for q in 0..self.len() as u32 {
            let succ: Vec<u32> = if q == 0 { (0..n_symbols as u32).collect() } else { successors(self.last_sym[q as usize]) };
            for s in succ {
                symbols.push(s);
                targets.push(self.goto(q, s));
            }
            offsets.push(targets.len() as u32);
        }
        GotoTable { offsets, symbols, targets }
    }
}

/// Iterator over the output set of a state.
pub struct Outputs<'a> {
    trie: &'a ChainTrie,
    node: u32,
}

impl Iterator for Outputs<'_> {
    type Item = u32;
    fn next(&mut self) -> Option<u32> {
        if self.node == NONE {
            return None;
        }
        let id = self.trie.term[self.node as usize];
        self.node = self.trie.dict[self.node as usize];
        Some(id)
    }
}

/// Precomputed transitions per (state, allowed successor symbol).
#[derive(Clone, Debug)]
pub struct GotoTable {
    offsets: Vec<u32>,
    symbols: Vec<u32>,
    targets: Vec<u32>,
}

impl GotoTable {
    /// Transitions available from `q` as (symbol, next state) pairs.
    pub fn row(&self, q: u32) -> impl Iterator<Item = (u32, u32)> + '_ {
        let (a, b) = (self.offsets[q as usize] as usize, self.offsets[q as usize + 1] as usize);
        self.symbols[a..b].iter().copied().zip(self.targets[a..b].iter().copied())
    }
    /// Transition on a specific symbol (linear scan of the row; rows are short).
    pub fn get(&self, q: u32, s: u32) -> Option<u32> {
        self.row(q).find(|(sym, _)| *sym == s).map(|(_, t)| t)
    }
    pub fn n_entries(&self) -> usize {
        self.targets.len()
    }
}

/// Groups identical chains: returns (distinct chains in first-seen order, chain index per input).
pub fn dedup_chains<'a>(chains: &[&'a [SegId]]) -> (Vec<&'a [SegId]>, Vec<usize>) {
    let mut idx: FxHashMap<&[SegId], usize> = FxHashMap::default();
    let mut distinct = Vec::new();
    let mut map = Vec::with_capacity(chains.len());
    for &c in chains {
        let k = *idx.entry(c).or_insert_with(|| {
            distinct.push(c);
            distinct.len() - 1
        });
        map.push(k);
    }
    (distinct, map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use isobath_graph::find_subslice;

    /// Naive reference: chain ids ending exactly at position `end` (inclusive) of `path`.
    fn naive_ending_at(chains: &[&[SegId]], path: &[SegId], end: usize) -> Vec<u32> {
        let mut v = Vec::new();
        for (id, ch) in chains.iter().enumerate() {
            if ch.len() <= end + 1 && path[end + 1 - ch.len()..=end] == **ch {
                v.push(id as u32);
            }
        }
        v
    }

    fn walk(trie: &ChainTrie, path: &[SegId]) -> Vec<Vec<u32>> {
        let mut q = 0;
        let mut out = Vec::new();
        for &s in path {
            q = trie.goto(q, s);
            let mut o: Vec<u32> = trie.outputs(q).collect();
            o.sort();
            out.push(o);
        }
        out
    }

    #[test]
    fn small_example() {
        let chains: Vec<&[SegId]> = vec![&[1, 2, 3], &[2, 3], &[3, 5], &[0, 1, 2, 3, 4]];
        let trie = ChainTrie::build(&chains);
        let path = [0u32, 1, 2, 3, 4, 5];
        let outs = walk(&trie, &path);
        assert_eq!(outs[3], vec![0, 1]);
        assert_eq!(outs[4], vec![3]);
        assert!(outs[5].is_empty());
        let path2 = [2u32, 3, 5];
        let outs2 = walk(&trie, &path2);
        assert_eq!(outs2[1], vec![1]);
        assert_eq!(outs2[2], vec![2]);
        assert_eq!(trie.chain_node.len(), 4);
        // Duplicate chains share the node.
        let chains2: Vec<&[SegId]> = vec![&[1, 2], &[1, 2]];
        let t2 = ChainTrie::build(&chains2);
        assert_eq!(t2.chain_node[0], t2.chain_node[1]);
        assert_eq!(t2.term[t2.chain_node[0] as usize], 0);
    }

    proptest! {
        #[test]
        fn outputs_match_naive_matching(
            chains in prop::collection::vec(prop::collection::btree_set(0u32..12, 1..5), 1..12),
            path in prop::collection::btree_set(0u32..12, 1..12),
        ) {
            // Chains and paths are strictly increasing sequences (as in the segment DAG).
            let chains: Vec<Vec<SegId>> = chains.into_iter().map(|s| s.into_iter().collect()).collect();
            let refs: Vec<&[SegId]> = chains.iter().map(|c| c.as_slice()).collect();
            let path: Vec<SegId> = path.into_iter().collect();
            let trie = ChainTrie::build(&refs);
            let outs = walk(&trie, &path);
            for (end, out_end) in outs.iter().enumerate().take(path.len()) {
                let mut expect: Vec<u32> = naive_ending_at(&refs, &path, end);
                // Duplicate chains: the automaton reports the first id of each distinct chain.
                expect.retain(|&id| trie.term[trie.chain_node[id as usize] as usize] == id);
                expect.sort();
                prop_assert_eq!(out_end, &expect, "end {} path {:?}", end, path);
            }
            // Containment agrees with find_subslice.
            for (id, c) in refs.iter().enumerate() {
                let contained = find_subslice(&path, c).is_some();
                let canonical = trie.term[trie.chain_node[id] as usize];
                let seen = outs.iter().any(|o| o.contains(&canonical));
                prop_assert_eq!(contained, seen);
            }
        }

        #[test]
        fn goto_table_agrees_with_goto(
            chains in prop::collection::vec(prop::collection::btree_set(0u32..10, 1..4), 1..8),
        ) {
            let chains: Vec<Vec<SegId>> = chains.into_iter().map(|s| s.into_iter().collect()).collect();
            let refs: Vec<&[SegId]> = chains.iter().map(|c| c.as_slice()).collect();
            let trie = ChainTrie::build(&refs);
            // Successors: all larger symbols (a complete DAG on increasing ids).
            let succ = |s: u32| -> Vec<u32> { (s + 1..10).collect() };
            let table = trie.goto_table(10, &succ);
            for q in 0..trie.len() as u32 {
                for (s, t) in table.row(q) {
                    prop_assert_eq!(t, trie.goto(q, s));
                }
            }
        }
    }
}
