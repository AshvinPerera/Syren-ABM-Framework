//! Reachability queries on a small directed graph.

/// A set of node indices.
pub(crate) struct NodeSet {
    words: Vec<u64>,
}

impl NodeSet {
    /// Whether the set contains `node`.
    #[inline]
    pub(crate) fn contains(&self, node: usize) -> bool {
        self.words[node / 64] >> (node % 64) & 1 != 0
    }
}

/// The direct predecessors of every node, as one row of bits per node.
pub(crate) struct Predecessors {
    words_per_row: usize,
    words: Vec<u64>,
}

impl Predecessors {
    /// A graph of `nodes` nodes without edges.
    pub(crate) fn new(nodes: usize) -> Self {
        let words_per_row = nodes.div_ceil(64);
        Self {
            words_per_row,
            words: vec![0; nodes * words_per_row],
        }
    }

    /// Adds the edge `from -> to`.
    #[inline]
    pub(crate) fn add_edge(&mut self, from: usize, to: usize) {
        self.words[to * self.words_per_row + from / 64] |= 1 << (from % 64);
    }

    /// Whether the edge `from -> to` exists.
    #[inline]
    pub(crate) fn has_edge(&self, from: usize, to: usize) -> bool {
        self.words[to * self.words_per_row + from / 64] >> (from % 64) & 1 != 0
    }

    /// Every node from which a non-empty path leads to `node`.
    ///
    /// Costs one row of words per ancestor. Cycles are allowed.
    pub(crate) fn ancestors(&self, node: usize) -> NodeSet {
        let row = |node: usize| &self.words[node * self.words_per_row..][..self.words_per_row];
        let mut found = vec![0u64; self.words_per_row];
        let mut expanded = vec![0u64; self.words_per_row];
        let mut next = Some(node);
        while let Some(current) = next {
            for (found, predecessors) in found.iter_mut().zip(row(current)) {
                *found |= predecessors;
            }
            next = found
                .iter()
                .zip(&expanded)
                .map(|(found, expanded)| found & !expanded)
                .enumerate()
                .find(|&(_, pending)| pending != 0)
                .map(|(i, pending)| i * 64 + pending.trailing_zeros() as usize);
            if let Some(next) = next {
                expanded[next / 64] |= 1 << (next % 64);
            }
        }
        NodeSet { words: found }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::random::splitmix64;

    fn search(edges: &[(usize, usize)], from: usize, to: usize) -> bool {
        let mut stack = vec![from];
        let mut seen = std::collections::HashSet::new();
        while let Some(node) = stack.pop() {
            for &(_, next) in edges.iter().filter(|e| e.0 == node) {
                if next == to {
                    return true;
                }
                if seen.insert(next) {
                    stack.push(next);
                }
            }
        }
        false
    }

    #[test]
    fn ancestors_match_a_graph_search_on_random_graphs() {
        let mut random = 1u64;
        let mut draw = |below: usize| {
            random = splitmix64(random);
            (random % below as u64) as usize
        };
        for nodes in [1, 2, 7, 64, 65, 130] {
            for density in [1, 2] {
                let mut graph = Predecessors::new(nodes);
                let mut edges = Vec::new();
                for _ in 0..nodes * density {
                    let edge = (draw(nodes), draw(nodes));
                    edges.push(edge);
                    graph.add_edge(edge.0, edge.1);
                }
                for to in 0..nodes {
                    let ancestors = graph.ancestors(to);
                    for from in 0..nodes {
                        assert_eq!(graph.has_edge(from, to), edges.contains(&(from, to)));
                        assert_eq!(
                            ancestors.contains(from),
                            search(&edges, from, to),
                            "{from} -> {to} with {edges:?}"
                        );
                    }
                }
            }
        }
    }
}
