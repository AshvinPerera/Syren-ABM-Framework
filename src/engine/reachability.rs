//! Reachability of a directed graph that grows one edge at a time.

/// A square bit matrix with one row of bits per node.
struct BitMatrix {
    words_per_row: usize,
    words: Vec<u64>,
}

impl BitMatrix {
    fn new(nodes: usize) -> Self {
        let words_per_row = nodes.div_ceil(64);
        Self {
            words_per_row,
            words: vec![0; nodes * words_per_row],
        }
    }

    fn get(&self, row: usize, column: usize) -> bool {
        self.words[row * self.words_per_row + column / 64] >> (column % 64) & 1 != 0
    }

    fn set(&mut self, row: usize, column: usize) {
        self.words[row * self.words_per_row + column / 64] |= 1 << (column % 64);
    }

    fn row(&self, row: usize) -> &[u64] {
        &self.words[row * self.words_per_row..][..self.words_per_row]
    }

    fn or_row(&mut self, row: usize, bits: &[u64]) {
        let words = &mut self.words[row * self.words_per_row..][..self.words_per_row];
        for (word, bits) in words.iter_mut().zip(bits) {
            *word |= bits;
        }
    }
}

/// Indices of the set bits of `bits`.
fn set_bits(bits: &[u64]) -> impl Iterator<Item = usize> + '_ {
    bits.iter().enumerate().flat_map(|(i, &word)| {
        std::iter::successors(Some(word), |&w| Some(w & w.wrapping_sub(1)))
            .take_while(|&w| w != 0)
            .map(move |w| i * 64 + w.trailing_zeros() as usize)
    })
}

/// Transitive closure of a directed graph, kept up to date as edges are
/// added.
///
/// A query is one bit test. Adding an edge between nodes that are already
/// connected is free; otherwise it costs a row update for each newly connected
/// ancestor and descendant. Cycles are allowed.
pub(crate) struct Reachability {
    /// Bit `b` of row `a`: a non-empty path leads from `a` to `b`.
    descendants: BitMatrix,
    /// The transpose of `descendants`.
    ancestors: BitMatrix,
}

impl Reachability {
    /// A graph of `nodes` nodes without edges.
    pub(crate) fn new(nodes: usize) -> Self {
        Self {
            descendants: BitMatrix::new(nodes),
            ancestors: BitMatrix::new(nodes),
        }
    }

    /// Whether a non-empty path leads from `from` to `to`.
    #[inline]
    pub(crate) fn reaches(&self, from: usize, to: usize) -> bool {
        self.descendants.get(from, to)
    }

    /// Adds the edge `from -> to`.
    pub(crate) fn add_edge(&mut self, from: usize, to: usize) {
        if self.reaches(from, to) {
            return;
        }
        // Everything that reaches `from` now reaches `to` and beyond.
        let mut sources = self.ancestors.row(from).to_vec();
        sources[from / 64] |= 1 << (from % 64);
        let mut targets = self.descendants.row(to).to_vec();
        targets[to / 64] |= 1 << (to % 64);

        for source in set_bits(&sources).filter(|&s| !self.descendants.get(s, to)) {
            self.descendants.or_row(source, &targets);
        }
        for target in set_bits(&targets).filter(|&t| !self.ancestors.get(t, from)) {
            self.ancestors.or_row(target, &sources);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::random::splitmix64;

    fn searched(edges: &[(usize, usize)], from: usize, to: usize) -> bool {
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
    fn matches_a_graph_search_on_random_graphs() {
        let mut random = 1u64;
        let mut draw = |below: usize| {
            random = splitmix64(random);
            (random % below as u64) as usize
        };
        for nodes in [1, 2, 7, 64, 65, 130] {
            let mut graph = Reachability::new(nodes);
            let mut edges = Vec::new();
            for _ in 0..nodes {
                let edge = (draw(nodes), draw(nodes));
                edges.push(edge);
                graph.add_edge(edge.0, edge.1);
                if nodes < 64 || edges.len() % 32 == 0 {
                    for from in 0..nodes {
                        for to in 0..nodes {
                            assert_eq!(
                                graph.reaches(from, to),
                                searched(&edges, from, to),
                                "{from} -> {to} with {edges:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}
