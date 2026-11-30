//! In-memory `petgraph` relationship traversal backed by durable `SQLite` edges.

use std::collections::{HashMap, HashSet, VecDeque};

use clara_core::temporal::RecordId;
use petgraph::stable_graph::{NodeIndex, StableDiGraph};
use petgraph::Direction;

use crate::types::EdgeKind;

/// In-memory directed graph synchronized with `SQLite` `memory_edges`.
#[derive(Debug, Default)]
pub struct MemoryGraph {
    graph: StableDiGraph<RecordId, EdgeKind>,
    nodes: HashMap<RecordId, NodeIndex>,
}

impl MemoryGraph {
    /// Create an empty graph.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Ensure a node exists for `id`.
    pub fn ensure_node(&mut self, id: RecordId) -> NodeIndex {
        if let Some(&idx) = self.nodes.get(&id) {
            return idx;
        }
        let idx = self.graph.add_node(id);
        self.nodes.insert(id, idx);
        idx
    }

    /// Add a directed edge `from -> to` of `kind`.
    pub fn add_edge(&mut self, from: RecordId, to: RecordId, kind: EdgeKind) {
        let a = self.ensure_node(from);
        let b = self.ensure_node(to);
        if !self
            .graph
            .edges_connecting(a, b)
            .any(|e| *e.weight() == kind)
        {
            self.graph.add_edge(a, b, kind);
        }
    }

    /// Remove a node and all incident edges.
    pub fn remove_node(&mut self, id: RecordId) {
        if let Some(idx) = self.nodes.remove(&id) {
            self.graph.remove_node(idx);
        }
    }

    /// Traverse up to `max_hops` outgoing and incoming neighbors from `start`.
    #[must_use]
    pub fn neighbors_within_hops(&self, start: RecordId, max_hops: usize) -> Vec<RecordId> {
        let Some(&start_idx) = self.nodes.get(&start) else {
            return Vec::new();
        };
        let mut visited = HashSet::new();
        visited.insert(start_idx);
        let mut queue = VecDeque::new();
        queue.push_back((start_idx, 0usize));
        let mut out = Vec::new();

        while let Some((cur, depth)) = queue.pop_front() {
            if depth >= max_hops {
                continue;
            }
            for dir in [Direction::Outgoing, Direction::Incoming] {
                for nb in self.graph.neighbors_directed(cur, dir) {
                    if visited.insert(nb) {
                        if let Some(&rec_id) = self.graph.node_weight(nb) {
                            out.push(rec_id);
                        }
                        queue.push_back((nb, depth + 1));
                    }
                }
            }
        }
        out
    }

    /// Number of nodes in the graph.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.graph.node_count()
    }

    /// Number of edges in the graph.
    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.graph.edge_count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_edge_deduplicates_parallel_edges_with_same_kind() {
        let mut graph = MemoryGraph::new();
        let a = RecordId::new();
        let b = RecordId::new();

        graph.add_edge(a, b, EdgeKind::Supports);
        graph.add_edge(a, b, EdgeKind::Supports);
        assert_eq!(graph.edge_count(), 1);

        // Different kind between the same nodes is still allowed.
        graph.add_edge(a, b, EdgeKind::Supersedes);
        assert_eq!(graph.edge_count(), 2);
    }
}
