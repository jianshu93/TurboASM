//! Compact mutable adjacency for the native unitig graph.
//!
//! Small successor lists are contiguous eight-byte records. Hubs acquire a
//! target-to-slot index once, so insertion, overlap lookup and swap deletion do
//! not repeatedly walk a growing list. Reverse-complement arcs normally encode
//! incoming adjacency; a sparse exception index records the genuinely directed
//! arcs used during native tip detachment.
use hashbrown::{HashMap, HashSet};
use serde::{Deserialize, Serialize};

const INDEX_AT: usize = 32;
const DROP_INDEX_BELOW: usize = 16;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct Edge {
    target: u32,
    overlap: u32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Successors {
    #[serde(deserialize_with = "crate::graph_spill_serde::deserialize_exact_vec")]
    edges: Vec<Edge>,
    index: Option<Box<HashMap<u32, u32>>>,
}

impl Successors {
    fn find(&self, target: u32) -> Option<usize> {
        match &self.index {
            Some(index) => index.get(&target).map(|&i| i as usize),
            None => self.edges.iter().position(|edge| edge.target == target),
        }
    }

    fn rebuild_index(&mut self) {
        self.index = (self.edges.len() > INDEX_AT).then(|| {
            Box::new(
                self.edges
                    .iter()
                    .enumerate()
                    .map(|(slot, edge)| {
                        (
                            edge.target,
                            u32::try_from(slot).expect("unitig adjacency exceeds u32 capacity"),
                        )
                    })
                    .collect(),
            )
        });
    }

    fn set(&mut self, target: u32, overlap: u32) {
        if let Some(slot) = self.find(target) {
            self.edges[slot].overlap = overlap;
            return;
        }
        let slot = u32::try_from(self.edges.len()).expect("unitig degree exceeds u32 capacity");
        self.edges.push(Edge { target, overlap });
        if let Some(index) = &mut self.index {
            index.insert(target, slot);
        } else if self.edges.len() > INDEX_AT {
            self.rebuild_index();
        }
    }

    fn remove(&mut self, target: u32) -> bool {
        let Some(slot) = self.find(target) else {
            return false;
        };
        self.edges.swap_remove(slot);
        if let Some(index) = &mut self.index {
            index.remove(&target);
            if slot < self.edges.len() {
                index.insert(self.edges[slot].target, slot as u32);
            }
            if self.edges.len() < DROP_INDEX_BELOW {
                self.index = None;
            }
        }
        true
    }

    fn finish(&mut self) {
        // Stable sorting makes duplicate arcs obey update_edge's last-write
        // overlap semantics, including external/bulk construction inputs.
        self.edges.sort_by_key(|edge| edge.target);
        let mut kept = 0;
        for i in 0..self.edges.len() {
            let edge = self.edges[i];
            if kept != 0 && self.edges[kept - 1].target == edge.target {
                self.edges[kept - 1] = edge;
            } else {
                self.edges[kept] = edge;
                kept += 1;
            }
        }
        self.edges.truncate(kept);
        self.rebuild_index();
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct CompactAdjacency {
    #[serde(deserialize_with = "crate::graph_spill_serde::deserialize_exact_vec")]
    successors: Vec<Successors>,
    // Usually empty. Unlike inferring all incoming arcs from RC successors,
    // this also handles the deliberately asymmetric native tip mutation phase.
    asymmetric_incoming: HashMap<u32, HashSet<u32>>,
    // Real inputs use u32-sized overlaps. Keep usize semantics for an unusually
    // long spelling without silently narrowing or inflating every normal arc.
    large_overlaps: HashMap<(u32, u32), usize>,
    pending: bool,
}

impl CompactAdjacency {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn reserve_handles(&mut self, additional: usize) {
        self.successors.reserve_exact(additional);
    }

    pub(crate) fn log_storage(&self, k: usize, phase: &str) {
        if !log::log_enabled!(log::Level::Debug) {
            return;
        }
        let (mut arcs, mut capacity, mut hubs, mut hub_capacity) = (0usize, 0usize, 0usize, 0usize);
        for successors in &self.successors {
            arcs += successors.edges.len();
            capacity += successors.edges.capacity();
            if let Some(index) = &successors.index {
                hubs += 1;
                hub_capacity += index.capacity();
            }
        }
        log::debug!(
            "k'={k} {phase} adjacency: {} / {} handles, {arcs} / {capacity} oriented arcs (length / capacity), {hubs} hub indexes / {hub_capacity} usable slots",
            self.successors.len(),
            self.successors.capacity(),
        );
    }

    pub(crate) fn add_handle(&mut self) -> usize {
        let handle = self.successors.len();
        u32::try_from(handle).expect("unitig graph exceeds u32 handle capacity");
        self.successors.push(Successors::default());
        handle
    }

    fn handles(&self, from: usize, to: usize) -> (u32, u32) {
        assert!(from < self.successors.len() && to < self.successors.len());
        (from as u32, to as u32)
    }

    fn pack_overlap(&mut self, from: u32, to: u32, overlap: usize) -> u32 {
        if let Ok(value) = u32::try_from(overlap) {
            self.large_overlaps.remove(&(from, to));
            value
        } else {
            self.large_overlaps.insert((from, to), overlap);
            u32::MAX
        }
    }

    fn unpack_overlap(&self, from: u32, edge: Edge) -> usize {
        if edge.overlap == u32::MAX {
            self.large_overlaps
                .get(&(from, edge.target))
                .copied()
                .unwrap_or(u32::MAX as usize)
        } else {
            edge.overlap as usize
        }
    }

    pub(crate) fn append_arc(&mut self, from: usize, to: usize, overlap: usize) {
        let (from, to) = self.handles(from, to);
        let overlap = self.pack_overlap(from, to, overlap);
        self.successors[from as usize].edges.push(Edge {
            target: to,
            overlap,
        });
        self.pending = true;
    }

    pub(crate) fn finish_build(&mut self) {
        if !self.pending {
            return;
        }
        for successors in &mut self.successors {
            successors.finish();
        }
        self.pending = false;
        self.asymmetric_incoming.clear();
        for (from, successors) in self.successors.iter().enumerate() {
            for edge in &successors.edges {
                let to = edge.target as usize;
                if self.successors[to ^ 1].find((from ^ 1) as u32).is_none() {
                    self.asymmetric_incoming
                        .entry(edge.target)
                        .or_default()
                        .insert(from as u32);
                }
            }
        }
    }

    /// Renumber a stable subset of physical unitigs without duplicating the
    /// graph's edge payload. `u32::MAX` marks a removed physical unitig.
    pub(crate) fn pack(&mut self, remap: &[u32]) {
        self.finish_build();
        assert_eq!(self.successors.len(), remap.len() * 2);
        // Both indexes use old handles. Release the exceptional incoming index
        // before rebuilding it; ordinary RC-paired graphs leave it empty.
        self.asymmetric_incoming = HashMap::new();
        self.large_overlaps = std::mem::take(&mut self.large_overlaps)
            .into_iter()
            .filter_map(|((from, to), overlap)| {
                let (new_from, new_to) = (remap[from as usize / 2], remap[to as usize / 2]);
                (new_from != u32::MAX && new_to != u32::MAX)
                    .then(|| ((2 * new_from + from % 2, 2 * new_to + to % 2), overlap))
            })
            .collect();
        let mut old_handle = 0;
        self.successors.retain_mut(|successors| {
            let keep = remap[old_handle / 2] != u32::MAX;
            old_handle += 1;
            if keep {
                // Rebuild a hub index only after changing its targets. Reuse
                // the edge Vec, including its payload, throughout remapping.
                successors.index = None;
                successors.edges.retain_mut(|edge| {
                    let new_target = remap[edge.target as usize / 2];
                    if new_target == u32::MAX {
                        false
                    } else {
                        edge.target = 2 * new_target + edge.target % 2;
                        true
                    }
                });
                if successors.edges.is_empty() {
                    successors.edges = Vec::new();
                } else if successors.edges.capacity()
                    > successors.edges.len().saturating_mul(2).max(4)
                {
                    // Ordinary growing lists already satisfy this bound.
                    // Release residual former-hub capacity without reallocating
                    // every small successor list between k passes.
                    successors.edges.shrink_to_fit();
                }
            }
            keep
        });
        self.pending = true;
        self.finish_build();
        self.successors.shrink_to_fit();
    }

    fn remove_exception(&mut self, from: u32, to: u32) {
        if let Some(sources) = self.asymmetric_incoming.get_mut(&to) {
            sources.remove(&from);
            if sources.is_empty() {
                self.asymmetric_incoming.remove(&to);
            }
        }
    }

    fn track_pair(&mut self, from: u32, to: u32) {
        let present = self.successors[from as usize].find(to).is_some();
        let reverse_present = self.successors[(to ^ 1) as usize].find(from ^ 1).is_some();
        self.remove_exception(from, to);
        self.remove_exception(to ^ 1, from ^ 1);
        if present && !reverse_present {
            self.asymmetric_incoming.entry(to).or_default().insert(from);
        } else if reverse_present && !present {
            self.asymmetric_incoming
                .entry(from ^ 1)
                .or_default()
                .insert(to ^ 1);
        }
    }

    pub(crate) fn set_pair(&mut self, from: usize, to: usize, overlap: usize) {
        self.finish_build();
        let (from, to) = self.handles(from, to);
        let forward_overlap = self.pack_overlap(from, to, overlap);
        let reverse_overlap = self.pack_overlap(to ^ 1, from ^ 1, overlap);
        self.successors[from as usize].set(to, forward_overlap);
        self.successors[(to ^ 1) as usize].set(from ^ 1, reverse_overlap);
        self.remove_exception(from, to);
        self.remove_exception(to ^ 1, from ^ 1);
    }

    pub(crate) fn overlap(&self, from: usize, to: usize) -> Option<usize> {
        debug_assert!(!self.pending, "finish bulk adjacency before querying");
        let successors = self.successors.get(from)?;
        let to = u32::try_from(to).ok()?;
        successors
            .find(to)
            .map(|slot| self.unpack_overlap(from as u32, successors.edges[slot]))
    }

    pub(crate) fn outgoing(&self, from: usize) -> impl Iterator<Item = usize> + '_ {
        debug_assert!(!self.pending, "finish bulk adjacency before querying");
        self.successors
            .get(from)
            .into_iter()
            .flat_map(|successors| successors.edges.iter().map(|edge| edge.target as usize))
    }

    pub(crate) fn edges(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        debug_assert!(!self.pending, "finish bulk adjacency before querying");
        self.successors
            .iter()
            .enumerate()
            .flat_map(move |(from, successors)| {
                successors.edges.iter().map(move |&edge| {
                    (
                        from,
                        edge.target as usize,
                        self.unpack_overlap(from as u32, edge),
                    )
                })
            })
    }

    pub(crate) fn remove_arc(&mut self, from: usize, to: usize) {
        self.finish_build();
        let (from, to) = self.handles(from, to);
        if self.successors[from as usize].remove(to) {
            self.large_overlaps.remove(&(from, to));
            self.track_pair(from, to);
        }
    }

    pub(crate) fn clear_outgoing(&mut self, from: usize) {
        self.finish_build();
        let removed = std::mem::take(&mut self.successors[from]);
        for edge in removed.edges {
            self.large_overlaps.remove(&(from as u32, edge.target));
            self.track_pair(from as u32, edge.target);
        }
    }

    pub(crate) fn remove_unitig(&mut self, id: usize) {
        self.finish_build();
        let first = id.checked_mul(2).expect("unitig handle overflow");
        assert!(first + 1 < self.successors.len());
        // Each ordinary incoming arc is the RC of an outgoing arc on the other
        // orientation. Exceptions cover every incoming arc whose RC is absent.
        // Collect both sides before mutation, including self links; removing an
        // already removed duplicate is harmless and avoids a global sort/set.
        let mut removed = Vec::new();
        for from in [first, first + 1] {
            for edge in &self.successors[from].edges {
                removed.push((from, edge.target as usize));
                removed.push(((edge.target as usize) ^ 1, from ^ 1));
            }
            if let Some(sources) = self.asymmetric_incoming.get(&(from as u32)) {
                removed.extend(sources.iter().map(|&source| (source as usize, from)));
            }
        }
        for (from, to) in removed {
            self.remove_arc(from, to);
        }
        // Release each dead node's buffers rather than retaining every former
        // high-degree allocation throughout progressive compaction.
        self.successors[first] = Successors::default();
        self.successors[first + 1] = Successors::default();
        debug_assert!(!self.asymmetric_incoming.contains_key(&(first as u32)));
        debug_assert!(!self.asymmetric_incoming.contains_key(&((first + 1) as u32)));
    }
}

#[cfg(test)]
mod packing_tests {
    use super::*;

    fn rebuilt_reference(graph: &CompactAdjacency, remap: &[u32]) -> CompactAdjacency {
        let mut rebuilt = CompactAdjacency::new();
        for &id in remap {
            if id != u32::MAX {
                rebuilt.add_handle();
                rebuilt.add_handle();
            }
        }
        for (from, to, overlap) in graph.edges() {
            if remap[from / 2] != u32::MAX && remap[to / 2] != u32::MAX {
                rebuilt.append_arc(
                    2 * remap[from / 2] as usize + from % 2,
                    2 * remap[to / 2] as usize + to % 2,
                    overlap,
                );
            }
        }
        rebuilt.finish_build();
        rebuilt
    }

    #[test]
    fn packing_matches_rebuild_with_hubs_asymmetry_and_large_overlaps() {
        let mut graph = CompactAdjacency::new();
        for _ in 0..100 {
            graph.add_handle();
        }
        for target in 2..100 {
            graph.append_arc(0, target, target + 1);
            graph.append_arc(target ^ 1, 1, target + 1);
        }
        // Bulk duplicate semantics, an RC self arc, a circular pair, and an
        // overlap that cannot fit in the ordinary four-byte edge field.
        graph.append_arc(0, 6, 71);
        graph.append_arc(6, 7, 7);
        graph.append_arc(8, 8, 6);
        graph.append_arc(9, 9, 6);
        graph.append_arc(12, 18, u32::MAX as usize + 17);
        graph.finish_build();
        graph.remove_arc(3, 1);
        let mut next = 0;
        let remap: Vec<_> = (0..50)
            .map(|id| {
                if id % 3 == 2 {
                    u32::MAX
                } else {
                    let mapped = next;
                    next += 1;
                    mapped
                }
            })
            .collect();
        let reference = rebuilt_reference(&graph, &remap);
        let hub_edges = graph.successors[0].edges.as_ptr();
        graph.pack(&remap);
        assert_eq!(
            graph.edges().collect::<Vec<_>>(),
            reference.edges().collect::<Vec<_>>()
        );
        assert_eq!(graph.asymmetric_incoming, reference.asymmetric_incoming);
        assert_eq!(graph.large_overlaps, reference.large_overlaps);
        // A hub's edge payload is remapped in place rather than copied.
        assert_eq!(graph.successors[0].edges.as_ptr(), hub_edges);
        assert_eq!(
            graph.overlap(2 * remap[6] as usize, 2 * remap[9] as usize),
            Some(u32::MAX as usize + 17)
        );
        // Removal needs the rebuilt directed-incoming index to remain exact.
        graph.remove_unitig(remap[1] as usize);
        let mut reference = reference;
        reference.remove_unitig(remap[1] as usize);
        assert_eq!(
            graph.edges().collect::<Vec<_>>(),
            reference.edges().collect::<Vec<_>>()
        );
    }

    #[test]
    fn packing_empty_graph_drops_all_adjacency() {
        let mut graph = CompactAdjacency::new();
        graph.add_handle();
        graph.add_handle();
        graph.append_arc(0, 1, 4);
        graph.finish_build();
        graph.pack(&[u32::MAX]);
        assert!(graph.successors.is_empty());
        assert!(graph.asymmetric_incoming.is_empty());
        assert!(graph.large_overlaps.is_empty());
        assert_eq!(graph.successors.capacity(), 0);
    }
}
