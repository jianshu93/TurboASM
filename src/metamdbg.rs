//! Compacted-unitig and multiplex graph operations for the pinned metaMDBG
//! workflow. Scientific parity is checked against native intermediate stages.
//!
//! Reference: metaMDBG 62951a74ca03d044ba520d118b9de4f65eba85fd.
use anyhow::{Context, Result, ensure};
use petgraph::Direction;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::Instant;

use crate::graph::{
    PartitionFiles, canonical, load_array_key_partition_with_token_bytes,
    load_key_partition_with_token_bytes, load_narrow_array_key_partition, token_hash,
};
use crate::metamdbg_adjacency::CompactAdjacency;
use crate::metamdbg_keys::{KeyRef, KeyTable, PackedTokens};
use crate::store::{GraphSketchSource, TokenRead};

#[path = "metamdbg_endpoints.rs"]
mod endpoints;
use endpoints::EndpointOwners;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Unitig {
    /// Linear spelling, including its closing k-1 overlap for a circular unitig.
    pub tokens: PackedTokens,
    /// Sorted, one abundance per constituent graph position.
    #[serde(deserialize_with = "crate::graph_spill_serde::deserialize_exact_vec")]
    pub abundances: Vec<u32>,
    /// Oriented pre-filter unitig handles, retained through recompaction.
    #[serde(deserialize_with = "crate::graph_spill_serde::deserialize_exact_vec")]
    pub members: Vec<usize>,
    pub edge_node: bool,
}

impl Unitig {
    pub fn abundance(&self) -> f64 {
        let n = self.abundances.len();
        if n == 0 {
            0.0
        } else if n % 2 == 0 {
            (self.abundances[n / 2 - 1] as f64 + self.abundances[n / 2] as f64) / 2.0
        } else {
            self.abundances[n / 2] as f64
        }
    }
}

/// Stable physical unitig IDs and two oriented vertices per physical unitig.
/// Removing a unitig never renumbers another ID. Every link has its RC mate.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UnitigGraph {
    pub k: usize,
    pub spacing: f64,
    #[serde(deserialize_with = "crate::graph_spill_serde::deserialize_exact_vec")]
    pub nodes: Vec<Option<Unitig>>,
    graph: CompactAdjacency,
    #[serde(deserialize_with = "crate::graph_spill_serde::deserialize_exact_vec")]
    primitive_spans: Vec<(usize, usize)>,
    #[serde(deserialize_with = "crate::graph_spill_serde::deserialize_exact_vec")]
    metadata_lengths: Vec<usize>,
    /// Native _isReversed for the most recent merge traversal. Physical token
    /// storage remains forward, but dumpUnitigs emits _unitigMerge as stored.
    #[serde(deserialize_with = "crate::graph_spill_serde::deserialize_exact_vec")]
    output_reverse: Vec<bool>,
}

#[derive(Clone, Debug, Serialize)]
pub struct UnitigSnapshot {
    pub id: usize,
    pub tokens: Vec<u64>,
    pub abundances: Vec<u32>,
    pub abundance: f64,
    pub circular: bool,
    pub nb_minimizers: usize,
    pub members: Vec<usize>,
}
#[derive(Clone, Debug, Serialize)]
pub struct LinkSnapshot {
    pub from: usize,
    pub to: usize,
    pub overlap: usize,
}
#[derive(Clone, Debug, Serialize)]
pub struct GraphSnapshot {
    pub k: usize,
    pub unitigs: Vec<UnitigSnapshot>,
    /// Both orientations are explicit; reverse complement maps h to h^1.
    pub oriented_links: Vec<LinkSnapshot>,
}

/// Sorted runs local to one unobservable recompact operation. One run per
/// power-of-two size tier bounds copying to O(log(total)) times per abundance.
/// The final values equal successive pair merges exactly. Retained run
/// capacities never exceed the consumed input capacities; each merge allocates
/// only the combined lengths, preserving the two-input-plus-output payload bound.
/// Tier headers are O(log(total)); no chain-sized descriptor index is built.
struct AbundanceRuns {
    tiers: Vec<Option<Vec<u32>>>,
}
impl AbundanceRuns {
    fn new(values: Vec<u32>) -> Self {
        let mut runs = Self { tiers: Vec::new() };
        runs.push(values);
        runs
    }
    fn push(&mut self, mut values: Vec<u32>) {
        if values.is_empty() {
            return;
        }
        loop {
            let tier = values.len().ilog2() as usize;
            if self.tiers.len() <= tier {
                self.tiers.resize_with(tier + 1, || None);
            }
            let Some(previous) = self.tiers[tier].take() else {
                self.tiers[tier] = Some(values);
                break;
            };
            values = Self::merge(previous, values);
        }
    }
    fn merge(a: Vec<u32>, b: Vec<u32>) -> Vec<u32> {
        let mut values = Vec::with_capacity(a.len() + b.len());
        let (mut i, mut j) = (0, 0);
        while i < a.len() && j < b.len() {
            if a[i] <= b[j] {
                values.push(a[i]);
                i += 1;
            } else {
                values.push(b[j]);
                j += 1;
            }
        }
        values.extend_from_slice(&a[i..]);
        values.extend_from_slice(&b[j..]);
        values
    }
    fn finish(self) -> Vec<u32> {
        let mut values = Vec::new();
        for run in self.tiers.into_iter().flatten() {
            values = if values.is_empty() {
                run
            } else {
                Self::merge(values, run)
            };
        }
        // A sole run can retain input capacity when every other run was empty.
        // Pairwise merging previously trimmed that capacity as well.
        values.shrink_to_fit();
        values
    }
}

impl UnitigGraph {
    pub fn snapshot(&self) -> GraphSnapshot {
        let unitigs = self
            .alive_ids()
            .into_iter()
            .map(|id| {
                let node = self.nodes[id].as_ref().unwrap();
                UnitigSnapshot {
                    id,
                    tokens: node.tokens.to_vec(),
                    abundances: node.abundances.clone(),
                    abundance: node.abundance(),
                    circular: self.is_circular(id),
                    nb_minimizers: self.nb_minimizers(id),
                    members: node.members.clone(),
                }
            })
            .collect();
        let mut oriented_links: Vec<_> = self
            .graph
            .edges()
            .map(|(from, to, overlap)| LinkSnapshot { from, to, overlap })
            .collect();
        oriented_links.sort_unstable_by_key(|edge| (edge.from, edge.to));
        GraphSnapshot {
            k: self.k,
            unitigs,
            oriented_links,
        }
    }
    pub fn new(k: usize, spacing: f64) -> Self {
        Self {
            k,
            spacing,
            nodes: Vec::new(),
            graph: CompactAdjacency::new(),
            primitive_spans: Vec::new(),
            metadata_lengths: Vec::new(),
            output_reverse: Vec::new(),
        }
    }
    pub(crate) fn with_capacity(k: usize, spacing: f64, nodes: usize) -> Self {
        let handles = nodes.checked_mul(2).expect("unitig handle count overflow");
        assert!(
            handles <= u32::MAX as usize,
            "unitig graph exceeds u32 handle capacity"
        );
        let mut graph = Self::new(k, spacing);
        graph.nodes.reserve_exact(nodes);
        graph.primitive_spans.reserve_exact(nodes);
        graph.metadata_lengths.reserve_exact(nodes);
        graph.output_reverse.reserve_exact(nodes);
        graph.graph.reserve_handles(handles);
        graph
    }
    pub fn alive_ids(&self) -> Vec<usize> {
        self.nodes
            .iter()
            .enumerate()
            .filter_map(|(i, node)| node.as_ref().map(|_| i))
            .collect()
    }
    pub fn add_node(&mut self, mut node: Unitig) -> usize {
        let id = self.nodes.len();
        if node.members.is_empty() {
            node.members = vec![2 * id];
        }
        node.abundances.sort_unstable();
        self.primitive_spans
            .push((node.tokens.len(), node.tokens.len()));
        self.metadata_lengths.push(node.tokens.len());
        self.output_reverse.push(false);
        self.nodes.push(Some(node));
        assert_eq!(self.graph.add_handle(), 2 * id);
        assert_eq!(self.graph.add_handle(), 2 * id + 1);
        id
    }
    pub fn neighbors(&self, handle: usize, direction: Direction) -> Vec<usize> {
        self.neighbors_with_origin(handle, direction, None)
    }
    fn neighbors_with_origin(
        &self,
        handle: usize,
        direction: Direction,
        survivor: Option<(usize, usize, usize)>,
    ) -> Vec<usize> {
        if self.nodes.get(handle / 2).is_none_or(Option::is_none) {
            return Vec::new();
        }
        if direction == Direction::Incoming {
            // Native UnitigGraph2 derives predecessors through RC successors,
            // including during the tip detacher's asymmetric mutation phase.
            return self
                .neighbors_with_origin(handle ^ 1, Direction::Outgoing, survivor)
                .into_iter()
                .map(|h| h ^ 1)
                .collect();
        }
        let mut out: Vec<_> = self
            .graph
            .outgoing(handle)
            .filter(|i| self.nodes[*i / 2].is_some())
            .collect();
        // Native load sorts arcs once. Subsequent mergeNode replacements keep
        // the original slot: its target's first original oriented constituent
        // identifies that slot even when the receiving physical ID changes.
        // New construction-edge IDs append monotonically; packed/reset graphs
        // begin a fresh native load order with their new physical IDs.
        if out.len() > 1 {
            out.sort_unstable_by_key(|&target| {
                if let Some((from, first, reverse_first)) = survivor
                    && target / 2 == from / 2
                {
                    if target == from { first } else { reverse_first }
                } else {
                    self.adjacency_origin(target)
                }
            });
            out.dedup();
        }
        out
    }
    /// Topology-only queries avoid allocating/sorting a neighbor Vec. Incoming
    /// queries use reverse-complement successors even during asymmetric tip
    /// detachment, exactly like neighbors(). Compact adjacency keeps arcs unique.
    pub(crate) fn neighbor_count(&self, handle: usize, direction: Direction) -> usize {
        if self.nodes.get(handle / 2).is_none_or(Option::is_none) {
            return 0;
        }
        let handle = handle ^ usize::from(direction == Direction::Incoming);
        self.graph
            .outgoing(handle)
            .filter(|&n| self.nodes[n / 2].is_some())
            .count()
    }
    pub(crate) fn has_neighbors(&self, handle: usize, direction: Direction) -> bool {
        if self.nodes.get(handle / 2).is_none_or(Option::is_none) {
            return false;
        }
        let handle = handle ^ usize::from(direction == Direction::Incoming);
        self.graph
            .outgoing(handle)
            .any(|n| self.nodes[n / 2].is_some())
    }
    pub(crate) fn single_neighbor(&self, handle: usize, direction: Direction) -> Option<usize> {
        if self.nodes.get(handle / 2).is_none_or(Option::is_none) {
            return None;
        }
        let reverse = usize::from(direction == Direction::Incoming);
        let mut neighbors = self
            .graph
            .outgoing(handle ^ reverse)
            .filter(|n| self.nodes[*n / 2].is_some());
        let first = neighbors.next()?;
        neighbors.next().is_none().then_some(first ^ reverse)
    }
    pub(crate) fn has_neighbor(&self, handle: usize, target: usize, direction: Direction) -> bool {
        if self.nodes.get(handle / 2).is_none_or(Option::is_none)
            || self.nodes.get(target / 2).is_none_or(Option::is_none)
        {
            return false;
        }
        let reverse = usize::from(direction == Direction::Incoming);
        self.graph
            .overlap(handle ^ reverse, target ^ reverse)
            .is_some()
    }
    pub(crate) fn all_neighbors(
        &self,
        handle: usize,
        direction: Direction,
        mut predicate: impl FnMut(usize) -> bool,
    ) -> bool {
        if self.nodes.get(handle / 2).is_none_or(Option::is_none) {
            return true;
        }
        let reverse = usize::from(direction == Direction::Incoming);
        self.graph
            .outgoing(handle ^ reverse)
            .filter(|n| self.nodes[*n / 2].is_some())
            .all(|n| predicate(n ^ reverse))
    }
    fn adjacency_origin(&self, handle: usize) -> usize {
        let members = &self.nodes[handle / 2].as_ref().unwrap().members;
        if handle % 2 == 0 {
            *members.first().expect("unitig entry constituent")
        } else {
            members.last().expect("reverse unitig entry constituent") ^ 1
        }
    }
    pub fn oriented_tokens(&self, handle: usize) -> Vec<u64> {
        self.oriented_token_view(handle).to_vec()
    }
    pub fn oriented_token_view(&self, handle: usize) -> KeyRef<'_> {
        let tokens = self.nodes[handle / 2]
            .as_ref()
            .expect("live unitig")
            .tokens
            .view();
        if handle % 2 == 0 {
            tokens
        } else {
            tokens.reversed()
        }
    }
    /// Native dumpUnitigs does not normalize the last merge traversal back to
    /// the survivor's physical forward direction.
    pub fn native_output_handle(&self, id: usize) -> usize {
        2 * id + usize::from(self.output_reverse[id])
    }
    pub fn native_output_members(&self, id: usize) -> Vec<usize> {
        let mut members = self.nodes[id].as_ref().unwrap().members.clone();
        if self.output_reverse[id] {
            members.reverse();
            for handle in &mut members {
                *handle ^= 1;
            }
        }
        members
    }
    fn oriented_value(&self, handle: usize, position: usize) -> u64 {
        let tokens = &self.nodes[handle / 2].as_ref().expect("live unitig").tokens;
        tokens.token(if handle % 2 == 0 {
            position
        } else {
            tokens.len() - 1 - position
        })
    }
    fn take_oriented_tokens(&mut self, handle: usize) -> PackedTokens {
        let mut tokens = std::mem::take(&mut self.nodes[handle / 2].as_mut().unwrap().tokens);
        if handle % 2 == 1 {
            tokens.reverse();
        }
        tokens
    }
    fn take_oriented_members(&mut self, handle: usize) -> Vec<usize> {
        let mut members = std::mem::take(&mut self.nodes[handle / 2].as_mut().unwrap().members);
        if handle % 2 == 1 {
            members.reverse();
            for h in &mut members {
                *h ^= 1;
            }
        }
        members
    }
    pub fn start_node(&self, handle: usize) -> usize {
        // Active Graph.hpp::getStartNode returns the current handle. Its old
        // original-k-min-mer implementation is commented out upstream.
        handle
    }
    pub fn is_circular(&self, id: usize) -> bool {
        self.nodes[id].is_some()
            && self.nb_minimizers(id) > self.k
            && self.single_neighbor(2 * id, Direction::Outgoing) == Some(2 * id)
            && self.single_neighbor(2 * id, Direction::Incoming) == Some(2 * id)
    }
    pub fn length_bp(&self, id: usize) -> u64 {
        (self.nb_minimizers(id).saturating_sub(1) as f32 * self.spacing as f32) as u64
    }
    pub fn nb_minimizers(&self, id: usize) -> usize {
        self.metadata_lengths[id]
    }
    fn oriented_spans(&self, handle: usize) -> (usize, usize) {
        let spans = self.primitive_spans[handle / 2];
        if handle % 2 == 0 {
            spans
        } else {
            (spans.1, spans.0)
        }
    }
    pub fn overlap(&self, from: usize, to: usize) -> Option<usize> {
        self.graph.overlap(from, to)
    }
    pub fn add_link(&mut self, from: usize, to: usize, overlap: usize) {
        assert!(self.nodes[from / 2].is_some() && self.nodes[to / 2].is_some());
        self.graph.set_pair(from, to, overlap);
    }
    /// Bulk graph construction appends compact arcs and deduplicates once.
    /// Call finish_links before querying the graph or applying graph edits.
    pub(crate) fn append_link(&mut self, from: usize, to: usize, overlap: usize) {
        assert!(self.nodes[from / 2].is_some() && self.nodes[to / 2].is_some());
        self.graph.append_arc(from, to, overlap);
        self.graph.append_arc(to ^ 1, from ^ 1, overlap);
    }
    pub(crate) fn finish_links(&mut self) {
        self.graph.finish_build();
    }
    fn remove_directed(&mut self, from: usize, to: usize) {
        self.graph.remove_arc(from, to);
    }
    /// One directed arc, for the native tip detacher's temporary asymmetric
    /// mutation order. Complete graph stages restore reverse-complement links.
    pub(crate) fn remove_arc(&mut self, from: usize, to: usize) {
        self.remove_directed(from, to);
    }
    pub(crate) fn clear_outgoing(&mut self, handle: usize) {
        self.graph.clear_outgoing(handle);
    }
    pub fn remove_link(&mut self, from: usize, to: usize) {
        self.remove_directed(from, to);
        self.remove_directed(to ^ 1, from ^ 1);
    }
    pub fn remove_node(&mut self, id: usize) {
        if self.nodes[id].take().is_none() {
            return;
        }
        self.metadata_lengths[id] = 0;
        self.primitive_spans[id] = (0, 0);
        self.graph.remove_unitig(id);
    }
    pub fn recompact(&mut self, handle: usize) -> bool {
        let Some(mut next) = self.compact_successor(handle) else {
            return false;
        };
        // No caller can observe a partial recompact. Keep the growing spelling
        // and member path in traversal orientation while applying the same
        // topology edits and boundary decisions after every donor. This avoids
        // reversing the whole survivor twice for every reverse-oriented merge.
        let mut tokens = self.take_oriented_tokens(handle);
        let mut members = self.take_oriented_members(handle);
        let mut abundances = AbundanceRuns::new(std::mem::take(
            &mut self.nodes[handle / 2].as_mut().unwrap().abundances,
        ));
        loop {
            self.merge_into(handle, next, &mut tokens, &mut members, &mut abundances);
            let Some(successor) = self.compact_successor(handle) else {
                break;
            };
            next = successor;
        }
        if handle % 2 == 1 {
            tokens.reverse();
            members.reverse();
            for member in &mut members {
                *member ^= 1;
            }
        }
        let node = self.nodes[handle / 2].as_mut().unwrap();
        node.tokens = tokens;
        node.members = members;
        node.abundances = abundances.finish();
        true
    }
    fn compact_successor(&self, handle: usize) -> Option<usize> {
        let next = self.single_neighbor(handle, Direction::Outgoing)?;
        (next / 2 != handle / 2 && self.single_neighbor(next, Direction::Incoming).is_some())
            .then_some(next)
    }
    fn merge_into(
        &mut self,
        from: usize,
        to: usize,
        tokens: &mut PackedTokens,
        members: &mut Vec<usize>,
        abundances: &mut AbundanceRuns,
    ) {
        let mut overlap = self.overlap(from, to).expect("existing compaction edge");
        let from_spans = self.oriented_spans(from);
        let to_spans = self.oriented_spans(to);
        let metadata_length =
            self.nb_minimizers(from / 2) + self.nb_minimizers(to / 2) - (self.k - 1);
        // The survivor payload stays local in traversal orientation until the
        // whole chain is compacted. Supply its exact entry origins when a
        // donor's outgoing edges refer back to that survivor (including RC).
        let origin = Some((from, members[0], members.last().unwrap() ^ 1));
        let mut outgoing: Vec<_> = self
            .neighbors_with_origin(to, Direction::Outgoing, origin)
            .into_iter()
            .map(|h| (h, self.overlap(to, h).unwrap()))
            .collect();
        let next = self.take_oriented_tokens(to);
        // writeUnitigSequences/getUnitigOverlap suppresses a duplicate current-k
        // edge word instead of appending its repeated terminal minimizer.
        let boundary_length = overlap + 1;
        if from_spans.1 == boundary_length
            && to_spans.0 == boundary_length
            && tokens.len() >= boundary_length
            && next.len() >= boundary_length
            && tokens
                .view()
                .slice(tokens.len() - boundary_length, tokens.len())
                == next.view().slice(0, boundary_length)
        {
            overlap = boundary_length;
        }
        assert!(overlap <= tokens.len() && overlap <= next.len());
        assert_eq!(
            tokens.view().slice(tokens.len() - overlap, tokens.len()),
            next.view().slice(0, overlap)
        );
        tokens.extend_view(next.view().slice(overlap, next.len()));
        members.extend(self.take_oriented_members(to));
        abundances.push(std::mem::take(
            &mut self.nodes[to / 2].as_mut().unwrap().abundances,
        ));
        // A two-unitig circle becomes an oriented self link on the survivor.
        for (h, _) in &mut outgoing {
            if *h == (to ^ 1) {
                *h = from ^ 1;
            }
        }
        self.remove_link(from, to);
        self.remove_node(to / 2);
        self.nodes[from / 2].as_mut().unwrap().edge_node = false;
        self.output_reverse[from / 2] = from % 2 == 1;
        self.metadata_lengths[from / 2] = metadata_length;
        self.primitive_spans[from / 2] = if from % 2 == 0 {
            (from_spans.0, to_spans.1)
        } else {
            (to_spans.1, from_spans.0)
        };
        for (h, overlap) in outgoing {
            if self.nodes[h / 2].is_some() {
                self.add_link(from, h, overlap);
            }
        }
    }
    pub fn recompact_all(&mut self) -> bool {
        let mut changed = false;
        for id in self.alive_ids() {
            if self.nodes[id].is_some() {
                changed |= self.recompact(2 * id + 1);
                changed |= self.recompact(2 * id);
            }
        }
        changed
    }
    pub fn reset_members(&mut self) {
        for (id, node) in self.nodes.iter_mut().enumerate() {
            let Some(node) = node else { continue };
            node.members = vec![2 * id];
            let n = node.tokens.len();
            self.primitive_spans[id] = (n, n);
            self.metadata_lengths[id] = n;
            self.output_reverse[id] = false;
        }
    }
    /// Native writeUnitigs renumbers surviving physical IDs between k passes.
    /// Keep their relative ordering while releasing removed vertices/slots.
    fn packed(mut self) -> Self {
        // Stable compaction reuses the existing node and arc allocations.
        // Building a second graph here used to retain both adjacency payloads
        // and both sets of node headers until packing had finished.
        let mut remap = vec![u32::MAX; self.nodes.len()];
        let (mut old_id, mut kept) = (0, 0);
        self.nodes.retain_mut(|slot| {
            let keep = if let Some(node) = slot {
                remap[old_id] = u32::try_from(kept).expect("unitig graph exceeds u32 capacity");
                // Match add_node's fresh-load state, rather than preserving
                // constituent origins or metadata from the preceding pass.
                node.members = vec![2 * kept];
                node.abundances.sort_unstable();
                self.primitive_spans[kept] = (node.tokens.len(), node.tokens.len());
                self.metadata_lengths[kept] = node.tokens.len();
                self.output_reverse[kept] = false;
                kept += 1;
                true
            } else {
                false
            };
            old_id += 1;
            keep
        });
        self.graph.pack(&remap);
        // Drop the remap before trimming the large header buffers. No second
        // graph remains live if an allocator needs to move a shrinking buffer.
        drop(remap);
        self.nodes.shrink_to_fit();
        self.primitive_spans.truncate(kept);
        self.primitive_spans.shrink_to_fit();
        self.metadata_lengths.truncate(kept);
        self.metadata_lengths.shrink_to_fit();
        self.output_reverse.truncate(kept);
        self.output_reverse.shrink_to_fit();
        self
    }
    pub fn edge_count(&self) -> usize {
        let (mut oriented, mut self_rc) = (0, 0);
        for (from, to, _) in self.graph.edges() {
            oriented += 1;
            self_rc += usize::from(from == (to ^ 1));
        }
        (oriented + self_rc) / 2
    }
    pub fn validate(&self) -> Result<()> {
        for (from, to, overlap) in self.graph.edges() {
            ensure!(
                self.nodes[from / 2].is_some() && self.nodes[to / 2].is_some(),
                "edge reaches removed unitig"
            );
            ensure!(
                self.overlap(to ^ 1, from ^ 1) == Some(overlap),
                "edge lacks reverse complement"
            );
            let a_len = self.nodes[from / 2].as_ref().unwrap().tokens.len();
            let b_len = self.nodes[to / 2].as_ref().unwrap().tokens.len();
            ensure!(
                overlap <= a_len
                    && overlap <= b_len
                    && (0..overlap).all(|i| self.oriented_value(from, a_len - overlap + i)
                        == self.oriented_value(to, i)),
                "unitig edge has incompatible overlap"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod graph_packing_tests {
    use super::*;

    fn rebuilt_reference(mut graph: UnitigGraph) -> UnitigGraph {
        let mut packed = UnitigGraph::new(graph.k, graph.spacing);
        let mut remap = vec![usize::MAX; graph.nodes.len()];
        for (id, slot) in graph.nodes.iter_mut().enumerate() {
            if let Some(mut node) = slot.take() {
                node.members.clear();
                remap[id] = packed.add_node(node);
            }
        }
        for (from, to, overlap) in graph.graph.edges() {
            if remap[from / 2] != usize::MAX && remap[to / 2] != usize::MAX {
                packed.graph.append_arc(
                    2 * remap[from / 2] + from % 2,
                    2 * remap[to / 2] + to % 2,
                    overlap,
                );
            }
        }
        packed.finish_links();
        packed
    }

    #[test]
    fn packing_preserves_load_order_and_resets_metadata_like_rebuild() {
        let mut graph = UnitigGraph::new(3, 200.0);
        for id in 0..12 {
            graph.add_node(Unitig {
                tokens: vec![7; id + 4].into(),
                abundances: vec![1, 2, 3],
                members: vec![2 * id, 2 * id + 8],
                edge_node: id % 2 == 0,
            });
            graph.nodes[id].as_mut().unwrap().abundances.reverse();
            graph.metadata_lengths[id] = 100 + id;
            graph.primitive_spans[id] = (21, 28);
            graph.output_reverse[id] = true;
        }
        for (from, to, overlap) in [(0, 4, 2), (4, 11, 1), (11, 18, 3), (20, 20, 2), (22, 23, 1)] {
            graph.add_link(from, to, overlap);
        }
        for id in [1, 4, 8] {
            graph.remove_node(id);
        }
        let reference = rebuilt_reference(graph.clone());
        let packed = graph.packed();
        assert_eq!(
            serde_json::to_value(packed.snapshot()).unwrap(),
            serde_json::to_value(reference.snapshot()).unwrap()
        );
        assert_eq!(packed.primitive_spans, reference.primitive_spans);
        assert_eq!(packed.metadata_lengths, reference.metadata_lengths);
        assert_eq!(packed.output_reverse, reference.output_reverse);
        assert_eq!(packed.nodes.len(), 9);
        packed.validate().unwrap();
        for (id, node) in packed.nodes.iter().enumerate() {
            assert_eq!(node.as_ref().unwrap().members, [2 * id]);
        }
    }

    #[test]
    fn packing_all_removed_releases_node_and_metadata_buffers() {
        let mut graph = UnitigGraph::new(3, 200.0);
        graph.add_node(Unitig {
            tokens: vec![7; 4].into(),
            abundances: vec![1],
            members: Vec::new(),
            edge_node: false,
        });
        graph.remove_node(0);
        let packed = graph.packed();
        assert!(packed.nodes.is_empty());
        assert_eq!(packed.nodes.capacity(), 0);
        assert_eq!(packed.primitive_spans.capacity(), 0);
        assert_eq!(packed.metadata_lengths.capacity(), 0);
        assert_eq!(packed.output_reverse.capacity(), 0);
    }
}

#[derive(Clone, Debug)]
pub struct MetaConfig {
    pub first_k: usize,
    pub minimizer_spacing: f64,
    pub max_tip_bp: usize,
    pub max_bubble_bp: usize,
    /// Zero is the pinned upstream's initial rescue mode.
    pub min_abundance: u32,
    pub partitions: usize,
    pub batch_bytes: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetaContig {
    pub tokens: Vec<u64>,
    pub coverage: f64,
    pub circular: bool,
    pub extend_left: bool,
    pub extend_right: bool,
    pub source_k: usize,
}

/// Internal carry/output state stays narrow; public exports retain Vec<u64>
/// and their established JSON/binary formats.
#[derive(Clone, Debug)]
struct StoredContig {
    // One spelling serves both next-pass discovery and public output. Circular
    // carry paths keep closing context beyond the exported prefix.
    tokens: PackedTokens,
    export_len: usize,
    coverage: f64,
    circular: bool,
    extend_left: bool,
    extend_right: bool,
    source_k: usize,
}
impl StoredContig {
    fn from_spelling(
        mut tokens: PackedTokens,
        coverage: f64,
        circular: bool,
        extend_left: bool,
        extend_right: bool,
        source_k: usize,
    ) -> Self {
        let export_len = if circular {
            tokens.len().saturating_sub(source_k - 1)
        } else {
            tokens.len()
        };
        if circular && tokens.len() > source_k {
            tokens.push(tokens.token(source_k - 1));
        }
        Self {
            tokens,
            export_len,
            coverage,
            circular,
            extend_left,
            extend_right,
            source_k,
        }
    }
    fn export(&self) -> MetaContig {
        MetaContig {
            tokens: self.tokens.view().slice(0, self.export_len).to_vec(),
            coverage: self.coverage,
            circular: self.circular,
            extend_left: self.extend_left,
            extend_right: self.extend_right,
            source_k: self.source_k,
        }
    }
    fn into_export(self) -> MetaContig {
        let mut tokens = self.tokens;
        tokens.truncate(self.export_len);
        MetaContig {
            tokens: tokens.into_vec(),
            coverage: self.coverage,
            circular: self.circular,
            extend_left: self.extend_left,
            extend_right: self.extend_right,
            source_k: self.source_k,
        }
    }
}

/// Oriented adjacency between exported minimizer-space contigs. Coordinates
/// refer to `finish()` order, including the archived short components.
pub type ContigLink = (usize, char, usize, char);

/// Oriented selected-contig handles preserve the tuple's lexical order while
/// using eight bytes per link. Public link coordinates remain unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct PackedContigLink(u32, u32);
impl PackedContigLink {
    fn new(from: usize, reverse_from: bool, to: usize, reverse_to: bool) -> Self {
        fn handle(id: usize, reverse: bool) -> u32 {
            let id = u32::try_from(id).expect("selected contig ID exceeds u32 capacity");
            id.checked_mul(2)
                .and_then(|value| value.checked_add(u32::from(reverse)))
                .expect("selected contig exceeds oriented-handle capacity")
        }
        Self(handle(from, reverse_from), handle(to, reverse_to))
    }
    fn export(self, offset: usize) -> ContigLink {
        (
            self.0 as usize / 2 + offset,
            if self.0 & 1 == 0 { '+' } else { '-' },
            self.1 as usize / 2 + offset,
            if self.1 & 1 == 0 { '+' } else { '-' },
        )
    }
}

#[cfg(test)]
mod export_refine_tests {
    use super::*;

    #[test]
    fn shared_carry_spelling_matches_previous_linear_and_circular_exports() {
        for k in 2..=9 {
            for len in 0..=3 * k {
                for circular in [false, true] {
                    for wide in [false, true] {
                        let original: Vec<u64> = (0..len)
                            .map(|i| i as u64 + if wide { 1 << 40 } else { 0 })
                            .collect();
                        let mut old_carry = original.clone();
                        if circular && old_carry.len() > k {
                            old_carry.push(old_carry[k - 1]);
                        }
                        let mut old_export = original.clone();
                        if circular {
                            old_export.truncate(old_export.len().saturating_sub(k - 1));
                        }
                        let stored = StoredContig::from_spelling(
                            original.into(),
                            3.5,
                            circular,
                            !circular,
                            !circular,
                            k,
                        );
                        assert_eq!(stored.tokens.to_vec(), old_carry);
                        let exported = stored.export();
                        assert_eq!(exported.tokens, old_export);
                        assert_eq!(exported.coverage, 3.5);
                        assert_eq!(exported.circular, circular);
                        assert_eq!(exported.source_k, k);
                        assert_eq!(stored.into_export().tokens, old_export);
                    }
                }
            }
        }
    }

    #[test]
    fn packed_link_sort_and_dedup_match_tuple_tree_order() {
        let mut reference = std::collections::BTreeSet::new();
        let mut packed = Vec::new();
        let mut state = 123456789u64;
        for _ in 0..50_000 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let a = (state >> 32) as usize % 500;
            let b = state as usize % 100;
            let ar = state & 1 != 0;
            let br = state & 2 != 0;
            reference.insert((a, if ar { '-' } else { '+' }, b, if br { '-' } else { '+' }));
            packed.push(PackedContigLink::new(a, ar, b, br));
        }
        packed.sort_unstable();
        packed.dedup();
        assert_eq!(
            packed
                .iter()
                .map(|&link| link.export(0))
                .collect::<Vec<_>>(),
            reference.into_iter().collect::<Vec<_>>()
        );
        assert_eq!(std::mem::size_of::<PackedContigLink>(), 8);
        let maximum = u32::MAX as usize / 2;
        assert_eq!(
            PackedContigLink::new(maximum, true, maximum, false).export(7),
            (maximum + 7, '-', maximum + 7, '+')
        );
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetaGraphStats {
    pub k: usize,
    pub admitted_kminmers: usize,
    pub raw_unitigs: usize,
    pub raw_bidirected_links: usize,
    pub selected_contigs: usize,
    pub tips_detached: usize,
    pub bubble_unitigs_removed: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct MetaPass {
    pub k: usize,
    pub contigs: Vec<MetaContig>,
    pub stats: MetaGraphStats,
    pub cutoffs: Vec<f64>,
    pub rescued_nodes: usize,
    pub archived_contigs: usize,
    /// Execution measurements are separate from scientific graph statistics.
    pub phase_seconds: std::collections::BTreeMap<String, f64>,
}

fn record_graph_phase(
    k: usize,
    name: &str,
    started: Instant,
    phases: &mut std::collections::BTreeMap<String, f64>,
) {
    let seconds = started.elapsed().as_secs_f64();
    log::debug!("k'={k} graph phase {name}: {seconds:.3}s");
    phases.insert(name.to_owned(), seconds);
    record_graph_memory(k, name);
}

/// Report meaningful graph high-water increases at the phase that observed
/// them, including temporary allocations already released at this boundary.
pub(crate) fn record_graph_memory(k: usize, name: &str) {
    if !log::log_enabled!(log::Level::Debug) {
        return;
    }
    use std::sync::atomic::{AtomicU64, Ordering};
    static REPORTED_PEAK: AtomicU64 = AtomicU64::new(0);
    let peak = crate::pipeline::peak_rss_bytes();
    let previous = REPORTED_PEAK.load(Ordering::Relaxed);
    if peak.saturating_sub(previous) < 64 * 1024 * 1024 {
        return;
    }
    REPORTED_PEAK.fetch_max(peak, Ordering::Relaxed);
    if let Some(current) = crate::pipeline::current_rss_bytes() {
        log::debug!(
            "Graph memory k'={k} after {name}: current RSS {:.3} GB; process peak RSS {:.3} GB",
            current as f64 / 1e9,
            peak as f64 / 1e9,
        );
    }
}

fn spill_graph_state<T: Serialize>(value: &T, scratch: &Path) -> Result<File> {
    let mut file = tempfile::tempfile_in(scratch)?;
    {
        let mut writer = BufWriter::new(&mut file);
        bincode::serialize_into(&mut writer, value).context("spool raw graph state")?;
        writer.flush()?;
    }
    Ok(file)
}

fn restore_graph_state<T: serde::de::DeserializeOwned>(mut file: File) -> Result<T> {
    file.seek(SeekFrom::Start(0))?;
    bincode::deserialize_from(BufReader::new(file)).context("restore raw graph state")
}

pub struct MetaMdbg {
    config: MetaConfig,
    current_k: Option<usize>,
    base: Option<UnitigGraph>,
    prior: KeyTable,
    selected: Vec<StoredContig>,
    selected_links: Vec<PackedContigLink>,
    archived: Vec<MetaContig>,
}

impl MetaMdbg {
    pub fn new(config: MetaConfig) -> Result<Self> {
        ensure!(
            config.first_k >= 2
                && config.partitions > 0
                && config.partitions <= 5000
                && config.batch_bytes > 0,
            "invalid metaMDBG graph configuration"
        );
        ensure!(
            config.minimizer_spacing.is_finite() && config.minimizer_spacing > 0.0,
            "invalid minimizer spacing"
        );
        let prior = KeyTable::new(config.first_k.saturating_sub(1), 4);
        Ok(Self {
            config,
            current_k: None,
            base: None,
            prior,
            selected: Vec::new(),
            selected_links: Vec::new(),
            archived: Vec::new(),
        })
    }
    pub fn raw_graph(&self) -> Option<&UnitigGraph> {
        self.base.as_ref()
    }
    pub fn refined_key_abundances(&self) -> &KeyTable {
        &self.prior
    }
    pub fn archives(&self) -> &[MetaContig] {
        &self.archived
    }
    pub fn finish(&self) -> Vec<MetaContig> {
        let mut result = self.archived.clone();
        result.extend(self.selected.iter().map(StoredContig::export));
        result
    }

    /// Native graph adjacencies, without synthesizing a shared final-k handle
    /// for archived components. Native short-archive dereplication is deferred
    /// to minimizer-space postprocessing; archive/archive duplicates survive.
    pub fn finish_with_links(&self) -> (Vec<MetaContig>, Vec<ContigLink>) {
        let offset = self.archived.len();
        let links = self
            .selected_links
            .iter()
            .map(|&link| link.export(offset))
            .collect();
        (self.finish(), links)
    }

    /// Consume the finished engine, moving contig spellings out instead of
    /// duplicating them while raw graph and key storage are still resident.
    pub fn into_contigs_with_links(self) -> (Vec<MetaContig>, Vec<ContigLink>) {
        let Self {
            archived: mut contigs,
            selected,
            selected_links,
            base,
            prior,
            ..
        } = self;
        drop((base, prior));
        let offset = contigs.len();
        let links = selected_links
            .into_iter()
            .map(|link| link.export(offset))
            .collect();
        contigs.extend(selected.into_iter().map(StoredContig::into_export));
        (contigs, links)
    }

    /// One exact integer-k pass. The previous unfiltered compacted topology is
    /// retained independently of the progressive simplifier's working copy.
    pub fn advance(
        &mut self,
        source: &impl GraphSketchSource,
        k: usize,
        scratch: &Path,
    ) -> Result<MetaPass> {
        self.advance_observed(source, k, scratch, |_, _, _| Ok(()))
    }

    /// Native stage parity hook. It borrows existing structures and creates no
    /// additional graph/key copy when the observer is a no-op.
    pub fn advance_observed(
        &mut self,
        source: &impl GraphSketchSource,
        k: usize,
        scratch: &Path,
        observer: impl FnMut(&str, &UnitigGraph, &KeyTable) -> Result<()>,
    ) -> Result<MetaPass> {
        self.advance_observed_with_exports(source, k, scratch, true, observer)
    }

    /// Run a pass while exporting path copies only when the caller needs them.
    /// Scientific graph state/statistics are independent of this output copy.
    pub fn advance_observed_with_exports(
        &mut self,
        source: &impl GraphSketchSource,
        k: usize,
        scratch: &Path,
        export_contigs: bool,
        observer: impl FnMut(&str, &UnitigGraph, &KeyTable) -> Result<()>,
    ) -> Result<MetaPass> {
        self.advance_observed_with_outputs(source, k, scratch, export_contigs, true, observer)
    }

    /// Output links do not feed the next graph pass. Assembly callers can
    /// request them only at the final pass; the existing API retains links.
    pub fn advance_observed_with_outputs(
        &mut self,
        source: &impl GraphSketchSource,
        k: usize,
        scratch: &Path,
        export_contigs: bool,
        export_links: bool,
        mut observer: impl FnMut(&str, &UnitigGraph, &KeyTable) -> Result<()>,
    ) -> Result<MetaPass> {
        ensure!(
            k == self
                .current_k
                .map_or(self.config.first_k, |previous| previous + 1),
            "metaMDBG passes must advance by exactly one from first_k"
        );
        std::fs::create_dir_all(scratch)?;
        let temporary = tempfile::Builder::new()
            .prefix("metamdbg-counts-")
            .tempdir_in(scratch)?;
        let mut phase_seconds = std::collections::BTreeMap::new();
        if k > 8 {
            for contig in &self.selected {
                if contig.tokens.len() < k
                    && inherited_abundance_view(contig.tokens.view(), k - 1, &self.prior) > 1
                {
                    self.archived.push(contig.export());
                }
            }
        }
        // The selected records also own the next-pass carry spellings. Keep
        // their single payload until key discovery, but release obsolete links.
        self.selected_links = Vec::new();
        if k <= self.config.first_k + 1 {
            // The second initial pass rebuilds from keys, not old topology.
            // Later multiplex passes still need self.base and consume it below.
            self.base = None;
        }
        // Defer table buffer replacement until the prior export temporaries
        // are gone (and k'5 has released the entire previous raw graph).
        let shrink_started = Instant::now();
        self.prior.shrink_buffers();
        record_graph_phase(k, "prior_buffer_shrink", shrink_started, &mut phase_seconds);
        log::debug!(
            "k'={k}: preparing graph keys with {} disk partitions for the first two passes and {} workers",
            self.config.partitions,
            rayon::current_num_threads()
        );
        let mut support =
            self.collect_keys_profiled(source, k, temporary.path(), &mut phase_seconds)?;
        // Key discovery is the last consumer of the previous refined table
        // and carry spellings. Release them before constructing/cleaning the
        // next graph, as native does.
        self.prior = KeyTable::new(k, support.token_bytes());
        self.selected = Vec::new();
        let started = Instant::now();
        let mut rescued_nodes = 0;
        if self.current_k.is_none() && self.config.min_abundance <= 1 {
            // Rescue only singleton contexts in a low-depth read that also has
            // at least one solid context. Repeated occurrences are NOT deduped.
            let solid_keys = support.len();
            source.for_each_graph_batch(self.config.batch_bytes, |batch| {
                let batches: Vec<_> = batch
                    .par_iter()
                    .map(|read| {
                        let mut abundances = Vec::new();
                        let mut any_solid = false;
                        for word in read.segments.iter().flat_map(|s| s.windows(k)) {
                            let abundance = support
                                .get(canonical_word(word).as_ref())
                                .copied()
                                .unwrap_or(1);
                            any_solid |= abundance > 1;
                            abundances.push(abundance);
                        }
                        abundances.sort_unstable();
                        let n = abundances.len();
                        let median = if n == 0 {
                            0
                        } else if n % 2 == 0 {
                            (abundances[n / 2 - 1] as u64 + abundances[n / 2] as u64) / 2
                        } else {
                            abundances[n / 2] as u64
                        };
                        if any_solid && median <= 10 {
                            // Revisit the borrowed source words only for reads
                            // eligible for rescue. Allocate owned words solely
                            // for the missing singleton keys that are retained.
                            read.segments
                                .iter()
                                .flat_map(|segment| segment.windows(k))
                                .filter_map(|word| {
                                    let key = canonical_word(word);
                                    (!support.contains_key(key.as_ref())).then(|| key.into_owned())
                                })
                                .collect::<Vec<_>>()
                        } else {
                            Vec::new()
                        }
                    })
                    .collect();
                // A rescued key has abundance one, exactly the value used
                // for an absent key above. Inserting after each immutable
                // batch therefore preserves every median/rescue decision
                // while avoiding a second sample-sized owned-key set.
                for keys in batches {
                    support.extend(keys.into_iter().map(|key| (key, 1)));
                }
                Ok(())
            })?;
            rescued_nodes = support.len() - solid_keys;
        }
        record_graph_phase(k, "singleton_rescue", started, &mut phase_seconds);
        let key_count = support.len();
        let started = Instant::now();
        let mut graph = if k <= self.config.first_k + 1 {
            initial_unitig_graph(
                &support,
                k,
                self.config.minimizer_spacing,
                temporary.path(),
                self.config.partitions,
                &mut phase_seconds,
            )?
        } else {
            let previous = self.base.take().expect("previous multiplex graph");
            next_unitig_graph(previous, k, &support)?
        };
        graph.reset_members();
        // Share contiguous raw-unitig spellings between overlapping exact keys.
        // Unrepresented keys retain a packed fallback spelling.
        let rebound = Instant::now();
        support.rebind_views(
            graph
                .nodes
                .iter()
                .filter_map(|node| node.as_ref().map(|node| node.tokens.view())),
        );
        record_graph_phase(k, "compact_key_spellings", rebound, &mut phase_seconds);
        observer("raw_unitigs", &graph, &support)?;
        let raw_unitigs = graph.nodes.iter().flatten().count();
        let raw_edges = graph.edge_count();
        if log::log_enabled!(log::Level::Debug) {
            let (spelling_bytes, abundance_bytes, member_bytes) = graph.nodes.iter().flatten().fold(
                (0usize, 0usize, 0usize),
                |(tokens, abundances, members), node| {
                    (
                        tokens + node.tokens.payload_bytes(),
                        abundances + node.abundances.capacity() * std::mem::size_of::<u32>(),
                        members + node.members.capacity() * std::mem::size_of::<usize>(),
                    )
                },
            );
            log::debug!(
                "k'={k} raw graph: {key_count} keys, {raw_unitigs} physical unitigs / {} node capacity, {raw_edges} bidirected links; {spelling_bytes} logical spelling bytes, {abundance_bytes} abundance / {member_bytes} member allocated bytes",
                graph.nodes.capacity(),
            );
        }
        graph.graph.log_storage(k, "raw");
        support.log_storage(k, "raw");
        record_graph_phase(k, "raw_graph_total", started, &mut phase_seconds);
        // Cleaning needs neither the exact support lookup nor a second copy of
        // the raw graph. Save both, then consume the only resident topology.
        // Serde preserves stable IDs, member/edge order and zero abundances.
        let started = Instant::now();
        let raw_backup = spill_graph_state(&graph, temporary.path())?;
        let support_backup = spill_graph_state(&support, temporary.path())?;
        drop(support);
        record_graph_phase(k, "raw_state_spill", started, &mut phase_seconds);
        let started = Instant::now();
        let simplified = crate::metamdbg_simplify::progressive_select_owned_in(
            graph,
            &crate::metamdbg_simplify::SimplifyConfig {
                max_tip_bp: self.config.max_tip_bp,
                max_bubble_bp: self.config.max_bubble_bp,
            },
            scratch,
        )?;
        record_graph_phase(k, "progressive_cleaning", started, &mut phase_seconds);
        let started = Instant::now();
        let graph: UnitigGraph = restore_graph_state(raw_backup)?;
        let mut support: KeyTable = restore_graph_state(support_backup)?;
        record_graph_phase(k, "raw_state_restore", started, &mut phase_seconds);
        log::debug!(
            "k'={k} restored graph node storage: {} / {} nodes (length / capacity)",
            graph.nodes.len(),
            graph.nodes.capacity()
        );
        support.log_storage(k, "restored");
        let started = Instant::now();
        let links_started = Instant::now();
        let mut selected_links = Vec::new();
        if export_links {
            let mut starts = EndpointOwners::new();
            for (id, unitig) in simplified.selected.iter().enumerate() {
                starts.insert(unitig.members[0], id, '+');
                starts.insert(*unitig.members.last().unwrap() ^ 1, id, '-');
            }
            for (id, unitig) in simplified.selected.iter().enumerate() {
                for (end, orientation) in [
                    (*unitig.members.last().unwrap(), '+'),
                    (unitig.members[0] ^ 1, '-'),
                ] {
                    for next in graph.neighbors(end, Direction::Outgoing) {
                        for (target, target_orientation) in starts.owners(next) {
                            selected_links.push(PackedContigLink::new(
                                id,
                                orientation == '-',
                                target,
                                target_orientation == '-',
                            ));
                        }
                    }
                }
            }
            drop(starts);
            selected_links.sort_unstable();
            selected_links.dedup();
        }
        log::debug!(
            "k'={k} selected links: {} retained (requested={export_links})",
            selected_links.len()
        );
        record_graph_phase(k, "selected_links", links_started, &mut phase_seconds);
        // Start from the actual previous-key table; omitted bubble members do
        // not silently acquire a new tombstone. Native loadRefinedAbundances
        // overwrites only members represented in selected unitigs.
        // loadRefinedAbundances skips abundance-one records before applying
        // selected unitig refinements to the previous-key lookup.
        // Update original singleton slots in place. Untouched singletons are
        // removed after refinement; removing them first appended revived keys
        // and could regrow an entire restored entry/spelling allocation.
        let refinement_started = Instant::now();
        let selected: Vec<_> = simplified
            .selected
            .into_iter()
            .map(|unitig| {
                let mut abundance = unitig.abundance.ceil() as u32;
                let circular_increment = usize::from(unitig.circular && unitig.nb_minimizers > k);
                if (unitig.nb_minimizers + circular_increment).saturating_sub(k - 1) > k {
                    abundance = abundance.max(2);
                }
                for &member in &unitig.members {
                    let base = graph.nodes[member / 2]
                        .as_ref()
                        .expect("selected base unitig");
                    for key in base.tokens.windows(k) {
                        let key = key.canonicalized();
                        support.refine_abundance_view(key, abundance);
                    }
                }
                let first = *unitig.members.first().expect("selected member");
                let last = *unitig.members.last().unwrap();
                StoredContig::from_spelling(
                    unitig.tokens,
                    unitig.abundance,
                    unitig.circular,
                    !unitig.circular && !graph.has_neighbors(first, Direction::Incoming),
                    !unitig.circular && !graph.has_neighbors(last, Direction::Outgoing),
                    k,
                )
            })
            .collect();
        support.retain(|_, abundance| *abundance != 1);
        record_graph_phase(
            k,
            "selected_refinement",
            refinement_started,
            &mut phase_seconds,
        );
        observer("refined_abundances", &graph, &support)?;
        let compact_started = Instant::now();
        support.compact_entries();
        record_graph_phase(
            k,
            "refined_key_compaction",
            compact_started,
            &mut phase_seconds,
        );
        support.log_storage(k, "refined");
        log::debug!(
            "k'={k}: exact packed key table: {} keys, {} spelling-payload bytes, {}-byte tokens",
            support.len(),
            support.spelling_bytes(),
            support.token_bytes()
        );
        self.prior = support;
        self.base = Some(graph);
        self.current_k = Some(k);
        self.selected = selected;
        self.selected_links = selected_links;
        record_graph_phase(k, "export_and_refine", started, &mut phase_seconds);
        Ok(MetaPass {
            k,
            contigs: if export_contigs {
                self.selected.iter().map(StoredContig::export).collect()
            } else {
                Vec::new()
            },
            stats: MetaGraphStats {
                k,
                admitted_kminmers: key_count,
                raw_bidirected_links: raw_edges,
                raw_unitigs,
                tips_detached: simplified.tips_removed,
                bubble_unitigs_removed: simplified.bubble_nodes_removed,
                selected_contigs: self.selected.len(),
            },
            cutoffs: simplified.cutoffs,
            rescued_nodes,
            archived_contigs: self.archived.len(),
            phase_seconds,
        })
    }

    fn collect_keys_profiled(
        &self,
        source: &impl GraphSketchSource,
        k: usize,
        directory: &Path,
        phases: &mut std::collections::BTreeMap<String, f64>,
    ) -> Result<KeyTable> {
        let plan = graph_key_batch_plan(self.config.batch_bytes, k, rayon::current_num_threads());
        log::debug!(
            "k'={k} graph key work plan: {} workers, {}-byte scratch target, {}-byte decoded budget, {}-byte effective key estimate; read/carry chunks target four tasks per worker, capped at 128/32 records",
            plan.workers,
            plan.scratch_target_bytes,
            plan.decoded_bytes,
            plan.estimated_scratch_bytes,
        );
        // Native KminmerCounter is used only for the first two passes. Later
        // IndexKminmerFunctor inserts inherited solid keys directly into its
        // resident map; repeating occurrence spooling/counting adds no evidence.
        if k > self.config.first_k + 1 {
            return self.index_inherited_keys(source, k, phases, plan);
        }
        let started = Instant::now();
        let first = self.current_k.is_none();
        let token_bytes = source.graph_token_bytes();
        let mut files = PartitionFiles::new_with_token_bytes(
            directory,
            "keys",
            self.config.partitions,
            token_bytes,
        )?;
        source.for_each_graph_batch(plan.decoded_bytes, |batch| {
            let windows =
                partitioned_read_keys(batch, k, first, &self.prior, self.config.partitions);
            let groups = group_partitioned_keys(&windows, self.config.partitions);
            files.write_grouped(&groups)
        })?;
        if !first {
            for contig in &self.selected {
                for window in contig.tokens.windows(k) {
                    if !inherited_allowed_view(window, k - 1, &self.prior) {
                        continue;
                    }
                    let key = window.canonicalized();
                    files.write(
                        (token_hash(key.iter(), k) % self.config.partitions as u64) as usize,
                        &key.to_vec(),
                    )?;
                }
            }
        }
        let paths = files.finish()?;
        record_graph_phase(k, "key_spool", started, phases);
        let started = Instant::now();
        let mut support = KeyTable::new(k, token_bytes);
        let record_bytes = k
            .checked_mul(token_bytes)
            .context("k-min-mer serialized record size overflow")?;
        let decoded_width = if token_bytes == 4 && matches!(k, 4 | 5) {
            4
        } else {
            8
        };
        let decoded_record_bytes = k
            .checked_mul(decoded_width)
            .context("k-min-mer record size overflow")?;
        // Parallelize independent count partitions without materializing every
        // partition at once. Estimates cover decoded words and worst-case owned
        // retained records; the resident support table remains a separate cost.
        // An individually oversized partition runs alone, as in the old path.
        let costs = paths
            .iter()
            .map(|path| {
                let bytes = match std::fs::metadata(path) {
                    Ok(metadata) => metadata.len(),
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => 0,
                    Err(error) => return Err(error.into()),
                };
                let records = bytes / record_bytes as u64;
                Ok(records.saturating_mul((decoded_record_bytes as u64).saturating_add(96)))
            })
            .collect::<Result<Vec<_>>>()?;
        for range in partition_job_ranges(&costs, 256 * 1024 * 1024, rayon::current_num_threads()) {
            let counted = paths[range.clone()]
                .par_iter()
                .map(|path| {
                    collect_counted_partition(
                        path,
                        k,
                        first,
                        self.config.min_abundance,
                        &self.prior,
                        token_bytes,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            // Indexed collection and ordered merging preserve partition/key
            // insertion order. Workers never mutate the shared support table.
            for (path, records) in paths[range].iter().zip(counted) {
                support.extend(records);
                if path.exists() {
                    std::fs::remove_file(path)?;
                }
            }
        }
        record_graph_phase(k, "count_partitions", started, phases);
        Ok(support)
    }

    fn index_inherited_keys(
        &self,
        source: &impl GraphSketchSource,
        k: usize,
        phases: &mut std::collections::BTreeMap<String, f64>,
        plan: GraphKeyBatchPlan,
    ) -> Result<KeyTable> {
        let started = Instant::now();
        let mut indexed = KeyTable::new(k, source.graph_token_bytes());
        // Batch candidate payload estimates scale with the shared worker pool;
        // one individually oversized cached read still runs alone.
        source.for_each_graph_batch(plan.decoded_bytes, |batch| {
            let candidates: Vec<_> = batch
                .par_chunks(graph_task_chunk(batch.len(), plan.workers, 128))
                .map_init(
                    || (Vec::new(), Vec::new()),
                    |scratch, reads| {
                        inherited_key_candidates(
                            reads.iter().flat_map(|read| {
                                read.segments.iter().map(|s| KeyRef::from_slice(s))
                            }),
                            k,
                            &self.prior,
                            &indexed,
                            scratch,
                        )
                    },
                )
                .collect();
            // Indexed collection, sorted local keys, and ordered merging keep
            // work deterministic without a shared mutable worker hash table.
            for candidates in candidates {
                indexed.extend_table(candidates);
            }
            Ok(())
        })?;

        // Native also scans the preceding selected unitigs. Use the same
        // conservative key/metadata factor and effective scratch estimate;
        // one oversized contig runs alone, as an oversized source read.
        let carry_costs: Vec<_> = self
            .selected
            .iter()
            .map(|contig| {
                (contig.tokens.len() as u64)
                    .saturating_mul(8)
                    .saturating_mul(k.saturating_add(12) as u64)
            })
            .collect();
        for range in partition_job_ranges(
            &carry_costs,
            plan.estimated_scratch_bytes as u64,
            usize::MAX,
        ) {
            let contigs = &self.selected[range];
            let candidates: Vec<_> = contigs
                .par_chunks(graph_task_chunk(contigs.len(), plan.workers, 32))
                .map_init(
                    || (Vec::new(), Vec::new()),
                    |scratch, contigs| {
                        inherited_key_candidates(
                            contigs.iter().map(|contig| contig.tokens.view()),
                            k,
                            &self.prior,
                            &indexed,
                            scratch,
                        )
                    },
                )
                .collect();
            for candidates in candidates {
                indexed.extend_table(candidates);
            }
        }
        log::debug!(
            "k'={k}: indexed {} inherited graph keys directly; no occurrence partitions",
            indexed.len()
        );
        record_graph_phase(k, "inherited_key_index", started, phases);
        Ok(indexed)
    }
}

/// Scheduling estimates only: the resident graph/index and allocator overhead
/// are separate. The caller's previous base/k floor and a single oversized read
/// may exceed the capped automatic target without changing graph admission.
#[derive(Clone, Copy, Debug)]
struct GraphKeyBatchPlan {
    workers: usize,
    scratch_target_bytes: usize,
    decoded_bytes: usize,
    estimated_scratch_bytes: usize,
}

fn graph_key_batch_plan(caller_bytes: usize, k: usize, workers: usize) -> GraphKeyBatchPlan {
    let workers = workers.max(1);
    let scratch_target_bytes = (4usize * 1024 * 1024)
        .saturating_mul(workers.div_ceil(8))
        .min(128 * 1024 * 1024);
    // A decoded token can create one k-word owned key, a bucket index, a
    // borrowed group slice or a local hash-map entry and a candidate tuple.
    // k+12 deliberately estimates more than token payload alone.
    let factor = k.saturating_add(12);
    let decoded_bytes = (scratch_target_bytes / factor)
        .max(caller_bytes / k.max(1))
        .max(1);
    GraphKeyBatchPlan {
        workers,
        scratch_target_bytes,
        decoded_bytes,
        estimated_scratch_bytes: decoded_bytes.saturating_mul(factor),
    }
}

/// Several indexed tasks per worker balance skewed read/contig lengths. Small
/// batches never use zero-size chunks; a very large pool does not clone input.
fn graph_task_chunk(records: usize, workers: usize, maximum: usize) -> usize {
    records
        .div_ceil(workers.max(1).saturating_mul(4))
        .clamp(1, maximum.max(1))
}

/// Worker-side canonicalization and bucket hashing retain indexed read order.
fn partitioned_read_keys(
    reads: &[TokenRead],
    k: usize,
    first: bool,
    prior: &KeyTable,
    partitions: usize,
) -> Vec<Vec<(usize, Vec<u64>)>> {
    reads
        .par_chunks(graph_task_chunk(
            reads.len(),
            rayon::current_num_threads(),
            128,
        ))
        .map(|chunk| {
            chunk
                .iter()
                .flat_map(|read| read.segments.iter())
                .flat_map(|segment| segment.windows(k))
                .filter(|word| first || inherited_allowed(word, k - 1, prior))
                .map(|word| {
                    let key = canonical(word).0;
                    let partition =
                        (token_hash(key.iter().copied(), k) % partitions as u64) as usize;
                    (partition, key)
                })
                .collect()
        })
        .collect()
}

/// Only borrowed slices are grouped. Two linear passes reserve exactly the
/// required reference slots and preserve read/segment/window order per file.
fn group_partitioned_keys(reads: &[Vec<(usize, Vec<u64>)>], partitions: usize) -> Vec<Vec<&[u64]>> {
    let mut counts = vec![0; partitions];
    for (partition, _) in reads.iter().flatten() {
        counts[*partition] += 1;
    }
    let mut groups: Vec<_> = counts.into_iter().map(Vec::with_capacity).collect();
    for (partition, key) in reads.iter().flatten() {
        groups[*partition].push(key.as_slice());
    }
    groups
}

fn partition_job_ranges(costs: &[u64], budget: u64, jobs: usize) -> Vec<std::ops::Range<usize>> {
    let mut result = Vec::new();
    let mut start = 0;
    while start < costs.len() {
        let mut end = start;
        let mut bytes = 0u64;
        while end < costs.len() && end - start < jobs.max(1) {
            let next = bytes.saturating_add(costs[end]);
            if end > start && next > budget {
                break;
            }
            bytes = next;
            end += 1;
        }
        result.push(start..end);
        start = end;
    }
    result
}

fn collect_counted_partition(
    path: &Path,
    k: usize,
    first: bool,
    minimum: u32,
    prior: &KeyTable,
    token_bytes: usize,
) -> Result<Vec<(Vec<u64>, u32)>> {
    match k {
        4 => return collect_array_partition::<4>(path, first, minimum, prior, token_bytes),
        5 => return collect_array_partition::<5>(path, first, minimum, prior, token_bytes),
        _ => {}
    }
    let mut keys = load_key_partition_with_token_bytes(path, k, token_bytes)?;
    keys.par_sort_unstable();
    let mut result = Vec::new();
    let mut at = 0;
    while at < keys.len() {
        let mut end = at + 1;
        while end < keys.len() && keys[end] == keys[at] {
            end += 1;
        }
        let key = std::mem::take(&mut keys[at]);
        let abundance = if first {
            (end - at).min(u32::MAX as usize) as u32
        } else {
            inherited_abundance(&key, k - 1, prior)
        };
        if abundance > 1 && (!first || abundance >= minimum) {
            result.push((key, abundance));
        }
        at = end;
    }
    Ok(result)
}

fn collect_array_partition<const K: usize>(
    path: &Path,
    first: bool,
    minimum: u32,
    prior: &KeyTable,
    token_bytes: usize,
) -> Result<Vec<(Vec<u64>, u32)>> {
    if token_bytes == 4 {
        return collect_narrow_array_partition::<K>(path, first, minimum, prior);
    }
    let mut keys = load_array_key_partition_with_token_bytes::<K>(path, token_bytes)?;
    keys.par_sort_unstable();
    let mut counts = Vec::new();
    let mut retained = 0;
    let mut at = 0;
    while at < keys.len() {
        let mut end = at + 1;
        while end < keys.len() && keys[end] == keys[at] {
            end += 1;
        }
        let abundance = if first {
            (end - at).min(u32::MAX as usize) as u32
        } else {
            inherited_abundance(&keys[at], K - 1, prior)
        };
        if abundance > 1 && (!first || abundance >= minimum) {
            keys[retained] = keys[at];
            counts.push(abundance);
            retained += 1;
        }
        at = end;
    }
    // Release repeated/dropped occurrences before growing the support table
    // and allocating individually owned canonical keys. Compaction retains
    // the exact sorted insertion order used by the uncompressed path.
    keys.truncate(retained);
    keys.shrink_to_fit();
    Ok(keys
        .into_iter()
        .zip(counts)
        .map(|(key, abundance)| (key.to_vec(), abundance))
        .collect())
}

fn collect_narrow_array_partition<const K: usize>(
    path: &Path,
    first: bool,
    minimum: u32,
    prior: &KeyTable,
) -> Result<Vec<(Vec<u64>, u32)>> {
    let mut keys = load_narrow_array_key_partition::<K>(path)?;
    keys.par_sort_unstable();
    let mut counts = Vec::new();
    let mut retained = 0;
    let mut at = 0;
    while at < keys.len() {
        let mut end = at + 1;
        while end < keys.len() && keys[end] == keys[at] {
            end += 1;
        }
        let abundance = if first {
            (end - at).min(u32::MAX as usize) as u32
        } else {
            inherited_abundance_view(KeyRef::Narrow(&keys[at], false), K - 1, prior)
        };
        if abundance > 1 && (!first || abundance >= minimum) {
            keys[retained] = keys[at];
            counts.push(abundance);
            retained += 1;
        }
        at = end;
    }
    keys.truncate(retained);
    keys.shrink_to_fit();
    Ok(keys
        .into_iter()
        .zip(counts)
        .map(|(key, abundance)| (key.into_iter().map(u64::from).collect(), abundance))
        .collect())
}

/// Store only the union of novel key windows in each source segment. Complete
/// tuples never require their own allocation, including during high-k indexing.
fn inherited_key_candidates<'a>(
    segments: impl Iterator<Item = KeyRef<'a>>,
    k: usize,
    prior: &KeyTable,
    indexed: &KeyTable,
    _scratch: &mut (Vec<u64>, Vec<u64>),
) -> KeyTable {
    let mut local = KeyTable::new(k, prior.token_bytes());
    for tokens in segments {
        // A collision chain refers to borrowed windows of this source segment;
        // complete comparisons preserve exact identity even on hash collision.
        let mut heads = HashMap::<u128, usize>::new();
        let mut pending = Vec::<(usize, u32, usize)>::new();
        for (position, word) in tokens.windows(k).enumerate() {
            let key_view = word.canonicalized();
            if indexed.contains_view(key_view) || local.contains_view(key_view) {
                continue;
            }
            let fingerprint = key_view.fingerprint();
            let mut cursor = heads.get(&fingerprint).copied().unwrap_or(usize::MAX);
            let mut duplicate = false;
            while cursor != usize::MAX {
                let (old, _, next) = pending[cursor];
                if tokens.slice(old, old + k).canonicalized() == key_view {
                    duplicate = true;
                    break;
                }
                cursor = next;
            }
            if duplicate {
                continue;
            }
            let abundance = word
                .windows(k - 1)
                .map(|previous| {
                    prior
                        .get_view(previous.canonicalized())
                        .copied()
                        .unwrap_or(1)
                })
                .min()
                .unwrap_or(1);
            if abundance > 1 {
                let next = heads
                    .insert(fingerprint, pending.len())
                    .unwrap_or(usize::MAX);
                pending.push((position, abundance, next));
            }
        }
        // Pending positions are in source order. Merge overlapping windows so
        // sparse novel keys never retain an otherwise unused full read.
        let mut begin = 0;
        while begin < pending.len() {
            let start = pending[begin].0;
            let mut end = begin + 1;
            let mut last = start + k;
            while end < pending.len() && pending[end].0 <= last {
                last = last.max(pending[end].0 + k);
                end += 1;
            }
            let path = local.append_path_view(tokens.slice(start, last));
            for &(position, abundance, _) in &pending[begin..end] {
                local.insert_window_view(
                    path,
                    position - start,
                    tokens.slice(position, position + k),
                    abundance,
                );
            }
            begin = end;
        }
    }
    local
}

/// Borrow forward canonical words for lookups. Reverse words need one owned
/// buffer; callers that keep a key can consume it without another copy.
fn canonical_word(tokens: &[u64]) -> Cow<'_, [u64]> {
    if tokens.iter().rev().cmp(tokens.iter()).is_lt() {
        Cow::Owned(tokens.iter().rev().copied().collect())
    } else {
        Cow::Borrowed(tokens)
    }
}

/// Both previous-k constituents must survive. Reversing the whole current word
/// only swaps/reverses those constituents, so eligibility can be tested before
/// allocating its canonical spelling. Early failure does not alter abundances.
fn inherited_allowed(key: &[u64], previous_k: usize, prior: &KeyTable) -> bool {
    inherited_allowed_view(KeyRef::from_slice(key), previous_k, prior)
}

fn inherited_allowed_view(key: KeyRef<'_>, previous_k: usize, prior: &KeyTable) -> bool {
    key.windows(previous_k)
        .all(|word| prior.get_view(word.canonicalized()).copied().unwrap_or(1) > 1)
}

fn inherited_abundance(key: &[u64], previous_k: usize, prior: &KeyTable) -> u32 {
    inherited_abundance_view(KeyRef::from_slice(key), previous_k, prior)
}

fn inherited_abundance_view(key: KeyRef<'_>, previous_k: usize, prior: &KeyTable) -> u32 {
    key.windows(previous_k)
        .map(|window| prior.get_view(window.canonicalized()).copied().unwrap_or(1))
        .min()
        .unwrap_or(1)
}

/// KmerVec::hash128: seed-zero MurmurHash3 x64/128 over little-endian
/// minimizers. Preserve the native u32 byte stream when every value fits;
/// windowed k=17..31 may require full u64 words and must not lose high bits.
/// The reference compares (out[0] << 64) | out[1]. This remains an ordering
/// hash; graph identity always uses the complete token sequence.
pub(crate) fn native_unitig_hash(tokens: &[u64]) -> u128 {
    native_unitig_hash_view(KeyRef::from_slice(tokens))
}

pub(crate) fn native_unitig_hash_view(tokens: KeyRef<'_>) -> u128 {
    const C1: u64 = 0x87c37b91114253d5;
    const C2: u64 = 0x4cf5ad432745937f;
    fn fmix(mut value: u64) -> u64 {
        value ^= value >> 33;
        value = value.wrapping_mul(0xff51afd7ed558ccd);
        value ^= value >> 33;
        value = value.wrapping_mul(0xc4ceb9fe1a85ec53);
        value ^ (value >> 33)
    }
    let wide = tokens.iter().any(|token| token > u32::MAX as u64);
    let stride = if wide { 2 } else { 4 };
    let mut a = 0u64;
    let mut b = 0u64;
    let mut offset = 0;
    while tokens.len() - offset >= stride {
        let (first, second) = if wide {
            (tokens.token(offset), tokens.token(offset + 1))
        } else {
            (
                tokens.token(offset) | (tokens.token(offset + 1) << 32),
                tokens.token(offset + 2) | (tokens.token(offset + 3) << 32),
            )
        };
        a ^= first.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
        a = a
            .rotate_left(27)
            .wrapping_add(b)
            .wrapping_mul(5)
            .wrapping_add(0x52dce729);
        b ^= second.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
        b = b
            .rotate_left(31)
            .wrapping_add(a)
            .wrapping_mul(5)
            .wrapping_add(0x38495ab5);
        offset += stride;
    }
    let tail = tokens.slice(offset, tokens.len());
    if !wide && tail.len() == 3 {
        b ^= tail
            .token(2)
            .wrapping_mul(C2)
            .rotate_left(33)
            .wrapping_mul(C1);
    }
    if !tail.is_empty() {
        let first = tail.token(0);
        let first = if wide {
            first
        } else {
            first | (if tail.len() > 1 { tail.token(1) } else { 0 } << 32)
        };
        a ^= first.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
    }
    let length = tokens.len() as u64 * if wide { 8 } else { 4 };
    a ^= length;
    b ^= length;
    a = a.wrapping_add(b);
    b = b.wrapping_add(a);
    a = fmix(a);
    b = fmix(b);
    a = a.wrapping_add(b);
    b = b.wrapping_add(a);
    (u128::from(a) << 64) | u128::from(b)
}

fn reverse_spelling(tokens: &mut [u64], handles: &mut [usize]) {
    tokens.reverse();
    handles.reverse();
    for handle in handles {
        *handle ^= 1;
    }
}

/// Active computeUnitigNode2 circular origin followed by
/// computeDeterministicUnitigs full-spelling strand normalization.
pub(crate) fn native_initial_spelling(
    tokens: &mut Vec<u64>,
    handles: &mut [usize],
    circular: bool,
    k: usize,
) {
    if circular {
        let (mut origin, reverse, hash) = tokens
            .windows(k)
            .enumerate()
            .map(|(position, key)| {
                let (normalized, reverse) = canonical(key);
                (position, reverse, native_unitig_hash(&normalized))
            })
            .min_by_key(|item| item.2)
            .expect("nonempty circular unitig");
        if reverse {
            reverse_spelling(tokens, handles);
            origin = tokens
                .windows(k)
                .position(|key| native_unitig_hash(key) == hash)
                .expect("reverse circular origin");
        }
        let cycle = handles.len();
        let rotated: Vec<_> = (0..cycle + k - 1)
            .map(|i| tokens[(origin + i) % cycle])
            .collect();
        *tokens = rotated;
        handles.rotate_left(origin);
    }
    if tokens.iter().rev().cmp(tokens.iter()).is_lt() {
        reverse_spelling(tokens, handles);
    }
}

fn initial_unitig_graph(
    support: &KeyTable,
    k: usize,
    spacing: f64,
    directory: &Path,
    partitions: usize,
    phases: &mut std::collections::BTreeMap<String, f64>,
) -> Result<UnitigGraph> {
    let started = Instant::now();
    let graph = crate::metamdbg_initial::compact_initial_graph(
        support, k, spacing, directory, partitions, phases,
    )?;
    record_graph_phase(k, "compact_initial_graph", started, phases);
    Ok(graph)
}

/// Topology-preserving k→k+1 transformation: replace supported long-unitig
/// edges by explicit current-k edge nodes, resolve old singleton junctions,
/// discard unsupported unitigs, then recompact and recompute per-key coverage.
fn next_unitig_graph(mut graph: UnitigGraph, k: usize, support: &KeyTable) -> Result<UnitigGraph> {
    let previous_k = graph.k;
    ensure!(k == previous_k + 1, "multiplex k must increase by one");
    let mut processed = HashSet::new();
    let long: Vec<_> = graph
        .alive_ids()
        .into_iter()
        .filter(|id| graph.nodes[*id].as_ref().unwrap().tokens.len() != previous_k)
        .collect();
    for id in long {
        for from in [2 * id, 2 * id + 1] {
            for to in graph.neighbors(from, Direction::Outgoing) {
                if graph.nodes[to / 2]
                    .as_ref()
                    .is_none_or(|node| node.tokens.len() == previous_k)
                    || processed.contains(&(to / 2))
                {
                    continue;
                }
                let a = graph.oriented_tokens(from);
                let b = graph.oriented_tokens(to);
                let mut key = vec![a[a.len() - previous_k]];
                key.extend_from_slice(&b[..previous_k]);
                if support
                    .get(canonical_word(&key).as_ref())
                    .copied()
                    .unwrap_or(1)
                    >= 2
                {
                    let edge = add_edge_node(&mut graph, key, support);
                    processed.insert(edge);
                    graph.add_link(from, 2 * edge, k - 1);
                    graph.add_link(2 * edge, to, k - 1);
                }
                graph.remove_link(from, to);
            }
        }
        processed.insert(id);
    }
    // Native removeUnsupportedUnitigs removes a whole unitig if any current-k
    // internal context is absent; the commented subunitig-splitting path is not run.
    let unsupported: Vec<_> = graph
        .alive_ids()
        .into_par_iter()
        .filter(|&id| {
            graph.nodes[id]
                .as_ref()
                .unwrap()
                .tokens
                .windows(k)
                .any(|key| !support.contains_view(key.canonicalized()))
        })
        .collect();
    for id in unsupported {
        graph.remove_node(id);
    }
    let small: Vec<_> = graph
        .alive_ids()
        .into_iter()
        .filter(|id| graph.nodes[*id].as_ref().unwrap().tokens.len() == previous_k)
        .collect();
    for id in small {
        if graph.nodes[id].is_none() {
            continue;
        }
        let center = 2 * id;
        let tokens = graph.oriented_tokens(center);
        let predecessors = graph.neighbors(center, Direction::Incoming);
        let successors = graph.neighbors(center, Direction::Outgoing);
        let mut incoming = Vec::new();
        let mut outgoing = Vec::new();
        for from in predecessors {
            if from == center {
                continue;
            }
            let sequence = graph.oriented_tokens(from);
            let overlap = native_multiplex_overlap(&graph, from, center, previous_k, k);
            let Some(&left) = sequence.get(sequence.len().saturating_sub(overlap + 1)) else {
                continue;
            };
            let mut key = vec![left];
            key.extend_from_slice(&tokens);
            if support.contains_key(canonical_word(&key).as_ref()) {
                let edge = add_edge_node(&mut graph, key, support);
                graph.add_link(from, 2 * edge, k - 1);
                incoming.push(2 * edge);
            }
        }
        for to in successors {
            if to == center {
                continue;
            }
            let sequence = graph.oriented_tokens(to);
            let overlap = native_multiplex_overlap(&graph, center, to, previous_k, k);
            let Some(&right) = sequence.get(overlap) else {
                continue;
            };
            let mut key = tokens.clone();
            key.push(right);
            if support.contains_key(canonical_word(&key).as_ref()) {
                let edge = add_edge_node(&mut graph, key, support);
                graph.add_link(2 * edge, to, k - 1);
                outgoing.push(2 * edge);
            }
        }
        // The active native Sub2 connects the supported incoming×outgoing
        // product. Its stronger triplet check is commented out.
        for &from in &incoming {
            for &to in &outgoing {
                graph.add_link(from, to, k - 1);
            }
        }
        graph.remove_node(id);
    }
    graph.recompact_all();
    for id in graph.alive_ids() {
        let node = graph.nodes[id].as_ref().unwrap();
        if node.members.len() == 1 && node.tokens.len() == previous_k {
            graph.remove_node(id);
        }
    }
    graph.k = k;
    graph.nodes.par_iter_mut().flatten().for_each(|node| {
        node.abundances = node
            .tokens
            .windows(k)
            .map(|key| support.get_view(key.canonicalized()).copied().unwrap_or(1))
            .collect();
        node.abundances.sort_unstable();
        node.edge_node = false;
    });
    graph.validate()?;
    Ok(graph.packed())
}

fn native_multiplex_overlap(
    graph: &UnitigGraph,
    from: usize,
    to: usize,
    previous_k: usize,
    k: usize,
) -> usize {
    let a = graph.nodes[from / 2].as_ref().unwrap();
    let b = graph.nodes[to / 2].as_ref().unwrap();
    if a.tokens.len() == previous_k && b.tokens.len() == previous_k {
        previous_k - 1
    } else if a.edge_node || b.edge_node {
        k - 1
    } else {
        previous_k - 1
    }
}

fn add_edge_node(graph: &mut UnitigGraph, tokens: Vec<u64>, support: &KeyTable) -> usize {
    let abundance = support
        .get(canonical_word(&tokens).as_ref())
        .copied()
        .unwrap_or(1);
    graph.add_node(Unitig {
        tokens: tokens.into(),
        abundances: vec![abundance],
        members: Vec::new(),
        edge_node: true,
    })
}
