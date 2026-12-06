//! Compacted-unitig and multiplex graph operations for the pinned metaMDBG
//! workflow. Scientific parity is checked against native intermediate stages.
//!
//! Reference: metaMDBG 62951a74ca03d044ba520d118b9de4f65eba85fd.
use anyhow::{Context, Result, ensure};
use petgraph::{Directed, Direction, Graph, graph::NodeIndex, visit::EdgeRef};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

use crate::graph::{
    Kminmer, Mdbg, PartitionFiles, canonical, load_array_key_partition_with_token_bytes,
    load_key_partition_with_token_bytes, token_hash,
};
use crate::store::{GraphSketchSource, TokenRead};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Unitig {
    /// Linear spelling, including its closing k-1 overlap for a circular unitig.
    pub tokens: Vec<u64>,
    /// Sorted, one abundance per constituent graph position.
    pub abundances: Vec<u32>,
    /// Oriented pre-filter unitig handles, retained through recompaction.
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
#[derive(Clone, Debug)]
pub struct UnitigGraph {
    pub k: usize,
    pub spacing: f64,
    pub nodes: Vec<Option<Unitig>>,
    graph: Graph<usize, usize, Directed>,
    primitive_spans: Vec<(usize, usize)>,
    metadata_lengths: Vec<usize>,
    /// Native _isReversed for the most recent merge traversal. Physical token
    /// storage remains forward, but dumpUnitigs emits _unitigMerge as stored.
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

impl UnitigGraph {
    pub fn snapshot(&self) -> GraphSnapshot {
        let unitigs = self
            .alive_ids()
            .into_iter()
            .map(|id| {
                let node = self.nodes[id].as_ref().unwrap();
                UnitigSnapshot {
                    id,
                    tokens: node.tokens.clone(),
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
            .edge_references()
            .map(|edge| LinkSnapshot {
                from: edge.source().index(),
                to: edge.target().index(),
                overlap: *edge.weight(),
            })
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
            graph: Graph::new(),
            primitive_spans: Vec::new(),
            metadata_lengths: Vec::new(),
            output_reverse: Vec::new(),
        }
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
            node.members.push(2 * id);
        }
        node.abundances.sort_unstable();
        self.primitive_spans
            .push((node.tokens.len(), node.tokens.len()));
        self.metadata_lengths.push(node.tokens.len());
        self.output_reverse.push(false);
        self.nodes.push(Some(node));
        assert_eq!(self.graph.add_node(2 * id).index(), 2 * id);
        assert_eq!(self.graph.add_node(2 * id + 1).index(), 2 * id + 1);
        id
    }
    pub fn neighbors(&self, handle: usize, direction: Direction) -> Vec<usize> {
        if self.nodes.get(handle / 2).is_none_or(Option::is_none) {
            return Vec::new();
        }
        if direction == Direction::Incoming {
            // Native UnitigGraph2 derives predecessors through RC successors,
            // including during the tip detacher's asymmetric mutation phase.
            return self
                .neighbors(handle ^ 1, Direction::Outgoing)
                .into_iter()
                .map(|h| h ^ 1)
                .collect();
        }
        let mut out: Vec<_> = self
            .graph
            .neighbors_directed(NodeIndex::new(handle), direction)
            .map(|i| i.index())
            .filter(|i| self.nodes[*i / 2].is_some())
            .collect();
        // Native load sorts arcs once. Subsequent mergeNode replacements keep
        // the original slot: its target's first original oriented constituent
        // identifies that slot even when the receiving physical ID changes.
        // New construction-edge IDs append monotonically; packed/reset graphs
        // begin a fresh native load order with their new physical IDs.
        if out.len() > 1 {
            out.sort_unstable_by_key(|&target| self.adjacency_origin(target));
            out.dedup();
        }
        out
    }
    /// Topology-only queries avoid allocating/sorting a neighbor Vec. Incoming
    /// queries use reverse-complement successors even during asymmetric tip
    /// detachment, exactly like neighbors(). update_edge keeps arcs unique.
    pub(crate) fn neighbor_count(&self, handle: usize, direction: Direction) -> usize {
        if self.nodes.get(handle / 2).is_none_or(Option::is_none) {
            return 0;
        }
        let handle = handle ^ usize::from(direction == Direction::Incoming);
        self.graph
            .neighbors_directed(NodeIndex::new(handle), Direction::Outgoing)
            .filter(|n| self.nodes[n.index() / 2].is_some())
            .count()
    }
    pub(crate) fn has_neighbors(&self, handle: usize, direction: Direction) -> bool {
        if self.nodes.get(handle / 2).is_none_or(Option::is_none) {
            return false;
        }
        let handle = handle ^ usize::from(direction == Direction::Incoming);
        self.graph
            .neighbors_directed(NodeIndex::new(handle), Direction::Outgoing)
            .any(|n| self.nodes[n.index() / 2].is_some())
    }
    pub(crate) fn single_neighbor(&self, handle: usize, direction: Direction) -> Option<usize> {
        if self.nodes.get(handle / 2).is_none_or(Option::is_none) {
            return None;
        }
        let reverse = usize::from(direction == Direction::Incoming);
        let mut neighbors = self
            .graph
            .neighbors_directed(NodeIndex::new(handle ^ reverse), Direction::Outgoing)
            .map(|n| n.index())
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
            .find_edge(
                NodeIndex::new(handle ^ reverse),
                NodeIndex::new(target ^ reverse),
            )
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
            .neighbors_directed(NodeIndex::new(handle ^ reverse), Direction::Outgoing)
            .map(|n| n.index())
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
        let tokens = &self.nodes[handle / 2].as_ref().expect("live unitig").tokens;
        if handle % 2 == 0 {
            tokens.clone()
        } else {
            tokens.iter().rev().copied().collect()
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
        tokens[if handle % 2 == 0 {
            position
        } else {
            tokens.len() - 1 - position
        }]
    }
    fn take_oriented_tokens(&mut self, handle: usize) -> Vec<u64> {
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
        self.graph
            .find_edge(NodeIndex::new(from), NodeIndex::new(to))
            .map(|e| self.graph[e])
    }
    fn add_directed(&mut self, from: usize, to: usize, overlap: usize) {
        self.graph
            .update_edge(NodeIndex::new(from), NodeIndex::new(to), overlap);
    }
    pub fn add_link(&mut self, from: usize, to: usize, overlap: usize) {
        assert!(self.nodes[from / 2].is_some() && self.nodes[to / 2].is_some());
        self.add_directed(from, to, overlap);
        self.add_directed(to ^ 1, from ^ 1, overlap);
    }
    fn remove_directed(&mut self, from: usize, to: usize) {
        while let Some(edge) = self
            .graph
            .find_edge(NodeIndex::new(from), NodeIndex::new(to))
        {
            self.graph.remove_edge(edge);
        }
    }
    /// One directed arc, for the native tip detacher's temporary asymmetric
    /// mutation order. Complete graph stages restore reverse-complement links.
    pub(crate) fn remove_arc(&mut self, from: usize, to: usize) {
        self.remove_directed(from, to);
    }
    pub(crate) fn clear_outgoing(&mut self, handle: usize) {
        while let Some(edge) = self
            .graph
            .edges_directed(NodeIndex::new(handle), Direction::Outgoing)
            .next()
            .map(|edge| edge.id())
        {
            self.graph.remove_edge(edge);
        }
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
        for h in [2 * id, 2 * id + 1] {
            for direction in [Direction::Incoming, Direction::Outgoing] {
                while let Some(edge) = self
                    .graph
                    .edges_directed(NodeIndex::new(h), direction)
                    .next()
                    .map(|e| e.id())
                {
                    self.graph.remove_edge(edge);
                }
            }
        }
    }
    pub fn recompact(&mut self, handle: usize) -> bool {
        let mut changed = false;
        while let Some(next) = self.single_neighbor(handle, Direction::Outgoing) {
            if next / 2 == handle / 2 || self.single_neighbor(next, Direction::Incoming).is_none() {
                break;
            }
            self.merge(handle, next);
            changed = true;
        }
        changed
    }
    fn merge(&mut self, from: usize, to: usize) {
        let mut overlap = self.overlap(from, to).expect("existing compaction edge");
        let from_spans = self.oriented_spans(from);
        let to_spans = self.oriented_spans(to);
        let metadata_length =
            self.nb_minimizers(from / 2) + self.nb_minimizers(to / 2) - (self.k - 1);
        // Read endpoint order before temporarily taking either member vector.
        let mut outgoing: Vec<_> = self
            .neighbors(to, Direction::Outgoing)
            .into_iter()
            .map(|h| (h, self.overlap(to, h).unwrap()))
            .collect();
        let mut tokens = self.take_oriented_tokens(from);
        let next = self.take_oriented_tokens(to);
        // writeUnitigSequences/getUnitigOverlap suppresses a duplicate current-k
        // edge word instead of appending its repeated terminal minimizer.
        let boundary_length = overlap + 1;
        if from_spans.1 == boundary_length
            && to_spans.0 == boundary_length
            && tokens.len() >= boundary_length
            && next.len() >= boundary_length
            && tokens[tokens.len() - boundary_length..] == next[..boundary_length]
        {
            overlap = boundary_length;
        }
        assert!(overlap <= tokens.len() && overlap <= next.len());
        assert_eq!(&tokens[tokens.len() - overlap..], &next[..overlap]);
        tokens.extend_from_slice(&next[overlap..]);
        let mut members = self.take_oriented_members(from);
        members.extend(self.take_oriented_members(to));
        let a = std::mem::take(&mut self.nodes[from / 2].as_mut().unwrap().abundances);
        let b = std::mem::take(&mut self.nodes[to / 2].as_mut().unwrap().abundances);
        let mut abundances = Vec::with_capacity(a.len() + b.len());
        let (mut i, mut j) = (0, 0);
        while i < a.len() && j < b.len() {
            if a[i] <= b[j] {
                abundances.push(a[i]);
                i += 1;
            } else {
                abundances.push(b[j]);
                j += 1;
            }
        }
        abundances.extend_from_slice(&a[i..]);
        abundances.extend_from_slice(&b[j..]);
        // A two-unitig circle becomes an oriented self link on the survivor.
        for (h, _) in &mut outgoing {
            if *h == (to ^ 1) {
                *h = from ^ 1;
            }
        }
        self.remove_link(from, to);
        self.remove_node(to / 2);
        if from % 2 == 1 {
            tokens.reverse();
            members = members.into_iter().rev().map(|h| h ^ 1).collect();
        }
        let node = self.nodes[from / 2].as_mut().unwrap();
        node.tokens = tokens;
        node.members = members;
        node.abundances = abundances;
        node.edge_node = false;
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
        for id in self.alive_ids() {
            self.nodes[id].as_mut().unwrap().members = vec![2 * id];
            let n = self.nodes[id].as_ref().unwrap().tokens.len();
            self.primitive_spans[id] = (n, n);
            self.metadata_lengths[id] = n;
            self.output_reverse[id] = false;
        }
    }
    /// Native writeUnitigs renumbers surviving physical IDs between k passes.
    /// Keep their relative ordering while releasing removed vertices/slots.
    fn packed(mut self) -> Self {
        let mut packed = Self::new(self.k, self.spacing);
        let mut remap = vec![usize::MAX; self.nodes.len()];
        for (id, slot) in self.nodes.iter_mut().enumerate() {
            if let Some(mut node) = slot.take() {
                node.members.clear();
                remap[id] = packed.add_node(node);
            }
        }
        for edge in self.graph.edge_references() {
            let from = edge.source().index();
            let to = edge.target().index();
            if remap[from / 2] != usize::MAX && remap[to / 2] != usize::MAX {
                packed.add_directed(
                    2 * remap[from / 2] + from % 2,
                    2 * remap[to / 2] + to % 2,
                    *edge.weight(),
                );
            }
        }
        packed
    }
    pub fn edge_count(&self) -> usize {
        let self_rc = self
            .graph
            .edge_references()
            .filter(|edge| edge.source().index() == (edge.target().index() ^ 1))
            .count();
        (self.graph.edge_count() + self_rc) / 2
    }
    pub fn validate(&self) -> Result<()> {
        for edge in self.graph.edge_references() {
            let (from, to, overlap) =
                (edge.source().index(), edge.target().index(), *edge.weight());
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

/// Oriented adjacency between exported minimizer-space contigs. Coordinates
/// refer to `finish()` order, including the archived short components.
pub type ContigLink = (usize, char, usize, char);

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
}

pub struct MetaMdbg {
    config: MetaConfig,
    current_k: Option<usize>,
    base: Option<UnitigGraph>,
    prior: HashMap<Vec<u64>, u32>,
    selected: Vec<MetaContig>,
    selected_links: Vec<ContigLink>,
    carry_spelled: Vec<Vec<u64>>,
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
        Ok(Self {
            config,
            current_k: None,
            base: None,
            prior: HashMap::new(),
            selected: Vec::new(),
            selected_links: Vec::new(),
            carry_spelled: Vec::new(),
            archived: Vec::new(),
        })
    }
    pub fn raw_graph(&self) -> Option<&UnitigGraph> {
        self.base.as_ref()
    }
    pub fn refined_key_abundances(&self) -> &HashMap<Vec<u64>, u32> {
        &self.prior
    }
    pub fn archives(&self) -> &[MetaContig] {
        &self.archived
    }
    pub fn finish(&self) -> Vec<MetaContig> {
        let mut result = self.archived.clone();
        result.extend(self.selected.clone());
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
            .map(|&(a, ao, b, bo)| (a + offset, ao, b + offset, bo))
            .collect();
        (self.finish(), links)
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
        mut observer: impl FnMut(&str, &UnitigGraph, &HashMap<Vec<u64>, u32>) -> Result<()>,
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
            for (contig, spelled) in self.selected.iter().zip(&self.carry_spelled) {
                if spelled.len() < k && inherited_abundance(spelled, k - 1, &self.prior) > 1 {
                    self.archived.push(contig.clone());
                }
            }
        }
        log::debug!(
            "k'={k}: preparing graph keys with {} disk partitions for the first two passes and {} workers",
            self.config.partitions,
            rayon::current_num_threads()
        );
        let mut support =
            self.collect_keys_profiled(source, k, temporary.path(), &mut phase_seconds)?;
        let started = Instant::now();
        let mut rescued_nodes = 0;
        if self.current_k.is_none() && self.config.min_abundance <= 1 {
            // Rescue only singleton contexts in a low-depth read that also has
            // at least one solid context. Repeated occurrences are NOT deduped.
            let mut rescued = HashSet::new();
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
                for keys in batches {
                    rescued.extend(keys);
                }
                Ok(())
            })?;
            rescued_nodes = rescued.len();
            support.extend(rescued.into_iter().map(|key| (key, 1)));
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
        observer("raw_unitigs", &graph, &support)?;
        let raw_unitigs = graph.alive_ids().len();
        let raw_edges = graph.edge_count();
        record_graph_phase(k, "raw_graph_total", started, &mut phase_seconds);
        let started = Instant::now();
        let simplified = crate::metamdbg_simplify::progressive_select_in(
            &graph,
            &crate::metamdbg_simplify::SimplifyConfig {
                max_tip_bp: self.config.max_tip_bp,
                max_bubble_bp: self.config.max_bubble_bp,
            },
            scratch,
        )?;
        record_graph_phase(k, "progressive_cleaning", started, &mut phase_seconds);
        let started = Instant::now();
        let mut selected = Vec::with_capacity(simplified.selected.len());
        let mut carry_spelled = Vec::with_capacity(simplified.selected.len());
        let mut starts: HashMap<usize, Vec<(usize, char)>> = HashMap::new();
        for (id, unitig) in simplified.selected.iter().enumerate() {
            starts.entry(unitig.members[0]).or_default().push((id, '+'));
            starts
                .entry(*unitig.members.last().unwrap() ^ 1)
                .or_default()
                .push((id, '-'));
        }
        let mut selected_links = std::collections::BTreeSet::new();
        for (id, unitig) in simplified.selected.iter().enumerate() {
            for (end, orientation) in [
                (*unitig.members.last().unwrap(), '+'),
                (unitig.members[0] ^ 1, '-'),
            ] {
                for next in graph.neighbors(end, Direction::Outgoing) {
                    if let Some(targets) = starts.get(&next) {
                        for &(target, target_orientation) in targets {
                            selected_links.insert((id, orientation, target, target_orientation));
                        }
                    }
                }
            }
        }
        // Start from the actual previous-key table; omitted bubble members do
        // not silently acquire a new tombstone. Native loadRefinedAbundances
        // overwrites only members represented in selected unitigs.
        // loadRefinedAbundances skips abundance-one records before applying
        // selected unitig refinements to the previous-key lookup.
        support.retain(|_, abundance| *abundance != 1);
        for unitig in &simplified.selected {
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
                    let key = canonical(key).0;
                    if abundance == 1 {
                        if let Some(value) = support.get_mut(&key) {
                            *value = 0;
                        }
                    } else {
                        support.insert(key, abundance);
                    }
                }
            }
            let mut spelled = unitig.tokens.clone();
            if unitig.circular && spelled.len() > k {
                spelled.push(spelled[k - 1]);
            }
            carry_spelled.push(spelled);
            let mut tokens = unitig.tokens.clone();
            if unitig.circular {
                tokens.truncate(tokens.len().saturating_sub(k - 1));
            }
            let first = *unitig.members.first().expect("selected member");
            let last = *unitig.members.last().unwrap();
            selected.push(MetaContig {
                tokens,
                coverage: unitig.abundance,
                circular: unitig.circular,
                extend_left: !unitig.circular && !graph.has_neighbors(first, Direction::Incoming),
                extend_right: !unitig.circular && !graph.has_neighbors(last, Direction::Outgoing),
                source_k: k,
            });
        }
        observer("refined_abundances", &graph, &support)?;
        self.prior = support;
        self.base = Some(graph);
        self.current_k = Some(k);
        self.selected = selected;
        self.selected_links = selected_links.into_iter().collect();
        self.carry_spelled = carry_spelled;
        record_graph_phase(k, "export_and_refine", started, &mut phase_seconds);
        Ok(MetaPass {
            k,
            contigs: self.selected.clone(),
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
    ) -> Result<HashMap<Vec<u64>, u32>> {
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
            for contig in &self.carry_spelled {
                for window in contig.windows(k) {
                    if !inherited_allowed(window, k - 1, &self.prior) {
                        continue;
                    }
                    let key = canonical_word(window);
                    files.write(
                        (token_hash(key.iter().copied(), k) % self.config.partitions as u64)
                            as usize,
                        key.as_ref(),
                    )?;
                }
            }
        }
        let paths = files.finish()?;
        record_graph_phase(k, "key_spool", started, phases);
        let started = Instant::now();
        let mut support = HashMap::new();
        let record_bytes = k
            .checked_mul(token_bytes)
            .context("k-min-mer serialized record size overflow")?;
        // Decoded keys remain u64 even when their disk encoding is native u32.
        let decoded_record_bytes = k.checked_mul(8).context("k-min-mer record size overflow")?;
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
    ) -> Result<HashMap<Vec<u64>, u32>> {
        let started = Instant::now();
        let mut indexed = HashMap::new();
        // Batch candidate payload estimates scale with the shared worker pool;
        // one individually oversized cached read still runs alone.
        source.for_each_graph_batch(plan.decoded_bytes, |batch| {
            let candidates: Vec<_> = batch
                .par_chunks(graph_task_chunk(batch.len(), plan.workers, 128))
                .map_init(
                    || (Vec::new(), Vec::new()),
                    |scratch, reads| {
                        inherited_key_candidates(
                            reads
                                .iter()
                                .flat_map(|read| read.segments.iter().map(Vec::as_slice)),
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
                for (key, abundance) in candidates {
                    indexed.entry(key).or_insert(abundance);
                }
            }
            Ok(())
        })?;

        // Native also scans the preceding selected unitigs. Use the same
        // conservative key/metadata factor and effective scratch estimate;
        // one oversized contig runs alone, as an oversized source read.
        let carry_costs: Vec<_> = self
            .carry_spelled
            .iter()
            .map(|tokens| {
                (tokens.len() as u64)
                    .saturating_mul(8)
                    .saturating_mul(k.saturating_add(12) as u64)
            })
            .collect();
        for range in partition_job_ranges(
            &carry_costs,
            plan.estimated_scratch_bytes as u64,
            usize::MAX,
        ) {
            let contigs = &self.carry_spelled[range];
            let candidates: Vec<_> = contigs
                .par_chunks(graph_task_chunk(contigs.len(), plan.workers, 32))
                .map_init(
                    || (Vec::new(), Vec::new()),
                    |scratch, contigs| {
                        inherited_key_candidates(
                            contigs.iter().map(Vec::as_slice),
                            k,
                            &self.prior,
                            &indexed,
                            scratch,
                        )
                    },
                )
                .collect();
            for candidates in candidates {
                for (key, abundance) in candidates {
                    indexed.entry(key).or_insert(abundance);
                }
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
    prior: &HashMap<Vec<u64>, u32>,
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
    prior: &HashMap<Vec<u64>, u32>,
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
    prior: &HashMap<Vec<u64>, u32>,
    token_bytes: usize,
) -> Result<Vec<(Vec<u64>, u32)>> {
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

/// Only novel, inherited-solid keys allocate their owned spelling. Reverse
/// canonical lookups reuse worker scratch rather than allocating for every hit.
fn inherited_key_candidates<'a>(
    segments: impl Iterator<Item = &'a [u64]>,
    k: usize,
    prior: &HashMap<Vec<u64>, u32>,
    indexed: &HashMap<Vec<u64>, u32>,
    scratch: &mut (Vec<u64>, Vec<u64>),
) -> Vec<(Vec<u64>, u32)> {
    let (reverse_key, reverse_previous) = scratch;
    let mut local = HashMap::<Vec<u64>, u32>::new();
    for tokens in segments {
        for word in tokens.windows(k) {
            let key = canonical_word_reusing(word, reverse_key);
            if indexed.contains_key(key) || local.contains_key(key) {
                continue;
            }
            let abundance = word
                .windows(k - 1)
                .map(|previous| {
                    prior
                        .get(canonical_word_reusing(previous, reverse_previous))
                        .copied()
                        .unwrap_or(1)
                })
                .min()
                .unwrap_or(1);
            if abundance > 1 {
                local.insert(key.to_vec(), abundance);
            }
        }
    }
    let mut result: Vec<_> = local.into_iter().collect();
    result.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    result
}

fn canonical_word_reusing<'a>(tokens: &'a [u64], reverse: &'a mut Vec<u64>) -> &'a [u64] {
    if tokens.iter().rev().cmp(tokens.iter()).is_lt() {
        reverse.clear();
        reverse.extend(tokens.iter().rev().copied());
        reverse
    } else {
        tokens
    }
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
fn inherited_allowed(key: &[u64], previous_k: usize, prior: &HashMap<Vec<u64>, u32>) -> bool {
    key.windows(previous_k).all(|word| {
        prior
            .get(canonical_word(word).as_ref())
            .copied()
            .unwrap_or(1)
            > 1
    })
}

fn inherited_abundance(key: &[u64], previous_k: usize, prior: &HashMap<Vec<u64>, u32>) -> u32 {
    key.windows(previous_k)
        .map(|window| {
            prior
                .get(canonical_word(window).as_ref())
                .copied()
                .unwrap_or(1)
        })
        .min()
        .unwrap_or(1)
}

/// KmerVec::hash128: seed-zero MurmurHash3 x64/128 over little-endian
/// minimizers. Preserve the native u32 byte stream when every value fits;
/// windowed k=17..31 may require full u64 words and must not lose high bits.
/// The reference compares (out[0] << 64) | out[1]. This remains an ordering
/// hash; graph identity always uses the complete token sequence.
fn native_unitig_hash(tokens: &[u64]) -> u128 {
    const C1: u64 = 0x87c37b91114253d5;
    const C2: u64 = 0x4cf5ad432745937f;
    fn fmix(mut value: u64) -> u64 {
        value ^= value >> 33;
        value = value.wrapping_mul(0xff51afd7ed558ccd);
        value ^= value >> 33;
        value = value.wrapping_mul(0xc4ceb9fe1a85ec53);
        value ^ (value >> 33)
    }
    let wide = tokens.iter().any(|&token| token > u32::MAX as u64);
    let stride = if wide { 2 } else { 4 };
    let mut a = 0u64;
    let mut b = 0u64;
    let mut offset = 0;
    while tokens.len() - offset >= stride {
        let block = &tokens[offset..offset + stride];
        let (first, second) = if wide {
            (block[0], block[1])
        } else {
            (block[0] | (block[1] << 32), block[2] | (block[3] << 32))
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
    let tail = &tokens[offset..];
    if !wide && tail.len() == 3 {
        b ^= tail[2].wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
    }
    if let Some(&first) = tail.first() {
        let first = if wide {
            first
        } else {
            first | (tail.get(1).copied().unwrap_or(0) << 32)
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
fn native_initial_spelling(tokens: &mut Vec<u64>, handles: &mut [usize], circular: bool, k: usize) {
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

struct InitialUnitig {
    tokens: Vec<u64>,
    handles: Vec<usize>,
}

/// ComputeUnitigFunctor::computeUnitigNode2 walks oriented k-min-mers. A
/// reverse-palindromic unitig can contain BOTH handles of a physical key;
/// physical-node visitation would truncate that native spelling and abundance.
fn native_initial_unitigs(mdbg: &Mdbg) -> Vec<InitialUnitig> {
    let predecessor = |handle: usize| {
        let mut neighbors = mdbg.outgoing(handle ^ 1);
        for h in &mut neighbors {
            *h ^= 1;
        }
        neighbors
    };
    let mut used = vec![false; mdbg.nodes.len()];
    let mut unitigs = Vec::new();
    for id in 0..mdbg.nodes.len() {
        if used[id] {
            continue;
        }
        let source = 2 * id;
        let mut handles = vec![source];
        let mut circular = false;
        loop {
            let successors = mdbg.outgoing(*handles.last().unwrap());
            if successors.len() != 1 || predecessor(successors[0]).len() != 1 {
                break;
            }
            let next = successors[0];
            if next == source {
                circular = true;
                break;
            }
            handles.push(next);
        }
        if !circular {
            let mut start = source;
            let mut left = Vec::new();
            loop {
                let predecessors = predecessor(start);
                if predecessors.len() != 1 || mdbg.outgoing(predecessors[0]).len() != 1 {
                    break;
                }
                start = predecessors[0];
                left.push(start);
            }
            left.reverse();
            left.extend(handles);
            handles = left;
        }
        let mut tokens = mdbg.nodes[handles[0] / 2].tokens.clone();
        if handles[0] % 2 == 1 {
            tokens.reverse();
        }
        for &handle in &handles[1..] {
            let node = &mdbg.nodes[handle / 2];
            tokens.push(if handle % 2 == 0 {
                *node.tokens.last().unwrap()
            } else {
                node.tokens[0]
            });
        }
        for &handle in &handles {
            used[handle / 2] = true;
        }
        native_initial_spelling(&mut tokens, &mut handles, circular, mdbg.k);
        unitigs.push(InitialUnitig { tokens, handles });
    }
    unitigs
}

fn initial_unitig_graph(
    support: &HashMap<Vec<u64>, u32>,
    k: usize,
    spacing: f64,
    directory: &Path,
    partitions: usize,
    phases: &mut std::collections::BTreeMap<String, f64>,
) -> Result<UnitigGraph> {
    let started = Instant::now();
    let nodes = support
        .par_iter()
        .map(|(tokens, abundance)| Kminmer {
            tokens: tokens.clone(),
            abundance: *abundance as f64,
            observed: *abundance,
        })
        .collect();
    let mdbg = Mdbg::from_nodes(nodes, k, Some((directory, partitions)))?;
    record_graph_phase(k, "kminmer_topology", started, phases);
    let started = Instant::now();
    let mut paths = native_initial_unitigs(&mdbg);
    // CreateMdbg::computeDeterministicUnitigs runs after initial compaction,
    // before indexing unitig edges. These IDs affect later ties and DNA paths.
    paths.par_sort_by_cached_key(|path| native_unitig_hash(&path.tokens));
    let mut graph = UnitigGraph::new(k, spacing);
    let mut starts: HashMap<usize, Vec<usize>> = HashMap::new();
    for path in &paths {
        let tokens = path.tokens.clone();
        let abundances = path
            .handles
            .iter()
            .map(|h| mdbg.nodes[h / 2].abundance as u32)
            .collect();
        let id = graph.add_node(Unitig {
            tokens,
            abundances,
            members: Vec::new(),
            edge_node: false,
        });
        // A full reverse-palindrome has equivalent forward/reverse starts.
        // Preserve both occurrences instead of overwriting one physical owner.
        starts.entry(path.handles[0]).or_default().push(2 * id);
        starts
            .entry(*path.handles.last().unwrap() ^ 1)
            .or_default()
            .push(2 * id + 1);
    }
    for (id, path) in paths.iter().enumerate() {
        // Both physical ends must be inspected. A link between two stored
        // forward starts is outgoing only in their reverse orientations; it
        // cannot be recovered by adding RC mates of forward-end links alone.
        for (end, from) in [
            (*path.handles.last().unwrap(), 2 * id),
            (path.handles[0] ^ 1, 2 * id + 1),
        ] {
            for next in mdbg.outgoing(end) {
                if let Some(targets) = starts.get(&next) {
                    for &target in targets {
                        // Active getSuccessors_unitig/getPredecessors_unitig
                        // exclude an arc to the same physical unitig's RC.
                        if target == (from ^ 1) {
                            continue;
                        }
                        graph.add_link(from, target, k - 1);
                    }
                }
            }
        }
    }
    graph.validate()?;
    record_graph_phase(k, "initial_compaction", started, phases);
    Ok(graph)
}

/// Topology-preserving k→k+1 transformation: replace supported long-unitig
/// edges by explicit current-k edge nodes, resolve old singleton junctions,
/// discard unsupported unitigs, then recompact and recompute per-key coverage.
fn next_unitig_graph(
    mut graph: UnitigGraph,
    k: usize,
    support: &HashMap<Vec<u64>, u32>,
) -> Result<UnitigGraph> {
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
                .any(|key| !support.contains_key(canonical_word(key).as_ref()))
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
            .map(|key| {
                support
                    .get(canonical_word(key).as_ref())
                    .copied()
                    .unwrap_or(1)
            })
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

fn add_edge_node(
    graph: &mut UnitigGraph,
    tokens: Vec<u64>,
    support: &HashMap<Vec<u64>, u32>,
) -> usize {
    let abundance = support
        .get(canonical_word(&tokens).as_ref())
        .copied()
        .unwrap_or(1);
    graph.add_node(Unitig {
        tokens,
        abundances: vec![abundance],
        members: Vec::new(),
        edge_node: true,
    })
}
