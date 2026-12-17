//! Native metaMDBG polishing windows, with minipoa providing Rust POA alignment.
//! Quality edge support and read-count coverage are deliberately kept separate.
use crate::mapper::api::MappingSession;
use crate::mapper::{Aligner, Mapping, Preset, Strand};
use crate::metamdbg_basespace::{BaseSpacePiece, ReadPartition, ReadPlacement};
use crate::poa::{AlignedBase, Params, graph::Graph};
use crate::store::ReadStore;
use anyhow::{Result, anyhow, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    io::{BufReader, BufWriter, Seek, Write},
    path::Path,
};

#[path = "polish_edit.rs"]
mod edit;

#[path = "polish_exact.rs"]
mod exact;

#[path = "polish_read_cache.rs"]
mod read_cache;
use read_cache::DonorReadCache;

#[derive(Clone, Debug)]
pub struct PolishConfig {
    pub memory_gb: usize,
    pub batch_bases: usize,
    pub nanopore: bool,
    pub min_contig_length: usize,
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct PolishStats {
    pub passes: usize,
    pub partitions: usize,
    pub reads_mapped: usize,
    pub accepted_alignments: usize,
    pub donor_windows: usize,
    pub polished_windows: usize,
    pub removed_contigs: usize,
    pub output_bases: usize,
    /// Removed input DNA, not unique biological sequence loss. Drop reasons
    /// overlap (for example a short sequence may also have <=1 assigned depth).
    pub removed_input_bases: usize,
    pub removed_short_low_depth_contigs: usize,
    pub removed_coverage_le_one_contigs: usize,
    pub removed_below_minimum_length_contigs: usize,
}
impl PolishStats {
    /// Combine independent native bins. Each bin performs the same two passes,
    /// so the pass count is a maximum; work, removals and final DNA are additive.
    pub fn add_partition(&mut self, part: &Self) {
        self.passes = self.passes.max(part.passes);
        self.partitions += part.partitions;
        self.reads_mapped += part.reads_mapped;
        self.accepted_alignments += part.accepted_alignments;
        self.donor_windows += part.donor_windows;
        self.polished_windows += part.polished_windows;
        self.removed_contigs += part.removed_contigs;
        self.output_bases += part.output_bases;
        self.removed_input_bases += part.removed_input_bases;
        self.removed_short_low_depth_contigs += part.removed_short_low_depth_contigs;
        self.removed_coverage_le_one_contigs += part.removed_coverage_le_one_contigs;
        self.removed_below_minimum_length_contigs += part.removed_below_minimum_length_contigs;
    }
}

// Consensus jobs own their donor buffers and share only immutable panel data.
// Results are committed in the original target order after each bounded batch.
struct PolishedTarget {
    local: usize,
    sequence: Vec<u8>,
    coverage: f64,
    statistics: PolishStats,
    removed: Option<(usize, bool, bool)>,
}

fn record_target_statistics(total: &mut PolishStats, delta: &PolishStats) {
    total.donor_windows += delta.donor_windows;
    total.polished_windows += delta.polished_windows;
    total.removed_input_bases += delta.removed_input_bases;
    total.removed_short_low_depth_contigs += delta.removed_short_low_depth_contigs;
    total.removed_coverage_le_one_contigs += delta.removed_coverage_le_one_contigs;
    total.removed_below_minimum_length_contigs += delta.removed_below_minimum_length_contigs;
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Window {
    pub sequence: Vec<u8>,
    pub quality: Vec<u8>,
    pub start: usize,
    /// Inclusive original-backbone coordinate, as in native Graph::Subgraph.
    pub end: usize,
    pub score: f32,
}
impl Window {
    pub fn hash(&self) -> u64 {
        window_hash(&self.sequence, &self.quality)
    }
}

fn window_hash(sequence: &[u8], quality: &[u8]) -> u64 {
    sequence
        .iter()
        .enumerate()
        .map(|(i, &base)| u64::from(base) * quality.get(i).map_or(1, |&q| u64::from(q)))
        .sum()
}

/// Match the pinned GCC/libstdc++ std::sort order, including equal donor keys.
/// The native additive hash can collide for distinct DNA. Retaining stable tie
/// order then changes the incremental POA even with identical alignment scores.
/// Cache keys once and permute the bodies without cloning sequence/quality.
/// These small panels are bounded to 99 donors in the assembly pipeline.
fn sort_native_donors<T>(values: &mut [T], key: impl Fn(&T) -> (usize, u64)) {
    let mut keys: Vec<_> = values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let (start, hash) = key(value);
            (start, hash, index)
        })
        .collect();
    gcc_sort_polish_keys(&mut keys);
    // Convert sorted-position -> original-position into its inverse, then
    // apply disjoint permutation cycles with only swaps of the donor bodies.
    // Sorting is finished, so reuse the cached start field for destinations.
    // Original positions remain intact in .2 throughout inverse construction.
    for target in 0..keys.len() {
        let source = keys[target].2;
        keys[source].0 = target;
    }
    for source in 0..values.len() {
        while keys[source].0 != source {
            let target = keys[source].0;
            values.swap(source, target);
            let destination = keys[target].0;
            keys[target].0 = keys[source].0;
            keys[source].0 = destination;
        }
    }
}

// Median-of-three introsort, the 16-element insertion threshold and heap
// fallback reproduce libstdc++'s order rather than Rust's unspecified unstable
// order. The third tuple element tracks identity and never participates in cmp.
fn gcc_sort_polish_keys(values: &mut [(usize, u64, usize)]) {
    fn less(a: (usize, u64, usize), b: (usize, u64, usize)) -> bool {
        (a.0, a.1) < (b.0, b.1)
    }
    fn push_heap(
        a: &mut [(usize, u64, usize)],
        mut hole: usize,
        top: usize,
        value: (usize, u64, usize),
    ) {
        while hole > top {
            let parent = (hole - 1) / 2;
            if !less(a[parent], value) {
                break;
            }
            a[hole] = a[parent];
            hole = parent;
        }
        a[hole] = value;
    }
    fn adjust_heap(
        a: &mut [(usize, u64, usize)],
        mut hole: usize,
        len: usize,
        value: (usize, u64, usize),
    ) {
        let top = hole;
        let mut child = hole;
        while child < (len - 1) / 2 {
            child = 2 * (child + 1);
            if less(a[child], a[child - 1]) {
                child -= 1;
            }
            a[hole] = a[child];
            hole = child;
        }
        if len.is_multiple_of(2) && child == (len - 2) / 2 {
            child = 2 * (child + 1);
            a[hole] = a[child - 1];
            hole = child - 1;
        }
        push_heap(a, hole, top, value);
    }
    fn heap_sort(a: &mut [(usize, u64, usize)]) {
        if a.len() < 2 {
            return;
        }
        for parent in (0..=(a.len() - 2) / 2).rev() {
            adjust_heap(a, parent, a.len(), a[parent]);
        }
        for last in (1..a.len()).rev() {
            let value = a[last];
            a[last] = a[0];
            adjust_heap(a, 0, last, value);
        }
    }
    fn introsort(a: &mut [(usize, u64, usize)], first: usize, mut last: usize, mut depth: usize) {
        while last - first > 16 {
            if depth == 0 {
                heap_sort(&mut a[first..last]);
                return;
            }
            depth -= 1;
            let x = first + 1;
            let y = first + (last - first) / 2;
            let z = last - 1;
            let median = if less(a[x], a[y]) {
                if less(a[y], a[z]) {
                    y
                } else if less(a[x], a[z]) {
                    z
                } else {
                    x
                }
            } else if less(a[x], a[z]) {
                x
            } else if less(a[y], a[z]) {
                z
            } else {
                y
            };
            a.swap(first, median);
            let pivot = a[first];
            let mut left = first + 1;
            let mut right = last;
            let cut = loop {
                while less(a[left], pivot) {
                    left += 1;
                }
                right -= 1;
                while less(pivot, a[right]) {
                    right -= 1;
                }
                if left >= right {
                    break left;
                }
                a.swap(left, right);
                left += 1;
            };
            introsort(a, cut, last, depth);
            last = cut;
        }
    }
    if values.is_empty() {
        return;
    }
    let depth = 2 * (usize::BITS - values.len().leading_zeros() - 1) as usize;
    introsort(values, 0, values.len(), depth);
    // Guarded insertion gives the same ordering as the native final16-element
    // insertion plus sentinel-protected unguarded insertion on the remainder.
    for i in 1..values.len() {
        let value = values[i];
        let mut j = i;
        while j > 0 && less(value, values[j - 1]) {
            values[j] = values[j - 1];
            j -= 1;
        }
        values[j] = value;
    }
}

fn parameters() -> Params {
    let mut p = Params {
        match_score: 3,
        mismatch: -5,
        gap_open: 0,
        gap_ext: -4,
        seeding: false,
        adaptive: false,
        ..Params::default()
    };
    for a in 0..5 {
        for b in 0..5 {
            p.matrix[a * 5 + b] = if a == b { 3 } else { -5 };
        }
    }
    p
}

struct WeightedGraph {
    graph: Graph,
    aligned: Vec<Vec<usize>>,
    coverage: Vec<u32>,
}
impl WeightedGraph {
    fn new(p: &Params, backbone: &[u8]) -> Result<Self> {
        let mut this = Self {
            graph: Graph::new(p),
            aligned: vec![vec![], vec![]],
            coverage: vec![0, 0],
        };
        let mut alignment = vec![AlignedBase {
            node: Some(0),
            base: p.encode(b'N'),
            aligned: None,
        }];
        alignment.extend(backbone.iter().map(|&b| AlignedBase {
            node: None,
            base: p.encode(b),
            aligned: None,
        }));
        this.add(0, &alignment, &vec![b'!'; backbone.len()])?;
        Ok(this)
    }
    fn add(&mut self, id: usize, alignment: &[AlignedBase], quality: &[u8]) -> Result<()> {
        let old = self.graph.nodes.len();
        self.graph.add_path(id, alignment).map_err(|e| anyhow!(e))?;
        // Alignment and the native consensus below use the weighted DAG, not
        // historical sequence paths. Take the newly added path once instead
        // of cloning it and retaining every donor's node IDs until the window
        // is dropped. crate::poa::Graph::add_path only appends to this collection.
        let (_, path) = self.graph.paths.pop().expect("just added");
        ensure!(
            quality.is_empty() || quality.len() == path.len(),
            "POA quality length differs from sequence"
        );
        self.aligned.resize(self.graph.nodes.len(), Vec::new());
        self.coverage.resize(self.graph.nodes.len(), 0);
        // Native aligned-node adjacency preserves creation order, including the
        // order in which a new substitution joins the existing column.
        for node in old..self.graph.nodes.len() {
            let parent = self.graph.nodes[node].parent;
            if parent != node {
                let previous = self.aligned[parent].clone();
                for other in previous {
                    self.aligned[other].push(node);
                    self.aligned[node].push(other);
                }
                self.aligned[parent].push(node);
                self.aligned[node].push(parent);
            }
        }
        for &node in &path {
            self.coverage[node] += 1;
        }
        for (i, pair) in path.windows(2).enumerate() {
            let weight = if quality.is_empty() {
                2
            } else {
                usize::from(quality[i].saturating_sub(33))
                    + usize::from(quality[i + 1].saturating_sub(33))
            };
            let from = pair[0];
            let to = pair[1];
            let out = self.graph.nodes[from]
                .outgoing
                .iter()
                .position(|&x| x == to)
                .expect("path edge");
            let input = self.graph.nodes[to]
                .incoming
                .iter()
                .position(|&x| x == from)
                .expect("path edge");
            self.graph.nodes[from].out_weights[out] =
                self.graph.nodes[from].out_weights[out] - 1 + weight;
            self.graph.nodes[to].in_weights[input] =
                self.graph.nodes[to].in_weights[input] - 1 + weight;
        }
        self.normalize_boundaries();
        self.sort()?;
        Ok(())
    }
    fn normalize_boundaries(&mut self) {
        for node in &mut self.graph.nodes {
            for i in (0..node.incoming.len()).rev() {
                if node.incoming[i] < 2 {
                    node.incoming.remove(i);
                    node.in_weights.remove(i);
                }
            }
            for i in (0..node.outgoing.len()).rev() {
                if node.outgoing[i] < 2 {
                    node.outgoing.remove(i);
                    node.out_weights.remove(i);
                }
            }
        }
        self.graph.nodes[0].outgoing.clear();
        self.graph.nodes[0].out_weights.clear();
        self.graph.nodes[1].incoming.clear();
        self.graph.nodes[1].in_weights.clear();
        for id in 2..self.graph.nodes.len() {
            if self.graph.nodes[id].incoming.is_empty() {
                self.graph.nodes[0].outgoing.push(id);
                self.graph.nodes[0].out_weights.push(0);
                self.graph.nodes[id].incoming.push(0);
                self.graph.nodes[id].in_weights.push(0);
            }
            if self.graph.nodes[id].outgoing.is_empty() {
                self.graph.nodes[1].incoming.push(id);
                self.graph.nodes[1].in_weights.push(0);
                self.graph.nodes[id].outgoing.push(1);
                self.graph.nodes[id].out_weights.push(0);
            }
        }
    }
    fn native_order(&self) -> Result<Vec<usize>> {
        let n = self.graph.nodes.len();
        let mut marks = vec![0u8; n];
        let mut ignored = vec![false; n];
        let mut order = Vec::with_capacity(n - 2);
        // A mostly linear window starts one DFS for almost every node. Reuse
        // its stack rather than allocating a one-element Vec for each start.
        let mut stack = Vec::new();
        for id in 2..n {
            if marks[id] != 0 {
                continue;
            }
            stack.push(id);
            while let Some(&current) = stack.last() {
                let mut valid = true;
                if marks[current] != 2 {
                    for &previous in &self.graph.nodes[current].incoming {
                        if previous >= 2 && marks[previous] != 2 {
                            stack.push(previous);
                            valid = false;
                        }
                    }
                    if !ignored[current] {
                        for &other in &self.aligned[current] {
                            if marks[other] != 2 {
                                stack.push(other);
                                ignored[other] = true;
                                valid = false;
                            }
                        }
                    }
                    ensure!(
                        valid || marks[current] != 1,
                        "cyclic POA substitution columns"
                    );
                    if valid {
                        marks[current] = 2;
                        if !ignored[current] {
                            order.push(current);
                            order.extend(&self.aligned[current]);
                        }
                    } else {
                        marks[current] = 1;
                    }
                }
                if valid {
                    stack.pop();
                }
            }
        }
        Ok(order)
    }
    fn sort(&mut self) -> Result<()> {
        let mut order = vec![0];
        order.extend(self.native_order()?);
        order.push(1);
        for (rank, &id) in order.iter().enumerate() {
            self.graph.nodes[id].rank = rank;
        }
        self.graph.rank = order;
        Ok(())
    }
    fn align(
        &self,
        p: &Params,
        sequence: &[u8],
        bounds: Option<(usize, usize)>,
    ) -> Result<Vec<AlignedBase>> {
        if let Some((begin, end)) = bounds {
            ensure!(
                begin + 2 < self.graph.nodes.len() && end + 2 < self.graph.nodes.len(),
                "POA subgraph outside original backbone"
            );
            let mut included = vec![false; self.graph.nodes.len()];
            let mut stack = vec![end + 2];
            while let Some(id) = stack.pop() {
                if id >= begin + 2 && !included[id] {
                    included[id] = true;
                    stack.extend(
                        self.graph.nodes[id]
                            .incoming
                            .iter()
                            .copied()
                            .filter(|&x| x >= 2),
                    );
                    stack.extend(&self.aligned[id]);
                }
            }
            let mut sub = Graph::new(p);
            let mut mapping = vec![0, 1];
            let mut inverse = vec![None; included.len()];
            for (id, &keep) in included.iter().enumerate().skip(2) {
                if keep {
                    let new = sub.add_node(self.graph.nodes[id].base);
                    mapping.push(id);
                    inverse[id] = Some(new);
                }
            }
            for &id in mapping.iter().skip(2) {
                let new = inverse[id].unwrap();
                let old = &self.graph.nodes[id];
                sub.nodes[new].incoming = old.incoming.iter().filter_map(|&x| inverse[x]).collect();
                sub.nodes[new].in_weights = old
                    .incoming
                    .iter()
                    .zip(&old.in_weights)
                    .filter_map(|(&x, &w)| inverse[x].map(|_| w))
                    .collect();
                sub.nodes[new].outgoing = old.outgoing.iter().filter_map(|&x| inverse[x]).collect();
                sub.nodes[new].out_weights = old
                    .outgoing
                    .iter()
                    .zip(&old.out_weights)
                    .filter_map(|(&x, &w)| inverse[x].map(|_| w))
                    .collect();
                let parent = old.parent;
                sub.nodes[new].parent = inverse[parent].unwrap_or(new);
                sub.nodes[new].aligned = old
                    .aligned
                    .iter()
                    .map(|&x| x.and_then(|id| inverse[id]))
                    .collect();
                if sub.nodes[new].incoming.is_empty() {
                    sub.nodes[new].incoming.push(0);
                    sub.nodes[new].in_weights.push(0);
                    sub.nodes[0].outgoing.push(new);
                    sub.nodes[0].out_weights.push(0);
                }
                if sub.nodes[new].outgoing.is_empty() {
                    sub.nodes[new].outgoing.push(1);
                    sub.nodes[new].out_weights.push(0);
                    sub.nodes[1].incoming.push(new);
                    sub.nodes[1].in_weights.push(0);
                }
            }
            sub.rank = std::iter::once(0)
                .chain(self.graph.rank.iter().filter_map(|&x| inverse[x]))
                .chain(std::iter::once(1))
                .collect();
            for (rank, &id) in sub.rank.iter().enumerate() {
                sub.nodes[id].rank = rank;
            }
            let mut alignment = exact::poa(
                p,
                &sub,
                0,
                1,
                sequence,
                false,
                sequence.len() + sub.nodes.len(),
            )
            .map_err(|e| anyhow!(e))?;
            for item in &mut alignment {
                item.node = item.node.map(|x| mapping[x]);
                item.aligned = item.aligned.map(|x| mapping[x]);
            }
            Ok(alignment)
        } else {
            exact::poa(
                p,
                &self.graph,
                0,
                1,
                sequence,
                false,
                sequence.len() + self.graph.nodes.len(),
            )
            .map_err(|e| anyhow!(e))
        }
    }
    fn consensus(&self, p: &Params) -> Result<(Vec<u8>, Vec<u32>)> {
        // Every add finishes with sort(), whose internal order is precisely
        // native_order(). Neither alignment nor consensus mutates that order.
        let order = &self.graph.rank[1..self.graph.rank.len() - 1];
        if order.is_empty() {
            return Ok((vec![], vec![]));
        }
        let mut previous = vec![None; self.graph.nodes.len()];
        let mut scores = vec![-1i64; self.graph.nodes.len()];
        let mut maximum = None;
        self.bundle(order, 0, false, &mut previous, &mut scores, &mut maximum);
        let mut max = maximum.expect("nonempty POA");
        while self.graph.nodes[max].outgoing.iter().any(|&x| x >= 2) {
            for &next in &self.graph.nodes[max].outgoing {
                if next >= 2 {
                    for &parent in &self.graph.nodes[next].incoming {
                        if parent >= 2 && parent != max {
                            scores[parent] = -1;
                        }
                    }
                }
            }
            let rank = order.iter().position(|&x| x == max).unwrap();
            maximum = None;
            self.bundle(
                order,
                rank + 1,
                true,
                &mut previous,
                &mut scores,
                &mut maximum,
            );
            max = maximum.ok_or_else(|| anyhow!("POA branch completion failed"))?;
        }
        let mut ids = vec![max];
        while let Some(parent) = previous[max] {
            ids.push(parent);
            max = parent;
        }
        ids.reverse();
        let sequence = ids
            .iter()
            .map(|&id| p.decode(self.graph.nodes[id].base))
            .collect();
        let coverage = ids
            .iter()
            .map(|&id| {
                self.coverage[id]
                    + self.aligned[id]
                        .iter()
                        .map(|&x| self.coverage[x])
                        .sum::<u32>()
            })
            .collect();
        Ok((sequence, coverage))
    }
    fn bundle(
        &self,
        order: &[usize],
        start: usize,
        completion: bool,
        previous: &mut [Option<usize>],
        scores: &mut [i64],
        maximum: &mut Option<usize>,
    ) {
        for &id in &order[start..] {
            if completion {
                scores[id] = -1;
                previous[id] = None;
            }
            for (&parent, &weight) in self.graph.nodes[id]
                .incoming
                .iter()
                .zip(&self.graph.nodes[id].in_weights)
            {
                if parent < 2 || (completion && scores[parent] == -1) {
                    continue;
                }
                let weight = weight as i64;
                if scores[id] < weight
                    || (scores[id] == weight
                        && previous[id].is_some_and(|old| scores[old] <= scores[parent]))
                {
                    scores[id] = weight;
                    previous[id] = Some(parent);
                }
            }
            if let Some(parent) = previous[id] {
                scores[id] += scores[parent];
            }
            if maximum.is_none_or(|old| scores[old] < scores[id]) {
                *maximum = Some(id);
            }
        }
    }
}

pub fn trim_consensus(sequence: &[u8], coverage: &[u32], donors: usize, last: bool) -> Vec<u8> {
    let mut threshold = (donors / 2) as u32;
    let mut trimmed = Vec::new();
    loop {
        let begin = coverage
            .iter()
            .position(|&x| x >= threshold)
            .unwrap_or(sequence.len());
        let end = coverage.iter().rposition(|&x| x >= threshold);
        if let Some(end) = end
            && begin < end
        {
            trimmed = sequence[begin..=end].to_vec();
        }
        if last || trimmed.len() > 400 {
            return trimmed;
        }
        threshold += 1;
        if threshold as usize > donors {
            return sequence.to_vec();
        }
    }
}

/// Replay one source window. Sorting, partial endpoints, Phred weights, native
/// heaviest-bundle consensus and donor-count trimming follow the pinned source.
pub fn polish_window(backbone: &[u8], donors: &mut [Window], last: bool) -> Result<Vec<u8>> {
    if donors.len() < 2 {
        return Ok(backbone.to_vec());
    }
    sort_native_donors(donors, |w| (w.start, w.hash()));
    polish_ordered_window(backbone, donors, last)
}

// Both callers use the same native (start, hash) sort, including equal keys.
// Keeping the kernel separate lets recruited donors reuse immutable keys.
fn polish_ordered_window(backbone: &[u8], donors: &[Window], last: bool) -> Result<Vec<u8>> {
    if donors.len() < 2 {
        return Ok(backbone.to_vec());
    }
    if let Some(sequence) = exact_linear_consensus(backbone, donors, last) {
        return Ok(sequence);
    }
    let p = parameters();
    let mut graph = WeightedGraph::new(&p, backbone)?;
    let offset = backbone.len() / 100;
    for (id, window) in donors.iter().enumerate() {
        let bounds = if window.start < offset && window.end > backbone.len() - offset {
            None
        } else {
            Some((window.start, window.end))
        };
        let alignment = graph.align(&p, &window.sequence, bounds)?;
        graph.add(id + 1, &alignment, &window.quality)?;
    }
    let (sequence, coverage) = graph.consensus(&p)?;
    Ok(trim_consensus(&sequence, &coverage, donors.len(), last))
}

/// No substitution or indel can enter the POA when every donor is exactly its
/// full-length ungapped backbone. Its DAG therefore remains the original
/// single path regardless of quality weights. Reproduce the observed-node
/// coverage and the same donor-count trimming without constructing/aligning a
/// graph. Partial/repeated-slice placement stays in the general POA kernel.
fn exact_linear_consensus(backbone: &[u8], donors: &[Window], last: bool) -> Option<Vec<u8>> {
    if backbone.is_empty()
        || !donors.iter().all(|w| {
            w.start == 0
                && w.end == backbone.len() - 1
                && w.sequence.as_slice() == backbone
                && (w.quality.is_empty() || w.quality.len() == w.sequence.len())
        })
    {
        return None;
    }
    let coverage = vec![donors.len() as u32 + 1; backbone.len()];
    Some(trim_consensus(backbone, &coverage, donors.len(), last))
}

fn mappable_length(m: &Mapping, read_length: usize) -> usize {
    (m.query_end - m.query_start).max(m.target_end - m.target_start)
        + m.query_start.min(m.target_start)
        + (read_length - m.query_end).min(m.target_len - m.target_end)
}
fn mapping_score(m: &Mapping, read_length: usize) -> f32 {
    (m.query_end - m.query_start).min(m.target_end - m.target_start) as f32
        * (m.matches as f64 / mappable_length(m, read_length).max(1) as f64) as f32
}
fn overlaps_query(a: &Mapping, b: &Mapping) -> bool {
    // Native Alignment endpoints are u32. Its subtraction also makes disjoint
    // query fragments compete during polishing arbitration. Preserve that
    // defined unsigned behavior; signed subtraction admits extra donors.
    (a.query_start >= b.query_start && a.query_end <= b.query_end)
        || (a.query_start <= b.query_start && a.query_end >= b.query_end)
        || (a.query_start >= b.query_start
            && (b.query_end as u32).wrapping_sub(a.query_start as u32) > 500)
        || (a.query_end <= b.query_end
            && (a.query_end as u32).wrapping_sub(b.query_start as u32) > 500)
}
/// Native forward-only maximal-mapping and overlapping-query arbitration.
pub fn select_mappings(mappings: Vec<Mapping>, read_length: usize) -> Vec<Mapping> {
    let mut selected: Vec<Mapping> = Vec::new();
    for mapping in mappings {
        if mapping.strand == Strand::Reverse
            || !((mapping.query_start < 300 || mapping.target_start < 300)
                && (mapping.query_end + 300 > read_length
                    || mapping.target_end + 300 > mapping.target_len))
        {
            continue;
        }
        let score = mapping_score(&mapping, read_length);
        if selected
            .iter()
            .any(|old| overlaps_query(&mapping, old) && score < mapping_score(old, read_length))
        {
            continue;
        }
        let has_overlap = selected.iter().any(|old| overlaps_query(&mapping, old));
        let previous = selected.len();
        selected.retain(|old| {
            !(overlaps_query(&mapping, old) && score > mapping_score(old, read_length))
        });
        if selected.len() < previous || !has_overlap {
            selected.push(mapping);
        }
    }
    selected
}
// Only these coordinates are needed after forward-only mapping arbitration.
// Spooling them lets the mapper index be destroyed before donor windows grow.
#[derive(Serialize, Deserialize)]
struct MappedSpan {
    target_id: usize,
    target_len: usize,
    query_start: usize,
    query_end: usize,
    target_start: usize,
    target_end: usize,
}
impl From<&Mapping> for MappedSpan {
    fn from(mapping: &Mapping) -> Self {
        Self {
            target_id: mapping.target_id,
            target_len: mapping.target_len,
            query_start: mapping.query_start,
            query_end: mapping.query_end,
            target_start: mapping.target_start,
            target_end: mapping.target_end,
        }
    }
}

/// Collect native inclusive-backbone window fragments from one retained map.
pub fn collect_windows(
    mapping: &Mapping,
    sequence: &[u8],
    quality: &[u8],
    reference: &[u8],
) -> Result<Vec<(usize, Window)>> {
    collect_span_windows(&MappedSpan::from(mapping), sequence, quality, reference)
}

// Eligibility and selection keys are fixed while the oriented source batch
// is alive; retained windows need only immutable original-read coordinates.
#[derive(Clone, Copy)]
struct WindowCoordinates {
    query_start: usize,
    query_end: usize,
    start: usize,
    end: usize,
    score: f32,
    hash: u64,
}

fn collect_span_windows(
    mapping: &MappedSpan,
    sequence: &[u8],
    quality: &[u8],
    reference: &[u8],
) -> Result<Vec<(usize, Window)>> {
    Ok(
        collect_span_coordinates(mapping, sequence, quality, reference)?
            .into_iter()
            .map(|(index, span)| {
                (
                    index,
                    Window {
                        sequence: sequence[span.query_start..span.query_end].to_vec(),
                        quality: if quality.is_empty() {
                            Vec::new()
                        } else {
                            quality[span.query_start..span.query_end].to_vec()
                        },
                        start: span.start,
                        end: span.end,
                        score: span.score,
                    },
                )
            })
            .collect(),
    )
}

fn collect_span_coordinates(
    mapping: &MappedSpan,
    sequence: &[u8],
    quality: &[u8],
    reference: &[u8],
) -> Result<Vec<(usize, WindowCoordinates)>> {
    let query = &sequence[mapping.query_start..mapping.query_end];
    let target = &reference[mapping.target_start..mapping.target_end];
    if query.is_empty() || target.is_empty() {
        return Ok(Vec::new());
    }
    // No alignment can contain more exact matches than the shorter span.
    // Apply the existing identity test to that upper bound before traceback.
    // Mapping coverage was recorded separately and remains unchanged.
    let mappable = ((mapping.query_end - mapping.query_start)
        .max(mapping.target_end - mapping.target_start)
        + mapping.query_start.min(mapping.target_start)
        + (sequence.len() - mapping.query_end).min(mapping.target_len - mapping.target_end))
    .max(1);
    let identity_upper = (query.len().min(target.len()) as f64 / mappable as f64) as f32;
    if identity_upper < 0.9_f32 {
        return Ok(Vec::new());
    }
    let cigar = edit::align(query, target)?;
    let (mut q, mut t, mut matches) = (0usize, 0usize, 0usize);
    for &(length, op) in &cigar {
        match op {
            b'M' | b'=' | b'X' => {
                matches += (0..length)
                    .filter(|&i| query[q + i] == target[t + i])
                    .count();
                q += length;
                t += length;
            }
            b'I' => q += length,
            b'D' => t += length,
            _ => unreachable!(),
        }
    }
    let identity = (matches as f64 / mappable as f64) as f32;
    if identity < 0.9 {
        return Ok(Vec::new());
    }
    let points = window_points(
        &cigar,
        mapping.query_start,
        mapping.target_start,
        mapping.target_end,
    );
    let mut result = Vec::new();
    for (begin, end) in points {
        // The source rejects the final fragment when its exclusive query end
        // equals read length; preserve that boundary test for parity.
        if begin.1 >= sequence.len() || end.1 >= sequence.len() {
            break;
        }
        if end.1 - begin.1 < 10 {
            continue;
        }
        if !quality.is_empty() {
            let average = quality[begin.1..end.1]
                .iter()
                .map(|&q| u64::from(q.saturating_sub(33)))
                .sum::<u64>() as f64
                / (end.1 - begin.1) as f64;
            if average < 10.0 {
                continue;
            }
        }
        let index = begin.0 / 500;
        let offset = index * 500;
        result.push((
            index,
            WindowCoordinates {
                query_start: begin.1,
                query_end: end.1,
                start: begin.0 - offset,
                end: end.0 - offset - 1,
                score: identity,
                hash: window_hash(
                    &sequence[begin.1..end.1],
                    if quality.is_empty() {
                        &[]
                    } else {
                        &quality[begin.1..end.1]
                    },
                ),
            },
        ));
    }
    Ok(result)
}

type WindowPoint = ((usize, usize), (usize, usize));

/// Traverse alignment runs and 500 bp boundaries rather than every aligned
/// nucleotide. Coordinates deliberately retain the native inclusive endpoint
/// convention, including a deletion ending a window before its next match.
fn window_points(
    cigar: &[(usize, u8)],
    query_start: usize,
    target_start: usize,
    target_end: usize,
) -> Vec<WindowPoint> {
    let mut next = Some(((target_start / 500 + 1) * 500 - 1).min(target_end - 1));
    let (mut q, mut t) = (query_start as i64 - 1, target_start as i64 - 1);
    let mut first = None;
    let mut last = (0, 0);
    let mut points = Vec::with_capacity((target_end - target_start).div_ceil(500) + 1);
    for &(length, op) in cigar {
        if op == b'I' {
            q += length as i64;
            continue;
        }
        debug_assert!(matches!(op, b'M' | b'=' | b'X' | b'D'));
        let mut remaining = length;
        while remaining > 0 {
            let step = next
                .map_or(remaining, |end| (end as i64 - t) as usize)
                .min(remaining);
            debug_assert!(step > 0);
            if op != b'D' {
                first.get_or_insert(((t + 1) as usize, (q + 1) as usize));
                q += step as i64;
            }
            t += step as i64;
            remaining -= step;
            if op != b'D' {
                last = ((t + 1) as usize, (q + 1) as usize);
            }
            if next == Some(t as usize) {
                if let Some(begin) = first.take() {
                    points.push((begin, last));
                }
                next = if t as usize == target_end - 1 {
                    None
                } else {
                    Some((t as usize + 500).min(target_end - 1))
                };
            }
        }
    }
    points
}

#[derive(Default)]
struct CollectedRead {
    intervals: Vec<(usize, usize, usize)>,
    candidates: Vec<(usize, usize, RankedWindow)>,
}

fn collect_read_mappings(
    read_id: usize,
    reverse: bool,
    selected: &[MappedSpan],
    sequence: &[u8],
    quality: &[u8],
    references: &[&[u8]],
) -> Result<CollectedRead> {
    let mut output = CollectedRead::default();
    for mapping in selected {
        let target = mapping.target_id;
        let Some(reference) = references.get(target) else {
            continue;
        };
        output
            .intervals
            .push((target, mapping.target_start, mapping.target_end));
        output.candidates.extend(
            collect_span_coordinates(mapping, sequence, quality, reference)?
                .into_iter()
                .map(|(index, span)| (target, index, RankedWindow::new(read_id, reverse, span))),
        );
    }
    Ok(output)
}

// Retained panels own only immutable source spans, never donor DNA or quality
// bodies. Query coordinates refer to the recruitment-oriented original read;
// the forward-only mapper arbitration introduces no additional strand XOR.
#[derive(Clone, Copy)]
struct RankedWindow {
    read_id: usize,
    query_start: usize,
    query_end: usize,
    start: usize,
    end: usize,
    hash: u64,
    score: f32,
    reverse: bool,
}
impl RankedWindow {
    fn new(read_id: usize, reverse: bool, span: WindowCoordinates) -> Self {
        Self {
            read_id,
            query_start: span.query_start,
            query_end: span.query_end,
            start: span.start,
            end: span.end,
            hash: span.hash,
            score: span.score,
            reverse,
        }
    }
    fn distance(&self) -> usize {
        (self.query_end - self.query_start).abs_diff(500)
    }
    fn materialize(self, store: &ReadStore, cache: &DonorReadCache) -> Result<Window> {
        let (sequence, quality) = cache.materialize(
            store,
            self.read_id,
            self.query_start,
            self.query_end,
            self.reverse,
        )?;
        Ok(Window {
            sequence,
            quality,
            start: self.start,
            end: self.end,
            score: self.score,
        })
    }
}

fn index_window(windows: &mut Vec<RankedWindow>, candidate: RankedWindow) {
    let distance = candidate.distance();
    let hash = candidate.hash;
    // Eligibility and hashes were fixed before the decoded source batch ended.
    // Native maxWindowCopies=100 reserves one copy for the backbone.
    if windows.len() < 99 {
        windows.push(candidate);
        return;
    }
    let worst_incomplete = windows
        .iter()
        .enumerate()
        .filter(|(_, w)| w.distance() >= distance && w.distance() > 10)
        .max_by_key(|(i, w)| (w.distance(), w.hash, std::cmp::Reverse(*i)))
        .map(|(i, _)| i);
    if let Some(i) = worst_incomplete {
        let previous = windows[i].distance();
        if previous != distance || hash < windows[i].hash {
            windows[i] = candidate;
        }
    } else if distance <= 10 {
        let worst = windows
            .iter()
            .enumerate()
            .min_by(|(a, x), (b, y)| {
                x.score
                    .total_cmp(&y.score)
                    .then_with(|| y.hash.cmp(&x.hash))
                    .then(a.cmp(b))
            })
            .map(|(i, _)| i)
            .unwrap();
        if candidate.score > windows[worst].score
            || (candidate.score == windows[worst].score && hash < windows[worst].hash)
        {
            windows[worst] = candidate;
        }
    }
}

fn polish_ranked_window(
    backbone: &[u8],
    mut ranked: Vec<RankedWindow>,
    last: bool,
    store: &ReadStore,
    read_cache: &DonorReadCache,
) -> Result<(Vec<Window>, Vec<u8>)> {
    sort_native_donors(&mut ranked, |w| (w.start, w.hash));
    let donors: Vec<_> = ranked
        .into_iter()
        .map(|window| window.materialize(store, read_cache))
        .collect::<Result<_>>()?;
    let sequence = polish_ordered_window(backbone, &donors, last)?;
    Ok((donors, sequence))
}

/// Two source-equivalent remapping/window passes within the native recruited
/// read partitions. Read DNA is streamed from the packed store in bounded batches.
pub fn polish(
    pieces: &mut Vec<BaseSpacePiece>,
    store: &ReadStore,
    recruitments: &[ReadPlacement],
    partitions: &[ReadPartition],
    config: &PolishConfig,
    scratch: &Path,
) -> Result<PolishStats> {
    polish_inner(
        pieces,
        store,
        recruitments,
        partitions,
        config,
        scratch,
        |_, _, _, _, _, _| {},
    )
}

/// Optional differential observer; production calls use an allocation-free no-op.
pub fn polish_observed<F>(
    pieces: &mut Vec<BaseSpacePiece>,
    store: &ReadStore,
    recruitments: &[ReadPlacement],
    partitions: &[ReadPartition],
    config: &PolishConfig,
    scratch: &Path,
    observer: F,
) -> Result<PolishStats>
where
    F: Fn(usize, usize, usize, &[u8], &[Window], &[u8]) + Sync,
{
    polish_inner(
        pieces,
        store,
        recruitments,
        partitions,
        config,
        scratch,
        observer,
    )
}

fn polish_inner<F>(
    pieces: &mut Vec<BaseSpacePiece>,
    store: &ReadStore,
    recruitments: &[ReadPlacement],
    partitions: &[ReadPartition],
    config: &PolishConfig,
    scratch: &Path,
    observer: F,
) -> Result<PolishStats>
where
    F: Fn(usize, usize, usize, &[u8], &[Window], &[u8]) + Sync,
{
    ensure!(
        config.memory_gb > 0 && config.batch_bases > 0,
        "invalid polishing memory budget"
    );
    let orientation: HashMap<_, _> = recruitments
        .iter()
        .map(|p| (p.read_id, p.reverse))
        .collect();
    // The cap covers retained decoded source bodies and cache metadata. It
    // excludes in-flight reads and active donor panels. Four pipeline cohorts
    // can retain these caches simultaneously, for a total of at most 32 MiB.
    let read_cache_bytes = (config.memory_gb.saturating_mul(1usize << 30) / 256).min(8 * (1 << 20));
    let read_cache = DonorReadCache::new(read_cache_bytes);
    let mut stats = PolishStats {
        passes: 2,
        partitions: partitions.len(),
        ..PolishStats::default()
    };
    for (partition_id, partition) in partitions.iter().enumerate() {
        for pass in 0..2 {
            let active: Vec<_> = partition
                .piece_ids
                .iter()
                .copied()
                .filter(|&id| !pieces[id].contig.sequence.is_empty())
                .collect();
            if active.is_empty() {
                continue;
            }
            log::debug!(
                "Native polishing panel {}/{}, pass {}/2: {} contigs, {} reads",
                partition_id + 1,
                partitions.len(),
                pass + 1,
                active.len(),
                partition.read_ids.len(),
            );
            let records: Vec<_> = active
                .iter()
                .map(|&id| {
                    (
                        pieces[id].contig.id.as_str(),
                        pieces[id].contig.sequence.as_slice(),
                    )
                })
                .collect();
            let mut mapper = Aligner::builder(if config.nanopore {
                Preset::MapOnt
            } else {
                Preset::MapHifi
            })
            .cigar(false)
            .from_borrowed_seqs(&records)?;
            drop(records);
            mapper.options_mut().chaining.min_chain_score = 500;
            std::fs::create_dir_all(scratch)?;
            let mut mapping_spool = BufWriter::new(tempfile::tempfile_in(scratch)?);
            let mut cursor = 0;
            while cursor < partition.read_ids.len() {
                let batch_start = cursor;
                let mut bases = 0;
                while cursor < partition.read_ids.len()
                    && (bases < config.batch_bases || cursor == batch_start)
                {
                    bases += store.read_length(partition.read_ids[cursor])?;
                    cursor += 1;
                }
                // Quality is irrelevant to mapping; decode it only in the
                // later donor-extraction phase after releasing the index.
                let batch = partition.read_ids[batch_start..cursor]
                    .par_iter()
                    .map(|&read_id| -> Result<_> {
                        let (_, mut sequence) = store.get(read_id)?;
                        if orientation.get(&read_id) == Some(&true) {
                            sequence = crate::io::reverse_complement(&sequence);
                        }
                        Ok(sequence)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mapped = batch
                    .par_iter()
                    .map_init(MappingSession::default, |session, sequence| {
                        // Native passes qname=nullptr. Keep identical mapper
                        // options, query bytes and ordered arbitration.
                        let result = mapper.map_seq_with_session("", sequence, session);
                        select_mappings(result.mappings, sequence.len())
                            .iter()
                            .filter(|mapping| mapping.target_id < active.len())
                            .map(MappedSpan::from)
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                stats.reads_mapped += batch.len();
                for mappings in mapped {
                    bincode::serialize_into(&mut mapping_spool, &mappings)?;
                }
            }
            drop(mapper);
            mapping_spool.flush()?;
            let mut mapping_file = mapping_spool.into_inner()?;
            mapping_file.rewind()?;
            let mut mapping_spool = BufReader::new(mapping_file);
            let mut windows: Vec<Vec<Vec<RankedWindow>>> = active
                .par_iter()
                .map(|&id| vec![Vec::new(); pieces[id].contig.sequence.len().div_ceil(500)])
                .collect();
            let mut coverage_sum = vec![0u64; active.len()];
            let references: Vec<&[u8]> = active
                .iter()
                .map(|&id| pieces[id].contig.sequence.as_slice())
                .collect();
            let mut cursor = 0;
            while cursor < partition.read_ids.len() {
                let batch_start = cursor;
                let mut bases = 0;
                while cursor < partition.read_ids.len()
                    && (bases < config.batch_bases || cursor == batch_start)
                {
                    let read_id = partition.read_ids[cursor];
                    bases += store.read_length(read_id)?;
                    cursor += 1;
                }
                let batch = partition.read_ids[batch_start..cursor]
                    .par_iter()
                    .map(|&read_id| -> Result<_> {
                        let (_, mut sequence, quality) = store.get_with_quality(read_id)?;
                        let mut quality = quality.unwrap_or_default();
                        if orientation.get(&read_id) == Some(&true) {
                            sequence = crate::io::reverse_complement(&sequence);
                            quality.reverse();
                        }
                        Ok((read_id, sequence, quality))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mappings: Vec<Vec<MappedSpan>> = (0..batch.len())
                    .map(|_| bincode::deserialize_from(&mut mapping_spool))
                    .collect::<std::result::Result<_, _>>()?;
                let mapped = batch
                    .par_iter()
                    .zip(mappings.par_iter())
                    .map(|((read_id, sequence, quality), selected)| -> Result<_> {
                        let collected = collect_read_mappings(
                            *read_id,
                            orientation.get(read_id) == Some(&true),
                            selected,
                            sequence,
                            quality,
                            &references,
                        )?;
                        Ok((*read_id, collected))
                    })
                    .collect::<Result<Vec<_>>>()?;
                // Bucket in the unchanged source-read/mapping order. Only
                // different targets are independent; never reorder candidates
                // competing for the same 99-copy panel. Buckets live for this
                // input batch, bounding transient metadata by batch_bases.
                let mut by_target: Vec<Vec<(usize, RankedWindow)>> =
                    (0..active.len()).map(|_| Vec::new()).collect();
                for (_read_id, collected) in mapped {
                    let CollectedRead {
                        intervals,
                        candidates,
                    } = collected;
                    stats.accepted_alignments += intervals.len();
                    for (target, begin, end) in intervals {
                        let length = pieces[active[target]].contig.sequence.len();
                        if length >= 160 {
                            coverage_sum[target] +=
                                end.min(length - 75).saturating_sub(begin.max(75)) as u64;
                        }
                    }
                    for (target, index, window) in candidates {
                        by_target[target].push((index, window));
                    }
                }
                windows
                    .par_iter_mut()
                    .zip(by_target.into_par_iter())
                    .for_each(|(target_windows, candidates)| {
                        for (index, window) in candidates {
                            if let Some(panel) = target_windows.get_mut(index) {
                                index_window(panel, window);
                            }
                        }
                    });
            }
            drop(mapping_spool);
            drop(references);
            log::debug!(
                "Native polishing panel mapping complete; computing {} windows across {} contigs with {} workers",
                windows.iter().map(Vec::len).sum::<usize>(),
                active.len(),
                rayon::current_num_threads()
            );
            // At most two targets per worker hold uncommitted consensus DNA.
            // Results retain the original target and donor order.
            let target_batch_size = rayon::current_num_threads().saturating_mul(2).max(1);
            let mut targets = windows.into_iter().enumerate();
            loop {
                let batch: Vec<_> = targets.by_ref().take(target_batch_size).collect();
                if batch.is_empty() {
                    break;
                }
                let polished = batch
                    .into_par_iter()
                    .map(|(local, target_windows)| -> Result<_> {
                        let id = active[local];
                        let mut stats = PolishStats::default();
                        let original = &pieces[id].contig.sequence;
                        let original_bases = original.len();
                        let coverage = if original.len() < 160 {
                            1.0
                        } else {
                            f64::from((coverage_sum[local] as f64 / original.len() as f64) as f32)
                        };
                        stats.donor_windows += target_windows.iter().map(Vec::len).sum::<usize>();
                        stats.polished_windows +=
                            target_windows.iter().filter(|w| w.len() >= 2).count();
                        let last = target_windows.len() - 1;
                        let sequences = target_windows
                            .into_par_iter()
                            .enumerate()
                            .map(|(index, ranked)| {
                                let backbone =
                                    &original[index * 500..original.len().min((index + 1) * 500)];
                                let (donors, sequence) = polish_ranked_window(
                                    backbone,
                                    ranked,
                                    index == last,
                                    store,
                                    &read_cache,
                                )?;
                                observer(pass, id, index, backbone, &donors, &sequence);
                                Ok(sequence)
                            })
                            .collect::<Result<Vec<_>>>()?;
                        let sequence: Vec<_> = sequences.into_iter().flatten().collect();
                        let remove = coverage <= 1.0
                            || sequence.len() < config.min_contig_length
                            || (sequence.len() < 7500 && coverage < 4.0);
                        let mut removed = None;
                        let sequence = if remove {
                            stats.removed_input_bases += original_bases;
                            let short_low_depth = sequence.len() < 7500 && coverage < 4.0;
                            let below_minimum = sequence.len() < config.min_contig_length;
                            stats.removed_short_low_depth_contigs += usize::from(short_low_depth);
                            stats.removed_coverage_le_one_contigs += usize::from(coverage <= 1.0);
                            stats.removed_below_minimum_length_contigs +=
                                usize::from(below_minimum);
                            removed = Some((original_bases, short_low_depth, below_minimum));
                            Vec::new()
                        } else {
                            sequence
                        };
                        Ok(PolishedTarget {
                            local,
                            sequence,
                            coverage,
                            statistics: stats,
                            removed,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                for result in polished {
                    let id = active[result.local];
                    record_target_statistics(&mut stats, &result.statistics);
                    if let Some((original_bases, short_low_depth, below_minimum)) = result.removed {
                        log::debug!(
                            "Polishing removed {}: {} input bases, assigned depth {:.3}, short low-depth={}, below minimum={}",
                            pieces[id].contig.id,
                            original_bases,
                            result.coverage,
                            short_low_depth,
                            below_minimum
                        );
                    }
                    pieces[id].contig.coverage = result.coverage;
                    pieces[id].contig.sequence = result.sequence;
                }
            }
        }
    }
    stats.removed_contigs = pieces
        .iter()
        .filter(|p| p.contig.sequence.is_empty())
        .count();
    pieces.retain(|p| !p.contig.sequence.is_empty());
    stats.output_bases = pieces.iter().map(|p| p.contig.sequence.len()).sum();
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nucleotide_consensus_matches_pinned_native_spoa() {
        // These panels failed with minipoa's support-weighted traceback. Expected
        // sequences come from the pinned C++ SPOA, not another Rust implementation.
        // Include partial spans, empty/variable qualities, repetitive DNA, both
        // trimming policies, short ties padded to normal 500bp windows and >16
        // donor panels with deliberately equal (start, hash) keys.
        let text = include_str!("testdata/native_spoa_panels.txt");
        let data = text
            .lines()
            .filter(|line| !line.starts_with('#'))
            .collect::<Vec<_>>()
            .join("\n");
        let mut input = data.split_whitespace();
        let mut cases = 0;
        while let Some(name) = input.next() {
            let backbone = input.next().unwrap().as_bytes();
            let count: usize = input.next().unwrap().parse().unwrap();
            let last = input.next().unwrap() == "1";
            let expected = input.next().unwrap().as_bytes();
            let mut donors = Vec::new();
            for _ in 0..count {
                let start = input.next().unwrap().parse().unwrap();
                let end = input.next().unwrap().parse().unwrap();
                let sequence = input.next().unwrap().as_bytes().to_vec();
                let quality = match input.next().unwrap() {
                    "-" => Vec::new(),
                    value => value.as_bytes().to_vec(),
                };
                donors.push(Window {
                    start,
                    end,
                    sequence,
                    quality,
                    score: 1.0,
                });
            }
            assert_eq!(
                polish_window(backbone, &mut donors, last).unwrap(),
                expected,
                "{name}"
            );
            cases += 1;
        }
        assert_eq!(cases, 15);
    }

    #[test]
    fn polishing_mapping_arbitration_matches_native_unsigned_intervals() {
        use crate::mapper::{Aligner, Preset, Strand};
        use super::select_mappings;

        // Obtain a valid non-exhaustive Mapping, then replay the query intervals
        // from the two real ONT reads whose extra donors exposed the mismatch.
        let mut seed = 17391u64;
        let dna: Vec<_> = (0..1000)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                b"ACGT"[(seed >> 24) as usize & 3]
            })
            .collect();
        let mapper = Aligner::builder(Preset::MapOnt)
            .cigar(false)
            .from_borrowed_seqs(&[("template", dna.as_slice())])
            .unwrap();
        let base = mapper
            .map_seq("", &dna)
            .mappings
            .into_iter()
            .find(|m| m.strand == Strand::Forward)
            .unwrap();
        let mapping = |target, start, end, matches| {
            let mut m = base.clone();
            m.target_id = target;
            m.query_start = start;
            m.query_end = end;
            m.target_start = 0;
            m.target_end = end - start;
            m.target_len = end - start;
            m.matches = matches;
            m
        };
        for (first, second, owner) in [
            (
                mapping(124, 9, 11130, 10629),
                mapping(87, 11692, 13729, 1899),
                124,
            ),
            (
                mapping(86, 2287, 13040, 8424),
                mapping(87, 13935, 14506, 543),
                86,
            ),
        ] {
            for input in [
                vec![first.clone(), second.clone()],
                vec![second.clone(), first.clone()],
            ] {
                let selected = select_mappings(input, 15000);
                assert_eq!(selected.len(), 1);
                assert_eq!(selected[0].target_id, owner);
            }
        }
        // The strict 500-base allowance is unchanged for genuinely overlapping
        // intervals; only the native unsigned disjoint-fragment behavior differs.
        let selected = select_mappings(
            vec![mapping(0, 0, 600, 550), mapping(1, 100, 700, 540)],
            1000,
        );
        assert_eq!(selected.len(), 2);
    }
}
