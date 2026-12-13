//! Literal default-mode progressive simplification from metaMDBG 62951a74.
//!
//! This module operates on compacted whole unitigs. It preserves the pinned
//! implementation's tip detachment, superbubble path scoring, f32 cutoff
//! schedule, and reverse-cutoff ANY-member output selection. The optional
//! upstream final repeat solver is outside this default-mode port.
use crate::metamdbg::UnitigGraph;
use crate::metamdbg_keys::PackedTokens;

use anyhow::{Result, ensure};
use petgraph::Direction::{Incoming, Outgoing};
use rayon::prelude::*;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct SimplifyConfig {
    pub max_tip_bp: usize,
    pub max_bubble_bp: usize,
}
impl Default for SimplifyConfig {
    fn default() -> Self {
        Self {
            max_tip_bp: 50_000,
            max_bubble_bp: 50_000,
        }
    }
}
#[derive(Clone, Debug)]
pub struct SelectedUnitig {
    /// Native linear spelling, INCLUDING closing k-1 context for circles.
    pub tokens: PackedTokens,
    pub abundance: f64,
    pub circular: bool,
    pub members: Vec<usize>,
    /// Native metadata count can differ from duplicate-suppressed spelling.
    pub nb_minimizers: usize,
}
#[derive(Clone, Debug, Default)]
pub struct SimplifyResult {
    pub selected: Vec<SelectedUnitig>,
    pub cutoffs: Vec<f64>,
    /// Native TipRemover counts detached terminal unitigs, not deleted nodes.
    pub tips_removed: usize,
    pub bubble_nodes_removed: usize,
}
struct Snapshot {
    cutoff: f32,
    offset: u64,
    count: usize,
}

fn live(graph: &UnitigGraph, handle: usize) -> bool {
    graph.nodes.get(handle / 2).is_some_and(Option::is_some)
}
fn abundance(graph: &UnitigGraph, handle: usize) -> f32 {
    graph.nodes[handle / 2].as_ref().unwrap().abundance() as f32
}
fn size(graph: &UnitigGraph, handle: usize) -> usize {
    graph.nb_minimizers(handle / 2)
}

/// TipRemover::isTipAny: isolated nodes are deliberately not tips.
fn tip_orientation(graph: &UnitigGraph, id: usize, max_length: u64) -> Option<usize> {
    graph.nodes.get(id)?.as_ref()?;
    if graph.length_bp(id) > max_length {
        return None;
    }
    [2 * id, 2 * id + 1]
        .into_iter()
        .find(|&h| !graph.has_neighbors(h, Outgoing) && graph.has_neighbors(h, Incoming))
}

/// TipComparator2: shortest, then lowest median abundance, then highest start.
fn tip_key(graph: &UnitigGraph, handle: usize) -> (usize, u32, std::cmp::Reverse<usize>, usize) {
    (
        size(graph, handle),
        abundance(graph, handle).to_bits(),
        std::cmp::Reverse(graph.start_node(handle)),
        handle / 2,
    )
}

fn remove_tips(graph: &mut UnitigGraph, max_length: u64) -> usize {
    // Store insertion-time fields exactly as the native std::set does. A merged
    // receiver can have both an old and a new entry; every pop rechecks topology.
    let mut queue = BTreeSet::new();
    for id in graph.alive_ids() {
        if let Some(h) = tip_orientation(graph, id, max_length) {
            queue.insert(tip_key(graph, h));
        }
    }
    let mut removed = 0;
    while let Some(key) = queue.pop_first() {
        let id = key.3;
        let Some(tip) = tip_orientation(graph, id, max_length) else {
            continue;
        };
        let mut predecessors = graph.neighbors(tip, Incoming);
        // TipRemover explicitly sorts this caller's predecessor vector after
        // deriving it from reverse-complement successors. Other native graph
        // traversals retain the original RC-derived order.
        predecessors.sort_unstable();
        for &predecessor in &predecessors {
            graph.remove_arc(predecessor, tip);
        }
        // Native code retains this detached unitig, including abundance>1
        // tips that can be selected from saved cutoff states.
        removed += 1;
        for predecessor in predecessors {
            if !live(graph, predecessor) {
                continue;
            }
            graph.recompact(predecessor);
            if let Some(h) = tip_orientation(graph, predecessor / 2, max_length) {
                queue.insert(tip_key(graph, h));
            }
        }
        // Native clears the tip's RC-side outgoing arcs only AFTER recompact.
        graph.clear_outgoing(2 * id);
        graph.clear_outgoing(2 * id + 1);
    }
    removed
}

/// One timestamp/state word per oriented handle, reused for every bubble
/// candidate at a fixed topology. No HashSet allocation or O(graph-size) clear
/// occurs per source. Values are disjoint visited/seen states in one epoch.
struct BubbleSearch {
    marks: Vec<u32>,
    epoch: u32,
    seen_count: usize,
    queue: VecDeque<(usize, usize)>,
}
impl BubbleSearch {
    fn new(handles: usize) -> Self {
        Self {
            marks: vec![0; handles],
            epoch: 0,
            seen_count: 0,
            queue: VecDeque::new(),
        }
    }
    fn start(&mut self, source: usize) {
        self.epoch = self.epoch.wrapping_add(4);
        if self.epoch == 0 {
            self.marks.fill(0);
            self.epoch = 4;
        }
        self.seen_count = 0;
        self.queue.clear();
        self.queue.push_back((source, 0));
    }
    fn visited(&self, handle: usize) -> bool {
        self.marks[handle] == (self.epoch | 1)
    }
    fn seen(&self, handle: usize) -> bool {
        self.marks[handle] == (self.epoch | 2)
    }
    fn visit(&mut self, handle: usize) {
        self.seen_count -= usize::from(self.seen(handle));
        self.marks[handle] = self.epoch | 1;
    }
    fn insert_seen(&mut self, handle: usize) {
        self.seen_count += usize::from(!self.seen(handle));
        self.marks[handle] = self.epoch | 2;
    }
}

/// SuperbubbleRemoverOld::isSuperbubble (FIFO, visited predecessor criterion).
fn superbubble_exit(
    graph: &UnitigGraph,
    source: usize,
    max_length: u64,
    cutoff_index: usize,
    search: &mut BubbleSearch,
) -> Option<usize> {
    search.start(source);
    while let Some((v, nb_minimizers)) = search.queue.pop_front() {
        let successors = graph.neighbors(v, Outgoing);
        if cutoff_index == 0 && successors.len() > 5 {
            return None;
        }
        if nb_minimizers as f32 * graph.spacing as f32 > max_length as f32 {
            return None;
        }
        search.visit(v);
        if successors.is_empty() {
            return None;
        }
        for &u in &successors {
            if search.visited(u) {
                return None;
            }
            search.insert_seen(u);
        }
        for u in successors {
            if graph.all_neighbors(u, Incoming, |p| search.visited(p)) {
                let contribution = size(graph, u).wrapping_sub(graph.k - 1);
                search
                    .queue
                    .push_back((u, nb_minimizers.wrapping_add(contribution)));
            }
            if search.queue.len() == 1 && search.seen_count == 1 && search.seen(search.queue[0].0) {
                let exit = search.queue[0].0;
                return (!graph.has_neighbor(exit, source, Outgoing)).then_some(exit);
            }
        }
    }
    None
}

fn bubble_interior(graph: &UnitigGraph, source: usize, exit: usize) -> Vec<usize> {
    let mut seen = HashSet::from([source, exit]);
    let mut queue = VecDeque::from([source]);
    let mut nodes = Vec::new();
    while let Some(v) = queue.pop_front() {
        for u in graph.neighbors(v, Outgoing) {
            if seen.insert(u) {
                queue.push_back(u);
                nodes.push(u);
            }
        }
    }
    nodes
}
fn reachable(graph: &UnitigGraph, source: usize, dest: usize, min_abundance: f32) -> bool {
    let mut visited = HashSet::new();
    let mut stack = vec![source];
    while let Some(v) = stack.pop() {
        if !visited.insert(v) {
            continue;
        }
        for u in graph.neighbors(v, Outgoing) {
            if u == dest {
                return true;
            }
            if abundance(graph, u) >= min_abundance {
                stack.push(u);
            }
        }
    }
    false
}

/// BellmanFord: choose the first reachable endpoint-relative abundance band,
/// then minimize negative summed constituent abundance (not a seed-local path).
fn bubble_removed(graph: &UnitigGraph, source: usize, exit: usize) -> Result<Vec<usize>> {
    let interior = bubble_interior(graph, source, exit);
    bubble_removed_with_interior(graph, source, exit, interior)
}

fn bubble_removed_with_interior(
    graph: &UnitigGraph,
    source: usize,
    exit: usize,
    interior: Vec<usize>,
) -> Result<Vec<usize>> {
    let mut vertices = interior.clone();
    vertices.push(source);
    // Compact only this bubble's handles. Native Bellman-Ford repeats the
    // same ordered arc traversal once per eligible vertex. Precomputing those
    // arcs and immutable weights removes hashing, neighbor allocations/sorts,
    // and repeated full-unitig abundance sums from every relaxation round.
    let mut handles = vertices.clone();
    let mut local: HashMap<usize, usize> =
        handles.iter().enumerate().map(|(i, &h)| (h, i)).collect();
    let exit_id = if let Some(&id) = local.get(&exit) {
        id
    } else {
        let id = handles.len();
        handles.push(exit);
        local.insert(exit, id);
        id
    };
    let source_id = local[&source];
    let mut arcs = Vec::new();
    for &u in &vertices {
        for v in graph.neighbors(u, Outgoing) {
            let target = if let Some(&id) = local.get(&v) {
                id
            } else {
                // The interior traversal normally contains all such handles.
                // Retain native distance.entry(v).or_insert(0) semantics even
                // for an endpoint omitted from the initial vertex list.
                let id = handles.len();
                handles.push(v);
                local.insert(v, id);
                id
            };
            arcs.push((local[&u], target));
        }
    }
    let abundances: Vec<_> = handles.iter().map(|&h| abundance(graph, h)).collect();
    let weights: Vec<_> = handles
        .iter()
        .map(|h| {
            -(graph.nodes[h / 2]
                .as_ref()
                .unwrap()
                .abundances
                .iter()
                .map(|&n| n as i128)
                .sum::<i128>())
        })
        .collect();
    let base = abundance(graph, source).min(abundance(graph, exit));
    for cutoff in [1.0f32, 0.75, 0.5, 0.25, 0.0] {
        let minimum = base * cutoff;
        if !reachable(graph, source, exit, minimum) {
            continue;
        }
        let mut distance = vec![0; handles.len()];
        distance[..vertices.len()].fill(i128::MAX);
        distance[source_id] = 0;
        let mut parent = vec![usize::MAX; handles.len()];
        let eligible_rounds = abundances[..vertices.len()]
            .iter()
            .filter(|&&a| a >= minimum)
            .count();
        for _ in 0..eligible_rounds {
            for &(u, v) in &arcs {
                if abundances[u] < minimum || abundances[v] < minimum {
                    continue;
                }
                let from = distance[u];
                if from != i128::MAX && from + weights[v] < distance[v] {
                    parent[v] = u;
                    distance[v] = from + weights[v];
                }
            }
        }
        let mut kept = vec![false; handles.len()];
        let mut current = exit_id;
        loop {
            ensure!(
                !kept[current],
                "native superbubble traceback contains a cycle"
            );
            kept[current] = true;
            current = parent[current];
            ensure!(
                current != usize::MAX,
                "native superbubble exit lacks a scored predecessor"
            );
            if current == source_id {
                break;
            }
        }
        return Ok(interior.into_iter().filter(|h| !kept[local[h]]).collect());
    }
    Ok(interior)
}

fn recompact_boundary(graph: &mut UnitigGraph, handles: HashSet<usize>) {
    let mut queue: Vec<_> = handles
        .into_iter()
        .filter(|&h| live(graph, h))
        .map(|h| (size(graph, h), std::cmp::Reverse(graph.start_node(h)), h))
        .collect();
    queue.sort_unstable();
    for (_, _, h) in queue {
        if live(graph, h) {
            graph.recompact(h);
        }
    }
}

// Execution budgets only: a deferred candidate is recomputed by the unchanged
// serial search/scorer. They never cap graph evidence or alter bubble policy.
const BUBBLE_PARALLEL_SCRATCH_BUDGET: usize = 128 * 1024 * 1024;
// Conservative planning allowance per live job: sparse marks<=2048,
// queue<=2048 and ordered neighbors<=4096; scorer<=256 interior vertices and
// <=4096 arcs (including reachable DFS pushes), plus<=16 retained removal
// vectors. Standard-container capacities/allocator metadata fit this allowance
// on supported64-bit targets. At most budget/job simultaneous chunks run.
// The existing graph, one serial fallback mark array and bounded persistent
// removal cache are separate unchanged costs, never multiplied by workers.
const BUBBLE_PARALLEL_JOB_BUDGET: usize = 512 * 1024;
#[derive(Clone, Copy)]
struct BubbleWorkLimits {
    min_sources: usize,
    sources_per_job: usize,
    marks: usize,
    score_nodes: usize,
    score_arcs: usize,
}
impl Default for BubbleWorkLimits {
    fn default() -> Self {
        Self {
            min_sources: 128,
            sources_per_job: 16,
            marks: 2048,
            score_nodes: 256,
            score_arcs: 4096,
        }
    }
}
struct SparseBubbleSearch {
    marks: HashMap<usize, u8>,
    queue: VecDeque<(usize, usize)>,
    seen_count: usize,
}
impl SparseBubbleSearch {
    fn new(limit: usize) -> Self {
        Self {
            marks: HashMap::with_capacity(limit),
            queue: VecDeque::with_capacity(limit),
            seen_count: 0,
        }
    }
    /// None means execution scratch is exhausted; Some(None) is a proven
    /// negative search. Deferred searches always use the native serial path.
    fn exit(
        &mut self,
        graph: &UnitigGraph,
        source: usize,
        max_length: u64,
        cutoff_index: usize,
        limit: usize,
    ) -> Option<Option<usize>> {
        self.marks.clear();
        self.queue.clear();
        self.seen_count = 0;
        if limit == 0 {
            return None;
        }
        self.queue.push_back((source, 0));
        while let Some((v, nb_minimizers)) = self.queue.pop_front() {
            let degree = graph.neighbor_count(v, Outgoing);
            if cutoff_index == 0 && degree > 5 {
                return Some(None);
            }
            if nb_minimizers as f32 * graph.spacing as f32 > max_length as f32 {
                return Some(None);
            }
            // Check before allocating the ordered successor vector.
            if degree > limit {
                return None;
            }
            if !self.marks.contains_key(&v) && self.marks.len() >= limit {
                return None;
            }
            self.seen_count -= usize::from(self.marks.get(&v) == Some(&2));
            self.marks.insert(v, 1);
            let successors = graph.neighbors(v, Outgoing);
            if successors.is_empty() {
                return Some(None);
            }
            for &u in &successors {
                match self.marks.get(&u) {
                    Some(&1) => return Some(None),
                    Some(&2) => {}
                    _ => {
                        if self.marks.len() >= limit {
                            return None;
                        }
                        self.marks.insert(u, 2);
                        self.seen_count += 1;
                    }
                }
            }
            for u in successors {
                if graph.all_neighbors(u, Incoming, |p| self.marks.get(&p) == Some(&1)) {
                    if self.queue.len() >= limit {
                        return None;
                    }
                    let contribution = size(graph, u).wrapping_sub(graph.k - 1);
                    self.queue
                        .push_back((u, nb_minimizers.wrapping_add(contribution)));
                }
                if self.queue.len() == 1
                    && self.seen_count == 1
                    && self.marks.get(&self.queue[0].0) == Some(&2)
                {
                    let exit = self.queue[0].0;
                    return Some((!graph.has_neighbor(exit, source, Outgoing)).then_some(exit));
                }
            }
        }
        Some(None)
    }
}

fn native_bubble_endpoints(
    graph: &UnitigGraph,
    source: usize,
    exit: usize,
) -> Option<(usize, usize)> {
    if exit == source ^ 1 || graph.has_neighbor(source, exit, Outgoing) {
        return None;
    }
    Some(if source < exit {
        (source, exit)
    } else {
        (exit ^ 1, source ^ 1)
    })
}

/// Preflight bounds every scorer-owned handle/vector/arc. BFS stops at exit,
/// exactly like bubble_interior; reachable() cannot leave this same interior
/// before finding exit, and its stack has at most one push per traversed arc.
fn bounded_bubble_interior(
    graph: &UnitigGraph,
    source: usize,
    exit: usize,
    limits: BubbleWorkLimits,
) -> Option<Vec<usize>> {
    if limits.score_nodes == 0 {
        return None;
    }
    let mut seen = HashSet::from([source, exit]);
    let mut queue = VecDeque::from([source]);
    let mut nodes = Vec::new();
    let mut arcs = 0usize;
    while let Some(v) = queue.pop_front() {
        arcs = arcs.checked_add(graph.neighbor_count(v, Outgoing))?;
        if arcs > limits.score_arcs {
            return None;
        }
        for u in graph.neighbors(v, Outgoing) {
            if seen.insert(u) {
                if nodes.len() >= limits.score_nodes {
                    return None;
                }
                queue.push_back(u);
                nodes.push(u);
            }
        }
    }
    Some(nodes)
}
fn bounded_bubble_score(
    graph: &UnitigGraph,
    source: usize,
    exit: usize,
    limits: BubbleWorkLimits,
) -> Result<Option<Vec<usize>>> {
    bounded_bubble_interior(graph, source, exit, limits)
        .map(|interior| bubble_removed_with_interior(graph, source, exit, interior))
        .transpose()
}

struct ScoredBubble {
    source: usize,
    exit: usize,
    removed: Option<Vec<usize>>,
}
enum BubbleCandidateWork {
    Absent,
    DeferredSearch(usize),
    Scored(ScoredBubble),
}
fn discover_bubble_work(
    graph: &UnitigGraph,
    source: usize,
    max_length: u64,
    cutoff_index: usize,
    limits: BubbleWorkLimits,
    search: &mut SparseBubbleSearch,
) -> Result<BubbleCandidateWork> {
    let Some(exit) = search.exit(graph, source, max_length, cutoff_index, limits.marks) else {
        return Ok(BubbleCandidateWork::DeferredSearch(source));
    };
    let Some((source, exit)) = exit.and_then(|exit| native_bubble_endpoints(graph, source, exit))
    else {
        return Ok(BubbleCandidateWork::Absent);
    };
    Ok(BubbleCandidateWork::Scored(ScoredBubble {
        source,
        exit,
        removed: bounded_bubble_score(graph, source, exit, limits)?,
    }))
}

fn remove_superbubbles(
    graph: &mut UnitigGraph,
    max_length: u64,
    cutoff_index: usize,
) -> Result<usize> {
    let cache_handle_limit = graph.nodes.len();
    remove_superbubbles_with_cache_limit(graph, max_length, cutoff_index, cache_handle_limit)
}

fn remove_superbubbles_with_cache_limit(
    graph: &mut UnitigGraph,
    max_length: u64,
    cutoff_index: usize,
    cache_handle_limit: usize,
) -> Result<usize> {
    remove_superbubbles_with_limits(
        graph,
        max_length,
        cutoff_index,
        cache_handle_limit,
        BubbleWorkLimits::default(),
    )
}

fn bubble_parallel_jobs(sources: usize, threads: usize, limits: BubbleWorkLimits) -> usize {
    if sources < limits.min_sources {
        return 1;
    }
    threads
        .min(BUBBLE_PARALLEL_SCRATCH_BUDGET / BUBBLE_PARALLEL_JOB_BUDGET)
        .min(sources.div_ceil(limits.sources_per_job.clamp(1, 16)))
        .max(1)
}

fn remove_superbubbles_with_limits(
    graph: &mut UnitigGraph,
    max_length: u64,
    cutoff_index: usize,
    cache_handle_limit: usize,
    limits: BubbleWorkLimits,
) -> Result<usize> {
    let sources: Vec<_> = graph
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, node)| node.is_some())
        .flat_map(|(id, _)| [2 * id, 2 * id + 1])
        .filter(|&source| graph.neighbor_count(source, Outgoing) > 1)
        .collect();
    let sources_per_job = limits.sources_per_job.clamp(1, 16);
    let jobs = bubble_parallel_jobs(sources.len(), rayon::current_num_threads(), limits);
    if jobs == 1 {
        log::debug!(
            "Bubble work plan: {} sources, 1 jobs, serial discovery/scoring, 0 parallel scratch bytes",
            sources.len()
        );
        return remove_superbubbles_serial_sources(
            graph,
            max_length,
            cutoff_index,
            cache_handle_limit,
            &sources,
        );
    }
    let mut bubbles = Vec::new();
    let mut marked = HashSet::new();
    let mut cached_handles = 0usize;
    let mut search = None;
    let mut deferred_searches = 0usize;
    let mut deferred_scores = 0usize;
    let mut parallel_scores = 0usize;
    for wave in sources.chunks(jobs * sources_per_job) {
        // Each chunk owns one bounded sparse workspace. Indexed collection
        // returns errors/results in original source/orientation order.
        let work: Vec<Vec<Result<BubbleCandidateWork>>> = if jobs > 1 {
            wave.par_chunks(sources_per_job)
                .map(|chunk| {
                    let mut sparse = SparseBubbleSearch::new(limits.marks);
                    chunk
                        .iter()
                        .map(|&source| {
                            discover_bubble_work(
                                graph,
                                source,
                                max_length,
                                cutoff_index,
                                limits,
                                &mut sparse,
                            )
                        })
                        .collect()
                })
                .collect()
        } else {
            vec![
                wave.iter()
                    .map(|&source| Ok(BubbleCandidateWork::DeferredSearch(source)))
                    .collect(),
            ]
        };
        for candidate in work.into_iter().flatten() {
            let (source, exit, removed) = match candidate? {
                BubbleCandidateWork::Absent => continue,
                BubbleCandidateWork::DeferredSearch(source) => {
                    deferred_searches += usize::from(jobs > 1);
                    let search =
                        search.get_or_insert_with(|| BubbleSearch::new(2 * graph.nodes.len()));
                    let Some((source, exit)) =
                        superbubble_exit(graph, source, max_length, cutoff_index, search)
                            .and_then(|exit| native_bubble_endpoints(graph, source, exit))
                    else {
                        continue;
                    };
                    (source, exit, bubble_removed(graph, source, exit)?)
                }
                BubbleCandidateWork::Scored(ScoredBubble {
                    source,
                    exit,
                    removed,
                }) => {
                    let removed = match removed {
                        Some(removed) => {
                            parallel_scores += 1;
                            removed
                        }
                        None => {
                            deferred_scores += 1;
                            bubble_removed(graph, source, exit)?
                        }
                    };
                    (source, exit, removed)
                }
            };
            marked.extend(removed.iter().map(|h| h / 2));
            let cached = if removed.capacity() <= cache_handle_limit - cached_handles {
                cached_handles += removed.capacity();
                Some(removed)
            } else {
                None
            };
            bubbles.push((source, exit, cached));
        }
    }
    let mut all_removed = BTreeSet::new();
    for wave in bubbles.chunks_mut(jobs * sources_per_job) {
        let work: Vec<Vec<Result<Option<ScoredBubble>>>> = if jobs > 1 {
            wave.par_chunks_mut(sources_per_job)
                .map(|chunk| {
                    chunk
                        .iter_mut()
                        .map(|(source, exit, cached)| {
                            if marked.contains(&(*source / 2)) || marked.contains(&(*exit / 2)) {
                                return Ok(None);
                            }
                            let removed = match cached.take() {
                                Some(removed) => Some(removed),
                                None => bounded_bubble_score(graph, *source, *exit, limits)?,
                            };
                            Ok(Some(ScoredBubble {
                                source: *source,
                                exit: *exit,
                                removed,
                            }))
                        })
                        .collect()
                })
                .collect()
        } else {
            vec![
                wave.iter_mut()
                    .map(|(source, exit, cached)| {
                        if marked.contains(&(*source / 2)) || marked.contains(&(*exit / 2)) {
                            Ok(None)
                        } else {
                            Ok(Some(ScoredBubble {
                                source: *source,
                                exit: *exit,
                                removed: cached.take(),
                            }))
                        }
                    })
                    .collect(),
            ]
        };
        for scored in work.into_iter().flatten() {
            if let Some(ScoredBubble {
                source,
                exit,
                removed,
            }) = scored?
            {
                all_removed.extend(match removed {
                    Some(removed) => removed,
                    None => {
                        deferred_scores += usize::from(jobs > 1);
                        bubble_removed(graph, source, exit)?
                    }
                });
            }
        }
    }
    log::debug!(
        "Bubble work plan: {} sources, {jobs} jobs, {} sources/job, {} parallel scratch bytes, {parallel_scores} parallel first scores, {deferred_searches} deferred searches, {deferred_scores} deferred scores",
        sources.len(),
        sources_per_job,
        jobs * BUBBLE_PARALLEL_JOB_BUDGET,
    );
    let mut boundary = HashSet::new();
    let mut removed = 0;
    for h in all_removed {
        if !live(graph, h) {
            continue;
        }
        let predecessors = graph.neighbors(h, Incoming);
        let successors = graph.neighbors(h, Outgoing);
        graph.remove_node(h / 2);
        removed += 1;
        boundary.extend(predecessors.into_iter().filter(|&p| live(graph, p)));
        boundary.extend(
            successors
                .into_iter()
                .filter(|&s| live(graph, s))
                .map(|s| s ^ 1),
        );
    }
    recompact_boundary(graph, boundary);
    Ok(removed)
}

fn remove_superbubbles_serial_sources(
    graph: &mut UnitigGraph,
    max_length: u64,
    cutoff_index: usize,
    cache_handle_limit: usize,
    sources: &[usize],
) -> Result<usize> {
    let mut bubbles = Vec::new();
    let mut marked = HashSet::new();
    // Discovery and the endpoint-union filter both borrow one immutable graph.
    // Preserve candidate order and reuse the exact first scoring result. Bound
    // retained Vec capacity, since nested candidates can share large interiors.
    let mut cached_handles = 0usize;
    let mut search = BubbleSearch::new(2 * graph.nodes.len());
    for &source in sources {
        let Some(exit) = superbubble_exit(graph, source, max_length, cutoff_index, &mut search)
        else {
            continue;
        };
        if exit == source ^ 1 || graph.has_neighbor(source, exit, Outgoing) {
            continue;
        }
        let (source, exit) = if source < exit {
            (source, exit)
        } else {
            (exit ^ 1, source ^ 1)
        };
        let removed = bubble_removed(graph, source, exit)?;
        marked.extend(removed.iter().map(|h| h / 2));
        let cached = if removed.capacity() <= cache_handle_limit - cached_handles {
            cached_handles += removed.capacity();
            Some(removed)
        } else {
            None
        };
        bubbles.push((source, exit, cached));
    }
    let mut all_removed = BTreeSet::new();
    for (source, exit, cached) in bubbles {
        // Native checks physical endpoint membership in the initial removal union.
        if marked.contains(&(source / 2)) || marked.contains(&(exit / 2)) {
            continue;
        }
        // No mutation occurs until the complete removal union is known. If
        // the bounded cache filled, retain the original recomputation path.
        all_removed.extend(match cached {
            Some(removed) => removed,
            None => bubble_removed(graph, source, exit)?,
        });
    }
    let mut boundary = HashSet::new();
    let mut removed = 0;
    for h in all_removed {
        if !live(graph, h) {
            continue;
        }
        let predecessors = graph.neighbors(h, Incoming);
        let successors = graph.neighbors(h, Outgoing);
        graph.remove_node(h / 2);
        removed += 1;
        boundary.extend(predecessors.into_iter().filter(|&p| live(graph, p)));
        boundary.extend(
            successors
                .into_iter()
                .filter(|&s| live(graph, s))
                .map(|s| s ^ 1),
        );
    }
    recompact_boundary(graph, boundary);
    Ok(removed)
}

fn simplify(
    graph: &mut UnitigGraph,
    config: &SimplifyConfig,
    cutoff_index: usize,
) -> Result<(bool, usize, usize)> {
    let native_kminmer_length = (graph.k - 1) as f32 * graph.spacing as f32;
    let minimum = (native_kminmer_length as f64 * 2.25) as u64;
    let tip_length = (config.max_tip_bp as u64).max(minimum);
    let bubble_length = (config.max_bubble_bp as u64).max(minimum);
    let mut modified = false;
    let mut tips = 0;
    let mut bubbles = 0;
    loop {
        bubbles += remove_superbubbles(graph, bubble_length, cutoff_index)?;
        // Pinned SuperbubbleRemoverOld::execute breaks before setting its
        // modification flag. Preserve that behavior instead of fixing it.
        let removed = remove_tips(graph, tip_length);
        tips += removed;
        if removed == 0 {
            break;
        }
        modified = true;
    }
    Ok((modified, tips, bubbles))
}

fn remove_abundance(graph: &mut UnitigGraph, max_abundance: f32, current: &mut f32) -> usize {
    let mut threshold = 1.1f32;
    *current = threshold.min(max_abundance);
    // Before the first deletion the graph is unchanged. A threshold no larger
    // than the minimum live median cannot remove a node, so replay its exact
    // f32 update without another full graph scan or alive-ID allocation. Do
    // not skip a NaN: the native `abundance >= threshold` comparison removes it.
    let minimum =
        graph
            .nodes
            .iter()
            .filter_map(Option::as_ref)
            .fold(f32::INFINITY, |minimum, node| {
                let abundance = node.abundance() as f32;
                if abundance.is_nan() {
                    f32::NEG_INFINITY
                } else {
                    minimum.min(abundance)
                }
            });
    while threshold < max_abundance {
        *current = threshold;
        if minimum >= threshold {
            threshold += ((threshold * 1.1f32) - threshold).min(10.0);
            continue;
        }
        let mut boundary = HashSet::new();
        let mut removed = 0;
        for id in graph.alive_ids() {
            if graph.nodes[id].as_ref().unwrap().abundance() as f32 >= threshold {
                continue;
            }
            let h = 2 * id;
            let predecessors = graph.neighbors(h, Incoming);
            let successors = graph.neighbors(h, Outgoing);
            graph.remove_node(id);
            removed += 1;
            boundary.extend(predecessors.into_iter().filter(|&p| live(graph, p)));
            boundary.extend(
                successors
                    .into_iter()
                    .filter(|&s| live(graph, s))
                    .map(|s| s ^ 1),
            );
        }
        recompact_boundary(graph, boundary);
        threshold += ((threshold * 1.1f32) - threshold).min(10.0);
        if removed > 0 {
            return removed;
        }
    }
    0
}

fn write_snapshot(
    graph: &UnitigGraph,
    cutoff: f32,
    writer: &mut BufWriter<File>,
) -> Result<Snapshot> {
    let offset = writer.stream_position()?;
    let mut count = 0;
    for id in graph.alive_ids() {
        let node = graph.nodes[id].as_ref().unwrap();
        let abundance = node.abundance() as f32 as f64;
        if !graph.has_neighbors(2 * id, Incoming)
            && !graph.has_neighbors(2 * id, Outgoing)
            && abundance == 1.0
        {
            continue;
        }
        let tokens = graph.oriented_token_view(graph.native_output_handle(id));
        let members = graph.native_output_members(id);
        writer.write_all(&(tokens.len() as u64).to_le_bytes())?;
        writer.write_all(&(members.len() as u64).to_le_bytes())?;
        writer.write_all(&(graph.nb_minimizers(id) as u64).to_le_bytes())?;
        writer.write_all(&abundance.to_le_bytes())?;
        writer.write_all(&[u8::from(graph.is_circular(id))])?;
        for value in tokens.iter() {
            writer.write_all(&value.to_le_bytes())?;
        }
        for value in &members {
            writer.write_all(&(*value as u64).to_le_bytes())?;
        }
        count += 1;
    }
    Ok(Snapshot {
        cutoff,
        offset,
        count,
    })
}
fn read_u64(reader: &mut impl Read) -> Result<u64> {
    let mut b = [0; 8];
    reader.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn read_selected(reader: &mut impl Read) -> Result<SelectedUnitig> {
    let token_count = usize::try_from(read_u64(reader)?)?;
    let member_count = usize::try_from(read_u64(reader)?)?;
    let nb_minimizers = usize::try_from(read_u64(reader)?)?;
    let mut abundance = [0; 8];
    reader.read_exact(&mut abundance)?;
    let mut circular = [0];
    reader.read_exact(&mut circular)?;
    ensure!(circular[0] <= 1, "invalid saved native circularity");
    let mut tokens = PackedTokens::with_capacity(token_count, 4);
    for _ in 0..token_count {
        tokens.push(read_u64(reader)?);
    }
    let mut members = Vec::with_capacity(member_count);
    for _ in 0..member_count {
        members.push(usize::try_from(read_u64(reader)?)?);
    }
    Ok(SelectedUnitig {
        tokens,
        members,
        abundance: f64::from_le_bytes(abundance),
        circular: circular[0] != 0,
        nb_minimizers,
    })
}
fn select_saved(mut reader: BufReader<File>, states: Vec<Snapshot>) -> Result<Vec<SelectedUnitig>> {
    let mut selected = Vec::new();
    let mut processed = HashSet::new();
    for state in states.into_iter().rev() {
        reader.seek(SeekFrom::Start(state.offset))?;
        for _ in 0..state.count {
            let node = read_selected(&mut reader)?;
            if (node.abundance as f32) < state.cutoff / 0.5f32
                || node.members.iter().any(|h| processed.contains(&(h / 2)))
            {
                continue;
            }
            processed.extend(node.members.iter().map(|h| h / 2));
            selected.push(node);
        }
    }
    Ok(selected)
}

/// Preserve the pinned default-mode schedule and choose outputs from highest
/// saved cutoff to lowest. ANY already processed physical base unitig suppresses
/// a candidate; unprocessed fragments are not carved from overlapping candidates.
pub fn progressive_select(base: &UnitigGraph, config: &SimplifyConfig) -> Result<SimplifyResult> {
    progressive_select_in(base, config, &std::env::temp_dir())
}

/// Production entry point: native cutoff-state spools respect --temp-dir.
pub fn progressive_select_in(
    base: &UnitigGraph,
    config: &SimplifyConfig,
    scratch: &Path,
) -> Result<SimplifyResult> {
    progressive_select_observed(base, config, scratch, |_, _| Ok(()))
}

/// Production path consumes the raw graph. Its backup lives on disk in the
/// caller, so no second graph or exact-key table overlaps active cleaning.
pub fn progressive_select_owned_in(
    graph: UnitigGraph,
    config: &SimplifyConfig,
    scratch: &Path,
) -> Result<SimplifyResult> {
    progressive_select_owned_observed(graph, config, scratch, |_, _| Ok(()))
}

/// Borrow each native cutoff state for parity instrumentation. The production
/// entry point supplies a no-op observer and retains no additional graph copy.
pub fn progressive_select_observed(
    base: &UnitigGraph,
    config: &SimplifyConfig,
    scratch: &Path,
    observer: impl FnMut(f32, &UnitigGraph) -> Result<()>,
) -> Result<SimplifyResult> {
    // Compatibility/parity callers explicitly borrow a graph they retain.
    // The production engine uses the consuming entry point above.
    progressive_select_owned_observed(base.clone(), config, scratch, observer)
}

pub fn progressive_select_owned_observed(
    mut graph: UnitigGraph,
    config: &SimplifyConfig,
    scratch: &Path,
    mut observer: impl FnMut(f32, &UnitigGraph) -> Result<()>,
) -> Result<SimplifyResult> {
    ensure!(
        graph.k >= 2 && graph.spacing.is_finite() && graph.spacing > 0.0,
        "invalid unitig graph geometry"
    );
    graph.reset_members();
    let maximum = graph
        .alive_ids()
        .into_iter()
        .map(|id| graph.nodes[id].as_ref().unwrap().abundance() as f32)
        .fold(0f32, f32::max)
        .min(10_000.0);
    let mut current = 0f32;
    let mut snapshots = Vec::new();
    // Upstream dumps cutoff unitig states to disk. Keep the same bounded
    // working-set model instead of cloning every complete state in memory.
    let mut snapshot_writer = BufWriter::new(tempfile::tempfile_in(scratch)?);
    let mut seen_cutoffs = HashSet::new();
    let mut result = SimplifyResult::default();
    loop {
        let (changed, tips, bubbles) = simplify(&mut graph, config, snapshots.len())?;
        result.tips_removed += tips;
        result.bubble_nodes_removed += bubbles;
        if seen_cutoffs.insert(current.to_bits()) {
            observer(current, &graph)?;
            snapshots.push(write_snapshot(&graph, current, &mut snapshot_writer)?);
        }
        let removed = remove_abundance(&mut graph, maximum, &mut current);
        if !changed && removed == 0 {
            break;
        }
    }
    // The cleaned topology has no remaining consumers. Saved paths are
    // reloaded independently; avoid keeping both complete generations alive.
    drop(graph);
    drop(seen_cutoffs);
    result.cutoffs = snapshots.iter().map(|s| s.cutoff as f64).collect();
    snapshot_writer.flush()?;
    let snapshot_file = snapshot_writer
        .into_inner()
        .map_err(|error| error.into_error())?;
    result.selected = select_saved(BufReader::new(snapshot_file), snapshots)?;
    Ok(result)
}
