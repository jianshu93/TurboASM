//! Conservative read threading of ambiguous graph entry/exit combinations.
//! Source reads are streamed; long unbranched unitigs do not need one read
//! spanning their complete length. Circular topology with an independently
//! observed external branch is reported as an unresolved linear fragment.
use crate::{
    graph::{AssemblyPath, Mdbg},
    store::{GraphSketchSource, TokenRead},
};
use anyhow::{Context, Result, ensure};
use petgraph::Direction;
use rayon::prelude::*;
use serde::Serialize;
use std::{
    borrow::Cow,
    collections::{BTreeSet, HashMap, HashSet},
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

#[derive(Clone, Debug)]
pub struct ThreadConfig {
    pub batch_bases: usize,
    pub min_reads: usize,
    pub nanopore: bool,
}
impl Default for ThreadConfig {
    fn default() -> Self {
        Self {
            batch_bases: 4 * 1024 * 1024,
            min_reads: 2,
            nanopore: false,
        }
    }
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct ThreadStats {
    pub input_paths: usize,
    pub output_paths: usize,
    pub checked_spans: usize,
    pub supported_spans: usize,
    pub split_spans: usize,
    pub circular_downgrades: usize,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct Flank {
    tokens: [u64; 3],
    length: u8,
}
impl Flank {
    fn new(tokens: &[u64]) -> Self {
        debug_assert!(!tokens.is_empty() && tokens.len() <= 3);
        let mut words = [0; 3];
        words[..tokens.len()].copy_from_slice(tokens);
        Self {
            tokens: words,
            length: tokens.len() as u8,
        }
    }
}
struct Challenge<'a> {
    path: usize,
    cut: usize,
    tokens: &'a [u64],
    right: Flank,
    discard_if_unsupported: bool,
}

fn add_challenge<'a>(
    challenges: &mut Vec<Challenge<'a>>,
    left_index: &mut HashMap<Flank, Vec<usize>>,
    right_keys: &mut HashSet<Flank>,
    flank: usize,
    placement: (usize, usize, bool),
    tokens: &'a [u64],
) {
    let right = Flank::new(&tokens[tokens.len() - flank..]);
    left_index
        .entry(Flank::new(&tokens[..flank]))
        .or_default()
        .push(challenges.len());
    right_keys.insert(right);
    challenges.push(Challenge {
        path: placement.0,
        cut: placement.1,
        tokens,
        right,
        discard_if_unsupported: placement.2,
    });
}

// Unit-cost, end-to-end token edit distance with a threshold band. This is
// deliberately not a local alignment: exact endpoint flanks cannot justify
// silently clipping a different repeat-copy interval in between them.
fn compatible(reference: &[u64], query: &[u64], nanopore: bool) -> bool {
    if reference == query {
        return true;
    }
    let fraction = if nanopore { 0.55 } else { 0.8 };
    let longest = reference.len().max(query.len());
    let limit = ((1.0 - fraction) * longest as f64 + 1e-9).floor() as usize;
    if reference.len().abs_diff(query.len()) > limit {
        return false;
    }
    let infinity = limit + 1;
    let mut previous: Vec<_> = (0..=query.len()).map(|j| j.min(infinity)).collect();
    let mut current = vec![infinity; query.len() + 1];
    for (i, &token) in reference.iter().enumerate() {
        current.fill(infinity);
        let row = i + 1;
        if row <= limit {
            current[0] = row;
        }
        let first = row.saturating_sub(limit).max(1);
        let last = query.len().min(row.saturating_add(limit));
        let mut minimum = current[0];
        for j in first..=last {
            current[j] = (previous[j - 1] + usize::from(token != query[j - 1]))
                .min(previous[j] + 1)
                .min(current[j - 1] + 1)
                .min(infinity);
            minimum = minimum.min(current[j]);
        }
        if minimum > limit {
            return false;
        }
        std::mem::swap(&mut current, &mut previous);
    }
    previous[query.len()] <= limit
}

fn circle_external_branch(
    path: &AssemblyPath,
    graph: &Mdbg,
    min_reads: usize,
) -> Option<(usize, Direction)> {
    let handles: HashSet<_> = path.handles.iter().copied().collect();
    for (i, &handle) in path.handles.iter().enumerate() {
        for direction in [Direction::Incoming, Direction::Outgoing] {
            if graph
                .unfiltered_neighbors(handle, direction)
                .into_iter()
                .any(|next| {
                    !handles.contains(&next) && graph.nodes[next / 2].observed as usize >= min_reads
                })
            {
                return Some((i, direction));
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn segment_hits(
    segment: &[u64],
    challenges: &[Challenge<'_>],
    left_index: &HashMap<Flank, Vec<usize>>,
    right_keys: &HashSet<Flank>,
    completed: &[AtomicBool],
    hits: &mut HashSet<usize>,
    flank: usize,
    nanopore: bool,
) {
    if segment.len() < flank {
        return;
    }
    let mut right_positions: HashMap<Flank, Vec<usize>> = HashMap::new();
    for (position, tokens) in segment.windows(flank).enumerate() {
        let key = Flank::new(tokens);
        if right_keys.contains(&key) {
            right_positions.entry(key).or_default().push(position);
        }
    }
    for (left, tokens) in segment.windows(flank).enumerate() {
        let Some(ids) = left_index.get(&Flank::new(tokens)) else {
            continue;
        };
        for &id in ids {
            if completed[id].load(Ordering::Relaxed) || hits.contains(&id) {
                continue;
            }
            let challenge = &challenges[id];
            let expected = challenge.tokens.len();
            if left + expected <= segment.len()
                && &segment[left..left + expected] == challenge.tokens
            {
                hits.insert(id);
                continue;
            }
            let tolerance = expected / 3 + 4;
            let minimum = expected.saturating_sub(tolerance).max(flank + 1);
            let maximum = expected.saturating_add(tolerance);
            let Some(rights) = right_positions.get(&challenge.right) else {
                continue;
            };
            let low = left.saturating_add(minimum - flank).max(left + 1);
            let high = left.saturating_add(maximum - flank);
            let first = rights.partition_point(|&right| right < low);
            let last = rights.partition_point(|&right| right <= high);
            for &right in &rights[first..last] {
                if compatible(challenge.tokens, &segment[left..right + flank], nanopore) {
                    hits.insert(id);
                    break;
                }
            }
        }
    }
}

/// Validate only ambiguous merge-to-split contexts, preserving source-supported
/// alternatives for subsequent graph passes. `source` must be ORIGINAL token
/// sketches; corrected ONT reads must not validate their own inferred links.
pub fn validate_paths(
    paths: &[AssemblyPath],
    graph: &Mdbg,
    source: &impl GraphSketchSource,
    config: &ThreadConfig,
) -> Result<(Vec<AssemblyPath>, ThreadStats)> {
    ensure!(
        config.batch_bases > 0,
        "read-thread batch budget must be positive"
    );
    ensure!(
        config.min_reads > 0,
        "read-thread support count must be positive"
    );
    let mut stats = ThreadStats {
        input_paths: paths.len(),
        ..Default::default()
    };
    let mut prepared = Vec::with_capacity(paths.len());
    let mut short_cycle_nodes = HashSet::new();
    for path in paths {
        ensure!(
            !path.handles.is_empty(),
            "read threading requires graph handles"
        );
        ensure!(
            path.handles.iter().all(|h| *h / 2 < graph.nodes.len()),
            "path handle outside graph"
        );
        ensure!(
            path.tokens.len() == path.handles.len() + if path.circular { 0 } else { graph.k - 1 },
            "path token/handle lengths disagree"
        );
        if path.circular
            && let Some((branch, direction)) = circle_external_branch(path, graph, config.min_reads)
        {
            let start = if direction == Direction::Incoming {
                branch
            } else {
                (branch + 1) % path.handles.len()
            };
            let handles: Vec<_> = path.handles[start..]
                .iter()
                .chain(&path.handles[..start])
                .copied()
                .collect();
            if handles.len() >= graph.k {
                // A linear handle spelling normally adds k-1 tokens. Drop the
                // wraparound handles instead, retaining exactly one cycle of
                // sequence without requiring a genome-length source read.
                let length = handles.len() - graph.k + 1;
                let mut linear = graph.path_from_handles(handles[..length].to_vec(), false);
                linear.extend_left = false;
                linear.extend_right = false;
                prepared.push(Cow::Owned(linear));
            } else {
                // A loop shorter than one node cannot be linearized to one
                // cycle in this representation. Keep only individual node
                // words that original reads independently support.
                for handle in handles {
                    let mut node = graph.path_from_handles(vec![handle], false);
                    node.extend_left = false;
                    node.extend_right = false;
                    short_cycle_nodes.insert(prepared.len());
                    prepared.push(Cow::Owned(node));
                }
            }
            stats.circular_downgrades += 1;
            continue;
        }
        prepared.push(Cow::Borrowed(path));
    }
    let flank = graph.k.min(3);
    let mut challenges = Vec::new();
    let mut left_index: HashMap<Flank, Vec<usize>> = HashMap::new();
    let mut right_keys = HashSet::new();
    for (path_id, path) in prepared.iter().enumerate() {
        if short_cycle_nodes.contains(&path_id) {
            add_challenge(
                &mut challenges,
                &mut left_index,
                &mut right_keys,
                flank,
                (path_id, 0, true),
                &path.tokens,
            );
            continue;
        }
        if path.circular || path.handles.len() < 2 {
            continue;
        }
        ensure!(
            path.tokens.len() == path.handles.len() + graph.k - 1,
            "linear path token/handle lengths disagree"
        );
        let mut next_split = None;
        let mut spans = Vec::new();
        for i in 0..path.handles.len() - 1 {
            if graph.has_unfiltered_branch(path.handles[i], Direction::Outgoing)
                && graph.has_unfiltered_branch(path.handles[i + 1], Direction::Incoming)
            {
                // A repeat of exactly k-1 tokens gives a bipartite overlap
                // edge rather than a shared node: split precedes merge.
                spans.push((i, i + 1));
            }
        }
        for i in (1..path.handles.len() - 1).rev() {
            if graph.has_unfiltered_branch(path.handles[i], Direction::Outgoing) {
                next_split = Some(i);
            }
            if graph.has_unfiltered_branch(path.handles[i], Direction::Incoming)
                && let Some(split) = next_split
            {
                spans.push((i - 1, split + 1));
            }
        }
        spans.sort_unstable();
        spans.dedup();
        for (start, end) in spans {
            let tokens = &path.tokens[start..end + graph.k];
            add_challenge(
                &mut challenges,
                &mut left_index,
                &mut right_keys,
                flank,
                (path_id, end, false),
                tokens,
            );
        }
    }
    stats.checked_spans = challenges.len();
    let completed: Vec<_> = challenges.iter().map(|_| AtomicBool::new(false)).collect();
    let supporters = Mutex::new(vec![Vec::<usize>::new(); challenges.len()]);
    let remaining = AtomicUsize::new(challenges.len());
    if !challenges.is_empty() {
        source
            .for_each_graph_batch(config.batch_bases, |batch| {
                if remaining.load(Ordering::Relaxed) == 0 {
                    return Ok(());
                }
                batch
                    .par_iter()
                    .try_for_each(|read: &TokenRead| -> Result<()> {
                        let mut hits = HashSet::new();
                        for segment in &read.segments {
                            segment_hits(
                                segment,
                                &challenges,
                                &left_index,
                                &right_keys,
                                &completed,
                                &mut hits,
                                flank,
                                config.nanopore,
                            );
                            let reverse: Vec<_> = segment.iter().rev().copied().collect();
                            segment_hits(
                                &reverse,
                                &challenges,
                                &left_index,
                                &right_keys,
                                &completed,
                                &mut hits,
                                flank,
                                config.nanopore,
                            );
                        }
                        if !hits.is_empty() {
                            let mut ledger = supporters.lock().map_err(|_| {
                                anyhow::anyhow!("read-thread support lock poisoned")
                            })?;
                            for id in hits {
                                let ids = &mut ledger[id];
                                if ids.len() < config.min_reads && !ids.contains(&read.read_id) {
                                    ids.push(read.read_id);
                                    if ids.len() >= config.min_reads {
                                        completed[id].store(true, Ordering::Relaxed);
                                        remaining.fetch_sub(1, Ordering::Relaxed);
                                    }
                                }
                            }
                        }
                        Ok(())
                    })
            })
            .context("stream original source reads for graph threading")?;
    }
    let mut cuts = vec![BTreeSet::new(); prepared.len()];
    let mut discarded = HashSet::new();
    for (id, challenge) in challenges.iter().enumerate() {
        if completed[id].load(Ordering::Relaxed) {
            stats.supported_spans += 1;
        } else {
            stats.split_spans += 1;
            if challenge.discard_if_unsupported {
                discarded.insert(challenge.path);
            } else {
                cuts[challenge.path].insert(challenge.cut);
            }
        }
    }
    let mut output = Vec::new();
    for (path_id, (path, cuts)) in prepared.iter().zip(cuts).enumerate() {
        if discarded.contains(&path_id) {
            continue;
        }
        if cuts.is_empty() {
            output.push(path.as_ref().clone());
            continue;
        }
        let mut start = 0;
        for end in cuts.into_iter().chain(std::iter::once(path.handles.len())) {
            if end <= start {
                continue;
            }
            let mut fragment = graph.path_from_handles(path.handles[start..end].to_vec(), false);
            fragment.extend_left = start == 0 && path.extend_left;
            fragment.extend_right = end == path.handles.len() && path.extend_right;
            output.push(fragment);
            start = end;
        }
    }
    stats.output_paths = output.len();
    Ok((output, stats))
}
