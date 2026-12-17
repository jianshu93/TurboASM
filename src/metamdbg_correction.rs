//! Minimizer-space correction with native and segmented density/window profiles.
//!
//! Recruitment retains a coverage queue at every matched minimizer, rather
//! than imposing a whole-read donor cap. The active native positional chainer,
//! Phred-weighted observed-transition graph, 75% successor rule and original
//! target anchoring are kept separate from the experimental correction module.

use crate::{
    metamdbg_chainer::{Anchor, ChainerRead, ChainingAlignment, GAP, compute_chaining_alignment},
    minimizer::{
        SketchConfig, metamdbg_hash, purge_metamdbg_palindromes, sketch_metamdbg_unfiltered,
        window_from_density, windowed_token_direction,
    },
    store::{GraphSketchSource, ReadStore, TokenRead},
};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
};
use tempfile::TempPath;

const MAGIC: &[u8; 8] = b"TASMNCR1";
const WINDOWED_MAGIC: &[u8; 8] = b"TASWNC02";
const UNIVERSAL_MAGIC: &[u8; 8] = b"TASUNC01";
const MURMUR3_V1_MAGIC: &[u8; 8] = b"TASMUC01";
// V2 restores native sparse fallback for complexity-filtered Murmur targets.
const MURMUR3_MAGIC: &[u8; 8] = b"TASMUC02";

#[derive(Clone, Debug)]
pub struct NativeCorrectionConfig {
    pub memory_gb: usize,
    pub batch_bases: usize,
    pub depth: usize,
    pub correction_density: f64,
    pub min_identity: f64,
    pub min_overlap: usize,
    pub first_k: usize,
    pub purge_last_k: usize,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct NativeCorrectionStats {
    pub source_reads: usize,
    pub source_bases: u64,
    pub output_reads: usize,
    pub input_minimizers: u64,
    pub output_minimizers: u64,
    pub corrected_reads: usize,
    pub recruited_overlaps: u64,
    pub accepted_overlaps: u64,
    /// Legacy: native u32 source_id*token, promoted before read-length scaling.
    /// Segmented profiles: full u64 token/source product. Both accumulate wrapping u64;
    /// this is a diagnostic sum, not a unique content fingerprint.
    pub correction_checksum: u64,
    pub target_partitions: usize,
    pub excluded_repetitive_tokens: Vec<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub assembly_window: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overlap_window: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selector_profile: Option<String>,
    #[serde(skip_serializing_if = "is_zero")]
    pub independently_sketched_assembly_reads: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub disconnected_segment_fallback_reads: usize,
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

pub struct NativeCorrectedReads {
    path: TempPath,
    count: usize,
}
impl NativeCorrectedReads {
    pub fn len(&self) -> usize {
        self.count
    }
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
    pub fn path(&self) -> &Path {
        self.path.as_ref()
    }
}

fn read_u32(r: &mut impl Read) -> Result<u32> {
    let mut b = [0; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64(r: &mut impl Read) -> Result<u64> {
    let mut b = [0; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
impl GraphSketchSource for NativeCorrectedReads {
    fn for_each_graph_batch(
        &self,
        budget: usize,
        mut callback: impl FnMut(&[TokenRead]) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            budget > 0,
            "native corrected-read replay budget must be positive"
        );
        let mut r = BufReader::new(File::open(self.path())?);
        let mut magic = [0; 8];
        r.read_exact(&mut magic)?;
        let segmented = &magic == WINDOWED_MAGIC
            || &magic == UNIVERSAL_MAGIC
            || &magic == MURMUR3_V1_MAGIC
            || &magic == MURMUR3_MAGIC;
        ensure!(
            &magic == MAGIC || segmented,
            "invalid corrected-read stream"
        );
        let mut batch = Vec::new();
        let mut bytes = 0usize;
        for _ in 0..self.count {
            let read_id = usize::try_from(read_u64(&mut r)?)?;
            let segment_count = if segmented {
                read_u32(&mut r)? as usize
            } else {
                1
            };
            let mut size = segment_count
                .checked_mul(if segmented {
                    std::mem::size_of::<Vec<u64>>() + 4
                } else {
                    0
                })
                .and_then(|n| n.checked_add(64))
                .context("corrected segment allocation overflow")?;
            ensure!(
                size <= budget,
                "corrected segment count exceeds replay budget"
            );
            let mut segments = Vec::with_capacity(segment_count);
            for _ in 0..segment_count {
                let count = read_u32(&mut r)? as usize;
                size = count
                    .checked_mul(8)
                    .and_then(|n| n.checked_add(size))
                    .context("corrected record size overflow")?;
                ensure!(size <= budget, "one corrected mRead exceeds replay budget");
                let mut tokens = Vec::with_capacity(count);
                for _ in 0..count {
                    tokens.push(read_u64(&mut r)?);
                }
                segments.push(tokens);
            }
            if !batch.is_empty() && (bytes > budget - size || batch.len() >= 1024) {
                callback(&batch)?;
                batch.clear();
                bytes = 0;
            }
            batch.push(TokenRead { read_id, segments });
            bytes += size;
        }
        if !batch.is_empty() {
            callback(&batch)?;
        }
        let mut trailing = [0];
        ensure!(
            r.read(&mut trailing)? == 0,
            "trailing native corrected records"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct NativeMinimizerRead {
    pub read_id: usize,
    pub tokens: Vec<u64>,
    pub positions: Vec<u32>,
    pub qualities: Vec<u8>,
    pub directions: Vec<bool>,
    pub read_length: usize,
}
impl NativeMinimizerRead {
    fn view(&self) -> ChainerRead<'_> {
        ChainerRead {
            read_id: self.read_id,
            tokens: &self.tokens,
            positions: &self.positions,
            read_length: self.read_length,
        }
    }
    fn legacy_low(&self, density: f64) -> Self {
        let bound = density as f32 as f64 * u64::MAX as f64;
        let mut out = Self {
            read_id: self.read_id,
            tokens: Vec::new(),
            positions: Vec::new(),
            qualities: Vec::new(),
            directions: Vec::new(),
            read_length: self.read_length,
        };
        for (i, &token) in self.tokens.iter().enumerate() {
            if (metamdbg_hash(token) as f64) < bound {
                out.tokens.push(token);
                out.positions
                    .push(self.positions.get(i).copied().unwrap_or(0));
                out.qualities.push(self.qualities[i]);
                out.directions
                    .push(self.directions.get(i).copied().unwrap_or(false));
            }
        }
        out
    }
    fn reverse(&self) -> Self {
        // Native toReverseComplement uses length-position, WITHOUT subtracting k.
        Self {
            read_id: self.read_id,
            tokens: self.tokens.iter().rev().copied().collect(),
            positions: self
                .positions
                .iter()
                .rev()
                .map(|p| self.read_length as u32 - p)
                .collect(),
            qualities: self.qualities.iter().rev().copied().collect(),
            directions: self.directions.iter().rev().map(|d| !d).collect(),
            read_length: self.read_length,
        }
    }

    fn reverse_for_sketch(&self, sketch: SketchConfig) -> Self {
        if !sketch.is_segmented_profile() {
            return self.reverse();
        }
        Self {
            read_id: self.read_id,
            tokens: self.tokens.iter().rev().copied().collect(),
            positions: self
                .positions
                .iter()
                .rev()
                .map(|&p| (self.read_length - sketch.k - p as usize) as u32)
                .collect(),
            qualities: self.qualities.iter().rev().copied().collect(),
            directions: self.directions.iter().rev().map(|d| !d).collect(),
            read_length: self.read_length,
        }
    }
}

fn anchors(reference: &NativeMinimizerRead, query: &NativeMinimizerRead) -> Vec<Anchor> {
    let mut lookup: HashMap<u64, Vec<usize>> = HashMap::new();
    for (i, &token) in reference.tokens.iter().enumerate() {
        lookup.entry(token).or_default().push(i);
    }
    let mut out = Vec::new();
    for (j, token) in query.tokens.iter().enumerate() {
        if let Some(indices) = lookup.get(token) {
            for &i in indices {
                out.push(Anchor {
                    reference_position: reference.positions[i] as i32,
                    query_position: query.positions[j] as i32,
                    reverse: reference.directions[i] != query.directions[j],
                    reference_index: i as i32,
                    query_index: j as i32,
                });
            }
        }
    }
    out
}

#[derive(Clone)]
struct PoaNode {
    token: u64,
    maximum_quality: u8,
    successors: Vec<usize>,
    predecessors: usize,
}
#[derive(Clone)]
struct PoaEdge {
    head: usize,
    weight: u64,
}
struct WeightedPoa {
    nodes: Vec<PoaNode>,
    edges: Vec<PoaEdge>,
}
impl WeightedPoa {
    fn new(seed: &NativeMinimizerRead) -> Self {
        let nodes = seed
            .tokens
            .iter()
            .zip(&seed.qualities)
            .map(|(&token, &q)| PoaNode {
                token,
                maximum_quality: q,
                successors: Vec::new(),
                predecessors: 0,
            })
            .collect();
        let mut graph = Self {
            nodes,
            edges: Vec::new(),
        };
        for i in 1..seed.tokens.len() {
            graph.edge(i - 1, i, seed.qualities[i - 1].min(seed.qualities[i]));
        }
        graph
    }
    fn edge(&mut self, tail: usize, head: usize, weight: u8) {
        if let Some(&id) = self.nodes[tail]
            .successors
            .iter()
            .find(|&&id| self.edges[id].head == head)
        {
            self.edges[id].weight += u64::from(weight);
            return;
        }
        let id = self.edges.len();
        self.edges.push(PoaEdge {
            head,
            weight: u64::from(weight),
        });
        self.nodes[tail].successors.push(id);
        self.nodes[head].predecessors += 1;
    }
    fn alternative(&mut self, previous: Option<usize>, token: u64) -> usize {
        if let Some(previous) = previous
            && let Some(&edge) = self.nodes[previous]
                .successors
                .iter()
                .find(|&&id| self.nodes[self.edges[id].head].token == token)
        {
            return self.edges[edge].head;
        }
        let id = self.nodes.len();
        self.nodes.push(PoaNode {
            token,
            maximum_quality: 0,
            successors: Vec::new(),
            predecessors: 0,
        });
        id
    }
    fn add(
        &mut self,
        seed: &NativeMinimizerRead,
        donor: &NativeMinimizerRead,
        alignment: &ChainingAlignment,
    ) -> Result<()> {
        let mut previous = None;
        for &(r, q) in &alignment.alignment {
            if q == GAP {
                continue;
            }
            let q = q as usize;
            ensure!(
                q < donor.tokens.len(),
                "native donor alignment query index outside mRead"
            );
            let id = if r != GAP {
                let r = r as usize;
                ensure!(
                    r < seed.tokens.len(),
                    "native donor alignment reference index outside mRead"
                );
                if seed.tokens[r] == donor.tokens[q] {
                    r
                } else {
                    self.alternative(previous, donor.tokens[q])
                }
            } else {
                self.alternative(previous, donor.tokens[q])
            };
            self.nodes[id].maximum_quality = self.nodes[id].maximum_quality.max(donor.qualities[q]);
            if let Some(parent) = previous {
                self.edge(parent, id, donor.qualities[q]);
            }
            previous = Some(id);
        }
        Ok(())
    }
    fn completion(&self, edge: usize, seed_tokens: &HashSet<u64>) -> u64 {
        let mut queue = VecDeque::from([self.edges[edge].head]);
        let mut visited = HashSet::new();
        let mut completion = self.edges[edge].weight;
        while let Some(node) = queue.pop_front() {
            if !visited.insert(node) {
                continue;
            }
            for &id in &self.nodes[node].successors {
                let edge = &self.edges[id];
                if seed_tokens.contains(&self.nodes[edge.head].token) {
                    completion += edge.weight;
                }
                queue.push_back(edge.head);
            }
        }
        completion
    }
    fn consensus(&self, seed: &NativeMinimizerRead) -> NativeMinimizerRead {
        let seed_tokens: HashSet<_> = seed.tokens.iter().copied().collect();
        let mut start = None;
        let mut maximum = 0;
        for node in gcc_contiguous_node_order(self.nodes.len()) {
            if self.nodes[node].predecessors == 0 {
                for &edge in &self.nodes[node].successors {
                    let score = self.completion(edge, &seed_tokens);
                    if score > maximum {
                        maximum = score;
                        start = Some(node);
                    }
                }
            }
        }
        let Some(mut current) = start else {
            return seed.clone();
        };
        let mut visited = HashSet::new();
        let mut tokens = Vec::new();
        let mut qualities = Vec::new();
        loop {
            if !visited.insert(current) {
                break;
            }
            tokens.push(self.nodes[current].token);
            qualities.push(self.nodes[current].maximum_quality);
            let best = self.nodes[current]
                .successors
                .iter()
                .filter(|&&e| self.edges[e].head != current)
                .map(|&e| self.edges[e].weight)
                .max()
                .unwrap_or(0);
            let minimum = (best as f64 * 0.75) as f32;
            let candidates: Vec<_> = self.nodes[current]
                .successors
                .iter()
                .copied()
                .filter(|&e| {
                    self.edges[e].head != current && self.edges[e].weight as f32 >= minimum
                })
                .collect();
            let edge = if candidates.len() == 1 {
                Some(candidates[0])
            } else {
                let mut best = None;
                let mut maximum = 0;
                for edge in candidates {
                    let score = self.completion(edge, &seed_tokens);
                    if score > maximum {
                        maximum = score;
                        best = Some(edge);
                    }
                }
                best
            };
            let Some(edge) = edge else {
                break;
            };
            current = self.edges[edge].head;
        }
        NativeMinimizerRead {
            read_id: seed.read_id,
            tokens,
            qualities,
            positions: Vec::new(),
            directions: Vec::new(),
            read_length: seed.read_length,
        }
    }
}

// GCC's pinned std::unordered_map<uint32_t,Node*> has identity hashes and
// contiguous node keys. Every new bucket is prepended; rehash reverses the
// existing list because every bucket remains unique at load factor one.
fn gcc_contiguous_node_order(count: usize) -> Vec<usize> {
    const PRIMES: &[usize] = &[
        13, 29, 59, 127, 257, 541, 1109, 2357, 5087, 10273, 20753, 42043, 85229, 172933, 351061,
        712697, 1447153, 2938679, 5967347,
    ];
    let mut order = VecDeque::new();
    let mut limit = 0;
    let mut prime = 0;
    for id in 0..count {
        if id >= limit {
            if id > 0 {
                order.make_contiguous().reverse();
            }
            limit = PRIMES.get(prime).copied().unwrap_or(usize::MAX);
            prime += 1;
        }
        order.push_front(id);
    }
    order.into_iter().collect()
}

/// Exact active MinimizerAligner(3,-1,-1,-1) overlap DP and traceback ties.
pub fn native_trim_alignment(reference: &[u64], query: &[u64]) -> Result<Vec<(u32, u32)>> {
    if reference.is_empty() || query.is_empty() {
        return Ok(Vec::new());
    }
    let width = query
        .len()
        .checked_add(1)
        .context("alignment width overflow")?;
    let size = reference
        .len()
        .checked_add(1)
        .and_then(|n| n.checked_mul(width))
        .context("alignment size overflow")?;
    let mut scores = Vec::new();
    scores
        .try_reserve_exact(size)
        .context("allocate native token alignment")?;
    scores.resize(size, 0i32);
    for i in 1..=reference.len() {
        for j in 1..=query.len() {
            scores[i * width + j] = (scores[(i - 1) * width + j - 1]
                + if reference[i - 1] == query[j - 1] {
                    3
                } else {
                    -1
                })
            .max(scores[(i - 1) * width + j] - 1)
            .max(scores[i * width + j - 1] - 1);
        }
    }
    let (mut i, mut j, mut best) = (0, 0, i32::MIN);
    for column in 1..=query.len() {
        let score = scores[reference.len() * width + column];
        if score >= best {
            i = reference.len();
            j = column;
            best = score;
        }
    }
    for row in 1..=reference.len() {
        let score = scores[row * width + query.len()];
        if score >= best {
            i = row;
            j = query.len();
            best = score;
        }
    }
    let mut alignment = Vec::new();
    while i > 0 && j > 0 {
        let score = scores[i * width + j];
        if score
            == scores[(i - 1) * width + j - 1]
                + if reference[i - 1] == query[j - 1] {
                    3
                } else {
                    -1
                }
        {
            alignment.push(((i - 1) as u32, (j - 1) as u32));
            i -= 1;
            j -= 1;
        } else if score == scores[(i - 1) * width + j] - 1 {
            alignment.push(((i - 1) as u32, GAP));
            i -= 1;
        } else {
            ensure!(
                score == scores[i * width + j - 1] - 1,
                "native trimming traceback has no predecessor"
            );
            alignment.push((GAP, (j - 1) as u32));
            j -= 1;
        }
    }
    alignment.reverse();
    Ok(alignment)
}

pub fn weighted_token_consensus(
    seed: &NativeMinimizerRead,
    donors: &[(NativeMinimizerRead, ChainingAlignment)],
) -> Result<NativeMinimizerRead> {
    ensure!(
        seed.tokens.len() == seed.qualities.len(),
        "seed token/quality lengths differ"
    );
    if seed.tokens.is_empty() {
        return Ok(seed.clone());
    }
    let mut graph = WeightedPoa::new(seed);
    for (donor, alignment) in donors {
        graph.add(seed, donor, alignment)?;
    }
    let mut result = graph.consensus(seed);
    let alignment = native_trim_alignment(&result.tokens, &seed.tokens)?;
    let mut first = None;
    let mut end = 0;
    for (r, q) in alignment {
        if r != GAP && q != GAP && result.tokens[r as usize] == seed.tokens[q as usize] {
            first.get_or_insert(r as usize);
            end = r as usize + 1;
        }
    }
    let Some(first) = first else {
        result.tokens.clear();
        result.qualities.clear();
        return Ok(result);
    };
    result.tokens = result.tokens[first..end].to_vec();
    result.qualities = result.qualities[first..end].to_vec();
    Ok(result)
}

#[derive(Clone)]
struct RecruitRead {
    id: usize,
    tokens: Vec<u64>,
    positions: Vec<u32>,
    /// Disconnected window-selected paths cannot be corrected as one chain.
    /// Their exact independently selected sparse paths are retained separately.
    disconnected_segments: Option<Vec<Vec<u64>>>,
    source_excluded: bool,
}
#[derive(Clone, Copy)]
struct PairPosting {
    target: usize,
    position: i32,
    index: i32,
    reverse: bool,
}
#[derive(Clone, Copy, Debug)]
struct DonorScore {
    read: usize,
    score: i32,
}

fn pair_key(a: u64, b: u64) -> ((u64, u64), bool) {
    if a <= b {
        ((a, b), false)
    } else {
        ((b, a), true)
    }
}

/// The native ReadMapper uses a separate pair-chain score before its
/// high-density chainer. It scores target-pair gaps, with identical positional
/// predecessor gates and strict best-score ties.
fn low_pair_chain(anchors: &mut [Anchor], band: i64) -> Option<(i32, Vec<usize>)> {
    if anchors.is_empty() {
        return None;
    }
    anchors.sort_unstable_by_key(|a| (a.reference_position, a.query_position));
    let mut scores = vec![0f32; anchors.len()];
    let mut parents = vec![None; anchors.len()];
    for i in 0..anchors.len() {
        let current = anchors[i];
        let mut best = 0f32;
        let mut parent = None;
        for j in (0..i).rev() {
            if (i - j) as i64 > band {
                break;
            }
            let previous = anchors[j];
            if current.reverse != previous.reverse
                || current.reference_position == previous.reference_position
                || current.query_position == previous.query_position
            {
                continue;
            }
            let dr = i64::from(current.reference_position) - i64::from(previous.reference_position);
            let dq = if current.reverse {
                i64::from(previous.query_position) - i64::from(current.query_position)
            } else {
                i64::from(current.query_position) - i64::from(previous.query_position)
            };
            if dr > 5000
                || dq > 5000
                || dr <= 0
                || (dr - dq).abs() > 100
                || (current.reverse && current.query_position > previous.query_position)
                || (!current.reverse && current.query_position < previous.query_position)
            {
                continue;
            }
            let score = scores[j] + (20f32 - (dr - dq).abs() as f32);
            if score > best {
                best = score;
                parent = Some(j);
            }
        }
        if let Some(parent) = parent {
            scores[i] = best;
            parents[i] = Some(parent);
        } else {
            scores[i] = 20.;
        }
    }
    let mut best = 0f32;
    let mut tail = None;
    for (i, &score) in scores.iter().enumerate() {
        if score > best {
            best = score;
            tail = Some(i);
        }
    }
    let mut chain = Vec::new();
    while let Some(i) = tail {
        chain.push(i);
        tail = parents[i];
    }
    if chain.len() < 3 {
        return None;
    }
    // Native best chain is traced from its end to its start here. The gap
    // score uses the absolute span regardless of that orientation.
    let first = anchors[*chain.first()?].query_index;
    let last = anchors[*chain.last()?].query_index;
    let count = chain.len() as i32;
    let differences = (first - last).abs() + 1 - count;
    let mut positions: Vec<_> = chain
        .into_iter()
        .map(|i| anchors[i].query_index as usize)
        .collect();
    if first > last {
        positions.reverse();
    }
    Some((count - differences, positions))
}

fn retain_score(queue: &mut Vec<DonorScore>, value: DonorScore, depth: usize) {
    if depth == 0 {
        return;
    }
    if queue.len() < depth {
        queue.push(value);
        return;
    }
    let worst = queue
        .iter()
        .enumerate()
        .min_by_key(|(_, v)| (v.score, std::cmp::Reverse(v.read)))
        .unwrap()
        .0;
    if (value.score, std::cmp::Reverse(value.read))
        >= (queue[worst].score, std::cmp::Reverse(queue[worst].read))
    {
        queue[worst] = value;
    }
}

fn direction(sequence: &[u8], start: usize, k: usize) -> bool {
    let mut forward = 0u64;
    let mut reverse = 0u64;
    for (i, &base) in sequence[start..start + k].iter().enumerate() {
        let code = u64::from((base >> 1) & 3);
        forward = (forward << 2) | code;
        reverse |= (code ^ 2) << (2 * i);
    }
    reverse < forward
}

fn raw_minimizers_with_segments(
    sequence: &[u8],
    quality: Option<&[u8]>,
    id: usize,
    sketch: SketchConfig,
    excluded: &HashSet<u64>,
) -> (NativeMinimizerRead, Vec<usize>) {
    let parsed = sketch_metamdbg_unfiltered(sequence, id, sketch);
    let mut read = NativeMinimizerRead {
        read_id: id,
        tokens: Vec::new(),
        positions: Vec::new(),
        qualities: Vec::new(),
        directions: Vec::new(),
        read_length: sequence.len(),
    };
    let mut segment_ends = Vec::with_capacity(parsed.segments.len());
    for segment in parsed.segments {
        for anchor in segment {
            if excluded.contains(&anchor.token) {
                continue;
            }
            let start = anchor.start as usize;
            read.tokens.push(anchor.token);
            read.positions.push(anchor.start);
            read.directions.push(if sketch.is_simd_profile() {
                let (token, reverse) = windowed_token_direction(&sequence[start..start + sketch.k])
                    .expect("SIMD selector emits only canonical DNA k-mers");
                debug_assert_eq!(token, anchor.token);
                reverse
            } else {
                direction(sequence, start, sketch.k)
            });
            read.qualities.push(quality.map_or(1, |q| {
                q[start..start + sketch.k]
                    .iter()
                    .map(|x| x.wrapping_sub(33))
                    .min()
                    .unwrap_or(1)
            }));
        }
        if segment_ends.last().copied().unwrap_or(0) < read.tokens.len() {
            segment_ends.push(read.tokens.len());
        }
    }
    (read, segment_ends)
}

struct DenseStore {
    file: File,
    path: TempPath,
    offsets: Vec<u64>,
    token_bytes: u8,
    /// Independently selected assembly-density records. Modern profiles do not
    /// pass through the historical u32-token projection below.
    low: Option<Box<DenseStore>>,
    /// Only disconnected reads allocate boundary metadata.
    segment_ends: HashMap<usize, Vec<usize>>,
    /// These reads are retained as separate low paths, but do not donate or
    /// receive a falsely continuous correction chain across ambiguous DNA.
    disconnected: HashSet<usize>,
}
impl DenseStore {
    fn low_read(&self, read: &NativeMinimizerRead, density: f64) -> Result<NativeMinimizerRead> {
        if let Some(low) = &self.low {
            Ok(low.get(read.read_id)?.0)
        } else {
            Ok(read.legacy_low(density))
        }
    }

    fn disconnected_low_segments(&self, read: &NativeMinimizerRead) -> Option<Vec<Vec<u64>>> {
        let low = self.low.as_ref()?;
        if !self.disconnected.contains(&read.read_id) {
            return None;
        }
        let ends = low.segment_ends.get(&read.read_id);
        let mut begin = 0;
        let mut segments = Vec::new();
        for &end in ends.map_or(&[][..], Vec::as_slice) {
            segments.push(read.tokens[begin..end].to_vec());
            begin = end;
        }
        if begin < read.tokens.len() {
            segments.push(read.tokens[begin..].to_vec());
        }
        Some(segments)
    }

    fn get(&self, id: usize) -> Result<(NativeMinimizerRead, bool)> {
        ensure!(
            id + 1 < self.offsets.len(),
            "native dense mRead ID outside store"
        );
        let length = usize::try_from(self.offsets[id + 1] - self.offsets[id])?;
        let mut bytes = vec![0; length];
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.read_exact_at(&mut bytes, self.offsets[id])?;
        }
        #[cfg(not(unix))]
        {
            use std::io::{Seek, SeekFrom};
            let mut f = File::open(&self.path)?;
            f.seek(SeekFrom::Start(self.offsets[id]))?;
            f.read_exact(&mut bytes)?;
        }
        decode_dense(&mut bytes.as_slice(), self.token_bytes)
    }
    fn each_batch(
        &self,
        budget: usize,
        mut callback: impl FnMut(&[(NativeMinimizerRead, bool)]) -> Result<()>,
    ) -> Result<()> {
        let mut r = BufReader::new(File::open(&self.path)?);
        let mut batch = Vec::new();
        let mut bytes = 0usize;
        for _ in 0..self.offsets.len() - 1 {
            let item = decode_dense(&mut r, self.token_bytes)?;
            let size = item.0.tokens.len().saturating_mul(24).saturating_add(128);
            ensure!(
                size <= budget,
                "one high-density mRead exceeds correction batch budget"
            );
            if !batch.is_empty() && (bytes > budget - size || batch.len() >= 1024) {
                callback(&batch)?;
                batch.clear();
                bytes = 0;
            }
            bytes += size;
            batch.push(item);
        }
        if !batch.is_empty() {
            callback(&batch)?;
        }
        Ok(())
    }
}
fn decode_dense(r: &mut impl Read, token_bytes: u8) -> Result<(NativeMinimizerRead, bool)> {
    let id = usize::try_from(read_u64(r)?)?;
    let length = read_u32(r)? as usize;
    let count = read_u32(r)? as usize;
    let mut flag = [0];
    r.read_exact(&mut flag)?;
    let mut read = NativeMinimizerRead {
        read_id: id,
        read_length: length,
        tokens: Vec::with_capacity(count),
        positions: Vec::with_capacity(count),
        qualities: Vec::with_capacity(count),
        directions: Vec::with_capacity(count),
    };
    for _ in 0..count {
        read.tokens.push(if token_bytes == 4 {
            u64::from(read_u32(r)?)
        } else {
            read_u64(r)?
        });
        read.positions.push(read_u32(r)?);
        let mut q = [0; 2];
        r.read_exact(&mut q)?;
        read.qualities.push(q[0]);
        read.directions.push(q[1] != 0);
    }
    Ok((read, flag[0] != 0))
}
fn encode_dense(
    w: &mut impl Write,
    read: &NativeMinimizerRead,
    low_complexity: bool,
    token_bytes: u8,
) -> Result<usize> {
    w.write_all(&(read.read_id as u64).to_le_bytes())?;
    w.write_all(&u32::try_from(read.read_length)?.to_le_bytes())?;
    w.write_all(&u32::try_from(read.tokens.len())?.to_le_bytes())?;
    w.write_all(&[u8::from(low_complexity)])?;
    for (i, &token) in read.tokens.iter().enumerate() {
        if token_bytes == 4 {
            w.write_all(&u32::try_from(token)?.to_le_bytes())?;
        } else {
            w.write_all(&token.to_le_bytes())?;
        }
        w.write_all(&read.positions[i].to_le_bytes())?;
        w.write_all(&[read.qualities[i], u8::from(read.directions[i])])?;
    }
    Ok(17 + read.tokens.len() * (usize::from(token_bytes) + 6))
}

fn excluded_minimizers(
    store: &ReadStore,
    sketch: SketchConfig,
    batch: usize,
) -> Result<HashSet<u64>> {
    let mut counts: HashMap<u64, u32> = HashMap::new();
    let mut insertion_order = Vec::new();
    let mut first = 0;
    while first < store.len().min(1_000_000) {
        let mut ids = Vec::new();
        let mut bases = 0;
        while first < store.len().min(1_000_000) {
            let (_, n) = store.metadata(first)?;
            if !ids.is_empty() && bases + n > batch {
                break;
            }
            ids.push(first);
            bases += n;
            first += 1;
        }
        let per_read: Result<Vec<_>> = ids
            .par_iter()
            .map(|&id| {
                let (_, sequence) = store.get(id)?;
                Ok(sketch_metamdbg_unfiltered(&sequence, id, sketch))
            })
            .collect();
        for read in per_read? {
            for anchor in read.segments.into_iter().flatten() {
                if let Some(count) = counts.get_mut(&anchor.token) {
                    *count += 1;
                } else {
                    counts.insert(anchor.token, 1);
                    insertion_order.push(anchor.token);
                }
            }
        }
    }
    // Count ties have no explicit native comparator. Preserve the pinned
    // single-thread libstdc++ iteration/introsort result rather than adding a
    // token-value tie rule. Parallel native input may itself reorder these ties.
    let mut ranked: Vec<_> = gcc_u32_map_order(&insertion_order)
        .into_iter()
        .map(|i| {
            let token = insertion_order[i];
            (token, counts[&token])
        })
        .collect();
    gcc_sort_counts(&mut ranked);
    let count = ((ranked.len() as f32 * 0.00001f32) as usize)
        .max(1)
        .min(ranked.len());
    Ok(ranked.into_iter().take(count).map(|x| x.0).collect())
}

const GCC_BUCKETS: &[usize] = &[
    13, 29, 59, 127, 257, 541, 1109, 2357, 5087, 10273, 20753, 42043, 85229, 172933, 351061,
    712697, 1447153, 2938679, 5967347, 12117689, 24607243, 49969847, 101473717, 206062531,
    418451333, 849749479, 1725587117,
];

fn gcc_u32_map_order(keys: &[u64]) -> Vec<usize> {
    const NONE: usize = usize::MAX;
    fn insert(
        id: usize,
        bucket: usize,
        buckets: &mut [usize],
        next: &mut [usize],
        previous: &mut [usize],
        head: &mut usize,
    ) {
        let old = buckets[bucket];
        if old == NONE {
            next[id] = *head;
            previous[id] = NONE;
            if *head != NONE {
                previous[*head] = id;
            }
            *head = id;
        } else {
            let before = previous[old];
            next[id] = old;
            previous[id] = before;
            previous[old] = id;
            if before == NONE {
                *head = id;
            } else {
                next[before] = id;
            }
        }
        buckets[bucket] = id;
    }
    let mut head = NONE;
    let mut buckets = Vec::new();
    let mut next = vec![NONE; keys.len()];
    let mut previous = vec![NONE; keys.len()];
    let mut prime = 0;
    for id in 0..keys.len() {
        if id >= buckets.len() {
            let size = GCC_BUCKETS
                .get(prime)
                .copied()
                .unwrap_or_else(|| buckets.len().saturating_mul(2).saturating_add(1));
            prime += 1;
            let mut old = Vec::with_capacity(id);
            let mut node = head;
            while node != NONE {
                old.push(node);
                node = next[node];
            }
            buckets = vec![NONE; size];
            head = NONE;
            for node in old {
                insert(
                    node,
                    keys[node] as usize % size,
                    &mut buckets,
                    &mut next,
                    &mut previous,
                    &mut head,
                );
            }
        }
        insert(
            id,
            keys[id] as usize % buckets.len(),
            &mut buckets,
            &mut next,
            &mut previous,
            &mut head,
        );
    }
    let mut order = Vec::with_capacity(keys.len());
    let mut node = head;
    while node != NONE {
        order.push(node);
        node = next[node];
    }
    order
}

fn gcc_sort_counts(values: &mut [(u64, u32)]) {
    fn less(a: (u64, u32), b: (u64, u32)) -> bool {
        a.1 > b.1
    }
    fn push_heap(a: &mut [(u64, u32)], mut hole: usize, top: usize, value: (u64, u32)) {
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
    fn adjust_heap(a: &mut [(u64, u32)], mut hole: usize, len: usize, value: (u64, u32)) {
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
    fn heap_sort(a: &mut [(u64, u32)]) {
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
    fn introsort(a: &mut [(u64, u32)], mut first: usize, mut last: usize, mut depth: usize) {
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
        // Retain first as an explicit mutable local to match the two-end
        // native signature; it is intentionally unchanged by the tail loop.
        let _ = &mut first;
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

fn dense_token_bytes(sketch: SketchConfig) -> u8 {
    if !sketch.is_segmented_profile() || sketch.k <= 16 {
        4
    } else {
        8
    }
}

/// Read original DNA/qualities once per bounded batch and independently run
/// both profiles. Window positions need independent selection; universal
/// density profiles retain their full-width token and coordinate semantics.
fn dense_store_profiles(
    store: &ReadStore,
    high: SketchConfig,
    low: Option<SketchConfig>,
    excluded: &HashSet<u64>,
    scratch: &Path,
    budget: usize,
) -> Result<DenseStore> {
    let mut file = tempfile::Builder::new()
        .prefix("correction-overlap-mreads-")
        .tempfile_in(scratch)?;
    let mut low_file = low
        .map(|_| {
            tempfile::Builder::new()
                .prefix("correction-assembly-mreads-")
                .tempfile_in(scratch)
        })
        .transpose()?;
    let mut offsets = Vec::with_capacity(store.len() + 1);
    let mut low_offsets = low.map(|_| Vec::with_capacity(store.len() + 1));
    let mut low_segment_ends = HashMap::new();
    let mut disconnected = HashSet::new();
    let (mut position, mut low_position) = (0u64, 0u64);
    let token_bytes = dense_token_bytes(high);
    {
        let mut writer = BufWriter::new(file.as_file_mut());
        let mut low_writer = low_file.as_mut().map(|f| BufWriter::new(f.as_file_mut()));
        let mut first = 0;
        while first < store.len() {
            let mut ids = Vec::new();
            let mut bases = 0;
            while first < store.len() {
                let (_, n) = store.metadata(first)?;
                if !ids.is_empty() && bases + n > budget {
                    break;
                }
                ids.push(first);
                bases += n;
                first += 1;
            }
            let reads: Result<Vec<_>> = ids
                .par_iter()
                .map(|&id| {
                    let (_, sequence, quality) = store.get_with_quality(id)?;
                    let complex = crate::minimizer::metamdbg_sequence_complexity(&sequence) > 5.;
                    let (dense_read, high_ends) = raw_minimizers_with_segments(
                        &sequence,
                        quality.as_deref(),
                        id,
                        high,
                        excluded,
                    );
                    let sparse = low.map(|profile| {
                        raw_minimizers_with_segments(
                            &sequence,
                            quality.as_deref(),
                            id,
                            profile,
                            excluded,
                        )
                    });
                    let split = !complex
                        && low.is_some()
                        && (high_ends.len() > 1
                            || sparse.as_ref().is_some_and(|(_, ends)| ends.len() > 1));
                    Ok((dense_read, complex, split, sparse))
                })
                .collect();
            for (read, complex, split, sparse) in reads? {
                offsets.push(position);
                position += encode_dense(&mut writer, &read, complex || split, token_bytes)? as u64;
                if split {
                    disconnected.insert(read.read_id);
                }
                if let Some((sparse, ends)) = sparse {
                    low_offsets
                        .as_mut()
                        .expect("low offsets")
                        .push(low_position);
                    low_position += encode_dense(
                        low_writer.as_mut().expect("low writer"),
                        &sparse,
                        complex,
                        dense_token_bytes(low.expect("low profile")),
                    )? as u64;
                    if ends.len() > 1 {
                        low_segment_ends.insert(read.read_id, ends);
                    }
                }
            }
        }
        writer.flush()?;
        if let Some(writer) = &mut low_writer {
            writer.flush()?;
        }
    }
    offsets.push(position);
    let (file, path) = file.into_parts();
    let low_store = low_file.map(|file| {
        let (file, path) = file.into_parts();
        let mut offsets = low_offsets.expect("low offsets");
        offsets.push(low_position);
        Box::new(DenseStore {
            file,
            path,
            offsets,
            token_bytes: dense_token_bytes(low.expect("low profile")),
            low: None,
            segment_ends: low_segment_ends,
            disconnected: HashSet::new(),
        })
    });
    Ok(DenseStore {
        file,
        path,
        offsets,
        token_bytes,
        low: low_store,
        segment_ends: HashMap::new(),
        disconnected,
    })
}

fn recruit(
    targets: &[RecruitRead],
    dense: &DenseStore,
    config: &NativeCorrectionConfig,
    density: f64,
) -> Result<Vec<Vec<usize>>> {
    let mut index: HashMap<(u64, u64), Vec<PairPosting>> = HashMap::new();
    for (target, read) in targets.iter().enumerate() {
        if read.tokens.len() < 10 {
            continue;
        }
        for (i, pair) in read.tokens.windows(2).enumerate() {
            let (key, reverse) = pair_key(pair[0], pair[1]);
            index.entry(key).or_default().push(PairPosting {
                target,
                position: ((u64::from(read.positions[i]) + u64::from(read.positions[i + 1])) / 2)
                    as i32,
                index: i as i32,
                reverse,
            });
        }
    }
    let mut queues: Vec<Vec<Vec<DonorScore>>> = targets
        .iter()
        .map(|r| (0..r.tokens.len()).map(|_| Vec::new()).collect())
        .collect();
    let band = (2500f32 * config.correction_density as f32) as i64;
    dense.each_batch(config.batch_bases.saturating_mul(8), |batch| {
        let all: Result<Vec<_>> = batch
            .par_iter()
            .map(|(donor, complex)| -> Result<_> {
                if *complex {
                    return Ok((donor.read_id, Vec::new()));
                }
                let low = dense.low_read(donor, density)?;
                let mut grouped: HashMap<usize, Vec<Anchor>> = HashMap::new();
                for (i, pair) in low.tokens.windows(2).enumerate() {
                    let (key, reverse) = pair_key(pair[0], pair[1]);
                    if let Some(values) = index.get(&key) {
                        let position = ((u64::from(low.positions[i])
                            + u64::from(low.positions[i + 1]))
                            / 2) as i32;
                        for posting in values {
                            if targets[posting.target].id == donor.read_id {
                                continue;
                            }
                            grouped.entry(posting.target).or_default().push(Anchor {
                                reference_position: position,
                                query_position: posting.position,
                                reverse: reverse != posting.reverse,
                                reference_index: i as i32,
                                query_index: posting.index,
                            });
                        }
                    }
                }
                let mut chains = Vec::new();
                for (target, mut anchors) in grouped {
                    if let Some((score, positions)) = low_pair_chain(&mut anchors, band) {
                        chains.push((target, score, positions));
                    }
                }
                Ok((donor.read_id, chains))
            })
            .collect();
        for (id, chains) in all? {
            for (target, score, positions) in chains {
                for position in positions {
                    retain_score(
                        &mut queues[target][position],
                        DonorScore { read: id, score },
                        config.depth,
                    );
                }
            }
        }
        Ok(())
    })?;
    let donors = queues
        .into_iter()
        .map(|read| {
            let mut values: Vec<_> = read
                .into_iter()
                .flatten()
                .map(|s| s.read)
                .collect::<HashSet<_>>()
                .into_iter()
                .collect();
            values.sort_unstable();
            values
        })
        .collect();
    Ok(donors)
}

fn corrected_one(
    reference: &NativeMinimizerRead,
    ids: &[usize],
    dense: &DenseStore,
    sketch: SketchConfig,
    config: &NativeCorrectionConfig,
) -> Result<(NativeMinimizerRead, usize)> {
    let low = dense.low_read(reference, sketch.density)?;
    let fallback = || {
        if sketch.is_segmented_profile() {
            low.clone()
        } else {
            reference.clone()
        }
    };
    if low.tokens.len() < 10 || ids.is_empty() {
        return Ok((fallback(), 0));
    }
    let band = (2500f32 * config.correction_density as f32) as i64;
    let mut donors = Vec::new();
    for &id in ids {
        let (query, _) = dense.get(id)?;
        let mut matches = anchors(reference, &query);
        let alignment = compute_chaining_alignment(
            &mut matches,
            reference.view(),
            query.view(),
            sketch.k,
            band,
        )?;
        if alignment.align_length < config.min_overlap as u32
            || alignment.identity < config.min_identity as f32
            || alignment.overhang_start > 1000
            || alignment.overhang_end > 1000
            || alignment.alignment.is_empty()
        {
            continue;
        }
        let mut donor = dense.low_read(&query, sketch.density)?;
        if donor.tokens.len() < 10 {
            continue;
        }
        if alignment.query_reversed {
            donor = donor.reverse_for_sketch(sketch);
        }
        let mut matches = anchors(&low, &donor);
        let alignment =
            compute_chaining_alignment(&mut matches, low.view(), donor.view(), sketch.k, band)?;
        donors.push((donor, alignment));
    }
    if donors.is_empty() {
        return Ok((fallback(), 0));
    }
    let corrected = weighted_token_consensus(&low, &donors)?;
    Ok((corrected, donors.len()))
}

/// Bounded target batches preserve native donor selection semantics; immutable
/// source DNA and full qualities are read from ReadStore. Native drops graph
/// reads below first_k and does not invent positions for corrected tokens.
pub fn correct_mreads(
    store: &ReadStore,
    sketch: SketchConfig,
    config: &NativeCorrectionConfig,
    scratch: &Path,
) -> Result<(NativeCorrectedReads, NativeCorrectionStats)> {
    sketch.validate()?;
    store.validate_selector(sketch)?;
    ensure!(
        !sketch.homopolymer_compression,
        "native nanopore correction requires non-HPC minimizers"
    );
    ensure!(
        config.memory_gb > 0 && config.depth > 0 && config.first_k > 0,
        "invalid native correction memory/depth/first k"
    );
    ensure!(
        config.correction_density > 0.
            && config.correction_density <= 1.
            && (sketch.window_size.is_some() || config.correction_density >= sketch.density),
        "invalid correction density"
    );
    ensure!(
        (0.0..=1.0).contains(&config.min_identity) && config.min_overlap <= u32::MAX as usize,
        "invalid correction overlap filter"
    );
    std::fs::create_dir_all(scratch)?;
    let high = SketchConfig {
        density: config.correction_density,
        window_size: if let Some(window) = sketch.window_size {
            Some(window_from_density(config.correction_density)?.min(window))
        } else {
            None
        },
        ..sketch
    };
    let mut resolved = config.clone();
    if let Some(window) = sketch.window_size {
        resolved.correction_density = high.effective_density();
        log::debug!(
            "Windowed ONT correction: assembly k={} / w={}, overlap w={}; independent SIMD selections",
            sketch.k,
            window,
            high.window_size.expect("windowed")
        );
    } else if sketch.is_universal() {
        log::debug!(
            "Universal ONT correction: profile={}, assembly k={} / density={}, overlap density={}; independent selections",
            sketch.profile_id(),
            sketch.k,
            sketch.density,
            high.density
        );
    }
    let config = &resolved;
    let excluded = excluded_minimizers(store, high, config.batch_bases)?;
    let dense = dense_store_profiles(
        store,
        high,
        sketch.is_segmented_profile().then_some(sketch),
        &excluded,
        scratch,
        config.batch_bases,
    )?;
    let mut stats = NativeCorrectionStats {
        source_reads: store.len(),
        excluded_repetitive_tokens: excluded.into_iter().collect(),
        assembly_window: sketch.window_size,
        overlap_window: high.window_size,
        selector_profile: sketch.is_murmur3().then(|| sketch.profile_id().to_owned()),
        independently_sketched_assembly_reads: if sketch.is_segmented_profile() {
            store.len()
        } else {
            0
        },
        ..NativeCorrectionStats::default()
    };
    stats.excluded_repetitive_tokens.sort_unstable();
    let memory = config
        .memory_gb
        .checked_mul(1_000_000_000)
        .context("correction byte budget overflow")?;
    let target_budget = (memory / 16).max(config.batch_bases);
    let mut targets = Vec::new();
    let mut used = 0;
    let mut out = tempfile::Builder::new()
        .prefix("native-corrected-mreads-")
        .tempfile_in(scratch)?;
    {
        let mut writer = BufWriter::new(out.as_file_mut());
        writer.write_all(if sketch.window_size.is_some() {
            WINDOWED_MAGIC
        } else if sketch.is_nt_hash_universal() {
            UNIVERSAL_MAGIC
        } else if sketch.is_murmur3() {
            MURMUR3_MAGIC
        } else {
            MAGIC
        })?;
        let mut run = |targets: &[RecruitRead]| -> Result<()> {
            if targets.is_empty() {
                return Ok(());
            }
            stats.target_partitions += 1;
            log::debug!(
                "Native ONT correction target batch {}: {} reads",
                stats.target_partitions,
                targets.len()
            );
            let recruited = recruit(targets, &dense, config, sketch.density)?;

            let corrected: Result<Vec<_>> = targets
                .par_iter()
                .zip(&recruited)
                .map(|(target, ids)| {
                    let (reference, _) = dense.get(target.id)?;
                    let initial = if target.source_excluded {
                        Vec::new()
                    } else {
                        dense.low_read(&reference, sketch.density)?.tokens
                    };
                    let (mut segments, accepted, split_fallback) = if target.source_excluded {
                        (Vec::new(), 0, false)
                    } else if let Some(segments) = &target.disconnected_segments {
                        (segments.clone(), 0, true)
                    } else {
                        let (corrected, accepted) =
                            corrected_one(&reference, ids, &dense, sketch, config)?;
                        let tokens = if sketch.is_segmented_profile() {
                            corrected.tokens
                        } else {
                            corrected.legacy_low(sketch.density).tokens
                        };
                        (vec![tokens], accepted, false)
                    };
                    let eligible = segments.iter().any(|tokens| tokens.len() >= config.first_k);
                    if !eligible {
                        segments.clear();
                    } else {
                        // Each disconnected path is independently admitted and
                        // purged: an ambiguous gap never creates a k-min-mer.
                        segments.retain(|tokens| tokens.len() >= config.first_k);
                        for tokens in &mut segments {
                            *tokens = purge_metamdbg_palindromes(
                                tokens,
                                config.first_k,
                                config.purge_last_k,
                            );
                        }
                    }
                    Ok((
                        target.id,
                        reference.read_length,
                        initial,
                        segments,
                        accepted,
                        ids.len(),
                        eligible,
                        split_fallback,
                    ))
                })
                .collect();
            for (id, length, initial, segments, accepted, recruited, eligible, split_fallback) in
                corrected?
            {
                stats.source_bases += length as u64;
                stats.input_minimizers += initial.len() as u64;
                stats.recruited_overlaps += recruited as u64;
                stats.accepted_overlaps += accepted as u64;

                let total_tokens: usize = segments.iter().map(Vec::len).sum();
                let changed =
                    total_tokens != initial.len() || segments.iter().flatten().ne(initial.iter());
                stats.corrected_reads += usize::from(changed);
                stats.disconnected_segment_fallback_reads += usize::from(split_fallback);
                // Legacy framing is kept for its fixture/oracle profile.
                // Segmented records carry explicit independent segment counts.
                if eligible {
                    writer.write_all(&(id as u64).to_le_bytes())?;
                    if sketch.is_segmented_profile() {
                        writer.write_all(&u32::try_from(segments.len())?.to_le_bytes())?;
                    }
                    for tokens in &segments {
                        writer.write_all(&u32::try_from(tokens.len())?.to_le_bytes())?;
                        for token in tokens {
                            writer.write_all(&token.to_le_bytes())?;
                            let product = if sketch.is_segmented_profile() {
                                (id as u64).wrapping_mul(*token)
                            } else {
                                u64::from((id as u32).wrapping_mul(*token as u32))
                            };
                            stats.correction_checksum = stats
                                .correction_checksum
                                .wrapping_add(product.wrapping_mul(total_tokens as u64));
                        }
                    }
                    stats.output_reads += 1;
                    stats.output_minimizers += total_tokens as u64;
                }
            }
            Ok(())
        };
        dense.each_batch(config.batch_bases.saturating_mul(8), |batch| {
            for (read, complex) in batch {
                let disconnected = dense.disconnected.contains(&read.read_id);
                let low = if *complex && !disconnected {
                    NativeMinimizerRead {
                        tokens: Vec::new(),
                        positions: Vec::new(),
                        qualities: Vec::new(),
                        directions: Vec::new(),
                        read_id: read.read_id,
                        read_length: read.read_length,
                    }
                } else {
                    dense.low_read(read, sketch.density)?
                };
                let disconnected_segments = dense.disconnected_low_segments(&low);
                // These Murmur targets have no recruitment keys, but their
                // sparse fallback is decoded and retained by the correction
                // batch. Its tokens are a subset of the dense Murmur tokens,
                // so account for that payload without another sparse read.
                let budget_tokens = if sketch.is_murmur3() && *complex && !disconnected {
                    read.tokens.len()
                } else {
                    low.tokens.len()
                };
                let size = budget_tokens
                    .saturating_mul(config.depth.saturating_mul(16).saturating_add(128))
                    .saturating_add(256);
                ensure!(
                    size <= target_budget,
                    "one native correction reference exceeds target budget"
                );
                if !targets.is_empty() && used > target_budget - size {
                    run(&targets)?;
                    targets.clear();
                    used = 0;
                }
                used += size;
                targets.push(RecruitRead {
                    id: read.read_id,
                    tokens: if disconnected { Vec::new() } else { low.tokens },
                    positions: if disconnected {
                        Vec::new()
                    } else {
                        low.positions
                    },
                    disconnected_segments,
                    // Native read selection removes low-complexity recruitment
                    // keys, but correction re-extracts the original DNA and
                    // writes its sparse fallback when no donors were found.
                    // Keep the earlier NtHash/window exclusion policy separate
                    // from Murmur's native-compatible correction semantics.
                    source_excluded: sketch.is_simd_profile() && *complex && !disconnected,
                });
            }
            Ok(())
        })?;
        run(&targets)?;
        writer.flush()?;
    }
    let count = stats.output_reads;
    let (file, path) = out.into_parts();
    drop(file);
    Ok((NativeCorrectedReads { path, count }, stats))
}
