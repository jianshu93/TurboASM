//! TurboANI-derived ANI core; MIT attribution is retained in LICENSE.
use std::time::Instant;

use anyhow::Result;

use crate::ani::candidate_window::L1Candidate;
use crate::ani::simd_minimizer::{Minimizer, MinimizerMode};
use crate::ani::{AniConfig, HashValue, Offset, QuerySketch, ReferenceIndex, SeqId};

#[derive(Debug, Clone)]
pub(crate) struct MappingResult {
    pub(crate) query_seq_id: usize,
    pub(crate) ref_seq_id: SeqId,
    pub(crate) ref_start: Offset,
    pub(crate) ref_end: Offset,
    pub(crate) identity: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct L2Stats {
    pub(crate) windows: u64,
    pub(crate) ref_sketches: u64,
    pub(crate) coord_count: usize,
    pub(crate) reference_minimizers: usize,
    pub(crate) ref_hash_ns: u128,
    pub(crate) ref_sketch_ns: u128,
    pub(crate) distance_ns: u128,
}

/// Reusable buffers for one L2 candidate.
///
/// Nothing in here carries across candidates, so one instance is threaded down
/// from `map_fragment` and reset per candidate rather than rebuilt.
#[derive(Debug, Default)]
pub(crate) struct L2Scratch {
    rank_indexed: Vec<RankIndexedMinimizer>,
    local_keys: Vec<HashValue>,
    local_groups: Vec<u32>,
    local_stamps: Vec<u32>,
    local_epoch: u32,
    group_gaps: Vec<u32>,
    rank_mapper: QueryRankSlideMapper,
}

impl L2Scratch {
    pub(crate) fn new() -> Self {
        Self::default()
    }
}

const QUERY_TOKEN: u32 = 1 << 31;
const TOKEN_INDEX_MASK: u32 = QUERY_TOKEN - 1;
const GROUP_INDEX_BITS: u32 = 16;
const GROUP_INDEX_MASK: u32 = (1 << GROUP_INDEX_BITS) - 1;

#[derive(Debug, Clone, Copy)]
struct RankIndexedMinimizer {
    wpos: Offset,
    token: u32,
}

#[inline]
fn group_index(token: u32) -> usize {
    (token & GROUP_INDEX_MASK) as usize
}

#[inline]
fn group_gap(token: u32) -> usize {
    (token >> GROUP_INDEX_BITS) as usize
}

/// Exact bottom-s maintenance after partitioning reference-only hashes into
/// the gaps between sorted query hashes.
///
/// If `g[b]` is the number of active distinct reference-only hashes in gap b,
/// then the number p of query hashes in bottom-s is the smallest p satisfying
/// `p + sum(g[0..=p]) >= s`. One unique insertion or deletion moves p by at
/// most one, so every slide event remains O(1).
#[derive(Debug, Default)]
struct QueryRankSlideMapper {
    query_ref_count: Vec<u32>,
    group_ref_count: Vec<u32>,
    gap_count: Vec<u32>,
    included_queries: usize,
    prefix_gap_count: usize,
    shared: usize,
}

impl QueryRankSlideMapper {
    fn reset(&mut self, query_len: usize, group_len: usize) {
        self.query_ref_count.clear();
        self.query_ref_count.resize(query_len, 0);
        self.group_ref_count.clear();
        self.group_ref_count.resize(group_len, 0);
        self.gap_count.clear();
        self.gap_count.resize(query_len + 1, 0);
        self.included_queries = query_len;
        self.prefix_gap_count = 0;
        self.shared = 0;
    }

    #[inline]
    fn shared(&self) -> usize {
        self.shared
    }

    fn initialize_refs<I>(&mut self, query_len: usize, group_len: usize, tokens: I)
    where
        I: IntoIterator<Item = u32>,
    {
        self.reset(query_len, group_len);

        // Build multiplicities first, then derive the initial bottom-s boundary
        // once instead of moving it after every initial-window insertion.
        for token in tokens {
            if token & QUERY_TOKEN != 0 {
                let query_idx = (token & TOKEN_INDEX_MASK) as usize;
                self.query_ref_count[query_idx] += 1;
            } else {
                let group_idx = group_index(token);
                if self.group_ref_count[group_idx] == 0 {
                    self.gap_count[group_gap(token)] += 1;
                }
                self.group_ref_count[group_idx] += 1;
            }
        }

        let (included_queries, prefix_gap_count) = initial_boundary(&self.gap_count, query_len);
        self.included_queries = included_queries;
        self.prefix_gap_count = prefix_gap_count;
        self.shared = self.query_ref_count[..included_queries]
            .iter()
            .filter(|&&count| count != 0)
            .count();
    }

    #[inline]
    fn insert_ref(&mut self, token: u32, _group_gaps: &[u32]) {
        if token & QUERY_TOKEN != 0 {
            let query_idx = (token & TOKEN_INDEX_MASK) as usize;
            let count = &mut self.query_ref_count[query_idx];
            self.shared += (*count == 0 && query_idx < self.included_queries) as usize;
            *count += 1;
            return;
        }

        let group_idx = group_index(token);
        let count = &mut self.group_ref_count[group_idx];
        if *count != 0 {
            *count += 1;
            return;
        }
        *count = 1;

        let gap = group_gap(token);
        self.gap_count[gap] += 1;
        self.prefix_gap_count += (gap <= self.included_queries) as usize;

        let p = self.included_queries;
        if p != 0 {
            let preceding_gap_count = self.prefix_gap_count - self.gap_count[p] as usize;
            if (p - 1) + preceding_gap_count >= self.query_ref_count.len() {
                let removed_query = p - 1;
                if self.query_ref_count[removed_query] != 0 {
                    self.shared -= 1;
                }
                self.included_queries = removed_query;
                self.prefix_gap_count = preceding_gap_count;
            }
        }
    }

    #[inline]
    fn delete_ref(&mut self, token: u32, _group_gaps: &[u32]) {
        if token & QUERY_TOKEN != 0 {
            let query_idx = (token & TOKEN_INDEX_MASK) as usize;
            let count = &mut self.query_ref_count[query_idx];
            if *count == 0 {
                return;
            }
            *count -= 1;
            self.shared -= (*count == 0 && query_idx < self.included_queries) as usize;
            return;
        }

        let group_idx = group_index(token);
        let count = &mut self.group_ref_count[group_idx];
        if *count == 0 {
            return;
        }
        *count -= 1;
        if *count != 0 {
            return;
        }

        let gap = group_gap(token);
        self.gap_count[gap] -= 1;
        self.prefix_gap_count -= (gap <= self.included_queries) as usize;

        let p = self.included_queries;
        if p < self.query_ref_count.len() && p + self.prefix_gap_count < self.query_ref_count.len()
        {
            if self.query_ref_count[p] != 0 {
                self.shared += 1;
            }
            self.included_queries = p + 1;
            self.prefix_gap_count += self.gap_count[p + 1] as usize;
        }
    }

    #[inline]
    fn replace_ref(&mut self, outgoing: u32, incoming: u32, group_gaps: &[u32]) {
        if outgoing == incoming {
            return;
        }

        let outgoing_is_query = outgoing & QUERY_TOKEN != 0;
        let incoming_is_query = incoming & QUERY_TOKEN != 0;

        if outgoing_is_query && incoming_is_query {
            let outgoing_idx = (outgoing & TOKEN_INDEX_MASK) as usize;
            let incoming_idx = (incoming & TOKEN_INDEX_MASK) as usize;
            debug_assert!(self.query_ref_count[outgoing_idx] != 0);

            self.query_ref_count[outgoing_idx] -= 1;
            if self.query_ref_count[outgoing_idx] == 0 && outgoing_idx < self.included_queries {
                self.shared -= 1;
            }
            if self.query_ref_count[incoming_idx] == 0 && incoming_idx < self.included_queries {
                self.shared += 1;
            }
            self.query_ref_count[incoming_idx] += 1;
            return;
        }

        if !outgoing_is_query && !incoming_is_query {
            let outgoing_idx = group_index(outgoing);
            let incoming_idx = group_index(incoming);
            let outgoing_deactivates = self.group_ref_count[outgoing_idx] == 1;
            let incoming_activates = self.group_ref_count[incoming_idx] == 0;
            if outgoing_deactivates
                && incoming_activates
                && group_gap(outgoing) == group_gap(incoming)
            {
                self.group_ref_count[outgoing_idx] = 0;
                self.group_ref_count[incoming_idx] = 1;
                return;
            }
        }

        self.delete_ref(outgoing, group_gaps);
        self.insert_ref(incoming, group_gaps);
    }
}

#[inline]
fn initial_boundary(gap_count: &[u32], sketch_size: usize) -> (usize, usize) {
    let mut prefix = 0usize;
    for (p, &count) in gap_count.iter().enumerate() {
        prefix += count as usize;
        if p + prefix >= sketch_size {
            return (p, prefix);
        }
    }
    unreachable!("gap_count includes the terminal query gap")
}

impl L2Scratch {
    fn begin_local_groups(&mut self, expected_items: usize) {
        let capacity = expected_items.saturating_mul(2).max(8).next_power_of_two();
        if self.local_keys.len() < capacity {
            self.local_keys.resize(capacity, 0);
            self.local_groups.resize(capacity, 0);
            self.local_stamps.resize(capacity, 0);
            self.local_stamps.fill(0);
            self.local_epoch = 1;
        } else {
            self.local_epoch = self.local_epoch.wrapping_add(1);
            if self.local_epoch == 0 {
                self.local_stamps.fill(0);
                self.local_epoch = 1;
            }
        }
        self.group_gaps.clear();
    }

    #[inline]
    fn query_rank(
        query_hashes: &[HashValue],
        hash_prefix: &[u32; 257],
        hash: HashValue,
    ) -> (usize, bool) {
        let bucket = (hash >> 56) as usize;
        let lo = hash_prefix[bucket] as usize;
        let hi = hash_prefix[bucket + 1] as usize;
        let rank = lo + query_hashes[lo..hi].partition_point(|&query_hash| query_hash < hash);
        (rank, rank < hi && query_hashes[rank] == hash)
    }

    #[inline]
    fn local_group_for(&mut self, hash: HashValue, gap: usize) -> u32 {
        let mask = self.local_keys.len() - 1;
        let mut slot = hash as usize & mask;
        loop {
            if self.local_stamps[slot] != self.local_epoch {
                let group = self.group_gaps.len() as u32;
                debug_assert!(group <= GROUP_INDEX_MASK);
                debug_assert!(gap < (1usize << (31 - GROUP_INDEX_BITS)));
                let token = group | ((gap as u32) << GROUP_INDEX_BITS);
                self.local_stamps[slot] = self.local_epoch;
                self.local_keys[slot] = hash;
                self.local_groups[slot] = token;
                self.group_gaps.push(gap as u32);
                return token;
            }
            if self.local_keys[slot] == hash {
                return self.local_groups[slot];
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    fn rank_token(
        &mut self,
        query_hashes: &[HashValue],
        hash_prefix: &[u32; 257],
        hash: HashValue,
    ) -> u32 {
        let (query_rank, is_query_hash) = Self::query_rank(query_hashes, hash_prefix, hash);
        if is_query_hash {
            debug_assert!(query_rank < QUERY_TOKEN as usize);
            QUERY_TOKEN | query_rank as u32
        } else {
            self.local_group_for(hash, query_rank)
        }
    }

    fn build_rank_indexed(
        &mut self,
        query_hashes: &[HashValue],
        hash_prefix: &[u32; 257],
        reference_universe: &[Minimizer],
    ) {
        self.begin_local_groups(reference_universe.len());
        self.rank_indexed.clear();
        self.rank_indexed.reserve(reference_universe.len());

        for minimizer in reference_universe {
            let token = self.rank_token(query_hashes, hash_prefix, minimizer.hash);
            self.rank_indexed.push(RankIndexedMinimizer {
                wpos: minimizer.wpos,
                token,
            });
        }
    }
}

pub(crate) fn do_l2_mapping(
    query: &QuerySketch,
    candidate: L1Candidate,
    reference: &ReferenceIndex,
    config: &AniConfig,
    window_size: usize,
    scratch: &mut L2Scratch,
) -> Result<(Option<MappingResult>, L2Stats)> {
    if config.minimizer_mode == MinimizerMode::ScalarMinmer {
        return do_l2_mapping_minmer_intervals(query, candidate, reference, config, scratch);
    }
    do_l2_mapping_query_rank_exact(query, candidate, reference, config, window_size, scratch)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct MinmerL2Event {
    pos: Offset,
    is_start: bool,
    token: u32,
}

fn do_l2_mapping_minmer_intervals(
    query: &QuerySketch,
    candidate: L1Candidate,
    reference: &ReferenceIndex,
    config: &AniConfig,
    scratch: &mut L2Scratch,
) -> Result<(Option<MappingResult>, L2Stats)> {
    let mut stats = L2Stats::default();
    let Some(window_kmers) = query.len.checked_sub(config.kmer_size).map(|v| v + 1) else {
        return Ok((None, stats));
    };
    if window_kmers == 0
        || query.unique_hashes.is_empty()
        || candidate.range_end < candidate.range_start
    {
        return Ok((None, stats));
    }

    let contig_range = reference.contig_minmer_bounds(candidate.seq_id);
    if contig_range.is_empty() {
        return Ok((None, stats));
    }

    let intervals = &reference.minmer_intervals[contig_range];
    let candidate_start = candidate.range_start;
    let candidate_end_exclusive = candidate.range_end.saturating_add(1);
    let lower_start = candidate_start.saturating_sub(window_kmers);
    let scan_start = intervals.partition_point(|iv| iv.start < lower_start);

    let mut overlapping = Vec::new();
    for interval in &intervals[scan_start..] {
        if interval.start >= candidate_end_exclusive {
            break;
        }
        if interval.end <= candidate_start {
            continue;
        }
        overlapping.push(*interval);
    }

    if overlapping.is_empty() {
        return Ok((None, stats));
    }

    stats.reference_minimizers = overlapping.len();
    stats.windows = (candidate_end_exclusive - candidate_start) as u64;

    scratch.begin_local_groups(overlapping.len());
    let mut initial_tokens = Vec::new();
    let mut events = Vec::new();
    for interval in overlapping {
        let token = scratch.rank_token(&query.unique_hashes, &query.hash_prefix, interval.hash);
        if interval.start <= candidate_start && interval.end > candidate_start {
            initial_tokens.push(token);
        } else if interval.start > candidate_start && interval.start < candidate_end_exclusive {
            events.push(MinmerL2Event {
                pos: interval.start,
                is_start: true,
                token,
            });
        }
        if interval.end > candidate_start && interval.end < candidate_end_exclusive {
            events.push(MinmerL2Event {
                pos: interval.end,
                is_start: false,
                token,
            });
        }
    }
    events.sort_unstable();

    let L2Scratch {
        group_gaps,
        rank_mapper: slide_map,
        ..
    } = scratch;
    stats.coord_count = query.unique_hashes.len() + group_gaps.len();
    slide_map.reset(query.unique_hashes.len(), group_gaps.len());
    for token in initial_tokens {
        slide_map.insert_ref(token, group_gaps);
    }

    let mut best_shared = 0usize;
    let mut first_best_pos: Option<Offset> = None;
    let mut last_best_pos: Option<Offset> = None;
    update_minmer_best(
        slide_map.shared(),
        candidate_start,
        next_event_or_end(&events, 0, candidate_end_exclusive).saturating_sub(1),
        &mut best_shared,
        &mut first_best_pos,
        &mut last_best_pos,
    );

    let mut idx = 0usize;
    while idx < events.len() {
        let pos = events[idx].pos;
        while idx < events.len() && events[idx].pos == pos {
            if events[idx].is_start {
                slide_map.insert_ref(events[idx].token, group_gaps);
            } else {
                slide_map.delete_ref(events[idx].token, group_gaps);
            }
            idx += 1;
        }
        let span_end = next_event_or_end(&events, idx, candidate_end_exclusive).saturating_sub(1);
        update_minmer_best(
            slide_map.shared(),
            pos,
            span_end,
            &mut best_shared,
            &mut first_best_pos,
            &mut last_best_pos,
        );
    }

    if first_best_pos.is_none() {
        return Ok((None, stats));
    }

    let distance_start = Instant::now();
    let distance = query
        .distance_table
        .get(best_shared)
        .expect("best shared count must fit query distance table");
    let identity = distance.identity;
    let identity_upper_bound = distance.identity_upper_bound;
    stats.distance_ns += distance_start.elapsed().as_nanos();

    if identity_upper_bound < config.min_identity {
        return Ok((None, stats));
    }

    let first = first_best_pos.unwrap();
    let last = last_best_pos.unwrap_or(first);
    let mean_start = (first + last) / 2;

    Ok((
        Some(MappingResult {
            query_seq_id: query.fragment_id,
            ref_seq_id: candidate.seq_id,
            ref_start: mean_start,
            ref_end: mean_start + query.len - 1,
            identity,
        }),
        stats,
    ))
}

fn next_event_or_end(events: &[MinmerL2Event], idx: usize, end: Offset) -> Offset {
    events.get(idx).map(|event| event.pos).unwrap_or(end)
}

fn update_minmer_best(
    shared: usize,
    span_start: Offset,
    span_end: Offset,
    best_shared: &mut usize,
    first_best_pos: &mut Option<Offset>,
    last_best_pos: &mut Option<Offset>,
) {
    if span_end < span_start {
        return;
    }
    if shared > *best_shared {
        *best_shared = shared;
        *first_best_pos = Some(span_start);
        *last_best_pos = Some(span_end);
    } else if shared == *best_shared {
        if first_best_pos.is_none() {
            *first_best_pos = Some(span_start);
        }
        *last_best_pos = Some(span_end);
    }
}

fn do_l2_mapping_query_rank_exact(
    query: &QuerySketch,
    candidate: L1Candidate,
    reference: &ReferenceIndex,
    config: &AniConfig,
    window_size: usize,
    scratch: &mut L2Scratch,
) -> Result<(Option<MappingResult>, L2Stats)> {
    let mut stats = L2Stats::default();
    let count_minimizer_windows = query
        .len
        .checked_sub(window_size.saturating_sub(1))
        .and_then(|v| v.checked_sub(config.kmer_size.saturating_sub(1)));
    let Some(count_minimizer_windows) = count_minimizer_windows else {
        return Ok((None, stats));
    };
    if count_minimizer_windows == 0 || query.unique_hashes.is_empty() {
        return Ok((None, stats));
    }

    let contig_range = reference.contig_minimizer_bounds(candidate.seq_id);
    if contig_range.is_empty() {
        return Ok((None, stats));
    }

    let sw_beg_abs = reference.lower_bound(candidate.seq_id, candidate.range_start);
    if sw_beg_abs >= contig_range.end {
        return Ok((None, stats));
    }

    let sw_pos_abs = reference.minimizers[sw_beg_abs].wpos;
    let sw_end_abs = reference.lower_bound(
        candidate.seq_id,
        sw_pos_abs.saturating_add(count_minimizer_windows),
    );
    let last_end_abs = reference.lower_bound(
        candidate.seq_id,
        candidate.range_end.saturating_add(query.len),
    );
    let coord_end_abs = last_end_abs.min(contig_range.end);
    if coord_end_abs <= sw_beg_abs {
        return Ok((None, stats));
    }

    scratch.build_rank_indexed(
        &query.unique_hashes,
        &query.hash_prefix,
        &reference.minimizers[sw_beg_abs..coord_end_abs],
    );
    let L2Scratch {
        rank_indexed: local_minimizers,
        group_gaps,
        rank_mapper: slide_map,
        ..
    } = scratch;
    stats.coord_count = query.unique_hashes.len() + group_gaps.len();
    stats.reference_minimizers = local_minimizers.len();

    let mut sw_beg = 0usize;
    let mut sw_end = sw_end_abs
        .saturating_sub(sw_beg_abs)
        .min(local_minimizers.len());
    let last_end = last_end_abs
        .saturating_sub(sw_beg_abs)
        .min(local_minimizers.len());
    let mut sw_pos = local_minimizers[sw_beg].wpos;

    slide_map.initialize_refs(
        query.unique_hashes.len(),
        group_gaps.len(),
        local_minimizers[sw_beg..sw_end.min(local_minimizers.len())]
            .iter()
            .map(|minimizer| minimizer.token),
    );
    let mut prev_beg = sw_beg;
    let mut prev_end = sw_end;

    let mut best_shared = 0usize;
    let mut first_best_pos: Option<Offset> = None;
    let mut last_best_pos: Option<Offset> = None;

    while sw_end < last_end && sw_beg < local_minimizers.len() && sw_pos <= candidate.range_end {
        let has_delete = prev_beg != sw_beg;
        let has_insert = prev_end != sw_end;
        if has_delete && has_insert {
            slide_map.replace_ref(
                local_minimizers[prev_beg].token,
                local_minimizers[prev_end].token,
                group_gaps,
            );
        } else if has_delete {
            slide_map.delete_ref(local_minimizers[prev_beg].token, group_gaps);
        } else if has_insert {
            slide_map.insert_ref(local_minimizers[prev_end].token, group_gaps);
        }

        stats.windows += 1;
        sw_end = sw_end.min(local_minimizers.len());
        let shared = slide_map.shared();

        if shared > best_shared {
            best_shared = shared;
            first_best_pos = Some(local_minimizers[sw_beg].wpos);
            last_best_pos = first_best_pos;
        } else if shared == best_shared {
            last_best_pos = Some(local_minimizers[sw_beg].wpos);
        }

        let begin_pos = sw_pos;
        let last_pos = sw_pos + count_minimizer_windows - 1;
        let next_beg_delta = if sw_beg + 1 < local_minimizers.len() {
            local_minimizers[sw_beg + 1].wpos.saturating_sub(begin_pos)
        } else {
            usize::MAX
        };
        let next_end_delta = if sw_end < local_minimizers.len() {
            local_minimizers[sw_end].wpos.saturating_sub(last_pos)
        } else {
            usize::MAX
        };
        let advance_by = next_beg_delta.min(next_end_delta);
        if advance_by == 0 || advance_by == usize::MAX {
            break;
        }

        prev_beg = sw_beg;
        prev_end = sw_end;
        if advance_by == next_beg_delta {
            sw_beg += 1;
        }
        if advance_by == next_end_delta {
            sw_end += 1;
        }
        sw_pos += advance_by;
    }

    if first_best_pos.is_none() {
        return Ok((None, stats));
    }

    let distance_start = Instant::now();
    let distance = query
        .distance_table
        .get(best_shared)
        .expect("best shared count must fit query distance table");
    let identity = distance.identity;
    let identity_upper_bound = distance.identity_upper_bound;
    stats.distance_ns += distance_start.elapsed().as_nanos();

    if identity_upper_bound < config.min_identity {
        return Ok((None, stats));
    }

    let first = first_best_pos.unwrap();
    let last = last_best_pos.unwrap_or(first);
    let mean_start = (first + last) / 2;

    Ok((
        Some(MappingResult {
            query_seq_id: query.fragment_id,
            ref_seq_id: candidate.seq_id,
            ref_start: mean_start,
            ref_end: mean_start + query.len - 1,
            identity,
        }),
        stats,
    ))
}
