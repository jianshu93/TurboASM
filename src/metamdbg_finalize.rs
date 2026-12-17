//! Pinned native final-DNA interval masking and used-read terminal trimming.
//!
//! metaMDBG 62951a74 invokes ContigDerep at0.90 identity before loading its
//! coverage table: the apparent half-depth gate therefore compares zeroes.
//! This port deliberately preserves that execution order. All pre-mask DNA
//! and removed intervals must be exported by the pipeline for review. TurboANI
//! classification occurs afterwards and cannot restore these masked bases.
use crate::dedup::ContigRecord;
use crate::io::reverse_complement;
use crate::minimizer::SketchConfig;
use crate::store::ReadStore;
#[path = "circular_closure.rs"]
mod circular_closure;
use crate::mapper::{Aligner, Preset, Strand, align::map::AlignFlags};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

const MAX_MASKED_CONTIG_LENGTH: usize = 60_000;
const MASK_QUERY_FIXED_BYTES: usize = 8 * (1 << 20);

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct UsedRead {
    pub read_id: usize,
    pub reverse: bool,
}

#[derive(Clone, Debug)]
pub struct FinalizeConfig {
    pub memory_gb: usize,
    /// Estimated concurrent final-mask query memory in MiB; zero selects automatically.
    pub mask_memory_mb: usize,
    /// Estimated concurrent circular-overlap memory in MiB; zero selects automatically.
    pub circular_memory_mb: usize,
    pub min_contig_length: usize,
    pub nanopore: bool,
    pub batch_bases: usize,
}

/// Immutable original selected graph cycles and their native sketch settings.
/// Words include the full selected C occurrences, never prepared C+1 context
/// or a reduced primitive repeat period. Only verified complete circles belong
/// in this ID-indexed map.
pub struct CircularPathConfig<'a> {
    pub sketch: SketchConfig,
    pub paths: &'a HashMap<String, Vec<u64>>,
}

#[derive(Clone, Debug, Serialize)]
pub struct FinalizeDecision {
    pub id: String,
    pub input_bases: usize,
    pub input_circular: bool,
    pub final_circular: bool,
    pub mask_start: usize,
    pub mask_end: usize,
    /// Half-open surviving coordinates in the ORIGINAL polished DNA.
    pub final_start: usize,
    pub final_end: usize,
    pub circular_overlap_removed: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub circular_graph_closure_removed: usize,
    #[serde(skip_serializing_if = "is_false")]
    pub circular_graph_legacy_overlap_vetoed: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub circular_graph_closure_inconclusive: bool,
    pub kept: bool,
    pub reason: String,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct FinalizeStats {
    pub input_contigs: usize,
    pub mask_removed_contigs: usize,
    pub mask_trimmed_contigs: usize,
    pub mask_removed_bases: usize,
    pub uncovered_contigs: usize,
    pub terminal_trimmed_bases: usize,
    pub circular_overlap_removed_bases: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub circular_graph_closure_trimmed_contigs: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub circular_graph_closure_removed_bases: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub circular_graph_legacy_overlap_vetoes: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub circular_graph_closure_inconclusive: usize,
    /// Kept records made linear because masking or support trimming cut a circle.
    pub circular_labels_cleared_by_cropping: usize,
    pub output_contigs: usize,
    pub output_bases: usize,
    pub mask_index_partitions: usize,
    pub used_read_index_partitions: usize,
}

fn is_false(value: &bool) -> bool {
    !*value
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

pub struct FinalizeResult {
    pub contigs: Vec<ContigRecord>,
    pub removed: Vec<ContigRecord>,
    pub decisions: Vec<FinalizeDecision>,
    pub stats: FinalizeStats,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct MaskAlignment {
    pub query: usize,
    pub target: usize,
    pub query_start: usize,
    pub query_end: usize,
    pub target_start: usize,
    pub target_end: usize,
    pub identity: f32,
}

/// The native gate uses an empty coverage map during alignment. Header depth
/// is intentionally absent here; loading it early would change this pin.
pub fn mask_intervals(lengths: &[usize], alignments: &[MaskAlignment]) -> Vec<(usize, usize)> {
    let mut groups: HashMap<(usize, usize), Vec<(usize, usize)>> = HashMap::new();
    for a in alignments {
        if a.query == a.target || a.identity < 0.9_f32 {
            continue;
        }
        let qlen = lengths[a.query];
        let tlen = lengths[a.target];
        let (short, long, start, end) = if tlen > qlen {
            (a.query, a.target, a.query_start, a.query_end)
        } else {
            (a.target, a.query, a.target_start, a.target_end)
        };
        if lengths[short] > MAX_MASKED_CONTIG_LENGTH || start >= end {
            continue;
        }
        groups
            .entry((short, long))
            .or_default()
            .push((start.min(lengths[short]), end.min(lengths[short])));
    }
    let mut bounds: Vec<_> = lengths.iter().map(|&n| (0, n)).collect();
    for ((short, _), mut intervals) in groups {
        intervals.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for (start, end) in intervals {
            if let Some(last) = merged.last_mut().filter(|last| start <= last.1) {
                last.1 = last.1.max(end);
            } else {
                merged.push((start, end));
            }
        }
        let mut cursor = 0;
        let mut first_gap = None;
        let mut last_gap = None;
        for (start, end) in merged
            .into_iter()
            .chain(std::iter::once((lengths[short], lengths[short])))
        {
            if start.saturating_sub(cursor) > 300 {
                first_gap.get_or_insert(cursor);
                last_gap = Some(start);
            }
            cursor = cursor.max(end);
        }
        let left = first_gap.unwrap_or(lengths[short]);
        let right = last_gap.unwrap_or(0);
        bounds[short].0 = bounds[short].0.max(left);
        bounds[short].1 = bounds[short].1.min(right);
    }
    bounds
}

fn panel_ranges(contigs: &[ContigRecord], maximum_bases: usize) -> Vec<std::ops::Range<usize>> {
    native_panel_ranges(
        &contigs.iter().map(|c| c.sequence.len()).collect::<Vec<_>>(),
        maximum_bases,
        50_000_000,
    )
}

fn native_panel_ranges(
    lengths: &[usize],
    maximum_bases: usize,
    minibatch_bases: usize,
) -> Vec<std::ops::Range<usize>> {
    let mut result = Vec::new();
    let mut begin = 0;
    while begin < lengths.len() {
        let mut end = begin;
        let mut bases = 0usize;
        // Native checks strict > before another complete 50Mbp minibatch.
        while end < lengths.len() && bases <= maximum_bases {
            let mut batch = 0usize;
            while end < lengths.len() {
                let next = lengths[end];
                batch = batch.saturating_add(next);
                bases = bases.saturating_add(next);
                end += 1;
                if batch >= minibatch_bases.min(maximum_bases) {
                    break;
                }
            }
        }
        result.push(begin..end);
        begin = end;
    }
    result
}

fn native_index_bases(memory_gb: usize, minimum: f64) -> usize {
    let native_batch = (memory_gb / 8).clamp(1, 100);
    ((native_batch as f64 / 4.0).max(minimum) * 1e9) as usize
}

struct MaskResult {
    bounds: Vec<(usize, usize)>,
    partitions: usize,
}

/// Heuristic query working memory for seed records, anchors, chain compaction,
/// retained mappings and traceback. Repetitive queries can exceed the estimate.
fn mask_query_bytes(length: usize) -> usize {
    // Reserve the 1 MiB mask cache plus a fixed margin for active matrices and
    // query bookkeeping. The length term also covers seed/chaining/extension
    // work. Active matrices can exceed this heuristic; oversized queries still
    // run alone. Idle DP scratch is freed before the query returns its permit.
    length
        .saturating_mul(64)
        .saturating_add(MASK_QUERY_FIXED_BYTES)
}

/// The complete target index is shared by all queries in a panel. Account for
/// it once, separately from the per-query admission estimates.
fn mask_shared_index_bytes(target_bases: usize) -> usize {
    target_bases
        .saturating_mul(8)
        .saturating_add(32 * (1 << 20))
}

fn mask_budget_bytes(
    config: &FinalizeConfig,
    threads: usize,
    shared_index: usize,
    historical_peak: u64,
    current_rss: Option<u64>,
) -> usize {
    if config.mask_memory_mb > 0 {
        return config.mask_memory_mb.saturating_mul(1 << 20);
    }
    let memory = config.memory_gb.saturating_mul(1 << 30);
    let stage_headroom = (memory / 16).saturating_sub(shared_index);
    // Preserve the existing conservative allowance if RSS is unavailable or
    // earlier stages left no measured headroom. Its floor and oversized-job
    // rule allow forward progress rather than imposing a process quota.
    let baseline = (memory / 128)
        .min(threads.max(1).saturating_mul(16 * (1 << 20)))
        .min(stage_headroom)
        .max(64 * (1 << 20));
    // Sample after the complete panel index is resident, so measured slack
    // already accounts for it. Spend at most half the historical slack on the
    // TOTAL query estimate, never baseline plus slack. The fixed earlier peak
    // must not grow with this phase's own allocations. Estimates can be exceeded
    // by repeats or oversized jobs; this is not a hard RSS guarantee.
    let measured = current_rss
        .filter(|&rss| rss != 0)
        .map(|rss| usize::try_from(historical_peak.saturating_sub(rss) / 2).unwrap_or(usize::MAX))
        .unwrap_or(0);
    let recovered = measured
        .min(memory / 8)
        .min(threads.max(1).saturating_mul(64 * (1 << 20)));
    baseline.max(recovered)
}

#[derive(Clone, Copy, Debug, Default)]
struct MaskAdmissionStats {
    jobs: usize,
    max_jobs: usize,
    max_estimate: usize,
}

struct MaskAdmissionState {
    next: usize,
    active: usize,
    estimated_bytes: usize,
    stats: MaskAdmissionStats,
}

/// Refill an ordered weighted queue whenever a completed query releases its
/// estimate. No worker blocks waiting for memory admission. Scope-spawned jobs
/// can execute nested Rayon work, including in a one-worker pool.
///
/// The callback must finish consuming all mapping results and drop its query
/// scratch before returning. Completed output records may be moved into shared
/// result storage; they are not active query working memory.
fn for_each_mask_query(
    costs: &[usize],
    byte_budget: usize,
    max_jobs: usize,
    process: impl Fn(usize) + Sync,
) -> MaskAdmissionStats {
    let state = std::sync::Mutex::new(MaskAdmissionState {
        next: 0,
        active: 0,
        estimated_bytes: 0,
        stats: MaskAdmissionStats::default(),
    });
    let budget = byte_budget.max(1);
    let max_jobs = max_jobs.max(1);
    rayon::scope(|scope| dispatch_mask_queries(scope, &state, costs, budget, max_jobs, &process));
    state.into_inner().unwrap().stats
}

fn dispatch_mask_queries<'scope, F: Fn(usize) + Sync>(
    scope: &rayon::Scope<'scope>,
    state: &'scope std::sync::Mutex<MaskAdmissionState>,
    costs: &'scope [usize],
    budget: usize,
    max_jobs: usize,
    process: &'scope F,
) {
    // Reserving a job counts it before it is spawned. Completion may refill
    // other slots concurrently, but cannot exceed either admission bound.
    let mut ready = Vec::new();
    {
        let mut state = state.lock().unwrap();
        while state.next < costs.len() && state.active < max_jobs {
            let index = state.next;
            let cost = costs[index];
            if state.active > 0
                && (state.estimated_bytes > budget
                    || cost > budget.saturating_sub(state.estimated_bytes))
            {
                break;
            }
            state.next += 1;
            state.active += 1;
            state.estimated_bytes += cost;
            state.stats.jobs += 1;
            state.stats.max_jobs = state.stats.max_jobs.max(state.active);
            state.stats.max_estimate = state.stats.max_estimate.max(state.estimated_bytes);
            ready.push((index, cost));
            if cost > budget {
                // The existing oversized-query-alone progress rule.
                break;
            }
        }
    }
    for (index, cost) in ready {
        scope.spawn(move |scope| {
            // process returns only after its query-owned state is dropped.
            process(index);
            {
                let mut state = state.lock().unwrap();
                state.active -= 1;
                state.estimated_bytes -= cost;
            }
            dispatch_mask_queries(scope, state, costs, budget, max_jobs, process);
        });
    }
}

fn native_masks(contigs: &[ContigRecord], config: &FinalizeConfig) -> Result<MaskResult> {
    // Freeze before building any mask panel; later panels cannot ratchet this
    // anchor upward using a peak caused by earlier mask waves.
    let historical_peak = crate::pipeline::peak_rss_bytes();
    let lengths: Vec<_> = contigs.iter().map(|c| c.sequence.len()).collect();
    let query_costs: Vec<_> = lengths
        .iter()
        .map(|&length| mask_query_bytes(length))
        .collect();
    let threads = rayon::current_num_threads().max(1);
    let ranges = panel_ranges(contigs, native_index_bases(config.memory_gb, 0.2));
    let intervals = std::sync::Mutex::new(Vec::new());
    for (part, range) in ranges.iter().enumerate() {
        let index_started = std::time::Instant::now();
        log::debug!("Native DNA mask panel {} of {}", part + 1, ranges.len());
        let names: Vec<_> = range.clone().map(|i| format!("ctg{i}")).collect();
        let references: Vec<_> = range
            .clone()
            .zip(&names)
            .map(|(i, name)| (name.as_str(), contigs[i].sequence.as_slice()))
            .collect();
        let target_bases = range
            .clone()
            .fold(0usize, |sum, i| sum.saturating_add(lengths[i]));
        let shared_index = mask_shared_index_bytes(target_bases);
        let mut mapper = Aligner::builder(Preset::Asm20)
            .cigar(true)
            .from_borrowed_seqs(&references)?;
        let o = mapper.options_mut();
        // ContigDerep sets this after index calibration. The polishing and
        // used-read trimming mappers intentionally retain their calibrated
        // values; this override belongs only to native contig masking.
        o.seeding.mid_occ = 5;
        o.chaining.min_chain_score = 500;
        o.chaining.bandwidth = 100;
        o.chaining.max_gap = 2000;
        o.alignment.zdrop = 200;
        o.alignment.zdrop_inv = 200;
        o.flags.insert(
            AlignFlags::ALL_CHAINS
                | AlignFlags::NO_DIAG
                | AlignFlags::NO_DUAL
                | AlignFlags::NO_LJOIN,
        );
        let index_seconds = index_started.elapsed().as_secs_f64();
        let current_rss = crate::pipeline::current_rss_bytes();
        let budget = mask_budget_bytes(config, threads, shared_index, historical_peak, current_rss);
        let mapping_started = std::time::Instant::now();
        let admission = for_each_mask_query(&query_costs, budget, threads, |query| {
            let c = &contigs[query];
            // Consume the entire iterator and drop all query-owned mapping
            // state before the admission callback returns its permit.
            let mapped: Vec<_> = mapper
                .map_mask_summary(
                    &c.sequence,
                    range.contains(&query).then(|| query - range.start),
                    MAX_MASKED_CONTIG_LENGTH,
                )
                .filter_map(|m| {
                    let target = range.start + m.target_id;
                    if m.block_len == 0
                        || target == query
                        || c.sequence.len().min(contigs[target].sequence.len())
                            > MAX_MASKED_CONTIG_LENGTH
                    {
                        return None;
                    }
                    let identity = (m.matches as f64 / m.block_len as f64) as f32;
                    if identity < 0.9_f32 {
                        return None;
                    }
                    Some(MaskAlignment {
                        query,
                        target,
                        query_start: m.query_start,
                        query_end: m.query_end,
                        target_start: m.target_start,
                        target_end: m.target_end,
                        identity,
                    })
                })
                .collect();
            // mask_intervals sorts/merges per-pair endpoints and combines
            // bounds with integer max/min; query completion order is immaterial.
            intervals.lock().unwrap().extend(mapped);
        });
        if ranges.len() > 1 {
            log::info!(
                "DNA mask panels completed: {}/{}",
                part + 1,
                ranges.len()
            );
        }
        log::debug!(
            "DNA mask panel {}/{}: index {:.3}s, queries {:.3}s; {} queries, {} MiB query budget, at most {} admitted jobs / {} MiB estimated; frozen peak {} MiB, post-index RSS {:?} MiB",
            part + 1,
            ranges.len(),
            index_seconds,
            mapping_started.elapsed().as_secs_f64(),
            admission.jobs,
            budget / (1 << 20),
            admission.max_jobs,
            admission.max_estimate / (1 << 20),
            historical_peak / (1 << 20),
            current_rss.map(|rss| rss / (1 << 20))
        );
    }
    let intervals = intervals.into_inner().unwrap();
    Ok(MaskResult {
        bounds: mask_intervals(&lengths, &intervals),
        partitions: ranges.len(),
    })
}

#[derive(Clone, Copy, Debug)]
struct ReadSupport {
    target: usize,
    start: usize,
    end: usize,
    score: f32,
}
type SupportedIntervals = Vec<Option<(usize, usize)>>;
struct TrimmedContig {
    index: usize,
    contig: ContigRecord,
    start: usize,
    terminal: usize,
    overlap: usize,
    graph_overlap: usize,
    legacy_vetoed: bool,
    inconclusive: bool,
}

fn graph_closure_evidence(
    contig: &ContigRecord,
    context: Option<(&ReadStore, &CircularPathConfig<'_>)>,
) -> circular_closure::ClosureEvidence {
    let Some((store, paths)) = context else {
        return circular_closure::ClosureEvidence::NoMatch;
    };
    let Some(cycle) = paths.paths.get(&contig.id) else {
        return circular_closure::ClosureEvidence::NoMatch;
    };
    circular_closure::inspect(
        &contig.sequence,
        contig.circular,
        cycle,
        store,
        paths.sketch,
    )
}

fn graph_legacy_survivor_guard(
    contig: &ContigRecord,
    overlap: usize,
    context: Option<(&ReadStore, &CircularPathConfig<'_>)>,
    witnessed_spans: Option<&[usize]>,
) -> Option<circular_closure::LegacyGuard> {
    let (store, paths) = context?;
    let cycle = paths.paths.get(&contig.id)?;
    if let Some(spans) = witnessed_spans {
        return Some(circular_closure::legacy_preserves_witnessed_span(
            &contig.sequence,
            &contig.sequence[..contig.sequence.len() - overlap],
            cycle,
            spans,
            store,
            paths.sketch,
        ));
    }
    Some(circular_closure::legacy_preserves_observed_occurrences(
        &contig.sequence,
        &contig.sequence[..contig.sequence.len() - overlap],
        cycle,
        store,
        paths.sketch,
    ))
}

fn merge_support(old: &mut Option<ReadSupport>, candidate: ReadSupport) {
    if old.is_none_or(|previous| {
        candidate.score > previous.score
            || (candidate.score == previous.score && candidate.target < previous.target)
    }) {
        *old = Some(candidate);
    }
}

fn best_support(mapper: &Aligner, sequence: &[u8], offset: usize) -> Option<ReadSupport> {
    let mut sums: HashMap<usize, ReadSupport> = HashMap::new();
    for m in mapper.map_summary("", sequence) {
        let target = offset + m.target_id;
        let entry = sums.entry(target).or_insert(ReadSupport {
            target,
            start: usize::MAX,
            end: 0,
            score: 0.0,
        });
        entry.start = entry.start.min(m.target_start);
        entry.end = entry.end.max(m.target_end);
        // No CIGAR was requested, so API score is the native chain score.
        entry.score += m.score as f32;
    }
    sums.into_values().max_by(|a, b| {
        a.score
            .total_cmp(&b.score)
            .then_with(|| b.target.cmp(&a.target))
    })
}

fn support_panel_mapper(
    sequences: &[(&str, &[u8])],
    nanopore: bool,
    native_mid_occ: &mut Option<usize>,
) -> Result<Aligner> {
    let preset = if nanopore {
        Preset::MapOnt
    } else {
        Preset::MapHifi
    };
    let mut builder = Aligner::builder(preset).cigar(false);
    if let Some(mid_occ) = *native_mid_occ {
        builder = builder.mid_occ(mid_occ);
    }
    let mut mapper = builder.from_borrowed_seqs(sequences)?;
    // ContigTrimmer keeps one mm_mapopt_t outside its index-reader loop.
    // mm_mapopt_update calibrates only while mid_occ is unset, so later
    // native panels inherit the first panel's positive cutoff.
    let mid_occ = mapper.options().seeding.mid_occ;
    if mid_occ > 0 {
        *native_mid_occ = Some(mid_occ);
    }
    mapper.options_mut().filtering.pri_ratio = 1.0;
    Ok(mapper)
}

fn used_read_support(
    contigs: &[ContigRecord],
    used_reads: &[UsedRead],
    config: &FinalizeConfig,
    load: &impl Fn(UsedRead) -> Result<Vec<u8>>,
) -> Result<(SupportedIntervals, usize)> {
    let ranges = panel_ranges(contigs, native_index_bases(config.memory_gb, 0.5));
    let mut best: Vec<Option<ReadSupport>> = vec![None; used_reads.len()];
    let mut native_mid_occ = None;
    for (part, range) in ranges.iter().enumerate() {
        log::debug!(
            "Native used-read terminal trimming panel {} of {}",
            part + 1,
            ranges.len()
        );
        let names: Vec<_> = range.clone().map(|i| format!("ctg{i}")).collect();
        let references: Vec<_> = range
            .clone()
            .zip(&names)
            .map(|(i, name)| (name.as_str(), contigs[i].sequence.as_slice()))
            .collect();
        let mapper = support_panel_mapper(&references, config.nanopore, &mut native_mid_occ)?;
        let mut begin = 0;
        while begin < used_reads.len() {
            let mut batch = Vec::new();
            let mut bases = 0;
            while begin + batch.len() < used_reads.len()
                && (batch.is_empty() || bases < config.batch_bases)
            {
                let dna = load(used_reads[begin + batch.len()])?;
                bases += dna.len();
                batch.push(dna);
            }
            let mapped: Vec<_> = batch
                .par_iter()
                .map(|seq| best_support(&mapper, seq, range.start))
                .collect();
            for (offset, candidate) in mapped.into_iter().enumerate() {
                if let Some(candidate) = candidate {
                    merge_support(&mut best[begin + offset], candidate);
                }
            }
            begin += batch.len();
        }
    }
    let mut bounds: Vec<Option<(usize, usize)>> = vec![None; contigs.len()];
    for support in best.into_iter().flatten() {
        if support.start >= support.end {
            continue;
        }
        let interval = &mut bounds[support.target];
        if let Some((start, end)) = interval {
            *start = (*start).min(support.start);
            *end = (*end).max(support.end);
        } else {
            *interval = Some((support.start, support.end));
        }
    }
    Ok((bounds, ranges.len()))
}

pub fn circular_self_overlap(sequence: &[u8], nanopore: bool) -> Result<usize> {
    let preset = if nanopore {
        Preset::MapOnt
    } else {
        Preset::MapHifi
    };
    let mut mapper = Aligner::builder(preset)
        .cigar(true)
        .from_borrowed_seqs(&[("target", sequence)])?;
    mapper.options_mut().flags.insert(
        AlignFlags::ALL_CHAINS | AlignFlags::NO_DIAG | AlignFlags::NO_DUAL | AlignFlags::NO_LJOIN,
    );
    let mut maximum = 0;
    for m in mapper.map_summary("target", sequence) {
        if m.strand == Strand::Reverse || m.query_start > 50 || sequence.len() - m.target_end > 50 {
            continue;
        }
        let overlap = m.query_end.max(sequence.len() - m.target_start);
        if overlap < sequence.len() {
            maximum = maximum.max(overlap);
        }
    }
    Ok(maximum)
}

/// Heuristic working memory for the additional whole-circle index, query seeds,
/// chaining buffers and affine-gap traceback. The input DNA is already resident.
/// Repeats and alignment shape can exceed this estimate; oversized jobs are
/// admitted alone without shortening an alignment or changing mapper options.
fn circular_job_bytes(length: usize, circular: bool) -> usize {
    if circular {
        length.saturating_mul(128).saturating_add(32 * (1 << 20))
    } else {
        0
    }
}

fn circular_budget_bytes(config: &FinalizeConfig, threads: usize) -> usize {
    if config.circular_memory_mb > 0 {
        return config.circular_memory_mb.saturating_mul(1 << 20);
    }
    // Leave headroom for resident contigs, the packed source index and other
    // allocator storage. At 16 GiB / eight workers this admits 512 MiB of jobs.
    let memory_share = config.memory_gb.saturating_mul(1 << 30) / 32;
    memory_share
        .min(threads.max(1).saturating_mul(64 * (1 << 20)))
        .max(64 * (1 << 20))
}

/// Automatic closing reuses only half the measured headroom below the frozen
/// earlier peak. The 64 MiB progress floor admits at most one positive-length
/// circle: every such job costs more than 32 MiB. Explicit budgets bypass this
/// adapter, and the existing oversized-job-alone rule remains in force.
fn circular_admission_bytes(
    configured: usize,
    earlier_peak: Option<u64>,
    current_rss: Option<u64>,
) -> usize {
    let Some(peak) = earlier_peak else {
        return configured;
    };
    let slack = current_rss
        .filter(|&rss| rss > 0)
        .map(|rss| usize::try_from(peak.saturating_sub(rss) / 2).unwrap_or(usize::MAX))
        .unwrap_or(0);
    configured.min(slack.max(64 * (1 << 20)))
}

/// Preserve input order while bounding the summed job estimates and the number
/// of in-flight jobs. A job larger than the budget runs alone. Waves avoid a
/// blocking semaphore inside nested Rayon index construction or bucket sorting.
fn ordered_job_waves(
    costs: &[usize],
    byte_budget: usize,
    max_jobs: usize,
) -> Vec<std::ops::Range<usize>> {
    let budget = byte_budget.max(1);
    let max_jobs = max_jobs.max(1);
    let mut waves = Vec::new();
    let mut begin = 0;
    while begin < costs.len() {
        let mut end = begin;
        let mut used = 0usize;
        while end < costs.len() && end - begin < max_jobs {
            let cost = costs[end];
            if end > begin && cost > budget.saturating_sub(used) {
                break;
            }
            used = used.saturating_add(cost);
            end += 1;
            if cost > budget {
                break;
            }
        }
        waves.push(begin..end);
        begin = end;
    }
    waves
}

fn release_idle_mapper_scratch() {
    // Completed mapping stages/waves own no active leases. Releasing idle TLS
    // on every worker changes storage lifetimes, never the configured cache cap.
    rayon::broadcast(|_| crate::mapper::align::dp::release_current_thread_scratch());
}

fn retain_sequence_interval(sequence: &mut Vec<u8>, start: usize, end: usize) {
    if start > 0 {
        sequence.copy_within(start..end, 0);
    }
    sequence.truncate(end - start);
    if sequence.capacity() > sequence.len().saturating_mul(2) {
        sequence.shrink_to_fit();
    }
}

fn prepare_trimmed_contig(
    i: usize,
    mut c: ContigRecord,
    support: Option<(usize, usize)>,
    config: &FinalizeConfig,
    native_policy: bool,
) -> Result<Option<TrimmedContig>> {
    let Some((mut start, mut end)) = support else {
        return Ok(None);
    };
    ensure!(
        start <= end && end <= c.sequence.len(),
        "invalid final used-read coordinates for {}",
        c.id
    );
    if start < 50 {
        start = 0;
    }
    if c.sequence.len() - end < 50 {
        end = c.sequence.len();
    }
    if start >= end || end - start < config.min_contig_length {
        return Ok(None);
    }
    let terminal = c.sequence.len() - (end - start);
    // Native ContigTrimmer also preserves the original circle label
    // after terminal cropping, then applies its mapper self-overlap.
    if !native_policy {
        c.circular &= terminal == 0;
    }
    retain_sequence_interval(&mut c.sequence, start, end);
    Ok(Some(TrimmedContig {
        index: i,
        contig: c,
        start,
        terminal,
        overlap: 0,
        graph_overlap: 0,
        legacy_vetoed: false,
        inconclusive: false,
    }))
}

/// Admit only supported, cropped circles. Cheap linear records never occupy a
/// circular job slot. Keep owned DNA in the ordered result slots and move only
/// the admitted jobs into each batch; no complete sequence is cloned.
fn finish_circular_jobs(
    trimmed: &mut [Result<Option<TrimmedContig>>],
    configured_budget: usize,
    max_jobs: usize,
    earlier_peak: Option<u64>,
    close: impl Fn(TrimmedContig) -> Result<Option<TrimmedContig>> + Sync,
) -> usize {
    let indices: Vec<_> = trimmed
        .iter()
        .enumerate()
        .filter_map(|(i, item)| {
            item.as_ref()
                .ok()
                .and_then(Option::as_ref)
                .filter(|item| item.contig.circular)
                .map(|_| i)
        })
        .collect();
    let costs: Vec<_> = indices
        .iter()
        .map(|&i| {
            let item = trimmed[i].as_ref().unwrap().as_ref().unwrap();
            circular_job_bytes(item.contig.sequence.len(), true)
        })
        .collect();
    // Both the cropped DNA and the complete eligible-job metadata are resident
    // at this sample. Never ratchet the anchor using this phase's own peaks.
    let current_rss = earlier_peak.and_then(|_| crate::pipeline::current_rss_bytes());
    let byte_budget = circular_admission_bytes(configured_budget, earlier_peak, current_rss);
    let waves = ordered_job_waves(&costs, byte_budget, max_jobs);
    log::debug!(
        "Circular overlap scheduling: {} eligible circles, {} / {} MiB admitted / configured estimated job budget; frozen peak {:?} MiB, post-preparation RSS {:?} MiB; {} ordered circle waves",
        indices.len(),
        byte_budget / (1 << 20),
        configured_budget / (1 << 20),
        earlier_peak.map(|peak| peak / (1 << 20)),
        current_rss.map(|rss| rss / (1 << 20)),
        waves.len()
    );
    for wave in waves {
        let batch: Vec<_> = indices[wave]
            .iter()
            .map(|&i| {
                let item = trimmed[i].as_mut().unwrap().take().unwrap();
                (i, item)
            })
            .collect();
        let outcomes: Vec<_> = batch
            .into_par_iter()
            .map(|(i, item)| (i, close(item)))
            .collect();
        for (i, outcome) in outcomes {
            trimmed[i] = outcome;
        }
        release_idle_mapper_scratch();
    }
    byte_budget
}

fn finalize_impl(
    contigs: &[ContigRecord],
    used_reads: &[UsedRead],
    config: &FinalizeConfig,
    load: impl Fn(UsedRead) -> Result<Vec<u8>>,
) -> Result<FinalizeResult> {
    finalize_impl_with_circular_paths(contigs, used_reads, config, load, None)
}

fn finalize_impl_with_circular_paths(
    contigs: &[ContigRecord],
    used_reads: &[UsedRead],
    config: &FinalizeConfig,
    load: impl Fn(UsedRead) -> Result<Vec<u8>>,
    circular_paths: Option<(&ReadStore, &CircularPathConfig<'_>)>,
) -> Result<FinalizeResult> {
    finalize_owned_impl(
        contigs.to_vec(),
        used_reads,
        config,
        load,
        circular_paths,
        &std::env::temp_dir(),
    )
}

fn finalize_owned_impl(
    contigs: Vec<ContigRecord>,
    used_reads: &[UsedRead],
    config: &FinalizeConfig,
    load: impl Fn(UsedRead) -> Result<Vec<u8>>,
    circular_paths: Option<(&ReadStore, &CircularPathConfig<'_>)>,
    temporary_directory: &std::path::Path,
) -> Result<FinalizeResult> {
    ensure!(
        config.memory_gb > 0 && config.batch_bases > 0,
        "native finalization needs positive memory and read batch budgets"
    );
    let native_policy = circular_paths.is_none();
    let mut unique = BTreeMap::new();
    for used in used_reads {
        let used = *used;
        if let Some(old) = unique.insert(used.read_id, used) {
            ensure!(
                old.reverse == used.reverse,
                "conflicting used-read orientation for {}",
                used.read_id
            );
        }
    }
    let used: Vec<_> = unique.into_values().collect();
    release_idle_mapper_scratch();
    let _ = crate::allocator_relief::release_unused_allocator_pages();
    let mask_started = std::time::Instant::now();
    let mask = native_masks(&contigs, config)?;
    log::info!(
        "Final DNA masking completed in {:.3}s; {} target panels",
        mask_started.elapsed().as_secs_f64(),
        mask.partitions
    );
    release_idle_mapper_scratch();
    let _ = crate::allocator_relief::release_unused_allocator_pages();
    let mut original_dna = crate::sequence_spool::SequenceSpool::new(temporary_directory)?;
    let mut originals = Vec::with_capacity(contigs.len());
    let masks = &mask.bounds;
    let mut decisions = Vec::with_capacity(contigs.len());
    let mut masked = Vec::new();
    let mut original_ids = Vec::new();
    let mut stats = FinalizeStats {
        input_contigs: contigs.len(),
        mask_index_partitions: mask.partitions,
        ..Default::default()
    };
    for (i, (mut c, &(start, end))) in contigs.into_iter().zip(masks).enumerate() {
        let span = original_dna.push(&c.sequence)?;
        originals.push((
            ContigRecord {
                id: c.id.clone(),
                sequence: Vec::new(),
                coverage: c.coverage,
                circular: c.circular,
            },
            span,
        ));
        let kept = start <= end && end - start >= config.min_contig_length;
        decisions.push(FinalizeDecision {
            id: c.id.clone(),
            input_bases: c.sequence.len(),
            input_circular: c.circular,
            final_circular: false,
            mask_start: start,
            mask_end: end,
            final_start: start,
            final_end: end,
            circular_overlap_removed: 0,
            circular_graph_closure_removed: 0,
            circular_graph_legacy_overlap_vetoed: false,
            circular_graph_closure_inconclusive: false,
            kept: false,
            reason: if kept {
                "pending_used_read_trimming"
            } else {
                "native_090_interval_mask"
            }
            .into(),
        });
        if !kept {
            stats.mask_removed_contigs += 1;
            stats.mask_removed_bases += c.sequence.len();
            continue;
        }
        if start > 0 || end < c.sequence.len() {
            stats.mask_trimmed_contigs += 1;
            stats.mask_removed_bases += c.sequence.len() - (end - start);
        }
        let original_length = c.sequence.len();
        retain_sequence_interval(&mut c.sequence, start, end);
        let mut next = c;
        // Native ContigDerep preserves the input header even when it retains
        // only an interval. Guarded legacy callers use a separate policy.
        if !native_policy {
            next.circular &= start == 0 && end == original_length;
        }
        masked.push(next);
        original_ids.push(i);
    }
    let support_started = std::time::Instant::now();
    let (support, parts) = used_read_support(&masked, &used, config, &load)?;
    log::info!(
        "Final used-read support completed in {:.3}s; {} reads, {} target panels",
        support_started.elapsed().as_secs_f64(),
        used.len(),
        parts
    );
    release_idle_mapper_scratch();
    let _ = crate::allocator_relief::release_unused_allocator_pages();
    stats.used_read_index_partitions = parts;
    let closing_started = std::time::Instant::now();
    let closing_peak = (config.circular_memory_mb == 0).then(crate::pipeline::peak_rss_bytes);
    // Serial support/cropping preparation cannot overlap several temporary
    // shrink allocations with active circle alignments. The source iterator
    // allocation is released before constructing the eligible-job queue.
    let mut trimmed = Vec::with_capacity(masked.len());
    for (i, c) in masked.into_iter().enumerate() {
        trimmed.push(prepare_trimmed_contig(
            i,
            c,
            support[i],
            config,
            native_policy,
        ));
    }
    let eligible_circles = trimmed
        .iter()
        .filter(|item| {
            item.as_ref()
                .ok()
                .and_then(Option::as_ref)
                .is_some_and(|item| item.contig.circular)
        })
        .count();
    let close = |item: TrimmedContig| -> Result<Option<TrimmedContig>> {
        let TrimmedContig {
            index: i,
            contig: mut c,
            start,
            terminal,
            ..
        } = item;
        use circular_closure::ClosureEvidence;
        let mut graph_overlap = 0;
        let mut legacy_vetoed = false;
        let mut inconclusive = false;
        let overlap = if native_policy {
            let overlap = if c.circular {
                circular_self_overlap(&c.sequence, config.nanopore)?
            } else {
                0
            };
            c.sequence.truncate(c.sequence.len() - overlap);
            overlap
        } else {
            match graph_closure_evidence(&c, circular_paths) {
                ClosureEvidence::Exact { span, overlap } => {
                    // The selected complete walk is stronger than a generic
                    // mapper self-hit. In particular, never collapse full C
                    // to a primitive period of a nonprimitive graph cycle.
                    graph_overlap = overlap;
                    c.sequence.truncate(span);
                    overlap
                }
                ClosureEvidence::Unresolved => {
                    inconclusive = true;
                    0
                }
                evidence => {
                    let mut native = if c.circular {
                        circular_self_overlap(&c.sequence, config.nanopore)?
                    } else {
                        0
                    };
                    if let ClosureEvidence::SpanOnly { span } = &evidence
                        && c.sequence.len() - native < *span
                    {
                        native = 0;
                        legacy_vetoed = true;
                    }
                    let witnessed_spans = match &evidence {
                        ClosureEvidence::SpanVariation { spans } => Some(spans.as_slice()),
                        _ => None,
                    };
                    if native > 0 {
                        match graph_legacy_survivor_guard(
                            &c,
                            native,
                            circular_paths,
                            witnessed_spans,
                        ) {
                            Some(circular_closure::LegacyGuard::Veto) => {
                                native = 0;
                                legacy_vetoed = true;
                            }
                            Some(circular_closure::LegacyGuard::Unresolved) => {
                                native = 0;
                                legacy_vetoed = true;
                                inconclusive = true;
                            }
                            _ => {}
                        }
                    }
                    if native == 0 && witnessed_spans.is_some() {
                        inconclusive = true;
                    }
                    c.sequence.truncate(c.sequence.len() - native);
                    if native > 0 {
                        match graph_closure_evidence(&c, circular_paths) {
                            ClosureEvidence::Exact { span, overlap } => {
                                graph_overlap = overlap;
                                c.sequence.truncate(span);
                            }
                            ClosureEvidence::Unresolved | ClosureEvidence::SpanVariation { .. } => {
                                // A partial/ambiguous certificate cannot
                                // legitimize an already-applied legacy cut.
                                c.sequence = original_dna.read(originals[original_ids[i]].1)?;
                                native = 0;
                                legacy_vetoed = true;
                                inconclusive = true;
                            }
                            _ => {}
                        }
                    }
                    native + graph_overlap
                }
            }
        };
        if c.sequence.len() < config.min_contig_length {
            return Ok(None);
        }
        Ok(Some(TrimmedContig {
            index: i,
            contig: c,
            start,
            terminal,
            overlap,
            graph_overlap,
            legacy_vetoed,
            inconclusive,
        }))
    };
    let threads = rayon::current_num_threads().max(1);
    let configured_budget = circular_budget_bytes(config, threads);
    let budget = finish_circular_jobs(
        &mut trimmed,
        configured_budget,
        threads,
        closing_peak,
        close,
    );
    log::info!(
        "Final terminal trimming and circular closure completed in {:.3}s; {} eligible circles",
        closing_started.elapsed().as_secs_f64(),
        eligible_circles,
    );
    log::debug!(
        "Circular-overlap admission: {} / {} MiB admitted / configured estimated job budget",
        budget / (1 << 20),
        configured_budget / (1 << 20)
    );
    let mut final_contigs = Vec::new();
    for item in trimmed {
        if let Some(item) = item? {
            let TrimmedContig {
                index: i,
                contig: c,
                start,
                terminal,
                overlap,
                graph_overlap,
                legacy_vetoed,
                inconclusive,
            } = item;
            let original = original_ids[i];
            let decision = &mut decisions[original];
            decision.final_start = decision.mask_start + start;
            decision.final_end = decision.final_start + c.sequence.len();
            decision.circular_overlap_removed = overlap;
            decision.circular_graph_closure_removed = graph_overlap;
            decision.circular_graph_legacy_overlap_vetoed = legacy_vetoed;
            decision.circular_graph_closure_inconclusive = inconclusive;
            decision.final_circular = c.circular;
            decision.kept = true;
            decision.reason = "retained".into();
            stats.terminal_trimmed_bases += terminal;
            stats.circular_overlap_removed_bases += overlap;
            stats.circular_graph_closure_removed_bases += graph_overlap;
            stats.circular_graph_closure_trimmed_contigs += usize::from(graph_overlap > 0);
            stats.circular_graph_legacy_overlap_vetoes += usize::from(legacy_vetoed);
            stats.circular_graph_closure_inconclusive += usize::from(inconclusive);
            stats.circular_labels_cleared_by_cropping +=
                usize::from(decision.input_circular && !c.circular);
            final_contigs.push(c);
        }
    }
    for &i in &original_ids {
        if !decisions[i].kept {
            decisions[i].reason = "no_assigned_used_read_support_or_too_short".into();
            stats.uncovered_contigs += 1;
        }
    }
    let mut removed = Vec::new();
    for ((mut c, span), d) in originals.into_iter().zip(&decisions) {
        if !d.kept {
            c.sequence = original_dna.read(span)?;
            removed.push(c);
            continue;
        }
        if d.final_start == 0 && d.final_end == span.bases {
            continue;
        }
        let sequence = original_dna.read(span)?;
        for (label, start, end) in [
            ("left", 0, d.final_start),
            ("right", d.final_end, span.bases),
        ] {
            if start < end {
                removed.push(ContigRecord {
                    id: format!("{}.removed_{label}_{start}_{end}", c.id),
                    sequence: sequence[start..end].to_vec(),
                    coverage: c.coverage,
                    circular: false,
                });
            }
        }
    }
    stats.output_contigs = final_contigs.len();
    stats.output_bases = final_contigs.iter().map(|c| c.sequence.len()).sum();
    Ok(FinalizeResult {
        contigs: final_contigs,
        removed,
        decisions,
        stats,
    })
}

/// Consume native assembly DNA; spool originals only for removed-interval output.
pub(crate) fn finalize_owned(
    contigs: Vec<ContigRecord>,
    used_reads: &[UsedRead],
    store: &ReadStore,
    config: &FinalizeConfig,
    temporary_directory: &std::path::Path,
) -> Result<FinalizeResult> {
    let load = |read: UsedRead| {
        let (_, sequence) = store
            .get(read.read_id)
            .with_context(|| format!("loading final used read {}", read.read_id))?;
        Ok(if read.reverse {
            reverse_complement(&sequence)
        } else {
            sequence
        })
    };
    finalize_owned_impl(contigs, used_reads, config, load, None, temporary_directory)
}

pub fn finalize(
    contigs: &[ContigRecord],
    used_reads: &[UsedRead],
    store: &ReadStore,
    config: &FinalizeConfig,
) -> Result<FinalizeResult> {
    finalize_from_store(contigs, used_reads, store, config, None)
}

/// Graph-aware finalization additionally removes a short exact closing anchor
/// overhang only when one complete original selected C+1 word certifies its
/// raw-base span. Legacy public entry points do not enable this operation.
pub fn finalize_with_circular_paths(
    contigs: &[ContigRecord],
    used_reads: &[UsedRead],
    store: &ReadStore,
    config: &FinalizeConfig,
    circular_paths: &CircularPathConfig<'_>,
) -> Result<FinalizeResult> {
    circular_paths.sketch.validate()?;
    finalize_from_store(contigs, used_reads, store, config, Some(circular_paths))
}

fn finalize_from_store(
    contigs: &[ContigRecord],
    used_reads: &[UsedRead],
    store: &ReadStore,
    config: &FinalizeConfig,
    circular_paths: Option<&CircularPathConfig<'_>>,
) -> Result<FinalizeResult> {
    let load = |read: UsedRead| {
        let (_, seq) = store
            .get(read.read_id)
            .with_context(|| format!("loading final used read {}", read.read_id))?;
        Ok(if read.reverse {
            reverse_complement(&seq)
        } else {
            seq
        })
    };
    if let Some(paths) = circular_paths {
        finalize_impl_with_circular_paths(contigs, used_reads, config, load, Some((store, paths)))
    } else {
        finalize_impl(contigs, used_reads, config, load)
    }
}
