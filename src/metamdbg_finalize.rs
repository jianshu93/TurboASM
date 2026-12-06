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

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct UsedRead {
    pub read_id: usize,
    pub reverse: bool,
}

#[derive(Clone, Debug)]
pub struct FinalizeConfig {
    pub memory_gb: usize,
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
        if lengths[short] > 60000 || start >= end {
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

fn native_masks(contigs: &[ContigRecord], config: &FinalizeConfig) -> Result<MaskResult> {
    let lengths: Vec<_> = contigs.iter().map(|c| c.sequence.len()).collect();
    let ranges = panel_ranges(contigs, native_index_bases(config.memory_gb, 0.2));
    let mut intervals = Vec::new();
    for (part, range) in ranges.iter().enumerate() {
        log::debug!("Native DNA mask panel {} of {}", part + 1, ranges.len());
        let mut mapper = Aligner::builder(Preset::Asm20).cigar(true).from_seqs(
            range
                .clone()
                .map(|i| (format!("ctg{i}"), contigs[i].sequence.clone()))
                .collect(),
        )?;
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
        let mapped: Vec<Vec<_>> = contigs
            .par_iter()
            .enumerate()
            .map(|(query, c)| {
                // ContigDerep passes qname=NULL: empty query name preserves
                // hash0 and does not activate name-based NO_DUAL filtering.
                mapper
                    .map_seq("", &c.sequence)
                    .mappings
                    .into_iter()
                    .filter_map(|m| {
                        let target = range.start + m.target_id;
                        if m.block_len == 0
                            || target == query
                            || c.sequence.len().min(contigs[target].sequence.len()) > 60000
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
                    .collect()
            })
            .collect();
        intervals.extend(mapped.into_iter().flatten());
    }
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
    for m in mapper.map_seq("", sequence).mappings {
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
    sequences: Vec<(String, Vec<u8>)>,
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
    let mut mapper = builder.from_seqs(sequences)?;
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
        let mapper = support_panel_mapper(
            range
                .clone()
                .map(|i| (format!("ctg{i}"), contigs[i].sequence.clone()))
                .collect(),
            config.nanopore,
            &mut native_mid_occ,
        )?;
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
        .from_seqs(vec![("target".into(), sequence.to_vec())])?;
    mapper.options_mut().flags.insert(
        AlignFlags::ALL_CHAINS | AlignFlags::NO_DIAG | AlignFlags::NO_DUAL | AlignFlags::NO_LJOIN,
    );
    let mut maximum = 0;
    for m in mapper.map_seq("target", sequence).mappings {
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
    let mask = native_masks(contigs, config)?;
    let masks = &mask.bounds;
    let mut decisions = Vec::with_capacity(contigs.len());
    let mut masked = Vec::new();
    let mut original_ids = Vec::new();
    let mut stats = FinalizeStats {
        input_contigs: contigs.len(),
        mask_index_partitions: mask.partitions,
        ..Default::default()
    };
    for (i, (c, &(start, end))) in contigs.iter().zip(masks).enumerate() {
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
        let mut next = c.clone();
        // Native ContigDerep preserves the input header even when it retains
        // only an interval. Guarded legacy callers use a separate policy.
        if !native_policy {
            next.circular &= start == 0 && end == c.sequence.len();
        }
        next.sequence = c.sequence[start..end].to_vec();
        masked.push(next);
        original_ids.push(i);
    }
    let (support, parts) = used_read_support(&masked, &used, config, &load)?;
    stats.used_read_index_partitions = parts;
    let trimmed: Vec<Result<Option<TrimmedContig>>> = masked
        .into_par_iter()
        .enumerate()
        .map(|(i, mut c)| {
            let Some((mut start, mut end)) = support[i] else {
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
            c.sequence = c.sequence[start..end].to_vec();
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
                                ClosureEvidence::Unresolved
                                | ClosureEvidence::SpanVariation { .. } => {
                                    // A partial/ambiguous certificate cannot
                                    // legitimize an already-applied legacy cut.
                                    c.sequence = contigs[original_ids[i]].sequence.clone();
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
        })
        .collect();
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
    for (c, d) in contigs.iter().zip(&decisions) {
        if !d.kept {
            removed.push(c.clone());
            continue;
        }
        for (label, start, end) in [
            ("left", 0, d.final_start),
            ("right", d.final_end, c.sequence.len()),
        ] {
            if start < end {
                let mut r = c.clone();
                r.id = format!("{}.removed_{label}_{start}_{end}", c.id);
                r.sequence = c.sequence[start..end].to_vec();
                r.circular = false;
                removed.push(r);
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
