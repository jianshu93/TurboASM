//! Whole-read reconstruction port from metaMDBG 62951a74.
//!
//! Recruitment follows ReadVsContigMapper's canonical minimizer-pair anchors,
//! bounded predecessor chaining, and single best contig assignment per source
//! read. Nucleotide overlaps use the requested in-process rammap library;
//! placement/path/stitch policies follow the active ToBasespace2 implementation.
//! This module performs no adjacent-anchor reconstruction or fragment POA.
//! Native overlap indexes use k15/w10 without HPC even for HiFi reads: the
//! upstream index constructor uses the null preset before mapping options are
//! set. SIMD enumerates packed k-mers; native hash ranking and window/tie
//! selection preserve these exact parameters and emitted seeds.
use crate::dedup::ContigRecord;
use crate::io::reverse_complement;
use crate::mapper::api::MappingSession;
use crate::mapper::{Aligner, Preset, Strand, align::map::AlignFlags};
use crate::metamdbg::MetaContig;
use crate::metamdbg_postprocess::PreparedContig;
use crate::minimizer::{Minimizer, SketchRead, metamdbg_spacing};
use crate::store::ReadStore;
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct BaseSpaceConfig {
    pub memory_gb: usize,
    /// Byte budget for replaying the indexed minimizer-read store.
    pub batch_bases: usize,
    pub min_contig_length: usize,
    pub nanopore: bool,
    pub density: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReadPlacement {
    pub read_id: usize,
    pub contig_id: usize,
    pub read_start: usize,
    pub read_end: usize,
    /// Native pair-index interval, ending at the last paired minimizer index.
    pub contig_start: usize,
    pub contig_end: usize,
    pub reverse: bool,
    pub match_score: i32,
    pub read_start_bp: usize,
    pub read_end_bp: usize,
    pub read_length: usize,
}

#[derive(Clone, Debug)]
pub struct BaseSpacePiece {
    pub contig: ContigRecord,
    pub original_path: usize,
    /// Index in the exact prepared mapper-target collection.
    pub mapper_contig: usize,
    /// Half-open minimizer coordinates in the native exported target spelling.
    /// Circular spellings include source_k closing-context minimizers.
    pub minimizer_start: usize,
    pub minimizer_end: usize,
    /// Whether reconstruction/curation retained the prepared target endpoints.
    /// Validated circular self-overlap normalization is not arbitrary cropping.
    pub retained_left_dna_endpoint: bool,
    pub retained_right_dna_endpoint: bool,
    pub extend_left: bool,
    pub extend_right: bool,
    pub read_path: Vec<usize>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct BaseSpaceStats {
    pub input_contigs: usize,
    pub recruited_reads: usize,
    pub index_partitions: usize,
    pub read_partitions: usize,
    pub read_paths: usize,
    pub split_contigs: usize,
    /// Emitted partial/split or arbitrarily suffix-cropped graph-circle pieces.
    /// These structural checks are not independent-read closure proof.
    pub unverified_circular_pieces: usize,
    pub unreconstructed_contigs: usize,
    pub output_contigs: usize,
    pub output_bases: usize,
    pub overlap_alignments: usize,
    pub erroneous_reads: usize,
    pub low_complexity_discarded: usize,
    /// Native size_t count underflow, followed by std::string::substr clamping.
    pub native_stitch_count_wraps: usize,
    pub native_terminal_count_wraps: usize,
    /// Rejected candidate evaluations, including retries; not unique edges.
    pub guarded_rewind_rejections: usize,
    /// Historical counter retained for run.json compatibility. Native
    /// reconstruction has no identity/paired-edit rejection policy, so it is0.
    pub guarded_hifi_overlap_rejections: usize,
}

#[derive(Clone, Debug, Default)]
pub struct BaseSpaceResult {
    pub pieces: Vec<BaseSpacePiece>,
    pub stats: BaseSpaceStats,
    /// The native mapper assigns every recruited read to only one contig.
    /// This metadata is retained for the subsequent native-style read panels.
    pub recruitments: Vec<ReadPlacement>,
    pub partitions: Vec<ReadPartition>,
}

/// Native ReadPartitionner membership. Piece IDs index BaseSpaceResult::pieces
/// before any downstream filtering; read IDs refer to the immutable ReadStore.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ReadPartition {
    pub target_ids: Vec<usize>,
    pub read_ids: Vec<usize>,
    pub piece_ids: Vec<usize>,
}

/// Recruitment and native four-decimal-GB bins, computed before any target
/// reconstruction. A plan belongs to the exact prepared target collection.
#[derive(Debug)]
pub struct ReconstructionPlan {
    pub recruitments: Vec<ReadPlacement>,
    pub partitions: Vec<ReadPartition>,
    pub index_partitions: usize,
    target_lengths: Vec<usize>,
    placement_offsets: Vec<usize>,
    placement_indices: Vec<usize>,
    target_partitions: Vec<usize>,
}
impl ReconstructionPlan {
    /// Seed global counts once; add each bin's outcomes with add_reconstruction.
    pub fn stats(&self) -> BaseSpaceStats {
        BaseSpaceStats {
            input_contigs: self.target_lengths.len(),
            recruited_reads: self.recruitments.len(),
            index_partitions: self.index_partitions,
            read_partitions: self.partitions.len(),
            // Zero-cost empty targets have no executable native bin.
            unreconstructed_contigs: self
                .target_partitions
                .iter()
                .filter(|&&bin| bin == usize::MAX)
                .count(),
            ..BaseSpaceStats::default()
        }
    }
    fn placement_indices(&self, target: usize) -> &[usize] {
        &self.placement_indices[self.placement_offsets[target]..self.placement_offsets[target + 1]]
    }
}
impl BaseSpaceStats {
    /// Add reconstruction outcomes without recounting the plan's global input,
    /// recruitment, index-panel or read-bin totals. DNA totals precede polishing.
    pub fn add_reconstruction(&mut self, part: &Self) {
        self.read_paths += part.read_paths;
        self.split_contigs += part.split_contigs;
        self.unverified_circular_pieces += part.unverified_circular_pieces;
        self.unreconstructed_contigs += part.unreconstructed_contigs;
        self.output_contigs += part.output_contigs;
        self.output_bases += part.output_bases;
        self.overlap_alignments += part.overlap_alignments;
        self.erroneous_reads += part.erroneous_reads;
        self.low_complexity_discarded += part.low_complexity_discarded;
        self.native_stitch_count_wraps += part.native_stitch_count_wraps;
        self.native_terminal_count_wraps += part.native_terminal_count_wraps;
        self.guarded_rewind_rejections += part.guarded_rewind_rejections;
        self.guarded_hifi_overlap_rejections += part.guarded_hifi_overlap_rejections;
    }
}

/// Restore the pre-partition global target order without reordering the native
/// path parts within a target. Each target belongs to exactly one read bin.
pub fn restore_global_piece_order(pieces: &mut [BaseSpacePiece]) {
    pieces.sort_by_key(|piece| piece.mapper_contig);
}

#[derive(Clone, Copy)]
struct PairPosition {
    contig: usize,
    position: usize,
    reverse: bool,
}
#[derive(Clone, Copy)]
struct Anchor {
    contig: usize,
    reference: usize,
    query: usize,
    reverse: bool,
}
#[derive(Clone, Copy)]
struct TargetView<'a> {
    tokens: &'a [u64],
    circular: bool,
    original_path: usize,
    minimizer_start: usize,
    extend_left: bool,
    extend_right: bool,
}
fn pair(a: u64, b: u64) -> ((u64, u64), bool) {
    if a <= b {
        ((a, b), false)
    } else {
        ((b, a), true)
    }
}

/// Recreate ToMinspace's C + source_k circular export from the public one-cycle
/// representation. Linear contigs already contain their terminal k-1 context.
pub fn native_contig_tokens(contig: &MetaContig) -> Vec<u64> {
    let mut tokens = contig.tokens.clone();
    if contig.circular && !tokens.is_empty() {
        for index in 0..contig.source_k {
            tokens.push(contig.tokens[index % contig.tokens.len()]);
        }
    }
    tokens
}

fn better_placement(candidate: &ReadPlacement, old: &ReadPlacement) -> bool {
    candidate.match_score > old.match_score
        || (candidate.match_score == old.match_score && candidate.contig_start < old.contig_start)
}

/// ReadVsContigMapper::chainAnchors/argmaxPosition/writeAlignment. In
/// particular, the native ten-anchor predecessor window is not a ten-token
/// or a ten-kilobase search, and its active score is 20-|d_ref-d_query|.
fn chain_anchors(
    anchors: &[Anchor],
    minimizers: &[Minimizer],
    read_id: usize,
    read_length: usize,
    spacing: f32,
) -> Option<ReadPlacement> {
    if anchors.len() < 2 {
        return None;
    }
    let mut scores = vec![0f32; anchors.len()];
    let mut parents = vec![None; anchors.len()];
    for (i, current) in anchors.iter().enumerate() {
        let mut best_score = 0f32;
        let mut best_previous = None;
        for j in (i.saturating_sub(10)..i).rev() {
            let previous = anchors[j];
            if current.reference == previous.reference
                || current.query == previous.query
                || current.reverse != previous.reverse
            {
                continue;
            }
            let dq = if current.reverse {
                previous.query as i64 - current.query as i64
            } else {
                current.query as i64 - previous.query as i64
            };
            let dr = current.reference as i64 - previous.reference as i64;
            let reference_spacing =
                (current.reference as f32 * spacing - previous.reference as f32 * spacing) as i32;
            if reference_spacing > 5000 || dr <= 0 || (dr - dq).abs() > 100 {
                continue;
            }
            let query_spacing = if current.reverse {
                minimizers[previous.query].start as i64 - minimizers[current.query].start as i64
            } else {
                minimizers[current.query].start as i64 - minimizers[previous.query].start as i64
            };
            if query_spacing > 5000 || dq < 0 {
                continue;
            }
            let score = scores[j] + 20f32 - (dr - dq).abs() as f32;
            if score > best_score {
                best_score = score;
                best_previous = Some(j);
            }
        }
        parents[i] = best_previous;
        scores[i] = if best_previous.is_some() {
            best_score
        } else {
            20.0
        };
    }
    let mut best = 0;
    for i in 1..scores.len() {
        if scores[i] > scores[best] {
            best = i;
        }
    }
    let mut interval = vec![best];
    while let Some(previous) = parents[*interval.last().unwrap()] {
        interval.push(previous);
    }
    if interval.len() < 2 {
        return None;
    }
    interval.reverse();
    let first = anchors[interval[0]];
    let last = anchors[*interval.last().unwrap()];
    let reverse = first.query > last.query;
    let (read_start, read_end) = if reverse {
        (last.query, first.query + 1)
    } else {
        (first.query, last.query + 1)
    };
    let read_start_bp = minimizers[read_start].start as usize;
    let read_end_bp = minimizers[read_end].start as usize;
    let overhang_start = (read_start_bp as f32 / spacing) as i32;
    let overhang_end = ((read_length - read_end_bp) as f32 / spacing) as i32;
    Some(ReadPlacement {
        read_id,
        contig_id: first.contig,
        read_start,
        read_end,
        contig_start: first.reference,
        contig_end: last.reference + 1,
        reverse,
        match_score: interval.len() as i32 - overhang_start - overhang_end,
        read_start_bp,
        read_end_bp,
        read_length,
    })
}

fn recruit_one(
    read: &SketchRead,
    read_length: usize,
    index: &HashMap<(u64, u64), Vec<PairPosition>>,
    spacing: f32,
) -> Option<ReadPlacement> {
    let mut best: Option<ReadPlacement> = None;
    for segment in &read.segments {
        let mut anchors = Vec::new();
        for (position, window) in segment.windows(2).enumerate() {
            let (key, reverse) = pair(window[0].token, window[1].token);
            if let Some(targets) = index.get(&key) {
                anchors.extend(targets.iter().map(|target| Anchor {
                    contig: target.contig,
                    reference: target.position,
                    query: position,
                    reverse: target.reverse != reverse,
                }));
            }
        }
        anchors.sort_by_key(|a| (a.contig, a.reference, a.query));
        let mut begin = 0;
        while begin < anchors.len() {
            let mut end = begin + 1;
            while end < anchors.len() && anchors[end].contig == anchors[begin].contig {
                end += 1;
            }
            if let Some(candidate) = chain_anchors(
                &anchors[begin..end],
                segment,
                read.read_id,
                read_length,
                spacing,
            ) && best
                .as_ref()
                .is_none_or(|old| better_placement(&candidate, old))
            {
                best = Some(candidate);
            }
            begin = end;
        }
    }
    best
}

fn recruit_impl(
    paths: &[TargetView<'_>],
    store: &ReadStore,
    config: &BaseSpaceConfig,
) -> Result<(Vec<ReadPlacement>, usize)> {
    ensure!(
        config.memory_gb > 0 && config.batch_bases > 0,
        "base-space memory and replay budgets must be positive"
    );
    ensure!(
        config.density.is_finite() && config.density > 0.0 && config.density <= 1.0,
        "invalid minimizer density"
    );
    let total_memory = config
        .memory_gb
        .checked_mul(1usize << 30)
        .context("base-space memory budget overflow")?;
    let metadata_bytes = store
        .len()
        .checked_mul(std::mem::size_of::<Option<ReadPlacement>>())
        .context("read-placement metadata overflow")?;
    ensure!(
        metadata_bytes <= total_memory / 3,
        "read-placement index needs {metadata_bytes} bytes; increase --memory-gb"
    );
    let index_budget = total_memory / 4;
    let spacing = metamdbg_spacing(config.density) as f32;
    let mut best = vec![None; store.len()];
    let mut first = 0;
    let mut partitions = 0;
    while first < paths.len() {
        let mut end = first;
        let mut estimated = 0usize;
        while end < paths.len() {
            let count = paths[end].tokens.len();
            // Includes hash capacity, tuple keys, per-key Vec allocation and
            // pair occurrences. No seed-frequency cap is applied per panel.
            let bytes = count
                .saturating_sub(1)
                .checked_mul(240)
                .context("contig-pair index overflow")?;
            if end > first && estimated.saturating_add(bytes) > index_budget {
                break;
            }
            ensure!(
                bytes <= index_budget,
                "contig {end} pair index exceeds reconstruction index budget; increase --memory-gb"
            );
            estimated += bytes;
            end += 1;
        }
        let mut index: HashMap<(u64, u64), Vec<PairPosition>> = HashMap::new();
        for (contig, path) in paths.iter().enumerate().take(end).skip(first) {
            for (position, window) in path.tokens.windows(2).enumerate() {
                let (key, reverse) = pair(window[0], window[1]);
                index.entry(key).or_default().push(PairPosition {
                    contig,
                    position,
                    reverse,
                });
            }
        }
        partitions += 1;
        log::debug!(
            "Native whole-read recruitment panel {partitions}: contigs {first}..{end}, {} distinct pairs",
            index.len()
        );
        store.for_each_sketch_batch(config.batch_bases, |batch| {
            let placements: Vec<_> = batch
                .par_iter()
                .map(|read| {
                    recruit_one(
                        read,
                        store
                            .read_length(read.read_id)
                            .expect("validated stored read ID"),
                        &index,
                        spacing,
                    )
                })
                .collect();
            for candidate in placements.into_iter().flatten() {
                let read_id = candidate.read_id;
                if best[read_id]
                    .as_ref()
                    .is_none_or(|old| better_placement(&candidate, old))
                {
                    best[read_id] = Some(candidate);
                }
            }
            Ok(())
        })?;
        first = end;
    }
    Ok((best.into_iter().flatten().collect(), partitions))
}

/// Native recruitment metadata, independently usable by differential probes.
pub fn recruit_reads(
    paths: &[MetaContig],
    store: &ReadStore,
    config: &BaseSpaceConfig,
) -> Result<Vec<ReadPlacement>> {
    let tokens: Vec<_> = paths.iter().map(native_contig_tokens).collect();
    let views: Vec<_> = paths
        .iter()
        .enumerate()
        .map(|(id, path)| TargetView {
            tokens: &tokens[id],
            circular: path.circular,
            original_path: id,
            minimizer_start: 0,
            extend_left: path.extend_left,
            extend_right: path.extend_right,
        })
        .collect();
    Ok(recruit_impl(&views, store, config)?.0)
}

fn prepared_views(paths: &[PreparedContig]) -> Vec<TargetView<'_>> {
    paths
        .iter()
        .map(|path| TargetView {
            tokens: &path.tokens,
            circular: path.circular,
            original_path: path.original_path,
            minimizer_start: path.minimizer_start,
            extend_left: path.extend_left,
            extend_right: path.extend_right,
        })
        .collect()
}

/// Exact prepared targets for both native RepeatRemover recruitment and final
/// whole-read conversion. No circular context is appended a second time.
pub fn recruit_prepared(
    paths: &[PreparedContig],
    store: &ReadStore,
    config: &BaseSpaceConfig,
) -> Result<Vec<ReadPlacement>> {
    Ok(recruit_impl(&prepared_views(paths), store, config)?.0)
}

#[derive(Clone, Debug)]
struct Bounds {
    query_start: usize,
    query_end: usize,
    target_start: usize,
    target_end: usize,
    query_length: usize,
    target_length: usize,
    reverse: bool,
    cigar: Vec<(usize, u8)>,
}
#[derive(Clone, Debug)]
struct ReadEdge {
    source: usize,
    target: usize,
    bounds: Bounds,
}
#[derive(Clone, Debug)]
struct ReadPath {
    reads: Vec<usize>,
    edges: Vec<ReadEdge>,
    start: usize,
    end: usize,
}

/// AlignmentCacheFunctor plans strict-reference paths in minimizer space,
/// without DNA alignment or erroneous-read checks. Only adjacent planned
/// pairs are subsequently mapped with the MAP preset before real traversal.
fn native_planned_pairs(alignments: &[ReadPlacement]) -> Vec<(usize, usize)> {
    let mut paths: Vec<ReadPath> = Vec::new();
    let mut pairs = Vec::new();
    loop {
        let mut first = None;
        let mut minimum_start = None;
        let mut maximum_score = i32::MIN;
        for (i, placement) in alignments.iter().enumerate() {
            if paths.iter().any(|path| overlaps_path(placement, path)) {
                continue;
            }
            let start = *minimum_start.get_or_insert(placement.contig_start);
            if placement.contig_start > start {
                break;
            }
            if placement.match_score > maximum_score {
                first = Some(i);
                maximum_score = placement.match_score;
            }
        }
        let Some(first) = first else {
            break;
        };
        let mut i = first;
        let mut reads = vec![alignments[i].read_id];
        loop {
            let previous = &alignments[i];
            let mut best = None;
            for (j, next) in alignments.iter().enumerate().skip(i + 1) {
                if next.contig_start > previous.contig_end {
                    break;
                }
                if !reference_overlap(previous, next) {
                    continue;
                }
                if best.is_none_or(|old: usize| {
                    next.match_score > alignments[old].match_score
                        || (next.match_score == alignments[old].match_score
                            && next.read_id < alignments[old].read_id)
                }) {
                    best = Some(j);
                }
            }
            let Some(next) = best else {
                break;
            };
            pairs.push((previous.read_id, alignments[next].read_id));
            reads.push(alignments[next].read_id);
            i = next;
        }
        paths.push(ReadPath {
            reads,
            edges: Vec::new(),
            start: alignments[first].contig_start,
            end: alignments[i].contig_end,
        });
    }
    pairs
}

struct ReadCache<'a> {
    store: &'a ReadStore,
    sequences: HashMap<usize, (Arc<Vec<u8>>, u64)>,
    used: usize,
    budget: usize,
    tick: u64,
}
impl<'a> ReadCache<'a> {
    fn new(store: &'a ReadStore, budget: usize) -> Self {
        Self {
            store,
            sequences: HashMap::new(),
            used: 0,
            budget,
            tick: 0,
        }
    }
    fn get(&mut self, placement: &ReadPlacement) -> Result<Arc<Vec<u8>>> {
        self.tick += 1;
        if let Some((sequence, last)) = self.sequences.get_mut(&placement.read_id) {
            *last = self.tick;
            return Ok(sequence.clone());
        }
        let (_, mut sequence) = self.store.get(placement.read_id)?;
        ensure!(
            sequence.len() == placement.read_length,
            "read length changed in packed source {}",
            placement.read_id
        );
        if placement.reverse {
            sequence = reverse_complement(&sequence);
        }
        while self.used + sequence.len() > self.budget && !self.sequences.is_empty() {
            let id = *self
                .sequences
                .iter()
                .min_by_key(|(_, (_, tick))| tick)
                .unwrap()
                .0;
            self.used -= self.sequences.remove(&id).unwrap().0.len();
        }
        self.used += sequence.len();
        let sequence = Arc::new(sequence);
        self.sequences
            .insert(placement.read_id, (sequence.clone(), self.tick));
        Ok(sequence)
    }
}

fn overlap_index(reference: &[u8], nanopore: bool, ava: bool) -> Result<Aligner> {
    let preset = match (nanopore, ava) {
        (true, true) => Preset::AvaOnt,
        (false, true) => Preset::AvaPb,
        (true, false) => Preset::MapOnt,
        (false, false) => Preset::MapHifi,
    };
    let mut aligner = Aligner::builder(preset)
        .k(15)
        .w(10)
        .hpc(false)
        .mid_occ(5)
        .cigar(true)
        .from_seqs(vec![("target".into(), reference.to_vec())])?;
    aligner.options_mut().chaining.min_chain_score = 500;
    aligner.options_mut().seeding.mid_occ = 5;
    Ok(aligner)
}
fn cigar(text: &str) -> Result<Vec<(usize, u8)>> {
    let mut size = 0usize;
    let mut result = Vec::new();
    for byte in text.bytes() {
        if byte.is_ascii_digit() {
            size = size
                .checked_mul(10)
                .and_then(|n| n.checked_add((byte - b'0') as usize))
                .context("CIGAR overflow")?;
        } else {
            ensure!(
                size > 0 && b"MIDNSHP=X".contains(&byte),
                "invalid rammap CIGAR"
            );
            result.push((size, byte));
            size = 0;
        }
    }
    ensure!(size == 0, "truncated rammap CIGAR");
    Ok(result)
}
fn compute_alignments(
    index: &Aligner,
    reference_length: usize,
    query: &[u8],
    session: &mut MappingSession,
) -> Result<Vec<Bounds>> {
    index
        .map_seq_with_session("", query, session)
        .mappings
        .into_iter()
        .map(|mapping| {
            ensure!(
                mapping.query_start <= mapping.query_end
                    && mapping.query_end <= query.len()
                    && mapping.target_start <= mapping.target_end
                    && mapping.target_end <= reference_length,
                "invalid rammap overlap coordinates"
            );
            let cigar = cigar(mapping.cigar.as_deref().unwrap_or(""))?;
            Ok(Bounds {
                query_start: mapping.query_start,
                query_end: mapping.query_end,
                target_start: mapping.target_start,
                target_end: mapping.target_end,
                query_length: query.len(),
                target_length: reference_length,
                reverse: mapping.strand == Strand::Reverse,
                cigar,
            })
        })
        .collect()
}
fn alignment_span(bound: &Bounds) -> usize {
    (bound.query_end - bound.query_start).min(bound.target_end - bound.target_start)
}

fn valid_overlap(bound: &Bounds, check_max_hang: bool) -> bool {
    if bound.reverse || bound.target_start < bound.query_start {
        return false;
    }
    let query_right = bound.query_length - bound.query_end;
    let target_right = bound.target_length - bound.target_end;
    let ext5 = bound.query_start.min(bound.target_start);
    let ext3 = query_right.min(target_right);
    let span = bound.query_end - bound.query_start;
    if check_max_hang
        && (ext5 > 200 || ext3 > 200 || (span as f32) < (span + ext5 + ext3) as f32 * 0.8f32)
    {
        return false;
    }
    if (bound.query_start <= bound.target_start && query_right <= target_right)
        || (bound.query_start >= bound.target_start && query_right >= target_right)
    {
        return false;
    }
    span + ext5 + ext3 >= 500 && bound.target_end - bound.target_start + ext5 + ext3 >= 500
}

fn reference_overlap(previous: &ReadPlacement, next: &ReadPlacement) -> bool {
    next.contig_start > previous.contig_start + 1
        && next.contig_start + 1 < previous.contig_end
        && next.contig_end > previous.contig_end + 1
}
fn overlaps_path(alignment: &ReadPlacement, path: &ReadPath) -> bool {
    if alignment.contig_start >= path.start && alignment.contig_end <= path.end {
        return true;
    }
    if alignment.contig_start <= path.start && alignment.contig_end >= path.end {
        return true;
    }
    (alignment.contig_start >= path.start && path.end as i64 - alignment.contig_start as i64 > 0)
        || (alignment.contig_end <= path.end && alignment.contig_end as i64 - path.start as i64 > 0)
}

/// Literal subsampleMappedReads: discard the lowest-score redundant placement
/// only if every shared minimizer position retains more than ten other copies.
fn sample_error_support(index: usize, alignments: &[ReadPlacement]) -> Vec<usize> {
    let target = &alignments[index];
    let mut candidates = Vec::new();
    for j in (0..index).rev() {
        if alignments[j].contig_end >= target.contig_start + 3 {
            candidates.push(j);
        }
    }
    for (j, alignment) in alignments.iter().enumerate().skip(index + 1) {
        if alignment.contig_start + 3 > target.contig_end {
            break;
        }
        candidates.push(j);
    }
    candidates.sort_by_key(|&j| (alignments[j].match_score, alignments[j].read_id));
    let mut coverage = vec![0u32; target.contig_end - target.contig_start];
    for &j in &candidates {
        let alignment = &alignments[j];
        let start = alignment.contig_start.max(target.contig_start);
        let end = alignment.contig_end.min(target.contig_end);
        if start < end {
            for value in &mut coverage[start - target.contig_start..end - target.contig_start] {
                *value += 1;
            }
        }
    }
    let mut removed = HashSet::new();
    for &j in &candidates {
        let alignment = &alignments[j];
        let start = alignment.contig_start.max(target.contig_start);
        let end = alignment.contig_end.min(target.contig_end);
        if start < end
            && coverage[start - target.contig_start..end - target.contig_start]
                .iter()
                .all(|&value| value > 10)
        {
            removed.insert(j);
            for value in &mut coverage[start - target.contig_start..end - target.contig_start] {
                *value -= 1;
            }
        }
    }
    candidates
        .into_iter()
        .filter(|j| !removed.contains(j))
        .collect()
}

/// Native collectLowHighDepthRegions stores inclusive region ends, but its
/// getLength and isSupportedByRead methods use end-start and start..end. Keep
/// that one-base convention for the 200 bp test, including terminal regions.
fn chimeric(coverage: &[u64], mapped: &[u64], contig_coverage: f32) -> bool {
    if coverage.is_empty() {
        return false;
    }
    let threshold = if contig_coverage > 200.0 {
        3
    } else if contig_coverage > 70.0 {
        2
    } else if contig_coverage > 30.0 {
        1
    } else {
        0
    };
    let mut start = 0;
    while start < coverage.len() {
        let low = coverage[start] <= threshold;
        let mut end = start + 1;
        while end < coverage.len() && (coverage[end] <= threshold) == low {
            end += 1;
        }
        let inclusive_end = end - 1;
        if low && inclusive_end - start >= 200 {
            if contig_coverage < 10.0 {
                return mapped[start..inclusive_end].iter().all(|&value| value > 0);
            }
            return true;
        }
        start = end;
    }
    false
}

#[derive(Clone, Copy)]
struct SuccessorMode {
    reference_only: bool,
    allow_errors: bool,
    minimum_exit: usize,
}

struct PathBuilder<'a> {
    alignments: &'a [ReadPlacement],
    positions: HashMap<usize, usize>,
    reads: ReadCache<'a>,
    cached: HashMap<(usize, usize), Vec<Bounds>>,
    // Native planned MAP results, including no-hit vectors, are semantic
    // input to traversal and must survive eviction of on-demand AVA results.
    planned_map: HashMap<(usize, usize), Vec<Bounds>>,
    used: HashMap<(usize, usize), Bounds>,
    errors: HashMap<usize, bool>,
    mapping_session: MappingSession,
    nanopore: bool,
    coverage: f32,
    cache_bytes: usize,
    cache_budget: usize,
    alignment_count: usize,
    error_count: usize,
    stitch_count_wraps: usize,
    terminal_count_wraps: usize,
    guarded_overlaps: bool,
    rewind_rejections: usize,
    hifi_overlap_rejections: usize,
}
impl<'a> PathBuilder<'a> {
    fn new(
        alignments: &'a [ReadPlacement],
        store: &'a ReadStore,
        budget: usize,
        nanopore: bool,
        coverage: f32,
    ) -> Self {
        Self {
            alignments,
            positions: alignments
                .iter()
                .enumerate()
                .map(|(i, a)| (a.read_id, i))
                .collect(),
            reads: ReadCache::new(store, budget / 2),
            cached: HashMap::new(),
            planned_map: HashMap::new(),
            used: HashMap::new(),
            errors: HashMap::new(),
            mapping_session: MappingSession::new(),
            nanopore,
            coverage,
            cache_bytes: 0,
            cache_budget: budget / 2,
            alignment_count: 0,
            error_count: 0,
            stitch_count_wraps: 0,
            terminal_count_wraps: 0,
            guarded_overlaps: false,
            rewind_rejections: 0,
            hifi_overlap_rejections: 0,
        }
    }
    fn new_guarded(
        alignments: &'a [ReadPlacement],
        store: &'a ReadStore,
        budget: usize,
        nanopore: bool,
        coverage: f32,
    ) -> Self {
        let mut builder = Self::new(alignments, store, budget, nanopore, coverage);
        builder.guarded_overlaps = true;
        builder
    }
    fn prepare_native_cache(&mut self) -> Result<()> {
        let pairs = native_planned_pairs(self.alignments);
        // Keep tiny targets and one-worker runs on their original path. A fixed
        // number of chunks, rather than map_init jobs, bounds retained caches
        // even when nested mapper index work suspends a chunk's Rayon task.
        if pairs.len() >= 64
            && rayon::current_num_threads() > 1
            && self.reads.sequences.is_empty()
            && self.errors.is_empty()
        {
            if self.prepare_native_cache_parallel(&pairs)? {
                return Ok(());
            }
        }
        for pair in pairs {
            let source = self.positions[&pair.0];
            let reference = self.reads.get(&self.alignments[source])?;
            let query = self.reads.get(&self.alignments[self.positions[&pair.1]])?;
            let mapper = overlap_index(&reference, self.nanopore, false)?;
            let mut bounds =
                compute_alignments(&mapper, reference.len(), &query, &mut self.mapping_session)?;
            self.alignment_count += 1;
            // Error support uses this same MAP profile. Reuse the immutable
            // index and full result before native planned bounds drop CIGARs.
            self.erroneous_with_mapper(source, &reference, &mapper, Some((pair.1, &bounds)))?;
            // Native allAlignments stores bounds but no CIGAR elements.
            for alignment in &mut bounds {
                alignment.cigar = Vec::new();
            }
            self.planned_map.insert(pair, bounds);
        }
        Ok(())
    }
    /// Return false without doing work when the target is too small or its
    /// original read-cache allowance cannot cover parallel source groups.
    fn prepare_native_cache_parallel(&mut self, pairs: &[(usize, usize)]) -> Result<bool> {
        struct SourceGroup {
            source: usize,
            // Original pair ordinal and query placement; source order is the
            // order of first appearance, and each source keeps its pair order.
            queries: Vec<(usize, usize)>,
        }
        struct PairResult {
            ordinal: usize,
            bounds: Vec<Bounds>,
            error: Option<(usize, bool)>,
            alignments: usize,
            errors: usize,
        }
        let mut group_for_source = HashMap::new();
        let mut groups: Vec<SourceGroup> = Vec::new();
        for (ordinal, &(source_id, query_id)) in pairs.iter().enumerate() {
            let group = *group_for_source.entry(source_id).or_insert_with(|| {
                groups.push(SourceGroup {
                    source: self.positions[&source_id],
                    queries: Vec::new(),
                });
                groups.len() - 1
            });
            groups[group]
                .queries
                .push((ordinal, self.positions[&query_id]));
        }
        let workers = rayon::current_num_threads().min(4).min(groups.len() / 32);
        if workers < 2 {
            return Ok(false);
        }
        let longest_read = self
            .alignments
            .iter()
            .map(|placement| placement.read_length)
            .max()
            .unwrap_or(0);
        // All worker cache allowances together stay below the one original
        // cache allowance. Reserve additional room for live references and
        // decode/reverse-complement buffers outside the caches. If a source
        // cannot fit without an oversized cache entry, use the serial path.
        let transient_margin = longest_read.saturating_mul(4);
        let cache_per_worker = self
            .reads
            .budget
            .saturating_sub(transient_margin.saturating_mul(workers - 1))
            / workers;
        if cache_per_worker < longest_read.saturating_mul(2) {
            return Ok(false);
        }
        let chunk_size = groups.len().div_ceil(workers);
        let placements = self.alignments;
        let store = self.reads.store;
        let nanopore = self.nanopore;
        let coverage = self.coverage;
        let computed: Vec<Result<Vec<PairResult>>> = groups
            .par_chunks(chunk_size)
            .map(|chunk| {
                let mut worker = PathBuilder::new(
                    placements,
                    store,
                    cache_per_worker.saturating_mul(2),
                    nanopore,
                    coverage,
                );
                let mut results = Vec::new();
                for group in chunk {
                    let source_id = placements[group.source].read_id;
                    for (within_source, &(ordinal, query)) in group.queries.iter().enumerate() {
                        let before_alignments = worker.alignment_count;
                        let before_errors = worker.error_count;
                        let reference = worker.reads.get(&placements[group.source])?;
                        let query_sequence = worker.reads.get(&placements[query])?;
                        let mapper = overlap_index(&reference, nanopore, false)?;
                        let mut bounds = compute_alignments(
                            &mapper,
                            reference.len(),
                            &query_sequence,
                            &mut worker.mapping_session,
                        )?;
                        worker.alignment_count += 1;
                        let erroneous = worker.erroneous_with_mapper(
                            group.source,
                            &reference,
                            &mapper,
                            Some((placements[query].read_id, &bounds)),
                        )?;
                        for alignment in &mut bounds {
                            alignment.cigar = Vec::new();
                        }
                        results.push(PairResult {
                            ordinal,
                            bounds,
                            error: (within_source == 0).then_some((source_id, erroneous)),
                            alignments: worker.alignment_count - before_alignments,
                            errors: worker.error_count - before_errors,
                        });
                    }
                    worker.errors.remove(&source_id);
                }
                Ok(results)
            })
            .collect();
        let mut ordered = Vec::with_capacity(pairs.len());
        for chunk in computed {
            ordered.extend(chunk?);
        }
        // No output follows completion order. Preserve the first MAP result
        // reused for each source's error support and the original insert order,
        // including the last insert if a planned pair appears more than once.
        ordered.sort_unstable_by_key(|result| result.ordinal);
        for result in ordered {
            self.alignment_count += result.alignments;
            self.error_count += result.errors;
            if let Some((source_id, erroneous)) = result.error {
                self.errors.insert(source_id, erroneous);
            }
            self.planned_map
                .insert(pairs[result.ordinal], result.bounds);
        }
        Ok(true)
    }

    fn erroneous(&mut self, index: usize) -> Result<bool> {
        let target = &self.alignments[index];
        let id = target.read_id;
        if let Some(&error) = self.errors.get(&id) {
            return Ok(error);
        }
        let reference = self.reads.get(target)?;
        let mapper = overlap_index(&reference, self.nanopore, false)?;
        self.erroneous_with_mapper(index, &reference, &mapper, None)
    }
    fn erroneous_with_mapper(
        &mut self,
        index: usize,
        reference: &[u8],
        mapper: &Aligner,
        planned: Option<(usize, &[Bounds])>,
    ) -> Result<bool> {
        let id = self.alignments[index].read_id;
        if let Some(&error) = self.errors.get(&id) {
            return Ok(error);
        }
        let mut coverage = vec![0u64; reference.len()];
        let mut mapped = vec![0u64; reference.len()];
        for candidate in sample_error_support(index, self.alignments) {
            let candidate = &self.alignments[candidate];
            let computed;
            let alignments = if let Some((read_id, bounds)) = planned
                && read_id == candidate.read_id
            {
                bounds
            } else {
                let query = self.reads.get(candidate)?;
                computed =
                    compute_alignments(mapper, reference.len(), &query, &mut self.mapping_session)?;
                &computed
            };
            // Count logical requests as before, including an exact MAP reuse.
            self.alignment_count += 1;
            let mut best = None;
            let mut length = 0;
            for alignment in alignments {
                let span = alignment_span(alignment);
                if span > length {
                    length = span;
                    best = Some(alignment);
                }
            }
            let Some(alignment) = best else {
                continue;
            };
            let mut position = alignment.target_start;
            for &(size, kind) in &alignment.cigar {
                if b"M=X".contains(&kind) {
                    ensure!(
                        position + size <= coverage.len(),
                        "read overlap CIGAR exceeds source target"
                    );
                    for value in &mut coverage[position..position + size] {
                        *value += 1;
                    }
                    for value in &mut mapped[position..position + size] {
                        *value += 1;
                    }
                    position += size;
                } else if b"DN".contains(&kind) {
                    ensure!(
                        position + size <= mapped.len(),
                        "read overlap deletion exceeds source target"
                    );
                    for value in &mut mapped[position..position + size] {
                        *value += 1;
                    }
                    position += size;
                }
            }
        }
        let error = chimeric(&coverage, &mapped, self.coverage);
        if error {
            self.error_count += 1;
        }
        self.errors.insert(id, error);
        Ok(error)
    }
    fn best_successor(
        &mut self,
        index: usize,
        reference: &[u8],
        mapper: &mut Option<Aligner>,
        excluded: &HashSet<usize>,
        mode: SuccessorMode,
    ) -> Result<Option<usize>> {
        let SuccessorMode {
            reference_only,
            allow_errors,
            minimum_exit,
        } = mode;
        let previous = &self.alignments[index];
        let mut candidates = Vec::new();
        for (j, next) in self.alignments.iter().enumerate().skip(index + 1) {
            if excluded.contains(&next.read_id) {
                continue;
            }
            if reference_only {
                if next.contig_start > previous.contig_end {
                    break;
                }
                if !reference_overlap(previous, next) {
                    continue;
                }
            } else {
                if next.contig_start == previous.contig_start
                    || next.contig_end < previous.contig_end
                {
                    continue;
                }
                if next.contig_start > previous.contig_end + 100 {
                    break;
                }
            }
            candidates.push(j);
        }
        candidates.sort_by(|&a, &b| {
            self.alignments[b]
                .match_score
                .cmp(&self.alignments[a].match_score)
                .then(self.alignments[a].read_id.cmp(&self.alignments[b].read_id))
        });
        for j in candidates {
            let pair = (previous.read_id, self.alignments[j].read_id);
            if !self.planned_map.contains_key(&pair) && !self.cached.contains_key(&pair) {
                let query = self.reads.get(&self.alignments[j])?;
                if mapper.is_none() {
                    *mapper = Some(overlap_index(reference, self.nanopore, true)?);
                }
                let mut alignments = compute_alignments(
                    mapper.as_ref().unwrap(),
                    reference.len(),
                    &query,
                    &mut self.mapping_session,
                )?;
                self.alignment_count += 1;
                // Native cached successor bounds do not contain CIGARs.
                for alignment in &mut alignments {
                    alignment.cigar = Vec::new();
                }
                let bytes = alignments.len() * std::mem::size_of::<Bounds>();
                if self.cache_bytes + bytes > self.cache_budget {
                    self.cached.clear();
                    self.cache_bytes = 0;
                }
                self.cache_bytes += bytes;
                self.cached.insert(pair, alignments);
            }
            let mut best = None;
            let mut length = 0;
            let bounds = self
                .planned_map
                .get(&pair)
                .or_else(|| self.cached.get(&pair))
                .unwrap();
            for alignment in bounds {
                if !valid_overlap(alignment, !allow_errors) {
                    continue;
                }
                if self.guarded_overlaps && alignment.target_end < minimum_exit {
                    self.rewind_rejections += 1;
                    continue;
                }
                let span = alignment_span(alignment);
                if span > length {
                    length = span;
                    best = Some(alignment.clone());
                }
            }
            let Some(alignment) = best else {
                continue;
            };
            if !allow_errors && self.erroneous(j)? {
                continue;
            }
            self.used.insert(pair, alignment);
            return Ok(Some(j));
        }
        Ok(None)
    }
    fn path(&mut self, existing: &[ReadPath], max_end: usize) -> Result<Option<ReadPath>> {
        let mut first = None;
        let mut minimum_start = None;
        let mut maximum_score = i32::MIN;
        for (i, alignment) in self.alignments.iter().enumerate() {
            if existing.iter().any(|path| overlaps_path(alignment, path)) {
                continue;
            }
            if self.erroneous(i)? {
                continue;
            }
            let start = *minimum_start.get_or_insert(alignment.contig_start);
            if alignment.contig_start > start {
                break;
            }
            if alignment.match_score > maximum_score {
                maximum_score = alignment.match_score;
                first = Some(i);
            }
        }
        let Some(mut i) = first else {
            return Ok(None);
        };
        let mut path = vec![self.alignments[i].read_id];
        let mut edges: Vec<ReadEdge> = Vec::new();
        let mut best: Option<ReadPath> = None;
        let mut excluded = HashSet::new();
        let mut failed = 0;
        let mut failed_end = 0;
        let mut aggressive = false;
        let mut maximum_aggressive_end = 0;
        while i < self.alignments.len() {
            let alignment = &self.alignments[i];
            let id = *path.last().unwrap();
            if excluded.contains(&id) {
                i += 1;
                continue;
            }
            let reference = self.reads.get(&self.alignments[self.positions[&id]])?;
            // Most native planned pairs already have MAP bounds. Build this
            // visit's separate AVA index only if an uncached query needs it.
            let mut mapper = None;
            let mut next = self.best_successor(
                i,
                &reference,
                &mut mapper,
                &excluded,
                SuccessorMode {
                    reference_only: true,
                    allow_errors: aggressive,
                    minimum_exit: edges.last().map_or(0, |e| e.bounds.query_end),
                },
            )?;
            if next.is_none() {
                next = self.best_successor(
                    i,
                    &reference,
                    &mut mapper,
                    &excluded,
                    SuccessorMode {
                        reference_only: false,
                        allow_errors: aggressive,
                        minimum_exit: edges.last().map_or(0, |e| e.bounds.query_end),
                    },
                )?;
            }
            if let Some(next_index) = next {
                if self.alignments[next_index].contig_end > maximum_aggressive_end {
                    aggressive = false;
                }
                if self.guarded_overlaps {
                    let target = self.alignments[next_index].read_id;
                    edges.push(ReadEdge {
                        source: id,
                        target,
                        bounds: self.used[&(id, target)].clone(),
                    });
                }
                path.push(self.alignments[next_index].read_id);
            }
            let reached_end = next.is_some_and(|j| self.alignments[j].contig_end >= max_end);
            if next.is_none() || reached_end {
                let start = self.alignments[self.positions[&path[0]]].contig_start;
                let end = self.alignments[self.positions[path.last().unwrap()]].contig_end;
                if best.as_ref().is_none_or(|old| end > old.end) {
                    best = Some(ReadPath {
                        reads: path.clone(),
                        edges: edges.clone(),
                        start,
                        end,
                    });
                }
                // Native C++ reads an uninitialized null-mapping contigEnd
                // here after a failed successor. Rust checks only a present
                // successor's endpoint; no invented sentinel coordinate.
                if reached_end {
                    break;
                }
                excluded.insert(*path.last().unwrap());
                path.pop();
                edges.pop();
                if alignment.contig_end > failed_end {
                    failed = 0;
                    failed_end = alignment.contig_end;
                }
                if path.is_empty() {
                    break;
                }
                failed += 1;
                if failed > 10 {
                    if aggressive {
                        break;
                    }
                    let current = best.as_ref().unwrap();
                    if maximum_aggressive_end == current.end {
                        break;
                    }
                    aggressive = true;
                    maximum_aggressive_end = current.end;
                    failed = 0;
                    excluded.clear();
                    path = current.reads.clone();
                    edges = current.edges.clone();
                }
            }
            // Native readIndex_to_i stores u32, so its subtraction happens
            // before assignment to the size_t for-loop index. At zero,
            // (u32(0)-1)+size_t(1) becomes 2^32 and exits the loop; directly
            // assigning zero would explore additional alternative read paths.
            i = native_path_next_index(self.positions[path.last().unwrap()])?;
        }
        Ok(best)
    }
    fn all_paths(&mut self) -> Result<Vec<ReadPath>> {
        let mut paths = Vec::new();
        let max_end = self
            .alignments
            .iter()
            .map(|a| a.contig_end)
            .max()
            .unwrap_or(0);
        while let Some(path) = self.path(&paths, max_end)? {
            paths.push(path);
        }
        Ok(paths)
    }
    fn stitch(&mut self, path: &ReadPath, circular: bool) -> Result<Vec<u8>> {
        let first = &self.alignments[self.positions[&path.reads[0]]];
        let mut sequence = (*self.reads.get(first)?).clone();
        if self.guarded_overlaps {
            ensure!(
                path.edges.len().checked_add(1) == Some(path.reads.len()),
                "frozen read-path edge count differs"
            );
        }
        for (i, pair) in path.reads.windows(2).enumerate() {
            let alignment = if self.guarded_overlaps {
                let edge = &path.edges[i];
                ensure!(
                    edge.source == pair[0] && edge.target == pair[1],
                    "frozen read-path source IDs differ"
                );
                let bound = &edge.bounds;
                ensure!(
                    bound.target_length == self.alignments[self.positions[&pair[0]]].read_length
                        && bound.query_length
                            == self.alignments[self.positions[&pair[1]]].read_length,
                    "frozen edge source lengths differ"
                );
                ensure!(
                    i == 0 || bound.target_end >= path.edges[i - 1].bounds.query_end,
                    "frozen read path rewinds before its active entry"
                );
                bound
            } else {
                self.used
                    .get(&(pair[0], pair[1]))
                    .context("selected native read path lacks a nucleotide overlap")?
            };
            let overhang = alignment.target_length - alignment.target_end;
            if overhang > sequence.len() {
                self.stitch_count_wraps += 1;
            }
            // Source: substr(0, size_t_length-prevOverhang). A wrapped count
            // is clamped by substr, preserving all currently assembled DNA.
            sequence.truncate(native_stitch_length(sequence.len(), overhang));
            let query = self.reads.get(&self.alignments[self.positions[&pair[1]]])?;
            sequence.extend_from_slice(&query[alignment.query_end..]);
        }
        let last = &self.alignments[self.positions[path.reads.last().unwrap()]];
        let mut oversize_start = if first.reverse {
            first.read_length - first.read_end_bp
        } else {
            first.read_start_bp
        };
        let mut oversize_end = if last.reverse {
            last.read_start_bp
        } else {
            last.read_length - last.read_end_bp
        };
        if circular {
            oversize_start = oversize_start.saturating_sub(1000);
            oversize_end = oversize_end.saturating_sub(1000);
        }
        if oversize_start <= sequence.len() && oversize_end > sequence.len() - oversize_start {
            self.terminal_count_wraps += 1;
        }
        native_terminal_substr(&sequence, oversize_start, oversize_end).with_context(|| {
            format!(
                "native terminal substr: assembled_bases={}, left={}, right={}, circular={}, first_placement={first:?}, last_placement={last:?}, read_path={:?}",
                sequence.len(), oversize_start, oversize_end, circular, path.reads
            )
        })
    }
}

/// std::string::substr(pos,count) clamps count to the remaining string, but
/// throws if pos>size. Keep the source's unsigned size_t count expression,
/// including its defined wrap when the requested right clipping is too long.
fn native_terminal_substr(sequence: &[u8], left: usize, right: usize) -> Result<Vec<u8>> {
    ensure!(
        left <= sequence.len(),
        "native std::string::substr start {left} exceeds stitched length {} (source out_of_range)",
        sequence.len()
    );
    let count = sequence.len().wrapping_sub(left).wrapping_sub(right);
    let end = left + count.min(sequence.len() - left);
    Ok(sequence[left..end].to_vec())
}

fn native_stitch_length(length: usize, right: usize) -> usize {
    length.wrapping_sub(right).min(length)
}

fn native_path_next_index(index: usize) -> Result<usize> {
    let index = u32::try_from(index).context("native read-path alignment index exceeds u32")?;
    Ok(index.wrapping_sub(1) as usize + 1)
}

fn native_kmer_words(sequence: &[u8], k: usize) -> Vec<u64> {
    if sequence.len() < k {
        return Vec::new();
    }
    let mut result = Vec::with_capacity(sequence.len() - k + 1);
    let mut forward = 0u64;
    let mut reverse = 0u64;
    let mask = (1u64 << (2 * k)) - 1;
    let mut valid = 0;
    for (index, &base) in sequence.iter().enumerate() {
        let code = ((base >> 1) & 3) as u64;
        forward = ((forward << 2) | code) & mask;
        reverse = (reverse >> 2) | ((code ^ 2) << (2 * (k - 1)));
        if (base >> 3) & 1 != 0 {
            valid = 0;
        } else {
            valid += 1;
        }
        if index + 1 >= k {
            result.push(if valid >= k {
                forward.min(reverse)
            } else {
                u64::MAX
            });
        }
    }
    result
}
fn maximum_trimer_complexity(sequence: &[u8]) -> f32 {
    let words = native_kmer_words(sequence, 3);
    let mut maximum = 0f32;
    for start in (0..words.len()).step_by(32) {
        if words.len() - start < 64 {
            continue;
        }
        let mut counts = [0usize; 64];
        // Native invalid-word direct indexing is undefined. The sequence is
        // preserved; do not fabricate a low-complexity score for that window.
        if words[start..start + 64].contains(&u64::MAX) {
            continue;
        }
        for &word in &words[start..start + 64] {
            counts[word as usize] += 1;
        }
        let score = counts
            .iter()
            .map(|&n| n as f64 * (n as f64 - 1.0) / 2.0)
            .sum::<f64>()
            / 61.0;
        if score > maximum as f64 {
            maximum = score as f32;
        }
    }
    maximum
}
fn most_abundant_repeat(sequence: &[u8]) -> u32 {
    let words = native_kmer_words(sequence, 21);
    if words.is_empty() {
        return 0;
    }
    let mut counts = HashMap::new();
    for &word in &words {
        *counts.entry(word).or_insert(0u32) += 1;
    }
    let repeated = words.iter().filter(|&&word| counts[&word] > 1).count();
    let ratio = repeated as f64 / words.len() as f64;
    if ratio > 0.9 {
        u32::MAX
    } else if ratio > 0.4 {
        *counts.values().max().unwrap()
    } else {
        0
    }
}
fn self_overlap(sequence: &[u8], nanopore: bool) -> Result<usize> {
    let preset = if nanopore {
        Preset::MapOnt
    } else {
        Preset::MapHifi
    };
    let mut mapper = Aligner::builder(preset)
        .cigar(true)
        .from_seqs(vec![("target".into(), sequence.to_vec())])?;
    let options = mapper.options_mut();
    options.chaining.min_chain_score = 500;
    options.flags.insert(
        AlignFlags::ALL_CHAINS | AlignFlags::NO_DIAG | AlignFlags::NO_DUAL | AlignFlags::NO_LJOIN,
    );
    let mut maximum = 0;
    for alignment in mapper.map_seq("target", sequence).mappings {
        if alignment.strand == Strand::Reverse
            || alignment.query_start > 50
            || sequence.len() - alignment.target_end > 50
        {
            continue;
        }
        let length = alignment
            .query_end
            .max(sequence.len() - alignment.target_start);
        if length < sequence.len() {
            maximum = maximum.max(length);
        }
    }
    Ok(maximum)
}
struct CuratedSequence {
    sequence: Vec<u8>,
    retained_right_dna_endpoint: bool,
}

fn curate_sequence(
    mut sequence: Vec<u8>,
    coverage: f32,
    config: &BaseSpaceConfig,
) -> Result<Option<CuratedSequence>> {
    if sequence.len() < config.min_contig_length {
        return Ok(None);
    }
    if maximum_trimer_complexity(&sequence) > 8.0 && coverage < 6.0 && sequence.len() < 50_000 {
        return Ok(None);
    }
    let mut repetitive = false;
    let mut retained_right_dna_endpoint = true;
    let mut iterations = 0;
    loop {
        let repeat = most_abundant_repeat(&sequence);
        if repeat == u32::MAX && coverage < 10.0 {
            return Ok(None);
        }
        if repeat < 20 || sequence.len() < 1000 {
            break;
        }
        let remove = (sequence.len() as f64 * 0.1f64) as f32;
        let before = sequence.len();
        sequence.truncate((sequence.len() as f32 - remove) as usize);
        retained_right_dna_endpoint &= sequence.len() == before;
        repetitive = true;
        iterations += 1;
        if iterations > 1000 {
            break;
        }
    }
    if sequence.len() < config.min_contig_length {
        return Ok(None);
    }
    if repetitive {
        let length = self_overlap(&sequence, config.nanopore)?;
        // This alignment-backed closure normalization is distinct from the
        // arbitrary repeat-percentage truncation above. It cannot repair an
        // endpoint already lost to that truncation, but alone does not mark a
        // source closure as damaged.
        sequence.truncate(sequence.len() - length);
    }
    Ok(
        (sequence.len() >= config.min_contig_length).then_some(CuratedSequence {
            sequence,
            retained_right_dna_endpoint,
        }),
    )
}

fn partition_membership(
    lengths: &[usize],
    recruitments: &[ReadPlacement],
    pieces: &[BaseSpacePiece],
    threads: usize,
    density: f64,
) -> Vec<ReadPartition> {
    let mut coverage = vec![0u64; lengths.len()];
    for placement in recruitments {
        coverage[placement.contig_id] += (placement.contig_end - placement.contig_start) as u64;
    }
    let mut bins = vec![ReadPartition::default(); threads.max(1)];
    let mut memory = vec![0u64; bins.len()];
    let mut assignment = vec![0; lengths.len()];
    // ToBasespace stores the double division result in long double; the
    // recruitment mapper separately narrows that spacing to float.
    let spacing = 1.0f64 / (density as f32 as f64);
    for (target, &length) in lengths.iter().enumerate() {
        let mut selected = 0;
        for i in 1..memory.len() {
            if memory[i] < memory[selected] {
                selected = i;
            }
        }
        let mean = (coverage[target] as f64 / length.max(1) as f64) as f32;
        let depth = (mean as u32).max(1);
        let contig_length = (length as f64 * spacing) as u32;
        let bytes =
            (depth as f64 * (contig_length as f64 + contig_length as f64 / 4.0)).ceil() as u64;
        // The reference hardcodes four decimal GB, ignoring --max-memory.
        if memory[selected] > 0 && memory[selected] + bytes > 4_000_000_000 {
            selected = bins.len();
            bins.push(ReadPartition::default());
            memory.push(0);
        }
        memory[selected] += bytes;
        assignment[target] = selected;
        bins[selected].target_ids.push(target);
    }
    for placement in recruitments {
        bins[assignment[placement.contig_id]]
            .read_ids
            .push(placement.read_id);
    }
    for (id, piece) in pieces.iter().enumerate() {
        bins[assignment[piece.mapper_contig]].piece_ids.push(id);
    }
    bins.into_iter()
        .zip(memory)
        .filter_map(|(bin, bytes)| (bytes > 0).then_some(bin))
        .collect()
}

/// Recruit complete source reads, select native read paths, and stitch their
/// observed nucleotide overlaps. Raw source DNA is fetched by indexed reads;
/// the whole input read collection is never materialized. Cache eviction changes
/// only recomputation, not candidate membership or selection.
pub fn reconstruct(
    paths: &[MetaContig],
    store: &ReadStore,
    config: &BaseSpaceConfig,
    scratch: &Path,
) -> Result<BaseSpaceResult> {
    let tokens: Vec<_> = paths.iter().map(native_contig_tokens).collect();
    let views: Vec<_> = paths
        .iter()
        .enumerate()
        .map(|(id, path)| TargetView {
            tokens: &tokens[id],
            circular: path.circular,
            original_path: id,
            minimizer_start: 0,
            extend_left: path.extend_left,
            extend_right: path.extend_right,
        })
        .collect();
    reconstruct_impl(&views, store, config, scratch, false)
}

/// Active metaMDBG reconstruction from prepared graph spelling: original
/// successor/fallback geometry and original mutable used-alignment spelling.
pub fn reconstruct_prepared(
    paths: &[PreparedContig],
    store: &ReadStore,
    config: &BaseSpaceConfig,
    scratch: &Path,
) -> Result<BaseSpaceResult> {
    reconstruct_impl(&prepared_views(paths), store, config, scratch, false)
}

/// Historical diagnostic variant with immutable selected edges and no-rewind
/// rejection. It is not the native production reconstruction policy. No
/// nucleotide identity or paired-edit cutoff is imposed by either variant.
pub fn reconstruct_prepared_guarded(
    paths: &[PreparedContig],
    store: &ReadStore,
    config: &BaseSpaceConfig,
    scratch: &Path,
) -> Result<BaseSpaceResult> {
    reconstruct_impl(&prepared_views(paths), store, config, scratch, true)
}

fn native_circular_read_path(target: &TargetView<'_>, read_path_count: usize) -> bool {
    target.circular && read_path_count == 1
}

fn complete_circular_read_path(
    target: &TargetView<'_>,
    read_path_count: usize,
    path: &ReadPath,
) -> bool {
    // ReadPlacement.contig_end is the final paired minimizer index, so
    // ReadPath.end is inclusive. Target coordinates are local even when the
    // prepared source cycle was shifted by earlier overlap cleanup.
    target.circular
        && read_path_count == 1
        && !target.tokens.is_empty()
        && path.start == 0
        && path.end.checked_add(1) == Some(target.tokens.len())
}

fn prepare_reconstruction_impl(
    paths: &[TargetView<'_>],
    store: &ReadStore,
    config: &BaseSpaceConfig,
) -> Result<ReconstructionPlan> {
    let (recruitments, index_partitions) = recruit_impl(paths, store, config)?;
    let target_lengths = paths.iter().map(|path| path.tokens.len()).collect();
    Ok(reconstruction_plan(
        target_lengths,
        recruitments,
        index_partitions,
        rayon::current_num_threads(),
        config.density,
    ))
}

fn reconstruction_plan(
    target_lengths: Vec<usize>,
    recruitments: Vec<ReadPlacement>,
    index_partitions: usize,
    threads: usize,
    density: f64,
) -> ReconstructionPlan {
    let partitions = partition_membership(&target_lengths, &recruitments, &[], threads, density);
    let mut placement_offsets = vec![0usize; target_lengths.len() + 1];
    for placement in &recruitments {
        placement_offsets[placement.contig_id + 1] += 1;
    }
    for target in 0..target_lengths.len() {
        placement_offsets[target + 1] += placement_offsets[target];
    }
    let mut placement_indices = vec![0; recruitments.len()];
    let mut positions = placement_offsets[..target_lengths.len()].to_vec();
    for (index, placement) in recruitments.iter().enumerate() {
        placement_indices[positions[placement.contig_id]] = index;
        positions[placement.contig_id] += 1;
    }
    let mut target_partitions = vec![usize::MAX; target_lengths.len()];
    for (bin, partition) in partitions.iter().enumerate() {
        for &target in &partition.target_ids {
            target_partitions[target] = bin;
        }
    }
    ReconstructionPlan {
        recruitments,
        partitions,
        index_partitions,
        target_lengths,
        placement_offsets,
        placement_indices,
        target_partitions,
    }
}

/// Compute native recruitment and read-bin membership before nucleotide work.
/// This creates metadata only; it does not clone target DNA or decode all reads.
pub fn prepare_reconstruction(
    paths: &[PreparedContig],
    store: &ReadStore,
    config: &BaseSpaceConfig,
) -> Result<ReconstructionPlan> {
    prepare_reconstruction_impl(&prepared_views(paths), store, config)
}

/// Reconstruct one complete native read bin. The returned single partition has
/// local piece IDs and retains every original bin donor, even when its assigned
/// target emits no piece. It can be passed directly to the two-pass polisher.
/// The caller may scope ReadStore::with_partition_cache around both operations.
pub fn reconstruct_prepared_partition(
    paths: &[PreparedContig],
    plan: &ReconstructionPlan,
    partition_id: usize,
    store: &ReadStore,
    config: &BaseSpaceConfig,
    scratch: &Path,
) -> Result<BaseSpaceResult> {
    ensure!(
        paths.len() == plan.target_lengths.len(),
        "reconstruction plan target count changed"
    );
    reconstruct_partition_impl(
        plan,
        partition_id,
        |id| {
            let path = &paths[id];
            TargetView {
                tokens: &path.tokens,
                circular: path.circular,
                original_path: path.original_path,
                minimizer_start: path.minimizer_start,
                extend_left: path.extend_left,
                extend_right: path.extend_right,
            }
        },
        store,
        config,
        scratch,
        false,
    )
}

fn reconstruct_partition_impl<'a>(
    plan: &ReconstructionPlan,
    partition_id: usize,
    target_view: impl Fn(usize) -> TargetView<'a> + Sync,
    store: &ReadStore,
    config: &BaseSpaceConfig,
    scratch: &Path,
    guarded_overlaps: bool,
) -> Result<BaseSpaceResult> {
    std::fs::create_dir_all(scratch)?;
    let partition = plan
        .partitions
        .get(partition_id)
        .context("native read-bin index outside plan")?;
    let worker_budget =
        (config.memory_gb * (1usize << 30) / rayon::current_num_threads().max(1) / 8).max(1 << 20);
    let reconstructed: Vec<_> = partition.target_ids
        .par_iter()
        .map(|&id| -> Result<_> {
            let path_value = target_view(id);
            let path = &path_value;
            ensure!(path.tokens.len() == plan.target_lengths[id], "reconstruction plan target length changed");
            let mut placements: Vec<_> = plan.placement_indices(id).iter()
                .map(|&i| plan.recruitments[i].clone()).collect();
            placements.sort_by_key(|a| (a.contig_start, a.contig_end, a.read_id));
            let target_length = path.tokens.len();
            let coverage = placements
                .iter()
                .map(|a| (a.contig_end - a.contig_start) as u64)
                .sum::<u64>() as f64
                / target_length.max(1) as f64;
            let coverage = coverage as f32;
            let mut stats = BaseSpaceStats::default();
            let mut pieces = Vec::new();
            if coverage <= 1.0 || placements.is_empty() {
                return Ok((pieces, stats));
            }
            let mut builder = if guarded_overlaps {
                PathBuilder::new_guarded(&placements, store, worker_budget, config.nanopore, coverage)
            }else{
                PathBuilder::new(&placements, store, worker_budget, config.nanopore, coverage)
            };
            builder.prepare_native_cache()
                .with_context(||format!("native planned MAP overlaps for contig {id}"))?;
            let read_paths = builder
                .all_paths()
                .with_context(|| format!("native whole-read path for contig {id}"))?;
            stats.read_paths = read_paths.len();
            stats.split_contigs = usize::from(read_paths.len() > 1);
            for (part, read_path) in read_paths.iter().enumerate() {
                let circular = if guarded_overlaps {
                    complete_circular_read_path(path, read_paths.len(), read_path)
                } else {
                    native_circular_read_path(path, read_paths.len())
                };
                let sequence = builder.stitch(read_path, circular).with_context(||format!(
                    "native stitching mapper_target={id}, original_path={}, part={part}, target_tokens={}, minimizer_interval={}..{}, read_path={:?}",
                    path.original_path,path.tokens.len(),read_path.start,read_path.end+1,read_path.reads))?;
                let Some(curated) = curate_sequence(sequence, coverage, config)? else {
                    stats.low_complexity_discarded += 1;
                    continue;
                };
                let retained_left_dna_endpoint = read_path.start == 0;
                let retained_right_dna_endpoint = read_path.end.checked_add(1)
                    == Some(target_length)
                    && curated.retained_right_dna_endpoint;
                let circular = circular && (!guarded_overlaps || retained_right_dna_endpoint);
                stats.unverified_circular_pieces += usize::from(path.circular && !circular);
                pieces.push(BaseSpacePiece {
                    contig: ContigRecord {
                        id: format!("contig{:06}_part{}", id + 1, part + 1),
                        sequence: curated.sequence,
                        coverage: coverage as f64,
                        circular,
                    },
                    original_path: path.original_path,
                    mapper_contig: id,
                    minimizer_start: path.minimizer_start + read_path.start,
                    minimizer_end: path.minimizer_start + read_path.end + 1,
                    retained_left_dna_endpoint,
                    retained_right_dna_endpoint,
                    extend_left: path.extend_left && read_path.start == 0,
                    extend_right: path.extend_right && read_path.end + 1 >= target_length,
                    read_path: read_path.reads.clone(),
                });
            }
            stats.overlap_alignments = builder.alignment_count;
            stats.erroneous_reads = builder.error_count;
            stats.native_stitch_count_wraps=builder.stitch_count_wraps;
            stats.native_terminal_count_wraps=builder.terminal_count_wraps;
            stats.guarded_rewind_rejections=builder.rewind_rejections;
            stats.guarded_hifi_overlap_rejections=builder.hifi_overlap_rejections;
            Ok((pieces, stats))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut result = BaseSpaceResult {
        stats: BaseSpaceStats {
            input_contigs: partition.target_ids.len(),
            recruited_reads: partition.read_ids.len(),
            read_partitions: 1,
            ..BaseSpaceStats::default()
        },
        ..BaseSpaceResult::default()
    };
    for (pieces, mut stats) in reconstructed {
        stats.unreconstructed_contigs = usize::from(pieces.is_empty());
        stats.output_contigs = pieces.len();
        stats.output_bases = pieces.iter().map(|p| p.contig.sequence.len()).sum();
        result.stats.add_reconstruction(&stats);
        result.pieces.extend(pieces);
    }
    // Clone only this bin's compact placement metadata for the polisher's
    // orientation table; failed targets remain part of its donor cohort.
    result.recruitments = partition
        .target_ids
        .iter()
        .flat_map(|&target| plan.placement_indices(target))
        .map(|&index| plan.recruitments[index].clone())
        .collect();
    result.recruitments.sort_unstable_by_key(|p| p.read_id);
    result.partitions.push(ReadPartition {
        target_ids: partition.target_ids.clone(),
        read_ids: partition.read_ids.clone(),
        piece_ids: (0..result.pieces.len()).collect(),
    });
    if result.stats.unverified_circular_pieces > 0 {
        log::debug!(
            "Reconstructed {} partial or split graph-circle pieces as linear",
            result.stats.unverified_circular_pieces
        );
    }
    Ok(result)
}

fn reconstruct_impl(
    paths: &[TargetView<'_>],
    store: &ReadStore,
    config: &BaseSpaceConfig,
    scratch: &Path,
    guarded_overlaps: bool,
) -> Result<BaseSpaceResult> {
    let plan = prepare_reconstruction_impl(paths, store, config)?;
    let mut result = BaseSpaceResult {
        stats: plan.stats(),
        ..BaseSpaceResult::default()
    };
    for partition_id in 0..plan.partitions.len() {
        let part = reconstruct_partition_impl(
            &plan,
            partition_id,
            |id| paths[id],
            store,
            config,
            scratch,
            guarded_overlaps,
        )?;
        result.stats.add_reconstruction(&part.stats);
        result.pieces.extend(part.pieces);
    }
    restore_global_piece_order(&mut result.pieces);
    let mut partitions = plan.partitions;
    for (id, piece) in result.pieces.iter().enumerate() {
        let bin = plan.target_partitions[piece.mapper_contig];
        ensure!(
            bin != usize::MAX,
            "reconstructed target has no native read bin"
        );
        partitions[bin].piece_ids.push(id);
    }
    result.partitions = partitions;
    result.recruitments = plan.recruitments;
    Ok(result)
}
