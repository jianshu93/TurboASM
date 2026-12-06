//! TurboANI-derived ANI core; MIT attribution is retained in LICENSE.
use std::cmp::Ordering;
use std::collections::HashMap;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use indicatif::ProgressBar;
use needletail::{Sequence, parse_fastx_file};
use rayon::prelude::*;

use crate::ani::candidate_window::{PackedMinimizerHit, do_l1_mapping};
use crate::ani::compute_identity::{
    DistanceEstimate, DistanceModel, DistanceTableCache, compute_ani_results,
    compute_ani_results_with_mappings, recommended_mashmap3_sketch_size_with_model,
    recommended_window_size_with_model,
};
use crate::ani::simd_minimizer::{
    Minimizer, MinimizerMode, MinmerInterval, QuerySeed, TabulationHasher, TabulationMode,
    deterministic_tabulation_hasher, scalar_sequence_minmer_intervals, sequence_minimizers,
    simd_compatible_window_size, splitmix64_permute,
};
use crate::ani::sliding_mapper::{L2Scratch, MappingResult, do_l2_mapping};

pub(crate) type HashValue = u64;
pub(crate) type SeqId = usize;
pub(crate) type Offset = usize;

pub const DEFAULT_CHAIN_MAX_PREDECESSORS: usize = 96;
pub const DEFAULT_CHAIN_MAX_GAP: usize = 5000;
pub const DEFAULT_CHAIN_DIAG_TOLERANCE: usize = 1200;

pub struct AniConfig {
    pub kmer_size: usize,
    pub fragment_len: usize,
    pub min_identity: f64,
    pub min_fraction: f64,
    pub p_value: f64,
    pub reference_size: u64,
    pub window_size: Option<usize>,
    pub ignore_top_percent: f64,
    pub tab_hash_seed: u64,
    pub tabulation_mode: TabulationMode,
    pub distance_model: DistanceModel,
    pub minimizer_mode: MinimizerMode,
    pub chain: bool,
    pub diag_cluster_bin: usize,
    pub diag_cluster_band: usize,
    pub chain_max_predecessors: usize,
    pub chain_max_gap: usize,
    pub chain_diag_tolerance: usize,
    pub show_progress: bool,
}

impl Default for AniConfig {
    fn default() -> Self {
        Self {
            kmer_size: 16,
            fragment_len: 3000,
            min_identity: 80.0,
            min_fraction: 0.2,
            p_value: 1e-3,
            reference_size: 5_000_000,
            window_size: None,
            ignore_top_percent: 0.0,
            tab_hash_seed: 42,
            tabulation_mode: TabulationMode::Twisted,
            distance_model: DistanceModel::Poisson,
            minimizer_mode: MinimizerMode::Simd,
            chain: false,
            diag_cluster_bin: 1000,
            diag_cluster_band: 500,
            chain_max_predecessors: DEFAULT_CHAIN_MAX_PREDECESSORS,
            chain_max_gap: DEFAULT_CHAIN_MAX_GAP,
            chain_diag_tolerance: DEFAULT_CHAIN_DIAG_TOLERANCE,
            show_progress: false,
        }
    }
}

impl AniConfig {
    pub fn resolved_window_size(&self) -> usize {
        let window_size = self.window_size.unwrap_or_else(|| {
            recommended_window_size_with_model(
                self.p_value,
                self.kmer_size,
                4,
                self.min_identity,
                self.fragment_len,
                self.reference_size,
                self.distance_model,
            )
        });
        match self.minimizer_mode {
            MinimizerMode::Simd => simd_compatible_window_size(self.kmer_size, window_size),
            MinimizerMode::Scalar | MinimizerMode::ScalarMinmer => window_size,
        }
    }

    pub(crate) fn resolved_minmer_sketch_size(&self) -> usize {
        let kmer_count = self
            .fragment_len
            .saturating_sub(self.kmer_size)
            .saturating_add(1)
            .max(1);
        recommended_mashmap3_sketch_size_with_model(
            self.p_value,
            self.kmer_size,
            4,
            self.min_identity,
            self.fragment_len,
            self.reference_size,
            self.distance_model,
        )
        .clamp(1, kmer_count)
    }

    pub(crate) fn validate(&self) -> Result<()> {
        anyhow::ensure!(self.kmer_size > 0, "k-mer size must be positive");
        anyhow::ensure!(
            self.kmer_size <= 32,
            "k-mer size must be <= 32 for u64 k-mer values"
        );
        anyhow::ensure!(
            self.fragment_len > self.kmer_size,
            "fragment length must exceed k-mer size"
        );
        anyhow::ensure!(
            (0.0..=100.0).contains(&self.min_identity),
            "minimum identity must be in [0, 100]"
        );
        anyhow::ensure!(
            (0.0..=1.0).contains(&self.min_fraction),
            "minimum fraction must be in [0, 1]"
        );
        anyhow::ensure!(
            (0.0..=100.0).contains(&self.ignore_top_percent),
            "ignoreTopPercent must be in [0, 100]"
        );
        anyhow::ensure!(self.diag_cluster_bin > 0, "diagBin must be positive");
        anyhow::ensure!(self.diag_cluster_band > 0, "diagBand must be positive");
        anyhow::ensure!(
            self.chain_max_predecessors > 0,
            "chainMaxPredecessors must be positive"
        );
        anyhow::ensure!(self.chain_max_gap > 0, "chainMaxGap must be positive");
        anyhow::ensure!(
            self.chain_diag_tolerance > 0,
            "chainDiagTolerance must be positive"
        );
        let w = self.resolved_window_size();
        anyhow::ensure!(w > 0, "minimizer window size must be positive");
        anyhow::ensure!(
            self.fragment_len >= self.kmer_size + w - 1,
            "fragment length must be at least k + w - 1"
        );
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct AniResult {
    pub query: PathBuf,
    pub reference: PathBuf,
    pub ani: f64,
    pub mapped_fragments: usize,
    pub total_query_fragments: usize,
}

/// One fragment hit retained by the same reciprocal-bin filtering used for ANI.
///
/// Coordinates are half-open. Query coordinates are global across FASTA records;
/// reference coordinates are local to `reference_seq_id` in the reference index.
/// Reference sequence IDs are zero-based across all supplied reference paths.
/// These are quasi-mapping boxes, not base-alignment or CIGAR coordinates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AniFragmentMapping {
    pub query_start: usize,
    pub query_end: usize,
    pub reference_seq_id: usize,
    pub reference_start: usize,
    pub reference_end: usize,
    /// Always `None`: the existing mapper does not retain strand information.
    pub reverse_complement: Option<bool>,
}

/// Legacy ANI summary together with coverage from its retained fragment hits.
#[derive(Debug, Clone)]
pub struct AniMappingResult {
    pub summary: AniResult,
    /// Complete input length, including short records and unmapped trailing bases.
    pub query_length: usize,
    pub reference_length: usize,
    /// Union of retained query-fragment intervals, in bases.
    pub mapped_query_bases: usize,
    /// Union of retained reference-hit intervals within each contig, summed.
    pub mapped_reference_bases: usize,
    pub mappings: Vec<AniFragmentMapping>,
}

#[derive(Debug, Clone)]
pub struct RunOutput {
    pub results: Vec<AniResult>,
    pub timing: TimingReport,
}

#[derive(Debug, Clone, Default)]
pub struct TimingReport {
    pub total_wall_ns: u128,
    pub reference: ReferenceTiming,
    pub queries: Vec<QueryTiming>,
    pub aggregate: MappingCounters,
}

#[derive(Debug, Clone, Default)]
pub struct ReferenceTiming {
    pub total_wall_ns: u128,
    pub read_wall_ns: u128,
    pub assemble_wall_ns: u128,
    pub sort_wall_ns: u128,
    pub lookup_wall_ns: u128,
    pub genomes: usize,
    pub contigs: usize,
    pub minimizers: usize,
    pub lookup_keys: usize,
    pub freq_threshold: usize,
}

#[derive(Debug, Clone)]
pub struct QueryTiming {
    pub path: PathBuf,
    pub genome_len: usize,
    pub fragments: usize,
    pub mappings: usize,
    pub results: usize,
    pub total_wall_ns: u128,
    pub read_wall_ns: u128,
    pub map_wall_ns: u128,
    pub ani_wall_ns: u128,
    pub counters: MappingCounters,
}

#[derive(Debug, Clone, Default)]
pub struct MappingCounters {
    pub fragments: u64,
    pub query_minimizers: u64,
    pub seed_hits: u64,
    pub l1_candidates: u64,
    pub l2_candidates: u64,
    pub l2_windows: u64,
    pub l2_ref_sketches: u64,
    pub mappings: u64,
    pub query_minimizer_ns: u128,
    pub query_sketch_ns: u128,
    pub l1_ns: u128,
    pub l2_ns: u128,
    pub l2_ref_hash_ns: u128,
    pub l2_ref_sketch_ns: u128,
    pub l2_distance_ns: u128,
    pub max_l1_candidates_per_fragment: u64,
    pub max_l2_coord_count: u64,
    pub max_l2_ref_minimizers: u64,
    pub max_l2_windows_per_candidate: u64,
    pub l2_coord_le_512: u64,
    pub l2_coord_le_2048: u64,
    pub l2_coord_le_8192: u64,
    pub l2_coord_gt_8192: u64,
}

impl MappingCounters {
    fn add(&mut self, other: &Self) {
        self.fragments += other.fragments;
        self.query_minimizers += other.query_minimizers;
        self.seed_hits += other.seed_hits;
        self.l1_candidates += other.l1_candidates;
        self.l2_candidates += other.l2_candidates;
        self.l2_windows += other.l2_windows;
        self.l2_ref_sketches += other.l2_ref_sketches;
        self.mappings += other.mappings;
        self.query_minimizer_ns += other.query_minimizer_ns;
        self.query_sketch_ns += other.query_sketch_ns;
        self.l1_ns += other.l1_ns;
        self.l2_ns += other.l2_ns;
        self.l2_ref_hash_ns += other.l2_ref_hash_ns;
        self.l2_ref_sketch_ns += other.l2_ref_sketch_ns;
        self.l2_distance_ns += other.l2_distance_ns;
        self.max_l1_candidates_per_fragment = self
            .max_l1_candidates_per_fragment
            .max(other.max_l1_candidates_per_fragment);
        self.max_l2_coord_count = self.max_l2_coord_count.max(other.max_l2_coord_count);
        self.max_l2_ref_minimizers = self.max_l2_ref_minimizers.max(other.max_l2_ref_minimizers);
        self.max_l2_windows_per_candidate = self
            .max_l2_windows_per_candidate
            .max(other.max_l2_windows_per_candidate);
        self.l2_coord_le_512 += other.l2_coord_le_512;
        self.l2_coord_le_2048 += other.l2_coord_le_2048;
        self.l2_coord_le_8192 += other.l2_coord_le_8192;
        self.l2_coord_gt_8192 += other.l2_coord_gt_8192;
    }
}

const EMPTY_LOOKUP_SLOT: u32 = u32::MAX;

#[derive(Debug, Clone)]
pub(crate) struct ContigInfo {
    pub(crate) len: usize,
    pub(crate) genome_id: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]

struct LookupRange {
    hash: HashValue,
    start: u32,
    len: u32,
}

#[derive(Debug)]
pub(crate) struct CompactLookupIndex {
    ranges: Vec<LookupRange>,
    hits: Vec<PackedMinimizerHit>,
    range_slots: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PackedMinmerInterval {
    pub(crate) seq_id: u32,
    pub(crate) start: u32,
    pub(crate) end: u32,
}

impl PackedMinmerInterval {
    pub(crate) fn new(seq_id: SeqId, start: Offset, end: Offset) -> Result<Self> {
        Ok(Self {
            seq_id: u32_checked(seq_id, "reference contig id")?,
            start: u32_checked(start, "reference minmer interval start")?,
            end: u32_checked(end, "reference minmer interval end")?,
        })
    }

    pub(crate) fn seq_id(self) -> SeqId {
        self.seq_id as usize
    }

    pub(crate) fn start(self) -> Offset {
        self.start as usize
    }

    pub(crate) fn end(self) -> Offset {
        self.end as usize
    }
}

#[derive(Debug)]
pub(crate) struct MinmerIntervalLookup {
    map: HashMap<HashValue, Vec<PackedMinmerInterval>>,
}

impl MinmerIntervalLookup {
    fn from_intervals(intervals: &[MinmerInterval]) -> Result<Self> {
        let mut map: HashMap<HashValue, Vec<PackedMinmerInterval>> = HashMap::new();
        for interval in intervals {
            map.entry(interval.hash)
                .or_default()
                .push(PackedMinmerInterval::new(
                    interval.seq_id,
                    interval.start,
                    interval.end,
                )?);
        }
        Ok(Self { map })
    }

    pub(crate) fn get(&self, hash: HashValue) -> Option<&[PackedMinmerInterval]> {
        self.map.get(&hash).map(Vec::as_slice)
    }

    fn len(&self) -> usize {
        self.map.len()
    }

    fn frequency_threshold(&self, ignore_top_percent: f64) -> usize {
        if ignore_top_percent <= 0.0 || self.map.is_empty() {
            return usize::MAX;
        }

        let mut counts = self.map.values().map(Vec::len).collect::<Vec<_>>();
        counts.sort_unstable_by(|a, b| b.cmp(a));
        let to_ignore = ((counts.len() as f64) * ignore_top_percent / 100.0).floor() as usize;
        if to_ignore == 0 {
            usize::MAX
        } else {
            counts[to_ignore.saturating_sub(1)]
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct GenomeInfo {
    pub(crate) path: PathBuf,
    pub(crate) length: usize,
}

#[derive(Debug)]
struct ReferenceGenomeBuild {
    genome_id: usize,
    genome: GenomeInfo,
    contigs: Vec<ReferenceContigBuild>,
}

#[derive(Debug)]
struct ReferenceContigBuild {
    len: usize,
    minimizers: Vec<Minimizer>,
    minmer_intervals: Vec<MinmerInterval>,
}

#[derive(Debug)]
pub(crate) struct ReferenceIndex {
    pub(crate) genomes: Vec<GenomeInfo>,
    pub(crate) contigs: Vec<ContigInfo>,
    pub(crate) minimizers: Vec<Minimizer>,
    pub(crate) contig_ranges: Vec<std::ops::Range<usize>>,
    pub(crate) lookup: CompactLookupIndex,
    pub(crate) minmer_intervals: Vec<MinmerInterval>,
    pub(crate) contig_minmer_ranges: Vec<std::ops::Range<usize>>,
    pub(crate) minmer_lookup: Option<MinmerIntervalLookup>,
    pub(crate) freq_threshold: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct QueryFragment {
    pub(crate) seq_id: usize,
    pub(crate) global_start: usize,
    pub(crate) seq: Vec<u8>,
}

#[derive(Debug, Clone)]
pub(crate) struct QueryFileData {
    pub(crate) path: PathBuf,
    pub(crate) genome_len: usize,
    pub(crate) fragments: Vec<QueryFragment>,
}

pub(crate) struct QuerySketch {
    pub(crate) fragment_id: usize,
    pub(crate) len: usize,
    pub(crate) unique_hashes: Vec<HashValue>,
    pub(crate) hash_prefix: [u32; 257],
    pub(crate) unique_seeds: Vec<QuerySeed>,
    pub(crate) distance_table: Arc<[DistanceEstimate]>,
}

fn build_hash_prefix(hashes: &[HashValue]) -> [u32; 257] {
    let mut prefix = [0u32; 257];
    for &hash in hashes {
        prefix[((hash >> 56) as usize) + 1] += 1;
    }
    for index in 1..prefix.len() {
        prefix[index] += prefix[index - 1];
    }
    prefix
}

impl CompactLookupIndex {
    fn from_hash_sorted_minimizers(minimizers: &[Minimizer]) -> Result<Self> {
        let mut ranges = Vec::new();
        let mut hits = Vec::with_capacity(minimizers.len());

        let mut group_start = 0usize;
        while group_start < minimizers.len() {
            let hash = minimizers[group_start].hash;
            let range_start = hits.len();
            let mut group_end = group_start + 1;
            while group_end < minimizers.len() && minimizers[group_end].hash == hash {
                group_end += 1;
            }

            for minimizer in &minimizers[group_start..group_end] {
                hits.push(PackedMinimizerHit::new(minimizer.seq_id, minimizer.wpos)?);
            }

            ranges.push(LookupRange {
                hash,
                start: u32_checked(range_start, "lookup hit range start")?,
                len: u32_checked(group_end - group_start, "lookup hit range length")?,
            });
            group_start = group_end;
        }

        let range_slots = Self::build_range_slots(&ranges)?;
        Ok(Self {
            ranges,
            hits,
            range_slots,
        })
    }

    fn len(&self) -> usize {
        self.ranges.len()
    }

    pub(crate) fn get(&self, hash: HashValue) -> Option<&[PackedMinimizerHit]> {
        if self.range_slots.is_empty() {
            return None;
        }

        let mask = self.range_slots.len() - 1;
        let mut slot = lookup_slot(hash, mask);
        loop {
            let range_idx = self.range_slots[slot];
            if range_idx == EMPTY_LOOKUP_SLOT {
                return None;
            }

            let range = self.ranges[range_idx as usize];
            if range.hash == hash {
                let start = range.start as usize;
                let end = start + range.len as usize;
                return Some(&self.hits[start..end]);
            }
            slot = (slot + 1) & mask;
        }
    }

    fn frequency_threshold(&self, ignore_top_percent: f64) -> usize {
        if ignore_top_percent <= 0.0 || self.ranges.is_empty() {
            return usize::MAX;
        }

        let mut counts = self
            .ranges
            .iter()
            .map(|range| range.len as usize)
            .collect::<Vec<_>>();
        counts.sort_unstable_by(|a, b| b.cmp(a));
        let to_ignore = ((counts.len() as f64) * ignore_top_percent / 100.0).floor() as usize;
        if to_ignore == 0 {
            usize::MAX
        } else {
            counts[to_ignore.saturating_sub(1)]
        }
    }

    fn build_range_slots(ranges: &[LookupRange]) -> Result<Vec<u32>> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        anyhow::ensure!(
            ranges.len() < EMPTY_LOOKUP_SLOT as usize,
            "too many unique minimizer hashes for compact lookup index"
        );

        let min_slots = ((ranges.len() * 10).div_ceil(7)).max(1);
        let slot_count = min_slots.next_power_of_two();
        let mut slots = vec![EMPTY_LOOKUP_SLOT; slot_count];
        let mask = slot_count - 1;

        for (range_idx, range) in ranges.iter().enumerate() {
            let mut slot = lookup_slot(range.hash, mask);
            loop {
                if slots[slot] == EMPTY_LOOKUP_SLOT {
                    slots[slot] = range_idx as u32;
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }

        Ok(slots)
    }
}

pub fn compare_paths(
    query_paths: &[PathBuf],
    ref_paths: &[PathBuf],
    config: &AniConfig,
) -> Result<Vec<AniResult>> {
    Ok(compare_paths_with_timing(query_paths, ref_paths, config)?.results)
}

/// Compare genomes and expose the filtered fragment evidence behind each ANI.
///
/// Results and their legacy summaries have exactly the same ordering and ANI
/// estimator as `compare_paths`. Full query fragments are mapped; discarded
/// trailing remainders and short records remain in `query_length`, but are not
/// marked covered. Coverage is quasi-mapping span coverage, not a base alignment.
pub fn compare_paths_with_mappings(
    query_paths: &[PathBuf],
    ref_paths: &[PathBuf],
    config: &AniConfig,
) -> Result<Vec<AniMappingResult>> {
    Ok(compare_paths_with_timing_inner_capture(
        query_paths,
        ref_paths,
        config,
        PairSelection::All,
        0,
        None,
        true,
    )?
    .1)
}

pub fn compare_paths_with_timing(
    query_paths: &[PathBuf],
    ref_paths: &[PathBuf],
    config: &AniConfig,
) -> Result<RunOutput> {
    compare_paths_with_timing_inner(query_paths, ref_paths, config, PairSelection::All, 0, None)
}

pub fn compare_paths_upper_triangle_with_timing(
    query_paths: &[PathBuf],
    ref_paths: &[PathBuf],
    config: &AniConfig,
) -> Result<RunOutput> {
    validate_upper_triangle_paths(query_paths, ref_paths)?;
    compare_paths_with_timing_inner(
        query_paths,
        ref_paths,
        config,
        PairSelection::UpperTriangle,
        0,
        None,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PairSelection {
    All,
    UpperTriangle,
}

impl PairSelection {
    fn allowed_reference_genomes(
        self,
        query_idx: usize,
        ref_count: usize,
        ref_offset: usize,
    ) -> std::ops::Range<usize> {
        match self {
            Self::All => 0..ref_count,
            Self::UpperTriangle => {
                let first_global_ref = query_idx.saturating_add(1);
                let first_local_ref = first_global_ref.saturating_sub(ref_offset).min(ref_count);
                first_local_ref..ref_count
            }
        }
    }

    fn pair_count(self, query_count: usize, ref_count: usize, ref_offset: usize) -> u64 {
        (0..query_count).fold(0u64, |total, query_idx| {
            total.saturating_add(usize_to_u64_saturating(
                self.allowed_reference_genomes(query_idx, ref_count, ref_offset)
                    .len(),
            ))
        })
    }
}

fn validate_upper_triangle_paths(query_paths: &[PathBuf], ref_paths: &[PathBuf]) -> Result<()> {
    anyhow::ensure!(
        query_paths.len() == ref_paths.len(),
        "--triangle requires query and reference lists with the same number of genomes"
    );
    anyhow::ensure!(
        query_paths == ref_paths,
        "--triangle requires identical query and reference lists in the same order"
    );
    Ok(())
}

fn compare_paths_with_timing_inner(
    query_paths: &[PathBuf],
    ref_paths: &[PathBuf],
    config: &AniConfig,
    pair_selection: PairSelection,
    ref_offset: usize,
    shared_pair_progress: Option<&ProgressBar>,
) -> Result<RunOutput> {
    Ok(compare_paths_with_timing_inner_capture(
        query_paths,
        ref_paths,
        config,
        pair_selection,
        ref_offset,
        shared_pair_progress,
        false,
    )?
    .0)
}

fn compare_paths_with_timing_inner_capture(
    query_paths: &[PathBuf],
    ref_paths: &[PathBuf],
    config: &AniConfig,
    pair_selection: PairSelection,
    ref_offset: usize,
    shared_pair_progress: Option<&ProgressBar>,
    capture_mappings: bool,
) -> Result<(RunOutput, Vec<AniMappingResult>)> {
    config.validate()?;
    let total_start = Instant::now();
    let window_size = config.resolved_window_size();
    let tab_hasher = deterministic_tabulation_hasher(config.tab_hash_seed, config.tabulation_mode);
    let reference_progress = progress_bar(
        config.show_progress,
        usize_to_u64_saturating(ref_paths.len()),
        format!("building reference index for {} genomes", ref_paths.len()),
    );
    let (reference, reference_timing) = ReferenceIndex::build(
        ref_paths,
        config,
        window_size,
        &tab_hasher,
        &reference_progress,
    )?;
    finish_progress(
        &reference_progress,
        format!("indexed {} reference genomes", ref_paths.len()),
    );
    let distance_cache =
        DistanceTableCache::new(config.kmer_size, config.fragment_len, config.distance_model);

    let pair_total = pair_selection.pair_count(query_paths.len(), ref_paths.len(), ref_offset);
    let pair_progress = shared_pair_progress.cloned().unwrap_or_else(|| {
        progress_bar(
            config.show_progress,
            pair_total,
            format!(
                "mapping {} query genomes against {} reference genomes",
                query_paths.len(),
                ref_paths.len()
            ),
        )
    });
    let per_query = query_paths
        .par_iter()
        .enumerate()
        .map(|(query_idx, path)| {
            let allowed_genomes =
                pair_selection.allowed_reference_genomes(query_idx, ref_paths.len(), ref_offset);
            let pair_step = usize_to_u64_saturating(allowed_genomes.len());
            let result = (|| {
                let query_total_start = Instant::now();
                let read_start = Instant::now();
                let query = read_query_file(path, config)?;
                let read_wall_ns = read_start.elapsed().as_nanos();

                let map_start = Instant::now();
                let (mappings, counters) = map_query_file_for_genomes(
                    &query,
                    &reference,
                    config,
                    window_size,
                    &tab_hasher,
                    &distance_cache,
                    allowed_genomes,
                )?;
                let map_wall_ns = map_start.elapsed().as_nanos();

                let ani_start = Instant::now();
                let mapping_count = mappings.len();
                let (results, evidence) = if capture_mappings {
                    compute_ani_results_with_mappings(&query, &reference, mappings, config, true)
                } else {
                    (
                        compute_ani_results(&query, &reference, mappings, config),
                        Vec::new(),
                    )
                };
                let ani_wall_ns = ani_start.elapsed().as_nanos();

                let timing = QueryTiming {
                    path: query.path.clone(),
                    genome_len: query.genome_len,
                    fragments: query.fragments.len(),
                    mappings: mapping_count,
                    results: results.len(),
                    total_wall_ns: query_total_start.elapsed().as_nanos(),
                    read_wall_ns,
                    map_wall_ns,
                    ani_wall_ns,
                    counters,
                };

                Ok((results, evidence, timing))
            })();
            pair_progress.inc(pair_step);
            result
        })
        .collect::<Result<Vec<_>>>()?;
    if shared_pair_progress.is_none() {
        finish_progress(&pair_progress, format!("mapped {pair_total} ANI pairs"));
    }

    let mut all_results = Vec::new();
    let mut all_evidence = Vec::new();
    let mut query_timings = Vec::new();
    let mut aggregate = MappingCounters::default();
    for (results, evidence, timing) in per_query {
        aggregate.add(&timing.counters);
        all_results.extend(results);
        all_evidence.extend(evidence);
        query_timings.push(timing);
    }

    sort_ani_results(&mut all_results);
    all_evidence.sort_by(|a, b| cmp_ani_results(&a.summary, &b.summary));

    query_timings.sort_by(|a, b| a.path.cmp(&b.path));

    Ok((
        RunOutput {
            results: all_results,
            timing: TimingReport {
                total_wall_ns: total_start.elapsed().as_nanos(),
                reference: reference_timing,
                queries: query_timings,
                aggregate,
            },
        },
        all_evidence,
    ))
}

pub fn compare_paths_split_with_timing(
    query_paths: &[PathBuf],
    ref_paths: &[PathBuf],
    config: &AniConfig,
    split_count: usize,
) -> Result<RunOutput> {
    compare_paths_split_with_timing_mode(
        query_paths,
        ref_paths,
        config,
        split_count,
        PairSelection::All,
    )
}

pub fn compare_paths_upper_triangle_split_with_timing(
    query_paths: &[PathBuf],
    ref_paths: &[PathBuf],
    config: &AniConfig,
    split_count: usize,
) -> Result<RunOutput> {
    validate_upper_triangle_paths(query_paths, ref_paths)?;
    compare_paths_split_with_timing_mode(
        query_paths,
        ref_paths,
        config,
        split_count,
        PairSelection::UpperTriangle,
    )
}

fn compare_paths_split_with_timing_mode(
    query_paths: &[PathBuf],
    ref_paths: &[PathBuf],
    config: &AniConfig,
    split_count: usize,
    pair_selection: PairSelection,
) -> Result<RunOutput> {
    config.validate()?;
    anyhow::ensure!(split_count >= 2, "--split must be at least 2");
    anyhow::ensure!(
        split_count < ref_paths.len(),
        "--split chunk count must be smaller than the number of reference genomes"
    );
    anyhow::ensure!(
        config.ignore_top_percent <= f64::EPSILON,
        "--split is currently exact only when --ignoreTopPercent is 0.0"
    );

    let split_size = ref_paths.len().div_ceil(split_count).max(1);
    let total_start = Instant::now();
    let mut all_results = Vec::new();
    let mut reference_timing = ReferenceTiming::default();
    let mut aggregate = MappingCounters::default();
    let mut query_timing_by_path: HashMap<PathBuf, QueryTiming> = HashMap::new();
    let pair_total = pair_selection.pair_count(query_paths.len(), ref_paths.len(), 0);
    let pair_progress = progress_bar(
        config.show_progress,
        pair_total,
        format!("mapping {pair_total} total ANI pairs across {split_count} reference chunks"),
    );

    for (chunk_idx, ref_chunk) in ref_paths.chunks(split_size).enumerate() {
        let ref_offset = chunk_idx * split_size;
        log::debug!(
            "phase=start_split_reference_chunk chunk={} split_count={} refs={} total_refs={}",
            chunk_idx + 1,
            split_count,
            ref_chunk.len(),
            ref_paths.len()
        );
        let chunk_run = compare_paths_with_timing_inner(
            query_paths,
            ref_chunk,
            config,
            pair_selection,
            ref_offset,
            Some(&pair_progress),
        )?;
        log::debug!(
            "phase=end_split_reference_chunk chunk={} split_count={} refs={} elapsed={:.6}s results={}",
            chunk_idx + 1,
            split_count,
            ref_chunk.len(),
            seconds(chunk_run.timing.total_wall_ns),
            chunk_run.results.len()
        );

        add_reference_timing(&mut reference_timing, &chunk_run.timing.reference);
        aggregate.add(&chunk_run.timing.aggregate);
        all_results.extend(chunk_run.results);

        for query_timing in chunk_run.timing.queries {
            match query_timing_by_path.entry(query_timing.path.clone()) {
                std::collections::hash_map::Entry::Occupied(mut entry) => {
                    add_query_timing(entry.get_mut(), query_timing);
                }
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(query_timing);
                }
            }
        }
    }
    finish_progress(&pair_progress, format!("mapped {pair_total} ANI pairs"));

    sort_ani_results(&mut all_results);
    let mut query_timings = query_timing_by_path.into_values().collect::<Vec<_>>();
    query_timings.sort_by(|a, b| a.path.cmp(&b.path));

    Ok(RunOutput {
        results: all_results,
        timing: TimingReport {
            total_wall_ns: total_start.elapsed().as_nanos(),
            reference: reference_timing,
            queries: query_timings,
            aggregate,
        },
    })
}

fn sort_ani_results(results: &mut [AniResult]) {
    results.sort_by(cmp_ani_results);
}

fn cmp_ani_results(a: &AniResult, b: &AniResult) -> Ordering {
    b.ani
        .partial_cmp(&a.ani)
        .unwrap_or(Ordering::Equal)
        .then_with(|| a.query.cmp(&b.query))
        .then_with(|| a.reference.cmp(&b.reference))
}

fn add_reference_timing(total: &mut ReferenceTiming, chunk: &ReferenceTiming) {
    total.total_wall_ns += chunk.total_wall_ns;
    total.read_wall_ns += chunk.read_wall_ns;
    total.assemble_wall_ns += chunk.assemble_wall_ns;
    total.sort_wall_ns += chunk.sort_wall_ns;
    total.lookup_wall_ns += chunk.lookup_wall_ns;
    total.genomes += chunk.genomes;
    total.contigs += chunk.contigs;
    total.minimizers += chunk.minimizers;
    total.lookup_keys += chunk.lookup_keys;
    total.freq_threshold = total.freq_threshold.max(chunk.freq_threshold);
}

fn add_query_timing(total: &mut QueryTiming, chunk: QueryTiming) {
    total.mappings += chunk.mappings;
    total.results += chunk.results;
    total.total_wall_ns += chunk.total_wall_ns;
    total.read_wall_ns += chunk.read_wall_ns;
    total.map_wall_ns += chunk.map_wall_ns;
    total.ani_wall_ns += chunk.ani_wall_ns;
    total.counters.add(&chunk.counters);
}

fn progress_bar(enabled: bool, len: u64, _message: String) -> ProgressBar {
    if !enabled {
        return ProgressBar::hidden();
    }

    ProgressBar::new(len)
}

fn finish_progress(progress: &ProgressBar, message: String) {
    if progress.is_hidden() {
        return;
    }
    progress.finish_with_message(message);
}

fn usize_to_u64_saturating(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

fn seconds(ns: u128) -> f64 {
    ns as f64 / 1_000_000_000.0
}

pub(crate) fn u32_checked(value: usize, label: &str) -> Result<u32> {
    u32::try_from(value).with_context(|| format!("{label} exceeds u32::MAX"))
}

fn lookup_slot(hash: HashValue, mask: usize) -> usize {
    (splitmix64_permute(hash) as usize) & mask
}

impl ReferenceIndex {
    pub(crate) fn build(
        paths: &[PathBuf],
        config: &AniConfig,
        window_size: usize,
        tab_hasher: &TabulationHasher,
        progress: &ProgressBar,
    ) -> Result<(Self, ReferenceTiming)> {
        anyhow::ensure!(!paths.is_empty(), "at least one reference path is required");
        let total_start = Instant::now();

        let read_start = Instant::now();
        let mut builds = paths
            .par_iter()
            .enumerate()
            .map(|(genome_id, path)| {
                let result =
                    read_reference_genome(path, genome_id, config, window_size, tab_hasher);
                progress.inc(1);
                result
            })
            .collect::<Result<Vec<_>>>()?;
        let read_wall_ns = read_start.elapsed().as_nanos();

        let assemble_start = Instant::now();
        builds.sort_by_key(|build| build.genome_id);

        let mut genomes = Vec::with_capacity(paths.len());
        let mut contigs = Vec::new();
        let mut minimizers = Vec::new();
        let mut minmer_intervals = Vec::new();

        for build in builds {
            genomes.push(build.genome);
            for contig in build.contigs {
                let seq_id = contigs.len();
                contigs.push(ContigInfo {
                    len: contig.len,
                    genome_id: build.genome_id,
                });
                minimizers.extend(contig.minimizers.into_iter().map(|mut minimizer| {
                    minimizer.seq_id = seq_id;
                    minimizer
                }));
                minmer_intervals.extend(contig.minmer_intervals.into_iter().map(|mut interval| {
                    interval.seq_id = seq_id;
                    interval
                }));
            }
        }
        let assemble_wall_ns = assemble_start.elapsed().as_nanos();

        let sort_start = Instant::now();
        // Both index sorts are over the full minimizer array -- 94M entries /
        // 2.3 GB for 300 bacterial genomes -- and were the single largest
        // single-threaded stage in the program. `par_sort_unstable_by_key` is a
        // drop-in here: ties are on `hash` and on `(seq_id, wpos)`, and every
        // downstream consumer re-sorts or dedups to a canonical order, so tie
        // order does not reach the results. Verified byte-identical output at
        // 1, 3, 8 and 32 threads.
        minimizers.par_sort_unstable_by_key(|m| m.hash);
        let sort_hash_wall_ns = sort_start.elapsed().as_nanos();

        let lookup_start = Instant::now();
        let lookup = CompactLookupIndex::from_hash_sorted_minimizers(&minimizers)?;
        let minmer_lookup = if config.minimizer_mode == MinimizerMode::ScalarMinmer {
            Some(MinmerIntervalLookup::from_intervals(&minmer_intervals)?)
        } else {
            None
        };
        let freq_threshold = if let Some(minmer_lookup) = &minmer_lookup {
            minmer_lookup.frequency_threshold(config.ignore_top_percent)
        } else {
            lookup.frequency_threshold(config.ignore_top_percent)
        };
        let lookup_wall_ns = lookup_start.elapsed().as_nanos();

        let sort_position_start = Instant::now();
        minimizers.par_sort_unstable_by_key(|m| (m.seq_id, m.wpos));
        let mut contig_ranges = vec![0..0; contigs.len()];
        let mut start = 0usize;
        while start < minimizers.len() {
            let seq_id = minimizers[start].seq_id;
            let mut end = start + 1;
            while end < minimizers.len() && minimizers[end].seq_id == seq_id {
                end += 1;
            }
            contig_ranges[seq_id] = start..end;
            start = end;
        }
        minmer_intervals.sort_unstable_by_key(|iv| (iv.seq_id, iv.start, iv.end, iv.hash));
        let mut contig_minmer_ranges = vec![0..0; contigs.len()];
        let mut minmer_start = 0usize;
        while minmer_start < minmer_intervals.len() {
            let seq_id = minmer_intervals[minmer_start].seq_id;
            let mut end = minmer_start + 1;
            while end < minmer_intervals.len() && minmer_intervals[end].seq_id == seq_id {
                end += 1;
            }
            contig_minmer_ranges[seq_id] = minmer_start..end;
            minmer_start = end;
        }
        let sort_wall_ns = sort_hash_wall_ns + sort_position_start.elapsed().as_nanos();

        let timing = ReferenceTiming {
            total_wall_ns: total_start.elapsed().as_nanos(),
            read_wall_ns,
            assemble_wall_ns,
            sort_wall_ns,
            lookup_wall_ns,
            genomes: genomes.len(),
            contigs: contigs.len(),
            minimizers: if config.minimizer_mode == MinimizerMode::ScalarMinmer {
                minmer_intervals.len()
            } else {
                minimizers.len()
            },
            lookup_keys: minmer_lookup
                .as_ref()
                .map(MinmerIntervalLookup::len)
                .unwrap_or_else(|| lookup.len()),
            freq_threshold,
        };

        Ok((
            Self {
                genomes,
                contigs,
                minimizers,
                contig_ranges,
                lookup,
                minmer_intervals,
                contig_minmer_ranges,
                minmer_lookup,
                freq_threshold,
            },
            timing,
        ))
    }

    pub(crate) fn lower_bound(&self, seq_id: SeqId, wpos: Offset) -> usize {
        let range = &self.contig_ranges[seq_id];
        let slice = &self.minimizers[range.clone()];
        range.start + slice.partition_point(|m| m.wpos < wpos)
    }

    pub(crate) fn contig_minimizer_bounds(&self, seq_id: SeqId) -> std::ops::Range<usize> {
        self.contig_ranges[seq_id].clone()
    }

    pub(crate) fn contig_minmer_bounds(&self, seq_id: SeqId) -> std::ops::Range<usize> {
        self.contig_minmer_ranges[seq_id].clone()
    }

    fn contig_id_range_for_genomes(
        &self,
        genomes: std::ops::Range<usize>,
    ) -> std::ops::Range<SeqId> {
        let start = self
            .contigs
            .partition_point(|contig| contig.genome_id < genomes.start);
        let end = self
            .contigs
            .partition_point(|contig| contig.genome_id < genomes.end);
        start..end
    }
}

fn read_reference_genome(
    path: &Path,
    genome_id: usize,
    config: &AniConfig,
    window_size: usize,
    tab_hasher: &TabulationHasher,
) -> Result<ReferenceGenomeBuild> {
    let mut reader = parse_fastx_file(path)
        .with_context(|| format!("failed to open reference {}", path.display()))?;
    let mut genome_len = 0usize;
    let mut contigs = Vec::new();

    while let Some(record) = reader.next() {
        let record = record.with_context(|| format!("failed to parse {}", path.display()))?;
        let seq = record.normalize(false);
        genome_len += seq.len();
        let (minimizers, minmer_intervals) = if config.minimizer_mode == MinimizerMode::ScalarMinmer
        {
            let window_kmers = config.fragment_len.saturating_sub(config.kmer_size) + 1;
            (
                Vec::new(),
                scalar_sequence_minmer_intervals(
                    seq.as_ref(),
                    config.kmer_size,
                    window_kmers,
                    config.resolved_minmer_sketch_size(),
                    0,
                )?,
            )
        } else {
            (
                sequence_minimizers(seq.as_ref(), config, window_size, 0, tab_hasher)?,
                Vec::new(),
            )
        };

        contigs.push(ReferenceContigBuild {
            len: seq.len(),
            minimizers,
            minmer_intervals,
        });
    }

    Ok(ReferenceGenomeBuild {
        genome_id,
        genome: GenomeInfo {
            path: path.to_path_buf(),
            length: genome_len,
        },
        contigs,
    })
}
pub(crate) fn read_query_file(path: &Path, config: &AniConfig) -> Result<QueryFileData> {
    let mut reader = parse_fastx_file(path)
        .with_context(|| format!("failed to open query {}", path.display()))?;
    let mut fragments = Vec::new();
    let mut genome_len = 0usize;
    let mut next_fragment_id = 0usize;

    while let Some(record) = reader.next() {
        let record = record.with_context(|| format!("failed to parse {}", path.display()))?;
        let seq = record.normalize(false);
        let contig_global_start = genome_len;
        genome_len += seq.len();

        if seq.len() < config.fragment_len {
            continue;
        }

        let fragment_count = seq.len() / config.fragment_len;
        for i in 0..fragment_count {
            let start = i * config.fragment_len;
            let end = start + config.fragment_len;
            fragments.push(QueryFragment {
                seq_id: next_fragment_id,
                global_start: contig_global_start + start,
                seq: seq[start..end].to_vec(),
            });
            next_fragment_id += 1;
        }
    }

    Ok(QueryFileData {
        path: path.to_path_buf(),
        genome_len,
        fragments,
    })
}

fn map_query_file_for_genomes(
    query: &QueryFileData,
    reference: &ReferenceIndex,
    config: &AniConfig,
    window_size: usize,
    tab_hasher: &TabulationHasher,
    distance_cache: &DistanceTableCache,
    allowed_genomes: std::ops::Range<usize>,
) -> Result<(Vec<MappingResult>, MappingCounters)> {
    if allowed_genomes.is_empty() {
        return Ok((Vec::new(), MappingCounters::default()));
    }
    let allowed_contigs = reference.contig_id_range_for_genomes(allowed_genomes);

    let per_fragment = query
        .fragments
        .par_iter()
        .map(|fragment| {
            map_fragment(
                fragment,
                reference,
                config,
                window_size,
                tab_hasher,
                distance_cache,
                &allowed_contigs,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    let mut mappings = Vec::new();
    let mut counters = MappingCounters::default();
    for (fragment_mappings, fragment_counters) in per_fragment {
        counters.add(&fragment_counters);
        mappings.extend(fragment_mappings);
    }

    Ok((mappings, counters))
}

fn map_fragment(
    fragment: &QueryFragment,
    reference: &ReferenceIndex,
    config: &AniConfig,
    window_size: usize,
    tab_hasher: &TabulationHasher,
    distance_cache: &DistanceTableCache,
    allowed_contigs: &std::ops::Range<SeqId>,
) -> Result<(Vec<MappingResult>, MappingCounters)> {
    let mut counters = MappingCounters {
        fragments: 1,
        ..MappingCounters::default()
    };

    let minimizer_start = Instant::now();
    let mut minimizers = sequence_minimizers(&fragment.seq, config, window_size, 0, tab_hasher)?;
    counters.query_minimizer_ns += minimizer_start.elapsed().as_nanos();

    minimizers.sort_by_key(|m| m.hash);
    minimizers.dedup_by_key(|m| m.hash);
    counters.query_minimizers += minimizers.len() as u64;

    if minimizers.is_empty() {
        return Ok((Vec::new(), counters));
    }

    let sketch_start = Instant::now();
    let distance_table = distance_cache.table_for(minimizers.len());
    counters.query_sketch_ns += sketch_start.elapsed().as_nanos();

    let unique_hashes = minimizers.iter().map(|m| m.hash).collect::<Vec<_>>();
    let hash_prefix = build_hash_prefix(&unique_hashes);
    let query_sketch = QuerySketch {
        fragment_id: fragment.seq_id,
        len: fragment.seq.len(),
        unique_hashes,
        hash_prefix,
        unique_seeds: minimizers
            .iter()
            .map(|m| QuerySeed {
                hash: m.hash,
                qpos: m.wpos,
            })
            .collect(),
        distance_table,
    };

    let l1_start = Instant::now();
    let (l1_candidates, l1_stats) =
        do_l1_mapping(&query_sketch, reference, config, allowed_contigs);
    counters.l1_ns += l1_start.elapsed().as_nanos();
    counters.seed_hits += l1_stats.seed_hits as u64;
    counters.l1_candidates += l1_candidates.len() as u64;
    counters.l2_candidates += l1_candidates.len() as u64;
    counters.max_l1_candidates_per_fragment = l1_candidates.len() as u64;

    let mut mappings = Vec::new();
    // One scratch for every candidate of this fragment. It stays worker-local,
    // so this introduces no sharing between rayon workers.
    let mut l2_scratch = L2Scratch::new();
    for candidate in l1_candidates {
        let l2_start = Instant::now();
        let (mapping, l2_stats) = do_l2_mapping(
            &query_sketch,
            candidate,
            reference,
            config,
            window_size,
            &mut l2_scratch,
        )?;
        counters.l2_ns += l2_start.elapsed().as_nanos();
        counters.l2_windows += l2_stats.windows;
        counters.l2_ref_sketches += l2_stats.ref_sketches;
        counters.l2_ref_hash_ns += l2_stats.ref_hash_ns;
        counters.l2_ref_sketch_ns += l2_stats.ref_sketch_ns;
        counters.l2_distance_ns += l2_stats.distance_ns;
        counters.max_l2_coord_count = counters.max_l2_coord_count.max(l2_stats.coord_count as u64);
        counters.max_l2_ref_minimizers = counters
            .max_l2_ref_minimizers
            .max(l2_stats.reference_minimizers as u64);
        counters.max_l2_windows_per_candidate =
            counters.max_l2_windows_per_candidate.max(l2_stats.windows);
        match l2_stats.coord_count {
            0..=512 => counters.l2_coord_le_512 += 1,
            513..=2048 => counters.l2_coord_le_2048 += 1,
            2049..=8192 => counters.l2_coord_le_8192 += 1,
            _ => counters.l2_coord_gt_8192 += 1,
        }

        if let Some(mapping) = mapping {
            mappings.push(mapping);
        }
    }
    counters.mappings += mappings.len() as u64;

    Ok((mappings, counters))
}
