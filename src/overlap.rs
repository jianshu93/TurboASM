//! In-process HiFi read overlap and read-to-contig alignment with rammap.
//!
//! The mapper shares one immutable reference index across Rayon workers. The
//! local sketch entry point uses SIMD packed k-mer enumeration with native
//! minimap2 hash ranking, window ties and boundary selection.

use crate::mapper::{Aligner, Mapping, Preset, Strand, align::map::AlignFlags};
use anyhow::{Result, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub const ENGINE: &str =
    "local mapper, rammap-core 1.2.0-derived (SIMD enumeration with native minimizer ranking)";
pub const SKETCH_ENGINE: &str = crate::mapper::align::sketch::SKETCH_ENGINE;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverlapConfig {
    /// Number of consecutive k=19 k-mers per minimizer window.
    pub seed_window: usize,
    pub min_overlap: usize,
    /// Fraction of exact matches per alignment column, in [0, 1].
    pub min_identity: f64,
    pub max_overhang: usize,
}

impl Default for OverlapConfig {
    fn default() -> Self {
        Self {
            seed_window: 19,
            min_overlap: 1000,
            min_identity: 0.99,
            max_overhang: 200,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Overlap {
    pub query_id: usize,
    pub target_id: usize,
    /// All coordinates refer to the original forward sequence, including when
    /// `reverse` is true; intervals are zero-based, half open.
    pub query_start: usize,
    pub query_end: usize,
    pub target_start: usize,
    pub target_end: usize,
    pub reverse: bool,
    pub identity: f64,
    pub matches: usize,
    pub block_len: usize,
    pub edit_distance: u32,
    pub cigar: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadMapping {
    pub read_id: usize,
    pub contig_id: usize,
    pub query_start: usize,
    pub query_end: usize,
    pub target_start: usize,
    pub target_end: usize,
    pub reverse: bool,
    pub identity: f64,
    pub matches: usize,
    pub block_len: usize,
    pub edit_distance: u32,
    pub mapq: i32,
    pub is_supplementary: bool,
    pub cigar: String,
}

fn validate_identity(identity: f64) -> Result<()> {
    ensure!(
        identity.is_finite() && (0.0..=1.0).contains(&identity),
        "minimum alignment identity must be a finite fraction in [0, 1]"
    );
    Ok(())
}

fn validate_records(records: &[(String, Vec<u8>)]) -> Result<()> {
    ensure!(
        records.len() <= i32::MAX as usize,
        "rammap supports fewer than 2^31 target sequences per index"
    );
    ensure!(
        records
            .iter()
            .all(|(_, seq)| seq.len() <= i32::MAX as usize),
        "rammap supports sequences shorter than 2^31 bases"
    );
    Ok(())
}

// Numeric names separate graph/read IDs from potentially duplicate FASTX names
// and preserve numeric ordering for rammap's NO_DUAL lexicographic filter.
fn numeric_name(id: usize) -> String {
    format!("turboasm_{id:020}")
}

fn index_records(records: &[(String, Vec<u8>)]) -> Vec<(String, Vec<u8>)> {
    records
        .iter()
        .enumerate()
        .map(|(id, (_, seq))| (numeric_name(id), seq.clone()))
        .collect()
}

fn aligned_identity(mapping: &Mapping) -> Option<f64> {
    if mapping.block_len == 0 || mapping.matches > mapping.block_len || mapping.cigar.is_none() {
        return None;
    }
    Some(mapping.matches as f64 / mapping.block_len as f64)
}

fn is_end_overlap(mapping: &Mapping, query_len: usize, max_overhang: usize) -> bool {
    if mapping.query_start > mapping.query_end
        || mapping.query_end > query_len
        || mapping.target_start > mapping.target_end
        || mapping.target_end > mapping.target_len
    {
        return false;
    }
    let mut q_left = mapping.query_start;
    let mut q_right = query_len - mapping.query_end;
    if mapping.strand == Strand::Reverse {
        std::mem::swap(&mut q_left, &mut q_right);
    }
    let t_left = mapping.target_start;
    let t_right = mapping.target_len - mapping.target_end;
    // Dovetail in either direction, or containment of either complete read.
    (q_left <= max_overhang && t_right <= max_overhang)
        || (t_left <= max_overhang && q_right <= max_overhang)
        || (q_left <= max_overhang && q_right <= max_overhang)
        || (t_left <= max_overhang && t_right <= max_overhang)
}

/// Find aligned dovetail/containment overlaps before minimizer graph assembly.
///
/// One best alignment is retained per unordered pair. Self hits and reciprocal
/// duplicates are excluded, independent of original read names. These overlaps
/// are evidence for graph filtering/correction; they do not form a string graph.
/// All reads and the rammap index currently reside in memory.
pub fn find_hifi_overlaps(
    reads: &[(String, Vec<u8>)],
    config: &OverlapConfig,
) -> Result<Vec<Overlap>> {
    validate_identity(config.min_identity)?;
    ensure!(
        config.seed_window > 0 && config.seed_window < 256,
        "HiFi overlap seed window must be in 1..=255"
    );
    ensure!(config.min_overlap > 0, "minimum overlap must be positive");
    validate_records(reads)?;
    if reads.len() < 2 {
        return Ok(Vec::new());
    }
    log::info!(
        "Building rammap overlap index for {} reads (k=19, w={})",
        reads.len(),
        config.seed_window
    );
    let mut aligner = Aligner::builder(Preset::MapHifi)
        .w(config.seed_window)
        .cigar(true)
        .from_seqs(index_records(reads))?;
    log::info!("rammap overlap index ready; mapping {} reads", reads.len());
    {
        let options = aligner.options_mut();
        options.flags.insert(
            AlignFlags::ALL_CHAINS
                | AlignFlags::NO_DIAG
                | AlignFlags::NO_DUAL
                | AlignFlags::NO_LJOIN,
        );
        options.filtering.pri_ratio = 0.0;
        options.seeding.occ_dist = 0;
    }
    let completed = std::sync::atomic::AtomicUsize::new(0);
    let mut overlaps: Vec<Overlap> = reads
        .par_iter()
        .enumerate()
        .flat_map_iter(|(query_id, (_, seq))| {
            let result = aligner.map_seq(&numeric_name(query_id), seq);
            let done = completed.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if done.is_multiple_of(10000) || done == reads.len() {
                log::info!("rammap overlap queries: {done}/{}", reads.len());
            }
            result.mappings.into_iter().filter_map(move |mapping| {
                if mapping.target_id <= query_id
                    || mapping.target_id >= reads.len()
                    || !is_end_overlap(&mapping, seq.len(), config.max_overhang)
                {
                    return None;
                }
                let span = (mapping.query_end - mapping.query_start)
                    .min(mapping.target_end - mapping.target_start);
                let identity = aligned_identity(&mapping)?;
                if span < config.min_overlap || identity < config.min_identity {
                    return None;
                }
                Some(Overlap {
                    query_id,
                    target_id: mapping.target_id,
                    query_start: mapping.query_start,
                    query_end: mapping.query_end,
                    target_start: mapping.target_start,
                    target_end: mapping.target_end,
                    reverse: mapping.strand == Strand::Reverse,
                    identity,
                    matches: mapping.matches,
                    block_len: mapping.block_len,
                    edit_distance: mapping.edit_distance,
                    cigar: mapping.cigar.unwrap(),
                })
            })
        })
        .collect();
    overlaps.par_sort_unstable_by(|a, b| {
        (a.query_id, a.target_id)
            .cmp(&(b.query_id, b.target_id))
            .then_with(|| b.block_len.cmp(&a.block_len))
            .then_with(|| b.identity.total_cmp(&a.identity))
            .then_with(|| {
                (a.reverse, a.query_start, a.target_start, &a.cigar).cmp(&(
                    b.reverse,
                    b.query_start,
                    b.target_start,
                    &b.cigar,
                ))
            })
    });
    overlaps.dedup_by_key(|overlap| (overlap.query_id, overlap.target_id));
    Ok(overlaps)
}

/// Map HiFi reads onto assembled contigs in-process, replacing the external
/// minimap2 invocation for this stage. Primary and supplementary alignments are
/// retained; secondary alignments are excluded to avoid repeated read support.
pub fn map_reads_to_contigs(
    reads: &[(String, Vec<u8>)],
    contigs: &[(String, Vec<u8>)],
    min_identity: f64,
) -> Result<Vec<ReadMapping>> {
    validate_identity(min_identity)?;
    validate_records(reads)?;
    validate_records(contigs)?;
    if reads.is_empty() || contigs.is_empty() {
        return Ok(Vec::new());
    }
    let aligner = build_contig_index(contigs)?;
    map_read_batch(&aligner, reads, min_identity)
}

/// One reusable immutable contig index; callers can stream bounded read batches.
pub fn build_contig_index(contigs: &[(String, Vec<u8>)]) -> Result<Aligner> {
    validate_records(contigs)?;
    let aligner = Aligner::builder(Preset::MapHifi)
        .cigar(true)
        .from_seqs(index_records(contigs))?;
    Ok(aligner)
}

/// Legacy mapping helper using the ONT preset and its native k15/w10 seeds.
/// Official native-profile polishing uses `metamdbg_polish` read partitions.
pub fn build_nanopore_contig_index(contigs: &[(String, Vec<u8>)]) -> Result<Aligner> {
    validate_records(contigs)?;
    let aligner = Aligner::builder(Preset::MapOnt)
        .k(15)
        .w(10)
        .cigar(true)
        .from_seqs(index_records(contigs))?;
    Ok(aligner)
}

/// IDs in the returned mappings refer to the current batch, never a global read array.
pub fn map_read_batch(
    aligner: &Aligner,
    reads: &[(String, Vec<u8>)],
    min_identity: f64,
) -> Result<Vec<ReadMapping>> {
    validate_identity(min_identity)?;
    validate_records(reads)?;
    let mut mappings: Vec<ReadMapping> = reads
        .par_iter()
        .enumerate()
        .flat_map_iter(|(read_id, (_, seq))| {
            aligner
                .map_seq(&numeric_name(read_id), seq)
                .mappings
                .into_iter()
                .filter_map(move |mapping| {
                    let identity = aligned_identity(&mapping)?;
                    if !mapping.is_primary || identity < min_identity {
                        return None;
                    }
                    Some(ReadMapping {
                        read_id,
                        contig_id: mapping.target_id,
                        query_start: mapping.query_start,
                        query_end: mapping.query_end,
                        target_start: mapping.target_start,
                        target_end: mapping.target_end,
                        reverse: mapping.strand == Strand::Reverse,
                        identity,
                        matches: mapping.matches,
                        block_len: mapping.block_len,
                        edit_distance: mapping.edit_distance,
                        mapq: mapping.mapq,
                        is_supplementary: mapping.is_supplementary,
                        cigar: mapping.cigar.unwrap(),
                    })
                })
        })
        .collect();
    mappings.par_sort_unstable_by_key(|m| {
        (
            m.read_id,
            m.contig_id,
            m.query_start,
            m.target_start,
            m.reverse,
        )
    });
    Ok(mappings)
}

fn reverse_complement(sequence: &[u8]) -> Vec<u8> {
    sequence
        .iter()
        .rev()
        .map(|base| match base.to_ascii_uppercase() {
            b'A' => b'T',
            b'C' => b'G',
            b'G' => b'C',
            b'T' | b'U' => b'A',
            b'R' => b'Y',
            b'Y' => b'R',
            b'S' => b'S',
            b'W' => b'W',
            b'K' => b'M',
            b'M' => b'K',
            b'B' => b'V',
            b'V' => b'B',
            b'D' => b'H',
            b'H' => b'D',
            _ => b'N',
        })
        .collect()
}

fn parse_cigar(cigar: &str) -> Option<Vec<(usize, u8)>> {
    let mut operations = Vec::new();
    let mut length = 0usize;
    let mut have_digits = false;
    for byte in cigar.bytes() {
        if byte.is_ascii_digit() {
            have_digits = true;
            length = length
                .checked_mul(10)?
                .checked_add((byte - b'0') as usize)?;
        } else {
            if length == 0 || !matches!(byte, b'M' | b'=' | b'X' | b'I' | b'D') {
                return None;
            }
            operations.push((length, byte));
            length = 0;
            have_digits = false;
        }
    }
    if have_digits || operations.is_empty() {
        return None;
    }
    Some(operations)
}

/// Extract a read's sequence supporting a complete reference window for POA.
///
/// Reverse alignments are reverse-complemented before walking the CIGAR.
/// Insertions belong to the preceding reference base, so adjacent windows
/// project each insertion once. A leading insertion belongs to the first
/// window at the alignment start. Deletions add no query bases. `None` means
/// the alignment does not cover the whole window, or its coordinates/CIGAR are
/// invalid. The returned sequence can be empty for an entirely deleted window.
pub fn project_interval(
    mapping: &ReadMapping,
    read_seq: &[u8],
    contig_start: usize,
    contig_end: usize,
) -> Option<Vec<u8>> {
    if contig_start >= contig_end
        || contig_start < mapping.target_start
        || contig_end > mapping.target_end
        || mapping.query_start > mapping.query_end
        || mapping.query_end > read_seq.len()
    {
        return None;
    }
    let forward = &read_seq[mapping.query_start..mapping.query_end];
    let reverse;
    let query = if mapping.reverse {
        reverse = reverse_complement(forward);
        reverse.as_slice()
    } else {
        forward
    };
    let mut query_position = 0usize;
    let mut target_position = mapping.target_start;
    let mut projected = Vec::new();
    for (length, operation) in parse_cigar(&mapping.cigar)? {
        match operation {
            b'M' | b'=' | b'X' => {
                let target_end = target_position.checked_add(length)?;
                let query_end = query_position.checked_add(length)?;
                if query_end > query.len() || target_end > mapping.target_end {
                    return None;
                }
                let begin = target_position.max(contig_start);
                let end = target_end.min(contig_end);
                if begin < end {
                    let left = query_position + begin - target_position;
                    let right = query_position + end - target_position;
                    projected.extend_from_slice(&query[left..right]);
                }
                query_position = query_end;
                target_position = target_end;
            }
            b'I' => {
                let query_end = query_position.checked_add(length)?;
                if query_end > query.len() {
                    return None;
                }
                if (contig_start < target_position && target_position <= contig_end)
                    || (target_position == mapping.target_start && contig_start == target_position)
                {
                    projected.extend_from_slice(&query[query_position..query_end]);
                }
                query_position = query_end;
            }
            b'D' => {
                target_position = target_position.checked_add(length)?;
                if target_position > mapping.target_end {
                    return None;
                }
            }
            _ => return None,
        }
    }
    if query_position != query.len() || target_position != mapping.target_end {
        return None;
    }
    Some(projected)
}
