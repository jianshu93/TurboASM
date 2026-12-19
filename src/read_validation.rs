//! Read-supported structural QC for assembly contigs.
//!
//! Reports candidate alarms, never confirmed assembly errors. All qualifying
//! primary, supplementary and secondary alignments contribute; each source read
//! contributes at most one unit of coverage to a target base. CIGAR M/= /X blocks
//! define aligned-base coverage, so a large deletion cannot fill an unsupported
//! insertion. Circular references are doubled, projected modulo molecule length,
//! and deduplicated before coverage counting. Artificial doubled-reference ends
//! cannot establish clipping evidence.
//!
//! Source reads are fetched in bounded batches. Standalone diagnostics indexes
//! all references together; assembly validation retains bounded partitions.
//! Fixed-size disk records are split into coordinate bins; one bin uses sparse
//! endpoint events rather than a per-base genome array. A second bounded bin
//! replay counts distinct reads near candidate clipping clusters, including
//! secondary alternatives that can rescue an apparent primary-only coverage hole.
//! Display bins never determine exact gaps. A separate paper-inspired clipping
//! flag uses distinct-read depth at exact aligned-side endpoints, with its
//! adaptations recorded in the report.

use crate::mapper::{Aligner, Mapping, Preset, Strand, align::map::AlignFlags};
use crate::{dedup::ContigRecord, store::ReadStore};
use anyhow::{Context, Result, ensure};
use needletail::parse_fastx_file;
use rayon::prelude::*;
use serde::Serialize;
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File, OpenOptions},
    io::{BufReader, Read, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

#[derive(Clone, Debug, Serialize)]
pub struct ValidationConfig {
    pub nanopore: bool,
    pub memory_gb: usize,
    pub batch_bases: usize,
    pub min_identity: f64,
    pub min_alignment: usize,
    pub clip_overhang: usize,
    pub clip_tolerance: usize,
    pub min_clip_reads: usize,
    pub min_zero_gap: usize,
    pub large_indel: usize,
    /// Use the native HiFi/ONT mapping preset without the historical index cap,
    /// no-long-join flag, or ONT window override. Secondary settings follow below.
    pub paper_mapping: bool,
    /// Minimum secondary/parent score ratio passed to the mapper. Zero retains
    /// the historical broad structural-validation policy; diagnostics uses 1.
    /// The mapper also retains native near-score exceptions.
    pub secondary_score_ratio: f32,
    /// Secondary cap per query. Standalone diagnostics follows native `-N 5`.
    pub max_secondary_alignments: i32,
}
impl Default for ValidationConfig {
    fn default() -> Self {
        Self {
            nanopore: false,
            memory_gb: 8,
            batch_bases: 4 * 1024 * 1024,
            min_identity: 0.95,
            min_alignment: 1000,
            clip_overhang: 200,
            clip_tolerance: 20,
            min_clip_reads: 10,
            min_zero_gap: 1000,
            large_indel: 1000,
            paper_mapping: false,
            secondary_score_ratio: 0.0,
            max_secondary_alignments: 64,
        }
    }
}

impl ValidationConfig {
    /// Read-support diagnostic thresholds with the paper's `-p 1` secondary
    /// ratio and minimap2's default five-secondary cap. Circular projection and
    /// per-source-read coverage union remain explicit adaptations in the report.
    pub(crate) fn paper_diagnostics(nanopore: bool, memory_gb: usize) -> Self {
        Self {
            nanopore,
            memory_gb,
            batch_bases: 64 * 1024 * 1024,
            min_identity: 0.0,
            min_alignment: 0,
            clip_overhang: 1,
            clip_tolerance: 0,
            min_clip_reads: 11,
            large_indel: 151,
            paper_mapping: true,
            secondary_score_ratio: 1.0,
            max_secondary_alignments: 5,
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct CoverageGap {
    pub start: usize,
    pub end: usize,
    pub length: usize,
    pub wraps_origin: bool,
    pub terminal: bool,
}
#[derive(Clone, Debug, Serialize)]
pub struct ClippingAlarm {
    pub position: usize,
    pub clipped_reads: usize,
    pub nearby_reads: usize,
    pub spanning_reads: usize,
    pub clipping_fraction: f64,
    pub ambiguous_clipped_reads: usize,
    pub uncertain: bool,
}
#[derive(Clone, Debug, Serialize)]
pub struct IndelEvidence {
    pub kind: String,
    pub start: usize,
    pub end: usize,
    pub length: usize,
    pub wraps_origin: bool,
    pub read_support: usize,
    pub ambiguous_reads: usize,
    pub uncertain: bool,
}
/// Display summaries only: exact unsupported intervals are called before binning.
#[derive(Clone, Debug, Serialize)]
pub struct DepthBin {
    pub start: usize,
    pub end: usize,
    pub mean_depth: f64,
    pub min_depth: usize,
    pub max_depth: usize,
    /// Distinct source reads with a retained clip endpoint in this display bin.
    pub clipped_reads: usize,
}
/// Paper-inspired, exact-position clipping evidence, using distinct source reads
/// rather than counting alignment records. Right clips use reference_end - 1;
/// left clips use reference_start. Linear terminal 100 bp and artificial circle-copy ends
/// are excluded. This is separate from bridge-protected conservative alarms.
#[derive(Clone, Debug, Serialize)]
pub struct PaperClippingEvent {
    pub position: usize,
    pub clipped_reads: usize,
    pub depth: usize,
    pub clipping_fraction: f64,
    pub flag: bool,
}
#[derive(Clone, Debug, Serialize)]
pub struct ContigValidation {
    pub id: String,
    pub length: usize,
    pub circular: bool,
    pub aligned_bases: usize,
    pub mean_depth: f64,
    pub depth_bins: Vec<DepthBin>,
    pub zero_coverage_gaps: Vec<CoverageGap>,
    pub clipping_alarms: Vec<ClippingAlarm>,
    /// Only sites passing depth > 10 and clipping fraction >= 1 are retained;
    /// all clipping support remains summarized in `depth_bins`.
    pub paper_clipping_events: Vec<PaperClippingEvent>,
    pub large_indels: Vec<IndelEvidence>,
}
#[derive(Clone, Debug, Serialize)]
pub struct ValidationReport {
    pub input_reads: usize,
    pub input_bases: u64,
    pub assembly_bases: usize,
    pub reference_partitions: usize,
    pub retained_alignments: u64,
    pub secondary_alignments: u64,
    pub supplementary_alignments: u64,
    pub ambiguous_alignments: u64,
    pub aligned_read_target_pairs: u64,
    pub alarms_are_confirmed_errors: bool,
    pub assesses_strain_phasing: bool,
    pub coverage_policy: String,
    pub config: ValidationConfig,
    pub contigs: Vec<ContigValidation>,
}

const COVERAGE: u8 = 0;
const CLIP_LEFT: u8 = 1;
const CLIP_RIGHT: u8 = 2;
const INSERTION: u8 = 3;
const DELETION: u8 = 4;
const BRIDGE: u8 = 5;
const CIRCULAR_BRIDGE: u8 = 6;
const RECORD: usize = 24;
#[derive(Clone, Copy)]
struct Event {
    read: u64,
    start: u32,
    end: u32,
    length: u32,
    kind: u8,
    ambiguous: bool,
}
impl Event {
    fn bytes(self) -> [u8; RECORD] {
        let mut out = [0; RECORD];
        out[..8].copy_from_slice(&self.read.to_le_bytes());
        out[8..12].copy_from_slice(&self.start.to_le_bytes());
        out[12..16].copy_from_slice(&self.end.to_le_bytes());
        out[16..20].copy_from_slice(&self.length.to_le_bytes());
        out[20] = self.kind;
        out[21] = u8::from(self.ambiguous);
        out
    }
    fn read(reader: &mut impl Read) -> Result<Option<Self>> {
        let mut b = [0; RECORD];
        if reader.read(&mut b[..1])? == 0 {
            return Ok(None);
        }
        reader.read_exact(&mut b[1..])?;
        Ok(Some(Self {
            read: u64::from_le_bytes(b[..8].try_into().unwrap()),
            start: u32::from_le_bytes(b[8..12].try_into().unwrap()),
            end: u32::from_le_bytes(b[12..16].try_into().unwrap()),
            length: u32::from_le_bytes(b[16..20].try_into().unwrap()),
            kind: b[20],
            ambiguous: b[21] != 0,
        }))
    }
}
#[derive(Clone, Copy)]
struct Bin {
    contig: usize,
    start: usize,
    end: usize,
    contig_length: usize,
    circular_length: Option<usize>,
}
struct Spools {
    paths: Vec<PathBuf>,
    buffers: Vec<Vec<u8>>,
    limit: usize,
}
impl Spools {
    fn new(dir: &Path, count: usize) -> Self {
        let limit = (8 * 1024 * 1024 / count.max(1)).clamp(4096, 64 * 1024);
        Self {
            paths: (0..count)
                .map(|i| dir.join(format!("bin-{i:06}.bin")))
                .collect(),
            buffers: (0..count).map(|_| Vec::with_capacity(limit)).collect(),
            limit,
        }
    }
    fn diagnostics(dir: &Path, count: usize) -> Self {
        let limit = (256 * 1024 * 1024 / count.max(1)).clamp(16 * 1024, 256 * 1024);
        Self {
            paths: (0..count)
                .map(|i| dir.join(format!("bin-{i:06}.bin")))
                .collect(),
            // Grow only bins with actual evidence; empty/low-depth contigs do
            // not need the full per-bin write buffer allocated in advance.
            buffers: (0..count).map(|_| Vec::new()).collect(),
            limit,
        }
    }
    fn flush(&mut self, id: usize) -> Result<()> {
        if self.buffers[id].is_empty() {
            return Ok(());
        }
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.paths[id])?;
        f.write_all(&self.buffers[id])?;
        self.buffers[id].clear();
        Ok(())
    }
    fn write(&mut self, id: usize, event: Event) -> Result<()> {
        if self.buffers[id].len() + RECORD > self.limit {
            self.flush(id)?;
        }
        self.buffers[id].extend_from_slice(&event.bytes());
        Ok(())
    }
    fn finish(mut self) -> Result<Vec<PathBuf>> {
        for id in 0..self.paths.len() {
            self.flush(id)?;
        }
        Ok(self.paths)
    }
}

#[derive(Debug)]
struct ReferencePlan {
    end: usize,
    indexed_bases: usize,
    bins: usize,
    estimated_metadata_bytes: usize,
}

/// Component planning estimate, not an allocator/RSS guarantee. The spool
/// buffers never exceed max(8 MiB, 4096 * bins); allow additional headroom for
/// paths and per-target mapper/caller metadata without retaining a fixed target
/// count that forces repeated scans of all source reads.
fn reference_metadata_bytes(targets: usize, bins: usize, scratch: &Path) -> Result<usize> {
    let path_capacity = scratch
        .as_os_str()
        .as_encoded_bytes()
        .len()
        .checked_add(64)
        .and_then(|n| n.checked_mul(2))
        .context("validation path metadata overflow")?;
    let bin_metadata = std::mem::size_of::<Bin>()
        + std::mem::size_of::<Vec<u8>>()
        + std::mem::size_of::<PathBuf>();
    let per_bin = bin_metadata
        .checked_add(path_capacity)
        .context("validation bin metadata overflow")?;
    let buffers = if bins == 0 {
        0
    } else {
        bins.checked_mul(4096)
            .context("validation buffer estimate overflow")?
            .max(8 * 1024 * 1024)
    };
    targets
        .checked_mul(256)
        .and_then(|n| bins.checked_mul(per_bin).and_then(|b| n.checked_add(b)))
        .and_then(|n| n.checked_add(buffers))
        .context("validation metadata estimate overflow")
}

fn choose_reference_end(
    contigs: &[&ContigRecord],
    begin: usize,
    reference_budget: usize,
    metadata_budget: usize,
    bin_bases: usize,
    scratch: &Path,
) -> Result<ReferencePlan> {
    ensure!(
        bin_bases > 0 && begin <= contigs.len(),
        "invalid validation partition start or bin size"
    );
    let mut plan = ReferencePlan {
        end: begin,
        indexed_bases: 0,
        bins: 0,
        estimated_metadata_bytes: 0,
    };
    while plan.end < contigs.len() {
        let contig = contigs[plan.end];
        let size = contig
            .sequence
            .len()
            .checked_mul(if contig.circular { 2 } else { 1 })
            .context("doubled reference overflow")?;
        ensure!(
            size <= reference_budget && size <= i32::MAX as usize,
            "contig {} reference requires {size} bases, exceeding bounded validation index budget; increase memory_gb",
            contig.id
        );
        let bins = plan
            .bins
            .checked_add(contig.sequence.len().div_ceil(bin_bases))
            .context("validation bin count overflow")?;
        let targets = plan.end - begin + 1;
        // SeedHits reserves bit63; packed reference IDs therefore use31bits.
        if targets > i32::MAX as usize {
            break;
        }
        let metadata = reference_metadata_bytes(targets, bins, scratch)?;
        if plan.indexed_bases > reference_budget - size || metadata > metadata_budget {
            ensure!(
                plan.end > begin,
                "contig {} requires {metadata} estimated validation metadata/buffer bytes, exceeding budget {metadata_budget}; increase memory_gb",
                contig.id
            );
            break;
        }
        plan.end += 1;
        plan.indexed_bases += size;
        plan.bins = bins;
        plan.estimated_metadata_bytes = metadata;
    }
    Ok(plan)
}

fn cigar_ops(cigar: &str) -> Option<Vec<(usize, u8)>> {
    let mut ops = Vec::new();
    let mut n = 0usize;
    for b in cigar.bytes() {
        if b.is_ascii_digit() {
            n = n.checked_mul(10)?.checked_add((b - b'0') as usize)?;
        } else {
            if n == 0 || !matches!(b, b'M' | b'=' | b'X' | b'I' | b'D') {
                return None;
            }
            ops.push((n, b));
            n = 0;
        }
    }
    (n == 0 && !ops.is_empty()).then_some(ops)
}
fn wrap_interval(start: usize, end: usize, length: usize, circular: bool) -> Vec<(usize, usize)> {
    if start >= end || length == 0 {
        return Vec::new();
    }
    if !circular {
        return vec![(start.min(length), end.min(length))];
    }
    let span = end - start;
    if span >= length {
        return vec![(0, length)];
    }
    let left = start % length;
    if left + span <= length {
        vec![(left, left + span)]
    } else {
        vec![(left, length), (0, left + span - length)]
    }
}
fn merge_coverage(intervals: &[(usize, usize, bool)]) -> Vec<(usize, usize, bool)> {
    let mut events = Vec::with_capacity(intervals.len() * 2);
    for &(start, end, ambiguous) in intervals {
        if start < end {
            events.push((start, 1i32, i32::from(!ambiguous)));
            events.push((end, -1, -i32::from(!ambiguous)));
        }
    }
    events.sort_unstable_by_key(|e| e.0);
    let mut result = Vec::new();
    let (mut at, mut all, mut confident) = (0, 0i32, 0i32);
    let mut i = 0;
    while i < events.len() {
        let p = events[i].0;
        if all > 0 && at < p {
            result.push((at, p, confident == 0));
        }
        while i < events.len() && events[i].0 == p {
            all += events[i].1;
            confident += events[i].2;
            i += 1;
        }
        at = p;
    }
    result
}

struct Evidence {
    target: usize,
    intervals: Vec<(usize, usize, bool)>,
    bridges: Vec<(usize, usize, bool)>,
    events: Vec<Event>,
    variants: Option<crate::diagnostics::variants::QueryEvidence>,
}
struct QueryEvidence {
    targets: Vec<Evidence>,
    pileup: Vec<(usize, crate::diagnostics::pileup::PileupAlignment)>,
    alignments: usize,
    secondary: usize,
    supplementary: usize,
    ambiguous: usize,
    mapping_elapsed: Duration,
    evidence_elapsed: Duration,
}
fn query_evidence(
    mapper: &Aligner,
    query_id: usize,
    sequence: &[u8],
    contigs: &[&ContigRecord],
    begin: usize,
    end: usize,
    c: &ValidationConfig,
    collect_variants: bool,
    collect_pileup: bool,
) -> QueryEvidence {
    let mapping_started = Instant::now();
    let result = mapper.map_seq(&format!("qc_read_{query_id:020}"), sequence);
    let mapping_elapsed = mapping_started.elapsed();
    let evidence_started = Instant::now();
    let mut evidence = mapping_evidence_impl(
        query_id,
        sequence,
        contigs,
        begin,
        end,
        c,
        result.mappings,
        collect_variants,
        collect_pileup,
    );
    evidence.mapping_elapsed = mapping_elapsed;
    evidence.evidence_elapsed = evidence_started.elapsed();
    evidence
}

#[cfg(test)]
fn mapping_evidence(
    query_id: usize,
    sequence: &[u8],
    contigs: &[&ContigRecord],
    begin: usize,
    end: usize,
    c: &ValidationConfig,
    mappings: impl IntoIterator<Item = Mapping>,
) -> QueryEvidence {
    mapping_evidence_impl(
        query_id, sequence, contigs, begin, end, c, mappings, false, false,
    )
}

#[derive(Hash, PartialEq, Eq)]
struct PileupPlacementKey {
    target: usize,
    query_start: usize,
    query_end: usize,
    start: usize,
    span: usize,
    reverse: bool,
    cigar: String,
}

/// Preserve alignment geometry only. Read bases and qualities never enter the
/// report, and this hook is disabled for assembly validation.
fn capture_pileup(
    output: &mut Vec<(usize, crate::diagnostics::pileup::PileupAlignment)>,
    copies: &mut HashMap<PileupPlacementKey, (usize, usize)>,
    query_id: usize,
    alignment: usize,
    query_length: usize,
    target: usize,
    contig: &ContigRecord,
    c: &ValidationConfig,
    m: &Mapping,
    cigar: &[(usize, u8)],
) {
    use std::fmt::Write as _;
    if m.target_start == m.target_end || (!contig.circular && m.target_end > contig.sequence.len())
    {
        return;
    }
    let mut normalized = String::new();
    let mut previous: Option<(usize, u8)> = None;
    for &(n, op) in cigar {
        if let Some((count, last)) = &mut previous {
            if *last == op {
                *count += n;
                continue;
            }
            let _ = write!(normalized, "{count}{}", char::from(*last));
        }
        previous = Some((n, op));
    }
    if let Some((count, op)) = previous {
        let _ = write!(normalized, "{count}{}", char::from(op));
    }
    let length = contig.sequence.len();
    let start = if contig.circular {
        m.target_start % length
    } else {
        m.target_start
    };
    let (mut left, mut right) = (m.query_start, query_length - m.query_end);
    if m.strand == Strand::Reverse {
        std::mem::swap(&mut left, &mut right);
    }
    let clip = |position: usize, overhang: usize| {
        if overhang < c.clip_overhang
            || position < c.clip_overhang
            || m.target_len.saturating_sub(position) < c.clip_overhang
            || (!contig.circular && length.saturating_sub(position) < c.clip_overhang)
        {
            0
        } else {
            overhang
        }
    };
    let record = crate::diagnostics::pileup::PileupAlignment {
        read: query_id as u64,
        alignment: u32::try_from(alignment).expect("per-read alignment count exceeds u32"),
        start,
        end: start + (m.target_end - m.target_start),
        query_start: m.query_start,
        query_end: m.query_end,
        query_length,
        reverse: m.strand == Strand::Reverse,
        mapq: m.mapq,
        secondary: !m.is_primary,
        supplementary: m.is_supplementary,
        left_clip: clip(m.target_start, left),
        right_clip: clip(m.target_end, right),
        cigar: normalized,
    };
    let key = contig.circular.then(|| PileupPlacementKey {
        target,
        query_start: m.query_start,
        query_end: m.query_end,
        start,
        span: m.target_end - m.target_start,
        reverse: record.reverse,
        cigar: record.cigar.clone(),
    });
    if let Some(&(raw_start, index)) = key.as_ref().and_then(|key| copies.get(key)) {
        // Same-position mapping records remain separate. Only a reference-copy
        // shift is removed, following the variant evidence's equivalence rule.
        if raw_start != m.target_start {
            let existing = &mut output[index].1;
            existing.left_clip = existing.left_clip.max(record.left_clip);
            existing.right_clip = existing.right_clip.max(record.right_clip);
            existing.mapq = existing.mapq.max(record.mapq);
            if (record.secondary, record.supplementary)
                < (existing.secondary, existing.supplementary)
            {
                existing.secondary = record.secondary;
                existing.supplementary = record.supplementary;
            }
            return;
        }
    }
    if let Some(key) = key {
        copies.insert(key, (m.target_start, output.len()));
    }
    output.push((target, record));
}

fn mapping_evidence_impl(
    query_id: usize,
    sequence: &[u8],
    contigs: &[&ContigRecord],
    begin: usize,
    end: usize,
    c: &ValidationConfig,
    mappings: impl IntoIterator<Item = Mapping>,
    collect_variants: bool,
    collect_pileup: bool,
) -> QueryEvidence {
    let mut targets: HashMap<usize, Evidence> = HashMap::new();
    let mut pileup = Vec::new();
    let mut pileup_copies = HashMap::new();
    let (mut alignments, mut secondary, mut supplementary, mut ambiguous_count) = (0, 0, 0, 0);
    for m in mappings {
        let target = begin + m.target_id;
        if target >= end
            || target >= contigs.len()
            || m.block_len == 0
            || m.matches > m.block_len
            || m.matches as f64 / (m.block_len as f64) < c.min_identity
            || m.query_start > m.query_end
            || m.query_end > sequence.len()
            || m.target_start > m.target_end
            || m.target_end > m.target_len
        {
            continue;
        }
        if (m.query_end - m.query_start).min(m.target_end - m.target_start) < c.min_alignment {
            continue;
        }
        let Some(cigar) = m.cigar.as_deref().and_then(cigar_ops) else {
            continue;
        };
        let contig = &contigs[target];
        let length = contig.sequence.len();
        if length == 0 {
            continue;
        }
        let ambiguous = !m.is_primary || m.mapq < 10;
        let mut blocks = Vec::new();
        let mut indels = Vec::new();
        let (mut q, mut t) = (0usize, m.target_start);
        let mut valid = true;
        for &(n, op) in &cigar {
            match op {
                b'M' | b'=' | b'X' => {
                    let Some(te) = t.checked_add(n) else {
                        valid = false;
                        break;
                    };
                    blocks.extend(wrap_interval(t, te, length, contig.circular));
                    if contig.circular {
                        indels.push(Event {
                            read: query_id as u64,
                            start: (t % length) as u32,
                            end: (te % length) as u32,
                            length: n as u32,
                            kind: CIRCULAR_BRIDGE,
                            ambiguous,
                        });
                    }
                    q += n;
                    t = te;
                }
                b'I' => {
                    if n >= c.large_indel {
                        let p = if contig.circular { t % length } else { t };
                        indels.push(Event {
                            read: query_id as u64,
                            start: p as u32,
                            end: p as u32,
                            length: n as u32,
                            kind: INSERTION,
                            ambiguous,
                        });
                    }
                    q += n;
                }
                b'D' => {
                    let Some(te) = t.checked_add(n) else {
                        valid = false;
                        break;
                    };
                    if n >= c.large_indel {
                        indels.push(Event {
                            read: query_id as u64,
                            start: (if contig.circular { t % length } else { t }) as u32,
                            end: (if contig.circular { te % length } else { te }) as u32,
                            length: n as u32,
                            kind: DELETION,
                            ambiguous,
                        });
                    }
                    t = te;
                }
                _ => {
                    valid = false;
                    break;
                }
            }
        }
        if !valid || q != m.query_end - m.query_start || t != m.target_end {
            continue;
        }
        alignments += 1;
        secondary += usize::from(!m.is_primary);
        supplementary += usize::from(m.is_supplementary);
        ambiguous_count += usize::from(ambiguous);
        if collect_pileup {
            capture_pileup(
                &mut pileup,
                &mut pileup_copies,
                query_id,
                alignments - 1,
                sequence.len(),
                target,
                contig,
                c,
                &m,
                &cigar,
            );
        }
        let evidence = targets.entry(target).or_insert_with(|| Evidence {
            target,
            intervals: Vec::new(),
            bridges: Vec::new(),
            events: Vec::new(),
            variants: collect_variants.then(Default::default),
        });
        if let Some(variants) = &mut evidence.variants {
            variants.add_mapping(sequence, &contig.sequence, contig.circular, &m);
        }
        for (start, end) in blocks {
            evidence.intervals.push((start, end, ambiguous));
            if !contig.circular {
                evidence.bridges.push((start, end, ambiguous));
            }
        }
        evidence.events.extend(indels);
        let (mut left, mut right) = (m.query_start, sequence.len() - m.query_end);
        if m.strand == Strand::Reverse {
            std::mem::swap(&mut left, &mut right);
        }
        for (position, overhang, kind) in [
            (m.target_start, left, CLIP_LEFT),
            (m.target_end, right, CLIP_RIGHT),
        ] {
            // Ignore natural query ends and the index's artificial linear ends.
            if overhang < c.clip_overhang
                || position < c.clip_overhang
                || m.target_len.saturating_sub(position) < c.clip_overhang
            {
                continue;
            }
            let p = if contig.circular {
                position % length
            } else {
                position
            };
            if !contig.circular
                && (p < c.clip_overhang || length.saturating_sub(p) < c.clip_overhang)
            {
                continue;
            }
            evidence.events.push(Event {
                read: query_id as u64,
                start: p as u32,
                end: p as u32,
                length: overhang as u32,
                kind,
                ambiguous,
            });
        }
    }
    let mut targets: Vec<_> = targets.into_values().collect();
    targets.sort_unstable_by_key(|e| e.target);
    QueryEvidence {
        targets,
        pileup,
        alignments,
        secondary,
        supplementary,
        ambiguous: ambiguous_count,
        mapping_elapsed: Duration::ZERO,
        evidence_elapsed: Duration::ZERO,
    }
}

fn deposit(
    spools: &mut Spools,
    bins: &[Bin],
    offset: usize,
    bin_bases: usize,
    length: usize,
    event: Event,
    halo: usize,
) -> Result<()> {
    if length == 0 {
        return Ok(());
    }
    let circular = bins[offset].circular_length.is_some();
    let intervals = if event.kind == CIRCULAR_BRIDGE {
        wrap_interval(
            event.start as usize,
            event.start as usize + event.length as usize,
            length,
            true,
        )
    } else if matches!(event.kind, COVERAGE | BRIDGE) {
        vec![(event.start as usize, event.end as usize)]
    } else if event.kind == CLIP_RIGHT {
        // Conservative alarms use the breakpoint; the paper-inspired track
        // uses its adjacent target base. Replay both across bin boundaries.
        let p = event.start as usize;
        let aligned = if circular {
            (p + length - 1) % length
        } else {
            p.saturating_sub(1)
        };
        vec![(p, (p + 1).min(length)), (aligned, aligned + 1)]
    } else {
        vec![(event.start as usize, (event.start as usize + 1).min(length))]
    };
    let mut affected = HashSet::new();
    for (a, b) in intervals {
        let start = a.saturating_sub(halo);
        let end = b.saturating_add(halo).min(length);
        if start < end {
            for n in start / bin_bases..=(end - 1) / bin_bases {
                affected.insert(offset + n);
            }
        }
        if circular && a < halo {
            let start = length.saturating_sub(halo - a);
            for n in start / bin_bases..=(length - 1) / bin_bases {
                affected.insert(offset + n);
            }
        }
        if circular && b.saturating_add(halo) > length {
            let end = (b + halo - length).min(length);
            if end > 0 {
                for n in 0..=(end - 1) / bin_bases {
                    affected.insert(offset + n);
                }
            }
        }
    }
    for id in affected {
        if id < bins.len() && bins[id].contig == bins[offset].contig {
            spools.write(id, event)?;
        }
    }
    Ok(())
}

struct ClipCluster {
    position: usize,
    reads: HashMap<u64, bool>,
    near: HashSet<u64>,
    spanning: HashSet<u64>,
}

const MAX_DEPTH_BINS: usize = 2000;
const MIN_DISPLAY_BIN_BASES: usize = 100;

fn display_width(length: usize) -> usize {
    length.div_ceil(MAX_DEPTH_BINS).max(MIN_DISPLAY_BIN_BASES)
}

struct DepthPart {
    start: usize,
    end: usize,
    depth_bases: u64,
    min_depth: usize,
    max_depth: usize,
    clipped_reads: HashSet<u64>,
}
impl DepthPart {
    fn finish(self) -> DepthBin {
        DepthBin {
            start: self.start,
            end: self.end,
            mean_depth: self.depth_bases as f64 / (self.end - self.start) as f64,
            min_depth: self.min_depth,
            max_depth: self.max_depth,
            clipped_reads: self.clipped_reads.len(),
        }
    }
    fn merge(&mut self, next: Self) {
        self.end = next.end;
        self.depth_bases += next.depth_bases;
        self.min_depth = self.min_depth.min(next.min_depth);
        self.max_depth = self.max_depth.max(next.max_depth);
        self.clipped_reads.extend(next.clipped_reads);
    }
}

fn clip_aligned_position(event: Event, bin: Bin) -> usize {
    let p = event.start as usize;
    if event.kind == CLIP_RIGHT {
        if let Some(length) = bin.circular_length {
            (p + length - 1) % length
        } else {
            p.saturating_sub(1)
        }
    } else {
        p
    }
}

fn add_depth_segment(
    parts: &mut [DepthPart],
    first_display_bin: usize,
    width: usize,
    mut start: usize,
    end: usize,
    depth: usize,
) {
    while start < end {
        let id = start / width;
        let stop = end.min((id + 1) * width);
        let part = &mut parts[id - first_display_bin];
        part.depth_bases += (stop - start) as u64 * depth as u64;
        part.min_depth = part.min_depth.min(depth);
        part.max_depth = part.max_depth.max(depth);
        start = stop;
    }
}

struct BinResult {
    gaps: Vec<(usize, usize)>,
    aligned: usize,
    depth_bases: u64,
    depth_bins: Vec<DepthPart>,
    clips: Vec<ClippingAlarm>,
    paper_clips: Vec<PaperClippingEvent>,
    indels: Vec<IndelEvidence>,
}
fn scan_bin(path: &Path, bin: Bin, c: &ValidationConfig, budget: usize) -> Result<BinResult> {
    let mut deltas: HashMap<usize, i64> = HashMap::new();
    let mut clips = Vec::new();
    let mut indels = Vec::new();
    if path.exists() {
        let mut file = BufReader::new(File::open(path)?);
        while let Some(e) = Event::read(&mut file)? {
            match e.kind {
                COVERAGE => {
                    let start = (e.start as usize).max(bin.start);
                    let end = (e.end as usize).min(bin.end);
                    if start < end {
                        *deltas.entry(start).or_default() += 1;
                        *deltas.entry(end).or_default() -= 1;
                    }
                }
                CLIP_LEFT | CLIP_RIGHT => clips.push(e),
                INSERTION | DELETION => indels.push(e),
                BRIDGE | CIRCULAR_BRIDGE => {}
                _ => anyhow::bail!("invalid validation spool event"),
            }
            ensure!(
                (deltas.len() * 48)
                    .saturating_add((clips.len() + indels.len()) * size_of::<Event>())
                    <= budget,
                "read-validation bin exceeds sparse-event budget; increase memory_gb"
            );
        }
    }
    let mut events: Vec<_> = deltas.into_iter().collect();
    events.sort_unstable_by_key(|e| e.0);
    // Exact clip sites and distinct-read display sets add metadata beyond the
    // raw spool records. Bound that expansion before allocating the sets.
    ensure!(
        events
            .len()
            .saturating_mul(size_of::<(usize, i64)>())
            .saturating_add(clips.len().saturating_mul(512))
            .saturating_add(indels.len().saturating_mul(size_of::<Event>()))
            <= budget,
        "read-validation clip metadata exceeds sparse-event budget; increase memory_gb"
    );
    let width = display_width(bin.contig_length);
    let first_display_bin = bin.start / width;
    let mut depth_bins: Vec<_> = (first_display_bin..bin.end.div_ceil(width))
        .map(|id| DepthPart {
            start: bin.start.max(id * width),
            end: bin.end.min((id + 1) * width),
            depth_bases: 0,
            min_depth: usize::MAX,
            max_depth: 0,
            clipped_reads: HashSet::new(),
        })
        .collect();
    let mut paper_reads: HashMap<usize, HashSet<u64>> = HashMap::new();
    for &clip in &clips {
        let position = clip_aligned_position(clip, bin);
        if position < bin.start || position >= bin.end {
            continue;
        }
        depth_bins[position / width - first_display_bin]
            .clipped_reads
            .insert(clip.read);
        if bin.circular_length.is_none()
            && (position < 100 || position >= bin.contig_length.saturating_sub(100))
        {
            continue;
        }
        paper_reads.entry(position).or_default().insert(clip.read);
    }
    let mut paper_clips: Vec<_> = paper_reads
        .into_iter()
        .map(|(position, reads)| PaperClippingEvent {
            position,
            clipped_reads: reads.len(),
            depth: 0,
            clipping_fraction: 0.0,
            flag: false,
        })
        .collect();
    paper_clips.sort_unstable_by_key(|clip| clip.position);
    let mut paper_index = 0;
    let (mut depth, mut previous, mut aligned, mut depth_bases) = (0i64, bin.start, 0usize, 0u64);
    let mut gaps = Vec::new();
    // The sentinel ensures zero-depth tails also reach the display bins.
    events.push((bin.end, 0));
    for (position, delta) in events {
        if previous < position {
            add_depth_segment(
                &mut depth_bins,
                first_display_bin,
                width,
                previous,
                position,
                depth as usize,
            );
            while paper_index < paper_clips.len() && paper_clips[paper_index].position < position {
                let clip = &mut paper_clips[paper_index];
                clip.depth = depth as usize;
                clip.clipping_fraction = if depth > 0 {
                    clip.clipped_reads as f64 / depth as f64
                } else {
                    0.0
                };
                clip.flag = depth > 10 && clip.clipped_reads >= depth as usize;
                paper_index += 1;
            }
            if depth == 0 {
                gaps.push((previous, position));
            } else {
                aligned += position - previous;
                depth_bases += (position - previous) as u64 * depth as u64;
            }
        }
        depth += delta;
        ensure!(depth >= 0, "negative validation coverage depth");
        previous = position;
    }
    let clip_position = |event: &Event| -> i64 {
        let p = event.start as i64;
        if let Some(length) = bin.circular_length {
            if bin.start == 0 && p > length.saturating_sub(2 * c.clip_tolerance) as i64 {
                return p - length as i64;
            }
            if bin.start != 0 && bin.end == length && p < (2 * c.clip_tolerance) as i64 {
                return p + length as i64;
            }
        }
        p
    };
    clips.sort_unstable_by_key(|e| (clip_position(e), e.read, e.kind));
    let mut clusters: Vec<ClipCluster> = Vec::new();
    let mut i = 0;
    while i < clips.len() {
        let first = clip_position(&clips[i]);
        let mut end = i + 1;
        while end < clips.len()
            && clip_position(&clips[end]) <= first + (2 * c.clip_tolerance) as i64
        {
            end += 1;
        }
        let mut center = clip_position(&clips[i + (end - i) / 2]);
        if let Some(length) = bin.circular_length
            && bin.start == 0
            && bin.end == length
            && center < 0
        {
            center += length as i64;
        }
        let position = usize::try_from(center).unwrap_or(usize::MAX);
        let mut reads = HashMap::new();
        for e in &clips[i..end] {
            reads
                .entry(e.read)
                .and_modify(|confident| *confident |= !e.ambiguous)
                .or_insert(!e.ambiguous);
        }
        if position >= bin.start && position < bin.end && reads.len() >= c.min_clip_reads {
            clusters.push(ClipCluster {
                position,
                near: reads.keys().copied().collect(),
                reads,
                spanning: HashSet::new(),
            });
        }
        i = end;
    }
    if !clusters.is_empty() && path.exists() {
        let mut file = BufReader::new(File::open(path)?);
        while let Some(e) = Event::read(&mut file)? {
            if !matches!(e.kind, COVERAGE | BRIDGE | CIRCULAR_BRIDGE) {
                continue;
            }
            let a = e.start as usize;
            let b = e.end as usize;
            for cluster in &mut clusters {
                let left = cluster.position as i64 - c.clip_tolerance as i64;
                let right = cluster.position as i64 + c.clip_tolerance as i64;
                let near = if let Some(length) = bin.circular_length {
                    [0, -(length as i64), length as i64]
                        .iter()
                        .any(|shift| a as i64 + shift <= right && b as i64 + shift >= left)
                } else {
                    a as i64 <= right && b as i64 >= left
                };
                if e.kind == COVERAGE && near {
                    cluster.near.insert(e.read);
                }
                let spanning = if e.kind == CIRCULAR_BRIDGE {
                    if let Some(length) = bin.circular_length {
                        let offset = (cluster.position + length - a) % length;
                        [offset, offset + length].iter().any(|&position| {
                            if c.clip_tolerance == 0 {
                                position > 0 && position < e.length as usize
                            } else {
                                position >= c.clip_tolerance
                                    && position + c.clip_tolerance <= e.length as usize
                            }
                        })
                    } else {
                        false
                    }
                } else {
                    e.kind == BRIDGE
                        && if c.clip_tolerance == 0 {
                            a < cluster.position && b > cluster.position
                        } else {
                            a as i64 <= left && b as i64 >= right
                        }
                };
                if spanning {
                    cluster.spanning.insert(e.read);
                }
            }
        }
    }
    let alarms = clusters
        .into_iter()
        .filter_map(|cluster| {
            let clipped: Vec<_> = cluster
                .reads
                .iter()
                .filter(|(read, _)| !cluster.spanning.contains(read))
                .collect();
            let n = clipped.len();
            let total = cluster.near.len();
            if n < c.min_clip_reads || n != total || !cluster.spanning.is_empty() {
                return None;
            }
            let ambiguous = clipped.iter().filter(|(_, confident)| !**confident).count();
            Some(ClippingAlarm {
                position: cluster.position,
                clipped_reads: n,
                nearby_reads: total,
                spanning_reads: cluster.spanning.len(),
                clipping_fraction: n as f64 / total as f64,
                ambiguous_clipped_reads: ambiguous,
                uncertain: ambiguous > 0,
            })
        })
        .collect();
    indels.sort_unstable_by_key(|e| (e.kind, e.start, e.end, e.read));
    let mut large = Vec::new();
    let mut i = 0;
    while i < indels.len() {
        let seed = indels[i];
        let mut end = i + 1;
        while end < indels.len()
            && indels[end].kind == seed.kind
            && (indels[end].start as usize).abs_diff(seed.start as usize) <= c.clip_tolerance
            && (indels[end].end as usize).abs_diff(seed.end as usize) <= c.clip_tolerance
        {
            end += 1;
        }
        let mut reads = HashMap::new();
        for e in &indels[i..end] {
            reads
                .entry(e.read)
                .and_modify(|confident| *confident |= !e.ambiguous)
                .or_insert(!e.ambiguous);
        }
        if seed.start as usize >= bin.start && (seed.start as usize) < bin.end {
            let ambiguous = reads.values().filter(|confident| !**confident).count();
            large.push(IndelEvidence {
                kind: if seed.kind == INSERTION {
                    "query_insertion"
                } else {
                    "query_deletion"
                }
                .into(),
                start: seed.start as usize,
                end: seed.end as usize,
                length: seed.length as usize,
                wraps_origin: seed.end < seed.start,
                read_support: reads.len(),
                ambiguous_reads: ambiguous,
                uncertain: reads.len() < 3 || ambiguous > 0,
            });
        }
        i = end;
    }
    paper_clips.retain(|clip| clip.flag);
    Ok(BinResult {
        gaps,
        aligned,
        depth_bases,
        depth_bins,
        clips: alarms,
        paper_clips,
        indels: large,
    })
}

fn finalize_gaps(
    mut intervals: Vec<(usize, usize)>,
    length: usize,
    circular: bool,
    minimum: usize,
) -> Vec<CoverageGap> {
    intervals.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (start, end) in intervals {
        if let Some(last) = merged.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    let mut result = Vec::new();
    if circular && merged.len() > 1 && merged[0].0 == 0 && merged.last().unwrap().1 == length {
        let first = merged.remove(0);
        let last = merged.pop().unwrap();
        let span = length - last.0 + first.1;
        if span > minimum {
            result.push(CoverageGap {
                start: last.0,
                end: first.1,
                length: span,
                wraps_origin: true,
                terminal: false,
            });
        }
    }
    for (start, end) in merged {
        if end - start > minimum {
            result.push(CoverageGap {
                start,
                end,
                length: end - start,
                wraps_origin: false,
                terminal: !circular && (start == 0 || end == length),
            });
        }
    }
    result.sort_unstable_by_key(|gap| gap.start);
    result
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SourceStats {
    reads: usize,
    bases: u64,
}

enum ReadSource<'a> {
    Store(&'a ReadStore),
    Fastx(&'a [PathBuf]),
}
impl ReadSource<'_> {
    /// A fresh scan preserves numeric source-read IDs across reference panels.
    /// No read sketches, quality copies, or genome-sized source cache are made.
    fn for_each_batch(
        &self,
        c: &ValidationConfig,
        mut callback: impl FnMut(usize, &[Vec<u8>]) -> Result<()>,
    ) -> Result<SourceStats> {
        let mut stats = SourceStats::default();
        let mut batch = Vec::new();
        let mut bases = 0usize;
        {
            let mut accept = |sequence: Vec<u8>| -> Result<()> {
                let length = sequence.len();
                ensure!(
                    length <= i32::MAX as usize,
                    "validation source read exceeds mapper coordinate range"
                );
                if !batch.is_empty()
                    && (batch.len() >= if c.paper_mapping { 8192 } else { 1024 }
                        || length > c.batch_bases
                        || bases > c.batch_bases.saturating_sub(length))
                {
                    callback(stats.reads - batch.len(), &batch)?;
                    batch.clear();
                    bases = 0;
                }
                bases += length;
                batch.push(sequence);
                stats.reads = stats
                    .reads
                    .checked_add(1)
                    .context("validation read count overflow")?;
                stats.bases = stats
                    .bases
                    .checked_add(length as u64)
                    .context("validation source base count overflow")?;
                Ok(())
            };
            match self {
                Self::Store(store) => {
                    for id in 0..store.len() {
                        ensure!(
                            store.metadata(id)?.1 <= c.batch_bases,
                            "validation source read exceeds batch base budget"
                        );
                        accept(store.get(id)?.1)?;
                    }
                }
                Self::Fastx(paths) => {
                    for path in *paths {
                        let mut reader = parse_fastx_file(path).with_context(|| {
                            format!("opening validation reads {}", path.display())
                        })?;
                        while let Some(record) = reader.next() {
                            let record =
                                record.with_context(|| format!("parsing {}", path.display()))?;
                            // Needletail's record borrows its input buffer. Copy
                            // only normalized DNA before advancing the reader.
                            ensure!(
                                record.seq().len() <= i32::MAX as usize,
                                "validation source read exceeds mapper coordinate range"
                            );
                            let sequence = record
                                .seq()
                                .iter()
                                .map(|base| match base.to_ascii_uppercase() {
                                    b'A' => b'A',
                                    b'C' => b'C',
                                    b'G' => b'G',
                                    b'T' | b'U' => b'T',
                                    _ => b'N',
                                })
                                .collect();
                            accept(sequence)?;
                        }
                    }
                }
            }
        }
        if !batch.is_empty() {
            callback(stats.reads - batch.len(), &batch)?;
        }
        Ok(stats)
    }
}

/// Standalone FASTA/FASTQ validation without building an assembly ReadStore or
/// sketches. Inputs are streamed again for each bounded reference partition.
pub fn validate_fastx(
    contigs: &[ContigRecord],
    inputs: &[PathBuf],
    c: &ValidationConfig,
    scratch: &Path,
) -> Result<ValidationReport> {
    ensure!(
        !inputs.is_empty(),
        "validation requires at least one reads file"
    );
    let references: Vec<_> = contigs.iter().collect();
    validate_source(
        &references,
        ReadSource::Fastx(inputs),
        c,
        scratch,
        None,
        None,
    )
}

/// Collect small-variant evidence from the same retained alignments as coverage.
/// Used only by standalone diagnostics; assembly validation retains its existing
/// structural-only path and does not allocate variant scratch.
pub(crate) fn validate_fastx_with_variants(
    contigs: &[ContigRecord],
    inputs: &[PathBuf],
    c: &ValidationConfig,
    scratch: &Path,
    out_dir: &Path,
    genes: &[Vec<crate::diagnostics::rp::GeneAnnotation>],
) -> Result<(
    ValidationReport,
    Vec<crate::diagnostics::variants::VariantAssessment>,
)> {
    ensure!(
        !inputs.is_empty(),
        "validation requires at least one reads file"
    );
    let references: Vec<_> = contigs.iter().collect();
    let mut variants = crate::diagnostics::variants::VariantSpools::new(
        scratch,
        out_dir,
        &references,
        c.memory_gb,
    )?;
    let mut pileup = crate::diagnostics::pileup::PileupSpools::new(scratch, out_dir, &references)?;
    let report = validate_source(
        &references,
        ReadSource::Fastx(inputs),
        c,
        scratch,
        Some(&mut variants),
        Some(&mut pileup),
    )?;
    log::info!("Writing position-based read pileup tiles");
    pileup.finish()?;
    // Panel-local primary/MAPQ labels cannot establish global mapping confidence.
    // Preserve the raw evidence, but do not promote it across multiple panels.
    variants.set_mapping_confidence_eligible(report.reference_partitions <= 1);
    log::info!("Summarizing read-supported SNVs and small indels");
    let assessments = variants.finish(&references, genes)?;
    Ok((report, assessments))
}

pub fn validate_assembly(
    contigs: &[ContigRecord],
    store: &ReadStore,
    c: &ValidationConfig,
    scratch: &Path,
) -> Result<ValidationReport> {
    let references: Vec<_> = contigs.iter().collect();
    validate_assembly_refs(&references, store, c, scratch)
}

/// Validate a retained subset without cloning all assembled nucleotide bases.
/// Only the current mapper reference partition materializes sequence copies.
pub fn validate_assembly_refs(
    contigs: &[&ContigRecord],
    store: &ReadStore,
    c: &ValidationConfig,
    scratch: &Path,
) -> Result<ValidationReport> {
    validate_source(contigs, ReadSource::Store(store), c, scratch, None, None)
}

/// Share the mapper configuration with admission regressions so they exercise
/// the production filtering path rather than a separate hand-written policy.
fn validation_mapper(targets: Vec<(String, Vec<u8>)>, c: &ValidationConfig) -> Result<Aligner> {
    let preset = if c.nanopore {
        Preset::MapOnt
    } else {
        Preset::MapHifi
    };
    let mut builder = Aligner::builder(preset).cigar(true);
    if !c.paper_mapping {
        builder = builder.index_max_occ(512);
        if c.nanopore {
            builder = builder.k(15).w(11);
        }
    }
    let mut mapper = builder.from_seqs(targets)?;
    let options = mapper.options_mut();
    if !c.paper_mapping {
        options.flags.insert(AlignFlags::NO_LJOIN);
        options.flags.remove(AlignFlags::NO_DUAL);
    }
    options.filtering.best_n = c.max_secondary_alignments;
    options.filtering.pri_ratio = c.secondary_score_ratio;
    Ok(mapper)
}

fn validate_source(
    contigs: &[&ContigRecord],
    source: ReadSource<'_>,
    c: &ValidationConfig,
    scratch: &Path,
    mut variants: Option<&mut crate::diagnostics::variants::VariantSpools>,
    mut pileup: Option<&mut crate::diagnostics::pileup::PileupSpools>,
) -> Result<ValidationReport> {
    ensure!(
        c.memory_gb > 0 && c.memory_gb <= 1024 && c.batch_bases > 0,
        "validation resource budgets must be positive"
    );
    ensure!(
        c.min_identity.is_finite()
            && (0.0..=1.0).contains(&c.min_identity)
            && c.secondary_score_ratio.is_finite()
            && (0.0..=1.0).contains(&c.secondary_score_ratio)
            && c.max_secondary_alignments >= 0,
        "invalid validation alignment criteria"
    );
    ensure!(
        c.clip_tolerance <= 100
            && c.min_clip_reads > 0
            && c.clip_overhang > 0
            && c.min_zero_gap > 0
            && c.large_indel > 0,
        "invalid structural validation thresholds"
    );
    let memory = c
        .memory_gb
        .checked_mul(1_000_000_000)
        .context("validation memory overflow")?;
    // Standalone diagnostics ranks every placement against the entire assembly
    // and reads the input once. Keep the assembly validator's bounded indexes.
    let standalone_diagnostics = variants.is_some();
    let reference_budget = if standalone_diagnostics {
        usize::MAX
    } else {
        memory / 64
    };
    let metadata_budget = if standalone_diagnostics {
        usize::MAX
    } else {
        memory / 16
    };
    let bin_bases = (memory / 128 / 64).clamp(16 * 1024, 250_000);
    let bin_budget = if standalone_diagnostics {
        usize::MAX
    } else {
        (memory / 16).max(16 * 1024 * 1024)
    };
    fs::create_dir_all(scratch)?;
    if variants.is_some() {
        let (mut begin, mut partitions) = (0, 0);
        while begin < contigs.len() {
            begin = choose_reference_end(
                contigs,
                begin,
                reference_budget,
                metadata_budget,
                bin_bases,
                scratch,
            )?
            .end;
            partitions += 1;
        }
        log::info!(
            "Read-validation plan: all {} contigs in one index; {} complete input scan; {} mapping workers; {} MiB read batches",
            contigs.len(),
            partitions.max(1),
            rayon::current_num_threads(),
            c.batch_bases / (1024 * 1024),
        );
    }
    let mut report = ValidationReport {
        input_reads: 0,
        input_bases: 0,
        assembly_bases: contigs.iter().map(|r| r.sequence.len()).sum(),
        reference_partitions: 0,
        retained_alignments: 0,
        secondary_alignments: 0,
        supplementary_alignments: 0,
        ambiguous_alignments: 0,
        aligned_read_target_pairs: 0,
        alarms_are_confirmed_errors: false,
        assesses_strain_phasing: false,
        coverage_policy: format!(
            "Exact CIGAR M/=/X-aligned bases from all retained qualifying mappings, unioned per source-read/target. Conservative clipping alarms require independent read evidence and bridge rescue. Paper-inspired clipping uses exact aligned-side clip positions and distinct-read depth, excludes linear terminal 100 bp and artificial circular-copy ends, and retains only sites with depth > 10 and clipping fraction >= 1; all clipped-read counts remain summarized in display bins. This is not an exact reproduction of alignment-record pileups. Alarms are not confirmed assembly errors. Mapper secondary/parent score ratio: {}; secondary cap: {}. The mapper retains its native near-score exceptions. {}",
            c.secondary_score_ratio,
            c.max_secondary_alignments,
            if standalone_diagnostics {
                "All references share one index, so primary/secondary labels and MAPQ are ranked against the complete assembly"
            } else {
                "Primary labels and MAPQ are local to each reference partition, not globally ranked across partitions"
            }
        ),
        config: c.clone(),
        contigs: contigs
            .iter()
            .map(|r| ContigValidation {
                id: r.id.clone(),
                length: r.sequence.len(),
                circular: r.circular,
                aligned_bases: 0,
                mean_depth: 0.0,
                depth_bins: Vec::new(),
                zero_coverage_gaps: Vec::new(),
                clipping_alarms: Vec::new(),
                paper_clipping_events: Vec::new(),
                large_indels: Vec::new(),
            })
            .collect(),
    };
    let mut source_stats: Option<SourceStats> = None;
    let mut begin = 0;
    while begin < contigs.len() {
        let partition_started = Instant::now();
        let mut index_elapsed = Duration::ZERO;
        let mut input_loop_elapsed = Duration::ZERO;
        let mut parallel_elapsed = Duration::ZERO;
        let mut deposit_elapsed = Duration::ZERO;
        let mut mapping_worker_elapsed = Duration::ZERO;
        let mut evidence_worker_elapsed = Duration::ZERO;
        let plan = choose_reference_end(
            contigs,
            begin,
            reference_budget,
            metadata_budget,
            bin_bases,
            scratch,
        )?;
        let end = plan.end;
        let reference_bases = plan.indexed_bases;
        ensure!(
            !standalone_diagnostics || end == contigs.len(),
            "diagnostic reference exceeds the mapper's target-count or index-coordinate range"
        );
        report.reference_partitions += 1;
        if standalone_diagnostics {
            log::info!(
                "Preparing global read-mapping index: {} contigs, {} indexed bases",
                end - begin,
                reference_bases,
            );
        } else {
            log::info!(
                "Read-validation reference partition {}: contigs {}..{}, {} indexed bases, {} bins, {} estimated metadata/buffer bytes",
                report.reference_partitions,
                begin,
                end,
                reference_bases,
                plan.bins,
                plan.estimated_metadata_bytes
            );
        }
        let temporary = tempfile::Builder::new()
            .prefix("read-qc-")
            .tempdir_in(scratch)?;
        let mut bins = Vec::with_capacity(plan.bins);
        let mut offsets = Vec::with_capacity(end - begin);
        let mut targets = Vec::with_capacity(end - begin);
        for (id, contig) in contigs.iter().enumerate().take(end).skip(begin) {
            offsets.push(bins.len());
            for start in (0..contig.sequence.len()).step_by(bin_bases) {
                bins.push(Bin {
                    contig: id,
                    start,
                    end: (start + bin_bases).min(contig.sequence.len()),
                    contig_length: contig.sequence.len(),
                    circular_length: contig.circular.then_some(contig.sequence.len()),
                });
            }
            let sequence = if contig.circular {
                contig.sequence.repeat(2)
            } else {
                contig.sequence.clone()
            };
            targets.push((format!("qc_target_{id:020}"), sequence));
        }
        let mut spools = if standalone_diagnostics {
            Spools::diagnostics(temporary.path(), bins.len())
        } else {
            Spools::new(temporary.path(), bins.len())
        };
        if reference_bases > 0 {
            let mapper = validation_mapper(targets, c)?;
            index_elapsed = partition_started.elapsed();
            log::info!(
                "Read-validation partition {}: index ready; {} mapping workers; {:.3}s reference preparation/index build",
                report.reference_partitions,
                rayon::current_num_threads(),
                index_elapsed.as_secs_f64()
            );
            let collect_variants = variants.is_some();
            let collect_pileup = pileup.is_some();
            let input_loop_started = Instant::now();
            let mut last_progress = Instant::now();
            let stats = source.for_each_batch(c, |first, batch| {
                let parallel_started = Instant::now();
                let evidence: Vec<_> = batch
                    .par_iter()
                    .enumerate()
                    .map(|(local, sequence)| {
                        query_evidence(
                            &mapper,
                            first + local,
                            sequence,
                            contigs,
                            begin,
                            end,
                            c,
                            collect_variants,
                            collect_pileup,
                        )
                    })
                    .collect();
                parallel_elapsed += parallel_started.elapsed();
                let deposit_started = Instant::now();
                for (local, result) in evidence.into_iter().enumerate() {
                    mapping_worker_elapsed += result.mapping_elapsed;
                    evidence_worker_elapsed += result.evidence_elapsed;
                    report.retained_alignments += result.alignments as u64;
                    report.secondary_alignments += result.secondary as u64;
                    report.supplementary_alignments += result.supplementary as u64;
                    report.ambiguous_alignments += result.ambiguous as u64;
                    report.aligned_read_target_pairs += result.targets.len() as u64;
                    if let Some(spools) = pileup.as_deref_mut() {
                        for (target, record) in &result.pileup {
                            spools.deposit(*target, record)?;
                        }
                    }
                    for target in result.targets {
                        if let (Some(spools), Some(evidence)) =
                            (variants.as_deref_mut(), target.variants.as_ref())
                        {
                            spools.deposit(first + local, target.target, evidence)?;
                        }
                        let offset = offsets[target.target - begin];
                        let length = contigs[target.target].sequence.len();
                        let halo = 2 * c.clip_tolerance;
                        for (start, end, ambiguous) in merge_coverage(&target.intervals) {
                            deposit(
                                &mut spools,
                                &bins,
                                offset,
                                bin_bases,
                                length,
                                Event {
                                    read: (first + local) as u64,
                                    start: start as u32,
                                    end: end as u32,
                                    length: 0,
                                    kind: COVERAGE,
                                    ambiguous,
                                },
                                halo,
                            )?;
                        }
                        for (start, end, ambiguous) in target.bridges {
                            deposit(
                                &mut spools,
                                &bins,
                                offset,
                                bin_bases,
                                length,
                                Event {
                                    read: (first + local) as u64,
                                    start: start as u32,
                                    end: end as u32,
                                    length: 0,
                                    kind: BRIDGE,
                                    ambiguous,
                                },
                                halo,
                            )?;
                        }
                        for event in target.events {
                            deposit(&mut spools, &bins, offset, bin_bases, length, event, halo)?;
                        }
                    }
                }
                deposit_elapsed += deposit_started.elapsed();
                if (first + batch.len()) / 10000 != first / 10000 {
                    log::debug!(
                        "Read-validation partition {}: mapped {} source reads",
                        report.reference_partitions,
                        first + batch.len()
                    );
                }
                if last_progress.elapsed() >= Duration::from_secs(30) {
                    log::info!(
                        "Read mapping: {} source reads processed in {:.1}s",
                        first + batch.len(),
                        input_loop_started.elapsed().as_secs_f64()
                    );
                    last_progress = Instant::now();
                }
                Ok(())
            })?;
            input_loop_elapsed = input_loop_started.elapsed();
            log::info!(
                "Read mapping complete: {} source reads, {:.3} Gbases in {:.1}s",
                stats.reads,
                stats.bases as f64 / 1e9,
                input_loop_elapsed.as_secs_f64()
            );
            if let Some(previous) = source_stats {
                ensure!(
                    stats == previous,
                    "validation read inputs changed between reference partitions"
                );
            } else {
                source_stats = Some(stats);
                report.input_reads = stats.reads;
                report.input_bases = stats.bases;
            }
        }
        let reduction_started = Instant::now();
        let files = spools.finish()?;
        let mut all_gaps: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
        let mut depth_bases: HashMap<usize, u64> = HashMap::new();
        let mut pending_depth: Option<(usize, DepthPart)> = None;
        let wave = if standalone_diagnostics {
            rayon::current_num_threads().saturating_mul(2).max(1)
        } else {
            1
        };
        for (chunk, bin_chunk) in bins.chunks(wave).enumerate() {
            let first = chunk * wave;
            let results: Vec<_> = if standalone_diagnostics {
                bin_chunk
                    .par_iter()
                    .copied()
                    .enumerate()
                    .map(|(local, bin)| scan_bin(&files[first + local], bin, c, bin_budget))
                    .collect::<Result<_>>()?
            } else {
                vec![scan_bin(&files[first], bin_chunk[0], c, bin_budget)?]
            };
            // Reduce bins in coordinate order, preserving display-bin joins,
            // gap merging and every existing clipping/coverage tie rule.
            for (bin, result) in bin_chunk.iter().zip(results) {
                for part in result.depth_bins {
                    if let Some((id, previous)) = &mut pending_depth
                        && *id == bin.contig
                        && previous.start / display_width(bin.contig_length)
                            == part.start / display_width(bin.contig_length)
                    {
                        previous.merge(part);
                    } else {
                        if let Some((id, previous)) = pending_depth.take() {
                            report.contigs[id].depth_bins.push(previous.finish());
                        }
                        pending_depth = Some((bin.contig, part));
                    }
                }
                let contig = &mut report.contigs[bin.contig];
                contig.paper_clipping_events.extend(result.paper_clips);
                contig.aligned_bases += result.aligned;
                contig.clipping_alarms.extend(result.clips);
                contig.large_indels.extend(result.indels);
                all_gaps.entry(bin.contig).or_default().extend(result.gaps);
                *depth_bases.entry(bin.contig).or_default() += result.depth_bases;
            }
        }
        if let Some((id, previous)) = pending_depth {
            report.contigs[id].depth_bins.push(previous.finish());
        }
        for (id, contig) in report.contigs.iter_mut().enumerate().take(end).skip(begin) {
            contig.zero_coverage_gaps = finalize_gaps(
                all_gaps.remove(&id).unwrap_or_default(),
                contig.length,
                contig.circular,
                c.min_zero_gap,
            );
            contig.mean_depth = if contig.length == 0 {
                0.0
            } else {
                depth_bases.remove(&id).unwrap_or(0) as f64 / contig.length as f64
            };
            contig.clipping_alarms.sort_unstable_by_key(|a| a.position);
            contig
                .clipping_alarms
                .dedup_by(|a, b| a.position.abs_diff(b.position) <= c.clip_tolerance);
        }
        log::info!(
            "Read-validation partition {} timing: total {:.3}s; reference/index {:.3}s; input/decompression/other {:.3}s; parallel mapping+evidence {:.3}s; serial evidence deposit {:.3}s; coverage/clipping reduction {:.3}s; summed worker mapping {:.3}s, evidence construction {:.3}s (worker sums overlap, not additional wall time)",
            report.reference_partitions,
            partition_started.elapsed().as_secs_f64(),
            index_elapsed.as_secs_f64(),
            input_loop_elapsed
                .saturating_sub(parallel_elapsed + deposit_elapsed)
                .as_secs_f64(),
            parallel_elapsed.as_secs_f64(),
            deposit_elapsed.as_secs_f64(),
            reduction_started.elapsed().as_secs_f64(),
            mapping_worker_elapsed.as_secs_f64(),
            evidence_worker_elapsed.as_secs_f64(),
        );
        begin = end;
    }
    if source_stats.is_none() {
        let stats = source.for_each_batch(c, |_, _| Ok(()))?;
        report.input_reads = stats.reads;
        report.input_bases = stats.bases;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn config() -> ValidationConfig {
        ValidationConfig {
            min_identity: 0.0,
            min_alignment: 0,
            clip_overhang: 1,
            clip_tolerance: 0,
            min_clip_reads: 11,
            ..ValidationConfig::default()
        }
    }

    fn contig(length: usize, circular: bool) -> ContigRecord {
        ContigRecord {
            id: "test".into(),
            sequence: vec![b'A'; length],
            coverage: 0.0,
            circular,
        }
    }

    fn mapping(
        cigar: &str,
        target_start: usize,
        target_len: usize,
        query_start: usize,
        query_end: usize,
        strand: Strand,
    ) -> Mapping {
        let operations = cigar_ops(cigar).unwrap();
        let target_end = target_start
            + operations
                .iter()
                .filter(|(_, op)| matches!(*op, b'M' | b'=' | b'X' | b'D'))
                .map(|(n, _)| n)
                .sum::<usize>();
        let matches = operations
            .iter()
            .filter(|(_, op)| matches!(*op, b'M' | b'='))
            .map(|(n, _)| n)
            .sum();
        Mapping {
            target_name: Arc::from("test"),
            target_id: 0,
            target_len,
            target_start,
            target_end,
            query_start,
            query_end,
            strand,
            mapq: 60,
            is_primary: true,
            is_supplementary: false,
            is_zdrop_rescued: false,
            is_spliced: false,
            trans_strand: None,
            matches,
            block_len: operations.iter().map(|(n, _)| n).sum(),
            edit_distance: 0,
            cigar: Some(cigar.into()),
            cigar_ops: None,
            full_cigar: None,
            cs: None,
            md: None,
            score: 100,
            divergence: 0.0,
            sa_tag: None,
        }
    }

    fn event(read: u64, start: usize, end: usize, kind: u8) -> Event {
        Event {
            read,
            start: start as u32,
            end: end as u32,
            length: 1,
            kind,
            ambiguous: false,
        }
    }

    fn scan(events: &[Event], length: usize, circular: bool, c: &ValidationConfig) -> BinResult {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.bin");
        let mut file = File::create(&path).unwrap();
        for event in events {
            file.write_all(&event.bytes()).unwrap();
        }
        drop(file);
        scan_bin(
            &path,
            Bin {
                contig: 0,
                start: 0,
                end: length,
                contig_length: length,
                circular_length: circular.then_some(length),
            },
            c,
            64 * 1024 * 1024,
        )
        .unwrap()
    }

    #[test]
    fn diagnostic_secondary_admission_drops_weak_homolog_but_keeps_equal_best_ties() {
        // Independent random reference DNA avoids low-complexity mapper failure.
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let reference: Vec<_> = (0..12_000)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                b"ACGT"[((state >> 17) & 3) as usize]
            })
            .collect();
        let mut weaker = reference.clone();
        for p in (50..weaker.len()).step_by(50) {
            weaker[p] = if weaker[p] == b'A' { b'C' } else { b'A' };
        }
        let targets = vec![
            ("exact_a".into(), reference.clone()),
            ("exact_b".into(), reference.clone()),
            ("weaker".into(), weaker),
        ];
        let broad = validation_mapper(targets.clone(), &config())
            .unwrap()
            .map_seq("admission_read", &reference);
        assert!(
            broad
                .mappings
                .iter()
                .any(|m| m.target_id == 2 && !m.is_primary),
            "broad admission did not retain the weaker homolog: {:?}",
            broad
                .mappings
                .iter()
                .map(|m| (m.target_id, m.is_primary, m.score))
                .collect::<Vec<_>>()
        );
        let strict_config = ValidationConfig::paper_diagnostics(false, 8);
        let strict = validation_mapper(targets, &strict_config)
            .unwrap()
            .map_seq("admission_read", &reference);
        assert!(strict.mappings.iter().any(|m| m.target_id == 0));
        assert!(strict.mappings.iter().any(|m| m.target_id == 1));
        assert!(
            strict.mappings.iter().any(|m| !m.is_primary),
            "equally scoring secondary must remain available"
        );
        assert!(
            !strict.mappings.iter().any(|m| m.target_id == 2),
            "weak homolog survived score-ratio admission: {:?}",
            strict
                .mappings
                .iter()
                .map(|m| (m.target_id, m.is_primary, m.score))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn standalone_diagnostics_indexes_the_complete_assembly_and_ranks_globally() {
        // Two mostly ambiguous 8 Mb contigs exceed the old 15.625 Mb reference
        // cap at memory_gb=1, while keeping the actual seed/index work small.
        let mut state = 0x243f_6a88_85a3_08d3_u64;
        let read: Vec<_> = (0..12_000)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                b"ACGT"[((state >> 17) & 3) as usize]
            })
            .collect();
        let mut exact = vec![b'N'; 8_000_000];
        exact[..read.len()].copy_from_slice(&read);
        let mut weak = exact.clone();
        for position in (50..read.len()).step_by(50) {
            weak[position] = if weak[position] == b'A' { b'C' } else { b'A' };
        }
        let contigs = vec![
            ContigRecord {
                id: "exact".into(),
                sequence: exact,
                coverage: 0.0,
                circular: false,
            },
            ContigRecord {
                id: "weak".into(),
                sequence: weak,
                coverage: 0.0,
                circular: false,
            },
        ];
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("reads.fasta");
        let mut fasta = b">read\n".to_vec();
        fasta.extend_from_slice(&read);
        fasta.push(b'\n');
        fs::write(&input, fasta).unwrap();
        let config = ValidationConfig::paper_diagnostics(false, 1);
        let (global, _) = validate_fastx_with_variants(
            &contigs,
            &[input.clone()],
            &config,
            dir.path(),
            dir.path(),
            &[vec![], vec![]],
        )
        .unwrap();
        assert_eq!(global.reference_partitions, 1);
        assert_eq!((global.input_reads, global.input_bases), (1, 12_000));
        assert_eq!(global.retained_alignments, 1);
        assert_eq!(global.contigs[0].aligned_bases, read.len());
        assert_eq!(global.contigs[1].aligned_bases, 0);

        // Structural validation still honors its reference budget. Separate
        // indexes admit the weaker homolog as another panel-local primary.
        let partitioned = validate_fastx(&contigs, &[input], &config, dir.path()).unwrap();
        assert_eq!(partitioned.reference_partitions, 2);
        assert_eq!(partitioned.input_reads, 1);
        assert_eq!(partitioned.retained_alignments, 2);
        assert!(partitioned.contigs[1].aligned_bases > 0);
    }

    #[test]
    fn diagnostic_admission_preserves_independently_mapped_supplementary_segments() {
        let mut state = 0xa076_1d64_78bd_642f_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            b"ACGT"[((state >> 17) & 3) as usize]
        };
        let left: Vec<_> = (0..6_000).map(|_| next()).collect();
        let right: Vec<_> = (0..6_000).map(|_| next()).collect();
        let mut query = left.clone();
        query.extend_from_slice(&right);
        let mapper = validation_mapper(
            vec![("left".into(), left), ("right".into(), right)],
            &ValidationConfig::paper_diagnostics(false, 8),
        )
        .unwrap();
        let result = mapper.map_seq("split_read", &query);
        assert!(
            result
                .mappings
                .iter()
                .any(|m| m.target_id == 0 && m.is_primary)
        );
        assert!(
            result
                .mappings
                .iter()
                .any(|m| m.target_id == 1 && m.is_primary)
        );
        assert!(
            result.mappings.iter().any(|m| m.is_supplementary),
            "split read lost supplementary placement"
        );
    }

    #[test]
    fn paper_mapping_uses_native_preset_geometry_and_flags() {
        let mut state = 0x6a09_e667_f3bc_c909_u64;
        let sequence: Vec<_> = (0..4096)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                b"ACGT"[((state >> 17) & 3) as usize]
            })
            .collect();
        let target = vec![("reference".into(), sequence)];
        let hifi = validation_mapper(
            target.clone(),
            &ValidationConfig::paper_diagnostics(false, 8),
        )
        .unwrap();
        let native_hifi = Aligner::builder(Preset::MapHifi)
            .cigar(true)
            .from_seqs(target.clone())
            .unwrap();
        assert_eq!((hifi.index().kmer_size, hifi.index().window_size), (19, 19));
        assert_eq!(hifi.options().flags, native_hifi.options().flags);
        assert!(!hifi.options().flags.contains(AlignFlags::NO_LJOIN));
        assert_eq!(hifi.options().seeding.min_mid_occ, 50);
        assert_eq!(hifi.options().seeding.max_mid_occ, 500);
        assert_eq!(
            hifi.options().seeding.mid_occ,
            native_hifi.options().seeding.mid_occ
        );
        let ont = validation_mapper(
            target.clone(),
            &ValidationConfig::paper_diagnostics(true, 8),
        )
        .unwrap();
        let native_ont = Aligner::builder(Preset::MapOnt)
            .cigar(true)
            .from_seqs(target.clone())
            .unwrap();
        assert_eq!((ont.index().kmer_size, ont.index().window_size), (15, 10));
        assert_eq!(ont.options().flags, native_ont.options().flags);
        let legacy_ont = validation_mapper(
            target,
            &ValidationConfig {
                nanopore: true,
                ..ValidationConfig::default()
            },
        )
        .unwrap();
        assert_eq!(
            (legacy_ont.index().kmer_size, legacy_ont.index().window_size),
            (15, 11)
        );
        assert!(legacy_ont.options().flags.contains(AlignFlags::NO_LJOIN));
    }

    #[test]
    fn paper_mapping_keeps_repetitive_reference_seeds_for_native_query_time_filtering() {
        use crate::mapper::align::sketch::sketch_sequence;
        let mut state = 0xbb67_ae85_84ca_a73b_u64;
        let motif: Vec<_> = (0..512)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                b"ACGT"[((state >> 17) & 3) as usize]
            })
            .collect();
        let mut minis = Vec::new();
        sketch_sequence(&motif, motif.len(), 19, 19, 0, false, &mut minis);
        let hash = minis[minis.len() / 2].x >> 8;
        let reference = vec![("repeat".into(), motif.repeat(600))];
        let paper = validation_mapper(
            reference.clone(),
            &ValidationConfig::paper_diagnostics(false, 8),
        )
        .unwrap();
        let legacy = validation_mapper(reference, &ValidationConfig::default()).unwrap();
        assert!(paper.index().get(hash).unwrap().len() > 512);
        assert!(legacy.index().get(hash).is_none());
        assert!((50..=500).contains(&paper.options().seeding.mid_occ));
    }

    #[test]
    fn paper_secondary_admission_caps_five_ties_without_requiring_unique_mapping() {
        let mut state = 0xd1b5_4a32_d192_ed03_u64;
        let sequence: Vec<_> = (0..12_000)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                b"ACGT"[((state >> 17) & 3) as usize]
            })
            .collect();
        let targets: Vec<_> = (0..8)
            .map(|id| (format!("identical_{id}"), sequence.clone()))
            .collect();
        let paper = validation_mapper(
            targets.clone(),
            &ValidationConfig::paper_diagnostics(false, 8),
        )
        .unwrap()
        .map_seq("repeat_read", &sequence);
        let broad = validation_mapper(targets, &config())
            .unwrap()
            .map_seq("repeat_read", &sequence);
        assert_eq!(paper.mappings.iter().filter(|m| !m.is_primary).count(), 5);
        assert_eq!(paper.mappings.iter().filter(|m| m.is_primary).count(), 1);
        assert_eq!(broad.mappings.iter().filter(|m| !m.is_primary).count(), 7);
        assert!(
            paper.mappings.iter().all(|m| m.mapq < 10),
            "equal-best alternatives must remain labelled ambiguous"
        );
    }

    #[test]
    fn paper_score_ratio_preserves_native_near_score_exception() {
        use crate::mapper::align::filter::{FilterParams, check_secondary_filter};
        let mapper = validation_mapper(
            vec![(
                "reference".into(),
                b"ACGTTGCAACGTAGCTCGATCGATCGTAGCTAGCATCGATCGATCGATCGTAGCATCGATCGATCGATC".to_vec(),
            )],
            &ValidationConfig::paper_diagnostics(false, 8),
        )
        .unwrap();
        let params = FilterParams::new(mapper.options(), mapper.index());
        let near =
            check_secondary_filter(1_000 - params.min_diff, false, 1_000, false, &params, false);
        assert!(!near.passes_ratio && near.passes_min_diff && near.passes);
        let weak =
            check_secondary_filter(999 - params.min_diff, false, 1_000, false, &params, false);
        assert!(!weak.passes);
        // The public structural-only default retains its original admission.
        assert_eq!(ValidationConfig::default().secondary_score_ratio, 0.0);
        assert_eq!(ValidationConfig::default().max_secondary_alignments, 64);
    }

    #[test]
    fn pileup_capture_preserves_scientific_evidence_and_mapping_roles() {
        let target = contig(2000, false);
        let sequence = vec![b'A'; 1000];
        let mut supplementary = mapping("700M", 200, 2000, 100, 800, Strand::Reverse);
        supplementary.is_supplementary = true;
        let mut secondary = mapping("700M", 300, 2000, 100, 800, Strand::Forward);
        secondary.is_primary = false;
        secondary.mapq = 0;
        let mappings = vec![
            supplementary,
            secondary,
            mapping("699M", 200, 2000, 100, 800, Strand::Forward),
        ];
        let run = |capture| {
            mapping_evidence_impl(
                7,
                &sequence,
                &[&target],
                0,
                1,
                &config(),
                mappings.clone(),
                false,
                capture,
            )
        };
        let enabled = run(true);
        let disabled = run(false);
        assert!(disabled.pileup.is_empty());
        assert_eq!(enabled.alignments, 2);
        assert_eq!(
            (
                enabled.alignments,
                enabled.secondary,
                enabled.supplementary,
                enabled.ambiguous
            ),
            (
                disabled.alignments,
                disabled.secondary,
                disabled.supplementary,
                disabled.ambiguous
            )
        );
        assert_eq!(enabled.targets[0].intervals, disabled.targets[0].intervals);
        assert_eq!(enabled.targets[0].bridges, disabled.targets[0].bridges);
        assert_eq!(
            enabled.targets[0]
                .events
                .iter()
                .map(|e| e.bytes())
                .collect::<Vec<_>>(),
            disabled.targets[0]
                .events
                .iter()
                .map(|e| e.bytes())
                .collect::<Vec<_>>()
        );
        let reverse = &enabled.pileup[0].1;
        assert_eq!((reverse.read, reverse.start, reverse.end), (7, 200, 900));
        assert_eq!((reverse.left_clip, reverse.right_clip), (200, 100));
        assert!(reverse.reverse && reverse.supplementary && !reverse.secondary);
        let forward = &enabled.pileup[1].1;
        assert_eq!((forward.left_clip, forward.right_clip), (100, 200));
        assert!(forward.secondary && forward.mapq == 0);
    }

    #[test]
    fn pileup_circle_copies_merge_valid_clips_but_keep_distinct_placements() {
        let target = contig(1000, true);
        let sequence = vec![b'A'; 1000];
        let mut artificial = mapping("500M", 0, 2000, 100, 600, Strand::Forward);
        artificial.is_primary = false;
        artificial.mapq = 0;
        let interior = mapping("500M", 1000, 2000, 100, 600, Strand::Forward);
        let run = |mappings| {
            mapping_evidence_impl(
                9,
                &sequence,
                &[&target],
                0,
                1,
                &config(),
                mappings,
                false,
                true,
            )
        };
        for mappings in [
            vec![artificial.clone(), interior.clone()],
            vec![interior.clone(), artificial.clone()],
        ] {
            let result = run(mappings);
            assert_eq!(result.alignments, 2);
            assert_eq!(result.pileup.len(), 1);
            let stored = &result.pileup[0].1;
            assert_eq!(
                (
                    stored.start,
                    stored.end,
                    stored.left_clip,
                    stored.right_clip
                ),
                (0, 500, 100, 400)
            );
            assert!(!stored.secondary && stored.mapq == 60);
        }
        assert_eq!(
            run(vec![artificial.clone(), artificial.clone()])
                .pileup
                .len(),
            2
        );
        let different_path = mapping("250M1I1D249M", 1000, 2000, 100, 600, Strand::Forward);
        assert_eq!(run(vec![artificial, different_path]).pileup.len(), 2);
        let crossing = run(vec![mapping("200M", 900, 2000, 100, 300, Strand::Forward)]);
        let stored = &crossing.pileup[0].1;
        assert_eq!((stored.start, stored.end), (900, 1100));
        assert_eq!((stored.left_clip, stored.right_clip), (100, 700));
        let index_end = run(vec![mapping("500M", 1500, 2000, 100, 600, Strand::Forward)]);
        assert_eq!(index_end.pileup[0].1.right_clip, 0);
    }

    #[test]
    fn pileup_does_not_turn_a_zero_reference_span_into_an_export_error() {
        let target = contig(1000, false);
        let result = mapping_evidence_impl(
            0,
            &[b'A'; 100],
            &[&target],
            0,
            1,
            &config(),
            [mapping("100I", 500, 1000, 0, 100, Strand::Forward)],
            false,
            true,
        );
        assert_eq!(result.alignments, 1);
        assert!(result.pileup.is_empty());
    }

    #[test]
    fn optional_variant_hook_uses_only_accepted_alignments_without_changing_coverage() {
        let temporary = tempfile::tempdir().unwrap();
        let target = contig(100, false);
        let references = [&target];
        let mut spools = crate::diagnostics::variants::VariantSpools::new(
            temporary.path(),
            temporary.path(),
            &references,
            1,
        )
        .unwrap();
        let mut sequence = vec![b'A'; 100];
        sequence[50] = b'G';
        for id in 0..10 {
            let enabled = mapping_evidence_impl(
                id,
                &sequence,
                &references,
                0,
                1,
                &config(),
                [
                    mapping("100M", 0, 100, 0, 100, Strand::Forward),
                    // Inconsistent consumed query length: the outer validator must
                    // reject this placement before it reaches the variant engine.
                    mapping("99M", 0, 100, 0, 100, Strand::Forward),
                ],
                true,
                false,
            );
            let disabled = mapping_evidence(
                id,
                &sequence,
                &references,
                0,
                1,
                &config(),
                [mapping("100M", 0, 100, 0, 100, Strand::Forward)],
            );
            assert_eq!(enabled.alignments, 1);
            assert_eq!(enabled.targets[0].intervals, disabled.targets[0].intervals);
            assert!(disabled.targets[0].variants.is_none());
            spools
                .deposit(id, 0, enabled.targets[0].variants.as_ref().unwrap())
                .unwrap();
        }
        let result = spools.finish(&references, &[]).unwrap();
        assert_eq!(result[0].unsupported_snvs, 1);
        assert_eq!(result[0].sites[0].position, 50);
        assert_eq!(result[0].sites[0].alternate_reads, 10);
    }

    #[test]
    fn unsupported_gap_threshold_is_strict_and_circular_gaps_join() {
        let gaps = finalize_gaps(vec![(100, 1100), (1500, 2501)], 3000, false, 1000);
        assert_eq!(gaps.len(), 1);
        assert_eq!((gaps[0].start, gaps[0].length), (1500, 1001));
        let gaps = finalize_gaps(vec![(0, 501), (2500, 3000)], 3000, true, 1000);
        assert_eq!(gaps.len(), 1);
        assert_eq!(
            (gaps[0].start, gaps[0].end, gaps[0].length),
            (2500, 501, 1001)
        );
        assert!(gaps[0].wraps_origin);
        assert!(!gaps[0].terminal);
        assert!(finalize_gaps(vec![(0, 1001)], 3000, false, 1000)[0].terminal);
    }

    #[test]
    fn cigar_deletion_does_not_fill_unsupported_target_bases() {
        let target = contig(1021, false);
        let evidence = mapping_evidence(
            0,
            &[b'A'; 20],
            &[&target],
            0,
            1,
            &config(),
            vec![mapping("10M1001D10M", 0, 1021, 0, 20, Strand::Forward)],
        );
        assert_eq!(evidence.alignments, 1);
        let intervals = merge_coverage(&evidence.targets[0].intervals);
        assert_eq!(intervals, vec![(0, 10, false), (1011, 1021, false)]);
        let events: Vec<_> = intervals
            .into_iter()
            .map(|(a, b, _)| event(0, a, b, COVERAGE))
            .collect();
        let result = scan(&events, 1021, false, &config());
        assert_eq!(result.aligned, 20);
        assert_eq!(result.gaps, vec![(10, 1011)]);
        assert_eq!(
            finalize_gaps(result.gaps, 1021, false, 1000)[0].length,
            1001
        );
    }

    #[test]
    fn secondary_supplementary_and_circle_copies_do_not_double_count_one_read() {
        let target = contig(1000, true);
        let first = mapping("600M", 800, 2000, 0, 600, Strand::Forward);
        let mut secondary = first.clone();
        secondary.is_primary = false;
        secondary.mapq = 0;
        let mut supplementary = mapping("600M", 100, 2000, 0, 600, Strand::Forward);
        supplementary.is_supplementary = true;
        let evidence = mapping_evidence(
            0,
            &[b'A'; 600],
            &[&target],
            0,
            1,
            &config(),
            vec![first, secondary, supplementary],
        );
        assert_eq!((evidence.secondary, evidence.supplementary), (1, 1));
        let intervals = merge_coverage(&evidence.targets[0].intervals);
        let events: Vec<_> = intervals
            .into_iter()
            .map(|(a, b, _)| event(0, a, b, COVERAGE))
            .collect();
        let result = scan(&events, 1000, true, &config());
        assert_eq!(result.aligned, 900);
        assert_eq!(result.depth_bases, 900);
        assert!(result.depth_bins.iter().all(|part| part.max_depth <= 1));
    }

    #[test]
    fn reverse_strand_overhangs_follow_reference_orientation() {
        let target = contig(2000, false);
        let evidence = mapping_evidence(
            7,
            &[b'A'; 1000],
            &[&target],
            0,
            1,
            &config(),
            vec![mapping("700M", 500, 2000, 100, 800, Strand::Reverse)],
        );
        let clips: Vec<_> = evidence.targets[0]
            .events
            .iter()
            .filter(|e| matches!(e.kind, CLIP_LEFT | CLIP_RIGHT))
            .map(|e| (e.start, e.length, e.kind))
            .collect();
        assert_eq!(clips, vec![(500, 200, CLIP_LEFT), (1200, 100, CLIP_RIGHT)]);
    }

    #[test]
    fn circle_copy_ends_do_not_create_clips_but_internal_seam_can() {
        let target = contig(1000, true);
        for (start, forbidden) in [(0, CLIP_LEFT), (1500, CLIP_RIGHT)] {
            let evidence = mapping_evidence(
                0,
                &[b'A'; 700],
                &[&target],
                0,
                1,
                &config(),
                vec![mapping("500M", start, 2000, 100, 600, Strand::Forward)],
            );
            assert!(
                !evidence.targets[0]
                    .events
                    .iter()
                    .any(|e| e.kind == forbidden)
            );
        }
        let evidence = mapping_evidence(
            0,
            &[b'A'; 700],
            &[&target],
            0,
            1,
            &config(),
            vec![mapping("500M", 1000, 2000, 100, 600, Strand::Forward)],
        );
        assert!(
            evidence.targets[0]
                .events
                .iter()
                .any(|e| e.kind == CLIP_LEFT && e.start == 0)
        );
    }

    #[test]
    fn depth_bins_retain_zero_minimum_and_distinct_clip_counts() {
        let events = vec![
            event(0, 10, 190, COVERAGE),
            event(1, 50, 150, COVERAGE),
            event(0, 100, 100, CLIP_RIGHT),
            event(0, 100, 100, CLIP_RIGHT),
        ];
        let result = scan(&events, 200, false, &config());
        let bins: Vec<_> = result
            .depth_bins
            .into_iter()
            .map(DepthPart::finish)
            .collect();
        assert_eq!(bins.len(), 2);
        assert_eq!((bins[0].start, bins[0].end), (0, 100));
        assert_eq!((bins[0].min_depth, bins[0].max_depth), (0, 2));
        assert!((bins[0].mean_depth - 1.4).abs() < 1e-12);
        assert_eq!(bins[0].clipped_reads, 1);
        assert_eq!(bins[1].clipped_reads, 0);
        assert!(result.paper_clips.is_empty());
        for length in [1usize, 1000, 5_000_000, 500_000_000] {
            assert!(length.div_ceil(display_width(length)) <= MAX_DEPTH_BINS);
        }
    }

    #[test]
    fn paper_clip_fraction_uses_exact_aligned_base_and_independent_reads() {
        let mut events = Vec::new();
        for read in 0..11 {
            events.push(event(read, 100, 501, COVERAGE));
            events.push(event(read, 100, 501, BRIDGE));
            events.push(event(read, 501, 501, CLIP_RIGHT));
            events.push(event(read, 501, 501, CLIP_RIGHT));
        }
        let result = scan(&events, 1000, false, &config());
        assert_eq!(result.paper_clips.len(), 1);
        let clip = &result.paper_clips[0];
        assert_eq!(
            (clip.position, clip.clipped_reads, clip.depth),
            (500, 11, 11)
        );
        assert_eq!(clip.clipping_fraction, 1.0);
        assert!(clip.flag);
        // An alignment ending here cannot bridge through its own clip.
        assert_eq!(result.clips.len(), 1);
        events.push(event(11, 100, 900, COVERAGE));
        events.push(event(11, 100, 900, BRIDGE));
        let rescued = scan(&events, 1000, false, &config());
        assert!(rescued.paper_clips.is_empty());
        assert!(rescued.clips.is_empty());
    }

    #[test]
    fn right_clip_replays_aligned_base_across_spool_boundary() {
        let dir = tempfile::tempdir().unwrap();
        let bins: Vec<_> = (0..1000)
            .step_by(150)
            .map(|start| Bin {
                contig: 0,
                start,
                end: (start + 150).min(1000),
                contig_length: 1000,
                circular_length: None,
            })
            .collect();
        let mut spools = Spools::new(dir.path(), bins.len());
        deposit(
            &mut spools,
            &bins,
            0,
            150,
            1000,
            event(0, 0, 150, COVERAGE),
            0,
        )
        .unwrap();
        deposit(
            &mut spools,
            &bins,
            0,
            150,
            1000,
            event(0, 150, 150, CLIP_RIGHT),
            0,
        )
        .unwrap();
        let paths = spools.finish().unwrap();
        let left = scan_bin(&paths[0], bins[0], &config(), 1024 * 1024).unwrap();
        let right = scan_bin(&paths[1], bins[1], &config(), 1024 * 1024).unwrap();
        assert_eq!(left.depth_bins[1].clipped_reads.len(), 1);
        assert!(right.paper_clips.is_empty());
        let mut tail = left.depth_bins.into_iter().last().unwrap();
        let head = right.depth_bins.into_iter().next().unwrap();
        tail.merge(head);
        let merged = tail.finish();
        assert_eq!(
            (merged.start, merged.end, merged.clipped_reads),
            (100, 200, 1)
        );
        assert_eq!((merged.min_depth, merged.max_depth), (0, 1));
        assert_eq!(merged.mean_depth, 0.5);
    }

    #[test]
    fn circular_origin_clip_is_rescued_by_crossing_read() {
        let mut events = Vec::new();
        for read in 0..11 {
            events.push(event(read, 0, 200, COVERAGE));
            events.push(event(read, 0, 0, CLIP_LEFT));
        }
        let result = scan(&events, 1000, true, &config());
        assert_eq!(result.paper_clips[0].position, 0);
        events.push(event(11, 900, 1000, COVERAGE));
        events.push(event(11, 0, 100, COVERAGE));
        let mut bridge = event(11, 900, 100, CIRCULAR_BRIDGE);
        bridge.length = 200;
        events.push(bridge);
        let rescued = scan(&events, 1000, true, &config());
        assert!(rescued.paper_clips.is_empty());
        assert!(rescued.clips.is_empty());
    }

    #[test]
    fn streaming_fastx_normalizes_bounded_batches_and_preserves_read_ids() {
        use flate2::{Compression, write::GzEncoder};
        let dir = tempfile::tempdir().unwrap();
        let fasta = dir.path().join("reads.fa");
        let fastq = dir.path().join("reads.fq.gz");
        fs::write(&fasta, b">a\nacgu\n>b\nNN\n").unwrap();
        let mut gz = GzEncoder::new(File::create(&fastq).unwrap(), Compression::fast());
        gz.write_all(b"@c\nTtAa\n+\nIIII\n").unwrap();
        gz.finish().unwrap();
        let paths = vec![fasta, fastq];
        let c = ValidationConfig {
            batch_bases: 5,
            ..config()
        };
        let mut seen = Vec::new();
        let stats = ReadSource::Fastx(&paths)
            .for_each_batch(&c, |first, batch| {
                assert!(batch.iter().map(Vec::len).sum::<usize>() <= 5);
                seen.extend(
                    batch
                        .iter()
                        .enumerate()
                        .map(|(i, seq)| (first + i, seq.clone())),
                );
                Ok(())
            })
            .unwrap();
        assert_eq!(
            stats,
            SourceStats {
                reads: 3,
                bases: 10
            }
        );
        assert_eq!(
            seen,
            vec![
                (0, b"ACGT".to_vec()),
                (1, b"NN".to_vec()),
                (2, b"TTAA".to_vec())
            ]
        );
        let report = validate_fastx(&[], &paths, &c, dir.path()).unwrap();
        assert_eq!((report.input_reads, report.input_bases), (3, 10));
    }

    #[test]
    fn one_long_fastx_read_runs_alone_instead_of_being_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("reads.fa");
        fs::write(&path, b">a\nACGT\n>long\nACGTACGTACGT\n>b\nACG\n").unwrap();
        let c = ValidationConfig {
            batch_bases: 5,
            ..config()
        };
        let mut batches = Vec::new();
        let stats = ReadSource::Fastx(&[path])
            .for_each_batch(&c, |first, batch| {
                batches.push((first, batch.iter().map(Vec::len).collect::<Vec<_>>()));
                Ok(())
            })
            .unwrap();
        assert_eq!(stats.reads, 3);
        assert_eq!(batches, vec![(0, vec![4]), (1, vec![12]), (2, vec![3])]);
    }
}
