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
//! Source reads are fetched in bounded batches and references are partitioned.
//! Fixed-size disk records are split into coordinate bins; one bin uses sparse
//! endpoint events rather than a per-base genome array. A second bounded bin
//! replay counts distinct reads near candidate clipping clusters, including
//! secondary alternatives that can rescue an apparent primary-only coverage hole.

use crate::mapper::{Aligner, Preset, Strand, align::map::AlignFlags};
use crate::{dedup::ContigRecord, store::ReadStore};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde::Serialize;
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File, OpenOptions},
    io::{BufReader, Read, Write},
    path::{Path, PathBuf},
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
#[derive(Clone, Debug, Serialize)]
pub struct ContigValidation {
    pub id: String,
    pub length: usize,
    pub circular: bool,
    pub aligned_bases: usize,
    pub mean_depth: f64,
    pub zero_coverage_gaps: Vec<CoverageGap>,
    pub clipping_alarms: Vec<ClippingAlarm>,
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
}
struct QueryEvidence {
    targets: Vec<Evidence>,
    alignments: usize,
    secondary: usize,
    supplementary: usize,
    ambiguous: usize,
}
fn query_evidence(
    mapper: &Aligner,
    query_id: usize,
    sequence: &[u8],
    contigs: &[&ContigRecord],
    begin: usize,
    end: usize,
    c: &ValidationConfig,
) -> QueryEvidence {
    let result = mapper.map_seq(&format!("qc_read_{query_id:020}"), sequence);
    let mut targets: HashMap<usize, Evidence> = HashMap::new();
    let (mut alignments, mut secondary, mut supplementary, mut ambiguous_count) = (0, 0, 0, 0);
    for m in result.mappings {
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
        for (n, op) in cigar {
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
        let evidence = targets.entry(target).or_insert_with(|| Evidence {
            target,
            intervals: Vec::new(),
            bridges: Vec::new(),
            events: Vec::new(),
        });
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
        alignments,
        secondary,
        supplementary,
        ambiguous: ambiguous_count,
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
struct BinResult {
    gaps: Vec<(usize, usize)>,
    aligned: usize,
    depth_bases: u64,
    clips: Vec<ClippingAlarm>,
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
    let (mut depth, mut previous, mut aligned, mut depth_bases) = (0i64, bin.start, 0usize, 0u64);
    let mut gaps = Vec::new();
    for (position, delta) in events {
        if previous < position {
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
    if previous < bin.end {
        if depth == 0 {
            gaps.push((previous, bin.end));
        } else {
            aligned += bin.end - previous;
            depth_bases += (bin.end - previous) as u64 * depth as u64;
        }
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
                            position >= c.clip_tolerance
                                && position + c.clip_tolerance <= e.length as usize
                        })
                    } else {
                        false
                    }
                } else {
                    e.kind == BRIDGE && a as i64 <= left && b as i64 >= right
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
    Ok(BinResult {
        gaps,
        aligned,
        depth_bases,
        clips: alarms,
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
    ensure!(
        c.memory_gb > 0 && c.memory_gb <= 1024 && c.batch_bases > 0,
        "validation resource budgets must be positive"
    );
    ensure!(
        c.min_identity.is_finite() && (0.0..=1.0).contains(&c.min_identity) && c.min_alignment > 0,
        "invalid validation alignment criteria"
    );
    ensure!(
        c.clip_tolerance > 0
            && c.clip_tolerance <= 100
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
    let reference_budget = memory / 64;
    let metadata_budget = memory / 16;
    let bin_bases = (memory / 128 / 64).clamp(16 * 1024, 250_000);
    let bin_budget = (memory / 16).max(16 * 1024 * 1024);
    fs::create_dir_all(scratch)?;
    let mut report=ValidationReport{input_reads:store.len(),input_bases:0,assembly_bases:contigs.iter().map(|r|r.sequence.len()).sum(),reference_partitions:0,retained_alignments:0,secondary_alignments:0,supplementary_alignments:0,ambiguous_alignments:0,aligned_read_target_pairs:0,alarms_are_confirmed_errors:false,assesses_strain_phasing:false,coverage_policy:"Exact CIGAR-aligned bases from all retained qualifying mappings, unioned per source-read/target; alarms require independent read evidence and are not confirmed assembly errors".into(),config:c.clone(),contigs:contigs.iter().map(|r|ContigValidation{id:r.id.clone(),length:r.sequence.len(),circular:r.circular,aligned_bases:0,mean_depth:0.0,zero_coverage_gaps:Vec::new(),clipping_alarms:Vec::new(),large_indels:Vec::new()}).collect()};
    for id in 0..store.len() {
        report.input_bases += store.metadata(id)?.1 as u64;
    }
    let mut begin = 0;
    while begin < contigs.len() {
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
        report.reference_partitions += 1;
        log::info!(
            "Read-validation reference partition {}: contigs {}..{}, {} indexed bases, {} bins, {} estimated metadata/buffer bytes",
            report.reference_partitions,
            begin,
            end,
            reference_bases,
            plan.bins,
            plan.estimated_metadata_bytes
        );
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
        let mut spools = Spools::new(temporary.path(), bins.len());
        if reference_bases > 0 {
            let preset = if c.nanopore {
                Preset::MapOnt
            } else {
                Preset::MapHifi
            };
            let mut builder = Aligner::builder(preset).cigar(true).index_max_occ(512);
            if c.nanopore {
                builder = builder.k(15).w(11);
            }
            let mut mapper = builder.from_seqs(targets)?;
            let options = mapper.options_mut();
            options.flags.insert(AlignFlags::NO_LJOIN);
            options.flags.remove(AlignFlags::NO_DUAL);
            options.filtering.best_n = 64;
            options.filtering.pri_ratio = 0.0;
            let mut query = 0;
            while query < store.len() {
                let first = query;
                let mut batch = Vec::new();
                let mut bases = 0;
                while query < store.len() {
                    let length = store.metadata(query)?.1;
                    ensure!(
                        length <= c.batch_bases,
                        "validation source read exceeds batch base budget"
                    );
                    if !batch.is_empty() && bases > c.batch_bases - length {
                        break;
                    }
                    batch.push(store.get(query)?.1);
                    bases += length;
                    query += 1;
                    if batch.len() >= 1024 || bases >= c.batch_bases {
                        break;
                    }
                }
                let evidence: Vec<_> = batch
                    .par_iter()
                    .enumerate()
                    .map(|(local, sequence)| {
                        query_evidence(&mapper, first + local, sequence, contigs, begin, end, c)
                    })
                    .collect();
                for (local, result) in evidence.into_iter().enumerate() {
                    report.retained_alignments += result.alignments as u64;
                    report.secondary_alignments += result.secondary as u64;
                    report.supplementary_alignments += result.supplementary as u64;
                    report.ambiguous_alignments += result.ambiguous as u64;
                    report.aligned_read_target_pairs += result.targets.len() as u64;
                    for target in result.targets {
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
                if query == store.len() || query / 10000 != first / 10000 {
                    log::info!(
                        "Read-validation partition {}: mapped {query}/{} source reads",
                        report.reference_partitions,
                        store.len()
                    );
                }
            }
        }
        let files = spools.finish()?;
        let mut all_gaps: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
        let mut depth_bases: HashMap<usize, u64> = HashMap::new();
        for (index, bin) in bins.iter().copied().enumerate() {
            let result = scan_bin(&files[index], bin, c, bin_budget)?;
            let contig = &mut report.contigs[bin.contig];
            contig.aligned_bases += result.aligned;
            contig.clipping_alarms.extend(result.clips);
            contig.large_indels.extend(result.indels);
            all_gaps.entry(bin.contig).or_default().extend(result.gaps);
            *depth_bases.entry(bin.contig).or_default() += result.depth_bases;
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
        begin = end;
    }
    Ok(report)
}
