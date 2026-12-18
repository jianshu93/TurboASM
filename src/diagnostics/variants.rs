//! Bounded alignment-record pileups and a separate read-deduplicated cohort.
//! These are diagnostics, not calibrated variant calls or proof of assembly errors.
//!
//! Exact-reference matches are run encoded. Coordinate-bin spools are scanned
//! twice, retaining only a small ordered wave of bins for parallel finalization.
use crate::{
    dedup::ContigRecord,
    mapper::api::{Mapping, Strand},
};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

const BIN: usize = 16_384;
const MAX_INDEL: usize = 50;
const MIN_DEPTH: u64 = 10;
const MAX_EXAMPLES: usize = 2000;
const RECORD_BYTES: usize = 37;
const BASE: u8 = 0;
const SPAN: u8 = 1;
const INSERTION: u8 = 2;
const DELETION: u8 = 3;
const RAW_BASE: u8 = 4;
const REF: u8 = 0;
const UNKNOWN: u8 = 5;
const CONFLICT: u8 = 6;

#[derive(Clone, Debug, Serialize)]
pub struct VariantSite {
    /// Zero-based reference base (SNV) or breakpoint before this base (indel).
    pub position: usize,
    pub end: usize,
    /// Deletion `end` remains an unwrapped exclusive coordinate (may exceed L).
    pub wraps_origin: bool,
    pub kind: String,
    pub reference: String,
    pub alternate: String,
    /// A/C/G/T, in this order. Zero for indels.
    pub base_counts: [u64; 4],
    pub reference_reads: u64,
    pub alternate_reads: u64,
    /// Unconflicted reads supporting a different overlapping indel allele.
    pub other_allele_reads: u64,
    pub unanchored_reads: u64,
    pub callable_depth: u64,
    pub unknown_reads: u64,
    pub conflicting_reads: u64,
    pub ambiguous_mapping_reads: u64,
    /// Per-read agreed alleles with a nonsecondary primary/supplementary MAPQ >= 10 placement.
    /// These are panel-local counts; eligibility below controls interpretation.
    pub confident_base_counts: [u64; 4],
    pub confident_reference_reads: u64,
    pub confident_alternate_reads: u64,
    pub confident_other_allele_reads: u64,
    pub confident_unknown_reads: u64,
    pub confident_depth: u64,
    pub confident_support: String,
    pub confidence: String,
    pub mapping_confident_disagreement: bool,
    /// A raw disagreement lacking the independently corroborated mapping tier.
    pub ambiguous_mapping_evidence: bool,
    pub reference_fraction: Option<f64>,
    pub reference_fraction_ci95: Option<[f64; 2]>,
    /// unsupported, minority, majority, low_depth, or ambiguous_reference.
    pub support: String,
    pub genes: Vec<String>,
    pub frameshift: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct VariantBin {
    pub start: usize,
    pub end: usize,
    pub snv_sites: u64,
    pub indel_sites: u64,
    pub unsupported: u64,
    pub minority: u64,
    pub low_depth: u64,
    pub unassessed: u64,
    pub unsupported_snvs: u64,
    pub minority_snvs: u64,
    pub unsupported_indels: u64,
    pub minority_indels: u64,
    pub mapping_confident_unsupported_snvs: u64,
    pub mapping_confident_minority_snvs: u64,
    pub mapping_confident_unsupported_indels: u64,
    pub mapping_confident_minority_indels: u64,
    pub ambiguous_evidence_sites: u64,
}

#[derive(Debug, Serialize)]
pub struct VariantAssessment {
    pub id: String,
    pub min_callable_depth: u64,
    pub max_indel_length: usize,
    pub base_quality_filter: String,
    pub support_unit: String,
    pub confident_support_unit: String,
    pub mapping_confidence_eligible: bool,
    pub mapping_confidence_status: String,
    pub mapping_confidence_scope: String,
    pub mapping_confidence_note: String,
    pub snv_sites: u64,
    pub indel_sites: u64,
    pub unsupported_snvs: u64,
    pub minority_snvs: u64,
    pub unsupported_indels: u64,
    pub minority_indels: u64,
    pub mapping_confident_unsupported_snvs: u64,
    pub mapping_confident_minority_snvs: u64,
    pub mapping_confident_unsupported_indels: u64,
    pub mapping_confident_minority_indels: u64,
    pub ambiguous_evidence_sites: u64,
    pub low_depth_sites: u64,
    pub ambiguous_reference_sites: u64,
    pub unassessed_sites: u64,
    pub callable_bases: u64,
    pub unsupported_per_mb_assembly: f64,
    pub minority_per_mb_assembly: f64,
    pub unsupported_per_mb_callable: Option<f64>,
    pub minority_per_mb_callable: Option<f64>,
    pub affected_genes: Vec<String>,
    pub unsupported_genes: Vec<String>,
    pub minority_genes: Vec<String>,
    pub frameshift_genes: Vec<String>,
    pub mapping_confident_affected_genes: Vec<String>,
    pub mapping_confident_frameshift_genes: Vec<String>,
    pub sites: Vec<VariantSite>,
    pub sites_truncated: bool,
    pub bins: Vec<VariantBin>,
    pub all_sites_tsv: String,
    #[serde(skip)]
    replaceable_example: usize,
    #[serde(skip)]
    replaceable_mapping_example: usize,
}

impl VariantAssessment {
    fn new(c: &ContigRecord, mapping_confidence_eligible: bool) -> Self {
        let width = c.sequence.len().div_ceil(2000).max(100);
        Self {
            id: c.id.clone(),
            min_callable_depth: MIN_DEPTH,
            max_indel_length: MAX_INDEL,
            base_quality_filter: "none; sequence-only evidence".into(),
            support_unit: "alignment_records_with_circular_index_copy_deduplication".into(),
            confident_support_unit: "unique_unconflicted_source_reads".into(),
            mapping_confidence_eligible,
            mapping_confidence_status: if mapping_confidence_eligible { "assessed" } else { "unassessed_partitioned_reference" }.into(),
            mapping_confidence_scope: if mapping_confidence_eligible { "single_reference_partition" } else { "panel_local_MAPQ_only" }.into(),
            mapping_confidence_note: if mapping_confidence_eligible { "Same raw support category independently corroborated by at least 10 agreed nonsecondary primary/supplementary MAPQ>=10 read votes; mapping support is not calibrated assembly-error confidence." } else { "Mapping tier disabled: reference partitioning makes primary status and MAPQ panel-local. Raw counts and panel-local subset counts remain available." }.into(),
            snv_sites: 0,
            indel_sites: 0,
            unsupported_snvs: 0,
            minority_snvs: 0,
            unsupported_indels: 0,
            minority_indels: 0,
            mapping_confident_unsupported_snvs: 0,
            mapping_confident_minority_snvs: 0,
            mapping_confident_unsupported_indels: 0,
            mapping_confident_minority_indels: 0,
            ambiguous_evidence_sites: 0,
            low_depth_sites: 0,
            ambiguous_reference_sites: 0,
            unassessed_sites: 0,
            callable_bases: 0,
            unsupported_per_mb_assembly: 0.0,
            minority_per_mb_assembly: 0.0,
            unsupported_per_mb_callable: None,
            minority_per_mb_callable: None,
            affected_genes: Vec::new(),
            unsupported_genes: Vec::new(),
            minority_genes: Vec::new(),
            frameshift_genes: Vec::new(),
            mapping_confident_affected_genes: Vec::new(),
            mapping_confident_frameshift_genes: Vec::new(),
            sites: Vec::new(),
            sites_truncated: false,
            bins: (0..c.sequence.len())
                .step_by(width)
                .map(|start| VariantBin {
                    start,
                    end: (start + width).min(c.sequence.len()),
                    snv_sites: 0,
                    indel_sites: 0,
                    unsupported: 0,
                    minority: 0,
                    low_depth: 0,
                    unassessed: 0,
                    unsupported_snvs: 0,
                    minority_snvs: 0,
                    unsupported_indels: 0,
                    minority_indels: 0,
                    mapping_confident_unsupported_snvs: 0,
                    mapping_confident_minority_snvs: 0,
                    mapping_confident_unsupported_indels: 0,
                    mapping_confident_minority_indels: 0,
                    ambiguous_evidence_sites: 0,
                })
                .collect(),
            all_sites_tsv: "small_variants.tsv".into(),
            replaceable_example: 0,
            replaceable_mapping_example: 0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Run {
    start: usize,
    end: usize,
    code: u8,
    confident: bool,
}
#[derive(Clone, Debug)]
struct Span {
    start: usize,
    length: usize,
    confident: bool,
    alignment: u32,
}
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Indel {
    position: usize,
    kind: u8,
    allele: Vec<u8>,
}
#[derive(Clone, Debug)]
struct ObservedIndel {
    event: Indel,
    confident: bool,
    alignment: u32,
    anchored: bool,
    original_position: usize,
}

#[derive(Debug, Hash, PartialEq, Eq)]
struct PlacementKey {
    query_start: usize,
    query_end: usize,
    target_start: usize,
    target_span: usize,
    reverse: bool,
    cigar: Vec<(usize, u8)>,
}

#[derive(Debug)]
struct AlignmentRange {
    alignment: u32,
    target_start: usize,
    runs: std::ops::Range<usize>,
    spans: std::ops::Range<usize>,
    indels: std::ops::Range<usize>,
}

#[derive(Default, Debug)]
pub(crate) struct QueryEvidence {
    runs: Vec<Run>,
    spans: Vec<Span>,
    indels: Vec<ObservedIndel>,
    alignments: u32,
    ranges: Vec<AlignmentRange>,
    circular_placements: HashMap<PlacementKey, usize>,
}

fn base_code(b: u8) -> u8 {
    match b.to_ascii_uppercase() {
        b'A' => 1,
        b'C' => 2,
        b'G' => 3,
        b'T' | b'U' => 4,
        _ => UNKNOWN,
    }
}
fn complement(b: u8) -> u8 {
    match b.to_ascii_uppercase() {
        b'A' => b'T',
        b'C' => b'G',
        b'G' => b'C',
        b'T' | b'U' => b'A',
        _ => b'N',
    }
}
fn operations(m: &Mapping) -> Option<Vec<(usize, u8)>> {
    if let Some(ops) = &m.cigar_ops {
        let mut result = Vec::with_capacity(ops.len());
        for op in ops {
            let code = match op.op {
                0 | 7 | 8 => b'M',
                1 => b'I',
                2 => b'D',
                _ => return None,
            };
            if op.len == 0 {
                return None;
            }
            result.push((op.len as usize, code));
        }
        return (!result.is_empty()).then_some(result);
    }
    let mut result = Vec::new();
    let mut len = 0usize;
    for b in m.cigar.as_ref()?.bytes() {
        if b.is_ascii_digit() {
            len = len.checked_mul(10)?.checked_add((b - b'0') as usize)?;
        } else {
            if len == 0 || !matches!(b, b'M' | b'=' | b'X' | b'I' | b'D') {
                return None;
            }
            result.push((len, if matches!(b, b'=' | b'X') { b'M' } else { b }));
            len = 0;
        }
    }
    (len == 0 && !result.is_empty()).then_some(result)
}

// Left-normalize a simple indel. A circular homopolymer has no distinguished
// left edge; select the smallest coordinate over its equivalence class.
fn normalize(mut position: usize, mut allele: Vec<u8>, reference: &[u8], circular: bool) -> Indel {
    let length = reference.len();
    if circular {
        position %= length;
    }
    let (mut best_position, mut best_allele) = (position, allele.clone());
    for _ in 0..length {
        // Keep a real left anchor on a linear reference.
        if !circular && position <= 1 {
            break;
        }
        let previous = (position + length - 1) % length;
        if reference[previous].to_ascii_uppercase() != *allele.last().unwrap() {
            break;
        }
        let last = allele.pop().unwrap();
        allele.insert(0, last);
        position = previous;
        if position < best_position {
            best_position = position;
            best_allele.clone_from(&allele);
        }
        if !circular {
            best_position = position;
            best_allele.clone_from(&allele);
        }
    }
    Indel {
        position: best_position,
        kind: INSERTION,
        allele: best_allele,
    }
}

fn push_wrapped(
    runs: &mut Vec<Run>,
    start: usize,
    end: usize,
    length: usize,
    circular: bool,
    code: u8,
    confident: bool,
) {
    if start >= end {
        return;
    }
    if !circular {
        runs.push(Run {
            start,
            end,
            code,
            confident,
        });
    } else if end - start >= length {
        runs.push(Run {
            start: 0,
            end: length,
            code,
            confident,
        });
    } else {
        let left = start % length;
        let first = (end - start).min(length - left);
        runs.push(Run {
            start: left,
            end: left + first,
            code,
            confident,
        });
        if first < end - start {
            runs.push(Run {
                start: 0,
                end: end - start - first,
                code,
                confident,
            });
        }
    }
}

impl QueryEvidence {
    /// Call only after the outer mapping validator has accepted this mapping.
    /// Invalid CIGAR/query coordinates are rejected atomically nonetheless.
    pub(crate) fn add_mapping(
        &mut self,
        sequence: &[u8],
        reference: &[u8],
        circular: bool,
        m: &Mapping,
    ) {
        let length = reference.len();
        if length == 0
            || length > u32::MAX as usize
            || m.query_start > m.query_end
            || m.query_end > sequence.len()
            || m.target_start > m.target_end
            || (!circular && m.target_end > length)
        {
            return;
        }
        let Some(ops) = operations(m) else {
            return;
        };
        let q_total: usize = ops
            .iter()
            .filter(|(_, op)| *op != b'D')
            .map(|(n, _)| *n)
            .sum();
        let t_total: usize = ops
            .iter()
            .filter(|(_, op)| *op != b'I')
            .map(|(n, _)| *n)
            .sum();
        if q_total != m.query_end - m.query_start
            || m.target_start.checked_add(t_total) != Some(m.target_end)
        {
            return;
        }
        let confident = m.is_primary && m.mapq >= 10;
        let placement_key = circular.then(|| {
            let mut cigar: Vec<(usize, u8)> = Vec::new();
            for &(n, op) in &ops {
                if let Some(last) = cigar.last_mut().filter(|last| last.1 == op) {
                    last.0 += n;
                } else {
                    cigar.push((n, op));
                }
            }
            PlacementKey {
                query_start: m.query_start,
                query_end: m.query_end,
                target_start: m.target_start % length,
                target_span: t_total,
                reverse: m.strand == Strand::Reverse,
                cigar,
            }
        });
        if let Some(previous) = placement_key
            .as_ref()
            .and_then(|key| self.circular_placements.get(key))
            .map(|&i| &self.ranges[i])
        {
            // Only remove the duplicate caused by indexing a second copy of
            // a circle. A genuinely separate mapping record is still counted.
            if previous.target_start != m.target_start {
                if confident {
                    for run in &mut self.runs[previous.runs.clone()] {
                        run.confident = true;
                    }
                    for span in &mut self.spans[previous.spans.clone()] {
                        span.confident = true;
                    }
                    for indel in &mut self.indels[previous.indels.clone()] {
                        indel.confident = true;
                    }
                }
                return;
            }
        }
        let (run_begin, span_begin, indel_begin) =
            (self.runs.len(), self.spans.len(), self.indels.len());
        let alignment = self.alignments;
        self.alignments = self.alignments.saturating_add(1);
        let query_base = |offset: usize| {
            if m.strand == Strand::Forward {
                sequence[m.query_start + offset].to_ascii_uppercase()
            } else {
                complement(sequence[m.query_end - 1 - offset])
            }
        };
        let known_reference_flanks = |position: usize, deleted: usize| {
            base_code(reference[(position + length - 1) % length]) != UNKNOWN
                && base_code(reference[(position + deleted) % length]) != UNKNOWN
        };
        let (mut q, mut t) = (0usize, m.target_start);
        for (index, (n, op)) in ops.iter().copied().enumerate() {
            let flanked = index > 0
                && index + 1 < ops.len()
                && ops[index - 1].1 == b'M'
                && ops[index + 1].1 == b'M';
            match op {
                b'M' => {
                    // Spans retain their original placement: only uninterrupted
                    // aligned bases can establish an absent-indel reference vote.
                    let mut span_start = None;
                    for i in 0..n {
                        let known = base_code(query_base(q + i)) != UNKNOWN
                            && base_code(reference[(t + i) % length]) != UNKNOWN;
                        if known {
                            span_start.get_or_insert(t + i);
                        } else if let Some(start) = span_start.take() {
                            self.spans.push(Span {
                                start: if circular { start % length } else { start },
                                length: t + i - start,
                                confident,
                                alignment,
                            });
                        }
                    }
                    if let Some(start) = span_start {
                        self.spans.push(Span {
                            start: if circular { start % length } else { start },
                            length: t + n - start,
                            confident,
                            alignment,
                        });
                    }
                    let (mut run_start, mut previous) = (t, u8::MAX);
                    for i in 0..n {
                        let observed = query_base(q + i);
                        let r = reference[(t + i) % length].to_ascii_uppercase();
                        let code = if base_code(observed) == UNKNOWN {
                            UNKNOWN
                        } else if observed == r {
                            REF
                        } else {
                            base_code(observed)
                        };
                        if code != previous {
                            if previous != u8::MAX {
                                push_wrapped(
                                    &mut self.runs,
                                    run_start,
                                    t + i,
                                    length,
                                    circular,
                                    previous,
                                    confident,
                                );
                            }
                            run_start = t + i;
                            previous = code;
                        }
                    }
                    push_wrapped(
                        &mut self.runs,
                        run_start,
                        t + n,
                        length,
                        circular,
                        previous,
                        confident,
                    );
                    q += n;
                    t += n;
                }
                b'I' => {
                    if flanked && n <= MAX_INDEL && (circular || (t > 0 && t < length)) {
                        let allele: Vec<_> = (q..q + n).map(query_base).collect();
                        if allele.iter().all(|&b| base_code(b) != UNKNOWN) {
                            let mut event = normalize(t, allele, reference, circular);
                            event.kind = INSERTION;
                            let anchored = canonical_flanks(&event, m, length, circular)
                                && known_reference_flanks(t, 0)
                                && known_reference_flanks(event.position, 0)
                                && base_code(query_base(q - 1)) != UNKNOWN
                                && base_code(query_base(q + n)) != UNKNOWN;
                            self.indels.push(ObservedIndel {
                                event,
                                confident,
                                alignment,
                                anchored,
                                original_position: if circular { t % length } else { t },
                            });
                        }
                    }
                    q += n;
                }
                b'D' => {
                    if flanked
                        && n <= MAX_INDEL
                        && n < length
                        && (circular || (t > 0 && t + n < length))
                    {
                        let allele: Vec<_> = (t..t + n)
                            .map(|p| reference[p % length].to_ascii_uppercase())
                            .collect();
                        if allele.iter().all(|&b| base_code(b) != UNKNOWN) {
                            let mut event = normalize(t, allele, reference, circular);
                            event.kind = DELETION;
                            let anchored = canonical_flanks(&event, m, length, circular)
                                && known_reference_flanks(t, n)
                                && known_reference_flanks(event.position, n)
                                && base_code(query_base(q - 1)) != UNKNOWN
                                && base_code(query_base(q)) != UNKNOWN;
                            self.indels.push(ObservedIndel {
                                event,
                                confident,
                                alignment,
                                anchored,
                                original_position: if circular { t % length } else { t },
                            });
                        }
                    }
                    t += n;
                }
                _ => unreachable!(),
            }
        }
        let range_index = self.ranges.len();
        self.ranges.push(AlignmentRange {
            alignment,
            target_start: m.target_start,
            runs: run_begin..self.runs.len(),
            spans: span_begin..self.spans.len(),
            indels: indel_begin..self.indels.len(),
        });
        if let Some(key) = placement_key {
            self.circular_placements.entry(key).or_insert(range_index);
        }
    }
}

fn canonical_flanks(event: &Indel, mapping: &Mapping, length: usize, circular: bool) -> bool {
    let deleted = if event.kind == DELETION {
        event.allele.len()
    } else {
        0
    };
    if circular {
        let offset = ((event.position + length - 1) % length + length
            - mapping.target_start % length)
            % length;
        offset + deleted + 2 <= mapping.target_end - mapping.target_start
    } else {
        event.position > mapping.target_start && event.position + deleted < mapping.target_end
    }
}

// Reduce placements only for the optional unique-read confidence cohort.
// Raw allele support retains each alignment record independently.
// N is uninformative if another placement has a known allele. Conflicting
// A/C/G/T/reference placements contribute to the ambiguity counter only.
fn merge_runs(runs: &[Run]) -> Vec<Run> {
    let mut endpoints = Vec::with_capacity(runs.len() * 2);
    for r in runs {
        endpoints.push((r.start, r.code, 1i32, i32::from(r.confident)));
        endpoints.push((r.end, r.code, -1, -i32::from(r.confident)));
    }
    endpoints.sort_unstable_by_key(|e| e.0);
    let (mut counts, mut confident) = ([0i32; 7], [0i32; 7]);
    let (mut at, mut i) = (0, 0);
    let mut result: Vec<Run> = Vec::new();
    while i < endpoints.len() {
        let p = endpoints[i].0;
        let codes: Vec<_> = (0..5).filter(|&j| counts[j] > 0).collect();
        let code = if codes.len() > 1 {
            Some(CONFLICT)
        } else {
            codes
                .first()
                .map(|&j| j as u8)
                .or_else(|| (counts[5] > 0).then_some(UNKNOWN))
        };
        if let Some(code) = code.filter(|_| at < p) {
            let is_confident = code != CONFLICT && confident[code as usize] > 0;
            if let Some(last) = result
                .last_mut()
                .filter(|r| r.end == at && r.code == code && r.confident == is_confident)
            {
                last.end = p;
            } else {
                result.push(Run {
                    start: at,
                    end: p,
                    code,
                    confident: is_confident,
                });
            }
        }
        while i < endpoints.len() && endpoints[i].0 == p {
            let (_, code, delta, conf) = endpoints[i];
            counts[code as usize] += delta;
            confident[code as usize] += conf;
            i += 1;
        }
        at = p;
    }
    result
}

#[derive(Clone, Debug)]
struct Record {
    read: u64,
    start: usize,
    end: usize,
    kind: u8,
    code: u8,
    confident: bool,
    allele: Vec<u8>,
    alignment: u32,
}
impl Record {
    fn write(&self, writer: &mut impl Write) -> Result<()> {
        let mut bytes = [0u8; RECORD_BYTES];
        bytes[..8].copy_from_slice(&self.read.to_le_bytes());
        bytes[8..12].copy_from_slice(&(self.start as u32).to_le_bytes());
        bytes[12..16].copy_from_slice(&(self.end as u32).to_le_bytes());
        bytes[16] = self.kind;
        bytes[17] = self.code;
        bytes[18] = u8::from(self.confident);
        bytes[19] = self.allele.len() as u8;
        bytes[33..37].copy_from_slice(&self.alignment.to_le_bytes());
        for (i, &b) in self.allele.iter().enumerate() {
            bytes[20 + i / 4] |= (base_code(b) - 1) << ((i % 4) * 2);
        }
        writer.write_all(&bytes)?;
        Ok(())
    }
    fn read(reader: &mut impl Read) -> Result<Option<Self>> {
        let mut bytes = [0u8; RECORD_BYTES];
        if reader.read(&mut bytes[..1])? == 0 {
            return Ok(None);
        }
        reader.read_exact(&mut bytes[1..])?;
        ensure!(
            bytes[19] as usize <= MAX_INDEL,
            "corrupt diagnostic variant spool"
        );
        let allele = (0..bytes[19] as usize)
            .map(|i| b"ACGT"[((bytes[20 + i / 4] >> ((i % 4) * 2)) & 3) as usize])
            .collect();
        Ok(Some(Self {
            read: u64::from_le_bytes(bytes[..8].try_into().unwrap()),
            start: u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
            end: u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize,
            kind: bytes[16],
            code: bytes[17],
            confident: bytes[18] != 0,
            allele,
            alignment: u32::from_le_bytes(bytes[33..37].try_into().unwrap()),
        }))
    }
}

pub(crate) struct VariantSpools {
    scratch: PathBuf,
    out_dir: PathBuf,
    lengths: Vec<usize>,
    circular: Vec<bool>,
    used: BTreeSet<(usize, usize)>,
    buffers: HashMap<(usize, usize), Vec<u8>>,
    buffered: usize,
    buffer_limit: usize,
    memory_limit: usize,
    mapping_confidence_eligible: bool,
    spooled_bytes: u64,
    spool_flushes: u64,
    spool_file_appends: u64,
    spool_flush_time: Duration,
}

struct PreparedBin {
    target: usize,
    path: PathBuf,
    sites: Vec<VariantSite>,
    callable: u64,
    tsv: Vec<u8>,
    scan_time: Duration,
    annotation_output_time: Duration,
    profile: ScanProfile,
}

impl VariantSpools {
    pub(crate) fn new(
        scratch: &Path,
        out_dir: &Path,
        contigs: &[&ContigRecord],
        memory_gb: usize,
    ) -> Result<Self> {
        fs::create_dir_all(scratch)?;
        fs::create_dir_all(out_dir)?;
        ensure!(
            contigs
                .iter()
                .all(|c| c.sequence.len() <= u32::MAX as usize),
            "small-variant coordinates exceed 32-bit storage"
        );
        Ok(Self {
            scratch: scratch.to_owned(),
            out_dir: out_dir.to_owned(),
            lengths: contigs.iter().map(|c| c.sequence.len()).collect(),
            circular: contigs.iter().map(|c| c.circular).collect(),
            used: BTreeSet::new(),
            buffers: HashMap::new(),
            buffered: 0,
            // The CLI budget is a buffering hint, not a reference or per-bin
            // admission limit. Coalesce writes across many short contigs.
            buffer_limit: (memory_gb.max(1).saturating_mul(1_000_000_000) / 8)
                .clamp(64 << 20, 1 << 30),
            memory_limit: usize::MAX,
            mapping_confidence_eligible: true,
            spooled_bytes: 0,
            spool_flushes: 0,
            spool_file_appends: 0,
            spool_flush_time: Duration::ZERO,
        })
    }
    /// MAPQ and primary status are only globally interpretable when all
    /// references were indexed together. Never promote panel-local evidence.
    pub(crate) fn set_mapping_confidence_eligible(&mut self, eligible: bool) {
        self.mapping_confidence_eligible = eligible;
    }
    fn path(&self, target: usize, bin: usize) -> PathBuf {
        self.scratch.join(format!("variants-{target}-{bin}.bin"))
    }
    fn flush(&mut self) -> Result<()> {
        if self.buffers.is_empty() {
            return Ok(());
        }
        let started = Instant::now();
        for ((target, bin), bytes) in std::mem::take(&mut self.buffers) {
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(self.path(target, bin))?
                .write_all(&bytes)?;
            self.spooled_bytes = self.spooled_bytes.saturating_add(bytes.len() as u64);
            self.spool_file_appends += 1;
        }
        self.buffered = 0;
        self.spool_flushes += 1;
        self.spool_flush_time += started.elapsed();
        Ok(())
    }
    fn record(
        &mut self,
        target: usize,
        bins: impl Iterator<Item = usize>,
        record: &Record,
    ) -> Result<()> {
        let mut bytes = [0u8; RECORD_BYTES];
        record.write(&mut bytes.as_mut_slice())?;
        for bin in bins {
            self.used.insert((target, bin));
            self.buffers
                .entry((target, bin))
                .or_default()
                .extend_from_slice(&bytes);
            self.buffered += bytes.len();
        }
        // Flush only between records. A source read's records remain contiguous
        // within each bin even when the bounded buffer is written repeatedly.
        if self.buffered >= self.buffer_limit {
            self.flush()?;
        }
        Ok(())
    }
    pub(crate) fn deposit(
        &mut self,
        read_id: usize,
        target: usize,
        evidence: &QueryEvidence,
    ) -> Result<()> {
        ensure!(target < self.lengths.len(), "invalid variant target");
        let length = self.lengths[target];
        if length == 0 {
            return Ok(());
        }
        // Paper-style evidence counts every retained mapping record. In
        // particular a secondary reference placement must survive a primary
        // alternate placement of the same source read.
        for placement in &evidence.ranges {
            for r in &evidence.runs[placement.runs.clone()] {
                self.record(
                    target,
                    r.start / BIN..=(r.end - 1) / BIN,
                    &Record {
                        read: read_id as u64,
                        start: r.start,
                        end: r.end,
                        kind: RAW_BASE,
                        code: r.code,
                        confident: r.confident,
                        allele: Vec::new(),
                        alignment: placement.alignment,
                    },
                )?;
            }
        }
        for r in merge_runs(&evidence.runs) {
            self.record(
                target,
                r.start / BIN..=(r.end - 1) / BIN,
                &Record {
                    read: read_id as u64,
                    start: r.start,
                    end: r.end,
                    kind: BASE,
                    code: r.code,
                    confident: r.confident,
                    allele: Vec::new(),
                    alignment: 0,
                },
            )?;
        }
        // Store M spans in every intersected coordinate bin, including a small
        // right halo: normalized indels need a base on each side of the event.
        let mut spans = evidence.spans.clone();
        spans.sort_unstable_by_key(|r| (r.start, r.length, r.confident, r.alignment));
        spans.dedup_by_key(|r| (r.start, r.length, r.confident, r.alignment));
        for r in spans {
            let mut bins = BTreeSet::new();
            let mut intervals = Vec::new();
            push_wrapped(
                &mut intervals,
                r.start,
                r.start + r.length,
                length,
                self.circular[target],
                0,
                r.confident,
            );
            for interval in intervals {
                let start = interval.start.saturating_sub(MAX_INDEL + 1);
                let end = (interval.end + MAX_INDEL + 1).min(length);
                if start < end {
                    bins.extend(start / BIN..=(end - 1) / BIN);
                }
            }
            // Origin candidates also need the last base on a circular molecule.
            if self.circular[target] && r.start + r.length >= length {
                bins.insert(0);
            }
            self.record(
                target,
                bins.into_iter(),
                &Record {
                    read: read_id as u64,
                    start: r.start,
                    end: r.length,
                    kind: SPAN,
                    code: 0,
                    confident: r.confident,
                    allele: Vec::new(),
                    alignment: r.alignment,
                },
            )?;
        }
        let mut indels: BTreeMap<(Indel, u32), (bool, BTreeSet<usize>, bool)> = BTreeMap::new();
        for i in &evidence.indels {
            let entry = indels.entry((i.event.clone(), i.alignment)).or_default();
            entry.0 |= i.confident;
            entry.1.insert(i.original_position);
            entry.2 |= i.anchored;
        }
        for ((event, alignment), (confident, positions, anchored)) in indels {
            let mut nearby = Vec::new();
            if self.circular[target] {
                let start = (event.position + length - (MAX_INDEL + 1).min(length)) % length;
                push_wrapped(
                    &mut nearby,
                    start,
                    start + (2 * MAX_INDEL + 3).min(length),
                    length,
                    true,
                    0,
                    false,
                );
            } else {
                nearby.push(Run {
                    start: event.position.saturating_sub(MAX_INDEL + 1),
                    end: (event.position + MAX_INDEL + 2).min(length),
                    code: 0,
                    confident: false,
                });
            }
            let mut bins = BTreeSet::new();
            for r in nearby {
                if r.start < r.end {
                    bins.extend(r.start / BIN..=(r.end - 1) / BIN);
                }
            }
            self.record(
                target,
                bins.into_iter(),
                &Record {
                    read: read_id as u64,
                    start: event.position,
                    end: event.allele.len(),
                    kind: event.kind,
                    code: if positions.len() > 1 {
                        1
                    } else if !anchored {
                        2
                    } else {
                        0
                    },
                    confident,
                    allele: event.allele,
                    alignment,
                },
            )?;
        }
        Ok(())
    }

    fn prepare_bin(
        &self,
        target: usize,
        bin: usize,
        contigs: &[&ContigRecord],
        genes: &[Vec<super::rp::GeneAnnotation>],
    ) -> Result<PreparedBin> {
        let c = contigs[target];
        let start = bin * BIN;
        let end = (start + BIN).min(c.sequence.len());
        let path = self.path(target, bin);
        let scan_started = Instant::now();
        let (mut sites, callable, profile) = scan_bin(&path, start, end, c, self.memory_limit)?;
        let scan_time = scan_started.elapsed();
        let output_started = Instant::now();
        // A bin only touches nearby genes, plus the origin halo for a
        // circular deletion. Preserve annotation order within every site.
        let annotations: Vec<_> = genes
            .get(target)
            .into_iter()
            .flatten()
            .filter(|g| {
                (g.start < end.saturating_add(MAX_INDEL) && g.end > start)
                    || (c.circular
                        && end.saturating_add(MAX_INDEL) > c.sequence.len()
                        && g.start < MAX_INDEL)
            })
            .collect();
        let mut tsv = Vec::with_capacity(sites.len().saturating_mul(256));
        for site in &mut sites {
            assess_mapping_confidence(site, self.mapping_confidence_eligible);
            site.genes = annotations
                .iter()
                .filter(|g| overlaps(site, g.start, g.end, c.sequence.len()))
                .map(|g| g.id.to_string())
                .collect();
            write_site(&mut tsv, &c.id, site)?;
        }
        Ok(PreparedBin {
            target,
            path,
            sites,
            callable,
            tsv,
            scan_time,
            annotation_output_time: output_started.elapsed(),
            profile,
        })
    }

    pub(crate) fn finish(
        mut self,
        contigs: &[&ContigRecord],
        genes: &[Vec<super::rp::GeneAnnotation>],
    ) -> Result<Vec<VariantAssessment>> {
        let started = Instant::now();
        let spool_flush_before_finish = self.spool_flush_time;
        self.flush()?;
        let finish_spool_flush_time = self.spool_flush_time - spool_flush_before_finish;
        let mut scan_time = Duration::ZERO;
        let mut scan_profile = ScanProfile::default();
        let mut annotation_output_time = Duration::ZERO;
        let mut parallel_bin_time = Duration::ZERO;
        let mut ordered_output_time = Duration::ZERO;
        let mut sites_written = 0_u64;
        let mut output = BufWriter::new(File::create(self.out_dir.join("small_variants.tsv"))?);
        writeln!(
            output,
            "contig\tposition_0based\tend_0based_exclusive_unwrapped\tkind\treference\talternate\tA\tC\tG\tT\treference_reads\talternate_reads\tcallable_depth\tunknown_reads\tconflicting_reads\tambiguous_mapping_reads\treference_fraction\tref_fraction_ci95_low\tref_fraction_ci95_high\tsupport\tgenes\tpotential_frameshift\twraps_origin\tother_allele_reads\tunanchored_reads\tconfident_A\tconfident_C\tconfident_G\tconfident_T\tconfident_reference_reads\tconfident_alternate_reads\tconfident_other_allele_reads\tconfident_unknown_reads\tconfident_depth\tconfident_support\tconfidence\tmapping_confident_disagreement\tambiguous_mapping_evidence"
        )?;
        let mut reports: Vec<_> = contigs
            .iter()
            .map(|c| VariantAssessment::new(c, self.mapping_confidence_eligible))
            .collect();
        let used: Vec<_> = self.used.iter().copied().collect();
        let workers = rayon::current_num_threads().max(1);
        // Keep only a small wave of completed bins in RAM. Indexed collection
        // and serial reduction preserve contig/bin/site order and the exact
        // priority-based example selection independently of worker scheduling.
        for wave in used.chunks(workers.saturating_mul(2)) {
            let parallel_started = Instant::now();
            let prepared: Vec<_> = wave
                .par_iter()
                .map(|&(target, bin)| self.prepare_bin(target, bin, contigs, genes))
                .collect();
            parallel_bin_time += parallel_started.elapsed();
            let output_started = Instant::now();
            for bin in prepared {
                let bin = bin?;
                scan_time += bin.scan_time;
                scan_profile.input += bin.profile.input;
                scan_profile.snv_sweep += bin.profile.snv_sweep;
                scan_profile.indel_replay += bin.profile.indel_replay;
                scan_profile.indel_key_group_checks += bin.profile.indel_key_group_checks;
                annotation_output_time += bin.annotation_output_time;
                sites_written += bin.sites.len() as u64;
                output.write_all(&bin.tsv)?;
                let report = &mut reports[bin.target];
                report.callable_bases += bin.callable;
                for site in bin.sites {
                    summarize(report, site, contigs[bin.target].sequence.len());
                }
                fs::remove_file(bin.path)?;
            }
            ordered_output_time += output_started.elapsed();
        }
        let output_flush_started = Instant::now();
        output.flush()?;
        let output_flush_time = output_flush_started.elapsed();
        for (report, c) in reports.iter_mut().zip(contigs) {
            let unsupported = report.unsupported_snvs + report.unsupported_indels;
            let minority = report.minority_snvs + report.minority_indels;
            if !c.sequence.is_empty() {
                report.unsupported_per_mb_assembly =
                    unsupported as f64 * 1e6 / c.sequence.len() as f64;
                report.minority_per_mb_assembly = minority as f64 * 1e6 / c.sequence.len() as f64;
            }
            if report.callable_bases > 0 {
                report.unsupported_per_mb_callable =
                    Some(report.unsupported_snvs as f64 * 1e6 / report.callable_bases as f64);
                report.minority_per_mb_callable =
                    Some(report.minority_snvs as f64 * 1e6 / report.callable_bases as f64);
            }
            report.affected_genes.sort();
            report.affected_genes.dedup();
            report.frameshift_genes.sort();
            report.frameshift_genes.dedup();
            report.sites.sort_unstable_by_key(|site| site.position);
        }
        let elapsed = started.elapsed();
        let accounted =
            finish_spool_flush_time + parallel_bin_time + ordered_output_time + output_flush_time;
        log::info!(
            "Variant evidence summary: {} bins, {} sites; {:.3} GB spooled in {:.3}s ({} flushes, {} file appends); finalization {:.3}s: parallel bins {:.3}s with {} workers (worker-summed scans {:.3}s: input {:.3}s, SNV sweep {:.3}s, indel replay {:.3}s, {} indel key/group checks; annotation/TSV {:.3}s), ordered output/aggregation {:.3}s, final spool/TSV flush {:.3}s, other {:.3}s; {:.3} GB TSV",
            self.used.len(),
            sites_written,
            self.spooled_bytes as f64 / 1e9,
            self.spool_flush_time.as_secs_f64(),
            self.spool_flushes,
            self.spool_file_appends,
            elapsed.as_secs_f64(),
            parallel_bin_time.as_secs_f64(),
            workers,
            scan_time.as_secs_f64(),
            scan_profile.input.as_secs_f64(),
            scan_profile.snv_sweep.as_secs_f64(),
            scan_profile.indel_replay.as_secs_f64(),
            scan_profile.indel_key_group_checks,
            annotation_output_time.as_secs_f64(),
            ordered_output_time.as_secs_f64(),
            (finish_spool_flush_time + output_flush_time).as_secs_f64(),
            elapsed.saturating_sub(accounted).as_secs_f64(),
            output.get_ref().metadata().map_or(0, |m| m.len()) as f64 / 1e9,
        );
        Ok(reports)
    }
}

fn overlaps(site: &VariantSite, start: usize, end: usize, length: usize) -> bool {
    if site.kind == "insertion" {
        start < site.position && site.position < end
    } else if site.end <= length {
        start < site.end && site.position < end
    } else {
        start < site.end % length || site.position < end
    }
}

fn classify(reference: Option<u64>, depth: u64) -> (&'static str, Option<f64>, Option<[f64; 2]>) {
    let Some(reference) = reference else {
        return ("ambiguous_reference", None, None);
    };
    if depth == 0 {
        return ("low_depth", None, None);
    }
    let p = reference as f64 / depth as f64;
    let n = depth as f64;
    let z2 = 3.841458820694124;
    let center = (p + z2 / (2.0 * n)) / (1.0 + z2 / n);
    let half = (z2 * (p * (1.0 - p) / n + z2 / (4.0 * n * n))).sqrt() / (1.0 + z2 / n);
    let category = if depth < MIN_DEPTH {
        "low_depth"
    } else if reference == 0 {
        "unsupported"
    } else if p < 0.5 {
        "minority"
    } else {
        "majority"
    };
    (
        category,
        Some(p),
        Some([(center - half).max(0.0), (center + half).min(1.0)]),
    )
}

fn assess_mapping_confidence(site: &mut VariantSite, eligible: bool) {
    let raw_call = matches!(site.support.as_str(), "unsupported" | "minority");
    let status = if !eligible {
        "partitioned_reference"
    } else if site.support == "unassessed_conflicting"
        || (site.confident_depth < MIN_DEPTH && site.conflicting_reads > 0)
    {
        "unassessed_conflicting"
    } else if site.support == "ambiguous_reference" {
        "ambiguous_reference"
    } else if site.confident_depth == 0 {
        "no_confident_votes"
    } else if site.confident_depth < MIN_DEPTH {
        "low_confident_depth"
    } else if site.confident_support != site.support {
        "discordant_confident_support"
    } else if raw_call {
        "mapping_confident"
    } else {
        "reference_supported"
    };
    site.confidence = status.into();
    site.mapping_confident_disagreement = status == "mapping_confident";
    site.ambiguous_mapping_evidence = raw_call && !site.mapping_confident_disagreement;
}

#[derive(Default, Debug, PartialEq, Eq)]
struct IndelCounts {
    reference: u64,
    alternate: u64,
    conflicting: u64,
    ambiguous: u64,
    other: u64,
    unanchored: u64,
    confident_reference: u64,
    confident_alternate: u64,
    confident_other: u64,
}

fn span_supports(span: &Record, event: &Indel, length: usize, circular: bool) -> bool {
    let deleted = if event.kind == DELETION {
        event.allele.len()
    } else {
        0
    };
    if circular {
        let left = (event.position + length - 1) % length;
        let offset = (left + length - span.start) % length;
        offset + deleted + 2 <= span.end
    } else {
        event.position > 0
            && event.position + deleted < length
            && span.start < event.position
            && span.start + span.end > event.position + deleted
    }
}

#[derive(Default)]
struct ScanProfile {
    input: Duration,
    snv_sweep: Duration,
    indel_replay: Duration,
    /// Number of visits to a bin's indel keys across read/placement cohorts.
    indel_key_group_checks: u64,
}

fn scan_bin(
    path: &Path,
    start: usize,
    end: usize,
    c: &ContigRecord,
    memory_limit: usize,
) -> Result<(Vec<VariantSite>, u64, ScanProfile)> {
    let input_started = Instant::now();
    // Differences yield exact per-base counts with O(BIN) retained storage.
    let mut diffs = vec![[0i64; 15]; end - start + 1];
    let mut candidates: BTreeMap<Indel, IndelCounts> = BTreeMap::new();
    let mut reader = BufReader::new(File::open(path)?);
    while let Some(r) = Record::read(&mut reader)? {
        if matches!(r.kind, BASE | RAW_BASE) {
            let a = r.start.max(start);
            let b = r.end.min(end);
            if a >= b {
                continue;
            }
            let code = r.code as usize;
            ensure!(code < 7, "corrupt variant base code");
            if r.kind == RAW_BASE {
                diffs[a - start][code] += 1;
                diffs[b - start][code] -= 1;
            } else if r.code == CONFLICT {
                // This is a distinct-source-read ambiguity statistic, not an
                // alignment observation or evidence to erase raw alleles.
                diffs[a - start][CONFLICT as usize] += 1;
                diffs[b - start][CONFLICT as usize] -= 1;
            }
            if r.kind == RAW_BASE && !r.confident {
                diffs[a - start][7] += 1;
                diffs[b - start][7] -= 1;
            } else if r.kind == BASE && r.confident {
                diffs[a - start][8 + code] += 1;
                diffs[b - start][8 + code] -= 1;
            }
        } else if matches!(r.kind, INSERTION | DELETION) && (start..end).contains(&r.start) {
            candidates
                .entry(Indel {
                    position: r.start,
                    kind: r.kind,
                    allele: r.allele,
                })
                .or_default();
            ensure!(
                candidates.len().saturating_mul(256) < memory_limit,
                "small-variant bin has too many distinct indel alleles; increase --memory-gb"
            );
        }
    }
    let mut profile = ScanProfile {
        input: input_started.elapsed(),
        ..ScanProfile::default()
    };
    let snv_started = Instant::now();
    let (mut values, mut callable) = ([0i64; 15], 0);
    let mut sites = Vec::new();
    for (offset, difference) in diffs.iter().enumerate().take(end - start) {
        for (v, d) in values.iter_mut().zip(difference) {
            *v += d;
        }
        let position = start + offset;
        let refcode = base_code(c.sequence[position]);
        let mut counts: [u64; 4] = std::array::from_fn(|i| values[i + 1] as u64);
        if refcode != UNKNOWN {
            counts[refcode as usize - 1] += values[0] as u64;
        }
        let mut confident_counts: [u64; 4] = std::array::from_fn(|i| values[9 + i] as u64);
        if refcode != UNKNOWN {
            confident_counts[refcode as usize - 1] += values[8] as u64;
        }
        let confident_depth = confident_counts.iter().sum();
        let confident_reference =
            (refcode != UNKNOWN).then(|| confident_counts[refcode as usize - 1]);
        let confident_alternate = (1..=4)
            .filter(|&i| i != refcode as usize)
            .map(|i| values[8 + i] as u64)
            .sum();
        let (confident_support, _, _) = classify(confident_reference, confident_depth);
        let depth: u64 = counts.iter().sum();
        if refcode != UNKNOWN && depth >= MIN_DEPTH {
            callable += 1;
        }
        let alternate: u64 = (1..=4)
            .filter(|&i| i != refcode as usize)
            .map(|i| values[i] as u64)
            .sum();
        if alternate == 0 && values[CONFLICT as usize] == 0 {
            continue;
        }
        let reference = (refcode != UNKNOWN).then(|| counts[refcode as usize - 1]);
        let (mut support, fraction, ci) = classify(reference, depth);
        if depth < MIN_DEPTH && values[CONFLICT as usize] > 0 {
            support = "unassessed_conflicting";
        }
        let max = counts
            .iter()
            .enumerate()
            .filter(|(i, count)| *i + 1 != refcode as usize && **count > 0)
            .max_by_key(|(_, count)| **count)
            .map(|(i, _)| b"ACGT"[i])
            .unwrap_or(b'N');
        sites.push(VariantSite {
            position,
            end: position + 1,
            wraps_origin: false,
            kind: "snv".into(),
            reference: (c.sequence[position] as char).to_string(),
            alternate: (max as char).to_string(),
            base_counts: counts,
            reference_reads: reference.unwrap_or(0),
            alternate_reads: alternate,
            other_allele_reads: 0,
            unanchored_reads: 0,
            callable_depth: depth,
            unknown_reads: values[5] as u64,
            conflicting_reads: values[6] as u64,
            ambiguous_mapping_reads: values[7] as u64,
            confident_base_counts: confident_counts,
            confident_reference_reads: confident_reference.unwrap_or(0),
            confident_alternate_reads: confident_alternate,
            confident_other_allele_reads: 0,
            confident_unknown_reads: values[13] as u64,
            confident_depth,
            confident_support: confident_support.into(),
            confidence: String::new(),
            mapping_confident_disagreement: false,
            ambiguous_mapping_evidence: false,
            reference_fraction: fraction,
            reference_fraction_ci95: ci,
            support: support.into(),
            genes: Vec::new(),
            frameshift: false,
        });
    }
    profile.snv_sweep = snv_started.elapsed();
    let indel_started = Instant::now();
    // Read-group replay establishes per-allele reference/alternate/conflict
    // votes, deduplicating supplementary alignments and doubled circle copies.
    if !candidates.is_empty() {
        let keys: Vec<_> = candidates.keys().cloned().collect();
        let mut reader = BufReader::new(File::open(path)?);
        let (mut current, mut group) = (None, Vec::new());
        while let Some(record) = Record::read(&mut reader)? {
            if current.is_some_and(|r| r != record.read) {
                let evaluations = count_indel_evidence(
                    &group,
                    &keys,
                    &mut candidates,
                    c.sequence.len(),
                    c.circular,
                );
                profile.indel_key_group_checks += keys.len() as u64 * evaluations as u64;
                group.clear();
            }
            current = Some(record.read);
            group.push(record);
            ensure!(
                group
                    .len()
                    .saturating_mul(std::mem::size_of::<Record>() + MAX_INDEL)
                    < memory_limit,
                "a read has too much small-variant evidence; increase --memory-gb"
            );
        }
        let evaluations =
            count_indel_evidence(&group, &keys, &mut candidates, c.sequence.len(), c.circular);
        profile.indel_key_group_checks += keys.len() as u64 * evaluations as u64;
        for (event, counts) in candidates {
            let depth = counts.reference + counts.alternate + counts.other;
            let (mut support, fraction, ci) = classify(Some(counts.reference), depth);
            if depth < MIN_DEPTH && counts.unanchored > 0 {
                support = "unassessed_anchors";
            }
            if depth < MIN_DEPTH && counts.conflicting > 0 {
                support = "unassessed_conflicting";
            }
            let sequence = String::from_utf8(event.allele).context("non-DNA indel")?;
            let is_deletion = event.kind == DELETION;
            let length = sequence.len();
            let confident_depth =
                counts.confident_reference + counts.confident_alternate + counts.confident_other;
            let (confident_support, _, _) =
                classify(Some(counts.confident_reference), confident_depth);
            sites.push(VariantSite {
                position: event.position,
                end: event.position + if is_deletion { length } else { 0 },
                wraps_origin: is_deletion && event.position + length > c.sequence.len(),
                kind: if is_deletion { "deletion" } else { "insertion" }.into(),
                reference: if is_deletion {
                    sequence.clone()
                } else {
                    "-".into()
                },
                alternate: if is_deletion { "-".into() } else { sequence },
                base_counts: [0; 4],
                reference_reads: counts.reference,
                alternate_reads: counts.alternate,
                other_allele_reads: counts.other,
                unanchored_reads: counts.unanchored,
                callable_depth: depth,
                unknown_reads: 0,
                conflicting_reads: counts.conflicting,
                ambiguous_mapping_reads: counts.ambiguous,
                confident_base_counts: [0; 4],
                confident_reference_reads: counts.confident_reference,
                confident_alternate_reads: counts.confident_alternate,
                confident_other_allele_reads: counts.confident_other,
                confident_unknown_reads: 0,
                confident_depth,
                confident_support: confident_support.into(),
                confidence: String::new(),
                mapping_confident_disagreement: false,
                ambiguous_mapping_evidence: false,
                reference_fraction: fraction,
                reference_fraction_ci95: ci,
                support: support.into(),
                genes: Vec::new(),
                frameshift: length % 3 != 0,
            });
        }
    }
    profile.indel_replay = indel_started.elapsed();
    sites.sort_unstable_by(|a, b| {
        (a.position, &a.kind, &a.alternate).cmp(&(b.position, &b.kind, &b.alternate))
    });
    Ok((sites, callable, profile))
}

fn events_overlap(a: &Indel, b: &Indel, length: usize, circular: bool) -> bool {
    let la = if a.kind == DELETION {
        a.allele.len()
    } else {
        0
    };
    let lb = if b.kind == DELETION {
        b.allele.len()
    } else {
        0
    };
    if circular {
        let d = (a.position + length - b.position) % length;
        d <= lb || (length - d) % length <= la
    } else {
        a.position <= b.position + lb && b.position <= a.position + la
    }
}

fn count_indel_evidence(
    group: &[Record],
    keys: &[Indel],
    counts: &mut BTreeMap<Indel, IndelCounts>,
    length: usize,
    circular: bool,
) -> usize {
    let useful: Vec<_> = group
        .iter()
        .filter(|r| matches!(r.kind, SPAN | INSERTION | DELETION))
        .collect();
    if let Some(first) = useful.first()
        && useful
            .iter()
            .all(|record| record.alignment == first.alignment)
    {
        // With one retained placement, the raw alignment-record cohort and
        // the optional unique-read cohort contain exactly the same records.
        // Evaluate each allele once while updating both sets of counters.
        count_indel_group(
            &useful,
            keys,
            counts,
            length,
            circular,
            IndelCountMode::Both,
        );
        return 1;
    }
    let mut alignments: BTreeMap<u32, Vec<&Record>> = BTreeMap::new();
    for &record in &useful {
        alignments.entry(record.alignment).or_default().push(record);
    }
    // The source-read cohort is unchanged and supplies only confidence and
    // conflict diagnostics. Every mapping record independently supplies raw
    // alleles, including a reference secondary of a read with another ALT.
    count_indel_group(
        &useful,
        keys,
        counts,
        length,
        circular,
        IndelCountMode::ReadConfidence,
    );
    for records in alignments.values() {
        count_indel_group(records, keys, counts, length, circular, IndelCountMode::Raw);
    }
    1 + alignments.len()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum IndelCountMode {
    Raw,
    ReadConfidence,
    Both,
}

fn count_indel_group(
    group: &[&Record],
    keys: &[Indel],
    counts: &mut BTreeMap<Indel, IndelCounts>,
    length: usize,
    circular: bool,
    mode: IndelCountMode,
) {
    let raw = mode != IndelCountMode::ReadConfidence;
    let read_confidence = mode != IndelCountMode::Raw;
    let spans: Vec<_> = group.iter().copied().filter(|r| r.kind == SPAN).collect();
    let observed: Vec<_> = group
        .iter()
        .copied()
        .filter(|r| matches!(r.kind, INSERTION | DELETION))
        .map(|r| {
            (
                Indel {
                    position: r.start,
                    kind: r.kind,
                    allele: r.allele.clone(),
                },
                r.confident,
                r.alignment,
                r.code,
            )
        })
        .collect();
    for key in keys {
        let overlapping: Vec<_> = observed
            .iter()
            .filter(|(event, _, _, _)| events_overlap(key, event, length, circular))
            .collect();
        let distinct: BTreeSet<_> = overlapping
            .iter()
            .filter(|(_, _, _, code)| *code == 0)
            .map(|(event, _, _, _)| event)
            .collect();
        let alternative = distinct.contains(key);
        let other = !distinct.is_empty() && !alternative;
        let unanchored = overlapping.iter().any(|(_, _, _, code)| *code == 2);
        let conflicting =
            distinct.len() > 1 || overlapping.iter().any(|(_, _, _, code)| *code == 1);
        let confident_alt = overlapping
            .iter()
            .any(|(event, confident, _, code)| event == key && *confident && *code == 0);
        let is_reference_span = |s: &&Record| {
            span_supports(s, key, length, circular)
                // `overlapping` already applies the exact same event predicate.
                // Reusing it avoids rechecking every other indel for each M span.
                && !overlapping.iter().any(|(_, _, alignment, _)| *alignment == s.alignment)
        };
        let reference = spans.iter().any(is_reference_span);
        if !alternative && !other && !reference && !conflicting && !unanchored {
            continue;
        }
        let count = counts.get_mut(key).unwrap();
        // An indel's own M block can span its normalized position after a
        // homopolymer shift. Exclude that alignment from reference votes while
        // still detecting an incompatible reference vote from another mapping.
        if conflicting || ((alternative || other) && reference) {
            if read_confidence {
                count.conflicting += 1;
            }
        } else if alternative {
            if raw {
                count.alternate += 1;
                if !confident_alt {
                    count.ambiguous += 1;
                }
            }
            if read_confidence && confident_alt {
                count.confident_alternate += 1;
            }
        } else if other {
            let confident = overlapping
                .iter()
                .any(|(_, confident, _, code)| *confident && *code == 0);
            if raw {
                count.other += 1;
                if !confident {
                    count.ambiguous += 1;
                }
            }
            if read_confidence && confident {
                count.confident_other += 1;
            }
        } else if reference {
            let confident = spans.iter().any(|s| s.confident && is_reference_span(s));
            if raw {
                count.reference += 1;
                if !confident {
                    count.ambiguous += 1;
                }
            }
            if read_confidence && confident {
                count.confident_reference += 1;
            }
        } else if unanchored && raw {
            count.unanchored += 1;
        }
    }
}

fn summarize(report: &mut VariantAssessment, site: VariantSite, length: usize) {
    let snv = site.kind == "snv";
    if snv {
        report.snv_sites += 1;
    } else {
        report.indel_sites += 1;
    }
    let b = site.position / length.div_ceil(2000).max(100);
    let bin = &mut report.bins[b];
    if snv {
        bin.snv_sites += 1;
    } else {
        bin.indel_sites += 1;
    }
    match site.support.as_str() {
        "unsupported" => {
            bin.unsupported += 1;
            if snv {
                report.unsupported_snvs += 1;
                bin.unsupported_snvs += 1;
            } else {
                report.unsupported_indels += 1;
                bin.unsupported_indels += 1;
            }
        }
        "minority" => {
            bin.minority += 1;
            if snv {
                report.minority_snvs += 1;
                bin.minority_snvs += 1;
            } else {
                report.minority_indels += 1;
                bin.minority_indels += 1;
            }
        }
        "low_depth" => {
            bin.low_depth += 1;
            report.low_depth_sites += 1;
        }
        "ambiguous_reference" => {
            report.ambiguous_reference_sites += 1;
            report.unassessed_sites += 1;
            bin.unassessed += 1;
        }
        "unassessed_anchors" | "unassessed_conflicting" => {
            report.unassessed_sites += 1;
            bin.unassessed += 1;
        }
        _ => {}
    }
    if site.mapping_confident_disagreement {
        match (snv, site.support.as_str()) {
            (true, "unsupported") => {
                report.mapping_confident_unsupported_snvs += 1;
                bin.mapping_confident_unsupported_snvs += 1;
            }
            (true, "minority") => {
                report.mapping_confident_minority_snvs += 1;
                bin.mapping_confident_minority_snvs += 1;
            }
            (false, "unsupported") => {
                report.mapping_confident_unsupported_indels += 1;
                bin.mapping_confident_unsupported_indels += 1;
            }
            (false, "minority") => {
                report.mapping_confident_minority_indels += 1;
                bin.mapping_confident_minority_indels += 1;
            }
            _ => unreachable!("mapping disagreement requires a raw disagreement"),
        }
        for gene in &site.genes {
            unique_gene(&mut report.mapping_confident_affected_genes, gene);
            if site.frameshift {
                unique_gene(&mut report.mapping_confident_frameshift_genes, gene);
            }
        }
    } else if site.ambiguous_mapping_evidence {
        report.ambiguous_evidence_sites += 1;
        bin.ambiguous_evidence_sites += 1;
    }
    if matches!(site.support.as_str(), "unsupported" | "minority") {
        for gene in &site.genes {
            unique_gene(&mut report.affected_genes, gene);
            if site.support == "unsupported" {
                unique_gene(&mut report.unsupported_genes, gene);
            } else {
                unique_gene(&mut report.minority_genes, gene);
            }
            if site.frameshift {
                unique_gene(&mut report.frameshift_genes, gene);
            }
        }
    }
    if report.sites.len() < MAX_EXAMPLES {
        report.sites.push(site);
    } else {
        report.sites_truncated = true;
        let priority = example_priority(&site);
        if priority > 0 {
            let cursor = if priority == 2 {
                &mut report.replaceable_mapping_example
            } else {
                &mut report.replaceable_example
            };
            while *cursor < report.sites.len()
                && example_priority(&report.sites[*cursor]) >= priority
            {
                *cursor += 1;
            }
            if *cursor < report.sites.len() {
                report.sites[*cursor] = site;
                *cursor += 1;
            }
        }
    }
}

fn example_priority(site: &VariantSite) -> u8 {
    if site.mapping_confident_disagreement {
        2
    } else if matches!(site.support.as_str(), "unsupported" | "minority") {
        1
    } else {
        0
    }
}

fn unique_gene(genes: &mut Vec<String>, id: &str) {
    if let Err(index) = genes.binary_search_by(|g| g.as_str().cmp(id)) {
        genes.insert(index, id.into());
    }
}

fn write_site(writer: &mut impl Write, contig: &str, site: &VariantSite) -> Result<()> {
    let fraction = site
        .reference_fraction
        .map(|v| format!("{v:.6}"))
        .unwrap_or_default();
    let ci = site
        .reference_fraction_ci95
        .map(|v| [format!("{:.6}", v[0]), format!("{:.6}", v[1])])
        .unwrap_or_default();
    write!(
        writer,
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        contig,
        site.position,
        site.end,
        site.kind,
        site.reference,
        site.alternate,
        site.base_counts[0],
        site.base_counts[1],
        site.base_counts[2],
        site.base_counts[3],
        site.reference_reads,
        site.alternate_reads,
        site.callable_depth,
        site.unknown_reads,
        site.conflicting_reads,
        site.ambiguous_mapping_reads,
        fraction,
        ci[0],
        ci[1],
        site.support,
        site.genes.join(","),
        site.frameshift,
        site.wraps_origin,
        site.other_allele_reads,
        site.unanchored_reads
    )?;
    writeln!(
        writer,
        "\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        site.confident_base_counts[0],
        site.confident_base_counts[1],
        site.confident_base_counts[2],
        site.confident_base_counts[3],
        site.confident_reference_reads,
        site.confident_alternate_reads,
        site.confident_other_allele_reads,
        site.confident_unknown_reads,
        site.confident_depth,
        site.confident_support,
        site.confidence,
        site.mapping_confident_disagreement,
        site.ambiguous_mapping_evidence
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn indel_record(kind: u8, start: usize, end: usize, allele: &[u8]) -> Record {
        Record {
            read: 1,
            start,
            end,
            kind,
            code: 0,
            confident: true,
            allele: allele.to_vec(),
            alignment: 7,
        }
    }

    fn assert_indel_dispatch(
        name: &str,
        key: Indel,
        group: &[Record],
        circular: bool,
        expected: IndelCounts,
        evaluations: usize,
    ) {
        let keys = [key.clone()];
        let mut actual = BTreeMap::from([(key.clone(), IndelCounts::default())]);
        assert_eq!(
            count_indel_evidence(group, &keys, &mut actual, 20, circular),
            evaluations,
            "{name}: evaluator calls"
        );

        // The original path evaluates the source-read cohort separately from
        // every retained alignment, even when those cohorts are identical.
        let useful: Vec<_> = group
            .iter()
            .filter(|r| matches!(r.kind, SPAN | INSERTION | DELETION))
            .collect();
        let mut generic = BTreeMap::from([(key.clone(), IndelCounts::default())]);
        count_indel_group(
            &useful,
            &keys,
            &mut generic,
            20,
            circular,
            IndelCountMode::ReadConfidence,
        );
        let mut alignments: BTreeMap<u32, Vec<&Record>> = BTreeMap::new();
        for record in useful {
            alignments.entry(record.alignment).or_default().push(record);
        }
        for records in alignments.values() {
            count_indel_group(
                records,
                &keys,
                &mut generic,
                20,
                circular,
                IndelCountMode::Raw,
            );
        }
        assert_eq!(actual, generic, "{name}: generic equivalence");
        assert_eq!(actual[&key], expected, "{name}: allele support");
    }

    #[test]
    fn single_alignment_indel_scan_preserves_raw_and_confident_votes() {
        let key = Indel {
            position: 8,
            kind: INSERTION,
            allele: b"A".to_vec(),
        };
        for confident in [false, true] {
            let mut span = indel_record(SPAN, 0, 20, b"");
            span.confident = confident;
            assert_indel_dispatch(
                "reference",
                key.clone(),
                &[span],
                false,
                IndelCounts {
                    reference: 1,
                    ambiguous: u64::from(!confident),
                    confident_reference: u64::from(confident),
                    ..Default::default()
                },
                1,
            );
            for (allele, is_alt) in [(b"A".as_slice(), true), (b"G".as_slice(), false)] {
                let mut event = indel_record(INSERTION, 8, 1, allele);
                event.confident = confident;
                assert_indel_dispatch(
                    "alternate or other allele with its own reference-spanning M blocks",
                    key.clone(),
                    &[
                        indel_record(SPAN, 0, 12, b""),
                        indel_record(SPAN, 12, 8, b""),
                        event,
                    ],
                    false,
                    IndelCounts {
                        alternate: u64::from(is_alt),
                        other: u64::from(!is_alt),
                        ambiguous: u64::from(!confident),
                        confident_alternate: u64::from(is_alt && confident),
                        confident_other: u64::from(!is_alt && confident),
                        ..Default::default()
                    },
                    1,
                );
            }
        }
        for code in [1, 2] {
            let mut event = indel_record(INSERTION, 8, 1, b"A");
            event.code = code;
            assert_indel_dispatch(
                "complex or unanchored event",
                key.clone(),
                &[event],
                false,
                IndelCounts {
                    conflicting: u64::from(code == 1),
                    unanchored: u64::from(code == 2),
                    ..Default::default()
                },
                1,
            );
        }
        assert_indel_dispatch(
            "incompatible clean events",
            key.clone(),
            &[
                indel_record(INSERTION, 8, 1, b"A"),
                indel_record(INSERTION, 8, 1, b"G"),
            ],
            false,
            IndelCounts {
                conflicting: 1,
                ..Default::default()
            },
            1,
        );
        let mut unrelated_base = indel_record(RAW_BASE, 8, 9, b"");
        unrelated_base.alignment = 99;
        assert_indel_dispatch(
            "uninformative span and unrelated base record",
            key,
            &[indel_record(SPAN, 0, 5, b""), unrelated_base],
            false,
            IndelCounts::default(),
            1,
        );
    }

    #[test]
    fn indel_scan_dispatch_preserves_circular_and_multiple_alignment_semantics() {
        assert_indel_dispatch(
            "reference span wrapping the origin",
            Indel {
                position: 0,
                kind: INSERTION,
                allele: b"A".to_vec(),
            },
            &[indel_record(SPAN, 17, 8, b"")],
            true,
            IndelCounts {
                reference: 1,
                confident_reference: 1,
                ..Default::default()
            },
            1,
        );
        assert_indel_dispatch(
            "deletion wrapping the origin",
            Indel {
                position: 19,
                kind: DELETION,
                allele: b"AC".to_vec(),
            },
            &[
                indel_record(SPAN, 16, 8, b""),
                indel_record(DELETION, 19, 2, b"AC"),
            ],
            true,
            IndelCounts {
                alternate: 1,
                confident_alternate: 1,
                ..Default::default()
            },
            1,
        );
        let mut secondary_reference = indel_record(SPAN, 0, 20, b"");
        secondary_reference.alignment = 8;
        secondary_reference.confident = false;
        assert_indel_dispatch(
            "separate reference and alternate mappings retain both raw votes",
            Indel {
                position: 8,
                kind: INSERTION,
                allele: b"A".to_vec(),
            },
            &[
                indel_record(SPAN, 0, 20, b""),
                indel_record(INSERTION, 8, 1, b"A"),
                secondary_reference,
            ],
            false,
            IndelCounts {
                reference: 1,
                alternate: 1,
                conflicting: 1,
                ambiguous: 1,
                ..Default::default()
            },
            3,
        );
    }

    fn mapping(
        cigar: &str,
        start: usize,
        reference_length: usize,
        query_start: usize,
        query_end: usize,
        strand: Strand,
    ) -> Mapping {
        let mut m = Mapping {
            target_name: Arc::from("test"),
            target_id: 0,
            target_len: reference_length,
            target_start: start,
            target_end: start,
            query_start,
            query_end,
            strand,
            mapq: 60,
            is_primary: true,
            is_supplementary: false,
            is_zdrop_rescued: false,
            is_spliced: false,
            trans_strand: None,
            matches: 0,
            block_len: 0,
            edit_distance: 0,
            cigar: Some(cigar.into()),
            cigar_ops: None,
            full_cigar: None,
            cs: None,
            md: None,
            score: 100,
            divergence: 0.0,
            sa_tag: None,
        };
        for (n, op) in operations(&m).unwrap() {
            if op != b'I' {
                m.target_end += n;
            }
            if op == b'M' {
                m.matches += n;
            }
            m.block_len += n;
        }
        m
    }
    fn contig(sequence: &[u8], circular: bool) -> ContigRecord {
        ContigRecord {
            id: "test".into(),
            sequence: sequence.to_vec(),
            coverage: 0.0,
            circular,
        }
    }
    fn analyze(c: &ContigRecord, reads: Vec<(Vec<u8>, Vec<Mapping>)>) -> VariantAssessment {
        analyze_with_eligibility(c, reads, true)
    }
    fn analyze_with_eligibility(
        c: &ContigRecord,
        reads: Vec<(Vec<u8>, Vec<Mapping>)>,
        eligible: bool,
    ) -> VariantAssessment {
        let scratch = tempfile::tempdir().unwrap();
        let output = tempfile::tempdir().unwrap();
        let mut spool = VariantSpools::new(scratch.path(), output.path(), &[c], 1).unwrap();
        spool.set_mapping_confidence_eligible(eligible);
        for (i, (sequence, mappings)) in reads.into_iter().enumerate() {
            let mut evidence = QueryEvidence::default();
            for m in mappings {
                evidence.add_mapping(&sequence, &c.sequence, c.circular, &m);
            }
            spool.deposit(i, 0, &evidence).unwrap();
        }
        spool.finish(&[c], &[]).unwrap().remove(0)
    }
    fn matched(sequence: Vec<u8>, reverse: bool) -> (Vec<u8>, Vec<Mapping>) {
        let len = sequence.len();
        if reverse {
            let mut read = b"NN".to_vec();
            read.extend(sequence.iter().rev().map(|&b| complement(b)));
            read.push(b'N');
            (
                read,
                vec![mapping(
                    &format!("{len}M"),
                    0,
                    len,
                    2,
                    len + 2,
                    Strand::Reverse,
                )],
            )
        } else {
            (
                sequence,
                vec![mapping(&format!("{len}M"), 0, len, 0, len, Strand::Forward)],
            )
        }
    }

    #[test]
    fn parallel_bin_finalization_preserves_tsv_reports_and_example_selection() {
        let length = 3 * BIN + 117;
        let sequence: Vec<_> = (0..length).map(|i| b"ACGT"[i % 4]).collect();
        let contigs: Vec<_> = [false, true]
            .into_iter()
            .enumerate()
            .map(|(i, circular)| {
                let mut c = contig(&sequence, circular);
                c.id = format!("contig_{i}");
                c
            })
            .collect();
        let references: Vec<_> = contigs.iter().collect();
        let genes: Vec<_> = contigs
            .iter()
            .map(|_| {
                vec![
                    super::super::rp::GeneAnnotation {
                        id: 7,
                        start: BIN - 20,
                        end: BIN + 20,
                        strand: "+".into(),
                        window_edge: false,
                    },
                    super::super::rp::GeneAnnotation {
                        id: 2,
                        start: 0,
                        end: length,
                        strand: "-".into(),
                        window_edge: false,
                    },
                ]
            })
            .collect();
        let run = |threads| {
            let scratch = tempfile::tempdir().unwrap();
            let output = tempfile::tempdir().unwrap();
            let mut spool =
                VariantSpools::new(scratch.path(), output.path(), &references, 1).unwrap();
            for (target, c) in contigs.iter().enumerate() {
                let mut query = c.sequence.clone();
                for position in (6..length).step_by(11) {
                    query[position] = if query[position] == b'A' { b'C' } else { b'A' };
                }
                let breakpoint = BIN - 2;
                query.insert(breakpoint, b'G');
                let m = mapping(
                    &format!("{breakpoint}M1I{}M", length - breakpoint),
                    0,
                    length,
                    0,
                    query.len(),
                    Strand::Forward,
                );
                let mut evidence = QueryEvidence::default();
                evidence.add_mapping(&query, &c.sequence, c.circular, &m);
                for read in 0..12 {
                    spool.deposit(read, target, &evidence).unwrap();
                }
            }
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let reports = pool.install(|| spool.finish(&references, &genes)).unwrap();
            assert!(reports.iter().all(|r| r.sites_truncated));
            assert!(reports.iter().all(|r| r.unsupported_snvs > 2000));
            assert!(reports.iter().all(|r| r.unsupported_indels == 1));
            (
                fs::read(output.path().join("small_variants.tsv")).unwrap(),
                serde_json::to_vec(&reports).unwrap(),
            )
        };
        assert_eq!(run(1), run(4));
    }

    #[test]
    fn forward_reverse_snv_zero_minority_tie_and_low_depth() {
        let c = contig(b"GACGTACCGTACG", false);
        let mut alternate = c.sequence.clone();
        alternate[4] = b'A';
        for (refs, alts, expected) in [
            (0, 12, "unsupported"),
            (3, 9, "minority"),
            (6, 6, "majority"),
            (0, 9, "low_depth"),
        ] {
            let reads = (0..refs)
                .map(|i| matched(c.sequence.clone(), i % 2 == 0))
                .chain((0..alts).map(|i| matched(alternate.clone(), i % 2 == 0)))
                .collect();
            let report = analyze(&c, reads);
            let site = &report.sites[0];
            assert_eq!(site.position, 4);
            assert_eq!(site.reference_reads, refs);
            assert_eq!(site.alternate_reads, alts);
            assert_eq!(site.support, expected);
            assert_eq!(
                report.callable_bases,
                if refs + alts >= 10 {
                    c.sequence.len() as u64
                } else {
                    0
                }
            );
            assert_eq!(site.base_counts, [alts, 0, 0, refs]);
        }
    }

    #[test]
    fn homopolymer_shifted_indels_share_an_allele_but_preserve_mapping_record_counts() {
        let c = contig(b"CAAAAAGTAC", false);
        for (read, cigars, kind) in [
            (b"CAAAAAAGTAC".to_vec(), ["2M1I8M", "5M1I5M"], "insertion"),
            (b"CAAAAGTAC".to_vec(), ["2M1D7M", "5M1D4M"], "deletion"),
        ] {
            let reads = (0..12)
                .map(|_| {
                    let mut secondary = mapping(cigars[1], 0, 10, 0, read.len(), Strand::Forward);
                    secondary.is_primary = false;
                    (
                        read.clone(),
                        vec![
                            mapping(cigars[0], 0, 10, 0, read.len(), Strand::Forward),
                            secondary,
                        ],
                    )
                })
                .collect();
            let report = analyze(&c, reads);
            let sites: Vec<_> = report.sites.iter().filter(|s| s.kind == kind).collect();
            assert_eq!(sites.len(), 1);
            assert_eq!(sites[0].position, 1);
            // Both CIGAR placements count in the paper-style pileup. They
            // share one canonical allele and one confidence vote per source.
            assert_eq!(sites[0].alternate_reads, 24);
            assert_eq!(sites[0].confident_alternate_reads, 12);
            assert_eq!(sites[0].reference_reads, 0);
            assert_eq!(sites[0].conflicting_reads, 0);
            assert_eq!(sites[0].support, "unsupported");
        }
    }

    #[test]
    fn circular_copy_and_wrapping_snv_are_not_double_counted() {
        let c = contig(b"ACGTACGT", true);
        let mut query = b"GTACG".to_vec();
        query[2] = b'T'; // target position0
        let reads = (0..12)
            .map(|_| {
                (
                    query.clone(),
                    vec![
                        mapping("5M", 6, 16, 0, 5, Strand::Forward),
                        mapping("5M", 14, 24, 0, 5, Strand::Forward),
                    ],
                )
            })
            .collect();
        let report = analyze(&c, reads);
        let site = &report.sites[0];
        assert_eq!(site.position, 0);
        assert_eq!(site.alternate_reads, 12);
        assert_eq!(site.callable_depth, 12);
    }

    #[test]
    fn conflicting_secondary_base_and_indel_records_remain_in_raw_pileup() {
        let c = contig(b"GACGTACCGTACG", false);
        let len = c.sequence.len();
        let mut alt = c.sequence.clone();
        alt[4] = b'A';
        let mut query = alt;
        query.extend(&c.sequence);
        let mut secondary = mapping("13M", 0, len, len, 2 * len, Strand::Forward);
        secondary.is_primary = false;
        let report = analyze(
            &c,
            (0..12)
                .map(|_| {
                    (
                        query.clone(),
                        vec![
                            mapping("13M", 0, len, 0, len, Strand::Forward),
                            secondary.clone(),
                        ],
                    )
                })
                .collect(),
        );
        let site = &report.sites[0];
        assert_eq!(site.position, 4);
        assert_eq!(site.callable_depth, 24);
        assert_eq!(site.reference_reads, 12);
        assert_eq!(site.alternate_reads, 12);
        assert_eq!(site.conflicting_reads, 12);
        assert_eq!(site.support, "majority");
        assert_eq!(site.confident_depth, 0);
        assert_eq!(site.confidence, "unassessed_conflicting");

        let c = contig(b"CAAAAAGTAC", false);
        let inserted = b"CAAAAAAGTAC";
        let mut query = inserted.to_vec();
        query.extend(&c.sequence);
        let mut secondary = mapping("10M", 0, 10, 11, 21, Strand::Forward);
        secondary.is_primary = false;
        let report = analyze(
            &c,
            (0..12)
                .map(|_| {
                    (
                        query.clone(),
                        vec![
                            mapping("2M1I8M", 0, 10, 0, 11, Strand::Forward),
                            secondary.clone(),
                        ],
                    )
                })
                .collect(),
        );
        let site = report.sites.iter().find(|s| s.kind == "insertion").unwrap();
        assert_eq!(site.alternate_reads, 12);
        assert_eq!(site.reference_reads, 12);
        assert_eq!(site.callable_depth, 24);
        assert_eq!(site.support, "majority");
        assert_eq!(site.confident_depth, 0);
        assert_eq!(site.conflicting_reads, 12);
    }

    #[test]
    fn unknown_bases_and_low_mapping_quality_are_explicit() {
        let c = contig(b"ACGNACGT", false);
        let mut alt = c.sequence.clone();
        alt[2] = b'A';
        alt[3] = b'T';
        let mut n = c.sequence.clone();
        n[2] = b'N';
        let mut reads: Vec<_> = (0..12)
            .map(|_| {
                let (s, mut mappings) = matched(alt.clone(), false);
                mappings[0].mapq = 0;
                (s, mappings)
            })
            .collect();
        reads.extend((0..3).map(|_| matched(n.clone(), false)));
        let report = analyze(&c, reads);
        let snv = report.sites.iter().find(|s| s.position == 2).unwrap();
        assert_eq!(snv.unknown_reads, 3);
        assert_eq!(snv.confident_unknown_reads, 3);
        assert_eq!(snv.callable_depth, 12);
        assert_eq!(snv.ambiguous_mapping_reads, 12);
        assert_eq!(snv.confident_depth, 0);
        let unknown = report.sites.iter().find(|s| s.position == 3).unwrap();
        assert_eq!(unknown.support, "ambiguous_reference");
    }

    #[test]
    fn indel_reference_support_requires_both_flanks_and_ignores_terminal_insertions() {
        let c = contig(b"GACTGACGTA", false);
        let mut reads: Vec<_> = (0..9)
            .map(|_| {
                (
                    b"GACTTGACGTA".to_vec(),
                    vec![mapping("4M1I6M", 0, 10, 0, 11, Strand::Forward)],
                )
            })
            .collect();
        reads.extend((0..3).map(|_| matched(c.sequence.clone(), false)));
        // Alignment ending at the event is not a reference allele observation.
        reads.extend((0..20).map(|_| {
            (
                b"GAC".to_vec(),
                vec![mapping("3M", 0, 10, 0, 3, Strand::Forward)],
            )
        }));
        let report = analyze(&c, reads);
        let site = report.sites.iter().find(|s| s.kind == "insertion").unwrap();
        assert_eq!(site.reference_reads, 3);
        assert_eq!(site.alternate_reads, 9);
        assert_eq!(site.support, "minority");
        let report = analyze(
            &c,
            vec![(
                b"GACTGACGTAA".to_vec(),
                vec![mapping("10M1I", 0, 10, 0, 11, Strand::Forward)],
            )],
        );
        assert_eq!(report.indel_sites, 0);
    }

    #[test]
    fn coordinate_bin_boundary_preserves_indel_reference_and_conflict_counts() {
        let mut dna = vec![b'A'; BIN + 20];
        dna[BIN - 2] = b'G';
        dna[BIN - 1] = b'C';
        dna[BIN] = b'T';
        let c = contig(&dna, false);
        let mut read = dna.clone();
        read.insert(BIN, b'G');
        let reads: Vec<_> = (0..9)
            .map(|_| {
                (
                    read.clone(),
                    vec![mapping(
                        &format!("{BIN}M1I20M"),
                        0,
                        dna.len(),
                        0,
                        read.len(),
                        Strand::Forward,
                    )],
                )
            })
            .chain((0..3).map(|_| matched(dna.clone(), false)))
            .collect();
        let report = analyze(&c, reads);
        let site = report.sites.iter().find(|s| s.kind == "insertion").unwrap();
        assert_eq!(site.position, BIN);
        assert_eq!(site.reference_reads, 3);
        assert_eq!(site.alternate_reads, 9);
    }

    #[test]
    fn ambiguous_reference_indel_anchors_are_unassessed() {
        let c = contig(b"GACNTGACGT", false);
        let reads = (0..12)
            .map(|_| {
                (
                    b"GACGATGACGT".to_vec(),
                    vec![mapping("4M1I6M", 0, 10, 0, 11, Strand::Forward)],
                )
            })
            .collect();
        let report = analyze(&c, reads);
        let site = report.sites.iter().find(|s| s.kind == "insertion").unwrap();
        assert_eq!(site.callable_depth, 0);
        assert_eq!(site.unanchored_reads, 12);
        assert_eq!(site.support, "unassessed_anchors");
    }

    #[test]
    fn bounded_examples_keep_complete_tsv_and_gene_impact() {
        let c = contig(&vec![b'A'; 2102], false);
        let mutated = vec![b'C'; 2102];
        let scratch = tempfile::tempdir().unwrap();
        let output = tempfile::tempdir().unwrap();
        let mut spool = VariantSpools::new(scratch.path(), output.path(), &[&c], 1).unwrap();
        for i in 0..12 {
            let mut q = QueryEvidence::default();
            q.add_mapping(
                &mutated,
                &c.sequence,
                false,
                &mapping("2102M", 0, 2102, 0, 2102, Strand::Forward),
            );
            spool.deposit(i, 0, &q).unwrap();
        }
        let genes = vec![vec![super::super::rp::GeneAnnotation {
            id: 7,
            start: 10,
            end: 100,
            strand: "+".into(),
            window_edge: false,
        }]];
        let report = spool.finish(&[&c], &genes).unwrap().remove(0);
        assert_eq!(report.snv_sites, 2102);
        assert_eq!(report.sites.len(), 2000);
        assert!(report.sites_truncated);
        assert_eq!(report.affected_genes, vec!["7"]);
        assert_eq!(
            fs::read_to_string(output.path().join("small_variants.tsv"))
                .unwrap()
                .lines()
                .count(),
            2103
        );
    }

    #[test]
    fn terminal_internal_indel_and_repeat_internal_normalization_are_not_calls() {
        let c = contig(
            &[b"C".as_slice(), &vec![b'A'; 60], b"GT".as_slice()].concat(),
            false,
        );
        let terminal = analyze(
            &c,
            (0..12)
                .map(|_| {
                    (
                        vec![b'A'; 21],
                        vec![mapping("1I20M", 10, 63, 0, 21, Strand::Forward)],
                    )
                })
                .collect(),
        );
        assert_eq!(terminal.indel_sites, 0);
        let shifted = analyze(
            &c,
            (0..12)
                .map(|_| {
                    (
                        vec![b'A'; 31],
                        vec![mapping("15M1I15M", 20, 63, 0, 31, Strand::Forward)],
                    )
                })
                .collect(),
        );
        let site = shifted
            .sites
            .iter()
            .find(|s| s.kind == "insertion")
            .unwrap();
        assert_eq!(site.position, 1);
        assert_eq!(site.support, "unassessed_anchors");
        assert_eq!(site.unanchored_reads, 12);
        assert_eq!(site.callable_depth, 0);
    }

    #[test]
    fn compound_normalized_events_do_not_become_false_single_base_indels() {
        let c = contig(
            &[b"C".as_slice(), &vec![b'A'; 60], b"GT".as_slice()].concat(),
            false,
        );
        let query = [b"C".as_slice(), &vec![b'A'; 62], b"GT".as_slice()].concat();
        let report = analyze(
            &c,
            (0..12)
                .map(|_| {
                    (
                        query.clone(),
                        vec![mapping("20M1I20M1I23M", 0, 63, 0, 65, Strand::Forward)],
                    )
                })
                .collect(),
        );
        let site = report.sites.iter().find(|s| s.kind == "insertion").unwrap();
        assert_eq!(site.alternate_reads, 0);
        assert_eq!(site.conflicting_reads, 12);
        assert_eq!(site.support, "unassessed_conflicting");
        assert_eq!(report.unsupported_indels, 0);
    }

    #[test]
    fn multiallelic_indels_include_other_unconflicted_alleles_in_depth() {
        let c = contig(b"GCATGACCGT", false);
        let reads = (0..3)
            .map(|_| matched(c.sequence.clone(), false))
            .chain((0..4).map(|_| {
                (
                    b"GCATAGACCGT".to_vec(),
                    vec![mapping("4M1I6M", 0, 10, 0, 11, Strand::Forward)],
                )
            }))
            .chain((0..3).map(|_| {
                (
                    b"GCATAAGACCGT".to_vec(),
                    vec![mapping("4M2I6M", 0, 10, 0, 12, Strand::Forward)],
                )
            }))
            .collect();
        let report = analyze(&c, reads);
        let sites: Vec<_> = report
            .sites
            .iter()
            .filter(|s| s.kind == "insertion")
            .collect();
        assert_eq!(sites.len(), 2);
        for s in sites {
            assert_eq!(s.callable_depth, 10);
            assert_eq!(s.reference_reads, 3);
            assert_eq!(s.conflicting_reads, 0);
            assert_eq!(s.support, "minority");
            assert_eq!(s.alternate_reads + s.other_allele_reads, 7);
            assert_eq!(s.confident_depth, 10);
            assert_eq!(s.confident_reference_reads, 3);
            assert_eq!(s.confident_alternate_reads, s.alternate_reads);
            assert_eq!(s.confident_other_allele_reads, s.other_allele_reads);
            assert!(s.mapping_confident_disagreement);
        }
    }

    #[test]
    fn circular_origin_deletion_is_unwrapped_and_strand_consistent() {
        let c = contig(b"ACGTTGCA", true);
        let reads = (0..12)
            .map(|i| {
                let reverse = i % 2 == 0;
                let dna = b"GCCGT";
                let query = if reverse {
                    dna.iter().rev().map(|&b| complement(b)).collect()
                } else {
                    dna.to_vec()
                };
                let strand = if reverse {
                    Strand::Reverse
                } else {
                    Strand::Forward
                };
                (
                    query,
                    vec![
                        mapping("2M2D3M", 5, 16, 0, 5, strand),
                        mapping("2M2D3M", 13, 24, 0, 5, strand),
                    ],
                )
            })
            .collect();
        let report = analyze(&c, reads);
        let site = report.sites.iter().find(|s| s.kind == "deletion").unwrap();
        assert_eq!((site.position, site.end), (7, 9));
        assert!(site.wraps_origin);
        assert_eq!(site.alternate_reads, 12);
        assert_eq!(site.support, "unsupported");
        assert!(overlaps(site, 0, 1, 8));
        assert!(overlaps(site, 7, 8, 8));
    }

    #[test]
    fn confident_snv_tier_requires_independent_depth_and_agreement() {
        let c = contig(b"GACGTACCGTACG", false);
        let mut alt = c.sequence.clone();
        alt[4] = b'A';
        for (high_refs, high_alts, low_alts, raw, expected) in [
            (12, 0, 24, "minority", "discordant_confident_support"),
            (0, 0, 12, "unsupported", "no_confident_votes"),
            (0, 9, 3, "unsupported", "low_confident_depth"),
            (0, 10, 2, "unsupported", "mapping_confident"),
            (3, 9, 0, "minority", "mapping_confident"),
        ] {
            let mut reads: Vec<_> = (0..high_refs)
                .map(|i| matched(c.sequence.clone(), i % 2 == 0))
                .collect();
            reads.extend((0..high_alts).map(|i| {
                let (s, mut m) = matched(alt.clone(), i % 2 == 0);
                m[0].mapq = 10;
                (s, m)
            }));
            reads.extend((0..low_alts).map(|i| {
                let (s, mut m) = matched(alt.clone(), i % 2 == 0);
                m[0].mapq = 9;
                (s, m)
            }));
            let report = analyze(&c, reads);
            let site = &report.sites[0];
            assert_eq!(site.support, raw);
            assert_eq!(site.confidence, expected);
            assert_eq!(site.confident_reference_reads, high_refs);
            assert_eq!(site.confident_alternate_reads, high_alts);
            assert_eq!(site.confident_depth, high_refs + high_alts);
            assert_eq!(
                site.mapping_confident_disagreement,
                expected == "mapping_confident"
            );
            assert_eq!(
                site.ambiguous_mapping_evidence,
                expected != "mapping_confident"
            );
            assert_eq!(
                report.ambiguous_evidence_sites,
                u64::from(expected != "mapping_confident")
            );
            assert_eq!(
                report.mapping_confident_unsupported_snvs + report.mapping_confident_minority_snvs,
                u64::from(expected == "mapping_confident")
            );
        }
        // A confidence subset that changes minority into unsupported also
        // fails the deliberately conservative same-category requirement.
        let mut reads: Vec<_> = (0..12).map(|_| matched(alt.clone(), false)).collect();
        let (read, mut m) = matched(c.sequence.clone(), false);
        m[0].mapq = 0;
        reads.push((read, m));
        let report = analyze(&c, reads);
        let site = &report.sites[0];
        assert_eq!(site.support, "minority");
        assert_eq!(site.confident_support, "unsupported");
        assert_eq!(site.confidence, "discordant_confident_support");
        assert!(!site.mapping_confident_disagreement);
    }

    #[test]
    fn confident_circle_copy_votes_are_counted_once_and_equal_best_low_mapq_is_ambiguous() {
        let c = contig(b"ACGTACGT", true);
        let alt = b"TCGTACGT";
        for mapq in [0, 60] {
            let report = analyze(
                &c,
                (0..12)
                    .map(|_| {
                        let mut first = mapping("8M", 0, 16, 0, 8, Strand::Forward);
                        first.mapq = mapq;
                        let mut copy = mapping("8M", 8, 16, 0, 8, Strand::Forward);
                        copy.is_primary = false;
                        copy.mapq = 0;
                        (alt.to_vec(), vec![first, copy])
                    })
                    .collect(),
            );
            let site = &report.sites[0];
            assert_eq!(site.alternate_reads, 12);
            assert_eq!(
                site.confident_alternate_reads,
                if mapq >= 10 { 12 } else { 0 }
            );
            assert_eq!(site.mapping_confident_disagreement, mapq >= 10);
        }
    }

    #[test]
    fn confident_indel_tier_does_not_override_a_reference_supported_subset() {
        let c = contig(b"GCATGACCGT", false);
        for (references, alt_mapq, alt_primary, expected) in [
            (12, 0, true, "discordant_confident_support"),
            (0, 60, true, "mapping_confident"),
            (0, 60, false, "no_confident_votes"),
        ] {
            let reads = (0..references)
                .map(|_| matched(c.sequence.clone(), false))
                .chain((0..30).map(|_| {
                    let mut m = mapping("4M1I6M", 0, 10, 0, 11, Strand::Forward);
                    m.mapq = alt_mapq;
                    m.is_primary = alt_primary;
                    (b"GCATAGACCGT".to_vec(), vec![m])
                }))
                .collect();
            let report = analyze(&c, reads);
            let site = report.sites.iter().find(|s| s.kind == "insertion").unwrap();
            assert_eq!(site.confidence, expected);
            assert_eq!(site.confident_reference_reads, references);
            assert_eq!(
                site.confident_alternate_reads,
                if alt_mapq >= 10 && alt_primary { 30 } else { 0 }
            );
            assert_eq!(
                site.mapping_confident_disagreement,
                expected == "mapping_confident"
            );
        }
        let reads = (0..3)
            .map(|_| matched(c.sequence.clone(), false))
            .chain((0..4).map(|_| {
                let mut m = mapping("4M1I6M", 0, 10, 0, 11, Strand::Forward);
                m.mapq = 0;
                (b"GCATAGACCGT".to_vec(), vec![m])
            }))
            .chain((0..3).map(|_| {
                (
                    b"GCATAAGACCGT".to_vec(),
                    vec![mapping("4M2I6M", 0, 10, 0, 12, Strand::Forward)],
                )
            }))
            .collect();
        let report = analyze(&c, reads);
        let a = report
            .sites
            .iter()
            .find(|s| s.kind == "insertion" && s.alternate == "A")
            .unwrap();
        assert_eq!(a.confident_reference_reads, 3);
        assert_eq!(a.confident_alternate_reads, 0);
        assert_eq!(a.confident_other_allele_reads, 3);
        assert_eq!(a.confident_depth, 6);
        let aa = report
            .sites
            .iter()
            .find(|s| s.kind == "insertion" && s.alternate == "AA")
            .unwrap();
        assert_eq!(aa.confident_reference_reads, 3);
        assert_eq!(aa.confident_alternate_reads, 3);
        assert_eq!(aa.confident_other_allele_reads, 0);
        assert_eq!(aa.confident_depth, 6);
        assert!(!a.mapping_confident_disagreement);
        assert!(!aa.mapping_confident_disagreement);
    }

    #[test]
    fn partitioned_references_keep_raw_and_subset_counts_but_disable_mapping_tier() {
        let c = contig(b"GACGTACCGTACG", false);
        let mut alt = c.sequence.clone();
        alt[4] = b'A';
        let report = analyze_with_eligibility(
            &c,
            (0..12).map(|_| matched(alt.clone(), false)).collect(),
            false,
        );
        let site = &report.sites[0];
        assert!(!report.mapping_confidence_eligible);
        assert_eq!(
            report.mapping_confidence_status,
            "unassessed_partitioned_reference"
        );
        assert_eq!(report.unsupported_snvs, 1);
        assert_eq!(report.mapping_confident_unsupported_snvs, 0);
        assert_eq!(report.ambiguous_evidence_sites, 1);
        assert_eq!(site.confident_depth, 12);
        assert_eq!(site.confident_support, "unsupported");
        assert_eq!(site.confidence, "partitioned_reference");
        assert!(!site.mapping_confident_disagreement);
    }

    #[test]
    fn bounded_examples_prioritize_mapping_tier_over_raw_only_calls() {
        let c = contig(&vec![b'A'; 2200], false);
        // Every site is raw unsupported; only the last 100 sites have agreed
        // primary MAPQ>=10 votes. They must survive an already full sample.
        let scratch = tempfile::tempdir().unwrap();
        let output = tempfile::tempdir().unwrap();
        let mut spool = VariantSpools::new(scratch.path(), output.path(), &[&c], 1).unwrap();
        for i in 0..12 {
            let mut evidence = QueryEvidence::default();
            evidence.add_mapping(
                &vec![b'C'; 2200],
                &c.sequence,
                false,
                &mapping("2200M", 0, 2200, 0, 2200, Strand::Forward),
            );
            for run in &mut evidence.runs {
                run.confident = false;
            }
            evidence.runs.push(Run {
                start: 2100,
                end: 2200,
                code: 2,
                confident: true,
            });
            spool.deposit(i, 0, &evidence).unwrap();
        }
        let genes = vec![vec![
            super::super::rp::GeneAnnotation {
                id: 1,
                start: 0,
                end: 100,
                strand: "+".into(),
                window_edge: false,
            },
            super::super::rp::GeneAnnotation {
                id: 2,
                start: 2100,
                end: 2200,
                strand: "+".into(),
                window_edge: false,
            },
        ]];
        let report = spool.finish(&[&c], &genes).unwrap().remove(0);
        assert_eq!(report.unsupported_snvs, 2200);
        assert_eq!(report.mapping_confident_unsupported_snvs, 100);
        assert_eq!(
            report
                .sites
                .iter()
                .filter(|s| s.mapping_confident_disagreement)
                .count(),
            100
        );
        assert_eq!(report.affected_genes, vec!["1", "2"]);
        assert_eq!(report.mapping_confident_affected_genes, vec!["2"]);
        let tsv = fs::read_to_string(output.path().join("small_variants.tsv")).unwrap();
        assert_eq!(tsv.lines().count(), 2201);
        let columns = tsv.lines().next().unwrap().split('\t').count();
        assert!(tsv.lines().all(|line| line.split('\t').count() == columns));
    }

    #[test]
    fn reference_secondary_or_supplementary_prevents_false_unsupported_snv() {
        let c = contig(b"GACGTACCGTACG", false);
        let length = c.sequence.len();
        let mut alt = c.sequence.clone();
        alt[4] = b'A';
        for supplementary in [false, true] {
            let mut reads: Vec<_> = (0..10).map(|_| matched(alt.clone(), false)).collect();
            let mut query = alt.clone();
            query.extend(&c.sequence);
            let mut reference = mapping("13M", 0, length, length, 2 * length, Strand::Forward);
            reference.is_primary = supplementary;
            reference.is_supplementary = supplementary;
            reference.mapq = 0;
            reads.push((
                query,
                vec![
                    mapping("13M", 0, length, 0, length, Strand::Forward),
                    reference,
                ],
            ));
            let report = analyze(&c, reads);
            let site = &report.sites[0];
            assert_eq!(site.reference_reads, 1);
            assert_eq!(site.alternate_reads, 11);
            assert_eq!(site.callable_depth, 12);
            assert_eq!(site.support, "minority");
            assert_eq!(site.ambiguous_mapping_reads, 1);
            assert_eq!(site.conflicting_reads, 1);
            assert_eq!(site.confident_depth, 10);
            assert_eq!(site.confident_alternate_reads, 10);
            assert_eq!(site.confident_support, "unsupported");
            assert_eq!(report.unsupported_snvs, 0);
            assert_eq!(report.minority_snvs, 1);
            assert!(!site.mapping_confident_disagreement);
        }
    }

    #[test]
    fn reference_secondary_or_supplementary_prevents_false_unsupported_indel() {
        let c = contig(b"GCATGACCGT", false);
        let alt = b"GCATAGACCGT";
        for supplementary in [false, true] {
            let mut reads: Vec<_> = (0..10)
                .map(|_| {
                    (
                        alt.to_vec(),
                        vec![mapping("4M1I6M", 0, 10, 0, 11, Strand::Forward)],
                    )
                })
                .collect();
            let mut query = alt.to_vec();
            query.extend(&c.sequence);
            let mut reference = mapping("10M", 0, 10, 11, 21, Strand::Forward);
            reference.is_primary = supplementary;
            reference.is_supplementary = supplementary;
            reference.mapq = 0;
            reads.push((
                query,
                vec![mapping("4M1I6M", 0, 10, 0, 11, Strand::Forward), reference],
            ));
            let report = analyze(&c, reads);
            let site = report.sites.iter().find(|s| s.kind == "insertion").unwrap();
            assert_eq!(site.reference_reads, 1);
            assert_eq!(site.alternate_reads, 11);
            assert_eq!(site.callable_depth, 12);
            assert_eq!(site.support, "minority");
            assert_eq!(site.conflicting_reads, 1);
            assert_eq!(site.ambiguous_mapping_reads, 1);
            assert_eq!(site.confident_depth, 10);
            assert_eq!(site.confident_alternate_reads, 10);
            assert_eq!(site.confident_support, "unsupported");
            assert_eq!(report.unsupported_indels, 0);
            assert_eq!(report.minority_indels, 1);
        }
    }

    #[test]
    fn circular_copy_dedup_requires_matching_query_coordinates_and_cigar() {
        let c = contig(b"CAAAAAGTAC", true);
        let alt = b"CAAAAAAGTAC";
        // Equivalent duplicated-reference copies collapse in either order,
        // with a confident copy promoting the one retained observation.
        for primary_first in [false, true] {
            let reads = (0..12)
                .map(|_| {
                    let mut primary = mapping("2M1I8M", 0, 20, 0, 11, Strand::Forward);
                    primary.mapq = 60;
                    let mut copy = mapping("2M1I8M", 10, 20, 0, 11, Strand::Forward);
                    copy.mapq = 0;
                    copy.is_primary = false;
                    (
                        alt.to_vec(),
                        if primary_first {
                            vec![primary, copy]
                        } else {
                            vec![copy, primary]
                        },
                    )
                })
                .collect();
            let report = analyze(&c, reads);
            let site = report.sites.iter().find(|s| s.kind == "insertion").unwrap();
            assert_eq!(site.alternate_reads, 12);
            assert_eq!(site.confident_alternate_reads, 12);
            assert_eq!(site.ambiguous_mapping_reads, 0);
        }
        // Same query span but a genuinely different CIGAR remains a second
        // alignment record, even after homopolymer normalization coincides.
        let reads = (0..12)
            .map(|_| {
                (
                    alt.to_vec(),
                    vec![
                        mapping("2M1I8M", 0, 20, 0, 11, Strand::Forward),
                        mapping("5M1I5M", 10, 20, 0, 11, Strand::Forward),
                    ],
                )
            })
            .collect();
        let report = analyze(&c, reads);
        let site = report.sites.iter().find(|s| s.kind == "insertion").unwrap();
        assert_eq!(site.alternate_reads, 24);
        assert_eq!(site.confident_alternate_reads, 12);
        // Likewise two separate query intervals are genuine retained records.
        let query = [alt.as_slice(), alt.as_slice()].concat();
        let reads = (0..12)
            .map(|_| {
                (
                    query.clone(),
                    vec![
                        mapping("2M1I8M", 0, 20, 0, 11, Strand::Forward),
                        mapping("2M1I8M", 10, 20, 11, 22, Strand::Forward),
                    ],
                )
            })
            .collect();
        let report = analyze(&c, reads);
        let site = report.sites.iter().find(|s| s.kind == "insertion").unwrap();
        assert_eq!(site.alternate_reads, 24);
        assert_eq!(site.confident_alternate_reads, 12);
    }
}
