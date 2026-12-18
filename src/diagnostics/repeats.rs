//! Repeat coverage from off-diagonal, nucleotide-level self-alignments.
//! Seeded alignment is not BLAST and does not guarantee exhaustive repeat discovery.
use crate::{
    dedup::ContigRecord,
    mapper::{
        Aligner, Mapping, Preset, Strand,
        align::{map::AlignFlags, sketch::sketch_sequence},
    },
};
use anyhow::Result;
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};

const MIN_REPEAT_ALIGNMENT: usize = 200;
const SEED_OCCURRENCE_CAP: usize = 512;
const MAX_ANCHOR_WORK: u64 = 500_000;
const MAX_ALIGNMENT_CANDIDATES: usize = 20_000;
const MAX_RETAINED_ALIGNMENTS: usize = 2_000;
const MAX_FAMILY_LOCI: usize = 8_000;
const MAX_DERIVED_EDGES: usize = 20_000;
const MAX_PROJECTION_WORK: usize = 1_000_000;

#[derive(Clone, Debug, Serialize)]
pub struct RepeatInterval {
    pub start: usize,
    pub end: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct RepeatAlignment {
    pub query_start: usize,
    pub query_end: usize,
    pub target_start: usize,
    pub target_end: usize,
    /// Relative orientation; coordinates are always forward-reference intervals.
    pub strand: String,
    pub alignment_length: usize,
    pub matches: usize,
    /// Fraction in [0, 1], not percent.
    pub identity: f64,
    pub source: String,
    pub family_id: Option<usize>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RepeatLocus {
    pub start: usize,
    pub end: usize,
    /// Orientation relative to the family's leftmost representative locus.
    pub strand: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct RepeatFamily {
    pub id: usize,
    /// Longest retained nucleotide alignment in columns, including indels;
    /// this is not a tandem motif period or a biological repeat unit length.
    pub repeat_length: usize,
    pub min_identity: f64,
    pub max_identity: f64,
    pub loci: Vec<RepeatLocus>,
    /// Observed nonoverlapping assembly loci; not biological/genomic copy number.
    pub observed_copy_count: Option<usize>,
    pub status: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct RepeatStats {
    pub alignment_count: usize,
    pub direct_alignment_count: usize,
    pub inverted_alignment_count: usize,
    pub min_alignment_length: Option<usize>,
    pub max_alignment_length: usize,
    pub mean_alignment_length: Option<f64>,
    pub min_identity: Option<f64>,
    pub max_identity: Option<f64>,
    pub mean_identity: Option<f64>,
    pub family_count: usize,
    pub resolved_family_count: usize,
    pub unresolved_family_count: usize,
    pub max_observed_copy_count: Option<usize>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RepeatAssessment {
    pub status: String,
    pub repeat_bases: usize,
    pub repeat_fraction: f64,
    pub flag: bool,
    pub intervals: Vec<RepeatInterval>,
    pub alignments: Vec<RepeatAlignment>,
    pub families: Vec<RepeatFamily>,
    pub stats: RepeatStats,
    pub detail_status: String,
    /// All discovered representative details fit the retention/work limits.
    /// This never claims exhaustive enumeration of all homologous pairs.
    pub detail_complete: bool,
    pub search_exhaustive: bool,
    pub alignment_candidates: usize,
    pub alignments_truncated: bool,
}

fn merge(mut spans: Vec<RepeatInterval>) -> Vec<RepeatInterval> {
    spans.sort_unstable_by_key(|s| (s.start, s.end));
    let mut result: Vec<RepeatInterval> = Vec::new();
    for s in spans {
        if let Some(last) = result.last_mut()
            && s.start <= last.end
        {
            last.end = last.end.max(s.end);
            continue;
        }
        result.push(s);
    }
    result
}

/// Exact, direct and inverted repeats without enumerating occurrence pairs.
///
/// For each suffix, the longest match to another suffix occurs next to it in
/// suffix-array order. The adjacent LCP spans therefore recover the union of
/// positions participating in exact matches longer than 200 bp, including
/// arbitrarily long-period tandem repeats. The reverse complement supplies
/// inverted matches; the unique separator and N barriers prevent an alignment
/// from crossing molecule boundaries or treating missing sequence as support.
struct ExactEvidence {
    intervals: Vec<RepeatInterval>,
    alignments: Vec<RepeatAlignment>,
    candidates: usize,
    truncated: bool,
    coordinate_limit: bool,
}

fn projected_suffix(suffix: usize, span: usize, length: usize) -> (usize, usize, bool) {
    if suffix < length {
        (suffix, (suffix + span).min(length), false)
    } else {
        let end = length - (suffix - length - 1);
        (end.saturating_sub(span), end, true)
    }
}

fn canonical_alignment(mut alignment: RepeatAlignment) -> Option<RepeatAlignment> {
    let query = (alignment.query_start, alignment.query_end);
    let target = (alignment.target_start, alignment.target_end);
    // A palindrome's own reverse-complement match is still one physical locus.
    if query == target || query.0 >= query.1 || target.0 >= target.1 {
        return None;
    }
    if query > target {
        std::mem::swap(&mut alignment.query_start, &mut alignment.target_start);
        std::mem::swap(&mut alignment.query_end, &mut alignment.target_end);
    }
    Some(alignment)
}

fn alignment_operations(hit: &Mapping) -> Option<Vec<(usize, u8)>> {
    if let Some(ops) = &hit.cigar_ops {
        return ops
            .iter()
            .map(|op| {
                let code = match op.op {
                    0 | 7 | 8 => b'M',
                    1 => b'I',
                    2 => b'D',
                    _ => return None,
                };
                Some((op.len as usize, code))
            })
            .collect();
    }
    let (mut length, mut result) = (0usize, Vec::new());
    for code in hit.cigar.as_ref()?.bytes() {
        if code.is_ascii_digit() {
            length = length
                .checked_mul(10)?
                .checked_add((code - b'0') as usize)?;
        } else {
            if length == 0 || !matches!(code, b'M' | b'=' | b'X' | b'I' | b'D') {
                return None;
            }
            result.push((
                length,
                if matches!(code, b'=' | b'X') {
                    b'M'
                } else {
                    code
                },
            ));
            length = 0;
        }
    }
    (length == 0 && !result.is_empty()).then_some(result)
}

fn disjoint_reverse_arm(
    sequence: &[u8],
    query_end: usize,
    target_start: usize,
    operations: &[(usize, u8)],
) -> Option<RepeatAlignment> {
    let (mut q, mut t) = (query_end, target_start);
    let (mut columns, mut matches, mut score) = (0usize, 0usize, 0i64);
    let (mut run_q_end, mut run_t_start) = (q, t);
    let (mut best_score, mut best) = (0i64, None);
    'trace: for &(length, op) in operations {
        for _ in 0..length {
            if score <= 0 {
                (score, columns, matches) = (0, 0, 0);
                (run_q_end, run_t_start) = (q, t);
            }
            let mut matched = false;
            match op {
                b'M' => {
                    if q < 2 || t >= q - 1 || t >= sequence.len() {
                        break 'trace;
                    }
                    q -= 1;
                    let complement = match sequence[q] {
                        b'A' => b'T',
                        b'C' => b'G',
                        b'G' => b'C',
                        b'T' => b'A',
                        _ => 0,
                    };
                    matched = complement != 0 && complement == sequence[t];
                    matches += usize::from(matched);
                    t += 1;
                }
                b'I' => {
                    if q == 0 || t > q - 1 {
                        break 'trace;
                    }
                    q -= 1;
                }
                b'D' => {
                    if t >= q || t >= sequence.len() {
                        break 'trace;
                    }
                    t += 1;
                }
                _ => return None,
            }
            columns += 1;
            score += if matched { 2 } else { -4 };
            if score > best_score {
                best_score = score;
                best = Some((q, run_q_end, run_t_start, t, columns, matches));
            }
        }
    }
    let (q, query_end, target_start, t, columns, matches) = best?;
    if columns <= MIN_REPEAT_ALIGNMENT || q >= query_end || t <= target_start {
        return None;
    }
    canonical_alignment(RepeatAlignment {
        query_start: q,
        query_end,
        target_start,
        target_end: t,
        strand: "-".into(),
        alignment_length: columns,
        matches,
        identity: matches as f64 / columns as f64,
        source: "seeded".into(),
        family_id: None,
    })
}

fn seeded_alignment(hit: &Mapping, sequence: &[u8]) -> Option<RepeatAlignment> {
    let (qs, qe, ts, te) = (
        hit.query_start as usize,
        hit.query_end as usize,
        hit.target_start as usize,
        hit.target_end as usize,
    );
    let alignment = if hit.strand == Strand::Reverse && qs < te && ts < qe {
        // CIGAR is in forward-target/reverse-query order. Retain its disjoint
        // prefix arm, recomputing exact matches and counting every I/D column.
        // This recovers imperfect inverted copies without counting a whole
        // palindrome as two copies of itself or inventing a clipped identity.
        disjoint_reverse_arm(sequence, qe, ts, &alignment_operations(hit)?)?
    } else {
        canonical_alignment(RepeatAlignment {
            query_start: qs,
            query_end: qe,
            target_start: ts,
            target_end: te,
            strand: if hit.strand == Strand::Forward {
                "+"
            } else {
                "-"
            }
            .into(),
            alignment_length: hit.block_len as usize,
            matches: hit.matches as usize,
            identity: hit.matches as f64 / hit.block_len.max(1) as f64,
            source: "seeded".into(),
            family_id: None,
        })?
    };
    (alignment.alignment_length > MIN_REPEAT_ALIGNMENT && alignment.identity >= 0.8)
        .then_some(alignment)
}

fn exact_evidence(sequence: &[u8]) -> ExactEvidence {
    exact_evidence_with_limit(sequence, MAX_ALIGNMENT_CANDIDATES)
}

fn exact_evidence_with_limit(sequence: &[u8], detail_limit: usize) -> ExactEvidence {
    let length = sequence.len();
    let coordinate_limit = length
        .checked_mul(2)
        .and_then(|n| n.checked_add(1))
        .is_none_or(|n| n > i32::MAX as usize);
    let mut result = ExactEvidence {
        intervals: Vec::new(),
        alignments: Vec::new(),
        candidates: 0,
        truncated: false,
        coordinate_limit,
    };
    if length <= MIN_REPEAT_ALIGNMENT || coordinate_limit {
        return result;
    }
    let mut text = Vec::with_capacity(2 * length + 1);
    text.extend_from_slice(sequence);
    text.push(0);
    text.extend(crate::io::reverse_complement(sequence));
    let mut suffixes = vec![0i32; text.len()];
    divsufsort::sort_in_place(&text, &mut suffixes);
    let mut rank = vec![0usize; text.len()];
    for (i, &suffix) in suffixes.iter().enumerate() {
        rank[suffix as usize] = i;
    }
    // Kasai's LCP scan; h-1 remains a valid lower bound at the next suffix.
    let mut h = 0;
    // Coverage is independent of the bounded detail reservoir. Even highly
    // repetitive sequence keeps the complete adjacent-LCP coverage union.
    let mut coverage = vec![0i32; length + 1];
    for i in 0..text.len() {
        let r = rank[i];
        if r == 0 {
            h = 0;
            continue;
        }
        let j = suffixes[r - 1] as usize;
        while i + h < text.len()
            && j + h < text.len()
            && text[i + h] != 0
            && text[i + h] != b'N'
            && text[i + h] == text[j + h]
        {
            h += 1;
        }
        if h > MIN_REPEAT_ALIGNMENT {
            let (mut qs, mut qe, qr) = projected_suffix(i, h, length);
            let (mut ts, mut te, tr) = projected_suffix(j, h, length);
            if (qs, qe) > (ts, te) {
                std::mem::swap(&mut qs, &mut ts);
                std::mem::swap(&mut qe, &mut te);
            }
            let mut aligned_length = h;
            // An inverted overlap and all its shifted suffix descendants may
            // be a single palindrome. Clip the exact match to two disjoint
            // arms BEFORE the >200 bp filter; each arm is independently exact.
            if qr != tr && qe > ts {
                aligned_length = h.min((te - qs) / 2);
                qe = qs + aligned_length;
                ts = te - aligned_length;
            }
            let physical_pair = (qs, qe) != (ts, te) && aligned_length > MIN_REPEAT_ALIGNMENT;
            for (start, end) in [(qs, qe), (ts, te)].into_iter().filter(|_| physical_pair) {
                coverage[start] += 1;
                coverage[end] -= 1;
            }
            // Shifted suffixes of an extendable match add no representative
            // alignment. Retain left-maximal pairs, not all O(length) suffixes.
            let left_extendable = i > 0
                && j > 0
                && matches!(text[i - 1], b'A' | b'C' | b'G' | b'T')
                && text[i - 1] == text[j - 1];
            if physical_pair && !left_extendable {
                result.candidates = result.candidates.saturating_add(1);
                if result.alignments.len() < detail_limit {
                    result.alignments.push(RepeatAlignment {
                        query_start: qs,
                        query_end: qe,
                        target_start: ts,
                        target_end: te,
                        strand: if qr == tr { "+" } else { "-" }.into(),
                        alignment_length: aligned_length,
                        matches: aligned_length,
                        identity: 1.0,
                        source: "exact".into(),
                        family_id: None,
                    });
                } else {
                    result.truncated = true;
                }
            }
        }
        h = h.saturating_sub(1);
    }
    let (mut depth, mut start) = (0i64, None);
    for (position, change) in coverage.into_iter().enumerate() {
        depth += i64::from(change);
        if depth > 0 && start.is_none() {
            start = Some(position);
        } else if depth == 0
            && let Some(start) = start.take()
        {
            result.intervals.push(RepeatInterval {
                start,
                end: position,
            });
        }
    }
    result
}

#[cfg(test)]
fn exact_repeats(sequence: &[u8]) -> Vec<RepeatInterval> {
    exact_evidence(sequence).intervals
}

/// Upper bound for all off-diagonal k9 anchors surviving the hard occurrence
/// cap, before window minimizer sampling. Index and query sketch the same
/// molecule, so a seed occurring a times contributes at most a*(a-1) anchors.
/// A full-kmer count above the cap cannot simply be ignored: window sampling
/// can still leave <=512 indexed copies of that kmer.
#[cfg(test)]
fn anchor_work_bound(sequence: &[u8]) -> u64 {
    const K: usize = 9;
    const MASK: usize = (1 << (2 * K)) - 1;
    let mut counts = vec![0u32; MASK + 1];
    let (mut forward, mut reverse, mut valid) = (0usize, 0usize, 0usize);
    for &base in sequence {
        let code = match base {
            b'A' => 0,
            b'C' => 1,
            b'G' => 2,
            b'T' => 3,
            _ => {
                (forward, reverse, valid) = (0, 0, 0);
                continue;
            }
        };
        forward = ((forward << 2) | code) & MASK;
        reverse = (reverse >> 2) | ((3 - code) << (2 * (K - 1)));
        valid += 1;
        if valid >= K {
            counts[forward.min(reverse)] += 1;
        }
    }
    counts
        .into_iter()
        .map(|count| {
            let retained = (count as usize).min(SEED_OCCURRENCE_CAP) as u64;
            retained * retained.saturating_sub(1)
        })
        .sum()
}

fn sketch_anchor_work(sequence: &[u8], k: usize, w: usize) -> (u64, usize) {
    let mut minimizers = Vec::new();
    sketch_sequence(sequence, sequence.len(), w, k, 0, false, &mut minimizers);
    let mut counts: HashMap<u64, u64> = HashMap::new();
    for minimizer in minimizers {
        *counts.entry(minimizer.x >> 8).or_default() += 1;
    }
    let (mut work, mut dropped) = (0u64, 0usize);
    for count in counts.into_values() {
        if count > SEED_OCCURRENCE_CAP as u64 {
            // The production index drops the entire over-cap hash group.
            dropped += 1;
        } else {
            work = work.saturating_add(count.saturating_mul(count.saturating_sub(1)));
        }
    }
    (work, dropped)
}

fn collinear_container(outer: &RepeatAlignment, inner: &RepeatAlignment) -> bool {
    let diagonal = |a: &RepeatAlignment| {
        if a.strand == "+" {
            a.target_start as i64 - a.query_start as i64
        } else {
            a.target_end as i64 + a.query_start as i64
        }
    };
    // A concatenated approximate hit can bridge several repeat copies and
    // their unrelated spacers. Its overlapping endpoints must not suppress
    // the shorter, physically distinct copy alignments inside that array.
    outer.query_end <= outer.target_start
        && outer.strand == inner.strand
        && outer.query_start <= inner.query_start
        && outer.query_end >= inner.query_end
        && outer.target_start <= inner.target_start
        && outer.target_end >= inner.target_end
        && diagonal(outer).abs_diff(diagonal(inner))
            <= 20u64.saturating_add(outer.alignment_length.saturating_sub(outer.matches) as u64)
}

fn deduplicate_alignments(mut candidates: Vec<RepeatAlignment>) -> (Vec<RepeatAlignment>, bool) {
    // The full imperfect alignment supersedes contained exact seed/subrepeat
    // hits along the same pair of loci, keeping identity/length stats honest.
    candidates.sort_unstable_by(|a, b| {
        b.alignment_length
            .cmp(&a.alignment_length)
            .then_with(|| b.matches.cmp(&a.matches))
            .then_with(|| {
                (
                    a.query_start,
                    a.target_start,
                    a.query_end,
                    a.target_end,
                    &a.strand,
                    &a.source,
                )
                    .cmp(&(
                        b.query_start,
                        b.target_start,
                        b.query_end,
                        b.target_end,
                        &b.strand,
                        &b.source,
                    ))
            })
    });
    let mut retained: Vec<RepeatAlignment> = Vec::new();
    let mut truncated = false;
    for alignment in candidates {
        if retained
            .iter()
            .any(|outer| collinear_container(outer, &alignment))
        {
            continue;
        }
        if retained.len() == MAX_RETAINED_ALIGNMENTS {
            truncated = true;
            break;
        }
        retained.push(alignment);
    }
    retained.sort_unstable_by(|a, b| {
        (
            a.query_start,
            a.target_start,
            a.query_end,
            a.target_end,
            &a.strand,
        )
            .cmp(&(
                b.query_start,
                b.target_start,
                b.query_end,
                b.target_end,
                &b.strand,
            ))
    });
    (retained, truncated)
}

fn reciprocal_locus_overlap(a: &(usize, usize), b: &(usize, usize)) -> bool {
    let overlap = a.1.min(b.1).saturating_sub(a.0.max(b.0));
    overlap.saturating_mul(5) >= (a.1 - a.0).saturating_mul(4)
        && overlap.saturating_mul(5) >= (b.1 - b.0).saturating_mul(4)
}

fn locus_id(loci: &mut Vec<(usize, usize)>, span: (usize, usize)) -> usize {
    if let Some((id, locus)) = loci
        .iter_mut()
        .enumerate()
        .find(|(_, locus)| reciprocal_locus_overlap(locus, &span))
    {
        locus.0 = locus.0.min(span.0);
        locus.1 = locus.1.max(span.1);
        id
    } else {
        loci.push(span);
        loci.len() - 1
    }
}

fn parity_root(parent: &[usize], parity: &[bool], mut node: usize) -> (usize, bool) {
    let mut reversed = false;
    while parent[node] != node {
        reversed ^= parity[node];
        node = parent[node];
    }
    (node, reversed)
}

fn project_exact_subloci(
    alignments: &[RepeatAlignment],
    loci: &mut Vec<(usize, usize)>,
    edges: &mut Vec<(usize, usize, bool)>,
) -> bool {
    let parents: Vec<_> = alignments
        .iter()
        .filter(|a| {
            a.matches == a.alignment_length
                && a.query_end - a.query_start == a.alignment_length
                && a.target_end - a.target_start == a.alignment_length
                && a.query_end <= a.target_start
        })
        .collect();
    let mut known: HashSet<_> = edges
        .iter()
        .map(|&(a, b, reverse)| (a.min(b), a.max(b), reverse))
        .collect();
    let original_edges = edges.len();
    let (mut next, mut work) = (0usize, 0usize);
    while next < loci.len() {
        let span = loci[next];
        let length = span.1 - span.0;
        for outer in &parents {
            if work == MAX_PROJECTION_WORK {
                return true;
            }
            work += 1;
            // Endpoints within 80% reciprocal overlap already denote one
            // physical locus. Only proper shorter subfamilies need projection.
            if length.saturating_mul(5) >= outer.alignment_length.saturating_mul(4) {
                continue;
            }
            let query = (outer.query_start, outer.query_end);
            let target = (outer.target_start, outer.target_end);
            let (source, destination) = if query.0 <= span.0 && span.1 <= query.1 {
                (query, target)
            } else if target.0 <= span.0 && span.1 <= target.1 {
                (target, query)
            } else {
                continue;
            };
            let offset = span.0 - source.0;
            let projected = if outer.strand == "+" {
                (destination.0 + offset, destination.0 + offset + length)
            } else {
                (destination.1 - offset - length, destination.1 - offset)
            };
            if loci.len() == MAX_FAMILY_LOCI
                && !loci
                    .iter()
                    .any(|locus| reciprocal_locus_overlap(locus, &projected))
            {
                return true;
            }
            if edges.len() - original_edges == MAX_DERIVED_EDGES {
                return true;
            }
            let target_node = locus_id(loci, projected);
            let edge = (
                next.min(target_node),
                next.max(target_node),
                outer.strand == "-",
            );
            if edge.0 != edge.1 && known.insert(edge) {
                edges.push((next, target_node, edge.2));
            }
        }
        next += 1;
    }
    false
}

fn repeat_family_details(
    alignments: &mut [RepeatAlignment],
    partial: bool,
) -> (Vec<RepeatFamily>, bool) {
    let mut loci = Vec::new();
    let mut edges: Vec<_> = alignments
        .iter()
        .map(|a| {
            let query = locus_id(&mut loci, (a.query_start, a.query_end));
            let target = locus_id(&mut loci, (a.target_start, a.target_end));
            (query, target, a.strand == "-")
        })
        .collect();
    let original_edges = edges.len();
    let projection_limited = project_exact_subloci(alignments, &mut loci, &mut edges);
    let partial = partial || projection_limited;
    let mut parent: Vec<_> = (0..loci.len()).collect();
    let mut parity = vec![false; loci.len()];
    let mut inconsistent = vec![false; loci.len()];
    for &(a, b, reverse) in &edges {
        let (ar, ap) = parity_root(&parent, &parity, a);
        let (br, bp) = parity_root(&parent, &parity, b);
        if ar == br {
            inconsistent[ar] |= (ap ^ bp) != reverse;
        } else {
            // Deterministic root choice; parity carries strand relative to root.
            let (low, high) = if ar < br { (ar, br) } else { (br, ar) };
            parent[high] = low;
            parity[high] = ap ^ bp ^ reverse;
            inconsistent[low] |= inconsistent[high];
        }
    }
    let projected_roots: HashSet<_> = edges[original_edges..]
        .iter()
        .map(|&(node, _, _)| parity_root(&parent, &parity, node).0)
        .collect();
    let mut components: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for node in 0..loci.len() {
        let root = parity_root(&parent, &parity, node).0;
        components.entry(root).or_default().push(node);
    }
    let mut components: Vec<_> = components.into_iter().collect();
    for (_, nodes) in &mut components {
        nodes.sort_unstable_by_key(|&node| loci[node]);
    }
    components.sort_unstable_by_key(|(_, nodes)| loci[nodes[0]]);
    let mut family_by_root = HashMap::new();
    let mut families = Vec::new();
    for (root, nodes) in components {
        let id = families.len() + 1;
        family_by_root.insert(root, id);
        let origin_parity = parity_root(&parent, &parity, nodes[0]).1;
        let family_loci: Vec<_> = nodes
            .iter()
            .map(|&node| RepeatLocus {
                start: loci[node].0,
                end: loci[node].1,
                strand: if parity_root(&parent, &parity, node).1 ^ origin_parity {
                    "-"
                } else {
                    "+"
                }
                .into(),
            })
            .collect();
        let overlapping = family_loci.len() < 2
            || family_loci
                .windows(2)
                .any(|pair| pair[0].end > pair[1].start);
        let resolved = !overlapping && !inconsistent[root];
        let mut status = if inconsistent[root] {
            "unresolved orientation conflict".to_owned()
        } else if overlapping {
            "unresolved overlapping/tandem loci".to_owned()
        } else {
            "resolved distinct loci".to_owned()
        };
        if projected_roots.contains(&root) {
            status.push_str("; includes projected exact subloci");
        }
        if partial {
            status.push_str("; observed subset, repeat details/search capped");
        }
        families.push(RepeatFamily {
            id,
            repeat_length: 0,
            min_identity: 1.0,
            max_identity: 0.0,
            observed_copy_count: resolved.then_some(family_loci.len()),
            loci: family_loci,
            status,
        });
    }
    for (alignment, &(query, _, _)) in alignments.iter_mut().zip(&edges) {
        let root = parity_root(&parent, &parity, query).0;
        let id = family_by_root[&root];
        alignment.family_id = Some(id);
        let family = &mut families[id - 1];
        family.repeat_length = family.repeat_length.max(alignment.alignment_length);
        family.min_identity = family.min_identity.min(alignment.identity);
        family.max_identity = family.max_identity.max(alignment.identity);
    }
    // A shorter edge between tandem-array ends may expose only two of several
    // placements. Keep its details, but inherit the array's unresolved count.
    let exact_array_ids: HashSet<_> = alignments
        .iter()
        .filter(|a| a.identity == 1.0 && a.strand == "+" && a.query_end > a.target_start)
        .filter_map(|a| a.family_id)
        .collect();
    let overlapping_arrays: Vec<_> = families
        .iter()
        .filter(|f| {
            f.status.starts_with("unresolved overlapping/tandem") && exact_array_ids.contains(&f.id)
        })
        .map(|f| f.loci.clone())
        .collect();
    for family in &mut families {
        if family.observed_copy_count.is_some()
            && overlapping_arrays.iter().any(|array| {
                family.loci.iter().all(|locus| {
                    array.iter().any(|outer| {
                        let overlap = outer
                            .end
                            .min(locus.end)
                            .saturating_sub(outer.start.max(locus.start));
                        overlap.saturating_mul(5) >= (locus.end - locus.start).saturating_mul(4)
                    })
                })
            })
        {
            family.observed_copy_count = None;
            family.status = "unresolved subfamily within an overlapping/tandem array".into();
            if partial {
                family
                    .status
                    .push_str("; observed subset, repeat details/search capped");
            }
        }
    }
    (families, projection_limited)
}

#[cfg(test)]
fn repeat_families(alignments: &mut [RepeatAlignment], partial: bool) -> Vec<RepeatFamily> {
    repeat_family_details(alignments, partial).0
}

fn repeat_stats(alignments: &[RepeatAlignment], families: &[RepeatFamily]) -> RepeatStats {
    let count = alignments.len();
    RepeatStats {
        alignment_count: count,
        direct_alignment_count: alignments.iter().filter(|a| a.strand == "+").count(),
        inverted_alignment_count: alignments.iter().filter(|a| a.strand == "-").count(),
        min_alignment_length: alignments.iter().map(|a| a.alignment_length).min(),
        max_alignment_length: alignments
            .iter()
            .map(|a| a.alignment_length)
            .max()
            .unwrap_or(0),
        mean_alignment_length: (count > 0).then(|| {
            alignments
                .iter()
                .map(|a| a.alignment_length as f64)
                .sum::<f64>()
                / count as f64
        }),
        min_identity: alignments.iter().map(|a| a.identity).reduce(f64::min),
        max_identity: alignments.iter().map(|a| a.identity).reduce(f64::max),
        mean_identity: (count > 0)
            .then(|| alignments.iter().map(|a| a.identity).sum::<f64>() / count as f64),
        family_count: families.len(),
        resolved_family_count: families
            .iter()
            .filter(|f| f.observed_copy_count.is_some())
            .count(),
        unresolved_family_count: families
            .iter()
            .filter(|f| f.observed_copy_count.is_none())
            .count(),
        max_observed_copy_count: families.iter().filter_map(|f| f.observed_copy_count).max(),
    }
}

fn assessment(
    spans: Vec<RepeatInterval>,
    contig: &ContigRecord,
    status: String,
    candidates: Vec<RepeatAlignment>,
    alignment_candidates: usize,
    partial: bool,
    detail_truncated: bool,
) -> RepeatAssessment {
    let length = contig.sequence.len();
    let intervals = merge(spans);
    let repeat_bases = intervals.iter().map(|s| s.end - s.start).sum::<usize>();
    let repeat_fraction = repeat_bases as f64 / length.max(1) as f64;
    let (mut alignments, dedup_truncated) = deduplicate_alignments(candidates);
    let alignments_truncated = detail_truncated || dedup_truncated;
    let (families, projection_limited) =
        repeat_family_details(&mut alignments, partial || alignments_truncated);
    let detail_complete = !partial && !alignments_truncated && !projection_limited;
    let stats = repeat_stats(&alignments, &families);
    RepeatAssessment {
        status,
        repeat_bases,
        repeat_fraction,
        flag: contig.circular && length < 50_000 && repeat_fraction > 0.7,
        intervals,
        alignments,
        families,
        stats,
        detail_status: format!(
            "{}; canonical representative adjacent-SA/seeded pairs, not all pair combinations; retained limit {MAX_RETAINED_ALIGNMENTS}, candidate limit {MAX_ALIGNMENT_CANDIDATES}, family-locus limit {MAX_FAMILY_LOCI}, exact-projection work/edge limits {MAX_PROJECTION_WORK}/{MAX_DERIVED_EDGES}; reverse-overlap CIGAR arms trimmed to best local score (+2 match, -4 mismatch/gap), measured identity is matches/alignment columns; counts describe observed assembly loci, not genomic copy number",
            if detail_complete {
                "representative details retained"
            } else {
                "partial: search/work or retained-detail limit"
            }
        ),
        detail_complete,
        search_exhaustive: false,
        alignment_candidates,
        alignments_truncated,
    }
}

fn one(contig: &ContigRecord) -> Result<RepeatAssessment> {
    let length = contig.sequence.len();
    let sequence: Vec<_> = contig
        .sequence
        .iter()
        .map(|base| match base.to_ascii_uppercase() {
            b'A' => b'A',
            b'C' => b'C',
            b'G' => b'G',
            b'T' => b'T',
            _ => b'N',
        })
        .collect();
    let exact = exact_evidence(&sequence);
    let mut spans = exact.intervals;
    let mut candidates = exact.alignments;
    let mut alignment_candidates = exact.candidates;
    let mut detail_truncated = exact.truncated;
    if exact.coordinate_limit {
        return Ok(assessment(
            spans,
            contig,
            "partial: suffix-array coordinate limit (2L+1 exceeds i32); repeat search skipped, absence of a flag is inconclusive".into(),
            candidates,
            alignment_candidates,
            true,
            detail_truncated,
        ));
    }
    // k9 preserves the sensitive short-circle screen; a production k15/w5
    // sketch avoids the quadratic random-k9 collision bound on long contigs.
    let (k, w) = if length < 50_000 { (9, 3) } else { (15, 5) };
    let (anchor_work, dropped_hashes) = sketch_anchor_work(&sequence, k, w);
    if anchor_work > MAX_ANCHOR_WORK {
        return Ok(assessment(
            spans,
            contig,
            format!(
                "partial: work cap; exact direct/inverted repeat coverage assessed, imperfect self-alignment skipped (actual k{k}/w{w} sketch anchor bound {anchor_work} > {MAX_ANCHOR_WORK}); fraction is a lower bound, absence of a flag is inconclusive"
            ),
            candidates,
            alignment_candidates,
            true,
            detail_truncated,
        ));
    }
    if length > MIN_REPEAT_ALIGNMENT && anchor_work > 0 {
        // Same query/reference name is required for NO_DIAG to suppress identity anchors.
        let name = "repeat_self";
        let mut mapper = Aligner::builder(Preset::MapOnt)
            .k(k)
            .w(w)
            .cigar(true)
            .index_max_occ(SEED_OCCURRENCE_CAP)
            .from_seqs(vec![(name.into(), sequence.clone())])?;
        let o = mapper.options_mut();
        o.flags
            .insert(AlignFlags::ALL_CHAINS | AlignFlags::NO_DIAG | AlignFlags::NO_LJOIN);
        o.flags.remove(AlignFlags::NO_DUAL);
        o.seeding.mid_occ = SEED_OCCURRENCE_CAP;
        o.seeding.max_occ = SEED_OCCURRENCE_CAP;
        o.seeding.q_occ_frac = 1.0;
        o.chaining.min_cnt = 3;
        o.chaining.min_chain_score = 30;
        o.chaining.max_gap = 200;
        o.chaining.max_gap_ref = 200;
        o.alignment.min_dp_max = 30;
        o.alignment.min_dp_len = 200;
        o.alignment.max_sw_mat = 8_000_000;
        o.filtering.pri_ratio = 0.0;
        for hit in mapper.map_seq(name, &sequence).mappings {
            let qs = hit.query_start as usize;
            let qe = hit.query_end as usize;
            let ts = hit.target_start as usize;
            let te = hit.target_end as usize;
            if hit.block_len <= MIN_REPEAT_ALIGNMENT
                || qs >= qe
                || qe > length
                || ts >= te
                || te > length
            {
                continue;
            }
            let Some(alignment) = seeded_alignment(&hit, &sequence) else {
                continue;
            };
            spans.push(RepeatInterval {
                start: alignment.query_start,
                end: alignment.query_end,
            });
            spans.push(RepeatInterval {
                start: alignment.target_start,
                end: alignment.target_end,
            });
            alignment_candidates = alignment_candidates.saturating_add(1);
            if candidates.len() < MAX_ALIGNMENT_CANDIDATES {
                candidates.push(alignment);
            } else {
                detail_truncated = true;
            }
        }
    }
    Ok(assessment(
        spans,
        contig,
        format!(
            "assessed: exact suffix-array repeats plus seeded Rust self-alignment (k{k}/w{w}, occurrence cap512, actual sketch anchor bound {anchor_work}, {dropped_hashes} over-occurrence hashes dropped, DP matrix cap8000000); >200 bp and >=80% identity; fraction is a lower bound, search is not exhaustive and absence is inconclusive"
        ),
        candidates,
        alignment_candidates,
        dropped_hashes > 0,
        detail_truncated,
    ))
}

pub fn assess(contigs: &[ContigRecord]) -> Result<Vec<RepeatAssessment>> {
    // Indexed collection preserves input contig order across worker counts.
    contigs.par_iter().map(one).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sequence(n: usize) -> Vec<u8> {
        sequence_seed(n, 12345)
    }
    fn sequence_seed(n: usize, mut x: u64) -> Vec<u8> {
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                b"ACGT"[(x & 3) as usize]
            })
            .collect()
    }
    fn contig(dna: Vec<u8>, circular: bool) -> ContigRecord {
        ContigRecord {
            id: "control".into(),
            sequence: dna,
            coverage: 0.0,
            circular,
        }
    }

    fn flanked_copies(copies: &[Vec<u8>]) -> (ContigRecord, Vec<(usize, usize)>) {
        let mut dna = sequence_seed(300, 444333);
        dna.extend(vec![b'N'; 16]);
        let mut loci = Vec::new();
        for (i, copy) in copies.iter().enumerate() {
            if i > 0 {
                dna.extend(vec![b'N'; 16]);
                dna.extend(sequence_seed(350 + i * 17, 777888 + i as u64));
                dna.extend(vec![b'N'; 16]);
            }
            loci.push((dna.len(), dna.len() + copy.len()));
            dna.extend(copy);
        }
        dna.extend(vec![b'N'; 16]);
        dna.extend(sequence_seed(300, 999777));
        (contig(dna, false), loci)
    }

    fn alignment(qs: usize, qe: usize, ts: usize, te: usize, strand: &str) -> RepeatAlignment {
        RepeatAlignment {
            query_start: qs,
            query_end: qe,
            target_start: ts,
            target_end: te,
            strand: strand.into(),
            alignment_length: qe - qs,
            matches: qe - qs,
            identity: 1.0,
            source: "exact".into(),
            family_id: None,
        }
    }

    #[test]
    fn known_direct_and_inverted_copies_count_distinct_loci() -> Result<()> {
        let repeat = sequence_seed(900, 98765);
        for copies in [2, 3] {
            for inverted in [false, true] {
                let mut dna = Vec::new();
                for copy in 0..copies {
                    if copy > 0 {
                        dna.extend(vec![b'N'; 700]);
                    }
                    dna.extend(if inverted && copy % 2 == 1 {
                        crate::io::reverse_complement(&repeat)
                    } else {
                        repeat.clone()
                    });
                }
                let result = one(&contig(dna, false))?;
                assert!(!result.flag, "linear contigs never receive the circle flag");
                assert_eq!(result.repeat_bases, copies * repeat.len());
                let family = result
                    .families
                    .iter()
                    .find(|f| f.observed_copy_count == Some(copies))
                    .expect("one observed family with the planted distinct loci");
                assert_eq!(family.repeat_length, repeat.len());
                assert_eq!(family.loci[0].strand, "+");
                assert_eq!(family.loci[1].strand, if inverted { "-" } else { "+" });
                assert!(result.alignments.iter().all(|a| a.identity == 1.0));
                assert_eq!(result.stats.max_observed_copy_count, Some(copies));
            }
        }
        Ok(())
    }

    #[test]
    fn independent_flanks_do_not_hide_three_exact_physical_copies() -> Result<()> {
        let repeat = sequence_seed(1200, 454545);
        for inverted in [false, true] {
            let middle = if inverted {
                crate::io::reverse_complement(&repeat)
            } else {
                repeat.clone()
            };
            let (contig, expected) = flanked_copies(&[repeat.clone(), middle, repeat.clone()]);
            let result = one(&contig)?;
            let family = result
                .families
                .iter()
                .find(|f| {
                    f.observed_copy_count == Some(3)
                        && f.loci.iter().zip(&expected).all(|(locus, &(start, end))| {
                            locus.start.abs_diff(start) < 50 && locus.end.abs_diff(end) < 50
                        })
                })
                .expect("three exact cores survive approximate overlapping concatenations");
            assert_eq!(family.loci[1].strand, if inverted { "-" } else { "+" });
        }
        Ok(())
    }

    #[test]
    fn independent_flanks_are_trimmed_from_imperfect_inverted_core() -> Result<()> {
        let repeat = sequence_seed(1200, 565656);
        let mut copy = repeat.clone();
        for base in copy.iter_mut().skip(49).step_by(50) {
            *base = if *base == b'A' { b'C' } else { b'A' };
        }
        let (contig, cores) = flanked_copies(&[repeat, crate::io::reverse_complement(&copy)]);
        let result = one(&contig)?;
        let hit = result
            .alignments
            .iter()
            .find(|a| {
                a.source == "seeded"
                    && a.strand == "-"
                    && (1100..1300).contains(&a.alignment_length)
            })
            .expect("trimmed imperfect inverted alignment");
        assert!((0.97..0.99).contains(&hit.identity));
        assert!(hit.query_start.abs_diff(cores[0].0) < 50);
        assert!(hit.query_end.abs_diff(cores[0].1) < 50);
        assert!(hit.target_start.abs_diff(cores[1].0) < 50);
        assert!(hit.target_end.abs_diff(cores[1].1) < 50);
        Ok(())
    }

    #[test]
    fn nested_exact_families_project_observed_subloci_without_inflating_parent() -> Result<()> {
        let sub = sequence_seed(300, 676767);
        let parent = [sub.clone(), sequence_seed(600, 787878)].concat();
        let (contig, cores) = flanked_copies(&[parent.clone(), parent, sub]);
        let result = one(&contig)?;
        assert!(
            result
                .families
                .iter()
                .any(|f| { f.observed_copy_count == Some(2) && f.repeat_length == 900 })
        );
        let family = result
            .families
            .iter()
            .find(|f| f.observed_copy_count == Some(3) && (290..310).contains(&f.repeat_length))
            .expect("three short exact loci proved through the longer exact parent");
        assert!(family.status.contains("projected exact subloci"));
        assert!(
            family
                .loci
                .iter()
                .zip(cores)
                .all(|(locus, core)| { locus.start == core.0 && locus.end == core.0 + 300 })
        );
        let mut inverted = vec![
            alignment(0, 900, 1000, 1900, "-"),
            alignment(0, 300, 2500, 2800, "+"),
        ];
        let families = repeat_families(&mut inverted, false);
        let short = families
            .iter()
            .find(|f| f.observed_copy_count == Some(3))
            .unwrap();
        assert_eq!((short.loci[1].start, short.loci[1].end), (1600, 1900));
        assert_eq!(short.loci[1].strand, "-");
        Ok(())
    }

    #[test]
    fn gapped_parent_supersedes_shifted_exact_subhits_between_the_same_loci() -> Result<()> {
        let repeat = sequence_seed(1200, 898989);
        let gapped = [
            repeat[..300].to_vec(),
            repeat[340..700].to_vec(),
            sequence_seed(20, 919191),
            repeat[700..].to_vec(),
        ]
        .concat();
        let (contig, _) = flanked_copies(&[repeat, gapped]);
        let result = one(&contig)?;
        assert_eq!(result.alignments.len(), 1);
        let hit = &result.alignments[0];
        assert_eq!(hit.source, "seeded");
        assert!((hit.identity - 1160.0 / 1220.0).abs() < 0.01);
        assert_eq!(result.stats.max_observed_copy_count, Some(2));
        Ok(())
    }

    #[test]
    fn imperfect_copies_retain_measured_length_and_identity() -> Result<()> {
        let repeat = sequence_seed(1000, 54545);
        let mut copy = repeat.clone();
        for base in copy.iter_mut().skip(29).step_by(50) {
            *base = if *base == b'A' { b'C' } else { b'A' };
        }
        for inverted in [false, true] {
            let dna = [
                repeat.clone(),
                vec![b'N'; 700],
                if inverted {
                    crate::io::reverse_complement(&copy)
                } else {
                    copy.clone()
                },
            ]
            .concat();
            let result = one(&contig(dna, false))?;
            assert!(
                result
                    .families
                    .iter()
                    .any(|f| f.observed_copy_count == Some(2))
            );
            let hit = result
                .alignments
                .iter()
                .find(|a| a.source == "seeded" && a.alignment_length >= 900)
                .expect("full imperfect nucleotide alignment");
            assert_eq!(hit.strand, if inverted { "-" } else { "+" });
            assert!((0.95..1.0).contains(&hit.identity));
            assert_eq!(
                hit.identity,
                hit.matches as f64 / hit.alignment_length as f64
            );
            assert!(!result.search_exhaustive);
        }
        Ok(())
    }

    #[test]
    fn reverse_arm_trace_counts_actual_matches_and_all_gap_columns() {
        let reference = sequence_seed(500, 741852);
        let mut query = [
            reference[..200].to_vec(),
            vec![b'A'; 20],
            reference[200..300].to_vec(),
            reference[310..].to_vec(),
        ]
        .concat();
        query[100] = if query[100] == b'A' { b'C' } else { b'A' };
        let dna = [
            reference,
            vec![b'N'; 100],
            crate::io::reverse_complement(&query),
        ]
        .concat();
        let arm = disjoint_reverse_arm(
            &dna,
            dna.len(),
            0,
            &[
                (200, b'M'),
                (20, b'I'),
                (100, b'M'),
                (10, b'D'),
                (190, b'M'),
            ],
        )
        .unwrap();
        assert_eq!((arm.query_start, arm.query_end), (0, 500));
        assert_eq!((arm.target_start, arm.target_end), (600, 1110));
        assert_eq!(arm.strand, "-");
        assert_eq!(arm.alignment_length, 520);
        assert_eq!(arm.matches, 489);
        assert_eq!(arm.identity, 489.0 / 520.0);
    }

    #[test]
    fn reciprocal_and_collinear_nested_hits_are_not_extra_copies() {
        let outer = alignment(100, 1000, 2100, 3000, "+");
        let mut reciprocal = outer.clone();
        std::mem::swap(&mut reciprocal.query_start, &mut reciprocal.target_start);
        std::mem::swap(&mut reciprocal.query_end, &mut reciprocal.target_end);
        let nested = alignment(200, 600, 2200, 2600, "+");
        let (mut retained, truncated) = deduplicate_alignments(vec![
            outer,
            canonical_alignment(reciprocal).unwrap(),
            nested,
        ]);
        assert!(!truncated);
        assert_eq!(retained.len(), 1);
        let families = repeat_families(&mut retained, false);
        assert_eq!(families.len(), 1);
        assert_eq!(families[0].observed_copy_count, Some(2));
        // A different repeat relationship within the outer intervals is not
        // collinear, so containment alone must not erase its separate evidence.
        let (_, truncated) = deduplicate_alignments(vec![
            alignment(100, 1000, 2100, 3000, "+"),
            alignment(200, 600, 2400, 2800, "+"),
        ]);
        assert!(!truncated);
        assert_eq!(
            deduplicate_alignments(vec![
                alignment(100, 1000, 2100, 3000, "+"),
                alignment(200, 600, 2400, 2800, "+"),
            ])
            .0
            .len(),
            2
        );
    }

    #[test]
    fn overlapping_tandem_and_parity_conflict_counts_are_unresolved() -> Result<()> {
        let result = one(&contig(sequence_seed(300, 55555).repeat(3), true))?;
        assert!(result.repeat_fraction > 0.7);
        assert!(
            result
                .families
                .iter()
                .all(|f| f.observed_copy_count.is_none())
        );
        assert!(
            result
                .families
                .iter()
                .any(|f| f.status.contains("overlapping/tandem"))
        );
        let mut close = vec![alignment(0, 300, 20, 320, "+")];
        let family = repeat_families(&mut close, false).remove(0);
        assert_eq!(family.observed_copy_count, None);
        let mut conflict = vec![
            alignment(0, 300, 1000, 1300, "+"),
            alignment(1000, 1300, 2000, 2300, "+"),
            alignment(0, 300, 2000, 2300, "-"),
        ];
        let family = repeat_families(&mut conflict, false).remove(0);
        assert_eq!(family.observed_copy_count, None);
        assert!(family.status.contains("orientation conflict"));
        Ok(())
    }

    #[test]
    fn palindrome_identity_is_one_physical_locus_and_caps_keep_exact_coverage() {
        assert!(canonical_alignment(alignment(0, 600, 0, 600, "-")).is_none());
        let repeat = sequence_seed(300, 45678);
        let dna = [repeat.clone(), crate::io::reverse_complement(&repeat)].concat();
        let full = exact_evidence(&dna);
        let capped = exact_evidence_with_limit(&dna, 0);
        assert!(capped.truncated);
        assert!(capped.alignments.is_empty());
        assert_eq!(
            full.intervals
                .iter()
                .map(|i| (i.start, i.end))
                .collect::<Vec<_>>(),
            capped
                .intervals
                .iter()
                .map(|i| (i.start, i.end))
                .collect::<Vec<_>>()
        );
        assert!(
            full.alignments
                .iter()
                .all(|a| { (a.query_start, a.query_end) != (a.target_start, a.target_end) })
        );
    }

    #[test]
    fn palindrome_self_identity_does_not_flag_short_inverted_arms() -> Result<()> {
        for (arm_length, expected) in [(150, false), (300, true)] {
            let arm = sequence_seed(arm_length, 556677);
            let dna = [arm.clone(), crate::io::reverse_complement(&arm)].concat();
            let result = one(&contig(dna, true))?;
            assert_eq!(result.flag, expected, "arm length {arm_length}");
            if expected {
                assert!(result.families.iter().any(|f| {
                    f.observed_copy_count == Some(2) && f.repeat_length == arm_length
                }));
            } else {
                assert_eq!(result.repeat_bases, 0);
                assert!(result.alignments.is_empty());
            }
        }
        Ok(())
    }

    #[test]
    fn long_linear_contigs_are_assessed_without_a_circle_flag() -> Result<()> {
        let repeat = sequence_seed(1200, 71717);
        let dna = [repeat.clone(), sequence_seed(52_000, 82828), repeat].concat();
        let result = one(&contig(dna, false))?;
        assert!(!result.flag);
        assert!(result.repeat_bases >= 2400);
        assert_eq!(result.stats.max_observed_copy_count, Some(2));
        assert!(result.status.contains("k15/w5"));
        Ok(())
    }

    #[test]
    fn all_contig_repeat_reports_are_identical_across_thread_counts() -> Result<()> {
        let repeat = sequence_seed(900, 99999);
        let contigs = vec![
            contig(sequence_seed(2000, 77777), false),
            contig(
                [repeat.clone(), vec![b'N'; 700], repeat.clone()].concat(),
                false,
            ),
            contig(
                [
                    repeat.clone(),
                    vec![b'N'; 700],
                    crate::io::reverse_complement(&repeat),
                ]
                .concat(),
                true,
            ),
        ];
        let run = |threads| -> Result<Vec<u8>> {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()?;
            Ok(serde_json::to_vec(&pool.install(|| assess(&contigs))?)?)
        };
        assert_eq!(run(1)?, run(4)?);
        Ok(())
    }
    #[test]
    fn repeat_union_does_not_double_count_nested_hits() {
        let x = merge(vec![
            RepeatInterval { start: 20, end: 80 },
            RepeatInterval { start: 0, end: 40 },
            RepeatInterval {
                start: 70,
                end: 100,
            },
        ]);
        assert_eq!(x.len(), 1);
        assert_eq!((x[0].start, x[0].end), (0, 100));
    }
    #[test]
    fn exact_self_alignment_detects_dispersed_and_inverted_repeats() -> Result<()> {
        let repeat = sequence(900);
        let spacer = sequence(120);
        for copy in [repeat.clone(), crate::io::reverse_complement(&repeat)] {
            let c = ContigRecord {
                id: "test".into(),
                sequence: [repeat.clone(), spacer.clone(), copy].concat(),
                coverage: 0.0,
                circular: true,
            };
            let r = one(&c)?;
            assert!(r.flag, "fraction {}", r.repeat_fraction);
        }
        Ok(())
    }

    #[test]
    fn seeded_fallback_detects_imperfect_direct_and_inverted_repeats() -> Result<()> {
        let repeat = sequence(900);
        let mut mutated = repeat.clone();
        // Break every possible >200 bp exact match without losing homology.
        for base in mutated.iter_mut().skip(49).step_by(50) {
            *base = match *base {
                b'A' => b'C',
                b'C' => b'G',
                b'G' => b'T',
                _ => b'A',
            };
        }
        for copy in [mutated.clone(), crate::io::reverse_complement(&mutated)] {
            let c = ContigRecord {
                id: "imperfect".into(),
                sequence: [repeat.clone(), sequence(120), copy].concat(),
                coverage: 0.0,
                circular: true,
            };
            assert!(exact_repeats(&c.sequence).is_empty());
            let result = one(&c)?;
            assert!(result.flag, "fraction {}", result.repeat_fraction);
            assert!(result.status.contains("plus seeded Rust self-alignment"));
        }
        Ok(())
    }
    #[test]
    fn exact_suffix_array_recovers_seed_saturated_long_period_repeats() -> Result<()> {
        for period in [1, 100, 128] {
            let motif = sequence(period);
            let mut dna = motif.repeat(49_000usize.div_ceil(period));
            dna.truncate(49_000);
            let c = ContigRecord {
                id: format!("period{period}"),
                sequence: dna,
                coverage: 0.0,
                circular: true,
            };
            let result = one(&c)?;
            assert!(result.flag);
            assert_eq!(result.repeat_bases, c.sequence.len());
            assert!(!result.search_exhaustive);
            assert!(
                result
                    .families
                    .iter()
                    .all(|f| f.observed_copy_count.is_none())
            );
        }
        Ok(())
    }

    #[test]
    fn exact_matches_do_not_cross_n_or_molecule_boundaries() {
        assert!(exact_repeats(&vec![b'N'; 1000]).is_empty());
        assert!(exact_repeats(&vec![b'A'; 201]).is_empty());
        assert_eq!(exact_repeats(&vec![b'A'; 202])[0].end, 202);
        let dna = [vec![b'A'; 200], vec![b'N'; 20], vec![b'A'; 200]].concat();
        assert!(exact_repeats(&dna).is_empty());
        let dna = [vec![b'A'; 201], vec![b'N'; 20], vec![b'A'; 201]].concat();
        let spans = exact_repeats(&dna);
        assert_eq!(spans.len(), 2);
        assert_eq!((spans[0].start, spans[0].end), (0, 201));
        assert_eq!((spans[1].start, spans[1].end), (221, 422));
        // A unique ordinary molecule must not match its own identity diagonal.
        assert!(exact_repeats(&sequence(2000)).is_empty());
    }

    #[test]
    fn exact_inverted_repeats_are_projected_to_original_coordinates() {
        let repeat = sequence(250);
        let mut dna = repeat.clone();
        dna.extend(vec![b'N'; 30]);
        dna.extend(crate::io::reverse_complement(&repeat));
        let spans = exact_repeats(&dna);
        assert_eq!(spans.len(), 2);
        assert_eq!((spans[0].start, spans[0].end), (0, 250));
        assert_eq!((spans[1].start, spans[1].end), (280, 530));
    }

    #[test]
    fn work_cap_keeps_negative_repeat_assessment_explicitly_partial() -> Result<()> {
        let dna = [sequence(100).repeat(120), sequence(35_000)].concat();
        assert!(anchor_work_bound(&dna) > MAX_ANCHOR_WORK);
        let result = one(&ContigRecord {
            id: "partial".into(),
            sequence: dna,
            coverage: 0.0,
            circular: true,
        })?;
        assert!(!result.flag);
        assert!(result.status.starts_with("partial: work cap"));
        assert!(result.status.contains("inconclusive"));
        Ok(())
    }

    #[test]
    fn occurrence_bound_includes_high_full_kmer_counts() {
        assert_eq!(anchor_work_bound(&vec![b'A'; 1000]), 512 * 511);
        assert_eq!(anchor_work_bound(&vec![b'N'; 1000]), 0);
    }
    #[test]
    fn random_identity_diagonal_does_not_flag_as_repeat() -> Result<()> {
        let c = ContigRecord {
            id: "random".into(),
            sequence: sequence(2000),
            coverage: 0.0,
            circular: true,
        };
        assert!(!one(&c)?.flag);
        Ok(())
    }
}
