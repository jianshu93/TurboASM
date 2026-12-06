//! Recover base-space sequence from observed, oriented minimizer intervals.
//!
//! Adjacent-token occurrences point into the original reads; token values are
//! never decoded into invented bases. Raw coordinates preserve homopolymer run
//! lengths. Forward intervals use `[a.start, b.start)`, whereas reverse traversal
//! uses the reverse complement of `[a.end, b.end)`. Mixing these coordinate
//! conventions shifts reverse-read joins and is incorrect.
//!
//! This alpha implementation keeps all input reads in memory. Its occurrence
//! index retains at most 64 observations per unordered pair, in stable read
//! order. Up to eight flanking minimizers on each side distinguish repeat
//! contexts. Unsupported pairs and inconsistent anchor strands are errors.
//! Unanchored terminal extensions are deliberately omitted, including when a
//! graph path permits extension: an individual read overhang is insufficient
//! evidence to extend an assembly. Thus linear output spans its first through
//! last observed anchors. Circular output contains one cycle without a second
//! closure anchor. Intervals over minipoa's bounded limit use a single observed
//! representative, with a warning; they are never padded or truncated for POA.

use crate::consensus::{MAX_FRAGMENT_BASES, MAX_SUPPORT_READS, consensus};
use crate::dedup::ContigRecord;
use crate::graph::AssemblyPath;
use crate::io::reverse_complement;
use crate::minimizer::{Minimizer, SketchRead};
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

pub(crate) const MAX_OCCURRENCES: usize = 64;
pub(crate) const CONTEXT_RADIUS: usize = 8;

#[derive(Clone, Copy)]
struct Occurrence {
    sketch: usize,
    segment: usize,
    pair: usize,
}

pub(crate) struct Fragment {
    pub(crate) read_id: usize,
    pub(crate) context: (usize, usize),
    pub(crate) sequence: Vec<u8>,
    pub(crate) start_anchor: Vec<u8>,
    pub(crate) end_anchor: Vec<u8>,
}

pub(crate) struct SelectedFragment {
    pub(crate) interval: Vec<u8>,
    pub(crate) compressed_start_anchor: Vec<u8>,
    pub(crate) compressed_end_anchor: Vec<u8>,
    pub(crate) raw_end_anchor: Vec<u8>,
}

type PairIndex = HashMap<(u64, u64), Vec<Occurrence>>;

pub(crate) fn pair_key(a: u64, b: u64) -> (u64, u64) {
    if a <= b { (a, b) } else { (b, a) }
}

/// Reconstruct paths in stable input order, parallelizing independent paths.
pub fn reconstruct_paths(
    paths: &[AssemblyPath],
    reads: &[(String, Vec<u8>)],
    sketches: &[SketchRead],
    max_consensus_reads: usize,
    polish: bool,
) -> Result<Vec<ContigRecord>> {
    let index = build_index(reads, sketches)?;
    let results: Vec<Result<ContigRecord>> = paths
        .par_iter()
        .enumerate()
        .map(|(number, path)| {
            reconstruct_one(path, reads, sketches, &index, max_consensus_reads, polish)
                .with_context(|| format!("reconstructing minimizer path {}", number + 1))
                .map(|sequence| ContigRecord {
                    id: format!("contig_{:06}", number + 1),
                    sequence,
                    coverage: path.coverage,
                    circular: path.circular,
                })
        })
        .collect();
    results.into_iter().collect()
}

fn build_index(reads: &[(String, Vec<u8>)], sketches: &[SketchRead]) -> Result<PairIndex> {
    let mut order: Vec<_> = (0..sketches.len()).collect();
    order.sort_unstable_by_key(|&i| (sketches[i].read_id, i));
    let mut index = PairIndex::new();
    for sketch_id in order {
        let sketch = &sketches[sketch_id];
        let read = reads
            .get(sketch.read_id)
            .with_context(|| format!("sketch references absent read {}", sketch.read_id))?;
        for (segment_id, segment) in sketch.segments.iter().enumerate() {
            for anchor in segment {
                ensure!(
                    anchor.start < anchor.end && anchor.end as usize <= read.1.len(),
                    "invalid minimizer coordinates for read {}",
                    read.0
                );
            }
            for (pair, anchors) in segment.windows(2).enumerate() {
                let (a, b) = (anchors[0], anchors[1]);
                ensure!(
                    a.start < b.start && a.end < b.end,
                    "unordered minimizer coordinates for read {}",
                    read.0
                );
                ensure!(
                    read.1[a.start as usize..b.end as usize]
                        .iter()
                        .all(|base| matches!(base.to_ascii_uppercase(), b'A' | b'C' | b'G' | b'T')),
                    "minimizer segment crosses an ambiguous base in read {}",
                    read.0
                );
                let observations = index.entry(pair_key(a.token, b.token)).or_default();
                if observations.len() < MAX_OCCURRENCES {
                    observations.push(Occurrence {
                        sketch: sketch_id,
                        segment: segment_id,
                        pair,
                    });
                }
            }
        }
    }
    Ok(index)
}

pub(crate) fn path_token(path: &AssemblyPath, position: isize) -> Option<u64> {
    if path.tokens.is_empty() {
        return None;
    }
    if path.circular {
        Some(path.tokens[position.rem_euclid(path.tokens.len() as isize) as usize])
    } else {
        usize::try_from(position)
            .ok()
            .and_then(|i| path.tokens.get(i).copied())
    }
}

pub(crate) fn context_score(
    path: &AssemblyPath,
    path_pair: usize,
    segment: &[Minimizer],
    pair: usize,
    reverse: bool,
) -> (usize, usize) {
    let mut matched = 0;
    let mut conflicts = 0;
    for side in [-1isize, 1] {
        for distance in 1..=CONTEXT_RADIUS as isize {
            let expected_pos = if side < 0 {
                path_pair as isize - distance
            } else {
                path_pair as isize + 1 + distance
            };
            let Some(expected) = path_token(path, expected_pos) else {
                break;
            };
            let source_pos = match (side < 0, reverse) {
                (true, false) | (false, true) => pair as isize - distance,
                (false, false) | (true, true) => pair as isize + 1 + distance,
            };
            let Some(observed) = usize::try_from(source_pos)
                .ok()
                .and_then(|i| segment.get(i))
            else {
                break;
            };
            if observed.token != expected {
                conflicts += 1;
                break;
            }
            matched += 1;
        }
    }
    (matched, 2 - conflicts)
}

pub(crate) fn oriented_fragment(
    sequence: &[u8],
    read_id: usize,
    a: Minimizer,
    b: Minimizer,
    reverse: bool,
    context: (usize, usize),
) -> Fragment {
    let anchor_a = sequence[a.start as usize..a.end as usize].to_ascii_uppercase();
    let anchor_b = sequence[b.start as usize..b.end as usize].to_ascii_uppercase();
    if reverse {
        Fragment {
            read_id,
            context,
            sequence: reverse_complement(
                &sequence[a.end as usize..b.end as usize].to_ascii_uppercase(),
            ),
            start_anchor: reverse_complement(&anchor_b),
            end_anchor: reverse_complement(&anchor_a),
        }
    } else {
        Fragment {
            read_id,
            context,
            sequence: sequence[a.start as usize..b.start as usize].to_ascii_uppercase(),
            start_anchor: anchor_a,
            end_anchor: anchor_b,
        }
    }
}

/// Homopolymer run length can differ between read observations of one anchor.
pub(crate) fn compressed(sequence: &[u8]) -> Vec<u8> {
    let mut result = Vec::with_capacity(sequence.len());
    for &base in sequence {
        if result.last() != Some(&base) {
            result.push(base);
        }
    }
    result
}

/// Select one observed orientation, choose a median-length representative,
/// deduplicate read support and obtain bounded POA consensus. Candidate order
/// must be stable: the first equally contextualized anchor orientation wins.
pub(crate) fn select_fragment_consensus(
    candidates: Vec<Fragment>,
    max_consensus_reads: usize,
    polish: bool,
) -> Result<SelectedFragment> {
    select_fragment_consensus_policy(candidates, max_consensus_reads, polish, Some(0.95), 1)
}

/// Validate whole-interval homology before POA. ONT additionally requires two
/// supporting donors; HiFi retains its original minimum donor count.
pub(crate) fn select_fragment_consensus_policy(
    mut candidates: Vec<Fragment>,
    max_consensus_reads: usize,
    polish: bool,
    minimum_identity: Option<f64>,
    minimum_support: usize,
) -> Result<SelectedFragment> {
    ensure!(
        !candidates.is_empty(),
        "no strand-consistent observed minimizer fragments"
    );
    let best_context = candidates.iter().map(|c| c.context).max().unwrap();
    candidates.retain(|candidate| candidate.context == best_context);
    // Choose one observed orientation before collecting support. In
    // particular an a==b pair must not add both orientations of one read.
    let initial_start = compressed(&candidates[0].start_anchor);
    let initial_end = compressed(&candidates[0].end_anchor);
    candidates.retain(|candidate| {
        compressed(&candidate.start_anchor) == initial_start
            && compressed(&candidate.end_anchor) == initial_end
    });
    let mut lengths: Vec<_> = candidates.iter().map(|c| c.sequence.len()).collect();
    lengths.sort_unstable();
    let median_length = lengths[lengths.len() / 2];
    candidates.sort_by_key(|candidate| {
        (
            candidate.sequence.len().abs_diff(median_length),
            candidate.read_id,
        )
    });
    let representative = candidates.remove(0);
    let mut supported_reads = HashSet::from([representative.read_id]);
    let mut support = Vec::new();
    let limit = max_consensus_reads.clamp(1, MAX_SUPPORT_READS);
    // A read occurring in a repeat counts once. Equally contextualized,
    // differing observations of the same read are not independent votes.
    let mut ambiguous_reads = HashSet::new();
    let mut first_sequences: HashMap<usize, &[u8]> = HashMap::new();
    for candidate in &candidates {
        if let Some(previous) = first_sequences.insert(candidate.read_id, &candidate.sequence)
            && previous != candidate.sequence.as_slice()
        {
            ambiguous_reads.insert(candidate.read_id);
        }
    }
    for candidate in &candidates {
        if support.len() + 1 >= limit {
            break;
        }
        if ambiguous_reads.contains(&candidate.read_id)
            || !supported_reads.insert(candidate.read_id)
        {
            continue;
        }
        if candidate.sequence.len() <= MAX_FRAGMENT_BASES
            && minimum_identity.is_none_or(|identity| {
                crate::consensus::supports_same_interval(
                    &representative.sequence,
                    &candidate.sequence,
                    identity,
                )
            })
        {
            support.push(candidate.sequence.clone());
        }
    }
    let interval = if polish
        && support.len() >= minimum_support
        && !support.is_empty()
        && representative.sequence.len() <= MAX_FRAGMENT_BASES
    {
        consensus(&representative.sequence, &support, limit - 1)
            .map_err(anyhow::Error::msg)
            .context("POA consensus for observed minimizer interval")?
    } else {
        if polish && representative.sequence.len() > MAX_FRAGMENT_BASES {
            log::warn!(
                "POA interval has {} bases (> {}); retaining an observed fragment",
                representative.sequence.len(),
                MAX_FRAGMENT_BASES
            );
        }
        representative.sequence.clone()
    };
    ensure!(!interval.is_empty(), "empty observed minimizer interval");
    Ok(SelectedFragment {
        interval,
        compressed_start_anchor: initial_start,
        compressed_end_anchor: initial_end,
        raw_end_anchor: representative.end_anchor,
    })
}

fn reconstruct_one(
    path: &AssemblyPath,
    reads: &[(String, Vec<u8>)],
    sketches: &[SketchRead],
    index: &PairIndex,
    max_consensus_reads: usize,
    polish: bool,
) -> Result<Vec<u8>> {
    ensure!(!path.tokens.is_empty(), "empty minimizer path");
    ensure!(
        path.circular || path.tokens.len() >= 2,
        "linear path requires at least two anchors"
    );
    let pair_count = if path.circular {
        path.tokens.len()
    } else {
        path.tokens.len() - 1
    };
    let mut output = Vec::new();
    let mut previous_anchor: Option<Vec<u8>> = None;
    let mut first_anchor: Option<Vec<u8>> = None;
    let mut last_raw_anchor = Vec::new();
    for position in 0..pair_count {
        let a = path.tokens[position];
        let b = path.tokens[(position + 1) % path.tokens.len()];
        let observations = index.get(&pair_key(a, b)).with_context(|| {
            format!("missing read-supported minimizer pair {position}: {a} -> {b}")
        })?;
        let mut candidates = Vec::new();
        for occurrence in observations {
            let sketch = &sketches[occurrence.sketch];
            let segment = &sketch.segments[occurrence.segment];
            let left = segment[occurrence.pair];
            let right = segment[occurrence.pair + 1];
            let read = &reads[sketch.read_id].1;
            for reverse in [false, true] {
                let pair = if reverse {
                    (right.token, left.token)
                } else {
                    (left.token, right.token)
                };
                if pair != (a, b) {
                    continue;
                }
                let candidate = oriented_fragment(
                    read,
                    sketch.read_id,
                    left,
                    right,
                    reverse,
                    context_score(path, position, segment, occurrence.pair, reverse),
                );
                if previous_anchor
                    .as_ref()
                    .is_none_or(|anchor| compressed(&candidate.start_anchor) == *anchor)
                {
                    candidates.push(candidate);
                }
            }
        }
        ensure!(
            !candidates.is_empty(),
            "strand-inconsistent read anchors at minimizer pair {position}: {a} -> {b}"
        );
        let selected = select_fragment_consensus(candidates, max_consensus_reads, polish)
            .with_context(|| {
                format!("selecting observed fragment at minimizer pair {position}: {a} -> {b}")
            })?;
        output.extend_from_slice(&selected.interval);
        first_anchor.get_or_insert(selected.compressed_start_anchor);
        previous_anchor = Some(selected.compressed_end_anchor);
        last_raw_anchor = selected.raw_end_anchor;
    }
    if path.circular {
        ensure!(
            first_anchor == previous_anchor,
            "circular closure anchor has inconsistent strand"
        );
    } else {
        output.extend_from_slice(&last_raw_anchor);
    }
    if output.is_empty() {
        bail!("path reconstruction produced no bases");
    }
    Ok(output)
}
