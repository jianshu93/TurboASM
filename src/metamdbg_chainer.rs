//! Active MinimizerChainer from metaMDBG 62951a74, isolated from correction.
//!
//! Chaining uses base positions and minimizer directions; alignment expansion
//! retains the native u32::MAX gap sentinel and one-pass gap normalization.
//! Invalid native early-return fields are initialized here instead of exposing
//! C++ uninitialized state. No inferred alignment is present when align_length=0.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

pub const GAP: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
pub struct ChainerRead<'a> {
    pub read_id: usize,
    pub tokens: &'a [u64],
    pub positions: &'a [u32],
    pub read_length: usize,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Anchor {
    pub reference_position: i32,
    pub query_position: i32,
    pub reverse: bool,
    pub reference_index: i32,
    pub query_index: i32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ChainingAlignment {
    pub reference_read_id: usize,
    pub query_read_id: usize,
    pub query_reversed: bool,
    pub chaining_score: f32,
    pub matches: i32,
    pub mismatches: i32,
    pub deletions: i32,
    pub insertions: i32,
    pub identity: f32,
    pub overhang_start: u32,
    pub overhang_end: u32,
    pub align_length: u32,
    pub alignment: Vec<(u32, u32)>,
    pub reference_start: u32,
    pub reference_end: u32,
    pub query_start: u32,
    pub query_end: u32,
    pub query_length: i64,
    pub reference_length: i64,
    pub reference_start_index: u32,
    pub reference_end_index: u32,
}

impl ChainingAlignment {
    /// Native strict inequalities are intentional, including the right end.
    pub fn is_maximal_mapping(&self, max_overhang: i64) -> bool {
        ((i64::from(self.query_start) < max_overhang)
            || (i64::from(self.reference_start) < max_overhang))
            && ((i64::from(self.query_end) + max_overhang > self.query_length)
                || (i64::from(self.reference_end) + max_overhang > self.reference_length))
    }
}

/// Best chain in the already position-sorted anchor collection. The native
/// predecessor limit counts anchors, rather than bases or minimizer indices.
fn chain_anchors(anchors: &[Anchor], max_band: i64) -> (f32, Vec<usize>) {
    let mut scores = vec![0f32; anchors.len()];
    let mut parents = vec![None; anchors.len()];
    for (i, current) in anchors.iter().enumerate() {
        let mut best_score = 0f32;
        let mut best = None;
        for j in (0..i).rev() {
            if (i - j) as i64 > max_band {
                break;
            }
            let previous = &anchors[j];
            if current.reverse != previous.reverse
                || current.reference_position == previous.reference_position
                || current.query_position == previous.query_position
            {
                continue;
            }
            let reference_distance =
                i64::from(current.reference_position) - i64::from(previous.reference_position);
            let query_distance = if current.reverse {
                i64::from(previous.query_position) - i64::from(current.query_position)
            } else {
                i64::from(current.query_position) - i64::from(previous.query_position)
            };
            if query_distance > 5000 || reference_distance > 5000 || reference_distance <= 0 {
                continue;
            }
            let gap = (reference_distance - query_distance).abs();
            if gap > 100 {
                continue;
            }
            if (current.reverse && current.query_position > previous.query_position)
                || (!current.reverse && current.query_position < previous.query_position)
            {
                continue;
            }
            let score = scores[j] + (20f32 - gap as f32);
            // Native keeps the closest preceding anchor on equal scores.
            if score > best_score {
                best_score = score;
                best = Some(j);
            }
        }
        if let Some(previous) = best {
            scores[i] = best_score;
            parents[i] = Some(previous);
        } else {
            scores[i] = 20.0;
        }
    }
    let mut maximum = 0f32;
    let mut index = None;
    for (i, &score) in scores.iter().enumerate() {
        // Native keeps the earliest ending anchor on an equal total score.
        if score > maximum {
            maximum = score;
            index = Some(i);
        }
    }
    let mut interval = Vec::new();
    while let Some(i) = index {
        interval.push(i);
        index = parents[i];
    }
    interval.reverse();
    (maximum, interval)
}

/// Preserve native normalizeAlignment's single forward pass. A moved match can
/// delete a later double-gap column; counters deliberately remain unchanged.
fn normalize_alignment(alignment: &mut Vec<(u32, u32)>, reference: &[u64], query: &[u64]) {
    let mut i = 0;
    while i < alignment.len() {
        let (r, q) = alignment[i];
        if r == GAP {
            if let Some(j) = (i..alignment.len()).find(|&j| alignment[j].0 != GAP) {
                let next = alignment[j].0;
                if reference[next as usize] == query[q as usize] {
                    alignment[i].0 = next;
                    alignment[j].0 = GAP;
                }
                if alignment[j] == (GAP, GAP) {
                    alignment.remove(j);
                }
            }
        } else if q == GAP
            && let Some(j) = (i..alignment.len()).find(|&j| alignment[j].1 != GAP)
        {
            let next = alignment[j].1;
            if reference[r as usize] == query[next as usize] {
                alignment[i].1 = next;
                alignment[j].1 = GAP;
            }
            if alignment[j] == (GAP, GAP) {
                alignment.remove(j);
            }
        }
        i += 1;
    }
}

pub fn compute_chaining_alignment(
    anchors: &mut [Anchor],
    reference: ChainerRead<'_>,
    query: ChainerRead<'_>,
    minimizer_size: usize,
    max_chaining_band: i64,
) -> Result<ChainingAlignment> {
    let mut result = ChainingAlignment::default();
    if anchors.len() < 3 {
        return Ok(result);
    }
    ensure!(
        minimizer_size > 0 && max_chaining_band >= 0,
        "invalid native chainer parameters"
    );
    for read in [reference, query] {
        ensure!(
            read.tokens.len() == read.positions.len() && read.tokens.len() <= i32::MAX as usize,
            "native chainer token/position lengths differ or exceed index capacity"
        );
        ensure!(
            read.read_length <= i64::MAX as usize,
            "native chainer read length exceeds i64"
        );
    }
    ensure!(
        anchors.iter().all(|a| a.reference_index >= 0
            && a.query_index >= 0
            && (a.reference_index as usize) < reference.tokens.len()
            && (a.query_index as usize) < query.tokens.len()
            && a.reference_position >= 0
            && a.query_position >= 0),
        "native chainer anchor outside read"
    );
    // Source std::sort orders by these two coordinates only. Equal-coordinate
    // anchors are equivalent under that comparator and cannot chain together.
    anchors.sort_unstable_by_key(|a| (a.reference_position, a.query_position));
    let (score, chain) = chain_anchors(anchors, max_chaining_band);
    if chain.len() <= 3 {
        return Ok(result);
    }
    let first = anchors[chain[0]];
    let last = anchors[*chain.last().unwrap()];
    let reversed = first.query_index > last.query_index;
    let fr = first.reference_index as usize;
    let fq = first.query_index as usize;
    let lr = last.reference_index as usize;
    let lq = last.query_index as usize;
    ensure!(
        lr > 0 && (if reversed { fq > 0 } else { lq > 0 }),
        "native chainer terminal predecessor missing"
    );
    let reference_length = reference.read_length as i64;
    let query_length = query.read_length as i64;
    let (overhang_start, starting) = if reversed {
        (
            i64::from(reference.positions[fr])
                .min(query_length - i64::from(query.positions[fq - 1])),
            fr.min(query.tokens.len() - fq - 1),
        )
    } else {
        (
            i64::from(reference.positions[fr]).min(i64::from(query.positions[fq])),
            fr.min(fq),
        )
    };
    let (overhang_end, ending) = if reversed {
        (
            (reference_length - i64::from(reference.positions[lr - 1]))
                .min(i64::from(query.positions[lq])),
            (reference.tokens.len() - lr - 1).min(lq),
        )
    } else {
        (
            (reference_length - i64::from(reference.positions[lr - 1]))
                .min(query_length - i64::from(query.positions[lq - 1])),
            (reference.tokens.len() - lr - 1).min(query.tokens.len() - lq - 1),
        )
    };
    let mut r = fr as u32 - starting as u32;
    let mut q = if reversed {
        (fq + starting) as u32
    } else {
        (fq - starting) as u32
    };
    let advance_query = |q: &mut u32| {
        *q = if reversed {
            q.wrapping_sub(1)
        } else {
            q.wrapping_add(1)
        };
    };
    for _ in 0..starting {
        result.alignment.push((r, q));
        r += 1;
        advance_query(&mut q);
        result.mismatches += 1;
    }
    for pair in chain.windows(2) {
        let current = anchors[pair[0]];
        let next = anchors[pair[1]];
        let rgap = next.reference_index - current.reference_index - 1;
        let qgap = if reversed {
            current.query_index - next.query_index - 1
        } else {
            next.query_index - current.query_index - 1
        };
        ensure!(
            rgap >= 0 && qgap >= 0,
            "native chainer nonmonotone minimizer indices"
        );
        let mismatches = rgap.min(qgap);
        let deletions = rgap - mismatches;
        let insertions = qgap - mismatches;
        result.alignment.push((r, q));
        r += 1;
        advance_query(&mut q);
        result.matches += 1;
        result.mismatches += mismatches;
        result.deletions += deletions;
        result.insertions += insertions;
        for _ in 0..mismatches + deletions {
            result.alignment.push((r, GAP));
            r += 1;
        }
        for _ in 0..mismatches + insertions {
            result.alignment.push((GAP, q));
            advance_query(&mut q);
        }
    }
    result.alignment.push((r, q));
    r += 1;
    advance_query(&mut q);
    result.matches += 1;
    for _ in 0..ending {
        result.alignment.push((r, q));
        r += 1;
        advance_query(&mut q);
        result.mismatches += 1;
    }
    let reference_size = result.matches + result.mismatches + result.deletions;
    let query_size = result.matches + result.mismatches + result.insertions;
    let seeds = reference_size.min(query_size);
    let divergence = if result.matches == seeds {
        0f32
    } else if result.matches == 0 {
        1f32
    } else {
        (1.0 - (f64::from(result.matches) / f64::from(seeds)).powf(1.0 / minimizer_size as f64))
            as f32
    };
    result.reference_read_id = reference.read_id;
    result.query_read_id = query.read_id;
    result.query_reversed = reversed;
    result.chaining_score = score;
    result.identity = 1.0 - divergence;
    result.overhang_start = overhang_start as u32;
    result.overhang_end = overhang_end as u32;
    result.align_length = (last.reference_position - first.reference_position) as u32;
    result.reference_start = first.reference_position as u32;
    result.reference_end = last.reference_position as u32;
    result.query_start = if reversed {
        last.query_position
    } else {
        first.query_position
    } as u32;
    result.query_end = if reversed {
        first.query_position
    } else {
        last.query_position
    } as u32;
    result.query_length = query_length;
    result.reference_length = reference_length;
    result.reference_start_index = fr as u32;
    result.reference_end_index = lr as u32;
    normalize_alignment(&mut result.alignment, reference.tokens, query.tokens);
    Ok(result)
}
