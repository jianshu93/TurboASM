//! Alignment and target-seeded variation-graph consensus over arbitrary u64
//! minimizer tokens. Tokens are never encoded as nucleotides. As in nanoMDBG's
//! pileup graph, donors align to the target, then observed paths form a DAG.
//! Consensus follows supported graph edges and is trimmed to matched target
//! anchors. No raw nucleotide coordinate is created or modified here.

use anyhow::{Result, ensure};
use std::collections::{BTreeMap, HashMap, HashSet};

const MAX_ALIGNMENT_CELLS: usize = 8_000_000;
const MAX_GRAPH_NODES: usize = 262_144;
const NEGATIVE: i32 = i32::MIN / 4;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenAlignment {
    pub columns: Vec<(Option<usize>, Option<usize>)>,
    pub matches: usize,
    pub ref_start: usize,
    pub ref_end: usize,
    pub query_start: usize,
    pub query_end: usize,
}

#[derive(Clone, Copy)]
struct Cell {
    score: i32,
    matches: u32,
    columns: u32,
}
impl Cell {
    fn absent() -> Self {
        Self {
            score: NEGATIVE,
            matches: 0,
            columns: 0,
        }
    }
    fn zero() -> Self {
        Self {
            score: 0,
            matches: 0,
            columns: 0,
        }
    }
    fn extend(self, delta: i32, matched: bool) -> Self {
        if self.score == NEGATIVE {
            return self;
        }
        Self {
            score: self.score + delta,
            matches: self.matches + u32::from(matched),
            columns: self.columns + 1,
        }
    }
    fn better(self, other: Self) -> bool {
        (self.score, self.matches, std::cmp::Reverse(self.columns))
            > (other.score, other.matches, std::cmp::Reverse(other.columns))
    }
}
struct TraceRow {
    start: usize,
    directions: Vec<u8>,
}

/// Seed-diagonal banded overlap alignment with free terminal overhangs. The
/// returned columns span the first through last exact token match; indices
/// refer to the supplied orientation. Callers orient reverse reads explicitly.
pub fn align_tokens(reference: &[u64], query: &[u64], band: usize) -> Option<TokenAlignment> {
    if reference.is_empty() || query.is_empty() {
        return None;
    }
    let band = band.min(reference.len().max(query.len()));
    let width = band.checked_mul(2)?.checked_add(1)?.min(query.len() + 1);
    if (reference.len() + 1).checked_mul(width)? > MAX_ALIGNMENT_CELLS {
        return None;
    }
    let mut positions: HashMap<u64, Vec<usize>> = HashMap::new();
    for (i, &token) in reference.iter().enumerate() {
        let values = positions.entry(token).or_default();
        if values.len() <= 8 {
            values.push(i);
        }
    }
    let mut diagonals: HashMap<isize, usize> = HashMap::new();
    for (j, token) in query.iter().enumerate() {
        if let Some(values) = positions.get(token)
            && values.len() <= 8
        {
            for &i in values {
                *diagonals.entry(i as isize - j as isize).or_default() += 1;
            }
        }
    }
    let mut ranked: Vec<_> = diagonals.into_iter().collect();
    ranked
        .sort_unstable_by(|(a, ca), (b, cb)| cb.cmp(ca).then(a.abs().cmp(&b.abs())).then(a.cmp(b)));
    let mut centers: Vec<_> = ranked
        .into_iter()
        .take(4)
        .map(|(diagonal, _)| diagonal)
        .collect();
    if !centers.contains(&0) {
        centers.push(0);
    }
    let mut best: Option<TokenAlignment> = None;
    for center in centers {
        let Some(alignment) = align_diagonal(reference, query, band, center) else {
            continue;
        };
        let score = alignment_score(&alignment, reference, query);
        let replace = best.as_ref().is_none_or(|old| {
            (
                alignment.matches,
                score,
                std::cmp::Reverse(alignment.ref_start),
                std::cmp::Reverse(alignment.query_start),
            ) > (
                old.matches,
                alignment_score(old, reference, query),
                std::cmp::Reverse(old.ref_start),
                std::cmp::Reverse(old.query_start),
            )
        });
        if replace {
            best = Some(alignment);
        }
    }
    best
}

fn alignment_score(alignment: &TokenAlignment, reference: &[u64], query: &[u64]) -> i64 {
    alignment
        .columns
        .iter()
        .map(|&(r, q)| match (r, q) {
            (Some(r), Some(q)) if reference[r] == query[q] => 3,
            (Some(_), Some(_)) => -3,
            _ => -2,
        })
        .sum()
}

fn align_diagonal(
    reference: &[u64],
    query: &[u64],
    band: usize,
    diagonal: isize,
) -> Option<TokenAlignment> {
    let (m, n) = (reference.len(), query.len());
    let mut traces = Vec::with_capacity(m + 1);
    let mut previous = Vec::new();
    let mut previous_start = 0;
    let mut best: Option<(Cell, usize, usize)> = None;
    for i in 0..=m {
        let center = i as isize - diagonal;
        let lower = (center - band as isize).max(0);
        let upper = (center + band as isize).min(n as isize);
        if lower > upper || upper < 0 || lower > n as isize {
            traces.push(TraceRow {
                start: 0,
                directions: Vec::new(),
            });
            previous.clear();
            continue;
        }
        let start = lower as usize;
        let end = upper as usize;
        let mut row = vec![Cell::absent(); end - start + 1];
        let mut directions = vec![0u8; row.len()];
        let prior = |j: usize| -> Cell {
            j.checked_sub(previous_start)
                .and_then(|p| previous.get(p))
                .copied()
                .unwrap_or_else(Cell::absent)
        };
        for j in start..=end {
            let index = j - start;
            if i == 0 || j == 0 {
                row[index] = Cell::zero();
                continue;
            }
            let matched = reference[i - 1] == query[j - 1];
            let mut value = prior(j - 1).extend(if matched { 3 } else { -3 }, matched);
            let mut direction = 1;
            let deletion = prior(j).extend(-2, false);
            if deletion.better(value) {
                value = deletion;
                direction = 2;
            }
            let insertion = if j > start {
                row[index - 1].extend(-2, false)
            } else {
                Cell::absent()
            };
            if insertion.better(value) {
                value = insertion;
                direction = 3;
            }
            row[index] = value;
            directions[index] = direction;
            if (i == m || j == n)
                && value.score > 0
                && best.is_none_or(|(b, bi, bj)| {
                    value.better(b) || (!b.better(value) && !value.better(b) && (i, j) < (bi, bj))
                })
            {
                best = Some((value, i, j));
            }
        }
        traces.push(TraceRow { start, directions });
        previous = row;
        previous_start = start;
    }
    let (_, mut i, mut j) = best?;
    let mut columns = Vec::new();
    while i > 0 && j > 0 {
        let row = &traces[i];
        let direction = *row.directions.get(j.checked_sub(row.start)?)?;
        match direction {
            1 => {
                columns.push((Some(i - 1), Some(j - 1)));
                i -= 1;
                j -= 1;
            }
            2 => {
                columns.push((Some(i - 1), None));
                i -= 1;
            }
            3 => {
                columns.push((None, Some(j - 1)));
                j -= 1;
            }
            _ => break,
        }
    }
    columns.reverse();
    let exact = |&(r, q): &(Option<usize>, Option<usize>)| match (r, q) {
        (Some(r), Some(q)) => reference[r] == query[q],
        _ => false,
    };
    let first = columns.iter().position(exact)?;
    let last = columns.iter().rposition(exact)?;
    let columns = columns[first..=last].to_vec();
    let matches = columns.iter().filter(|c| exact(c)).count();
    if matches < 3.min(m.min(n)) {
        return None;
    }
    let (ref_start, query_start) = (columns[0].0?, columns[0].1?);
    let (ref_end, query_end) = (columns.last()?.0? + 1, columns.last()?.1? + 1);
    Some(TokenAlignment {
        columns,
        matches,
        ref_start,
        ref_end,
        query_start,
        query_end,
    })
}

#[derive(Clone)]
struct Node {
    token: u64,
    order: (usize, usize),
    seed: Option<usize>,
    support: u32,
    incoming: BTreeMap<usize, u32>,
}
type NodeKey = (usize, usize, u64);

/// Target-aligned minimizer-space POA/variation DAG. All graph edges originate
/// from adjacent tokens in an observed target or donor path. Novel alleles and
/// bridges need two donor observations; target edges remain as conservative
/// fallback. Highest-supported incoming edges define the consensus path, with
/// cumulative support breaking ties, following nanoMDBG's pileup-graph method.
/// The result is trimmed to exact donor-matched target anchors. Raw coordinates
/// are deliberately absent from this interface.
pub fn correct_tokens(backbone: &[u64], donors: &[Vec<u64>], depth: usize) -> Result<Vec<u64>> {
    if backbone.is_empty() || depth < 2 || donors.len() < 2 {
        return Ok(backbone.to_vec());
    }
    if backbone.len() > MAX_GRAPH_NODES / 2 {
        return Ok(backbone.to_vec());
    }
    let mut nodes: Vec<Node> = backbone
        .iter()
        .enumerate()
        .map(|(i, &token)| Node {
            token,
            order: (2 * i + 1, 0),
            seed: Some(i),
            support: 1,
            incoming: BTreeMap::new(),
        })
        .collect();
    let mut lookup: HashMap<NodeKey, usize> = backbone
        .iter()
        .enumerate()
        .map(|(i, &token)| ((2 * i + 1, 0, token), i))
        .collect();
    for (i, node) in nodes.iter_mut().enumerate().skip(1) {
        node.incoming.insert(i - 1, 1);
    }
    let mut observed: HashSet<(u64, u64)> = backbone.windows(2).map(|p| (p[0], p[1])).collect();
    let mut used = 0usize;
    for donor in donors.iter().take(depth.min(64)) {
        let Some(alignment) = align_tokens(backbone, donor, 64) else {
            continue;
        };
        used += 1;
        observed.extend(donor.windows(2).map(|p| (p[0], p[1])));
        let mut previous: Option<usize> = None;
        let mut boundary = alignment.ref_start;
        let mut insertion = 0;
        for &(r, q) in &alignment.columns {
            let order = if let Some(r) = r {
                boundary = r + 1;
                insertion = 0;
                (2 * r + 1, 0)
            } else {
                insertion += 1;
                (2 * boundary, insertion)
            };
            let Some(q) = q else {
                continue;
            };
            let token = donor[q];
            let key = (order.0, order.1, token);
            let id = if let Some(&id) = lookup.get(&key) {
                nodes[id].support = nodes[id].support.saturating_add(1);
                id
            } else {
                if nodes.len() >= MAX_GRAPH_NODES {
                    return Ok(backbone.to_vec());
                }
                let id = nodes.len();
                nodes.push(Node {
                    token,
                    order,
                    seed: None,
                    support: 1,
                    incoming: BTreeMap::new(),
                });
                lookup.insert(key, id);
                id
            };
            if let Some(parent) = previous {
                ensure!(
                    nodes[parent].order < nodes[id].order,
                    "nonmonotone minimizer POA edge"
                );
                let count = nodes[id].incoming.entry(parent).or_default();
                *count = count.saturating_add(1);
            }
            previous = Some(id);
        }
    }
    if used < 2 {
        return Ok(backbone.to_vec());
    }
    let Some(first) = (0..backbone.len()).find(|&i| nodes[i].support >= 2) else {
        return Ok(backbone.to_vec());
    };
    let Some(last) = (0..backbone.len()).rfind(|&i| nodes[i].support >= 2) else {
        return Ok(backbone.to_vec());
    };
    if first >= last {
        return Ok(backbone.to_vec());
    }
    let mut order: Vec<usize> = (0..nodes.len()).collect();
    order.sort_unstable_by_key(|&id| (nodes[id].order, nodes[id].token));
    let mut scores = vec![None::<u64>; nodes.len()];
    let mut parents = vec![None::<usize>; nodes.len()];
    scores[first] = Some(0);
    for id in order {
        if id == first
            || nodes[id].order < nodes[first].order
            || nodes[id].order > nodes[last].order
            || (nodes[id].seed.is_none() && nodes[id].support < 2)
        {
            continue;
        }
        let mut best: Option<(u32, u64, bool, usize)> = None;
        for (&parent, &weight) in &nodes[id].incoming {
            let Some(score) = scores[parent] else {
                continue;
            };
            let seed_edge = match (nodes[parent].seed, nodes[id].seed) {
                (Some(a), Some(b)) => b == a + 1,
                _ => false,
            };
            if weight < 2 && !seed_edge {
                continue;
            }
            let candidate = (weight, score, seed_edge, parent);
            if best.is_none_or(|old| {
                (
                    candidate.0,
                    candidate.1,
                    candidate.2,
                    std::cmp::Reverse((nodes[parent].order, nodes[parent].token)),
                ) > (
                    old.0,
                    old.1,
                    old.2,
                    std::cmp::Reverse((nodes[old.3].order, nodes[old.3].token)),
                )
            }) {
                best = Some(candidate);
            }
        }
        if let Some((weight, score, _, parent)) = best {
            scores[id] = Some(score + u64::from(weight));
            parents[id] = Some(parent);
        }
    }
    if scores[last].is_none() {
        return Ok(backbone.to_vec());
    }
    let mut result = Vec::new();
    let mut current = last;
    loop {
        result.push(nodes[current].token);
        if current == first {
            break;
        }
        current = parents[current].context("broken minimizer POA parent chain")?;
    }
    result.reverse();
    ensure!(
        result.windows(2).all(|p| observed.contains(&(p[0], p[1]))),
        "minimizer consensus introduced an unobserved adjacent token pair"
    );
    Ok(result)
}

use anyhow::Context;
