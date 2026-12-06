//! Global selection among observed anchor orientations for a minimizer path.
//!
//! Greedy local context selection can choose an anchor orientation that cannot
//! join a later interval. This layered dynamic program keeps the best complete
//! prefix for every exact endpoint. It selects only supplied observed edges;
//! it never reverse-complements or invents an edge. Circular paths are solved
//! once per possible first anchor (normally at most two), enforcing closure.

use anyhow::{Result, bail, ensure};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StrandEdge {
    pub start: Vec<u8>,
    pub end: Vec<u8>,
    pub score: i64,
}

#[derive(Clone, Copy)]
struct State {
    score: i128,
    trace: Option<usize>,
    /// Lexicographic order of complete edge-index prefixes at this layer.
    rank: usize,
}

#[derive(Clone, Copy)]
struct Candidate {
    score: i128,
    previous: Option<usize>,
    parent_rank: usize,
    edge: usize,
}

struct Trace {
    previous: Option<usize>,
    edge: usize,
}

struct Solution {
    score: i128,
    edges: Vec<usize>,
}

/// Return one edge index per step, maximizing total score subject to exact
/// adjacent endpoint equality. For circles the final endpoint must equal the
/// first start. Equal-scoring solutions choose the lexicographically earliest
/// edge-index vector, preserving stable input preference across the whole path.
///
/// An empty path has an empty solution. A nonempty path with an empty layer or
/// no compatible complete chain returns an error. Scores accumulate in i128 so
/// long paths cannot overflow an i64 score sum. Runtime is polynomial in the
/// number of supplied edges/states; complete path combinations are not enumerated.
pub fn choose_consistent_edges(steps: &[Vec<StrandEdge>], circular: bool) -> Result<Vec<usize>> {
    if steps.is_empty() {
        return Ok(Vec::new());
    }
    for (position, edges) in steps.iter().enumerate() {
        ensure!(
            !edges.is_empty(),
            "strand path step {position} has no observed edges"
        );
    }
    let solution = if circular {
        let starts: BTreeSet<&[u8]> = steps[0].iter().map(|edge| edge.start.as_slice()).collect();
        let mut best: Option<Solution> = None;
        for start in starts {
            if let Some(candidate) = solve(steps, Some(start)) {
                let replace = best.as_ref().is_none_or(|current| {
                    candidate.score > current.score
                        || (candidate.score == current.score && candidate.edges < current.edges)
                });
                if replace {
                    best = Some(candidate);
                }
            }
        }
        best
    } else {
        solve(steps, None)
    };
    match solution {
        Some(solution) => Ok(solution.edges),
        None => bail!(
            "no globally consistent observed anchor-strand path{}",
            if circular {
                " with circular closure"
            } else {
                ""
            }
        ),
    }
}

/// A maximal observed edge run. Bounds are half-open step coordinates; a
/// circular suffix/prefix merge can have end > the number of original steps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConsistentRun {
    pub start: usize,
    pub end: usize,
    pub choices: Vec<usize>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceStrandPlan {
    pub runs: Vec<ConsistentRun>,
    pub circular: bool,
}

/// Preserve every representable observed edge exactly once, cutting only when
/// no strand-state continuation is available. Empty layers are omitted. A
/// circle is retained only with an observed globally closed assignment; its
/// compatible suffix/prefix runs are merged across the coordinate origin.
pub fn choose_consistent_runs(
    steps: &[Vec<StrandEdge>],
    circular: bool,
) -> Result<SourceStrandPlan> {
    if steps.is_empty() {
        return Ok(SourceStrandPlan {
            runs: Vec::new(),
            circular: false,
        });
    }
    if let Ok(choices) = choose_consistent_edges(steps, circular) {
        return Ok(SourceStrandPlan {
            runs: vec![ConsistentRun {
                start: 0,
                end: steps.len(),
                choices,
            }],
            circular,
        });
    }
    let mut ranges = Vec::new();
    let mut start = None;
    let mut reachable: BTreeSet<&[u8]> = BTreeSet::new();
    for (position, edges) in steps.iter().enumerate() {
        if edges.is_empty() {
            if let Some(begin) = start.take() {
                ranges.push((begin, position));
            }
            reachable.clear();
            continue;
        }
        let next: BTreeSet<_> = edges
            .iter()
            .filter(|edge| start.is_none() || reachable.contains(edge.start.as_slice()))
            .map(|edge| edge.end.as_slice())
            .collect();
        if next.is_empty() {
            if let Some(begin) = start {
                ranges.push((begin, position));
            }
            start = Some(position);
            reachable = edges.iter().map(|edge| edge.end.as_slice()).collect();
        } else {
            if start.is_none() {
                start = Some(position);
            }
            reachable = next;
        }
    }
    if let Some(begin) = start {
        ranges.push((begin, steps.len()));
    }
    let mut runs: Vec<_> = ranges
        .into_iter()
        .map(|(start, end)| {
            Ok(ConsistentRun {
                start,
                end,
                choices: choose_consistent_edges(&steps[start..end], false)?,
            })
        })
        .collect::<Result<_>>()?;
    if circular && runs.len() > 1 && runs[0].start == 0 && runs.last().unwrap().end == steps.len() {
        let first = &runs[0];
        let last = runs.last().unwrap();
        let joined: Vec<_> = steps[last.start..]
            .iter()
            .chain(steps[..first.end].iter())
            .cloned()
            .collect();
        if let Ok(choices) = choose_consistent_edges(&joined, false) {
            let merged = ConsistentRun {
                start: last.start,
                end: steps.len() + first.end,
                choices,
            };
            runs.pop();
            runs.remove(0);
            runs.push(merged);
            runs.sort_unstable_by_key(|run| run.start);
        }
    }
    // This is a partition of observations, not alternate speculative spellings.
    let mut covered = vec![false; steps.len()];
    for run in &runs {
        ensure!(
            run.end - run.start == run.choices.len(),
            "source-run traceback length mismatch"
        );
        for offset in 0..run.choices.len() {
            let position = (run.start + offset) % steps.len();
            ensure!(!covered[position], "source-run interval emitted twice");
            covered[position] = true;
        }
    }
    ensure!(
        steps
            .iter()
            .zip(covered)
            .all(|(edges, covered)| covered != edges.is_empty()),
        "source-run partition lost an observed interval"
    );
    Ok(SourceStrandPlan {
        runs,
        circular: false,
    })
}

fn solve(steps: &[Vec<StrandEdge>], fixed_start: Option<&[u8]>) -> Option<Solution> {
    let initial = State {
        score: 0,
        trace: None,
        rank: 0,
    };
    let mut states: BTreeMap<&[u8], State> = BTreeMap::new();
    if let Some(start) = fixed_start {
        states.insert(start, initial);
    } else {
        for edge in &steps[0] {
            states.insert(&edge.start, initial);
        }
    }
    let mut traces: Vec<Trace> = Vec::new();
    for edges in steps {
        let mut next: BTreeMap<&[u8], Candidate> = BTreeMap::new();
        for (index, edge) in edges.iter().enumerate() {
            let Some(parent) = states.get(edge.start.as_slice()) else {
                continue;
            };
            let candidate = Candidate {
                score: parent.score + i128::from(edge.score),
                previous: parent.trace,
                parent_rank: parent.rank,
                edge: index,
            };
            next.entry(&edge.end)
                .and_modify(|current| {
                    if candidate.score > current.score
                        || (candidate.score == current.score
                            && (candidate.parent_rank, candidate.edge)
                                < (current.parent_rank, current.edge))
                    {
                        *current = candidate;
                    }
                })
                .or_insert(candidate);
        }
        if next.is_empty() {
            return None;
        }
        let next: Vec<_> = next.into_iter().collect();
        let mut prefix_order: Vec<usize> = (0..next.len()).collect();
        prefix_order.sort_unstable_by_key(|&i| (next[i].1.parent_rank, next[i].1.edge));
        let mut ranks = vec![0usize; next.len()];
        for (rank, index) in prefix_order.into_iter().enumerate() {
            ranks[index] = rank;
        }
        states.clear();
        for (index, (end, candidate)) in next.into_iter().enumerate() {
            let trace = traces.len();
            traces.push(Trace {
                previous: candidate.previous,
                edge: candidate.edge,
            });
            states.insert(
                end,
                State {
                    score: candidate.score,
                    trace: Some(trace),
                    rank: ranks[index],
                },
            );
        }
    }
    let final_state = if let Some(start) = fixed_start {
        *states.get(start)?
    } else {
        *states
            .values()
            .min_by(|a, b| b.score.cmp(&a.score).then_with(|| a.rank.cmp(&b.rank)))?
    };
    let mut edges = Vec::with_capacity(steps.len());
    let mut trace = final_state.trace;
    while let Some(index) = trace {
        edges.push(traces[index].edge);
        trace = traces[index].previous;
    }
    edges.reverse();
    debug_assert_eq!(edges.len(), steps.len());
    Some(Solution {
        score: final_state.score,
        edges,
    })
}
