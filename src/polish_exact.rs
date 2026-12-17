//! Static band retaining every optimal path for the fixed polishing scores.
//!
//! Both callers request a full-matrix equivalent alignment; the guarded band
//! below preserves that exact result rather than accepting heuristic bands.
//! A successful narrow traceback supplies a *legal* complete alignment score
//! S. Including both N sentinels, no alignment can score above 3*(query_len+2).
//! Each mismatch/insertion/deletion loses at least four points from that upper
//! bound. Thus every alignment scoring at least S has at most floor((upper-S)/4)
//! edits. At graph node v, minipoa's head is a real source-to-v path length.
//! If the range of all such lengths is G, every cell of any >=S alignment lies
//! within edits+G of that head. A static band of that width retains all optimal
//! paths and their ties. The two-cell margin below also covers sentinel/rounding
//! boundaries; minipoa rounds bands outward to its SIMD width.
use crate::poa::{AlignedBase, Params, graph::Graph};

fn profile_supported(p: &Params) -> bool {
    p.gap_open == 0
        && p.gap_ext == -4
        && !p.adaptive
        && p.alphabet == b"ACGTN"
        && p.matrix.len() == 25
        && (0..5).all(|a| (0..5).all(|b| p.matrix[a * 5 + b] == if a == b { 3 } else { -5 }))
}

/// Validate the complete topological DAG and bound all possible source path
/// lengths, not merely the chosen reference path or the final length spread.
fn prefix_spread(graph: &Graph) -> Option<usize> {
    let n = graph.nodes.len();
    if n < 3
        || graph.rank.len() != n
        || graph.rank[0] != 0
        || graph.rank[n - 1] != 1
        || !graph.nodes[0].incoming.is_empty()
        || !graph.nodes[1].outgoing.is_empty()
    {
        return None;
    }
    let mut low = vec![usize::MAX; n];
    let mut high = vec![0usize; n];
    low[0] = 0;
    let mut spread = 0;
    for (rank, &id) in graph.rank.iter().enumerate() {
        let node = graph.nodes.get(id)?;
        if node.id != id
            || node.rank != rank
            || node.incoming.len() != node.in_weights.len()
            || node.outgoing.len() != node.out_weights.len()
        {
            return None;
        }
        for &next in &node.outgoing {
            let child = graph.nodes.get(next)?;
            if child.rank <= rank || !child.incoming.contains(&id) {
                return None;
            }
        }
        if id == 0 {
            continue;
        }
        if node.incoming.is_empty() || (id != 1 && node.outgoing.is_empty()) {
            return None;
        }
        for &previous in &node.incoming {
            let parent = graph.nodes.get(previous)?;
            if parent.rank >= rank || low[previous] == usize::MAX || !parent.outgoing.contains(&id)
            {
                return None;
            }
            low[id] = low[id].min(low[previous].checked_add(1)?);
            high[id] = high[id].max(high[previous].checked_add(1)?);
        }
        spread = spread.max(high[id].checked_sub(low[id])?);
    }
    Some(spread)
}

/// The traceback omits deletions. Reconstruct a legal path between successive
/// emitted anchors using shortest DAG distances. Disjoint rank intervals keep
/// the total work linear in the graph. An uncertain/missing anchor falls back.
fn legal_score(p: &Params, graph: &Graph, query: &[u8], path: &[AlignedBase]) -> Option<i64> {
    let start = path.first()?;
    if start.node != Some(0)
        || start.aligned.is_some()
        || path.len() != query.len().checked_add(1)?
    {
        return None;
    }
    let mut distances = vec![usize::MAX; graph.nodes.len()];
    let mut previous = 0;
    let mut score = 6i64; // source and final N/N sentinel matches
    let mut connect = |from: usize, to: usize| -> Option<usize> {
        let first = graph.nodes.get(from)?.rank;
        let last = graph.nodes.get(to)?.rank;
        if first >= last {
            return None;
        }
        distances[from] = 0;
        for &id in &graph.rank[first + 1..=last] {
            distances[id] = usize::MAX;
            for &parent in &graph.nodes[id].incoming {
                if graph.nodes[parent].rank >= first && distances[parent] != usize::MAX {
                    distances[id] = distances[id].min(distances[parent].checked_add(1)?);
                }
            }
        }
        if distances[to] == usize::MAX {
            None
        } else {
            distances[to].checked_sub(1)
        }
    };
    for (&base, item) in query.iter().zip(&path[1..]) {
        if item.base != p.encode(base) {
            return None;
        }
        if let Some(id) = item.aligned.or(item.node) {
            if id < 2 {
                return None;
            }
            let deleted = i64::try_from(connect(previous, id)?).ok()?;
            score = score
                .checked_sub(deleted.checked_mul(4)?)?
                .checked_add(i64::from(p.score(graph.nodes[id].base, item.base)))?;
            previous = id;
        } else {
            score = score.checked_sub(4)?;
        }
    }
    score.checked_sub(i64::try_from(connect(previous, 1)?).ok()?.checked_mul(4)?)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn poa(
    params: &Params,
    graph: &Graph,
    begin: usize,
    end: usize,
    query: &[u8],
    adaptive: bool,
    full_band: usize,
) -> crate::poa::Result<Vec<AlignedBase>> {
    let full = || {
        crate::poa::align::poa_native_linear(params, graph, begin, end, query, adaptive, full_band)
    };
    // The certificate preserves the native-policy full-matrix result. Both polishing
    // callers request query.len()+nodes.len(); keep arbitrary narrower public
    // requests on the original path instead of changing their semantics.
    let Some(full_matrix_band) = query.len().checked_add(graph.nodes.len()) else {
        return full();
    };
    if full_band < full_matrix_band {
        return full();
    }
    if begin != 0 || end != 1 || adaptive || !profile_supported(params) {
        return full();
    }
    let Some(spread) = prefix_spread(graph) else {
        return full();
    };
    let mut banded = params.clone();
    banded.f = usize::MAX; // no query-length-dependent increment
    let initial = 24usize;
    let candidate = match crate::poa::align::poa_native_linear(
        &banded, graph, begin, end, query, false, initial,
    ) {
        Ok(path) => path,
        Err(_) => return full(),
    };
    let Some(score) = legal_score(params, graph, query, &candidate) else {
        return full();
    };
    let Some(upper) = query
        .len()
        .checked_add(2)
        .and_then(|n| i64::try_from(n).ok())
        .and_then(|n| n.checked_mul(3))
    else {
        return full();
    };
    let Some(loss) = upper
        .checked_sub(score)
        .and_then(|n| usize::try_from(n).ok())
    else {
        return full();
    };
    let Some(required) = (loss / 4)
        .checked_add(spread)
        .and_then(|n| n.checked_add(2))
    else {
        return full();
    };
    if required <= initial {
        return Ok(candidate);
    }
    if required >= full_matrix_band / 2 {
        return full();
    }
    crate::poa::align::poa_native_linear(&banded, graph, begin, end, query, false, required)
        .or_else(|_| full())
}
