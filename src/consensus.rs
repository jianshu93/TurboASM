//! Bounded, base-space partial-order consensus through the local minipoa-derived engine.
//!
//! This is a consensus engine, not a read mapper. Every supporting fragment must
//! already be in the backbone's orientation and span the same anchor-to-anchor
//! interval. Passing complete reads for a short window would create spurious
//! terminal insertions. The caller obtains these intervals from mdBG minimizer
//! coordinates, and handles unsupported intervals separately.
//!
//! The assembler requires Rust 1.99 and edition 2024. Optional `poa-scalar-dp`
//! and `poa-avx512` features select the local engine's DP backend; its default
//! backend uses AVX2 or NEON where available and otherwise falls back to scalar DP.
//! We deliberately disable internal threading: independent fragment groups are
//! parallelized by the assembler's Rayon pool, so no nested pools are created.

use crate::poa::{Params, Sequence, align_sequences};

/// A single global alignment is restricted to a small, anchored interval.
pub const MAX_FRAGMENT_BASES: usize = 8_192;
/// Retaining all coverage would waste work on very abundant metagenome members.
pub const MAX_SUPPORT_READS: usize = 64;

/// Verify complete anchor-to-anchor homology before admitting ONT POA support.
///
/// Equal endpoint minimizers alone do not establish that the intervening DNA
/// represents the same repeat copy. This check requires an end-to-end alignment,
/// counts nucleotide matches/columns including indels, and rejects length ratios
/// that cannot possibly attain the requested identity. The bounded SIMD global
/// alignment cannot rescue a candidate through local clipping. HiFi callers do
/// not enable this policy unless requested explicitly.
pub(crate) fn supports_same_interval(backbone: &[u8], candidate: &[u8], min_identity: f64) -> bool {
    if backbone.is_empty()
        || candidate.is_empty()
        || backbone.len().max(candidate.len()) > MAX_FRAGMENT_BASES
        || !min_identity.is_finite()
        || !(0.0..=1.0).contains(&min_identity)
        || min_identity == 0.0
    {
        return false;
    }
    let longest = backbone.len().max(candidate.len());
    let shortest = backbone.len().min(candidate.len());
    if shortest as f64 / (longest as f64) + 1e-12 < min_identity {
        return false;
    }
    if backbone == candidate
        && backbone
            .iter()
            .all(|b| matches!(b, b'A' | b'C' | b'G' | b'T'))
    {
        return true;
    }
    let query = crate::mapper::api::encode_nt4(candidate);
    let target = crate::mapper::api::encode_nt4(backbone);
    let band = (((1.0 - min_identity) / min_identity * longest as f64).ceil() as usize + 4)
        .min(MAX_FRAGMENT_BASES);
    let alignment = crate::mapper::api::dp_global(
        &query,
        &target,
        &crate::mapper::api::DpScoring::default(),
        band as i32,
    );
    if alignment.query_start != 0
        || alignment.target_start != 0
        || alignment.query_end != candidate.len()
        || alignment.target_end != backbone.len()
    {
        return false;
    }
    let mut q = 0usize;
    let mut t = 0usize;
    let mut matches = 0usize;
    let mut columns = 0usize;
    let mut length = 0usize;
    for operation in alignment.cigar.bytes() {
        if operation.is_ascii_digit() {
            let Some(next) = length
                .checked_mul(10)
                .and_then(|n| n.checked_add((operation - b'0') as usize))
            else {
                return false;
            };
            length = next;
            continue;
        }
        if length == 0 {
            return false;
        }
        match operation {
            b'M' | b'=' | b'X' => {
                if q + length > candidate.len() || t + length > backbone.len() {
                    return false;
                }
                for i in 0..length {
                    let a = candidate[q + i].to_ascii_uppercase();
                    let b = backbone[t + i].to_ascii_uppercase();
                    matches += usize::from(a == b && matches!(a, b'A' | b'C' | b'G' | b'T'));
                }
                q += length;
                t += length;
            }
            b'I' => {
                q += length;
                if q > candidate.len() {
                    return false;
                }
            }
            b'D' => {
                t += length;
                if t > backbone.len() {
                    return false;
                }
            }
            _ => return false,
        }
        columns += length;
        length = 0;
    }
    length == 0
        && q == candidate.len()
        && t == backbone.len()
        && columns > 0
        && matches as f64 / (columns as f64) + 1e-12 >= min_identity
}

/// Correct an anchor-to-anchor backbone interval with read-supported POA.
///
/// The backbone is inserted as one observation, followed by at most `max_reads`
/// nonempty supporting fragments, capped at [`MAX_SUPPORT_READS`]. Input order
/// controls reproducible downsampling; callers should supply stable read order.
/// The backbone remains unchanged (apart from ASCII case) when support is empty
/// or `max_reads == 0`. Empty supporting reads are ignored, since they represent
/// absence of coverage rather than evidence for deleting the interval.
///
/// All admitted sequences must be DNA (`ACGTN`, in either case), and at most
/// [`MAX_FRAGMENT_BASES`] bases. Excessive POA graph expansion is an error rather
/// than permitting unbounded alignment of an unrelated sequence collection.
pub fn consensus(backbone: &[u8], reads: &[Vec<u8>], max_reads: usize) -> Result<Vec<u8>, String> {
    if backbone.is_empty() {
        return Err("consensus requires a nonempty anchored backbone".into());
    }
    let backbone = normalized(backbone, "backbone")?;
    let admitted: Vec<_> = reads
        .iter()
        .filter(|read| !read.is_empty())
        .take(max_reads.min(MAX_SUPPORT_READS))
        .collect();
    if admitted.is_empty() {
        return Ok(backbone);
    }

    let params = Params {
        threads: 1,
        seeding: false,
        progressive: false,
        adaptive: true,
        ..Params::default()
    };
    let initial = [Sequence {
        name: "backbone".into(),
        seq: backbone.clone(),
        ..Sequence::default()
    }];
    let mut graph = align_sequences(&params, &initial)
        .map_err(|error| format!("minipoa backbone initialization: {error}"))?;
    // Bound graph divergence before each subsequent alignment. A high-quality,
    // coextensive fragment set normally creates far fewer than this many nodes.
    let max_nodes = backbone.len().saturating_mul(2).saturating_add(1_024);
    for (index, read) in admitted.into_iter().enumerate() {
        let read = normalized(read, &format!("supporting fragment {}", index + 1))?;
        let path = crate::poa::align::align(&params, &graph, &read)
            .map_err(|error| format!("minipoa supporting fragment {}: {error}", index + 1))?;
        graph
            .add_path(index + 1, &path)
            .map_err(|error| format!("minipoa graph insertion: {error}"))?;
        graph
            .toposort(false)
            .map_err(|error| format!("minipoa graph ordering: {error}"))?;
        if graph.nodes.len() > max_nodes {
            return Err(format!(
                "POA graph exceeded {max_nodes} nodes; supporting fragments must be homologous and coextensive"
            ));
        }
    }
    let sequence = graph.consensus(&params).0;
    if sequence.is_empty() {
        return Err("minipoa produced an empty consensus for a covered interval".into());
    }
    Ok(sequence)
}

fn normalized(sequence: &[u8], description: &str) -> Result<Vec<u8>, String> {
    if sequence.len() > MAX_FRAGMENT_BASES {
        return Err(format!(
            "{description} has {} bases, exceeding the {MAX_FRAGMENT_BASES}-base POA interval limit",
            sequence.len()
        ));
    }
    sequence
        .iter()
        .enumerate()
        .map(|(position, base)| {
            let base = base.to_ascii_uppercase();
            if matches!(base, b'A' | b'C' | b'G' | b'T' | b'N') {
                Ok(base)
            } else {
                Err(format!(
                    "{description} contains non-ACGTN byte at position {position}"
                ))
            }
        })
        .collect()
}
