//! Reload TurboASM's overlap PAF with numeric source-read identity checks.
//!
//! `qi:i` / `ti:i` distinguish duplicate FASTX record names. Names, lengths,
//! coordinates, and CIGAR consumption must still match the current read list.
//! Reuse therefore requires exactly the same admitted read order and filtering.
//! The PAF writer does not emit NM: edit distance is reconstructed as alignment
//! columns minus matches and should only be used as overlap evidence.

use crate::overlap::Overlap;
use crate::store::ReadStore;
use anyhow::{Context, Result, bail, ensure};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub fn read_overlaps(path: &Path, reads: &[(String, Vec<u8>)]) -> Result<Vec<Overlap>> {
    read_overlap_lines(path, |line| parse_overlap(line, reads))
}

/// Validate PAF against names and lengths in the packed read store, without
/// decoding or retaining raw nucleotide sequences.
pub fn read_overlaps_from_store(path: &Path, reads: &ReadStore) -> Result<Vec<Overlap>> {
    read_overlap_lines(path, |line| {
        parse_overlap_with_metadata(line, reads.len(), |id| reads.metadata(id))
    })
}

fn read_overlap_lines(
    path: &Path,
    mut parse: impl FnMut(&str) -> Result<Overlap>,
) -> Result<Vec<Overlap>> {
    let file =
        File::open(path).with_context(|| format!("opening overlap PAF {}", path.display()))?;
    let mut overlaps = Vec::new();
    for (line_number, line) in BufReader::new(file).lines().enumerate() {
        let line_number = line_number + 1;
        let line = line.with_context(|| {
            format!("reading overlap PAF {} line {line_number}", path.display())
        })?;
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let overlap = parse(&line)
            .with_context(|| format!("overlap PAF {} line {line_number}", path.display()))?;
        overlaps.push(overlap);
    }
    Ok(overlaps)
}

fn integer(text: &str, description: &str) -> Result<usize> {
    text.parse::<usize>()
        .with_context(|| format!("invalid {description}: {text:?}"))
}

fn parse_overlap(line: &str, reads: &[(String, Vec<u8>)]) -> Result<Overlap> {
    parse_overlap_with_metadata(line, reads.len(), |id| {
        let record = reads.get(id).context("source read ID is out of bounds")?;
        Ok((record.0.clone(), record.1.len()))
    })
}

fn parse_overlap_with_metadata(
    line: &str,
    read_count: usize,
    mut metadata: impl FnMut(usize) -> Result<(String, usize)>,
) -> Result<Overlap> {
    let fields: Vec<&str> = line.split('\t').collect();
    ensure!(
        fields.len() >= 12,
        "expected at least 12 tab-separated PAF fields"
    );
    let (mut query_id, mut target_id, mut cigar) = (None, None, None);
    for tag in &fields[12..] {
        if let Some(value) = tag.strip_prefix("qi:i:") {
            ensure!(query_id.is_none(), "duplicate qi:i query-ID tag");
            query_id = Some(integer(value, "qi:i query ID")?);
        } else if let Some(value) = tag.strip_prefix("ti:i:") {
            ensure!(target_id.is_none(), "duplicate ti:i target-ID tag");
            target_id = Some(integer(value, "ti:i target ID")?);
        } else if let Some(value) = tag.strip_prefix("cg:Z:") {
            ensure!(cigar.is_none(), "duplicate cg:Z CIGAR tag");
            cigar = Some(value);
        }
    }
    let query_id = query_id.context("missing qi:i tag; use TurboASM's read_overlaps.paf")?;
    let target_id = target_id.context("missing ti:i tag; use TurboASM's read_overlaps.paf")?;
    let cigar = cigar.context("missing cg:Z CIGAR tag")?;
    ensure!(
        query_id < read_count,
        "query ID {query_id} is outside {read_count} admitted reads"
    );
    ensure!(
        target_id < read_count,
        "target ID {target_id} is outside {read_count} admitted reads"
    );
    let query =
        metadata(query_id).with_context(|| format!("query source read {query_id} metadata"))?;
    let target =
        metadata(target_id).with_context(|| format!("target source read {target_id} metadata"))?;
    ensure!(
        query_id != target_id,
        "self overlap for source read {query_id}"
    );
    ensure!(
        fields[0] == query.0,
        "query name {:?} does not match read {query_id} ({:?})",
        fields[0],
        query.0
    );
    ensure!(
        fields[5] == target.0,
        "target name {:?} does not match read {target_id} ({:?})",
        fields[5],
        target.0
    );
    let query_len = integer(fields[1], "query length")?;
    let target_len = integer(fields[6], "target length")?;
    ensure!(
        query_len == query.1,
        "query length {query_len} differs from source read {query_id} length {}",
        query.1
    );
    ensure!(
        target_len == target.1,
        "target length {target_len} differs from source read {target_id} length {}",
        target.1
    );
    let query_start = integer(fields[2], "query start")?;
    let query_end = integer(fields[3], "query end")?;
    let target_start = integer(fields[7], "target start")?;
    let target_end = integer(fields[8], "target end")?;
    ensure!(
        query_start < query_end && query_end <= query_len,
        "query interval [{query_start},{query_end}) must be nonempty and within length {query_len}"
    );
    ensure!(
        target_start < target_end && target_end <= target_len,
        "target interval [{target_start},{target_end}) must be nonempty and within length {target_len}"
    );
    let reverse = match fields[4] {
        "+" => false,
        "-" => true,
        strand => bail!("invalid strand {strand:?}; expected + or -"),
    };
    let matches = integer(fields[9], "match count")?;
    let block_len = integer(fields[10], "alignment block length")?;
    ensure!(
        block_len > 0 && matches <= block_len,
        "require match count <= nonzero block length (matches={matches}, block={block_len})"
    );
    let mapq = integer(fields[11], "mapping quality")?;
    ensure!(mapq <= 255, "PAF mapping quality must be between 0 and 255");
    let (query_consumed, target_consumed) = cigar_consumption(cigar)?;
    ensure!(
        query_consumed == query_end - query_start,
        "CIGAR consumes {query_consumed} query bases but interval spans {}",
        query_end - query_start
    );
    ensure!(
        target_consumed == target_end - target_start,
        "CIGAR consumes {target_consumed} target bases but interval spans {}",
        target_end - target_start
    );
    let edit_distance = u32::try_from(block_len - matches)
        .context("approximate edit distance exceeds 32-bit overlap capacity")?;
    Ok(Overlap {
        query_id,
        target_id,
        query_start,
        query_end,
        target_start,
        target_end,
        reverse,
        identity: matches as f64 / block_len as f64,
        matches,
        block_len,
        edit_distance,
        cigar: cigar.to_owned(),
    })
}

/// Count aligned consumption, excluding soft/hard clips outside PAF intervals.
/// Integer overflow, missing lengths, zero-length operations, and unknown
/// operations are rejected rather than silently accepting damaged evidence.
fn cigar_consumption(cigar: &str) -> Result<(usize, usize)> {
    ensure!(
        !cigar.is_empty() && cigar != "*",
        "CIGAR must describe an alignment"
    );
    let (mut query, mut target, mut length, mut digits) = (0usize, 0usize, 0usize, false);
    for symbol in cigar.bytes() {
        if symbol.is_ascii_digit() {
            length = length
                .checked_mul(10)
                .and_then(|n| n.checked_add((symbol - b'0') as usize))
                .context("CIGAR operation length overflows")?;
            digits = true;
            continue;
        }
        ensure!(
            digits && length > 0,
            "CIGAR operation must have a positive length"
        );
        let (consume_query, consume_target) = match symbol {
            b'M' | b'=' | b'X' => (true, true),
            b'I' => (true, false),
            b'D' | b'N' => (false, true),
            b'S' | b'H' | b'P' => (false, false),
            _ => bail!("unknown CIGAR operation {:?}", char::from(symbol)),
        };
        if consume_query {
            query = query
                .checked_add(length)
                .context("CIGAR query consumption overflows")?;
        }
        if consume_target {
            target = target
                .checked_add(length)
                .context("CIGAR target consumption overflows")?;
        }
        length = 0;
        digits = false;
    }
    ensure!(!digits, "CIGAR ends with a length without an operation");
    ensure!(
        query > 0 && target > 0,
        "CIGAR must consume query and target bases"
    );
    Ok((query, target))
}
