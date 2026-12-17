//! Native Edlib donor alignment with bounded Myers traceback.
use anyhow::{Context, Result, ensure};
use std::ops::Range;

fn reserve<T>(v: &mut Vec<T>, n: usize, what: &str) -> Result<()> {
    v.try_reserve_exact(n)
        .with_context(|| format!("allocating {what}"))
}

fn encode(sequence: &[u8], ambiguity: u8) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    reserve(&mut v, sequence.len(), "edit input")?;
    v.extend(sequence.iter().map(|&b| match b {
        b'A' | b'a' => 0,
        b'C' | b'c' => 1,
        b'G' | b'g' => 2,
        b'T' | b't' => 3,
        _ => ambiguity,
    }));
    Ok(v)
}

fn push(cigar: &mut Vec<(usize, u8)>, n: usize, op: u8) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    if let Some(last) = cigar.last_mut() {
        if last.1 == op {
            last.0 = last.0.checked_add(n).context("edit CIGAR overflow")?;
            return Ok(());
        }
    }
    if cigar.len() == cigar.capacity() {
        cigar.try_reserve(1).context("allocating edit CIGAR")?;
    }
    cigar.push((n, op));
    Ok(())
}

fn check_dimensions(q: usize, t: usize) -> Result<()> {
    ensure!(
        q.checked_add(t)
            .and_then(|n| n.checked_add(64))
            .is_some_and(|n| n < i32::MAX as usize),
        "edit-alignment inputs exceed supported score dimensions"
    );
    Ok(())
}

pub(super) fn align(qraw: &[u8], traw: &[u8]) -> Result<Vec<(usize, u8)>> {
    if qraw == traw {
        return Ok(vec![(qraw.len(), b'M')]);
    }
    if qraw.is_empty() {
        return Ok(vec![(traw.len(), b'D')]);
    }
    if traw.is_empty() {
        return Ok(vec![(qraw.len(), b'I')]);
    }
    check_dimensions(qraw.len(), traw.len())?;
    // Source DNA is normalized to A/C/G/T/N. Native Edlib uses literal
    // equality, including N/N; mapper substitution penalties do not apply.
    let q = encode(qraw, 4)?;
    let t = encode(traw, 4)?;
    let distance = rust_edlib::distance(&q, &t).context("global edit distance")?;
    let mut cigar = Vec::new();
    native_cigar(&q, &t, distance, &mut cigar)?;
    Ok(cigar)
}

// The native 1 MiB switch is part of its observable tie policy: a different
// Hirschberg division can place equally optimal gaps at different bases.
fn native_trace_fits(query: usize, target: usize) -> bool {
    query
        .div_ceil(64)
        .checked_mul(20)
        .and_then(|n| n.checked_add(8))
        .and_then(|n| n.checked_mul(target))
        .is_some_and(|n| n < 1024 * 1024)
}

fn native_cigar(
    query: &[u8],
    target: &[u8],
    exact: usize,
    cigar: &mut Vec<(usize, u8)>,
) -> Result<()> {
    if query.is_empty() {
        return push(cigar, target.len(), b'D');
    }
    if target.is_empty() {
        return push(cigar, query.len(), b'I');
    }
    if exact == 0 {
        return push(cigar, query.len(), b'M');
    }
    if target.len() == 1 || native_trace_fits(query.len(), target.len()) {
        for (length, op) in checkpoint_cigar(query, target, exact)? {
            push(cigar, length, op)?;
        }
        return Ok(());
    }
    let middle = target.len() / 2;
    // Split columns are dropped before either recursive child is entered.
    let (row, left_score) = native_split(query, target, exact, middle)?;
    native_cigar(&query[..row], &target[..middle], left_score, cigar)?;
    native_cigar(&query[row..], &target[middle..], exact - left_score, cigar)
}

fn split_column(
    query: &[u8],
    target: &[u8],
    exact: usize,
    columns: usize,
    reverse: bool,
) -> Result<(usize, usize, Vec<Block>)> {
    let profile = Profile::oriented(query, reverse)?;
    let mut blocks = Vec::new();
    reserve(&mut blocks, profile.count, "edit split column")?;
    blocks.extend((0..profile.count).map(|b| Block {
        p: u64::MAX,
        m: 0,
        score: ((b + 1) * 64) as i32,
    }));
    let mut first = 0;
    let initial =
        exact.min(((exact as i64 + query.len() as i64 - target.len() as i64) / 2) as usize);
    let mut end = profile.count.min((initial + 1).div_ceil(64));
    for column in 0..columns {
        let symbol = target[if reverse {
            target.len() - 1 - column
        } else {
            column
        }];
        step(
            &mut blocks,
            &mut first,
            &mut end,
            profile.row(symbol),
            column,
            query.len(),
            target.len(),
            exact,
        )?;
    }
    Ok((first, end, blocks))
}

fn native_split(
    query: &[u8],
    target: &[u8],
    exact: usize,
    middle: usize,
) -> Result<(usize, usize)> {
    let (lf, le, left) = split_column(query, target, exact, middle, false)?;
    let (rf, re, right) = split_column(query, target, exact, target.len() - middle, true)?;
    // Edlib tests interior rows in increasing order, then the top and bottom
    // boundary. Preserve that order without constructing a full score matrix.
    for row in (1..query.len()).chain([0, query.len()]) {
        if let (Some(a), Some(b)) = (
            band_score_at(&left[lf..le], lf, row, middle),
            band_score_at(&right[rf..re], rf, query.len() - row, target.len() - middle),
        ) {
            if a >= 0 && b >= 0 && a as usize + b as usize == exact {
                return Ok((row, a as usize));
            }
        }
    }
    anyhow::bail!("native edit split has no optimal crossing")
}

#[derive(Clone, Copy)]
struct Block {
    p: u64,
    m: u64,
    score: i32,
}

impl Block {
    #[inline]
    fn advance(&mut self, mut eq: u64, incoming: i32) -> i32 {
        let negative = u64::from(incoming < 0);
        let xv = eq | self.m;
        eq |= negative;
        let xh = ((eq & self.p).wrapping_add(self.p) ^ self.p) | eq;
        let mut ph = self.m | !(xh | self.p);
        let mut mh = self.p & xh;
        let outgoing = (ph >> 63) as i32 - (mh >> 63) as i32;
        ph = (ph << 1) | u64::from(incoming > 0);
        mh = (mh << 1) | negative;
        self.p = mh | !(xv | ph);
        self.m = ph & xv;
        self.score += outgoing;
        outgoing
    }
    #[inline]
    fn score_at(self, bit: usize) -> i32 {
        let below = if bit == 63 { 0 } else { u64::MAX << (bit + 1) };
        self.score - (self.p & below).count_ones() as i32 + (self.m & below).count_ones() as i32
    }
}

struct Profile {
    index: [usize; 256],
    words: Vec<u64>,
    count: usize,
}
impl Profile {
    fn new(query: &[u8]) -> Result<Self> {
        Self::oriented(query, false)
    }
    fn oriented(query: &[u8], reverse: bool) -> Result<Self> {
        let count = query.len().div_ceil(64);
        let mut index = [0; 256];
        let mut rows = 1usize;
        for &symbol in query {
            if index[symbol as usize] == 0 {
                index[symbol as usize] = rows;
                rows += 1;
            }
        }
        let word_count = rows.checked_mul(count).context("edit profile overflow")?;
        let mut words = Vec::new();
        reserve(&mut words, word_count, "edit equality profile")?;
        words.resize(word_count, 0u64);
        for i in 0..query.len() {
            let symbol = query[if reverse { query.len() - 1 - i } else { i }];
            words[index[symbol as usize] * count + i / 64] |= 1 << (i % 64);
        }
        // Last-block padding matches every target byte, as in Edlib's band proof.
        if query.len() % 64 != 0 {
            let padding = u64::MAX << (query.len() % 64);
            for row in words.chunks_exact_mut(count) {
                row[count - 1] |= padding;
            }
        }
        Ok(Self {
            index,
            words,
            count,
        })
    }
    fn row(&self, symbol: u8) -> &[u64] {
        let offset = self.index[symbol as usize] * self.count;
        &self.words[offset..offset + self.count]
    }
}

// Advance one column while retaining every prefix that can be on a path of
// total cost <= exact. Bounds combine prefix cost and remaining length imbalance.
// These standard whole-word Edlib bounds leave <=63 rows of harmless slack.
fn step(
    blocks: &mut [Block],
    first: &mut usize,
    end: &mut usize,
    equality: &[u64],
    column: usize,
    query_len: usize,
    target_len: usize,
    exact: usize,
) -> Result<()> {
    let (m, n, c, k) = (
        query_len as i64,
        target_len as i64,
        column as i64,
        exact as i64,
    );
    let mut carry = 1;
    for b in *first..*end {
        carry = blocks[b].advance(equality[b], carry);
    }
    let score = blocks[*end - 1].score as i64;
    if *end < blocks.len() && (*end as i64) * 64 - 1 <= k - score + 126 - n + c + m {
        let mut block = Block {
            p: u64::MAX,
            m: 0,
            score: (score + 64 - carry as i64) as i32,
        };
        block.advance(equality[*end], carry);
        blocks[*end] = block;
        *end += 1;
    }
    while *end > *first {
        let score = blocks[*end - 1].score as i64;
        if score < k + 64 && (*end as i64) * 64 - 1 <= k - score + 127 - n + c + m {
            break;
        }
        *end -= 1;
    }
    while *first < *end {
        let score = blocks[*first].score as i64;
        if score < k + 64 && ((*first + 1) as i64) * 64 - 1 >= score - k - n + m + c {
            break;
        }
        *first += 1;
    }
    if column % 2048 == 0 {
        while *end > *first {
            let b = *end - 1;
            let cells = if b + 1 == blocks.len() {
                query_len - b * 64
            } else {
                64
            };
            if (0..cells).rev().any(|i| {
                let score = blocks[b].score_at(i) as i64;
                score <= k && (b * 64 + i) as i64 <= k - score - n + c + m + 1
            }) {
                break;
            }
            *end -= 1;
        }
        while *first < *end {
            let b = *first;
            let cells = if b + 1 == blocks.len() {
                query_len - b * 64
            } else {
                64
            };
            if (0..cells).rev().any(|i| {
                let score = blocks[b].score_at(i) as i64;
                score <= k && (b * 64 + i) as i64 >= score - k - n + c + m
            }) {
                break;
            }
            *first += 1;
        }
    }
    ensure!(
        *first < *end,
        "optimal edit band became empty at column {column}"
    );
    Ok(())
}

struct SavedColumn {
    first: usize,
    range: Range<usize>,
}

fn band_score_at(blocks: &[Block], first: usize, row: usize, column: usize) -> Option<i32> {
    if row == 0 {
        return Some(column as i32);
    }
    let b = ((row - 1) / 64).checked_sub(first)?;
    blocks.get(b).map(|block| block.score_at((row - 1) % 64))
}

fn save_band(
    words: &mut Vec<Block>,
    columns: &mut Vec<SavedColumn>,
    first: usize,
    blocks: &[Block],
) -> Result<()> {
    words
        .try_reserve(blocks.len())
        .context("allocating edit band scores")?;
    columns
        .try_reserve(1)
        .context("allocating edit band positions")?;
    let start = words.len();
    words.extend_from_slice(blocks);
    columns.push(SavedColumn {
        first,
        range: start..words.len(),
    });
    Ok(())
}

/// Save active Myers bands periodically, then recompute one tile at a time.
/// Leaf traceback follows native Edlib's insertion, deletion, diagonal order.
fn checkpoint_cigar(query: &[u8], target: &[u8], exact: usize) -> Result<Vec<(usize, u8)>> {
    check_dimensions(query.len(), target.len())?;
    ensure!(
        !query.is_empty() && !target.is_empty(),
        "empty checkpoint edit input"
    );
    ensure!(
        exact >= query.len().abs_diff(target.len()) && exact <= query.len().max(target.len()),
        "invalid global edit distance bound"
    );
    let tile = ((target.len() as f64).sqrt().ceil() as usize).max(1);
    let profile = Profile::new(query)?;
    let count = profile.count;
    let mut blocks = Vec::new();
    reserve(&mut blocks, count, "edit working score column")?;
    blocks.extend((0..count).map(|b| Block {
        p: u64::MAX,
        m: 0,
        score: ((b + 1) * 64) as i32,
    }));
    let mut first = 0;
    let initial =
        exact.min(((exact as i64 + query.len() as i64 - target.len() as i64) / 2) as usize);
    let mut end = count.min((initial + 1).div_ceil(64));
    let mut checkpoints = Vec::new();
    reserve(
        &mut checkpoints,
        (target.len() - 1) / tile + 1,
        "edit checkpoint positions",
    )?;
    let mut checkpoint_words = Vec::new();
    save_band(
        &mut checkpoint_words,
        &mut checkpoints,
        first,
        &blocks[first..end],
    )?;
    for (j, &symbol) in target.iter().enumerate() {
        step(
            &mut blocks,
            &mut first,
            &mut end,
            profile.row(symbol),
            j,
            query.len(),
            target.len(),
            exact,
        )?;
        if (j + 1) % tile == 0 && j + 1 < target.len() {
            save_band(
                &mut checkpoint_words,
                &mut checkpoints,
                first,
                &blocks[first..end],
            )?;
        }
    }
    let mut score = band_score_at(&blocks[first..end], first, query.len(), target.len())
        .context("missing optimal edit endpoint")?;
    ensure!(
        score >= 0 && score as usize == exact,
        "checkpoint edit distance disagrees with distance-only alignment"
    );
    let mut trace = Vec::new();
    let mut trace_columns = Vec::new();
    reserve(
        &mut trace_columns,
        tile.checked_add(1).context("edit tile size overflow")?,
        "edit tile positions",
    )?;
    let mut cigar = Vec::new();
    reserve(
        &mut cigar,
        query.len().saturating_add(target.len()).min(256),
        "edit CIGAR",
    )?;
    let (mut i, mut j) = (query.len(), target.len());
    while i != 0 && j != 0 {
        let start = ((j - 1) / tile) * tile;
        let stop = j;
        let checkpoint = &checkpoints[start / tile];
        first = checkpoint.first;
        end = first + checkpoint.range.len();
        blocks[first..end].copy_from_slice(&checkpoint_words[checkpoint.range.clone()]);
        trace.clear();
        trace_columns.clear();
        save_band(&mut trace, &mut trace_columns, first, &blocks[first..end])?;
        for (r, &symbol) in target[start..stop].iter().enumerate() {
            step(
                &mut blocks,
                &mut first,
                &mut end,
                profile.row(symbol),
                start + r,
                query.len(),
                target.len(),
                exact,
            )?;
            save_band(&mut trace, &mut trace_columns, first, &blocks[first..end])?;
        }
        while i != 0 && j > start {
            let previous = &trace_columns[j - start - 1];
            let current = &trace_columns[j - start];
            let previous_words = &trace[previous.range.clone()];
            let current_words = &trace[current.range.clone()];
            let diagonal = band_score_at(previous_words, previous.first, i - 1, j - 1);
            let above = band_score_at(current_words, current.first, i - 1, j);
            let cost = i32::from(query[i - 1] != target[j - 1]);
            if above.is_some_and(|a| a + 1 == score) {
                push(&mut cigar, 1, b'I')?;
                i -= 1;
                score -= 1;
            } else if band_score_at(previous_words, previous.first, i, j - 1)
                .is_some_and(|left| left + 1 == score)
            {
                push(&mut cigar, 1, b'D')?;
                j -= 1;
                score -= 1;
            } else {
                let diagonal = diagonal
                    .filter(|d| d + cost == score)
                    .context("no optimal edit traceback predecessor")?;
                push(&mut cigar, 1, b'M')?;
                i -= 1;
                j -= 1;
                score = diagonal;
            }
        }
    }
    ensure!(
        score == (i + j) as i32,
        "incomplete checkpoint edit traceback"
    );
    push(&mut cigar, i, b'I')?;
    push(&mut cigar, j, b'D')?;
    cigar.reverse();
    Ok(cigar)
}

#[cfg(test)]
mod tests {
    #[derive(serde::Deserialize)]
    struct Case {
        name: String,
        query: String,
        target: String,
        cigar: String,
    }

    #[test]
    fn donor_span_traceback_matches_pinned_native_edlib() {
        // Expected CIGARs come from metaMDBG's actual bundled Edlib. The real
        // read18686 witness changes a 465-base native donor into 463 bases under
        // the former mapper traceback. Five cases also catch recursion-threshold
        // differences in the public rust-edlib Path API.
        let cases: Vec<Case> =
            serde_json::from_str(include_str!("testdata/native_edlib_spans.json")).unwrap();
        assert_eq!(cases.len(), 12);
        for case in cases {
            let runs = super::align(case.query.as_bytes(), case.target.as_bytes()).unwrap();
            let cigar: String = runs
                .iter()
                .map(|(n, op)| format!("{n}{}", *op as char))
                .collect();
            assert_eq!(cigar, case.cigar, "{}", case.name);
        }
    }

    #[test]
    fn empty_donor_spans_keep_complete_gap_operations() {
        // Window collection skips empty spans. Keep the internal aligner's total
        // gap path for these inputs; native's empty API case returns no PATH.
        assert_eq!(super::align(b"", b"ACGT").unwrap(), vec![(4, b'D')]);
        assert_eq!(super::align(b"ACGT", b"").unwrap(), vec![(4, b'I')]);
    }
}
