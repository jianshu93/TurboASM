//! Unit-edit donor alignment with checkpointed traceback for large matrices.
use anyhow::{Context, Result, ensure};
use std::ops::Range;

const TRACE_BUDGET_BYTES: usize = 4 * 1024 * 1024;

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

fn parse_cigar(text: &str) -> Result<Vec<(usize, u8)>> {
    let mut n = 0usize;
    let mut cigar = Vec::new();
    for b in text.bytes() {
        if b.is_ascii_digit() {
            n = n
                .checked_mul(10)
                .and_then(|n| n.checked_add((b - b'0') as usize))
                .context("edit CIGAR overflow")?;
        } else {
            ensure!(
                n > 0 && b"MID=X".contains(&b),
                "invalid edit-alignment CIGAR"
            );
            push(&mut cigar, n, b)?;
            n = 0;
        }
    }
    ensure!(n == 0, "incomplete edit-alignment CIGAR");
    Ok(cigar)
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

// Conservative across the supported 16-, 32- and 64-byte SIMD kernels.
fn trace_bytes(q: usize, t: usize, band: usize) -> Option<usize> {
    let diagonals = q.checked_add(t)?.checked_sub(1)?;
    let columns = q
        .min(t)
        .min(band.checked_add(1)?)
        .div_ceil(64)
        .checked_add(1)?;
    let trace = diagonals.checked_mul(columns.checked_mul(64)?.checked_add(8)?)?;
    let rolling = t
        .div_ceil(64)
        .checked_add(1)?
        .checked_mul(64)?
        .checked_mul(6)?
        .checked_add(q.div_ceil(64).checked_add(1)?.checked_mul(64)?)?;
    trace.checked_add(rolling)?.checked_add(126)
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
    // Different ambiguity symbols exactly reproduce the legacy N/N penalty.
    let q = encode(qraw, 4)?;
    let mut t = encode(traw, 5)?;
    let distance = rust_edlib::distance(&q, &t).context("global edit distance")?;
    if distance == 0 {
        return Ok(vec![(q.len(), b'M')]);
    }
    let band = distance.checked_add(1).context("edit band overflow")?;
    let full = band >= q.len().max(t.len());
    let simd = cfg!(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    )) && !*crate::mapper::align::env_flags::FORCE_SCALAR;
    let effective_band = if full { q.len().max(t.len()) } else { band };
    if simd
        && trace_bytes(q.len(), t.len(), effective_band).is_some_and(|n| n <= TRACE_BUDGET_BYTES)
    {
        for b in &mut t {
            if *b == 5 {
                *b = 4;
            }
        }
        let scoring = crate::mapper::api::DpScoring {
            match_score: 0,
            mismatch: 1,
            gap_open: 0,
            gap_extend: 1,
            gap_open2: 0,
            gap_extend2: 0,
        };
        let a =
            crate::mapper::api::dp_global(&q, &t, &scoring, if full { -1 } else { band as i32 });
        if a.query_end == q.len()
            && a.target_end == t.len()
            && a.score.unsigned_abs() as usize == distance
        {
            return parse_cigar(&a.cigar);
        }
        for b in &mut t {
            if *b == 4 {
                *b = 5;
            }
        }
        log::debug!("Using checkpoint traceback after an uncertified SIMD edit alignment");
    }
    checkpoint_cigar(&q, &t, distance, !simd)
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
        for (i, &symbol) in query.iter().enumerate() {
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
/// Every retained optimal predecessor uses the legacy local M>D>I policy;
/// scalar dispatch instead uses M>I>D. No Hirschberg split ties are involved.
fn checkpoint_cigar(
    query: &[u8],
    target: &[u8],
    exact: usize,
    prefer_insert: bool,
) -> Result<Vec<(usize, u8)>> {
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
            if let Some(diagonal) = diagonal.filter(|d| d + cost == score) {
                push(&mut cigar, 1, b'M')?;
                i -= 1;
                j -= 1;
                score = diagonal;
            } else if prefer_insert && above.is_some_and(|a| a + 1 == score) {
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
                ensure!(
                    above.is_some_and(|a| a + 1 == score),
                    "no optimal edit traceback predecessor"
                );
                push(&mut cigar, 1, b'I')?;
                i -= 1;
                score -= 1;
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
