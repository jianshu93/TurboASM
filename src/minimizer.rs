//! Windowed canonical minimizers supplied by SimdMinimizers.
//! The active assembler uses a nontrivial window and the library's super-k-mer
//! output. Historical density-sampled selectors remain for pinned native oracles.
use anyhow::{Result, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use simd_minimizers::packed_seq::{PackedSeqVec, SeqVec};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Minimizer {
    pub token: u64,
    pub start: u32,
    pub end: u32,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SketchRead {
    pub read_id: usize,
    pub segments: Vec<Vec<Minimizer>>,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SketchConfig {
    pub k: usize,
    pub density: f64,
    pub homopolymer_compression: bool,
    /// Some(w): canonical ntHash windowed SIMD selection. None: historical
    /// density selector for retained native controls/checkpoints.
    #[serde(default)]
    pub window_size: Option<usize>,
}
impl Default for SketchConfig {
    fn default() -> Self {
        Self {
            k: 15,
            density: 0.005,
            homopolymer_compression: true,
            window_size: None,
        }
    }
}
impl SketchConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (3..=31).contains(&self.k) && self.k % 2 == 1,
            "--minimizer-length must be odd and between 3 and 31"
        );
        ensure!(
            self.density.is_finite() && self.density > 0.0 && self.density <= 1.0,
            "--density must be in (0,1]"
        );
        if let Some(window) = self.window_size {
            validate_window(self.k, window)?;
        }
        Ok(())
    }

    /// Expected random-window density, not a measured density on this input.
    pub fn effective_density(&self) -> f64 {
        self.window_size
            .map_or(self.density, |window| 2.0 / (window as f64 + 1.0))
    }

    /// Number of characters in one complete window of k-mers.
    pub fn window_span(&self) -> Option<usize> {
        self.window_size
            .and_then(|window| window.checked_sub(1))
            .and_then(|extra| self.k.checked_add(extra))
    }
}
/// The supported canonical SIMD window has an odd character span and at
/// least three k-mers. The upstream position tags require w < 2^15.
fn validate_window(k: usize, window: usize) -> Result<()> {
    ensure!(
        (3..=31).contains(&k) && k % 2 == 1,
        "windowed k must be odd and between 3 and 31"
    );
    ensure!(
        (3..(1 << 15)).contains(&window) && window % 2 == 1,
        "minimizer window must be odd and between 3 and 32767"
    );
    Ok(())
}

/// Choose the nearest supported odd window to the usual random-minimizer
/// expectation d ~= 2/(w+1). This does not reproduce density threshold sampling.
pub fn window_from_density(density: f64) -> Result<usize> {
    ensure!(
        density.is_finite() && density > 0.0 && density <= 0.5,
        "windowed minimizer density must be >0 and <=0.5 (window >=3)"
    );
    let half = (1.0 / density - 1.0).round();
    ensure!(
        half <= 16383.0,
        "requested density needs a window larger than the SIMD maximum 32767"
    );
    let window = (half as usize) * 2 + 1;
    validate_window(15, window)?;
    Ok(window)
}

/// One run of consecutive full windows sharing the selected physical k-mer.
/// Coordinates are zero-based in the supplied uncompressed A/C/T/G slice;
/// `window_end` is exclusive in the window-start coordinate system.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuperWindow {
    pub window_start: u32,
    pub window_end: u32,
    pub minimizer_position: u32,
    pub token: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WindowedMinimizers {
    /// Selected physical positions in increasing order, exactly once each.
    pub minimizers: Vec<(u32, u64)>,
    /// Raw library super-window runs; canonical tie changes may revisit a
    /// position, so these remain independent of the sorted graph stream.
    pub super_windows: Vec<SuperWindow>,
}

/// Extract the library's canonical packed k-mers, physical positions and
/// super-window intervals. There is no Murmur admission or post-sampling.
/// Ambiguous bases must be split into separate slices by the caller.
pub fn windowed_minimizers(sequence: &[u8], k: usize, window: usize) -> Result<WindowedMinimizers> {
    validate_window(k, window)?;
    ensure!(
        sequence.len() <= u32::MAX as usize,
        "minimizer coordinates exceed u32"
    );
    ensure!(
        sequence
            .iter()
            .all(|b| matches!(b.to_ascii_uppercase(), b'A' | b'C' | b'T' | b'G')),
        "windowed minimizer slice contains ambiguous bases"
    );
    Ok(windowed_valid_segment(sequence, k, window, true))
}

fn windowed_valid_segment(
    sequence: &[u8],
    k: usize,
    window: usize,
    simd: bool,
) -> WindowedMinimizers {
    let span = k + window - 1;
    if sequence.len() < span {
        return WindowedMinimizers::default();
    }
    let packed = PackedSeqVec::from_ascii(sequence);
    let mut positions = Vec::new();
    let mut super_starts = Vec::new();
    let builder = simd_minimizers::canonical_minimizers(k, window).super_kmers(&mut super_starts);
    let output = if simd {
        builder.run(packed.as_slice(), &mut positions)
    } else {
        builder.run_scalar(packed.as_slice(), &mut positions)
    };
    let mut records: Vec<_> = output.pos_and_values_u64().collect();
    debug_assert_eq!(records.len(), super_starts.len());
    let windows = (sequence.len() - span + 1) as u32;
    let super_windows = records
        .iter()
        .enumerate()
        .map(|(i, &(position, token))| SuperWindow {
            window_start: super_starts[i],
            window_end: super_starts.get(i + 1).copied().unwrap_or(windows),
            minimizer_position: position,
            token,
        })
        .collect();
    // Canonical left/right tie choices can move backwards, or revisit a
    // previously selected position. A read path records each physical k-mer
    // once in DNA order; distinct positions with equal tokens are retained.
    records.sort_unstable_by_key(|&(position, _)| position);
    records.dedup_by_key(|record| record.0);
    WindowedMinimizers {
        minimizers: records,
        super_windows,
    }
}

/// Canonical packed ACTG word and its strand, exactly matching the library's
/// values_u64(). Packing is little endian; complement flips bit 1 of each base.
/// The slice is the selected k-mer itself, after any homopolymer compression.
pub fn windowed_token_direction(kmer: &[u8]) -> Option<(u64, bool)> {
    if kmer.is_empty() || kmer.len() > 32 {
        return None;
    }
    let mut forward = 0u64;
    for (position, base) in kmer.iter().enumerate() {
        let code = match base.to_ascii_uppercase() {
            b'A' => 0,
            b'C' => 1,
            b'T' => 2,
            b'G' => 3,
            _ => return None,
        };
        forward |= code << (2 * position);
    }
    let mask = u64::MAX >> (64 - 2 * kmer.len());
    let reverse = reverse_pairs(forward ^ (0xaaaa_aaaa_aaaa_aaaa & mask), kmer.len());
    Some((forward.min(reverse), reverse < forward))
}

/// Shared active extractor. Stored/recruited positions can be in compressed
/// coordinates; structural DNA checks receive the corresponding original-base
/// interval. Both modes select the same packed words with the same window.
pub fn sketch_windowed(
    sequence: &[u8],
    read_id: usize,
    config: SketchConfig,
    compressed_coordinates: bool,
) -> SketchRead {
    let window = config.window_size.expect("windowed sketch needs a window");
    debug_assert!(validate_window(config.k, window).is_ok());
    let mut bases = Vec::with_capacity(sequence.len());
    let mut starts = Vec::with_capacity(sequence.len());
    let mut ends = Vec::with_capacity(sequence.len());
    for (position, &base) in sequence.iter().enumerate() {
        let base = base.to_ascii_uppercase();
        if config.homopolymer_compression && bases.last() == Some(&base) {
            *ends.last_mut().expect("previous compressed base") = (position + 1) as u32;
        } else {
            bases.push(base);
            starts.push(position as u32);
            ends.push((position + 1) as u32);
        }
    }
    let mut segments = Vec::new();
    let mut cursor = 0;
    while cursor < bases.len() {
        while cursor < bases.len() && !matches!(bases[cursor], b'A' | b'C' | b'T' | b'G') {
            cursor += 1;
        }
        let begin = cursor;
        while cursor < bases.len() && matches!(bases[cursor], b'A' | b'C' | b'T' | b'G') {
            cursor += 1;
        }
        let end = cursor;
        if end - begin < config.k + window - 1 {
            continue;
        }
        let selected = windowed_valid_segment(&bases[begin..end], config.k, window, true);
        let segment = selected
            .minimizers
            .into_iter()
            .map(|(position, token)| {
                let position = begin + position as usize;
                let (start, end) = if compressed_coordinates && config.homopolymer_compression {
                    (position as u32, (position + config.k) as u32)
                } else {
                    (starts[position], ends[position + config.k - 1])
                };
                Minimizer { token, start, end }
            })
            .collect::<Vec<_>>();
        if !segment.is_empty() {
            segments.push(segment);
        }
    }
    SketchRead { read_id, segments }
}

pub fn hash64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
pub fn sketch(sequence: &[u8], read_id: usize, config: SketchConfig) -> SketchRead {
    if config.window_size.is_some() {
        return sketch_windowed(sequence, read_id, config, false);
    }
    let mut segments = Vec::new();
    let mut cursor = 0;
    while cursor < sequence.len() {
        while cursor < sequence.len() && !matches!(sequence[cursor], b'A' | b'C' | b'G' | b'T') {
            cursor += 1;
        }
        let start = cursor;
        while cursor < sequence.len() && matches!(sequence[cursor], b'A' | b'C' | b'G' | b'T') {
            cursor += 1;
        }
        let end = cursor;
        if start == end {
            continue;
        }
        let mut bases = Vec::with_capacity(end - start);
        let mut starts = Vec::with_capacity(end - start);
        let mut ends = Vec::with_capacity(end - start);
        for (position, &base) in sequence.iter().enumerate().take(end).skip(start) {
            if config.homopolymer_compression && bases.last() == Some(&base) {
                *ends.last_mut().unwrap() = (position + 1) as u32;
            } else {
                bases.push(base);
                starts.push(position as u32);
                ends.push((position + 1) as u32);
            }
        }
        if bases.len() < config.k {
            continue;
        }
        let packed = PackedSeqVec::from_ascii(&bases);
        let mut positions = Vec::new();
        let output = simd_minimizers::canonical_minimizers(config.k, 1)
            .run(packed.as_slice(), &mut positions);
        let threshold = (config.density * u64::MAX as f64) as u64;
        let selected: Vec<_> = output
            .pos_and_values_u64()
            .filter(|(_, token)| hash64(*token ^ ((config.k as u64) << 56)) <= threshold)
            .map(|(pos, token)| {
                let p = pos as usize;
                Minimizer {
                    token,
                    start: starts[p],
                    end: ends[p + config.k - 1],
                }
            })
            .collect();
        if !selected.is_empty() {
            segments.push(selected);
        }
    }
    SketchRead { read_id, segments }
}
pub fn sketch_reads(reads: &[(String, Vec<u8>)], config: SketchConfig) -> Vec<SketchRead> {
    reads
        .par_iter()
        .enumerate()
        .map(|(id, (_, seq))| sketch(seq, id, config))
        .collect()
}

/// Native metaMDBG's eight-byte MurmurHash3_x64_128 specialization, seed 42.
/// Hashes decide admission; the canonical ACTG integer remains the graph token.
pub fn metamdbg_hash(word: u64) -> u64 {
    fn mix(mut x: u64) -> u64 {
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51afd7ed558ccd);
        x ^= x >> 33;
        x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
        x ^ (x >> 33)
    }
    let tail = word
        .wrapping_mul(0x87c37b91114253d5)
        .rotate_left(31)
        .wrapping_mul(0x4cf5ad432745937f);
    let mut a = (42u64 ^ tail) ^ 8;
    let mut b = 42u64 ^ 8;
    a = a.wrapping_add(b);
    b = b.wrapping_add(a);
    mix(a).wrapping_add(mix(b))
}

fn reverse_pairs(word: u64, k: usize) -> u64 {
    let bits = word.reverse_bits();
    (((bits & 0x5555_5555_5555_5555) << 1) | ((bits & 0xaaaa_aaaa_aaaa_aaaa) >> 1)) >> (64 - 2 * k)
}

/// Exact native parser admission for the default 15-mer profile. SIMD provides
/// packed forward words; endian conversion and the native hash preserve its
/// canonical ACTG alphabet rather than substitute another minimizer universe.
/// Coordinates refer to the original read, before homopolymer compression.
pub fn sketch_metamdbg_unfiltered(
    sequence: &[u8],
    read_id: usize,
    config: SketchConfig,
) -> SketchRead {
    if config.window_size.is_some() {
        return sketch_windowed(sequence, read_id, config, false);
    }
    let mut bases = Vec::with_capacity(sequence.len());
    let mut starts = Vec::with_capacity(sequence.len());
    let mut ends = Vec::with_capacity(sequence.len());
    for (i, &base) in sequence.iter().enumerate() {
        if config.homopolymer_compression && bases.last() == Some(&base) {
            *ends.last_mut().expect("previous run") = (i + 1) as u32;
        } else {
            bases.push(base);
            starts.push(i as u32);
            ends.push((i + 1) as u32);
        }
    }
    if bases.len() < config.k + 2 {
        return SketchRead {
            read_id,
            segments: Vec::new(),
        };
    }
    let mut invalid = Vec::with_capacity(bases.len() + 1);
    invalid.push(0usize);
    let encoded: Vec<u8> = bases
        .iter()
        .map(|&b| {
            invalid.push(invalid.last().copied().unwrap() + usize::from((b >> 3) & 1 != 0));
            b"ACTG"[((b >> 1) & 3) as usize]
        })
        .collect();
    let packed = PackedSeqVec::from_ascii(&encoded);
    let mut positions = Vec::new();
    let output = simd_minimizers::minimizers(config.k, 1).run(packed.as_slice(), &mut positions);
    let mask = (1u64 << (2 * config.k)) - 1;
    let complement = 0xaaaa_aaaa_aaaa_aaaau64 & mask;
    // Native density travels through a float parameter before the parser's
    // double bound. Its comparison is strictly '<', and trims one word per end.
    let bound = (config.density as f32 as f64) * u64::MAX as f64;
    let last = bases.len() - config.k;
    let mut selected = Vec::new();
    for (position, forward) in output.pos_and_values_u64() {
        let p = position as usize;
        if p == 0 || p >= last {
            continue;
        }
        let word = if invalid[p + config.k] != invalid[p] {
            u64::MAX
        } else {
            reverse_pairs(forward, config.k).min(forward ^ complement)
        };
        if (metamdbg_hash(word) as f64) < bound {
            selected.push(Minimizer {
                // The reference's MinimizerType is uint32_t.
                token: word as u32 as u64,
                start: starts[p],
                end: ends[p + config.k - 1],
            });
        }
    }
    SketchRead {
        read_id,
        segments: if selected.is_empty() {
            Vec::new()
        } else {
            vec![selected]
        },
    }
}

/// Active native 64-trinucleotide / 32-step low-complexity score. Reads shorter
/// than a complete window retain NaN, matching the native comparison behavior.
pub fn metamdbg_sequence_complexity(sequence: &[u8]) -> f64 {
    if sequence.len() < 66 {
        return f64::NAN;
    }
    let mut words = Vec::with_capacity(sequence.len() - 2);
    for triplet in sequence.windows(3) {
        // Native direct-word indexing has no defined 64-bin result for invalid
        // words. Do not manufacture a repeat score for such a window.
        if triplet.iter().any(|b| (b >> 3) & 1 != 0) {
            return f64::NAN;
        }
        words.push(
            triplet
                .iter()
                .fold(0usize, |v, b| (v << 2) | ((b >> 1) & 3) as usize),
        );
    }
    let mut sum = 0.0;
    let mut windows = 0;
    for start in (0..words.len()).step_by(32) {
        if words.len() - start < 64 {
            break;
        }
        let mut counts = [0u32; 64];
        for &word in &words[start..start + 64] {
            counts[word] += 1;
        }
        sum += counts
            .iter()
            .map(|&n| n as f64 * (n as f64 - 1.0) / 2.0)
            .sum::<f64>()
            / 61.0;
        windows += 1;
    }
    sum / windows as f64
}

pub fn sketch_metamdbg(sequence: &[u8], read_id: usize, config: SketchConfig) -> SketchRead {
    if metamdbg_sequence_complexity(sequence) > 5.0 {
        return SketchRead {
            read_id,
            segments: Vec::new(),
        };
    }
    sketch_metamdbg_unfiltered(sequence, read_id, config)
}

/// Coordinate profile used by the reference's ReadParserFastMinimizer. Its
/// parser is called on the compressed sequence without a run-to-DNA map. The
/// resulting compressed positions also drive native base-space recruitment.
pub fn sketch_metamdbg_native_positions(
    sequence: &[u8],
    read_id: usize,
    config: SketchConfig,
) -> SketchRead {
    if config.window_size.is_some() {
        if metamdbg_sequence_complexity(sequence) > 5.0 {
            return SketchRead {
                read_id,
                segments: Vec::new(),
            };
        }
        return sketch_windowed(sequence, read_id, config, true);
    }
    let mut result = sketch_metamdbg(sequence, read_id, config);
    if !config.homopolymer_compression {
        return result;
    }
    let mut raw_cursor = 0usize;
    let mut run_index = 0u32;
    for minimizer in result.segments.iter_mut().flatten() {
        let target = minimizer.start as usize;
        while raw_cursor < target {
            let base = sequence[raw_cursor];
            raw_cursor += 1;
            while raw_cursor < sequence.len() && sequence[raw_cursor] == base {
                raw_cursor += 1;
            }
            run_index += 1;
        }
        minimizer.start = run_index;
        minimizer.end = run_index + config.k as u32;
    }
    result
}

/// Preserve native purge order: first palindrome by ascending k then source
/// position, remove its first token, and restart until no candidate remains.
pub fn purge_metamdbg_palindromes(tokens: &[u64], first_k: usize, last_k: usize) -> Vec<u64> {
    assert!(first_k > 0);
    // Every first-k word of a constant stream is a palindrome. The native
    // restart loop repeatedly removes its first token until only first_k-1
    // remain. Windowed repeat regions can make this common; retain exactly
    // the same suffix without quadratic shifting/restarts.
    if first_k < last_k && tokens.len() >= first_k && tokens.iter().all(|token| *token == tokens[0])
    {
        return tokens[tokens.len() - (first_k - 1)..].to_vec();
    }
    let mut active: Vec<usize> = (0..tokens.len()).collect();
    'restart: loop {
        for k in first_k..last_k.min(active.len() + 1) {
            for start in 0..=active.len() - k {
                let window = &active[start..start + k];
                if window
                    .iter()
                    .zip(window.iter().rev())
                    .all(|(&a, &b)| tokens[a] == tokens[b])
                {
                    active.remove(start);
                    continue 'restart;
                }
            }
        }
        break;
    }
    active.into_iter().map(|i| tokens[i]).collect()
}

/// Commons::computeLastK: float arithmetic and the native minimum of first+2.
pub fn metamdbg_last_k(read_n50: usize, density: f64, first_k: usize, max_k: usize) -> usize {
    let calculated = (read_n50 as f32 * density as f32 * 2.0f32) as usize;
    (if max_k > 0 { max_k } else { calculated }).max(first_k + 2)
}

pub fn metamdbg_spacing(density: f64) -> f64 {
    (1.0f32 / density as f32) as f64
}
