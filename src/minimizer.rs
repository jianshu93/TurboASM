//! Canonical window and universal minimizers.
//! Universal Murmur3 admission preserves native metaMDBG's selected words;
//! explicit ntHash and window profiles retain their own hash universes.
use anyhow::{Result, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use simd_minimizers::packed_seq::{PackedSeq, PackedSeqVec, Seq, SeqVec, u32x8};
use simd_minimizers::seq_hash::{KmerHasher, NtHasher};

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
/// The hash universe used when no sliding window is requested. Old serialized
/// configurations keep native Murmur admission rather than silently changing it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DensitySelector {
    #[default]
    NativeMurmur,
    SimdNtHash,
    Murmur3,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SketchConfig {
    pub k: usize,
    pub density: f64,
    pub homopolymer_compression: bool,
    /// Some(w): canonical ntHash windowed SIMD selection. None: the universal
    /// density selector named by `density_selector`.
    #[serde(default)]
    pub window_size: Option<usize>,
    #[serde(default)]
    pub density_selector: DensitySelector,
}
impl Default for SketchConfig {
    fn default() -> Self {
        Self {
            k: 15,
            density: 0.005,
            homopolymer_compression: true,
            window_size: None,
            density_selector: DensitySelector::NativeMurmur,
        }
    }
}
impl SketchConfig {
    pub fn is_simd_profile(&self) -> bool {
        self.window_size.is_some() || self.density_selector == DensitySelector::SimdNtHash
    }

    /// Modern profiles preserve ambiguous-base segments. Assembly Murmur3
    /// stores use native HPC-run coordinates; generic extraction uses raw DNA.
    /// This describes their coordinate/framing policy, not SIMD execution.
    pub fn is_segmented_profile(&self) -> bool {
        self.is_simd_profile() || self.is_murmur3()
    }

    pub fn is_universal(&self) -> bool {
        self.is_nt_hash_universal() || self.is_murmur3()
    }

    pub fn is_nt_hash_universal(&self) -> bool {
        self.window_size.is_none() && self.density_selector == DensitySelector::SimdNtHash
    }

    pub fn is_murmur3(&self) -> bool {
        self.window_size.is_none() && self.density_selector == DensitySelector::Murmur3
    }

    pub fn profile_id(&self) -> &'static str {
        if self.window_size.is_some() {
            "simd-canonical-window-v1"
        } else if self.is_nt_hash_universal() {
            "simd-nthash32-sum-r7-universal-v1"
        } else if self.is_murmur3() {
            "murmur3-x64-128-seed42-universal-v1"
        } else {
            "native-murmur42-density-v1"
        }
    }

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

/// Universal minimizers of one valid DNA segment. The full 32-bit canonical
/// ntHash decides membership; exact canonical packed DNA words remain tokens.
/// Every occurrence is retained, including words at either end of the segment.
pub fn universal_minimizers(sequence: &[u8], k: usize, density: f64) -> Result<Vec<(u32, u64)>> {
    SketchConfig {
        k,
        density,
        homopolymer_compression: false,
        window_size: None,
        density_selector: DensitySelector::SimdNtHash,
    }
    .validate()?;
    ensure!(
        sequence.len() <= u32::MAX as usize,
        "minimizer coordinates exceed u32"
    );
    ensure!(
        sequence
            .iter()
            .all(|b| matches!(b.to_ascii_uppercase(), b'A' | b'C' | b'T' | b'G')),
        "universal minimizer slice contains ambiguous bases"
    );
    Ok(universal_valid_segment(sequence, k, density))
}

/// `hash < density * 2^32` is exactly `hash < ceil(density * 2^32)` for integer
/// hashes. A u64 cutoff represents density 1 without overflowing to zero.
fn universal_cutoff(density: f64) -> u64 {
    (density * (1u64 << 32) as f64).ceil() as u64
}

fn universal_positions(sequence: PackedSeq<'_>, hasher: &NtHasher, cutoff: u64) -> Vec<u32> {
    let words = sequence.len().saturating_sub(hasher.k() - 1);
    if words == 0 || cutoff == 0 {
        return Vec::new();
    }
    if cutoff >= 1u64 << 32 {
        return (0..words as u32).collect();
    }
    let bound = cutoff as u32;
    // Very short segments cannot fill the eight independent SIMD chunks.
    if words < 8 {
        return hasher
            .hash_kmers_scalar(sequence)
            .enumerate()
            .filter_map(|(position, hash)| (hash < bound).then_some(position as u32))
            .collect();
    }
    let hashes = hasher.hash_kmers_simd(sequence, 1);
    let chunk_len = hashes.it.len();
    let threshold = u32x8::splat(bound);
    let capacity =
        ((words as f64 * cutoff as f64 / (1u64 << 32) as f64) as usize).saturating_add(8);
    let mut positions = Vec::with_capacity(capacity);
    for (offset, hash) in hashes.it.enumerate() {
        let admitted = hash.simd_lt(threshold);
        if !admitted.any() {
            continue;
        }
        // Only sparse admitted lanes leave SIMD registers; no full hash or
        // all-k-mer position vector is materialized. Ignore the padded tail.
        for (lane, &mask) in admitted.as_array().iter().enumerate() {
            let position = lane * chunk_len + offset;
            if mask != 0 && position < words {
                positions.push(position as u32);
            }
        }
    }
    positions.sort_unstable();
    positions
}

fn universal_valid_segment(sequence: &[u8], k: usize, density: f64) -> Vec<(u32, u64)> {
    if sequence.len() < k {
        return Vec::new();
    }
    let packed = PackedSeqVec::from_ascii(sequence);
    let packed = packed.as_slice();
    let hasher = <NtHasher>::new(k);
    universal_positions(packed, &hasher, universal_cutoff(density))
        .into_iter()
        .map(|position| {
            let forward = packed.read_kmer(k, position as usize);
            let reverse = packed.read_revcomp_kmer(k, position as usize);
            (position, forward.min(reverse))
        })
        .collect()
}

/// Universal minimizers of one valid segment with native Murmur3 admission.
/// Canonical packed ACTG words are big endian, matching the native parser at
/// its default k=15. Words longer than 16 bases retain their complete u64 token.
/// One candidate word at either end is omitted, as in native metaMDBG.
pub fn murmur3_minimizers(sequence: &[u8], k: usize, density: f64) -> Result<Vec<(u32, u64)>> {
    SketchConfig {
        k,
        density,
        homopolymer_compression: false,
        window_size: None,
        density_selector: DensitySelector::Murmur3,
    }
    .validate()?;
    ensure!(
        sequence.len() <= u32::MAX as usize,
        "minimizer coordinates exceed u32"
    );
    ensure!(
        sequence
            .iter()
            .all(|b| matches!(b.to_ascii_uppercase(), b'A' | b'C' | b'T' | b'G')),
        "Murmur3 minimizer slice contains ambiguous bases"
    );
    Ok(murmur3_valid_segment(sequence, k, murmur3_cutoff(density)))
}

/// Exact first rejected integer hash for native's `(hash as f64) < bound`.
/// Simply truncating the floating bound changes admission at rounding ties.
/// The upper endpoint is rejected even at density=1 because u64::MAX rounds
/// to 2^64. Compute once before scanning the sequence, not once per k-mer.
pub fn murmur3_cutoff(density: f64) -> u64 {
    let bound = (density as f32 as f64) * u64::MAX as f64;
    let mut low = 0u64;
    let mut high = u64::MAX;
    while low < high {
        let middle = low + (high - low) / 2;
        if (middle as f64) < bound {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    low
}

fn murmur3_valid_segment(sequence: &[u8], k: usize, cutoff: u64) -> Vec<(u32, u64)> {
    if sequence.len() < k + 2 || cutoff == 0 {
        return Vec::new();
    }
    let candidates = sequence.len() - k - 1;
    let capacity =
        ((candidates as f64 * cutoff as f64 / u64::MAX as f64) as usize).saturating_add(4);
    let mut selected = Vec::with_capacity(capacity);
    let mask = (1u64 << (2 * k)) - 1;
    let reverse_shift = 2 * (k - 1);
    let mut forward = 0u64;
    let mut reverse = 0u64;
    // Omitting the final base omits the final candidate word. The first word
    // initializes the rolling encodings; only subsequent words are admitted.
    for (end, &base) in sequence[..sequence.len() - 1].iter().enumerate() {
        let code = u64::from((base >> 1) & 3);
        forward = ((forward << 2) | code) & mask;
        reverse = (reverse >> 2) | ((code ^ 2) << reverse_shift);
        if end < k {
            continue;
        }
        let word = forward.min(reverse);
        if metamdbg_hash(word) < cutoff {
            selected.push(((end + 1 - k) as u32, word));
        }
    }
    selected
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

/// Window-specific entry point retained for explicit window callers.
pub fn sketch_windowed(
    sequence: &[u8],
    read_id: usize,
    config: SketchConfig,
    compressed_coordinates: bool,
) -> SketchRead {
    config.window_size.expect("windowed sketch needs a window");
    sketch_segmented(sequence, read_id, config, compressed_coordinates)
}

/// Shared segmented extractor. Stored/recruited positions can be in compressed
/// coordinates; structural DNA checks receive the corresponding original-base
/// interval. Both coordinate modes select the same canonical packed words.
fn sketch_segmented(
    sequence: &[u8],
    read_id: usize,
    config: SketchConfig,
    compressed_coordinates: bool,
) -> SketchRead {
    debug_assert!(config.is_segmented_profile() && config.validate().is_ok());
    let minimum_span = if config.is_murmur3() {
        config.k + 2
    } else {
        config.window_span().unwrap_or(config.k)
    };
    let murmur_cutoff = config.is_murmur3().then(|| murmur3_cutoff(config.density));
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
        if end - begin < minimum_span {
            continue;
        }
        let selected = if let Some(window) = config.window_size {
            windowed_valid_segment(&bases[begin..end], config.k, window, true).minimizers
        } else if let Some(cutoff) = murmur_cutoff {
            murmur3_valid_segment(&bases[begin..end], config.k, cutoff)
        } else {
            universal_valid_segment(&bases[begin..end], config.k, config.density)
        };
        let segment = selected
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
    if config.is_segmented_profile() {
        return sketch_segmented(sequence, read_id, config, false);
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
    if config.is_segmented_profile() {
        return sketch_segmented(sequence, read_id, config, false);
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
    if config.is_segmented_profile() {
        if metamdbg_sequence_complexity(sequence) > 5.0 {
            return SketchRead {
                read_id,
                segments: Vec::new(),
            };
        }
        return sketch_segmented(sequence, read_id, config, true);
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

#[cfg(test)]
mod universal_tests {
    use simd_minimizers::{
        packed_seq::{PackedSeqVec, SeqVec},
        seq_hash::{KmerHasher, NtHasher},
    };
    use crate::minimizer::{self, DensitySelector, SketchConfig, SketchRead};

    fn config(k: usize, density: f64) -> SketchConfig {
        SketchConfig {
            k,
            density,
            homopolymer_compression: false,
            window_size: None,
            density_selector: DensitySelector::SimdNtHash,
        }
    }

    fn reverse_complement(sequence: &[u8]) -> Vec<u8> {
        sequence
            .iter()
            .rev()
            .map(|base| match base.to_ascii_uppercase() {
                b'A' => b'T',
                b'C' => b'G',
                b'G' => b'C',
                b'T' => b'A',
                _ => panic!("invalid test base"),
            })
            .collect()
    }

    fn packed_word(sequence: &[u8]) -> u64 {
        sequence
            .iter()
            .enumerate()
            .fold(0, |word, (position, base)| {
                let code = match base.to_ascii_uppercase() {
                    b'A' => 0,
                    b'C' => 1,
                    b'T' => 2,
                    b'G' => 3,
                    _ => panic!("invalid test base"),
                };
                word | (code << (2 * position))
            })
    }

    fn canonical_word(sequence: &[u8]) -> u64 {
        packed_word(sequence).min(packed_word(&reverse_complement(sequence)))
    }

    // Hash each isolated word with the scalar API. This checks independence from
    // preceding context as well as the SIMD chunk boundaries and threshold rounding.
    fn scalar_reference(sequence: &[u8], k: usize, density: f64) -> Vec<(u32, u64)> {
        if sequence.len() < k {
            return Vec::new();
        }
        let packed = PackedSeqVec::from_ascii(sequence);
        let hasher = <NtHasher>::new(k);
        sequence
            .windows(k)
            .enumerate()
            .filter_map(|(position, word)| {
                let hash = hasher.hash_seq(packed.slice(position..position + k));
                (f64::from(hash) < density * 4_294_967_296.0)
                    .then(|| (position as u32, canonical_word(word)))
            })
            .collect()
    }

    fn generated_sequence(length: usize, state: &mut u64) -> Vec<u8> {
        (0..length)
            .map(|_| {
                *state ^= *state << 13;
                *state ^= *state >> 7;
                *state ^= *state << 17;
                b"ACGT"[(*state >> 24) as usize & 3]
            })
            .collect()
    }

    fn records(read: &SketchRead) -> Vec<Vec<(u32, u32, u64)>> {
        read.segments
            .iter()
            .map(|segment| segment.iter().map(|m| (m.start, m.end, m.token)).collect())
            .collect()
    }

    #[test]
    fn short_segments_padding_and_density_endpoints_match_isolated_word_oracle() {
        let mut state = 179;
        for k in [3, 15, 31] {
            for length in 0..k + 75 {
                let sequence = generated_sequence(length, &mut state);
                for density in [1e-12, 0.005, 0.5, 1.0] {
                    let selected = minimizer::universal_minimizers(&sequence, k, density).unwrap();
                    assert_eq!(
                        selected,
                        scalar_reference(&sequence, k, density),
                        "k={k}, length={length}, density={density}"
                    );
                    if density == 1.0 {
                        let words = if length < k { 0 } else { length - k + 1 };
                        assert_eq!(selected.len(), words);
                        assert!(
                            selected
                                .iter()
                                .enumerate()
                                .all(|(i, &(p, _))| p as usize == i)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn full_width_hashes_strands_and_nested_densities_agree_at_k15_and_k31() {
        let mut state = 0x9623_0795_59;
        for k in [15, 31] {
            let sequence = generated_sequence(4099, &mut state);
            let packed = PackedSeqVec::from_ascii(&sequence);
            let hasher = <NtHasher>::new(k);
            let scalar_hashes: Vec<_> = hasher.hash_kmers_scalar(packed.as_slice()).collect();
            assert_eq!(
                scalar_hashes,
                hasher.hash_kmers_simd(packed.as_slice(), 1).collect()
            );
            for density in [0.005, 0.025, 0.5] {
                let selected = minimizer::universal_minimizers(&sequence, k, density).unwrap();
                assert_eq!(selected, scalar_reference(&sequence, k, density));
                let mut mirrored =
                    minimizer::universal_minimizers(&reverse_complement(&sequence), k, density)
                        .unwrap();
                mirrored
                    .iter_mut()
                    .for_each(|(p, _)| *p = (sequence.len() - k) as u32 - *p);
                mirrored.reverse();
                assert_eq!(selected, mirrored);
            }
            let low = minimizer::universal_minimizers(&sequence, k, 0.005).unwrap();
            let high = minimizer::universal_minimizers(&sequence, k, 0.025).unwrap();
            assert!(!low.is_empty());
            assert!(low.iter().all(|record| high.binary_search(record).is_ok()));
        }
    }

    #[test]
    fn hpc_and_ambiguous_segments_preserve_raw_coordinates_and_repeated_occurrences() {
        let raw = b"aaacccgggtttNaaacccgggttt";
        let mut cfg = config(3, 1.0);
        cfg.homopolymer_compression = true;
        let original = minimizer::sketch_metamdbg_unfiltered(raw, 42, cfg);
        let compressed = minimizer::sketch_metamdbg_native_positions(raw, 42, cfg);
        let acg = canonical_word(b"ACG");
        assert_eq!(original.read_id, 42);
        assert_eq!(
            records(&original),
            vec![
                vec![(0, 9, acg), (3, 12, acg)],
                vec![(13, 22, acg), (16, 25, acg)]
            ]
        );
        assert_eq!(
            records(&compressed),
            vec![
                vec![(0, 3, acg), (1, 4, acg)],
                vec![(5, 8, acg), (6, 9, acg)]
            ]
        );
        assert_eq!(
            records(&minimizer::sketch(raw, 42, cfg)),
            records(&original)
        );
    }

    #[test]
    fn admission_hash_collisions_do_not_merge_distinct_dna_tokens() {
        // Deterministically found collision in the pinned canonical 32-bit hasher.
        // The threshold boundary also checks the strict full-width comparison.
        let words: [&[u8]; 2] = [
            b"CCCCCATCATCATACCTCTGATGTCCCGACC",
            b"AGCCTGAGTTTCCCCGAGTTACCTGTCCGCA",
        ];
        let hasher = <NtHasher>::new(31);
        let hash = 3_942_162_612;
        let mut selected_tokens = Vec::new();
        for word in words {
            let packed = PackedSeqVec::from_ascii(word);
            assert_eq!(hasher.hash_seq(packed.as_slice()), hash);
            let excluded_density = f64::from(hash) / 4_294_967_296.0;
            assert!(
                minimizer::universal_minimizers(word, 31, excluded_density)
                    .unwrap()
                    .is_empty()
            );
            let included_density = (f64::from(hash) + 0.5) / 4_294_967_296.0;
            let selected = minimizer::universal_minimizers(word, 31, included_density).unwrap();
            assert_eq!(selected, vec![(0, canonical_word(word))]);
            selected_tokens.push(selected[0].1);
        }
        assert_ne!(selected_tokens[0], selected_tokens[1]);
        assert!(
            selected_tokens
                .iter()
                .all(|&token| token > u64::from(u32::MAX))
        );
    }

    #[test]
    fn historical_json_preserves_murmur_and_explicit_windows() {
        let native: SketchConfig = serde_json::from_str(
            r#"{"k":15,"density":1.0,"homopolymer_compression":false,"window_size":null}"#,
        )
        .unwrap();
        assert_eq!(native.density_selector, DensitySelector::NativeMurmur);
        assert!(!native.is_simd_profile());
        let mut state = 4711;
        let sequence = generated_sequence(511, &mut state);
        let native_selected = minimizer::sketch_metamdbg_unfiltered(&sequence, 0, native);
        assert_eq!(
            native_selected.segments[0]
                .iter()
                .map(|m| m.start)
                .collect::<Vec<_>>(),
            (1..(sequence.len() - native.k) as u32).collect::<Vec<_>>()
        );

        let windowed: SketchConfig = serde_json::from_str(
            r#"{"k":15,"density":0.005,"homopolymer_compression":false,"window_size":9}"#,
        )
        .unwrap();
        assert_eq!(windowed.density_selector, DensitySelector::NativeMurmur);
        assert!(windowed.is_simd_profile());
        assert!(!windowed.is_universal());
        let packed = PackedSeqVec::from_ascii(&sequence);
        let mut positions = Vec::new();
        let mut expected: Vec<_> = simd_minimizers::canonical_minimizers(15, 9)
            .run_scalar(packed.as_slice(), &mut positions)
            .pos_and_values_u64()
            .collect();
        expected.sort_unstable_by_key(|&(position, _)| position);
        expected.dedup_by_key(|record| record.0);
        let actual = minimizer::sketch_metamdbg_unfiltered(&sequence, 0, windowed);
        assert_eq!(
            actual
                .segments
                .iter()
                .flatten()
                .map(|m| (m.start, m.token))
                .collect::<Vec<_>>(),
            expected
        );
        let same_window = SketchConfig {
            density_selector: DensitySelector::SimdNtHash,
            ..windowed
        };
        assert!(!same_window.is_universal());
        assert_eq!(
            records(&actual),
            records(&minimizer::sketch_metamdbg_unfiltered(
                &sequence,
                0,
                same_window
            ))
        );
    }

    #[test]
    fn universal_entry_point_rejects_invalid_dna_and_parameters() {
        assert!(minimizer::universal_minimizers(b"ACNT", 3, 0.005).is_err());
        for k in [0, 1, 2, 4, 32, 33] {
            assert!(minimizer::universal_minimizers(b"ACGT", k, 0.005).is_err());
        }
        for density in [0.0, -0.5, 1.1, f64::NAN, f64::INFINITY] {
            assert!(minimizer::universal_minimizers(b"ACGT", 3, density).is_err());
        }
    }
}

#[cfg(test)]
mod murmur3_tests {
    use std::io::Cursor;
    use crate::minimizer::{self, DensitySelector, SketchConfig};

    fn config(k: usize, density: f64) -> SketchConfig {
        SketchConfig {
            k,
            density,
            homopolymer_compression: false,
            window_size: None,
            density_selector: DensitySelector::Murmur3,
        }
    }

    fn reverse_complement(sequence: &[u8]) -> Vec<u8> {
        sequence
            .iter()
            .rev()
            .map(|base| match base.to_ascii_uppercase() {
                b'A' => b'T',
                b'C' => b'G',
                b'G' => b'C',
                b'T' => b'A',
                _ => panic!("invalid fixture base"),
            })
            .collect()
    }

    fn canonical_word(sequence: &[u8]) -> u64 {
        fn pack(sequence: &[u8]) -> u64 {
            sequence.iter().fold(0, |word, base| {
                (word << 2)
                    | match base.to_ascii_uppercase() {
                        b'A' => 0,
                        b'C' => 1,
                        b'T' => 2,
                        b'G' => 3,
                        _ => panic!("invalid fixture base"),
                    }
            })
        }
        pack(sequence).min(pack(&reverse_complement(sequence)))
    }

    fn reference_hash(word: u64) -> u64 {
        // Independently implemented general Murmur3 crate, not the production
        // eight-byte specialization or integer-threshold implementation.
        murmur3::murmur3_x64_128(&mut Cursor::new(word.to_le_bytes()), 42).unwrap() as u64
    }

    fn reference(sequence: &[u8], k: usize, density: f64) -> Vec<(u32, u64)> {
        if sequence.len() < k + 2 {
            return Vec::new();
        }
        let bound = (density as f32 as f64) * u64::MAX as f64;
        (1..sequence.len() - k)
            .filter_map(|position| {
                let token = canonical_word(&sequence[position..position + k]);
                ((reference_hash(token) as f64) < bound).then_some((position as u32, token))
            })
            .collect()
    }

    fn generated(length: usize, seed: &mut u64) -> Vec<u8> {
        (0..length)
            .map(|_| {
                *seed ^= *seed << 13;
                *seed ^= *seed >> 7;
                *seed ^= *seed << 17;
                b"ACGT"[(*seed >> 24) as usize & 3]
            })
            .collect()
    }

    #[test]
    fn murmur_words_and_admission_match_independent_full_hash_reference() {
        let mut seed = 971;
        for k in [3, 15, 17, 31] {
            for length in [0, k - 1, k, k + 1, k + 2, k + 7, 127, 1024] {
                let sequence = generated(length, &mut seed);
                for density in [1e-12, 0.005, 0.025, 0.5, 1.0] {
                    assert_eq!(
                        minimizer::murmur3_minimizers(&sequence, k, density).unwrap(),
                        reference(&sequence, k, density),
                        "k{k}, length{length}, density{density}"
                    );
                }
            }
        }
    }

    #[test]
    fn native_f32_density_bound_is_preserved_at_hash_derived_thresholds() {
        let mut seed = 1029;
        for _ in 0..200 {
            let word = generated(15, &mut seed);
            let token = canonical_word(&word);
            let hash = reference_hash(token);
            assert_eq!(minimizer::metamdbg_hash(token), hash);
            let density = (hash as f64 / u64::MAX as f64) as f32;
            let sequence = [b"A".as_slice(), &word, b"C".as_slice()].concat();
            for d in [density.next_down(), density, density.next_up()] {
                if d > 0.0 && d <= 1.0 {
                    assert_eq!(
                        minimizer::murmur3_minimizers(&sequence, 15, d as f64).unwrap(),
                        reference(&sequence, 15, d as f64)
                    );
                }
            }
        }
    }

    #[test]
    fn reversal_nested_densities_and_wide_tokens_preserve_dna_identity() {
        let mut seed = 1087;
        for k in [15, 17, 31] {
            let sequence = generated(4099, &mut seed);
            let low = minimizer::murmur3_minimizers(&sequence, k, 0.005).unwrap();
            let high = minimizer::murmur3_minimizers(&sequence, k, 0.025).unwrap();
            assert!(!low.is_empty());
            assert!(low.iter().all(|record| high.binary_search(record).is_ok()));
            let mut reversed =
                minimizer::murmur3_minimizers(&reverse_complement(&sequence), k, 0.005).unwrap();
            reversed
                .iter_mut()
                .for_each(|(p, _)| *p = (sequence.len() - k) as u32 - *p);
            reversed.reverse();
            assert_eq!(low, reversed);
            if k > 16 {
                assert!(high.iter().any(|&(_, token)| token > u32::MAX as u64));
            }
        }
    }

    #[test]
    fn hpc_ambiguity_coordinates_and_native_endpoint_trimming_are_consistent() {
        let raw = b"aaacccgggtttaaacccgggNaaacccgggtttaaacccggg";
        let mut cfg = config(3, 1.0);
        cfg.homopolymer_compression = true;
        let raw_read = minimizer::sketch_metamdbg_unfiltered(raw, 7, cfg);
        let compressed = minimizer::sketch_metamdbg_native_positions(raw, 7, cfg);
        let flatten = |read: &minimizer::SketchRead| {
            read.segments
                .iter()
                .flatten()
                .map(|m| (m.start, m.end, m.token))
                .collect::<Vec<_>>()
        };
        let tokens = [
            canonical_word(b"CGT"),
            canonical_word(b"GTA"),
            canonical_word(b"TAC"),
        ];
        assert_eq!(raw_read.segments.len(), 2);
        assert_eq!(raw_read.read_id, 7);
        assert_eq!(
            flatten(&raw_read),
            vec![
                (3, 12, tokens[0]),
                (6, 15, tokens[1]),
                (9, 18, tokens[2]),
                (25, 34, tokens[0]),
                (28, 37, tokens[1]),
                (31, 40, tokens[2])
            ]
        );
        assert_eq!(
            flatten(&compressed),
            vec![
                (1, 4, tokens[0]),
                (2, 5, tokens[1]),
                (3, 6, tokens[2]),
                (9, 12, tokens[0]),
                (10, 13, tokens[1]),
                (11, 14, tokens[2])
            ]
        );
    }

    #[test]
    fn native_default_oracle_and_profile_guards_remain_available() {
        let mut seed = 3019;
        let sequence = generated(7001, &mut seed);
        let cfg = config(15, 0.005);
        assert!(cfg.is_universal() && cfg.is_murmur3() && cfg.is_segmented_profile());
        assert!(!cfg.is_simd_profile());
        let modern = minimizer::sketch_metamdbg_unfiltered(&sequence, 0, cfg);
        let legacy = minimizer::sketch_metamdbg_unfiltered(
            &sequence,
            0,
            SketchConfig {
                density_selector: DensitySelector::NativeMurmur,
                ..cfg
            },
        );
        let records = |read: minimizer::SketchRead| {
            read.segments
                .into_iter()
                .flatten()
                .map(|m| (m.start, m.end, m.token))
                .collect::<Vec<_>>()
        };
        assert_eq!(records(modern), records(legacy));
        assert!(minimizer::murmur3_minimizers(b"ACNT", 3, 0.005).is_err());
        for density in [0.0, -0.1, 1.1, f64::NAN, f64::INFINITY] {
            assert!(minimizer::murmur3_minimizers(b"ACGT", 3, density).is_err());
        }
    }
}
