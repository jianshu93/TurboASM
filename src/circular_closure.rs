//! Short closing context certified by the complete selected graph walk.
//!
//! Exact terminal equality alone is insufficient: a natural terminal repeat
//! must not shorten a circle. A full selected C+1 anchor word must additionally
//! identify one unambiguous raw-base span. Varying complete spans can constrain
//! an existing mapper proposal only when it retains the whole selected word.
//! C is never reduced to a primitive token period.
use crate::minimizer::SketchConfig;
use crate::store::ReadStore;
use std::collections::HashMap;
use std::sync::Mutex;

const MIN_OVERLAP: usize = 15;
const MAX_MATCH_WORK: usize = 32_000_000;
const MAX_WITNESSED_SPANS: usize = 256;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum ClosureEvidence {
    NoMatch,
    Exact {
        span: usize,
        overlap: usize,
    },
    SpanOnly {
        span: usize,
    },
    /// Complete full-C matches were scanned, but their raw-base spans vary.
    /// These are proposal constraints, never an exact-border certificate.
    SpanVariation {
        spans: Vec<usize>,
    },
    Unresolved,
}

#[derive(Clone, Copy, Debug)]
struct RawAnchor {
    token: u64,
    start: usize,
}

fn prefix_function(tokens: &[u64]) -> Vec<usize> {
    let mut prefix = vec![0; tokens.len()];
    for i in 1..tokens.len() {
        let mut j = prefix[i - 1];
        while j > 0 && tokens[i] != tokens[j] {
            j = prefix[j - 1];
        }
        if tokens[i] == tokens[j] {
            j += 1;
        }
        prefix[i] = j;
    }
    prefix
}

/// KMP searches a doubled candidate word without copying its rotations.
fn rotation_matches(word: &[RawAnchor], cycle: &[u64], prefix: &[usize], reverse: bool) -> bool {
    let mut matched = 0;
    for i in 0..word.len().saturating_mul(2).saturating_sub(1) {
        let position = i % word.len();
        let token = word[if reverse {
            word.len() - 1 - position
        } else {
            position
        }]
        .token;
        while matched > 0 && cycle[matched] != token {
            matched = prefix[matched - 1];
        }
        if cycle[matched] == token {
            matched += 1;
        }
        if matched == cycle.len() {
            return true;
        }
    }
    false
}

fn inspect_anchors_with_budget(
    sequence: &[u8],
    cycle: &[u64],
    segments: &[Vec<RawAnchor>],
    maximum_work: usize,
) -> ClosureEvidence {
    if cycle.is_empty() {
        return ClosureEvidence::NoMatch;
    }
    let Some(window_length) = cycle.len().checked_add(1) else {
        return ClosureEvidence::Unresolved;
    };
    if segments.iter().all(|segment| segment.len() < window_length) {
        return ClosureEvidence::NoMatch;
    }
    let Some(mut remaining_work) = maximum_work.checked_sub(cycle.len()) else {
        return ClosureEvidence::Unresolved;
    };
    let prefix = prefix_function(cycle);
    let mut spans = Vec::new();
    for segment in segments {
        if segment.len() < window_length {
            continue;
        }
        for window in segment.windows(window_length) {
            if window[0].token != window[cycle.len()].token {
                continue;
            }
            let Some(span) = window[cycle.len()].start.checked_sub(window[0].start) else {
                return ClosureEvidence::Unresolved;
            };
            if span == 0 || span > sequence.len() {
                continue;
            }
            // Only a full scan establishes the complete witnessed span set.
            // Budget exhaustion cannot certify a partial scan's distances.
            let Some(work) = cycle.len().checked_mul(8) else {
                return ClosureEvidence::Unresolved;
            };
            let Some(left) = remaining_work.checked_sub(work) else {
                return ClosureEvidence::Unresolved;
            };
            remaining_work = left;
            let word = &window[..cycle.len()];
            if !rotation_matches(word, cycle, &prefix, false)
                && !rotation_matches(word, cycle, &prefix, true)
            {
                continue;
            }
            if let Err(position) = spans.binary_search(&span) {
                if spans.len() == MAX_WITNESSED_SPANS {
                    return ClosureEvidence::Unresolved;
                }
                spans.insert(position, span);
            }
        }
    }
    let Some(&span) = spans.first() else {
        return ClosureEvidence::NoMatch;
    };
    if spans.len() > 1 {
        return ClosureEvidence::SpanVariation { spans };
    }
    let overlap = sequence.len() - span;
    if overlap >= MIN_OVERLAP && sequence[..overlap] == sequence[span..] {
        ClosureEvidence::Exact { span, overlap }
    } else {
        ClosureEvidence::SpanOnly { span }
    }
}

fn raw_anchors(
    sequence: &[u8],
    store: &ReadStore,
    config: SketchConfig,
) -> Option<Vec<Vec<RawAnchor>>> {
    let sketch = store.resketch(sequence, 0, config);
    let compressed_positions = store.uses_native_positions() && config.homopolymer_compression;
    let mut raw_cursor = 0;
    let mut run_index = 0;
    let mut segments = Vec::with_capacity(sketch.segments.len());
    for segment in sketch.segments {
        let mut output = Vec::with_capacity(segment.len());
        for anchor in segment {
            let position = anchor.start as usize;
            let raw_start = if compressed_positions {
                if position < run_index {
                    return None;
                }
                while run_index < position {
                    let base = *sequence.get(raw_cursor)?;
                    while raw_cursor < sequence.len() && sequence[raw_cursor] == base {
                        raw_cursor += 1;
                    }
                    run_index += 1;
                }
                raw_cursor
            } else {
                position
            };
            if raw_start >= sequence.len()
                || output
                    .last()
                    .is_some_and(|last: &RawAnchor| last.start >= raw_start)
            {
                return None;
            }
            output.push(RawAnchor {
                token: anchor.token,
                start: raw_start,
            });
        }
        segments.push(output);
    }
    Some(segments)
}

/// The caller must supply the original selected cycle, not a primitive period
/// or the prepared C+1 spelling. Native profile/exclusions remain immutable.
pub(super) fn inspect(
    sequence: &[u8],
    circular: bool,
    selected_cycle: &[u64],
    store: &ReadStore,
    config: SketchConfig,
) -> ClosureEvidence {
    if !circular || selected_cycle.is_empty() {
        return ClosureEvidence::NoMatch;
    }
    let Some(segments) = raw_anchors(sequence, store, config) else {
        return ClosureEvidence::Unresolved;
    };
    inspect_anchors_with_budget(sequence, selected_cycle, &segments, MAX_MATCH_WORK)
}

/// Existing mapper cuts may proceed only without losing selected-token
/// occurrences already observed in the input. This is a preservation veto,
/// not a new trimming certificate or proof of biological repeat copy count.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum LegacyGuard {
    Allowed,
    Veto,
    Unresolved,
}

// Keep one middle period with only enough periodic boundary context for the
// minimizer selection context. Even a16MiB ordinary bacterial circle avoids a48MiB
// triple copy. Bounds include pathological long homopolymer flanks.
const MAX_CYCLIC_INPUT_BASES: usize = 16 * 1024 * 1024;
const MAX_BOUNDARY_BASES: usize = 1024 * 1024;
const MAX_SELECTED_OCCURRENCES: usize = 1_000_000;
const PARALLEL_GUARD_BASES: usize = 256 * 1024;
const PARALLEL_SELECTED_OCCURRENCES: usize = 65536;
// The native resketch has transient packed/coordinate buffers as well as the
// context DNA. Serializing large guards prevents their worst-case buffers
// from multiplying by every Rayon worker; small guards remain parallel.
static LARGE_LEGACY_GUARD: Mutex<()> = Mutex::new(());

fn periodic_flank(sequence: &[u8], config: SketchConfig, reverse: bool) -> Option<Vec<u8>> {
    if sequence.is_empty() {
        return None;
    }
    let required = match config.window_size {
        // A selected k-mer depends on every complete window that can contain
        // it, not merely on the k-mer bases. Preserve a full window on each
        // side, counting HPC runs when compression is enabled. The k-mer
        // component also covers a run merging across the periodic join.
        Some(window) => config.k.checked_add(window.checked_sub(1)?)?,
        None if config.is_nt_hash_universal() => config.k,
        None => config.k.checked_add(2)?,
    };
    let mut flank = Vec::new();
    let mut runs = 0;
    let mut previous = None;
    for offset in 0..MAX_BOUNDARY_BASES {
        let phase = offset % sequence.len();
        let base = sequence[if reverse {
            sequence.len() - 1 - phase
        } else {
            phase
        }];
        if !config.homopolymer_compression || previous != Some(base) {
            runs += 1;
        }
        flank.push(base);
        previous = Some(base);
        if runs >= required {
            if reverse {
                flank.reverse();
            }
            return Some(flank);
        }
    }
    None
}

fn cyclic_anchors(
    sequence: &[u8],
    store: &ReadStore,
    config: SketchConfig,
) -> Option<Vec<RawAnchor>> {
    if sequence.is_empty() || sequence.len() > MAX_CYCLIC_INPUT_BASES {
        return None;
    }
    // A periodic count/rotation check cannot join independently selected
    // segments across an ambiguous base. Linear C+1 inspection already keeps
    // sketch segments separate; fail closed here instead of flattening them.
    if config.is_segmented_profile() && sequence.iter().any(|base| !b"ACGT".contains(base)) {
        return None;
    }
    let left = periodic_flank(sequence, config, true)?;
    let right = periodic_flank(sequence, config, false)?;
    let start = left.len();
    let end = start.checked_add(sequence.len())?;
    let mut context = Vec::with_capacity(end.checked_add(right.len())?);
    context.extend_from_slice(&left);
    context.extend_from_slice(sequence);
    context.extend_from_slice(&right);
    let segments = raw_anchors(&context, store, config)?;
    Some(
        segments
            .into_iter()
            .flatten()
            .filter(|anchor| (start..end).contains(&anchor.start))
            .map(|anchor| RawAnchor {
                token: anchor.token,
                start: anchor.start - start,
            })
            .collect(),
    )
}

fn capped_selected_counts(
    anchors: &[RawAnchor],
    index: &HashMap<u64, usize>,
    maxima: &[usize],
) -> Vec<usize> {
    let mut observed = vec![0; maxima.len()];
    for anchor in anchors {
        if let Some(&position) = index.get(&anchor.token) {
            observed[position] = maxima[position].min(observed[position] + 1);
        }
    }
    observed
}

pub(super) fn legacy_preserves_observed_occurrences(
    original: &[u8],
    retained: &[u8],
    selected_cycle: &[u64],
    store: &ReadStore,
    config: SketchConfig,
) -> LegacyGuard {
    legacy_guard(original, retained, selected_cycle, store, config, false)
}

/// Varying raw spans may constrain an existing approximate mapper proposal,
/// but cannot supply a new cut. The retained length must have been witnessed
/// by a complete C+1 word, and the retained cyclic word must be exactly full C.
pub(super) fn legacy_preserves_witnessed_span(
    original: &[u8],
    retained: &[u8],
    selected_cycle: &[u64],
    witnessed_spans: &[usize],
    store: &ReadStore,
    config: SketchConfig,
) -> LegacyGuard {
    if witnessed_spans.binary_search(&retained.len()).is_err() {
        return LegacyGuard::Veto;
    }
    legacy_guard(original, retained, selected_cycle, store, config, true)
}

fn legacy_guard(
    original: &[u8],
    retained: &[u8],
    selected_cycle: &[u64],
    store: &ReadStore,
    config: SketchConfig,
    require_full_output_word: bool,
) -> LegacyGuard {
    if selected_cycle.is_empty() || selected_cycle.len() > MAX_SELECTED_OCCURRENCES {
        return LegacyGuard::Unresolved;
    }
    let _large_guard = if original.len().max(retained.len()) > PARALLEL_GUARD_BASES
        || selected_cycle.len() > PARALLEL_SELECTED_OCCURRENCES
    {
        match LARGE_LEGACY_GUARD.lock() {
            Ok(guard) => Some(guard),
            Err(_) => return LegacyGuard::Unresolved,
        }
    } else {
        None
    };
    let Some(before) = cyclic_anchors(original, store, config) else {
        return LegacyGuard::Unresolved;
    };
    let Some(after) = cyclic_anchors(retained, store, config) else {
        return LegacyGuard::Unresolved;
    };
    if require_full_output_word {
        if after.len() != selected_cycle.len() {
            return LegacyGuard::Veto;
        }
        let prefix = prefix_function(selected_cycle);
        if !rotation_matches(&after, selected_cycle, &prefix, false)
            && !rotation_matches(&after, selected_cycle, &prefix, true)
        {
            return LegacyGuard::Veto;
        }
    }
    let mut index = HashMap::new();
    let mut maxima = Vec::new();
    for &token in selected_cycle {
        let next = index.len();
        let position = *index.entry(token).or_insert_with(|| {
            maxima.push(0usize);
            next
        });
        maxima[position] += 1;
    }
    let input_counts = capped_selected_counts(&before, &index, &maxima);
    if input_counts.iter().all(|&count| count == 0) {
        return LegacyGuard::Unresolved;
    }
    let output_counts = capped_selected_counts(&after, &index, &maxima);
    if input_counts
        .iter()
        .zip(&output_counts)
        .any(|(before, after)| after < before)
    {
        return LegacyGuard::Veto;
    }
    // When the complete original selected word was observable, preserve its
    // order too. Partial/noisy source evidence needs no magical restoration.
    if before.len() == selected_cycle.len() {
        let prefix = prefix_function(selected_cycle);
        let full_before = rotation_matches(&before, selected_cycle, &prefix, false)
            || rotation_matches(&before, selected_cycle, &prefix, true);
        if full_before
            && (after.len() != selected_cycle.len()
                || (!rotation_matches(&after, selected_cycle, &prefix, false)
                    && !rotation_matches(&after, selected_cycle, &prefix, true)))
        {
            return LegacyGuard::Veto;
        }
    }
    LegacyGuard::Allowed
}
