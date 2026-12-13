//! Native minimizer-contig processing before nucleotide reconstruction.
//!
//! Pinned reference: metaMDBG 62951a74. Final nucleotide ANI classification is
//! deliberately handled separately by the requested TurboANI implementation.
use crate::graph::{canonical, token_hash};
use crate::metamdbg::MetaContig;
use crate::metamdbg_basespace::{BaseSpaceConfig, ReadPlacement, recruit_prepared};
use crate::store::ReadStore;
use anyhow::{Result, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

/// Exact mapper spelling after pre-base processing, including any retained
/// circular context. Consumers must not append source_k context again.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreparedContig {
    pub tokens: Vec<u64>,
    pub circular: bool,
    pub original_path: usize,
    pub minimizer_start: usize,
    pub minimizer_end: usize,
    pub source_k: usize,
    pub extend_left: bool,
    pub extend_right: bool,
}

#[derive(Clone, Debug)]
pub struct PostprocessConfig {
    pub last_k: usize,
    pub density: f64,
    pub memory_gb: usize,
    pub batch_bases: usize,
}

/// Native unitig_data.txt.init.k5 and kminmerData_abundance_init_k5 inputs.
/// These refer to the first+1 pass, not the final graph or its refinements.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InitialRepeatData {
    pub k: usize,
    pub unitigs: Vec<Vec<u64>>,
    pub key_abundances: crate::metamdbg_keys::KeyTable,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct PostprocessStats {
    pub input_contigs: usize,
    pub archived_contigs_removed: usize,
    pub overlap_trimmed_contigs: usize,
    pub overlap_removed_contigs: usize,
    /// Legacy compatibility counters; native overlap cleanup does not perform
    /// source-cycle normalization or annotation vetoes, so these remain zero.
    pub graph_circles_normalized: usize,
    pub graph_circular_context_tokens_removed: usize,
    pub graph_circular_closures_invalidated: usize,
    pub repeat_split_contigs: usize,
    pub output_contigs: usize,
}

#[derive(Clone, Debug)]
pub struct PostprocessResult {
    pub contigs: Vec<PreparedContig>,
    pub stats: PostprocessStats,
}

fn exported(contig: &MetaContig, original_path: usize) -> PreparedContig {
    let mut tokens = contig.tokens.clone();
    if contig.circular && !contig.tokens.is_empty() {
        tokens.extend((0..contig.source_k).map(|i| contig.tokens[i % contig.tokens.len()]));
    }
    PreparedContig {
        minimizer_end: tokens.len(),
        tokens,
        circular: contig.circular,
        original_path,
        minimizer_start: 0,
        source_k: contig.source_k,
        extend_left: contig.extend_left,
        extend_right: contig.extend_right,
    }
}

fn slice(contig: &PreparedContig, start: usize, end: usize) -> PreparedContig {
    PreparedContig {
        tokens: contig.tokens[start..end].to_vec(),
        circular: contig.circular,
        original_path: contig.original_path,
        minimizer_start: contig.minimizer_start + start,
        minimizer_end: contig.minimizer_start + end,
        source_k: contig.source_k,
        extend_left: contig.extend_left && start == 0,
        extend_right: contig.extend_right && end == contig.tokens.len(),
    }
}

fn pair(a: u64, b: u64) -> ((u64, u64), bool) {
    if a <= b {
        ((a, b), false)
    } else {
        ((b, a), true)
    }
}

#[derive(Clone, Copy)]
struct PairPosition {
    target: usize,
    position: usize,
    reverse: bool,
}
#[derive(Clone, Copy)]
struct Anchor {
    reference: usize,
    query: usize,
    reverse: bool,
}

/// Active DerepSmallContigs uses the same twenty-point anchor score, but
/// requires three anchors, has no nucleotide-distance/overhang penalty, and
/// compares its match count to the QUERY'S ADJACENT-PAIR count.
fn archive_chain_matches(anchors: &[Anchor]) -> usize {
    if anchors.is_empty() {
        return 0;
    }
    let mut scores = vec![20f32; anchors.len()];
    let mut parents = vec![None; anchors.len()];
    for (i, a) in anchors.iter().enumerate() {
        let mut best = 0f32;
        for j in (i.saturating_sub(10)..i).rev() {
            let b = anchors[j];
            if a.reference == b.reference || a.query == b.query || a.reverse != b.reverse {
                continue;
            }
            let dr = a.reference as i64 - b.reference as i64;
            let dq = if a.reverse {
                b.query as i64 - a.query as i64
            } else {
                a.query as i64 - b.query as i64
            };
            if dr <= 0 || dq < 0 || (dr - dq).abs() > 100 {
                continue;
            }
            let score = scores[j] + 20.0 - (dr - dq).abs() as f32;
            if score > best {
                best = score;
                parents[i] = Some(j);
            }
        }
        if parents[i].is_some() {
            scores[i] = best;
        }
    }
    let mut best = 0;
    for i in 1..scores.len() {
        if scores[i] > scores[best] {
            best = i;
        }
    }
    let mut count = 1;
    while let Some(j) = parents[best] {
        count += 1;
        best = j;
    }
    if count >= 3 { count } else { 0 }
}

/// Merge lower-k archives against only final long-contig pair anchors. Native
/// retained archives become linear; archives are not compared to one another.
pub fn dereplicate_short(contigs: &[MetaContig], last_k: usize) -> Vec<PreparedContig> {
    let mut archives: Vec<_> = contigs
        .iter()
        .enumerate()
        .filter(|(_, c)| c.source_k < last_k)
        .map(|(i, c)| exported(c, i))
        .collect();
    archives.sort_by_key(|c| c.source_k);
    let long: Vec<_> = contigs
        .iter()
        .enumerate()
        .filter(|(_, c)| c.source_k == last_k)
        .map(|(i, c)| exported(c, i))
        .collect();
    merge_short_archives(archives, long)
}

pub fn merge_short_archives(
    archives: Vec<PreparedContig>,
    long: Vec<PreparedContig>,
) -> Vec<PreparedContig> {
    let mut index: HashMap<(u64, u64), Vec<PairPosition>> = HashMap::new();
    for (target, c) in long.iter().enumerate() {
        for (position, w) in c.tokens.windows(2).enumerate() {
            let (key, reverse) = pair(w[0], w[1]);
            index.entry(key).or_default().push(PairPosition {
                target,
                position,
                reverse,
            });
        }
    }
    let mut retained: Vec<_> = archives
        .into_par_iter()
        .filter_map(|mut c| {
            let mut by_target: HashMap<usize, Vec<Anchor>> = HashMap::new();
            for (query, w) in c.tokens.windows(2).enumerate() {
                let (key, reverse) = pair(w[0], w[1]);
                if let Some(positions) = index.get(&key) {
                    for p in positions {
                        by_target.entry(p.target).or_default().push(Anchor {
                            reference: p.position,
                            query,
                            reverse: p.reverse != reverse,
                        });
                    }
                }
            }
            let mut best = 0;
            for anchors in by_target.values_mut() {
                anchors.sort_by_key(|a| (a.reference, a.query));
                best = best.max(archive_chain_matches(anchors));
            }
            if best > 0 && c.tokens.len().saturating_sub(1).saturating_sub(best) <= 3 {
                None
            } else {
                c.circular = false;
                Some(c)
            }
        })
        .collect();
    retained.extend(long);
    retained
}

fn word_hash(word: &[u64]) -> u64 {
    if word.iter().cmp(word.iter().rev()).is_gt() {
        token_hash(word.iter().rev().copied(), word.len())
    } else {
        token_hash(word.iter().copied(), word.len())
    }
}
fn same_word(a: &[u64], b: &[u64]) -> bool {
    a == b || a.iter().eq(b.iter().rev())
}

fn border_length(tokens: &[u64]) -> usize {
    if tokens.is_empty() {
        return 0;
    }
    let mut lps = vec![0; tokens.len()];
    for i in 1..tokens.len() {
        let mut j = lps[i - 1];
        while j > 0 && tokens[i] != tokens[j] {
            j = lps[j - 1];
        }
        if tokens[i] == tokens[j] {
            j += 1;
        }
        lps[i] = j;
    }
    let border = lps[tokens.len() - 1];
    // Pinned longestPrefixSuffix halves an overlapping border once. This is
    // deliberately integer division, rather than repeatedly finding a shorter
    // border: multiply wrapped circles can therefore retain closing context.
    if border > tokens.len() / 2 {
        border / 2
    } else {
        border
    }
}

fn end_overlap(anchors: &[(usize, usize)], last_word: usize, left: bool) -> usize {
    let mut best = 0;
    if left {
        for (i, &(r, q)) in anchors.iter().enumerate() {
            if r != 0 {
                break;
            }
            let (mut current_r, mut current_q, mut count) = (r, q, 1);
            for &(nr, nq) in &anchors[i + 1..] {
                if nr - current_r > 1 {
                    break;
                }
                if nr == current_r + 1 && nq.abs_diff(current_q) == 1 {
                    current_r = nr;
                    current_q = nq;
                    count += 1;
                }
            }
            best = best.max(count);
        }
    } else {
        for i in (0..anchors.len()).rev() {
            let (r, q) = anchors[i];
            if r != last_word {
                break;
            }
            let (mut current_r, mut current_q, mut count) = (r, q, 1);
            for &(nr, nq) in anchors[..i].iter().rev() {
                if current_r - nr > 1 {
                    break;
                }
                if nr + 1 == current_r && nq.abs_diff(current_q) == 1 {
                    current_r = nr;
                    current_q = nq;
                    count += 1;
                }
            }
            best = best.max(count);
        }
    }
    best
}

/// Active native OverlapRemover2 cleanup. Circular and linear paths both use
/// the pinned longest-prefix/suffix rule, including its one-time half-border
/// adjustment for multiply wrapped spellings. Source-cycle metadata does not
/// override the selected token spelling or circular annotation.
pub fn remove_overlaps(contigs: &[PreparedContig], word_k: usize) -> Vec<PreparedContig> {
    assert!(word_k > 0);
    let mut index: HashMap<u64, Vec<(usize, usize)>> = HashMap::new();
    for (i, c) in contigs.iter().enumerate() {
        for (position, w) in c.tokens.windows(word_k).enumerate() {
            index.entry(word_hash(w)).or_default().push((i, position));
        }
    }
    let processed: Vec<_> = contigs
        .par_iter()
        .enumerate()
        .map(|(id, original)| {
            let mut c = original.clone();
            loop {
                let mut anchors: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
                for (r, w) in c.tokens.windows(word_k).enumerate() {
                    if let Some(hits) = index.get(&word_hash(w)) {
                        for &(target, q) in hits {
                            if target == id || contigs[target].tokens.len() < c.tokens.len() {
                                continue;
                            }
                            if same_word(w, &contigs[target].tokens[q..q + word_k]) {
                                anchors.entry(target).or_default().push((r, q));
                            }
                        }
                    }
                }
                let (mut left, mut right) = (0, 0);
                for a in anchors.values_mut() {
                    a.sort_unstable();
                    left = left.max(end_overlap(a, c.tokens.len() - word_k, true));
                    right = right.max(end_overlap(a, c.tokens.len() - word_k, false));
                }
                if left == 0 && right == 0 {
                    break;
                }
                let left = if left > 0 { left + word_k - 1 } else { 0 };
                let right = if right > 0 { right + word_k - 1 } else { 0 };
                if left + right >= c.tokens.len() {
                    return None;
                }
                let end = c.tokens.len() - right;
                if left >= end || end - left <= word_k + 1 {
                    return None;
                }
                c = slice(&c, left, end);
            }
            let remove = border_length(&c.tokens).saturating_sub(1);
            if remove > 0 {
                c = slice(&c, 0, c.tokens.len() - remove);
            }
            (!c.tokens.is_empty()).then_some(c)
        })
        .collect();
    processed.into_iter().flatten().collect()
}

#[derive(Clone, Debug)]
struct Fragment {
    start: usize,
    end: usize,
    coverage: f32,
}

fn fragment_contig(
    c: &PreparedContig,
    initial: &InitialRepeatData,
    unitig_index: &HashMap<Vec<u64>, usize>,
) -> Vec<Fragment> {
    let words: Vec<_> = c
        .tokens
        .windows(initial.k)
        .map(|w| canonical(w).0)
        .collect();
    let mut fragments = Vec::new();
    let mut previous = None;
    let mut start = 0;
    for (i, key) in words.iter().enumerate() {
        let label = unitig_index.get(key).copied();
        if label != previous || i + 1 == words.len() {
            previous = label;
            if i == 0 {
                continue;
            }
            // The final word is absorbed in the preceding fragment even
            // when it changes label. This is the active upstream condition.
            let end = if i + 1 == words.len() { i } else { i - 1 };
            let sum: f64 = words[start..=end]
                .iter()
                .map(|w| {
                    initial
                        .key_abundances
                        .get(w)
                        .copied()
                        .filter(|&a| a > 1)
                        .unwrap_or(1) as f64
                })
                .sum();
            fragments.push(Fragment {
                start,
                end,
                coverage: (sum / (end - start + 1) as f64) as f32,
            });
            start = i;
        }
    }
    fragments
}

fn bridges(fragments: &[Fragment], placements: &[&ReadPlacement]) -> HashSet<(usize, usize)> {
    let mut result = HashSet::new();
    for p in placements {
        let mapped: Vec<_> = fragments
            .iter()
            .enumerate()
            .filter_map(|(i, f)| {
                ((p.contig_start < f.start && p.contig_end > f.end)
                    || (p.contig_start > f.start && p.contig_start < f.end)
                    || (p.contig_end > f.start && p.contig_end < f.end))
                    .then_some(i)
            })
            .collect();
        for (offset, &a) in mapped.iter().enumerate() {
            for &b in &mapped[offset + 1..] {
                result.insert((a, b));
            }
        }
    }
    result
}

fn next_fragment(
    fragments: &[Fragment],
    chosen: &[usize],
    coverage: f64,
    forward: bool,
    bridging: &HashSet<(usize, usize)>,
) -> Option<usize> {
    let latest = *chosen.last().expect("nonempty fragment path");
    let cutoff = (coverage * 2.0) as f32;
    for &source in chosen.iter().rev() {
        if forward {
            for (next, f) in fragments.iter().enumerate().skip(latest + 1) {
                if f.coverage >= cutoff {
                    continue;
                }
                if source + 1 == next || bridging.contains(&(source.min(next), source.max(next))) {
                    return Some(next);
                }
            }
        } else {
            for next in (0..latest).rev() {
                if fragments[next].coverage >= cutoff {
                    continue;
                }
                if next + 1 == source || bridging.contains(&(source.min(next), source.max(next))) {
                    return Some(next);
                }
            }
        }
    }
    None
}

fn fragment_direction(
    source: usize,
    fragments: &[Fragment],
    coverage: &mut f64,
    original: f64,
    forward: bool,
    bridging: &HashSet<(usize, usize)>,
) -> Option<usize> {
    let mut chosen = vec![source];
    while let Some(next) = next_fragment(fragments, &chosen, *coverage, forward, bridging) {
        let next_cov = fragments[next].coverage as f64;
        if next_cov > *coverage && next_cov < original * 1.5 {
            *coverage = next_cov;
            return None;
        }
        chosen.push(next);
    }
    chosen.last().copied()
}

/// Active RepeatRemover's unitig-identity fragments, initial-key mean depth,
/// strict placement intersection, >=10kb seed fragments and coverage paths.
pub fn remove_repeats(
    contigs: &[PreparedContig],
    initial: &InitialRepeatData,
    placements: &[ReadPlacement],
    density: f64,
) -> Vec<PreparedContig> {
    remove_repeats_impl(
        contigs.par_iter().map(Cow::Borrowed).enumerate(),
        initial,
        placements,
        density,
    )
}

fn remove_repeats_owned(
    contigs: Vec<PreparedContig>,
    initial: &InitialRepeatData,
    placements: &[ReadPlacement],
    density: f64,
) -> Vec<PreparedContig> {
    remove_repeats_impl(
        contigs.into_par_iter().map(Cow::Owned).enumerate(),
        initial,
        placements,
        density,
    )
}

fn remove_repeats_impl<'a>(
    contigs: impl IndexedParallelIterator<Item = (usize, Cow<'a, PreparedContig>)>,
    initial: &InitialRepeatData,
    placements: &[ReadPlacement],
    density: f64,
) -> Vec<PreparedContig> {
    assert!(initial.k > 0 && density > 0.0);
    let mut unitig_index = HashMap::new();
    for (id, tokens) in initial.unitigs.iter().enumerate() {
        for w in tokens.windows(initial.k) {
            unitig_index.insert(canonical(w).0, id);
        }
    }
    let mut by_contig: HashMap<usize, Vec<&ReadPlacement>> = HashMap::new();
    for p in placements {
        by_contig.entry(p.contig_id).or_default().push(p);
    }
    let result: Vec<Vec<_>> = contigs
        .map(|(id, c)| {
            if c.circular {
                return vec![c.into_owned()];
            }
            let fragments = fragment_contig(&c, initial, &unitig_index);
            let Some(reads) = by_contig.get(&id).filter(|r| !r.is_empty()) else {
                return vec![c.into_owned()];
            };
            if fragments.is_empty() {
                return vec![c.into_owned()];
            }
            let bridging = bridges(&fragments, reads);
            let mut paths = Vec::new();
            for (source, f) in fragments.iter().enumerate() {
                if (f.end - f.start + 1) as f32 / (density as f32) < 10000.0 {
                    continue;
                }
                let original = f.coverage as f64;
                let mut coverage = original;
                loop {
                    let old = coverage;
                    let end = fragment_direction(
                        source,
                        &fragments,
                        &mut coverage,
                        original,
                        true,
                        &bridging,
                    );
                    let start = fragment_direction(
                        source,
                        &fragments,
                        &mut coverage,
                        original,
                        false,
                        &bridging,
                    );
                    if old == coverage {
                        paths.push((
                            start.expect("stable left coverage"),
                            end.expect("stable right coverage"),
                        ));
                        break;
                    }
                }
            }
            paths.sort_unstable_by_key(|&(a, b)| b - a);
            let mut labels = vec![None; fragments.len()];
            for (id, &(start, end)) in paths.iter().enumerate() {
                for label in &mut labels[start..=end] {
                    if label.is_none() {
                        *label = Some(id);
                    }
                }
            }
            let mut ranges = Vec::new();
            let mut start = 0;
            for i in 1..=fragments.len() {
                if i == fragments.len() || labels[i] != labels[i - 1] {
                    let end = fragments[i - 1].end + initial.k;
                    ranges.push((start, end));
                    if i < fragments.len() {
                        start = fragments[i].start;
                    }
                }
            }
            if ranges.as_slice() == [(0, c.tokens.len())] {
                // The unsplit spelling is already owned by the production
                // path. Preserve slice's metadata normalization without a
                // second complete token vector.
                let mut unchanged = c.into_owned();
                unchanged.minimizer_end = unchanged.minimizer_start + unchanged.tokens.len();
                return vec![unchanged];
            }
            let split = ranges.len() > 1;
            ranges
                .into_iter()
                .map(|(start, end)| {
                    let mut part = slice(&c, start, end);
                    if split {
                        part.circular = false;
                    }
                    part
                })
                .collect()
        })
        .collect();
    drop((unitig_index, by_contig));
    result.into_iter().flatten().collect()
}

pub fn prepare(
    contigs: &[MetaContig],
    initial: &InitialRepeatData,
    store: &ReadStore,
    config: &PostprocessConfig,
) -> Result<PostprocessResult> {
    ensure!(
        initial.k >= 3
            && config.last_k >= initial.k
            && config.memory_gb > 0
            && config.batch_bases > 0
            && config.density.is_finite()
            && config.density > 0.0,
        "invalid native postprocessing configuration"
    );
    let mut stats = PostprocessStats {
        input_contigs: contigs.len(),
        ..Default::default()
    };
    let merged = dereplicate_short(contigs, config.last_k);
    stats.archived_contigs_removed = contigs.len() - merged.len();
    // Follow active OverlapRemover2 for all token spellings. In particular,
    // do not replace its self-border rule with source-cycle normalization.
    let trimmed = remove_overlaps(&merged, initial.k - 2);
    stats.overlap_removed_contigs = merged.len() - trimmed.len();
    drop(merged);
    stats.overlap_trimmed_contigs = trimmed
        .iter()
        .filter(|c| {
            let original = &contigs[c.original_path];
            c.minimizer_start != 0
                || c.tokens.len()
                    != original.tokens.len()
                        + if original.circular {
                            original.source_k
                        } else {
                            0
                        }
        })
        .count();
    let placements = recruit_prepared(
        &trimmed,
        store,
        &BaseSpaceConfig {
            memory_gb: config.memory_gb,
            batch_bases: config.batch_bases,
            min_contig_length: 50,
            nanopore: false,
            density: config.density,
        },
    )?;
    let trimmed_count = trimmed.len();
    let result = remove_repeats_owned(trimmed, initial, &placements, config.density);
    drop(placements);
    stats.repeat_split_contigs = result.len().saturating_sub(trimmed_count);
    stats.output_contigs = result.len();
    Ok(PostprocessResult {
        contigs: result,
        stats,
    })
}
