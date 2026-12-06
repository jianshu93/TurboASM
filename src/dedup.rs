//! Contig classification with TurboANI and directional fragment coverage.
//!
//! ANI and coverage start with reciprocal-filtered quasi-mapping fragments.
//! An omitted terminal remainder is measured by a bounded, anchored nucleotide
//! alignment before it can increase coverage; the complete query denominator is
//! retained. The rest of the reported coverage remains a quasi-mapping estimate.
//! Whole-sequence equality is independently hashed and literally verified once.
//! Every representative is a retained primary, so similarity is never closed
//! transitively. Circular molecules are protected from containment in a larger
//! molecule. Missing ANI, especially for short sequences, is not a deletion rule.

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde::Serialize;
use simd_minimizers::packed_seq::{PackedSeqVec, SeqVec};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct ContigRecord {
    pub id: String,
    pub sequence: Vec<u8>,
    pub coverage: f64,
    pub circular: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ContigClass {
    Primary,
    Alternate,
    Duplicate,
}

#[derive(Debug, Clone, Serialize)]
pub struct ContigClassification {
    pub class: ContigClass,
    /// Index in the original input, always a retained primary contig.
    pub representative: Option<usize>,
    /// TurboANI percentage (0..=100), conservatively limited by measured terminal
    /// identity when terminal coverage is added. Absent for whole equality.
    pub ani: Option<f64>,
    /// Estimated query AF: union of retained ANI fragment boxes and explicitly
    /// paired terminal positions, divided by the complete sequence length.
    /// Literal whole-sequence duplicates instead report 1.0 in both directions.
    pub query_coverage: Option<f64>,
    /// Estimated reference AF from those fragment boxes and terminal paired bases.
    pub reference_coverage: Option<f64>,
    /// 100 only for literal whole-sequence equality; None for estimated ANI/AF.
    /// Terminal-only alignment does not constitute whole-sequence verification.
    pub verification_identity: Option<f64>,
    /// Source of the reported fractions; omitted when no coverage is assigned.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coverage_method: Option<&'static str>,
    pub reason: String,
}

impl ContigClassification {
    pub fn primary(reason: impl Into<String>) -> Self {
        Self {
            class: ContigClass::Primary,
            representative: None,
            ani: None,
            query_coverage: None,
            reference_coverage: None,
            verification_identity: None,
            coverage_method: None,
            reason: reason.into(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DedupConfig {
    pub duplicate_ani: f64,
    pub alternate_ani: f64,
    pub duplicate_fraction: f64,
    pub alternate_fraction: f64,
    pub min_ani_length: usize,
    pub ani_fragment_length: usize,
    /// Library-only TurboANI mapping floor; clamped to the alternate threshold.
    /// The assembly CLI uses the default 97.5% floor.
    pub ani_min_identity: f64,
    /// Library-only requested ANI window; None uses TurboANI's statistical rule.
    /// Explicit values still receive TurboANI's SIMD-compatible span adjustment.
    pub ani_window_size: Option<usize>,
    pub max_candidates_per_contig: usize,
}

impl Default for DedupConfig {
    fn default() -> Self {
        Self {
            duplicate_ani: 99.9,
            alternate_ani: 99.0,
            duplicate_fraction: 0.99,
            alternate_fraction: 0.90,
            min_ani_length: 3000,
            ani_fragment_length: 1000,
            ani_min_identity: 97.5,
            ani_window_size: None,
            max_candidates_per_contig: 64,
        }
    }
}

/// Classify polished sequences without removing any sequence from the input.
///
/// Sparse candidate screening bounds expensive comparisons to at most
/// `max_candidates_per_contig` per contig. Very repetitive or low-complexity
/// candidates can be missed; such sequences remain primary. Exact equal
/// sequences (including reverse complements) bypass candidate screening.
pub fn classify_contigs(
    contigs: &[ContigRecord],
    config: &DedupConfig,
    work_dir: &Path,
) -> Result<Vec<ContigClassification>> {
    validate_config(config)?;
    if contigs.is_empty() {
        return Ok(Vec::new());
    }
    let sequences: Vec<Cow<'_, [u8]>> = contigs
        .par_iter()
        .map(|c| {
            if c.sequence.iter().any(u8::is_ascii_lowercase) {
                Cow::Owned(c.sequence.to_ascii_uppercase())
            } else {
                Cow::Borrowed(c.sequence.as_slice())
            }
        })
        .collect();
    let mut order: Vec<usize> = (0..contigs.len()).collect();
    order.par_sort_unstable_by(|&a, &b| {
        sequences[b]
            .len()
            .cmp(&sequences[a].len())
            .then_with(|| contigs[b].circular.cmp(&contigs[a].circular))
            .then_with(|| contigs[b].coverage.total_cmp(&contigs[a].coverage))
            .then_with(|| contigs[a].id.cmp(&contigs[b].id))
            .then_with(|| a.cmp(&b))
    });
    let (whole_groups, whole_group_count) = whole_sequence_groups(&sequences, &order);
    let candidates = candidate_pairs(&sequences, &order, config.max_candidates_per_contig);
    let pair_count: usize = candidates.iter().map(Vec::len).sum();
    log::debug!(
        "Dereplication: {} contigs, {} sparse candidate pairs (at most {} per query)",
        contigs.len(),
        pair_count,
        config.max_candidates_per_contig
    );

    // Group candidate queries by reference. Each TurboANI call builds one
    // immutable reference index and maps all its candidate queries to it.
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (q, refs) in candidates.iter().enumerate() {
        if sequences[q].len() < config.min_ani_length {
            continue;
        }
        for &r in refs {
            if sequences[r].len() >= config.min_ani_length
                && !(contigs[q].circular && sequences[q].len() != sequences[r].len())
                && !(whole_groups[q].is_some() && whole_groups[q] == whole_groups[r])
            {
                groups.entry(r).or_default().push(q);
            }
        }
    }
    let mut ani_results: HashMap<(usize, usize), FragmentEvidence> = HashMap::new();
    if !groups.is_empty() {
        fs::create_dir_all(work_dir)
            .with_context(|| format!("create dedup work directory {}", work_dir.display()))?;
        let temporary = tempfile::Builder::new()
            .prefix("turboani-")
            .tempdir_in(work_dir)
            .context("create TurboANI temporary sequence directory")?;
        let mut active = HashSet::new();
        for (&r, qs) in &groups {
            active.insert(r);
            active.extend(qs.iter().copied());
        }
        let mut active: Vec<usize> = active.into_iter().collect();
        active.sort_unstable();
        let paths: Vec<PathBuf> = (0..contigs.len())
            .map(|i| temporary.path().join(format!("{i}.fa")))
            .collect();
        active.par_iter().try_for_each(|&i| -> Result<()> {
            let mut fasta = Vec::with_capacity(sequences[i].len() + 32);
            fasta.extend_from_slice(format!(">contig_{i}\n").as_bytes());
            fasta.extend_from_slice(&sequences[i]);
            fasta.push(b'\n');
            fs::write(&paths[i], fasta).context("write TurboANI candidate sequence")
        })?;
        let mut ani_config = crate::ani::AniConfig {
            kmer_size: 16,
            fragment_len: config.ani_fragment_length,
            // Candidate mapping floor; custom lower alternate thresholds remain usable.
            min_identity: config.ani_min_identity.min(config.alternate_ani),
            min_fraction: 0.01,
            // TurboANI's statistical window is separate from the assembly sketch.
            window_size: config.ani_window_size,
            show_progress: false,
            ..crate::ani::AniConfig::default()
        };
        // Resolve the automatic window once, including SIMD span adjustment, and
        // reuse that exact value for every reference group below.
        let resolved_ani_window = ani_config.resolved_window_size();
        ani_config.window_size = Some(resolved_ani_window);
        let window_description = match config.ani_window_size {
            Some(requested) => format!(
                "explicit window {requested}, SIMD-compatible resolved window {resolved_ani_window}"
            ),
            None => format!("auto-derived window {resolved_ani_window}"),
        };
        log::debug!(
            "TurboANI classification: k={}, mapping floor={}%, {} (reused); fragment length={}, p-value={}, reference size={}; independent of assembly sketch windows",
            ani_config.kmer_size,
            ani_config.min_identity,
            window_description,
            ani_config.fragment_len,
            ani_config.p_value,
            ani_config.reference_size
        );
        let results: Result<Vec<_>> = groups
            .into_par_iter()
            .map(
                |(r, qs)| -> Result<Vec<((usize, usize), FragmentEvidence)>> {
                    let query_paths: Vec<PathBuf> = qs.iter().map(|&q| paths[q].clone()).collect();
                    let query_lookup: HashMap<&Path, usize> =
                        qs.iter().map(|&q| (paths[q].as_path(), q)).collect();
                    let mapped = crate::ani::compare_paths_with_mappings(
                        &query_paths,
                        std::slice::from_ref(&paths[r]),
                        &ani_config,
                    )
                    .with_context(|| format!("TurboANI candidate reference {}", contigs[r].id))?;
                    mapped
                        .into_iter()
                        .map(|result| {
                            let q = *query_lookup
                                .get(result.summary.query.as_path())
                                .context("TurboANI returned an unknown query")?;
                            ensure!(
                                result.summary.reference == paths[r],
                                "TurboANI returned an unknown reference"
                            );
                            let retain_for_terminal = !sequences[q]
                                .len()
                                .is_multiple_of(config.ani_fragment_length);
                            let mut evidence = FragmentEvidence::from_mapping(
                                result,
                                sequences[q].len(),
                                sequences[r].len(),
                                retain_for_terminal,
                            )?;
                            evidence.complete_terminal_coverage(
                                &sequences[q],
                                &sequences[r],
                                config,
                            );
                            drop(std::mem::take(&mut evidence.blocks));
                            Ok(((q, r), evidence))
                        })
                        .collect()
                },
            )
            .collect();
        for group in results? {
            ani_results.extend(group);
        }
        log::debug!(
            "ANI terminal support: {} candidate pairs checked, {} exact extensions, {} bounded DP alignments, {} additional paired query bases",
            ani_results.values().filter(|e| e.terminal_checked).count(),
            ani_results.values().filter(|e| e.terminal_exact).count(),
            ani_results
                .values()
                .map(|e| e.terminal_dp_calls)
                .sum::<usize>(),
            ani_results
                .values()
                .map(|e| e.terminal_added_bases)
                .sum::<usize>(),
        );
        // `temporary` drops only after all library calls have completed.
    }

    let mut output =
        vec![ContigClassification::primary("no_qualifying_ani_fragment_coverage"); contigs.len()];
    let mut retained = vec![false; contigs.len()];
    let mut whole_primary = vec![None; whole_group_count];
    for &q in &order {
        if sequences[q].is_empty() {
            output[q].reason = "empty_sequence_retained".into();
            retained[q] = true;
            continue;
        }
        // Equality groups have already passed one canonical hash + literal
        // comparison. Only a retained primary can represent another sequence.
        if let Some(r) = whole_groups[q].and_then(|group| whole_primary[group]) {
            output[q] = ContigClassification {
                class: ContigClass::Duplicate,
                representative: Some(r),
                ani: None,
                query_coverage: Some(1.0),
                reference_coverage: Some(1.0),
                verification_identity: Some(100.0),
                coverage_method: Some("exact_whole_sequence"),
                reason: "exact_whole_sequence_duplicate".into(),
            };
            continue;
        }
        let mut alternate = None;
        let mut duplicate = None;
        for &r in &candidates[q] {
            if !retained[r] || (contigs[q].circular && sequences[q].len() != sequences[r].len()) {
                continue;
            }
            let Some(evidence) = ani_results.get(&(q, r)) else {
                continue;
            };
            let duplicate_candidate = evidence.ani >= config.duplicate_ani
                && evidence.query_coverage >= config.duplicate_fraction;
            let alternate_candidate = evidence.ani >= config.alternate_ani
                && evidence.query_coverage >= config.alternate_fraction;
            if !duplicate_candidate && !alternate_candidate {
                continue;
            }
            let is_duplicate = duplicate_candidate;
            let is_alternate = !contigs[q].circular && alternate_candidate;
            if !is_duplicate && !is_alternate {
                continue;
            }
            let classification = ContigClassification {
                class: if is_duplicate {
                    ContigClass::Duplicate
                } else {
                    ContigClass::Alternate
                },
                representative: Some(r),
                ani: Some(evidence.ani),
                query_coverage: Some(evidence.query_coverage),
                reference_coverage: Some(evidence.reference_coverage),
                verification_identity: None,
                coverage_method: Some(if evidence.terminal_added_bases > 0 {
                    "turboani_fragment_union_with_terminal_alignment"
                } else {
                    "turboani_reciprocal_fragment_union"
                }),
                reason: if is_duplicate {
                    "turboani_query_fragment_af_duplicate"
                } else {
                    "turboani_query_fragment_af_alternate"
                }
                .into(),
            };
            if is_duplicate {
                duplicate = Some(classification);
                break;
            }
            if alternate.is_none() {
                alternate = Some(classification);
            }
        }
        if let Some(classification) = duplicate.or(alternate) {
            output[q] = classification;
        } else {
            retained[q] = true;
            if let Some(group) = whole_groups[q] {
                whole_primary[group] = Some(q);
            }
            if contigs[q].circular {
                output[q].reason = "circular_molecule_preserved".into();
            } else if sequences[q].len() < config.min_ani_length {
                output[q].reason = "short_contig_without_ani_or_whole_equality".into();
            }
        }
    }
    debug_assert!(
        output
            .iter()
            .all(|c| c.representative.is_none_or(|r| retained[r]))
    );
    Ok(output)
}

fn validate_config(config: &DedupConfig) -> Result<()> {
    ensure!(
        config.alternate_ani.is_finite()
            && config.duplicate_ani.is_finite()
            && (80.0..=100.0).contains(&config.alternate_ani)
            && (config.alternate_ani..=100.0).contains(&config.duplicate_ani),
        "ANI thresholds must satisfy 80 <= alternate <= duplicate <= 100"
    );
    ensure!(
        config.alternate_fraction.is_finite()
            && config.duplicate_fraction.is_finite()
            && (0.0..=1.0).contains(&config.alternate_fraction)
            && (config.alternate_fraction..=1.0).contains(&config.duplicate_fraction),
        "containment thresholds must satisfy 0 <= alternate <= duplicate <= 1"
    );
    ensure!(
        config.ani_min_identity.is_finite() && (0.0..=100.0).contains(&config.ani_min_identity),
        "ANI mapping floor must be finite and in [0,100]"
    );
    ensure!(
        config.ani_window_size.is_none_or(|window| window > 0),
        "explicit ANI window size must be positive"
    );
    ensure!(
        config.ani_fragment_length >= 32,
        "ANI fragment length must be >= 32"
    );
    ensure!(
        config.min_ani_length >= config.ani_fragment_length,
        "minimum ANI length must be >= fragment length"
    );
    ensure!(
        config.max_candidates_per_contig > 0,
        "candidate budget must be positive"
    );
    Ok(())
}

/// Evidence from the exact fragment hits that contributed to TurboANI ANI.
/// Query fragments do not overlap: one-way filtering retains one hit per
/// fragment, then reciprocal reference-bin filtering can only remove hits.
#[derive(Debug)]
struct FragmentEvidence {
    ani: f64,
    query_coverage: f64,
    reference_coverage: f64,
    blocks: Vec<(usize, usize, usize, usize)>,
    mapped_query_bases: usize,
    terminal_checked: bool,
    terminal_exact: bool,
    terminal_dp_calls: usize,
    terminal_added_bases: usize,
}

impl FragmentEvidence {
    fn from_mapping(
        result: crate::ani::AniMappingResult,
        query_length: usize,
        reference_length: usize,
        keep_blocks: bool,
    ) -> Result<Self> {
        ensure!(
            result.summary.ani.is_finite(),
            "TurboANI returned a nonfinite ANI"
        );
        ensure!(
            query_length > 0
                && reference_length > 0
                && result.query_length == query_length
                && result.reference_length == reference_length,
            "TurboANI whole-input lengths do not match candidate sequences"
        );
        ensure!(
            result.mapped_query_bases <= query_length
                && result.mapped_reference_bases <= reference_length,
            "TurboANI fragment coverage exceeds whole-input length"
        );
        let mut blocks = Vec::new();
        if keep_blocks {
            for mapping in result.mappings {
                ensure!(
                    mapping.reference_seq_id == 0
                        && mapping.query_start < mapping.query_end
                        && mapping.query_end <= query_length
                        && mapping.reference_start < mapping.reference_end
                        && mapping.reference_end <= reference_length,
                    "invalid TurboANI fragment box"
                );
                blocks.push((
                    mapping.query_start,
                    mapping.query_end,
                    mapping.reference_start,
                    mapping.reference_end,
                ));
            }
            blocks.sort_unstable();
            ensure!(
                blocks.windows(2).all(|b| b[0].1 <= b[1].0),
                "TurboANI query fragments unexpectedly overlap"
            );
        }
        Ok(Self {
            ani: result.summary.ani,
            query_coverage: result.mapped_query_bases as f64 / query_length as f64,
            reference_coverage: result.mapped_reference_bases as f64 / reference_length as f64,
            blocks,
            mapped_query_bases: result.mapped_query_bases,
            terminal_checked: false,
            terminal_exact: false,
            terminal_dp_calls: 0,
            terminal_added_bases: 0,
        })
    }

    /// Measure only the previously omitted remainder, anchored to the final
    /// retained full fragment. No new whole-contig search or reference index is
    /// built. Normal divisible queries keep their original estimator exactly.
    /// The official fragment length is 1 kb. Nondefault configurations requiring
    /// a >1 kb tail or >6 kb reference halo retain conservative unmeasured AF.
    fn complete_terminal_coverage(&mut self, query: &[u8], reference: &[u8], config: &DedupConfig) {
        let remainder = query.len() % config.ani_fragment_length;
        if remainder == 0
            || remainder > 1000
            || self.ani < config.alternate_ani
            || ((self.mapped_query_bases + remainder) as f64)
                < config.alternate_fraction * query.len() as f64
        {
            return;
        }
        let full_end = query.len() - remainder;
        let Some(anchor) = self
            .blocks
            .iter()
            .copied()
            .find(|b| b.1 == full_end && b.1 - b.0 == config.ani_fragment_length)
        else {
            // A missing last full fragment is not permission to jump an
            // unsupported query interval and claim a terminal hit elsewhere.
            return;
        };
        let context = config.ani_fragment_length.min(1000);
        let query_start = full_end - context;
        let reference_start = anchor.2.saturating_sub(context);
        let reference_end = anchor.3.saturating_add(context).min(reference.len());
        if reference_start >= reference_end || reference_end - reference_start > 6000 {
            return;
        }
        self.terminal_checked = true;
        let q = crate::mapper::api::encode_nt4(&query[query_start..]);
        let forward = crate::mapper::api::encode_nt4(&reference[reference_start..reference_end]);
        let reverse: Vec<u8> = forward
            .iter()
            .rev()
            .map(|&base| if base < 4 { 3 - base } else { 4 })
            .collect();
        let floor = config.ani_min_identity.min(config.alternate_ani);
        let mut best = None;
        // Literal containment is common and needs no DP. Repeated occurrences
        // still have to cover the accepted ANI anchor, rather than a nearby copy.
        if q.iter().all(|&base| base < 4) {
            for (target, reversed) in [(&forward, false), (&reverse, true)] {
                for start in memchr::memmem::find_iter(target, &q) {
                    let alignment = crate::mapper::api::DpAlignment {
                        score: (2 * q.len()) as i32,
                        cigar: format!("{}M", q.len()),
                        query_start: 0,
                        query_end: q.len(),
                        target_start: start,
                        target_end: start + q.len(),
                    };
                    if let Some(candidate) = terminal_alignment(
                        &alignment,
                        &q,
                        target,
                        context,
                        query_start,
                        reference_start,
                        reversed,
                        anchor,
                        floor,
                    ) {
                        best = Some(candidate);
                        self.terminal_exact = true;
                        break;
                    }
                }
                if best.is_some() {
                    break;
                }
            }
        }
        if best.is_none() {
            for (target, reversed) in [(&forward, false), (&reverse, true)] {
                self.terminal_dp_calls += 1;
                let alignment = crate::mapper::api::dp_local(
                    &q,
                    target,
                    &crate::mapper::api::DpScoring::default(),
                );
                if let Some(candidate) = terminal_alignment(
                    &alignment,
                    &q,
                    target,
                    context,
                    query_start,
                    reference_start,
                    reversed,
                    anchor,
                    floor,
                ) && best.as_ref().is_none_or(|old: &TerminalSupport| {
                    candidate.paired > old.paired
                        || (candidate.paired == old.paired && candidate.matches > old.matches)
                }) {
                    best = Some(candidate);
                }
            }
        }
        let Some(support) = best else {
            return;
        };
        // Only newly observed tail positions contribute. A perfect terminal
        // alignment cannot increase the old ANI; mismatches and indel columns
        // conservatively lower it before DUP/ALT thresholds are applied.
        self.ani = self.ani.min(
            (self.ani * self.mapped_query_bases as f64 + 100.0 * support.matches as f64)
                / (self.mapped_query_bases + support.columns) as f64,
        );
        self.mapped_query_bases += support.paired;
        self.terminal_added_bases = support.paired;
        self.query_coverage = self.mapped_query_bases as f64 / query.len() as f64;
        self.blocks.extend(support.blocks);
        self.blocks.sort_unstable();
        self.reference_coverage = interval_union(self.blocks.iter().map(|b| (b.2, b.3)).collect())
            as f64
            / reference.len() as f64;
    }
}

struct TerminalSupport {
    paired: usize,
    matches: usize,
    columns: usize,
    blocks: Vec<(usize, usize, usize, usize)>,
}

fn interval_union(mut intervals: Vec<(usize, usize)>) -> usize {
    intervals.sort_unstable();
    let (mut end, mut total) = (0, 0);
    for (start, stop) in intervals {
        total += stop.saturating_sub(start.max(end));
        end = end.max(stop);
    }
    total
}

#[allow(clippy::too_many_arguments)] // Fixed coordinate context for one bounded CIGAR projection.
fn terminal_alignment(
    alignment: &crate::mapper::api::DpAlignment,
    query: &[u8],
    target: &[u8],
    context: usize,
    query_offset: usize,
    reference_offset: usize,
    reversed: bool,
    anchor: (usize, usize, usize, usize),
    minimum_identity: f64,
) -> Option<TerminalSupport> {
    let (mut q, mut r) = (alignment.query_start, alignment.target_start);
    if q > alignment.query_end
        || alignment.query_end > query.len()
        || r > alignment.target_end
        || alignment.target_end > target.len()
    {
        return None;
    }
    let reference_position = |position| {
        reference_offset
            + if reversed {
                target.len() - 1 - position
            } else {
                position
            }
    };
    let (mut anchor_paired, mut anchor_matches, mut anchor_columns, mut in_anchor_box) =
        (0usize, 0usize, 0usize, 0usize);
    let (mut matches, mut columns, mut pairs) = (0usize, 0usize, Vec::new());
    let mut size = 0usize;
    for operation in alignment.cigar.bytes() {
        if operation.is_ascii_digit() {
            size = size
                .checked_mul(10)?
                .checked_add((operation - b'0') as usize)?;
            continue;
        }
        if size == 0 {
            return None;
        }
        match operation {
            b'M' | b'=' | b'X' => {
                if q.checked_add(size)? > query.len() || r.checked_add(size)? > target.len() {
                    return None;
                }
                for _ in 0..size {
                    let trusted = query[q] < 4 && target[r] < 4;
                    let equal = trusted && query[q] == target[r];
                    let position = reference_position(r);
                    if q < context {
                        anchor_columns += 1;
                        anchor_paired += usize::from(trusted);
                        anchor_matches += usize::from(equal);
                        in_anchor_box +=
                            usize::from(trusted && anchor.2 <= position && position < anchor.3);
                    } else {
                        columns += 1;
                        matches += usize::from(equal);
                        if trusted {
                            pairs.push((query_offset + q, position));
                        }
                    }
                    q += 1;
                    r += 1;
                }
            }
            b'I' => {
                if q.checked_add(size)? > query.len() {
                    return None;
                }
                let anchored = context.saturating_sub(q).min(size);
                anchor_columns += anchored;
                columns += size - anchored;
                q += size;
            }
            b'D' => {
                if r.checked_add(size)? > target.len() {
                    return None;
                }
                if q < context {
                    anchor_columns += size;
                } else if q < query.len() {
                    columns += size;
                }
                r += size;
            }
            _ => return None,
        }
        size = 0;
    }
    if size != 0
        || q != alignment.query_end
        || r != alignment.target_end
        || anchor_paired * 5 < context * 4
        || in_anchor_box * 5 < context * 4
        || 100.0 * (anchor_matches as f64) < minimum_identity * anchor_columns as f64
        || pairs.is_empty()
    {
        return None;
    }
    let paired = pairs.len();
    let mut blocks: Vec<(usize, usize, usize, usize)> = Vec::new();
    for (qp, rp) in pairs {
        if let Some(last) = blocks.last_mut()
            && last.1 == qp
            && ((!reversed && last.3 == rp) || (reversed && rp + 1 == last.2))
        {
            last.1 += 1;
            last.2 = last.2.min(rp);
            last.3 = last.3.max(rp + 1);
        } else {
            blocks.push((qp, qp + 1, rp, rp + 1));
        }
    }
    Some(TerminalSupport {
        paired,
        matches,
        columns,
        blocks,
    })
}

fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn base_code(b: u8) -> Option<u64> {
    match b {
        b'A' | b'a' => Some(0),
        b'C' | b'c' => Some(1),
        b'G' | b'g' => Some(2),
        b'T' | b't' => Some(3),
        _ => None,
    }
}

/// Enumerate exact 15-mers through the SIMD extraction path at w=1.
/// A hash threshold samples a context-independent set of seeds. Runs are
/// separated before packing, so ambiguous bases never create artificial hits.
fn seeds(sequence: &[u8], canonical: bool, dense: bool) -> Vec<(u64, usize)> {
    const K: usize = 15;
    let normalized;
    let sequence = if sequence.iter().any(u8::is_ascii_lowercase) {
        normalized = sequence.to_ascii_uppercase();
        normalized.as_slice()
    } else {
        sequence
    };
    let mut result = Vec::new();
    let mut cursor = 0;
    while cursor < sequence.len() {
        while cursor < sequence.len() && base_code(sequence[cursor]).is_none() {
            cursor += 1;
        }
        let start = cursor;
        while cursor < sequence.len() && base_code(sequence[cursor]).is_some() {
            cursor += 1;
        }
        if cursor - start < K {
            continue;
        }
        let packed = PackedSeqVec::from_ascii(&sequence[start..cursor]);
        let mut positions = Vec::new();
        let mut append = |pos: u32, value: u64| {
            let hash = mix64(value);
            let keep = if dense {
                true
            } else if canonical {
                hash & 63 == 0
            } else {
                hash & 15 == 0
            };
            if keep {
                result.push((value, start + pos as usize));
            }
        };
        if canonical {
            let output =
                simd_minimizers::canonical_minimizers(K, 1).run(packed.as_slice(), &mut positions);
            for (pos, value) in output.pos_and_values_u64() {
                append(pos, value);
            }
        } else {
            let output = simd_minimizers::minimizers(K, 1).run(packed.as_slice(), &mut positions);
            for (pos, value) in output.pos_and_values_u64() {
                append(pos, value);
            }
        }
    }
    result
}

fn complement(base: u8) -> u8 {
    match base {
        b'A' => b'T',
        b'C' => b'G',
        b'G' => b'C',
        b'T' => b'A',
        _ => b'N',
    }
}

/// Hash the lexicographically canonical whole molecule without allocating an
/// RC copy. Cache its orientation so a hash match needs one literal comparison.
fn whole_fingerprint(sequence: &[u8]) -> Option<(u64, bool)> {
    if sequence.is_empty() || !sequence.iter().all(|&b| base_code(b).is_some()) {
        return None;
    }
    let reverse = sequence
        .iter()
        .copied()
        .cmp(sequence.iter().rev().map(|&b| complement(b)))
        == std::cmp::Ordering::Greater;
    let hash = |iter: &mut dyn Iterator<Item = u8>| {
        iter.fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        })
    };
    let value = if reverse {
        hash(&mut sequence.iter().rev().map(|&b| complement(b)))
    } else {
        hash(&mut sequence.iter().copied())
    };
    Some((value, reverse))
}

fn whole_sequence_groups(
    sequences: &[Cow<'_, [u8]>],
    order: &[usize],
) -> (Vec<Option<usize>>, usize) {
    let fingerprints: Vec<_> = sequences.par_iter().map(|s| whole_fingerprint(s)).collect();
    let mut buckets: HashMap<(usize, u64), Vec<usize>> = HashMap::new();
    let mut representatives: Vec<usize> = Vec::new();
    let mut groups = vec![None; sequences.len()];
    for &q in order {
        let Some((fingerprint, reverse)) = fingerprints[q] else {
            continue;
        };
        let bucket = buckets
            .entry((sequences[q].len(), fingerprint))
            .or_default();
        let equal = bucket.iter().copied().find(|&group| {
            let r = representatives[group];
            if reverse == fingerprints[r].unwrap().1 {
                sequences[q] == sequences[r]
            } else {
                sequences[q]
                    .iter()
                    .rev()
                    .map(|&b| complement(b))
                    .eq(sequences[r].iter().copied())
            }
        });
        let group = equal.unwrap_or_else(|| {
            let group = representatives.len();
            representatives.push(q);
            bucket.push(group);
            group
        });
        groups[q] = Some(group);
    }
    (groups, representatives.len())
}

fn candidate_pairs(sequences: &[Cow<'_, [u8]>], order: &[usize], limit: usize) -> Vec<Vec<usize>> {
    let mut ranks = vec![0usize; sequences.len()];
    for (rank, &id) in order.iter().enumerate() {
        ranks[id] = rank;
    }
    let sketches: Vec<Vec<u64>> = sequences
        .par_iter()
        .map(|seq| {
            let mut hashes: Vec<u64> = seeds(seq, true, seq.len() < 1024)
                .into_iter()
                .map(|(hash, _)| hash)
                .collect();
            hashes.sort_unstable();
            hashes.dedup();
            hashes
        })
        .collect();
    let mut inverted: HashMap<u64, Vec<usize>> = HashMap::new();
    // Frequent-seed postings are suppressed to avoid repeat-driven quadratic
    // candidate expansion; exact full-sequence groups are handled separately.
    const MAX_POSTINGS: usize = 256;
    for &id in order {
        for &seed in &sketches[id] {
            let postings = inverted.entry(seed).or_default();
            if postings.len() <= MAX_POSTINGS {
                postings.push(id);
            }
        }
    }
    (0..sequences.len())
        .into_par_iter()
        .map(|q| {
            let mut shared: HashMap<usize, usize> = HashMap::new();
            for seed in &sketches[q] {
                if let Some(postings) = inverted.get(seed) {
                    if postings.len() > MAX_POSTINGS {
                        continue;
                    }
                    for &r in postings {
                        if ranks[r] < ranks[q] {
                            *shared.entry(r).or_default() += 1;
                        }
                    }
                }
            }
            let minimum = if sketches[q].len() < 3 { 1 } else { 2 };
            let mut ranked: Vec<(usize, usize)> = shared
                .into_iter()
                .filter(|(_, count)| *count >= minimum)
                .collect();
            ranked.sort_unstable_by(|(a, ca), (b, cb)| {
                cb.cmp(ca).then_with(|| ranks[*a].cmp(&ranks[*b]))
            });
            let mut result = Vec::new();
            for (r, _) in ranked {
                if result.len() >= limit {
                    break;
                }
                if !result.contains(&r) {
                    result.push(r);
                }
            }
            result
        })
        .collect()
}
