//! Composition tracks and conservative, reference-free chimera screening.
//!
//! GC/coverage changes are useful context, not taxonomic assignments. We retain
//! the read-supported structural candidates even when they do not meet the
//! composite heuristic below. The paper's Fig. 2 also uses gene-level taxonomy;
//! neither taxonomy nor a single-copy-gene inventory is inferred by this module.

use crate::{
    dedup::ContigRecord,
    read_validation::{ContigValidation, DepthBin, ValidationReport},
};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::BTreeMap;

const TARGET_GC_BIN: usize = 1_000;
const MAX_GC_BINS: usize = 2_000;
const FLANK: usize = 5_000;
const MIN_FLANK: usize = 1_000;
const GC_SHIFT: f64 = 0.10;
const DEPTH_RATIO: f64 = 3.0;

const METHOD: &str = "Reference-free screening heuristic, not a confirmed or taxonomic chimera call: an internal zero-coverage gap or a conservative clipping alarm with no spanning read, plus either an absolute GC change >=0.10 or a flank depth ratio >=3. Flanks extend at most 5 kb outside the candidate, never overlap on circles, and require >=1 kb of canonical A/C/G/T on each side for a GC change, or >=1 kb of reference sequence and positive depth on each side for a depth change. Depth is an overlap-weighted estimate from display bins; GC uses the actual flank sequence. Terminal gaps, clipping-only paper flags and large-indel evidence alone cannot satisfy the unsupported-junction criterion. Ambiguous alignments remain labelled uncertain. These cutoffs are TurboASM heuristics, not paper-defined error thresholds. Taxonomy and single-copy marker inventory are not assessed; an unflagged contig can still be chimeric.";

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct GcBin {
    pub start: usize,
    pub end: usize,
    /// (G+C)/(A+C+G+T), or None if the interval has no canonical bases.
    pub gc_fraction: Option<f64>,
    pub canonical_bases: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct StructureAssessment {
    pub gc_fraction: Option<f64>,
    pub gc_bins: Vec<GcBin>,
    pub chimera: ChimeraAssessment,
}

#[derive(Clone, Debug, Serialize)]
pub struct ChimeraAssessment {
    pub status: String,
    pub flag: bool,
    pub method: String,
    pub candidates: Vec<ChimeraCandidate>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ChimeraCandidate {
    pub position: usize,
    pub start: usize,
    pub end: usize,
    pub wraps_origin: bool,
    pub evidence: Vec<String>,
    /// Maximum support reported by any constituent signal, not their sum.
    pub support_reads: usize,
    /// Only known for a bridge-tested conservative clipping alarm.
    pub spanning_reads: Option<usize>,
    pub ambiguous_reads: usize,
    pub left_gc: Option<f64>,
    pub right_gc: Option<f64>,
    pub left_depth: Option<f64>,
    pub right_depth: Option<f64>,
    pub left_flank_bases: usize,
    pub right_flank_bases: usize,
    pub left_canonical_bases: usize,
    pub right_canonical_bases: usize,
    pub gc_delta: Option<f64>,
    /// Larger flank depth divided by smaller; None if either is zero/missing.
    pub depth_ratio: Option<f64>,
    pub gc_shift: bool,
    pub depth_shift: bool,
    pub unsupported_junction: bool,
    pub possible_chimera: bool,
    pub uncertain: bool,
    pub terminal: bool,
}

#[derive(Default)]
struct Seed {
    start: usize,
    end: usize,
    wraps_origin: bool,
    // Point markers occupy a displayed base but flanks meet at the boundary.
    point: bool,
    evidence: Vec<String>,
    support_reads: usize,
    spanning_reads: Option<usize>,
    ambiguous_reads: usize,
    unsupported_junction: bool,
    uncertain: bool,
    terminal: bool,
}

impl Seed {
    fn evidence(&mut self, label: &str) {
        if !self.evidence.iter().any(|s| s == label) {
            self.evidence.push(label.to_owned());
        }
    }
}

/// Returns one composition/structure assessment per input contig. The
/// validation record order, identifiers and lengths must match to use its
/// breakpoints; a mismatched/missing record is explicitly not assessed.
pub fn assess(contigs: &[ContigRecord], validation: &ValidationReport) -> Vec<StructureAssessment> {
    contigs
        .par_iter()
        .enumerate()
        .map(|(index, contig)| {
            let (gc_fraction, gc_bins) = gc_track(&contig.sequence);
            let valid = validation.contigs.get(index).filter(|v| {
                v.id == contig.id
                    && v.length == contig.sequence.len()
                    && v.circular == contig.circular
            });
            let chimera = if let Some(valid) = valid {
                chimera(contig, valid)
            } else {
                ChimeraAssessment {
                    status: "not_assessed: missing or mismatched read-validation record".into(),
                    flag: false,
                    method: METHOD.into(),
                    candidates: Vec::new(),
                }
            };
            StructureAssessment {
                gc_fraction,
                gc_bins,
                chimera,
            }
        })
        .collect()
}

fn gc_counts(sequence: &[u8]) -> (usize, usize) {
    let mut gc = 0;
    let mut canonical = 0;
    for base in sequence {
        match base.to_ascii_uppercase() {
            b'C' | b'G' => {
                gc += 1;
                canonical += 1;
            }
            b'A' | b'T' => canonical += 1,
            _ => {}
        }
    }
    (gc, canonical)
}

fn fraction(gc: usize, canonical: usize) -> Option<f64> {
    (canonical > 0).then(|| gc as f64 / canonical as f64)
}

fn gc_track(sequence: &[u8]) -> (Option<f64>, Vec<GcBin>) {
    let width = TARGET_GC_BIN.max(sequence.len().div_ceil(MAX_GC_BINS));
    let mut gc_total = 0;
    let mut canonical_total = 0;
    let bins = sequence
        .chunks(width)
        .enumerate()
        .map(|(index, part)| {
            let (gc, canonical) = gc_counts(part);
            gc_total += gc;
            canonical_total += canonical;
            GcBin {
                start: index * width,
                end: index * width + part.len(),
                gc_fraction: fraction(gc, canonical),
                canonical_bases: canonical,
            }
        })
        .collect();
    (fraction(gc_total, canonical_total), bins)
}

fn point_seed(
    seeds: &mut BTreeMap<(usize, usize, bool), Seed>,
    position: usize,
    length: usize,
) -> &mut Seed {
    let position = position.min(length.saturating_sub(1));
    seeds
        .entry((position, position + 1, false))
        .or_insert_with(|| Seed {
            start: position,
            end: position + 1,
            point: true,
            ..Seed::default()
        })
}

fn chimera(contig: &ContigRecord, validation: &ContigValidation) -> ChimeraAssessment {
    let length = contig.sequence.len();
    if length == 0 {
        return ChimeraAssessment {
            status: "not_assessed: empty contig".into(),
            flag: false,
            method: METHOD.into(),
            candidates: Vec::new(),
        };
    }
    let coordinate = |p: usize| {
        if contig.circular {
            p % length
        } else {
            p.min(length)
        }
    };
    let mut seeds = BTreeMap::<(usize, usize, bool), Seed>::new();
    for gap in &validation.zero_coverage_gaps {
        // Whole-contig or terminal lack of coverage is not a joining event.
        let seed = seeds
            .entry((gap.start, gap.end, gap.wraps_origin))
            .or_insert_with(|| Seed {
                start: gap.start,
                end: gap.end,
                wraps_origin: gap.wraps_origin,
                ..Seed::default()
            });
        seed.evidence("zero_coverage_gap");
        seed.terminal |= gap.terminal;
        seed.unsupported_junction |= !gap.terminal && gap.length < length;
    }
    for clip in &validation.clipping_alarms {
        let p = coordinate(clip.position);
        let seed = point_seed(&mut seeds, p, length);
        seed.evidence("unsupported_clipping_junction");
        seed.support_reads = seed.support_reads.max(clip.clipped_reads);
        seed.spanning_reads = Some(clip.spanning_reads);
        seed.ambiguous_reads = seed.ambiguous_reads.max(clip.ambiguous_clipped_reads);
        seed.uncertain |= clip.uncertain;
        seed.terminal |= !contig.circular && (p == 0 || p == length);
        seed.unsupported_junction |= clip.spanning_reads == 0
            && clip.clipped_reads >= 11
            && clip.clipped_reads == clip.nearby_reads;
    }
    for clip in &validation.paper_clipping_events {
        if !clip.flag {
            continue;
        }
        let p = coordinate(clip.position);
        let seed = point_seed(&mut seeds, p, length);
        seed.evidence("paper_clipping_event");
        seed.support_reads = seed.support_reads.max(clip.clipped_reads);
        seed.terminal |= !contig.circular && (p == 0 || p == length);
        // The paper criterion does not test whether another alignment bridges
        // the junction. Only a separate conservative alarm establishes that.
    }
    for indel in &validation.large_indels {
        let start = coordinate(indel.start);
        let end = coordinate(indel.end);
        let seed = if start == end {
            point_seed(&mut seeds, start, length)
        } else {
            seeds
                .entry((start, end, indel.wraps_origin))
                .or_insert_with(|| Seed {
                    start,
                    end,
                    wraps_origin: indel.wraps_origin,
                    ..Seed::default()
                })
        };
        seed.evidence(&format!("large_{}", indel.kind));
        seed.support_reads = seed.support_reads.max(indel.read_support);
        seed.ambiguous_reads = seed.ambiguous_reads.max(indel.ambiguous_reads);
        seed.uncertain |= indel.uncertain;
    }
    let candidates: Vec<_> = seeds
        .into_values()
        .map(|seed| assess_seed(contig, validation, seed))
        .collect();
    let flag = candidates.iter().any(|c| c.possible_chimera);
    ChimeraAssessment {
        status: if flag {
            "possible_chimera"
        } else if candidates.is_empty() {
            "no_read_breakpoint_candidates"
        } else {
            "read_breakpoint_candidates"
        }
        .into(),
        flag,
        method: METHOD.into(),
        candidates,
    }
}

struct FlankSummary {
    bases: usize,
    canonical: usize,
    gc: Option<f64>,
    depth: Option<f64>,
}

fn flank(
    sequence: &[u8],
    bins: &[DepthBin],
    anchor: usize,
    left: bool,
    circular: bool,
    width: usize,
) -> FlankSummary {
    let length = sequence.len();
    let mut ranges = Vec::with_capacity(2);
    if circular {
        let p = anchor % length;
        let width = width.min(length);
        if left {
            if width <= p {
                ranges.push((p - width, p));
            } else {
                ranges.push((length - (width - p), length));
                ranges.push((0, p));
            }
        } else if p + width <= length {
            ranges.push((p, p + width));
        } else {
            ranges.push((p, length));
            ranges.push((0, p + width - length));
        }
    } else {
        let p = anchor.min(length);
        ranges.push(if left {
            (p.saturating_sub(width), p)
        } else {
            (p, p.saturating_add(width).min(length))
        });
    }
    let mut bases = 0;
    let mut canonical = 0;
    let mut gc = 0;
    let mut depth_bases = 0;
    let mut depth_sum = 0.0;
    for (start, end) in ranges {
        bases += end - start;
        let (g, c) = gc_counts(&sequence[start..end]);
        gc += g;
        canonical += c;
        for bin in bins {
            let overlap = end.min(bin.end).saturating_sub(start.max(bin.start));
            if overlap > 0 && bin.mean_depth.is_finite() && bin.mean_depth >= 0.0 {
                depth_bases += overlap;
                depth_sum += overlap as f64 * bin.mean_depth;
            }
        }
    }
    FlankSummary {
        bases,
        canonical,
        gc: fraction(gc, canonical),
        depth: (depth_bases > 0).then(|| depth_sum / depth_bases as f64),
    }
}

fn assess_seed(
    contig: &ContigRecord,
    validation: &ContigValidation,
    seed: Seed,
) -> ChimeraCandidate {
    let length = contig.sequence.len();
    let interval_length = if seed.point {
        0
    } else if seed.wraps_origin {
        length - seed.start + seed.end
    } else {
        seed.end.saturating_sub(seed.start)
    };
    let flank_width = if contig.circular {
        FLANK.min(length.saturating_sub(interval_length) / 2)
    } else {
        FLANK
    };
    let left = flank(
        &contig.sequence,
        &validation.depth_bins,
        seed.start,
        true,
        contig.circular,
        flank_width,
    );
    let right = flank(
        &contig.sequence,
        &validation.depth_bins,
        if seed.point { seed.start } else { seed.end },
        false,
        contig.circular,
        flank_width,
    );
    let gc_delta = left.gc.zip(right.gc).map(|(a, b)| (a - b).abs());
    let depth_ratio = left
        .depth
        .zip(right.depth)
        .filter(|(a, b)| *a > 0.0 && *b > 0.0)
        .map(|(a, b)| a.max(b) / a.min(b))
        .filter(|ratio| ratio.is_finite());
    let gc_context = left.canonical >= MIN_FLANK && right.canonical >= MIN_FLANK;
    let depth_context =
        left.bases >= MIN_FLANK && right.bases >= MIN_FLANK && depth_ratio.is_some();
    let gc_shift = gc_context && gc_delta.is_some_and(|delta| delta + 1e-12 >= GC_SHIFT);
    let depth_shift = depth_context && depth_ratio.is_some_and(|ratio| ratio >= DEPTH_RATIO);
    let unsupported = seed.unsupported_junction && !seed.terminal;
    ChimeraCandidate {
        position: seed.start,
        start: seed.start,
        end: seed.end,
        wraps_origin: seed.wraps_origin,
        evidence: seed.evidence,
        support_reads: seed.support_reads,
        spanning_reads: seed.spanning_reads,
        ambiguous_reads: seed.ambiguous_reads,
        left_gc: left.gc,
        right_gc: right.gc,
        left_depth: left.depth,
        right_depth: right.depth,
        left_flank_bases: left.bases,
        right_flank_bases: right.bases,
        left_canonical_bases: left.canonical,
        right_canonical_bases: right.canonical,
        gc_delta,
        depth_ratio,
        gc_shift,
        depth_shift,
        unsupported_junction: unsupported,
        possible_chimera: unsupported && (gc_shift || depth_shift),
        uncertain: seed.uncertain
            || seed.ambiguous_reads > 0
            || !unsupported
            || (!gc_context && !depth_context),
        terminal: seed.terminal,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read_validation::{ClippingAlarm, CoverageGap, IndelEvidence, PaperClippingEvent};

    fn record(sequence: Vec<u8>, circular: bool) -> ContigRecord {
        ContigRecord {
            id: "contig".into(),
            sequence,
            coverage: 0.0,
            circular,
        }
    }
    fn validation(contig: &ContigRecord, depths: &[(usize, usize, f64)]) -> ContigValidation {
        ContigValidation {
            id: contig.id.clone(),
            length: contig.sequence.len(),
            circular: contig.circular,
            aligned_bases: 0,
            mean_depth: 0.0,
            depth_bins: depths
                .iter()
                .map(|&(start, end, mean_depth)| DepthBin {
                    start,
                    end,
                    mean_depth,
                    min_depth: mean_depth as usize,
                    max_depth: mean_depth as usize,
                    clipped_reads: 0,
                })
                .collect(),
            zero_coverage_gaps: Vec::new(),
            clipping_alarms: Vec::new(),
            paper_clipping_events: Vec::new(),
            large_indels: Vec::new(),
        }
    }
    fn alarm(position: usize) -> ClippingAlarm {
        ClippingAlarm {
            position,
            clipped_reads: 12,
            nearby_reads: 12,
            spanning_reads: 0,
            clipping_fraction: 1.0,
            ambiguous_clipped_reads: 0,
            uncertain: false,
        }
    }

    #[test]
    fn gc_excludes_ambiguity_and_handles_empty_bins() {
        let (overall, bins) = gc_track(b"ACGTNngc");
        assert_eq!(overall, Some(4.0 / 6.0));
        assert_eq!(bins[0].canonical_bases, 6);
        assert_eq!(gc_track(&vec![b'N'; 2001]).1[1].gc_fraction, None);
        assert_eq!(gc_track(b""), (None, Vec::new()));
    }

    #[test]
    fn gc_track_has_bounded_bins_without_losing_tail() {
        let sequence = vec![b'G'; 2_001_123];
        let (overall, bins) = gc_track(&sequence);
        assert_eq!(overall, Some(1.0));
        assert!(bins.len() <= MAX_GC_BINS);
        assert_eq!(bins.first().unwrap().start, 0);
        assert_eq!(bins.last().unwrap().end, sequence.len());
        assert_eq!(
            bins.iter().map(|b| b.end - b.start).sum::<usize>(),
            sequence.len()
        );
        assert!(bins.windows(2).all(|w| w[0].end == w[1].start));
    }

    #[test]
    fn composition_change_alone_cannot_establish_chimera() {
        let contig = record([vec![b'A'; 5000], vec![b'G'; 5000]].concat(), false);
        let mut v = validation(&contig, &[(0, 5000, 10.0), (5000, 10000, 100.0)]);
        assert!(chimera(&contig, &v).candidates.is_empty());
        v.paper_clipping_events.push(PaperClippingEvent {
            position: 5000,
            clipped_reads: 12,
            depth: 12,
            clipping_fraction: 1.0,
            flag: true,
        });
        let c = &chimera(&contig, &v).candidates[0];
        assert!(c.gc_shift && c.depth_shift);
        assert!(!c.unsupported_junction && !c.possible_chimera);
        assert!(c.uncertain);
    }

    #[test]
    fn unsupported_junction_and_independent_change_make_candidate() {
        let contig = record([vec![b'A'; 5000], vec![b'G'; 5000]].concat(), false);
        let mut v = validation(&contig, &[(0, 5000, 20.0), (5000, 10000, 20.0)]);
        v.clipping_alarms.push(alarm(5000));
        let result = chimera(&contig, &v);
        assert!(result.flag);
        let c = &result.candidates[0];
        assert_eq!(c.left_gc, Some(0.0));
        assert_eq!(c.right_gc, Some(1.0));
        assert_eq!(c.left_depth, Some(20.0));
        assert!(c.gc_shift && !c.depth_shift);
        assert_eq!(c.spanning_reads, Some(0));
        v.clipping_alarms[0].spanning_reads = 1;
        assert!(!chimera(&contig, &v).flag);
    }

    #[test]
    fn depth_shift_can_contribute_with_unchanged_gc() {
        let contig = record(vec![b'G'; 10000], false);
        let mut v = validation(&contig, &[(0, 5000, 10.0), (5000, 10000, 30.0)]);
        v.clipping_alarms.push(alarm(5000));
        let result = chimera(&contig, &v);
        assert!(result.flag);
        let c = &result.candidates[0];
        assert!(!c.gc_shift && c.depth_shift);
        assert_eq!(c.depth_ratio, Some(3.0));
        v.depth_bins[0].mean_depth = 0.0;
        assert!(!chimera(&contig, &v).flag);
    }

    #[test]
    fn origin_flanks_and_rotated_circle_match() {
        let contig = record([vec![b'A'; 5000], vec![b'G'; 5000]].concat(), true);
        let mut v = validation(&contig, &[(0, 5000, 10.0), (5000, 10000, 20.0)]);
        v.clipping_alarms.push(alarm(0));
        let c = chimera(&contig, &v).candidates.remove(0);
        assert!(c.possible_chimera);
        assert_eq!((c.left_gc, c.right_gc), (Some(1.0), Some(0.0)));
        assert_eq!((c.left_depth, c.right_depth), (Some(20.0), Some(10.0)));
        let mut rotated = contig.clone();
        rotated.sequence.rotate_left(3000);
        let mut r = validation(
            &rotated,
            &[(0, 2000, 10.0), (2000, 7000, 20.0), (7000, 10000, 10.0)],
        );
        r.clipping_alarms.push(alarm(7000));
        let rc = chimera(&rotated, &r).candidates.remove(0);
        assert_eq!(c.left_gc, rc.left_gc);
        assert_eq!(c.right_gc, rc.right_gc);
        assert_eq!(c.left_depth, rc.left_depth);
        assert_eq!(c.right_depth, rc.right_depth);
    }

    #[test]
    fn short_or_ambiguous_flanks_cannot_establish_gc_change() {
        let contig = record([vec![b'A'; 999], vec![b'G'; 999]].concat(), true);
        let mut v = validation(&contig, &[(0, 1998, 10.0)]);
        v.clipping_alarms.push(alarm(0));
        let c = chimera(&contig, &v).candidates.remove(0);
        assert_eq!(c.gc_delta, Some(1.0));
        assert!(!c.gc_shift && !c.possible_chimera);
        let contig = record(
            [vec![b'N'; 4001], vec![b'A'; 999], vec![b'G'; 5000]].concat(),
            false,
        );
        let mut v = validation(&contig, &[(0, 10000, 10.0)]);
        v.clipping_alarms.push(alarm(5000));
        assert!(!chimera(&contig, &v).flag);
    }

    #[test]
    fn gap_flanks_exclude_gap_and_terminal_gap_is_not_junction() {
        let contig = record(
            [vec![b'A'; 5000], vec![b'N'; 2000], vec![b'G'; 5000]].concat(),
            false,
        );
        let mut v = validation(
            &contig,
            &[(0, 5000, 10.0), (5000, 7000, 0.0), (7000, 12000, 10.0)],
        );
        v.zero_coverage_gaps.push(CoverageGap {
            start: 5000,
            end: 7000,
            length: 2000,
            wraps_origin: false,
            terminal: false,
        });
        let c = chimera(&contig, &v).candidates.remove(0);
        assert!(c.possible_chimera);
        assert_eq!((c.left_gc, c.right_gc), (Some(0.0), Some(1.0)));
        assert_eq!((c.left_depth, c.right_depth), (Some(10.0), Some(10.0)));
        v.zero_coverage_gaps[0] = CoverageGap {
            start: 0,
            end: 7000,
            length: 7000,
            wraps_origin: false,
            terminal: true,
        };
        let c = chimera(&contig, &v).candidates.remove(0);
        assert!(c.terminal && !c.unsupported_junction && !c.possible_chimera);
    }

    #[test]
    fn wrapped_gap_flanks_are_disjoint_and_exclude_gap() {
        let contig = record(
            [
                vec![b'N'; 1000],
                vec![b'G'; 3000],
                vec![b'A'; 3000],
                vec![b'N'; 1000],
            ]
            .concat(),
            true,
        );
        let mut v = validation(
            &contig,
            &[
                (0, 1000, 0.0),
                (1000, 4000, 20.0),
                (4000, 7000, 10.0),
                (7000, 8000, 0.0),
            ],
        );
        v.zero_coverage_gaps.push(CoverageGap {
            start: 7000,
            end: 1000,
            length: 2000,
            wraps_origin: true,
            terminal: false,
        });
        let c = chimera(&contig, &v).candidates.remove(0);
        assert!(c.possible_chimera && c.wraps_origin);
        assert_eq!((c.left_flank_bases, c.right_flank_bases), (3000, 3000));
        assert_eq!((c.left_gc, c.right_gc), (Some(0.0), Some(1.0)));
    }

    #[test]
    fn unassessed_flanks_and_wholly_uncovered_circle_cannot_make_chimera() {
        let contig = record(vec![b'N'; 10_000], true);
        let mut v = validation(&contig, &[]);
        v.clipping_alarms.push(alarm(0));
        let c = chimera(&contig, &v).candidates.remove(0);
        assert!(c.uncertain);
        assert_eq!(c.gc_delta, None);
        assert_eq!(c.depth_ratio, None);
        assert!(!c.possible_chimera);
        v.zero_coverage_gaps.push(CoverageGap {
            start: 0,
            end: 10_000,
            length: 10_000,
            wraps_origin: false,
            terminal: false,
        });
        let result = chimera(&contig, &v);
        assert!(!result.flag);
        let whole = result.candidates.iter().find(|c| c.end == 10_000).unwrap();
        assert!(!whole.unsupported_junction);
        assert_eq!((whole.left_flank_bases, whole.right_flank_bases), (0, 0));
    }

    #[test]
    fn uncertain_mapping_stays_labelled_and_indels_alone_not_chimera() {
        let contig = record([vec![b'A'; 5000], vec![b'G'; 5000]].concat(), false);
        let mut v = validation(&contig, &[(0, 10000, 20.0)]);
        v.large_indels.push(IndelEvidence {
            kind: "query_insertion".into(),
            start: 5000,
            end: 5000,
            length: 2000,
            wraps_origin: false,
            read_support: 15,
            ambiguous_reads: 0,
            uncertain: false,
        });
        assert!(!chimera(&contig, &v).flag);
        let mut a = alarm(5000);
        a.ambiguous_clipped_reads = 12;
        a.uncertain = true;
        v.clipping_alarms.push(a);
        v.paper_clipping_events.push(PaperClippingEvent {
            position: 5000,
            clipped_reads: 12,
            depth: 12,
            clipping_fraction: 1.0,
            flag: true,
        });
        let result = chimera(&contig, &v);
        assert_eq!(result.candidates.len(), 1);
        let c = &result.candidates[0];
        assert!(c.possible_chimera && c.uncertain);
        assert_eq!(c.support_reads, 15); // not 15 + 12 + 12
        assert_eq!(c.evidence.len(), 3);
    }
}
