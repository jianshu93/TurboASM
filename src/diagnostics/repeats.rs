//! Repeat coverage from off-diagonal, nucleotide-level self-alignments.
//! Seeded alignment is not BLAST and does not guarantee exhaustive repeat discovery.
use crate::{
    dedup::ContigRecord,
    mapper::{Aligner, Preset, Strand, align::map::AlignFlags},
};
use anyhow::Result;
use serde::Serialize;

const MIN_REPEAT_ALIGNMENT: usize = 200;
const SEED_OCCURRENCE_CAP: usize = 512;
const MAX_ANCHOR_WORK: u64 = 500_000;

#[derive(Clone, Debug, Serialize)]
pub struct RepeatInterval {
    pub start: usize,
    pub end: usize,
}
#[derive(Clone, Debug, Serialize)]
pub struct RepeatAssessment {
    pub status: String,
    pub repeat_bases: usize,
    pub repeat_fraction: f64,
    pub flag: bool,
    pub intervals: Vec<RepeatInterval>,
}

fn merge(mut spans: Vec<RepeatInterval>) -> Vec<RepeatInterval> {
    spans.sort_unstable_by_key(|s| (s.start, s.end));
    let mut result: Vec<RepeatInterval> = Vec::new();
    for s in spans {
        if let Some(last) = result.last_mut()
            && s.start <= last.end
        {
            last.end = last.end.max(s.end);
            continue;
        }
        result.push(s);
    }
    result
}

/// Exact, direct and inverted repeats without enumerating occurrence pairs.
///
/// For each suffix, the longest match to another suffix occurs next to it in
/// suffix-array order. The adjacent LCP spans therefore recover the union of
/// positions participating in exact matches longer than 200 bp, including
/// arbitrarily long-period tandem repeats. The reverse complement supplies
/// inverted matches; the unique separator and N barriers prevent an alignment
/// from crossing molecule boundaries or treating missing sequence as support.
fn exact_repeats(sequence: &[u8]) -> Vec<RepeatInterval> {
    let length = sequence.len();
    if length <= MIN_REPEAT_ALIGNMENT {
        return Vec::new();
    }
    let mut text = Vec::with_capacity(2 * length + 1);
    text.extend_from_slice(sequence);
    text.push(0);
    text.extend(crate::io::reverse_complement(sequence));
    let mut suffixes = vec![0i32; text.len()];
    divsufsort::sort_in_place(&text, &mut suffixes);
    let mut rank = vec![0usize; text.len()];
    for (i, &suffix) in suffixes.iter().enumerate() {
        rank[suffix as usize] = i;
    }
    // Kasai's LCP scan; h-1 remains a valid lower bound at the next suffix.
    let mut h = 0;
    let mut spans = Vec::new();
    for i in 0..text.len() {
        let r = rank[i];
        if r == 0 {
            h = 0;
            continue;
        }
        let j = suffixes[r - 1] as usize;
        while i + h < text.len()
            && j + h < text.len()
            && text[i + h] != 0
            && text[i + h] != b'N'
            && text[i + h] == text[j + h]
        {
            h += 1;
        }
        if h > MIN_REPEAT_ALIGNMENT {
            for suffix in [i, j] {
                if suffix < length {
                    spans.push(RepeatInterval {
                        start: suffix,
                        end: (suffix + h).min(length),
                    });
                } else if suffix > length {
                    let offset = suffix - length - 1;
                    let end = length - offset;
                    spans.push(RepeatInterval {
                        start: end.saturating_sub(h),
                        end,
                    });
                }
            }
        }
        h = h.saturating_sub(1);
    }
    merge(spans)
}

/// Upper bound for all off-diagonal k9 anchors surviving the hard occurrence
/// cap, before window minimizer sampling. Index and query sketch the same
/// molecule, so a seed occurring a times contributes at most a*(a-1) anchors.
/// A full-kmer count above the cap cannot simply be ignored: window sampling
/// can still leave <=512 indexed copies of that kmer.
fn anchor_work_bound(sequence: &[u8]) -> u64 {
    const K: usize = 9;
    const MASK: usize = (1 << (2 * K)) - 1;
    let mut counts = vec![0u32; MASK + 1];
    let (mut forward, mut reverse, mut valid) = (0usize, 0usize, 0usize);
    for &base in sequence {
        let code = match base {
            b'A' => 0,
            b'C' => 1,
            b'G' => 2,
            b'T' => 3,
            _ => {
                (forward, reverse, valid) = (0, 0, 0);
                continue;
            }
        };
        forward = ((forward << 2) | code) & MASK;
        reverse = (reverse >> 2) | ((3 - code) << (2 * (K - 1)));
        valid += 1;
        if valid >= K {
            counts[forward.min(reverse)] += 1;
        }
    }
    counts
        .into_iter()
        .map(|count| {
            let retained = (count as usize).min(SEED_OCCURRENCE_CAP) as u64;
            retained * retained.saturating_sub(1)
        })
        .sum()
}

fn assessment(spans: Vec<RepeatInterval>, length: usize, status: String) -> RepeatAssessment {
    let intervals = merge(spans);
    let repeat_bases = intervals.iter().map(|s| s.end - s.start).sum::<usize>();
    let repeat_fraction = repeat_bases as f64 / length.max(1) as f64;
    RepeatAssessment {
        status,
        repeat_bases,
        repeat_fraction,
        flag: repeat_fraction > 0.7,
        intervals,
    }
}

fn one(contig: &ContigRecord) -> Result<RepeatAssessment> {
    let length = contig.sequence.len();
    if !contig.circular || length >= 50_000 {
        return Ok(RepeatAssessment {
            status: "not eligible: requires known circular topology and length <50000 bp".into(),
            repeat_bases: 0,
            repeat_fraction: 0.0,
            flag: false,
            intervals: Vec::new(),
        });
    }
    let mut spans = exact_repeats(&contig.sequence);
    let exact_bases = spans.iter().map(|s| s.end - s.start).sum::<usize>();
    if exact_bases as f64 / length.max(1) as f64 > 0.7 {
        return Ok(assessment(spans, length,
            "assessed: exact direct/inverted suffix-array matches >200 bp establish >70% repeat coverage; imperfect alignment not required for positive flag; fraction is a lower bound".into()));
    }
    let anchor_work = anchor_work_bound(&contig.sequence);
    if anchor_work > MAX_ANCHOR_WORK {
        return Ok(assessment(
            spans,
            length,
            format!(
                "partial: work cap; exact direct/inverted repeats assessed, imperfect self-alignment skipped (anchor bound {anchor_work} > {MAX_ANCHOR_WORK}); fraction is a lower bound, absence of a flag is inconclusive"
            ),
        ));
    }
    if length > MIN_REPEAT_ALIGNMENT {
        // Same query/reference name is required for NO_DIAG to suppress identity anchors.
        let name = "repeat_self";
        let mut mapper = Aligner::builder(Preset::MapOnt)
            .k(9)
            .w(3)
            .cigar(true)
            .index_max_occ(SEED_OCCURRENCE_CAP)
            .from_seqs(vec![(name.into(), contig.sequence.clone())])?;
        let o = mapper.options_mut();
        o.flags
            .insert(AlignFlags::ALL_CHAINS | AlignFlags::NO_DIAG | AlignFlags::NO_LJOIN);
        o.flags.remove(AlignFlags::NO_DUAL);
        o.seeding.mid_occ = SEED_OCCURRENCE_CAP;
        o.seeding.max_occ = SEED_OCCURRENCE_CAP;
        o.seeding.q_occ_frac = 1.0;
        o.chaining.min_cnt = 3;
        o.chaining.min_chain_score = 30;
        o.chaining.max_gap = 200;
        o.chaining.max_gap_ref = 200;
        o.alignment.min_dp_max = 30;
        o.alignment.min_dp_len = 200;
        o.alignment.max_sw_mat = 8_000_000;
        o.filtering.pri_ratio = 0.0;
        for hit in mapper.map_seq(name, &contig.sequence).mappings {
            let qs = hit.query_start as usize;
            let qe = hit.query_end as usize;
            let ts = hit.target_start as usize;
            let te = hit.target_end as usize;
            if hit.strand == Strand::Forward && qs == ts && qe == te {
                continue;
            }
            if hit.block_len <= MIN_REPEAT_ALIGNMENT
                || hit.matches as f64 / (hit.block_len.max(1) as f64) < 0.8
            {
                continue;
            }
            if qs < qe && qe <= length {
                spans.push(RepeatInterval { start: qs, end: qe });
            }
            if ts < te && te <= length {
                spans.push(RepeatInterval { start: ts, end: te });
            }
        }
    }
    Ok(assessment(
        spans,
        length,
        format!(
            "assessed: exact suffix-array repeats plus seeded Rust self-alignment (k9/w3, occurrence cap512, anchor bound {anchor_work}); not exhaustive BLAST"
        ),
    ))
}

pub fn assess(contigs: &[ContigRecord]) -> Result<Vec<RepeatAssessment>> {
    // Serial eligible circles bound alignment scratch independently of thread count.
    contigs.iter().map(one).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sequence(n: usize) -> Vec<u8> {
        let mut x = 12345u64;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                b"ACGT"[(x & 3) as usize]
            })
            .collect()
    }
    #[test]
    fn repeat_union_does_not_double_count_nested_hits() {
        let x = merge(vec![
            RepeatInterval { start: 20, end: 80 },
            RepeatInterval { start: 0, end: 40 },
            RepeatInterval {
                start: 70,
                end: 100,
            },
        ]);
        assert_eq!(x.len(), 1);
        assert_eq!((x[0].start, x[0].end), (0, 100));
    }
    #[test]
    fn exact_self_alignment_detects_dispersed_and_inverted_repeats() -> Result<()> {
        let repeat = sequence(900);
        let spacer = sequence(120);
        for copy in [repeat.clone(), crate::io::reverse_complement(&repeat)] {
            let c = ContigRecord {
                id: "test".into(),
                sequence: [repeat.clone(), spacer.clone(), copy].concat(),
                coverage: 0.0,
                circular: true,
            };
            let r = one(&c)?;
            assert!(r.flag, "fraction {}", r.repeat_fraction);
        }
        Ok(())
    }

    #[test]
    fn seeded_fallback_detects_imperfect_direct_and_inverted_repeats() -> Result<()> {
        let repeat = sequence(900);
        let mut mutated = repeat.clone();
        // Break every possible >200 bp exact match without losing homology.
        for base in mutated.iter_mut().skip(49).step_by(50) {
            *base = match *base {
                b'A' => b'C',
                b'C' => b'G',
                b'G' => b'T',
                _ => b'A',
            };
        }
        for copy in [mutated.clone(), crate::io::reverse_complement(&mutated)] {
            let c = ContigRecord {
                id: "imperfect".into(),
                sequence: [repeat.clone(), sequence(120), copy].concat(),
                coverage: 0.0,
                circular: true,
            };
            assert!(exact_repeats(&c.sequence).is_empty());
            let result = one(&c)?;
            assert!(result.flag, "fraction {}", result.repeat_fraction);
            assert!(result.status.contains("plus seeded Rust self-alignment"));
        }
        Ok(())
    }
    #[test]
    fn exact_suffix_array_recovers_seed_saturated_long_period_repeats() -> Result<()> {
        for period in [1, 100, 128] {
            let motif = sequence(period);
            let mut dna = motif.repeat(49_000usize.div_ceil(period));
            dna.truncate(49_000);
            let c = ContigRecord {
                id: format!("period{period}"),
                sequence: dna,
                coverage: 0.0,
                circular: true,
            };
            let result = one(&c)?;
            assert!(result.flag);
            assert_eq!(result.repeat_bases, c.sequence.len());
            assert!(result.status.contains("imperfect alignment not required"));
        }
        Ok(())
    }

    #[test]
    fn exact_matches_do_not_cross_n_or_molecule_boundaries() {
        assert!(exact_repeats(&vec![b'N'; 1000]).is_empty());
        assert!(exact_repeats(&vec![b'A'; 201]).is_empty());
        assert_eq!(exact_repeats(&vec![b'A'; 202])[0].end, 202);
        let dna = [vec![b'A'; 200], vec![b'N'; 20], vec![b'A'; 200]].concat();
        assert!(exact_repeats(&dna).is_empty());
        let dna = [vec![b'A'; 201], vec![b'N'; 20], vec![b'A'; 201]].concat();
        let spans = exact_repeats(&dna);
        assert_eq!(spans.len(), 2);
        assert_eq!((spans[0].start, spans[0].end), (0, 201));
        assert_eq!((spans[1].start, spans[1].end), (221, 422));
        // A unique ordinary molecule must not match its own identity diagonal.
        assert!(exact_repeats(&sequence(2000)).is_empty());
    }

    #[test]
    fn exact_inverted_repeats_are_projected_to_original_coordinates() {
        let repeat = sequence(250);
        let mut dna = repeat.clone();
        dna.extend(vec![b'N'; 30]);
        dna.extend(crate::io::reverse_complement(&repeat));
        let spans = exact_repeats(&dna);
        assert_eq!(spans.len(), 2);
        assert_eq!((spans[0].start, spans[0].end), (0, 250));
        assert_eq!((spans[1].start, spans[1].end), (280, 530));
    }

    #[test]
    fn work_cap_keeps_negative_repeat_assessment_explicitly_partial() -> Result<()> {
        let dna = [sequence(100).repeat(120), sequence(35_000)].concat();
        assert!(anchor_work_bound(&dna) > MAX_ANCHOR_WORK);
        let result = one(&ContigRecord {
            id: "partial".into(),
            sequence: dna,
            coverage: 0.0,
            circular: true,
        })?;
        assert!(!result.flag);
        assert!(result.status.starts_with("partial: work cap"));
        assert!(result.status.contains("inconclusive"));
        Ok(())
    }

    #[test]
    fn occurrence_bound_includes_high_full_kmer_counts() {
        assert_eq!(anchor_work_bound(&vec![b'A'; 1000]), 512 * 511);
        assert_eq!(anchor_work_bound(&vec![b'N'; 1000]), 0);
    }
    #[test]
    fn random_identity_diagonal_does_not_flag_as_repeat() -> Result<()> {
        let c = ContigRecord {
            id: "random".into(),
            sequence: sequence(2000),
            coverage: 0.0,
            circular: true,
        };
        assert!(!one(&c)?.flag);
        Ok(())
    }
}
