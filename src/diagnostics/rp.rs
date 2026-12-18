//! RP families: in-process FragGeneScanRs plus pure Rust HMMER with Pfam GA.
//! The paper used Prodigal, so individual annotations need not be identical.
use crate::dedup::ContigRecord;
use anyhow::{Context, Result, ensure};
use flate2::read::GzDecoder;
use frag_gene_scan_rs::{
    dna::{Nuc, count_cg_content},
    hmm as fgs_hmm,
    viterbi::viterbi,
};
use hmmer_pure_rs::hmm::{CUTOFF_UNSET, P7_GA1, P7_GA2};
use hmmer_pure_rs::pipeline::ModelCutoff;
use hmmer_pure_rs::{Alphabet, Hmm, SearchOptions, Searcher, Sequence, hmmfile};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::BTreeSet;
use std::fs;
use std::io::{BufReader, Cursor, Read};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};

const MAX_CIRCLE_LENGTH: usize = 500_000;
const MIN_FAMILIES: usize = 3;
// Viterbi retains roughly 260 bytes per input base. Whole contigs remain intact,
// but at most 1 MiB of DNA enters one parallel prediction wave.
const BATCH_DNA_BASES: usize = 1024 * 1024;
const BUNDLED_MODELS: &[u8] = include_bytes!("../../resources/rp/ribosomal.hmm.gz");

#[derive(Debug, Clone, Serialize)]
pub struct RpConfig {
    pub threads: usize,
    pub models: Option<PathBuf>,
}
#[derive(Debug, Clone, Serialize)]
pub struct RpHit {
    pub family: String,
    /// Entire predicted gene, in zero-based, half-open contig coordinates.
    pub start: usize,
    pub end: usize,
    pub strand: String,
    /// Whole-protein bit score; both sequence and domain GA cutoffs pass.
    pub score: f32,
}
#[derive(Debug, Clone, Serialize)]
pub struct RpAssessment {
    pub family_count: usize,
    pub flag: bool,
    pub hits: Vec<RpHit>,
    /// `assessed` or `outside_scope`; execution failures return an error.
    pub status: String,
}
/// Lightweight gene coordinates retained for variant-impact summaries. Protein
/// bodies are released after their bounded prediction/search wave.
#[derive(Debug, Clone, Serialize)]
pub struct GeneAnnotation {
    pub id: usize,
    pub start: usize,
    pub end: usize,
    pub strand: String,
    /// Prediction touches an artificial long-contig window boundary.
    pub window_edge: bool,
}

pub(crate) struct AnnotationReport {
    pub rp: Vec<RpAssessment>,
    pub genes: Vec<Vec<GeneAnnotation>>,
}

#[derive(Clone, Copy)]
struct GeneWindow {
    contig: usize,
    start: usize,
    end: usize,
    core_start: usize,
    core_end: usize,
}

fn gene_windows(contigs: &[ContigRecord], all_genes: bool) -> Vec<GeneWindow> {
    const HALO: usize = 16 * 1024;
    const CORE: usize = BATCH_DNA_BASES - 2 * HALO;
    let mut windows = Vec::new();
    for (id, contig) in contigs.iter().enumerate() {
        let length = contig.sequence.len();
        if !all_genes && !eligible(contig) {
            continue;
        }
        if length <= BATCH_DNA_BASES {
            windows.push(GeneWindow {
                contig: id,
                start: 0,
                end: length,
                core_start: 0,
                core_end: length,
            });
        } else {
            for core_start in (0..length).step_by(CORE) {
                let core_end = (core_start + CORE).min(length);
                windows.push(GeneWindow {
                    contig: id,
                    start: core_start.saturating_sub(HALO),
                    end: (core_end + HALO).min(length),
                    core_start,
                    core_end,
                });
            }
        }
    }
    windows
}

#[derive(Debug)]
struct Gene {
    contig: usize,
    start: usize,
    end: usize,
    strand: String,
    sequence: Sequence,
}

/// Screen known circles shorter than 500 kb; preserve the full input order.
pub fn assess(
    contigs: &[ContigRecord],
    config: &RpConfig,
    work: &Path,
) -> Result<Vec<RpAssessment>> {
    Ok(annotate(contigs, config, work, false)?.rp)
}

/// Annotate all contigs for small-variant gene impact and screen RP circles in
/// the same pass. Long contigs use <=1 MiB windows with 16 kb overlapping flanks;
/// known RP-eligible circles stay intact, preserving their existing calls.
pub(crate) fn assess_with_genes(
    contigs: &[ContigRecord],
    config: &RpConfig,
    work: &Path,
) -> Result<AnnotationReport> {
    annotate(contigs, config, work, true)
}

fn annotate(
    contigs: &[ContigRecord],
    config: &RpConfig,
    work: &Path,
    all_genes: bool,
) -> Result<AnnotationReport> {
    ensure!(
        config.threads > 0,
        "gene annotation requires at least one thread"
    );
    let mut annotations = vec![Vec::new(); contigs.len()];
    let mut result: Vec<_> = contigs
        .iter()
        .map(|c| RpAssessment {
            family_count: 0,
            flag: false,
            hits: Vec::new(),
            status: if eligible(c) {
                "assessed"
            } else {
                "outside_scope"
            }
            .into(),
        })
        .collect();
    let windows = gene_windows(contigs, all_genes);
    if windows.is_empty() {
        return Ok(AnnotationReport {
            rp: result,
            genes: annotations,
        });
    }
    let models = if contigs.iter().any(eligible) {
        load_models(config.models.as_deref())?
    } else {
        Vec::new()
    };
    // Bound both predictor and profile-search scratch on large nodes.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(config.threads.min(8))
        .build()
        .context("create gene/profile annotation workers")?;
    fs::create_dir_all(work).context("create RP annotation work directory")?;
    // This guaranteed-empty directory selects the dependency's embedded training
    // data instead of accidentally loading a caller's working-directory models.
    // No contig, gene, protein, or subprocess log files are created.
    let training_dir = tempfile::Builder::new()
        .prefix("fgs-builtin-models-")
        .tempdir_in(work)
        .context("select embedded FragGeneScanRs training data")?;
    let (global, locals) =
        fgs_hmm::get_train_from_file(training_dir.path().to_path_buf(), PathBuf::from("complete"))
            .context("load embedded FragGeneScanRs complete-genome training data")?;
    let mut cursor = 0;
    while cursor < windows.len() {
        let start = cursor;
        let mut bases = 0;
        while cursor < windows.len() {
            let next = windows[cursor].end - windows[cursor].start;
            if cursor > start && bases + next > BATCH_DNA_BASES {
                break;
            }
            bases += next;
            cursor += 1;
        }
        let batch = &windows[start..cursor];
        let predictions: Vec<Result<Vec<Gene>>> = pool.install(|| {
            batch
                .par_iter()
                .map(|window| {
                    let contig = &contigs[window.contig];
                    predict_gene_slice(
                        &global,
                        &locals,
                        window.contig,
                        &contig.id,
                        &contig.sequence[window.start..window.end],
                    )
                })
                .collect()
        });
        let mut genes = Vec::new();
        for (window, prediction) in batch.iter().zip(predictions) {
            for mut gene in prediction? {
                gene.start += window.start;
                gene.end += window.start;
                let midpoint = gene.start + (gene.end - gene.start) / 2;
                if midpoint < window.core_start || midpoint >= window.core_end {
                    continue;
                }
                if all_genes {
                    let retained = &mut annotations[gene.contig];
                    retained.push(GeneAnnotation {
                        id: retained.len(),
                        start: gene.start,
                        end: gene.end,
                        strand: gene.strand.clone(),
                        window_edge: (window.start > 0 && gene.start <= window.start + 3)
                            || (window.end < contigs[gene.contig].sequence.len()
                                && gene.end + 3 >= window.end),
                    });
                }
                if eligible(&contigs[gene.contig]) {
                    // HMM IDs index this ordered in-memory batch.
                    gene.sequence.name = genes.len().to_string();
                    genes.push(gene);
                }
            }
        }
        if !genes.is_empty() {
            let hits: Vec<Result<Vec<(usize, RpHit)>>> = pool.install(|| {
                models
                    .par_iter()
                    .map(|model| search_model(model, &genes))
                    .collect()
            });
            for model_hits in hits {
                for (contig, hit) in model_hits? {
                    result[contig].hits.push(hit);
                }
            }
        }
        log::debug!("Annotated {} of {} gene windows", cursor, windows.len());
    }
    for assessment in &mut result {
        assessment.hits.sort_by(|a, b| {
            a.family
                .cmp(&b.family)
                .then(a.start.cmp(&b.start))
                .then(a.end.cmp(&b.end))
                .then(a.strand.cmp(&b.strand))
                .then(b.score.total_cmp(&a.score))
        });
        assessment.hits.dedup_by(|a, b| {
            a.family == b.family && a.start == b.start && a.end == b.end && a.strand == b.strand
        });
        assessment.family_count = distinct_family_count(&assessment.hits);
        assessment.flag =
            assessment.status == "assessed" && assessment.family_count >= MIN_FAMILIES;
    }
    for genes in &mut annotations {
        genes.sort_unstable_by_key(|g| (g.start, g.end, g.strand.clone()));
        genes.dedup_by(|a, b| a.start == b.start && a.end == b.end && a.strand == b.strand);
        for (id, gene) in genes.iter_mut().enumerate() {
            gene.id = id;
        }
    }
    Ok(AnnotationReport {
        rp: result,
        genes: annotations,
    })
}

fn eligible(contig: &ContigRecord) -> bool {
    contig.circular && !contig.sequence.is_empty() && contig.sequence.len() < MAX_CIRCLE_LENGTH
}
fn distinct_family_count(hits: &[RpHit]) -> usize {
    hits.iter()
        .map(|h| h.family.as_str())
        .collect::<BTreeSet<_>>()
        .len()
}

fn load_models(path: Option<&Path>) -> Result<Vec<Hmm>> {
    let bytes = match path {
        Some(path) => {
            fs::read(path).with_context(|| format!("read RP models {}", path.display()))?
        }
        None => BUNDLED_MODELS.to_vec(),
    };
    let reader: Box<dyn Read> = if bytes.starts_with(&[0x1f, 0x8b]) {
        Box::new(GzDecoder::new(Cursor::new(bytes)))
    } else {
        Box::new(Cursor::new(bytes))
    };
    let models = hmmfile::read_hmms(BufReader::new(reader)).context("parse RP protein models")?;
    ensure!(!models.is_empty(), "RP model panel is empty");
    for hmm in &models {
        ensure!(
            hmm.name.to_ascii_lowercase().contains("riboso"),
            "RP model {} is not a named ribosomal-protein family",
            hmm.name
        );
        ensure!(
            matches!(hmm.abc_type, hmmer_pure_rs::alphabet::AlphabetType::Amino),
            "RP model {} is not a protein HMM",
            hmm.name
        );
        for cutoff in [hmm.cutoff[P7_GA1], hmm.cutoff[P7_GA2]] {
            ensure!(
                cutoff.is_finite() && cutoff != CUTOFF_UNSET,
                "RP model {} lacks a valid sequence/domain GA cutoff",
                hmm.name
            );
        }
    }
    Ok(models)
}

/// Predict complete-genome ORFs directly through the linked Rust library.
#[cfg(test)]
fn predict_genes(
    global: &fgs_hmm::Global,
    locals: &[fgs_hmm::Local],
    id: usize,
    contig: &ContigRecord,
) -> Result<Vec<Gene>> {
    predict_gene_slice(global, locals, id, &contig.id, &contig.sequence)
}

fn predict_gene_slice(
    global: &fgs_hmm::Global,
    locals: &[fgs_hmm::Local],
    id: usize,
    contig_name: &str,
    dna: &[u8],
) -> Result<Vec<Gene>> {
    // The dependency indexes the first three bases without checking length.
    // Complete-genome mode cannot emit a gene from <=120 input nucleotides.
    if dna.len() <= 120 {
        return Ok(Vec::new());
    }
    let sequence: Vec<_> = dna.iter().copied().map(Nuc::from).collect();
    let local = locals
        .get(count_cg_content(&sequence))
        .context("FragGeneScanRs GC-specific model index is out of range")?;
    let head = format!("turboasm_rp_{id}").into_bytes();
    let prediction = catch_unwind(AssertUnwindSafe(|| {
        viterbi(global, local, head.clone(), sequence, true)
    }))
    .map_err(|_| {
        anyhow::anyhow!(
            "FragGeneScanRs library failed while predicting contig {}",
            contig_name
        )
    })?;
    let alphabet = Alphabet::amino();
    let mut genes = Vec::with_capacity(prediction.genes.len());
    let mut encoded_protein = Vec::new();
    for gene in prediction.genes {
        ensure!(
            gene.start > 0 && gene.start <= gene.end && gene.end <= dna.len(),
            "FragGeneScanRs returned invalid gene coordinates for {}",
            contig_name
        );
        ensure!(
            gene.dna.len() >= 3,
            "FragGeneScanRs returned an empty gene for {}",
            contig_name
        );
        // Use the library's translation, including strand, frame corrections,
        // terminal-stop removal and alternative start-codon methionine handling.
        // Its writer targets a Vec; nothing is written to disk or executed.
        encoded_protein.clear();
        gene.protein(&mut encoded_protein, &head, true)
            .context("translate predicted FragGeneScanRs gene")?;
        let newline = encoded_protein
            .iter()
            .position(|&b| b == b'\n')
            .context("FragGeneScanRs protein writer returned no sequence")?;
        let residues = encoded_protein[newline + 1..]
            .strip_suffix(b"\n")
            .context("FragGeneScanRs protein writer returned an incomplete sequence")?;
        if residues.is_empty() {
            continue;
        }
        let sequence = Sequence::from_text(genes.len().to_string(), residues, &alphabet)
            .context("invalid predicted protein sequence")?;
        genes.push(Gene {
            contig: id,
            start: gene.start - 1,
            end: gene.end,
            strand: if gene.forward_strand { "+" } else { "-" }.into(),
            sequence,
        });
    }
    Ok(genes)
}

fn search_model(hmm: &Hmm, genes: &[Gene]) -> Result<Vec<(usize, RpHit)>> {
    let mut options = SearchOptions::default();
    // Parallelize across the panel; do not create nested worker pools.
    options.threads = 1;
    options.pipeline.model_cutoff = Some(ModelCutoff::Gathering);
    options.pipeline.alignment_display = false;
    let mut searcher = Searcher::with_options(hmm, options)
        .with_context(|| format!("prepare RP model {}", hmm.name))?;
    let searched = searcher
        .search(genes.iter().map(|g| &g.sequence))
        .with_context(|| format!("search RP model {}", hmm.name))?;
    let mut output = Vec::new();
    for hit in searched.reported_hits() {
        if !hit.dcl.iter().any(|d| d.is_reported) {
            continue;
        }
        let index: usize = hit.name.parse().context("invalid RP protein hit ID")?;
        let gene = genes
            .get(index)
            .context("RP protein hit ID is out of range")?;
        ensure!(
            hit.score.is_finite(),
            "non-finite RP score for {}",
            hmm.name
        );
        output.push((
            gene.contig,
            RpHit {
                family: hmm.name.clone(),
                start: gene.start,
                end: gene.end,
                strand: gene.strand.clone(),
                score: hit.score,
            },
        ));
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn embedded_training(dir: &Path) -> (Box<fgs_hmm::Global>, Vec<fgs_hmm::Local>) {
        fgs_hmm::get_train_from_file(dir.to_path_buf(), PathBuf::from("complete")).unwrap()
    }

    #[test]
    fn long_contig_gene_windows_are_bounded_and_have_exactly_one_owner() {
        let length = 3 * BATCH_DNA_BASES + 17;
        let contigs = vec![ContigRecord {
            id: "long".into(),
            sequence: vec![b'A'; length],
            coverage: 0.0,
            circular: false,
        }];
        let windows = gene_windows(&contigs, true);
        assert!(windows.len() > 1);
        assert_eq!(windows[0].core_start, 0);
        assert_eq!(windows.last().unwrap().core_end, length);
        for (i, window) in windows.iter().enumerate() {
            assert!(window.end - window.start <= BATCH_DNA_BASES);
            assert!(window.start <= window.core_start && window.end >= window.core_end);
            if i > 0 {
                assert_eq!(windows[i - 1].core_end, window.core_start);
            }
        }
        assert!(gene_windows(&contigs, false).is_empty());
        let circles = vec![ContigRecord {
            id: "circle".into(),
            sequence: vec![b'A'; 499_999],
            coverage: 0.0,
            circular: true,
        }];
        let circle_windows = gene_windows(&circles, true);
        assert_eq!(circle_windows.len(), 1);
        assert_eq!(
            (circle_windows[0].start, circle_windows[0].end),
            (0, 499_999)
        );
    }

    #[test]
    fn gene_caller_library_annotates_real_operon_on_both_strands() {
        let temporary = tempfile::tempdir().unwrap();
        let (global, locals) = embedded_training(temporary.path());
        // Real NC_000913.3:3439001-3454000, not reverse-translated HMM proteins.
        let dna: Vec<_> = include_str!("../../resources/rp/ecoli-test-operon.fasta")
            .lines()
            .skip(1)
            .flat_map(str::bytes)
            .collect();
        let contig = ContigRecord {
            id: "arbitrary_under_score_17".into(),
            sequence: dna.clone(),
            coverage: 1.0,
            circular: true,
        };
        let models = load_models(None).unwrap();
        // This operon lies on the reverse strand in NC_000913.3. Its reverse
        // complement exercises forward-strand prediction without assuming
        // that a co-oriented operon contains genes on both strands.
        for (sequence, expected_strand) in [
            (dna.clone(), "-"),
            (crate::io::reverse_complement(&dna), "+"),
        ] {
            let contig = ContigRecord {
                sequence,
                ..contig.clone()
            };
            let genes = predict_genes(&global, &locals, 17, &contig).unwrap();
            assert!(!genes.is_empty());
            assert!(
                genes
                    .iter()
                    .all(|g| g.contig == 17 && g.start < g.end && g.end <= dna.len())
            );
            assert!(genes.iter().any(|g| g.strand == expected_strand));
            let mut hits = Vec::new();
            for model in &models {
                hits.extend(
                    search_model(model, &genes)
                        .unwrap()
                        .into_iter()
                        .map(|(_, hit)| hit),
                );
            }
            assert!(
                distinct_family_count(&hits) >= MIN_FAMILIES,
                "{}",
                distinct_family_count(&hits)
            );
        }
    }

    #[test]
    fn short_contigs_never_enter_unchecked_viterbi_indices() {
        let temporary = tempfile::tempdir().unwrap();
        let (global, locals) = embedded_training(temporary.path());
        for length in [0, 1, 2, 3, 120] {
            let contig = ContigRecord {
                id: "short".into(),
                sequence: vec![b'A'; length],
                coverage: 0.0,
                circular: true,
            };
            assert!(
                predict_genes(&global, &locals, 0, &contig)
                    .unwrap()
                    .is_empty()
            );
        }
    }

    #[test]
    fn duplicate_hits_do_not_reach_three_family_threshold() {
        let mut hits: Vec<_> = ["Ribosomal_L1", "Ribosomal_L1", "Ribosomal_L2"]
            .into_iter()
            .enumerate()
            .map(|(i, family)| RpHit {
                family: family.into(),
                start: i * 100,
                end: i * 100 + 90,
                strand: "+".into(),
                score: 50.0,
            })
            .collect();
        assert_eq!(distinct_family_count(&hits), 2);
        hits.push(RpHit {
            family: "Ribosomal_L3".into(),
            ..hits[0].clone()
        });
        assert_eq!(distinct_family_count(&hits), MIN_FAMILIES);
    }

    #[test]
    fn bundled_models_have_documented_families_and_gathering_cutoffs() {
        let models = load_models(None).unwrap();
        assert_eq!(models.len(), 55);
        assert_eq!(
            models
                .iter()
                .map(|h| &h.name)
                .collect::<BTreeSet<_>>()
                .len(),
            55
        );
        assert!(models.iter().any(|h| h.name == "Ribosomal_L1"));
        assert!(models.iter().any(|h| h.name == "Ribosomal_S3Ae"));
    }

    #[test]
    fn out_of_scope_contigs_do_not_load_gene_models() {
        let temporary = tempfile::tempdir().unwrap();
        let contigs = vec![
            ContigRecord {
                id: "linear".into(),
                sequence: vec![b'A'; 1000],
                coverage: 1.0,
                circular: false,
            },
            ContigRecord {
                id: "large-circle".into(),
                sequence: vec![b'A'; MAX_CIRCLE_LENGTH],
                coverage: 1.0,
                circular: true,
            },
        ];
        let config = RpConfig {
            threads: 1,
            models: None,
        };
        let result = assess(&contigs, &config, temporary.path()).unwrap();
        assert_eq!(result.len(), contigs.len());
        assert!(
            result
                .iter()
                .all(|r| r.status == "outside_scope" && !r.flag)
        );
    }

    #[test]
    fn biological_ecoli_ribosomal_proteins_pass_gathering_thresholds() {
        // Exact RefSeq proteins, not HMM-generated consensus sequences.
        let fasta = include_str!("../../resources/rp/ecoli-test-proteins.faa");
        let alphabet = Alphabet::amino();
        let genes: Vec<_> = fasta
            .split('>')
            .filter(|s| !s.is_empty())
            .enumerate()
            .map(|(i, record)| {
                let residues: String = record.lines().skip(1).collect();
                Gene {
                    contig: 0,
                    start: i * 1000,
                    end: i * 1000 + residues.len() * 3,
                    strand: "+".into(),
                    sequence: Sequence::from_text(i.to_string(), residues.as_bytes(), &alphabet)
                        .unwrap(),
                }
            })
            .collect();
        let mut hits = Vec::new();
        for model in load_models(None).unwrap() {
            hits.extend(
                search_model(&model, &genes)
                    .unwrap()
                    .into_iter()
                    .map(|(_, hit)| hit),
            );
        }
        let families: BTreeSet<_> = hits.iter().map(|h| h.family.as_str()).collect();
        assert!(families.contains("Ribosomal_L1"), "{families:?}");
        assert!(families.contains("Ribosomal_L2"), "{families:?}");
        assert!(families.contains("Ribosomal_L3"), "{families:?}");
        assert!(distinct_family_count(&hits) >= MIN_FAMILIES);
    }
}
