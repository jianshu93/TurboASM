//! Optional, read-only assembly diagnostics. This module never edits an assembly.
mod html;
pub(crate) mod pileup;
mod repeats;
pub mod rp;
mod structure;
pub(crate) mod variants;

use crate::{
    dedup::ContigRecord,
    read_validation::{self, ValidationConfig, ValidationReport},
};
use anyhow::{Context, Result, bail, ensure};
pub use repeats::{
    RepeatAlignment, RepeatAssessment, RepeatFamily, RepeatInterval, RepeatLocus, RepeatStats,
};
use serde::Serialize;
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Debug)]
pub struct DiagnosticsConfig {
    pub inputs: Vec<PathBuf>,
    pub contigs: PathBuf,
    pub out_dir: PathBuf,
    pub circular_metadata: Option<PathBuf>,
    pub nanopore: bool,
    pub threads: usize,
    pub memory_gb: usize,
    pub rp_models: Option<PathBuf>,
}

#[derive(Serialize)]
pub struct DiagnosticsReport {
    pub schema_version: u32,
    pub software: serde_json::Value,
    pub paper: String,
    pub notes: Vec<String>,
    pub validation: ValidationReport,
    /// None means topology was not supplied; do not call such a contig linear.
    pub circular_status: Vec<Option<bool>>,
    pub repeats: Vec<RepeatAssessment>,
    pub rp: Vec<rp::RpAssessment>,
    pub gene_counts: Vec<usize>,
    pub variants: Vec<variants::VariantAssessment>,
    pub structure: Vec<structure::StructureAssessment>,
}

fn topology(value: &str) -> Result<bool> {
    match value.to_ascii_lowercase().as_str() {
        "true" | "1" | "circular" | "yes" => Ok(true),
        "false" | "0" | "linear" | "no" => Ok(false),
        _ => {
            bail!("unrecognized circular status {value:?}; expected true/false, yes/no or circular/linear")
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Topology {
    circular: bool,
    length: Option<usize>,
}

fn read_topology(path: &Path) -> Result<HashMap<String, Topology>> {
    let reader = BufReader::new(
        File::open(path)
            .with_context(|| format!("opening topology metadata {}", path.display()))?,
    );
    let mut result = HashMap::new();
    let mut columns: Option<(usize, usize, Option<usize>)> = None;
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<_> = line.split('\t').collect();
        let item = if let Some((id, circular, length)) = columns {
            ensure!(
                fields.len() > id.max(circular).max(length.unwrap_or(0)),
                "short row in topology TSV"
            );
            Some((
                fields[id].to_owned(),
                Topology {
                    circular: topology(fields[circular])?,
                    length: length
                        .map(|i| {
                            fields[i]
                                .parse::<usize>()
                                .context("invalid topology length")
                        })
                        .transpose()?,
                },
            ))
        } else if fields.first() == Some(&"S") {
            ensure!(
                fields.len() >= 3,
                "invalid GFA segment in {}",
                path.display()
            );
            fields
                .iter()
                .skip(3)
                .find_map(|s| s.strip_prefix("TP:Z:"))
                .map(|s| -> Result<_> {
                    let tagged_length = fields
                        .iter()
                        .skip(3)
                        .find_map(|s| s.strip_prefix("LN:i:"))
                        .map(|s| s.parse::<usize>().context("invalid GFA length"))
                        .transpose()?;
                    let sequence_length = (fields[2] != "*").then_some(fields[2].len());
                    ensure!(
                        tagged_length
                            .zip(sequence_length)
                            .is_none_or(|(a, b)| a == b),
                        "inconsistent GFA length for {}",
                        fields[1]
                    );
                    Ok((
                        fields[1].to_owned(),
                        Topology {
                            circular: topology(s)?,
                            length: tagged_length.or(sequence_length),
                        },
                    ))
                })
                .transpose()?
        } else if matches!(
            fields.first(),
            Some(&"H" | &"L" | &"P" | &"W" | &"C" | &"J" | &"E" | &"F" | &"G" | &"O" | &"U")
        ) {
            None
        } else {
            let id = fields
                .iter()
                .position(|s| matches!(*s, "contig" | "id" | "name"));
            let circular = fields.iter().position(|s| *s == "circular");
            ensure!(
                id.is_some() && circular.is_some(),
                "topology TSV needs contig and circular columns (or supply a GFA with TP:Z tags)"
            );
            let length = fields.iter().position(|s| *s == "length");
            columns = Some((id.unwrap(), circular.unwrap(), length));
            None
        };
        if let Some((id, topology)) = item {
            if let Some(previous) = result.insert(id.clone(), topology) {
                ensure!(previous == topology, "conflicting topology for {id}");
            }
        }
    }
    Ok(result)
}

fn load_contigs(
    path: &Path,
    metadata: Option<&Path>,
) -> Result<(Vec<ContigRecord>, Vec<Option<bool>>)> {
    let mut reader = needletail::parse_fastx_file(path)
        .with_context(|| format!("opening contigs {}", path.display()))?;
    let mut records = Vec::new();
    let mut status = Vec::new();
    let mut names = HashSet::new();
    while let Some(record) = reader.next() {
        let record = record.context("reading assembly FASTA")?;
        let header = std::str::from_utf8(record.id()).context("contig header is not UTF-8")?;
        let mut fields = header.split_whitespace();
        let id = fields.next().context("empty contig identifier")?.to_owned();
        ensure!(names.insert(id.clone()), "duplicate contig identifier {id}");
        ensure!(!record.seq().is_empty(), "empty contig {id}");
        ensure!(
            record.seq().len() <= i32::MAX as usize,
            "contig {id} exceeds mapper coordinate range"
        );
        let mut circular = None;
        for field in fields {
            if let Some(value) = field
                .strip_prefix("circular=")
                .or_else(|| field.strip_prefix("TP:Z:"))
            {
                let value = topology(value)?;
                ensure!(
                    circular.is_none_or(|old| old == value),
                    "conflicting topology in header {id}"
                );
                circular = Some(value);
            }
        }
        let sequence = record
            .seq()
            .iter()
            .map(|b| match b.to_ascii_uppercase() {
                b'A' => b'A',
                b'C' => b'C',
                b'G' => b'G',
                b'T' | b'U' => b'T',
                _ => b'N',
            })
            .collect();
        records.push(ContigRecord {
            id,
            sequence,
            coverage: 0.0,
            circular: circular.unwrap_or(false),
        });
        status.push(circular);
    }
    ensure!(!records.is_empty(), "no contigs found");
    let parent = path.parent().unwrap_or(Path::new("."));
    let automatic = [
        parent.join("contig_classification.tsv"),
        parent.join("assembly_graph.gfa"),
    ]
    .into_iter()
    .find(|p| p.is_file());
    if let Some(metadata) = metadata.or(automatic.as_deref()) {
        log::info!("Reading circular status from {}", metadata.display());
        let labels = read_topology(metadata)?;
        for (record, status) in records.iter_mut().zip(&mut status) {
            if let Some(&label) = labels.get(&record.id) {
                let value = label.circular;
                ensure!(
                    label.length.is_none_or(|n| n == record.sequence.len()),
                    "topology metadata length disagrees with contig {}; use metadata from this assembly",
                    record.id
                );
                ensure!(
                    status.is_none_or(|old| old == value),
                    "header and topology metadata disagree for {}",
                    record.id
                );
                *status = Some(value);
                record.circular = value;
            }
        }
    }
    Ok((records, status))
}

fn write_genes(
    out: &Path,
    contigs: &[ContigRecord],
    genes: &[Vec<rp::GeneAnnotation>],
) -> Result<()> {
    let mut writer = BufWriter::new(File::create(out.join("genes.tsv"))?);
    writeln!(writer, "contig\tgene_id\tstart\tend\tstrand\twindow_edge")?;
    for (contig, annotations) in contigs.iter().zip(genes) {
        for gene in annotations {
            writeln!(
                writer,
                "{}\t{}\t{}\t{}\t{}\t{}",
                contig.id, gene.id, gene.start, gene.end, gene.strand, gene.window_edge
            )?;
        }
    }
    writer.flush()?;
    Ok(())
}

fn write_repeat_tables(
    out: &Path,
    contigs: &[ContigRecord],
    circular_status: &[Option<bool>],
    repeats: &[RepeatAssessment],
) -> Result<()> {
    ensure!(
        contigs.len() == repeats.len() && contigs.len() == circular_status.len(),
        "repeat report does not match contig order"
    );
    let mut summary =
        BufWriter::with_capacity(1 << 20, File::create(out.join("repeat_summary.tsv"))?);
    let mut alignments =
        BufWriter::with_capacity(1 << 20, File::create(out.join("repeat_alignments.tsv"))?);
    let mut families =
        BufWriter::with_capacity(1 << 20, File::create(out.join("repeat_families.tsv"))?);
    writeln!(
        summary,
        "contig\tlength\tcircular\trepeat_bases\trepeat_fraction\trepeat_rich_circle\talignment_count\tdirect_alignment_count\tinverted_alignment_count\tmin_alignment_length\tmean_alignment_length\tmax_alignment_length\tmin_identity\tmean_identity\tmax_identity\tfamily_count\tresolved_family_count\tunresolved_family_count\tmax_observed_copy_count\tdetail_complete\tsearch_exhaustive\talignments_truncated\talignment_candidates\tstatus\tdetail_status"
    )?;
    writeln!(
        alignments,
        "contig\talignment_id\tquery_start_0based\tquery_end_exclusive\ttarget_start_0based\ttarget_end_exclusive\tstrand\talignment_length\tmatches\tidentity\tfamily_id\tsource"
    )?;
    writeln!(
        families,
        "contig\tfamily_id\tlongest_alignment_length\tmin_identity\tmax_identity\tobserved_copy_count\treported_locus_count\tcopy_status\tlocus_index\tstart_0based\tend_exclusive\tstrand"
    )?;
    let integer = |value: Option<usize>| value.map_or_else(|| "NA".into(), |v| v.to_string());
    let decimal = |value: Option<f64>| value.map_or_else(|| "NA".into(), |v| format!("{v:.6}"));
    for ((contig, circular), repeat) in contigs.iter().zip(circular_status).zip(repeats) {
        let stats = &repeat.stats;
        let fields = [
            contig.id.clone(),
            contig.sequence.len().to_string(),
            circular
                .map_or("unknown", |v| if v { "true" } else { "false" })
                .into(),
            repeat.repeat_bases.to_string(),
            format!("{:.6}", repeat.repeat_fraction),
            repeat.flag.to_string(),
            stats.alignment_count.to_string(),
            stats.direct_alignment_count.to_string(),
            stats.inverted_alignment_count.to_string(),
            integer(stats.min_alignment_length),
            decimal(stats.mean_alignment_length),
            stats.max_alignment_length.to_string(),
            decimal(stats.min_identity),
            decimal(stats.mean_identity),
            decimal(stats.max_identity),
            stats.family_count.to_string(),
            stats.resolved_family_count.to_string(),
            stats.unresolved_family_count.to_string(),
            integer(stats.max_observed_copy_count),
            repeat.detail_complete.to_string(),
            repeat.search_exhaustive.to_string(),
            repeat.alignments_truncated.to_string(),
            repeat.alignment_candidates.to_string(),
            repeat.status.replace(['\t', '\n', '\r'], " "),
            repeat.detail_status.replace(['\t', '\n', '\r'], " "),
        ];
        writeln!(summary, "{}", fields.join("\t"))?;
        for (index, alignment) in repeat.alignments.iter().enumerate() {
            writeln!(
                alignments,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{}\t{}",
                contig.id,
                index + 1,
                alignment.query_start,
                alignment.query_end,
                alignment.target_start,
                alignment.target_end,
                alignment.strand,
                alignment.alignment_length,
                alignment.matches,
                alignment.identity,
                integer(alignment.family_id),
                alignment.source,
            )?;
        }
        for family in &repeat.families {
            for (index, locus) in family.loci.iter().enumerate() {
                writeln!(
                    families,
                    "{}\t{}\t{}\t{:.6}\t{:.6}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    contig.id,
                    family.id,
                    family.repeat_length,
                    family.min_identity,
                    family.max_identity,
                    integer(family.observed_copy_count),
                    family.loci.len(),
                    family.status.replace(['\t', '\n', '\r'], " "),
                    index + 1,
                    locus.start,
                    locus.end,
                    locus.strand,
                )?;
            }
        }
    }
    summary.flush()?;
    alignments.flush()?;
    families.flush()?;
    Ok(())
}

pub fn run(config: &DiagnosticsConfig) -> Result<()> {
    ensure!(
        config.threads > 0 && config.memory_gb > 0 && config.memory_gb <= 1024,
        "diagnostics threads and scratch buffering hint must be positive (memory-gb <=1024)"
    );
    ensure!(
        !config.inputs.is_empty(),
        "at least one input read file is required"
    );
    for path in config.inputs.iter().chain(std::iter::once(&config.contigs)) {
        ensure!(
            path.is_file(),
            "input file does not exist: {}",
            path.display()
        );
    }
    if config.out_dir.exists() {
        ensure!(
            fs::read_dir(&config.out_dir)?.next().is_none(),
            "diagnostics output directory must be empty: {}",
            config.out_dir.display()
        );
    }
    let (contigs, circular_status) =
        load_contigs(&config.contigs, config.circular_metadata.as_deref())?;
    fs::create_dir_all(&config.out_dir)?;
    let scratch = tempfile::Builder::new()
        .prefix(".diagnostics-")
        .tempdir_in(&config.out_dir)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(config.threads)
        .build()?;
    let started = Instant::now();
    let report = pool.install(|| -> Result<DiagnosticsReport> {
        log::info!("Diagnosing {} contigs; {} have known circular status", contigs.len(), circular_status.iter().filter(|s| s.is_some()).count());
        log::info!("Predicting genes for variant impact and screening ribosomal-protein circles");
        let annotation_started = Instant::now();
        let annotation = rp::assess_with_genes(&contigs, &rp::RpConfig { threads: config.threads, models: config.rp_models.clone() }, scratch.path())?;
        write_genes(&config.out_dir, &contigs, &annotation.genes)?;
        let gene_counts: Vec<_> = annotation.genes.iter().map(Vec::len).collect();
        log::info!("Annotated {} genes across {} contigs", gene_counts.iter().sum::<usize>(), contigs.len());
        let rp = annotation.rp;
        let annotation_elapsed = annotation_started.elapsed();
        let repeat_started = Instant::now();
        log::info!("Analyzing direct and inverted repeats across {} contigs", contigs.len());
        let repeats = repeats::assess(&contigs)?;
        write_repeat_tables(&config.out_dir, &contigs, &circular_status, &repeats)?;
        let repeat_elapsed = repeat_started.elapsed();
        let validation_config = ValidationConfig::paper_diagnostics(config.nanopore, config.memory_gb);
        let validation_started = Instant::now();
        let (validation, variants) = read_validation::validate_fastx_with_variants(&contigs, &config.inputs, &validation_config, scratch.path(), &config.out_dir, &annotation.genes)?;
        let validation_elapsed = validation_started.elapsed();
        let structure_started = Instant::now();
        let structure = structure::assess(&contigs, &validation);
        log::info!("Diagnostic phase timing: gene/RP annotation+gene TSV {:.3}s; repeats {:.3}s; read validation+variants {:.3}s; GC/chimera {:.3}s", annotation_elapsed.as_secs_f64(), repeat_elapsed.as_secs_f64(), validation_elapsed.as_secs_f64(), structure_started.elapsed().as_secs_f64());
        Ok(DiagnosticsReport {
            schema_version: 6,
            software: serde_json::json!({
                "turboasm": env!("CARGO_PKG_VERSION"),
                "hmmer_pure_rs": "0.10.0",
                "hmmer_revision": "c58fa4484adbce44a2580b1626d3a104f709b327",
                "frag_gene_scan_rs": "1.0.1",
                "frag_gene_scan_rs_repository": "https://gitlab.com/Jianshu_Zhao/fraggenescanrs",
                "frag_gene_scan_rs_revision": "7bb6708a22786d9840d5f249993ae60cd15b7dd8",
                "frag_gene_scan_rs_mode": "in-process library; embedded complete training model",
                "rp_models": config.rp_models.as_ref().map(|p| p.to_string_lossy().into_owned()).unwrap_or_else(|| "bundled resources/rp/ribosomal.hmm.gz; see resources/rp/provenance.json".into()),
                "diagnostic_alignment_profile": if config.nanopore { "map-ont -p 1 -N 5; ONT extension" } else { "map-hifi -p 1 -N 5 --secondary-seq equivalent" },
                "reference_index_policy": "all contigs in one global index; source reads streamed once",
                "pileup_policy": "position-only CIGAR alignments in offline coordinate tiles; captured during the existing mapping pass, no read DNA or qualities retained",
                "repeat_details_policy": "contig self-alignments and observed repeat loci; incomplete searches and unresolved copy counts are labelled",
                "variant_support_policy": "all retained primary, secondary and supplementary alignment observations; no MAPQ/primary-only gate in paper-style counts",
                "default_variant_view": "all-retained-alignments; mapping-confident subset is optional",
                "bundled_rp_provenance": serde_json::from_str::<serde_json::Value>(include_str!("../../resources/rp/provenance.json"))?,
            }),
            paper: "https://www.nature.com/articles/s41587-025-02971-8".into(),
            notes: vec![
                "Screening flags identify regions to inspect; they do not establish assembly errors or strain phasing accuracy.".into(),
                "Coordinates in JSON/TSV are zero-based, half-open; the HTML shows one-based positions.".into(),
                "Coverage uses CIGAR M/= /X bases, unioned per source read and contig across retained primary, supplementary and secondary mappings; deletions do not provide base coverage. No additional identity, length or MAPQ filter is applied.".into(),
                "Diagnostics use native preset defaults with secondary score ratio 1.0 and at most five secondaries, matching the paper's -p 1 and default -N 5, including native near-score exceptions. The forced 512-occurrence index cap and NO_LJOIN override are removed. Secondary sequence is available in memory, equivalent in purpose to --secondary-seq. ONT uses map-ont as an extension beyond the paper's HiFi benchmark.".into(),
                "Known circular references are doubled, projected modulo length and deduplicated; artificial reference-end clipping is suppressed. Unknown topology is mapped linearly and cannot establish either circular flag.".into(),
                "Zero-coverage flags require an exact interval strictly longer than 1000 bp. Display bins never determine the flags.".into(),
                "Exact-site clipping flags require >10 distinct aligned reads and clipped/depth >=1 at the aligned base; first/last 100 bp of linear references are excluded. The paper describes at least 10x coverage; this distinct-read implementation uses at least 11. Only exact flags and conservative no-spanning-read alarms are shown by default. Raw clipped-read endpoint bins remain available as optional, initially hidden context; pooled bin counts are not exact-site clipping fractions.".into(),
                "Repeat-rich circles: length <50000 bp, repeat union >70%, off-diagonal alignments >200 bp and >=80% identity. Rust seeded self-alignment differs in sensitivity from the paper's BLAST search.".into(),
                "Repeat statistics and self-alignment dotplots cover linear and circular contigs. Exact direct/inverted matches plus bounded seeded self-alignment establish a repeat-coverage lower bound. Statistics summarize retained, deduplicated representative alignments rather than every possible pair; incomplete searches and truncated details are explicitly labelled.".into(),
                "Repeat-family copy counts describe distinct homologous loci observed in the assembled sequence, not biological copy number. Overlapping/tandem or inconsistent orientation groups can remain unresolved. repeat_summary.tsv, repeat_alignments.tsv and repeat_families.tsv retain the measurements, coordinates and completeness status used by the selected-contig dotplot.".into(),
                "Repeat highlights and dotplots initially show retained alignments at least 5000 bp long. This is an adjustable display preference, not a paper-defined alarm. Length filtering precedes interval unioning. Shorter alignments remain available; all repeat measurements and repeat-rich-circle flags use the complete admitted evidence, independent of the display filter.".into(),
                "RP circles: length <500000 bp and >=3 distinct ribosomal-protein families, predicted with FragGeneScanRs and searched with hmmer-pure-rs. Gene-caller differences from the paper's Prodigal can change calls.".into(),
                "GC fractions count G+C over canonical A/C/G/T only; ambiguous bases are excluded. Display windows target 1 kb and are capped at 2000 bins per contig.".into(),
                "Paper-style variants count every retained primary, secondary and supplementary alignment observation, including MAPQ 0. Secondary reference support is preserved even if another placement of the same source read disagrees. Only artificial circular-index copies of an equivalent placement are deduplicated. At least 10 alignment observations are required; zero reference support is unsupported, nonzero but <50% is minority. No base-quality, MAPQ or primary-only gate applies to these counts.".into(),
                "Small indels are 1–50 bp and normalized across equivalent repeat placements. Reference support requires both flanking anchors in a single aligned block; alternate support also requires aligned anchors at the normalized locus. Missing anchors and conflicting/compound placements are unassessed. Other clean alleles contribute to callable depth separately from the displayed alternate allele. Assembly-length rates and callable-base SNV rates have separate denominators.".into(),
                "The default view uses all-retained-alignment support. The optional mapping-confident subset separately requires at least 10 unique unconflicted source reads backed by nonsecondary MAPQ >=10 placements corroborating the paper-style category. It never removes secondary reference support from paper-style counts. This additional tier is not a paper-defined filter or calibrated error probability, and is unassessed with multiple reference partitions.".into(),
                "Coverage/clipping use distinct-source-read unions; variant depth counts alignment observations and may differ from plotted coverage. Circular-copy deduplication remains an adaptation. All contigs share one index so primary/secondary ranking and MAPQ use the complete assembly. The Rust mapper does not guarantee bit-identical minimap2 v2.28 alignments.".into(),
                "All observed small variants are streamed to small_variants.tsv; JSON/HTML retain bounded examples (prioritizing paper-style minority/unsupported sites with mapping-confidence annotations) and per-contig bins, including separate low-depth/conflict status. A circular deletion's exclusive end is unwrapped and can exceed contig length when wraps_origin is true. Gene IDs are local to a contig and resolve through genes.tsv. Gene overlap and non-triplet indel length indicate potential impact, not verified loss of function.".into(),
                "FragGeneScanRs gene-impact annotation covers all contigs. Contigs over 1 MiB use <=1 MiB windows with 16 kb overlap on each side and midpoint ownership; unusually long genes and boundary predictions may be incomplete. RP-eligible circles remain whole, preserving their original annotation policy.".into(),
                "Structural indel markers require >150 bp, following Figure 2; they are read evidence, not standalone confirmed errors.".into(),
                "Read-position pileups retain primary, secondary and supplementary placement geometry, strand, MAPQ and true clipped-end lengths. Equivalent artificial circular-index copies are collapsed; real circular-origin crossings do not create clipping. Hover previews and pinned windows load offline coordinate tiles with bounded caches. Displayed placement counts and unique source-read counts are distinct from coverage depth; partial tile loads are labelled. Base letters, qualities and destination-contig continuation colors are not assessed in this position-only viewer.".into(),
                "Chimeric-contig screening combines read-support breakpoints with flanking GC/coverage discontinuities. Its thresholds are an explicit heuristic inspired by Figure 2, not the paper's taxonomic classification. Taxonomy and single-copy-marker duplication are not assessed; no flag does not establish absence of a chimera.".into(),
            ], validation, circular_status, repeats, rp, gene_counts, variants, structure,
        })
    })?;
    let json_started = Instant::now();
    let mut json = BufWriter::new(File::create(config.out_dir.join("report.json"))?);
    serde_json::to_writer(&mut json, &report)?;
    json.flush()?;
    let json_elapsed = json_started.elapsed();
    let summary_started = Instant::now();
    let mut summary = BufWriter::new(File::create(config.out_dir.join("summary.tsv"))?);
    writeln!(
        summary,
        "contig\tlength\tcircular\tmean_depth\tzero_gaps_gt_1kb\texact_clipping_flags\tconservative_clipping_alarms\trepeat_fraction\trepeat_rich_circle\trp_families\trp_circle\tgc_fraction\tsnv_sites\tindel_sites\tunsupported_snvs\tminority_snvs\tunsupported_indels\tminority_indels\tcallable_bases\taffected_genes\tpossible_chimera\tstructural_candidates\tmapping_confident_unsupported_snvs\tmapping_confident_minority_snvs\tmapping_confident_unsupported_indels\tmapping_confident_minority_indels\tbaseline_variant_evidence_not_mapping_confident\tmapping_confidence_status"
    )?;
    for (i, c) in report.validation.contigs.iter().enumerate() {
        writeln!(
            summary,
            "{}\t{}\t{}\t{:.4}\t{}\t{}\t{}\t{:.6}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            c.id,
            c.length,
            report.circular_status[i].map_or("unknown", |v| if v { "true" } else { "false" }),
            c.mean_depth,
            c.zero_coverage_gaps.len(),
            c.paper_clipping_events.iter().filter(|e| e.flag).count(),
            c.clipping_alarms.len(),
            report.repeats[i].repeat_fraction,
            report.repeats[i].flag,
            report.rp[i].family_count,
            report.rp[i].flag,
            report.structure[i]
                .gc_fraction
                .map_or_else(|| "NA".into(), |v| format!("{v:.6}")),
            report.variants[i].snv_sites,
            report.variants[i].indel_sites,
            report.variants[i].unsupported_snvs,
            report.variants[i].minority_snvs,
            report.variants[i].unsupported_indels,
            report.variants[i].minority_indels,
            report.variants[i].callable_bases,
            report.variants[i].affected_genes.len(),
            report.structure[i].chimera.flag,
            report.structure[i].chimera.candidates.len(),
            report.variants[i].mapping_confident_unsupported_snvs,
            report.variants[i].mapping_confident_minority_snvs,
            report.variants[i].mapping_confident_unsupported_indels,
            report.variants[i].mapping_confident_minority_indels,
            report.variants[i].ambiguous_evidence_sites,
            report.variants[i].mapping_confidence_status
        )?;
    }
    summary.flush()?;
    let summary_elapsed = summary_started.elapsed();
    let html_started = Instant::now();
    pool.install(|| html::write_report(&config.out_dir, &report))?;
    log::info!(
        "Diagnostic report timing: JSON {:.3}s; summary TSV {:.3}s; HTML/SVG {:.3}s",
        json_elapsed.as_secs_f64(),
        summary_elapsed.as_secs_f64(),
        html_started.elapsed().as_secs_f64()
    );
    log::info!(
        "Diagnostics finished in {:.3}s; open {}",
        started.elapsed().as_secs_f64(),
        config.out_dir.join("report.html").display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeat_exports_keep_physical_loci_and_measured_identities() -> Result<()> {
        let mut state = 0x6a09_e667_f3bc_c909_u64;
        let motif: Vec<_> = (0..500)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                b"ACGT"[(state & 3) as usize]
            })
            .collect();
        let contigs = vec![ContigRecord {
            id: "repeat<>&".into(),
            sequence: [motif.clone(), vec![b'N'; 30], motif].concat(),
            coverage: 0.0,
            circular: false,
        }];
        let repeats = repeats::assess(&contigs)?;
        assert!(
            !repeats[0].flag,
            "a linear repeat is not a repeat-rich-circle flag"
        );
        assert!(
            repeats[0]
                .families
                .iter()
                .any(|f| f.observed_copy_count == Some(2))
        );
        let out = tempfile::tempdir()?;
        write_repeat_tables(out.path(), &contigs, &[Some(false)], &repeats)?;
        for name in [
            "repeat_summary.tsv",
            "repeat_alignments.tsv",
            "repeat_families.tsv",
        ] {
            let text = fs::read_to_string(out.path().join(name))?;
            let mut lines = text.lines();
            let columns = lines.next().unwrap().split('\t').count();
            for line in lines {
                assert_eq!(line.split('\t').count(), columns, "{name}");
                assert_eq!(line.split('\t').next(), Some("repeat<>&"));
            }
        }
        let text = fs::read_to_string(out.path().join("repeat_alignments.tsv"))?;
        let rows: Vec<Vec<_>> = text
            .lines()
            .skip(1)
            .map(|line| line.split('\t').collect())
            .collect();
        assert_eq!(rows.len(), repeats[0].alignments.len());
        assert!(rows.iter().any(|row| {
            row[2] == "0"
                && row[3] == "500"
                && row[4] == "530"
                && row[5] == "1030"
                && row[9] == "1.000000"
        }));
        let text = fs::read_to_string(out.path().join("repeat_families.tsv"))?;
        assert!(
            text.lines()
                .skip(1)
                .any(|line| line.split('\t').nth(5) == Some("2"))
        );
        Ok(())
    }
    #[test]
    fn gzipped_metamdbg_headers_supply_topology_without_sidecar() -> Result<()> {
        use flate2::{Compression, write::GzEncoder};
        let dir = tempfile::tempdir()?;
        let fasta = dir.path().join("contigs.fasta.gz");
        let mut writer = GzEncoder::new(File::create(&fasta)?, Compression::default());
        writer.write_all(b">ctg0 length=8 coverage=23.50 circular=yes\nACGTACGT\n>ctg1 length=4 coverage=11.00 circular=no\nACGT\n>renamed_circular_contig\nACGT\n")?;
        writer.finish()?;
        let (records, status) = load_contigs(&fasta, None)?;
        assert_eq!(status, vec![Some(true), Some(false), None]);
        assert_eq!(records[0].sequence, b"ACGTACGT");
        assert!(records[0].circular && !records[1].circular);
        // Explicit topology is still required for an arbitrary renamed ID;
        // merely containing the word "circular" is not a topology declaration.
        assert!(!records[2].circular);
        let metadata = dir.path().join("metadata.tsv");
        fs::write(&metadata, "contig\tcircular\nctg0\tfalse\n")?;
        assert!(load_contigs(&fasta, Some(&metadata)).is_err());
        Ok(())
    }

    #[test]
    fn topology_is_explicit_and_metadata_never_invents_linear_labels() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let fasta = dir.path().join("contigs.fasta");
        fs::write(&fasta, ">a\nACGT\n>b circular=true\nACGT\n>c\nACGT\n")?;
        fs::write(
            dir.path().join("contig_classification.tsv"),
            "contig\tlength\tcircular\na\t4\tfalse\nb\t4\ttrue\n",
        )?;
        let (_, status) = load_contigs(&fasta, None)?;
        assert_eq!(status, vec![Some(false), Some(true), None]);
        fs::write(dir.path().join("bad.gfa"), "S\tb\tACGT\tTP:Z:linear\n")?;
        assert!(load_contigs(&fasta, Some(&dir.path().join("bad.gfa"))).is_err());
        Ok(())
    }
    #[test]
    fn duplicated_identifiers_are_rejected() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let fasta = dir.path().join("contigs.fasta");
        fs::write(&fasta, ">a\nACGT\n>a\nACGT\n")?;
        assert!(load_contigs(&fasta, None).is_err());
        Ok(())
    }
    #[test]
    fn tsv_identifiers_can_equal_gfa_record_names() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let file = dir.path().join("topology.tsv");
        fs::write(&file, "contig\tcircular\nS\ttrue\nL\tfalse\n")?;
        let labels = read_topology(&file)?;
        assert_eq!(labels.get("S").map(|s| s.circular), Some(true));
        assert_eq!(labels.get("L").map(|s| s.circular), Some(false));
        Ok(())
    }
    #[test]
    fn stale_topology_lengths_fail_before_annotation() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let fasta = dir.path().join("contigs.fasta");
        fs::write(&fasta, ">a\nACGT\n")?;
        fs::write(
            dir.path().join("contig_classification.tsv"),
            "contig\tlength\tcircular\na\t5\ttrue\n",
        )?;
        assert!(load_contigs(&fasta, None).is_err());
        fs::remove_file(dir.path().join("contig_classification.tsv"))?;
        fs::write(
            dir.path().join("assembly_graph.gfa"),
            "H\tVN:Z:1.0\nS\ta\t*\tLN:i:5\tTP:Z:circular\n",
        )?;
        assert!(load_contigs(&fasta, None).is_err());
        Ok(())
    }
}
