use crate::{
    dedup::{self, ContigClass, ContigClassification, ContigRecord, DedupConfig},
    io::write_fasta,
    metamdbg::{ContigLink, MetaConfig, MetaContig, MetaGraphStats, MetaMdbg},
    metamdbg_basespace::{self, BaseSpaceConfig, BaseSpaceStats, native_contig_tokens},
    metamdbg_finalize::{self, FinalizeConfig, FinalizeStats, UsedRead},
    metamdbg_graph_reads::NativeGraphReadStats,
    metamdbg_postprocess::{self, InitialRepeatData, PostprocessConfig, PostprocessStats},
    minimizer::{DensitySelector, SketchConfig, metamdbg_last_k, metamdbg_spacing},
    overlap::{self, Overlap},
    store::{GraphSketchSource, InputStats, ReadStore, ReadStoreSnapshot},
    windowed_graph_reads::WindowedGraphReadStore,
};
use anyhow::{Context, Result, ensure};
use log::info;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AssemblyConfig {
    /// PacBio HiFi or nanopore FASTA/FASTQ inputs (plain or gzip).
    pub inputs: Vec<PathBuf>,
    /// Correct nanopore minimizer reads before graph construction.
    pub nanopore: bool,
    pub out_dir: PathBuf,
    /// Worker threads; defaults to all logical CPU cores.
    pub threads: usize,
    /// Budget for base-space partitions; the solid graph remains resident.
    pub memory_gb: usize,
    /// Estimated concurrent final-mask query memory in MiB; zero selects automatically.
    #[serde(default)]
    pub mask_memory_mb: usize,
    /// Estimated concurrent circular-overlap memory in MiB; zero selects automatically.
    #[serde(default)]
    pub circular_memory_mb: usize,
    /// Parent directory for temporary packed reads and graph partitions.
    pub temp_dir: Option<PathBuf>,
    /// Maximum bytes in a streamed minimizer-read batch (one read must fit).
    pub batch_bases: usize,
    /// Disk hash partitions used to count k-min-mers.
    pub partitions: usize,
    /// Optional read length filter; the native graph profile keeps all lengths.
    pub min_read_length: usize,
    pub min_contig_length: usize,
    pub minimizer_length: usize,
    /// Fraction of the canonical k-mer universe admitted for assembly.
    pub density: f64,
    /// Universal admission hash; old saved configurations are checked against
    /// their persisted source-store selector before reuse.
    #[serde(default = "default_minimizer_hash")]
    pub minimizer_hash: DensitySelector,
    /// Opt into the previous window selector; overrides universal sampling.
    #[serde(default)]
    pub minimizer_window: Option<usize>,
    /// Disable HiFi homopolymer compression (experimental profile override).
    pub no_hpc: bool,
    /// First k-min-mer size; the pinned native profile starts at 4.
    pub k_min: usize,
    /// Final k-min-mer size; 0 uses the native raw-read N50/density rule.
    pub k_max: usize,
    /// Initial abundance threshold; 0 enables the native low-depth rescue.
    pub min_abundance: u32,
    pub max_tip_length: usize,
    pub max_bubble_length: usize,
    /// Polish nanopore contigs after assembly; HiFi polishing is always enabled.
    pub polish: bool,
    /// Maximum donors per matched minimizer position during nanopore correction.
    pub correction_depth: usize,
    /// Dense minimizer fraction used to filter nanopore correction overlaps.
    pub correction_density: f64,
    /// Minimum estimated identity for nanopore correction, as a fraction.
    pub correction_identity: f64,
    pub correction_min_overlap: usize,
    /// Skip TurboANI classification; the native DNA interval mask still runs.
    pub skip_dedup: bool,
    /// ANI threshold in percent.
    pub duplicate_ani: f64,
    pub alternate_ani: f64,
    /// Retain packed reads, native stage paths, and temporary graph files.
    pub keep_intermediates: bool,
}

pub fn available_threads() -> usize {
    num_cpus::get().max(1)
}

#[derive(Serialize, Deserialize)]
struct ReconstructionFragment {
    contig: String,
    original_path: usize,
    source_token_start: usize,
    source_token_end: usize,
    source_path_tokens: usize,
    original_circular: bool,
    circular: bool,
    retained_left_dna_endpoint: bool,
    retained_right_dna_endpoint: bool,
}

#[derive(Serialize, Deserialize)]
struct NativePiecePath {
    contig: String,
    original_path: usize,
    source_k: usize,
    source_token_start: usize,
    source_token_end: usize,
    circular: bool,
    minimizer_coordinates_stage: String,
    dna_before_finalization_bases: usize,
    dna_final_start: usize,
    dna_final_end: usize,
    tokens: Vec<u64>,
    read_path: Vec<usize>,
}

#[derive(Serialize, Deserialize)]
pub struct NativeIterationStats {
    #[serde(flatten)]
    pub graph: MetaGraphStats,
    pub cutoffs: Vec<f64>,
    pub rescued_kminmers: usize,
    pub cumulative_archived_contigs: usize,
}

#[derive(Serialize)]
pub struct RunStats {
    pub schema_version: usize,
    pub version: String,
    pub graph_method: String,
    pub graph_stat_units: String,
    pub status: String,
    pub config: AssemblyConfig,
    /// Resolved scheme/hash configuration; persisted independently of CLI defaults.
    pub minimizer_selector: SketchConfig,
    pub reads: usize,
    pub bases: u64,
    pub source_bases: u64,
    pub read_n50_native: usize,
    pub last_k: usize,
    pub palindrome_purge_last_k: usize,
    pub read_correction: Option<crate::metamdbg_correction::NativeCorrectionStats>,
    pub post_assembly_polish: bool,
    pub filtered_reads: usize,
    pub filtered_bases: u64,
    pub sketch_minimizers: usize,
    pub graph_minimizers: usize,
    pub graph_reads: NativeGraphReadStats,
    pub iterations: Vec<NativeIterationStats>,
    pub minimizer_postprocessing: PostprocessStats,
    pub basespace: BaseSpaceStats,
    pub polishing: Option<crate::metamdbg_polish::PolishStats>,
    pub native_finalization: FinalizeStats,
    pub contigs: usize,
    pub primary_contigs: usize,
    pub alternate_contigs: usize,
    pub duplicate_contigs: usize,
    pub primary_bases: usize,
    /// Conventional descending-length primary-contig N50, unlike read_n50_native.
    pub n50: usize,
    pub wall_seconds: f64,
    pub peak_rss_bytes: u64,
    pub memory_strategy: String,
    pub packed_read_bytes: u64,
    pub read_index_bytes: usize,
    pub intermediate_directory: Option<PathBuf>,
    pub stage_seconds: HashMap<String, f64>,
    pub engines: HashMap<String, String>,
}

fn default_minimizer_hash() -> DensitySelector {
    DensitySelector::Murmur3
}

pub fn sketch_config(c: &AssemblyConfig) -> SketchConfig {
    SketchConfig {
        k: c.minimizer_length,
        density: c.minimizer_window.map_or(c.density, |window| 2.0 / (window as f64 + 1.0)),
        homopolymer_compression: !c.no_hpc && !c.nanopore,
        window_size: c.minimizer_window,
        density_selector: if c.minimizer_window.is_some() {
            DensitySelector::SimdNtHash
        } else {
            c.minimizer_hash
        },
    }
}

pub fn assemble(c: &AssemblyConfig) -> Result<RunStats> {
    assemble_source(c, AssemblySource::Fastx)
}

/// Developer replay of a previously retained native source store. Use the
/// original saved AssemblyConfig; only resource and output paths should change.
/// The original FASTX files are not reopened, and source data files remain
/// owned by their retained snapshot after this call returns or fails.
pub fn assemble_retained(
    c: &AssemblyConfig,
    snapshot: &ReadStoreSnapshot,
    input: &InputStats,
) -> Result<RunStats> {
    assemble_source(c, AssemblySource::Retained { snapshot, input })
}

/// Developer-only replay of an already constructed HiFi graph. The saved
/// config and materialized graph source are checked before reusing graph
/// results; all postgraph processing uses the normal assembly tail. A saved
/// artifact does not establish which Rust graph implementation generated it.
/// Callers must preserve that external provenance and rebuild graph stages
/// after a graph algorithm change.
pub fn assemble_retained_graph(
    c: &AssemblyConfig,
    snapshot: &ReadStoreSnapshot,
    input: &InputStats,
    retained_dir: &Path,
    initial_repeat_dir: &Path,
) -> Result<RunStats> {
    validate_retained_graph_config(c, snapshot, input, retained_dir)?;
    assemble_source(
        c,
        AssemblySource::RetainedGraph {
            snapshot,
            input,
            retained_dir,
            initial_repeat_dir,
        },
    )
}

#[derive(Clone, Copy)]
enum AssemblySource<'a> {
    Fastx,
    Retained {
        snapshot: &'a ReadStoreSnapshot,
        input: &'a InputStats,
    },
    RetainedGraph {
        snapshot: &'a ReadStoreSnapshot,
        input: &'a InputStats,
        retained_dir: &'a Path,
        initial_repeat_dir: &'a Path,
    },
}

fn assemble_source(c: &AssemblyConfig, source: AssemblySource<'_>) -> Result<RunStats> {
    ensure!(
        c.density.is_finite() && c.density > 0.0 && c.density <= 1.0,
        "--density must be in (0,1]"
    );
    sketch_config(c).validate()?;
    ensure!(c.threads > 0, "--threads must be positive");
    ensure!(
        c.memory_gb > 0 && c.memory_gb <= 1024 && c.batch_bases > 0 && c.partitions <= 5000,
        "memory/batch bounds must be positive and partitions <=5000"
    );
    ensure!(
        c.k_min >= 2 && (c.k_max == 0 || c.k_max >= c.k_min + 2),
        "require k-min >=2 and k-max >=k-min+2 (or k-max=0)"
    );
    ensure!(
        c.min_contig_length >= 50,
        "--min-contig-length must be at least 50"
    );
    ensure!(
        (2..=64).contains(&c.correction_depth) && c.correction_min_overlap > 0,
        "correction depth must be 2..64 and correction minimum overlap must be positive"
    );
    ensure!(
        c.correction_identity.is_finite() && (0.5..=1.0).contains(&c.correction_identity),
        "--correction-identity must be a fraction in [0.5,1]"
    );
    ensure!(c.nanopore || !c.polish, "--polish requires --nanopore");
    if c.nanopore {
        ensure!(
            c.correction_density.is_finite()
                && c.correction_density > 0.0
                && c.correction_density <= if c.minimizer_window.is_some() { 0.5 } else { 1.0 },
            "--correction-density must be in (0,1] (at most 0.5 in window mode)"
        );
    }
    ensure!(
        c.duplicate_ani.is_finite()
            && c.alternate_ani.is_finite()
            && (0.0..=100.0).contains(&c.duplicate_ani)
            && (0.0..=100.0).contains(&c.alternate_ani)
            && c.alternate_ani <= c.duplicate_ani,
        "ANI thresholds must satisfy 0 <= alternate <= duplicate <= 100"
    );
    if matches!(source, AssemblySource::Fastx) {
        for input in &c.inputs {
            let file_type = fs::metadata(input)
                .with_context(|| format!("reading FASTX input metadata {}", input.display()))?
                .file_type();
            #[cfg(unix)]
            let supported = {
                use std::os::unix::fs::FileTypeExt;
                file_type.is_file() || file_type.is_fifo()
            };
            #[cfg(not(unix))]
            let supported = file_type.is_file();
            ensure!(
                supported,
                "FASTX input is not a regular file or named pipe: {}",
                input.display()
            );
        }
    }
    ensure!(
        !c.out_dir.exists() || fs::read_dir(&c.out_dir)?.next().is_none(),
        "output directory must be absent or empty: {}",
        c.out_dir.display()
    );
    fs::create_dir_all(&c.out_dir)?;
    fs::write(
        c.out_dir.join("RUNNING"),
        format!("TurboASM {}\n", env!("CARGO_PKG_VERSION")),
    )?;
    let result: Result<RunStats> = (|| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(c.threads)
            .thread_name(|index| format!("turboasm-{index}"))
            .build()?;
        pool.install(|| assemble_inner(c, source))
    })();
    let _ = fs::remove_file(c.out_dir.join("RUNNING"));
    if let Err(error) = &result {
        let _ = fs::write(c.out_dir.join("FAILED"), format!("{error:#}\n"));
    }
    result
}

struct GraphAssembly {
    contigs: Vec<MetaContig>,
    links: Vec<ContigLink>,
    iterations: Vec<NativeIterationStats>,
    graph_minimizers: usize,
}

fn load_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    serde_json::from_reader(BufReader::new(File::open(path)?))
        .with_context(|| format!("load checkpoint {}", path.display()))
}

fn validate_retained_graph_config(
    c: &AssemblyConfig,
    snapshot: &ReadStoreSnapshot,
    input: &InputStats,
    retained_dir: &Path,
) -> Result<()> {
    ensure!(
        !c.nanopore,
        "retained graph replay currently supports HiFi only"
    );
    let saved: AssemblyConfig = load_json(&retained_dir.join("assembly_config.json"))?;
    let mut requested = serde_json::to_value(c)?;
    let mut original = serde_json::to_value(&saved)?;
    // Historical defaults derived a window even when the CLI option was absent.
    // The persisted selector is authoritative; never reinterpret old tokens
    // using this binary's new universal-sampling default.
    let requested_selector = sketch_config(c);
    let original_selector = snapshot.sketch_config.unwrap_or_else(|| sketch_config(&saved));
    for (value, selector) in [(&mut requested, requested_selector), (&mut original, original_selector)] {
        value["density"] = serde_json::to_value(selector.effective_density())?;
        value["minimizer_window"] = serde_json::to_value(selector.window_size)?;
        value["minimizer_hash"] = serde_json::to_value(if selector.window_size.is_some() {
            DensitySelector::SimdNtHash
        } else {
            selector.density_selector
        })?;
    }
    for field in [
        "out_dir",
        "threads",
        "memory_gb",
        "mask_memory_mb",
        "circular_memory_mb",
        "temp_dir",
        "batch_bases",
        "partitions",
        "keep_intermediates",
        "skip_dedup",
    ] {
        requested.as_object_mut().unwrap().remove(field);
        original.as_object_mut().unwrap().remove(field);
    }
    ensure!(
        requested == original,
        "retained graph config differs: only output/resource settings and skip_dedup may change"
    );
    let saved_snapshot: ReadStoreSnapshot =
        load_json(&retained_dir.join("read_store_snapshot.json"))?;
    let saved_input: InputStats = load_json(&retained_dir.join("input_stats.json"))?;
    ensure!(
        serde_json::to_value(snapshot)? == serde_json::to_value(saved_snapshot)?
            && serde_json::to_value(input)? == serde_json::to_value(saved_input)?,
        "retained source snapshot/statistics differ from the graph checkpoint"
    );
    ensure!(
        snapshot.excluded_minimizers.is_empty(),
        "HiFi checkpoint has an unexpected excluded-token source view"
    );
    Ok(())
}

fn file_crc32(path: &Path) -> Result<serde_json::Value> {
    let mut input = BufReader::new(File::open(path)?);
    let bytes = input.get_ref().metadata()?.len();
    let mut crc = flate2::Crc::new();
    let mut buffer = [0u8; 65536];
    loop {
        let n = input.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        crc.update(&buffer[..n]);
    }
    Ok(serde_json::json!({"path":fs::canonicalize(path)?,"bytes":bytes,"crc32":crc.sum()}))
}

#[allow(clippy::too_many_arguments)]
fn load_retained_graph(
    c: &AssemblyConfig,
    input: &InputStats,
    retained_dir: &Path,
    initial_repeat_dir: &Path,
    scratch: &Path,
    last_k: usize,
    purge_last_k: usize,
) -> Result<(GraphAssembly, NativeGraphReadStats)> {
    info!("Validating retained HiFi graph and ordered graph-read CRC before downstream replay");
    let graph_read_stats: NativeGraphReadStats =
        load_json(&retained_dir.join("graph_read_store.json"))?;
    ensure!(
        graph_read_stats.first_k == c.k_min
            && graph_read_stats.purge_last_k == purge_last_k
            && graph_read_stats.reads == input.reads
            && graph_read_stats.token_bytes == if c.minimizer_length <= 16 { 4 } else { 8 },
        "retained graph-read k/profile/count metadata differs from saved source configuration"
    );
    let graph_read_path = initial_repeat_dir.join("native_graph_reads.bin");
    let graph_reads = WindowedGraphReadStore::reopen_retained(
        &graph_read_path,
        &graph_read_stats,
        c.batch_bases,
    )?;
    drop(graph_reads);
    let contigs: Vec<MetaContig> = load_json(&retained_dir.join("graph_minimizer_contigs.json"))?;
    let links: Vec<ContigLink> = load_json(&retained_dir.join("graph_contig_links.json"))?;
    let iterations: Vec<NativeIterationStats> =
        load_json(&retained_dir.join("graph_iterations.json"))?;
    ensure!(
        !contigs.is_empty()
            && contigs.iter().all(|p| !p.tokens.is_empty()
                && p.coverage.is_finite()
                && p.coverage >= 0.0
                && (c.k_min..=last_k).contains(&p.source_k)),
        "retained graph contains invalid minimizer paths"
    );
    ensure!(
        iterations.len() == last_k - c.k_min + 1
            && iterations
                .iter()
                .enumerate()
                .all(|(i, p)| p.graph.k == c.k_min + i
                    && p.cutoffs.iter().all(|x| x.is_finite() && *x >= 0.0)),
        "retained graph does not contain the complete original k schedule"
    );
    ensure!(
        links.iter().all(|&(a, ao, b, bo)| a < contigs.len()
            && b < contigs.len()
            && matches!(ao, '+' | '-')
            && matches!(bo, '+' | '-')),
        "retained graph link endpoint/orientation is invalid"
    );
    let mut files = serde_json::Map::new();
    for name in [
        "graph_minimizer_contigs.json",
        "graph_contig_links.json",
        "graph_iterations.json",
        "graph_read_store.json",
        "assembly_config.json",
        "input_stats.json",
        "read_store_snapshot.json",
    ] {
        files.insert(name.into(), file_crc32(&retained_dir.join(name))?);
    }
    for name in ["initial-repeat-keys.bin", "initial-repeat-unitigs.bin"] {
        files.insert(name.into(), file_crc32(&initial_repeat_dir.join(name))?);
    }
    let provenance = serde_json::json!({
        "schema_version":1,
        "scope":"Developer-only HiFi graph checkpoint replay; original graph construction reused; identical normal downstream assembly tail",
        "graph_algorithm_revision_verified":false,
        "supplied_graph_trust":"Supplied historical graph artifacts are trusted after format/config/CRC checks; these checks do not establish graph algorithm version or biological correctness",
        "caller_responsibility":"Record original graph binary/source revision externally; a graph implementation change requires fresh graph construction for a current whole-pipeline comparison",
        "retained_graph_directory":fs::canonicalize(retained_dir)?,
        "initial_repeat_directory":fs::canonicalize(initial_repeat_dir)?,
        "materialized_graph_read_file":fs::canonicalize(graph_read_path)?,
        "materialized_graph_reads":graph_read_stats,
        "ordered_graph_read_body_crc_validated":true,
        "source_FASTX_reopened":false,
        "source_DNA_quality_or_sketch_files_copied":false,
        "initial_repeat_files_reused_read_only":true,
        "input_files":files,
        "current_wall_time_includes_original_graph_construction":false
    });
    write_json(&c.out_dir.join("retained_graph_replay.json"), &provenance)?;
    write_json(&scratch.join("retained_graph_refs.json"), &provenance)?;
    Ok((
        GraphAssembly {
            contigs,
            links,
            iterations,
            graph_minimizers: graph_read_stats.minimizers,
        },
        graph_read_stats,
    ))
}

fn assemble_graph(
    source: &impl GraphSketchSource,
    c: &AssemblyConfig,
    last_k: usize,
    partitions: usize,
    scratch: &Path,
    stage_seconds: &mut HashMap<String, f64>,
    known_graph_minimizers: usize,
) -> Result<GraphAssembly> {
    let graph_minimizers = known_graph_minimizers;
    let mut engine = MetaMdbg::new(MetaConfig {
        first_k: c.k_min,
        minimizer_spacing: metamdbg_spacing(sketch_config(c).effective_density()),
        max_tip_bp: c.max_tip_length,
        max_bubble_bp: c.max_bubble_length,
        min_abundance: c.min_abundance,
        partitions,
        batch_bytes: c.batch_bases,
    })?;
    let initial_k = c.k_min + 1;
    let mut iterations = Vec::new();
    for k in c.k_min..=last_k {
        let begin = Instant::now();
        let pass = engine.advance_observed_with_outputs(
            source,
            k,
            scratch,
            k == initial_k || c.keep_intermediates,
            k == last_k,
            |phase, _, support| {
                if k == initial_k && phase == "raw_unitigs" {
                    write_initial_abundances(&scratch.join("initial-repeat-keys.bin"), k, support)?;
                }
                Ok(())
            },
        )?;
        if k == initial_k {
            write_initial_unitigs(&scratch.join("initial-repeat-unitigs.bin"), &pass.contigs)?;
        }
        if c.keep_intermediates {
            write_json_gzip(
                &c.out_dir.join(format!("paths.k{k}.json.gz")),
                &pass.contigs,
            )?;
        }
        info!(
            "k'={k}: {} keys, {} contigs ({:.2}s); peak RSS {:.3} GB",
            pass.stats.admitted_kminmers,
            pass.stats.selected_contigs,
            begin.elapsed().as_secs_f64(),
            peak_rss_bytes() as f64 / 1e9,
        );
        log::debug!(
            "k'={k}: {} raw unitigs, {} bidirected links, {} short archives, {} rescued keys",
            pass.stats.raw_unitigs,
            pass.stats.raw_bidirected_links,
            pass.archived_contigs,
            pass.rescued_nodes
        );
        stage_seconds.insert(format!("k{k}_native_graph"), begin.elapsed().as_secs_f64());
        for (phase, seconds) in &pass.phase_seconds {
            stage_seconds.insert(format!("k{k}_graph_{phase}"), *seconds);
        }
        iterations.push(NativeIterationStats {
            graph: pass.stats,
            cutoffs: pass.cutoffs,
            rescued_kminmers: pass.rescued_nodes,
            cumulative_archived_contigs: pass.archived_contigs,
        });
    }
    let (contigs, links) = engine.into_contigs_with_links();
    ensure!(
        !contigs.is_empty(),
        "native graph selection produced no contigs; check read depth, density, and input quality"
    );
    Ok(GraphAssembly {
        contigs,
        links,
        iterations,
        graph_minimizers,
    })
}

// Spool the initial first+1 lookup to avoid retaining a second graph-sized key
// HashMap throughout all later multiplex passes. These are local scratch files.
fn write_initial_abundances(
    path: &Path,
    k: usize,
    values: &crate::metamdbg_keys::KeyTable,
) -> Result<()> {
    let mut out = BufWriter::new(File::create(path)?);
    out.write_all(b"TASMIRK1")?;
    out.write_all(&(k as u64).to_le_bytes())?;
    out.write_all(&(values.len() as u64).to_le_bytes())?;
    for (key, abundance) in values.iter() {
        ensure!(
            key.len() == k,
            "initial repeat key length differs from source k"
        );
        for token in key.iter() {
            out.write_all(&token.to_le_bytes())?;
        }
        out.write_all(&abundance.to_le_bytes())?;
    }
    out.flush()?;
    Ok(())
}
fn write_initial_unitigs(path: &Path, contigs: &[MetaContig]) -> Result<()> {
    let mut out = BufWriter::new(File::create(path)?);
    out.write_all(b"TASMIRU1")?;
    out.write_all(&(contigs.len() as u64).to_le_bytes())?;
    for contig in contigs {
        let tokens = native_contig_tokens(contig);
        out.write_all(&(tokens.len() as u64).to_le_bytes())?;
        for token in tokens {
            out.write_all(&token.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}
fn read_u64(input: &mut impl Read) -> Result<u64> {
    let mut b = [0; 8];
    input.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn load_initial_repeat_data(scratch: &Path) -> Result<InitialRepeatData> {
    let mut input = BufReader::new(File::open(scratch.join("initial-repeat-keys.bin"))?);
    let mut magic = [0; 8];
    input.read_exact(&mut magic)?;
    ensure!(&magic == b"TASMIRK1", "invalid initial repeat key header");
    let k = usize::try_from(read_u64(&mut input)?)?;
    let count = usize::try_from(read_u64(&mut input)?)?;
    let mut key_abundances = crate::metamdbg_keys::KeyTable::with_capacity(k, 4, count);
    for _ in 0..count {
        let key = (0..k)
            .map(|_| read_u64(&mut input))
            .collect::<Result<Vec<_>>>()?;
        let mut b = [0; 4];
        input.read_exact(&mut b)?;
        key_abundances.insert(key, u32::from_le_bytes(b));
    }
    let mut input = BufReader::new(File::open(scratch.join("initial-repeat-unitigs.bin"))?);
    input.read_exact(&mut magic)?;
    ensure!(
        &magic == b"TASMIRU1",
        "invalid initial repeat unitig header"
    );
    let count = usize::try_from(read_u64(&mut input)?)?;
    let mut unitigs = Vec::with_capacity(count);
    for _ in 0..count {
        let n = usize::try_from(read_u64(&mut input)?)?;
        unitigs.push(
            (0..n)
                .map(|_| read_u64(&mut input))
                .collect::<Result<Vec<_>>>()?,
        );
    }
    key_abundances.rebind_paths(unitigs.iter().map(Vec::as_slice));
    Ok(InitialRepeatData {
        k,
        unitigs,
        key_abundances,
    })
}

fn assemble_inner(c: &AssemblyConfig, source: AssemblySource<'_>) -> Result<RunStats> {
    let begin = Instant::now();
    info!(
        "Starting assembly: {} input; {} worker threads; {} GB partition budget (not a process RAM limit)",
        if c.nanopore {
            "nanopore"
        } else {
            "PacBio HiFi"
        },
        c.threads,
        c.memory_gb
    );
    info!("Output directory: {}", c.out_dir.display());
    log::debug!(
        "Parallel work uses one shared {}-worker Rayon pool; ordered graph edits, k transitions and polishing pass/cohort barriers are preserved",
        rayon::current_num_threads()
    );
    let selector = sketch_config(c);
    if let Some(window) = selector.window_size {
        info!(
            "Assembly minimizers: canonical SIMD window selection, k={}, window={} k-mers ({} bases), nominal density={:.6}, homopolymer compression={}",
            selector.k, window, selector.window_span().expect("validated span"),
            selector.effective_density(), selector.homopolymer_compression
        );
    } else if selector.is_murmur3() {
        info!(
            "Assembly minimizers: native-compatible universal Murmur3 x64/128 (first 64 bits, seed 42), k={}, density={:.6}, homopolymer compression={}",
            selector.k, selector.density, selector.homopolymer_compression
        );
    } else {
        info!(
            "Assembly minimizers: SIMD universal canonical ntHash32 (sum, rotate 7), k={}, density={:.6}, homopolymer compression={}",
            selector.k, selector.density, selector.homopolymer_compression
        );
    }
    write_json(&c.out_dir.join("minimizer_selector.json"), &serde_json::json!({
        "profile": selector.profile_id(), "config": selector,
        "assembly_coordinate_profile": if selector.is_simd_profile() {
            "raw-dna-v1"
        } else {
            "native-hpc-run-v1"
        },
        "token_identity": "canonical packed ACTG word; hash is used only for admission",
        "token_encoding": if selector.is_simd_profile() {
            "little-endian ACTG"
        } else {
            "native big-endian ACTG"
        }
    }))?;
    let mut stage_seconds = HashMap::new();
    let mut time = Instant::now();
    let parent = c.temp_dir.clone().unwrap_or_else(std::env::temp_dir);
    fs::create_dir_all(&parent)?;
    let temporary = tempfile::Builder::new()
        .prefix("turboasm-")
        .tempdir_in(&parent)?;
    let scratch = temporary.path().to_owned();
    let _scratch_guard = if c.keep_intermediates {
        info!("Retaining intermediates in {}", scratch.display());
        let _ = temporary.keep();
        None
    } else {
        Some(temporary)
    };
    let (mut store, mut input) = match source {
        AssemblySource::Fastx => {
            info!("Streaming original reads and minimizer tokens/positions to disk");
            ReadStore::create_metamdbg(
                &c.inputs,
                c.min_read_length,
                sketch_config(c),
                &scratch,
                c.batch_bases,
            )?
        }
        AssemblySource::Retained { snapshot, input }
        | AssemblySource::RetainedGraph {
            snapshot, input, ..
        } => {
            info!(
                "Reopening retained native read store without FASTX parsing or source-data copying"
            );
            let store = ReadStore::reopen_snapshot(snapshot)?;
            store.validate_native_input_stats(input)?;
            store.validate_selector(sketch_config(c))?;
            (store, input.clone())
        }
    };
    if c.keep_intermediates {
        let snapshot = match source {
            AssemblySource::Fastx => store.persist_snapshot(&scratch)?,
            AssemblySource::Retained { snapshot, .. }
            | AssemblySource::RetainedGraph { snapshot, .. } => snapshot.clone(),
        };
        write_json(&c.out_dir.join("read_store_snapshot.json"), &snapshot)?;
        write_json(&c.out_dir.join("input_stats.json"), &input)?;
        write_json(&c.out_dir.join("assembly_config.json"), c)?;
    }
    record_stage(
        &mut stage_seconds,
        match source {
            AssemblySource::Fastx => "read_fastx_and_native_sketch_store",
            AssemblySource::Retained { .. } | AssemblySource::RetainedGraph { .. } => {
                "reopen_retained_native_sketch_store"
            }
        },
        time,
    );
    info!(
        "Input: {} reads, {} bases; {} reads / {} bases filtered; native read N50 {} bp; longest read {} bp",
        input.reads,
        input.bases,
        input.filtered_reads,
        input.filtered_bases,
        input.read_n50,
        input.max_read_length
    );
    let last_k = metamdbg_last_k(
        input.read_n50,
        selector.effective_density(),
        c.k_min,
        c.k_max,
    );
    let purge_last_k = metamdbg_last_k(input.read_n50, selector.effective_density(), c.k_min, 0);
    let packed_read_bytes = fs::metadata(store.packed_path())?.len();
    let read_index_bytes = store.resident_index_bytes();
    info!(
        "{} reads, {} bases; native read N50 {}; k'={}..{last_k}; palindrome purge through {purge_last_k}",
        input.reads, input.bases, input.read_n50, c.k_min
    );
    let (read_correction, graph_read_stats, graph) = if let AssemblySource::RetainedGraph {
        retained_dir,
        initial_repeat_dir,
        ..
    } = source
    {
        time = Instant::now();
        let (graph, graph_read_stats) = load_retained_graph(
            c,
            &input,
            retained_dir,
            initial_repeat_dir,
            &scratch,
            last_k,
            purge_last_k,
        )?;
        record_stage(
            &mut stage_seconds,
            "validate_retained_graph_checkpoint",
            time,
        );
        if c.keep_intermediates {
            write_json(&c.out_dir.join("graph_read_store.json"), &graph_read_stats)?;
            write_json(
                &c.out_dir.join("graph_minimizer_contigs.json"),
                &graph.contigs,
            )?;
            write_json(&c.out_dir.join("graph_contig_links.json"), &graph.links)?;
            write_json(&c.out_dir.join("graph_iterations.json"), &graph.iterations)?;
        }
        (None, graph_read_stats, graph)
    } else {
        let (corrected_mreads, read_correction) = if c.nanopore {
            info!("Correcting nanopore minimizer reads before graph construction");
            time = Instant::now();
            let (corrected, correction) = crate::metamdbg_correction::correct_mreads(
                &store,
                sketch_config(c),
                &crate::metamdbg_correction::NativeCorrectionConfig {
                    memory_gb: c.memory_gb,
                    batch_bases: c.batch_bases,
                    depth: c.correction_depth,
                    min_identity: c.correction_identity,
                    correction_density: c.correction_density,
                    min_overlap: c.correction_min_overlap,
                    first_k: c.k_min,
                    purge_last_k,
                },
                &scratch,
            )?;
            record_stage(&mut stage_seconds, "nanopore_read_correction", time);
            if c.keep_intermediates {
                fs::copy(
                    corrected.path(),
                    c.out_dir.join("corrected_minimizer_reads.bin"),
                )?;
            }
            // Native read_data_init is the original, repeat-filtered low-density
            // selection. Correction's separate dense-derived count also includes
            // reads rejected by initial complexity filtering, so count this view.
            store.set_excluded_minimizers(&correction.excluded_repetitive_tokens)?;
            input.sketch_minimizers = 0;
            store.for_each_sketch_batch(c.batch_bases, |reads| {
                for read in reads {
                    input.sketch_minimizers += read.segments.iter().map(Vec::len).sum::<usize>();
                }
                Ok(())
            })?;
            if c.keep_intermediates {
                let path = c.out_dir.join("read_store_snapshot.json");
                let mut snapshot: crate::store::ReadStoreSnapshot =
                    serde_json::from_reader(BufReader::new(File::open(&path)?))?;
                snapshot.excluded_minimizers = store.excluded_minimizers();
                write_json(&path, &snapshot)?;
                write_json(&c.out_dir.join("input_stats.json"), &input)?;
            }
            (Some(corrected), Some(correction))
        } else {
            (None, None)
        };
        let partitions = if c.partitions == 0 {
            ((input.bases / 20_000_000_000) as usize)
                .max(c.threads)
                .clamp(1, 5000)
        } else {
            c.partitions
        };
        info!(
            "Preparing graph minimizer reads; {} disk hash partitions",
            partitions
        );
        time = Instant::now();
        let graph_reads = if let Some(corrected) = &corrected_mreads {
            WindowedGraphReadStore::materialize_purged(
                corrected,
                c.k_min,
                purge_last_k,
                &scratch,
                c.batch_bases,
                if c.minimizer_length <= 16 { 4 } else { 8 },
            )?
        } else {
            WindowedGraphReadStore::materialize(
                &store,
                c.k_min,
                purge_last_k,
                &scratch,
                c.batch_bases,
                if c.minimizer_length <= 16 { 4 } else { 8 },
            )?
        };
        drop(corrected_mreads);
        let graph_read_stats = graph_reads.stats().clone();
        if c.keep_intermediates {
            fs::copy(graph_reads.path(), scratch.join("native_graph_reads.bin"))?;
            write_json(&c.out_dir.join("graph_read_store.json"), &graph_read_stats)?;
        }
        record_stage(&mut stage_seconds, "native_once_purged_graph_reads", time);
        time = Instant::now();
        info!(
            "Constructing multi-k minimizer graph: k'={}..{}",
            c.k_min, last_k
        );
        let graph = assemble_graph(
            &graph_reads,
            c,
            last_k,
            partitions,
            &scratch,
            &mut stage_seconds,
            graph_read_stats.minimizers,
        )?;
        drop(graph_reads);
        record_stage(&mut stage_seconds, "native_multi_k_graph", time);
        if c.keep_intermediates {
            write_json(
                &c.out_dir.join("graph_minimizer_contigs.json"),
                &graph.contigs,
            )?;
            write_json(&c.out_dir.join("graph_contig_links.json"), &graph.links)?;
            write_json(&c.out_dir.join("graph_iterations.json"), &graph.iterations)?;
        }
        (read_correction, graph_read_stats, graph)
    };
    time = Instant::now();
    let initial_directory = match source {
        AssemblySource::RetainedGraph {
            initial_repeat_dir, ..
        } => initial_repeat_dir,
        _ => &scratch,
    };
    let initial = load_initial_repeat_data(initial_directory)?;
    ensure!(
        initial.k == c.k_min + 1,
        "retained initial repeat k differs from graph configuration"
    );
    info!(
        "Preparing {} graph contigs with native archive, overlap, and repeat processing",
        graph.contigs.len()
    );
    let prepared = metamdbg_postprocess::prepare(
        &graph.contigs,
        &initial,
        &store,
        &PostprocessConfig {
            last_k,
            density: sketch_config(c).effective_density(),
            memory_gb: c.memory_gb,
            batch_bases: c.batch_bases,
        },
    )?;
    drop(initial);
    // Reconstruction needs the prepared spellings. Original graph paths are
    // now provenance-only: retain their thin metadata, not another token set.
    let original_paths: Vec<_> = graph
        .contigs
        .iter()
        .map(|path| (path.tokens.len(), path.circular, path.source_k))
        .collect();
    drop(graph.contigs);
    release_completed_phase_memory();
    if c.keep_intermediates {
        write_json(
            &c.out_dir.join("prepared_minimizer_contigs.json"),
            &prepared.contigs,
        )?;
    }
    record_stage(&mut stage_seconds, "native_minimizer_postprocessing", time);
    time = Instant::now();
    info!("Planning native read partitions for reconstruction and polishing");
    let base_config = BaseSpaceConfig {
        memory_gb: c.memory_gb,
        batch_bases: c.batch_bases,
        min_contig_length: c.min_contig_length,
        nanopore: c.nanopore,
        density: sketch_config(c).effective_density(),
    };
    let plan_started = Instant::now();
    let mut plan =
        metamdbg_basespace::prepare_reconstruction(&prepared.contigs, &store, &base_config)?;
    let mut reconstruction_seconds = plan_started.elapsed().as_secs_f64();
    let mut polish_seconds = 0.0;
    let mut read_load_seconds = 0.0;
    let post_assembly_polish = !c.nanopore || c.polish;
    let mut polishing = post_assembly_polish.then(crate::metamdbg_polish::PolishStats::default);
    let mut base_stats = plan.stats();
    let mut completed_sequences = crate::sequence_spool::SequenceSpool::new(&scratch)?;
    let mut all_pieces = Vec::new();
    let mut used_ids = std::collections::BTreeSet::new();
    let partition_count = plan.partitions.len();
    let progress_step = partition_count.div_ceil(4).max(1);
    let cohort_concurrency = 4
        .min((c.threads / 4).max(1))
        .min((c.memory_gb / 8).max(1))
        .min(partition_count.max(1));
    info!(
        "Processing {} read partitions with up to {} concurrent cohorts: reconstruction{}",
        partition_count,
        cohort_concurrency,
        if post_assembly_polish {
            " and two-pass polishing"
        } else {
            " only"
        }
    );
    log::debug!(
        "Read stitching: metaMDBG native reconstruction; no identity cutoff; native strict/fallback overlap checks"
    );
    struct CohortOutcome {
        batch: metamdbg_basespace::BaseSpaceResult,
        used_ids: Vec<usize>,
        polishing: Option<crate::metamdbg_polish::PolishStats>,
        reconstruction_seconds: f64,
        polish_seconds: f64,
        wall_seconds: f64,
    }
    for (wave_id, wave) in plan.partitions.chunks(cohort_concurrency).enumerate() {
        let first_partition = wave_id * cohort_concurrency;
        let mut read_ids: Vec<_> = wave
            .iter()
            .flat_map(|partition| partition.read_ids.iter().copied())
            .collect();
        read_ids.sort_unstable();
        read_ids.dedup();
        let load_started = Instant::now();
        let reconstructed = store.with_partition_cache(&read_ids, |cached| {
            read_load_seconds += load_started.elapsed().as_secs_f64();
            // End the reconstruction read-cache scope before any polishing
            // index or donor panel is built. Cohort membership is unchanged.
            Ok(wave
                .par_iter()
                .enumerate()
                .map(|(offset, _)| -> Result<CohortOutcome> {
                    let partition_id = first_partition + offset;
                    let started = Instant::now();
                    let batch = metamdbg_basespace::reconstruct_prepared_partition(
                        &prepared.contigs,
                        &plan,
                        partition_id,
                        cached,
                        &base_config,
                        &scratch,
                    )?;
                    let reconstruction_seconds = started.elapsed().as_secs_f64();
                    // Native usedReads precedes polishing, which can remove a
                    // piece. Retain this exact selected-read pool for commit.
                    let used_ids = batch
                        .pieces
                        .iter()
                        .flat_map(|piece| piece.read_path.iter().copied())
                        .collect();
                    Ok(CohortOutcome {
                        batch,
                        used_ids,
                        polishing: None,
                        reconstruction_seconds,
                        polish_seconds: 0.0,
                        wall_seconds: reconstruction_seconds,
                    })
                })
                .collect::<Vec<Result<_>>>())
        })?;
        drop(read_ids);
        // Reconstruction has joined and its source cache is gone. Do not
        // carry idle overlap DP buffers into the polishing index/window work.
        release_completed_phase_memory();
        let outcomes: Vec<Result<_>> = reconstructed
            .into_par_iter()
            .map(|outcome| -> Result<CohortOutcome> {
                let mut outcome = outcome?;
                if post_assembly_polish {
                    let started = Instant::now();
                    outcome.polishing = Some(crate::metamdbg_polish::polish(
                        &mut outcome.batch.pieces,
                        &store,
                        &outcome.batch.recruitments,
                        &outcome.batch.partitions,
                        &crate::metamdbg_polish::PolishConfig {
                            memory_gb: c.memory_gb,
                            batch_bases: c.batch_bases,
                            nanopore: c.nanopore,
                            min_contig_length: c.min_contig_length,
                        },
                        &scratch,
                    )?);
                    outcome.polish_seconds = started.elapsed().as_secs_f64();
                    outcome.wall_seconds += outcome.polish_seconds;
                }
                Ok(outcome)
            })
            .collect();
        // Indexed collection and serial commit preserve the original cohort,
        // target and path-piece order regardless of task completion order.
        for (offset, outcome) in outcomes.into_iter().enumerate() {
            let partition_id = first_partition + offset;
            let outcome = outcome?;
            reconstruction_seconds += outcome.reconstruction_seconds;
            polish_seconds += outcome.polish_seconds;
            base_stats.add_reconstruction(&outcome.batch.stats);
            used_ids.extend(outcome.used_ids);
            if let (Some(total), Some(part)) = (&mut polishing, outcome.polishing) {
                total.add_partition(&part);
            }
            for mut piece in outcome.batch.pieces {
                // Completed cohorts must not accumulate ASCII DNA while later
                // cohorts hold source reads, mapper indexes and donor windows.
                let span = completed_sequences.push(&piece.contig.sequence)?;
                piece.contig.sequence = Vec::new();
                all_pieces.push((piece, span));
            }
            log::debug!(
                "Read partition {}/{} completed in {:.3}s; wave source cohort released",
                partition_id + 1,
                partition_count,
                outcome.wall_seconds
            );
            if (partition_id + 1) % progress_step == 0 || partition_id + 1 == partition_count {
                info!(
                    "Read partitions completed: {}/{}",
                    partition_id + 1,
                    partition_count
                );
            }
        }
        // Every cohort in the wave is joined and its DNA is now spooled.
        release_completed_phase_memory();
    }
    // Recruitment orientations are the only remaining plan input. Release
    // partition and placement-index arrays before restoring completed DNA.
    let recruitments = std::mem::take(&mut plan.recruitments);
    drop(plan);
    release_completed_phase_memory();
    // Stable sort preserves each target's original path-piece order, exactly
    // as restore_global_piece_order did before DNA was spooled.
    all_pieces.sort_by_key(|(piece, _)| piece.mapper_contig);
    stage_seconds.insert(
        "native_whole_read_reconstruction".into(),
        reconstruction_seconds,
    );
    stage_seconds.insert("native_two_pass_polishing".into(), polish_seconds);
    stage_seconds.insert("native_partition_read_loading".into(), read_load_seconds);
    record_stage(
        &mut stage_seconds,
        "native_partitioned_reconstruction_and_polishing",
        time,
    );
    info!(
        "Reconstruction: {} pieces / {} bases; {} split graph contigs; {} unreconstructed graph contigs",
        base_stats.output_contigs,
        base_stats.output_bases,
        base_stats.split_contigs,
        base_stats.unreconstructed_contigs
    );
    log::debug!(
        "Read-partition times: {:.3}s wave loading, {:.3}s reconstruction and {:.3}s polishing (cohort wall-time sums may overlap; combined stage records elapsed wall time)",
        read_load_seconds,
        reconstruction_seconds,
        polish_seconds
    );
    let used_read_records: Vec<_> = recruitments
        .iter()
        .filter(|placement| used_ids.contains(&placement.read_id))
        .map(|placement| UsedRead {
            read_id: placement.read_id,
            reverse: placement.reverse,
        })
        .collect();
    drop(used_ids);
    if c.keep_intermediates {
        write_json(
            &c.out_dir.join("used_read_orientations.json"),
            &used_read_records,
        )?;
    }
    if let Some(polish) = &polishing {
        info!(
            "Polishing: {} removed pieces; {} output bases; {} accepted donor alignments",
            polish.removed_contigs, polish.output_bases, polish.accepted_alignments
        );
        log::debug!(
            "Polishing drops: {} input bases; {} short/low-depth events; {} depth<=1 events; {} below-minimum events (reasons overlap)",
            polish.removed_input_bases,
            polish.removed_short_low_depth_contigs,
            polish.removed_coverage_le_one_contigs,
            polish.removed_below_minimum_length_contigs
        );
    } else {
        info!("Postassembly nanopore polishing disabled; enable with --polish");
    }
    drop(recruitments);
    let mut contigs = Vec::new();
    let mut fragments = Vec::new();
    let mut piece_paths = Vec::new();
    for (mut piece, span) in all_pieces {
        if span.bases < c.min_contig_length {
            continue;
        }
        piece.contig.sequence = completed_sequences.read(span)?;
        piece.contig.id = format!("contig_{:06}", contigs.len() + 1);
        let (original_tokens, original_circular, original_source_k) =
            original_paths[piece.original_path];
        let target = &prepared.contigs[piece.mapper_contig];
        let local_start = piece
            .minimizer_start
            .checked_sub(target.minimizer_start)
            .ok_or_else(|| {
                anyhow::anyhow!("reconstructed minimizer start precedes mapper target")
            })?;
        let local_end = piece
            .minimizer_end
            .checked_sub(target.minimizer_start)
            .ok_or_else(|| anyhow::anyhow!("reconstructed minimizer end precedes mapper target"))?;
        ensure!(
            local_start <= local_end && local_end <= target.tokens.len(),
            "reconstructed minimizer interval exceeds mapper target"
        );
        fragments.push(ReconstructionFragment {
            contig: piece.contig.id.clone(),
            original_path: piece.original_path,
            source_token_start: piece.minimizer_start,
            source_token_end: piece.minimizer_end,
            source_path_tokens: original_tokens
                + if original_circular {
                    original_source_k
                } else {
                    0
                },
            original_circular,
            circular: piece.contig.circular,
            retained_left_dna_endpoint: piece.retained_left_dna_endpoint,
            retained_right_dna_endpoint: piece.retained_right_dna_endpoint,
        });
        piece_paths.push(NativePiecePath {
            contig: piece.contig.id.clone(),
            original_path: piece.original_path,
            source_k: original_source_k,
            source_token_start: piece.minimizer_start,
            source_token_end: piece.minimizer_end,
            circular: piece.contig.circular,
            minimizer_coordinates_stage: "before_native_final_DNA_mask_and_trimming".into(),
            dna_before_finalization_bases: piece.contig.sequence.len(),
            dna_final_start: 0,
            dna_final_end: piece.contig.sequence.len(),
            tokens: target.tokens[local_start..local_end].to_vec(),
            read_path: piece.read_path,
        });
        contigs.push(piece.contig);
    }
    ensure!(
        !contigs.is_empty(),
        "no reconstructed contigs passed the native source-support and minimum-length filters"
    );
    drop(completed_sequences);
    let original_path_count = original_paths.len();
    drop(original_paths);
    drop(prepared.contigs);
    time = Instant::now();
    info!(
        "Finalizing {} contigs: DNA interval masking, used-read support and circular closure",
        contigs.len()
    );
    // Preserve the DNA before the pin's 0.90 identity interval mask. This is
    // independent of the requested TurboANI classification that follows.
    write_fasta(
        &c.out_dir.join("pre_derep_contigs.fasta"),
        contigs
            .iter()
            .map(|contig| (contig.id.as_str(), contig.sequence.as_slice())),
    )?;
    ensure!(
        contigs.len() == piece_paths.len(),
        "reconstructed contigs lost their graph-path provenance"
    );
    let finalized = metamdbg_finalize::finalize_owned(
        contigs,
        &used_read_records,
        &store,
        &FinalizeConfig {
            memory_gb: c.memory_gb,
            mask_memory_mb: c.mask_memory_mb,
            circular_memory_mb: c.circular_memory_mb,
            min_contig_length: c.min_contig_length,
            nanopore: c.nanopore,
            batch_bases: c.batch_bases,
        },
        &scratch,
    )?;
    drop(used_read_records);
    write_json(
        &c.out_dir.join("native_finalization.json"),
        &finalized.decisions,
    )?;
    write_fasta(
        &c.out_dir.join("native_finalization_removed.fasta"),
        finalized
            .removed
            .iter()
            .map(|contig| (contig.id.as_str(), contig.sequence.as_slice())),
    )?;
    drop(finalized.removed);
    ensure!(
        finalized.decisions.len() == fragments.len(),
        "native finalizer lost per-contig provenance"
    );
    let mut final_fragments = Vec::new();
    let mut final_paths = Vec::new();
    for ((mut fragment, mut path), decision) in fragments
        .into_iter()
        .zip(piece_paths)
        .zip(&finalized.decisions)
    {
        ensure!(
            fragment.contig == decision.id && path.contig == decision.id,
            "native finalizer changed source order"
        );
        if !decision.kept {
            continue;
        }
        fragment.circular = decision.final_circular;
        path.circular = decision.final_circular;
        fragment.retained_left_dna_endpoint &= decision.final_start == 0;
        fragment.retained_right_dna_endpoint &= decision.final_end == decision.input_bases;
        let previous_start = path.dna_final_start;
        path.dna_final_start = previous_start + decision.final_start;
        path.dna_final_end = previous_start + decision.final_end;
        final_fragments.push(fragment);
        final_paths.push(path);
    }
    let contigs = finalized.contigs;
    let native_finalization = finalized.stats;
    info!(
        "Finalization: {} contigs / {} bases retained; {} mask-removed bases; {} terminal-trimmed bases; {} circular-overlap bases removed",
        native_finalization.output_contigs,
        native_finalization.output_bases,
        native_finalization.mask_removed_bases,
        native_finalization.terminal_trimmed_bases,
        native_finalization.circular_overlap_removed_bases
    );
    ensure!(
        !contigs.is_empty(),
        "no contigs survived native final masking/used-read trimming"
    );
    let path_links = remap_fragment_links(&graph.links, &final_fragments, original_path_count);
    drop(graph.links);
    let piece_paths = final_paths;
    record_stage(
        &mut stage_seconds,
        "native_final_DNA_mask_and_trimming",
        time,
    );
    write_json(
        &c.out_dir.join("reconstruction_fragments.json"),
        &final_fragments,
    )?;
    time = Instant::now();
    let labels = if c.skip_dedup {
        info!("TurboANI classification disabled");
        contigs
            .iter()
            .map(|_| ContigClassification::primary("ANI classification disabled"))
            .collect()
    } else {
        let ani_config = DedupConfig {
            duplicate_ani: c.duplicate_ani,
            alternate_ani: c.alternate_ani,
            ..DedupConfig::default()
        };
        info!(
            "TurboANI contig classification: k=16, minimum identity={}%; duplicate ANI >= {}%, alternate ANI >= {}%",
            ani_config.ani_min_identity.min(ani_config.alternate_ani),
            c.duplicate_ani,
            c.alternate_ani
        );
        let temporary = tempfile::Builder::new()
            .prefix("ani-")
            .tempdir_in(&scratch)?;
        dedup::classify_contigs(&contigs, &ani_config, temporary.path())?
    };
    record_stage(&mut stage_seconds, "ani_classification", time);
    time = Instant::now();
    info!("Writing assembly FASTA, graph and provenance files");
    write_assembly(&c.out_dir, &contigs, &labels, &piece_paths, &path_links)?;
    record_stage(&mut stage_seconds, "assembly_output", time);
    let primary: Vec<_> = contigs
        .iter()
        .zip(&labels)
        .filter(|(_, l)| l.class == ContigClass::Primary)
        .collect();
    let mut lengths: Vec<_> = primary.iter().map(|(r, _)| r.sequence.len()).collect();
    lengths.par_sort_unstable_by(|a, b| b.cmp(a));
    let total: usize = lengths.iter().sum();
    let longest = lengths.first().copied().unwrap_or(0);
    let at_least_100kb = lengths.iter().filter(|&&length| length >= 100_000).count();
    let at_least_1mb = lengths
        .iter()
        .filter(|&&length| length >= 1_000_000)
        .count();
    let circular_primary = primary.iter().filter(|(contig, _)| contig.circular).count();
    let mut cumulative = 0;
    let n50 = lengths
        .into_iter()
        .find(|n| {
            cumulative += n;
            cumulative * 2 >= total
        })
        .unwrap_or(0);
    let mut stats=RunStats {
        schema_version:7,version:env!("CARGO_PKG_VERSION").into(),
        graph_method:format!("metaMDBG compacted-unitig/multiplex graph with {}", selector.profile_id()),
        graph_stat_units:"admitted_kminmers counts canonical keys; raw_unitigs counts physical nodes; raw_bidirected_links counts reverse-complement link pairs (self-complementary links once); selected_contigs counts selected unitigs before minimizer postprocessing".into(),
        status:"complete".into(),config:c.clone(),minimizer_selector:selector,reads:input.reads,bases:input.bases,source_bases:input.bases,
        read_n50_native:input.read_n50,last_k,palindrome_purge_last_k:purge_last_k,
        read_correction,post_assembly_polish,filtered_reads:input.filtered_reads,filtered_bases:input.filtered_bases,
        sketch_minimizers:input.sketch_minimizers,graph_minimizers:graph.graph_minimizers,graph_reads:graph_read_stats,
        iterations:graph.iterations,minimizer_postprocessing:prepared.stats,basespace:base_stats,polishing,native_finalization,
        contigs:contigs.len(),primary_contigs:primary.len(),
        alternate_contigs:labels.iter().filter(|l|l.class==ContigClass::Alternate).count(),
        duplicate_contigs:labels.iter().filter(|l|l.class==ContigClass::Duplicate).count(),primary_bases:total,n50,
        wall_seconds:begin.elapsed().as_secs_f64(),peak_rss_bytes:peak_rss_bytes(),
        memory_strategy:"Streamed universal/window sketches; disk hash partitions; resident compacted unitig graph; packed immutable source reads; partitioned reconstruction and polishing".into(),
        packed_read_bytes,read_index_bytes,intermediate_directory:c.keep_intermediates.then_some(scratch),stage_seconds,
        engines:HashMap::from([
            ("sketch".into(),format!("{}; {}; canonical packed k-mer tokens and positions", selector.profile_id(), if selector.is_murmur3() { "fused rolling words and exact Murmur3 seed-42 integer admission" } else { "seq-hash 0.2.1 SIMD ntHash" })),
            ("graph".into(),"compact endpoints and exact packed keys; indexed unitig adjacency; metaMDBG 62951a74 graph/multiplex policies".into()),
            ("mapping".into(),overlap::ENGINE.into()),
            ("basespace_overlap_sketch".into(),"native k15/w10 no-HPC; SIMD word enumeration with native hash/window ranking".into()),
            ("consensus".into(),"local POA, minipoa-rs 0.2.0-derived with native quality-edge window support".into()),
            ("ANI".into(),"local ANI, TurboANI 0.1.10-derived".into()),
            ("read_correction".into(),if c.nanopore {"native positional chaining, per-position donor union and Phred-weighted minimizer POA; controlled source fixtures verified"}else{"disabled for HiFi"}.into()),
            ("validation_scope".into(),"Controlled graph/preparation/reconstruction fixtures; whole-assembly biological equivalence is not established".into()),
        ]),
    };
    if matches!(source, AssemblySource::RetainedGraph { .. }) {
        stats.engines.insert("graph_replay".into(), "Developer checkpoint replay: supplied historical graph reused without verifying graph implementation revision; current wall time covers validation and downstream stages only".into());
    }
    write_json(&c.out_dir.join("run.json"), &stats)?;
    info!("-------------- FINAL primary assembly statistics --------------");
    info!(
        "Primary contigs: {}; total bases: {}; N50: {} bp; longest: {} bp",
        stats.primary_contigs, stats.primary_bases, stats.n50, longest
    );
    info!(
        "Primary contigs >=100 kb: {}; >=1 Mb: {}; circular: {}",
        at_least_100kb, at_least_1mb, circular_primary
    );
    info!(
        "Alternate contigs: {}; duplicate contigs: {}",
        stats.alternate_contigs, stats.duplicate_contigs
    );
    info!(
        "Assembly completed in {:.3}s; process peak RSS {:.3} GB",
        stats.wall_seconds,
        stats.peak_rss_bytes as f64 / 1e9
    );
    Ok(stats)
}

/// Record the same timing used in run.json and show the process memory at the
/// boundary. RSS is sampled here; the process peak includes earlier stages.
fn record_stage(stages: &mut HashMap<String, f64>, name: &str, started: Instant) {
    let seconds = started.elapsed().as_secs_f64();
    stages.insert(name.into(), seconds);
    let stage = name.replace('_', " ");
    let peak = peak_rss_bytes() as f64 / 1e9;
    if let Some(current) = current_rss_bytes() {
        info!(
            "Finished {stage} in {seconds:.3}s; current RSS {:.3} GB; process peak RSS {peak:.3} GB",
            current as f64 / 1e9
        );
    } else {
        info!(
            "Finished {stage} in {seconds:.3}s; current RSS unavailable; process peak RSS {peak:.3} GB"
        );
    }
}

pub(crate) fn current_rss_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        // /proc/self/statm reports resident pages; do not confuse its virtual
        // size (the first column) with resident memory (the second column).
        let status = fs::read_to_string("/proc/self/statm").ok()?;
        let pages = status.split_whitespace().nth(1)?.parse::<u64>().ok()?;
        // SAFETY: sysconf has no pointer arguments and does not mutate Rust data.
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        (page_size > 0).then(|| pages.saturating_mul(page_size as u64))
    }
    #[cfg(target_os = "macos")]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage_info_v2>::zeroed();
        // SAFETY: the buffer has the structure and size required by this
        // libproc flavor. The pointer cast matches libproc's opaque buffer
        // parameter; only read its initialized contents after success.
        let status = unsafe {
            libc::proc_pid_rusage(
                libc::getpid(),
                libc::RUSAGE_INFO_V2,
                usage.as_mut_ptr().cast(),
            )
        };
        if status == 0 {
            // SAFETY: successful proc_pid_rusage initialized this structure.
            return Some(unsafe { usage.assume_init() }.ri_resident_size);
        }
        None
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

pub fn peak_rss_bytes() -> u64 {
    #[cfg(unix)]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
        // SAFETY: getrusage initializes the valid, correctly sized output object.
        let success = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
        if success == 0 {
            let usage = unsafe { usage.assume_init() };
            #[cfg(target_os = "macos")]
            {
                return usage.ru_maxrss.max(0) as u64;
            }
            #[cfg(not(target_os = "macos"))]
            {
                return (usage.ru_maxrss.max(0) as u64).saturating_mul(1024);
            }
        }
    }
    0
}

pub fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let mut out = BufWriter::new(File::create(path)?);
    serde_json::to_writer_pretty(&mut out, value)?;
    out.flush()?;
    Ok(())
}
fn write_json_gzip(path: &Path, value: &impl Serialize) -> Result<()> {
    let encoded = flate2::write::GzEncoder::new(
        BufWriter::new(File::create(path)?),
        flate2::Compression::fast(),
    );
    let mut out = BufWriter::new(encoded);
    serde_json::to_writer(&mut out, value)?;
    let encoded = out.into_inner().map_err(|error| error.into_error())?;
    let mut file = encoded.finish()?;
    file.flush()?;
    Ok(())
}
pub fn write_overlaps(
    path: &Path,
    reads: &[(String, Vec<u8>)],
    overlaps: &[Overlap],
) -> Result<()> {
    let mut out = BufWriter::new(File::create(path)?);
    for o in overlaps {
        writeln!(
            out,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t255\tcg:Z:{}\tqi:i:{}\tti:i:{}",
            reads[o.query_id].0,
            reads[o.query_id].1.len(),
            o.query_start,
            o.query_end,
            if o.reverse { "-" } else { "+" },
            reads[o.target_id].0,
            reads[o.target_id].1.len(),
            o.target_start,
            o.target_end,
            o.matches,
            o.block_len,
            o.cigar,
            o.query_id,
            o.target_id
        )?;
    }
    out.flush()?;
    Ok(())
}
pub fn write_classified(
    out: &Path,
    contigs: &[ContigRecord],
    labels: &[ContigClassification],
) -> Result<()> {
    [
        ("contigs.fasta", ContigClass::Primary),
        ("alternate_contigs.fasta", ContigClass::Alternate),
        ("duplicate_contigs.fasta", ContigClass::Duplicate),
    ]
    .into_par_iter()
    .try_for_each(|(filename, class)| {
        write_fasta(
            &out.join(filename),
            contigs
                .iter()
                .zip(labels)
                .filter(|(_, l)| l.class == class)
                .map(|(r, _)| (r.id.as_str(), r.sequence.as_slice())),
        )
    })?;
    write_fasta(
        &out.join("all_contigs.fasta"),
        contigs
            .iter()
            .map(|r| (r.id.as_str(), r.sequence.as_slice())),
    )?;
    let mut table = BufWriter::new(File::create(out.join("contig_classification.tsv"))?);
    writeln!(
        table,
        "contig\tlength\tcoverage\tcircular\tclass\trepresentative\tani_percent\tquery_fraction\treference_fraction\tverified_identity_percent\treason\tcoverage_method"
    )?;
    let value = |x: Option<f64>| x.map_or("NA".into(), |v| format!("{v:.6}"));
    for (r, l) in contigs.iter().zip(labels) {
        writeln!(
            table,
            "{}\t{}\t{:.3}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            r.id,
            r.sequence.len(),
            r.coverage,
            r.circular,
            match l.class {
                ContigClass::Primary => "primary",
                ContigClass::Alternate => "alternate",
                ContigClass::Duplicate => "duplicate",
            },
            l.representative.map_or("NA", |i| contigs[i].id.as_str()),
            value(l.ani),
            value(l.query_coverage),
            value(l.reference_coverage),
            value(l.verification_identity),
            l.reason.replace(['\t', '\n'], " "),
            l.coverage_method.unwrap_or("NA"),
        )?;
    }
    table.flush()?;
    Ok(())
}
fn write_assembly(
    out: &Path,
    contigs: &[ContigRecord],
    labels: &[ContigClassification],
    paths: &[NativePiecePath],
    links: &[(usize, char, usize, char)],
) -> Result<()> {
    let (classified, graph) = rayon::join(
        || write_classified(out, contigs, labels),
        || write_graph_artifacts(out, contigs, paths, links),
    );
    classified?;
    graph
}

fn write_graph_artifacts(
    out: &Path,
    contigs: &[ContigRecord],
    paths: &[NativePiecePath],
    links: &[(usize, char, usize, char)],
) -> Result<()> {
    write_json(&out.join("minimizer_paths.json"), &paths)?;
    let mut gfa = BufWriter::new(File::create(out.join("assembly_graph.gfa"))?);
    writeln!(gfa, "H\tVN:Z:1.0")?;
    for r in contigs {
        writeln!(
            gfa,
            "S\t{}\t{}\tLN:i:{}\tdp:f:{:.3}\tTP:Z:{}",
            r.id,
            String::from_utf8_lossy(&r.sequence),
            r.sequence.len(),
            r.coverage,
            if r.circular { "circular" } else { "linear" }
        )?;
    }
    for &(i, orientation, j, target_orientation) in links {
        writeln!(
            gfa,
            "L\t{}\t{}\t{}\t{}\t*",
            contigs[i].id, orientation, contigs[j].id, target_orientation
        )?;
    }
    gfa.flush()?;
    Ok(())
}

/// Keep only links at retained minimizer and final DNA endpoints. Conversion
/// fragments are never reconnected through an internal cut or a downgraded circle.
fn remap_fragment_links(
    links: &[(usize, char, usize, char)],
    fragments: &[ReconstructionFragment],
    original_count: usize,
) -> Vec<(usize, char, usize, char)> {
    let mut left = vec![None; original_count];
    let mut right = vec![None; original_count];
    let mut pieces = vec![0usize; original_count];
    let mut closed = vec![None; original_count];
    for (id, piece) in fragments.iter().enumerate() {
        let parent = piece.original_path;
        pieces[parent] += 1;
        if piece.original_circular && !piece.circular {
            continue;
        }
        if piece.original_circular && piece.circular {
            closed[parent] = Some(id);
        }
        if piece.source_token_start == 0 && piece.retained_left_dna_endpoint {
            left[parent] = Some(id);
        }
        if piece.source_token_end == piece.source_path_tokens && piece.retained_right_dna_endpoint {
            right[parent] = Some(id);
        }
    }
    let mut result = std::collections::BTreeSet::new();
    for &(a, ao, b, bo) in links {
        if a == b && pieces[a] > 1 {
            continue;
        }
        // A verified closed walk no longer contains its original C+k export
        // padding. Preserve an existing same-orientation closure arc without
        // interpreting that unused padding as a missing attachment endpoint.
        // This neither creates new arcs nor relaxes external/inverting links.
        if a == b
            && ao == bo
            && pieces[a] == 1
            && let Some(id) = closed[a]
        {
            result.insert((id, ao, id, bo));
            continue;
        }
        let from = if ao == '+' { right[a] } else { left[a] };
        let to = if bo == '+' { left[b] } else { right[b] };
        if let (Some(from), Some(to)) = (from, to) {
            result.insert((from, ao, to, bo));
        }
    }
    result.into_iter().collect()
}

// Call only after all workers in an assembly phase have joined.
fn release_completed_phase_memory() {
    rayon::broadcast(|_| {
        crate::mapper::align::dp::release_current_thread_scratch();
        crate::poa::align::release_current_thread_scratch();
    });
    let _ = crate::allocator_relief::release_unused_allocator_pages();
}
