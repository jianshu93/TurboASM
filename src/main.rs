use anyhow::Result;
use clap::{Arg, ArgAction, ArgMatches, Command, value_parser};
use std::path::PathBuf;
use turboasm::pipeline::{self, AssemblyConfig};

fn command() -> Command {
    Command::new("turboasm")
        .version(env!("CARGO_PKG_VERSION"))
        .about("HiFi and nanopore metagenome assembly with windowed SIMD minimizer de Bruijn graphs")
        .long_about(
            "Rust metagenome assembler with the pinned metaMDBG compacted-unitig and \
             multiplex graph workflow, rammap mapping, whole-read reconstruction, \
             minipoa polishing, and TurboANI contig classification.",
        )
        .arg(
            Arg::new("input")
                .short('i')
                .long("input")
                .help("PacBio HiFi or nanopore FASTA/FASTQ inputs (plain or gzip)")
                .value_name("INPUT")
                .num_args(1..)
                .action(ArgAction::Append)
                .required(true)
                .value_parser(value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("nanopore")
                .long("nanopore")
                .help("Correct nanopore minimizer reads before graph construction")
                .action(ArgAction::SetTrue),
        )
        .arg(
            Arg::new("out-dir")
                .short('o')
                .long("out-dir")
                .help("Assembly output directory")
                .value_name("OUT_DIR")
                .required(true)
                .value_parser(value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("threads")
                .short('t')
                .long("threads")
                .help("Worker threads; defaults to all logical CPU cores")
                .value_name("THREADS")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("memory-gb")
                .long("memory-gb")
                .help("Budget for base-space partitions; the solid graph remains resident")
                .value_name("MEMORY_GB")
                .default_value("8")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("mask-memory-mb")
                .long("mask-memory-mb")
                .help("Estimated concurrent final-mask query memory in MiB; 0 selects automatically")
                .value_name("MIB")
                .default_value("0")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("circular-memory-mb")
                .long("circular-memory-mb")
                .help("Estimated concurrent circular-overlap memory in MiB; 0 selects automatically")
                .value_name("MIB")
                .default_value("0")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("temp-dir")
                .long("temp-dir")
                .help("Parent directory for temporary packed reads and graph partitions")
                .value_name("TEMP_DIR")
                .value_parser(value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("batch-bases")
                .long("batch-bases")
                .help("Maximum bytes in a streamed minimizer-read batch (one read must fit)")
                .value_name("BATCH_BASES")
                .default_value("4194304")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("partitions")
                .long("partitions")
                .help("Disk hash partitions used to count k-min-mers")
                .value_name("PARTITIONS")
                .default_value("0")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("min-read-length")
                .long("min-read-length")
                .help("Optional read length filter; the native graph profile keeps all lengths")
                .value_name("MIN_READ_LENGTH")
                .default_value("0")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("min-contig-length")
                .long("min-contig-length")
                .help("Minimum output contig length")
                .value_name("MIN_CONTIG_LENGTH")
                .default_value("50")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("minimizer-length")
                .short('l')
                .long("minimizer-length")
                .help("Minimizer k-mer length")
                .value_name("MINIMIZER_LENGTH")
                .default_value("15")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("density")
                .short('d')
                .long("density")
                .help("Nominal minimizer density used to derive an odd window (approximately 2/(w+1))")
                .value_name("DENSITY")
                .default_value("0.005")
                .value_parser(value_parser!(f64)),
        )
        .arg(
            Arg::new("minimizer-window")
                .long("minimizer-window")
                .help("Window in consecutive k-mers; overrides density-derived window sizing")
                .value_name("MINIMIZER_WINDOW")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("no-hpc")
                .long("no-hpc")
                .help("Disable HiFi homopolymer compression (experimental profile override)")
                .action(ArgAction::SetTrue),
        )
        .arg(
            Arg::new("k-min")
                .long("k-min")
                .help("First k-min-mer size; the pinned native profile starts at 4")
                .value_name("K_MIN")
                .default_value("4")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("k-max")
                .long("k-max")
                .help("Final k-min-mer size; 0 uses the native raw-read N50/density rule")
                .value_name("K_MAX")
                .default_value("0")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("min-abundance")
                .long("min-abundance")
                .help("Initial abundance threshold; 0 enables the native low-depth rescue")
                .value_name("MIN_ABUNDANCE")
                .default_value("0")
                .value_parser(value_parser!(u32)),
        )
        .arg(
            Arg::new("max-tip-length")
                .long("max-tip-length")
                .help("Maximum tip length in bases")
                .value_name("MAX_TIP_LENGTH")
                .default_value("50000")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("max-bubble-length")
                .long("max-bubble-length")
                .help("Maximum bubble length in bases")
                .value_name("MAX_BUBBLE_LENGTH")
                .default_value("50000")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("polish")
                .long("polish")
                .help("Polish nanopore contigs after assembly; HiFi polishing is always enabled")
                .requires("nanopore")
                .action(ArgAction::SetTrue),
        )
        .arg(
            Arg::new("correction-depth")
                .long("correction-depth")
                .help("Maximum donors per matched minimizer position during nanopore correction")
                .value_name("CORRECTION_DEPTH")
                .default_value("20")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("correction-density")
                .long("correction-density")
                .help("Dense minimizer fraction used to filter nanopore correction overlaps")
                .value_name("CORRECTION_DENSITY")
                .default_value("0.025")
                .value_parser(value_parser!(f64)),
        )
        .arg(
            Arg::new("correction-identity")
                .long("correction-identity")
                .help("Minimum estimated identity for nanopore correction, as a fraction")
                .value_name("CORRECTION_IDENTITY")
                .default_value("0.96")
                .value_parser(value_parser!(f64)),
        )
        .arg(
            Arg::new("correction-min-overlap")
                .long("correction-min-overlap")
                .help("Minimum overlap length for nanopore correction")
                .value_name("CORRECTION_MIN_OVERLAP")
                .default_value("1000")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("skip-dedup")
                .long("skip-dedup")
                .help("Skip TurboANI classification; the native DNA interval mask still runs")
                .action(ArgAction::SetTrue),
        )
        .arg(
            Arg::new("duplicate-ani")
                .long("duplicate-ani")
                .help("Duplicate ANI threshold in percent")
                .value_name("DUPLICATE_ANI")
                .default_value("99.9")
                .value_parser(value_parser!(f64)),
        )
        .arg(
            Arg::new("alternate-ani")
                .long("alternate-ani")
                .help("Alternate ANI threshold in percent")
                .value_name("ALTERNATE_ANI")
                .default_value("99.0")
                .value_parser(value_parser!(f64)),
        )
        .arg(
            Arg::new("keep-intermediates")
                .long("keep-intermediates")
                .help("Retain packed reads, native stage paths, and temporary graph files")
                .action(ArgAction::SetTrue),
        )
}

fn config_from_matches(m: &ArgMatches) -> AssemblyConfig {
    AssemblyConfig {
        inputs: m.get_many::<PathBuf>("input").unwrap().cloned().collect(),
        nanopore: m.get_flag("nanopore"),
        out_dir: m.get_one::<PathBuf>("out-dir").unwrap().clone(),
        threads: m
            .get_one::<usize>("threads")
            .copied()
            .unwrap_or_else(pipeline::available_threads),
        memory_gb: *m.get_one::<usize>("memory-gb").unwrap(),
        mask_memory_mb: *m.get_one::<usize>("mask-memory-mb").unwrap(),
        circular_memory_mb: *m.get_one::<usize>("circular-memory-mb").unwrap(),
        temp_dir: m.get_one::<PathBuf>("temp-dir").cloned(),
        batch_bases: *m.get_one::<usize>("batch-bases").unwrap(),
        partitions: *m.get_one::<usize>("partitions").unwrap(),
        min_read_length: *m.get_one::<usize>("min-read-length").unwrap(),
        min_contig_length: *m.get_one::<usize>("min-contig-length").unwrap(),
        minimizer_length: *m.get_one::<usize>("minimizer-length").unwrap(),
        density: *m.get_one::<f64>("density").unwrap(),
        minimizer_window: m.get_one::<usize>("minimizer-window").copied(),
        no_hpc: m.get_flag("no-hpc"),
        k_min: *m.get_one::<usize>("k-min").unwrap(),
        k_max: *m.get_one::<usize>("k-max").unwrap(),
        min_abundance: *m.get_one::<u32>("min-abundance").unwrap(),
        max_tip_length: *m.get_one::<usize>("max-tip-length").unwrap(),
        max_bubble_length: *m.get_one::<usize>("max-bubble-length").unwrap(),
        polish: m.get_flag("polish"),
        correction_depth: *m.get_one::<usize>("correction-depth").unwrap(),
        correction_density: *m.get_one::<f64>("correction-density").unwrap(),
        correction_identity: *m.get_one::<f64>("correction-identity").unwrap(),
        correction_min_overlap: *m.get_one::<usize>("correction-min-overlap").unwrap(),
        skip_dedup: m.get_flag("skip-dedup"),
        duplicate_ani: *m.get_one::<f64>("duplicate-ani").unwrap(),
        alternate_ani: *m.get_one::<f64>("alternate-ani").unwrap(),
        keep_intermediates: m.get_flag("keep-intermediates"),
    }
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .format_timestamp_millis()
        .init();
    let m = command().get_matches();
    let config = config_from_matches(&m);
    log::info!(
        "COMMAND (argv): {:?}",
        std::env::args_os().collect::<Vec<_>>()
    );
    log::info!("VERSION: {}", env!("CARGO_PKG_VERSION"));
    log::info!(
        "SYSTEM: {} {}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    pipeline::assemble(&config)?;
    Ok(())
}
