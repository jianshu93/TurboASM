#[cfg(feature = "mimalloc")]
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

use anyhow::Result;
use clap::{Arg, ArgAction, ArgMatches, Command, value_parser};
use std::path::PathBuf;
use turboasm::{
    diagnostics::{self, DiagnosticsConfig},
    minimizer::DensitySelector,
    pipeline::{self, AssemblyConfig},
};

fn parse_ani(text: &str) -> std::result::Result<f64, String> {
    let value = text
        .parse::<f64>()
        .map_err(|_| "ANI must be a percentage between 80 and 100".to_owned())?;
    if value.is_finite() && (80.0..=100.0).contains(&value) {
        Ok(value)
    } else {
        Err("ANI must be a finite percentage between 80 and 100".to_owned())
    }
}

fn command() -> Command {
    Command::new("turboasm")
        .version(env!("CARGO_PKG_VERSION"))
        .propagate_version(true)
        .about("Highly accurate and error-prone metagenomic long-read assembly with universal minimizer de Bruijn graphs")
        .subcommand_required(true)
        .arg_required_else_help(true)
        .disable_help_subcommand(true)
        .subcommand(assembly_command())
        .subcommand(diagnostics_command())
}

fn assembly_command() -> Command {
    Command::new("asm")
        .about("HiFi and nanopore metagenome assembly with universal minimizer de Bruijn graphs")
        .long_about(
            "Rust metagenome assembler with the pinned metaMDBG compacted-unitig and \
             multiplex graph workflow, rammap mapping, whole-read reconstruction, \
             minipoa polishing, and TurboANI contig classification.",
        )
        .arg(
            Arg::new("input")
                .help_heading("Input and output")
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
                .help_heading("Input and output")
                .long("nanopore")
                .help("Correct nanopore minimizer reads before graph construction")
                .action(ArgAction::SetTrue),
        )
        .arg(
            Arg::new("out-dir")
                .help_heading("Input and output")
                .short('o')
                .long("out-dir")
                .help("Assembly output directory")
                .value_name("OUT_DIR")
                .required(true)
                .value_parser(value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("threads")
                .help_heading("Resources")
                .short('t')
                .long("threads")
                .help("Worker threads; defaults to all logical CPU cores")
                .value_name("THREADS")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("memory-gb")
                .help_heading("Resources")
                .long("memory-gb")
                .help("Memory planning budget in GiB; not a hard process RAM limit")
                .value_name("MEMORY_GB")
                .default_value("8")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("mask-memory-mb")
                .help_heading("Resources")
                .long("mask-memory-mb")
                .help(
                    "Estimated concurrent final-mask query memory in MiB; 0 selects automatically",
                )
                .value_name("MIB")
                .default_value("0")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("circular-memory-mb")
                .help_heading("Resources")
                .long("circular-memory-mb")
                .help(
                    "Estimated concurrent circular-overlap memory in MiB; 0 selects automatically",
                )
                .value_name("MIB")
                .default_value("0")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("temp-dir")
                .help_heading("Resources")
                .long("temp-dir")
                .help("Parent directory for temporary packed reads and graph partitions")
                .value_name("TEMP_DIR")
                .value_parser(value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("batch-bases")
                .help_heading("Resources")
                .long("batch-bases")
                .help("Maximum bytes in a streamed minimizer-read batch (one read must fit)")
                .value_name("BATCH_BASES")
                .default_value("4194304")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("partitions")
                .help_heading("Resources")
                .long("partitions")
                .help("Disk hash partitions for k-min-mer counting; 0 selects automatically")
                .value_name("PARTITIONS")
                .default_value("0")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("min-read-length")
                .help_heading("Input and output")
                .long("min-read-length")
                .help("Optional read length filter; the native graph profile keeps all lengths")
                .value_name("MIN_READ_LENGTH")
                .default_value("0")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("min-contig-length")
                .help_heading("Input and output")
                .long("min-contig-length")
                .help("Minimum output contig length")
                .value_name("MIN_CONTIG_LENGTH")
                .default_value("50")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("minimizer-length")
                .help_heading("Assembly")
                .short('l')
                .long("minimizer-length")
                .help("Minimizer k-mer length")
                .value_name("MINIMIZER_LENGTH")
                .default_value("15")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("density")
                .help_heading("Assembly")
                .short('d')
                .long("density")
                .help("Fraction of canonical k-mers admitted by universal sampling")
                .value_name("DENSITY")
                .default_value("0.005")
                .value_parser(value_parser!(f64)),
        )
        .arg(
            Arg::new("k-min")
                .help_heading("Assembly")
                .long("k-min")
                .help("First k-min-mer size; the pinned native profile starts at 4")
                .value_name("K_MIN")
                .default_value("4")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("k-max")
                .help_heading("Assembly")
                .long("k-max")
                .help("Final k-min-mer size; 0 uses the native raw-read N50/density rule")
                .value_name("K_MAX")
                .default_value("0")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("min-abundance")
                .help_heading("Assembly")
                .long("min-abundance")
                .help("Initial abundance cutoff; 0 or 1 enables native low-depth rescue")
                .value_name("MIN_ABUNDANCE")
                .default_value("0")
                .value_parser(value_parser!(u32)),
        )
        .arg(
            Arg::new("max-tip-length")
                .help_heading("Assembly")
                .long("max-tip-length")
                .help("Tip length limit in bases; the native k-dependent minimum applies")
                .value_name("MAX_TIP_LENGTH")
                .default_value("50000")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("max-bubble-length")
                .help_heading("Assembly")
                .long("max-bubble-length")
                .help("Bubble length limit in bases; the native k-dependent minimum applies")
                .value_name("MAX_BUBBLE_LENGTH")
                .default_value("50000")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("polish")
                .help_heading("Nanopore correction and polishing")
                .long("polish")
                .help("Polish nanopore contigs after assembly; HiFi polishing is always enabled")
                .requires("nanopore")
                .action(ArgAction::SetTrue),
        )
        .arg(
            Arg::new("correction-depth")
                .help_heading("Nanopore correction and polishing")
                .requires("nanopore")
                .long("correction-depth")
                .help("Maximum donors per matched minimizer position during nanopore correction")
                .value_name("CORRECTION_DEPTH")
                .default_value("20")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("correction-density")
                .help_heading("Nanopore correction and polishing")
                .requires("nanopore")
                .long("correction-density")
                .help("Dense minimizer fraction used to filter nanopore correction overlaps")
                .value_name("CORRECTION_DENSITY")
                .default_value("0.025")
                .value_parser(value_parser!(f64)),
        )
        .arg(
            Arg::new("correction-identity")
                .help_heading("Nanopore correction and polishing")
                .requires("nanopore")
                .long("correction-identity")
                .help("Minimum estimated identity for nanopore correction, as a fraction")
                .value_name("CORRECTION_IDENTITY")
                .default_value("0.96")
                .value_parser(value_parser!(f64)),
        )
        .arg(
            Arg::new("correction-min-overlap")
                .help_heading("Nanopore correction and polishing")
                .requires("nanopore")
                .long("correction-min-overlap")
                .help("Minimum overlap length for nanopore correction")
                .value_name("CORRECTION_MIN_OVERLAP")
                .default_value("1000")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("skip-dedup")
                .help_heading("Contig classification")
                .long("skip-dedup")
                .help("Skip TurboANI classification; the native DNA interval mask still runs")
                .action(ArgAction::SetTrue),
        )
        .arg(
            Arg::new("duplicate-ani")
                .help_heading("Contig classification")
                .conflicts_with("skip-dedup")
                .long("duplicate-ani")
                .help("Duplicate ANI threshold in percent")
                .value_name("DUPLICATE_ANI")
                .default_value("99.9")
                .value_parser(parse_ani),
        )
        .arg(
            Arg::new("alternate-ani")
                .help_heading("Contig classification")
                .conflicts_with("skip-dedup")
                .long("alternate-ani")
                .help("Alternate ANI threshold in percent")
                .value_name("ALTERNATE_ANI")
                .default_value("99.0")
                .value_parser(parse_ani),
        )
        .arg(
            Arg::new("keep-intermediates")
                .help_heading("Diagnostics")
                .long("keep-intermediates")
                .help("Retain packed reads, native stage paths, and temporary graph files")
                .action(ArgAction::SetTrue),
        )
}

fn diagnostics_command() -> Command {
    Command::new("diag")
        .alias("diagnose")
        .about("Inspect contigs with coverage, GC, small variants, chimera, repeat and RP signals")
        .long_about("Generate an offline interactive HTML report from reads and assembled contigs. Tracks include aligned-base coverage, GC content, clipping, SNVs, small indels and possible chimeric junctions. Flags are screening evidence, not confirmed assembly errors. Automatic ribosomal-protein detection uses the linked frag_gene_scan_rs and hmmer-pure-rs libraries with embedded models; no external gene-caller or HMMER executable is required.")
        .arg(Arg::new("input").short('i').long("input").required(true).num_args(1..).action(ArgAction::Append).value_parser(value_parser!(PathBuf)).help("Original FASTA/FASTQ reads, plain or gzip"))
        .arg(Arg::new("contigs").long("contigs").required(true).value_parser(value_parser!(PathBuf)).help("Assembled contig FASTA"))
        .arg(Arg::new("out-dir").short('o').long("out-dir").required(true).value_parser(value_parser!(PathBuf)).help("Empty output directory for HTML, JSON and TSV"))
        .arg(Arg::new("circular-metadata").long("circular-metadata").value_parser(value_parser!(PathBuf)).help("Topology TSV with contig/circular columns, or GFA with TP:Z tags; adjacent TurboASM metadata is detected automatically"))
        .arg(Arg::new("nanopore").long("nanopore").action(ArgAction::SetTrue).help("Use nanopore read-mapping parameters; default is HiFi"))
        .arg(Arg::new("threads").short('t').long("threads").value_parser(value_parser!(usize)).help("Worker threads; defaults to available CPUs"))
        .arg(Arg::new("memory-gb").long("memory-gb").default_value("8").value_parser(value_parser!(usize)).help("Scratch buffering hint in GB; the complete assembly is indexed together, with no hard RAM limit"))
        .arg(Arg::new("rp-models").long("rp-models").value_parser(value_parser!(PathBuf)).help("Optional replacement RP HMM file (plain or gzip); defaults to bundled, versioned profiles"))
}

fn diagnostics_config(m: &ArgMatches) -> DiagnosticsConfig {
    DiagnosticsConfig {
        inputs: m.get_many::<PathBuf>("input").unwrap().cloned().collect(),
        contigs: m.get_one::<PathBuf>("contigs").unwrap().clone(),
        out_dir: m.get_one::<PathBuf>("out-dir").unwrap().clone(),
        circular_metadata: m.get_one::<PathBuf>("circular-metadata").cloned(),
        nanopore: m.get_flag("nanopore"),
        threads: m
            .get_one::<usize>("threads")
            .copied()
            .unwrap_or_else(pipeline::available_threads),
        memory_gb: *m.get_one::<usize>("memory-gb").unwrap(),
        rp_models: m.get_one::<PathBuf>("rp-models").cloned(),
    }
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
        minimizer_hash: DensitySelector::Murmur3,
        minimizer_window: None,
        no_hpc: false,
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
    match m.subcommand() {
        Some(("asm", matches)) => {
            pipeline::assemble(&config_from_matches(matches))?;
        }
        Some(("diag", matches)) => diagnostics::run(&diagnostics_config(matches))?,
        _ => unreachable!("Clap requires a supported subcommand"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::error::ErrorKind;

    fn parse(extra: &[&str]) -> std::result::Result<ArgMatches, clap::Error> {
        let mut matches = command().try_get_matches_from(
            [
                "turboasm",
                "asm",
                "--input",
                "reads.fastq.gz",
                "--out-dir",
                "assembly",
            ]
            .into_iter()
            .chain(extra.iter().copied()),
        )?;
        Ok(matches.remove_subcommand().unwrap().1)
    }

    #[test]
    fn hifi_and_nanopore_commands_keep_the_native_sketch_profile() {
        command().debug_assert();
        for extra in [&[][..], &["--nanopore", "--polish"][..]] {
            let config = config_from_matches(&parse(extra).unwrap());
            let sketch = pipeline::sketch_config(&config);
            assert_eq!(sketch.density_selector, DensitySelector::Murmur3);
            assert!(sketch.window_size.is_none());
            assert_eq!(sketch.homopolymer_compression, !config.nanopore);
        }
    }

    #[test]
    fn experimental_selector_options_are_rejected() {
        for extra in [
            &["--minimizer-hash", "nthash"][..],
            &["--minimizer-window", "399"][..],
            &["--no-hpc"][..],
        ] {
            assert_eq!(parse(extra).unwrap_err().kind(), ErrorKind::UnknownArgument);
        }
    }

    #[test]
    fn mode_specific_controls_cannot_be_silently_ignored() {
        for (name, value) in [
            ("--correction-depth", "20"),
            ("--correction-density", "0.025"),
            ("--correction-identity", "0.96"),
            ("--correction-min-overlap", "1000"),
        ] {
            assert_eq!(
                parse(&[name, value]).unwrap_err().kind(),
                ErrorKind::MissingRequiredArgument
            );
            assert!(parse(&["--nanopore", name, value]).is_ok());
        }
        assert!(parse(&["--skip-dedup"]).is_ok());
        for name in ["--duplicate-ani", "--alternate-ani"] {
            assert_eq!(
                parse(&["--skip-dedup", name, "99"]).unwrap_err().kind(),
                ErrorKind::ArgumentConflict
            );
        }
    }

    #[test]
    fn ani_thresholds_fail_before_assembly_when_outside_the_supported_range() {
        for name in ["--duplicate-ani", "--alternate-ani"] {
            for value in ["79.9", "100.1", "NaN", "inf"] {
                assert_eq!(
                    parse(&[name, value]).unwrap_err().kind(),
                    ErrorKind::ValueValidation
                );
            }
            for value in ["80", "100"] {
                assert!(parse(&[name, value]).is_ok());
            }
        }
    }

    #[test]
    fn diagnostics_is_separate_from_assembly_options() {
        for name in ["diag", "diagnose"] {
            let m = command()
                .try_get_matches_from([
                    "turboasm",
                    name,
                    "--input",
                    "reads.fq.gz",
                    "--contigs",
                    "contigs.fa",
                    "--out-dir",
                    "qc",
                ])
                .unwrap();
            let config = diagnostics_config(m.subcommand_matches("diag").unwrap());
            assert_eq!(config.contigs, PathBuf::from("contigs.fa"));
            assert!(!config.nanopore);
        }
        assert!(
            command()
                .try_get_matches_from([
                    "turboasm",
                    "diag",
                    "--input",
                    "reads.fq",
                    "--contigs",
                    "contigs.fa",
                    "--out-dir",
                    "qc",
                    "--k-max",
                    "10"
                ])
                .is_err()
        );
        assert!(parse(&["--contigs", "contigs.fa"]).is_err());
    }

    #[test]
    fn top_level_requires_a_subcommand_and_keeps_task_options_scoped() {
        let help = command().render_help().to_string();
        assert!(help.contains("asm"));
        assert!(help.contains("diag"));
        assert!(!help.contains("--input"));
        assert!(!help.contains("--contigs"));
        assert_eq!(
            command()
                .try_get_matches_from(["turboasm"])
                .unwrap_err()
                .kind(),
            ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand
        );
        assert_eq!(
            command()
                .try_get_matches_from(["turboasm", "--input", "reads.fq", "--out-dir", "assembly"])
                .unwrap_err()
                .kind(),
            ErrorKind::UnknownArgument
        );
        for name in ["asm", "diag"] {
            assert_eq!(
                command()
                    .try_get_matches_from(["turboasm", name])
                    .unwrap_err()
                    .kind(),
                ErrorKind::MissingRequiredArgument
            );
        }
    }
}
