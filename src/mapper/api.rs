//! High-level alignment API for library consumers.
//!
//! This module provides a simple interface for aligning sequences against a
//! reference, hiding the internal pipeline details (MapContext, AlignmentContext,
//! coordinate adjustments, etc.).
//!
//! # Thread Safety
//!
//! `Aligner` is `Send + Sync` — wrap it in `Arc<Aligner>` to share across threads.
//! `map_seq`/`map_pair` allocate per-call buffers. Repeated single-read calls can
//! instead keep one [`MappingSession`] per worker to reuse mapping scratch.

use crate::mapper::align::extend::AlignmentContext;
use crate::mapper::align::index::Index;
use crate::mapper::align::junc::{self, JunctionDb};
use crate::mapper::align::map::{AlignFlags, MapContext, MapOptions, MaskTargets};
use crate::mapper::align::pipeline::{self, OutputConfig, ReadInfo};
use std::collections::HashMap;
use std::io;
use std::sync::Arc;

/// Alignment preset (selected via the `-x` flag).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    MapOnt,
    MapPb,
    MapHifi,
    LrHq,
    LrHqae,
    MapIclr,
    Sr,
    Splice,
    SpliceHq,
    SpliceSr,
    Cdna,
    Asm5,
    Asm10,
    Asm20,
    AvaOnt,
    AvaPb,
}

impl Preset {
    /// Convert to the string form
    pub fn as_str(&self) -> &'static str {
        match self {
            Preset::MapOnt => "map-ont",
            Preset::MapPb => "map-pb",
            Preset::MapHifi => "map-hifi",
            Preset::LrHq => "lr:hq",
            Preset::LrHqae => "lr:hqae",
            Preset::MapIclr => "map-iclr",
            Preset::Sr => "sr",
            Preset::Splice => "splice",
            Preset::SpliceHq => "splice:hq",
            Preset::SpliceSr => "splice:sr",
            Preset::Cdna => "cdna",
            Preset::Asm5 => "asm5",
            Preset::Asm10 => "asm10",
            Preset::Asm20 => "asm20",
            Preset::AvaOnt => "ava-ont",
            Preset::AvaPb => "ava-pb",
        }
    }
}

/// Strand orientation of an alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strand {
    Forward,
    Reverse,
}

/// Structured CIGAR operation (length + op type).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CigarOp {
    /// Operation length.
    pub len: u32,
    /// Operation type: 0=M, 1=I, 2=D, 3=N (intron skip); 4=S (soft clip) and 5=H (hard clip)
    /// appear only in [`FullCigar`].
    pub op: u8,
}

impl CigarOp {
    /// Operation type as a character (M, I, D, N, S, H, =, X).
    pub fn op_char(&self) -> char {
        match self.op {
            0 => 'M',
            1 => 'I',
            2 => 'D',
            3 => 'N',
            4 => 'S',
            5 => 'H',
            7 => '=',
            8 => 'X',
            _ => '?',
        }
    }

    /// Build an operation from its CIGAR character (the inverse of [`CigarOp::op_char`]);
    /// `None` for any other character.
    pub fn from_char(len: u32, c: char) -> Option<Self> {
        let op = match c {
            'M' => 0,
            'I' => 1,
            'D' => 2,
            'N' => 3,
            'S' => 4,
            'H' => 5,
            '=' => 7,
            'X' => 8,
            _ => return None,
        };
        Some(CigarOp { len, op })
    }

    /// Returns true if this op consumes query bases present in SEQ/QUAL (`M`, `I`, `S`, `=`, `X`).
    pub fn consumes_query(&self) -> bool {
        matches!(self.op_char(), 'M' | 'I' | 'S' | '=' | 'X')
    }
}

/// A CIGAR sequence paired with the read range for SEQ and QUAL to guarantee consistency.
///
/// Follows minimap2 SAM formatting rules:
/// - **Primary**: Full read with soft clips (`S`).
/// - **Supplementary**: Aligned span with hard clips (`H`), unless `SOFTCLIP` (`-Y`) is set.
/// - **Secondary**: No sequence (`None`), unless `SECONDARY_SEQ` is set (then hard-clipped).
///
/// **Invariant**: Sequence-consuming ops (`M`, `I`, `S`, `=`, `X`) sum to `seq_range.len()`.
/// Reverse-strand mappings reverse QUAL and reverse-complement SEQ over `read[seq_range]`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct FullCigar {
    /// CIGAR ops including leading and trailing clips.
    pub ops: Vec<CigarOp>,
    /// Forward-read index range for SEQ/QUAL, or `None` if outputting `*`.
    pub seq_range: Option<std::ops::Range<usize>>,
}

/// Per-call options for CS/MD tag generation, overriding the aligner default.
#[derive(Debug, Clone, Copy, Default)]
pub struct MapOpts {
    /// Generate CS tag for this call (overrides aligner setting if Some).
    pub cs: Option<bool>,
    /// Generate MD tag for this call (overrides aligner setting if Some).
    pub md: Option<bool>,
}

/// A single alignment result.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Mapping {
    /// Target sequence name (shared via Arc to reduce allocation when many
    /// alignments reference the same target).
    pub target_name: Arc<str>,
    /// Target sequence numeric index in the reference.
    pub target_id: usize,
    /// Target sequence length.
    pub target_len: usize,
    /// Aligned region start on target (0-based).
    pub target_start: usize,
    /// Aligned region end on target (exclusive).
    pub target_end: usize,
    /// Aligned region start on query (0-based).
    pub query_start: usize,
    /// Aligned region end on query (exclusive).
    pub query_end: usize,
    /// Alignment strand.
    pub strand: Strand,
    /// Mapping quality (0-60).
    pub mapq: i32,
    /// Whether this is a primary alignment.
    pub is_primary: bool,
    /// Whether this mapping would receive SAM FLAG 0x800 (supplementary) if written out.
    /// `false` for secondary mappings (`!is_primary`) and for the first non-secondary mapping
    /// of a read (which is SAM-primary, FLAG 0); `true` for every subsequent non-secondary
    /// mapping. This is the real primary/supplementary determination minimap2 and rammap's own
    /// SAM writer use (`align/pipeline.rs`'s `sam_pri`). Always `false` on the paired-end path,
    /// which only sees formatted text with no per-mate boundaries.
    pub is_supplementary: bool,
    /// Whether this mapping was rescued by a z-drop chain split (`split != 0`): the alignment
    /// score collapsed mid-extension, so the aligner split the chain and re-seeded the
    /// leftover query for this mapping separately. Independent of SAM FLAG assignment — a
    /// chimeric read whose segments were found by independent chaining from the start (never
    /// one continuous chain) is not z-drop-rescued on either side, yet can still be
    /// SAM-supplementary on one of them; see [`Mapping::is_supplementary`] for that.
    pub is_zdrop_rescued: bool,
    /// Whether this alignment contains splice junctions (N_SKIP operations).
    pub is_spliced: bool,
    /// Transcript strand for splice alignments: None=unknown, Some(Forward)=+, Some(Reverse)=-.
    pub trans_strand: Option<Strand>,
    /// Number of matching bases.
    pub matches: usize,
    /// Alignment block length.
    pub block_len: usize,
    /// Edit distance (NM tag).
    pub edit_distance: u32,
    /// CIGAR string (if CIGAR output enabled).
    pub cigar: Option<String>,
    /// Structured CIGAR (if CIGAR output enabled). Each element is (len, op).
    pub cigar_ops: Option<Vec<CigarOp>>,
    /// `cigar_ops` with clip operations and the read range for SEQ/QUAL (see [`FullCigar`]).
    /// `None` when `cigar_ops` is `None`, and always `None` on the paired-end/PAF path.
    pub full_cigar: Option<FullCigar>,
    /// CS tag string (if requested).
    pub cs: Option<String>,
    /// MD tag string (if requested).
    pub md: Option<String>,
    /// Alignment score (AS tag).
    pub score: i32,
    /// Sequence divergence (0.0 = identical).
    pub divergence: f64,
    /// The `SA:Z:...` tag value listing every other non-secondary mapping from the same
    /// alignment call, or `None` if there are none. Identical to the CLI's SAM `SA:Z` tag.
    /// Always `None` on the paired-end/PAF path.
    pub sa_tag: Option<String>,
}

/// Result of aligning one read (or read pair).
#[derive(Debug, Clone)]
pub struct MapResult {
    /// All alignments for this read, ordered by score (primary first).
    pub mappings: Vec<Mapping>,
}

/// Mapping fields consumed by finalization without exported CIGAR or SAM tags.
/// Base alignment, registration filtering and result order are unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MappingSummary {
    pub target_id: usize,
    pub target_start: usize,
    pub target_end: usize,
    pub query_start: usize,
    pub query_end: usize,
    pub strand: Strand,
    pub matches: usize,
    pub block_len: usize,
    pub score: i32,
}

/// Worker-local reusable scratch for successive single-read mappings.
///
/// The mapping pipeline resets its query-dependent vectors on each call; the
/// alignment buffer is overwritten for each target interval. No index, options,
/// target names or result mappings belong to the session, so it can be reused
/// with another [`Aligner`] or preset. Capacities live until the session drops.
#[derive(Default)]
pub struct MappingSession {
    alignment: AlignmentContext,
    mapping: MapContext,
}

impl MappingSession {
    pub fn new() -> Self {
        Self::default()
    }
}

/// High-level aligner wrapping an index and alignment parameters.
///
/// Construct via [`Aligner::from_index`], [`Aligner::from_fasta`], or
/// [`Aligner::from_seqs`], then call [`Aligner::map_seq`] per read.
///
pub struct Aligner {
    index: Index,
    /// The owned index is immutable after construction. Raw Index users retain
    /// dynamic ALT checks through MapContext when no aligner hint is supplied.
    has_alt_targets: bool,
    /// Immutable target names shared by results without an O(target-count)
    /// temporary name table or repeated target-name allocations per query.
    target_names: Box<[Arc<str>]>,
    options: MapOptions,
    out_cfg: OutputConfig,
    /// Optional known-junction database (minimap2 `--junc-bed` equivalent),
    /// biasing splice scoring toward annotated junctions when set.
    junc_db: Option<JunctionDb>,
    /// Optional jump-splice database (minimap2 `-j`). Post-alignment step (see [`Aligner::load_jump_bed`])
    /// that extends clipped ends across annotated junctions missed during chaining.
    jump_db: Option<crate::mapper::align::jump::JumpDb>,
}

/// Largest supported k-mer size.
pub const MAX_KMER: usize = 28;

/// Recompute the [`MapOptions`] fields derived from the k-mer size of the index
/// that will actually be used. Call after a preset and any overrides have been
/// applied.
pub fn finalize_options(opt: &mut MapOptions, k: usize) {
    opt.chaining.chn_pen_gap = (opt.chaining.chain_gap_scale as f64 * 0.01 * k as f64) as f32;
    opt.chaining.chn_pen_skip = (opt.filtering.chain_skip_scale as f64 * 0.01 * k as f64) as f32;
}

/// Calibrate `seeding.mid_occ` against the index, unless it has already been
/// set explicitly (by a preset or by the caller).
pub fn calibrate_mid_occ(opt: &mut MapOptions, mi: &Index, mid_occ_frac: f32) {
    if opt.seeding.mid_occ == 0 {
        opt.seeding.mid_occ = mi.cal_mid_occ(
            mid_occ_frac,
            opt.seeding.min_mid_occ,
            opt.seeding.max_mid_occ,
        );
    }
}

fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg)
}

/// Builder for [`Aligner`], overriding preset defaults at construction time.
///
/// Only parameters consumed while the index is built or while the seed
/// occurrence threshold is calibrated need to be set here. Anything else in
/// [`MapOptions`] can be adjusted after construction via
/// [`Aligner::options_mut`].
///
#[derive(Debug, Clone)]
pub struct AlignerBuilder {
    preset: Preset,
    k: Option<usize>,
    w: Option<usize>,
    hpc: Option<bool>,
    index_max_occ: usize,
    mid_occ: Option<usize>,
    mid_occ_frac: f32,
    min_mid_occ: Option<i32>,
    max_mid_occ: Option<i32>,
    cigar: bool,
}

impl AlignerBuilder {
    fn new(preset: Preset) -> Self {
        AlignerBuilder {
            preset,
            k: None,
            w: None,
            hpc: None,
            index_max_occ: usize::MAX,
            mid_occ: None,
            mid_occ_frac: 2e-4,
            min_mid_occ: None,
            max_mid_occ: None,
            cigar: true,
        }
    }

    /// k-mer size, in `1..=`[`MAX_KMER`]. Also scales the chaining gap penalty.
    pub fn k(mut self, k: usize) -> Self {
        self.k = Some(k);
        self
    }

    /// Minimizer window size. `1` indexes every k-mer.
    pub fn w(mut self, w: usize) -> Self {
        self.w = Some(w);
        self
    }

    /// Homopolymer-compressed seeding.
    pub fn hpc(mut self, hpc: bool) -> Self {
        self.hpc = Some(hpc);
        self
    }

    /// Occurrence cap applied while building the index (default: uncapped).
    pub fn index_max_occ(mut self, max_occ: usize) -> Self {
        self.index_max_occ = max_occ;
        self
    }

    /// Seed occurrence threshold. Setting this skips calibration from the index.
    pub fn mid_occ(mut self, mid_occ: usize) -> Self {
        self.mid_occ = Some(mid_occ);
        self
    }

    /// Fraction of the most repetitive minimizers to filter when calibrating
    /// `mid_occ` (default: 2e-4).
    pub fn mid_occ_frac(mut self, frac: f32) -> Self {
        self.mid_occ_frac = frac;
        self
    }

    /// Floor for the calibrated `mid_occ`.
    pub fn min_mid_occ(mut self, min_mid_occ: i32) -> Self {
        self.min_mid_occ = Some(min_mid_occ);
        self
    }

    /// Ceiling for the calibrated `mid_occ`.
    pub fn max_mid_occ(mut self, max_mid_occ: i32) -> Self {
        self.max_mid_occ = Some(max_mid_occ);
        self
    }

    /// Produce CIGAR strings (default: true).
    pub fn cigar(mut self, cigar: bool) -> Self {
        self.cigar = cigar;
        self
    }

    /// Build the index from a FASTA reference file.
    pub fn from_fasta(self, path: &str) -> io::Result<Aligner> {
        let (opt, k, w, hpc) = self.resolve()?;
        let seqs = crate::mapper::fasta::read_fasta(path)?;
        Ok(self.finish(opt, Index::build(seqs, w, k, hpc, self.index_max_occ)))
    }

    /// Build the index from in-memory `(name, sequence)` pairs.
    pub fn from_seqs(self, seqs: Vec<(String, Vec<u8>)>) -> io::Result<Aligner> {
        let (opt, k, w, hpc) = self.resolve()?;
        Ok(self.finish(opt, Index::build(seqs, w, k, hpc, self.index_max_occ)))
    }

    /// Build an index directly from immutable target DNA. Packing/sketching uses
    /// the same ordered parallel batches as `from_seqs`, without cloning the
    /// complete ASCII reference alongside its packed representation.
    pub fn from_borrowed_seqs(self, seqs: &[(&str, &[u8])]) -> io::Result<Aligner> {
        let (opt, k, w, hpc) = self.resolve()?;
        Ok(self.finish(
            opt,
            Index::build_borrowed(seqs, w, k, hpc, self.index_max_occ),
        ))
    }

    /// Load a pre-built index file (rammap `RMMI`, minimap2 `.mmi`, or legacy
    /// format; detected from the file's magic).
    pub fn from_index(self, path: &str) -> io::Result<Aligner> {
        let index = Index::load(path)?;
        self.finish_loaded_index(index)
    }

    /// Load a pre-built index from any seekable reader positioned at its start.
    /// See [`Aligner::from_index_reader`].
    pub fn from_index_reader<R: std::io::Read + std::io::Seek>(
        self,
        reader: &mut R,
    ) -> io::Result<Aligner> {
        let index = Index::load_part(reader)?
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Empty index"))?;
        self.finish_loaded_index(index)
    }

    /// Apply the preset to an already-loaded index. Its seeding geometry is
    /// fixed, so any `k`, `w`, or `hpc` set here must agree with the stored values.
    fn finish_loaded_index(self, index: Index) -> io::Result<Aligner> {
        let (opt, _, _, _) = self.resolve()?;
        if let Some(k) = self.k
            && k != index.kmer_size
        {
            return Err(invalid(format!(
                "k={} does not match index k={}",
                k, index.kmer_size
            )));
        }
        if let Some(w) = self.w
            && w != index.window_size
        {
            return Err(invalid(format!(
                "w={} does not match index w={}",
                w, index.window_size
            )));
        }
        if let Some(hpc) = self.hpc
            && hpc != index.homopolymer_compressed
        {
            return Err(invalid(format!(
                "hpc={} does not match index hpc={}",
                hpc, index.homopolymer_compressed
            )));
        }
        Ok(self.finish(opt, index))
    }

    /// Preset plus overrides, before any index-derived values are filled in.
    fn resolve(&self) -> io::Result<(MapOptions, usize, usize, bool)> {
        let mut k = 15usize;
        let mut w = 10usize;
        let mut hpc = false;
        let mut opt = MapOptions::default();
        apply_preset_str(&mut opt, &mut k, &mut w, &mut hpc, self.preset.as_str())
            .expect("Preset enum variants are all recognized");
        let k = self.k.unwrap_or(k);
        let w = self.w.unwrap_or(w);
        let hpc = self.hpc.unwrap_or(hpc);

        if k == 0 || k > MAX_KMER {
            return Err(invalid(format!("k must be in 1..={}, got {}", MAX_KMER, k)));
        }
        if w == 0 {
            return Err(invalid("w must be at least 1".to_string()));
        }
        if !(0.0..1.0).contains(&self.mid_occ_frac) {
            return Err(invalid(format!(
                "mid_occ_frac must be in [0, 1), got {}",
                self.mid_occ_frac
            )));
        }

        if let Some(v) = self.mid_occ {
            opt.seeding.mid_occ = v;
        }
        if let Some(v) = self.min_mid_occ {
            opt.seeding.min_mid_occ = v;
        }
        if let Some(v) = self.max_mid_occ {
            opt.seeding.max_mid_occ = v;
        }
        if opt.seeding.min_mid_occ > opt.seeding.max_mid_occ {
            return Err(invalid(format!(
                "min_mid_occ ({}) exceeds max_mid_occ ({})",
                opt.seeding.min_mid_occ, opt.seeding.max_mid_occ
            )));
        }
        Ok((opt, k, w, hpc))
    }

    fn finish(&self, mut opt: MapOptions, index: Index) -> Aligner {
        finalize_options(&mut opt, index.kmer_size);
        calibrate_mid_occ(&mut opt, &index, self.mid_occ_frac);
        if self.cigar {
            opt.flags.insert(AlignFlags::OUT_CIGAR);
        } else {
            opt.flags.remove(AlignFlags::OUT_CIGAR);
        }
        let out_cfg = OutputConfig {
            do_cigar: self.cigar,
            do_cs: false,
            cs_long: false,
            do_md: false,
            do_ds: false,
            eqx: false,
            output_sam: false,
            rg_id: None,
            split_mode: false,
        };
        let target_names = index
            .seqs
            .iter()
            .map(|target| Arc::from(target.name.as_str()))
            .collect();
        let has_alt_targets = index.seqs.iter().any(|target| target.is_alt);
        Aligner {
            index,
            has_alt_targets,
            target_names,
            options: opt,
            out_cfg,
            junc_db: None,
            jump_db: None,
        }
    }
}

impl Aligner {
    // --- Preset convenience methods (minimap2-rs compatibility) ---

    /// ONT long read preset.
    pub fn map_ont() -> Preset {
        Preset::MapOnt
    }
    /// PacBio CLR preset.
    pub fn map_pb() -> Preset {
        Preset::MapPb
    }
    /// PacBio HiFi preset.
    pub fn map_hifi() -> Preset {
        Preset::MapHifi
    }
    /// Long read high-quality preset.
    pub fn lr_hq() -> Preset {
        Preset::LrHq
    }
    /// Long read HQ all-extension preset.
    pub fn lr_hqae() -> Preset {
        Preset::LrHqae
    }
    /// ICLR preset.
    pub fn map_iclr() -> Preset {
        Preset::MapIclr
    }
    /// Short read preset.
    pub fn sr() -> Preset {
        Preset::Sr
    }
    /// Splice (RNA) preset.
    pub fn splice() -> Preset {
        Preset::Splice
    }
    /// Splice high-quality preset.
    pub fn splice_hq() -> Preset {
        Preset::SpliceHq
    }
    /// Splice short-read preset.
    pub fn splice_sr() -> Preset {
        Preset::SpliceSr
    }
    /// cDNA preset.
    pub fn cdna() -> Preset {
        Preset::Cdna
    }
    /// Assembly 5% divergence preset.
    pub fn asm5() -> Preset {
        Preset::Asm5
    }
    /// Assembly 10% divergence preset.
    pub fn asm10() -> Preset {
        Preset::Asm10
    }
    /// Assembly 20% divergence preset.
    pub fn asm20() -> Preset {
        Preset::Asm20
    }
    /// All-vs-all ONT overlap preset.
    pub fn ava_ont() -> Preset {
        Preset::AvaOnt
    }
    /// All-vs-all PacBio overlap preset.
    pub fn ava_pb() -> Preset {
        Preset::AvaPb
    }

    // --- Constructors ---

    /// Start a builder for overriding the preset's seeding parameters.
    ///
    pub fn builder(preset: Preset) -> AlignerBuilder {
        AlignerBuilder::new(preset)
    }

    /// Load an aligner from a pre-built index file (rammap `RMMI`, minimap2
    /// `.mmi`, or legacy format; the format is detected from the file's magic).
    pub fn from_index(path: &str, preset: Preset) -> io::Result<Self> {
        Aligner::builder(preset).from_index(path)
    }

    /// Load an aligner from any seekable reader positioned at the start of a
    /// rammap (`RMMI`), minimap2 (`.mmi`), or legacy index. Unlike
    /// [`Aligner::from_index`], the caller owns the reader and may bound it to
    /// exactly the index bytes — e.g. a [`std::io::Cursor`] over a slice whose
    /// trailing footer/metadata has been removed, or an index embedded in a
    /// larger container — so loading never depends on the index format ignoring
    /// trailing bytes.
    pub fn from_index_reader<R: std::io::Read + std::io::Seek>(
        reader: &mut R,
        preset: Preset,
    ) -> io::Result<Self> {
        Aligner::builder(preset).from_index_reader(reader)
    }

    /// Build an aligner from a FASTA reference file.
    pub fn from_fasta(path: &str, preset: Preset) -> io::Result<Self> {
        Aligner::builder(preset).from_fasta(path)
    }

    /// Build an aligner from in-memory sequences (name, sequence pairs).
    ///
    pub fn from_seqs(seqs: Vec<(String, Vec<u8>)>, preset: Preset) -> Self {
        Aligner::builder(preset)
            .from_seqs(seqs)
            .expect("Preset defaults are always valid")
    }

    // --- Mapping ---

    /// Align a single-end read against the reference.
    pub fn map_seq(&self, name: &str, seq: &[u8]) -> MapResult {
        self.map_seq_with(name, seq, MapOpts::default())
    }

    /// Run the usual mapping pipeline while omitting output-only conversions.
    /// In particular, this does not disable base alignment when CIGAR is enabled.
    /// The owned iterator releases each internal result as it is consumed and
    /// avoids an additional result vector alongside the processed query.
    pub(crate) fn map_summary(
        &self,
        name: &str,
        seq: &[u8],
    ) -> impl Iterator<Item = MappingSummary> + use<> {
        let pq = self.process_seq_in_session(
            name,
            seq,
            MapOpts::default(),
            &mut MappingSession::new(),
            pipeline::FrontendScratch::ReleaseAfterMapping,
        );
        Self::mapping_summaries(pq)
    }

    /// Mask-only all-chain mapping. These targets are discarded by the mask
    /// consumer regardless of alignment, so avoid aligning their chains.
    /// Their seeds still participate in the unchanged chaining pass.
    pub(crate) fn map_mask_summary(
        &self,
        seq: &[u8],
        self_target: Option<usize>,
        maximum_short_length: usize,
    ) -> impl Iterator<Item = MappingSummary> + use<> {
        debug_assert!(
            self.options
                .flags
                .contains(AlignFlags::ALL_CHAINS | AlignFlags::NO_LJOIN)
                && !self.options.flags.contains(AlignFlags::SPLICE)
        );
        let _cache_limit = crate::mapper::align::dp::limit_current_thread_cache(
            crate::mapper::align::dp::MASK_DP_CACHE_BYTES,
        )
        .release_on_drop();
        let mut session = MappingSession::new();
        session.mapping.set_mask_targets(MaskTargets {
            self_target,
            maximum_short_length,
        });
        let pq = self.process_seq_in_session(
            "",
            seq,
            MapOpts::default(),
            &mut session,
            pipeline::FrontendScratch::ReleaseAfterMapping,
        );
        Self::mapping_summaries(pq)
    }

    fn mapping_summaries(
        pq: pipeline::ProcessedQuery,
    ) -> impl Iterator<Item = MappingSummary> + use<> {
        // Match the public exporter's zip boundary as well as its row order.
        let count = pq.mapqs.len().min(pq.sam_pri.len());
        pq.results.into_iter().take(count).map(|r| MappingSummary {
            target_id: r.ref_id,
            target_start: r.ref_start,
            target_end: r.ref_end,
            query_start: r.query_start,
            query_end: r.query_end,
            strand: if r.is_reverse {
                Strand::Reverse
            } else {
                Strand::Forward
            },
            matches: r.matches,
            block_len: r.block_len,
            score: r.align_score,
        })
    }

    /// Align a single-end read with per-call options (CS/MD toggles).
    ///
    /// If a jump-splice database is loaded ([`Aligner::load_jump_bed`]) and `AlignFlags::SPLICE` is set,
    /// results pass through [`crate::mapper::align::jump::jump_split`] before conversion to [`Mapping`].
    ///
    /// Single-end only; ignored by [`Aligner::map_pair_with`].
    pub fn map_seq_with(&self, name: &str, seq: &[u8], opts: MapOpts) -> MapResult {
        self.map_seq_in_session(
            name,
            seq,
            opts,
            &mut MappingSession::new(),
            pipeline::FrontendScratch::ReleaseAfterMapping,
        )
    }

    /// Align a single-end read while reusing a worker-local mapping session.
    pub fn map_seq_with_session(
        &self,
        name: &str,
        seq: &[u8],
        session: &mut MappingSession,
    ) -> MapResult {
        self.map_seq_with_opts_and_session(name, seq, MapOpts::default(), session)
    }

    /// Align with per-call output options and reusable worker-local scratch.
    pub fn map_seq_with_opts_and_session(
        &self,
        name: &str,
        seq: &[u8],
        opts: MapOpts,
        session: &mut MappingSession,
    ) -> MapResult {
        self.map_seq_in_session(name, seq, opts, session, pipeline::FrontendScratch::Reuse)
    }

    fn map_seq_in_session(
        &self,
        name: &str,
        seq: &[u8],
        opts: MapOpts,
        session: &mut MappingSession,
        scratch: pipeline::FrontendScratch,
    ) -> MapResult {
        let out = self.resolve_out_cfg(&opts);
        let pq = self.process_seq_with_out(name, seq, session, scratch, &out);
        to_map_result(
            &pq,
            &self.index,
            &self.target_names,
            &out,
            &self.options,
            seq.len(),
        )
    }

    fn process_seq_in_session(
        &self,
        name: &str,
        seq: &[u8],
        opts: MapOpts,
        session: &mut MappingSession,
        scratch: pipeline::FrontendScratch,
    ) -> pipeline::ProcessedQuery {
        let out = self.resolve_out_cfg(&opts);
        self.process_seq_with_out(name, seq, session, scratch, &out)
    }

    fn process_seq_with_out(
        &self,
        name: &str,
        seq: &[u8],
        session: &mut MappingSession,
        scratch: pipeline::FrontendScratch,
        out: &OutputConfig,
    ) -> pipeline::ProcessedQuery {
        session.mapping.set_index_alt_hint(self.has_alt_targets);
        let mut pq = pipeline::process_query_with_scratch_policy(
            &self.options,
            &self.index,
            name,
            seq,
            &mut session.alignment,
            &mut session.mapping,
            self.junc_db.as_ref(),
            out,
            scratch,
        );
        if let Some(jdb) = self
            .jump_db
            .as_ref()
            .filter(|_| self.options.flags.contains(AlignFlags::SPLICE))
        {
            let qlen = seq.len();
            for r in pq.results.iter_mut() {
                crate::mapper::align::jump::jump_split(
                    &self.index,
                    &self.options,
                    out,
                    qlen,
                    seq,
                    r,
                    jdb,
                );
            }
        }
        pq
    }

    /// Align a paired-end read pair against the reference.
    pub fn map_pair(&self, name: &str, seq1: &[u8], seq2: &[u8]) -> MapResult {
        self.map_pair_with(name, seq1, seq2, MapOpts::default())
    }

    /// Align a paired-end read pair with per-call options.
    pub fn map_pair_with(&self, name: &str, seq1: &[u8], seq2: &[u8], opts: MapOpts) -> MapResult {
        let mut ctx = AlignmentContext::new();
        let mut map_ctx = MapContext::new();
        map_ctx.set_index_alt_hint(self.has_alt_targets);
        let out = self.resolve_out_cfg(&opts);
        let read1 = ReadInfo {
            qname: name,
            qseq: seq1,
            qual: None,
            comment: None,
            n_seg: 2,
            seg_idx: 0,
        };
        let read2 = ReadInfo {
            qname: name,
            qseq: seq2,
            qual: None,
            comment: None,
            n_seg: 2,
            seg_idx: 1,
        };
        let (output, _stats) = pipeline::align_and_format_pair(
            &self.options,
            &self.index,
            &read1,
            &read2,
            &mut ctx,
            &mut map_ctx,
            self.junc_db.as_ref(),
            &out,
        );
        parse_paf_to_map_result(&output, &self.index)
    }

    /// Loads a BED12 database to extend clipped alignment ends across missed junctions (`minimap2 -j`).
    /// Distinct from [`Aligner::load_junctions_bed`], which only biases splice scoring. Must be called after index construction.
    pub fn load_jump_bed(&mut self, path: &str) -> io::Result<()> {
        let db = crate::mapper::align::jump::JumpDb::load(&self.index, path, 0x1, -1)?;
        self.jump_db = Some(db);
        Ok(())
    }

    /// Load known splice junctions from a BED file (BED6/BED12), enabling
    /// junction-aware splice scoring on subsequent `map_seq` calls. This is the
    /// rammap equivalent of minimap2's `--junc-bed` (and minimap2-rs's
    /// `read_junction_lr`). Reference names in the BED are resolved against the
    /// built index, so this must be called after construction.
    pub fn load_junctions_bed(&mut self, path: &str) -> io::Result<()> {
        let name_to_rid: HashMap<String, usize> = self
            .index
            .seqs
            .iter()
            .enumerate()
            .map(|(i, sq)| (sq.name.clone(), i))
            .collect();
        let db = junc::load_bed_junctions(path, &name_to_rid, self.index.seqs.len())?;
        self.junc_db = Some(db);
        Ok(())
    }

    /// Load per-position splice-site (SPSC) scores from a file, enabling
    /// score-weighted junction-aware splice alignment on subsequent `map_seq`
    /// calls. This is the library equivalent of the CLI's `--spsc` (the
    /// `--junc-bed` alternative that uses graded donor/acceptor scores rather
    /// than boolean known-junction flags). `scale` defaults to `0.7` (the CLI
    /// default for `--spsc-scale`) when `None`. Must be called after construction
    /// so contig names resolve against the built index.
    pub fn load_junctions_spsc(&mut self, path: &str, scale: Option<f32>) -> io::Result<()> {
        let name_to_rid: HashMap<String, usize> = self
            .index
            .seqs
            .iter()
            .enumerate()
            .map(|(i, sq)| (sq.name.clone(), i))
            .collect();
        let max_sc = junc::max_spsc_bonus(
            self.options.scoring.gap_open2,
            self.options.scoring.gap_open,
        );
        let scale = scale.unwrap_or(0.7);
        let seq_lens: Vec<usize> = self.index.seqs.iter().map(|s| s.len).collect();
        let db = junc::load_spsc_scores(
            path,
            &name_to_rid,
            self.index.seqs.len(),
            &seq_lens,
            max_sc,
            scale,
        )?;
        self.junc_db = Some(db);
        Ok(())
    }

    // --- Output ---

    /// Format a pre-computed MapResult as a PAF string.
    pub fn format_paf(&self, name: &str, query_len: usize, result: &MapResult) -> String {
        let mut lines = Vec::new();
        for aln in &result.mappings {
            let strand = if aln.strand == Strand::Forward {
                '+'
            } else {
                '-'
            };
            let mut line = format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                name,
                query_len,
                aln.query_start,
                aln.query_end,
                strand,
                aln.target_name,
                aln.target_len,
                aln.target_start,
                aln.target_end,
                aln.matches,
                aln.block_len,
                aln.mapq,
            );
            if let Some(ref cigar) = aln.cigar {
                line.push_str(&format!("\tcg:Z:{}", cigar));
            }
            lines.push(line);
        }
        lines.join("\n")
    }

    // --- Index management ---

    /// Save the index to a file (RMMI format).
    pub fn save_index(&self, path: &str) -> io::Result<()> {
        self.index.save(path).map_err(io::Error::other)
    }

    /// Access the underlying index.
    pub fn index(&self) -> &Index {
        &self.index
    }

    /// Access the current MapOptions.
    pub fn options(&self) -> &MapOptions {
        &self.options
    }

    /// Mutably access MapOptions for fine-tuning after construction.
    pub fn options_mut(&mut self) -> &mut MapOptions {
        &mut self.options
    }

    /// Mutably access OutputConfig for toggling CIGAR/CS/MD/SAM defaults.
    pub fn output_config_mut(&mut self) -> &mut OutputConfig {
        &mut self.out_cfg
    }

    // --- Internal ---

    fn resolve_out_cfg(&self, opts: &MapOpts) -> OutputConfig {
        let mut out = self.out_cfg.clone();
        if let Some(cs) = opts.cs {
            out.do_cs = cs;
        }
        if let Some(md) = opts.md {
            out.do_md = md;
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn to_map_result(
    pq: &pipeline::ProcessedQuery,
    mi: &Index,
    target_names: &[Arc<str>],
    out: &OutputConfig,
    opt: &MapOptions,
    qlen: usize,
) -> MapResult {
    let mappings = pq
        .results
        .iter()
        .zip(pq.mapqs.iter())
        .zip(pq.sam_pri.iter())
        .enumerate()
        .map(|(idx, ((r, &mapq), &sam_pri_i))| {
            let cigar_str = if out.do_cigar && !r.cigar_str.is_empty() {
                Some(r.cigar_str.clone())
            } else {
                None
            };
            let cigar_ops = cigar_str.as_ref().map(|s| parse_cigar_string(s));
            let full_cigar = cigar_ops.as_ref().map(|ops| {
                let style = pipeline::seq_style(r.is_secondary, sam_pri_i, opt);
                let (head, tail) = pipeline::clip_lengths(r, qlen);
                let clip = |len| CigarOp::from_char(len as u32, style.clip_char()).unwrap();

                let mut full = Vec::with_capacity(ops.len() + 2);
                if head > 0 {
                    full.push(clip(head));
                }
                full.extend_from_slice(ops);
                if tail > 0 {
                    full.push(clip(tail));
                }

                FullCigar {
                    ops: full,
                    seq_range: style.seq_range(qlen, r.query_start, r.query_end),
                }
            });
            let trans_strand = match r.trans_strand {
                1 => Some(Strand::Forward),
                2 => Some(Strand::Reverse),
                _ => None,
            };
            let target_name = Arc::clone(&target_names[r.ref_id]);
            Mapping {
                target_name,
                target_id: r.ref_id,
                target_len: mi.seqs[r.ref_id].len,
                target_start: r.ref_start,
                target_end: r.ref_end,
                query_start: r.query_start,
                query_end: r.query_end,
                strand: if r.is_reverse {
                    Strand::Reverse
                } else {
                    Strand::Forward
                },
                mapq,
                is_primary: !r.is_secondary,
                is_supplementary: !r.is_secondary && !sam_pri_i,
                is_zdrop_rescued: r.split != 0,
                is_spliced: r.is_spliced,
                trans_strand,
                matches: r.matches,
                block_len: r.block_len,
                edit_distance: r.edit_distance,
                cigar: cigar_str,
                cigar_ops,
                full_cigar,
                cs: if out.do_cs && !r.cs_str.is_empty() {
                    Some(r.cs_str.clone())
                } else {
                    None
                },
                md: if out.do_md && !r.md_str.is_empty() {
                    Some(r.md_str.clone())
                } else {
                    None
                },
                score: r.align_score,
                divergence: r.divergence,
                sa_tag: pipeline::build_sa_tag(idx, &pq.results, &pq.mapqs, mi, qlen),
            }
        })
        .collect();
    MapResult { mappings }
}

/// Parse a CIGAR string like "10M2I5M3D8M" into structured CigarOps.
fn parse_cigar_string(s: &str) -> Vec<CigarOp> {
    let mut ops = Vec::new();
    let mut num = 0u32;
    for c in s.chars() {
        if c.is_ascii_digit() {
            num = num * 10 + (c as u32 - '0' as u32);
        } else {
            let Some(op) = CigarOp::from_char(num, c) else {
                continue;
            };
            if num > 0 {
                ops.push(op);
            }
            num = 0;
        }
    }
    ops
}

/// Parse PAF-formatted output back into a MapResult (for paired-end path).
fn parse_paf_to_map_result(paf: &str, _mi: &Index) -> MapResult {
    let mut mappings = Vec::new();
    for line in paf.lines() {
        if line.is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() < 12 {
            continue;
        }
        let target_name: Arc<str> = Arc::from(fields[5]);
        let target_len = fields[6].parse().unwrap_or(0);
        let target_start: usize = fields[7].parse().unwrap_or(0);
        let target_end: usize = fields[8].parse().unwrap_or(0);
        let matches: usize = fields[9].parse().unwrap_or(0);
        let block_len: usize = fields[10].parse().unwrap_or(0);
        let mapq: i32 = fields[11].parse().unwrap_or(0);
        let query_start: usize = fields[2].parse().unwrap_or(0);
        let query_end: usize = fields[3].parse().unwrap_or(0);
        let strand = if fields[4] == "+" {
            Strand::Forward
        } else {
            Strand::Reverse
        };

        // Extract optional tags
        let mut cigar = None;
        let mut cs = None;
        let mut score = 0i32;
        let mut edit_distance = 0u32;
        let mut divergence = 0.0f64;
        let mut is_secondary = false;
        for &tag in &fields[12..] {
            if let Some(val) = tag.strip_prefix("cg:Z:") {
                cigar = Some(val.to_string());
            } else if let Some(val) = tag.strip_prefix("cs:Z:") {
                cs = Some(val.to_string());
            } else if let Some(val) = tag.strip_prefix("AS:i:") {
                score = val.parse().unwrap_or(0);
            } else if let Some(val) = tag.strip_prefix("NM:i:") {
                edit_distance = val.parse().unwrap_or(0);
            } else if let Some(val) = tag.strip_prefix("de:f:") {
                divergence = val.parse().unwrap_or(0.0);
            } else if tag.starts_with("tp:A:S") || tag.starts_with("tp:A:s") {
                is_secondary = true;
            }
        }

        let cigar_ops = cigar.as_ref().map(|s| parse_cigar_string(s));
        let is_spliced = cigar_ops
            .as_ref()
            .is_some_and(|ops| ops.iter().any(|op| op.op == 3));

        // Extract md tag
        let mut md = None;
        for &tag in &fields[12..] {
            if let Some(val) = tag.strip_prefix("MD:Z:") {
                md = Some(val.to_string());
            }
        }

        // Find target_id by name
        let target_id = _mi
            .seqs
            .iter()
            .position(|s| s.name.as_str() == &*target_name)
            .unwrap_or(0);

        mappings.push(Mapping {
            target_name,
            target_id,
            target_len,
            target_start,
            target_end,
            query_start,
            query_end,
            strand,
            mapq,
            is_primary: !is_secondary,
            is_supplementary: false,
            is_zdrop_rescued: false,
            is_spliced,
            trans_strand: None,
            matches,
            block_len,
            edit_distance,
            cigar,
            cigar_ops,
            full_cigar: None,
            cs,
            md,
            score,
            divergence,
            sa_tag: None,
        });
    }
    MapResult { mappings }
}

// ---------------------------------------------------------------------------
// Preset application (moved from main.rs)
// ---------------------------------------------------------------------------

/// Apply a preset by string name (e.g., "map-ont", "sr", "splice").
///
/// This is the same function used by the CLI's `-x` flag. Modifies `opt`,
/// `k`, `w`, and `is_hpc` in place. Returns an error if the preset name
/// is not recognized so the caller can abort rather than silently using
/// the default configuration.
pub fn apply_preset_str(
    opt: &mut MapOptions,
    k: &mut usize,
    w: &mut usize,
    is_hpc: &mut bool,
    preset: &str,
) -> Result<(), String> {
    // Reset SIMD cap each time so switching presets has predictable behavior.
    // Specific presets below opt back into a cap if their workload is hurt by
    // AVX-512's per-core license throttling (chain/seed-heavy presets where DP
    // is a small fraction of CPU time).
    crate::mapper::align::dp::set_simd_cap(crate::mapper::align::dp::SimdCap::Auto);
    match preset {
        "lr" | "map-ont" => {
            *k = 15;
            *w = 10;
        }
        "map10k" | "map-pb" => {
            *is_hpc = true;
            *k = 19;
        }
        "lr:hq" => {
            *k = 19;
            *w = 19;
            opt.chaining.max_gap = 10000;
            opt.seeding.min_mid_occ = 50;
            opt.seeding.max_mid_occ = 500;
        }
        "map-hifi" | "map-ccs" => {
            *k = 19;
            *w = 19;
            opt.chaining.max_gap = 10000;
            opt.seeding.min_mid_occ = 50;
            opt.seeding.max_mid_occ = 500;
            opt.scoring.match_score = 1;
            opt.scoring.mismatch_penalty = 4;
            opt.scoring.gap_open = 6;
            opt.scoring.gap_open2 = 26;
            opt.scoring.gap_extend = 2;
            opt.scoring.gap_extend2 = 1;
            opt.alignment.min_dp_max = 200;
        }
        "lr:hqae" => {
            *k = 25;
            *w = 51;
            opt.flags.insert(AlignFlags::RMQ_CHAIN);
            opt.seeding.min_mid_occ = 50;
            opt.seeding.max_mid_occ = 500;
            opt.chaining.rmq_inner_dist = 5000;
            opt.seeding.occ_dist = 200;
            opt.filtering.best_n = 100;
            opt.chaining.chain_gap_scale = 5.0;
        }
        "map-iclr-prerender" => {
            *k = 15;
            opt.scoring.mismatch_penalty = 6;
            opt.scoring.transition = 1;
            opt.scoring.gap_open = 10;
            opt.scoring.gap_open2 = 50;
        }
        "map-iclr" => {
            *k = 19;
            opt.scoring.mismatch_penalty = 6;
            opt.scoring.transition = 4;
            opt.scoring.gap_open = 10;
            opt.scoring.gap_open2 = 50;
        }
        p if p.starts_with("asm") => {
            *k = 19;
            *w = 19;
            opt.chaining.bandwidth = 1000;
            opt.chaining.bandwidth_long = 100000;
            opt.chaining.max_gap = 10000;
            opt.flags.insert(AlignFlags::RMQ_CHAIN);
            opt.seeding.min_mid_occ = 50;
            opt.seeding.max_mid_occ = 500;
            opt.alignment.min_dp_max = 200;
            opt.filtering.best_n = 50;
            match p {
                "asm5" => {
                    opt.scoring.match_score = 1;
                    opt.scoring.mismatch_penalty = 19;
                    opt.scoring.gap_open = 39;
                    opt.scoring.gap_open2 = 81;
                    opt.scoring.gap_extend = 3;
                    opt.scoring.gap_extend2 = 1;
                    opt.alignment.zdrop = 200;
                    opt.alignment.zdrop_inv = 200;
                }
                "asm10" => {
                    opt.scoring.match_score = 1;
                    opt.scoring.mismatch_penalty = 9;
                    opt.scoring.gap_open = 16;
                    opt.scoring.gap_open2 = 41;
                    opt.scoring.gap_extend = 2;
                    opt.scoring.gap_extend2 = 1;
                    opt.alignment.zdrop = 200;
                    opt.alignment.zdrop_inv = 200;
                }
                "asm20" => {
                    opt.scoring.match_score = 1;
                    opt.scoring.mismatch_penalty = 4;
                    opt.scoring.gap_open = 6;
                    opt.scoring.gap_open2 = 26;
                    opt.scoring.gap_extend = 2;
                    opt.scoring.gap_extend2 = 1;
                    opt.alignment.zdrop = 200;
                    opt.alignment.zdrop_inv = 200;
                    *w = 10;
                }
                _ => {
                    return Err(format!(
                        "unrecognized asm preset '{}' (expected asm5, asm10, or asm20)",
                        p
                    ));
                }
            }
        }
        "short" | "sr" => {
            // Cap SIMD at AVX2: SR mapping spends ~7-10% of CPU in DP and the rest
            // in chaining/seeding/output, so AVX-512's all-core license throttle
            // (200-600 MHz drop on Skylake-X / Cascade / Cooper Lake) costs more
            // than the DP speedup wins. RAMMAP_FORCE_AVX512=1 overrides this.
            crate::mapper::align::dp::set_simd_cap(crate::mapper::align::dp::SimdCap::Avx2);
            *k = 21;
            *w = 11;
            opt.flags.insert(
                AlignFlags::SHORT_READ
                    | AlignFlags::FRAG_MODE
                    | AlignFlags::NO_PRINT_2ND
                    | AlignFlags::HEAP_SORT,
            );
            opt.pairing.pe_ori = 1;
            opt.scoring.match_score = 2;
            opt.scoring.mismatch_penalty = 8;
            opt.scoring.gap_open = 12;
            opt.scoring.gap_extend = 2;
            opt.scoring.gap_open2 = 24;
            opt.scoring.gap_extend2 = 1;
            opt.alignment.zdrop = 100;
            opt.alignment.zdrop_inv = 100;
            opt.alignment.end_bonus = 10;
            opt.pairing.max_frag_len = 800;
            opt.chaining.max_gap = 100;
            opt.chaining.bandwidth = 100;
            opt.chaining.bandwidth_long = 100;
            opt.filtering.pri_ratio = 0.5;
            opt.chaining.min_cnt = 2;
            opt.chaining.min_chain_score = 25;
            opt.alignment.min_dp_max = 40;
            opt.filtering.best_n = 20;
            opt.seeding.mid_occ = 1000;
            opt.seeding.max_occ = 5000;
            opt.mini_batch_size = 50_000_000;
        }
        p if p.starts_with("splice") || p == "cdna" => {
            *k = 15;
            *w = 5;
            opt.flags.insert(
                AlignFlags::SPLICE
                    | AlignFlags::SPLICE_FOR
                    | AlignFlags::SPLICE_REV
                    | AlignFlags::SPLICE_FLANK,
            );
            opt.alignment.max_sw_mat = 0;
            opt.chaining.max_gap = 2000;
            opt.chaining.max_gap_ref = 200000;
            opt.chaining.bandwidth = 200000;
            opt.chaining.bandwidth_long = 200000;
            opt.scoring.match_score = 1;
            opt.scoring.mismatch_penalty = 2;
            opt.scoring.gap_open = 2;
            opt.scoring.gap_extend = 1;
            opt.scoring.gap_open2 = 32;
            opt.scoring.gap_extend2 = 0;
            opt.scoring.noncanon_penalty = 9;
            opt.scoring.junc_bonus = 9;
            opt.scoring.junc_pen = 5;
            opt.alignment.zdrop = 200;
            opt.alignment.zdrop_inv = 100;
            opt.filtering.is_splice = true;
            if p == "splice:hq" {
                opt.scoring.noncanon_penalty = 5;
                opt.scoring.mismatch_penalty = 4;
                opt.scoring.gap_open = 6;
                opt.scoring.gap_open2 = 24;
            } else if p == "splice:sr" {
                opt.flags.insert(
                    AlignFlags::NO_PRINT_2ND
                        | AlignFlags::HEAP_SORT
                        | AlignFlags::FRAG_MODE
                        | AlignFlags::WEAK_PAIRING
                        | AlignFlags::SR_RNA,
                );
                opt.scoring.noncanon_penalty = 5;
                opt.scoring.mismatch_penalty = 4;
                opt.scoring.gap_open = 6;
                opt.scoring.gap_open2 = 24;
                opt.chaining.min_chain_score = 25;
                opt.alignment.min_dp_max = 40;
                opt.alignment.min_dp_len = 20;
                opt.pairing.pe_ori = 1;
                opt.filtering.best_n = 10;
                opt.mini_batch_size = 100_000_000;
            }
        }
        "ava-ont" => {
            // Cap SIMD at AVX2 — AVA workload is dominated by chaining (ALL_CHAINS)
            // with no base-level alignment, so AVX-512 throttling pure-loses here.
            crate::mapper::align::dp::set_simd_cap(crate::mapper::align::dp::SimdCap::Avx2);
            *k = 15;
            *w = 5;
            opt.flags.insert(
                AlignFlags::ALL_CHAINS
                    | AlignFlags::NO_DIAG
                    | AlignFlags::NO_DUAL
                    | AlignFlags::NO_LJOIN,
            );
            opt.chaining.min_chain_score = 100;
            opt.filtering.pri_ratio = 0.0;
            opt.chaining.max_chain_skip = 25;
            opt.chaining.bandwidth = 2000;
            opt.chaining.bandwidth_long = 2000;
            opt.seeding.occ_dist = 0;
        }
        "ava-pb" => {
            // Cap SIMD at AVX2 — same reasoning as ava-ont.
            crate::mapper::align::dp::set_simd_cap(crate::mapper::align::dp::SimdCap::Avx2);
            *is_hpc = true;
            *k = 19;
            *w = 5;
            opt.flags.insert(
                AlignFlags::ALL_CHAINS
                    | AlignFlags::NO_DIAG
                    | AlignFlags::NO_DUAL
                    | AlignFlags::NO_LJOIN,
            );
            opt.chaining.min_chain_score = 100;
            opt.filtering.pri_ratio = 0.0;
            opt.chaining.max_chain_skip = 25;
            opt.chaining.bandwidth_long = opt.chaining.bandwidth;
            opt.seeding.occ_dist = 0;
        }
        _ => {
            return Err(format!("unrecognized preset '{}'", preset));
        }
    }
    finalize_options(opt, *k);
    Ok(())
}

// ---------------------------------------------------------------------------
// Low-level pairwise DP alignment API
// ---------------------------------------------------------------------------

/// Scoring parameters for pairwise DP alignment.
#[derive(Debug, Clone)]
pub struct DpScoring {
    /// Match score (positive, e.g., 2).
    pub match_score: i32,
    /// Mismatch penalty (positive, applied as negative, e.g., 4).
    pub mismatch: i32,
    /// Gap open penalty (positive, e.g., 4).
    pub gap_open: i32,
    /// Gap extend penalty (positive, e.g., 2).
    pub gap_extend: i32,
    /// Second gap open penalty for dual-affine model (0 to disable).
    pub gap_open2: i32,
    /// Second gap extend penalty for dual-affine model (0 to disable).
    pub gap_extend2: i32,
}

impl Default for DpScoring {
    fn default() -> Self {
        DpScoring {
            match_score: 2,
            mismatch: 4,
            gap_open: 4,
            gap_extend: 2,
            gap_open2: 0,
            gap_extend2: 0,
        }
    }
}

/// Result of a pairwise DP alignment.
#[derive(Debug, Clone)]
pub struct DpAlignment {
    /// Alignment score.
    pub score: i32,
    /// CIGAR string (M/I/D operations).
    pub cigar: String,
    /// Query start position (0-based). For extension mode, may be > 0.
    pub query_start: usize,
    /// Query end position (exclusive).
    pub query_end: usize,
    /// Target start position (0-based).
    pub target_start: usize,
    /// Target end position (exclusive).
    pub target_end: usize,
}

/// Align two nt4-encoded sequences using the SIMD-optimized DP engine.
///
/// Performs semi-global extension alignment used to fill the gap between two
/// adjacent chained anchors: aligns `query` against `target` with affine gap
/// penalties, returning the best-scoring alignment with CIGAR traceback.
///
/// Sequences must be nt4-encoded (0=A, 1=C, 2=G, 3=T, 4=N). Use
/// [`encode_nt4`] to convert from ASCII.
///
/// # Parameters
/// - `query`: nt4-encoded query sequence
/// - `target`: nt4-encoded target sequence
/// - `scoring`: gap penalties and match/mismatch scores
/// - `bandwidth`: band width for banded alignment (-1 for full matrix)
///
pub fn dp_align(query: &[u8], target: &[u8], scoring: &DpScoring, bandwidth: i32) -> DpAlignment {
    use crate::mapper::align::dp;
    use crate::mapper::align::extend::build_scoring_matrix;

    let mat = build_scoring_matrix(scoring.match_score, scoring.mismatch);
    let mut ez = dp::DpResult::default();

    if scoring.gap_open2 > 0 || scoring.gap_extend2 > 0 {
        dp::extend_dual_affine(
            query,
            target,
            5,
            &mat,
            scoring.gap_open as i8,
            scoring.gap_extend as i8,
            scoring.gap_open2 as i8,
            scoring.gap_extend2 as i8,
            bandwidth,
            -1,
            0,
            dp::APPROX_MAX,
            &mut ez,
        );
    } else {
        dp::extend_single_affine(
            query,
            target,
            5,
            &mat,
            scoring.gap_open as i8,
            scoring.gap_extend as i8,
            bandwidth,
            -1,
            0,
            dp::APPROX_MAX,
            &mut ez,
        );
    }

    let cigar_raw = &ez.cigar;
    let cigar = raw_cigar_to_string(cigar_raw);
    let (qs, qe, ts, te) = cigar_bounds(cigar_raw);
    // Recompute score from CIGAR for consistency across SIMD variants
    let score = compute_score_from_cigar(
        cigar_raw,
        query,
        target,
        &mat,
        scoring.gap_open,
        scoring.gap_extend,
        scoring.gap_open2,
        scoring.gap_extend2,
    );
    DpAlignment {
        score,
        cigar,
        query_start: qs,
        query_end: qe,
        target_start: ts,
        target_end: te,
    }
}

/// Global alignment (Needleman-Wunsch): align full query to full target.
///
/// True banded NW using the Suzuki-Kasahara formulation
/// Produces a CIGAR spanning both sequences end-to-end with
/// proper NW boundary conditions (gap penalties on first row/column).
///
/// Uses single-affine gap model (gap_open2/gap_extend2 are ignored).
///
/// # Parameters
/// - `bandwidth`: band width for banded alignment (-1 for full matrix)
pub fn dp_global(query: &[u8], target: &[u8], scoring: &DpScoring, bandwidth: i32) -> DpAlignment {
    use crate::mapper::align::dp;
    use crate::mapper::align::extend::build_scoring_matrix;

    let mat = build_scoring_matrix(scoring.match_score, scoring.mismatch);
    let mut ez = dp::DpResult::default();
    dp::global_align(
        query,
        target,
        5,
        &mat,
        scoring.gap_open,
        scoring.gap_extend,
        bandwidth,
        &mut ez,
    );

    let cigar = raw_cigar_to_string(&ez.cigar);
    let (qs, qe, ts, te) = cigar_bounds(&ez.cigar);
    DpAlignment {
        score: ez.score,
        cigar,
        query_start: qs,
        query_end: qe,
        target_start: ts,
        target_end: te,
    }
}

/// Local alignment (Smith-Waterman): find the best-scoring local region.
///
/// Two-phase approach:
/// 1. Forward Smith-Waterman to find the optimal endpoint (score, qe, te)
/// 2. Reverse extension from endpoint to find start position + CIGAR
///
/// The reverse extension uses `EXTENSION_ONLY | REV_CIGAR` on reversed
/// prefixes — it extends backward from the endpoint, stopping at the
/// optimal start, and outputs the CIGAR in forward order. Both phases
/// use SIMD-accelerated kernels.
pub fn dp_local(query: &[u8], target: &[u8], scoring: &DpScoring) -> DpAlignment {
    use crate::mapper::align::dp;
    use crate::mapper::align::extend::build_scoring_matrix;

    let mat = build_scoring_matrix(scoring.match_score, scoring.mismatch);

    // Phase 1: Forward Smith-Waterman to find the best endpoint
    let mut qp = dp::lightweight_profile_init(query.len() as i32, query, 5, &mat);
    let (score, q_end, t_end) = dp::lightweight_align_i16(
        &mut qp,
        target.len() as i32,
        target,
        scoring.gap_open,
        scoring.gap_extend,
    );
    if score <= 0 || q_end < 0 || t_end < 0 {
        return DpAlignment {
            score: 0,
            cigar: String::new(),
            query_start: 0,
            query_end: 0,
            target_start: 0,
            target_end: 0,
        };
    }

    let qe = q_end as usize + 1;
    let te = t_end as usize + 1;

    // Phase 2: Reverse extension → start position + CIGAR in one pass
    let q_rev: Vec<u8> = query[..qe].iter().rev().copied().collect();
    let t_rev: Vec<u8> = target[..te].iter().rev().copied().collect();
    let mut ez = dp::DpResult::default();
    dp::extend_single_affine(
        &q_rev,
        &t_rev,
        5,
        &mat,
        scoring.gap_open as i8,
        scoring.gap_extend as i8,
        -1,
        score,
        0,
        dp::EXTENSION_ONLY | dp::REV_CIGAR,
        &mut ez,
    );

    let cigar = raw_cigar_to_string(&ez.cigar);
    let (_, cig_qlen, _, cig_tlen) = cigar_bounds(&ez.cigar);
    let qs = qe - cig_qlen;
    let ts = te - cig_tlen;

    DpAlignment {
        score,
        cigar,
        query_start: qs,
        query_end: qe,
        target_start: ts,
        target_end: te,
    }
}

/// Extension alignment: align from position 0 outward, stopping at the best score.
///
/// Useful for extending a seed match left or right. Returns the optimal-scoring
/// prefix alignment (may not reach the end of either sequence).
pub fn dp_extension(
    query: &[u8],
    target: &[u8],
    scoring: &DpScoring,
    bandwidth: i32,
) -> DpAlignment {
    use crate::mapper::align::dp::{self, EXTENSION_ONLY};
    use crate::mapper::align::extend::build_scoring_matrix;

    let mat = build_scoring_matrix(scoring.match_score, scoring.mismatch);
    let mut ez = dp::DpResult::default();

    let zdrop = 400; // default z-drop threshold for extension
    if scoring.gap_open2 > 0 || scoring.gap_extend2 > 0 {
        dp::extend_dual_affine(
            query,
            target,
            5,
            &mat,
            scoring.gap_open as i8,
            scoring.gap_extend as i8,
            scoring.gap_open2 as i8,
            scoring.gap_extend2 as i8,
            bandwidth,
            zdrop,
            0,
            EXTENSION_ONLY,
            &mut ez,
        );
    } else {
        dp::extend_single_affine(
            query,
            target,
            5,
            &mat,
            scoring.gap_open as i8,
            scoring.gap_extend as i8,
            bandwidth,
            zdrop,
            0,
            EXTENSION_ONLY,
            &mut ez,
        );
    }

    let cigar = raw_cigar_to_string(&ez.cigar);
    let (qs, qe, ts, te) = cigar_bounds(&ez.cigar);
    let ext_qe = if ez.max_score_query_pos >= 0 {
        std::cmp::min(qe, ez.max_score_query_pos as usize + 1)
    } else {
        qe
    };
    let ext_te = if ez.max_score_target_pos >= 0 {
        std::cmp::min(te, ez.max_score_target_pos as usize + 1)
    } else {
        te
    };
    DpAlignment {
        score: ez.score,
        cigar,
        query_start: qs,
        query_end: ext_qe,
        target_start: ts,
        target_end: ext_te,
    }
}

/// Encode an ASCII DNA sequence to nt4 (A=0, C=1, G=2, T=3, N=4).
///
/// Required for DP alignment functions which operate on nt4-encoded sequences.
pub fn encode_nt4(seq: &[u8]) -> Vec<u8> {
    seq.iter()
        .map(|&b| crate::mapper::align::extend::encode_nt4_byte(b))
        .collect()
}

/// Compute true alignment score from raw CIGAR + sequences.
/// Walks the CIGAR, scoring matches/mismatches from the matrix and gaps with
/// affine penalties. If gap_open2/gap_extend2 are nonzero, uses dual-affine
/// model (min of both gap costs).
// Preserve the established native mapping/DP argument contract.
#[allow(clippy::too_many_arguments)]
fn compute_score_from_cigar(
    cigar: &[u32],
    query: &[u8],
    target: &[u8],
    mat: &[i8],
    gapo: i32,
    gape: i32,
    gapo2: i32,
    gape2: i32,
) -> i32 {
    let dual = gapo2 > 0 || gape2 > 0;
    let mut score = 0i32;
    let mut qi = 0usize;
    let mut ti = 0usize;
    for &c in cigar {
        let len = (c >> 4) as usize;
        match c & 0xf {
            0 => {
                // M: match/mismatch
                for _ in 0..len {
                    if qi < query.len() && ti < target.len() {
                        score +=
                            mat[target[ti].min(4) as usize * 5 + query[qi].min(4) as usize] as i32;
                    }
                    qi += 1;
                    ti += 1;
                }
            }
            1 => {
                // I: insertion (query gap)
                let cost = gapo + gape * len as i32;
                if dual {
                    let cost2 = gapo2 + gape2 * len as i32;
                    score -= cost.min(cost2);
                } else {
                    score -= cost;
                }
                qi += len;
            }
            2 => {
                // D: deletion (target gap)
                let cost = gapo + gape * len as i32;
                if dual {
                    let cost2 = gapo2 + gape2 * len as i32;
                    score -= cost.min(cost2);
                } else {
                    score -= cost;
                }
                ti += len;
            }
            _ => {}
        }
    }
    score
}

/// Convert raw u32 CIGAR (len<<4 | op) to a human-readable string.
fn raw_cigar_to_string(cigar: &[u32]) -> String {
    let mut s = String::new();
    for &c in cigar {
        let len = c >> 4;
        let op = match c & 0xf {
            0 => 'M',
            1 => 'I',
            2 => 'D',
            _ => '?',
        };
        s.push_str(&format!("{}{}", len, op));
    }
    s
}

/// Compute aligned region bounds from raw CIGAR.
fn cigar_bounds(cigar: &[u32]) -> (usize, usize, usize, usize) {
    let mut qlen = 0usize;
    let mut tlen = 0usize;
    for &c in cigar {
        let len = (c >> 4) as usize;
        match c & 0xf {
            0 => {
                qlen += len;
                tlen += len;
            } // M
            1 => {
                qlen += len;
            } // I
            2 => {
                tlen += len;
            } // D
            _ => {}
        }
    }
    (0, qlen, 0, tlen)
}
