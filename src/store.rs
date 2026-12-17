//! Bounded FASTX ingestion and disk-backed source reads/minimizer sketches.
//!
//! Only a fixed-size FASTX batch is retained during ingestion. Rayon workers
//! normalize DNA, validate qualities, create minimizer sketches and pack reads. Later stages keep
//! one u64 file offset per read and retrieve individual reads with positional
//! I/O, without sharing a seek cursor. Sketches are replayed in bounded batches.
//! Scratch files are owned by the store and removed when it is dropped.

use crate::minimizer::{
    Minimizer, SketchConfig, SketchRead, sketch, sketch_metamdbg, sketch_metamdbg_native_positions,
};
use anyhow::{Context, Result, ensure};
use flate2::{Compression, read::ZlibDecoder, write::ZlibEncoder};
use needletail::parse_fastx_file;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use tempfile::TempPath;

const RAW_MAGIC: &[u8; 8] = b"TASMRAW1";
const SKETCH_MAGIC: &[u8; 8] = b"TASMSKT1";
const QUALITY_MAGIC: &[u8; 8] = b"TASMQAL1";
const INDEX_MAGIC: &[u8; 8] = b"TASMIDX1";
const RAW_HEADER_BYTES: usize = 16;
const MAX_BATCH_READS: usize = 1024;
const MAX_NAME_BYTES: usize = 1024 * 1024;

type PendingRead = (String, Vec<u8>, Option<Vec<u8>>);
type SketchFunction = fn(&[u8], usize, SketchConfig) -> SketchRead;

struct StorePath {
    path: PathBuf,
    temporary: Option<TempPath>,
}
impl StorePath {
    fn temporary(path: TempPath) -> Self {
        Self {
            path: path.to_path_buf(),
            temporary: Some(path),
        }
    }
    fn persistent(path: PathBuf) -> Self {
        Self {
            path,
            temporary: None,
        }
    }
    fn keep(&mut self) -> Result<()> {
        if let Some(path) = self.temporary.take() {
            path.keep().context("retain source-store file")?;
        }
        Ok(())
    }
}
impl AsRef<Path> for StorePath {
    fn as_ref(&self) -> &Path {
        &self.path
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReadStoreSnapshot {
    pub raw_path: PathBuf,
    pub quality_path: PathBuf,
    pub sketch_path: PathBuf,
    pub index_path: PathBuf,
    /// Logical native source-sketch view; original packed/sketch files remain
    /// unchanged. Older snapshots deserialize to the unfiltered view.
    #[serde(default)]
    pub excluded_minimizers: Vec<u64>,
    /// Persisted selector parameters for modern segmented profiles; legacy snapshots omit this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sketch_config: Option<SketchConfig>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct InputStats {
    pub reads: usize,
    pub bases: u64,
    pub filtered_reads: usize,
    pub filtered_bases: u64,
    pub sketch_minimizers: usize,
    pub max_read_length: usize,
    pub read_n50: usize,
    pub quality_bases: u64,
}

/// Graph input has no nucleotide coordinates. Corrected nanopore minimizer
/// reads may contain tokens absent from that source read's original sequence.
#[derive(Clone, Debug)]
pub struct TokenRead {
    pub read_id: usize,
    pub segments: Vec<Vec<u64>>,
}

pub trait GraphSketchSource {
    /// Width required by the source token encoding. Eight is conservative for
    /// custom sources; compact native/segmented stores override this hint.
    fn graph_token_bytes(&self) -> usize {
        8
    }

    fn for_each_graph_batch(
        &self,
        batch_bytes: usize,
        callback: impl FnMut(&[TokenRead]) -> Result<()>,
    ) -> Result<()>;
}

/// Native graph input is palindrome-purged independently from the original
/// coordinate sketches retained for read-to-contig reconstruction. Native read
/// selection uses automatic lastK here even when assembly max-k is explicit.
pub struct MetamdbgGraphSource<'a, S> {
    source: &'a S,
    first_k: usize,
    purge_last_k: usize,
    preserve_segments: bool,
}
impl<'a, S: GraphSketchSource> MetamdbgGraphSource<'a, S> {
    pub fn new(source: &'a S, first_k: usize, purge_last_k: usize) -> Self {
        assert!(first_k > 0);
        Self {
            source,
            first_k,
            purge_last_k,
            preserve_segments: false,
        }
    }
    /// Segmented sketches preserve ambiguous-base boundaries throughout graph input.
    pub fn segmented(source: &'a S, first_k: usize, purge_last_k: usize) -> Self {
        Self {
            preserve_segments: true,
            ..Self::new(source, first_k, purge_last_k)
        }
    }
}
impl<S: GraphSketchSource> GraphSketchSource for MetamdbgGraphSource<'_, S> {
    fn graph_token_bytes(&self) -> usize {
        self.source.graph_token_bytes()
    }

    fn for_each_graph_batch(
        &self,
        batch_bytes: usize,
        mut callback: impl FnMut(&[TokenRead]) -> Result<()>,
    ) -> Result<()> {
        let first_k = self.first_k;
        let purge_last_k = self.purge_last_k;
        let preserve_segments = self.preserve_segments;
        self.source.for_each_graph_batch(batch_bytes, |batch| {
            let purged: Vec<_> = batch
                .par_iter()
                .map(|read| {
                    if !preserve_segments {
                        // Historical native cache/oracle behavior only.
                        let flat: Vec<_> = read.segments.iter().flatten().copied().collect();
                        let tokens = crate::minimizer::purge_metamdbg_palindromes(
                            &flat,
                            first_k,
                            purge_last_k,
                        );
                        return TokenRead {
                            read_id: read.read_id,
                            segments: if tokens.is_empty() {
                                Vec::new()
                            } else {
                                vec![tokens]
                            },
                        };
                    }
                    TokenRead {
                        read_id: read.read_id,
                        // An ambiguous-base boundary cannot create a graph edge.
                        segments: read
                            .segments
                            .iter()
                            .filter_map(|segment| {
                                let tokens = crate::minimizer::purge_metamdbg_palindromes(
                                    segment,
                                    first_k,
                                    purge_last_k,
                                );
                                (!tokens.is_empty()).then_some(tokens)
                            })
                            .collect(),
                    }
                })
                .collect();
            callback(&purged)
        })
    }
}

pub struct ReadStore {
    // Field drop order closes the handle before removing its scratch path.
    raw: File,
    raw_path: StorePath,
    sketch_path: StorePath,
    quality: File,
    quality_path: StorePath,
    quality_offsets: Vec<u64>,
    read_lengths: Vec<u32>,
    /// Includes a final file-end sentinel for cheap record-size validation.
    offsets: Vec<u64>,
    max_read_length: usize,
    sketch_fn: SketchFunction,
    native_profile: bool,
    minimizer_profile: u64,
    selector_config: Option<SketchConfig>,
    excluded_minimizers: HashSet<u64>,
    partition_cache: Option<HashMap<usize, CachedPartitionRead>>,
}

struct CachedPartitionRead {
    raw: Box<[u8]>,
}
struct PartitionCacheScope<'a> {
    store: &'a mut ReadStore,
}
impl Drop for PartitionCacheScope<'_> {
    fn drop(&mut self) {
        self.store.partition_cache = None;
    }
}

impl GraphSketchSource for ReadStore {
    fn graph_token_bytes(&self) -> usize {
        if let Some(config) = self.selector_config {
            if config.k <= 16 { 4 } else { 8 }
        } else if self.native_profile {
            4
        } else {
            8
        }
    }

    fn for_each_graph_batch(
        &self,
        batch_bytes: usize,
        mut callback: impl FnMut(&[TokenRead]) -> Result<()>,
    ) -> Result<()> {
        self.for_each_sketch_batch(batch_bytes, |batch| {
            let tokens: Vec<_> = batch
                .iter()
                .map(|read| TokenRead {
                    read_id: read.read_id,
                    segments: read
                        .segments
                        .iter()
                        .map(|segment| segment.iter().map(|anchor| anchor.token).collect())
                        .collect(),
                })
                .collect();
            callback(&tokens)
        })
    }
}

struct PreparedRead {
    packed: Vec<u8>,
    n_data: Vec<u8>,
    n_count: u32,
    n_encoding: u32,
    sketch: SketchRead,
    quality_record: Vec<u8>,
}

impl ReadStore {
    /// Load one native donor cohort, retaining packed original DNA only.
    /// Qualities remain compressed on disk and are decoded only on demand.
    /// The exclusive scope clears the cache on return, error, or unwind.
    pub fn with_partition_cache<T>(
        &mut self,
        read_ids: &[usize],
        run: impl FnOnce(&ReadStore) -> Result<T>,
    ) -> Result<T> {
        ensure!(
            self.partition_cache.is_none(),
            "nested read-partition cache"
        );
        let mut ids = read_ids.to_vec();
        ids.sort_unstable();
        ids.dedup();
        let loaded = ids
            .par_iter()
            .map(|&id| {
                Ok((
                    id,
                    CachedPartitionRead {
                        raw: self.read_raw_record(id)?,
                    },
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let bytes: usize = loaded.iter().map(|(_, r)| r.raw.len()).sum();
        log::debug!(
            "Loaded read partition: {} reads, {bytes} packed-DNA/name bytes",
            loaded.len()
        );
        self.partition_cache = Some(loaded.into_iter().collect());
        let scope = PartitionCacheScope { store: self };
        run(&*scope.store)
    }

    /// Stream records in source-file/source-record order. The configured base
    /// budget is strict: an individual admitted read larger than that budget
    /// returns an actionable error, instead of silently growing the working
    /// batch. Needletail itself must buffer that record before we can reject it.
    pub fn create(
        paths: &[impl AsRef<Path>],
        min_length: usize,
        config: SketchConfig,
        dir: &Path,
        batch_bases: usize,
    ) -> Result<(Self, InputStats)> {
        Self::create_with_sketch(paths, min_length, config, dir, batch_bases, sketch, false)
    }

    pub fn create_metamdbg(
        paths: &[impl AsRef<Path>],
        min_length: usize,
        config: SketchConfig,
        dir: &Path,
        batch_bases: usize,
    ) -> Result<(Self, InputStats)> {
        Self::create_with_sketch(
            paths,
            min_length,
            config,
            dir,
            batch_bases,
            if config.is_simd_profile() {
                sketch_metamdbg
            } else {
                // Native ReadParserFastMinimizer recruits in compressed-run
                // coordinates. Murmur3 assembly sketches must keep that same
                // convention; generic sketches still report raw DNA offsets.
                sketch_metamdbg_native_positions
            },
            true,
        )
    }

    fn create_with_sketch(
        paths: &[impl AsRef<Path>],
        min_length: usize,
        config: SketchConfig,
        dir: &Path,
        batch_bases: usize,
        sketch_fn: SketchFunction,
        native_profile: bool,
    ) -> Result<(Self, InputStats)> {
        config.validate()?;
        ensure!(
            batch_bases > 0,
            "read-store batch base budget must be positive"
        );
        fs::create_dir_all(dir)
            .with_context(|| format!("create read-store scratch directory {}", dir.display()))?;
        let mut raw = tempfile::Builder::new().prefix("reads-").tempfile_in(dir)?;
        let mut sketches = tempfile::Builder::new()
            .prefix("sketches-")
            .tempfile_in(dir)?;
        let mut quality = tempfile::Builder::new()
            .prefix("qualities-")
            .tempfile_in(dir)?;
        let mut quality_offsets = Vec::new();
        let mut read_lengths = Vec::new();
        let mut offsets = Vec::new();
        let mut stats = InputStats::default();
        {
            let mut raw_writer = BufWriter::new(raw.as_file_mut());
            let mut sketch_writer = BufWriter::new(sketches.as_file_mut());
            let mut quality_writer = BufWriter::new(quality.as_file_mut());
            quality_writer.write_all(QUALITY_MAGIC)?;
            let mut quality_position = QUALITY_MAGIC.len() as u64;
            raw_writer.write_all(RAW_MAGIC)?;
            sketch_writer.write_all(SKETCH_MAGIC)?;
            let mut raw_position = RAW_MAGIC.len() as u64;
            let mut batch: Vec<PendingRead> = Vec::new();
            let mut batch_size = 0usize;
            for path in paths {
                let path = path.as_ref();
                let mut reader = parse_fastx_file(path)
                    .with_context(|| format!("opening FASTX {}", path.display()))?;
                while let Some(record) = reader.next() {
                    let record =
                        record.with_context(|| format!("parsing FASTX {}", path.display()))?;
                    let sequence = record.seq();
                    let length = sequence.len();
                    if length < min_length {
                        stats.filtered_reads += 1;
                        stats.filtered_bases = stats
                            .filtered_bases
                            .checked_add(length as u64)
                            .context("filtered base count overflow")?;
                        continue;
                    }
                    ensure!(
                        length <= u32::MAX as usize,
                        "read exceeds 32-bit coordinate range in {}",
                        path.display()
                    );
                    ensure!(
                        length <= batch_bases,
                        "read of {length} bases in {} exceeds the read-store batch budget ({batch_bases} bases); increase the batch base budget",
                        path.display()
                    );
                    if !batch.is_empty()
                        && (batch_size > batch_bases - length || batch.len() >= MAX_BATCH_READS)
                    {
                        flush_batch(
                            &mut batch,
                            config,
                            sketch_fn,
                            &mut raw_writer,
                            &mut sketch_writer,
                            &mut offsets,
                            &mut raw_position,
                            &mut stats,
                            &mut quality_writer,
                            &mut quality_offsets,
                            &mut quality_position,
                            &mut read_lengths,
                        )?;
                        batch_size = 0;
                    }
                    let name = String::from_utf8_lossy(record.id())
                        .split_whitespace()
                        .next()
                        .unwrap_or("read")
                        .to_owned();
                    ensure!(
                        name.len() <= MAX_NAME_BYTES,
                        "FASTX record ID exceeds {MAX_NAME_BYTES} bytes"
                    );
                    let sequence = sequence.into_owned();
                    batch_size += length;
                    let qualities = record.qual().map(|q| q.to_vec());
                    batch.push((name, sequence, qualities));
                    // Empty records do not increase the base counter, so the
                    // independent read-count cap also bounds that edge case.
                    if batch.len() >= MAX_BATCH_READS || batch_size >= batch_bases {
                        flush_batch(
                            &mut batch,
                            config,
                            sketch_fn,
                            &mut raw_writer,
                            &mut sketch_writer,
                            &mut offsets,
                            &mut raw_position,
                            &mut stats,
                            &mut quality_writer,
                            &mut quality_offsets,
                            &mut quality_position,
                            &mut read_lengths,
                        )?;
                        batch_size = 0;
                    }
                }
            }
            if !batch.is_empty() {
                flush_batch(
                    &mut batch,
                    config,
                    sketch_fn,
                    &mut raw_writer,
                    &mut sketch_writer,
                    &mut offsets,
                    &mut raw_position,
                    &mut stats,
                    &mut quality_writer,
                    &mut quality_offsets,
                    &mut quality_position,
                    &mut read_lengths,
                )?;
            }
            ensure!(stats.reads > 0, "no reads passed --min-read-length");
            offsets.push(raw_position);
            offsets.shrink_to_fit();
            quality_offsets.push(quality_position);
            quality_offsets.shrink_to_fit();
            read_lengths.shrink_to_fit();
            stats.read_n50 = length_n50(&read_lengths);
            quality_writer.flush()?;
            raw_writer.flush()?;
            sketch_writer.flush()?;
        }
        let (raw, raw_path) = raw.into_parts();
        let (sketch_file, sketch_path) = sketches.into_parts();
        drop(sketch_file);
        let (quality, quality_path) = quality.into_parts();
        let store = Self {
            raw,
            raw_path: StorePath::temporary(raw_path),
            sketch_path: StorePath::temporary(sketch_path),
            quality,
            quality_path: StorePath::temporary(quality_path),
            quality_offsets,
            read_lengths,
            offsets,
            max_read_length: stats.max_read_length,
            sketch_fn,
            native_profile: native_profile && !config.is_simd_profile(),
            minimizer_profile: if config.is_murmur3() {
                // Profile 8 is the former assembly/raw-offset convention.
                // Keep it readable, but never reinterpret its saved offsets.
                if native_profile { 9 } else { 7 }
            } else if config.is_nt_hash_universal() {
                if native_profile { 6 } else { 5 }
            } else if config.window_size.is_some() {
                if native_profile { 4 } else { 3 }
            } else {
                u64::from(native_profile)
            },
            selector_config: config.is_segmented_profile().then_some(config),
            excluded_minimizers: HashSet::new(),
            partition_cache: None,
        };
        log::debug!(
            "Streamed {} reads / {} bases to disk; raw index {} bytes, {} minimizers",
            stats.reads,
            stats.bases,
            store.resident_index_bytes(),
            stats.sketch_minimizers
        );
        Ok((store, stats))
    }

    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }
    /// Native-compatible assembly HPC sketches report compressed run indices.
    /// Generic, ntHash, windowed, and historical profile-8 sketches retain raw
    /// positions, including after HPC extraction.
    /// This only describes coordinates, not ownership.
    pub fn uses_native_positions(&self) -> bool {
        self.native_profile
    }

    pub fn uses_windowed_minimizers(&self) -> bool {
        matches!(self.minimizer_profile, 3 | 4)
    }

    /// Modern density profiles with explicit, persisted hash configuration.
    pub fn uses_universal_minimizers(&self) -> bool {
        matches!(self.minimizer_profile, 5..=9)
    }

    /// Window and ntHash selectors with SIMD hashing.
    pub fn uses_simd_minimizers(&self) -> bool {
        matches!(self.minimizer_profile, 3..=6)
    }

    pub fn uses_murmur3_minimizers(&self) -> bool {
        matches!(self.minimizer_profile, 7 | 8 | 9)
    }

    /// Packed canonical tokens with explicit segmented DNA boundaries.
    pub fn uses_segmented_minimizers(&self) -> bool {
        matches!(self.minimizer_profile, 3..=9)
    }

    /// Require an exact selector match before reusing persisted graph sketches.
    pub fn validate_selector(&self, config: SketchConfig) -> Result<()> {
        config.validate()?;
        ensure!(
            self.minimizer_profile != 8,
            "retained Murmur3 assembly uses obsolete raw HPC offsets; rebuild source sketches for native-compatible reconstruction"
        );
        if self.uses_segmented_minimizers() {
            let stored = self
                .selector_config
                .context("segmented snapshot lacks selector parameters")?;
            ensure!(
                config.profile_id() == stored.profile_id()
                    && config.window_size == stored.window_size
                    && config.k == stored.k
                    && config.homopolymer_compression == stored.homopolymer_compression
                    && (!stored.is_universal() || config.density == stored.density),
                "retained minimizer selector differs from requested scheme/hash/k/density/window/HPC"
            );
        } else {
            ensure!(
                !config.is_segmented_profile(),
                "legacy density sketches cannot be reused by a segmented selector profile"
            );
        }
        Ok(())
    }

    /// Re-extract at another density with this store's original minimizer
    /// alphabet and coordinate profile (including the native Murmur42 profile).
    pub fn resketch(&self, sequence: &[u8], read_id: usize, config: SketchConfig) -> SketchRead {
        assert_eq!(
            config.window_size.is_some(),
            self.uses_windowed_minimizers(),
            "cannot mix windowed and density minimizer profiles"
        );
        assert_eq!(
            config.is_universal(),
            self.uses_universal_minimizers(),
            "cannot mix universal and legacy minimizer profiles"
        );
        if let Some(stored) = self.selector_config {
            assert!(
                config.profile_id() == stored.profile_id()
                    && config.k == stored.k
                    && config.homopolymer_compression == stored.homopolymer_compression,
                "re-extraction must preserve selector hash, k and homopolymer compression"
            );
        }
        let mut read = (self.sketch_fn)(sequence, read_id, config);
        self.apply_excluded_minimizers(&mut read);
        read
    }
    /// Apply native ReadSelection's repetitive-token set as a logical view.
    /// Raw DNA, qualities, packed source indexes and original sketch files are
    /// never rewritten. Coordinates of retained anchors remain unchanged.
    pub fn set_excluded_minimizers(&mut self, tokens: &[u64]) -> Result<()> {
        ensure!(
            (self.native_profile || self.uses_segmented_minimizers()),
            "excluded source minimizers require the native token profile"
        );
        ensure!(
            self.uses_segmented_minimizers()
                || tokens.iter().all(|&token| u32::try_from(token).is_ok()),
            "excluded source minimizer exceeds the native u32 token alphabet"
        );
        self.excluded_minimizers = tokens.iter().copied().collect();
        Ok(())
    }
    /// Sorted metadata for reproducible snapshots and run provenance.
    pub fn excluded_minimizers(&self) -> Vec<u64> {
        let mut values: Vec<_> = self.excluded_minimizers.iter().copied().collect();
        values.sort_unstable();
        values
    }
    fn apply_excluded_minimizers(&self, read: &mut SketchRead) {
        if self.excluded_minimizers.is_empty() {
            return;
        }
        for segment in &mut read.segments {
            segment.retain(|anchor| !self.excluded_minimizers.contains(&anchor.token));
        }
        read.segments.retain(|segment| !segment.is_empty());
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Check saved intake statistics against retained index metadata without
    /// reparsing FASTX, unpacking DNA, or modifying any source file. Original
    /// sketch parameters must still come from the saved AssemblyConfig.
    pub fn validate_native_input_stats(&self, stats: &InputStats) -> Result<()> {
        ensure!(
            self.native_profile || matches!(self.minimizer_profile, 4 | 6 | 8),
            "retained replay requires an assembly minimizer profile"
        );
        ensure!(
            !self.is_empty() && self.len() == stats.reads,
            "retained read count differs from saved input statistics"
        );
        let bases = self.read_lengths.iter().try_fold(0u64, |total, &length| {
            total
                .checked_add(u64::from(length))
                .context("retained source length sum overflow")
        })?;
        ensure!(
            bases == stats.bases,
            "retained source bases differ from saved input statistics"
        );
        ensure!(
            self.max_read_length == stats.max_read_length
                && self.read_lengths.iter().copied().max().map(|n| n as usize)
                    == Some(stats.max_read_length),
            "retained maximum read length differs from saved input statistics"
        );
        ensure!(
            self.read_n50() == stats.read_n50,
            "retained native read N50 differs from saved input statistics"
        );
        ensure!(
            stats.quality_bases <= stats.bases,
            "saved quality-base count exceeds retained source bases"
        );
        Ok(())
    }
    pub fn resident_index_bytes(&self) -> usize {
        (self.offsets.capacity() + self.quality_offsets.capacity()) * size_of::<u64>()
            + self.read_lengths.capacity() * size_of::<u32>()
    }
    pub fn packed_path(&self) -> &Path {
        self.raw_path.as_ref()
    }
    pub fn sketch_path(&self) -> &Path {
        self.sketch_path.as_ref()
    }

    /// Retain the existing packed files without copying them. A compact index
    /// permits read-only diagnostic reopening after this process exits/fails.
    pub fn persist_snapshot(&mut self, directory: &Path) -> Result<ReadStoreSnapshot> {
        fs::create_dir_all(directory)?;
        let index_path = directory.join("read-store.index.bin");
        let mut temporary = tempfile::NamedTempFile::new_in(directory)?;
        {
            let mut out = BufWriter::new(temporary.as_file_mut());
            out.write_all(INDEX_MAGIC)?;
            out.write_all(&self.minimizer_profile.to_le_bytes())?;
            out.write_all(&(self.len() as u64).to_le_bytes())?;
            out.write_all(&(self.max_read_length as u64).to_le_bytes())?;
            for &offset in &self.offsets {
                out.write_all(&offset.to_le_bytes())?;
            }
            for &offset in &self.quality_offsets {
                out.write_all(&offset.to_le_bytes())?;
            }
            for &length in &self.read_lengths {
                out.write_all(&length.to_le_bytes())?;
            }
            out.flush()?;
        }
        temporary.persist(&index_path)?;
        self.raw_path.keep()?;
        self.quality_path.keep()?;
        self.sketch_path.keep()?;
        Ok(ReadStoreSnapshot {
            raw_path: fs::canonicalize(self.packed_path())?,
            quality_path: fs::canonicalize(self.quality_path())?,
            sketch_path: fs::canonicalize(self.sketch_path())?,
            index_path: fs::canonicalize(index_path)?,
            excluded_minimizers: self.excluded_minimizers(),
            sketch_config: self.selector_config,
        })
    }

    /// Open an explicitly retained store. Dropping the reopened handle leaves
    /// its files intact. Bounds/magic/sentinel checks precede indexed access.
    pub fn reopen_snapshot(snapshot: &ReadStoreSnapshot) -> Result<Self> {
        let mut input = BufReader::new(File::open(&snapshot.index_path)?);
        let mut magic = [0; 8];
        input.read_exact(&mut magic)?;
        ensure!(&magic == INDEX_MAGIC, "invalid persisted read-store index");
        let profile = read_u64(&mut input)?;
        ensure!(
            matches!(profile, 0 | 1 | 3 | 4 | 5 | 6 | 7 | 8 | 9),
            "unknown or obsolete persisted minimizer coordinate profile; rebuild source sketches"
        );
        if matches!(profile, 3..=9) {
            let config = snapshot
                .sketch_config
                .context("segmented snapshot requires its exact selector configuration")?;
            config.validate()?;
            ensure!(
                match profile {
                    3 | 4 => config.window_size.is_some(),
                    5 | 6 => config.is_nt_hash_universal(),
                    7 | 8 | 9 => config.is_murmur3(),
                    _ => unreachable!(),
                },
                "persisted segmented profile disagrees with its selector scheme/hash parameters"
            );
        } else {
            ensure!(
                snapshot.sketch_config.is_none(),
                "legacy snapshot cannot declare segmented selector parameters"
            );
        }
        let count = usize::try_from(read_u64(&mut input)?)?;
        let max_read_length = usize::try_from(read_u64(&mut input)?)?;
        let expected = count
            .checked_mul(20)
            .and_then(|n| n.checked_add(48))
            .context("persisted index length overflow")?;
        ensure!(
            input.get_ref().metadata()?.len() == expected as u64,
            "persisted read-store index length mismatch"
        );
        let offsets = (0..=count)
            .map(|_| read_u64(&mut input))
            .collect::<Result<Vec<_>>>()?;
        let quality_offsets = (0..=count)
            .map(|_| read_u64(&mut input))
            .collect::<Result<Vec<_>>>()?;
        let read_lengths = (0..count)
            .map(|_| read_u32(&mut input))
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            read_lengths.iter().all(|&n| n as usize <= max_read_length),
            "persisted read length exceeds index bound"
        );
        let raw = File::open(&snapshot.raw_path)?;
        let quality = File::open(&snapshot.quality_path)?;
        for (path, expected_magic) in [
            (&snapshot.raw_path, RAW_MAGIC),
            (&snapshot.quality_path, QUALITY_MAGIC),
            (&snapshot.sketch_path, SKETCH_MAGIC),
        ] {
            let mut file = File::open(path)?;
            file.read_exact(&mut magic)?;
            ensure!(
                &magic == expected_magic,
                "invalid persisted source-file header: {}",
                path.display()
            );
        }
        for (index, size) in [
            (&offsets, raw.metadata()?.len()),
            (&quality_offsets, quality.metadata()?.len()),
        ] {
            ensure!(
                index.first() == Some(&8)
                    && index.last() == Some(&size)
                    && index.windows(2).all(|w| w[0] <= w[1]),
                "persisted source offsets are invalid"
            );
        }
        let mut store = Self {
            raw,
            raw_path: StorePath::persistent(snapshot.raw_path.clone()),
            sketch_path: StorePath::persistent(snapshot.sketch_path.clone()),
            quality,
            quality_path: StorePath::persistent(snapshot.quality_path.clone()),
            quality_offsets,
            read_lengths,
            offsets,
            max_read_length,
            native_profile: matches!(profile, 1 | 9),
            minimizer_profile: profile,
            selector_config: snapshot.sketch_config,
            sketch_fn: match profile {
                1 | 9 => sketch_metamdbg_native_positions,
                4 | 6 | 8 => sketch_metamdbg,
                _ => sketch,
            },
            excluded_minimizers: HashSet::new(),
            partition_cache: None,
        };
        if !snapshot.excluded_minimizers.is_empty() {
            store.set_excluded_minimizers(&snapshot.excluded_minimizers)?;
        }
        Ok(store)
    }

    /// Original admitted record lengths in source order, without decoding DNA.
    pub fn read_lengths(&self) -> &[u32] {
        &self.read_lengths
    }
    pub fn read_n50(&self) -> usize {
        length_n50(&self.read_lengths)
    }
    pub fn quality_path(&self) -> &Path {
        self.quality_path.as_ref()
    }
    pub fn read_length(&self, id: usize) -> Result<usize> {
        self.read_lengths
            .get(id)
            .copied()
            .map(|n| n as usize)
            .context("source read ID outside stored lengths")
    }
    pub fn get_with_quality(&self, id: usize) -> Result<(String, Vec<u8>, Option<Vec<u8>>)> {
        let (name, sequence) = self.get(id)?;
        Ok((name, sequence, self.qualities(id)?))
    }
    /// Losslessly recover optional original Phred+33 quality bytes. Each source
    /// record has its own zlib stream; no cohort-sized decoded quality buffer.
    pub fn qualities(&self, id: usize) -> Result<Option<Vec<u8>>> {
        ensure!(id < self.len(), "source quality ID outside store");
        let begin = self.quality_offsets[id];
        let size = usize::try_from(self.quality_offsets[id + 1] - begin)?;
        ensure!(size > 0, "empty quality sidecar record");
        let mut record = vec![0; size];
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.quality.read_exact_at(&mut record, begin)?;
        }
        #[cfg(not(unix))]
        {
            use std::io::{Seek, SeekFrom};
            let mut file = File::open(&self.quality_path)?;
            file.seek(SeekFrom::Start(begin))?;
            file.read_exact(&mut record)?;
        }
        match record[0] {
            0 => {
                ensure!(size == 1, "FASTA quality record has trailing payload");
                Ok(None)
            }
            1 => {
                let mut decoder = ZlibDecoder::new(&record[1..]);
                let mut quality = Vec::new();
                decoder
                    .by_ref()
                    .take(self.read_lengths[id] as u64 + 1)
                    .read_to_end(&mut quality)?;
                ensure!(
                    quality.len() == self.read_lengths[id] as usize,
                    "stored quality length mismatch"
                );
                let mut extra = [0];
                ensure!(decoder.read(&mut extra)? == 0, "extra quality payload");
                Ok(Some(quality))
            }
            _ => anyhow::bail!("invalid quality sidecar encoding"),
        }
    }

    /// Read a name and length without allocating or decoding the nucleotide
    /// sequence, for PAF checks and progress accounting.
    pub fn metadata(&self, id: usize) -> Result<(String, usize)> {
        ensure!(
            id < self.len(),
            "source read ID {id} is outside {} reads",
            self.len()
        );
        if let Some(cached) = self.cached_partition_read(id)? {
            let record = &cached.raw;
            ensure!(
                record.len() >= RAW_HEADER_BYTES,
                "truncated cached read metadata"
            );
            let name_length = u32::from_le_bytes(record[..4].try_into().unwrap()) as usize;
            let length = u32::from_le_bytes(record[4..8].try_into().unwrap()) as usize;
            ensure!(
                name_length <= MAX_NAME_BYTES
                    && length <= self.max_read_length
                    && RAW_HEADER_BYTES
                        .checked_add(name_length)
                        .is_some_and(|end| end <= record.len()),
                "invalid cached source read metadata"
            );
            let name = String::from_utf8(
                record[RAW_HEADER_BYTES..RAW_HEADER_BYTES + name_length].to_vec(),
            )
            .context("invalid UTF-8 in stored source read name")?;
            return Ok((name, length));
        }
        let offset = self.offsets[id];
        let record_length = self.offsets[id + 1] - offset;
        let mut header = [0u8; RAW_HEADER_BYTES];
        self.read_exact_at(&mut header, offset)
            .with_context(|| format!("read packed source read {id} metadata"))?;
        let name_length = u32::from_le_bytes(header[0..4].try_into().unwrap()) as usize;
        let length = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
        ensure!(
            name_length <= MAX_NAME_BYTES
                && length <= self.max_read_length
                && (RAW_HEADER_BYTES + name_length) as u64 <= record_length,
            "invalid packed source read {id} metadata"
        );
        let mut name = vec![0u8; name_length];
        self.read_exact_at(&mut name, offset + RAW_HEADER_BYTES as u64)?;
        Ok((
            String::from_utf8(name).context("invalid stored source read name")?,
            length,
        ))
    }

    /// Concurrent reads use pread on Unix; other platforms independently open
    /// the file, avoiding `try_clone`'s potentially shared seek cursor.
    pub fn get(&self, id: usize) -> Result<(String, Vec<u8>)> {
        if let Some(cached) = self.cached_partition_read(id)? {
            return self.decode_raw_record(id, &cached.raw);
        }
        self.decode_raw_record(id, &self.read_raw_record(id)?)
    }

    fn cached_partition_read(&self, id: usize) -> Result<Option<&CachedPartitionRead>> {
        ensure!(
            id < self.len(),
            "source read ID {id} is outside {} reads",
            self.len()
        );
        self.partition_cache
            .as_ref()
            .map(|cache| {
                cache.get(&id).with_context(|| {
                    format!("source read {id} is outside the active read partition")
                })
            })
            .transpose()
    }

    fn read_raw_record(&self, id: usize) -> Result<Box<[u8]>> {
        ensure!(
            id < self.len(),
            "source read ID {id} is outside {} reads",
            self.len()
        );
        let offset = self.offsets[id];
        let length = usize::try_from(self.offsets[id + 1] - offset)
            .context("packed read record exceeds addressable memory")?;
        ensure!(
            length >= RAW_HEADER_BYTES,
            "truncated packed source read {id} header"
        );
        let mut record = vec![0; length];
        self.read_exact_at(&mut record, offset)
            .with_context(|| format!("read packed source read {id}"))?;
        Ok(record.into_boxed_slice())
    }

    fn decode_raw_record(&self, id: usize, record: &[u8]) -> Result<(String, Vec<u8>)> {
        ensure!(
            record.len() >= RAW_HEADER_BYTES,
            "truncated packed source read {id} header"
        );
        let header = &record[..RAW_HEADER_BYTES];
        let record_length = record.len();
        let name_length = u32::from_le_bytes(header[0..4].try_into().unwrap()) as usize;
        let length = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
        let n_count = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
        let n_encoding = u32::from_le_bytes(header[12..16].try_into().unwrap());
        ensure!(
            length <= self.max_read_length && n_count <= length && name_length <= MAX_NAME_BYTES,
            "invalid packed source read {id} metadata"
        );
        let packed_length = length.div_ceil(4);
        let n_length = match n_encoding {
            0 => {
                ensure!(n_count == 0, "invalid absent N mask in read {id}");
                0
            }
            1 => n_count
                .checked_mul(4)
                .context("N-position payload overflow")?,
            2 => length.div_ceil(8),
            _ => anyhow::bail!("invalid N encoding {n_encoding} in source read {id}"),
        };
        let payload_length = name_length
            .checked_add(packed_length)
            .and_then(|n| n.checked_add(n_length))
            .context("packed read payload overflow")?;
        ensure!(
            RAW_HEADER_BYTES.checked_add(payload_length) == Some(record_length),
            "packed source read {id} record size does not match its index"
        );
        let payload = &record[RAW_HEADER_BYTES..];
        let name = String::from_utf8(payload[..name_length].to_vec())
            .context("invalid UTF-8 in stored source read name")?;
        let packed = &payload[name_length..name_length + packed_length];
        let mut sequence: Vec<u8> = (0..length)
            .map(|i| b"ACGT"[((packed[i / 4] >> (2 * (i % 4))) & 3) as usize])
            .collect();
        let n_data = &payload[name_length + packed_length..];
        match n_encoding {
            1 => {
                let mut previous = None;
                for chunk in n_data.as_chunks::<4>().0 {
                    let position = u32::from_le_bytes(*chunk) as usize;
                    ensure!(
                        position < length && previous.is_none_or(|p| p < position),
                        "invalid or unordered N position in source read {id}"
                    );
                    sequence[position] = b'N';
                    previous = Some(position);
                }
            }
            2 => {
                let mut observed = 0;
                for (i, base) in sequence.iter_mut().enumerate() {
                    if n_data[i / 8] & (1 << (i % 8)) != 0 {
                        *base = b'N';
                        observed += 1;
                    }
                }
                ensure!(
                    observed == n_count,
                    "N mask count does not match source read {id}"
                );
            }
            _ => {}
        }
        Ok((name, sequence))
    }

    /// Replay sketches without retaining the full sketch collection. The byte
    /// budget covers decoded anchor arrays plus record/segment bookkeeping.
    /// A single sketch larger than the budget is rejected with an explicit
    /// error, so a caller can choose an appropriate larger replay batch.
    pub fn for_each_sketch_batch(
        &self,
        batch_bytes: usize,
        mut callback: impl FnMut(&[SketchRead]) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            batch_bytes > 0,
            "sketch replay batch budget must be positive"
        );
        let file = File::open(&self.sketch_path).context("open stored minimizer sketches")?;
        let mut reader = BufReader::new(file);
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        ensure!(&magic == SKETCH_MAGIC, "invalid stored sketch file header");
        let mut batch = Vec::new();
        let mut used = 0usize;
        for expected_id in 0..self.len() {
            let read_id = usize::try_from(read_u64(&mut reader)?)?;
            ensure!(
                read_id == expected_id,
                "stored sketch source ID {read_id} differs from expected ID {expected_id}"
            );
            let segment_count = read_u32(&mut reader)? as usize;
            ensure!(
                segment_count <= self.max_read_length,
                "stored sketch segment count exceeds source read length bound"
            );
            let mut bytes = segment_count
                .checked_mul(size_of::<Vec<Minimizer>>())
                .and_then(|n| n.checked_add(size_of::<SketchRead>()))
                .context("stored sketch segment bookkeeping overflow")?;
            ensure!(
                bytes <= batch_bytes,
                "source read {read_id} sketch bookkeeping requires {bytes} bytes, exceeding replay batch budget {batch_bytes}"
            );
            if !batch.is_empty() && (used > batch_bytes - bytes || batch.len() >= MAX_BATCH_READS) {
                callback(&batch)?;
                batch.clear();
                used = 0;
            }
            let mut segments = Vec::with_capacity(segment_count);
            for _ in 0..segment_count {
                let count = read_u32(&mut reader)? as usize;
                ensure!(
                    count <= self.max_read_length,
                    "stored sketch anchor count exceeds source read length bound"
                );
                bytes = bytes
                    .checked_add(
                        count
                            .checked_mul(size_of::<Minimizer>())
                            .context("stored sketch byte count overflow")?,
                    )
                    .context("stored sketch byte count overflow")?;
                ensure!(
                    bytes <= batch_bytes,
                    "source read {read_id} sketch requires {bytes} bytes, exceeding sketch replay batch budget {batch_bytes}; increase replay batch budget"
                );
                // Flush already decoded records before the next anchor array
                // would make the combined decoded working set exceed budget.
                if !batch.is_empty() && used > batch_bytes - bytes {
                    callback(&batch)?;
                    batch.clear();
                    used = 0;
                }
                let mut anchors = Vec::with_capacity(count);
                let mut previous_start = 0u32;
                for _ in 0..count {
                    let token = read_u64(&mut reader)?;
                    let delta = read_u32(&mut reader)?;
                    let span = read_u32(&mut reader)?;
                    let start = previous_start
                        .checked_add(delta)
                        .context("stored anchor start overflows")?;
                    let end = start
                        .checked_add(span)
                        .context("stored anchor end overflows")?;
                    ensure!(
                        start < end && end as usize <= self.max_read_length,
                        "invalid stored anchor coordinates in source read {read_id}"
                    );
                    anchors.push(Minimizer { token, start, end });
                    previous_start = start;
                }
                segments.push(anchors);
            }
            used += bytes;
            let mut read = SketchRead { read_id, segments };
            self.apply_excluded_minimizers(&mut read);
            batch.push(read);
        }
        if !batch.is_empty() {
            callback(&batch)?;
        }
        let mut extra = [0u8; 1];
        ensure!(
            reader.read(&mut extra)? == 0,
            "stored sketch file has extra trailing records"
        );
        Ok(())
    }

    #[cfg(unix)]
    fn read_exact_at(&self, destination: &mut [u8], offset: u64) -> std::io::Result<()> {
        use std::os::unix::fs::FileExt;
        self.raw.read_exact_at(destination, offset)
    }

    #[cfg(not(unix))]
    fn read_exact_at(&self, destination: &mut [u8], offset: u64) -> std::io::Result<()> {
        use std::io::{Seek, SeekFrom};
        let mut file = File::open(&self.raw_path)?;
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(destination)
    }
}

fn prepare_read(
    sequence: &[u8],
    quality: Option<&[u8]>,
    id: usize,
    config: SketchConfig,
    sketch_fn: SketchFunction,
) -> Result<PreparedRead> {
    if let Some(quality) = quality {
        ensure!(
            quality.len() == sequence.len(),
            "FASTQ sequence/quality length mismatch"
        );
        ensure!(
            quality.iter().all(|q| (33..=126).contains(q)),
            "FASTQ qualities must use printable Phred+33 bytes"
        );
    }
    let mut packed = vec![0u8; sequence.len().div_ceil(4)];
    let n_count = sequence.iter().filter(|&&b| b == b'N').count();
    let n_encoding = if n_count == 0 {
        0
    } else if n_count * 4 <= sequence.len().div_ceil(8) {
        1
    } else {
        2
    };
    let mut n_data = if n_encoding == 2 {
        vec![0u8; sequence.len().div_ceil(8)]
    } else {
        Vec::with_capacity(n_count * 4)
    };
    for (i, &base) in sequence.iter().enumerate() {
        let code = match base {
            b'A' => 0,
            b'C' => 1,
            b'G' => 2,
            b'T' => 3,
            _ => 0,
        };
        packed[i / 4] |= code << (2 * (i % 4));
        if base == b'N' {
            if n_encoding == 1 {
                n_data.extend_from_slice(&(i as u32).to_le_bytes());
            } else {
                n_data[i / 8] |= 1 << (i % 8);
            }
        }
    }
    let mut quality_record = vec![u8::from(quality.is_some())];
    if let Some(quality) = quality {
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
        encoder.write_all(quality)?;
        quality_record.extend(encoder.finish()?);
    }
    Ok(PreparedRead {
        packed,
        n_data,
        n_count: n_count as u32,
        n_encoding,
        sketch: sketch_fn(sequence, id, config),
        quality_record,
    })
}

#[allow(clippy::too_many_arguments)]
fn flush_batch(
    batch: &mut Vec<PendingRead>,
    config: SketchConfig,
    sketch_fn: SketchFunction,
    raw: &mut impl Write,
    sketches: &mut impl Write,
    offsets: &mut Vec<u64>,
    raw_position: &mut u64,
    stats: &mut InputStats,
    quality: &mut impl Write,
    quality_offsets: &mut Vec<u64>,
    quality_position: &mut u64,
    read_lengths: &mut Vec<u32>,
) -> Result<()> {
    let first_id = offsets.len();
    let prepared: Vec<PreparedRead> = batch
        .par_iter()
        .enumerate()
        .map(|(i, (_, sequence, quality))| {
            let sequence: Vec<u8> = sequence
                .iter()
                .map(|b| match b.to_ascii_uppercase() {
                    b'A' => b'A',
                    b'C' => b'C',
                    b'G' => b'G',
                    b'T' | b'U' => b'T',
                    _ => b'N',
                })
                .collect();
            prepare_read(
                &sequence,
                quality.as_deref(),
                first_id + i,
                config,
                sketch_fn,
            )
        })
        .collect::<Result<_>>()?;
    for ((name, sequence, qualities), prepared) in batch.drain(..).zip(prepared) {
        quality_offsets.push(*quality_position);
        quality.write_all(&prepared.quality_record)?;
        *quality_position = quality_position
            .checked_add(prepared.quality_record.len() as u64)
            .context("quality file position overflow")?;
        read_lengths.push(sequence.len() as u32);
        if qualities.is_some() {
            stats.quality_bases += sequence.len() as u64;
        }
        offsets.push(*raw_position);
        raw.write_all(&(name.len() as u32).to_le_bytes())?;
        raw.write_all(&(sequence.len() as u32).to_le_bytes())?;
        raw.write_all(&prepared.n_count.to_le_bytes())?;
        raw.write_all(&prepared.n_encoding.to_le_bytes())?;
        raw.write_all(name.as_bytes())?;
        raw.write_all(&prepared.packed)?;
        raw.write_all(&prepared.n_data)?;
        *raw_position = raw_position
            .checked_add(
                (RAW_HEADER_BYTES + name.len() + prepared.packed.len() + prepared.n_data.len())
                    as u64,
            )
            .context("read store file position overflow")?;
        write_sketch(sketches, &prepared.sketch)?;
        stats.reads += 1;
        stats.bases = stats
            .bases
            .checked_add(sequence.len() as u64)
            .context("source base count overflow")?;
        stats.sketch_minimizers += prepared.sketch.segments.iter().map(Vec::len).sum::<usize>();
        stats.max_read_length = stats.max_read_length.max(sequence.len());
    }
    Ok(())
}

fn write_sketch(writer: &mut impl Write, sketch: &SketchRead) -> Result<()> {
    writer.write_all(&(sketch.read_id as u64).to_le_bytes())?;
    writer.write_all(&u32::try_from(sketch.segments.len())?.to_le_bytes())?;
    for segment in &sketch.segments {
        writer.write_all(&u32::try_from(segment.len())?.to_le_bytes())?;
        let mut previous_start = 0;
        for anchor in segment {
            let delta = anchor
                .start
                .checked_sub(previous_start)
                .context("source sketch anchors are not ordered")?;
            let span = anchor
                .end
                .checked_sub(anchor.start)
                .context("source sketch anchor end precedes its start")?;
            ensure!(span > 0, "source sketch anchor is empty");
            writer.write_all(&anchor.token.to_le_bytes())?;
            writer.write_all(&delta.to_le_bytes())?;
            writer.write_all(&span.to_le_bytes())?;
            previous_start = anchor.start;
        }
    }
    Ok(())
}

/// The pinned native helper selects the preceding descending cumulative value
/// strictly below floor(total/2), rather than the conventional crossing value.
fn length_n50(lengths: &[u32]) -> usize {
    let mut lengths = lengths.to_vec();
    lengths.par_sort_unstable_by(|a, b| b.cmp(a));
    let mut cumulative = Vec::with_capacity(lengths.len());
    let mut total = 0u64;
    for &length in &lengths {
        total += length as u64;
        cumulative.push(total);
    }
    let fallback = lengths.first().copied().unwrap_or(0) as usize;
    let half = total / 2;
    for (&length, &sum) in lengths.iter().zip(&cumulative).rev() {
        if sum < half {
            return length as usize;
        }
    }
    fallback
}

fn read_u32(reader: &mut impl Read) -> Result<u32> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}
fn read_u64(reader: &mut impl Read) -> Result<u64> {
    let mut bytes = [0; 8];
    reader.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

#[cfg(test)]
mod tests {
    #[test]
    fn assembly_store_preserves_native_hpc_coordinates_across_snapshot_replay() {
        use std::io::{Seek, SeekFrom, Write};
        use super::ReadStore;
        use crate::minimizer::{DensitySelector, SketchConfig};

        let directory = tempfile::tempdir().unwrap();
        let mut seed = 4507u64;
        let sequence: Vec<_> = (0..7000)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                b"ACGT"[(seed >> 24) as usize & 3]
            })
            .flat_map(|base| [base, base])
            .collect();
        let input = directory.path().join("reads.fa");
        std::fs::write(&input, [b">read\n".as_slice(), &sequence, b"\n"].concat()).unwrap();
        let cfg = SketchConfig {
            k: 15,
            density: 0.025,
            homopolymer_compression: true,
            window_size: None,
            density_selector: DensitySelector::Murmur3,
        };
        let records = |store: &ReadStore| {
            let mut rows = Vec::new();
            store
                .for_each_sketch_batch(1 << 20, |batch| {
                    rows.extend(
                        batch
                            .iter()
                            .flat_map(|r| r.segments.iter().flatten())
                            .map(|m| (m.start, m.end, m.token)),
                    );
                    Ok(())
                })
                .unwrap();
            rows
        };
        let (mut assembly, stats) =
            ReadStore::create_metamdbg(&[&input], 0, cfg, directory.path(), 1 << 20).unwrap();
        let (legacy, _) = ReadStore::create_metamdbg(
            &[&input],
            0,
            SketchConfig {
                density_selector: DensitySelector::NativeMurmur,
                ..cfg
            },
            directory.path(),
            1 << 20,
        )
        .unwrap();
        let expected = records(&legacy);
        assert!(!expected.is_empty());
        assert!(assembly.uses_native_positions());
        assert_eq!(records(&assembly), expected);
        let snapshot = assembly.persist_snapshot(directory.path()).unwrap();
        drop(assembly);
        let reopened = ReadStore::reopen_snapshot(&snapshot).unwrap();
        reopened.validate_selector(cfg).unwrap();
        reopened.validate_native_input_stats(&stats).unwrap();
        assert!(reopened.uses_native_positions());
        assert_eq!(records(&reopened), expected);
        let fresh = reopened.resketch(&sequence, 0, cfg);
        assert_eq!(
            fresh
                .segments
                .iter()
                .flatten()
                .map(|m| (m.start, m.end, m.token))
                .collect::<Vec<_>>(),
            expected
        );

        // The old raw-offset assembly profile remains inspectable, but cannot
        // silently enter a new native-coordinate assembly replay.
        drop(reopened);
        let mut index = std::fs::OpenOptions::new()
            .write(true)
            .open(&snapshot.index_path)
            .unwrap();
        index.seek(SeekFrom::Start(8)).unwrap();
        index.write_all(&8u64.to_le_bytes()).unwrap();
        drop(index);
        let obsolete = ReadStore::reopen_snapshot(&snapshot).unwrap();
        assert!(!obsolete.uses_native_positions());
        assert!(
            obsolete
                .validate_selector(cfg)
                .unwrap_err()
                .to_string()
                .contains("raw HPC offsets")
        );
    }
}
