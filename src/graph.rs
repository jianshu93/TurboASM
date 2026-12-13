//! Bidirected minimizer de Bruijn graph with two oriented handles per k-min-mer.
//! Stable, sorted node IDs and immutable topology make cleaning reproducible.
use crate::minimizer::SketchRead;

use crate::store::{GraphSketchSource, TokenRead};
use anyhow::Context;
use anyhow::{Result, ensure};
use petgraph::{
    Directed, Direction,
    graph::{Graph, NodeIndex},
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::{
    fs::{File, OpenOptions},
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
};

#[derive(Clone, Debug)]
pub struct Kminmer {
    pub tokens: Vec<u64>,
    pub abundance: f64,
    pub observed: u32,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AssemblyPath {
    pub handles: Vec<usize>,
    pub tokens: Vec<u64>,
    pub coverage: f64,
    pub circular: bool,
    pub extend_left: bool,
    pub extend_right: bool,
}
#[derive(Clone, Debug, Serialize)]
pub struct GraphStats {
    pub k: usize,
    pub nodes: usize,
    pub edges: usize,
    pub retained_nodes: usize,
    pub tips_removed: usize,
    pub bubble_nodes_removed: usize,
    pub paths: usize,
}
pub struct Mdbg {
    pub k: usize,
    pub nodes: Vec<Kminmer>,
    graph: Graph<usize, (), Directed>,
    active: Vec<bool>,
}
impl Mdbg {
    /// Multi-k inheritance needs keys/coverage, not the previous edge topology.
    pub fn release_topology(&mut self) {
        self.graph = Graph::new();
    }
}
pub fn canonical(tokens: &[u64]) -> (Vec<u64>, bool) {
    // Determine orientation through borrowed iterators before allocating. A
    // forward word previously allocated and discarded a complete reverse Vec.
    // Equal (palindromic) words still choose forward, matching the native tie.
    let reversed = tokens.iter().rev().cmp(tokens.iter()).is_lt();
    let word = if reversed {
        tokens.iter().rev().copied().collect()
    } else {
        tokens.to_vec()
    };
    (word, reversed)
}
// Booth's algorithm avoids quadratic comparisons when several seed paths
// recover the same circle with different starting minimizers.
pub(crate) fn least_rotation(tokens: &[u64]) -> Vec<u64> {
    let n = tokens.len();
    if n == 0 {
        return Vec::new();
    }
    let (mut first, mut second, mut offset) = (0, 1, 0);
    while first < n && second < n && offset < n {
        let a = tokens[(first + offset) % n];
        let b = tokens[(second + offset) % n];
        if a == b {
            offset += 1;
            continue;
        }
        if a > b {
            first += offset + 1;
            if first <= second {
                first = second + 1;
            }
        } else {
            second += offset + 1;
            if second <= first {
                second = first + 1;
            }
        }
        offset = 0;
    }
    let start = first.min(second);
    tokens[start..]
        .iter()
        .chain(&tokens[..start])
        .copied()
        .collect()
}
fn path_key(path: &AssemblyPath) -> Vec<u64> {
    if !path.circular {
        return canonical(&path.tokens).0;
    }
    let forward = least_rotation(&path.tokens);
    let reverse: Vec<_> = path.tokens.iter().rev().copied().collect();
    forward.min(least_rotation(&reverse))
}
fn median(mut values: Vec<f64>) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n % 2 == 0 {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    } else {
        values[n / 2]
    }
}

/// Exact previous-pass keys are borrowed, avoiding another copy of their token
/// vectors while a new graph is built.
struct PriorCoverage<'a> {
    k: usize,
    values: HashMap<&'a [u64], f64>,
}
impl<'a> PriorCoverage<'a> {
    fn new(previous: &'a Mdbg) -> Self {
        Self {
            k: previous.k,
            values: previous
                .nodes
                .iter()
                .zip(&previous.active)
                .filter(|(_, active)| **active)
                .map(|(node, _)| (node.tokens.as_slice(), node.abundance))
                .collect(),
        }
    }
    fn value(&self, window: &[u64]) -> Option<f64> {
        if window.iter().rev().cmp(window.iter()).is_lt() {
            let reverse: Vec<_> = window.iter().rev().copied().collect();
            self.values.get(reverse.as_slice()).copied()
        } else {
            self.values.get(window).copied()
        }
    }
    fn allows(&self, key: &[u64]) -> bool {
        key.len() >= self.k
            && key
                .windows(self.k)
                .all(|window| self.value(window).is_some())
    }
    fn abundance(&self, key: &[u64]) -> Option<f64> {
        if key.len() < self.k {
            return None;
        }
        // A long key cannot have stronger inherited support than its weakest
        // constituent context. Averaging a weak allele with a high-depth shared
        // window would inflate the allele and can prevent later denoising.
        let mut minimum: Option<f64> = None;
        for window in key.windows(self.k) {
            let value = self.value(window)?;
            minimum = Some(minimum.map_or(value, |previous| {
                if value.total_cmp(&previous).is_lt() {
                    value
                } else {
                    previous
                }
            }));
        }
        minimum
    }
}

pub(crate) fn token_hash(tokens: impl Iterator<Item = u64>, length: usize) -> u64 {
    tokens.fold(crate::minimizer::hash64(length as u64), |state, token| {
        crate::minimizer::hash64(state ^ token)
    })
}

/// Native-width partition records and persistent buffered writers when the
/// process descriptor limit permits. A bounded staged cache handles smaller
/// descriptor budgets without reopening a file for every random record.
pub(crate) struct PartitionFiles {
    paths: Vec<PathBuf>,
    prefix: String,
    token_bytes: usize,
    max_open_files: usize,
    writers: Vec<Option<BufWriter<File>>>,
    opened: VecDeque<usize>,
    staging: Vec<Option<Box<[u8]>>>,
    staged_bytes: Vec<usize>,
    staging_bytes_per_partition: usize,
    file_opens: usize,
    bulk_flushes: usize,
    parallel_group_batches: usize,
    records: u64,
    bytes: u64,
}
impl PartitionFiles {
    const STAGING_BUDGET: usize = 8 * 1024 * 1024;
    const MAX_STAGING_BUFFER: usize = 64 * 1024;
    const FALLBACK_OPEN_FILES: usize = 64;
    const DESCRIPTOR_RESERVE: usize = 32;

    /// Legacy full-width records. Production callers validate partition counts.
    pub(crate) fn new(directory: &Path, prefix: &str, partitions: usize) -> Self {
        // Keep this infallible compatibility constructor lazy. Native-width
        // production paths use the fallible constructor below instead.
        Self::with_policy(
            directory,
            prefix,
            partitions,
            8,
            Self::FALLBACK_OPEN_FILES,
            false,
        )
        .expect("validated legacy partition configuration")
    }

    pub(crate) fn new_with_token_bytes(
        directory: &Path,
        prefix: &str,
        partitions: usize,
        token_bytes: usize,
    ) -> Result<Self> {
        Self::with_open_file_budget(
            directory,
            prefix,
            partitions,
            token_bytes,
            Self::shared_open_file_budget(1),
        )
    }

    /// Split one observed process budget before constructing simultaneous
    /// groups. In particular, prefix and suffix files must not each assume
    /// ownership of every available process descriptor.
    fn shared_open_file_budget(groups: usize) -> usize {
        let budget = Self::available_open_files();
        budget / groups.max(1)
    }

    fn available_open_files() -> usize {
        #[cfg(unix)]
        {
            let mut limit = std::mem::MaybeUninit::<libc::rlimit>::uninit();
            // getrlimit initializes both fields on success and does not retain
            // the pointer. Failure uses the conservative staged fallback.
            if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, limit.as_mut_ptr()) } == 0 {
                let soft = unsafe { limit.assume_init() }.rlim_cur;
                let soft = usize::try_from(soft).unwrap_or(usize::MAX);
                let observed = std::fs::read_dir("/proc/self/fd")
                    .or_else(|_| std::fs::read_dir("/dev/fd"))
                    .map(|entries| entries.count());
                if let Ok(observed) = observed {
                    // The directory iterator's own descriptor is included,
                    // making this estimate slightly conservative.
                    let free = soft.saturating_sub(observed);
                    return free.saturating_sub(Self::DESCRIPTOR_RESERVE.min(free / 2));
                }
                return soft
                    .saturating_sub(Self::DESCRIPTOR_RESERVE)
                    .min(Self::FALLBACK_OPEN_FILES);
            }
        }
        Self::FALLBACK_OPEN_FILES
    }

    fn with_open_file_budget(
        directory: &Path,
        prefix: &str,
        partitions: usize,
        token_bytes: usize,
        open_file_budget: usize,
    ) -> Result<Self> {
        Self::with_policy(
            directory,
            prefix,
            partitions,
            token_bytes,
            open_file_budget,
            true,
        )
    }

    fn with_policy(
        directory: &Path,
        prefix: &str,
        partitions: usize,
        token_bytes: usize,
        open_file_budget: usize,
        eager_open: bool,
    ) -> Result<Self> {
        ensure!(
            (1..=5000).contains(&partitions),
            "partition count must be between 1 and 5000"
        );
        ensure!(
            matches!(token_bytes, 4 | 8),
            "partition token width must be 4 or 8 bytes"
        );
        ensure!(
            open_file_budget > 0,
            "no partition-file descriptors remain after the process reserve"
        );
        let persistent = partitions <= open_file_budget;
        let max_open_files = if persistent {
            partitions
        } else {
            open_file_budget.min(Self::FALLBACK_OPEN_FILES)
        };
        let staging_bytes_per_partition =
            (Self::STAGING_BUDGET / partitions).min(Self::MAX_STAGING_BUFFER) & !(token_bytes - 1);
        let mut result = Self {
            paths: (0..partitions)
                .map(|i| directory.join(format!("{prefix}-{i}.bin")))
                .collect(),
            prefix: prefix.to_owned(),
            token_bytes,
            max_open_files,
            writers: (0..partitions).map(|_| None).collect(),
            opened: VecDeque::new(),
            staging: (0..partitions).map(|_| None).collect(),
            staged_bytes: vec![0; partitions],
            staging_bytes_per_partition,
            file_opens: 0,
            bulk_flushes: 0,
            parallel_group_batches: 0,
            records: 0,
            bytes: 0,
        };
        if persistent && eager_open {
            // Match the native persistent-stream strategy when the explicitly
            // reserved descriptor budget fits every partition. Opening errors
            // unwind this owner and close any already-created streams.
            for partition in 0..partitions {
                result.writer(partition)?;
            }
        }
        Ok(result)
    }

    fn writer(&mut self, partition: usize) -> Result<&mut BufWriter<File>> {
        ensure!(
            partition < self.paths.len(),
            "partition index is out of bounds"
        );
        if self.writers[partition].is_none() {
            if self.opened.len() >= self.max_open_files {
                let oldest = self.opened.pop_front().unwrap();
                if let Some(mut writer) = self.writers[oldest].take() {
                    writer.flush()?;
                }
            }
            self.writers[partition] = Some(BufWriter::with_capacity(
                16 * 1024,
                OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&self.paths[partition])?,
            ));
            self.opened.push_back(partition);
            self.file_opens += 1;
        }
        Ok(self.writers[partition].as_mut().unwrap())
    }

    fn flush_partition(&mut self, partition: usize) -> Result<()> {
        let count = self.staged_bytes[partition];
        if count == 0 {
            return Ok(());
        }
        let buffer = self.staging[partition]
            .take()
            .expect("nonempty partition staging buffer");
        let result = self
            .writer(partition)
            .and_then(|writer| writer.write_all(&buffer[..count]).map_err(Into::into));
        self.staging[partition] = Some(buffer);
        if result.is_ok() {
            self.staged_bytes[partition] = 0;
            self.bulk_flushes += 1;
        }
        result
    }

    pub(crate) fn write(&mut self, partition: usize, values: &[u64]) -> Result<()> {
        ensure!(
            partition < self.paths.len(),
            "partition index is out of bounds"
        );
        // Validate the entire record before any of its bytes are staged or
        // written, so a wide packed minimizer can never silently be truncated.
        ensure!(
            self.token_bytes != 4 || values.iter().all(|&v| u32::try_from(v).is_ok()),
            "minimizer exceeds the configured 32-bit partition token width"
        );
        let bytes = values
            .len()
            .checked_mul(self.token_bytes)
            .and_then(|n| u64::try_from(n).ok())
            .context("partition record byte count overflow")?;
        let next_records = self
            .records
            .checked_add(1)
            .context("partition record count overflow")?;
        let next_bytes = self
            .bytes
            .checked_add(bytes)
            .context("partition byte count overflow")?;
        if values.is_empty() {
            self.writer(partition)?;
        } else {
            if self.staging[partition].is_none() {
                self.staging[partition] =
                    Some(vec![0; self.staging_bytes_per_partition].into_boxed_slice());
            }
            let mut offset = 0;
            while offset < values.len() {
                if self.staged_bytes[partition] == self.staging_bytes_per_partition {
                    self.flush_partition(partition)?;
                }
                let start = self.staged_bytes[partition];
                let count = ((self.staging_bytes_per_partition - start) / self.token_bytes)
                    .min(values.len() - offset);
                let end = start + count * self.token_bytes;
                let buffer = self.staging[partition].as_mut().unwrap();
                if self.token_bytes == 4 {
                    for (bytes, &value) in buffer[start..end]
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(&values[offset..offset + count])
                    {
                        bytes.copy_from_slice(&(value as u32).to_le_bytes());
                    }
                } else {
                    for (bytes, value) in buffer[start..end]
                        .as_chunks_mut::<8>()
                        .0
                        .iter_mut()
                        .zip(&values[offset..offset + count])
                    {
                        bytes.copy_from_slice(&value.to_le_bytes());
                    }
                }
                self.staged_bytes[partition] = end;
                offset += count;
            }
        }
        self.records = next_records;
        self.bytes = next_bytes;
        Ok(())
    }

    /// Append one source-ordered record group per partition. Independent
    /// persistent writers and bounded staging buffers are exclusively borrowed
    /// by workers; no shared writer lock or global record queue is needed.
    pub(crate) fn write_grouped(&mut self, groups: &[Vec<&[u64]>]) -> Result<()> {
        ensure!(
            groups.len() == self.paths.len(),
            "partition group count differs from writer count"
        );
        let token_bytes = self.token_bytes;
        // Validate every group before draining any older serial staging. A
        // malformed narrow record must not partially append this grouped call.
        let sizes = groups
            .par_iter()
            .map(|records| -> Result<(u64, u64)> {
                let mut bytes = 0u64;
                for values in records {
                    ensure!(
                        token_bytes != 4 || values.iter().all(|&v| u32::try_from(v).is_ok()),
                        "minimizer exceeds the configured 32-bit partition token width"
                    );
                    let record_bytes = values
                        .len()
                        .checked_mul(token_bytes)
                        .and_then(|n| u64::try_from(n).ok())
                        .context("partition record byte count overflow")?;
                    bytes = bytes
                        .checked_add(record_bytes)
                        .context("partition group byte count overflow")?;
                }
                Ok((u64::try_from(records.len())?, bytes))
            })
            .collect::<Result<Vec<_>>>()?;
        let (next_records, next_bytes) = sizes.into_iter().try_fold(
            (self.records, self.bytes),
            |(records, bytes), (add_records, add_bytes)| -> Result<_> {
                Ok((
                    records
                        .checked_add(add_records)
                        .context("partition record count overflow")?,
                    bytes
                        .checked_add(add_bytes)
                        .context("partition byte count overflow")?,
                ))
            },
        )?;

        if self.max_open_files < self.paths.len() {
            // Descriptor-limited groups retain the bounded serial staging
            // cache. Reordering different files has no effect on their bytes.
            for (partition, records) in groups.iter().enumerate() {
                for values in records {
                    self.write(partition, values)?;
                }
            }
            debug_assert_eq!((self.records, self.bytes), (next_records, next_bytes));
            return Ok(());
        }
        for partition in 0..self.paths.len() {
            self.writer(partition)?;
            self.flush_partition(partition)?;
        }
        let capacity = self.staging_bytes_per_partition;
        let flushes = self
            .writers
            .par_iter_mut()
            .zip(self.staging.par_iter_mut())
            .zip(groups.par_iter())
            .map(|((writer, buffer), records)| -> Result<usize> {
                if records.is_empty() {
                    return Ok(0);
                }
                let buffer = buffer.get_or_insert_with(|| vec![0; capacity].into_boxed_slice());
                Self::append_group(
                    writer.as_mut().expect("persistent partition writer"),
                    buffer,
                    records,
                    token_bytes,
                )
            })
            .try_reduce(
                || 0usize,
                |a, b| a.checked_add(b).context("partition flush count overflow"),
            )?;
        self.bulk_flushes = self
            .bulk_flushes
            .checked_add(flushes)
            .context("partition flush count overflow")?;
        self.parallel_group_batches = self
            .parallel_group_batches
            .checked_add(1)
            .context("partition grouped batch count overflow")?;
        self.records = next_records;
        self.bytes = next_bytes;
        Ok(())
    }

    fn append_group(
        writer: &mut BufWriter<File>,
        buffer: &mut [u8],
        records: &[&[u64]],
        token_bytes: usize,
    ) -> Result<usize> {
        let mut used = 0;
        let mut flushes = 0;
        for values in records {
            let mut offset = 0;
            while offset < values.len() {
                if used == buffer.len() {
                    writer.write_all(&buffer[..used])?;
                    used = 0;
                    flushes += 1;
                }
                let count = ((buffer.len() - used) / token_bytes).min(values.len() - offset);
                let end = used + count * token_bytes;
                if token_bytes == 4 {
                    for (bytes, &value) in buffer[used..end]
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(&values[offset..offset + count])
                    {
                        bytes.copy_from_slice(&(value as u32).to_le_bytes());
                    }
                } else {
                    for (bytes, value) in buffer[used..end]
                        .as_chunks_mut::<8>()
                        .0
                        .iter_mut()
                        .zip(&values[offset..offset + count])
                    {
                        bytes.copy_from_slice(&value.to_le_bytes());
                    }
                }
                used = end;
                offset += count;
            }
        }
        if used > 0 {
            writer.write_all(&buffer[..used])?;
            flushes += 1;
        }
        Ok(flushes)
    }

    pub(crate) fn finish(mut self) -> Result<Vec<PathBuf>> {
        for partition in 0..self.paths.len() {
            self.flush_partition(partition)?;
        }
        for writer in &mut self.writers {
            if let Some(mut writer) = writer.take() {
                writer.flush()?;
            }
        }
        let allocated: usize = self
            .staging
            .iter()
            .flatten()
            .map(|buffer| buffer.len())
            .sum();
        log::debug!(
            "Partition I/O {}: {} partitions, {}-byte tokens, {} records, {} bytes, {} file opens, {} bulk flushes, {} staging bytes (maximum {}), at most {} open files, {} parallel grouped batches",
            self.prefix,
            self.paths.len(),
            self.token_bytes,
            self.records,
            self.bytes,
            self.file_opens,
            self.bulk_flushes,
            allocated,
            Self::STAGING_BUDGET,
            self.max_open_files,
            self.parallel_group_batches,
        );
        Ok(self.paths)
    }
}

pub(crate) fn load_key_partition(path: &Path, k: usize) -> Result<Vec<Vec<u64>>> {
    decode_key_partition(path, k, 8)
}

pub(crate) fn load_key_partition_with_token_bytes(
    path: &Path,
    k: usize,
    token_bytes: usize,
) -> Result<Vec<Vec<u64>>> {
    if token_bytes == 8 {
        return load_key_partition(path, k);
    }
    decode_key_partition(path, k, token_bytes)
}

fn decode_key_partition(path: &Path, k: usize, token_bytes: usize) -> Result<Vec<Vec<u64>>> {
    ensure!(
        k > 0 && matches!(token_bytes, 4 | 8),
        "invalid k-min-mer partition width"
    );
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let size = file.metadata()?.len();
    let record_bytes = k
        .checked_mul(token_bytes)
        .context("k-min-mer record size overflow")?;
    ensure!(
        size % record_bytes as u64 == 0,
        "truncated k-min-mer partition {}",
        path.display()
    );
    let records = usize::try_from(size / record_bytes as u64)?;
    let mut keys = Vec::new();
    keys.try_reserve_exact(records)?;
    let mut reader = BufReader::new(file);
    let mut bytes = vec![0u8; record_bytes];
    for _ in 0..records {
        reader.read_exact(&mut bytes)?;
        keys.push(if token_bytes == 4 {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u64::from(u32::from_le_bytes(*word)))
                .collect()
        } else {
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|word| u64::from_le_bytes(*word))
                .collect()
        });
    }
    Ok(keys)
}

/// Full-width dense records, also used for the u64 endpoint hash/handle pairs.
pub(crate) fn load_array_key_partition<const K: usize>(path: &Path) -> Result<Vec<[u64; K]>> {
    decode_array_key_partition(path, 8)
}

pub(crate) fn load_array_key_partition_with_token_bytes<const K: usize>(
    path: &Path,
    token_bytes: usize,
) -> Result<Vec<[u64; K]>> {
    if token_bytes == 8 {
        return load_array_key_partition(path);
    }
    decode_array_key_partition(path, token_bytes)
}

/// Keep native/windowed four-byte occurrence words narrow through sorting.
/// The full-width loader remains separate for real 64-bit tokens/endpoints.
pub(crate) fn load_narrow_array_key_partition<const K: usize>(
    path: &Path,
) -> Result<Vec<[u32; K]>> {
    ensure!(K > 0, "invalid narrow k-min-mer partition width");
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let size = file.metadata()?.len();
    let record_bytes = K.checked_mul(4).context("k-min-mer record size overflow")?;
    ensure!(
        size % record_bytes as u64 == 0,
        "truncated k-min-mer partition {}",
        path.display()
    );
    let records = usize::try_from(size / record_bytes as u64)?;
    let mut keys = Vec::new();
    keys.try_reserve_exact(records)?;
    let mut reader = BufReader::new(file);
    let mut bytes = vec![0u8; record_bytes];
    for _ in 0..records {
        reader.read_exact(&mut bytes)?;
        keys.push(std::array::from_fn(|i| {
            u32::from_le_bytes(bytes[4 * i..4 * (i + 1)].try_into().unwrap())
        }));
    }
    Ok(keys)
}

fn decode_array_key_partition<const K: usize>(
    path: &Path,
    token_bytes: usize,
) -> Result<Vec<[u64; K]>> {
    ensure!(
        K > 0 && matches!(token_bytes, 4 | 8),
        "invalid k-min-mer partition width"
    );
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let size = file.metadata()?.len();
    let record_bytes = K
        .checked_mul(token_bytes)
        .context("k-min-mer record size overflow")?;
    ensure!(
        size % record_bytes as u64 == 0,
        "truncated k-min-mer partition {}",
        path.display()
    );
    let records = usize::try_from(size / record_bytes as u64)?;
    let mut keys = Vec::new();
    keys.try_reserve_exact(records)?;
    let mut reader = BufReader::new(file);
    let mut bytes = vec![0u8; record_bytes];
    for _ in 0..records {
        reader.read_exact(&mut bytes)?;
        keys.push(if token_bytes == 4 {
            std::array::from_fn(|i| {
                u64::from(u32::from_le_bytes(
                    bytes[4 * i..4 * (i + 1)].try_into().unwrap(),
                ))
            })
        } else {
            std::array::from_fn(|i| {
                u64::from_le_bytes(bytes[8 * i..8 * (i + 1)].try_into().unwrap())
            })
        });
    }
    Ok(keys)
}

fn for_each_carried_key(
    carry: &[AssemblyPath],
    k: usize,
    mut visit: impl FnMut(Vec<u64>) -> Result<()>,
) -> Result<()> {
    for path in carry {
        let length = path.tokens.len();
        if length == 0 {
            continue;
        }
        let windows = if path.circular {
            length
        } else {
            length.saturating_sub(k - 1)
        };
        for start in 0..windows {
            let key: Vec<_> = (0..k).map(|i| path.tokens[(start + i) % length]).collect();
            visit(canonical(&key).0)?;
        }
    }
    Ok(())
}

fn unique_read_keys(read: &SketchRead, k: usize) -> HashSet<Vec<u64>> {
    let mut unique = HashSet::new();
    for segment in &read.segments {
        let tokens: Vec<_> = segment.iter().map(|minimizer| minimizer.token).collect();
        for window in tokens.windows(k) {
            // Independent source observations are counted before consulting
            // previous cleaning. Real low-depth alternatives must be able to
            // re-enter when larger k resolves their context.
            unique.insert(canonical(window).0);
        }
    }
    unique
}

fn unique_token_read_keys(read: &TokenRead, k: usize) -> HashSet<Vec<u64>> {
    let mut unique = HashSet::new();
    for tokens in &read.segments {
        for window in tokens.windows(k) {
            unique.insert(canonical(window).0);
        }
    }
    unique
}

fn oriented_token(nodes: &[Kminmer], handle: usize, position: usize) -> u64 {
    let tokens = &nodes[handle / 2].tokens;
    tokens[if handle % 2 == 0 {
        position
    } else {
        tokens.len() - 1 - position
    }]
}
fn end_hash(nodes: &[Kminmer], handle: usize, k: usize, suffix: bool) -> u64 {
    let offset = usize::from(suffix);
    token_hash(
        (offset..offset + k - 1).map(|i| oriented_token(nodes, handle, i)),
        k - 1,
    )
}

fn matching_prefixes<'a>(
    nodes: &'a [Kminmer],
    k: usize,
    suffix: usize,
    hash: u64,
    prefixes: &'a [(u64, usize)],
) -> impl Iterator<Item = usize> + 'a {
    prefixes[matching_hash_range(prefixes, hash)]
        .iter()
        .filter_map(move |&(_, prefix)| {
            // Hashes partition/index candidates only. Exact tokens decide edges.
            (0..k - 1)
                .all(|i| oriented_token(nodes, suffix, i + 1) == oriented_token(nodes, prefix, i))
                .then_some(prefix)
        })
}

fn matching_hash_range(prefixes: &[(u64, usize)], hash: u64) -> std::ops::Range<usize> {
    let first = prefixes.partition_point(|entry| entry.0 < hash);
    let last = prefixes.partition_point(|entry| entry.0 <= hash);
    first..last
}

/// Candidate matching is read-only. Each bounded batch is collected in input
/// order, then graph edges are inserted in that same order to preserve handles
/// and native adjacency ties. No shared petgraph mutation runs on workers.
fn connect_batch(
    graph: &mut Graph<usize, (), Directed>,
    nodes: &[Kminmer],
    k: usize,
    suffixes: &[(u64, usize)],
    prefixes: &[(u64, usize)],
) {
    connect_batch_with_tuple_budget(graph, nodes, k, suffixes, prefixes, 1 << 20);
}

/// Suffix storage stays bounded independently of pool size. Candidate tuple
/// storage has its own unchanged collision-inclusive budget below.
fn edge_suffix_batch_len(workers: usize) -> usize {
    workers.max(1).saturating_mul(256).clamp(8192, 65_536)
}

fn edge_candidate_chunk_len(suffix_rows: usize, workers: usize) -> usize {
    let target_chunks = workers.max(1).saturating_mul(4);
    suffix_rows.div_ceil(target_chunks).clamp(1, 128)
}

fn candidate_batch_end(
    suffixes: &[(u64, usize)],
    prefixes: &[(u64, usize)],
    start: usize,
    tuple_budget: usize,
) -> usize {
    candidate_batch_end_with_limit(
        suffixes,
        prefixes,
        start,
        tuple_budget,
        edge_suffix_batch_len(rayon::current_num_threads()),
    )
}

fn candidate_batch_end_with_limit(
    suffixes: &[(u64, usize)],
    prefixes: &[(u64, usize)],
    start: usize,
    tuple_budget: usize,
    suffix_limit: usize,
) -> usize {
    let mut end = start;
    let mut tuples = 0usize;
    // Hash ranges are an upper bound even when collisions fail exact matching.
    while end < suffixes.len() && end - start < suffix_limit {
        let count = matching_hash_range(prefixes, suffixes[end].0).len();
        let Some(next) = tuples.checked_add(count) else {
            break;
        };
        if next > tuple_budget {
            break;
        }
        tuples = next;
        end += 1;
    }
    end
}

fn connect_batch_with_tuple_budget(
    graph: &mut Graph<usize, (), Directed>,
    nodes: &[Kminmer],
    k: usize,
    suffixes: &[(u64, usize)],
    prefixes: &[(u64, usize)],
    tuple_budget: usize,
) {
    let mut start = 0;
    while start < suffixes.len() {
        let end = candidate_batch_end(suffixes, prefixes, start, tuple_budget);
        if end == start {
            // A single high-fan-out suffix cannot fit the scratch plan. Stream
            // every exact edge directly; never cap or discard graph links.
            let (hash, suffix) = suffixes[start];
            for prefix in matching_prefixes(nodes, k, suffix, hash, prefixes) {
                graph.add_edge(NodeIndex::new(suffix), NodeIndex::new(prefix), ());
            }
            start += 1;
            continue;
        }
        let chunk_len = edge_candidate_chunk_len(end - start, rayon::current_num_threads());
        let targets: Vec<_> = suffixes[start..end]
            .par_chunks(chunk_len)
            .map(|chunk| {
                // Reserve the collision-inclusive upper bound exactly, avoiding
                // geometric growth beyond the batch's tuple allocation budget.
                let capacity = chunk
                    .iter()
                    .map(|&(hash, _)| matching_hash_range(prefixes, hash).len())
                    .sum();
                let mut edges = Vec::with_capacity(capacity);
                for &(hash, suffix) in chunk {
                    edges.extend(
                        matching_prefixes(nodes, k, suffix, hash, prefixes)
                            .map(|prefix| (suffix, prefix)),
                    );
                }
                edges
            })
            .collect();
        for targets in targets {
            for (suffix, prefix) in targets {
                graph.add_edge(NodeIndex::new(suffix), NodeIndex::new(prefix), ());
            }
        }
        start = end;
    }
}
fn visit_pairs(path: &Path, mut visit: impl FnMut(u64, usize) -> Result<()>) -> Result<()> {
    if !path.exists() {
        return Ok(());
    }
    let mut reader = BufReader::new(File::open(path)?);
    let size = reader.get_ref().metadata()?.len();
    ensure!(
        size % 16 == 0,
        "truncated edge partition {}",
        path.display()
    );
    let mut bytes = [0u8; 16];
    for _ in 0..size / 16 {
        reader.read_exact(&mut bytes)?;
        visit(
            u64::from_le_bytes(bytes[..8].try_into().unwrap()),
            usize::try_from(u64::from_le_bytes(bytes[8..].try_into().unwrap()))?,
        )?;
    }
    Ok(())
}

fn write_endpoint_groups(
    records: &[([u64; 2], [u64; 2])],
    prefix_files: &mut PartitionFiles,
    suffix_files: &mut PartitionFiles,
) -> Result<()> {
    let partitions = prefix_files.paths.len();
    ensure!(
        suffix_files.paths.len() == partitions,
        "endpoint partition group counts differ"
    );
    let mut prefix_counts = vec![0; partitions];
    let mut suffix_counts = vec![0; partitions];
    for (prefix, suffix) in records {
        prefix_counts[(prefix[0] % partitions as u64) as usize] += 1;
        suffix_counts[(suffix[0] % partitions as u64) as usize] += 1;
    }
    let mut prefix_groups: Vec<Vec<&[u64]>> =
        prefix_counts.into_iter().map(Vec::with_capacity).collect();
    let mut suffix_groups: Vec<Vec<&[u64]>> =
        suffix_counts.into_iter().map(Vec::with_capacity).collect();
    // Indexed handle order is retained within every physical file.
    // The record/ref vectors are bounded by this 65k-handle batch.
    for (prefix, suffix) in records {
        prefix_groups[(prefix[0] % partitions as u64) as usize].push(prefix);
        suffix_groups[(suffix[0] % partitions as u64) as usize].push(suffix);
    }
    prefix_files.write_grouped(&prefix_groups)?;
    suffix_files.write_grouped(&suffix_groups)?;
    Ok(())
}

fn construct_edges(
    nodes: &[Kminmer],
    k: usize,
    graph: &mut Graph<usize, (), Directed>,
    disk: Option<(&Path, usize)>,
) -> Result<()> {
    log::debug!(
        "Graph edge work plan: {} workers, at most {} suffix rows per batch, collision-inclusive tuple budget {}",
        rayon::current_num_threads(),
        edge_suffix_batch_len(rayon::current_num_threads()),
        1 << 20
    );
    if let Some((directory, partitions)) = disk {
        // Rust uses two endpoint groups, whereas the native dense extension
        // builder has one. Reserve one process budget and divide it explicitly.
        let open_budget = PartitionFiles::shared_open_file_budget(2);
        let mut prefix_files =
            PartitionFiles::with_open_file_budget(directory, "prefix", partitions, 8, open_budget)?;
        let mut suffix_files =
            PartitionFiles::with_open_file_budget(directory, "suffix", partitions, 8, open_budget)?;
        // Bounded endpoint batches keep hashing on the shared Rayon pool while
        // preserving handle/partition file order and the descriptor cache.
        for start in (0..nodes.len() * 2).step_by(65_536) {
            let end = (start + 65_536).min(nodes.len() * 2);
            let records: Vec<_> = (start..end)
                .into_par_iter()
                .map(|handle| {
                    (
                        [end_hash(nodes, handle, k, false), handle as u64],
                        [end_hash(nodes, handle, k, true), handle as u64],
                    )
                })
                .collect();
            write_endpoint_groups(&records, &mut prefix_files, &mut suffix_files)?;
        }
        let prefixes = prefix_files.finish()?;
        let suffixes = suffix_files.finish()?;
        for partition in 0..partitions {
            let mut local = Vec::new();
            visit_pairs(&prefixes[partition], |hash, handle| {
                local.push((hash, handle));
                Ok(())
            })?;
            local.par_sort_unstable();
            let suffix_batch_len = edge_suffix_batch_len(rayon::current_num_threads());
            let mut batch = Vec::with_capacity(suffix_batch_len);
            visit_pairs(&suffixes[partition], |hash, handle| {
                batch.push((hash, handle));
                if batch.len() == suffix_batch_len {
                    connect_batch(graph, nodes, k, &batch, &local);
                    batch.clear();
                }
                Ok(())
            })?;
            connect_batch(graph, nodes, k, &batch, &local);
        }
    } else {
        let mut prefixes: Vec<_> = (0..nodes.len() * 2)
            .map(|handle| (end_hash(nodes, handle, k, false), handle))
            .collect();
        prefixes.par_sort_unstable();
        let suffix_batch_len = edge_suffix_batch_len(rayon::current_num_threads());
        for start in (0..nodes.len() * 2).step_by(suffix_batch_len) {
            let end = (start + suffix_batch_len).min(nodes.len() * 2);
            let suffixes: Vec<_> = (start..end)
                .into_par_iter()
                .map(|handle| (end_hash(nodes, handle, k, true), handle))
                .collect();
            connect_batch(graph, nodes, k, &suffixes, &prefixes);
        }
    }
    Ok(())
}
impl Mdbg {
    /// In-memory entry point for small inputs and focused graph tests. Large
    /// assemblies use `build_from_store`, whose count/edge intermediates live
    /// in disk partitions instead of whole-input hash maps.
    pub fn build(
        sketches: &[SketchRead],
        k: usize,
        min_abundance: u32,
        previous: Option<&Mdbg>,
        carry: &[AssemblyPath],
    ) -> Result<Self> {
        ensure!(k >= 2, "graph k must be at least 2");
        let prior = previous.map(PriorCoverage::new);
        let mut counts: HashMap<Vec<u64>, u32> = HashMap::new();
        // Merge one bounded batch immediately; do not retain all batch maps.
        for batch in sketches.chunks(2048) {
            let partial: Vec<_> = batch
                .par_chunks(128)
                .map(|reads| {
                    let mut local: HashMap<Vec<u64>, u32> = HashMap::new();
                    for read in reads {
                        for key in unique_read_keys(read, k) {
                            let count = local.entry(key).or_default();
                            *count = count.saturating_add(1);
                        }
                    }
                    local
                })
                .collect();
            for local in partial {
                for (key, count) in local {
                    let global = counts.entry(key).or_default();
                    *global = global.saturating_add(count);
                }
            }
        }
        let mut carried = HashSet::new();
        for_each_carried_key(carry, k, |key| {
            if prior.as_ref().is_none_or(|prior| prior.allows(&key)) {
                carried.insert(key);
            }
            Ok(())
        })?;
        counts.retain(|key, count| *count >= min_abundance || carried.contains(key));
        for key in carried {
            counts.entry(key).or_insert(0);
        }
        let nodes = counts
            .into_iter()
            .map(|(tokens, observed)| {
                // Carry-only keys were gated by prior.allows above. A solid
                // source key may re-enter after previous pruning; in that case
                // do not invent coverage from only its surviving subwindows.
                let abundance = prior
                    .as_ref()
                    .and_then(|prior| prior.abundance(&tokens))
                    .unwrap_or(observed as f64);
                Kminmer {
                    tokens,
                    abundance,
                    observed,
                }
            })
            .collect();
        drop(prior);
        Self::from_nodes(nodes, k, None)
    }

    /// metaMDBG-style external counting: stream disk sketches, partition exact
    /// canonical keys, sort/count one partition, and retain only solid/carry
    /// nodes. Edge candidate records are also partitioned on disk. Peak count
    /// scratch is one read batch plus one count/carry partition pair, in addition to retained
    /// graph nodes. The graph itself remains resident in memory.
    #[allow(clippy::too_many_arguments)]
    pub fn build_from_store(
        store: &impl GraphSketchSource,
        k: usize,
        min_abundance: u32,
        previous: Option<&Mdbg>,
        carry: &[AssemblyPath],
        work_dir: &Path,
        partitions: usize,
        sketch_batch_bytes: usize,
    ) -> Result<Self> {
        ensure!(k >= 2, "graph k must be at least 2");
        ensure!(
            (1..=5000).contains(&partitions),
            "graph partitions must be in 1..=5000"
        );
        ensure!(
            sketch_batch_bytes > 0,
            "graph sketch replay byte budget must be positive"
        );
        std::fs::create_dir_all(work_dir)?;
        let temporary = tempfile::Builder::new()
            .prefix("graph-partitions-")
            .tempdir_in(work_dir)?;
        let prior = previous.map(PriorCoverage::new);
        let mut files = PartitionFiles::new(temporary.path(), "counts", partitions);
        let mut reads_processed = 0usize;
        store.for_each_graph_batch(sketch_batch_bytes, |batch| {
            // Per-read sets retain independent-read abundance even when a read
            // repeats a key across multiple N-delimited segments.
            let unique: Vec<_> = batch
                .par_iter()
                .map(|read| unique_token_read_keys(read, k))
                .collect();
            for keys in unique {
                for key in keys {
                    let partition =
                        (token_hash(key.iter().copied(), k) % partitions as u64) as usize;
                    files.write(partition, &key)?;
                }
            }
            reads_processed += batch.len();
            log::debug!("k={k}: partitioned {reads_processed} read sketches");
            Ok(())
        })?;
        let count_paths = files.finish()?;
        let mut carry_files = PartitionFiles::new(temporary.path(), "carry", partitions);
        for_each_carried_key(carry, k, |key| {
            if prior.as_ref().is_none_or(|prior| prior.allows(&key)) {
                let partition = (token_hash(key.iter().copied(), k) % partitions as u64) as usize;
                carry_files.write(partition, &key)?;
            }
            Ok(())
        })?;
        let carry_paths = carry_files.finish()?;
        let mut nodes = Vec::new();
        for partition in 0..partitions {
            log::debug!("k={k}: counting partition {}/{}", partition + 1, partitions);
            let mut keys = load_key_partition(&count_paths[partition], k)?;
            keys.par_sort_unstable();
            let mut carried = load_key_partition(&carry_paths[partition], k)?;
            carried.par_sort_unstable();
            carried.dedup();
            let mut carry_at = 0;
            let mut at = 0;
            let mut emit = |tokens: Vec<u64>, observed: u32| {
                let abundance = prior
                    .as_ref()
                    .and_then(|prior| prior.abundance(&tokens))
                    .unwrap_or(observed as f64);
                nodes.push(Kminmer {
                    tokens,
                    abundance,
                    observed,
                });
            };
            while at < keys.len() {
                let mut end = at + 1;
                while end < keys.len() && keys[end] == keys[at] {
                    end += 1;
                }
                let key = std::mem::take(&mut keys[at]);
                while carry_at < carried.len() && carried[carry_at] < key {
                    emit(std::mem::take(&mut carried[carry_at]), 0);
                    carry_at += 1;
                }
                let is_carried = carry_at < carried.len() && carried[carry_at] == key;
                if is_carried {
                    carry_at += 1;
                }
                let observed = (end - at).min(u32::MAX as usize) as u32;
                if observed >= min_abundance || is_carried {
                    emit(key, observed);
                }
                at = end;
            }
            while carry_at < carried.len() {
                emit(std::mem::take(&mut carried[carry_at]), 0);
                carry_at += 1;
            }
            // Free raw occurrences before advancing to the next partition.
            drop(keys);
            drop(carried);
            if count_paths[partition].exists() {
                std::fs::remove_file(&count_paths[partition])?;
            }
            if carry_paths[partition].exists() {
                std::fs::remove_file(&carry_paths[partition])?;
            }
        }
        // Previous-pass lookup is no longer needed while constructing edges.
        drop(prior);
        Self::from_nodes(nodes, k, Some((temporary.path(), partitions)))
    }

    pub(crate) fn from_nodes(
        mut nodes: Vec<Kminmer>,
        k: usize,
        disk: Option<(&Path, usize)>,
    ) -> Result<Self> {
        nodes.par_sort_unstable_by(|a, b| a.tokens.cmp(&b.tokens));
        ensure!(
            nodes.len() < (u32::MAX as usize) / 2,
            "graph exceeds petgraph's oriented-node capacity"
        );
        // A linear bidirected graph needs roughly two edges per canonical node.
        let mut graph = Graph::with_capacity(nodes.len() * 2, nodes.len() * 2);
        for handle in 0..nodes.len() * 2 {
            graph.add_node(handle);
        }
        construct_edges(&nodes, k, &mut graph, disk)?;
        let active = vec![true; nodes.len()];
        Ok(Self {
            k,
            nodes,
            graph,
            active,
        })
    }
    pub fn neighbors(&self, h: usize, direction: Direction, alive: &[bool]) -> Vec<usize> {
        let mut result: Vec<_> = self
            .graph
            .neighbors_directed(NodeIndex::new(h), direction)
            .map(|i| i.index())
            .filter(|i| alive[i / 2])
            .collect();
        result.sort_unstable();
        result.dedup();
        result
    }
    /// Return the sole distinct admitted neighbor without allocating/sorting.
    /// Duplicate edges retain the same semantics as `neighbors().dedup()`.
    fn unique_neighbor_where(
        &self,
        h: usize,
        direction: Direction,
        admitted: impl Fn(usize) -> bool,
    ) -> Option<usize> {
        let mut first = None;
        for neighbor in self
            .graph
            .neighbors_directed(NodeIndex::new(h), direction)
            .map(|i| i.index())
        {
            if !admitted(neighbor / 2) {
                continue;
            }
            match first {
                None => first = Some(neighbor),
                Some(previous) if previous != neighbor => return None,
                _ => {}
            }
        }
        first
    }
    fn unique_neighbor(&self, h: usize, direction: Direction, alive: &[bool]) -> Option<usize> {
        self.unique_neighbor_where(h, direction, |id| alive[id])
    }
    fn has_neighbor_where(
        &self,
        h: usize,
        direction: Direction,
        admitted: impl Fn(usize) -> bool,
    ) -> bool {
        self.graph
            .neighbors_directed(NodeIndex::new(h), direction)
            .any(|neighbor| admitted(neighbor.index() / 2))
    }
    fn has_neighbor(&self, h: usize, direction: Direction, alive: &[bool]) -> bool {
        self.has_neighbor_where(h, direction, |id| alive[id])
    }
    fn coverage(&self, handles: &[usize]) -> f64 {
        median(
            handles
                .iter()
                .map(|h| self.nodes[h / 2].abundance)
                .collect(),
        )
    }
    fn make_path(&self, handles: Vec<usize>, circular: bool, alive: &[bool]) -> AssemblyPath {
        let first = handles[0];
        let mut tokens = self.nodes[first / 2].tokens.clone();
        if first % 2 == 1 {
            tokens.reverse();
        }
        for &h in &handles[1..] {
            tokens.push(if h % 2 == 0 {
                *self.nodes[h / 2].tokens.last().unwrap()
            } else {
                self.nodes[h / 2].tokens[0]
            });
        }
        if circular {
            tokens.truncate(handles.len());
        }
        let coverage = self.coverage(&handles);
        let extend_left = !circular && !self.has_neighbor(first, Direction::Incoming, alive);
        let extend_right =
            !circular && !self.has_neighbor(*handles.last().unwrap(), Direction::Outgoing, alive);
        AssemblyPath {
            handles,
            tokens,
            coverage,
            circular,
            extend_left,
            extend_right,
        }
    }
    pub fn compact(&self) -> Vec<AssemblyPath> {
        self.compact_view(&self.active)
    }
    fn compact_view(&self, alive: &[bool]) -> Vec<AssemblyPath> {
        let mut visited = vec![false; self.nodes.len() * 2];
        let mut result = Vec::new();
        for cycles in [false, true] {
            for h in 0..visited.len() {
                if !alive[h / 2] || visited[h] {
                    continue;
                }
                let start = self
                    .unique_neighbor(h, Direction::Incoming, alive)
                    .is_none_or(|previous| {
                        self.unique_neighbor(previous, Direction::Outgoing, alive)
                            .is_none()
                    });
                if !cycles && !start {
                    continue;
                }
                let mut path = vec![h];
                let mut seen = HashSet::from([h / 2]);
                let mut current = h;
                let mut circular = false;
                while let Some(next) = self.unique_neighbor(current, Direction::Outgoing, alive) {
                    if self
                        .unique_neighbor(next, Direction::Incoming, alive)
                        .is_none()
                    {
                        break;
                    }
                    if next == h {
                        circular = true;
                        break;
                    }
                    if visited[next] || !seen.insert(next / 2) {
                        break;
                    }
                    path.push(next);
                    current = next;
                }
                for &x in &path {
                    visited[x] = true;
                    visited[x ^ 1] = true;
                }
                result.push(self.make_path(path, circular, alive));
            }
        }
        result
    }
    /// Conservative standard cleaning: weak dead-end tips and simple parallel
    /// unitig bubbles. Unique low-abundance components remain untouched.
    pub fn clean(&mut self, max_tip_minimizers: usize, beta: f64) -> (usize, usize) {
        let mut tips = 0;
        let mut bubbles = 0;
        for _ in 0..16 {
            let paths = self.compact();
            let mut remove = BTreeSet::new();
            for p in &paths {
                if p.circular || p.tokens.len() > max_tip_minimizers {
                    continue;
                }
                let first = p.handles[0];
                let last = *p.handles.last().unwrap();
                let ins = self.neighbors(first, Direction::Incoming, &self.active);
                let outs = self.neighbors(last, Direction::Outgoing, &self.active);
                let attached = if ins.is_empty() && outs.len() == 1 {
                    self.neighbors(outs[0], Direction::Incoming, &self.active)
                } else if outs.is_empty() && ins.len() == 1 {
                    self.neighbors(ins[0], Direction::Outgoing, &self.active)
                } else {
                    continue;
                };
                let alternative = attached
                    .into_iter()
                    .filter(|h| *h != first && *h != last)
                    .map(|h| self.nodes[h / 2].abundance)
                    .fold(0.0, f64::max);
                if p.coverage < beta * alternative {
                    remove.extend(p.handles.iter().map(|h| h / 2));
                }
            }
            if remove.is_empty() {
                break;
            }
            tips += remove.len();
            for id in remove {
                self.active[id] = false;
            }
        }
        for _ in 0..16 {
            let paths = self.compact();
            let mut groups: HashMap<(usize, usize), Vec<&AssemblyPath>> = HashMap::new();
            for p in &paths {
                if p.circular {
                    continue;
                }
                for reverse in [false, true] {
                    let (first, last) = if reverse {
                        (*p.handles.last().unwrap() ^ 1, p.handles[0] ^ 1)
                    } else {
                        (p.handles[0], *p.handles.last().unwrap())
                    };
                    let ins = self.neighbors(first, Direction::Incoming, &self.active);
                    let outs = self.neighbors(last, Direction::Outgoing, &self.active);
                    if ins.len() == 1 && outs.len() == 1 {
                        groups.entry((ins[0], outs[0])).or_default().push(p);
                    }
                }
            }
            let mut remove = BTreeSet::new();
            for group in groups.values() {
                if group.len() > 1 {
                    let best = group.iter().map(|p| p.coverage).fold(0.0, f64::max);
                    for p in group {
                        if p.coverage < beta * best {
                            remove.extend(p.handles.iter().map(|h| h / 2));
                        }
                    }
                }
            }
            if remove.is_empty() {
                break;
            }
            bubbles += remove.len();
            for id in remove {
                self.active[id] = false;
            }
        }
        (tips, bubbles)
    }
    /// Seed-local progressive abundance views. Filtering is local to each seed:
    /// no global cutoff removes a low-coverage organism beside a high one.
    /// This bounded alpha implementation uses a fixed-radius view and recomputes
    /// path abundance after each extension, rather than cloning the whole graph.
    pub fn progressive_paths(
        &self,
        beta: f64,
        min_seed_minimizers: usize,
        max_local_nodes: usize,
    ) -> Vec<AssemblyPath> {
        let baseline = self.compact();
        let extensions: Vec<_> = baseline
            .par_iter()
            .filter(|p| !p.circular && p.tokens.len() >= min_seed_minimizers)
            .filter_map(|seed| {
                let mut region = HashSet::new();
                let mut queue: VecDeque<_> = seed.handles.iter().copied().collect();
                while let Some(h) = queue.pop_front() {
                    if region.len() >= max_local_nodes {
                        break;
                    }
                    if !region.insert(h / 2) {
                        continue;
                    }
                    for dir in [Direction::Incoming, Direction::Outgoing] {
                        queue.extend(self.neighbors(h, dir, &self.active));
                    }
                }
                // Preserve cut events generated by protected seed nodes too.
                // Sorting once replaces a complete region scan at every cut.
                let mut ordered_region: Vec<_> = region.iter().copied().collect();
                ordered_region.sort_unstable_by(|&a, &b| {
                    self.nodes[a]
                        .abundance
                        .total_cmp(&self.nodes[b].abundance)
                        .then_with(|| a.cmp(&b))
                });
                let mut cuts: Vec<_> = ordered_region
                    .iter()
                    .map(|&i| self.nodes[i].abundance)
                    .filter(|a| *a >= 1.0 && *a < beta * seed.coverage)
                    .collect();
                cuts.dedup();
                let protected: HashSet<_> = seed.handles.iter().map(|h| h / 2).collect();
                let mut removed = HashSet::new();
                let mut eligible = 0;
                let mut best = seed.clone();
                for cutoff in cuts {
                    // Coverage is refined on newly compacted seed paths every step.
                    if cutoff >= beta * best.coverage {
                        break;
                    }
                    while let Some(&id) = ordered_region.get(eligible) {
                        let abundance = self.nodes[id].abundance;
                        // NaNs never passed the old <= comparison; skip them
                        // rather than letting a negative NaN stop this cursor.
                        if abundance.is_nan() {
                            eligible += 1;
                            continue;
                        }
                        if abundance > cutoff {
                            break;
                        }
                        eligible += 1;
                        if !protected.contains(&id) {
                            removed.insert(id);
                        }
                    }
                    let admitted = |id| self.active[id] && !removed.contains(&id);
                    let unique_neighbor = |h, dir| self.unique_neighbor_where(h, dir, admitted);
                    let has_neighbor = |h, dir| self.has_neighbor_where(h, dir, admitted);
                    let mut handles = seed.handles.clone();
                    let mut seen: HashSet<_> = handles.iter().map(|h| h / 2).collect();
                    let mut left = Vec::new();
                    let mut leftmost = handles[0];
                    while let Some(h) = unique_neighbor(leftmost, Direction::Incoming) {
                        if !region.contains(&(h / 2))
                            || !seen.insert(h / 2)
                            || unique_neighbor(h, Direction::Outgoing).is_none()
                        {
                            break;
                        }
                        left.push(h);
                        leftmost = h;
                    }
                    if !left.is_empty() {
                        left.reverse();
                        left.extend(handles);
                        handles = left;
                    }
                    while let Some(h) =
                        unique_neighbor(*handles.last().unwrap(), Direction::Outgoing)
                    {
                        if !region.contains(&(h / 2))
                            || !seen.insert(h / 2)
                            || unique_neighbor(h, Direction::Incoming).is_none()
                        {
                            break;
                        }
                        handles.push(h);
                    }
                    // A locally removed branch can close a circle without adding
                    // a node to the seed, so closure is assessed separately from
                    // extension length. Require the exact oriented handle.
                    let first = handles[0];
                    let last = *handles.last().unwrap();
                    let circular = unique_neighbor(last, Direction::Outgoing) == Some(first)
                        && unique_neighbor(first, Direction::Incoming) == Some(last);
                    let mut candidate = self.make_path(handles, circular, &self.active);
                    // Endpoint metadata belongs to this filtered view, rather than
                    // the original topology that still includes removed branches.
                    candidate.extend_left = !circular && !has_neighbor(first, Direction::Incoming);
                    candidate.extend_right = !circular && !has_neighbor(last, Direction::Outgoing);
                    if candidate.handles.len() > best.handles.len()
                        || (candidate.handles.len() == best.handles.len()
                            && ((candidate.circular && !best.circular)
                                || (candidate.extend_left && !best.extend_left)
                                || (candidate.extend_right && !best.extend_right)))
                    {
                        best = candidate;
                    }
                }
                (best.handles.len() > seed.handles.len()
                    || best.circular != seed.circular
                    || best.extend_left != seed.extend_left
                    || best.extend_right != seed.extend_right)
                    .then_some(best)
            })
            .collect();
        let mut result = extensions;
        // Preserve every baseline path with unique nodes (including low depth).
        let covered: HashSet<_> = result
            .iter()
            .flat_map(|p| p.handles.iter().map(|h| h / 2))
            .collect();
        result.extend(
            baseline
                .into_iter()
                .filter(|p| p.handles.iter().any(|h| !covered.contains(&(h / 2)))),
        );
        let mut unique = HashSet::new();
        result.retain(|p| unique.insert(path_key(p)));
        result.sort_by(|a, b| {
            b.tokens
                .len()
                .cmp(&a.tokens.len())
                .then_with(|| a.tokens.cmp(&b.tokens))
        });
        result
    }
    pub fn stats(&self, tips: usize, bubbles: usize, paths: usize) -> GraphStats {
        GraphStats {
            k: self.k,
            nodes: self.nodes.len(),
            edges: self.graph.edge_count() / 2,
            retained_nodes: self.active.iter().filter(|b| **b).count(),
            tips_removed: tips,
            bubble_nodes_removed: bubbles,
            paths,
        }
    }
    pub fn key_abundances(&self) -> HashMap<Vec<u64>, f64> {
        self.nodes
            .iter()
            .zip(&self.active)
            .filter(|(_, a)| **a)
            .map(|(n, _)| (n.tokens.clone(), n.abundance))
            .collect()
    }
    pub fn outgoing(&self, handle: usize) -> Vec<usize> {
        self.neighbors(handle, Direction::Outgoing, &self.active)
    }
    /// Inspect ambiguity before coverage filtering. Cleaning changes admission
    /// masks, not this topology; source-thread validation must not mistake a
    /// branch made unique by pruning for an originally unambiguous link.
    pub fn unfiltered_neighbors(&self, handle: usize, direction: Direction) -> Vec<usize> {
        let mut result: Vec<_> = self
            .graph
            .neighbors_directed(NodeIndex::new(handle), direction)
            .map(|node| node.index())
            .collect();
        result.sort_unstable();
        result.dedup();
        result
    }
    pub fn has_unfiltered_branch(&self, handle: usize, direction: Direction) -> bool {
        let mut first = None;
        for node in self
            .graph
            .neighbors_directed(NodeIndex::new(handle), direction)
        {
            match first {
                None => first = Some(node.index()),
                Some(previous) if previous != node.index() => return true,
                _ => {}
            }
        }
        false
    }
    /// Spell a nonempty contiguous handle slice from this graph. Callers that
    /// split a candidate must clear extension flags at the newly cut ends.
    pub fn path_from_handles(&self, handles: Vec<usize>, circular: bool) -> AssemblyPath {
        self.make_path(handles, circular, &self.active)
    }
}
