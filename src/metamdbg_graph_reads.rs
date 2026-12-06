//! Disk-backed, once-purged native graph reads.
//!
//! The current adapter purges palindromes whenever a graph source is scanned.
//! This isolated store materializes that exact adapter output once, retaining
//! source order, source IDs and empty reads. Replays widen native u32 tokens to
//! the existing u64 GraphSketchSource API without accessing DNA/coordinates or
//! purging again. Pass the pre-purge source to `materialize`; native correction
//! output is already purged and uses `materialize_purged`.
use crate::store::{GraphSketchSource, MetamdbgGraphSource, TokenRead};
use anyhow::{Context, Result, ensure};
use flate2::Crc;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::mem::size_of;
use std::path::{Path, PathBuf};
use tempfile::TempPath;

const MAGIC: &[u8; 8] = b"TASMNGR1";
const HEADER_BYTES: usize = 48;
const TOKEN_BYTES: usize = 4;
const RECORD_BYTES: usize = 16;
const MAX_BATCH_READS: usize = 1024;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct NativeGraphReadStats {
    pub reads: usize,
    pub minimizers: usize,
    pub max_read_minimizers: usize,
    pub first_k: usize,
    pub purge_last_k: usize,
    pub token_bytes: usize,
    pub disk_bytes: u64,
    /// CRC32 over ordered read-ID/count/token records; corruption detection,
    /// not a cryptographic proof that two arbitrary token streams are equal.
    pub ordered_body_crc32: u32,
}

pub struct NativeGraphReadStore {
    path: GraphReadPath,
    stats: NativeGraphReadStats,
}

enum GraphReadPath {
    Temporary(TempPath),
    Retained(PathBuf),
}
impl AsRef<Path> for GraphReadPath {
    fn as_ref(&self) -> &Path {
        match self {
            Self::Temporary(path) => path.as_ref(),
            Self::Retained(path) => path.as_path(),
        }
    }
}

impl NativeGraphReadStore {
    /// Validate a retained graph source without taking ownership or copying
    /// its data. Every frame, count, header and ordered-body CRC is checked.
    pub fn reopen_retained(
        path: &Path,
        stats: &NativeGraphReadStats,
        batch_bytes: usize,
    ) -> Result<Self> {
        let store = Self {
            path: GraphReadPath::Retained(path.to_owned()),
            stats: stats.clone(),
        };
        store.for_each_graph_batch(batch_bytes, |_| Ok(()))?;
        Ok(store)
    }
    /// Invoke the existing native palindrome adapter once and save its output.
    /// Native MinimizerType is u32; reject wider tokens instead of truncating.
    pub fn materialize(
        source: &impl GraphSketchSource,
        first_k: usize,
        purge_last_k: usize,
        scratch: &Path,
        batch_bytes: usize,
    ) -> Result<Self> {
        let purged = MetamdbgGraphSource::new(source, first_k, purge_last_k);
        Self::materialize_purged(&purged, first_k, purge_last_k, scratch, batch_bytes)
    }

    /// Store a source whose native palindrome purge has already completed.
    pub fn materialize_purged(
        source: &impl GraphSketchSource,
        first_k: usize,
        purge_last_k: usize,
        scratch: &Path,
        batch_bytes: usize,
    ) -> Result<Self> {
        ensure!(
            first_k > 0 && batch_bytes > 0,
            "native graph-read k/batch budget must be positive"
        );
        std::fs::create_dir_all(scratch)?;
        let mut file = tempfile::Builder::new()
            .prefix("native-graph-reads-")
            .tempfile_in(scratch)?;
        let mut stats = NativeGraphReadStats {
            reads: 0,
            minimizers: 0,
            max_read_minimizers: 0,
            first_k,
            purge_last_k,
            token_bytes: TOKEN_BYTES,
            disk_bytes: 0,
            ordered_body_crc32: 0,
        };
        let mut crc = Crc::new();
        let mut frame = Vec::new();
        {
            let mut writer = BufWriter::with_capacity(64 * 1024, file.as_file_mut());
            writer.write_all(&[0u8; HEADER_BYTES])?;
            source.for_each_graph_batch(batch_bytes,|batch|{
                for read in batch {
                    ensure!(read.segments.len()<=1,"native palindrome adapter emitted multiple segments");
                    let tokens=read.segments.first().map_or(&[][..],Vec::as_slice);
                    let size=decoded_record_bytes(tokens.len())?;
                    ensure!(size<=batch_bytes,"native graph read {} needs {size} decoded bytes, exceeding replay budget {batch_bytes}",read.read_id);
                    frame.clear();
                    let encoded=TOKEN_BYTES.checked_mul(tokens.len()).and_then(|n|n.checked_add(RECORD_BYTES)).context("native graph record size overflow")?;
                    frame.try_reserve_exact(encoded)?;
                    frame.extend_from_slice(&u64::try_from(read.read_id)?.to_le_bytes());
                    frame.extend_from_slice(&u64::try_from(tokens.len())?.to_le_bytes());
                    for &token in tokens {
                        let token=u32::try_from(token).with_context(||format!("native graph read {} has token {token} outside the u32 MinimizerType range",read.read_id))?;
                        frame.extend_from_slice(&token.to_le_bytes());
                    }
                    writer.write_all(&frame)?;crc.update(&frame);
                    stats.reads=stats.reads.checked_add(1).context("native graph read count overflow")?;
                    stats.minimizers=stats.minimizers.checked_add(tokens.len()).context("native graph minimizer count overflow")?;
                    stats.max_read_minimizers=stats.max_read_minimizers.max(tokens.len());
                }
                Ok(())
            })?;
            stats.ordered_body_crc32 = crc.sum();
            stats.disk_bytes = encoded_file_bytes(stats.reads, stats.minimizers)?;
            writer.flush()?;
            writer.seek(SeekFrom::Start(0))?;
            writer.write_all(&header(&stats)?)?;
            writer.flush()?;
        }
        ensure!(
            file.as_file().metadata()?.len() == stats.disk_bytes,
            "native graph-read serialization size mismatch"
        );
        let (handle, path) = file.into_parts();
        drop(handle);
        Ok(Self {
            path: GraphReadPath::Temporary(path),
            stats,
        })
    }
    pub fn len(&self) -> usize {
        self.stats.reads
    }
    pub fn is_empty(&self) -> bool {
        self.stats.reads == 0
    }
    pub fn minimizer_count(&self) -> usize {
        self.stats.minimizers
    }
    pub fn path(&self) -> &Path {
        self.path.as_ref()
    }
    pub fn stats(&self) -> &NativeGraphReadStats {
        &self.stats
    }
}

fn decoded_record_bytes(tokens: usize) -> Result<usize> {
    let payload = tokens
        .checked_mul(size_of::<u64>())
        .context("native graph decoded payload overflow")?;
    size_of::<TokenRead>()
        .checked_add(if tokens == 0 {
            0
        } else {
            size_of::<Vec<u64>>()
        })
        .and_then(|n| n.checked_add(payload))
        .context("native graph decoded record overflow")
}
fn encoded_file_bytes(reads: usize, tokens: usize) -> Result<u64> {
    let records = u64::try_from(reads)?
        .checked_mul(RECORD_BYTES as u64)
        .context("native graph record bytes overflow")?;
    let payload = u64::try_from(tokens)?
        .checked_mul(TOKEN_BYTES as u64)
        .context("native graph token bytes overflow")?;
    (HEADER_BYTES as u64)
        .checked_add(records)
        .and_then(|n| n.checked_add(payload))
        .context("native graph file size overflow")
}
fn header(stats: &NativeGraphReadStats) -> Result<[u8; HEADER_BYTES]> {
    let mut bytes = [0u8; HEADER_BYTES];
    bytes[..8].copy_from_slice(MAGIC);
    for (offset, value) in [
        (8, stats.first_k),
        (16, stats.purge_last_k),
        (24, stats.reads),
        (32, stats.minimizers),
    ] {
        bytes[offset..offset + 8].copy_from_slice(&u64::try_from(value)?.to_le_bytes());
    }
    bytes[40..44].copy_from_slice(&stats.ordered_body_crc32.to_le_bytes());
    bytes[44..48].copy_from_slice(&(TOKEN_BYTES as u32).to_le_bytes());
    Ok(bytes)
}

impl GraphSketchSource for NativeGraphReadStore {
    fn graph_token_bytes(&self) -> usize {
        TOKEN_BYTES
    }

    fn for_each_graph_batch(
        &self,
        batch_bytes: usize,
        mut callback: impl FnMut(&[TokenRead]) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            batch_bytes > 0,
            "native graph replay budget must be positive"
        );
        let file = File::open(&self.path).context("open materialized native graph reads")?;
        ensure!(
            file.metadata()?.len() == self.stats.disk_bytes,
            "materialized native graph-read file is truncated or has trailing bytes"
        );
        let mut reader = BufReader::with_capacity(64 * 1024, file);
        let mut stored_header = [0u8; HEADER_BYTES];
        reader
            .read_exact(&mut stored_header)
            .context("read native graph-read header")?;
        ensure!(
            stored_header == header(&self.stats)?,
            "materialized native graph-read header differs from its recorded metadata"
        );
        let mut crc = Crc::new();
        let mut tokens_seen = 0usize;
        let mut max_tokens_seen = 0usize;
        let mut batch = Vec::new();
        let mut used = 0usize;
        let mut payload = Vec::new();
        for record in 0..self.stats.reads {
            let mut prefix = [0u8; RECORD_BYTES];
            reader
                .read_exact(&mut prefix)
                .with_context(|| format!("read native graph record {record} header"))?;
            crc.update(&prefix);
            let read_id = usize::try_from(u64::from_le_bytes(prefix[..8].try_into().unwrap()))?;
            let count = usize::try_from(u64::from_le_bytes(prefix[8..].try_into().unwrap()))?;
            ensure!(
                count <= self.stats.max_read_minimizers
                    && count <= self.stats.minimizers - tokens_seen,
                "native graph record {record} token count exceeds its materialized bounds"
            );
            let bytes = decoded_record_bytes(count)?;
            ensure!(
                bytes <= batch_bytes,
                "native graph read {read_id} needs {bytes} decoded bytes, exceeding replay budget {batch_bytes}"
            );
            if !batch.is_empty() && (used > batch_bytes - bytes || batch.len() >= MAX_BATCH_READS) {
                callback(&batch)?;
                batch.clear();
                used = 0;
            }
            let encoded = count
                .checked_mul(TOKEN_BYTES)
                .context("native graph replay payload overflow")?;
            payload.resize(encoded, 0);
            reader
                .read_exact(&mut payload)
                .with_context(|| format!("read native graph record {record} tokens"))?;
            crc.update(&payload);
            tokens_seen += count;
            max_tokens_seen = max_tokens_seen.max(count);
            let tokens: Vec<u64> = payload
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u64::from(u32::from_le_bytes(*b)))
                .collect();
            batch.push(TokenRead {
                read_id,
                segments: if tokens.is_empty() {
                    Vec::new()
                } else {
                    vec![tokens]
                },
            });
            used += bytes;
        }
        ensure!(
            tokens_seen == self.stats.minimizers,
            "materialized native graph token total differs"
        );
        ensure!(
            max_tokens_seen == self.stats.max_read_minimizers,
            "materialized native graph maximum read size differs"
        );
        ensure!(
            crc.sum() == self.stats.ordered_body_crc32,
            "materialized native graph-read ordered-body CRC32 mismatch"
        );
        let mut trailing = [0u8; 1];
        ensure!(
            reader.read(&mut trailing)? == 0,
            "trailing native graph-read payload"
        );
        if !batch.is_empty() {
            callback(&batch)?;
        }
        Ok(())
    }
}
