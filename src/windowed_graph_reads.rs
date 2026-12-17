//! Segmented graph sketches for windowed, ntHash and Murmur3 selectors.
//! Version two preserves N boundaries and uses checked 32/64-bit tokens;
//! historical native caches are never reinterpreted. The codec stores ordered
//! tokens; selector identity is checked by the retained source-store metadata.
use crate::{
    metamdbg_graph_reads::NativeGraphReadStats,
    store::{GraphSketchSource, MetamdbgGraphSource, TokenRead},
};
use anyhow::{Context, Result, ensure};
use flate2::Crc;
use std::{
    fs::File,
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    mem::size_of,
    path::{Path, PathBuf},
};
use tempfile::TempPath;
const MAGIC: &[u8; 8] = b"TASMNGR2";
const HEADER: usize = 48;
const PREFIX: usize = 24;
enum OwnedPath {
    Temporary(TempPath),
    Retained(PathBuf),
}
impl AsRef<Path> for OwnedPath {
    fn as_ref(&self) -> &Path {
        match self {
            Self::Temporary(p) => p.as_ref(),
            Self::Retained(p) => p,
        }
    }
}
pub struct WindowedGraphReadStore {
    path: OwnedPath,
    stats: NativeGraphReadStats,
}
/// A bounded record-count guard supplements the decoded-byte budget. Larger
/// worker pools can expose more independent reads without an unbounded queue.
fn graph_replay_read_cap(workers: usize, budget: usize) -> usize {
    workers
        .max(1)
        .div_ceil(8)
        .saturating_mul(1024)
        .min(32768)
        .min((budget / size_of::<TokenRead>()).max(1))
}

fn decoded(tokens: usize, segments: usize) -> Result<usize> {
    tokens
        .checked_mul(size_of::<u64>())
        .and_then(|v| {
            segments
                .checked_mul(size_of::<Vec<u64>>())
                .and_then(|s| v.checked_add(s))
        })
        .and_then(|v| v.checked_add(size_of::<TokenRead>()))
        .context("windowed graph decoded-size overflow")
}
fn header(s: &NativeGraphReadStats) -> Result<[u8; HEADER]> {
    ensure!(
        matches!(s.token_bytes, 4 | 8),
        "unsupported windowed token width"
    );
    let mut b = [0; HEADER];
    b[..8].copy_from_slice(MAGIC);
    for (offset, value) in [
        (8, s.first_k),
        (16, s.purge_last_k),
        (24, s.reads),
        (32, s.minimizers),
    ] {
        b[offset..offset + 8].copy_from_slice(&u64::try_from(value)?.to_le_bytes());
    }
    b[40..44].copy_from_slice(&s.ordered_body_crc32.to_le_bytes());
    b[44..48].copy_from_slice(&(s.token_bytes as u32).to_le_bytes());
    Ok(b)
}
impl WindowedGraphReadStore {
    pub fn materialize(
        source: &impl GraphSketchSource,
        first: usize,
        last: usize,
        scratch: &Path,
        batch: usize,
        width: usize,
    ) -> Result<Self> {
        Self::materialize_purged(
            &MetamdbgGraphSource::segmented(source, first, last),
            first,
            last,
            scratch,
            batch,
            width,
        )
    }
    pub fn materialize_purged(
        source: &impl GraphSketchSource,
        first: usize,
        last: usize,
        scratch: &Path,
        batch: usize,
        width: usize,
    ) -> Result<Self> {
        ensure!(
            first > 0 && batch > 0 && matches!(width, 4 | 8),
            "invalid windowed graph-store bounds"
        );
        std::fs::create_dir_all(scratch)?;
        let mut file = tempfile::Builder::new()
            .prefix("windowed-graph-reads-")
            .tempfile_in(scratch)?;
        let mut stats = NativeGraphReadStats {
            reads: 0,
            minimizers: 0,
            max_read_minimizers: 0,
            first_k: first,
            purge_last_k: last,
            token_bytes: width,
            disk_bytes: 0,
            ordered_body_crc32: 0,
        };
        let mut crc = Crc::new();
        let mut frame = Vec::new();
        let mut previous = None;
        {
            let mut out = BufWriter::with_capacity(65536, file.as_file_mut());
            out.write_all(&[0; HEADER])?;
            source.for_each_graph_batch(batch, |reads| {
                for read in reads {
                    ensure!(
                        previous.is_none_or(|p| read.read_id > p),
                        "windowed graph source IDs must increase"
                    );
                    previous = Some(read.read_id);
                    let segments: Vec<_> = read.segments.iter().filter(|s| !s.is_empty()).collect();
                    let count = segments
                        .iter()
                        .try_fold(0usize, |n, s| n.checked_add(s.len()))
                        .context("windowed token-count overflow")?;
                    ensure!(
                        decoded(count, segments.len())? <= batch,
                        "one segmented graph read exceeds replay budget"
                    );
                    frame.clear();
                    let bytes = count
                        .checked_mul(width)
                        .and_then(|n| segments.len().checked_mul(8).and_then(|s| n.checked_add(s)))
                        .and_then(|n| n.checked_add(PREFIX))
                        .context("windowed frame overflow")?;
                    frame.try_reserve_exact(bytes)?;
                    for n in [read.read_id, count, segments.len()] {
                        frame.extend_from_slice(&u64::try_from(n)?.to_le_bytes());
                    }
                    for s in &segments {
                        frame.extend_from_slice(&u64::try_from(s.len())?.to_le_bytes());
                    }
                    for segment in segments {
                        for &token in segment {
                            if width == 4 {
                                frame.extend_from_slice(
                                    &u32::try_from(token)
                                        .context("windowed token exceeds configured 32-bit width")?
                                        .to_le_bytes(),
                                );
                            } else {
                                frame.extend_from_slice(&token.to_le_bytes());
                            }
                        }
                    }
                    out.write_all(&frame)?;
                    crc.update(&frame);
                    stats.reads = stats
                        .reads
                        .checked_add(1)
                        .context("graph read-count overflow")?;
                    stats.minimizers = stats
                        .minimizers
                        .checked_add(count)
                        .context("graph token total overflow")?;
                    stats.max_read_minimizers = stats.max_read_minimizers.max(count);
                }
                Ok(())
            })?;
            out.flush()?;
            stats.disk_bytes = out.stream_position()?;
            stats.ordered_body_crc32 = crc.sum();
            out.seek(SeekFrom::Start(0))?;
            out.write_all(&header(&stats)?)?;
            out.flush()?;
        }
        ensure!(
            file.as_file().metadata()?.len() == stats.disk_bytes,
            "windowed graph serialization size mismatch"
        );
        let (handle, path) = file.into_parts();
        drop(handle);
        Ok(Self {
            path: OwnedPath::Temporary(path),
            stats,
        })
    }
    pub fn reopen_retained(
        path: &Path,
        stats: &NativeGraphReadStats,
        batch: usize,
    ) -> Result<Self> {
        let store = Self {
            path: OwnedPath::Retained(path.to_owned()),
            stats: stats.clone(),
        };
        store.for_each_graph_batch(batch, |_| Ok(()))?;
        Ok(store)
    }
    pub fn path(&self) -> &Path {
        self.path.as_ref()
    }
    pub fn stats(&self) -> &NativeGraphReadStats {
        &self.stats
    }
}
impl GraphSketchSource for WindowedGraphReadStore {
    fn graph_token_bytes(&self) -> usize {
        self.stats.token_bytes
    }

    fn for_each_graph_batch(
        &self,
        budget: usize,
        mut callback: impl FnMut(&[TokenRead]) -> Result<()>,
    ) -> Result<()> {
        ensure!(budget > 0, "windowed replay needs positive batch budget");
        let f = File::open(&self.path)?;
        ensure!(
            f.metadata()?.len() == self.stats.disk_bytes,
            "windowed graph cache is truncated or has trailing bytes"
        );
        let mut input = BufReader::with_capacity(65536, f);
        let mut h = [0; HEADER];
        input.read_exact(&mut h)?;
        ensure!(
            h == header(&self.stats)?,
            "windowed graph profile/header mismatch; rebuild old sketches"
        );
        let mut crc = Crc::new();
        let (mut seen, mut maximum, mut used) = (0usize, 0usize, 0usize);
        let read_cap = graph_replay_read_cap(rayon::current_num_threads(), budget);
        let mut batch = Vec::new();
        let mut payload = Vec::new();
        let mut previous = None;
        for _ in 0..self.stats.reads {
            let mut p = [0; PREFIX];
            input.read_exact(&mut p)?;
            crc.update(&p);
            let id = usize::try_from(u64::from_le_bytes(p[..8].try_into().unwrap()))?;
            let count = usize::try_from(u64::from_le_bytes(p[8..16].try_into().unwrap()))?;
            let n = usize::try_from(u64::from_le_bytes(p[16..].try_into().unwrap()))?;
            ensure!(
                previous.is_none_or(|p| id > p),
                "windowed graph IDs are not in source order"
            );
            previous = Some(id);
            ensure!(
                count <= self.stats.max_read_minimizers
                    && count <= self.stats.minimizers.saturating_sub(seen)
                    && n <= count
                    && ((count == 0) == (n == 0)),
                "windowed graph record exceeds metadata bounds"
            );
            let bytes = decoded(count, n)?;
            // Scheduling may request a smaller adaptive budget than the one
            // used to materialize this valid cache. Keep an oversized read on
            // its own instead of rejecting it or changing its segmentation.
            if !batch.is_empty() && (used > budget.saturating_sub(bytes) || batch.len() >= read_cap)
            {
                callback(&batch)?;
                batch.clear();
                used = 0;
            }
            let mut lengths = Vec::with_capacity(n);
            let mut total = 0usize;
            for _ in 0..n {
                let mut b = [0; 8];
                input.read_exact(&mut b)?;
                crc.update(&b);
                let len = usize::try_from(u64::from_le_bytes(b))?;
                ensure!(
                    len > 0 && len <= count - total,
                    "invalid windowed segment length"
                );
                total += len;
                lengths.push(len);
            }
            ensure!(
                total == count,
                "windowed segment lengths do not sum to token count"
            );
            let encoded = count
                .checked_mul(self.stats.token_bytes)
                .context("windowed payload overflow")?;
            payload.resize(encoded, 0);
            input.read_exact(&mut payload)?;
            crc.update(&payload);
            let mut segments = Vec::with_capacity(n);
            let mut offset = 0;
            for len in lengths {
                let mut tokens = Vec::with_capacity(len);
                for _ in 0..len {
                    let b = &payload[offset..offset + self.stats.token_bytes];
                    tokens.push(if self.stats.token_bytes == 4 {
                        u64::from(u32::from_le_bytes(b.try_into().unwrap()))
                    } else {
                        u64::from_le_bytes(b.try_into().unwrap())
                    });
                    offset += self.stats.token_bytes;
                }
                segments.push(tokens);
            }
            batch.push(TokenRead {
                read_id: id,
                segments,
            });
            used += bytes;
            seen += count;
            maximum = maximum.max(count);
        }
        let mut extra = [0; 1];
        ensure!(
            input.read(&mut extra)? == 0
                && seen == self.stats.minimizers
                && maximum == self.stats.max_read_minimizers
                && crc.sum() == self.stats.ordered_body_crc32,
            "windowed graph totals/CRC32/trailing-data mismatch"
        );
        if !batch.is_empty() {
            callback(&batch)?;
        }
        Ok(())
    }
}
