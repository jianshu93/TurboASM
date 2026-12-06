//! Disk-partitioned base-space recovery, following metaMDBG's deferred-read model.
//!
//! Replay bounded sketch batches and spool only pairs demanded by final paths.
//! One hash partition at a time retains at most 64 occurrence pointers per pair;
//! raw reads are fetched from the packed store through an 8 MiB worker-local
//! cache. A compact on-disk pointer array supports path-order reconstruction.
//! Resident global state consists of final-path pair keys and pointer offsets,
//! never every source sequence, sketch, or base-space support fragment.
//! Each path first solves its complete anchor-strand chain by dynamic
//! programming, including circular closure, then performs at most 20-read POA
//! for each selected orientation. A local high-context choice cannot trap a
//! later step. If the initial first-64 reservoir lacks a compatible chain, raw
//! pointer partitions are replayed for that failed path, retaining the best
//! context and up to 64 observations for each exact strand transition per step.
//!
//! Like ToBasespace2/ReadPartitionner, expensive base-space materialization is
//! deferred until selected source observations are needed. This implementation
//! partitions occurrence pointers rather than duplicating complete reads into
//! contig partitions. Final contig sequences and pair-offset metadata are resident;
//! the graph topology can be released by the caller before base-space recovery.
//! The occurrence-partition guard is separate from graph memory and asks for
//! more partitions when a shard exceeds its bounded workspace.
//!
//! Strict entry points reject missing observations or incompatible strand chains.
//! The source-split entry point instead retains maximal compatible observed runs
//! after uncapped recovery, reports every omitted interval and circular downgrade,
//! and carries exact parent token bounds. It never pads a gap or reconnects runs.
//! IO, compressed-spool checksums, malformed pointers, and consensus failures are
//! fatal in both modes. Linear pieces shorter than graph k explicitly carry no
//! complete graph handles; a valid short closed circle is not a partial node.

use crate::consensus::MAX_FRAGMENT_BASES;
use crate::dedup::ContigRecord;
use crate::graph::AssemblyPath;
use crate::minimizer::{Minimizer, hash64};
use crate::reconstruct::{
    CONTEXT_RADIUS, Fragment, MAX_OCCURRENCES, compressed, context_score, oriented_fragment,
    pair_key, select_fragment_consensus_policy,
};
use crate::store::ReadStore;
use crate::strand::{ConsistentRun, StrandEdge, choose_consistent_edges, choose_consistent_runs};
use anyhow::{Context, Result, ensure};
use flate2::{Compression, read::MultiGzDecoder, write::GzEncoder};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// One final source-supported piece. Bounds are zero-based half-open token
/// coordinates in the parent; circle-derived pieces use unrolled coordinates.
#[derive(Clone, Debug)]
pub struct ReconstructedPiece {
    pub contig: ContigRecord,
    pub path: AssemblyPath,
    pub original_path: usize,
    pub source_token_start: usize,
    pub source_token_end: usize,
    pub partial_graph_node: bool,
}
#[derive(Clone, Debug, Serialize)]
pub struct ReconstructionDiagnostic {
    pub original_path: usize,
    pub source_token_start: usize,
    pub source_token_end: usize,
    pub kind: String,
    pub reason: String,
}
#[derive(Debug, Default)]
pub struct ReconstructionResult {
    pub pieces: Vec<ReconstructedPiece>,
    pub diagnostics: Vec<ReconstructionDiagnostic>,
}

const RECORD_BYTES: usize = 42 + 16 * CONTEXT_RADIUS;
const READ_CACHE_BYTES: usize = 8 * 1024 * 1024;
const SPOOL_TARGET_BYTES: usize = 8 * 1024 * 1024;

/// Conservative automatic partition count from the admitted minimizer volume.
///
/// Only demanded pairs are actually spooled, so all minimizers form an upper
/// estimate. Half the guarded partition workspace is used as the target to
/// allow uneven hashing. The graph's partition count is a lower bound. Extremely
/// dense inputs can reach the 5000-partition limit; the runtime guard still
/// returns an actionable error if a shard does not fit.
pub fn recommended_partitions(
    minimizers: usize,
    graph_partitions: usize,
    batch_bytes: usize,
) -> usize {
    let budget = batch_bytes.saturating_mul(32).max(16 * 1024 * 1024);
    // Match the occurrence estimate plus worst-case one map key per occurrence.
    let estimated = minimizers.saturating_mul(RECORD_BYTES + 352);
    let needed = estimated.div_ceil((budget / 2).max(1)).max(1);
    needed
        .checked_next_power_of_two()
        .unwrap_or(5000)
        .max(graph_partitions)
        .clamp(1, 5000)
}

#[derive(Clone)]
struct Observation {
    tokens: [u64; 2],
    read: usize,
    anchors: [Minimizer; 2],
    left: Vec<u64>,
    right: Vec<u64>,
}

impl Observation {
    fn key(&self) -> (u64, u64) {
        pair_key(self.tokens[0], self.tokens[1])
    }

    fn write(&self, writer: &mut impl Write) -> Result<()> {
        for token in self.tokens {
            writer.write_all(&token.to_le_bytes())?;
        }
        writer.write_all(&(self.read as u64).to_le_bytes())?;
        for anchor in self.anchors {
            writer.write_all(&anchor.start.to_le_bytes())?;
            writer.write_all(&anchor.end.to_le_bytes())?;
        }
        writer.write_all(&[self.left.len() as u8, self.right.len() as u8])?;
        for context in [&self.left, &self.right] {
            for i in 0..CONTEXT_RADIUS {
                writer.write_all(&context.get(i).copied().unwrap_or(0).to_le_bytes())?;
            }
        }
        Ok(())
    }

    fn read(reader: &mut impl Read) -> Result<Option<Self>> {
        let mut data = [0u8; RECORD_BYTES];
        if reader.read(&mut data[..1])? == 0 {
            return Ok(None);
        }
        reader
            .read_exact(&mut data[1..])
            .context("truncated reconstruction pointer record")?;
        let u64_at = |i| u64::from_le_bytes(data[i..i + 8].try_into().unwrap());
        let u32_at = |i| u32::from_le_bytes(data[i..i + 4].try_into().unwrap());
        let tokens = [u64_at(0), u64_at(8)];
        let read =
            usize::try_from(u64_at(16)).context("source read ID exceeds addressable memory")?;
        let left_n = data[40] as usize;
        let right_n = data[41] as usize;
        ensure!(
            left_n <= CONTEXT_RADIUS && right_n <= CONTEXT_RADIUS,
            "invalid reconstruction pointer context"
        );
        let left = (0..left_n).map(|i| u64_at(42 + i * 8)).collect();
        let right = (0..right_n)
            .map(|i| u64_at(42 + CONTEXT_RADIUS * 8 + i * 8))
            .collect();
        Ok(Some(Self {
            tokens,
            read,
            anchors: [
                Minimizer {
                    token: tokens[0],
                    start: u32_at(24),
                    end: u32_at(28),
                },
                Minimizer {
                    token: tokens[1],
                    start: u32_at(32),
                    end: u32_at(36),
                },
            ],
            left,
            right,
        }))
    }

    fn context(&self, path: &AssemblyPath, position: usize, reverse: bool) -> (usize, usize) {
        let mut segment: Vec<_> = self
            .left
            .iter()
            .rev()
            .map(|&token| Minimizer {
                token,
                start: 0,
                end: 1,
            })
            .collect();
        let pair = segment.len();
        segment.extend_from_slice(&self.anchors);
        segment.extend(self.right.iter().map(|&token| Minimizer {
            token,
            start: 0,
            end: 1,
        }));
        context_score(path, position, &segment, pair, reverse)
    }
}

struct Spools {
    paths: Vec<PathBuf>,
    buffers: Vec<Vec<u8>>,
    buffer_bytes: usize,
}

impl Spools {
    fn new(dir: &Path, count: usize) -> Self {
        // Buffers outlive file handles. Random partition assignment must not
        // turn every cache miss into an open/flush of a single 170-byte record.
        let buffer_bytes = (SPOOL_TARGET_BYTES / count).clamp(4096, 32 * 1024);
        Self {
            paths: (0..count)
                .map(|i| dir.join(format!("pairs-{i:05}.bin.gz")))
                .collect(),
            buffers: (0..count)
                .map(|_| Vec::with_capacity(buffer_bytes))
                .collect(),
            buffer_bytes,
        }
    }
    fn flush(&mut self, part: usize) -> Result<()> {
        if self.buffers[part].is_empty() {
            return Ok(());
        }
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.paths[part])?;
        // Independent gzip members allow bounded append buffers without an
        // open compressor per partition. Replay decodes concatenated members;
        // selected pointers remain uncompressed for positional access.
        let mut compressed = GzEncoder::new(file, Compression::fast());
        compressed.write_all(&self.buffers[part])?;
        compressed.finish()?;
        self.buffers[part].clear();
        Ok(())
    }
    fn write(&mut self, part: usize, value: &Observation) -> Result<()> {
        // Flush before appending to avoid Vec doubling its reserved capacity.
        if self.buffers[part].len() + RECORD_BYTES > self.buffer_bytes {
            self.flush(part)?;
        }
        value.write(&mut self.buffers[part])
    }
    fn finish(mut self) -> Result<Vec<PathBuf>> {
        for part in 0..self.paths.len() {
            self.flush(part)?;
        }
        Ok(self.paths)
    }
}

const EMPTY_CACHE_SLOT: usize = usize::MAX;

struct CachedRead {
    id: usize,
    sequence: Vec<u8>,
    previous: usize,
    next: usize,
}

/// Safe slot indices form an intrusive LRU list. Hits update at most three
/// entries, rather than scanning every cached read with VecDeque::retain.
struct ReadCache<'a> {
    store: &'a ReadStore,
    index: HashMap<usize, usize>,
    slots: Vec<Option<CachedRead>>,
    free: Vec<usize>,
    first: usize,
    last: usize,
    bytes: usize,
    limit: usize,
}
impl<'a> ReadCache<'a> {
    fn new(store: &'a ReadStore) -> Self {
        Self::with_limit(store, READ_CACHE_BYTES)
    }

    fn with_limit(store: &'a ReadStore, limit: usize) -> Self {
        Self {
            store,
            index: HashMap::new(),
            slots: Vec::new(),
            free: Vec::new(),
            first: EMPTY_CACHE_SLOT,
            last: EMPTY_CACHE_SLOT,
            bytes: 0,
            limit,
        }
    }

    fn detach(&mut self, slot: usize) {
        let entry = self.slots[slot].as_ref().unwrap();
        let (previous, next) = (entry.previous, entry.next);
        if previous == EMPTY_CACHE_SLOT {
            self.first = next;
        } else {
            self.slots[previous].as_mut().unwrap().next = next;
        }
        if next == EMPTY_CACHE_SLOT {
            self.last = previous;
        } else {
            self.slots[next].as_mut().unwrap().previous = previous;
        }
    }

    fn append(&mut self, slot: usize) {
        if self.last == EMPTY_CACHE_SLOT {
            self.first = slot;
        } else {
            self.slots[self.last].as_mut().unwrap().next = slot;
        }
        let entry = self.slots[slot].as_mut().unwrap();
        entry.previous = self.last;
        entry.next = EMPTY_CACHE_SLOT;
        self.last = slot;
    }

    fn with_read<T>(&mut self, id: usize, process: impl FnOnce(&[u8]) -> T) -> Result<T> {
        let slot = if let Some(&slot) = self.index.get(&id) {
            if slot != self.last {
                self.detach(slot);
                self.append(slot);
            }
            slot
        } else {
            let (_, sequence) = self.store.get(id)?;
            if sequence.len() > self.limit {
                return Ok(process(&sequence));
            }
            while self.bytes + sequence.len() > self.limit {
                let oldest = self.first;
                self.detach(oldest);
                let entry = self.slots[oldest].take().unwrap();
                self.bytes -= entry.sequence.len();
                self.index.remove(&entry.id);
                self.free.push(oldest);
            }
            self.bytes += sequence.len();
            let slot = self.free.pop().unwrap_or_else(|| {
                self.slots.push(None);
                self.slots.len() - 1
            });
            self.slots[slot] = Some(CachedRead {
                id,
                sequence,
                previous: EMPTY_CACHE_SLOT,
                next: EMPTY_CACHE_SLOT,
            });
            self.index.insert(id, slot);
            self.append(slot);
            slot
        };
        Ok(process(&self.slots[slot].as_ref().unwrap().sequence))
    }
}

#[derive(Clone)]
struct CandidatePointer {
    observation: Observation,
    reverse: bool,
    context: (usize, usize),
    length: usize,
    start_anchor: Vec<u8>,
    end_anchor: Vec<u8>,
}

fn make_candidate(
    observation: &Observation,
    reverse: bool,
    path: &AssemblyPath,
    position: usize,
    cache: &mut ReadCache<'_>,
) -> Result<CandidatePointer> {
    let (start_anchor, end_anchor) = cache.with_read(observation.read, |read| -> Result<_> {
        let [a, b] = observation.anchors;
        ensure!(
            a.start < a.end && a.start < b.start && a.end < b.end && b.end as usize <= read.len(),
            "invalid stored reconstruction coordinates"
        );
        ensure!(
            read[a.start as usize..b.end as usize]
                .iter()
                .all(|b| matches!(b, b'A' | b'C' | b'G' | b'T')),
            "source reconstruction pair crosses an ambiguous base"
        );
        let (start, end) = if reverse {
            (
                crate::io::reverse_complement(&read[b.start as usize..b.end as usize]),
                crate::io::reverse_complement(&read[a.start as usize..a.end as usize]),
            )
        } else {
            (
                read[a.start as usize..a.end as usize].to_vec(),
                read[b.start as usize..b.end as usize].to_vec(),
            )
        };
        Ok((compressed(&start), compressed(&end)))
    })??;
    let length = if reverse {
        observation.anchors[1].end - observation.anchors[0].end
    } else {
        observation.anchors[1].start - observation.anchors[0].start
    } as usize;
    Ok(CandidatePointer {
        context: observation.context(path, position, reverse),
        observation: observation.clone(),
        reverse,
        length,
        start_anchor,
        end_anchor,
    })
}

fn load_step_candidates(
    path: &AssemblyPath,
    position: usize,
    pointers: &mut BufReader<File>,
    offsets: &HashMap<(u64, u64), (u64, usize)>,
    cache: &mut ReadCache<'_>,
    allow_missing: bool,
) -> Result<Vec<CandidatePointer>> {
    let pair = (
        path.tokens[position],
        path.tokens[(position + 1) % path.tokens.len()],
    );
    let Some(&(start, count)) = offsets.get(&pair_key(pair.0, pair.1)) else {
        if allow_missing {
            return Ok(Vec::new());
        }
        anyhow::bail!("missing read-supported pair: {} -> {}", pair.0, pair.1);
    };
    pointers.seek(SeekFrom::Start(start))?;
    let mut candidates = Vec::with_capacity(count);
    for _ in 0..count {
        let observation =
            Observation::read(pointers)?.context("missing selected reconstruction pointer")?;
        for reverse in [false, true] {
            let oriented = if reverse {
                (observation.tokens[1], observation.tokens[0])
            } else {
                (observation.tokens[0], observation.tokens[1])
            };
            if oriented == pair {
                candidates.push(make_candidate(
                    &observation,
                    reverse,
                    path,
                    position,
                    cache,
                )?);
            }
        }
    }
    ensure!(
        allow_missing || !candidates.is_empty(),
        "no oriented read-supported pair candidates"
    );
    Ok(candidates)
}

struct RecoveryGroup {
    start: Vec<u8>,
    end: Vec<u8>,
    best_context: (usize, usize),
    candidates: Vec<CandidatePointer>,
}

/// A failed path gets a fresh context-aware reservoir from ALL its source
/// observations. Each relevant raw partition is replayed once for this path.
/// Late support cannot be hidden by 64 earlier observations of another strand.
fn recover_path_candidates(
    path: &AssemblyPath,
    spool_paths: &[PathBuf],
    cache: &mut ReadCache<'_>,
    allow_missing: bool,
) -> Result<Vec<Vec<CandidatePointer>>> {
    let count = if path.circular {
        path.tokens.len()
    } else {
        path.tokens.len() - 1
    };
    let mut needed: HashMap<(u64, u64), Vec<usize>> = HashMap::new();
    let mut parts = BTreeSet::new();
    for position in 0..count {
        let key = pair_key(
            path.tokens[position],
            path.tokens[(position + 1) % path.tokens.len()],
        );
        needed.entry(key).or_default().push(position);
        parts.insert((hash64(key.0 ^ key.1.rotate_left(31)) % spool_paths.len() as u64) as usize);
    }
    let mut states: Vec<Vec<RecoveryGroup>> = (0..count).map(|_| Vec::new()).collect();
    for part in parts {
        if !spool_paths[part].exists() {
            continue;
        }
        let mut source = MultiGzDecoder::new(BufReader::new(File::open(&spool_paths[part])?));
        while let Some(observation) = Observation::read(&mut source)? {
            let Some(positions) = needed.get(&observation.key()) else {
                continue;
            };
            for &position in positions {
                let pair = (
                    path.tokens[position],
                    path.tokens[(position + 1) % path.tokens.len()],
                );
                for reverse in [false, true] {
                    let oriented = if reverse {
                        (observation.tokens[1], observation.tokens[0])
                    } else {
                        (observation.tokens[0], observation.tokens[1])
                    };
                    if oriented != pair {
                        continue;
                    }
                    let candidate = make_candidate(&observation, reverse, path, position, cache)?;
                    let groups = &mut states[position];
                    let found = groups.iter().position(|g| {
                        g.start == candidate.start_anchor && g.end == candidate.end_anchor
                    });
                    let group = if let Some(index) = found {
                        index
                    } else {
                        ensure!(
                            groups.len() < 4,
                            "recovery found more than four anchor strand transitions"
                        );
                        groups.push(RecoveryGroup {
                            start: candidate.start_anchor.clone(),
                            end: candidate.end_anchor.clone(),
                            best_context: candidate.context,
                            candidates: Vec::new(),
                        });
                        groups.len() - 1
                    };
                    let group = &mut groups[group];
                    if candidate.context > group.best_context {
                        group.best_context = candidate.context;
                        group.candidates.clear();
                    }
                    if candidate.context == group.best_context
                        && group.candidates.len() < MAX_OCCURRENCES
                    {
                        group.candidates.push(candidate);
                    }
                }
            }
        }
    }
    states
        .into_iter()
        .enumerate()
        .map(|(position, groups)| {
            let candidates: Vec<_> = groups.into_iter().flat_map(|g| g.candidates).collect();
            ensure!(
                allow_missing || !candidates.is_empty(),
                "path recovery has no source candidates at step {position}"
            );
            Ok(candidates)
        })
        .collect()
}

fn strand_edges(candidates: &[CandidatePointer]) -> Result<Vec<StrandEdge>> {
    let mut groups: Vec<Vec<&CandidatePointer>> = Vec::new();
    let mut lookup: HashMap<(Vec<u8>, Vec<u8>), usize> = HashMap::new();
    for candidate in candidates {
        let key = (candidate.start_anchor.clone(), candidate.end_anchor.clone());
        let next = groups.len();
        let group = *lookup.entry(key).or_insert(next);
        if group == groups.len() {
            groups.push(Vec::new());
        }
        groups[group].push(candidate);
    }
    ensure!(
        groups.len() <= 4,
        "minimizer pair has more than four anchor orientation groups"
    );
    Ok(groups
        .into_iter()
        .map(|group| {
            let best = group.iter().map(|c| c.context).max().unwrap();
            let support: HashSet<_> = group
                .iter()
                .filter(|c| c.context == best)
                .map(|c| c.observation.read)
                .collect();
            StrandEdge {
                start: group[0].start_anchor.clone(),
                end: group[0].end_anchor.clone(),
                score: (best.0 as i64) * 100 + (best.1 as i64) * 10 + support.len().min(20) as i64,
            }
        })
        .collect())
}

fn consensus_for_group(
    mut candidates: Vec<CandidatePointer>,
    cache: &mut ReadCache<'_>,
    max_reads: usize,
    polish: bool,
    nanopore: bool,
) -> Result<crate::reconstruct::SelectedFragment> {
    ensure!(
        !candidates.is_empty(),
        "selected orientation has no observed support"
    );
    let best = candidates.iter().map(|c| c.context).max().unwrap();
    candidates.retain(|c| c.context == best);
    let mut lengths: Vec<_> = candidates.iter().map(|c| c.length).collect();
    lengths.sort_unstable();
    let median = lengths[lengths.len() / 2];
    if median > MAX_FRAGMENT_BASES {
        candidates.sort_by_key(|c| (c.length.abs_diff(median), c.observation.read));
        candidates.truncate(1);
    } else {
        candidates.retain(|c| c.length <= MAX_FRAGMENT_BASES);
    }
    let mut fragments: Vec<Fragment> = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        let observation = &candidate.observation;
        let fragment = cache.with_read(observation.read, |read| {
            oriented_fragment(
                read,
                observation.read,
                observation.anchors[0],
                observation.anchors[1],
                candidate.reverse,
                candidate.context,
            )
        })?;
        let long_anchor =
            fragment.start_anchor.len().max(fragment.end_anchor.len()) > MAX_FRAGMENT_BASES;
        fragments.push(fragment);
        if long_anchor {
            fragments.truncate(1);
            break;
        }
    }
    select_fragment_consensus_policy(
        fragments,
        max_reads.min(20),
        polish,
        Some(if nanopore { 0.85 } else { 0.95 }),
        if nanopore { 2 } else { 1 },
    )
}

/// Recover final paths with bounded source materialization and disk partitions.
pub fn reconstruct_from_store(
    paths: &[AssemblyPath],
    store: &ReadStore,
    max_consensus_reads: usize,
    polish: bool,
    scratch: &Path,
    partitions: usize,
    batch_bases: usize,
) -> Result<Vec<ContigRecord>> {
    reconstruct_from_store_with_gaps(
        paths,
        store,
        max_consensus_reads,
        polish,
        scratch,
        partitions,
        batch_bases,
        0,
    )
}

/// Nanopore mRead correction changes token adjacency without changing raw
/// bases. Match both requested anchors in the original N-delimited segment,
/// allowing bounded intervening minimizers, and retain their real coordinates.
/// The strand solver still requires a globally compatible chain of intervals.
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_from_store_with_gaps(
    paths: &[AssemblyPath],
    store: &ReadStore,
    max_consensus_reads: usize,
    polish: bool,
    scratch: &Path,
    partitions: usize,
    batch_bases: usize,
    max_intervening: usize,
) -> Result<Vec<ContigRecord>> {
    Ok(reconstruct_impl(
        paths,
        store,
        max_consensus_reads,
        polish,
        scratch,
        partitions,
        batch_bases,
        max_intervening,
        None,
        false,
    )?
    .pieces
    .into_iter()
    .map(|piece| piece.contig)
    .collect())
}

/// Infer the graph k from a nonempty linear parent path when available. Call
/// the explicit at_k variant for isolated circular paths and provenance checks.
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_with_source_splits(
    paths: &[AssemblyPath],
    store: &ReadStore,
    max_consensus_reads: usize,
    polish: bool,
    scratch: &Path,
    partitions: usize,
    batch_bases: usize,
    max_intervening: usize,
) -> Result<ReconstructionResult> {
    let graph_k = paths
        .iter()
        .find(|path| {
            !path.circular && !path.handles.is_empty() && path.tokens.len() >= path.handles.len()
        })
        .map(|path| path.tokens.len() - path.handles.len() + 1);
    reconstruct_impl(
        paths,
        store,
        max_consensus_reads,
        polish,
        scratch,
        partitions,
        batch_bases,
        max_intervening,
        graph_k,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn reconstruct_with_source_splits_at_k(
    paths: &[AssemblyPath],
    store: &ReadStore,
    max_consensus_reads: usize,
    polish: bool,
    scratch: &Path,
    partitions: usize,
    batch_bases: usize,
    max_intervening: usize,
    graph_k: usize,
) -> Result<ReconstructionResult> {
    ensure!(graph_k >= 2, "source-split graph k must be at least two");
    reconstruct_impl(
        paths,
        store,
        max_consensus_reads,
        polish,
        scratch,
        partitions,
        batch_bases,
        max_intervening,
        Some(graph_k),
        true,
    )
}

fn source_piece_path(
    parent: &AssemblyPath,
    run: &ConsistentRun,
    keep_circle: bool,
    graph_k: Option<usize>,
) -> Result<AssemblyPath> {
    if keep_circle || (run.start == 0 && run.end + 1 == parent.tokens.len() && !parent.circular) {
        return Ok(parent.clone());
    }
    let k=graph_k.context("source splitting requires graph k for partial-node provenance; use reconstruct_with_source_splits_at_k")?;
    let tokens: Vec<_> = (run.start..=run.end)
        .map(|i| parent.tokens[i % parent.tokens.len()])
        .collect();
    let mut handles = Vec::new();
    if tokens.len() >= k {
        for position in run.start..run.end + 2 - k {
            let index = if parent.circular {
                position % parent.handles.len().max(1)
            } else {
                position
            };
            handles.push(
                *parent
                    .handles
                    .get(index)
                    .context("source fragment lacks its complete original graph node")?,
            );
        }
    }
    Ok(AssemblyPath {
        handles,
        tokens,
        coverage: parent.coverage,
        circular: false,
        extend_left: !parent.circular && run.start == 0 && parent.extend_left,
        extend_right: !parent.circular && run.end + 1 == parent.tokens.len() && parent.extend_right,
    })
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_impl(
    paths: &[AssemblyPath],
    store: &ReadStore,
    max_consensus_reads: usize,
    polish: bool,
    scratch: &Path,
    partitions: usize,
    batch_bases: usize,
    max_intervening: usize,
    graph_k: Option<usize>,
    allow_splits: bool,
) -> Result<ReconstructionResult> {
    ensure!(
        partitions > 0 && partitions <= 5000 && batch_bases > 0,
        "invalid reconstruction partition/batch settings"
    );
    fs::create_dir_all(scratch)?;
    let temporary = tempfile::Builder::new()
        .prefix("reconstruct-")
        .tempdir_in(scratch)?;
    let mut needed = HashSet::new();
    for path in paths {
        ensure!(
            !path.tokens.is_empty(),
            "empty minimizer reconstruction path"
        );
        ensure!(
            path.circular || path.tokens.len() >= 2,
            "linear reconstruction path requires two anchors"
        );
        for pair in path.tokens.windows(2) {
            needed.insert(pair_key(pair[0], pair[1]));
        }
        if path.circular {
            needed.insert(pair_key(*path.tokens.last().unwrap(), path.tokens[0]));
        }
    }
    if needed.is_empty() {
        return Ok(ReconstructionResult::default());
    }
    let mut spools = Spools::new(temporary.path(), partitions);
    let mut written = 0u64;
    store.for_each_sketch_batch(batch_bases, |batch| {
        for sketch in batch {
            for segment in &sketch.segments {
                for position in 0..segment.len().saturating_sub(1) {
                    let limit = segment
                        .len()
                        .min(position.saturating_add(max_intervening).saturating_add(2));
                    for right_position in position + 1..limit {
                        let pair = [segment[position], segment[right_position]];
                        let key = pair_key(pair[0].token, pair[1].token);
                        if !needed.contains(&key) {
                            continue;
                        }
                        let record = Observation {
                            tokens: [pair[0].token, pair[1].token],
                            read: sketch.read_id,
                            anchors: [pair[0], pair[1]],
                            left: segment[..position]
                                .iter()
                                .rev()
                                .take(CONTEXT_RADIUS)
                                .map(|m| m.token)
                                .collect(),
                            right: segment[right_position + 1..]
                                .iter()
                                .take(CONTEXT_RADIUS)
                                .map(|m| m.token)
                                .collect(),
                        };
                        let part =
                            (hash64(key.0 ^ key.1.rotate_left(31)) % partitions as u64) as usize;
                        spools.write(part, &record)?;
                        written += 1;
                    }
                }
            }
        }
        Ok(())
    })?;
    let spool_paths = spools.finish()?;
    let pointer_path = temporary.path().join("selected-pointers.bin");
    let mut pointer_writer = BufWriter::new(File::create(&pointer_path)?);
    let mut offsets: HashMap<(u64, u64), (u64, usize)> = HashMap::with_capacity(needed.len());
    let mut offset = 0u64;
    let partition_budget = batch_bases.saturating_mul(32).max(16 * 1024 * 1024);
    for (part, path) in spool_paths.iter().enumerate() {
        if !path.exists() {
            continue;
        }
        let mut reader = MultiGzDecoder::new(BufReader::new(File::open(path)?));
        let mut retained: HashMap<(u64, u64), Vec<Observation>> = HashMap::new();
        let mut retained_count = 0usize;
        while let Some(record) = Observation::read(&mut reader)? {
            let observations = retained.entry(record.key()).or_default();
            if observations.len() < MAX_OCCURRENCES {
                observations.push(record);
                retained_count += 1;
                let estimate = retained_count
                    .saturating_mul(RECORD_BYTES + 256)
                    .saturating_add(retained.len().saturating_mul(96));
                ensure!(
                    estimate <= partition_budget,
                    "base-space pointer partition {part} exceeds its {} MiB workspace; increase --partitions (current {partitions}) or --batch-bases",
                    partition_budget / 1024 / 1024
                );
            }
        }
        let mut keys: Vec<_> = retained.keys().copied().collect();
        keys.sort_unstable();
        for key in keys {
            let records = retained.remove(&key).unwrap();
            offsets.insert(key, (offset, records.len()));
            for record in records {
                record.write(&mut pointer_writer)?;
                offset += RECORD_BYTES as u64;
            }
        }
        drop(reader);
        // Keep uncapped source pointers until every path succeeds. A rare
        // failed strand chain may need late observations beyond the first 64.
    }
    pointer_writer.flush()?;
    drop(pointer_writer);
    log::info!(
        "Base-space recovery spooled {written} source occurrences for {} final-path pairs in {partitions} partitions; {} MiB per pointer-partition guard",
        needed.len(),
        partition_budget / 1024 / 1024
    );
    drop(needed);
    let results: Vec<ReconstructionResult> = paths
        .par_iter()
        .enumerate()
        .map(|(number, path)| -> Result<ReconstructionResult> {
            let mut pointers = BufReader::new(File::open(&pointer_path)?);
            let mut cache = ReadCache::new(store);
            let count = if path.circular { path.tokens.len() } else { path.tokens.len() - 1 };
            ensure!(count > 0, "linear path {} lacks an adjacent anchor pair", number + 1);
            let mut steps = Vec::with_capacity(count);
            for position in 0..count {
                let candidates = load_step_candidates(path, position, &mut pointers, &offsets, &mut cache, allow_splits)
                    .with_context(|| format!("path {} pair {position}", number + 1))?;
                steps.push(strand_edges(&candidates)?);
            }
            let mut recovered = None;
            if choose_consistent_edges(&steps, path.circular).is_err() {
                log::warn!("Path {} has no capped strand chain; rescanning all demanded source observations", number + 1);
                let source = recover_path_candidates(path, &spool_paths, &mut cache, allow_splits)
                    .with_context(|| format!("path {} uncapped source recovery", number + 1))?;
                steps = source.iter().map(|candidates| strand_edges(candidates)).collect::<Result<Vec<_>>>()?;
                recovered = Some(source);
            }
            let plan = if allow_splits {
                choose_consistent_runs(&steps, path.circular)?
            } else {
                let choices = choose_consistent_edges(&steps, path.circular)
                    .with_context(|| format!("path {} still has no source-supported strand chain after uncapped recovery", number + 1))?;
                crate::strand::SourceStrandPlan {
                    runs: vec![ConsistentRun { start: 0, end: count, choices }],
                    circular: path.circular,
                }
            };
            let mut result = ReconstructionResult::default();
            if path.circular && !plan.circular {
                result.diagnostics.push(ReconstructionDiagnostic {
                    original_path: number,
                    source_token_start: 0,
                    source_token_end: path.tokens.len(),
                    kind: "circular_downgrade".into(),
                    reason: "No globally closed observed DNA anchor-strand assignment; retained source-supported runs are linear".into(),
                });
            }
            for (position, edges) in steps.iter().enumerate() {
                if edges.is_empty() {
                    result.diagnostics.push(ReconstructionDiagnostic {
                        original_path: number,
                        source_token_start: position,
                        source_token_end: position + 2,
                        kind: "unsupported_interval".into(),
                        reason: "No observed raw interval joins these anchors within the configured source search; no bases were fabricated".into(),
                    });
                }
            }
            for (piece_number, run) in plan.runs.iter().enumerate() {
                let start = run.start % count;
                if !plan.circular && start > 0 && !steps[start - 1].is_empty() {
                    result.diagnostics.push(ReconstructionDiagnostic {
                        original_path: number,
                        source_token_start: start,
                        source_token_end: start + 1,
                        kind: "strand_split".into(),
                        reason: "A maximal observed DNA strand run cannot continue through this canonical anchor; separate contigs retain both orientations".into(),
                    });
                }
                let mut sequence = Vec::new();
                let mut final_anchor = Vec::new();
                for (offset, &choice) in run.choices.iter().enumerate() {
                    let position = (run.start + offset) % count;
                    let edge = &steps[position][choice];
                    let mut candidates = if let Some(source) = &recovered {
                        source[position].clone()
                    } else {
                        load_step_candidates(path, position, &mut pointers, &offsets, &mut cache, allow_splits)?
                    };
                    candidates.retain(|candidate| candidate.start_anchor == edge.start && candidate.end_anchor == edge.end);
                    let selected = consensus_for_group(candidates, &mut cache, max_consensus_reads, polish, max_intervening > 0)
                        .with_context(|| format!("path {} pair {position} selected orientation", number + 1))?;
                    ensure!(selected.compressed_start_anchor == edge.start && selected.compressed_end_anchor == edge.end,
                        "selected consensus changed its anchor orientation");
                    sequence.extend_from_slice(&selected.interval);
                    final_anchor = selected.raw_end_anchor;
                }
                if !plan.circular {
                    sequence.extend_from_slice(&final_anchor);
                }
                let piece_path = source_piece_path(path, run, plan.circular, graph_k)?;
                let partial_graph_node = !piece_path.circular && graph_k.is_some_and(|k| piece_path.tokens.len() < k);
                let source_token_end = if plan.circular { path.tokens.len() } else { run.end + 1 };
                let id = if plan.runs.len() == 1 && result.diagnostics.is_empty() {
                    format!("contig_{:06}", number + 1)
                } else {
                    format!("contig_{:06}_part{:03}", number + 1, piece_number + 1)
                };
                result.pieces.push(ReconstructedPiece {
                    contig: ContigRecord { id, sequence, coverage: path.coverage, circular: plan.circular },
                    path: piece_path,
                    original_path: number,
                    source_token_start: run.start,
                    source_token_end,
                    partial_graph_node,
                });
            }
            if !result.diagnostics.is_empty() {
                log::warn!("Path {} retained {} source-supported pieces with {} diagnostics", number + 1, result.pieces.len(), result.diagnostics.len());
            }
            Ok(result)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut combined = ReconstructionResult::default();
    for result in results {
        combined.pieces.extend(result.pieces);
        combined.diagnostics.extend(result.diagnostics);
    }
    Ok(combined)
}
