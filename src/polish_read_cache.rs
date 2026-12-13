//! Bounded decoded source reads for active polishing donor windows.
//!
//! One cache belongs to one source store and one polishing cohort. The mutex
//! covers decoding and span copying only; returned windows own their bytes and
//! no source owner escapes into POA work. There are no Rayon calls under it.
use crate::store::ReadStore;
use anyhow::{Result, ensure};
use hashbrown::HashMap;
use std::mem::size_of;
use std::sync::Mutex;

const MAX_BYTES: usize = 8 * 1024 * 1024;
const MAX_INDEX_ENTRIES: usize = 4096;

struct CachedRead {
    sequence: Box<[u8]>,
    quality: Option<Box<[u8]>>,
    previous: Option<usize>,
    next: Option<usize>,
}

impl CachedRead {
    fn payload_bytes(&self) -> usize {
        self.sequence.len() + self.quality.as_ref().map_or(0, |q| q.len())
    }
}

struct CacheState {
    reads: HashMap<usize, CachedRead>,
    oldest: Option<usize>,
    newest: Option<usize>,
    payload_bytes: usize,
    metadata_bytes: usize,
    max_bytes: usize,
}

impl CacheState {
    fn new(max_bytes: usize) -> Self {
        let max_bytes = max_bytes.min(MAX_BYTES);
        // Reserve a fixed index once. The factor leaves room for SwissTable
        // load-factor/power-of-two rounding and its control bytes, even for a
        // tiny requested budget. Account for its actual allocation below.
        let slots = (max_bytes.saturating_sub(64) / 4 / (size_of::<(usize, CachedRead)>() + 1))
            .min(MAX_INDEX_ENTRIES);
        let mut reads = HashMap::with_capacity(slots);
        if reads.allocation_size() > max_bytes {
            reads = HashMap::new();
        }
        let metadata_bytes = reads.allocation_size();
        Self {
            reads,
            oldest: None,
            newest: None,
            payload_bytes: 0,
            metadata_bytes,
            max_bytes,
        }
    }

    fn clear(&mut self) {
        self.reads.clear();
        self.oldest = None;
        self.newest = None;
        self.payload_bytes = 0;
    }

    fn touch(&mut self, read_id: usize) {
        if self.newest == Some(read_id) {
            return;
        }
        let read = &self.reads[&read_id];
        let (previous, next) = (read.previous, read.next);
        if let Some(id) = previous {
            self.reads.get_mut(&id).unwrap().next = next;
        } else {
            self.oldest = next;
        }
        if let Some(id) = next {
            self.reads.get_mut(&id).unwrap().previous = previous;
        }
        let previous = self.newest;
        let read = self.reads.get_mut(&read_id).unwrap();
        read.previous = previous;
        read.next = None;
        if let Some(id) = previous {
            self.reads.get_mut(&id).unwrap().next = Some(read_id);
        }
        self.newest = Some(read_id);
    }

    fn evict_oldest(&mut self) -> bool {
        let Some(id) = self.oldest else {
            return false;
        };
        let read = self.reads.remove(&id).unwrap();
        self.oldest = read.next;
        if let Some(next) = read.next {
            self.reads.get_mut(&next).unwrap().previous = None;
        } else {
            self.newest = None;
        }
        self.payload_bytes -= read.payload_bytes();
        true
    }

    fn make_room(&mut self, bytes: usize) {
        while self
            .metadata_bytes
            .saturating_add(self.payload_bytes)
            .saturating_add(bytes)
            > self.max_bytes
            && self.evict_oldest()
        {}
    }

    fn admit(&mut self, read_id: usize, mut read: CachedRead) {
        let bytes = read.payload_bytes();
        if self.metadata_bytes == 0 || bytes > self.max_bytes.saturating_sub(self.metadata_bytes) {
            return;
        }
        self.make_room(bytes);
        // Tombstones can exhaust insertion capacity before payload space.
        // Reset in place instead of letting insert grow/rebuild the index.
        // Normal payload-pressure evictions retain exact linked LRU order.
        if self.reads.len() == self.reads.capacity() {
            self.clear();
        }
        read.previous = self.newest;
        if let Some(id) = self.newest {
            self.reads.get_mut(&id).unwrap().next = Some(read_id);
        } else {
            self.oldest = Some(read_id);
        }
        self.newest = Some(read_id);
        self.payload_bytes += bytes;
        self.reads.insert(read_id, read);
        debug_assert_eq!(self.reads.allocation_size(), self.metadata_bytes);
        debug_assert!(self.metadata_bytes + self.payload_bytes <= self.max_bytes);
    }
}

/// Bounds retained heap payload plus index/entry metadata, rather than the
/// output windows or the one source read currently being decoded. Oversized
/// reads bypass retention and are loaded/materialized alone under the guard.
pub(super) struct DonorReadCache {
    state: Mutex<CacheState>,
}

impl DonorReadCache {
    pub(super) fn new(max_bytes: usize) -> Self {
        Self {
            state: Mutex::new(CacheState::new(max_bytes)),
        }
    }

    /// Coordinates refer to the fully oriented source read. For reverse
    /// donors, preserve the existing helper's treatment of every non-ACGT byte.
    pub(super) fn materialize(
        &self,
        store: &ReadStore,
        read_id: usize,
        start: usize,
        end: usize,
        reverse: bool,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("polishing donor read cache was poisoned"))?;
        if let Some(read) = state.reads.get(&read_id) {
            let window =
                materialize_span(&read.sequence, read.quality.as_deref(), start, end, reverse)?;
            state.touch(read_id);
            return Ok(window);
        }
        let length = store.read_length(read_id)?;
        ensure!(
            start <= end && end <= length,
            "invalid polishing donor span {start}..{end} for source read {read_id} of length {length}"
        );
        // Evict before decoding, using the FASTQ upper bound. A FASTA donor may
        // ultimately cost less. ReadStore's positional I/O/local zlib decoder
        // does not enter Rayon or wait for work on this pool.
        state.make_room(length.saturating_mul(2));
        let (_, sequence, quality) = store.get_with_quality(read_id)?;
        ensure!(sequence.len() == length, "polishing source length changed");
        let window = materialize_span(&sequence, quality.as_deref(), start, end, reverse)?;
        // Boxed slices retain exactly their logical payload, including when
        // zlib's decoded quality Vec had spare capacity. Oversized donors avoid
        // even this conversion and are freed before another source is loaded.
        let bytes = sequence
            .len()
            .saturating_add(quality.as_ref().map_or(0, Vec::len));
        if state.metadata_bytes > 0 && bytes <= state.max_bytes.saturating_sub(state.metadata_bytes)
        {
            state.admit(
                read_id,
                CachedRead {
                    sequence: sequence.into_boxed_slice(),
                    quality: quality.map(Vec::into_boxed_slice),
                    previous: None,
                    next: None,
                },
            );
        }
        Ok(window)
    }
}

fn materialize_span(
    sequence: &[u8],
    quality: Option<&[u8]>,
    start: usize,
    end: usize,
    reverse: bool,
) -> Result<(Vec<u8>, Vec<u8>)> {
    ensure!(
        start <= end && end <= sequence.len(),
        "invalid polishing donor span"
    );
    ensure!(
        quality.is_none_or(|q| q.len() == sequence.len()),
        "polishing donor sequence/quality length mismatch"
    );
    if reverse {
        let raw_start = sequence.len() - end;
        let raw_end = sequence.len() - start;
        Ok((
            crate::io::reverse_complement(&sequence[raw_start..raw_end]),
            quality.map_or_else(Vec::new, |q| {
                q[raw_start..raw_end].iter().rev().copied().collect()
            }),
        ))
    } else {
        Ok((
            sequence[start..end].to_vec(),
            quality.map_or_else(Vec::new, |q| q[start..end].to_vec()),
        ))
    }
}
