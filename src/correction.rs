//! nanoMDBG-style minimizer-space read correction.
//!
//! Low-density adjacent-minimizer pairs recruit candidate reads. A separate
//! high-density minimizer alignment filters divergent/nonmaximal overlaps using
//! the upstream identity estimate `(matches / min(seed spans))^(1/k)`. Accepted
//! donors are oriented and aligned in LOW-density minimizer space for u64-token
//! partial-order consensus, trimmed to anchors shared with the original seed.
//!
//! The result is a coordinate-free graph input. Inserted consensus minimizers
//! never receive interpolated nucleotide positions. Original raw reads/sketches
//! stay immutable in ReadStore for later read-to-mContig base-space conversion.
//! This implementation follows nanoMDBG's stage ordering; its pair recruitment,
//! alignment, coverage limits and token POA are an independently tested Rust
//! implementation, not a claim of byte-for-byte upstream equivalence.

use crate::{
    minimizer::{Minimizer, SketchConfig, SketchRead},
    mread_poa::{align_tokens, correct_tokens},
    store::{GraphSketchSource, ReadStore, TokenRead},
};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde::Serialize;
use std::{
    collections::{HashMap, HashSet, VecDeque},
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
    sync::{Arc, Mutex},
};
use tempfile::TempPath;

const MAGIC: &[u8; 8] = b"TASMCOR1";
const MAX_RECRUITED: usize = 100;
const MAX_SEED_POSTINGS: usize = 512;
const MAX_REFERENCE_READS: usize = 8192;

#[derive(Clone, Debug)]
pub struct CorrectionConfig {
    pub memory_gb: usize,
    pub batch_bases: usize,
    pub depth: usize,
    pub min_identity: f64,
    pub correction_density: f64,
    pub min_overlap: usize,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct CorrectionStats {
    pub reads: usize,
    pub bases: u64,
    pub corrected_reads: usize,
    /// Source read bases whose minimizer sequence changed; no DNA is edited.
    pub corrected_bases: u64,
    pub input_minimizers: usize,
    pub output_minimizers: usize,
    pub reference_partitions: usize,
    pub recruited_pairs: u64,
    pub filtered_overlaps: u64,
    pub rejected_overlaps: u64,
    pub poa_reads: usize,
    pub poa_failed_segments: usize,
    pub unchanged_without_support: usize,
}

/// Temporary token-only corrected reads, removed when this object is dropped.
pub struct CorrectedReads {
    path: TempPath,
    count: usize,
}
impl CorrectedReads {
    pub fn len(&self) -> usize {
        self.count
    }
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
    pub fn path(&self) -> &Path {
        self.path.as_ref()
    }
}

fn read_u32(reader: &mut impl Read) -> Result<u32> {
    let mut b = [0; 4];
    reader.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64(reader: &mut impl Read) -> Result<u64> {
    let mut b = [0; 8];
    reader.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn write_tokens(writer: &mut dyn Write, read: &TokenRead) -> Result<()> {
    writer.write_all(&(read.read_id as u64).to_le_bytes())?;
    writer.write_all(&u32::try_from(read.segments.len())?.to_le_bytes())?;
    for segment in &read.segments {
        writer.write_all(&u32::try_from(segment.len())?.to_le_bytes())?;
        for token in segment {
            writer.write_all(&token.to_le_bytes())?;
        }
    }
    Ok(())
}
impl GraphSketchSource for CorrectedReads {
    fn for_each_graph_batch(
        &self,
        batch_bytes: usize,
        mut callback: impl FnMut(&[TokenRead]) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            batch_bytes > 0,
            "corrected minimizer replay budget must be positive"
        );
        let mut reader = BufReader::new(File::open(self.path())?);
        let mut magic = [0; 8];
        reader.read_exact(&mut magic)?;
        ensure!(&magic == MAGIC, "invalid corrected minimizer file header");
        let mut batch = Vec::new();
        let mut used = 0usize;
        for expected in 0..self.count {
            let read_id = usize::try_from(read_u64(&mut reader)?)?;
            ensure!(
                read_id == expected,
                "corrected read ID/order differs from source at {expected}"
            );
            let count = read_u32(&mut reader)? as usize;
            let mut bytes = count
                .checked_mul(size_of::<Vec<u64>>())
                .and_then(|n| n.checked_add(size_of::<TokenRead>()))
                .context("corrected record byte overflow")?;
            ensure!(
                bytes <= batch_bytes,
                "corrected read bookkeeping exceeds graph replay budget"
            );
            let mut segments = Vec::with_capacity(count);
            for _ in 0..count {
                let count = read_u32(&mut reader)? as usize;
                bytes = bytes
                    .checked_add(
                        count
                            .checked_mul(8)
                            .context("corrected token byte overflow")?,
                    )
                    .context("corrected record byte overflow")?;
                ensure!(
                    bytes <= batch_bytes,
                    "corrected read {read_id} exceeds graph replay batch budget; increase batch_bases"
                );
                if !batch.is_empty() && used > batch_bytes - bytes {
                    callback(&batch)?;
                    batch.clear();
                    used = 0;
                }
                let mut segment = Vec::with_capacity(count);
                for _ in 0..count {
                    segment.push(read_u64(&mut reader)?);
                }
                segments.push(segment);
            }
            if !batch.is_empty() && (used > batch_bytes - bytes || batch.len() >= 1024) {
                callback(&batch)?;
                batch.clear();
                used = 0;
            }
            used += bytes;
            batch.push(TokenRead { read_id, segments });
        }
        if !batch.is_empty() {
            callback(&batch)?;
        }
        let mut trailing = [0];
        ensure!(
            reader.read(&mut trailing)? == 0,
            "trailing corrected minimizer records"
        );
        Ok(())
    }
}

fn validate(sketch: SketchConfig, c: &CorrectionConfig) -> Result<usize> {
    sketch.validate()?;
    ensure!(
        !sketch.homopolymer_compression,
        "nanoMDBG-style ONT correction uses non-HPC minimizers"
    );
    ensure!(
        c.memory_gb > 0 && c.memory_gb <= 1024,
        "correction memory_gb must be in 1..=1024"
    );
    let memory = c
        .memory_gb
        .checked_mul(1_000_000_000)
        .context("correction memory budget overflow")?;
    ensure!(
        c.batch_bases > 0 && c.batch_bases <= memory / 8,
        "invalid correction replay byte budget"
    );
    ensure!(c.depth <= 64, "minimizer correction depth must be <=64");
    ensure!(
        c.min_overlap > 0,
        "minimum correction overlap must be positive"
    );
    ensure!(
        c.min_identity.is_finite() && (0.0..=1.0).contains(&c.min_identity),
        "minimum correction identity must be a finite fraction in [0,1]"
    );
    ensure!(
        c.correction_density.is_finite()
            && c.correction_density >= sketch.density
            && c.correction_density <= 1.0,
        "correction density must be between assembly density and 1"
    );
    Ok(memory)
}

/// Same seed-survival transformation used by metaMDBG's MinimizerChainer.
fn seed_identity(matches: usize, reference_span: usize, query_span: usize, k: usize) -> f64 {
    let span = reference_span.min(query_span);
    if span == 0 || k == 0 {
        return 0.0;
    }
    ((matches.min(span) as f64) / (span as f64)).powf(1.0 / k as f64)
}
fn pair(a: u64, b: u64) -> Option<((u64, u64), bool)> {
    if a == b {
        None
    } else if a < b {
        Some(((a, b), false))
    } else {
        Some(((b, a), true))
    }
}
/// Repeated pairs do not provide an unambiguous independent recruitment seed.
fn unique_pairs(segment: &[Minimizer]) -> Vec<((u64, u64), bool)> {
    let mut values: HashMap<(u64, u64), (bool, usize)> = HashMap::new();
    for anchors in segment.windows(2) {
        if let Some((key, reverse)) = pair(anchors[0].token, anchors[1].token) {
            values
                .entry(key)
                .and_modify(|value| value.1 += 1)
                .or_insert((reverse, 1));
        }
    }
    let mut result: Vec<_> = values
        .into_iter()
        .filter_map(|(key, (reverse, count))| (count == 1).then_some((key, reverse)))
        .collect();
    result.sort_unstable_by_key(|value| value.0);
    result
}

#[derive(Clone, Copy)]
struct Posting {
    unit: usize,
    reverse: bool,
}
#[derive(Clone, Copy, Debug)]
struct Candidate {
    read: usize,
    segment: usize,
    shared: u32,
    reverse: bool,
}
fn candidate_key(candidate: &Candidate) -> (std::cmp::Reverse<u32>, usize, usize, bool) {
    (
        std::cmp::Reverse(candidate.shared),
        candidate.read,
        candidate.segment,
        candidate.reverse,
    )
}
fn retain_candidate(values: &mut Vec<Candidate>, candidate: Candidate, limit: usize) {
    if values.len() < limit {
        values.push(candidate);
        return;
    }
    let (worst, _) = values
        .iter()
        .enumerate()
        .max_by_key(|(_, candidate)| candidate_key(candidate))
        .unwrap();
    if candidate_key(&candidate) < candidate_key(&values[worst]) {
        values[worst] = candidate;
    }
}
#[derive(Clone, Copy)]
struct Unit {
    read_local: usize,
}

struct CachedSketch {
    low: SketchRead,
    high: SketchRead,
    length: usize,
    bytes: usize,
}
struct CacheData {
    values: HashMap<usize, Arc<CachedSketch>>,
    order: VecDeque<usize>,
    bytes: usize,
}
struct SketchCache<'a> {
    store: &'a ReadStore,
    low: SketchConfig,
    high: SketchConfig,
    budget: usize,
    data: Mutex<CacheData>,
}
fn sketch_bytes(sketch: &SketchRead) -> usize {
    sketch
        .segments
        .iter()
        .map(|segment| segment.capacity() * size_of::<Minimizer>())
        .sum::<usize>()
        + sketch.segments.capacity() * size_of::<Vec<Minimizer>>()
        + size_of::<SketchRead>()
}
impl<'a> SketchCache<'a> {
    fn new(store: &'a ReadStore, low: SketchConfig, high: SketchConfig, budget: usize) -> Self {
        Self {
            store,
            low,
            high,
            budget,
            data: Mutex::new(CacheData {
                values: HashMap::new(),
                order: VecDeque::new(),
                bytes: 0,
            }),
        }
    }
    fn get(&self, id: usize) -> Result<Arc<CachedSketch>> {
        if let Some(value) = self
            .data
            .lock()
            .map_err(|_| anyhow::anyhow!("correction sketch cache poisoned"))?
            .values
            .get(&id)
        {
            return Ok(Arc::clone(value));
        }
        let (_, sequence) = self.store.get(id)?;
        let low = self.store.resketch(&sequence, id, self.low);
        let high = self.store.resketch(&sequence, id, self.high);
        let bytes = sketch_bytes(&low) + sketch_bytes(&high) + size_of::<CachedSketch>();
        let value = Arc::new(CachedSketch {
            low,
            high,
            length: sequence.len(),
            bytes,
        });
        // Only sketches survive this call; raw nucleotide sequence is dropped.
        if bytes <= self.budget {
            let mut cache = self
                .data
                .lock()
                .map_err(|_| anyhow::anyhow!("correction sketch cache poisoned"))?;
            if let Some(existing) = cache.values.get(&id) {
                return Ok(Arc::clone(existing));
            }
            while cache.bytes + bytes > self.budget {
                let oldest = cache.order.pop_front().unwrap();
                cache.bytes -= cache.values.remove(&oldest).unwrap().bytes;
            }
            cache.bytes += bytes;
            cache.order.push_back(id);
            cache.values.insert(id, Arc::clone(&value));
        }
        Ok(value)
    }
}

fn high_segment<'a>(read: &'a CachedSketch, low: &[Minimizer]) -> Option<&'a [Minimizer]> {
    let first = low.first()?.start;
    let last = low.last()?.end;
    read.high
        .segments
        .iter()
        .find(|segment| {
            segment.first().is_some_and(|m| m.start <= first)
                && segment.last().is_some_and(|m| m.end >= last)
        })
        .map(Vec::as_slice)
}
fn oriented_anchors(segment: &[Minimizer], length: usize, reverse: bool) -> Vec<Minimizer> {
    if reverse {
        segment
            .iter()
            .rev()
            .map(|m| Minimizer {
                token: m.token,
                start: (length - m.end as usize) as u32,
                end: (length - m.start as usize) as u32,
            })
            .collect()
    } else {
        segment.to_vec()
    }
}

fn accepted_donor(
    reference: &CachedSketch,
    reference_low: &[Minimizer],
    donor: &CachedSketch,
    candidate: Candidate,
    sketch: SketchConfig,
    config: &CorrectionConfig,
) -> Option<Vec<u64>> {
    let donor_low = donor.low.segments.get(candidate.segment)?;
    let ref_high = high_segment(reference, reference_low)?;
    let query_high = high_segment(donor, donor_low)?;
    if ref_high.len() < 3 || query_high.len() < 3 {
        return None;
    }
    let reference_tokens: Vec<_> = ref_high.iter().map(|m| m.token).collect();
    let band = ((2500.0 * config.correction_density).ceil() as usize).clamp(32, 512);
    for reverse in [candidate.reverse, !candidate.reverse] {
        let oriented = oriented_anchors(query_high, donor.length, reverse);
        let query_tokens: Vec<_> = oriented.iter().map(|m| m.token).collect();
        let Some(alignment) = align_tokens(&reference_tokens, &query_tokens, band) else {
            continue;
        };
        if alignment.matches < 3
            || alignment.ref_start >= alignment.ref_end
            || alignment.query_start >= alignment.query_end
            || alignment.ref_end > ref_high.len()
            || alignment.query_end > oriented.len()
        {
            continue;
        }
        let identity = seed_identity(
            alignment.matches,
            alignment.ref_end - alignment.ref_start,
            alignment.query_end - alignment.query_start,
            sketch.k,
        );
        if identity < config.min_identity {
            continue;
        }
        let ref_start = ref_high[alignment.ref_start].start as usize;
        let ref_end = ref_high[alignment.ref_end - 1].end as usize;
        let query_start = oriented[alignment.query_start].start as usize;
        let query_end = oriented[alignment.query_end - 1].end as usize;
        if (ref_end - ref_start).min(query_end - query_start) < config.min_overlap
            || ref_start.min(query_start) > 1000
            || (reference.length - ref_end).min(donor.length - query_end) > 1000
        {
            continue;
        }
        let tokens: Vec<_> = if reverse {
            donor_low.iter().rev().map(|m| m.token).collect()
        } else {
            donor_low.iter().map(|m| m.token).collect()
        };
        return Some(tokens);
    }
    None
}

#[derive(Default)]
struct ReadResultStats {
    recruited: u64,
    accepted: u64,
    rejected: u64,
    poa: bool,
    failed: usize,
    length: usize,
    input: usize,
    output: usize,
    changed: bool,
}
struct Runner<'a> {
    store: &'a ReadStore,
    sketch: SketchConfig,
    config: &'a CorrectionConfig,
    cache: SketchCache<'a>,
    writer: &'a mut dyn Write,
    stats: CorrectionStats,
}
impl Runner<'_> {
    fn partition(&mut self, targets: &[SketchRead]) -> Result<()> {
        if targets.is_empty() {
            return Ok(());
        }
        self.stats.reference_partitions += 1;
        let mut units = Vec::new();
        let mut unit_ids = Vec::new();
        let mut index: HashMap<(u64, u64), Option<Vec<Posting>>> = HashMap::new();
        for (local, read) in targets.iter().enumerate() {
            let mut ids = Vec::new();
            for segment in &read.segments {
                let unit = units.len();
                units.push(Unit { read_local: local });
                ids.push(unit);
                for (key, reverse) in unique_pairs(segment) {
                    let values = index.entry(key).or_insert_with(|| Some(Vec::new()));
                    if let Some(values) = values {
                        if values.len() < MAX_SEED_POSTINGS {
                            values.push(Posting { unit, reverse });
                        } else {
                            *index.get_mut(&key).unwrap() = None;
                        }
                    }
                }
            }
            unit_ids.push(ids);
        }
        let limit = self.config.depth.saturating_mul(5).clamp(1, MAX_RECRUITED);
        let mut candidates: Vec<Vec<Candidate>> = (0..units.len()).map(|_| Vec::new()).collect();
        log::info!(
            "ONT mRead correction partition {}: {} target reads / {} segments / {} low-density pair keys",
            self.stats.reference_partitions,
            targets.len(),
            units.len(),
            index.len()
        );
        if self.config.depth >= 2 {
            self.store
                .for_each_sketch_batch(self.config.batch_bases, |batch| {
                    for query in batch {
                        for (segment_id, segment) in query.segments.iter().enumerate() {
                            let mut votes: HashMap<usize, [u32; 2]> = HashMap::new();
                            for (key, reverse) in unique_pairs(segment) {
                                if let Some(Some(postings)) = index.get(&key) {
                                    for posting in postings {
                                        if targets[units[posting.unit].read_local].read_id
                                            == query.read_id
                                        {
                                            continue;
                                        }
                                        let tally = votes.entry(posting.unit).or_default();
                                        tally[usize::from(reverse != posting.reverse)] += 1;
                                    }
                                }
                            }
                            for (unit, votes) in votes {
                                let shared = votes[0].max(votes[1]);
                                if shared < 2 {
                                    continue;
                                }
                                retain_candidate(
                                    &mut candidates[unit],
                                    Candidate {
                                        read: query.read_id,
                                        segment: segment_id,
                                        shared,
                                        reverse: votes[1] > votes[0],
                                    },
                                    limit,
                                );
                            }
                        }
                    }
                    Ok(())
                })?;
        }
        drop(index);
        for values in &mut candidates {
            values.sort_unstable_by_key(candidate_key);
        }
        let cache = &self.cache;
        let config = self.config;
        let sketch = self.sketch;
        let results:Result<Vec<_>>=targets.par_iter().enumerate().map(|(local,target)|{
            let (_,length)=self.store.metadata(target.read_id)?;
            let mut stats=ReadResultStats{length,..ReadResultStats::default()};
            let mut segments=Vec::with_capacity(target.segments.len());
            let need_reference=unit_ids[local].iter().any(|&id|!candidates[id].is_empty());
            let reference=if need_reference{Some(cache.get(target.read_id)?)}else{None};
            for (segment_id,low) in target.segments.iter().enumerate(){
                let backbone:Vec<_>=low.iter().map(|m|m.token).collect();stats.input+=backbone.len();
                let mut donors=Vec::new();let mut seen=HashSet::new();
                for &candidate in &candidates[unit_ids[local][segment_id]]{
                    stats.recruited+=1;
                    if seen.contains(&candidate.read){continue;}
                    let donor=cache.get(candidate.read)?;
                    if let Some(tokens)=accepted_donor(reference.as_ref().unwrap(),low,&donor,candidate,sketch,config){
                        seen.insert(candidate.read);stats.accepted+=1;donors.push(tokens);
                        if donors.len()>=config.depth{break;}
                    }else{stats.rejected+=1;}
                }
                let corrected=if donors.len()>=2 {
                    stats.poa=true;
                    match correct_tokens(&backbone,&donors,config.depth){
                        Ok(tokens) if !tokens.is_empty()=>tokens,
                        Ok(_)=>backbone.clone(),
                        Err(error)=>{log::debug!("mRead {} segment {segment_id} retains seed after POA failure: {error}",target.read_id);stats.failed+=1;backbone.clone()}
                    }
                }else{backbone.clone()};
                stats.changed|=corrected!=backbone;stats.output+=corrected.len();segments.push(corrected);
            }
            Ok((TokenRead{read_id:target.read_id,segments},stats))
        }).collect();
        for (read, stats) in results? {
            write_tokens(self.writer, &read)?;
            self.stats.reads += 1;
            self.stats.bases += stats.length as u64;
            self.stats.input_minimizers += stats.input;
            self.stats.output_minimizers += stats.output;
            self.stats.recruited_pairs += stats.recruited;
            self.stats.filtered_overlaps += stats.accepted;
            self.stats.rejected_overlaps += stats.rejected;
            self.stats.poa_reads += usize::from(stats.poa);
            self.stats.poa_failed_segments += stats.failed;
            if stats.changed {
                self.stats.corrected_reads += 1;
                self.stats.corrected_bases += stats.length as u64;
            }
            if stats.accepted < 2 {
                self.stats.unchanged_without_support += 1;
            }
        }
        log::info!(
            "ONT mRead correction: processed {} / {} reads; {} token-corrected reads",
            self.stats.reads,
            self.store.len(),
            self.stats.corrected_reads
        );
        Ok(())
    }
}

fn reference_bytes(read: &SketchRead, depth: usize) -> usize {
    let tokens = read.segments.iter().map(Vec::len).sum::<usize>();
    tokens
        .saturating_mul(128)
        .saturating_add(read.segments.len().saturating_mul(
            depth.saturating_mul(5).clamp(1, MAX_RECRUITED) * size_of::<Candidate>() + 128,
        ))
        .saturating_add(128)
}

pub fn correct_mreads(
    store: &ReadStore,
    sketch: SketchConfig,
    config: &CorrectionConfig,
    scratch: &Path,
) -> Result<(CorrectedReads, CorrectionStats)> {
    let memory = validate(sketch, config)?;
    std::fs::create_dir_all(scratch)?;
    let mut file = tempfile::Builder::new()
        .prefix("corrected-mreads-")
        .tempfile_in(scratch)?;
    let stats;
    {
        let mut writer = BufWriter::new(file.as_file_mut());
        writer.write_all(MAGIC)?;
        let high = SketchConfig {
            density: config.correction_density,
            ..sketch
        };
        let mut runner = Runner {
            store,
            sketch,
            config,
            cache: SketchCache::new(store, sketch, high, memory / 8),
            writer: &mut writer,
            stats: CorrectionStats::default(),
        };
        let budget = (memory / 16).max(config.batch_bases);
        let mut targets = Vec::new();
        let mut bytes = 0usize;
        store.for_each_sketch_batch(config.batch_bases,|batch|{
            for read in batch {
                let size=reference_bytes(read,config.depth);
                ensure!(size<=budget,"single correction reference mRead exceeds the partition memory estimate; increase memory_gb");
                if !targets.is_empty() && (bytes>budget-size || targets.len()>=MAX_REFERENCE_READS){runner.partition(&targets)?;targets.clear();bytes=0;}
                targets.push(read.clone());bytes+=size;
            }
            Ok(())
        })?;
        runner.partition(&targets)?;
        stats = runner.stats;
        writer.flush()?;
    }
    let count = stats.reads;
    ensure!(
        count == store.len(),
        "corrected mRead count differs from source"
    );
    let (handle, path) = file.into_parts();
    drop(handle);
    log::info!(
        "ONT minimizer correction complete: {} reads, {} -> {} minimizers, {} corrected reads",
        stats.reads,
        stats.input_minimizers,
        stats.output_minimizers,
        stats.corrected_reads
    );
    Ok((CorrectedReads { path, count }, stats))
}
