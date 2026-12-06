//! metaMDBG-style base-space processing: bounded reference partitions, streamed
//! read batches, coverage-capped support spooled on disk, one support shard in RAM.
use crate::{consensus, dedup::ContigRecord, overlap, store::ReadStore};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
};

pub struct PolishConfig {
    pub nanopore: bool,
    pub window: usize,
    pub depth: usize,
    pub batch_bases: usize,
    pub reference_partition_bases: usize,
    pub support_shards: usize,
}
#[derive(Clone, Copy)]
struct Window {
    contig: usize,
    start: usize,
    end: usize,
}

pub fn polish_partitioned(
    contigs: &mut [ContigRecord],
    store: &ReadStore,
    c: &PolishConfig,
    scratch: &Path,
) -> Result<()> {
    ensure!(
        c.window > 0 && c.window <= consensus::MAX_FRAGMENT_BASES,
        "invalid polishing window"
    );
    ensure!(
        c.depth <= consensus::MAX_SUPPORT_READS,
        "polishing depth must be <=64"
    );
    ensure!(
        c.batch_bases > 0 && c.reference_partition_bases > 0 && c.support_shards > 0,
        "polishing partition bounds must be positive"
    );
    if c.depth == 0 || contigs.is_empty() {
        return Ok(());
    }
    let mut begin = 0;
    let mut partition = 0;
    while begin < contigs.len() {
        let mut end = begin;
        let mut bases = 0;
        while end < contigs.len()
            && (end == begin || bases + contigs[end].sequence.len() <= c.reference_partition_bases)
        {
            bases += contigs[end].sequence.len();
            end += 1;
        }
        let dir = tempfile::Builder::new()
            .prefix(&format!("polish-{partition:04}-"))
            .tempdir_in(scratch)?;
        log::info!(
            "Polishing contig partition {partition}: {} contigs, {bases} bases",
            end - begin
        );
        let targets: Vec<_> = contigs[begin..end]
            .iter()
            .map(|r| (r.id.clone(), r.sequence.clone()))
            .collect();
        let mapper = if c.nanopore {
            overlap::build_nanopore_contig_index(&targets)?
        } else {
            overlap::build_contig_index(&targets)?
        };
        let mut windows = Vec::new();
        let mut offsets = Vec::new();
        for (id, contig) in contigs[begin..end].iter().enumerate() {
            offsets.push(windows.len());
            for start in (0..contig.sequence.len()).step_by(c.window) {
                windows.push(Window {
                    contig: begin + id,
                    start,
                    end: (start + c.window).min(contig.sequence.len()),
                });
            }
        }
        let shards = c.support_shards.min(64).min(windows.len().max(1));
        let files: Vec<_> = (0..shards)
            .map(|i| dir.path().join(format!("support-{i:04}.bin")))
            .collect();
        let mut writers: Vec<_> = files
            .iter()
            .map(|p| File::create(p).map(BufWriter::new))
            .collect::<std::io::Result<_>>()?;
        let mut coverage = vec![0u16; windows.len()];
        let mut read_id = 0;
        let mut last_report = 0;
        while read_id < store.len() {
            let mut batch = Vec::new();
            let mut batch_bases = 0;
            while read_id < store.len() && (batch.is_empty() || batch_bases < c.batch_bases) {
                let read = store.get(read_id)?;
                batch_bases += read.1.len();
                batch.push(read);
                read_id += 1;
            }
            let mappings =
                overlap::map_read_batch(&mapper, &batch, if c.nanopore { 0.90 } else { 0.97 })?;
            let mut admitted = HashSet::new();
            for m in &mappings {
                let local_contig = m.contig_id;
                for w in m.target_start / c.window..=m.target_end / c.window {
                    let id = offsets[local_contig] + w;
                    if id >= windows.len() || windows[id].contig != begin + local_contig {
                        continue;
                    }
                    let window = windows[id];
                    if coverage[id] as usize >= c.depth || admitted.contains(&(m.read_id, id)) {
                        continue;
                    }
                    let Some(fragment) =
                        overlap::project_interval(m, &batch[m.read_id].1, window.start, window.end)
                    else {
                        continue;
                    };
                    if fragment.is_empty() || fragment.len() > consensus::MAX_FRAGMENT_BASES {
                        continue;
                    }
                    admitted.insert((m.read_id, id));
                    coverage[id] += 1;
                    let writer = &mut writers[id % shards];
                    writer.write_all(&(id as u64).to_le_bytes())?;
                    writer.write_all(&(fragment.len() as u32).to_le_bytes())?;
                    writer.write_all(&fragment)?;
                }
            }
            if read_id - last_report >= 10000 || read_id == store.len() {
                log::info!(
                    "Polishing partition {partition}: mapped {read_id}/{} reads",
                    store.len()
                );
                last_report = read_id;
            }
        }
        for writer in &mut writers {
            writer.flush()?;
        }
        drop(writers);
        drop(mapper);
        drop(targets);
        let mut corrected: Vec<Option<Vec<u8>>> = (0..windows.len()).map(|_| None).collect();
        for path in &files {
            let mut reader = BufReader::new(File::open(path)?);
            let mut groups: HashMap<usize, Vec<Vec<u8>>> = HashMap::new();
            loop {
                let mut id = [0u8; 8];
                let first = reader.read(&mut id[..1])?;
                if first == 0 {
                    break;
                }
                reader.read_exact(&mut id[1..])?;
                let id = u64::from_le_bytes(id) as usize;
                let mut len = [0u8; 4];
                reader.read_exact(&mut len)?;
                let len = u32::from_le_bytes(len) as usize;
                ensure!(
                    id < windows.len() && len <= consensus::MAX_FRAGMENT_BASES,
                    "invalid polishing support record"
                );
                let mut fragment = vec![0; len];
                reader.read_exact(&mut fragment)?;
                groups.entry(id).or_default().push(fragment);
            }
            let results: Vec<Result<_>> = groups
                .par_iter()
                .map(|(&id, reads)| {
                    let w = windows[id];
                    let backbone = &contigs[w.contig].sequence[w.start..w.end];
                    let homologous = reads
                        .iter()
                        .filter(|read| {
                            consensus::supports_same_interval(
                                backbone,
                                read,
                                if c.nanopore { 0.90 } else { 0.95 },
                            )
                        })
                        .cloned()
                        .collect::<Vec<_>>();
                    let reads = &homologous;
                    let sequence = if reads.len() < 2 {
                        backbone.to_vec()
                    } else {
                        consensus::consensus(backbone, reads, c.depth)
                            .map_err(anyhow::Error::msg)
                            .with_context(|| {
                                format!("polishing {}:{}-{}", contigs[w.contig].id, w.start, w.end)
                            })?
                    };
                    Ok((id, sequence))
                })
                .collect();
            for result in results {
                let (id, seq) = result?;
                corrected[id] = Some(seq);
            }
        }
        for (local, contig) in contigs[begin..end].iter_mut().enumerate() {
            let first = offsets[local];
            let limit = offsets.get(local + 1).copied().unwrap_or(windows.len());
            let mut sequence = Vec::new();
            for wi in first..limit {
                if let Some(seq) = corrected[wi].take() {
                    sequence.extend(seq);
                } else {
                    let w = windows[wi];
                    sequence.extend_from_slice(&contig.sequence[w.start..w.end]);
                }
            }
            contig.sequence = sequence;
        }
        begin = end;
        partition += 1;
    }
    Ok(())
}
