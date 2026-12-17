//! Initial compacted graph construction without an explicit k-min-mer graph.
//!
//! A canonical (k-1)-endpoint group describes a complete junction. Compaction
//! only needs to know whether a successor/predecessor is unique; materializing
//! the group's Cartesian product before compaction wastes both RAM and work.
//! Endpoint records are partitioned on disk, exact tokens resolve hash ties,
//! and only compacted-unitig links are expanded into the graph.
use anyhow::{Result, ensure};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering as AtomicOrdering};
use std::time::Instant;

use crate::graph::{PartitionFiles, load_array_key_partition, token_hash};
use crate::metamdbg::{Unitig, UnitigGraph, native_initial_spelling, native_unitig_hash_view};
use crate::metamdbg_keys::{KeyTable, PackedTokens};

const NONE: u32 = u32::MAX;
type Endpoint = [u64; 2]; // canonical endpoint hash, oriented canonical-key handle

struct Keys<'a> {
    table: &'a KeyTable,
    order: Vec<u32>,
    k: usize,
}

impl Keys<'_> {
    #[inline]
    fn token(&self, handle: u32, position: usize) -> u64 {
        let key = self
            .table
            .key_view(self.order[handle as usize / 2] as usize);
        key.token(if handle & 1 == 0 {
            position
        } else {
            self.k - 1 - position
        })
    }

    #[inline]
    fn prefix_reverse(&self, handle: u32) -> bool {
        (0..self.k - 1)
            .map(|i| self.token(handle, i))
            .cmp((0..self.k - 1).rev().map(|i| self.token(handle, i)))
            == Ordering::Greater
    }

    #[inline]
    fn endpoint_token(&self, handle: u32, reverse: bool, position: usize) -> u64 {
        self.token(
            handle,
            if reverse {
                self.k - 2 - position
            } else {
                position
            },
        )
    }

    fn endpoint_cmp(&self, a: u32, b: u32) -> Ordering {
        let ar = self.prefix_reverse(a);
        let br = self.prefix_reverse(b);
        (0..self.k - 1)
            .map(|i| self.endpoint_token(a, ar, i))
            .cmp((0..self.k - 1).map(|i| self.endpoint_token(b, br, i)))
    }

    fn palindrome(&self, handle: u32) -> bool {
        (0..(self.k - 1) / 2).all(|i| self.token(handle, i) == self.token(handle, self.k - 2 - i))
    }

    fn endpoint(&self, handle: u32) -> Endpoint {
        let reverse = self.prefix_reverse(handle);
        [
            token_hash(
                (0..self.k - 1).map(|i| self.endpoint_token(handle, reverse, i)),
                self.k - 1,
            ),
            u64::from(handle),
        ]
    }
}

fn phase(k: usize, name: &str, started: Instant, phases: &mut BTreeMap<String, f64>) {
    let seconds = started.elapsed().as_secs_f64();
    log::debug!("k'={k} graph phase {name}: {seconds:.3}s");
    phases.insert(name.to_owned(), seconds);
    crate::metamdbg::record_graph_memory(k, name);
}

fn partition_endpoints(
    keys: &Keys<'_>,
    directory: &Path,
    partitions: usize,
) -> Result<Vec<std::path::PathBuf>> {
    let mut files =
        PartitionFiles::new_with_token_bytes(directory, "compact-prefix", partitions, 8)?;
    // Only this bounded batch has explicit endpoint records. The global
    // structure is one checked-u32 successor handle per oriented key.
    for first in (0..keys.order.len()).step_by(32_768) {
        let end = (first + 32_768).min(keys.order.len());
        let records: Vec<_> = (first..end)
            .into_par_iter()
            .flat_map_iter(|id| {
                [
                    keys.endpoint(2 * id as u32),
                    keys.endpoint(2 * id as u32 + 1),
                ]
            })
            .collect();
        let mut groups = vec![Vec::new(); partitions];
        for record in &records {
            groups[(record[0] % partitions as u64) as usize].push(record.as_slice());
        }
        files.write_grouped(&groups)?;
    }
    files.finish()
}

fn group_starts(records: &[Endpoint], keys: &Keys<'_>) -> Vec<usize> {
    let mut starts = Vec::new();
    for i in 0..records.len() {
        if i == 0
            || records[i][0] != records[i - 1][0]
            || keys.endpoint_cmp(records[i][1] as u32, records[i - 1][1] as u32) != Ordering::Equal
        {
            starts.push(i);
        }
    }
    starts.push(records.len());
    starts
}

fn write_sorted(path: &Path, records: &[Endpoint]) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    let mut bytes = [0; 16];
    for record in records {
        bytes[..8].copy_from_slice(&record[0].to_le_bytes());
        bytes[8..].copy_from_slice(&record[1].to_le_bytes());
        writer.write_all(&bytes)?;
    }
    writer.flush()?;
    Ok(())
}

fn index_unique_successors(
    keys: &Keys<'_>,
    paths: &[std::path::PathBuf],
    unique: &[AtomicU32],
) -> Result<()> {
    // Process one partition at a time. Sorting and independent endpoint groups
    // use the shared pool, while an unusually large partition remains alone.
    for path in paths {
        let mut records = load_array_key_partition::<2>(path)?;
        // Hash/handle sorting touches only the contiguous record array. An
        // exact-token comparator is needed only when a hash genuinely contains
        // two different endpoints, not at every comparison of a repeat hub.
        records.par_sort_unstable_by_key(|record| (record[0], record[1]));
        records
            .par_chunk_by_mut(|a, b| a[0] == b[0])
            .for_each(|group| {
                let first = group[0][1] as u32;
                if group[1..]
                    .iter()
                    .any(|row| keys.endpoint_cmp(first, row[1] as u32) != Ordering::Equal)
                {
                    group.par_sort_unstable_by(|a, b| {
                        keys.endpoint_cmp(a[1] as u32, b[1] as u32)
                            .then_with(|| a[1].cmp(&b[1]))
                    });
                }
            });
        let starts = group_starts(&records, keys);
        starts.par_windows(2).for_each(|range| {
            let group = &records[range[0]..range[1]];
            if group.is_empty() {
                return;
            }
            let palindrome = keys.palindrome(group[0][1] as u32);
            let mut count = [0usize; 2];
            let mut first = [NONE; 2];
            for record in group {
                let handle = record[1] as u32;
                let side = usize::from(keys.prefix_reverse(handle));
                count[side] += 1;
                first[side] = handle;
            }
            for record in group {
                let handle = record[1] as u32;
                let target = if palindrome {
                    if group.len() == 1 {
                        group[0][1] as u32
                    } else {
                        NONE
                    }
                } else {
                    let side = usize::from(!keys.prefix_reverse(handle));
                    if count[side] == 1 { first[side] } else { NONE }
                };
                // suffix(h^1) is reverse(prefix(h)). Each handle appears in
                // exactly one group, so these parallel stores are disjoint.
                unique[(handle ^ 1) as usize].store(target, AtomicOrdering::Relaxed);
            }
        });
        write_sorted(path, &records)?;
    }
    Ok(())
}

#[inline]
fn successor(unique: &[AtomicU32], handle: u32) -> Option<u32> {
    let value = unique[handle as usize].load(AtomicOrdering::Relaxed);
    (value != NONE).then_some(value)
}

#[inline]
fn predecessor(unique: &[AtomicU32], handle: u32) -> Option<u32> {
    successor(unique, handle ^ 1).map(|h| h ^ 1)
}

fn find(parent: &mut [u32], mut id: u32) -> u32 {
    let mut root = id;
    while parent[root as usize] != root {
        root = parent[root as usize];
    }
    while parent[id as usize] != id {
        let next = parent[id as usize];
        parent[id as usize] = root;
        id = next;
    }
    root
}

fn component_roots(unique: &[AtomicU32], count: usize) -> Vec<u32> {
    // The physical components of reciprocal unique arcs are precisely the
    // maximal nonbranching unitigs. Minimum-ID representatives reproduce the
    // old ordered physical visitation, including reverse-palindromic paths.
    let mut parent: Vec<u32> = (0..count as u32).collect();
    for handle in 0..2 * count as u32 {
        if let Some(next) = successor(unique, handle)
            && predecessor(unique, next) == Some(handle)
        {
            let a = find(&mut parent, handle / 2);
            let b = find(&mut parent, next / 2);
            if a != b {
                parent[a.max(b) as usize] = a.min(b);
            }
        }
    }
    (0..count as u32)
        .filter(|&id| find(&mut parent, id) == id)
        .collect()
}

struct InitialUnitig {
    tokens: PackedTokens,
    abundances: Box<[u32]>,
    first: u32,
    reverse_first: u32,
}

fn walk_unitig(keys: &Keys<'_>, unique: &[AtomicU32], id: u32) -> InitialUnitig {
    let source = 2 * id;
    let mut handles = vec![source as usize];
    let mut circular = false;
    loop {
        let Some(next) = successor(unique, *handles.last().unwrap() as u32) else {
            break;
        };
        if predecessor(unique, next) != Some(*handles.last().unwrap() as u32) {
            break;
        }
        if next == source {
            circular = true;
            break;
        }
        handles.push(next as usize);
    }
    if !circular {
        let mut start = source;
        let mut left = Vec::new();
        loop {
            let Some(previous) = predecessor(unique, start) else {
                break;
            };
            if successor(unique, previous) != Some(start) {
                break;
            }
            start = previous;
            left.push(start as usize);
        }
        left.reverse();
        left.extend(handles);
        handles = left;
    }
    let mut tokens: Vec<_> = (0..keys.k)
        .map(|i| keys.token(handles[0] as u32, i))
        .collect();
    tokens.extend(
        handles[1..]
            .iter()
            .map(|&h| keys.token(h as u32, keys.k - 1)),
    );
    native_initial_spelling(&mut tokens, &mut handles, circular, keys.k);
    // Keep only the packed spelling, final abundance payload and endpoints
    // while all walks wait for deterministic sorting. The full usize handle
    // path and wide temporary spelling are local to this worker's walk.
    let first = handles[0] as u32;
    let reverse_first = *handles.last().unwrap() as u32 ^ 1;
    let abundances = handles
        .iter()
        .map(|&h| keys.table.abundance_at(keys.order[h / 2] as usize))
        .collect();
    InitialUnitig {
        tokens: tokens.into(),
        abundances,
        first,
        reverse_first,
    }
}

fn add_group_links(
    records: &[Endpoint],
    keys: &Keys<'_>,
    owners: &[AtomicU32],
    ambiguous: &HashMap<u32, Vec<u32>>,
    graph: &mut UnitigGraph,
) {
    if records.is_empty() {
        return;
    }
    let mut sides = [Vec::new(), Vec::new()];
    for record in records {
        let handle = record[1] as u32;
        let owner = owners[handle as usize].load(AtomicOrdering::Relaxed);
        if owner == NONE {
            continue;
        }
        let side = usize::from(keys.prefix_reverse(handle));
        if let Some(values) = ambiguous.get(&handle) {
            sides[side].extend(values.iter().copied());
        } else {
            sides[side].push(owner);
        }
    }
    let overlap = keys.k - 1;
    let [mut forward, reverse] = sides;
    if keys.palindrome(records[0][1] as u32) {
        forward.extend(reverse);
        for (i, &a) in forward.iter().enumerate() {
            for &b in &forward[i + 1..] {
                if a != b {
                    graph.append_link((a ^ 1) as usize, b as usize, overlap);
                }
            }
        }
    } else {
        for &a in &forward {
            for &b in &reverse {
                if a != b {
                    graph.append_link((a ^ 1) as usize, b as usize, overlap);
                }
            }
        }
    }
}

pub(crate) fn compact_initial_graph(
    support: &KeyTable,
    k: usize,
    spacing: f64,
    directory: &Path,
    partitions: usize,
    phases: &mut BTreeMap<String, f64>,
) -> Result<UnitigGraph> {
    ensure!(
        k >= 2 && partitions > 0 && partitions <= 5000,
        "invalid initial graph geometry"
    );
    ensure!(
        support.len() < u32::MAX as usize / 2,
        "graph exceeds oriented-handle capacity"
    );
    let started = Instant::now();
    let temporary = tempfile::Builder::new()
        .prefix("compact-initial-")
        .tempdir_in(directory)?;
    let keys = Keys {
        table: support,
        order: support.sorted_ids(),
        k,
    };
    let time = Instant::now();
    let paths = partition_endpoints(&keys, temporary.path(), partitions)?;
    phase(k, "compact_endpoint_spool", time, phases);
    let unique: Vec<_> = (0..2 * keys.order.len())
        .map(|_| AtomicU32::new(NONE))
        .collect();
    let time = Instant::now();
    index_unique_successors(&keys, &paths, &unique)?;
    phase(k, "compact_unique_successors", time, phases);
    phase(k, "kminmer_topology", started, phases);

    let started = Instant::now();
    let time = Instant::now();
    let roots = component_roots(&unique, keys.order.len());
    let mut unitigs: Vec<_> = roots
        .into_par_iter()
        .map(|id| walk_unitig(&keys, &unique, id))
        .collect();
    unitigs.par_sort_by_cached_key(|path| native_unitig_hash_view(path.tokens.view()));
    phase(k, "compact_unitig_walk", time, phases);

    // Reuse the successor allocation for dense start ownership. The only
    // multiple-owner case is retained explicitly, never overwritten.
    unique
        .par_iter()
        .for_each(|v| v.store(NONE, AtomicOrdering::Relaxed));
    let mut ambiguous: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut graph = UnitigGraph::with_capacity(k, spacing, unitigs.len());
    for path in unitigs {
        let id = graph.add_node(Unitig {
            tokens: path.tokens,
            abundances: path.abundances.into_vec(),
            members: Vec::new(),
            edge_node: false,
        });
        for (handle, owner) in [
            (path.first, 2 * id as u32),
            (path.reverse_first, 2 * id as u32 + 1),
        ] {
            let old = unique[handle as usize].load(AtomicOrdering::Relaxed);
            if old == NONE {
                unique[handle as usize].store(owner, AtomicOrdering::Relaxed);
            } else {
                ambiguous
                    .entry(handle)
                    .or_insert_with(|| vec![old])
                    .push(owner);
            }
        }
    }

    let time = Instant::now();
    for path in &paths {
        let records = load_array_key_partition::<2>(path)?;
        let starts = group_starts(&records, &keys);
        for range in starts.windows(2) {
            add_group_links(
                &records[range[0]..range[1]],
                &keys,
                &unique,
                &ambiguous,
                &mut graph,
            );
        }
    }
    phase(k, "compact_unitig_link_expansion", time, phases);
    // These endpoint-discovery structures are no longer needed once every
    // partition has contributed its links. Release them before sorting arcs
    // and allocating the hub lookup indexes for the completed graph.
    let released = Instant::now();
    let key_count = keys.order.len();
    drop(keys);
    drop(unique);
    drop(ambiguous);
    phase(k, "compact_link_scratch_release", released, phases);
    if log::log_enabled!(log::Level::Debug)
        && let Some(current) = crate::pipeline::current_rss_bytes()
    {
        log::debug!(
            "k'={k}: released initial-link scratch for {key_count} keys; {} physical unitigs; current RSS {:.3} GB; process peak RSS {:.3} GB",
            graph.nodes.len(),
            current as f64 / 1e9,
            crate::pipeline::peak_rss_bytes() as f64 / 1e9,
        );
    }
    graph.finish_links();
    graph.validate()?;
    phase(k, "compact_unitig_links", time, phases);
    phase(k, "initial_compaction", started, phases);
    Ok(graph)
}
