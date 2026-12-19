//! Position-only read alignments for the offline diagnostic pileup viewer.
//!
//! The mapping pass deposits accepted, circular-copy-deduplicated placements.
//! Records are spooled by reference tile, then streamed into small script
//! sidecars. No read DNA or qualities are retained and no complete pileup is
//! materialized in RAM. A placement touching two tiles appears in both; its
//! `(read, alignment)` identity lets the viewer deduplicate window requests.

use crate::dedup::ContigRecord;
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{
    collections::{BTreeMap, VecDeque},
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, BufWriter, Write},
    ops::RangeInclusive,
    path::{Path, PathBuf},
};

pub(crate) const TILE_BASES: usize = 50_000;
const BUFFER_BYTES: usize = 32 * 1024;
const MAX_BUFFERS: usize = 128;
const PART_RECORDS: usize = 512;
const PART_BYTES: usize = 1024 * 1024;

/// Coordinates are zero-based, half-open. Circular `start` is canonical;
/// `end` remains unwrapped so an origin crossing cannot look like clipping.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct PileupAlignment {
    pub read: u64,
    pub alignment: u32,
    pub start: usize,
    pub end: usize,
    pub query_start: usize,
    pub query_end: usize,
    pub query_length: usize,
    pub reverse: bool,
    pub mapq: i32,
    pub secondary: bool,
    pub supplementary: bool,
    /// True query overhangs in reference-left/right orientation, not tile ends.
    pub left_clip: usize,
    pub right_clip: usize,
    /// Validated aligned-region CIGAR; clipping is represented above.
    pub cigar: String,
}

#[derive(Clone, Copy)]
struct Reference {
    length: usize,
    circular: bool,
}

#[derive(Serialize)]
struct TileSummary {
    tile: usize,
    parts: usize,
    records: u64,
}

#[derive(Serialize)]
struct Manifest {
    version: u32,
    contig: usize,
    length: usize,
    circular: bool,
    tile_bases: usize,
    tiles: Vec<TileSummary>,
    /// Unique retained placements, rather than their duplicated tile appearances.
    records: u64,
}

type Tile = (usize, usize);

pub(crate) struct PileupSpools {
    scratch: PathBuf,
    output: PathBuf,
    references: Vec<Reference>,
    records: Vec<u64>,
    tiles: BTreeMap<Tile, u64>,
    // Fixed-capacity buffers are removed on flushing; empty tiles do not each
    // retain a capacity allocation. At most 4 MiB of tile buffers are live.
    buffers: BTreeMap<Tile, Vec<u8>>,
    buffer_order: VecDeque<Tile>,
}

fn script_json(json: &str) -> String {
    json.replace('<', "\\u003c")
        .replace('>', "\\u003e")
        .replace('&', "\\u0026")
        .replace('\u{2028}', "\\u2028")
        .replace('\u{2029}', "\\u2029")
}

/// Return no more than two disjoint ranges of intersected tile IDs.
fn tile_ranges(start: usize, end: usize, reference: Reference) -> Vec<RangeInclusive<usize>> {
    let last = (reference.length - 1) / TILE_BASES;
    if !reference.circular || end <= reference.length {
        return vec![start / TILE_BASES..=(end - 1) / TILE_BASES];
    }
    if end - start >= reference.length {
        return vec![0..=last];
    }
    let first = start / TILE_BASES;
    let wrapped_last = (end - reference.length - 1) / TILE_BASES;
    // Origin flanks can share a tile on short circles. Merge the ranges so a
    // single placement is never deposited into that tile twice.
    if wrapped_last + 1 >= first {
        vec![0..=last]
    } else {
        vec![first..=last, 0..=wrapped_last]
    }
}

impl PileupSpools {
    pub(crate) fn new(scratch: &Path, out_dir: &Path, contigs: &[&ContigRecord]) -> Result<Self> {
        let scratch = scratch.join("pileup-spool");
        fs::create_dir_all(&scratch).context("creating pileup scratch directory")?;
        let output = out_dir.join("pileup");
        fs::create_dir_all(&output).context("creating pileup output directory")?;
        Ok(Self {
            scratch,
            output,
            references: contigs
                .iter()
                .map(|contig| Reference {
                    length: contig.sequence.len(),
                    circular: contig.circular,
                })
                .collect(),
            records: vec![0; contigs.len()],
            tiles: BTreeMap::new(),
            buffers: BTreeMap::new(),
            buffer_order: VecDeque::new(),
        })
    }

    fn spool_path(&self, tile: Tile) -> PathBuf {
        self.scratch.join(format!("{}-{}.jsonl", tile.0, tile.1))
    }

    fn append(&self, tile: Tile, bytes: &[u8]) -> Result<()> {
        let path = self.spool_path(tile);
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .with_context(|| format!("opening pileup spool {}", path.display()))?;
        file.write_all(bytes)
            .with_context(|| format!("writing pileup spool {}", path.display()))
    }

    fn flush(&mut self, tile: Tile) -> Result<()> {
        if let Some(bytes) = self.buffers.remove(&tile) {
            // This queue is bounded by MAX_BUFFERS, not the number of records.
            self.buffer_order.retain(|key| *key != tile);
            self.append(tile, &bytes)?;
        }
        Ok(())
    }

    fn write_record(&mut self, tile: Tile, bytes: &[u8]) -> Result<()> {
        if bytes.len() > BUFFER_BYTES {
            // Preserve preceding record order without growing the tile buffer
            // for one exceptional CIGAR. The current record already exists in
            // its caller; no second whole tile is allocated.
            self.flush(tile)?;
            return self.append(tile, bytes);
        }
        if self
            .buffers
            .get(&tile)
            .is_some_and(|buffer| buffer.len() + bytes.len() > BUFFER_BYTES)
        {
            self.flush(tile)?;
        }
        if !self.buffers.contains_key(&tile) {
            if self.buffers.len() == MAX_BUFFERS {
                let oldest = *self.buffer_order.front().unwrap();
                self.flush(oldest)?;
            }
            self.buffers.insert(tile, Vec::with_capacity(BUFFER_BYTES));
            self.buffer_order.push_back(tile);
        }
        self.buffers
            .get_mut(&tile)
            .unwrap()
            .extend_from_slice(bytes);
        Ok(())
    }

    pub(crate) fn deposit(&mut self, contig: usize, record: &PileupAlignment) -> Result<()> {
        let reference = *self
            .references
            .get(contig)
            .context("pileup target index is out of range")?;
        ensure!(
            reference.length > 0
                && record.start < reference.length
                && record.start < record.end
                && (reference.circular || record.end <= reference.length),
            "invalid pileup reference interval"
        );
        ensure!(
            record.query_start <= record.query_end && record.query_end <= record.query_length,
            "invalid pileup query interval"
        );
        // Serialize and escape once, then reuse the bytes in intersected tiles.
        let mut bytes = script_json(&serde_json::to_string(record)?).into_bytes();
        bytes.push(b'\n');
        for range in tile_ranges(record.start, record.end, reference) {
            for tile in range {
                let key = (contig, tile);
                self.write_record(key, &bytes)?;
                *self.tiles.entry(key).or_default() += 1;
            }
        }
        self.records[contig] += 1;
        Ok(())
    }

    /// Stream one tile into bounded script parts. No whole-tile record vector
    /// or complete serialized part is retained in memory.
    fn finish_tile(&self, contig: usize, tile: usize, expected: u64) -> Result<TileSummary> {
        let spool = self.spool_path((contig, tile));
        let mut reader = BufReader::new(File::open(&spool)?);
        let directory = self.output.join(format!("{contig:08}"));
        let mut line = String::new();
        let mut writer: Option<BufWriter<File>> = None;
        let (mut parts, mut records, mut part_records, mut part_bytes) = (0, 0u64, 0, 0);
        loop {
            line.clear();
            if reader.read_line(&mut line)? == 0 {
                break;
            }
            let json = line.strip_suffix('\n').unwrap_or(&line);
            if part_records > 0
                && (part_records == PART_RECORDS || part_bytes + json.len() > PART_BYTES)
            {
                let mut finished = writer.take().unwrap();
                finished.write_all(b"]});\n")?;
                finished.flush()?;
                part_records = 0;
                part_bytes = 0;
            }
            if writer.is_none() {
                let file = File::create(directory.join(format!("{tile:08}-{parts:04}.js")))?;
                let mut part = BufWriter::with_capacity(64 * 1024, file);
                write!(
                    part,
                    "window.turboasmPileupReceive(\"t:{contig}:{tile}:{parts}\",{{\"contig\":{contig},\"tile\":{tile},\"part\":{parts},\"alignments\":["
                )?;
                writer = Some(part);
                parts += 1;
            }
            let part = writer.as_mut().unwrap();
            if part_records > 0 {
                part.write_all(b",")?;
            }
            part.write_all(json.as_bytes())?;
            records += 1;
            part_records += 1;
            part_bytes += json.len();
        }
        if let Some(mut part) = writer {
            part.write_all(b"]});\n")?;
            part.flush()?;
        }
        ensure!(records == expected, "pileup spool record count mismatch");
        fs::remove_file(spool)?;
        Ok(TileSummary {
            tile,
            parts,
            records,
        })
    }

    pub(crate) fn finish(mut self) -> Result<()> {
        while let Some((&tile, _)) = self.buffers.first_key_value() {
            self.flush(tile)?;
        }
        for (contig, reference) in self.references.iter().enumerate() {
            let directory = self.output.join(format!("{contig:08}"));
            fs::create_dir_all(&directory)?;
            let mut tiles = Vec::new();
            for (&(_, tile), &records) in self.tiles.range((contig, 0)..=(contig, usize::MAX)) {
                tiles.push(self.finish_tile(contig, tile, records)?);
            }
            let manifest = Manifest {
                version: 1,
                contig,
                length: reference.length,
                circular: reference.circular,
                tile_bases: TILE_BASES,
                tiles,
                records: self.records[contig],
            };
            let json = script_json(&serde_json::to_string(&manifest)?);
            fs::write(
                directory.join("manifest.js"),
                format!("window.turboasmPileupReceive(\"m:{contig}\",{json});\n"),
            )?;
        }
        fs::remove_dir(&self.scratch)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn contig(length: usize, circular: bool) -> ContigRecord {
        ContigRecord {
            id: "test".into(),
            sequence: vec![b'A'; length],
            coverage: 1.0,
            circular,
        }
    }

    fn record(start: usize, end: usize) -> PileupAlignment {
        PileupAlignment {
            read: 3,
            alignment: 0,
            start,
            end,
            query_start: 5,
            query_end: end - start + 5,
            query_length: end - start + 12,
            reverse: false,
            mapq: 42,
            secondary: false,
            supplementary: false,
            left_clip: 5,
            right_clip: 7,
            cigar: format!("{}M", end - start),
        }
    }

    fn payload(path: &Path) -> Value {
        let js = fs::read_to_string(path).unwrap();
        let (_, json) = js.split_once(',').unwrap();
        serde_json::from_str(json.strip_suffix(");\n").unwrap()).unwrap()
    }

    #[test]
    fn tile_edges_preserve_whole_placements_without_phantom_next_tile() {
        let scratch = tempfile::tempdir().unwrap();
        let output = tempfile::tempdir().unwrap();
        let reference = contig(3 * TILE_BASES, false);
        let mut spools = PileupSpools::new(scratch.path(), output.path(), &[&reference]).unwrap();
        spools
            .deposit(0, &record(TILE_BASES - 10, TILE_BASES))
            .unwrap();
        let across = record(TILE_BASES - 5, TILE_BASES + 5);
        spools.deposit(0, &across).unwrap();
        spools.finish().unwrap();
        let directory = output.path().join("pileup/00000000");
        let manifest = payload(&directory.join("manifest.js"));
        assert_eq!(manifest["records"], 2);
        assert_eq!(manifest["tiles"][0]["records"], 2);
        assert_eq!(manifest["tiles"][1]["records"], 1);
        assert_eq!(manifest["tiles"].as_array().unwrap().len(), 2);
        let left = payload(&directory.join("00000000-0000.js"));
        let right = payload(&directory.join("00000001-0000.js"));
        assert_eq!(left["alignments"][1], right["alignments"][0]);
        assert_eq!(right["alignments"][0]["left_clip"], 5);
        assert_eq!(right["alignments"][0]["right_clip"], 7);
        assert_eq!(right["alignments"][0]["end"], TILE_BASES + 5);
    }

    #[test]
    fn circles_project_origin_crossings_and_multiple_turns_to_each_tile_once() {
        for length in [10_000, TILE_BASES, TILE_BASES + 10, 3 * TILE_BASES] {
            let scratch = tempfile::tempdir().unwrap();
            let output = tempfile::tempdir().unwrap();
            let reference = contig(length, true);
            let mut spools =
                PileupSpools::new(scratch.path(), output.path(), &[&reference]).unwrap();
            spools.deposit(0, &record(length - 5, length + 5)).unwrap();
            spools.deposit(0, &record(0, 2 * length + 20)).unwrap();
            spools.finish().unwrap();
            let directory = output.path().join("pileup/00000000");
            let manifest = payload(&directory.join("manifest.js"));
            assert_eq!(manifest["records"], 2);
            let tiles = manifest["tiles"].as_array().unwrap();
            assert_eq!(tiles.len(), length.div_ceil(TILE_BASES));
            for tile in tiles {
                let id = tile["tile"].as_u64().unwrap() as usize;
                let rows = payload(&directory.join(format!("{id:08}-0000.js")));
                let rows = rows["alignments"].as_array().unwrap();
                assert!(rows.iter().filter(|row| row["start"] == 0).count() == 1);
                assert!(rows.len() <= 2);
                if id == 0 || id == (length - 1) / TILE_BASES {
                    assert_eq!(rows.len(), 2);
                    assert!(rows.iter().any(|row| row["end"] == length + 5));
                }
            }
        }
    }

    #[test]
    fn empty_contigs_still_publish_manifests_without_empty_parts() {
        let scratch = tempfile::tempdir().unwrap();
        let output = tempfile::tempdir().unwrap();
        let reference = contig(1234, false);
        PileupSpools::new(scratch.path(), output.path(), &[&reference])
            .unwrap()
            .finish()
            .unwrap();
        let directory = output.path().join("pileup/00000000");
        let manifest = payload(&directory.join("manifest.js"));
        assert_eq!(manifest["records"], 0);
        assert_eq!(manifest["tiles"], serde_json::json!([]));
        assert_eq!(fs::read_dir(directory).unwrap().count(), 1);
    }

    #[test]
    fn parts_preserve_all_records_and_order_across_the_record_limit() {
        let scratch = tempfile::tempdir().unwrap();
        let output = tempfile::tempdir().unwrap();
        let reference = contig(1000, false);
        let mut spools = PileupSpools::new(scratch.path(), output.path(), &[&reference]).unwrap();
        for read in 0..(2 * PART_RECORDS + 3) {
            let mut row = record(10, 30);
            row.read = read as u64;
            spools.deposit(0, &row).unwrap();
        }
        spools.finish().unwrap();
        let directory = output.path().join("pileup/00000000");
        let manifest = payload(&directory.join("manifest.js"));
        assert_eq!(manifest["tiles"][0]["parts"], 3);
        let mut reads = Vec::new();
        for part in 0..3 {
            let file = payload(&directory.join(format!("00000000-{part:04}.js")));
            let rows = file["alignments"].as_array().unwrap();
            assert!(rows.len() <= PART_RECORDS);
            reads.extend(rows.iter().map(|row| row["read"].as_u64().unwrap()));
        }
        assert_eq!(
            reads,
            (0..(2 * PART_RECORDS + 3) as u64).collect::<Vec<_>>()
        );
    }

    #[test]
    fn part_byte_limit_and_exceptional_single_record_do_not_drop_data() {
        let scratch = tempfile::tempdir().unwrap();
        let output = tempfile::tempdir().unwrap();
        let reference = contig(100, false);
        let mut spools = PileupSpools::new(scratch.path(), output.path(), &[&reference]).unwrap();
        for read in 0..4 {
            let mut row = record(1, 2);
            row.read = read;
            row.cigar = "1M".repeat(if read == 2 {
                PART_BYTES
            } else {
                PART_BYTES / 3
            });
            spools.deposit(0, &row).unwrap();
            assert!(spools.buffers.len() <= MAX_BUFFERS);
            assert!(
                spools
                    .buffers
                    .values()
                    .all(|buffer| buffer.capacity() == BUFFER_BYTES)
            );
        }
        spools.finish().unwrap();
        let directory = output.path().join("pileup/00000000");
        let manifest = payload(&directory.join("manifest.js"));
        assert_eq!(manifest["records"], 4);
        let parts = manifest["tiles"][0]["parts"].as_u64().unwrap();
        assert_eq!(parts, 4);
        for part in 0..parts {
            let rows = payload(&directory.join(format!("00000000-{part:04}.js")));
            assert_eq!(rows["alignments"][0]["read"], part);
            assert_eq!(rows["alignments"].as_array().unwrap().len(), 1);
        }
    }

    #[test]
    fn active_tile_buffers_are_bounded_and_flushed_records_are_not_lost() {
        let scratch = tempfile::tempdir().unwrap();
        let output = tempfile::tempdir().unwrap();
        let reference = contig((MAX_BUFFERS + 3) * TILE_BASES, false);
        let mut spools = PileupSpools::new(scratch.path(), output.path(), &[&reference]).unwrap();
        for tile in 0..MAX_BUFFERS + 3 {
            spools
                .deposit(0, &record(tile * TILE_BASES, tile * TILE_BASES + 10))
                .unwrap();
            assert!(spools.buffers.len() <= MAX_BUFFERS);
            assert!(
                spools.buffers.values().map(Vec::capacity).sum::<usize>()
                    <= MAX_BUFFERS * BUFFER_BYTES
            );
        }
        // Return to a tile already flushed under buffer pressure.
        spools.deposit(0, &record(20, 30)).unwrap();
        spools.finish().unwrap();
        let directory = output.path().join("pileup/00000000");
        let manifest = payload(&directory.join("manifest.js"));
        assert_eq!(manifest["records"], MAX_BUFFERS + 4);
        assert_eq!(manifest["tiles"][0]["records"], 2);
        assert_eq!(
            payload(&directory.join("00000000-0000.js"))["alignments"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
    }

    #[test]
    fn script_encoding_round_trips_without_executable_html_tokens() {
        let value = serde_json::json!({"value":"</script>&\u{2028}\u{2029}"});
        let encoded = script_json(&serde_json::to_string(&value).unwrap());
        assert!(!encoded.contains('<'));
        assert!(!encoded.contains('>'));
        assert!(!encoded.contains('&'));
        assert!(!encoded.contains('\u{2028}'));
        assert!(!encoded.contains('\u{2029}'));
        assert_eq!(serde_json::from_str::<Value>(&encoded).unwrap(), value);
    }
}
