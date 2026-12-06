use anyhow::{Context, Result, bail};
use needletail::parse_fastx_file;
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

pub type ReadRecord = (String, Vec<u8>);

/// Needletail records borrow its buffer. Copy each record before advancing it.
pub fn read_fastx(paths: &[impl AsRef<Path>], min_length: usize) -> Result<Vec<ReadRecord>> {
    let mut reads = Vec::new();
    for path in paths {
        let path = path.as_ref();
        let mut reader =
            parse_fastx_file(path).with_context(|| format!("opening FASTX {}", path.display()))?;
        while let Some(record) = reader.next() {
            let record = record.with_context(|| format!("parsing {}", path.display()))?;
            if record.seq().len() < min_length {
                continue;
            }
            if record.seq().len() > u32::MAX as usize {
                bail!("read exceeds 32-bit coordinate range");
            }
            let id = String::from_utf8_lossy(record.id())
                .split_whitespace()
                .next()
                .unwrap_or("read")
                .to_owned();
            let sequence = record
                .seq()
                .iter()
                .map(|b| match b.to_ascii_uppercase() {
                    b'A' => b'A',
                    b'C' => b'C',
                    b'G' => b'G',
                    b'T' | b'U' => b'T',
                    _ => b'N',
                })
                .collect();
            reads.push((id, sequence));
        }
    }
    if reads.is_empty() {
        bail!("no reads passed --min-read-length");
    }
    Ok(reads)
}

pub fn write_fasta<'a>(
    path: &Path,
    records: impl IntoIterator<Item = (&'a str, &'a [u8])>,
) -> Result<()> {
    let mut out =
        BufWriter::new(File::create(path).with_context(|| format!("creating {}", path.display()))?);
    for (id, seq) in records {
        writeln!(out, ">{id}")?;
        for line in seq.chunks(80) {
            out.write_all(line)?;
            out.write_all(b"\n")?;
        }
    }
    out.flush()?;
    Ok(())
}

pub fn reverse_complement(seq: &[u8]) -> Vec<u8> {
    seq.iter()
        .rev()
        .map(|b| match b {
            b'A' => b'T',
            b'C' => b'G',
            b'G' => b'C',
            b'T' => b'A',
            _ => b'N',
        })
        .collect()
}
