//! Temporary lossless sequence storage between assembly phases.
use anyhow::{Context, Result, ensure};
use std::{fs::File, io::Write, path::Path};
#[derive(Clone, Copy, Debug)]
pub(crate) struct SequenceSpan {
    offset: u64,
    pub(crate) bases: usize,
    packed: bool,
}
pub(crate) struct SequenceSpool {
    #[cfg(not(unix))]
    read_cursor: std::sync::Mutex<File>,
    file: File,
    end: u64,
}
impl SequenceSpool {
    pub(crate) fn new(directory: &Path) -> Result<Self> {
        let file = tempfile::tempfile_in(directory).context("creating temporary sequence spool")?;
        Ok(Self {
            #[cfg(not(unix))]
            read_cursor: std::sync::Mutex::new(file.try_clone()?),
            file,
            end: 0,
        })
    }
    pub(crate) fn push(&mut self, sequence: &[u8]) -> Result<SequenceSpan> {
        let mut packed = vec![0u8; sequence.len().div_ceil(4)];
        let mut canonical = true;
        for (i, &base) in sequence.iter().enumerate() {
            let code = match base {
                b'A' => 0,
                b'C' => 1,
                b'G' => 2,
                b'T' => 3,
                _ => {
                    canonical = false;
                    break;
                }
            };
            packed[i / 4] |= code << ((i % 4) * 2);
        }
        let bytes = if canonical {
            packed.as_slice()
        } else {
            sequence
        };
        let span = SequenceSpan {
            offset: self.end,
            bases: sequence.len(),
            packed: canonical,
        };
        self.file
            .write_all(bytes)
            .context("writing temporary sequence spool")?;
        self.end = self
            .end
            .checked_add(bytes.len() as u64)
            .context("sequence spool offset overflow")?;
        Ok(span)
    }
    pub(crate) fn read(&self, span: SequenceSpan) -> Result<Vec<u8>> {
        let size = if span.packed {
            span.bases.div_ceil(4)
        } else {
            span.bases
        };
        ensure!(
            span.offset
                .checked_add(size as u64)
                .is_some_and(|end| end <= self.end),
            "sequence spool interval outside file"
        );
        let mut bytes = vec![0; size];
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.read_exact_at(&mut bytes, span.offset)?;
        }
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let mut file = self
                .read_cursor
                .lock()
                .map_err(|_| anyhow::anyhow!("sequence spool cursor lock poisoned"))?;
            file.seek(SeekFrom::Start(span.offset))?;
            file.read_exact(&mut bytes)?;
        }
        if span.packed {
            Ok((0..span.bases)
                .map(|i| b"ACGT"[((bytes[i / 4] >> ((i % 4) * 2)) & 3) as usize])
                .collect())
        } else {
            Ok(bytes)
        }
    }
}
