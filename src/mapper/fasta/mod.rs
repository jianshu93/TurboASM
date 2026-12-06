pub mod reader;
pub mod record;

pub use reader::{FastxError, Reader, open, parse_fasta_bytes};
pub use record::Record;

pub use reader::read_fasta;
