//! The two fixed-table hash operations used by the ANI sketcher.
//!
//! Derived from tab-hash 0.4.0 (MIT). Original attribution is retained in
//! LICENSE. Random construction, serialization, unrelated
//! hash families and the upstream C reference build are not part of this module.

pub(crate) struct Tab64Simple {
    table: [[u64; 256]; 8],
}

impl Tab64Simple {
    pub(super) fn with_table(table: [[u64; 256]; 8]) -> Self {
        Self { table }
    }

    pub(super) fn hash(&self, key: u64) -> u64 {
        let mut hash = 0;
        for (row, byte) in self.table.iter().zip(key.to_le_bytes()) {
            hash ^= row[usize::from(byte)];
        }
        hash
    }
}

pub(crate) struct Tab64Twisted {
    table: [[u128; 256]; 8],
}

impl Tab64Twisted {
    pub(super) fn with_table(table: [[u128; 256]; 8]) -> Self {
        Self { table }
    }

    pub(super) fn hash(&self, key: u64) -> u64 {
        let bytes = key.to_le_bytes();
        let mut hash = 0;
        for (row, &byte) in self.table[..7].iter().zip(&bytes[..7]) {
            hash ^= row[usize::from(byte)];
        }
        let last = bytes[7] ^ (hash & 0xff) as u8;
        hash ^= self.table[7][usize::from(last)];
        (hash >> 64) as u64
    }
}
