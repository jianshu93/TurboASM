//! Exact k-min-mer lookup with native-size fingerprints and packed spellings.
//!
//! Fingerprints select a collision chain; complete tokens decide equality.
//! Rebinding keys to windows of shared unitig spellings avoids storing a full
//! long k-min-mer for every graph position without changing key identity.
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{cmp::Ordering, collections::HashMap};

const NONE: u32 = u32::MAX;
const REVERSE: u64 = 1 << 63;
const DEAD: u64 = 1 << 62;
const OFFSET: u64 = DEAD - 1;

#[derive(Clone, Debug, Serialize, Deserialize)]
enum PackedWords {
    Narrow(#[serde(deserialize_with = "crate::graph_spill_serde::deserialize_exact_vec")] Vec<u32>),
    Wide(#[serde(deserialize_with = "crate::graph_spill_serde::deserialize_exact_vec")] Vec<u64>),
}

/// Owned graph spelling. Small windowed/native tokens remain four bytes in
/// memory; a high token promotes the path without discarding any high bits.
/// Serialization deliberately remains the historical sequence of u64 values.
#[derive(Clone, Debug)]
pub struct PackedTokens(PackedWords);

impl Default for PackedTokens {
    fn default() -> Self {
        Self(PackedWords::Narrow(Vec::new()))
    }
}
impl From<Vec<u64>> for PackedTokens {
    fn from(tokens: Vec<u64>) -> Self {
        if tokens.iter().all(|&token| u32::try_from(token).is_ok()) {
            Self(PackedWords::Narrow(
                tokens.into_iter().map(|v| v as u32).collect(),
            ))
        } else {
            Self(PackedWords::Wide(tokens))
        }
    }
}
impl PackedTokens {
    pub fn with_capacity(count: usize, token_bytes: usize) -> Self {
        assert!(matches!(token_bytes, 4 | 8));
        let mut words = PackedWords::new(token_bytes);
        words.reserve_exact(count);
        Self(words)
    }
    pub fn from_view(tokens: KeyRef<'_>) -> Self {
        let mut words = PackedWords::new(if tokens.iter().all(|v| u32::try_from(v).is_ok()) {
            4
        } else {
            8
        });
        words.reserve_exact(tokens.len());
        words.push(tokens);
        Self(words)
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn token_bytes(&self) -> usize {
        self.0.width()
    }
    pub fn payload_bytes(&self) -> usize {
        self.0.bytes()
    }
    pub fn view(&self) -> KeyRef<'_> {
        self.0.view(0, self.len())
    }
    pub fn token(&self, position: usize) -> u64 {
        self.view().token(position)
    }
    pub fn iter(&self) -> impl ExactSizeIterator<Item = u64> + DoubleEndedIterator + '_ {
        self.view().iter()
    }
    pub fn windows(&self, k: usize) -> impl ExactSizeIterator<Item = KeyRef<'_>> + '_ {
        self.view().windows(k)
    }
    pub fn to_vec(&self) -> Vec<u64> {
        self.view().to_vec()
    }
    pub fn into_vec(self) -> Vec<u64> {
        match self.0 {
            PackedWords::Narrow(words) => words.into_iter().map(u64::from).collect(),
            PackedWords::Wide(words) => words,
        }
    }
    pub fn push(&mut self, token: u64) {
        self.0
            .push(KeyRef::from_slice(std::slice::from_ref(&token)));
    }
    pub fn extend_view(&mut self, tokens: KeyRef<'_>) {
        self.0.push(tokens);
    }
    pub fn reverse(&mut self) {
        match &mut self.0 {
            PackedWords::Narrow(v) => v.reverse(),
            PackedWords::Wide(v) => v.reverse(),
        }
    }
    pub fn truncate(&mut self, length: usize) {
        match &mut self.0 {
            PackedWords::Narrow(v) => v.truncate(length),
            PackedWords::Wide(v) => v.truncate(length),
        }
    }
}
impl Serialize for PackedTokens {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.view().serialize(serializer)
    }
}
impl<'de> Deserialize<'de> for PackedTokens {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TokensVisitor;
        impl<'de> serde::de::Visitor<'de> for TokensVisitor {
            type Value = PackedTokens;
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a sequence of unsigned 64-bit minimizer tokens")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut sequence: A,
            ) -> Result<Self::Value, A::Error> {
                let mut tokens = PackedTokens::default();
                if let Some(count) = sequence.size_hint() {
                    tokens.0.reserve_exact(count);
                }
                while let Some(token) = sequence.next_element::<u64>()? {
                    tokens.push(token);
                }
                Ok(tokens)
            }
        }
        deserializer.deserialize_seq(TokensVisitor)
    }
}
impl PackedWords {
    fn new(bytes: usize) -> Self {
        if bytes == 4 {
            Self::Narrow(Vec::new())
        } else {
            Self::Wide(Vec::new())
        }
    }
    fn len(&self) -> usize {
        match self {
            Self::Narrow(v) => v.len(),
            Self::Wide(v) => v.len(),
        }
    }
    fn capacity(&self) -> usize {
        match self {
            Self::Narrow(v) => v.capacity(),
            Self::Wide(v) => v.capacity(),
        }
    }
    fn bytes(&self) -> usize {
        match self {
            Self::Narrow(v) => v.len() * 4,
            Self::Wide(v) => v.len() * 8,
        }
    }
    fn width(&self) -> usize {
        match self {
            Self::Narrow(_) => 4,
            Self::Wide(_) => 8,
        }
    }
    fn reserve_exact(&mut self, words: usize) {
        match self {
            Self::Narrow(v) => v.reserve_exact(words),
            Self::Wide(v) => v.reserve_exact(words),
        }
    }
    fn shrink_to_fit(&mut self) {
        match self {
            Self::Narrow(v) => v.shrink_to_fit(),
            Self::Wide(v) => v.shrink_to_fit(),
        }
    }
    fn view(&self, start: u64, k: usize) -> KeyRef<'_> {
        let offset = (start & OFFSET) as usize;
        let reverse = start & REVERSE != 0;
        match self {
            Self::Narrow(words) => KeyRef::Narrow(&words[offset..offset + k], reverse),
            Self::Wide(words) => KeyRef::Wide(&words[offset..offset + k], reverse),
        }
    }
    fn push(&mut self, word: KeyRef<'_>) -> u64 {
        let start = self.len() as u64;
        assert!(start < OFFSET, "packed key arena exceeds offset capacity");
        if matches!(self, Self::Narrow(_)) && word.iter().any(|v| v > u32::MAX as u64) {
            let Self::Narrow(words) = std::mem::replace(self, Self::Wide(Vec::new())) else {
                unreachable!()
            };
            *self = Self::Wide(words.into_iter().map(u64::from).collect());
        }
        match self {
            Self::Narrow(words) => words.extend(word.iter().map(|v| v as u32)),
            Self::Wide(words) => words.extend(word.iter()),
        }
        start
    }
}

/// Borrowed canonical key; reverse storage never needs a reversed allocation.
#[derive(Clone, Copy, Debug)]
pub enum KeyRef<'a> {
    Narrow(&'a [u32], bool),
    Wide(&'a [u64], bool),
}
impl<'a> KeyRef<'a> {
    pub fn from_slice(words: &'a [u64]) -> Self {
        Self::Wide(words, false)
    }
    pub fn canonical(words: &'a [u64]) -> Self {
        Self::Wide(words, words.iter().rev().cmp(words.iter()).is_lt())
    }
    pub fn reversed(self) -> Self {
        match self {
            Self::Narrow(v, r) => Self::Narrow(v, !r),
            Self::Wide(v, r) => Self::Wide(v, !r),
        }
    }
    pub fn canonicalized(self) -> Self {
        if self.iter().rev().cmp(self.iter()).is_lt() {
            self.reversed()
        } else {
            self
        }
    }
    pub fn slice(self, start: usize, end: usize) -> Self {
        assert!(start <= end && end <= self.len());
        match self {
            Self::Narrow(v, false) => Self::Narrow(&v[start..end], false),
            Self::Wide(v, false) => Self::Wide(&v[start..end], false),
            Self::Narrow(v, true) => Self::Narrow(&v[v.len() - end..v.len() - start], true),
            Self::Wide(v, true) => Self::Wide(&v[v.len() - end..v.len() - start], true),
        }
    }
    pub fn windows(self, k: usize) -> impl ExactSizeIterator<Item = Self> + 'a {
        assert!(k > 0);
        let count = if self.len() < k {
            0
        } else {
            self.len() - k + 1
        };
        (0..count).map(move |start| self.slice(start, start + k))
    }
    pub fn len(self) -> usize {
        match self {
            Self::Narrow(v, _) => v.len(),
            Self::Wide(v, _) => v.len(),
        }
    }
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }
    pub fn token(self, position: usize) -> u64 {
        let (length, reverse) = match self {
            Self::Narrow(v, r) => (v.len(), r),
            Self::Wide(v, r) => (v.len(), r),
        };
        let i = if reverse {
            length - 1 - position
        } else {
            position
        };
        match self {
            Self::Narrow(v, _) => v[i] as u64,
            Self::Wide(v, _) => v[i],
        }
    }
    pub fn iter(self) -> impl ExactSizeIterator<Item = u64> + DoubleEndedIterator + 'a {
        (0..self.len()).map(move |i| self.token(i))
    }
    pub fn to_vec(self) -> Vec<u64> {
        self.iter().collect()
    }
    pub fn fingerprint(self) -> u128 {
        fingerprint(self)
    }
}
impl PartialEq for KeyRef<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.iter().eq(other.iter())
    }
}
impl Eq for KeyRef<'_> {}
impl PartialOrd for KeyRef<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for KeyRef<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.iter().cmp(other.iter())
    }
}
impl Serialize for KeyRef<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut sequence = serializer.serialize_seq(Some(self.len()))?;
        for token in self.iter() {
            sequence.serialize_element(&token)?;
        }
        sequence.end()
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct Entry {
    start: u64,
    value: u32,
    next: u32,
}

/// Compact exact table. Live entry IDs remain stable until explicit compaction.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KeyTable {
    k: usize,
    // u128 has 16-byte alignment, padding a (u128,u32) bucket to 32 bytes.
    // Two u64 words retain every fingerprint bit in a 24-byte bucket.
    #[serde(with = "fingerprint_index_wire")]
    index: HashMap<[u64; 2], u32>,
    #[serde(deserialize_with = "crate::graph_spill_serde::deserialize_exact_vec")]
    entries: Vec<Entry>,
    words: PackedWords,
    live: usize,
}

/// Preserve the old u128 map-key wire representation (decimal keys in JSON,
/// 16 little-endian bytes in bincode), independently of bucket layout.
mod fingerprint_index_wire {
    use super::*;
    pub fn serialize<S: serde::Serializer>(
        index: &HashMap<[u64; 2], u32>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(index.len()))?;
        for (&[low, high], value) in index {
            map.serialize_entry(&((u128::from(high) << 64) | u128::from(low)), value)?;
        }
        map.end()
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<HashMap<[u64; 2], u32>, D::Error> {
        struct IndexVisitor;
        impl<'de> serde::de::Visitor<'de> for IndexVisitor {
            type Value = HashMap<[u64; 2], u32>;
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a map from 128-bit fingerprints to key IDs")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut input: A,
            ) -> Result<Self::Value, A::Error> {
                let mut index = HashMap::with_capacity(input.size_hint().unwrap_or(0));
                while let Some((hash, id)) = input.next_entry::<u128, u32>()? {
                    index.insert([hash as u64, (hash >> 64) as u64], id);
                }
                Ok(index)
            }
        }
        deserializer.deserialize_map(IndexVisitor)
    }
}
impl KeyTable {
    pub fn new(k: usize, token_bytes: usize) -> Self {
        assert!(matches!(token_bytes, 4 | 8));
        Self {
            k,
            index: HashMap::new(),
            entries: Vec::new(),
            words: PackedWords::new(token_bytes),
            live: 0,
        }
    }
    pub fn with_capacity(k: usize, token_bytes: usize, capacity: usize) -> Self {
        let mut table = Self::new(k, token_bytes);
        table.index.reserve(capacity);
        table.entries.reserve(capacity);
        table
    }
    pub fn len(&self) -> usize {
        self.live
    }
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }
    pub fn k(&self) -> usize {
        self.k
    }
    pub fn token_bytes(&self) -> usize {
        self.words.width()
    }
    pub fn spelling_bytes(&self) -> usize {
        self.words.bytes()
    }
    pub(crate) fn log_storage(&self, k: usize, phase: &str) {
        log::debug!(
            "k'={k} key storage after {phase}: {} live; entries {}/{} slots ({:.3} GB allocated); fingerprints {}/{} capacity; spellings {}/{} tokens ({:.3} GB allocated, {}-byte tokens)",
            self.live,
            self.entries.len(),
            self.entries.capacity(),
            self.entries.capacity() as f64 * std::mem::size_of::<Entry>() as f64 / 1e9,
            self.index.len(),
            self.index.capacity(),
            self.words.len(),
            self.words.capacity(),
            self.words.capacity() as f64 * self.words.width() as f64 / 1e9,
            self.words.width(),
        );
    }
    pub fn key_view(&self, index: usize) -> KeyRef<'_> {
        self.words.view(self.entries[index].start, self.k)
    }
    pub fn abundance_at(&self, index: usize) -> u32 {
        self.entries[index].value
    }
    pub fn live_ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.start & DEAD == 0)
            .map(|(i, _)| i as u32)
    }
    pub fn sorted_ids(&self) -> Vec<u32> {
        let mut ids: Vec<_> = self.live_ids().collect();
        ids.par_sort_unstable_by(|a, b| {
            self.key_view(*a as usize).cmp(&self.key_view(*b as usize))
        });
        ids
    }
    pub fn iter(&self) -> impl Iterator<Item = (KeyRef<'_>, &u32)> {
        self.entries
            .iter()
            .filter(|e| e.start & DEAD == 0)
            .map(|e| (self.words.view(e.start, self.k), &e.value))
    }
    pub fn par_iter(&self) -> impl ParallelIterator<Item = (KeyRef<'_>, &u32)> {
        self.entries
            .par_iter()
            .filter(|e| e.start & DEAD == 0)
            .map(|e| (self.words.view(e.start, self.k), &e.value))
    }
    fn find_view(&self, key: KeyRef<'_>) -> Option<usize> {
        if key.len() != self.k {
            return None;
        }
        let mut at = *self.index.get(&fingerprint_words(key))?;
        while at != NONE {
            let entry = &self.entries[at as usize];
            if self.words.view(entry.start, self.k) == key {
                return Some(at as usize);
            }
            at = entry.next;
        }
        None
    }
    pub fn get(&self, key: &[u64]) -> Option<&u32> {
        self.get_view(KeyRef::from_slice(key))
    }
    pub fn get_view(&self, key: KeyRef<'_>) -> Option<&u32> {
        self.find_view(key).map(|i| &self.entries[i].value)
    }
    pub fn get_mut(&mut self, key: &[u64]) -> Option<&mut u32> {
        self.get_mut_view(KeyRef::from_slice(key))
    }
    pub fn get_mut_view(&mut self, key: KeyRef<'_>) -> Option<&mut u32> {
        let i = self.find_view(key)?;
        Some(&mut self.entries[i].value)
    }
    pub fn contains_key(&self, key: &[u64]) -> bool {
        self.contains_view(KeyRef::from_slice(key))
    }
    pub fn contains_view(&self, key: KeyRef<'_>) -> bool {
        self.find_view(key).is_some()
    }
    pub fn insert(&mut self, key: Vec<u64>, value: u32) -> Option<u32> {
        self.insert_slice(&key, value)
    }
    pub fn insert_slice(&mut self, key: &[u64], value: u32) -> Option<u32> {
        self.insert_view(KeyRef::from_slice(key), value)
    }
    pub fn insert_view(&mut self, key: KeyRef<'_>, value: u32) -> Option<u32> {
        assert_eq!(key.len(), self.k);
        if let Some(i) = self.find_view(key) {
            return Some(std::mem::replace(&mut self.entries[i].value, value));
        }
        let hash = fingerprint_words(key);
        let id = u32::try_from(self.entries.len()).expect("key table exceeds u32 capacity");
        assert!(id != NONE, "key table exceeds u32 capacity");
        let next = self.index.insert(hash, id).unwrap_or(NONE);
        let start = self.words.push(key);
        self.entries.push(Entry { start, value, next });
        self.live += 1;
        None
    }

    /// Apply native selected-unitig refinement before removing untouched
    /// abundance-one keys. An original singleton stays addressable so a later
    /// supported selection can update its existing entry/spelling in place.
    /// A selection with abundance one must still treat that singleton as absent.
    /// The caller finishes the batch with `retain(|_, value| *value != 1)`.
    pub(crate) fn refine_abundance_view(&mut self, key: KeyRef<'_>, abundance: u32) {
        if abundance == 1 {
            if let Some(value) = self.get_mut_view(key) {
                if *value != 1 {
                    *value = 0;
                }
            }
        } else {
            self.insert_view(key, abundance);
        }
    }
    pub fn insert_if_absent(&mut self, key: Vec<u64>, value: u32) {
        if !self.contains_key(&key) {
            self.insert(key, value);
        }
    }
    pub fn extend(&mut self, records: impl IntoIterator<Item = (Vec<u64>, u32)>) {
        for (key, value) in records {
            self.insert(key, value);
        }
    }
    pub fn append_path(&mut self, path: &[u64]) -> u64 {
        self.append_path_view(KeyRef::from_slice(path))
    }
    pub fn append_path_view(&mut self, path: KeyRef<'_>) -> u64 {
        self.words.push(path)
    }
    /// Add a canonical key referring to an already packed source path.
    pub fn insert_window(&mut self, path: u64, offset: usize, word: &[u64], value: u32) {
        self.insert_window_view(path, offset, KeyRef::from_slice(word), value)
    }
    pub fn insert_window_view(&mut self, path: u64, offset: usize, word: KeyRef<'_>, value: u32) {
        assert_eq!(word.len(), self.k);
        let key = word.canonicalized();
        if self.find_view(key).is_some() {
            return;
        }
        let hash = fingerprint_words(key);
        let id = u32::try_from(self.entries.len()).expect("key table exceeds u32 capacity");
        assert_ne!(id, NONE, "key table exceeds u32 capacity");
        let next = self.index.insert(hash, id).unwrap_or(NONE);
        let reverse = word.iter().rev().cmp(word.iter()).is_lt();
        self.entries.push(Entry {
            start: (path + offset as u64) | if reverse { REVERSE } else { 0 },
            value,
            next,
        });
        self.live += 1;
    }
    /// Merge exact keys in lexical order while copying only the union of the
    /// accepted source windows. Duplicates never leave unused full-read copies.
    pub fn extend_table(&mut self, other: Self) {
        assert_eq!(self.k, other.k);
        let accepted: Vec<_> = other
            .sorted_ids()
            .into_iter()
            .filter(|&id| self.find_view(other.key_view(id as usize)).is_none())
            .collect();
        if accepted.is_empty() {
            return;
        }
        let mut spans: Vec<_> = accepted
            .iter()
            .map(|&id| {
                let start = other.entries[id as usize].start & OFFSET;
                (start, start + self.k as u64)
            })
            .collect();
        spans.sort_unstable();
        let mut merged: Vec<(u64, u64, u64)> = Vec::new();
        for (start, end) in spans {
            if let Some(last) = merged.last_mut() {
                if start <= last.1 {
                    last.1 = last.1.max(end);
                    continue;
                }
            }
            merged.push((start, end, 0));
        }
        for span in &mut merged {
            span.2 = self
                .words
                .push(other.words.view(span.0, (span.1 - span.0) as usize));
        }
        for id in accepted {
            let old = other.entries[id as usize];
            let start = old.start & OFFSET;
            let group = merged.partition_point(|span| span.0 <= start) - 1;
            let relocated = merged[group].2 + start - merged[group].0;
            let hash = fingerprint_words(other.key_view(id as usize));
            let id = u32::try_from(self.entries.len()).expect("key table exceeds u32 capacity");
            assert_ne!(id, NONE, "key table exceeds u32 capacity");
            let next = self.index.insert(hash, id).unwrap_or(NONE);
            self.entries.push(Entry {
                start: relocated | (old.start & REVERSE),
                value: old.value,
                next,
            });
            self.live += 1;
        }
    }
    pub fn retain(&mut self, mut keep: impl FnMut(KeyRef<'_>, &mut u32) -> bool) {
        let words = &self.words;
        let entries = &mut self.entries;
        let k = self.k;
        let live = &mut self.live;
        self.index.retain(|_, head| {
            let mut at = *head;
            let mut first = NONE;
            let mut last = NONE;
            while at != NONE {
                let i = at as usize;
                let next = entries[i].next;
                let retain = keep(words.view(entries[i].start, k), &mut entries[i].value);
                if retain {
                    if first == NONE {
                        first = at;
                    } else {
                        entries[last as usize].next = at;
                    }
                    last = at;
                    entries[i].next = NONE;
                } else {
                    entries[i].start |= DEAD;
                    *live -= 1;
                }
                at = next;
            }
            *head = first;
            first != NONE
        });
    }

    /// Compact removed entry slots once the current graph pass no longer uses
    /// dense key IDs. All live iteration order, chains and abundances survive.
    pub fn compact_entries(&mut self) {
        if self.entries.len() == self.live {
            return;
        }
        // A rank directory maps old IDs to their stable compacted positions.
        // One live bit per slot and one u32 prefix per 64 slots use 3/16 byte
        // per entry instead of a four-byte remap, while preserving arbitrary
        // collision-chain order without hashing or replacing the index.
        let blocks = self.entries.len().div_ceil(64);
        let mut live_bits = Vec::with_capacity(blocks);
        let mut prefixes = Vec::with_capacity(blocks);
        let mut count = 0u32;
        for chunk in self.entries.chunks(64) {
            prefixes.push(count);
            let bits = chunk.iter().enumerate().fold(0u64, |bits, (i, entry)| {
                bits | (u64::from(entry.start & DEAD == 0) << i)
            });
            count = count
                .checked_add(bits.count_ones())
                .expect("key table exceeds u32 capacity");
            live_bits.push(bits);
        }
        debug_assert_eq!(count as usize, self.live);
        let remap = |id: u32| {
            let block = id as usize / 64;
            let bit = id % 64;
            debug_assert_ne!(live_bits[block] & (1u64 << bit), 0);
            prefixes[block] + (live_bits[block] & ((1u64 << bit) - 1)).count_ones()
        };
        for head in self.index.values_mut() {
            *head = remap(*head);
        }
        for entry in &mut self.entries {
            if entry.start & DEAD == 0 && entry.next != NONE {
                entry.next = remap(entry.next);
            }
        }
        self.entries.retain(|entry| entry.start & DEAD == 0);
        // Do not shrink buffers while export/refinement retains the raw graph,
        // selected paths and new output records. The caller can release those
        // owners before explicitly requesting the capacity reduction below.
    }

    pub(crate) fn shrink_buffers(&mut self) {
        self.entries.shrink_to_fit();
        self.index.shrink_to_fit();
    }

    /// Point keys into shared unitig spellings. Keys absent from these paths
    /// retain their exact spelling in a compact fallback portion of the arena.
    pub fn rebind_paths<'a>(&mut self, paths: impl Iterator<Item = &'a [u64]> + Clone) {
        self.rebind_views(paths.map(KeyRef::from_slice))
    }
    pub fn rebind_views<'a>(&mut self, paths: impl Iterator<Item = KeyRef<'a>> + Clone) {
        let mut words = PackedWords::new(self.words.width());
        let path_words = paths
            .clone()
            .filter(|path| path.len() >= self.k)
            .map(KeyRef::len)
            .sum();
        words.reserve_exact(path_words);
        // Live entries are the only entries reachable through `index`. Reuse
        // their DEAD bit to mark relocation into the new arena; removed entries
        // already carry that bit, but cannot occur in a collision chain. This
        // avoids an additional u64 start for every table slot while both
        // spelling arenas and the raw graph are resident.
        for path in paths {
            if path.len() < self.k {
                continue;
            }
            let base = words.push(path);
            for (offset, window) in path.windows(self.k).enumerate() {
                let view = window.canonicalized();
                let mut at = self
                    .index
                    .get(&fingerprint_words(view))
                    .copied()
                    .unwrap_or(NONE);
                while at != NONE {
                    let entry = self.entries[at as usize];
                    // A chain can contain both relocated and original keys.
                    // Always compare full spellings, including after a hash
                    // collision or when a path presents the same key again.
                    let source = if entry.start & DEAD != 0 {
                        &words
                    } else {
                        &self.words
                    };
                    if source.view(entry.start, self.k) == view {
                        if entry.start & DEAD == 0 {
                            let reverse = window.iter().rev().cmp(window.iter()).is_lt();
                            self.entries[at as usize].start =
                                (base + offset as u64) | if reverse { REVERSE } else { 0 } | DEAD;
                        }
                        break;
                    }
                    at = entry.next;
                }
            }
        }
        // Unbound live entries alone still have a clear DEAD bit. Append their
        // fallbacks in stable entry order, preserving the historical layout.
        for entry in &mut self.entries {
            if entry.start & DEAD == 0 {
                entry.start = words.push(self.words.view(entry.start, self.k)) | DEAD;
            }
        }
        // Clear the temporary marker only on live collision chains. Removed
        // slots retain their DEAD marker, stored offset and stable IDs.
        for &head in self.index.values() {
            let mut at = head;
            while at != NONE {
                let entry = &mut self.entries[at as usize];
                entry.start &= !DEAD;
                at = entry.next;
            }
        }
        // Release the original arena before shrink_to_fit can allocate a
        // smaller replacement, avoiding three overlapping spelling buffers.
        self.words = words;
        self.words.shrink_to_fit();
        self.entries.shrink_to_fit();
    }
}

#[cfg(test)]
mod compaction_tests {
    use super::*;

    fn compact_reference(table: &mut KeyTable) {
        if table.entries.len() == table.live {
            return;
        }
        let mut remap = vec![NONE; table.entries.len()];
        let mut end = 0;
        for old in 0..table.entries.len() {
            let entry = table.entries[old];
            if entry.start & DEAD == 0 {
                remap[old] = end as u32;
                table.entries[end] = entry;
                end += 1;
            }
        }
        table.entries.truncate(end);
        for head in table.index.values_mut() {
            *head = remap[*head as usize];
        }
        for entry in &mut table.entries {
            if entry.next != NONE {
                entry.next = remap[entry.next as usize];
            }
        }
        table.entries.shrink_to_fit();
        table.index.shrink_to_fit();
    }

    fn assert_same(actual: &KeyTable, expected: &KeyTable) {
        assert_eq!(actual.k, expected.k);
        assert_eq!(actual.live, expected.live);
        assert_eq!(actual.index, expected.index);
        assert_eq!(
            actual
                .entries
                .iter()
                .map(|e| (e.start, e.value, e.next))
                .collect::<Vec<_>>(),
            expected
                .entries
                .iter()
                .map(|e| (e.start, e.value, e.next))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            bincode::serialize(&actual.words).unwrap(),
            bincode::serialize(&expected.words).unwrap()
        );
    }

    #[test]
    fn compact_rank_directory_matches_original_across_block_boundaries() {
        for width in [4, 8] {
            for count in [0, 1, 2, 63, 64, 65, 127, 128, 129, 4099] {
                for modulus in [1, 2, 3, 17, 129] {
                    let mut table = KeyTable::new(4, width);
                    for i in 0..count {
                        let value = if width == 4 { i } else { i | (1u64 << 40) };
                        table.insert_slice(&[value, value + 1, value + 2, value + 3], i as u32);
                    }
                    table.retain(|_, value| *value % modulus != 0);
                    let mut expected = table.clone();
                    compact_reference(&mut expected);
                    let (entry_capacity, index_capacity) =
                        (table.entries.capacity(), table.index.capacity());
                    table.compact_entries();
                    assert_same(&table, &expected);
                    assert_eq!(table.entries.capacity(), entry_capacity);
                    assert_eq!(table.index.capacity(), index_capacity);
                    for (key, value) in expected.iter() {
                        assert_eq!(table.get_view(key), Some(value));
                    }
                    table.shrink_buffers();
                    assert_same(&table, &expected);
                    table.compact_entries();
                    assert_same(&table, &expected);
                }
            }
        }
    }

    #[test]
    fn compact_preserves_arbitrary_collision_chain_order() {
        let mut table = KeyTable::new(3, 4);
        for i in 0..131 {
            table.insert_slice(&[i, i + 1, i + 2], i as u32);
        }
        // Use a synthetic single fingerprint chain with nonmonotonic IDs.
        // Compaction must preserve its links instead of rebuilding by key hash
        // or assuming collision-chain IDs descend in insertion order.
        let order: Vec<_> = (0..131).step_by(2).chain((1..131).step_by(2)).collect();
        table.index.clear();
        table.index.insert([19, 23], order[0] as u32);
        for (i, &id) in order.iter().enumerate() {
            table.entries[id].next = order.get(i + 1).map_or(NONE, |&next| next as u32);
        }
        table.retain(|_, value| *value % 5 != 0);
        let mut expected = table.clone();
        compact_reference(&mut expected);
        table.compact_entries();
        assert_same(&table, &expected);
        table.shrink_buffers();
        assert_same(&table, &expected);
    }

    fn canonical_records(table: &KeyTable) -> Vec<(Vec<u64>, u32)> {
        let mut records: Vec<_> = table
            .iter()
            .map(|(key, &value)| (key.to_vec(), value))
            .collect();
        records.sort_unstable();
        records
    }

    #[test]
    fn deferred_singleton_removal_preserves_overlapping_refinements() {
        for width in [4, 8] {
            let base = if width == 4 { 0 } else { 1u64 << 40 };
            let keys: Vec<_> = (0..193)
                .map(|i| {
                    vec![
                        base + 8 * i,
                        base + 8 * i + 3,
                        base + 8 * i + 2,
                        base + 8 * i + 5,
                    ]
                })
                .collect();
            let mut original = KeyTable::new(4, width);
            for (i, key) in keys[..129].iter().enumerate() {
                original.insert_slice(key, (i % 6) as u32);
            }
            let mut reference = original.clone();
            let mut actual = original;
            reference.retain(|_, value| *value != 1);
            let mut random = 91u64;
            for abundance in [0, 1, 2, 3, u32::MAX].into_iter().cycle().take(1000) {
                random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
                let key = KeyRef::from_slice(&keys[(random >> 32) as usize % keys.len()]);
                if abundance == 1 {
                    if let Some(value) = reference.get_mut_view(key) {
                        *value = 0;
                    }
                } else {
                    reference.insert_view(key, abundance);
                }
                actual.refine_abundance_view(key, abundance);
            }
            actual.retain(|_, value| *value != 1);
            assert_eq!(canonical_records(&actual), canonical_records(&reference));
            actual.compact_entries();
            compact_reference(&mut reference);
            assert_eq!(canonical_records(&actual), canonical_records(&reference));
            for (key, value) in canonical_records(&reference) {
                assert_eq!(actual.get(&key), Some(&value));
            }
        }
    }

    #[test]
    fn supported_singletons_are_refined_without_duplicate_entry_or_spelling() {
        let mut table = KeyTable::new(3, 4);
        for i in 0..1000 {
            table.insert_slice(&[i, i + 1, i + 2], 1);
        }
        let (slots, words) = (table.entries.len(), table.words.len());
        for i in 0..1000 {
            let key = [i, i + 1, i + 2];
            table.refine_abundance_view(KeyRef::from_slice(&key), 1);
            assert_eq!(table.get(&key), Some(&1));
            table.refine_abundance_view(KeyRef::from_slice(&key), 2);
            table.refine_abundance_view(KeyRef::from_slice(&key), 1);
            assert_eq!(table.get(&key), Some(&0));
        }
        table.retain(|_, value| *value != 1);
        assert_eq!(table.entries.len(), slots);
        assert_eq!(table.words.len(), words);
        assert_eq!(table.len(), 1000);
    }
}

/// Seed-zero MurmurHash3 x64/128 over native-width little-endian words.
/// Equality is always checked separately against full packed tokens.
fn fingerprint_words(tokens: KeyRef<'_>) -> [u64; 2] {
    let fingerprint = fingerprint(tokens);
    [fingerprint as u64, (fingerprint >> 64) as u64]
}

fn fingerprint(tokens: KeyRef<'_>) -> u128 {
    const C1: u64 = 0x87c37b91114253d5;
    const C2: u64 = 0x4cf5ad432745937f;
    fn fmix(mut v: u64) -> u64 {
        v ^= v >> 33;
        v = v.wrapping_mul(0xff51afd7ed558ccd);
        v ^= v >> 33;
        v = v.wrapping_mul(0xc4ceb9fe1a85ec53);
        v ^ (v >> 33)
    }
    let wide = tokens.iter().any(|v| v > u32::MAX as u64);
    let stride = if wide { 2 } else { 4 };
    let (mut a, mut b, mut offset) = (0u64, 0u64, 0usize);
    while tokens.len() - offset >= stride {
        let (first, second) = if wide {
            (tokens.token(offset), tokens.token(offset + 1))
        } else {
            (
                tokens.token(offset) | (tokens.token(offset + 1) << 32),
                tokens.token(offset + 2) | (tokens.token(offset + 3) << 32),
            )
        };
        a ^= first.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
        a = a
            .rotate_left(27)
            .wrapping_add(b)
            .wrapping_mul(5)
            .wrapping_add(0x52dce729);
        b ^= second.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
        b = b
            .rotate_left(31)
            .wrapping_add(a)
            .wrapping_mul(5)
            .wrapping_add(0x38495ab5);
        offset += stride;
    }
    let remaining = tokens.len() - offset;
    if !wide && remaining == 3 {
        b ^= tokens
            .token(offset + 2)
            .wrapping_mul(C2)
            .rotate_left(33)
            .wrapping_mul(C1);
    }
    if remaining > 0 {
        let first = if wide {
            tokens.token(offset)
        } else {
            tokens.token(offset)
                | if remaining > 1 {
                    tokens.token(offset + 1) << 32
                } else {
                    0
                }
        };
        a ^= first.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
    }
    let bytes = tokens.len() as u64 * if wide { 8 } else { 4 };
    a ^= bytes;
    b ^= bytes;
    a = a.wrapping_add(b);
    b = b.wrapping_add(a);
    a = fmix(a);
    b = fmix(b);
    a = a.wrapping_add(b);
    b = b.wrapping_add(a);
    (u128::from(a) << 64) | u128::from(b)
}

#[cfg(test)]
mod rebind_tests {
    use super::*;

    // Historical implementation is an independent oracle for first-window
    // selection, fallback ordering, dead slots and serialized table layout.
    fn rebind_with_start_array(table: &mut KeyTable, paths: &[Vec<u64>]) {
        let mut words = PackedWords::new(table.words.width());
        words.reserve_exact(
            paths
                .iter()
                .filter(|p| p.len() >= table.k)
                .map(Vec::len)
                .sum(),
        );
        let mut starts = vec![u64::MAX; table.entries.len()];
        for path in paths {
            if path.len() < table.k {
                continue;
            }
            let base = words.push(KeyRef::from_slice(path));
            for (offset, window) in path.windows(table.k).enumerate() {
                if let Some(i) = table.find_view(KeyRef::canonical(window)) {
                    if starts[i] == u64::MAX {
                        let reverse = window.iter().rev().cmp(window.iter()).is_lt();
                        starts[i] = (base + offset as u64) | if reverse { REVERSE } else { 0 };
                    }
                }
            }
        }
        for id in table.live_ids() {
            let i = id as usize;
            if starts[i] == u64::MAX {
                starts[i] = words.push(table.key_view(i));
            }
        }
        for (i, entry) in table.entries.iter_mut().enumerate() {
            if entry.start & DEAD == 0 {
                entry.start = starts[i];
            }
        }
        table.words = words;
    }

    fn compare_rebinding(table: KeyTable, paths: &[Vec<u64>]) {
        let before: Vec<_> = table
            .iter()
            .map(|(key, value)| (key.to_vec(), *value))
            .collect();
        let mut expected = table.clone();
        rebind_with_start_array(&mut expected, paths);
        let mut actual = table;
        actual.rebind_paths(paths.iter().map(Vec::as_slice));
        assert_eq!(
            bincode::serialize(&actual).unwrap(),
            bincode::serialize(&expected).unwrap()
        );
        for (key, value) in &before {
            assert_eq!(actual.get(key), Some(value));
        }
        assert_eq!(actual.live_ids().count(), before.len());
        // The markers must also be cleared for a second rebinding and for
        // retained/removed keys to participate in the next graph pass.
        actual.retain(|key, _| key.token(0) % 3 != 0);
        expected.retain(|key, _| key.token(0) % 3 != 0);
        actual.rebind_paths(paths.iter().rev().map(Vec::as_slice));
        rebind_with_start_array(
            &mut expected,
            &paths.iter().rev().cloned().collect::<Vec<_>>(),
        );
        assert_eq!(
            bincode::serialize(&actual).unwrap(),
            bincode::serialize(&expected).unwrap()
        );
    }

    #[test]
    fn relocation_matches_old_layout_for_repeated_reversed_and_missing_keys() {
        for token_bytes in [4, 8] {
            let mut table = KeyTable::new(5, token_bytes);
            let mut state = 731u64;
            let mut paths = Vec::new();
            for _ in 0..32 {
                let path: Vec<_> = (0..37)
                    .map(|_| {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                        if token_bytes == 4 { state % 127 } else { state }
                    })
                    .collect();
                for (i, window) in path.windows(5).enumerate() {
                    if i % 3 != 0 {
                        table.insert_view(KeyRef::canonical(window), i as u32);
                    }
                }
                paths.push(path);
            }
            table.retain(|_, value| *value % 7 != 0);
            // Omit some source paths so surviving keys require fallbacks.
            paths.truncate(20);
            paths.push(paths[0].iter().rev().copied().collect());
            paths.push(paths[1].clone());
            paths.push(Vec::new());
            paths.push(vec![1, 2]);
            compare_rebinding(table, &paths);
        }
    }

    #[test]
    fn collision_chain_compares_both_original_and_relocated_arenas() {
        let mut table = KeyTable::new(3, 4);
        let first = [1, 2, 3];
        let second = [4, 5, 6];
        table.insert_slice(&first, 11);
        table.insert_slice(&second, 12);
        table.insert_slice(&[7, 8, 9], 13);
        table.retain(|_, value| *value != 13);
        // Force an exact-lookup collision for first: the chain must compare
        // second in the new arena before finding first in the original arena.
        table
            .index
            .insert(fingerprint_words(KeyRef::from_slice(&first)), 1);
        table.entries[1].next = 0;
        compare_rebinding(
            table,
            &[
                second.to_vec(),
                first.to_vec(),
                first.iter().rev().copied().collect(),
            ],
        );
    }

    #[test]
    fn relocation_handles_empty_inputs_and_new_arena_width_promotion() {
        compare_rebinding(KeyTable::new(3, 4), &[Vec::new(), vec![1, 2]]);
        let mut table = KeyTable::new(3, 4);
        table.insert_slice(&[1, 2, 3], 5);
        table.insert_slice(&[4, 5, 6], 6);
        compare_rebinding(table.clone(), &[]);
        compare_rebinding(table, &[vec![u64::MAX, 1, 2, 3, u64::MAX], vec![3, 2, 1]]);
    }
}
