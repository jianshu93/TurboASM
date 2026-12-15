//! Endpoint ownership during selected-path refinement.
//!
//! Most endpoints have one selected owner. Keep that owner in the hash bucket
//! instead of allocating a Vec for every endpoint; only genuinely ambiguous
//! endpoints need an overflow list. Overflow order and duplicate owners match
//! the previous HashMap<usize, Vec<(usize, char)>> representation exactly.

use std::collections::{HashMap, hash_map::Entry};

const OVERFLOW: u64 = 1 << 63;

#[derive(Default)]
pub(super) struct EndpointOwners {
    by_endpoint: HashMap<usize, u64>,
    overflow: Vec<Vec<u64>>,
}

impl EndpointOwners {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn insert(&mut self, endpoint: usize, target: usize, orientation: char) {
        // Physical graph IDs already fit in 31 bits because each has two u32
        // adjacency handles. Selected owners are numbered independently; retain
        // a checked full u32 ID here rather than silently truncating one.
        let target = u32::try_from(target).expect("selected owner exceeds u32 capacity");
        let reverse = match orientation {
            '+' => 0,
            '-' => 1,
            _ => panic!("invalid selected-owner orientation"),
        };
        let owner = (u64::from(target) << 1) | reverse;
        match self.by_endpoint.entry(endpoint) {
            Entry::Vacant(entry) => {
                entry.insert(owner);
            }
            Entry::Occupied(mut entry) => {
                let value = *entry.get();
                if value & OVERFLOW == 0 {
                    let group = self.overflow.len() as u64;
                    assert!(group < OVERFLOW, "endpoint overflow index exceeds capacity");
                    self.overflow.push(vec![value, owner]);
                    *entry.get_mut() = OVERFLOW | group;
                } else {
                    self.overflow[(value & !OVERFLOW) as usize].push(owner);
                }
            }
        }
    }

    pub(super) fn owners(&self, endpoint: usize) -> impl Iterator<Item = (usize, char)> + '_ {
        let (inline, overflow) = match self.by_endpoint.get(&endpoint).copied() {
            Some(value) if value & OVERFLOW == 0 => (Some(value), &[][..]),
            Some(value) => (None, self.overflow[(value & !OVERFLOW) as usize].as_slice()),
            None => (None, &[][..]),
        };
        inline
            .into_iter()
            .chain(overflow.iter().copied())
            .map(|owner| {
                (
                    (owner >> 1) as usize,
                    if owner & 1 == 0 { '+' } else { '-' },
                )
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn singletons_stay_inline() {
        let mut owners = EndpointOwners::new();
        for endpoint in 0..10_000 {
            owners.insert(
                endpoint,
                endpoint / 2,
                if endpoint % 2 == 0 { '+' } else { '-' },
            );
        }
        assert!(owners.overflow.is_empty());
        assert_eq!(std::mem::size_of::<(usize, u64)>(), 16);
        assert_eq!(std::mem::size_of::<(usize, Vec<(usize, char)>)>(), 32);
        for endpoint in 0..10_000 {
            assert_eq!(
                owners.owners(endpoint).collect::<Vec<_>>(),
                vec![(endpoint / 2, if endpoint % 2 == 0 { '+' } else { '-' })]
            );
        }
        assert_eq!(owners.owners(10_000).count(), 0);
    }

    #[test]
    fn ambiguity_preserves_order_and_duplicates() {
        let mut owners = EndpointOwners::new();
        for (endpoint, target, orientation) in [
            (7, 3, '+'),
            (8, 9, '-'),
            (7, 2, '-'),
            (7, 3, '+'),
            (8, 1, '+'),
            (7, 4, '+'),
            (7, 5, '-'),
        ] {
            owners.insert(endpoint, target, orientation);
        }
        assert_eq!(
            owners.owners(7).collect::<Vec<_>>(),
            vec![(3, '+'), (2, '-'), (3, '+'), (4, '+'), (5, '-')]
        );
        assert_eq!(
            owners.owners(8).collect::<Vec<_>>(),
            vec![(9, '-'), (1, '+')]
        );
        assert_eq!(owners.overflow.len(), 2);
    }

    #[test]
    fn interleaved_owners_match_previous_multimap() {
        let mut reference: HashMap<usize, Vec<(usize, char)>> = HashMap::new();
        let mut owners = EndpointOwners::new();
        let mut random = 7_u64;
        for target in 0..50_000 {
            random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
            let endpoint = (random >> 32) as usize % 35_000;
            let orientation = if random & 1 == 0 { '+' } else { '-' };
            reference
                .entry(endpoint)
                .or_default()
                .push((target, orientation));
            owners.insert(endpoint, target, orientation);
        }
        for endpoint in 0..35_001 {
            assert_eq!(
                owners.owners(endpoint).collect::<Vec<_>>(),
                reference.get(&endpoint).cloned().unwrap_or_default(),
                "endpoint {endpoint}"
            );
        }
    }

    #[test]
    fn full_u32_owner_id_keeps_both_orientations() {
        let mut owners = EndpointOwners::new();
        let target = u32::MAX as usize;
        owners.insert(1, target, '+');
        owners.insert(1, target, '-');
        assert_eq!(
            owners.owners(1).collect::<Vec<_>>(),
            vec![(target, '+'), (target, '-')]
        );
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    #[should_panic(expected = "selected owner exceeds u32 capacity")]
    fn oversized_owner_is_checked() {
        EndpointOwners::new().insert(0, u32::MAX as usize + 1, '+');
    }
}
