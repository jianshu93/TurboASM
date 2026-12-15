//! Restore trusted graph-spill sequences without regrowing their capacity.
//!
//! Serde's general Vec visitor deliberately caps its initial reservation at
//! one MiB. For our own binary spill files, the stored sequence length is
//! known, so repeated Vec growth only adds spare resident graph storage. This
//! visitor changes allocation policy, not serialization or sequence ordering.
use serde::de::{Error, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use std::fmt;
use std::marker::PhantomData;

pub(crate) fn deserialize_exact_vec<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    struct ExactVec<T>(PhantomData<T>);

    impl<'de, T: Deserialize<'de>> Visitor<'de> for ExactVec<T> {
        type Value = Vec<T>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a graph-spill sequence")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<Vec<T>, A::Error> {
            let mut values = Vec::new();
            if let Some(length) = sequence.size_hint() {
                values.try_reserve_exact(length).map_err(A::Error::custom)?;
            }
            while let Some(value) = sequence.next_element()? {
                // Binary spill lengths are exact. For formats/visitors without
                // a length hint, retain ordinary Vec growth and compatibility.
                values.push(value);
            }
            Ok(values)
        }
    }

    deserializer.deserialize_seq(ExactVec(PhantomData))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Serialize;

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Legacy {
        narrow: Vec<u32>,
        wide: Vec<u64>,
        flags: Vec<bool>,
    }

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Exact {
        #[serde(deserialize_with = "deserialize_exact_vec")]
        narrow: Vec<u32>,
        #[serde(deserialize_with = "deserialize_exact_vec")]
        wide: Vec<u64>,
        #[serde(deserialize_with = "deserialize_exact_vec")]
        flags: Vec<bool>,
    }

    #[test]
    fn spill_wire_and_values_match_empty_small_and_large_sequences() {
        for length in [0, 1, 17, 350_003] {
            let legacy = Legacy {
                narrow: (0..length).map(|i| i as u32).collect(),
                wide: (0..length).map(|i| (1u64 << 40) + i as u64).collect(),
                flags: (0..length).map(|i| i % 3 == 0).collect(),
            };
            let bytes = bincode::serialize(&legacy).unwrap();
            let exact: Exact = bincode::deserialize(&bytes).unwrap();
            assert_eq!(exact.narrow, legacy.narrow);
            assert_eq!(exact.wide, legacy.wide);
            assert_eq!(exact.flags, legacy.flags);
            assert_eq!(exact.narrow.capacity(), length);
            assert_eq!(exact.wide.capacity(), length);
            assert_eq!(exact.flags.capacity(), length);
            assert_eq!(bincode::serialize(&exact).unwrap(), bytes);
            let legacy_again: Legacy =
                bincode::deserialize(&bincode::serialize(&exact).unwrap()).unwrap();
            assert_eq!(legacy_again, legacy);
        }
    }

    #[test]
    fn exact_spill_reservation_avoids_default_vec_capacity_growth() {
        // Both vectors exceed Serde's one-MiB initial-allocation ceiling.
        let legacy = Legacy {
            narrow: vec![7; 350_003],
            wide: vec![1u64 << 40; 350_003],
            flags: Vec::new(),
        };
        let bytes = bincode::serialize(&legacy).unwrap();
        let generic: Legacy = bincode::deserialize(&bytes).unwrap();
        let exact: Exact = bincode::deserialize(&bytes).unwrap();
        assert!(generic.narrow.capacity() > exact.narrow.capacity());
        assert!(generic.wide.capacity() > exact.wide.capacity());
        assert_eq!(exact.narrow.capacity(), exact.narrow.len());
        assert_eq!(exact.wide.capacity(), exact.wide.len());
    }

    #[test]
    fn actual_graph_spill_restores_exact_node_capacity_and_wire() {
        use crate::metamdbg::{Unitig, UnitigGraph};
        let count = 20_003;
        let mut graph = UnitigGraph::with_capacity(4, 200.0, count);
        for id in 0..count {
            graph.add_node(Unitig {
                tokens: vec![7 + id as u64; 4].into(),
                abundances: vec![3, 4],
                members: Vec::new(),
                edge_node: id % 2 == 0,
            });
        }
        let bytes = bincode::serialize(&graph).unwrap();
        let restored: UnitigGraph = bincode::deserialize(&bytes).unwrap();
        assert_eq!(restored.nodes.len(), count);
        assert_eq!(restored.nodes.capacity(), count);
        assert_eq!(bincode::serialize(&restored).unwrap(), bytes);
        restored.validate().unwrap();
        for (id, node) in restored.nodes.iter().enumerate() {
            let node = node.as_ref().unwrap();
            assert_eq!(node.tokens.to_vec(), [7 + id as u64; 4]);
            assert_eq!(node.abundances, [3, 4]);
            assert_eq!(node.members, [2 * id]);
        }
    }

    #[test]
    fn no_hint_json_sequences_and_truncated_binary_still_behave_normally() {
        let json = r#"{"narrow":[1,2,3],"wide":[1099511627776],"flags":[true,false]}"#;
        let exact: Exact = serde_json::from_str(json).unwrap();
        assert_eq!(exact.narrow, [1, 2, 3]);
        assert_eq!(exact.wide, [1u64 << 40]);
        assert_eq!(exact.flags, [true, false]);
        let bytes = bincode::serialize(&exact).unwrap();
        assert!(bincode::deserialize::<Exact>(&bytes[..bytes.len() - 1]).is_err());
        // Reserving an unrepresentable trusted length returns a normal serde
        // error rather than panicking through Vec's infallible allocator path.
        assert!(bincode::deserialize::<Exact>(&u64::MAX.to_le_bytes()).is_err());
    }
}
