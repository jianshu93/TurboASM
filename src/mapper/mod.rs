//! Native read mapping and overlap alignment derived from Rammap.
//!
//! Source: jwanglab/rammap 6e1ab1c8bb8068007ab5a488dfa428b39b2574b2,
//! with TurboASM's native-compatible SIMD seed extraction. Only the runtime
//! mapping backend is integrated; no upstream CLI, WebAssembly bindings,
//! alternative sketchers, standalone tools or package manifests are included.
//! Upstream MIT attribution is retained in `LICENSE`.

pub mod align;
pub mod api;
pub mod fasta;

pub use align::dp::{DEFAULT_DP_CACHE_CAP_MB, DP_CACHE_UNBOUNDED, set_dp_cache_cap_mb};
pub use api::{Aligner, CigarOp, FullCigar, MapOpts, MapResult, Mapping, Preset, Strand};
pub use api::{DpAlignment, DpScoring, dp_align, dp_extension, dp_global, dp_local, encode_nt4};
