//! # rammap alignment engine
//!
//! Native mapping backend derived from Rammap; the assembly workflow uses its
//! native-compatible SIMD minimizer path, chained overlaps and DP alignment.
//!
//! ## Pipeline stages
//!
//!
//! ## Key types crossing stage boundaries
//!
//! - [`sketch::Minimizer`] — 128-bit packed seed/anchor (used in seeding, chaining, alignment)
//! - [`map::Mapping`] — one chain with metadata (produced by chaining, consumed by alignment)
//! - [`extend::AlignResult`] — DP alignment output (CIGAR, coords, score)
//! - [`pipeline::AlnResult`] — final formatted alignment (ready for PAF/SAM output)
//! - [`map::MapContext`] — per-thread reusable buffers for seeding and chaining
//! - [`map::MapOptions`] — all algorithm parameters (scoring, chaining, filtering thresholds)

pub mod chain;
pub mod chain_rmq;
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
pub(crate) mod chain_simd;
pub mod dp;
pub(crate) mod env_flags;
pub mod extend;
pub mod filter;
pub mod index;
pub mod index_bucket;
pub mod jump;
pub mod junc;
pub mod map;
pub mod pair;
pub mod pipeline;
pub mod seed;
pub mod sketch;
pub mod sort;
pub mod stats;
