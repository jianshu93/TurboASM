//! Local ANI estimation and filtered fragment mapping, derived from TurboANI.
//! The stack-safe seeded tables and coverage evidence API are part of this module.
//! Original MIT attribution is retained in LICENSE.

pub mod candidate_window;
pub mod chaining;
pub mod compute_identity;
pub mod simd_minimizer;
pub mod sliding_mapper;
mod tabulation;
mod utils;

pub use compute_identity::{
    DistanceModel, estimate_minimum_hits, estimate_minimum_hits_relaxed,
    estimate_minimum_hits_relaxed_with_model, estimate_minimum_hits_with_model, estimate_pvalue,
    estimate_pvalue_with_model, j2md, md_lower_bound, md_lower_bound_with_model, md2j,
    recommended_window_size, recommended_window_size_with_model,
};
pub use simd_minimizer::{MinimizerMode, TabulationMode};
pub use utils::{
    AniConfig, AniFragmentMapping, AniMappingResult, AniResult, MappingCounters, QueryTiming,
    ReferenceTiming, RunOutput, TimingReport, compare_paths, compare_paths_split_with_timing,
    compare_paths_upper_triangle_split_with_timing, compare_paths_upper_triangle_with_timing,
    compare_paths_with_mappings, compare_paths_with_timing,
};
pub(crate) use utils::{
    HashValue, Offset, QueryFileData, QuerySketch, ReferenceIndex, SeqId, u32_checked,
};
