//! Dynamic-programming kernels
//!
//! Provides three kernel types — single-affine, dual-affine, and splice-aware — each
//! with SIMD specializations for SSE2, AVX2, AVX512BW, NEON, WASM SIMD128, and a
//! scalar fallback. The public entry points are `extend_single_affine`,
//! `extend_dual_affine`, and `extend_splice`; each dispatches to the best available
//! SIMD variant at runtime, optionally capped per-preset (e.g., `sr`/`ava-*` cap
//! at AVX2 to avoid AVX-512 license throttling). Override-able via env vars:
//! `RAMMAP_FORCE_SCALAR`, `RAMMAP_FORCE_SSE`, `RAMMAP_FORCE_AVX2`, `RAMMAP_FORCE_AVX512`.
//!
//! All kernels return a `DpResult` containing the alignment score, the query/target
//! end positions, the number of columns computed, and an optional CIGAR. Callers in
//! `extend.rs` invoke these kernels for left-extension, gap-fill, and right-extension.

mod common;
mod dual;
mod lw;
mod single;
mod splice;

/// Release only this worker's idle mapper matrix; active alignments are untouched.
pub(crate) fn release_current_thread_scratch() {
    common::release_current_thread_scratch();
}

use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

/// Per-process cap on SIMD width.
///
/// `sr`/`ava-*` presets set this to `Avx2` because their workload is dominated by
/// chaining/seeding/output rather than DP — a workload class where AVX-512's
/// per-core license throttling (200–600 MHz drop on Skylake-X / Cascade Lake / Cooper Lake
/// for ~2 ms after any AVX-512 instruction) costs more than the DP speedup wins.
/// Other presets leave this `Auto` and use AVX-512 when available.
///
/// Override with env vars (highest priority first):
/// - `RAMMAP_FORCE_SCALAR=1`
/// - `RAMMAP_FORCE_SSE=1`
/// - `RAMMAP_FORCE_AVX2=1`
/// - `RAMMAP_FORCE_AVX512=1` (overrides preset cap; opt back into AVX-512)
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SimdCap {
    Auto = 0,
    Avx2 = 1,
    Sse = 2,
    Scalar = 3,
}

static SIMD_CAP: AtomicU8 = AtomicU8::new(SimdCap::Auto as u8);

/// Set the per-process SIMD cap. Typically called from `apply_preset_str` once
/// during startup. Library users with multiple Aligners should be aware this is
/// process-global; reset to `Auto` if switching back to a DP-heavy preset.
pub fn set_simd_cap(cap: SimdCap) {
    SIMD_CAP.store(cap as u8, Ordering::Relaxed);
}

/// Process-wide setting for the per-worker cap (bytes) on a DP scratch buffer that the thread-local
/// `DP_MEM_CACHE` retains between alignments. `usize::MAX` is a sentinel for "not yet
/// resolved": on first use it is initialized from `RAMMAP_DP_CACHE_CAP_MB` (MiB)
/// or [`DEFAULT_DP_CACHE_CAP_MB`]. [`set_dp_cache_cap_mb`] overrides it at runtime.
static DP_CACHE_CAP_BYTES: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Default per-thread DP cache retention cap, in MiB, when neither
/// [`set_dp_cache_cap_mb`] nor `RAMMAP_DP_CACHE_CAP_MB` is set.
pub const DEFAULT_DP_CACHE_CAP_MB: usize = 16;

/// Masking scopes enforce this smaller retained-buffer ceiling. Active matrix
/// allocations still follow their exact alignment geometry without truncation.
pub(crate) const MASK_DP_CACHE_BYTES: usize = 1 << 20;

pub(crate) use common::ThreadCacheLimit;

pub(crate) fn limit_current_thread_cache(limit_bytes: usize) -> ThreadCacheLimit {
    common::limit_current_thread_cache(limit_bytes)
}

/// Pass to [`set_dp_cache_cap_mb`] (or set `RAMMAP_DP_CACHE_CAP_MB=0`) to disable the
/// cap entirely, restoring the original unbounded high-water-mark caching behavior —
/// each thread retains its largest-ever DP buffer for the lifetime of the run.
pub const DP_CACHE_UNBOUNDED: usize = 0;

/// Set the process-wide per-worker cap, in MiB, on the DP scratch buffer that each worker
/// thread's `DP_MEM_CACHE` retains between alignments. Buffers larger than the cap are
/// returned to the allocator on drop instead of cached. Active alignments are
/// unaffected, and allocator deallocation does not guarantee an immediate RSS
/// decrease. Pass [`DP_CACHE_UNBOUNDED`] (`0`) to
/// disable the cap entirely, restoring unbounded high-water-mark caching.
///
/// Overrides both the [`DEFAULT_DP_CACHE_CAP_MB`] default and the `RAMMAP_DP_CACHE_CAP_MB`
/// environment variable for all subsequent alignments on every thread. Process-global,
/// like [`set_simd_cap`]; call once during setup.
pub fn set_dp_cache_cap_mb(mb: usize) {
    DP_CACHE_CAP_BYTES.store(
        mb.saturating_mul(1 << 20).min(usize::MAX - 1),
        Ordering::Relaxed,
    );
}

/// Resolve the current DP cache cap in bytes (`0` = no cap), initializing from
/// `RAMMAP_DP_CACHE_CAP_MB` (or the default) on first use.
#[inline]
pub(crate) fn dp_cache_cap_bytes() -> usize {
    let v = DP_CACHE_CAP_BYTES.load(Ordering::Relaxed);
    if v != usize::MAX {
        return v;
    }
    // First use with no explicit override: derive from the environment (or default).
    // Idempotent under races — every thread computes the same value.
    let mb = std::env::var("RAMMAP_DP_CACHE_CAP_MB")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(DEFAULT_DP_CACHE_CAP_MB);
    let bytes = mb.saturating_mul(1 << 20).min(usize::MAX - 1);
    DP_CACHE_CAP_BYTES.store(bytes, Ordering::Relaxed);
    bytes
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn simd_cap() -> SimdCap {
    match SIMD_CAP.load(Ordering::Relaxed) {
        1 => SimdCap::Avx2,
        2 => SimdCap::Sse,
        3 => SimdCap::Scalar,
        _ => SimdCap::Auto,
    }
}

/// Combines env-var overrides, preset cap, and runtime CPU detection.
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn use_avx512() -> bool {
    use crate::mapper::align::env_flags::*;
    if *FORCE_SCALAR {
        return false;
    }
    if *FORCE_SSE {
        return false;
    }
    if *FORCE_AVX2 {
        return false;
    }
    // Preset cap applies unless user explicitly opts back into AVX-512.
    if !*FORCE_AVX512 && !matches!(simd_cap(), SimdCap::Auto) {
        return false;
    }
    is_x86_feature_detected!("avx512bw")
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub fn use_avx2() -> bool {
    use crate::mapper::align::env_flags::*;
    if *FORCE_SCALAR {
        return false;
    }
    if *FORCE_SSE {
        return false;
    }
    if matches!(simd_cap(), SimdCap::Sse | SimdCap::Scalar) {
        return false;
    }
    is_x86_feature_detected!("avx2")
}

// Re-export public API from common
pub use common::{
    APPROX_DROP, APPROX_MAX, CIGAR_DEL, CIGAR_INS, CIGAR_MATCH, CIGAR_N_SKIP, DpResult,
    EXTENSION_ONLY, GENERIC_SCORING, NEG_INF, REV_CIGAR, RIGHT_ALIGN, SCORE_ONLY, SPLICE_COMPLEX,
    SPLICE_FLANK, SPLICE_FORWARD, SPLICE_REVERSE, SPLICE_SCORE, SPSC_OFFSET,
};

// Re-export public API from single-affine
pub use single::{extend_single_affine, extend_single_affine_scalar};

// Re-export public API from dual-affine
pub use dual::{extend_dual_affine, extend_dual_affine_scalar};

// Re-export public API from splice
pub use splice::{extend_splice, extend_splice_scalar};

// Re-export public API from lightweight/global
pub use lw::{
    LightweightProfile, global_align, lightweight_align_i16, lightweight_align_i16_scalar,
    lightweight_profile_init,
};
