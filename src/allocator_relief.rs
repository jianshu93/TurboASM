//! Return free libc allocator pages at completed phase boundaries.
//!
//! This is separate from dropping owned Rust allocations and from clearing TLS
//! mapper caches. Do those first, then call once after workers have joined.
//! The routine is best-effort and must not be called from an allocator callback,
//! a signal handler, or a hot per-query path.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReliefResult {
    /// Darwin reports bytes released; this is not a process RSS measurement.
    #[cfg(target_os = "macos")]
    DarwinBytes(usize),
    /// glibc reports only whether any memory was released.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    GnuTrimmed(bool),
    /// Other allocators/platforms receive no global policy change.
    #[cfg(not(any(target_os = "macos", all(target_os = "linux", target_env = "gnu"))))]
    Unsupported,
}

/// Ask the current platform's libc allocator to release free pages.
///
/// Safe to call with live allocations: the allocator only relinquishes memory
/// which it owns and considers free. Quiescent use avoids lock contention and
/// churn, rather than supplying a memory-safety requirement. The return value
/// must not be used to alter mappings, thresholds, or admission budgets.
#[must_use]
pub(crate) fn release_unused_allocator_pages() -> ReliefResult {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn malloc_zone_pressure_relief(zone: *mut core::ffi::c_void, goal: usize) -> usize;
        }
        // SAFETY: Apple's malloc.h explicitly permits a null zone (all zones)
        // and goal zero (maximal best-effort relief). This changes no live
        // allocation. The API has been available since macOS 10.7.
        ReliefResult::DarwinBytes(unsafe { malloc_zone_pressure_relief(core::ptr::null_mut(), 0) })
    }
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> core::ffi::c_int;
        }
        // SAFETY: malloc_trim accepts any pad and is MT-safe. This GNU-only
        // branch does not impose an unavailable symbol on musl or other libcs.
        ReliefResult::GnuTrimmed(unsafe { malloc_trim(0) } != 0)
    }
    #[cfg(not(any(target_os = "macos", all(target_os = "linux", target_env = "gnu"))))]
    {
        ReliefResult::Unsupported
    }
}
