// Derived from minipoa-rs, revision 58db9bcbe23a3b9996842c1ed650e7d1e6ef704e.
// MIT license; see LICENSE.
//! Affine-gap global sequence-to-DAG alignment.
//!
//! The main DP kernel processes eight i32 columns per step using AVX2 or NEON,
//! including affine insertion-prefix scans. Worker-local contiguous arenas are
//! reused across reads and seed windows. A conservative score-range guard sends
//! extreme workloads to the original i64 scalar kernel. Active-band rounding and
//! weighted traceback preserve upstream AVX2 output ordering.
//! With `avx512`, full sixteen-column groups use AVX-512F while eight-column
//! tails keep the same logical band boundaries and traceback behavior.
use crate::poa::{AlignedBase, Params, Result, graph::Graph};
use std::cell::RefCell;
use wide::i32x8;
#[cfg(feature = "poa-avx512")]
use wide::i32x16;

const NEG: i64 = -(1_i64 << 50);
const WIDTH: usize = 8;
#[cfg(feature = "poa-avx512")]
const WIDE_WIDTH: usize = 16;
const MATCH: u8 = 1;
const DELETE: u8 = 2;
const INSERT: u8 = 4;
const ALL: u8 = MATCH | DELETE | INSERT;

#[derive(Default)]
struct Row {
    start: usize,
    m: Vec<i64>,
    d: Vec<i64>,
    ins: Vec<i64>,
}

impl Row {
    fn new(start: usize, end: usize) -> Result<Self> {
        let len = end.checked_sub(start).ok_or("invalid alignment band")?;
        len.checked_mul(3).ok_or("alignment matrix is too large")?;
        // Allocate each state separately so no references depend on padding or
        // unchecked pointer arithmetic.
        let alloc = || -> Result<Vec<i64>> {
            let mut v = Vec::new();
            v.try_reserve_exact(len)
                .map_err(|e| format!("cannot allocate alignment band: {e}"))?;
            v.resize(len, NEG);
            Ok(v)
        };
        Ok(Self {
            start,
            m: alloc()?,
            d: alloc()?,
            ins: alloc()?,
        })
    }
    fn contains(&self, j: usize) -> bool {
        j >= self.start && j - self.start < self.m.len()
    }
    fn m(&self, j: usize) -> i64 {
        if self.contains(j) {
            self.m[j - self.start]
        } else {
            NEG
        }
    }
    fn d(&self, j: usize) -> i64 {
        if self.contains(j) {
            self.d[j - self.start]
        } else {
            NEG
        }
    }
    fn ins(&self, j: usize) -> i64 {
        if self.contains(j) {
            self.ins[j - self.start]
        } else {
            NEG
        }
    }
}

/// Align a sequence to a topologically ordered graph. The source node is part
/// of the returned path; the sink is excluded, as in upstream minipoa.
pub fn align(params: &Params, graph: &Graph, query: &[u8]) -> Result<Vec<AlignedBase>> {
    if graph.nodes.len() <= 2 {
        let mut result = Vec::with_capacity(query.len() + 1);
        result.push(AlignedBase {
            node: Some(0),
            base: params.encode(b'N'),
            aligned: None,
        });
        result.extend(query.iter().map(|&c| AlignedBase {
            node: None,
            base: params.encode(c),
            aligned: None,
        }));
        return Ok(result);
    }
    if !params.seeding {
        return poa(params, graph, 0, 1, query, params.adaptive, params.b);
    }
    let (consensus, ids, _) = graph.consensus(params);
    let (anchors, tail_adaptive) = crate::poa::minimizer::anchor_windows(params, query, &consensus);
    if anchors.is_empty() {
        return poa(params, graph, 0, 1, query, true, params.b);
    }
    struct Window {
        beg: usize,
        end: usize,
        qbeg: usize,
        qend: usize,
        adaptive: bool,
        anchor: Vec<usize>,
    }
    let mut windows = Vec::with_capacity(anchors.len() + 1);
    let mut beg = 0;
    let mut qbeg = 0;
    let mut previous_target_end = None;
    for anchor in &anchors {
        let Some(target_start) = anchor
            .target_end
            .checked_add(1)
            .and_then(|x| x.checked_sub(anchor.span))
        else {
            return Err("invalid minimizer target span".into());
        };
        let Some(query_start) = anchor
            .query_end
            .checked_add(1)
            .and_then(|x| x.checked_sub(anchor.span))
        else {
            return Err("invalid minimizer query span".into());
        };
        let valid = anchor.span > 0
            && anchor.target_end < ids.len()
            && anchor.query_end < query.len()
            && query_start >= qbeg
            && previous_target_end.is_none_or(|end| target_start > end)
            && (0..anchor.span).all(|offset| {
                params.encode(consensus[target_start + offset])
                    == params.encode(query[query_start + offset])
            });
        if !valid {
            // Hash collisions or overlapping anchors cannot be used as hard
            // constraints. The exact graph aligner remains the fallback.
            return poa(params, graph, 0, 1, query, true, params.b);
        }
        windows.push(Window {
            beg,
            end: ids[target_start],
            qbeg,
            qend: query_start,
            adaptive: anchor.adaptive_before,
            anchor: ids[target_start..anchor.target_end].to_vec(),
        });
        beg = ids[anchor.target_end];
        qbeg = anchor.query_end + 1;
        previous_target_end = Some(anchor.target_end);
    }
    windows.push(Window {
        beg,
        end: 1,
        qbeg,
        qend: query.len(),
        adaptive: tail_adaptive,
        anchor: Vec::new(),
    });
    let process = |window: &Window| -> Result<Vec<AlignedBase>> {
        let mut result = poa(
            params,
            graph,
            window.beg,
            window.end,
            &query[window.qbeg..window.qend],
            window.adaptive,
            if window.adaptive {
                params.b
            } else {
                params.win_band
            },
        )?;
        result.extend(window.anchor.iter().map(|&id| AlignedBase {
            node: Some(id),
            base: graph.nodes[id].base,
            aligned: None,
        }));
        Ok(result)
    };
    let parts = crate::poa::parallel::map_ordered(&windows, params.threads, process)?;
    Ok(parts.into_iter().flatten().collect())
}

/// Align the query between two graph anchors. Both endpoints are treated as
/// sentinel columns: `beg_id` is included and `end_id` is excluded.
pub fn poa(
    params: &Params,
    graph: &Graph,
    beg_id: usize,
    end_id: usize,
    query: &[u8],
    adaptive: bool,
    band_b: usize,
) -> Result<Vec<AlignedBase>> {
    poa_with_traceback(
        params,
        graph,
        beg_id,
        end_id,
        query,
        adaptive,
        band_b,
        TracebackPolicy::Weighted,
    )
}

/// Native SPOA's linear-gap traceback is needed only for nucleotide polishing.
/// Keep minipoa's support-weighted policy for all other graph alignments.
pub(crate) fn poa_native_linear(
    params: &Params,
    graph: &Graph,
    beg_id: usize,
    end_id: usize,
    query: &[u8],
    adaptive: bool,
    band_b: usize,
) -> Result<Vec<AlignedBase>> {
    if params.gap_open != 0 {
        return Err("native linear traceback requires zero gap opening cost".into());
    }
    poa_with_traceback(
        params,
        graph,
        beg_id,
        end_id,
        query,
        adaptive,
        band_b,
        TracebackPolicy::NativeLinear,
    )
}

#[derive(Clone, Copy)]
enum TracebackPolicy {
    Weighted,
    NativeLinear,
}

#[allow(clippy::too_many_arguments)]
fn poa_with_traceback(
    params: &Params,
    graph: &Graph,
    beg_id: usize,
    end_id: usize,
    query: &[u8],
    adaptive: bool,
    band_b: usize,
    trace_policy: TracebackPolicy,
) -> Result<Vec<AlignedBase>> {
    let result = poa_inner(
        params,
        graph,
        beg_id,
        end_id,
        query,
        adaptive,
        band_b,
        trace_policy,
    );
    if result.is_err() && params.f != 0 {
        // A user-selected narrow band must not produce an incomplete path. Retry
        // the exact matrix only when the band cannot reach a valid traceback.
        let mut full = params.clone();
        full.f = 0;
        poa_inner(
            &full,
            graph,
            beg_id,
            end_id,
            query,
            false,
            band_b,
            trace_policy,
        )
    } else {
        result
    }
}

// The fast kernel uses lossless i32 states only when every reachable score is
// conservatively bounded. Extreme-score or coordinate workloads use the original
// i64 kernel.
const NEG32: i32 = -(1 << 29);
const SCORE_LIMIT: u64 = 1 << 26;
// Prefix shift padding is below every guarded reachable or unreachable state.
// Using NEG32 itself could invent an unreachable candidate when carry<NEG32.
const SHIFT_FILL: i32 = NEG32 - 2 * SCORE_LIMIT as i32;

thread_local! {
    // One arena per executing worker, retained across reads and seed windows.
    // No row owns a heap allocation, and disjoint workers never share buffers.
    static DP_ARENA: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
}

/// Release this worker's idle POA arena at a completed alignment phase boundary.
pub(crate) fn release_current_thread_scratch() {
    let _ = DP_ARENA.try_with(|pool| *pool.borrow_mut() = Vec::new());
}

#[derive(Clone, Copy, Default)]
struct FastRow {
    start: usize,
    len: usize,
    m_offset: usize,
    d_offset: usize,
    i_offset: usize,
}

struct FastMatrix<'a> {
    data: &'a mut Vec<i32>,
    rows: Vec<FastRow>,
    cursor: usize,
    linear: bool,
}

impl FastMatrix<'_> {
    fn allocate(&mut self, start: usize, stop: usize) -> Result<FastRow> {
        let len = stop.checked_sub(start).ok_or("invalid alignment band")?;
        let size = len
            .checked_mul(if self.linear { 1 } else { 3 })
            .and_then(|v| v.checked_add(WIDTH * 2))
            .ok_or("alignment matrix is too large")?;
        let stop = self
            .cursor
            .checked_add(size)
            .ok_or("alignment matrix is too large")?;
        if stop > self.data.len() {
            self.data
                .try_reserve(stop - self.data.len())
                .map_err(|e| format!("cannot allocate SIMD alignment arena: {e}"))?;
            self.data.resize(stop, NEG32);
        }
        let row = FastRow {
            start,
            len,
            m_offset: self.cursor + WIDTH,
            d_offset: if self.linear {
                0
            } else {
                self.cursor + WIDTH * 2 + len
            },
            i_offset: if self.linear {
                0
            } else {
                self.cursor + WIDTH * 2 + len * 2
            },
        };
        // Leading/trailing M padding permits shifted predecessor vector loads.
        // M and D are accumulated from all predecessors; I is overwritten by
        // the prefix scan, so it does not need an additional initialization pass.
        if self.linear {
            self.data[self.cursor..stop].fill(NEG32);
        } else {
            self.data[self.cursor..row.d_offset + len].fill(NEG32);
        }
        self.cursor = stop;
        Ok(row)
    }
}

trait TraceMatrix {
    fn contains_at(&self, row: usize, column: usize) -> bool;
    fn m_at(&self, row: usize, column: usize) -> i64;
    fn d_at(&self, row: usize, column: usize) -> i64;
    fn i_at(&self, row: usize, column: usize) -> i64;
    fn negative(&self) -> i64;
}

impl TraceMatrix for [Row] {
    fn contains_at(&self, row: usize, column: usize) -> bool {
        self[row].contains(column)
    }
    fn m_at(&self, row: usize, column: usize) -> i64 {
        self[row].m(column)
    }
    fn d_at(&self, row: usize, column: usize) -> i64 {
        self[row].d(column)
    }
    fn i_at(&self, row: usize, column: usize) -> i64 {
        self[row].ins(column)
    }
    fn negative(&self) -> i64 {
        NEG
    }
}

impl TraceMatrix for FastMatrix<'_> {
    fn contains_at(&self, row: usize, column: usize) -> bool {
        let row = self.rows[row];
        column >= row.start && column - row.start < row.len
    }
    fn m_at(&self, row: usize, column: usize) -> i64 {
        let r = self.rows[row];
        if self.contains_at(row, column) {
            self.data[r.m_offset + column - r.start] as i64
        } else {
            NEG32 as i64
        }
    }
    fn d_at(&self, row: usize, column: usize) -> i64 {
        let r = self.rows[row];
        if self.contains_at(row, column) {
            self.data[r.d_offset + column - r.start] as i64
        } else {
            NEG32 as i64
        }
    }
    fn i_at(&self, row: usize, column: usize) -> i64 {
        let r = self.rows[row];
        if self.contains_at(row, column) {
            self.data[r.i_offset + column - r.start] as i64
        } else {
            NEG32 as i64
        }
    }
    fn negative(&self) -> i64 {
        NEG32 as i64
    }
}

/// With zero gap opening cost, M already includes both gap states. Therefore
/// D(v,j) = max(NEG32, max_p M(p,j)+extension) and I(v,j) = M(v,j-1)+extension.
/// Reconstruct those exact values only during traceback rather than retaining
/// two extra matrices. The row-start/source sentinels and predecessor block
/// gates match the affine kernel, including its finite negative-state floor.
/// The shared traceback still decides all match/gap/support ties in old order.
struct LinearTrace<'a, 'b> {
    matrix: &'a FastMatrix<'b>,
    graph: &'a Graph,
    beg: usize,
    extension: i32,
}

impl TraceMatrix for LinearTrace<'_, '_> {
    fn contains_at(&self, row: usize, column: usize) -> bool {
        self.matrix.contains_at(row, column)
    }
    fn m_at(&self, row: usize, column: usize) -> i64 {
        self.matrix.m_at(row, column)
    }
    fn d_at(&self, row: usize, column: usize) -> i64 {
        if row == 0 || !self.contains_at(row, column) {
            return i64::from(NEG32);
        }
        let mut deletion = i64::from(NEG32);
        let block = column / WIDTH * WIDTH;
        for &pred in &self.graph.nodes[self.graph.rank[self.beg + row]].incoming {
            let rank = self.graph.nodes[pred].rank;
            if rank < self.beg || rank >= self.beg + row {
                continue;
            }
            let p = rank - self.beg;
            if self.contains_at(p, block) {
                deletion = deletion.max(self.m_at(p, column) + i64::from(self.extension));
            }
        }
        deletion
    }
    fn i_at(&self, row: usize, column: usize) -> i64 {
        if !self.contains_at(row, column) || column == self.matrix.rows[row].start {
            i64::from(NEG32)
        } else {
            self.m_at(row, column - 1) + i64::from(self.extension)
        }
    }
    fn negative(&self) -> i64 {
        i64::from(NEG32)
    }
}

struct MatrixRow<'a, M: TraceMatrix + ?Sized> {
    matrix: &'a M,
    index: usize,
}
impl<M: TraceMatrix + ?Sized> MatrixRow<'_, M> {
    fn contains(&self, j: usize) -> bool {
        self.matrix.contains_at(self.index, j)
    }
    fn m(&self, j: usize) -> i64 {
        self.matrix.m_at(self.index, j)
    }
    fn d(&self, j: usize) -> i64 {
        self.matrix.d_at(self.index, j)
    }
    fn ins(&self, j: usize) -> i64 {
        self.matrix.i_at(self.index, j)
    }
}

#[inline]
fn load8(data: &[i32], offset: usize) -> i32x8 {
    i32x8::new(data[offset..offset + WIDTH].try_into().unwrap())
}

#[inline]
fn store8(data: &mut [i32], offset: usize, value: i32x8) {
    data[offset..offset + WIDTH].copy_from_slice(value.as_array());
}

#[cfg(feature = "poa-avx512")]
#[inline]
fn load16(data: &[i32], offset: usize) -> i32x16 {
    i32x16::new(data[offset..offset + WIDE_WIDTH].try_into().unwrap())
}

#[cfg(feature = "poa-avx512")]
#[inline]
fn store16(data: &mut [i32], offset: usize, value: i32x16) {
    data[offset..offset + WIDE_WIDTH].copy_from_slice(value.as_array());
}

/// Sixteen affine insertion transitions with carry from the preceding block.
/// Constant lane shifts map to AVX-512F permutations rather than two unrelated
/// eight-lane scans: the shift-eight stage propagates gaps across both halves.
#[cfg(feature = "poa-avx512")]
#[inline]
fn insertion_prefix16(md: i32x16, carry: i32, open: i32, extension: i32) -> i32x16 {
    let mut v = md + i32x16::splat(open);
    let a = v.to_array();
    v = v.max(
        i32x16::new([
            SHIFT_FILL, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11],
            a[12], a[13], a[14],
        ]) + i32x16::splat(extension),
    );
    let a = v.to_array();
    v = v.max(
        i32x16::new([
            SHIFT_FILL, SHIFT_FILL, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9],
            a[10], a[11], a[12], a[13],
        ]) + i32x16::splat(extension * 2),
    );
    let a = v.to_array();
    v = v.max(
        i32x16::new([
            SHIFT_FILL, SHIFT_FILL, SHIFT_FILL, SHIFT_FILL, a[0], a[1], a[2], a[3], a[4], a[5],
            a[6], a[7], a[8], a[9], a[10], a[11],
        ]) + i32x16::splat(extension * 4),
    );
    let a = v.to_array();
    v = v.max(
        i32x16::new([
            SHIFT_FILL, SHIFT_FILL, SHIFT_FILL, SHIFT_FILL, SHIFT_FILL, SHIFT_FILL, SHIFT_FILL,
            SHIFT_FILL, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
        ]) + i32x16::splat(extension * 8),
    );
    let carry = i32x16::splat(carry)
        + i32x16::new([
            extension,
            extension * 2,
            extension * 3,
            extension * 4,
            extension * 5,
            extension * 6,
            extension * 7,
            extension * 8,
            extension * 9,
            extension * 10,
            extension * 11,
            extension * 12,
            extension * 13,
            extension * 14,
            extension * 15,
            extension * 16,
        ]);
    v.max(carry)
}

#[cfg(feature = "poa-avx512")]
#[inline]
fn row_maximum16(scores: &[i32]) -> i32 {
    let (chunks, tail) = scores.as_chunks::<WIDE_WIDTH>();
    let maximum = chunks
        .iter()
        .fold(i32x16::splat(NEG32), |best, chunk| {
            best.max(load16(chunk, 0))
        })
        .reduce_max();
    if tail.is_empty() {
        maximum
    } else {
        // Logical rows remain multiples of eight. Never include a padded or
        // neighboring matrix state in the reduction.
        debug_assert_eq!(tail.len(), WIDTH);
        maximum.max(load8(tail, 0).reduce_max())
    }
}

/// Eight affine insertion transitions as a parallel maximum-prefix scan.
/// `carry` is I[j]; the returned lanes are I[j+1]..I[j+8]. Three lane-shift
/// stages replace the eight serial extension dependencies. All SIMD operations
/// are handled by wide's AVX2 or NEON backend, with its portable fallback.
#[inline]
fn insertion_prefix(md: i32x8, carry: i32, open: i32, extension: i32) -> i32x8 {
    let mut v = md + i32x8::splat(open);
    // Fixed lane selections expose constant LLVM shuffles. On NEON these
    // lower to EXT moves, avoiding the generic byte-table shuffle path.
    let a = v.to_array();
    v = v.max(
        i32x8::new([SHIFT_FILL, a[0], a[1], a[2], a[3], a[4], a[5], a[6]])
            + i32x8::splat(extension),
    );
    let a = v.to_array();
    v = v.max(
        i32x8::new([SHIFT_FILL, SHIFT_FILL, a[0], a[1], a[2], a[3], a[4], a[5]])
            + i32x8::splat(extension * 2),
    );
    let a = v.to_array();
    v = v.max(
        i32x8::new([
            SHIFT_FILL, SHIFT_FILL, SHIFT_FILL, SHIFT_FILL, a[0], a[1], a[2], a[3],
        ]) + i32x8::splat(extension * 4),
    );
    let carry = i32x8::splat(carry)
        + i32x8::new([
            extension,
            extension * 2,
            extension * 3,
            extension * 4,
            extension * 5,
            extension * 6,
            extension * 7,
            extension * 8,
        ]);
    v.max(carry)
}

fn i32_scores_safe(
    params: &Params,
    graph: &Graph,
    beg_id: usize,
    end_id: usize,
    query_len: usize,
) -> bool {
    if cfg!(feature = "poa-scalar-dp") || beg_id >= graph.nodes.len() || end_id >= graph.nodes.len()
    {
        return false;
    }
    let Some(rows) = graph.nodes[end_id]
        .rank
        .checked_sub(graph.nodes[beg_id].rank)
    else {
        return false;
    };
    let Some(steps) = rows
        .checked_add(query_len)
        .and_then(|v| v.checked_add(WIDTH * 2 + 4))
    else {
        return false;
    };
    let opening = i64::from(params.gap_open) + i64::from(params.gap_ext);
    let largest = params
        .matrix
        .iter()
        .map(|&x| i64::from(x).unsigned_abs())
        .chain([
            opening.unsigned_abs(),
            i64::from(params.gap_ext).unsigned_abs(),
        ])
        .max()
        .unwrap_or(0);
    largest
        .checked_mul(steps as u64)
        .is_some_and(|bound| bound <= SCORE_LIMIT)
}

fn poa_inner(
    params: &Params,
    graph: &Graph,
    beg_id: usize,
    end_id: usize,
    query: &[u8],
    adaptive: bool,
    band_b: usize,
    trace_policy: TracebackPolicy,
) -> Result<Vec<AlignedBase>> {
    if i32_scores_safe(params, graph, beg_id, end_id, query.len()) {
        poa_simd_i32(
            params,
            graph,
            beg_id,
            end_id,
            query,
            adaptive,
            band_b,
            trace_policy,
        )
    } else {
        poa_scalar_i64(
            params,
            graph,
            beg_id,
            end_id,
            query,
            adaptive,
            band_b,
            trace_policy,
        )
    }
}

fn poa_simd_i32(
    params: &Params,
    graph: &Graph,
    beg_id: usize,
    end_id: usize,
    query: &[u8],
    adaptive: bool,
    band_b: usize,
    trace_policy: TracebackPolicy,
) -> Result<Vec<AlignedBase>> {
    let mut arena = ArenaLease::take();
    poa_simd_arena(
        params,
        graph,
        beg_id,
        end_id,
        query,
        adaptive,
        band_b,
        &mut arena.0,
        trace_policy,
    )
}

// Retention affects only idle scratch storage, never the active DP matrix.
const RETAINED_ARENA_CAP_BYTES: usize = 64 * 1024 * 1024;

/// Retain the largest eligible arena and drop oversized or displaced storage.
/// A private explicit bound keeps lifecycle tests independent of thread-local
/// state and avoids changing alignment parameters or allocation requirements.
// Replacing the Vec intentionally releases an oversized allocation; clear()
// would keep that capacity and defeat the worker-local retention bound.
#[allow(clippy::new_instead_of_clear)]
fn retain_arena(pool: &mut Vec<i32>, mut arena: Vec<i32>, cap_bytes: usize) {
    let capacity_limit = cap_bytes / std::mem::size_of::<i32>();
    if pool.capacity() > capacity_limit {
        *pool = Vec::new();
    }
    if arena.capacity() <= capacity_limit && arena.capacity() > pool.capacity() {
        std::mem::swap(pool, &mut arena);
    }
}

/// Return bounded worker-local scratch storage even if an alignment unwinds.
struct ArenaLease(Vec<i32>);
impl ArenaLease {
    fn take() -> Self {
        Self(DP_ARENA.with(|pool| std::mem::take(&mut *pool.borrow_mut())))
    }
}
impl Drop for ArenaLease {
    fn drop(&mut self) {
        let arena = std::mem::take(&mut self.0);
        DP_ARENA.with(|pool| {
            retain_arena(&mut pool.borrow_mut(), arena, RETAINED_ARENA_CAP_BYTES);
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn poa_simd_arena(
    params: &Params,
    graph: &Graph,
    beg_id: usize,
    end_id: usize,
    query: &[u8],
    adaptive: bool,
    band_b: usize,
    arena: &mut Vec<i32>,
    trace_policy: TracebackPolicy,
) -> Result<Vec<AlignedBase>> {
    if params.gap_open == 0 {
        poa_simd_arena_kernel::<true>(
            params,
            graph,
            beg_id,
            end_id,
            query,
            adaptive,
            band_b,
            arena,
            trace_policy,
        )
    } else {
        poa_simd_arena_kernel::<false>(
            params,
            graph,
            beg_id,
            end_id,
            query,
            adaptive,
            band_b,
            arena,
            trace_policy,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn poa_simd_arena_kernel<const LINEAR: bool>(
    params: &Params,
    graph: &Graph,
    beg_id: usize,
    end_id: usize,
    query: &[u8],
    adaptive: bool,
    band_b: usize,
    arena: &mut Vec<i32>,
    trace_policy: TracebackPolicy,
) -> Result<Vec<AlignedBase>> {
    if beg_id >= graph.nodes.len() || end_id >= graph.nodes.len() {
        return Err("alignment anchor is not in graph".into());
    }
    let beg = graph.nodes[beg_id].rank;
    let end = graph.nodes[end_id].rank;
    if end <= beg || end >= graph.rank.len() {
        return Err("alignment anchors are not topologically ordered".into());
    }
    let n = end - beg + 1;
    let m = query.len().checked_add(2).ok_or("sequence is too long")?;
    if n > i32::MAX as usize || m > i32::MAX as usize {
        return Err("alignment exceeds coordinate limits".into());
    }
    let unknown = params.encode(b'N');
    let padded = (m / WIDTH + 1) * WIDTH;
    let mut seq = Vec::with_capacity(padded);
    seq.push(unknown);
    seq.extend(query.iter().map(|&c| params.encode(c)));
    seq.resize(padded, unknown);
    let adaptive = adaptive || params.adaptive;
    let band = band_b
        .saturating_add(m.checked_div(params.f).unwrap_or(0))
        .min(i32::MAX as usize) as i64;
    let gap_ext = params.gap_ext;
    let gap_open = params.gap_open + gap_ext;
    let mut head = vec![NEG; n];
    let mut tail = vec![NEG; n];
    let mut support = vec![0_i64; n];
    head[0] = 0;
    // Most-supported-path distances determine a static band even when there
    // are branches of very different lengths in the DAG.
    for i in 1..n {
        let node = &graph.nodes[graph.rank[beg + i]];
        let mut best: Option<(usize, usize)> = None;
        for (k, &pred) in node.incoming.iter().enumerate() {
            let rank = graph.nodes[pred].rank;
            if rank < beg || rank >= beg + i {
                continue;
            }
            let p = rank - beg;
            if head[p] == NEG {
                continue;
            }
            if best.is_none_or(|(prev, weight)| {
                node.in_weights[k] > weight
                    || (node.in_weights[k] == weight && support[p] > support[prev])
            }) {
                best = Some((p, node.in_weights[k]));
            }
        }
        if let Some((p, w)) = best {
            head[i] = head[p] + 1;
            support[i] = support[p] + w as i64;
        }
    }
    tail[n - 1] = 1;
    for i in (0..n - 1).rev() {
        let node = &graph.nodes[graph.rank[beg + i]];
        let mut best: Option<(usize, usize)> = None;
        for (k, &succ) in node.outgoing.iter().enumerate() {
            let rank = graph.nodes[succ].rank;
            if rank <= beg + i || rank > end {
                continue;
            }
            let s = rank - beg;
            if tail[s] == NEG {
                continue;
            }
            if best.is_none_or(|(prev, weight)| {
                node.out_weights[k] > weight
                    || (node.out_weights[k] == weight && support[s] > support[prev])
            }) {
                best = Some((s, node.out_weights[k]));
            }
        }
        if let Some((s, w)) = best {
            tail[i] = tail[s] + 1;
            support[i] = support[s] + w as i64;
        }
    }
    if head[n - 1] == NEG {
        return Err("no graph path connects alignment anchors".into());
    }
    let mut peak = vec![0_i64; n];
    let mut streak = vec![0_i64; n];
    let mut peak_left = vec![m as i64; n];
    let mut peak_right = vec![0_i64; n];
    let mut offset_left = vec![0_i64; n];
    let mut offset_right = vec![0_i64; n];
    let mut extra = vec![0_i64; n];

    let alphabet = params.alphabet.len();
    let mut profiles = vec![0i32; alphabet * padded];
    for base in 0..alphabet {
        for (column, &query_base) in seq.iter().enumerate() {
            profiles[base * padded + column] = params.score(base, query_base);
        }
    }
    let ext = i32x8::splat(gap_ext);
    let open = i32x8::splat(gap_open);
    #[cfg(feature = "poa-avx512")]
    let ext16 = i32x16::splat(gap_ext);
    #[cfg(feature = "poa-avx512")]
    let open16 = i32x16::splat(gap_open);
    let mut matrix = FastMatrix {
        data: arena,
        rows: vec![FastRow::default(); n],
        cursor: 0,
        linear: LINEAR,
    };
    for i in 0..n {
        if head[i] == NEG || tail[i] == NEG {
            continue;
        }
        let (left, right) = if params.f == 0 {
            (0, m as i64)
        } else if adaptive {
            let a = peak_left[i]
                .min(head[i] + offset_left[i])
                .min(m as i64 - tail[i]);
            let b = peak_right[i]
                .max(head[i] + offset_right[i])
                .max(m as i64 - tail[i]);
            (
                (a - band - extra[i]).max(0),
                (b + band + extra[i]).min(m as i64),
            )
        } else {
            (
                (head[i].min(m as i64 - tail[i]) - band).max(0),
                (head[i].max(m as i64 - tail[i]) + band).min(m as i64),
            )
        };
        if left > right || right < 0 {
            return Err("alignment band does not intersect graph path".into());
        }
        let start = left as usize / WIDTH * WIDTH;
        let stop = (right as usize / WIDTH + 1) * WIDTH;
        let row = matrix.allocate(start, stop)?;
        matrix.rows[i] = row;
        if i == 0 {
            if start != 0 {
                return Err("alignment band excludes source".into());
            }
            matrix.data[row.m_offset] = params.score(unknown, unknown);
            if LINEAR {
                for j in 1..row.len {
                    matrix.data[row.m_offset + j] =
                        NEG32.max(matrix.data[row.m_offset + j - 1] + gap_ext);
                }
            } else {
                matrix.data[row.i_offset] = NEG32;
                for j in 1..row.len {
                    let ins = (matrix.data[row.i_offset + j - 1] + gap_ext)
                        .max(matrix.data[row.m_offset + j - 1] + gap_open);
                    matrix.data[row.i_offset + j] = ins;
                    matrix.data[row.m_offset + j] = matrix.data[row.m_offset + j].max(ins);
                }
            }
            continue;
        }
        let node = &graph.nodes[graph.rank[beg + i]];
        let base = if i == n - 1 { unknown } else { node.base };
        let profile = &profiles[base * padded..(base + 1) * padded];
        if LINEAR {
            // Preserve the affine kernel's finite diagonal/deletion floors,
            // including columns without any overlapping predecessor block.
            for local in (0..row.len).step_by(WIDTH) {
                let initial =
                    (i32x8::splat(NEG32) + load8(profile, start + local)).max(i32x8::splat(NEG32));
                store8(matrix.data, row.m_offset + local, initial);
            }
        }
        // The optional AVX-512 body consumes sixteen columns when both rows
        // contain them. Logical bands still round to eight; any final block
        // uses the existing AVX2/NEON kernel, with no scores outside the band.
        for &pred in &node.incoming {
            let rank = graph.nodes[pred].rank;
            if rank < beg || rank >= beg + i {
                continue;
            }
            let p = rank - beg;
            if head[p] == NEG {
                continue;
            }
            let previous = matrix.rows[p];
            let overlap_start = start.max(previous.start);
            let overlap_stop = stop.min(previous.start + previous.len);
            #[allow(unused_mut)]
            let mut body_end = overlap_start;
            #[cfg(feature = "poa-avx512")]
            while body_end + WIDE_WIDTH <= overlap_stop {
                let local = body_end - start;
                let prior = body_end - previous.start;
                let diagonal = load16(matrix.data, previous.m_offset + prior - 1);
                let previous_m = load16(matrix.data, previous.m_offset + prior);
                let m = if LINEAR {
                    load16(matrix.data, row.m_offset + local)
                        .max(diagonal + load16(profile, body_end))
                        .max(previous_m + ext16)
                } else {
                    let previous_d = load16(matrix.data, previous.d_offset + prior);
                    let d = load16(matrix.data, row.d_offset + local)
                        .max(previous_d + ext16)
                        .max(previous_m + open16);
                    store16(matrix.data, row.d_offset + local, d);
                    load16(matrix.data, row.m_offset + local).max(diagonal)
                };
                store16(matrix.data, row.m_offset + local, m);
                body_end += WIDE_WIDTH;
            }
            for j in (body_end..overlap_stop).step_by(WIDTH) {
                let local = j - start;
                let prior = j - previous.start;
                let diagonal = load8(matrix.data, previous.m_offset + prior - 1);
                let previous_m = load8(matrix.data, previous.m_offset + prior);
                let m = if LINEAR {
                    load8(matrix.data, row.m_offset + local)
                        .max(diagonal + load8(profile, j))
                        .max(previous_m + ext)
                } else {
                    let previous_d = load8(matrix.data, previous.d_offset + prior);
                    let d = load8(matrix.data, row.d_offset + local)
                        .max(previous_d + ext)
                        .max(previous_m + open);
                    store8(matrix.data, row.d_offset + local, d);
                    load8(matrix.data, row.m_offset + local).max(diagonal)
                };
                store8(matrix.data, row.m_offset + local, m);
            }
        }
        let mut carry = NEG32;
        #[allow(unused_mut)]
        let mut body_end = 0;
        #[cfg(feature = "poa-avx512")]
        while body_end + WIDE_WIDTH <= row.len {
            let md = if LINEAR {
                load16(matrix.data, row.m_offset + body_end)
            } else {
                let diagonal = load16(matrix.data, row.m_offset + body_end)
                    + load16(profile, start + body_end);
                diagonal.max(load16(matrix.data, row.d_offset + body_end))
            };
            let next = insertion_prefix16(md, carry, gap_open, gap_ext);
            let a = next.to_array();
            let current = i32x16::new([
                carry, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11],
                a[12], a[13], a[14],
            ]);
            if !LINEAR {
                store16(matrix.data, row.i_offset + body_end, current);
            }
            store16(matrix.data, row.m_offset + body_end, md.max(current));
            carry = next.as_array()[WIDE_WIDTH - 1];
            body_end += WIDE_WIDTH;
        }
        for local in (body_end..row.len).step_by(WIDTH) {
            let md = if LINEAR {
                load8(matrix.data, row.m_offset + local)
            } else {
                let diagonal =
                    load8(matrix.data, row.m_offset + local) + load8(profile, start + local);
                diagonal.max(load8(matrix.data, row.d_offset + local))
            };
            let next = insertion_prefix(md, carry, gap_open, gap_ext);
            let a = next.to_array();
            let current = i32x8::new([carry, a[0], a[1], a[2], a[3], a[4], a[5], a[6]]);
            if !LINEAR {
                store8(matrix.data, row.i_offset + local, current);
            }
            store8(matrix.data, row.m_offset + local, md.max(current));
            carry = next.as_array()[WIDTH - 1];
        }
        if params.f != 0 && adaptive {
            let scores = &matrix.data[row.m_offset..row.m_offset + row.len];
            #[cfg(feature = "poa-avx512")]
            let maximum_score = row_maximum16(scores);
            #[cfg(not(feature = "poa-avx512"))]
            let maximum_score = scores
                .as_chunks::<WIDTH>()
                .0
                .iter()
                .fold(i32x8::splat(NEG32), |best, chunk| best.max(load8(chunk, 0)))
                .reduce_max();
            let argmax = scores
                .iter()
                .position(|&score| score == maximum_score)
                .unwrap();
            let maximum = (start + argmax) as i64;
            peak[i] = maximum;
            let mut max_streak = 0;
            let mut is_match = false;
            if node.base == seq[maximum as usize] {
                for &pred in &node.incoming {
                    let rank = graph.nodes[pred].rank;
                    if rank < beg || rank >= beg + i {
                        continue;
                    }
                    let p = rank - beg;
                    if head[p] == NEG {
                        continue;
                    }
                    max_streak = max_streak.max(streak[p]);
                    if peak[p] + 1 == maximum {
                        streak[i] = streak[i].max(streak[p] + 1);
                        is_match = true;
                    }
                }
            }
            if !is_match && max_streak < 30 {
                extra[i] = (extra[i] + max_streak + 1).min(5 * band);
            }
            if streak[i] >= 30 {
                offset_left[i] = maximum - head[i];
                offset_right[i] = maximum - head[i];
                extra[i] = 0;
                for &succ in &node.outgoing {
                    let rank = graph.nodes[succ].rank;
                    if rank > beg + i && rank <= end {
                        let s = rank - beg;
                        offset_left[s] = offset_left[i];
                        offset_right[s] = offset_right[i];
                    }
                }
            }
            for &succ in &node.outgoing {
                let rank = graph.nodes[succ].rank;
                if rank <= beg + i || rank > end {
                    continue;
                }
                let s = rank - beg;
                offset_left[s] = offset_left[s].min(offset_left[i]);
                offset_right[s] = offset_right[s].max(offset_right[i]);
                peak_left[s] = peak_left[s].min(maximum);
                peak_right[s] = peak_right[s].max(maximum + 1);
                extra[s] = if extra[i] != 0 {
                    extra[s].max(extra[i])
                } else {
                    0
                };
            }
        }
    }
    if LINEAR {
        let trace = LinearTrace {
            matrix: &matrix,
            graph,
            beg,
            extension: gap_ext,
        };
        traceback(
            params,
            graph,
            beg,
            n,
            &seq,
            m,
            &head,
            &trace,
            i64::from(gap_open),
            i64::from(gap_ext),
            trace_policy,
        )
    } else {
        traceback(
            params,
            graph,
            beg,
            n,
            &seq,
            m,
            &head,
            &matrix,
            i64::from(gap_open),
            i64::from(gap_ext),
            trace_policy,
        )
    }
}

fn poa_scalar_i64(
    params: &Params,
    graph: &Graph,
    beg_id: usize,
    end_id: usize,
    query: &[u8],
    adaptive: bool,
    band_b: usize,
    trace_policy: TracebackPolicy,
) -> Result<Vec<AlignedBase>> {
    if beg_id >= graph.nodes.len() || end_id >= graph.nodes.len() {
        return Err("alignment anchor is not in graph".into());
    }
    let beg = graph.nodes[beg_id].rank;
    let end = graph.nodes[end_id].rank;
    if end <= beg || end >= graph.rank.len() {
        return Err("alignment anchors are not topologically ordered".into());
    }
    let n = end - beg + 1;
    let m = query.len().checked_add(2).ok_or("sequence is too long")?;
    if n > i32::MAX as usize || m > i32::MAX as usize {
        return Err("alignment exceeds coordinate limits".into());
    }
    let unknown = params.encode(b'N');
    let padded = (m / WIDTH + 1) * WIDTH;
    let mut seq = Vec::with_capacity(padded);
    seq.push(unknown);
    seq.extend(query.iter().map(|&c| params.encode(c)));
    seq.resize(padded, unknown);
    let adaptive = adaptive || params.adaptive;
    let band = band_b
        .saturating_add(m.checked_div(params.f).unwrap_or(0))
        .min(i32::MAX as usize) as i64;
    let gap_ext = i64::from(params.gap_ext);
    let gap_open = i64::from(params.gap_open) + gap_ext;
    let mut head = vec![NEG; n];
    let mut tail = vec![NEG; n];
    let mut support = vec![0_i64; n];
    head[0] = 0;
    // Most-supported-path distances determine a static band even when there
    // are branches of very different lengths in the DAG.
    for i in 1..n {
        let node = &graph.nodes[graph.rank[beg + i]];
        let mut best: Option<(usize, usize)> = None;
        for (k, &pred) in node.incoming.iter().enumerate() {
            let rank = graph.nodes[pred].rank;
            if rank < beg || rank >= beg + i {
                continue;
            }
            let p = rank - beg;
            if head[p] == NEG {
                continue;
            }
            if best.is_none_or(|(prev, weight)| {
                node.in_weights[k] > weight
                    || (node.in_weights[k] == weight && support[p] > support[prev])
            }) {
                best = Some((p, node.in_weights[k]));
            }
        }
        if let Some((p, w)) = best {
            head[i] = head[p] + 1;
            support[i] = support[p] + w as i64;
        }
    }
    tail[n - 1] = 1;
    for i in (0..n - 1).rev() {
        let node = &graph.nodes[graph.rank[beg + i]];
        let mut best: Option<(usize, usize)> = None;
        for (k, &succ) in node.outgoing.iter().enumerate() {
            let rank = graph.nodes[succ].rank;
            if rank <= beg + i || rank > end {
                continue;
            }
            let s = rank - beg;
            if tail[s] == NEG {
                continue;
            }
            if best.is_none_or(|(prev, weight)| {
                node.out_weights[k] > weight
                    || (node.out_weights[k] == weight && support[s] > support[prev])
            }) {
                best = Some((s, node.out_weights[k]));
            }
        }
        if let Some((s, w)) = best {
            tail[i] = tail[s] + 1;
            support[i] = support[s] + w as i64;
        }
    }
    if head[n - 1] == NEG {
        return Err("no graph path connects alignment anchors".into());
    }
    let mut peak = vec![0_i64; n];
    let mut streak = vec![0_i64; n];
    let mut peak_left = vec![m as i64; n];
    let mut peak_right = vec![0_i64; n];
    let mut offset_left = vec![0_i64; n];
    let mut offset_right = vec![0_i64; n];
    let mut extra = vec![0_i64; n];
    let mut rows: Vec<Row> = (0..n).map(|_| Row::default()).collect();
    for i in 0..n {
        if head[i] == NEG || tail[i] == NEG {
            continue;
        }
        let (left, right) = if params.f == 0 {
            (0, m as i64)
        } else if adaptive {
            let a = peak_left[i]
                .min(head[i] + offset_left[i])
                .min(m as i64 - tail[i]);
            let b = peak_right[i]
                .max(head[i] + offset_right[i])
                .max(m as i64 - tail[i]);
            (
                (a - band - extra[i]).max(0),
                (b + band + extra[i]).min(m as i64),
            )
        } else {
            (
                (head[i].min(m as i64 - tail[i]) - band).max(0),
                (head[i].max(m as i64 - tail[i]) + band).min(m as i64),
            )
        };
        if left > right || right < 0 {
            return Err("alignment band does not intersect graph path".into());
        }
        let start = left as usize / WIDTH * WIDTH;
        let stop = (right as usize / WIDTH + 1) * WIDTH;
        let mut row = Row::new(start, stop)?;
        if i == 0 {
            if !row.contains(0) {
                return Err("alignment band excludes source".into());
            }
            row.m[0] = i64::from(params.score(unknown, unknown));
            for j in 1..row.m.len() {
                row.ins[j] = (row.ins[j - 1] + gap_ext).max(row.m[j - 1] + gap_open);
                row.m[j] = row.m[j].max(row.ins[j]);
            }
            rows[i] = row;
            continue;
        }
        let node = &graph.nodes[graph.rank[beg + i]];
        let base = if i == n - 1 { unknown } else { node.base };
        for (local, j) in (start..stop).enumerate() {
            let block = j / WIDTH * WIDTH;
            let mut diagonal = NEG;
            let mut deletion = NEG;
            for &pred in &node.incoming {
                let rank = graph.nodes[pred].rank;
                if rank < beg || rank >= beg + i {
                    continue;
                }
                let p = rank - beg;
                if head[p] == NEG {
                    continue;
                }
                let prev = &rows[p];
                // Upstream gates transitions a SIMD block at a time. Matching
                // this avoids architecture-dependent changes at band edges.
                if !prev.contains(block) {
                    continue;
                }
                if j > 0 {
                    diagonal = diagonal.max(prev.m(j - 1));
                }
                deletion = deletion.max(prev.d(j) + gap_ext).max(prev.m(j) + gap_open);
            }
            row.d[local] = deletion;
            let md = (diagonal + i64::from(params.score(base, seq[j]))).max(deletion);
            row.m[local] = md.max(row.ins[local]);
            if local + 1 < row.m.len() {
                row.ins[local + 1] = (row.ins[local] + gap_ext).max(md + gap_open);
            }
        }
        if params.f != 0 && adaptive {
            let mut argmax = 0;
            for j in 1..row.m.len() {
                if row.m[j] > row.m[argmax] {
                    argmax = j;
                }
            }
            let maximum = (start + argmax) as i64;
            peak[i] = maximum;
            let mut max_streak = 0;
            let mut is_match = false;
            if node.base == seq[maximum as usize] {
                for &pred in &node.incoming {
                    let rank = graph.nodes[pred].rank;
                    if rank < beg || rank >= beg + i {
                        continue;
                    }
                    let p = rank - beg;
                    if head[p] == NEG {
                        continue;
                    }
                    max_streak = max_streak.max(streak[p]);
                    if peak[p] + 1 == maximum {
                        streak[i] = streak[i].max(streak[p] + 1);
                        is_match = true;
                    }
                }
            }
            if !is_match && max_streak < 30 {
                extra[i] = (extra[i] + max_streak + 1).min(5 * band);
            }
            if streak[i] >= 30 {
                offset_left[i] = maximum - head[i];
                offset_right[i] = maximum - head[i];
                extra[i] = 0;
                for &succ in &node.outgoing {
                    let rank = graph.nodes[succ].rank;
                    if rank > beg + i && rank <= end {
                        let s = rank - beg;
                        offset_left[s] = offset_left[i];
                        offset_right[s] = offset_right[i];
                    }
                }
            }
            for &succ in &node.outgoing {
                let rank = graph.nodes[succ].rank;
                if rank <= beg + i || rank > end {
                    continue;
                }
                let s = rank - beg;
                offset_left[s] = offset_left[s].min(offset_left[i]);
                offset_right[s] = offset_right[s].max(offset_right[i]);
                peak_left[s] = peak_left[s].min(maximum);
                peak_right[s] = peak_right[s].max(maximum + 1);
                extra[s] = if extra[i] != 0 {
                    extra[s].max(extra[i])
                } else {
                    0
                };
            }
        }
        rows[i] = row;
    }
    traceback(
        params,
        graph,
        beg,
        n,
        &seq,
        m,
        &head,
        rows.as_slice(),
        gap_open,
        gap_ext,
        trace_policy,
    )
}

#[allow(clippy::too_many_arguments)]
fn traceback<M: TraceMatrix + ?Sized>(
    params: &Params,
    graph: &Graph,
    beg: usize,
    n: usize,
    seq: &[usize],
    m: usize,
    head: &[i64],
    rows: &M,
    gap_open: i64,
    gap_ext: i64,
    trace_policy: TracebackPolicy,
) -> Result<Vec<AlignedBase>> {
    if matches!(trace_policy, TracebackPolicy::NativeLinear) {
        return traceback_native_linear(params, graph, beg, n, seq, m, head, rows, gap_ext);
    }
    let mut i = n - 1;
    let mut j = m - 1;
    let mut op = ALL;
    let mut result = Vec::with_capacity(m);
    let mut steps = 0;
    while i > 0 || j > 0 {
        steps += 1;
        if steps > n + m {
            return Err("alignment traceback failed to advance".into());
        }
        let row = MatrixRow {
            matrix: rows,
            index: i,
        };
        if !row.contains(j) || row.m(j) <= rows.negative() / 2 {
            return Err("alignment traceback left active band".into());
        }
        let node = &graph.nodes[graph.rank[beg + i]];
        let base = if i == n - 1 {
            params.encode(b'N')
        } else {
            node.base
        };
        let score = i64::from(params.score(base, seq[j]));
        // Linear traceback derives these from M. Evaluate each once per step
        // so a high-degree node does not repeatedly rescan its predecessors.
        let deletion = row.d(j);
        let insertion = row.ins(j);
        let choose = |state: u8, penalty: i64, previous_j: usize| -> Option<usize> {
            let mut best = None;
            let mut weight = 0;
            for (k, &pred) in node.incoming.iter().enumerate() {
                let rank = graph.nodes[pred].rank;
                if rank < beg || rank >= beg + i {
                    continue;
                }
                let p = rank - beg;
                if head[p] == NEG || !rows.contains_at(p, previous_j) {
                    continue;
                }
                let source = if state == DELETE {
                    rows.d_at(p, previous_j)
                } else {
                    rows.m_at(p, previous_j)
                };
                let target = if state == MATCH { row.m(j) } else { deletion };
                if target == source + penalty && (best.is_none() || node.in_weights[k] > weight) {
                    best = Some(k);
                    weight = node.in_weights[k];
                }
            }
            best
        };
        let preferred = if op & MATCH != 0 && j > 0 && base == seq[j] {
            choose(MATCH, score, j - 1)
        } else {
            None
        };
        let preferred =
            preferred.filter(|&k| node.in_weights[k] >= node.in_weights.iter().sum::<usize>() / 10);
        if let Some(k) = preferred {
            push_diagonal(&mut result, graph, i, n, j, m, seq[j], node.id, base);
            i = graph.nodes[node.incoming[k]].rank - beg;
            j -= 1;
            op = ALL;
            continue;
        }
        if op & DELETE != 0 && (op == DELETE || row.m(j) == deletion) {
            // Prefer opening a gap over extending it when both attain the same
            // score, then prefer the incoming edge with the greatest support.
            if let Some(k) = choose(INSERT, gap_open, j) {
                i = graph.nodes[node.incoming[k]].rank - beg;
                // With zero opening cost, opening and extending are tied;
                // excluding DELETE here can strand traceback at column zero.
                op = if params.gap_open == 0 {
                    ALL
                } else {
                    MATCH | INSERT
                };
                continue;
            }
            if let Some(k) = choose(DELETE, gap_ext, j) {
                i = graph.nodes[node.incoming[k]].rank - beg;
                op = DELETE;
                continue;
            }
        }
        if op & INSERT != 0
            && j > 0
            && row.contains(j - 1)
            && (op == INSERT || row.m(j) == insertion)
        {
            if insertion == row.m(j - 1) + gap_open {
                result.push(AlignedBase {
                    node: None,
                    base: seq[j],
                    aligned: None,
                });
                j -= 1;
                // The same tied-state case applies to an insertion run.
                op = if params.gap_open == 0 {
                    ALL
                } else {
                    MATCH | DELETE
                };
                continue;
            }
            if insertion == row.ins(j - 1) + gap_ext {
                result.push(AlignedBase {
                    node: None,
                    base: seq[j],
                    aligned: None,
                });
                j -= 1;
                op = INSERT;
                continue;
            }
        }
        if op & MATCH != 0
            && j > 0
            && let Some(k) = choose(MATCH, score, j - 1)
        {
            push_diagonal(&mut result, graph, i, n, j, m, seq[j], node.id, base);
            i = graph.nodes[node.incoming[k]].rank - beg;
            j -= 1;
            op = ALL;
            continue;
        }
        return Err(format!(
            "alignment traceback has no predecessor at graph row {i}, query column {j}"
        ));
    }
    let start = graph.rank[beg];
    result.push(AlignedBase {
        node: Some(start),
        base: graph.nodes[start].base,
        aligned: None,
    });
    result.reverse();
    result.pop();
    Ok(result)
}

/// SPOA's linear NW policy: first score-equal diagonal in edge order, then
/// deletion in edge order, then insertion. Edge support affects consensus,
/// never alignment ties. Source/sink sentinels contribute a constant score;
/// the sink chooses the first terminal in topological order, as native NW does.
#[allow(clippy::too_many_arguments)]
fn traceback_native_linear<M: TraceMatrix + ?Sized>(
    params: &Params,
    graph: &Graph,
    beg: usize,
    n: usize,
    seq: &[usize],
    m: usize,
    head: &[i64],
    rows: &M,
    gap: i64,
) -> Result<Vec<AlignedBase>> {
    let mut i = n - 1;
    let mut j = m - 1;
    let mut result = Vec::with_capacity(m);
    while i > 0 || j > 0 {
        if !rows.contains_at(i, j) || rows.m_at(i, j) <= rows.negative() / 2 {
            return Err("native alignment traceback left active band".into());
        }
        let node = &graph.nodes[graph.rank[beg + i]];
        let base = if i == n - 1 {
            params.encode(b'N')
        } else {
            node.base
        };
        let score = i64::from(params.score(base, seq[j]));
        let predecessor = |column: usize, penalty: i64| -> Option<usize> {
            let mut chosen = None;
            for &pred in &node.incoming {
                let rank = graph.nodes[pred].rank;
                if rank < beg || rank >= beg + i {
                    continue;
                }
                let p = rank - beg;
                if head[p] != NEG
                    && rows.contains_at(p, column)
                    && rows.m_at(i, j) == rows.m_at(p, column) + penalty
                {
                    if i != n - 1 {
                        return Some(p);
                    }
                    chosen = Some(chosen.map_or(p, |old: usize| old.min(p)));
                }
            }
            chosen
        };
        if j > 0
            && let Some(p) = predecessor(j - 1, score)
        {
            push_diagonal(&mut result, graph, i, n, j, m, seq[j], node.id, base);
            i = p;
            j -= 1;
        } else if let Some(p) = predecessor(j, gap) {
            i = p;
        } else if j > 0
            && rows.contains_at(i, j - 1)
            && rows.m_at(i, j) == rows.m_at(i, j - 1) + gap
        {
            result.push(AlignedBase {
                node: None,
                base: seq[j],
                aligned: None,
            });
            j -= 1;
        } else {
            return Err(format!(
                "native alignment traceback has no predecessor at graph row {i}, query column {j}"
            ));
        }
    }
    let start = graph.rank[beg];
    result.push(AlignedBase {
        node: Some(start),
        base: graph.nodes[start].base,
        aligned: None,
    });
    result.reverse();
    result.pop();
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn push_diagonal(
    result: &mut Vec<AlignedBase>,
    graph: &Graph,
    i: usize,
    n: usize,
    j: usize,
    m: usize,
    query_base: usize,
    node_id: usize,
    node_base: usize,
) {
    if i == n - 1 && j != m - 1 {
        result.push(AlignedBase {
            node: None,
            base: query_base,
            aligned: None,
        });
    } else if node_base == query_base {
        result.push(AlignedBase {
            node: Some(node_id),
            base: graph.nodes[node_id].base,
            aligned: None,
        });
    } else {
        let parent = graph.nodes[node_id].parent;
        result.push(AlignedBase {
            node: graph.nodes[parent].aligned[query_base],
            base: query_base,
            aligned: Some(parent),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn general_poa_keeps_support_weighted_traceback() {
        let mut params = Params {
            gap_open: 0,
            gap_ext: -4,
            f: 0,
            ..Params::default()
        };
        let mut graph = Graph::new(&params);
        let first = graph.add_node(params.encode(b'A'));
        let supported = graph.add_node(params.encode(b'A'));
        let end = graph.add_node(params.encode(b'T'));
        for (from, to) in [
            (0, first),
            (0, supported),
            (first, end),
            (supported, end),
            (end, 1),
        ] {
            graph.add_edge(from, to);
        }
        // The first equally optimal incoming edge is deliberately less supported.
        for _ in 0..9 {
            graph.add_edge(supported, end);
        }
        graph.rank = vec![0, first, supported, end, 1];
        for (rank, &id) in graph.rank.iter().enumerate() {
            graph.nodes[id].rank = rank;
        }
        for seeded in [false, true] {
            params.seeding = seeded;
            let path = super::align(&params, &graph, b"AT").unwrap();
            assert_eq!(
                path.iter().filter_map(|item| item.node).collect::<Vec<_>>(),
                vec![0, supported, end]
            );
        }
    }
}
