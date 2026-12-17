mod allocator_relief;
pub mod ani;
pub mod consensus;
pub mod correction;
pub mod dedup;
pub mod diagnostics;
pub mod graph;
mod graph_spill_serde;
pub mod io;
pub mod mapper;
pub mod metamdbg;
mod metamdbg_adjacency;
pub mod metamdbg_basespace;
pub mod metamdbg_chainer;
pub mod metamdbg_correction;
pub mod metamdbg_finalize;
pub mod metamdbg_graph_reads;
mod metamdbg_initial;
pub mod metamdbg_keys;
pub mod metamdbg_polish;
pub mod metamdbg_postprocess;
pub mod metamdbg_simplify;
pub mod minimizer;
pub mod mread_poa;
pub mod overlap;
pub mod paf;
pub mod pipeline;
pub mod poa;
pub mod polish_store;
pub mod read_validation;
pub mod reconstruct;
pub mod reconstruct_store;
pub mod store;
pub mod strand;
pub mod threading;

pub mod windowed_graph_reads;

pub(crate) mod sequence_spool;

// Match the CLI allocator in the single module-test executable.
#[cfg(all(test, feature = "mimalloc"))]
#[global_allocator]
static TEST_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;
