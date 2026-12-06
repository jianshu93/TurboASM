// Derived from minipoa-rs, revision 58db9bcbe23a3b9996842c1ed650e7d1e6ef704e.
// MIT license; see LICENSE.
//! Ordered window processing on a reusable, bounded Rayon worker pool.
use crate::poa::Result;
use rayon::{ThreadPool, ThreadPoolBuilder, prelude::*};
use std::sync::{Arc, Mutex, OnceLock};

struct CachedPool {
    configured: usize,
    workers: usize,
    pool: Arc<ThreadPool>,
}

#[derive(Default)]
struct PoolCache {
    current: Option<CachedPool>,
}

impl PoolCache {
    fn get(&mut self, configured: usize, workers: usize) -> Result<Arc<ThreadPool>> {
        if let Some(current) = &self.current
            && current.configured == configured
            && current.workers >= workers
        {
            return Ok(Arc::clone(&current.pool));
        }
        let pool = ThreadPoolBuilder::new()
            .num_threads(workers)
            .thread_name(|i| format!("minipoa-align-{i}"))
            .build()
            .map_err(|error| format!("cannot start alignment worker pool: {error}"))?;
        let pool = Arc::new(pool);
        self.current = Some(CachedPool {
            configured,
            workers,
            pool: Arc::clone(&pool),
        });
        Ok(pool)
    }
}

/// Map independent alignment windows while retaining their input order.
///
/// The CLI uses one configured thread count for its entire run. Its pool is
/// reused between reads, growing only when more simultaneous windows become
/// available. Retaining only the most recent configuration avoids an unbounded
/// pool cache for library callers that change the thread count. In-flight calls
/// keep their pool alive through `Arc` when another caller replaces the cache.
pub(crate) fn map_ordered<T, R, F>(items: &[T], threads: usize, process: F) -> Result<Vec<R>>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> Result<R> + Sync + Send,
{
    let configured = threads.max(1);
    let workers = configured.min(items.len());
    if workers <= 1 {
        return items.iter().map(process).collect();
    }
    static CACHE: OnceLock<Mutex<PoolCache>> = OnceLock::new();
    let pool = CACHE
        .get_or_init(|| Mutex::new(PoolCache::default()))
        .lock()
        .map_err(|_| "alignment worker pool cache is poisoned".to_string())?
        .get(configured, workers)?;
    // Indexed parallel collection preserves order. Collecting Results after the
    // workers finish also makes the first error follow input order.
    let results: Vec<Result<R>> = pool.install(|| items.par_iter().map(process).collect());
    results.into_iter().collect()
}
