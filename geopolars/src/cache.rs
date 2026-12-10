//! Caching PROJ objects, which cost more to build than a morsel costs to process.

use std::borrow::Borrow;
use std::cell::RefCell;
use std::hash::Hash;
use std::rc::Rc;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError};

use polars::prelude::{PlHashMap, PolarsResult};

/// The most values a cache holds.
pub(crate) const CACHE_CAPACITY: usize = 16;

/// Values that are costly to build, by key, for a `thread_local!`.
/// A full cache is emptied before the next value goes in.
pub(crate) struct ThreadCache<K, V>(RefCell<Values<K, V>>);

struct Values<K, V> {
    all: PlHashMap<K, Rc<V>>,
    /// Compared by content, not by address.
    /// Each plugin call imports its dtype afresh, into a new `Arc` of metadata,
    /// so the same CRS is never at the same address twice.
    last: Option<(K, Rc<V>)>,
}

impl<K, V> Default for ThreadCache<K, V> {
    fn default() -> Self {
        Self(RefCell::new(Values {
            all: PlHashMap::default(),
            last: None,
        }))
    }
}

impl<K: Hash + Eq + Clone, V> ThreadCache<K, V> {
    /// The value for `key`, built by `build` if it is not cached yet.
    /// A value that fails to build is not cached, and is built again the next time.
    pub(crate) fn get_or_build<Q>(
        &self,
        key: &Q,
        build: impl FnOnce() -> PolarsResult<V>,
    ) -> PolarsResult<Rc<V>>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ToOwned<Owned = K> + ?Sized,
    {
        let mut values = self.0.borrow_mut();
        if let Some((last_key, value)) = &values.last {
            if last_key.borrow() == key {
                return Ok(Rc::clone(value));
            }
        }
        if let Some((cached_key, value)) = values.all.get_key_value(key) {
            let (cached_key, value) = (cached_key.clone(), Rc::clone(value));
            values.last = Some((cached_key, Rc::clone(&value)));
            return Ok(value);
        }
        // Built outside the borrow, so nothing is held while PROJ runs.
        drop(values);
        let value = Rc::new(build()?);
        let mut values = self.0.borrow_mut();
        let key = key.to_owned();
        insert_emptying_when_full(&mut values.all, key.clone(), Rc::clone(&value));
        values.last = Some((key, Rc::clone(&value)));
        Ok(value)
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.0.borrow().all.len()
    }
}

/// Values that are costly to build, by key, for a `static` that every thread uses.
/// Like [ThreadCache], a full cache is emptied before the next value goes in,
/// and a value that fails to build is not cached.
///
/// Each key has a [Slot] with a lock of its own,
/// so a thread that wants a cached value never waits for another value to be built.
pub(crate) struct SharedCache<K, V> {
    /// Only locked to find or add a slot.
    slots: LazyLock<Mutex<PlHashMap<K, Slot<V>>>>,
    /// Held while a value is built, so only one is built at a time.
    /// PROJ looks every transformation up through one SQLite handle that all contexts share,
    /// so building two at once is no faster than one after the other, and was measured slower.
    building: Mutex<()>,
}

/// The value for one key of a [SharedCache], or `None` until it is built.
/// Not a `OnceLock`: a value that fails to build has to be left out,
/// and the value itself is used under the lock, as one thread at a time may use it.
type Slot<V> = Arc<Mutex<Option<V>>>;

impl<K, V> SharedCache<K, V> {
    pub(crate) const fn new() -> Self {
        Self {
            slots: LazyLock::new(Default::default),
            building: Mutex::new(()),
        }
    }
}

impl<K: Hash + Eq, V> SharedCache<K, V> {
    /// Applies `use_value` to the value for `key`, built by `build` if it is not cached yet.
    /// The slot of `key` is locked for both, so a thread waits for a value another one is building
    /// rather than building it again, and only one thread at a time uses a value.
    /// Threads that want other cached values do not wait.
    /// `build` must not use this cache.
    pub(crate) fn with_or_build<Q, R>(
        &self,
        key: &Q,
        build: impl FnOnce() -> PolarsResult<V>,
        use_value: impl FnOnce(&V) -> PolarsResult<R>,
    ) -> PolarsResult<R>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ToOwned<Owned = K> + ?Sized,
    {
        let slot = {
            let mut slots = lock(&self.slots);
            match slots.get(key) {
                Some(slot) => Arc::clone(slot),
                None => {
                    let slot = Slot::default();
                    insert_emptying_when_full(&mut slots, key.to_owned(), Arc::clone(&slot));
                    slot
                }
            }
        };
        // A slot the cache was emptied of while we waited for it still works, it is just not cached any more.
        let mut value = lock(&slot);
        if value.is_none() {
            // Left empty if this fails, so the next thread to want it builds it again.
            let _building = lock(&self.building);
            *value = Some(build()?);
        }
        use_value(value.as_ref().expect("just built"))
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        lock(&self.slots).len()
    }
}

/// Locks `mutex` even if a thread panicked holding it:
/// what it guards is only ever read, or replaced whole, so it cannot be left half changed.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn insert_emptying_when_full<K: Hash + Eq, V>(values: &mut PlHashMap<K, V>, key: K, value: V) {
    if values.len() >= CACHE_CAPACITY {
        values.clear();
    }
    values.insert(key, value);
}

#[cfg(test)]
mod tests {
    //! The caching itself cannot be seen from Python.

    use std::cell::Cell;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{mpsc, Barrier};
    use std::thread;
    use std::time::Duration;

    use polars::prelude::polars_bail;

    use super::*;

    #[test]
    fn builds_each_key_once_and_serves_the_same_value() {
        let cache = ThreadCache::<String, usize>::default();
        let builds = Cell::new(0);
        let get = |key: &str| {
            cache
                .get_or_build(key, || {
                    builds.set(builds.get() + 1);
                    Ok(key.len())
                })
                .unwrap()
        };

        let a = get("a");
        get("bb");
        assert!(Rc::ptr_eq(&a, &get("a")));
        assert!(Rc::ptr_eq(&a, &get("a")));
        assert_eq!(builds.get(), 2);
    }

    #[test]
    fn a_full_cache_still_serves_the_last_value() {
        let cache = ThreadCache::<String, usize>::default();
        let mut last = None;
        for i in 0..=CACHE_CAPACITY {
            last = Some(cache.get_or_build(&i.to_string(), || Ok(i)).unwrap());
        }
        assert!(cache.len() <= CACHE_CAPACITY);
        let served = cache
            .get_or_build(&CACHE_CAPACITY.to_string(), || unreachable!())
            .unwrap();
        assert!(Rc::ptr_eq(&last.unwrap(), &served));
    }

    #[test]
    fn a_shared_cache_builds_each_key_once() {
        let cache = SharedCache::<String, usize>::new();
        let builds = Cell::new(0);
        let get = |key: &str| {
            cache
                .with_or_build(
                    key,
                    || {
                        builds.set(builds.get() + 1);
                        Ok(key.len())
                    },
                    |&len| Ok(len),
                )
                .unwrap()
        };

        assert_eq!(get("a"), 1);
        assert_eq!(get("bb"), 2);
        assert_eq!(get("a"), 1);
        assert_eq!(builds.get(), 2);
    }

    #[test]
    fn a_full_shared_cache_starts_over_rather_than_growing() {
        let cache = SharedCache::<String, usize>::new();
        for i in 0..=CACHE_CAPACITY {
            cache
                .with_or_build(&i.to_string(), || Ok(i), |_| Ok(()))
                .unwrap();
        }
        assert!(cache.len() <= CACHE_CAPACITY);
    }

    #[test]
    fn a_shared_cache_builds_again_after_a_failed_build() {
        let cache = SharedCache::<String, usize>::new();
        let failed = cache.with_or_build("a", || polars_bail!(ComputeError: "no"), |&v| Ok(v));
        assert!(failed.is_err());
        assert_eq!(cache.with_or_build("a", || Ok(1), |&v| Ok(v)).unwrap(), 1);
    }

    #[test]
    fn a_shared_cache_serves_other_keys_while_building_one() {
        static CACHE: SharedCache<String, usize> = SharedCache::new();
        CACHE.with_or_build("cached", || Ok(1), |_| Ok(())).unwrap();

        let (started, wait_started) = mpsc::channel();
        let (release, wait_release) = mpsc::channel::<()>();
        let building = thread::spawn(move || {
            CACHE.with_or_build(
                "slow",
                || {
                    started.send(()).unwrap();
                    wait_release.recv().unwrap();
                    Ok(2)
                },
                |&v| Ok(v),
            )
        });
        wait_started.recv().unwrap();

        let (served, wait_served) = mpsc::channel();
        thread::spawn(move || {
            served
                .send(CACHE.with_or_build("cached", || unreachable!(), |&v| Ok(v)))
                .unwrap()
        });
        let served = wait_served.recv_timeout(Duration::from_secs(10));
        release.send(()).unwrap();
        assert_eq!(building.join().unwrap().unwrap(), 2);
        assert_eq!(served.expect("waited for another key to build").unwrap(), 1);
    }

    #[test]
    fn threads_that_want_the_same_key_at_once_build_it_once() {
        static CACHE: SharedCache<String, usize> = SharedCache::new();
        static BUILDS: AtomicUsize = AtomicUsize::new(0);
        let threads = 4;
        let all_ready = Arc::new(Barrier::new(threads));
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let all_ready = Arc::clone(&all_ready);
                thread::spawn(move || {
                    all_ready.wait();
                    CACHE.with_or_build(
                        "a",
                        || {
                            BUILDS.fetch_add(1, Ordering::Relaxed);
                            thread::sleep(Duration::from_millis(20));
                            Ok(1)
                        },
                        |&v| Ok(v),
                    )
                })
            })
            .collect();
        for handle in handles {
            assert_eq!(handle.join().unwrap().unwrap(), 1);
        }
        assert_eq!(BUILDS.load(Ordering::Relaxed), 1);
    }
}
