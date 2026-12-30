//! RADV can free most of its compiler scratch space without glibc returning
//! the pages to the OS, even after the blocking pool releases its workers.
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

// On RADV 25.0.7 (RX 7900 XTX and Ryzen 7700), helpers faulted in about
// 7 MiB with a warm shader cache and 100 MiB without one. Minor faults are
// a hint, not a measurement of live bytes. Ignore small compilations.
const LARGE_COMPILE: usize = 32 * 1024 * 1024;

#[derive(Default)]
pub(super) struct CompilerMemory {
    bytes: AtomicUsize,
}

impl CompilerMemory {
    pub(super) fn measure(&self, work: impl FnOnce()) {
        let before = minor_faults();
        work();
        if let (Some(before), Some(after)) = (before, minor_faults()) {
            // SAFETY: _SC_PAGESIZE takes no additional arguments.
            let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            if let Ok(size) = usize::try_from(size) {
                self.record(after.saturating_sub(before).saturating_mul(size));
            }
        }
    }

    fn record(&self, bytes: usize) {
        self.bytes.fetch_add(bytes.min(LARGE_COMPILE), Relaxed);
    }

    fn take_request(
        &self,
        released: &AtomicBool,
        peak_kib: impl FnOnce() -> Option<usize>,
    ) -> bool {
        // Combine startup sets (e.g. surface and composite). Don't accumulate
        // small compilations over unrelated frames or devices.
        if self.bytes.load(Relaxed) == 0 {
            return false;
        }
        let bytes = self.bytes.swap(0, Relaxed);
        // Avoid walking a large unrelated heap. In a fragmented process the
        // allocator lock can stall the foreground thread for a frame. Only
        // consider a trim when helpers account for roughly half the peak
        // resident set or more. Linux reports ru_maxrss in KiB.
        bytes >= LARGE_COMPILE
            && !released.load(Relaxed)
            && peak_kib().is_some_and(|peak| peak != 0 && peak.div_ceil(2) <= bytes / 1024)
            && !released.swap(true, Relaxed)
    }

    pub(super) fn after_draw(&self) {
        // Trimming walks all glibc arenas in this process. Do it at most
        // once, off the caller, after the first frame using the pipelines.
        // Trimming earlier can stall construction or the first scene build.
        static RELEASED: AtomicBool = AtomicBool::new(false);
        if self.take_request(&RELEASED, || {
            usize::try_from(usage(libc::RUSAGE_SELF)?.ru_maxrss).ok()
        }) {
            blocking::unblock(|| {
                // SAFETY: glibc's thread-safe malloc_trim takes a padding
                // size, has no caller-owned inputs and leaves live data intact.
                unsafe { libc::malloc_trim(0) };
            })
            .detach();
        }
    }
}

fn minor_faults() -> Option<usize> {
    usize::try_from(usage(libc::RUSAGE_THREAD)?.ru_minflt).ok()
}

fn usage(who: libc::c_int) -> Option<libc::rusage> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: usage points to writable storage for one rusage. Only a
    // successful getrusage initializes it.
    unsafe {
        if libc::getrusage(who, usage.as_mut_ptr()) != 0 {
            return None;
        }
        Some(usage.assume_init())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skip_process_wide_cleanup_when_the_heap_may_be_mostly_unrelated() {
        let released = AtomicBool::new(false);
        let memory = CompilerMemory::default();
        let twice = 2 * LARGE_COMPILE / 1024;
        for peak in [None, Some(0), Some(twice + 1)] {
            memory.record(LARGE_COMPILE);
            assert!(!memory.take_request(&released, || peak));
        }
        memory.record(LARGE_COMPILE);
        assert!(memory.take_request(&released, || Some(twice)));
    }

    #[test]
    fn only_large_compilations_between_draws_request_a_single_trim() {
        let released = AtomicBool::new(false);
        let first = CompilerMemory::default();
        let second = CompilerMemory::default();

        first.record(LARGE_COMPILE - 1);
        assert!(!first.take_request(&released, || Some(60 * 1024)));
        first.record(1);
        assert!(!first.take_request(&released, || Some(60 * 1024)));

        first.record(LARGE_COMPILE / 2);
        second.record(LARGE_COMPILE / 2);
        assert!(!second.take_request(&released, || Some(60 * 1024)));
        first.record(LARGE_COMPILE / 2);
        assert!(first.take_request(&released, || Some(60 * 1024)));
        second.record(LARGE_COMPILE);
        assert!(!second.take_request(&released, || Some(60 * 1024)));
    }
}
