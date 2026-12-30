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
        self.bytes
            .update(Relaxed, Relaxed, |total| total.saturating_add(bytes));
    }

    fn take_request(&self) -> Option<usize> {
        // Combine startup sets (e.g. surface and composite). Don't accumulate
        // small compilations over unrelated frames or devices.
        if self.bytes.load(Relaxed) == 0 {
            return None;
        }
        let bytes = self.bytes.swap(0, Relaxed);
        (bytes >= LARGE_COMPILE).then_some(bytes)
    }

    pub(super) fn after_draw(&self) {
        // Trimming walks all glibc arenas in this process. Do it at most
        // once, off the caller, after the first frame using the pipelines.
        // Trimming earlier can stall construction or the first scene build.
        static RELEASED: AtomicBool = AtomicBool::new(false);
        if let Some(bytes) = self.take_request()
            && !RELEASED.load(Relaxed)
        {
            blocking::unblock(move || {
                // Unlike getrusage's ru_maxrss, VmHWM excludes memory
                // inherited from a launcher before exec.
                if let Ok(status) = std::fs::read_to_string("/proc/self/status")
                    && claim_trim(bytes, &status, &RELEASED)
                {
                    // SAFETY: glibc's thread-safe malloc_trim takes a padding
                    // size and leaves live allocations intact.
                    unsafe { libc::malloc_trim(0) };
                }
            })
            .detach();
        }
    }
}

// Avoid walking a large unrelated heap. In a fragmented process the
// allocator lock can stall the foreground thread for a frame. Only
// consider a trim when helper faults suggest compilation accounts for
// roughly half the peak resident set or more.
fn claim_trim(bytes: usize, status: &str, released: &AtomicBool) -> bool {
    let peak_kib = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .and_then(|value| value.trim().strip_suffix(" kB"))
        .and_then(|value| value.parse::<usize>().ok());
    peak_kib.is_some_and(|peak| peak != 0 && peak.div_ceil(2) <= bytes / 1024)
        && !released.swap(true, Relaxed)
}

fn minor_faults() -> Option<usize> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: usage points to writable storage for one rusage. Only a
    // successful getrusage initializes it.
    unsafe {
        if libc::getrusage(libc::RUSAGE_THREAD, usage.as_mut_ptr()) != 0 {
            return None;
        }
        usize::try_from(usage.assume_init().ru_minflt).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skip_process_wide_cleanup_when_the_heap_may_be_mostly_unrelated() {
        let released = AtomicBool::new(false);
        for status in [
            "",
            "VmRSS: 1024 kB",
            "VmHWM: 42 MB",
            "VmHWM: 0 kB",
            "VmHWM: 65537 kB",
        ] {
            assert!(!claim_trim(LARGE_COMPILE, status, &released));
        }
        let status = "Name:\ttest\nVmHWM:\t   65536 kB\nVmRSS:\t   32000 kB";
        assert!(claim_trim(LARGE_COMPILE, status, &released));
        assert!(!claim_trim(LARGE_COMPILE, status, &released));
    }

    #[test]
    fn combine_whole_worker_counts_between_draws_only() {
        let first = CompilerMemory::default();
        let second = CompilerMemory::default();

        first.record(LARGE_COMPILE - 1);
        assert_eq!(first.take_request(), None);
        first.record(1);
        assert_eq!(first.take_request(), None);
        first.record(LARGE_COMPILE / 2);
        second.record(LARGE_COMPILE / 2);
        assert_eq!(second.take_request(), None);
        first.record(LARGE_COMPILE / 2);
        assert_eq!(first.take_request(), Some(LARGE_COMPILE));
        second.record(3 * LARGE_COMPILE);
        let bytes = second.take_request().unwrap();
        assert!(claim_trim(
            bytes,
            "VmHWM: 131072 kB",
            &AtomicBool::new(false)
        ));
    }
}
