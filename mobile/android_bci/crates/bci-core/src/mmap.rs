//! The only system boundary. FileExt::read_exact_at and File::metadata
//! already provide safe pread/fstat, so these are the only FD conversions.
use crate::{invalid, PackSource, Result};
use memmap2::{Mmap, MmapOptions};
use std::collections::HashMap;
use std::fs::File;
use std::os::fd::{FromRawFd, OwnedFd, RawFd};
use std::sync::Arc;

pub(super) fn read_only(file: &File, bytes: usize) -> std::io::Result<Mmap> {
    // SAF descriptors are read-only pack snapshots. MAP_PRIVATE, PROT_READ,
    // no writable handles escape through this API. As with the native loader,
    // packs must be published by replacement, never modified/truncated in place
    // while a model is using them.
    unsafe { MmapOptions::new().len(bytes).map_copy_read_only(file) }
}

pub(super) fn duplicate(fd: RawFd) -> Result<OwnedFd> {
    // SAFETY: fcntl takes an integer, returns a fresh owned FD or -1 on error.
    let copy = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
    if copy < 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(unsafe { OwnedFd::from_raw_fd(copy) })
}

impl crate::pack_io::PackReader {
    /// Adopt detached SAF handles once, at the JNI boundary. Duplicate names
    /// for the same OS descriptor share a single File and close it once.
    ///
    /// # Safety
    /// For owns_fds=true the caller transfers exclusive ownership of every
    /// distinct nonnegative descriptor. Each must be valid and open. No copy
    /// of the raw PackSource may subsequently transfer or close those FDs.
    pub unsafe fn from_raw_source(source: PackSource) -> Result<Self> {
        if !source.owns_fds {
            return Self::new(&source);
        }
        let mut owners = HashMap::new();
        let mut files = HashMap::new();
        let mut bad_fd = false;
        // Acquire all handles before validating any names, even on failure.
        for (name, fd) in source.file_fds {
            if fd < 0 {
                bad_fd = true;
                continue;
            }
            let file = owners.entry(fd).or_insert_with(|| {
                // SAFETY: the caller transferred this FD, once per distinct key.
                Arc::new(File::from(unsafe { OwnedFd::from_raw_fd(fd) }))
            });
            files.insert(name, Arc::clone(file));
        }
        if bad_fd {
            return Err(invalid("negative pack descriptor"));
        }
        Self::from_files(source.directory_path, files)
    }
}

// Keep platform FFI in this boundary. The rest of telemetry uses safe Rust.
#[cfg(target_os = "macos")]
pub(super) fn resident_memory() -> (u64, u64) {
    use std::mem::{size_of, MaybeUninit};
    let mut task = MaybeUninit::<libc::proc_taskinfo>::uninit();
    let size = size_of::<libc::proc_taskinfo>() as libc::c_int;
    // SAFETY: proc_pidinfo writes at most size bytes into the matching
    // proc_taskinfo storage. Only read it after a complete write.
    let rss = unsafe {
        if libc::proc_pidinfo(
            libc::getpid(),
            libc::PROC_PIDTASKINFO,
            0,
            task.as_mut_ptr().cast(),
            size,
        ) == size
        {
            task.assume_init().pti_resident_size
        } else {
            0
        }
    };
    let mut usage = MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: getrusage initializes rusage on success. Darwin reports bytes.
    let peak = unsafe {
        if libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) == 0 {
            usage.assume_init().ru_maxrss.max(0) as u64
        } else {
            0
        }
    };
    (rss, peak.max(rss))
}

#[cfg(target_os = "android")]
pub(super) fn thermal_sample() -> Option<f32> {
    use libc::c_void;
    #[link(name = "android")]
    extern "C" {
        fn AThermal_acquireManager() -> *mut c_void;
        fn AThermal_getThermalHeadroom(manager: *mut c_void, forecast_seconds: i32) -> f32;
        fn AThermal_releaseManager(manager: *mut c_void);
    }
    // SAFETY: the NDK owns this opaque handle. It never escapes this
    // sample, and every successful acquisition has exactly one release.
    unsafe {
        let handle = AThermal_acquireManager();
        if handle.is_null() {
            return None;
        }
        let sample = AThermal_getThermalHeadroom(handle, 0);
        AThermal_releaseManager(handle);
        sample.is_finite().then_some(sample)
    }
}

#[cfg(test)]
mod tests {
    use crate::{PackReader, PackSource};
    use std::io::{ErrorKind, Read};
    use std::os::fd::IntoRawFd;
    use std::os::unix::net::UnixStream;

    #[test]
    fn aliases_are_owned_once_and_dropped_on_error() {
        for invalid in [false, true] {
            let (send, mut receive) = UnixStream::pair().unwrap();
            receive.set_nonblocking(true).unwrap();
            let raw = send.into_raw_fd();
            let source = PackSource {
                owns_fds: true,
                file_fds: [("one".into(), raw), ("two".into(), raw)].into(),
                directory_path: invalid.then(|| "must not mix directory and fds".into()),
            };
            // SAFETY: send was detached above, and both keys alias one handle.
            let result = unsafe { PackReader::from_raw_source(source) };
            if invalid {
                assert!(result.is_err());
            } else {
                let reader = result.unwrap();
                let clone = reader.clone();
                drop(reader);
                assert_eq!(
                    receive.read(&mut [0]).unwrap_err().kind(),
                    ErrorKind::WouldBlock
                );
                drop(clone);
            }
            assert_eq!(receive.read(&mut [0]).unwrap(), 0);
        }
    }
}
