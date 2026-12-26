//! The public C ABI. Each pointer is borrowed for the duration of one call
//! except detached file descriptors, owned handles and returned JSON strings.
//! Every exported entry uses guarded or boundary to contain Rust panics.
#![allow(non_camel_case_types)]

use crate::runtime::{self, backend, invalid, policy, FettuccineHandle, StudioHandle};
use bci_core::{BackendKind, BciError, PackSource, Result, RuntimeConfig, StudioOptions};
use std::cell::Cell;
use std::ffi::{c_char, c_int, CStr, CString, OsStr};
use std::os::unix::ffi::OsStrExt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::ptr::{self, null_mut};
use std::slice;

pub const BCI_C_API_EXTENSIONS_VERSION: u32 = 3;
pub type bci_studio_handle_t = StudioHandle;
pub type bci_fettuccine_handle_t = FettuccineHandle;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct bci_fd_entry_t {
    pub name: *const c_char,
    pub fd: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct bci_studio_options_t {
    pub backend: u32,
    pub closed_gate_backend: u32,
    pub beam: u32,
    pub decode_policy: u32,
    pub max_tokens: u32,
    pub ctc_threshold: f32,
    pub long_pause_hold: u32,
    pub enable_turn_rescore: u32,
    pub enable_coopmat: u32,
    pub pipeline_cache_path: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum bci_error_code_t {
    BCI_OK = 0,
    BCI_ERROR_INVALID_ARGUMENT = 1,
    BCI_ERROR_IO = 2,
    BCI_ERROR_OUT_OF_MEMORY = 3,
    BCI_ERROR_DEVICE_LOST = 4,
    BCI_ERROR_CANCELLED = 5,
    BCI_ERROR_RESET_REQUIRED = 6,
    BCI_ERROR_RUNTIME = 7,
}
pub use bci_error_code_t::*;

thread_local! {
    static LAST_ERROR: Cell<bci_error_code_t> = const { Cell::new(BCI_OK) };
}

pub(crate) fn classify(error: &BciError) -> bci_error_code_t {
    match error {
        BciError::InvalidArgument(_) => BCI_ERROR_INVALID_ARGUMENT,
        BciError::Io(e) if e.kind() == std::io::ErrorKind::OutOfMemory => BCI_ERROR_OUT_OF_MEMORY,
        BciError::Io(_) => BCI_ERROR_IO,
        BciError::DeviceLost(_) => BCI_ERROR_DEVICE_LOST,
        BciError::Cancelled => BCI_ERROR_CANCELLED,
        BciError::SessionPoisoned(_) => BCI_ERROR_RESET_REQUIRED,
        BciError::Backend(s)
            if s.contains("ERROR_OUT_OF_HOST_MEMORY")
                || s.contains("ERROR_OUT_OF_DEVICE_MEMORY") =>
        {
            BCI_ERROR_OUT_OF_MEMORY
        }
        BciError::PackValidation(s) if s == "pack does not fit in memory" => {
            BCI_ERROR_OUT_OF_MEMORY
        }
        _ => BCI_ERROR_RUNTIME,
    }
}

pub(crate) fn message(error: &BciError) -> std::borrow::Cow<'_, str> {
    match error {
        BciError::InvalidArgument(text)
        | BciError::Backend(text)
        | BciError::DeviceLost(text)
        | BciError::PackValidation(text)
        | BciError::LanguageModel(text) => text.as_str().into(),
        BciError::SessionPoisoned(_) => {
            "Studio step failed after state changed. Reset before retrying.".into()
        }
        BciError::Cancelled => "Benchmark cancelled".into(),
        BciError::Io(e) => e.to_string().into(),
    }
}

// SAFETY: The caller supplies a writable, non-overlapping output of at least
// size bytes, or null. This also works with zero capacity and on panic paths.
unsafe fn report(out: *mut c_char, size: usize, text: &str) {
    if out.is_null() || size == 0 {
        return;
    }
    let mut n = text.len().min(size - 1);
    while !text.is_char_boundary(n) {
        n -= 1;
    }
    unsafe {
        ptr::copy_nonoverlapping(text.as_ptr(), out.cast(), n);
        out.add(n).write(0);
    }
}

// A panic payload can itself have a panicking destructor. Contain that too.
pub(crate) fn contained<T>(operation: impl FnOnce() -> T) -> Option<T> {
    match catch_unwind(AssertUnwindSafe(operation)) {
        Ok(value) => Some(value),
        Err(payload) => {
            if let Err(second) = catch_unwind(AssertUnwindSafe(|| drop(payload))) {
                std::mem::forget(second);
            }
            None
        }
    }
}

fn boundary<T>(failed: T, operation: impl FnOnce() -> T) -> T {
    contained(operation).unwrap_or_else(|| {
        LAST_ERROR.set(BCI_ERROR_RUNTIME);
        failed
    })
}

// SAFETY: Same output contract as report. All validation, operation, result
// conversion and cleanup happen inside the catch boundary.
unsafe fn guarded<T: Copy>(
    out: *mut c_char,
    size: usize,
    failed: T,
    operation: impl FnOnce() -> Result<T>,
) -> T {
    contained(|| {
        LAST_ERROR.set(BCI_OK);
        unsafe { report(out, size, "") };
        match operation() {
            Ok(value) => value,
            Err(error) => {
                LAST_ERROR.set(classify(&error));
                unsafe { report(out, size, &message(&error)) };
                failed
            }
        }
    })
    .unwrap_or_else(|| {
        LAST_ERROR.set(BCI_ERROR_RUNTIME);
        unsafe { report(out, size, "Unexpected native runtime error") };
        failed
    })
}

// ptr must point to a readable array when non-null and len is nonzero.
// Check alignment and representable sizes even for malformed C arguments.
unsafe fn input<'a, T>(ptr: *const T, len: usize) -> Option<&'a [T]> {
    if len == 0 {
        return Some(&[]);
    }
    if ptr.is_null() || !ptr.is_aligned() || len > isize::MAX as usize / size_of::<T>() {
        return None;
    }
    Some(unsafe { slice::from_raw_parts(ptr, len) })
}

unsafe fn path(raw: *const c_char) -> Option<PathBuf> {
    if raw.is_null() {
        return None;
    }
    let bytes = unsafe { CStr::from_ptr(raw) }.to_bytes();
    (!bytes.is_empty()).then(|| PathBuf::from(OsStr::from_bytes(bytes)))
}

// Adopt both batches without allocation or inspecting a single file name.
// Backends borrow the numbers. A bad name, bad option, or failed load must
// still release every unique descriptor in both arrays exactly once.
struct Detached<'a> {
    speech: &'a [bci_fd_entry_t],
    lm: &'a [bci_fd_entry_t],
}
impl<'a> Detached<'a> {
    unsafe fn new(
        fds: *const bci_fd_entry_t,
        n: usize,
        extra: *const bci_fd_entry_t,
        m: usize,
    ) -> Self {
        Self {
            speech: unsafe { input(fds, n) }.unwrap_or_default(),
            lm: unsafe { input(extra, m) }.unwrap_or_default(),
        }
    }
}
impl Drop for Detached<'_> {
    fn drop(&mut self) {
        let entries = self.speech.iter().chain(self.lm);
        for (i, entry) in entries.clone().enumerate() {
            if entry.fd >= 0 && !entries.clone().take(i).any(|old| old.fd == entry.fd) {
                // SAFETY: Ownership transferred on entry. Never retry close,
                // since the OS can immediately reuse the descriptor number.
                unsafe { libc::close(entry.fd) };
            }
        }
    }
}

unsafe fn source(
    dir: *const c_char,
    entries: &[bci_fd_entry_t],
    count: usize,
) -> Result<PackSource> {
    let directory_path = unsafe { path(dir) };
    if entries.len() != count || directory_path.is_some() != entries.is_empty() {
        return Err(invalid("Supply a directory or a named FD array"));
    }
    let mut input = PackSource {
        directory_path,
        ..PackSource::default()
    };
    for entry in entries {
        let bad = || invalid("Invalid file descriptor or repeated pack file name");
        if entry.fd < 0 || entry.name.is_null() {
            return Err(bad());
        }
        let name = unsafe { CStr::from_ptr(entry.name) }
            .to_str()
            .map_err(|_| bad())?;
        if name.is_empty()
            || name.contains(['/', '\\'])
            || input.file_fds.insert(name.into(), entry.fd).is_some()
        {
            return Err(bad());
        }
    }
    Ok(input)
}

unsafe fn options(
    raw: *const bci_studio_options_t,
) -> Result<(RuntimeConfig, StudioOptions, bool)> {
    let Some(o) = (unsafe { raw.as_ref() }) else {
        return Ok((
            RuntimeConfig {
                backend: BackendKind::Cpu,
                closed_gate_backend: BackendKind::Cpu,
                ..RuntimeConfig::default()
            },
            StudioOptions::default(),
            false,
        ));
    };
    if !(0.0..=1.0).contains(&o.ctc_threshold) {
        return Err(invalid("Studio CTC threshold must be in [0, 1]"));
    }
    let threshold = if o.ctc_threshold == 0.0 {
        0.35
    } else {
        o.ctc_threshold
    };
    let config = RuntimeConfig {
        backend: backend(o.backend)?,
        closed_gate_backend: backend(o.closed_gate_backend)?,
        ctc_threshold: threshold,
        enable_coopmat: o.enable_coopmat != 0,
        pipeline_cache_path: unsafe { path(o.pipeline_cache_path) },
        ..RuntimeConfig::default()
    };
    let beam = o.beam.max(1);
    if !matches!(beam, 1 | 3 | 8 | 16) {
        return Err(invalid("Unsupported Studio beam"));
    }
    let settings = StudioOptions {
        beam,
        max_tokens: if o.max_tokens == 0 { 48 } else { o.max_tokens },
        threshold,
        policy: policy(o.decode_policy)?,
        long_hold: o.long_pause_hold != 0,
        ..StudioOptions::default()
    };
    Ok((config, settings, o.enable_turn_rescore != 0))
}

unsafe fn studio<'a>(handle: *mut StudioHandle) -> Result<&'a StudioHandle> {
    unsafe { handle.as_ref() }.ok_or_else(|| invalid("Missing Studio session"))
}

/// Read this thread's last operation status. Free and close preserve it.
#[no_mangle]
pub extern "C" fn bci_last_error_code() -> bci_error_code_t {
    boundary(BCI_ERROR_RUNTIME, || LAST_ERROR.get())
}

/// # Safety
/// Pass null or a live, unmodified JSON pointer returned by this library once.
#[no_mangle]
pub unsafe extern "C" fn bci_free_string(raw: *mut c_char) {
    boundary((), || {
        if !raw.is_null() {
            drop(unsafe { CString::from_raw(raw) });
        }
    });
}

#[no_mangle]
pub extern "C" fn bci_probe_capabilities_json() -> *mut c_char {
    unsafe {
        guarded(null_mut(), 0, null_mut(), || {
            Ok(runtime::capabilities()?.into_raw())
        })
    }
}

/// # Safety
/// A non-null error buffer must be writable for size bytes.
#[no_mangle]
pub unsafe extern "C" fn bci_cpu_refresh_affinity(error: *mut c_char, size: usize) -> c_int {
    unsafe {
        guarded(error, size, -1, || {
            bci_cpu::refresh_affinity();
            Ok(0)
        })
    }
}

/// # Safety
/// Supply valid NUL-terminated paths and names, readable options and arrays
/// for their stated counts, or null. Detached FDs transfer even on failure.
/// The optional error buffer must be writable for size bytes.
#[no_mangle]
pub unsafe extern "C" fn bci_studio_open(
    dir: *const c_char,
    fds: *const bci_fd_entry_t,
    n: usize,
    lm_dir: *const c_char,
    lm_fds: *const bci_fd_entry_t,
    lm_n: usize,
    settings: *const bci_studio_options_t,
    error: *mut c_char,
    size: usize,
) -> *mut bci_studio_handle_t {
    unsafe {
        guarded(error, size, null_mut(), || {
            let files = Detached::new(fds, n, lm_fds, lm_n);
            let speech = source(dir, files.speech, n)?;
            let (config, options, enabled) = options(settings)?;
            let handle = StudioHandle::open(&speech, config, options)?;
            if enabled {
                handle.set_rescore(Some(&source(lm_dir, files.lm, lm_n)?))?;
            }
            Ok(Box::into_raw(Box::new(handle)))
        })
    }
}

/// # Safety
/// Join all calls including cancellation first. Pass null or a live Studio
/// handle exactly once.
#[no_mangle]
pub unsafe extern "C" fn bci_studio_close(handle: *mut bci_studio_handle_t) {
    boundary((), || {
        if !handle.is_null() {
            drop(unsafe { Box::from_raw(handle) });
        }
    });
}

/// # Safety
/// The handle must be live or null. Pack pointers and the error buffer have
/// the same contract as bci_studio_open, including descriptor ownership.
#[no_mangle]
pub unsafe extern "C" fn bci_studio_set_turn_rescore(
    handle: *mut bci_studio_handle_t,
    dir: *const c_char,
    fds: *const bci_fd_entry_t,
    n: usize,
    enabled: c_int,
    error: *mut c_char,
    size: usize,
) -> c_int {
    unsafe {
        guarded(error, size, -1, || {
            let files = Detached::new(fds, n, ptr::null(), 0);
            let h = studio(handle)?;
            let lm = if enabled != 0 {
                Some(source(dir, files.speech, n)?)
            } else {
                None
            };
            h.set_rescore(lm.as_ref())?;
            Ok(0)
        })
    }
}

/// # Safety
/// The handle must be live or null.
#[no_mangle]
pub unsafe extern "C" fn bci_studio_reset(handle: *mut bci_studio_handle_t, day: i32) -> c_int {
    boundary(-1, || unsafe {
        bci_studio_reset_ex(handle, day, null_mut(), 0)
    })
}

/// # Safety
/// Pass a live handle or null and an optional writable buffer of size bytes.
#[no_mangle]
pub unsafe extern "C" fn bci_studio_reset_ex(
    handle: *mut bci_studio_handle_t,
    day: i32,
    error: *mut c_char,
    size: usize,
) -> c_int {
    unsafe {
        guarded(error, size, -1, || {
            handle
                .as_ref()
                .ok_or_else(|| invalid("Invalid Studio reset"))?
                .reset(day)?;
            Ok(0)
        })
    }
}

/// # Safety
/// Pass a live handle or null, a NUL-terminated path or null and an optional
/// writable buffer of size bytes. The path is copied.
#[no_mangle]
pub unsafe extern "C" fn bci_studio_set_qwen_cache_path(
    handle: *mut bci_studio_handle_t,
    cache: *const c_char,
    error: *mut c_char,
    size: usize,
) -> c_int {
    unsafe {
        guarded(error, size, -1, || {
            studio(handle)?.set_qwen_cache(path(cache));
            Ok(0)
        })
    }
}

/// # Safety
/// Pass a live handle or null and an optional writable buffer of size bytes.
#[no_mangle]
pub unsafe extern "C" fn bci_studio_set_fast_int8(
    handle: *mut bci_studio_handle_t,
    enabled: c_int,
    error: *mut c_char,
    size: usize,
) -> c_int {
    unsafe {
        guarded(error, size, -1, || {
            if handle.is_null() || !matches!(enabled, 0 | 1) {
                return Err(invalid("Invalid Studio fast_int8 setting"));
            }
            studio(handle)?.set_fast_int8(enabled != 0)?;
            Ok(0)
        })
    }
}

/// # Safety
/// Pass a live handle or null and an optional writable buffer of size bytes.
#[no_mangle]
pub unsafe extern "C" fn bci_studio_set_incremental_qwen(
    handle: *mut bci_studio_handle_t,
    enabled: c_int,
    error: *mut c_char,
    size: usize,
) -> c_int {
    unsafe {
        guarded(error, size, -1, || {
            if handle.is_null() {
                return Err(invalid("Invalid Studio incremental Qwen setting"));
            }
            studio(handle)?.set_incremental_qwen(enabled)?;
            Ok(0)
        })
    }
}

/// # Safety
/// Pass a live handle or null and an optional writable buffer of size bytes.
#[no_mangle]
pub unsafe extern "C" fn bci_studio_set_live_qwen_rescore(
    handle: *mut bci_studio_handle_t,
    enabled: c_int,
    lambda: f64,
    hysteresis_delta: f64,
    word_boundary_only: c_int,
    error: *mut c_char,
    size: usize,
) -> c_int {
    unsafe {
        guarded(error, size, -1, || {
            if handle.is_null() {
                return Err(invalid("Invalid Studio live Qwen setting"));
            }
            studio(handle)?.set_live_qwen_rescore(
                enabled,
                lambda,
                hysteresis_delta,
                word_boundary_only,
            )?;
            Ok(0)
        })
    }
}

/// # Safety
/// Keep the handle alive through this call, even on another thread.
#[no_mangle]
pub unsafe extern "C" fn bci_studio_cancel_benchmark(handle: *mut bci_studio_handle_t) -> c_int {
    unsafe {
        guarded(null_mut(), 0, -1, || {
            studio(handle)?.cancel();
            Ok(0)
        })
    }
}

unsafe fn step(
    handle: *mut StudioHandle,
    spikes: *const f32,
    bins: u32,
    channels: u32,
    day: i32,
    start: Option<u32>,
    eof: c_int,
) -> Result<*mut c_char> {
    if handle.is_null() || spikes.is_null() || !(1..=16).contains(&bins) {
        return Err(invalid("Expected one Studio quantum"));
    }
    let h = unsafe { studio(handle) }?;
    if channels != h.channels {
        return Err(invalid("Wrong Studio input width"));
    }
    let samples = unsafe { input(spikes, (bins * channels) as usize) }
        .ok_or_else(|| invalid("Invalid or unaligned buffer"))?;
    Ok(h.step(samples, day, start, eof != 0, usize::MAX)?
        .into_raw())
}

/// # Safety
/// Supply a live handle, bins * channels readable floats and an optional
/// writable buffer of size bytes. The JSON belongs to the caller.
#[no_mangle]
pub unsafe extern "C" fn bci_studio_step_json(
    handle: *mut bci_studio_handle_t,
    spikes: *const f32,
    bins: u32,
    channels: u32,
    day: i32,
    eof: c_int,
    error: *mut c_char,
    size: usize,
) -> *mut c_char {
    unsafe {
        guarded(error, size, null_mut(), || {
            step(handle, spikes, bins, channels, day, None, eof)
        })
    }
}

/// # Safety
/// Same pointer and ownership contract as bci_studio_step_json. Pass the
/// original unmasked recording, including the outgoing day prefix.
#[no_mangle]
pub unsafe extern "C" fn bci_studio_step_mixed_json(
    handle: *mut bci_studio_handle_t,
    spikes: *const f32,
    bins: u32,
    channels: u32,
    day: i32,
    start: u32,
    eof: c_int,
    error: *mut c_char,
    size: usize,
) -> *mut c_char {
    unsafe {
        guarded(error, size, null_mut(), || {
            step(handle, spikes, bins, channels, day, Some(start), eof)
        })
    }
}

/// # Safety
/// Pass a live handle, a NUL-terminated corpus path, optional NUL-terminated
/// modes and an optional writable buffer of size bytes.
#[no_mangle]
pub unsafe extern "C" fn bci_studio_run_benchmark_json(
    handle: *mut bci_studio_handle_t,
    corpus: *const c_char,
    paced: c_int,
    modes: *const c_char,
    error: *mut c_char,
    size: usize,
) -> *mut c_char {
    unsafe {
        guarded(error, size, null_mut(), || {
            let missing = || invalid("Expected a Studio session and validation corpus");
            let h = handle.as_ref().ok_or_else(missing)?;
            let file = path(corpus).ok_or_else(missing)?;
            let csv = if modes.is_null() {
                ""
            } else {
                CStr::from_ptr(modes)
                    .to_str()
                    .map_err(|_| invalid("Invalid replay modes"))?
            };
            Ok(h.benchmark(&file, paced != 0, csv)?.into_raw())
        })
    }
}

/// # Safety
/// Supply readable pack arrays, NUL-terminated paths and names or null.
/// FDs transfer even on failure. The optional error buffer must be writable.
#[no_mangle]
pub unsafe extern "C" fn bci_fettuccine_open(
    dir: *const c_char,
    fds: *const bci_fd_entry_t,
    n: usize,
    kind: u32,
    cache: *const c_char,
    error: *mut c_char,
    size: usize,
) -> *mut bci_fettuccine_handle_t {
    unsafe {
        guarded(error, size, null_mut(), || {
            let files = Detached::new(fds, n, ptr::null(), 0);
            let pack = source(dir, files.speech, n)?;
            let handle = FettuccineHandle::open(&pack, kind, path(cache))?;
            Ok(Box::into_raw(Box::new(handle)))
        })
    }
}

/// # Safety
/// Join all calls first. Pass null or a live FETTUCCINE handle exactly once.
#[no_mangle]
pub unsafe extern "C" fn bci_fettuccine_close(handle: *mut bci_fettuccine_handle_t) {
    boundary((), || {
        if !handle.is_null() {
            drop(unsafe { Box::from_raw(handle) });
        }
    });
}

/// # Safety
/// Pass a live handle and readable float arrays for their given counts.
/// A zero-length array may be null.
#[no_mangle]
pub unsafe extern "C" fn bci_fettuccine_set_pre_adapter(
    handle: *mut bci_fettuccine_handle_t,
    kind: u32,
    weights: *const f32,
    nw: usize,
    bias: *const f32,
    nb: usize,
    gain: *const f32,
    ng: usize,
) -> c_int {
    boundary(-1, || unsafe {
        bci_fettuccine_set_pre_adapter_ex(
            handle,
            kind,
            weights,
            nw,
            bias,
            nb,
            gain,
            ng,
            null_mut(),
            0,
        )
    })
}

/// # Safety
/// Same input contract as bci_fettuccine_set_pre_adapter. The optional
/// error buffer must be writable for size bytes.
#[no_mangle]
pub unsafe extern "C" fn bci_fettuccine_set_pre_adapter_ex(
    handle: *mut bci_fettuccine_handle_t,
    kind: u32,
    weights: *const f32,
    nw: usize,
    bias: *const f32,
    nb: usize,
    gain: *const f32,
    ng: usize,
    error: *mut c_char,
    size: usize,
) -> c_int {
    unsafe {
        guarded(error, size, -1, || {
            let missing = || invalid("Missing FETTUCCINE pre-adapter");
            let h = handle.as_ref().ok_or_else(missing)?;
            let c = h.channels as usize;
            if nw > c * c || nb > c || ng > c {
                return Err(invalid("Oversized FETTUCCINE pre-adapter"));
            }
            h.set_adapter(
                kind,
                input(weights, nw).ok_or_else(missing)?,
                input(bias, nb).ok_or_else(missing)?,
                input(gain, ng).ok_or_else(missing)?,
            )?;
            Ok(0)
        })
    }
}

/// # Safety
/// Supply a live handle, bins * channels readable floats and an optional
/// writable buffer of size bytes. The JSON belongs to the caller.
#[no_mangle]
pub unsafe extern "C" fn bci_fettuccine_decode_json(
    handle: *mut bci_fettuccine_handle_t,
    spikes: *const f32,
    bins: u32,
    channels: u32,
    day: i32,
    tokens: u32,
    beam: u32,
    error: *mut c_char,
    size: usize,
) -> *mut c_char {
    unsafe {
        guarded(error, size, null_mut(), || {
            if handle.is_null() || spikes.is_null() || bins == 0 {
                return Err(invalid("Expected one FETTUCCINE trial"));
            }
            let h = &*handle;
            if channels != h.channels || bins > 1024 * 1024 {
                return Err(invalid("Invalid FETTUCCINE trial dimensions"));
            }
            let samples = input(spikes, bins as usize * channels as usize)
                .ok_or_else(|| invalid("Invalid or unaligned buffer"))?;
            Ok(h.decode(samples, bins, day, tokens, beam)?.into_raw())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncates_before_utf8_boundary_and_preserves_sentinel() {
        let text = "fault 😀�";
        for capacity in 0..=text.len() + 2 {
            let mut buf = [1; 24];
            unsafe { report(buf.as_mut_ptr(), capacity, text) };
            assert!(buf[capacity..].iter().all(|&ch| ch == 1));
            if capacity > 0 {
                let n = (0..capacity)
                    .rev()
                    .find(|&i| text.is_char_boundary(i))
                    .unwrap();
                assert_eq!(buf[n], 0);
                let output = unsafe { CStr::from_ptr(buf.as_ptr()) };
                assert_eq!(output.to_str().unwrap(), &text[..n]);
            }
        }
    }

    #[test]
    fn panic_payload_and_its_destructor_stay_inside_ffi() {
        struct BadDrop;
        impl Drop for BadDrop {
            fn drop(&mut self) {
                panic!("bad panic payload");
            }
        }
        // Crossing this non-unwinding ABI boundary would abort the test.
        unsafe extern "C" fn test_entry(out: *mut c_char, len: usize) -> c_int {
            unsafe { guarded(out, len, -1, || std::panic::panic_any(BadDrop)) }
        }
        let mut buf = [1; 64];
        assert_eq!(unsafe { test_entry(buf.as_mut_ptr(), buf.len()) }, -1);
        assert_eq!(bci_last_error_code(), BCI_ERROR_RUNTIME);
        assert_eq!(
            unsafe { CStr::from_ptr(buf.as_ptr()) },
            c"Unexpected native runtime error"
        );
        assert_eq!(boundary(-1, || panic!("cleanup")), -1);
        assert_eq!(bci_last_error_code(), BCI_ERROR_RUNTIME);
    }

    #[test]
    fn zero_initialized_options_keep_c_defaults() {
        let raw = bci_studio_options_t::default();
        let (cfg, settings, lm) = unsafe { options(&raw) }.unwrap();
        assert_eq!(cfg.backend, BackendKind::Cpu);
        assert_eq!(cfg.closed_gate_backend, BackendKind::Cpu);
        assert_eq!(settings.beam, 1);
        assert_eq!(settings.max_tokens, 48);
        assert_eq!(settings.threshold, 0.35);
        assert_eq!(cfg.ctc_threshold, 0.35);
        assert!(!lm && !settings.long_hold && !cfg.enable_coopmat);
        assert_eq!(settings.policy, bci_core::DecodePolicy::Unconstrained);
    }
}
