//! NativeBridge.kt, org.bitexperiments.bci. JNI IDs address a typed registry,
//! never a Java-supplied raw pointer. The registry lock is released before
//! model I/O, inference or destruction. Each invocation retains its own Arc.

use crate::c_api::{classify, contained, message, BCI_ERROR_DEVICE_LOST};
use crate::runtime::{backend, capabilities, policy, FettuccineHandle, StudioHandle};
use bci_core::{BciError, PackSource, RuntimeConfig, StudioOptions};
use jni::{
    errors::Error as JniError,
    objects::{JByteBuffer, JFloatArray, JIntArray, JObject, JObjectArray, JString},
    strings::JavaStr,
    sys::{jboolean, jbyteArray, jdouble, jfloat, jint, jlong, jstring, JNI_TRUE},
    JNIEnv,
};
use std::{
    collections::{HashMap, HashSet},
    ffi::CString,
    path::PathBuf,
    ptr, slice,
    sync::{Arc, LazyLock, Mutex},
};

enum Failure {
    Argument(&'static str, &'static str),
    Native(Option<&'static str>, BciError),
    Java(JniError),
}
use Failure::Argument;
type Result<T> = std::result::Result<T, Failure>;

impl From<JniError> for Failure {
    fn from(error: JniError) -> Self {
        Self::Java(error)
    }
}
impl From<BciError> for Failure {
    fn from(error: BciError) -> Self {
        Self::Native(None, error)
    }
}

fn describe(operation: &str, failure: Failure) -> String {
    match failure {
        Argument(op, details) => format!("{op}: {details}"),
        Failure::Java(e) => format!("{operation}: {e}"),
        Failure::Native(op, error) => {
            let detail = message(&error);
            let tag = if classify(&error) == BCI_ERROR_DEVICE_LOST {
                "[BCI_ERROR_DEVICE_LOST] "
            } else if matches!(error, BciError::LanguageModel(_)) {
                "[LM_ERROR] "
            } else if matches!(
                detail
                    .split(' ')
                    .next()
                    .unwrap_or_default()
                    .trim_matches(['[', ']']),
                "VK_ERROR_DEVICE_LOST"
                    | "DEVICE_LOST"
                    | "BCI_ERROR_DEVICE_LOST"
                    | "RESCORE"
                    | "LM_ERROR"
            ) {
                // Provider-controlled text cannot masquerade as a leading
                // Kotlin failure tag. Only typed errors set those tags.
                "Native operation failed. "
            } else {
                ""
            };
            format!("{}: {tag}{detail}", op.unwrap_or(operation))
        }
    }
}

// Treat the existing JVM exception as authoritative, including on unwind.
// The jni crate handles modified UTF-8 encoding for ThrowNew.
fn invoke<T: Default>(
    mut env: JNIEnv<'_>,
    operation: &'static str,
    call: impl FnOnce(&mut JNIEnv<'_>) -> Result<T>,
) -> T {
    let result = contained(|| call(&mut env));
    if let Some(Ok(value)) = result {
        return value;
    }
    contained(|| {
        if matches!(env.exception_check(), Ok(false)) {
            let details = match result {
                Some(Err(e)) => describe(operation, e),
                _ => format!("{operation}: Unexpected native runtime error"),
            };
            let _ = env.throw_new("org/bitexperiments/bci/NativeFailure", details);
        }
    });
    T::default()
}

enum Session {
    Studio(Arc<StudioHandle>),
    Offline(Arc<FettuccineHandle>),
}

#[derive(Default)]
struct Sessions {
    last: jlong,
    handles: HashMap<jlong, Session>,
}
static SESSIONS: LazyLock<Mutex<Sessions>> = LazyLock::new(Mutex::default);
const CLOSED: Failure = Argument("handle", "Session is closed");

fn sessions() -> std::sync::MutexGuard<'static, Sessions> {
    SESSIONS.lock().unwrap_or_else(|e| e.into_inner())
}
fn register(session: Session) -> Result<jlong> {
    let mut table = sessions();
    let id = table
        .last
        .checked_add(1)
        .ok_or(Argument("handle", "Session ID overflow"))?;
    table.last = id;
    table.handles.insert(id, session);
    Ok(id)
}
fn studio(id: jlong) -> Result<Arc<StudioHandle>> {
    match sessions().handles.get(&id) {
        Some(Session::Studio(s)) => Ok(Arc::clone(s)),
        _ => Err(CLOSED),
    }
}
fn offline(id: jlong) -> Result<Arc<FettuccineHandle>> {
    match sessions().handles.get(&id) {
        Some(Session::Offline(s)) => Ok(Arc::clone(s)),
        _ => Err(CLOSED),
    }
}
fn close(id: jlong, studio: bool) -> Result<()> {
    if id == 0 {
        return Ok(());
    }
    let mut table = sessions();
    if !matches!(
        (studio, table.handles.get(&id)),
        (true, Some(Session::Studio(_))) | (false, Some(Session::Offline(_)))
    ) {
        return Err(CLOSED);
    }
    let handle = table.handles.remove(&id);
    drop(table);
    drop(handle);
    Ok(())
}

fn json(env: &JNIEnv<'_>, value: CString, op: &'static str) -> Result<jbyteArray> {
    if value.as_bytes().len() > jint::MAX as usize {
        return Err(Argument(op, "JSON report exceeds JVM size limit"));
    }
    Ok(env.byte_array_from_slice(value.as_bytes())?.into_raw())
}

fn path(env: &JNIEnv<'_>, value: &JString<'_>) -> Result<Option<PathBuf>> {
    if value.is_null() {
        return Ok(None);
    }
    // Decode modified UTF-8 (including surrogate pairs) before POSIX I/O.
    let text = String::from(JavaStr::from_env(env, value)?);
    if !text.starts_with('/') || text.contains('\0') {
        return Err(Argument("path", "Expected an absolute POSIX path"));
    }
    Ok(Some(PathBuf::from(text)))
}

const BAD_SOURCE: Failure = Argument(
    "pack",
    "Provide a directory or matching descriptor and name arrays",
);
const BAD_FD: Failure = Argument("pack", "Invalid detached descriptor or file name");
const BAD_NAME: Failure = Argument("pack", "Invalid or duplicate SAF file name");

// Capture BOTH batches with GetIntArrayRegion before validating either,
// opening any files, resolving handles or converting any Java strings.
// Even an ignored/oversized array contains transferred descriptors.
#[derive(Default)]
struct Detached {
    numbers: Vec<jint>,
    split: usize,
}
impl Drop for Detached {
    fn drop(&mut self) {
        self.numbers.sort_unstable();
        self.numbers.dedup();
        for &fd in &self.numbers {
            if fd >= 0 {
                // SAFETY: Kotlin detached the original descriptors and both
                // native backends only borrowed them. Never retry close.
                unsafe { libc::close(fd) };
            }
        }
    }
}

impl Detached {
    const LIMIT: usize = 32;

    fn capture(
        env: &mut JNIEnv<'_>,
        first: &JIntArray<'_>,
        lm: Option<&JIntArray<'_>>,
    ) -> Result<Self> {
        let mut fds = Self::default();
        let mut oversized = false;
        let mut pending = None;
        let mut extra = HashSet::new();
        for (index, array) in [Some(first), lm].into_iter().enumerate() {
            if index == 1 {
                fds.split = fds.numbers.len();
            }
            let Some(array) = array.filter(|a| !a.is_null()) else {
                continue;
            };
            let count = env.get_array_length(array)? as usize;
            oversized |= count > Self::LIMIT;
            for start in (0..count).step_by(Self::LIMIT) {
                let mut buf = [-1; Self::LIMIT];
                let slice = &mut buf[..(count - start).min(Self::LIMIT)];
                // Exact, in-bounds regions require no JVM allocation. If
                // the VM raises an exception, preserve the first one and
                // recover the detached numbers before throwing it again.
                if let Err(error) = env.get_int_array_region(array, start as jint, slice) {
                    let exception = env.exception_occurred()?;
                    env.exception_clear()?;
                    if pending.is_none() {
                        pending = Some((error, exception));
                    } else {
                        env.delete_local_ref(exception)?;
                    }
                    for (i, slot) in slice.iter_mut().enumerate() {
                        let at = (start + i) as jint;
                        if env
                            .get_int_array_region(array, at, slice::from_mut(slot))
                            .is_err()
                        {
                            env.exception_clear()?;
                        }
                    }
                }
                if count <= Self::LIMIT {
                    fds.numbers.extend_from_slice(slice);
                } else {
                    // Do not allocate a second, potentially enormous Java
                    // array. Retain only unique open descriptors for Drop.
                    for &fd in slice.iter() {
                        if fd < 0 || extra.contains(&fd) {
                            continue;
                        }
                        // SAFETY: F_GETFD takes no pointer or third argument.
                        if unsafe { libc::fcntl(fd, libc::F_GETFD) } >= 0
                            || std::io::Error::last_os_error().raw_os_error() != Some(libc::EBADF)
                        {
                            extra.insert(fd);
                            fds.numbers.push(fd);
                        }
                    }
                }
            }
        }
        if let Some((error, exception)) = pending {
            if !exception.is_null() {
                env.throw(exception)?;
            }
            return Err(error.into());
        }
        if oversized {
            return Err(BAD_SOURCE);
        }
        Ok(fds)
    }

    fn bind(
        &self,
        env: &mut JNIEnv<'_>,
        dir: &JString<'_>,
        names: &JObjectArray<'_>,
        lm: bool,
        required: bool,
    ) -> Result<PackSource> {
        let (prior, fds) = if lm {
            self.numbers.split_at(self.split)
        } else {
            (&[][..], &self.numbers[..self.split])
        };
        let n = if names.is_null() {
            0
        } else {
            env.get_array_length(names)? as usize
        };
        if n != fds.len() || (!dir.is_null() && n > 0) || (required && dir.is_null() && n == 0) {
            return Err(BAD_SOURCE);
        }
        let mut source = PackSource::default();
        for (i, &fd) in fds.iter().enumerate() {
            if fd < 0 || prior.contains(&fd) || fds[..i].contains(&fd) {
                return Err(BAD_FD);
            }
            let object = env.get_object_array_element(names, i as jint)?;
            let name = env.auto_local(JString::from(object));
            if name.is_null() {
                return Err(BAD_FD);
            }
            let encoded = JavaStr::from_env(env, &name)?;
            if encoded.to_bytes().len() >= 128 {
                return Err(BAD_FD);
            }
            let key = String::from(encoded);
            if key.is_empty()
                || key.starts_with('.')
                || key.contains(['/', '\\', '\0'])
                || source.file_fds.insert(key, fd).is_some()
            {
                return Err(BAD_NAME);
            }
        }
        source.directory_path = path(env, dir)?;
        Ok(source)
    }
}

fn floats(env: &JNIEnv<'_>, array: &JFloatArray<'_>, len: usize) -> Result<Vec<f32>> {
    let mut data = Vec::new();
    if len != 0 {
        data.try_reserve_exact(len)
            .map_err(|_| Argument("buffer", "Insufficient memory for floats"))?;
        data.resize(len, 0.);
        env.get_float_array_region(array, 0, &mut data)?;
    }
    Ok(data)
}
fn float_count(env: &JNIEnv<'_>, array: &JFloatArray<'_>) -> Result<usize> {
    Ok(if array.is_null() {
        0
    } else {
        env.get_array_length(array)? as usize
    })
}

#[no_mangle]
pub extern "system" fn Java_org_bitexperiments_bci_NativeBridge_buildType(
    env: JNIEnv<'_>,
    _this: JObject<'_>,
) -> jstring {
    invoke(env, "buildType", |env| {
        let profile = if cfg!(debug_assertions) {
            "Debug"
        } else {
            "Release"
        };
        Ok(env.new_string(profile)?.into_raw())
    })
}

#[no_mangle]
pub extern "system" fn Java_org_bitexperiments_bci_NativeBridge_probeCapabilitiesJson(
    env: JNIEnv<'_>,
    _this: JObject<'_>,
) -> jbyteArray {
    invoke(env, "probe", |env| json(env, capabilities()?, "probe"))
}

#[no_mangle]
pub extern "system" fn Java_org_bitexperiments_bci_NativeBridge_studioOpen(
    env: JNIEnv<'_>,
    _this: JObject<'_>,
    dir: JString<'_>,
    fds: JIntArray<'_>,
    names: JObjectArray<'_>,
    q_dir: JString<'_>,
    q_fds: JIntArray<'_>,
    q_names: JObjectArray<'_>,
    live: jint,
    closed: jint,
    beam: jint,
    strategy: jint,
    long_hold: jboolean,
    rescore: jboolean,
    threshold: jfloat,
    coopmat: jboolean,
    cache: JString<'_>,
    q_cache: JString<'_>,
) -> jlong {
    invoke(env, "studioOpen", |env| {
        let files = Detached::capture(env, &fds, Some(&q_fds))?;
        let speech = files.bind(env, &dir, &names, false, true)?;
        let lm = files.bind(env, &q_dir, &q_names, true, rescore != 0)?;
        if !matches!(live, 0 | 1)
            || !matches!(closed, 0 | 1)
            || !matches!(beam, 1 | 3 | 8)
            || !(0..=2).contains(&strategy)
            || cache.is_null()
            || q_cache.is_null()
            || !(threshold > 0. && threshold <= 1.)
        {
            return Err(Argument("studioOpen", "Invalid Studio options"));
        }
        let config = RuntimeConfig {
            backend: backend(live as u32)?,
            closed_gate_backend: backend(closed as u32)?,
            ctc_threshold: threshold,
            enable_coopmat: coopmat != 0,
            pipeline_cache_path: path(env, &cache)?,
            ..RuntimeConfig::default()
        };
        let options = StudioOptions {
            beam: beam as u32,
            policy: policy(strategy as u32)?,
            threshold,
            long_hold: long_hold != 0,
            ..StudioOptions::default()
        };
        let qwen_cache = path(env, &q_cache)?;
        let handle = StudioHandle::open(&speech, config, options)?;
        handle.set_qwen_cache(qwen_cache);
        if rescore != 0 {
            handle
                .set_rescore(Some(&lm))
                .map_err(|e| Failure::Native(Some("studioSetTurnRescore"), e))?;
        }
        register(Session::Studio(Arc::new(handle)))
    })
}

#[no_mangle]
pub extern "system" fn Java_org_bitexperiments_bci_NativeBridge_studioClose(
    env: JNIEnv<'_>,
    _this: JObject<'_>,
    id: jlong,
) {
    invoke(env, "studioClose", |_| close(id, true))
}

#[no_mangle]
pub extern "system" fn Java_org_bitexperiments_bci_NativeBridge_studioSetTurnRescore(
    env: JNIEnv<'_>,
    _this: JObject<'_>,
    id: jlong,
    dir: JString<'_>,
    fds: JIntArray<'_>,
    names: JObjectArray<'_>,
    enabled: jboolean,
) {
    invoke(env, "studioSetTurnRescore", |env| {
        let files = Detached::capture(env, &fds, None)?;
        let handle = studio(id)?;
        // Real pack sources are absolute POSIX paths or descriptor/name
        // pairs. Reserve a versioned non-path only for descriptor-free
        // updates of the loaded model, preserving all JNI signatures.
        if enabled == JNI_TRUE && !dir.is_null() && fds.is_null() && names.is_null() {
            let source = String::from(JavaStr::from_env(env, &dir)?);
            if let Some(options) = source.strip_prefix("bci+qwen:v1:") {
                handle.set_qwen_options(options)?;
                return Ok(());
            }
        }
        let pack = files.bind(env, &dir, &names, false, enabled != 0)?;
        handle.set_rescore((enabled != 0).then_some(&pack))?;
        Ok(())
    })
}

#[no_mangle]
pub extern "system" fn Java_org_bitexperiments_bci_NativeBridge_studioSetIncrementalQwen(
    env: JNIEnv<'_>,
    _this: JObject<'_>,
    id: jlong,
    enabled: jboolean,
) {
    invoke(env, "studioSetIncrementalQwen", |_| {
        studio(id)?.set_incremental_qwen(i32::from(enabled))?;
        Ok(())
    })
}

#[no_mangle]
pub extern "system" fn Java_org_bitexperiments_bci_NativeBridge_studioSetLiveQwenRescore(
    env: JNIEnv<'_>,
    _this: JObject<'_>,
    id: jlong,
    enabled: jboolean,
    lambda: jdouble,
    hysteresis: jdouble,
    word_boundary_only: jboolean,
) {
    invoke(env, "studioSetLiveQwenRescore", |_| {
        studio(id)?.set_live_qwen_rescore(
            i32::from(enabled),
            lambda,
            hysteresis,
            i32::from(word_boundary_only),
        )?;
        Ok(())
    })
}

#[no_mangle]
pub extern "system" fn Java_org_bitexperiments_bci_NativeBridge_studioSetLiveQwenRescoreWithMargin(
    env: JNIEnv<'_>,
    _this: JObject<'_>,
    id: jlong,
    enabled: jboolean,
    lambda: jdouble,
    hysteresis: jdouble,
    word_boundary_only: jboolean,
    margin_threshold: jdouble,
) {
    invoke(env, "studioSetLiveQwenRescoreWithMargin", |_| {
        studio(id)?.set_live_qwen_with_margin(
            i32::from(enabled),
            lambda,
            hysteresis,
            i32::from(word_boundary_only),
            margin_threshold,
        )?;
        Ok(())
    })
}

#[no_mangle]
pub extern "system" fn Java_org_bitexperiments_bci_NativeBridge_studioReset(
    env: JNIEnv<'_>,
    _this: JObject<'_>,
    id: jlong,
    day: jint,
) {
    invoke(env, "studioReset", |_| {
        studio(id)?.reset(day)?;
        Ok(())
    })
}

#[no_mangle]
pub extern "system" fn Java_org_bitexperiments_bci_NativeBridge_studioMixedDaySupported(
    env: JNIEnv<'_>,
    _this: JObject<'_>,
) -> jboolean {
    invoke(env, "studioMixedDaySupported", |_| Ok(JNI_TRUE))
}

#[no_mangle]
pub extern "system" fn Java_org_bitexperiments_bci_NativeBridge_studioStepJson(
    env: JNIEnv<'_>,
    _this: JObject<'_>,
    id: jlong,
    spikes: JByteBuffer<'_>,
    bins: jint,
    channels: jint,
    day: jint,
    day_start: jint,
    eof: jboolean,
    output: JByteBuffer<'_>,
) -> jint {
    const OP: &str = "studioStepJson";
    invoke(env, OP, |env| {
        let handle = studio(id)?;
        if day_start < 0 || day_start >= bins {
            return Err(Argument(OP, "Invalid or unsupported recording day offset"));
        }
        let invalid = Argument(OP, "Expected direct spike and output buffers");
        if !(1..=16).contains(&bins)
            || !matches!(channels, 128 | 256 | 512)
            || spikes.is_null()
            || output.is_null()
        {
            return Err(invalid);
        }
        let count = (bins * channels) as usize;
        let capacity = env.get_direct_buffer_capacity(&output).unwrap_or(0);
        if capacity == 0
            || env.get_direct_buffer_capacity(&spikes).unwrap_or(0) < count * size_of::<f32>()
            || env.call_method(&output, "isReadOnly", "()Z", &[])?.z()?
        {
            return Err(invalid);
        }
        if channels as u32 != handle.channels {
            return Err(Argument(OP, "Wrong Studio input width"));
        }
        let data = env.get_direct_buffer_address(&spikes)?.cast::<f32>();
        let dst = env.get_direct_buffer_address(&output)?;
        if !data.is_aligned() {
            return Err(Argument(OP, "Invalid or unaligned buffer"));
        }
        // SAFETY: Both direct buffers are held by this JNI invocation and
        // exclusively owned by the serial session. Read only the declared
        // aligned prefix. The input borrow ends before writing the result.
        let samples = unsafe { slice::from_raw_parts(data, count) };
        let prediction = handle.step(
            samples,
            day,
            Some(day_start as u32),
            eof != 0,
            capacity.min(jint::MAX as usize),
        )?;
        let bytes = prediction.as_bytes();
        // SAFETY: dst is writable and large enough. The JSON is a separate
        // native allocation. Kotlin consumes exactly the returned length.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
        Ok(bytes.len() as jint)
    })
}

#[no_mangle]
pub extern "system" fn Java_org_bitexperiments_bci_NativeBridge_studioRunBenchmarkJson(
    env: JNIEnv<'_>,
    _this: JObject<'_>,
    id: jlong,
    corpus: JString<'_>,
    paced: jboolean,
    modes: JString<'_>,
) -> jbyteArray {
    invoke(env, "benchmark", |env| {
        let handle = studio(id)?;
        let missing = Argument("benchmark", "Missing validation file or modes");
        let Some(file) = path(env, &corpus)? else {
            return Err(missing);
        };
        if modes.is_null() {
            return Err(missing);
        }
        let csv = String::from(JavaStr::from_env(env, &modes)?);
        let report = handle.benchmark(&file, paced != 0, &csv)?;
        json(env, report, "benchmark")
    })
}

#[no_mangle]
pub extern "system" fn Java_org_bitexperiments_bci_NativeBridge_fettuccineOpen(
    env: JNIEnv<'_>,
    _this: JObject<'_>,
    dir: JString<'_>,
    fds: JIntArray<'_>,
    names: JObjectArray<'_>,
    kind: jint,
    cache: JString<'_>,
) -> jlong {
    invoke(env, "fettuccineOpen", |env| {
        let files = Detached::capture(env, &fds, None)?;
        let pack = files.bind(env, &dir, &names, false, true)?;
        if !matches!(kind, 0 | 1) || cache.is_null() {
            return Err(Argument("fettuccineOpen", "Invalid offline options"));
        }
        let handle = FettuccineHandle::open(&pack, kind as u32, path(env, &cache)?)?;
        register(Session::Offline(Arc::new(handle)))
    })
}

#[no_mangle]
pub extern "system" fn Java_org_bitexperiments_bci_NativeBridge_fettuccineClose(
    env: JNIEnv<'_>,
    _this: JObject<'_>,
    id: jlong,
) {
    invoke(env, "fettuccineClose", |_| close(id, false))
}

#[no_mangle]
pub extern "system" fn Java_org_bitexperiments_bci_NativeBridge_fettuccineSetPreAdapter(
    env: JNIEnv<'_>,
    _this: JObject<'_>,
    id: jlong,
    kind: jint,
    weights: JFloatArray<'_>,
    bias: JFloatArray<'_>,
    gain: JFloatArray<'_>,
) {
    const OP: &str = "fettuccineSetPreAdapter";
    invoke(env, OP, |env| {
        let handle = offline(id)?;
        let c = handle.channels as usize;
        let (nw, nb, ng) = (
            float_count(env, &weights)?,
            float_count(env, &bias)?,
            float_count(env, &gain)?,
        );
        if !(0..=2).contains(&kind)
            || (kind == 0 && (nw != 0 || nb != 0 || ng != 0))
            || (kind != 0 && nw == 0)
            || nw > c * c
            || nb > c
            || ng > c
        {
            return Err(Argument(OP, "Invalid recalibration tensors"));
        }
        handle.set_adapter(
            kind as u32,
            &floats(env, &weights, nw)?,
            &floats(env, &bias, nb)?,
            &floats(env, &gain, ng)?,
        )?;
        Ok(())
    })
}

#[no_mangle]
pub extern "system" fn Java_org_bitexperiments_bci_NativeBridge_fettuccineDecodeJson(
    env: JNIEnv<'_>,
    _this: JObject<'_>,
    id: jlong,
    spikes: JFloatArray<'_>,
    bins: jint,
    channels: jint,
    day: jint,
    max_tokens: jint,
    beam: jint,
) -> jbyteArray {
    const OP: &str = "fettuccineDecodeJson";
    invoke(env, OP, |env| {
        let handle = offline(id)?;
        let len = float_count(env, &spikes)?;
        if !matches!(channels, 128 | 256 | 512)
            || !(1..=1024 * 1024).contains(&bins)
            || channels as u32 != handle.channels
            || bins as usize * channels as usize != len
            || !(1..=96).contains(&max_tokens)
            || !matches!(beam, 1 | 3 | 8)
        {
            return Err(Argument(OP, "Invalid input shape or search parameters"));
        }
        let samples = floats(env, &spikes, len)?;
        let out = handle.decode(&samples, bins as u32, day, max_tokens as u32, beam as u32)?;
        json(env, out, OP)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_typed_failures_have_kotlin_tags() {
        let device = BciError::DeviceLost("queue submission".into());
        assert_eq!(
            describe(
                "studioOpen",
                Failure::Native(Some("studioSetTurnRescore"), device)
            ),
            "studioSetTurnRescore: [BCI_ERROR_DEVICE_LOST] queue submission"
        );
        let lm = BciError::LanguageModel("bad model".into());
        assert_eq!(
            describe("benchmark", lm.into()),
            "benchmark: [LM_ERROR] bad model"
        );
        for text in [
            "[LM_ERROR] file",
            "VK_ERROR_DEVICE_LOST input",
            "[DEVICE_LOST]",
        ] {
            let pack = BciError::PackValidation(text.into());
            let description = describe("studioOpen", pack.into());
            assert!(description.starts_with("studioOpen: Native operation failed. "));
            assert!(description.ends_with(text));
        }
    }
}
