//! CPU inference for SIRLOIN, FETTUCCINE and Qwen3.5 validation packs.
//!
//! Each constructor accepts a directory or a set of file descriptors.
//! Directory weights may be mapped and must stay immutable while in use.
//! Use descriptors for removable storage. Their weights are read into RAM.
//! Setting [PackSource::owns_fds] transfers ownership on entry, including
//! on validation failure. Supply those descriptors only once. Borrowed
//! descriptors remain open and keep their file positions.
//!
//! Backends can move between inference threads. They share up to four CPU
//! workers. Call [refresh_affinity] from the foreground on Android resume.

#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(target_vendor = "apple")]
mod apple;
mod arm;
mod fettuccine;
mod kernels;
mod kv;
mod npz;
mod pack;
mod pool;
mod qwen35;
mod sirloin;
mod tokenizer;
mod whisper;

pub use arm::probe_cpu_capabilities;
pub use bci_types::*;
pub use fettuccine::CpuFettuccineBackend;
pub use pool::{configure_threads, refresh_affinity};
pub use qwen35::CpuQwen35Backend;
pub use sirloin::CpuSirloinBackend;

/// Model-free diagnostics for the worker pool and active vector kernels.
/// Return dot(x, k*x) for k=1..4. The 37 dyadic samples include a scalar tail.
pub fn probe_cpu_reductions() -> [f32; 4] {
    let x: [f32; 37] = std::array::from_fn(|i| (i as f32 - 18.) * 0.25);
    let mut dots = [0.; 4];
    pool::chunks(&mut dots, 1, |first, rows| {
        for (i, dot) in rows.iter_mut().enumerate() {
            let mut y = [0.; 37];
            kernels::axpy((first + i + 1) as f32, &x, &mut y);
            *dot = kernels::dot(&x, &y);
        }
    });
    dots
}

/// Validate the live pack and allocate its stream state. Bind the recording
/// day with [SirloinBackend::reset] before submitting the first quantum.
pub fn open_sirloin(
    source: &PackSource,
    config: &RuntimeConfig,
) -> Result<Box<dyn SirloinBackend>> {
    Ok(Box::new(CpuSirloinBackend::new(source, config)?))
}

/// Load an offline Whisper model, including any folded recalibration layers.
pub fn open_fettuccine(
    source: &PackSource,
    config: &RuntimeConfig,
) -> Result<Box<dyn FettuccineBackend>> {
    Ok(Box::new(CpuFettuccineBackend::new(source, config)?))
}

/// Map a linear Qwen3.5 pack or stream a legacy Apple SIMD pack into a
/// single linear weight buffer.
pub fn open_qwen35(source: &PackSource, config: &RuntimeConfig) -> Result<Box<dyn Qwen35Backend>> {
    Ok(Box::new(CpuQwen35Backend::new(source, config)?))
}

fn invalid(message: impl Into<String>) -> BciError {
    BciError::InvalidArgument(message.into())
}

fn bad_pack(message: impl Into<String>) -> BciError {
    BciError::PackValidation(message.into())
}

fn ensure_pack(valid: bool, message: &str) -> Result<()> {
    if valid {
        Ok(())
    } else {
        Err(bad_pack(message))
    }
}
