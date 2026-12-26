//! Vulkan 1.3 inference on the shared, audited compute shaders.
//! All Vulkan calls are dynamically dispatched. Each engine owns one serial
//! compute queue, its command resources, and a model-specific pipeline cache.
//!
//! Open a validation pack from a directory or positional file descriptors.
//! When `PackSource::owns_fds` is set, the open call consumes the descriptors,
//! including on failure. Do not reuse or close those raw descriptor numbers.
//! Borrowed descriptors retain their offsets and remain owned by the caller.
//!
//! Set `BCI_VULKAN_VALIDATION=1` or call [enable_validation] before opening
//! engines to require the Khronos layer and synchronization validation.
//! Recreate the engine after [BciError::DeviceLost].
#![deny(unsafe_op_in_unsafe_fn)]

pub use bci_types::*;

#[macro_use]
mod context;
mod attention;
mod fettuccine;
mod npz;
mod pack;
mod qwen35;
mod search;
mod sirloin;
mod teacher;
mod tokenizer;
mod unet;
mod weights;
mod whisper;
pub use context::{enable_validation, validation_counts};
pub use fettuccine::VulkanFettuccineBackend;
pub use qwen35::VulkanQwen35Backend;
pub use sirloin::VulkanSirloinBackend;

fn invalid(message: impl Into<String>) -> BciError {
    BciError::InvalidArgument(message.into())
}
fn backend(message: impl Into<String>) -> BciError {
    BciError::Backend(message.into())
}
fn pack_error(message: impl Into<String>) -> BciError {
    BciError::PackValidation(message.into())
}

/// Probe the selected compute queue and run the FP16 conversion test.
/// Cooperative matrices are opt-in and reported on the opened engine.
pub fn probe_vulkan_capabilities() -> Result<BackendCapabilities> {
    Ok(context::VkContext::new(&RuntimeConfig::default(), "probe")?.caps())
}

/// Run the startup probes with the same lane and matrix settings as replay.
pub fn probe_vulkan_capabilities_with_config(
    config: &RuntimeConfig,
) -> Result<BackendCapabilities> {
    Ok(context::VkContext::new(config, "probe")?.caps())
}

/// Open a Qwen3.5 Base scorer using a shared trie.
pub fn open_qwen35(source: &PackSource, config: &RuntimeConfig) -> Result<Box<dyn Qwen35Backend>> {
    Ok(Box::new(VulkanQwen35Backend::open(source, config)?))
}

/// Open an offline Whisper decoder. The pack's adapter day, when present,
/// applies to forced probes and decoded trials even after hot-swapping weights.
pub fn open_fettuccine(
    source: &PackSource,
    config: &RuntimeConfig,
) -> Result<Box<dyn FettuccineBackend>> {
    Ok(Box::new(VulkanFettuccineBackend::open(source, config)?))
}

/// Open a causal decoder. Call [SirloinBackend::reset] before the first
/// arrival and [SirloinBackend::finish_gate_encode] before decoding
/// gate-only arrivals. The first gate-only call can batch up to 144
/// preroll bins. Subsequent calls accept up to 16 bins. A partial
/// quantum terminates the current stream.
pub fn open_sirloin(
    source: &PackSource,
    config: &RuntimeConfig,
) -> Result<Box<dyn SirloinBackend>> {
    Ok(Box::new(VulkanSirloinBackend::open(source, config)?))
}

#[cfg(test)]
#[path = "../tests/support/mod.rs"]
mod support;

#[cfg(test)]
fn test_modes() -> [RuntimeConfig; 3] {
    std::array::from_fn(|i| RuntimeConfig {
        force_virtual_subgroup16: i == 1,
        force_split_lane: i == 2,
        ..Default::default()
    })
}
