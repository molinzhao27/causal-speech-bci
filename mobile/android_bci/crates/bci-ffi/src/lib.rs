//! C ABI with v3 extensions and Android's org.bitexperiments.bci.NativeBridge.
//!
//! C callers must join all users of an opaque handle before closing it.
//! Detached file descriptors transfer on entry, including on failure. Keep
//! mapped pack files immutable for the lifetime of a handle.
#![deny(unsafe_op_in_unsafe_fn)]

pub mod c_api;
mod jni_bridge;
mod runtime;
mod streaming;

pub use bci_types::*;
pub use c_api::*;
pub use streaming::open as open_streaming_session;
