//! Verified model packs, search and validation replay for mobile Speech BCI.
//!
//! Load a directory or borrowed SAF descriptors with [PackReader::new].
//! Transfer detached handles once with [PackReader::from_owned_fds]. A reader
//! can lend the same source to both an idle encoder and a live decoder.
//! Publish changes by replacing pack files. Mapped weights must stay immutable
//! while any model uses them.
//!
//! [StreamingSession::from_pack] supplies day switching on a standard backend.
//! [StreamingSession::with_backends] also accepts native [SirloinExtras] for
//! exact CTC probes and batched preroll. An existing native CTC getter can
//! be attached directly with [StreamingBackend::with_ctc_probe]. Use
//! [replay::qwen_with_token_scores] for a native Qwen token score getter.
//! [StudioController] accepts an owned session or a mutable borrow.
//! [ReplayOptions::validation] opts in to validation-only replay. A default
//! options value rejects inference. Open [ReportWriter] before loading a model
//! to check the destination and preserve the previous report on cancellation.
//!
//! A caller with a native winner getter can run validation with exact probes.
//! The backend factory borrows the input, so ownership stays with the reader.
//!
//! ```no_run
//! use bci_core::*;
//! use std::path::Path;
//!
//! fn validate<T: SirloinBackend + 'static>(
//!     reader: &PackReader,
//!     open: impl FnOnce(&PackSource, &RuntimeConfig) -> Result<T>,
//!     winners: fn(&T) -> &[u8],
//!     config: RuntimeConfig,
//!     threads: u32,
//!     corpus: &Path,
//!     output: &Path,
//! ) -> Result<()> {
//!     let writer = ReportWriter::open(output)?;
//!     let pack = load_sirloin_pack(reader)?;
//!     let model = reader.with_source(|source| open(source, &config))?;
//!     let main = StreamingBackend::with_ctc_probe(model, winners);
//!     let mut session = StreamingSession::with_backends(
//!         main, None, pack.tokenizer, config,
//!     )?.with_day_affines(pack.day_affines)?;
//!     let report = replay::speech(corpus, &ReplayOptions::validation(), &mut session, None)?;
//!     writer.write_with_runtime(report, session.config(), threads)
//! }
//! ```
//!
//! The system boundary is confined to the private mmap module. The parsers,
//! state machines, search, replay and telemetry modules forbid unsafe Rust.
#![deny(unsafe_code)]

pub mod fettuccine_session;
mod json;
#[allow(unsafe_code)]
mod mmap;
pub mod npz;
pub mod olmo2;
pub mod pack_io;
pub mod replay;
pub mod search_policy;
pub mod streaming_session;
pub mod studio_controller;
pub mod telemetry;
pub mod tokenizer;
pub mod turn_rescorer;

pub use bci_types::*;
pub use fettuccine_session::{require_adapter_day, FettuccineSession};
pub use pack_io::{
    load_fettuccine_pack, load_qwen35_pack, load_sirloin_pack, FettuccinePackData, PackReader,
    Qwen35PackData, SirloinPackData, WeightBytes,
};
pub use replay::{Qwen35Extras, ReplayOptions, ReplayTimings, ReportWriter, TimingSeries};
pub use search_policy::{word_edits, SearchPolicy, WhisperSearch};
pub use streaming_session::{
    CausalStreamingEngine, SirloinExtras, StreamingBackend, StreamingSession,
};
pub use studio_controller::{
    playback_slices, ConversationGate, ConversationPrediction, ConversationWindow, Endpoint,
    Observation, StudioController, StudioOptions,
};
pub use tokenizer::{
    candidate_words, join_words, normalized_words, split_words, truecase_for_lm,
    ByteLevelTokenizer, Qwen35Sequence, Qwen35Tokenizer, WhisperTokenizer,
};
pub use turn_rescorer::{
    make_incremental_session, LiveIncrementalRescorer, LiveRescoreDecision, QwenTelemetry,
    RevisionInput, SilenceBackground, TurnRescoreOutput, TurnRescorer,
};

fn invalid(message: impl Into<String>) -> BciError {
    BciError::InvalidArgument(message.into())
}

fn pack_error(message: impl Into<String>) -> BciError {
    BciError::PackValidation(message.into())
}

fn require(ok: bool, message: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(pack_error(message))
    }
}

pub fn sha256(data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(data))
}

pub fn validate_spikes(spikes: &[f32]) -> Result<()> {
    if spikes.iter().any(|x| !x.is_finite() || x.abs() >= 65504.0) {
        return Err(invalid("spikes must be finite with magnitude below 65504"));
    }
    Ok(())
}
