//! Stream a T15 Studio library without copying the complete recording.
#![forbid(unsafe_code)]
use super::{
    backend_name, beam,
    corpus::{relative_input, MIB},
    default_turn_config, read_corpus, report, score_json, ReplayOptions, ReplayTimings,
};
use crate::json::{array, field, optional};
use crate::studio_controller::RescoreContext;
use crate::telemetry::{monotonic_ms, Pacer};
use crate::tokenizer::{join_words, normalized_words};
use crate::{
    invalid, pack_error, playback_slices, require, BciError, Endpoint, Qwen35Backend, Result,
    StreamingSession, StudioController, StudioOptions, TurnRescorer,
};
use half::f16;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

const CHANNELS: usize = 512;
const FRAME_BYTES: usize = 2 * CHANNELS;

struct Clip {
    id: String,
    kind: String,
    cue: String,
    day: i32,
    offset: usize,
    bins: usize,
    playable: usize,
    source_trial: u32,
    continuous: bool,
    slices: Vec<(usize, usize)>,
    words: Vec<(usize, usize)>,
}
impl Clip {
    fn parse(clip: &Value, expected_offset: usize, available: usize) -> Result<Self> {
        let id = field::<String>(clip, "id")?;
        let kind = field::<String>(clip, "kind")?;
        let day = field::<i32>(clip, "day")?;
        let offset = field::<u32>(clip, "offset_bins")? as usize;
        let bins = field::<u32>(clip, "bins")? as usize;
        let isolated = day == -1;
        require(
            !id.is_empty()
                && matches!(kind.as_str(), "speech" | "listening" | "silence")
                && offset == expected_offset
                && bins > 0
                && offset <= available
                && bins <= available - offset
                && (-1..=44).contains(&day)
                && (isolated || kind != "listening")
                && (!isolated || clip["date"] == "2024.04.07")
                && clip["normalization"]
                    == if isolated {
                        "past_block12"
                    } else {
                        "released_t15"
                    },
            "invalid Studio clip",
        )?;
        let segments = array(clip, "segments")?;
        let first = segments
            .first()
            .ok_or_else(|| invalid("missing Studio segments"))?;
        let source_trial = field::<u32>(first, "trial")?;
        let mut sizes = Vec::with_capacity(segments.len());
        for segment in segments {
            field::<u32>(segment, "trial")?;
            field::<u32>(segment, "start_bin")?;
            if isolated {
                require(
                    field::<u32>(segment, "block")? == if kind == "speech" { 19 } else { 15 },
                    "unexpected isolated source",
                )?;
            }
            sizes.push(field::<u32>(segment, "bins")? as usize);
        }
        let slices = playback_slices(&kind, day, bins, &sizes)?;
        let playable = slices.iter().map(|&(_, count)| count).sum::<usize>();
        let entries = array(clip, "words")?;
        require(
            playable > 0 && entries.is_empty() == (kind == "silence"),
            "missing playable bins or invalid Studio cue",
        )?;
        let mut tokens = Vec::with_capacity(entries.len());
        let mut words = Vec::with_capacity(entries.len());
        let mut previous = 0;
        for word in entries {
            let start = field::<u32>(word, "start_bin")? as usize;
            let end = field::<u32>(word, "end_bin")? as usize;
            let text = field::<String>(word, "text")?;
            require(
                start >= previous
                    && start < end
                    && end <= bins
                    && normalized_words(&text).len() == 1,
                "invalid Studio word timing",
            )?;
            words.push((start, end));
            tokens.push(text);
            previous = end;
        }
        Ok(Self {
            id,
            kind,
            cue: join_words(&tokens),
            day,
            offset,
            bins,
            playable,
            source_trial,
            continuous: segments.len() == 1,
            slices,
            words,
        })
    }
    fn source_run(&self, position: usize) -> Result<(usize, usize)> {
        // Editing silence donors does not shorten the timeline block.
        let mut pos = position % self.playable;
        for &(start, count) in &self.slices {
            if pos < count {
                return Ok((self.offset + start + pos, count - pos));
            }
            pos -= count;
        }
        Err(pack_error("missing recording interval"))
    }
}
struct Block<'a> {
    clip: &'a Clip,
    first: usize,
    count: usize,
}
impl<'a> Block<'a> {
    fn new(clip: &'a Clip, bins: Option<usize>, first: usize) -> Result<Self> {
        let count = bins.unwrap_or_else(|| clip.bins.saturating_sub(first));
        require(
            first < clip.bins
                && (1..=1_000_000).contains(&count)
                && (clip.kind == "silence" || count <= clip.bins - first),
            "invalid Studio edit",
        )?;
        Ok(Self { clip, first, count })
    }
    fn all(clip: &'a Clip) -> Result<Self> {
        Self::new(clip, None, 0)
    }
    fn prefix(clip: &'a Clip, bins: usize) -> Result<Self> {
        Self::new(clip, Some(bins), 0)
    }
}
struct Take<'a> {
    id: String,
    blocks: Vec<Block<'a>>,
    beam: u32,
}
struct Library {
    recording: File,
    clips: Vec<Clip>,
}
impl Library {
    fn open(path: &Path, root: &Value, options: &ReplayOptions) -> Result<Self> {
        require(
            field::<u32>(root, "schema_version")? == 1
                && root["participant"] == "T15"
                && root["dtype"] == "<f2"
                && field::<u32>(root, "channels")? == CHANNELS as u32
                && field::<u32>(root, "bin_ms")? == 20
                && field::<u32>(root, "chunk_bins")? == 16
                && root["file"] == "conversation_pack.bin",
            "expected a T15 Studio pack",
        )?;
        let recording = File::open(relative_input(path, "conversation_pack.bin")?)?;
        let size = recording.metadata()?.len();
        require(
            size > 0 && size < 900_000_000 && size % FRAME_BYTES as u64 == 0,
            "invalid Studio recording size",
        )?;
        let size = size as usize;
        let mut clips = Vec::new();
        let mut ids = HashSet::new();
        let mut bins = 0;
        let mut speech = false;
        for row in array(root, "clips")? {
            options.check_cancel()?;
            let clip = Clip::parse(row, bins, size / FRAME_BYTES)?;
            require(ids.insert(clip.id.clone()), "repeated Studio clip")?;
            if clip.day == -1 {
                require(
                    root["isolated"]["stats_behavior"] == "attempted"
                        && root["isolated"]["stats_blocks"] == json!([12]),
                    "missing isolated statistics",
                )?;
            }
            speech |= clip.day >= 0 && clip.kind == "speech";
            bins += clip.bins;
            clips.push(clip);
        }
        require(
            speech && bins * FRAME_BYTES == size,
            "incomplete Studio library",
        )?;
        let mut hash = Sha256::new();
        let mut buffer = vec![0; size.min(4 * MIB)];
        for start in (0..size).step_by(buffer.len()) {
            options.check_cancel()?;
            let n = buffer.len().min(size - start);
            recording.read_exact_at(&mut buffer[..n], start as u64)?;
            hash.update(&buffer[..n]);
        }
        require(
            format!("{:x}", hash.finalize()) == field::<String>(root, "sha256")?,
            "Studio recording SHA-256 mismatch",
        )?;
        Ok(Self { recording, clips })
    }
    fn frames(&self, offset: usize, dest: &mut [f32]) -> Result<()> {
        let mut raw = [0; 16 * FRAME_BYTES];
        let bytes = &mut raw[..dest.len() * 2];
        self.recording
            .read_exact_at(bytes, (offset * FRAME_BYTES) as u64)?;
        for (v, pair) in dest.iter_mut().zip(bytes.chunks(2)) {
            *v = f16::from_le_bytes([pair[0], pair[1]]).to_f32();
        }
        Ok(())
    }
    fn find(&self, predicate: impl Fn(&Clip) -> bool) -> Result<&Clip> {
        self.clips
            .iter()
            .find(|c| predicate(c))
            .ok_or_else(|| invalid("no matching Studio recording"))
    }
    fn clip(&self, id: &str) -> Result<&Clip> {
        self.find(|c| c.id == id)
    }
    fn rest(&self, day: i32) -> Result<&Clip> {
        self.find(|c| c.kind == "silence" && c.day == day)
    }
    fn sequences<'a>(&'a self, root: &Value, default_beam: u32) -> Result<Vec<Take<'a>>> {
        let mut takes = Vec::new();
        if root.get("sequences").is_some() {
            let mut ids = HashSet::new();
            for entry in array(root, "sequences")? {
                let id = field::<String>(entry, "id")?;
                let beam = optional::<u32>(entry, "beam")?.unwrap_or(default_beam);
                let rows = array(entry, "blocks")?;
                require(
                    !id.is_empty()
                        && ids.insert(id.clone())
                        && !rows.is_empty()
                        && (1..=16).contains(&beam),
                    "invalid Studio sequence",
                )?;
                let mut blocks = Vec::new();
                for row in rows {
                    let clip = self.clip(&field::<String>(row, "clip")?)?;
                    let count = optional::<u32>(row, "bins")?.map(|v| v as usize);
                    let start = optional::<u32>(row, "start_bin")?.unwrap_or(0) as usize;
                    blocks.push(Block::new(clip, count, start)?);
                }
                takes.push(Take { id, beam, blocks });
            }
            require(!takes.is_empty(), "empty paired Studio sequence list")?;
            return Ok(takes);
        }
        // The four audited T15 presets and the val-231 interruption take.
        let mut incoming: Vec<_> = self
            .clips
            .iter()
            .filter(|c| c.kind == "listening")
            .collect();
        incoming.sort_by_key(|c| std::cmp::Reverse(c.bins));
        let first = self.clip("val-9")?;
        let second = self.clip("val-430")?;
        let trial = self.clip("val-231")?;
        require(
            incoming.len() >= 2 && first.words.len() == 5,
            "incomplete T15 presets",
        )?;
        let split = (first.words[2].1 + 32).min(first.words[3].0);
        let attempted = self.find(|c| c.kind == "speech" && c.day == -1 && c.cue == "choice")?;
        let heard = self.find(|c| c.kind == "listening" && c.cue == attempted.cue)?;
        let quiet = self.find(|c| c.kind == "silence" && c.continuous && c.bins >= 750)?;
        let speech = self.find(|c| {
            c.kind == "speech"
                && c.day == quiet.day
                && c.source_trial == quiet.source_trial
                && c.words[0].0 >= 750
        })?;
        for (width, prefix) in [(1, "greedy"), (3, "beam3")] {
            let mut push = |name: &str, blocks: Vec<Block<'a>>| {
                takes.push(Take {
                    id: format!("{prefix}-{name}"),
                    blocks,
                    beam: width,
                })
            };
            push(
                "preset-0",
                vec![
                    Block::all(first)?,
                    Block::all(incoming[0])?,
                    Block::prefix(self.rest(second.day)?, 150)?,
                    Block::all(second)?,
                    Block::all(incoming[1])?,
                    Block::prefix(self.rest(-1)?, 150)?,
                ],
            );
            push(
                "preset-1",
                vec![
                    Block::prefix(first, split)?,
                    Block::prefix(self.rest(first.day)?, 75)?,
                    Block::new(first, None, split)?,
                    Block::prefix(self.rest(first.day)?, 400)?,
                ],
            );
            push(
                "preset-2",
                vec![
                    Block::all(heard)?,
                    Block::all(attempted)?,
                    Block::prefix(self.rest(attempted.day)?, 400)?,
                ],
            );
            push(
                "preset-3",
                vec![
                    Block::prefix(quiet, 750)?,
                    Block::new(speech, None, 750)?,
                    Block::prefix(quiet, 400)?,
                ],
            );
            push(
                "val-231",
                vec![
                    Block::all(trial)?,
                    Block::prefix(self.rest(trial.day)?, 500)?,
                ],
            );
        }
        Ok(takes)
    }
}

fn append_words(line: &mut String, text: &str) {
    if text.is_empty() {
        return;
    }
    if !line.is_empty() {
        line.push(' ');
    }
    line.push_str(text);
}

fn play(
    take: &Take<'_>,
    library: &Library,
    engine: &mut StreamingSession,
    options: &ReplayOptions,
    mut rescorer: Option<RescoreContext<'_>>,
    times: &mut ReplayTimings,
) -> Result<Value> {
    let mode = if take.beam == 1 {
        "greedy".into()
    } else {
        format!("beam{}", take.beam)
    };
    let config = StudioOptions {
        beam: take.beam,
        long_hold: options.long_hold,
        threshold: engine.config().ctc_threshold,
        max_tokens: options.max_tokens.unwrap_or(48),
        policy: options.policy,
        allow_unseen_days: options.allow_unseen_days,
    };
    let mut controller = StudioController::new(engine, config)?;
    controller.set_preserve_digits(options.preserve_digits);
    if let Some((scorer, lm)) = &mut rescorer {
        controller.set_rescorer(Some(scorer));
        controller.set_incremental_qwen(options.incremental_qwen, Some(&mut **lm))?;
        controller.set_live_qwen_rescore(options.live_qwen, Some(&mut **lm))?;
    }
    let (mut wakes, mut rollovers, mut bins) = (0usize, 0usize, 0usize);
    let (mut live, mut scored, mut draft) = (String::new(), String::new(), String::new());
    let mut arrivals = Vec::new();
    let mut pacer = Pacer::new(options.paced);
    let mut step = |packet: &[f32], day: i32, day_start: usize| -> Result<()> {
        options.check_cancel()?;
        let scheduled = pacer.wait_for_arrival(options.cancel.as_deref())?;
        options.check_cancel()?;
        let begin = monotonic_ms();
        let pair = rescorer
            .as_mut()
            .map(|(s, lm)| (*s, &mut **lm as &mut dyn Qwen35Backend));
        let p = controller.consume_with_rescorer(packet, day, Some(day_start as u32), pair)?;
        let finished = monotonic_ms();
        times.total.record(begin, finished, scheduled, 0.);
        times.mode(&mode).record(begin, finished, scheduled, 0.);
        if !p.rescore_error.is_empty() {
            return Err(BciError::LanguageModel(p.rescore_error));
        }
        wakes += usize::from(p.woke);
        rollovers += usize::from(p.rolled);
        bins += packet.len() / CHANNELS;
        draft = join_words(&p.words);
        let mut row = json!({"text":draft,"awake":p.awake,"hold_goal":p.hold_goal,"endpoint":report::endpoint_name(p.endpoint).unwrap_or(""),
            "hold":p.hold,"score":p.score,"score_bits":p.score.to_bits(),"stable":p.stable,"woke":p.woke,"rolled":p.rolled,
            "refreshed":p.refreshed});
        if let Some(score) = &p.rescore {
            row["rescore"] = score_json(score);
        }
        report::add_live_qwen_json(&mut row, &p);
        arrivals.push(row);
        if p.endpoint != Endpoint::None {
            append_words(&mut live, &draft);
            append_words(
                &mut scored,
                p.rescore
                    .as_ref()
                    .map_or(&draft, |score| &score.winning_text),
            );
            draft.clear();
        }
        Ok(())
    };
    // Keep an unfinished packet over timeline edits, even across day changes.
    let mut packet = vec![0.; 16 * CHANNELS];
    let (mut filled, mut day_start, mut day) = (0, 0, -1);
    for block in &take.blocks {
        if day != block.clip.day {
            day = block.clip.day;
            day_start = filled;
        }
        let mut pos = 0;
        while pos < block.count {
            let (offset, left) = block.clip.source_run(block.first + pos)?;
            let count = left.min(block.count - pos).min(16 - filled);
            library.frames(
                offset,
                &mut packet[filled * CHANNELS..(filled + count) * CHANNELS],
            )?;
            pos += count;
            filled += count;
            if filled == 16 {
                step(&packet, day, day_start)?;
                filled = 0;
                day_start = 0;
            }
        }
    }
    if filled > 0 {
        step(&packet[..filled * CHANNELS], day, day_start)?;
    }
    append_words(&mut live, &draft);
    append_words(&mut scored, &draft);
    Ok(
        json!({"id":take.id,"beam":take.beam,"effective_bins":bins,"wakes":wakes,"rollovers":rollovers,
        "live_text":live,"rescored_text":scored,"arrivals":arrivals}),
    )
}

pub fn studio(
    path: &Path,
    options: &ReplayOptions,
    engine: &mut StreamingSession,
    lm: Option<&mut dyn Qwen35Backend>,
) -> Result<Value> {
    studio_impl(path, options, engine, lm, None)
}

/// A single continuous timeline keeps the pacer and decoder alive, including
/// across real recording-day changes and repeated short validation libraries.
pub fn studio_soak(
    path: &Path,
    options: &ReplayOptions,
    engine: &mut StreamingSession,
    seconds: u32,
) -> Result<Value> {
    require(
        options.paced
            && !options.paired
            && !options.probes_enabled()
            && options.modes == "greedy"
            && (1..=3600).contains(&seconds),
        "soak requires 1..3600 seconds of paced greedy Studio without pairs or probes",
    )?;
    studio_impl(path, options, engine, None, Some(seconds))
}

fn studio_impl(
    path: &Path,
    options: &ReplayOptions,
    engine: &mut StreamingSession,
    mut lm: Option<&mut dyn Qwen35Backend>,
    soak_seconds: Option<u32>,
) -> Result<Value> {
    options.validate()?;
    require(
        engine.manifest().in_channels == CHANNELS as u32,
        "Studio requires a T15 model",
    )?;
    let width = beam(&options.modes)?;
    require(
        !options.incremental_qwen || lm.is_some(),
        "Incremental Studio scoring requires Qwen",
    )?;
    require(
        options.live_qwen.is_none_or(|live| {
            lm.is_some() && (matches!(width, 3 | 5 | 8) || (width == 1 && live.escalation_beam > 0))
        }),
        "Live Qwen requires Beam-3, 5, 8 or adaptive greedy and an active Qwen model",
    )?;
    let index = &engine.manifest().val_index_sha256;
    let root = read_corpus(path, Some(index))?;
    let library = Library::open(path, &root, options)?;
    let days = &engine.manifest().day_affines.day_ids;
    for clip in &library.clips {
        require(
            options.allow_unseen_days || clip.day == -1 || days.contains(&clip.day),
            "unseen recording day in Studio validation cohort",
        )?;
    }
    let mut report = report::base(index, engine.config().backend, options);
    report["closed_gate_backend"] = json!(backend_name(engine.config().closed_gate_backend));
    if options.incremental_qwen {
        report["incremental_qwen"] = json!(true);
    }
    if let Some(live) = &options.live_qwen {
        report["live_qwen"] = json!(true);
        report["live_qwen_lambda"] = json!(live.lambda);
        report["live_qwen_hysteresis"] = json!(live.hysteresis_delta);
        report["live_qwen_word_boundary"] = json!(live.word_boundary_only);
        report["live_qwen_margin"] = json!(live.margin_threshold);
        if live.escalation_beam > 0 {
            report["live_escalation_beam"] = json!(live.escalation_beam);
            report["live_escalation_margin"] = json!(live.escalation_margin);
        }
        if live.delay_terminal_collection {
            report["delay_terminal_collection"] = json!(true);
        }
    }
    let scorer = lm
        .as_deref()
        .map(|model| {
            let config = options
                .turn_config
                .clone()
                .unwrap_or_else(|| default_turn_config(model));
            TurnRescorer::new_with_extras(
                engine.backend(),
                model,
                config,
                options.turn_extras.clone(),
            )
            .map(|s| s.with_preserve_digits(options.preserve_digits))
        })
        .transpose()?;
    let mut times = ReplayTimings::default();
    let mut results = Vec::new();
    if let Some(seconds) = soak_seconds {
        // The first quantum arrives at t=0. Schedule the last at or after
        // the target, regardless of machine speed or previous overruns.
        let arrivals = (seconds * 1000).div_ceil(320) + 1;
        let mut remaining = arrivals as usize * 16;
        let mut blocks = Vec::new();
        for clip in library.clips.iter().cycle() {
            let bins = remaining.min(clip.bins);
            blocks.push(Block::prefix(clip, bins)?);
            remaining -= bins;
            if remaining == 0 {
                break;
            }
        }
        let take = Take {
            id: "soak".into(),
            blocks,
            beam: width,
        };
        let start = monotonic_ms();
        report["soak"] = play(&take, &library, engine, options, None, &mut times)?;
        report["soak_elapsed_ms"] = json!(monotonic_ms() - start);
        report["soak_seconds"] = json!(seconds);
        require(
            times.total.compute.len() == arrivals as usize,
            "incomplete soak timeline",
        )?;
    } else if options.paired {
        let (mut mismatches, mut count) = (0usize, 0usize);
        for take in library.sequences(&root, width)? {
            if options.live_qwen.is_some() && take.beam != width {
                continue;
            }
            let control = play(
                &take,
                &library,
                engine,
                options,
                None,
                &mut ReplayTimings::default(),
            )?;
            let pair = scorer
                .as_ref()
                .zip(lm.as_mut().map(|b| &mut **b as &mut dyn Qwen35Backend));
            let scored = play(&take, &library, engine, options, pair, &mut times)?;
            let baseline = array(&control, "arrivals")?;
            let actual = array(&scored, "arrivals")?;
            require(
                actual.len() == baseline.len(),
                "paired Studio arrival count mismatch",
            )?;
            for (a, b) in actual.iter().zip(baseline) {
                // The acoustic control defines all shared fields. Timings
                // and diagnostics exist only on the scored side.
                let control = b
                    .as_object()
                    .ok_or_else(|| invalid("Invalid Studio control"))?;
                mismatches +=
                    usize::from(control.iter().any(|(key, value)| a.get(key) != Some(value)));
            }
            count += actual.len();
            results.push(scored);
        }
        if count == 0 && options.live_qwen.is_some() {
            return Err(invalid(format!(
                "No Beam-{width} Studio sequences for live Qwen"
            )));
        }
        report["sequences"] = Value::Array(results);
        report["paired_arrivals"] = json!(count);
        report["paired_mismatches"] = json!(mismatches);
        report["rescore_enabled"] = json!(lm.is_some());
    } else {
        for clip in &library.clips {
            let take = Take {
                id: clip.id.clone(),
                blocks: vec![Block::all(clip)?],
                beam: width,
            };
            let pair = scorer
                .as_ref()
                .zip(lm.as_mut().map(|b| &mut **b as &mut dyn Qwen35Backend));
            let mut result = play(&take, &library, engine, options, pair, &mut times)?;
            if clip.kind == "speech" && clip.day >= 0 {
                let reference = normalized_words(&clip.cue);
                result["reference_words"] = json!(reference.len());
                for (key, metric) in [
                    ("live_text", "live_word_edits"),
                    ("rescored_text", "rescored_word_edits"),
                ] {
                    let text = normalized_words(&field::<String>(&result, key)?);
                    result[metric] = json!(crate::word_edits(&reference, &text));
                }
            }
            results.push(result);
        }
        report["clips"] = Value::Array(results);
    }
    let takes = if soak_seconds.is_some() {
        std::slice::from_ref(&report["soak"])
    } else {
        array(&report, if options.paired { "sequences" } else { "clips" })?
    };
    let mut keys = vec!["gate_only_calls"];
    if let Some(live) = options.live_qwen {
        keys.extend(["live_qwen_calls", "live_qwen_skipped_margin"]);
        if live.escalation_beam > 0 {
            keys.extend(["live_escalations", "live_greedy_fast_paths"]);
        }
    }
    let mut totals = vec![0u64; keys.len()];
    let (mut pooled, mut pass2_ms) = (0u64, 0.);
    for take in takes {
        for arrival in array(take, "arrivals")? {
            for (key, total) in keys.iter().zip(&mut totals) {
                *total += arrival
                    .get(*key)
                    .and_then(Value::as_u64)
                    .unwrap_or_default();
            }
            if let Some(score) = arrival.get("rescore") {
                pooled += score["pass2_union_candidates"].as_u64().unwrap_or_default();
                pass2_ms += score["pass2_ms"].as_f64().unwrap_or_default();
            }
        }
    }
    for (key, total) in keys.into_iter().zip(totals) {
        report[key] = json!(total);
    }
    if options.turn_extras.pass2_union_beam > 0 {
        report["pass2_union_candidates"] = json!(pooled);
        report["pass2_ms"] = json!(pass2_ms);
    }
    options.check_cancel()?;
    times.write(&mut report)?;
    Ok(report)
}
