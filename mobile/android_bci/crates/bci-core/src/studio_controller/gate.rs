#![forbid(unsafe_code)]
use super::{stopped, ConversationPrediction, Endpoint};
use crate::tokenizer::Words;
use crate::{invalid, Result, StopReason};

pub struct Observation<'a> {
    pub score: f32,
    pub threshold: f32,
    pub words: &'a [String],
    pub stable: usize,
    pub stop: StopReason,
    pub display: &'a [String],
    pub verified: StopReason,
}

#[derive(Debug, Clone)]
pub struct ConversationGate {
    extended: bool,
    speaking: bool,
    eos: usize,
    quiet: usize,
    inactive: usize,
    still: usize,
    empty: usize,
    active_arrivals: usize,
    previous: Words,
    previous_display: Words,
}
impl Default for ConversationGate {
    fn default() -> Self {
        Self::new(true)
    }
}
impl ConversationGate {
    pub fn new(extended: bool) -> Self {
        Self {
            extended,
            speaking: false,
            eos: 0,
            quiet: 0,
            inactive: 0,
            still: 0,
            empty: 0,
            active_arrivals: 0,
            previous: Words::new(),
            previous_display: Words::new(),
        }
    }
    pub fn speaking(&self) -> bool {
        self.speaking
    }
    pub fn extended(&self) -> bool {
        self.extended
    }
    fn eos_hold(&self) -> usize {
        if self.extended {
            12
        } else {
            5
        }
    }
    fn stable_hold(&self) -> usize {
        if self.extended {
            12
        } else {
            8
        }
    }
    pub fn quiet_hold(&self) -> usize {
        if !self.extended {
            8
        } else if self.active_arrivals == 1 && self.previous_display.len() == 1 {
            48
        } else {
            24
        }
    }
    pub fn gap_carry(&self) -> Option<&[String]> {
        (self.inactive >= 6 && self.still >= 4 && !self.previous_display.is_empty())
            .then_some(&self.previous_display)
    }
    pub fn replay_limit(&self, maximum: usize) -> usize {
        if self.quiet >= 4 {
            self.quiet.min(maximum)
        } else {
            maximum
        }
    }
    pub fn update_hold(&self, result: &mut ConversationPrediction) {
        let progress = if self.quiet == 0 {
            0
        } else {
            self.inactive
                .min(self.quiet + self.quiet_hold() - self.stable_hold())
        };
        let use_eos = self.eos * self.quiet_hold() >= progress * self.eos_hold();
        result.hold = if use_eos { self.eos } else { progress };
        result.hold_goal = if result.hold == 0 {
            0
        } else if use_eos {
            self.eos_hold()
        } else {
            self.quiet_hold()
        };
    }
    /// Second-highest unrounded nonblank probability in the last 32 bins.
    pub fn score(nonblank: &[f32]) -> Result<f32> {
        let (mut first, mut second) = (0.0f32, 0.0f32);
        for &p in &nonblank[nonblank.len().saturating_sub(32)..] {
            if !(0.0..=1.0).contains(&p) {
                return Err(invalid("invalid CTC nonblank probability"));
            }
            if p >= first {
                second = first;
                first = p;
            } else {
                second = second.max(p);
            }
        }
        Ok(second)
    }
    pub fn rollover(&mut self, replay: &[String], display: &[String]) {
        if display != self.previous_display {
            self.quiet = 0;
            self.still = 0;
        }
        self.previous = replay.to_vec();
        self.previous_display = display.to_vec();
        self.eos = 0;
        self.empty = 0;
    }
    pub fn observe(&mut self, input: Observation<'_>) -> ConversationPrediction {
        let Observation {
            score,
            threshold,
            words,
            stable,
            stop,
            display,
            verified,
        } = input;
        let fired = score >= threshold;
        let mut result = ConversationPrediction {
            score,
            fired,
            awake: self.speaking || fired,
            ..Default::default()
        };
        if !result.awake {
            return result;
        }
        result.woke = !self.speaking;
        let unchanged = !words.is_empty() && words == self.previous;
        let renewed = fired && self.inactive > 0;
        if fired {
            self.active_arrivals = (self.active_arrivals + 1).min(2);
        }
        self.eos = if unchanged && stop == StopReason::Eos && !renewed {
            self.eos + 1
        } else {
            0
        };
        self.inactive = if fired { 0 } else { self.inactive + 1 };
        self.still =
            if self.speaking && !display.is_empty() && display == self.previous_display && !fired {
                self.still + 1
            } else {
                0
            };
        self.quiet = if self.still != 0 && (stopped(stop) || stopped(verified)) {
            self.quiet + 1
        } else {
            0
        };
        self.empty = if display.is_empty() {
            self.empty + 1
        } else {
            0
        };
        self.previous = words.to_vec();
        self.previous_display = display.to_vec();
        self.speaking = true;
        result.words = display.to_vec();
        result.stable = stable;
        self.update_hold(&mut result);
        if self.eos >= self.eos_hold() {
            result.endpoint = Endpoint::Eos;
        } else if self.inactive >= self.quiet_hold() && self.quiet >= self.stable_hold() {
            result.endpoint = Endpoint::Quiet;
        }
        if result.endpoint != Endpoint::None || self.empty >= 4 {
            result.awake = false;
            *self = Self::new(self.extended);
        }
        result
    }
}
