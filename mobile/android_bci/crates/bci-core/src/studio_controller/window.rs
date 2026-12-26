#![forbid(unsafe_code)]
use crate::tokenizer::Words;
use crate::{invalid, Result};

fn shared(words: &[String], tail: &[String]) -> usize {
    (1..=words.len().min(tail.len()))
        .rev()
        .find(|&n| tail.ends_with(&words[..n]))
        .unwrap_or(0)
}

/// Align corrections to the replay. Pin a common prefix first so a new
/// repetition of a word is never mistaken for its replayed predecessor.
fn retained(last: &[String], words: &[String], replayed: &[bool]) -> Result<Vec<bool>> {
    let mut kept = vec![false; words.len()];
    let prefix = last.iter().zip(words).take_while(|(a, b)| a == b).count();
    kept[..prefix].copy_from_slice(&replayed[..prefix]);
    let (mut m, mut n) = (last.len() - prefix, words.len() - prefix);
    if m == 0 || n == 0 {
        return Ok(kept);
    }
    let stride = n + 1;
    let size = (m + 1)
        .checked_mul(stride)
        .ok_or_else(|| invalid("conversation alignment overflows"))?;
    let mut directions = Vec::new();
    directions
        .try_reserve_exact(size)
        .map_err(|_| invalid("conversation alignment too large"))?;
    directions.resize(size, 2u8);
    let mut row: Vec<_> = (0..stride).map(|j| (j, 0isize)).collect();
    // Minimize edits, maximize exact matches, then prefer diagonal, up, left.
    for i in 1..=m {
        let mut diag = row[0];
        row[0] = (i, 0);
        directions[i * stride] = 1;
        for j in 1..=n {
            let hit = last[prefix + i - 1] == words[prefix + j - 1];
            let diagonal = ((diag.0 + usize::from(!hit), diag.1 - isize::from(hit)), 0);
            let up = ((row[j].0 + 1, row[j].1), 1);
            let left = ((row[j - 1].0 + 1, row[j - 1].1), 2);
            diag = row[j];
            (row[j], directions[i * stride + j]) = diagonal.min(up).min(left);
        }
    }
    while m > 0 || n > 0 {
        match directions[m * stride + n] {
            0 => {
                m -= 1;
                n -= 1;
                if last[prefix + m] == words[prefix + n] {
                    kept[prefix + n] = replayed[prefix + m];
                }
            }
            1 => m -= 1,
            _ => n -= 1,
        }
    }
    Ok(kept)
}

#[derive(Debug, Clone, Default)]
pub struct ConversationWindow {
    carry: Words,
    overlap: Words,
    last: Words,
    replayed: Vec<bool>,
}
impl ConversationWindow {
    pub fn carry(&self) -> &[String] {
        &self.carry
    }
    pub fn roll(&mut self, previous: &[String], replay: &[String]) -> Words {
        self.carry = previous.to_vec();
        self.last = replay.to_vec();
        self.replayed = vec![true; replay.len()];
        let mut matched = shared(replay, previous);
        if matched == 0 && previous.len() > 1 && replay.len() > 1 {
            let after_fragment = shared(&replay[1..], previous);
            if after_fragment > 0 {
                matched = after_fragment + 1;
            }
        }
        self.overlap = replay[..matched].to_vec();
        let mut out = self.carry.clone();
        out.extend_from_slice(&replay[matched..]);
        out
    }

    pub fn merge(&mut self, words: &[String], stable: usize) -> Result<(Words, usize)> {
        if self.carry.is_empty() {
            return Ok((words.to_vec(), stable));
        }
        self.replayed = retained(&self.last, words, &self.replayed)?;
        self.last = words.to_vec();
        let n = self.replayed.iter().take_while(|&&v| v).count();
        let skip = shared(&words[..n], &self.overlap);
        let mut out = self.carry.clone();
        out.extend_from_slice(&words[skip..]);
        Ok((
            out,
            self.carry.len().saturating_add(stable.saturating_sub(skip)),
        ))
    }
}
