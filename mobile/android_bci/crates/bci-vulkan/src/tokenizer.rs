use crate::{
    pack::{digest, ensure, get, json},
    *,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use std::collections::{HashMap, HashSet};
use unicode_general_category::{get_general_category as category, GeneralCategory as G};
use unicode_normalization::UnicodeNormalization;

pub(crate) struct WhisperTokenizer {
    pub prefix: Vec<i32>,
    pub eos: u32,
    pub wait: u32,
    pub mask: Vec<u32>,
    pieces: Vec<Vec<u8>>,
}
impl WhisperTokenizer {
    pub fn parse(metadata: &[u8], table: Option<&[u8]>, vocab: u32, live: bool) -> Result<Self> {
        let (root, table) = if let Some(bytes) = table {
            let end = bytes
                .iter()
                .position(|&v| v == 0)
                .ok_or_else(|| pack_error("Missing Whisper decoder header"))?;
            let r = json(&bytes[..end])?;
            ensure(
                r["tokenizer_sha256"] == digest(metadata),
                "Whisper tokenizer/decoder checksum mismatch",
            )?;
            (r, Some(&bytes[end + 1..]))
        } else {
            let r = json(metadata)?;
            ensure(
                r["tokenizer"]["decoder"]["type"] == "ByteLevel",
                "Whisper requires a ByteLevel tokenizer",
            )?;
            (r, None)
        };
        let eos: u32 = get(&root, "eos_id")?;
        let wait = root
            .get("wait_id")
            .map(|_| get::<i32>(&root, "wait_id"))
            .transpose()?
            .unwrap_or(-1) as u32;
        let prefix: Vec<i32> = get(&root, "prefix_tokens")?;
        ensure(
            eos > 0
                && eos < vocab
                && if live {
                    wait > eos && wait < vocab
                } else {
                    wait == u32::MAX
                },
            "Invalid EOS or WAIT token",
        )?;
        ensure(
            !prefix.is_empty() && prefix.iter().all(|id| (*id as u32) < vocab),
            "Invalid Whisper prefix",
        )?;
        let mut mask = vec![0; vocab as usize];
        mask[..=eos as usize].fill(3);
        for (key, m) in [("suppress_tokens", 0), ("begin_suppress_tokens", 1)] {
            for id in get::<Vec<i32>>(&root, key)? {
                if let Some(v) = mask.get_mut(id as usize) {
                    *v &= m;
                }
            }
        }
        let mut pieces = vec![Vec::new(); vocab as usize];
        if let Some(mut data) = table {
            for piece in &mut pieces[..eos as usize] {
                ensure(data.len() >= 2, "Truncated Whisper byte table")?;
                let n = u16::from_le_bytes([data[0], data[1]]) as usize;
                ensure(n > 0 && n <= data.len() - 2, "Invalid Whisper token length")?;
                piece.extend_from_slice(&data[2..2 + n]);
                data = &data[2 + n..];
            }
            ensure(data.is_empty(), "Trailing Whisper byte data")?;
        } else {
            let mut inverse = HashMap::new();
            let mut escaped = 256;
            for b in 0..=255u8 {
                let cp = match b {
                    33..=126 | 161..=172 | 174..=255 => u32::from(b),
                    _ => {
                        escaped += 1;
                        escaped - 1
                    }
                };
                inverse.insert(char::from_u32(cp).unwrap(), b);
            }
            let entries: HashMap<&str, u32> = get(&root["tokenizer"]["model"], "vocab")?;
            for (piece, id) in entries {
                if id >= eos {
                    continue;
                }
                let dst = &mut pieces[id as usize];
                ensure(
                    !piece.is_empty() && dst.is_empty(),
                    "Duplicate or empty Whisper token",
                )?;
                for cp in piece.chars() {
                    dst.push(
                        *inverse
                            .get(&cp)
                            .ok_or_else(|| pack_error("Unknown ByteLevel codepoint"))?,
                    );
                }
            }
            ensure(
                pieces[..eos as usize].iter().all(|p| !p.is_empty()),
                "Incomplete Whisper vocabulary",
            )?;
        }
        Ok(Self {
            prefix,
            eos,
            wait,
            mask,
            pieces,
        })
    }
    pub fn text(&self, ids: &[i32]) -> Result<String> {
        let mut bytes = Vec::new();
        for id in ids {
            bytes.extend_from_slice(
                self.pieces
                    .get(*id as usize)
                    .ok_or_else(|| invalid("Unknown Whisper token"))?,
            );
        }
        let mut text = String::from_utf8_lossy(&bytes).into_owned();
        for (from, to) in [
            (" .", "."),
            (" ?", "?"),
            (" !", "!"),
            (" ,", ","),
            (" ' ", "'"),
            (" n't", "n't"),
            (" 'm", "'m"),
            (" 's", "'s"),
            (" 've", "'ve"),
            (" 're", "'re"),
        ] {
            text = text.replace(from, to);
        }
        Ok(text)
    }
}

pub(crate) struct QwenTokenizer {
    olmo: bool,
    bytes: Vec<u32>,
    added: Vec<(String, u32)>,
    ranks: HashMap<(u32, u32), (usize, u32)>,
    prefixes: [Vec<u32>; 3],
    suffixes: [Vec<u32>; 3],
    questions: [Vec<u32>; 3],
}
pub(crate) struct Sequence {
    pub ids: Vec<u32>,
    pub start: usize,
}
impl Sequence {
    pub fn prepend(&mut self, prior: &[u32]) {
        if !prior.is_empty() {
            // Keep a single BOS. History and prompt condition the current
            // path but neither contributes to its returned log likelihood.
            self.ids.splice(1..1, prior.iter().copied());
            self.start += prior.len();
        }
    }
}
fn letter(c: char) -> bool {
    matches!(
        category(c),
        G::UppercaseLetter
            | G::LowercaseLetter
            | G::TitlecaseLetter
            | G::ModifierLetter
            | G::OtherLetter
    )
}
fn letter_mark(c: char) -> bool {
    letter(c)
        || matches!(
            category(c),
            G::NonspacingMark | G::SpacingMark | G::EnclosingMark
        )
}
fn number(c: char) -> bool {
    matches!(
        category(c),
        G::DecimalNumber | G::LetterNumber | G::OtherNumber
    )
}
fn word(c: char) -> bool {
    letter(c) || number(c) || c == '_'
}
fn newline(c: char) -> bool {
    matches!(c, '\r' | '\n')
}
fn punctuation(c: char) -> bool {
    !c.is_whitespace() && !letter_mark(c) && !number(c)
}
fn contraction(s: &[char]) -> usize {
    if s.first() != Some(&'\'') {
        return 0;
    }
    match (
        s.get(1).map(char::to_ascii_lowercase),
        s.get(2).map(char::to_ascii_lowercase),
    ) {
        (Some('s' | 't' | 'm' | 'd'), _) => 2,
        (Some('r' | 'v'), Some('e')) | (Some('l'), Some('l')) => 3,
        _ => 0,
    }
}
const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Ordered alternatives of the exported Qwen split pattern. Whitespace
/// before a word leaves one last space for the following piece.
fn split(text: &str, mut emit: impl FnMut(&str)) {
    let chars = text.nfc().collect::<Vec<_>>();
    let mut i = 0;
    while i < chars.len() {
        let start = i;
        let c = chars[i];
        let n = contraction(&chars[i..]);
        let next = chars.get(i + 1).copied();
        if n != 0 {
            i += n;
        } else if letter_mark(c) || (!newline(c) && !number(c) && next.is_some_and(letter_mark)) {
            i += 1;
            while i < chars.len() && letter_mark(chars[i]) {
                i += 1;
            }
        } else if number(c) {
            i += 1;
        } else if punctuation(c) || (c == ' ' && next.is_some_and(punctuation)) {
            i += usize::from(c == ' ');
            while i < chars.len() && punctuation(chars[i]) {
                i += 1;
            }
            while i < chars.len() && newline(chars[i]) {
                i += 1;
            }
        } else {
            let mut line = None;
            while i < chars.len() && chars[i].is_whitespace() {
                if newline(chars[i]) {
                    line = Some(i + 1);
                }
                i += 1;
            }
            if let Some(end) = line {
                i = end;
            } else if i < chars.len() && i > start + 1 {
                i -= 1;
            }
        }
        emit(&chars[start..i].iter().collect::<String>());
    }
}
impl QwenTokenizer {
    pub fn parse(metadata: &[u8], vocab: u32) -> Result<Self> {
        let r = json(metadata)?;
        let olmo = vocab == 100352;
        let bos: u32 = get(&r, "bos")?;
        ensure(
            r["schema"] == 1
                && r["regex"]
                    == (if olmo {
                        bci_core::olmo2::PATTERN
                    } else {
                        PATTERN
                    })
                && (256..vocab).contains(&bos)
                && r["added"]["<|endoftext|>"] == bos,
            "Unsupported Qwen3.5 tokenizer",
        )?;
        let bytes: Vec<u32> = get(&r, "byteIDs")?;
        ensure(
            bytes.len() == 256
                && bytes.iter().collect::<HashSet<_>>().len() == 256
                && bytes.iter().all(|v| *v < bos),
            "Invalid Qwen byte alphabet",
        )?;
        let mut added = get::<HashMap<String, u32>>(&r, "added")?
            .into_iter()
            .collect::<Vec<_>>();
        ensure(
            added.iter().all(|(name, id)| {
                if olmo {
                    !name.is_empty() && (100256..100352).contains(id)
                } else {
                    name.starts_with('<') && (bos..vocab).contains(id)
                }
            }),
            "Invalid Qwen special token",
        )?;
        added.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        let data = STANDARD
            .decode(get::<&str>(&r, "merges")?)
            .map_err(|_| pack_error("Invalid Qwen merge encoding"))?;
        ensure(
            data.len() % 12 == 0
                && (!olmo || (bos == 100257 && data.len() == 1200000))
                && (vocab != 248320 || (bos == 248044 && data.len() == 247587 * 12)),
            "Incomplete Qwen merges",
        )?;
        let mut ranks = HashMap::with_capacity(data.len() / 12);
        for (rank, row) in data.chunks(12).enumerate() {
            let word = |i| u32::from_le_bytes(row[i..i + 4].try_into().unwrap());
            let (a, b, out) = (word(0), word(4), word(8));
            ensure(
                a.max(b).max(out) < bos && ranks.insert((a, b), (rank, out)).is_none(),
                "Invalid Qwen merge",
            )?;
        }
        let mut tok = Self {
            olmo,
            bytes,
            added,
            ranks,
            prefixes: Default::default(),
            suffixes: Default::default(),
            questions: Default::default(),
        };
        for (i, (prefix, suffix, question)) in [
            ("", "", ""),
            (if olmo { "" } else { "\n" }, ".", "?"),
            ("The person said: \"", ".\"", "?\""),
        ]
        .into_iter()
        .enumerate()
        {
            let mut start = vec![bos];
            tok.encode(prefix, &mut start);
            tok.prefixes[i] = start;
            let mut end = vec![];
            tok.encode(suffix, &mut end);
            tok.suffixes[i] = end;
            let mut alternative = Vec::new();
            tok.encode(question, &mut alternative);
            tok.questions[i] = alternative;
        }
        Ok(tok)
    }
    fn merge(&self, piece: &str, ids: &mut Vec<u32>) {
        let begin = ids.len();
        ids.extend(piece.bytes().map(|b| self.bytes[b as usize]));
        while let Some((_, i, out)) = ids[begin..]
            .windows(2)
            .enumerate()
            .filter_map(|(i, p)| {
                self.ranks
                    .get(&(p[0], p[1]))
                    .map(|&(rank, out)| (rank, begin + i, out))
            })
            .min()
        {
            ids[i] = out;
            ids.remove(i + 1);
        }
    }
    fn ordinary(&self, text: &str, ids: &mut Vec<u32>) {
        if self.olmo {
            for piece in bci_core::Qwen35Tokenizer::split_pieces(text, true) {
                self.merge(&piece, ids);
            }
        } else {
            split(text, |piece| self.merge(piece, ids));
        }
    }

    fn encode(&self, mut s: &str, ids: &mut Vec<u32>) {
        let mut from = 0;
        while let Some(i) = s[from..].find(['<', '|']).map(|x| x + from) {
            if let Some((special, id)) = self.added.iter().find(|(key, _)| s[i..].starts_with(key))
            {
                self.ordinary(&s[..i], ids);
                ids.push(*id);
                s = &s[i + special.len()..];
                from = 0;
            } else {
                from = i + 1;
            }
        }
        self.ordinary(s, ids);
    }
    pub fn sequence(
        &self,
        candidate: &str,
        format: Qwen35Format,
        include_suffix: bool,
    ) -> Sequence {
        let idx = format as usize;
        let mut ids = self.prefixes[idx].clone();
        let start = ids.len();
        if self.olmo {
            let text = candidate.trim();
            if !text.is_empty() {
                if format == Qwen35Format::RawLower {
                    self.encode(text, &mut ids);
                } else {
                    self.encode(&bci_core::olmo2::sentence(text), &mut ids);
                }
                if include_suffix {
                    ids.extend_from_slice(&self.suffixes[format as usize]);
                }
            }
            return Sequence { ids, start };
        }
        let mut text = candidate.chars().collect::<Vec<_>>();
        if format != Qwen35Format::RawLower && !text.is_empty() {
            for i in 0..text.len() {
                if text[i] == 'i'
                    && (i == 0 || !word(text[i - 1]))
                    && (i + 1 == text.len() || !word(text[i + 1]))
                {
                    text[i] = 'I';
                }
            }
            let body = text[0]
                .to_uppercase()
                .chain(text[1..].iter().copied())
                .collect::<String>();
            self.encode(&body, &mut ids);
        } else {
            self.encode(candidate, &mut ids);
        }
        if include_suffix {
            ids.extend_from_slice(&self.suffixes[idx]);
        }
        Sequence { ids, start }
    }

    pub fn conversation_tokens(&self, turns: &[String], format: Qwen35Format) -> Vec<u32> {
        let mut prior = Vec::new();
        for turn in turns.iter().filter(|s| !s.trim().is_empty()) {
            let seq = self.sequence(turn, format, true);
            prior.extend_from_slice(&seq.ids[1..]);
            if self.olmo || format != Qwen35Format::SentPeriod {
                self.encode("\n", &mut prior);
            }
        }
        // Leave at least 64 active positions even with a byte-level prompt.
        prior.drain(..prior.len().saturating_sub(128));
        prior
    }

    /// Replace the separately encoded ending without tokenizing the body
    /// again. A quote may share a token with the punctuation.
    pub fn question(&self, period: &Sequence, format: Qwen35Format) -> Sequence {
        let i = format as usize;
        if period.ids.len() == period.start {
            return Sequence {
                ids: period.ids.clone(),
                start: period.start,
            };
        }
        let end = period.ids.len() - self.suffixes[i].len();
        let mut ids = period.ids[..end].to_vec();
        ids.extend_from_slice(&self.questions[i]);
        Sequence {
            ids,
            start: period.start,
        }
    }
}
