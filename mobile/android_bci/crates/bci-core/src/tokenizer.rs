//! Byte-level Whisper decoding and Qwen3.5 pre-tokenization/BPE.
#![forbid(unsafe_code)]

use crate::json::{field, optional, parse};
use crate::{invalid, pack_error, require, sha256, Qwen35Format, Result};
use base64::{engine::general_purpose::STANDARD_NO_PAD, Engine};
use std::collections::{HashMap, HashSet};
use unicode_general_category::{get_general_category, GeneralCategory::*};
use unicode_normalization::UnicodeNormalization;

mod truecase;
pub use truecase::truecase_for_lm;
pub(crate) use truecase::Truecaser;

pub type Words = Vec<String>;
pub type Tokens = Vec<i32>;

/// Benchmark normalization intentionally filters to ASCII before cleanup.
/// This is not idempotent for every hyphen sequence. For already-normalized
/// candidates (e.g. in MBR), use split_words instead.
pub fn normalized_words(text: &str) -> Words {
    candidate_words(text, false)
}

/// The optional display/LM path retains ASCII digits. Benchmark WER always
/// uses normalized_words, irrespective of the active Studio settings.
pub fn candidate_words(text: &str, preserve_digits: bool) -> Words {
    let filtered: String = text
        .bytes()
        .filter(|b| {
            b.is_ascii_alphabetic()
                || (preserve_digits && b.is_ascii_digit())
                || matches!(b, b' ' | b'-' | b'\'')
        })
        .map(|b| char::from(b.to_ascii_lowercase()))
        .collect();
    split_words(
        &filtered
            .replace("- ", " ")
            .replace("--", "")
            .replace(" '", "'"),
    )
}

pub fn split_words(text: &str) -> Words {
    text.split(' ')
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect()
}
pub fn join_words(words: &[String]) -> String {
    words.join(" ")
}

#[derive(Debug, Clone)]
pub struct ByteLevelTokenizer {
    pub prefix_tokens: Tokens,
    pub suppress_tokens: Tokens,
    pub begin_suppress_tokens: Tokens,
    pub eos_id: i32,
    pub wait_id: i32,
    pub bytes: Vec<Vec<u8>>,
    pub cleanup: bool,
}

pub type WhisperTokenizer = ByteLevelTokenizer;

impl ByteLevelTokenizer {
    /// A compact lexicon begins with a NUL-terminated JSON header and binds
    /// the exact metadata bytes. Older packs store only the ByteLevel vocab.
    pub fn load(metadata: &[u8], table: &[u8], vocab: u32, has_wait: bool) -> Result<Self> {
        require(
            (1..=131072).contains(&vocab),
            "invalid Whisper vocabulary size",
        )?;
        let (root, table) = if table.is_empty() {
            let root = parse(metadata)?;
            require(
                root["tokenizer"]["decoder"]["type"] == "ByteLevel",
                "expected ByteLevel tokenizer",
            )?;
            (root, None)
        } else {
            let n = table
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| pack_error("missing byte decoder header"))?;
            let root = parse(&table[..n])?;
            require(
                root["tokenizer_sha256"] == sha256(metadata),
                "Whisper lexicon and metadata disagree",
            )?;
            (root, Some(&table[n + 1..]))
        };
        let eos_id: i32 = field(&root, "eos_id")?;
        let wait_id: i32 = optional(&root, "wait_id")?.unwrap_or(-1);
        let prefix_tokens: Tokens = field(&root, "prefix_tokens")?;
        let suppress_tokens: Tokens = field(&root, "suppress_tokens")?;
        let begin_suppress_tokens: Tokens = field(&root, "begin_suppress_tokens")?;
        require(
            eos_id > 0
                && eos_id < vocab as i32
                && !prefix_tokens.is_empty()
                && (if has_wait {
                    wait_id > eos_id && wait_id < vocab as i32
                } else {
                    wait_id == -1
                })
                && prefix_tokens
                    .iter()
                    .chain(&suppress_tokens)
                    .chain(&begin_suppress_tokens)
                    .all(|id| (0..vocab as i32).contains(id)),
            "invalid Whisper token IDs",
        )?;
        let mut bytes = vec![Vec::new(); vocab as usize];
        let lexical = &mut bytes[..eos_id as usize];
        if let Some(mut data) = table {
            for piece in lexical {
                let [lo, hi, rest @ ..] = data else {
                    return Err(pack_error("truncated byte decoder"));
                };
                let count = u16::from_le_bytes([*lo, *hi]) as usize;
                require(
                    count > 0 && count <= rest.len(),
                    "invalid Whisper byte piece",
                )?;
                piece.extend_from_slice(&rest[..count]);
                data = &rest[count..];
            }
            require(data.is_empty(), "unexpected Whisper decoder suffix")?;
        } else {
            let mut inverse = HashMap::new();
            let mut escaped = 256u32;
            for b in 0..=255u8 {
                let cp = match b {
                    33..=126 | 161..=172 | 174..=255 => u32::from(b),
                    _ => {
                        escaped += 1;
                        escaped - 1
                    }
                };
                inverse.insert(cp, b);
            }
            let entries = root["tokenizer"]["model"]["vocab"]
                .as_object()
                .ok_or_else(|| pack_error("missing Whisper vocabulary"))?;
            for (piece, value) in entries {
                let index = value
                    .as_u64()
                    .and_then(|i| u32::try_from(i).ok())
                    .ok_or_else(|| pack_error("invalid Whisper token ID"))?;
                if index >= eos_id as u32 {
                    continue;
                }
                let dest = &mut lexical[index as usize];
                require(
                    dest.is_empty() && !piece.is_empty(),
                    "duplicate or empty Whisper piece",
                )?;
                for cp in piece.chars() {
                    dest.push(
                        *inverse
                            .get(&u32::from(cp))
                            .ok_or_else(|| pack_error("invalid ByteLevel character"))?,
                    );
                }
            }
            require(
                lexical.iter().all(|p| !p.is_empty()),
                "incomplete Whisper vocabulary",
            )?;
        }
        Ok(Self {
            prefix_tokens,
            suppress_tokens,
            begin_suppress_tokens,
            eos_id,
            wait_id,
            bytes,
            cleanup: true,
        })
    }

    pub fn text(&self, ids: &[i32]) -> Result<String> {
        let mut data = Vec::new();
        for &id in ids {
            let piece = self
                .bytes
                .get(id as usize)
                .ok_or_else(|| invalid("Whisper token out of range"))?;
            data.extend_from_slice(piece);
        }
        // UTF-8 scalars may straddle piece boundaries.
        let mut text = String::from_utf8(data)
            .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
        if self.cleanup {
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
                if text.contains(from) {
                    text = text.replace(from, to);
                }
            }
        }
        Ok(text)
    }
}

pub const QWEN35_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

// The native tokenizer's utf8proc and the locked general-category tables
// both use Unicode 16. The compiler and NFC crate may have newer tables.
// Unassigned scalars are inert starters in the pack's Unicode version.
fn pack_nfc(text: &str) -> Vec<char> {
    let mut result = Vec::new();
    let mut start = 0;
    for (i, c) in text.char_indices() {
        if !c.is_ascii() && get_general_category(c) == Unassigned {
            result.extend(text[start..i].nfc());
            result.push(c);
            start = i + c.len_utf8();
        }
    }
    result.extend(text[start..].nfc());
    result
}

fn capitalize_first(chars: &[char]) -> String {
    let first = chars[0];
    let upper = first.to_uppercase();
    let mut result = String::with_capacity(chars.len());
    // A newly assigned capital may also change an older lowercase letter.
    if get_general_category(first) == Unassigned
        || upper.clone().any(|c| get_general_category(c) == Unassigned)
    {
        result.push(first);
    } else {
        result.extend(upper);
    }
    result.extend(&chars[1..]);
    result
}

fn letter(c: char) -> bool {
    matches!(
        get_general_category(c),
        UppercaseLetter | LowercaseLetter | TitlecaseLetter | ModifierLetter | OtherLetter
    )
}
fn letter_or_mark(c: char) -> bool {
    letter(c)
        || matches!(
            get_general_category(c),
            NonspacingMark | SpacingMark | EnclosingMark
        )
}
fn number(c: char) -> bool {
    matches!(
        get_general_category(c),
        DecimalNumber | LetterNumber | OtherNumber
    )
}
fn word(c: char) -> bool {
    c == '_' || letter(c) || number(c)
}
fn newline(c: char) -> bool {
    matches!(c, '\r' | '\n')
}

fn contraction<T: Into<char> + Copy>(s: &[T]) -> Option<usize> {
    let [first, second, rest @ ..] = s else {
        return None;
    };
    if (*first).into() != '\'' {
        return None;
    }
    let c = (*second).into().to_ascii_lowercase();
    if matches!(c, 's' | 't' | 'm' | 'd') {
        return Some(2);
    }
    let next = (*rest.first()?).into().to_ascii_lowercase();
    matches!((c, next), ('r' | 'v', 'e') | ('l', 'l')).then_some(3)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen35Sequence {
    pub ids: Tokens,
    /// First scored token, after BOS and any prompt.
    pub start: usize,
}

#[derive(Debug, Clone)]
pub struct Qwen35Tokenizer {
    byte_ids: [i32; 256],
    ranks: HashMap<(i32, i32), (usize, i32)>,
    added: Vec<(String, i32)>,
    prefixes: [Tokens; 3],
    suffixes: [Tokens; 3],
}

impl Qwen35Tokenizer {
    pub fn new(metadata: &[u8], vocab: u32) -> Result<Self> {
        let root = parse(metadata)?;
        require(
            root["regex"] == QWEN35_REGEX,
            "unsupported Qwen3.5 tokenizer regex",
        )?;
        let bos: i32 = field(&root, "bos")?;
        let added: HashMap<String, i32> = field(&root, "added")?;
        require(
            root["schema"].as_u64() == Some(1)
                && bos >= 256
                && (bos as u32) < vocab
                && added.get("<|endoftext|>") == Some(&bos),
            "invalid Qwen3.5 tokenizer",
        )?;
        let byte_ids: [i32; 256] = field::<Tokens>(&root, "byteIDs")?
            .try_into()
            .map_err(|_| pack_error("invalid Qwen byte alphabet length"))?;
        require(
            byte_ids.iter().all(|id| (0..bos).contains(id))
                && byte_ids.iter().collect::<HashSet<_>>().len() == 256,
            "invalid Qwen byte alphabet",
        )?;
        let mut added: Vec<_> = added.into_iter().collect();
        require(
            added
                .iter()
                .all(|(key, id)| key.starts_with('<') && *id >= bos && (*id as u32) < vocab),
            "invalid Qwen special token",
        )?;
        added.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        let data = STANDARD_NO_PAD
            .decode(
                root["merges"]
                    .as_str()
                    .ok_or_else(|| pack_error("missing Qwen merge table"))?,
            )
            .map_err(|_| pack_error("malformed Base64 merge data"))?;
        require(
            data.len() % 12 == 0
                && (vocab != 248320 || (bos == 248044 && data.len() == 247587 * 12)),
            "incomplete Qwen merge table",
        )?;
        let mut ranks = HashMap::with_capacity(data.len() / 12);
        for (rank, entry) in data.chunks(12).enumerate() {
            let read =
                |i: usize| i32::from_le_bytes([entry[i], entry[i + 1], entry[i + 2], entry[i + 3]]);
            let (a, b, c) = (read(0), read(4), read(8));
            require(
                [a, b, c].into_iter().all(|id| (0..bos).contains(&id))
                    && ranks.insert((a, b), (rank, c)).is_none(),
                "invalid or repeated Qwen merge",
            )?;
        }
        let mut tokenizer = Self {
            byte_ids,
            ranks,
            added,
            prefixes: Default::default(),
            suffixes: Default::default(),
        };
        for (index, (prefix, suffix)) in [("", ""), ("\n", "."), ("The person said: \"", ".\"")]
            .into_iter()
            .enumerate()
        {
            let mut prompt = vec![bos];
            prompt.extend(tokenizer.encode(prefix));
            tokenizer.prefixes[index] = prompt;
            tokenizer.suffixes[index] = tokenizer.encode(suffix);
        }
        Ok(tokenizer)
    }

    /// Ordered alternatives of QWEN35_REGEX including whitespace lookahead.
    pub fn split_nfc(text: &str) -> Words {
        Self::split_pieces(text, false)
    }

    /// cl100k treats combining marks separately and groups up to three digits.
    pub fn split_pieces(text: &str, cl100k: bool) -> Words {
        let cp = if cl100k {
            text.chars().collect()
        } else {
            pack_nfc(text)
        };
        let is_letter = if cl100k { letter } else { letter_or_mark };
        let n = cp.len();
        let punctuation = |i| {
            cp.get(i)
                .is_some_and(|&c: &char| !c.is_whitespace() && !is_letter(c) && !number(c))
        };
        let mut pieces = Vec::new();
        let mut i = 0;
        while i < n {
            let start = i;
            if let Some(len) = contraction(&cp[i..]) {
                i += len;
            } else if is_letter(cp[i])
                || (!newline(cp[i]) && !number(cp[i]) && i + 1 < n && is_letter(cp[i + 1]))
            {
                i += 1;
                while i < n && is_letter(cp[i]) {
                    i += 1;
                }
            } else if number(cp[i]) {
                i += 1;
                while cl100k && i < n && i - start < 3 && number(cp[i]) {
                    i += 1;
                }
            } else if punctuation(i) || (cp[i] == ' ' && punctuation(i + 1)) {
                if cp[i] == ' ' {
                    i += 1;
                }
                while punctuation(i) {
                    i += 1;
                }
                while i < n && newline(cp[i]) {
                    i += 1;
                }
            } else {
                let mut last_line = None;
                while i < n && cp[i].is_whitespace() {
                    if newline(cp[i]) {
                        last_line = Some(i + 1);
                    }
                    i += 1;
                }
                if let Some(line) = last_line {
                    i = line;
                } else if i < n && i - start > 1 {
                    i -= 1;
                }
            }
            pieces.push(cp[start..i].iter().collect());
        }
        pieces
    }

    fn merge(&self, bytes: impl Iterator<Item = u8>, ids: &mut Tokens) {
        let begin = ids.len();
        ids.extend(bytes.map(|b| self.byte_ids[b as usize]));
        while ids.len() > begin + 1 {
            let mut best = (usize::MAX, i32::MAX);
            let mut at = begin;
            for i in begin..ids.len() - 1 {
                if let Some(&entry) = self.ranks.get(&(ids[i], ids[i + 1])) {
                    // Strict comparison preserves the leftmost equal-rank pair.
                    if entry < best {
                        best = entry;
                        at = i;
                    }
                }
            }
            if best.0 == usize::MAX {
                break;
            }
            ids[at] = best.1;
            ids.remove(at + 1);
        }
    }

    pub fn encode(&self, text: &str) -> Tokens {
        let mut ids = Vec::with_capacity(text.len());
        let ordinary = |s: &str, ids: &mut Tokens| {
            for piece in Self::split_nfc(s) {
                self.merge(piece.bytes(), ids);
            }
        };
        let mut start = 0;
        for (i, _) in text.match_indices('<') {
            if i < start {
                continue;
            }
            if let Some((token, id)) = self.added.iter().find(|(t, _)| text[i..].starts_with(t)) {
                ordinary(&text[start..i], &mut ids);
                ids.push(*id);
                start = i + token.len();
            }
        }
        ordinary(&text[start..], &mut ids);
        ids
    }

    /// Scan normalized benchmark text directly into a caller-owned buffer.
    /// With candidate.len() spare slots this path performs no allocation.
    pub fn normalized(&self, candidate: &str, capitalized: bool, ids: &mut Tokens) -> bool {
        let s = candidate.as_bytes();
        if s.first() == Some(&b' ')
            || s.last() == Some(&b' ')
            || s.iter().enumerate().any(|(i, &b)| match b {
                b' ' => i == 0 || s[i - 1] == b' ',
                b'\'' | b'-' | b'a'..=b'z' => false,
                _ => true,
            })
        {
            return false;
        }
        let byte = |i: usize| {
            let b = s[i];
            if capitalized
                && (i == 0
                    || (b == b'i'
                        && !s[i - 1].is_ascii_alphabetic()
                        && !s.get(i + 1).is_some_and(u8::is_ascii_alphabetic)))
            {
                b.to_ascii_uppercase()
            } else {
                b
            }
        };
        let mut i = 0;
        while i < s.len() {
            let begin = i;
            if let Some(n) = contraction(&s[i..]) {
                i += n;
            } else if s[i].is_ascii_alphabetic()
                || s.get(i + 1).is_some_and(u8::is_ascii_alphabetic)
            {
                i += 1;
                while i < s.len() && s[i].is_ascii_alphabetic() {
                    i += 1;
                }
            } else {
                if s[i] == b' ' {
                    i += 1;
                }
                while i < s.len() && s[i] != b' ' && !s[i].is_ascii_alphabetic() {
                    i += 1;
                }
            }
            self.merge((begin..i).map(byte), ids);
        }
        true
    }

    pub fn sequence(&self, candidate: &str, format: Qwen35Format) -> Qwen35Sequence {
        let i = format as usize;
        let start = self.prefixes[i].len();
        let mut ids = Vec::with_capacity(start + candidate.len() + self.suffixes[i].len());
        ids.extend_from_slice(&self.prefixes[i]);
        if !self.normalized(candidate, format != Qwen35Format::RawLower, &mut ids) {
            return self.unicode_sequence(candidate, format);
        }
        ids.extend_from_slice(&self.suffixes[i]);
        Qwen35Sequence { ids, start }
    }

    pub fn unicode_sequence(&self, candidate: &str, format: Qwen35Format) -> Qwen35Sequence {
        let index = format as usize;
        let mut ids = self.prefixes[index].clone();
        let start = ids.len();
        if format == Qwen35Format::RawLower || candidate.is_empty() {
            ids.extend(self.encode(candidate));
        } else {
            let mut chars: Vec<char> = candidate.chars().collect();
            for i in 0..chars.len() {
                if chars[i] == 'i'
                    && (i == 0 || !word(chars[i - 1]))
                    && (i + 1 == chars.len() || !word(chars[i + 1]))
                {
                    chars[i] = 'I';
                }
            }
            ids.extend(self.encode(&capitalize_first(&chars)));
        }
        ids.extend_from_slice(&self.suffixes[index]);
        Qwen35Sequence { ids, start }
    }
}
