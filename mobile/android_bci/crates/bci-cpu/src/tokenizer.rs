use crate::pack::{field, parse, sha};
use crate::{bad_pack, ensure_pack, Qwen35Format, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use std::collections::{HashMap, HashSet};
use unicode_general_category::{get_general_category, GeneralCategory as Category};
use unicode_normalization::UnicodeNormalization;

pub(crate) struct WhisperTokenizer {
    pub prefix: Vec<i32>,
    pub eos: i32,
    pub wait: i32,
    pub suppress: Vec<i32>,
    pub begin_suppress: Vec<i32>,
    pieces: Vec<Vec<u8>>,
}

impl WhisperTokenizer {
    pub fn load(meta: &[u8], table: &[u8], vocab: u32, live: bool) -> Result<Self> {
        let (root, mut bytes) = if table.is_empty() {
            let obj = parse(meta)?;
            ensure_pack(
                obj["tokenizer"]["decoder"]["type"] == "ByteLevel",
                "Expected ByteLevel tokenizer",
            )?;
            (obj, &[][..])
        } else {
            let n = table
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| bad_pack("Whisper byte decoder has no header"))?;
            let obj = parse(&table[..n])?;
            ensure_pack(
                obj["tokenizer_sha256"] == sha(meta),
                "Whisper lexicon and metadata disagree",
            )?;
            (obj, &table[n + 1..])
        };
        let eos: i32 = field(&root, "eos_id")?;
        let wait = if root.get("wait_id").is_some() {
            field(&root, "wait_id")?
        } else {
            -1
        };
        let prefix: Vec<i32> = field(&root, "prefix_tokens")?;
        let suppress: Vec<i32> = field(&root, "suppress_tokens")?;
        let begin_suppress: Vec<i32> = field(&root, "begin_suppress_tokens")?;
        ensure_pack(
            eos > 0
                && eos < vocab as i32
                && !prefix.is_empty()
                && if live {
                    wait > eos && wait < vocab as i32
                } else {
                    wait == -1
                },
            "Invalid Whisper EOS, WAIT or prefix",
        )?;
        ensure_pack(
            prefix
                .iter()
                .chain(&suppress)
                .chain(&begin_suppress)
                .all(|&id| (0..vocab as i32).contains(&id)),
            "Whisper token outside vocabulary",
        )?;
        let mut pieces = vec![Vec::new(); vocab as usize];
        if !table.is_empty() {
            for piece in &mut pieces[..eos as usize] {
                ensure_pack(bytes.len() >= 2, "Truncated Whisper byte decoder")?;
                let n = u16::from_le_bytes([bytes[0], bytes[1]]) as usize;
                ensure_pack(n > 0 && n <= bytes.len() - 2, "Invalid Whisper byte piece")?;
                piece.extend_from_slice(&bytes[2..2 + n]);
                bytes = &bytes[n + 2..];
            }
            ensure_pack(bytes.is_empty(), "Unexpected Whisper byte table suffix")?;
        } else {
            // ByteLevel maps unprintable bytes to consecutive code points >= 256.
            let mut inverse = HashMap::new();
            let mut escaped = 256;
            for byte in 0..=u8::MAX {
                let cp = match byte {
                    33..=126 | 161..=172 | 174..=255 => byte as u32,
                    _ => {
                        escaped += 1;
                        escaped - 1
                    }
                };
                inverse.insert(cp, byte);
            }
            let entries = root["tokenizer"]["model"]["vocab"]
                .as_object()
                .ok_or_else(|| bad_pack("No Whisper vocabulary"))?;
            for (piece, token) in entries {
                let id = token
                    .as_u64()
                    .filter(|&v| v <= u32::MAX as u64)
                    .ok_or_else(|| bad_pack("Invalid Whisper ID"))?
                    as usize;
                if id >= eos as usize {
                    continue;
                }
                ensure_pack(
                    !piece.is_empty() && pieces[id].is_empty(),
                    "Invalid or duplicate Whisper piece",
                )?;
                for c in piece.chars() {
                    pieces[id].push(
                        *inverse
                            .get(&(c as u32))
                            .ok_or_else(|| bad_pack("Unknown ByteLevel symbol"))?,
                    );
                }
            }
            ensure_pack(
                pieces[..eos as usize].iter().all(|p| !p.is_empty()),
                "Incomplete Whisper vocabulary",
            )?;
        }
        Ok(Self {
            prefix,
            eos,
            wait,
            suppress,
            begin_suppress,
            pieces,
        })
    }

    pub fn text(&self, ids: &[i32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(&self.pieces[id as usize]);
        }
        // Repair after concatenation: a multi-byte character may span tokens.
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
            if text.contains(from) {
                text = text.replace(from, to);
            }
        }
        text
    }
}

pub(crate) const SPLIT: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|",
    r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);

fn letter(c: char) -> bool {
    matches!(
        get_general_category(c),
        Category::UppercaseLetter
            | Category::LowercaseLetter
            | Category::TitlecaseLetter
            | Category::ModifierLetter
            | Category::OtherLetter
    )
}
fn letter_or_mark(c: char) -> bool {
    letter(c)
        || matches!(
            get_general_category(c),
            Category::NonspacingMark | Category::SpacingMark | Category::EnclosingMark
        )
}
fn number(c: char) -> bool {
    matches!(
        get_general_category(c),
        Category::DecimalNumber | Category::LetterNumber | Category::OtherNumber
    )
}
fn newline(c: char) -> bool {
    matches!(c, '\r' | '\n')
}

fn contraction(c: &[char]) -> usize {
    if c.first() != Some(&'\'') || c.len() < 2 {
        return 0;
    }
    let next = c[1].to_ascii_lowercase();
    if matches!(next, 's' | 't' | 'm' | 'd') {
        return 2;
    }
    if c.len() >= 3
        && matches!(
            (next, c[2].to_ascii_lowercase()),
            ('r' | 'v', 'e') | ('l', 'l')
        )
    {
        3
    } else {
        0
    }
}

// Consume alternatives in the exact Split order. In particular the last
// space in a run may attach to the next word, and marks survive NFC.
fn split_nfc(text: &str, mut emit: impl FnMut(&str)) {
    let cp: Vec<_> = text.nfc().collect();
    let n = cp.len();
    let punctuation =
        |j: usize| j < n && !cp[j].is_whitespace() && !letter_or_mark(cp[j]) && !number(cp[j]);
    let mut piece = String::new();
    let mut i = 0;
    while i < n {
        let start = i;
        let len = contraction(&cp[i..]);
        if len > 0 {
            i += len;
        } else if letter_or_mark(cp[i])
            || (!newline(cp[i]) && !number(cp[i]) && i + 1 < n && letter_or_mark(cp[i + 1]))
        {
            i += 1;
            while i < n && letter_or_mark(cp[i]) {
                i += 1;
            }
        } else if number(cp[i]) {
            i += 1;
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
            if let Some(end) = last_line {
                i = end;
            } else if i < n && i - start > 1 {
                i -= 1;
            }
        }
        piece.clear();
        piece.extend(&cp[start..i]);
        emit(&piece);
    }
}

pub(crate) struct QwenTokenizer {
    olmo: bool,
    bytes: Vec<i32>,
    specials: Vec<(String, i32)>,
    ranks: HashMap<(i32, i32), (usize, i32)>,
    prefixes: [Vec<i32>; 3],
    suffixes: [Vec<i32>; 3],
}

impl QwenTokenizer {
    pub fn load(meta: &[u8], vocab: u32) -> Result<Self> {
        let root = parse(meta)?;
        let olmo = vocab == 100352;
        let bos: i32 = field(&root, "bos")?;
        ensure_pack(
            root["regex"]
                == (if olmo {
                    bci_core::olmo2::PATTERN
                } else {
                    SPLIT
                })
                && root["schema"] == 1
                && (256..vocab as i32).contains(&bos)
                && root["added"]["<|endoftext|>"] == bos,
            "Unsupported Qwen3.5 tokenizer or Split pattern",
        )?;
        let bytes: Vec<i32> = field(&root, "byteIDs")?;
        ensure_pack(
            bytes.len() == 256
                && bytes.iter().collect::<HashSet<_>>().len() == 256
                && bytes.iter().all(|v| (0..bos).contains(v)),
            "Invalid Qwen byte alphabet",
        )?;
        let mut specials: Vec<_> = field::<HashMap<String, i32>>(&root, "added")?
            .into_iter()
            .collect();
        ensure_pack(
            specials.iter().all(|(key, id)| {
                if olmo {
                    !key.is_empty() && (100256..100352).contains(id)
                } else {
                    key.starts_with('<') && (bos..vocab as i32).contains(id)
                }
            }),
            "Invalid Qwen special token",
        )?;
        specials.sort_by_key(|(token, _)| std::cmp::Reverse(token.len()));
        let encoded = root["merges"]
            .as_str()
            .ok_or_else(|| bad_pack("Missing Qwen merges"))?;
        let data = STANDARD
            .decode(encoded)
            .map_err(|_| bad_pack("Malformed Base64 merge data"))?;
        ensure_pack(
            data.len() % 12 == 0
                && (!olmo || (bos == 100257 && data.len() == 1200000))
                && (vocab != 248320 || (bos == 248044 && data.len() == 247587 * 12)),
            "Incomplete Qwen merge table",
        )?;
        let mut ranks = HashMap::with_capacity(data.len() / 12);
        for (rank, chunk) in data.chunks(12).enumerate() {
            let id = |i| i32::from_le_bytes(chunk[i..i + 4].try_into().unwrap());
            let (a, b, c) = (id(0), id(4), id(8));
            ensure_pack(
                [a, b, c].iter().all(|v| (0..bos).contains(v))
                    && ranks.insert((a, b), (rank, c)).is_none(),
                "Invalid Qwen merge",
            )?;
        }
        let mut this = Self {
            olmo,
            bytes,
            specials,
            ranks,
            prefixes: Default::default(),
            suffixes: Default::default(),
        };
        for (i, (p, s)) in [
            ("", ""),
            (if olmo { "" } else { "\n" }, "."),
            ("The person said: \"", ".\""),
        ]
        .into_iter()
        .enumerate()
        {
            let mut prefix = vec![bos];
            this.encode(p, &mut prefix);
            this.prefixes[i] = prefix;
            let mut suffix = Vec::new();
            this.encode(s, &mut suffix);
            this.suffixes[i] = suffix;
        }
        Ok(this)
    }

    fn merge(&self, piece: &str, ids: &mut Vec<i32>) {
        let start = ids.len();
        ids.extend(piece.bytes().map(|b| self.bytes[b as usize]));
        loop {
            let best = ids[start..]
                .windows(2)
                .enumerate()
                .filter_map(|(i, pair)| {
                    self.ranks
                        .get(&(pair[0], pair[1]))
                        .map(|&(rank, id)| (rank, start + i, id))
                })
                .min();
            let Some((_, at, token)) = best else {
                break;
            };
            ids[at] = token;
            ids.remove(at + 1);
        }
    }

    fn ordinary(&self, text: &str, ids: &mut Vec<i32>) {
        if self.olmo {
            for piece in bci_core::Qwen35Tokenizer::split_pieces(text, true) {
                self.merge(&piece, ids);
            }
        } else {
            split_nfc(text, |piece| self.merge(piece, ids));
        }
    }

    fn encode(&self, text: &str, ids: &mut Vec<i32>) {
        let mut start = 0;
        for (i, _) in text.match_indices(['<', '|']) {
            if i < start {
                continue;
            }
            if let Some((s, token)) = self.specials.iter().find(|(s, _)| text[i..].starts_with(s)) {
                self.ordinary(&text[start..i], ids);
                ids.push(*token);
                start = i + s.len();
            }
        }
        self.ordinary(&text[start..], ids);
    }

    pub fn prefix_tokens(&self, format: Qwen35Format) -> &[i32] {
        &self.prefixes[format as usize]
    }

    pub fn conversation_tokens(&self, turns: &[String], format: Qwen35Format) -> Vec<i32> {
        let mut context = Vec::new();
        for text in turns.iter().filter(|s| !s.trim().is_empty()) {
            let (tokens, _) = self.sequence(text, format, true);
            context.extend_from_slice(&tokens[1..]); // exactly one BOS per conversation
            if self.olmo || format != Qwen35Format::SentPeriod {
                self.encode("\n", &mut context);
            }
        }
        context.drain(..context.len().saturating_sub(128));
        context
    }

    /// Encode punctuation independently of the candidate, just as for the
    /// ordinary suffix. A closing quotation mark may be in the same BPE.
    pub fn suffix(&self, format: Qwen35Format) -> &[i32] {
        &self.suffixes[format as usize]
    }
    pub fn question_suffix(&self, format: Qwen35Format) -> Vec<i32> {
        let mut ids = Vec::new();
        self.encode(
            if format == Qwen35Format::SpokenPrompt {
                "?\""
            } else {
                "?"
            },
            &mut ids,
        );
        ids
    }

    pub fn sequence(
        &self,
        text: &str,
        format: Qwen35Format,
        include_suffix: bool,
    ) -> (Vec<i32>, usize) {
        let i = format as usize;
        let mut ids = self.prefixes[i].clone();
        let start = ids.len();
        if self.olmo {
            let text = text.trim();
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
            return (ids, start);
        }
        if format == Qwen35Format::RawLower || text.is_empty() {
            self.encode(text, &mut ids);
        } else {
            let mut cp: Vec<_> = text.chars().collect();
            let word = |c: char| c == '_' || letter(c) || number(c);
            for j in 0..cp.len() {
                if cp[j] == 'i'
                    && (j == 0 || !word(cp[j - 1]))
                    && (j + 1 == cp.len() || !word(cp[j + 1]))
                {
                    cp[j] = 'I';
                }
            }
            let title: String = cp[0]
                .to_uppercase()
                .chain(cp[1..].iter().copied())
                .collect();
            self.encode(&title, &mut ids);
        }
        if include_suffix {
            ids.extend_from_slice(&self.suffixes[i]);
        }
        (ids, start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_level_vocabulary_without_a_compact_table() {
        let mut meta = serde_json::json!({
            "tokenizer": { "decoder":{"type":"ByteLevel"},
                "model":{"vocab":{"Ġ":0,"Ã":1,"©":2,"!":3,"<|endoftext|>":4}} },
            "prefix_tokens":[5],"suppress_tokens":[],"begin_suppress_tokens":[],"eos_id":4
        });
        let load = |obj: &serde_json::Value| {
            WhisperTokenizer::load(&serde_json::to_vec(obj).unwrap(), &[], 6, false)
        };
        let tok = load(&meta).unwrap();
        assert_eq!(tok.text(&[0, 1, 2, 3]), " é!");
        assert_eq!(tok.text(&[1]), "�");
        meta["tokenizer"]["model"]["vocab"]["©"] = 1.into();
        assert!(load(&meta).is_err());
    }

    #[test]
    fn byte_decoder_reassembles_utf8_and_cleans_spacing() {
        let meta = b"fixture";
        let mut table = serde_json::to_vec(&serde_json::json!({
            "tokenizer_sha256":sha(meta), "eos_id":4, "wait_id":5, "prefix_tokens":[6],
            "suppress_tokens":[], "begin_suppress_tokens":[3]
        }))
        .unwrap();
        table.push(0);
        for part in [b"caf\xc3".as_slice(), b"\xa9", b" !", b" 's"] {
            table.extend_from_slice(&(part.len() as u16).to_le_bytes());
            table.extend_from_slice(part);
        }
        let tok = WhisperTokenizer::load(meta, &table, 7, true).unwrap();
        assert_eq!(tok.text(&[0, 1, 3, 2]), "café's!");
        assert_eq!(tok.text(&[0]), "caf�");
        assert!(WhisperTokenizer::load(b"wrong", &table, 7, true).is_err());
        table.pop();
        assert!(WhisperTokenizer::load(meta, &table, 7, true).is_err());
    }

    #[test]
    fn unicode_split_normalization_special_tokens_and_bpe() {
        let mut pieces = Vec::new();
        split_nfc("i'm  x\u{301}y हिन्दी e\u{301} 23?!\r\n", |p| {
            pieces.push(p.to_string())
        });
        assert_eq!(
            pieces,
            [
                "i",
                "'m",
                " ",
                " x\u{301}y",
                " हिन्दी",
                " é",
                " ",
                "2",
                "3",
                "?!\r\n"
            ]
        );
        let merges: Vec<u8> = [204u32, 129, 256, 120, 256, 257, 257, 121, 258]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let spec = serde_json::to_vec(&serde_json::json!({
            "schema":1, "bos":318, "byteIDs":(0..256).collect::<Vec<_>>(), "regex":SPLIT,
            "merges":STANDARD.encode(merges), "added":{"<|endoftext|>":318, "<x>":319}
        }))
        .unwrap();
        let tok = QwenTokenizer::load(&spec, 320).unwrap();
        assert_eq!(
            tok.sequence("x\u{301}y<x>", Qwen35Format::RawLower, true),
            (vec![318, 258, 319], 1)
        );
        let (ids, start) = tok.sequence("i'm i", Qwen35Format::SpokenPrompt, true);
        assert_eq!(start, 19);
        assert_eq!(ids[start..], b"I'm I.\"".map(|v| v as i32));
        let (ids, start) = tok.sequence("ß i", Qwen35Format::SentPeriod, true);
        assert_eq!(ids[start..], b"SS I.".map(|v| v as i32));
    }
}
