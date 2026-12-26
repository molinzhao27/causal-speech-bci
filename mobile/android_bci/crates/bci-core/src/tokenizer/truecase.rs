//! Restore only known names. The search and WER vocabulary stays lowercase.
use std::collections::HashMap;

const NAMES: &str = "I Monday Tuesday Wednesday Thursday Friday Saturday Sunday \
January February March April May June July August September October November December \
America American Americans Canada Canadian Mexico Mexican Brazil Brazilian Europe European \
England English Britain British Scotland Scottish Ireland Irish France French Germany German \
Italy Italian Spain Spanish Portugal Portuguese Russia Russian China Chinese Japan Japanese \
India Indian Korea Korean Australia Australian Africa African Asia Asian Arabic Mandarin \
Texas California Chicago Boston London Paris Beijing Christmas Thanksgiving God Jesus \
COVID TV OK Dr. Mr. Mrs. Ms. USA UK";
const PHRASES: &[&str] = &[
    "United States",
    "United Kingdom",
    "New York",
    "San Francisco",
    "Los Angeles",
];

#[derive(Default, Debug)]
pub(crate) struct Truecaser {
    next: HashMap<String, Truecaser>,
    surface: Option<String>,
}

// Preserve byte positions into the original text. A possessive can be
// part of a registered name or a suffix on a name, e.g. McDonald's or
// American's. Prefer an exact registered name over a suffix fallback.
struct Stem {
    start: usize,
    end: usize,
    key: String,
    contraction: Option<(String, usize)>,
}

fn stems(text: &str) -> Vec<Stem> {
    let mut result = Vec::new();
    let mut remaining = text;
    while !remaining.is_empty() {
        remaining = remaining.trim_start_matches(|c: char| !c.is_alphanumeric());
        let start = text.len() - remaining.len();
        let n = remaining
            .find(|c: char| !c.is_alphanumeric() && !matches!(c, '_' | '-' | '\'' | '’' | '.'))
            .unwrap_or(remaining.len());
        let token = remaining[..n].trim_end_matches(['.', '\'', '’']);
        if token.is_empty() {
            break;
        }
        let key = |s: &str| s.replace('’', "'").to_lowercase();
        let contraction = token.rsplit_once(['\'', '’']).and_then(|(head, suffix)| {
            matches!(
                suffix.to_ascii_lowercase().as_str(),
                "s" | "d" | "m" | "re" | "ve" | "ll"
            )
            .then(|| (key(head), start + head.len()))
        });
        result.push(Stem {
            start,
            end: start + token.len(),
            key: key(token),
            contraction,
        });
        remaining = &remaining[n..];
    }
    result
}

impl Truecaser {
    pub(crate) fn new(lexicon: &[String]) -> Self {
        let mut root = Self::default();
        for phrase in NAMES
            .split_whitespace()
            .chain(PHRASES.iter().copied())
            .chain(lexicon.iter().map(|s| s.trim()))
        {
            let mut node = &mut root;
            let parts = stems(phrase);
            if parts.is_empty() {
                continue;
            }
            for word in parts {
                node = node.next.entry(word.key).or_default();
            }
            // User entries replace a built-in with the same normalized key.
            node.surface = Some(phrase.to_owned());
        }
        root
    }

    pub(crate) fn apply(&self, text: &str) -> String {
        let words = stems(text);
        let mut out = String::with_capacity(text.len());
        let (mut cursor, mut i) = (0, 0);
        while i < words.len() {
            let mut node = self;
            let mut best = None;
            for j in i..words.len() {
                if j > i {
                    let gap = &text[words[j - 1].end..words[j].start];
                    // Periods after titles belong to the title. A sentence
                    // boundary must not create a compound proper noun.
                    let title = node.surface.as_ref().is_some_and(|s| s.ends_with('.'));
                    if !(gap.trim().is_empty() || (title && gap.trim_end() == ".")) {
                        break;
                    }
                }
                if let Some((base, end)) = &words[j].contraction {
                    if let Some(surface) = node
                        .next
                        .get(base)
                        .and_then(|child| child.surface.as_deref())
                    {
                        best = Some((surface, j, *end));
                    }
                }
                let Some(child) = node.next.get(&words[j].key) else {
                    break;
                };
                node = child;
                if let Some(surface) = node.surface.as_deref() {
                    best = Some((surface, j, words[j].end));
                }
            }
            if let Some((surface, last, end)) = best {
                out.push_str(&text[cursor..words[i].start]);
                out.push_str(surface);
                cursor = end;
                if surface.ends_with('.') && text[cursor..].starts_with('.') {
                    cursor += 1;
                }
                i = last + 1;
            } else {
                i += 1;
            }
        }
        out.push_str(&text[cursor..]);
        out
    }
}

/// Match whole words, preferring the longest phrase and then user spelling.
/// This transformation is for LM conditioning only, independent of WER.
pub fn truecase_for_lm(text: &str, user_lexicon: &[String]) -> String {
    Truecaser::new(user_lexicon).apply(text)
}
