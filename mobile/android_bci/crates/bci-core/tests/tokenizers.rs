#![forbid(unsafe_code)]
use base64::{engine::general_purpose::STANDARD, Engine};
use bci_core::{sha256, tokenizer::*, Qwen35Format::*};
use serde_json::{json, Value};

fn metadata() -> Value {
    let merges: Vec<u8> = [
        [97i32, 97, 256],
        [256, 97, 257],
        [97, 256, 258],
        [32, 97, 259],
        [32, 65, 260],
    ]
    .into_iter()
    .flatten()
    .flat_map(i32::to_le_bytes)
    .collect();
    json!({"regex":QWEN35_REGEX,"schema":1,"bos":300,"added":{"<|endoftext|>":300,"<|special|>":301,
        "<|special|>!x":302},"byteIDs":(0..256).collect::<Vec<_>>(),"merges":STANDARD.encode(merges)})
}

#[test]
fn whisper_cleanup_and_split_utf8() {
    let metadata = b"{}";
    let header = json!({"prefix_tokens":[4],"suppress_tokens":[],"begin_suppress_tokens":[],
        "eos_id":3,"wait_id":5,"tokenizer_sha256":sha256(metadata)});
    let mut table = header.to_string().into_bytes();
    table.push(0);
    for part in [
        b"a . b ? c ! d , e ' f do n't I 'm he 's I 've we 're" as &[u8],
        b"\xc3",
        b"\xa9",
    ] {
        table.extend((part.len() as u16).to_le_bytes());
        table.extend(part);
    }
    let tok = WhisperTokenizer::load(metadata, &table, 6, true).unwrap();
    assert_eq!(
        tok.text(&[0]).unwrap(),
        "a. b? c! d, e'f don't I'm he's I've we're"
    );
    assert_eq!(tok.text(&[1, 2]).unwrap(), "é");
    assert_eq!(tok.text(&[1]).unwrap(), "�");
    assert!(tok.text(&[-1]).is_err());
    assert!(WhisperTokenizer::load(b"bad", &table, 6, true).is_err());
    table.pop();
    assert!(WhisperTokenizer::load(metadata, &table, 6, true).is_err());
    assert_eq!(
        normalized_words("I 'M  Foo--BAR- 42-Báz a\tb !"),
        ["i'm", "foobar", "-bz", "ab"]
    );
}

#[test]
fn whisper_bytelevel_metadata_and_bad_ids() {
    let mut m = json!({"prefix_tokens":[3],"suppress_tokens":[],"begin_suppress_tokens":[],"eos_id":2,
        "tokenizer":{"decoder":{"type":"ByteLevel"},"model":{"vocab":{"Ġhi":0,"!":1}}}});
    let read = |m: &Value| WhisperTokenizer::load(m.to_string().as_bytes(), &[], 4, false);
    assert_eq!(read(&m).unwrap().text(&[0, 1]).unwrap(), " hi!");
    m["tokenizer"]["model"]["vocab"]["!"] = json!(0);
    assert!(read(&m).is_err());
    m["tokenizer"]["model"]["vocab"]["!"] = json!(1);
    m["suppress_tokens"] = json!([-1]);
    assert!(read(&m).is_err());
}

#[test]
fn qwen_ordered_alternatives_marks_numbers_nfc_and_ties() {
    let q = Qwen35Tokenizer::new(metadata().to_string().as_bytes(), 320).unwrap();
    assert_eq!(q.encode("aaa"), [257]);
    assert_eq!(q.encode("aaaa"), [256, 256]);
    assert_eq!(q.encode("<|special|>!"), [301, 33]);
    assert_eq!(q.encode("<|special|>!x"), [302]);
    assert_eq!(q.encode("e\u{301}"), q.encode("é"));
    assert_eq!(
        Qwen35Tokenizer::split_nfc("q\u{301}b \u{915}\u{93e}c x\u{20dd}z!!\u{301}y"),
        [
            "q\u{301}b",
            " \u{915}\u{93e}c",
            " x\u{20dd}z",
            "!!",
            "\u{301}y"
        ]
    );
    assert_eq!(
        Qwen35Tokenizer::split_nfc("I'M we'll they've IT'S she'd can't you're"),
        [
            "I", "'M", " we", "'ll", " they", "'ve", " IT", "'S", " she", "'d", " can", "'t",
            " you", "'re"
        ]
    );
    assert_eq!(
        Qwen35Tokenizer::split_nfc("a  b\n  café ١٢Ⅲ,!\r\n\t中  "),
        ["a", " ", " b", "\n", " ", " café", " ", "١", "٢", "Ⅲ", ",!\r\n", "\t中", "  "]
    );
}

#[test]
fn qwen_ascii_fast_path_matches_unicode_and_reuses_output() {
    let q = Qwen35Tokenizer::new(metadata().to_string().as_bytes(), 320).unwrap();
    let mut out = Vec::with_capacity(40);
    let ptr = out.as_ptr();
    assert!(q.normalized("a aaaa isn't -- x", true, &mut out));
    assert_eq!(ptr, out.as_ptr());
    let before = out.clone();
    assert!(!q.normalized("bad input 🙂", true, &mut out));
    assert_eq!(before, out);
    for format in [RawLower, SentPeriod, SpokenPrompt] {
        for text in [
            "",
            "i'm here",
            "yes i can",
            "a aaaa isn't -- x",
            "you're i-i i",
            "'i",
            "a--b",
            "--",
            "  spaces",
            "École",
            "ß ist",
            "Ⅲi i_ä",
        ] {
            assert_eq!(
                q.sequence(text, format),
                q.unicode_sequence(text, format),
                "{text:?}"
            );
        }
    }
    assert_eq!(
        q.sequence("i go", SentPeriod),
        Qwen35Sequence {
            start: 2,
            ids: vec![300, 10, 73, 32, 103, 111, 46]
        }
    );
    let spoken = q.sequence("i can", SpokenPrompt);
    assert_eq!(spoken.ids[spoken.start], 73);
    assert!(spoken.ids.ends_with(&[46, 34]));
}

#[test]
fn qwen_rejects_unsupported_patterns_and_corrupt_merges() {
    for (k, value) in [
        ("regex", json!("\\p{L}+")),
        ("merges", json!("!")),
        ("byteIDs", json!([])),
    ] {
        let mut obj = metadata();
        obj[k] = value;
        assert!(Qwen35Tokenizer::new(obj.to_string().as_bytes(), 320).is_err());
    }
    let mut obj = metadata();
    obj.as_object_mut().unwrap().remove("regex");
    assert!(Qwen35Tokenizer::new(obj.to_string().as_bytes(), 320).is_err());
}

#[test]
fn qwen_uses_the_native_unicode_version_for_casing_and_composition() {
    let q = Qwen35Tokenizer::new(metadata().to_string().as_bytes(), 320).unwrap();
    // Later Unicode tables add a capital for U+0277 and give U+1DF95 an
    // expansion to SS. Neither change belongs to the native pack.
    for (raw, expected) in [
        ("\u{0277}", "\u{0277}"),
        ("\u{1DF95}", "\u{1DF95}"),
        ("ß", "SS"),
        ("é", "É"),
    ] {
        for format in [SentPeriod, SpokenPrompt] {
            let seq = q.sequence(raw, format);
            let body = q.encode(expected);
            assert_eq!(&seq.ids[seq.start..seq.start + body.len()], body);
        }
    }
    // U+05C8 was unassigned in Unicode 16, so it blocks A + ring
    // composition. Later combining classes must not reorder across it.
    let blocked = "A\u{05C8}\u{030a}";
    assert_eq!(Qwen35Tokenizer::split_nfc(blocked).concat(), blocked);
    assert_eq!(Qwen35Tokenizer::split_nfc("A\u{030a}").concat(), "Å");
}

#[test]
fn truecase_is_whole_word_longest_first_and_preserves_possessives() {
    use bci_core::{candidate_words, normalized_words, truecase_for_lm};
    let lexicon = [
        "Dr.",
        "Dr. Patel",
        "San Jose",
        "San Jose State",
        "Tylenol",
        "Molin",
        "iTV",
        "McDonald",
        "Ok",
    ]
    .map(String::from);
    assert_eq!(
        truecase_for_lm(
            "dr patel called MOLIN from SAN JOSE state on monday, ok? tylenol and itv",
            &lexicon
        ),
        "Dr. Patel called Molin from San Jose State on Monday, Ok? Tylenol and iTV"
    );
    assert_eq!(
        truecase_for_lm(
            "dr. patel's american's (chinese) TV! mcdonald’s drake mondayish new yorker",
            &lexicon
        ),
        "Dr. Patel's American's (Chinese) TV! McDonald’s drake mondayish new yorker"
    );
    assert_eq!(
        truecase_for_lm(
            "i'm in new york, san francisco or los angeles.  usa uk covid tv ok 123",
            &[]
        ),
        "I'm in New York, San Francisco or Los Angeles.  USA UK COVID TV OK 123"
    );
    assert_eq!(
        truecase_for_lm(
            "god jesus monday tuesday wednesday thursday friday saturday sunday",
            &[]
        ),
        "God Jesus Monday Tuesday Wednesday Thursday Friday Saturday Sunday"
    );
    assert_eq!(
        truecase_for_lm(
            "january february march april may june july august september october november december",
            &[]
        ),
        "January February March April May June July August September October November December"
    );
    assert_eq!(truecase_for_lm("north america texas california chicago boston german spanish french english christmas thanksgiving mr mrs ms", &[]),
        "north America Texas California Chicago Boston German Spanish French English Christmas Thanksgiving Mr. Mrs. Ms.");
    let raw = "Tylenol 500mg at 9 on 12-10";
    assert_eq!(
        candidate_words(raw, true),
        ["tylenol", "500mg", "at", "9", "on", "12-10"]
    );
    assert_eq!(candidate_words(raw, false), normalized_words(raw));
    assert_eq!(normalized_words(raw), ["tylenol", "mg", "at", "on", "-"]);
}

#[test]
fn truecase_honors_explicit_possessives_and_sentence_boundaries() {
    use bci_core::truecase_for_lm;
    let names = ["McDonald's", "O'Neill", "Dr. O'Neill", "McDonald's Plaza"].map(String::from);
    assert_eq!(
        truecase_for_lm(
            "mcdonald's mcdonald's plaza and dr. o’neill's patient",
            &names
        ),
        "McDonald's McDonald's Plaza and Dr. O'Neill's patient"
    );
    assert_eq!(
        truecase_for_lm("new. york san, francisco san jose", &names),
        "new. york san, francisco san jose"
    );
    assert_eq!(
        truecase_for_lm("mon.day american’s americanized", &[]),
        "mon.day American’s americanized"
    );
}
