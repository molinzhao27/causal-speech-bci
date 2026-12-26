#![forbid(unsafe_code)]
use super::ReplayOptions;
use crate::json::{array, field, optional, parse};
use crate::npz::{decode_floats, read_npy};
use crate::pack_io::require_val;
use crate::{invalid, pack_error, require, sha256, validate_spikes, Result};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

pub(super) const MIB: usize = 1024 * 1024;

fn read_file(path: &Path, limit: usize) -> Result<Vec<u8>> {
    let mut file = File::open(path)?;
    let metadata = file.metadata()?;
    let n = usize::try_from(metadata.len()).map_err(|_| invalid("invalid input file size"))?;
    require(
        metadata.is_file() && n > 0 && n <= limit,
        "invalid input file size",
    )?;
    let mut data = vec![0; n];
    file.read_exact(&mut data)?;
    Ok(data)
}
pub(super) fn relative_input(corpus: &Path, child: &str) -> Result<PathBuf> {
    let child = Path::new(child);
    require(
        !child.as_os_str().is_empty()
            && child.is_relative()
            && !child.as_os_str().as_encoded_bytes().contains(&0),
        "corpus references must be relative file names",
    )?;
    let corpus = corpus.canonicalize()?;
    let base = corpus
        .parent()
        .ok_or_else(|| invalid("corpus has no directory"))?;
    let path = base.join(child).canonicalize()?;
    require(
        path.starts_with(base) && path.is_file(),
        "recording is outside the corpus directory",
    )?;
    Ok(path)
}

pub fn read_corpus(path: &Path, expected: Option<&str>) -> Result<Value> {
    let root = parse(&read_file(path, 256 * MIB)?)?;
    let index = field::<String>(&root, "val_index_sha256")?;
    require_val(&field::<String>(&root, "split")?, &index, expected)?;
    for key in ["trials", "clips", "sequences"] {
        if root.get(key).is_none() {
            continue;
        }
        for row in array(&root, key)? {
            require(
                row.is_object()
                    && (row.get("split").is_none() || row["split"] == "val")
                    && (row.get("val_index_sha256").is_none()
                        || row["val_index_sha256"] == root["val_index_sha256"]),
                "non-validation row or index mismatch",
            )?;
        }
    }
    Ok(root)
}

pub(super) struct Trial<'a> {
    pub entry: &'a Value,
    pub id: &'a Value,
    pub bins: u32,
    pub day: i32,
    pub ids: Vec<i32>,
    pub reference: String,
    pub future: bool,
}
impl Trial<'_> {
    pub fn output(&self) -> Value {
        json!({"id":self.id,"num_bins":self.bins,"day":self.day})
    }
    pub fn recording(&self, path: &Path, channels: usize, future: bool) -> Result<Vec<f32>> {
        let key = if future {
            "future_spikes"
        } else if self.entry.get("spikes").is_some() {
            "spikes"
        } else {
            "spikes_file"
        };
        let count = channels
            .checked_mul(self.bins as usize)
            .filter(|&n| n <= 128 * MIB)
            .ok_or_else(|| invalid("recording exceeds size limit"))?;
        let value = &self.entry[key];
        let values = if let Some(child) = value.as_str() {
            let file = relative_input(path, child)?;
            let bytes = read_file(&file, count * 4 + MIB)?;
            if let Some(digest) = optional::<String>(self.entry, &format!("{key}_sha256"))? {
                require(sha256(&bytes) == digest, "recording SHA-256 mismatch")?;
            }
            if file.extension().is_some_and(|ext| ext == "npy") {
                let data = read_npy(&bytes)?;
                require(
                    data.shape == [self.bins as usize, channels],
                    "expected a [bins, channels] recording",
                )?;
                data.floats()?
            } else {
                let dtype = optional::<String>(self.entry, "dtype")?;
                let fp32 = match dtype.as_deref().unwrap_or("<f4") {
                    "<f4" | "float32" => true,
                    "<f2" | "float16" => false,
                    _ => return Err(invalid("unsupported recording dtype")),
                };
                decode_floats(&bytes, fp32)?
            }
        } else {
            let rows = array(self.entry, key)?;
            let sample = |v: &Value| {
                v.as_f64()
                    .map(|n| n as f32)
                    .ok_or_else(|| invalid("expected numeric spike"))
            };
            if rows.first().is_some_and(Value::is_array) {
                require(
                    rows.len() == self.bins as usize,
                    "invalid inline spike count",
                )?;
                let mut values = Vec::with_capacity(count);
                for row in rows {
                    let row = row
                        .as_array()
                        .filter(|v| v.len() == channels)
                        .ok_or_else(|| invalid("invalid inline spike width"))?;
                    for v in row {
                        values.push(sample(v)?);
                    }
                }
                values
            } else {
                require(rows.len() == count, "incorrectly sized trial")?;
                rows.iter().map(sample).collect::<Result<Vec<_>>>()?
            }
        };
        require(values.len() == count, "incorrectly sized trial")?;
        validate_spikes(&values)?;
        Ok(values)
    }
}

/// Preflight the full cohort before touching either backend. This also
/// catches day and revision mistakes in later rows before timed work starts.
pub(super) fn trials<'a>(
    root: &'a Value,
    options: &ReplayOptions,
    eligible: &[i32],
    offline: bool,
) -> Result<Vec<Trial<'a>>> {
    let entries = array(root, "trials")?;
    require(!entries.is_empty(), "empty validation cohort")?;
    let mut seen = HashSet::new();
    entries
        .iter()
        .map(|entry| {
            let id = entry
                .get("id")
                .or_else(|| entry.get("trial_id"))
                .ok_or_else(|| pack_error("missing trial ID"))?;
            require(
                (id.is_u64() || id.is_i64() || id.as_str().is_some_and(|v| !v.is_empty()))
                    && seen.insert(id.to_string()),
                "invalid or duplicate validation ID",
            )?;
            let bins = field::<u32>(
                entry,
                if entry.get("num_bins").is_some() {
                    "num_bins"
                } else {
                    "bins"
                },
            )?;
            let day = field::<i32>(entry, "day")?;
            require(
                (1..=MIB as u32).contains(&bins) && day >= -1,
                "invalid validation trial dimensions",
            )?;
            if !options.allow_unseen_days
                && (day < 0 || (!eligible.is_empty() && !eligible.contains(&day)))
            {
                return Err(invalid(format!(
                    "unseen recording day in validation cohort: {day}"
                )));
            }
            let future = !offline && options.probes_enabled() && entry.get("future_cuts").is_some();
            let ids = if future || options.probes.is_some() {
                let ids = field::<Vec<i32>>(entry, "decoder_input_ids")?;
                require(!ids.is_empty(), "forced probes require decoder_input_ids")?;
                ids
            } else {
                Vec::new()
            };
            let reference = match optional::<String>(entry, "reference")? {
                Some(v) => v,
                None => optional::<String>(entry, "ref")?.unwrap_or_default(),
            };
            Ok(Trial {
                entry,
                id,
                bins,
                day,
                ids,
                reference,
                future,
            })
        })
        .collect()
}

pub(super) fn token_budget(root: &Value, options: &ReplayOptions, fallback: u32) -> Result<u32> {
    let value = match options.max_tokens {
        Some(v) => v,
        None => optional::<u32>(root, "max_tokens")?.unwrap_or(fallback),
    };
    if !(1..=4096).contains(&value) {
        return Err(invalid("invalid token budget"));
    }
    Ok(value)
}
