//! Bounded reader for the stored/DEFLATE NumPy archives used by speech packs.
//! NumPy writes ZIP64 placeholders in local headers even for small members.
use crate::{pack_error, Result};
use flate2::{Crc, Decompress, FlushDecompress, Status};
use half::f16;
use std::collections::HashMap;

pub(crate) struct Array {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}
pub(crate) type Archive = HashMap<String, Array>;
impl Array {
    pub fn floats(&self) -> Result<Vec<f32>> {
        floats(&self.data, self.dtype == "<f4")
    }
}
pub(crate) fn floats(bytes: &[u8], fp32: bool) -> Result<Vec<f32>> {
    let stride = if fp32 { 4 } else { 2 };
    if !bytes.chunks_exact(stride).remainder().is_empty() {
        return Err(pack_error("Truncated floating-point tensor"));
    }
    bytes
        .chunks_exact(stride)
        .map(|b| {
            let v = if fp32 {
                f32::from_le_bytes(b.try_into().unwrap())
            } else {
                f16::from_le_bytes(b.try_into().unwrap()).to_f32()
            };
            if !v.is_finite() {
                Err(pack_error("Nonfinite floating-point tensor"))
            } else {
                Ok(v)
            }
        })
        .collect()
}

fn slice(bytes: &[u8], pos: usize, n: usize) -> Result<&[u8]> {
    bytes
        .get(pos..)
        .and_then(|s| s.get(..n))
        .ok_or_else(|| pack_error("Truncated NumPy archive"))
}
fn short(b: &[u8], at: usize) -> Result<usize> {
    Ok(u16::from_le_bytes(slice(b, at, 2)?.try_into().unwrap()) as usize)
}
fn word(b: &[u8], at: usize) -> Result<usize> {
    Ok(u32::from_le_bytes(slice(b, at, 4)?.try_into().unwrap()) as usize)
}
fn wide(b: &[u8], at: usize) -> Result<usize> {
    usize::try_from(u64::from_le_bytes(slice(b, at, 8)?.try_into().unwrap()))
        .map_err(|_| pack_error("ZIP64 field overflow"))
}
fn field<'a>(s: &'a str, key: &str) -> Result<&'a str> {
    let a = format!("'{key}'");
    let b = format!("\"{key}\"");
    let mut found = s.match_indices(&a).chain(s.match_indices(&b));
    let (at, k) = found
        .next()
        .ok_or_else(|| pack_error("Missing NumPy field"))?;
    if found.next().is_some() {
        return Err(pack_error("Duplicate NumPy field"));
    }
    s[at + k.len()..]
        .trim_start()
        .strip_prefix(':')
        .map(str::trim_start)
        .ok_or_else(|| pack_error("Invalid NumPy header"))
}
fn npy(bytes: &[u8]) -> Result<Array> {
    if bytes.len() < 10
        || &bytes[..6] != b"\x93NUMPY"
        || !(1..=3).contains(&bytes[6])
        || bytes[7] != 0
    {
        return Err(pack_error("Invalid NumPy signature"));
    }
    let (start, n) = if bytes[6] == 1 {
        (10, short(bytes, 8)?)
    } else {
        (12, word(bytes, 8)?)
    };
    let header = std::str::from_utf8(slice(bytes, start, n)?)
        .map_err(|_| pack_error("Invalid NumPy header"))?;
    let data = &bytes[start + n..];
    let descr = field(header, "descr")?.as_bytes();
    if !field(header, "fortran_order")?.starts_with("False")
        || descr.len() < 5
        || !matches!(descr[0], b'\'' | b'"')
        || descr[0] != descr[4]
    {
        return Err(pack_error("Expected a row-major NumPy array"));
    }
    let (dtype, mut size) = match &descr[1..4] {
        b"<f4" => ("<f4", 4),
        b"<f2" => ("<f2", 2),
        b"|u1" => ("|u1", 1),
        _ => return Err(pack_error("Unsupported NumPy dtype")),
    };
    let dims = field(header, "shape")?
        .strip_prefix('(')
        .and_then(|s| s.split_once(')'))
        .ok_or_else(|| pack_error("Invalid NumPy shape"))?
        .0
        .trim();
    let mut shape = Vec::new();
    if !dims.is_empty() {
        for part in dims.strip_suffix(',').unwrap_or(dims).split(',') {
            let dim = part
                .trim()
                .parse::<usize>()
                .map_err(|_| pack_error("Invalid NumPy dimension"))?;
            if dim == 0 || dim > data.len() / size || shape.len() >= 16 {
                return Err(pack_error("Exceeded NumPy size limit"));
            }
            shape.push(dim);
            size *= dim;
        }
    }
    if size != data.len() {
        return Err(pack_error("Incorrect NumPy array extent"));
    }
    Ok(Array {
        dtype: dtype.into(),
        shape,
        data: data.to_vec(),
    })
}
fn directory(archive: &[u8]) -> Result<(usize, usize, usize)> {
    if archive.len() < 22 {
        return Err(pack_error("Missing ZIP footer"));
    }
    let last = archive.len() - 22;
    let mut end = (last.saturating_sub(65535)..=last)
        .rev()
        .find(|&i| {
            word(archive, i).ok() == Some(0x06054b50)
                && short(archive, i + 20).ok() == Some(last - i)
        })
        .ok_or_else(|| pack_error("Invalid ZIP footer"))?;
    if word(archive, end + 4)? != 0 || short(archive, end + 8)? != short(archive, end + 10)? {
        return Err(pack_error("Multi-disk ZIP unsupported"));
    }
    let mut count = short(archive, end + 10)?;
    let mut len = word(archive, end + 12)?;
    let mut pos = word(archive, end + 16)?;
    if end >= 20 && word(archive, end - 20)? == 0x07064b50 {
        let at = wide(archive, end - 12)?;
        let rec = slice(&archive[..end - 20], at, 56)?;
        if word(archive, end - 16)? != 0
            || word(archive, end - 4)? != 1
            || word(rec, 0)? != 0x06064b50
            || wide(rec, 4)? != end - 20 - at - 12
            || wide(rec, 16)? != 0
            || wide(rec, 24)? != wide(rec, 32)?
        {
            return Err(pack_error("Invalid ZIP64 directory"));
        }
        count = wide(rec, 32)?;
        len = wide(rec, 40)?;
        pos = wide(rec, 48)?;
        end = at;
    }
    if pos > end || len != end - pos || count > len / 46 || count > 65535 {
        return Err(pack_error("Invalid ZIP directory extent"));
    }
    Ok((count, pos, len))
}
fn expand(mut extra: &[u8], values: &mut [usize; 3]) -> Result<()> {
    if !values.contains(&0xffffffff) {
        return Ok(());
    }
    while !extra.is_empty() {
        let id = short(extra, 0)?;
        let n = short(extra, 2)?;
        let mut body = slice(extra, 4, n)?;
        if id == 1 {
            for v in values {
                if *v == 0xffffffff {
                    *v = wide(body, 0)?;
                    body = &body[8..];
                }
            }
            return Ok(());
        }
        extra = &extra[n + 4..];
    }
    Err(pack_error("Missing ZIP64 fields"))
}
pub(crate) fn read(archive: &[u8]) -> Result<Archive> {
    let (count, pos, len) = directory(archive)?;
    let mut entries = slice(archive, pos, len)?;
    let local = &archive[..pos];
    let mut total = 0;
    let mut result = HashMap::new();
    for _ in 0..count {
        if word(entries, 0)? != 0x02014b50 || short(entries, 34)? != 0 {
            return Err(pack_error("Invalid ZIP directory entry"));
        }
        let flags = short(entries, 8)?;
        let method = short(entries, 10)?;
        if flags & 1 != 0 || !matches!(method, 0 | 8) {
            return Err(pack_error("Unsupported ZIP encoding"));
        }
        let crc = word(entries, 16)?;
        let names = short(entries, 28)?;
        let extra = short(entries, 30)?;
        let comment = short(entries, 32)?;
        let name = slice(entries, 46, names)?;
        let key = std::str::from_utf8(name)
            .ok()
            .and_then(|s| s.strip_suffix(".npy"))
            .filter(|s| !s.is_empty() && !s.contains(['/', '\\', '\0']))
            .ok_or_else(|| pack_error("Invalid NPZ name"))?;
        let mut sizes = [word(entries, 24)?, word(entries, 20)?, word(entries, 42)?];
        expand(slice(entries, 46 + names, extra)?, &mut sizes)?;
        let [size, compressed, offset] = sizes;
        if size == 0
            || size > 512 << 20
            || compressed > u32::MAX as usize
            || total > (1 << 30) - size
        {
            return Err(pack_error("Oversized NumPy archive"));
        }
        total += size;
        entries = entries
            .get(46 + names + extra + comment..)
            .ok_or_else(|| pack_error("Invalid ZIP comment"))?;
        let record = slice(local, offset, 30)?;
        if word(record, 0)? != 0x04034b50
            || short(record, 6)? != flags
            || short(record, 8)? != method
            || slice(local, offset + 30, short(record, 26)?)? != name
        {
            return Err(pack_error("Inconsistent ZIP member metadata"));
        }
        let src = slice(local, offset + 30 + names + short(record, 28)?, compressed)?;
        let mut buf;
        let data = if method == 8 {
            buf = vec![0; size];
            let mut z = Decompress::new(false);
            if z.decompress(src, &mut buf, FlushDecompress::Finish).ok() != Some(Status::StreamEnd)
                || z.total_in() != compressed as u64
                || z.total_out() != size as u64
            {
                return Err(pack_error("Invalid DEFLATE member"));
            }
            &buf[..]
        } else {
            src
        };
        let mut check = Crc::new();
        check.update(data);
        if data.len() != size || check.sum() as usize != crc {
            return Err(pack_error("Invalid NumPy checksum or size"));
        }
        if result.insert(key.to_owned(), npy(data)?).is_some() {
            return Err(pack_error("Duplicate NumPy member"));
        }
    }
    if !entries.is_empty() {
        return Err(pack_error("Unexpected ZIP data"));
    }
    Ok(result)
}
