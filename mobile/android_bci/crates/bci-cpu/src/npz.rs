//! Small, bounded NumPy reader. NumPy routinely puts ZIP64 sentinels in
//! local headers, even for tiny files. Only central-directory sizes count.
use crate::{bad_pack, ensure_pack, Result};
use flate2::{Crc, Decompress, FlushDecompress, Status};
use half::f16;
use std::collections::HashMap;

const MIB: usize = 1 << 20;

fn take(src: &[u8], at: usize, len: usize) -> Result<&[u8]> {
    src.get(at..at.saturating_add(len))
        .ok_or_else(|| bad_pack("Truncated NumPy archive"))
}

fn field<const N: usize>(src: &[u8], at: usize) -> Result<[u8; N]> {
    Ok(take(src, at, N)?.try_into().unwrap())
}

fn short(src: &[u8], at: usize) -> Result<usize> {
    Ok(u16::from_le_bytes(field(src, at)?) as usize)
}

fn word(src: &[u8], at: usize) -> Result<usize> {
    Ok(u32::from_le_bytes(field(src, at)?) as usize)
}

fn long(src: &[u8], at: usize) -> Result<usize> {
    usize::try_from(u64::from_le_bytes(field(src, at)?))
        .map_err(|_| bad_pack("ZIP64 field exceeds addressable memory"))
}

pub(crate) fn floats(data: &[u8], fp32: bool) -> Result<Vec<f32>> {
    let stride = if fp32 { 4 } else { 2 };
    let values = data.chunks_exact(stride);
    ensure_pack(
        values.remainder().is_empty(),
        "Incomplete floating-point input",
    )?;
    values
        .map(|v| {
            let f = if fp32 {
                f32::from_le_bytes(v.try_into().unwrap())
            } else {
                f16::from_le_bytes(v.try_into().unwrap()).to_f32()
            };
            ensure_pack(f.is_finite(), "Nonfinite floating-point input")?;
            Ok(f)
        })
        .collect()
}

pub(crate) struct Npy {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

impl Npy {
    pub fn floats(&self) -> Result<Vec<f32>> {
        ensure_pack(
            matches!(self.dtype.as_str(), "<f2" | "<f4"),
            "Expected FP array",
        )?;
        floats(&self.bytes, self.dtype == "<f4")
    }
}

fn header_field<'a>(header: &'a str, key: &str) -> Result<&'a str> {
    let mut found = None;
    for quote in ['\'', '"'] {
        let name = format!("{quote}{key}{quote}");
        for (index, _) in header.match_indices(&name) {
            ensure_pack(found.is_none(), "Duplicate NPY header field")?;
            found = Some(header[index + name.len()..].trim_start());
        }
    }
    found
        .and_then(|s| s.strip_prefix(':'))
        .map(str::trim_start)
        .ok_or_else(|| bad_pack(format!("Missing or invalid NPY field {key}")))
}

fn npy(bytes: &[u8]) -> Result<Npy> {
    ensure_pack(
        bytes.len() >= 10
            && bytes.starts_with(b"\x93NUMPY")
            && (1..=3).contains(&bytes[6])
            && bytes[7] == 0,
        "Invalid NPY signature",
    )?;
    let (start, len) = if bytes[6] == 1 {
        (10, short(bytes, 8)?)
    } else {
        (12, word(bytes, 8)?)
    };
    let header = std::str::from_utf8(take(bytes, start, len)?)
        .map_err(|_| bad_pack("Malformed NPY header"))?;
    let data = &bytes[start + len..];
    let descr = header_field(header, "descr")?.as_bytes();
    ensure_pack(
        descr.len() >= 5
            && matches!(descr[0], b'\'' | b'"')
            && descr[4] == descr[0]
            && header_field(header, "fortran_order")?
                .strip_prefix("False")
                .is_some_and(|s| s.trim_start().starts_with([',', '}'])),
        "Unsupported NPY descriptor or memory order",
    )?;
    let (dtype, mut size) = match &descr[1..4] {
        b"<f2" => ("<f2", 2usize),
        b"<f4" => ("<f4", 4),
        b"|u1" => ("|u1", 1),
        _ => return Err(bad_pack("Unsupported NPY dtype")),
    };
    let tuple = header_field(header, "shape")?
        .strip_prefix('(')
        .and_then(|s| s.split_once(')'))
        .ok_or_else(|| bad_pack("Invalid NPY tuple"))?
        .0;
    let mut shape = Vec::new();
    let trimmed = tuple.trim();
    if !trimmed.is_empty() {
        for part in trimmed.strip_suffix(',').unwrap_or(trimmed).split(',') {
            let dim = part
                .trim()
                .parse::<usize>()
                .map_err(|_| bad_pack("Invalid NPY dimension"))?;
            ensure_pack(
                dim > 0 && dim <= data.len() / size && shape.len() < 16,
                "Invalid NPY extent",
            )?;
            size *= dim;
            shape.push(dim);
        }
    }
    ensure_pack(size == data.len(), "NPY payload length mismatch")?;
    Ok(Npy {
        dtype: dtype.into(),
        shape,
        bytes: data.to_vec(),
    })
}

fn directory(bytes: &[u8]) -> Result<(usize, usize, usize)> {
    let last = bytes
        .len()
        .checked_sub(22)
        .ok_or_else(|| bad_pack("No ZIP directory"))?;
    let mut end = (last.saturating_sub(65535)..=last)
        .rev()
        .find(|&p| {
            bytes[p..].starts_with(b"PK\x05\x06") && short(bytes, p + 20).ok() == Some(last - p)
        })
        .ok_or_else(|| bad_pack("Invalid ZIP end of central directory"))?;
    ensure_pack(
        word(bytes, end + 4)? == 0 && short(bytes, end + 8)? == short(bytes, end + 10)?,
        "Multi-disk ZIP is unsupported",
    )?;
    let (mut count, mut len, mut offset) = (
        short(bytes, end + 10)?,
        word(bytes, end + 12)?,
        word(bytes, end + 16)?,
    );
    let locator = end >= 20 && word(bytes, end - 20)? == 0x07064b50;
    if locator || count == 0xffff || len == 0xffffffff || offset == 0xffffffff {
        ensure_pack(
            locator && word(bytes, end - 16)? == 0 && word(bytes, end - 4)? == 1,
            "Invalid ZIP64 locator",
        )?;
        let pos = long(bytes, end - 12)?;
        let record = take(bytes, pos, 56)?;
        ensure_pack(
            word(record, 0)? == 0x06064b50
                && pos + 56 <= end - 20
                && long(record, 4)? == end - 20 - pos - 12
                && long(record, 16)? == 0
                && long(record, 24)? == long(record, 32)?,
            "Invalid ZIP64 directory",
        )?;
        (count, len, offset) = (long(record, 32)?, long(record, 40)?, long(record, 48)?);
        end = pos;
    }
    ensure_pack(
        offset <= end && len == end - offset && count <= len / 46 && count <= 65535,
        "Invalid ZIP directory bounds",
    )?;
    Ok((offset, len, count))
}

fn zip64(mut extra: &[u8], values: &mut [usize; 3]) -> Result<()> {
    if !values.contains(&0xffffffff) {
        return Ok(());
    }
    while !extra.is_empty() {
        let tag = short(extra, 0)?;
        let mut body = take(extra, 4, short(extra, 2)?)?;
        if tag == 1 {
            for v in values {
                if *v == 0xffffffff {
                    *v = long(body, 0)?;
                    body = &body[8..];
                }
            }
            return Ok(());
        }
        extra = &extra[4 + body.len()..];
    }
    Err(bad_pack("Missing ZIP64 extended information"))
}

pub(crate) fn read_npz(bytes: &[u8]) -> Result<HashMap<String, Npy>> {
    let (offset, len, count) = directory(bytes)?;
    let mut entries = take(bytes, offset, len)?;
    let local_data = &bytes[..offset];
    let mut total = 0;
    let mut result = HashMap::new();
    for _ in 0..count {
        ensure_pack(
            word(entries, 0)? == 0x02014b50 && short(entries, 34)? == 0,
            "Invalid ZIP entry",
        )?;
        let flags = short(entries, 8)?;
        let method = short(entries, 10)?;
        ensure_pack(
            flags & 1 == 0 && matches!(method, 0 | 8),
            "Encrypted or unsupported ZIP member",
        )?;
        let crc = word(entries, 16)? as u32;
        let mut sizes = [word(entries, 24)?, word(entries, 20)?, word(entries, 42)?];
        let names = short(entries, 28)?;
        let extra = short(entries, 30)?;
        let comment = short(entries, 32)?;
        let name = take(entries, 46, names)?;
        let key = std::str::from_utf8(name)
            .ok()
            .and_then(|s| s.strip_suffix(".npy"))
            .filter(|s| !s.is_empty() && !s.contains(['/', '\\', '\0']))
            .ok_or_else(|| bad_pack("Invalid NPZ member name"))?;
        zip64(take(entries, 46 + names, extra)?, &mut sizes)?;
        let [size, compressed, pos] = sizes;
        entries = entries
            .get(46 + names + extra + comment..)
            .ok_or_else(|| bad_pack("Invalid ZIP comment"))?;
        let local = take(local_data, pos, 30)?;
        ensure_pack(
            word(local, 0)? == 0x04034b50
                && short(local, 6)? == flags
                && short(local, 8)? == method
                && take(local_data, pos + 30, short(local, 26)?)? == name,
            "ZIP local metadata mismatch",
        )?;
        let start = pos + 30 + names + short(local, 28)?;
        let source = take(local_data, start, compressed)?;
        ensure_pack(
            (1..=512 * MIB).contains(&size)
                && compressed <= u32::MAX as usize
                && total + size <= 1024 * MIB,
            "Oversized NPY member",
        )?;
        total += size;
        let mut inflated;
        let data = if method == 8 {
            let mut stream = Decompress::new(false);
            inflated = vec![0; size + 1];
            let status = stream
                .decompress(source, &mut inflated, FlushDecompress::Finish)
                .map_err(|_| bad_pack("Invalid DEFLATE member"))?;
            ensure_pack(
                status == Status::StreamEnd
                    && stream.total_out() == size as u64
                    && stream.total_in() == compressed as u64,
                "Truncated or trailing DEFLATE data",
            )?;
            &inflated[..size]
        } else {
            source
        };
        let mut actual = Crc::new();
        actual.update(data);
        ensure_pack(
            data.len() == size && actual.sum() == crc,
            "NPZ checksum or size mismatch",
        )?;
        ensure_pack(
            result.insert(key.into(), npy(data)?).is_none(),
            "Duplicate NPZ member",
        )?;
    }
    ensure_pack(entries.is_empty(), "Unexpected ZIP directory suffix")?;
    Ok(result)
}
