//! Central-directory ZIP/Zip64 reader for NumPy sidecars.
//! Lengths and checksums always come from the directory. NumPy deliberately
//! writes 0xffffffff in both size fields of ordinary local headers.
#![forbid(unsafe_code)]

use crate::{pack_error, require, Result};
use flate2::{Crc, Decompress, FlushDecompress, Status};
use half::f16;
use std::collections::{BTreeMap, HashMap};

const MAX_MEMBER: usize = 512 * 1024 * 1024;
const MAX_TOTAL: usize = 2 * MAX_MEMBER;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NpyTensor {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}
pub type NpzArchive = HashMap<String, NpyTensor>;

impl NpyTensor {
    pub fn floats(&self) -> Result<Vec<f32>> {
        require(
            matches!(self.dtype.as_str(), "<f2" | "<f4"),
            "expected FP16 or FP32 array",
        )?;
        decode_floats(&self.bytes, self.dtype == "<f4")
    }
}

pub fn decode_floats(bytes: &[u8], fp32: bool) -> Result<Vec<f32>> {
    let stride = if fp32 { 4 } else { 2 };
    require(
        bytes.chunks_exact(stride).remainder().is_empty(),
        "truncated floating-point data",
    )?;
    bytes
        .chunks_exact(stride)
        .map(|v| {
            let x = if fp32 {
                f32::from_le_bytes([v[0], v[1], v[2], v[3]])
            } else {
                f16::from_le_bytes([v[0], v[1]]).to_f32()
            };
            require(x.is_finite(), "nonfinite floating-point data")?;
            Ok(x)
        })
        .collect()
}

fn truncated() -> crate::BciError {
    pack_error("truncated NumPy archive")
}

fn slice(data: &[u8], offset: usize, len: usize) -> Result<&[u8]> {
    data.get(offset..)
        .and_then(|s| s.get(..len))
        .ok_or_else(truncated)
}

fn bytes<const N: usize>(data: &[u8], offset: usize) -> Result<[u8; N]> {
    slice(data, offset, N)?.try_into().map_err(|_| truncated())
}

fn u16_at(data: &[u8], offset: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(bytes(data, offset)?))
}
fn u32_at(data: &[u8], offset: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(bytes(data, offset)?))
}
fn size64(data: &[u8], offset: usize) -> Result<usize> {
    usize::try_from(u64::from_le_bytes(bytes(data, offset)?))
        .map_err(|_| pack_error("Zip64 size exceeds address space"))
}

// Only NumPy's simple scalar descriptor dictionary is accepted. This is a
// small grammar, not a Python evaluator or a substring search through values.
struct Header<'a>(&'a str);
impl<'a> Header<'a> {
    fn eat(&mut self, token: &str) -> bool {
        self.0 = self.0.trim_start();
        if let Some(rest) = self.0.strip_prefix(token) {
            self.0 = rest;
            true
        } else {
            false
        }
    }
    fn expect(&mut self, token: &str) -> Result<()> {
        require(self.eat(token), "invalid NPY header")
    }
    fn quoted(&mut self) -> Result<&'a str> {
        let quote = if self.eat("'") {
            '\''
        } else {
            self.expect("\"")?;
            '"'
        };
        let (s, rest) = self.0.split_once(quote).ok_or_else(truncated)?;
        self.0 = rest;
        Ok(s)
    }
    fn shape(&mut self) -> Result<Vec<usize>> {
        self.expect("(")?;
        let mut shape = Vec::new();
        while !self.eat(")") {
            let n = self.0.bytes().take_while(u8::is_ascii_digit).count();
            let dim = self.0[..n]
                .parse::<usize>()
                .map_err(|_| pack_error("invalid NPY dimension"))?;
            require(dim > 0 && shape.len() < 16, "invalid NPY dimensions")?;
            shape.push(dim);
            self.0 = &self.0[n..];
            if !self.eat(",") {
                self.expect(")")?;
                break;
            }
        }
        Ok(shape)
    }
}

pub fn read_npy(npy: &[u8]) -> Result<NpyTensor> {
    require(
        npy.starts_with(b"\x93NUMPY") && npy.get(7) == Some(&0),
        "invalid NPY signature",
    )?;
    let (start, n) = match npy[6] {
        1 => (10, u16_at(npy, 8)? as usize),
        2 | 3 => (12, u32_at(npy, 8)? as usize),
        _ => return Err(pack_error("unsupported NPY version")),
    };
    let mut h = Header(
        std::str::from_utf8(slice(npy, start, n)?)
            .map_err(|_| pack_error("non-UTF8 NPY header"))?,
    );
    let payload = &npy[start + n..];
    h.expect("{")?;
    let (mut dtype, mut shape, mut order) = (None, None, false);
    while !h.eat("}") {
        let key = h.quoted()?;
        h.expect(":")?;
        match key {
            "descr" if dtype.is_none() => dtype = Some(h.quoted()?),
            "fortran_order" if !order => {
                h.expect("False")?;
                order = true;
            }
            "shape" if shape.is_none() => shape = Some(h.shape()?),
            _ => return Err(pack_error("unexpected or duplicate NPY field")),
        }
        if !h.eat(",") {
            h.expect("}")?;
            break;
        }
    }
    require(
        order && h.0.trim().is_empty(),
        "missing NPY order or trailing header data",
    )?;
    let dtype = dtype.ok_or_else(|| pack_error("missing NPY dtype"))?;
    let shape = shape.ok_or_else(|| pack_error("missing NPY shape"))?;
    let stride: usize = match dtype {
        "<f2" => 2,
        "<f4" => 4,
        "|u1" => 1,
        _ => return Err(pack_error("unsupported NPY dtype")),
    };
    let size = shape.iter().try_fold(stride, |n, d| n.checked_mul(*d));
    require(
        size == Some(payload.len()),
        "NPY extent does not match payload",
    )?;
    Ok(NpyTensor {
        dtype: dtype.into(),
        shape,
        bytes: payload.to_vec(),
    })
}

fn directory(archive: &[u8]) -> Result<(usize, &[u8], &[u8])> {
    let last = archive.len().checked_sub(22).ok_or_else(truncated)?;
    let end = (last.saturating_sub(65535)..=last)
        .rev()
        .find(|&p| {
            archive[p..].starts_with(b"PK\x05\x06")
                && u16_at(archive, p + 20).is_ok_and(|n| n as usize == last - p)
        })
        .ok_or_else(|| pack_error("missing ZIP central directory"))?;
    let eocd = &archive[end..];
    require(
        u32_at(eocd, 4)? == 0 && u16_at(eocd, 8)? == u16_at(eocd, 10)?,
        "multi-disk ZIP",
    )?;
    let count = u16_at(eocd, 10)?;
    let length = u32_at(eocd, 12)?;
    let offset = u32_at(eocd, 16)?;
    let has_locator = end >= 20 && u32_at(archive, end - 20)? == 0x07064b50;
    let (count, length, offset, end) =
        if has_locator || count == u16::MAX || length == u32::MAX || offset == u32::MAX {
            require(has_locator, "missing Zip64 locator")?;
            let loc = &archive[end - 20..end];
            require(
                u32_at(loc, 4)? == 0 && u32_at(loc, 16)? == 1,
                "multi-disk Zip64",
            )?;
            let pos = size64(loc, 8)?;
            let record = archive.get(pos..end - 20).ok_or_else(truncated)?;
            require(
                record.len() >= 56
                    && u32_at(record, 0)? == 0x06064b50
                    && size64(record, 4)? == record.len() - 12
                    && size64(record, 16)? == 0
                    && size64(record, 24)? == size64(record, 32)?,
                "invalid Zip64 directory",
            )?;
            let count64 = size64(record, 32)?;
            let length64 = size64(record, 40)?;
            let offset64 = size64(record, 48)?;
            // Non-placeholder classic fields must describe the same directory.
            require(
                (count == u16::MAX || count as usize == count64)
                    && (length == u32::MAX || length as usize == length64)
                    && (offset == u32::MAX || offset as usize == offset64),
                "conflicting ZIP and Zip64 directories",
            )?;
            (count64, length64, offset64, pos)
        } else {
            (count as usize, length as usize, offset as usize, end)
        };
    require(
        offset <= end && length == end - offset && count <= length / 46 && count <= 65535,
        "invalid ZIP directory bounds",
    )?;
    Ok((count, &archive[..offset], &archive[offset..end]))
}

fn expand_zip64(mut extra: &[u8], fields: &mut [usize; 3]) -> Result<()> {
    if !fields.contains(&(u32::MAX as usize)) {
        return Ok(());
    }
    while !extra.is_empty() {
        let tag = u16_at(extra, 0)?;
        let n = u16_at(extra, 2)? as usize;
        let mut data = slice(extra, 4, n)?;
        if tag == 1 {
            for field in fields {
                if *field == u32::MAX as usize {
                    *field = size64(data, 0)?;
                    data = &data[8..];
                }
            }
            return Ok(());
        }
        extra = &extra[4 + n..];
    }
    Err(pack_error("missing Zip64 extended information"))
}

fn inflate(input: &[u8], length: usize) -> Result<Vec<u8>> {
    // Grow only for bytes actually produced. Never allocate a claimed 512 MiB
    // output buffer for a corrupt two-byte deflate stream.
    let mut decoder = Decompress::new(false);
    let mut buf = [0; 32768];
    let mut output = Vec::new();
    loop {
        let before = decoder.total_in() as usize;
        let status = decoder
            .decompress(&input[before..], &mut buf, FlushDecompress::None)
            .map_err(|_| pack_error("invalid DEFLATE member"))?;
        let produced = decoder.total_out() as usize - output.len();
        require(
            produced <= length - output.len(),
            "DEFLATE exceeds declared length",
        )?;
        output.extend_from_slice(&buf[..produced]);
        let consumed = decoder.total_in() as usize;
        if status == Status::StreamEnd {
            require(
                consumed == input.len() && output.len() == length,
                "invalid DEFLATE size",
            )?;
            return Ok(output);
        }
        require(
            produced != 0 || consumed > before,
            "truncated DEFLATE member",
        )?;
    }
}

pub fn read_npz(archive: &[u8]) -> Result<NpzArchive> {
    let (count, local_data, mut entries) = directory(archive)?;
    let mut result = HashMap::new();
    let mut ranges = BTreeMap::new();
    let mut total = 0;
    for _ in 0..count {
        let entry = slice(entries, 0, 46)?;
        require(
            u32_at(entry, 0)? == 0x02014b50 && u16_at(entry, 34)? == 0,
            "invalid ZIP directory entry",
        )?;
        let flags = u16_at(entry, 8)?;
        let method = u16_at(entry, 10)?;
        require(
            flags & 1 == 0 && matches!(method, 0 | 8),
            "encrypted or unsupported ZIP member",
        )?;
        let checksum = u32_at(entry, 16)?;
        let mut extents = [
            u32_at(entry, 24)? as usize,
            u32_at(entry, 20)? as usize,
            u32_at(entry, 42)? as usize,
        ];
        let name_len = u16_at(entry, 28)? as usize;
        let extra_len = u16_at(entry, 30)? as usize;
        let comment_len = u16_at(entry, 32)? as usize;
        let name = slice(entries, 46, name_len)?;
        let key = std::str::from_utf8(name)
            .ok()
            .and_then(|name| name.strip_suffix(".npy"))
            .filter(|s| !s.is_empty() && !s.contains(['/', '\\', '\0']))
            .ok_or_else(|| pack_error("invalid NPZ member name"))?;
        require(!result.contains_key(key), "duplicate NPZ member")?;
        expand_zip64(slice(entries, 46 + name_len, extra_len)?, &mut extents)?;
        let [length, compressed, offset] = extents;
        require(
            (1..=MAX_MEMBER).contains(&length)
                && compressed <= u32::MAX as usize
                && length <= MAX_TOTAL - total,
            "oversized NumPy sidecar",
        )?;
        total += length;
        entries = entries
            .get(46 + name_len + extra_len + comment_len..)
            .ok_or_else(truncated)?;

        let local = local_data.get(offset..).ok_or_else(truncated)?;
        require(
            u32_at(local, 0)? == 0x04034b50
                && u16_at(local, 6)? == flags
                && u16_at(local, 8)? == method
                && u16_at(local, 26)? as usize == name_len
                && slice(local, 30, name_len)? == name,
            "ZIP local metadata mismatch",
        )?;
        let header = 30 + name_len + u16_at(local, 28)? as usize;
        let mut payload = slice(local, header, compressed)?;
        // A central directory need not follow physical order. Before inflating,
        // reject entries that reuse another entry's header or compressed data.
        let end = offset
            .checked_add(header)
            .and_then(|p| p.checked_add(compressed))
            .ok_or_else(truncated)?;
        if ranges
            .range(..end)
            .next_back()
            .is_some_and(|(_, &last)| last > offset)
        {
            return Err(pack_error("overlapping ZIP members"));
        }
        ranges.insert(offset, end);
        let buffer;
        if method == 8 {
            buffer = inflate(payload, length)?;
            payload = &buffer;
        }
        require(payload.len() == length, "incorrect NPZ member length")?;
        let mut crc = Crc::new();
        crc.update(payload);
        require(crc.sum() == checksum, "NPZ checksum mismatch")?;
        result.insert(key.to_owned(), read_npy(payload)?);
    }
    require(entries.is_empty(), "unexpected ZIP directory suffix")?;
    Ok(result)
}
