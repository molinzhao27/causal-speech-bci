//! Write actual ZIP64 end records, size/offset extensions, and local
//! placeholders. Alternate compressed and stored members in one archive.
use flate2::{write::DeflateEncoder, Compression, Crc};
use std::io::Write;

fn words(dst: &mut Vec<u8>, src: &[u16]) {
    for x in src {
        dst.extend(x.to_le_bytes());
    }
}
fn dwords(dst: &mut Vec<u8>, src: &[u32]) {
    for x in src {
        dst.extend(x.to_le_bytes());
    }
}
fn longs(dst: &mut Vec<u8>, src: &[usize]) {
    for &x in src {
        dst.extend((x as u64).to_le_bytes());
    }
}

fn npy(shape: &[usize], dtype: &str, bytes: &[u8], version: u8) -> Vec<u8> {
    let dims = shape.iter().map(|d| format!("{d},")).collect::<String>();
    let mut header = format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': ({dims}), }}");
    let offset = if version == 1 { 10 } else { 12 };
    let len = (offset + header.len() + 1).next_multiple_of(64) - offset;
    header.push_str(&" ".repeat(len - header.len() - 1));
    header.push('\n');
    let mut v = b"\x93NUMPY".to_vec();
    v.extend([version, 0]);
    if version == 1 {
        words(&mut v, &[len as u16]);
    } else {
        dwords(&mut v, &[len as u32]);
    }
    v.extend(header.as_bytes());
    v.extend(bytes);
    v
}

#[derive(Default)]
pub(super) struct Archive {
    local: Vec<u8>,
    central: Vec<u8>,
    count: usize,
}

impl Archive {
    pub fn add(&mut self, name: &str, shape: &[usize], dtype: &str, data: &[u8]) {
        let name = format!("{name}.npy");
        let raw = npy(shape, dtype, data, (1 + self.count % 3) as u8);
        let mut crc = Crc::new();
        crc.update(&raw);
        let method = if self.count % 2 == 0 { 8 } else { 0 };
        let compressed = if method == 8 {
            let mut stream = DeflateEncoder::new(Vec::new(), Compression::fast());
            stream.write_all(&raw).unwrap();
            stream.finish().unwrap()
        } else {
            raw.clone()
        };
        let lengths = [raw.len(), compressed.len(), self.local.len()];
        let missing = u32::MAX;
        let l = &mut self.local;
        dwords(l, &[0x04034b50]);
        words(l, &[45, 0, method, 0, 0]);
        dwords(l, &[crc.sum(), missing, missing]);
        words(l, &[name.len() as u16, 20]);
        l.extend(name.as_bytes());
        words(l, &[1, 16]);
        longs(l, &lengths[..2]);
        l.extend(compressed);
        let c = &mut self.central;
        dwords(c, &[0x02014b50]);
        words(c, &[45, 45, 0, method, 0, 0]);
        dwords(c, &[crc.sum(), missing, missing]);
        words(c, &[name.len() as u16, 28, 0, 0, 0]);
        dwords(c, &[0, missing]);
        c.extend(name.as_bytes());
        words(c, &[1, 24]);
        longs(c, &lengths);
        self.count += 1;
    }

    pub fn finish(self) -> Vec<u8> {
        let mut v = self.local;
        let offset = v.len();
        let len = self.central.len();
        v.extend(self.central);
        let pos = v.len();
        dwords(&mut v, &[0x06064b50]);
        longs(&mut v, &[44]);
        words(&mut v, &[45, 45]);
        dwords(&mut v, &[0, 0]);
        longs(&mut v, &[self.count, self.count, len, offset]);
        dwords(&mut v, &[0x07064b50, 0]);
        longs(&mut v, &[pos]);
        dwords(&mut v, &[1, 0x06054b50, 0]);
        words(&mut v, &[u16::MAX, u16::MAX]);
        dwords(&mut v, &[u32::MAX, u32::MAX]);
        words(&mut v, &[0]);
        v
    }
}
