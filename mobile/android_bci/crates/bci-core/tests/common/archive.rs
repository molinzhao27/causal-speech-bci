#![forbid(unsafe_code)]
use flate2::{write::DeflateEncoder, Compression, Crc};
use std::io::Write;

pub fn npy(dtype: &str, shape: &[usize], payload: &[u8], version: u8) -> Vec<u8> {
    let dims = shape.iter().map(|v| format!("{v}, ")).collect::<String>();
    let mut header = format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': ({dims}), }}");
    let prefix = if version == 1 { 10 } else { 12 };
    header.push_str(&" ".repeat(63 - (prefix + header.len()) % 64));
    header.push('\n');
    let mut data = b"\x93NUMPY".to_vec();
    data.extend([version, 0]);
    data.extend(&(header.len() as u32).to_le_bytes()[..prefix - 8]);
    data.extend(header.as_bytes());
    data.extend(payload);
    data
}

pub fn npz(files: &[(&str, Vec<u8>)], zip64: bool, deflate: bool) -> Vec<u8> {
    let mut data = Vec::new();
    let mut central = Vec::new();
    let method = if deflate { 8u16 } else { 0 };
    for (name, bytes) in files {
        let name = format!("{name}.npy");
        let payload = if deflate {
            let mut writer = DeflateEncoder::new(Vec::new(), Compression::fast());
            writer.write_all(bytes).unwrap();
            writer.finish().unwrap()
        } else {
            bytes.clone()
        };
        let mut crc = Crc::new();
        crc.update(bytes);
        let offset = data.len();
        data.extend(b"PK\x03\x04");
        data.extend([45, 0, 0, 0]);
        data.extend(method.to_le_bytes());
        data.extend([0; 4]);
        data.extend(crc.sum().to_le_bytes());
        data.extend([255; 8]);
        data.extend((name.len() as u16).to_le_bytes());
        data.extend(20u16.to_le_bytes());
        data.extend(name.as_bytes());
        data.extend([1, 0, 16, 0]);
        data.extend((bytes.len() as u64).to_le_bytes());
        data.extend((payload.len() as u64).to_le_bytes());
        data.extend(&payload);
        central.extend(b"PK\x01\x02");
        central.extend([45, 0, 45, 0, 0, 0]);
        central.extend(method.to_le_bytes());
        central.extend([0; 4]);
        central.extend(crc.sum().to_le_bytes());
        let field = |n| if zip64 { u32::MAX } else { n as u32 };
        central.extend(field(payload.len()).to_le_bytes());
        central.extend(field(bytes.len()).to_le_bytes());
        central.extend((name.len() as u16).to_le_bytes());
        central.extend([if zip64 { 28 } else { 0 }, 0]);
        central.extend([0; 10]);
        central.extend(field(offset).to_le_bytes());
        central.extend(name.as_bytes());
        if zip64 {
            central.extend([1, 0, 24, 0]);
            for n in [bytes.len(), payload.len(), offset] {
                central.extend((n as u64).to_le_bytes());
            }
        }
    }
    let start = data.len();
    data.extend(&central);
    if zip64 {
        let end = data.len();
        data.extend(b"PK\x06\x06");
        data.extend(44u64.to_le_bytes());
        data.extend([45, 0, 45, 0]);
        data.extend([0; 8]);
        for n in [files.len(), files.len(), central.len(), start] {
            data.extend((n as u64).to_le_bytes());
        }
        data.extend(b"PK\x06\x07");
        data.extend([0; 4]);
        data.extend((end as u64).to_le_bytes());
        data.extend(1u32.to_le_bytes());
    }
    data.extend(b"PK\x05\x06");
    data.extend([0; 4]);
    if zip64 {
        data.extend([255; 12]);
    } else {
        data.extend((files.len() as u16).to_le_bytes().repeat(2));
        data.extend((central.len() as u32).to_le_bytes());
        data.extend((start as u32).to_le_bytes());
    }
    data.extend(b"\x03\0zip");
    data
}
