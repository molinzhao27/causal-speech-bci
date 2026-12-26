#![forbid(unsafe_code)]
#[path = "common/archive.rs"]
mod archive;
use archive::{npy, npz};
use bci_core::npz::{decode_floats, read_npy, read_npz};
use half::f16;

fn fixture(zip64: bool, deflate: bool) -> Vec<u8> {
    let values = [0.5f32, -3., 0., 8.];
    let fp16: Vec<_> = values
        .iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect();
    let fp32: Vec<_> = values.into_iter().flat_map(f32::to_le_bytes).collect();
    npz(
        &[
            ("cross_k_cache", npy("<f2", &[1, 1, 2, 2], &fp16, 1)),
            ("prefix_sink", npy("<f4", &[2, 2], &fp32, 2)),
            ("byte_decoder", npy("|u1", &[3], &[0, 12, 255], 3)),
        ],
        zip64,
        deflate,
    )
}

#[test]
fn central_sizes_only_and_crc() {
    for zip64 in [true, false] {
        for deflate in [true, false] {
            let mut data = fixture(zip64, deflate);
            data[14] ^= 1;
            data[18..26].fill(17);
            let arrays = read_npz(&data).unwrap();
            assert_eq!(arrays.len(), 3);
            for key in ["cross_k_cache", "prefix_sink"] {
                assert_eq!(arrays[key].floats().unwrap(), [0.5, -3., 0., 8.]);
            }
            assert_eq!(arrays["byte_decoder"].bytes, [0, 12, 255]);
            data[55 + "cross_k_cache.npy".len()] ^= 1;
            assert!(read_npz(&data).is_err());
        }
    }
}

#[test]
fn rejects_invalid_shapes_duplicate_members_and_traversal() {
    let a = npy("|u1", &[1], &[42], 1);
    assert!(read_npz(&npz(&[("a", a.clone()), ("a", a.clone())], true, true)).is_err());
    for name in ["", "../outside", "bad\\name", "x\0y"] {
        assert!(read_npz(&npz(&[(name, a.clone())], false, false)).is_err());
    }
    for dims in [&[usize::MAX, 2][..], &[0], &[1; 17], &[2]] {
        assert!(read_npy(&npy("|u1", dims, &[42], 3)).is_err());
    }
    assert!(read_npy(&npy(">f4", &[1], &[0; 4], 2)).is_err());
    assert!(decode_floats(&[0], false).is_err());
    assert!(decode_floats(&f32::NAN.to_le_bytes(), true).is_err());
    assert!(decode_floats(&f16::INFINITY.to_le_bytes(), false).is_err());
}

#[test]
fn deflate_multi_buffer() {
    let payload = vec![42; 131072];
    let data = npz(
        &[("large", npy("|u1", &[payload.len()], &payload, 2))],
        true,
        true,
    );
    assert_eq!(read_npz(&data).unwrap()["large"].bytes, payload);
}

#[test]
fn malformed_zip64_and_npy_never_panic() {
    let mut seed = 123u32;
    let mut step = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed as usize
    };
    for zip64 in [true, false] {
        for deflate in [true, false] {
            let data = fixture(zip64, deflate);
            for n in 0..data.len() {
                assert!(read_npz(&data[..n]).is_err());
            }
            for pos in 0..data.len() {
                let mut bad = data.clone();
                bad[pos..(pos + 8).min(data.len())].fill(255);
                let _ = read_npz(&bad);
            }
            for _ in 0..4096 {
                let mut bad = data.clone();
                for _ in 0..1 + step() % 6 {
                    bad[step() % data.len()] ^= 1 << (step() % 8);
                }
                let _ = read_npz(&bad);
            }
        }
    }
    let raw = npy("<f4", &[2, 2], &[0; 16], 3);
    for i in 0..raw.len() {
        assert!(read_npy(&raw[..i]).is_err());
        for new in [0, 1, 8, 32, 255, b'0', b'\'', b'('] {
            let mut bad = raw.clone();
            bad[i] = new;
            let _ = read_npy(&bad);
        }
    }
}

#[test]
fn zip64_directory_must_agree_with_non_placeholder_fields() {
    let bytes = fixture(true, false);
    let end = bytes.len() - 22 - 3;
    let record = end - 20 - 56;
    let mut mixed = bytes.clone();
    for (dst, src, n) in [(8, 24, 2), (10, 32, 2), (12, 40, 4), (16, 48, 4)] {
        mixed[end + dst..end + dst + n].copy_from_slice(&bytes[record + src..record + src + n]);
        // The two legacy entry counts must move together.
        assert_eq!(read_npz(&mixed).is_ok(), dst != 8);
    }
    assert_eq!(read_npz(&mixed).unwrap(), read_npz(&bytes).unwrap());
    for field in [10, 12, 16] {
        let mut bad = mixed.clone();
        if field == 10 {
            bad[end + 8] ^= 1;
        }
        bad[end + field] ^= 1;
        assert!(read_npz(&bad).is_err());
    }
}

#[test]
fn overlapping_local_members_are_rejected_in_either_directory_order() {
    let inner = npy("|u1", &[1], &[42], 1);
    let packed = npz(&[("inner", inner.clone())], false, false);
    let record = &packed[..packed.windows(4).position(|b| b == b"PK\x01\x02").unwrap()];
    let outer = npy("|u1", &[record.len()], record, 1);
    let archive = npz(&[("outer", outer), ("inner", inner)], false, false);
    let start = archive.windows(4).position(|b| b == b"PK\x01\x02").unwrap();
    let size = 46 + "inner.npy".len();
    let nested = archive
        .windows(record.len())
        .position(|b| b == record)
        .unwrap();
    for reverse in [false, true] {
        let mut bytes = archive.clone();
        if reverse {
            bytes[start..start + 2 * size].rotate_left(size);
        }
        assert_eq!(read_npz(&bytes).unwrap().len(), 2);
        let target = start + if reverse { 0 } else { size } + 42;
        bytes[target..target + 4].copy_from_slice(&(nested as u32).to_le_bytes());
        let err = read_npz(&bytes).unwrap_err();
        assert!(err.to_string().contains("overlapping ZIP members"));
    }
}
