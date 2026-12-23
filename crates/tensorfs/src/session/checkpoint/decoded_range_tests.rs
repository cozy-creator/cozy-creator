use super::*;
use crate::format::{
    ClassRef, Dtype, Encoding, GlobalScale, Header, Metadata, NibbleOrder, Part, ScaleLayout,
    Tensor,
};

/// The temporary store contains only the requested chunks. Any access to a
/// different chunk fails, including reads hidden by a whole-tensor decoder.
fn fixture(
    tensor: Tensor,
    chunks: &[Vec<u8>],
    present: &[usize],
) -> (tempfile::TempDir, Component) {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::shared(dir.path()).unwrap();
    let component = format::Component {
        name: "model".into(),
        class: ClassRef::new("fixture", "1", "Weights"),
        tensors: vec![tensor],
        ..Default::default()
    };
    let refs = chunks.iter().map(|b| ObjectRef::of(b)).collect();
    let header = Header::new(refs, None, vec![component], Metadata::new()).unwrap();
    for &index in present {
        store.put_bytes(&chunks[index]).unwrap();
    }
    let id = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
    let raw = store.checkpoint(&id).unwrap();
    let checkpoint = Checkpoint::from_managed(raw, None, None, vec![], store).unwrap();
    (dir, checkpoint.component("model").unwrap().clone())
}

fn part(role: &str, dtype: Dtype, shape: &[u64], chunk: u64) -> Part {
    Part {
        length: dtype.byte_len(shape).unwrap(),
        role: role.into(),
        dtype,
        shape: shape.to_vec(),
        chunk,
        offset: 0,
    }
}

fn fp8() -> (Tensor, Vec<Vec<u8>>) {
    let tensor = Tensor {
        key: "w".into(),
        dtype: Dtype::F32,
        shape: vec![3, 4],
        body: Body::Encoded {
            encoding: Encoding::fp8_rowwise(),
            // Deliberately reversed relative to the codec's role order.
            parts: vec![
                part("scale", Dtype::F32, &[1, 3], 3),
                part("weight", Dtype::F8_E4M3, &[3, 4], 0),
            ],
        },
    };
    let chunks = vec![
        vec![0; 4],
        vec![0x38, 0x40, 0x44, 0x48],
        vec![0x48, 0x44, 0x40, 0x38],
        7.0_f32.to_le_bytes().to_vec(),
        2.0_f32.to_le_bytes().to_vec(),
        3.0_f32.to_le_bytes().to_vec(),
    ];
    (tensor, chunks)
}

fn decoded(offset: u64) -> ReadInto<'static> {
    ReadInto {
        decode: true,
        offset,
        role: None,
    }
}

#[test]
fn unaligned_cross_row_decode_never_reads_unrelated_weight_or_scale_chunks() {
    let (tensor, chunks) = fp8();
    let (_dir, component) = fixture(tensor, &chunks, &[1, 2, 4, 5]);
    let mut buf = [0u8; 17];
    component.read_into("w", &mut buf, &decoded(19)).unwrap();
    let expected: Vec<u8> = [2., 4., 6., 8., 12., 9., 6., 3.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    assert_eq!(buf, expected[3..20]);
    assert!(
        component.read_decoded("w").is_err(),
        "missing chunks must stay absent"
    );
}

#[test]
fn invalid_and_empty_decoded_ranges_do_not_open_chunks() {
    let (tensor, chunks) = fp8();
    let (_dir, component) = fixture(tensor, &chunks, &[]);
    for offset in [0, 1, 48] {
        component.read_into("w", &mut [], &decoded(offset)).unwrap();
    }
    for offset in [48, u64::MAX] {
        let mut dst = [42];
        let err = component
            .read_into("w", &mut dst, &decoded(offset))
            .unwrap_err();
        assert_eq!(err.kind, Kind::Invalid);
        assert_eq!(dst, [42]);
    }
    let err = component.read_into("w", &mut [], &decoded(49)).unwrap_err();
    assert_eq!(err.kind, Kind::Invalid);
}

fn int8(scheme: Encoding) -> (Tensor, Vec<Vec<u8>>) {
    let (mut tensor, chunks) = fp8();
    let Body::Encoded { encoding, parts } = &mut tensor.body else {
        unreachable!()
    };
    *encoding = scheme;
    parts[1].dtype = Dtype::I8;
    (tensor, chunks)
}

#[test]
fn unsliceable_scheme_requires_an_explicit_full_decode() {
    let (tensor, chunks) = int8(Encoding::int8_rowwise());
    let (_dir, offline) = fixture(tensor.clone(), &chunks, &[]);
    let err = offline
        .read_into("w", &mut [0; 3], &decoded(1))
        .unwrap_err();
    assert_eq!(err.kind, Kind::Unsupported);
    assert!(err.detail.contains("read_decoded"));
    offline.read_into("w", &mut [], &decoded(1)).unwrap();

    let (_dir, component) = fixture(tensor, &chunks, &[0, 1, 2, 3, 4, 5]);
    let expected = component.read_decoded("w").unwrap();
    let mut full = vec![0; expected.len()];
    component.read_into("w", &mut full, &decoded(0)).unwrap();
    assert_eq!(full, expected);
    let err = component
        .read_into("w", &mut [0; 3], &decoded(1))
        .unwrap_err();
    assert_eq!(err.kind, Kind::Unsupported);
    assert!(err.detail.contains("read_decoded"));
}

#[test]
fn stored_ranges_still_read_raw_bytes_without_decoding() {
    let (tensor, chunks) = int8(Encoding::int8_rowwise());
    let (_dir, component) = fixture(tensor, &chunks, &[1, 2]);
    let mut options = ReadInto {
        role: Some("weight"),
        offset: 7,
        ..Default::default()
    };
    let mut out = [0; 3];
    component.read_into("w", &mut out, &options).unwrap();
    assert_eq!(out, [0x48, 0x48, 0x44]);
    options.decode = true;
    let err = component.read_into("w", &mut out, &options).unwrap_err();
    assert_eq!(err.kind, Kind::Invalid);
}

#[test]
fn scheme_metadata_is_checked_before_reading_parts() {
    let (tensor, chunks) = int8(Encoding::int8_convrot(3)); // Invalid rotation parameter.
    let (_dir, component) = fixture(tensor, &chunks, &[]);
    for len in [1, 48] {
        let err = component
            .read_into("w", &mut vec![0; len], &decoded(0))
            .unwrap_err();
        assert_eq!(err.kind, Kind::Decode);
    }
}

#[test]
fn decoder_failure_leaves_the_destination_unchanged() {
    // The codec checks column divisibility in the decoder, after reading.
    let (tensor, chunks) = int8(Encoding::int8_convrot(16)); // Only four columns.
    let (_dir, component) = fixture(tensor, &chunks, &[1, 4]);
    let mut out = [42; 3];
    let err = component
        .read_into("w", &mut out, &decoded(17))
        .unwrap_err();
    assert_eq!(err.kind, Kind::Decode);
    assert_eq!(out, [42; 3]);
}

fn check_range(component: &Component, expected: &[u8], start: usize, stop: usize) {
    let mut out = vec![0; stop - start];
    component
        .read_into("w", &mut out, &decoded(start as u64))
        .unwrap();
    assert_eq!(
        &out,
        &expected[start..stop],
        "logical bytes {start}..{stop}"
    );
}

#[test]
fn every_int8_convrot_f16_byte_range_matches_full_decode() {
    let (mut tensor, chunks) = int8(Encoding::int8_convrot(4));
    tensor.dtype = Dtype::F16;
    let (_dir, component) = fixture(tensor, &chunks, &[0, 1, 2, 3, 4, 5]);
    let expected = component.read_decoded("w").unwrap();
    for start in 0..=expected.len() {
        for stop in start..=expected.len() {
            check_range(&component, &expected, start, stop);
        }
    }
}

fn floats(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values.into_iter().flat_map(f32::to_le_bytes).collect()
}

#[test]
fn grouped_nibbles_cut_with_group_and_row_scales_and_a_whole_codebook() {
    let tensor = Tensor {
        key: "w".into(),
        dtype: Dtype::F32,
        shape: vec![3, 32],
        body: Body::Encoded {
            encoding: Encoding::w4a8_convrot(16),
            parts: vec![
                part("weight", Dtype::I8, &[3, 16], 0),
                part("group_scale", Dtype::F8_E4M3, &[3, 2], 1),
                part("scale", Dtype::F32, &[3], 2),
                part("codebook", Dtype::F32, &[16], 3),
            ],
        },
    };
    let chunks = vec![
        (0..48).collect(),
        vec![0x38, 0x40, 0x34, 0x3c, 0x48, 0x44],
        floats([2., 3., 4.]),
        floats((0..16).map(|i| i as f32 - 7.)),
    ];
    let (_dir, component) = fixture(tensor, &chunks, &[0, 1, 2, 3]);
    let expected = component.read_decoded("w").unwrap();
    for (start, stop) in [(127, 129), (131, 239), (252, 381), (383, 384)] {
        check_range(&component, &expected, start, stop);
    }
}

fn nvfp4(layout: ScaleLayout) -> Encoding {
    Encoding::nvfp4(GlobalScale::Multiply, NibbleOrder::LowFirst, layout)
}

#[test]
fn nvfp4_stacked_matrices_cut_per_matrix_values_and_preserve_column_scales() {
    let tensor = Tensor {
        key: "w".into(),
        dtype: Dtype::BF16,
        shape: vec![3, 2, 16],
        body: Body::Encoded {
            encoding: nvfp4(ScaleLayout::RowMajor),
            parts: vec![
                part("weight", Dtype::F4, &[3, 2, 16], 0),
                part("scale", Dtype::F8_E4M3, &[3, 2, 1], 1),
                part("scale_2", Dtype::F32, &[1, 3], 2),
                part("pre_quant_scale", Dtype::F32, &[16], 3),
                part("input_scale", Dtype::F32, &[3, 1], 4),
            ],
        },
    };
    let chunks = vec![
        (1..=48).collect(),
        vec![0x38, 0x40, 0x34, 0x3c, 0x48, 0x44],
        floats([2., 3., 4.]),
        floats((1..=16).map(|i| i as f32)),
        floats([1., 2., 3.]),
    ];
    let (_dir, component) = fixture(tensor, &chunks, &[0, 1, 2, 3, 4]);
    let expected = component.read_decoded("w").unwrap();
    for (start, stop) in [(63, 65), (65, 127), (93, 163), (132, 192)] {
        check_range(&component, &expected, start, stop);
    }
}

#[test]
fn nvfp4_cublas_scales_without_a_declared_cut_require_a_whole_read() {
    let tensor = Tensor {
        key: "w".into(),
        dtype: Dtype::BF16,
        shape: vec![129, 16],
        body: Body::Encoded {
            encoding: nvfp4(ScaleLayout::Cublas128x4),
            parts: vec![
                part("weight", Dtype::F4, &[129, 16], 0),
                part("scale", Dtype::F8_E4M3, &[256, 4], 2),
                part("scale_2", Dtype::F32, &[1], 4),
            ],
        },
    };
    let chunks = vec![
        vec![0x23; 128 * 8],
        vec![0x45; 8],
        vec![0x38; 512],
        vec![0x40; 512],
        floats([3.]),
    ];
    let (_all, component) = fixture(tensor.clone(), &chunks, &[0, 1, 2, 3, 4]);
    let expected = component.read_decoded("w").unwrap();
    check_range(&component, &expected, 0, expected.len());

    // The codec deliberately declines cuBLAS cuts, even at a tile boundary.
    let (_empty, offline) = fixture(tensor, &chunks, &[]);
    let err = offline
        .read_into("w", &mut [0; 32], &decoded(4096))
        .unwrap_err();
    assert_eq!(err.kind, Kind::Unsupported);
}
