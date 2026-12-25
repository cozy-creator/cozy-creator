use super::*;

fn fp8(encoding: Encoding, scale_rows: u64) -> Tensor {
    Tensor {
        key: "down.weight".into(),
        dtype: Dtype::BF16,
        shape: vec![2, 2],
        body: Body::Encoded {
            encoding,
            parts: vec![
                Part {
                    role: "weight".into(),
                    dtype: Dtype::F8_E4M3,
                    shape: vec![2, 2],
                    chunk: 0,
                    offset: 0,
                    length: 4,
                },
                Part {
                    role: "scale".into(),
                    dtype: Dtype::F32,
                    shape: vec![scale_rows],
                    chunk: 1,
                    offset: 0,
                    length: 4 * scale_rows,
                },
            ],
        },
    }
}

#[test]
fn canonical_fp8_accepts_only_complete_scale_geometry() {
    use crate::{Component, ObjectRef};
    for (scheme, count, valid) in [
        (Encoding::fp8_rowwise(), 2, true),
        (Encoding::fp8_rowwise(), 1, false),
        (Encoding::fp8_rowwise(), 3, false),
        (Encoding::fp8_tensorwise(), 1, true),
        (Encoding::fp8_tensorwise(), 2, false),
    ] {
        let name = scheme.scheme.clone();
        let component = Component {
            name: "model".into(),
            tensors: vec![fp8(scheme, count)],
            ..Default::default()
        };
        let header = Header::new(
            vec![ObjectRef::of(&[1; 4]), ObjectRef::of(&[2; 12])],
            None,
            vec![component],
            Metadata::new(),
        )
        .unwrap();
        let header = Header::from_cbor(&header.to_cbor().unwrap()).unwrap();
        let verdict = ExecLayout::validate_header(&header);
        assert_eq!(
            verdict.is_ok(),
            valid,
            "{name} scales={count} got {verdict:?}"
        );
        if valid {
            let t = header.tensor("model", "down.weight").unwrap();
            assert_eq!(
                ExecLayout::validate_canonical(t).unwrap().scheme_name(),
                Some(name.as_str())
            );
        } else {
            let err = verdict.unwrap_err().to_string();
            assert!(
                err.contains("down.weight") && err.contains("scale"),
                "{err}"
            );
        }
    }
}

#[test]
fn scale_role_alone_cannot_authorize_bad_fp8() {
    for defect in [
        "bytes",
        "extra_role",
        "duplicate_role",
        "logical",
        "code_shape",
    ] {
        let mut t = fp8(Encoding::fp8_rowwise(), 2);
        let Body::Encoded { parts, .. } = &mut t.body else {
            unreachable!()
        };
        match defect {
            "bytes" => parts[1].length -= 1,
            "extra_role" => parts.push(Part {
                role: "unexpected".into(),
                ..parts[1].clone()
            }),
            "duplicate_role" => parts.push(parts[1].clone()),
            "logical" => t.dtype = Dtype::I32,
            "code_shape" => parts[0].shape = vec![1, 4],
            _ => unreachable!(),
        }
        assert!(ExecLayout::validate_canonical(&t).is_err(), "{defect}");
    }
}

#[test]
fn canonical_tensorwise_scale_uses_its_own_rule() {
    let t = fp8(Encoding::fp8_tensorwise(), 1);
    assert_eq!(
        ExecLayout::validate_canonical(&t).unwrap().scheme_name(),
        Some("fp8.tensorwise")
    );
}

/// Of the encodings the format knows, exactly the listed ones aren't refused as one that can't run. The Hub chooses from that list.
#[test]
fn the_encodings_that_run_are_those_the_loaders_take() {
    let known: BTreeSet<&str> = crate::format::decode::SCHEMES.iter().map(|scheme| scheme.name).collect();
    let taken = known.iter().copied().filter(|scheme| {
        let verdict = ExecLayout::validate_encoding("w", &Encoding::of(scheme, &[]));
        !verdict.is_err_and(|why| why.to_string().contains("can't run"))
    });
    assert_eq!(taken.collect::<BTreeSet<_>>(), ExecLayout::schemes().collect());
}
