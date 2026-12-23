//! `int8.tensorwise`, `int8.rowwise`, `int8.columnwise` and `int8.convrot` (spec §6).

use super::affine::SIGNED_BYTES;
use super::fp8::SCALE;
use super::grid::Grid;
use super::plan::{Codes, Core, Elems, Post};
use super::rows::Follows;
use super::{Allowed, Ctx, Dtypes, Param, Part, Plan, Scheme, Shape, View, elem, logical, one};
use crate::format::Result;

const I8: Dtypes = &["I8"];
const F32: Dtypes = &["F32"];

/// The rotation every ConvRot scheme names: `H_B` of spec §6, `B = rotation_size`.
pub(super) const ROTATION: Param = Param {
    key: "rotation",
    allowed: Allowed::Text(&["kron_regular_h4"]),
};

/// Every stored ConvRot uses a power-of-four block, shared by all rotation schemes.
pub(super) const ROTATION_SIZE: Param = Param {
    key: "rotation_size",
    allowed: Allowed::Uint(&[4, 16, 64, 256, 1024, 4096, 16384, 65536]),
};

pub(crate) const TENSORWISE: Scheme = Scheme {
    name: "int8.tensorwise",
    view: View::Flat,
    params: &[],
    parts: &[
        Part::req("weight", I8, logical),
        Part::req("scale", SCALE, one),
        Part::opt("input_scale", F32, one),
    ],
    decode: |c| Ok(scaled(c, Grid::Tensor).into()),
};

pub(crate) const ROWWISE: Scheme = Scheme {
    name: "int8.rowwise",
    view: View::Matrix,
    params: &[],
    parts: &[
        Part::req("weight", I8, logical),
        Part::req("scale", SCALE, |c| Grid::Row.shape(c)),
    ],
    decode: |c| Ok(scaled(c, Grid::Row).into()),
};

pub(crate) const COLUMNWISE: Scheme = Scheme {
    name: "int8.columnwise",
    view: View::Matrix,
    params: &[],
    parts: &[
        Part::req("weight", I8, logical),
        Part::req("scale", SCALE, |c| Grid::Col.shape(c)),
    ],
    decode: |c| Ok(scaled(c, Grid::Col).into()),
};

pub(crate) const CONVROT: Scheme = Scheme {
    name: "int8.convrot",
    view: View::Matrix,
    params: &[ROTATION, ROTATION_SIZE],
    parts: &[
        Part::req("weight", I8, convrot_shape).rows(Follows::Logical),
        Part::req("scale", SCALE, |c| Grid::Row.shape(c)).rows(Follows::Grid(|_| Grid::Row)),
    ],
    decode: convrot,
};

/// `q × s(i, j)`.
fn scaled<'a>(c: &Ctx<'a>, grid: Grid) -> Codes<'a> {
    Codes::new(c.source("weight"), SIGNED_BYTES, c.elements("scale"), grid)
}

/// Validate the final axis during metadata checks as well as host and device planning.
fn convrot_shape(c: &Ctx) -> Result<Shape> {
    let block = c.uint("rotation_size");
    if !c.cols.is_multiple_of(block) {
        return Err(c.fail(format!(
            "{} columns are not whole blocks of {block}",
            c.cols
        )));
    }
    logical(c)
}

/// `(y × s[i]) × 2^−k` with `y` each group of `B = 4^k` times `H_B` (spec §6 `int8.convrot`).
fn convrot<'a>(c: &Ctx<'a>) -> Result<Plan<'a>> {
    let block = c.uint("rotation_size");
    let unit = elem::pow2(-(block.trailing_zeros() as i32 / 2));
    Ok(Plan {
        core: Core::Rotated {
            codes: scaled(c, Grid::Row),
            block,
        },
        post: Post::One(Elems::f32(unit)),
    })
}

#[cfg(test)]
mod tests {
    use crate::format::decode::{
        PartBytes, PartMetadata, check, check_metadata, decode, planned_sources, rows,
    };
    use crate::format::{Dtype, Encoding, Error};
    use std::collections::BTreeMap;

    #[test]
    fn convrot_metadata_and_decode_require_whole_blocks_in_each_row() {
        // 12 total elements form three four-element blocks, but neither row
        // of [2, 6] can be rotated independently. [2, 4] tests a larger block.
        for (cols, block) in [(6, 4), (4, 16)] {
            let shape = [2, cols];
            let encoding = Encoding::int8_convrot(block);
            let weight = vec![0; (2 * cols) as usize];
            let parts = two_rows(&shape, &weight, &[0; 8]);
            let metadata = metadata(&parts);
            let expected = decode(&Dtype::F32, &shape, &encoding, &parts).unwrap_err();
            assert!(matches!(&expected, Error::Decode(msg) if msg.contains("whole blocks")));
            for result in [
                check_metadata(&Dtype::F32, &shape, &encoding, &metadata),
                check(&Dtype::F32, &shape, &encoding, &parts),
                rows::rows(&Dtype::F32, &shape, &encoding, &metadata).map(drop),
                planned_sources(&Dtype::F32, &shape, &encoding, &metadata, |_, _| Ok(())),
            ] {
                assert_eq!(result.unwrap_err().to_string(), expected.to_string());
            }
        }
    }

    #[test]
    fn convrot_valid_blocks_preserve_rotation_and_row_scales() {
        let shape = [2, 8];
        let encoding = Encoding::int8_convrot(4);
        let weight = [1, 0, 0, 0, 0, 0, 0, 1].repeat(2);
        let scale = [2.0_f32, 4.0].map(f32::to_le_bytes);
        let parts = two_rows(&shape, &weight, scale.as_flattened());
        let metadata = metadata(&parts);
        check_metadata(&Dtype::F32, &shape, &encoding, &metadata).unwrap();
        check(&Dtype::F32, &shape, &encoding, &parts).unwrap();
        let rows = rows::rows(&Dtype::F32, &shape, &encoding, &metadata)
            .unwrap()
            .unwrap();
        assert_eq!((rows.count, rows.tile), (2, 1));
        planned_sources(&Dtype::F32, &shape, &encoding, &metadata, |_, g| {
            assert_eq!((g.rows, g.cols), (2, 8));
            Ok(())
        })
        .unwrap();
        // First and last rows of H4 per block, times each row's scale / 2.
        let expected = [
            1., 1., 1., -1., -1., 1., 1., 1., 2., 2., 2., -2., -2., 2., 2., 2.,
        ]
        .map(f32::to_le_bytes);
        let bytes = decode(&Dtype::F32, &shape, &encoding, &parts).unwrap();
        assert_eq!(bytes, expected.as_flattened());
    }

    fn two_rows<'a>(
        shape: &'a [u64],
        weight: &'a [u8],
        scale: &'a [u8],
    ) -> BTreeMap<&'static str, PartBytes<'a>> {
        BTreeMap::from([
            (
                "weight",
                PartBytes {
                    dtype: &Dtype::I8,
                    shape,
                    bytes: weight,
                },
            ),
            (
                "scale",
                PartBytes {
                    dtype: &Dtype::F32,
                    shape: &[2],
                    bytes: scale,
                },
            ),
        ])
    }

    fn metadata<'a>(parts: &BTreeMap<&'a str, PartBytes<'a>>) -> Vec<PartMetadata<'a>> {
        parts
            .iter()
            .map(|(&role, p)| PartMetadata {
                role,
                dtype: p.dtype,
                shape: p.shape,
                len: p.bytes.len(),
            })
            .collect()
    }
}
