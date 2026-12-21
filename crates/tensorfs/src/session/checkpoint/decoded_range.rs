//! Decode the enclosing legal row range of an encoded tensor using the same
//! codec as a full read. Stored byte ranges are always relative to a role.
use super::*;
use format::decode::{
    check_metadata,
    rows::{tensor_rows, Cut, Rows},
    PartMetadata,
};

/// A portion of a stored part with its shape in the smaller logical tensor.
struct Window<'a> {
    part: &'a format::Part,
    shape: Vec<u64>,
    offset: u64,
    len: usize,
}

impl Component {
    pub(super) fn read_decoded_range(
        &self,
        tensor: &format::Tensor,
        encoding: &format::Encoding,
        offset: u64,
        out: &mut [u8],
    ) -> Result<()> {
        let key = &tensor.key;
        let total = tensor
            .dtype
            .byte_len(&tensor.shape)
            .ok_or_else(|| Failure {
                kind: Kind::Decode,
                detail: format!("{key}: unknown or overflowing logical size"),
            })?;
        let len = out.len() as u64;
        let Some(end) = offset.checked_add(len).filter(|&end| end <= total) else {
            return fail(
                Kind::Invalid,
                format!("{key}: {len} bytes from {offset} of {total}"),
            );
        };
        if out.is_empty() {
            return Ok(());
        }

        // Validate the original metadata before opening any objects. Even a
        // scheme without a legal cut can still be explicitly read in full.
        let plan = tensor_rows(tensor)?;
        if offset == 0 && end == total {
            let decoded = self.read_decoded(key)?;
            if decoded.len() != out.len() {
                return fail(Kind::Decode, format!("{key}: inconsistent decoded length"));
            }
            out.copy_from_slice(&decoded);
            return Ok(());
        }
        let Some(rows) = plan else {
            return fail(Kind::Unsupported, format!(
                "{key}: {} has no legal row cuts for this layout, use read_decoded for a full decode",
                encoding.scheme
            ));
        };

        // The codec checked a nonempty F32, F16 or BF16 tensor with a nonzero
        // first extent. Round both ends outwards, including a short last tile.
        let stride = total / rows.count;
        let first = (offset / stride / rows.tile) * rows.tile;
        let stop = end
            .div_ceil(stride)
            .div_ceil(rows.tile)
            .saturating_mul(rows.tile)
            .min(rows.count);
        let mut shape = tensor.shape.clone();
        shape[0] = stop - first;
        let windows = plan_windows(tensor, &rows, first, stop)?;
        let decoded = self.decode_windows(tensor, encoding, &shape, &windows)?;
        if decoded.len() as u64 != shape[0] * stride {
            return fail(
                Kind::Decode,
                format!("{key}: inconsistent decoded range length"),
            );
        }
        let start = (offset - first * stride) as usize;
        out.copy_from_slice(&decoded[start..start + out.len()]);
        Ok(())
    }

    fn decode_windows(
        &self,
        tensor: &format::Tensor,
        encoding: &format::Encoding,
        shape: &[u64],
        windows: &[Window<'_>],
    ) -> Result<Vec<u8>> {
        let key = &tensor.key;
        let metadata: Vec<_> = windows
            .iter()
            .map(|w| PartMetadata {
                role: &w.part.role,
                dtype: &w.part.dtype,
                shape: &w.shape,
                len: w.len,
            })
            .collect();
        check_metadata(&tensor.dtype, shape, encoding, &metadata)?;

        let mut payloads = Vec::with_capacity(windows.len());
        for w in windows {
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(w.len).map_err(|e| Failure {
                kind: Kind::Full,
                detail: format!("{key}: cannot allocate {} span: {e}", w.part.role),
            })?;
            bytes.resize(w.len, 0);
            self.read_part(key, &w.part.role, w.offset, &mut bytes)?;
            payloads.push(bytes);
        }
        let views = metadata
            .iter()
            .zip(&payloads)
            .map(|(m, bytes)| {
                (
                    m.role,
                    PartBytes {
                        dtype: m.dtype,
                        shape: m.shape,
                        bytes,
                    },
                )
            })
            .collect();
        Ok(format::decode(&tensor.dtype, shape, encoding, &views)?)
    }
}

/// Get byte spans from the codec and describe each span in the smaller tensor.
fn plan_windows<'a>(
    tensor: &'a format::Tensor,
    rows: &Rows,
    first: u64,
    stop: u64,
) -> Result<Vec<Window<'a>>> {
    let key = &tensor.key;
    let spans = rows.range(first, stop)?;
    let mut windows = Vec::with_capacity(spans.len());
    for (span, rule) in spans.iter().zip(&rows.parts) {
        // The codec's role order can differ from the header's part order.
        let part = tensor.part(span.role).ok_or_else(|| Failure {
            kind: Kind::Decode,
            detail: format!("{key}: missing part {}", span.role),
        })?;
        let mut stored = part.shape.clone();
        if let Cut::Tiles { rows: height, .. } = rule.cut {
            let all = rows.count.div_ceil(height);
            let take = (stop - first).div_ceil(height);
            // Proportion the stored extent by *tiles*, including padding on
            // scale grids. Count-only scales can have arbitrary dimensions.
            if let Some(head) = stored.first_mut().filter(|n| n.is_multiple_of(all)) {
                *head = *head / all * take;
            } else {
                // The codec has already checked the product against the part's byte length.
                let count = stored.iter().product::<u64>();
                if !count.is_multiple_of(all) {
                    return fail(
                        Kind::Decode,
                        format!("{key}: {} cuts through an element", part.role),
                    );
                }
                stored = vec![count / all * take];
            }
        }
        let len = usize::try_from(span.len).map_err(|_| Failure {
            kind: Kind::Full,
            detail: format!("{key}: {} span exceeds address space", part.role),
        })?;
        windows.push(Window {
            part,
            shape: stored,
            offset: span.offset,
            len,
        });
    }
    Ok(windows)
}
