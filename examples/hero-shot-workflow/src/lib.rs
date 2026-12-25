//! Throwaway (never merged): writes one output file of `mb` MB.
#![forbid(unsafe_code)]
use cozy_sdk::{CozyCtx, CozyError};
use serde::{Deserialize, Serialize};
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Params { pub mb: usize, #[serde(default)] pub salt: u32 }
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Made { pub bytes: usize }
pub async fn make(ctx: &CozyCtx, params: Params) -> Result<Made, CozyError> {
    if params.mb > 0 {
        let mut s = params.salt.wrapping_mul(2_654_435_761) | 1;
        let mut b = Vec::with_capacity(params.mb * 1_000_000);
        while b.len() < params.mb * 1_000_000 { s ^= s << 13; s ^= s >> 17; s ^= s << 5; b.extend_from_slice(&s.to_le_bytes()); }
        let mut art = ctx.write_output("made", "application/octet-stream", &b).await?;
        ctx.emit_output("made", &mut art).await?;
    }
    Ok(Made { bytes: params.mb * 1_000_000 })
}
#[cfg(target_arch = "wasm32")]
cozy_sdk::export_package!(make);
