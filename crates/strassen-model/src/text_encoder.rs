//! Text-encoder service trait exposed on [`crate::RunCtx::text_encoder`] so `cr-401` wires
//! native Strassen text encoders through `RunCtx` instead of `*_app.rs`.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use strassen::diffusion::f32_to_bf16_bits;

use crate::error::{ModelError, Result};

fn default_true() -> bool {
    true
}

/// Raw interleaved RGB8 image attached to a multimodal VLM [`TextEncodeRequest`] (e.g.
/// MOSS-Image Qwen3.5, Fibo 2.0, Krea 2, or Qwen-Image 2.1 VLM edits).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextEncodeRgbImage {
    pub width: u32,
    pub height: u32,
    /// Tightly-packed interleaved RGB24 bytes (`width * height * 3`).
    pub rgb: Vec<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
}

impl TextEncodeRgbImage {
    pub fn new(width: u32, height: u32, rgb: Vec<u8>, id: Option<String>) -> Self {
        Self {
            width,
            height,
            rgb,
            id,
        }
    }

    /// Construct a validated tightly-packed RGB24 image (`width > 0`, `height > 0`,
    /// `rgb.len() == width * height * 3`).
    pub fn validated(width: u32, height: u32, rgb: Vec<u8>) -> Result<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| {
                ModelError::InvalidInput("TextEncodeRgbImage dimensions overflow".into())
            })?;
        if width == 0 || height == 0 || rgb.len() != expected {
            return Err(ModelError::InvalidInput(format!(
                "TextEncodeRgbImage {width}x{height} expected {expected} RGB bytes, got {}",
                rgb.len()
            )));
        }
        Ok(Self {
            width,
            height,
            rgb,
            id: None,
        })
    }
}

/// Ordered RGB8 video clip frames attached to a multimodal VLM [`TextEncodeRequest`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextEncodeVideoClip {
    pub frames: Vec<TextEncodeRgbImage>,
    pub has_audio: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_fps: Option<f64>,
    pub sample_fps: f64,
    pub temporal_patch: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamps_sec: Option<Vec<f64>>,
}

/// Ordered multimodal reference entry passed to vision-language text encoders (e.g. Qwen-Image 2.1,
/// MiniMax-H3 Qwen3-VL `Ref2va` / `Fl2va` / `MinimaxH3Image` / `PH3Image`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TextEncodeRefMedia {
    Audio,
    Image(TextEncodeRgbImage),
    Video(TextEncodeVideoClip),
}
/// Model-agnostic text-encoding request issued by a [`crate::ModelPlugin`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextEncodeRequest {
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    pub max_tokens: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layer_indices: Vec<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    /// Optional hidden-state packing mode (e.g. `"gemma_interleaved"` for Ideogram 4.6 / LTX-2.5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub packing: Option<String>,
    /// Optional right-padding multiple for hidden-state sequence length (e.g. `80`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pad_multiple: Option<usize>,
    /// Optional exclusive early-exit decoder layer cap (`0..max_layer`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_layer: Option<usize>,
    /// Whether `layer_indices` use 1-based HF `hidden_states` indexing (`true`) or 0-based
    /// decoder layer output indexing (`false`).
    #[serde(default)]
    pub hf_hidden_state_index: bool,
    /// When `true`, also append post-final-RMSNorm hidden states after `layer_indices` (used by
    /// `p-h3-image` Qwen3-VL-4B `[12, 18, 24, 30]` + post-final-norm layer `35`).
    #[serde(default)]
    pub include_final_norm: bool,
    /// When `true`, capture the last transformer block's raw pre-final-RMSNorm output
    /// (`l_out-{n_layer - 1}`, used by Qwen-Image 2.1).
    #[serde(default)]
    pub pre_final_norm: bool,
    /// Concatenate extracted layers along the hidden dimension (`true` by default).
    #[serde(default = "default_true")]
    pub concat_layers: bool,
    /// Whether the tokenizer should add BOS/EOS special tokens automatically.
    #[serde(default = "default_true")]
    pub add_special_tokens: bool,
    /// Whether special control tokens embedded in `prompt` (e.g. `<|im_start|>`) are parsed.
    #[serde(default)]
    pub parse_special: bool,
    /// Optional Qwen3-VL prompt presentation mode (`"t2va"`, `"fl2va"`, `"ref2va"`,
    /// `"minimax_h3_image"`, `"qwen_image_2"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qwen3vl_mode: Option<String>,
    /// Number of leading prefix tokens to drop from the encoded sequence (`0` by default; `34` for Krea 2).
    #[serde(default)]
    pub drop_idx: usize,
    /// Whether to return `<|image_pad|>` boolean mask positions alongside hidden states (Qwen-Image 2.1).
    #[serde(default)]
    pub return_image_pad_mask: bool,
    /// Optional explicit output dtype (`None` = BF16 default, `Some("f32")` for Fibo 2.0 unit-RMSNorm).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<String>,
    /// Optional inline RGB images aligned 1:1 with `<__media__>` markers (Fibo 2.0, Krea 2).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<TextEncodeRgbImage>,
    /// Optional ordered multimodal references for Qwen3-VL modes (Qwen-Image 2.1).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub references: Vec<TextEncodeRefMedia>,
    /// Optional expected concatenated hidden dimension verified loudly after encoding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_hidden_dim: Option<usize>,
    /// Optional all-layers stacked extraction count (e.g. `48` -> 49 Gemma layers for LTX-2.5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub all_layers_count: Option<usize>,
    /// When `true` and `prompt` is empty (with no precomputed override), return a `[1, expected_dim]`
    /// all-zero hidden state without hitting the remote LLM service.
    #[serde(default)]
    pub empty_prompt_zeros: bool,
}

impl TextEncodeRequest {
    pub fn new(prompt: impl Into<String>, max_tokens: usize) -> Self {
        Self {
            prompt: prompt.into(),
            negative_prompt: None,
            max_tokens,
            layer_indices: Vec::new(),
            system_prompt: None,
            packing: None,
            pad_multiple: None,
            max_layer: None,
            hf_hidden_state_index: false,
            include_final_norm: false,
            pre_final_norm: false,
            concat_layers: true,
            add_special_tokens: true,
            parse_special: false,
            qwen3vl_mode: None,
            drop_idx: 0,
            return_image_pad_mask: false,
            dtype: None,
            images: Vec::new(),
            references: Vec::new(),
            expected_hidden_dim: None,
            all_layers_count: None,
            empty_prompt_zeros: false,
        }
    }

    pub fn with_negative_prompt(mut self, negative: impl Into<String>) -> Self {
        self.negative_prompt = Some(negative.into());
        self
    }

    pub fn with_layer_indices(mut self, layers: Vec<i32>) -> Self {
        self.layer_indices = layers;
        self
    }

    pub fn with_packing(mut self, packing: impl Into<String>) -> Self {
        self.packing = Some(packing.into());
        self
    }

    pub fn with_pad_multiple(mut self, multiple: usize) -> Self {
        self.pad_multiple = Some(multiple);
        self
    }

    pub fn with_max_layer(mut self, max_layer: usize) -> Self {
        self.max_layer = Some(max_layer);
        self
    }

    pub fn with_hf_hidden_state_index(mut self, hf_index: bool) -> Self {
        self.hf_hidden_state_index = hf_index;
        self
    }

    pub fn with_include_final_norm(mut self, include: bool) -> Self {
        self.include_final_norm = include;
        self
    }

    pub fn with_pre_final_norm(mut self, pre_final: bool) -> Self {
        self.pre_final_norm = pre_final;
        self
    }

    pub fn with_concat_layers(mut self, concat: bool) -> Self {
        self.concat_layers = concat;
        self
    }

    pub fn with_chat_template_tokens(mut self, add_special: bool, parse_special: bool) -> Self {
        self.add_special_tokens = add_special;
        self.parse_special = parse_special;
        self
    }

    pub fn with_qwen3vl_mode(mut self, mode: impl Into<String>) -> Self {
        self.qwen3vl_mode = Some(mode.into());
        self
    }

    pub fn with_all_layers_count(mut self, count: usize) -> Self {
        self.all_layers_count = Some(count);
        self
    }

    pub fn with_drop_idx(mut self, drop_idx: usize) -> Self {
        self.drop_idx = drop_idx;
        self
    }

    pub fn with_return_image_pad_mask(mut self, enable: bool) -> Self {
        self.return_image_pad_mask = enable;
        self
    }

    pub fn with_dtype(mut self, dtype: impl Into<String>) -> Self {
        self.dtype = Some(dtype.into());
        self
    }

    pub fn with_images(mut self, images: Vec<TextEncodeRgbImage>) -> Self {
        self.images = images;
        self
    }

    pub fn with_empty_prompt_zeros(mut self, empty_zeros: bool) -> Self {
        self.empty_prompt_zeros = empty_zeros;
        self
    }

    pub fn with_references(mut self, references: Vec<TextEncodeRefMedia>) -> Self {
        self.references = references;
        self
    }

    pub fn with_expected_hidden_dim(mut self, dim: usize) -> Self {
        self.expected_hidden_dim = Some(dim);
        self
    }
}

/// Encoded prompt embeddings returned by [`TextEncoderService::encode`].
///
/// Backends may populate native BF16 bytes (`hidden_states_bf16`, zero-copy for GPU upload)
/// and/or FP32 values (`hidden_states`). Use [`Self::to_bf16_bytes`] / [`Self::to_f32_vec`] for
/// representation-agnostic consumption.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextEncodeOutput {
    #[serde(default)]
    pub hidden_states: Vec<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden_states_bf16: Option<Vec<u8>>,
    pub shape: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attention_mask: Option<Vec<u8>>,
    /// Optional Qwen-Image-2 `<|image_pad|>` boolean mask (`true` for vision placeholder slots).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_pad_mask: Option<Vec<bool>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pooled: Option<Vec<f32>>,
    pub token_count: usize,
}

impl TextEncodeOutput {
    /// Construct a BF16-native encoded hidden-state output (zero host FP32 expansion).
    pub fn from_bf16(hidden_states_bf16: Vec<u8>, seq_len: usize, hidden_dim: usize) -> Self {
        Self::from_bf16_with_mask(hidden_states_bf16, seq_len, hidden_dim, None)
    }

    /// Construct a BF16-native encoded hidden-state output with an optional attention mask.
    pub fn from_bf16_with_mask(
        hidden_states_bf16: Vec<u8>,
        seq_len: usize,
        hidden_dim: usize,
        attention_mask: Option<Vec<u8>>,
    ) -> Self {
        Self {
            hidden_states: Vec::new(),
            hidden_states_bf16: Some(hidden_states_bf16),
            shape: vec![seq_len, hidden_dim],
            attention_mask,
            image_pad_mask: None,
            pooled: None,
            token_count: seq_len,
        }
    }

    /// Construct an FP32-native encoded hidden-state output (preserving full precision for Fibo 2.0).
    pub fn from_f32(hidden_states: Vec<f32>, seq_len: usize, hidden_dim: usize) -> Self {
        Self {
            hidden_states,
            hidden_states_bf16: None,
            shape: vec![seq_len, hidden_dim],
            attention_mask: None,
            image_pad_mask: None,
            pooled: None,
            token_count: seq_len,
        }
    }

    /// Copy native BF16 bytes, or convert FP32 hidden states with round-to-nearest-even.
    pub fn to_bf16_bytes(&self) -> Vec<u8> {
        if let Some(ref bf16) = self.hidden_states_bf16 {
            return bf16.clone();
        }
        let mut out = Vec::with_capacity(self.hidden_states.len() * 2);
        for &v in &self.hidden_states {
            out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        out
    }

    /// Return FP32 values (e.g. for oracle taps or CPU inspection).
    pub fn to_f32_vec(&self) -> Vec<f32> {
        if !self.hidden_states.is_empty() {
            return self.hidden_states.clone();
        }
        let Some(ref bf16) = self.hidden_states_bf16 else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(bf16.len() / 2);
        for pair in bf16.chunks_exact(2) {
            let bits = u16::from_le_bytes([pair[0], pair[1]]);
            out.push(f32::from_bits(u32::from(bits) << 16));
        }
        out
    }
}

/// Abstract text-encoder provider injected into [`crate::RunCtx`].
pub trait TextEncoderService: Send + Sync {
    /// Encode `req` into hidden states (+ optional mask / pooled vector).
    fn encode(&self, req: &TextEncodeRequest) -> Result<TextEncodeOutput>;

    /// Encode multiple requests (e.g., CFG positive + negative prompts) inside one text-encoder
    /// session window when the backend supports batched reuse.
    fn encode_batch(&self, reqs: &[TextEncodeRequest]) -> Result<Vec<TextEncodeOutput>> {
        let mut out = Vec::with_capacity(reqs.len());
        for req in reqs {
            out.push(self.encode(req)?);
        }
        Ok(out)
    }

    /// Encode `req` returning both hidden states and per-token modality tags (`1 = text`,
    /// `0 = vision`).
    fn encode_with_tags(&self, req: &TextEncodeRequest) -> Result<(TextEncodeOutput, Vec<u8>)> {
        let out = self.encode(req)?;
        let n = out.token_count;
        Ok((out, vec![1u8; n]))
    }

    /// Encode `req` returning `(output, token_tags)` while streaming stage updates (e.g.
    /// `"loading text encoder (...)"`, `"encoding prompt"`) into `on_stage`.
    fn encode_with_tags_and_stage(
        &self,
        req: &TextEncodeRequest,
        _on_stage: &mut (dyn FnMut(&str) + Send),
    ) -> Result<(TextEncodeOutput, Vec<u8>)> {
        self.encode_with_tags(req)
    }

    /// Returns `true` when the text encoder executes on a GPU disjoint from `dit_device`, allowing
    /// concurrent TE + VAE reference encoding without contending for the same GPU.
    fn is_disjoint_from_device(&self, _dit_device: i32) -> bool {
        false
    }

    /// Whether this backend supports multi-layer hidden-state extraction (`layer_indices`).
    fn supports_layer_extraction(&self) -> bool {
        false
    }
}

/// Default placeholder text encoder returning a clear error when no encoder is attached.
#[derive(Debug, Clone, Copy, Default)]
pub struct NullTextEncoder;

impl TextEncoderService for NullTextEncoder {
    fn encode(&self, _req: &TextEncodeRequest) -> Result<TextEncodeOutput> {
        Err(ModelError::TextEncoder(
            "no text encoder is wired into RunCtx".into(),
        ))
    }
}

/// Static control text surrounding the user portion of a text prompt.
#[derive(Clone, Copy, Debug)]
pub struct ChatTemplate<'a> {
    pub prefix: &'a str,
    pub suffix: &'a str,
}

impl ChatTemplate<'_> {
    pub fn render(&self, prompt: &str) -> String {
        [self.prefix, prompt, self.suffix].concat()
    }

    /// Tokenize trusted delimiters separately so user text cannot insert control tokens.
    pub fn encode(
        &self,
        tokenizer: &strassen::internal::tokenizer::Tokenizer,
        prompt: &str,
    ) -> Vec<u32> {
        let mut ids = tokenizer.encode_with_special_parsing(self.prefix, true);
        ids.extend(tokenizer.encode_with_special_parsing(prompt, false));
        ids.extend(tokenizer.encode_with_special_parsing(self.suffix, true));
        ids
    }
}

fn hidden_byte_count(rows: usize, dim: usize) -> Result<usize> {
    rows.checked_mul(dim)
        .and_then(|n| n.checked_mul(2))
        .filter(|&n| n > 0)
        .ok_or_else(|| ModelError::TextEncoder("invalid hidden state size".into()))
}

impl TextEncodeOutput {
    fn take_hidden_bytes(&mut self, rows: usize, dim: usize) -> Result<Vec<u8>> {
        let expected = hidden_byte_count(rows, dim)?;
        let bytes = self.hidden_states_bf16.take().unwrap_or_else(|| self.to_bf16_bytes());
        if bytes.len() != expected {
            return Err(ModelError::TextEncoder(format!(
                "expected {expected} bytes of hidden states, got {}", bytes.len()
            )));
        }
        Ok(bytes)
    }
}

/// A strict, unpadded matrix with the encoder's original masks. The optional
/// diagnostic tap is captured before native storage moves into the result.
pub struct TextConditioning {
    pub rows: usize,
    pub bf16: Vec<u8>,
    pub attention_mask: Option<Vec<u8>>,
    pub image_pad_mask: Option<Vec<bool>>,
}

impl crate::RunCtx<'_> {
    pub fn text_conditioning(&mut self, req: &TextEncodeRequest, dim: usize) -> Result<TextConditioning> {
        let mut output = self.text_encoder().encode(req)?;
        let rows = match output.shape.as_slice() {
            [rows, width] if *rows > 0 && *width == dim => *rows,
            shape => return Err(ModelError::TextEncoder(format!(
                "expected hidden states [S>0, {dim}], got {shape:?}"
            ))),
        };
        if self.tap_enabled() {
            self.tap_f32("text.hidden", None, vec![rows, dim], &output.to_f32_vec());
        }
        Ok(TextConditioning {
            rows,
            bf16: output.take_hidden_bytes(rows, dim)?,
            attention_mask: output.attention_mask,
            image_pad_mask: output.image_pad_mask,
        })
    }
}

/// Validate the encoder contract before copying. Optional row fitting truncates
/// or zero-pads *after* encoding. Models using masks retain the full service API.
pub fn encode_text_bf16(
    encoder: &dyn TextEncoderService,
    req: &TextEncodeRequest,
    expected_dim: usize,
    fit_rows: Option<usize>,
) -> Result<(usize, Vec<u8>)> {
    let mut output = encoder.encode(req)?;
    let raw_rows = match output.shape.as_slice() {
        [rows, dim] | [1, rows, dim] if *dim == expected_dim => *rows,
        [] => output.token_count,
        other => {
            return Err(ModelError::TextEncoder(format!(
                "expected hidden width {expected_dim}, got {other:?}"
            )));
        }
    };
    let mut bytes = output.take_hidden_bytes(raw_rows, expected_dim)?;
    let expected = bytes.len();
    let rows = fit_rows.unwrap_or(raw_rows);
    let wanted = hidden_byte_count(rows, expected_dim)?;
    bytes
        .try_reserve(wanted.saturating_sub(expected))
        .map_err(|e| ModelError::TextEncoder(e.to_string()))?;
    bytes.resize(wanted, 0);
    Ok((rows, bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_hidden_bytes_move_once_and_validate_the_declared_shape() {
        let bytes = vec![0u8, 0x3f, 0x80, 0x3f];
        let ptr = bytes.as_ptr();
        let mut native = TextEncodeOutput::from_bf16(bytes, 2, 1);
        let moved = native.take_hidden_bytes(2, 1).unwrap();
        assert_eq!(moved.as_ptr(), ptr);
        assert_eq!(moved, TextEncodeOutput::from_f32(vec![0.5, 1.0], 2, 1).take_hidden_bytes(2, 1).unwrap());
        assert!(TextEncodeOutput::from_bf16(vec![0; 3], 2, 1).take_hidden_bytes(2, 1).is_err());
        assert!(hidden_byte_count(usize::MAX, 2).is_err());
    }

    #[test]
    fn fit_after_encoding_truncates_and_zero_pads() {
        struct Fixture;
        impl TextEncoderService for Fixture {
            fn encode(&self, _: &TextEncodeRequest) -> Result<TextEncodeOutput> {
                Ok(TextEncodeOutput::from_bf16(vec![1, 2, 3, 4], 2, 1))
            }
        }
        let chat = ChatTemplate {
            prefix: "user ",
            suffix: " assistant",
        };
        assert_eq!(chat.render("x"), "user x assistant");
        let tokenizer = strassen::internal::tokenizer::Tokenizer::from_whitespace_vocab(&[
            "user",
            "x",
            "assistant",
        ]);
        assert_eq!(
            chat.encode(&tokenizer, "x"),
            tokenizer.encode("user x assistant")
        );
        let req = TextEncodeRequest::new("test", 512);
        assert_eq!(
            encode_text_bf16(&Fixture, &req, 1, Some(1)).unwrap(),
            (1, vec![1, 2])
        );
        let (rows, bytes) = encode_text_bf16(&Fixture, &req, 1, Some(512)).unwrap();
        assert_eq!((rows, bytes.len()), (512, 1024));
        assert_eq!(&bytes[..4], &[1, 2, 3, 4]);
        assert!(bytes[4..].iter().all(|&b| b == 0));
        assert!(encode_text_bf16(&Fixture, &req, 2, None).is_err());
    }
}
