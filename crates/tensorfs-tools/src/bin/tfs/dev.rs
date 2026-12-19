//! `tfs dev ckpt`: a synthetic SDXL-shaped checkpoint written through the v2 writer, for
//! Tensorhub's tests and ours. Bytes are a splitmix64 stream keyed by each part's name, so a
//! reader can regenerate them. Unless `--plain`, attention and MLP weights are encoded with
//! every scheme (finite scales); one tensor spans two 64 MiB grid chunks at scale 1, and two
//! tensors share their bytes.

use std::io::Read;

use tensorfs::Result;
use tensorfs::format::{ClassRef, Dtype, Encoding, GlobalScale, NibbleOrder, ObjectRef, ScaleLayout};
use tensorfs::store::Store;
use tensorfs_tools::writer::{Data, PartData, Source, Writer};

pub(crate) struct Noise {
    state: u64,
    left: u64,
}

impl Noise {
    pub(crate) fn new(seed: &str, len: u64) -> Noise {
        // FNV-1a of the seed.
        let state = seed.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ b as u64).wrapping_mul(0x0100_0000_01b3)
        });
        Noise { state, left: len }
    }

    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn bytes(seed: &str, len: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(len as usize);
        Noise::new(seed, len)
            .read_to_end(&mut out)
            .expect("noise reads");
        out
    }
}

impl Read for Noise {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = (buf.len() as u64).min(self.left) as usize;
        for chunk in buf[..n].chunks_mut(8) {
            let word = self.next().to_le_bytes();
            chunk.copy_from_slice(&word[..chunk.len()]);
        }
        self.left -= n as u64;
        Ok(n)
    }
}

/// E4M3 bytes with the NaN codes moved one step down.
fn fp8(seed: &str, n: u64) -> Vec<u8> {
    let mut b = Noise::bytes(seed, n);
    b.iter_mut()
        .filter(|v| **v & 0x7f == 0x7f)
        .for_each(|v| *v ^= 1);
    b
}

/// `n` finite F32 scales near 1/64.
fn scales(seed: &str, n: u64) -> Vec<u8> {
    Noise::bytes(seed, n * 2)
        .chunks(2)
        .flat_map(|c| {
            ((1.0 + u16::from_le_bytes([c[0], c[1]]) as f32 / 65536.0) / 64.0).to_le_bytes()
        })
        .collect()
}

enum Scheme {
    Plain,
    Fp8Rowwise,
    Fp8Tensorwise,
    Int8Tensorwise,
    Int8Rowwise,
    Int8Convrot,
    Mxfp8,
    Nvfp4,
}

struct Item {
    component: &'static str,
    key: String,
    dtype: Dtype,
    shape: Vec<u64>,
    scheme: Scheme,
    seed: String,
}

fn plan(blocks: u64, scale: u64, plain: bool) -> Vec<Item> {
    let d = |x: u64| (x / scale).max(16) / 16 * 16;
    let item = |component, key: String, dtype, shape: Vec<u64>, scheme| Item {
        seed: format!("{component}/{key}"),
        component,
        key,
        dtype,
        shape,
        scheme: if plain { Scheme::Plain } else { scheme },
    };
    let mut v = Vec::new();
    for i in 0..blocks {
        let k = |s: &str| format!("down_blocks.{i}.{s}");
        let square = vec![d(2048), d(2048)];
        let convrot = if d(2048) % 256 == 0 {
            Scheme::Int8Convrot
        } else {
            Scheme::Fp8Rowwise
        };
        v.push(item(
            "unet",
            k("attn1.to_q.weight"),
            Dtype::BF16,
            square.clone(),
            Scheme::Fp8Rowwise,
        ));
        v.push(item(
            "unet",
            k("attn1.to_k.weight"),
            Dtype::BF16,
            square.clone(),
            convrot,
        ));
        v.push(item(
            "unet",
            k("attn1.to_v.weight"),
            Dtype::BF16,
            square.clone(),
            Scheme::Fp8Tensorwise,
        ));
        v.push(item(
            "unet",
            k("attn1.to_out.0.weight"),
            Dtype::BF16,
            square.clone(),
            Scheme::Plain,
        ));
        v.push(item(
            "unet",
            k("attn2.to_q.weight"),
            Dtype::BF16,
            square.clone(),
            Scheme::Mxfp8,
        ));
        v.push(item(
            "unet",
            k("attn2.to_k.weight"),
            Dtype::BF16,
            square.clone(),
            Scheme::Int8Rowwise,
        ));
        v.push(item(
            "unet",
            k("attn2.to_v.weight"),
            Dtype::BF16,
            square,
            Scheme::Int8Tensorwise,
        ));
        v.push(item(
            "unet",
            k("attn1.norm_q.weight"),
            Dtype::BF16,
            vec![d(64)],
            Scheme::Plain,
        ));
        v.push(item(
            "unet",
            k("ff.net.0.proj.weight"),
            Dtype::BF16,
            vec![d(2048), d(8192)],
            Scheme::Nvfp4,
        ));
        v.push(item(
            "unet",
            k("norm1.weight"),
            Dtype::BF16,
            vec![d(2048)],
            Scheme::Plain,
        ));
    }
    let embeddings = vec![d(8192), d(8192)];
    v.push(item(
        "text_encoder",
        "text_model.embeddings.token_embedding.weight".into(),
        Dtype::BF16,
        embeddings,
        Scheme::Plain,
    ));
    v.push(item(
        "text_encoder",
        "text_model.final_layer_norm.weight".into(),
        Dtype::F32,
        vec![d(1024)],
        Scheme::Plain,
    ));
    v.push(item(
        "vae",
        "decoder.conv_in.weight".into(),
        Dtype::F32,
        vec![d(512), d(512)],
        Scheme::Plain,
    ));
    let mut twin = item(
        "vae",
        "decoder.conv_out.weight".into(),
        Dtype::F32,
        vec![d(512), d(512)],
        Scheme::Plain,
    );
    twin.seed = "vae/decoder.conv_in.weight".into();
    v.push(twin);
    v
}

/// The configs: (component, class, config).
const CONFIGS: [(&str, [&str; 3], &str); 2] = [
    (
        "unet",
        ["diffusers", "0.35.1", "UNet2DConditionModel"],
        r#"{"_class_name":"UNet2DConditionModel","_diffusers_version":"0.35.1","block_out_channels":[320,640,1280],"in_channels":4}"#,
    ),
    (
        "text_encoder",
        ["transformers", "4.57.0", "CLIPTextModel"],
        r#"{"architectures":["CLIPTextModel"],"hidden_size":2048,"transformers_version":"4.57.0"}"#,
    ),
];

/// Writes the cozytensors; its header, pinned under its digest.
pub(crate) fn ckpt(store: &Store, blocks: u64, scale: u64, plain: bool, files: bool) -> Result<ObjectRef> {
    let mut w = Writer::open(store, None, None)?;
    w.before_commit(tensorfs_tools::family::reverify);
    if files {
        for (component, [library, version, name], config) in CONFIGS {
            let config = serde_json::from_str(config).expect("a config");
            w.component(component, ClassRef::new(library, version, name), config, None)?;
        }
        let vocab = "<pad>0</pad>\n<pad>1</pad>\n";
        let tokenizer = ClassRef::new("transformers", "4.57.0", "CLIPTokenizer");
        w.component("tokenizer", tokenizer, Default::default(), None)?
            .asset("vocab.txt", vocab.as_bytes())?;
    }
    for it in plan(blocks, scale, plain) {
        let (rows, cols) = (it.shape[0], it.shape.get(1).copied().unwrap_or(1));
        let seed = |role: &str| format!("{}#{role}", it.seed);
        let numel = rows * cols;
        let part = |role: &str, dtype: Dtype, shape: Vec<u64>, bytes: Vec<u8>| {
            (role.to_owned(), dtype, shape, bytes)
        };
        let (encoding, parts): (Encoding, Vec<_>) = match it.scheme {
            Scheme::Plain => {
                let len = it
                    .dtype
                    .byte_len(&it.shape)
                    .expect("plan sizes are whole bytes");
                let mut noise = Noise::new(&seed(""), len);
                w.get(it.component).put(
                    &it.key,
                    &it.dtype,
                    &it.shape,
                    Data::Plain(Source::Read(&mut noise)),
                )?;
                continue;
            }
            Scheme::Fp8Rowwise | Scheme::Fp8Tensorwise => (
                match it.scheme {
                    Scheme::Fp8Rowwise => Encoding::fp8_rowwise(),
                    _ => Encoding::fp8_tensorwise(),
                },
                vec![
                    part(
                        "weight",
                        Dtype::F8_E4M3,
                        it.shape.clone(),
                        fp8(&seed("weight"), numel),
                    ),
                    match it.scheme {
                        Scheme::Fp8Rowwise => part(
                            "scale",
                            Dtype::F32,
                            vec![rows],
                            scales(&seed("scale"), rows),
                        ),
                        _ => part("scale", Dtype::F32, vec![], scales(&seed("scale"), 1)),
                    },
                ],
            ),
            Scheme::Mxfp8 => (
                Encoding::mxfp8(ScaleLayout::RowMajor),
                vec![
                    part(
                        "weight",
                        Dtype::F8_E4M3,
                        it.shape.clone(),
                        fp8(&seed("weight"), numel),
                    ),
                    part(
                        "scale",
                        Dtype::F8_E8M0,
                        vec![rows, cols.div_ceil(32)],
                        (Noise::bytes(&seed("scale"), rows * cols.div_ceil(32)).iter())
                            .map(|b| 120 + b % 8)
                            .collect(),
                    ),
                ],
            ),
            Scheme::Int8Tensorwise | Scheme::Int8Rowwise | Scheme::Int8Convrot => (
                match it.scheme {
                    Scheme::Int8Tensorwise => Encoding::int8_tensorwise(),
                    Scheme::Int8Rowwise => Encoding::int8_rowwise(),
                    _ => Encoding::int8_convrot(256),
                },
                vec![
                    part(
                        "weight",
                        Dtype::I8,
                        it.shape.clone(),
                        Noise::bytes(&seed("weight"), numel),
                    ),
                    match it.scheme {
                        Scheme::Int8Tensorwise => {
                            part("scale", Dtype::F32, vec![], scales(&seed("scale"), 1))
                        }
                        _ => part(
                            "scale",
                            Dtype::F32,
                            vec![rows],
                            scales(&seed("scale"), rows),
                        ),
                    },
                ],
            ),
            Scheme::Nvfp4 => (
                Encoding::nvfp4(
                    GlobalScale::Multiply,
                    NibbleOrder::LowFirst,
                    ScaleLayout::RowMajor,
                ),
                vec![
                    part(
                        "weight",
                        Dtype::F4,
                        it.shape.clone(),
                        Noise::bytes(&seed("weight"), numel / 2),
                    ),
                    part(
                        "scale",
                        Dtype::F8_E4M3,
                        vec![rows, cols / 16],
                        fp8(&seed("scale"), numel / 16),
                    ),
                    part("scale_2", Dtype::F32, vec![], scales(&seed("scale_2"), 1)),
                ],
            ),
        };
        let mut data: Vec<(String, Dtype, Vec<u64>, &[u8])> = parts
            .iter()
            .map(|(r, d, s, b)| (r.clone(), d.clone(), s.clone(), b.as_slice()))
            .collect();
        let parts = data
            .iter_mut()
            .map(|(role, dtype, shape, bytes)| PartData {
                role: role.clone(),
                dtype: dtype.clone(),
                shape: shape.clone(),
                data: Source::Read(bytes),
            })
            .collect();
        w.get(it.component).put(
            &it.key,
            &it.dtype,
            &it.shape,
            Data::Encoded { encoding, parts },
        )?;
    }
    Ok(w.commit()?)
}
