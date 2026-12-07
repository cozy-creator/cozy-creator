use std::{env, fs, path::{Path, PathBuf}};

/// Exact file lists for `format::encode::implementation()` and `session::quantization_implementation()`.
/// Hashing at build time avoids embedding ~1 MB of source files into `.rodata` via `include_str!`.
const ENCODE_IMPL_FILES: &[&str] = &[
    "src/format/encode/mod.rs",
    "src/format/encode/int8.rs",
    "src/format/encode/fp8.rs",
    "src/format/encode/ggml.rs",
    "src/format/encode/w4a8.rs",
    "src/format/encode/affine.rs",
    "src/format/encode/nvfp4.rs",
    "src/format/encode/svdq.rs",
    "src/format/encode/svdq_fit.rs",
    "Cargo.toml",
    "../../Cargo.lock",
    "../../vendor/faer/TENSORFS-PATCH.json",
    "../../vendor/faer/src/linalg/svd/mod.rs",
    "src/format/encode/elem.rs",
    "src/format/decode/elem.rs",
];

const QUANTIZE_IMPL_FILES: &[&str] = &[
    "src/session/quantize.rs",
    "src/session/quantize_fit.rs",
    "src/session/quantize_bf16.rs",
    "src/session/writer.rs",
    "src/writer.rs",
    "src/format/decode/elem.rs",
    "src/format/decode/mod.rs",
    "src/format/decode/plan.rs",
    "src/format/decode/fp8.rs",
    "src/format/decode/int8.rs",
    "src/format/decode/affine.rs",
    "src/format/decode/grid.rs",
];

fn main() {
    // TensorFS says its Python distribution's version everywhere (`VERSION`): a build of the open RC's dev line is
    // `0.27.0-dev.3298+g1a2b3c4d` to cargo and `0.27.0.dev3298+g1a2b3c4d` to pip (crates/tensorfs-py/scripts/dev-version.sh).
    let version = env::var("CARGO_PKG_VERSION").unwrap();
    let version = match version.split_once("-dev") {
        Some((release, rest)) => {
            let (number, local) = rest.split_once('+').map_or((rest, String::new()), |(number, local)| (number, format!("+{local}")));
            format!("{release}.dev{}{local}", number.trim_start_matches('.').parse::<u64>().unwrap_or(0))
        }
        None => version,
    };
    println!("cargo:rustc-env=TENSORFS_VERSION={version}");
    match env::var("CARGO_CFG_TARGET_OS").unwrap().as_str() {
        "linux" => println!("cargo:rustc-link-arg-bin=tfs=-Wl,-rpath,$ORIGIN/../lib/varena-v1:$ORIGIN/../data/lib/varena-v1"),
        "macos" => println!("cargo:rustc-link-arg-bin=tfs=-Wl,-rpath,@loader_path/../lib/varena-v1"),
        _ => {},
    }
    println!("cargo:rustc-check-cfg=cfg(require_aot)");
    println!("cargo:rerun-if-env-changed=TENSORFS_REQUIRE_AOT");
    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let catalog = manifest_dir.join("kernels/aot/catalog.rs");
    // A missing path reruns this script, and recompiles TensorFS, on every build: until the catalog exists, the
    // crate's own directory stands for it.
    println!("cargo:rerun-if-changed={}", if catalog.exists() { "kernels/aot" } else { "." });
    println!("cargo:rerun-if-changed=../tensorfs-py/kernels");
    println!("cargo:rerun-if-changed=build.rs");
    emit_impl_hashes(&manifest_dir);
    if env::var("TENSORFS_REQUIRE_AOT").is_ok_and(|v| v == "1") {
        assert!(catalog.exists(), "CUDA wheels require prebuilt TensorFS kernels; run crates/tensorfs-py/kernels/build.py first");
        println!("cargo:rustc-cfg=require_aot");
    }
    let source = if catalog.exists() {
        for name in ["kernels.py", "build.py", "abi.py"] {
            assert_eq!(
                fs::read(manifest_dir.join("../tensorfs-py/kernels").join(name)).unwrap(),
                fs::read(manifest_dir.join("kernels/aot").join(format!("source-{name}")))
                    .expect("AOT source receipt"),
                "prebuilt TensorFS kernels are stale; rebuild the AOT catalog"
            );
        }
        fs::read_to_string(catalog).expect("read the prebuilt CUDA kernel catalog")
    } else {
        "pub static BINARIES: &[Binary] = &[];\n".into()
    };
    fs::write(
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("kernels.rs"),
        source,
    )
    .unwrap();
}

fn emit_impl_hashes(manifest_dir: &Path) {
    let mut encode_hash = Sha256::new();
    for rel in ENCODE_IMPL_FILES {
        hash_file(manifest_dir, rel, &mut encode_hash);
    }
    let encode_hex = hex(&encode_hash.finish());
    println!("cargo:rustc-env=TENSORFS_ENCODE_IMPL_HASH={encode_hex}");

    let mut quantize_hash = Sha256::new();
    quantize_hash.update(encode_hex.as_bytes());
    for rel in QUANTIZE_IMPL_FILES {
        hash_file(manifest_dir, rel, &mut quantize_hash);
    }
    let quantize_hex = hex(&quantize_hash.finish());
    println!("cargo:rustc-env=TENSORFS_QUANTIZE_IMPL_HASH={quantize_hex}");
}

fn hash_file(manifest_dir: &Path, rel: &str, hash: &mut Sha256) {
    println!("cargo:rerun-if-changed={rel}");
    let path = manifest_dir.join(rel);
    let bytes = fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(
        std::str::from_utf8(&bytes).is_ok(),
        "{} is not valid UTF-8",
        path.display()
    );
    hash.update(&(bytes.len() as u64).to_le_bytes());
    hash.update(&bytes);
}

/// Minimal FIPS 180-4 SHA-256 so `build.rs` needs no build-dependencies.
struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len += data.len() as u64;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: [u8; 64] = data[..64].try_into().unwrap();
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finish(mut self) -> [u8; 32] {
        let bit_len = self.total_len * 8;
        self.update(&[0x80]);
        let pad_zero = if self.buf_len <= 56 {
            56 - self.buf_len
        } else {
            64 - self.buf_len + 56
        };
        self.update(&[0u8; 64][..pad_zero]);
        self.update(&bit_len.to_be_bytes());
        debug_assert_eq!(self.buf_len, 0);
        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[4 * i..4 * i + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(Self::K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (s, v) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *s = s.wrapping_add(v);
        }
    }
}

fn hex(bytes: &[u8]) -> String {
    const D: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(D[(b >> 4) as usize] as char);
        s.push(D[(b & 0xf) as usize] as char);
    }
    s
}
