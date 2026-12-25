# TensorFS

TensorFS (Tensor Filesystem) is a Rust library for downloading, storing, and loading tensors into memory efficiently. It uses an alternative storage-format we call `cozytensors`, designed to address safetensors' shortcomings.

### Problem 1: Safetensors is Not Self-Describing

Safetensors' header is a mapping from keys -> dtypes, shapes, byte-offsets so you can lookup the actual bytes for that tensor, but it does not describe how those bytes form a quantized tensor.

All reader code has to make some assumption about how the writer encoded its bytes; getting it wrong can result in valid dtypes and shapes that silently produce corrupted outputs.

Trivial examples:

- **Scaling the wrong axis.** Suppose an INT8 matrix is `[[10, 20], [30, 40]]` and its
  scales are `[0.1, 0.2]`. Scaling each row gives weights `[[1, 2], [6, 8]]`; scaling each
  column gives `[[1, 4], [3, 8]]`. Both are valid 2×2 matrices. With input `[1, 1]`, they
  produce `[3, 14]` and `[5, 11]` respectively. Nothing about reading the file detects
  that the second result is wrong.
- **Unpacking in the wrong order.** For simple 4-bit integer weights, the byte `0x21`
  can represent `[1, 2]` when the low four bits come first, or `[2, 1]` when the high four
  bits come first. A reader that assumes the wrong order still loads valid numbers, but
  assigns them to the wrong input channels. With input `[1, 10]`, the dot product becomes
  `12` instead of `21`.

See [why cozytensors is needed](docs/why-cozytensors.md): recent quantization failures
and how explicit encodings let TensorFS decode the weights correctly or reject an ambiguous source.

Correct dequantization therefore depends on the producer and reader agreeing on
array roles, packed-value order, scale layouts and quantization parameters. An INT8
or FP8 dtype alone does not establish that agreement, and the `.safetensors`
extension does not specify it.

Each ecosystem therefore supplies its own rules, sometimes reserving tensor names for
metadata rather than model weights. See the [history of quantization metadata workarounds](docs/quantization-metadata-history.md)
for conventions adopted by Transformers and ComfyUI in 2024–2026.

Quantized checkpoint loading therefore relies on agreements between producers and
loaders: reserved tensor names, metadata keys, scale shapes and decoding rules. These
agreements can be documented and reliable within one ecosystem, but they are not
part of the safetensors format. To a generic safetensors reader, these metadata entries
are arrays with arbitrary names, with no standard relationship to the weights
they describe.

Two tools can both support safetensors and still disagree about how to reconstruct a
quantized tensor. A matching loader can read it reliably; another may reject it or
interpret its encoding incorrectly.

cozytensors makes the quantization meaning part of the format: each logical tensor
declares its encoding, parameters and stored arrays, with specified decoding rules.
TensorFS can preserve the encoded representation for a compatible compute kernel or
decode a supported encoding into ordinary tensors. Readers do not need to infer
quantization from filenames or producer-specific tensor keys.

#### The model's computation still relies on convention

This self-description covers tensor encodings, not the complete model computation.
The header records component classes, configurations and tensor names, but their
model-specific meaning still depends on the consuming implementation. Diffusers or
ComfyUI must support that architecture and interpret its configuration and parameters
correctly. TensorFS does not define every model's operators, connections or forward
function, and it does not automatically correct model-layout mistakes.

Supported importers translate known source layouts once, at import, into each class's
canonical layout ([canonical names](spec/cozytensors.md#canonical-names)), so readers
do not repeat those conversions. This is separate from encoding self-description.

Layout is often as ambiguous as encoding. A MiniMax H3 LoRA from ComfyUI or a trainer stores
each fused Q/K/V factor as one tensor in three contiguous thirds, while H3's native checkpoint
interleaves Q, K and V per head. Both have the same shape, and a safetensors header records
neither order, so a wrong guess still loads and silently scrambles the attention heads: our
2026-10-01 converter gave Q head 1 row 384 instead of row 128. The `h3.lora` importer is therefore
selected automatically only for a file that declares a trainer whose own code writes contiguous
thirds (ai-toolkit, musubi-tuner, …); for any other, the uploader names the source's convention once. The imported
cozytensors stores Q, K and V as separate tensors in the canonical layout, so no reader guesses
again.
Computation-graph support is deferred to
[xs-057](https://github.com/cozy-creator/tracker/blob/master/tracker/cross-cutting/xs-057-computation-graph-evaluation.md).

#### Why the exact encoding matters

These are concrete cases from our format and importer work, captured by the
[encoding definitions](spec/cozytensors.md):

| Case | Why dtype, shape or names were not enough | What cozytensors records |
|---|---|---|
| Ordinary INT8 versus ConvRot INT8 | Both can contain an INT8 matrix and row scales, but ConvRot quantized rotated weights. Multiplying by the scales alone does not reconstruct the original weight. | Distinct schemes, the Hadamard rotation and its size, and the decoding formula. |
| NVFP4 from different producers | ComfyUI and ModelOpt can order the two 4-bit values in a byte differently and lay out block scales differently. Global scale conventions can multiply or divide. | Nibble order, scale layout and scale convention, rather than guessing from an “NVFP4” label. |
| H3's NVFP4 AWQ text encoder | Our audit had to establish that `pre_quant_scale` multiplies each input column. Omitting it or dividing by it produces different weights. | The optional per-column factor and its exact role in decoding. |
| GPTQ and other packed 4-bit formats | GPTQ versions differ in how zero points are stored; AWQ uses a different packed element order. The same integer dtype does not identify either rule. | The specific scheme, group size, zero-point convention and any required index/permutation arrays. |

Our earlier ComfyUI W4A4 survey also confused a kernel's tile size with quantization grouping;
the format actually used per-row scales. That was a mistake in interpreting the producer's
format, not something a tensor's dtype or shape could correct for us.

We also tested guessing NVFP4 layouts from tensor shapes or from how plausible decoded values
looked. Neither reliably distinguished the formats. An importer must resolve the producer's
convention or refuse an ambiguous source. Once imported, those decisions are explicit in the
cozytensors header, so every reader can apply the same rules.

A format cannot eliminate buggy kernels or bad weights, but it can specify what the bytes mean
instead of leaving that agreement implicit.

#### Choose the representation your runtime needs

For a quantized matrix named `proj.weight`, inspect and retain its stored encoding when your
runtime has a matching compute kernel:

```rust
use tensorfs::{Client, Config, Open, Read};

let client = Client::new(Config::from_env())?;
let checkpoint = client.open("owner/model", &Open {
    lane: Some("int8".into()),
    lazy: false,
    ..Default::default()
}).await?;
let unet = checkpoint.component("unet")?;
match unet.read("proj.weight")? {
    Read::Encoded { dtype, shape, encoding, parts } => {
        // `parts` holds the stored encoded arrays for a matching compute kernel.
        println!("{} {:?} {:?}", encoding.scheme, dtype, shape);
    }
    Read::Plain(bytes) => println!("plain {} bytes", bytes.len()),
}
```

A runtime that expects ordinary floating-point weights can instead request decoding:

```rust
let dense: Vec<u8> = unet.read_decoded("proj.weight")?;
// Decoded into the tensor's declared logical dtype; no input-format-specific unpacker needed.
```

`read_decoded` reconstructs the header's declared logical dtype; it does not always mean BF16.
The same call decodes supported ConvRot, GPTQ, NF4 or other stored schemes, and `read_into`
supports offset/partial reads into caller-owned buffers.

#### Convert to another quantization at load time

Changing from one quantization to another means decoding the stored values (`read_decoded`),
then applying the target encoder (for example via the offline quantizers in `crates/tensorfs-tools`
or `cozy model quantize`). `ComponentWriter::put_encoded(...)` stores already-encoded arrays
with their explicit scheme and parameters, without quantizing them implicitly. Prepare target
quantizations offline or once at load time rather than on every forward pass; methods requiring
calibration need their own calibration step, not merely a dtype cast.

### Problem 2: A weights file is not a self-contained model package

A usable model needs more than its weight arrays: component configurations,
a description of its pipeline, and supporting data such as tokenizer vocabularies.
Safetensors does not standardize how to package those together. The diffusion ecosystem has
two common [layouts](https://huggingface.co/docs/diffusers/main/en/using-diffusers/other-formats):

- **Single-file checkpoints**, common in ComfyUI and Automatic1111, collect model weights in
  one `model.safetensors` file. Tensor-name prefixes and loader conventions identify its
  components. One file is convenient to share, but it does not necessarily include the
  architecture configuration, tokenizer files or other data needed to run the pipeline.
- **Diffusers directories** put components in separate subfolders and describe them with
  `model_index.json` and configuration files. A typical directory includes:

```text
model_index.json
unet/config.json
unet/diffusion_pytorch_model.safetensors
scheduler/scheduler_config.json
tokenizer/tokenizer.json
...
```

The loader knows which filenames to seek, how subfolders identify components, and which
library classes the JSON describes. Passing only the weights file to another tool loses
that surrounding contract. A different ecosystem may use another layout or infer the model
from its tensor names. The array container can be valid while the model package is incomplete
or unintelligible to that reader.

These are different organizations of model data, not different tensor file types: both can
use safetensors. Even Diffusers' `from_single_file()` may infer the architecture from tensor
keys and obtain configuration from a known base-model repository, or require an explicit
`config` argument. A locally available weights file alone does not guarantee a fully local,
self-contained load.

cozytensors puts the component descriptions, class names, parsed configurations and asset
references in its header. `checkpoint.components["unet"].config` reads the configuration
directly; a tokenizer's `asset("tokenizer.json")` reads its supporting data. Consumers do not
need to discover that structure by walking a particular folder layout. The header supplies
the manifest while payloads remain in the shared store, and the consuming library supplies
the model code. Exporting ordinary folders is a compatibility convenience.
Self-contained here means the model data is described by the header and its referenced
objects; the model implementation still comes from the consuming library.

### Problem 3: Safetensors has no built-in de-duplication

A safetensors file contains its own payload. Two checkpoints containing the same text encoder
or VAE still store those bytes in each file unless another storage layer deduplicates them.
The format itself has no reference that lets both files share one stored copy.

Hugging Face also layers [sharding](https://huggingface.co/docs/transformers/main/en/big_models#sharded-checkpoints)
on top of safetensors to handle large models: split the checkpoint into files such as
`model-00001-of-00002.safetensors` and `model-00002-of-00002.safetensors`, then add a
`model.safetensors.index.json` whose `weight_map` maps each tensor name to its shard.
This lets loaders process one shard at a time and bound transient memory use. It is another
file-layout convention that the application must understand, not a feature defined by the
safetensors container itself.

Sharding alone does not share unchanged regions between different shard files. An identical
whole shard can be reused by a file cache, but partially changed shards are still distinct
files. Splitting files and deduplicating their contents solve different problems.

Hugging Face addresses this with [Xet](https://huggingface.co/docs/xet/en/download-protocol),
a general file-storage layer: it groups content-addressed chunks into containers called
*xorbs*, then reconstructs files from ranges within them. Xet works on consumer machines too,
and Hugging Face's [local file cache](https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache#shared-blobs-across-repos)
can share identical files across repositories. Its normal download path reconstructs an
ordinary file for the model loader; deduplication sits underneath that file interface.

TensorFS uses the shared chunk store as the model's native storage. A `.cozytensors` header
references immutable chunks; checkpoints sharing a chunk keep one copy on disk, and readers
load directly from that store without reconstructing a separate full model file. This gives
two practical benefits:

- **Smaller incremental saves and transfers.** A fine-tune reuses its base checkpoint's
  unchanged chunks and writes new chunks only where the stored bytes differ. For example,
  changing the UNet does not require saving another copy of unchanged text encoders or the
  VAE. Uploads and downloads transfer only chunks missing from the destination store.
- **Lightweight internal checkpoint references.** A thin header holds the metadata and
  content references; the weight bytes remain in the shared store. Another checkpoint can
  reference those same bytes without creating a full model folder or copying its payload.
  Missing chunks can be fetched when needed.

This saves local disk space as well as transfer bytes on an ordinary workstation, without
requiring a deduplicating filesystem or a hosted storage service.

TensorFS also divides large payloads, but the tensor-to-chunk references are part of the
checkpoint format. Readers follow those references directly; they do not need a separate
framework-specific shard index or numbered shard filenames to locate each tensor.



| What safetensors leaves to the application | How TensorFS addresses it |
|---|---|
| Quantization meaning: how scales, packed weights and producer-specific transforms reconstruct a tensor. These are conventions beyond the standard tensor declarations. | **cozytensors** declares named encodings, complete parameters and stored parts, with specified decoding math. |
| Packaging model data: configurations, component descriptions and supporting assets live outside the array container. | The header describes those items together and references the objects containing their data. Model computation still comes from the consuming library. |
| Reusing unchanged bytes across checkpoints: the file format defines no content-addressed chunks shared between files. | Immutable chunks identified by SHA-256 and length are shared across models and precision lanes; pulls fetch missing objects. |

Each downloaded chunk is verified independently before use, so a selected component can be
fetched and checked without downloading the whole checkpoint.

TensorFS combines that format with a local store, fetcher and pure-Rust readers (`crates/cozytensors`
for zero-network format/runtime reading, `crates/tensorfs` for the CAS store and network client,
and `crates/tensorfs-tools` for offline import/export/quantization and the `tfs` CLI). It packs small
parts into aligned chunks and preserves construction order for efficient reads. Safetensors remains
an import/export format, so existing Diffusers and Transformers workflows can use the same weights.

Use TensorFS through its Rust API or the `tfs` command-line tool. It works with local
files, static origins and TensorHub, without requiring Cozy or a TensorHub account.
The [cozytensors specification](spec/cozytensors.md) defines the format and exact decoding rules.

## Timing versus safetensors

Measured disk → host → GPU transfer of the same real INT8 lane bytes, represented as `U8` parts
in both formats. Times are **milliseconds, median of five interleaved repetitions**, on NVIDIA L4.
Each load includes open, registration, allocation/mapping and transfer through GPU completion;
persistent reader initialization and fixture preparation are excluded.

| Workload (logical payload) | TensorFS cold / warm | Safetensors cold / warm | Run |
|---|---:|---:|---|
| SDXL, full checkpoint, 4.08 GB | **306 / 344** | 392 / 405 | 11566 |
| Qwen-Image, full checkpoint, 19.2 GB | **1,384 / 1,684** | 1,659 / 2,019 | 11566 |
| SDXL, selected block, 187 MB logical | **24 / 23** | 79 / 45 | 11624 |
| Qwen-Image, selected block, 218 MB logical | **33 / 23** | 61 / 37 | 11624 |

The baseline is the fastest tested safetensors path per cell: `fastsafetensors 0.5.0` for full
loads and cold blocks; `safetensors 0.8.0`'s `safe_open` CPU→CUDA path for warm blocks. Cold requests
payload-cache eviction with `POSIX_FADV_DONTNEED`; warm is the immediate second read. Chunk boundaries
make the selected-block reads 211 MB and 227 MB respectively.

These receipts are historical pre-0.13 measurements across separate runs and reader revisions: the
full-load run predates the final CBOR header and lazy window registration; the block run includes
them. They measure serialized-byte loading, excluding dequantization, model construction and
inference (archived in git history at commits `373dfa4af5b4` and `0a6e71ee2c91`). Hardware and
cache conditions affect results. Download projections are separate from these measured timings.

## Get started

Use the `tfs` CLI from `crates/tensorfs-tools` for local import, inspection, and export:

```bash
cargo run -p tensorfs-tools --bin tfs -- import hf://hf-internal-testing/tiny-sdxl-pipe --name local/example
cargo run -p tensorfs-tools --bin tfs -- inspect local/example
cargo run -p tensorfs-tools --bin tfs -- export local/example ./example --safetensors
```

In Rust, open checkpoints with `tensorfs::Client` (see the [Rust API guide](docs/rust-api.md)):

```rust
use tensorfs::{Client, Config, Open};

let client = Client::new(Config::from_env())?;
let checkpoint = client.open("local/example", &Open {
    local_files_only: true,
    lazy: false,
    ..Default::default()
}).await?;
let unet = checkpoint.component("unet")?;
let value = unet.read_decoded("conv_in.weight")?;
println!("{:?} {} bytes", unet.cls(), value.len());
```

`Component::read` preserves the stored representation (`Read::Plain` or `Read::Encoded` with
its encoding metadata and stored parts). Use `Component::read_decoded` when the consumer needs
ordinary floating-point weights, `Component::config()` for structured JSON configuration, and
`Component::asset(name)` to read supporting assets.

## Models and checkpoints

A cozytensors checkpoint is one header plus the chunks and assets it names. Its identity is the header's object ref.
The header contains a pipeline class/config and named components with class/config, tensors and assets. Run data
belongs to the checkpoint closure; README, LICENSE and previews remain ancillary files. A compatible
installed package and Runtime provide the executable implementation. A portable `.cozytensors` file
includes the whole declared closure and can be opened offline in a fresh store.

```text
model → release → lane → checkpoint (a cozytensors.tree/1)
                          ├─ model.cozytensors → header → chunks and assets
                          └─ README.md, LICENSE, …
```

A commit holds one header and one lane label; a release names one commit per lane. `Open.lane` picks one, else the
endpoint picks what the GPUs run best; `"owner/model@sha256:…"` names an unreleased commit. Opening downloads
metadata by default; each tensor read fetches only the objects it needs. Set `Open { lazy: false, .. }` to wait for the whole
checkpoint in the shared store, or call `checkpoint.download(&Download { selection: Selection::Components(vec!["unet".into()]), .. })` to preload a selection.
`materialize` returns a plain folder, while `download_file` returns one repository file. These folder/file
operations are optional compatibility tools.

## Convert, write and share

`convert_to_cozytensors` (in `crates/tensorfs-tools`) accepts files, directories, `hf://`, `civitai://` and HTTPS sources. It pins upstream revisions and records
source metadata: a local file by its name, or its path inside the imported folder, never where it was. Recognized source layouts use converter tables. A table whose layout headers cannot tell from
another's (H3's fused Q/K/V LoRA rows) is chosen only for a file that declares a producer the table lists, by the
keys and `__metadata__` that producer's code writes; `Convert.converter` names it for any other. A layout no table
recognizes keeps its keys unconverted, for code that reads them raw, and the import warns (`converter: Some("as-is".into())`
converts no source with a table; naming the architecture `cozy.unrecognized/1` keeps every key as its source has it). An encoding no kernel computes with (a GGUF in Q3_K) is kept too, with a warning before the download. A checkpoint's `source_format` says what was detected (`detected h3.lora (musubi-tuner)`). A component whose own weights are mostly BF16 stores its stray F32 tensors as BF16 unless the class it loads into keeps them at F32 by its own rule (embedded in `crates/tensorfs-tools/src/import/keep.rs`); a component stored in F32 stays F32, and a class with no known rule keeps its tensors as stored. `checkpoint.materialize(directory, Format::Safetensors, decode)` writes ordinary Hugging Face filenames, configs and assets.
Encoded tensors retain their parts unless `decode = true` requests ordinary values.

```rust
use std::path::Path;
use tensorfs::{format::{ClassRef, Dtype}, Client, Config, Format, Ref, WriterOptions};

let client = Client::new(Config::from_env())?;
let mut writer = client.writer(WriterOptions {
    dest: Some(Path::new("./model.cozytensors").into()),
    ..Default::default()
})?;
let bytes: Vec<u8> = [1.0_f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
let mut input = bytes.as_slice();
{
    let mut component = writer.component("model", ClassRef::default(), Default::default(), None)?;
    component.put("weight", Dtype::F32, &[2], &mut input)?;
    component.asset("tokenizer.json", b"{}")?;
}
let checkpoint = writer.commit().await?;
checkpoint.materialize(Path::new("./portable"), Format::Cozytensors, false).await?;

let destination: Ref = "local/example".parse()?;
client.upload_folder(&destination, Path::new("./portable"), "f32", None).await?;
```

A file destination writes one complete `.cozytensors` checkpoint, including tensors and component assets.
`checkpoint.write_file(path)` exports the same portable form from an open checkpoint. Admission verifies
embedded objects into the shared CAS; internal snapshots can retain thin headers and deduplicated chunks.
`WriterOptions` without `dest` keeps the checkpoint in the store. `WriterOptions::base` reuses unchanged
tensors and `WriterOptions::resume` journals local work. Supplying `model_id`, `lane`, `endpoint`, and `token`
streams new objects and records an unreleased checkpoint. Its successful checkpoint carries the exact published
tree; an upload failure keeps `writer.committed()` locally and remains an error.

The default endpoint is `https://tensorhub.com`; `Config::endpoint` or `TENSORFS_ENDPOINT` changes it.
`Config::token` accepts a `TokenProvider` (`bearer(token)` or a custom implementation supplying `headers`
and optional `retry`, e.g. for DPoP proofs). The payload is its SHA-256 hex digest when known. Credentials
are presented afresh per request and removed on redirects to another origin. Public data needs no account.
[Distribution](spec/distribution.md) defines endpoint routes and publication.

## Storage and ownership

The shared local store is internal. Its default root is `~/.cache/tensorfs`; `Config::cache_dir` and `TENSORFS_HOME` override it. Processes
share immutable objects and coordinated records. Admission hashes bytes before installing them by rename; a download
cut or killed resumes from the bytes it left, which the object's digest still judges; ordinary opens check lengths. Saved local roots are retained separately from evictable download-cache entries; deleting a header file only removes that handle. Explicit verification rehashes on demand. TensorFS is a library and has no daemon.

Engine (`StoreWriter`) owns local store writes, downloads, and durable read-only worker leases; native Rust `cozy-runtime`
executors open verified checkpoints read-only and manage GPU residency through `varena::GpuMemoryManager`.

The [Rust API guide](docs/rust-api.md) and [type declarations](docs/rust-api-types.md) summarize the public calls.
Every format, storage and transport failure returns `tensorfs::Failure`; `Kind::code()` identifies its stable family
(including `denied` and `conflict`). Unknown encodings remain inspectable and transferable; decoding requires that
scheme's implementation.

## Format and development

The [cozytensors specification](spec/cozytensors.md) is the format contract. The header is deterministic CBOR;
trees and repository documents are canonical JSON. Construction order contributes to identity. The
[source fixtures](vectors) retain source provenance without model payloads.

## Developer documentation

- [Rust API and examples](docs/rust-api.md) and [type declarations](docs/rust-api-types.md).
- [Format specification](spec/cozytensors.md), [distribution protocol](spec/distribution.md) and [readable examples](spec/examples).

Generate Rust reference documentation with `cargo doc -p tensorfs --no-deps --open`.
Pure zero-network format and runtime reading lives in [`crates/cozytensors`](../cozytensors); offline converters,
quantizers, export, and the `tfs` CLI live in [`crates/tensorfs-tools`](../tensorfs-tools).
