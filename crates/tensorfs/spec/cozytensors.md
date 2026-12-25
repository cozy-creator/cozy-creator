# cozytensors/1 & cozytensors/2

Start with the [Rust and Python usage guide](../README.md). Readable documents are in [examples/](examples/); their
schemas are in [schema/](schema/).

This is the authoritative specification of the stored format and its decode semantics. A reader can implement it
without TensorFS, Cozy or Tensorhub. Library APIs, cache policy and GPU execution are outside the format contract.

cozytensors (`cozytensors/1` and execution-ready `cozytensors/2`, §12) describes model weights as immutable,
content-addressed objects. One **header** describes a model: its pipeline, components, plain or encoded tensors, and
the chunks and assets those components use. A **tree** is a **commit**: one header, its repository files such as
configs, a tokenizer, README and LICENSE, and one **lane** label. A **repo** document lists a model's **releases**,
each naming one commit per lane, and its other commits.

```text
repo -> release -> lane -> commit (tree) -> header -> tensor chunks and component assets
                                         -> repository files
```

Everything required to locate and decode a tensor is in its header and this specification. A header does not
depend on a repository name, release label, filename, Python package or particular model engine.

The key words MUST, MUST NOT, SHOULD and MAY are used as in RFC 2119. §1–§8 define meaning; §9 defines the byte encoding
of documents; §10 is informative writer guidance; §11 defines a checkpoint's logical file. Appendix A holds the
schemes' fixed tables.

## 1. Objects

An object is an immutable byte string named by an **object ref** `{sha256, length}`: `sha256` is the SHA-256 of the
bytes as 64 lowercase hex digits, `length` their count. In a store or static origin the object lives at

```
blobs/<sha256[0:2]>/<sha256[2:4]>/<sha256>
```

An object satisfies a reference only when its length and SHA-256 match. Every admission of unverified bytes MUST
check both. A reader MAY reuse a prior verification if it can rely on those bytes remaining unchanged; it MUST
still check lengths when opening them. Cache policy and the mechanism that preserves verified bytes are outside
this format contract.

Identity is over stored bytes, not decoded model values. A header's id hashes its complete encoded bytes,
including configuration, metadata and construction order. A tree's id hashes its stored JSON bytes. Two
representations that produce the same logical tensor need not have the same id.

## 2. Documents

Trees, headers and repos are documents. Each carries a `format` tag `<kind>/<major>`. A writer MUST write exactly
that (`cozytensors/1` or `cozytensors/2`, `cozytensors.tree/1`, `cozytensors.model/1`, never `<kind>/<major>.0` or
another minor): a document's id is its digest, so one document has one spelling. A reader also accepts
`<kind>/<major>.<minor>`, the minor one or more decimal digits.

| Document | `format` kind | Encoding (§9) | Usual name |
|---|---|---|---|
| tree | `cozytensors.tree` (major `1`) | JSON object | an object, a commit |
| header | `cozytensors` (major `1` or `2`, §12) | CBOR array | any tree file ending in `.cozytensors` |
| model | `cozytensors.model` (major `1`) | JSON object | `refs/<org>/<name>.json` |

The schemas describe structure; they do not replace the rules below for canonical encoding, duplicate keys,
value domains, arithmetic bounds and reference closure.

- A reader MUST refuse a document whose kind differs or whose major is unsupported (`1` for trees/models; `1` or `2`
  for headers during the v1→v2 migration window, §12).
- A reader MUST ignore what a later writer adds (§8): unknown fields of a JSON document, at every level, and
  trailing elements of the header's records (§4), whatever they hold: the rules below bind what it reads.
- Values are booleans, integers in [−2^63, 2^64), strings, lists and maps with string keys. There are no null values
  and no floating-point numbers anywhere in a document, except inside a header's configs (§4). A map MUST NOT repeat
  a key.
- `metadata`, where allowed, is a free-form map of such values.

**Names.** A *segment* is a non-empty string that is not `.` or `..` and contains no `/`, `\` or NUL. A *path* is one
or more segments joined by `/`.

## 3. Tree

```
{format: "cozytensors.tree/1", lane?, files: {path: object-ref}}
```

A tree is a **commit**, one immutable state of a model.

- `lane` is a label its author picks (`bf16`, `fp8`, `int8-convrot`): alphanumeric first, then at most 63 of
  `A-Za-z0-9._+!-`. Nothing reads it but a consumer asking for that label; a new quantization is a new commit with
  its own lane. A commit without one is a machine's own, never published.
- Every key of `files` MUST be a path whose first segment is not `chunks` (a plain folder's chunk directory).
- Exactly one file, at any depth, ends in `.cozytensors`: the commit's **header**. Its filename conveys nothing.
- Every other file (configs, a tokenizer, README, LICENSE, images, code) is a **repo file**, never cited by the header.

**Plain folder.** A tree on disk is a directory with each file at its path and `chunks/<sha256>` holding the chunks
and assets its header cites. A writer writes object contents first and the header last.

A **thin folder** may omit chunks or assets. Header validation does not require their presence; absence alone
is not a malformed-header error. An operation that needs an absent object obtains it from its
object source or reports it missing, and applies §1 before using its bytes. A complete tree contains all of its files
and its header's closure (§7).

Individual paths may be valid even when they cannot coexist as files: for example `a` and `a/b`. A materializer
MUST refuse such a file/directory collision, including collisions between a component's config path and its asset
paths; it MUST NOT silently drop or overwrite either entry. Metadata-only inspection need not materialize files.

## 4. Header

A standalone `.cozytensors` file contains the encoded header bytes described here. Its
content identity is independent of its filename and the physical location of referenced
objects. The header does not identify an enclosing tree, repository, release or lane (§3).

A header is self-contained: its pipeline, its components (class, config, tensors and run
data) and the chunks of tensor bytes. It holds only what running, loading or quantizing the model needs or is helped
by; a README, license, images, docs and code are repo files, never in a header. A header is an array of records, each
an array whose fields are known by position (CDDL:
[`schema/header.cddl`](schema/header.cddl)):

```
header    = [format, chunks: [* object], encodings: [* encoding], pipeline, components: [* component], metadata]
object    = [sha256: bytes(32), length]
encoding  = [scheme, params: {* name => value}]
pipeline  = [] / [class, config]
class     = [library, version, name]
component = [name, class, config, tensors: [* tensor], assets: {* path => object}, ? config_file]
config    = {* name => config-value}
tensor    = [key, dtype, shape, 0, location, ? group_id]                 ; plain
          / [key, dtype, shape, encoding_index, [+ part], ? group_id]    ; encoded, index ≥ 1
part      = [role, dtype, shape, location]
location  = [chunk_index, offset, length]
```

- **Pipeline:** what `model_index.json` held, as its class and config; `[]` for a model with no pipeline.
- **Class:** `[library, version, name]`, exactly three texts, the same shape for any library or implementation and
  never an import path: `["diffusers", "0.35.1", "SD3Transformer2DModel"]`, `["transformers", "4.57.0",
  "CLIPTextModel"]`. The contract: a component's tensors are exactly that class's `state_dict` at that library
  version (where a version is recorded). `["", "", ""]` is an unknown model, the only class with an empty `library`; a
  reader MUST refuse a class that is not three texts or has an empty `library` with a `name` or `version`. `version`
  MAY be `""` where nothing records it (a local folder); a writer warns then. The pipeline's is `diffusers` and its
  `_class_name`. With a pipeline, a component's library and name are its `model_index.json` entry `[library, Class]`,
  and the unknown class where the entry is `[null, null]` or absent. Only such an entry, read from a Diffusers
  `model_index.json`, is reinterpreted: a dotted library is a module path of a package library, so the library is its
  top-level package (`minimax_h3.pipeline` is `minimax_h3`), and an undotted one that is not installed (`diffusers`,
  `transformers`, or one some config of the model records a version for) is a Diffusers pipeline module
  (`stable_diffusion`, `kandinsky`), so the class is `diffusers`'s. Any other source keeps its library as written, or
  the unknown class when it names none; an unknown library never becomes `diffusers`. So SD's safety checker is
  `["diffusers", <the model's diffusers version>, "StableDiffusionSafetyChecker"]`. Without a pipeline, the library and
  name are what the component's config names: Transformers' `architectures[0]`, Diffusers' `_class_name`, or a
  tokenizer config's `tokenizer_class`. The version is the
  component's own config's for its library (`_diffusers_version`, `transformers_version`), else one another config of
  the model records for that library, else the converter reference's; configs stay as written. Reading this format
  never requires importing or executing that class.
- **Config:** the parsed JSON of the component's config file, as a structured map, never a file. Its values, and
  only those, MAY also be finite floats and `null` (`config-value` is a value, a float or `null`, lists and maps of
  them; §9). A component without a config file has an empty config.
- **`config_file`:** the config's file name in the component's folder, a path, present only when it is not
  `config.json` (`scheduler_config.json`, `tokenizer_config.json`). Later fields of a component follow it, so a
  component with later fields writes it, as `config.json` for the default.
- **Assets:** the run data in the component's folder (`tokenizer.json`, `vocab.json`, `merges.txt`, `spiece.model`,
  `special_tokens_map.json`, `generation_config.json`, preprocessor files), each an object (§1). Keys MUST be paths,
  relative to the component's folder, and MUST NOT be the config's file name.
- **Closure:** a header's closure is the header, its chunks and every component's assets.
- **Metadata** is loading metadata: each source file's safetensors `__metadata__` (a LoRA's alpha and rank),
  `source` (the pinned upstream, `hf://<org>/<name>@<commit>`; a local file's name, or its path inside the folder that was imported),
  and `filled` (`{from, files, note}`) when a migration
  filled run data from upstream. A quantized lane carries `provenance` (`{package, release, recipe, fingerprint,
  source, plan}`): the package release and recipe that wrote it, the recipe's fingerprint (the digest of its plan's
  canonical form; of a code hook, its identity with that release), the source header's id and the plan. No reader
  needs it to load a lane, a malformed one is ignored, and a writer never carries it over from a base. Neither a writer nor an
  upload to the Hub keeps where a file was on the computer that made the checkpoint: `source` and `composed` name it as above, and a
  config, with the objects nested in it, loses each absolute path whose key ends in `path`, `file` or `dir` (`_name_or_path`,
  `tokenizer_file`, an adapter's `base_model_name_or_path`). What else an author wrote is kept, and may hold a path: what a config
  holds in a list, a source file's `__metadata__`, assets, repository files.
- **`family`** (`{name, form, reference, components}`): the model family an ingest verified the checkpoint as, written
  only when verified. Every base component's keys and shapes are one `form` of the family's canonical components
  (`canonical`, or a declared edit such as H3's `curve` and `pruned` DiTs), read from its pinned `reference`. Where a
  converter permutes rows (fused Q/K/V), a layout probe matched them too. `components` maps each stored component to
  the family component it is (`transformer` → `transformer_ref` for a Ref2VA DiT stored alone), by name or by the
  probe. A writer re-verifies a carried `family` against what it writes: it keeps the form the components are, or
  drops the field. Absent: unverified (an unknown architecture, `as-is`, a component the family does not list).
- **`adapter`** (`{<LoRA component>: {family, component, trained_on?}}`): the family and base component a LoRA
  component's factors fit, and, when declared, `trained_on` `{component, from}`: the base component it was trained
  on and the evidence, a producer's field (`ss_h3_training_mode=ref2va`) or the uploader's `--trained-on`. Never
  inferred from structure. Display text (trigger words, a recommended strength) is repo metadata, never here.
- **Construction order is data.** `components`, each component's `tensors` and each encoded tensor's parts are
  arrays in construction order: the order in which the model builds and fills them (its `state_dict()` order). The
  order is part of the header's bytes, so reordering changes its digest. A writer MUST take the order from its
  producer (a converter's rows, a base checkpoint, a source's constructor order) and MUST NOT sort names. Readers
  iterate in this order and look names up through an index.
- **Later fields.** A record MAY have more elements than listed; a reader MUST skip them (they are a later minor's).
  A reader MUST refuse a record with fewer. Ignoring an extension does not waive the document's type and encoding
  rules or permit it to introduce hidden closure dependencies (§7).
- `chunks` lists the chunk objects (§1). A header names every object, chunk or asset, by its 32-byte SHA-256 and
  length.
- `encodings` lists each distinct encoding (§6) once, in order of first citation by the tensors; every entry MUST be
  cited. A tensor's `encoding_index` `i ≥ 1` cites `encodings[i − 1]`; `0` marks a plain tensor.
- Component names MUST be segments (they name folders on export) and unique. Tensor keys MUST be non-empty and unique
  within their component; they are the state-dict names within the component. Roles MUST be non-empty and unique
  within their tensor.
- A **tensor** has a key, a logical dtype (§5) and shape (non-negative integers; `[]` is a scalar), and an optional
  trailing `group_id` (`uint`, `0..=2^32−1`, omitted when unset). `group_id` records the tensor's pack-time logical
  block or isolation group identity independently of physical chunk and transfer-window boundaries (§10). A plain
  tensor's bytes are at its location. An encoded tensor's parts, each with its own dtype, shape and location, become
  the tensor through its encoding.
- A **location** `[chunk_index, offset, length]` names bytes in the chunks. The range starts at `offset` in
  `chunks[chunk_index]` and, when `length` exceeds the rest of the chunk, continues at offset 0 of the following chunks
  in list order. For every location with `length > 0`, a reader MUST refuse the header unless `chunk_index` is in
  range, `offset` is a multiple of 4096, `offset < chunks[chunk_index].length`, and `offset + length` is at most the
  summed lengths of `chunks[chunk_index..]`. A zero-length location reads no bytes (writers emit `[0, 0, 0]`).
- When the dtype is known, `length` MUST equal the byte size of the dtype and shape (§5).
- Locations MAY overlap: parts of different tensors may cite the same bytes (a shared codebook, a shared factor).

Tensor bytes are row-major (C order) and little-endian. Writers fill gaps between ranges with zeros; readers never
read them.

### Canonical names

- Component folders, layer names and tensor keys are the upstream on-disk names: the component's Diffusers or
  Transformers folder (`unet`, `text_encoder`, `transformer`, `vae`) and the keys of its upstream `*.safetensors`
  state dict, unchanged.
- LoRAs are stored under the upstream module names they adapt, with PEFT's `lora_A` and `lora_B` keys:
  `<module>.lora_A.weight` `[r, in]` and `<module>.lora_B.weight` `[out, r]`, `r` being `lora_A`'s rows. A module
  adapts its base weight `W [out, in]` as `W' = W + (α / r) · (B · A)`. `α` is the module's scalar `<module>.alpha`
  when the component has one, else the component config's `lora_alpha`, else `r` (a scale of 1). A DoRA module
  also holds its magnitude `<module>.lora_magnitude_vector` `[out]` (PEFT's state-dict key; kohya's and LyCORIS'
  `dora_scale` `[out, 1]`) and adapts `W` as PEFT does: `W' = m · V / ‖V‖` per output row, `V = W + (α / r) · (B · A)`;
  its config says `use_dora: true`. A magnitude of the input axis (`[1, in]`) is no PEFT DoRA and is refused.
- A converter places every source key or refuses, naming the keys it could not place; keys a table knows to leave
  out (its `optional`) are said as ignored.
- A LoRA component's config is PEFT's `adapter_config.json` (`config_file`; `peft_type: "LORA"`,
  `base_model_name_or_path`, `r`, `lora_alpha`, `target_modules`, …). A converter normalizes the scale at ingest:
  PEFT's `alpha_pattern` (and rsLoRA's `α / √r`) become each module's `.alpha`, its `rank_pattern` is each
  `lora_A`'s rows already, and both are left empty in the config. Kohya's `<module>.alpha` stays as it is, and
  `ss_sd_model_name` is the base model. Training metadata never sets the scale: kohya's and ComfyUI's loaders read
  only `.alpha` tensors, so a file without them is `α = r` whatever its `ss_network_alpha` says.
- A whole module a LoRA carries beside its factors (one it adds, such as LiconStudio's LTX reference-slot embeddings) is
  stored as PEFT saves `modules_to_save`: its own keys under its module name (`reference_slot_embedding.net.0.weight`),
  as the source holds them, and the config lists the module in `modules_to_save`. A converter table names such modules.
- A reference-conditioned adapter's `reference_*` metadata (an IC-LoRA's `reference_downscale_factor`, MSR's slot
  layout) is in its config too, typed: `True`/`False` and `true`/`false` booleans, JSON numbers numbers, else strings.
- A writer MUST NOT deviate from these names unless the deviation is listed below with its written, measured reason.

| Model | Upstream name | Stored name | Measured reason |
|---|---|---|---|
| — | — | — | No deviations. |

## 5. Dtypes

The known dtypes are the 22 safetensors 0.8 names:

| Bits | Dtypes |
|---|---|
| 4 | `F4` (E2M1) |
| 6 | `F6_E2M3`, `F6_E3M2` |
| 8 | `BOOL`, `U8`, `I8`, `F8_E5M2`, `F8_E4M3`, `F8_E8M0`, `F8_E4M3FNUZ`, `F8_E5M2FNUZ` |
| 16 | `I16`, `U16`, `F16`, `BF16` |
| 32 | `I32`, `U32`, `F32` |
| 64 | `C64`, `F64`, `I64`, `U64` |

- Starting with the dtype's bit width, multiply by each shape extent in order using checked unsigned 64-bit
  arithmetic. A reader MUST refuse a tensor or part if a multiplication overflows or the final total is not
  divisible by eight. Its byte length is that total divided by eight. This applies to an encoded tensor's logical
  shape as well as to the shapes of its stored parts. A later zero extent does not excuse an earlier overflow.
- Plain sub-byte elements pack from the low bits: `F4` element 2k is bits 0–3 of byte k and element 2k+1 bits 4–7;
  `F6` elements fill bits continuously from bit 0 of byte 0. An encoded part follows its scheme's physical packing
  and layout rules instead. Its dtype and shape alone do not define a directly usable typed view.
- `BOOL` is one byte, 0 or 1. `C64` is two `F32` (real, imaginary).
- Dtypes are these names everywhere in a header. A dtype is any non-empty name; a name outside this table is a newer
  dtype: a reader still reads the document and checks bounds, takes the `length` as written, and refuses only a
  typed view of the bytes or a decode that needs it.

Element formats used by the schemes:

| Format | Meaning of byte (or nibble) `b` |
|---|---|
| `F8_E4M3` | sign bit 7, exponent bits 3–6 (bias 7), mantissa bits 0–2. `e = 0`: `m × 2^−9`; otherwise `(1 + m/8) × 2^(e−7)`. `S.1111.111` is NaN; no infinities. |
| `F8_E5M2` | sign bit 7, exponent bits 2–6 (bias 15), mantissa bits 0–1. `e = 0`: `m × 2^−16`; `e = 31`: infinity if `m = 0`, else NaN; otherwise `(1 + m/4) × 2^(e−15)`. |
| `F4` (E2M1) | sign bit 3; bits 0–2 index `0, 0.5, 1, 1.5, 2, 3, 4, 6`. |
| `F8_E8M0` | `2^(b−127)` for `b < 255`; `255` is NaN. |
| `I8` | two's complement. |
| UE4M3 (ggml, inside structs) | bits 3–6 exponent (bias 7), bits 0–2 mantissa, bit 7 ignored; `0x7F` is zero and there is no NaN. `e = 0`: `m × 2^−9`; otherwise `(1 + m/8) × 2^(e−7)`. |

## 6. Encodings

An encoded tensor cites an **encoding** `[scheme, params]`. With this section they fully define how the parts become
the logical tensor; no decode depends on anything outside the header, its chunks and this spec.

**Names** are `family.variant` in lowercase, in the words of the ecosystem that made the format: generic scaled
formats are `element.granularity` (`fp8.tensorwise`, `int8.rowwise`, `fp8.blockwise`), a producer's own format
is `producer.type` with the producer's type name verbatim (`ggml.q4_k`, `gptq.int4`, `awq.int4`, `ct.int4`,
`bnb.nf4`), and a vendor-neutral standard keeps its bare name (`mxfp4`, `mxfp8`, `nvfp4`).

**Params** are snake_case keys in the producer's vocabulary (`block_size`, `rotation`, `rotation_size`,
`global_scale`, `nibble_order`, `scale_layout`). Every param the decode reads is required and none has a default, so
the encoding shows the whole recipe. A param never repeats a part's dtype: each part carries its own (§4), the
scheme lists the dtypes it allows, and the part's dtype is the one the decode reads. Nor does a param choose what a
part means: a scale on the rows and one on the columns are two schemes (`fp8.rowwise`, `fp8.columnwise`). Roles
name what a part is (`weight`, `scale`, `group_scale`, `codebook`, `correction`), the same across schemes.

**Four rules** bring any format in without new grammar:
1. *Keep the producer's bytes.* Parts are the producer's packed bytes (int words, nibbles, block structs, swizzled
   scales); the scheme fixes the bit order and params name what varies, so import and export are copies.
2. *Fixed codebooks are spec tables.* A constant of a scheme (a lookup table, a lattice grid) is given in an appendix
   of this spec with its SHA-256; a learned codebook is a part.
3. *Extra terms are parts.* Low-rank factors, per-channel factors (`pre_quant_scale`), permutations (`g_idx`) and
   float constants are named parts that the scheme's formula uses.
4. *Nesting only for sparsity.* A sparsity scheme MAY carry an inner `[scheme, params]` in its params; nothing else
   nests.

**Reading and decoding.**
- A tensor with an unknown scheme still reads: its parts are located and verified like any other. Only decoding
  refuses, and the refusal MUST name the scheme.
- A decoder MUST refuse a known scheme when a required part is missing, a part not listed for the scheme is present,
  a param is missing, unknown or has a value not listed, a part's dtype or shape breaks the scheme's rule, or the
  logical dtype is not `F32`, `BF16` or `F16`. Params drive the decode, so an unknown one is a refusal, never ignored.

**Shapes.** `fp8.tensorwise`, `int8.tensorwise`, `bnb.nf4`, `bnb.fp4` and `ggml.*` flatten any logical shape
according to their scheme definitions. The other schemes use a matrix view of a rank-two-or-higher tensor unless
their own section requires exactly rank two: `C` is the last extent and `R` the product of the others. An expert
stack `[E, N, K]` therefore has `R = E·N` rows of `K` inputs. `i` indexes rows and `j` columns; block schemes act
along `j`. Scheme-specific rank, block and padding restrictions still apply.

**Arithmetic.** Each formula is evaluated element by element in IEEE-754 binary32 (`f32`): every `+`, `−`, `×` and `÷`
is one f32 operation rounded to nearest even, applied left to right as written; element formats (§5), codes and stored
scales convert to f32 exactly, and no scale is rounded before use. The result is then rounded once to the logical
dtype `L`, written `round_L`:
- `F32`: unchanged; `BF16`, `F16`: round to nearest, ties to even, keeping subnormals; `F16` overflows to ±infinity.
- Any NaN result is written as the canonical quiet NaN: `0x7FC00000` (`F32`), `0x7FC0` (`BF16`), `0x7E00` (`F16`).

This arithmetic defines the decode, not any producer's kernel. A producer's own dequantization may round elsewhere
(comfy-kitchen multiplies in `BF16`, for example) and differ from it by a step of `L`; that is within the determinism
the format promises, and readers follow this spec.

`input_scale` (optional where listed, `F32`, one element; `nvfp4` also allows one per matrix) is the activation scale
of a quantized matmul; it never enters a decode. It applies as `global_scale` says for `nvfp4`, and multiplies
elsewhere.

Each scheme below lists its params (with their allowed values), its parts (role, dtypes, stored shape) and its decode,
built from the building blocks that follow.

### Building blocks

**Scale grids.** A part on a grid (a scale, a zero or a bias) gives element `(i, j)` the value `s(i, j)`:

| Grid | Stored | `s(i, j)` |
|---|---|---|
| tensor | one element, any shape | `s[0]` |
| row | `R` elements, any shape | `s[i]` |
| column | `C` elements, any shape | `s[j]` |
| row blocks of `B` | `W = ⌈C/B⌉` per row, in a layout below | `s(i, b)`: `b = ⌊j/B⌋`, or `b = g_idx[j]` where the scheme has a `g_idx` |
| tiles of `Bᵣ × B_c` | `[lead…, ⌈N/Bᵣ⌉, ⌈C/B_c⌉]`: the logical shape with its last two extents, `N` and `C`, counted in tiles | `s[m, ⌊r/Bᵣ⌋, ⌊j/B_c⌋]`, where row `i = m·N + r` is row `r` of matrix `m` |

The last block of a row, and the last tile of a matrix's rows or columns, may be short. A `g_idx` holds `C` values, each below `W`. Row blocks are stored:
- `row_major`: the logical shape with its last extent replaced by `W` (`[R, W]` for a matrix); `s(i, b)` is element
  `i·W + b`.
- `transposed`: `[W, R]`; `s(i, b)` is element `b·R + i` (GPTQ's and AWQ's `[K/g, N]`).
- `cublas_128x4`: cuBLAS's block-scaling layout, as ComfyUI stores it. Each matrix `[N, C]` of the logical shape
  `[…stack, N, C]` (the whole tensor at rank 2) is tiled on its own: the part is
  `[…stack, 128·⌈N/128⌉, 4·⌈W/4⌉]`, zero-padded, in tiles of 128 rows × 4 blocks. Row `i` is row `r = i mod N` of
  matrix `m = ⌊i/N⌋`, and `s(i, b)` is element
  `m·128·⌈N/128⌉·4·⌈W/4⌉ + 512·(⌊r/128⌋·⌈W/4⌉ + ⌊b/4⌋) + 16·(r mod 32) + 4·⌊(r mod 128)/32⌋ + (b mod 4)`.

**Bit packing.** A packed part holds the codes `q[i, j]` of the `[R, C]` view, stored as `[R, C]` or, where the
scheme says *transposed*, as `[C, R]`. Along one axis of that stored array, the *pack axis*, each lane of `n` codes
is held in words of `w` bits: `w` is 8, 16 or 32 (the part's dtype `U8`/`I8`, `U16`/`I16` or `U32`/`I32`),
little-endian, its bits read unsigned. The part's shape is the stored array's with the pack axis counted in words
(a view stored as is and packed along its last axis keeps the logical leading extents). With `b` bits per code
(1 ≤ `b` ≤ 8) and `p = ⌊w/b⌋` codes to a word, the *fill* places code `t` of a lane:
- `word`: in word `⌊t/p⌋`, slot `σ(t mod p)`; the lane takes `⌈n/p⌉` words.
- `planar`: in word `t mod m`, slot `σ(⌊t/m⌋)`, where `m = n/p` words (`n` MUST be a multiple of `p`).
- `dense`: the lane's words form one bit stream, word `k` holding stream bits `k·w … k·w + w − 1` (bit 0 first); code
  `t` is stream bits `t·b … t·b + b − 1`, crossing words; the lane takes `⌈n·b/w⌉` words.

Slot `s` is bits `s·b … s·b + b − 1` of its word. Bits in no used slot are ignored by readers and zero from writers.
The *order* `σ` takes a code's index within its word to its slot: `low_first` `σ(e) = e`; `high_first`
`σ(e) = p − 1 − e`; or a permutation `π` listed by the scheme, slot `s` holding code `π[s]` (AWQ:
`[0, 2, 4, 6, 1, 3, 5, 7]`). A dense stream is always low first. A slot's bits `r` are the code: `q = r − o` for an
unsigned code with offset `o`, or `r` as a `b`-bit two's complement integer for a signed one.

**Affine.** `value(i, j) = (q − z(i, j)) × s(i, j)`, `q × s(i, j) + c(i, j)` or `q × s(i, j)`, where `q` is the packed
code and the scale `s`, zero `z` and bias `c` are parts on one grid. Codes and integer zeros convert to f32 exactly.

**Table.** `value(i, j) = T[q] × s(i, j)`: `T` is a fixed table (an element format's codes, or one in Appendix A) or a
part, indexed by the code; a code outside `T` refuses the decode.

**Block structs.** A `U8 [lead…, C/n, S]` part of fixed-size structs of `S` bytes, each holding `n` consecutive
elements of a row in order (`C` a multiple of `n`; the leading extents are the logical shape's). The scheme defines
each struct's little-endian fields and the formula of its `n` elements, using the blocks above within the struct.

**Transposed storage.** A scheme with the param `transposed` (`false` or `true`) whose value is `true` stores the
logical tensor `[lead…, A, B]` as `S = [lead…, B, A]`: its view `[R, C]`, its parts' shapes and its formula all
apply to `S`, and `value[lead…, a, b] = S[lead…, b, a]`. Its blocks therefore run along the logical axis −2. A
producer that keeps a weight as `[out, in]` where its framework's tensor is `[in, out]` (gpt-oss) is read under
the framework's key and shape. `mxfp4` has the param.

### `fp8.tensorwise`

- Params: none.
- Parts: `weight`: `F8_E4M3` or `F8_E5M2`, the logical shape. `scale`: `F32`, `BF16` or `F16`, one element.
  `input_scale` (optional).
- Decode, any shape: `round_L(weight × scale)`.

### `fp8.rowwise`, `fp8.columnwise`

- Params: none.
- Parts: `weight`: `F8_E4M3` or `F8_E5M2`, the logical shape. `scale`: `F32`, `BF16` or `F16`, on the row grid
  (`rowwise`) or the column grid (`columnwise`).
- Decode: `round_L(weight[i, j] × s(i, j))`.

### `int8.tensorwise`

- Params, parts and decode as `fp8.tensorwise`, with `weight` `I8`.

### `int8.rowwise`, `int8.columnwise`

- Params, parts and decode as `fp8.rowwise` and `fp8.columnwise`, with `weight` `I8`.

### `int8.convrot`

- Params: `rotation: "kron_regular_h4"`; `rotation_size: B`, `B = 4^k`, `1 ≤ k ≤ 8` (256 in practice).
- Parts: `weight`: `I8`, the logical shape; `C` MUST be a multiple of `B`. `scale`: `F32`, `BF16` or `F16`, on the row
  grid.
- Decode: `value[i, gB + j] = round_L((y[i, g, j] × scale[i]) × 2^−k)`, with
  `y[i, g, ·] = weight[i, gB : gB + B] · H_B`.

**`kron_regular_h4`** is `H_B = H₄ ⊗ … ⊗ H₄` (`k` factors), the Kronecker power of the regular Hadamard `H₄` of
Appendix A.1 (entries ±1, each row summing to 2). It is not the Sylvester (Walsh) matrix of size `B`, the
Kronecker power of `[[1, 1], [1, −1]]`: the two differ in every row. `H_B` is symmetric and
`H_B · H_B = B · I`, so `2^−k · H_B` is the orthonormal rotation ComfyUI's ConvRot applies before quantizing each
row. `y` is an exact integer (|y| ≤ 128·B ≤ 2^23), so its conversion to f32 is exact. One way to compute it: view
each group of `B` as `k` base-4 digits (most significant first) and apply `H₄` along every digit.

### `int4.convrot`

`int8.convrot` with signed 4-bit codes: comfy-kitchen's `TensorCoreConvRotW4A4Layout`, which ComfyUI stores as
`<key>.weight` and `.weight_scale` with the marker's `convrot_groupsize` (format `convrot_w4a4`).
- Params: `rotation: "kron_regular_h4"`; `rotation_size: B`, `B = 4^k`, `1 ≤ k ≤ 8`.
- Parts: `weight`: `I8 [lead…, C/2]`, `C` a multiple of `B`: 4-bit codes packed as `comfy.asym_w4a8_int8`'s, each a
  two's-complement integer (−8 … 7). `scale`: `F32` on the row grid.
- Decode: `round_L((y[i, g, j] × scale[i]) × 2^−k)`, `y` as `int8.convrot`'s with these codes as `weight`.

The marker's `quant_group_size` (64) is the activations' group and enters no decode.

### `mxfp8`

The OCP Microscaling MXFP8 format: a power-of-two scale per 32 consecutive elements of a row (the last block of a row
may be short).
- Params: `block_size: 32`; `scale_layout`: `row_major` or `cublas_128x4` (ComfyUI's).
- Parts: `weight`: `F8_E4M3` or `F8_E5M2`, the logical shape. `scale`: `F8_E8M0` on row blocks of 32, stored
  `scale_layout`.
- Decode: `round_L(weight[i, j] × s(i, j))`.

### `nvfp4`

NVIDIA's NVFP4: an E2M1 element per weight, an E4M3 scale per 16 consecutive elements of a row, a global scale per
matrix, and optionally AWQ's per-column factor.
- Params: `block_size: 16`; `global_scale`: `multiply` or `divide`; `nibble_order`: `low_first` or `high_first`;
  `scale_layout`: `row_major` or `cublas_128x4`.
- Parts: `weight`: `F4`, the logical shape, `C` a multiple of 16; its bytes are 4-bit codes packed `word`-fill in `U8`
  words along the last axis, `nibble_order` being the order (`low_first` is §5's `F4` packing). `scale`: `F8_E4M3` on
  row blocks of 16, stored `scale_layout`. `scale_2`: `F32`, one element, or `M` elements, one per matrix of the
  logical shape `[…stack, N, C]` (`M = R/N`; any shape). `pre_quant_scale` (optional): `F32`, `BF16` or `F16` on the
  column grid. `input_scale` (optional): one element or `M`.
- Decode, with `T` the 16 E2M1 values (§5), `g` the element of `scale_2` for row `i` (its only one, or element
  `⌊i/N⌋`) and `p` the factor `pre_quant_scale[j]`: `multiply`: `round_L(((T[q] × s(i, j)) × g) × p)`; `divide`:
  `round_L((T[q] × (s(i, j) ÷ g)) × p)`. Without a `pre_quant_scale`, `× p` is left out.

`global_scale` says how both global scales, `scale_2` and `input_scale`, apply: multiplied (ModelOpt's
`weight_scale_2` and `input_scale`, ComfyUI) or divided (compressed-tensors' `weight_global_scale` and
`input_global_scale`, each the reciprocal). ModelOpt's `weight` (`uint8 [R, C/2]`), `weight_scale`,
`weight_scale_2` and `pre_quant_scale` are `weight`, `scale`, `scale_2` and `pre_quant_scale` here; ModelOpt and
compressed-tensors write `low_first`, `row_major`; ComfyUI writes `high_first`, `cublas_128x4`.

`pre_quant_scale` is AWQ's per-input-channel factor (ModelOpt's `NVFP4_AWQ`, and ComfyUI files made from it). The
producer quantizes the smoothed weight `W · diag(1/p)` and applies `p` to the activations at run time (ComfyUI:
`input * pre_quant_scale`), so the logical weight is the dequantized one times `p` along its columns. ModelOpt stores
`p` in the model's dtype, and folds the factors it can into the layer before (a norm, `v_proj`, `up_proj`): those
tensors carry no part and decode to the weight the model computes with.

A stack's `scale_2` is per matrix where the producer quantized each matrix on its own: ComfyUI's fused experts
(`num_experts`) write `weight_scale_2 [E]` beside `[E, N, C]` weights, and tile each expert's scales. ModelOpt and
compressed-tensors write experts as separate matrices, each with one `scale_2`. ModelOpt's fused Llama-4 and gpt-oss
export (`[E, C/2, N]`, blocks along the second-to-last axis) is not this scheme.

### `svdq.nvfp4`

SVDQuant's weight (Nunchaku's svdq-fp4, in natural layout): an `nvfp4` residual of the smoothed weight, optionally a
scale per row, and a 16-bit low-rank branch that holds the outliers. The logical weight is `[N, K]`; a stack is refused.
- Params: `nvfp4`'s.
- Parts: `nvfp4`'s `weight`, `scale`, `scale_2` (one element) and `input_scale` (optional, one element).
  `pre_quant_scale`: `F32`, `BF16` or `F16` on the column grid. `channel_scale` (optional): `F32` or `F8_E4M3` on the
  row grid. `lowrank_down`: `BF16`, `F16` or `F32`, `[R, K]` with `R ≥ 1`; `lowrank_up`: the same dtypes, `[N, R]`.
- Decode, with `v` `nvfp4`'s value without `× p` (`(T[q] × s(i, j)) × g`, or `T[q] × (s(i, j) ÷ g)`), `c` the factor
  `channel_scale[i]` and `p` `pre_quant_scale[j]`: `round_L((((v × c) × p) + up[i, 0] × down[0, j]) + … +
  up[i, R−1] × down[R−1, j])`, the branch's terms added in order of `r`. Without a `channel_scale`, `× c` is left out.

At run time `p` (the smoothing's reciprocal) multiplies the activations the residual takes, `input_scale` quantizes
them, and the branch takes the activations as they are: `down` already holds the smoothing. Nunchaku's `qweight`,
`wscales`, `wtscale`, `wcscales`, `smooth_factor`, `proj_down` and `proj_up` are `weight`, `scale`, `scale_2`,
`channel_scale`, `1 / p`, `lowrank_down` transposed and `lowrank_up` here, out of its kernel's tiles. A reader of an
older selection rule holds the name outside its lane table (§7), so it never reads such a header as another lane.

### `fp8.blockwise`

FP8 elements and one scale per tile of each matrix (DeepSeek-V3 and later, Qwen3-FP8, Kimi-K2, MiniMax-M2, GLM-5-FP8;
compressed-tensors' block strategy).
- Params: `block_size: [Bᵣ, B_c]`, two positive integers (`[128, 128]` in practice).
- Parts: `weight`: `F8_E4M3`, the logical shape. `scale`: `F32`, `BF16`, `F16` or `F8_E8M0`, as the producer stored
  it, on tiles of `Bᵣ × B_c`.
- Decode: `round_L(weight[i, j] × s(i, j))`.

The scale multiplies. DeepSeek's and transformers' `weight_scale_inv` (the inverse of the factor the weight was
multiplied by when quantized; DeepSeek-V4 names it `scale`) and compressed-tensors' `weight_scale` are this `scale`.
Under `scale_fmt: ue8m0` every scale is a power of two, stored `F32` (DeepSeek-V3.1) or `F8_E8M0` (DeepSeek-V4).

### `mxfp4`

The OCP Microscaling MXFP4 format: an E2M1 element per weight and a power-of-two scale per 32 consecutive elements of
a row (the last block of a row may be short).
- Params: `block_size: 32`; `transposed`: `false` or `true` (transposed storage, above).
- Parts: `weight`: `F4`, the logical shape, or `S` when `transposed` (§5's packing). `scale`: `F8_E8M0` on row
  blocks of 32, `row_major`.
- Decode, with `T` the 16 E2M1 values (§5): `round_L(T[q] × s(i, j))`.

Every producer seen writes these bytes, the even element in the low nibble and the scales row-major: gpt-oss's
`<module>_blocks` (`U8 [E, N, K/32, 16]`, a row's blocks in order) and `<module>_scales`, read as transformers'
`<module>` `[E, K, N]` with `transposed: true`; compressed-tensors' `weight_packed` and `weight_scale`, AMD Quark's
`weight` and `weight_scale` (`pack_method: reorder`), MLX's `weight` (`U32` words, little-endian) and `scales`, and
DeepSeek-V4's FP4 experts (`weight` `I8`, `scale`).

### `ggml.*`

ggml's block types as llama.cpp writes them in a GGUF (`ggml-common.h`, and `dequantize_row_*` in `ggml-quants.c`,
llama.cpp `ff5a233`): one scheme per type, named `ggml.<type>` with ggml's type name in lowercase (ggml's block layouts; GGUF is only
the container a GGUF import reads them from). ggml's plain types
(`f32`, `f16`, `bf16`, `i8`…`i64`, `f64`) are plain tensors.
- Params: `block_size`: the type's `n` below.
- Parts: `blocks`: `U8`, the type's structs of `S` bytes, as block structs `[lead…, C/n, S]` when `n` divides the last
  extent `C`, else `[N/n, S]` for a tensor of `N` elements (ComfyUI-GGUF stores a tensor whose last extent is not
  whole blocks reshaped). Either way struct `k` holds elements `k·n … k·n + n − 1` of the tensor in row-major order.
  `ggml.nvfp4` adds `scale` and `input_scale` (optional, `F32`, one element each): ggml's `<name>.scale` and
  `<name>.input_scale` tensors.
- Decode, any shape whose element count is a multiple of `n`: element `t` of a struct is `round_L(v)`, with `v` below
  evaluated in f32 in ggml's own order, as written. `d`, `m` and `dmin` are the struct's `F16` fields, `lo(x) = x & 15`,
  `hi(x) = x >> 4`, `bit(x, k) = (x >> k) & 1`, and `K` is Appendix A.2.

| Type | `n` | `S` | Fields (byte offset) | `v` for element `t` |
|---|---|---|---|---|
| `q4_0` | 32 | 18 | `d`@0, `qs[16]`@2 | `(q − 8) × d`, `q = lo(qs[t])` for `t < 16`, else `hi(qs[t − 16])` |
| `q4_1` | 32 | 20 | `d`@0, `m`@2, `qs[16]`@4 | `q × d + m`, `q` as `q4_0` |
| `q5_0` | 32 | 22 | `d`@0, `qh` U32@2, `qs[16]`@6 | `(q − 16) × d`, `q` = `q4_0`'s nibble `+ 16·bit(qh, t)` |
| `q5_1` | 32 | 24 | `d`@0, `m`@2, `qh` U32@4, `qs[16]`@8 | `q × d + m`, `q` as `q5_0` |
| `q8_0` | 32 | 34 | `d`@0, `qs` I8[32]@2 | `qs[t] × d` |
| `q2_k` | 256 | 84 | `scales[16]`@0, `qs[64]`@16, `d`@80, `dmin`@82 | `(d × lo(c)) × q − dmin × hi(c)`, `c = scales[b]`, `q = (qs[32h + 16·(b mod 2) + l] >> 2j) & 3` |
| `q3_k` | 256 | 110 | `hmask[32]`@0, `qs[64]`@32, `scales[12]`@96, `d`@108 | `(d × (c − 32)) × (q − 4 + 4·bit(hmask[16·(b mod 2) + l], ⌊t/32⌋))`, `q` as `q2_k`, `c = lo4 + 16·((scales[8 + b mod 4] >> 2·⌊b/4⌋) & 3)` with `lo4 = lo(scales[b])` for `b < 8`, else `hi(scales[b − 8])` |
| `q4_k` | 256 | 144 | `d`@0, `dmin`@2, `scales[12]`@4, `qs[128]`@16 | `(d × c) × q − dmin × e`, `q = lo` (`t mod 64 < 32`) or `hi` of `qs[32·⌊t/64⌋ + t mod 32]`, `(c, e)` the 6-bit pair `a` below |
| `q5_k` | 256 | 176 | `d`@0, `dmin`@2, `scales[12]`@4, `qh[32]`@16, `qs[128]`@48 | as `q4_k` with `q + 16·bit(qh[t mod 32], a)` |
| `q6_k` | 256 | 210 | `ql[128]`@0, `qh[64]`@128, `scales` I8[16]@192, `d`@208 | `(d × scales[8h + ⌊l/16⌋ + 2j]) × (q − 32)`, `q = lo` (`j` even) or `hi` of `ql[64h + 32·(j mod 2) + l]`, `+ 16·((qh[32h + l] >> 2j) & 3)` |
| `mxfp4` | 32 | 17 | `e` U8@0, `qs[16]`@1 | `K[q] × 2^(e − 128)`, `q` as `q4_0`; every `e` is a power of two (no NaN) |
| `nvfp4` | 64 | 36 | `d[4]` UE4M3@0, `qs[32]`@4 | `K[q] × (UE4M3(d[s]) × 0.5)`, `s = ⌊t/16⌋`, `q = lo` (`t mod 16 < 8`) or `hi` of `qs[8s + t mod 8]`; then `× scale` when present |
| `q1_0` | 128 | 18 | `d`@0, `qs[16]`@2 | `d` if `bit(qs[⌊t/8⌋], t mod 8)`, else `−d` |
| `q2_0` | 64 | 18 | `d`@0, `qs[16]`@2 | `(q − 1) × d`, `q = (qs[⌊t/4⌋] >> 2·(t mod 4)) & 3` |

In the k-types, `b = ⌊t/16⌋` (`q2_k`, `q3_k`) is the sub-block, `h = ⌊t/128⌋`, `j = ⌊(t mod 128)/32⌋`, and
`l = t mod 16` (`q2_k`, `q3_k`) or `t mod 32` (`q6_k`). `q4_k` and `q5_k` take sub-block
`a = ⌊t/32⌋`'s scale `c` and min `e` from `scales` (ggml's `get_scale_min_k4`): for `a < 4`, `c = scales[a] & 63`,
`e = scales[a + 4] & 63`; else `c = lo(scales[a + 4]) + 16·(scales[a − 4] >> 6)`, `e = hi(scales[a + 4]) +
16·(scales[a] >> 6)`.

Every product of a code with a scale is exact in f32 (`q6_k`'s second product aside), so only the add or subtract of
`q4_1`, `q5_1`, `q2_k`, `q4_k` and `q5_k`, `q6_k`'s second product and `nvfp4`'s `scale` round; a build of ggml that
fuses multiply-adds agrees. ggml's own encoder for each type is its `quantize_row_<type>_ref`; TensorFS's producer
`ggml-ref/1` is a port of those for `q8_0`, `q5_0`, `q5_1`, `q4_k`, `q5_k` and `q6_k` (llama.cpp b12466), bit-exact with
them as x86-64 builds of ggml run them (nothing contracts to a fused multiply-add there), and so with an x86-64
llama-quantize run without an importance matrix. aarch64 and Apple clang builds fuse, and may differ in the last bit.

### `gptq.int2`, `gptq.int3`, `gptq.int4`, `gptq.int8`

GPTQ's checkpoint layout (AutoGPTQ, GPTQModel, and the GPTQ exports of AutoRound and Optimum): `b`-bit codes (`b` is
the variant's 2, 3, 4 or 8), a zero and a scale per group of `g` inputs. The logical weight is `[N, K]` (`R = N`,
`C = K`) and `W = ⌈K/g⌉`.
- Params: `group_size`: `g`, a positive integer, or `-1` for one group per row (`g = K`); `symmetric`: boolean;
  `act_order`: boolean; `zero_offset`: `0` or `1`.
- Parts:
  - `qweight`: `I32 [⌈K·b/32⌉, N]`: the codes, stored transposed and packed `dense` along K (for `b` = 2, 4 and 8
    the same bytes as `word`), unsigned.
  - `qzeros`: `I32 [W, ⌈N·b/32⌉]`: each group's stored zero `r` as `[W, N]`, packed `dense` along N, unsigned.
  - `scales`: `F16` or `BF16` on row blocks of `g`, `transposed` (`[W, N]`).
  - `g_idx`: `I32 [K]`: each input's block of the zeros' and scales' grid.
- Decode: `z = (r + zero_offset) mod 2^b` per slot; `round_L((q − z(i, j)) × s(i, j))`.
- `act_order: false` requires `g_idx[j] = ⌊j/g⌋`, and `true` takes the groups from `g_idx` (GPTQ's `desc_act`).
  `symmetric: true` requires every `z` to be `2^(b−1)`. A reader MUST refuse either mismatch.

`zero_offset` is the zero convention. GPTQ's original checkpoints (`checkpoint_format: gptq`: AutoGPTQ, and
GPTQModel's default export) store `z − 1`, so `zero_offset: 1`; GPTQModel's `gptq_v2` stores `z`, so `0`. A v1 zero
of 0 is stored `2^b − 1` and decodes to 0, as AutoGPTQ's and GPTQModel's offline dequantizers read it. GPTQModel's v1
export subtracts 1 from every slot in one 32-bit subtraction, so the slot after a zero of 0 borrows and decodes one
low (vector `v1-zero-borrow`).

### `awq.int4`

AutoAWQ's GEMM layout (`version: gemm`; GPTQModel's AWQ export writes the same bytes): 4-bit codes, a zero and a scale
per group of `g` inputs. The logical weight is `[N, K]` and `W = ⌈K/g⌉`.
- Params: `group_size`: `g`, a positive integer, or `-1` (`g = K`).
- Parts:
  - `qweight`: `I32 [K, ⌈N/8⌉]`: the codes, stored transposed and packed `word` along N with the order
    `[0, 2, 4, 6, 1, 3, 5, 7]` (slot `s` of word `t` holds column `8t + order[s]`), unsigned.
  - `qzeros`: `I32 [W, ⌈N/8⌉]`: each group's zero as `[W, N]`, packed the same way.
  - `scales`: `F16` or `BF16` on row blocks of `g`, `transposed` (`[W, N]`).
- Decode: `round_L((q − z(i, j)) × s(i, j))`.

AWQ's per-input activation scale is folded into the previous operation by its producers, so it is no part here.
AutoAWQ's GEMV and GEMV_FAST layouts are other schemes.

### `ct.int1` … `ct.int8`

compressed-tensors' `pack-quantized` format (llm-compressor's W4A16 and W8A16, Kimi-K2-Thinking): signed `b`-bit
codes (`b` is the variant's 1 to 8), and per group of `g` inputs a scale and, when asymmetric, a zero point. `N` is
the logical shape's second-last extent, a matrix's rows, and `W = ⌈C/g⌉`.
- Params: `group_size`: `g`, a positive integer; `strategy`: `group`, or `channel` with `g = C`; `symmetric`: boolean;
  `packing`: `dense` (compressed-tensors 0.17 and later) or `word` (before: `⌊32/b⌋` codes to a word). The two are the
  same bytes when `b` divides 32.
- Parts:
  - `weight_packed`: `I32`, the logical shape with C counted in words: the codes packed `packing` along C, each
    stored as `q + 2^(b−1)`.
  - `weight_scale`: `F32`, `BF16` or `F16` on row blocks of `g`, `row_major`.
  - `weight_zero_point`: `I32`, present exactly when `symmetric` is false: each matrix's zero points `[N, W]`, offset
    the same way and packed `packing` along N; its shape is the logical one before N, then N counted in words, then
    `W`.
  - `weight_shape`: `I32` or `I64 [rank]`: the logical shape; a reader MUST refuse another.
  - `weight_g_idx` (optional): `I32 [C]`: each column's block of the grid, from a group act order (`actorder:
    group`, which compressed-tensors wrote until 0.18).
- Decode: `round_L((q − zp(i, j)) × s(i, j))`, or `round_L(q × s(i, j))` when symmetric.

compressed-tensors groups the columns sorted by `weight_g_idx` in runs of `g`, which is the stated group only when
each group holds its `g` columns (the last, `C − (W − 1)·g`); a reader MUST refuse another. A `−1` anywhere in it is
compressed-tensors' unset index: the column order.

### `bnb.nf4`, `bnb.fp4`

bitsandbytes' 4-bit weights (QLoRA, Transformers' `load_in_4bit`, Forge): a 4-bit code per element of the tensor
*flattened* row-major, indexing the scheme's table, in blocks of `block_size` consecutive elements, each scaled by its
absolute maximum. `double_quant` (bnb's `compress_statistics`) stores those as 8-bit codes of their own.
- Params: `block_size`: 32, 64, 128, 256, 512, 1024, 2048 or 4096; `double_quant`: `true` or `false`.
- Parts, with `n` elements and `m = ⌈n/block_size⌉` blocks:
  - `weight`: `U8 [⌈n/2⌉, 1]`, the codes packed `word`-fill `high_first`: element `2k` is the high nibble of byte
    `k`. An odd `n` leaves the last low nibble unused (bnb writes the code of 0).
  - `quant_map`: `F32 [16]`, the table. A decoder MUST refuse one not equal, as numbers, to the scheme's table `T`:
    Appendix A.3 (NF4) or A.4 (FP4).
  - `absmax`: `F32 [m]`; with `double_quant`, `U8 [m]` codes.
  - With `double_quant`, and only then: `nested_absmax`: `F32 [⌈m/256⌉]`; `nested_quant_map`: `F32 [256]` (bnb
    writes its 8-bit dynamic map); `nested_offset`: `F32`, one element.
- Decode, element `t` with code `q` in block `b = ⌊t/block_size⌋`: `round_L(T[q] × s_b)`, where `s_b = absmax[b]`,
  or with `double_quant` `s_b = (nested_quant_map[absmax[b]] × nested_absmax[⌊b/256⌋]) + nested_offset`.

`T` is the table bnb's kernels decode with; FP4's code 8 is −0 there (bit 3 is the sign) and +0 in the `quant_map`
bnb stores. bnb's `<key>.weight.absmax`, `.quant_map`, `.nested_absmax` and `.nested_quant_map` are the parts of those
roles. Its `<key>.weight.quant_state.bitsandbytes__<nf4|fp4>` (a `U8` JSON document) names the scheme
(`quant_type`) and states `block_size` (`blocksize`), the logical dtype and shape (`dtype`, `shape`) and
`nested_offset`; its `nested_blocksize` is 256 and `nested_dtype` `float32`.

### `bnb.int8`

LLM.int8() weights (Transformers' `load_in_8bit`), one absmax per output row.
- Params: none.
- Parts: `weight`: `I8 [N, K]`, the logical shape (rank 2). `SCB`: `F32` on the row grid. `weight_format`
  (optional): `U8`, one element; a decoder MUST refuse any value but `0` (bnb's row-major layout).
- Decode: `round_L((weight[i, j] × SCB[i]) × r)`, with `r = 0x3C010204`, the f32 nearest 1/127. bnb multiplies by
  `r`, so this is not `int8.rowwise`.

### `comfy.asym_w4a8_int8`, `comfy.w6a8_int8`

comfy-kitchen's `AsymW4A8Int8Layout` at 4 and 6 bits: `b`-bit codes (`b` is 4 or 6) in the rotated basis,
requantized to int8 by a scale per group of `g` inputs, then rotated back by `kron_regular_h4` per block of `B`
inputs and scaled per row. The split-plane packing, codebook and correction are kitchen's own, so the names stay.
ComfyUI stores the parts as `<key>.weight`, `.weight_s_channel` (`scale`), `.weight_s_rel` (`group_scale`),
`.weight_codebook` (`codebook`) and `.weight_correction` (`correction`), with the marker's `group_size` and
`convrot_groupsize`.
- Params: `group_size`: `g`, for `asym_w4a8_int8` 4, 8 or a multiple of 16, for `w6a8_int8` a multiple of 16;
  `rotation: "kron_regular_h4"`; `rotation_size: B`, `B = 4^k`, `1 ≤ k ≤ 8`.
- Parts:
  - `weight`: `I8 [lead…, C·b/8]`, `C` a multiple of `B` and of `g`. A row is `C/2` bytes of unsigned 4-bit codes,
    column `j` in bits `4·(j mod 2)` of byte `⌊j/2⌋`; at 6 bits, then `C/4` bytes of each code's two high bits,
    column `j` in bits `2·(j mod 4)` of byte `C/2 + ⌊j/4⌋`.
  - `group_scale`: `F8_E4M3` or `F32` on row blocks of `g`, `row_major`.
  - `scale`: `F32` on the row grid.
  - `codebook` (optional, `asym_w4a8_int8` only): `F32`, 16 elements, any shape.
  - `correction` (optional, `asym_w4a8_int8` only): `F32`, `BF16` or `F16` on row blocks of `g`, `transposed`
    (`[C/g, R]`).
- Decode, with `y` and `k` as `int8.convrot`:
  1. The level: `v = codebook[q]`, or `q − 2^(b−1)` without a codebook.
  2. `q8[i, j] = clamp(round(v × group_scale(i, j)), −127, 127)`, the product one f32 multiply rounded to nearest,
     ties to even; a NaN product refuses the decode.
  3. `y[i, g, ·] = q8[i, gB : gB + B] · H_B`, exact.
  4. `value[i, gB + j] = round_L(((y[i, g, j] × scale[i]) + z(i, gB + j)) × 2^−k)`, with `+ z` only where there
     is a `correction`: `z(i, c) = Σ_h corr(i, h) × M_h(c)` over the groups `h` that meet `c`'s block, in
     ascending order, summed left to right from the first term. `M_h(c)` is the exact integer sum of column
     `c mod B` of `H_B` over the rows of the block that group `h` covers.

The codebook is kitchen's 16 levels (a frozen Lloyd-Max table, or one fitted to the layer); without one the grid is
uniform. `correction` is kitchen's asymmetric grid's per-group offset in the rotated basis, which the rotation
carries back with the block.

### `w4a8.convrot`

`comfy.asym_w4a8_int8` under Cozy's own name, at one profile: the w4a8 lane's scheme (§7). Its parts and decode are
that scheme's, with `group_size` 16, `group_scale` `F8_E4M3` and no `correction`; the `codebook` stays optional.
A reader that does not know the name refuses it on a GPU, so it never serves the file as another lane.
- Params: `group_size: 16`; `rotation: "kron_regular_h4"`; `rotation_size: B`, `B = 4^k`, `1 ≤ k ≤ 8`.

### Plain tensors

A plain tensor's bytes are its value; reading it is a copy, whatever its dtype.

### Defining another scheme

A new scheme is an addition within major 1 (§8). Its definition must specify the name, complete parameter set and accepted
values, each part's role/dtype/shape, physical packing, decoding arithmetic and rounding. Any fixed table must
include its exact values and byte digest. Conformance cases should include independently obtained values and
invalid inputs. These requirements describe the format; they do not require a particular implementation language
or source-tree layout.

<a id="7-repo-store-and-origin"></a>
## 7. Models, store and origin

```
{format: "cozytensors.model/1", name: "<org>/<name>", releases: [{version, lanes: {lane: object-ref}, visibility: "public" | "private"}], checkpoints: [object-ref], deleted: [version]}
```

A model document records one named model's checkpoints and releases:

- A **checkpoint** (§3) is a tree; its id is the tree's object ref, `sha256:<hex>`. Every upload
  creates one. `checkpoints` lists saved states not named by a release, newest last.
- A **release** selects one checkpoint per lane under a version. `releases` lists versions oldest
  first. Every `model/1` release MUST declare `visibility` as `public` or `private`; missing or
  unknown visibility is a refusal. Unpublishing retains a private release and its immutable lane
  selection. Public discovery and default newest resolution skip private releases. An authorized
  owner can explicitly select a private version; local readers can select a private version whose
  data they already hold. A checkpoint without a public release remains private.
- `deleted` (optional) lists deleted versions in deletion order. Deleted versions are burned and
  cannot be published again. Unpublishing does not burn a version.
- Model names are case-insensitive: `Acme/SDXL` and `acme/sdxl` identify one model. Paths use ASCII
  lowercase (`refs/acme/sdxl.json`); the document preserves the writer's spelling.
- Every referenced checkpoint is a root, including retained private releases. Keeping a complete
  copy of a model requires retaining these closures. Public visibility is not a GC decision.
- A **store** or **static origin** holds `refs/<org>/<name>.json` and `blobs/…` (§1). A machine's
  local model (`local/<name>`) can resolve its newest saved checkpoint when it has no releases.

**Single format.** Writers emit `cozytensors.model/1` only (xs-250). When opening a local store
that still holds older `cozytensors.repo/1` documents, the store converts them in place to
`cozytensors.model/1` under its `refs` lock. This mutable-document transition does not change
immutable tree, header or chunk bytes or identities.

**Resolution.** A consumer selects a model checkpoint by id, or a release (default: newest public)
and one lane. The Hub selects a lane by actual stored kinds and byte sizes, hardware support and
fit (distribution.md §2), following [`selection.json`](selection.json). Its `schemes` are the encodings the
runtime computes with; a lane that holds another is not selected by itself. Of lanes that rank alike, one that
holds an encoding of `last` comes after the others, whatever its size, and by the last one it holds. A static origin uses its
only offered lane or the caller's explicit lane.

**Closure.** A header's closure is the header and every object it cites, its `chunks` and each component's assets. A
tree's closure is the tree, every object its `files` cite, and its header's closure. A copy is complete when its whole
closure is present. A reader that needs only some components MAY fetch only the chunks their locations touch and
their assets.

Closure follows only these defined reference slots. Object contents and unknown extension fields are opaque;
an object reference that merely appears inside metadata is not a dependency. Same-major extensions MUST put
additional required dependencies in the existing chunk, asset or tree-file slots. They MUST NOT require an old
reader, copier or collector to discover a new kind of reference edge.

**Profile.** What a header holds, as `selection.json` reads it: `{family, bits, bytes, kinds}`. A tensor's kind is
its encoding scheme or, for plain tensors, its dtype; `bytes` sums all tensor locations, `kinds` lists the unique
names. Its family is the table's family of the kind with the fewest bits (an nvfp4 header that keeps sensitive
layers in int8 is 4 bits); of equal bits, the most stored bytes, then lexical kind order. A header holding an
encoded kind the table does not name has no family (empty, 0 bits).

## 8. Versioning

- Within major 1, a writer may add fields, trailing record elements, schemes and dtypes, and the tag stays
  `<kind>/1`. Their absence keeps the old meaning, and readers of the major read them. New fields use the existing
  extension value domain (§9) and closure rules (§7).
- Every location carries its `length`, so a reader reads a document with a scheme or dtype it does not know,
  locates and verifies every byte, and refuses only a decode or typed view of the tensors that use it. A new param of
  an existing scheme is the same: a decoder refuses the tensors whose params it does not know (§6).
- A change that alters the meaning of an existing field, scheme or param is a new major.

## 9. Encoding

**Header: deterministic CBOR.** A header is CBOR (RFC 8949) in core deterministic encoding (§4.2.1), so equal headers
have equal bytes and equal object refs. A reader MUST refuse:
- anything but unsigned and negative integers, byte and text strings, arrays, maps with text keys, `true` and
  `false`, and inside a config (§4) floats and `null`: tags, `undefined` and other simple values are refused, and so
  are floats and `null` anywhere else;
- a float that is not finite, or not in the shortest of half, single and double precision that holds its value
  exactly;
- a head that is not in its shortest form, an indefinite length, map keys out of the bytewise order of their
  encodings or repeated, invalid UTF-8, and bytes after the root;
- a byte string anywhere but an object's SHA-256 (and later fields);
- an integer outside [−2^63, 2^64).

Unknown trailing fields use the existing value domain, with byte strings additionally permitted recursively.
They do not make floats, `null`, tags or other new value types valid outside recognized config maps.

Lossless decoding and re-encoding of the complete CBOR value reproduces its bytes. A typed reader may expose only
recognized fields and discard extensions; reconstructing a header from that projection creates a new object.
A copier that preserves object identity MUST retain the original bytes, including its format tag and extensions.

**Tree and repo: JSON.** UTF-8 JSON (RFC 8259) whose top level is an object; §2's values map to JSON in the obvious
way. A reader MUST refuse invalid UTF-8 or JSON, a top level that is not an object, a repeated key in any object, any
number with a fraction or exponent, `NaN` or `Infinity`, any integer outside [−2^63, 2^64), `null`, and a field of the
wrong JSON type. Whitespace between tokens is allowed. A writer MUST produce the canonical form:
- object keys sorted by their UTF-8 bytes; no whitespace;
- integers in shortest decimal (no `+`, no leading zeros, `-` only for negatives);
- strings with `"` and `\` escaped as `\"` and `\\`, the controls U+0008, U+0009, U+000A, U+000C and U+000D as `\b`,
  `\t`, `\n`, `\f`, `\r`, other controls below U+0020 as `\u00XX` (lowercase hex), and every other character as its
  UTF-8 bytes (Python: `json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`);
- optional fields at their default omitted: an empty `lane` or `deleted`.

## 10. Chunks (informative)

Readers need only locations (and, when streaming by logical unit, optional pack-time `group_id` metadata). Writers
SHOULD lay tensors out by this rule, which aligns slabs for direct I/O (`O_DIRECT`), caps physical chunks and transfer
windows at `<= 64 MiB`, and separates **logical block/group identity** from physical transfer windows:

1. **Order.** Parts in header order (components, their tensors, each tensor's parts); the layout never reorders.
2. **Alignment.** Every chunk slab and every part start offset is a multiple of 4 KiB (`4096` bytes, zero padding) so
   `O_DIRECT` positioned reads require zero read-modify-write bounce copies; intra-slab GPU kernel bindings align to
   256 bytes or wider as required by the target layout.
3. **Logical group identity independent of `<= 64 MiB` transfer windows.** Each tensor may carry an explicit pack-time
   logical `group_id: Option<u32>` (§4) identifying its logical block or selectively-skippable group (replacing runtime
   string-prefix heuristics). Two tensors with different components or different logical group identities MUST NOT share
   a chunk, so selective downloads and block-scoped streaming never pull unrelated bytes. **Logical group size is NOT
   capped at 64 MiB**: whenever a logical group's cumulative bytes exceed `64 MiB`, it spills contiguously onto offset
   `0` of consecutive `<= 64 MiB` chunks and streams cleanly across multiple `<= 64 MiB` physical transfer windows
   without violating this specification.
4. **Standalone reuse.** Only explicit pre-existing standalone objects (such as reused grid chunks) split every `64 MiB`
   into dedicated chunks. Zero-length parts take no space. Chunks never span components.

The chunk concatenation is not a safetensors file (padding); export rebuilds one.

**Construction order of an import.** A converter should obtain the target model's construction order from its
producer or a reference for that model class. A container that stores keys alphabetically does not itself supply
construction order. A reference can be applied structurally:

- a key is a path of dot-separated segments; a segment made only of digits is an index;
- children of one parent come in the order the reference gives children of the same parent pattern (indices written
  `#`), merged over every instance of that parent; indices ascend;
- a child the reference does not hold, or every key of a class without a reference, keeps the source's data order
  after the known children, and is reported.

## 11. Complete portable file and logical view

A complete portable `.cozytensors` file contains its header (§4) and every object the header cites. Its layout is
also the checkpoint's **logical file**, which a reader can assemble from CAS objects on demand:

- offset 0: the header's bytes;
- then each object of `chunks` in order, then every component's assets (components in header order, each
  component's in its asset map's encoded key order, §9), each object starting at the next multiple of 4096 after the
  previous one ends; an object cited twice appears twice;
- gaps are zero bytes, and the file ends where its last object ends.

The layout depends only on the header, so every object's offset follows from it.

The first definite-length CBOR item frames the header; no prefix, trailer or rewritten header is added. A complete
file's length MUST equal the last object's end (the header's end when there are no objects). Admission MUST check
every occurrence's declared length and SHA-256, including repeated references and objects already present in a
cache, and MUST refuse truncation, trailing data, nonzero alignment gaps and conflicting lengths for one digest.
Offsets and lengths use checked 64-bit arithmetic. Copying and verification stream bounded buffers; they do not
read the whole checkpoint into memory. Only verified objects enter the existing CAS, and the header and tree are
published after all payload checks pass. Header and object identities are unchanged by export and admission.

A legacy **thin header** is exactly the header bytes and requires an external object source. Store snapshots and
plain folders can still use thin headers with `chunks/` or a configured store. A header with cited objects is never
a complete portable file by itself; the explicit complete-file admission operation refuses it. A header with no
objects is already complete. `Client::open` accepts complete files and legacy thin headers; `Checkpoint::write_file`
and a Writer's file destination produce complete files. Range reads after admission use the ordinary CAS reader.

This proves closure of declared model data, not an arbitrary model's loading contract. Importers and compatible
packages must retain and require the construction config, tokenizer assets and adapter parameters their model
needs. Ancillary documentation and previews remain outside that closure; executable implementation remains in
the installed package and Runtime.

## 12. `cozytensors/2` Execution-Ready Canonical Checkpoints

`cozytensors/2` upgrades the header contract from a raw upstream mirror into an execution-ready canonical artifact
while keeping the immutable transport and storage layers **100% intact**:

- Content-addressed blobs at `blobs/<sha256[0:2]>/<sha256[2:4]>/<sha256>` (§1), `<= 64 MiB` physical chunks,
  `cozytensors.tree/1` (§3), `cozytensors.model/1` (§7), deterministic RFC 8949 core CBOR (§9), and portable complete
  files (§11) are unchanged.
- Only the header format tag (`"cozytensors/2"`), component/tensor metadata records, and execution-layout invariants
  change.

### 12.1 Wire Structure (Deterministic CBOR)

A `cozytensors/2` header uses the exact RFC 8949 core deterministic CBOR rules of §9 (definite lengths, shortest
heads, text-keyed maps sorted by encoded key bytes, no tags, floats/null only inside `config`):

```text
header_v2    = ["cozytensors/2", chunks: [* object], encodings: [* encoding], pipeline, components: [* component_v2], metadata]
component_v2 = [name, class, config, tensors: [* tensor_v2], assets: {* path => object}, config_file, arch, groups: [* group_meta]]
tensor_v2    = [key, dtype, shape, 0, location, group_id]                ; plain
             / [key, dtype, shape, encoding_index, [+ part], group_id]   ; encoded, index >= 1
group_meta   = [group_id: uint, kind: group_kind, aligned_bytes: uint]
group_kind   = ["pinned_shared"]
             / ["streamed_block", index: uint]
             / ["stage_only"]
```

- `config_file` is always written positionally (`"config.json"` for the default) because `arch` and `groups` follow it.
- `class` is preserved purely as informative upstream provenance (`["", "", ""]` when none); runtime execution never
  switches on `class`.
- `groups` MUST be sorted in strictly ascending `group_id` order with no duplicate `group_id` entries so CBOR bytes
  are uniquely determined. A reader MUST refuse unsorted or duplicate `groups` entries.

### 12.2 Open Namespaced Component Identity (`arch`) & Complete Typed `config`

- Every component in a `cozytensors/2` header MUST carry a non-empty, open, namespaced architecture tag `arch`:
  `<namespace>/<major>` where `<major>` is a positive base-10 integer without leading zeros (`1`, `2`, ...) and
  `<namespace>` consists of at least two lowercase `[a-z0-9_-]` segments separated by `.` or `/` (starting with
  `[a-z0-9]`, total length `<= 128` bytes).
- **`arch` is intentionally OPEN (never a closed central registry or enum):**
  - Built-in Cozy architectures use the `cozy.` namespace: e.g. `cozy.qwen_image_2.dit/1`,
    `cozy.flux_3_klein.dit/1`, `cozy.minimax_h3.dit/1`, `cozy.minimax_h3_image.dit/1`, `cozy.p_h3_image.dit/1`,
    `cozy.p_h3_image.text_connector/1`, `cozy.minimax_h3.video_vae/1`, `cozy.minimax_h3.audio_vae/1`,
    `cozy.autoencoder_kl.vae/1`, `cozy.birefnet/1`, `cozy.qwen3.lm/1`, `cozy.qwen3_vl.lm/1`, `cozy.qwen3_vl.vision/1`,
    `cozy.qwen3_5.lm/1`, `cozy.qwen4.lm/1`, `cozy.lora/1`, `cozy.tokenizer/1`, `cozy.scheduler/1`, `cozy.processor/1`.
  - Third-party packages (e.g. `.wasm` model packages) MAY define their own namespace (e.g. `alice/my_dit/1` or
    `org.example.my_dit/1`) and their own typed `config` map; `cozytensors` and runtime loaders MUST accept any valid
    namespaced `arch` string without requiring a central registration.
  - `cozy.unrecognized/1` is a component its import didn't recognize: its keys and `config` are its source's own, so §12.3 and the next rule don't hold for it, and a loader that needs a known model MUST refuse it. A writer MUST NOT give a component the architecture of a model it only resembles. A mixture of experts has a name of its own beside the model without (`cozy.qwen3_5_moe.lm/1` beside `cozy.qwen3_5.lm/1`), whatever class its source declares.
- `component.config` MUST hold the **complete canonical typed config** expected by `arch`, deserializable directly via
  `Component::config_as::<T>()` with zero missing required fields, zero tensor-shape sniffing, zero GGUF-KV synthesis,
  and zero upstream alias probing.

### 12.3 Canonical Cozy Tensor Namespace

All ETL normalization happens strictly when a checkpoint is imported or migrated; both give the same tensors, names and groups:

- Strip wrapper prefixes (`model.`, `diffusion_model.`, `fl2va_turbo.`, `fl2va_regenerate.`, `.base_layer.`).
- Strip all training-only / eval-unused tensors (`*.num_batches_tracked`, `*.relative_position_index`, BiRefNet
  `decoder.conv_ms_spvn_*` and `decoder.gdt_convs_pred_*`, duplicate `vocoder.*`).
- Use ONE canonical LLM/VLM tensor namespace (`token_embd.*`, `blk.{i}.*`, `output_norm.*`, `output.*`,
  `v.patch_embd.*`, `v.position_embd.*`, `v.blk.{i}.*`, `v.post_ln.*`, `mm.fc1.*`, `mm.fc2.*`, `v.deepstack.{k}.*`,
  `mtp.*`), eliminating runtime HF↔GGUF key translation and multi-spelling probes.
- Normalize LoRA/DoRA tensors to canonical `<module>.lora_A.weight`, `<module>.lora_B.weight`, optional
  `<module>.alpha`, and `<module>.lora_magnitude_vector` (`[out]`).

### 12.4 Execution-Ready Weights

A `cozytensors/2` checkpoint MUST require zero load-time math, casting, or layout transcoding:

1. **Canonical `ExecLayout`:** Every tensor a kernel computes with MUST pass canonical execution-layout validation (`Plain` with a known
   dtype, `int8.convrot`, `fp8.tensorwise`, `fp8.rowwise`, `nvfp4` with `block_size=16, global_scale="multiply",
   nibble_order="low_first", scale_layout="row_major"`, `svdq.nvfp4` with canonical NVFP4 params, `w4a8.convrot`, or
   canonical `ggml.{q8_0,q4_0,q4_1,q5_0,q5_1,q4_k,q5_k,q6_k}`). Other forms of these (`high_first`, `cublas_128x4`, `divide`,
   `comfy.asym_w4a8_int8`) MUST be transcoded at import/migration time, and one of these schemes with other parameters
   is refused in a `cozytensors/2` header. A scheme that is none of these (`ggml.q3_k`, `bnb.*`, `gptq.*`) MAY be held as
   its source has it, with no row tail; whatever computes with the tensor MUST refuse it.
2. **Pre-widened `F32` floating-point scales:** For `int8.convrot`, `fp8.rowwise`, `fp8.tensorwise`, and
   `w4a8.convrot`, the `scale` part MUST have dtype `F32` (never `BF16` or `F16`). Microscaling block scales
   (`nvfp4` / `svdq.nvfp4` `scale`) remain `F8_E4M3` with `F32` `scale_2`.
3. **Pre-folded `weight_norm` & runtime constants:** `weight_g`/`weight_v` pairs are folded into `weight` (`F32`,
   dim-0 L2 normalization), `audio_vae` QKV biases are pre-concatenated into `pre_block.attn.qkv.bias`, and GDN
   `ssm_a` decay constants are pre-converted to `ssm_a_log = ln(-ssm_a)` (`F32`).
   An LLM's config MUST say in `cozy_gguf_canonical` whether its tensors hold the values llama.cpp's converter writes (`true`) or Hugging Face's (`false`), whatever their names: for Qwen3.5 and later the norms are `1 + w` and the delta net's value heads go round the key heads in the first, `w` and grouped by key head in the second. Neither is converted into the other: a quantized block can't be.
4. **Kernel-exact dtypes & shapes:** 1D block norm/bias dtypes are aligned to the kernel's expected dtype; 2D
   depthwise `conv1d` weights `[C, K]` are reshaped to 3D `[C, 1, K]`.
5. **Pre-zeroed 512-element GGML row tails:** For every `ggml.*` tensor whose row width `ne0` is not divisible by 512,
   its chunk(s) MUST reserve at least `row_tail_bytes(ne0)` zero-filled (`0x00`) bytes immediately following its
   `blocks` payload before any subsequent part or the end of the group slab.

### 12.5 Mandatory Pack-Time `group_id`, `GroupMeta`, and 256B / 4 KiB Slab Packing

- Every tensor in a `cozytensors/2` header MUST carry an explicit `group_id: u32` matching an entry in its
  component's `groups` table:
  - `0` (`PinnedShared`): always-resident shared weights (embeddings, input/output projections, global norms).
  - `1..0x7fff_ffff` (`StreamedBlock { index }`, where `group_id == index + 1`): numbered execution blocks `0..N`.
  - `0x8000_0000..=0x8000_0fff` (`StageOnly`, base static slots): selectively-skippable or stage-only base groups
    (AdaLN projections, `lm_head`, vision tower, MTP draft head, VAE encoder/decoder isolation, audio sub-heads, token
    refiner).
  - `0x8000_1000..=0xffff_ffff` (`StageOnly`, `GROUP_ADAPTER_STAGE_BASE`): reserved for runtime-grafted adapter overlay
    groups inside in-memory by-reference composed adapter views (components carrying `model_adapters.json`).
- Every declared entry in `groups` MUST be referenced by at least one tensor in its component (components with zero
  tensors have an empty `groups` list).
- **4 KiB group/chunk boundaries:** Two distinct `(component, group_id)` groups MUST NOT share a chunk. Every group's
  first non-zero-length part MUST start at a 4 KiB (`4096`-byte) boundary (offset `0` of its first chunk), and its
  owned chunks MUST form one contiguous index range `c_start..=c_end` in `chunks`.
- **256B intra-slab alignment:** Every non-zero-length tensor or part location MUST start at a multiple of `256` bytes
  (`SLAB_ALIGN`) inside its chunk, laid out monotonically without overlap in group order.
- **`aligned_bytes`:** For every group, `aligned_bytes` MUST be a multiple of `256` and MUST equal the sum of byte
  lengths of all chunks owned by that group (including 256B intra-slab zero padding, any pre-zeroed 512-element GGML
  row tails, and trailing zero padding to a 256B boundary). Groups exceeding `64 MiB` spill contiguously onto offset
  `0` of consecutive `<= 64 MiB` chunks.
- **Composed adapter view overlay exception (`model_adapters.json`, `group_id >= 0x8000_1000`):** Exclusively for
  `StageOnly` groups with `group_id >= GROUP_ADAPTER_STAGE_BASE` (`0x8000_1000`) inside a component carrying the
  `model_adapters.json` asset:
  1. The group's first non-zero-length part need only satisfy `256`-byte `SLAB_ALIGN` (rather than `4 KiB`), because
     by-reference grafting legitimately omits non-grafted leading tensors (such as `.alpha` scalars or skipped keys) at
     offset `0` of an immutable `cozytensors/2` LoRA chunk.
  2. `aligned_bytes` MUST equal `round_up_256(sum(chunk.length))` (`owned_bytes.next_multiple_of(256)`), which equals
     `owned_bytes` verbatim for `cozytensors/2` LoRAs and permits referencing legacy unpadded `cozytensors/1` LoRA
     chunks without copying bytes. Any direct slab reader materializing such a group MUST read each owned chunk's exact
     `chunk.length` bytes and zero-fill any trailing `aligned_bytes - owned_bytes` bytes rather than assuming
     `sum(chunk.length) == aligned_bytes`.
  Non-adapter checkpoints (no `model_adapters.json`) and ALL `PinnedShared`, `StreamedBlock`, and base `StageOnly`
  (`group_id < 0x8000_1000`) groups remain strictly subject to 4 KiB group start alignment and exact
  `aligned_bytes == sum(chunk.length)`.
- Consequently, streaming one logical block performs **one coalesced contiguous read → one pinned slab → one async H2D
  DMA**, with zero runtime zero-padding allocations.

### 12.6 Unified Metadata Provenance

`cozytensors/2` unifies write/quantize/migrate provenance under `metadata["provenance"]` (§4). Legacy
`metadata["native_quantization"]` MUST NOT appear in a `cozytensors/2` header and is strictly refused by v2 readers.

## Appendix A. Fixed tables

A scheme's constants (rule 2). Each table is listed in row-major order with its dtype and shape; its SHA-256 is that
of its little-endian bytes in that dtype, and a reader MAY check its copy against it.

### A.1 `H₄` (`kron_regular_h4`: `int8.convrot`, `int4.convrot`, `comfy.*`)

`I8 [4, 4]`, SHA-256 `8f2b2e629d1df5e0be97981cbf4b4d117c320dfec29a7cd72b2f497dcb680cea`:

```
[[ 1,  1,  1, -1],
 [ 1,  1, -1,  1],
 [ 1, -1,  1,  1],
 [-1,  1,  1,  1]]
```

### A.2 `K` (`ggml.mxfp4`, `ggml.nvfp4`)

ggml's `kvalues_fp4`: E2M1's values doubled, by code.

`I8 [16]`, SHA-256 `adf76b672d47eb7fc0afd4db132d548d59d3190aa0ad118fdbf569d5fd478f97`:

```
[0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]
```

### A.3 NF4 (`bnb.nf4`)

`F32 [16]`, SHA-256 `8501941daa1b8a90ad1bbfeb632e5101b5dddbc4bb52d6e55abcfd777e60c06a`:

```
[-1.0, -0.6961928, -0.52507305, -0.3949175, -0.28444138, -0.18477343, -0.091050036, 0.0,
 0.0795803, 0.1609302, 0.2461123, 0.33791524, 0.44070983, 0.562617, 0.72295684, 1.0]
```

### A.4 FP4 (`bnb.fp4`)

`F32 [16]`, SHA-256 `39af60562e49a4f14fa01b864d62e6cbf0693a3ecf51e7861fc54259abb16237`:

```
[0.0, 0.0052083335, 0.6666667, 1.0, 0.33333334, 0.5, 0.16666667, 0.25,
 -0.0, -0.0052083335, -0.6666667, -1.0, -0.33333334, -0.5, -0.16666667, -0.25]
```

