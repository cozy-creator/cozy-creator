# Weight contracts and fit (`cozy.weights/1`, `cozy.fit/1`)

A **weight contract** says what one component of one package variant reads from a checkpoint: the upstream config values its math depends on, every tensor it reads with its logical shape, and the encodings each tensor may be stored in. A package generates its contracts from its own weight declarations; nobody writes one by hand. **Fit** says whether a stored component (§4 of [cozytensors.md](cozytensors.md)) satisfies a contract, as a base checkpoint or as a LoRA of it. A contract names no package, class or architecture, and a header names no contract: compatibility is computed, both ways, from the two documents. Fit says a checkpoint loads; it never says it was verified.

The reference implementation is `cozytensors::format::{Contract, Fit}`. [`vectors/fit.json`](vectors/fit.json) holds contracts with their digests, stored components with their expected reports, and contracts a reader must refuse; every implementation must reproduce them.

The key words MUST, MUST NOT and MAY are used as in RFC 2119.

## 1. Contract

A JSON object:

| Member | Value |
|---|---|
| `format` | `cozy.weights/1` (a reader takes any minor of major 1) |
| `component` | the component it reads (`transformer`), a path segment |
| `variant` | the package's non-empty name for this configuration (`klein-9b`) |
| `config` | upstream config values the math depends on, as the variant sets them |
| `defaults` | keys of `config` whose absence from a checkpoint's config means the value in `config` |
| `open` | keys of `config` that may vary: the runtime regenerates the contract from a checkpoint's own config at Load, and an index does not match the contract |
| `encodings` | class name → the plain dtypes (safetensors names, cozytensors §5) and scheme names (§6) a tensor of that class may be stored as |
| `tensors` | entries |
| `blocks` | `{prefix, count, tensors}`: the entries repeated `count` times under `prefix.<i>.` |
| `assets` | run files the component must carry (`tokenizer.json`), paths |

Every member but `format`, `component` and `variant` is optional, and absent means empty. An **entry** is `[key, shape, class]` or `[key, shape, class, {used_by, keep}]`: `key` the tensor key, `shape` its logical shape, `class` a key of `encodings`. `used_by` (optional) lists the entrypoints that read it; absent, every entrypoint does. `keep` (optional) is the dtype the math reads it at.

**Expansion** gives every entry its full key in **canonical order**: `tensors` in order, then each block in order, each for `i` = 0, 1, …, `count − 1`, the block's entries in order with key `<prefix>.<i>.<key>`. A package lists entries in the order its forward first uses them.

A reader MUST refuse a contract with another member, another format, a `component` that is not a segment, an empty `variant`, an empty class name or class, an empty name in a class, a `defaults` or `open` key `config` lacks, a block with an empty `prefix`, a `count` of 0 or no entries, an asset that is not a path, or an expanded entry whose key is empty or repeated, whose class `encodings` lacks, or whose `used_by` names an empty entrypoint.

## 2. Canonical form and digest

The canonical bytes are the RFC 8785 JSON Canonicalization Scheme (JCS) serialization of the contract with every empty optional member omitted, and an entry's fourth element omitted when it is empty. A contract's name is `sha256:<hex>` of those bytes. Two contracts that expand to the same requirements but are written differently (a block written out, a member reordered) are different documents with different names; a package writes them the same way every time.

## 3. Report

A fit report is a JSON object:

| Member | Value |
|---|---|
| `format` | `cozy.fit/1` |
| `kind` | `base` or `adapter` |
| `component`, `variant` | the contract's |
| `contract` | the contract's name (§2) |
| `result` | `fits`, `partial` (fits, except for tensors only the entrypoints in `unavailable` read) or `unfit` |
| `unavailable` | for `partial`, those entrypoints, sorted by bytes |
| `checked` | base: expanded entries; adapter: adapted modules plus whole tensors |
| `unused` | base: stored tensors no entry names |
| `problems`, `warnings` | at most 64 each, in the order §4 and §5 meet them, `{key, reason, expected?, found?}` |
| `more_problems`, `more_warnings` | how many of each were not listed |

Members that are empty or 0 are omitted, except `checked`. A problem with a key only `used_by` entrypoints read makes those entrypoints unavailable; any other problem makes the result `unfit`. Warnings never change the result. A component-level `partial` report cannot authorize a package by itself. For each declared operation check every required binding. Reject that operation if any is absent, unfit or lists it under `unavailable`. Report no usable operations if the intersection is empty.

## 4. Base fit

1. **Config**, in byte order of key. A key the stored config holds MUST equal the contract's value: JSON equality, where two numbers are equal when both are integers of equal value, or else when their IEEE 754 binary64 values are equal (`2000` equals `2000.0`). Otherwise `config` with `expected` and `found`. A key it lacks is a problem `config_missing` with `expected`, unless `defaults` lists it. Keys the contract does not name are ignored.
2. **Tensors**, in canonical order. Absent: `missing`. Another logical shape: `shape` with both shapes. Stored as a dtype (plain) or scheme (encoded) its class does not list: `encoding`, `expected` the class, `found` the dtype or scheme. After matching an encoded scheme, validate its metadata against the codec rules, including logical dtype, parameters, part roles, part shapes and byte lengths. Refuse a malformed or unknown encoding with reason `codec` and `found` the scheme name. This step reads no payload and does not select a device kernel. With `keep`, stored other than plain `keep`: the warning `fidelity`.
3. **Assets**, in order: absent from the component's assets, `asset_missing`.

Stored tensors no entry names are counted in `unused` and are not problems: a package may read a subset.

## 5. Adapter fit

A LoRA component (cozytensors §4 canonical names) fits a contract when every module it adapts exists with matching dims, and every whole tensor it carries matches an entry. Its keys ending in `.lora_A.weight`, `.lora_B.weight`, `.alpha` or `.lora_magnitude_vector` (with a non-empty rest) are a module's factors; any other key is a whole tensor. Check modules and whole tensors separately in byte order of the module path or key. For a tie, check the module first. Every input must be accounted for even if a whole key equals a module path.

- **Whole tensor:** no entry of that key, `missing`; another shape, `shape`.
- **Module `m`:** no entry `m.weight`, `missing`; lacking `lora_A` or `lora_B`, `unpaired`. With `W [out, in, k…]` the entry's shape, `lora_A [r, in, k…]` and `lora_B [out, r', 1…]` of W's rank must match, or `shape` with `expected` W and `found` `[lora_B's out, lora_A's in, k…]`; both ranks must be positive or report `rank` with `expected` equal to the string `positive` and `found` equal to 0. Then `r' ≠ r` is `rank`, `expected` r and `found` r'. If present, `m.alpha` must be scalar (empty shape or only singleton dimensions). Otherwise report `shape`, `expected` an empty array and `found` its shape. A magnitude other than `[out]` is `shape` under key `m.lora_magnitude_vector`.

An adapter fit is `fits` or `unfit`; it checks neither config nor encodings.

## 6. Vectors

`vectors/fit.json` is `{format: "cozy.fit-vectors/1", contracts, cases, invalid}`. `contracts` maps a name to `{digest, contract}`: a reader must accept the contract, name it `digest`, and write back the same JSON value. Each case fits `component` (each tensor `[key, dtype, shape]`, or `[key, dtype, shape, {scheme, params, parts}]` when encoded, with each part represented as `[role, dtype, shape]` and its byte length implied by those fields; `config`; `assets`) against the named contract as `kind`, and must produce exactly `expected`. A reader must refuse every `invalid` contract.

## 7. Operation fit

For one concrete variant, use all declared operations and their required bindings after resolving conditional paths. Include required slots even if no checkpoint was supplied. A base binding names a slot and contract. An adapter binding names its own slot and the base slot and component it adapts. A binding can limit its use to named operations. Omitted or empty binding usage applies to every declared operation.

1. Reject an ambiguous declaration. Operation names must be nonempty and unique. Slot names must be nonempty. Each (slot, component) has one binding. All operation names referenced by bindings and tensor entries must be declared. Resolve open contracts at Load before evaluating. An adapter requires a base binding active for every operation that requires that adapter.
2. Resolve the named component in the header selected for that slot. Apply §4 or §5 using the selected base contract. Preserve reports per (slot, component), including an explicit absent result for a missing slot or component.
3. For each operation with at least one required binding, every such binding must be present and must permit the operation (§3). With no common operation the available set is empty. An operation needing no weights supplies no evidence for a checkpoint match.
4. Applying an adapter requires at least one target per required component. Each module and whole tensor must be read by that operation under the base contract's tensor-level `used_by`. Every tensor-bearing component supplied in the adapter slot must be bound to that operation. A mismatch rules out that operation even if the component reports individually say `fits`.

The result lists available operations in byte order. The existing component reports and contract digests remain unchanged. An available operation still needs the runtime's binding and device checks.

[Operation vectors](vectors/operation-fit.json) use the listed operations and base contracts, all required in slot `model`. Each optional `style` fixture selects an adapter slot targeting `model/net` for both operations. Each fixture slot maps component names to keys of plain F32 matrices of shape [2, 2]. Implementations must reproduce `available` exactly.
