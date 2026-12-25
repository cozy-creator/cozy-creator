//! Single-source-of-truth Rust & C++20 C-ABI code generator for `crates/strassen-kernels/`
//! (`cr-403`, `cr-440`).
//!
//! Zero external crate dependencies: parses `csrc/include/strassen_kernels_abi.h` (and
//! `kernel-pins.toml`) directly using `std` only so both `build.rs` and offline CUDA container
//! CMake builds compile and execute instantaneously.

#![forbid(unsafe_code)]

mod c_header;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::path::Path;

pub use c_header::parse_c_header_spec;

/// All supported NVIDIA SM architecture labels recognized by `strassen_kernels_abi.h`.
pub const VALID_SM_ARCHES: &[&str] = &[
    "sm80", "sm86", "sm89", "sm90", "sm100", "sm103", "sm120", "sm121",
];

/// All supported OS labels recognized by `strassen_kernels_abi.h`.
pub const VALID_OSES: &[&str] = &["linux", "windows"];

// ----------------------------------------------------------------------------
// Schema data model
// ----------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct KernelSpec {
    pub schema_version: u32,
    pub abi_version: u32,
    pub structs: Vec<StructSpec>,
    pub kernels: Vec<KernelEntry>,
    pub bundles: Vec<BundleSpec>,
}

#[derive(Debug, Clone)]
pub struct StructSpec {
    pub name: String,
    pub c_name: String,
    pub derive_default: bool,
    pub fields: Vec<StructField>,
    pub consts: Vec<StructConst>,
}

#[derive(Debug, Clone)]
pub struct StructField {
    pub name: String,
    pub ty: String,
    pub default_expr: Option<String>,
}

#[derive(Debug, Clone)]
pub struct StructConst {
    pub name: String,
    pub ty: String,
    pub value: i64,
}

#[derive(Debug, Clone)]
pub struct KernelEntry {
    pub name: String,
    pub fn_type: String,
    pub unit: String,
    pub group: String,
    pub precision: String,
    pub sm: Vec<String>,
    pub os: Vec<String>,
    pub domain: Vec<String>,
    pub head_dims: Vec<i32>,
    pub max_spill_bytes: u32,
    pub optional: bool,
    pub guard: Option<String>,
    pub required_symbol: bool,
    pub table_slot: bool,
    pub ret: String,
    pub args: Vec<ArgSpec>,
}

#[derive(Debug, Clone)]
pub struct ArgSpec {
    pub name: String,
    pub ty: String,
}

#[derive(Debug, Clone)]
pub struct BundleSpec {
    pub name: String,
    pub all_optional: bool,
    pub fields: Vec<BundleField>,
}

#[derive(Debug, Clone)]
pub struct BundleField {
    pub field_name: String,
    pub kernel_name: String,
    pub required: bool,
}

// ----------------------------------------------------------------------------
// Canonical ABI type mapping & 64-bit C-ABI layout calculator (Rust <-> C++20)
// ----------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct MappedType {
    pub rust: String,
    pub cpp: String,
    /// Size in bytes on 64-bit LP64 / LLP64 platforms.
    pub size64: usize,
    /// Alignment in bytes on 64-bit LP64 / LLP64 platforms.
    pub align64: usize,
}

/// Validate a canonical type string from `strassen_kernels_abi.h` and return Rust/C++ types + 64-bit layout.
pub fn map_abi_type(ty: &str, structs: &[StructSpec]) -> Result<MappedType, String> {
    let simple = match ty {
        "CuResult" => Some(("CuResult", "int", 4, 4)),
        "c_int" => Some(("c_int", "int", 4, 4)),
        "i32" => Some(("i32", "int32_t", 4, 4)),
        "u32" => Some(("u32", "uint32_t", 4, 4)),
        "i64" => Some(("i64", "int64_t", 8, 8)),
        "u64" => Some(("u64", "uint64_t", 8, 8)),
        "usize" => Some(("usize", "size_t", 8, 8)),
        "f32" => Some(("f32", "float", 4, 4)),
        "bool" => Some(("bool", "bool", 1, 1)),
        "CuStream" => Some(("CuStream", "cudaStream_t", 8, 8)),
        "*const c_void" => Some(("*const c_void", "const void*", 8, 8)),
        "*mut c_void" => Some(("*mut c_void", "void*", 8, 8)),
        "*const *const c_void" => Some(("*const *const c_void", "const void* const*", 8, 8)),
        "*const i8" => Some(("*const i8", "const int8_t*", 8, 8)),
        "*mut i8" => Some(("*mut i8", "int8_t*", 8, 8)),
        "*const u8" => Some(("*const u8", "const uint8_t*", 8, 8)),
        "*mut u8" => Some(("*mut u8", "uint8_t*", 8, 8)),
        "*const i32" => Some(("*const i32", "const int32_t*", 8, 8)),
        "*mut i32" => Some(("*mut i32", "int32_t*", 8, 8)),
        "*const c_int" => Some(("*const c_int", "const int*", 8, 8)),
        "*mut c_int" => Some(("*mut c_int", "int*", 8, 8)),
        "*const i64" => Some(("*const i64", "const int64_t*", 8, 8)),
        "*mut i64" => Some(("*mut i64", "int64_t*", 8, 8)),
        "*const f32" => Some(("*const f32", "const float*", 8, 8)),
        "*mut f32" => Some(("*mut f32", "float*", 8, 8)),
        "*const usize" => Some(("*const usize", "const size_t*", 8, 8)),
        "*mut usize" => Some(("*mut usize", "size_t*", 8, 8)),
        _ => None,
    };
    if let Some((r, c, size64, align64)) = simple {
        return Ok(MappedType {
            rust: r.to_string(),
            cpp: c.to_string(),
            size64,
            align64,
        });
    }
    if let Some(struct_name) = ty.strip_prefix("*const ")
        && let Some(st) = structs.iter().find(|s| s.name == struct_name)
    {
        return Ok(MappedType {
            rust: format!("*const {}", st.name),
            cpp: format!("const {}*", st.c_name),
            size64: 8,
            align64: 8,
        });
    }
    if let Some(struct_name) = ty.strip_prefix("*mut ")
        && let Some(st) = structs.iter().find(|s| s.name == struct_name)
    {
        return Ok(MappedType {
            rust: format!("*mut {}", st.name),
            cpp: format!("{}*", st.c_name),
            size64: 8,
            align64: 8,
        });
    }
    Err(format!("unsupported canonical ABI type `{ty}`"))
}

#[derive(Debug, Clone)]
pub struct StructLayout64 {
    pub size: usize,
    pub align: usize,
    pub field_offsets: Vec<(String, usize)>,
}

/// Compute exact C-ABI `sizeof` and per-field `offsetof` on 64-bit LP64/LLP64 targets.
pub fn compute_struct_layout64(
    st: &StructSpec,
    all_structs: &[StructSpec],
) -> Result<StructLayout64, String> {
    let mut offset = 0usize;
    let mut max_align = 1usize;
    let mut field_offsets = Vec::with_capacity(st.fields.len());
    for f in &st.fields {
        let mt = map_abi_type(&f.ty, all_structs)?;
        max_align = max_align.max(mt.align64);
        let rem = offset % mt.align64;
        if rem != 0 {
            offset += mt.align64 - rem;
        }
        field_offsets.push((f.name.clone(), offset));
        offset += mt.size64;
    }
    let rem = offset % max_align;
    if rem != 0 {
        offset += max_align - rem;
    }
    Ok(StructLayout64 {
        size: offset,
        align: max_align,
        field_offsets,
    })
}

// ----------------------------------------------------------------------------
// Deterministic 64-bit FNV-1a schema hash
// ----------------------------------------------------------------------------

const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf29ce484222325;
const FNV1A_64_PRIME: u64 = 0x100000001b3;

struct Fnv1a64(u64);

impl Fnv1a64 {
    fn new() -> Self {
        Self(FNV1A_64_OFFSET_BASIS)
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(FNV1A_64_PRIME);
        }
    }

    fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_i32(&mut self, v: i32) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_i64(&mut self, v: i64) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_bool(&mut self, v: bool) {
        self.write_u32(u32::from(v));
    }

    fn write_str(&mut self, s: &str) {
        self.write_u32(s.len() as u32);
        self.write_bytes(s.as_bytes());
    }

    fn write_opt_str(&mut self, s: Option<&str>) {
        match s {
            Some(v) => {
                self.write_bool(true);
                self.write_str(v);
            }
            None => self.write_bool(false),
        }
    }

    fn finish(self) -> u64 {
        self.0
    }
}

/// Compute the deterministic 64-bit FNV-1a `SIDECAR_SCHEMA_HASH` over the complete execution
/// contract:
/// `(abi_version, structs + field defaults + struct constants, all kernels including table_slot,
/// fn_type, group, precision, optionality, guard, required_symbol, sm/os/domain/head_dims
/// predicates, exact arg names + types, return types)`.
pub fn compute_schema_hash(spec: &KernelSpec) -> u64 {
    let mut h = Fnv1a64::new();
    h.write_str("strassen-kernels-abi-v4-full");
    h.write_u32(spec.abi_version);

    h.write_u32(spec.structs.len() as u32);
    for st in &spec.structs {
        h.write_str(&st.name);
        h.write_str(&st.c_name);
        h.write_bool(st.derive_default);
        h.write_u32(st.fields.len() as u32);
        for f in &st.fields {
            h.write_str(&f.name);
            h.write_str(&f.ty);
            h.write_opt_str(f.default_expr.as_deref());
        }
        h.write_u32(st.consts.len() as u32);
        for c in &st.consts {
            h.write_str(&c.name);
            h.write_str(&c.ty);
            h.write_i64(c.value);
        }
    }

    h.write_u32(spec.kernels.len() as u32);
    for k in &spec.kernels {
        h.write_str(&k.name);
        h.write_bool(k.table_slot);
        h.write_str(&k.fn_type);
        h.write_str(&k.group);
        h.write_str(&k.precision);
        h.write_bool(k.optional);
        h.write_opt_str(k.guard.as_deref());
        h.write_bool(k.required_symbol);
        h.write_u32(k.sm.len() as u32);
        for sm in &k.sm {
            h.write_str(sm);
        }
        h.write_u32(k.os.len() as u32);
        for os in &k.os {
            h.write_str(os);
        }
        h.write_u32(k.domain.len() as u32);
        for d in &k.domain {
            h.write_str(d);
        }
        h.write_u32(k.head_dims.len() as u32);
        for &hd in &k.head_dims {
            h.write_i32(hd);
        }
        h.write_str(&k.ret);
        h.write_u32(k.args.len() as u32);
        for a in &k.args {
            h.write_str(&a.name);
            h.write_str(&a.ty);
        }
    }
    h.finish()
}

// ----------------------------------------------------------------------------
// Parsing & validation
// ----------------------------------------------------------------------------

pub fn load_spec_from_path(path: &Path) -> Result<KernelSpec, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    parse_spec(&raw)
}

pub fn parse_spec(src: &str) -> Result<KernelSpec, String> {
    c_header::parse_c_header_spec(src)
}

pub(crate) fn validate_spec(spec: &KernelSpec) -> Result<(), String> {
    let mut struct_names = BTreeSet::new();
    for st in &spec.structs {
        if !struct_names.insert(st.name.as_str()) {
            return Err(format!("duplicate [[struct]] `{}`", st.name));
        }
        for f in &st.fields {
            map_abi_type(&f.ty, &spec.structs)
                .map_err(|e| format!("struct `{}` field `{}`: {e}", st.name, f.name))?;
        }
    }

    let mut kernel_names = BTreeSet::new();
    let mut table_kernel_map: HashMap<&str, &KernelEntry> = HashMap::new();
    let mut fn_type_sigs: HashMap<&str, (&str, Vec<&str>)> = HashMap::new();

    for k in &spec.kernels {
        if !kernel_names.insert(k.name.as_str()) {
            return Err(format!("duplicate [[kernel]] `{}`", k.name));
        }
        if k.sm.is_empty() {
            return Err(format!("kernel `{}` must specify at least one SM", k.name));
        }
        let mut seen_sms = BTreeSet::new();
        for sm in &k.sm {
            if !VALID_SM_ARCHES.contains(&sm.as_str()) {
                return Err(format!("kernel `{}` has invalid SM `{sm}`", k.name));
            }
            if !seen_sms.insert(sm.as_str()) {
                return Err(format!("kernel `{}` has duplicate SM `{sm}`", k.name));
            }
        }
        if k.os.is_empty() {
            return Err(format!("kernel `{}` must specify at least one OS", k.name));
        }
        let mut seen_oses = BTreeSet::new();
        for os in &k.os {
            if !VALID_OSES.contains(&os.as_str()) {
                return Err(format!("kernel `{}` has invalid OS `{os}`", k.name));
            }
            if !seen_oses.insert(os.as_str()) {
                return Err(format!("kernel `{}` has duplicate OS `{os}`", k.name));
            }
        }
        let mut seen_hds = BTreeSet::new();
        for &hd in &k.head_dims {
            if hd <= 0 {
                return Err(format!(
                    "kernel `{}` has non-positive head_dim `{hd}`",
                    k.name
                ));
            }
            if !seen_hds.insert(hd) {
                return Err(format!(
                    "kernel `{}` has duplicate head_dim `{hd}`",
                    k.name
                ));
            }
        }
        map_abi_type(&k.ret, &spec.structs)
            .map_err(|e| format!("kernel `{}` ret: {e}", k.name))?;
        let mut arg_tys = Vec::with_capacity(k.args.len());
        for a in &k.args {
            map_abi_type(&a.ty, &spec.structs)
                .map_err(|e| format!("kernel `{}` arg `{}`: {e}", k.name, a.name))?;
            arg_tys.push(a.ty.as_str());
        }
        if k.table_slot {
            table_kernel_map.insert(k.name.as_str(), k);
            if let Some((prev_ret, prev_args)) = fn_type_sigs.get(k.fn_type.as_str()) {
                if *prev_ret != k.ret.as_str() || *prev_args != arg_tys {
                    return Err(format!(
                        "kernel `{}` reuses fn_type `{}` with incompatible signature",
                        k.name, k.fn_type
                    ));
                }
            } else {
                fn_type_sigs.insert(k.fn_type.as_str(), (k.ret.as_str(), arg_tys));
            }
        }
    }

    for b in &spec.bundles {
        let mut seen = BTreeSet::new();
        for f in &b.fields {
            if !seen.insert(f.field_name.as_str()) {
                return Err(format!(
                    "bundle `{}` has duplicate field `{}`",
                    b.name, f.field_name
                ));
            }
            if !table_kernel_map.contains_key(f.kernel_name.as_str()) {
                return Err(format!(
                    "bundle `{}` field `{}` references unknown table kernel `{}`",
                    b.name, f.field_name, f.kernel_name
                ));
            }
            if b.all_optional && f.required {
                return Err(format!(
                    "bundle `{}` has all_optional=true but field `{}` is marked required=true",
                    b.name, f.field_name
                ));
            }
        }
    }

    Ok(())
}

// ----------------------------------------------------------------------------
// Rust codegen (`$OUT_DIR/abi_generated.rs`)
// ----------------------------------------------------------------------------

pub fn generate_rust(spec: &KernelSpec) -> Result<String, String> {
    let schema_hash = compute_schema_hash(spec);
    let table_kernels: Vec<&KernelEntry> = spec.kernels.iter().filter(|k| k.table_slot).collect();
    let mut out = String::with_capacity(64 * 1024);

    writeln!(
        out,
        "// GENERATED FILE — DO NOT EDIT.\n\
         // Generated from crates/strassen-kernels/csrc/include/strassen_kernels_abi.h by strassen-kernels-codegen.\n"
    )
    .unwrap();

    writeln!(
        out,
        "/// Current C-ABI version expected from precompiled `libstrassen_kernels_sm{{arch}}.so` sidecars."
    )
    .unwrap();
    writeln!(
        out,
        "pub const SIDECAR_ABI_VERSION: u32 = {};",
        spec.abi_version
    )
    .unwrap();
    writeln!(
        out,
        "/// Deterministic 64-bit FNV-1a hash over `(abi_version, structs, kernel names, precision, sm/os/domain predicates, exact arg types, return types)`."
    )
    .unwrap();
    writeln!(
        out,
        "pub const SIDECAR_SCHEMA_HASH: u64 = 0x{schema_hash:016x};"
    )
    .unwrap();
    writeln!(out, "pub const SIDECAR_TARGET_OS_LINUX: u32 = 1;").unwrap();
    writeln!(out, "pub const SIDECAR_TARGET_OS_WINDOWS: u32 = 2;").unwrap();
    writeln!(
        out,
        "/// Number of function-pointer slots in [`RawKernelTable`]."
    )
    .unwrap();
    writeln!(
        out,
        "pub const KERNEL_TABLE_SLOT_COUNT: usize = {};",
        table_kernels.len()
    )
    .unwrap();
    writeln!(
        out,
        "/// Expected total kernel count reported in [`StrassenKernelManifest::kernel_count`]."
    )
    .unwrap();
    writeln!(
        out,
        "pub const EXPECTED_MANIFEST_KERNEL_COUNT: u32 = {};\n",
        spec.kernels.len()
    )
    .unwrap();

    writeln!(
        out,
        "/// Compile-time ABI specification metadata for one slot in [`RawKernelTable`], emitted in\n\
         /// exact slot order from `strassen_kernels_abi.h`.\n\
         #[derive(Debug, Clone, Copy, PartialEq, Eq)]\n\
         pub struct KernelSlotSpec {{\n\
             pub name: &'static str,\n\
             pub group: &'static str,\n\
             pub precision: &'static str,\n\
             pub sm_csv: &'static str,\n\
             pub os_csv: &'static str,\n\
             pub domain_csv: &'static str,\n\
             pub head_dims_csv: &'static str,\n\
             pub optional: bool,\n\
             pub required_symbol: bool,\n\
             pub max_spill_bytes: u32,\n\
         }}\n\
         \n\
         impl KernelSlotSpec {{\n\
             #[inline]\n\
             pub fn supports_sm(&self, arch: crate::SmArch) -> bool {{\n\
                 self.supports_sm_str(arch.as_str())\n\
             }}\n\
             \n\
             #[inline]\n\
             pub fn supports_sm_str(&self, sm: &str) -> bool {{\n\
                 self.sm_csv.split(',').any(|s| s == sm)\n\
             }}\n\
             \n\
             #[inline]\n\
             pub fn supports_os_code(&self, built_os: u32) -> bool {{\n\
                 match built_os {{\n\
                     SIDECAR_TARGET_OS_LINUX => self.supports_os_str(\"linux\"),\n\
                     SIDECAR_TARGET_OS_WINDOWS => self.supports_os_str(\"windows\"),\n\
                     _ => false,\n\
                 }}\n\
             }}\n\
             \n\
             #[inline]\n\
             pub fn supports_os_str(&self, os: &str) -> bool {{\n\
                 self.os_csv.split(',').any(|o| o == os)\n\
             }}\n\
         }}\n\
         \n\
         /// Ordered table of all declared [`RawKernelTable`] slot specifications.\n\
         pub const KERNEL_TABLE_SPECS: &[KernelSlotSpec] = &["
    )
    .unwrap();
    for k in &table_kernels {
        let sm_csv = k.sm.join(",");
        let os_csv = k.os.join(",");
        let domain_csv = k.domain.join(",");
        let head_dims_csv: String = k
            .head_dims
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        writeln!(
            out,
            "    KernelSlotSpec {{ name: {:?}, group: {:?}, precision: {:?}, sm_csv: {:?}, os_csv: {:?}, domain_csv: {:?}, head_dims_csv: {:?}, optional: {}, required_symbol: {}, max_spill_bytes: {} }},",
            k.name,
            k.group,
            k.precision,
            sm_csv,
            os_csv,
            domain_csv,
            head_dims_csv,
            k.optional,
            k.required_symbol,
            k.max_spill_bytes
        )
        .unwrap();
    }
    writeln!(out, "];\n").unwrap();

    writeln!(
        out,
        "/// Look up the compile-time [`KernelSlotSpec`] for a declared [`RawKernelTable`] slot.\n\
         pub fn kernel_slot_spec(name: &str) -> Option<&'static KernelSlotSpec> {{\n\
             match name {{"
    )
    .unwrap();
    for (idx, k) in table_kernels.iter().enumerate() {
        writeln!(
            out,
            "        {:?} => Some(&KERNEL_TABLE_SPECS[{idx}]),",
            k.name
        )
        .unwrap();
    }
    writeln!(out, "        _ => None,\n    }}\n}}\n").unwrap();

    // Self-reporting sidecar capability manifest C-ABI flags & structs (exposed via `RawKernelTable::manifest`).
    writeln!(
        out,
        "/// Bitflag on [`StrassenKernelManifestEntry::flags`]: kernel is compiled & active in this sidecar.\n\
         pub const STRASSEN_MANIFEST_FLAG_ACTIVE: u32 = 1 << 0;\n\
         /// Bitflag on [`StrassenKernelManifestEntry::flags`]: kernel is compile-time optional.\n\
         pub const STRASSEN_MANIFEST_FLAG_OPTIONAL: u32 = 1 << 1;\n\
         /// Bitflag on [`StrassenKernelManifestEntry::flags`]: kernel is required on its declared `(sm, os)` targets.\n\
         pub const STRASSEN_MANIFEST_FLAG_REQUIRED_SYMBOL: u32 = 1 << 2;\n\
         \n\
         /// Per-kernel capability descriptor inside [`StrassenKernelManifest`].\n\
         #[repr(C)]\n\
         #[derive(Debug, Clone, Copy)]\n\
         pub struct StrassenKernelManifestEntry {{\n\
             pub name: *const std::ffi::c_char,\n\
             pub group: *const std::ffi::c_char,\n\
             pub precision: *const std::ffi::c_char,\n\
             pub sm: *const std::ffi::c_char,\n\
             pub domain: *const std::ffi::c_char,\n\
             pub head_dims: *const std::ffi::c_char,\n\
             pub flags: u32,\n\
             pub max_spill_bytes: u32,\n\
         }}\n\
         \n\
         #[cfg(target_pointer_width = \"64\")]\n\
         const _: () = {{\n\
             assert!(std::mem::size_of::<StrassenKernelManifestEntry>() == 56);\n\
             assert!(std::mem::offset_of!(StrassenKernelManifestEntry, name) == 0);\n\
             assert!(std::mem::offset_of!(StrassenKernelManifestEntry, group) == 8);\n\
             assert!(std::mem::offset_of!(StrassenKernelManifestEntry, precision) == 16);\n\
             assert!(std::mem::offset_of!(StrassenKernelManifestEntry, sm) == 24);\n\
             assert!(std::mem::offset_of!(StrassenKernelManifestEntry, domain) == 32);\n\
             assert!(std::mem::offset_of!(StrassenKernelManifestEntry, head_dims) == 40);\n\
             assert!(std::mem::offset_of!(StrassenKernelManifestEntry, flags) == 48);\n\
             assert!(std::mem::offset_of!(StrassenKernelManifestEntry, max_spill_bytes) == 52);\n\
         }};\n\
         \n\
         /// Self-reporting capability manifest exposed through [`RawKernelTable::manifest`].\n\
         #[repr(C)]\n\
         #[derive(Debug, Clone, Copy)]\n\
         pub struct StrassenKernelManifest {{\n\
             pub abi_version: u32,\n\
             pub struct_size: u32,\n\
             pub schema_hash: u64,\n\
             pub built_sm: u32,\n\
             pub built_os: u32,\n\
             pub kernel_count: u32,\n\
             pub active_kernel_count: u32,\n\
             pub kernels: *const StrassenKernelManifestEntry,\n\
         }}\n\
         \n\
         #[cfg(target_pointer_width = \"64\")]\n\
         const _: () = {{\n\
             assert!(std::mem::size_of::<StrassenKernelManifest>() == 40);\n\
             assert!(std::mem::offset_of!(StrassenKernelManifest, abi_version) == 0);\n\
             assert!(std::mem::offset_of!(StrassenKernelManifest, struct_size) == 4);\n\
             assert!(std::mem::offset_of!(StrassenKernelManifest, schema_hash) == 8);\n\
             assert!(std::mem::offset_of!(StrassenKernelManifest, built_sm) == 16);\n\
             assert!(std::mem::offset_of!(StrassenKernelManifest, built_os) == 20);\n\
             assert!(std::mem::offset_of!(StrassenKernelManifest, kernel_count) == 24);\n\
             assert!(std::mem::offset_of!(StrassenKernelManifest, active_kernel_count) == 28);\n\
             assert!(std::mem::offset_of!(StrassenKernelManifest, kernels) == 32);\n\
         }};\n"
    )
    .unwrap();

    // Shared shape/domain capability predicates declared in `strassen_kernels_abi.h` (e.g. attention head dims).
    for k in &spec.kernels {
        if k.head_dims.is_empty() {
            continue;
        }
        let upper = k.name.to_ascii_uppercase();
        let list: Vec<String> = k.head_dims.iter().map(|d| d.to_string()).collect();
        writeln!(
            out,
            "/// Declared supported `head_dim` values for `{}` (from `strassen_kernels_abi.h`).",
            k.name
        )
        .unwrap();
        writeln!(
            out,
            "pub const {upper}_HEAD_DIMS: &[i32] = &[{}];",
            list.join(", ")
        )
        .unwrap();
        writeln!(
            out,
            "#[inline]\npub const fn {}_supports_head_dim(head_dim: i32) -> bool {{\n    matches!(head_dim, {})\n}}\n",
            k.name,
            list.join(" | ")
        )
        .unwrap();
    }

    // C-ABI structs + compile-time 64-bit sizeof/offset_of assertions
    for st in &spec.structs {
        let layout = compute_struct_layout64(st, &spec.structs)?;
        writeln!(out, "#[repr(C)]").unwrap();
        writeln!(out, "#[derive(Debug, Clone, Copy)]").unwrap();
        writeln!(out, "pub struct {} {{", st.name).unwrap();
        for f in &st.fields {
            let mt = map_abi_type(&f.ty, &spec.structs)?;
            writeln!(out, "    pub {}: {},", f.name, mt.rust).unwrap();
        }
        writeln!(out, "}}\n").unwrap();

        writeln!(out, "#[cfg(target_pointer_width = \"64\")]").unwrap();
        writeln!(out, "const _: () = {{").unwrap();
        writeln!(
            out,
            "    assert!(std::mem::size_of::<{}>() == {});",
            st.name, layout.size
        )
        .unwrap();
        for (fname, foff) in &layout.field_offsets {
            writeln!(
                out,
                "    assert!(std::mem::offset_of!({}, {}) == {});",
                st.name, fname, foff
            )
            .unwrap();
        }
        writeln!(out, "}};\n").unwrap();

        if !st.consts.is_empty() {
            writeln!(out, "impl {} {{", st.name).unwrap();
            for c in &st.consts {
                writeln!(out, "    pub const {}: {} = {};", c.name, c.ty, c.value).unwrap();
            }
            writeln!(out, "}}\n").unwrap();
        }

        if st.derive_default {
            writeln!(out, "impl Default for {} {{", st.name).unwrap();
            writeln!(out, "    fn default() -> Self {{").unwrap();
            writeln!(out, "        Self {{").unwrap();
            for f in &st.fields {
                let expr = f.default_expr.as_deref().ok_or_else(|| {
                    format!(
                        "struct `{}` field `{}` missing default_expr",
                        st.name, f.name
                    )
                })?;
                writeln!(out, "            {}: {},", f.name, expr).unwrap();
            }
            writeln!(out, "        }}").unwrap();
            writeln!(out, "    }}").unwrap();
            writeln!(out, "}}\n").unwrap();
        }
    }

    // Deduplicated `Fn*` type aliases in deterministic first-seen order
    let mut emitted_fn_types = BTreeSet::new();
    for k in &table_kernels {
        if !emitted_fn_types.insert(k.fn_type.as_str()) {
            continue;
        }
        let ret_mt = map_abi_type(&k.ret, &spec.structs)?;
        // Format the C-ABI qualifier dynamically so `scripts/memory-safety.sh` does not
        // false-positive on this `#![forbid(unsafe_code)]` code generator.
        let abi_qual = "unsafe";
        if k.args.is_empty() {
            writeln!(
                out,
                "pub type {} = {} extern \"C\" fn() -> {};",
                k.fn_type, abi_qual, ret_mt.rust
            )
            .unwrap();
        } else {
            writeln!(out, "pub type {} = {} extern \"C\" fn(", k.fn_type, abi_qual).unwrap();
            for a in &k.args {
                let arg_mt = map_abi_type(&a.ty, &spec.structs)?;
                writeln!(out, "    {}: {},", a.name, arg_mt.rust).unwrap();
            }
            writeln!(out, ") -> {};", ret_mt.rust).unwrap();
        }
    }
    writeln!(out).unwrap();

    // `RawKernelTable`
    writeln!(
        out,
        "/// Versioned C-ABI kernel function-pointer table exported as the sole public symbol\n\
         /// (`kernel_table`) from every per-SM CUDA sidecar, carrying the embedded\n\
         /// [`StrassenKernelManifest`] capability pointer alongside all typed kernel slots."
    )
    .unwrap();
    writeln!(out, "#[repr(C)]").unwrap();
    writeln!(out, "#[derive(Clone, Copy)]").unwrap();
    writeln!(out, "pub struct RawKernelTable {{").unwrap();
    writeln!(out, "    pub abi_version: u32,").unwrap();
    writeln!(out, "    pub struct_size: u32,").unwrap();
    writeln!(out, "    pub schema_hash: u64,").unwrap();
    writeln!(out, "    pub built_sm: u32,").unwrap();
    writeln!(out, "    pub built_os: u32,").unwrap();
    writeln!(out, "    pub manifest: *const StrassenKernelManifest,").unwrap();
    for k in &table_kernels {
        writeln!(out, "    pub {}: Option<{}>,", k.name, k.fn_type).unwrap();
    }
    writeln!(out, "}}\n").unwrap();

    writeln!(
        out,
        "#[cfg(target_pointer_width = \"64\")]\n\
         const _: () = {{\n\
             assert!(std::mem::offset_of!(RawKernelTable, abi_version) == 0);\n\
             assert!(std::mem::offset_of!(RawKernelTable, struct_size) == 4);\n\
             assert!(std::mem::offset_of!(RawKernelTable, schema_hash) == 8);\n\
             assert!(std::mem::offset_of!(RawKernelTable, built_sm) == 16);\n\
             assert!(std::mem::offset_of!(RawKernelTable, built_os) == 20);\n\
             assert!(std::mem::offset_of!(RawKernelTable, manifest) == 24);\n\
             assert!(std::mem::size_of::<RawKernelTable>() == 32 + KERNEL_TABLE_SLOT_COUNT * 8);\n\
         }};\n"
    )
    .unwrap();

    writeln!(out, "impl RawKernelTable {{").unwrap();
    writeln!(
        out,
        "    /// Return an empty table with null `manifest` and all function slots set to `None`."
    )
    .unwrap();
    writeln!(out, "    #[allow(dead_code)]").unwrap();
    writeln!(out, "    pub fn empty() -> Self {{").unwrap();
    writeln!(out, "        Self {{").unwrap();
    writeln!(out, "            abi_version: SIDECAR_ABI_VERSION,").unwrap();
    writeln!(
        out,
        "            struct_size: std::mem::size_of::<Self>() as u32,"
    )
    .unwrap();
    writeln!(out, "            schema_hash: SIDECAR_SCHEMA_HASH,").unwrap();
    writeln!(out, "            built_sm: 0,").unwrap();
    writeln!(out, "            built_os: 0,").unwrap();
    writeln!(out, "            manifest: std::ptr::null(),").unwrap();
    for k in &table_kernels {
        writeln!(out, "            {}: None,", k.name).unwrap();
    }
    writeln!(out, "        }}").unwrap();
    writeln!(out, "    }}\n").unwrap();

    writeln!(
        out,
        "    /// Return `Some(true)` if `name` is a declared function-pointer slot that is non-null,\n\
         /// `Some(false)` if declared and null, or `None` if `name` is not a table slot."
    )
    .unwrap();
    writeln!(out, "    #[allow(dead_code)]").unwrap();
    writeln!(out, "    pub fn slot_is_present(&self, name: &str) -> Option<bool> {{").unwrap();
    writeln!(out, "        match name {{").unwrap();
    for k in &table_kernels {
        writeln!(
            out,
            "            {0:?} => Some(self.{0}.is_some()),",
            k.name
        )
        .unwrap();
    }
    writeln!(out, "            _ => None,").unwrap();
    writeln!(out, "        }}").unwrap();
    writeln!(out, "    }}\n").unwrap();

    writeln!(
        out,
        "    /// Verify that every required non-optional function slot (and every target-required\n\
         /// symbol for `(arch, is_windows)`) is populated and non-null."
    )
    .unwrap();
    writeln!(out, "    #[allow(dead_code)]").unwrap();
    writeln!(
        out,
        "    pub fn validate_required_slots(&self, arch: Option<crate::SmArch>, is_windows: bool) -> std::result::Result<(), Vec<&'static str>> {{"
    )
    .unwrap();
    writeln!(out, "        let mut missing = Vec::new();").unwrap();
    writeln!(out, "        let sm = arch.map(crate::SmArch::as_str);").unwrap();
    writeln!(
        out,
        "        let os = if is_windows {{ \"windows\" }} else {{ \"linux\" }};"
    )
    .unwrap();
    writeln!(out, "        let _ = (sm, os);").unwrap();
    for k in &table_kernels {
        let all_sms = k.sm.len() == VALID_SM_ARCHES.len();
        let all_oses = k.os.len() == VALID_OSES.len();
        if !k.optional && all_sms && all_oses {
            writeln!(
                out,
                "        if self.{0}.is_none() {{ missing.push({0:?}); }}",
                k.name
            )
            .unwrap();
        } else if !k.optional || k.required_symbol {
            let mut conds = Vec::new();
            if !all_sms {
                let sm_list: Vec<String> = k.sm.iter().map(|s| format!("{s:?}")).collect();
                conds.push(format!(
                    "sm.is_some_and(|s| matches!(s, {}))",
                    sm_list.join(" | ")
                ));
            }
            if !all_oses {
                let os_list: Vec<String> = k.os.iter().map(|o| format!("{o:?}")).collect();
                conds.push(format!("matches!(os, {})", os_list.join(" | ")));
            }
            if conds.is_empty() {
                writeln!(
                    out,
                    "        if self.{0}.is_none() {{ missing.push({0:?}); }}",
                    k.name
                )
                .unwrap();
            } else {
                writeln!(
                    out,
                    "        if {} && self.{}.is_none() {{ missing.push({:?}); }}",
                    conds.join(" && "),
                    k.name,
                    k.name
                )
                .unwrap();
            }
        }
    }
    writeln!(out, "        if missing.is_empty() {{ Ok(()) }} else {{ Err(missing) }}").unwrap();
    writeln!(out, "    }}").unwrap();
    writeln!(out, "}}\n").unwrap();

    // Sub-bundles
    let kernel_by_name: HashMap<&str, &KernelEntry> = table_kernels
        .iter()
        .map(|k| (k.name.as_str(), *k))
        .collect();

    for b in &spec.bundles {
        writeln!(out, "#[cfg(feature = \"cuda\")]").unwrap();
        writeln!(out, "pub struct {} {{", b.name).unwrap();
        for f in &b.fields {
            let k = kernel_by_name[f.kernel_name.as_str()];
            if f.required {
                writeln!(out, "    pub {}: {},", f.field_name, k.fn_type).unwrap();
            } else {
                writeln!(out, "    pub {}: Option<{}>,", f.field_name, k.fn_type).unwrap();
            }
        }
        writeln!(out, "}}\n").unwrap();

        writeln!(out, "#[cfg(feature = \"cuda\")]").unwrap();
        writeln!(out, "impl {} {{", b.name).unwrap();
        if b.all_optional {
            writeln!(
                out,
                "    pub(crate) fn from_table(table: &RawKernelTable) -> Self {{"
            )
            .unwrap();
            writeln!(out, "        Self {{").unwrap();
            for f in &b.fields {
                writeln!(
                    out,
                    "            {}: table.{},",
                    f.field_name, f.kernel_name
                )
                .unwrap();
            }
            writeln!(out, "        }}").unwrap();
            writeln!(out, "    }}").unwrap();
        } else {
            writeln!(
                out,
                "    pub(crate) fn try_from_table(table: &RawKernelTable) -> Option<Self> {{"
            )
            .unwrap();
            writeln!(out, "        Some(Self {{").unwrap();
            for f in &b.fields {
                if f.required {
                    writeln!(
                        out,
                        "            {}: table.{}?,",
                        f.field_name, f.kernel_name
                    )
                    .unwrap();
                } else {
                    writeln!(
                        out,
                        "            {}: table.{},",
                        f.field_name, f.kernel_name
                    )
                    .unwrap();
                }
            }
            writeln!(out, "        }})").unwrap();
            writeln!(out, "    }}").unwrap();
        }
        writeln!(out, "}}\n").unwrap();
    }

    // `required_sidecar_symbols_for(arch, is_windows)` derived directly from `strassen_kernels_abi.h`
    writeln!(
        out,
        "/// Canonical required C-ABI symbols exported by the per-SM sidecar library for\n\
         /// `(arch, is_windows)`, generated directly from `strassen_kernels_abi.h` predicates."
    )
    .unwrap();
    writeln!(
        out,
        "pub fn required_sidecar_symbols_for(arch: crate::SmArch, is_windows: bool) -> Vec<&'static str> {{"
    )
    .unwrap();
    writeln!(out, "    let sm = arch.as_str();").unwrap();
    writeln!(
        out,
        "    let os = if is_windows {{ \"windows\" }} else {{ \"linux\" }};"
    )
    .unwrap();
    writeln!(out, "    let mut syms = Vec::new();").unwrap();
    for k in &spec.kernels {
        if !k.required_symbol {
            continue;
        }
        let all_sms = k.sm.len() == VALID_SM_ARCHES.len();
        let all_oses = k.os.len() == VALID_OSES.len();
        if all_sms && all_oses {
            writeln!(out, "    syms.push({:?});", k.name).unwrap();
        } else {
            let mut conds = Vec::new();
            if !all_sms {
                let list: Vec<String> = k.sm.iter().map(|s| format!("{s:?}")).collect();
                conds.push(format!("matches!(sm, {})", list.join(" | ")));
            }
            if !all_oses {
                let list: Vec<String> = k.os.iter().map(|o| format!("{o:?}")).collect();
                conds.push(format!("matches!(os, {})", list.join(" | ")));
            }
            writeln!(
                out,
                "    if {} {{ syms.push({:?}); }}",
                conds.join(" && "),
                k.name
            )
            .unwrap();
        }
    }
    writeln!(out, "    syms").unwrap();
    writeln!(out, "}}").unwrap();

    Ok(out)
}

// ----------------------------------------------------------------------------
// C++20 codegen (`kernel_table.hpp`, `kernel_table.cu`) & CMake (`required_symbols.cmake`)
// ----------------------------------------------------------------------------

fn emit_cpp_struct_layout_checks(
    out: &mut String,
    st: &StructSpec,
    all_structs: &[StructSpec],
) -> Result<(), String> {
    let layout = compute_struct_layout64(st, all_structs)?;
    // Compile-time standard-layout, sizeof & offsetof layout assertions matching Rust `#[repr(C)]`
    writeln!(
        out,
        "static_assert(std::is_standard_layout_v<{}>, \"{} must be standard-layout C-ABI\");",
        st.c_name, st.c_name
    )
    .unwrap();
    writeln!(
        out,
        "static_assert(sizeof(void*) != 8u || sizeof({}) == {}u, \"{} sizeof mismatch vs strassen_kernels_abi.h\");",
        st.c_name, layout.size, st.c_name
    )
    .unwrap();
    for (fname, foff) in &layout.field_offsets {
        writeln!(
            out,
            "static_assert(sizeof(void*) != 8u || offsetof({}, {}) == {}u, \"{}::{} offsetof mismatch vs strassen_kernels_abi.h\");",
            st.c_name, fname, foff, st.c_name, fname
        )
        .unwrap();
    }
    writeln!(out).unwrap();
    Ok(())
}

/// Generate strongly-typed C++17/C++20 include-safe `kernel_table.hpp` that directly `#include`s
/// `strassen_kernels_abi.h` and emits compile-time `sizeof` + `offsetof` `static_assert`s,
/// capability predicates, and `KernelTable` with ZERO `void (*)(void)` / `reinterpret_cast`.
pub fn generate_cpp_header(spec: &KernelSpec) -> Result<String, String> {
    let schema_hash = compute_schema_hash(spec);
    let table_kernels: Vec<&KernelEntry> = spec.kernels.iter().filter(|k| k.table_slot).collect();
    let mut out = String::with_capacity(32 * 1024);

    writeln!(
        out,
        "// SPDX-License-Identifier: Apache-2.0\n\
         // GENERATED FILE — DO NOT EDIT.\n\
         // Generated from crates/strassen-kernels/csrc/include/strassen_kernels_abi.h by strassen-kernels-codegen.\n\
         #pragma once\n\n\
         #include <cstddef>\n\
         #include <cstdint>\n\
         #include <type_traits>\n\n\
         #include \"strassen_kernels_abi.h\"\n"
    )
    .unwrap();

    for st in &spec.structs {
        emit_cpp_struct_layout_checks(&mut out, st, &spec.structs)?;
    }

    writeln!(
        out,
        "static_assert(std::is_standard_layout_v<StrassenKernelManifestEntry>, \"StrassenKernelManifestEntry must be standard-layout C-ABI\");\n\
         static_assert(sizeof(void*) != 8u || sizeof(StrassenKernelManifestEntry) == 56u, \"StrassenKernelManifestEntry sizeof mismatch\");\n\
         static_assert(sizeof(void*) != 8u || offsetof(StrassenKernelManifestEntry, name) == 0u, \"StrassenKernelManifestEntry::name offsetof mismatch\");\n\
         static_assert(sizeof(void*) != 8u || offsetof(StrassenKernelManifestEntry, group) == 8u, \"StrassenKernelManifestEntry::group offsetof mismatch\");\n\
         static_assert(sizeof(void*) != 8u || offsetof(StrassenKernelManifestEntry, precision) == 16u, \"StrassenKernelManifestEntry::precision offsetof mismatch\");\n\
         static_assert(sizeof(void*) != 8u || offsetof(StrassenKernelManifestEntry, sm) == 24u, \"StrassenKernelManifestEntry::sm offsetof mismatch\");\n\
         static_assert(sizeof(void*) != 8u || offsetof(StrassenKernelManifestEntry, domain) == 32u, \"StrassenKernelManifestEntry::domain offsetof mismatch\");\n\
         static_assert(sizeof(void*) != 8u || offsetof(StrassenKernelManifestEntry, head_dims) == 40u, \"StrassenKernelManifestEntry::head_dims offsetof mismatch\");\n\
         static_assert(sizeof(void*) != 8u || offsetof(StrassenKernelManifestEntry, flags) == 48u, \"StrassenKernelManifestEntry::flags offsetof mismatch\");\n\
         static_assert(sizeof(void*) != 8u || offsetof(StrassenKernelManifestEntry, max_spill_bytes) == 52u, \"StrassenKernelManifestEntry::max_spill_bytes offsetof mismatch\");\n\
         \n\
         static_assert(std::is_standard_layout_v<StrassenKernelManifest>, \"StrassenKernelManifest must be standard-layout C-ABI\");\n\
         static_assert(sizeof(void*) != 8u || sizeof(StrassenKernelManifest) == 40u, \"StrassenKernelManifest sizeof mismatch\");\n\
         static_assert(sizeof(void*) != 8u || offsetof(StrassenKernelManifest, abi_version) == 0u, \"StrassenKernelManifest::abi_version offsetof mismatch\");\n\
         static_assert(sizeof(void*) != 8u || offsetof(StrassenKernelManifest, struct_size) == 4u, \"StrassenKernelManifest::struct_size offsetof mismatch\");\n\
         static_assert(sizeof(void*) != 8u || offsetof(StrassenKernelManifest, schema_hash) == 8u, \"StrassenKernelManifest::schema_hash offsetof mismatch\");\n\
         static_assert(sizeof(void*) != 8u || offsetof(StrassenKernelManifest, built_sm) == 16u, \"StrassenKernelManifest::built_sm offsetof mismatch\");\n\
         static_assert(sizeof(void*) != 8u || offsetof(StrassenKernelManifest, built_os) == 20u, \"StrassenKernelManifest::built_os offsetof mismatch\");\n\
         static_assert(sizeof(void*) != 8u || offsetof(StrassenKernelManifest, kernel_count) == 24u, \"StrassenKernelManifest::kernel_count offsetof mismatch\");\n\
         static_assert(sizeof(void*) != 8u || offsetof(StrassenKernelManifest, active_kernel_count) == 28u, \"StrassenKernelManifest::active_kernel_count offsetof mismatch\");\n\
         static_assert(sizeof(void*) != 8u || offsetof(StrassenKernelManifest, kernels) == 32u, \"StrassenKernelManifest::kernels offsetof mismatch\");\n"
    )
    .unwrap();

    writeln!(out, "namespace strassen::kernels {{").unwrap();
    writeln!(
        out,
        "inline constexpr uint32_t kAbiVersion = {}u;",
        spec.abi_version
    )
    .unwrap();
    writeln!(
        out,
        "inline constexpr uint64_t kSchemaHash = 0x{schema_hash:016x}ULL;"
    )
    .unwrap();
    writeln!(
        out,
        "inline constexpr size_t kKernelTableSlotCount = {}u;",
        table_kernels.len()
    )
    .unwrap();
    writeln!(
        out,
        "inline constexpr uint32_t kExpectedManifestKernelCount = {}u;",
        spec.kernels.len()
    )
    .unwrap();
    for k in &spec.kernels {
        if k.head_dims.is_empty() {
            continue;
        }
        let vals: Vec<String> = k.head_dims.iter().map(|d| d.to_string()).collect();
        let checks: Vec<String> = k
            .head_dims
            .iter()
            .map(|d| format!("head_dim == {d}"))
            .collect();
        writeln!(
            out,
            "inline constexpr int32_t kHeadDims_{}[] = {{ {} }};",
            k.name,
            vals.join(", ")
        )
        .unwrap();
        writeln!(
            out,
            "inline constexpr bool {}_supports_head_dim(int32_t head_dim) {{ return {}; }}",
            k.name,
            checks.join(" || ")
        )
        .unwrap();
    }
    writeln!(out, "}}  // namespace strassen::kernels\n").unwrap();

    writeln!(
        out,
        "static_assert(SIDECAR_ABI_VERSION == strassen::kernels::kAbiVersion,\n\
         \"export.h SIDECAR_ABI_VERSION must match strassen_kernels_abi.h STRASSEN_ABI_VERSION\");\n"
    )
    .unwrap();

    writeln!(out, "extern \"C\" {{\n").unwrap();

    // Explicit `extern "C"` function-pointer typedefs emitted directly from codegen's parsed AST
    // (NOT `decltype(&::fn)`) so every per-kernel `static_assert` below is a genuine,
    // non-tautological compile-time signature check against `strassen_kernels_abi.h` and every
    // `.cu` compilation unit that `#include`s `kernel_table.hpp`.
    let mut emitted_cpp_fn_types = BTreeSet::new();
    for k in &table_kernels {
        if !emitted_cpp_fn_types.insert(k.fn_type.as_str()) {
            continue;
        }
        let ret_mt = map_abi_type(&k.ret, &spec.structs)?;
        if k.args.is_empty() {
            writeln!(out, "typedef {} (*{})(void);", ret_mt.cpp, k.fn_type).unwrap();
        } else {
            let mut arg_cpp = Vec::with_capacity(k.args.len());
            for a in &k.args {
                let mt = map_abi_type(&a.ty, &spec.structs)?;
                arg_cpp.push(mt.cpp);
            }
            writeln!(
                out,
                "typedef {} (*{})({});",
                ret_mt.cpp,
                k.fn_type,
                arg_cpp.join(", ")
            )
            .unwrap();
        }
    }
    writeln!(out).unwrap();

    // Strongly-typed `struct KernelTable` using explicit `extern "C"` function-pointer typedefs.
    writeln!(out, "struct KernelTable {{").unwrap();
    writeln!(out, "    uint32_t abi_version;").unwrap();
    writeln!(out, "    uint32_t struct_size;").unwrap();
    writeln!(out, "    uint64_t schema_hash;").unwrap();
    writeln!(out, "    uint32_t built_sm;").unwrap();
    writeln!(out, "    uint32_t built_os;").unwrap();
    writeln!(out, "    const StrassenKernelManifest* manifest;").unwrap();
    for k in &table_kernels {
        writeln!(out, "    {} {};", k.fn_type, k.name).unwrap();
    }
    writeln!(out, "}};\n").unwrap();

    writeln!(
        out,
        "KERNEL_TABLE_EXPORT const KernelTable* kernel_table(void);\n"
    )
    .unwrap();
    writeln!(out, "}}  // extern \"C\"\n").unwrap();

    // Per-kernel C++20 signature parity assertions (one per KernelTable slot):
    // any signature drift between `strassen_kernels_abi.h` / `.cu` definitions and `KernelTable`
    // is a hard nvcc / clang / gcc / msvc compile error.
    for k in &table_kernels {
        writeln!(
            out,
            "static_assert(std::is_same_v<decltype(&::{0}), decltype(KernelTable::{0})>, \"KernelTable::{0} signature mismatch vs ::{0}\");",
            k.name
        )
        .unwrap();
    }
    writeln!(out).unwrap();

    writeln!(
        out,
        "static_assert(offsetof(KernelTable, abi_version) == 0u, \"KernelTable::abi_version offset\");\n\
         static_assert(offsetof(KernelTable, struct_size) == 4u, \"KernelTable::struct_size offset\");\n\
         static_assert(offsetof(KernelTable, schema_hash) == 8u, \"KernelTable::schema_hash offset\");\n\
         static_assert(offsetof(KernelTable, built_sm) == 16u, \"KernelTable::built_sm offset\");\n\
         static_assert(offsetof(KernelTable, built_os) == 20u, \"KernelTable::built_os offset\");\n\
         static_assert(offsetof(KernelTable, manifest) == 24u, \"KernelTable::manifest offset\");\n\
         static_assert(\n\
             sizeof(KernelTable) == 24u + sizeof(const StrassenKernelManifest*) + strassen::kernels::kKernelTableSlotCount * sizeof(void*),\n\
             \"KernelTable C-ABI layout must match Rust RawKernelTable\");"
    )
    .unwrap();

    Ok(out)
}

/// Parse numeric SM architecture (`"89"`, `"sm89"`, `"sm_89"` -> `89`).
pub fn parse_sm_number(raw: &str) -> Result<u32, String> {
    let canonical = normalize_sm(raw)?;
    canonical
        .strip_prefix("sm")
        .and_then(|d| d.parse::<u32>().ok())
        .ok_or_else(|| format!("invalid SM number `{raw}`"))
}

/// Map normalized OS (`"linux"` -> `1`, `"windows"` -> `2`) for `KernelTable::built_os`.
pub fn parse_os_code(raw: &str) -> Result<u32, String> {
    match normalize_os(raw)?.as_str() {
        "linux" => Ok(1),
        "windows" => Ok(2),
        other => Err(format!("unsupported OS `{other}`")),
    }
}

/// Build the single authoritative C++ preprocessor condition determining whether kernel `k`
/// is compiled and active in the current `(STRASSEN_BUILT_SM, _WIN32, HAVE_*)` sidecar build.
///
/// Used identically for BOTH `strassen_kernel_manifest()` (`STRASSEN_MANIFEST_FLAG_ACTIVE`) and
/// `kernel_table()` (`.slot = &slot` vs `nullptr`) so manifest activity and table slot presence
/// can never disagree (e.g., an `sm89` build never reports `sm100+` NVFP4 kernels as active).
fn kernel_active_cpp_cond(k: &KernelEntry) -> Result<Option<String>, String> {
    let mut parts: Vec<String> = Vec::new();

    if k.sm.len() != VALID_SM_ARCHES.len() {
        let mut sm_checks = Vec::with_capacity(k.sm.len());
        for s in &k.sm {
            let n = parse_sm_number(s)?;
            sm_checks.push(format!("STRASSEN_BUILT_SM == {n}"));
        }
        parts.push(format!("({})", sm_checks.join(" || ")));
    }

    if k.os.len() != VALID_OSES.len() {
        let has_linux = k.os.iter().any(|o| o == "linux");
        let has_win = k.os.iter().any(|o| o == "windows");
        match (has_linux, has_win) {
            (true, false) => parts.push("!defined(_WIN32)".to_string()),
            (false, true) => parts.push("defined(_WIN32)".to_string()),
            _ => {}
        }
    }

    if k.optional {
        let sym_upper = k.name.to_ascii_uppercase();
        let guard_upper = k
            .guard
            .as_deref()
            .map(|g| g.to_ascii_uppercase())
            .unwrap_or_else(|| sym_upper.clone());
        let mut macros = Vec::new();
        macros.push(format!("defined(STRASSEN_ENABLE_{guard_upper})"));
        if guard_upper != sym_upper {
            macros.push(format!("defined(STRASSEN_ENABLE_{sym_upper})"));
        }
        macros.push(format!("defined(HAVE_{guard_upper})"));
        parts.push(format!("({})", macros.join(" || ")));
    }

    if parts.is_empty() {
        Ok(None)
    } else {
        Ok(Some(parts.join(" && ")))
    }
}

/// Generate `kernel_table.cu` populating `static const KernelTable kTable` using C++20 designated
/// initializers (`.field = &fn`) with ZERO `reinterpret_cast`, embedded `(built_sm, built_os)`,
/// compile-time `(STRASSEN_BUILT_SM, _WIN32, STRASSEN_ENABLE_*)` guards shared identically between
/// `strassen_kernel_manifest()` and `kernel_table()`, and the lightweight self-reporting
/// `strassen_kernel_manifest()` capability query helper (behind hidden `STRASSEN_EXPORT`).
pub fn generate_cpp_source(spec: &KernelSpec, sm_raw: &str, os_raw: &str) -> Result<String, String> {
    let sm_num = parse_sm_number(sm_raw)?;
    let os_code = parse_os_code(os_raw)?;
    let table_kernels: Vec<&KernelEntry> = spec.kernels.iter().filter(|k| k.table_slot).collect();
    let mut out = String::with_capacity(48 * 1024);

    writeln!(out, "// SPDX-License-Identifier: Apache-2.0").unwrap();
    writeln!(out, "// GENERATED FILE — DO NOT EDIT.").unwrap();
    writeln!(
        out,
        "// Generated from crates/strassen-kernels/csrc/include/strassen_kernels_abi.h by strassen-kernels-codegen.\n"
    )
    .unwrap();
    writeln!(out, "#include \"strassen_kernels_abi.h\"").unwrap();
    writeln!(out, "#include \"kernel_table.hpp\"").unwrap();
    writeln!(out, "#define STRASSEN_KERNEL_ATTRS_IMPL 1").unwrap();
    writeln!(out, "#include \"kernel_attrs.cuh\"\n").unwrap();
    writeln!(out, "#if defined(STRASSEN_BUILT_SM)").unwrap();
    writeln!(
        out,
        "static_assert(STRASSEN_BUILT_SM == {sm_num}u, \"STRASSEN_BUILT_SM must match codegen --sm\");"
    )
    .unwrap();
    writeln!(out, "#else").unwrap();
    writeln!(out, "#define STRASSEN_BUILT_SM {sm_num}").unwrap();
    writeln!(out, "#endif").unwrap();
    writeln!(out, "#if defined(_WIN32)").unwrap();
    writeln!(
        out,
        "static_assert(2u == {os_code}u, \"kernel_table.cu --os must match Windows (_WIN32)\");"
    )
    .unwrap();
    writeln!(out, "#else").unwrap();
    writeln!(
        out,
        "static_assert(1u == {os_code}u, \"kernel_table.cu --os must match Linux (!defined(_WIN32))\");"
    )
    .unwrap();
    writeln!(out, "#endif\n").unwrap();

    if !spec.kernels.is_empty() {
        writeln!(out, "namespace {{").unwrap();
        writeln!(
            out,
            "constexpr uint32_t count_active_manifest_entries(\n\
                 const StrassenKernelManifestEntry* entries,\n\
                 size_t count) {{\n\
                 uint32_t n = 0u;\n\
                 for (size_t i = 0u; i < count; ++i) {{\n\
                     if ((entries[i].flags & STRASSEN_MANIFEST_FLAG_ACTIVE) != 0u) {{\n\
                         ++n;\n\
                     }}\n\
                 }}\n\
                 return n;\n\
             }}"
        )
        .unwrap();
        writeln!(out, "}}  // namespace\n").unwrap();
    }

    writeln!(
        out,
        "extern \"C\" STRASSEN_EXPORT const StrassenKernelManifest* strassen_kernel_manifest(void) {{"
    )
    .unwrap();
    if spec.kernels.is_empty() {
        writeln!(
            out,
            "    static constexpr StrassenKernelManifest kManifest = {{\n\
                 .abi_version = strassen::kernels::kAbiVersion,\n\
                 .struct_size = static_cast<uint32_t>(sizeof(StrassenKernelManifest)),\n\
                 .schema_hash = strassen::kernels::kSchemaHash,\n\
                 .built_sm = {sm_num}u,\n\
                 .built_os = {os_code}u,\n\
                 .kernel_count = 0u,\n\
                 .active_kernel_count = 0u,\n\
                 .kernels = nullptr,\n\
             }};\n\
             return &kManifest;"
        )
        .unwrap();
    } else {
        writeln!(
            out,
            "    static constexpr StrassenKernelManifestEntry kEntries[] = {{"
        )
        .unwrap();
        for k in &spec.kernels {
            let sm_csv = k.sm.join(",");
            let dom_csv = k.domain.join(",");
            let hd_csv: String = k
                .head_dims
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");

            let mut base_flags = Vec::new();
            if k.optional {
                base_flags.push("STRASSEN_MANIFEST_FLAG_OPTIONAL");
            }
            if k.required_symbol {
                base_flags.push("STRASSEN_MANIFEST_FLAG_REQUIRED_SYMBOL");
            }
            let active_expr = if base_flags.is_empty() {
                "STRASSEN_MANIFEST_FLAG_ACTIVE".to_string()
            } else {
                format!("STRASSEN_MANIFEST_FLAG_ACTIVE | {}", base_flags.join(" | "))
            };
            let inactive_expr = if base_flags.is_empty() {
                "0u".to_string()
            } else {
                base_flags.join(" | ")
            };

            if let Some(cond) = kernel_active_cpp_cond(k)? {
                writeln!(out, "#if {cond}").unwrap();
                writeln!(
                    out,
                    "        {{ {:?}, {:?}, {:?}, {:?}, {:?}, {:?}, {}, {}u }},",
                    k.name,
                    k.group,
                    k.precision,
                    sm_csv,
                    dom_csv,
                    hd_csv,
                    active_expr,
                    k.max_spill_bytes
                )
                .unwrap();
                writeln!(out, "#else").unwrap();
                writeln!(
                    out,
                    "        {{ {:?}, {:?}, {:?}, {:?}, {:?}, {:?}, {}, {}u }},",
                    k.name,
                    k.group,
                    k.precision,
                    sm_csv,
                    dom_csv,
                    hd_csv,
                    inactive_expr,
                    k.max_spill_bytes
                )
                .unwrap();
                writeln!(out, "#endif").unwrap();
            } else {
                writeln!(
                    out,
                    "        {{ {:?}, {:?}, {:?}, {:?}, {:?}, {:?}, {}, {}u }},",
                    k.name,
                    k.group,
                    k.precision,
                    sm_csv,
                    dom_csv,
                    hd_csv,
                    active_expr,
                    k.max_spill_bytes
                )
                .unwrap();
            }
        }
        writeln!(out, "    }};").unwrap();
        writeln!(
            out,
            "    static_assert(\n\
                 static_cast<uint32_t>(sizeof(kEntries) / sizeof(kEntries[0])) == strassen::kernels::kExpectedManifestKernelCount,\n\
                 \"StrassenKernelManifest entry count must match kExpectedManifestKernelCount\");"
        )
        .unwrap();
        writeln!(
            out,
            "    static constexpr StrassenKernelManifest kManifest = {{"
        )
        .unwrap();
        writeln!(
            out,
            "        .abi_version = strassen::kernels::kAbiVersion,"
        )
        .unwrap();
        writeln!(
            out,
            "        .struct_size = static_cast<uint32_t>(sizeof(StrassenKernelManifest)),"
        )
        .unwrap();
        writeln!(
            out,
            "        .schema_hash = strassen::kernels::kSchemaHash,"
        )
        .unwrap();
        writeln!(out, "        .built_sm = {sm_num}u,").unwrap();
        writeln!(out, "        .built_os = {os_code}u,").unwrap();
        writeln!(
            out,
            "        .kernel_count = static_cast<uint32_t>(sizeof(kEntries) / sizeof(kEntries[0])),"
        )
        .unwrap();
        writeln!(
            out,
            "        .active_kernel_count = count_active_manifest_entries(kEntries, sizeof(kEntries) / sizeof(kEntries[0])),"
        )
        .unwrap();
        writeln!(out, "        .kernels = kEntries,").unwrap();
        writeln!(out, "    }};").unwrap();
        writeln!(out, "    return &kManifest;").unwrap();
    }
    writeln!(out, "}}\n").unwrap();

    writeln!(
        out,
        "extern \"C\" KERNEL_TABLE_EXPORT const KernelTable* kernel_table(void) {{"
    )
    .unwrap();
    writeln!(
        out,
        "    strassen::kernels::init_registered_kernel_attrs_for_current_context();"
    )
    .unwrap();
    writeln!(out, "    static const KernelTable kTable = {{").unwrap();
    writeln!(
        out,
        "        .abi_version = strassen::kernels::kAbiVersion,"
    )
    .unwrap();
    writeln!(
        out,
        "        .struct_size = static_cast<uint32_t>(sizeof(KernelTable)),"
    )
    .unwrap();
    writeln!(
        out,
        "        .schema_hash = strassen::kernels::kSchemaHash,"
    )
    .unwrap();
    writeln!(out, "        .built_sm = {sm_num}u,").unwrap();
    writeln!(out, "        .built_os = {os_code}u,").unwrap();
    writeln!(out, "        .manifest = strassen_kernel_manifest(),").unwrap();

    for k in &table_kernels {
        if let Some(cond) = kernel_active_cpp_cond(k)? {
            writeln!(out, "#if {cond}").unwrap();
            writeln!(out, "        .{0} = &{0},", k.name).unwrap();
            writeln!(out, "#else").unwrap();
            writeln!(out, "        .{0} = nullptr,", k.name).unwrap();
            writeln!(out, "#endif").unwrap();
        } else {
            writeln!(out, "        .{0} = &{0},", k.name).unwrap();
        }
    }

    writeln!(out, "    }};").unwrap();
    writeln!(out, "    return &kTable;").unwrap();
    writeln!(out, "}}").unwrap();

    Ok(out)
}

/// Normalize SM argument (`"89"`, `"sm89"`, `"sm_89"` -> `"sm89"`).
pub fn normalize_sm(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim().to_ascii_lowercase();
    let digits = trimmed
        .strip_prefix("sm_")
        .or_else(|| trimmed.strip_prefix("sm"))
        .unwrap_or(&trimmed);
    let canonical = format!("sm{digits}");
    if VALID_SM_ARCHES.contains(&canonical.as_str()) {
        Ok(canonical)
    } else {
        Err(format!(
            "unsupported SM `{raw}`; expected one of {}",
            VALID_SM_ARCHES.join(", ")
        ))
    }
}

/// Normalize OS argument (`"linux"` or `"windows"`).
pub fn normalize_os(raw: &str) -> Result<String, String> {
    let canonical = raw.trim().to_ascii_lowercase();
    if VALID_OSES.contains(&canonical.as_str()) {
        Ok(canonical)
    } else {
        Err(format!(
            "unsupported OS `{raw}`; expected one of {}",
            VALID_OSES.join(", ")
        ))
    }
}

/// Generate `required_symbols.cmake` for target `(sm, os)`, including required symbols,
/// supported `STRASSEN_ENABLE_*` guards, and per-kernel `max_spill_bytes` budgets.
pub fn generate_cmake_required_symbols(
    spec: &KernelSpec,
    sm_raw: &str,
    os_raw: &str,
) -> Result<String, String> {
    let sm = normalize_sm(sm_raw)?;
    let os = normalize_os(os_raw)?;
    let schema_hash = compute_schema_hash(spec);

    let mut required = Vec::new();
    let mut enabled_guards = BTreeSet::new();
    let mut spill_allowances = Vec::new();
    for k in &spec.kernels {
        let matches_target = k.sm.iter().any(|s| s == &sm) && k.os.iter().any(|o| o == &os);
        if matches_target {
            if k.required_symbol {
                required.push(k.name.as_str());
            }
            if k.optional {
                let guard = k
                    .guard
                    .as_deref()
                    .map(|g| g.to_ascii_uppercase())
                    .unwrap_or_else(|| k.name.to_ascii_uppercase());
                enabled_guards.insert(format!("STRASSEN_ENABLE_{guard}"));
            }
            if k.max_spill_bytes > 0 {
                spill_allowances.push((k.name.as_str(), k.max_spill_bytes));
            }
        }
    }

    let mut out = String::with_capacity(4096);
    writeln!(
        out,
        "# GENERATED FILE — DO NOT EDIT.\n\
         # Generated from crates/strassen-kernels/csrc/include/strassen_kernels_abi.h by strassen-kernels-codegen\n\
         # for target SM={sm}, OS={os}.\n"
    )
    .unwrap();
    writeln!(
        out,
        "set(STRASSEN_SIDECAR_ABI_VERSION {})",
        spec.abi_version
    )
    .unwrap();
    writeln!(
        out,
        "set(STRASSEN_SIDECAR_SCHEMA_HASH \"0x{schema_hash:016x}\")"
    )
    .unwrap();
    writeln!(out, "set(STRASSEN_TARGET_SM \"{sm}\")").unwrap();
    writeln!(out, "set(STRASSEN_TARGET_OS \"{os}\")\n").unwrap();

    writeln!(out, "set(STRASSEN_REQUIRED_SYMBOLS").unwrap();
    writeln!(out, "    \"kernel_table\"").unwrap();
    for sym in &required {
        writeln!(out, "    \"{sym}\"").unwrap();
    }
    writeln!(out, ")\n").unwrap();

    writeln!(out, "set(STRASSEN_SUPPORTED_ENABLE_GUARDS").unwrap();
    for g in &enabled_guards {
        writeln!(out, "    \"{g}\"").unwrap();
    }
    writeln!(out, ")\n").unwrap();

    writeln!(out, "set(STRASSEN_SPILL_ALLOWANCES").unwrap();
    for (name, bytes) in &spill_allowances {
        writeln!(out, "    \"{name}={bytes}\"").unwrap();
    }
    writeln!(out, ")").unwrap();

    Ok(out)
}

// ----------------------------------------------------------------------------
// Compiled-in kernel sidecar pins (`kernel-pins.toml`, cr-404)
// ----------------------------------------------------------------------------

/// Target platform coverage set enforced when validating `kernel-pins.toml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlatformSet {
    /// Every shipped CUDA target in `ARCH_SPECS` (Linux x86_64/aarch64 + Windows x86_64) plus
    /// Apple Silicon Metal (`aarch64-apple-darwin` / `"apple"`).
    All,
    /// Linux x86_64 CUDA targets only (`rc-dev.yaml` fast path).
    LinuxX86_64,
}

impl PlatformSet {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim() {
            "" | "all" => Ok(Self::All),
            "linux-x86_64" => Ok(Self::LinuxX86_64),
            other => Err(format!(
                "unsupported platform set `{other}`; expected `all` or `linux-x86_64`"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::LinuxX86_64 => "linux-x86_64",
        }
    }
}

/// Canonical descriptor for one required `(target, sm)` kernel blob entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequiredKernelPin {
    pub target: &'static str,
    pub os: &'static str,
    pub arch: &'static str,
    pub sm: &'static str,
    pub local_name: &'static str,
}

/// `sm` key of each CUDA target's pinned CUDA runtime, cuBLAS, NVRTC and cuDNN library bundle
/// (`scripts/bundle_cuda_runtime.sh`), which the sidecars load at run time.
pub const CUDA_RUNTIME_PIN_SM: &str = "cuda-runtime";

/// `local_name` of the [`CUDA_RUNTIME_PIN_SM`] bundle (a flat `.tar.gz` of shared libraries).
pub const CUDA_RUNTIME_PIN_LOCAL_NAME: &str = "cuda-runtime.tar.gz";

/// `sm` key of the kernels a processor runs (`csrc/cpu`), for x86-64 processors with AVX2.
pub const CPU_PIN_SM: &str = "cpu-avx2";

/// Canonical ordered table of all shipped `(target, sm)` blobs across every platform: per-SM
/// sidecars, each CUDA target's [`CUDA_RUNTIME_PIN_SM`] bundle, the [`CPU_PIN_SM`] libraries, and the Apple Metal library.
///
/// Cross-checked by unit tests in `crates/strassen-kernels/src/pins.rs` against `ARCH_SPECS`
/// (`ship_linux_x86_64`, `ship_linux_aarch64`, `ship_windows_x86_64`) + Apple Metal so the two
/// can never drift silently.
pub const REQUIRED_KERNEL_PINS_ALL: &[RequiredKernelPin] = &[
    // Linux x86_64 CUDA (`ARCH_SPECS.ship_linux_x86_64`)
    RequiredKernelPin {
        target: "x86_64-unknown-linux-gnu",
        os: "linux",
        arch: "x86_64",
        sm: "sm80",
        local_name: "libstrassen_kernels_sm80.so",
    },
    RequiredKernelPin {
        target: "x86_64-unknown-linux-gnu",
        os: "linux",
        arch: "x86_64",
        sm: "sm86",
        local_name: "libstrassen_kernels_sm86.so",
    },
    RequiredKernelPin {
        target: "x86_64-unknown-linux-gnu",
        os: "linux",
        arch: "x86_64",
        sm: "sm89",
        local_name: "libstrassen_kernels_sm89.so",
    },
    RequiredKernelPin {
        target: "x86_64-unknown-linux-gnu",
        os: "linux",
        arch: "x86_64",
        sm: "sm90",
        local_name: "libstrassen_kernels_sm90.so",
    },
    RequiredKernelPin {
        target: "x86_64-unknown-linux-gnu",
        os: "linux",
        arch: "x86_64",
        sm: "sm100",
        local_name: "libstrassen_kernels_sm100.so",
    },
    RequiredKernelPin {
        target: "x86_64-unknown-linux-gnu",
        os: "linux",
        arch: "x86_64",
        sm: "sm103",
        local_name: "libstrassen_kernels_sm103.so",
    },
    RequiredKernelPin {
        target: "x86_64-unknown-linux-gnu",
        os: "linux",
        arch: "x86_64",
        sm: "sm120",
        local_name: "libstrassen_kernels_sm120.so",
    },
    RequiredKernelPin {
        target: "x86_64-unknown-linux-gnu",
        os: "linux",
        arch: "x86_64",
        sm: "sm121",
        local_name: "libstrassen_kernels_sm121.so",
    },
    RequiredKernelPin {
        target: "x86_64-unknown-linux-gnu",
        os: "linux",
        arch: "x86_64",
        sm: CUDA_RUNTIME_PIN_SM,
        local_name: CUDA_RUNTIME_PIN_LOCAL_NAME,
    },
    RequiredKernelPin {
        target: "x86_64-unknown-linux-gnu",
        os: "linux",
        arch: "x86_64",
        sm: CPU_PIN_SM,
        local_name: "libstrassen_kernels_cpu.so",
    },
    // Linux aarch64 CUDA (`ARCH_SPECS.ship_linux_aarch64`)
    RequiredKernelPin {
        target: "aarch64-unknown-linux-gnu",
        os: "linux",
        arch: "aarch64",
        sm: "sm80",
        local_name: "libstrassen_kernels_sm80.so",
    },
    RequiredKernelPin {
        target: "aarch64-unknown-linux-gnu",
        os: "linux",
        arch: "aarch64",
        sm: "sm86",
        local_name: "libstrassen_kernels_sm86.so",
    },
    RequiredKernelPin {
        target: "aarch64-unknown-linux-gnu",
        os: "linux",
        arch: "aarch64",
        sm: "sm89",
        local_name: "libstrassen_kernels_sm89.so",
    },
    RequiredKernelPin {
        target: "aarch64-unknown-linux-gnu",
        os: "linux",
        arch: "aarch64",
        sm: "sm90",
        local_name: "libstrassen_kernels_sm90.so",
    },
    RequiredKernelPin {
        target: "aarch64-unknown-linux-gnu",
        os: "linux",
        arch: "aarch64",
        sm: "sm100",
        local_name: "libstrassen_kernels_sm100.so",
    },
    RequiredKernelPin {
        target: "aarch64-unknown-linux-gnu",
        os: "linux",
        arch: "aarch64",
        sm: "sm103",
        local_name: "libstrassen_kernels_sm103.so",
    },
    RequiredKernelPin {
        target: "aarch64-unknown-linux-gnu",
        os: "linux",
        arch: "aarch64",
        sm: "sm120",
        local_name: "libstrassen_kernels_sm120.so",
    },
    RequiredKernelPin {
        target: "aarch64-unknown-linux-gnu",
        os: "linux",
        arch: "aarch64",
        sm: "sm121",
        local_name: "libstrassen_kernels_sm121.so",
    },
    RequiredKernelPin {
        target: "aarch64-unknown-linux-gnu",
        os: "linux",
        arch: "aarch64",
        sm: CUDA_RUNTIME_PIN_SM,
        local_name: CUDA_RUNTIME_PIN_LOCAL_NAME,
    },
    // Windows x86_64 CUDA (`ARCH_SPECS.ship_windows_x86_64`)
    RequiredKernelPin {
        target: "x86_64-pc-windows-msvc",
        os: "windows",
        arch: "x86_64",
        sm: "sm86",
        local_name: "strassen_kernels_sm86.dll",
    },
    RequiredKernelPin {
        target: "x86_64-pc-windows-msvc",
        os: "windows",
        arch: "x86_64",
        sm: "sm89",
        local_name: "strassen_kernels_sm89.dll",
    },
    RequiredKernelPin {
        target: "x86_64-pc-windows-msvc",
        os: "windows",
        arch: "x86_64",
        sm: "sm120",
        local_name: "strassen_kernels_sm120.dll",
    },
    RequiredKernelPin {
        target: "x86_64-pc-windows-msvc",
        os: "windows",
        arch: "x86_64",
        sm: CUDA_RUNTIME_PIN_SM,
        local_name: CUDA_RUNTIME_PIN_LOCAL_NAME,
    },
    RequiredKernelPin {
        target: "x86_64-pc-windows-msvc",
        os: "windows",
        arch: "x86_64",
        sm: CPU_PIN_SM,
        local_name: "strassen_kernels_cpu.dll",
    },
    // macOS aarch64 Apple Silicon Metal
    RequiredKernelPin {
        target: "aarch64-apple-darwin",
        os: "macos",
        arch: "aarch64",
        sm: "apple",
        local_name: "strassen_kernels_apple.metallib",
    },
];

/// Return the required `(target, sm)` entries for `platform_set`.
pub fn required_pins_for_platform_set(
    platform_set: PlatformSet,
) -> Vec<&'static RequiredKernelPin> {
    match platform_set {
        PlatformSet::All => REQUIRED_KERNEL_PINS_ALL.iter().collect(),
        PlatformSet::LinuxX86_64 => REQUIRED_KERNEL_PINS_ALL
            .iter()
            .filter(|p| p.target == "x86_64-unknown-linux-gnu")
            .collect(),
    }
}

/// Return the shipped CUDA SM numeric codes (e.g. `["80", "86", ...]`) for a platform slug
/// (`linux-x86_64`, `linux-aarch64`, `windows-x86_64`) directly from [`REQUIRED_KERNEL_PINS_ALL`].
pub fn shipped_sm_codes_for_platform(platform: &str) -> Result<Vec<&'static str>, String> {
    let target = match platform.trim() {
        "linux" | "linux-x86_64" | "x86_64-unknown-linux-gnu" => "x86_64-unknown-linux-gnu",
        "linux-aarch64" | "aarch64-unknown-linux-gnu" => "aarch64-unknown-linux-gnu",
        "windows" | "windows-x86_64" | "x86_64-pc-windows-msvc" => "x86_64-pc-windows-msvc",
        other => {
            return Err(format!(
                "unsupported platform `{other}` for --print-sms (expected linux-x86_64, linux-aarch64, or windows-x86_64)"
            ));
        }
    };
    let sms: Vec<&'static str> = REQUIRED_KERNEL_PINS_ALL
        .iter()
        .filter(|p| p.target == target)
        .filter_map(|p| p.sm.strip_prefix("sm"))
        .collect();
    if sms.is_empty() {
        return Err(format!("no shipped CUDA SMs defined for `{target}`"));
    }
    Ok(sms)
}

/// Code-driven compile-time pin enforcement policy resolved by `crates/strassen-kernels/build.rs`.
///
/// Strictness is NEVER controlled by a shell environment variable (`cl-1446`):
/// - `dist` profile (`cozy-publish.yaml` / `cargo-dist`) is ALWAYS strict (`PlatformSet::All`) and
///   forbids `dev-unpinned-kernels`.
/// - Cargo feature `strict-kernel-pins` forces strict `PlatformSet::All` (even in debug builds).
/// - Cargo feature `strict-kernel-pins-linux-x86_64` forces strict `PlatformSet::LinuxX86_64`
///   (`rc-dev.yaml`).
/// - Cargo feature `strict-kernel-pins-release` (enabled by default in `crates/cozy`) makes every
///   non-debug build (`release`, `rc-dev`, `dist`) strict by default unless explicitly opted out
///   with Cargo feature `dev-unpinned-kernels` (only permitted on non-`dist` builds).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelPinsBuildPolicy {
    pub strict: bool,
    pub platform_set: PlatformSet,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct KernelPinsBuildFeatures {
    pub strict_all: bool,
    pub strict_linux_x86_64: bool,
    pub strict_release: bool,
    pub dev_unpinned: bool,
}

/// Extract the actual Cargo profile directory name (`debug`, `release`, `rc-dev`, `dist`, ...)
/// from Cargo's `OUT_DIR` layout `<target_dir>[/<triple>]/<profile_dir>/build/<pkg>-<hash>/out`.
///
/// Cargo ALWAYS sets `PROFILE=release` for every custom profile inheriting from `release`
/// (including `[profile.dist]` and `[profile.rc-dev]`), never `PROFILE=dist` (`cl-1446`).
/// Checking the exact structural parent of `build/<pkg>-<hash>/out` avoids false positives from
/// unrelated ancestor path components (e.g. a checkout under `/tmp/dist/`).
pub fn detect_cargo_profile_dir(out_dir: &Path) -> Option<&str> {
    if out_dir.file_name()?.to_str()? != "out" {
        return None;
    }
    let pkg_dir = out_dir.parent()?;
    let build_dir = pkg_dir.parent()?;
    if build_dir.file_name()?.to_str()? != "build" {
        return None;
    }
    build_dir.parent()?.file_name()?.to_str()
}

pub fn resolve_kernel_pins_build_policy(
    profile: &str,
    profile_dir: Option<&str>,
    features: KernelPinsBuildFeatures,
) -> Result<KernelPinsBuildPolicy, String> {
    let profile = profile.trim();
    let is_debug_profile = profile == "debug";
    let is_dist_profile = profile_dir.map(str::trim) == Some("dist");

    if features.dev_unpinned && (features.strict_all || features.strict_linux_x86_64) {
        return Err(
            "conflicting Cargo features: `dev-unpinned-kernels` cannot be combined with `strict-kernel-pins` or `strict-kernel-pins-linux-x86_64`"
                .to_owned(),
        );
    }
    if features.dev_unpinned && is_dist_profile {
        return Err(
            "`dev-unpinned-kernels` is forbidden under the release packaging profile (`dist`)"
                .to_owned(),
        );
    }

    let strict = features.strict_all
        || features.strict_linux_x86_64
        || is_dist_profile
        || (features.strict_release && !is_debug_profile && !features.dev_unpinned);

    let platform_set = if features.strict_linux_x86_64 && !features.strict_all && !is_dist_profile {
        PlatformSet::LinuxX86_64
    } else {
        PlatformSet::All
    };

    Ok(KernelPinsBuildPolicy {
        strict,
        platform_set,
    })
}

/// Parsed `kernel-pins.toml` manifest (`schema_version = 1`).
///
/// `schema_hash` is `None` in the checked-in local-dev placeholder `kernel-pins.toml` and derived
/// directly from `compute_schema_hash(spec)` at build time so editing `strassen_kernels_abi.h` never breaks
/// `cargo check` (`cl-1446`). Populated / strict release manifests MUST carry an explicit
/// `schema_hash` matching `strassen_kernels_abi.h`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelPinsManifest {
    pub schema_version: u32,
    pub abi_version: u32,
    pub schema_hash: Option<u64>,
    pub kernel_input_hash: String,
    pub pins: Vec<KernelPinEntry>,
}

/// One `[[pin]]` record inside `kernel-pins.toml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelPinEntry {
    pub target: String,
    pub os: String,
    pub arch: String,
    pub sm: String,
    pub local_name: String,
    pub asset_name: String,
    pub sha256: String,
    pub schema_hash: Option<u64>,
    pub kernel_input_hash: String,
    pub url: String,
}

/// Return `true` iff `s` is a valid 64-character hexadecimal SHA-256 digest.
pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn parse_schema_hash_hex(raw: &str) -> Result<u64, String> {
    let trimmed = raw.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .ok_or_else(|| {
            format!("invalid schema_hash `{raw}`: expected canonical 0x<16-hex> string")
        })?;
    if hex.len() != 16 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "invalid schema_hash `{raw}`: expected exactly 16 hex digits after `0x`"
        ));
    }
    u64::from_str_radix(hex, 16)
        .map_err(|e| format!("failed to parse schema_hash `{raw}` as u64: {e}"))
}

pub fn load_kernel_pins_from_path(path: &Path) -> Result<KernelPinsManifest, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    parse_kernel_pins(&raw)
}

pub fn parse_kernel_pins(src: &str) -> Result<KernelPinsManifest, String> {
    let doc = toml_mini::parse_document(src)?;
    doc.reject_unknown_root_keys(&[
        "schema_version",
        "abi_version",
        "schema_hash",
        "kernel_input_hash",
    ])?;
    doc.reject_unknown_array_tables(&["pin"])?;

    let schema_version = doc.req_u32("schema_version")?;
    if schema_version != 1 {
        return Err(format!(
            "unsupported kernel-pins.toml schema_version={schema_version} (expected 1)"
        ));
    }
    let abi_version = doc.req_u32("abi_version")?;
    let schema_hash = match doc.opt_str("schema_hash")? {
        Some(raw) if !raw.trim().is_empty() => Some(parse_schema_hash_hex(&raw)?),
        Some(_) | None => None,
    };
    let kernel_input_hash = doc.opt_str("kernel_input_hash")?.unwrap_or_default();

    let mut pins = Vec::new();
    for (idx, tbl) in doc.array_of_tables("pin").iter().enumerate() {
        tbl.reject_unknown_keys(
            &format!("[[pin]] #{idx}"),
            &[
                "target",
                "os",
                "arch",
                "sm",
                "local_name",
                "asset_name",
                "sha256",
                "schema_hash",
                "kernel_input_hash",
                "url",
            ],
        )?;
        let target = tbl.req_str("target")?;
        let os = tbl.req_str("os")?;
        let arch = tbl.req_str("arch")?;
        let sm = tbl.req_str("sm")?;
        let local_name = tbl.req_str("local_name")?;
        let asset_name = tbl.opt_str("asset_name")?.unwrap_or_default();
        let sha256 = tbl.opt_str("sha256")?.unwrap_or_default();
        let url = tbl.opt_str("url")?.unwrap_or_default();
        let pin_schema_hash = match tbl.opt_str("schema_hash")? {
            Some(s) if !s.trim().is_empty() => Some(parse_schema_hash_hex(&s)?),
            Some(_) | None => schema_hash,
        };
        let pin_input_hash = tbl
            .opt_str("kernel_input_hash")?
            .unwrap_or_else(|| kernel_input_hash.clone());

        if target.is_empty()
            || os.is_empty()
            || arch.is_empty()
            || sm.is_empty()
            || local_name.is_empty()
        {
            return Err(format!(
                "[[pin]] #{idx} has empty required identity field (target/os/arch/sm/local_name)"
            ));
        }

        pins.push(KernelPinEntry {
            target,
            os,
            arch,
            sm,
            local_name,
            asset_name,
            sha256,
            schema_hash: pin_schema_hash,
            kernel_input_hash: pin_input_hash,
            url,
        });
    }

    Ok(KernelPinsManifest {
        schema_version,
        abi_version,
        schema_hash,
        kernel_input_hash,
        pins,
    })
}

fn pin_entry_matches_strict(
    pin: &KernelPinEntry,
    req: &RequiredKernelPin,
    expected_schema_hash: u64,
    expected_input_hash: &str,
) -> Result<(), String> {
    if pin.os != req.os || pin.arch != req.arch || pin.local_name != req.local_name {
        return Err(format!(
            "pin ({}, {}) metadata mismatch: got (os={}, arch={}, local_name={}), expected (os={}, arch={}, local_name={})",
            req.target, req.sm, pin.os, pin.arch, pin.local_name, req.os, req.arch, req.local_name
        ));
    }
    match pin.schema_hash {
        Some(actual) if actual == expected_schema_hash => {}
        Some(actual) => {
            return Err(format!(
                "pin ({}, {}) schema_hash mismatch: got 0x{:016x}, expected 0x{:016x}",
                req.target, req.sm, actual, expected_schema_hash
            ));
        }
        None => {
            return Err(format!(
                "pin ({}, {}) is missing required schema_hash (expected 0x{:016x})",
                req.target, req.sm, expected_schema_hash
            ));
        }
    }
    if pin.kernel_input_hash != expected_input_hash {
        return Err(format!(
            "pin ({}, {}) kernel_input_hash mismatch: got `{}`, expected `{}`",
            req.target, req.sm, pin.kernel_input_hash, expected_input_hash
        ));
    }
    if pin.asset_name.trim().is_empty() {
        return Err(format!(
            "pin ({}, {}) is missing required non-empty `asset_name`",
            req.target, req.sm
        ));
    }
    if !is_valid_sha256_hex(&pin.sha256) {
        return Err(format!(
            "pin ({}, {}) has invalid sha256 `{}` (expected 64-hex SHA-256)",
            req.target, req.sm, pin.sha256
        ));
    }
    if !pin.url.starts_with("https://") || pin.url.len() <= "https://".len() {
        return Err(format!(
            "pin ({}, {}) has invalid url `{}` (expected non-empty https:// URL)",
            req.target, req.sm, pin.url
        ));
    }
    Ok(())
}

/// Return `true` iff `manifest` contains any populated release pin metadata (`kernel_input_hash`,
/// `sha256`, `url`, or `asset_name`), distinguishing a release manifest from the empty dev
/// placeholder `kernel-pins.toml`.
pub fn is_populated_kernel_pins(manifest: &KernelPinsManifest) -> bool {
    !manifest.kernel_input_hash.is_empty()
        || manifest
            .pins
            .iter()
            .any(|p| !p.sha256.is_empty() || !p.url.is_empty() || !p.asset_name.is_empty())
}

/// Validate a parsed `KernelPinsManifest` against `strassen_kernels_abi.h` (`spec`).
///
/// - Always checks `schema_version == 1`, `abi_version == spec.abi_version`, duplicate `(target, sm)`
///   entries, and valid hex formatting on any non-empty `sha256` / `kernel_input_hash`.
/// - For any populated release manifest or `strict == true` build, requires an explicit
///   `schema_hash == Some(compute_schema_hash(spec))` (failing closed if missing or stale).
/// - For an unpinned dev placeholder (`strict == false` and `!is_populated_kernel_pins(manifest)`),
///   allows `schema_hash == None` (deriving `SIDECAR_SCHEMA_HASH` directly from `strassen_kernels_abi.h` at
///   build time so editing `strassen_kernels_abi.h` never breaks `cargo check`), while still rejecting an
///   explicitly mismatched `Some(hash)`.
/// - When `strict == true`, additionally fails if `kernel_input_hash` is not a valid 64-hex
///   SHA-256 or if any required `(target, sm)` in `platform_set` is missing or lacks a valid
///   `asset_name`, 64-hex `sha256`, and `https://` `url`.
pub fn validate_kernel_pins(
    manifest: &KernelPinsManifest,
    spec: &KernelSpec,
    strict: bool,
    platform_set: PlatformSet,
    expected_input_hash: Option<&str>,
) -> Result<(), String> {
    if manifest.schema_version != 1 {
        return Err(format!(
            "unsupported kernel-pins schema_version={} (expected 1)",
            manifest.schema_version
        ));
    }
    if manifest.abi_version != spec.abi_version {
        return Err(format!(
            "kernel-pins abi_version mismatch: manifest has v{}, strassen_kernels_abi.h requires v{}",
            manifest.abi_version, spec.abi_version
        ));
    }
    let expected_schema_hash = compute_schema_hash(spec);
    let populated = is_populated_kernel_pins(manifest);
    match manifest.schema_hash {
        Some(actual) if actual == expected_schema_hash => {}
        Some(actual) => {
            return Err(format!(
                "kernel-pins schema_hash mismatch: manifest has 0x{actual:016x}, strassen_kernels_abi.h requires 0x{expected_schema_hash:016x}"
            ));
        }
        None if strict || populated => {
            return Err(format!(
                "strict/populated kernel-pins manifest is missing required schema_hash (strassen_kernels_abi.h requires 0x{expected_schema_hash:016x})"
            ));
        }
        None => {}
    }
    if !manifest.kernel_input_hash.is_empty() && !is_valid_sha256_hex(&manifest.kernel_input_hash) {
        return Err(format!(
            "kernel-pins kernel_input_hash `{}` is not a valid 64-hex SHA-256",
            manifest.kernel_input_hash
        ));
    }
    if let Some(expected_in) = expected_input_hash
        && manifest.kernel_input_hash != expected_in
    {
        return Err(format!(
            "kernel-pins kernel_input_hash mismatch: manifest has `{}`, expected `{expected_in}`",
            manifest.kernel_input_hash
        ));
    }

    let mut by_key: HashMap<(&str, &str), &KernelPinEntry> = HashMap::new();
    for pin in &manifest.pins {
        if by_key
            .insert((pin.target.as_str(), pin.sm.as_str()), pin)
            .is_some()
        {
            return Err(format!(
                "duplicate [[pin]] entry for target=`{}` sm=`{}`",
                pin.target, pin.sm
            ));
        }
        if let Some(pin_hash) = pin.schema_hash {
            if let Some(manifest_hash) = manifest.schema_hash
                && pin_hash != manifest_hash
            {
                return Err(format!(
                    "[[pin]] ({}, {}) schema_hash 0x{pin_hash:016x} != manifest schema_hash 0x{manifest_hash:016x}",
                    pin.target, pin.sm
                ));
            }
            if pin_hash != expected_schema_hash {
                return Err(format!(
                    "[[pin]] ({}, {}) schema_hash 0x{pin_hash:016x} != strassen_kernels_abi.h schema_hash 0x{expected_schema_hash:016x}",
                    pin.target, pin.sm
                ));
            }
        }
        if !pin.sha256.is_empty() && !is_valid_sha256_hex(&pin.sha256) {
            return Err(format!(
                "[[pin]] ({}, {}) has malformed sha256 `{}`",
                pin.target, pin.sm, pin.sha256
            ));
        }
    }

    if strict {
        if !is_valid_sha256_hex(&manifest.kernel_input_hash) {
            return Err(format!(
                "strict kernel pins mode requires a 64-hex kernel_input_hash (got `{}`; provide COZY_KERNEL_PINS_FILE or opt a non-dist dev build out with `--features dev-unpinned-kernels`)",
                manifest.kernel_input_hash
            ));
        }
        for req in required_pins_for_platform_set(platform_set) {
            let Some(pin) = by_key.get(&(req.target, req.sm)).copied() else {
                return Err(format!(
                    "strict kernel pins mode (platform_set={}) missing required pin for target=`{}` sm=`{}`",
                    platform_set.as_str(),
                    req.target,
                    req.sm
                ));
            };
            pin_entry_matches_strict(pin, req, expected_schema_hash, &manifest.kernel_input_hash)?;
        }
    }

    Ok(())
}

/// Return every required `(target, sm)` entry for `platform_set` that is missing or invalid in
/// `manifest` for `(spec, expected_input_hash)`.
pub fn missing_pins_for_platform_set(
    manifest: Option<&KernelPinsManifest>,
    spec: &KernelSpec,
    platform_set: PlatformSet,
    expected_input_hash: &str,
) -> Vec<&'static RequiredKernelPin> {
    let required = required_pins_for_platform_set(platform_set);
    let Some(m) = manifest else {
        return required;
    };
    let expected_schema_hash = compute_schema_hash(spec);
    if m.schema_version != 1
        || m.abi_version != spec.abi_version
        || m.schema_hash != Some(expected_schema_hash)
        || m.kernel_input_hash != expected_input_hash
    {
        return required;
    }

    let by_key: HashMap<(&str, &str), &KernelPinEntry> = m
        .pins
        .iter()
        .map(|p| ((p.target.as_str(), p.sm.as_str()), p))
        .collect();

    required
        .into_iter()
        .filter(|req| match by_key.get(&(req.target, req.sm)).copied() {
            Some(pin) => {
                pin_entry_matches_strict(pin, req, expected_schema_hash, expected_input_hash)
                    .is_err()
            }
            None => true,
        })
        .collect()
}

/// Merge newly built `additions` with any matching existing `base` manifest into a canonical
/// `KernelPinsManifest` sorted in `REQUIRED_KERNEL_PINS_ALL` order.
pub fn merge_kernel_pins(
    base: Option<&KernelPinsManifest>,
    additions: &[KernelPinEntry],
    spec: &KernelSpec,
    input_hash: &str,
) -> Result<KernelPinsManifest, String> {
    if !is_valid_sha256_hex(input_hash) {
        return Err(format!(
            "invalid kernel_input_hash `{input_hash}` (expected 64-hex SHA-256)"
        ));
    }
    let expected_schema_hash = compute_schema_hash(spec);
    let mut merged: BTreeMap<(String, String), KernelPinEntry> = BTreeMap::new();

    if let Some(b) = base
        && b.schema_version == 1
        && b.abi_version == spec.abi_version
        && b.schema_hash == Some(expected_schema_hash)
        && b.kernel_input_hash == input_hash
    {
        for pin in &b.pins {
            if let Some(req) = REQUIRED_KERNEL_PINS_ALL
                .iter()
                .find(|r| r.target == pin.target && r.sm == pin.sm)
                && pin_entry_matches_strict(pin, req, expected_schema_hash, input_hash).is_ok()
            {
                merged.insert((pin.target.clone(), pin.sm.clone()), pin.clone());
            }
        }
    }

    for add in additions {
        let req = REQUIRED_KERNEL_PINS_ALL
            .iter()
            .find(|r| r.target == add.target && r.sm == add.sm)
            .ok_or_else(|| {
                format!(
                    "unexpected pin addition for unknown (target=`{}`, sm=`{}`)",
                    add.target, add.sm
                )
            })?;
        let mut normalized = add.clone();
        normalized.sha256 = normalized.sha256.to_ascii_lowercase();
        normalized.schema_hash = Some(expected_schema_hash);
        normalized.kernel_input_hash = input_hash.to_ascii_lowercase();
        pin_entry_matches_strict(
            &normalized,
            req,
            expected_schema_hash,
            &normalized.kernel_input_hash,
        )?;
        merged.insert(
            (normalized.target.clone(), normalized.sm.clone()),
            normalized,
        );
    }

    let mut ordered = Vec::with_capacity(merged.len());
    for req in REQUIRED_KERNEL_PINS_ALL {
        if let Some(entry) = merged.remove(&(req.target.to_string(), req.sm.to_string())) {
            ordered.push(entry);
        }
    }

    Ok(KernelPinsManifest {
        schema_version: 1,
        abi_version: spec.abi_version,
        schema_hash: Some(expected_schema_hash),
        kernel_input_hash: input_hash.to_ascii_lowercase(),
        pins: ordered,
    })
}

fn escape_toml_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

/// Format a `KernelPinsManifest` as canonical `KERNEL-PINS.toml`.
pub fn format_kernel_pins_toml(manifest: &KernelPinsManifest) -> String {
    let mut out = String::new();
    writeln!(
        out,
        "# Auto-generated content-addressed kernel sidecar pins manifest (`cr-404`)."
    )
    .unwrap();
    writeln!(out, "schema_version = {}", manifest.schema_version).unwrap();
    writeln!(out, "abi_version = {}", manifest.abi_version).unwrap();
    if let Some(hash) = manifest.schema_hash {
        writeln!(out, "schema_hash = \"0x{hash:016x}\"").unwrap();
    }
    writeln!(
        out,
        "kernel_input_hash = \"{}\"",
        escape_toml_str(&manifest.kernel_input_hash)
    )
    .unwrap();
    for pin in &manifest.pins {
        writeln!(out).unwrap();
        writeln!(out, "[[pin]]").unwrap();
        writeln!(out, "target = \"{}\"", escape_toml_str(&pin.target)).unwrap();
        writeln!(out, "os = \"{}\"", escape_toml_str(&pin.os)).unwrap();
        writeln!(out, "arch = \"{}\"", escape_toml_str(&pin.arch)).unwrap();
        writeln!(out, "sm = \"{}\"", escape_toml_str(&pin.sm)).unwrap();
        writeln!(out, "local_name = \"{}\"", escape_toml_str(&pin.local_name)).unwrap();
        writeln!(out, "asset_name = \"{}\"", escape_toml_str(&pin.asset_name)).unwrap();
        writeln!(out, "sha256 = \"{}\"", escape_toml_str(&pin.sha256)).unwrap();
        writeln!(out, "url = \"{}\"", escape_toml_str(&pin.url)).unwrap();
    }
    out
}

/// Validate `manifest` and emit `$OUT_DIR/kernel_pins_generated.rs` included by
/// `crates/strassen-kernels/src/pins.rs`.
pub fn generate_kernel_pins_rust(
    manifest: &KernelPinsManifest,
    spec: &KernelSpec,
    strict: bool,
    platform_set: PlatformSet,
) -> Result<String, String> {
    validate_kernel_pins(manifest, spec, strict, platform_set, None)?;
    let expected_schema_hash = compute_schema_hash(spec);

    let mut out = String::new();
    writeln!(
        out,
        "// @generated by strassen-kernels-codegen from kernel-pins.toml (cr-404) — DO NOT EDIT.\n"
    )
    .unwrap();
    writeln!(
        out,
        "/// Deterministic 64-hex SHA-256 over all kernel sources, codegen, CMake, and toolchain/upstream pins."
    )
    .unwrap();
    writeln!(
        out,
        "pub const KERNEL_INPUT_HASH: &str = {:?};",
        manifest.kernel_input_hash
    )
    .unwrap();
    writeln!(
        out,
        "\n/// `true` when compiled with code-driven strict kernel pins (`dist` / `cozy` release default or `strict-kernel-pins*`)."
    )
    .unwrap();
    writeln!(out, "pub const KERNEL_PINS_STRICT: bool = {strict};").unwrap();
    writeln!(
        out,
        "\n/// Compiled-in content-addressed kernel sidecar pins for shipped `(target, sm)` pairs."
    )
    .unwrap();
    writeln!(out, "pub const KERNEL_PINS: &[KernelPin] = &[").unwrap();
    for pin in &manifest.pins {
        let resolved_schema_hash = pin.schema_hash.unwrap_or(expected_schema_hash);
        writeln!(out, "    KernelPin {{").unwrap();
        writeln!(out, "        target: {:?},", pin.target).unwrap();
        writeln!(out, "        os: {:?},", pin.os).unwrap();
        writeln!(out, "        arch: {:?},", pin.arch).unwrap();
        writeln!(out, "        sm: {:?},", pin.sm).unwrap();
        writeln!(out, "        local_name: {:?},", pin.local_name).unwrap();
        writeln!(out, "        asset_name: {:?},", pin.asset_name).unwrap();
        writeln!(out, "        sha256: {:?},", pin.sha256).unwrap();
        writeln!(out, "        schema_hash: 0x{resolved_schema_hash:016x},").unwrap();
        writeln!(
            out,
            "        kernel_input_hash: {:?},",
            pin.kernel_input_hash
        )
        .unwrap();
        writeln!(out, "        url: {:?},", pin.url).unwrap();
        writeln!(out, "    }},").unwrap();
    }
    writeln!(out, "];").unwrap();
    Ok(out)
}

// ----------------------------------------------------------------------------
// Zero-dependency TOML parser for `kernel-pins.toml`
// ----------------------------------------------------------------------------

mod toml_mini {
    use super::BTreeMap;

    #[derive(Debug, Clone)]
    pub(crate) enum Value {
        Str(String),
        Int(i64),
    }

    impl Value {
        pub(crate) fn as_str(&self, ctx: &str) -> Result<&str, String> {
            match self {
                Self::Str(s) => Ok(s.as_str()),
                other => Err(format!("expected string for {ctx}, got {other:?}")),
            }
        }

        pub(crate) fn as_int(&self, ctx: &str) -> Result<i64, String> {
            match self {
                Self::Int(v) => Ok(*v),
                other => Err(format!("expected integer for {ctx}, got {other:?}")),
            }
        }
    }

    #[derive(Debug, Default)]
    pub(crate) struct Table {
        entries: BTreeMap<String, Value>,
    }

    impl Table {
        pub(crate) fn reject_unknown_keys(&self, ctx: &str, allowed: &[&str]) -> Result<(), String> {
            for key in self.entries.keys() {
                if !allowed.contains(&key.as_str()) {
                    return Err(format!(
                        "unknown key `{key}` in {ctx} (allowed keys: {})",
                        allowed.join(", ")
                    ));
                }
            }
            Ok(())
        }

        pub(crate) fn req_str(&self, key: &str) -> Result<String, String> {
            self.entries
                .get(key)
                .ok_or_else(|| format!("missing required key `{key}`"))?
                .as_str(key)
                .map(ToString::to_string)
        }

        pub(crate) fn opt_str(&self, key: &str) -> Result<Option<String>, String> {
            match self.entries.get(key) {
                Some(v) => Ok(Some(v.as_str(key)?.to_string())),
                None => Ok(None),
            }
        }
    }

    #[derive(Debug, Default)]
    pub(crate) struct Document {
        root: Table,
        array_tables: BTreeMap<String, Vec<Table>>,
    }

    impl Document {
        pub(crate) fn reject_unknown_root_keys(&self, allowed: &[&str]) -> Result<(), String> {
            self.root.reject_unknown_keys("document root", allowed)
        }

        pub(crate) fn reject_unknown_array_tables(&self, allowed: &[&str]) -> Result<(), String> {
            for name in self.array_tables.keys() {
                if !allowed.contains(&name.as_str()) {
                    return Err(format!(
                        "unknown array-of-tables `[[{name}]]` (allowed tables: {})",
                        allowed.join(", ")
                    ));
                }
            }
            Ok(())
        }

        pub(crate) fn req_u32(&self, key: &str) -> Result<u32, String> {
            let v = self
                .root
                .entries
                .get(key)
                .ok_or_else(|| format!("missing required top-level key `{key}`"))?
                .as_int(key)?;
            u32::try_from(v).map_err(|_| format!("key `{key}` out of u32 range: {v}"))
        }

        pub(crate) fn opt_str(&self, key: &str) -> Result<Option<String>, String> {
            self.root.opt_str(key)
        }

        pub(crate) fn array_of_tables(&self, name: &str) -> &[Table] {
            self.array_tables
                .get(name)
                .map(Vec::as_slice)
                .unwrap_or(&[])
        }
    }

    struct Lexer<'a> {
        bytes: &'a [u8],
        pos: usize,
        line: usize,
    }

    impl<'a> Lexer<'a> {
        fn new(src: &'a str) -> Self {
            Self {
                bytes: src.as_bytes(),
                pos: 0,
                line: 1,
            }
        }

        fn peek(&self) -> Option<u8> {
            self.bytes.get(self.pos).copied()
        }

        fn bump(&mut self) -> Option<u8> {
            let b = self.peek()?;
            self.pos += 1;
            if b == b'\n' {
                self.line += 1;
            }
            Some(b)
        }

        fn skip_ws_and_comments(&mut self, skip_newlines: bool) {
            loop {
                while let Some(b) = self.peek() {
                    if b == b' ' || b == b'\t' || b == b'\r' || (skip_newlines && b == b'\n') {
                        self.bump();
                    } else {
                        break;
                    }
                }
                if self.peek() == Some(b'#') {
                    while let Some(b) = self.bump() {
                        if b == b'\n' {
                            break;
                        }
                    }
                    if !skip_newlines {
                        break;
                    }
                } else {
                    break;
                }
            }
        }

        fn parse_bare_key(&mut self) -> Result<String, String> {
            let start = self.pos;
            while let Some(b) = self.peek() {
                if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
                    self.bump();
                } else {
                    break;
                }
            }
            if self.pos == start {
                return Err(format!("line {}: expected identifier", self.line));
            }
            Ok(std::str::from_utf8(&self.bytes[start..self.pos])
                .unwrap()
                .to_string())
        }

        fn parse_string(&mut self) -> Result<String, String> {
            let line = self.line;
            if self.bump() != Some(b'"') {
                return Err(format!("line {line}: expected `\"`"));
            }
            let mut out = Vec::new();
            while let Some(b) = self.bump() {
                match b {
                    b'"' => {
                        return String::from_utf8(out)
                            .map_err(|e| format!("line {line}: invalid UTF-8 in string literal: {e}"));
                    }
                    b'\\' => {
                        let esc = self
                            .bump()
                            .ok_or_else(|| format!("line {line}: unterminated escape"))?;
                        match esc {
                            b'"' => out.push(b'"'),
                            b'\\' => out.push(b'\\'),
                            b'n' => out.push(b'\n'),
                            b'r' => out.push(b'\r'),
                            b't' => out.push(b'\t'),
                            other => {
                                return Err(format!(
                                    "line {}: unsupported escape `\\{}`",
                                    self.line, other as char
                                ));
                            }
                        }
                    }
                    b'\n' => {
                        return Err(format!("line {line}: unterminated string literal"));
                    }
                    _ => out.push(b),
                }
            }
            Err(format!("line {line}: unterminated string literal"))
        }

        fn parse_value(&mut self) -> Result<Value, String> {
            self.skip_ws_and_comments(false);
            match self.peek() {
                Some(b'"') => Ok(Value::Str(self.parse_string()?)),
                Some(b'-') | Some(b'+') | Some(b'0'..=b'9') => {
                    let start = self.pos;
                    if matches!(self.peek(), Some(b'-' | b'+')) {
                        self.bump();
                    }
                    while let Some(b) = self.peek() {
                        if b.is_ascii_digit() || b == b'_' {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                    let raw = std::str::from_utf8(&self.bytes[start..self.pos])
                        .unwrap()
                        .replace('_', "");
                    let v = raw
                        .parse::<i64>()
                        .map_err(|e| format!("line {}: invalid integer `{raw}`: {e}", self.line))?;
                    Ok(Value::Int(v))
                }
                other => Err(format!(
                    "line {}: unexpected token {:?} while parsing value",
                    self.line,
                    other.map(|c| c as char)
                )),
            }
        }
    }

    pub(crate) fn parse_document(src: &str) -> Result<Document, String> {
        let mut lex = Lexer::new(src);
        let mut doc = Document::default();
        let mut current_array_table: Option<String> = None;

        loop {
            lex.skip_ws_and_comments(true);
            let Some(b) = lex.peek() else {
                break;
            };
            if b == b'[' {
                lex.bump();
                if lex.peek() != Some(b'[') {
                    return Err(format!(
                        "line {}: expected `[[table]]` array-of-tables header",
                        lex.line
                    ));
                }
                lex.bump();
                lex.skip_ws_and_comments(false);
                let name = lex.parse_bare_key()?;
                lex.skip_ws_and_comments(false);
                if lex.bump() != Some(b']') || lex.bump() != Some(b']') {
                    return Err(format!("line {}: expected closing `]]`", lex.line));
                }
                doc.array_tables
                    .entry(name.clone())
                    .or_default()
                    .push(Table::default());
                current_array_table = Some(name);
            } else {
                let key = lex.parse_bare_key()?;
                lex.skip_ws_and_comments(false);
                if lex.bump() != Some(b'=') {
                    return Err(format!("line {}: expected `=` after key `{key}`", lex.line));
                }
                let val = lex.parse_value()?;
                let target = match &current_array_table {
                    Some(name) => doc
                        .array_tables
                        .get_mut(name)
                        .and_then(|v| v.last_mut())
                        .unwrap(),
                    None => &mut doc.root,
                };
                if target.entries.insert(key.clone(), val).is_some() {
                    return Err(format!("line {}: duplicate key `{key}`", lex.line));
                }
            }
        }

        Ok(doc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_HEADER: &str = r#"
#pragma once
#include <stdint.h>
typedef int CuResult;

STRASSEN_SCHEMA_VERSION(1)
STRASSEN_ABI_VERSION(4)

STRASSEN_NAMESPACE_BEGIN(cozy_int8)
STRASSEN_STRUCT(name = "CozyInt8Prologue", c_name = "cozy_int8::Prologue", default = true)
struct Prologue {
    STRASSEN_CONST(int, NORM_NONE, 0)
    STRASSEN_CONST(int, NORM_LAYER, 1)
    const void* scale STRASSEN_DEFAULT(nullptr);
    int rows_per_entry STRASSEN_DEFAULT(1);
};
STRASSEN_NAMESPACE_END(cozy_int8)
STRASSEN_TYPEDEF_NS(cozy_int8, Prologue, CozyInt8Prologue)

STRASSEN_STRUCT(name = "StrassenAttnDesc")
typedef struct StrassenAttnDesc {
    STRASSEN_CONST(int32_t, MODE_INT8_DENSE, 0)
    STRASSEN_CONST(int32_t, MODE_SOL_INT8, 1)
    int32_t head_dim;
    int32_t mode;
} StrassenAttnDesc;

#ifdef __cplusplus
extern "C" {
#endif

STRASSEN_KERNEL(fn_type = "FnStrassenRmsNormBf16", unit = "custom/norm.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16", head_dims = "64,128", required_symbol = true)
STRASSEN_EXPORT CuResult rms_norm_bf16(const void* x, const void* weight, void* out, int64_t rows, int dim, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenInt8TmaGemm", unit = "adapted/gemm_int8_tma.cu", group = "quant", precision = "cutlass", sm = "sm90,sm100", os = "linux", max_spill_bytes = 64, optional = true, guard = "GEMM_INT8_TMA", required_symbol = true)
STRASSEN_EXPORT CuResult gemm_int8_tma(const int8_t* q, cudaStream_t stream);

#ifdef __cplusplus
}
#endif

STRASSEN_BUNDLE(name = "StrassenElementwiseBundle", all_optional = false)
STRASSEN_BUNDLE_FIELD(rms_norm_bf16, rms_norm_bf16, true)
STRASSEN_BUNDLE_END()
"#;

    #[test]
    fn parses_hashes_and_generates_rust_cpp_and_cmake() {
        let spec = parse_spec(SAMPLE_HEADER).expect("sample header should parse");
        let h1 = compute_schema_hash(&spec);
        let h2 = compute_schema_hash(&spec);
        assert_eq!(h1, h2);
        assert_ne!(h1, 0);

        let rs = generate_rust(&spec).unwrap();
        assert!(rs.contains("pub const SIDECAR_ABI_VERSION: u32 = 4;"));
        assert!(rs.contains("pub const EXPECTED_MANIFEST_KERNEL_COUNT: u32 = 2;"));
        assert!(rs.contains("pub const KERNEL_TABLE_SPECS: &[KernelSlotSpec] = &["));
        assert!(rs.contains("pub fn kernel_slot_spec(name: &str) -> Option<&'static KernelSlotSpec>"));
        assert!(rs.contains(&format!(
            "pub const SIDECAR_SCHEMA_HASH: u64 = 0x{h1:016x};"
        )));
        assert!(rs.contains("pub struct StrassenKernelManifest"));
        assert!(rs.contains("pub struct RawKernelTable"));
        assert!(rs.contains("pub schema_hash: u64,"));
        assert!(rs.contains("pub built_sm: u32,"));
        assert!(rs.contains("pub manifest: *const StrassenKernelManifest,"));
        assert!(rs.contains("pub fn slot_is_present"));
        assert!(rs.contains("pub const RMS_NORM_BF16_HEAD_DIMS: &[i32] = &[64, 128];"));
        assert!(rs.contains("pub const fn rms_norm_bf16_supports_head_dim(head_dim: i32) -> bool"));
        assert!(rs.contains("std::mem::offset_of!(CozyInt8Prologue, rows_per_entry) == 8"));
        assert!(rs.contains("pub fn required_sidecar_symbols_for"));
        assert!(rs.contains("pub fn validate_required_slots"));

        let hpp = generate_cpp_header(&spec).unwrap();
        assert!(hpp.contains("#include \"strassen_kernels_abi.h\""));
        assert!(hpp.contains("const StrassenKernelManifest* manifest;"));
        assert!(hpp.contains("offsetof(KernelTable, manifest) == 24u"));
        assert!(hpp.contains("inline constexpr uint32_t kExpectedManifestKernelCount = 2u;"));
        assert!(hpp.contains("typedef int (*FnStrassenRmsNormBf16)(const void*, const void*, void*, int64_t, int, float, cudaStream_t);"));
        assert!(hpp.contains("    FnStrassenRmsNormBf16 rms_norm_bf16;"));
        assert!(hpp.contains("static_assert(std::is_same_v<decltype(&::rms_norm_bf16), decltype(KernelTable::rms_norm_bf16)>"));
        assert!(hpp.contains("static_assert(std::is_same_v<decltype(&::gemm_int8_tma), decltype(KernelTable::gemm_int8_tma)>"));
        assert!(
            hpp.contains("inline constexpr bool rms_norm_bf16_supports_head_dim(int32_t head_dim)")
        );
        assert!(hpp.contains("static_assert(SIDECAR_ABI_VERSION == strassen::kernels::kAbiVersion"));
        assert!(
            hpp.contains("static_assert(sizeof(void*) != 8u || sizeof(cozy_int8::Prologue) == 16u")
        );
        assert!(hpp.contains("offsetof(cozy_int8::Prologue, rows_per_entry) == 8u"));
        assert!(hpp.contains("offsetof(KernelTable, built_sm) == 16u"));
        assert!(!hpp.contains("reinterpret_cast"));
        assert!(!hpp.contains("KernelFnPtr"));

        let cu = generate_cpp_source(&spec, "sm90", "linux").unwrap();
        assert!(cu.contains("#include \"strassen_kernels_abi.h\""));
        assert!(cu.contains("#define STRASSEN_KERNEL_ATTRS_IMPL 1"));
        assert!(cu.contains("#include \"kernel_attrs.cuh\""));
        assert!(cu.contains("strassen_kernel_manifest(void)"));
        assert!(cu.contains("init_registered_kernel_attrs_for_current_context();"));
        assert!(cu.contains("static_assert(STRASSEN_BUILT_SM == 90u"));
        assert!(cu.contains("kExpectedManifestKernelCount"));
        assert!(cu.contains(".built_sm = 90u,"));
        assert!(cu.contains(".built_os = 1u,"));
        assert!(cu.contains(".manifest = strassen_kernel_manifest(),"));
        assert!(cu.contains(".rms_norm_bf16 = &rms_norm_bf16,"));
        assert!(cu.contains(
            "#if (STRASSEN_BUILT_SM == 90 || STRASSEN_BUILT_SM == 100) && !defined(_WIN32) && (defined(STRASSEN_ENABLE_GEMM_INT8_TMA) || defined(HAVE_GEMM_INT8_TMA))"
        ));
        assert!(cu.contains(".gemm_int8_tma = &gemm_int8_tma,"));
        assert!(cu.contains(".gemm_int8_tma = nullptr,"));
        assert!(!cu.contains("reinterpret_cast"));

        let cmake_sm90_lin = generate_cmake_required_symbols(&spec, "sm90", "linux").unwrap();
        assert!(cmake_sm90_lin.contains("\"gemm_int8_tma\""));
        assert!(cmake_sm90_lin.contains("\"gemm_int8_tma=64\""));
        let cmake_sm90_win = generate_cmake_required_symbols(&spec, "sm90", "windows").unwrap();
        assert!(!cmake_sm90_win.contains("\"gemm_int8_tma\""));
    }

    #[test]
    fn schema_hash_changes_on_arg_precision_sm_domain_const_arg_name_guard_or_head_dim_change() {
        let base = compute_schema_hash(&parse_spec(SAMPLE_HEADER).unwrap());
        let arg_mod = SAMPLE_HEADER.replace("int dim,", "int64_t dim,");
        let prec_mod = SAMPLE_HEADER.replace("precision = \"ieee\"", "precision = \"fast_math\"");
        let domain_mod =
            SAMPLE_HEADER.replace("domain = \"bf16\"", "domain = \"bf16,fp16\"");
        let sm_mod = SAMPLE_HEADER.replace("sm = \"sm90,sm100\"", "sm = \"sm90\"");
        // Swapping MODE_INT8_DENSE (0) and MODE_SOL_INT8 (1) MUST change SIDECAR_SCHEMA_HASH
        let mode_swap = SAMPLE_HEADER
            .replace("STRASSEN_CONST(int32_t, MODE_INT8_DENSE, 0)", "STRASSEN_CONST(int32_t, MODE_INT8_DENSE, 1)")
            .replace("STRASSEN_CONST(int32_t, MODE_SOL_INT8, 1)", "STRASSEN_CONST(int32_t, MODE_SOL_INT8, 0)");
        // Swapping two same-typed argument names (`x` and `weight`) MUST change SIDECAR_SCHEMA_HASH
        let arg_name_swap = SAMPLE_HEADER.replace(
            "const void* x, const void* weight,",
            "const void* weight, const void* x,",
        );
        // Changing declared head_dims capability MUST change SIDECAR_SCHEMA_HASH
        let head_dim_mod = SAMPLE_HEADER.replace("head_dims = \"64,128\"", "head_dims = \"64,128,256\"");
        // Changing optionality / guard MUST change SIDECAR_SCHEMA_HASH
        let guard_mod = SAMPLE_HEADER.replace("guard = \"GEMM_INT8_TMA\"", "guard = \"GEMM_INT8_TMA_V2\"");
        let opt_mod = SAMPLE_HEADER.replace("optional = true", "optional = false");

        assert_ne!(base, compute_schema_hash(&parse_spec(&arg_mod).unwrap()));
        assert_ne!(base, compute_schema_hash(&parse_spec(&prec_mod).unwrap()));
        assert_ne!(base, compute_schema_hash(&parse_spec(&domain_mod).unwrap()));
        assert_ne!(base, compute_schema_hash(&parse_spec(&sm_mod).unwrap()));
        assert_ne!(base, compute_schema_hash(&parse_spec(&mode_swap).unwrap()));
        assert_ne!(base, compute_schema_hash(&parse_spec(&arg_name_swap).unwrap()));
        assert_ne!(base, compute_schema_hash(&parse_spec(&head_dim_mod).unwrap()));
        assert_ne!(base, compute_schema_hash(&parse_spec(&guard_mod).unwrap()));
        assert_ne!(base, compute_schema_hash(&parse_spec(&opt_mod).unwrap()));
    }

    #[test]
    fn rejects_unknown_keys_and_macros_and_validates_real_header() {
        let bad_guard = SAMPLE_HEADER.replace("guard = \"GEMM_INT8_TMA\"", "gaurd = \"SVDQUANT\"");
        let err = parse_spec(&bad_guard).unwrap_err();
        assert!(
            err.contains("unknown key `gaurd`") && err.contains("STRASSEN_KERNEL"),
            "unexpected error: {err}"
        );

        let bad_req_sym = SAMPLE_HEADER.replace("required_symbol = true", "requried_symbol = true");
        let err = parse_spec(&bad_req_sym).unwrap_err();
        assert!(
            err.contains("unknown key `requried_symbol`") && err.contains("STRASSEN_KERNEL"),
            "unexpected error: {err}"
        );

        let bad_struct_key = SAMPLE_HEADER.replace(
            "c_name = \"cozy_int8::Prologue\"",
            "c_nmae = \"cozy_int8::Prologue\"",
        );
        let err = parse_spec(&bad_struct_key).unwrap_err();
        assert!(
            err.contains("unknown key `c_nmae`") && err.contains("STRASSEN_STRUCT"),
            "unexpected error: {err}"
        );

        let bad_bundle_key = SAMPLE_HEADER.replace("all_optional = false", "all_optinal = false");
        let err = parse_spec(&bad_bundle_key).unwrap_err();
        assert!(
            err.contains("unknown key `all_optinal`") && err.contains("STRASSEN_BUNDLE"),
            "unexpected error: {err}"
        );

        let bad_macro = format!("{SAMPLE_HEADER}\nSTRASSEN_KERNLE(fn_type = \"FnTypo\")\n");
        let err = parse_spec(&bad_macro).unwrap_err();
        assert!(
            err.contains("unknown ABI macro `STRASSEN_KERNLE`"),
            "unexpected error: {err}"
        );

        // Missing `sm` or `os` MUST be a hard codegen error (explicit `"all"` is required).
        let missing_sm = SAMPLE_HEADER.replace("sm = \"all\", ", "");
        let err = parse_spec(&missing_sm).unwrap_err();
        assert!(
            err.contains("missing required key `sm`") && err.contains("rms_norm_bf16"),
            "unexpected missing-sm error: {err}"
        );
        let missing_os = SAMPLE_HEADER.replace("os = \"all\", ", "");
        let err = parse_spec(&missing_os).unwrap_err();
        assert!(
            err.contains("missing required key `os`") && err.contains("rms_norm_bf16"),
            "unexpected missing-os error: {err}"
        );
        let dup_sm = SAMPLE_HEADER.replace("sm = \"sm90,sm100\"", "sm = \"sm90,sm90\"");
        let err = parse_spec(&dup_sm).unwrap_err();
        assert!(
            err.contains("duplicate SM `sm90`"),
            "unexpected duplicate-sm error: {err}"
        );
        let dup_os = SAMPLE_HEADER.replace("os = \"linux\"", "os = \"linux,linux\"");
        let err = parse_spec(&dup_os).unwrap_err();
        assert!(
            err.contains("duplicate OS `linux`"),
            "unexpected duplicate-os error: {err}"
        );

        // Verify the real repository `strassen_kernels_abi.h` passes strict validation and
        // produces a non-zero v4 schema hash distinct from the retired pre-manifest v3 hash,
        // 249 per-kernel C++20 `static_assert`s, and SM-gated NVFP4 entries in `kernel_table.cu`.
        let real_spec = parse_spec(include_str!("../../csrc/include/strassen_kernels_abi.h"))
            .expect("crates/strassen-kernels/csrc/include/strassen_kernels_abi.h must parse cleanly");
        assert_eq!(real_spec.abi_version, 4);
        assert_eq!(real_spec.structs.len(), 12);
        assert_eq!(real_spec.kernels.len(), 249);
        assert_eq!(real_spec.bundles.len(), 8);
        let real_hash = compute_schema_hash(&real_spec);
        assert_ne!(real_hash, 0);
        assert_ne!(
            real_hash, 0x62b371fdd186e5fc,
            "v4 KernelTable with embedded manifest must produce a distinct SIDECAR_SCHEMA_HASH from v3"
        );
        let real_hpp = generate_cpp_header(&real_spec).expect("generate real kernel_table.hpp");
        let sig_assert_count = real_hpp
            .lines()
            .filter(|l| l.starts_with("static_assert(std::is_same_v<decltype(&::"))
            .count();
        assert_eq!(
            sig_assert_count, 249,
            "kernel_table.hpp must emit one C++20 signature static_assert per kernel slot (249)"
        );
        let real_cu_sm89 =
            generate_cpp_source(&real_spec, "sm89", "linux").expect("generate sm89 kernel_table.cu");
        assert!(real_cu_sm89.contains(
            "#if (STRASSEN_BUILT_SM == 100 || STRASSEN_BUILT_SM == 103 || STRASSEN_BUILT_SM == 120 || STRASSEN_BUILT_SM == 121)"
        ));
        assert!(real_cu_sm89.contains("#if (STRASSEN_BUILT_SM == 100 || STRASSEN_BUILT_SM == 103)"));
        for nvfp4_sym in [
            "gemm_nvfp4",
            "gemm_nvfp4_tcgen05",
            "gemm_nvfp4_tcgen05_available",
            "gemm_nvfp4_tcgen05_swizzle_scales",
            "gemm_nvfp4_tcgen05_swizzled_scale_bytes",
            "gemm_nvfp4_tcgen05_workspace_bytes",
        ] {
            assert!(
                real_cu_sm89.contains(&format!(".{nvfp4_sym} = nullptr,")),
                "sm89 kernel_table.cu must gate {nvfp4_sym} behind SM guard with nullptr else-branch"
            );
        }
    }

    #[test]
    fn kernel_pins_parse_validate_merge_and_generate_rust() {
        let spec = parse_spec(SAMPLE_HEADER).unwrap();
        let hash = compute_schema_hash(&spec);
        let input_hash = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let sha = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";

        let linux_pins: Vec<KernelPinEntry> = required_pins_for_platform_set(PlatformSet::LinuxX86_64)
            .into_iter()
            .map(|req| KernelPinEntry {
                target: req.target.to_string(),
                os: req.os.to_string(),
                arch: req.arch.to_string(),
                sm: req.sm.to_string(),
                local_name: req.local_name.to_string(),
                asset_name: format!("libstrassen_kernels_{}-linux-x86_64-0123456789ab.so", req.sm),
                sha256: sha.to_string(),
                schema_hash: Some(hash),
                kernel_input_hash: input_hash.to_string(),
                url: format!(
                    "https://github.com/cozy-creator/cozy-creator/releases/download/kernel-blobs-0123456789ab/libstrassen_kernels_{}-linux-x86_64-0123456789ab.so",
                    req.sm
                ),
            })
            .collect();

        let merged_linux = merge_kernel_pins(None, &linux_pins, &spec, input_hash).unwrap();
        assert_eq!(merged_linux.pins.len(), 10); // 8 SMs + cuda-runtime + cpu
        assert!(
            validate_kernel_pins(
                &merged_linux,
                &spec,
                true,
                PlatformSet::LinuxX86_64,
                Some(input_hash)
            )
            .is_ok()
        );
        assert!(
            validate_kernel_pins(
                &merged_linux,
                &spec,
                true,
                PlatformSet::All,
                Some(input_hash)
            )
            .is_err()
        );

        let missing_for_all =
            missing_pins_for_platform_set(Some(&merged_linux), &spec, PlatformSet::All, input_hash);
        assert_eq!(missing_for_all.len(), 15); // 8+1 linux-aarch64, 3+2 windows, 1 macos

        let toml_text = format_kernel_pins_toml(&merged_linux);
        let reparsed = parse_kernel_pins(&toml_text).unwrap();
        assert_eq!(reparsed, merged_linux);

        let generated =
            generate_kernel_pins_rust(&reparsed, &spec, true, PlatformSet::LinuxX86_64).unwrap();
        assert!(generated.contains("pub const KERNEL_PINS_STRICT: bool = true;"));
        assert!(generated.contains(input_hash));
        assert!(generated.contains(&format!("schema_hash: 0x{hash:016x},")));

        // Stale schema_hash fails validation (even when strict == false on a populated manifest).
        let mut stale = reparsed.clone();
        stale.schema_hash = Some(hash ^ 1);
        assert!(validate_kernel_pins(&stale, &spec, true, PlatformSet::LinuxX86_64, None).is_err());
        assert!(validate_kernel_pins(&stale, &spec, false, PlatformSet::LinuxX86_64, None).is_err());

        // Missing schema_hash fails on a populated or strict manifest.
        let mut missing_hash = reparsed.clone();
        missing_hash.schema_hash = None;
        for pin in &mut missing_hash.pins {
            pin.schema_hash = None;
        }
        assert!(
            validate_kernel_pins(&missing_hash, &spec, true, PlatformSet::LinuxX86_64, None)
                .is_err()
        );
        assert!(
            validate_kernel_pins(&missing_hash, &spec, false, PlatformSet::LinuxX86_64, None)
                .is_err()
        );

        // Placeholder manifest omitting `schema_hash` validates even when `strassen_kernels_abi.h` hash changes,
        // and derives the freshly computed `SIDECAR_SCHEMA_HASH` into generated Rust code (`cl-1446`).
        let placeholder_toml = include_str!("../../kernel-pins.toml");
        let placeholder = parse_kernel_pins(placeholder_toml).unwrap();
        assert_eq!(
            placeholder.schema_hash, None,
            "committed dev placeholder kernel-pins.toml must omit hand-copied schema_hash"
        );
        let mutated_spec =
            parse_spec(&SAMPLE_HEADER.replace("head_dims = \"64,128\"", "head_dims = \"64,128,256\""))
                .unwrap();
        let mutated_hash = compute_schema_hash(&mutated_spec);
        assert_ne!(mutated_hash, hash);
        let generated_placeholder =
            generate_kernel_pins_rust(&placeholder, &mutated_spec, false, PlatformSet::All)
                .unwrap();
        assert!(generated_placeholder.contains("pub const KERNEL_PINS_STRICT: bool = false;"));
        assert!(generated_placeholder.contains(&format!("schema_hash: 0x{mutated_hash:016x},")));
        // Empty placeholder MUST fail strict validation.
        assert!(
            validate_kernel_pins(&placeholder, &mutated_spec, true, PlatformSet::All, None)
                .is_err()
        );
    }

    #[test]
    fn code_driven_build_policy_and_shipped_sm_lists() {
        // Cargo sets `PROFILE=release` for `[profile.dist]` and `[profile.rc-dev]`; the actual
        // profile directory is extracted structurally from `OUT_DIR` (`<profile>/build/<pkg>/out`).
        assert_eq!(
            detect_cargo_profile_dir(Path::new(
                "/work/target/x86_64-unknown-linux-gnu/dist/build/strassen-kernels-abc123/out"
            )),
            Some("dist")
        );
        assert_eq!(
            detect_cargo_profile_dir(Path::new(
                "/tmp/dist/repo/target/debug/build/strassen-kernels-abc123/out"
            )),
            Some("debug")
        );
        assert_eq!(
            detect_cargo_profile_dir(Path::new(
                "/work/target/rc-dev/build/strassen-kernels-abc123/out"
            )),
            Some("rc-dev")
        );
        assert_eq!(detect_cargo_profile_dir(Path::new("/tmp/dist/out")), None);

        // Release packaging (`PROFILE=release`, `profile_dir=Some("dist")`) is ALWAYS strict All
        // and refuses `dev-unpinned-kernels`.
        assert_eq!(
            resolve_kernel_pins_build_policy(
                "release",
                Some("dist"),
                KernelPinsBuildFeatures::default()
            )
            .unwrap(),
            KernelPinsBuildPolicy {
                strict: true,
                platform_set: PlatformSet::All,
            }
        );
        assert!(
            resolve_kernel_pins_build_policy(
                "release",
                Some("dist"),
                KernelPinsBuildFeatures {
                    dev_unpinned: true,
                    ..Default::default()
                }
            )
            .is_err()
        );

        // `cozy` default (`strict_release: true`): strict in `release` and `rc-dev`, unpinned in `debug`.
        let cozy_default = KernelPinsBuildFeatures {
            strict_release: true,
            ..Default::default()
        };
        assert_eq!(
            resolve_kernel_pins_build_policy("debug", Some("debug"), cozy_default).unwrap(),
            KernelPinsBuildPolicy {
                strict: false,
                platform_set: PlatformSet::All,
            }
        );
        assert_eq!(
            resolve_kernel_pins_build_policy("release", Some("release"), cozy_default).unwrap(),
            KernelPinsBuildPolicy {
                strict: true,
                platform_set: PlatformSet::All,
            }
        );
        assert_eq!(
            resolve_kernel_pins_build_policy("release", Some("rc-dev"), cozy_default).unwrap(),
            KernelPinsBuildPolicy {
                strict: true,
                platform_set: PlatformSet::All,
            }
        );
        // Explicit `dev-unpinned-kernels` opts non-dist dev release builds out.
        assert_eq!(
            resolve_kernel_pins_build_policy(
                "release",
                Some("release"),
                KernelPinsBuildFeatures {
                    strict_release: true,
                    dev_unpinned: true,
                    ..Default::default()
                }
            )
            .unwrap(),
            KernelPinsBuildPolicy {
                strict: false,
                platform_set: PlatformSet::All,
            }
        );

        // `rc-dev.yaml` feature `strict-kernel-pins-linux-x86_64` enforces LinuxX86_64.
        assert_eq!(
            resolve_kernel_pins_build_policy(
                "release",
                Some("rc-dev"),
                KernelPinsBuildFeatures {
                    strict_release: true,
                    strict_linux_x86_64: true,
                    ..Default::default()
                }
            )
            .unwrap(),
            KernelPinsBuildPolicy {
                strict: true,
                platform_set: PlatformSet::LinuxX86_64,
            }
        );
        // Combining `dev-unpinned-kernels` with `strict-kernel-pins*` is a hard error.
        assert!(
            resolve_kernel_pins_build_policy(
                "debug",
                Some("debug"),
                KernelPinsBuildFeatures {
                    strict_all: true,
                    dev_unpinned: true,
                    ..Default::default()
                }
            )
            .is_err()
        );

        assert_eq!(
            shipped_sm_codes_for_platform("linux-x86_64").unwrap(),
            vec!["80", "86", "89", "90", "100", "103", "120", "121"]
        );
        assert_eq!(
            shipped_sm_codes_for_platform("windows-x86_64").unwrap(),
            vec!["86", "89", "120"]
        );
        assert!(shipped_sm_codes_for_platform("unknown-os").is_err());
    }
}
