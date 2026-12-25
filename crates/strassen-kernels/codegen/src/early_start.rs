//! Checks the machine code of every kernel that may start before the previous one has ended (`cr-522`).
//!
//! Such a kernel must wait before its first global read or write, on every path. The source doesn't show whether it
//! does: the compiler may move a read above the wait, and then results are wrong once in a while.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::BufRead;
use std::path::Path;

/// Every kernel launched through `strassen::launch` or `ggml_cuda_kernel_launch`.
pub const EARLY_START_KERNELS: &[&str] = &[
    // csrc/custom
    "add_kernel",
    "cast_kernel",
    "moe_weighted_sum_f32_kernel",
    "mul_kernel",
    "scale_kernel",
    "silu_kernel",
    "unary_activation_kernel",
    // llama.cpp
    "dsv4_hc_comb_f32",
    "dsv4_hc_post",
    "dsv4_hc_pre",
    "dsv4_hc_weights_f32",
    "flash_attn_combine_results",
    "flash_attn_ext_f16",
    "flash_attn_ext_vec",
    "flash_attn_mask_to_KV_max",
    "flash_attn_stream_k_fixup_general",
    "flash_attn_stream_k_fixup_uniform",
    "gated_delta_net_cuda",
    "k_get_rows_float",
    "k_get_rows_float_vec",
    "l2_clip_f32",
    "l2_norm_f32",
    "mul_mat_vec_f",
    "mul_mat_vec_q",
    "mul_mat_vec_q_moe",
    "quantize_mmq_few_f16",
    "quantize_mmq_few_id_q8_1",
    "quantize_mmq_few_nvfp4",
    "quantize_mmq_few_q8_1",
    "quantize_q8_1",
    "rms_norm_f32",
    "rms_norm_mul_rope_f32",
    "rope_multi",
    "rope_neox",
    "ssm_conv_f32",
    "ssm_conv_state_f32",
    "top_k_mask_kernel",
    "top_k_rows_grouped_kernel",
    "top_k_rows_kernel",
    "topk_moe_cuda",
];

/// Launches through a variable: file, variable, the kernels it stands for.
const LAUNCHED_AS: &[(&str, &str, &[&str])] = &[
    ("dsv4-hc.cu", "kernel", &["dsv4_hc_pre", "dsv4_hc_post"]),
    (
        "fattn-common.cuh",
        "fattn_kernel",
        &["flash_attn_ext_vec", "flash_attn_ext_f16"],
    ),
    ("fattn_vec_launcher.cuh", "kernel", &["flash_attn_ext_vec"]),
];

const LAUNCHERS: &[&str] = &["ggml_cuda_kernel_launch(", "strassen::launch("];

/// A kernel as `cuobjdump -sass` prints it: address and instruction, predicate included.
type Code = Vec<(u64, String)>;

/// By kernel: each of its variants, with the mangled symbol.
type Kernels = BTreeMap<String, Vec<(String, Code)>>;

/// Reads `cuobjdump -sass` output. Returns every kernel's name, and the code of those `wanted`.
pub fn read_sass(
    sass: impl BufRead,
    wanted: &[&str],
) -> std::io::Result<(BTreeSet<String>, Kernels)> {
    let (mut names, mut code) = (BTreeSet::new(), Kernels::new());
    let mut into: Option<String> = None;
    for line in sass.split(b'\n') {
        let line = line?;
        let line = String::from_utf8_lossy(&line);
        if let Some((_, symbol)) = line.split_once("Function : ") {
            let symbol = symbol.trim();
            let name = kernel_name(symbol);
            into = wanted.contains(&name).then(|| name.to_string());
            if let Some(name) = &into {
                code.entry(name.clone())
                    .or_default()
                    .push((symbol.to_string(), Code::new()));
            }
            names.insert(name.to_string());
        } else if let Some(name) = &into
            && let Some(instruction) = parse_instruction(&line)
            && let Some((_, code)) = code.get_mut(name).and_then(|v| v.last_mut())
        {
            code.push(instruction);
        }
    }
    Ok((names, code))
}

/// `/*0a10*/  @P0 LDG.E.64 R2, desc[UR4][R2.64] ;  /* 0x… */`
fn parse_instruction(line: &str) -> Option<(u64, String)> {
    let (address, rest) = line.trim_start().strip_prefix("/*")?.split_once("*/")?;
    if address.len() < 4 || address.starts_with("0x") {
        return None;
    }
    let (text, _) = rest.split_once(';')?;
    Some((
        u64::from_str_radix(address, 16).ok()?,
        text.trim().to_string(),
    ))
}

/// The function's own name in an Itanium-mangled symbol, without namespaces, template arguments and parameters.
fn kernel_name(symbol: &str) -> &str {
    let Some(rest) = symbol.strip_prefix("_Z") else {
        return symbol;
    };
    let (nested, mut rest) = rest.strip_prefix('N').map_or((false, rest), |r| (true, r));
    let mut name = symbol;
    loop {
        rest = rest.strip_prefix('L').unwrap_or(rest);
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        let part = rest[..digits]
            .parse()
            .ok()
            .and_then(|n| rest[digits..].split_at_checked(n));
        let Some((part, after)) = part else {
            return name;
        };
        (name, rest) = (part, after);
        if !nested {
            return name;
        }
    }
}

/// The files that give a launch the attribute, each in one place: `strassen::launch` and llama.cpp's launcher, whose
/// kernels [`check_sass`] reads, and the launch of CUTLASS's products ([`check_products`]).
const ATTRIBUTE_SET_IN: &[&str] = &["launch.cuh", "common.cuh", "launch_product.cuh"];

/// CUTLASS's own launch functions can give the attribute too. Its products go through `strassen::launch_product`.
const NOT_LAUNCHED_WITH: &[&str] = &[
    "launch_with_pdl",
    "ClusterLauncher",
    "cutlass::kernel_launch",
];

/// CUTLASS's entry function: every product is a variant of it.
pub const PRODUCT_KERNEL: &str = "device_kernel";

/// The type a product launched early has in its symbol (`launch_product.cuh`).
const EARLY_PRODUCT: &str = "EarlyProduct";

/// What may stand before the wait: instructions that work on registers, constants, or the thread's and the block's own
/// memory (NVIDIA's CUDA Binary Utilities, tables for Hopper and for Blackwell and Rubin). Everything else fails the build.
#[rustfmt::skip]
const HARMLESS: &[&str] = &[
    // floating point
    "FADD", "FADD2", "FADD32I", "FCHK", "FFMA", "FFMA2", "FFMA32I", "FMNMX", "FMNMX3", "FMUL", "FMUL2", "FMUL32I", "FSEL",
    "FSET", "FSETP", "MUFU", "HADD2", "HFMA2", "HMNMX2", "HMUL2", "HSETP2", "DADD", "DFMA", "DMUL", "DSETP",
    // integers
    "BMSK", "BREV", "FLO", "IABS", "IADD", "IADD3", "IADD32I", "IMAD", "IMNMX", "IMUL", "ISETP", "LEA", "LOP", "LOP3",
    "LOP32I", "POPC", "SHF", "SHL", "SHR", "VIADD", "VIADDMNMX", "VIMNMX", "VIMNMX3",
    // conversions, moves, predicates
    "F2F", "F2I", "F2IP", "FRND", "I2F", "I2FP", "I2I", "I2IP", "MOV", "MOV32I", "MOV64IUR", "PRMT", "SEL", "SGXT",
    "PLOP3", "PSETP", "P2R", "R2P",
    // uniform registers
    "R2UR", "S2UR", "UBMSK", "UBREV", "UCLEA", "UF2F", "UF2FP", "UF2I", "UFADD", "UFFMA", "UFLO", "UFMNMX", "UFMUL",
    "UFRND", "UFSEL", "UFSETP", "UI2F", "UI2FP", "UIABS", "UIADD3", "UIMAD", "UIMNMX", "UISETP", "ULEA", "ULOP", "ULOP3",
    "UMOV", "UP2UR", "UPLOP3", "UPOPC", "UPRMT", "UPSETP", "UR2UP", "USEL", "USGXT", "USHF", "USHL", "USHR", "UVIADD",
    "UVIMNMX",
    // constants, own memory, the thread's place in the grid
    "LDC", "LDCU", "ULDC", "LDL", "STL", "LDS", "STS", "S2R", "CS2R", "GETLMEMBASE", "SETLMEMBASE", "LEPC",
    // letting the next kernel start, meeting and asking the other threads of the warp, nothing
    "PREEXIT", "BMOV", "WARPSYNC", "YIELD", "VOTE", "VOTEU", "NOP",
];

/// An instruction without its predicate, and whether it has one that can be false.
fn split_predicate(text: &str) -> (bool, &str) {
    match text.strip_prefix('@').and_then(|t| t.split_once(' ')) {
        Some((p, body)) => (!matches!(p, "PT" | "UPT"), body.trim_start()),
        None => (false, text),
    }
}

/// `LDG` of `LDG.E.64 R2, …`
fn opcode(body: &str) -> &str {
    body.split([' ', '.', ';']).next().unwrap_or_default()
}

/// What llama.cpp compiles where a card lacks a kernel's instructions (`NO_DEVICE_CODE`): it prints and stops the program.
fn only_stops(code: &[(u64, String)]) -> bool {
    let is = |wanted: &str| {
        code.iter()
            .any(|(_, t)| split_predicate(t).1.starts_with(wanted))
    };
    is("BPT.TRAP")
        && code.iter().all(|(_, t)| {
            let body = split_predicate(t).1;
            let op = opcode(body);
            HARMLESS.contains(&op)
                || matches!(op, "BPT" | "BRA" | "EXIT")
                || body.starts_with("CALL.ABS")
        })
}

/// Follows every path from the kernel's entry up to the wait, `ACQBULK`.
fn check_code(code: &[(u64, String)]) -> Result<(), String> {
    if only_stops(code) {
        return Ok(());
    }
    let index: HashMap<u64, usize> = code.iter().enumerate().map(|(i, (a, _))| (*a, i)).collect();
    let target = |body: &str| {
        let hex = body.rsplit_once("0x")?.1;
        let end = hex
            .find(|c: char| !c.is_ascii_hexdigit())
            .unwrap_or(hex.len());
        index
            .get(&u64::from_str_radix(&hex[..end], 16).ok()?)
            .copied()
    };
    let is_barrier = |register: &str| {
        register
            .strip_prefix('B')
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()))
    };
    let barrier = |body: &str| {
        body.split([' ', ','])
            .find(|t| is_barrier(t))
            .map(str::to_string)
    };
    let (mut seen, mut todo, mut waits) = (vec![false; code.len()], vec![0], false);
    // By barrier register: where the threads of each region entered so far meet, and whether one has gone there.
    let mut regions: HashMap<String, (Vec<usize>, bool)> = HashMap::new();
    while let Some(i) = todo.pop() {
        if i >= code.len() || std::mem::replace(&mut seen[i], true) {
            continue;
        }
        let (address, text) = &code[i];
        let (predicate, body) = split_predicate(text);
        let lost = || format!("{address:#x} `{text}`: this check can't follow it");
        match opcode(body) {
            "ACQBULK" if predicate => return Err(lost()),
            "ACQBULK" => waits = true,
            "BRA" | "JMP" => {
                todo.push(target(body).ok_or_else(lost)?);
                // `BRA P0, 0x…` and `BRA.U UP0, 0x…` fall through too
                if predicate || body.contains(',') {
                    todo.push(i + 1);
                }
            }
            "CALL" => todo.extend([target(body).ok_or_else(lost)?, i + 1]),
            "RET" | "EXIT" | "KILL" if !predicate => {}
            "RET" | "EXIT" | "KILL" => todo.push(i + 1),
            // `BSSY` names the meeting point, a thread gets there through a `BSYNC` or `BREAK` on the same register.
            // Regions entered only after the wait use the same few registers and don't count.
            "BSSY" => {
                let (meet, gone) = regions
                    .entry(barrier(body).ok_or_else(lost)?)
                    .or_default();
                meet.push(target(body).ok_or_else(lost)?);
                todo.extend(meet.last().filter(|_| *gone));
                todo.push(i + 1);
            }
            "BSYNC" | "BREAK" => {
                let (meet, gone) = regions
                    .entry(barrier(body).ok_or_else(lost)?)
                    .or_default();
                *gone = true;
                todo.extend(meet.iter());
                todo.push(i + 1);
            }
            // a barrier copied to another register: its `BSYNC` no longer names its `BSSY`
            "BMOV" if body.split([' ', ',']).nth(1).is_some_and(is_barrier) => return Err(lost()),
            op if HARMLESS.contains(&op) => todo.push(i + 1),
            _ => {
                return Err(format!(
                    "{address:#x} `{text}` comes before the wait and isn't known to be harmless"
                ));
            }
        }
    }
    // Then the walk has missed where they go on.
    if let Some((register, _)) = regions
        .iter()
        .find(|(_, (meet, gone))| *gone && meet.is_empty())
    {
        return Err(format!(
            "threads meet on {register} before the wait, and no region was entered on it"
        ));
    }
    if waits {
        Ok(())
    } else {
        Err("never waits".into())
    }
}

/// Checks each listed kernel in `sass`. Returns how many variants were read, or everything that is wrong.
pub fn check_sass(kernels: &[&str], code: &Kernels) -> Result<usize, String> {
    let (mut read, mut wrong) = (0, Vec::new());
    for kernel in kernels {
        let variants = code.get(*kernel).map_or(&[][..], Vec::as_slice);
        if variants.is_empty() {
            wrong.push(format!("{kernel}: not in this library"));
        }
        for (symbol, code) in variants {
            read += 1;
            if let Err(why) = check_code(code) {
                wrong.push(format!("{kernel}: {why} ({symbol})"));
            }
        }
    }
    if wrong.is_empty() {
        Ok(read)
    } else {
        Err(wrong.join("\n"))
    }
}

/// Checks CUTLASS's products that are launched early. Returns how many there are.
///
/// Such a product must wait, and must not be CUTLASS's kernel for tensor memory (sm_100, sm_103): its epilogue warps read
/// scales and bias before anything has waited (`cr-548`). In its other kernels only the loading warps wait, and the others
/// work on what those loaded. That can't be followed from warp to warp here; it was read in the source of 4.9.0.
pub fn check_products(code: &Kernels) -> Result<usize, String> {
    let products = code.get(PRODUCT_KERNEL).map_or(&[][..], Vec::as_slice);
    let find = |code: &Code, wanted: fn(&str) -> bool| {
        code.iter()
            .find(|(_, t)| wanted(opcode(split_predicate(t).1)))
            .map(|(_, t)| t.clone())
    };
    let in_tensor_memory = |code: &Code| {
        find(code, |op| {
            op.starts_with("UTC") || matches!(op, "LDTM" | "STTM")
        })
    };
    let (mut early, mut wrong) = (0, Vec::new());
    for (symbol, code) in products.iter().filter(|(s, _)| s.contains(EARLY_PRODUCT)) {
        early += 1;
        if let Some(text) = in_tensor_memory(code) {
            wrong.push(format!(
                "{PRODUCT_KERNEL}: a product in tensor memory (`{text}`) reads scales and bias before it waits, and must not start early ({symbol})"
            ));
        } else if find(code, |op| op == "ACQBULK").is_none() {
            wrong.push(format!("{PRODUCT_KERNEL}: never waits ({symbol})"));
        }
    }
    if early == 0 && products.iter().any(|(_, c)| in_tensor_memory(c).is_none()) {
        wrong.push(format!(
            "no product is launched as `{EARLY_PRODUCT}`: was it renamed?"
        ));
    }
    if wrong.is_empty() {
        Ok(early)
    } else {
        Err(wrong.join("\n"))
    }
}

/// Every kernel launched early in `sources` must be listed, unless this library doesn't contain it, and nobody else may
/// give a launch the attribute.
pub fn check_launches(
    kernels: &[&str],
    in_library: &BTreeSet<String>,
    sources: &[(String, String)],
) -> Result<(), String> {
    let declared: BTreeSet<&str> = sources
        .iter()
        .flat_map(|(_, text)| declared_kernels(text))
        .collect();
    let (mut launches, mut wrong) = (0, Vec::new());
    for (path, text) in sources {
        let file = Path::new(path)
            .file_name()
            .and_then(|f| f.to_str())
            .unwrap_or(path);
        let sets = text
            .matches("programmaticStreamSerializationAllowed")
            .count();
        if sets > usize::from(ATTRIBUTE_SET_IN.contains(&file)) {
            wrong.push(format!(
                "{file} gives a launch the attribute itself: use `strassen::launch`, or name the file and the reason in ATTRIBUTE_SET_IN"
            ));
        }
        for word in NOT_LAUNCHED_WITH.iter().filter(|w| text.contains(**w)) {
            wrong.push(format!(
                "{file} launches with CUTLASS's `{word}`: use `strassen::launch_product`"
            ));
        }
        for (at, launcher) in LAUNCHERS.iter().flat_map(|l| text.match_indices(l)) {
            if text[..at].ends_with("void ") {
                continue; // the launcher itself
            }
            let name = identifier(text[at + launcher.len()..].trim_start());
            launches += 1;
            let listed = |n: &str| kernels.contains(&n);
            let variable = LAUNCHED_AS
                .iter()
                .find(|(f, v, _)| *f == file && *v == name);
            if listed(name) || variable.is_some_and(|(_, _, names)| names.iter().all(|n| listed(n)))
            {
                continue;
            }
            if in_library.contains(name) {
                wrong.push(format!(
                    "{file} launches {name} early: add it to EARLY_START_KERNELS"
                ));
            } else if !declared.contains(name) {
                wrong.push(format!(
                    "{file} launches through `{name}`: name its kernels in LAUNCHED_AS"
                ));
            }
        }
    }
    if launches == 0 {
        wrong.push("no early launch found in the sources".into());
    }
    if wrong.is_empty() {
        Ok(())
    } else {
        Err(wrong.join("\n"))
    }
}

fn identifier(text: &str) -> &str {
    &text[..text
        .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .unwrap_or(text.len())]
}

fn declared_kernels(text: &str) -> impl Iterator<Item = &str> {
    text.match_indices("__global__").filter_map(|(at, word)| {
        let mut rest = &text[at + word.len()..];
        loop {
            rest = &rest[rest.find(|c: char| c.is_ascii_alphabetic() || c == '_')?..];
            let name = identifier(rest);
            rest = &rest[name.len()..];
            if name == "__launch_bounds__" {
                rest = &rest[rest.find(')')?..];
            } else if rest.trim_start().starts_with('(') {
                return Some(name);
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn listed_names_are_unique_and_variables_stand_for_listed_kernels() {
        let unique: BTreeSet<_> = EARLY_START_KERNELS.iter().collect();
        assert_eq!(unique.len(), EARLY_START_KERNELS.len());
        for name in LAUNCHED_AS.iter().flat_map(|(_, _, names)| *names) {
            assert!(EARLY_START_KERNELS.contains(name), "{name}");
        }
    }

    #[test]
    fn mangled_names() {
        for (symbol, name) in [
            (
                "_Z13mul_mat_vec_qIL9ggml_type2ELi1ELb0ELb0ELb0EEvPKvS2_",
                "mul_mat_vec_q",
            ),
            ("_ZL16dsv4_hc_comb_f32PKfS0_S0_Pfl", "dsv4_hc_comb_f32"),
            (
                "_ZN12_GLOBAL__N_111silu_kernelI13__nv_bfloat16EEvPKT_PS2_l",
                "silu_kernel",
            ),
            ("_Z9by_struct4DescPf", "by_struct"),
            ("plain", "plain"),
        ] {
            assert_eq!(kernel_name(symbol), name);
        }
    }

    // testdata/early_start.cu, compiled by the pinned nvcc and printed by its cuobjdump.
    const GOOD: &[&str] = &["waits_first", "waits_after_a_branch", "only_complains"];
    const BROKEN: &[(&str, &str)] = &[
        ("never_waits", "comes before the wait"),
        ("reads_first", "comes before the wait"),
        ("writes_first", "comes before the wait"),
        ("waits_on_one_path", "comes before the wait"),
        ("does_nothing", "never waits"),
        ("complains_and_writes", "this check can't follow it"),
        (
            "counts_first",
            "REDG.E.ADD.STRONG.GPU desc[UR4][R2.64], R9` comes before the wait",
        ),
    ];
    const SASS: &[&str] = &[
        include_str!("../testdata/early_start.sm90.sass"),
        include_str!("../testdata/early_start.sm120.sass"),
    ];

    #[test]
    fn a_kernel_that_does_not_wait_first_is_caught() {
        for sass in SASS {
            let all: Vec<&str> = GOOD
                .iter()
                .copied()
                .chain(BROKEN.iter().map(|b| b.0))
                .collect();
            let (names, code) = read_sass(sass.as_bytes(), &all).unwrap();
            assert_eq!(names.len(), all.len(), "{names:?}");
            assert_eq!(check_sass(GOOD, &code), Ok(GOOD.len()));
            for (kernel, why) in BROKEN {
                let said = check_sass(&[*kernel], &code).unwrap_err();
                assert!(said.contains(why), "{kernel}: {said}");
            }
            assert!(
                check_sass(&["renamed"], &code)
                    .unwrap_err()
                    .contains("not in this library")
            );
        }
    }

    #[test]
    fn a_copied_barrier_is_not_followed() {
        let check = |first: &str| {
            let code = [first, "ACQBULK", "EXIT"];
            check_code(&(0..).zip(code.map(str::to_string)).collect::<Vec<_>>())
        };
        assert_eq!(check("BMOV.32.CLEAR R20, B6"), Ok(()));
        assert!(
            check("BMOV.32 B6, R20")
                .unwrap_err()
                .contains("can't follow")
        );
    }

    #[test]
    fn a_region_entered_after_the_wait_is_not_before_it() {
        let check = |code: &[&str]| {
            let code = code.iter().map(|t| t.to_string());
            check_code(&(0..).zip(code).collect::<Vec<_>>())
        };
        let (enter, leave, write) = ("BSSY B0, 0x4", "BSYNC B0", "STG R0, R1");
        // Two regions on one register, the second after the wait.
        let code = [enter, "BRA P0, 0x3", "NOP", leave, "ACQBULK", "BSSY B0, 0x7", leave, write, "EXIT"];
        assert_eq!(check(&code), Ok(()));
        // The first one's threads meet at a write, whichever of the two the walk reaches first.
        let code = ["BSSY B0, 0x5", "BRA P0, 0x3", "NOP", leave, "ACQBULK", write, "EXIT"];
        assert!(check(&code).unwrap_err().contains("before the wait"));
        let code = ["BRA P0, 0x2", "BRA 0x3", "BSSY B0, 0x5", leave, "ACQBULK", write, "EXIT"];
        assert!(check(&code).unwrap_err().contains("before the wait"));
        // Nothing says where these threads go on; a region on another register doesn't.
        for code in [&[leave, "ACQBULK", "EXIT"][..], &["BSSY B1, 0x2", leave, "ACQBULK", "EXIT"]] {
            assert!(check(code).unwrap_err().contains("no region was entered"));
        }
    }

    #[test]
    fn a_product_that_may_not_start_early_is_caught() {
        let check = |products: &[(&str, &str)]| {
            let mut sass = String::new();
            for (kernel, instruction) in products {
                sass += &format!(
                    "\t\tFunction : _ZN7cutlass13device_kernelI{kernel}EEvNT_6ParamsE\n\
                     \t/*0000*/                   {instruction} ;   /* 0x0 */\n"
                );
            }
            let (_, code) = read_sass(sass.as_bytes(), &[PRODUCT_KERNEL]).unwrap();
            check_products(&code)
        };
        let early = "N8strassen12EarlyProductINS_4gemm6kernel13GemmUniversalIiEEEE";
        let waiting = "NS_4gemm6kernel13GemmUniversalIiEE";
        assert_eq!(check(&[]), Ok(0));
        assert_eq!(
            check(&[(early, "ACQBULK"), (waiting, "FADD R1, R2, R3")]),
            Ok(1)
        );
        assert_eq!(check(&[(waiting, "LDTM.x16 R4, tmem[UR6][UR7]")]), Ok(0));
        for (product, instruction, why) in [
            (early, "FADD R1, R2, R3", "never waits"),
            (early, "@P0 LDTM.x16 R4, tmem[UR6][UR7]", "before it waits"),
            (early, "UTCBAR.MULTICAST [UR4], URZ", "before it waits"),
            (waiting, "ACQBULK", "renamed"),
        ] {
            let said = check(&[(product, instruction)]).unwrap_err();
            assert!(said.contains(why), "{instruction}: {said}");
        }
    }

    #[test]
    fn a_launch_of_an_unlisted_kernel_is_caught() {
        let check = |call: &str| {
            let text = format!(
                "template <typename T> __global__ void __launch_bounds__(256) listed_kernel(T* x) {{}}\n\
                 static __global__ void new_kernel(float* x) {{}}\n__global__ void unused_kernel() {{}}\n{call}"
            );
            let library = ["listed_kernel", "new_kernel"].map(str::to_string).into();
            check_launches(&["listed_kernel"], &library, &[("x/new.cu".into(), text)])
        };
        assert_eq!(
            check("strassen::launch(listed_kernel<float>, 1, 256, s, x);"),
            Ok(())
        );
        assert_eq!(
            check("ggml_cuda_kernel_launch(\n  unused_kernel, lp);"),
            Ok(())
        );
        assert!(
            check("strassen::launch(new_kernel, 1, 256, s, x);")
                .unwrap_err()
                .contains("add it to")
        );
        assert!(
            check("ggml_cuda_kernel_launch(kernel, lp);")
                .unwrap_err()
                .contains("LAUNCHED_AS")
        );
        assert!(
            check("attr.val.programmaticStreamSerializationAllowed = 1;")
                .unwrap_err()
                .contains("ATTRIBUTE_SET_IN")
        );
        for call in [
            "bool launch_with_pdl = true;",
            "cutlass::ClusterLauncher::launch(c);",
        ] {
            assert!(
                check(call).unwrap_err().contains("launch_product"),
                "{call}"
            );
        }
        assert!(check("").unwrap_err().contains("no early launch"));
    }
}
