# dumps.py <checkout>: throwaway, after cr-515's numbers/dumppatch.py: of the first 3-token step also the net's state before and after, and the experts' gate and up
import sys
f = sys.argv[1] + "/crates/strassen/src/exec/cuda_backend.rs"; t = open(f).read()
def r(a, b, n=1):
    global t
    assert t.count(a) == n, (t.count(a), a[:90]); t = t.replace(a, b, 1)
r("if pass > 2 && node.name", "if pass > 6 && node.name")
r("(n > 500_000 && node.name", "(n > 700_000 && node.name")
a = "                let spec =\n                    DeltaNetSpec::new(*num_k_heads, *num_v_heads, *head_dim, 1).map_err(|e| {\n"
r(a, "                cr521_dump(&cuda, &node.name, seq, \"state-in\", state_in_ptr, state_bytes, stream);\n" + a, 2)
a = "                if q_desc.dtype != DType::F32 && y_f32_out.is_none() {\n                    let dst_code"
r(a, "                cr521_dump(&cuda, &node.name, seq, \"state-out\", state_out_ptr, state_bytes, stream);\n" + a)
a = "            launch_mmvq(up_w, up_wt, Some(gate_w), q8_in, mid_a_f32, hidden, in_features, 1)?;\n"
d = lambda tag, p, n="mid_numel": f"            cr521_dump(cuda, node_name, tokens, \"{tag}\", {p}, {n} * 4, stream);\n"
r(a, a + d("x", "x_f32", "tokens * in_features") + d("act", "mid_a_f32"))
a = "            apply_f32_act(gate_info.is_some())?;\n"
r(a, d("x", "x_f32", "tokens * in_features") + d("up", "mid_a_f32") + d("gate", "mid_b_f32") + a + d("act", "mid_a_f32"), 2)
a = "#[cfg(feature = \"cuda\")]\n#[allow(clippy::too_many_arguments)]\nfn launch_cuda_moe_packed_ggml(\n"
r(a, '''#[cfg(feature = "cuda")]
fn cr521_dump(cuda: &CudaEngineInner, node: &str, tokens: usize, tag: &str, ptr: CuDevicePtr, bytes: usize, stream: crate::cuda_ffi::StreamHandle) {
    let file = format!("/home/q4/dmp/x-{node}-{tag}.bin");
    if tokens != 3 || std::path::Path::new(&file).exists() { return; }
    let mut raw = vec![0u8; bytes];
    unsafe { let _ = cuda.driver_arc().memcpy_dtoh_async(raw.as_mut_ptr().cast(), ptr, bytes, stream.raw()); }
    let _ = cuda.driver_arc().synchronize_stream(stream);
    let _ = std::fs::write(&file, &raw);
}

''' + a)
open(f, "w").write(t)
