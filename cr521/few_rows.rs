// Products Y[M, N] = X[M, K] @ W[N, K]^T of 1 to 8 rows: one cuBLASLt launch against one per row, µs on
// the card. Belongs in crates/strassen/examples of the base commit, where every product is one launch.
// Needs a card and libcublasLt, not our kernel library.
use strassen::internal::cuda_ffi::{CublasLt, CudaBlockGraphRuntime, DeviceBuf};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const REPEATS: usize = 50;
const PASSES: usize = 9;

/// The rule in the PR, to be checked against what is measured.
fn rule(m: usize, n: usize, k: usize, bytes: usize) -> bool {
    (2..=8).contains(&m) && (64..=256).contains(&n) && k >= 1024 && n * k * bytes <= 2 << 20
}

fn data(count: usize, f32s: bool, seed: u32) -> Vec<u8> {
    let mut s = seed;
    let values = (0..count).map(|_| {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (s >> 8) as f32 / 8_388_608.0 - 1.0
    });
    if f32s {
        values.flat_map(f32::to_le_bytes).collect()
    } else {
        values.flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect()
    }
}

fn main() -> Res<()> {
    let rt = CudaBlockGraphRuntime::new_on_device(0, 0)?;
    let lt = CublasLt::load()?;
    let stream = rt.compute_stream_handle();
    let up = |bytes: &[u8]| -> Res<DeviceBuf> {
        let buf = rt.alloc_buf(bytes.len())?;
        buf.upload_sync(bytes, stream)?;
        Ok(buf)
    };
    let ws = rt.alloc_buf(64 << 20)?;
    // Keeps the card busy while the launches are queued, so that the host isn't what is timed.
    let side = 6144;
    let (big_a, big_b, big_c) =
        (rt.alloc_buf(side * side * 4)?, rt.alloc_buf(side * side * 4)?, rt.alloc_buf(side * side * 4)?);
    let product = |f32s: bool, x: u64, w: u64, y: u64, m, n, k| {
        if f32s {
            lt.linear_f32(x, w, y, m, n, k, &ws, stream)
        } else {
            lt.linear_bf16(x, w, y, m, n, k, &ws, stream)
        }
    };
    // (what, N, K, F32). The first three are the ones the traces showed to be slow.
    let shapes = [
        ("router", 256, 2048, true),
        ("beta and alpha", 64, 8192, false),
        ("indexer key", 128, 2048, false),
        ("indexer query", 512, 2048, false),
        ("mix down", 260, 8192, false),
        ("mix up", 8192, 256, false),
        ("shared gate", 1, 2048, false),
        ("", 16, 4096, false),
        ("", 32, 4096, false),
        ("", 64, 1024, false),
        ("Hunyuan Image 3 router", 64, 4096, false),
        ("", 64, 2048, true),
        ("", 128, 1024, true),
        ("", 128, 4096, false),
        ("", 128, 4096, true),
        ("", 256, 1024, false),
        ("Anima timestep", 256, 2048, false),
        ("", 256, 4096, false),
        ("", 256, 4096, true),
        ("", 256, 512, false),
        ("", 384, 2048, false),
        ("timestep in", 3072, 256, false),
        ("timestep out", 3072, 3072, false),
        ("modulation", 18432, 3072, false),
    ];
    println!("| product | N x K | rows | one launch | one per row | rule | right | same bits |\n|---|---|---|---|---|---|---|---|");
    let (mut wrong, mut lost) = (0, 0.0_f64);
    for (what, n, k, f32s) in shapes {
        let bytes = if f32s { 4 } else { 2 };
        let x = up(&data(8 * k, f32s, 1))?;
        let w = up(&data(n * k, f32s, 2))?;
        let y = [rt.alloc_buf(8 * n * bytes)?, rt.alloc_buf(8 * n * bytes)?];
        for m in 1..=8 {
            let launch = |split: bool| -> Res<()> {
                if !split {
                    return Ok(product(f32s, x.ptr(), w.ptr(), y[0].ptr(), m, n, k)?);
                }
                for r in 0..m {
                    let (xr, yr) = ((r * k * bytes) as u64, (r * n * bytes) as u64);
                    product(f32s, x.ptr() + xr, w.ptr(), y[1].ptr() + yr, 1, n, k)?;
                }
                Ok(())
            };
            launch(false)?;
            launch(true)?;
            let mut took = [Vec::new(), Vec::new()];
            for pass in 0..PASSES {
                for split in [pass % 2 == 0, pass % 2 != 0] {
                    let (start, end) = (rt.timing_event()?, rt.timing_event()?);
                    lt.linear_f32(big_a.ptr(), big_b.ptr(), big_c.ptr(), side, side, side, &ws, stream)?;
                    start.record(stream)?;
                    for _ in 0..REPEATS {
                        launch(split)?;
                    }
                    end.record(stream)?;
                    end.synchronize()?;
                    took[usize::from(split)].push(f64::from(end.elapsed_ms_since(&start)?) * 1e3 / REPEATS as f64);
                }
            }
            let [one, split] = took.map(|mut t| {
                t.sort_by(f64::total_cmp);
                t[PASSES / 2]
            });
            let used = rule(m, n, k, bytes);
            let (chosen, other) = if used { (split, one) } else { (one, split) };
            let right = m == 1 || chosen <= other * 1.05;
            wrong += usize::from(!right);
            lost += if right { 0.0 } else { chosen - other };
            let mut out = [vec![0u8; m * n * bytes], vec![0u8; m * n * bytes]];
            y[0].download_sync(&mut out[0], stream)?;
            y[1].download_sync(&mut out[1], stream)?;
            println!(
                "| {what} | {n} x {k} {} | {m} | {one:.2} | {split:.2} | {} | {} | {} |",
                if f32s { "F32" } else { "BF16" },
                if used { "per row" } else { "one" },
                if right { "yes" } else { "**no**" },
                if out[0] == out[1] { "yes" } else { "no" }
            );
        }
    }
    println!("\nThe rule is wrong in {wrong} places, by {lost:.1} µs together.");
    Ok(())
}
