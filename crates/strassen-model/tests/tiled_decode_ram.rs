//! What a tiled decode holds in RAM goes by the size of a frame, not by the length of the video (cr-714).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use strassen::Engine;
use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::{AuthorSession, MemoryWeightResolver, OperationId, RequestSpec};
use strassen::exec::HardwareBudget;
use strassen::prelude::*;
use strassen_media::tiling::CausalTemporalDecodePlan;
use strassen_model::tiled_vae::{SpatialBlendMode, TiledVaePlan, decode_tiled_distributed};

struct Counting;

static HELD: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);

fn more(bytes: usize) {
    MOST.fetch_max(HELD.fetch_add(bytes, Relaxed) + bytes, Relaxed);
}

// SAFETY: everything goes to the system's allocator as it came.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        more(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        more(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        HELD.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(at, layout) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// The future's result. Nothing in it waits.
fn done<F: Future>(future: F) -> F::Output {
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    match std::pin::pin!(future).poll(&mut context) {
        std::task::Poll::Ready(out) => out,
        std::task::Poll::Pending => panic!("nothing here waits"),
    }
}

/// MiniMax H3's decoder at an eighth of 3840 × 2176: tiles of 32 pixels that share 8, seven latents in 28 frames at once.
fn most_for(latents: usize) -> (usize, usize) {
    const RATIO: usize = 4;
    let (height, width) = (272, 480);
    let temporal = CausalTemporalDecodePlan::with_params(latents, 17, 4, 3).unwrap();
    let frames = temporal.output_frames;
    let plan = TiledVaePlan {
        pix_h: height,
        pix_w: width,
        out_channels: 3,
        spatial_ratio: RATIO,
        tile_size_px: Some(32),
        min_overlap_px: 8,
        blend_mode: SpatialBlendMode::EndpointRamp,
        tile_batch_size: 4,
        temporal: Some(temporal),
        pixel_mean: [0.5; 3],
        pixel_std: [0.25; 3],
    };
    let shape = [1, 1, latents, height / RATIO, width / RATIO];
    let z = vec![0.25_f32; shape.iter().product()];
    let resolver = MemoryWeightResolver::new();
    let budget = HardwareBudget { usable_vram_bytes: 1 << 30, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };
    let mut session = AuthorSession::new(Engine::cpu(strassen::SmArch::Sm89), RequestSpec::new(1, OperationId::new("test", "decode"), budget));
    let mut host = SessionRequestHost::new(&mut session).with_resolver(&resolver);
    with_request(&mut host, |req| {
        let mut shown = 0;
        let before = HELD.load(Relaxed);
        MOST.store(before, Relaxed);
        let decode = decode_tiled_distributed(
            req,
            Some(plan),
            None,
            true,
            DType::Bf16,
            Some((&z, shape)),
            &mut shown,
            |_| Ok(()),
            |shown, frames| {
                assert_eq!(frames.data.len(), frames.num_frames * height * width * 3);
                *shown += frames.num_frames;
                Ok(())
            },
            async |_, _, tiles, shape| {
                let made = [shape[0], 3, 4 * shape[2], RATIO * shape[3], RATIO * shape[4]];
                HostTensor::from_raw(TensorDesc::contiguous(made, DType::Bf16), tiles[0].to_bits().to_le_bytes()[2..].repeat(made.iter().product()))
            },
        );
        assert_eq!(done(decode).unwrap(), frames);
        assert_eq!(shown, frames);
        (MOST.load(Relaxed) - before, frames)
    })
}

#[test]
fn what_a_decode_holds_goes_by_the_frame_and_not_by_the_length() {
    most_for(7);
    let (five, frames) = most_for(37);
    let (fifteen, more_frames) = most_for(107);
    assert!(more_frames > 2 * frames + 100, "{frames} and {more_frames} frames");
    let frame = 272 * 480 * 3;
    eprintln!("{frames} frames: {} KB at most, {more_frames}: {}; {:.1} and {:.1} frames as bytes", five >> 10, fifteen >> 10, five as f64 / frame as f64, fifteen as f64 / frame as f64);
    assert!(fifteen < five + five / 10, "{five} for {frames} frames, {fifteen} for {more_frames}");
    // Two windows' frames as bytes, their five to blend as numbers twice, and three rows of tiles: a whole window alone would be 112 as numbers.
    assert!(five < 160 * frame, "{:.1} frames as bytes", five as f64 / frame as f64);
}
