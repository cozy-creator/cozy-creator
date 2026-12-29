//! What a tiled decode holds in RAM goes by the size of a frame, not by the length of the video (cr-714).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use strassen::Engine;
use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::{AuthorSession, MemoryWeightResolver, OperationId, RequestSpec};
use strassen::exec::HardwareBudget;
use strassen::prelude::*;
use strassen_media::tiling::CausalTemporalDecodePlan;
use strassen_model::tiled_vae::{SpatialBlendMode, TiledVaeOomPolicy, TiledVaePlan, decode_spatial_tiled_with_oom_retry, decode_tiled_distributed};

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

const RATIO: usize = 4;
const HEIGHT: usize = 272;
const WIDTH: usize = 480;
/// One frame as bytes.
const FRAME: usize = HEIGHT * WIDTH * 3;

/// Tiles of one number each, without a card.
fn tiles(tiles: &[f32], shape: &[usize], dtype: DType) -> AuthorResult<HostTensor> {
    let made = [shape[0], 3, 4 * shape[2], RATIO * shape[3], RATIO * shape[4]];
    let number = tiles[0].to_bits().to_le_bytes();
    let number = if dtype == DType::F32 { &number[..] } else { &number[2..] };
    HostTensor::from_raw(TensorDesc::contiguous(made, dtype), number.repeat(made.iter().product()))
}

/// The most that `work` held at once, beyond what was there before.
fn most(work: impl FnOnce(&mut Request<'_>)) -> usize {
    let resolver = MemoryWeightResolver::new();
    let budget = HardwareBudget { usable_vram_bytes: 1 << 30, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };
    let mut session = AuthorSession::new(Engine::cpu(strassen::SmArch::Sm89), RequestSpec::new(1, OperationId::new("test", "decode"), budget));
    let mut host = SessionRequestHost::new(&mut session).with_resolver(&resolver);
    with_request(&mut host, |req| {
        let before = HELD.load(Relaxed);
        MOST.store(before, Relaxed);
        work(req);
        MOST.load(Relaxed) - before
    })
}

fn plan(tile: usize, overlap: usize, blend_mode: SpatialBlendMode, tile_batch_size: usize, temporal: Option<CausalTemporalDecodePlan>) -> TiledVaePlan {
    TiledVaePlan {
        pix_h: HEIGHT,
        pix_w: WIDTH,
        out_channels: 3,
        spatial_ratio: RATIO,
        tile_size_px: Some(tile),
        min_overlap_px: overlap,
        blend_mode,
        tile_batch_size,
        temporal,
        pixel_mean: [0.5; 3],
        pixel_std: [0.25; 3],
    }
}

/// MiniMax H3's decoder at an eighth of 3840 × 2176: tiles of 32 pixels that share 8, seven latents in 28 frames at once. The most it holds,
/// and how many frames it makes.
fn windows(latents: usize, batch: usize) -> (usize, usize) {
    let temporal = CausalTemporalDecodePlan::with_params(latents, 17, 4, 3).unwrap();
    let frames = temporal.output_frames;
    let shape = [1, 1, latents, HEIGHT / RATIO, WIDTH / RATIO];
    let z = vec![0.25_f32; shape.iter().product()];
    let most = most(|req| {
        let mut shown = 0;
        let decode = decode_tiled_distributed(
            req,
            Some(plan(32, 8, SpatialBlendMode::EndpointRamp, batch, Some(temporal))),
            None,
            true,
            DType::Bf16,
            Some((&z, shape)),
            &mut shown,
            |_| Ok(()),
            |shown, frames| {
                assert_eq!(frames.data.len(), frames.num_frames * FRAME);
                *shown += frames.num_frames;
                Ok(())
            },
            async |_, _, z, shape| tiles(z, shape, DType::Bf16),
        );
        assert_eq!(done(decode).unwrap(), frames);
        assert_eq!(shown, frames);
    });
    (most, frames)
}

/// SeedVR2's: the whole clip in each of a few large tiles, one after the other, as numbers of 4 bytes.
fn whole_clip(latents: usize) -> (usize, usize) {
    let shape = [1, 1, latents, HEIGHT / RATIO, WIDTH / RATIO];
    let z = vec![0.25_f32; shape.iter().product()];
    let most = most(|req| {
        let (plan, oom) = (plan(128, 32, SpatialBlendMode::FeatherAccum, 1, None), TiledVaeOomPolicy::default());
        let decode = async |_: &mut Request<'_>, (): &mut (), z: &[f32], shape: &[usize]| tiles(z, shape, DType::F32);
        let (_, made) = done(decode_spatial_tiled_with_oom_retry(req, &plan, &oom, &z, &shape, &mut (), |(), _| Ok(()), decode)).unwrap();
        assert_eq!(made, [1, 3, 4 * latents, HEIGHT, WIDTH]);
    });
    (most, 4 * latents)
}

/// One test, as they count together.
#[test]
fn what_a_decode_holds_goes_by_the_frame_and_not_by_the_length() {
    let in_frames = |bytes: usize| bytes as f64 / FRAME as f64;
    windows(7, 4);
    for (batch, limit) in [(4, 110), (64, 170)] {
        let ((five, frames), (fifteen, more_frames)) = (windows(37, batch), windows(107, batch));
        eprintln!("{batch} tiles at once, {frames} frames: {:.1} frames as bytes at most; {more_frames}: {:.1}", in_frames(five), in_frames(fifteen));
        assert!(more_frames > 2 * frames + 100 && fifteen < five + five / 10);
        // Whole, one window's tiles are 74 and its numbers 112.
        assert!(five < limit * FRAME, "{:.1} frames as bytes", in_frames(five));
    }

    let (held, frames) = whole_clip(10);
    let (clip, tile) = (4 * FRAME * frames, 4 * 3 * 128 * 128 * frames);
    eprintln!("{frames} frames in tiles that are added up: {:.1} frames as bytes at most, of which the clip is {:.1}", in_frames(held), in_frames(clip));
    // The clip, its weights, and a tile as it came and as numbers.
    assert!(held < clip + 4 * HEIGHT * WIDTH + 2 * tile + tile / 4, "{:.1}", in_frames(held));
}
