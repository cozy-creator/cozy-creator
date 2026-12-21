//! Positive compile & CPU execution checks for the `cr-434` Strassen developer API:
//! - Exact §1 `#[derive(ModelInputs)]` + `#[entrypoint]` + `pub fn forward` using ONLY
//!   `use strassen::prelude::*;`.
//! - Exact `signatures.rs` `across_forwards` (`compute_many` `[y, y]` alias preservation,
//!   eager concurrent `spawn`, `state`, transactional `advance`).
//! - Heun sequential CFG (verifying BOTH slopes are guided) and extensible `for step in sampler.steps()`
//!   with `sampler.step_op` over `req.advance`.

#![forbid(unsafe_code)]

use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};

// Ordinary author module: imports ONLY `strassen::prelude::*` (zero Engine/Backend/HardwareBudget!).
mod sample_pkg {
    use strassen::prelude::*;

    #[derive(ModelInputs)]
    pub struct Generate {
        pub prompt: Prompt,
        pub seed: Seed,
        pub size: Canvas,
        pub steps: Steps,
    }

    fn transformer_block<'g>(b: &Net<'g>, x: Value<'g>, _time: Value<'g>, _text: Value<'g>) -> Result<Value<'g>> {
        b.linear("projection", x, 4)
    }

    pub fn forward<'g>(net: &Net<'g>, x: Value<'g>, time: Value<'g>, text: Value<'g>) -> Result<Value<'g>> {
        let h = net.linear("input", x, 4)?;
        let h = net.block(0, "blocks", |b| transformer_block(b, h, time, text))?;
        net.linear("output", h, 4)
    }

    #[entrypoint]
    async fn generate(req: &mut Request<'_>, input: Generate) -> Result<Image> {
        let text = req.encode_text(&input.prompt).await?;
        let noise = req.noise(input.seed, input.size)?;
        let sampler = Sampler::flow_euler(input.steps)?;
        let latent = req.sample(noise, sampler, &text, forward).await?;
        req.decode_image(&latent).await
    }

    #[entrypoint]
    async fn upscale(_req: &mut Request<'_>, img: Image) -> Result<Image> {
        Ok(img)
    }

    pub async fn across_forwards<'r>(
        r: &mut Request<'r>,
        input: Tensor<'r>,
        a: Generate,
        b: Generate,
    ) -> Result<(Vec<Tensor<'r>>, Image)> {
        let refs = r.compute_many(&input, |net, x| {
            let y = net.linear("key", x, 4)?;
            Ok(vec![y, y])
        }).await?;
        let first = r.spawn(GENERATE, a);
        let second = r.spawn(GENERATE, b);
        let cond = (input.clone(), refs.clone());
        let hidden = r.compute(&cond, |net, (_, kv)| net.linear("projection", kv[0], 4)).await?;
        let image = second.await?;
        let enlarged = r.spawn(UPSCALE, image);
        let mut state = r.state(hidden).await?;
        let out = r.advance(&mut state, &cond, |net, old, (x, _)| {
            Ok((net.linear("next", old, 4)?, x))
        }).await?;
        let _ = (first.await?, enlarged.await?);
        Ok((refs, r.decode_image(&out).await?))
    }
}

use strassen::author::facade::{SessionRequestHost, make_request};
use strassen::author::{AuthorSession, CheckpointWeightStore, HostTensor, OperationId, RequestSpec};
use strassen::prelude::{Canvas, CfgMode, DType, Image, Prompt, Sampler, TensorDesc};
use strassen::{Engine, HardwareBudget, SmArch};

struct NoopWake;
impl Wake for NoopWake { fn wake(self: Arc<Self>) {} }

fn block_on<F: Future>(fut: F) -> F::Output {
    let waker = Waker::from(Arc::new(NoopWake));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(fut);
    loop {
        if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) { return v; }
        std::thread::yield_now();
    }
}

fn make_identity_store(keys: &[&str], dim: usize) -> Arc<CheckpointWeightStore> {
    let store = Arc::new(CheckpointWeightStore::new());
    let mut eye = vec![0.0f32; dim * dim];
    for i in 0..dim { eye[i * dim + i] = 1.0; }
    let w = HostTensor::from_f32(&eye, [dim, dim]).unwrap();
    for &k in keys { store.insert_tensor("model", k, &w).unwrap(); }
    store
}

fn cpu_session(store: Arc<CheckpointWeightStore>) -> AuthorSession {
    let budget = HardwareBudget {
        usable_vram_bytes: 64 * 1024 * 1024,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 2,
        block_compute_ms_hint: 1.0,
    };
    let mut session = AuthorSession::new(
        Engine::cpu(SmArch::Sm120),
        RequestSpec::new(1, OperationId::new("test", "cr434"), budget),
    );
    session.rebind_weights(store);
    session
}

#[test]
fn entrypoint_alias_preservation_and_across_forwards() {
    use cozy_plugin_spec::ModelInputs as _;
    let parsed = sample_pkg::Generate::from_wire_value(serde_json::json!({
        "prompt": "a red fox",
        "seed": 42,
        "size": { "width": 64, "height": 64 },
        "steps": 4
    }))
    .expect("ModelInputs wire parse for cr-434 §1 Generate");
    let sample_pkg::GenerateFields { prompt, seed, size, steps } = parsed.into_fields();
    assert_eq!(prompt.text, "a red fox");
    assert_eq!((seed, size.width, size.height, steps), (42, 64, 64, 4));

    let desc = sample_pkg::generate_descriptor();
    assert_eq!(desc.name, "generate");
    assert_eq!(sample_pkg::GENERATE.name(), "generate");

    let store = make_identity_store(&["key.weight", "projection.weight", "next.weight"], 4);
    let mut session = cpu_session(store);
    let mut host = SessionRequestHost::new(&mut session)
        .with_image_decoder(|t| Ok(Image::from_encoded("image/raw", 1, 1, t.bytes().to_vec())))
        .with_spawner(|_pkg, name, _args, _cancel| {
            let tag = name.as_bytes().to_vec();
            Box::pin(async move { Ok(Box::new(Image::from_encoded("image/raw", 1, 1, tag)) as Box<dyn std::any::Any + Send>) })
        });
    let mut req = make_request(&mut host);

    let (refs, img) = block_on(async {
        let x = req.import(HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [1, 4])?).await?;
        let mk = |seed| sample_pkg::Generate { prompt: Prompt::from_text("hi"), seed, size: Canvas::new(8, 8), steps: 1 };
        sample_pkg::across_forwards(&mut req, x, mk(1), mk(2)).await
    }).expect("across_forwards must succeed");

    assert_eq!(refs.len(), 2, "[y, y] must return 2 positions");
    assert_eq!(refs[0].backing_id(), refs[1].backing_id(), "[y, y] must share 1 physical backing");
    assert_eq!(img.bytes(), HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [1, 4]).unwrap().bytes());
}

#[test]
fn heun_cfg_guides_both_slopes_and_step_op_advance_transactional() {
    let store = make_identity_store(&["unused.weight"], 4);
    let mut session = cpu_session(store);
    let mut host = SessionRequestHost::new(&mut session);
    let mut req = make_request(&mut host);

    // 1. Verify Heun sequential CFG guides BOTH slopes (`v = x + c`, scale = 2.0):
    //    x0 = 1.0, c = 2.0, u = 0.0, sigmas = [1.0, 0.5] (dt = -0.5)
    //    slope1: v1_c = 3.0, v1_u = 1.0 -> v1_guided = 1 + 2*(3 - 1) = 5.0
    //    x_e = 1.0 + (-0.5)*5.0 = -1.5
    //    slope2: v2_c = 0.5, v2_u = -1.5 -> v2_guided = -1.5 + 2*(0.5 - (-1.5)) = 2.5
    //    x1 = 1.0 + 0.5*(-0.5)*(5.0 + 2.5) = 1.0 - 1.875 = -0.875
    let heun_out = block_on(async {
        let x0 = req.import(HostTensor::from_f32(&[1.0; 4], [1, 4])?).await?;
        let c = req.import(HostTensor::from_f32(&[2.0; 4], [1, 4])?).await?;
        let u = req.import(HostTensor::from_f32(&[0.0; 4], [1, 4])?).await?;
        let sampler = Sampler::from_sigmas(strassen::prelude::SamplerKind::Heun, vec![1.0, 0.5])?
            .with_cfg(CfgMode::Sequential { guidance_scale: 2.0 });
        let out = req.sample_cfg(x0, sampler, &c, &u, |net, x, _t, cond| net.add(x, cond)).await?;
        req.readback(&out).await
    }).expect("Heun CFG sample");
    let vals = heun_out.to_f32().unwrap();
    assert!((vals[0] - (-0.875)).abs() < 1e-5, "expected -0.875 (both Heun slopes guided), got {}", vals[0]);

    // 2. Verify extensible `for step in sampler.steps()` + `sampler.step_op` + transactional rollback!
    let (final_v, version_after_err) = block_on(async {
        let x0 = req.import(HostTensor::from_f32(&[1.0; 4], [1, 4])?).await?;
        let pred = req.import(HostTensor::from_f32(&[2.0; 4], [1, 4])?).await?;
        let mut state = req.state(x0).await?;
        let sampler = Sampler::flow_euler(2)?;
        let mut last = None;
        for step in sampler.steps() {
            last = Some(req.advance(&mut state, &pred, |net, lat, p| {
                let next = sampler.step_op(net, lat, p, step)?;
                Ok((next, next))
            }).await?);
        }
        // Attempt a bad advance returning a wrong shape: must roll back and leave state version intact!
        let bad = req.advance(&mut state, &(), |net, lat, ()| {
            let wrong = net.reshape(lat, [4])?;
            Ok((wrong, lat))
        }).await;
        assert!(bad.is_err(), "mismatched next-state shape must fail");
        let v_err = state.version();
        let rb = req.readback(&last.unwrap()).await?;
        Ok::<_, strassen::prelude::AuthorError>((rb.to_f32()?[0], v_err))
    }).expect("step_op loop + rollback check");

    assert_eq!(version_after_err, 2, "failed advance must NOT bump committed state version");
    assert!((final_v - (-1.0)).abs() < 1e-5, "1.0 + (-1.0)*2.0 = -1.0, got {final_v}");

    drop(req);
    drop(host);

    // 3. Verify `Children::from` stable slots + `next_completed()` + isolated `cancel_slot`.
    let mut host2 = SessionRequestHost::new(&mut session).with_spawner(|_pkg, name, _args, _cancel| {
        let tag = name.as_bytes().to_vec();
        Box::pin(async move { Ok(Box::new(Image::from_encoded("image/raw", 1, 1, tag)) as Box<dyn std::any::Any + Send>) })
    });
    let mut req2 = make_request(&mut host2);
    let slots = block_on(async {
        let mut jobs = strassen::prelude::Children::from([
            req2.spawn(sample_pkg::UPSCALE, Image::from_encoded("image/raw", 1, 1, vec![1])),
            req2.spawn(sample_pkg::UPSCALE, Image::from_encoded("image/raw", 1, 1, vec![2])),
            req2.spawn(sample_pkg::UPSCALE, Image::from_encoded("image/raw", 1, 1, vec![3])),
        ]);
        jobs.cancel_slot(1);
        let mut done = Vec::new();
        while let Some((slot, res)) = jobs.next_completed().await {
            assert!(res.is_ok());
            done.push(slot);
        }
        done
    });
    assert_eq!(slots, vec![0, 2], "cancelling slot 1 must not cancel siblings 0 and 2");
    let _ = TensorDesc::contiguous(vec![1, 4], DType::F32);
}
