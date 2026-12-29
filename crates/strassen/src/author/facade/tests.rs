use super::*;

#[cfg(test)]
mod step_sync_tests {
    use super::*;
    use crate::author::multi_stream::{MultiStreamSampler, StreamUpdateSchedule};
    use crate::author::pipeline::{ComputeHost, OperationId, RequestSpec};
    use crate::author::sampler::{Grid, PredictionKind, SamplerKind};
    use crate::exec::HardwareBudget;
    use crate::exec::kv_cache::{KvCacheConfig, KvStorageDType, KvTier};

    fn test_session() -> AuthorSession {
        let engine = crate::Engine::cpu(crate::SmArch::Sm120);
        let spec = RequestSpec::new(
            1,
            OperationId::new("test", "step_sync"),
            HardwareBudget {
                usable_vram_bytes: 8 << 30,
                vram_cap_bytes: None,
                pcie_h2d_gbps: 25.0,
                steps: 4,
                block_compute_ms_hint: 1.0,
            },
        );
        AuthorSession::new(engine, spec)
    }

    /// H3's retake of 2 s (44,869 tokens) on a card with 32 GB: whole while there's room, in 8 parts with 5.5 GiB free (cr-800).
    #[test]
    fn a_step_goes_in_parts_by_what_is_free() {
        let mut session = test_session();
        let mut spec = session.request_spec().clone();
        spec.hw_budget.usable_vram_bytes = 30_613 << 20;
        session.set_request_spec(spec);
        for (there, parts) in [(31_400 << 20, 1), (4_749 << 20, 8)] {
            session.backend_mut().config_mut().oom_limit_bytes = Some(there);
            let budget = there.min(session.backend().engine().vram_budget_bytes());
            let mut host = SessionRequestHost::new(&mut session);
            let said = host.memory_phase(MemoryPhase::PreDenoise { rows: 44_869, ffn_dim: 14_336 });
            assert_eq!((said.ffn_row_stripes, said.vram_budget_bytes), (parts, budget));
        }
    }

    #[test]
    fn what_a_run_leaves_goes_by_its_weights_and_by_the_tensors_there() {
        let store = crate::author::CheckpointWeightStore::new();
        for key in ["first.weight", "second.weight"] {
            store.insert_f32("model", key, [1024, 1024], &[1.0; 1 << 20]).unwrap();
        }
        let mut session = test_session();
        session.rebind_weights(Arc::new(store));
        let mut host = SessionRequestHost::new(&mut session);
        with_request(&mut host, |req| {
            let beside = |req: &mut Request<'_>, layers: &[&str]| {
                let x = TensorDesc::contiguous([1, 1024], DType::F32);
                req.most_beside(&[("x", x)], |ops, v| Ok(vec![layers.iter().try_fold(v[0], |x, key| ops.linear(key, x, 1024))?])).unwrap()
            };
            let (one, both) = (beside(req, &["first"]), beside(req, &["first", "second"]));
            assert!(one < 8 << 30 && one - both >= 4 << 20, "{one}, {both}");
            let there = block_on(req.import(HostTensor::from_f32(&[1.0; 1 << 20], [1024, 1024]).unwrap())).unwrap();
            assert_eq!(one - beside(req, &["first"]), 4 << 20);
            drop(there);
        });
    }

    /// Two blocks of 4 MiB of weights: they come one by one where both have no room, and the values and one block have to have it.
    #[test]
    fn a_run_fits_if_its_smallest_plan_does() {
        let store = crate::author::CheckpointWeightStore::new();
        for block in 0..2 {
            store.insert_f32("model", &format!("blocks.{block}.up.weight"), [1024, 1024], &[1.0; 1 << 20]).unwrap();
        }
        let mut session = test_session();
        session.rebind_weights(Arc::new(store));
        let mut host = SessionRequestHost::new(&mut session);
        let mut fits = |rows: usize, card: u64| {
            let mut spec = host.session().request_spec().clone();
            spec.hw_budget.usable_vram_bytes = card;
            host.session_mut().set_request_spec(spec);
            with_request(&mut host, |req| {
                req.fits(&[("x", TensorDesc::contiguous([rows, 1024], DType::F32))], |ops, v| {
                    Ok(vec![(0..2).try_fold(v[0], |x, block| ops.block(block, "blocks", |blk| blk.linear("up", x, 1024)))?])
                })
                .unwrap()
            })
        };
        assert!(fits(1024, 1 << 30));
        // 64 MiB for each value.
        assert!(!fits(16 << 10, 64 << 20) && fits(16 << 10, 1 << 30));
    }

    #[test]
    fn weights_make_way_for_a_cache_after_idle_scratch_did() {
        let store = crate::author::CheckpointWeightStore::new();
        let layers = ["first", "second"];
        for key in layers {
            store.insert_f32("model", &format!("{key}.weight"), [64, 64], &[1.0; 4096]).unwrap();
        }
        let mut session = test_session();
        session.backend_mut().set_retain_pinned_within_budget(true);
        session.rebind_weights(Arc::new(store));
        let mut host = SessionRequestHost::new(&mut session);
        with_request(&mut host, |req| {
            for key in layers {
                let x = block_on(req.import(HostTensor::from_f32(&[1.0; 1024], [16, 64]).unwrap())).unwrap();
                block_on(req.compute(&x, |ops, v| ops.linear(key, v, 64))).unwrap();
            }
        });
        let backend = host.session().backend();
        let weights = backend.resident_pinned_bytes();
        // More scratch than the cache needs, and next to nothing is free.
        assert!(weights == 2 * 4 * 4096 && backend.idle_scratch_bytes() > 2048);
        let mut spec = host.session().request_spec().clone();
        spec.hw_budget.vram_cap_bytes = Some(weights + 64);
        host.session_mut().set_request_spec(spec);
        let tier = with_request(&mut host, |req| {
            let [k, v] = [1.0, 2.0].map(|x| {
                block_on(req.import(HostTensor::from_f32_as(&[x; 256], [1, 16, 2, 8], DType::Bf16).unwrap())).unwrap()
            });
            let config = KvCacheConfig::new(1)
                .with_storage_dtype(KvStorageDType::Fp8E4m3)
                .with_vram_budget(0)
                .with_host_budget(0)
                .with_vram_budget_without_ram(1 << 20);
            let mut cache = req.create_kv_cache(config).unwrap();
            let tier = cache.write_layer(0, &k, &v).unwrap();
            cache.read_layer(0).unwrap();
            tier
        });
        assert_eq!(tier, KvTier::Vram);
        assert_eq!(host.session().backend().resident_pinned_bytes(), weights / 2, "only as many as it takes");
    }

    #[test]
    fn sample_and_sample_streams_sync_compute_before_each_step_progress() {
        let resolver = MemoryWeightResolver::new();
        let x0_data = HostTensor::from_f32(&[1.0, 2.0, 3.0, 4.0], vec![1, 4]).unwrap();

        // 1. Single-stream `Request::sample`: 4 steps -> `sync_compute` called strictly before
        //    each `on_progress(step, 4, "denoising")`.
        {
            let mut session = test_session();
            let mut host = SessionRequestHost::new(&mut session).with_resolver(&resolver);
            let syncs = Arc::clone(&host.sync_compute_calls);
            let observed: Arc<Mutex<Vec<(usize, usize, usize)>>> = Arc::new(Mutex::new(Vec::new()));
            let obs_cb = Arc::clone(&observed);
            let syncs_cb = Arc::clone(&syncs);
            host = host.with_progress_cb(move |step, total, stage| {
                if stage == "denoising" {
                    obs_cb
                        .lock()
                        .unwrap()
                        .push((step, total, syncs_cb.load(Ordering::SeqCst)));
                }
            });
            let sampler = Sampler::new(
                SamplerKind::Euler,
                Grid::Times {
                    t: vec![0.0, 0.25, 0.5, 0.75, 1.0],
                    increasing: true,
                },
                PredictionKind::Velocity,
            )
            .unwrap()
            .with_progress_stage(Some("denoising"));

            let out = with_request(&mut host, |req| -> AuthorResult<HostTensor> {
                let x0 = block_on(req.import(x0_data.clone()))?;
                let y = block_on(req.sample(x0, &sampler, &(), |_ops, x, _step, _cond| Ok(x)))?;
                block_on(req.readback(&y))
            })
            .expect("single-stream sample succeeds");
            assert_eq!(out.desc().shape, vec![1, 4]);
            assert_eq!(
                *observed.lock().unwrap(),
                vec![(1, 4, 1), (2, 4, 2), (3, 4, 3), (4, 4, 4)]
            );
            assert_eq!(syncs.load(Ordering::SeqCst), 4);
        }

        // 2. Multi-stream `Request::sample_streams`: 4 steps across 2 streams -> `sync_compute`
        //    called strictly once per step BEFORE each `on_progress(step, 4, "denoising")`.
        {
            let mut session = test_session();
            let mut host = SessionRequestHost::new(&mut session).with_resolver(&resolver);
            let syncs = Arc::clone(&host.sync_compute_calls);
            let observed: Arc<Mutex<Vec<(usize, usize, usize)>>> = Arc::new(Mutex::new(Vec::new()));
            let obs_cb = Arc::clone(&observed);
            let syncs_cb = Arc::clone(&syncs);
            host = host.with_progress_cb(move |step, total, stage| {
                if stage == "denoising" {
                    obs_cb
                        .lock()
                        .unwrap()
                        .push((step, total, syncs_cb.load(Ordering::SeqCst)));
                }
            });
            let s0 = StreamUpdateSchedule::from_dts(vec![0.25, 0.25, 0.25, 0.25]).unwrap();
            let s1 = StreamUpdateSchedule::from_dts(vec![0.1, 0.1, 0.1, 0.1]).unwrap();
            let base = Sampler::new(
                SamplerKind::Euler,
                Grid::Times {
                    t: vec![0.0, 0.25, 0.5, 0.75, 1.0],
                    increasing: true,
                },
                PredictionKind::Velocity,
            )
            .unwrap()
            .with_progress_stage(Some("denoising"));
            let ms = MultiStreamSampler::from_base(base, vec![s0, s1]).unwrap();

            let outs = with_request(&mut host, |req| -> AuthorResult<Vec<HostTensor>> {
                let a = block_on(req.import(x0_data.clone()))?;
                let b = block_on(req.import(x0_data.clone()))?;
                let ys = block_on(req.sample_streams(
                    vec![a, b],
                    &ms,
                    &(),
                    |_ops, xs, _step, _cond| Ok(vec![Some(xs[0]), Some(xs[1])]),
                ))?;
                Ok(vec![block_on(req.readback(&ys[0]))?, block_on(req.readback(&ys[1]))?])
            })
            .expect("multi-stream sample_streams succeeds");
            assert_eq!(outs.len(), 2);
            assert_eq!(
                *observed.lock().unwrap(),
                vec![(1, 4, 1), (2, 4, 2), (3, 4, 3), (4, 4, 4)]
            );
            assert_eq!(syncs.load(Ordering::SeqCst), 4);
        }
    }

    #[test]
    fn a_passs_large_outputs_leave_when_later_steps_read_them() {
        // Two of 256 MiB, and two of half that. The last output is small, and nothing reads it.
        for (row, left) in [(1 << 26, 2), (1 << 25, 0)] {
            let resolver = MemoryWeightResolver::new();
            let mut session = test_session();
            let mut host = SessionRequestHost::new(&mut session).with_resolver(&resolver);
            host.as_on_card = Some(Vec::new());
            with_request(&mut host, |req| {
                let x = req.zeros(TensorDesc::contiguous([1, row], DType::F32))?;
                block_on(req.compute_many(&x, |o, x| {
                    let key = o.reshape(x, [row, 1])?;
                    let value = o.reshape(key, [1, row])?;
                    Ok(vec![key, value, o.slice(value, 1, 0, 4)?])
                }))
                .map(|made| assert_eq!(made.len(), 3))
            })
            .unwrap();
            assert_eq!(host.as_on_card.take().unwrap(), [(0, left)]);
        }
    }

    #[test]
    fn a_steps_large_inputs_are_read_where_they_lie_while_theyre_on_the_card() {
        const STEPS: usize = 3;
        let base = || {
            let t = (0..=STEPS).map(|i| i as f32 / STEPS as f32).collect();
            Sampler::new(SamplerKind::Euler, Grid::Times { t, increasing: true }, PredictionKind::Velocity).unwrap()
        };
        // The first one is used up before the block, so it would only take room from it.
        fn sum<'g>(o: &Ops<'g>, x: Value<'g>, keys: &[Value<'g>]) -> AuthorResult<Value<'g>> {
            let add = |o: &Ops<'g>, x, key| o.add(x, o.slice(key, 1, 0, 4)?);
            let x = add(o, x, keys[0])?;
            o.block(0, "blocks", |o| keys[1..].iter().try_fold(x, |x, &key| add(o, x, key)))
        }
        // 256 MiB each, and half of that together with a small one.
        for (key, held) in [(1 << 26, 2), (1 << 25, 0)] {
            for way in ["sample", "sample_streams", "advance"] {
                let resolver = MemoryWeightResolver::new();
                let mut session = test_session();
                let mut host = SessionRequestHost::new(&mut session).with_resolver(&resolver);
                host.as_on_card = Some(Vec::new());
                with_request(&mut host, |req| {
                    let f32s = |n| TensorDesc::contiguous([1, n], DType::F32);
                    let x = req.zeros(f32s(4))?;
                    let keys = vec![req.zeros(f32s(1 << 20))?, req.zeros(f32s(key))?, req.zeros(f32s(key))?];
                    match way {
                        "sample" => {
                            block_on(req.sample(x, &base(), &keys, |o, x, _, keys| sum(o, x, &keys)))?;
                        }
                        "sample_streams" => {
                            let dts = || StreamUpdateSchedule::from_dts(vec![0.5; STEPS]).unwrap();
                            let sampler = MultiStreamSampler::from_base(base(), vec![dts(), dts()]).unwrap();
                            let xs = vec![x, req.zeros(f32s(4))?];
                            block_on(req.sample_streams(xs, &sampler, &keys, |o, xs, _, keys| {
                                Ok(vec![Some(sum(o, xs[0], &keys)?), Some(xs[1])])
                            }))?;
                        }
                        _ => {
                            let mut state = block_on(req.state(x))?;
                            for _ in 0..STEPS {
                                block_on(req.advance(&mut state, &keys, |o, x, keys| sum(o, x, &keys)))?;
                            }
                        }
                    }
                    AuthorResult::Ok(())
                })
                .unwrap();
                assert_eq!(host.as_on_card.take().unwrap(), [(held, 0), (0, 0), (held, 0)], "{way}");
            }
        }
    }
}

#[cfg(test)]
mod distributed_tests {
    use std::sync::Condvar;
    use std::time::Duration;

    use super::*;
    use crate::author::pipeline::{OperationId, RequestSpec};
    use crate::exec::HardwareBudget;

    struct MockGangBus {
        world_size: usize,
        broadcast_calls: AtomicUsize,
        gather_calls: AtomicUsize,
        broadcasts: Mutex<Vec<Vec<u8>>>,
        bcast_cv: Condvar,
        gathers: Mutex<Vec<Vec<Option<Vec<u8>>>>>,
        gather_cv: Condvar,
    }

    impl MockGangBus {
        fn new(world_size: usize) -> Arc<Self> {
            Arc::new(Self {
                world_size,
                broadcast_calls: AtomicUsize::new(0),
                gather_calls: AtomicUsize::new(0),
                broadcasts: Mutex::new(Vec::new()),
                bcast_cv: Condvar::new(),
                gathers: Mutex::new(Vec::new()),
                gather_cv: Condvar::new(),
            })
        }

        fn broadcast(&self, rank: usize, seq: usize, rank0_payload: Option<&[u8]>) -> AuthorResult<Vec<u8>> {
            self.broadcast_calls.fetch_add(1, Ordering::SeqCst);
            let mut slots = self.broadcasts.lock().unwrap();
            if rank == 0 {
                let bytes = rank0_payload.expect("rank 0 payload").to_vec();
                assert_eq!(slots.len(), seq);
                slots.push(bytes.clone());
                self.bcast_cv.notify_all();
                Ok(bytes)
            } else {
                assert!(rank0_payload.is_none());
                let (guard, timeout) = self
                    .bcast_cv
                    .wait_timeout_while(slots, Duration::from_secs(5), |s| s.len() <= seq)
                    .unwrap();
                assert!(!timeout.timed_out(), "rank {rank} timed out on broadcast seq {seq}");
                Ok(guard[seq].clone())
            }
        }

        fn gather_ragged(
            &self,
            rank: usize,
            seq: usize,
            local_payload: &[u8],
            rank_byte_counts: &[usize],
        ) -> AuthorResult<Option<Vec<u8>>> {
            self.gather_calls.fetch_add(1, Ordering::SeqCst);
            assert_eq!(rank_byte_counts.len(), self.world_size);
            assert_eq!(local_payload.len(), rank_byte_counts[rank]);
            let mut rounds = self.gathers.lock().unwrap();
            while rounds.len() <= seq {
                rounds.push(vec![None; self.world_size]);
            }
            rounds[seq][rank] = Some(local_payload.to_vec());
            self.gather_cv.notify_all();
            if rank == 0 {
                let (guard, timeout) = self
                    .gather_cv
                    .wait_timeout_while(rounds, Duration::from_secs(5), |r| r[seq].iter().any(Option::is_none))
                    .unwrap();
                assert!(!timeout.timed_out(), "rank 0 timed out on gather seq {seq}");
                let mut out = Vec::new();
                for (r, &expected) in rank_byte_counts.iter().enumerate() {
                    let piece = guard[seq][r].as_ref().expect("populated");
                    assert_eq!(piece.len(), expected);
                    out.extend_from_slice(piece);
                }
                Ok(Some(out))
            } else {
                Ok(None)
            }
        }
    }

    struct MockGangTransport {
        rank_cfg: UlyssesRankConfig,
        bus: Arc<MockGangBus>,
        bcast_seq: usize,
        gather_seq: usize,
    }

    impl MockGangTransport {
        fn new(rank: usize, world_size: usize, bus: Arc<MockGangBus>) -> Self {
            Self { rank_cfg: UlyssesRankConfig { rank, world_size }, bus, bcast_seq: 0, gather_seq: 0 }
        }
    }

    impl UlyssesTransport for MockGangTransport {
        fn ulysses_rank(&self) -> UlyssesRankConfig { self.rank_cfg }
        fn ulysses_broadcast_bytes(&mut self, rank0_payload: Option<&[u8]>) -> AuthorResult<Vec<u8>> {
            let seq = self.bcast_seq;
            self.bcast_seq += 1;
            self.bus.broadcast(self.rank_cfg.rank, seq, rank0_payload)
        }
        fn ulysses_gather_bytes_ragged(
            &mut self,
            local_payload: &[u8],
            rank_byte_counts: &[usize],
        ) -> AuthorResult<Option<Vec<u8>>> {
            let seq = self.gather_seq;
            self.gather_seq += 1;
            self.bus.gather_ragged(self.rank_cfg.rank, seq, local_payload, rank_byte_counts)
        }
    }

    fn make_session(req_id: u64) -> (AuthorSession, CancelToken) {
        let spec = RequestSpec::new(
            req_id,
            OperationId::new("test", "distributed"),
            HardwareBudget {
                usable_vram_bytes: 1 << 30,
                vram_cap_bytes: None,
                pcie_h2d_gbps: 25.0,
                steps: 4,
                block_compute_ms_hint: 1.0,
            },
        );
        let tok = spec.cancel_token();
        (AuthorSession::new(crate::Engine::cpu(crate::SmArch::Sm120), spec), tok)
    }

    fn run_gang<R: Send>(
        world_size: usize,
        f: impl Fn(usize, &mut Request<'_>) -> R + Sync,
    ) -> (Vec<R>, Arc<MockGangBus>) {
        let bus = MockGangBus::new(world_size);
        let results = std::thread::scope(|s| {
            let handles: Vec<_> = (0..world_size)
                .map(|rank| {
                    let bus = Arc::clone(&bus);
                    let f = &f;
                    s.spawn(move || {
                        let resolver = MemoryWeightResolver::new();
                        let (mut session, _) = make_session(100 + rank as u64);
                        let mut host = SessionRequestHost::new(&mut session)
                            .with_resolver(&resolver)
                            .with_ulysses_transport(MockGangTransport::new(rank, world_size, bus));
                        with_request(&mut host, |req| f(rank, req))
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        (results, bus)
    }

    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    struct SampleMeta {
        tag: String,
        steps: usize,
        flags: Vec<bool>,
    }

    #[test]
    fn single_gpu_zero_collective_and_zero_d2h_invariant() {
        let resolver = MemoryWeightResolver::new();
        let (mut session, _) = make_session(1);
        let bus = MockGangBus::new(1);
        let mut host = SessionRequestHost::new(&mut session)
            .with_resolver(&resolver)
            .with_ulysses_transport(MockGangTransport::new(0, 1, Arc::clone(&bus)));
        let ht = HostTensor::from_f32(&[1.5, -2.25, 3.75, 0.5], [2, 2]).unwrap();
        let expected_import_bytes = ht.byte_len() as u64;

        with_request(&mut host, |req| -> AuthorResult<()> {
            assert!(!req.distributed().is_distributed());
            assert!(req.distributed().is_leader());
            assert!(!req.distributed().is_follower());
            assert!(req.distributed().all_true(true)?);
            assert!(!req.distributed().all_true(false)?);

            let meta = SampleMeta { tag: "solo".into(), steps: 8, flags: vec![true, false] };
            assert_eq!(req.distributed().broadcast_tensors(Some(vec![ht.clone()]))?, vec![ht.clone()]);
            let plan = DistributedPlan::new(meta.clone()).with_tensor(ht.clone()).with_blob(vec![7, 8, 9]);
            let got = req.distributed().broadcast_plan(Some(plan))?;
            assert_eq!((got.meta, got.tensors, got.blobs), (meta, vec![ht.clone()], vec![vec![7, 8, 9]]));

            let dev = block_on(req.import(ht.clone()))?;
            let dev = block_on(req.distributed().broadcast_device_tensor(Some(dev), Some(DType::Bf16)))?;
            assert_eq!((dev.dtype(), dev.shape()), (DType::F32, [2, 2].as_slice()));

            let out = block_on(req.distributed().leader_prepare_then_run(
                async |_| Ok(LeaderPrep::Proceed { plan: DistributedPlan::new(42u32), leader_local: dev }),
                async |_, p, local| {
                    assert_eq!((p.meta, local.expect("local").dtype()), (42u32, DType::F32));
                    Ok("ran")
                },
            ))?;
            assert_eq!(out, DistributedRun::Leader("ran"));

            let short = block_on(req.distributed().leader_prepare_then_run(
                async |_| Ok(LeaderPrep::<u32, (), _>::ShortCircuit("skipped")),
                async |_, _, _| unreachable!("ShortCircuit must not call run"),
            ))?;
            assert_eq!(short, DistributedRun::Leader("skipped"));
            Ok(())
        })
        .unwrap();

        assert_eq!((bus.broadcast_calls.load(Ordering::SeqCst), bus.gather_calls.load(Ordering::SeqCst)), (0, 0));
        let totals = host.transfer_totals();
        assert_eq!(totals.total_d2h_bytes(), 0);
        assert_eq!(totals.total_h2d_bytes(), expected_import_bytes);
    }

    #[test]
    fn multi_rank_collectives_plan_device_tensor_and_corruption_rejection() {
        let meta = SampleMeta { tag: "gang-3".into(), steps: 12, flags: vec![true, true, false] };
        let t_f32 = HostTensor::from_f32(&[1.0, -2.5, 3.25, 4.0], [2, 2]).unwrap();
        let t_bf16 = HostTensor::from_f32_as(&[0.5, -1.0, 2.0, -4.0], [1, 2, 2], DType::Bf16)
            .unwrap()
            .with_layout(Layout::Nhwc);
        let t_empty = HostTensor::from_f32(&[], [0]).unwrap();
        let pos_blob: Vec<u8> = [1.25_f64, -3.5_f64, 42.0_f64].iter().flat_map(|v| v.to_le_bytes()).collect();
        let dev_src = HostTensor::from_f32(&[1.0, -0.5, 2.25, 3.5], [1, 4]).unwrap();

        let (res, _) = run_gang(3, |rank, req| -> AuthorResult<()> {
            assert!(req.distributed().is_distributed());
            assert_eq!((req.distributed().is_leader(), req.distributed().is_follower()), (rank == 0, rank > 0));
            assert!(req.distributed().all_true(true)?);
            assert!(!req.distributed().all_true(rank != 1)?);
            assert!(!req.distributed().all_true(rank != 0)?);

            let ts = req.distributed().broadcast_tensors(
                (rank == 0).then(|| vec![t_f32.clone(), t_bf16.clone(), t_empty.clone()]),
            )?;
            assert_eq!(ts, vec![t_f32.clone(), t_bf16.clone(), t_empty.clone()]);
            assert_eq!(ts[1].layout(), Layout::Nhwc);

            let p = req.distributed().broadcast_plan((rank == 0).then(|| {
                DistributedPlan::new(meta.clone())
                    .with_tensor(t_f32.clone())
                    .with_tensor(t_bf16.clone())
                    .with_blob(pos_blob.clone())
            }))?;
            assert_eq!((p.meta, p.tensors, p.blobs), (meta.clone(), vec![t_f32.clone(), t_bf16.clone()], vec![pos_blob.clone()]));

            let r0_dev = if rank == 0 { Some(block_on(req.import(dev_src.clone()))?) } else { None };
            let dev_out = block_on(req.distributed().broadcast_device_tensor(r0_dev, Some(DType::Bf16)))?;
            assert_eq!(dev_out.dtype(), if rank == 0 { DType::F32 } else { DType::Bf16 });
            assert_eq!(block_on(req.readback(&dev_out))?.to_f32()?, vec![1.0, -0.5, 2.25, 3.5]);
            Ok(())
        });
        for r in res {
            r.unwrap();
        }

        let valid = encode_distributed_plan(&DistributedPlan::new(meta).with_tensor(t_f32).with_blob(pos_blob)).unwrap();
        assert!(decode_distributed_plan::<SampleMeta>(&valid[..2]).is_err());
        assert!(decode_distributed_plan::<SampleMeta>(&valid[..valid.len() - 1]).is_err());
        let mut extra = valid.clone();
        extra.push(0xAA);
        assert!(decode_distributed_plan::<SampleMeta>(&extra).is_err());
        let hdr_len = u32::from_le_bytes(valid[..4].try_into().unwrap()) as usize;
        for bad_len in [4u64, u64::MAX] {
            let mut bad = valid.clone();
            bad[4 + hdr_len..4 + hdr_len + 8].copy_from_slice(&bad_len.to_le_bytes());
            assert!(decode_distributed_plan::<SampleMeta>(&bad).is_err());
        }
        // Forged header with huge `blob_count` must fail BEFORE `Vec::with_capacity` OOMs.
        let forged_hdr = format!(
            r#"{{"meta":{{"tag":"dos","steps":1,"flags":[]}},"tensor_descs":[],"blob_count":{}}}"#,
            usize::MAX
        );
        let mut forged = Vec::with_capacity(4 + forged_hdr.len());
        forged.extend_from_slice(&(forged_hdr.len() as u32).to_le_bytes());
        forged.extend_from_slice(forged_hdr.as_bytes());
        assert!(decode_distributed_plan::<SampleMeta>(&forged).is_err());
    }

    #[test]
    fn multi_rank_leader_prepare_then_run_all_outcomes() {
        // 1. Proceed
        let prep_calls = AtomicUsize::new(0);
        let run_calls = AtomicUsize::new(0);
        let (out, _) = run_gang(2, |_, req| {
            block_on(req.distributed().leader_prepare_then_run(
                async |_| {
                    prep_calls.fetch_add(1, Ordering::SeqCst);
                    Ok(LeaderPrep::Proceed {
                        plan: DistributedPlan::new("go".to_owned())
                            .with_tensor(HostTensor::from_f32(&[3.0, 4.0], [2]).unwrap()),
                        leader_local: 99usize,
                    })
                },
                async |req, plan, local| {
                    run_calls.fetch_add(1, Ordering::SeqCst);
                    assert_eq!((plan.meta.as_str(), plan.tensors[0].to_f32()?), ("go", vec![3.0, 4.0]));
                    assert_eq!(local, req.distributed().is_leader().then_some(99usize));
                    Ok(local.unwrap_or(0) + 1)
                },
            ))
        });
        assert_eq!((prep_calls.load(Ordering::SeqCst), run_calls.load(Ordering::SeqCst)), (1, 2));
        assert_eq!(out[0].as_ref().unwrap(), &DistributedRun::Leader(100));
        assert_eq!(out[1].as_ref().unwrap(), &DistributedRun::FollowerDone);

        // 2. ShortCircuit
        let sc_runs = AtomicUsize::new(0);
        let (out, _) = run_gang(2, |_, req| {
            block_on(req.distributed().leader_prepare_then_run(
                async |_| Ok(LeaderPrep::<String, (), _>::ShortCircuit("passthrough".to_owned())),
                async |_, _, _| { sc_runs.fetch_add(1, Ordering::SeqCst); Ok(String::new()) },
            ))
        });
        assert_eq!(sc_runs.load(Ordering::SeqCst), 0);
        assert_eq!(out[0].as_ref().unwrap(), &DistributedRun::Leader("passthrough".to_owned()));
        assert_eq!(out[1].as_ref().unwrap(), &DistributedRun::FollowerDone);

        // 3. LeaderFailed (unblocks followers cleanly with Cancelled, preserves rank-0 error type)
        let (out, _) = run_gang(2, |_, req| {
            block_on(req.distributed().leader_prepare_then_run(
                async |_| -> AuthorResult<LeaderPrep<String, (), ()>> {
                    Err(AuthorError::MissingWeight { slot: "upscaler".into(), key: "conv_in.weight".into() })
                },
                async |_, _, _| unreachable!("must not run"),
            ))
        });
        assert!(matches!(out[0], Err(AuthorError::MissingWeight { ref slot, .. }) if slot == "upscaler"));
        assert!(matches!(out[1], Err(AuthorError::Cancelled)));

        // 4. Paused inside shared run
        fn paused<T: std::fmt::Debug>(out: &AuthorResult<T>) -> (Option<Vec<u8>>, usize, usize) {
            match out {
                Err(AuthorError::Paused { state, next_step, total_steps }) => (state.as_ref().map(|s| s.bytes().to_vec()), *next_step, *total_steps),
                other => panic!("not paused: {other:?}"),
            }
        }
        let (out, _) = run_gang(2, |_, req| {
            block_on(req.distributed().leader_prepare_then_run(
                async |_| Ok(LeaderPrep::Proceed { plan: DistributedPlan::new(8usize), leader_local: () }),
                async |req, p, _| {
                    let bytes: &[u8] = if req.distributed().is_leader() { b"ckpt" } else { &[] };
                    req.finish_paused(bytes, 3, p.meta)
                },
            ))
        });
        assert_eq!((paused(&out[0]), paused(&out[1])), ((Some(b"ckpt".to_vec()), 3, 8), (None, 3, 8)));

        // 5a. Paused inside rank-0 prepare broadcasts LeaderPaused so followers exit cleanly
        let (out, _) = run_gang(2, |_, req| {
            block_on(req.distributed().leader_prepare_then_run(
                async |req| -> AuthorResult<LeaderPrep<u32, (), ()>> {
                    req.finish_paused(b"prep-ckpt", 1, 4)?;
                    unreachable!("finish_paused returns Err(Paused)")
                },
                async |_, _, _| unreachable!("must not run"),
            ))
        });
        assert_eq!((paused(&out[0]), paused(&out[1])), ((Some(b"prep-ckpt".to_vec()), 1, 4), (None, 1, 4)));

        // 5b. All cancellation variants inside rank-0 prepare emit ZERO trailing NCCL calls
        for kind in 0..3u8 {
            let bus = MockGangBus::new(2);
            let resolver = MemoryWeightResolver::new();
            let (mut session, tok) = make_session(240 + u64::from(kind));
            let mut host = SessionRequestHost::new(&mut session)
                .with_resolver(&resolver)
                .with_ulysses_transport(MockGangTransport::new(0, 2, Arc::clone(&bus)));
            let res = with_request(&mut host, |req| {
                block_on(req.distributed().leader_prepare_then_run(
                    async |_| -> AuthorResult<LeaderPrep<u32, (), ()>> {
                        match kind {
                            0 => {
                                tok.cancel();
                                Err(AuthorError::Cancelled)
                            }
                            1 => Err(AuthorError::Exec(crate::exec::ExecError::Cancelled)),
                            _ => Err(AuthorError::Strassen(crate::Error::Cancelled)),
                        }
                    },
                    async |_, _, _| unreachable!("must not run"),
                ))
            });
            assert!(matches!(
                res,
                Err(AuthorError::Cancelled
                    | AuthorError::Exec(crate::exec::ExecError::Cancelled)
                    | AuthorError::Strassen(crate::Error::Cancelled))
            ));
            assert_eq!((bus.broadcast_calls.load(Ordering::SeqCst), bus.gather_calls.load(Ordering::SeqCst)), (0, 0));
        }
    }

    #[test]
    fn gather_row_shards_f32_counterexample_multi_rank_empty_shards_and_error_agreement() {
        // 1. Single-GPU: zero collectives and exact validation.
        let global_seq = 137usize;
        let target_indices: Vec<usize> = (19..112).collect();
        let cols = 4usize;
        let mut orig: Vec<f32> = (0..target_indices.len() * cols)
            .map(|i| (i as f32) * 0.25 - 3.0)
            .collect();
        orig[3] = -0.0_f32;
        {
            let resolver = MemoryWeightResolver::new();
            let (mut session, _) = make_session(300);
            let bus = MockGangBus::new(1);
            let mut host = SessionRequestHost::new(&mut session)
                .with_resolver(&resolver)
                .with_ulysses_transport(MockGangTransport::new(0, 1, Arc::clone(&bus)));
            let plan = UlyssesRowShardPlan::build(global_seq, UlyssesRankConfig::single(), &target_indices);
            with_request(&mut host, |req| -> AuthorResult<()> {
                let got = req
                    .distributed()
                    .gather_row_shards_f32(&plan, &orig, target_indices.len(), cols)?
                    .expect("single rank returns Some");
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    orig.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
                assert!(req
                    .distributed()
                    .gather_row_shards_f32(&plan, &orig[..orig.len() - 1], target_indices.len(), cols)
                    .is_err());
                Ok(())
            })
            .unwrap();
            assert_eq!((bus.broadcast_calls.load(Ordering::SeqCst), bus.gather_calls.load(Ordering::SeqCst)), (0, 0));
        }

        // 2. Distributed counterexample (137 -> 69, target 19..112 -> 50 & 43 rows) + separate
        //    video/audio noncontiguous & empty-rank streams across world sizes 2, 4, 7, 8.
        let audio_indices = vec![20usize, 21, 22, 23, 24, 25];
        let video_indices = vec![2usize, 3, 18, 68, 69, 70, 12, 13, 130, 136];
        let orig_a: Vec<f32> = (0..audio_indices.len() * 3).map(|i| -(i as f32) - 0.5).collect();
        let orig_v: Vec<f32> = (0..video_indices.len() * 5).map(|i| (i as f32) * 1.5 + 0.125).collect();

        for ws in [2usize, 4, 7, 8] {
            let (results, _) = run_gang(ws, |rank, req| -> AuthorResult<(Option<Vec<f32>>, Option<Vec<f32>>, Option<Vec<f32>>)> {
                let rc = req.distributed().rank();
                let plan_ce = UlyssesRowShardPlan::build(global_seq, rc, &target_indices);
                if ws == 2 {
                    assert_eq!(plan_ce.rank_row_counts, vec![50, 43]);
                }
                let local_ce = if plan_ce.local_row_count > 0 {
                    plan_ce.gather_local_rows_f32(&orig, cols)
                } else {
                    Vec::new()
                };
                let g_ce = req
                    .distributed()
                    .gather_row_shards_f32(&plan_ce, &local_ce, target_indices.len(), cols)?;

                let plan_a = UlyssesRowShardPlan::build(global_seq, rc, &audio_indices);
                let local_a = if plan_a.local_row_count > 0 {
                    plan_a.gather_local_rows_f32(&orig_a, 3)
                } else {
                    Vec::new()
                };
                let g_a = req
                    .distributed()
                    .gather_row_shards_f32(&plan_a, &local_a, audio_indices.len(), 3)?;

                let plan_v = UlyssesRowShardPlan::build(global_seq, rc, &video_indices);
                let local_v = if plan_v.local_row_count > 0 {
                    plan_v.gather_local_rows_f32(&orig_v, 5)
                } else {
                    Vec::new()
                };
                let g_v = req
                    .distributed()
                    .gather_row_shards_f32(&plan_v, &local_v, video_indices.len(), 5)?;

                if rank > 0 {
                    assert!(g_ce.is_none() && g_a.is_none() && g_v.is_none());
                }
                Ok((g_ce, g_a, g_v))
            });
            let (r0_ce, r0_a, r0_v) = results[0].as_ref().unwrap();
            assert_eq!(
                r0_ce.as_ref().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                orig.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "ws={ws} counterexample roundtrip mismatch"
            );
            assert_eq!(r0_a.as_ref().unwrap(), &orig_a, "ws={ws} audio roundtrip mismatch");
            assert_eq!(r0_v.as_ref().unwrap(), &orig_v, "ws={ws} video roundtrip mismatch");
            for r in &results[1..] {
                assert_eq!(r.as_ref().unwrap(), &(None, None, None));
            }
        }

        // 3. Cross-rank error agreement: rank 1 passes wrong shard length -> ALL ranks return Err
        //    after the 1 preflight gather + 1 broadcast, NEVER entering the payload gather!
        let (bad_len_out, bad_len_bus) = run_gang(2, |rank, req| {
            let plan = UlyssesRowShardPlan::build(global_seq, req.distributed().rank(), &target_indices);
            let mut local = plan.gather_local_rows_f32(&orig, cols);
            if rank == 1 {
                local.pop();
            }
            req.distributed()
                .gather_row_shards_f32(&plan, &local, target_indices.len(), cols)
        });
        assert!(bad_len_out[0].is_err() && bad_len_out[1].is_err());
        // Only 1 preflight gather per rank (= 2 calls) + 1 broadcast per rank (= 2 calls), ZERO payload gather.
        assert_eq!(bad_len_bus.gather_calls.load(Ordering::SeqCst), 2);
        assert_eq!(bad_len_bus.broadcast_calls.load(Ordering::SeqCst), 2);

        // 4. Cross-rank error agreement: empty rank accidentally passes 1-row zero placeholder -> ALL ranks fail cleanly!
        let (empty_err_out, empty_err_bus) = run_gang(4, |rank, req| {
            let plan = UlyssesRowShardPlan::build(global_seq, req.distributed().rank(), &audio_indices);
            // Rank 3 has local_row_count == 0; passing gather_local_rows_f32 (placeholder len = 3) must fail!
            let local = if plan.local_row_count > 0 || rank == 3 {
                plan.gather_local_rows_f32(&orig_a, 3)
            } else {
                Vec::new()
            };
            req.distributed()
                .gather_row_shards_f32(&plan, &local, audio_indices.len(), 3)
        });
        assert!(empty_err_out.iter().all(Result::is_err));
        assert_eq!(empty_err_bus.gather_calls.load(Ordering::SeqCst), 4);
        assert_eq!(empty_err_bus.broadcast_calls.load(Ordering::SeqCst), 4);

        // 5. Cross-rank plan disagreement: rank 1 uses different target indices -> ALL ranks fail cleanly!
        let (disagree_out, disagree_bus) = run_gang(2, |rank, req| {
            let indices: Vec<usize> = if rank == 0 {
                (19..112).collect()
            } else {
                (20..113).collect()
            };
            let plan = UlyssesRowShardPlan::build(global_seq, req.distributed().rank(), &indices);
            let local = plan.gather_local_rows_f32(&orig, cols);
            req.distributed()
                .gather_row_shards_f32(&plan, &local, indices.len(), cols)
        });
        assert!(disagree_out[0].is_err() && disagree_out[1].is_err());
        assert_eq!(disagree_bus.gather_calls.load(Ordering::SeqCst), 2);
        assert_eq!(disagree_bus.broadcast_calls.load(Ordering::SeqCst), 2);
    }
}
