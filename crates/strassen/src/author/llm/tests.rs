use super::*;

#[cfg(test)]
mod video_encoding_tests {
    use super::*;
    use crate::author::media::{ArtifactStore, RationalFps, VideoSpec};
    use crate::author::net::MemoryWeightResolver;
    use crate::exec::graph::TensorDesc;

    #[test]
    fn media_to_info_preserves_video_source_fps_timestamps_and_separate_sample_fps() {
        let mut store = ArtifactStore::new();
        let spec = VideoSpec::mp4(32, 32, RationalFps::new(24_000, 1000));
        let frames: Vec<HostTensor> = (0..25)
            .map(|i| {
                HostTensor::from_raw(
                    TensorDesc::contiguous(vec![32, 32, 3], DType::U8),
                    vec![(i as u8).saturating_mul(10); 32 * 32 * 3],
                )
                .unwrap()
            })
            .collect();
        let video = store.register_video(&spec, frames, None).unwrap();
        let explicit_ts: Vec<f64> = (0..25).map(|i| f64::from(i) / 24.0).collect();
        let media = Media::Video {
            video,
            fps: 2.0,
            frame_times: explicit_ts.clone(),
        };
        let info = media_to_info(&media);
        assert_eq!(info.kind, MediaKind::Video);
        assert_eq!(info.frames, 25);
        assert!((info.fps - 24.0).abs() < 1e-4, "source fps must be 24.0, got {}", info.fps);
        assert_eq!(info.sample_fps, Some(2.0), "target sample_fps must stay separate");
        assert_eq!(info.frame_times, explicit_ts);
    }

    #[test]
    fn video_vision_encoding_isolates_frame_pairs_with_zero_cross_pair_attention() {
        use std::sync::{Arc, Mutex};

        use crate::author::facade::SessionRequestHost;
        use crate::author::ops::Attn;
        use crate::author::pipeline::RequestSpec;
        use crate::author::session::AuthorSession;
        use crate::{Engine, SmArch};

        fn dummy_forward<'g>(
            _o: &Ops<'g>,
            _t: &Toks<'g>,
            _p: &Pos<'g>,
            _kv: &mut Kv<'g>,
        ) -> AuthorResult<LmOut<'g>> {
            Err(AuthorError::Unsupported {
                op: "dummy_forward".into(),
                detail: "not invoked by vision-only isolation test".into(),
            })
        }

        // Mock MediaFn that runs real dense self-attention across ALL patches in one `Patches`
        // invocation (`grid.temporal` pairs). If multiple video pairs were encoded in a single
        // sequence, changing pair 1's pixels would contaminate pair 0's output via attention;
        // with per-pair isolation (`grid.temporal == 1`), pair 0's output is bit-exact invariant
        // to pair 1!
        fn cross_patch_attn_pair<'g>(o: &Ops<'g>, a: &Patches<'g>) -> AuthorResult<MediaRows<'g>> {
            assert_eq!(
                a.grid.temporal, 1,
                "each video frame pair must be encoded independently with grid.temporal == 1"
            );
            // `[2, 3, 16, 16]` -> `[1, 4, 1, 384]` dense self-attention across all patches in call -> `[1, 4]`
            let flat = o.reshape(a.data, [1, 4, 1, 384])?;
            let attn = o.attention(flat, &[(flat, flat)], &Attn::new(1, 1, 384))?;
            let attn_flat = o.reshape(attn, [1536])?;
            let first4 = o.slice(attn_flat, 0, 0, 4)?;
            let row = o.reshape(first4, [1, 4])?;
            Ok(MediaRows {
                primary: row,
                deepstack: Vec::new(),
            })
        }

        fn two_pair_layout(_f: &SlotFacts, _m: &MediaInfo) -> AuthorResult<MediaLayout> {
            let tf = MediaTransform {
                width: 16,
                height: 16,
                mean: [0.0; 3],
                std: [1.0; 3],
                patch_size: 8,
                temporal_patch_size: 2,
                merge_size: 2,
            };
            let pos = MediaPositions {
                dims: [1, 1, 1],
                temporal: vec![0],
                height: vec![0],
                width: vec![0],
            };
            Ok(MediaLayout {
                pieces: vec![
                    MediaPiece::Delimiter(vec![1]),
                    MediaPiece::Span {
                        source: SourceRange {
                            start: 0,
                            end: 13,
                            times: vec![0.0, 0.5],
                        },
                        transform: tf.clone(),
                        positions: pos.clone(),
                        rows: 1,
                    },
                    MediaPiece::Delimiter(vec![2]),
                    MediaPiece::Delimiter(vec![1]),
                    MediaPiece::Span {
                        source: SourceRange {
                            start: 24,
                            end: 25,
                            times: vec![1.0, 1.0],
                        },
                        transform: tf,
                        positions: pos,
                        rows: 1,
                    },
                    MediaPiece::Delimiter(vec![2]),
                ],
            })
        }

        static TEST_LM: Lm = Lm {
            forward: dummy_forward,
            media: Some(MediaModel {
                layout: two_pair_layout,
                encode: cross_patch_attn_pair,
                positions: None,
            }),
            draft: None,
            chat_dialect: None,
        };

        let encode_with_pair1 = |pair1_val: u8| -> Vec<f32> {
            let mut store = ArtifactStore::new();
            let spec = VideoSpec::mp4(16, 16, RationalFps::new(24_000, 1000));
            let mut frames = Vec::with_capacity(25);
            for i in 0..25 {
                let v = if i < 16 { 64u8 } else { pair1_val };
                frames.push(
                    HostTensor::from_raw(
                        TensorDesc::contiguous(vec![16, 16, 3], DType::U8),
                        vec![v; 16 * 16 * 3],
                    )
                    .unwrap(),
                );
            }
            let video = store.register_video(&spec, frames, None).unwrap();
            let media = Media::Video {
                video,
                fps: 2.0,
                frame_times: (0..25).map(|i| f64::from(i) / 24.0).collect(),
            };
            let layout = two_pair_layout(
                &SlotFacts::new("v", serde_json::json!({})),
                &media_to_info(&media),
            )
            .unwrap();
            let span = MediaSpan {
                media_index: 0,
                media,
                start: 0,
                len: 6,
                digest: [0u8; 32],
            };
            let tokens = Tokens::from_parts(
                vec![1, 10, 2, 1, 10, 2],
                vec![span],
                vec![
                    TokenKind::Special,
                    TokenKind::Vision,
                    TokenKind::Special,
                    TokenKind::Special,
                    TokenKind::Vision,
                    TokenKind::Special,
                ],
                vec![0, 1, 2, 3, 4, 5],
                Vec::new(),
                Some("v".to_owned()),
                None,
                None,
                String::new(),
                String::new(),
                0,
            )
            .with_media_mrope(vec![layout], None, 6);

            let engine = Engine::cpu(SmArch::Sm89);
            let spec_req = RequestSpec::new(
                1,
                crate::author::pipeline::OperationId::new("test", "vision_isolation"),
                crate::exec::HardwareBudget {
                    usable_vram_bytes: 1 << 30,
                    vram_cap_bytes: None,
                    pcie_h2d_gbps: 25.0,
                    steps: 1,
                    block_compute_ms_hint: 1.0,
                },
            );
            let mut session = AuthorSession::new(engine, spec_req);
            let resolver = MemoryWeightResolver::new();
            let mut host = SessionRequestHost::new(&mut session)
                .with_resolver(&resolver)
                .with_artifact_store(Arc::new(Mutex::new(store)));
            let encoded = encode_media_spans_on_device(&mut host, "v", &TEST_LM, &tokens, 0, 6)
                .unwrap()
                .expect("expected encoded media");
            let out = host
                .readback_handle(encoded.primary_handle)
                .unwrap()
                .to_f32()
                .unwrap();
            encoded.release_all(&mut host);
            out
        };

        let out_dark = encode_with_pair1(0);
        let out_bright = encode_with_pair1(255);
        // Primary tensor has 3 rows: [zero_pad_row, pair0_row, pair1_row] x 4 cols = 12 floats
        // OR 2 rows [pair0_row, pair1_row] x 4 cols = 8 floats; check pair 0 invariant & pair 1 differs!
        assert_eq!(out_dark.len(), out_bright.len());
        assert_eq!(out_dark.len(), 8, "expected 2 pairs x 4 features");
        assert_eq!(
            &out_dark[0..4],
            &out_bright[0..4],
            "pair 0 vision encoding must be 100% isolated from pair 1 pixels"
        );
        assert_ne!(
            &out_dark[4..8],
            &out_bright[4..8],
            "pair 1 vision encoding must reflect pair 1's own pixels"
        );
    }
}

#[cfg(test)]
mod mtp_auto_tests {
    use super::*;
    use crate::author::facade::{SessionRequestHost, with_request};
    use crate::author::ops::{Attn, Causal};
    use crate::author::pending::block_on;
    use crate::author::pipeline::{OperationId, RequestSpec};
    use crate::author::session::AuthorSession;
    use crate::author::weights::CheckpointWeightStore;
    use crate::exec::HardwareBudget;
    use crate::{Engine, SmArch};

    const VOCAB: usize = 16;
    const HIDDEN: usize = 4;

    fn tiny_tokenizer() -> Tokenizer {
        let mut vocab = vec![
            "<unk>".to_owned(),
            "<|endoftext|>".to_owned(),
            "alpha".to_owned(),
            "beta".to_owned(),
            "gamma".to_owned(),
            "delta".to_owned(),
        ];
        while vocab.len() < VOCAB {
            vocab.push(format!("t{}", vocab.len()));
        }
        let refs: Vec<&str> = vocab.iter().map(String::as_str).collect();
        Tokenizer::from_whitespace_vocab(&refs)
    }

    fn tiny_forward<'g>(o: &Ops<'g>, t: &Toks<'g>, p: &Pos<'g>, kv: &mut Kv<'g>) -> AuthorResult<LmOut<'g>> {
        tiny_from(o, t.embed(o, "emb", 1.0)?, p, kv)
    }

    fn tiny_off_card<'g>(o: &Ops<'g>, t: &Toks<'g>, p: &Pos<'g>, kv: &mut Kv<'g>) -> AuthorResult<LmOut<'g>> {
        tiny_from(o, t.embed_off_card(o, "emb", 1.0)?, p, kv)
    }

    fn tiny_from<'g>(o: &Ops<'g>, e_raw: Value<'g>, p: &Pos<'g>, kv: &mut Kv<'g>) -> AuthorResult<LmOut<'g>> {
        let e_shape = o.shape(e_raw)?;
        let seq_len = match e_shape.as_slice() {
            &[s, HIDDEN] | &[1, s, HIDDEN] => s,
            other => {
                return Err(AuthorError::InvalidShape {
                    op: "tiny_forward".into(),
                    detail: format!("unexpected emb shape {other:?}"),
                });
            }
        };
        let q = o.reshape(e_raw, [1, seq_len, 1, HIDDEN])?;
        let attn_cfg = Attn {
            causal: Causal::BottomRight,
            ..Attn::new(1, 1, HIDDEN)
        };
        let y = kv.attend(o, 0, Cache::Full, q, Some((q, q)), &attn_cfg)?;
        let h = o.reshape(y, [1, seq_len, HIDDEN])?;
        let logits = if p.needs_logits() {
            let sel = o.gather_rows(h, p.outputs(), 1)?;
            Some(o.linear("lm_head", sel, VOCAB)?)
        } else {
            None
        };
        let hidden = Some(if p.all_hidden() || !p.needs_logits() {
            h
        } else {
            o.gather_rows(h, p.outputs(), 1)?
        });
        Ok(LmOut { logits, hidden })
    }

    fn tiny_draft_forward<'g>(
        o: &Ops<'g>,
        t: &Toks<'g>,
        h_prev: Value<'g>,
        p: &Pos<'g>,
        kv: &mut Kv<'g>,
    ) -> AuthorResult<LmOut<'g>> {
        let e_raw = t.embed(o, "emb", 1.0)?;
        let e_shape = o.shape(e_raw)?;
        let seq_len = match e_shape.as_slice() {
            &[s, HIDDEN] | &[1, s, HIDDEN] => s,
            other => {
                return Err(AuthorError::InvalidShape {
                    op: "tiny_draft_forward".into(),
                    detail: format!("unexpected emb shape {other:?}"),
                });
            }
        };
        let e = o.reshape(e_raw, [1, seq_len, HIDDEN])?;
        let hp = o.reshape(h_prev, [1, seq_len, HIDDEN])?;
        let x = o.add(e, hp)?;
        let q = o.reshape(x, [1, seq_len, 1, HIDDEN])?;
        let attn_cfg = Attn {
            causal: Causal::BottomRight,
            ..Attn::new(1, 1, HIDDEN)
        };
        let y = kv.attend(o, 0, Cache::Full, q, Some((q, q)), &attn_cfg)?;
        let h = o.reshape(y, [1, seq_len, HIDDEN])?;
        let logits = if p.needs_logits() {
            let sel = o.gather_rows(h, p.outputs(), 1)?;
            Some(o.linear("draft_head", sel, VOCAB)?)
        } else {
            None
        };
        let hidden = Some(if p.all_hidden() || !p.needs_logits() {
            h
        } else {
            o.gather_rows(h, p.outputs(), 1)?
        });
        Ok(LmOut { logits, hidden })
    }

    static TINY_MTP_LM: Lm = Lm {
        forward: tiny_forward,
        media: None,
        draft: Some(Draft {
            run: tiny_draft_forward,
            mode: DraftMode::ShiftedOwnKv,
            round_cost: |facts| (facts.encoding() == Some(WeightEncoding::F32)).then_some(1.86),
        }),
        chat_dialect: None,
    };

    fn make_weights(lm_head: Vec<f32>, draft_head: Vec<f32>) -> Arc<CheckpointWeightStore> {
        let store = Arc::new(CheckpointWeightStore::new());
        let mut emb = vec![0.0f32; VOCAB * HIDDEN];
        for tok in 0..VOCAB {
            for d in 0..HIDDEN {
                let angle = ((tok * 7 + d * 3 + 1) as f32) * 0.37;
                emb[tok * HIDDEN + d] = 0.5 + 0.4 * angle.sin();
            }
        }
        store.insert_f32("m", "emb.weight", [VOCAB, HIDDEN], &emb).unwrap();
        store
            .insert_f32("m", "lm_head.weight", [VOCAB, HIDDEN], &lm_head)
            .unwrap();
        store
            .insert_f32("m", "draft_head.weight", [VOCAB, HIDDEN], &draft_head)
            .unwrap();
        store
    }

    fn peaked_head(target_tok: usize, strength: f32) -> Vec<f32> {
        let mut w = vec![0.0f32; VOCAB * HIDDEN];
        for d in 0..HIDDEN {
            w[target_tok * HIDDEN + d] = strength;
        }
        w
    }

    fn make_session(
        store: Arc<CheckpointWeightStore>,
        usable_vram_bytes: u64,
        vram_cap_bytes: Option<u64>,
    ) -> AuthorSession {
        let engine = Engine::cpu(SmArch::Sm120);
        let budget = HardwareBudget {
            usable_vram_bytes,
            vram_cap_bytes,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let spec = RequestSpec::new(1, OperationId::new("test", "mtp_auto"), budget);
        let mut s = AuthorSession::new(engine, spec);
        s.rebind_weights(store);
        s
    }

    #[test]
    fn rejection_sampling_matches_target_distribution_analytically_and_empirically() {
        let cases: &[(&str, Vec<(u32, f64)>, Vec<(u32, f64)>)] = &[
            (
                "mixed_over_under_and_zero_q",
                vec![(0, 0.50), (1, 0.20), (2, 0.25), (3, 0.05)],
                vec![(0, 0.25), (1, 0.50), (2, 0.25)],
            ),
            (
                "identical_distributions_100pct_accept",
                vec![(0, 0.4), (1, 0.35), (2, 0.25)],
                vec![(0, 0.4), (1, 0.35), (2, 0.25)],
            ),
            (
                "disjoint_supports",
                vec![(4, 0.6), (5, 0.4)],
                vec![(0, 0.7), (1, 0.3)],
            ),
            (
                "draft_has_zero_target_mass_token",
                vec![(1, 0.7), (2, 0.3)],
                vec![(0, 0.4), (1, 0.4), (2, 0.2)],
            ),
        ];

        for (label, p_raw, q_raw) in cases {
            let p = SampleDistribution {
                entries: p_raw.clone(),
            };
            let q = SampleDistribution {
                entries: q_raw.clone(),
            };
            let r = p.residual_against(&q);

            // 1. Exact analytical marginal check: P(out == v) == p(v) for all v in 0..8.
            let mut accept_total = 0.0_f64;
            for &(v, qv) in &q.entries {
                accept_total += qv.min(p.prob(v));
            }
            let reject_total = 1.0 - accept_total;
            for v in 0..8u32 {
                let exact_marginal = q.prob(v).min(p.prob(v)) + reject_total * r.prob(v);
                assert!(
                    (exact_marginal - p.prob(v)).abs() < 1e-12,
                    "{label}: analytical marginal mismatch at tok {v}: got {exact_marginal}, want {}",
                    p.prob(v)
                );
            }

            // 2. Monte Carlo empirical parity across 25,000 deterministic trials.
            let trials = 25_000u64;
            let mut counts = [0u64; 8];
            let mut accepted_n = 0u64;
            for t in 0..trials {
                let u_draft = deterministic_u01_domain(12345, 7, t, RNG_DOMAIN_DRAFT_SAMPLE);
                let u_acc = deterministic_u01_domain(12345, 7, t, RNG_DOMAIN_SPEC_ACCEPT);
                let u_res = deterministic_u01_domain(12345, 7, t, RNG_DOMAIN_SPEC_RESIDUAL);
                let proposal = q.sample_with_u01(u_draft);
                let tok = match speculative_verify_sampled_step(proposal, &q, &p, u_acc, u_res) {
                    SpeculativeAcceptOutcome::Accept(x) => {
                        accepted_n += 1;
                        x
                    }
                    SpeculativeAcceptOutcome::Reject { correction } => correction,
                };
                counts[tok as usize] += 1;
            }
            if *label == "identical_distributions_100pct_accept" {
                assert_eq!(accepted_n, trials, "p == q must accept 100% of proposals");
            }
            if *label == "disjoint_supports" {
                assert_eq!(accepted_n, 0, "disjoint supports must accept 0% of proposals");
            }
            for v in 0..8u32 {
                let emp = (counts[v as usize] as f64) / (trials as f64);
                let expected = p.prob(v);
                if expected == 0.0 {
                    assert_eq!(counts[v as usize], 0, "{label}: zero-mass token {v} was emitted");
                } else {
                    assert!(
                        (emp - expected).abs() < 0.015,
                        "{label}: tok {v} empirical={emp:.4} vs target={expected:.4}"
                    );
                }
            }
        }
    }

    #[test]
    fn non_finite_draft_and_target_logits_are_explicitly_refused() {
        let valid_w = peaked_head(5, 4.0);
        for bad_val in [f32::NAN, f32::INFINITY] {
            for corrupt_draft in [true, false] {
                let mut bad_w = valid_w.clone();
                bad_w[0] = bad_val;
                let store = if corrupt_draft {
                    make_weights(valid_w.clone(), bad_w)
                } else {
                    make_weights(bad_w, valid_w.clone())
                };
                let mut sess = make_session(Arc::clone(&store), 4 << 30, None);
                let mut host = SessionRequestHost::new(&mut sess)
                    .with_resolver(store.as_ref())
                    .with_slot_config("m", &serde_json::json!({"has_mtp_draft": true}))
                    .unwrap()
                    .with_tokenizer("m", tiny_tokenizer());
                for sampling in [
                    Sampling::Greedy,
                    Sampling::Sample {
                        temperature: 0.7,
                        top_k: 8,
                        top_p: 0.9,
                        min_p: 0.0,
                        seed: 7,
                    },
                ] {
                    let mut run = |draft| with_request(&mut host, |req| {
                        let toks = Tokens::from_ids(&[2, 3]);
                        let mut s = req.session("m");
                        block_on(req.generate(
                            &mut s,
                            &toks,
                            &TINY_MTP_LM,
                            &GenerateOptions {
                                sampling,
                                max_tokens: 4,
                                draft,
                                ..GenerateOptions::default()
                            },
                        ))
                    });
                    // A broken draft head costs only the speed-up; a broken target has no answer.
                    if corrupt_draft {
                        assert_eq!(run(DraftPolicy::Auto).unwrap().tokens, [5; 4]);
                    }
                    let policy = if corrupt_draft { DraftPolicy::Force(2) } else { DraftPolicy::Auto };
                    let err = run(policy).unwrap_err();
                    assert!(
                        matches!(err, AuthorError::InvalidOp { .. }),
                        "bad_val={bad_val} corrupt_draft={corrupt_draft} must fail with InvalidOp, got {err:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn auto_draft_controller_stops_a_few_tokens_behind() {
        let rounds = |cost: f64, shares: &[(usize, usize)]| {
            let mut ctrl = AutoDraftController::new(AUTO_DRAFT_K);
            let mut n = 0;
            for &(accepted, times) in shares {
                for _ in 0..times {
                    if ctrl.current_k() == 0 {
                        return n;
                    }
                    ctrl.record_round(accepted, cost);
                    n += 1;
                }
            }
            n
        };
        let on_card = 1.85;
        assert_eq!(rounds(on_card, &[(0, 200)]), 5, "a useless draft head stops early");
        assert_eq!(rounds(on_card, &[(1, 200)]), 200, "half kept pays");
        assert_eq!(rounds(on_card, &[(2, 20), (0, 20), (1, 100)]), 140, "a hard stretch");
        assert_eq!(rounds(on_card, &[(2, 200), (0, 200)]), 224, "what was gained long ago doesn't count");
        let a_third: Vec<_> = (0..60).flat_map(|_| [(1, 1), (0, 2)]).collect();
        assert_eq!(rounds(1.2, &a_third), 180, "where weights are copied, less has to be kept");
        assert!(rounds(on_card, &a_third) < 12);
    }

    #[test]
    fn a_token_table_off_the_card_gives_the_same_words() {
        static OFF_CARD: Lm = Lm { forward: tiny_off_card, media: None, draft: None, chat_dialect: None };
        static ON_CARD: Lm = Lm { forward: tiny_forward, media: None, draft: None, chat_dialect: None };
        let head: Vec<f32> = (0..VOCAB * HIDDEN).map(|i| ((i * 5 + 2) as f32 * 0.71).cos()).collect();
        let store = make_weights(head.clone(), head);
        let answer = |model: &'static Lm| {
            let mut sess = make_session(Arc::clone(&store), 4 << 30, None);
            let mut host = SessionRequestHost::new(&mut sess)
                .with_resolver(store.as_ref())
                .with_slot_config("m", &serde_json::json!({}))
                .unwrap()
                .with_tokenizer("m", tiny_tokenizer());
            with_request(&mut host, |req| {
                let mut s = req.session("m");
                let opts = GenerateOptions { max_tokens: 6, ..GenerateOptions::default() };
                let out = block_on(req.generate(&mut s, &Tokens::from_ids(&[2, 3, 4]), model, &opts)).unwrap();
                let mut graphs = s.recorded_buckets.values().map(|step| &step.graph);
                (out.tokens, graphs.any(|g| g.pinned_weights.iter().any(|w| w.key == "emb.weight")))
            })
        };
        let ((words, on_card), off_card) = (answer(&ON_CARD), answer(&OFF_CARD));
        assert!(on_card && words.len() == 6);
        assert_eq!(off_card, (words, false));
    }

    #[test]
    fn draft_policy_auto_gating_vram_spill_and_force_errors() {
        let head = peaked_head(5, 4.0);
        let store = make_weights(head.clone(), head);
        let prompt = Tokens::from_ids(&[2, 3, 4]);

        let run_case = |cfg: serde_json::Value,
                        spilled: bool,
                        toks: &Tokens,
                        opts: &GenerateOptions| {
            let mut sess = make_session(Arc::clone(&store), 4 << 30, None);
            let mut host = SessionRequestHost::new(&mut sess)
                .with_resolver(store.as_ref())
                .with_slot_config("m", &cfg)
                .unwrap()
                .with_tokenizer("m", tiny_tokenizer())
                .with_simulated_kv_host_spill(spilled)
                .with_capture_draft_proposals();
            let res = with_request(&mut host, |req| {
                let mut s = req.session("m");
                block_on(req.generate(&mut s, toks, &TINY_MTP_LM, opts))
            });
            let log: Vec<usize> = host
                .draft_proposals_log()
                .iter()
                .map(|(_, p, _)| p.len())
                .collect();
            (res, log)
        };

        let opts_off = GenerateOptions {
            max_tokens: 6,
            draft: DraftPolicy::Off,
            ..GenerateOptions::default()
        };
        let opts_auto = GenerateOptions {
            max_tokens: 6,
            draft: DraftPolicy::Auto,
            ..GenerateOptions::default()
        };
        let cfg_true = serde_json::json!({"has_mtp_draft": true});
        let cfg_false = serde_json::json!({"has_mtp_draft": false});

        let (base, _) = run_case(cfg_true.clone(), false, &prompt, &opts_off);
        let base = base.unwrap();

        // 1. Eligible Auto drafts, and matches baseline bit-exact!
        let (auto_ok, auto_log) =
            run_case(cfg_true.clone(), false, &prompt, &opts_auto);
        let auto_ok = auto_ok.unwrap();
        assert_eq!(auto_ok.tokens, base.tokens);
        assert!(auto_ok.usage.drafted > 0, "eligible Auto must draft tokens");
        assert_eq!(auto_log.first().copied(), Some(AUTO_DRAFT_K));

        // 2. Silently falls back to Off on: has_mtp_draft=false, missing key, host-spilled KV and max_tokens <= 2.
        let fallback_cases: Vec<(&str, serde_json::Value, bool, Tokens, GenerateOptions)> = vec![
            ("has_mtp_draft=false", cfg_false.clone(), false, prompt.clone(), opts_auto.clone()),
            ("has_mtp_draft_absent", serde_json::json!({}), false, prompt.clone(), opts_auto.clone()),
            ("host_spilled_kv", cfg_true.clone(), true, prompt.clone(), opts_auto.clone()),
            (
                "max_tokens_le_2",
                cfg_true.clone(),
                false,
                prompt.clone(),
                GenerateOptions {
                    max_tokens: 2,
                    draft: DraftPolicy::Auto,
                    ..GenerateOptions::default()
                },
            ),
        ];
        for (name, cfg, spilled, toks, opts) in fallback_cases {
            let (res, log) = run_case(cfg, spilled, &toks, &opts);
            let out = res.unwrap_or_else(|e| panic!("Auto fallback {name} must not error: {e}"));
            assert_eq!(out.usage.drafted, 0, "Auto fallback {name} must disable drafting");
            assert!(log.is_empty(), "Auto fallback {name} must record 0 draft rounds");
            assert_eq!(out.tokens, base.tokens[..opts.max_tokens as usize]);
        }

        // 3. Explicit Force(2) STILL returns an explicit Unsupported error on has_mtp_draft=false!
        let opts_force = GenerateOptions {
            max_tokens: 4,
            draft: DraftPolicy::Force(2),
            ..GenerateOptions::default()
        };
        let (err_no_mtp, _) = run_case(cfg_false, false, &prompt, &opts_force);
        assert!(matches!(err_no_mtp, Err(AuthorError::Unsupported { .. })));
    }

    #[test]
    fn draft_policy_auto_drafts_from_the_saved_prefix_of_a_chat() {
        let head = peaked_head(5, 4.0);
        let store = make_weights(head.clone(), head);
        let chat = |draft: DraftPolicy, saved_in_ram: bool| -> Vec<Generated> {
            let mut sess = make_session(Arc::clone(&store), 4 << 30, None);
            let mut host = SessionRequestHost::new(&mut sess)
                .with_resolver(store.as_ref())
                .with_slot_config("m", &serde_json::json!({"has_mtp_draft": true}))
                .unwrap()
                .with_tokenizer("m", tiny_tokenizer())
                .with_saved_in_ram(saved_in_ram);
            let opts = GenerateOptions {
                max_tokens: 6,
                draft,
                ..GenerateOptions::default()
            };
            let mut ids = vec![2, 3, 4];
            (0..3)
                .map(|_| {
                    let prompt = Tokens::from_ids(&ids);
                    let out = with_request(&mut host, |req| {
                        let mut s = req.session("m").reusable();
                        block_on(req.generate(&mut s, &prompt, &TINY_MTP_LM, &opts))
                    })
                    .unwrap();
                    ids.extend(&out.tokens);
                    ids.push(3);
                    out
                })
                .collect()
        };
        for saved_in_ram in [false, true] {
            let chats = [DraftPolicy::Auto, DraftPolicy::Off].map(|draft| chat(draft, saved_in_ram));
            for (turn, (drafted, plain)) in chats[0].iter().zip(&chats[1]).enumerate() {
                assert_eq!(drafted.tokens, plain.tokens, "turn {turn}");
                assert!(drafted.usage.cached >= plain.usage.cached, "turn {turn}");
                assert_eq!(plain.usage.cached > 0, turn > 0, "turn {turn}");
                assert!(drafted.usage.accepted > 0, "turn {turn}, saved in RAM: {saved_in_ram}");
            }
        }
    }

    #[test]
    fn draft_policy_auto_answers_when_drafting_fails() {
        let head = peaked_head(5, 4.0);
        let store = make_weights(head.clone(), head);
        let prompt = Tokens::from_ids(&[2, 3, 4]);
        let run = |draft: DraftPolicy, fault: Option<&'static str>| {
            let mut sess = make_session(Arc::clone(&store), 4 << 30, None);
            let mut host = SessionRequestHost::new(&mut sess)
                .with_resolver(store.as_ref())
                .with_slot_config("m", &serde_json::json!({"has_mtp_draft": true}))
                .unwrap()
                .with_tokenizer("m", tiny_tokenizer());
            if let Some(stage) = fault {
                host = host.with_speculative_repair_fault(stage);
            }
            let opts = GenerateOptions {
                max_tokens: 6,
                draft,
                ..GenerateOptions::default()
            };
            with_request(&mut host, |req| {
                let mut s = req.session("m");
                block_on(req.generate(&mut s, &prompt, &TINY_MTP_LM, &opts))
            })
        };
        let plain = run(DraftPolicy::Off, None).unwrap();
        for stage in ["draft_prefill", "draft_propose", "draft_repair"] {
            assert_eq!(run(DraftPolicy::Auto, Some(stage)).unwrap().tokens, plain.tokens, "{stage}");
            assert!(run(DraftPolicy::Force(2), Some(stage)).is_err(), "{stage}");
        }
        for stage in ["draft_prefill_oom", "draft_propose_oom", "draft_repair_oom"] {
            assert_eq!(run(DraftPolicy::Force(2), Some(stage)).unwrap().tokens, plain.tokens, "{stage}");
        }
        // Too little memory for several tokens at once is enough for one at a time.
        let stage = "target_verify_oom";
        let auto = run(DraftPolicy::Auto, Some(stage)).unwrap();
        assert_eq!((&auto.tokens, &auto.stop), (&plain.tokens, &plain.stop));
        assert_eq!((auto.usage.drafted, auto.usage.accepted), (AUTO_DRAFT_K as u32, 0));
        let forced = run(DraftPolicy::Force(2), Some(stage)).unwrap();
        assert!(matches!(forced.stop, StopReason::Capacity { .. }), "{:?}", forced.stop);
    }

    /// The state grows with every token, what a step computes only from some length on.
    #[test]
    fn a_conversation_can_be_as_long_as_its_card_has_room_for() {
        let takes = |tokens: usize| {
            let step = 700e6_f64.max(170e6 + 17e3 * tokens as f64);
            let all = 2e9 + 40e3 * tokens as f64 + step;
            (tokens, [20e9 + all, 1e9 + all])
        };
        for (card, points, expected) in [
            (60e9, &[65_536, 131_072][..], 262_144),
            (26e9, &[65_536, 131_072], 65_536),
            (24e9, &[4096, 65_536, 131_072], 26_624),
            // The weights don't fit here whatever its length, so they're streamed.
            (8e9, &[4096, 65_536, 131_072], 83_968),
            (3e9, &[4096, 65_536, 131_072], 4096),
        ] {
            let points: Vec<_> = points.iter().map(|&tokens| takes(tokens)).collect();
            assert_eq!(most_tokens(&points, card as u64, 262_144), expected, "{card}");
        }
        assert_eq!(most_tokens(&[takes(40_960)], 30e9 as u64, 40_960), 40_960);
    }

    /// RAM would take 8 GB of experts off the card.
    #[test]
    fn a_conversation_is_short_for_want_of_ram_only_if_more_would_make_it_longer() {
        let takes = |tokens: usize| {
            let all = 2e9 + 57e3 * tokens as f64;
            (tokens, [20e9 + all, 1e9 + all, 12e9 + all])
        };
        let points = [4096, 65_536, 131_072].map(takes);
        for (card, expected) in [
            (24e9, (34_816, true)),
            (60e9, (262_144, false)),
            // The weights don't fit here even with the RAM, so they're streamed either way.
            (8e9, (86_016, false)),
            // Here they would with it, but that leaves less than streaming does.
            (15e9, (208_896, false)),
        ] {
            assert_eq!(most_tokens_now(&points, card as u64, 262_144), expected, "{card}");
        }
    }

    /// A conversation longer than fits its card is read all the same, and says what does fit. Once there's no memory for it,
    /// it's refused with that number, and a shorter one with what happened.
    #[test]
    fn a_conversation_longer_than_fits_its_card_is_read() {
        let store = make_weights(peaked_head(5, 4.0), peaked_head(5, 4.0));
        let mut sess = make_session(Arc::clone(&store), 4 << 30, None);
        let config = serde_json::json!({"max_position_embeddings": 32_768});
        let mut host = SessionRequestHost::new(&mut sess)
            .with_resolver(store.as_ref())
            .with_slot_config("m", &config)
            .unwrap()
            .with_tokenizer("m", tiny_tokenizer())
            .with_card_bytes(1);
        let opts = GenerateOptions { max_tokens: 1, draft: DraftPolicy::Off, ..GenerateOptions::default() };
        let mut ask = |tokens: usize, no_memory: bool| {
            host.session_mut().backend_mut().inject_oom_above = no_memory.then_some((0, u32::MAX, crate::Memory::Gpu));
            with_request(&mut host, |req| {
                let mut s = req.session("m");
                let prompt = Tokens { turn_boundaries: vec![tokens - 4], ..Tokens::from_ids(&vec![2; tokens]) };
                let said = block_on(req.generate(&mut s, &prompt, &TINY_MTP_LM, &opts))?;
                assert_eq!(said.tokens.len(), 1);
                req.room(&mut s, &TINY_MTP_LM)
            })
        };
        let (short, long) = (PROMPT_PIECE, PROMPT_PIECE + 404);
        ask(short, false).unwrap();
        assert_eq!(ask(long, false).unwrap(), Some(Room { fits: PROMPT_PIECE, target: PROMPT_PIECE, short_of_ram: false }));
        let refused = ask(long, true).unwrap_err();
        assert!(matches!(refused, AuthorError::ContextLengthExceeded { prompt: 4500, limit: PROMPT_PIECE, on_card: true }), "{refused}");
        let lacked = ask(short, true).unwrap_err();
        assert!(lacked.is_oom(), "{lacked}");
        ask(long, false).unwrap();
    }

    /// A card that can't hold a step of it by its plan, with a draft head or without: refused with what fits. Not what others left too
    /// little for, as that can come back.
    #[test]
    fn a_conversation_without_a_plan_for_its_card_is_refused_with_what_fits() {
        let store = make_weights(peaked_head(5, 4.0), peaked_head(5, 4.0));
        let mut sess = make_session(Arc::clone(&store), 4096, None);
        let mut host = SessionRequestHost::new(&mut sess)
            .with_resolver(store.as_ref())
            .with_slot_config("m", &serde_json::json!({"max_position_embeddings": 32_768, "has_mtp_draft": true}))
            .unwrap()
            .with_tokenizer("m", tiny_tokenizer())
            .with_speculative_vram_headroom_bytes(Some(4 << 30))
            .with_card_bytes(1);
        for draft in [DraftPolicy::Off, DraftPolicy::Auto] {
            let opts = GenerateOptions { max_tokens: 4, draft, ..GenerateOptions::default() };
            let mut ask = |tokens: usize| {
                with_request(&mut host, |req| {
                    let mut s = req.session("m");
                    block_on(req.generate(&mut s, &Tokens::from_ids(&vec![2; tokens]), &TINY_MTP_LM, &opts))
                })
                .unwrap_err()
            };
            let lacked = ask(PROMPT_PIECE);
            assert!(lacked.outgrew_memory() && !lacked.is_oom(), "{draft:?}: {lacked}");
            let refused = ask(PROMPT_PIECE + 404);
            assert!(matches!(refused, AuthorError::ContextLengthExceeded { prompt: 4500, limit: PROMPT_PIECE, on_card: true }), "{draft:?}: {refused}");
        }
        let others = crate::Error::ForeignMemoryPressure { requested_bytes: 2, available_driver_bytes: 1, cap_remaining_bytes: 2, foreign_used_bytes: 1 };
        assert!(!AuthorError::from(others).outgrew_memory());
    }

    #[test]
    fn an_answer_cut_short_under_a_schema_says_what_ended_it() {
        struct CancelAt(usize, crate::author::CancelToken);
        impl crate::author::facade::LlmLogitFilter for CancelAt {
            fn mask_logits(&mut self, _: &mut [f32]) -> AuthorResult<()> {
                Ok(())
            }
            fn commit_token(&mut self, _: u32) -> AuthorResult<()> {
                self.0 -= 1;
                if self.0 == 0 {
                    self.1.cancel();
                }
                Ok(())
            }
        }
        // It says `[ 1 , 1 , 1` and so on: it never closes the list.
        let mut names = vec!["<unk>", "<|endoftext|>", "[", "1", ",", "]"];
        names.resize(VOCAB, "x");
        let mut says = vec![0.0; VOCAB * HIDDEN];
        for (id, strength) in [(2, 1.0), (3, 2.0), (4, 3.0)] {
            says[id * HIDDEN..][..HIDDEN].fill(strength);
        }
        let store = make_weights(says.clone(), says);
        // Three more tokens fill the room the first step makes, for 256.
        let prompt = Tokens::from_ids(&[2; 253]);
        let run = |fault: Option<&'static str>, limit: usize, cancel_at: usize, opts: GenerateOptions| {
            let mut sess = make_session(Arc::clone(&store), 4 << 30, None);
            let host = SessionRequestHost::new(&mut sess)
                .with_resolver(store.as_ref())
                .with_slot_config("m", &serde_json::json!({"max_position_embeddings": limit}))
                .unwrap()
                .with_tokenizer("m", Tokenizer::from_whitespace_vocab(&names));
            let cancel = CancelAt(cancel_at, host.cancel_token());
            let mut host = host.with_logit_filter(cancel);
            if let Some(stage) = fault {
                host = host.with_speculative_repair_fault(stage);
            }
            let opts = GenerateOptions {
                grammar: Some(Grammar::json_schema(r#"{"type":"array","items":{"type":"integer"}}"#)),
                ..opts
            };
            with_request(&mut host, |req| {
                let mut s = req.session("m");
                block_on(req.generate(&mut s, &prompt, &TINY_MTP_LM, &opts))
            })
        };
        let most = |max_tokens| GenerateOptions { max_tokens, ..GenerateOptions::default() };
        let never = usize::MAX;

        let no_memory = run(Some("kv_growth_oom"), 4096, never, most(16)).unwrap_err();
        assert!(
            matches!(&no_memory, AuthorError::ResourceExhausted(why) if why.contains("kv_growth_oom")),
            "{no_memory}"
        );
        let longest = run(None, 4096, never, most(16)).unwrap_err().to_string();
        assert!(longest.contains("more `max_tokens` may finish it"), "{longest}");
        // Where the model reads no more, or nobody may ask for more, the number is all there is to say.
        let both = run(None, 260, never, most(7)).unwrap_err().to_string();
        assert!(both.ends_with("it reached its `max_tokens` (7)"), "{both}");
        let of_all = ended_partway(&StopReason::MaxTokens, None, MAX_ANSWER_TOKENS as usize, 40_000, Some(1 << 18));
        assert!(of_all.to_string().ends_with("it reached its `max_tokens` (32768)"), "{of_all}");
        let no_room = run(None, 260, never, most(16)).unwrap_err();
        assert!(
            matches!(no_room, AuthorError::ContextLengthExceeded { prompt: 261, limit: 260, on_card: false }),
            "{no_room}"
        );
        let stop = Bounded::new(vec![",".to_owned()]).unwrap();
        let at_word = run(None, 4096, never, GenerateOptions { stop, ..most(16) }).unwrap_err().to_string();
        assert!(at_word.contains("it stopped at \",\"") && !at_word.contains("max_tokens"), "{at_word}");
        let canceled = run(None, 4096, 3, most(16)).unwrap();
        assert_eq!((canceled.stop, canceled.tokens.len()), (StopReason::Cancelled, 3));
    }

    #[test]
    fn a_thought_ends_at_its_limit_with_room_left_for_the_answer() {
        const SAID: u32 = 5;
        const CLOSE: u32 = 6;
        const CUSTOM_CUT: &str = "\n\nw\n</think>\n\n";
        fn custom_cutoff(prefix: &str) -> String {
            match prefix {
                "<think>" => CUSTOM_CUT.replace("\n</think>\n\n", "</think>"),
                _ => CUSTOM_CUT.to_owned(),
            }
        }
        fn noop_render(_: &Chat<'_>, _: Option<CallForm>, _: &mut PromptBuilder<'_>) -> AuthorResult<()> {
            Ok(())
        }
        fn default_call_form(_: Option<&str>) -> Option<CallForm> {
            Some(CallForm::Json)
        }
        static CUT_MTP_LM: Lm = Lm {
            forward: tiny_forward,
            media: None,
            draft: Some(Draft {
                run: tiny_draft_forward,
                mode: DraftMode::ShiftedOwnKv,
                round_cost: |_| Some(1.86),
            }),
            chat_dialect: Some(ChatDialectSpec {
                render: noop_render,
                thinking_cutoff: custom_cutoff,
                call_form: default_call_form,
            }),
        };
        // Byte level: newlines follow `</think>`. Letters it doesn't know are left out.
        let tok = Tokenizer::from_json_value(&serde_json::json!({
            "added_tokens": [
                {"id": 1, "content": "<|endoftext|>", "special": true},
                {"id": CLOSE, "content": "</think>", "special": false},
            ],
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
            "decoder": {"type": "ByteLevel"},
            "model": {
                "type": "BPE", "merges": [],
                "vocab": {
                    "Q": 0, "<|endoftext|>": 1, "X": 2, "Y": 3, "Z": 4, "w": SAID,
                    "</think>": CLOSE, "Ċ": 7,
                },
            },
        }))
        .unwrap();
        let cut = tok.encode_with_special_parsing(CUSTOM_CUT, true);
        assert_eq!(cut, [7, 7, SAID, 7, CLOSE, 7, 7]);
        let all = 2 * cut.len() + 24;
        // The answer to a prompt that opens the thought, from a model that only ever says `says`;
        // then the next turn's.
        let ask_twice = |opens: &str, says: u32, context: usize, opts: &GenerateOptions| {
            let head = peaked_head(says as usize, 4.0);
            let store = make_weights(head.clone(), head);
            let mut sess = make_session(Arc::clone(&store), 4 << 30, None);
            let mut host = SessionRequestHost::new(&mut sess)
                .with_resolver(store.as_ref())
                .with_slot_config(
                    "m",
                    &serde_json::json!({"has_mtp_draft": true, "max_position_embeddings": context}),
                )
                .unwrap()
                .with_tokenizer("m", tok.clone());
            let mut ask = |ids: Vec<u32>| {
                let (kinds, positions) =
                    (vec![TokenKind::Text; ids.len()], (0..ids.len() as i32).collect());
                let prompt = Tokens::from_parts(
                    ids, vec![], kinds, positions, vec![], None, None, None, opens.into(),
                    String::new(), 0,
                );
                with_request(&mut host, |req| {
                    let mut s = req.session("m").reusable();
                    block_on(req.generate(&mut s, &prompt, &CUT_MTP_LM, opts))
                })
            };
            let first = ask(vec![2, 3, 4]).unwrap();
            let next = ask([&[2, 3, 4], &first.tokens[..], &[3]].concat());
            (first, next)
        };
        let run = |says, context, opts: &GenerateOptions| ask_twice("<think>\n", says, context, opts);
        let sampled =
            Sampling::Sample { temperature: 0.7, top_k: 8, top_p: 0.9, min_p: 0.0, seed: 7 };
        for (draft, sampling) in [
            (DraftPolicy::Off, Sampling::Greedy),
            (DraftPolicy::Off, sampled),
            (DraftPolicy::Auto, Sampling::Greedy),
            (DraftPolicy::Auto, sampled),
            (DraftPolicy::Force(3), Sampling::Greedy),
        ] {
            let opts = |limit: usize, max_tokens: usize| GenerateOptions {
                sampling,
                max_tokens: max_tokens as u32,
                thinking_limit: Some(limit as u32),
                draft,
                ..GenerateOptions::default()
            };
            let expected = |thought: usize, all: usize| {
                let mut said = [vec![SAID; thought], cut.clone()].concat();
                said.resize(all, SAID);
                said
            };
            // Wherever in a round of drafts the limit falls.
            for limit in 1..=5 {
                let label = format!("{draft:?} {sampling:?} limit {limit}");
                let (first, next) = run(SAID, 4096, &opts(limit, all));
                assert_eq!(first.tokens, expected(limit, all), "{label}");
                assert_eq!(first.text, "w".repeat(all - limit - cut.len()), "{label}");
                assert_eq!(first.usage.drafted > 0, draft != DraftPolicy::Off, "{label}");
                let cached = next.unwrap().usage.cached as usize;
                assert!(cached >= 3 + all - 1, "{label}: {cached}");
                // A thought that ends by itself is left alone, at the limit too.
                let (first, _) = run(CLOSE, 4096, &opts(limit, 12));
                assert_eq!(first.tokens, [CLOSE; 12], "{label}");
            }
            // Half of the room is the answer's, whether `max_tokens` or the context sets it, and
            // wherever in a round of drafts it runs out.
            for room in all..all + 3 {
                for (context, max_tokens) in [(4096, room), (3 + room, 4096)] {
                    let (first, _) = run(SAID, context, &opts(4096, max_tokens));
                    let label = format!("{draft:?} {sampling:?} {context} {max_tokens}");
                    assert_eq!(first.tokens, expected(room / 2 + 2, room), "{label}");
                }
            }
            // It may finish its line, for an eighth more.
            for (says, thought) in [(SAID, 36), (7, 32)] {
                let (first, _) = run(says, 4096, &opts(32, 80));
                let said = [vec![says; thought], cut.clone()].concat();
                assert_eq!(first.tokens[..said.len()], said, "{draft:?} {sampling:?}");
            }
            // Qwen4 opens a thought with the bare tag, and closes it so.
            let (first, _) = ask_twice("<think>", SAID, 4096, &opts(3, all));
            assert_eq!(first.tokens[..9], [SAID, SAID, SAID, 7, 7, SAID, CLOSE, SAID, SAID]);
        }
    }

    #[test]
    fn a_prefix_restore_that_fails_late_releases_each_tensor_once() {
        let head = peaked_head(5, 4.0);
        let store = make_weights(head.clone(), head);
        let mut sess = make_session(Arc::clone(&store), 4 << 30, None);
        let ask = |sess: &mut AuthorSession, ids: &[u32]| {
            let mut host = SessionRequestHost::new(sess)
                .with_resolver(store.as_ref())
                .with_slot_config("m", &serde_json::json!({"has_mtp_draft": true}))
                .unwrap()
                .with_tokenizer("m", tiny_tokenizer());
            let opts = GenerateOptions {
                max_tokens: 6,
                draft: DraftPolicy::Auto,
                ..GenerateOptions::default()
            };
            with_request(&mut host, |req| {
                let mut s = req.session("m").reusable();
                block_on(req.generate(&mut s, &Tokens::from_ids(ids), &TINY_MTP_LM, &opts))
            })
        };
        // Every saved tensor's references and bytes.
        let saved = |sess: &mut AuthorSession| -> Vec<(usize, Vec<u8>)> {
            let mut devs = Vec::new();
            for entry in sess.llm_prefix_cache.entries.clone() {
                LlmPrefixCache::entry_release_ids(entry, &mut devs);
            }
            devs.iter()
                .map(|dev| {
                    sess.retain_tensor(dev).unwrap();
                    (sess.release_tensor(dev).unwrap(), sess.readback_tensor(dev).unwrap())
                })
                .collect()
        };
        let mut ids = vec![2, 3, 4];
        ids.extend(ask(&mut sess, &ids).unwrap().tokens);
        ids.push(3);
        let before = saved(&mut sess);

        // The carry is the last to be retained: a released one fails after all of the K/V.
        let gone = sess.import_tensor(TensorDesc::contiguous([1], DType::F32), &[0; 4]).unwrap();
        sess.release_tensor(&gone).unwrap();
        let swap_carries = |sess: &mut AuthorSession, with: Vec<DeviceTensorId>| -> Vec<DeviceTensorId> {
            let entries = sess.llm_prefix_cache.entries.iter_mut();
            let heads = entries.filter_map(|e| e.state.head.as_mut());
            heads.zip(with).map(|(h, dev)| std::mem::replace(&mut h.carry, dev)).collect()
        };
        let entries = sess.llm_prefix_cache.entries.len();
        let carries = swap_carries(&mut sess, vec![gone; entries]);
        assert!(!carries.is_empty(), "a drafted answer saves its carry");
        ask(&mut sess, &ids).unwrap_err();
        swap_carries(&mut sess, carries);

        assert!(saved(&mut sess) == before, "the entry is as it was");
        let again = ask(&mut sess, &ids).unwrap();
        assert!(again.usage.cached > 0 && again.usage.accepted > 0, "{:?}", again.usage);
    }

    #[test]
    fn draft_policy_auto_adaptive_backoff_sampled_accept_and_force_stays_fixed() {
        let prompt = Tokens::from_ids(&[2, 3, 4]);
        let cfg = serde_json::json!({"has_mtp_draft": true});

        // 1. 0%-acceptance draft head: Auto stops drafting and transitions cleanly to lockstep!
        let store_bad = make_weights(peaked_head(5, 5.0), peaked_head(9, 5.0));
        let mut sess_bad = make_session(Arc::clone(&store_bad), 4 << 30, None);
        let mut host_bad = SessionRequestHost::new(&mut sess_bad)
            .with_resolver(store_bad.as_ref())
            .with_slot_config("m", &cfg)
            .unwrap()
            .with_tokenizer("m", tiny_tokenizer())
            .with_capture_draft_proposals();
        let (off_out, auto_bad_out) = with_request(&mut host_bad, |req| {
            let mut s0 = req.session("m");
            let off = block_on(req.generate(
                &mut s0,
                &prompt,
                &TINY_MTP_LM,
                &GenerateOptions {
                    max_tokens: 24,
                    draft: DraftPolicy::Off,
                    ..GenerateOptions::default()
                },
            ))?;
            let mut s1 = req.session("m");
            let auto = block_on(req.generate(
                &mut s1,
                &prompt,
                &TINY_MTP_LM,
                &GenerateOptions {
                    max_tokens: 24,
                    draft: DraftPolicy::Auto,
                    ..GenerateOptions::default()
                },
            ))?;
            Ok::<_, AuthorError>((off, auto))
        })
        .unwrap();
        assert_eq!(auto_bad_out.tokens, off_out.tokens);
        let bad_ks: Vec<usize> = host_bad
            .draft_proposals_log()
            .iter()
            .map(|(_, p, _)| p.len())
            .collect();
        assert_eq!(
            bad_ks,
            vec![AUTO_DRAFT_K; 5],
            "0% acceptance Auto must stop a few tokens behind, then run lockstep (got {bad_ks:?})"
        );
        assert_eq!(auto_bad_out.usage.accepted, 0);

        // Explicit Force(3) on the SAME 0%-acceptance draft head stays strictly fixed at k = 3!
        host_bad.clear_draft_proposals_log();
        let force_bad_out = with_request(&mut host_bad, |req| {
            let mut s = req.session("m");
            block_on(req.generate(
                &mut s,
                &prompt,
                &TINY_MTP_LM,
                &GenerateOptions {
                    max_tokens: 24,
                    draft: DraftPolicy::Force(3),
                    ..GenerateOptions::default()
                },
            ))
        })
        .unwrap();
        assert_eq!(force_bad_out.tokens, off_out.tokens);
        let force_ks: Vec<usize> = host_bad
            .draft_proposals_log()
            .iter()
            .map(|(_, p, _)| p.len())
            .collect();
        assert!(
            force_ks.len() >= 8 && force_ks.iter().take(8).all(|&k| k == 3),
            "Force(3) must never adapt k down (got {force_ks:?})"
        );

        // 2. 100%-acceptance draft head: greedy Auto keeps drafting, AND sampled Auto
        //    (temperature = 0.8) achieves 100% rejection-sampling acceptance when p == q!
        //    Keep special/EOS rows (0, 1) strongly negative so sampling stays over tokens 2..16.
        let mut flat_head = vec![0.1f32; VOCAB * HIDDEN];
        for tok in 0..2 {
            for d in 0..HIDDEN {
                flat_head[tok * HIDDEN + d] = -50.0;
            }
        }
        let store_good = make_weights(flat_head.clone(), flat_head);
        let mut sess_good = make_session(Arc::clone(&store_good), 4 << 30, None);
        let mut host_good = SessionRequestHost::new(&mut sess_good)
            .with_resolver(store_good.as_ref())
            .with_slot_config("m", &cfg)
            .unwrap()
            .with_tokenizer("m", tiny_tokenizer())
            .with_capture_draft_proposals();
        let sampled_out = with_request(&mut host_good, |req| {
            let mut s = req.session("m");
            block_on(req.generate(
                &mut s,
                &prompt,
                &TINY_MTP_LM,
                &GenerateOptions {
                    sampling: Sampling::Sample {
                        temperature: 0.8,
                        top_k: 0,
                        top_p: 0.95,
                        min_p: 0.0,
                        seed: 42,
                    },
                    max_tokens: 13,
                    draft: DraftPolicy::Auto,
                    ..GenerateOptions::default()
                },
            ))
        })
        .unwrap();
        assert_eq!(sampled_out.tokens.len(), 13);
        assert!(sampled_out.usage.drafted >= 8);
        assert_eq!(
            sampled_out.usage.accepted, sampled_out.usage.drafted,
            "lossless rejection sampling with identical p == q must accept 100% even at temp=0.8"
        );
        let good_ks: Vec<usize> = host_good
            .draft_proposals_log()
            .iter()
            .map(|(_, p, _)| p.len())
            .collect();
        assert!(
            good_ks.len() >= 3 && good_ks.iter().all(|&k| k == AUTO_DRAFT_K),
            "high acceptance Auto must keep drafting (got {good_ks:?})"
        );
    }

    #[test]
    fn multi_turn_mixed_auto_on_off_on_and_large_prefix_preservation() {
        let mut lm_head = vec![-10.0f32; VOCAB * HIDDEN];
        for tok in 2..VOCAB {
            for d in 0..HIDDEN {
                lm_head[tok * HIDDEN + d] = (((tok * 5 + d * 11) % 13) as f32) * 0.2;
            }
        }
        let store = make_weights(lm_head.clone(), lm_head);
        let cfg = serde_json::json!({"has_mtp_draft": true});
        let mut sess = make_session(Arc::clone(&store), 4 << 30, None);
        let mut host = SessionRequestHost::new(&mut sess)
            .with_resolver(store.as_ref())
            .with_slot_config("m", &cfg)
            .unwrap()
            .with_tokenizer("m", tiny_tokenizer());

        let (t1, t2, t3, t3_oracle, t1_dc, t2_dc, t3_dc, t3_c) = with_request(&mut host, |req| {
            let mut s = req.session("m");
            let p1 = Tokens::from_ids(&[2, 3, 4]);
            let t1 = block_on(req.generate(
                &mut s,
                &p1,
                &TINY_MTP_LM,
                &GenerateOptions {
                    max_tokens: 5,
                    draft: DraftPolicy::Auto,
                    ..GenerateOptions::default()
                },
            ))?;
            let t1_dc = s.draft_consumed();

            // Turn 2: undrafted, on extending conversation.
            let mut p2 = p1.clone();
            p2.extend(&Tokens::from_ids(&t1.tokens))?;
            p2.extend(&Tokens::from_ids(&[5, 6]))?;
            let t2 = block_on(req.generate(
                &mut s,
                &p2,
                &TINY_MTP_LM,
                &GenerateOptions {
                    max_tokens: 4,
                    grammar: Some(Grammar::Tokens(vec![7, 8])),
                    draft: DraftPolicy::Off,
                    ..GenerateOptions::default()
                },
            ))?;
            let t2_dc = s.draft_consumed();

            // Turn 3: back to Auto ON on extending conversation -> must catch up cleanly & match oracle!
            let mut p3 = p2.clone();
            p3.extend(&Tokens::from_ids(&t2.tokens))?;
            p3.extend(&Tokens::from_ids(&[9, 10]))?;
            let t3 = block_on(req.generate(
                &mut s,
                &p3,
                &TINY_MTP_LM,
                &GenerateOptions {
                    max_tokens: 6,
                    draft: DraftPolicy::Auto,
                    ..GenerateOptions::default()
                },
            ))?;
            let t3_dc = s.draft_consumed();
            let t3_c = s.consumed();

            let mut fresh = req.session("m");
            let t3_oracle = block_on(req.generate(
                &mut fresh,
                &p3,
                &TINY_MTP_LM,
                &GenerateOptions {
                    max_tokens: 6,
                    draft: DraftPolicy::Off,
                    ..GenerateOptions::default()
                },
            ))?;
            Ok::<_, AuthorError>((t1, t2, t3, t3_oracle, t1_dc, t2_dc, t3_dc, t3_c))
        })
        .unwrap();

        assert!(t1.usage.drafted > 0, "Turn 1 Auto must be active");
        assert!(t1_dc > 0);
        assert_eq!(t2.usage.drafted, 0, "Turn 2 is undrafted");
        assert_eq!(t2_dc, 0, "Turn 2 non-MTP turn must clear stale draft_consumed");
        assert!(t3.usage.drafted > 0, "Turn 3 short-prefix Auto must re-enable MTP");
        assert_eq!(t3_dc, t3_c, "Turn 3 draft_consumed must stay aligned with consumed");
        assert_eq!(t3.tokens, t3_oracle.tokens, "Turn 3 must match fresh oracle bit-exact");

        // Large-prefix preservation (> 512 tokens): Turn 1 Off (520 tokens) -> Turn 2 Auto
        // preserves the 520-token KV cache hit and stays safely Lockstep instead of re-prefilling!
        let (big_t2, big_oracle) = with_request(&mut host, |req| {
            let mut s = req.session("m");
            let long_ids: Vec<u32> = (0..520).map(|i| 2 + (i % 12) as u32).collect();
            let p_long = Tokens::from_ids(&long_ids);
            let _ = block_on(req.generate(
                &mut s,
                &p_long,
                &TINY_MTP_LM,
                &GenerateOptions {
                    max_tokens: 1,
                    draft: DraftPolicy::Off,
                    ..GenerateOptions::default()
                },
            ))?;
            let mut p_ext = p_long.clone();
            p_ext.extend(&Tokens::from_ids(&[3, 4]))?;
            let t2 = block_on(req.generate(
                &mut s,
                &p_ext,
                &TINY_MTP_LM,
                &GenerateOptions {
                    max_tokens: 4,
                    draft: DraftPolicy::Auto,
                    ..GenerateOptions::default()
                },
            ))?;
            let mut fresh = req.session("m");
            let oracle = block_on(req.generate(
                &mut fresh,
                &p_ext,
                &TINY_MTP_LM,
                &GenerateOptions {
                    max_tokens: 4,
                    draft: DraftPolicy::Off,
                    ..GenerateOptions::default()
                },
            ))?;
            Ok::<_, AuthorError>((t2, oracle))
        })
        .unwrap();
        assert_eq!(big_t2.usage.cached, 520, "Auto must preserve >512-token target KV cache");
        assert_eq!(big_t2.usage.drafted, 0);
        assert_eq!(big_t2.tokens, big_oracle.tokens);
    }
}

#[cfg(test)]
mod template_dialect_tests {
    use super::*;
    use crate::author::tool_calls::Function;

    fn dummy_forward<'g>(_o: &Ops<'g>, _t: &Toks<'g>, _p: &Pos<'g>, _kv: &mut Kv<'g>) -> AuthorResult<LmOut<'g>> {
        Err(AuthorError::Unsupported { op: "dummy".into(), detail: "template test".into() })
    }

    static DUMMY_LM: Lm = Lm { forward: dummy_forward, media: None, draft: None, chat_dialect: None };

    fn test_tokenizer() -> Tokenizer {
        Tokenizer::from_whitespace_vocab(&[
            "<unk>", "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
            "system", "user", "assistant", "guide", "hello", "reply", "followup",
        ])
    }

    #[test]
    fn generic_chatml_fallback_renders_clean_turns_and_hashes_dialect_and_positions_in_semantic_id() {
        let tok = test_tokenizer();
        let u1 = [UserPart::Text("hello")];
        let a1 = [Part::Text("reply".to_owned())];
        let u2 = [UserPart::Text("followup")];
        let turns = [Turn::System("guide"), Turn::User(&u1), Turn::Assistant(&a1), Turn::User(&u2)];
        let chat = Chat { turns: &turns, generation_prompt: true, reasoning: Reasoning::Off, tools: None };
        let rendered = render_chat_template("llm", &DUMMY_LM, &tok, None, &chat).unwrap();
        assert_eq!(
            rendered.effective_prompt(),
            "<|im_start|>system\nguide<|im_end|>\n\
             <|im_start|>user\nhello<|im_end|>\n\
             <|im_start|>assistant\nreply<|im_end|>\n\
             <|im_start|>user\nfollowup<|im_end|>\n\
             <|im_start|>assistant\n"
        );
        assert_eq!(rendered.generation_prefix(), "");

        // StreamAccumulator sees a closed compact think prefix so it will not open a thinking block.
        let acc = StreamAccumulator::new(0, "<think></think>", Vec::new(), false);
        assert!(!acc.in_thinking && !acc.allow_thinking_open);

        fn alt_render(_: &Chat<'_>, _: Option<CallForm>, out: &mut PromptBuilder<'_>) -> AuthorResult<()> {
            out.text("custom");
            Ok(())
        }
        fn alt_cut(_: &str) -> String {
            "</think>".into()
        }
        fn alt_call(_: Option<&str>) -> Option<CallForm> {
            None
        }
        fn dummy_layout(_: &SlotFacts, _: &MediaInfo) -> AuthorResult<MediaLayout> {
            Ok(MediaLayout { pieces: Vec::new() })
        }
        fn dummy_encode<'g>(_: &Ops<'g>, _: &Patches<'g>) -> AuthorResult<MediaRows<'g>> {
            Err(AuthorError::Unsupported { op: "dummy".into(), detail: "test".into() })
        }
        fn dummy_pos(_: PatchGrid, _: u32) -> AuthorResult<Vec<i32>> {
            Ok(Vec::new())
        }

        let with_dialect = Lm {
            chat_dialect: Some(ChatDialectSpec {
                render: alt_render,
                thinking_cutoff: alt_cut,
                call_form: alt_call,
            }),
            ..DUMMY_LM
        };
        assert_ne!(DUMMY_LM.semantic_id(), with_dialect.semantic_id());
        assert_ne!(DUMMY_LM, with_dialect);

        let with_media_none = Lm {
            media: Some(MediaModel { layout: dummy_layout, encode: dummy_encode, positions: None }),
            ..DUMMY_LM
        };
        let with_media_pos = Lm {
            media: Some(MediaModel { layout: dummy_layout, encode: dummy_encode, positions: Some(dummy_pos) }),
            ..DUMMY_LM
        };
        assert_ne!(with_media_none.semantic_id(), with_media_pos.semantic_id());
        assert_ne!(with_media_none, with_media_pos);
    }

    /// Whatever a schema lets through right after a thought, the answer can still go on from.
    #[test]
    fn a_schema_holds_an_answer_as_it_is_kept_after_a_thought() {
        let words = ["<think>", "</think>", "\n", "\n\n", " ", "  ", "\n {", "\n  {", "\n\n{", "  {", "{", "}"];
        let tok = Tokenizer::from_whitespace_vocab(&words);
        let schema = JsonSchema::parse(r#"{"type": "object"}"#).unwrap();
        let rules = Rules::Schema(&schema);
        let kept = |stream: &StreamAccumulator| {
            let mut logits = vec![1.0; words.len()];
            Held::new(Some(rules)).mask(&tok, &mut logits, stream, 0).unwrap();
            words.into_iter().enumerate().filter(|(id, _)| logits[*id].is_finite()).map(|(_, word)| word).collect::<Vec<_>>()
        };
        // A stop string that begins with a newline has the stream hold newlines back.
        for stops in [vec![], vec!["\n\nUser:".to_owned()]] {
            let mut stream = StreamAccumulator::new(0, "<think>\n", stops, false);
            stream.push_bytes(b"a thought</think>", None);
            for before in ["", "\n", "\n\n"] {
                let mut stream = stream.clone();
                stream.push_bytes(before.as_bytes(), None);
                let first = kept(&stream);
                assert!(["\n {", "\n\n{", "{"].iter().all(|word| first.contains(word)), "{before:?}: {first:?}");
                assert!(!first.contains(&"\n  {") && !first.contains(&"  {"), "{before:?}: {first:?}");
                for word in first {
                    let mut stream = stream.clone();
                    stream.push_bytes(word.as_bytes(), None);
                    assert!(!kept(&stream).is_empty());
                }
            }
        }
    }

    #[test]
    fn a_call_is_told_by_its_tokens_wherever_they_come() {
        let call = "\n{\"name\": \"f\"}\n";
        let words = ["<unk>", "</think>", CALL, CALL_END, "\n", "<tool", "_call>", call, "</tool", "Well.", "<tool_call>?"];
        let tok = Tokenizer::from_whitespace_vocab(&words);
        let function = Function { name: "f".into(), description: String::new(), parameters: serde_json::Value::Null, strict: Some(false) };
        let tools = Tools { functions: vec![function], choice: ToolChoice::Auto, allowed: Vec::new(), parallel: true };
        // A stop string that begins with a newline has the stream hold newlines back.
        for stops in [vec![], vec!["\n\nUser:".to_owned()]] {
            let made = |ids: &[u32]| {
                let mut stream = StreamAccumulator::new(0, "<think>\n", stops.clone(), false);
                stream.calls = Some(CallReader::new(Arc::new(Calls::new(&tools, CallForm::Json).unwrap()), false, call_tokens(&tok).is_some()));
                ids.iter().for_each(|&id| assert_eq!(stream.push_token(id, &tok, None), None));
                (0..words.len()).for_each(|_| assert_eq!(stream.push_bytes(b"", None), None));
                stream.parts.iter().filter(|part| matches!(part, Part::ToolCall { .. })).count()
            };
            assert_eq!(made(&[2, 7, 3, 1, 4, 4, 2, 7, 3]), 1, "one in the thought is none");
            assert_eq!(made(&[1, 9, 4, 2, 7, 3, 4, 2, 7, 3]), 2);
            assert_eq!(made(&[1, 9, 5, 6, 7, 8, 6]), 0, "spelled by other tokens");
            assert_eq!(made(&[1, 10, 5, 6, 4, 2, 7, 3]), 1);
        }
        // A thought the model began itself, after a new line, and one that ends within a character.
        for thought in [&[&b"\n"[..], b"<think>", b"a", b"</think>"][..], &[b"<think>", b"a\xc3", b"</think>"], &[b"<think>", b"\xc3\xff\xc3", b"</think>", b"\n\n"]] {
            let mut stream = StreamAccumulator::new(0, "", Vec::new(), false);
            stream.calls = Some(CallReader::new(Arc::new(Calls::new(&tools, CallForm::Json).unwrap()), false, true));
            thought.iter().for_each(|bytes| assert_eq!(stream.push_bytes(bytes, None), None));
            [2, 7, 3].iter().for_each(|&id| assert_eq!(stream.push_token(id, &tok, None), None));
            assert_eq!(stream.parts.iter().filter(|part| matches!(part, Part::ToolCall { .. })).count(), 1, "{thought:?}");
        }
    }

    #[test]
    fn a_held_answer_goes_on_only_with_whole_characters() {
        let e = "é".as_bytes();
        assert!(spells(&[], b"a") && spells(&[], &e[..1]) && spells(&e[..1], &e[1..]) && spells(&e[..1], &[e[1], b'"']));
        assert!(!spells(&[], &e[1..]) && !spells(&[], &[b'a', e[1]]) && !spells(&e[..1], b"\""));
    }

    #[test]
    fn the_likeliest_word_that_fits_is_found_wherever_it_ranks() {
        let schema = JsonSchema::parse(r#"{"type": "integer"}"#).unwrap();
        let rules = Rules::Schema(&schema);
        for (ranks, most, expected) in
            [(&[10, 12][..], 1, &[10][..]), (&[70, 90], 1, &[70]), (&[1500], 1, &[1500]), (&[3, 500, 1500], 3, &[3, 500]), (&[3, 1500], 0, &[3])]
        {
            let words: Vec<String> = (0..2000).map(|i| if ranks.contains(&i) { "7".into() } else { format!("w{i}") }).collect();
            let tok = Tokenizer::from_whitespace_vocab(&words.iter().map(String::as_str).collect::<Vec<_>>());
            let mut logits: Vec<f32> = (0..2000).map(|i| -(i as f32)).collect();
            let stream = StreamAccumulator::new(0, "", Vec::new(), false);
            Held::new(Some(rules)).mask(&tok, &mut logits, &stream, most).unwrap();
            let kept: Vec<usize> = (0..2000).filter(|&i| logits[i].is_finite()).collect();
            assert_eq!(kept, expected, "{ranks:?} {most}");
        }
    }

    /// Qwen3 begins its thought itself, in one token or in several.
    #[test]
    fn a_thought_spelled_in_pieces_is_no_part_of_the_answer() {
        let words = ["<unk>", "</s>", CALL, CALL_END, "<th", "ink>", "So.", "</think>", "\n\n", "It's", " clear."];
        let tok = Tokenizer::from_whitespace_vocab(&words);
        let function = Function { name: "f".into(), description: String::new(), parameters: serde_json::json!({"type": "object"}), strict: None };
        let tools = Tools { functions: vec![function], choice: ToolChoice::Auto, allowed: Vec::new(), parallel: true };
        let calls = Calls::new(&tools, CallForm::Json).unwrap();
        let mut stream = StreamAccumulator::new(0, "", Vec::new(), false);
        let mut held = Held::new(Some(Rules::Calls(&calls, None)));
        for id in 4..words.len() {
            let mut logits = vec![0.0; words.len()];
            held.mask(&tok, &mut logits, &stream, 0).unwrap();
            assert!(logits[id].is_finite(), "{:?}", words[id]);
            stream.push_token(id as u32, &tok, None);
        }
        assert_eq!(stream.visible_text, "It's clear.");
    }

    /// Each has a token of its own, which is a tag only there; words that look like one are spelled with others.
    #[test]
    fn a_calls_tags_may_come_only_where_it_begins_and_ends() {
        let tok = Tokenizer::from_whitespace_vocab(&["<unk>", "</s>", CALL, CALL_END, "a", "\n", "<"]);
        let parameters = serde_json::json!({"type": "object", "properties": {"s": {"type": "string"}}});
        // After `written`, whose tags are their tokens, and `spelled`, which other tokens wrote.
        let after = |thought: &str, choice, form, answer: Option<&serde_json::Value>, written: &str, spelled: &str| {
            let function = Function { name: "f".into(), description: String::new(), parameters: parameters.clone(), strict: None };
            let tools = Tools { functions: vec![function], choice, allowed: Vec::new(), parallel: true };
            let mut stream = StreamAccumulator::new(0, "<think>\n", Vec::new(), false);
            let calls = Arc::new(Calls::new(&tools, form).unwrap());
            stream.calls = Some(CallReader::new(calls.clone(), answer.is_some(), true));
            stream.push_bytes(thought.as_bytes(), None);
            let mut rest = written;
            while let Some((at, tag)) = [CALL, CALL_END].into_iter().filter_map(|tag| Some((rest.find(tag)?, tag))).min() {
                stream.push_bytes(rest[..at].as_bytes(), None);
                stream.push_token(tok.token_to_id(tag).unwrap(), &tok, None);
                rest = &rest[at + tag.len()..];
            }
            stream.push_bytes(rest.as_bytes(), None);
            stream.push_bytes(spelled.as_bytes(), None);
            let mut logits = vec![0.0; tok.vocab_size()];
            let answer = answer.map(|answer| JsonSchema::parse(&answer.to_string()).unwrap());
            Held::new(Some(Rules::Calls(&calls, answer.as_ref()))).mask(&tok, &mut logits, &stream, 0).unwrap();
            [CALL, CALL_END, "a"].map(|tag| logits[tok.token_to_id(tag).unwrap() as usize].is_finite())
        };
        let (nowhere, begins, ends) = ([false; 2], [true, false], [false, true]);
        let page = format!("\n</parameter>\n</function>\n{CALL_END}");
        for (spelled, expected) in [(page.clone(), [false, false, true]), (format!("{page}a\n</parameter>\n</function>\n"), [false, true, true])] {
            assert_eq!(after("So</think>", ToolChoice::Auto, CallForm::XmlCompact, None, &format!("{CALL}\n<function=f>\n<parameter=s>\na"), &spelled), expected);
        }
        for (form, value, whole) in [
            (CallForm::Json, "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"s\": \"a", "\"}}\n"),
            (CallForm::XmlCompact, "<tool_call>\n<function=f>\n<parameter=s>\na", "\n</parameter>\n</function>\n"),
        ] {
            for (choice, answer, written, expected) in [
                (ToolChoice::Auto, None, "a", begins),
                (ToolChoice::None, None, "a", nowhere),
                (ToolChoice::Required, None, "", begins),
                (ToolChoice::Auto, None, value, nowhere),
                (ToolChoice::Auto, None, &format!("{value}{whole}"), ends),
                (ToolChoice::Auto, None, &format!("{value}{whole}{CALL_END}"), begins),
                (ToolChoice::Auto, Some(&parameters), "", begins),
                (ToolChoice::Auto, Some(&parameters), "{\"s\": \"a", nowhere),
            ] {
                // The thought ended by itself, or at its limit.
                for thought in ["So.\n</think>\n\n", &format!("So{DEFAULT_THOUGHT_CUT}"), "So</think>"] {
                    let [opens, closes, _] = after(thought, choice, form, answer, written, "");
                    assert_eq!([opens, closes], expected, "{form:?} {choice:?} {thought:?} {written:?}");
                }
            }
        }
    }

    #[test]
    fn repeat_penalty_covers_conversation_past_64_while_presence_and_frequency_cover_reply_only() {
        // Token 0 appears at pos 0, followed by 100 filler tokens (distance 100 > 64).
        let mut history = Vec::with_capacity(103);
        history.push(0u32);
        history.extend(std::iter::repeat_n(2u32, 100));
        let prompt_len = history.len();

        // Neutral penalties leave logits untouched.
        let mut neutral = [10.0_f32, 8.5, -2.0];
        apply_penalties(&mut neutral, &history, prompt_len, &Penalties::default());
        assert_eq!(neutral, [10.0, 8.5, -2.0]);

        // Presence & frequency ignore prompt-only occurrences (before any reply token is written).
        let mut reply_only = [10.0_f32, 8.5, -2.0];
        let pf = Penalties { presence: 3.0, frequency: 2.0, ..Penalties::default() };
        apply_penalties(&mut reply_only, &history, prompt_len, &pf);
        assert_eq!(reply_only, [10.0, 8.5, -2.0]);

        // Repeat penalty covers the entire conversation past 64 tokens (positive divided, negative multiplied).
        let mut rep = [10.0_f32, 8.5, -2.0];
        let rp = Penalties { repeat: 1.5, ..Penalties::default() };
        apply_penalties(&mut rep, &history, prompt_len, &rp);
        assert!((rep[0] - 10.0 / 1.5).abs() < 1e-5 && rep[0] < rep[1]);
        assert_eq!(rep[1], 8.5);
        assert!((rep[2] - (-3.0)).abs() < 1e-5);

        // Once the reply itself repeats token 0 twice, presence + frequency penalize only token 0.
        history.extend([0u32, 0u32]);
        let mut after_reply = [10.0_f32, 8.5, -2.0];
        apply_penalties(&mut after_reply, &history, prompt_len, &pf);
        assert!((after_reply[0] - 3.0).abs() < 1e-5 && after_reply[0] < after_reply[1]);
        assert_eq!(after_reply[1], 8.5);
        assert_eq!(after_reply[2], -2.0, "prompt-only filler token must stay unpenalized");
    }

    #[test]
    fn multi_token_stop_holdback_and_mid_answer_literal_think_preserve_clean_stream() {
        // Multi-token stop string "END" split across "E", "N", "D" must hold back partial prefixes
        // with zero TextDelta or visible_text leakage.
        let tok = Tokenizer::from_whitespace_vocab(&[
            "<unk>", "alpha", "E", "N", "D", "Here", "tag:", "<think>", "hello", "</think>",
        ]);
        let mut acc = StreamAccumulator::new(0, "", vec!["END".to_owned()], true);
        let mut out_events = VecDeque::new();
        assert_eq!(acc.push_token(1, &tok, None), None);
        acc.drain_new_events(&mut out_events);
        assert_eq!(out_events.len(), 1);
        assert_eq!(acc.push_token(2, &tok, None), None);
        acc.drain_new_events(&mut out_events);
        assert_eq!(out_events.len(), 1, "partial prefix 'E' must be held back");
        assert_eq!(acc.push_token(3, &tok, None), None);
        acc.drain_new_events(&mut out_events);
        assert_eq!(out_events.len(), 1, "partial prefix 'EN' must be held back");
        assert_eq!(acc.push_token(4, &tok, None), Some("END".to_owned()));
        acc.drain_new_events(&mut out_events);
        assert!(acc.holdback.is_empty());
        assert_eq!(acc.visible_text, "alpha");
        let joined: String = out_events
            .iter()
            .filter_map(|d| match &d.part {
                Part::Text(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(joined, "alpha");

        // Mid-answer literal `<think>` (both after visible text and under closed Reasoning::Off
        // prefix) stays verbatim Part::Text and never opens Part::Thinking.
        for gen_prefix in ["", "<think>\n\n</think>\n\n"] {
            let mut acc = StreamAccumulator::new(0, gen_prefix, Vec::new(), true);
            for id in [5u32, 6, 7, 8, 9] {
                assert_eq!(acc.push_token(id, &tok, None), None);
            }
            assert!(acc.holdback.is_empty());
            assert!(
                acc.visible_text.contains("<think>")
                    && acc.visible_text.contains("hello")
                    && acc.visible_text.contains("</think>"),
                "gen_prefix={gen_prefix:?}: got {:?}",
                acc.visible_text
            );
            assert!(
                acc.parts.iter().all(|p| !matches!(p, Part::Thinking(_))),
                "gen_prefix={gen_prefix:?}: literal mid-answer <think> must stay Part::Text, got {:?}",
                acc.parts
            );
        }
    }
}

#[cfg(test)]
mod prefix_cache_tests {
    use super::*;

    #[test]
    fn a_shorter_prefix_with_the_head_is_not_worth_reading_a_picture_again() {
        use DraftPolicy::{Auto, Force, Off};
        let mut store = crate::exec::DeviceTensorStore::new();
        let mut tensor = || {
            store
                .insert_cpu_resident(TensorDesc::contiguous([1], DType::F32), vec![0; 4])
                .unwrap()
        };
        // The head has read four tokens, the model ten.
        for (picture, drafts, best) in [
            (3, Auto, 4),
            (4, Auto, 10),
            (9, Auto, 10),
            (10, Auto, 4),
            (4, Force(2), 4),
            (3, Off, 10),
        ] {
            let spans = |n: usize| {
                let span = PrefixMediaSpan {
                    start: picture,
                    len: 1,
                    digest: [7; 32],
                    layout: None,
                };
                Vec::from_iter(Some(span).filter(|span| span.start < n))
            };
            let mut cache = LlmPrefixCache::new(4);
            for (n, has_head) in [(4, true), (10, false)] {
                let kept = BTreeMap::from([((0, "gdn"), (Keep::Latest, tensor()))]);
                let head = has_head.then(|| Head {
                    state: State {
                        cap: 0,
                        kept: BTreeMap::new(),
                    },
                    carry: tensor(),
                });
                let entry = CachedPrefixEntry {
                    consumed: n,
                    tokens: vec![2; n],
                    positions: (0..n as i32).collect(),
                    kinds: vec![TokenKind::Text; n],
                    media_spans: spans(n),
                    state: ModelState {
                        target: State { cap: 0, kept },
                        head,
                    },
                    ..Default::default()
                };
                assert!(cache.insert(entry, 1 << 20).is_empty());
            }
            let query = LlmPrefixQuery {
                authority_scope: None,
                role: String::new(),
                model_ptr: 0,
                config_digest: [0; 32],
                weights_revision: 0,
                adapter_digest: 0,
                template_id: None,
                tokens: vec![2; 12],
                positions: (0..12).collect(),
                mrope_positions: None,
                kinds: vec![TokenKind::Text; 12],
                media_spans: spans(12),
                drafts,
            };
            let found = cache.lookup_best(&query).map(|(n, _)| n);
            assert_eq!(found, Some(best), "a picture at {picture}, {drafts:?}");
        }
    }

    #[test]
    fn oversized_prefix_does_not_displace_a_smaller_cached_turn() {
        let mut store = crate::exec::DeviceTensorStore::new();
        let mut cache = LlmPrefixCache::new(2);
        let mut make = |n| {
            let dev = store
                .insert_cpu_resident(TensorDesc::contiguous([n], DType::F32), vec![0; n * 4])
                .unwrap();
            let kept = BTreeMap::from([((0, "gdn"), (Keep::Latest, dev))]);
            let state = ModelState {
                target: State { cap: 0, kept },
                head: None,
            };
            CachedPrefixEntry {
                state,
                ..Default::default()
            }
        };
        let small = make(4);
        let large = make(5);
        let id = large.state.values().next().unwrap().id();
        assert!(cache.insert(small, 16).is_empty());
        let released = cache.insert(large, 16);
        assert_eq!(released.len(), 1);
        assert_eq!(released[0].id(), id);
        assert_eq!(cache.entries.len(), 1);
        assert_eq!(cache.entries[0].bytes(), 16);
    }

    #[test]
    fn right_pad_token_id_resolution_prefers_pad_then_endoftext_then_eos() {
        let make_bpe = |vocab: serde_json::Value, added: serde_json::Value, cfg: serde_json::Value| {
            let tok_json = serde_json::json!({
                "added_tokens": added,
                "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
                "decoder": {"type": "ByteLevel"},
                "model": { "type": "BPE", "vocab": vocab, "merges": [] }
            });
            Tokenizer::from_hf_tokenizer_json(&serde_json::to_vec(&tok_json).unwrap())
                .unwrap()
                .with_hf_tokenizer_config_json(&serde_json::to_vec(&cfg).unwrap())
                .unwrap()
        };

        // 1. Explicit configured `pad_token` wins.
        let tok_with_pad = make_bpe(
            serde_json::json!({"<unk>": 0, "<|endoftext|>": 1, "<|im_end|>": 2, "<pad>": 3, "hi": 4}),
            serde_json::json!([
                {"id": 1, "content": "<|endoftext|>", "special": true},
                {"id": 2, "content": "<|im_end|>", "special": true},
                {"id": 3, "content": "<pad>", "special": true}
            ]),
            serde_json::json!({"eos_token": "<|im_end|>", "pad_token": "<pad>"}),
        );
        assert_eq!(encode_text::resolve_right_pad_token_id(&tok_with_pad), 3);

        // 2. Without configured `pad_token`, `<|endoftext|>` in vocab wins over `<|im_end|>`.
        let tok_endoftext =
            Tokenizer::from_whitespace_vocab(&["<unk>", "<|endoftext|>", "<|im_end|>"]);
        assert_eq!(tok_endoftext.special_tokens().pad, None);
        assert_eq!(encode_text::resolve_right_pad_token_id(&tok_endoftext), 1);

        // 3. Without `pad_token` or `<|endoftext|>`, falls back to `eos_token`.
        let tok_eos = make_bpe(
            serde_json::json!({"<unk>": 0, "hi": 1, "</s>": 2}),
            serde_json::json!([{"id": 2, "content": "</s>", "special": true}]),
            serde_json::json!({"eos_token": "</s>", "pad_token": null}),
        );
        assert_eq!(tok_eos.special_tokens().pad, None);
        assert_eq!(encode_text::resolve_right_pad_token_id(&tok_eos), 2);

        // 4. Without any special tokens, falls back safely to `0`.
        let fallback_tok = Tokenizer::from_whitespace_vocab(&["<unk>", "cat", "sat"]);
        assert_eq!(encode_text::resolve_right_pad_token_id(&fallback_tok), 0);
    }
}

#[cfg(test)]
mod encode_text_tests {
    use super::*;

    #[test]
    fn layer_pack_interleaved_packs_feature_major_dl_for_rank2_and_rank3() {
        use crate::author::{MemoryWeightResolver, decode_f32_slice, encode_f32_slice};
        use crate::exec::executor::execute_plan;
        use crate::exec::planner::compile_plan_ladder_prepared;
        use crate::exec::{ExecTarget, HardwareBudget, LiveExecBackend};
        use crate::{Engine, SmArch};

        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 28,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let empty = MemoryWeightResolver::new();
        let (s, d, l_cnt) = (2usize, 3usize, 4usize);

        // Rank-2 `[S, D]` -> `[S, D * L]` with `out[t, c * L + l] == layer[l][t, c]`.
        let layer_vals: Vec<Vec<f32>> = (0..l_cnt)
            .map(|l| (0..(s * d)).map(|idx| (l * 100 + idx) as f32).collect())
            .collect();
        let descs2: Vec<(&str, TensorDesc)> = (0..l_cnt)
            .map(|_| ("l", TensorDesc::contiguous([s, d], DType::F32)))
            .collect();
        let g2 = Ops::record(&descs2, &empty, |ops, ins| {
            pack_tapped_layers(ops, ins, LayerPack::Interleaved)
        })
        .unwrap();
        assert_eq!(g2.value_desc(g2.outputs[0]).unwrap().shape, vec![s, d * l_cnt]);
        let plan2 = compile_plan_ladder_prepared(&g2, ExecTarget::CpuRef, &budget, |_, _| Ok(1 << 20))
            .unwrap()
            .primary()
            .unwrap()
            .clone();
        let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm90));
        let mut ins2 = BTreeMap::new();
        for (&id, vals) in g2.inputs.iter().zip(&layer_vals) {
            ins2.insert(id, encode_f32_slice(vals, DType::F32).unwrap());
        }
        let out2 = decode_f32_slice(
            &execute_plan(&g2, &plan2, &mut backend, &ins2).unwrap().outputs[&g2.outputs[0]],
            DType::F32,
        )
        .unwrap();
        for t in 0..s {
            for c in 0..d {
                for l in 0..l_cnt {
                    assert_eq!(out2[t * (d * l_cnt) + c * l_cnt + l], layer_vals[l][t * d + c]);
                }
            }
        }

        // Rank-3 `[B=2, S, D]` -> `[2, S, D * L]` with `out[b, t, c * L + l] == layer[l][b, t, c]`.
        let b = 2usize;
        let layer_vals3: Vec<Vec<f32>> = (0..l_cnt)
            .map(|l| (0..(b * s * d)).map(|idx| (l * 1000 + idx) as f32).collect())
            .collect();
        let descs3: Vec<(&str, TensorDesc)> = (0..l_cnt)
            .map(|_| ("l", TensorDesc::contiguous([b, s, d], DType::F32)))
            .collect();
        let g3 = Ops::record(&descs3, &empty, |ops, ins| {
            pack_tapped_layers(ops, ins, LayerPack::Interleaved)
        })
        .unwrap();
        assert_eq!(g3.value_desc(g3.outputs[0]).unwrap().shape, vec![b, s, d * l_cnt]);
        let plan3 = compile_plan_ladder_prepared(&g3, ExecTarget::CpuRef, &budget, |_, _| Ok(1 << 20))
            .unwrap()
            .primary()
            .unwrap()
            .clone();
        let mut ins3 = BTreeMap::new();
        for (&id, vals) in g3.inputs.iter().zip(&layer_vals3) {
            ins3.insert(id, encode_f32_slice(vals, DType::F32).unwrap());
        }
        let out3 = decode_f32_slice(
            &execute_plan(&g3, &plan3, &mut backend, &ins3).unwrap().outputs[&g3.outputs[0]],
            DType::F32,
        )
        .unwrap();
        for bi in 0..b {
            for t in 0..s {
                for c in 0..d {
                    for l in 0..l_cnt {
                        let got = out3[(bi * s + t) * (d * l_cnt) + c * l_cnt + l];
                        let want = layer_vals3[l][(bi * s + t) * d + c];
                        assert_eq!(got, want);
                    }
                }
            }
        }
    }

    #[test]
    fn a_saved_chat_that_lost_a_tensor_is_not_read() {
        let mut store = crate::exec::DeviceTensorStore::new();
        let mut tensor = || store.insert_cpu_resident(TensorDesc::contiguous([1], DType::F32), vec![0; 4]).unwrap();
        let mut cache = LlmPrefixCache::new(4);
        let [whole, lost, other] = [(); 3].map(|()| tensor());
        for (tokens, state) in [(1, vec![&whole]), (2, vec![&lost, &other])] {
            let kept = state.into_iter().enumerate().map(|(layer, value)| ((layer, "gdn"), (Keep::Latest, value.clone()))).collect();
            let state = ModelState { target: State { cap: 0, kept }, head: None };
            cache.insert(CachedPrefixEntry { tokens: vec![tokens], state, ..Default::default() }, 1 << 20);
        }
        let released = cache.take_lost(|saved| saved.id() != lost.id());
        assert_eq!(released.iter().map(DeviceTensorId::id).collect::<Vec<_>>(), [lost.id(), other.id()]);
        assert_eq!((cache.entries.len(), cache.entries[0].tokens.clone()), (1, vec![1]));
    }

    /// The point that a message goes on from is an earlier one if the message will be saved behind it, which another answer to the
    /// same message isn't. Never the system prompt before it, nor another chat that only starts alike.
    #[test]
    fn only_what_a_message_goes_on_from_and_leaves_behind_is_an_earlier_point() {
        let mut store = crate::exec::DeviceTensorStore::new();
        let mut cache = LlmPrefixCache::new(4);
        let long = |tokens: &[u32]| (tokens.to_vec(), (0..tokens.len() as i32).collect::<Vec<_>>(), vec![TokenKind::Text; tokens.len()]);
        let [_, chat, _] = [(true, &[1, 1][..]), (false, &[1, 1, 2, 2][..]), (false, &[1, 1, 3, 3][..])].map(|(is_system, ids)| {
            let (tokens, positions, kinds) = long(ids);
            let value = store.insert_cpu_resident(TensorDesc::contiguous([1], DType::F32), vec![0; 4]).unwrap();
            let kept = BTreeMap::from([((0, "k"), (Keep::Rows { axis: 0, tokens: 1 }, value.clone()))]);
            let state = ModelState { target: State { cap: 0, kept }, head: None };
            let consumed = ids.len();
            let entry = CachedPrefixEntry { is_system, consumed, tokens, positions, kinds, next_turn_at: consumed, state, ..Default::default() };
            assert!(cache.insert(entry, 1 << 20).is_empty());
            value.id()
        });
        let earlier = |ids: &[u32], end: usize| {
            let (tokens, positions, kinds) = long(ids);
            let message = LlmPrefixQuery {
                authority_scope: None,
                role: String::new(),
                model_ptr: 0,
                config_digest: [0; 32],
                weights_revision: 0,
                adapter_digest: 0,
                template_id: None,
                tokens,
                positions,
                mrope_positions: None,
                kinds,
                media_spans: Vec::new(),
                drafts: DraftPolicy::Off,
            };
            Vec::from_iter(cache.only_in_earlier_points(&[SavedLater { message, end, alive: std::sync::Weak::new() }]))
        };
        assert_eq!(earlier(&[1, 1, 2, 2, 5, 5], 5), [chat]);
        assert!(earlier(&[1, 1, 2, 2, 5, 5], 4).is_empty(), "the same message again");
        assert!(earlier(&[1, 1, 3, 9], 4).is_empty(), "another chat that starts alike");
    }
}
