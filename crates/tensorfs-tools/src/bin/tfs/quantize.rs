//! `tfs quantize`: pure-Rust checkpoint quantization over `tensorfs_tools::Writer::quantize`.

use std::path::Path;

use tensorfs::Client;

use crate::{Args, Done};

mod enabled {
    use std::collections::BTreeMap;
    use std::fs::{File, OpenOptions};
    use std::io::BufWriter;
    use std::path::Path;

    use serde_json::json;
    use tensorfs::failure::fail;
    use tensorfs::format::{label, Provenance, Value};
    use tensorfs::{Checkpoint, Client, Failure, Kind, Open, Ref, Result};
    use tensorfs_tools::quantize::{
        effective_excludes, select_with_observer, SchemeSpec, SelectionOptions,
    };
    use tensorfs_tools::{
        open_writer, quantization_implementation, ConversionControl, Quantization, QuantizeTensor,
        WriterOptions,
    };

    use crate::{object, Args, Done};

    enum Output<'a> {
        Upload(Ref),
        Local(Ref),
        Dest(&'a Path),
    }

    // Reserve a new local file before starting a possibly streaming conversion.
    // Drop an incomplete report on any failure, including a short write or disk full.
    struct ReportFile<'a> {
        path: &'a Path,
        file: Option<File>,
    }

    impl<'a> ReportFile<'a> {
        fn reserve(args: &'a Args, output: &Output<'_>) -> Result<Option<Self>> {
            let Some(path) = args.get("report").map(Path::new) else {
                return Ok(None);
            };
            if args.all("report").len() > 1 || path.as_os_str().is_empty()
                || path.to_string_lossy().starts_with("--")
            {
                return fail(Kind::Invalid, "provide exactly one new path after --report");
            }
            let mut opts = OpenOptions::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let file = opts.write(true).create_new(true).open(path).map_err(|err| {
                let mut failure = Failure::from(err);
                failure.detail = format!("--report {}: {}", path.display(), failure.detail);
                failure
            })?;
            let report = Self { path, file: Some(file) };
            if let Output::Dest(dest) = output {
                if dest.try_exists()? && dest.canonicalize()? == path.canonicalize()? {
                    return fail(Kind::Invalid, "--report and --dest must have distinct paths");
                }
            }
            Ok(Some(report))
        }
    }

    impl Drop for ReportFile<'_> {
        fn drop(&mut self) {
            if self.file.take().is_some() {
                let _ = std::fs::remove_file(self.path);
            }
        }
    }

    impl<'a> Output<'a> {
        fn parse(args: &'a Args) -> Result<Self> {
            let upload = args.get("upload");
            let name = args.get("name");
            let dest = args.get("dest");
            let count = usize::from(upload.is_some())
                + usize::from(name.is_some())
                + usize::from(dest.is_some());
            if count != 1 {
                return fail(
                    Kind::Invalid,
                    "quantize requires exactly one output: --upload <org/name>, --name local/<name>, or --dest <path.cozytensors>",
                );
            }
            if let Some(target) = upload {
                let parsed: Ref = target.parse()?;
                if parsed.model_id.starts_with("local/")
                    || parsed.model_id.starts_with("sha256:")
                    || parsed.release.is_some()
                {
                    return fail(
                        Kind::Invalid,
                        format!("--upload {target:?}: expected <org>/<name> without @release"),
                    );
                }
                return Ok(Self::Upload(parsed));
            }
            if let Some(local) = name {
                let parsed: Ref = local.parse()?;
                if !parsed.model_id.starts_with("local/") || parsed.release.is_some() {
                    return fail(
                        Kind::Invalid,
                        format!("--name {local:?}: a local name is local/<name>"),
                    );
                }
                return Ok(Self::Local(parsed));
            }
            Ok(Self::Dest(Path::new(dest.expect("exactly one output"))))
        }
    }

    fn select_tensors(
        source: &Checkpoint,
        scheme: &SchemeSpec,
        components: &[&str],
        includes: &[&str],
        excludes: &[&str],
        mut excluded: Option<&mut Vec<serde_json::Value>>,
    ) -> Result<Vec<QuantizeTensor>> {
        let selected = select_with_observer(
            source,
            &SelectionOptions {
                default_scheme: scheme,
                overrides: &[],
                components,
                includes,
                excludes,
                output_precision: "preserve",
                strict_includes: true,
                always_apply_scheme_default_excludes: false,
                require_all_components: true,
            },
            |_, _, _| Ok(()),
            |component, tensor, reason| {
                if let Some(rows) = excluded.as_mut() {
                    rows.push(json!({
                        "component": component.name(),
                        "key": tensor.key,
                        "shape": tensor.shape,
                        "dtype": tensor.dtype.name(),
                        "reason": reason
                    }));
                }
            },
        )?;
        if selected.tensors.is_empty() {
            return fail(Kind::Invalid, "no tensors matched quantization selection");
        }
        Ok(selected.tensors)
    }

    async fn preview(
        verb: &str,
        source: &Checkpoint,
        scheme: &SchemeSpec,
        lane: &str,
        options: &Quantization<'_>,
        excluded: Vec<serde_json::Value>,
    ) -> Done {
        let preview =
            tensorfs_tools::session::preview_quantization(source, options, verb == "measure")
                .await?;
        let mut worst: Option<f64> = None;
        let (read, written_tensors, written_bytes) = options.control.progress();
        if written_tensors != 0 || written_bytes != 0 {
            return fail(Kind::Integrity, "quantization preview wrote output");
        }
        let mut measurements = Vec::with_capacity(preview.measurements.len());
        for (plan, measured) in preview.selected.iter().zip(&preview.measurements) {
            let row = &measured.tensor;
            worst = Some(worst.unwrap_or_default().max(row.relative_frobenius));
            let stats = &row.measured;
            let rms = (stats.energy / plan.spec.shape.iter().product::<u64>() as f64).sqrt();
            measurements.push(json!({
                "component": row.component, "key": row.key,
                "source_bytes_read": row.source_bytes_read,
                "energy": stats.energy, "sse": stats.sse,
                "amax": stats.amax, "rms": rms,
                "peak_to_rms": (rms > 0.0).then(|| stats.amax / rms),
                "largest_row_outlier": measured.largest_row_outlier,
                "relative_frobenius": row.relative_frobenius,
                "max_abs_error": stats.max_abs_error,
                "saturated_elements": (!scheme.is_ggml()).then_some(stats.saturated),
            }));
        }
        let human = format!(
            "{verb} {}: selected={} excluded={} payload={}B read={read}B worst_rel_frob={} (see --json for tensors)",
            scheme.name, preview.selected.len(), excluded.len(), preview.encoded_payload_bytes,
            worst.map_or_else(|| "n/a".to_owned(), |v| format!("{v:.6}")),
        );
        let doc = json!({
            "schema": "tensorfs.quantization-preview/1", "mode": verb,
            "source_header": source.id().id(), "identity": preview.identity,
            "implementation": quantization_implementation(), "lane": lane,
            "scheme": scheme.name, "selected_keys": preview.selected.len(),
            "selected": preview.selected, "excluded": excluded,
            "encoded_payload_bytes": preview.encoded_payload_bytes,
            "source_bytes_read": read, "new_bytes_written": written_bytes,
            "written_tensors": written_tensors,
            "worst_relative_frobenius": worst, "measurements": measurements,
        });
        Ok(Some((doc, human)))
    }

    fn provenance_metadata(
        source: &Checkpoint,
        scheme: &SchemeSpec,
        lane: &str,
        components: &[&str],
        includes: &[&str],
        excludes: &[&str],
        selected: &[QuantizeTensor],
    ) -> Value {
        let mut selection = BTreeMap::new();
        selection.insert("scheme".into(), Value::Str(scheme.name.to_owned()));
        selection.insert("strategy".into(), Value::Str(scheme.strategy.to_owned()));
        selection.insert("lane".into(), Value::Str(lane.to_owned()));
        selection.insert(
            "components".into(),
            Value::List(
                components
                    .iter()
                    .map(|c| Value::Str((*c).to_owned()))
                    .collect(),
            ),
        );
        selection.insert(
            "include".into(),
            Value::List(
                includes
                    .iter()
                    .map(|g| Value::Str((*g).to_owned()))
                    .collect(),
            ),
        );
        selection.insert(
            "exclude".into(),
            Value::List(
                excludes
                    .iter()
                    .map(|g| Value::Str((*g).to_owned()))
                    .collect(),
            ),
        );
        selection.insert("count".into(), Value::Int(selected.len() as i128));

        let text = |s: &str| Value::Str(s.to_owned());
        Value::Map(BTreeMap::from([
            ("package".into(), text("tensorfs-tools")),
            ("release".into(), text(tensorfs::VERSION)),
            ("recipe".into(), text("quantize")),
            ("fingerprint".into(), Value::Str(quantization_implementation())),
            ("source".into(), Value::Str(source.id().id())),
            ("plan".into(), Value::Map(selection)),
        ]))
    }

    fn parse_max_relative_frobenius(args: &Args) -> Result<Option<f64>> {
        let Some(raw) = args.get("max-relative-frobenius") else {
            return Ok(None);
        };
        let value: f64 = raw.parse().map_err(|_| Failure {
            kind: Kind::Invalid,
            detail: format!("--max-relative-frobenius {raw:?} is not a number"),
        })?;
        if !value.is_finite() || value < 0.0 {
            return fail(
                Kind::Invalid,
                "--max-relative-frobenius must be finite and nonnegative",
            );
        }
        Ok(Some(value))
    }

    pub(super) async fn run(client: &Client, _root: &Path, args: &Args) -> Done {
        let Some(source_ref) = args.pos.get(1).map(String::as_str) else {
            return Ok(None);
        };
        let scheme = SchemeSpec::parse(args.get("scheme").unwrap_or("int8.convrot"))?;
        let lane = args.get("lane").unwrap_or(scheme.default_lane);
        if !label(lane) {
            return fail(
                Kind::Invalid,
                format!("--lane {lane:?}: invalid lane label"),
            );
        }
        let verb = args.pos[0].as_str();
        let output = if matches!(verb, "plan" | "measure") {
            for flag in ["upload", "name", "dest", "resume", "report", "write"] {
                if args.get(flag).is_some() {
                    return fail(Kind::Invalid, format!("{verb} does not accept --{flag}"));
                }
            }
            None
        } else {
            Some(Output::parse(args)?)
        };
        let max_buffer_mib = args.number("max-buffer-mib", 64)?;
        if max_buffer_mib == 0 {
            return fail(Kind::Invalid, "--max-buffer-mib must be at least 1");
        }
        let max_buffer_bytes = max_buffer_mib
            .checked_mul(1024 * 1024)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| Failure {
                kind: Kind::Invalid,
                detail: format!("--max-buffer-mib {max_buffer_mib} overflows buffer size"),
            })?;
        let max_relative_frobenius = parse_max_relative_frobenius(args)?;
        let resume = args.get("resume");
        let components = args.all("component");
        let includes = args.all("include");
        let excludes = args.all("exclude");

        // Open source without passing destination --lane so the source defaults to its base lane.
        let open = Open {
            lane: None,
            gpus: Some(vec![]),
            lazy: true,
            ..Open::default()
        };
        // Client::open admits a complete portable file (including all its
        // chunks). Planning must only read its header, even on a cold store.
        let path = Path::new(source_ref);
        let source = if verb == "plan" && path.is_file() {
            let (_, header, _) = tensorfs::store::file::header(path)?;
            client.view(&header, &[], &open)?
        } else {
            client.open(source_ref, &open).await?
        };

        let mut excluded = Vec::new();
        let selected = select_tensors(
            &source,
            &scheme,
            &components,
            &includes,
            &excludes,
            output.is_none().then_some(&mut excluded),
        )?;
        let Some(output) = output else {
            let control = ConversionControl::default();
            let options = Quantization {
                tensors: &selected,
                calibration: None,
                component: None,
                max_buffer_bytes,
                max_new_bytes: u64::MAX,
                max_relative_frobenius,
                control: &control,
            };
            return preview(verb, &source, &scheme, lane, &options, excluded).await;
        };
        let recorded_excludes = effective_excludes(&scheme, &includes, &excludes);
        let evidence = ReportFile::reserve(args, &output)?;

        let writer_options = match &output {
            Output::Upload(target) => WriterOptions {
                base: Some(&source),
                resume,
                model_id: Some(&target.model_id),
                lane: Some(lane),
                ..WriterOptions::default()
            },
            Output::Local(named) => WriterOptions {
                base: Some(&source),
                resume,
                model_id: Some(&named.model_id),
                lane: Some(lane),
                ..WriterOptions::default()
            },
            Output::Dest(dest) => WriterOptions {
                dest: Some(dest),
                base: Some(&source),
                resume,
                ..WriterOptions::default()
            },
        };
        let mut writer = open_writer(client, writer_options)?;
        writer.set_metadata(
            Provenance::KEY,
            provenance_metadata(
                &source,
                &scheme,
                lane,
                &components,
                &includes,
                &recorded_excludes,
                &selected,
            ),
        )?;

        let control = ConversionControl::default();
        let options = Quantization {
            tensors: &selected,
            calibration: None,
            component: None,
            max_buffer_bytes,
            max_new_bytes: u64::MAX,
            max_relative_frobenius,
            control: &control,
        };
        let report = writer.quantize(&source, &options).await?;
        if let Some(mut evidence) = evidence {
            let file = evidence.file.as_ref().expect("reserved report file");
            tensorfs_tools::quantize::write_report(BufWriter::new(file), &source, &options, &report)?;
            file.sync_all()?;
            // The report is a measurement receipt, independent of publication.
            drop(evidence.file.take());
        }

        let committed = writer.commit().await?;
        let out_lane = committed.lane().unwrap_or(lane);
        let doc = json!({
            "tree": committed.tree().map(object),
            "header": object(committed.id()),
            "lane": out_lane,
            "scheme": scheme.name,
            "encoded_keys": report.encoded_keys,
            "reused_keys": report.reused_keys,
            "source_bytes_read": report.source_bytes_read,
            "new_bytes_written": report.new_bytes_written,
            "worst_relative_frobenius": report.worst_relative_frobenius,
            "saturated_elements": report.saturated_elements,
        });
        let worst = report
            .worst_relative_frobenius
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.6}"));
        let tree_part = committed
            .tree()
            .map(|t| format!(" tree=sha256:{}", t.sha256))
            .unwrap_or_default();
        let human = format!(
            "quantized ({}, lane {out_lane}) header=sha256:{}{tree_part}\n  encoded={} reused={} read={}B written={}B worst_rel_frob={worst} saturated={}",
            scheme.name,
            committed.id().sha256,
            report.encoded_keys,
            report.reused_keys,
            report.source_bytes_read,
            report.new_bytes_written,
            report.saturated_elements,
        );
        Ok(Some((doc, human)))
    }

    #[cfg(test)]
    mod tests {
        use std::collections::BTreeMap;
        use std::fs;
        use std::path::PathBuf;

        use tempfile::tempdir;
        use tensorfs::format::{Body, ClassRef, Dtype, Encoding, Provenance, Value};
        use tensorfs::{Client, Config, Open, Selection};
        use tensorfs_tools::{open_writer, quantization_implementation, WriterOptions};

        use super::run;
        use tensorfs_tools::quantize::{glob_match, matches_key, SchemeSpec};
        use crate::Args;

        fn read_safetensors_header(path: &PathBuf) -> BTreeMap<String, Vec<u64>> {
            let bytes = fs::read(path)
                .unwrap_or_else(|e| panic!("failed to read header {}: {e}", path.display()));
            let json_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
            let parsed: serde_json::Value =
                serde_json::from_slice(&bytes[8..8 + json_len]).expect("valid header JSON");
            let mut out = BTreeMap::new();
            for (k, v) in parsed.as_object().expect("header JSON object") {
                if k == "__metadata__" {
                    continue;
                }
                let shape = v["shape"]
                    .as_array()
                    .expect("shape array")
                    .iter()
                    .map(|d| d.as_u64().expect("u64 dim"))
                    .collect();
                out.insert(k.clone(), shape);
            }
            out
        }

        fn bf16_matrix_bytes(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
            let mut bytes = Vec::with_capacity(rows * cols * 2);
            for i in 0..(rows * cols) {
                let x = ((((i * 31 + seed * 17) % 199) as f32) - 99.0) * 0.015;
                let bits = (x.to_bits() >> 16) as u16;
                bytes.extend_from_slice(&bits.to_le_bytes());
            }
            bytes
        }

        fn f32_matrix_bytes(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
            let mut bytes = Vec::with_capacity(rows * cols * 4);
            for i in 0..(rows * cols) {
                let x = ((((i * 13 + seed * 7) % 101) as f32) - 50.0) * 0.02;
                bytes.extend_from_slice(&x.to_le_bytes());
            }
            bytes
        }

        fn parse_args(tokens: &[&str]) -> Args {
            let argv: Vec<String> = tokens.iter().map(|s| (*s).to_owned()).collect();
            Args::parse(&argv).expect("valid args")
        }

        #[test]
        fn glob_matcher_basic_and_relayvsr_300_linears() {
            assert!(glob_match("*.weight", "blocks.0.attn1.to_q.weight"));
            assert!(!glob_match("*.weight", "blocks.0.attn1.to_q.bias"));
            assert!(glob_match("a?c", "abc"));
            assert!(!glob_match("a?c", "ac"));
            assert!(glob_match("attn[12].to_[qkv].weight", "attn1.to_q.weight"));
            assert!(glob_match("attn[12].to_[qkv].weight", "attn2.to_v.weight"));
            assert!(!glob_match("attn[12].to_[qkv].weight", "attn3.to_q.weight"));
            assert!(!glob_match("attn[12].to_[qkv].weight", "attn1.to_o.weight"));
            assert!(glob_match("block.[0-9].w", "block.7.w"));
            assert!(!glob_match("block.[0-9].w", "block.a.w"));
            assert!(glob_match("block.[!0-9].w", "block.a.w"));
            assert!(!glob_match("block.[!0-9].w", "block.5.w"));
            // Unclosed bracket is treated as a literal '[' without panicking.
            assert!(glob_match("a[b", "a[b"));
            assert!(!glob_match("a[b", "ab"));

            // RelayVSR headers: exact 300 matched tensors out of 834 wan + 200 flash.
            let vectors = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("vectors/relayvsr-headers");
            let wan = read_safetensors_header(&vectors.join("wan.safetensors.header"));
            let flash = read_safetensors_header(&vectors.join("flash.safetensors.header"));
            assert_eq!(wan.len(), 834);
            assert_eq!(flash.len(), 200);

            let patterns = [
                "wan.blocks.*.attn[12].to_[qkv].weight",
                "wan.blocks.*.attn[12].to_out.0.weight",
                "wan.blocks.*.ffn.net.0.proj.weight",
                "wan.blocks.*.ffn.net.2.weight",
            ];

            let mut matched = Vec::new();
            for (comp, header) in [("wan", &wan), ("flash", &flash)] {
                for (key, shape) in header {
                    let full_key = format!("{comp}.{key}");
                    if patterns.iter().any(|p| matches_key(p, &full_key, key)) {
                        assert_eq!(comp, "wan", "must not match flash tensor {full_key}");
                        assert_eq!(shape.len(), 2, "matched tensor {full_key} must be rank-2");
                        assert_eq!(
                            shape[1] % 256,
                            0,
                            "matched tensor {full_key} shape {shape:?} must be 256-aligned"
                        );
                        matched.push(full_key);
                    }
                }
            }
            assert_eq!(
                matched.len(),
                300,
                "expected exact 300 RelayVSR wan block linears out of 834 wan + 200 flash"
            );
        }

        #[test]
        fn quantize_synthetic_checkpoint_roundtrip_and_errors() {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("tokio runtime");

            rt.block_on(async {
                let dir = tempdir().expect("tempdir");
                let config = Config {
                    cache_dir: dir.path().to_path_buf(),
                    ..Config::from_env()
                };
                let client = Client::new(config).expect("client");

                // Write a synthetic multi-component source checkpoint (`local/src-vsr`).
                let q_bytes = bf16_matrix_bytes(16, 256, 1);
                let ffn_bytes = bf16_matrix_bytes(32, 256, 2);
                let bias_bytes = bf16_matrix_bytes(1, 16, 3);
                let unaligned_bytes = bf16_matrix_bytes(16, 100, 4);
                let flash_bytes = f32_matrix_bytes(16, 256, 5);
                let asset_bytes = b"relayvsr-meta-v1";

                {
                    let mut w = open_writer(
                        &client,
                        WriterOptions {
                            model_id: Some("local/src-vsr"),
                            lane: Some("bf16"),
                            ..WriterOptions::default()
                        },
                    )
                    .expect("source writer");
                    {
                        let mut wan = w
                            .component(
                                "wan",
                                ClassRef::new("relayvsr", "0.2.0", "WanVSR"),
                                Default::default(),
                                None,
                            )
                            .expect("wan component");
                        wan.set_arch("cozy.test/1").unwrap();
                        wan.put(
                            "blocks.0.attn1.to_q.weight",
                            Dtype::BF16,
                            &[16, 256],
                            &mut q_bytes.as_slice(),
                        )
                        .expect("put to_q");
                        wan.put(
                            "blocks.0.attn1.to_q.bias",
                            Dtype::BF16,
                            &[16],
                            &mut bias_bytes.as_slice(),
                        )
                        .expect("put bias");
                        wan.put(
                            "blocks.0.ffn.net.0.proj.weight",
                            Dtype::BF16,
                            &[32, 256],
                            &mut ffn_bytes.as_slice(),
                        )
                        .expect("put ffn");
                        wan.put(
                            "unaligned.weight",
                            Dtype::BF16,
                            &[16, 100],
                            &mut unaligned_bytes.as_slice(),
                        )
                        .expect("put unaligned");
                    }
                    {
                        let mut flash = w
                            .component(
                                "flash",
                                ClassRef::new("relayvsr", "0.2.0", "FlashVSR"),
                                Default::default(),
                                None,
                            )
                            .expect("flash component");
                        flash.set_arch("cozy.test/1").unwrap();
                        flash
                            .put(
                                "backbone.blocks.0.attention.query.weight",
                                Dtype::F32,
                                &[16, 256],
                                &mut flash_bytes.as_slice(),
                            )
                            .expect("put flash");
                        flash.asset("meta.txt", asset_bytes).expect("put asset");
                    }
                    w.commit().await.expect("commit source");
                }

                // 1. Round-trip quantize to local/quant-vsr with int8.convrot(256).
                let args = parse_args(&[
                    "quantize",
                    "local/src-vsr",
                    "--scheme",
                    "int8.convrot",
                    "--component",
                    "wan",
                    "--include",
                    "wan.blocks.*.attn[12].to_[qkv].weight",
                    "--include",
                    "wan.blocks.*.ffn.net.0.proj.weight",
                    "--name",
                    "local/quant-vsr",
                    "--max-buffer-mib",
                    "16",
                ]);
                let (doc, human) = run(&client, dir.path(), &args)
                    .await
                    .expect("quantize succeeds")
                    .expect("valid arguments");
                assert_eq!(doc["lane"], "int8");
                assert_eq!(doc["encoded_keys"], 2);
                assert_eq!(doc["reused_keys"], 0);
                assert!(doc["source_bytes_read"].as_u64().unwrap() > 0);
                assert!(doc["new_bytes_written"].as_u64().unwrap() > 0);
                assert!(doc["header"]["sha256"].as_str().unwrap().len() == 64);
                assert!(doc["tree"]["sha256"].as_str().unwrap().len() == 64);
                let worst = doc["worst_relative_frobenius"].as_f64().unwrap();
                assert!(worst.is_finite() && worst < 0.05, "unexpected error {worst}");
                assert!(human.contains("int8.convrot"));

                // Reopen quantized checkpoint and verify integrity, metadata, encodings, and carry-over.
                let qck = client
                    .open(
                        "local/quant-vsr",
                        &Open {
                            lane: Some("int8".into()),
                            gpus: Some(vec![]),
                            ..Open::default()
                        },
                    )
                    .await
                    .expect("reopen quantized checkpoint");
                let report = qck.verify(&Selection::All).expect("verify");
                assert!(report.is_ok(), "verification failed: {report:?}");

                // Provenance metadata check.
                let meta = qck
                    .metadata()
                    .get(Provenance::KEY)
                    .expect("provenance");
                let Value::Map(meta_map) = meta else {
                    panic!("expected a map");
                };
                assert!(meta_map.contains_key("source"));
                assert!(meta_map.contains_key("plan"));
                assert_eq!(
                    meta_map.get("fingerprint").and_then(Value::as_str),
                    Some(quantization_implementation().as_str())
                );

                // Encoded tensors in `wan` use int8.convrot(256); untouched tensors carry over plain.
                let wan_comp = qck.component("wan").expect("wan component");
                let t_q = wan_comp
                    .tensors()
                    .iter()
                    .find(|t| t.key == "blocks.0.attn1.to_q.weight")
                    .expect("to_q");
                assert!(matches!(
                    &t_q.body,
                    Body::Encoded { encoding, .. } if *encoding == Encoding::int8_convrot(256)
                ));
                let t_ffn = wan_comp
                    .tensors()
                    .iter()
                    .find(|t| t.key == "blocks.0.ffn.net.0.proj.weight")
                    .expect("ffn");
                assert!(matches!(
                    &t_ffn.body,
                    Body::Encoded { encoding, .. } if *encoding == Encoding::int8_convrot(256)
                ));
                let t_bias = wan_comp
                    .tensors()
                    .iter()
                    .find(|t| t.key == "blocks.0.attn1.to_q.bias")
                    .expect("bias");
                assert!(matches!(t_bias.body, Body::Data(_)));
                let t_unaligned = wan_comp
                    .tensors()
                    .iter()
                    .find(|t| t.key == "unaligned.weight")
                    .expect("unaligned");
                assert!(matches!(t_unaligned.body, Body::Data(_)));

                // Untouched `flash` component and asset carried over verbatim.
                let flash_comp = qck.component("flash").expect("flash component");
                let t_flash = flash_comp
                    .tensors()
                    .iter()
                    .find(|t| t.key == "backbone.blocks.0.attention.query.weight")
                    .expect("flash weight");
                assert!(matches!(t_flash.body, Body::Data(_)));
                assert_eq!(t_flash.dtype, Dtype::F32);
                let carried_asset = flash_comp.asset("meta.txt").expect("carried asset");
                assert_eq!(carried_asset.as_slice(), asset_bytes);

                // 2. Round-trip to standalone --dest <path.cozytensors> using default selection (no --include).
                let dest_file = dir.path().join("quantized.cozytensors");
                let dest_str = dest_file.to_string_lossy().into_owned();
                let dest_args = parse_args(&[
                    "quantize",
                    "local/src-vsr",
                    "--component",
                    "wan",
                    "--dest",
                    &dest_str,
                ]);
                let (dest_doc, _) = run(&client, dir.path(), &dest_args)
                    .await
                    .expect("dest quantize succeeds")
                    .expect("valid dest args");
                assert_eq!(dest_doc["encoded_keys"], 2);
                assert!(dest_file.exists());
                let reopened = client
                    .open(&dest_str, &Open::default())
                    .await
                    .expect("reopen dest file");
                assert!(reopened.verify(&Selection::All).expect("verify dest").is_ok());

                // 3. Explicit error when --include matches a misaligned tensor (cols=100 % 256 != 0).
                let bad_align_args = parse_args(&[
                    "quantize",
                    "local/src-vsr",
                    "--include",
                    "wan.unaligned.weight",
                    "--name",
                    "local/should-fail",
                ]);
                let err = run(&client, dir.path(), &bad_align_args)
                    .await
                    .expect_err("misaligned matched tensor must error");
                assert!(
                    err.detail.contains("not divisible by block=256"),
                    "unexpected error detail: {}",
                    err.detail
                );

                // 4. Explicit error when selection is empty.
                let empty_args = parse_args(&[
                    "quantize",
                    "local/src-vsr",
                    "--include",
                    "wan.does_not_exist.*",
                    "--name",
                    "local/should-fail",
                ]);
                assert!(run(&client, dir.path(), &empty_args).await.is_err());

                // 5. Explicit error when multiple outputs are provided.
                let two_out_args = parse_args(&[
                    "quantize",
                    "local/src-vsr",
                    "--name",
                    "local/a",
                    "--dest",
                    &dest_str,
                ]);
                assert!(run(&client, dir.path(), &two_out_args).await.is_err());
            });
        }

        #[test]
        fn scheme_spec_parses_all_ggml_schemes() {
            for (name, block, default_lane) in [
                ("ggml.q8_0", 32u64, "q8_0"),
                ("ggml.q4_k", 256, "q4_k"),
                ("ggml.q5_k", 256, "q5_k"),
                ("ggml.q6_k", 256, "q6_k"),
            ] {
                let spec = SchemeSpec::parse(name).expect("parse ggml scheme");
                assert_eq!(spec.name, name);
                assert_eq!(spec.block, block);
                assert_eq!(spec.default_lane, default_lane);
                assert_eq!(spec.strategy, tensorfs_tools::format::encode::GGML_REF_STRATEGY);
                assert_eq!(spec.encoding.scheme, name);
                assert!(!spec.default_excludes.is_empty());
            }
            let err = SchemeSpec::parse("ggml.unknown").expect_err("unknown scheme must fail");
            assert!(err.detail.contains("ggml.q8_0"));
        }

        #[test]
        fn ggml_quantize_default_excludes_keep_vision_and_moe_gates_plain() {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("tokio runtime");

            rt.block_on(async {
                let dir = tempdir().expect("tempdir");
                let config = Config {
                    cache_dir: dir.path().to_path_buf(),
                    ..Config::from_env()
                };
                let client = Client::new(config).expect("client");

                let mat = bf16_matrix_bytes(16, 256, 11);
                let row1 = bf16_matrix_bytes(1, 256, 13);

                let plain_kept_keys = [
                    "model.visual.blocks.0.attn.qkv.weight",
                    "vision_tower.encoder.layers.0.fc1.weight",
                    "vision_model.encoder.layers.0.fc1.weight",
                    "multi_modal_projector.linear_1.weight",
                    "model.mm_projector.0.weight",
                    "model.embed_vision.embedding_projection.weight",
                    "model.embed_audio.embedding_projection.weight",
                    "model.language_model.layers.0.mlp.gate.weight",
                    "model.language_model.layers.0.block_sparse_moe.gate.weight",
                ];

                {
                    let mut w = open_writer(
                        &client,
                        WriterOptions {
                            model_id: Some("local/src-vlm-moe"),
                            lane: Some("bf16"),
                            ..WriterOptions::default()
                        },
                    )
                    .expect("source writer");
                    {
                        let mut comp = w
                            .component(
                                "model",
                                ClassRef::new("transformers", "4.50.0", "Qwen3VLMoeForConditionalGeneration"),
                                Default::default(),
                                None,
                            )
                            .expect("model component");
                        comp.set_arch("cozy.test/1").unwrap();
                        comp.put(
                            "model.language_model.layers.0.self_attn.q_proj.weight",
                            Dtype::BF16,
                            &[16, 256],
                            &mut mat.as_slice(),
                        )
                        .expect("put q_proj");
                        comp.put(
                            "model.language_model.layers.0.linear_attn.out_proj.weight",
                            Dtype::BF16,
                            &[16, 256],
                            &mut mat.as_slice(),
                        )
                        .expect("put out_proj");
                        comp.put(
                            "model.language_model.layers.0.mlp.gate_proj.weight",
                            Dtype::BF16,
                            &[16, 256],
                            &mut mat.as_slice(),
                        )
                        .expect("put gate_proj");
                        comp.put(
                            "model.language_model.layers.0.mlp.shared_expert_gate.weight",
                            Dtype::BF16,
                            &[1, 256],
                            &mut row1.as_slice(),
                        )
                        .expect("put shared_expert_gate");
                        for key in plain_kept_keys {
                            comp.put(key, Dtype::BF16, &[16, 256], &mut mat.as_slice())
                                .expect("put excluded tensor");
                        }
                    }
                    w.commit().await.expect("commit source");
                }

                // 1. ggml.q8_0 quantizes q_proj, linear_attn.out_proj, and dense mlp.gate_proj,
                //    while leaving all vision towers/projectors and MoE router gates plain BF16.
                let q8_args = parse_args(&[
                    "quantize",
                    "local/src-vlm-moe",
                    "--scheme",
                    "ggml.q8_0",
                    "--name",
                    "local/out-q8",
                    "--max-buffer-mib",
                    "16",
                ]);
                let (q8_doc, _) = run(&client, dir.path(), &q8_args)
                    .await
                    .expect("ggml.q8_0 quantize succeeds")
                    .expect("valid args");
                assert_eq!(q8_doc["lane"], "q8_0");
                assert_eq!(q8_doc["scheme"], "ggml.q8_0");
                assert_eq!(q8_doc["encoded_keys"], 3);

                let q8_ck = client
                    .open(
                        "local/out-q8",
                        &Open {
                            lane: Some("q8_0".into()),
                            gpus: Some(vec![]),
                            ..Open::default()
                        },
                    )
                    .await
                    .expect("reopen q8_0");
                assert!(q8_ck.verify(&Selection::All).expect("verify q8_0").is_ok());
                let q8_profile = tensorfs::precision::Profile::of(q8_ck.header());
                assert_eq!(q8_profile.family, "q8_0");
                assert_eq!(q8_profile.bits, 8);

                let q8_comp = q8_ck.component("model").expect("model component");
                for quantized_key in [
                    "model.language_model.layers.0.self_attn.q_proj.weight",
                    "model.language_model.layers.0.linear_attn.out_proj.weight",
                    "model.language_model.layers.0.mlp.gate_proj.weight",
                ] {
                    let t = q8_comp
                        .tensors()
                        .iter()
                        .find(|t| t.key == quantized_key)
                        .expect("quantized tensor");
                    assert!(
                        matches!(&t.body, Body::Encoded { encoding, .. } if encoding.scheme == "ggml.q8_0"),
                        "expected {quantized_key} to be ggml.q8_0"
                    );
                }
                for kept_key in plain_kept_keys
                    .iter()
                    .copied()
                    .chain(std::iter::once(
                        "model.language_model.layers.0.mlp.shared_expert_gate.weight",
                    ))
                {
                    let t = q8_comp
                        .tensors()
                        .iter()
                        .find(|t| t.key == kept_key)
                        .expect("excluded tensor");
                    assert!(
                        matches!(t.body, Body::Data(_)),
                        "expected {kept_key} to stay plain BF16"
                    );
                }

                // 2. ggml.q4_k (block 256) additionally keeps linear_attn.out_proj plain so
                //    Qwen3.5 V-head column reordering (head_dim=128) is never broken.
                let q4_args = parse_args(&[
                    "quantize",
                    "local/src-vlm-moe",
                    "--scheme",
                    "ggml.q4_k",
                    "--name",
                    "local/out-q4",
                    "--max-buffer-mib",
                    "16",
                ]);
                let (q4_doc, _) = run(&client, dir.path(), &q4_args)
                    .await
                    .expect("ggml.q4_k quantize succeeds")
                    .expect("valid args");
                assert_eq!(q4_doc["lane"], "q4_k");
                assert_eq!(q4_doc["scheme"], "ggml.q4_k");
                assert_eq!(q4_doc["encoded_keys"], 2);

                let q4_ck = client
                    .open(
                        "local/out-q4",
                        &Open {
                            lane: Some("q4_k".into()),
                            gpus: Some(vec![]),
                            ..Open::default()
                        },
                    )
                    .await
                    .expect("reopen q4_k");
                assert!(q4_ck.verify(&Selection::All).expect("verify q4_k").is_ok());
                let q4_profile = tensorfs::precision::Profile::of(q4_ck.header());
                assert_eq!(q4_profile.family, "q4_k");
                assert_eq!(q4_profile.bits, 4);

                let q4_comp = q4_ck.component("model").expect("model component");
                let out_proj = q4_comp
                    .tensors()
                    .iter()
                    .find(|t| t.key == "model.language_model.layers.0.linear_attn.out_proj.weight")
                    .expect("out_proj");
                assert!(
                    matches!(out_proj.body, Body::Data(_)),
                    "ggml.q4_k must keep linear_attn.out_proj plain by default"
                );
            });
        }
    }
}

pub(crate) async fn run(client: &Client, root: &Path, args: &Args) -> Done {
    enabled::run(client, root, args).await
}
