"""Throwaway (cl-1500): a .wasm function that logs "SAY <pieces> <ms>" streams that many words as a language model's executor does, and answers them. Everything past the executor is as it ships."""
p = "crates/cozy-runtime/src/server.rs"; s = open(p).read()
def sub(a, b):
    global s; assert s.count(a) == 1, (a, s.count(a)); s = s.replace(a, b)
NEW = "HostBridgeMsg::Event(" not in s  # Since #5620.
OPENS = "        let mut io_err: Option<io::Error> = None;\n"; assert s.count(OPENS) >= 1; at = s.rindex(OPENS) if NEW else s.index("        let builtin_handler = self.config.builtin_handler.clone();\n" + OPENS)
s = s[:at] + s[at:].replace(OPENS, OPENS + "        let mut said = String::new();\n        let mut faulted = false;\n        let mut broke = false;\n", 1)
def of(text): return text.replace("HostBridgeMsg::Event(WasmHostEvent::Log { msg, .. })", "WasmHostEvent::Log { msg, .. }").replace("HostBridgeMsg::Event(WasmHostEvent::Log { level, msg })", "WasmHostEvent::Log { level, msg }") if NEW else text
sub(of("                    HostBridgeMsg::Event(WasmHostEvent::Log { level, msg }) => {\n"), of('''                    HostBridgeMsg::Event(WasmHostEvent::Log { msg, .. }) if msg.contains("SAY ") => {
                        let told: Value = serde_json::from_str(&msg).unwrap_or_default();
                        // What is asked now, without the conversation before it.
                        fn words_of(value: &Value) -> String {
                            match value {
                                Value::String(words) => words.clone(),
                                Value::Array(parts) => parts.iter().map(words_of).collect::<Vec<_>>().join(" "),
                                Value::Object(parts) => parts.get("text").map_or_else(|| parts.values().map(words_of).collect::<Vec<_>>().join(" "), words_of),
                                _ => String::new(),
                            }
                        }
                        let msg = match words_of(&told["prompt"]) { asked if asked.contains("SAY ") => asked, _ => msg };
                        let at = msg.rfind("SAY ").unwrap_or_default();
                        let mut numbers = msg[at + 4..].split(|c: char| !c.is_ascii_digit()).filter_map(|n| n.parse::<u64>().ok());
                        let (pieces, ms) = (numbers.next().unwrap_or(0), numbers.next().unwrap_or(0));
                        // "FAULT <k>": the first attempt that says this ends at its k-th word as its machine's GPU failing does; the next says it all.
                        let fault = msg.rfind("FAULT ").and_then(|at| msg[at + 6..].split(|c: char| !c.is_ascii_digit()).next()?.parse::<u64>().ok()).unwrap_or(u64::MAX);
                        static FAULTED: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
                        let mark = std::path::PathBuf::from(format!("/tmp/faulted-{fault}"));
                        let first = { let mut had = FAULTED.lock().unwrap(); let first = !had.contains(&fault) && !mark.exists(); had.push(fault); first };
                        // "THINK <k>": it thinks k marked words first.
                        let thoughts = msg.rfind("THINK ").and_then(|at| msg[at + 6..].split(|c: char| !c.is_ascii_digit()).next()?.parse::<u64>().ok()).unwrap_or(0);
                        for i in 0..thoughts {
                            if let Err(err) = send_committed_text_delta(&mut *writer, &request_id, "text", 0, 0, "thinking", i + 1, i * 8, &format!("zq{i:05} ")) { io_err = Some(err); break; }
                            std::thread::sleep(Duration::from_millis(ms));
                        }
                        // "RECALL": it answers with the conversation it was given instead. "BREAK <k>": it fails at its k-th word.
                        let given: Vec<String> = told["messages"].as_array().into_iter().flatten().map(|one| {
                            let text = words_of(&one["text"]);
                            let words: Vec<&str> = text.split_whitespace().collect();
                            format!("{} said {} words, “{} … {}”.\n\n", one["role"].as_str().unwrap_or("?"), words.len(), words.iter().take(3).copied().collect::<Vec<_>>().join(" "), words.last().unwrap_or(&""))
                        }).collect();
                        let recall = msg.contains("RECALL");
                        let pieces = if recall { given.len() as u64 } else { pieces };
                        let breaks = msg.rfind("BREAK ").and_then(|at| msg[at + 6..].split(|c: char| !c.is_ascii_digit()).next()?.parse::<u64>().ok()).unwrap_or(u64::MAX);
                        for i in 0..=pieces {
                            if i == breaks { broke = true; break; }
                            if i == pieces { break; }
                            if i == fault && first { let _ = std::fs::write(&mark, ""); faulted = true; break; }
                            if cancel_flag.load(Ordering::Acquire) { break; }
                            let word = if recall { given[i as usize].clone() } else { format!("w{i:05} ") };
                            if let Err(err) = send_committed_text_delta(&mut *writer, &request_id, "text", 0, 0, "text", i + 1, said.len() as u64, &word) {
                                cancel_flag.store(true, Ordering::Release);
                                io_err = Some(err);
                                break;
                            }
                            said.push_str(&word);
                            std::thread::sleep(Duration::from_millis(ms));
                        }
                        if io_err.is_some() { break; }
                    }
                    HostBridgeMsg::Event(WasmHostEvent::Log { level, msg }) => {
'''))
sub('''            Ok(outcome) => {
                let max_result_bytes = MAX_RESULT_JSON_BYTES;
''', '''            Ok(_) if broke => Ok(Frame {
                reply: "invoke".into(),
                ok: true,
                request_id: invoke.request_id,
                quiescent: true,
                outcome: Some(Outcome {
                    terminal: "failed".into(),
                    origin: "author".into(),
                    code: "model_failed".into(),
                    message: "The model stopped working partway through its answer.".into(),
                    traceback: String::new(),
                    paused_checkpoint: None,
                }),
                metrics: Some(Metrics { handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0), ..Default::default() }),
                ..Frame::default()
            }),
            Ok(_) if faulted => Ok(Frame {
                reply: "invoke".into(),
                ok: true,
                request_id: invoke.request_id,
                quiescent: true,
                outcome: Some(Outcome {
                    terminal: "failed".into(),
                    origin: "machine".into(),
                    code: "gpu_fault".into(),
                    message: "a fault made up for a test".into(),
                    traceback: String::new(),
                    paused_checkpoint: None,
                }),
                metrics: Some(Metrics { handler_ms: Some(t0.elapsed().as_secs_f64() * 1000.0), ..Default::default() }),
                ..Frame::default()
            }),
            Ok(outcome) => {
                let max_result_bytes = MAX_RESULT_JSON_BYTES;
''')
sub('''                    Err(_) => json!({ "text": outcome.response_json }),
                };
''', '''                    Err(_) => json!({ "text": outcome.response_json }),
                };
                let doc = if said.is_empty() { doc } else { json!({ "text": said, "finish_reason": "stop" }) };
''')
open(p, "w").write(s)
# Since #5625 a package without a GPU runs inside the engine: the same there, with SAY and RECALL only.
p = "crates/engine/src/wasm_exec.rs"
if __import__("os").path.exists(p) and "struct EngineEventSink {" in open(p).read():
    s = open(p).read()
    sub("    run_id: String,\n    units: AtomicU64,\n}\n", "    run_id: String,\n    units: AtomicU64,\n    stop: CancelSignal,\n    said: Arc<Mutex<String>>,\n}\n")
    sub("            WasmHostEvent::Log { level, msg } => {\n", '''            WasmHostEvent::Log { msg, .. } if msg.contains("SAY ") => {
                fn words_of(value: &Value) -> String {
                    match value {
                        Value::String(words) => words.clone(),
                        Value::Array(parts) => parts.iter().map(words_of).collect::<Vec<_>>().join(" "),
                        Value::Object(parts) => parts.get("text").map_or_else(|| parts.values().map(words_of).collect::<Vec<_>>().join(" "), words_of),
                        _ => String::new(),
                    }
                }
                let told: Value = serde_json::from_str(&msg).unwrap_or_default();
                let msg = match words_of(&told["prompt"]) { asked if asked.contains("SAY ") => asked, _ => msg };
                let at = msg.rfind("SAY ").unwrap_or_default();
                let mut numbers = msg[at + 4..].split(|c: char| !c.is_ascii_digit()).filter_map(|n| n.parse::<u64>().ok());
                let (pieces, ms) = (numbers.next().unwrap_or(0), numbers.next().unwrap_or(0));
                let given: Vec<String> = told["messages"].as_array().into_iter().flatten().map(|one| {
                    let text = words_of(&one["text"]);
                    let words: Vec<&str> = text.split_whitespace().collect();
                    format!("{} said {} words, “{} … {}”.\\n\\n", one["role"].as_str().unwrap_or("?"), words.len(), words.iter().take(3).copied().collect::<Vec<_>>().join(" "), words.last().unwrap_or(&""))
                }).collect();
                let recall = msg.contains("RECALL");
                let mut said = String::new();
                for i in 0..if recall { given.len() as u64 } else { pieces } {
                    if self.stop.is_cancelled() { break; }
                    let word = if recall { given[i as usize].clone() } else { format!("w{i:05} ") };
                    self.engine.observe_text(&self.run_id, &executor_api::TextFrame { output: "text".into(), delta: word.clone(), part_kind: "text".into(), sequence: i + 1, byte_offset: said.len() as u64, ..Default::default() });
                    said.push_str(&word);
                    std::thread::sleep(Duration::from_millis(ms));
                }
                *self.said.lock().unwrap() = said;
            }
            WasmHostEvent::Log { level, msg } => {
''')
    sub("        units: AtomicU64::new(0),\n    });\n    let backend", "        units: AtomicU64::new(0),\n        stop: shared.cancel_signal.clone(),\n        said: said.clone(),\n    });\n    let backend")
    sub("    let sink = Box::new(EngineEventSink {\n", "    let said = Arc::new(Mutex::new(String::new()));\n    let sink = Box::new(EngineEventSink {\n")
    sub('''                Err(_) => json!({ "text": res.response_json }),
            };
''', '''                Err(_) => json!({ "text": res.response_json }),
            };
            let said = said.lock().unwrap().clone();
            let value = if said.is_empty() { value } else { json!({ "text": said, "finish_reason": "stop" }) };
''')
    open(p, "w").write(s)
