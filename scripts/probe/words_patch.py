"""Throwaway (cl-1500): a .wasm function that logs "SAY <pieces> <ms>" streams that many words as a language model's executor does, and answers them. Everything past the executor is as it ships."""
p = "crates/cozy-runtime/src/server.rs"; s = open(p).read()
def sub(a, b):
    global s; assert s.count(a) == 1, (a, s.count(a)); s = s.replace(a, b)
sub("        let builtin_handler = self.config.builtin_handler.clone();\n        let mut io_err: Option<io::Error> = None;\n",
    "        let builtin_handler = self.config.builtin_handler.clone();\n        let mut io_err: Option<io::Error> = None;\n        let mut said = String::new();\n")
sub("                    HostBridgeMsg::Event(WasmHostEvent::Log { level, msg }) => {\n", '''                    HostBridgeMsg::Event(WasmHostEvent::Log { msg, .. }) if msg.contains("SAY ") => {
                        let at = msg.rfind("SAY ").unwrap_or_default();
                        let mut numbers = msg[at + 4..].split(|c: char| !c.is_ascii_digit()).filter_map(|n| n.parse::<u64>().ok());
                        let (pieces, ms) = (numbers.next().unwrap_or(0), numbers.next().unwrap_or(0));
                        for i in 0..pieces {
                            if cancel_flag.load(Ordering::Acquire) { break; }
                            let word = format!("w{i:05} ");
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
''')
sub('''                    Err(_) => json!({ "text": outcome.response_json }),
                };
''', '''                    Err(_) => json!({ "text": outcome.response_json }),
                };
                let doc = if said.is_empty() { doc } else { json!({ "text": said, "finish_reason": "stop" }) };
''')
open(p, "w").write(s)
