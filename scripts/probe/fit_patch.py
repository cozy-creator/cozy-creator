"""Throwaway (cl-1543): a .wasm function with a `prompt` or `messages` answers as a small model does: it reads 4,096 words, refuses more, says how long its conversation is, and knows only what it was sent. It keeps what it's told after "Remember: ", and the sentences with one of MARKS. Everything past the executor is as it ships."""
p = "crates/cozy-runtime/src/server.rs"; s = open(p).read()
def sub(a, b):
    global s; assert s.count(a) == 1, (a, s.count(a)); s = s.replace(a, b)
sub("        let ctx = PluginInvokeContext {\n            request_id: invoke.request_id.clone(),\n            entrypoint,\n            request_json,",
    "        let asked_json = request_json.clone();\n        let ctx = PluginInvokeContext {\n            request_id: invoke.request_id.clone(),\n            entrypoint,\n            request_json,")
sub("        clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);\n        if let Some(err) = io_err {\n            return Err(err);\n        }\n        if let Err(err) = reacquire_res\n            && !matches!(exec_res, Err(WasmError::Cancelled))", '''        const LIMIT: usize = 4096;
        let told: Value = serde_json::from_str(&asked_json).unwrap_or_default();
        let mut said = String::new();
        let mut read = 0;
        if exec_res.is_ok() && (told.get("prompt").is_some() || told.get("messages").is_some()) {
            fn words_of(value: &Value) -> String {
                match value {
                    Value::String(words) => words.clone(),
                    Value::Array(parts) => parts.iter().map(words_of).collect::<Vec<_>>().join(" "),
                    Value::Object(parts) => parts.get("text").map_or_else(String::new, words_of),
                    _ => String::new(),
                }
            }
            let count = |text: &str| text.split_whitespace().count();
            const MARKS: [&str; 9] = ["cashew", "QX7-4419", "Casa Amarela", "Teresa", "teapot", "spiders", "Duarte", "sailboat", "berth"];
            let mut given: Vec<String> = told["messages"].as_array().into_iter().flatten().map(|one| words_of(&one["text"])).collect();
            let mut asked = words_of(&told["prompt"]);
            if asked.trim().is_empty() { asked = given.pop().unwrap_or_default(); }
            read = count(&asked) + count(&words_of(&told["system"])) + given.iter().map(|text| count(text)).sum::<usize>();
            let all = given.join("\\n");
            let mut kept: Vec<&str> = vec![];
            for part in all.split("Remember: ").skip(1).chain(asked.split("Remember: ").skip(1)) {
                let fact = part.split(['.', '\\n']).next().unwrap_or_default().trim();
                if !kept.contains(&fact) { kept.push(fact); }
            }
            for part in all.split("[End of your summary.]").flat_map(|part| part.split(['.', '?', '\\n'])) {
                let part = part.trim().trim_start_matches("- Remember: ");
                if part.split_whitespace().count() < 40 && MARKS.iter().any(|mark| part.contains(mark)) && !kept.contains(&part) { kept.push(part); }
            }
            let summing = asked.contains("Write a summary of all of it so far");
            let (answer, ms) = if summing && all.contains("NOSUMMARY") {
                (String::new(), 0)
            } else if summing {
                let kept: Vec<String> = kept.iter().map(|fact| format!("- Remember: {fact}.")).collect();
                (format!("The person is planning a week at sea and pastes me pages of an old ship's log, one at a time, to say in a few words what happens in each. They asked me to keep these in mind:\\n\\n{}\\n\\nNothing is decided about the route yet. The last page we spoke of was about the harbour.", kept.join("\\n")), if all.contains("SLOWLY") { 300 } else { 50 })
            } else if asked.contains("NOMEMORY") {
                ("No room for more".to_owned(), 10)
            } else if asked.contains("What did I ask you to remember") {
                (if kept.is_empty() { "You haven't told me anything to remember.".to_owned() } else { format!("You asked me to remember this: {}.", kept.join("; ")) }, 10)
            } else if asked.contains("Answer in one") || asked.contains("Answer with") {
                let least = |word: &str| word.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase();
                let words: Vec<String> = asked.split_whitespace().map(least).filter(|word| word.len() > 3).collect();
                let best = kept.iter().max_by_key(|fact| fact.split_whitespace().map(least).filter(|word| words.contains(word)).count());
                match best.filter(|_| !asked.contains("delete") && !asked.contains("door code")) {
                    Some(fact) => (format!("{fact}."), 5),
                    None => ("No, you haven't told me that.".to_owned(), 5),
                }
            } else {
                ("On this page the crew takes in sail before dusk, the mate writes down the depth, and the cook complains about the biscuits again. ".repeat(7).trim_end().to_owned(), 1)
            };
            if read < LIMIT {
                for (i, word) in answer.split_inclusive(' ').enumerate() {
                    if cancel_flag.load(Ordering::Acquire) { break; }
                    if let Err(err) = send_committed_text_delta(&mut *writer, &request_id, "text", 0, 0, "text", i as u64 + 1, said.len() as u64, word) { io_err = Some(err); break; }
                    said.push_str(word);
                    std::thread::sleep(Duration::from_millis(ms));
                }
                read += count(&said);
            }
        }
        let exec_res = if cancel_flag.load(Ordering::Acquire) { Err(WasmError::Cancelled) } else { exec_res };
        clear_cancel_flag(&self.cancelled_ids, &invoke.request_id);
        if let Some(err) = io_err {
            return Err(err);
        }
        if let Err(err) = reacquire_res
            && !matches!(exec_res, Err(WasmError::Cancelled))''')
sub('''            Ok(outcome) => {
                let max_result_bytes = MAX_RESULT_JSON_BYTES;
''', '''            Ok(_) if read >= LIMIT && said.is_empty() => Ok(Frame {
                reply: "invoke".into(),
                ok: true,
                request_id: invoke.request_id,
                quiescent: true,
                outcome: Some(Outcome {
                    terminal: "failed".into(),
                    origin: "request".into(),
                    code: CONTEXT_LENGTH_EXCEEDED.into(),
                    message: format!("the conversation is {read} tokens and this model reads at most {LIMIT}"),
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
                let full = said.starts_with("No room for more");
                let doc = if read == 0 { doc } else { json!({ "text": said, "finish_reason": if full { "capacity" } else { "stop" }, "capacity_resource": if full { json!("kv_cache") } else { serde_json::Value::Null }, "context": { "tokens": read, "limit": LIMIT } }) };
''')
open(p, "w").write(s)
