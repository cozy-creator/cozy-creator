"""Throwaway (cl-1543): a .wasm function with a `prompt` or `messages` answers as a small model does: it reads 4,096 words, refuses more, says how long its conversation is, and knows only what it was sent. With a GPU memory limit in its computer's config it reads 16,384, and its card has room for 10,240, which it finds out past 4,096. It keeps what it's told after "Remember: ", and the sentences with one of MARKS. Everything past the package's own code is as it ships."""
p = "crates/engine/src/wasm_exec.rs"; s = open(p).read()
def sub(a, b):
    global s; assert s.count(a) == 1, (a, s.count(a)); s = s.replace(a, b)
sub("    let shared_for_timeout = Arc::clone(&shared);\n    let ctx = PackageInvokeContext {\n", "    let asked_json = request_json.clone();\n    let shared_for_timeout = Arc::clone(&shared);\n    let ctx = PackageInvokeContext {\n")
sub("    let exec_res = package.invoke(ctx, sink, backend);\n", '''    let exec_res = package.invoke(ctx, sink, backend);
        let small_card = std::env::var("HOME").ok().and_then(|home| std::fs::read_to_string(format!("{home}/.cozy/config.toml")).ok()).is_some_and(|config| config.contains("gpu_memory_limit"));
        // A chat that no summary comes for outgrows its card, and later its model.
        let unsummed = asked_json.contains("NOSUMMARY");
        let (own, card) = if unsummed { (6_144, 2_048) } else if small_card { (16_384, 10_240) } else { (4_096, 4_096) };
        let fits = |read: usize| if read > if unsummed { 1_000 } else { 4_096 } { card } else { own };
        let mut refused = false;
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
            refused = read >= own || asked.contains("FAIL NOW");
            let all = given.join("\\n");
            let mut kept: Vec<&str> = vec![];
            for part in all.split("Remember: ").skip(1).chain(asked.split("Remember: ").skip(1)) {
                let fact = part.split(['.', '\\n']).next().unwrap_or_default().trim();
                if !kept.contains(&fact) { kept.push(fact); }
            }
            for part in all.split("[End of your summary").flat_map(|part| part.split(['.', '?', '\\n'])) {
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
                ("On this page the crew takes in sail before dusk, the mate writes down the depth, and the cook complains about the biscuits again. ".repeat(7).trim_end().to_owned(), if asked.contains("TAKE YOUR TIME") { 60 } else { 1 })
            };
            if asked.contains("THINK FIRST") {
                for _ in 0..80 { if !shared.cancel_signal.is_cancelled() { std::thread::sleep(Duration::from_millis(100)); } }
            }
            if !refused {
                for (i, word) in answer.split_inclusive(' ').enumerate() {
                    if shared.cancel_signal.is_cancelled() { break; }
                    engine.observe_text(id, &executor_api::TextFrame { output: "text".into(), delta: word.into(), part_kind: "text".into(), sequence: i as u64 + 1, byte_offset: said.len() as u64, ..Default::default() });
                    said.push_str(word);
                    std::thread::sleep(Duration::from_millis(ms));
                }
                LAST_WORD
                read += count(&said);
            }
        }
    let exec_res = if shared.cancel_signal.is_cancelled() { Err(WasmError::Cancelled) } else { exec_res };
''')
sub('''    match exec_res {
        Ok(res) => {
''', '''    match exec_res {
        Ok(_) if refused => {
            let message = format!("the conversation is {read} tokens and this model reads at most {own}");
            engine.finish(id, Outcome::Failed(Failure::executor("failed", "request", "context_length_exceeded", &message)))?;
            Ok(())
        }
        Ok(res) => {
''')
sub('''                Err(_) => json!({ "text": res.response_json }),
            };
''', '''                Err(_) => json!({ "text": res.response_json }),
            };
            let value = if read == 0 { value } else {
                let mut told = json!({ "text": said, "finish_reason": "stop", "context": { "tokens": read, "fits": fits(read), "target": fits(read) }, "usage": { "prompt_tokens": read - said.split_whitespace().count(), "completion_tokens": said.split_whitespace().count(), "cached_tokens": 0, "drafted_tokens": 0 } });
                if said.starts_with("No room for more") { told["finish_reason"] = json!("capacity"); told["capacity_resource"] = json!("kv_cache"); }
                told
            };
''')
s = s.replace("LAST_WORD", 'engine.observe_text(id, &executor_api::TextFrame { output: "text".into(), ended: true, ..Default::default() });' if "ended: bool" in open("crates/executor-api/src/lib.rs").read() else "")
open(p, "w").write(s)
