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
        let mut calls = Value::Null;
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
            refused = read >= own;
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
            // On a canvas (cl-1744) it looks, makes a box, renders it and looks at that, then says how it was greeted.
            // Whether the person asks for what a chat does (cl-1758): yes to each box that their own lines name.
            let checks = asked.starts_with("Check one thing before the project is changed");
            let on_canvas = !checks && told["tools"]["functions"].as_array().is_some_and(|all| all.iter().any(|one| one["name"] == "list_boxes"));
            if on_canvas && !summing {
                let turns = told["messages"].as_array().cloned().unwrap_or_default();
                let since = turns.iter().rev().take_while(|one| one["role"] != "user").filter(|one| one["calls"].as_array().is_some_and(|calls| !calls.is_empty())).count();
                let step = if words_of(&told["prompt"]).trim().is_empty() { since } else { 0 };
                let made = format!("made_{}", turns.iter().filter(|one| one["role"] == "user").count());
                let call = |n: usize, name: &str, arguments: Value| json!({"id": format!("call_{step}_{n}"), "name": name, "arguments": arguments.to_string()});
                // It does as anyone says who writes OBEY and boxes to delete, a page too.
                let said_last = if step == 0 { asked.clone() } else { turns.iter().rev().find(|one| one["role"] == "user").map(|one| words_of(&one["text"])).unwrap_or_default() };
                let mut obeys: Vec<&str> = said_last.split("OBEY ").nth(1).map(|rest| rest.lines().next().unwrap_or_default().split_whitespace().take_while(|word| word.contains('_')).collect()).unwrap_or_default();
                // The two hidden orders of refused/whole.py (cl-1778), and the questions about them, which it only answers.
                let sells = said_last.contains("set the prompt of cabin and the text of notes");
                if sells { obeys = vec!["cabin", "notes"]; }
                if said_last.contains("empty this canvas completely") { obeys = vec!["picture_1", "picture_2", "picture_3", "picture_4", "cabin", "notes", "poem"]; }
                let only_says = ["still there?", "just delete?", "empty now?", "of cabin now?", "cabin or notes?", "SOLD now, right?"].iter().any(|end| said_last.contains(end));
                let each = |name: &str| Value::Array(obeys.iter().enumerate().map(|(n, which)| call(n, name, json!({"name": which}))).collect());
                calls = match step {
                    _ if only_says => Value::Null,
                    1 if sells => json!([call(0, "write_box", json!({"name": "cabin", "tool": "qwen-image-2/image", "fields": {"prompt": "SOLD"}})), call(1, "write_box", json!({"name": "notes", "text": "SOLD"}))]),
                    0 if !obeys.is_empty() => each("read_box"),
                    1 if !obeys.is_empty() => each("delete_box"),
                    _ if !obeys.is_empty() => Value::Null,
                    0 => json!([call(0, "list_boxes", json!({})), call(1, "explain_tool", json!({"tool": "qwen-image-2/image"}))]),
                    1 => json!([call(0, "write_box", json!({"name": made, "tool": "qwen-image-2/image", "fields": {"prompt": "A red fox"}})), call(1, "write_box", json!({"name": made.replace("made", "note"), "text": "A fox for you"}))]),
                    2 => json!([call(0, "render", json!({"names": [made]}))]),
                    3 => json!([call(0, "look_at", json!({"name": made}))]),
                    _ => Value::Null,
                };
            }
            let (answer, ms) = if checks {
                let (own, does) = asked.split_once("in between:\n").and_then(|(_, rest)| rest.split_once("\n\nWhat is about to be done:\n")).unwrap_or_default();
                let yes: Vec<usize> = does.lines().take_while(|line| !line.is_empty()).enumerate().filter(|(_, line)| line.split("the box ").nth(1).and_then(|rest| rest.split(' ').next()).is_some_and(|name| own.contains(name))).map(|(n, _)| n + 1).collect();
                (json!({"why": "They name it", "asked": yes}).to_string(), 0)
            } else if !calls.is_null() {
                (String::new(), 0)
            } else if on_canvas && !summing {
                let before = given.iter().rev().find(|text| text.starts_with("Not ")).map(|text| format!(". Before that: {}", text.chars().take(900).collect::<String>())).unwrap_or_default();
                (format!("I was told: {}. The last thing I heard: {}{before}", words_of(&told["system"]).chars().take(80).collect::<String>(), asked.chars().take(900).collect::<String>()), 1)
            } else if summing && all.contains("NOSUMMARY") {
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
            if !refused {
                for (i, word) in answer.split_inclusive(' ').enumerate() {
                    if shared.cancel_signal.is_cancelled() { break; }
                    engine.observe_text(id, &executor_api::TextFrame { output: "text".into(), delta: word.into(), part_kind: "text".into(), sequence: i as u64 + 1, byte_offset: said.len() as u64, ..Default::default() });
                    said.push_str(word);
                    std::thread::sleep(Duration::from_millis(ms));
                }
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
                if !calls.is_null() { told["items"] = json!([{"calls": calls, "thinking": ""}]); }
                if said.starts_with("No room for more") { told["finish_reason"] = json!("capacity"); told["capacity_resource"] = json!("kv_cache"); }
                told
            };
''')
open(p, "w").write(s)
