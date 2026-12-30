//! What a built-in package says of a request before anything is downloaded, asked through the engine as `cozy` connects the two (cr-760).

use serde_json::json;

fn connected() {
    api::builtins::asked_through(gpu_worker::refuses);
}

#[test]
fn a_request_that_runs_today_is_not_refused_for_how_it_is_written() {
    connected();
    for package in ["ltx-2.5", "minimax-h3"] {
        let refused = |request| cozy_runtime::request_refused(package, "generate", "", &request, &[]);
        assert_eq!(refused(json!({"prompt": "A heron by a pond.", "duration_s": 12, "duration": 6})), None, "{package}: a name and its alias");
        assert_eq!(refused(json!({"Prompt": "A heron by a pond."})), None, "{package}: a capital");
        assert_eq!(refused(json!({"prompt": "A heron by a pond.", "nonsense": 1})), None, "{package}: Cozy refuses a field that there isn't, in its own words");
    }
    let long = json!({"Prompt": "A heron by a pond.", "duration": 20, "resolution": "1080p"});
    let why = cozy_runtime::request_refused("ltx-2.5", "generate", "", &long, &[]).expect("20 s at 1080p aren't offered");
    assert_eq!(why, "invalid model input: LTX 2.5 makes videos of up to 12 seconds at 1080p, and of up to 20 at 720p and 540p");
    assert_eq!(cozy_runtime::request_refused("ltx-2.5", "paint", "", &long, &[]), None, "a function that isn't there has its own refusal");
}

/// Tidied up, no built-in refuses what it takes as it's written, nor in other words.
#[test]
fn tidying_up_refuses_nothing_more() {
    connected();
    let requests = [
        json!({"prompt": "A heron by a pond."}), json!({"prompt": "A heron by a pond.", "steps": 500}), json!({"prompt": "A heron by a pond.", "guidance": 99.0}),
        json!({"prompt": "A heron by a pond.", "duration_s": 500.0}), json!({"prompt": "A heron by a pond.", "resolution": "9p"}), json!({"nonsense": 1}), json!({}),
    ];
    let mut same = 0;
    for builtin in api::builtins::all() {
        for function in builtin.spec.entrypoints.iter().map(|function| function.name) {
            for request in &requests {
                let tidied = cozy_runtime::request_refused(builtin.package, function, "", request, &[]);
                assert!(tidied.is_none() || tidied == gpu_worker::refuses(builtin.package, function, "", request), "{}/{function}: {request}: {tidied:?}", builtin.package);
                same += usize::from(tidied.is_some());
            }
        }
    }
    assert!(same > 0, "none was refused at all");
}
