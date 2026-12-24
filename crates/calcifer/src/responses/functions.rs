//! The functions a request lets the model call, and its calls to them. Cozy runs none: a call is the app's to run, and what it returned
//! comes back in the next request.
use serde_json::{Value, json};

use super::invalid;
use crate::api::Refusal;

/// What a request lets the model call.
#[derive(Default)]
pub(super) struct Offered {
    /// The field `tools` of a function that calls some, as `qwen3.5/write`. None: there is nothing to call.
    pub(super) tools: Option<Value>,
    /// Those of the request's `tools` the model is given, as its response says them.
    pub(super) given: Vec<Value>,
}

/// OpenAI's own servers search the web, and an agent asks for that with every request (Codex CLI does), so it's left out, not refused.
fn searches_web(kind: &str) -> bool {
    kind.starts_with("web_search")
}

fn plain(name: &str) -> bool {
    !name.is_empty() && name.bytes().all(|byte| byte.is_ascii_alphanumeric() || b"_-".contains(&byte))
}

/// `name` as the model reads it. No name has a dot, so [`split`] finds its namespace again.
pub(super) fn joined(namespace: Option<&str>, name: &str) -> String {
    match namespace.filter(|namespace| !namespace.is_empty()) {
        Some(namespace) => format!("{namespace}.{name}"),
        None => name.to_owned(),
    }
}

pub(super) fn split(name: &str) -> (Option<&str>, &str) {
    name.split_once('.').map_or((None, name), |(namespace, name)| (Some(namespace), name))
}

fn unsupported(message: String) -> Refusal {
    invalid("unsupported_parameter", message)
}

fn function(tool: &Value, namespace: Option<&Value>) -> Result<Value, Refusal> {
    let words = |value: &Value| value.as_str().unwrap_or_default().trim().to_owned();
    let (within, about) = namespace.map_or((None, String::new()), |namespace| (Some(namespace["name"].as_str().unwrap_or_default()), words(&namespace["description"])));
    let name = tool["name"].as_str().unwrap_or_default();
    if let Some(name) = [Some(name), within].into_iter().flatten().find(|name| !plain(name)) {
        return Err(invalid("invalid_tool", format!("A function's name is letters, digits, `_` and `-`, not {name:?}.")));
    }
    let said = [about, words(&tool["description"])].into_iter().filter(|said| !said.is_empty()).collect::<Vec<_>>();
    Ok(json!({"name": joined(within, name), "description": said.join("\n\n"), "parameters": tool["parameters"], "strict": tool["strict"]}))
}

/// `tools`, `tool_choice` and `parallel_tool_calls`, as a model's function takes them.
pub(super) fn offered(tools: &[Value], choice: Option<&Value>, parallel: Option<bool>) -> Result<Offered, Refusal> {
    let (mut functions, mut given) = (vec![], vec![]);
    for tool in tools {
        match tool["type"].as_str().unwrap_or_default() {
            "function" => functions.push(function(tool, None)?),
            "namespace" => {
                for inner in tool["tools"].as_array().into_iter().flatten() {
                    if inner["type"] != "function" {
                        return Err(unsupported(format!("Cozy's models call functions, not `{}` tools: leave it out of `tools`.", inner["type"].as_str().unwrap_or_default())));
                    }
                    functions.push(function(inner, Some(tool))?);
                }
            }
            kind if searches_web(kind) => continue,
            kind => return Err(unsupported(format!("Cozy's models call functions, not `{kind}` tools: leave it out of `tools`."))),
        }
        given.push(tool.clone());
    }
    let has = |name: &str| functions.iter().any(|function| function["name"] == name);
    let named = |tool: &Value| {
        let name = joined(tool["namespace"].as_str(), tool["name"].as_str().unwrap_or_default());
        has(&name).then(|| name.clone()).ok_or_else(|| unsupported(format!("`tool_choice` names the function `{name}`, which isn't in `tools`.")))
    };
    let nothing = || unsupported("`tool_choice` asks for a call, but `tools` has no function to call.".into());
    let mut parallel = parallel.unwrap_or(true);
    let (choice, allowed) = match choice {
        None | Some(Value::Null) => ("auto", vec![]),
        Some(Value::String(choice)) if matches!(choice.as_str(), "auto" | "none" | "required") => (choice.as_str(), vec![]),
        Some(choice) => match (choice["type"].as_str().unwrap_or_default(), choice["mode"].as_str()) {
            ("function", _) => {
                parallel = false;
                ("required", vec![named(choice)?])
            }
            ("allowed_tools", Some(mode @ ("auto" | "required"))) => {
                let tools = choice["tools"].as_array().into_iter().flatten();
                let allowed = tools.filter(|tool| !searches_web(tool["type"].as_str().unwrap_or_default())).map(named).collect::<Result<Vec<_>, _>>()?;
                match (allowed.is_empty(), mode) {
                    (true, "required") => return Err(nothing()),
                    (true, _) => ("none", allowed),
                    (false, mode) => (mode, allowed),
                }
            }
            _ => return Err(unsupported(format!("`tool_choice` can be `auto`, `none`, `required`, a function or `allowed_tools` of them, not {choice}."))),
        },
    };
    if choice == "required" && functions.is_empty() {
        return Err(nothing());
    }
    let tools = (!functions.is_empty()).then(|| json!({"functions": functions, "choice": choice, "allowed": allowed, "parallel": parallel}));
    Ok(Offered { tools, given })
}
