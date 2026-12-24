//! Functions an app offers a model, and the model's calls to them (`cl-1480`).
//!
//! Each published template writes functions, calls and what they returned its own way: [`CallForm`]. The rest is
//! shared: [`Reading`] holds a call to its function while it's written, and [`CallReader`] reads the calls out of an
//! answer that comes in pieces. Nothing here runs a function.

use std::borrow::Cow;
use std::{fmt, io};
use std::sync::{Arc, LazyLock};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, value::RawValue};

use super::json_schema::{self, JsonSchema, Refused, Strings};
use super::llm::{Part, PromptBuilder};
use super::net::{AuthorError, AuthorResult};

pub(crate) const CALL: &str = "<tool_call>";
pub(crate) const CALL_END: &str = "</tool_call>";
const RESULT: &str = "<tool_response>";
const RESULT_END: &str = "</tool_response>";
const VALUE_END: &str = "\n</parameter>";

/// A function an app offers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Function {
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// The JSON schema of its arguments, an object. Null: it takes none.
    #[serde(default)]
    pub parameters: Value,
    /// Whether a call's arguments must fit `parameters`. None: they do when `parameters` is a schema that can be held.
    #[serde(default)]
    pub strict: Option<bool>,
}

/// Whether the model may, must or must not call a function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    #[default]
    Auto,
    None,
    Required,
}

/// What an app lets a model call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tools {
    pub functions: Vec<Function>,
    #[serde(default)]
    pub choice: ToolChoice,
    /// The only ones of `functions` it may call now; the model still reads of all of them. Empty: any.
    #[serde(default)]
    pub allowed: Vec<String>,
    /// Whether it may make several calls at once.
    #[serde(default = "yes")]
    pub parallel: bool,
}

fn yes() -> bool {
    true
}

/// How a checkpoint's own template writes functions, calls and results.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum CallForm {
    /// Qwen3: a call is `{"name": …, "arguments": {…}}`.
    Json,
    /// Qwen3.5 to Qwen3.8: `<function=…>` around a `<parameter=…>` each. Qwen3.5 writes `true` as Python does.
    Xml { python: bool },
    /// Qwen4: the same call, right after the words before it, and each result a turn of role `tool`.
    Qwen4,
}

const JSON_ABOUT: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
const JSON_HOW: &str = "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";
const XML_ABOUT: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
const XML_HOW: &str = "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";
const QWEN4_HOW: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
const QWEN4_EXAMPLE: &str = "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";

impl CallForm {
    /// The form `template` writes. None: it writes no functions.
    pub(crate) fn of(template: &str) -> Option<Self> {
        let has = |needle: &str| template.contains(needle);
        if has("<function={function-name}>") {
            Some(Self::Qwen4)
        } else if has("<function=example_function_name>") {
            Some(Self::Xml { python: has("args_value is mapping or (args_value is sequence") })
        } else if has(r#"{\"name\": <function-name>"#) || has(r#"{"name": <function-name>"#) {
            Some(Self::Json)
        } else {
            None
        }
    }

    /// Whether the functions stand before what the app says in the system turn.
    pub(crate) fn before_system(self) -> bool {
        matches!(self, Self::Xml { .. })
    }

    /// Writes `functions`, and how to call them.
    pub(crate) fn write_functions(self, functions: &[Function], out: &mut PromptBuilder<'_>) {
        let told = functions.iter().map(|function| {
            let mut told = Map::from_iter([("name".to_owned(), Value::from(function.name.as_str()))]);
            if !function.description.is_empty() {
                told.insert("description".into(), function.description.as_str().into());
            }
            if !function.parameters.is_null() {
                told.insert("parameters".into(), function.parameters.clone());
            }
            python_json(&serde_json::json!({"type": "function", "function": told}))
        });
        match self {
            Self::Json | Self::Xml { .. } => {
                let (about, how) = if self == Self::Json { (JSON_ABOUT, JSON_HOW) } else { (XML_ABOUT, XML_HOW) };
                out.text(about);
                for function in told {
                    out.text("\n");
                    out.text(&function);
                }
                for (n, words) in how.split(CALL).enumerate() {
                    if n > 0 {
                        out.control(CALL);
                    }
                    for (n, words) in words.split(CALL_END).enumerate() {
                        if n > 0 {
                            out.control(CALL_END);
                        }
                        out.text(words);
                    }
                }
            }
            // Its authors encode each of these apart, so `len` keeps their tokens from joining.
            Self::Qwen4 => {
                out.text(JSON_ABOUT);
                out.text("\n");
                out.len();
                for function in told {
                    out.text(&function);
                    out.len();
                    out.text("\n");
                    out.len();
                }
                out.text(QWEN4_HOW);
                out.control(CALL);
                out.text("\n");
                out.len();
                out.text(QWEN4_EXAMPLE);
                out.control(CALL_END);
            }
        }
    }

    /// Writes the `n`th call of a turn. `words`: the turn says something before its calls.
    pub(crate) fn write_call(self, n: usize, words: bool, name: &str, arguments: &str, out: &mut PromptBuilder<'_>) -> AuthorResult<()> {
        match self {
            Self::Json if n > 0 || words => out.text("\n"),
            Self::Xml { .. } if n > 0 => out.text("\n"),
            Self::Xml { .. } if words => out.text("\n\n"),
            _ => {}
        }
        out.control(CALL);
        out.text("\n");
        if self == Self::Json {
            let arguments = if arguments.trim().is_empty() { "{}" } else { arguments };
            out.text(&format!("{{\"name\": \"{name}\", \"arguments\": {arguments}}}\n"));
            out.control(CALL_END);
            return Ok(());
        }
        let given: Map<String, Value> = match arguments.trim() {
            "" => Map::new(),
            arguments => serde_json::from_str(arguments).map_err(|e| AuthorError::InvalidOp {
                op: "Request::template".into(),
                detail: format!("the arguments of a call to '{name}' aren't a JSON object: {e}"),
            })?,
        };
        if self == Self::Qwen4 {
            out.len();
        }
        out.text(&format!("<function={name}>\n"));
        let python = self == Self::Xml { python: true };
        for (name, value) in &given {
            let value: Cow<'_, str> = match value {
                Value::String(words) => words.into(),
                Value::Bool(true) if python => "True".into(),
                Value::Bool(false) if python => "False".into(),
                Value::Null if python => "None".into(),
                value => python_json(value).into(),
            };
            out.text(&format!("<parameter={name}>\n{value}\n</parameter>\n"));
        }
        out.text("</function>\n");
        out.control(CALL_END);
        Ok(())
    }

    /// Opens the turn a result is in: its own, or that of the results before it.
    pub(crate) fn open_result(self, first: bool, out: &mut PromptBuilder<'_>) {
        if self == Self::Qwen4 {
            out.open("tool");
            out.len();
            return;
        }
        if first {
            out.open_bare("user");
        }
        out.text("\n");
        out.control(RESULT);
        out.text("\n");
    }

    pub(crate) fn close_result(self, last: bool, out: &mut PromptBuilder<'_>) {
        if self == Self::Qwen4 {
            out.len();
            out.text("\n");
            return out.close();
        }
        out.text("\n");
        out.control(RESULT_END);
        if last {
            out.close();
        }
    }
}

/// `value` as the templates' `tojson` writes it, which is Python's `json.dumps(…, ensure_ascii=False)`.
fn python_json(value: &Value) -> String {
    struct Spaced;
    impl serde_json::ser::Formatter for Spaced {
        fn begin_array_value<W: ?Sized + io::Write>(&mut self, out: &mut W, first: bool) -> io::Result<()> {
            if first { Ok(()) } else { out.write_all(b", ") }
        }
        fn begin_object_key<W: ?Sized + io::Write>(&mut self, out: &mut W, first: bool) -> io::Result<()> {
            if first { Ok(()) } else { out.write_all(b", ") }
        }
        fn begin_object_value<W: ?Sized + io::Write>(&mut self, out: &mut W) -> io::Result<()> {
            out.write_all(b": ")
        }
        fn write_f64<W: ?Sized + io::Write>(&mut self, out: &mut W, value: f64) -> io::Result<()> {
            let short = format!("{value:e}");
            let (digits, power) = short.split_once('e').unwrap_or((&short, "0"));
            let power: i32 = power.parse().unwrap_or(0);
            if value != 0.0 && !(-4..16).contains(&power) {
                let sign = if power < 0 { '-' } else { '+' };
                return write!(out, "{digits}e{sign}{:02}", power.abs());
            }
            write!(out, "{value:?}")
        }
    }
    let mut out = Vec::new();
    let mut writer = serde_json::Serializer::with_formatter(&mut out, Spaced);
    value.serialize(&mut writer).expect("a JSON value is written to memory");
    String::from_utf8(out).expect("JSON is UTF-8")
}

/// The functions a prompt offers, in its checkpoint's form.
pub(crate) struct Calls {
    tools: Tools,
    form: CallForm,
    /// What each function's arguments are held to. None: only to the form.
    rules: Vec<Option<JsonSchema>>,
}

impl fmt::Debug for Calls {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Calls").field("tools", &self.tools).field("form", &self.form).finish_non_exhaustive()
    }
}

impl PartialEq for Calls {
    fn eq(&self, other: &Self) -> bool {
        self.form == other.form && self.tools == other.tools
    }
}

static ANY_ARGUMENTS: LazyLock<JsonSchema> =
    LazyLock::new(|| JsonSchema::parse(r#"{"type":"object"}"#).expect("a schema"));
const NO_ARGUMENTS: &str = r#"{"type":"object","properties":{},"additionalProperties":false}"#;

impl Calls {
    pub(crate) fn new(tools: &Tools, form: CallForm) -> AuthorResult<Self> {
        let invalid = |detail: String| AuthorError::InvalidOp { op: "Chat::tools".into(), detail };
        for (n, Function { name, .. }) in tools.functions.iter().enumerate() {
            if name.is_empty() || name.contains(|c: char| c.is_whitespace() || c.is_control() || "\"\\<>".contains(c)) {
                return Err(invalid(format!("{name:?} can't be a function's name")));
            }
            if tools.functions[..n].iter().any(|other| other.name == *name) {
                return Err(invalid(format!("two functions are named '{name}'")));
            }
        }
        if let Some(name) = tools.allowed.iter().find(|name| !tools.functions.iter().any(|function| function.name == **name)) {
            return Err(invalid(format!("no function is named '{name}'")));
        }
        let rules = tools.functions.iter().map(|function| {
            if function.strict == Some(false) && tools.choice != ToolChoice::Required {
                return Ok(None);
            }
            let schema = match &function.parameters {
                Value::Null => JsonSchema::parse(NO_ARGUMENTS),
                parameters => JsonSchema::parse(&parameters.to_string()),
            };
            let held = schema.and_then(|schema| {
                let spelled = |name: &str| !name.is_empty() && !name.contains(['>', '\n']);
                let why = match schema.object() {
                    Some(rules) if form == CallForm::Json || json_schema::names(rules).all(spelled) => return Ok(schema),
                    Some(_) => "a parameter's name is empty, or has '>' or a new line",
                    None => "its parameters must be one kind of object",
                };
                Err(Refused::Unsupported(why.into()))
            });
            match held {
                Ok(schema) => Ok(Some(schema)),
                Err(Refused::Unsupported(why) | Refused::Invalid(why)) if function.strict == Some(true) => {
                    Err(invalid(format!("the function '{}' can't be strict: {why}", function.name)))
                }
                Err(_) => Ok(None),
            }
        });
        Ok(Self { rules: rules.collect::<AuthorResult<_>>()?, tools: tools.clone(), form })
    }

    /// Whether anything of the model's calls is held while it writes them.
    pub(crate) fn held(&self) -> bool {
        self.tools.choice != ToolChoice::Auto
            || !self.tools.parallel
            || !self.tools.allowed.is_empty()
            || self.rules.iter().any(Option::is_some)
    }

    /// Before the first byte of an answer whose words, if it has any, fit `answer`.
    pub(crate) fn begin<'s>(&'s self, answer: Option<&'s JsonSchema>) -> Reading<'s> {
        let words = self.tools.choice != ToolChoice::Required && answer.is_none();
        let at = if words { At::Words { tag: 0 } } else { At::Between { lines: 0 } };
        Reading { calls: self, answer, at, function: 0, given: Vec::new(), made: 0 }
    }

    fn allows(&self, name: &str) -> bool {
        self.tools.allowed.is_empty() || self.tools.allowed.iter().any(|one| one == name)
    }

    /// The name and arguments of the call `body` is, or `None` if it isn't one.
    fn read(&self, body: &str) -> Option<(String, String)> {
        match self.form {
            CallForm::Json => {
                #[derive(Deserialize)]
                struct Call<'a> {
                    name: String,
                    #[serde(borrow)]
                    arguments: Option<&'a RawValue>,
                }
                let call: Call<'_> = serde_json::from_str(body.trim()).ok()?;
                let arguments = call.arguments.map_or(Cow::Borrowed("{}"), |arguments| {
                    serde_json::from_str::<String>(arguments.get()).map_or(arguments.get().into(), Cow::from)
                });
                serde_json::from_str::<Map<String, Value>>(&arguments).ok()?;
                Some((call.name, arguments.into_owned()))
            }
            CallForm::Xml { .. } | CallForm::Qwen4 => {
                let (name, mut rest) = body.trim_start().strip_prefix("<function=")?.split_once('>')?;
                let function = self.tools.functions.iter().find(|function| function.name == name.trim());
                let schema = function.map_or(&Value::Null, |function| &function.parameters);
                let mut given = Map::new();
                loop {
                    rest = rest.trim_start();
                    if let Some(after) = rest.strip_prefix("</function>") {
                        return after.trim().is_empty().then(|| (name.trim().to_owned(), python_json(&Value::Object(given))));
                    }
                    let (key, value) = rest.strip_prefix("<parameter=")?.split_once('>')?;
                    let (end, after) = value.match_indices("</parameter>").map(|(at, tag)| (at, &value[at + tag.len()..])).find(|(_, after)| {
                        let after = after.trim_start();
                        after.starts_with("<parameter=") || after.starts_with("</function>")
                    })?;
                    let value = &value[..end];
                    let value = value.strip_prefix("\r\n").or_else(|| value.strip_prefix('\n')).unwrap_or(value);
                    let value = value.strip_suffix("\r\n").or_else(|| value.strip_suffix('\n')).unwrap_or(value);
                    given.insert(key.to_owned(), json_schema::unquoted(schema, key, value));
                    rest = after;
                }
            }
        }
    }
}

/// An answer so far, as [`Calls`] may be made in it.
#[derive(Clone)]
pub(crate) struct Reading<'s> {
    calls: &'s Calls,
    answer: Option<&'s JsonSchema>,
    at: At<'s>,
    /// The function being called, and the parameters it was given.
    function: usize,
    given: Vec<String>,
    made: usize,
}

#[derive(Clone)]
enum At<'s> {
    /// In words that end with the first `tag` bytes of `<tool_call>`.
    Words { tag: usize },
    /// Where only a call may begin, or the answer that fits a schema.
    Between { lines: u8 },
    Answer(json_schema::Reading<'s>),
    /// These bytes come next, then that.
    Next(&'static str, Then),
    Name(Vec<u8>),
    Arguments(json_schema::Reading<'s>),
    /// The next parameter, or the call's end.
    Parameter(Vec<u8>),
    ParameterName(Vec<u8>),
    /// A value that may be any words of `least` to `most` characters, and ends with the first `end` bytes of [`VALUE_END`].
    AnyValue { least: u64, most: u64, chars: u64, end: usize },
    /// A value that is one of these words, or else JSON.
    Value { spelled: Vec<String>, json: Option<json_schema::Reading<'s>>, written: Vec<u8> },
    CallEnd,
    Done,
}

#[derive(Clone, Copy)]
enum Then {
    Call,
    Name,
    Arguments,
    Parameter,
    Value,
    CallEnd,
    Called,
}

impl<'s> Reading<'s> {
    /// With `bytes` added, or `None` if they can't come next. `tags`: they may hold `<tool_call>` and `</tool_call>`, which
    /// ordinary tokens never spell where the vocabulary has a token for each.
    pub(crate) fn with(&self, bytes: &[u8], tags: bool) -> Option<Self> {
        bytes.iter().try_fold(self.clone(), |reading, &byte| reading.step(byte, tags))
    }

    /// Whether the answer may end here.
    pub(crate) fn complete(&self) -> bool {
        match &self.at {
            At::Words { .. } | At::Done => true,
            At::Between { .. } => self.made > 0,
            At::Answer(answer) => answer.complete(),
            _ => false,
        }
    }

    fn json(&self) -> bool {
        self.calls.form == CallForm::Json
    }

    /// The rules of the function's arguments. None: any will do.
    fn rules(&self) -> Option<(&'s JsonSchema, &'s Value)> {
        let schema = self.calls.rules[self.function].as_ref()?;
        Some((schema, schema.object()?))
    }

    fn step(mut self, byte: u8, tags: bool) -> Option<Self> {
        let tag = |tag: &'static str, then| (tags && tag.as_bytes()[0] == byte).then(|| At::Next(&tag[1..], then));
        self.at = match std::mem::replace(&mut self.at, At::Done) {
            At::Words { tag } => match follows(CALL, tag, byte) {
                tag if tag < CALL.len() => At::Words { tag },
                _ if tags && self.calls.tools.choice != ToolChoice::None => self.then(Then::Call),
                _ => return None,
            },
            At::Between { lines } => match self.answer {
                _ if byte == b'\n' && lines < 2 => At::Between { lines: lines + 1 },
                Some(answer) if self.made == 0 && byte != b'<' => At::Answer(answer.begin().with(&[byte])?),
                _ if self.calls.tools.choice == ToolChoice::None => return None,
                _ => tag(CALL, Then::Call)?,
            },
            At::Answer(answer) => At::Answer(answer.with(&[byte])?),
            At::Next(left, then) => match left.as_bytes() {
                [only] if *only == byte => self.then(then),
                [first, ..] if *first == byte => At::Next(&left[1..], then),
                _ => return None,
            },
            At::Name(mut written) => {
                let mut may = self.calls.tools.functions.iter().enumerate().filter(|(_, function)| self.calls.allows(&function.name));
                if byte == if self.json() { b'"' } else { b'>' } {
                    self.function = may.find(|(_, function)| function.name.as_bytes() == written)?.0;
                    if self.json() { At::Next(", \"arguments\": ", Then::Arguments) } else { At::Next("\n", Then::Parameter) }
                } else {
                    written.push(byte);
                    may.find(|(_, function)| function.name.as_bytes().starts_with(&written))?;
                    At::Name(written)
                }
            }
            At::Arguments(arguments) => {
                let whole = byte == b'}' && arguments.complete();
                match arguments.then(byte) {
                    Some(arguments) => At::Arguments(arguments),
                    None if whole => At::Next("\n", Then::CallEnd),
                    None => return None,
                }
            }
            At::Parameter(mut written) => {
                written.push(byte);
                let rules = self.rules().map(|(_, rules)| rules);
                let more = rules.is_none_or(|rules| json_schema::may_have_another(rules, &self.given, ""));
                let whole = rules.is_none_or(|rules| json_schema::may_end(rules, &self.given));
                match written.as_slice() {
                    b"<parameter=" if more => At::ParameterName(Vec::new()),
                    b"</function>" if whole => At::Next("\n", Then::CallEnd),
                    begun if (more && b"<parameter=".starts_with(begun)) || (whole && b"</function>".starts_with(begun)) => {
                        At::Parameter(written)
                    }
                    _ => return None,
                }
            }
            At::ParameterName(mut written) => {
                let rules = self.rules().map(|(_, rules)| rules);
                if byte == b'>' {
                    let name = String::from_utf8(written).ok().filter(|name| !name.is_empty() && !self.given.contains(name))?;
                    if let Some(rules) = rules {
                        json_schema::another(rules, &self.given, &name)?;
                    }
                    self.given.push(name);
                    At::Next("\n", Then::Value)
                } else {
                    written.push(byte);
                    // A character's first bytes can't be told from another's, but its last can.
                    let begins = std::str::from_utf8(&written);
                    let known = begins.is_ok_and(|begins| rules.is_none_or(|rules| json_schema::may_have_another(rules, &self.given, begins)));
                    if byte == b'\n' || !(known || begins.is_err_and(|e| e.error_len().is_none())) {
                        return None;
                    }
                    At::ParameterName(written)
                }
            }
            At::AnyValue { least, most, chars, end } => {
                let chars = chars.saturating_add(u64::from(byte & 0xc0 != 0x80));
                let end = follows(VALUE_END, end, byte);
                let said = chars.saturating_sub(end as u64);
                match end == VALUE_END.len() {
                    true if said >= least => At::Next("\n", Then::Parameter),
                    false if said <= most => At::AnyValue { least, most, chars, end },
                    _ => return None,
                }
            }
            At::Value { mut spelled, json, mut written } => {
                let whole = json.as_ref().is_some_and(json_schema::Reading::complete)
                    || spelled.iter().any(|one| one.as_bytes() == written);
                // A quote would begin a string, which stands here without them.
                let json = json.filter(|_| byte != b'"' || !written.trim_ascii().is_empty()).and_then(|json| json.then(byte));
                written.push(byte);
                spelled.retain(|one| one.as_bytes().starts_with(&written));
                if json.is_some() || !spelled.is_empty() {
                    At::Value { spelled, json, written }
                } else if whole && byte == b'\n' {
                    At::Next("</parameter>\n", Then::Parameter)
                } else {
                    return None;
                }
            }
            At::CallEnd => tag(CALL_END, Then::Called)?,
            At::Done => return None,
        };
        Some(self)
    }

    fn then(&mut self, then: Then) -> At<'s> {
        match then {
            Then::Call if self.json() => At::Next("\n{\"name\": \"", Then::Name),
            Then::Call => At::Next("\n<function=", Then::Name),
            Then::Name => At::Name(Vec::new()),
            Then::Arguments => At::Arguments(self.rules().map_or(&*ANY_ARGUMENTS, |(schema, _)| schema).begin()),
            Then::Parameter => At::Parameter(Vec::new()),
            Then::Value => self.value(),
            Then::CallEnd => At::CallEnd,
            Then::Called => {
                self.made += 1;
                self.given.clear();
                if self.calls.tools.parallel { At::Between { lines: 0 } } else { At::Done }
            }
        }
    }

    /// Before the value of the parameter named last.
    fn value(&self) -> At<'s> {
        let named = |(schema, rules)| Some((schema, json_schema::property(rules, self.given.last()?)?));
        let Some((schema, rules)): Option<(&JsonSchema, _)> = self.rules().and_then(named) else {
            return At::AnyValue { least: 0, most: u64::MAX, chars: 0, end: 0 };
        };
        match schema.strings(rules) {
            Strings::Any { least, most } => At::AnyValue { least, most, chars: 0, end: 0 },
            Strings::These(spelled) => At::Value { spelled, json: Some(schema.begin_at(rules)), written: Vec::new() },
        }
    }
}

/// How much of `tag`, whose first byte comes once in it, the bytes end with after `byte`, having ended with `at` of it.
fn follows(tag: &str, at: usize, byte: u8) -> usize {
    let tag = tag.as_bytes();
    if tag[at] == byte { at + 1 } else { usize::from(tag[0] == byte) }
}


/// Reads the calls out of an answer that comes in pieces. What can't be read as a call is words, as the model wrote it.
#[derive(Clone)]
pub(crate) struct CallReader {
    pub(crate) calls: Arc<Calls>,
    /// All of the answer, its calls included.
    pub(crate) written: String,
    /// Words that may yet be a call's, or the blanks before one.
    held: String,
    /// In a call: the blanks before it, which its template writes itself.
    call: Option<String>,
    /// Whether anything but blanks came before.
    spoke: bool,
    made: usize,
}

impl CallReader {
    pub(crate) fn new(calls: Arc<Calls>) -> Self {
        Self { calls, written: String::new(), held: String::new(), call: None, spoke: false, made: 0 }
    }

    pub(crate) fn read(&mut self, piece: &str) -> Vec<Part> {
        let mut heard = Vec::new();
        self.written.push_str(piece);
        self.held.push_str(piece);
        loop {
            if self.call.is_none() {
                if let Some(at) = self.held.find(CALL) {
                    let mut words: String = self.held.drain(..at + CALL.len()).collect();
                    words.truncate(at);
                    let said = match self.calls.form {
                        CallForm::Json if self.spoke || !words.trim().is_empty() => words.strip_suffix('\n').unwrap_or(&words),
                        _ => words.trim_end(),
                    };
                    let blanks = words.split_off(said.len());
                    self.say(words, &mut heard);
                    self.call = Some(blanks);
                    continue;
                }
                let begun = (1..CALL.len()).rev().find(|&n| self.held.ends_with(&CALL[..n])).unwrap_or(0);
                let said = self.held[..self.held.len() - begun].trim_end().len();
                let words = self.held.drain(..said).collect();
                self.say(words, &mut heard);
                return heard;
            }
            let ends: Vec<usize> = self.held.match_indices(CALL_END).map(|(at, _)| at).collect();
            let read = ends.iter().find_map(|&at| Some((self.calls.read(&self.held[..at])?, at + CALL_END.len())));
            // Where another call begins, this one is over, unread.
            let over = || ends.iter().map(|at| at + CALL_END.len()).find(|&end| self.held[end..].trim_start().starts_with(CALL));
            if let Some(((name, arguments), end)) = read {
                self.held.drain(..end);
                self.call = None;
                self.made += 1;
                self.spoke = true;
                heard.push(Part::ToolCall { id: format!("call_{}", self.made), name, arguments });
            } else if let Some(end) = over() {
                let words: String = self.held.drain(..end).collect();
                self.unread(&words, &mut heard);
            } else {
                return heard;
            }
        }
    }

    /// What was held to the end.
    pub(crate) fn finish(&mut self) -> Vec<Part> {
        let mut heard = Vec::new();
        let left = std::mem::take(&mut self.held);
        if self.call.is_some() {
            self.unread(&left, &mut heard);
        } else if self.made == 0 || !left.trim().is_empty() {
            self.say(left, &mut heard);
        }
        heard
    }

    fn unread(&mut self, words: &str, heard: &mut Vec<Part>) {
        let blanks = self.call.take().unwrap_or_default();
        self.say(format!("{blanks}{CALL}{words}"), heard);
    }

    fn say(&mut self, words: String, heard: &mut Vec<Part>) {
        self.spoke |= !words.trim().is_empty();
        if !words.is_empty() {
            heard.push(Part::Text(words));
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::author::llm::{Chat, Kv, Lm, LmOut, Pos, Reasoning, Toks, Turn, UserPart, render_chat_template};
    use crate::author::ops::Ops;
    use crate::tokenizer::Tokenizer;

    fn forward<'g>(_: &Ops<'g>, _: &Toks<'g>, _: &Pos<'g>, _: &mut Kv<'g>) -> AuthorResult<LmOut<'g>> {
        Err(AuthorError::Unsupported { op: "forward".into(), detail: "nothing runs here".into() })
    }

    static MODEL: Lm = Lm { forward, media: None, draft: None };

    const FORMS: [CallForm; 4] =
        [CallForm::Json, CallForm::Xml { python: true }, CallForm::Xml { python: false }, CallForm::Qwen4];

    fn function(name: &str, description: &str, parameters: Value, strict: Option<bool>) -> Function {
        Function { name: name.into(), description: description.into(), parameters, strict }
    }

    fn weather(strict: Option<bool>) -> Tools {
        let city = json!({"type": "object", "properties": {"city": {"type": "string"},
            "days": {"type": "integer", "minimum": 1}, "tiny": {"type": "number", "default": 1e-05}},
            "required": ["city"], "additionalProperties": false});
        let functions = vec![
            function("get_weather", "The weather in a city, <now>.", city, strict),
            function("now", "", json!({"type": "object", "properties": {}}), strict),
        ];
        Tools { functions, choice: ToolChoice::Auto, allowed: Vec::new(), parallel: true }
    }

    /// The `.txt` beside each published template is this conversation, its results in the order of their calls, rendered by Jinja.
    #[test]
    fn each_checkpoint_is_given_functions_calls_and_results_as_its_own_template_writes_them() {
        let call = |id: &str, name: &str, arguments: &str| Part::ToolCall { id: id.into(), name: name.into(), arguments: arguments.into() };
        let arguments = r#"{"city": "Zürich \"old\"\ntown", "days": 3, "tiny": 1e-05, "big": 1e+16, "exact": true, "none": null, "list": [1, "a", {"b": false}]}"#;
        let looks = [Part::Thinking("I'll look.".into()), Part::Text("Let me look.".into()), call("a", "get_weather", arguments), call("b", "now", "{}")];
        let clear = [Part::Thinking("Clear.".into()), Part::Text("It's clear.".into())];
        let again = [Part::Thinking("Once more.".into()), call("c", "get_weather", r#"{"city": "Zürich"}"#)];
        let turns = [
            Turn::System("You are brief."),
            Turn::User(&[UserPart::Text("Weather in Zürich?")]),
            Turn::Assistant(&looks),
            Turn::Tool { id: "b", content: &[UserPart::Text("12:00")] },
            Turn::Tool { id: "a", content: &[UserPart::Text(r#"{"sky": "<clear>"}"#)] },
            Turn::Assistant(&clear),
            Turn::User(&[UserPart::Text("And tomorrow?")]),
            Turn::Assistant(&again),
            Turn::Tool { id: "c", content: &[UserPart::Text("rain")] },
        ];
        let tools = weather(None);
        macro_rules! published {
            ($($name:literal),*) => { [$(($name,
                include_str!(concat!("../../tests/data/chat_templates/", $name, ".jinja")),
                include_str!(concat!("../../tests/data/chat_templates/", $name, ".txt")))),*] };
        }
        for (name, template, expected) in published!["qwen3", "qwen3.5", "qwen3.8", "qwen4"] {
            let tok = Tokenizer::from_whitespace_vocab(&["<unk>", "<|im_start|>", "<|im_end|>"]).with_chat_template(template);
            let chat = Chat { turns: &turns, generation_prompt: true, reasoning: Reasoning::On, tools: Some(&tools) };
            let prompt = render_chat_template("llm", &MODEL, &tok, None, &chat).unwrap();
            assert!(prompt.effective_prompt() == expected, "{name}:\n{}\nis not\n{expected}", prompt.effective_prompt());
            let none = Tools { choice: ToolChoice::None, ..tools.clone() };
            let chat = Chat { turns: &turns[..2], tools: Some(&none), ..chat };
            let prompt = render_chat_template("llm", &MODEL, &tok, None, &chat).unwrap();
            assert!(!prompt.effective_prompt().contains("get_weather"), "{name}");
        }
    }

    fn write(form: CallForm, calls: &[(&str, &str)]) -> String {
        let tok = Tokenizer::from_whitespace_vocab(&["<unk>"]);
        let mut out = PromptBuilder::new(&tok);
        for (n, (name, arguments)) in calls.iter().enumerate() {
            form.write_call(n, true, name, arguments, &mut out).unwrap();
        }
        out.rendered
    }

    fn read(calls: &Arc<Calls>, pieces: &[&str]) -> Vec<Part> {
        let mut reader = CallReader::new(calls.clone());
        let mut heard: Vec<Part> = Vec::new();
        for part in pieces.iter().flat_map(|piece| reader.read(piece)).collect::<Vec<_>>().into_iter().chain(reader.finish()) {
            match (heard.last_mut(), part) {
                (Some(Part::Text(all)), Part::Text(more)) => all.push_str(&more),
                (_, part) => heard.push(part),
            }
        }
        assert_eq!(reader.written, pieces.concat());
        heard
    }

    #[test]
    fn a_call_is_read_the_same_wherever_its_pieces_part() {
        let text = |words: &str| Part::Text(words.into());
        let call = |n: usize, name: &str, arguments: &str| Part::ToolCall { id: format!("call_{n}"), name: name.into(), arguments: arguments.into() };
        let city = r#"{"city": "a </tool_call> b\n<b>\n\"é\" 5", "days": 3}"#;
        for form in FORMS {
            let calls = Arc::new(Calls::new(&weather(Some(false)), form).unwrap());
            let made = write(form, &[("get_weather", city), ("now", "{}")]);
            let broken = "<tool_call>\n{\"name\": now}\n</tool_call>";
            let cases = [
                (format!("Let <me> look.{made}"), vec![text("Let <me> look."), call(1, "get_weather", city), call(2, "now", "{}")]),
                (format!("{}\n", made.trim_start()), vec![call(1, "get_weather", city), call(2, "now", "{}")]),
                (format!("Well.\n{broken}{made}"), vec![text(&format!("Well.\n{broken}")), call(1, "get_weather", city), call(2, "now", "{}")]),
                (format!("Well. {broken} So."), vec![text(&format!("Well. {broken} So."))]),
                (made[..made.len() - 20].to_owned(), {
                    let first = write(form, &[("get_weather", city)]).len();
                    vec![call(1, "get_weather", city), text(&made[first..made.len() - 20])]
                }),
                ("a < b <tool_cal\n\n".into(), vec![text("a < b <tool_cal\n\n")]),
            ];
            for (answer, expected) in &cases {
                let cuts: Vec<usize> = answer.char_indices().map(|(at, _)| at).collect();
                let each: Vec<&str> = answer.split_inclusive(|_| true).collect();
                assert_eq!(&read(&calls, &each), expected, "{form:?}: {answer}");
                for at in cuts {
                    assert_eq!(&read(&calls, &[&answer[..at], &answer[at..]]), expected, "{form:?} at {at}: {answer}");
                }
            }
        }
    }

    #[test]
    fn a_parameter_without_quotes_is_what_its_schema_says() {
        let schema = json!({"type": "object", "properties": {
            "text": {"type": "string"}, "maybe": {"type": ["string", "null"]}, "whole": {"type": "integer"},
            "any": {"anyOf": [{"type": "integer"}, {"type": "string"}]}, "list": {"type": "array", "items": {"type": "integer"}},
            "unit": {"enum": ["c", 1]}, "is": {"type": "boolean"}, "unsure": {"oneOf": [{"type": "number"}, {"type": "null"}]}}});
        for (name, text, expected) in [
            ("text", "5", json!("5")), ("text", "null", json!("null")), ("maybe", "null", json!(null)), ("maybe", "None", json!(null)),
            ("whole", "5.0", json!(5)), ("whole", "five", json!("five")), ("any", "5", json!(5)), ("any", "5.5", json!("5.5")),
            ("list", "[1, 2]", json!([1, 2])), ("unit", "c", json!("c")), ("unit", "1", json!(1)), ("is", "True", json!(true)),
            ("unsure", "1.5", json!(1.5)), ("other", "{\"a\": 1}", json!({"a": 1})), ("other", "a b", json!("a b")),
        ] {
            assert_eq!(json_schema::unquoted(&schema, name, text), expected, "{name}: {text}");
        }
    }

    #[test]
    fn a_call_is_held_to_its_function() {
        let schema = json!({"type": "object", "properties": {
            "city": {"type": "string", "minLength": 2, "maxLength": 6}, "unit": {"type": "string", "enum": ["c", "f"]},
            "days": {"type": "integer", "maximum": 9}, "tags": {"type": "array", "items": {"type": "string"}}},
            "required": ["city", "unit"], "additionalProperties": false});
        let tools = |choice, allowed: &[&str], parallel| Tools {
            functions: vec![function("look", "", schema.clone(), Some(true)), function("look_up", "", Value::Null, None)],
            choice,
            allowed: allowed.iter().map(|&name| name.to_owned()).collect(),
            parallel,
        };
        for form in FORMS {
            let may = |tools: &Tools, answer: &str| {
                let calls = Calls::new(tools, form).unwrap();
                calls.begin(None).with(answer.as_bytes(), true).is_some_and(|read| read.complete())
            };
            let one = |name: &str, arguments: &str| write(form, &[(name, arguments)]).trim_start().to_owned();
            let good = one("look", r#"{"city": "Rome", "unit": "c", "days": 3, "tags": ["a"]}"#);
            let auto = tools(ToolChoice::Auto, &[], true);
            assert!(may(&auto, "No <tool, just words."));
            assert!(may(&auto, &format!("Words.\n\n{good}")), "{good}");
            assert!(may(&auto, &format!("{good}\n{}", one("look_up", "{}"))));
            assert!(!may(&auto, &format!("{good} And words.")));
            for bad in [
                r#"{"city": "Rome"}"#, r#"{"city": "R", "unit": "c"}"#, r#"{"city": "Reykjavik", "unit": "c"}"#,
                r#"{"city": "Rome", "unit": "k"}"#, r#"{"city": "Rome", "unit": "c", "days": 10}"#,
                r#"{"city": "Rome", "unit": "c", "other": 1}"#, r#"{"city": "Rome", "unit": "c", "tags": [1]}"#,
            ] {
                assert!(!may(&auto, &one("look", bad)), "{form:?}: {bad}");
            }
            assert!(!may(&auto, &one("lookup", "{}")));

            let must = tools(ToolChoice::Required, &[], true);
            assert!(may(&must, &good) && may(&must, &format!("\n\n{good}")) && !may(&must, "Words.") && !may(&must, ""));
            let named = tools(ToolChoice::Required, &["look_up"], false);
            assert!(may(&named, &one("look_up", "{}")) && !may(&named, &good));
            assert!(!may(&named, &write(form, &[("look_up", "{}"), ("look_up", "{}")]).trim_start().to_owned()));
            let none = tools(ToolChoice::None, &[], true);
            assert!(may(&none, "Words.") && !may(&none, &good));

            // An ordinary token can't spell a call's tag, and an answer under a schema may be one or the other.
            let calls = Calls::new(&auto, form).unwrap();
            assert!(calls.begin(None).with(b"a <tool_call", false).is_some_and(|read| read.with(b">", false).is_none()));
            let answer = JsonSchema::parse(r#"{"type": "object", "properties": {"a": {"type": "integer"}}}"#).unwrap();
            let fits = |text: &str| calls.begin(Some(&answer)).with(text.as_bytes(), true).is_some_and(|read| read.complete());
            assert!(fits(r#"{"a": 1}"#) && fits(&good) && !fits("Words.") && !fits(&format!(r#"{{"a": 1}}{good}"#)));
        }
        let pattern = json!({"type": "object", "properties": {"a": {"type": "string", "pattern": "x"}}});
        let with = |strict| Tools { functions: vec![function("f", "", pattern.clone(), strict)], ..weather(None) };
        assert!(Calls::new(&with(Some(true)), CallForm::Json).is_err());
        assert!(Calls::new(&with(None), CallForm::Json).is_ok_and(|calls| !calls.held()));
    }
}
