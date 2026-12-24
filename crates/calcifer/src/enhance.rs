//! Clean two-layer prompt enhancement engine (`cl-1454` Phase 1B).
//!
//! - **Layer 1 ([`compile_project_prompt`]):** Deterministically compiles Cozy canvas syntax
//!   (`<Edit:Photo> with <Woman1>`) into a project-agnostic [`CanonicalPrompt`] JSON payload
//!   via `project::binder`, preserving the model manifest's exact reference label format
//!   (`<Picture {n}>`, `<image{n}>`, `image {n}`) and promoting `<edit:...>` to slot 1.
//! - **Layer 2 ([`EnhancerService`]):** Project-agnostic, memoized, in-flight coalesced enhancer
//!   that runs either `_/qwen4/ask` guided by the target model's `PROMPT_GUIDE.md` (default) or
//!   the model's declared official upsampler slot, validates output invariants via
//!   [`validate_enhanced_output`], and skips cleanly with a note on failure so renders never fail.

use std::{
    collections::{HashMap, VecDeque},
    future::Future,
    sync::{Arc, Mutex},
};

use ::api::{
    calcifer::{Agreed, On},
    canonical_prompt::{
        CanonicalMedia, CanonicalPrompt, EnhancerMode, guide_sha256, resolve_prompt_guide,
        validate_enhanced_output,
    },
    error::{Error, Kind},
    interface::{Callable, Interface, Slot, Type},
    machine::RequestPriority,
    package_manifest::{NativeOutputUnwrapConfig, NativeRewriterConfig, NativeUserFormatConfig},
};
use serde_json::{Map, Value};
use tokio::sync::watch;

use crate::{
    api::Api,
    project::{binder, format::EnhancedPrompt},
    vlm::{self, ChatRequest, VlmBackend, VlmImage},
};

/// Maximum cached enhanced prompts held in memory (FIFO eviction).
const MAX_CACHE_ENTRIES: usize = 256;

/// Longest-edge cap (pixels) for attached reference images sent to VLM prompt enhancers.
/// Live RTX 4090 qualification (`kyouko`, 2026-12-23): uncapped 4 MP photos expanded to
/// 12.8k–19.9k prompt tokens (7.5–25.7s prefill) and caused empty completions on
/// `minimaxai/minimax-h3-image-pe`; capping at 1024 px keeps vision tokens bounded and reliable.
const ENHANCE_IMAGE_MAX_EDGE: u32 = 1024;

const DEFAULT_FALLBACK_GUIDE: &str = "\
You write and format prompts for generative image and video models.\n\
Given a JSON request with `prompt` and optional ordered `media` slots (plus attached images in slot order 1..N):\n\
- When `media` is empty (text-to-image / text-to-video): if the user's draft is brief, expand concrete, visually helpful details (framing, lighting, atmosphere, textures, and natural environment) that fulfill the user's premise, while strictly preserving any explicit medium/style, restraint words (`minimalist`, `empty`, `clean`), and exact quoted text (never drifting stylized art into photorealism or adding clutter to minimalist scenes).\n\
- When `media` is non-empty (image editing / multi-reference): stay strictly grounded in what is visible in the attached media plus only the changes the user requested, preserving every `media[].label` verbatim without dropping any attached media or inventing unrequested props, outfits, or text.\n\
Output ONLY the final prompt text with no headings, markdown fences, or commentary.";

/// Successful enhanced prompt result with provenance metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EnhancedResult {
    pub prompt: String,
    pub rewriter: String,
    pub rewriter_label: String,
    pub checkpoint: String,
    pub reused: bool,
    pub timing_ms: u64,
}

impl EnhancedResult {
    /// Converts this enhancement result into the existing project CRDT [`EnhancedPrompt`] schema.
    pub(crate) fn to_crdt_entry(&self, basis: Option<String>) -> EnhancedPrompt {
        EnhancedPrompt {
            prompt: Some(self.prompt.clone()),
            negative_prompt: None,
            active: true,
            basis,
            rewriter: Some(self.rewriter.clone()),
            rewriter_label: Some(self.rewriter_label.clone()),
            checkpoint: (!self.checkpoint.is_empty()).then(|| self.checkpoint.clone()),
            reused: Some(self.reused),
            timing_ms: Some(self.timing_ms),
            manual: None,
        }
    }
}

/// Outcome of a Layer 2 enhancement attempt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum EnhanceOutcome {
    Enhanced(EnhancedResult),
    Skipped { note: String },
    Off,
}

/// Parameters for one Layer 2 enhancement call.
pub(crate) struct EnhanceRequest<'a> {
    pub package: &'a str,
    pub entrypoint: &'a str,
    pub model_target: &'a str,
    pub callable: &'a Callable,
    pub interface: Option<&'a Interface>,
    pub made: &'a Map<String, Value>,
    pub canonical: &'a CanonicalPrompt,
    pub mode: EnhancerMode,
    pub project_id: Option<&'a str>,
    pub on: Vec<On>,
    pub hub: String,
    pub agreed: Option<Agreed>,
    pub speculative: bool,
    pub force: bool,
    pub hard_fail: bool,
    pub cancel: Option<watch::Receiver<bool>>,
}

#[derive(Default)]
struct CacheState {
    entries: HashMap<String, EnhancedResult>,
    order: VecDeque<String>,
}

impl CacheState {
    fn get(&self, key: &str) -> Option<&EnhancedResult> {
        self.entries.get(key)
    }

    fn insert(&mut self, key: String, value: EnhancedResult) {
        if self.entries.contains_key(&key) {
            self.entries.insert(key, value);
            return;
        }
        if self.entries.len() >= MAX_CACHE_ENTRIES
            && let Some(oldest) = self.order.pop_front()
        {
            self.entries.remove(&oldest);
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, value);
    }
}

/// Built-in LLM packages that should never recursively enhance their own prompts.
pub(crate) fn is_llm_package(package: &str) -> bool {
    let short = package
        .trim()
        .strip_prefix("_/")
        .unwrap_or(package.trim());
    matches!(short, "qwen4" | "qwen3" | "qwen3.5" | "qwen3.6")
}

/// Memoized, in-flight coalesced prompt enhancement service owned by [`Api`].
#[derive(Default)]
pub(crate) struct EnhancerService {
    cache: Mutex<CacheState>,
    in_flight: Mutex<HashMap<String, watch::Receiver<Option<EnhanceOutcome>>>>,
}

struct InFlightGuard<'a> {
    map: &'a Mutex<HashMap<String, watch::Receiver<Option<EnhanceOutcome>>>>,
    key: String,
    tx: Option<watch::Sender<Option<EnhanceOutcome>>>,
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.map
            .lock()
            .expect("enhancer in_flight lock")
            .remove(&self.key);
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(None);
        }
    }
}

impl EnhancerService {
    /// Memoized + in-flight coalesced execution core (also directly unit-testable without a GPU).
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn enhance_with<F, Fut>(
        &self,
        cache_key: String,
        canonical: &CanonicalPrompt,
        mode: EnhancerMode,
        rewriter_label: String,
        checkpoint: String,
        force: bool,
        hard_fail: bool,
        run_llm: F,
    ) -> Result<EnhanceOutcome, Error>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<String, Error>>,
    {
        if mode == EnhancerMode::Off {
            return Ok(EnhanceOutcome::Off);
        }

        if !force
            && let Some(hit) = self
                .cache
                .lock()
                .expect("enhancer cache lock")
                .get(&cache_key)
                .cloned()
        {
            return Ok(EnhanceOutcome::Enhanced(EnhancedResult {
                reused: true,
                timing_ms: 0,
                ..hit
            }));
        }

        // Join an existing in-flight call for the same cache key (e.g. Render arriving while
        // speculative blur/idle pre-enhance is already running) so zero duplicate GPU work runs.
        let mut guard = {
            let existing = if !force {
                self.in_flight
                    .lock()
                    .expect("enhancer in_flight lock")
                    .get(&cache_key)
                    .cloned()
            } else {
                None
            };
            if let Some(mut rx) = existing {
                if rx.wait_for(|v| v.is_some()).await.is_ok()
                    && let Some(outcome) = rx.borrow().clone()
                {
                    return Ok(match outcome {
                        EnhanceOutcome::Enhanced(res) => EnhanceOutcome::Enhanced(EnhancedResult {
                            reused: true,
                            timing_ms: 0,
                            ..res
                        }),
                        other => other,
                    });
                }
            }
            let (tx, rx) = watch::channel(None);
            self.in_flight
                .lock()
                .expect("enhancer in_flight lock")
                .insert(cache_key.clone(), rx);
            InFlightGuard {
                map: &self.in_flight,
                key: cache_key.clone(),
                tx: Some(tx),
            }
        };

        let started_ms = crate::store::now_ms();
        let llm_result = run_llm().await;
        let timing_ms = crate::store::now_ms().saturating_sub(started_ms).max(0) as u64;

        let final_result: Result<EnhanceOutcome, Error> = match llm_result {
            Err(err) => {
                if hard_fail {
                    Err(err)
                } else {
                    Ok(EnhanceOutcome::Skipped {
                        note: format!(
                            "Prompt enhancement ({rewriter_label}) skipped ({}); using raw prompt.",
                            err.message
                        ),
                    })
                }
            }
            Ok(raw_text) => match validate_enhanced_output(canonical, &raw_text) {
                Ok(prompt) => {
                    let result = EnhancedResult {
                        prompt,
                        rewriter: mode.as_str().to_owned(),
                        rewriter_label: rewriter_label.clone(),
                        checkpoint,
                        reused: false,
                        timing_ms,
                    };
                    self.cache
                        .lock()
                        .expect("enhancer cache lock")
                        .insert(cache_key.clone(), result.clone());
                    Ok(EnhanceOutcome::Enhanced(result))
                }
                Err(why) => {
                    if hard_fail {
                        Err(Error::new(
                            Kind::Unavailable,
                            "enhance_invalid",
                            format!("Prompt enhancement ({rewriter_label}) failed validation: {why}"),
                        ))
                    } else {
                        Ok(EnhanceOutcome::Skipped {
                            note: format!(
                                "Prompt enhancement ({rewriter_label}) output rejected ({why}); using raw prompt."
                            ),
                        })
                    }
                }
            },
        };

        let broadcast = match &final_result {
            Ok(outcome) => outcome.clone(),
            Err(err) => EnhanceOutcome::Skipped {
                note: err.message.clone(),
            },
        };
        if let Some(tx) = guard.tx.take() {
            let _ = tx.send(Some(broadcast));
        }
        drop(guard);
        final_result
    }

    /// Runs Layer 2 enhancement against `_/qwen4/ask` (with `PROMPT_GUIDE.md`) or the model's
    /// declared official upsampler slot, memoized by input + guide fingerprint.
    pub(crate) async fn enhance_canonical(
        &self,
        api: &Arc<Api>,
        req: EnhanceRequest<'_>,
    ) -> Result<EnhanceOutcome, Error> {
        if req.mode == EnhancerMode::Off
            || req.canonical.prompt.trim().is_empty()
            || is_llm_package(req.package)
        {
            return Ok(EnhanceOutcome::Off);
        }

        let priority = if req.speculative {
            RequestPriority::Speculative
        } else {
            RequestPriority::Interactive
        };
        let allow_rent = !req.speculative;
        let images: Vec<VlmImage> = req
            .canonical
            .media
            .iter()
            .filter(|m| m.kind.eq_ignore_ascii_case("image") && m.asset.starts_with("sha256:"))
            .map(|m| VlmImage::from_sha256(m.asset.clone()))
            .collect();

        match req.mode {
            EnhancerMode::Off => Ok(EnhanceOutcome::Off),
            EnhancerMode::Qwen4 => {
                let guide = resolve_prompt_guide(req.package, req.interface)
                    .unwrap_or_else(|| DEFAULT_FALLBACK_GUIDE.to_owned());
                let g_sha = guide_sha256(&guide);
                let cache_key = req.canonical.cache_key(req.model_target, req.mode, &g_sha);
                let checkpoint = vlm::default_qwen4_checkpoint().to_owned();
                let user_json = serde_json::to_string_pretty(req.canonical)
                    .unwrap_or_else(|_| req.canonical.prompt.clone());
                let backend = match VlmBackend::resolve_with(
                    api,
                    req.project_id,
                    req.on,
                    req.hub,
                    req.agreed,
                ) {
                    Ok(backend) => backend,
                    Err(err) => {
                        if req.hard_fail {
                            return Err(err);
                        }
                        return Ok(EnhanceOutcome::Skipped {
                            note: format!(
                                "Prompt enhancement (Qwen-4) skipped ({}); using raw prompt.",
                                err.message
                            ),
                        });
                    }
                };
                let chat_req = ChatRequest {
                    system: guide,
                    user: user_json,
                    plain: true,
                    images,
                    max_edge: Some(ENHANCE_IMAGE_MAX_EDGE),
                    max_tokens: 1024,
                    temperature: 0.35,
                    top_p: Some(0.9),
                    top_k: Some(40),
                    presence_penalty: None,
                    thinking: false,
                    stop: Vec::new(),
                    priority,
                    allow_rent,
                    cancel: req.cancel,
                };
                self.enhance_with(
                    cache_key,
                    req.canonical,
                    EnhancerMode::Qwen4,
                    "Qwen-4".to_owned(),
                    checkpoint,
                    req.force,
                    req.hard_fail,
                    || async move {
                        let done = vlm::complete_chat_detailed(&backend, chat_req).await?;
                        check_completion_not_truncated(&done)?;
                        Ok(done.raw_text)
                    },
                )
                .await
            }
            EnhancerMode::Official => {
                let Some(cfg) = ::api::calcifer::tool::resolve_native_rewriter_config(
                    req.package,
                    req.interface,
                    req.entrypoint,
                ) else {
                    let msg = format!(
                        "No official prompt enhancer is declared for {}/{}; using raw prompt.",
                        req.package, req.entrypoint
                    );
                    if req.hard_fail {
                        return Err(Error::new(Kind::Unavailable, "official_enhancer_missing", msg));
                    }
                    return Ok(EnhanceOutcome::Skipped { note: msg });
                };

                let has_images = !images.is_empty();
                let Some(checkpoint) = resolve_official_checkpoint(
                    req.package,
                    &cfg,
                    req.callable,
                    req.made,
                    has_images,
                ) else {
                    let msg = format!(
                        "Official prompt enhancer slot is unavailable for {}/{}; using raw prompt.",
                        req.package, req.entrypoint
                    );
                    if req.hard_fail {
                        return Err(Error::new(Kind::Unavailable, "official_enhancer_slot_missing", msg));
                    }
                    return Ok(EnhanceOutcome::Skipped { note: msg });
                };

                let loras = resolve_official_loras(&cfg, req.callable, req.made);
                let (system, user) = format_official_prompts(&cfg, req.canonical, has_images);
                let official_sig = guide_sha256(&format!("{}|{checkpoint}|{system}", cfg.target));
                let cache_key = req.canonical.cache_key(req.model_target, req.mode, &official_sig);
                let label = if cfg.label.trim().is_empty() {
                    "Official".to_owned()
                } else {
                    cfg.label.clone()
                };
                let backend = match VlmBackend::resolve_with(
                    api,
                    req.project_id,
                    req.on,
                    req.hub,
                    req.agreed,
                ) {
                    Ok(backend) => backend.with_override(cfg.target.clone(), checkpoint.clone(), loras),
                    Err(err) => {
                        if req.hard_fail {
                            return Err(err);
                        }
                        return Ok(EnhanceOutcome::Skipped {
                            note: format!(
                                "Prompt enhancement ({label}) skipped ({}); using raw prompt.",
                                err.message
                            ),
                        });
                    }
                };
                let chat_req = ChatRequest {
                    system,
                    user,
                    plain: true,
                    images,
                    max_edge: Some(ENHANCE_IMAGE_MAX_EDGE),
                    max_tokens: if has_images {
                        cfg.edit_max_tokens.unwrap_or(cfg.max_tokens)
                    } else {
                        cfg.max_tokens
                    },
                    temperature: if has_images {
                        cfg.edit_temperature.unwrap_or(cfg.temperature)
                    } else {
                        cfg.temperature
                    },
                    top_p: cfg.top_p,
                    top_k: cfg.top_k.and_then(|k| i32::try_from(k).ok()),
                    presence_penalty: if has_images {
                        cfg.edit_presence_penalty.or(cfg.presence_penalty)
                    } else {
                        cfg.presence_penalty
                    },
                    thinking: cfg.thinking.unwrap_or(false),
                    stop: cfg.stop.clone(),
                    priority,
                    allow_rent,
                    cancel: req.cancel,
                };
                let unwrap_cfg = cfg.unwrap.clone();
                self.enhance_with(
                    cache_key,
                    req.canonical,
                    EnhancerMode::Official,
                    label,
                    checkpoint,
                    req.force,
                    req.hard_fail,
                    || async move {
                        let done = vlm::complete_chat_detailed(&backend, chat_req).await?;
                        check_completion_not_truncated(&done)?;
                        if ::api::think::has_unclosed_think_block(&done.raw_text) {
                            return Err(Error::new(
                                Kind::Unavailable,
                                "enhance_invalid",
                                "enhancer returned an unclosed <think> block",
                            ));
                        }
                        Ok(unwrap_native_output(&unwrap_cfg, &done.raw_text))
                    },
                )
                .await
            }
        }
    }
}

/// Layer 1: Deterministically compiles a project box's Cozy canvas prompt (`<Edit:Photo>`,
/// `<Woman1>`, `<text_box>`) into a project-agnostic [`CanonicalPrompt`] using `project::binder`
/// and the target model manifest's declared reference label format.
pub(crate) fn compile_project_prompt(
    call: &binder::Call<'_>,
) -> Result<Option<CanonicalPrompt>, Error> {
    let Some(primary_field) = binder::primary_prompt_field(call.callable) else {
        return Ok(None);
    };
    let mut raw_call = *call;
    raw_call.enhanced = None;
    let bound = binder::bind(&raw_call)?;

    let mut request_map = call.fields.clone();
    for (k, v) in &bound.payload {
        request_map.insert(k.clone(), v.clone());
    }
    let request_ctx = Value::Object(request_map);

    let field_spec = call
        .callable
        .request
        .fields
        .iter()
        .find(|f| f.name == primary_field);

    let (prompt_text, mut media) = match bound.payload.get(primary_field) {
        Some(Value::Object(obj)) => {
            let text = obj
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim()
                .to_owned();
            if text.is_empty() {
                return Ok(None);
            }
            let refs = obj
                .get("references")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let prompt_spec = field_spec.and_then(|f| match f.ty.plain() {
                Type::Prompt(spec) => Some(spec),
                _ => None,
            });
            let mut items = Vec::with_capacity(refs.len());
            for (idx, r) in refs.iter().enumerate() {
                let key = r.get("key").and_then(Value::as_str).unwrap_or_default();
                let role = r
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("reference")
                    .to_owned();
                let kind = r
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("image")
                    .to_owned();
                let asset = r
                    .get("file")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let description = r
                    .get("description")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
                let label = match prompt_spec {
                    Some(spec) => binder::render_label(
                        spec,
                        &call.callable.request,
                        &request_ctx,
                        refs,
                        idx,
                        key,
                        false,
                    ),
                    None => format!("<{key}>"),
                };
                items.push(CanonicalMedia {
                    slot: idx + 1,
                    role,
                    kind,
                    label,
                    asset,
                    description,
                });
            }
            (text, items)
        }
        Some(Value::String(text)) => {
            let trimmed = text.trim().to_owned();
            if trimmed.is_empty() {
                return Ok(None);
            }
            (trimmed, Vec::new())
        }
        _ => return Ok(None),
    };

    // An edit plate is bound separately from prompt mentions. Give the rewriter
    // its role and identity without inventing a numbered video reference or
    // changing any image labels. Only images are attached to the vision model.
    // A trimmed plate isn't cut yet, so its clip and range say which it is.
    let mut edit_mode = None;
    let plate = bound.payload.get("plate").and_then(|plate| plate.as_str().or_else(|| plate.get("file")?.as_str()));
    let plate = plate.and_then(|file| match file.strip_prefix(binder::CUT) {
        Some(n) => bound.cuts.get(n.parse::<usize>().ok()?).map(|cut| format!("{} {}", cut.source, cut.range)),
        None => file.starts_with("sha256:").then(|| file.to_owned()),
    });
    if let Some(asset) = plate {
        edit_mode = request_ctx.get("edit").and_then(Value::as_str).map(str::to_owned);
        for m in &mut media {
            m.slot += 1;
        }
        media.insert(0, CanonicalMedia {
            slot: 1,
            role: "edit".into(),
            kind: "video".into(),
            label: String::new(),
            asset,
            description: None,
        });
    }

    // Include explicit first_frame / last_frame image slots when present (e.g. I2V/FL2V)
    // with an empty label so Qwen-4 sees the conditioning frames without inventing fake tags.
    for slot_role in ["first_frame", "last_frame"] {
        if let Some(val) = bound.payload.get(slot_role) {
            let asset = val
                .as_str()
                .or_else(|| val.get("file").and_then(Value::as_str))
                .unwrap_or_default();
            if asset.starts_with("sha256:") && !media.iter().any(|m| m.asset == asset && m.role == slot_role) {
                let slot = media.len() + 1;
                media.push(CanonicalMedia {
                    slot,
                    role: slot_role.to_owned(),
                    kind: "image".to_owned(),
                    label: String::new(),
                    asset: asset.to_owned(),
                    description: None,
                });
            }
        }
    }

    let negative_prompt = bound
        .payload
        .get("negative_prompt")
        .or_else(|| call.fields.get("negative_prompt"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let aspect_ratio = bound
        .payload
        .get("aspect_ratio")
        .or_else(|| call.fields.get("aspect_ratio"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    Ok(Some(CanonicalPrompt {
        prompt: prompt_text,
        media,
        edit_mode,
        negative_prompt,
        aspect_ratio,
    }))
}

fn slot_override_ref(made: &Map<String, Value>, slot_leaf: &str) -> Option<String> {
    let models = made.get("models")?.as_object()?;
    for (k, v) in models {
        if ::api::model_ref::slot_leaf(k).eq_ignore_ascii_case(slot_leaf) {
            let raw = v
                .as_str()
                .or_else(|| v.get("ref").and_then(Value::as_str))
                .map(str::trim)
                .filter(|s| !s.is_empty());
            if let Some(found) = raw {
                return Some(found.to_owned());
            }
        }
    }
    None
}

fn check_completion_not_truncated(completion: &vlm::ChatCompletion) -> Result<(), Error> {
    if let Some(reason) = completion.finish_reason.as_deref()
        && (reason.eq_ignore_ascii_case("length") || reason.eq_ignore_ascii_case("capacity"))
    {
        return Err(Error::new(
            Kind::Unavailable,
            "enhance_truncated",
            format!("enhancer hit token limit (finish_reason={reason})"),
        ));
    }
    Ok(())
}

fn append_slot_components(
    pkg: &str,
    slot: Option<&Slot>,
    slot_leaf: &str,
    checkpoint: String,
) -> String {
    if !::api::model_ref::components(&checkpoint).1.is_empty() {
        return checkpoint;
    }
    let mut components: Vec<String> = slot
        .map(|s| {
            s.components
                .iter()
                .map(|c| c.trim().to_owned())
                .filter(|c| !c.is_empty())
                .collect()
        })
        .unwrap_or_default();
    if components.is_empty()
        && let Some(bp) = ::api::builtins::find(pkg)
    {
        for call in bp.interface().callables {
            if let Some(builtin_slot) = call.models.iter().find(|s| {
                ::api::model_ref::slot_leaf(&s.param).eq_ignore_ascii_case(slot_leaf)
                    || ::api::model_ref::slot_leaf(&s.path).eq_ignore_ascii_case(slot_leaf)
            }) && !builtin_slot.components.is_empty()
            {
                components = builtin_slot
                    .components
                    .iter()
                    .map(|c| c.trim().to_owned())
                    .filter(|c| !c.is_empty())
                    .collect();
                break;
            }
        }
    }
    if components.is_empty() || (components.len() == 1 && components[0] == "model") {
        return checkpoint;
    }
    format!("{checkpoint}:{}", components.join(","))
}

fn resolve_official_checkpoint(
    pkg: &str,
    cfg: &NativeRewriterConfig,
    callable: &Callable,
    made: &Map<String, Value>,
    has_images: bool,
) -> Option<String> {
    for want in cfg.slots_for(has_images) {
        let slot = callable.models.iter().find(|s| {
            ::api::model_ref::slot_leaf(&s.param).eq_ignore_ascii_case(want)
                || ::api::model_ref::slot_leaf(&s.path).eq_ignore_ascii_case(want)
        });
        if let Some(overridden) = slot_override_ref(made, want) {
            return Some(append_slot_components(pkg, slot, want, overridden));
        }
        if let Some(default_ref) = slot
            .and_then(|s| s.default.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(append_slot_components(
                pkg,
                slot,
                want,
                default_ref.to_owned(),
            ));
        }
    }
    None
}

fn resolve_official_loras(
    cfg: &NativeRewriterConfig,
    callable: &Callable,
    made: &Map<String, Value>,
) -> Vec<String> {
    let Some(lora_slot) = cfg.lora_slot.as_deref() else {
        return Vec::new();
    };
    if let Some(overridden) = slot_override_ref(made, lora_slot) {
        return vec![overridden];
    }
    callable
        .models
        .iter()
        .find(|s| ::api::model_ref::slot_leaf(&s.param).eq_ignore_ascii_case(lora_slot))
        .and_then(|s| s.default.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| vec![s.to_owned()])
        .unwrap_or_default()
}

fn format_official_prompts(
    cfg: &NativeRewriterConfig,
    canonical: &CanonicalPrompt,
    has_images: bool,
) -> (String, String) {
    let system = if has_images {
        cfg.system_i2i.clone().unwrap_or_default()
    } else {
        cfg.system_t2i.clone().unwrap_or_default()
    };
    let fmt = if has_images {
        &cfg.user_i2i
    } else {
        &cfg.user_t2i
    };
    let draft = canonical.prompt.as_str();
    let user = match fmt {
        NativeUserFormatConfig::Default | NativeUserFormatConfig::PlainDraft => draft.to_owned(),
        NativeUserFormatConfig::Template {
            template,
            default_aspect_ratio,
        } => {
            let ar = canonical
                .aspect_ratio
                .as_deref()
                .or(default_aspect_ratio.as_deref())
                .unwrap_or("1:1");
            template
                .replace("{draft}", draft)
                .replace("{aspect_ratio}", ar)
        }
        NativeUserFormatConfig::OptionalAspectPrefix { prefix, sep } => match &canonical.aspect_ratio {
            Some(ar) => format!("{prefix}{ar}{sep}{draft}"),
            None => draft.to_owned(),
        },
        NativeUserFormatConfig::MediaHeaderPrefix { item_template } => {
            let mut lines: Vec<String> = canonical
                .media
                .iter()
                .filter(|m| m.kind.eq_ignore_ascii_case("image"))
                .map(|m| item_template.replace("{n}", &m.slot.to_string()))
                .collect();
            lines.push(draft.to_owned());
            lines.join("\n")
        }
        NativeUserFormatConfig::ReferenceAspectRatiosPrefix {
            header,
            item_template,
            separator,
            body_template,
        } => {
            let body = body_template.replace("{draft}", draft);
            let count = canonical
                .media
                .iter()
                .filter(|m| m.kind.eq_ignore_ascii_case("image"))
                .count();
            if count == 0 {
                body
            } else {
                let items: Vec<String> = (1..=count)
                    .map(|n| {
                        item_template
                            .replace("{n}", &n.to_string())
                            .replace("{ratio}", canonical.aspect_ratio.as_deref().unwrap_or("1:1"))
                    })
                    .collect();
                format!("{header}\n{}{separator}{body}", items.join("\n"))
            }
        }
    };
    (system, user)
}

/// Unwraps structured output envelopes emitted by official native prompt enhancers.
pub(crate) fn unwrap_native_output(cfg: &NativeOutputUnwrapConfig, raw: &str) -> String {
    let cleaned = ::api::think::strip_think_blocks(raw);
    let trimmed = cleaned.trim();
    match cfg {
        NativeOutputUnwrapConfig::None => trimmed.to_owned(),
        NativeOutputUnwrapConfig::StripTagPairs { open, close } => {
            if let Some(start) = trimmed.find(open.as_str()) {
                let after = &trimmed[start + open.len()..];
                if let Some(end) = after.find(close.as_str()) {
                    return after[..end].trim().to_owned();
                }
            }
            trimmed.to_owned()
        }
        NativeOutputUnwrapConfig::JsonField { keys } => {
            extract_json_string_field(trimmed, keys).unwrap_or_else(|| trimmed.to_owned())
        }
        NativeOutputUnwrapConfig::LastJsonObject { prompt_keys, .. } => {
            extract_last_json_string_field(trimmed, prompt_keys)
                .unwrap_or_else(|| trimmed.to_owned())
        }
    }
}

fn extract_json_string_field(text: &str, keys: &[String]) -> Option<String> {
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(text) {
        return first_non_empty_string(&map, keys);
    }
    extract_last_json_string_field(text, keys)
}

fn extract_last_json_string_field(text: &str, keys: &[String]) -> Option<String> {
    let mut best = None;
    for (idx, ch) in text.char_indices() {
        if ch != '{' {
            continue;
        }
        let mut de = serde_json::Deserializer::from_str(&text[idx..]).into_iter::<Value>();
        if let Some(Ok(Value::Object(map))) = de.next()
            && let Some(found) = first_non_empty_string(&map, keys)
        {
            best = Some(found);
        }
    }
    best
}

fn first_non_empty_string(map: &Map<String, Value>, keys: &[String]) -> Option<String> {
    for key in keys {
        if let Some(s) = map.get(key).and_then(Value::as_str).map(str::trim)
            && !s.is_empty()
        {
            return Some(s.to_owned());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    fn sample_canonical() -> CanonicalPrompt {
        CanonicalPrompt {
            prompt: "Edit <Picture 1> swap person-1 with <Picture 2> and person-2 with <Picture 3>"
                .into(),
            media: vec![
                CanonicalMedia {
                    slot: 1,
                    role: "edit".into(),
                    kind: "image".into(),
                    label: "<Picture 1>".into(),
                    asset: "sha256:1111".into(),
                    description: None,
                },
                CanonicalMedia {
                    slot: 2,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<Picture 2>".into(),
                    asset: "sha256:2222".into(),
                    description: None,
                },
                CanonicalMedia {
                    slot: 3,
                    role: "reference".into(),
                    kind: "image".into(),
                    label: "<Picture 3>".into(),
                    asset: "sha256:3333".into(),
                    description: None,
                },
            ],
            negative_prompt: None,
            edit_mode: None,
            aspect_ratio: Some("16:9".into()),
        }
    }

    #[tokio::test]
    async fn memoization_hits_on_repeat_and_invalidates_on_prompt_media_model_or_mode_change() {
        async fn run(
            svc: &EnhancerService,
            c: &CanonicalPrompt,
            target: &str,
            mode: EnhancerMode,
            guide: &str,
            calls: &Arc<AtomicUsize>,
        ) -> EnhanceOutcome {
            let calls = calls.clone();
            let key = c.cache_key(target, mode, guide);
            svc.enhance_with(
                key,
                c,
                mode,
                mode.label().to_owned(),
                "openuncensored/qwen4-35b-a3b-uncensored@0.2.0".into(),
                false,
                false,
                || async move {
                    let n = calls.fetch_add(1, Ordering::SeqCst) + 1;
                    Ok(format!(
                        "<think>step {n}</think>The photo in <Picture 1> is <Subject 1>, \
                         <Picture 2> is <Subject 2>, and <Picture 3> is <Subject 3> (pass {n})."
                    ))
                },
            )
            .await
            .unwrap()
        }

        let svc = EnhancerService::default();
        let canonical = sample_canonical();
        let guide = guide_sha256("# Guide v1");
        let calls = Arc::new(AtomicUsize::new(0));

        // First call computes; second identical call hits cache with 0 ms and zero extra LLM call.
        let first = run(&svc, &canonical, "minimax-h3-image/generate", EnhancerMode::Qwen4, &guide, &calls).await;
        let second = run(&svc, &canonical, "minimax-h3-image/generate", EnhancerMode::Qwen4, &guide, &calls).await;
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        match (&first, &second) {
            (EnhanceOutcome::Enhanced(a), EnhanceOutcome::Enhanced(b)) => {
                assert!(!a.reused);
                assert!(b.reused);
                assert_eq!(b.timing_ms, 0);
                assert_eq!(a.prompt, b.prompt);
            }
            other => panic!("expected Enhanced hit, got {other:?}"),
        }

        // Prompt change invalidates cache.
        let mut changed_prompt = canonical.clone();
        changed_prompt.prompt.push_str(" in rain");
        let _ = run(&svc, &changed_prompt, "minimax-h3-image/generate", EnhancerMode::Qwen4, &guide, &calls).await;
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        // Media digest change invalidates cache.
        let mut changed_media = canonical.clone();
        changed_media.media[0].asset = "sha256:9999".into();
        let _ = run(&svc, &changed_media, "minimax-h3-image/generate", EnhancerMode::Qwen4, &guide, &calls).await;
        assert_eq!(calls.load(Ordering::SeqCst), 3);

        // Model target change invalidates cache.
        let _ = run(&svc, &canonical, "p-h3-image/generate", EnhancerMode::Qwen4, &guide, &calls).await;
        assert_eq!(calls.load(Ordering::SeqCst), 4);

        // Enhancer mode change invalidates cache.
        let _ = run(&svc, &canonical, "minimax-h3-image/generate", EnhancerMode::Official, &guide, &calls).await;
        assert_eq!(calls.load(Ordering::SeqCst), 5);

        // Off mode never calls LLM.
        let off = run(&svc, &canonical, "minimax-h3-image/generate", EnhancerMode::Off, &guide, &calls).await;
        assert_eq!(off, EnhanceOutcome::Off);
        assert_eq!(calls.load(Ordering::SeqCst), 5);
    }

    #[tokio::test]
    async fn graceful_fallback_skips_cleanly_when_enhancer_unavailable_or_invalid() {
        let svc = EnhancerService::default();
        let canonical = sample_canonical();
        let key = canonical.cache_key("minimax-h3-image/generate", EnhancerMode::Qwen4, "g");

        // Unavailable / OOM backend returns Skipped with brief note (never fails render).
        let skipped = svc
            .enhance_with(
                key.clone(),
                &canonical,
                EnhancerMode::Qwen4,
                "Qwen-4".into(),
                String::new(),
                false,
                false,
                || async {
                    Err(Error::new(
                        Kind::Unavailable,
                        "no_machine",
                        "no GPU machine available for qwen4/ask",
                    ))
                },
            )
            .await
            .expect("soft fallback must not error");
        match skipped {
            EnhanceOutcome::Skipped { note } => {
                assert!(note.contains("skipped"));
                assert!(note.contains("using raw prompt"));
            }
            other => panic!("expected Skipped, got {other:?}"),
        }

        // Dropped <Picture 3> output also skips cleanly and does not poison cache.
        let rejected = svc
            .enhance_with(
                key.clone(),
                &canonical,
                EnhancerMode::Qwen4,
                "Qwen-4".into(),
                String::new(),
                false,
                false,
                || async { Ok("Edit <Picture 1> with <Picture 2> only.".to_owned()) },
            )
            .await
            .expect("validation rejection must fall back softly");
        match rejected {
            EnhanceOutcome::Skipped { note } => {
                assert!(note.contains("<Picture 3>"));
            }
            other => panic!("expected Skipped, got {other:?}"),
        }

        // Subsequent healthy call succeeds cleanly because failed attempts were not cached.
        let ok = svc
            .enhance_with(
                key,
                &canonical,
                EnhancerMode::Qwen4,
                "Qwen-4".into(),
                "ckpt".into(),
                false,
                false,
                || async {
                    Ok("Edit <Picture 1> with <Picture 2> and <Picture 3>.".to_owned())
                },
            )
            .await
            .unwrap();
        assert!(matches!(ok, EnhanceOutcome::Enhanced(_)));
    }

    #[tokio::test]
    async fn concurrent_in_flight_calls_coalesce_to_one_llm_invocation() {
        let svc = Arc::new(EnhancerService::default());
        let canonical = sample_canonical();
        let key = canonical.cache_key("minimax-h3-image/generate", EnhancerMode::Qwen4, "g");
        let calls = Arc::new(AtomicUsize::new(0));
        let gate = Arc::new(tokio::sync::Notify::new());
        let started = Arc::new(tokio::sync::Notify::new());

        let svc1 = svc.clone();
        let c1 = canonical.clone();
        let k1 = key.clone();
        let calls1 = calls.clone();
        let gate1 = gate.clone();
        let started1 = started.clone();
        let first = tokio::spawn(async move {
            svc1.enhance_with(
                k1,
                &c1,
                EnhancerMode::Qwen4,
                "Qwen-4".into(),
                "ckpt".into(),
                false,
                false,
                || async move {
                    calls1.fetch_add(1, Ordering::SeqCst);
                    started1.notify_one();
                    gate1.notified().await;
                    Ok("Edit <Picture 1> with <Picture 2> and <Picture 3>.".to_owned())
                },
            )
            .await
            .unwrap()
        });

        started.notified().await;

        let svc2 = svc.clone();
        let c2 = canonical.clone();
        let calls2 = calls.clone();
        let second = tokio::spawn(async move {
            svc2.enhance_with(
                key,
                &c2,
                EnhancerMode::Qwen4,
                "Qwen-4".into(),
                "ckpt".into(),
                false,
                false,
                || async move {
                    calls2.fetch_add(1, Ordering::SeqCst);
                    Ok("should never execute".to_owned())
                },
            )
            .await
            .unwrap()
        });

        // Give the second task a turn to register on the in-flight watch channel.
        tokio::task::yield_now().await;
        gate.notify_one();

        let (r1, r2) = tokio::join!(first, second);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        match (r1.unwrap(), r2.unwrap()) {
            (EnhanceOutcome::Enhanced(a), EnhanceOutcome::Enhanced(b)) => {
                assert_eq!(a.prompt, b.prompt);
                assert!(b.reused);
            }
            other => panic!("expected both callers to receive Enhanced, got {other:?}"),
        }
    }

    #[test]
    fn unwrap_native_output_handles_json_and_tags() {
        let json_cfg = NativeOutputUnwrapConfig::JsonField {
            keys: vec!["expanded_caption".into(), "prompt".into()],
        };
        assert_eq!(
            unwrap_native_output(
                &json_cfg,
                "<think>plan</think>{\"expanded_caption\":\"Crisp scene.\"}"
            ),
            "Crisp scene."
        );

        let last_cfg = NativeOutputUnwrapConfig::LastJsonObject {
            prompt_keys: vec!["rewritten_prompt".into()],
            aspect_key: Some("wh_ratio".into()),
            ratio_follow_key: None,
        };
        assert_eq!(
            unwrap_native_output(
                &last_cfg,
                "draft {\"rewritten_prompt\":\"old\"}\n{\"rewritten_prompt\":\"final\"}"
            ),
            "final"
        );
    }

    #[test]
    fn resolve_official_checkpoint_appends_ph3_prompt_upsampler_component() {
        let resolve = |pkg: &str, ep: &str, made: &Map<String, Value>, has_images: bool| {
            let iface = ::api::builtins::find(pkg).expect("builtin").interface();
            let call = iface.callables.iter().find(|c| c.name == ep).expect("callable");
            let cfg = ::api::calcifer::tool::resolve_native_rewriter_config(pkg, Some(&iface), ep)
                .expect("native rewriter config");
            resolve_official_checkpoint(pkg, &cfg, call, made, has_images)
        };
        let empty = Map::new();

        for has_images in [false, true] {
            let ckpt = resolve("p-h3-image", "generate", &empty, has_images).expect("ph3 ckpt");
            assert_eq!(ckpt, "prunaai/p-h3-image@0.2.1:prompt_upsampler");
            let wired = ::api::choices::wire(&[::api::choices::Choice {
                slot: "model".into(), reference: Some(ckpt), adapters: Vec::new(),
            }])
            .expect("wire ph3 upsampler ref");
            assert_eq!((wired[0].model.as_str(), wired[0].release.as_str()), ("prunaai/p-h3-image", "0.2.1"));
            assert_eq!(wired[0].components, vec!["prompt_upsampler".to_owned()]);
        }

        // Unqualified override inherits `:prompt_upsampler`; already-qualified override is kept as-is.
        let mut unqualified = Map::new();
        unqualified.insert("models".into(), serde_json::json!({"expander": "prunaai/p-h3-image@0.2.2"}));
        assert_eq!(resolve("p-h3-image", "generate", &unqualified, false).as_deref(), Some("prunaai/p-h3-image@0.2.2:prompt_upsampler"));
        let mut qualified = Map::new();
        qualified.insert("models".into(), serde_json::json!({"expander": "prunaai/p-h3-image@0.2.2:prompt_upsampler"}));
        assert_eq!(resolve("p-h3-image", "generate", &qualified, false).as_deref(), Some("prunaai/p-h3-image@0.2.2:prompt_upsampler"));

        // Standalone upsampler checkpoints (`components: ["model"]`) stay unqualified.
        assert_eq!(
            resolve("flux.3-klein", "image", &empty, false).as_deref(),
            Some("black-forest-labs/flux-3-klein-upsampler@0.2.0")
        );
    }

    #[tokio::test]
    async fn truncated_length_completion_is_rejected_and_falls_back_softly() {
        let svc = EnhancerService::default();
        let canonical = sample_canonical();
        let key = canonical.cache_key("minimax-h3-image/generate", EnhancerMode::Qwen4, "g");

        // Reproduces `mmh3i_e3_same_person`: labels survived, but `finish_reason == "length"` truncated mid-sentence.
        let truncated = vlm::ChatCompletion {
            raw_text: "Edit <Picture 1> with <Picture 2> and <Picture 3>. The target".into(),
            finish_reason: Some("length".into()),
        };
        assert!(check_completion_not_truncated(&truncated).is_err());

        let skipped = svc
            .enhance_with(key.clone(), &canonical, EnhancerMode::Qwen4, "Qwen-4".into(), "ckpt".into(), false, false, || async move {
                check_completion_not_truncated(&truncated)?;
                Ok(truncated.raw_text)
            })
            .await
            .expect("truncated completion must fall back softly");
        assert!(matches!(skipped, EnhanceOutcome::Skipped { ref note } if note.contains("finish_reason=length")));

        let complete = vlm::ChatCompletion {
            raw_text: "Edit <Picture 1> with <Picture 2> and <Picture 3> in warm afternoon light.".into(),
            finish_reason: Some("stop".into()),
        };
        assert!(check_completion_not_truncated(&complete).is_ok());
        let ok = svc
            .enhance_with(key, &canonical, EnhancerMode::Qwen4, "Qwen-4".into(), "ckpt".into(), false, false, || async move {
                check_completion_not_truncated(&complete)?;
                Ok(complete.raw_text)
            })
            .await
            .unwrap();
        assert!(matches!(ok, EnhanceOutcome::Enhanced(_)));
    }
}
