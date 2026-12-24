//! Stock llama.cpp as a yardstick: a `llama-server` the caller runs on the same GGUF. Nothing of it is in the product.
//!
//! `cozy` doesn't say its tokens' scores, so llama.cpp scores them: it is walked along our own answer, and at each token says how
//! far ours is below the one it would have picked. Two right engines differ only where two tokens were nearly tied.
use std::fmt::Write as _;

use futures_util::StreamExt as _;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    content::Message,
    drive::{Reply, data_url, http},
    report::{Report, Turn},
};
use crate::harness::JourneyError;

/// Tokens whose log-probabilities are this close are nearly tied: the likelier one is at most 1.65 times as likely.
pub(super) const NEARLY_TIED: f64 = 0.5;
/// What check 1 says until its answers are scored.
pub(super) const UNSCORED: &str = "Agreement with stock llama.cpp is part of this check: without --llama-url (or --score later) it isn't shown.";
/// How many of its likeliest tokens llama.cpp names at each place.
const NAMED: usize = 40;

/// Where our answer took another token than llama.cpp's first choice.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Step {
    /// Its place in the answer, in bytes.
    pub(super) at: usize,
    pub(super) ours: String,
    pub(super) theirs: String,
    /// How far ours is below theirs in log-probability; None when it isn't among the likeliest 40.
    pub(super) gap: Option<f64>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Score {
    /// The prompt's length by llama.cpp's own template and tokenizer.
    pub(super) prompt_tokens: usize,
    pub(super) our_prompt_tokens: u64,
    /// Tokens of our answer that were scored, and where they weren't llama.cpp's first choice.
    pub(super) scored: usize,
    pub(super) steps: Vec<Step>,
    /// The same for the other answer to this turn.
    pub(super) other_steps: Vec<Step>,
    /// What llama.cpp says of the pictures. It scales them its own way, so its words are to be read beside ours, not scored.
    pub(super) told: Option<String>,
    /// Why some of the answer wasn't scored.
    pub(super) unscored: Option<String>,
}

impl Score {
    pub(super) fn wrong(&self) -> Vec<String> {
        let mut wrong = vec![];
        if self.told.is_none() && self.prompt_tokens as u64 != self.our_prompt_tokens {
            wrong.push(format!("the prompt is {} tokens here and {} in llama.cpp: the template or tokenizer differs", self.our_prompt_tokens, self.prompt_tokens));
        }
        for step in self.steps.iter().chain(&self.other_steps) {
            if step.gap.is_none_or(|gap| gap > NEARLY_TIED) {
                let by = step.gap.map_or_else(
                    || format!("not among its {NAMED} likeliest"),
                    |gap| format!("{gap:.2} below it"),
                );
                wrong.push(format!(
                    "at byte {} it says {:?} where llama.cpp says {:?}: {by}",
                    step.at, step.ours, step.theirs
                ));
            }
        }
        wrong.extend(self.unscored.clone());
        wrong
    }

    /// How far apart llama.cpp puts the two words where the answers, alike for `alike` bytes, part.
    fn parting(&self, alike: usize) -> Option<f64> {
        let parts = |of: &[Step], than: &[Step]| {
            let only = |step: &&Step| {
                !than
                    .iter()
                    .any(|s| (s.at, &s.ours) == (step.at, &step.ours))
            };
            of.iter()
                .filter(only)
                .find(|step| step.at + step.ours.len() >= alike)
                .cloned()
        };
        let (a, b) = (
            parts(&self.steps, &self.other_steps),
            parts(&self.other_steps, &self.steps),
        );
        let at = a.iter().chain(&b).map(|step| step.at).min()?;
        // The one with no step there is llama.cpp's own choice.
        let below = |step: Option<Step>| step.filter(|s| s.at == at).map_or(Some(0.0), |s| s.gap);
        Some((below(a)? - below(b)?).abs())
    }

    pub(super) fn lay_out(&self, out: &mut String) -> std::fmt::Result {
        if let Some(told) = &self.told {
            return writeln!(out, "llama.cpp, shown the same pictures, says: {told}\n");
        }
        let worst = self
            .steps
            .iter()
            .chain(&self.other_steps)
            .filter_map(|step| step.gap)
            .fold(0.0, f64::max);
        writeln!(
            out,
            "llama.cpp scored {} tokens: {} were not its first choice, the furthest {worst:.3} below it.\n",
            self.scored,
            self.steps.len()
        )
    }
}

pub(super) struct Llama {
    http: reqwest::Client,
    url: String,
    sees: bool,
    /// The token that ends a turn.
    end: u64,
    slots: usize,
}

impl Llama {
    pub(super) async fn open(url: &str) -> Result<(Self, String), JourneyError> {
        let mut llama = Self {
            http: reqwest::Client::new(),
            url: url.trim_end_matches('/').to_owned(),
            sees: false,
            end: 0,
            slots: 1,
        };
        let props: Value = answer(llama.http.get(format!("{}/props", llama.url))).await?;
        llama.sees = props
            .pointer("/modalities/vision")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        llama.slots = props["total_slots"].as_u64().unwrap_or(1).max(1) as usize;
        let end = llama.tokens("<|im_end|>", true).await?;
        let [end] = end[..] else {
            return Err(JourneyError::Assertion(format!(
                "llama-server's model has no single <|im_end|> token: {end:?}"
            )));
        };
        llama.end = end;
        let said = |key: &str| props[key].as_str().unwrap_or("unknown").to_owned();
        let file = said("model_path");
        Ok((
            llama,
            format!(
                "{} · {}",
                said("build_info"),
                file.rsplit('/').next().unwrap_or(&file)
            ),
        ))
    }

    async fn post(&self, path: &str, body: &Value) -> Result<Value, JourneyError> {
        answer(self.http.post(format!("{}{path}", self.url)).json(body)).await
    }

    /// `text` in tokens; `special` when it writes tokens such as `<|im_end|>` out.
    async fn tokens(&self, text: &str, special: bool) -> Result<Vec<u64>, JourneyError> {
        let said = self
            .post(
                "/tokenize",
                &json!({"content": text, "add_special": false, "parse_special": special}),
            )
            .await?;
        Ok(said["tokens"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_u64)
            .collect())
    }

    /// The conversation as its GGUF's own template writes it, in tokens.
    async fn prompt(&self, turn: &Turn) -> Result<Vec<u64>, JourneyError> {
        let messages: Vec<Value> = turn
            .messages
            .iter()
            .map(|message| json!({"role": message.role, "content": message.text}))
            .collect();
        let said = self.post("/apply-template", &json!({"messages": messages, "chat_template_kwargs": {"enable_thinking": turn.thinking}})).await?;
        self.tokens(said["prompt"].as_str().unwrap_or_default(), true)
            .await
    }

    pub(super) async fn score(
        &self,
        turn: &Turn,
        reply: &Reply,
        other: Option<(&str, &str)>,
    ) -> Result<Score, JourneyError> {
        let mut score = Score {
            our_prompt_tokens: reply.prompt_tokens,
            ..Score::default()
        };
        if turn
            .messages
            .iter()
            .any(|message| !message.pictures.is_empty())
        {
            score.told = Some(if self.sees {
                self.look(turn).await?
            } else {
                "nothing: llama-server was started without --mmproj".into()
            });
            return Ok(score);
        }
        let prompt = self.prompt(turn).await?;
        score.prompt_tokens = prompt.len();
        // What was thought isn't in the prompt the answer follows, so an answer after thinking can't be walked.
        if !reply.thinking.is_empty() {
            return Ok(score);
        }
        let ours = self.walk(&prompt, &reply.text, &reply.finish).await?;
        (score.scored, score.steps, score.unscored) = (ours.scored, ours.steps, ours.stopped);
        if let Some((text, finish)) = other {
            let theirs = self.walk(&prompt, text, finish).await?;
            score.other_steps = theirs.steps;
            score.unscored = score.unscored.or(theirs.stopped);
        }
        Ok(score)
    }

    /// Follows `text` after `prompt` on its own tokens: greedily, set back on ours wherever llama.cpp would have said another.
    async fn walk(&self, prompt: &[u64], text: &str, finish: &str) -> Result<Walk, JourneyError> {
        let mut walk = Walk::default();
        let mut ours = self.tokens(text, false).await?;
        // Cut off, an answer says nothing of what comes next.
        if finish == "stop" {
            ours.push(self.end);
        }
        let mut done = 0;
        while done < ours.len() {
            let tokens: Vec<u64> = prompt.iter().chain(&ours[..done]).copied().collect();
            let body = json!({
                "prompt": tokens, "n_predict": (ours.len() - done).min(1024), "temperature": 0, "n_probs": NAMED,
                "return_tokens": true, "cache_prompt": false, "stream": false,
            });
            let said = self.post("/completion", &body).await?;
            let made: Vec<u64> = said["tokens"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_u64)
                .collect();
            let same = made
                .iter()
                .zip(&ours[done..])
                .take_while(|(a, b)| a == b)
                .count();
            walk.scored += same;
            done += same;
            if done == ours.len() {
                break;
            }
            if made.len() == same && ours[done] == self.end && said["stop_type"] == "eos" {
                walk.scored += 1;
                break;
            }
            if made.len() == same && same > 0 && said["stop_type"] != "eos" {
                continue;
            }
            // An answer's text doesn't say which tokens spelled it: the same words cut another way are no other choice.
            if let Some((cut, length)) = self.recut(&made[same..], &ours[done..]).await? {
                ours.splice(done..done + length, made[same..same + cut].iter().copied());
                walk.scored += cut;
                done += cut;
                continue;
            }
            let at = self.spell(&ours[..done]).await?.len();
            let places: Vec<Place> = match &said["completion_probabilities"] {
                Value::Null => vec![],
                places => serde_json::from_value(places.clone())?,
            };
            // A character of several tokens is told once, at its last: one that differs inside it has no score of its own.
            let mut next = 0;
            let place = places.iter().find(|place| {
                next += made[next.min(made.len())..]
                    .iter()
                    .position(|id| *id == place.id)
                    .map_or(1, |last| last + 1);
                next > same
            });
            let Some(place) = place.filter(|place| made.get(same).is_none_or(|id| *id == place.id))
            else {
                // Asked again from that token on, it has one.
                if same > 0 {
                    continue;
                }
                walk.stopped = Some(format!(
                    "not compared from byte {at}: llama.cpp gave no scores there"
                ));
                return Ok(walk);
            };
            let named = place
                .top_logprobs
                .iter()
                .find(|named| named.id == ours[done]);
            let said = |id: u64, token: &str| {
                if id == self.end {
                    "the end".to_owned()
                } else {
                    token.to_owned()
                }
            };
            walk.steps.push(Step {
                at,
                ours: named.map_or_else(
                    || {
                        text[text.floor_char_boundary(at)..]
                            .chars()
                            .take(12)
                            .collect()
                    },
                    |named| said(named.id, &named.token),
                ),
                theirs: said(place.id, &place.token),
                gap: named.map(|named| place.logprob - named.logprob),
            });
            walk.scored += 1;
            done += 1;
        }
        Ok(walk)
    }

    /// How many of `theirs` spell just what how many of `ours` do, within a word's few tokens.
    async fn recut(
        &self,
        theirs: &[u64],
        ours: &[u64],
    ) -> Result<Option<(usize, usize)>, JourneyError> {
        const WORD: usize = 4;
        let mut spelled = vec![];
        for length in 1..=ours.len().min(WORD) {
            spelled.push(self.spell(&ours[..length]).await?);
        }
        for cut in 1..=theirs.len().min(WORD) {
            let said = self.spell(&theirs[..cut]).await?;
            if !spelled.last().is_some_and(|all| all.starts_with(&said)) {
                break;
            }
            // Half a character is told as U+FFFD, whichever half it is.
            if let Some(at) = spelled
                .iter()
                .position(|ours| *ours == said && !said.is_empty() && !said.contains('\u{fffd}'))
            {
                return Ok(Some((cut, at + 1)));
            }
        }
        Ok(None)
    }

    async fn spell(&self, tokens: &[u64]) -> Result<String, JourneyError> {
        let said = self.post("/detokenize", &json!({"tokens": tokens})).await?;
        Ok(said["content"].as_str().unwrap_or_default().to_owned())
    }

    async fn look(&self, turn: &Turn) -> Result<String, JourneyError> {
        let mut messages = vec![];
        for Message {
            role,
            text,
            pictures,
        } in &turn.messages
        {
            let mut content = vec![];
            for name in pictures {
                content.push(json!({"type": "image_url", "image_url": {"url": data_url(name)?}}));
            }
            content.push(json!({"type": "text", "text": text}));
            messages.push(json!({"role": role, "content": content}));
        }
        let body = json!({"messages": messages, "temperature": 0, "max_tokens": 400, "chat_template_kwargs": {"enable_thinking": turn.thinking}});
        let said = self.post("/v1/chat/completions", &body).await?;
        Ok(said
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned())
    }
}

#[derive(Default)]
struct Walk {
    scored: usize,
    steps: Vec<Step>,
    stopped: Option<String>,
}

#[derive(Deserialize)]
struct Place {
    id: u64,
    token: String,
    logprob: f64,
    #[serde(default)]
    top_logprobs: Vec<Named>,
}

#[derive(Deserialize)]
struct Named {
    id: u64,
    token: String,
    logprob: f64,
}

async fn answer(request: reqwest::RequestBuilder) -> Result<Value, JourneyError> {
    let answer = request.send().await.map_err(|e| http("llama-server", &e))?;
    let status = answer.status();
    let text = answer.text().await.map_err(|e| http("llama-server", &e))?;
    if !status.is_success() {
        return Err(JourneyError::Assertion(format!(
            "llama-server answered {status}: {text}"
        )));
    }
    Ok(serde_json::from_str(&text)?)
}

/// Has the llama-server at `url` score every answer in `report` that was kept for it.
pub(super) async fn score(report: &mut Report, url: &str) -> Result<(), JourneyError> {
    let (llama, about) = Llama::open(url).await?;
    report.llama = Some(about);
    // As many at once as the server has slots.
    for check in &mut report.checks {
        let number = check.number;
        let scored: Vec<_> = futures_util::stream::iter(&mut check.answers)
            .map(|answer| {
                let llama = &llama;
                async move {
                    let Some(turn) = &answer.turn else {
                        return Ok(());
                    };
                    let other = answer
                        .other
                        .as_ref()
                        .map(|other| (other.text.as_str(), other.finish.as_str()));
                    let score = llama.score(turn, &answer.reply, other).await?;
                    eprintln!(
                        "cozy-journeys chat: llama.cpp scored {} of check {number}",
                        answer.id
                    );
                    answer.score = Some(score);
                    Ok::<_, JourneyError>(())
                }
            })
            .buffer_unordered(llama.slots)
            .collect()
            .await;
        scored.into_iter().collect::<Result<Vec<()>, _>>()?;
        let (mut apart, mut partings) = (0, vec![]);
        for answer in &check.answers {
            if let (Some(score), Some(other)) = (&answer.score, &answer.other) {
                apart += 1;
                let bytes = answer.reply.text.bytes().zip(other.text.bytes());
                partings.extend(score.parting(bytes.take_while(|(a, b)| a == b).count()));
            }
        }
        partings.sort_by(f64::total_cmp);
        if let Some(most) = partings.last() {
            check.number("answers worded differently", apart);
            check.number(
                "llama.cpp's gap where they part, median and most",
                format!("{:.3}, {most:.3}", partings[partings.len() / 2]),
            );
        }
        check.notes.retain(|note| note != UNSCORED);
        check.settle();
    }
    Ok(())
}
