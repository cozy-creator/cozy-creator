//! The suite's report: `chat.json`, and `chat.md` to be read by a person.
use std::{fmt::Write as _, path::Path};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::{content::Message, drive::Reply, llama::Score};
use crate::harness::JourneyError;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Verdict {
    Pass,
    /// Something is wrong, or couldn't be shown to be right.
    #[default]
    Fail,
    /// This build can't be asked it.
    Blocked,
}

/// The same turn answered another way, where the words differ.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Other {
    pub(super) how: String,
    pub(super) text: String,
    pub(super) finish: String,
}

/// A turn as it was asked, kept where llama.cpp is to answer it too.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Turn {
    pub(super) messages: Vec<Message>,
    pub(super) thinking: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Answer {
    pub(super) id: String,
    pub(super) asked: String,
    pub(super) pictures: Vec<String>,
    pub(super) reply: Reply,
    /// What the automatic checks found wrong.
    pub(super) flags: Vec<String>,
    pub(super) other: Option<Other>,
    pub(super) turn: Option<Turn>,
    pub(super) score: Option<Score>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Check {
    pub(super) number: u8,
    pub(super) title: String,
    pub(super) verdict: Verdict,
    pub(super) blocked: Option<String>,
    pub(super) failures: Vec<String>,
    pub(super) notes: Vec<String>,
    pub(super) numbers: Map<String, Value>,
    pub(super) answers: Vec<Answer>,
    pub(super) seconds: f64,
}

impl Check {
    pub(super) fn new(number: u8, title: &str) -> Self {
        Self {
            number,
            title: title.to_owned(),
            ..Self::default()
        }
    }

    pub(super) fn fail(&mut self, why: impl Into<String>) {
        self.failures.push(why.into());
    }

    pub(super) fn require(&mut self, holds: bool, why: impl Into<String>) {
        if !holds {
            self.fail(why);
        }
    }

    /// Said as it's found too: a check can take many minutes.
    pub(super) fn note(&mut self, what: impl Into<String>) {
        let what = what.into();
        eprintln!("  {what}");
        self.notes.push(what);
    }

    pub(super) fn number(&mut self, name: &str, value: impl Into<Value>) {
        self.numbers.insert(name.to_owned(), value.into());
    }

    /// Its verdict from all that was found, llama.cpp's scores included when there are any.
    pub(super) fn settle(&mut self) {
        let wrong = self.answers.iter().any(|answer| !answer.wrong().is_empty());
        self.verdict = if wrong || !self.failures.is_empty() {
            Verdict::Fail
        } else if self.blocked.is_some() {
            Verdict::Blocked
        } else {
            Verdict::Pass
        };
    }
}

/// MTP may change an answer's words, never its quality (Paul, 2026-12-23): they may part only where llama.cpp puts the two nearly level.
#[test]
fn words_that_differ_pass_only_at_a_near_tie() {
    use super::llama::Step;
    let verdict = |flags: Vec<String>, score: Option<Score>| {
        let mut check = Check::new(11, "MTP on");
        check.answers.push(Answer {
            flags,
            reply: Reply { text: "north".into(), ..Default::default() },
            other: Some(Other { how: "off".into(), text: "south".into(), finish: "stop".into() }),
            score,
            ..Default::default()
        });
        check.settle();
        check.verdict
    };
    let apart = |gap| {
        let step = Step { at: 0, ours: "north".into(), theirs: "south".into(), gap };
        Some(Score { scored: 1, steps: vec![step], ..Default::default() })
    };
    assert_eq!(verdict(vec![], apart(Some(0.1))), Verdict::Pass);
    assert_eq!(verdict(vec![], apart(Some(0.9))), Verdict::Fail);
    assert_eq!(verdict(vec![], apart(None)), Verdict::Fail);
    assert_eq!(verdict(vec![], None), Verdict::Fail);
    assert_eq!(verdict(vec!["the known answer isn't in it".into()], apart(Some(0.1))), Verdict::Fail);
}

impl Answer {
    /// Everything wrong with it: the automatic checks' findings, and what comparing it showed.
    pub(super) fn wrong(&self) -> Vec<String> {
        let mut wrong = self.flags.clone();
        match &self.score {
            Some(score) => {
                wrong.extend(score.wrong());
                if score.told.is_some() && self.other.is_some() {
                    wrong.push("two runs of this turn answered differently, and an answer about pictures can't be scored: compare them by eye".into());
                }
            }
            None if self.other.is_some() => wrong.push("two runs of this turn answered differently, and nothing shows the scores were nearly tied: compare with --llama-url".into()),
            None => {}
        }
        wrong
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Report {
    pub(super) schema: String,
    pub(super) started: String,
    pub(super) size: String,
    pub(super) cozy: String,
    pub(super) machine: String,
    pub(super) engine: String,
    pub(super) gpus: Vec<String>,
    pub(super) function: String,
    /// The checkpoint and lane its machine says answered.
    pub(super) checkpoint: String,
    pub(super) llama: Option<String>,
    pub(super) checks: Vec<Check>,
}

impl Report {
    pub(super) fn passed(&self) -> bool {
        !self.checks.is_empty()
            && self
                .checks
                .iter()
                .all(|check| check.verdict == Verdict::Pass)
    }

    pub(super) fn write(&self, dir: &Path) -> Result<(), JourneyError> {
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("chat.json"), serde_json::to_string_pretty(self)?)?;
        std::fs::write(dir.join("chat.md"), self.markdown())?;
        Ok(())
    }

    fn markdown(&self) -> String {
        let mut out = String::new();
        // Writing to a String can't fail.
        let _ = self.lay_out(&mut out);
        out
    }

    fn lay_out(&self, out: &mut String) -> std::fmt::Result {
        writeln!(out, "# Chat qualification ({})\n", self.size)?;
        writeln!(
            out,
            "**An automatic pass is not a review.** These checks find empty, looping, leaking and off-topic answers. They can't tell a good answer from a poor one. Read every answer below before you call this build good.\n"
        )?;
        writeln!(out, "| | |\n|---|---|")?;
        let gpus = self.gpus.join(", ");
        let llama = self
            .llama
            .as_deref()
            .unwrap_or("not run: no answer here was compared with stock llama.cpp");
        for (name, value) in [
            ("Started", self.started.as_str()),
            ("cozy", self.cozy.as_str()),
            ("Machine", self.machine.as_str()),
            ("Engine", self.engine.as_str()),
            ("GPU", gpus.as_str()),
            ("Function", self.function.as_str()),
            ("Checkpoint", self.checkpoint.as_str()),
            ("llama.cpp", llama),
        ] {
            writeln!(
                out,
                "| {name} | {} |",
                if value.is_empty() { "unknown" } else { value }
            )?;
        }
        writeln!(
            out,
            "\n| Check | Verdict | Answers | Median to first word | Median tokens/s | Longest pause | Took |\n|---|---|---|---|---|---|---|"
        )?;
        for check in &self.checks {
            let of = |pick: fn(&Reply) -> Option<f64>| {
                check
                    .answers
                    .iter()
                    .filter_map(|answer| pick(&answer.reply))
                    .collect::<Vec<_>>()
            };
            let first = median(of(|reply| reply.first_word_ms.map(|ms| ms as f64)));
            let speed = median(of(|reply| reply.tokens_per_s));
            let pause = of(|reply| reply.longest_pause_ms.map(|ms| ms as f64))
                .into_iter()
                .reduce(f64::max);
            let shown = |value: Option<f64>, unit: &str| {
                value.map_or_else(|| "—".to_owned(), |value| format!("{value:.0}{unit}"))
            };
            writeln!(
                out,
                "| {}. {} | {:?} | {} | {} | {} | {} | {:.0} s |",
                check.number,
                check.title,
                check.verdict,
                check.answers.len(),
                shown(first, " ms"),
                shown(speed, ""),
                shown(pause, " ms"),
                check.seconds,
            )?;
        }
        for check in &self.checks {
            check.lay_out(out)?;
        }
        Ok(())
    }
}

impl Check {
    fn lay_out(&self, out: &mut String) -> std::fmt::Result {
        writeln!(
            out,
            "\n## {}. {}: {:?}\n",
            self.number, self.title, self.verdict
        )?;
        if let Some(why) = &self.blocked {
            writeln!(out, "- **Blocked:** {why}")?;
        }
        for why in &self.failures {
            writeln!(out, "- **Failed:** {why}")?;
        }
        for note in &self.notes {
            writeln!(out, "- {note}")?;
        }
        for (name, value) in &self.numbers {
            writeln!(out, "- {name}: `{value}`")?;
        }
        for answer in &self.answers {
            answer.lay_out(out)?;
        }
        Ok(())
    }
}

impl Answer {
    fn lay_out(&self, out: &mut String) -> std::fmt::Result {
        let reply = &self.reply;
        writeln!(out, "\n### {}\n", self.id)?;
        for wrong in self.wrong() {
            writeln!(out, "- **{wrong}**")?;
        }
        let mut facts = vec![
            format!(
                "{} prompt tokens, {} cached",
                reply.prompt_tokens, reply.cached_tokens
            ),
            format!("{} written", reply.completion_tokens),
        ];
        facts.extend(
            reply
                .first_word_ms
                .map(|ms| format!("first word after {ms} ms")),
        );
        facts.extend(
            reply
                .first_thought_ms
                .map(|ms| format!("first thought after {ms} ms")),
        );
        facts.extend(
            reply
                .tokens_per_s
                .map(|speed| format!("{speed:.0} tokens/s")),
        );
        facts.extend(
            reply
                .longest_pause_ms
                .map(|ms| format!("longest pause {ms} ms")),
        );
        facts.push(format!(
            "ended: {}",
            if reply.finish.is_empty() {
                "unknown"
            } else {
                &reply.finish
            }
        ));
        writeln!(out, "{} · run {}\n", facts.join(" · "), reply.run)?;
        if !self.pictures.is_empty() {
            writeln!(
                out,
                "Pictures: {}\n",
                self.pictures
                    .iter()
                    .map(|name| format!("![{name}](pictures/{name}.png)"))
                    .collect::<Vec<_>>()
                    .join(" ")
            )?;
        }
        quote(out, "Asked", &self.asked)?;
        if !reply.thinking.is_empty() {
            quote(out, "Thought", &reply.thinking)?;
        }
        quote(out, "Answered", &reply.text)?;
        if let Some(other) = &self.other {
            quote(out, &format!("Answered {}", other.how), &other.text)?;
        }
        if let Some(score) = &self.score {
            score.lay_out(out)?;
        }
        Ok(())
    }
}

/// `text` whole, as it is: indented code shows its marks and never ends early.
fn quote(out: &mut String, title: &str, text: &str) -> std::fmt::Result {
    writeln!(out, "**{title}**\n")?;
    let fence = "`".repeat(
        text.split(|c| c != '`')
            .map(str::len)
            .max()
            .unwrap_or(0)
            .max(2)
            + 1,
    );
    writeln!(out, "{fence}text\n{text}\n{fence}\n")
}

pub(super) fn median(mut values: Vec<f64>) -> Option<f64> {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied()
}
