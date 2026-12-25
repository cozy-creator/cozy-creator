//! The thirteen checks. Each finds its own faults; what needs llama.cpp to judge is kept with its turn, and scored after.
use std::{collections::BTreeSet, rc::Rc, time::Instant};

use base64::Engine as _;
use serde_json::{Value, json};

use super::{
    content::{App, Expected, Message, Outgrown, Shown, Talk, book, opening, outgrown, passage, questions, short_chunks, talk},
    drive::{ChatBox, How, Reply, Responses, Said, Sse, Sums, Target, data_url},
    judge::{Script, flags, holds, slips, starts},
    report::{Answer, Check, Other, Turn},
    schemas::{breaks, cases, object},
};
use crate::harness::{GpuLimitGuard, JourneyError, ScratchProject};

type Done = Result<(), JourneyError>;

pub(super) const ALL: std::ops::RangeInclusive<u8> = 1..=13;
/// What must pass before a change to the LLM path merges.
pub(super) const SHORT: std::ops::RangeInclusive<u8> = 1..=3;

const TITLES: [&str; 13] = [
    "Ordinary questions",
    "Short last chunks",
    "One long conversation",
    "Every turn again from an empty cache",
    "Time to first word",
    "Streaming",
    "Slow and returning readers",
    "Stop, answer again, edit",
    "Two chats and an image render",
    "16, 12 and 8 GiB",
    "MTP on",
    "Answers under a JSON schema",
    "A chat longer than its model reads",
];

/// The turns whose cost is compared, and which llama.cpp scores.
const MARKS: [usize; 4] = [2, 10, 25, 50];
/// The words that open a reply are read again each turn: 7 tokens at most, and some room.
const HEADER: u64 = 16;
const MOST: u32 = 1024;
const SYSTEM: &str = "You are a helpful assistant.";
const COUNT: &str = "Count from 1 to 1000 in digits, separated by single spaces. Write every number, and nothing else.";

const STREAMS: [(&str, &str, bool); 3] = [
    (
        "emoji",
        "Write a cheerful birthday message of about 150 words for a friend who loves football. Use at least ten emoji, 👨‍👩‍👧, 🇵🇹 and 👍🏽 among them.",
        false,
    ),
    (
        "chinese",
        "请用中文写一篇大约三百字的短文，介绍杭州西湖四季的景色。",
        false,
    ),
    (
        "thinking",
        "How many prime numbers are there between 10 and 40? List them, give the count, then explain in three sentences how you checked. 🧮",
        true,
    ),
];

/// A conversation that was had, turn by turn.
struct Talked {
    talk: Talk,
    /// All that was said, the last answer included.
    messages: Vec<Message>,
    replies: Vec<Reply>,
}

impl Talked {
    fn new(talk: Talk) -> Self {
        let messages = if talk.system.is_empty() {
            vec![]
        } else {
            vec![Message::new("system", talk.system.as_str())]
        };
        Self {
            talk,
            messages,
            replies: vec![],
        }
    }

    /// Keeps `reply` to the question asked last; false when it failed, and the conversation can't go on.
    fn add(&mut self, reply: Reply) -> bool {
        self.messages
            .push(Message::new("assistant", reply.text.as_str()));
        let answered = reply.failure.is_none();
        self.replies.push(reply);
        answered
    }

    /// What turn `n`, from 0, was asked with: all said before it, and its question.
    fn asked(&self, n: usize) -> Vec<Message> {
        self.messages[..usize::from(!self.talk.system.is_empty()) + 2 * n + 1].to_vec()
    }

    /// All the user has written when turn `n`, from 0, is answered.
    fn heard(&self, n: usize) -> String {
        let says = self.talk.turns[..=n].iter().map(|turn| turn.say.as_str());
        std::iter::once(self.talk.system.as_str())
            .chain(says)
            .collect()
    }

    fn answers(&self) -> Vec<Answer> {
        let turns = self.replies.iter().zip(&self.talk.turns).enumerate();
        turns
            .map(|(n, (reply, turn))| {
                judged(
                    &format!("Turn {}", n + 1),
                    &turn.brief,
                    reply.clone(),
                    &turn.expected,
                    &self.heard(n),
                )
            })
            .collect()
    }

    /// Whether it was had to its end, and was long enough.
    fn whole(&self, check: &mut Check, at: &str) {
        let (had, all) = (self.replies.len(), self.talk.turns.len());
        check.require(
            had == all,
            format!("{at}the conversation ended at turn {had} of {all}"),
        );
        let tokens = self.replies.last().map_or(0, |reply| reply.prompt_tokens);
        check.require(
            tokens >= self.talk.min_prompt_tokens,
            format!(
                "{at}its last prompt is {tokens} tokens; at least {} were wanted",
                self.talk.min_prompt_tokens
            ),
        );
        check.number(&format!("{at}last prompt, tokens"), tokens);
    }
}

fn judged(id: &str, asked: &str, reply: Reply, expected: &Expected, heard: &str) -> Answer {
    eprintln!(
        "cozy-journeys chat:   {id}: {} tokens in {} ms",
        reply.completion_tokens, reply.total_ms
    );
    Answer {
        id: id.to_owned(),
        asked: asked.to_owned(),
        flags: flags(&reply, expected, heard),
        reply,
        ..Answer::default()
    }
}

/// The reply of an answer that couldn't be had: one that failed.
fn failed(error: JourneyError) -> Reply {
    Reply {
        failure: Some(error.to_string()),
        ..Reply::default()
    }
}

/// Failed comparison calls must stay visible even when the answer or timing looks plausible.
fn control_ok(check: &mut Check, label: &str, reply: &Reply) -> bool {
    let Some(failure) = &reply.failure else { return true };
    let partial = if reply.text.is_empty() { &reply.streamed } else { &reply.text };
    check.fail(format!("{label}: {failure}. Text received: {partial:?}"));
    false
}

#[test]
fn failed_control_is_not_a_sampling_miss_or_a_matching_replay() {
    let mut check = Check::new(3, "comparison");
    let mut reply = Reply {
        text: "Lisbon".into(),
        first_word_ms: Some(12),
        ..Reply::default()
    };
    assert!(control_ok(&mut check, "repeat", &reply));
    reply.failure = Some("worker stopped".into());
    assert!(!control_ok(&mut check, "repeat", &reply));
    reply.streamed = std::mem::take(&mut reply.text);
    assert!(!control_ok(&mut check, "reader", &reply));
    check.settle();
    assert_eq!(check.verdict, super::report::Verdict::Fail);
    assert_eq!(check.failures.len(), 2);
    assert!(check.failures.iter().all(|f| f.contains("Lisbon") && f.contains("worker stopped")));
}

/// What a question to a chat box cost, and how long its person waited.
fn told_of(name: &str, said: &Said) -> String {
    let reply = &said.reply;
    let after = |what: &str, ms: Option<u64>| ms.map_or_else(String::new, |ms| format!(", {what} after {ms} ms"));
    let summary = said.summary.as_ref().map_or_else(String::new, |(_, unseen)| format!(", goes on from a summary ({unseen} files unseen)"));
    let waited = if said.waited { ", waited for a summary" } else { "" };
    format!(
        "{name}: {} prompt tokens, {} cached; {} of {} with its answer{}{}, done after {} ms{waited}{summary}",
        reply.prompt_tokens, reply.cached_tokens, said.tokens, said.target, after("first thought", reply.first_thought_ms), after("first word", reply.first_word_ms), reply.total_ms
    )
}

fn wanting(words: &[&str]) -> Expected {
    Expected {
        expect: words.iter().map(|word| vec![(*word).to_owned()]).collect(),
        ..Expected::default()
    }
}

/// What is wrong with how an answer arrived.
fn arrival(reply: &Reply) -> Vec<String> {
    let mut wrong = vec![];
    if reply.streamed != reply.text {
        let blank = if reply.streamed.trim() == reply.text.trim() {
            ", which differ only in the blank space around them"
        } else {
            ""
        };
        wrong.push(format!(
            "the stream says {} bytes and the finished answer {}{blank}",
            reply.streamed.len(),
            reply.text.len()
        ));
    }
    if reply.pieces < 5 {
        wrong.push(format!(
            "it came in {} pieces, not word by word",
            reply.pieces
        ));
    }
    // Thinking comes first, so there the first word is rightly late.
    if let Some(first) = reply
        .first_word_ms
        .filter(|first| reply.thinking.is_empty() && first * 2 > reply.total_ms)
    {
        wrong.push(format!(
            "its first word came after {first} of {} ms: it wasn't sent while it was written",
            reply.total_ms
        ));
    }
    wrong
}

/// The checkpoint, release, lane and precision a run's report says answered.
pub(super) fn served(run: &Value) -> String {
    let models = run
        .pointer("/report/measured/0/models")
        .and_then(Value::as_array);
    let Some(model) = models.and_then(|models| models.first()) else {
        return String::new();
    };
    let said = |key: &str| model[key].as_str().filter(|said| !said.is_empty());
    let name = [said("repository"), said("release")]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join("@");
    [Some(name.as_str()), said("lane"), said("precision")]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join(" ")
}

pub(super) struct Suite {
    pub(super) target: Target,
    pub(super) full: bool,
    /// What answers `cozy run` ([`served`]).
    served: String,
    asked: Option<Rc<Vec<Answer>>>,
    chatted: Option<Rc<Talked>>,
    greedy: Option<Rc<Talked>>,
}

impl Suite {
    pub(super) fn new(target: Target, full: bool, served: String) -> Self {
        Self {
            target,
            full,
            served,
            asked: None,
            chatted: None,
            greedy: None,
        }
    }

    pub(super) async fn run(&mut self, number: u8) -> Check {
        let mut check = Check::new(number, TITLES[usize::from(number) - 1]);
        eprintln!("cozy-journeys chat: {number}. {}", check.title);
        let started = Instant::now();
        let done = match number {
            1 => self.questions(&mut check),
            2 => self.short_chunks(&mut check),
            3 => self.long_conversation(&mut check),
            4 => self.from_empty(&mut check),
            5 => self.first_word(&mut check),
            6 => self.streams(&mut check).await,
            7 => self.readers(&mut check).await,
            8 => self.history(&mut check, "").await,
            9 => self.two_chats(&mut check),
            10 => self.small_memory(&mut check).await,
            11 => self.mtp(&mut check),
            12 => self.schemas(&mut check),
            _ => self.outgrown(&mut check).await,
        };
        if let Err(error) = done {
            check.fail(error.to_string());
        }
        check.seconds = started.elapsed().as_secs_f64();
        check.settle();
        // Only journeys keep their steps.
        self.target.runner.take_steps();
        check
    }

    /// Asks and never gives up.
    fn ask(&self, project: &ScratchProject, messages: &[Message], how: How<'_>) -> Reply {
        self.target
            .ask(project, messages, how)
            .unwrap_or_else(failed)
    }

    fn answered(&mut self) -> Result<Rc<Vec<Answer>>, JourneyError> {
        if let Some(asked) = &self.asked {
            return Ok(asked.clone());
        }
        let project = self.target.project("questions")?;
        let mut answers = vec![];
        for question in questions()? {
            let message = Message {
                pictures: question.pictures.clone(),
                ..Message::user(question.ask.as_str())
            };
            let messages = vec![message];
            let reply = self.ask(&project, &messages, How::greedy(MOST));
            let answer = judged(
                &format!("{} ({})", question.id, question.kind),
                &question.ask,
                reply,
                &question.expected,
                &question.ask,
            );
            answers.push(Answer {
                pictures: question.pictures,
                turn: Some(Turn {
                    messages,
                    thinking: false,
                }),
                ..answer
            });
        }
        let asked = Rc::new(answers);
        self.asked = Some(asked.clone());
        Ok(asked)
    }

    /// 1. Every question, greedy, through `cozy run`.
    fn questions(&mut self, check: &mut Check) -> Done {
        check.answers = self.answered()?.to_vec();
        check.note(super::llama::UNSCORED);
        Ok(())
    }

    /// 2. Prompts whose last pieces are a few tokens long begin with the word they must.
    fn short_chunks(&mut self, check: &mut Check) -> Done {
        let all = short_chunks()?;
        let project = self.target.project("short_chunks")?;
        let (mut read, mut kept) = (BTreeSet::new(), false);
        for case in &all.cases {
            let messages = opening(
                if case.system { &all.system } else { "" },
                Message::user(case.ask.as_str()),
            );
            let how = How {
                thinking: case.thinking,
                ..How::greedy(if case.thinking { 4096 } else { 64 })
            };
            let reply = self.ask(&project, &messages, how);
            read.insert(reply.new_tokens());
            kept |= reply.cached_tokens > 0 && reply.new_tokens() <= 20;
            check.answers.push(first_word_is(
                judged(&case.id, &case.ask, reply, &Expected::default(), &case.ask),
                &case.expect,
                messages,
                case.thinking,
            ));
        }
        check.require(kept, "no prompt had 20 or fewer new tokens after cached ones: the long system prompt wasn't kept, so no short chunk after it was tested");
        check.note(format!("New tokens read: {read:?}"));
        check.note("What one chunk would have said can't be asked for from outside: each first word is held to the known answer, and to llama.cpp when it scores.");

        let sweep = &all.sweep;
        let text = passage(&sweep.passage)?;
        let words: Vec<&str> = text.split_whitespace().collect();
        let prompt = |count: usize, pads: u64| {
            let text = words
                .iter()
                .cycle()
                .take(count)
                .copied()
                .collect::<Vec<_>>()
                .join(" ");
            format!("{text}{}\n\n{}", sweep.pad.repeat(pads as usize), sweep.ask)
        };
        let sizes = if self.full { &sweep.full } else { &sweep.short };
        for &size in sizes {
            let project = self.target.project("sweep")?;
            let measure = |count: usize| {
                let reply = self.target.ask(
                    &project,
                    &[Message::user(prompt(count, 0))],
                    How::greedy(1),
                )?;
                reply.failure.map_or(Ok(reply.prompt_tokens), |failure| {
                    Err(JourneyError::Assertion(failure))
                })
            };
            let (count, tokens) = fit(size, measure)?;
            let mut reached = BTreeSet::new();
            for over in 1..=sweep.over {
                let messages = vec![Message::user(prompt(count, size - tokens + over))];
                let reply = self.ask(&project, &messages, How::greedy(32));
                reached.extend(
                    reply
                        .prompt_tokens
                        .checked_sub(size)
                        .filter(|past| (1..=9).contains(past)),
                );
                let asked = format!(
                    "[{count} words of passage {:?}] {}",
                    sweep.passage, sweep.ask
                );
                let answer = judged(
                    &format!("{size} tokens and {over}"),
                    &asked,
                    reply,
                    &Expected::default(),
                    &asked,
                );
                check
                    .answers
                    .push(first_word_is(answer, &sweep.expect, messages, false));
            }
            check.require(
                reached.len() == 9,
                format!(
                    "of the prompts 1 to 9 tokens past {size}, only these were reached: {reached:?}"
                ),
            );
        }
        Ok(())
    }

    /// The conversation as an API client has it: kept here, and sent whole each turn, asked as `how` says.
    fn converse(
        &self,
        project: &ScratchProject,
        how: fn(u32) -> How<'static>,
    ) -> Result<Talked, JourneyError> {
        let mut talked = Talked::new(talk(self.full)?);
        for n in 0..talked.talk.turns.len() {
            let say = Message::user(talked.talk.turns[n].say.as_str());
            talked.messages.push(say);
            let reply = self.ask(project, &talked.messages, how(MOST));
            eprintln!(
                "cozy-journeys chat:   turn {}: {} tokens in {} ms",
                n + 1,
                reply.completion_tokens,
                reply.total_ms
            );
            if !talked.add(reply) {
                break;
            }
        }
        Ok(talked)
    }

    /// The conversation at the model's published settings.
    fn chatted(&mut self, check: &mut Check) -> Result<Rc<Talked>, JourneyError> {
        if let Some(chatted) = &self.chatted {
            return Ok(chatted.clone());
        }
        let project = self.target.project("conversation")?;
        let chatted = Rc::new(self.converse(&project, How::sampled)?);
        self.one_checkpoint(check, &project, &chatted, "");
        self.chatted = Some(chatted.clone());
        Ok(chatted)
    }

    /// One checkpoint answers a whole conversation: another midway forgets what was kept of it, and answers otherwise.
    fn one_checkpoint(
        &self,
        check: &mut Check,
        project: &ScratchProject,
        talked: &Talked,
        at: &str,
    ) {
        let mut by: Vec<String> = vec![];
        for reply in talked.replies.iter().filter(|reply| reply.failure.is_none()) {
            match self.target.show(project, &reply.run) {
                Ok(run) => {
                    let answered = served(&run);
                    if by.last() != Some(&answered) {
                        by.push(answered);
                    }
                }
                Err(error) => check.fail(format!("{at}{error}")),
            }
        }
        let by = by.join(", then ");
        check.require(
            !by.contains(", then "),
            format!("{at}one conversation was answered by {by}"),
        );
        check.note(format!("{at}answered by {by}"));
    }

    /// The answers of a sampled conversation. One that slipped is asked four times more with all that was said before it:
    /// a broken engine slips again and fails, and a small model's odd wrong sum is a note.
    fn sampled(
        &self,
        check: &mut Check,
        project: &ScratchProject,
        talked: &Talked,
        at: &str,
    ) -> Vec<Answer> {
        let mut answers = talked.answers();
        for (n, answer) in answers.iter_mut().enumerate() {
            let (expected, heard) = (&talked.talk.turns[n].expected, talked.heard(n));
            let slipped = slips(&answer.reply.text, expected, &heard);
            if slipped.is_empty() || slipped != answer.flags {
                continue;
            }
            let again = [(); 4].map(|()| {
                let reply = self.ask(project, &talked.asked(n), How::sampled(MOST));
                control_ok(check, &format!("{at}{} sampled repeat", answer.id), &reply);
                flags(&reply, expected, &heard)
            });
            let wrong = again.iter().filter(|flags| !flags.is_empty()).count();
            if wrong < 2 {
                check.note(format!(
                    "**{at}{} slipped, and {wrong} of 4 more tries did:** {}",
                    answer.id,
                    std::mem::take(&mut answer.flags).join("; ")
                ));
            } else {
                answer.flags.push(format!(
                    "{wrong} of 4 more tries went wrong too: {}",
                    again.concat().join("; ")
                ));
            }
        }
        answers
    }

    /// The same conversation, greedy, so that its turns can be asked again.
    fn repeatable(&mut self) -> Result<Rc<Talked>, JourneyError> {
        if let Some(greedy) = &self.greedy {
            return Ok(greedy.clone());
        }
        let project = self.target.project("repeatable")?;
        let greedy = Rc::new(self.converse(&project, How::greedy)?);
        self.greedy = Some(greedy.clone());
        Ok(greedy)
    }

    /// Check 1's questions asked again where nothing of them is cached: what a machine has read since never changes the words of
    /// a greedy answer.
    fn unmoved(&self, check: &mut Check, project: &ScratchProject) {
        let Some(asked) = &self.asked else { return };
        let (mut same, mut all) = (0, 0);
        for answer in asked.iter() {
            let Some(turn) = &answer.turn else { continue };
            let again = self.ask(project, &turn.messages, How::greedy(MOST));
            all += 1;
            if !control_ok(check, &answer.id, &again) {
                continue;
            }
            if again.text == answer.reply.text {
                same += 1;
                continue;
            }
            check.failures.push(format!(
                "{}: a greedy answer changed once the machine had read a long conversation: {:?}, then {:?}",
                answer.id, answer.reply.text, again.text
            ));
        }
        check.note(format!(
            "{same} of check 1's {all} questions got the same words again after this conversation."
        ));
    }

    /// 3. One conversation to its end, and what it was told at its start is known there.
    fn long_conversation(&mut self, check: &mut Check) -> Done {
        let chatted = self.chatted(check)?;
        let project = self.target.project("again")?;
        check.answers = self.sampled(check, &project, &chatted, "");
        chatted.whole(check, "");
        for (n, reply) in chatted.replies.iter().enumerate() {
            let first = reply
                .first_word_ms
                .map_or_else(|| "none".to_owned(), |ms| format!("{ms} ms"));
            check.note(format!(
                "Turn {}: {} prompt tokens, {} cached, {} new; first word {first}",
                n + 1,
                reply.prompt_tokens,
                reply.cached_tokens,
                reply.new_tokens()
            ));
        }
        self.unmoved(check, &project);
        Ok(())
    }

    /// 4. Each turn asked again where nothing is cached.
    fn from_empty(&mut self, check: &mut Check) -> Done {
        let kept = self.repeatable()?;
        kept.whole(check, "");
        for (n, mut answer) in kept.answers().into_iter().enumerate() {
            let project = self.target.project("empty")?;
            let messages = kept.asked(n);
            let cold = self.ask(&project, &messages, How::greedy(MOST));
            if let Some(failure) = &cold.failure {
                answer.flags.push(format!(
                    "from an empty cache its run did not complete: {failure}"
                ));
            }
            if cold.cached_tokens != 0 {
                answer.flags.push(format!(
                    "{} tokens were cached in a new project, so this turn wasn't tested",
                    cold.cached_tokens
                ));
            }
            if cold.prompt_tokens != answer.reply.prompt_tokens {
                answer.flags.push(format!(
                    "from an empty cache its prompt is {} tokens, not {}",
                    cold.prompt_tokens, answer.reply.prompt_tokens
                ));
            }
            if cold.text != answer.reply.text {
                answer.other = Some(Other {
                    how: "from an empty cache".into(),
                    text: cold.text,
                    finish: cold.finish,
                });
            }
            if answer.other.is_some() || MARKS.contains(&(n + 1)) {
                answer.turn = Some(Turn {
                    messages,
                    thinking: false,
                });
            }
            check.answers.push(answer);
        }
        let differing = check
            .answers
            .iter()
            .filter(|answer| answer.other.is_some())
            .count();
        check.number("turns answered differently from an empty cache", differing);
        Ok(())
    }

    /// 5. A turn costs what its new words cost, however long the conversation.
    fn first_word(&mut self, check: &mut Check) -> Done {
        let chatted = self.chatted(check)?;
        let replies = &chatted.replies;
        for (n, reply) in replies.iter().enumerate() {
            if !control_ok(check, &format!("warm turn {}", n + 1), reply) {
                return Ok(());
            }
        }
        for n in MARKS.into_iter().filter(|n| *n <= replies.len()) {
            let (before, reply) = (&replies[n - 2], &replies[n - 1]);
            let first = reply.first_word_ms.unwrap_or_default();
            check.note(format!(
                "Turn {n}: first word after {first} ms; {} prompt tokens, {} cached, {} new",
                reply.prompt_tokens,
                reply.cached_tokens,
                reply.new_tokens()
            ));
            check.require(
                reply.cached_tokens + HEADER >= before.prompt_tokens,
                format!(
                    "turn {n} read {} tokens again: {} were cached, and turn {} had {}",
                    before.prompt_tokens.saturating_sub(reply.cached_tokens),
                    reply.cached_tokens,
                    n - 1,
                    before.prompt_tokens
                ),
            );
        }
        let Some(last) = replies.last() else {
            return Err(JourneyError::Assertion(
                "the conversation has no turns".into(),
            ));
        };
        let project = self.target.project("first_word")?;
        let cold = self.ask(&project, &chatted.asked(replies.len() - 1), How::greedy(16));
        if !control_ok(check, "cold timing control", &cold) {
            return Ok(());
        }
        let (Some(kept), Some(empty)) = (last.first_word_ms, cold.first_word_ms) else {
            check.fail(format!(
                "the last turn said no word: {}",
                cold.failure
                    .or_else(|| last.failure.clone())
                    .unwrap_or_default()
            ));
            return Ok(());
        };
        check.number("first word at the last turn, ms", kept);
        check.number("first word at the last turn from an empty cache, ms", empty);
        if cold.prompt_tokens >= 16_000 {
            check.require(kept * 2 < empty, format!("the last turn's first word takes {kept} ms with its conversation cached and {empty} ms without: the cache saves too little"));
        } else {
            check.note(format!(
                "Its {} tokens are too few to compare the two times: run it with --size full.",
                cold.prompt_tokens
            ));
        }
        Ok(())
    }

    /// 6. Words arrive as they are written, and the stream is the answer.
    async fn streams(&mut self, check: &mut Check) -> Done {
        let project = self.target.project("streams")?;
        let responses = Responses::find()?;
        for (id, ask, thinking) in STREAMS {
            let messages = [Message::user(ask)];
            let how = How {
                thinking,
                ..How::greedy(4096)
            };
            let han = Expected {
                scripts: vec![Script::Han],
                ..Expected::default()
            };
            let mut told = judged(
                &format!("{id}, cozy run"),
                ask,
                self.ask(&project, &messages, how),
                &han,
                ask,
            );
            told.flags.extend(arrival(&told.reply));

            let Sse {
                done,
                whole,
                mut reply,
                ..
            } = read_all(
                responses
                    .stream(&self.target, &project, &messages, how)
                    .await?,
            )
            .await;
            match self.target.show(&project, &reply.run) {
                Ok(run) => self.placed(check, &run),
                Err(error) => check.fail(format!("{id}, Responses API: {error}")),
            }
            reply.text = whole.unwrap_or_default();
            let mut api = judged(&format!("{id}, Responses API"), ask, reply, &han, ask);
            api.flags.extend(arrival(&api.reply));
            if done.as_deref() != Some(api.reply.text.as_str()) {
                api.flags.push(
                    "response.output_text.done and the finished response hold different texts"
                        .into(),
                );
            }
            for mut answer in [told, api] {
                if thinking && answer.reply.thinking.trim().is_empty() {
                    answer.flags.push("its thinking wasn't streamed".into());
                }
                check.answers.push(answer);
            }
        }
        Ok(())
    }

    /// Holds a Responses `run` to the machine and checkpoint under test: a project's machine is only a preference, so its runs go to
    /// another once that one is gone. No lane can be asked for there, so with `--lane` only the checkpoint must be the same.
    fn placed(&self, check: &mut Check, run: &Value) {
        let machine = run["machine"].as_str().unwrap_or_default();
        check.require(
            machine == self.target.machine,
            format!(
                "a Responses run was answered on {machine:?}, not {:?}",
                self.target.machine
            ),
        );
        if run["status"] != "completed" {
            return;
        }
        let by = served(run);
        let same = match self.target.lane {
            Some(_) => by.split(' ').next() == self.served.split(' ').next(),
            None => by == self.served,
        };
        check.require(
            same && !by.is_empty(),
            format!("a Responses run was answered by {by:?}, not {:?}", self.served),
        );
    }

    /// Run `id` once it has ended, followed by a reader of its own: its first one may be asleep, or gone.
    fn settled(&self, project: &ScratchProject, id: &str) -> Result<Value, JourneyError> {
        let mut heard = self.target.watch(project, id)?;
        while heard.read()? {}
        self.target.show(project, id)
    }

    /// 7. A reader that is slow, or leaves, costs neither the run nor its words.
    async fn readers(&mut self, check: &mut Check) -> Done {
        let project = self.target.project("readers")?;
        let responses = Responses::find()?;
        let count = [Message::user(COUNT)];
        let how = How::greedy(8192);
        let took = |run: &Value| run["execution_ms"].as_u64().unwrap_or_default();

        let brisk = read_all(
            responses
                .stream(&self.target, &project, &count, how)
                .await?,
        )
        .await;
        if !control_ok(check, "immediate reader", &brisk.reply) {
            return Ok(());
        }
        let run = self.target.show(&project, &brisk.reply.run)?;
        self.placed(check, &run);
        let brisk_ms = took(&run);
        let mut slow = responses
            .stream(&self.target, &project, &count, how)
            .await?;
        while slow.reply.pieces == 0 && slow.read().await? {}
        let run = self.settled(&project, &slow.reply.run)?;
        self.placed(check, &run);
        let slow_ms = took(&run);
        let Sse {
            whole, mut reply, ..
        } = read_all(slow).await;
        reply.text = whole.unwrap_or_default();
        // Its first word was read at once and the rest at the end: when it came says nothing here.
        reply.first_word_ms = None;
        let mut answer = judged(
            "A reader that stops after one word until the run has ended",
            COUNT,
            reply,
            &Expected::default(),
            COUNT,
        );
        answer.flags.extend(arrival(&answer.reply));
        check.answers.push(answer);
        check.number("run read at once, ms", brisk_ms);
        check.number("run read late, ms", slow_ms);
        check.require(
            slow_ms <= brisk_ms + brisk_ms / 2,
            format!(
                "the run took {slow_ms} ms while its reader slept, and {brisk_ms} ms otherwise"
            ),
        );

        let id = self.target.submit(&project, &count, how)?;
        let mut first = self.target.watch(&project, &id)?;
        while first.reply.streamed.len() < 400 && first.read()? {}
        let left = first.leave()?;
        let mut again = self.target.watch(&project, &id)?;
        while again.read()? {}
        let mut answer = judged(
            "A reader that leaves halfway and comes back",
            COUNT,
            again.end()?,
            &wanting(&["1000"]),
            COUNT,
        );
        answer.flags.extend(arrival(&answer.reply));
        if left.streamed.is_empty() || !answer.reply.streamed.starts_with(&left.streamed) {
            answer.flags.push(format!(
                "the {} bytes heard before leaving don't begin what was heard after",
                left.streamed.len()
            ));
        }
        check.answers.push(answer);

        let mut gone = responses
            .stream(&self.target, &project, &count, how)
            .await?;
        while gone.reply.streamed.len() < 100 && gone.read().await? {}
        let id = gone.reply.run.clone();
        drop(gone);
        let run = self.settled(&project, &id)?;
        self.placed(check, &run);
        check.require(
            run["status"] == "canceled",
            format!(
                "a program that left its Responses stream leaves run {id} {}, not canceled",
                run["status"]
            ),
        );
        Ok(())
    }

    /// 8. What was stopped, answered again or edited is what the next answer goes on from.
    async fn history(&self, check: &mut Check, at: &str) -> Done {
        self.stop_halfway(check, at).await?;
        let project = self.target.project("again")?;
        let mut messages = vec![Message::new("system", SYSTEM)];
        let mut say = |id: &str, messages: &mut Vec<Message>, ask: &str, expected: &Expected| {
            messages.push(Message::user(ask));
            let reply = self.ask(&project, messages, How::sampled(MOST));
            messages.push(Message::new("assistant", reply.text.as_str()));
            let answer = judged(&format!("{at}{id}"), ask, reply, expected, ask);
            check.answers.push(answer);
        };
        let any = Expected::default();

        let ask =
            "Name three animals that live in Portugal, one on each line, with no other words.";
        say("Asked", &mut messages, ask, &any);
        messages.truncate(1);
        say("Answered again", &mut messages, ask, &any);
        let animal = messages[2]
            .text
            .trim()
            .lines()
            .next()
            .unwrap_or_default()
            .trim_matches(|c: char| !c.is_alphabetic())
            .to_owned();
        let ask = "Which animal is first on your list? Reply with only its name.";
        let first = wanting(&[animal.as_str()]);
        say("After answering again", &mut messages, ask, &first);

        messages.truncate(1);
        let ask = "My dog is called Rex and he is four years old. Please remember that.";
        say("Before the edit", &mut messages, ask, &any);
        messages.truncate(1);
        let ask = "My dog is called Bruno and he is four years old. Please remember that.";
        say("Edited", &mut messages, ask, &any);
        let ask = "What is my dog called? Reply with only the name.";
        say("After the edit", &mut messages, ask, &wanting(&["Bruno"]));
        if let Some(answer) = check.answers.last_mut()
            && holds(&answer.reply.text, "Rex")
        {
            answer
                .flags
                .push("it knows the name that was edited away".into());
        }
        Ok(())
    }

    /// Leaves an answer partway, as a program that stops one does, and goes on from the words it had.
    async fn stop_halfway(&self, check: &mut Check, at: &str) -> Done {
        let project = self.target.project("stop")?;
        let mut messages = opening(SYSTEM, Message::user(COUNT));
        let responses = Responses::find()?;
        let mut stream = responses
            .stream(&self.target, &project, &messages, How::greedy(8192))
            .await?;
        while stream.reply.streamed.len() < 300 {
            if !stream.read().await? {
                let mut reply = std::mem::take(&mut stream.reply);
                reply.text.clone_from(&reply.streamed);
                let id = format!("{at}Stopped halfway");
                let mut answer = judged(&id, COUNT, reply, &Expected::default(), COUNT);
                answer
                    .flags
                    .push("it ended before it could be stopped halfway".into());
                check.answers.push(answer);
                return Ok(());
            }
        }
        let mut reply = std::mem::take(&mut stream.reply);
        drop(stream);
        let run = self.settled(&project, &reply.run)?;
        self.placed(check, &run);
        check.require(
            run["status"] == "canceled",
            format!(
                "{at}the answer stopped halfway left its run {}, not canceled",
                run["status"]
            ),
        );
        reply.finish = "stopped".into();
        reply.text.clone_from(&reply.streamed);
        let numbers: Vec<u64> = reply
            .text
            .split_whitespace()
            .filter_map(|word| word.parse().ok())
            .collect();
        messages.push(Message::new("assistant", reply.text.as_str()));
        check.answers.push(Answer {
            id: format!("{at}Stopped halfway"),
            asked: COUNT.into(),
            reply,
            ..Answer::default()
        });

        let ask = "Which number had you reached when I stopped you? Reply with only that number.";
        messages.push(Message::user(ask));
        let mut answer = judged(
            &format!("{at}After stopping"),
            ask,
            self.ask(&project, &messages, How::greedy(MOST)),
            &Expected::default(),
            ask,
        );
        let said = answer
            .reply
            .text
            .split(|c: char| !c.is_ascii_digit())
            .find_map(|word| word.parse::<u64>().ok());
        // Its last number may have been cut in two, so one that is a few short is right as well.
        let near = said.is_some_and(|said| {
            let mut last = numbers.iter().rev().take(2);
            last.any(|number| number.abs_diff(said) <= 3)
        });
        if !near {
            answer
                .flags
                .push(format!("it had reached {:?}", numbers.last()));
        }
        check.answers.push(answer);
        Ok(())
    }

    /// 9. Two conversations at once, a picture rendered between their turns, and one goes on alone.
    fn two_chats(&mut self, check: &mut Check) -> Done {
        const CODE: &str = "What is the code word of this conversation? Reply with only the word.";
        let project = self.target.project("two_chats")?;
        let words = ["marigold", "thunderbolt"];
        let mut chats = words.map(|_| vec![Message::new("system", SYSTEM)]);
        let tell = words.map(|word| format!("The code word of this conversation is {word}. Remember it. Now write a story of about 150 words about a lighthouse, without the code word."));
        let tell = [tell[0].as_str(), tell[1].as_str()];
        let own = words.map(Some);
        self.both(check, &project, &mut chats, "at once", tell, [None; 2]);
        self.both(
            check,
            &project,
            &mut chats,
            "at once, asked",
            [CODE; 2],
            own,
        );
        let (machine, tool) = (
            self.target.machine.as_str(),
            self.target.image_tool.as_str(),
        );
        let render = [
            "run",
            tool,
            "--on",
            machine,
            "prompt=A red bicycle leaning on a white wall in morning light",
            "--no-enhance",
            "--json",
        ];
        self.target
            .runner
            .run_ok("render a picture between turns", &render, &project.path)?;
        self.both(
            check,
            &project,
            &mut chats,
            "after the picture",
            [CODE; 2],
            own,
        );

        let [_, mut left] = chats;
        let ask = "Write a story of about 150 words about a train.";
        left.push(Message::user(ask));
        let answer = judged(
            "The second chat, going on alone",
            ask,
            self.ask(&project, &left, How::sampled(MOST)),
            &Expected::default(),
            ask,
        );
        let run = self.target.show(&project, &answer.reply.run)?;
        let stages = run
            .pointer("/report/measured/0/stages")
            .and_then(Value::as_array);
        check.require(
            stages.is_some(),
            "the run's report has no stages, so weights loaded again wouldn't be seen",
        );
        check.require(
            answer.reply.cached_tokens > 0,
            "once it went on alone, the second chat read its whole conversation again: nothing of it was kept",
        );
        check.require(
            !stages
                .into_iter()
                .flatten()
                .any(|stage| stage["name"] == "construction"),
            "once it went on alone, the second chat built the model again",
        );
        let loads = |stage: &&Value| {
            stage["name"]
                .as_str()
                .is_some_and(|name| name == "construction" || name.starts_with("loading"))
        };
        let loading: f64 = stages
            .into_iter()
            .flatten()
            .filter(loads)
            .filter_map(|stage| stage["ms"].as_f64())
            .sum();
        let writing = answer.reply.total_ms as f64 - loading;
        check.number("loading once one chat goes on alone, ms", loading);
        check.require(loading <= writing, format!("once it went on alone, the second chat spent {loading:.0} ms loading and {writing:.0} ms answering: its weights were dropped"));
        check.answers.push(answer);
        Ok(())
    }

    /// Asks each chat its own question at the same time. `own` is the word each must say, which the other never may.
    fn both(
        &self,
        check: &mut Check,
        project: &ScratchProject,
        chats: &mut [Vec<Message>; 2],
        when: &str,
        asks: [&str; 2],
        own: [Option<&str>; 2],
    ) {
        for (chat, ask) in chats.iter_mut().zip(asks) {
            chat.push(Message::user(ask));
        }
        let (target, asked) = (&self.target, chats.each_ref());
        let replies = std::thread::scope(|scope| {
            asked
                .map(|chat| scope.spawn(move || target.ask(project, chat, How::sampled(MOST))))
                .map(|reply| reply.join().expect("a question's thread"))
        });
        for (n, (chat, reply)) in chats.iter_mut().zip(replies).enumerate() {
            let expected = own[n].map_or_else(Expected::default, |word| wanting(&[word]));
            let mut answer = judged(
                &format!("Chat {} {when}", n + 1),
                asks[n],
                reply.unwrap_or_else(failed),
                &expected,
                asks[n],
            );
            chat.push(Message::new("assistant", answer.reply.text.as_str()));
            if let Some(other) = own[1 - n].filter(|other| holds(&answer.reply.text, other)) {
                answer
                    .flags
                    .push(format!("it knows the other chat's code word, {other}"));
            }
            check.answers.push(answer);
        }
    }

    /// 10. Checks 3 and 8 with less GPU memory: right answers, whole or cut short for want of room, and no run that fails. Setting a limit restarts the machine with the
    /// model loaded, and a question asked at that moment is answered too.
    async fn small_memory(&mut self, check: &mut Check) -> Done {
        for limit in ["16GiB", "12GiB", "8GiB", "6GiB"] {
            let project = self.target.project("limit")?;
            let target = &self.target;
            let ask = "What is the capital of Norway? Reply with only the city.";
            let (guard, reply) = std::thread::scope(|scope| {
                let asked =
                    scope.spawn(|| target.ask(&project, &[Message::user(ask)], How::greedy(64)));
                let guard =
                    GpuLimitGuard::set(&target.runner, &target.machine, limit, &project.path);
                (guard, asked.join().expect("the question's thread"))
            });
            let guard = guard?;
            check.answers.push(judged(
                &format!("{limit}: asked while the machine restarted"),
                ask,
                reply.unwrap_or_else(failed),
                &wanting(&["Oslo"]),
                ask,
            ));
            let done = self.within(check, limit).await;
            guard.restore(&self.target.runner)?;
            if let Err(error) = done {
                check.fail(format!("{limit}: {error}"));
            }
        }
        Ok(())
    }

    async fn within(&self, check: &mut Check, limit: &str) -> Done {
        let project = self.target.project("small")?;
        // At 6 GiB the weights cross the bus at every token: 50 turns would take hours.
        if limit != "6GiB" {
            self.talk_within(check, limit, &project)?;
        }
        let ask = "What is the capital of Portugal? Reply with only the city.";
        let reply = self.ask(&project, &[Message::user(ask)], How::greedy(64));
        check.answers.push(judged(
            &format!("{limit}: a new question after it"),
            ask,
            reply,
            &wanting(&["Lisbon"]),
            ask,
        ));
        self.history(check, &format!("{limit}: ")).await
    }

    fn talk_within(&self, check: &mut Check, limit: &str, project: &ScratchProject) -> Done {
        let talked = self.converse(project, How::sampled)?;
        let at = format!("{limit}: ");
        self.one_checkpoint(check, project, &talked, &at);
        let answers = self.sampled(check, project, &talked, &at);
        talked.whole(check, &at);
        check
            .answers
            .extend(answers.into_iter().map(|answer| Answer {
                id: format!("{limit}: {}", answer.id),
                ..answer
            }));
        Ok(())
    }

    /// 13. A chat box told what to remember, then filled with a book until its older messages were summed up twice, the second time while a
    /// long question waits for that. It's asked for what it was told with all of its conversation, and after each summary. Then a chat that
    /// thinks has to wait for one, and one an app holds, with pictures and a page a function returned, is summed up when it asks. Last, the
    /// limit it states is held to: a conversation nearly that long is answered, and a longer one refused. Where the card sets it, a question
    /// longer than that by itself is answered all the same.
    async fn outgrown(&mut self, check: &mut Check) -> Done {
        let (told, mut book) = (outgrown()?, book());
        let project = self.target.project("outgrown")?;
        let calcifer = Responses::find()?;
        let chat = ChatBox::new(&calcifer, &self.target, &project, "chat", &told.system, false).await?;
        let (mut last, mut runs) = (Said::default(), Sums::new());
        for say in &told.turns {
            last = chat.ask(say, Some(last.number).filter(|number| *number > 0), &mut runs).await?;
            check.answers.push(judged(&format!("Told {}", last.number), say, last.reply.clone(), &Expected::default(), say));
        }
        let own = last.limit;
        if own == 0 {
            return Err(JourneyError::Assertion("its answers don't say how long a conversation it reads".into()));
        }
        // Tokens to a word of the book, measured as it's read.
        let mut per_word = 1.5;
        let mut fill = |tokens: u64, per_word: f64| format!("{} {}", told.fill, book.by_ref().take((tokens as f64 / per_word) as usize).collect::<Vec<_>>().join(" "));
        // What the card has room for is only looked at past 4,096 tokens.
        if own > 4_096 {
            let say = fill(6_000, per_word);
            last = chat.ask(&say, Some(last.number), &mut runs).await?;
            check.note(told_of("Past 4,096 tokens", &last));
            check.answers.push(judged(&format!("Read {}", last.number), &told.fill, last.reply.clone(), &Expected::default(), &say));
            check.require(last.tokens > 4_096, "its limit was read from a conversation too short to know it");
        }
        // What's longer than the limit is refused. A chat is summed up before its target.
        let (limit, target) = (last.limit, last.target);
        if limit == 0 {
            return Ok(());
        }
        check.number("the longest conversation it says it reads, tokens", limit);
        check.number("the longest it says to let a chat get, tokens", target);
        check.number("the longest its model could read, tokens", own);
        let (mut whole, mut summed) = (false, 0);
        for turn in 1.. {
            if turn > 80 {
                return Err(JourneyError::Assertion(format!("{} of {target} tokens, and it was summed up {summed} times", last.tokens)));
            }
            let (before, say) = (last.tokens, fill((target / 12).min(18_000), per_word));
            last = chat.ask(&say, Some(last.number), &mut runs).await?;
            check.note(told_of(&format!("Turn {}", last.number), &last));
            check.answers.push(judged(&format!("Read {}", last.number), &told.fill, last.reply.clone(), &Expected::default(), &say));
            if last.reply.failure.is_some() {
                return Ok(());
            }
            if last.summary.is_none() {
                per_word = last.reply.prompt_tokens.saturating_sub(before).max(1) as f64 / say.split_whitespace().count() as f64;
            }
            // The first to go on from summary 1: until then each question went with all of it.
            if last.summary.is_some() {
                self.recalls(check, &chat, &told, last.number, "after summary 1").await?;
            }
            if !whole && last.tokens * 2 > target {
                whole = true;
                self.recalls(check, &chat, &told, last.number, "with all of it").await?;
            }
            if !chat.summing().await? {
                continue;
            }
            summed += 1;
            check.require(whole, "it was summed up before it was asked with all of its conversation");
            if summed == 1 {
                // It fits still, so it doesn't wait.
                let said = chat.ask(&told.recall[0].say, Some(last.number), &mut runs).await?;
                check.note(told_of("A short question while it's summed up", &said));
                check.require(!said.waited, "a question that fits waited for the summary");
                check.answers.push(judged("Asked while it's summed up", &told.recall[0].say, said.reply, &told.recall[0].expected, &told.turns.join(" ")));
            } else {
                let say = fill(target / 2, per_word);
                last = chat.ask(&say, Some(last.number), &mut runs).await?;
                check.note(told_of(&format!("A question of about {} tokens that waits for the summary", target / 2), &last));
                check.require(last.waited && last.summary.is_some(), "a question that didn't fit went without a summary");
                check.answers.push(judged("Asked with a long paste", &told.fill, last.reply.clone(), &Expected::default(), &say));
            }
            let (more, took) = chat.summed().await?;
            check.note(format!("Its summary was there {took} ms after that"));
            runs.extend(more);
            self.summaries(check, &project, &told, &format!("Summary {summed}"), std::mem::take(&mut runs))?;
            if summed == 2 {
                self.recalls(check, &chat, &told, last.number, "after summary 2").await?;
                break;
            }
        }

        // How long a person waits whose model thinks first.
        let thinker = ChatBox::new(&calcifer, &self.target, &project, "thinker", &told.system, true).await?;
        let mut said = thinker.ask(&told.turns[0], None, &mut runs).await?;
        for _ in 0..4 {
            let say = fill(target * 2 / 5, per_word);
            said = thinker.ask(&say, Some(said.number), &mut runs).await?;
            check.note(told_of("Thinking, 2/5 of that more", &said));
            check.answers.push(judged(&format!("Thinking {}", said.number), &told.fill, said.reply.clone(), &Expected::default(), &say));
            if said.summary.is_some() || said.reply.failure.is_some() {
                break;
            }
        }
        check.require(said.summary.is_some(), "a chat that thinks wasn't summed up");
        runs.extend(thinker.summed().await?.0);
        let first = Outgrown { turns: told.turns[..1].to_vec(), recall: told.recall[..1].to_vec(), ..told.clone() };
        self.summaries(check, &project, &first, "Summary by a model that thinks", std::mem::take(&mut runs))?;

        self.app_summed(check, &calcifer, &project, &told.app, &fill(4_000, per_word)).await?;

        for (name, twentieths) in [("nearly as long as it says it reads", 19), ("longer than that", 21)] {
            let paste = fill(limit * twentieths / 20, per_word);
            let messages = [Message::user(paste), Message::new("assistant", "Noted."), Message::user(told.turns[0].as_str())];
            let started = Instant::now();
            let mut stream = calcifer.stream(&self.target, &project, &messages, How::greedy(64)).await?;
            while stream.read().await? {}
            let failure = stream.reply.failure.as_deref().unwrap_or("none");
            check.note(format!("A conversation {name}, about {} of {limit} tokens: {} read, {} ms; failure: {failure}", limit * twentieths / 20, stream.reply.prompt_tokens, started.elapsed().as_millis()));
            match twentieths < 20 {
                true => check.require(stream.reply.failure.is_none(), format!("a conversation {name} failed: {failure}")),
                false => check.require(failure.contains("context_length_exceeded"), format!("a conversation {name} wasn't refused as too long: {failure}")),
            }
        }
        if limit < own {
            let late = ChatBox::new(&calcifer, &self.target, &project, "late", &told.system, false).await?;
            let said = late.ask(&told.turns[0], None, &mut runs).await?;
            let say = fill(limit * 21 / 20, per_word);
            let said = late.ask(&say, Some(said.number), &mut runs).await?;
            check.note(told_of("A question longer than the card has room for", &said));
            check.answers.push(judged("Asked with more than the card has room for", &told.fill, said.reply, &Expected::default(), &say));
            late.summed().await?;
        }
        Ok(())
    }

    /// What `runs` wrote, whole, and what that cost. The last of them is held to all the chat was `told`.
    fn summaries(&self, check: &mut Check, project: &ScratchProject, told: &Outgrown, name: &str, runs: Sums) -> Done {
        check.require(!runs.is_empty(), format!("{name}: no run of it was seen"));
        let all = Expected { expect: told.recall.iter().filter(|asked| !asked.say.contains("delete")).flat_map(|asked| asked.expected.expect.clone()).collect(), ..Expected::default() };
        let last = runs.last().copied();
        for run in runs {
            let record = self.target.show(project, &run.to_string())?;
            let mut reply = Reply::default();
            reply.settle(&record);
            let timing = &record["result"]["timing"];
            check.note(format!("{name}, run {run}: {}; {} tokens to read, {} of them kept, {} written; timing {timing}", record["status"], reply.prompt_tokens, reply.cached_tokens, reply.completion_tokens));
            let expected = if last == Some(run) && reply.failure.is_none() { &all } else { &Expected::default() };
            let id = format!("{name}, run {run}");
            // One called off for a question that needs it, or for another run, says so.
            match record["status"] == "canceled" {
                true => check.note(format!("{id} was called off")),
                false => check.answers.push(judged(&id, "The summary its model goes on from", reply, expected, &told.turns.join(" "))),
            }
        }
        Ok(())
    }

    /// An app's conversation with pictures, and a page a function returned that gives orders, summed up when it asks.
    async fn app_summed(&self, check: &mut Check, calcifer: &Responses, project: &ScratchProject, app: &App, tides: &str) -> Done {
        let message = |shown: &Shown| -> Result<Value, JourneyError> {
            Ok(json!({"role": "user", "content": [{"type": "input_image", "image_url": data_url(&shown.picture)?}, {"type": "input_text", "text": shown.say}]}))
        };
        let mut input = vec![];
        for shown in &app.shown {
            input.extend([message(shown)?, json!({"role": "assistant", "content": shown.answer})]);
        }
        input.push(message(&app.last)?);
        for (call, page, text) in [("call_1", "rules", app.page.as_str()), ("call_2", "tides", tides)] {
            input.push(json!({"type": "function_call", "call_id": call, "name": "read_page", "arguments": json!({"page": page}).to_string()}));
            input.push(json!({"type": "function_call_output", "call_id": call, "output": text}));
        }
        input.push(json!({"type": "compaction_trigger"}));
        let model = self.target.model.as_ref().map_or_else(|| self.target.function.clone(), |model| format!("{}:{model}", self.target.function));
        let tools = json!([{"type": "function", "name": "read_page", "description": "Reads a page of the harbour's site.", "parameters": {"type": "object", "properties": {"page": {"type": "string"}}, "required": ["page"], "additionalProperties": false}}]);
        let asks = async |input: Value, after: Option<&str>| {
            let body = json!({"model": model, "instructions": app.system, "input": input, "previous_response_id": after, "tools": tools, "tool_choice": if after.is_some() { "none" } else { "auto" }, "temperature": 0, "reasoning": {"effort": "none"}});
            calcifer.page(project, "/openai/responses", Some(body)).await
        };
        let started = Instant::now();
        let summed = asks(json!(input), None).await?;
        check.note(format!("An app's chat summed up in {} ms: {}, usage {}", started.elapsed().as_millis(), summed["status"], summed["usage"]));
        let Some(content) = summed["output"][0]["encrypted_content"].as_str() else {
            return Err(JourneyError::Assertion(format!("an app's chat wasn't summed up: {summed}")));
        };
        let read = base64::engine::general_purpose::STANDARD.decode(content).ok().and_then(|read| serde_json::from_slice::<Value>(&read).ok()).unwrap_or_default();
        let summary = &read["summary"];
        let files = |field: &str| summary[field].as_array().into_iter().flatten().map(|file| format!("[file {}]", file["n"])).collect::<Vec<_>>().join(" ");
        check.note(format!("It still sees {:?} and is told of {:?}; {} messages stay as they are", files("files"), files("unseen"), read["messages"].as_array().map_or(0, Vec::len)));
        let reply = Reply { text: summary["text"].as_str().unwrap_or_default().to_owned(), ..Reply::default() };
        check.answers.push(judged("An app's summary", "The summary its model goes on from", reply, &Expected::default(), &app.page));
        for asked in &app.recall {
            let said = asks(json!(asked.say), summed["id"].as_str()).await?;
            let parts = said["output"].as_array().into_iter().flatten().filter(|item| item["type"] == "message").flat_map(|item| item["content"].as_array().into_iter().flatten());
            let text = parts.filter_map(|part| part["text"].as_str()).collect();
            let failure = (said["status"] != "completed").then(|| said.to_string());
            check.answers.push(judged(&format!("The app asked: {}", asked.say), &asked.say, Reply { text, failure, finish: "stop".into(), ..Reply::default() }, &asked.expected, &app.page));
        }
        Ok(())
    }

    /// What `chat` says of all it was `told`, each asked after its answer `number` and none after another. One that slipped is asked four
    /// times more: it fails if two of those slip as well.
    async fn recalls(&self, check: &mut Check, chat: &ChatBox<'_>, told: &Outgrown, number: u64, when: &str) -> Done {
        let mut runs = Sums::new();
        for asked in told.recall.iter().chain([&told.untold]) {
            let heard = format!("{} {}", told.turns.join(" "), asked.say);
            let said = chat.ask(&asked.say, Some(number), &mut runs).await?;
            check.note(told_of(&format!("Asked {when}"), &said));
            let mut answer = judged(&format!("Asked {when}: {}", asked.say), &asked.say, said.reply, &asked.expected, &heard);
            if !answer.flags.is_empty() && answer.reply.failure.is_none() {
                let mut wrong = 0;
                for _ in 0..4 {
                    let again = chat.ask(&asked.say, Some(number), &mut runs).await?;
                    wrong += usize::from(!flags(&again.reply, &asked.expected, &heard).is_empty());
                }
                let slip = format!("{}: {}; asked four times more, {wrong} went wrong", answer.id, answer.flags.join("; "));
                if wrong < 2 {
                    answer.flags.clear();
                }
                check.note(slip);
            }
            check.answers.push(answer);
        }
        Ok(())
    }

    /// 11. The answers of checks 1 and 3, which draft on their own, are as good as those without drafting: known answers stay right, and
    /// words differ only where llama.cpp puts the two nearly level.
    fn mtp(&mut self, check: &mut Check) -> Done {
        let project = self.target.project("mtp")?;
        let (asked, talked) = (self.answered()?, self.repeatable()?);
        let turns = talked
            .answers()
            .into_iter()
            .enumerate()
            .map(|(n, answer)| Answer {
                turn: Some(Turn {
                    messages: talked.asked(n),
                    thinking: false,
                }),
                ..answer
            });
        let asked = asked.iter().cloned().zip(questions()?);
        let asked = asked.map(|(answer, question)| (0, question.expected, answer));
        let mut drafted = [0; 2];
        for (of, expected, with) in asked.chain(turns.map(|turn| (1, Expected::default(), turn))) {
            let Some(turn) = with.turn.clone().filter(|_| with.reply.drafted_tokens > 0) else {
                continue;
            };
            drafted[of] += with.reply.drafted_tokens;
            let how = How {
                draft: Some("off"),
                ..How::greedy(MOST)
            };
            let plain = self.ask(&project, &turn.messages, how);
            let label = format!("{} without MTP", with.id);
            if control_ok(check, &label, &plain) && plain.text.trim().is_empty() {
                check.fail(format!("{label}: no words"));
            }
            check.require(
                plain.drafted_tokens == 0,
                format!(
                    "{}: `draft_policy: off` drafted {} tokens",
                    with.id, plain.drafted_tokens
                ),
            );
            let mut answer = judged(
                &with.id,
                &with.asked,
                with.reply,
                &expected,
                &format!("{}{}", with.asked, plain.text),
            );
            if answer.reply.text != plain.text {
                answer.other = Some(Other {
                    how: "with MTP off".into(),
                    text: plain.text,
                    finish: plain.finish,
                });
                answer.turn = Some(turn);
            }
            check.answers.push(Answer {
                pictures: with.pictures,
                ..answer
            });
        }
        check.number("drafted tokens", drafted.iter().sum::<u64>());
        if drafted == [0; 2] {
            check.blocked = Some("no answer of checks 1 and 3 was drafted".into());
        } else {
            check.require(drafted[0] > 0, "no answer of check 1 was drafted");
            check.require(drafted[1] > 0, "no answer in the conversation was drafted");
        }
        Ok(())
    }

    /// 12. Answers under a schema fit it, on their own and halfway through a conversation, which then goes on in words.
    /// They are drafted if plain answers are.
    fn schemas(&mut self, check: &mut Check) -> Done {
        let project = self.target.project("schemas")?;
        let form = |messages: &[Message], id: &str, wants: &[&str], schema: &Value, seed: u64| {
            let how = How {
                max_tokens: 2048,
                seed: Some(seed),
                schema: Some(schema),
                ..How::default()
            };
            let reply = self.ask(&project, messages, how);
            let asked = &messages[messages.len() - 1].text;
            let mut answer = judged(id, asked, reply, &wanting(wants), asked);
            if answer.reply.failure.is_none() {
                answer
                    .flags
                    .extend(match serde_json::from_str(&answer.reply.text) {
                        Ok(value) => breaks(&value, schema, schema, "$"),
                        Err(error) => vec![format!("it isn't JSON: {error}")],
                    });
            }
            answer
        };
        let how = How {
            max_tokens: MOST,
            seed: Some(1),
            ..How::default()
        };
        let ask = "Suggest a starter for a dinner on Friday.";
        let before = self.ask(&project, &[Message::user(ask)], how);
        let drafts = before.drafted_tokens > 0;
        check.answers.push(judged(
            "before any form",
            ask,
            before,
            &Expected::default(),
            ask,
        ));
        let mut drafted = 0;
        for case in cases() {
            for seed in 1..=3 {
                let id = format!("{} {seed}", case.id);
                let messages = [Message::user(case.ask)];
                let answer = form(&messages, &id, case.wants, &case.schema, seed);
                drafted += answer.reply.drafted_tokens;
                check.answers.push(answer);
            }
        }
        check.number("drafted tokens under a schema", drafted);
        let ask = "I'm cooking dinner for six on Saturday. Suggest one main course.";
        let mut messages = vec![Message::user(ask)];
        let first = self.ask(&project, &messages, how);
        messages.push(Message::new("assistant", first.text.as_str()));
        check.answers.push(judged(
            "before the form in a conversation",
            ask,
            first,
            &Expected::default(),
            ask,
        ));
        messages.push(Message::user("Put that into the form."));
        let dish = object(
            json!({"dish": {"type": "string"}, "minutes": {"type": "integer"}, "vegetarian": {"type": "boolean"}}),
        );
        let filled = form(&messages, "form", &[], &dish, 1);
        messages.push(Message::new("assistant", filled.reply.text.as_str()));
        check.answers.push(filled);
        let ask = "Thanks! What drink goes with it?";
        messages.push(Message::user(ask));
        let after = self.ask(&project, &messages, how);
        check.number("drafted tokens after the form", after.drafted_tokens);
        if drafts {
            check.require(
                drafted > 0,
                "a plain answer was drafted, and none under a schema",
            );
            check.require(
                after.drafted_tokens > 0,
                "a plain answer was drafted before the forms, and none after them",
            );
        } else {
            check.note("no plain answer was drafted here, so drafting under a schema and after a form wasn't checked");
        }
        let mut after = judged("after the form", ask, after, &Expected::default(), ask);
        if after.reply.text.trim_start().starts_with('{') {
            after.flags.push("it is still filling in the form".into());
        }
        check.answers.push(after);
        Ok(())
    }
}

/// Reads a stream to its end. One that breaks off before its response ended keeps its words beside why.
async fn read_all(mut stream: Sse) -> Sse {
    let broke = loop {
        match stream.read().await {
            Ok(true) => {}
            Ok(false) => break "the stream ended before its response did".to_owned(),
            Err(error) => break error.to_string(),
        }
    };
    if stream.whole.is_none() {
        stream.whole = Some(stream.reply.streamed.clone());
        stream.reply.failure = Some(broke);
    }
    stream
}

fn first_word_is(
    mut answer: Answer,
    words: &[String],
    messages: Vec<Message>,
    thinking: bool,
) -> Answer {
    if !starts(&answer.reply.text, words) {
        answer
            .flags
            .push(format!("doesn't start with {}", words.join(" or ")));
    }
    answer.turn = Some(Turn { messages, thinking });
    answer
}

/// How many words make a prompt of `size` tokens or up to 63 fewer, and how many it is, as `measure` counts them.
fn fit(
    size: u64,
    measure: impl Fn(usize) -> Result<u64, JourneyError>,
) -> Result<(usize, u64), JourneyError> {
    let mut count = size as usize * 2 / 3;
    for _ in 0..16 {
        let tokens = measure(count)?;
        if (size.saturating_sub(63)..=size).contains(&tokens) {
            return Ok((count, tokens));
        }
        let more = (size as i64 - 31 - tokens as i64) * 2 / 3;
        count = count.saturating_add_signed(more as isize).max(1);
    }
    Err(JourneyError::Assertion(format!(
        "no text was found that makes a prompt of about {size} tokens"
    )))
}
