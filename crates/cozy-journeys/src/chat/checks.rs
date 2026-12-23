//! The eleven checks. Each finds its own faults; what needs llama.cpp to judge is kept with its turn, and scored after.
use std::{collections::BTreeSet, rc::Rc, time::Instant};

use serde_json::Value;

use super::{
    content::{Expected, Message, Talk, opening, passage, questions, short_chunks, talk},
    drive::{Chat, How, Reply, Responses, Sse, Target, Typed},
    judge::{Script, flags, holds, slips, starts},
    report::{Answer, Check, Other, Turn},
};
use crate::harness::{GpuLimitGuard, JourneyError, ScratchProject, random_hex};

type Done = Result<(), JourneyError>;

pub(super) const ALL: std::ops::RangeInclusive<u8> = 1..=11;
/// What must pass before a change to the LLM path merges.
pub(super) const SHORT: std::ops::RangeInclusive<u8> = 1..=3;

const TITLES: [&str; 11] = [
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

    /// Keeps `reply` to `say`; false when it failed, and the conversation can't go on.
    fn add(&mut self, say: String, reply: Reply) -> bool {
        self.messages.extend([
            Message::user(say),
            Message::new("assistant", reply.text.as_str()),
        ]);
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
    fn whole(&self, check: &mut Check) {
        let (had, all) = (self.replies.len(), self.talk.turns.len());
        check.require(
            had == all,
            format!("the conversation ended at turn {had} of {all}"),
        );
        let tokens = self.replies.last().map_or(0, |reply| reply.prompt_tokens);
        check.require(
            tokens >= self.talk.min_prompt_tokens,
            format!(
                "its last prompt is {tokens} tokens; at least {} were wanted",
                self.talk.min_prompt_tokens
            ),
        );
        check.number("last prompt, tokens", tokens);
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
    /// What `cozy run` is answered by ([`served`]).
    pub(super) served: String,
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
            8 => self.history(&mut check, ""),
            9 => self.two_chats(&mut check),
            10 => self.small_memory(&mut check),
            _ => self.mtp(&mut check),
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

    /// Asks and never gives up: an answer that couldn't be had is one that failed.
    fn ask(&self, project: &ScratchProject, messages: &[Message], how: How<'_>) -> Reply {
        self.target
            .ask(project, messages, how)
            .unwrap_or_else(|error| Reply {
                failure: Some(error.to_string()),
                ..Reply::default()
            })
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

    /// The conversation through one `cozy chat`, at the model's published settings.
    fn converse(&self, project: &ScratchProject) -> Result<Talked, JourneyError> {
        let mut talked = Talked::new(talk(self.full)?);
        let mut chat = Chat::open(
            &self.target,
            project,
            &talked.talk.system,
            How {
                max_tokens: MOST,
                ..How::default()
            },
        )?;
        for n in 0..talked.talk.turns.len() {
            let say = talked.talk.turns[n].say.clone();
            let reply = chat.say(&say).unwrap_or_else(|error| Reply {
                failure: Some(error.to_string()),
                ..Reply::default()
            });
            eprintln!(
                "cozy-journeys chat:   turn {}: {} tokens in {} ms",
                n + 1,
                reply.completion_tokens,
                reply.total_ms
            );
            if !talked.add(say, reply) {
                break;
            }
        }
        if let Err(error) = chat.close() {
            // A failed scripted turn also makes the process exit unsuccessfully.
            // Keep the actual turn and all previous answers in the report.
            let Some(failure) = talked.replies.last_mut().and_then(|reply| reply.failure.as_mut()) else {
                return Err(error);
            };
            failure.push_str(&format!(" (cozy chat exited with {error})"));
        }
        Ok(talked)
    }

    fn chatted(&mut self, check: &mut Check) -> Result<Rc<Talked>, JourneyError> {
        if let Some(chatted) = &self.chatted {
            return Ok(chatted.clone());
        }
        let project = self.target.project("conversation")?;
        let chatted = Rc::new(self.converse(&project)?);
        if let Some(last) = chatted.replies.last().filter(|reply| !reply.run.is_empty()) {
            let by = served(&self.target.show(&project, &last.run)?);
            check.require(by == self.served, format!("cozy chat was answered by {by:?}, not {:?}: it takes no --lane, so name the checkpoint with --model", self.served));
        }
        self.one_checkpoint(check, &project, &chatted, "")?;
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
    ) -> Done {
        let mut by: Vec<String> = vec![];
        for reply in talked.replies.iter().filter(|reply| !reply.run.is_empty()) {
            let answered = served(&self.target.show(project, &reply.run)?);
            if by.last() != Some(&answered) {
                by.push(answered);
            }
        }
        let by = by.join(", then ");
        check.require(
            !by.contains(", then "),
            format!("{at}one conversation was answered by {by}"),
        );
        check.note(format!("{at}answered by {by}"));
        Ok(())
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
                let how = How {
                    max_tokens: MOST,
                    seed: u64::from_str_radix(&random_hex(6), 16).ok(),
                    ..How::default()
                };
                flags(&self.ask(project, &talked.asked(n), how), expected, &heard)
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

    /// The same conversation, greedy and through `cozy run`, so that its turns can be asked again.
    fn repeatable(&mut self) -> Result<Rc<Talked>, JourneyError> {
        if let Some(greedy) = &self.greedy {
            return Ok(greedy.clone());
        }
        let project = self.target.project("repeatable")?;
        let mut talked = Talked::new(talk(self.full)?);
        for n in 0..talked.talk.turns.len() {
            let say = talked.talk.turns[n].say.clone();
            let mut messages = talked.messages.clone();
            messages.push(Message::user(say.as_str()));
            let reply = self.ask(&project, &messages, How::greedy(MOST));
            if !talked.add(say, reply) {
                break;
            }
        }
        let greedy = Rc::new(talked);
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
        chatted.whole(check);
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
        kept.whole(check);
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
            .await?;
            let run = self.target.show(&project, &reply.run)?;
            self.check_response_placement(check, &run);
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

    // Project pins can fall back to a different machine if the pinned machine is gone.
    fn check_response_placement(&self, check: &mut Check, run: &Value) {
        let machine = run["machine"].as_str().unwrap_or_default();
        check.require(
            machine == self.target.machine,
            format!("Responses ran on {machine:?}, expected {:?}", self.target.machine),
        );
        if run["status"] == "completed" {
            let actual = served(run);
            check.require(
                !actual.is_empty() && actual == self.served,
                format!("Responses used {actual:?}, expected {:?}", self.served),
            );
        }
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
        .await?;
        let brisk_run = self.target.show(&project, &brisk.reply.run)?;
        self.check_response_placement(check, &brisk_run);
        let brisk_ms = took(&brisk_run);
        let mut slow = responses
            .stream(&self.target, &project, &count, how)
            .await?;
        while slow.reply.pieces == 0 && slow.read().await? {}
        let slow_run = self.settled(&project, &slow.reply.run)?;
        self.check_response_placement(check, &slow_run);
        let slow_ms = took(&slow_run);
        let Sse {
            whole, mut reply, ..
        } = read_all(slow).await?;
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
        self.check_response_placement(check, &run);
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
    fn history(&self, check: &mut Check, at: &str) -> Done {
        self.stop_halfway(check, at)?;
        let project = self.target.project("again")?;
        let mut chat = Chat::open(
            &self.target,
            &project,
            SYSTEM,
            How {
                max_tokens: MOST,
                ..How::default()
            },
        )?;
        let named = |what: &str| format!("{at}{what}");

        let ask =
            "Name three animals that live in Portugal, one on each line, with no other words.";
        let first = chat.say(ask)?;
        let again = chat.say("/retry")?;
        check.require(
            again.run != first.run,
            format!("{at}/retry gave the first answer's run again"),
        );
        check.require(again.prompt_tokens == first.prompt_tokens, format!("{at}/retry asked with {} prompt tokens, not {}: the answer it replaces was still in them", again.prompt_tokens, first.prompt_tokens));
        let animal = again
            .text
            .trim()
            .lines()
            .next()
            .unwrap_or_default()
            .trim_matches(|c: char| !c.is_alphabetic())
            .to_owned();
        let room = again.prompt_tokens + again.completion_tokens + 48;
        check.answers.push(judged(
            &named("Asked"),
            ask,
            first,
            &Expected::default(),
            ask,
        ));
        check.answers.push(judged(
            &named("Answered again"),
            ask,
            again,
            &Expected::default(),
            ask,
        ));
        let ask = "Which animal is first on your list? Reply with only its name.";
        let next = chat.say(ask)?;
        check.require(next.prompt_tokens <= room, format!("{at}after /retry the next prompt is {} tokens, over {room}: both answers are in it", next.prompt_tokens));
        check.answers.push(judged(
            &named("After answering again"),
            ask,
            next,
            &wanting(&[animal.as_str()]),
            ask,
        ));

        chat.send("/new")?;
        let ask = "My dog is called Rex and he is four years old. Please remember that.";
        check.answers.push(judged(
            &named("Before the edit"),
            ask,
            chat.say(ask)?,
            &Expected::default(),
            ask,
        ));
        let ask = "My dog is called Bruno and he is four years old. Please remember that.";
        check.answers.push(judged(
            &named("Edited"),
            ask,
            chat.say(&format!("/edit {ask}"))?,
            &Expected::default(),
            ask,
        ));
        let ask = "What is my dog called? Reply with only the name.";
        let mut answer = judged(
            &named("After the edit"),
            ask,
            chat.say(ask)?,
            &wanting(&["Bruno"]),
            ask,
        );
        if holds(&answer.reply.text, "Rex") {
            answer
                .flags
                .push("it knows the name that was edited away".into());
        }
        check.answers.push(answer);
        chat.close()
    }

    fn stop_halfway(&self, check: &mut Check, at: &str) -> Done {
        let project = self.target.project("stop")?;
        let mut typed = Typed::open(&self.target, &project, SYSTEM, How::greedy(8192))?;
        typed.line(COUNT)?;
        self.target.wait_for_words(&project, 300)?;
        typed.ctrl_c()?;
        let kept = typed.conversation()?;
        let stopped = self.target.newest(&project)?.unwrap_or_default();
        check.require(
            stopped["status"] == "canceled",
            format!(
                "{at}Ctrl-C left the run {}, not canceled",
                stopped["status"]
            ),
        );
        let partial = kept
            .last()
            .filter(|message| message.role == "assistant")
            .map(|message| message.text.clone())
            .unwrap_or_default();
        let numbers: Vec<u64> = partial
            .split_whitespace()
            .filter_map(|word| word.parse().ok())
            .collect();
        check.require(partial.len() >= 300 && !numbers.contains(&1000), format!("{at}the answer stopped halfway holds {} bytes: at least 300 had been written, and not all of it", partial.len()));
        check.answers.push(Answer {
            id: format!("{at}Stopped halfway"),
            asked: COUNT.into(),
            reply: Reply {
                text: partial,
                ..Reply::recorded(&stopped)
            },
            ..Answer::default()
        });

        let ask = "Which number had you reached when I stopped you? Reply with only that number.";
        typed.line(ask)?;
        let said = typed
            .conversation()?
            .pop()
            .map(|message| message.text)
            .unwrap_or_default();
        let run = self.target.newest(&project)?.unwrap_or_default();
        let mut answer = judged(
            &format!("{at}After stopping"),
            ask,
            Reply::recorded(&run),
            &Expected::default(),
            ask,
        );
        // Its last number may have been cut in two, so one that is a few short is right as well.
        let near = numbers.last().zip(
            said.split(|c: char| !c.is_ascii_digit())
                .find_map(|word| word.parse::<u64>().ok()),
        );
        if near.is_none_or(|(last, said)| {
            last.abs_diff(said) > 3
                && numbers
                    .iter()
                    .rev()
                    .nth(1)
                    .is_none_or(|last| last.abs_diff(said) > 3)
        }) {
            answer
                .flags
                .push(format!("it had reached {:?}", numbers.last()));
        }
        if answer.reply.prompt_tokens < numbers.len() as u64 {
            answer.flags.push(format!(
                "its prompt of {} tokens can't hold the {} numbers it had written",
                answer.reply.prompt_tokens,
                numbers.len()
            ));
        }
        check.answers.push(answer);
        typed.quit()
    }

    /// 9. Two chats at once, a picture rendered between their turns, and one ends.
    fn two_chats(&mut self, check: &mut Check) -> Done {
        const CODE: &str = "What is the code word of this conversation? Reply with only the word.";
        let project = self.target.project("two_chats")?;
        let how = How {
            max_tokens: MOST,
            ..How::default()
        };
        let words = ["marigold", "thunderbolt"];
        let mut chats = [
            Chat::open(&self.target, &project, SYSTEM, how)?,
            Chat::open(&self.target, &project, SYSTEM, how)?,
        ];
        let tell = words.map(|word| format!("The code word of this conversation is {word}. Remember it. Now write a story of about 150 words about a lighthouse, without the code word."));
        both(
            check,
            &mut chats,
            "at once",
            [&tell[0], &tell[1]],
            [None, None],
        )?;
        both(
            check,
            &mut chats,
            "at once, asked",
            [CODE, CODE],
            words.map(Some),
        )?;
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
        both(
            check,
            &mut chats,
            "after the picture",
            [CODE, CODE],
            words.map(Some),
        )?;

        let [first, mut left] = chats;
        first.close()?;
        let ask = "Write a story of about 150 words about a train.";
        let answer = judged(
            "The second chat, once the first has ended",
            ask,
            left.say(ask)?,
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
        check.number("loading after the first chat ended, ms", loading);
        check.require(answer.reply.cached_tokens > 0, "the remaining chat lost its entire saved prefix");
        check.require(
            !stages.into_iter().flatten().any(|stage| stage["name"] == "construction"),
            "the second chat rebuilt the model after the first ended",
        );
        check.require(loading <= writing, format!("after the first chat ended, the second spent {loading:.0} ms loading and {writing:.0} ms answering: its weights were dropped"));
        check.answers.push(answer);
        left.close()
    }

    /// 10. Checks 3 and 8 with less GPU memory: right answers, or a reason. Setting a limit restarts the machine with the
    /// model loaded, and a question asked at that moment is answered too.
    fn small_memory(&mut self, check: &mut Check) -> Done {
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
            let reply = reply.unwrap_or_else(|error| Reply {
                failure: Some(error.to_string()),
                ..Reply::default()
            });
            check.answers.push(judged(
                &format!("{limit}: asked while the machine restarted"),
                ask,
                reply,
                &wanting(&["Oslo"]),
                ask,
            ));
            let done = self.within(check, limit);
            guard.restore(&self.target.runner)?;
            if let Err(error) = done {
                check.fail(format!("{limit}: {error}"));
            }
        }
        Ok(())
    }

    fn within(&self, check: &mut Check, limit: &str) -> Done {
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
        self.history(check, &format!("{limit}: "))
    }

    fn talk_within(&self, check: &mut Check, limit: &str, project: &ScratchProject) -> Done {
        let talked = self.converse(project)?;
        if let Err(error) = self.one_checkpoint(check, project, &talked, &format!("{limit}: ")) {
            check.fail(format!("{limit}: {error}"));
        }
        let answers = self.sampled(check, project, &talked, &format!("{limit}: "));
        // A controlled capacity stop returns a partial answer and finish reason.
        // A failed run or empty answer must keep its original flags.
        talked.whole(check);
        check
            .answers
            .extend(answers.into_iter().map(|answer| Answer {
                id: format!("{limit}: {}", answer.id),
                ..answer
            }));
        Ok(())
    }

    /// 11. The answers of checks 1 and 3 with drafted tokens are those without. Drafting is asked for by name: left to itself, a
    /// chat keeps its saved prefix instead.
    fn mtp(&mut self, check: &mut Check) -> Done {
        let how = |most: u32| How {
            draft: Some("force:3"),
            ..How::greedy(most)
        };
        let project = self.target.project("mtp")?;
        let refused = match self
            .target
            .ask(&project, &[Message::user("What is 2 + 2?")], how(32))
        {
            Ok(reply) if reply.ignored.iter().any(|field| field == "draft_policy") => {
                Some("it ignores the input".to_owned())
            }
            Ok(reply) => reply.failure.filter(|why| why.contains("draft_policy")),
            Err(error) if error.to_string().contains("draft_policy") => Some(error.to_string()),
            Err(error) => return Err(error),
        };
        if let Some(why) = refused {
            check.blocked = Some(format!(
                "{} takes no `draft_policy`, so MTP can't be turned on from outside: {why}",
                self.target.function
            ));
            return Ok(());
        }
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
        let mut drafted = 0;
        let mut drafted_in_conversation = false;
        for plain in asked.iter().cloned().chain(turns) {
            let Some(turn) = plain.turn else { continue };
            // Words about a picture aren't drafted yet.
            if turn.messages.iter().any(|message| !message.pictures.is_empty()) {
                continue;
            }
            let reply = self.ask(&project, &turn.messages, how(MOST));
            check.require(plain.reply.failure.is_none() && !plain.reply.text.trim().is_empty(),
                format!("{}: the MTP-off comparison failed or returned no text", plain.id));
            check.require(plain.reply.drafted_tokens == 0,
                format!("{}: the baseline drafted {} tokens", plain.id, plain.reply.drafted_tokens));
            if turn.messages.iter().any(|message| message.role == "assistant") {
                drafted_in_conversation |= reply.drafted_tokens > 0;
            }
            drafted += reply.drafted_tokens;
            let differs = reply.text != plain.reply.text;
            let mut answer = judged(
                &plain.id,
                &plain.asked,
                reply,
                &Expected::default(),
                &format!("{}{}", plain.asked, plain.reply.text),
            );
            if differs {
                answer.other = Some(Other {
                    how: "with MTP off".into(),
                    text: plain.reply.text,
                    finish: plain.reply.finish,
                });
                answer.turn = Some(turn);
            }
            check.answers.push(Answer {
                pictures: plain.pictures,
                ..answer
            });
        }
        check.number("drafted tokens", drafted);
        if drafted > 0 {
            check.require(drafted_in_conversation, "no multi-turn answer drafted any tokens");
        }
        if drafted == 0 {
            check.blocked = Some("`draft_policy: force:3` was taken, but no token was drafted".into());
        }
        Ok(())
    }
}

/// Reads a stream to its end.
async fn read_all(mut stream: Sse) -> Result<Sse, JourneyError> {
    while stream.read().await? {}
    Ok(stream)
}

/// Asks each chat its own question at the same time. `own` is the word each must say, which the other never may.
fn both(
    check: &mut Check,
    chats: &mut [Chat; 2],
    when: &str,
    asks: [&str; 2],
    own: [Option<&str>; 2],
) -> Done {
    for (chat, ask) in chats.iter_mut().zip(asks) {
        chat.send(ask)?;
    }
    for (n, chat) in chats.iter_mut().enumerate() {
        let expected = own[n].map_or_else(Expected::default, |word| wanting(&[word]));
        let mut answer = judged(
            &format!("Chat {} {when}", n + 1),
            asks[n],
            chat.hear()?,
            &expected,
            asks[n],
        );
        if let Some(other) = own[1 - n].filter(|other| holds(&answer.reply.text, other)) {
            answer
                .flags
                .push(format!("it knows the other chat's code word, {other}"));
        }
        check.answers.push(answer);
    }
    Ok(())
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
