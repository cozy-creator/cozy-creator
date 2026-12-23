//! A run's words as one follower of its events hears them: each once, and never two attempts' joined as one answer.
use std::collections::BTreeMap;

use super::Event;

/// What a follower heard of each item's words, and of its thinking, from their first byte: all of it one attempt's.
#[derive(Clone, Debug, Default)]
pub struct Heard {
    attempt: u32,
    said: BTreeMap<(String, bool), String>,
}

/// What an event says to a follower ([`Heard::hear`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum News {
    /// The event as it now stands: an event of anything but words, or words that go on from those heard.
    On,
    /// Words of a later attempt, from its answer's start: all that was heard before is no part of it.
    Over,
    /// Nothing it hasn't heard.
    Known,
    /// Words before the event's were missed. A stream opened again says them all from the start.
    Missed,
}

impl Heard {
    /// What `event` says that wasn't heard before: words heard already are cut from it.
    pub fn hear(&mut self, event: &mut Event) -> News {
        let (attempt, key, delta, at) = match event {
            Event::OutputTextDelta {
                attempt,
                item_id,
                delta,
                byte_offset,
                ..
            } => (
                *attempt,
                (item_id.clone(), false),
                delta,
                byte_offset.as_mut(),
            ),
            Event::ReasoningTextDelta {
                attempt,
                item_id,
                delta,
                byte_offset,
                ..
            } => (*attempt, (item_id.clone(), true), delta, Some(byte_offset)),
            _ => return News::On,
        };
        if delta.is_empty() || attempt < self.attempt {
            return News::Known;
        }
        let over = attempt > self.attempt && !self.said.is_empty();
        if over && at.as_ref().is_some_and(|at| **at > 0) {
            return News::Missed;
        }
        if over {
            self.said.clear();
        }
        self.attempt = attempt;
        let heard = self.said.get(&key).map_or(0, String::len);
        if let Some(at) = at {
            let Some(known) = usize::try_from(*at)
                .ok()
                .and_then(|at| heard.checked_sub(at))
            else {
                return News::Missed;
            };
            if known >= delta.len() || !delta.is_char_boundary(known) {
                return News::Known;
            }
            delta.drain(..known);
            *at = heard as u64;
        }
        self.said.entry(key).or_default().push_str(delta);
        if over { News::Over } else { News::On }
    }

    /// The attempt it heard; 0 before any word.
    pub fn attempt(&self) -> u32 {
        self.attempt
    }

    /// The result can confirm a repeated answer, but it contains no reasoning to
    /// confirm that a replacement attempt repeated a previous thought.
    pub fn stale_reasoning(&self, run: &super::Run) -> bool {
        run.retry.as_ref().is_some_and(|retry| {
            retry.attempt > self.attempt && retry.replayed_reasoning != Some(self.attempt)
        })
            && self.said.keys().any(|(_, thinking)| *thinking)
    }

    /// What it heard of `item`'s words, from their start.
    pub fn words(&self, item: &str) -> &str {
        self.said
            .get(&(item.to_owned(), false))
            .map_or("", String::as_str)
    }

    /// What `text`, `item`'s words whole as its run's result holds them, adds to those heard, blank space at their ends aside. None:
    /// it is another answer, not the one heard.
    pub fn rest<'a>(&self, item: &str, text: &'a str) -> Option<&'a str> {
        let heard = self.words(item);
        text.strip_prefix(heard)
            .or_else(|| text.trim().strip_prefix(heard.trim()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn older_calcifer_text_without_an_attempt_still_streams() {
        let mut event = serde_json::from_str::<Event>(
            r#"{"type":"output_text.delta","output_index":0,"item_id":"text","delta":"hello"}"#,
        ).unwrap();
        let mut heard = Heard::default();
        assert_eq!(heard.hear(&mut event), News::On);
        assert_eq!(heard.words("text"), "hello");
    }

    fn words(attempt: u32, delta: &str, at: u64) -> Event {
        Event::OutputTextDelta {
            attempt,
            output_index: 0,
            item_id: "text".into(),
            delta: delta.into(),
            part_index: Some(0),
            sequence: Some(0),
            byte_offset: Some(at),
        }
    }

    fn thought(attempt: u32, delta: &str, at: u64) -> Event {
        Event::ReasoningTextDelta {
            attempt,
            output_index: 0,
            item_id: "text".into(),
            delta: delta.into(),
            byte_offset: at,
        }
    }

    #[test]
    fn words_are_heard_once_and_a_later_attempt_starts_them_over() {
        let mut heard = Heard::default();
        let mut hear = |mut event: Event| {
            let news = heard.hear(&mut event);
            (news, event, heard.words("text").to_owned())
        };
        assert_eq!(hear(thought(1, "a fox?", 0)).0, News::On);
        assert_eq!(
            hear(words(1, "The 🦊", 0)),
            (News::On, words(1, "The 🦊", 0), "The 🦊".into())
        );
        assert_eq!(
            hear(words(1, "🦊 is", 4)),
            (News::On, words(1, " is", 8), "The 🦊 is".into())
        );
        assert_eq!(hear(words(1, "The", 0)).0, News::Known);
        assert_eq!(hear(words(1, "red", 20)).0, News::Missed);
        // Another attempt's words are never put after the first's, wherever they begin.
        assert_eq!(hear(words(2, " runs", 11)).0, News::Missed);
        assert_eq!(
            hear(words(2, "A cat", 0)),
            (News::Over, words(2, "A cat", 0), "A cat".into())
        );
        assert_eq!(hear(words(1, " red", 11)).0, News::Known);
        assert_eq!(hear(thought(2, "a cat?", 0)).0, News::On);
        assert_eq!(hear(words(2, " sat", 5)).2, "A cat sat");
        assert_eq!(heard.rest("text", "A cat sat down\n"), Some(" down\n"));
        assert_eq!(heard.rest("text", "The fox"), None);
    }
}
