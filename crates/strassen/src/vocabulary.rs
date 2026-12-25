//! A tokenizer's tables: its tokens by text and by id, its merges and its Unigram scores.
//!
//! Built while `tokenizer.json` is read, without a JSON tree in between: 250,000 tokens and as many
//! merges would be over a million allocations. Every text lies once, in one buffer.

use std::fmt;
use std::hash::BuildHasher;

use hashbrown::hash_table::Entry;
use hashbrown::{DefaultHashBuilder, HashMap, HashTable};
use serde::de::{Deserialize, DeserializeSeed, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};

/// A symbol is a text's number here: a token's, or that of a part only the merges know.
#[derive(Debug, Clone, Default)]
pub(crate) struct Vocabulary {
    /// The texts of all symbols, one after another.
    text: String,
    /// Where each symbol's text ends.
    ends: Vec<usize>,
    /// Each symbol's token id.
    ids: Vec<Option<u32>>,
    by_text: HashTable<u32>,
    by_id: HashMap<u32, u32>,
    /// How many symbols are tokens.
    tokens: usize,
    /// `(left, right)` to `(rank, merged)`; all but the rank are symbols.
    merges: HashMap<(u32, u32), (u32, u32)>,
    hasher: DefaultHashBuilder,
}

/// Unigram pieces, in a vocabulary written as `[[text, score], ...]`.
#[derive(Debug, Clone, Default)]
pub(crate) struct Scores {
    /// Each symbol's best `(id, score)`.
    pieces: Vec<Option<(u32, f64)>>,
    pub(crate) lowest: Option<f64>,
    /// The longest piece, in bytes.
    pub(crate) longest: usize,
}

impl Vocabulary {
    fn text_of<'a>(text: &'a str, ends: &[usize], symbol: u32) -> &'a str {
        let at = symbol as usize;
        &text[at.checked_sub(1).map_or(0, |before| ends[before])..ends[at]]
    }

    pub(crate) fn text(&self, symbol: u32) -> &str {
        Self::text_of(&self.text, &self.ends, symbol)
    }

    pub(crate) fn symbol(&self, text: &str) -> Option<u32> {
        self.by_text
            .find(self.hasher.hash_one(text), |&s| self.text(s) == text)
            .copied()
    }

    /// A token's id.
    pub(crate) fn id(&self, token: &str) -> Option<u32> {
        self.ids[self.symbol(token)? as usize]
    }

    /// A token's text.
    pub(crate) fn token(&self, id: u32) -> Option<&str> {
        self.by_id.get(&id).map(|&symbol| self.text(symbol))
    }

    /// How many tokens there are.
    pub(crate) fn len(&self) -> usize {
        self.tokens
    }

    /// Every token's text and id.
    #[cfg(test)]
    pub(crate) fn tokens(&self) -> impl Iterator<Item = (&str, u32)> {
        let ids = self.ids.iter().enumerate();
        ids.filter_map(|(symbol, id)| Some((self.text(symbol as u32), (*id)?)))
    }

    /// The rank of merging two symbols, and the symbol it gives.
    pub(crate) fn merge(&self, left: u32, right: u32) -> Option<(u32, u32)> {
        self.merges.get(&(left, right)).copied()
    }

    pub(crate) fn has_merges(&self) -> bool {
        !self.merges.is_empty()
    }

    fn intern(&mut self, new: &str) -> u32 {
        let (text, ends, hasher) = (&mut self.text, &mut self.ends, &self.hasher);
        let slot = self.by_text.entry(
            hasher.hash_one(new),
            |&s| Self::text_of(text, ends, s) == new,
            |&s| hasher.hash_one(Self::text_of(text, ends, s)),
        );
        match slot {
            Entry::Occupied(known) => *known.get(),
            Entry::Vacant(free) => {
                let symbol = ends.len() as u32;
                free.insert(symbol);
                text.push_str(new);
                ends.push(text.len());
                self.ids.push(None);
                symbol
            }
        }
    }

    /// Gives a token its id, in place of the one it had.
    pub(crate) fn set_token(&mut self, token: &str, id: u32) {
        let symbol = self.intern(token);
        self.set_id(symbol, id);
    }

    fn set_id(&mut self, symbol: u32, id: u32) {
        if self.ids[symbol as usize].replace(id).is_none() {
            self.tokens += 1;
        }
        self.by_id.insert(id, symbol);
    }

    /// Adds a token that keeps the id it has if it is there already. Both ids lead to it.
    pub(crate) fn add_token(&mut self, token: &str, id: u32) {
        let symbol = self.intern(token);
        self.set_id(symbol, self.ids[symbol as usize].unwrap_or(id));
        self.by_id.insert(id, symbol);
    }

    /// Adds a merge written as `left right`; another line is passed over.
    pub(crate) fn add_merge_line(&mut self, rank: u32, line: &str) {
        if let Some((left, right)) = line.split_once(' ') {
            let (left, right) = (self.intern(left), self.intern(right));
            self.add_merge(rank, left, right);
        }
    }

    /// The first merge of a pair counts.
    fn add_merge(&mut self, rank: u32, left: u32, right: u32) {
        let mut merged = String::with_capacity(64);
        merged.push_str(self.text(left));
        merged.push_str(self.text(right));
        let merged = self.intern(&merged);
        self.merges.entry((left, right)).or_insert((rank, merged));
    }
}

impl Scores {
    pub(crate) fn get(&self, symbol: u32) -> Option<(u32, f64)> {
        *self.pieces.get(symbol as usize)?
    }

    pub(crate) fn remove(&mut self, symbol: u32) {
        if let Some(piece) = self.pieces.get_mut(symbol as usize) {
            *piece = None;
        }
    }

    /// Of a piece that is there twice the best score counts, of two equal ones the first.
    pub(crate) fn add(&mut self, vocabulary: &Vocabulary, symbol: u32, id: u32, score: f64) {
        self.lowest = Some(self.lowest.map_or(score, |lowest| lowest.min(score)));
        self.longest = self.longest.max(vocabulary.text(symbol).len());
        let at = symbol as usize;
        if self.pieces.len() <= at {
            self.pieces.resize(at + 1, None);
        }
        if self.pieces[at].is_none_or(|(_, best)| score > best) {
            self.pieces[at] = Some((id, score));
        }
    }
}

/// `tokenizer.json`: the vocabulary and the merges in their tables, the rest as it stands there.
pub(crate) struct Document {
    pub(crate) root: Value,
    /// `root.model` without `vocab` and `merges`.
    pub(crate) model: Value,
    pub(crate) vocabulary: Vocabulary,
    pub(crate) scores: Scores,
}

impl<'de> Deserialize<'de> for Document {
    fn deserialize<D: Deserializer<'de>>(from: D) -> Result<Self, D::Error> {
        struct Root;
        impl<'de> Visitor<'de> for Root {
            type Value = Document;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a tokenizer.json object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Document, A::Error> {
                let (mut root, mut model) = (Map::new(), None);
                while let Some(key) = map.next_key::<String>()? {
                    if key == "model" {
                        model = Some(map.next_value::<Model>()?);
                    } else {
                        root.insert(key, map.next_value()?);
                    }
                }
                let Model(model, vocabulary, scores) =
                    model.ok_or_else(|| A::Error::missing_field("model"))?;
                Ok(Document {
                    root: Value::Object(root),
                    model: Value::Object(model),
                    vocabulary,
                    scores,
                })
            }
        }
        from.deserialize_map(Root)
    }
}

struct Model(Map<String, Value>, Vocabulary, Scores);

impl<'de> Deserialize<'de> for Model {
    fn deserialize<D: Deserializer<'de>>(from: D) -> Result<Self, D::Error> {
        struct Fields;
        impl<'de> Visitor<'de> for Fields {
            type Value = Model;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("the model of a tokenizer.json")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Model, A::Error> {
                let mut model = Model(Map::new(), Vocabulary::default(), Scores::default());
                let mut has_vocab = false;
                while let Some(key) = map.next_key::<String>()? {
                    let Model(rest, vocabulary, scores) = &mut model;
                    match key.as_str() {
                        "vocab" => {
                            map.next_value_seed(ReadTokens(vocabulary, scores))?;
                            has_vocab = true;
                        }
                        "merges" => map.next_value_seed(ReadMerges(vocabulary))?,
                        _ => {
                            rest.insert(key, map.next_value()?);
                        }
                    }
                }
                if !has_vocab {
                    return Err(A::Error::missing_field("vocab"));
                }
                Ok(model)
            }
        }
        from.deserialize_map(Fields)
    }
}

/// Reads a text as a symbol.
struct ReadText<'a>(&'a mut Vocabulary);

impl<'de> DeserializeSeed<'de> for ReadText<'_> {
    type Value = u32;
    fn deserialize<D: Deserializer<'de>>(self, from: D) -> Result<u32, D::Error> {
        from.deserialize_str(self)
    }
}

impl Visitor<'_> for ReadText<'_> {
    type Value = u32;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a token's text")
    }
    fn visit_str<E: Error>(self, text: &str) -> Result<u32, E> {
        Ok(self.0.intern(text))
    }
}

/// Reads `{text: id, ...}`, or a Unigram model's `[[text, score], ...]`.
pub(crate) struct ReadTokens<'a>(pub(crate) &'a mut Vocabulary, pub(crate) &'a mut Scores);

impl<'de> DeserializeSeed<'de> for ReadTokens<'_> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, from: D) -> Result<(), D::Error> {
        from.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for ReadTokens<'_> {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a vocabulary, as a map or an array")
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while let Some(symbol) = map.next_key_seed(ReadText(self.0))? {
            self.0.set_id(symbol, map.next_value()?);
        }
        Ok(())
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        let mut id = 0;
        while let Some((symbol, score)) = seq.next_element_seed(ReadPiece(self.0))? {
            self.0.set_id(symbol, id);
            self.1.add(self.0, symbol, id, score);
            id += 1;
        }
        Ok(())
    }
}

/// Reads `[text, score]`.
struct ReadPiece<'a>(&'a mut Vocabulary);

impl<'de> DeserializeSeed<'de> for ReadPiece<'_> {
    type Value = (u32, f64);
    fn deserialize<D: Deserializer<'de>>(self, from: D) -> Result<(u32, f64), D::Error> {
        from.deserialize_seq(self)
    }
}

impl<'de> Visitor<'de> for ReadPiece<'_> {
    type Value = (u32, f64);
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a piece, as [text, score]")
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(u32, f64), A::Error> {
        let symbol = seq.next_element_seed(ReadText(self.0))?;
        let score = seq.next_element()?;
        symbol
            .zip(score)
            .ok_or_else(|| A::Error::custom("a piece without text or score"))
    }
}

/// Reads `[merge, ...]`, by rank.
struct ReadMerges<'a>(&'a mut Vocabulary);

impl<'de> DeserializeSeed<'de> for ReadMerges<'_> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, from: D) -> Result<(), D::Error> {
        from.deserialize_seq(self)
    }
}

impl<'de> Visitor<'de> for ReadMerges<'_> {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a list of merges")
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        let mut rank = 0;
        while seq.next_element_seed(ReadMerge(self.0, rank))?.is_some() {
            rank += 1;
        }
        Ok(())
    }
}

/// Reads one merge, `"left right"` or `["left", "right"]`, with its rank.
struct ReadMerge<'a>(&'a mut Vocabulary, u32);

impl<'de> DeserializeSeed<'de> for ReadMerge<'_> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, from: D) -> Result<(), D::Error> {
        from.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for ReadMerge<'_> {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a merge, as \"left right\" or [left, right]")
    }
    fn visit_str<E: Error>(self, line: &str) -> Result<(), E> {
        self.0.add_merge_line(self.1, line);
        Ok(())
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        let left = seq.next_element_seed(ReadText(self.0))?;
        let right = seq.next_element_seed(ReadText(self.0))?;
        let (left, right) = left
            .zip(right)
            .ok_or_else(|| A::Error::custom("a merge of fewer than two parts"))?;
        self.0.add_merge(self.1, left, right);
        Ok(())
    }
}
