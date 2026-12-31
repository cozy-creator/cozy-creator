//! Looks for ways to lose what somebody wrote in a draft: any steps on two computers and a third that joins late, with syncs in any order in between.
//! Every word typed has a mark of its own. One may only be gone if a computer that had it took it out.
use super::{*, texts::told, undo::{Computer, Dice, ask}};
use crate::project::{draft_takes, written::Boxed};
use serde_json::{Value, json};

const TOOL: &str = "flux.3-klein/image";
const BOXES: usize = 40;
const ROUNDS: usize = 9;
const IDS: [&str; 4] = ["a", "b", "c", "d"];

/// One box on one computer: what the box itself says, its open draft, and the words of the others.
#[derive(Debug, PartialEq)]
struct Now {
    says: String,
    open: Option<String>,
    closed: BTreeMap<String, String>,
}

fn now(held: &Boxed) -> Now {
    let words = |of: Option<&Value>| of.and_then(Value::as_str).unwrap_or_default().to_owned();
    let drafts = draft_takes::list(held);
    let open = drafts.iter().find(|draft| draft.active).map(|draft| draft.id.clone());
    Now { says: words(held.get("prompt")), open, closed: drafts.into_iter().filter(|draft| !draft.active).map(|draft| (draft.id, words(draft.fields.get("prompt")))).collect() }
}

fn marks(texts: impl IntoIterator<Item = impl AsRef<str>>) -> BTreeSet<String> {
    texts.into_iter().flat_map(|text| text.as_ref().split(|letter: char| !letter.is_alphanumeric()).filter(|word| word.starts_with('m')).map(str::to_owned).collect::<Vec<_>>()).collect()
}

impl Now {
    fn marks(&self) -> BTreeSet<String> {
        marks(self.closed.values().chain([&self.says]))
    }

    /// Each mark with each place it stands in.
    fn places(&self) -> BTreeSet<(String, String)> {
        let open = self.open.clone().unwrap_or_default();
        self.closed.iter().chain([(&open, &self.says)]).flat_map(|(place, text)| marks([text]).into_iter().map(|mark| (mark, place.clone()))).collect()
    }
}

struct Run<'a> {
    dice: Dice,
    typed: u32,
    /// For each box, what was done to it, and the marks that somebody who had them took out.
    trails: Vec<Vec<String>>,
    gone: Vec<BTreeSet<String>>,
    /// The marks of a text that didn't stand and that a person was told of (cl-1574), and those that a take has. The note goes once the text that stood is changed.
    noted: BTreeSet<String>,
    /// The boxes that have had a draft. What becomes of a text where there's none is another test's (`three_computers_rewrite_one_text_in_any_order`).
    with_drafts: BTreeSet<usize>,
    /// By mark, every place it has stood in, the box itself or a draft, and those of them that somebody cleared of it: gone, if that's all.
    stood: BTreeMap<String, BTreeSet<String>>,
    cleared: BTreeMap<String, BTreeSet<String>>,
    /// For each step in the history, the marks it brought and those it took out: Undo and Redo of it may take out no others.
    steps: BTreeMap<String, [BTreeSet<String>; 2]>,
    wrong: Vec<String>,
    f: &'a Fixture,
}

impl Run<'_> {
    fn here(&self, of: &Computer, at: usize) -> Now {
        of.0.folder.reading_boxes(|written| now(written.get(&format!("s{at}")).unwrap())).unwrap()
    }

    fn stands(&mut self, is: &Now) {
        for (mark, place) in is.places() { self.stood.entry(mark).or_default().insert(place); }
    }

    fn id(&self, of: &Computer, at: usize) -> String {
        of.0.folder.reading_boxes(|written| written.get(&format!("s{at}")).unwrap().id.clone()).unwrap()
    }

    fn mark(&mut self) -> String {
        self.typed += 1;
        format!("m{}", self.typed)
    }

    /// `text` with a word more somewhere, or written anew.
    fn wrote(&mut self, text: &str) -> String {
        let mut words: Vec<String> = text.split_whitespace().map(str::to_owned).collect();
        if words.is_empty() || self.dice.roll(3) == 0 {
            return (0..5).map(|_| self.mark()).collect::<Vec<_>>().join(" ");
        }
        let at = self.dice.roll(words.len() + 1);
        words.insert(at, self.mark());
        words.join(" ")
    }

    /// Any one step on box `at` of `of`.
    async fn step(&mut self, who: usize, of: &Computer, at: usize) {
        let was = self.here(of, at);
        let name = format!("assets/s{at}");
        let closed: Vec<(String, String)> = was.closed.clone().into_iter().collect();
        let any = (!closed.is_empty()).then(|| closed[self.dice.roll(closed.len())].clone());
        let shape = ["1:1", "3:2", "16:9"][self.dice.roll(3)];
        let (what, asks): (String, Vec<(&str, String, Value)>) = match (self.dice.roll(16), any) {
            (0..=2, _) => {
                let words = self.wrote(&was.says);
                (format!("writes {words:?}"), vec![("PATCH", name, json!({"fields": {"prompt": words}}))])
            }
            (3, _) => (format!("sets {shape}"), vec![("PATCH", name, json!({"fields": {"aspect_ratio": shape}}))]),
            (4 | 5, Some((id, words))) => {
                let words = self.wrote(&words);
                (format!("writes in {id} {words:?}"), vec![("PATCH", format!("{name}/drafts/{id}"), json!({"fields": {"prompt": words}}))])
            }
            (6, Some((id, _))) => (format!("sets {shape} in {id}"), vec![("PATCH", format!("{name}/drafts/{id}"), json!({"fields": {"aspect_ratio": shape}}))]),
            (7, Some((id, _))) => (format!("opens {id}"), vec![("PATCH", format!("{name}/drafts/{id}"), json!({"active": true}))]),
            // As the page does it: what's left first, none open, then the box's words, then which draft those are of.
            (8, Some((id, words))) => {
                let mut asks: Vec<_> = was.open.iter().map(|open| ("PUT", format!("{name}/drafts/{open}"), json!({"tool": TOOL, "fields": {"prompt": was.says}, "active": false}))).collect();
                if was.open.is_none() { asks.push(("PUT", format!("{name}/drafts/left{who}{at}"), json!({"tool": TOOL, "fields": {"prompt": was.says}, "active": false}))); }
                asks.push(("PATCH", name.clone(), json!({"fields": {"prompt": words}})));
                asks.push(("PUT", format!("{name}/drafts/{id}"), json!({"tool": TOOL, "fields": {"prompt": words}, "active": true})));
                (format!("goes to {id} as the page"), asks)
            }
            (9, _) if was.open.is_some() => ("closes its draft".into(), vec![("PATCH", format!("{name}/drafts/{}", was.open.clone().unwrap()), json!({"active": false}))]),
            (10, _) => {
                let ids: Vec<&str> = IDS.into_iter().filter(|id| was.open.as_deref() != Some(id) && !was.closed.contains_key(*id)).collect();
                if ids.is_empty() { return }
                let (id, words) = (ids[self.dice.roll(ids.len())], self.wrote(""));
                (format!("makes {id} {words:?}"), vec![("PUT", format!("{name}/drafts/{id}"), json!({"tool": TOOL, "fields": {"prompt": words}}))])
            }
            (11, Some((id, _))) => (format!("deletes {id}"), vec![("DELETE", format!("{name}/drafts/{id}"), Value::Null)]),
            (12 | 13, _) => {
                let id = self.id(of, at);
                let way = if self.dice.roll(3) == 0 { "redo" } else { "undo" };
                (way.into(), vec![("POST", format!("history/{way}"), json!({"scope": format!("node:{id}")}))])
            }
            // The open one, whose words are the box's own.
            (14, _) if was.open.is_some() => { let open = was.open.clone().unwrap(); (format!("deletes the open {open}"), vec![("DELETE", format!("{name}/drafts/{open}"), Value::Null)]) }
            // A take of one is there: that one goes, if it isn't open and says no more than its take.
            (15, _) => {
                let ids: Vec<&String> = was.closed.keys().chain(&was.open).collect();
                if ids.is_empty() { return }
                let (id, folder) = (ids[self.dice.roll(ids.len())], &of.0.folder);
                // Its words are the take's by now: the draft can go with any later change in the project, once it isn't open.
                self.noted.extend(marks([was.closed.get(id).unwrap_or(&was.says)]));
                let drafted = draft_takes::ask(&mut folder.written().unwrap(), &[format!("s{at}")], id).unwrap();
                folder.act(|| draft_takes::landed(folder, &format!("s{at}"), &format!("take-{}", self.trails[at].len()), &drafted)).unwrap();
                (format!("has a take of {id}"), vec![])
            }
            _ => return,
        };
        let mut went = None;
        for (method, path, body) in asks {
            let (status, said) = ask(method, of, &path, body).await;
            assert!(status == 200 || said.contains("history_empty"), "{method} {path}: {status} {said}");
            if matches!(what.as_str(), "undo" | "redo") && status == 200 {
                let said: Value = serde_json::from_str(&said).unwrap();
                went = said["entries"][0]["id"].as_str().map(str::to_owned);
            }
        }
        let is = self.here(of, at);
        if is.open.is_some() || !is.closed.is_empty() { self.with_drafts.insert(at); }
        let (had, has) = (was.marks(), is.marks());
        let out: BTreeSet<String> = &had - &has;
        match &went {
            Some(step) => {
                let may = &self.steps[step][usize::from(what == "redo")];
                let others: Vec<_> = out.difference(may).collect();
                if !others.is_empty() { self.wrong.push(format!("box s{at}: {who}'s {what} of {step} took out {others:?}, which weren't its own\n      was {was:?}\n      is {is:?}\n    {}", self.trails[at].join("\n    "))); }
                // What it brought back goes again the other way: another computer's text, too, where two were written anew (cl-1574).
                self.steps.get_mut(step).unwrap()[usize::from(what == "undo")].extend(&has - &had);
            }
            None => {
                let read: Value = serde_json::from_str(&ask("GET", of, &format!("history?limit=6&scope=node:{}", self.id(of, at)), Value::Null).await.1).unwrap();
                // What it wrote into the box is its own, also if a draft said that before. Opening one writes nothing.
                let (from, to) = if what.starts_with("opens") || what.starts_with("closes") { Default::default() } else { (marks([&was.says]), marks([&is.says])) };
                let brought: BTreeSet<String> = (&has - &had).into_iter().chain(&to - &from).collect();
                let took: BTreeSet<String> = out.iter().cloned().chain(&from - &to).collect();
                for entry in read["entries"].as_array().unwrap() {
                    self.steps.entry(entry["id"].as_str().unwrap().to_owned()).or_insert_with(|| [brought.clone(), took.clone()]);
                }
            }
        }
        self.gone[at].extend(out);
        let (had, has) = (was.places(), is.places());
        for (mark, place) in had.difference(&has) { self.cleared.entry(mark.clone()).or_default().insert(place.clone()); }
        for (mark, place) in has.difference(&had) { self.cleared.entry(mark.clone()).or_default().remove(place); }
        for now in [&was, &is] { self.stands(now); }
        self.trails[at].push(format!("{who} {what}\n      {is:?}"));
    }

    async fn sync(&mut self, who: usize, of: &Computer) {
        self.f.sync_open(&of.1, &of.0).await.unwrap();
        self.noted.extend(marks(told(of)));
        for at in 0..BOXES {
            let is = self.here(of, at);
            self.stands(&is);
            self.trails[at].push(format!("{who} syncs\n      {is:?}"));
        }
    }
}

/// Forty boxes at once, each with steps of its own. What went wrong, by the box.
async fn any_steps(seed: u64) -> Vec<String> {
    let f = Fixture::new().await;
    edit(&f.a, |_, written| {
        written.stamp_vocab();
        for at in 0..BOXES { written.added(&format!("s{at}"), TOOL, json!({"node_kind": "image", "prompt": format!("m0of{at} m1of{at} m2of{at} m3of{at}")}).as_object().unwrap()).unwrap(); }
    });
    f.replicas().await;
    let mut run = Run { dice: Dice(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1), typed: 0, trails: vec![vec![]; BOXES], gone: vec![BTreeSet::new(); BOXES], noted: BTreeSet::new(), with_drafts: BTreeSet::new(), stood: BTreeMap::new(), cleared: BTreeMap::new(), steps: BTreeMap::new(), wrong: vec![], f: &f };
    let mut computers = vec![calcifer(&f, "ca", &f.a).await, calcifer(&f, "cb", &f.b).await];
    let mut typed = vec![BTreeSet::<String>::new(); BOXES];
    let joins = 2 + run.dice.roll(ROUNDS - 3);
    for round in 0..ROUNDS {
        if round == joins {
            let c = f.home.path().join("C");
            f.clone_to(&c).await;
            computers.push(calcifer(&f, "cc", &c).await);
        }
        for at in 0..BOXES {
            for _ in 0..1 + run.dice.roll(2) {
                let who = run.dice.roll(computers.len());
                run.step(who, &computers[who], at).await;
                typed[at].extend(run.here(&computers[who], at).marks());
            }
        }
        for _ in 0..run.dice.roll(4) {
            let who = run.dice.roll(computers.len());
            run.sync(who, &computers[who]).await;
        }
    }
    for _ in 0..3 {
        for (who, of) in computers.iter().enumerate() { run.sync(who, of).await; }
    }
    let mut wrong: Vec<String> = std::mem::take(&mut run.wrong).into_iter().map(|one| format!("seed {seed}, {one}")).collect();
    let ends: Vec<_> = computers.iter().map(|of| {
        of.0.folder.reading_boxes(|written| (0..BOXES).map(|at| Value::Object(written.get(&format!("s{at}")).unwrap().map())).collect::<Vec<_>>()).unwrap()
    }).collect();
    for at in 0..BOXES {
        let mut says = |what: String| wrong.push(format!("seed {seed}, box s{at}: {what}\n    {}", run.trails[at].join("\n    ")));
        if ends.iter().any(|fields| fields[at] != ends[0][at]) {
            says(format!("the computers differ: {:#?}", ends.iter().map(|fields| &fields[at]).collect::<Vec<_>>()));
            continue;
        }
        let is = run.here(&computers[0], at);
        let there: BTreeSet<String> = &is.marks() | &run.noted;
        let lost: Vec<_> = typed[at].iter().filter(|mark| !there.contains(*mark) && !run.gone[at].contains(*mark) && !run.cleared.get(*mark).is_some_and(|cleared| cleared.is_superset(&run.stood[*mark]))).collect();
        if !lost.is_empty() && run.with_drafts.contains(&at) { says(format!("{lost:?} are nowhere, and nobody took them out")); }
        if is.says.trim().is_empty() { says("the box is blank".into()); }
        let open = &ends[0][at]["drafts"]["open"];
        if open.is_string() && is.open.as_deref() != open.as_str() { says(format!("{open} is open, and isn't there")); }
    }
    wrong
}

/// Whatever is written, set, opened, made, deleted, rendered and undone on two or three computers that sync in any order: they end with the same project, nothing
/// that was typed is gone but what somebody who had it took out, by Undo only what that step had brought, and no box is blank. Another seed: `any_steps(<seed>)`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn nothing_written_in_a_draft_is_lost_whatever_is_done() {
    search(1..=4).await;
}

/// The same on 2400 boxes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "takes ten minutes"]
async fn nothing_written_in_a_draft_is_lost_in_a_wide_search() {
    search(1..=60).await;
}

async fn search(seeds: std::ops::RangeInclusive<u64>) {
    let (began, boxes) = (std::time::Instant::now(), seeds.clone().count() * BOXES);
    let mut wrong = vec![];
    for seed in seeds { wrong.extend(any_steps(seed).await); }
    println!("{boxes} boxes in {:.1} s", began.elapsed().as_secs_f64());
    wrong.sort_by_key(String::len);
    let all: Vec<_> = wrong.iter().map(|one| one.lines().next().unwrap()).collect();
    assert!(wrong.is_empty(), "{} wrong:\n{}\nThe three shortest:\n{}", wrong.len(), all.join("\n"), wrong.iter().take(3).cloned().collect::<Vec<_>>().join("\n\n"));
}
