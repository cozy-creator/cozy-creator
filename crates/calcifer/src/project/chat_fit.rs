//! A chat made to fit its model (cl-1543): before a question is sent that may not fit, or once its model refused it for that, the model
//! that answered last sums up the older turns (`compaction`), as an ordinary run of the project. The question waits for it as it waits to
//! be sent, so stopping it stops that run too, and a restart finds the run it had under the same key.
use std::collections::BTreeSet;

use api::{
    calcifer::Status,
    error::{Error, Kind},
    ids::RunId,
};
use futures_util::FutureExt as _;
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};

use super::{
    GONE, Project, Walk, binder,
    chat::{self, Turn, View},
    folder::{Lock, Owed, Target, Version},
    format::{Doc, ENHANCED, REWRITER, Standing},
    functions,
    host::{self, Package},
    inner,
};
use crate::compaction::{self, Room, Talk};

/// The fields that say which model answers.
const MODELS: [&str; 2] = ["models", "lora"];

/// A chat's question on its way: its box as its render has it, its call as it was bound, and whether it's still wanted.
pub(super) struct Asking<'a> {
    /// Its take's key.
    pub key: &'a str,
    pub name: &'a str,
    pub doc: &'a Doc,
    pub i: usize,
    pub stand: &'a [Standing],
    pub lock: &'a Lock,
    pub target: &'a Target,
    /// Someone waits for the answer.
    pub waited: bool,
    pub stands: &'a (dyn Fn(&Owed) -> bool + Send + Sync),
    /// Its place among the runs sent with it, which don't wait for a summary.
    pub member: &'a host::Member,
}

/// One of a package's functions as a chat calls it.
struct Model {
    package: Package,
    made: Map<String, Value>,
    prompt: String,
    input: Map<String, Value>,
}

/// The run a question waits for, as long as it does.
struct Summing<'a>(&'a Project, &'a str);

impl<'a> Summing<'a> {
    fn new(project: &'a Project, key: &'a str, run: &RunId) -> Self {
        project.summing.lock().expect("summing lock").insert(key.to_owned(), run.clone());
        crate::events::project_settled(&project.folder.dir);
        Self(project, key)
    }
}

impl Drop for Summing<'_> {
    fn drop(&mut self) {
        self.0.summing.lock().expect("summing lock").remove(self.1);
    }
}

fn stopped() -> Error {
    Error::new(Kind::Conflict, host::CANCELED, "The question was stopped.")
}

/// A function's name without its release.
fn function(tool: &str) -> &str {
    tool.split('@').next().unwrap_or(tool)
}

impl Walk {
    /// What the model of `asking`'s question, `turn`, is sent before it: `view`, or its latest turns and a summary of the others, which
    /// `turn` then keeps, when all of it doesn't fit. `input` is its call of `package`'s function, whose question is its field `prompt`.
    /// With it, a line for a summary that failed, when the question may fit without.
    pub(super) async fn fitted(&self, asking: &Asking<'_>, package: &Package, prompt: &str, input: &Map<String, Value>, refused: Option<Room>, turn: &mut Turn, view: View) -> Result<(View, Option<String>), Error> {
        let Asking { name, lock, doc, i, .. } = *asking;
        let Some(last) = turn.after.as_ref().and_then(|after| lock.asset(name)?.by_id(after)) else { return Ok((view, None)) };
        let made = &doc.assets[i].made;
        let tool = package.maker()?.map(|maker| maker.target()).unwrap_or_default();
        let same = last.tool.as_deref().map(function) == Some(function(&tool)) && MODELS.iter().all(|field| last.fields.as_ref().and_then(|fields| fields.get(*field)) == made.get(*field));
        let left = last.turn.as_ref().and_then(|turn| turn.room);
        let Some(room) = refused.or(left.filter(|room| same && room.tight())) else { return Ok((view, None)) };
        asking.member.leave();
        let compacted = async {
            let model = match same {
                true => Model { package: package.clone(), made: made.clone(), prompt: prompt.to_owned(), input: input.clone() },
                // It can't read all of it: the model that answered last could.
                false => self.answered(asking, last).await?,
            };
            let asked = chat::line(lock.asset(name).expect("its answer was found"), last).0.into_iter().find(|(_, turn)| turn.asks()).map(|(_, turn)| turn.words().to_owned());
            let talk = Talk {
                input: &model.input,
                prompt: Some(&model.prompt),
                max_tokens: model.package.maker()?.is_some_and(|maker| maker.accepts.contains("max_tokens")),
                messages: view.messages.clone(),
                next: refused.map(|_| json!({"text": input.get(prompt)})),
                asked: asked.unwrap_or_default(),
                room,
                reads: if same { room.limit } else { left.map_or(u64::MAX, |left| left.limit) },
            };
            let run = |input| self.summed(asking, &model, input).boxed();
            compaction::compact(talk, &run).await
        };
        match compacted.await {
            Ok(Some(compacted)) => {
                let summed = turn.summed.insert(view.summed(compacted));
                let view = chat::view(self.folder(), lock, name, &last.id, &turn.returned, Some(&*summed))?;
                Ok((view, None))
            }
            Ok(None) if refused.is_none() => Ok((view, None)),
            Ok(None) => {
                let said = format!("{name}: this question and the answer before it are more than its model can read at once ({} tokens, and it reads {} at most). Ask for less, or start a new conversation.", room.tokens, room.limit);
                Err(Error::new(Kind::Validation, compaction::TOO_LONG, said))
            }
            // Stopped, or its machine went: the question is placed again, and all of this with it.
            Err(error) if error.code == host::CANCELED || GONE.contains(&error.code.as_str()) => Err(error),
            Err(error) if refused.is_none() => Ok((view, Some(format!("{name}: Cozy couldn't sum up the older messages, so its model gets all of them: {}.", inner(&error.message))))),
            Err(error) => {
                let said = format!("{name}: this conversation is longer than its model can read, and Cozy couldn't sum up the older messages: {}. Answer again, or start a new conversation.", inner(&error.message));
                Err(Error::new(Kind::Conflict, error.code.clone(), said))
            }
        }
    }

    /// The call of its model that gave chat `asking`'s answer `last`, without a question. Its box may have another model by now.
    async fn answered(&self, asking: &Asking<'_>, last: &Version) -> Result<Model, Error> {
        let Asking { key, name, doc, i, stand, lock, target, .. } = *asking;
        let tool = last.tool.clone().unwrap_or_default();
        let gone = |why: &str| {
            let said = format!("{} answered last and is the one that could read all of it, but Cozy can't use it any more: {}", function(&tool), inner(why));
            Error::new(Kind::NotFound, compaction::FAILED, said)
        };
        let package = self.again(|| self.host.package(&target.hub, &tool, &self.folder().dir, &target.on, key, None)).await.map_err(|error| gone(&error.message))?;
        let maker = package.maker().map_err(|error| gone(&error.message))?.ok_or_else(|| gone("it isn't there"))?;
        let callable = package.callable(&maker.function).ok_or_else(|| gone("it isn't there"))?;
        let prompt = chat::prompt_of(&callable.request).ok_or_else(|| gone("it reads no conversation"))?.to_owned();
        let mut fields = last.fields.clone().unwrap_or_default();
        let made = MODELS.iter().filter_map(|field| Some(((*field).to_owned(), fields.remove(*field)?))).collect();
        for other in [ENHANCED, REWRITER] {
            fields.remove(other);
        }
        // Its own question is said already.
        fields.insert(prompt.clone(), json!("Go on"));
        let (reserved, title) = (package.reserved(), package.title());
        let gone_files = BTreeSet::new();
        let call = binder::Call { name, tool: &tool, package: &package.name, title: &title, callable: &callable, fields: &fields, reserved: &reserved, doc, own: Some(i), lock, stand, gone: &gone_files, pickup: None, inline: &[], enhanced: None };
        let mut input = binder::bind(&call)?.payload;
        functions::offered(name, &mut input, true)?;
        Ok(Model { package, made, prompt, input })
    }

    /// `input` answered by `model`, in a run of its own that `asking`'s question waits for: its result. The same asked again is the same
    /// run, for another take of the question or after a restart, unless that one came to nothing.
    async fn summed(&self, asking: &Asking<'_>, model: &Model, input: Map<String, Value>) -> Result<Value, Error> {
        let Asking { key, name, target, waited, stands, .. } = *asking;
        let maker = model.package.maker()?.ok_or_else(|| Error::new(Kind::NotFound, compaction::FAILED, "its model isn't there"))?;
        let digest = hex::encode(Sha256::digest(json!([maker.target(), model.made, input]).to_string()));
        let mut n = 0;
        let run = loop {
            let under = format!("compact-{}-{n}", &digest[..32]);
            match self.host.sent(&under)? {
                Some(run) if matches!(run.status, Status::Failed | Status::Canceled) || (run.status == Status::Completed && !compaction::wrote(run.result.as_ref())) => n += 1,
                Some(run) => break run,
                None => {
                    let ready = self.ready(&under, key, input, &model.package, name, &model.made, target, (waited, false), None).await?;
                    let submit = self.of_project(ready.submit);
                    break self.again(|| self.host.submit_same(&under, submit.clone())).await?;
                }
            }
        };
        let _summing = Summing::new(&self.project, key, &run.id);
        let wanted = || self.folder().walk_now().map(|walk| stands(&walk.walk));
        if !wanted()? {
            // Stopped before the run had an id to stop it by.
            self.project.unsummed(key, &self.host.api());
            return Err(stopped());
        }
        let ended = self.host.ended(&run.id).await?;
        match (ended.status, ended.reason) {
            (Status::Completed, _) => Ok(ended.result.unwrap_or_default()),
            _ if !wanted()? => Err(stopped()),
            (_, Some(reason)) => Err(Error::new(Kind::Unavailable, reason.code, reason.message)),
            (_, None) => Err(Error::new(Kind::Unavailable, compaction::FAILED, "the run that did was stopped")),
        }
    }
}

impl Project {
    /// Take `key`'s question waits for no summary any more: its run stops, unless another take waits for the same.
    pub(super) fn unsummed(&self, key: &str, api: &crate::api::Api) {
        let run = {
            let mut summing = self.summing.lock().expect("summing lock");
            summing.remove(key).filter(|run| !summing.values().any(|other| other == run))
        };
        if let Some(run) = run
            && let Err(error) = api.calcifer.cancel(&run)
        {
            tracing::warn!(%run, "canceling a summary nothing waits for: {error}");
        }
    }
}
