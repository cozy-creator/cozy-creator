//! A lock never waits on a machine that doesn't answer (cl-1064; Paul: "lock must succeed when asked"). While a lock waits on
//! `local`, its status is asked every second, given two to answer; three misses in a row and the lock goes on without it. The
//! project's runs there settle here as canceled, its view is ended, and the machine's clean-up is owed: the view's path (new at each
//! unlock), the project's id and its folder, in state.db until it's paid, nothing else of the project. Calcifer pays it when the
//! machine next answers, and before any new work goes to it: the project's runs there are cancelled, then every record of it goes. A
//! slow machine judged wrongly costs nothing but that deferred clean-up: its runs were ended by the lock, and it is told the rest when
//! it answers.
use std::{
    future::Future,
    path::{Path, PathBuf},
    sync::{Arc, atomic::Ordering},
    time::Duration,
};

use api::machine::ViewGone;
use tracing::{info, warn};

use crate::machines::Machines;

/// How often a lock asks a machine it waits on whether it answers, how long it gives it, and how many misses in a row mean it doesn't.
const ASK_EVERY: Duration = Duration::from_secs(1);
const ASK_WITHIN: Duration = Duration::from_secs(2);
const MISSES: u32 = 3;

/// When each machine last missed `MISSES` asks in a row: one lock reuses that verdict for `VERDICT_KEPT` rather than ask again at
/// each of its steps; anything heard from the machine clears it (`answered_local`).
static UNANSWERED: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<String, std::time::Instant>>> = std::sync::LazyLock::new(Default::default);
const VERDICT_KEPT: Duration = Duration::from_secs(15);

fn unanswered_lately(name: &str) -> bool {
    UNANSWERED.lock().expect("unanswered").get(name).is_some_and(|at| at.elapsed() < VERDICT_KEPT)
}

fn verdict(name: &str, answers: bool) {
    let mut unanswered = UNANSWERED.lock().expect("unanswered");
    if answers { unanswered.remove(name); } else { unanswered.insert(name.to_owned(), std::time::Instant::now()); }
}

/// One payer at a time.
static PAYING: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

impl Machines {
    /// Whether `name` answers its status now: asked up to three times, a second apart, two seconds each.
    pub(crate) async fn answers(&self, name: &str) -> bool {
        if unanswered_lately(name) {
            return false;
        }
        for ask in 0..MISSES {
            if ask > 0 {
                tokio::time::sleep(ASK_EVERY).await;
            }
            if self.asked(name).await {
                verdict(name, true);
                return true;
            }
        }
        verdict(name, false);
        false
    }

    /// Whether `name` answers one status ask now, whatever was judged of it lately (cl-1064): a lock asks before it cuts a save
    /// for a verdict, so a machine that came back keeps its saves. An answer clears the verdict.
    pub(crate) async fn answers_now(&self, name: &str) -> bool {
        let answered = self.asked(name).await;
        if answered {
            verdict(name, true);
        }
        answered
    }

    /// `work`, which waits on `name`, while `name` answers: its status asked every second meanwhile; None once it missed three in
    /// a row, and `work` is dropped.
    pub(crate) async fn while_answering<T>(&self, name: &str, work: impl Future<Output = T>) -> Option<T> {
        if unanswered_lately(name) {
            return None;
        }
        let watch = async {
            let mut misses = 0;
            loop {
                tokio::time::sleep(ASK_EVERY).await;
                misses = if self.asked(name).await { 0 } else { misses + 1 };
                if misses >= MISSES {
                    verdict(name, false);
                    return;
                }
            }
        };
        tokio::select! {
            done = work => Some(done),
            () = watch => None,
        }
    }

    async fn asked(&self, name: &str) -> bool {
        let Ok(Some(link)) = self.calcifer.link(name) else { return false };
        matches!(tokio::time::timeout(ASK_WITHIN, link.status()).await, Ok(Ok(_)))
    }

    /// What a lock that couldn't reach `local` ends of the project's processes there (cl-1064): those Engine started with its view's
    /// interpreter, which hold its decrypted bytes in memory while local hangs, by the births it kept for the project's `generation` at
    /// `view`. Each is opened exactly (a reused pid is never touched) and ended through that handle; its tree goes with it only when
    /// the tree read now is rooted at that same birth. With no births kept (an engine older than this), nothing is ended here: the
    /// clean-up stays owed, as for any lock local didn't answer. How many it ended, and the lock's words for it (none for none).
    pub(crate) fn end_executors(&self, project_id: &str, generation: u64, view: &Path) -> (u32, String) {
        use sha2::Digest as _;
        #[derive(serde::Deserialize, Default)]
        struct Births { births: Vec<platform::process::Birth> }
        let key = hex::encode(sha2::Sha256::digest(format!("{project_id}\0{generation}\0{}", view.to_string_lossy())));
        let kept: Births = std::fs::read(self.local.births().join(key)).ok().and_then(|raw| serde_json::from_slice(&raw).ok()).unwrap_or_default();
        let mut ended = 0;
        for birth in kept.births {
            let Ok(Some(process)) = platform::process::Exact::open(&birth) else { continue };
            let tree = platform::process::tree(birth.pid);
            let _ = process.kill();
            if tree.first().is_some_and(|root| root.birth() == &birth) {
                for descendant in &tree[1..] {
                    let _ = descendant.kill();
                }
            }
            ended += 1;
        }
        let said = match ended {
            0 => String::new(),
            1 => "it ended the project's process there".into(),
            n => format!("it ended the project's {n} processes there"),
        };
        (ended, said)
    }

    /// A lock that couldn't reach `local` owes it the clean-up of project `id` at `folder`, mounted at `view`; it ended `ended` of
    /// the project's processes there.
    pub(crate) fn owe(&self, id: &str, view: &Path, folder: &Path, ended: u32) -> crate::store::Result<()> {
        self.store().owe("local", &ViewGone { project: id.to_owned(), view: view.to_owned() }, folder, ended)?;
        self.maybe_owed.store(true, Ordering::Relaxed);
        Ok(())
    }

    /// The projects `local` is owed a clean-up of (cl-1064), wherever their folders are now: their runs wait for it, and nothing is warmed
    /// for them on it.
    pub(crate) fn owed_projects(&self) -> Vec<String> {
        if !self.maybe_owed() {
            return vec![];
        }
        self.owed().map(|owed| owed.into_iter().map(|(gone, _)| gone.project).collect()).unwrap_or_default()
    }

    /// What `local` is owed, each with its project's folder. That says which project it is where the debt doesn't: one from before it did.
    fn owed(&self) -> crate::store::Result<Vec<(ViewGone, PathBuf)>> {
        let mut owed = self.store().owed_to("local")?;
        for (gone, folder) in owed.iter_mut().filter(|(gone, _)| gone.project.is_empty()) {
            gone.project = crate::project::vault::project_id(folder).unwrap_or_default();
        }
        Ok(owed)
    }

    /// Whether `local` may still be owed a clean-up (cheap: no read once one found none).
    pub(crate) fn maybe_owed(&self) -> bool {
        self.maybe_owed.load(Ordering::Relaxed)
    }

    /// Pays what locks owe `local`, now that it answers: each view's runs cancelled and its records retired. True once nothing is
    /// owed; false when it didn't take it (not answering, or refusing), and it's asked again when it next answers.
    pub(crate) async fn pay_owed(self: &Arc<Self>) -> bool {
        if !self.maybe_owed() {
            return true;
        }
        let _paying = PAYING.lock().await;
        let owed = match self.owed() {
            Ok(owed) => owed,
            Err(e) => {
                warn!("the clean-ups locks owe local could not be read: {e}");
                return false;
            }
        };
        if owed.is_empty() {
            self.maybe_owed.store(false, Ordering::SeqCst);
            // A lock may have noted one since that look.
            if self.store().owed_to("local").is_ok_and(|owed| !owed.is_empty()) { self.maybe_owed.store(true, Ordering::SeqCst); }
            return true;
        }
        let Ok(Some(link)) = self.calcifer.link("local") else { return false };
        for (gone, folder) in owed {
            match tokio::time::timeout(ASK_WITHIN * 5, link.project_gone_at(&gone)).await {
                Ok(Ok(())) => {
                    if let Err(e) = self.store().paid("local", &gone.view) {
                        warn!("local did a locked project's clean-up, not yet recorded: {e}");
                        return false;
                    }
                    // Only now its sealed view goes: nothing local ran there is left to write into it.
                    if let Err(e) = crate::project::vault::retire_owed_view(&folder, &gone.view) {
                        warn!("a locked project's ended view stays in its folder: {}", e.code);
                    }
                    info!("local did the clean-up a lock owed it for this project");
                }
                Ok(Err(e)) => {
                    let code = match &e {
                        crate::link::LinkError::Refused { code, .. } => code.as_str(),
                        _ => "machine_unreachable",
                    };
                    warn!(code, "local didn't take the clean-up a lock owes it for this project; asked again when it next answers");
                    return false;
                }
                Err(_) => {
                    warn!("local didn't finish the clean-up a lock owes it for this project in time; asked again when it next answers");
                    return false;
                }
            }
        }
        // What waited for it is warmed now (`Lists::send` holds an owed project's lists back from local).
        self.lists.again(self);
        true
    }

    /// `local` answered: what locks owe it is paid now, before anything else is sent to it.
    pub(crate) fn answered_local(&self) {
        verdict("local", true);
        if !self.maybe_owed() {
            return;
        }
        if let Some(machines) = self.calcifer.machines() {
            tokio::spawn(async move {
                machines.pay_owed().await;
            });
        }
    }
}
