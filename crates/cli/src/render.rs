//! `cozy render`: the page's Render, on its route (`POST /v1/projects/{id}/runs`), followed on `GET /v1/events` until what it asked
//! lands (cl-956). It renders the named nodes and nothing else (cl-1192): each reads what it reads has now. Active takes matching the
//! requested machines and take count are joined, so running it again never pays twice, and killing it never cancels the render.
pub(crate) mod action;

use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    process::ExitCode,
};

use api::{
    calcifer::{
        NoteLevel, On, ProjectShowReply, RunQuote, Shown, StreamEvent,
        project::{Asked, AssetVersions, Board, Job, JobState, Pickup, Runs, Said, State, TakeNow, VersionPrefix},
        tool::Tools,
    },
    error::{Error, Kind},
    interface::Snap,
};
use serde_json::{Value, json};

use crate::{
    Context,
    calcifer_client::{Client, Watch, path},
    output,
    run::mint_key,
};

/// A take's frames per second when its file says none, as the page reads it.
const FPS: f64 = 24.0;
/// What a job that made nothing says it came to.
const MADE_NOTHING: [&str; 3] = ["it stands", "nothing to do", "stays pinned"];

/// Why a job ended on one of its box's takes with no run of its own, when it did: its inputs (seed included, or none taken) are a take's
/// already, so that take stands (Calcifer's `Project::stands`, cl-1271). A cut, which no run makes either, is timed by its seconds.
fn stood(job: &Job) -> Option<&str> {
    let why = job.why.as_deref()?;
    (job.state == JobState::Done && job.run.is_none() && job.number.is_some() && job.seconds.is_none() && !MADE_NOTHING.contains(&why)).then_some(why)
}

const EXAMPLES: &str = "Examples
  cozy render shot_1 --detach --action-id cut1
  cozy run wait render:cut1 --timeout 30s
  cozy render film                    a new take of film, from what it reads now
  cozy render shot_1 shot_2 film      each in turn: film reads the takes shot_1 and shot_2 make here
  cozy render shot_2 -n 3             three takes of shot_2
  cozy render shot_2 --seed 101,102,103
                                      three takes with explicit seeds (no YAML edit needed)
  cozy render film --on new           film on one new rental, its price agreed first
  cozy render shot_2 --pickup '<shot_2.1>@243'
                                      Pick up from here: take 1 up to frame 243 kept, the rest rendered again

Only the named nodes render: a node reads each box it mentions as it is now, its approved take else its newest, and one with no take
yet says to render that first. Rendering a node already rendering joins matching active takes (and submits the rest when -n asks for
more); explicit --on targets only join active takes on those machines (never --on new or --pickup). Stopping this command never cancels
the render (cozy run cancel <run> does), and running it again joins it.";

/// Render nodes, as the page's Render does, and follow them until their takes land.
#[derive(clap::Args, Debug)]
#[command(after_help = EXAMPLES)]
pub(crate) struct Args {
    /// Return a durable project receipt immediately after admission.
    #[arg(short = 'd', long)]
    detach: bool,
    /// Reuse this project-scoped key to recover the same request, even after it finishes.
    #[arg(long, value_name = "ID")]
    action_id: Option<String>,
    /// The nodes to render.
    #[arg(required = true, value_name = "NAME")]
    names: Vec<String>,
    /// The machines it may go to: `local`, a machine, or several (`a,b`); or `new[:SKU]`, one new rental for all of it, its price
    /// agreed first (a prompt, or --yes). Default: the project's machines, else any.
    #[arg(long = "on", value_name = "MACHINE[,MACHINE]")]
    on: Option<String>,
    /// Takes of each named node.
    #[arg(short = 'n', value_name = "N", default_value_t = 1)]
    n: u32,
    /// Explicit seed(s) for each take, comma-separated or repeated (`--seed 101,102,103`). Overrides any seed saved on the node.
    #[arg(long = "seed", value_name = "SEED[,SEED...]", value_delimiter = ',')]
    seeds: Vec<u64>,
    /// Pick up from here: keep a take up to a frame and render the rest again. One node.
    #[arg(long, value_name = "<NAME.N>@FRAME")]
    pickup: Option<String>,
    /// Prompt enhancer override for this render (`auto`, `native`, `qwen4`, `off`, or a model ref).
    #[arg(long = "rewriter", value_name = "ENHANCER")]
    rewriter: Option<String>,
    /// Skip automatic prompt enhancement for this render and send Original verbatim.
    #[arg(long = "no-enhance", visible_alias = "raw")]
    no_enhance: bool,
    /// Enable strict live StepVerifier qualification mode (fails on any plan drift).
    #[arg(long = "verify-plan")]
    verify_plan: bool,
}

/// Render a single project node (used when `cozy run <node>` resolves to a node in the current project).
pub(crate) async fn render_node(
    ctx: &Context,
    name: String,
    on: Option<String>,
    detach: bool,
    rewriter: Option<String>,
    no_enhance: bool,
    verify_plan: bool,
) -> Result<ExitCode, Error> {
    exec(
        ctx,
        Args {
            detach,
            action_id: None,
            names: vec![name],
            on,
            n: 1,
            seeds: vec![],
            pickup: None,
            rewriter,
            no_enhance,
            verify_plan,
        },
    )
    .await
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    let id = crate::project::identity(ctx).await?.id;
    let calcifer = ctx.calcifer().await?;
    let state: State = calcifer.get(&path(&["v1", "projects", &id])).await?;
    let project = Project { id: state.id.clone(), dir: state.path.clone(), calcifer };
    let n = if !args.seeds.is_empty() {
        let count = args.seeds.len() as u32;
        if args.n > 1 && args.n != count {
            return Err(Error::new(
                Kind::Usage,
                "seed_count_mismatch",
                format!(
                    "-n {} does not match {} --seed value{}: omit -n or pass {} seeds",
                    args.n,
                    count,
                    if count == 1 { "" } else { "s" },
                    args.n
                ),
            ));
        }
        count
    } else {
        match args.n {
            0 => {
                output::warn("-n 0: using 1");
                1
            }
            n => n,
        }
    };
    let pickup = match &args.pickup {
        Some(text) => Some(project.pickup(&state, &args.names, text).await?),
        None => None,
    };
    let on = match &args.on {
        Some(on) => api::calcifer::on_set(on)?,
        // Where Calcifer places it, this computer's alone too: a render there that may be slow says so as it goes (cl-1066).
        None => vec![],
    };
    if args.detach || args.action_id.is_some() {
        let runs = Runs {
            names: args.names.clone(),
            n,
            on,
            hub: ctx.hub().to_string(),
            approve: false,
            pickup,
            question: None,
            returned: vec![],
            seeds: args.seeds.clone(),
            takes: vec![],
            agreed: None,
            rewriter: args.rewriter.clone(),
            no_enhance: args.no_enhance,
            verify_plan: args.verify_plan,
        };
        return action::submit(ctx, &project, &args, runs).await;
    }
    // The page's stream, showing this project, from before the board is read: no change falls between.
    let watch = project.watch().await?;
    let head: State = project.calcifer.get(&format!("{}?assets=false", project.at(&[]))).await?;
    let board = head.board.unwrap_or_default();
    let plan = plan_render(&args.names, &board, &on, n, pickup.is_some());
    let mut follow = Follow::new(ctx, &args.names, &board);
    follow.on.clone_from(&on);
    follow.before.extend(plan.ignore);
    follow.adopt();
    let mut said = plan.said;
    let mut asks: Vec<String> = vec![];
    for (batch_n, batch_names) in plan.submit {
        let mut runs = Runs {
            names: batch_names,
            n: batch_n,
            on: on.clone(),
            hub: ctx.hub().to_string(),
            approve: false,
            pickup: pickup.clone(),
            question: None,
            returned: vec![],
            seeds: args.seeds.iter().take(batch_n as usize).copied().collect(),
            takes: vec![],
            agreed: None,
            rewriter: args.rewriter.clone(),
            no_enhance: args.no_enhance,
            verify_plan: args.verify_plan,
        };
        // One rental for all it sends, quoted and agreed first as `cozy run --on new` is (cl-1066). None: it sends nothing to a machine.
        if matches!(runs.on.as_slice(), [On::New(_)]) {
            let quoted: Option<RunQuote> = project.calcifer.post(&project.at(&["render-quotes"]), &runs, None).await?;
            runs.agreed = crate::machine::agreed(ctx, quoted.as_ref(), "nothing was rendered")?;
        }
        let answer: Asked = project.calcifer.post(&project.at(&["runs"]), &runs, Some(&mint_key())).await?;
        follow.board(answer.board.clone());
        said.extend(answer.said.clone());
        if let Some(ask) = answer.ask {
            asks.push(ask);
        }
    }
    if follow.mine.is_empty() {
        return Ok(follow.nothing(&said));
    }
    follow.begin(&said);
    landed(follow, &project, watch, &asks, None).await
}

/// Reconnect to Calcifer's event stream and read the project board with capped backoff, honoring
/// only an explicit caller `--wait` deadline (category b, cl-1375: `RECONNECT_BUDGET` 10 s cap
/// deleted so `cozy render` keeps following across a Calcifer restart > 10 s).
async fn reconnect(
    project: &Project,
    deadline: Option<tokio::time::Instant>,
) -> Result<(Watch<StreamEvent>, Option<Board>), Error> {
    const DELAYS_MS: [u64; 6] = [250, 500, 1000, 2000, 3000, 3000];
    let mut attempt = 0usize;
    let mut last_err = None;
    loop {
        let now = tokio::time::Instant::now();
        if let Some(stop) = deadline
            && now >= stop
        {
            break;
        }
        let delay_ms = DELAYS_MS[attempt.min(DELAYS_MS.len() - 1)];
        attempt = attempt.saturating_add(1);
        let wait = match deadline {
            Some(stop) => std::time::Duration::from_millis(delay_ms).min(stop.saturating_duration_since(now)),
            None => std::time::Duration::from_millis(delay_ms),
        };
        if !wait.is_zero() {
            tokio::time::sleep(wait).await;
        }
        match project.watch().await {
            Ok(watch) => match project.calcifer.get::<State>(&format!("{}?assets=false", project.at(&[]))).await {
                Ok(head) => return Ok((watch, head.board)),
                Err(err) => last_err = Some(err),
            },
            Err(err) => last_err = Some(err),
        }
    }
    Err(last_err.unwrap_or_else(|| {
        Error::new(Kind::Unavailable, "events_unanswered", "Calcifer's event stream disconnected")
    }))
}

/// Until what `follow` follows has landed, as the project's stream says: then its answer.
async fn landed(
    mut follow: Follow<'_>,
    project: &Project,
    mut watch: Watch<StreamEvent>,
    asks: &[String],
    deadline: Option<tokio::time::Instant>,
) -> Result<ExitCode, Error> {
    // A restarted walker publishes an empty board before restoring its jobs. Check durable
    // take identities only while a followed job is missing, even if unrelated events keep arriving.
    let mut check = tokio::time::Instant::now();
    loop {
        if !follow.missing.is_empty() && tokio::time::Instant::now() >= check {
            follow.recover(project).await?;
            check = tokio::time::Instant::now() + std::time::Duration::from_secs(2);
        }
        follow.land(project, asks).await?;
        if follow.done() {
            break;
        }
        let change = tokio::select! {
            event = watch.change() => event,
            _ = tokio::time::sleep_until(check), if !follow.missing.is_empty() => continue,
        };
        match change {
            Some(StreamEvent::BoardUpdated { project: of, board }) if of == project.id => follow.board(*board),
            Some(StreamEvent::JobUpdated { project: of, job, seq }) if of == project.id => follow.job(*job, seq),
            Some(_) => {}
            // Behind or closed, Calcifer restarting too: a new stream first, then the board as it stands, so nothing falls between.
            None => {
                let (reconnected, board) = reconnect(project, deadline)
                    .await
                    .map_err(|err| follow.interrupted(err))?;
                watch = reconnected;
                match board {
                    Some(board) if board.seq >= follow.seq => follow.board(board),
                    _ => follow.board(Board { seq: follow.seq, ..Board::default() }),
                }
            }
        }
    }
    follow.end()
}

/// A project's stream and board, opened before an ask whose takes are then followed with nothing missed: `cozy run retry` of a box's
/// take (cl-1085).
pub(crate) struct Watching<'a> {
    ctx: &'a Context,
    project: Project,
    watch: Watch<StreamEvent>,
    board: Board,
}

impl<'a> Watching<'a> {
    pub(crate) async fn begin(ctx: &'a Context, id: &str) -> Result<Self, Error> {
        let calcifer = ctx.calcifer().await?;
        let state: State = calcifer.get(&path(&["v1", "projects", id])).await?;
        let project = Project { id: state.id.clone(), dir: state.path.clone(), calcifer };
        let watch = project.watch().await?;
        let head: State = project.calcifer.get(&format!("{}?assets=false", project.at(&[]))).await?;
        Ok(Self { ctx, project, watch, board: head.board.unwrap_or_default() })
    }

    /// What `asked` added, followed by its boxes as `cozy render` follows them, until their takes land.
    pub(crate) async fn follow(self, asked: Asked) -> Result<ExitCode, Error> {
        let mut names: Vec<String> = vec![];
        for job in asked.board.jobs.iter().filter(|job| !self.board.jobs.iter().any(|before| before.id == job.id)) {
            if !names.contains(&job.asset) {
                names.push(job.asset.clone());
            }
        }
        let mut follow = Follow::new(self.ctx, &names, &self.board);
        follow.adopt();
        follow.board(asked.board.clone());
        if follow.mine.is_empty() {
            return Ok(follow.nothing(&asked.said));
        }
        follow.begin(&asked.said);
        landed(follow, &self.project, self.watch, asked.ask.as_slice(), None).await
    }
}

/// The current project, as its routes name it.
struct Project {
    id: String,
    dir: PathBuf,
    calcifer: Client,
}

impl Project {
    fn at(&self, rest: &[&str]) -> String {
        path(&[["v1", "projects", self.id.as_str()].as_slice(), rest].concat())
    }

    /// `GET /v1/events`, showing this project as the page does (`PUT /v1/events/{stream}`).
    async fn watch(&self) -> Result<Watch<StreamEvent>, Error> {
        let mut watch = self.calcifer.changes().await?;
        let Some(StreamEvent::Hello { stream, .. }) = watch.change().await else {
            return Err(Error::new(Kind::Unavailable, "events_unanswered", "Calcifer's event stream ended before it began").next("cozy doctor"));
        };
        let shown: ProjectShowReply = self.calcifer.put(&path(&["v1", "events", &stream]), &Shown { projects: vec![self.id.clone()], observe_only: true, ..Shown::default() }).await?;
        match shown.refused.into_values().next() {
            Some(refused) => Err(refused.error),
            None => Ok(watch),
        }
    }

    /// `--pickup '<shot_2.1>@243'`, as the page's Pick up from here sends it: the frame on the frames the node's tool lands a pickup on,
    /// and its beats from there; another node's take goes on from its beats' start.
    async fn pickup(&self, state: &State, names: &[String], text: &str) -> Result<Pickup, Error> {
        let [name] = names else {
            return Err(usage("pickup_one_node", format!("--pickup is for one node, not {}", names.len())));
        };
        let malformed = || usage("pickup_malformed", format!("--pickup {text}: it's '<node.N>@frame', as '<shot_1.1>@243'"));
        let (take, frame) = text.trim().rsplit_once('@').ok_or_else(malformed)?;
        let frame: u32 = frame.trim().parse().map_err(|_| malformed())?;
        let (of, number) = take.trim().trim_start_matches('<').trim_end_matches('>').rsplit_once('.').ok_or_else(malformed)?;
        let number: u32 = number.parse().map_err(|_| malformed())?;
        let source = row(state, of).ok_or_else(|| Error::new(Kind::NotFound, "pickup_no_take", format!("--pickup: the project has no {of}")).next("cozy get"))?;
        let main = source.prefixes.iter().find(|prefix| prefix.number == number).and_then(|prefix| prefix.main.as_ref()).filter(|main| main.field == "video");
        let Some(main) = main else {
            return Err(Error::new(Kind::NotFound, "pickup_no_take", format!("{} has no take {number} with a video", source.name)).next(format!("cozy get {} --takes", source.name)));
        };
        let node = row(state, name).ok_or_else(|| Error::new(Kind::NotFound, "asset_unknown", format!("the project has no {name}")).next("cozy get"))?;
        let tools: Tools = self.calcifer.get_query(&path(&["v1", "tools"]), &[("project", self.id.as_str())]).await?;
        // Local code its tool list doesn't name picks up on every frame, which its binder holds to.
        let snap = match node.tool.as_deref().and_then(|tool| tools.tools.into_iter().find(|listed| listed.id == tool)) {
            Some(listed) => listed.pickup.ok_or_else(|| usage("pickup_untaken", format!("{}'s tool takes no pickup", node.name)))?,
            None => Snap::default(),
        };
        let fps = main.fps.filter(|fps| *fps > 0.0).unwrap_or(FPS);
        let last = ((main.duration_ms.unwrap_or_default() as f64 / 1000.0) * fps).round().max(1.0) as u32;
        let Some(at) = pickup_at(frame, last, snap) else {
            return Err(usage("pickup_too_soon", format!("frame {frame} is before the first frame {}'s tool picks up at, {}", node.name, snap.first)));
        };
        if at != frame {
            output::warn(&format!("frame {frame} isn't one a pickup lands on: it picks up at {at}"));
        }
        Ok(Pickup { take: format!("<{}.{number}>", source.name), out_frame: at })
    }

    /// One take of `name`, as the project holds it now.
    async fn versions(&self, name: &str) -> Result<AssetVersions, Error> {
        self.calcifer.get(&self.at(&["assets", name])).await
    }
}

/// Whether `machine` satisfies an explicit `--on` machine list.
fn on_matches_machine(on: &[On], machine: &str) -> bool {
    on.iter().any(|target| matches!(target, On::Machine(name) if name.eq_ignore_ascii_case(machine)))
}

/// Whether an active job on `board` satisfies this `cozy render` request and may be joined.
///
/// - `--pickup` never joins an unrelated active job.
/// - `--on new[:sku]` never joins an existing machine's job.
/// - Explicit `--on <machine[,machine]>` matches only jobs already placed on one of those machines
///   (or unplaced waiting jobs when the active board's entire target set is within those machines).
/// - Omitting `--on` (or `--on any`) joins any active job of the node.
fn job_matches_request(job: &Job, board_on: &[String], on: &[On], pickup: bool) -> bool {
    if ended(job.state) || pickup {
        return false;
    }
    if on.is_empty() || on.iter().all(|target| matches!(target, On::Any)) {
        return true;
    }
    if on.iter().any(|target| matches!(target, On::New(_))) {
        return false;
    }
    match job.machine.as_deref() {
        Some(machine) => on_matches_machine(on, machine),
        None => !board_on.is_empty() && board_on.iter().all(|machine| on_matches_machine(on, machine)),
    }
}

/// How `cozy render` splits the named nodes between joining matching active jobs and submitting new takes.
#[derive(Debug, PartialEq)]
struct RenderPlan {
    /// Batches `(n, names)` to submit via `POST /v1/projects/{id}/runs`, preserving first-seen order.
    submit: Vec<(u32, Vec<String>)>,
    /// Pre-existing active job IDs on `board` that do not match this request and must be ignored by `Follow`.
    ignore: HashSet<String>,
    /// Info messages for fully or partially joined nodes.
    said: Vec<Said>,
}

fn plan_render(names: &[String], board: &Board, on: &[On], n: u32, pickup: bool) -> RenderPlan {
    let named_keys: HashSet<String> = names.iter().map(|name| key(name)).collect();
    let mut ignore = HashSet::new();
    let mut matching: HashMap<String, u32> = HashMap::new();
    for job in &board.jobs {
        if ended(job.state) {
            continue;
        }
        let asset_key = key(&job.asset);
        if !named_keys.contains(&asset_key) {
            continue;
        }
        if job_matches_request(job, &board.on, on, pickup) {
            *matching.entry(asset_key).or_insert(0) += 1;
        } else if !job.id.is_empty() {
            ignore.insert(job.id.clone());
        }
    }

    let mut submit: Vec<(u32, Vec<String>)> = vec![];
    let mut said: Vec<Said> = vec![];
    for name in names {
        let existing = matching.get(&key(name)).copied().unwrap_or(0);
        let need = n.saturating_sub(existing);
        if existing > 0 {
            let message = if need == 0 {
                format!("{name} is rendering: joined")
            } else {
                format!("{name} has {existing} rendering, starting {need} more: joined")
            };
            said.push(Said { level: NoteLevel::Info, message, names: vec![name.clone()] });
        }
        if need > 0 {
            if let Some((_, group)) = submit.iter_mut().find(|(count, _)| *count == need) {
                group.push(name.clone());
            } else {
                submit.push((need, vec![name.clone()]));
            }
        }
    }

    RenderPlan { submit, ignore, said }
}

/// What this render follows, as the board says it: each job of the named nodes and of what they wait for, said once as it lands.
struct Follow<'a> {
    ctx: &'a Context,
    names: Vec<String>,
    /// Explicit `--on` target filter, if any: prevents adopting jobs on other machines.
    on: Vec<On>,
    jobs: Vec<Job>,
    seq: u64,
    /// Ended before this render was asked, or pre-existing jobs on another target: another's.
    before: HashSet<String>,
    /// The jobs it follows, in the order it found them.
    mine: Vec<String>,
    /// Last known rows of jobs missing from a newer board. Disappearing is not a terminal event.
    missing: Vec<Job>,
    /// Jobs recovered from durable terminal storage after leaving the live board.
    settled: HashSet<String>,
    /// Each one's line, said once.
    said: HashSet<String>,
    /// What a person on a terminal was last told of each.
    told: HashMap<String, String>,
    lines: usize,
    /// When the walk its board is of began: another's says its lines from the first.
    began: i64,
    ended: Option<api::calcifer::project::Ended>,
    /// Some for receipt-bound observers. Membership is frozen at acceptance.
    action: Option<String>,
    outcomes: Vec<Value>,
    takes: Vec<Value>,
    failed: Vec<Job>,
    /// The widest `name take N`, so lines line up.
    width: usize,
}

impl<'a> Follow<'a> {
    fn new(ctx: &'a Context, names: &[String], board: &Board) -> Self {
        let before = board.jobs.iter().filter(|job| ended(job.state)).map(|job| job.id.clone()).collect();
        Self {
            ctx,
            names: names.iter().map(|name| key(name)).collect(),
            on: vec![],
            jobs: board.jobs.clone(),
            seq: board.seq,
            before,
            mine: vec![],
            missing: vec![],
            settled: HashSet::new(),
            said: HashSet::new(),
            told: HashMap::new(),
            lines: board.said.len(),
            began: board.began_at_ms,
            ended: board.ended.clone(),
            action: None,
            outcomes: vec![],
            takes: vec![],
            failed: vec![],
            width: 0,
        }
    }

    /// Whether `name` has a job not ended.
    #[cfg(test)]
    fn rendering(&self, board: &Board, name: &str) -> bool {
        board.jobs.iter().any(|job| key(&job.asset) == key(name) && !ended(job.state))
    }

    /// Whether a job on another machine should be ignored when adopting jobs for named nodes.
    fn wrong_machine(&self, job: &Job) -> bool {
        if self.on.is_empty() || !self.on.iter().all(|target| matches!(target, On::Machine(_))) {
            return false;
        }
        if !self.names.contains(&key(&job.asset)) {
            return false;
        }
        job.machine.as_deref().is_some_and(|machine| !on_matches_machine(&self.on, machine))
    }

    fn board(&mut self, board: Board) {
        if board.seq < self.seq {
            return;
        }
        self.seq = board.seq;
        if board.began_at_ms != self.began {
            (self.began, self.lines) = (board.began_at_ms, 0);
        }
        let current: HashSet<_> = board.jobs.iter().map(|job| &job.id).collect();
        self.missing.retain(|old| !current.contains(&old.id));
        for old in &self.jobs {
            if self.mine.contains(&old.id) && !self.said.contains(&old.id) && !current.contains(&old.id) {
                self.missing.push(old.clone());
            }
        }
        self.jobs = board.jobs;
        self.ended = board.ended;
        for said in board.said.iter().skip(self.lines) {
            match said.level {
                NoteLevel::Warning => output::warn(&said.message),
                NoteLevel::Info if self.progress() => output::say(self.ctx, &said.message),
                NoteLevel::Info => {}
            }
        }
        self.lines = self.lines.max(board.said.len());
        self.adopt();
    }

    fn job(&mut self, job: Job, seq: u64) {
        if seq < self.seq {
            return;
        }
        self.seq = seq;
        self.missing.retain(|old| old.id != job.id);
        match self.jobs.iter_mut().find(|held| held.id == job.id) {
            Some(held) => *held = job,
            None => self.jobs.push(job),
        }
        self.adopt();
    }

    /// The jobs of the named nodes, and of what those wait for, all the way up: each is followed from when it's first seen.
    fn adopt(&mut self) {
        while self.action.is_none() {
            let mine: HashSet<&str> = self.mine.iter().map(String::as_str).collect();
            let wanted: HashSet<String> = (self.jobs.iter().filter(|job| mine.contains(job.id.as_str())))
                .flat_map(|job| job.needs.iter().map(|name| key(name)))
                .chain(self.names.iter().cloned())
                .collect();
            let found: Vec<String> = (self.jobs.iter())
                .filter(|job| {
                    !job.id.is_empty()
                        && !mine.contains(job.id.as_str())
                        && !self.before.contains(&job.id)
                        && !self.wrong_machine(job)
                        && wanted.contains(&key(&job.asset))
                })
                .map(|job| job.id.clone())
                .collect();
            if found.is_empty() {
                break;
            }
            self.mine.extend(found);
        }
        for job in self.jobs.iter().filter(|job| self.mine.contains(&job.id)) {
            self.width = self.width.max(job.asset.len() + format!(" take {}", job.number.unwrap_or(1)).len());
        }
        self.tell();
    }

    /// What the render said of the named nodes: warnings, and why one renders nothing or was joined.
    fn begin(&self, said: &[Said]) {
        if self.ctx.json {
            output::ndjson(&json!({"type": "asked", "jobs": self.mine_jobs().map(|job| json!({"job_id": job.id, "name": job.asset, "state": job.state, "run": job.run})).collect::<Vec<_>>(), "said": said}));
            return;
        }
        for said in said.iter().filter(|said| said.level == NoteLevel::Warning) {
            output::warn(&said.message);
        }
        // Named nodes that render nothing say why, when something else renders.
        for said in said.iter().filter(|said| said.level == NoteLevel::Info && said.names.len() == 1) {
            let rendering = self.mine_jobs().any(|job| key(&job.asset) == key(&said.names[0]));
            if !rendering || said.message.ends_with("joined") {
                anstream::println!("{}", said.message);
            }
        }
    }

    fn mine_jobs(&self) -> impl Iterator<Item = &Job> {
        self.jobs.iter().filter(|job| self.mine.contains(&job.id))
    }

    /// Nothing to render: the named nodes each said why.
    fn nothing(&self, said: &[Said]) -> ExitCode {
        if !self.ctx.json {
            said.iter().filter(|said| said.level == NoteLevel::Warning).for_each(|said| output::warn(&said.message));
        }
        let why: Vec<&str> = said.iter().filter(|said| said.level == NoteLevel::Info).map(|said| said.message.as_str()).collect();
        let line = match why.is_empty() {
            true => "nothing to render".to_owned(),
            false => format!("nothing to render: {}", why.join("; ")),
        };
        if self.ctx.json {
            output::ndjson(&json!({"type": "rendered", "takes": [], "outcomes": [], "handle": self.action, "nothing": line, "said": said}));
        }
        output::nothing(self.ctx, &line);
        ExitCode::SUCCESS
    }

    /// Every adopted job needs a terminal observation, including joins and jobs from an earlier walk.
    fn done(&self) -> bool {
        self.mine.iter().all(|id| self.said.contains(id))
    }

    fn interrupted(&self, err: Error) -> Error {
        let outstanding = self.missing.iter().chain(self.mine_jobs()).find(|job| !self.said.contains(&job.id));
        match outstanding {
            Some(job) => unknown(job).cause(err.code.clone()),
            None => err,
        }
    }

    /// Look up only missing jobs. A take keeps its id from the request through the committed version.
    async fn recover(&mut self, project: &Project) -> Result<(), Error> {
        // Completion can race a new walk. A failed or reused job need not
        // produce a new version, so check the action's terminal record too.
        let outcomes = match self.action.as_deref().and_then(|key| key.strip_prefix("render:")) {
            Some(id) => {
                let answer: Asked = project.calcifer.get(&project.at(&["render-actions", id])).await?;
                answer.board.jobs
            }
            None => vec![],
        };
        let mut assets = HashMap::new();
        for mut job in std::mem::take(&mut self.missing) {
            if let Some(saved) = outcomes.iter().find(|saved| saved.id == job.id) {
                if ended(saved.state) {
                    self.settled.insert(saved.id.clone());
                    self.jobs.push(saved.clone());
                    continue;
                }
                if !saved.asset.is_empty() {
                    job.asset.clone_from(&saved.asset);
                }
                job.run = saved.run.or(job.run);
            }
            if !assets.contains_key(&job.asset) {
                let held = project.versions(&job.asset).await.map_err(|err| unknown(&job).cause(err.code.clone()))?;
                assets.insert(job.asset.clone(), held.asset);
            }
            let asset = &assets[&job.asset];
            if recovered(&mut job, &asset.takes, &asset.prefixes)? {
                if let Some(file) = job_file(&project.dir, job.path.as_deref())
                    && !file.is_file()
                {
                    return Err(output_unavailable(&job, &format!("its local file is missing at {}", file.display())));
                }
                self.settled.insert(job.id.clone());
                self.jobs.push(job);
            } else {
                self.missing.push(job);
            }
        }
        Ok(())
    }

    /// Each job it follows that ended, said once: a take, once its file is here.
    async fn land(&mut self, project: &Project, asks: &[String]) -> Result<(), Error> {
        let walked = self.ended.as_ref().is_some_and(|ended| {
            asks.is_empty() || asks.iter().all(|ask| ended.asks.iter().any(|held| held == ask))
        });
        let ended: Vec<Job> = self.mine_jobs().filter(|job| ended(job.state) && !self.said.contains(&job.id)).cloned().collect();
        for job in ended {
            let file = job_file(&project.dir, job.path.as_deref());
            let settled = walked || self.settled.contains(&job.id);
            if job.state == JobState::Done && file.as_ref().is_some_and(|file| !file.is_file()) && !settled {
                continue;
            }
            self.said.insert(job.id.clone());
            match job.state {
                JobState::Done => self.landed(project, &job, file.as_deref()).await?,
                _ => self.stopped(job),
            }
        }
        Ok(())
    }

    async fn landed(&mut self, project: &Project, job: &Job, file: Option<&Path>) -> Result<(), Error> {
        let label = label(job);
        let Some(number) = job.number else {
            self.line(&label, job.why.as_deref().unwrap_or("done"), json!({"name": job.asset, "job_id": job.id, "state": job.state}));
            return Ok(());
        };
        let held = project.versions(&job.asset).await.ok();
        let prefix = held.as_ref().and_then(|h| h.asset.prefixes.iter().find(|prefix| prefix.number == number));
        let main = prefix.and_then(|prefix| prefix.main.clone());
        let reused = job.why.as_deref().is_some_and(|why| MADE_NOTHING.contains(&why)) || stood(job).is_some();
        let resolved_file = resolve_landed_file(&project.dir, job, number, held.as_ref(), file, reused, self.action.is_some())?;
        let file = resolved_file.as_deref();
        if job.why.as_deref().is_some_and(|why| MADE_NOTHING.contains(&why)) {
            let why = job.why.clone().unwrap_or_default();
            self.line(&label, &why, json!({"name": job.asset, "job_id": job.id, "id": prefix.map(|v| &v.id), "number": number, "state": "stands", "why": why, "file": file}));
            return Ok(());
        }
        // No run made it: a tool that takes no seed, or a box at a fixed seed, on inputs one of its takes already holds (Calcifer's
        // `Project::stands`). That take stands, and why is said in place of a time (cl-1271).
        if let Some(why) = stood(job) {
            self.line(&label, &format!("nothing new to render: {why}"), json!({"name": job.asset, "job_id": job.id, "id": prefix.map(|v| &v.id), "number": number, "state": "stands", "why": why, "file": file}));
            return Ok(());
        }
        let version = held.as_ref().and_then(|held| held.versions.iter().find(|version| version.number == number));
        let seconds = job.seconds.or_else(|| main.as_ref().and_then(|main| main.duration_ms).filter(|ms| *ms > 0).map(|ms| ms as f64 / 1000.0));
        let seams = match (job.run, main.as_ref().is_some_and(|main| main.field == "video")) {
            (Some(run), true) => project.calcifer.run(&crate::calcifer_client::RunAddress { project: Some(project.id.clone()), run: run.to_string() }).await.ok().and_then(|run| seams(run.result.as_ref())),
            _ => None,
        };
        let took = job.took_ms.or_else(|| job.started_at_ms.map(|at| (crate::util::now_ms() - at).max(0) as u64));
        let mut what = vec![format!("done in {:<5}", took.map_or_else(|| "-".to_owned(), crate::util::clock_ms))];
        let mut about = vec![];
        match (seconds, main.as_ref().and_then(|main| main.width.zip(main.height))) {
            (Some(seconds), _) => about.push(format!("{seconds:.1} s")),
            (None, Some((width, height))) => about.push(format!("{width}x{height}")),
            _ => {}
        }
        match seams.as_deref() {
            Some([seam]) => about.push(format!("seam at frame {seam}")),
            Some(more) if !more.is_empty() => about.push(format!("seams at frames {}", more.iter().map(u32::to_string).collect::<Vec<_>>().join(", "))),
            _ => {}
        }
        if !about.is_empty() {
            what.push(format!("{:<7}", about.join(", ")));
        }
        let file = file.map(|file| file.display().to_string());
        if let Some(file) = &file {
            what.push(file.clone());
        }
        let warnings = version.map(|version| version.warnings.clone()).unwrap_or_default();
        let take = json!({
            "name": job.asset, "job_id": job.id, "id": prefix.map(|v| &v.id),
            "number": number, "state": "done", "file": file, "run": job.run, "took_ms": took, "seconds": seconds,
            "seams": seams, "warnings": warnings,
        });
        self.line(&label, &what.join("  "), take.clone());
        if !self.ctx.json {
            warnings.iter().for_each(|warning| output::warn(warning));
        }
        self.takes.push(take);
        Ok(())
    }

    fn stopped(&mut self, job: Job) {
        let label = label(&job);
        let state = json!(job.state).as_str().unwrap_or_default().replace('_', " ");
        let why = job.error.as_ref().map(|error| error.message.clone()).or_else(|| job.why.clone()).map(|why| own(&job.asset, &why));
        let what = match &why {
            Some(why) => format!("{state}: {why}"),
            None => state,
        };
        self.line(&label, &what, json!({"name": job.asset, "job_id": job.id, "number": job.number, "state": job.state, "run": job.run, "error": job.error, "why": job.why}));
        self.failed.push(job);
    }

    fn line(&mut self, label: &str, what: &str, take: Value) {
        self.outcomes.push(take.clone());
        match self.ctx.json {
            true => output::ndjson(&json!({"type": "take", "take": take})),
            false => anstream::println!("{label:<width$}  {what}", width = self.width),
        }
    }

    /// Per-step progress, for a person watching a terminal.
    fn progress(&self) -> bool {
        !self.ctx.json && self.ctx.term.stdout && self.ctx.term.stderr
    }

    fn tell(&mut self) {
        if !self.progress() {
            return;
        }
        let jobs: Vec<Job> = self.mine_jobs().filter(|job| !ended(job.state)).cloned().collect();
        for job in jobs {
            let now = match job.state {
                JobState::Waiting if !job.needs.is_empty() => format!("waits for {}", and(&job.needs.iter().map(String::as_str).collect::<Vec<_>>())),
                JobState::Waiting => job.why.clone().unwrap_or_else(|| "queued".to_owned()),
                _ => {
                    let at = job.machine.as_deref().map_or_else(String::new, |machine| format!(" on {machine}"));
                    let stage = [job.stage.as_deref(), job.detail.as_deref()].into_iter().flatten().collect::<Vec<_>>().join(" ");
                    if stage.is_empty() { format!("running{at}") } else { format!("running{at}: {stage}") }
                }
            };
            if self.told.get(&job.id) != Some(&now) {
                output::say(self.ctx, &format!("{}: {now}", label(&job)));
                self.told.insert(job.id.clone(), now);
            }
        }
    }

    /// Its answer: the next step once every take landed, else the first thing that failed.
    fn end(self) -> Result<ExitCode, Error> {
        if let Some(job) = self.failed.first() {
            if self.ctx.json {
                output::ndjson(&json!({"type": "render_failed", "outcomes": self.outcomes, "takes": self.takes, "handle": self.action}));
            }
            let names: Vec<&str> = self.failed.iter().map(|job| job.asset.as_str()).collect();
            let mut error = job.error.clone().unwrap_or_else(|| Error::new(Kind::Unavailable, "render_stopped", format!("{} {}", job.asset, job.why.clone().unwrap_or_else(|| "stopped".into()))));
            error.message = format!("{} did not render: {}", and(&names), own(&job.asset, &error.message));
            if error.next.is_empty() && let Some(run) = job.run {
                error = error.next(format!("cozy run watch {run} --once"));
            }
            return Err(error);
        }
        let last = self.outcomes.iter().rev().find(|take| take["name"].as_str().is_some_and(|name| self.names.contains(&key(name)))).or(self.takes.last());
        let next = last.and_then(render_next);
        match self.ctx.json {
            true => output::ndjson(&json!({"type": "rendered", "takes": self.takes, "outcomes": self.outcomes, "handle": self.action, "next": next})),
            false => {
                if let Some(next) = &next {
                    output::next(self.ctx, &[next.as_str()]);
                }
            }
        }
        Ok(ExitCode::SUCCESS)
    }
}

fn job_file(dir: &Path, path: Option<&str>) -> Option<PathBuf> {
    path.filter(|at| !at.is_empty()).map(|at| dir.join(at))
}

fn resolve_landed_file(
    dir: &Path,
    job: &Job,
    number: u32,
    held: Option<&AssetVersions>,
    file: Option<&Path>,
    reused: bool,
    receipt: bool,
) -> Result<Option<PathBuf>, Error> {
    let prefix = held.and_then(|h| h.asset.prefixes.iter().find(|p| p.number == number));
    let matched = prefix.filter(|v| reused || v.id == job.id);
    let discarded = held.is_some_and(|h| h.discarded.contains(&number));
    if receipt {
        let Some(version) = matched else {
            if discarded {
                return Err(output_unavailable(job, "its take was discarded"));
            }
            return Err(unknown(job));
        };
        return match version.main.as_ref() {
            None => Ok(None),
            Some(media) if media.absent => Err(output_unavailable(job, "its file is not stored on this computer")),
            Some(media) if media.path.is_empty() => Ok(None),
            Some(media) => {
                let path = dir.join(&media.path);
                if path.is_file() {
                    Ok(Some(path))
                } else {
                    Err(output_unavailable(job, &format!("its local file is missing at {}", path.display())))
                }
            }
        };
    }
    if reused {
        return Ok(file.map(Path::to_path_buf));
    }
    if let Some(path) = file
        && !path.is_file()
    {
        if discarded {
            return Err(output_unavailable(job, "its take was discarded"));
        }
        if matched.is_some_and(|v| v.main.as_ref().is_some_and(|m| m.absent)) {
            return Err(output_unavailable(job, "its file is not stored on this computer"));
        }
        if matched.is_some() {
            return Err(output_unavailable(job, &format!("its local file is missing at {}", path.display())));
        }
        return Err(unknown(job));
    }
    Ok(file.map(Path::to_path_buf))
}

/// A different or newer take of the same asset can never establish this one's outcome.
fn recovered(job: &mut Job, pending: &[TakeNow], versions: &[VersionPrefix]) -> Result<bool, Error> {
    if let Some(take) = pending.iter().find(|take| take.id == job.id) {
        job.run = take.run.or(job.run);
        return Ok(false);
    }
    if let Some(version) = versions.iter().find(|version| version.id == job.id) {
        job.number = Some(version.number);
        job.run = version.run.or(job.run);
        job.took_ms = version.execution_ms;
        job.why = None;
        if let Some(err) = &version.failure {
            job.path = None;
            job.state = JobState::Failed;
            job.error = Some(err.clone());
            return Ok(true);
        }
        match version.main.as_ref() {
            Some(main) if main.absent => {
                return Err(output_unavailable(job, "its file is not stored on this computer"));
            }
            Some(main) if !main.path.is_empty() => {
                job.path = Some(main.path.clone());
            }
            _ => {
                job.path = None;
            }
        }
        job.state = JobState::Done;
        return Ok(true);
    }
    Err(unknown(job))
}

fn output_unavailable(job: &Job, reason: &str) -> Error {
    Error::new(
        Kind::Unavailable,
        "render_output_unavailable",
        format!("{} finished, but {reason}.", label(job)),
    )
    .next(format!("cozy get {} --takes", job.asset))
}

fn unknown(job: &Job) -> Error {
    let next = job.run.map_or_else(|| "cozy run ls".to_owned(), |run| format!("cozy run watch {run}"));
    Error::new(
        Kind::Unavailable,
        "render_status_unknown",
        format!("Lost the status of {}. The render may still be running. Do not resubmit it.", label(job)),
    )
    .next(next)
    .next(format!("cozy get {} --takes", job.asset))
}

fn render_next(take: &Value) -> Option<String> {
    take["name"].as_str().map(|name| format!("cozy get {name}"))
}

/// What's said of `name`, without its name and a `failed:` the line says already.
fn own(name: &str, why: &str) -> String {
    let why = why.strip_prefix(name).map_or(why, |rest| rest.trim_start_matches(':').trim_start());
    why.strip_prefix("failed: ").unwrap_or(why).to_owned()
}

/// `shot_2 take 2`; a job with no number yet, its node.
fn label(job: &Job) -> String {
    match job.number {
        Some(number) => format!("{} take {number}", job.asset),
        None => job.asset.clone(),
    }
}

fn ended(state: JobState) -> bool {
    matches!(state, JobState::Done | JobState::Failed | JobState::Canceled | JobState::NotSent)
}

fn row<'s>(state: &'s State, name: &str) -> Option<&'s api::calcifer::project::Asset> {
    state.assets.iter().find(|asset| key(&asset.name) == key(name))
}

/// How a name matches a mention, as Calcifer reads names: any case, `_`, `-` and space alike.
fn key(name: &str) -> String {
    name.replace(['_', '-'], " ").split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

/// `a`, `a and b`, `a, b and c`.
fn and(names: &[&str]) -> String {
    match names {
        [] => String::new(),
        [one] => (*one).to_owned(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
    }
}

/// Where each segment after the first starts, as the run that made a take said it (`result.seams`, se-130).
fn seams(result: Option<&Value>) -> Option<Vec<u32>> {
    let seams = result?.get("seams")?.as_array()?;
    seams.iter().map(|seam| seam.as_u64().and_then(|seam| u32::try_from(seam).ok())).collect()
}

/// The page's `pickupAt`: `frame` (no later than `last`) on the frames `snap` picks up at, at or before it; none before its first.
fn pickup_at(frame: u32, last: u32, snap: Snap) -> Option<u32> {
    let (at, every, offset, first) = (i64::from(frame.min(last)), i64::from(snap.every.max(1)), i64::from(snap.offset), i64::from(snap.first));
    (at >= first).then(|| first.max(offset + (at - offset).div_euclid(every) * every) as u32)
}

fn usage(code: &str, message: impl Into<String>) -> Error {
    Error::new(Kind::Usage, code, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context() -> Context {
        let user_home = PathBuf::from(".");
        let loaded = api::config::Loaded {
            config: Default::default(),
            home: platform::paths::Home::under(&user_home),
            user_home,
            warnings: vec![],
        };
        Context::new(true, false, false, loaded, output::Term::detect())
    }

    fn shot(id: &str, run: Option<u64>) -> Job {
        Job { id: id.into(), asset: "crosscurrent".into(), run, ..Job::default() }
    }

    #[test]
    fn restarted_walker_cannot_finish_a_join_with_an_empty_board() {
        let ctx = context();
        let job = shot("take-a", Some(9));
        let board = Board { seq: 4, jobs: vec![job.clone()], ..Board::default() };
        let mut follow = Follow::new(&ctx, std::slice::from_ref(&job.asset), &board);
        follow.adopt();
        assert!(follow.rendering(&board, "crosscurrent"));
        follow.board(Board { seq: 5, began_at_ms: 12, ..Board::default() });
        follow.board(Board { seq: 6, ended: Some(Default::default()), ..Board::default() });
        assert!(!follow.done());
        assert_eq!(follow.missing.as_slice(), std::slice::from_ref(&job));
        follow.job(job.clone(), 4); // a late event cannot repair the gap
        assert_eq!(follow.missing.len(), 1);
        follow.job(job, 7);
        assert!(follow.missing.is_empty());
        assert!(!follow.done());
        assert_eq!(follow.mine.len(), 1);
    }

    #[test]
    fn dropped_job_cannot_hide_behind_another_completed_take() {
        let ctx = context();
        let mut follow = Follow::new(&ctx, &["crosscurrent".into()], &Board::default());
        follow.board(Board { seq: 1, jobs: vec![shot("a", Some(9)), shot("b", Some(10))], ..Board::default() });
        follow.said.insert("a".into());
        follow.board(Board { seq: 2, ..Board::default() });
        assert!(!follow.done());
        assert_eq!(follow.missing, [shot("b", Some(10))]);
        let err = follow.interrupted(Error::new(Kind::Unavailable, "events_unanswered", "offline"));
        assert_eq!(err.code, "render_status_unknown");
        assert_eq!(err.next, ["cozy run watch 10", "cozy get crosscurrent --takes"]);
        assert!(!err.next.iter().any(|s| s.starts_with("cozy render")));
        follow.board(Board { seq: 3, jobs: vec![shot("b", Some(10))], ..Board::default() });
        assert!(follow.missing.is_empty());
        assert!(!follow.done());
    }

    #[test]
    fn durable_recovery_requires_the_same_take() {
        let mut job = shot("requested", None);
        let pending = TakeNow { id: job.id.clone(), run: Some(9), queued: true, asked: None, after: None };
        assert!(!recovered(&mut job, &[pending], &[]).unwrap());
        assert_eq!(job.run, Some(9));
        let mut version: VersionPrefix = serde_json::from_value(json!({
            "id": "not-ours", "number": 3, "run": 15, "prefix": "aabb", "execution_ms": 876,
            "main": { "output": "video", "path": "files/shot.mp4", "sha256": "aabb", "field": "video" }
        })).unwrap();
        let err = recovered(&mut job, &[], std::slice::from_ref(&version)).unwrap_err();
        assert_eq!(err.code, "render_status_unknown");
        assert_eq!(job.state, JobState::Waiting);
        version.id = job.id.clone();
        version.run = Some(9);
        assert!(recovered(&mut job, &[], &[version]).unwrap());
        assert_eq!((job.state, job.number, job.run, job.took_ms), (JobState::Done, Some(3), Some(9), Some(876)));
        assert_eq!(job.path.as_deref(), Some("files/shot.mp4"));
    }

    #[test]
    fn completed_no_op_needs_no_new_file_or_take() {
        let ctx = context();
        let mut follow = Follow::new(&ctx, &["crosscurrent".into()], &Board::default());
        follow.adopt();
        assert!(follow.mine.is_empty());
        assert!(follow.done());
        let job = Job { state: JobState::Done, why: Some("nothing to do".into()), ..shot("a", None) };
        follow.job(job, 1);
        assert!(!follow.done());
        follow.said.insert("a".into());
        follow.board(Board { seq: 2, ..Board::default() });
        assert!(follow.done());
        assert!(follow.missing.is_empty());
    }

    #[test]
    fn empty_job_path_is_normalized_to_none() {
        let dir = Path::new("/tmp/project");
        assert_eq!(job_file(dir, None), None);
        assert_eq!(job_file(dir, Some("")), None);
        assert_eq!(job_file(dir, Some("files/out.png")), Some(dir.join("files/out.png")));
    }

    #[tokio::test]
    async fn empty_path_and_early_done_in_receipt_mode_handle_file_readiness() {
        use std::{io::Write as _, net::TcpListener};

        let dir = tempfile::tempdir().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            for _ in 0..2 {
                let (mut sock, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let n = std::io::Read::read(&mut sock, &mut buf).unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                let body = if req.contains("/assets/notes") {
                    serde_json::to_vec(&json!({
                        "asset": {
                            "name": "notes",
                            "kind": "text",
                            "noun": "version",
                            "versions": 1,
                            "status": "version 1",
                            "prefixes": [{
                                "id": "job-text",
                                "number": 1,
                                "prefix": "aa",
                                "main": { "output": "text", "path": "", "sha256": "aa", "field": "text", "text": "hello" }
                            }]
                        },
                        "versions": [{ "number": 1, "files": {}, "warnings": [] }]
                    }))
                    .unwrap()
                } else {
                    serde_json::to_vec(&json!({
                        "asset": {
                            "name": "shot",
                            "kind": "image",
                            "noun": "version",
                            "versions": 1,
                            "status": "version 1",
                            "prefixes": [{
                                "id": "job-img",
                                "number": 1,
                                "prefix": "bb",
                                "main": { "output": "image", "path": "files/shot.png", "sha256": "bb", "field": "image" }
                            }]
                        },
                        "versions": [{ "number": 1, "files": {}, "warnings": [] }]
                    }))
                    .unwrap()
                };
                write!(
                    sock,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .unwrap();
                sock.write_all(&body).unwrap();
            }
        });

        let ctx = context();
        let project = Project {
            id: "proj-1".into(),
            dir: dir.path().to_path_buf(),
            calcifer: Client::for_test(dir.path(), addr),
        };

        // 1. Text-only output with path: Some("") lands immediately without treating project.dir as a missing file.
        let mut text_follow = Follow::new(&ctx, &["notes".into()], &Board::default());
        text_follow.action = Some("render:txt".into());
        text_follow.mine = vec!["job-text".into()];
        text_follow.jobs = vec![Job {
            id: "job-text".into(),
            asset: "notes".into(),
            state: JobState::Done,
            number: Some(1),
            path: Some(String::new()),
            ..Job::default()
        }];
        text_follow.land(&project, &[]).await.unwrap();
        assert!(text_follow.done());
        assert_eq!(text_follow.takes.len(), 1);
        assert!(text_follow.takes[0]["file"].is_null());

        // 2. Early Done in receipt mode waits while !walked until local bytes exist on disk.
        let mut img_follow = Follow::new(&ctx, &["shot".into()], &Board::default());
        img_follow.action = Some("render:img".into());
        img_follow.mine = vec!["job-img".into()];
        img_follow.jobs = vec![Job {
            id: "job-img".into(),
            asset: "shot".into(),
            state: JobState::Done,
            number: Some(1),
            path: Some("files/shot.png".into()),
            ..Job::default()
        }];
        img_follow.land(&project, &[]).await.unwrap();
        assert!(!img_follow.done(), "receipt mode must wait for local bytes while !walked");

        std::fs::create_dir_all(dir.path().join("files")).unwrap();
        std::fs::write(dir.path().join("files/shot.png"), b"png").unwrap();
        img_follow.land(&project, &[]).await.unwrap();
        assert!(img_follow.done());
        assert_eq!(img_follow.takes.len(), 1);

        server.join().unwrap();
    }

    #[test]
    fn landed_distinguishes_remote_and_discarded_versions_from_unknown_status() {
        let dir = tempfile::tempdir().unwrap();
        let job = Job { id: "job-1".into(), asset: "shot".into(), state: JobState::Done, number: Some(1), ..Job::default() };

        // Remote-only version (`absent: true`) -> render_output_unavailable, NOT render_status_unknown.
        let remote: AssetVersions = serde_json::from_value(json!({
            "asset": {
                "name": "shot",
                "kind": "video",
                "noun": "take",
                "versions": 1,
                "status": "take 1",
                "prefixes": [{
                    "id": "job-1",
                    "number": 1,
                    "prefix": "aa",
                    "main": { "output": "video", "path": "files/shot.mp4", "sha256": "aa", "field": "video", "absent": true }
                }]
            },
            "versions": []
        }))
        .unwrap();
        let err = resolve_landed_file(dir.path(), &job, 1, Some(&remote), None, false, true).unwrap_err();
        assert_eq!(err.code, "render_output_unavailable");

        // Discarded version -> render_output_unavailable, NOT render_status_unknown.
        let discarded: AssetVersions = serde_json::from_value(json!({
            "asset": { "name": "shot", "kind": "video", "noun": "take", "versions": 0, "status": "no take yet", "prefixes": [] },
            "versions": [],
            "discarded": [1]
        }))
        .unwrap();
        let err = resolve_landed_file(dir.path(), &job, 1, Some(&discarded), None, false, true).unwrap_err();
        assert_eq!(err.code, "render_output_unavailable");

        // Unknown / unrecorded version -> render_status_unknown.
        let empty: AssetVersions = serde_json::from_value(json!({
            "asset": { "name": "shot", "kind": "video", "noun": "take", "versions": 0, "status": "no take yet", "prefixes": [] },
            "versions": []
        }))
        .unwrap();
        let err = resolve_landed_file(dir.path(), &job, 1, Some(&empty), None, false, true).unwrap_err();
        assert_eq!(err.code, "render_status_unknown");
    }

    #[test]
    fn render_next_is_a_runnable_cozy_command() {
        let take = json!({"name": "shot_1", "number": 2, "file": "shot_1.png"});
        assert_eq!(render_next(&take).as_deref(), Some("cozy get shot_1"));
    }

    fn job_on(id: &str, asset: &str, state: JobState, machine: Option<&str>) -> Job {
        Job {
            id: id.into(),
            asset: asset.into(),
            state,
            machine: machine.map(str::to_owned),
            ..Job::default()
        }
    }

    #[test]
    fn default_render_joins_existing_active_job() {
        let board = Board {
            seq: 1,
            on: vec!["aresh".into()],
            jobs: vec![job_on("j-aresh", "foo", JobState::Waiting, Some("aresh"))],
            ..Board::default()
        };
        let names = vec!["foo".to_owned()];
        let plan = plan_render(&names, &board, &[], 1, false);
        assert!(plan.submit.is_empty());
        assert!(plan.ignore.is_empty());
        assert_eq!(plan.said.len(), 1);
        assert_eq!(plan.said[0].message, "foo is rendering: joined");

        let ctx = context();
        let mut follow = Follow::new(&ctx, &names, &board);
        follow.before.extend(plan.ignore);
        follow.adopt();
        assert_eq!(follow.mine, ["j-aresh"]);
    }

    #[test]
    fn explicit_on_machine_does_not_join_different_machine() {
        let board = Board {
            seq: 1,
            on: vec!["aresh".into()],
            jobs: vec![job_on("j-aresh", "foo", JobState::Running, Some("aresh"))],
            ..Board::default()
        };
        let names = vec!["foo".to_owned()];
        let on = vec![On::Machine("sylphinford".into())];
        let plan = plan_render(&names, &board, &on, 1, false);
        assert_eq!(plan.submit, vec![(1, vec!["foo".to_owned()])]);
        assert_eq!(plan.ignore, HashSet::from(["j-aresh".to_owned()]));
        assert!(plan.said.is_empty());

        let ctx = context();
        let mut follow = Follow::new(&ctx, &names, &board);
        follow.on.clone_from(&on);
        follow.before.extend(plan.ignore);
        follow.adopt();
        assert!(follow.mine.is_empty(), "must not adopt pre-existing job on aresh");

        // Newly submitted job on sylphinford is adopted, while a concurrent job on aresh is ignored.
        follow.board(Board {
            seq: 2,
            on: vec!["aresh".into(), "sylphinford".into()],
            jobs: vec![
                job_on("j-aresh", "foo", JobState::Running, Some("aresh")),
                job_on("j-aresh-2", "foo", JobState::Running, Some("aresh")),
                job_on("j-syl", "foo", JobState::Waiting, Some("sylphinford")),
            ],
            ..Board::default()
        });
        assert_eq!(follow.mine, ["j-syl"]);
    }

    #[test]
    fn explicit_on_machine_joins_job_already_on_matching_machine() {
        let board = Board {
            seq: 1,
            on: vec!["sylphinford".into()],
            jobs: vec![job_on("j-syl", "foo", JobState::Running, Some("SYLPHINFORD"))],
            ..Board::default()
        };
        let names = vec!["foo".to_owned()];
        let on = vec![On::Machine("sylphinford".into())];
        let plan = plan_render(&names, &board, &on, 1, false);
        assert!(plan.submit.is_empty());
        assert!(plan.ignore.is_empty());
        assert_eq!(plan.said.len(), 1);
        assert_eq!(plan.said[0].message, "foo is rendering: joined");

        // Unplaced waiting job joins only when the active board's entire target set is within --on.
        let unplaced_same = Board {
            seq: 1,
            on: vec!["sylphinford".into()],
            jobs: vec![job_on("j-wait", "foo", JobState::Waiting, None)],
            ..Board::default()
        };
        let plan_same = plan_render(&names, &unplaced_same, &on, 1, false);
        assert!(plan_same.submit.is_empty());
        assert!(plan_same.ignore.is_empty());

        let unplaced_other = Board {
            seq: 1,
            on: vec!["aresh".into(), "sylphinford".into()],
            jobs: vec![job_on("j-wait", "foo", JobState::Waiting, None)],
            ..Board::default()
        };
        let plan_other = plan_render(&names, &unplaced_other, &on, 1, false);
        assert_eq!(plan_other.submit, vec![(1, vec!["foo".to_owned()])]);
        assert_eq!(plan_other.ignore, HashSet::from(["j-wait".to_owned()]));
    }

    #[test]
    fn explicit_on_new_never_joins_existing_machine_job() {
        let board = Board {
            seq: 1,
            on: vec!["aresh".into()],
            jobs: vec![job_on("j-aresh", "foo", JobState::Running, Some("aresh"))],
            ..Board::default()
        };
        let names = vec!["foo".to_owned()];
        let on = vec![On::New(None)];
        let plan = plan_render(&names, &board, &on, 1, false);
        assert_eq!(plan.submit, vec![(1, vec!["foo".to_owned()])]);
        assert_eq!(plan.ignore, HashSet::from(["j-aresh".to_owned()]));
        assert!(plan.said.is_empty());

        // Follow adopts the newly created job once the rental machine receives a real name.
        let ctx = context();
        let mut follow = Follow::new(&ctx, &names, &board);
        follow.on.clone_from(&on);
        follow.before.extend(plan.ignore);
        follow.adopt();
        assert!(follow.mine.is_empty());
        follow.board(Board {
            seq: 2,
            jobs: vec![
                job_on("j-aresh", "foo", JobState::Running, Some("aresh")),
                job_on("j-rented", "foo", JobState::Running, Some("valen")),
            ],
            ..Board::default()
        });
        assert_eq!(follow.mine, ["j-rented"]);
    }

    #[test]
    fn multi_take_n_joins_matching_and_submits_remainder() {
        let board = Board {
            seq: 1,
            on: vec!["aresh".into()],
            jobs: vec![job_on("j-1", "foo", JobState::Running, Some("aresh"))],
            ..Board::default()
        };
        let names = vec!["foo".to_owned()];
        let plan = plan_render(&names, &board, &[], 2, false);
        assert_eq!(plan.submit, vec![(1, vec!["foo".to_owned()])]);
        assert!(plan.ignore.is_empty());
        assert_eq!(plan.said.len(), 1);
        assert!(plan.said[0].message.ends_with("joined"));

        // Mixed counts across nodes batch cleanly by remaining take count.
        let mixed = vec!["foo".to_owned(), "bar".to_owned()];
        let plan_mixed = plan_render(&mixed, &board, &[], 2, false);
        assert_eq!(
            plan_mixed.submit,
            vec![(1, vec!["foo".to_owned()]), (2, vec!["bar".to_owned()])]
        );
        assert!(plan_mixed.ignore.is_empty());
    }

    #[test]
    fn explicit_on_with_n_2_ignores_other_machine_and_submits_all_takes() {
        let board = Board {
            seq: 1,
            on: vec!["aresh".into()],
            jobs: vec![
                job_on("dee-36", "pool_plate", JobState::Waiting, Some("aresh")),
                job_on("dee-37", "catwalk_plate", JobState::Waiting, Some("aresh")),
                job_on("dee-38", "hall_plate", JobState::Waiting, Some("aresh")),
            ],
            ..Board::default()
        };
        let names = vec!["pool_plate".to_owned(), "catwalk_plate".to_owned(), "hall_plate".to_owned()];
        let on = vec![On::Machine("sylphinford".into())];
        let plan = plan_render(&names, &board, &on, 2, false);
        assert_eq!(plan.submit, vec![(2, names.clone())]);
        assert_eq!(
            plan.ignore,
            HashSet::from(["dee-36".to_owned(), "dee-37".to_owned(), "dee-38".to_owned()])
        );
        assert!(plan.said.is_empty());

        // If one node already has 1 active take on sylphinford alongside the aresh job, join that 1 and submit 1 more.
        let mut board_partial = board;
        board_partial.jobs.push(job_on("syl-1", "pool_plate", JobState::Running, Some("sylphinford")));
        let plan_partial = plan_render(&names, &board_partial, &on, 2, false);
        assert_eq!(
            plan_partial.submit,
            vec![
                (1, vec!["pool_plate".to_owned()]),
                (2, vec!["catwalk_plate".to_owned(), "hall_plate".to_owned()]),
            ]
        );
        assert_eq!(
            plan_partial.ignore,
            HashSet::from(["dee-36".to_owned(), "dee-37".to_owned(), "dee-38".to_owned()])
        );
        assert_eq!(plan_partial.said.len(), 1);
        assert_eq!(plan_partial.said[0].names, ["pool_plate"]);
    }

    #[test]
    fn pickup_never_joins_unrelated_active_job() {
        let board = Board {
            seq: 1,
            on: vec!["aresh".into()],
            jobs: vec![job_on("j-aresh", "shot_2", JobState::Running, Some("aresh"))],
            ..Board::default()
        };
        let names = vec!["shot_2".to_owned()];
        let plan = plan_render(&names, &board, &[], 1, true);
        assert_eq!(plan.submit, vec![(1, vec!["shot_2".to_owned()])]);
        assert_eq!(plan.ignore, HashSet::from(["j-aresh".to_owned()]));
        assert!(plan.said.is_empty());
    }
}
