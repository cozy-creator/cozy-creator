//! `cozy top`: single live interactive terminal dashboard showing machines, GPUs,
//! active & recent runs with completion times, and quick cancel/end actions.
use std::{
    collections::BTreeMap,
    io::{self, IsTerminal as _},
    process::ExitCode,
    time::{Duration, Instant},
};

use api::{
    calcifer::{
        Ended, GpuReading, GpuUse, LiveRentals, Machine, MachineKind, MachineList, MachineState,
        ProjectShowReply, Run, Shown, Status, StreamEvent, usd_an_hour,
    },
    error::{Error, Kind},
};
use crossterm::event::{Event as Input, EventStream, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use futures_util::{Stream, StreamExt as _, future::join_all};
use ratatui::{
    DefaultTerminal, Frame, Terminal,
    backend::Backend,
    layout::{Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Cell, Clear, Paragraph, Row, Table, TableState, Wrap},
};
use serde::Serialize;
use tokio::{sync::mpsc, task::JoinHandle};

use crate::{
    Context,
    calcifer_client::{Client, RunAddress, Watch, path},
    machine::{self, list as machine_list},
    output,
    run::{self, list as run_list},
    util::{self, Signals},
};

const RECONNECT_BACKOFF: Duration = Duration::from_millis(250);
const TICK_INTERVAL: Duration = Duration::from_secs(1);
const TOAST_TTL: Duration = Duration::from_secs(5);
const KEYBIND_HINT: &str =
    "Tab switch pane · j/k ↑/↓ select · c cancel run · e end machine · r refresh · q quit";

#[derive(clap::Args, Debug)]
pub(crate) struct Args {
    /// Only show runs from the current project.
    #[arg(long)]
    project: bool,
    /// Maximum recent runs to keep in the Runs pane.
    #[arg(long, default_value_t = 30, value_name = "N")]
    limit: u64,
}

#[derive(Serialize)]
struct TopSnapshot {
    rentals: LiveRentals,
    machines: Vec<Machine>,
    gpu_use: BTreeMap<String, GpuUse>,
    runs: Vec<Run>,
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    if ctx.json {
        return snapshot_json(ctx, &args).await;
    }
    if !ctx.term.stdout || !std::io::stdin().is_terminal() {
        return Err(Error::new(
            Kind::Usage,
            "not_a_tty",
            "cozy top requires an interactive terminal",
        )
        .remedy("pass --json for a one-shot snapshot, or use `cozy machine ls` / `cozy run ls`"));
    }

    let (project_id, project_label) = if args.project {
        let project = crate::project::identity(ctx).await?;
        let label = if project.key.is_empty() {
            project.id.clone()
        } else {
            project.key.clone()
        };
        (Some(project.id), Some(label))
    } else {
        (None, None)
    };

    let query = run_list::Query {
        project: project_id,
        limit: (args.limit > 0).then_some(args.limit),
        ..Default::default()
    };
    let reader = machine::reader(ctx).await;
    let calcifer = ctx.calcifer().await?;

    // Subscribe to both streams before reading initial state so changes in between are never missed.
    let machines_watch = calcifer.changes().await?.quiet();
    let runs_watch = calcifer.run_changes().await?.quiet();
    let initial_machines: MachineList = calcifer.get_query("/v1/machines", &reader).await?;
    let initial_runs = run_list::runs_with(&calcifer, &query).await?;

    let mut app = App::new(
        initial_machines.machines,
        initial_runs.runs,
        query.clone(),
        args.limit,
        project_label,
    );

    let (tx, mut rx) = mpsc::channel::<LiveEvent>(256);
    let mut tasks = TaskSet::default();

    // Background hub refresh + initial one-shot GPU readings so metrics populate right away.
    tasks.push(spawn_refresh(calcifer.clone(), reader.clone(), None, tx.clone()));
    tasks.push(spawn_initial_gpus(
        calcifer.clone(),
        app.ready_machine_names(),
        tx.clone(),
    ));
    tasks.push(tokio::spawn(run_machine_stream(
        calcifer.clone(),
        reader.clone(),
        Some(machines_watch),
        tx.clone(),
    )));
    tasks.push(tokio::spawn(run_runs_stream(
        calcifer.clone(),
        query.clone(),
        Some(runs_watch),
        tx.clone(),
    )));

    let mut guard = TerminalGuard::init()?;
    let mut keys = EventStream::new();
    let mut signals = Signals::new()?;
    let (action_tx, mut action_rx) = mpsc::unbounded_channel::<PendingAction>();

    // Dispatch non-blocking user actions (cancel run, end machine, refresh).
    let action_calcifer = calcifer.clone();
    let action_reader = reader;
    let action_query = query;
    let action_events = tx;
    tasks.push(tokio::spawn(async move {
        while let Some(action) = action_rx.recv().await {
            let calcifer = action_calcifer.clone();
            let events = action_events.clone();
            match action {
                PendingAction::Refresh => {
                    let reader = action_reader.clone();
                    let query = action_query.clone();
                    tokio::spawn(async move {
                        let mut q = reader;
                        q.push(("refresh", "true".into()));
                        if let Ok(list) = calcifer.get_query::<_, MachineList>("/v1/machines", &q).await {
                            let _ = events.send(LiveEvent::MachinesSnapshot(list.machines)).await;
                        }
                        if let Ok(runs) = run_list::runs_with(&calcifer, &query).await {
                            let _ = events.send(LiveEvent::RunsSnapshot(runs.runs)).await;
                        }
                        let _ = events.send(LiveEvent::Toast(Toast::info("Refreshed"))).await;
                    });
                }
                PendingAction::CancelRun { address, handle } => {
                    tokio::spawn(async move {
                        let toast = match calcifer.cancel(&address).await {
                            Ok(run) => {
                                let _ = events.send(LiveEvent::RunUpdated(Box::new(run))).await;
                                Toast::info(format!("Cancel requested for {handle}"))
                            }
                            Err(err) => Toast::error(format!("Cancel {handle} failed: {}", err.message)),
                        };
                        let _ = events.send(LiveEvent::Toast(toast)).await;
                    });
                }
                PendingAction::EndMachine { id, called } => {
                    tokio::spawn(async move {
                        let toast = match machine::route(&id) {
                            Ok(route) => match calcifer.delete::<Ended>(&route).await {
                                Ok(ended) => {
                                    let _ = events
                                        .send(LiveEvent::MachineUpdated(Box::new(ended.machine)))
                                        .await;
                                    Toast::info(format!("Ending {called}…"))
                                }
                                Err(err) => {
                                    Toast::error(format!("End {called} failed: {}", err.message))
                                }
                            },
                            Err(err) => Toast::error(format!("End {called} failed: {}", err.message)),
                        };
                        let _ = events.send(LiveEvent::Toast(toast)).await;
                    });
                }
            }
        }
    }));

    drive(
        &mut guard.0,
        &mut app,
        &mut rx,
        &mut keys,
        &mut signals,
        &action_tx,
    )
    .await?;
    drop(keys);
    drop(tasks);
    drop(guard);
    Ok(ExitCode::SUCCESS)
}

async fn snapshot_json(ctx: &Context, args: &Args) -> Result<ExitCode, Error> {
    let project = if args.project {
        Some(crate::project::identity(ctx).await?.id)
    } else {
        None
    };
    let mut machine_query = machine::reader(ctx).await;
    machine_query.push(("refresh", "true".into()));
    let calcifer = ctx.calcifer().await?;
    let list: MachineList = calcifer.get_query("/v1/machines", &machine_query).await?;

    let ready_names: Vec<String> = list
        .machines
        .iter()
        .filter(|m| m.state == MachineState::Ready)
        .map(|m| m.name.clone())
        .collect();
    let gpu_futures = ready_names.into_iter().map(|name| {
        let calcifer = calcifer.clone();
        async move {
            let route = machine::route(&name).ok()?;
            let reading: GpuUse = calcifer.get(&format!("{route}/gpus/now")).await.ok()?;
            Some((name, reading))
        }
    });
    let gpu_use: BTreeMap<String, GpuUse> = join_all(gpu_futures).await.into_iter().flatten().collect();

    let run_query = run_list::Query {
        project,
        limit: (args.limit > 0).then_some(args.limit),
        ..Default::default()
    };
    let runs = run_list::runs_with(&calcifer, &run_query).await?;

    output::json(&TopSnapshot {
        rentals: list.rentals,
        machines: list.machines,
        gpu_use,
        runs: runs.runs,
    });
    Ok(ExitCode::SUCCESS)
}

/// RAII guard restoring terminal mode on every exit path.
struct TerminalGuard(DefaultTerminal);

impl TerminalGuard {
    fn init() -> Result<Self, Error> {
        let terminal = ratatui::try_init().map_err(terminal_error)?;
        Ok(Self(terminal))
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        ratatui::restore();
    }
}

/// Aborts all spawned background tasks when dropped.
#[derive(Default)]
struct TaskSet(Vec<JoinHandle<()>>);

impl TaskSet {
    fn push(&mut self, handle: JoinHandle<()>) {
        self.0.push(handle);
    }
}

impl Drop for TaskSet {
    fn drop(&mut self) {
        for handle in &self.0 {
            handle.abort();
        }
    }
}

fn spawn_refresh(
    calcifer: Client,
    mut reader: Vec<(&'static str, String)>,
    runs_query: Option<run_list::Query>,
    tx: mpsc::Sender<LiveEvent>,
) -> JoinHandle<()> {
    reader.push(("refresh", "true".into()));
    tokio::spawn(async move {
        if let Ok(list) = calcifer.get_query::<_, MachineList>("/v1/machines", &reader).await {
            let _ = tx.send(LiveEvent::MachinesSnapshot(list.machines)).await;
        }
        if let Some(query) = runs_query
            && let Ok(list) = run_list::runs_with(&calcifer, &query).await
        {
            let _ = tx.send(LiveEvent::RunsSnapshot(list.runs)).await;
        }
    })
}

fn spawn_initial_gpus(
    calcifer: Client,
    names: Vec<String>,
    tx: mpsc::Sender<LiveEvent>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let futures = names.into_iter().map(|name| {
            let calcifer = calcifer.clone();
            let tx = tx.clone();
            async move {
                if let Ok(route) = machine::route(&name)
                    && let Ok(reading) = calcifer.get::<GpuUse>(&format!("{route}/gpus/now")).await
                {
                    let _ = tx.send(LiveEvent::MachineGpus { name, reading }).await;
                }
            }
        });
        let _ = join_all(futures).await;
    })
}

async fn run_machine_stream(
    calcifer: Client,
    reader: Vec<(&'static str, String)>,
    mut watch: Option<Watch<StreamEvent>>,
    tx: mpsc::Sender<LiveEvent>,
) {
    loop {
        let mut stream = match watch.take() {
            Some(stream) => stream,
            None => match calcifer.changes().await {
                Ok(stream) => {
                    let _ = tx.send(LiveEvent::Connection(Connection::Connected)).await;
                    if let Ok(list) = calcifer.get_query::<_, MachineList>("/v1/machines", &reader).await {
                        let _ = tx.send(LiveEvent::MachinesSnapshot(list.machines)).await;
                    }
                    drop(spawn_refresh(calcifer.clone(), reader.clone(), None, tx.clone()));
                    stream.quiet()
                }
                Err(_) => {
                    let _ = tx.send(LiveEvent::Connection(Connection::Reconnecting)).await;
                    tokio::time::sleep(RECONNECT_BACKOFF).await;
                    continue;
                }
            },
        };

        loop {
            let next = tokio::select! {
                event = stream.change() => Some(event),
                () = tokio::time::sleep(Duration::from_secs(15)) => {
                    if let Some(silent) = stream.silence() {
                        let _ = tx.send(LiveEvent::Connection(Connection::Silent(silent))).await;
                    }
                    None
                }
            };
            let Some(event) = next else { continue };
            let Some(event) = event else { break };
            if tx.send(LiveEvent::Connection(Connection::Connected)).await.is_err() {
                return;
            }
            match event {
                StreamEvent::Hello { stream: id, .. } => {
                    let calcifer = calcifer.clone();
                    tokio::spawn(async move {
                        let endpoint = path(&["v1", "events", &id]);
                        let shown = Shown {
                            projects: vec![],
                            observe_only: true,
                            machines: true,
                            gpus: true,
                            ..Shown::default()
                        };
                        let _ = calcifer.put::<Shown, ProjectShowReply>(&endpoint, &shown).await;
                    });
                }
                StreamEvent::MachineUpdated { machine } => {
                    if tx.send(LiveEvent::MachineUpdated(machine)).await.is_err() {
                        return;
                    }
                }
                StreamEvent::MachineRemoved { name } => {
                    if tx.send(LiveEvent::MachineRemoved(name)).await.is_err() {
                        return;
                    }
                }
                StreamEvent::MachineGpus { name, reading } => {
                    if tx.send(LiveEvent::MachineGpus { name, reading }).await.is_err() {
                        return;
                    }
                }
                _ => {}
            }
        }

        if tx.send(LiveEvent::Connection(Connection::Reconnecting)).await.is_err() {
            return;
        }
        tokio::time::sleep(RECONNECT_BACKOFF).await;
    }
}

async fn run_runs_stream(
    calcifer: Client,
    query: run_list::Query,
    mut watch: Option<Watch<StreamEvent>>,
    tx: mpsc::Sender<LiveEvent>,
) {
    loop {
        let mut stream = match watch.take() {
            Some(stream) => stream,
            None => match calcifer.run_changes().await {
                Ok(stream) => {
                    if let Ok(list) = run_list::runs_with(&calcifer, &query).await
                        && tx.send(LiveEvent::RunsSnapshot(list.runs)).await.is_err()
                    {
                        return;
                    }
                    stream.quiet()
                }
                Err(_) => {
                    tokio::time::sleep(RECONNECT_BACKOFF).await;
                    continue;
                }
            },
        };

        while let Some(event) = stream.change().await {
            if let StreamEvent::RunUpdated { run } = event
                && tx.send(LiveEvent::RunUpdated(run)).await.is_err()
            {
                return;
            }
        }

        tokio::time::sleep(RECONNECT_BACKOFF).await;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pane {
    Machines,
    Runs,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Connection {
    Connected,
    Reconnecting,
    Silent(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Toast {
    message: String,
    is_error: bool,
    expires_at: Instant,
}

impl Toast {
    fn info(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            is_error: false,
            expires_at: Instant::now() + TOAST_TTL,
        }
    }

    fn error(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            is_error: true,
            expires_at: Instant::now() + TOAST_TTL,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Modal {
    CancelRun {
        address: RunAddress,
        handle: String,
        target: String,
    },
    EndMachine {
        id: String,
        called: String,
        rate: Option<String>,
        is_rental: bool,
    },
}

enum PendingAction {
    Refresh,
    CancelRun { address: RunAddress, handle: String },
    EndMachine { id: String, called: String },
}

enum LiveEvent {
    MachinesSnapshot(Vec<Machine>),
    MachineUpdated(Box<Machine>),
    MachineRemoved(String),
    MachineGpus { name: String, reading: GpuUse },
    RunsSnapshot(Vec<Run>),
    RunUpdated(Box<Run>),
    Connection(Connection),
    Toast(Toast),
}

enum KeyOutcome {
    Continue,
    Action(PendingAction),
    Quit,
}

struct App {
    machines: Vec<Machine>,
    gpu_use: BTreeMap<String, GpuUse>,
    runs: Vec<Run>,
    query: run_list::Query,
    limit: u64,
    project_label: Option<String>,
    connection: Connection,
    focus: Pane,
    machine_state: TableState,
    run_state: TableState,
    modal: Option<Modal>,
    toast: Option<Toast>,
}

impl App {
    fn new(
        machines: Vec<Machine>,
        runs: Vec<Run>,
        query: run_list::Query,
        limit: u64,
        project_label: Option<String>,
    ) -> Self {
        let mut app = Self {
            machines,
            gpu_use: BTreeMap::new(),
            runs,
            query,
            limit,
            project_label,
            connection: Connection::Connected,
            focus: Pane::Machines,
            machine_state: TableState::default(),
            run_state: TableState::default(),
            modal: None,
            toast: None,
        };
        app.sort_and_trim_runs();
        app.clamp_selections();
        app
    }

    fn live_machines(&self) -> Vec<&Machine> {
        self.machines
            .iter()
            .filter(|m| m.state != MachineState::Ended)
            .collect()
    }

    fn ready_machine_names(&self) -> Vec<String> {
        self.machines
            .iter()
            .filter(|m| m.state == MachineState::Ready)
            .map(|m| m.name.clone())
            .collect()
    }

    fn live_rentals(&self) -> LiveRentals {
        LiveRentals::of(
            self.machines
                .iter()
                .filter(|m| m.state != MachineState::Ended)
                .filter_map(|m| m.rental.as_ref()),
        )
    }

    fn clamp_selections(&mut self) {
        let machine_count = self.live_machines().len();
        clamp_table_state(&mut self.machine_state, machine_count);
        let run_count = self.runs.len();
        clamp_table_state(&mut self.run_state, run_count);
    }

    fn expire_toast(&mut self) {
        if self.toast.as_ref().is_some_and(|t| Instant::now() >= t.expires_at) {
            self.toast = None;
        }
    }

    fn apply_event(&mut self, event: LiveEvent) {
        match event {
            LiveEvent::MachinesSnapshot(machines) => {
                self.machines = machines;
                self.gpu_use.retain(|name, _| {
                    self.machines
                        .iter()
                        .any(|m| m.name == *name && m.state == MachineState::Ready)
                });
            }
            LiveEvent::MachineUpdated(machine) => {
                let machine = *machine;
                if machine.state != MachineState::Ready {
                    self.gpu_use.remove(&machine.name);
                }
                match self.machines.iter_mut().find(|m| m.name == machine.name) {
                    Some(slot) => *slot = machine,
                    None => self.machines.push(machine),
                }
            }
            LiveEvent::MachineRemoved(name) => {
                self.machines.retain(|m| m.name != name);
                self.gpu_use.remove(&name);
            }
            LiveEvent::MachineGpus { name, reading } => {
                self.gpu_use.insert(name, reading);
            }
            LiveEvent::RunsSnapshot(runs) => {
                self.runs = runs;
                self.sort_and_trim_runs();
            }
            LiveEvent::RunUpdated(run) => {
                let run = *run;
                let fits = run_list::matches(&self.query, &run);
                match self
                    .runs
                    .iter()
                    .position(|r| r.project_id == run.project_id && r.id == run.id)
                {
                    Some(idx) if fits => self.runs[idx] = run,
                    Some(idx) => {
                        self.runs.remove(idx);
                    }
                    None if fits => self.runs.push(run),
                    None => {}
                }
                self.sort_and_trim_runs();
            }
            LiveEvent::Connection(state) => {
                self.connection = state;
            }
            LiveEvent::Toast(toast) => {
                self.toast = Some(toast);
            }
        }
        self.clamp_selections();
    }

    /// Orders active runs first (`InProgress`, then `Queued` by `queue_position`), followed by
    /// settled runs newest-first. Always keeps all active runs plus recent settled up to `limit`.
    fn sort_and_trim_runs(&mut self) {
        self.runs.sort_by(|a, b| {
            run_sort_key(a).cmp(&run_sort_key(b))
        });
        if self.limit > 0 {
            let cap = self.limit as usize;
            let active_count = self
                .runs
                .iter()
                .filter(|r| matches!(r.status, Status::InProgress | Status::Queued))
                .count();
            let keep = cap.max(active_count);
            self.runs.truncate(keep);
        }
    }

    fn selected_machine(&self) -> Option<&Machine> {
        let live = self.live_machines();
        let idx = self.machine_state.selected()?;
        live.get(idx).copied()
    }

    fn selected_run(&self) -> Option<&Run> {
        let idx = self.run_state.selected()?;
        self.runs.get(idx)
    }

    fn handle_key(&mut self, key: KeyEvent) -> KeyOutcome {
        if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
            return KeyOutcome::Quit;
        }

        if let Some(modal) = self.modal.clone() {
            return match key.code {
                KeyCode::Enter | KeyCode::Char('y' | 'Y') => {
                    self.modal = None;
                    match modal {
                        Modal::CancelRun { address, handle, .. } => {
                            self.toast = Some(Toast::info(format!("Canceling {handle}…")));
                            KeyOutcome::Action(PendingAction::CancelRun { address, handle })
                        }
                        Modal::EndMachine { id, called, .. } => {
                            self.toast = Some(Toast::info(format!("Ending {called}…")));
                            KeyOutcome::Action(PendingAction::EndMachine { id, called })
                        }
                    }
                }
                KeyCode::Esc | KeyCode::Char('n' | 'N') => {
                    self.modal = None;
                    KeyOutcome::Continue
                }
                _ => KeyOutcome::Continue,
            };
        }

        match key.code {
            KeyCode::Char('q') | KeyCode::Esc => KeyOutcome::Quit,
            KeyCode::Tab | KeyCode::BackTab => {
                self.focus = match self.focus {
                    Pane::Machines => Pane::Runs,
                    Pane::Runs => Pane::Machines,
                };
                KeyOutcome::Continue
            }
            KeyCode::Down | KeyCode::Char('j') => {
                match self.focus {
                    Pane::Machines => {
                        let len = self.live_machines().len();
                        move_selection(&mut self.machine_state, len, 1);
                    }
                    Pane::Runs => move_selection(&mut self.run_state, self.runs.len(), 1),
                }
                KeyOutcome::Continue
            }
            KeyCode::Up | KeyCode::Char('k') => {
                match self.focus {
                    Pane::Machines => {
                        let len = self.live_machines().len();
                        move_selection(&mut self.machine_state, len, -1);
                    }
                    Pane::Runs => move_selection(&mut self.run_state, self.runs.len(), -1),
                }
                KeyOutcome::Continue
            }
            KeyCode::Char('r') => {
                self.toast = Some(Toast::info("Refreshing…"));
                KeyOutcome::Action(PendingAction::Refresh)
            }
            KeyCode::Char('c') => {
                let Some(run) = self.selected_run() else {
                    self.toast = Some(Toast::error("No run selected"));
                    return KeyOutcome::Continue;
                };
                if run::settled(run) {
                    self.toast = Some(Toast::error(format!(
                        "Run {} is already {}",
                        run::handle(run),
                        run_list::status(run)
                    )));
                    return KeyOutcome::Continue;
                }
                self.modal = Some(Modal::CancelRun {
                    address: RunAddress::of(run),
                    handle: run::handle(run),
                    target: run_list::target(run),
                });
                KeyOutcome::Continue
            }
            KeyCode::Char('e') => {
                let Some(m) = self.selected_machine() else {
                    self.toast = Some(Toast::error("No machine selected"));
                    return KeyOutcome::Continue;
                };
                if m.kind == MachineKind::Local {
                    self.toast = Some(Toast::error("Cannot end the local machine"));
                    return KeyOutcome::Continue;
                }
                let id = m.rental_id.clone().unwrap_or_else(|| m.name.clone());
                let rate = m.rental.as_ref().map(|r| format!("{}/hr", usd_an_hour(r.usd_micros_per_hour)));
                self.modal = Some(Modal::EndMachine {
                    id,
                    called: m.called().to_owned(),
                    rate,
                    is_rental: m.kind == MachineKind::Rental,
                });
                KeyOutcome::Continue
            }
            _ => KeyOutcome::Continue,
        }
    }

    fn draw(&mut self, frame: &mut Frame) {
        self.expire_toast();
        let area = frame.area();
        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(2),
                Constraint::Percentage(45),
                Constraint::Min(6),
                Constraint::Length(1),
            ])
            .split(area);

        self.draw_header(frame, chunks[0]);
        self.draw_machines(frame, chunks[1]);
        self.draw_runs(frame, chunks[2]);
        self.draw_footer(frame, chunks[3]);

        if let Some(modal) = &self.modal {
            draw_modal(frame, area, modal);
        }
    }

    fn draw_header(&self, frame: &mut Frame, area: Rect) {
        let rentals = self.live_rentals();
        let running = self.runs.iter().filter(|r| r.status == Status::InProgress).count();
        let queued = self.runs.iter().filter(|r| r.status == Status::Queued).count();

        let rental_text = if rentals.count > 0 {
            format!(
                "{} rental{} · {}/hr{}",
                rentals.count,
                if rentals.count == 1 { "" } else { "s" },
                usd_an_hour(rentals.usd_micros_per_hour),
                machine_list::accrued(&rentals)
            )
        } else {
            "0 rentals · $0.00/hr".to_owned()
        };

        let scope_text = match &self.project_label {
            Some(name) => format!("project: {name}"),
            None => "all projects".to_owned(),
        };

        let (conn_label, conn_style): (&str, Style) = match &self.connection {
            Connection::Connected => ("live", Style::new().fg(Color::Green).add_modifier(Modifier::BOLD)),
            Connection::Reconnecting => (
                "reconnecting…",
                Style::new().fg(Color::Yellow).add_modifier(Modifier::BOLD),
            ),
            Connection::Silent(msg) => (
                msg.as_str(),
                Style::new().fg(Color::Red).add_modifier(Modifier::BOLD),
            ),
        };

        let line = Line::from(vec![
            Span::styled("cozy top", Style::new().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
            Span::raw("  │  "),
            Span::styled(rental_text, Style::new().add_modifier(Modifier::BOLD)),
            Span::raw("  │  "),
            Span::styled(
                format!("{running} running"),
                if running > 0 {
                    Style::new().fg(Color::Cyan).add_modifier(Modifier::BOLD)
                } else {
                    Style::new().fg(Color::DarkGray)
                },
            ),
            Span::raw(" · "),
            Span::styled(
                format!("{queued} queued"),
                if queued > 0 {
                    Style::new().fg(Color::Yellow)
                } else {
                    Style::new().fg(Color::DarkGray)
                },
            ),
            Span::raw("  │  "),
            Span::styled(scope_text, Style::new().fg(Color::DarkGray)),
            Span::raw("  │  "),
            Span::styled(conn_label, conn_style),
        ]);

        let block = Block::default()
            .borders(Borders::BOTTOM)
            .border_style(Style::new().fg(Color::DarkGray));
        frame.render_widget(Paragraph::new(line).block(block), area);
    }

    fn draw_machines(&mut self, frame: &mut Frame, area: Rect) {
        let live: Vec<Machine> = self.live_machines().into_iter().cloned().collect();
        let focused = self.focus == Pane::Machines;
        let border_style = pane_border_style(focused);
        let title_style = pane_title_style(focused);
        let block = Block::default()
            .borders(Borders::ALL)
            .border_style(border_style)
            .title(Span::styled(format!(" Machines ({}) ", live.len()), title_style));

        let inner = block.inner(area);
        frame.render_widget(block, area);

        if live.is_empty() {
            frame.render_widget(
                Paragraph::new("No active machines.").style(Style::new().fg(Color::DarkGray)),
                inner,
            );
            return;
        }

        let selected_idx = self.machine_state.selected().unwrap_or(0).min(live.len() - 1);
        let detail_lines = machine_detail_lines(&live[selected_idx], self.gpu_use.get(&live[selected_idx].name));
        let show_detail = !detail_lines.is_empty() && inner.height >= 6;
        let detail_height = if show_detail {
            (detail_lines.len().min(3) as u16) + 1
        } else {
            0
        };

        let (table_area, detail_area) = if show_detail {
            let split = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Min(3), Constraint::Length(detail_height)])
                .split(inner);
            (split[0], Some(split[1]))
        } else {
            (inner, None)
        };

        let rows: Vec<Row> = live
            .iter()
            .map(|m| {
                let gpu_reading = self.gpu_use.get(&m.name);
                let alarmed = machine_is_alarmed(m, gpu_reading);
                let state_text = machine_list::state_cell(m);
                let gpus_text = machine_gpus_cell(m, gpu_reading);
                let temp_pwr_text = machine_temp_pwr_cell(gpu_reading);
                let rate_text = m
                    .rental
                    .as_ref()
                    .map_or_else(|| "—".into(), |r| usd_an_hour(r.usd_micros_per_hour));
                let spent_text = m
                    .rental
                    .as_ref()
                    .map_or_else(|| "—".into(), machine_list::spent);
                let jobs_text = format!("{}/{}", m.running, m.queued);
                let ends_text = machine_list::ends_cell(m);

                let state_style = if alarmed {
                    Style::new().fg(Color::Red).add_modifier(Modifier::BOLD)
                } else {
                    match m.state {
                        MachineState::Ready => Style::new().fg(Color::Green),
                        MachineState::Booting | MachineState::Ending => Style::new().fg(Color::Yellow),
                        MachineState::Stopped => Style::new().fg(Color::DarkGray),
                        _ => Style::default(),
                    }
                };

                let row = Row::new(vec![
                    Cell::from(m.called().to_owned()),
                    Cell::from(state_text).style(state_style),
                    Cell::from(gpus_text),
                    Cell::from(temp_pwr_text),
                    Cell::from(rate_text),
                    Cell::from(spent_text),
                    Cell::from(jobs_text),
                    Cell::from(ends_text),
                ]);

                if alarmed {
                    row.style(Style::new().fg(Color::Red).add_modifier(Modifier::BOLD))
                } else {
                    row
                }
            })
            .collect();

        let headers = Row::new([
            "MACHINE",
            "STATE",
            "GPUS / UTIL / VRAM",
            "TEMP / PWR",
            "$/HR",
            "SPENT",
            "JOBS",
            "ENDS",
        ])
        .style(Style::new().add_modifier(Modifier::BOLD));

        let widths = [
            Constraint::Length(14),
            Constraint::Length(16),
            Constraint::Min(28),
            Constraint::Length(20),
            Constraint::Length(8),
            Constraint::Length(10),
            Constraint::Length(6),
            Constraint::Fill(1),
        ];

        let highlight = if focused {
            Style::new().add_modifier(Modifier::REVERSED)
        } else {
            Style::new().bg(Color::DarkGray)
        };

        let table = Table::new(rows, widths)
            .header(headers)
            .row_highlight_style(highlight)
            .column_spacing(2);
        frame.render_stateful_widget(table, table_area, &mut self.machine_state);

        if let Some(detail_area) = detail_area {
            let detail_block = Block::default()
                .borders(Borders::TOP)
                .border_style(Style::new().fg(Color::DarkGray))
                .title(Span::styled(
                    format!(" {} detail ", live[selected_idx].called()),
                    Style::new().fg(Color::DarkGray),
                ));
            let lines: Vec<Line> = detail_lines.into_iter().take(3).collect();
            frame.render_widget(Paragraph::new(lines).block(detail_block), detail_area);
        }
    }

    fn draw_runs(&mut self, frame: &mut Frame, area: Rect) {
        let focused = self.focus == Pane::Runs;
        let border_style = pane_border_style(focused);
        let title_style = pane_title_style(focused);
        let block = Block::default()
            .borders(Borders::ALL)
            .border_style(border_style)
            .title(Span::styled(format!(" Runs ({}) ", self.runs.len()), title_style));

        let inner = block.inner(area);
        frame.render_widget(block, area);

        if self.runs.is_empty() {
            frame.render_widget(
                Paragraph::new("No runs yet.").style(Style::new().fg(Color::DarkGray)),
                inner,
            );
            return;
        }

        let now = util::now_ms_u64();
        let rows: Vec<Row> = self
            .runs
            .iter()
            .map(|run| {
                let status_text = run_list::status(run);
                let status_style = match run.status {
                    Status::InProgress => Style::new().fg(Color::Cyan).add_modifier(Modifier::BOLD),
                    Status::Queued => Style::new().fg(Color::Yellow),
                    Status::Completed => Style::new().fg(Color::Green),
                    Status::Failed => Style::new().fg(Color::Red).add_modifier(Modifier::BOLD),
                    Status::Canceled | Status::Unknown => Style::new().fg(Color::DarkGray),
                };
                Row::new(vec![
                    Cell::from(run::handle(run)),
                    Cell::from(status_text).style(status_style),
                    Cell::from(run_list::target(run)),
                    Cell::from(run.machine.clone().unwrap_or_else(|| "—".into())),
                    Cell::from(run_list::progress(run)),
                    Cell::from(run_time_cell(run, now)),
                ])
            })
            .collect();

        let headers = Row::new(["RUN", "STATUS", "TARGET", "MACHINE", "STAGE / PROGRESS", "TIME"])
            .style(Style::new().add_modifier(Modifier::BOLD));

        let widths = [
            Constraint::Length(12),
            Constraint::Length(12),
            Constraint::Length(28),
            Constraint::Length(14),
            Constraint::Fill(1),
            Constraint::Length(14),
        ];

        let highlight = if focused {
            Style::new().add_modifier(Modifier::REVERSED)
        } else {
            Style::new().bg(Color::DarkGray)
        };

        let table = Table::new(rows, widths)
            .header(headers)
            .row_highlight_style(highlight)
            .column_spacing(2);
        frame.render_stateful_widget(table, inner, &mut self.run_state);
    }

    fn draw_footer(&self, frame: &mut Frame, area: Rect) {
        let widget = match &self.toast {
            Some(toast) => {
                let style = if toast.is_error {
                    Style::new().fg(Color::Red).add_modifier(Modifier::BOLD)
                } else {
                    Style::new().fg(Color::Green)
                };
                Paragraph::new(Line::from(Span::styled(toast.message.as_str(), style)))
            }
            None => Paragraph::new(Line::from(Span::styled(
                KEYBIND_HINT,
                Style::new().fg(Color::DarkGray),
            ))),
        };
        frame.render_widget(widget, area);
    }
}

fn draw_modal(frame: &mut Frame, area: Rect, modal: &Modal) {
    let (title, lines) = match modal {
        Modal::CancelRun { handle, target, .. } => (
            " Confirm cancel ",
            vec![
                Line::from(Span::styled(
                    format!("Cancel run {handle} ({target})?"),
                    Style::new().add_modifier(Modifier::BOLD),
                )),
                Line::from(""),
                Line::from(Span::styled(
                    "[y/Enter] Cancel · [n/Esc] Back",
                    Style::new().fg(Color::Yellow),
                )),
            ],
        ),
        Modal::EndMachine {
            called,
            rate,
            is_rental,
            ..
        } => {
            let headline = match rate {
                Some(rate) => format!("End machine {called} ({rate})?"),
                None => format!("End machine {called}?"),
            };
            let detail = if *is_rental {
                "Temporary pod files will be lost."
            } else {
                "This removes the added machine from Cozy."
            };
            (
                " Confirm end ",
                vec![
                    Line::from(Span::styled(headline, Style::new().add_modifier(Modifier::BOLD))),
                    Line::from(detail),
                    Line::from(""),
                    Line::from(Span::styled(
                        "[y/Enter] End · [n/Esc] Back",
                        Style::new().fg(Color::Red).add_modifier(Modifier::BOLD),
                    )),
                ],
            )
        }
    };

    let width = 64u16.min(area.width.saturating_sub(4)).max(24);
    let height = (lines.len() as u16 + 2).min(area.height.saturating_sub(2)).max(5);
    let popup = centered_rect(width, height, area);
    frame.render_widget(Clear, popup);
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::new().fg(Color::Yellow).add_modifier(Modifier::BOLD))
        .title(Span::styled(title, Style::new().fg(Color::Yellow).add_modifier(Modifier::BOLD)));
    let paragraph = Paragraph::new(lines).block(block).wrap(Wrap { trim: false });
    frame.render_widget(paragraph, popup);
}

fn centered_rect(width: u16, height: u16, area: Rect) -> Rect {
    let x = area.x + area.width.saturating_sub(width) / 2;
    let y = area.y + area.height.saturating_sub(height) / 2;
    Rect::new(x, y, width.min(area.width), height.min(area.height))
}

fn pane_border_style(focused: bool) -> Style {
    if focused {
        Style::new().fg(Color::Cyan)
    } else {
        Style::new().fg(Color::DarkGray)
    }
}

fn pane_title_style(focused: bool) -> Style {
    if focused {
        Style::new().fg(Color::Cyan).add_modifier(Modifier::BOLD)
    } else {
        Style::new().fg(Color::Gray)
    }
}

fn clamp_table_state(state: &mut TableState, len: usize) {
    if len == 0 {
        state.select(None);
    } else {
        let next = state.selected().map_or(0, |i| i.min(len - 1));
        state.select(Some(next));
    }
}

fn move_selection(state: &mut TableState, len: usize, delta: isize) {
    if len == 0 {
        state.select(None);
        return;
    }
    let current = state.selected().unwrap_or(0) as isize;
    let next = (current + delta).clamp(0, (len - 1) as isize) as usize;
    state.select(Some(next));
}

/// Sort key placing active runs first (`InProgress`, then `Queued` by `queue_position`),
/// followed by settled runs newest-first.
fn run_sort_key(run: &Run) -> (u8, u32, i64, u64) {
    match run.status {
        Status::InProgress => (
            0,
            0,
            run.started_at_ms.unwrap_or(run.created_at_ms).saturating_neg(),
            u64::MAX - run.number,
        ),
        Status::Queued => (
            1,
            run.queue_position.unwrap_or(u32::MAX),
            run.created_at_ms,
            run.number,
        ),
        Status::Completed | Status::Failed | Status::Canceled | Status::Unknown => (
            2,
            0,
            run.settled_at_ms.unwrap_or(run.created_at_ms).saturating_neg(),
            u64::MAX - run.number,
        ),
    }
}

fn gpu_is_alarmed(gpu: &GpuReading) -> bool {
    !gpu.throttles.is_empty() || gpu.temperature_c.is_some_and(|temp| temp >= 85)
}

fn machine_is_alarmed(machine: &Machine, gpu_use: Option<&GpuUse>) -> bool {
    machine.broken.is_some()
        || machine.end_failed.is_some()
        || machine
            .status
            .as_ref()
            .is_some_and(|s| !s.slowed().is_empty())
        || gpu_use.is_some_and(|u| u.gpus.iter().any(gpu_is_alarmed))
}

fn util_bar(percent: u32) -> String {
    const SLOTS: usize = 8;
    let clamped = percent.min(100) as usize;
    let filled = (clamped * SLOTS + 50) / 100;
    let mut bar = String::with_capacity(SLOTS + 2);
    bar.push('[');
    for idx in 0..SLOTS {
        bar.push(if idx < filled { '█' } else { '░' });
    }
    bar.push(']');
    bar
}

fn machine_gpus_cell(machine: &Machine, gpu_use: Option<&GpuUse>) -> String {
    if let Some(use_now) = gpu_use
        && !use_now.gpus.is_empty()
    {
        let count = use_now.gpus.len();
        let avg_util: u32 = use_now.gpus.iter().map(|g| g.busy_percent).sum::<u32>() / count as u32;
        let used_bytes: u64 = use_now.gpus.iter().map(|g| g.memory_used_bytes).sum();
        let mut total_bytes: u64 = use_now.gpus.iter().map(|g| g.memory_total_bytes).sum();
        if total_bytes == 0
            && let Some(status) = &machine.status
        {
            total_bytes = status.gpus.iter().map(|g| g.memory_bytes).sum();
        }
        let vram = if total_bytes > 0 {
            format!(
                "{:.1}/{:.0} GiB",
                used_bytes as f64 / (1u64 << 30) as f64,
                total_bytes as f64 / (1u64 << 30) as f64
            )
        } else {
            output::bytes(used_bytes)
        };
        let prefix = if count > 1 { format!("{count}× ") } else { String::new() };
        return format!("{prefix}{avg_util:>3}% {} {vram}", util_bar(avg_util));
    }
    machine_list::gpus_cell(machine)
}

fn machine_temp_pwr_cell(gpu_use: Option<&GpuUse>) -> String {
    let Some(use_now) = gpu_use.filter(|u| !u.gpus.is_empty()) else {
        return "—".into();
    };
    let max_temp = use_now.gpus.iter().filter_map(|g| g.temperature_c).max();
    let power_w: u32 = use_now.gpus.iter().filter_map(|g| g.power_w).sum();
    let has_power = use_now.gpus.iter().any(|g| g.power_w.is_some());
    let limit_w: u32 = use_now.gpus.iter().filter_map(|g| g.power_limit_w).sum();
    let has_limit = use_now.gpus.iter().any(|g| g.power_limit_w.is_some());
    let throttled = use_now.gpus.iter().any(|g| !g.throttles.is_empty());

    let mut parts = Vec::new();
    if let Some(temp) = max_temp {
        parts.push(format!("{temp}°C"));
    }
    if has_power {
        if has_limit && limit_w > 0 {
            parts.push(format!("{power_w}/{limit_w}W"));
        } else {
            parts.push(format!("{power_w}W"));
        }
    }
    if throttled {
        parts.push("THROT".into());
    }
    if parts.is_empty() {
        "—".into()
    } else {
        parts.join(" ")
    }
}

fn machine_detail_lines(machine: &Machine, gpu_use: Option<&GpuUse>) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    if let Some(broken) = machine_list::broken(machine) {
        lines.push(Line::from(Span::styled(
            format!("alert: {broken}"),
            Style::new().fg(Color::Red).add_modifier(Modifier::BOLD),
        )));
    }
    if let Some(why) = &machine.end_failed {
        lines.push(Line::from(Span::styled(
            format!("alert: end failed: {why}"),
            Style::new().fg(Color::Red).add_modifier(Modifier::BOLD),
        )));
    }
    if let Some(status) = &machine.status {
        for slow in status.slowed() {
            lines.push(Line::from(Span::styled(
                format!("alert: {slow}"),
                Style::new().fg(Color::Red).add_modifier(Modifier::BOLD),
            )));
        }
    }
    if let Some(why) = &machine.unreachable {
        lines.push(Line::from(Span::styled(
            format!("unreachable: {why}"),
            Style::new().fg(Color::Yellow),
        )));
    }
    if let Some(use_now) = gpu_use {
        for gpu in &use_now.gpus {
            let label = format!("GPU {}: {}", gpu.index, machine_list::gpu_now(gpu));
            let style = if gpu_is_alarmed(gpu) {
                Style::new().fg(Color::Red).add_modifier(Modifier::BOLD)
            } else {
                Style::default()
            };
            lines.push(Line::from(Span::styled(label, style)));
        }
    } else if let Some(status) = &machine.status {
        for gpu in &status.gpus {
            lines.push(Line::from(format!(
                "GPU {}: {} · {} GiB",
                gpu.index,
                gpu.name,
                gpu.memory_bytes >> 30
            )));
        }
    }
    for op in machine.operations.iter().chain(machine.status.iter().flat_map(|status| &status.activity)) {
        let (kind, desc) = machine_list::operation_line(op);
        lines.push(Line::from(Span::styled(
            format!("{kind}: {desc}"),
            Style::new().fg(Color::Cyan),
        )));
    }
    lines
}

/// Live ticking elapsed for `InProgress`, `took X.Xs` for settled runs, `—` for queued.
fn run_time_cell(run: &Run, now_ms: u64) -> String {
    match run.status {
        Status::InProgress => match run.started_at_ms {
            Some(at) => {
                let elapsed = now_ms.saturating_sub(at.max(0) as u64);
                util::duration_ms(elapsed as f64)
            }
            None => "—".into(),
        },
        Status::Queued | Status::Unknown => "—".into(),
        Status::Completed | Status::Failed | Status::Canceled => {
            let ms = run.execution_ms.or_else(|| {
                run.settled_at_ms
                    .zip(run.started_at_ms)
                    .map(|(end, start)| end.saturating_sub(start).max(0) as u64)
            });
            match ms {
                Some(ms) => format!("took {}", util::duration_ms(ms as f64)),
                None => "—".into(),
            }
        }
    }
}

async fn drive<B: Backend>(
    terminal: &mut Terminal<B>,
    app: &mut App,
    events: &mut mpsc::Receiver<LiveEvent>,
    keys: &mut (impl Stream<Item = io::Result<Input>> + Unpin),
    signals: &mut Signals,
    actions: &mpsc::UnboundedSender<PendingAction>,
) -> Result<(), Error> {
    let drew = |e: B::Error| terminal_error(io::Error::other(e.to_string()));
    let mut events_open = true;
    loop {
        terminal.draw(|frame| app.draw(frame)).map_err(drew)?;
        enum Wake {
            Event(Option<LiveEvent>),
            Input(Option<io::Result<Input>>),
            Tick,
            Signal,
        }
        let wake = tokio::select! {
            event = events.recv(), if events_open => Wake::Event(event),
            input = keys.next() => Wake::Input(input),
            () = signals.next() => Wake::Signal,
            () = tokio::time::sleep(TICK_INTERVAL) => Wake::Tick,
        };
        match wake {
            Wake::Signal => return Ok(()),
            Wake::Tick => {}
            Wake::Event(Some(event)) => app.apply_event(event),
            Wake::Event(None) => events_open = false,
            Wake::Input(None) => return Ok(()),
            Wake::Input(Some(input)) => match input.map_err(terminal_error)? {
                Input::Key(key) if key.kind == KeyEventKind::Press => match app.handle_key(key) {
                    KeyOutcome::Quit => return Ok(()),
                    KeyOutcome::Continue => {}
                    KeyOutcome::Action(action) => {
                        let _ = actions.send(action);
                    }
                },
                _ => {}
            },
        }
    }
}

fn terminal_error(e: io::Error) -> Error {
    Error::new(Kind::Internal, "terminal", format!("the terminal: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use api::calcifer::{Gpu, Kind as RunKind, MachineStatus, Rental};
    use ratatui::backend::TestBackend;

    fn sample_machine(name: &str, kind: MachineKind, state: MachineState) -> Machine {
        Machine {
            name: name.into(),
            placeholder: None,
            kind,
            state,
            hub: "https://tensorhub.com".into(),
            rental_id: (kind == MachineKind::Rental).then(|| format!("rent-{name}")),
            alias: None,
            address: None,
            addresses: vec![],
            tier: None,
            fingerprint: None,
            reason: None,
            broken: None,
            rental: (kind == MachineKind::Rental).then(|| Rental {
                sku: "rtx4090".into(),
                display_name: None,
                accelerator: "RTX 4090".into(),
                gpus: 1,
                usd_micros_per_hour: 750_000,
                spend_usd_micros: Some(1_250_000),
                spend_basis: Some("estimate".into()),
                rented_at_ms: util::now_ms() - 600_000,
                ended_at_ms: None,
                disk_gb: 100,
                failure: None,
                placement_note: None,
                unreachable_since_ms: None,
                base_worker_image_digest: None,
                ssh: None,
                ssh_key: false,
                provider: None,
                datacenter: None,
                nfs_drive: false,
            }),
            ssh: None,
            status: Some(MachineStatus {
                node: api::calcifer::NodeStatus {
                    version: "0.29.0".into(),
                    platform: "linux/x86_64".into(),
                    phase: api::calcifer::NodePhase::Ready,
                    ..Default::default()
                },
                idle_deadline_ms: (kind == MachineKind::Rental)
                    .then(|| util::now_ms() + 600_000),
                gpus: vec![Gpu {
                    index: 0,
                    name: "RTX 4090".into(),
                    memory_bytes: 24 << 30,
                    ..Default::default()
                }],
                ..Default::default()
            }),
            unreachable: None,
            unreachable_since_ms: None,
            boot: None,
            attempt: None,
            running: 1,
            queued: 0,
            jobs: vec![],
            unverified: false,
            reach: None,
            peers: vec![],
            pairing_open_until_ms: None,
            needs_pairing: false,
            ending: None,
            end_failed: None,
            end_unconfirmed: None,
            rc: None,
            held: None,
            unheld: None,
            disk_full: None,
            operations: vec![],
        }
    }

    fn sample_run(number: u64, status: Status, execution_ms: Option<u64>) -> Run {
        let base_ms = util::now_ms() - 10_000;
        serde_json::from_value(serde_json::json!({
            "id": format!("run-{number}"),
            "number": number,
            "name": format!("PRJ-{number}"),
            "kind": RunKind::Call,
            "target": "sdxl/generate",
            "hub": "https://tensorhub.com",
            "machine": "ryuk",
            "project": "demo",
            "project_id": "proj-1",
            "status": status,
            "created_at_ms": base_ms + number as i64 * 1000,
            "started_at_ms": if status != Status::Queued { Some(base_ms + number as i64 * 1000) } else { None },
            "settled_at_ms": if matches!(status, Status::Completed | Status::Failed | Status::Canceled) {
                Some(base_ms + 5_000 + number as i64 * 1000)
            } else {
                None
            },
            "execution_ms": execution_ms,
            "queue_position": if status == Status::Queued { Some(1) } else { None },
        }))
        .unwrap()
    }

    fn buffer_text(terminal: &Terminal<TestBackend>) -> String {
        terminal
            .backend()
            .buffer()
            .content
            .iter()
            .map(|c| c.symbol())
            .collect()
    }

    #[test]
    fn renders_machines_throttles_idle_countdown_and_completion_times() {
        let local = sample_machine("local", MachineKind::Local, MachineState::Ready);
        let ryuk = sample_machine("ryuk", MachineKind::Rental, MachineState::Ready);
        let runs = vec![
            sample_run(1, Status::Completed, Some(4_200)),
            sample_run(2, Status::Queued, None),
            sample_run(3, Status::InProgress, None),
        ];
        let mut app = App::new(vec![local, ryuk], runs, run_list::Query::default(), 30, None);
        app.apply_event(LiveEvent::MachineGpus {
            name: "ryuk".into(),
            reading: GpuUse {
                at_unix_ms: util::now_ms(),
                gpus: vec![GpuReading {
                    index: 0,
                    busy_percent: 92,
                    memory_used_bytes: 18 << 30,
                    memory_total_bytes: 24 << 30,
                    power_w: Some(440),
                    power_limit_w: Some(450),
                    temperature_c: Some(87),
                    sm_mhz: Some(2100),
                    sm_mhz_max: Some(2520),
                    throttles: vec!["hw_thermal".into()],
                }],
            },
        });

        // Verify ordering: InProgress (PRJ-3) first, Queued (PRJ-2) second, Completed (PRJ-1) third.
        assert_eq!(app.runs[0].number, 3);
        assert_eq!(app.runs[1].number, 2);
        assert_eq!(app.runs[2].number, 1);

        let mut terminal = Terminal::new(TestBackend::new(130, 32)).unwrap();
        terminal.draw(|frame| app.draw(frame)).unwrap();
        let text = buffer_text(&terminal);

        assert!(text.contains("cozy top"), "header missing: {text}");
        assert!(text.contains("1 rental"), "rental count missing: {text}");
        assert!(text.contains("$0.75/hr"), "burn rate missing: {text}");
        assert!(text.contains("local"), "local machine missing: {text}");
        assert!(text.contains("ryuk"), "rental machine missing: {text}");
        assert!(text.contains("92%"), "GPU util missing: {text}");
        assert!(text.contains("87°C"), "GPU temp missing: {text}");
        assert!(text.contains("THROT"), "throttle badge missing: {text}");
        assert!(text.contains("in "), "idle countdown missing: {text}");
        assert!(text.contains("PRJ-3"), "running run missing: {text}");
        assert!(text.contains("PRJ-2"), "queued run missing: {text}");
        assert!(text.contains("PRJ-1"), "completed run missing: {text}");
        assert!(text.contains("took 4.2s"), "completion time missing: {text}");
    }

    #[test]
    fn navigation_modals_and_local_end_refusal() {
        let local = sample_machine("local", MachineKind::Local, MachineState::Ready);
        let ryuk = sample_machine("ryuk", MachineKind::Rental, MachineState::Ready);
        let runs = vec![
            sample_run(1, Status::Completed, Some(2_500)),
            sample_run(2, Status::InProgress, None),
        ];
        let mut app = App::new(vec![local, ryuk], runs, run_list::Query::default(), 30, None);
        let key = |code: KeyCode| KeyEvent::new(code, KeyModifiers::NONE);

        // Initially Machines pane is focused and index 0 (`local`) is selected.
        assert_eq!(app.focus, Pane::Machines);
        assert_eq!(app.selected_machine().unwrap().name, "local");

        // Pressing 'e' on local refuses via toast without opening a modal.
        assert!(matches!(app.handle_key(key(KeyCode::Char('e'))), KeyOutcome::Continue));
        assert!(app.modal.is_none());
        assert!(app.toast.as_ref().is_some_and(|t| t.is_error && t.message.contains("local")));

        // Move down to `ryuk` with 'j' and open end modal with 'e'.
        app.handle_key(key(KeyCode::Char('j')));
        assert_eq!(app.selected_machine().unwrap().name, "ryuk");
        app.handle_key(key(KeyCode::Char('e')));
        assert!(matches!(app.modal, Some(Modal::EndMachine { ref called, .. }) if called == "ryuk"));

        // Render modal on TestBackend and verify text.
        let mut terminal = Terminal::new(TestBackend::new(100, 28)).unwrap();
        terminal.draw(|frame| app.draw(frame)).unwrap();
        let text = buffer_text(&terminal);
        assert!(text.contains("End machine ryuk ($0.75/hr)?"));
        assert!(text.contains("Temporary pod files will be lost."));

        // Esc cancels modal.
        app.handle_key(key(KeyCode::Esc));
        assert!(app.modal.is_none());

        // Re-open and confirm with Enter emits PendingAction::EndMachine.
        app.handle_key(key(KeyCode::Char('e')));
        assert!(matches!(
            app.handle_key(key(KeyCode::Enter)),
            KeyOutcome::Action(PendingAction::EndMachine { ref id, .. }) if id == "rent-ryuk"
        ));

        // Tab switches to Runs pane; top row is active PRJ-2.
        app.handle_key(key(KeyCode::Tab));
        assert_eq!(app.focus, Pane::Runs);
        assert_eq!(app.selected_run().unwrap().number, 2);

        // 'c' opens cancel modal; 'y' confirms PendingAction::CancelRun.
        app.handle_key(key(KeyCode::Char('c')));
        assert!(matches!(app.modal, Some(Modal::CancelRun { ref handle, .. }) if handle == "PRJ-2"));
        assert!(matches!(
            app.handle_key(key(KeyCode::Char('y'))),
            KeyOutcome::Action(PendingAction::CancelRun { ref handle, .. }) if handle == "PRJ-2"
        ));

        // Move down to settled PRJ-1: 'c' refuses via toast.
        app.handle_key(key(KeyCode::Down));
        assert_eq!(app.selected_run().unwrap().number, 1);
        app.handle_key(key(KeyCode::Char('c')));
        assert!(app.modal.is_none());
        assert!(app.toast.as_ref().is_some_and(|t| t.is_error && t.message.contains("already")));
    }

    #[tokio::test]
    async fn drive_exits_cleanly_on_q_and_ctrl_c() {
        for exit_key in [
            KeyEvent::new(KeyCode::Char('q'), KeyModifiers::NONE),
            KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
        ] {
            let mut terminal = Terminal::new(TestBackend::new(100, 24)).unwrap();
            let mut app = App::new(vec![], vec![], run_list::Query::default(), 30, None);
            let (_tx, mut rx) = mpsc::channel(4);
            let (action_tx, _action_rx) = mpsc::unbounded_channel();
            let mut keys = futures_util::stream::iter([Ok(Input::Key(exit_key))]);
            let mut signals = Signals::new().unwrap();
            drive(&mut terminal, &mut app, &mut rx, &mut keys, &mut signals, &action_tx)
                .await
                .unwrap();
        }
    }

    #[tokio::test]
    async fn non_tty_without_json_returns_usage_error() {
        let dir = tempfile::tempdir().unwrap();
        let mut term = output::Term::detect();
        term.stdout = false;
        term.stderr = false;
        let ctx = Context::new(
            false,
            false,
            false,
            api::config::Loaded {
                config: Default::default(),
                home: platform::paths::Home::under(dir.path()),
                user_home: dir.path().into(),
                warnings: vec![],
            },
            term,
        );
        let err = exec(&ctx, Args { project: false, limit: 30 }).await.unwrap_err();
        assert_eq!(err.kind, Kind::Usage);
        assert_eq!(err.code, "not_a_tty");
        assert_eq!(err.exit_code(), 2);
    }
}
