//! Canvas view preferences stay in the project's own database, under its read lease.
use std::sync::Arc;

use axum::{
    Json,
    body::Bytes,
    extract::{Path, State, rejection::BytesRejection},
};
use api::{calcifer::project::{ProjectView, ProjectViewPatch}, error::{Error, Kind}};
use rusqlite::{Connection, OptionalExtension};

use crate::{api::{Api, Refusal, parse}, store::{self, StoreError}};

const WRITE: &str = "INSERT INTO project_view(singleton,document) VALUES(1,?1) ON CONFLICT(singleton) DO UPDATE SET document=excluded.document";

/// A new project is first seen with the assistant's chat open.
pub(super) fn of_new(connection: &Connection, at: &std::path::Path) -> Result<(), Error> {
    let view = ProjectView { assistant_shut: Some(false), ..ProjectView::default() };
    let document = serde_json::to_string(&view).map_err(|error| Error::internal("project_view", error.to_string()))?;
    connection.execute(WRITE, [&document]).map(drop).map_err(|error| super::db::sql(at, error))
}

fn stored(connection: &Connection) -> store::Result<ProjectView> {
    let document: Option<String> = connection
        .query_row("SELECT document FROM project_view WHERE singleton=1", [], |row| row.get(0))
        .optional()?;
    match document {
        Some(document) => serde_json::from_str(&document).map_err(|error| StoreError::Corrupt(super::unparsed(&error))),
        None => Ok(ProjectView::default()),
    }
}

pub(super) async fn read(State(api): State<Arc<Api>>, Path(id): Path<String>) -> Result<Json<ProjectView>, Refusal> {
    let store = api.projects.store(&api, &id).await.map_err(Refusal)?;
    Ok(Json(shown(&api, &id, store.read(stored)?)))
}

/// A page shows its project so: with the chat open, the assistant's model is made ready (`guess`).
fn shown(api: &Arc<Api>, id: &str, view: ProjectView) -> ProjectView {
    if let Ok(project) = api.projects.get(api, id) {
        let open = view.assistant_shut == Some(false);
        project.chat_open.send_if_modified(|was| std::mem::replace(was, open) != open);
    }
    view
}

pub(super) async fn patch(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<ProjectView>, Refusal> {
    let patch: ProjectViewPatch = parse(&body?)?;
    if let Some(viewport) = patch.viewport
        && (!viewport.x.is_finite() || !viewport.y.is_finite() || !viewport.zoom.is_finite() || viewport.zoom <= 0.0)
    {
        return Err(Refusal(Error::new(Kind::Validation, "project_view", "The canvas position must be a real number, and the zoom must be above 0.")));
    }
    let store = api.projects.store(&api, &id).await.map_err(Refusal)?;
    let view = store.write_ephemeral(|transaction| {
        let mut view = stored(transaction)?;
        if let Some(viewport) = patch.viewport { view.viewport = Some(viewport); }
        if let Some(selection) = patch.selection { view.selection = selection; }
        if let Some(viewed) = patch.viewed { view.viewed = viewed; }
        if patch.assistant_shut.is_some() { view.assistant_shut = patch.assistant_shut; }
        if let Some(retaken) = patch.retaken { view.retaken = retaken; }
        let document = serde_json::to_string(&view).map_err(|error| StoreError::Corrupt(error.to_string()))?;
        transaction.execute(WRITE, [&document])?;
        Ok(view)
    })?;
    if patch.assistant_shut == Some(false) && let Ok(project) = api.projects.get(&api, &id) {
        super::assistant::wanted(&api, &project);
    }
    Ok(Json(shown(&api, &id, view)))
}
