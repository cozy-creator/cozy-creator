//! The render receipt is the existing keyed project response, scoped to
//! exactly the jobs accepted or joined. GET never calls the render planner.
use super::*;
use api::calcifer::project::{Board, render_action_key};

fn key(action: &str) -> Result<String, Refusal> {
    render_action_key(action).ok_or_else(|| {
        Refusal(Error::new(
            Kind::Usage,
            "render_action_invalid",
            "Use a short alphanumeric render action ID with dots, dashes or underscores.",
        ))
    })
}

pub(super) async fn submit(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    crate::api::IdempotencyKey(given): crate::api::IdempotencyKey,
    body: Result<Bytes, BytesRejection>,
) -> Result<(StatusCode, Json<Asked>), Refusal> {
    let action = given.strip_prefix("render:").unwrap_or_default();
    if key(action)? != given {
        return Err(Refusal(Error::new(
            Kind::Validation,
            "render_action_key",
            "The render action must match its Idempotency-Key.",
        )));
    }
    let request: Runs = parse(&body?)?;
    if request.names.is_empty() || !request.takes.is_empty() {
        return Err(Refusal(Error::new(
            Kind::Validation,
            "render_action_targets",
            "Name nodes and let the action assign take IDs.",
        )));
    }
    Ok((
        StatusCode::ACCEPTED,
        Json(render_scoped(&api, &id, request, true).await?),
    ))
}

pub(super) async fn read(
    State(api): State<Arc<Api>>,
    Path((id, action)): Path<(String, String)>,
) -> Result<Json<Asked>, Refusal> {
    let project = api.projects.get(&api, &id)?;
    let _read = vault::admit_root(&project.root).await.map_err(Refusal)?;
    project.require_view().map_err(Refusal)?;
    let held = project
        .folder
        .keyed(&key(&action)?)
        .map_err(Refusal)?
        .ok_or_else(|| {
            Refusal(Error::new(
                Kind::NotFound,
                "render_action_not_found",
                "No receipt for that action in this project.",
            ))
        })?;
    let unavailable = || {
        Refusal(Error::new(Kind::Unavailable, "render_receipt_unavailable",
        "The action was recorded but its receipt is unavailable. Check the project's runs before trying again.").next("cozy run ls"))
    };
    let (status, _, bytes) = held.answer.ok_or_else(unavailable)?;
    if status != StatusCode::ACCEPTED.as_u16() {
        return Err(unavailable());
    }
    let mut answer: Asked = serde_json::from_slice(&bytes).map_err(|_| unavailable())?;
    if answer.id != project.id {
        return Err(unavailable());
    }
    project
        .folder
        .resolve_action_jobs(&mut answer.board.jobs)
        .map_err(Refusal)?;
    answer.path = project.folder.dir.clone();
    Ok(Json(answer))
}

/// Adopt one matching group in full. Never replace a requested pickup
/// with an unrelated running job or drop a requested copy.
pub(super) fn bind(
    ask: &mut Ask,
    board: &Board,
    active: &[Ask],
    lines: &mut Vec<Said>,
) -> Result<Vec<String>, Error> {
    let current: Vec<_> = board
        .jobs
        .iter()
        .filter(|job| {
            matches!(job.state, JobState::Waiting | JobState::Running)
                && ask
                    .takes
                    .iter()
                    .any(|take| name_key(&take.asset) == name_key(&job.asset))
        })
        .collect();
    if current.is_empty() {
        return Ok(ask.takes.iter().map(|t| t.key.clone()).collect());
    }
    let matches = active.iter().find(|held| {
        held.digest == ask.digest
            && held.order.is_none()
            && ask.order.is_none()
            && held.takes.len() == ask.takes.len()
            && current.len() == ask.takes.len()
            && held.takes.iter().zip(&ask.takes).all(|(a, b)| {
                a.asset == b.asset
                    && a.approve == b.approve
                    && a.pickup == b.pickup
                    && a.target == b.target
                    && current.iter().any(|j| j.id == a.key)
            })
    });
    let Some(held) = matches else {
        return Err(Error::new(Kind::Conflict, "render_action_busy",
            "Some requested nodes are rendering under a different request. Inspect that work before submitting more.").next("cozy run ls"));
    };
    for take in &held.takes {
        lines.push(Said {
            level: NoteLevel::Info,
            names: vec![take.asset.clone()],
            message: format!("{} is rendering: joined", take.asset),
        });
    }
    ask.takes.clear();
    Ok(held.takes.iter().map(|t| t.key.clone()).collect())
}

pub(super) fn scope(board: &mut Board, ids: Option<&[String]>) {
    if let Some(ids) = ids {
        board.jobs.retain(|job| ids.contains(&job.id));
        board.ahead.clear();
        board.errors.clear();
        board.said.clear();
        board.ended = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shots(count: usize) -> Ask {
        Ask {
            digest: "same".into(),
            takes: (0..count)
                .map(|i| Take {
                    key: format!("key{i}"),
                    asset: "shot".into(),
                    target: Target::default(),
                    approve: false,
                    pickup: None,
                })
                .collect(),
            ..Ask::default()
        }
    }

    #[test]
    fn action_join_requires_the_same_snapshot_and_copy_count() {
        let mut board = Board::default();
        let current = shots(2);
        for take in &current.takes {
            board.jobs.push(Job {
                id: take.key.clone(),
                asset: take.asset.clone(),
                ..Default::default()
            });
        }
        let active = std::slice::from_ref(&current);
        for mut other in [
            shots(1),
            shots(3),
            Ask {
                digest: "changed".into(),
                ..shots(2)
            },
        ] {
            let count = other.takes.len();
            assert_eq!(
                bind(&mut other, &board, active, &mut vec![])
                    .unwrap_err()
                    .code,
                "render_action_busy"
            );
            assert_eq!(other.takes.len(), count);
        }
        let mut same = shots(2);
        assert_eq!(
            bind(&mut same, &board, active, &mut vec![]).unwrap(),
            ["key0", "key1"]
        );
        assert!(same.takes.is_empty());
    }

    #[test]
    fn receipt_never_exposes_unrelated_jobs_or_speculative_work() {
        let mut board = Board::default();
        board.jobs.push(Job {
            id: "first".into(),
            ..Default::default()
        });
        board.jobs.push(Job {
            id: "unrelated".into(),
            ..Default::default()
        });
        board.ended = Some(Default::default());
        scope(&mut board, Some(&["first".into()]));
        assert_eq!(board.jobs.len(), 1);
        assert_eq!(board.jobs[0].id, "first");
        assert!(board.ended.is_none());
    }
}
