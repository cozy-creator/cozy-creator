//! Versions and takes not looked at yet (cl-928, cl-1105): each one that lands, until Focus shows it. Kept in the project's own journal,
//! so a locked project leaves no trace of it elsewhere.
use std::{collections::{BTreeMap, BTreeSet},sync::Arc};
use axum::{extract::{Path,State},http::StatusCode};
use api::error::{Error,Kind};
use rusqlite::params;
use super::{Folder,Project,graph::name_key,written::Boxed};
use crate::api::{Api,Refusal};

pub(super) type Unseen=BTreeMap<String,BTreeSet<u32>>;

pub(super) fn id_of(held:&Boxed)->String {
    key_of(&held.id,&held.name)
}
pub(super) fn key_of(id:&str,name:&str)->String {
    if id.is_empty() {format!("name:{}",name_key(name))} else {id.to_owned()}
}
fn unavailable()->Error {Error::new(Kind::Unavailable,"project_unseen","Cozy couldn't read or save which versions you haven't looked at yet.")}

pub(super) fn read(folder:&Folder,project:&str)->Result<Unseen,Error> {
    folder.journal_read(|conn| {
        let mut statement=conn.prepare("SELECT box,number FROM project_unseen WHERE project=?1")?;
        let mut unseen=Unseen::new();
        for row in statement.query_map([project],|row|Ok((row.get::<_,String>(0)?,row.get::<_,u32>(1)?)))? {
            let (held,number)=row?;unseen.entry(held).or_default().insert(number);
        }
        Ok(unseen)
    }).map_err(|_|unavailable())
}

pub(super) fn refresh(project:&Project)->Result<(),Error> {
    let mut unseen=project.unseen.lock().expect("unseen lock");
    *unseen=read(&project.folder,&project.id)?;
    Ok(())
}

/// Version `number` of `name` landed: unseen until it's looked at, approved or not. Kept as its landing is, with no admission of its
/// own: a nested try of the project refuses while a lock is queued, and the mark was lost (cl-1025).
pub(super) fn landed(project:&Project,name:&str,number:u32) {
    let held=project.folder.reading_boxes(|written|written.get(name).map(id_of));
    let Ok(Some(held))=held else {return};
    match keep(project,&held,number,false) {
        Ok(true)=>crate::events::project_settled(&project.folder.dir),
        Ok(false)=>{},
        Err(_)=>tracing::warn!("project unseen versions could not be retained"),
    }
}

fn keep(project:&Project,held:&str,number:u32,seen:bool)->Result<bool,Error> {
    let mut unseen=project.unseen.lock().expect("unseen lock");
    let present=unseen.get(held).is_some_and(|numbers|numbers.contains(&number));
    if present!=seen {return Ok(false);}
    // Commit before changing the RAM projection, so a refused write is retryable.
    // Unseen marks are reconstructible UI state, so skip synchronous fsync on the request path.
    project.folder.journal_write_ephemeral(|tx| {
        if seen {tx.execute("DELETE FROM project_unseen WHERE project=?1 AND box=?2 AND number=?3",params![project.id,held,number])?;}
        else {tx.execute("INSERT OR IGNORE INTO project_unseen(project,box,number) VALUES(?1,?2,?3)",params![project.id,held,number])?;}
        Ok(())
    }).map_err(|_|unavailable())?;
    if seen {
        if let Some(numbers)=unseen.get_mut(held) {numbers.remove(&number);if numbers.is_empty() {unseen.remove(held);}}
    } else {unseen.entry(held.to_owned()).or_default().insert(number);}
    Ok(true)
}

pub(super) async fn seen(State(api):State<Arc<Api>>,Path((id,name,number)):Path<(String,String,String)>)->Result<StatusCode,Refusal> {
    let _view=api.projects.store(&api,&id).await.map_err(Refusal)?;
    let project=api.projects.get(&api,&id)?;
    project.require_view().map_err(Refusal)?;
    let number:u32=number.parse().map_err(|_|Refusal(Error::new(Kind::Validation,"version_unknown","That isn't a valid version number.")))?;
    let held=project.folder.reading_boxes(|written|written.get(&name).map(id_of)).map_err(Refusal)?;
    let held=held.ok_or_else(||Refusal(Error::new(Kind::NotFound,"asset_unknown","There's no box by that name in this project.")))?;
    if keep(&project,&held,number,true).map_err(Refusal)? {crate::events::project_settled(&project.folder.dir);}
    Ok(StatusCode::NO_CONTENT)
}
