//! Where the encrypted files lie behind a view that shows them readable. Its path doesn't say it, so whoever mounts it does.
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

type Views = BTreeMap<PathBuf, Arc<PathBuf>>;

static VIEWS: Mutex<Views> = Mutex::new(Views::new());

fn views() -> MutexGuard<'static, Views> {
    VIEWS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What is behind a view, known in this process as long as this is there.
pub struct Behind {
    view: PathBuf,
    files: Arc<PathBuf>,
}

fn key(dir: &Path) -> PathBuf {
    super::canonical(dir).unwrap_or_else(|_| dir.to_owned())
}

impl Behind {
    /// `view` is mounted, and shows what lies encrypted in the folder `files`.
    pub fn new(view: &Path, files: &Path) -> Self {
        let view = key(view);
        let files = Arc::new(files.to_owned());
        views().insert(view.clone(), files.clone());
        Self { view, files }
    }
}

impl Drop for Behind {
    fn drop(&mut self) {
        let mut views = views();
        // Another view may have its path by now, as a drive letter.
        let own = |files: &Arc<PathBuf>| Arc::ptr_eq(files, &self.files);
        if views.get(&self.view).is_some_and(own) {
            views.remove(&self.view);
        }
    }
}

/// The folder with the encrypted files of the view that `dir` is in, if one is known.
#[cfg(feature = "sqlite")]
pub(super) fn behind(dir: &Path) -> Option<PathBuf> {
    let dir = key(dir);
    let views = views();
    let mut dirs = dir.ancestors();
    dirs.find_map(|dir| views.get(dir))
        .map(|files| files.to_path_buf())
}
