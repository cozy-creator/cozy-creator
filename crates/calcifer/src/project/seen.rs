//! Whether a project is where the index has it. One that can't be seen, as its drive is away or refuses to be read, isn't taken for one
//! that's gone, and nothing kept for it goes.
use std::{io::ErrorKind, path::Path, time::UNIX_EPOCH};

use platform::durable::FileId;

use super::vault;

/// Where a project was last seen: its folder and those above it on the same drive, by what they are and not by their names.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Seen(Vec<Folder>);

/// A folder by its numbers, and by when it was made, in nanoseconds: the next drive in the same place can have the same numbers. 0 where the
/// drive doesn't say when.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Folder(FileId, u64);

impl Folder {
    fn at(path: &Path) -> Option<Self> {
        let made = path.metadata().and_then(|meta| meta.created()).ok().and_then(|made| made.duration_since(UNIX_EPOCH).ok());
        Some(Self(FileId::at(path).ok()?, made.map_or(0, |made| made.as_nanos() as u64)))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Look {
    There,
    /// It was deleted or moved: what it lay in on its drive is there, and it isn't in it.
    Gone,
    /// It can't be seen, and may be back.
    Away,
}

impl Seen {
    /// As it is now: nothing if it isn't there.
    pub(crate) fn of(root: &Path) -> Self {
        let mut on = root.ancestors().map_while(Folder::at).peekable();
        let drive = on.peek().map(|own| own.0.dev);
        let seen = Self(on.take_while(|folder| Some(folder.0.dev) == drive).collect());
        // Its drive may have gone meanwhile.
        if vault::keeps_index(root) { seen } else { Self::default() }
    }

    pub(crate) fn spelled(&self) -> String {
        let drive = self.0.first().map(|own| own.0.dev);
        drive.into_iter().chain(self.0.iter().flat_map(|Folder(id, made)| [id.ino, *made])).map(|n| format!("{n:x}")).collect::<Vec<_>>().join(" ")
    }

    pub(crate) fn parse(spelled: &str) -> Self {
        let mut numbers = spelled.split(' ').map_while(|n| u64::from_str_radix(n, 16).ok());
        let Some(dev) = numbers.next() else { return Self::default() };
        Self(std::iter::from_fn(|| Some(Folder(FileId { dev, ino: numbers.next()? }, numbers.next()?))).collect())
    }

    /// Whether its `n`th folder says which drive it's on. A drive's top folder has the same numbers on the next one, so it doesn't unless it
    /// says when it was made: FAT's never does.
    fn proves(&self, n: usize) -> bool { n + 1 < self.0.len() || self.0[n].1 != 0 }

    /// Whether `root` is the very folder that was seen, wherever it is now, its drive mounted somewhere else too: never a copy of it.
    pub(crate) fn is_at(&self, root: &Path) -> bool {
        let (Some(Folder(was, made)), Some(Folder(is, now))) = (self.0.first(), Folder::at(root)) else { return false };
        was.ino == is.ino && *made == now && (now != 0 || was.dev == is.dev)
    }

    /// Whether the project last seen so is at `root`.
    pub(crate) fn look(&self, root: &Path) -> Look {
        if vault::keeps_index(root) { return Look::There; }
        let mut missing = None;
        for (n, (path, was)) in root.ancestors().zip(&self.0).enumerate() {
            let same = || Folder::at(path).is_some_and(|now| now == *was);
            match path.symlink_metadata() {
                Err(why) if why.kind() == ErrorKind::NotFound => missing = Some(path),
                Err(_) => break,
                // Looked at before and after: a drive may come or go in between.
                Ok(_) if self.proves(n) && same() && missing.map_or_else(|| vault::holds_none(root), |path| path.try_exists().is_ok_and(|there| !there)) && same() => return Look::Gone,
                Ok(_) => break,
            }
        }
        Look::Away
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn only_the_folder_it_lay_in_says_that_a_project_is_gone() {
        let tmp = tempfile::tempdir().unwrap();
        let (films, aside) = (tmp.path().join("films"), tmp.path().join("aside"));
        let root = films.join("film");
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join(super::super::db::DB), "").unwrap();
        let seen = Seen::of(&root);
        assert_eq!(Seen::parse(&seen.spelled()), seen);
        assert_eq!((Seen::parse(""), Seen::of(&films.join("none"))), Default::default());
        assert_eq!(seen.look(&root), Look::There);

        // The folder it lay in is another one, as where a drive isn't mounted; or none of them can be told.
        fs::rename(&films, &aside).unwrap();
        fs::create_dir(&films).unwrap();
        assert_eq!(seen.look(&root), Look::Away);
        fs::remove_dir(&films).unwrap();
        assert_eq!(Seen::default().look(&root), Look::Away);
        // It lay on a drive of its own, up to `films`, which isn't there without it.
        let drive = Seen(seen.0[..2].to_vec());
        assert_eq!(drive.look(&root), Look::Away);
        assert_eq!(seen.look(&root), Look::Gone, "deleted with the folder above it");
        // Another drive is there, with the same numbers.
        let other = Seen(seen.0.iter().map(|Folder(id, made)| Folder(*id, made + 1)).collect());
        assert_eq!(other.look(&root), Look::Away);
        let untold = Seen(vec![Folder(seen.0[0].0, 0); 2]);
        assert!(untold.proves(0) && !untold.proves(1) && drive.proves(1) == (drive.0[1].1 != 0));
        fs::rename(&aside, &films).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = |mode| fs::set_permissions(&films, fs::Permissions::from_mode(mode)).unwrap();
            mode(0o000);
            // Root reads it all the same.
            if fs::read_dir(&films).is_err() { assert_eq!(seen.look(&root), Look::Away); }
            mode(0o700);
        }

        assert_eq!(seen.look(&root), Look::There);
        fs::remove_file(root.join(super::super::db::DB)).unwrap();
        assert_eq!((seen.look(&root), drive.look(&root)), (Look::Gone, Look::Gone));
        fs::rename(&root, films.join("film_2")).unwrap();
        assert_eq!((seen.look(&root), drive.look(&root)), (Look::Gone, Look::Gone));

        // Moved, it's the same one, also where its drive has another number now. A copy isn't.
        let (moved, copy) = (films.join("film_2"), films.join("copy"));
        fs::create_dir(&copy).unwrap();
        assert!(seen.is_at(&moved) && !seen.is_at(&copy) && !seen.is_at(&root) && !Seen::default().is_at(&moved));
        let Folder(id, made) = seen.0[0];
        let elsewhere = |made| Seen(vec![Folder(FileId { dev: id.dev + 1, ..id }, made)]);
        assert_eq!((elsewhere(made).is_at(&moved), elsewhere(made + 1).is_at(&moved)), (made != 0, false));
    }
}
