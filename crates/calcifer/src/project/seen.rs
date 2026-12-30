//! Whether a project is where the index has it. One that can't be seen, as its drive is away or refuses to be read, isn't taken for one
//! that's gone, and nothing kept for it goes.
use std::{io::ErrorKind, path::Path};

use platform::durable::FileId;

use super::vault;

/// Where a project was last seen: its folder and those above it on the same drive, by what they are and not by their names.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Seen(Vec<FileId>);

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Look {
    There,
    /// It was deleted or moved: what it lay in on its drive is there, and it isn't in it.
    Gone,
    /// It can't be seen, and may be back.
    Away,
}

impl Seen {
    /// As it is now.
    pub(crate) fn of(root: &Path) -> Self {
        let mut on = root.ancestors().map_while(|path| FileId::at(path).ok()).peekable();
        let drive = on.peek().map(|own| own.dev);
        Self(on.take_while(|folder| Some(folder.dev) == drive).collect())
    }

    pub(crate) fn spelled(&self) -> String {
        let drive = self.0.first().map(|own| own.dev);
        drive.into_iter().chain(self.0.iter().map(|folder| folder.ino)).map(|n| format!("{n:x}")).collect::<Vec<_>>().join(" ")
    }

    pub(crate) fn parse(spelled: &str) -> Self {
        let mut numbers = spelled.split(' ').map_while(|n| u64::from_str_radix(n, 16).ok());
        let Some(dev) = numbers.next() else { return Self::default() };
        Self(numbers.map(|ino| FileId { dev, ino }).collect())
    }

    /// Whether the project last seen so is at `root`.
    pub(crate) fn look(&self, root: &Path) -> Look {
        if vault::keeps_index(root) { return Look::There; }
        let mut missing = None;
        for (path, was) in root.ancestors().zip(&self.0) {
            let same = || FileId::at(path).is_ok_and(|now| now == *was);
            match path.symlink_metadata() {
                Err(why) if why.kind() == ErrorKind::NotFound => missing = Some(path),
                Err(_) => break,
                // Looked at before and after: a drive may come or go in between.
                Ok(_) if same() && missing.map_or_else(|| vault::holds_none(root), |path| path.try_exists().is_ok_and(|there| !there)) && same() => return Look::Gone,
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
    }
}
