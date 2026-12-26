//! Making an encrypted filesystem with the real securefs. Skipped where there's none.
#![cfg(target_os = "linux")]
use std::{fs, path::PathBuf};

use project_mount::{Error, Provider};

const SECRET: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFG";

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("cozy-{name}-{}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn provider(dir: &Dir) -> Option<Provider> {
    let found = Provider::discover(&dir.0.join("tools")).ok();
    if found.is_none() {
        eprintln!("Skipped: no securefs here.");
    }
    found
}

/// One that can't be made says why in securefs's words. What it began is gone, so the same place can be tried again, and what was there
/// before, beside it or in it, stays.
#[test]
fn a_filesystem_that_cant_be_made_leaves_the_place_as_it_was() {
    let dir = Dir::new("not-made");
    let Some(provider) = provider(&dir) else { return };
    // A folder may still have this path, and nothing in it any more.
    let mut place = dir.0.clone();
    while place.as_os_str().len() < 3900 {
        place.push("d".repeat(80));
    }
    fs::create_dir_all(&place).unwrap();
    fs::write(place.join("notes"), "mine").unwrap();
    let backing = place.join("b".repeat(4093 - place.as_os_str().len()));
    for existed in [false, true] {
        if existed {
            fs::create_dir(&backing).unwrap();
        }
        match provider.create(&backing, SECRET) {
            Err(Error::Provider { operation: "create", code: Some(code), said, .. }) => {
                assert!(code != 0 && !said.is_empty());
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(backing.exists(), existed);
    }
    assert_eq!(fs::read(place.join("notes")).unwrap(), b"mine");

    let backing = dir.0.join("made");
    fs::create_dir(&backing).unwrap();
    fs::write(backing.join("notes"), "mine").unwrap();
    assert!(matches!(provider.create(&backing, SECRET), Err(Error::Invalid(_))), "it isn't empty");
    assert_eq!(fs::read(backing.join("notes")).unwrap(), b"mine");
    fs::remove_file(backing.join("notes")).unwrap();
    provider.create(&backing, SECRET).unwrap();
    assert!(backing.join(".config.pb").is_file());
}
