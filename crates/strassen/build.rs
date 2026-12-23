use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn valid_commit(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("unknown") {
        return None;
    }
    Some(trimmed.to_owned())
}

fn emit_watch(path: &Path) {
    let watched = path
        .ancestors()
        .find(|candidate| !candidate.as_os_str().is_empty() && candidate.exists())
        .unwrap_or(path);
    if watched.exists() {
        println!("cargo:rerun-if-changed={}", watched.display());
    }
}

fn resolve_git_dirs(start: &Path) -> Option<(PathBuf, PathBuf)> {
    for dir in start.ancestors() {
        let dot_git = dir.join(".git");
        if dot_git.is_dir() {
            return Some((dot_git.clone(), dot_git));
        }
        if dot_git.is_file() {
            let raw = fs::read_to_string(&dot_git).ok()?;
            let gitdir_str = raw.lines().next()?.trim().strip_prefix("gitdir:")?.trim();
            if gitdir_str.is_empty() {
                return None;
            }
            let git_dir = {
                let p = PathBuf::from(gitdir_str);
                if p.is_absolute() { p } else { dir.join(p) }
            };
            let common_dir = fs::read_to_string(git_dir.join("commondir"))
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .map(|rel| {
                    let p = PathBuf::from(rel);
                    if p.is_absolute() { p } else { git_dir.join(p) }
                })
                .unwrap_or_else(|| git_dir.clone());
            return Some((git_dir, common_dir));
        }
    }
    None
}

fn read_packed_ref(packed_refs: &Path, ref_name: &str) -> Option<String> {
    let contents = fs::read_to_string(packed_refs).ok()?;
    for line in contents.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with('^') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let (Some(sha), Some(name)) = (parts.next(), parts.next()) else {
            continue;
        };
        if name == ref_name {
            return valid_commit(sha);
        }
    }
    None
}

fn read_git_head_and_watch(start: &Path) -> Option<String> {
    let (git_dir, common_dir) = resolve_git_dirs(start)?;
    let head_path = git_dir.join("HEAD");
    let packed_refs = common_dir.join("packed-refs");
    emit_watch(&head_path);
    emit_watch(&packed_refs);
    let head = fs::read_to_string(&head_path).ok()?;
    let head = head.trim();
    if let Some(ref_name) = head.strip_prefix("ref:") {
        let ref_name = ref_name.trim();
        if ref_name.is_empty() {
            return None;
        }
        let local_ref = git_dir.join(ref_name);
        let common_ref = common_dir.join(ref_name);
        if local_ref != common_ref && local_ref.exists() {
            emit_watch(&local_ref);
        }
        emit_watch(&common_ref);
        return fs::read_to_string(&local_ref)
            .ok()
            .and_then(|raw| valid_commit(&raw))
            .or_else(|| {
                (common_ref != local_ref)
                    .then(|| {
                        fs::read_to_string(&common_ref)
                            .ok()
                            .and_then(|raw| valid_commit(&raw))
                    })
                    .flatten()
            })
            .or_else(|| read_packed_ref(&packed_refs, ref_name));
    }
    valid_commit(head)
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let manifest_dir = PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"),
    );
    let git = |args: &[&str]| {
        let out = Command::new("git")
            .current_dir(&manifest_dir)
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .env_remove("GIT_COMMON_DIR")
            .env_remove("GIT_INDEX_FILE")
            .env("GIT_TERMINAL_PROMPT", "0")
            .args(["-c", "safe.directory=*"])
            .args(args)
            .output()
            .ok()?;
        out.status
            .success()
            .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
    };
    let git_head = git(&["rev-parse", "HEAD"]).and_then(|s| valid_commit(&s));
    let direct_git_head = if git_head.is_some() {
        let branch = git(&["symbolic-ref", "-q", "HEAD"]);
        for name in ["HEAD", "packed-refs"].into_iter().chain(branch.as_deref()) {
            if let Some(raw_path) = git(&["rev-parse", "--git-path", name]) {
                let path = PathBuf::from(raw_path);
                let resolved = if path.is_absolute() {
                    path
                } else {
                    manifest_dir.join(path)
                };
                emit_watch(&resolved);
            }
        }
        None
    } else {
        read_git_head_and_watch(&manifest_dir)
    };
    let commit_file = manifest_dir.join("../../COZY_COMMIT");
    let file_commit = if commit_file.is_file() {
        emit_watch(&commit_file);
        fs::read_to_string(&commit_file)
            .ok()
            .and_then(|raw| valid_commit(&raw))
    } else {
        None
    };
    println!("cargo:rerun-if-env-changed=COZY_GIT_SHA");
    println!("cargo:rerun-if-env-changed=COZY_COMMIT");
    println!("cargo:rerun-if-env-changed=GITHUB_SHA");
    let sha = std::env::var("COZY_GIT_SHA")
        .ok()
        .and_then(|s| valid_commit(&s))
        .or_else(|| {
            std::env::var("COZY_COMMIT")
                .ok()
                .and_then(|s| valid_commit(&s))
        })
        .or(git_head)
        .or(direct_git_head)
        .or(file_commit)
        .or_else(|| {
            std::env::var("GITHUB_SHA")
                .ok()
                .and_then(|s| valid_commit(&s))
        })
        .unwrap_or_else(|| "unknown".to_owned());
    println!("cargo:rustc-env=STRASSEN_GIT_SHA={sha}");
}
