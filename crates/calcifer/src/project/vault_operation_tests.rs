//! These checks run on cloud runners; they never inspect a user's project or credentials.
use super::*;

fn ask(secret: &str) -> VaultAsk {
    VaultAsk { action: "encrypt".into(), passphrase: Some(secret.into()), recovery_secret: None,
        idle_timeout_s: Some(900), max_duration_s: None }
}

#[test]
fn retry_binding_excludes_credentials_but_binds_project_and_options() {
    assert_eq!(binding("/project", &ask("one")), binding("/project", &ask("another")));
    assert_ne!(binding("/project", &ask("one")), binding("/different", &ask("one")));
    let mut other = ask("one");
    other.idle_timeout_s = Some(0);
    assert_ne!(binding("/project", &ask("one")), binding("/project", &other));
}

#[test]
fn revoked_result_cannot_reveal_recovery_or_old_view() {
    let (events, _) = watch::channel(VaultEvent::Accepted { action: "encrypt".into() });
    let token = Arc::new(AtomicBool::new(true));
    let operation = Operation { named: "/project".into(), action: "encrypt".into(), root: Mutex::new(None), binding: String::new(), events,
        finished: Mutex::new(None), readable: Mutex::new(Some(token.clone())), available: AtomicBool::new(true), locked: AtomicBool::new(false) };
    let mut event = VaultEvent::Completed { changed: VaultChanged {
        vault: api::calcifer::project::VaultStatus { encrypted: true, state: "unlocked".into(), path: "/project".into(),
            view: Some("/readable".into()), expires_at_ms: None, idle_timeout_s: 900, next: vec![], holding: String::new(), kept: vec![] },
        recovery_secret: Some("synthetic recovery".into()), ended: vec![], skipped_files: vec![], unsaved: vec![], deferred: vec![], owed: None, index: None, stale_copies: vec![],
    }};
    token.store(false, Ordering::Release);
    let mut locked = event.clone();
    sanitize(&mut locked, &operation);
    assert!(matches!(locked, VaultEvent::Failed { error } if error.code == "project_locked"));

    // A reader that already cloned a reply must also honor acknowledgment/expiry,
    // even while the project remains unlocked and its mount token stays valid.
    token.store(true, Ordering::Release);
    operation.events.send_replace(event.clone());
    retire(&operation);
    sanitize(&mut event, &operation);
    assert!(matches!(event, VaultEvent::Failed { error } if error.code == "vault_operation_result_expired"));
    assert!(matches!(&*operation.events.borrow(), VaultEvent::Failed { error } if error.code == "vault_operation_result_expired"));
}

#[test]
fn a_busy_transition_keeps_its_error_code_without_private_details() {
    let (events, _) = watch::channel(VaultEvent::Accepted { action: "decrypt".into() });
    let operation = Operation { named: "/project".into(), action: "decrypt".into(), root: Mutex::new(None), binding: String::new(), events,
        finished: Mutex::new(None), readable: Mutex::new(None), available: AtomicBool::new(true), locked: AtomicBool::new(true) };
    let mut error = Error::new(Kind::Conflict, "project_busy", "private-file.mp4 is held open");
    error.remedy = Some("close private-file.mp4".into());
    error.metadata = Some(serde_json::json!({"file":"private-file.mp4"}));
    let mut event = VaultEvent::Failed { error };
    sanitize(&mut event, &operation);
    assert!(!serde_json::to_string(&event).unwrap().contains("private-file.mp4"));
    assert!(matches!(event, VaultEvent::Failed { error } if error.kind == Kind::Conflict && error.code == "project_busy"));
}

#[test]
fn revoke_does_not_poison_queued_unlock_error() {
    let root = PathBuf::from(format!("/tmp/vault-op-revoke-test-{}", std::process::id()));
    let queued_unlock_id = format!("p3_queued_unlock_{}", std::process::id());
    let done_unlock_id = format!("p3_done_unlock_{}", std::process::id());
    let queued_decrypt_id = format!("p3_queued_decrypt_{}", std::process::id());

    let make_op = |action: &str, initial: VaultEvent| {
        let (events, _) = watch::channel(initial);
        Arc::new(Operation {
            named: root.to_string_lossy().into_owned(),
            action: action.into(),
            root: Mutex::new(Some(root.clone())),
            binding: String::new(),
            events,
            finished: Mutex::new(None),
            readable: Mutex::new(None),
            available: AtomicBool::new(true),
            locked: AtomicBool::new(false),
        })
    };

    let queued_unlock = make_op("unlock", VaultEvent::Accepted { action: "unlock".into() });
    let done_unlock = make_op("unlock", VaultEvent::Completed {
        changed: VaultChanged {
            vault: api::calcifer::project::VaultStatus {
                encrypted: true, state: "unlocked".into(), path: root.clone(),
                view: Some("/readable".into()), expires_at_ms: None, idle_timeout_s: 900,
                next: vec![], holding: String::new(), kept: vec![],
            },
            recovery_secret: None, ended: vec![], skipped_files: vec![], unsaved: vec![],
            deferred: vec![], owed: None, index: None, stale_copies: vec![],
        },
    });
    let queued_decrypt = make_op("decrypt", VaultEvent::Accepted { action: "decrypt".into() });

    {
        let mut ops = OPERATIONS.lock().unwrap();
        ops.insert(queued_unlock_id.clone(), queued_unlock.clone());
        ops.insert(done_unlock_id.clone(), done_unlock.clone());
        ops.insert(queued_decrypt_id.clone(), queued_decrypt.clone());
    }

    revoke(&root);

    // Cleanup global registry before asserting so panics don't leak entries.
    {
        let mut ops = OPERATIONS.lock().unwrap();
        ops.remove(&queued_unlock_id);
        ops.remove(&done_unlock_id);
        ops.remove(&queued_decrypt_id);
    }

    // Queued non-terminal unlock must NOT be marked locked or retired, so its real credential error survives sanitize().
    assert!(!queued_unlock.locked.load(Ordering::Acquire), "queued unlock must not have locked=true after revoke");
    assert!(queued_unlock.available.load(Ordering::Acquire), "queued unlock must stay available after revoke");
    let mut unlock_err = VaultEvent::Failed {
        error: Error::new(Kind::Credential, "vault_unlock_failed", "wrong passphrase").next("try again"),
    };
    sanitize(&mut unlock_err, &queued_unlock);
    match unlock_err {
        VaultEvent::Failed { error } => {
            assert_eq!(error.kind, Kind::Credential);
            assert_eq!(error.code, "vault_unlock_failed");
            assert_eq!(error.message, "wrong passphrase");
            assert_eq!(error.next, vec!["try again".to_owned()]);
        }
        _ => panic!("expected Failed event after sanitize"),
    }

    // Completed unlock result must still be retired when the vault locks.
    assert!(!done_unlock.available.load(Ordering::Acquire), "completed unlock must be retired on revoke");
    assert!(matches!(
        &*done_unlock.events.borrow(),
        VaultEvent::Failed { error } if error.code == "vault_operation_result_expired"
    ));

    // Queued non-terminal non-unlock operations (e.g. decrypt) still get locked=true for error redaction.
    assert!(queued_decrypt.locked.load(Ordering::Acquire), "queued decrypt must still be marked locked on revoke");
}
