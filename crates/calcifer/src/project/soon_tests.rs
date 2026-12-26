//! What waits for no disk (`Folder::soon`), as the disk has it once the power went first.
use super::{
    chat_fit_tests::{Chat, SMALL},
    chat_tests::deep,
    folder::Coming,
    migrate_tests::build_test_api,
};

/// The tidying up after an answer that landed is done again at the next start, which asks nothing twice and lands nothing twice.
#[test]
fn a_power_loss_takes_only_the_tidying_up_after_an_answer() {
    // Its run may still name the version whose file was on its way, or none.
    for coming in [true, false] {
        tidied_up_again(coming);
    }
}

fn tidied_up_again(coming: bool) {
    deep(async move {
        let chat = Chat::new(SMALL, 8_192).await;
        super::bind_calcifer(chat.root.path()).unwrap();
        chat.sends("chat", "HOLD Hello.", None, 1).await;
        chat.till("its run", |chat| chat.project.folder.walk_now().unwrap().pending.values().any(|pending| pending.run > 0)).await;
        let folder = &chat.project.folder;
        let (walk, take) = (folder.walk_now().unwrap(), chat.row("chat").await.takes.pop().unwrap().id);
        let (ask, run) = (walk.walk.asks[0].clone(), walk.pending.values().next().unwrap().run);
        let (_, words) = folder.asked(&ask).unwrap().snapshot();
        *chat.model.holds.lock().unwrap() = false;
        chat.till("its answer", |chat| chat.newest("chat") == 1 && chat.idle()).await;
        folder
            .act(|| {
                folder.keep_snapshot(&ask.digest, &words)?;
                folder.update_walk(|walk| {
                    walk.walk.asks.push(ask.clone());
                    walk.walk.runs.insert(run, coming.then(|| Coming { name: "chat".into(), id: take.clone(), number: 1, take: false }));
                })
            })
            .unwrap();

        let id = chat.project.id.clone();
        let (root, model) = chat.down().await;
        let api = build_test_api(root.path());
        drop(api.projects.store(&api, &id).await.unwrap());
        let project = api.projects.open(&api, &root.path().join("project")).unwrap();
        let chat = Chat::open(root, api, project, model).await;
        chat.till("the tidying up", |chat| chat.idle() && chat.project.folder.walk_now().unwrap().walk.runs.is_empty()).await;
        let row = chat.row("chat").await;
        assert_eq!((row.prefixes.iter().map(|version| &version.id).collect::<Vec<_>>(), row.takes.len(), chat.model.heard().len()), (vec![&take], 0, 1));
        assert!(chat.project.folder.asked(&ask).is_err(), "the question's copy is still there");
        chat.down().await;
    });
}
