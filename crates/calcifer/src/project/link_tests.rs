//! cl-1761: a file that comes from a link has its row in the queue, and can be stopped there.
use std::{
    io::{BufRead as _, BufReader, Read as _, Write as _},
    net::{TcpListener, TcpStream},
    sync::{LazyLock, Mutex, mpsc},
};

use api::calcifer::OperationKind;
use axum::{Json, body::Bytes, extract::{Path, State}};
use serde_json::json;

use super::migrate_tests::build_test_api;

type Asked = (String, TcpStream);

/// The one local origin of these tests, as a process declares its local origins once. What's asked under `folder` comes to whoever has the
/// receiver: its path, and where to answer it.
pub(super) fn served(folder: &str) -> (String, mpsc::Receiver<Asked>) {
    static FOLDERS: Mutex<Vec<(String, mpsc::Sender<Asked>)>> = Mutex::new(vec![]);
    static ORIGIN: LazyLock<String> = LazyLock::new(|| {
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let origin = format!("http://{}", server.local_addr().unwrap());
        tensorfs::fetch::declare_local([&origin]).unwrap();
        std::thread::spawn(move || {
            for socket in server.incoming().flatten() {
                let head: Vec<String> = BufReader::new(&socket).lines().map_while(Result::ok).take_while(|line| !line.is_empty()).collect();
                let Some(path) = head.first().and_then(|line| line.split(' ').nth(1)) else { continue };
                if let Some((_, taker)) = FOLDERS.lock().unwrap().iter().find(|(folder, _)| path.starts_with(folder.as_str())) {
                    let _ = taker.send((path.to_owned(), socket));
                }
            }
        });
        origin
    });
    let (taker, asked) = mpsc::channel();
    FOLDERS.lock().unwrap().push((folder.to_owned(), taker));
    (format!("{}{folder}", *ORIGIN), asked)
}

/// Serves `file` at the link returned, once for each sender: half of it, and the rest when told to. After those it only says that it has
/// 1 GB.
fn half_a_file<const N: usize>(file: Vec<u8>) -> (String, [mpsc::Sender<()>; N]) {
    let (harbour, asked) = served("/harbour/");
    let mut tell = vec![];
    let told: Vec<_> = (0..N).map(|_| { let (rest, told) = mpsc::channel(); tell.push(rest); told }).collect();
    std::thread::spawn(move || {
        let answers = |length: usize| {
            let (_, mut socket) = asked.recv().unwrap();
            write!(socket, "HTTP/1.1 200 OK\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n").unwrap();
            socket
        };
        for told in told {
            let mut socket = answers(file.len());
            let half = file.len() / 2;
            socket.write_all(&file[..half]).unwrap();
            // A stopped one hangs up instead.
            if told.recv().is_ok() { let _ = socket.write_all(&file[half..]); }
            let _ = socket.read(&mut [0]);
        }
        let _ = answers(1 << 30).read(&mut [0]);
    });
    (format!("{harbour}lantern.png?key=secret"), tell.try_into().unwrap())
}

/// What a link's file is, is told by how it begins: a PNG's header, 96 by 64, and nothing to draw.
pub(super) fn picture() -> Vec<u8> {
    let mut bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x60\x00\x00\x00\x40\x08\x02\x00\x00\x00".to_vec();
    bytes.resize(8192, 7);
    bytes
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_from_a_link_has_a_row_and_can_be_stopped() {
    let temp = tempfile::tempdir().unwrap();
    let api = build_test_api(temp.path());
    let dir = temp.path().join("harbour");
    std::fs::create_dir(&dir).unwrap();
    let project = api.projects.open(&api, &super::made_new(&api, &dir, "harbour", false).unwrap()).unwrap();
    let whole = picture().len() as u64;
    let (link, [first, second]) = half_a_file(picture());
    let ask = Bytes::from(json!({"source": link}).to_string());
    for (stopped, rest) in [(true, first), (false, second)] {
        let importing = tokio::spawn(super::import(State(api.clone()), Path(project.id.clone()), Ok(ask.clone())));
        let mut told = api.calcifer.machines_changed();
        let row = loop {
            let rows = api.calcifer.operations_with("local", &[project.id.clone()]);
            if let Some(row) = rows.into_iter().find(|row| row.bytes_done > 0) { break row; }
            told.changed().await.unwrap();
        };
        assert_eq!((row.kind, row.display_label.as_str(), row.bytes_total, row.stops), (OperationKind::Import, "lantern.png", whole, true));
        // Another project's view hears of a file, and not which.
        let theirs = api.calcifer.operations_with("local", &[]);
        assert!(!serde_json::to_string(&theirs).unwrap().contains("lantern") && !theirs[0].stops, "{theirs:?}");
        match stopped {
            true => assert_eq!(crate::doing::stop(State(api.clone()), Path(row.id.clone())).await.unwrap(), axum::http::StatusCode::NO_CONTENT),
            false => rest.send(()).unwrap(),
        }
        let done = importing.await.unwrap();
        assert!(api.calcifer.operations_with("local", &[project.id.clone()]).is_empty());
        let left = || std::fs::read_dir(dir.join(super::folder::FILES)).unwrap().flatten().map(|entry| entry.file_name().into_string().unwrap()).collect::<Vec<_>>();
        match stopped {
            true => {
                let why = done.err().unwrap().0;
                assert_eq!(why.code, "import_stopped");
                assert!(!why.message.contains("secret"), "{}", why.message);
                assert!(left().is_empty(), "{:?}", left());
                assert!(project.folder.written().unwrap().boxes.is_empty());
            }
            false => {
                let Json(made) = done.unwrap();
                assert_eq!((made.name.as_str(), left().len()), ("lantern", 1));
            }
        }
        // One that's over is no error.
        assert!(crate::doing::stop(State(api.clone()), Path(row.id)).await.is_ok());
    }
    // One that's too large is refused by the length it says: none of it comes.
    let why = super::import(State(api.clone()), Path(project.id.clone()), Ok(ask)).await.err().unwrap().0;
    assert!(why.code == "import_failed" && why.message.contains("larger than") && !why.message.contains("secret"), "{}", why.message);
}
