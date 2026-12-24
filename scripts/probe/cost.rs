//! cl-1527: what the layer costs a plain project. A project's saves as Calcifer writes them (WAL, synchronous NORMAL, its own
//! passive checkpoints), without a flush and with one after each save, through SQLite as it is and through the layer, in turns.
use platform::durable::sealed;
use rusqlite::{Connection, OpenFlags};
use std::time::Instant;

#[test]
fn cost() {
    for (flush, saves) in [(false, 60_000), (true, 6_000)] {
        for size in [60, 600, 9_000] {
            let mut all = [vec![], vec![]];
            for turn in [0, 1, 1, 0, 0, 1, 1, 0] {
                let dir = tempfile::tempdir_in(std::env::var("COST_DIR").unwrap()).unwrap();
                let path = dir.path().join("a.db");
                drop(Connection::open(&path).unwrap());
                let db = match turn { 0 => Connection::open(&path).unwrap(), _ => sealed::open(&path, OpenFlags::default()).unwrap() };
                db.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA wal_autocheckpoint=0; CREATE TABLE saved(n INTEGER PRIMARY KEY, what TEXT)").unwrap();
                let log = std::fs::File::open(dir.path().join("a.db-wal")).unwrap();
                let (what, saves) = ("x".repeat(size), if size > 5_000 { saves / 4 } else { saves });
                let mut took = Vec::with_capacity(saves);
                let start = Instant::now();
                for n in 0..saves {
                    let begun = Instant::now();
                    db.execute("INSERT INTO saved(what) VALUES (?1)", [&what]).unwrap();
                    if flush { log.sync_data().unwrap(); }
                    took.push(begun.elapsed().as_secs_f64() * 1e6);
                    if n % 1000 == 999 { db.query_row("PRAGMA wal_checkpoint(PASSIVE)", [], |_| Ok(())).unwrap(); }
                }
                let per = saves as f64 / start.elapsed().as_secs_f64();
                took.sort_by(f64::total_cmp);
                all[turn].push(per);
                println!("{} {size} bytes, {}: {per:.0} saves/s, median {:.1} us, 99% {:.1}, longest {:.0}, log {} KiB", if flush { "flushed" } else { "not flushed" },
                    ["SQLite", "layer"][turn], took[saves / 2], took[saves * 99 / 100], took[saves - 1], std::fs::metadata(dir.path().join("a.db-wal")).unwrap().len() / 1024);
            }
            let mean = |v: &Vec<f64>| v.iter().sum::<f64>() / v.len() as f64;
            println!("= {} {size} bytes: SQLite {:.0} saves/s, layer {:.0}, {:+.1} %", if flush { "flushed" } else { "not flushed" }, mean(&all[0]), mean(&all[1]), (mean(&all[1]) / mean(&all[0]) - 1.0) * 100.0);
        }
    }
}
