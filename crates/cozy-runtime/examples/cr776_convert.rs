//! cr-776: what `cozy model quantize <model> --lane <lane> --package _/qwen3` makes, on a machine without a Cozy that's signed in.
//! convert <store folder> <sha256 of the source's header> <lane> <local name>: prints the new header's and tree's digests, and names it `local/<name>` there.
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use cozy_runtime::quantize::{QuantizeRequest, execute};
use tensorfs::format::Model;
use tensorfs::store::StoreWriter;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [store, source, lane, name] = &args[..] else { panic!("convert <store> <header sha256> <lane> <local name>") };
    let recipes = api::builtins::find("qwen3").unwrap().interface_value();
    let req = QuantizeRequest { lane: lane.clone(), package: "_/qwen3".into(), release: api::RELEASE.into(), recipe: String::new() };
    let at = Some(Path::new(store.as_str()));
    let stop = Arc::new(AtomicBool::new(false));
    let made = execute("cr776", &req, Some(&recipes), &format!("sha256:{source}"), at, at, None, 0, stop, &mut std::io::sink()).unwrap();
    let writer = StoreWriter::open_exclusive(store).unwrap();
    let store = writer.store();
    let digest = made.tree_id.trim_start_matches("sha256:").to_owned();
    let length = std::fs::metadata(store.root().join("blobs").join(&digest[..2]).join(&digest[2..4]).join(&digest)).unwrap().len();
    let tree = tensorfs::format::ObjectRef { sha256: digest, length };
    let model = format!("local/{name}");
    store.update_ref(&model, |_| {
        let mut held = Model::new(&model);
        held.add_checkpoint(tree.clone());
        Some(held)
    }).unwrap();
    println!("{}", serde_json::json!({"recipe": made.recipe_name, "header": made.header_id, "tree": made.tree_id, "encoded": made.encoded_keys, "reused": made.reused_keys, "written": made.new_bytes_written, "worst": made.worst_relative_frobenius}));
}
