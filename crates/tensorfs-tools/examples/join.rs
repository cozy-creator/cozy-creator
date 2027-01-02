//! On the check branch only: join <store> <local/base> <local/source> <component> <local/new>: the base with that component of the source. Prints the record for refs/<local/new>.
use tensorfs::store::StoreWriter;
use tensorfs_tools::import::base::{Base, on_base};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut writer = StoreWriter::open_exclusive(&args[1]).unwrap();
    writer.complete_reconciliation(&Default::default(), &Default::default()).unwrap();
    let store = writer.store();
    let id = |name: &str| {
        let at = store.get_ref(name).unwrap().expect("no model of that name").checkpoints.last().unwrap().clone();
        store.at_checkpoint(&at).or_else(|_| store.checkpoint(&at)).unwrap().id().clone()
    };
    let made = on_base(store, &id(&args[2]), &id(&args[3]), &[args[4].clone()], &Base::default()).unwrap();
    println!("{}", serde_json::json!({"checkpoints": [made.header], "format": "cozytensors.model/1", "name": args[5], "releases": []}));
}
