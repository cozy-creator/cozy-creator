
#[test]
fn audit_slot_churn() {
    let mut table = crate::v1::engine::GraphSlotTable::new(2);
    for namespace in 0..2 {
        let graph = StepGraph::with_slot_namespace(true, namespace);
        assert_eq!(graph.resolve_slot_for_test(&mut table, 0, 0, 0).unwrap(), namespace as usize);
    }
    let graph = StepGraph::with_slot_namespace(true, 2);
    let outcome = graph.resolve_slot_for_test(&mut table, 0, 0, 0);
    println!("Third distinct key after both owners dropped = {outcome:?}");
    assert!(matches!(outcome, Err(Error::Schedule(ref msg)) if msg.contains("max_graph_slots")));
}
