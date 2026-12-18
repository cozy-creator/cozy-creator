// Appended only inside an isolated export of the reviewed revision.
#[test]
fn audit_two_places_after_three_overtakes() {
    let mut q = Queue::default();
    let warm = BTreeMap::new();
    for id in 2..=4 {
        let order = q.order_multi_gpu(
            vec![make_job(1, "render"), make_interactive_job(id, "vlm")],
            2, &[0], &warm, model_of,
        );
        assert_eq!(order[0].id, id.to_string());
        q.started(&order[0]);
    }
    assert_eq!(q.fairness.interactive_consecutive, 3);
    let next = q.order_multi_gpu(
        vec![make_job(1, "render"), make_interactive_job(5, "vlm"), make_interactive_job(6, "vlm")],
        2, &[0, 1], &warm, model_of,
    );
    let ids: Vec<_> = next.iter().map(|job| job.id.as_str()).collect();
    println!("Previous overtakes = 3. Next queue order = {ids:?}");
    assert_eq!(ids, vec!["5", "6", "1"]);
}
