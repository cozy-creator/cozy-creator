
#[test]
fn audit_streamed_floor() {
    const G: u64 = 1 << 30;
    for primary in [true, false] {
        let floor = gang_non_evictable_floor_bytes(12 * G, 20 * G, 2, primary);
        println!("Peak 12 GiB, stored weights 20 GiB, primary={primary}, floor MiB={}", floor >> 20);
        assert_eq!(floor, 512 << 20);
    }
}

#[test]
fn audit_h3_image_width_metadata() {
    let caps = crate::ulysses_runtime::parallel_capabilities_for_probe(true, true);
    let found = crate::ulysses_runtime::lookup_parallel_capability_in(
        &caps, "minimax-h3-image", "generate",
    ).unwrap();
    println!("H3 Image probe reports {:?}", found.supported_degrees);
    assert!(found.supported_degrees.contains(&7));
}
