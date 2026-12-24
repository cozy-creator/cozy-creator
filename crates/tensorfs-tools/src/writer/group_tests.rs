use super::*;

fn open(path: &Path) -> (crate::store::StoreWriter, Store) {
    let mut hold = crate::store::StoreWriter::open_exclusive(path).unwrap();
    hold.complete_reconciliation(&Default::default(), &Default::default())
        .unwrap();
    let store = hold.store().clone();
    (hold, store)
}

fn put(w: &mut Writer, component: &str, key: &str, n: u8) {
    let bytes = [n; 4];
    w.get(component)
        .put(
            key,
            &Dtype::U8,
            &[4],
            Data::Plain(Source::Read(&mut &bytes[..])),
        )
        .unwrap();
}

fn grouped_source(store: &Store) -> Checkpoint {
    // The base was packed by a different producer. Its group metadata is
    // authoritative even if two keys would look like the same numbered block.
    let tensors = ["blocks.0.x", "blocks.0.y", "blocks.1.z"]
        .into_iter()
        .enumerate()
        .map(|(i, name)| Tensor {
            key: name.into(),
            dtype: Dtype::U8,
            shape: vec![4],
            body: Body::Data(format::Location {
                chunk: i as u64,
                offset: 0,
                length: 4,
            }),
        })
        .collect();
    let chunks = (1..=3u8)
        .map(|n| store.put_bytes(&[n; 4]).unwrap())
        .collect();
    let component = Component {
        name: "net".into(),
        tensors,
        ..Default::default()
    };
    let mut header = Header::new(chunks, None, vec![component], Metadata::new()).unwrap();
    for (key, group) in [("blocks.0.x", 0), ("blocks.0.y", 9), ("blocks.1.z", 9)] {
        header.set_tensor_group_id("net", key, Some(group)).unwrap();
    }
    let id = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
    store.checkpoint(&id).unwrap()
}

fn chunk(ck: &Checkpoint, name: &str, key: &str) -> u64 {
    ck.tensor(name, key).unwrap().locations()[0].1.chunk
}

#[test]
fn derivation_packs_by_explicit_group_even_after_replacement_and_reorder() {
    let dir = tempfile::tempdir().unwrap();
    let (_hold, store) = open(dir.path());
    let source = grouped_source(&store);
    let mut writer = Writer::open(&store, Some(&source), None).unwrap();
    put(&mut writer, "net", "blocks.0.y", 7);
    writer
        .get("net")
        .set_order(&["blocks.1.z", "blocks.0.y", "blocks.0.x"]);
    let ck = store.checkpoint(&writer.commit().unwrap()).unwrap();
    assert_eq!(ck.header().tensor_group_id("net", "blocks.0.y"), Some(9));
    assert_eq!(ck.header().tensor_group_id("net", "blocks.0.x"), Some(0));
    assert_eq!(ck.header().tensor_group_id("net", "blocks.1.z"), Some(9));
    assert_eq!(
        chunk(&ck, "net", "blocks.0.y"),
        chunk(&ck, "net", "blocks.1.z")
    );
    assert_ne!(
        chunk(&ck, "net", "blocks.0.x"),
        chunk(&ck, "net", "blocks.0.y")
    );
    assert_eq!(ck.read("net", "blocks.0.y").unwrap(), [7; 4]);
    assert_eq!(ck.read("net", "blocks.1.z").unwrap(), [3; 4]);
    assert_eq!(source.read("net", "blocks.0.y").unwrap(), [2; 4]);
}

#[test]
fn renamed_copy_retains_group_through_journal_replay() {
    let dir = tempfile::tempdir().unwrap();
    let (_hold, store) = open(dir.path());
    let source = grouped_source(&store);
    {
        let mut writer = Writer::open(&store, None, Some("copy")).unwrap();
        writer
            .get("alias")
            .copy_as("renamed", &source, "net", "blocks.0.x")
            .unwrap();
    }
    let mut writer = Writer::open(&store, None, Some("copy")).unwrap();
    assert!(writer.has("alias", "renamed"));
    put(&mut writer, "alias", "untagged", 2);
    let ck = store.checkpoint(&writer.commit().unwrap()).unwrap();
    assert_eq!(ck.header().tensor_group_id("alias", "renamed"), Some(0));
    assert_eq!(ck.header().tensor_group_id("alias", "untagged"), None);
    assert_ne!(
        chunk(&ck, "alias", "renamed"),
        chunk(&ck, "alias", "untagged")
    );
    assert_eq!(ck.read("alias", "renamed").unwrap(), [1; 4]);
}

#[test]
fn explicit_groups_span_encoded_parts_and_are_scoped_to_the_component() {
    let dir = tempfile::tempdir().unwrap();
    let (_hold, store) = open(dir.path());
    {
        let mut writer = Writer::open(&store, None, Some("new")).unwrap();
        let mut group = writer.get("net").with_group_id(3u32);
        group
            .put(
                "audio_in",
                &Dtype::U8,
                &[4],
                Data::Plain(Source::Read(&mut &[8u8; 4][..])),
            )
            .unwrap();
        group
            .put(
                "vision",
                &Dtype::BF16,
                &[2, 2],
                Data::Encoded {
                    encoding: Encoding::fp8_rowwise(),
                    parts: vec![
                        PartData {
                            role: "weight".into(),
                            dtype: Dtype::F8_E4M3,
                            shape: vec![2, 2],
                            data: Source::Read(&mut &[0x38u8; 4][..]),
                        },
                        PartData {
                            role: "scale".into(),
                            dtype: Dtype::F32,
                            shape: vec![2],
                            data: Source::Read(&mut &[0u8, 0, 128, 63, 0, 0, 128, 63][..]),
                        },
                    ],
                },
            )
            .unwrap();
        writer
            .get("other")
            .with_group_id(3u32)
            .put(
                "audio_in",
                &Dtype::U8,
                &[4],
                Data::Plain(Source::Read(&mut &[5u8; 4][..])),
            )
            .unwrap();
    }
    let mut writer = Writer::open(&store, None, Some("new")).unwrap();
    put(&mut writer, "net", "audio_in", 9);
    put(&mut writer, "net", "untagged", 8);
    let ck = store.checkpoint(&writer.commit().unwrap()).unwrap();
    let packed = chunk(&ck, "net", "audio_in");
    assert_eq!(ck.header().tensor_group_id("net", "audio_in"), Some(3));
    assert_eq!(ck.header().tensor_group_id("net", "vision"), Some(3));
    assert_eq!(ck.header().tensor_group_id("net", "untagged"), None);
    assert_eq!(ck.header().tensor_group_id("other", "audio_in"), Some(3));
    assert_ne!(packed, chunk(&ck, "other", "audio_in"));
    assert_ne!(packed, chunk(&ck, "net", "untagged"));
    let t = ck.tensor("net", "vision").unwrap();
    assert!(t.locations().iter().all(|(_, loc)| loc.chunk == packed));
    assert_eq!(
        ck.read("net", "vision").unwrap(),
        [128, 63, 128, 63, 128, 63, 128, 63]
    );
    assert_eq!(ck.read("net", "audio_in").unwrap(), [9; 4]);
}

#[test]
fn override_takes_precedence_over_target_and_copied_source_groups() {
    let dir = tempfile::tempdir().unwrap();
    let (_hold, store) = open(dir.path());
    let source = grouped_source(&store);
    let mut writer = Writer::open(&store, Some(&source), None).unwrap();
    writer
        .get("net")
        .copy_as("blocks.0.x", &source, "net", "blocks.0.y")
        .unwrap();
    writer
        .get("net")
        .with_group_id(42u32)
        .copy_as("blocks.0.y", &source, "net", "blocks.0.x")
        .unwrap();
    let ck = store.checkpoint(&writer.commit().unwrap()).unwrap();
    assert_eq!(ck.header().tensor_group_id("net", "blocks.0.x"), Some(0));
    assert_eq!(ck.header().tensor_group_id("net", "blocks.0.y"), Some(42));
    assert_eq!(ck.read("net", "blocks.0.x").unwrap(), [2; 4]);
    assert_eq!(ck.read("net", "blocks.0.y").unwrap(), [1; 4]);
}

#[test]
fn writer_v2_packs_contiguous_256b_group_slabs_and_ggml_zeroed_tails() {
    let dir = tempfile::tempdir().unwrap();
    let (_hold, store) = open(dir.path());
    let mut writer = Writer::open(&store, None, None).unwrap();
    writer.set_format_version(format::HeaderVersion::V2);
    let mut cfg = Config::new();
    cfg.insert("hidden_size".into(), serde_json::json!(256));
    let mut comp = writer
        .component("lm", ClassRef::default(), cfg, None)
        .unwrap();
    comp.set_arch("cozy.qwen4.lm/1").unwrap();

    // Shared tensor at beginning of construction order (group 0, PinnedShared): 128 B
    let emb = vec![0x11u8; 128];
    comp.put(
        "token_embd.weight",
        &Dtype::BF16,
        &[64],
        Data::Plain(Source::Read(&mut &emb[..])),
    )
    .unwrap();

    // Block 0 GGML Q8_0 tensor with ne0 = 256 (not multiple of 512 -> 272-byte zeroed row tail!)
    // Shape [2, 256] => blocks shape [2, 8, 34] = 544 bytes payload + 272 bytes zero tail = 816 -> padded to 1024 B!
    let blocks = vec![0x22u8; 544];
    comp.put(
        "blk.0.attn_q.weight",
        &Dtype::BF16,
        &[2, 256],
        Data::Encoded {
            encoding: Encoding::ggml(crate::GgmlQuant::Q8_0),
            parts: vec![PartData {
                role: "blocks".into(),
                dtype: Dtype::U8,
                shape: vec![2, 8, 34],
                data: Source::Read(&mut &blocks[..]),
            }],
        },
    )
    .unwrap();

    // Shared tensor at END of construction order (also group 0, PinnedShared): MUST pack contiguously
    // with token_embd.weight in the SAME chunk at 256B intra-slab offset!
    let norm = vec![0x33u8; 128];
    comp.put(
        "output_norm.weight",
        &Dtype::BF16,
        &[64],
        Data::Plain(Source::Read(&mut &norm[..])),
    )
    .unwrap();

    // Stage-only lm_head (group_id >= 0x8000_0000)
    let head = vec![0x44u8; 128];
    comp.put(
        "output.weight",
        &Dtype::BF16,
        &[64],
        Data::Plain(Source::Read(&mut &head[..])),
    )
    .unwrap();

    let id = writer.commit().unwrap();
    let ck = store.checkpoint(&id).unwrap();
    let h = ck.header();
    assert!(h.is_v2());
    assert_eq!(h.format_tag(), format::HEADER_FORMAT_V2);
    assert_eq!(h.component_arch("lm"), Some("cozy.qwen4.lm/1"));

    // Group 0 (PinnedShared): token_embd @ (0, 0, 128) + output_norm @ (0, 256, 128) => aligned_bytes = 512
    let emb_loc = ck.tensor("lm", "token_embd.weight").unwrap().locations()[0].1;
    let norm_loc = ck.tensor("lm", "output_norm.weight").unwrap().locations()[0].1;
    assert_eq!(emb_loc.chunk, 0);
    assert_eq!(emb_loc.offset, 0);
    assert_eq!(norm_loc.chunk, 0);
    assert_eq!(norm_loc.offset, format::SLAB_ALIGN);

    // Group 1 (StreamedBlock { index: 0 }): GGML Q8_0 @ (1, 0, 544) with 272B zeroed tail inside chunk 1 (1024 B)
    let q_tensor = ck.tensor("lm", "blk.0.attn_q.weight").unwrap();
    let q_loc = q_tensor.locations()[0].1;
    assert_eq!(q_loc.chunk, 1);
    assert_eq!(q_loc.offset, 0);
    assert_eq!(q_loc.length, 544);
    let chunk1_bytes = store.read(&h.chunks[1]).unwrap();
    assert_eq!(chunk1_bytes.len(), 1024);
    let placement = crate::ExecLayout::ggml_placement(q_tensor).unwrap();
    cozytensors::validate_ggml_row_tail_zeroed(&placement, &chunk1_bytes).unwrap();

    // Group StageOnly (lm_head) lives in chunk 2
    let head_loc = ck.tensor("lm", "output.weight").unwrap().locations()[0].1;
    assert_eq!(head_loc.chunk, 2);
    assert_eq!(head_loc.offset, 0);

    let groups = h.component_groups("lm").unwrap();
    assert_eq!(
        groups.get(&0),
        Some(&format::GroupMeta {
            kind: format::GroupKind::PinnedShared,
            aligned_bytes: 512
        })
    );
    assert_eq!(
        groups.get(&1),
        Some(&format::GroupMeta {
            kind: format::GroupKind::StreamedBlock { index: 0 },
            aligned_bytes: 1024
        })
    );
    assert_eq!(
        groups.get(&layout::GROUP_STAGE_LM_HEAD),
        Some(&format::GroupMeta {
            kind: format::GroupKind::StageOnly,
            aligned_bytes: 256
        })
    );
    assert_eq!(ck.read("lm", "token_embd.weight").unwrap(), emb);
    assert_eq!(ck.read("lm", "output_norm.weight").unwrap(), norm);
    assert_eq!(ck.read("lm", "output.weight").unwrap(), head);
}
