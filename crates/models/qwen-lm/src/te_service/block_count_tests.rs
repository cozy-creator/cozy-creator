use super::*;
use serde_json::json;

fn metadata(name: &str, depth: usize, drafts: usize) -> serde_json::Value {
    json!({
        "general.architecture": name,
        (format!("{name}.block_count")): depth + drafts,
        (format!("{name}.embedding_length")): 64,
        (format!("{name}.attention.head_count")): 4,
        (format!("{name}.attention.head_count_kv")): 2,
        (format!("{name}.nextn_predict_layers")): drafts,
    })
}

fn embedding() -> GgufTensorMeta {
    GgufTensorMeta {
        name: "token_embd.weight".into(),
        dims_ggml: vec![64, 256],
        ggml_type: 0,
        offset: 0,
    }
}

#[test]
fn gguf_block_counts_exclude_nextn_in_chat_and_te() {
    for (name, depth, drafts, arch) in [
        ("qwen3", 36, 0, QwenArch::Qwen3),
        ("qwen35", 32, 1, QwenArch::Qwen35),
        ("qwen35moe", 40, 1, QwenArch::Qwen35Moe),
        ("qwen36", 32, 1, QwenArch::Qwen35),
        ("qwen36moe", 40, 1, QwenArch::Qwen35Moe),
        ("qwen4exp", 40, 1, QwenArch::Qwen4Exp),
    ] {
        let json = metadata(name, depth, drafts);
        let tensors = [embedding()];
        let kv = json_map_to_gguf_kv(json.as_object().unwrap());
        let chat = QwenLmConfig::from_gguf_kv(&kv, &tensors).unwrap();
        let te = qwen_config_from_gguf_kv(&kv, &tensors).unwrap();
        let (cozy_te, _) = parse_config_from_json_value(&json, &tensors).unwrap();
        for config in [&chat, &te, &cozy_te] {
            assert_eq!(config.num_hidden_layers, depth, "{name}");
            assert_eq!(config.arch, arch);
            assert_eq!(config.layer_attention.len(), depth);
            assert_eq!(config.layer_ffn.len(), depth);
        }
        assert_eq!(chat.mtp.is_some(), drafts > 0);
        assert!(te.mtp.is_none());
    }
}

#[test]
fn gguf_invalid_nextn_count_fails_before_layer_allocation() {
    for count in [json!(-1), json!(3), json!(4), json!("1")] {
        let mut json = metadata("qwen35", 3, 0);
        json["qwen35.nextn_predict_layers"] = count;
        let kv = json_map_to_gguf_kv(json.as_object().unwrap());
        assert!(QwenLmConfig::from_gguf_kv(&kv, &[embedding()]).is_err());
        assert!(qwen_config_from_gguf_kv(&kv, &[embedding()]).is_err());
    }
}

#[test]
fn standalone_draft_width_does_not_shorten_backbone() {
    let mut data = metadata("qwen35", 32, 0);
    let obj = data.as_object_mut().unwrap();
    obj.remove("qwen35.nextn_predict_layers");
    obj.insert("qwen35.mtp.draft_tokens".into(), json!(3));
    let kv = json_map_to_gguf_kv(obj);
    let chat = QwenLmConfig::from_gguf_kv(&kv, &[embedding()]).unwrap();
    assert_eq!(chat.num_hidden_layers, 32);
    assert_eq!(chat.mtp.unwrap().max_draft_tokens, 3);
}

#[test]
fn gguf_draft_only_projection_does_not_set_base_geometry() {
    let data = metadata("qwen35", 32, 1);
    let kv = json_map_to_gguf_kv(data.as_object().unwrap());
    let draft = GgufTensorMeta {
        name: "blk.32.attn_q_norm.weight".into(),
        dims_ggml: vec![128],
        ggml_type: 0,
        offset: 0,
    };
    let cfg = QwenLmConfig::from_gguf_kv(&kv, &[embedding(), draft]).unwrap();
    assert_eq!(cfg.head_dim, 16);
    assert_eq!(cfg.mtp.unwrap().max_draft_tokens, 3);
}
