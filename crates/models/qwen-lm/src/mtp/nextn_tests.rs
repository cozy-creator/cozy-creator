use super::*;
use crate::config::{QwenArch, QwenLmConfig};
use strassen::{QuantLane, SmArch, engine::Engine, weights::WeightLoader};

#[test]
fn qwen35_projection_alone_is_not_a_trained_draft_block() {
    let engine = Engine::cpu(SmArch::Sm89);
    let ctx = StepCtx::with_engine(engine.clone(), 1 << 20).unwrap();
    let cfg = QwenLmConfig::tiny_for_arch(QwenArch::Qwen35);
    let d = cfg.hidden_size;
    let model =
        QwenLmModel::load(cfg, &WeightLoader::synthetic_on(engine, QuantLane::Bf16, 4)).unwrap();
    let mut bank = GgmlWeightBank::new();
    bank.register_plain_tensor(
        "mtp.fc.weight",
        vec![d, 2 * d],
        ctx.alloc_persistent([d, 2 * d], DType::F32).unwrap(),
    )
    .unwrap();
    assert!(!matches!(
        MtpWeights::try_load_from_bank(&model, &bank),
        Ok(Some(_))
    ));
}
