
#[test]
fn audit_flux3_scratch() {
    let model = Flux3KleinModel::distilled();
    let cfg = Flux3KleinConfig::distilled();
    let img = (2048 / crate::config::FLUX3_PATCH_PX as usize).pow(2);
    let estimate = model.estimate_activation_bytes(1, img + 512);
    let actual_seq_estimate = model.estimate_activation_bytes(1, img + 1280);
    let lower_bound = 2 * (img + 1280) * (3 * cfg.dim + 2 * cfg.ff_inner_dim());
    println!("Klein estimated bytes at 512 = {estimate}, at 1280 = {actual_seq_estimate}, scratch bound = {lower_bound}");
    assert!(estimate < actual_seq_estimate && actual_seq_estimate < lower_bound as u64);
}
