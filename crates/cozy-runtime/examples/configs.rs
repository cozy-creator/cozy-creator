//! configs <store> <list>: the config each component gets from this build. Lines of the list: header, component, kind, its conditioning's component or "-".
use std::{io::BufRead, sync::Arc};
use minimax_h3::video_vae::{H3DecoderMode as Mode, H3ViTDecoderConfig as Vae};
use strassen_components::vae::{AutoencoderKlConfig, QwenImage21VaeConfig};
fn show<T: serde::Serialize, E: std::fmt::Display>(r: Result<T, E>) -> serde_json::Value {
    match r { Ok(v) => serde_json::to_value(v).unwrap(), Err(e) => format!("REFUSED {e}").into() }
}
fn main() {
    qwen_lm::arch::register_global_architectures();
    let args: Vec<String> = std::env::args().collect();
    let store = tensorfs::store::ReadOnlyStore::open(&args[1]).unwrap();
    for line in std::io::BufReader::new(std::fs::File::open(&args[2]).unwrap()).lines() {
        let line = line.unwrap(); let f: Vec<&str> = line.split('\t').collect();
        let ck = match store.checkpoint_by_digest_unvalidated(f[0]) { Ok(c) => Arc::new(c), Err(e) => { println!("{}", serde_json::json!({"line": line, "out": [["open", format!("REFUSED {e}")]]})); continue } };
        let c = ck.component(f[1]).unwrap(); let kind = f[2];
        let mut out: Vec<(&str, serde_json::Value)> = Vec::new();
        match kind {
            "flux_3_klein.dit" => out.push(("dit", show(flux_3_klein::config::Flux3KleinConfig::from_config(c)))),
            "qwen_image_2.dit" => out.push(("dit", show(qwen_image_2::QwenImage2Config::from_config(c)))),
            "minimax_h3.dit" | "p_h3_image.dit" => out.push(("dit", show(minimax_h3::MinimaxH3Config::from_config(c)))),
            "minimax_h3_image.dit" => out.push(("dit", show(minimax_h3::image_h3::MinimaxH3ImageConfig::from_config(c)))),
            "p_h3_image.text_connector" => out.push(("connector", show(minimax_h3::p_h3_image::TextConnectorConfig::from_config(c)))),
            "minimax_h3.video_vae" => for (n, m) in [("video", Mode::Video3d), ("p-h3-image", Mode::PH3Image3d), ("h3-image", Mode::Image2d)] { out.push((n, show(Vae::from_config(c, m)))) },
            "minimax_h3.audio_vae" => out.push(("audio", show(minimax_h3::audio_vae::H3AudioVaeConfig::from_config(c)))),
            "minimax_h3.latent_upscaler" => out.push(("upscaler", show(minimax_h3::upscale::LatentResizer3DConfig::from_config(c)))),
            "birefnet" => out.push(("birefnet", show(birefnet::BiRefNetConfig::from_config(c)))),
            "relayvsr.wan" => out.push(("wan", show(relayvsr::WanVsrConfig::from_config(c)))),
            "relayvsr.flash" => out.push(("flash", show(relayvsr::FlashVsrConfig::from_config(c)))),
            "seedvr2.dit" => out.push(("dit", show(seedvr2::SeedVr2DitConfig::from_config(c)))),
            "seedvr2.vae" => out.push(("vae", show(seedvr2::SeedVr2VaeConfig::from_config(c)))),
            "autoencoder_kl.vae" | "wan.vae" => { out.push(("klein's reader", show(AutoencoderKlConfig::from_config(c)))); out.push(("qwen-image's reader", show(QwenImage21VaeConfig::from_config(c)))) }
            _ => for headless in [false, true] {
                let slots = strassen::author::CheckpointWeightStore::new();
                let r = strassen_model::native_llm::mount_cozytensors_llm_into_store(&slots, "m", &ck, Some(f[1]), headless).map(|m| serde_json::json!({"arch": m.arch_id, "config": m.config_json, "facts": format!("{:?}", m.facts), "output_norm": m.has_output_norm, "bytes": m.approx_weight_bytes}));
                out.push((if headless { "as a text encoder" } else { "as a chat" }, show(r)));
            },
        }
        println!("{}", serde_json::json!({"line": line, "out": out}));
    }
}
