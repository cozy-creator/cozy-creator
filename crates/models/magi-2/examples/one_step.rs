//! One denoising step on given inputs, for comparison with the original implementation.
//!
//! `one_step <config.json> <weights: folder of the original | file.cozytensors> <inputs.safetensors>
//! <out.safetensors> --quant <bf16|nvfp4|…> [--rest <format of all but the experts>] --sidecar <kernels.so> [--work <file.cozytensors>]
//! [--vram-gib N] [--host-gib N] [--fps 12.5] [--delete-source] [--states DIR]`
//!
//! `--states` writes the state after each layer there, and the chosen experts.
//! `--delete-source` deletes the original's files while converting, for a disk that can't hold both.
//!
//! Inputs: `video_latent [C,T,H,W]`, `audio_latent [L,C]`, `prompt_embeds`, `t` (0..1), and
//! `null_prompt_embeds` for the models with guidance. Outputs each branch's velocity on its own.

use std::path::{Path, PathBuf};

use magi_2::{
    Magi2Config, Magi2ConvertOptions, Magi2DistTopology, Magi2GpuBackend, Magi2QuantFormat,
    Magi2StepInput, NonCommercialAttestation, RealMagi2GpuBackend, RealMagi2GpuConfig,
    SafetensorsFileReader, convert_magi2_checkpoint, quant_format_to_target,
};
use strassen_model::adapters::encode_f32_safetensors;

type Any<T> = Result<T, Box<dyn std::error::Error>>;

fn read(r: &SafetensorsFileReader, name: &str) -> Any<(Vec<f32>, Vec<usize>)> {
    let info = r.tensor_info(name).ok_or_else(|| format!("inputs have no {name}"))?;
    let shape = info.shape.iter().map(|&d| d as usize).collect();
    Ok((r.read_f32(name)?, shape))
}

fn main() -> Any<()> {
    let mut pos = Vec::new();
    let (mut quant, mut sidecar, mut work, mut vram, mut host, mut fps) =
        ("bf16".to_owned(), None, None, None, None, 12.5);
    let mut rest = None;
    let mut delete_source = false;
    let mut states = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{a} needs a value"));
        match a.as_str() {
            "--quant" => quant = value()?,
            "--rest" => rest = Some(value()?),
            "--sidecar" => sidecar = Some(PathBuf::from(value()?)),
            "--work" => work = Some(PathBuf::from(value()?)),
            "--vram-gib" => vram = Some((value()?.parse::<f64>()? * (1u64 << 30) as f64) as u64),
            "--host-gib" => host = Some((value()?.parse::<f64>()? * (1u64 << 30) as f64) as u64),
            "--states" => states = Some(PathBuf::from(value()?)),
            "--delete-source" => delete_source = true,
            "--fps" => fps = value()?.parse()?,
            _ => pos.push(a),
        }
    }
    let [config, weights, inputs, out] = &pos[..] else {
        return Err("one_step <config.json> <weights> <inputs> <out> [options]".into());
    };
    let cfg = Magi2Config::from_upstream_json(&serde_json::from_slice(&std::fs::read(config)?)?)?;
    let attestation = Some(NonCommercialAttestation::byo_non_commercial("comparison"));
    let checkpoint = if Path::new(weights).is_dir() {
        let to = work.ok_or("a folder of weights needs --work <file.cozytensors>")?;
        if !to.exists() {
            let mut o =
                Magi2ConvertOptions::new(cfg.clone(), quant_format_to_target(Magi2QuantFormat::parse(&quant)?));
            if let Some(rest) = &rest {
                o.rest_target = quant_format_to_target(Magi2QuantFormat::parse(rest)?);
            }
            o.attestation = attestation.clone();
            o.delete_source_shards = delete_source;
            let report = convert_magi2_checkpoint(weights, &to, o)?;
            println!("converted: {} bytes", report.output_bytes);
        }
        to
    } else {
        PathBuf::from(weights)
    };

    let r = SafetensorsFileReader::open(inputs)?;
    let (video, vs) = read(&r, "video_latent")?;
    let (audio, aus) = read(&r, "audio_latent")?;
    let (prompt, ps) = read(&r, "prompt_embeds")?;
    let (t, _) = read(&r, "t")?;
    let null = if cfg.eval.use_cfg { Some(read(&r, "null_prompt_embeds")?) } else { None };
    let audio_t = if r.tensor_info("audio_t").is_some() { read(&r, "audio_t")?.0[0] } else { t[0] };
    let video_shape = [vs[0], vs[1], vs[2], vs[3]];

    let seq = video_shape[1..].iter().product::<usize>() + aus[0] + ps[0];
    let topology = Magi2DistTopology::plan(1, &cfg, seq)?;
    let mut backend = RealMagi2GpuBackend::new(RealMagi2GpuConfig {
        sidecar_path: sidecar,
        host_pinned_budget_bytes: host,
        attestation,
        states_dir: states,
        ..Default::default()
    });
    backend.load_model(cfg.variant, &cfg, &checkpoint, &topology, vram)?;

    let mut result = Vec::new();
    // The step returns the merged velocity `u + s * (c - u)`: 1 gives the prompt's, 0 the other.
    let branches: &[(&str, f32)] =
        if null.is_some() { &[("cond", 1.0), ("uncond", 0.0)] } else { &[("cond", 1.0)] };
    for &(name, s) in branches {
        let o = backend.denoise_step(&Magi2StepInput {
            step_idx: 0,
            total_steps: 1,
            variant: cfg.variant,
            video_latent: &video,
            video_shape,
            audio_latent: &audio,
            audio_shape: [aus[0], cfg.audio_in_channels],
            video_t: t[0],
            audio_t,
            fps,
            prompt_embeds: &prompt,
            prompt_seq_len: ps[0],
            null_prompt_embeds: null.as_ref().map(|n| n.0.as_slice()),
            null_prompt_seq_len: null.as_ref().map_or(0, |n| n.1[0]),
            use_cfg: null.is_some(),
            video_cfg: s,
            audio_cfg: s,
            cfg_rescale: 0.0,
            magcache_skip_allowed: false,
            cached_moe_delta: None,
            topology: &topology,
            vram_cap_bytes: vram,
        })?;
        println!("{name}: {:.0} ms, peak {:.0} MiB", o.step_ms, o.peak_vram_mib);
        result.push((format!("{name}_video"), o.video_velocity, vs.clone()));
        result.push((format!("{name}_audio"), o.audio_velocity, aus.clone()));
    }
    let tensors: Vec<(&str, &[usize], &[f32])> =
        result.iter().map(|(n, v, s)| (n.as_str(), s.as_slice(), v.as_slice())).collect();
    std::fs::write(out, encode_f32_safetensors(&Default::default(), &tensors, usize::MAX)?)?;
    Ok(())
}
