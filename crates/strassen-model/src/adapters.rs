//! Bounded warm adapter state and PEFT low-rank checkpoint loading.
use std::collections::BTreeMap;
use strassen::adapter::{
    LoraAdapter, LoraFormat, LoraLayerDelta, LoraTensorRole, f16_bits_to_f32, parse_lora_key,
};
use strassen::diffusion::bf16_bits_to_f32;
use strassen::{Error, Result};
use tensorfs::store::Checkpoint;

/// A small LRU of *inactive* stacks. The key must include slot order,
/// checkpoint identities and strengths. The active stack stays in the session.
pub struct AdapterStackCache<K, V> {
    capacity: usize,
    entries: Vec<(K, V)>,
}

impl<K: Eq, V> AdapterStackCache<K, V> {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: Vec::new(),
        }
    }
    pub fn take(&mut self, key: &K) -> Option<V> {
        let idx = self.entries.iter().position(|(k, _)| k == key)?;
        Some(self.entries.remove(idx).1)
    }
    pub fn stash(&mut self, key: K, state: V) {
        if self.capacity == 0 {
            return;
        }
        self.take(&key);
        if self.entries.len() == self.capacity {
            self.entries.remove(0);
        }
        self.entries.push((key, state));
    }

    /// Load first. A failed load must leave both the active key and state intact.
    pub fn swap<E>(
        &mut self,
        active: &mut (K, V),
        key: K,
        load: impl FnOnce() -> std::result::Result<V, E>,
    ) -> std::result::Result<bool, E> {
        self.swap_checked(
            &mut active.0,
            key,
            load,
            |_| Ok(()),
            |_, next| Some(std::mem::replace(&mut active.1, next)),
        )
    }

    /// Validate replacements, including cached candidates, before changing either the
    /// session or eviction order. An unchanged key is a no-op. The caller checks any
    /// request-specific requirements on its already active state separately.
    ///
    /// Installation is infallible and returns the previous value to cache, or `None`
    /// when replacing an empty initial state. Returns whether loading was avoided.
    pub fn swap_checked<E>(
        &mut self,
        active_key: &mut K,
        key: K,
        load: impl FnOnce() -> std::result::Result<V, E>,
        validate: impl FnOnce(&V) -> std::result::Result<(), E>,
        install: impl FnOnce(&K, V) -> Option<V>,
    ) -> std::result::Result<bool, E> {
        if *active_key == key {
            return Ok(true);
        }
        let cached = self.entries.iter().position(|(k, _)| *k == key);
        let next = if let Some(index) = cached {
            validate(&self.entries[index].1)?;
            self.entries.remove(index).1
        } else {
            let next = load()?;
            validate(&next)?;
            next
        };
        let previous = install(active_key, next);
        let previous_key = std::mem::replace(active_key, key);
        if let Some(old) = previous {
            self.stash(previous_key, old);
        }
        Ok(cached.is_some())
    }
}

fn floats(dtype: &str, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        "f32" | "F32" if raw.len().is_multiple_of(4) => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&v| f32::from_le_bytes(v))
            .collect()),
        "bf16" | "BF16" | "f16" | "F16" if raw.len().is_multiple_of(2) => {
            let convert = if dtype.eq_ignore_ascii_case("bf16") {
                bf16_bits_to_f32
            } else {
                f16_bits_to_f32
            };
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&v| convert(u16::from_le_bytes(v)))
                .collect())
        }
        _ => Err(Error::Weights(format!(
            "invalid PEFT tensor {dtype}, {} bytes",
            raw.len()
        ))),
    }
}

#[derive(Default)]
struct Pair {
    down: Option<(Vec<u64>, Vec<f32>)>,
    up: Option<(Vec<u64>, Vec<f32>)>,
    alpha: Option<f32>,
    config_alpha: Option<f32>,
}

/// Load one standard PEFT adapter. Specialized overlays (e.g. modules_to_save)
/// are left to the model. Reject incomplete or ambiguous low-rank pairs.
pub fn load_peft_lora_from_checkpoint(
    name: &str,
    ck: &Checkpoint,
    strength: f32,
    normalize_target: impl Fn(&str) -> String,
) -> Result<Option<LoraAdapter>> {
    load_peft(name, ck, strength, normalize_target, None)
}

/// Some ordered overlays use the first checkpoint-wide lora_alpha, even if
/// the matrices are in later components. Scalar tensors override that value.
/// Preserve their last-wins ordering and allow additional non-LoRA tensors.
pub fn load_peft_overlay(
    name: &str,
    ck: &Checkpoint,
    strength: f32,
    normalize_target: impl Fn(&str) -> String,
    label: &str,
) -> Result<Option<LoraAdapter>> {
    load_peft(name, ck, strength, normalize_target, Some(label))
}

fn load_peft(
    name: &str,
    ck: &Checkpoint,
    strength: f32,
    normalize_target: impl Fn(&str) -> String,
    overlay: Option<&str>,
) -> Result<Option<LoraAdapter>> {
    if !strength.is_finite() {
        return Err(Error::Weights("non-finite LoRA strength".into()));
    }
    let shared_alpha = overlay.and_then(|_| {
        ck.components().iter().find_map(|comp| {
            comp.config
                .get("lora_alpha")
                .and_then(|v| v.as_f64())
                .map(|a| a as f32)
        })
    });
    let mut pairs = BTreeMap::<String, Pair>::new();
    for comp in ck.components() {
        for tensor in &comp.tensors {
            let Some(key) = parse_lora_key(&tensor.key) else {
                continue;
            };
            let target = normalize_target(&key.target_module);
            let pair = pairs.entry(target.clone()).or_default();
            pair.config_alpha = if overlay.is_some() {
                shared_alpha
            } else {
                comp.config
                    .get("modules")
                    .and_then(|mods| mods.get(&target))
                    .and_then(|cfg| cfg.get("alpha"))
                    .or_else(|| comp.config.get("lora_alpha"))
                    .and_then(|v| v.as_f64())
                    .map(|a| a as f32)
                    .or(pair.config_alpha)
            };
            let data = ck.read(&comp.name, &tensor.key).map_err(|e| {
                strassen::weights::describe_checkpoint_read_error(
                    ck,
                    &comp.name,
                    Some(&format!("{} {name}", overlay.unwrap_or("LoRA"))),
                    Some(&tensor.key),
                    None,
                    e,
                )
            })?;
            let vals = floats(tensor.dtype.name(), &data)
                .map_err(|e| Error::Weights(format!("decode {name} {}: {e}", tensor.key)))?;
            let invalid = || {
                Error::Weights(format!(
                    "duplicate or unsupported PEFT tensor {}",
                    tensor.key
                ))
            };
            match key.role {
                LoraTensorRole::Down if overlay.is_some() || pair.down.is_none() => {
                    pair.down = Some((tensor.shape.clone(), vals))
                }
                LoraTensorRole::Up if overlay.is_some() || pair.up.is_none() => {
                    pair.up = Some((tensor.shape.clone(), vals))
                }
                LoraTensorRole::Alpha
                    if vals.len() == 1 && (overlay.is_some() || pair.alpha.is_none()) =>
                {
                    pair.alpha = Some(vals[0])
                }
                _ if overlay.is_some() => {}
                _ => return Err(invalid()),
            }
        }
    }
    if pairs.is_empty() {
        return Ok(None);
    }
    let mut layers = Vec::with_capacity(pairs.len());
    for (target, pair) in pairs {
        let invalid = || {
            Error::Weights(format!(
                "expected matching PEFT A/B matrices for {name} {target}"
            ))
        };
        let (ds, down) = pair.down.ok_or_else(invalid)?;
        let (us, up) = pair.up.ok_or_else(invalid)?;
        if ds.len() != 2 || us.len() != 2 || ds[0] != us[1] || ds.contains(&0) || us.contains(&0) {
            return Err(invalid());
        }
        let rank = ds[0] as usize;
        let alpha = pair.alpha.or(pair.config_alpha).unwrap_or(rank as f32);
        if !alpha.is_finite() {
            return Err(invalid());
        }
        layers.push(LoraLayerDelta::new(
            target,
            ds[1] as usize,
            us[0] as usize,
            rank,
            alpha,
            down,
            up,
            None,
            LoraFormat::DiffusersLora,
        )?);
    }
    Ok(Some(LoraAdapter::from_layers(
        name,
        LoraFormat::DiffusersLora,
        strength,
        layers,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tensorfs::format::{
        Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, Tensor,
    };

    #[test]
    fn failed_swap_preserves_active_stack_and_eviction_order() {
        let mut cache = AdapterStackCache::new(1);
        let mut active = ("a", 1);
        assert!(cache.swap(&mut active, "b", || Err("absent")).is_err());
        assert_eq!(active, ("a", 1));
        assert_eq!(cache.swap(&mut active, "b", || Ok::<_, ()>(2)), Ok(false));
        assert_eq!(cache.swap(&mut active, "a", || Err(())), Ok(true));
        assert_eq!(active, ("a", 1));
        cache.stash("c", 3);
        assert_eq!(cache.take(&"b"), None);
        assert_eq!(cache.take(&"c"), Some(3));
    }

    #[test]
    fn rejected_cached_candidate_keeps_its_position_and_never_installs() {
        let mut cache = AdapterStackCache::new(2);
        cache.stash("oldest", 1);
        cache.stash("newest", 2);
        let mut active_key = "active";
        let err = cache.swap_checked(
            &mut active_key,
            "oldest",
            || panic!("must use cached candidate"),
            |&next| Err(next),
            |_, _| panic!("invalid replacement must not install"),
        );
        assert_eq!(err, Err(1));
        assert_eq!(active_key, "active");
        assert_eq!(cache.entries, [("oldest", 1), ("newest", 2)]);
        cache.stash("third", 3);
        assert_eq!(cache.take(&"oldest"), None);
        assert_eq!(cache.take(&"newest"), Some(2));
    }

    #[test]
    fn checkpoint_component_tokenizer_and_module_alpha() {
        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path()).unwrap();
        let obj = store.put_bytes(&vec![0; 4096 + 8]).unwrap();
        let matrix = |key: &str, shape: Vec<u64>, offset| Tensor {
            key: key.into(),
            shape,
            dtype: Dtype::F32,
            body: Body::Data(Location {
                chunk: 0,
                offset,
                length: 8,
            }),
        };
        let mut config = Config::new();
        config.insert("lora_alpha".into(), serde_json::json!(6.));
        config.insert(
            "modules".into(),
            serde_json::json!({"linear":{"alpha":12.}}),
        );
        let comp = Component {
            name: "model".into(),
            class: ClassRef::new("peft", "1", "Adapter"),
            config,
            tensors: vec![
                matrix("linear.lora_A.weight", vec![1, 2], 0),
                matrix("linear.lora_B.weight", vec![2, 1], 4096),
            ],
            ..Default::default()
        };
        let header = Header::new(vec![obj], None, vec![comp], Metadata::new()).unwrap();
        let id = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = Arc::new(store.checkpoint_by_digest(&id.sha256).unwrap());
        let lora = load_peft_lora_from_checkpoint("linear", &ck, -0.5, str::to_owned)
            .unwrap()
            .unwrap();
        let set = strassen::adapter::LoraSet::empty().with_adapter(lora);
        assert_eq!(set.deltas_for("linear")[0].effective_scale, -6.);
        let overlay = load_peft_overlay("linear", &ck, -0.5, str::to_owned, "test")
            .unwrap()
            .unwrap();
        let set = strassen::adapter::LoraSet::empty().with_adapter(overlay);
        assert_eq!(set.deltas_for("linear")[0].effective_scale, -3.);
        let mut weights = crate::WeightSlots::new();
        let tok = Arc::new(
            strassen::internal::tokenizer::Tokenizer::from_whitespace_vocab(&["required"]),
        );
        weights.insert_resource("tokenizer", Arc::clone(&tok));
        assert!(Arc::ptr_eq(
            &tok,
            &crate::load_checkpoint_tokenizer(&ck, &weights, "model", Some("required")).unwrap()
        ));
        assert!(crate::load_checkpoint_tokenizer(&ck, &weights, "model", Some("absent")).is_err());
        let harness = crate::LocalRunHarness::new();
        assert!(
            crate::open_component_loader(
                &harness.engine,
                &ck,
                "absent",
                strassen::adapter::QuantPolicy::auto()
            )
            .is_err()
        );
    }
}
