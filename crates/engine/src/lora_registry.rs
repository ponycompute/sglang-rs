//! Loaded LoRA adapters by name (SGLang's `LoRARegistry`): which runner
//! slot each uses, how many requests hold it, and adapters that were
//! unloaded while requests still ran on them.

use std::collections::{BTreeMap, HashMap};

use sglang_model::{LoraAdapter, LoraModule, ModelConfig, LORA_TARGET_MODULES};

/// LoRA settings (SGLang's `--enable-lora`, `--max-loaded-loras`,
/// `--max-lora-rank`, `--lora-target-modules`).
#[derive(Debug, Clone, Default)]
pub struct LoraConfig {
    pub enabled: bool,
    /// Most adapters loaded at once. `None`: no limit.
    pub max_loaded_loras: Option<usize>,
    /// Largest rank accepted. `None`: any.
    pub max_lora_rank: Option<usize>,
    /// Projections adapters may target (`all` or names from
    /// [`LORA_TARGET_MODULES`]). `None`: any supported one.
    pub target_modules: Option<Vec<String>>,
}

impl LoraConfig {
    /// Checks `--lora-target-modules` names.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(t) = &self.target_modules {
            for m in t {
                if m != "all" && !LORA_TARGET_MODULES.contains(&m.as_str()) {
                    return Err(format!(
                        "unsupported LoRA target module {m:?}; choose from all, {}",
                        LORA_TARGET_MODULES.join(", ")
                    ));
                }
            }
        }
        Ok(())
    }

    fn allows(&self, m: LoraModule) -> bool {
        let Some(t) = &self.target_modules else {
            return true;
        };
        t.iter().any(|x| {
            x == "all"
                || x == m.name()
                || (x == "qkv_proj" && matches!(m, LoraModule::Q | LoraModule::K | LoraModule::V))
                || (x == "gate_up_proj" && matches!(m, LoraModule::Gate | LoraModule::Up))
        })
    }
}

/// A loaded adapter as `/v1/models` and the load endpoints report it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoraInfo {
    pub name: String,
    pub path: String,
    pub pinned: bool,
}

struct Entry {
    info: LoraInfo,
    slot: usize,
    /// Unique per load: the radix-cache namespace and the scheduler's
    /// adapter id, so a reloaded name never shares cached KV.
    id: u64,
}

#[derive(Default)]
pub(crate) struct LoraRegistry {
    pub config: LoraConfig,
    by_name: BTreeMap<String, Entry>,
    /// Requests holding each slot.
    refs: HashMap<usize, usize>,
    /// Slots unloaded by name but still held by requests.
    draining: Vec<usize>,
    free: Vec<usize>,
    next_slot: usize,
    next_id: u64,
}

/// What a request resolved to.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Resolved {
    pub slot: usize,
    pub id: u64,
}

impl LoraRegistry {
    pub fn new(config: LoraConfig) -> Self {
        LoraRegistry {
            config,
            ..Default::default()
        }
    }

    pub fn loaded(&self) -> Vec<LoraInfo> {
        self.by_name.values().map(|e| e.info.clone()).collect()
    }

    /// Checks an adapter against the limits; returns its slot.
    pub fn admit(&mut self, info: &LoraInfo, adapter: &LoraAdapter) -> Result<usize, String> {
        if !self.config.enabled {
            return Err(
                "LoRA is not enabled; launch the server with --enable-lora or --lora-paths".into(),
            );
        }
        if self.by_name.contains_key(&info.name) {
            return Err(format!(
                "Failed to load LoRA adapter {} because it is already loaded",
                info.name
            ));
        }
        if let Some(e) = self.by_name.values().find(|e| e.info.path == info.path) {
            return Err(format!(
                "{} is already loaded with name: {}, but another copy is being loaded with name: {}",
                info.path, e.info.name, info.name
            ));
        }
        if let Some(max) = self.config.max_loaded_loras {
            if self.by_name.len() + self.draining.len() >= max {
                return Err(format!(
                    "cannot load LoRA adapter {}: {max} adapters are loaded (--max-loaded-loras)",
                    info.name
                ));
            }
        }
        if let Some(max) = self.config.max_lora_rank {
            if adapter.rank() > max {
                return Err(format!(
                    "LoRA adapter {} has rank {}, above --max-lora-rank {max}",
                    info.name,
                    adapter.rank()
                ));
            }
        }
        if let Some(m) = adapter
            .modules()
            .into_iter()
            .find(|m| !self.config.allows(*m))
        {
            return Err(format!(
                "LoRA adapter {} targets {}, which is not in --lora-target-modules",
                info.name,
                m.name()
            ));
        }
        let slot = self.free.pop().unwrap_or_else(|| {
            self.next_slot += 1;
            self.next_slot - 1
        });
        self.next_id += 1;
        self.by_name.insert(
            info.name.clone(),
            Entry {
                info: info.clone(),
                slot,
                id: self.next_id,
            },
        );
        Ok(slot)
    }

    /// Unloads by name. Returns the slot to clear now, or `None` when
    /// requests still hold it (it is cleared when the last one ends).
    pub fn unload(&mut self, name: &str) -> Result<Option<usize>, String> {
        let e = self.by_name.remove(name).ok_or_else(|| {
            format!(
                "LoRA with name {name} does not exist. Loaded LoRAs: {:?}",
                self.by_name.keys().collect::<Vec<_>>()
            )
        })?;
        if self.refs.get(&e.slot).copied().unwrap_or(0) > 0 {
            self.draining.push(e.slot);
            Ok(None)
        } else {
            self.free.push(e.slot);
            Ok(Some(e.slot))
        }
    }

    /// A request asks for `name`.
    pub fn acquire(&mut self, name: &str) -> Result<Resolved, String> {
        if !self.config.enabled {
            return Err(format!(
                "LoRA adapter '{name}' was requested, but LoRA is not enabled. Please launch the server with --enable-lora flag and preload adapters using --lora-paths or /load_lora_adapter endpoint."
            ));
        }
        let e = self.by_name.get(name).ok_or_else(|| {
            format!(
                "Got LoRA adapter that has never been loaded: {name}\nAll loaded adapters: {:?}",
                self.by_name.keys().collect::<Vec<_>>()
            )
        })?;
        *self.refs.entry(e.slot).or_default() += 1;
        Ok(Resolved {
            slot: e.slot,
            id: e.id,
        })
    }

    /// A request on `slot` ended. Returns the slot to clear if it was the
    /// last holder of an unloaded adapter.
    pub fn release(&mut self, slot: usize) -> Option<usize> {
        let n = self.refs.entry(slot).or_default();
        *n = n.saturating_sub(1);
        if *n == 0 {
            self.refs.remove(&slot);
            if let Some(i) = self.draining.iter().position(|&s| s == slot) {
                self.draining.swap_remove(i);
                self.free.push(slot);
                return Some(slot);
            }
        }
        None
    }
}

/// Loads a PEFT adapter directory for `cfg` onto `device`.
pub(crate) fn read_adapter(
    path: &str,
    cfg: &ModelConfig,
    device: &sglang_model::Device,
) -> Result<LoraAdapter, String> {
    LoraAdapter::from_dir(std::path::Path::new(path), cfg, device)
        .map_err(|e| format!("Failed to load LoRA adapter from {path}: {e}"))
}
