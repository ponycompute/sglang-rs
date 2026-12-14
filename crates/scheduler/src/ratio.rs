//! Output-length estimate for running requests, after SGLang's
//! `NewTokenRatioTracker` in `managers/scheduler_components/`.
//!
//! Admission reserves KV room for the tokens running requests will still
//! generate. Reserving the full `max_new_tokens` wastes memory, because most
//! requests stop early, so the scheduler reserves only a fraction of it. The
//! fraction starts at `init`, shrinks a little after every decode step that
//! fits in memory, and jumps back up after a retraction shows it was too low.

use crate::RunningRequest;

/// Settings for [`NewTokenRatio`]. The defaults are SGLang's
/// (`SGLANG_INIT_NEW_TOKEN_RATIO`, `SGLANG_MIN_NEW_TOKEN_RATIO_FACTOR`,
/// `SGLANG_NEW_TOKEN_RATIO_DECAY_STEPS`, `SGLANG_RETRACT_DECODE_STEPS`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NewTokenRatioConfig {
    pub init: f64,
    /// The floor is `init * min_factor`.
    pub min_factor: f64,
    /// Decode steps to go from `init` down to the floor.
    pub decay_steps: usize,
    /// Decode steps each surviving request is assumed to still need right
    /// after a retraction.
    pub retract_decode_steps: usize,
}

impl Default for NewTokenRatioConfig {
    fn default() -> Self {
        Self {
            init: 0.7,
            min_factor: 0.14,
            decay_steps: 600,
            retract_decode_steps: 20,
        }
    }
}

/// The current reservation fraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NewTokenRatio {
    pub init: f64,
    pub min: f64,
    pub decay: f64,
    pub current: f64,
    retract_decode_steps: usize,
}

impl NewTokenRatio {
    pub fn new(config: NewTokenRatioConfig) -> Self {
        let init = config.init.min(1.0);
        let min = (init * config.min_factor).min(1.0);
        let decay = (init - min) / config.decay_steps.max(1) as f64;
        Self {
            init,
            min,
            decay,
            current: init,
            retract_decode_steps: config.retract_decode_steps,
        }
    }

    /// A decode step fit in memory: reserve a little less from now on.
    pub fn decay_step(&mut self) {
        self.current = (self.current - self.decay).max(self.min);
    }

    /// Nothing is running: start over from `init`.
    pub fn reset(&mut self) {
        self.current = self.init;
    }

    /// After a retraction, estimate the ratio from the requests that stayed
    /// (SGLang: `estimate_new_token_ratio_after_retract`).
    pub(crate) fn after_retract<'a>(&mut self, kept: impl Iterator<Item = &'a RunningRequest>) {
        let (mut decoded, mut max_new, mut n) = (0usize, 0usize, 0usize);
        for r in kept {
            decoded += r.output_ids.len();
            max_new += r.req.max_new_tokens;
            n += 1;
        }
        let estimate = (decoded + self.retract_decode_steps * n) as f64 / (max_new + 1) as f64;
        self.current = estimate.min(1.0);
    }
}
