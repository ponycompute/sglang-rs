/// A small seeded generator (SplitMix64), so a request's `sampling_seed`
/// gives the same tokens on every run.
#[derive(Debug, Clone)]
pub struct SplitMix64(u64);

/// SGLang's per-step seed stride.
pub const SEED_STRIDE: u64 = 0x9E37_79B9_7F4A_7C15;

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        SplitMix64(seed)
    }

    /// A generator for a request: its `sampling_seed`, or `fallback`.
    pub fn for_request(sampling_seed: Option<i64>, fallback: u64) -> Self {
        SplitMix64(sampling_seed.map(|s| s as u64).unwrap_or(fallback))
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(SEED_STRIDE);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}
