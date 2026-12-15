/// The KV cache memory: per layer, one K and one V row per slot. Slot
/// numbers are the scheduler's `KvIndex` values (SGLang's
/// `MHATokenToKVPool`, with `req_to_token` living in the scheduler).
pub struct KvPool {
    capacity: usize,
    width: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl KvPool {
    /// `width` is `num_kv_heads * head_dim`.
    pub fn new(num_layers: usize, capacity: usize, width: usize) -> Self {
        KvPool {
            capacity,
            width,
            k: vec![vec![0.0; capacity * width]; num_layers],
            v: vec![vec![0.0; capacity * width]; num_layers],
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn width(&self) -> usize {
        self.width
    }

    /// Bytes held, for reporting.
    pub fn size_bytes(&self) -> usize {
        self.k.len() * 2 * self.capacity * self.width * std::mem::size_of::<f32>()
    }

    pub fn write(&mut self, layer: usize, slot: usize, k: &[f32], v: &[f32]) {
        let w = self.width;
        assert!(
            slot < self.capacity,
            "slot {slot} past capacity {}",
            self.capacity
        );
        self.k[layer][slot * w..(slot + 1) * w].copy_from_slice(k);
        self.v[layer][slot * w..(slot + 1) * w].copy_from_slice(v);
    }

    /// Copies the K and V rows of every layer from `src`'s slots into this
    /// pool's slots, per `(source, destination)` pair (the transfer
    /// SGLang's HiCache controller runs between device and host pools).
    pub fn copy_from(&mut self, src: &KvPool, pairs: &[(usize, usize)]) {
        let w = self.width;
        assert_eq!(w, src.width, "pools of different widths");
        assert_eq!(self.k.len(), src.k.len(), "pools of different depths");
        for layer in 0..self.k.len() {
            for &(s, d) in pairs {
                assert!(s < src.capacity && d < self.capacity, "slot past capacity");
                self.k[layer][d * w..(d + 1) * w]
                    .copy_from_slice(&src.k[layer][s * w..(s + 1) * w]);
                self.v[layer][d * w..(d + 1) * w]
                    .copy_from_slice(&src.v[layer][s * w..(s + 1) * w]);
            }
        }
    }

    /// K and V rows of `slots`, in order, flattened.
    pub fn gather(&self, layer: usize, slots: &[usize]) -> (Vec<f32>, Vec<f32>) {
        let w = self.width;
        let mut k = Vec::with_capacity(slots.len() * w);
        let mut v = Vec::with_capacity(slots.len() * w);
        for &s in slots {
            k.extend_from_slice(&self.k[layer][s * w..(s + 1) * w]);
            v.extend_from_slice(&self.v[layer][s * w..(s + 1) * w]);
        }
        (k, v)
    }
}
