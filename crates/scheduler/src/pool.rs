//! A minimal token-to-KV slot allocator, standing in for SGLang's
//! `TokenToKVPoolAllocator`. Real KV tensors live on the GPU; this only
//! hands out slot indices.

use sglang_radix_cache::KvIndex;

#[derive(Debug)]
pub struct KvPool {
    free: Vec<KvIndex>,
    capacity: usize,
}

impl KvPool {
    pub fn new(capacity: usize) -> Self {
        Self {
            free: (0..capacity).rev().collect(),
            capacity,
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn available(&self) -> usize {
        self.free.len()
    }

    /// Takes `n` slots, or `None` without taking any if fewer are free.
    pub fn alloc(&mut self, n: usize) -> Option<Vec<KvIndex>> {
        if n > self.free.len() {
            return None;
        }
        let at = self.free.len() - n;
        let mut out = self.free.split_off(at);
        out.reverse();
        Some(out)
    }

    pub fn free(&mut self, slots: impl IntoIterator<Item = KvIndex>) {
        self.free.extend(slots);
        debug_assert!(self.free.len() <= self.capacity, "double free");
    }
}
