use float8::{F8E4M3, F8E5M2};
use half::bf16;

/// How the KV cache stores its values (SGLang's `--kv-cache-dtype`).
/// Attention always runs in f32: rows are converted when written and
/// converted back when gathered, as SGLang casts K and V into the pool's
/// store dtype in `set_kv_buffer` and the attention backend reads them
/// back. The per-layer `k_scale` / `v_scale` are 1.0 (SGLang's value when
/// a checkpoint carries none).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvDtype {
    /// The model's own dtype; f32 on this CPU build.
    #[default]
    F32,
    Bf16,
    /// E4M3 floats: values from 480 up become NaN, as PyTorch's cast does.
    Fp8E4M3,
    /// E5M2 floats: values from 61440 up become infinity.
    Fp8E5M2,
}

impl KvDtype {
    /// Parses a `--kv-cache-dtype` value.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "auto" | "float32" | "fp32" => Ok(Self::F32),
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "fp8_e4m3" => Ok(Self::Fp8E4M3),
            "fp8_e5m2" => Ok(Self::Fp8E5M2),
            "mxfp8" | "nvfp4" | "fp4_mx_block16" | "int8" => Err(format!(
                "--kv-cache-dtype {s} needs block scales and GPU kernels, which are not ported"
            )),
            other => Err(format!("unknown --kv-cache-dtype {other}")),
        }
    }

    /// Bytes per stored value.
    pub fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 => 2,
            Self::Fp8E4M3 | Self::Fp8E5M2 => 1,
        }
    }
}

/// f32 to E4M3 as PyTorch's cast (`c10::Float8_e4m3fn`) does it: round to
/// nearest even, and NaN from 480 up (the crate's conversion saturates).
fn to_e4m3(x: f32) -> F8E4M3 {
    if x.is_nan() || x.abs() >= 480.0 {
        F8E4M3::NAN
    } else {
        F8E4M3::from_f32(x)
    }
}

/// f32 to E5M2 as `c10::Float8_e5m2` does it: infinity from 61440 up.
fn to_e5m2(x: f32) -> F8E5M2 {
    if x.is_nan() {
        F8E5M2::NAN
    } else if x.abs() >= 61440.0 {
        // The crate's INFINITY constants saturate; these are E5M2's ±inf.
        F8E5M2::from_bits(if x > 0.0 { 0x7C } else { 0xFC })
    } else {
        F8E5M2::from_f32(x)
    }
}

/// One layer's K (or V) rows in the store dtype.
enum Rows {
    F32(Vec<f32>),
    Bf16(Vec<bf16>),
    E4M3(Vec<F8E4M3>),
    E5M2(Vec<F8E5M2>),
}

impl Rows {
    fn new(dtype: KvDtype, n: usize) -> Self {
        match dtype {
            KvDtype::F32 => Rows::F32(vec![0.0; n]),
            KvDtype::Bf16 => Rows::Bf16(vec![bf16::ZERO; n]),
            KvDtype::Fp8E4M3 => Rows::E4M3(vec![F8E4M3::ZERO; n]),
            KvDtype::Fp8E5M2 => Rows::E5M2(vec![F8E5M2::ZERO; n]),
        }
    }

    fn write(&mut self, at: usize, src: &[f32]) {
        let r = at..at + src.len();
        match self {
            Rows::F32(d) => d[r].copy_from_slice(src),
            Rows::Bf16(d) => d[r]
                .iter_mut()
                .zip(src)
                .for_each(|(o, &x)| *o = bf16::from_f32(x)),
            Rows::E4M3(d) => d[r].iter_mut().zip(src).for_each(|(o, &x)| *o = to_e4m3(x)),
            Rows::E5M2(d) => d[r].iter_mut().zip(src).for_each(|(o, &x)| *o = to_e5m2(x)),
        }
    }

    fn read(&self, at: usize, len: usize, out: &mut Vec<f32>) {
        let r = at..at + len;
        match self {
            Rows::F32(d) => out.extend_from_slice(&d[r]),
            Rows::Bf16(d) => out.extend(d[r].iter().map(|x| x.to_f32())),
            Rows::E4M3(d) => out.extend(d[r].iter().map(|x| x.to_f32())),
            Rows::E5M2(d) => out.extend(d[r].iter().map(|x| x.to_f32())),
        }
    }

    /// Appends the stored values `at..at + len` as little-endian bytes.
    fn bytes(&self, at: usize, len: usize, out: &mut Vec<u8>) {
        let r = at..at + len;
        match self {
            Rows::F32(d) => d[r].iter().for_each(|x| out.extend(x.to_le_bytes())),
            Rows::Bf16(d) => d[r]
                .iter()
                .for_each(|x| out.extend(x.to_bits().to_le_bytes())),
            Rows::E4M3(d) => out.extend(d[r].iter().map(|x| x.to_bits())),
            Rows::E5M2(d) => out.extend(d[r].iter().map(|x| x.to_bits())),
        }
    }

    /// Sets the stored values from `at` to `src`'s little-endian values.
    fn set_bytes(&mut self, at: usize, src: &[u8]) {
        match self {
            Rows::F32(d) => src
                .chunks_exact(4)
                .zip(&mut d[at..])
                .for_each(|(b, o)| *o = f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            Rows::Bf16(d) => src
                .chunks_exact(2)
                .zip(&mut d[at..])
                .for_each(|(b, o)| *o = bf16::from_bits(u16::from_le_bytes([b[0], b[1]]))),
            Rows::E4M3(d) => src
                .iter()
                .zip(&mut d[at..])
                .for_each(|(&b, o)| *o = F8E4M3::from_bits(b)),
            Rows::E5M2(d) => src
                .iter()
                .zip(&mut d[at..])
                .for_each(|(&b, o)| *o = F8E5M2::from_bits(b)),
        }
    }

    /// Copies stored values as they are (no round trip through f32).
    fn copy(&mut self, src: &Rows, from: usize, to: usize, len: usize) {
        match (self, src) {
            (Rows::F32(d), Rows::F32(s)) => d[to..to + len].copy_from_slice(&s[from..from + len]),
            (Rows::Bf16(d), Rows::Bf16(s)) => d[to..to + len].copy_from_slice(&s[from..from + len]),
            (Rows::E4M3(d), Rows::E4M3(s)) => d[to..to + len].copy_from_slice(&s[from..from + len]),
            (Rows::E5M2(d), Rows::E5M2(s)) => d[to..to + len].copy_from_slice(&s[from..from + len]),
            _ => panic!("pools of different dtypes"),
        }
    }
}

/// The KV cache memory: per layer, one K and one V row per slot. Slot
/// numbers are the scheduler's `KvIndex` values (SGLang's
/// `MHATokenToKVPool`, with `req_to_token` living in the scheduler). K and
/// V rows usually have the same width; DeepSeek's MLA, stored expanded per
/// head, has narrower V rows.
pub struct KvPool {
    capacity: usize,
    width: usize,
    v_width: usize,
    dtype: KvDtype,
    k: Vec<Rows>,
    v: Vec<Rows>,
}

impl KvPool {
    /// `width` is `num_kv_heads * head_dim`.
    pub fn new(num_layers: usize, capacity: usize, width: usize) -> Self {
        Self::with_dtype(num_layers, capacity, width, KvDtype::F32)
    }

    /// A pool storing its values as `dtype`.
    pub fn with_dtype(num_layers: usize, capacity: usize, width: usize, dtype: KvDtype) -> Self {
        Self::with_widths(num_layers, capacity, width, width, dtype)
    }

    /// A pool whose K rows hold `width` values and V rows `v_width`.
    pub fn with_widths(
        num_layers: usize,
        capacity: usize,
        width: usize,
        v_width: usize,
        dtype: KvDtype,
    ) -> Self {
        let rows = |w: usize| {
            (0..num_layers)
                .map(|_| Rows::new(dtype, capacity * w))
                .collect()
        };
        KvPool {
            capacity,
            width,
            v_width,
            dtype,
            k: rows(width),
            v: rows(v_width),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Values per K row.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Values per V row.
    pub fn v_width(&self) -> usize {
        self.v_width
    }

    pub fn dtype(&self) -> KvDtype {
        self.dtype
    }

    /// Bytes held, for reporting.
    pub fn size_bytes(&self) -> usize {
        self.k.len() * self.capacity * (self.width + self.v_width) * self.dtype.bytes()
    }

    pub fn write(&mut self, layer: usize, slot: usize, k: &[f32], v: &[f32]) {
        let (w, vw) = (self.width, self.v_width);
        assert!(
            slot < self.capacity,
            "slot {slot} past capacity {}",
            self.capacity
        );
        assert!(k.len() == w && v.len() == vw, "row of the wrong width");
        self.k[layer].write(slot * w, k);
        self.v[layer].write(slot * vw, v);
    }

    /// Copies the K and V rows of every layer from `src`'s slots into this
    /// pool's slots, per `(source, destination)` pair (the transfer
    /// SGLang's HiCache controller runs between device and host pools).
    /// Both pools must store the same dtype.
    pub fn copy_from(&mut self, src: &KvPool, pairs: &[(usize, usize)]) {
        let (w, vw) = (self.width, self.v_width);
        assert_eq!(
            (w, vw),
            (src.width, src.v_width),
            "pools of different widths"
        );
        assert_eq!(self.k.len(), src.k.len(), "pools of different depths");
        assert_eq!(self.dtype, src.dtype, "pools of different dtypes");
        for layer in 0..self.k.len() {
            for &(s, d) in pairs {
                assert!(s < src.capacity && d < self.capacity, "slot past capacity");
                self.k[layer].copy(&src.k[layer], s * w, d * w, w);
                self.v[layer].copy(&src.v[layer], s * vw, d * vw, vw);
            }
        }
    }

    /// Copies the K and V rows of every layer within this pool, per
    /// `(source, destination)` pair, in order (SGLang's
    /// `move_accept_tokens_to_target_kvcache` after a tree verify).
    pub fn move_rows(&mut self, pairs: &[(usize, usize)]) {
        let (w, vw) = (self.width, self.v_width);
        for layer in 0..self.k.len() {
            for &(s, d) in pairs {
                assert!(s < self.capacity && d < self.capacity, "slot past capacity");
                if s == d {
                    continue;
                }
                let mut buf = Vec::with_capacity(w.max(vw));
                for (rows, w) in [(&mut self.k[layer], w), (&mut self.v[layer], vw)] {
                    buf.clear();
                    rows.read(s * w, w, &mut buf);
                    // Stored values round-trip exactly through f32.
                    rows.write(d * w, &buf);
                }
            }
        }
    }

    /// The stored K and V rows of `slots` as raw little-endian bytes: per
    /// layer, the K rows of the slots in order, then their V rows (one page
    /// file of the HiCache storage tier).
    pub fn page_bytes(&self, slots: &[usize]) -> Vec<u8> {
        let (w, vw) = (self.width, self.v_width);
        let mut out =
            Vec::with_capacity(self.k.len() * slots.len() * (w + vw) * self.dtype.bytes());
        for layer in 0..self.k.len() {
            for (rows, w) in [(&self.k[layer], w), (&self.v[layer], vw)] {
                for &s in slots {
                    assert!(s < self.capacity, "slot past capacity");
                    rows.bytes(s * w, w, &mut out);
                }
            }
        }
        out
    }

    /// Sets the rows of `slots` from bytes laid out as `page_bytes` makes
    /// them. Fails, changing nothing, when the length does not match this
    /// pool's layers, width and dtype.
    pub fn set_page_bytes(&mut self, slots: &[usize], bytes: &[u8]) -> Result<(), String> {
        let (w, vw) = (self.width, self.v_width);
        let b = self.dtype.bytes();
        let want = self.k.len() * slots.len() * (w + vw) * b;
        if bytes.len() != want {
            return Err(format!(
                "page of {} bytes, expected {want} for this model and KV dtype",
                bytes.len()
            ));
        }
        if let Some(&s) = slots.iter().find(|&&s| s >= self.capacity) {
            return Err(format!("slot {s} past capacity {}", self.capacity));
        }
        let mut at = 0;
        for layer in 0..self.k.len() {
            for (rows, w) in [(&mut self.k[layer], w), (&mut self.v[layer], vw)] {
                for &s in slots {
                    rows.set_bytes(s * w, &bytes[at..at + w * b]);
                    at += w * b;
                }
            }
        }
        Ok(())
    }

    /// K and V rows of `slots`, in order, flattened, as f32.
    pub fn gather(&self, layer: usize, slots: &[usize]) -> (Vec<f32>, Vec<f32>) {
        let (w, vw) = (self.width, self.v_width);
        let mut k = Vec::with_capacity(slots.len() * w);
        let mut v = Vec::with_capacity(slots.len() * vw);
        for &s in slots {
            self.k[layer].read(s * w, w, &mut k);
            self.v[layer].read(s * vw, vw, &mut v);
        }
        (k, v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_bytes_round_trip_in_every_dtype() {
        for dtype in [
            KvDtype::F32,
            KvDtype::Bf16,
            KvDtype::Fp8E4M3,
            KvDtype::Fp8E5M2,
        ] {
            let mut a = KvPool::with_dtype(2, 4, 3, dtype);
            for layer in 0..2 {
                for slot in 0..4 {
                    let x = (layer * 10 + slot) as f32 * 0.37 - 1.0;
                    a.write(layer, slot, &[x, -x, 0.5 * x], &[x + 1.0, 2.0 * x, -0.25]);
                }
            }
            let bytes = a.page_bytes(&[2, 1]);
            assert_eq!(bytes.len(), 2 * 2 * 2 * 3 * dtype.bytes());
            let mut b = KvPool::with_dtype(2, 4, 3, dtype);
            b.set_page_bytes(&[0, 3], &bytes).unwrap();
            for layer in 0..2 {
                assert_eq!(b.gather(layer, &[0, 3]), a.gather(layer, &[2, 1]));
            }
            let mut wrong = KvPool::with_dtype(2, 4, 3, KvDtype::F32);
            if dtype != KvDtype::F32 {
                assert!(wrong.set_page_bytes(&[0, 3], &bytes).is_err());
            }
            assert!(b.set_page_bytes(&[0, 9], &bytes).is_err());
        }
    }

    #[test]
    fn k_and_v_rows_may_differ_in_width() {
        let mut a = KvPool::with_widths(2, 3, 4, 2, KvDtype::Bf16);
        a.write(1, 2, &[1.0, 2.0, 3.0, 4.0], &[-1.0, 0.5]);
        assert_eq!(
            a.gather(1, &[2]),
            (vec![1.0, 2.0, 3.0, 4.0], vec![-1.0, 0.5])
        );
        assert_eq!(a.size_bytes(), 2 * 3 * (4 + 2) * 2);
        let bytes = a.page_bytes(&[2]);
        assert_eq!(bytes.len(), 2 * (4 + 2) * 2);
        let mut b = KvPool::with_widths(2, 3, 4, 2, KvDtype::Bf16);
        b.set_page_bytes(&[0], &bytes).unwrap();
        assert_eq!(b.gather(1, &[0]), a.gather(1, &[2]));
        let mut c = KvPool::with_widths(2, 3, 4, 2, KvDtype::Bf16);
        c.copy_from(&a, &[(2, 1)]);
        assert_eq!(c.gather(1, &[1]), a.gather(1, &[2]));
    }

    #[test]
    fn dtypes_parse_like_sglang() {
        assert_eq!(KvDtype::parse("auto"), Ok(KvDtype::F32));
        assert_eq!(KvDtype::parse("bfloat16"), Ok(KvDtype::Bf16));
        assert_eq!(KvDtype::parse("fp8_e4m3"), Ok(KvDtype::Fp8E4M3));
        assert!(KvDtype::parse("nvfp4").unwrap_err().contains("not ported"));
        assert!(KvDtype::parse("fp16x").is_err());
    }

    #[test]
    fn stored_values_round_to_the_store_dtype() {
        let row = [1.0f32, -0.3, 2.7, 1000.0];
        let read = |dtype| {
            let mut p = KvPool::with_dtype(1, 2, 4, dtype);
            p.write(0, 1, &row, &row);
            p.gather(0, &[1]).0
        };
        assert_eq!(read(KvDtype::F32), row.to_vec());
        // bf16 keeps 8 significant bits.
        assert_eq!(
            read(KvDtype::Bf16),
            vec![1.0, -0.30078125, 2.703125, 1000.0]
        );
        // E4M3: 3 mantissa bits; 1000 is past its 448 maximum.
        let e4 = read(KvDtype::Fp8E4M3);
        assert_eq!(&e4[..3], &[1.0, -0.3125, 2.75]);
        assert!(e4[3].is_nan(), "{e4:?}");
        // E5M2: 2 mantissa bits, range to 57344.
        assert_eq!(read(KvDtype::Fp8E5M2), vec![1.0, -0.3125, 2.5, 1024.0]);
        // Edges of PyTorch's casts: 464 rounds to 448, 480 overflows; E5M2
        // keeps 57344 and overflows to infinity at 61440.
        let mut p = KvPool::with_dtype(1, 1, 4, KvDtype::Fp8E4M3);
        p.write(0, 0, &[464.0, -479.0, 480.0, f32::NAN], &[0.0; 4]);
        let e4 = p.gather(0, &[0]).0;
        assert_eq!(&e4[..2], &[448.0, -448.0]);
        assert!(e4[2].is_nan() && e4[3].is_nan());
        let mut p = KvPool::with_dtype(1, 1, 3, KvDtype::Fp8E5M2);
        p.write(0, 0, &[57344.0, 61440.0, -1e9], &[0.0; 3]);
        assert_eq!(
            p.gather(0, &[0]).0,
            vec![57344.0, f32::INFINITY, f32::NEG_INFINITY]
        );
    }

    #[test]
    fn copies_keep_the_stored_bits_and_sizes_follow_the_dtype() {
        let mut dev = KvPool::with_dtype(2, 4, 2, KvDtype::Fp8E5M2);
        dev.write(1, 3, &[0.7, -2.2], &[5.0, 0.01]);
        let mut host = KvPool::with_dtype(2, 8, 2, KvDtype::Fp8E5M2);
        host.copy_from(&dev, &[(3, 6)]);
        assert_eq!(host.gather(1, &[6]), dev.gather(1, &[3]));
        assert_eq!(dev.size_bytes(), 2 * 2 * 4 * 2);
        assert_eq!(KvPool::new(2, 4, 2).size_bytes(), 2 * 2 * 4 * 2 * 4);
    }
}
