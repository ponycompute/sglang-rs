//! Prometheus metrics (SGLang's `--enable-metrics`: the scheduler's and
//! tokenizer manager's collectors in `observability/metrics_collector.py`),
//! served as text at `/metrics`.
//!
//! The engine thread records into a [`Metrics`]; the handler renders it.

use std::collections::HashMap;
use std::fmt::Write;
use std::sync::Mutex;
use std::time::Instant;

use sglang_engine::{EngineLoad, EngineStats, RequestOutput};
use sglang_sampling::FinishReason;

const TTFT_BUCKETS: &[f64] = &[
    0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 200.0,
    400.0,
];
const E2E_BUCKETS: &[f64] = &[
    0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 200.0,
    400.0, 600.0, 1200.0, 1800.0, 2400.0,
];
const ITL_BUCKETS: &[f64] = &[
    0.002, 0.004, 0.006, 0.008, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.060, 0.080,
    0.100, 0.200, 0.400, 0.600, 0.800, 1.000, 2.000, 4.000, 6.000, 8.000,
];

/// The window `gen_throughput` is averaged over.
const THROUGHPUT_WINDOW_SECS: f64 = 5.0;

#[derive(Debug, Clone)]
struct Histogram {
    bounds: &'static [f64],
    /// Per bucket, not cumulative; the last one is `+Inf`.
    counts: Vec<u64>,
    sum: f64,
    count: u64,
}

impl Histogram {
    fn new(bounds: &'static [f64]) -> Self {
        Histogram {
            bounds,
            counts: vec![0; bounds.len() + 1],
            sum: 0.0,
            count: 0,
        }
    }

    fn observe_n(&mut self, v: f64, n: u64) {
        let i = self
            .bounds
            .iter()
            .position(|&b| v <= b)
            .unwrap_or(self.bounds.len());
        self.counts[i] += n;
        self.sum += v * n as f64;
        self.count += n;
    }
}

/// Timing of one request, from its arrival at the engine thread.
struct ReqTiming {
    arrival: Instant,
    last: Option<Instant>,
}

struct Inner {
    prompt_tokens_total: u64,
    generation_tokens_total: u64,
    cached_tokens_total: u64,
    num_requests_total: u64,
    num_aborted_requests_total: u64,
    ttft: Histogram,
    itl: Histogram,
    e2e: Histogram,
    load: EngineLoad,
    stats: EngineStats,
    /// Each data-parallel replica's latest gauges and counters; `load` and
    /// `stats` are their sums.
    ranks: Vec<(EngineLoad, EngineStats)>,
    /// (time, generated tokens) samples for `gen_throughput`.
    gen_samples: Vec<(Instant, u64)>,
    reqs: HashMap<(usize, u64), ReqTiming>,
}

pub(crate) fn sum_ranks(ranks: &[(EngineLoad, EngineStats)]) -> (EngineLoad, EngineStats) {
    let mut l = EngineLoad::default();
    let mut s = EngineStats::default();
    for (rl, rs) in ranks {
        l.num_running_reqs += rl.num_running_reqs;
        l.num_queue_reqs += rl.num_queue_reqs;
        l.num_used_tokens += rl.num_used_tokens;
        l.max_total_num_tokens += rl.max_total_num_tokens;
        s.forward_passes += rs.forward_passes;
        s.prefill_tokens += rs.prefill_tokens;
        s.cached_tokens += rs.cached_tokens;
        s.generated_tokens += rs.generated_tokens;
        s.retractions += rs.retractions;
        s.spec_drafts += rs.spec_drafts;
        s.spec_accepted += rs.spec_accepted;
    }
    (l, s)
}

/// Metrics shared by the engine thread and the `/metrics` handler.
pub struct Metrics {
    labels: String,
    inner: Mutex<Inner>,
}

impl Metrics {
    /// `labels` are put on every series (SGLang: `model_name`,
    /// `engine_type`).
    pub fn new(model_name: &str) -> Self {
        Metrics {
            labels: format!(
                "model_name=\"{}\",engine_type=\"unified\"",
                escape_label(model_name)
            ),
            inner: Mutex::new(Inner {
                prompt_tokens_total: 0,
                generation_tokens_total: 0,
                cached_tokens_total: 0,
                num_requests_total: 0,
                num_aborted_requests_total: 0,
                ttft: Histogram::new(TTFT_BUCKETS),
                itl: Histogram::new(ITL_BUCKETS),
                e2e: Histogram::new(E2E_BUCKETS),
                load: EngineLoad::default(),
                stats: EngineStats::default(),
                ranks: Vec::new(),
                gen_samples: Vec::new(),
                reqs: HashMap::new(),
            }),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A request reached the engine.
    pub fn on_arrival(&self, rid: u64, now: Instant) {
        self.on_arrival_at(0, rid, now)
    }

    /// A request reached data-parallel replica `rank`'s engine (request
    /// ids are per replica).
    pub fn on_arrival_at(&self, rank: usize, rid: u64, now: Instant) {
        self.lock().reqs.insert(
            (rank, rid),
            ReqTiming {
                arrival: now,
                last: None,
            },
        );
    }

    /// An output of a request. The first output with tokens (or an
    /// embedding) gives the time to first token; later ones give the
    /// inter-token latency, spread over the tokens they carry; the last
    /// one gives the end-to-end latency and the token counters.
    pub fn on_output(&self, o: &RequestOutput, now: Instant) {
        self.on_output_at(0, o, now)
    }

    /// An output of a request on data-parallel replica `rank`.
    pub fn on_output_at(&self, rank: usize, o: &RequestOutput, now: Instant) {
        let mut m = self.lock();
        let m = &mut *m;
        let Some(t) = m.reqs.get_mut(&(rank, o.rid)) else {
            return;
        };
        let n = o.token_ids.len() as u64;
        if n > 0 || o.embedding.is_some() {
            match t.last {
                None => m
                    .ttft
                    .observe_n(now.duration_since(t.arrival).as_secs_f64(), 1),
                Some(last) if n > 0 => {
                    let dt = now.duration_since(last).as_secs_f64() / n as f64;
                    m.itl.observe_n(dt, n);
                }
                Some(_) => {}
            }
            t.last = Some(now);
        }
        if let Some(f) = &o.finish_reason {
            let arrival = t.arrival;
            m.reqs.remove(&(rank, o.rid));
            m.e2e
                .observe_n(now.duration_since(arrival).as_secs_f64(), 1);
            m.num_requests_total += 1;
            m.prompt_tokens_total += o.prompt_tokens as u64;
            m.generation_tokens_total += o.completion_tokens as u64;
            m.cached_tokens_total += o.cached_tokens as u64;
            if matches!(f, FinishReason::Abort(_)) {
                m.num_aborted_requests_total += 1;
            }
        }
    }

    /// The engine's gauges and counters after a step.
    pub fn on_step(&self, load: EngineLoad, stats: &EngineStats, now: Instant) {
        self.on_step_at(0, load, stats, now)
    }

    /// Replica `rank`'s gauges and counters after a step; the exported
    /// values are the sums over replicas (SGLang's data-parallel
    /// controller reports the same totals).
    pub fn on_step_at(&self, rank: usize, load: EngineLoad, stats: &EngineStats, now: Instant) {
        let mut m = self.lock();
        if m.ranks.len() <= rank {
            m.ranks.resize(rank + 1, Default::default());
        }
        m.ranks[rank] = (load, stats.clone());
        let (load, stats) = sum_ranks(&m.ranks);
        m.load = load;
        m.stats = stats.clone();
        let stats = &stats;
        // At most ten samples a second.
        match m.gen_samples.last_mut() {
            Some(last) if now.duration_since(last.0).as_secs_f64() < 0.1 => {
                last.1 = stats.generated_tokens;
            }
            _ => m.gen_samples.push((now, stats.generated_tokens)),
        }
        // Keep one sample at or before the window's start.
        let cut = m
            .gen_samples
            .iter()
            .rposition(|(t, _)| now.duration_since(*t).as_secs_f64() >= THROUGHPUT_WINDOW_SECS);
        if let Some(i) = cut {
            m.gen_samples.drain(..i);
        }
    }

    /// The Prometheus text exposition.
    pub fn render(&self) -> String {
        self.render_at(Instant::now())
    }

    fn render_at(&self, now: Instant) -> String {
        let m = self.lock();
        let l = &self.labels;
        let mut out = String::new();
        let mut put = |name: &str, kind: &str, help: &str, value: f64| {
            let _ = writeln!(out, "# HELP sglang:{name} {help}");
            let _ = writeln!(out, "# TYPE sglang:{name} {kind}");
            let _ = writeln!(out, "sglang:{name}{{{l}}} {}", fmt_f64(value));
        };
        let load = m.load;
        let s = &m.stats;
        put(
            "num_running_reqs",
            "gauge",
            "The number of running requests.",
            load.num_running_reqs as f64,
        );
        put(
            "num_queue_reqs",
            "gauge",
            "The number of requests in the waiting queue.",
            load.num_queue_reqs as f64,
        );
        put(
            "num_used_tokens",
            "gauge",
            "The number of used tokens.",
            load.num_used_tokens as f64,
        );
        put(
            "max_total_num_tokens",
            "gauge",
            "Maximum total number of tokens in the KV cache pool.",
            load.max_total_num_tokens as f64,
        );
        put(
            "token_usage",
            "gauge",
            "The token usage.",
            ratio(
                load.num_used_tokens as f64,
                load.max_total_num_tokens as f64,
            ),
        );
        put(
            "cache_hit_rate",
            "gauge",
            "The prefix cache hit rate.",
            ratio(
                s.cached_tokens as f64,
                (s.cached_tokens + s.prefill_tokens) as f64,
            ),
        );
        let throughput = match (m.gen_samples.first(), m.gen_samples.last()) {
            (Some((t0, g0)), Some((_, g1))) => {
                let dt = now.duration_since(*t0).as_secs_f64();
                if dt > 0.0 {
                    (g1 - g0) as f64 / dt
                } else {
                    0.0
                }
            }
            _ => 0.0,
        };
        put(
            "gen_throughput",
            "gauge",
            "The generation throughput (token/s).",
            throughput,
        );
        put(
            "spec_accept_rate",
            "gauge",
            "The ratio of accepted draft tokens to proposed draft tokens.",
            ratio(s.spec_accepted as f64, s.spec_drafts as f64),
        );
        put(
            "num_retracted_requests_total",
            "counter",
            "Total number of retracted requests.",
            s.retractions as f64,
        );
        put(
            "forward_passes_total",
            "counter",
            "Total number of forward passes.",
            s.forward_passes as f64,
        );
        put(
            "prompt_tokens_total",
            "counter",
            "Number of prefill tokens processed.",
            m.prompt_tokens_total as f64,
        );
        put(
            "generation_tokens_total",
            "counter",
            "Number of generation tokens processed.",
            m.generation_tokens_total as f64,
        );
        put(
            "cached_tokens_total",
            "counter",
            "Number of cached prompt tokens.",
            m.cached_tokens_total as f64,
        );
        put(
            "num_requests_total",
            "counter",
            "Number of requests processed.",
            m.num_requests_total as f64,
        );
        put(
            "num_aborted_requests_total",
            "counter",
            "Number of requests aborted.",
            m.num_aborted_requests_total as f64,
        );
        histogram(
            &mut out,
            l,
            "time_to_first_token_seconds",
            "Histogram of time to first token in seconds.",
            &m.ttft,
        );
        histogram(
            &mut out,
            l,
            "inter_token_latency_seconds",
            "Histogram of inter-token latency in seconds.",
            &m.itl,
        );
        histogram(
            &mut out,
            l,
            "e2e_request_latency_seconds",
            "Histogram of End-to-end request latency in seconds",
            &m.e2e,
        );
        out
    }
}

fn histogram(out: &mut String, labels: &str, name: &str, help: &str, h: &Histogram) {
    let _ = writeln!(out, "# HELP sglang:{name} {help}");
    let _ = writeln!(out, "# TYPE sglang:{name} histogram");
    let mut cum = 0;
    for (i, c) in h.counts.iter().enumerate() {
        cum += c;
        let le = h
            .bounds
            .get(i)
            .map(|b| fmt_f64(*b))
            .unwrap_or_else(|| "+Inf".into());
        let _ = writeln!(out, "sglang:{name}_bucket{{{labels},le=\"{le}\"}} {cum}");
    }
    let _ = writeln!(out, "sglang:{name}_sum{{{labels}}} {}", fmt_f64(h.sum));
    let _ = writeln!(out, "sglang:{name}_count{{{labels}}} {}", h.count);
}

fn ratio(a: f64, b: f64) -> f64 {
    if b > 0.0 {
        a / b
    } else {
        0.0
    }
}

/// Prometheus prints floats like Python: `1.0`, `0.25`.
fn fmt_f64(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{v:.1}")
    } else {
        format!("{v}")
    }
}

fn escape_label(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn out(rid: u64, tokens: usize, finish: Option<FinishReason>) -> RequestOutput {
        RequestOutput {
            rid,
            token_ids: vec![7; tokens],
            finish_reason: finish,
            prompt_tokens: 10,
            completion_tokens: 3,
            cached_tokens: 4,
            ..Default::default()
        }
    }

    /// The value of a series line `name{...} value`.
    fn value(text: &str, prefix: &str) -> f64 {
        text.lines()
            .find(|l| l.starts_with(prefix))
            .unwrap_or_else(|| panic!("no {prefix} in\n{text}"))
            .rsplit(' ')
            .next()
            .unwrap()
            .parse()
            .unwrap()
    }

    #[test]
    fn request_timings_and_counters() {
        let m = Metrics::new("tiny \"model\"");
        let t0 = Instant::now();
        m.on_arrival(1, t0);
        m.on_arrival(2, t0);
        m.on_output(&out(1, 1, None), t0 + Duration::from_millis(300));
        m.on_output(&out(1, 2, None), t0 + Duration::from_millis(320));
        m.on_output(
            &out(1, 0, Some(FinishReason::Length(3))),
            t0 + Duration::from_millis(330),
        );
        m.on_output(
            &out(2, 0, Some(FinishReason::Abort("x".into()))),
            t0 + Duration::from_secs(3),
        );
        let text = m.render();
        assert!(text.contains("model_name=\"tiny \\\"model\\\"\",engine_type=\"unified\""));
        let l = "{model_name=\"tiny \\\"model\\\"\",engine_type=\"unified\"";
        assert_eq!(value(&text, &format!("sglang:num_requests_total{l}")), 2.0);
        assert_eq!(
            value(&text, &format!("sglang:num_aborted_requests_total{l}")),
            1.0
        );
        assert_eq!(
            value(&text, &format!("sglang:prompt_tokens_total{l}")),
            20.0
        );
        assert_eq!(value(&text, &format!("sglang:cached_tokens_total{l}")), 8.0);
        // One first token at 0.3 s: in the 0.4 bucket, not the 0.2 one.
        assert_eq!(
            value(
                &text,
                &format!("sglang:time_to_first_token_seconds_bucket{l},le=\"0.2\"}}")
            ),
            0.0
        );
        assert_eq!(
            value(
                &text,
                &format!("sglang:time_to_first_token_seconds_bucket{l},le=\"0.4\"}}")
            ),
            1.0
        );
        // Two tokens 20 ms after the first: two observations of 10 ms.
        assert_eq!(
            value(
                &text,
                &format!("sglang:inter_token_latency_seconds_count{l}")
            ),
            2.0
        );
        assert_eq!(
            value(
                &text,
                &format!("sglang:inter_token_latency_seconds_bucket{l},le=\"0.01\"}}")
            ),
            2.0
        );
        assert_eq!(
            value(
                &text,
                &format!("sglang:e2e_request_latency_seconds_bucket{l},le=\"+Inf\"}}")
            ),
            2.0
        );
        assert_eq!(
            value(
                &text,
                &format!("sglang:e2e_request_latency_seconds_bucket{l},le=\"1.0\"}}")
            ),
            1.0
        );
        assert!(m.lock().reqs.is_empty());
    }

    #[test]
    fn data_parallel_replicas_are_summed() {
        let m = Metrics::new("tiny");
        let t0 = Instant::now();
        let load = |run, used| EngineLoad {
            num_running_reqs: run,
            num_queue_reqs: 0,
            num_used_tokens: used,
            max_total_num_tokens: 100,
        };
        let stats = |gen| EngineStats {
            generated_tokens: gen,
            ..Default::default()
        };
        m.on_step_at(0, load(2, 50), &stats(10), t0);
        m.on_step_at(1, load(1, 0), &stats(30), t0);
        // A later step of replica 0 replaces only its own share.
        m.on_step_at(0, load(1, 20), &stats(10), t0);
        let text = m.render_at(t0);
        let l = "{model_name=\"tiny\",engine_type=\"unified\"}";
        assert_eq!(value(&text, &format!("sglang:num_running_reqs{l}")), 2.0);
        assert_eq!(value(&text, &format!("sglang:token_usage{l}")), 0.1);
        assert_eq!(m.lock().stats.generated_tokens, 40);
        // The same request id on two replicas is two requests.
        m.on_arrival_at(0, 7, t0);
        m.on_arrival_at(1, 7, t0);
        m.on_output_at(1, &out(7, 0, Some(FinishReason::Length(1))), t0);
        assert_eq!(m.lock().reqs.len(), 1);
        assert_eq!(m.lock().num_requests_total, 1);
    }

    #[test]
    fn gauges_and_throughput() {
        let m = Metrics::new("tiny");
        let t0 = Instant::now();
        let load = EngineLoad {
            num_running_reqs: 3,
            num_queue_reqs: 2,
            num_used_tokens: 128,
            max_total_num_tokens: 512,
        };
        let mut stats = EngineStats {
            cached_tokens: 30,
            prefill_tokens: 90,
            ..Default::default()
        };
        m.on_step(load, &stats, t0);
        stats.generated_tokens = 100;
        m.on_step(load, &stats, t0 + Duration::from_secs(2));
        let text = m.render_at(t0 + Duration::from_secs(2));
        let l = "{model_name=\"tiny\",engine_type=\"unified\"}";
        assert_eq!(value(&text, &format!("sglang:num_running_reqs{l}")), 3.0);
        assert_eq!(value(&text, &format!("sglang:num_queue_reqs{l}")), 2.0);
        assert_eq!(value(&text, &format!("sglang:token_usage{l}")), 0.25);
        assert_eq!(value(&text, &format!("sglang:cache_hit_rate{l}")), 0.25);
        assert_eq!(value(&text, &format!("sglang:gen_throughput{l}")), 50.0);
        // The sample at 0 s leaves the 5 s window; the one at 2 s is kept
        // as its start.
        stats.generated_tokens = 160;
        m.on_step(load, &stats, t0 + Duration::from_secs(9));
        let text = m.render_at(t0 + Duration::from_secs(10));
        let g = value(&text, &format!("sglang:gen_throughput{l}"));
        assert!((g - 7.5).abs() < 1e-9, "{g}");
    }
}
