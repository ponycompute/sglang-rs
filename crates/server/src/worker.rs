//! The engine on its own thread, fed by HTTP handlers through a channel
//! (SGLang's scheduler process behind the tokenizer manager).

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::metrics::{sum_ranks, Metrics};

use sglang_engine::{Engine, EngineLoad, EngineStats, GenerateRequest, LoraInfo, RequestOutput};
use tokio::sync::{mpsc, oneshot};

/// Outputs of one HTTP request's sub-requests (`n` choices), tagged with
/// the choice index.
pub type OutputTx = mpsc::UnboundedSender<(usize, Result<RequestOutput, String>)>;
pub type OutputRx = mpsc::UnboundedReceiver<(usize, Result<RequestOutput, String>)>;

/// The loaded adapters after a LoRA command, or why it failed.
pub type LoraResult = Result<Vec<LoraInfo>, String>;

/// A LoRA adapter change.
#[derive(Clone)]
pub enum LoraCmd {
    Load {
        name: String,
        path: String,
        pinned: bool,
    },
    Unload {
        name: String,
    },
    List,
}

enum Cmd {
    /// Requests, where their outputs go, and each one's routed token count
    /// (released from the replica's load as it finishes).
    Submit(Vec<GenerateRequest>, OutputTx, Vec<usize>),
    Stats(oneshot::Sender<(EngineLoad, EngineStats)>),
    Lora(LoraCmd, oneshot::Sender<LoraResult>),
    /// Opens (`true`) or closes a session's cache references.
    Session(String, bool),
}

/// How requests are spread over data-parallel replicas (SGLang's
/// `--load-balance-method`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LoadBalanceMethod {
    /// In turn.
    #[default]
    RoundRobin,
    /// To the replica with the fewest unfinished requests.
    TotalRequests,
    /// To the replica with the fewest unfinished prompt tokens (fewest
    /// requests breaks ties).
    TotalTokens,
}

impl LoadBalanceMethod {
    /// Parses a `--load-balance-method` value. `auto` is round robin, as in
    /// SGLang without PD disaggregation.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "auto" | "round_robin" => Ok(Self::RoundRobin),
            "total_requests" => Ok(Self::TotalRequests),
            "total_tokens" => Ok(Self::TotalTokens),
            "follow_bootstrap_room" => {
                Err("follow_bootstrap_room needs PD disaggregation, which is not ported".into())
            }
            other => Err(format!("invalid load balance method: {other}")),
        }
    }
}

/// A replica's unfinished requests and prompt tokens, as routed.
#[derive(Default)]
struct ReplicaLoad {
    reqs: AtomicUsize,
    tokens: AtomicUsize,
}

impl ReplicaLoad {
    fn release(&self, tokens: usize) {
        self.reqs.fetch_sub(1, Ordering::Relaxed);
        self.tokens.fetch_sub(tokens, Ordering::Relaxed);
    }
}

/// SGLang's data-parallel controller: picks a replica per HTTP request.
struct Router {
    method: LoadBalanceMethod,
    next: AtomicUsize,
    loads: Vec<Arc<ReplicaLoad>>,
    pick: Mutex<()>,
}

impl Router {
    /// The replica for `reqs` (the sub-requests of one HTTP request run
    /// together, so parallel samples share their prompt's cache).
    /// `routed_dp_rank` wins, then a session's own replica (its cache
    /// references live there), then the balancing method.
    fn route(&self, reqs: &[GenerateRequest]) -> Result<usize, String> {
        let n = self.loads.len();
        let tokens: usize = reqs.iter().map(|r| r.input_ids.len()).sum();
        let first = reqs.first();
        // Pick and charge under one lock, so two handlers racing don't both
        // see the same replica as the emptiest.
        let _g = self.pick.lock().unwrap_or_else(|e| e.into_inner());
        let i = if let Some(r) = first.and_then(|r| r.routed_dp_rank) {
            usize::try_from(r)
                .ok()
                .filter(|&r| r < n)
                .ok_or_else(|| format!("DP rank {r} is not active."))?
        } else if let Some(id) = first.and_then(|r| r.session_id.as_deref()) {
            session_rank(id, n)
        } else {
            match self.method {
                LoadBalanceMethod::RoundRobin => self.next.fetch_add(1, Ordering::Relaxed) % n,
                m => (0..n)
                    .min_by_key(|&i| {
                        let l = &self.loads[i];
                        let r = l.reqs.load(Ordering::Relaxed);
                        let t = l.tokens.load(Ordering::Relaxed);
                        if m == LoadBalanceMethod::TotalRequests {
                            (r, 0)
                        } else {
                            (t, r)
                        }
                    })
                    .unwrap_or(0),
            }
        };
        self.charge(i, reqs.len(), tokens);
        Ok(i)
    }

    fn charge(&self, i: usize, reqs: usize, tokens: usize) {
        self.loads[i].reqs.fetch_add(reqs, Ordering::Relaxed);
        self.loads[i].tokens.fetch_add(tokens, Ordering::Relaxed);
    }
}

/// The replica a session's turns run on.
fn session_rank(id: &str, n: usize) -> usize {
    // FNV-1a: stable across runs, unlike the std hasher.
    let mut h: u64 = 0xcbf29ce484222325;
    for b in id.bytes() {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    (h % n as u64) as usize
}

/// A cloneable handle to the engine thread, or to several data-parallel
/// replicas behind a router (SGLang's `--dp-size`).
#[derive(Clone)]
pub struct EngineHandle {
    replicas: Arc<[Sender<Cmd>]>,
    router: Arc<Router>,
}

impl EngineHandle {
    /// Starts the engine thread. The engine is built on that thread.
    pub fn spawn<F>(build: F) -> std::io::Result<Self>
    where
        F: FnOnce() -> Engine + Send + 'static,
    {
        Self::spawn_with_metrics(build, None)
    }

    /// Like [`spawn`](Self::spawn), recording into `metrics`.
    pub fn spawn_with_metrics<F>(build: F, metrics: Option<Arc<Metrics>>) -> std::io::Result<Self>
    where
        F: FnOnce() -> Engine + Send + 'static,
    {
        let mut build = Some(build);
        Self::spawn_replicas(
            1,
            LoadBalanceMethod::RoundRobin,
            move |_| build.take().expect("one replica")(),
            metrics,
        )
    }

    /// Starts `dp_size` engine threads, each building its own engine with
    /// `build(rank)` (each replica holds the whole model, as SGLang's DP
    /// workers do), and routes requests over them with `method`.
    pub fn spawn_replicas<F>(
        dp_size: usize,
        method: LoadBalanceMethod,
        build: F,
        metrics: Option<Arc<Metrics>>,
    ) -> std::io::Result<Self>
    where
        F: FnMut(usize) -> Engine + Send + 'static,
    {
        let dp_size = dp_size.max(1);
        let build = Arc::new(Mutex::new(build));
        let mut replicas = Vec::with_capacity(dp_size);
        let mut loads = Vec::with_capacity(dp_size);
        for rank in 0..dp_size {
            let (tx, rx) = channel();
            let load = Arc::new(ReplicaLoad::default());
            let (b, l, m) = (build.clone(), load.clone(), metrics.clone());
            let name = if dp_size == 1 {
                "sglang-engine".to_string()
            } else {
                format!("sglang-engine-dp{rank}")
            };
            std::thread::Builder::new().name(name).spawn(move || {
                let engine = (b.lock().unwrap_or_else(|e| e.into_inner()))(rank);
                drop(b);
                run(engine, rx, rank, l, m)
            })?;
            replicas.push(tx);
            loads.push(load);
        }
        Ok(EngineHandle {
            replicas: replicas.into(),
            router: Arc::new(Router {
                method,
                next: AtomicUsize::new(0),
                loads,
                pick: Mutex::new(()),
            }),
        })
    }

    /// The number of data-parallel replicas.
    pub fn dp_size(&self) -> usize {
        self.replicas.len()
    }

    /// Queues requests; outputs arrive on the returned receiver tagged with
    /// each request's index. Dropping the receiver aborts them.
    pub fn submit(&self, reqs: Vec<GenerateRequest>) -> OutputRx {
        let (otx, orx) = mpsc::unbounded_channel();
        let rank = match self.router.route(&reqs) {
            Ok(r) => r,
            Err(e) => {
                let _ = otx.send((0, Err(e)));
                return orx;
            }
        };
        let tokens = reqs.iter().map(|r| r.input_ids.len()).collect();
        if self.replicas[rank]
            .send(Cmd::Submit(reqs, otx.clone(), tokens))
            .is_err()
        {
            let _ = otx.send((0, Err("the engine stopped".into())));
        }
        orx
    }

    /// Loads, unloads or lists LoRA adapters on every replica. The first
    /// failure is returned; otherwise the first replica's adapters.
    pub async fn lora(&self, cmd: LoraCmd) -> LoraResult {
        let mut rxs = Vec::new();
        for tx in self.replicas.iter() {
            let (otx, orx) = oneshot::channel();
            tx.send(Cmd::Lora(cmd.clone(), otx))
                .map_err(|_| "the engine stopped".to_string())?;
            rxs.push(orx);
        }
        let mut first = None;
        for rx in rxs {
            let r = rx.await.map_err(|_| "the engine stopped".to_string())?;
            let r = r?;
            first.get_or_insert(r);
        }
        first.ok_or_else(|| "the engine stopped".to_string())
    }

    /// Opens or closes session `id`'s KV references on its replica.
    pub fn session(&self, id: &str, open: bool) {
        let rank = session_rank(id, self.replicas.len());
        let _ = self.replicas[rank].send(Cmd::Session(id.to_string(), open));
    }

    /// The counters, summed over replicas.
    pub async fn stats(&self) -> Option<EngineStats> {
        self.load_and_stats().await.map(|(_, s)| s)
    }

    /// The gauges and counters, summed over replicas.
    pub async fn load_and_stats(&self) -> Option<(EngineLoad, EngineStats)> {
        let mut all = Vec::new();
        for tx in self.replicas.iter() {
            let (otx, orx) = oneshot::channel();
            tx.send(Cmd::Stats(otx)).ok()?;
            all.push(orx.await.ok()?);
        }
        Some(sum_ranks(&all))
    }
}

/// A request on this replica: its index in the HTTP request, where its
/// outputs go, and its routed token count.
struct Route {
    index: usize,
    tx: OutputTx,
    tokens: usize,
}

fn run(
    mut engine: Engine,
    rx: Receiver<Cmd>,
    rank: usize,
    load: Arc<ReplicaLoad>,
    metrics: Option<Arc<Metrics>>,
) {
    let mut routes: HashMap<u64, Route> = HashMap::new();
    let record = |o: &RequestOutput| {
        if let Some(m) = &metrics {
            m.on_output_at(rank, o, Instant::now());
        }
    };
    let unroute = |routes: &mut HashMap<u64, Route>, rid: u64| {
        let r = routes.remove(&rid);
        if let Some(r) = &r {
            load.release(r.tokens);
        }
        r
    };
    loop {
        if let Some(m) = &metrics {
            m.on_step_at(rank, engine.load(), engine.stats(), Instant::now());
        }
        // Block when idle; otherwise take whatever arrived since the last step.
        let mut cmds = Vec::new();
        if !engine.has_work() {
            match rx.recv() {
                Ok(c) => cmds.push(c),
                Err(_) => return,
            }
        }
        loop {
            match rx.try_recv() {
                Ok(c) => cmds.push(c),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    if !engine.has_work() {
                        return;
                    }
                    break;
                }
            }
        }
        for c in cmds {
            match c {
                Cmd::Submit(reqs, tx, tokens) => {
                    let mut added = Vec::new();
                    let mut failed = false;
                    for (i, r) in reqs.into_iter().enumerate() {
                        match engine.add_request(r) {
                            Ok(rid) => added.push((rid, i)),
                            Err(e) => {
                                // One bad choice fails the whole request.
                                for (rid, _) in added.drain(..) {
                                    if let Some(o) = engine.abort(rid) {
                                        record(&o);
                                    }
                                }
                                let _ = tx.send((i, Err(e.to_string())));
                                failed = true;
                                break;
                            }
                        }
                    }
                    if failed {
                        for t in tokens {
                            load.release(t);
                        }
                        continue;
                    }
                    for (rid, i) in added {
                        if let Some(m) = &metrics {
                            m.on_arrival_at(rank, rid, Instant::now());
                        }
                        let route = Route {
                            index: i,
                            tx: tx.clone(),
                            tokens: tokens.get(i).copied().unwrap_or(0),
                        };
                        routes.insert(rid, route);
                    }
                }
                Cmd::Session(id, open) => {
                    if open {
                        engine.open_session(&id);
                    } else {
                        engine.close_session(&id);
                    }
                }
                Cmd::Stats(tx) => {
                    let _ = tx.send((engine.load(), engine.stats().clone()));
                }
                Cmd::Lora(cmd, tx) => {
                    let r = match cmd {
                        LoraCmd::Load { name, path, pinned } => {
                            engine.load_lora(&name, &path, pinned)
                        }
                        LoraCmd::Unload { name } => engine.unload_lora(&name),
                        LoraCmd::List => Ok(()),
                    };
                    let _ = tx.send(r.map(|()| engine.loaded_loras()).map_err(|e| e.to_string()));
                }
            }
        }
        // Abort requests whose client went away.
        let gone: Vec<u64> = routes
            .iter()
            .filter(|(_, r)| r.tx.is_closed())
            .map(|(rid, _)| *rid)
            .collect();
        for rid in gone {
            unroute(&mut routes, rid);
            if let Some(o) = engine.abort(rid) {
                record(&o);
            }
        }
        if !engine.has_work() {
            continue;
        }
        match engine.step() {
            Ok(outs) => {
                // Gauges first, so a client that has its answer sees them.
                if let Some(m) = &metrics {
                    m.on_step_at(rank, engine.load(), engine.stats(), Instant::now());
                }
                for o in outs {
                    record(&o);
                    let done = o.finish_reason.is_some();
                    let rid = o.rid;
                    if let Some(r) = routes.get(&rid) {
                        if r.tx.send((r.index, Ok(o))).is_err() && !done {
                            if let Some(o) = engine.abort(rid) {
                                record(&o);
                            }
                            unroute(&mut routes, rid);
                            continue;
                        }
                    }
                    if done {
                        unroute(&mut routes, rid);
                    }
                }
            }
            Err(e) => {
                // A runner failure ends every request in flight.
                let rids: Vec<u64> = routes.keys().copied().collect();
                for rid in rids {
                    if let Some(r) = unroute(&mut routes, rid) {
                        let _ = r.tx.send((r.index, Err(e.to_string())));
                    }
                    if let Some(o) = engine.abort(rid) {
                        record(&o);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn router(n: usize, method: LoadBalanceMethod) -> Router {
        Router {
            method,
            next: AtomicUsize::new(0),
            loads: (0..n).map(|_| Arc::new(ReplicaLoad::default())).collect(),
            pick: Mutex::new(()),
        }
    }

    fn req(tokens: usize) -> GenerateRequest {
        GenerateRequest {
            input_ids: vec![1; tokens],
            ..Default::default()
        }
    }

    fn held(r: &Router) -> Vec<(usize, usize)> {
        r.loads
            .iter()
            .map(|l| {
                (
                    l.reqs.load(Ordering::Relaxed),
                    l.tokens.load(Ordering::Relaxed),
                )
            })
            .collect()
    }

    #[test]
    fn methods_parse_like_sglang() {
        assert_eq!(
            LoadBalanceMethod::parse("auto"),
            Ok(LoadBalanceMethod::RoundRobin)
        );
        assert_eq!(
            LoadBalanceMethod::parse("total_tokens"),
            Ok(LoadBalanceMethod::TotalTokens)
        );
        assert!(LoadBalanceMethod::parse("follow_bootstrap_room").is_err());
        assert!(LoadBalanceMethod::parse("random").is_err());
    }

    #[test]
    fn round_robin_takes_turns_and_charges_each_pick() {
        let r = router(3, LoadBalanceMethod::RoundRobin);
        let picks: Vec<usize> = (0..5).map(|_| r.route(&[req(2)]).unwrap()).collect();
        assert_eq!(picks, vec![0, 1, 2, 0, 1]);
        assert_eq!(held(&r), vec![(2, 4), (2, 4), (1, 2)]);
    }

    #[test]
    fn total_requests_picks_the_replica_with_fewest_unfinished() {
        let r = router(2, LoadBalanceMethod::TotalRequests);
        // One HTTP request with n = 3 choices goes to one replica.
        assert_eq!(r.route(&[req(1), req(1), req(1)]).unwrap(), 0);
        assert_eq!(r.route(&[req(1)]).unwrap(), 1);
        assert_eq!(r.route(&[req(1)]).unwrap(), 1);
        assert_eq!(r.route(&[req(1)]).unwrap(), 1);
        assert_eq!(held(&r), vec![(3, 3), (3, 3)]);
        // Finishing work on replica 0 makes it the pick again.
        r.loads[0].release(1);
        assert_eq!(r.route(&[req(1)]).unwrap(), 0);
    }

    #[test]
    fn total_tokens_picks_the_lightest_prompt_load() {
        let r = router(2, LoadBalanceMethod::TotalTokens);
        assert_eq!(r.route(&[req(100)]).unwrap(), 0);
        assert_eq!(r.route(&[req(10)]).unwrap(), 1);
        assert_eq!(r.route(&[req(10)]).unwrap(), 1);
        assert_eq!(r.route(&[req(10)]).unwrap(), 1);
        assert_eq!(held(&r), vec![(1, 100), (3, 30)]);
        r.loads[0].release(100);
        // Tokens tie at 0 vs 30 → replica 0.
        assert_eq!(r.route(&[req(5)]).unwrap(), 0);
    }

    #[test]
    fn routed_rank_and_sessions_override_the_method() {
        let r = router(4, LoadBalanceMethod::RoundRobin);
        let mut q = req(1);
        q.routed_dp_rank = Some(3);
        assert_eq!(r.route(&[q.clone()]).unwrap(), 3);
        q.routed_dp_rank = Some(4);
        assert_eq!(
            r.route(&[q.clone()]).unwrap_err(),
            "DP rank 4 is not active."
        );
        q.routed_dp_rank = Some(-1);
        assert!(r.route(&[q]).is_err());
        // The round-robin turn was not used by routed requests.
        assert_eq!(r.route(&[req(1)]).unwrap(), 0);
        let mut s = req(1);
        s.session_id = Some("chat-42".into());
        let home = session_rank("chat-42", 4);
        for _ in 0..3 {
            assert_eq!(r.route(&[s.clone()]).unwrap(), home);
        }
    }
}
