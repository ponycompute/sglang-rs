//! The engine on its own thread, fed by HTTP handlers through a channel
//! (SGLang's scheduler process behind the tokenizer manager).

use std::collections::HashMap;
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::Arc;
use std::time::Instant;

use crate::metrics::Metrics;

use sglang_engine::{Engine, EngineStats, GenerateRequest, LoraInfo, RequestOutput};
use tokio::sync::{mpsc, oneshot};

/// Outputs of one HTTP request's sub-requests (`n` choices), tagged with
/// the choice index.
pub type OutputTx = mpsc::UnboundedSender<(usize, Result<RequestOutput, String>)>;
pub type OutputRx = mpsc::UnboundedReceiver<(usize, Result<RequestOutput, String>)>;

/// The loaded adapters after a LoRA command, or why it failed.
pub type LoraResult = Result<Vec<LoraInfo>, String>;

/// A LoRA adapter change.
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
    Submit(Vec<GenerateRequest>, OutputTx),
    Stats(oneshot::Sender<EngineStats>),
    Lora(LoraCmd, oneshot::Sender<LoraResult>),
    /// Opens (`true`) or closes a session's cache references.
    Session(String, bool),
}

/// A cloneable handle to the engine thread.
#[derive(Clone)]
pub struct EngineHandle {
    tx: Sender<Cmd>,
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
        let (tx, rx) = channel();
        std::thread::Builder::new()
            .name("sglang-engine".into())
            .spawn(move || run(build(), rx, metrics))?;
        Ok(EngineHandle { tx })
    }

    /// Queues requests; outputs arrive on the returned receiver tagged with
    /// each request's index. Dropping the receiver aborts them.
    pub fn submit(&self, reqs: Vec<GenerateRequest>) -> OutputRx {
        let (otx, orx) = mpsc::unbounded_channel();
        if self.tx.send(Cmd::Submit(reqs, otx.clone())).is_err() {
            let _ = otx.send((0, Err("the engine stopped".into())));
        }
        orx
    }

    /// Loads, unloads or lists LoRA adapters on the engine thread.
    pub async fn lora(&self, cmd: LoraCmd) -> LoraResult {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(Cmd::Lora(cmd, tx))
            .map_err(|_| "the engine stopped".to_string())?;
        rx.await.map_err(|_| "the engine stopped".to_string())?
    }

    /// Opens or closes session `id`'s KV references on the engine thread.
    pub fn session(&self, id: &str, open: bool) {
        let _ = self.tx.send(Cmd::Session(id.to_string(), open));
    }

    pub async fn stats(&self) -> Option<EngineStats> {
        let (tx, rx) = oneshot::channel();
        self.tx.send(Cmd::Stats(tx)).ok()?;
        rx.await.ok()
    }
}

fn run(mut engine: Engine, rx: Receiver<Cmd>, metrics: Option<Arc<Metrics>>) {
    let mut routes: HashMap<u64, (usize, OutputTx)> = HashMap::new();
    let record = |o: &RequestOutput| {
        if let Some(m) = &metrics {
            m.on_output(o, Instant::now());
        }
    };
    loop {
        if let Some(m) = &metrics {
            m.on_step(engine.load(), engine.stats(), Instant::now());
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
                Cmd::Submit(reqs, tx) => {
                    let mut added = Vec::new();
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
                                break;
                            }
                        }
                    }
                    for (rid, i) in added {
                        if let Some(m) = &metrics {
                            m.on_arrival(rid, Instant::now());
                        }
                        routes.insert(rid, (i, tx.clone()));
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
                    let _ = tx.send(engine.stats().clone());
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
            .filter(|(_, (_, tx))| tx.is_closed())
            .map(|(rid, _)| *rid)
            .collect();
        for rid in gone {
            routes.remove(&rid);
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
                    m.on_step(engine.load(), engine.stats(), Instant::now());
                }
                for o in outs {
                    record(&o);
                    let done = o.finish_reason.is_some();
                    let rid = o.rid;
                    if let Some((i, tx)) = routes.get(&rid) {
                        if tx.send((*i, Ok(o))).is_err() && !done {
                            if let Some(o) = engine.abort(rid) {
                                record(&o);
                            }
                            routes.remove(&rid);
                            continue;
                        }
                    }
                    if done {
                        routes.remove(&rid);
                    }
                }
            }
            Err(e) => {
                // A runner failure ends every request in flight.
                let rids: Vec<u64> = routes.keys().copied().collect();
                for rid in rids {
                    if let Some((i, tx)) = routes.remove(&rid) {
                        let _ = tx.send((i, Err(e.to_string())));
                    }
                    if let Some(o) = engine.abort(rid) {
                        record(&o);
                    }
                }
            }
        }
    }
}
