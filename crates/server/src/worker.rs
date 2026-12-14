//! The engine on its own thread, fed by HTTP handlers through a channel
//! (SGLang's scheduler process behind the tokenizer manager).

use std::collections::HashMap;
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};

use sglang_engine::{Engine, EngineStats, GenerateRequest, RequestOutput};
use tokio::sync::{mpsc, oneshot};

/// Outputs of one HTTP request's sub-requests (`n` choices), tagged with
/// the choice index.
pub type OutputTx = mpsc::UnboundedSender<(usize, Result<RequestOutput, String>)>;
pub type OutputRx = mpsc::UnboundedReceiver<(usize, Result<RequestOutput, String>)>;

enum Cmd {
    Submit(Vec<GenerateRequest>, OutputTx),
    Stats(oneshot::Sender<EngineStats>),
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
        let (tx, rx) = channel();
        std::thread::Builder::new()
            .name("sglang-engine".into())
            .spawn(move || run(build(), rx))?;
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

    pub async fn stats(&self) -> Option<EngineStats> {
        let (tx, rx) = oneshot::channel();
        self.tx.send(Cmd::Stats(tx)).ok()?;
        rx.await.ok()
    }
}

fn run(mut engine: Engine, rx: Receiver<Cmd>) {
    let mut routes: HashMap<u64, (usize, OutputTx)> = HashMap::new();
    loop {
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
                                    engine.abort(rid);
                                }
                                let _ = tx.send((i, Err(e.to_string())));
                                break;
                            }
                        }
                    }
                    for (rid, i) in added {
                        routes.insert(rid, (i, tx.clone()));
                    }
                }
                Cmd::Stats(tx) => {
                    let _ = tx.send(engine.stats().clone());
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
            engine.abort(rid);
        }
        if !engine.has_work() {
            continue;
        }
        match engine.step() {
            Ok(outs) => {
                for o in outs {
                    let done = o.finish_reason.is_some();
                    let rid = o.rid;
                    if let Some((i, tx)) = routes.get(&rid) {
                        if tx.send((*i, Ok(o))).is_err() && !done {
                            engine.abort(rid);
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
                    engine.abort(rid);
                }
            }
        }
    }
}
