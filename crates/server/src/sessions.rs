//! Multi-turn sessions (SGLang's `SessionController`): `/open_session`,
//! `/close_session` and the `session_params` of `/generate`.
//!
//! A session keeps each turn's tokens, so the next request sends only what
//! it adds and continues from an earlier turn's prompt and output. A
//! non-streaming session keeps every turn by its rid and may branch from
//! any of them; a streaming session (`--enable-streaming-session`) runs one
//! turn at a time, continues from its latest turn and forks with a negative
//! offset.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::Value;

use crate::compat::AnyJson;
use crate::{AppError, Result, ServerState};

/// Finished turns a streaming session can still be forked from (SGLang's
/// `MAX_FORKABLE_TURNS`).
const MAX_FORKABLE_TURNS: usize = 1024;

/// `session_params` of a `/generate` request.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct SessionParams {
    pub id: Option<String>,
    pub rid: Option<String>,
    pub offset: Option<i64>,
    pub replace: Option<bool>,
    pub drop_previous_output: Option<bool>,
    pub share_history: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct OpenBody {
    #[allow(dead_code)]
    capacity_of_str_len: i64,
    session_id: Option<String>,
    streaming: Option<bool>,
    timeout: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct CloseBody {
    session_id: String,
}

/// One turn of a non-streaming session.
struct Turn {
    input: Vec<u32>,
    output: Vec<u32>,
    finished: bool,
}

struct Session {
    streaming: bool,
    timeout: Option<f64>,
    last_active: Instant,
    /// Non-streaming: every turn by rid.
    turns: HashMap<String, Turn>,
    /// Streaming: the latest finished turn's rid, prompt and output.
    latest: Option<(String, Vec<u32>, Vec<u32>)>,
    /// Streaming: where each finished turn's output starts and ends in the
    /// session's tokens, oldest first.
    turn_outputs: VecDeque<(String, (usize, usize))>,
    inflight: bool,
    close_on_finish: bool,
}

impl Session {
    fn timed_out(&self, now: Instant) -> bool {
        self.timeout
            .is_some_and(|t| now.duration_since(self.last_active).as_secs_f64() > t)
    }
}

/// A random 32-hex-digit id (SGLang uses `uuid4().hex`).
pub(crate) fn new_session_id() -> String {
    use std::hash::BuildHasher;
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    let a = std::collections::hash_map::RandomState::new().hash_one(t);
    let b = std::collections::hash_map::RandomState::new().hash_one(a);
    format!("{a:016x}{b:016x}")
}

/// Every open session.
#[derive(Default)]
pub struct Sessions {
    map: Mutex<HashMap<String, Session>>,
}

/// What a session request runs: its full prompt, and how its turn is
/// recorded when it ends.
pub struct Plan {
    pub input_ids: Vec<u32>,
    /// The session whose radix references the turn tags (non-streaming
    /// turns only, as in SGLang).
    pub radix_session: Option<String>,
    pub guard: Option<TurnGuard>,
}

/// Records a session turn when its request ends; dropped before
/// [`finish`](TurnGuard::finish) (an error or a disconnect), it records
/// the turn as aborted.
pub struct TurnGuard {
    state: Arc<ServerState>,
    session: String,
    rid: String,
    input: Vec<u32>,
    pub output: Vec<u32>,
    done: bool,
}

impl TurnGuard {
    pub fn finish(mut self, ok: bool) {
        self.done = true;
        let output = std::mem::take(&mut self.output);
        let input = std::mem::take(&mut self.input);
        self.state
            .sessions
            .end_turn(&self.state, &self.session, &self.rid, input, output, ok);
    }
}

impl Drop for TurnGuard {
    fn drop(&mut self) {
        if !self.done {
            let output = std::mem::take(&mut self.output);
            let input = std::mem::take(&mut self.input);
            self.state.sessions.end_turn(
                &self.state,
                &self.session,
                &self.rid,
                input,
                output,
                false,
            );
        }
    }
}

impl Sessions {
    /// Closes timed-out sessions (SGLang's `maybe_reap`).
    fn reap(&self, s: &ServerState, map: &mut HashMap<String, Session>) {
        let now = Instant::now();
        let gone: Vec<String> = map
            .iter()
            .filter(|(_, x)| !x.inflight && (x.close_on_finish || x.timed_out(now)))
            .map(|(k, _)| k.clone())
            .collect();
        for id in gone {
            map.remove(&id);
            s.engine.session(&id, false);
        }
    }

    fn open(
        &self,
        s: &ServerState,
        id: Option<String>,
        streaming: bool,
        timeout: Option<f64>,
    ) -> Option<String> {
        let mut map = self.map.lock().unwrap();
        self.reap(s, &mut map);
        let id = match id {
            None => new_session_id(),
            Some(id) if map.contains_key(&id) => return None,
            Some(id) => id,
        };
        map.insert(
            id.clone(),
            Session {
                streaming,
                timeout,
                last_active: Instant::now(),
                turns: HashMap::new(),
                latest: None,
                turn_outputs: VecDeque::new(),
                inflight: false,
                close_on_finish: false,
            },
        );
        s.engine.session(&id, true);
        Some(id)
    }

    fn close(&self, s: &ServerState, id: &str) {
        let mut map = self.map.lock().unwrap();
        let Some(x) = map.get_mut(id) else {
            return;
        };
        if x.inflight {
            // The running turn still reads the session: close it when the
            // turn ends.
            x.close_on_finish = true;
            return;
        }
        map.remove(id);
        s.engine.session(id, false);
    }

    /// Builds session request `rid`'s prompt from its session's history
    /// (SGLang's `Session.create_req`). `new` is what the request adds;
    /// `bos` is stripped from its front when history comes first.
    pub fn begin(
        &self,
        state: &Arc<ServerState>,
        p: &SessionParams,
        rid: &str,
        mut new: Vec<u32>,
        bos: Option<u32>,
    ) -> Result<Plan> {
        let id = p.id.clone().expect("caller checked the session id");
        let mut map = self.map.lock().unwrap();
        self.reap(state, &mut map);
        let Some(x) = map.get_mut(&id) else {
            return Err(AppError::bad(format!(
                "Invalid request: session id {id} does not exist"
            )));
        };
        if x.close_on_finish {
            return Err(AppError::bad(format!(
                "Invalid request: close was requested for session {id}"
            )));
        }
        let offset = p.offset.unwrap_or(0);
        let drop_output = p.drop_previous_output.unwrap_or(false);
        let strip_bos = |new: &mut Vec<u32>| {
            if bos.is_some() && new.first().copied() == bos {
                new.remove(0);
            }
        };
        if p.replace.unwrap_or(false) {
            return Err(AppError::bad(
                "Session replace is not supported. To branch from a turn, append with its rid; \
                 to stop a running turn first, abort it.",
            ));
        }
        if x.streaming && offset < 0 {
            // A fork: a sessionless request that continues from a finished
            // turn, cut `-offset` tokens before its output's end.
            if drop_output || p.share_history.unwrap_or(false) {
                return Err(AppError::bad(
                    "A fork takes only a session's id, rid and offset.",
                ));
            }
            let Some((latest_rid, latest_in, latest_out)) = &x.latest else {
                return Err(AppError::bad("Session has no finished turn to fork from."));
            };
            let want = p.rid.clone().unwrap_or_else(|| latest_rid.clone());
            let Some((_, (start, end))) = x.turn_outputs.iter().find(|(r, _)| *r == want) else {
                return Err(AppError::bad(format!(
                    "Session has no finished turn {} to fork from.",
                    p.rid.as_deref().unwrap_or("None")
                )));
            };
            let cut = *end as i64 + offset;
            if cut < *start as i64 {
                return Err(AppError::bad(format!(
                    "A fork's offset drops tokens of its turn's output: offset {offset} is not \
                     in [-{}, -1].",
                    end - start
                )));
            }
            strip_bos(&mut new);
            let cut = cut as usize;
            let mut input: Vec<u32> = latest_in
                .iter()
                .chain(latest_out)
                .copied()
                .take(cut)
                .collect();
            input.extend(new);
            x.last_active = Instant::now();
            return Ok(Plan {
                input_ids: input,
                radix_session: None,
                guard: None,
            });
        }
        if p.share_history.unwrap_or(false) && !x.streaming {
            return Err(AppError::bad(
                "Only a streaming session shares its history.",
            ));
        }
        let mut history: Option<(Vec<u32>, Vec<u32>)> = None;
        if x.streaming {
            if x.inflight {
                return Err(AppError::bad(
                    "Streaming session already has an active request.",
                ));
            }
            if drop_output {
                return Err(AppError::bad(
                    "Streaming sessions do not support drop_previous_output.",
                ));
            }
            if offset != 0 {
                return Err(AppError::bad(
                    "Streaming sessions do not support a positive offset; a negative one forks \
                     the session.",
                ));
            }
            history = x.latest.as_ref().map(|(_, i, o)| (i.clone(), o.clone()));
        } else if let Some(r) = &p.rid {
            let Some(t) = x.turns.get(r) else {
                return Err(AppError::bad("Invalid request session id"));
            };
            if !t.finished {
                return Err(AppError::bad(
                    "Session request is appending to a request that hasn't finished.",
                ));
            }
            history = Some((t.input.clone(), t.output.clone()));
        }
        let input = match history {
            None => new,
            Some((origin, out)) => {
                strip_bos(&mut new);
                let mut ids = origin;
                if !drop_output {
                    ids.extend(out);
                }
                if offset != 0 {
                    // Python slicing: a negative offset counts from the end.
                    let n = ids.len() as i64;
                    let cut = if offset < 0 {
                        (n + offset).max(0)
                    } else {
                        offset.min(n)
                    };
                    ids.truncate(cut as usize);
                }
                ids.extend(new);
                ids
            }
        };
        if input.is_empty() {
            return Err(AppError::bad(
                "A session request must contain input tokens after restoring history.",
            ));
        }
        x.last_active = Instant::now();
        if x.streaming {
            x.inflight = true;
        } else {
            x.turns.insert(
                rid.to_string(),
                Turn {
                    input: input.clone(),
                    output: Vec::new(),
                    finished: false,
                },
            );
        }
        let streaming = x.streaming;
        Ok(Plan {
            input_ids: input.clone(),
            radix_session: (!streaming).then(|| id.clone()),
            guard: Some(TurnGuard {
                state: state.clone(),
                session: id,
                rid: rid.to_string(),
                input,
                output: Vec::new(),
                done: false,
            }),
        })
    }

    /// Records turn `rid`'s output (SGLang's `finish_req`, or `abort_req`
    /// when `ok` is false: a streaming session keeps its previous turn).
    fn end_turn(
        &self,
        s: &ServerState,
        id: &str,
        rid: &str,
        input: Vec<u32>,
        output: Vec<u32>,
        ok: bool,
    ) {
        let mut map = self.map.lock().unwrap();
        let Some(x) = map.get_mut(id) else {
            return;
        };
        if x.streaming {
            x.inflight = false;
            if ok {
                let start = input.len();
                let end = start + output.len();
                x.turn_outputs.push_back((rid.to_string(), (start, end)));
                if x.turn_outputs.len() > MAX_FORKABLE_TURNS {
                    x.turn_outputs.pop_front();
                }
                x.latest = Some((rid.to_string(), input, output));
            }
            if x.close_on_finish {
                map.remove(id);
                s.engine.session(id, false);
            }
        } else if let Some(t) = x.turns.get_mut(rid) {
            // An aborted non-streaming turn still counts as finished, with
            // whatever it produced.
            t.output = output;
            t.finished = true;
        }
    }
}

/// `GET/POST /open_session`: returns the session id as a JSON string.
pub(crate) async fn open_session(
    State(s): State<Arc<ServerState>>,
    AnyJson(body): AnyJson,
) -> Response {
    open_inner(s, body)
        .await
        .unwrap_or_else(crate::native_error)
}

async fn open_inner(s: Arc<ServerState>, body: Value) -> Result<Response> {
    let b: OpenBody = serde_json::from_value(body)
        .map_err(|e| AppError(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()))?;
    let streaming = b.streaming.unwrap_or(false);
    if streaming && !s.enable_streaming_session {
        return Err(AppError::bad(
            "Streaming sessions are disabled. Please relaunch with --enable-streaming-session.",
        ));
    }
    match s.sessions.open(&s, b.session_id, streaming, b.timeout) {
        Some(id) => Ok(axum::Json(Value::String(id)).into_response()),
        None => Err(AppError::bad(
            "Failed to open the session. Check if a session with the same id is still open.",
        )),
    }
}

/// `GET/POST /close_session`: an empty 200 (closing an unknown id too).
pub(crate) async fn close_session(
    State(s): State<Arc<ServerState>>,
    AnyJson(body): AnyJson,
) -> Response {
    close_inner(s, body)
        .await
        .unwrap_or_else(crate::native_error)
}

async fn close_inner(s: Arc<ServerState>, body: Value) -> Result<Response> {
    let b: CloseBody = serde_json::from_value(body)
        .map_err(|e| AppError(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()))?;
    s.sessions.close(&s, &b.session_id);
    if !s.sessions.map.lock().unwrap().contains_key(&b.session_id) {
        // A session id used only as a top-level `session_id` (no open) has
        // radix references too.
        s.engine.session(&b.session_id, false);
    }
    Ok(StatusCode::OK.into_response())
}
