"""Runs SGLang's Ergo chat encoding (`serving_ergo.encode_messages`,
`joined_assistant_indices`) and token-id output parser (`ErgoOutputParser`)
on the test tokenizer `crates/tokenizer/tests/data/sentencepiece/
ergo_bpe.model` and writes what they return to expected/ergo.json. Each
parser case is run whole and fed in chunks of 1, 3 and 7 token ids, ending
the way SGLang's serving code does (`finish` with the last chunk and the
finish reason). See parity/README.md.

  SGLANG_PYTHON=/path/to/sglang/python venv/bin/python parity/ergo.py
"""
import importlib, json, os, sys, types, warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stubs  # noqa: E402,F401


def _stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m


# serving_ergo imports these for the adapter methods, which are not run here.
_stub("sglang.srt.entrypoints.openai.protocol", FunctionResponse=dict, ToolCall=dict)
_stub("sglang.srt.function_call.core_types", ToolCallItem=dict)
_stub("sglang.srt.runtime_context", get_serving=lambda: None)
se = importlib.import_module("sglang.srt.entrypoints.openai.serving_ergo")
from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer  # noqa: E402

MODELS = os.path.join(HERE, "..", "crates", "tokenizer", "tests", "data", "sentencepiece")
STEPS = [1, 3, 7]

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}
SEARCH = {"type": "function", "function": {"name": "search", "description": None,
                                           "parameters": None}}
NO_TYPE = {"type": "function", "function": {
    "name": "lookup", "parameters": {"properties": {"q": {"type": "string"}}}}}
TYPE_ONLY = {"type": "function", "function": {
    "name": "ping", "parameters": {"description": "x", "type": "object", "strict": True}}}
BAD_PARAMS = {"type": "function", "function": {"name": "bad", "parameters": [1, 2]}}


def tc(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}


def encode_cases():
    u = {"role": "user", "content": "What is the weather in Paris?"}
    a_calls = {"role": "assistant", "content": "", "reasoning_content": "Need the tool.",
               "tool_calls": [tc("c1", "get_weather", '{"city": "Paris"}'),
                              tc("c2", "search", {"q": "Paris weather", "n": 3, "x": 1.0})]}
    r1 = {"role": "tool", "tool_call_id": "c1", "content": "18C"}
    r2 = {"role": "tool", "tool_call_id": "c2", "content": [{"type": "text", "text": "sunny"}, "!"]}
    cases = [
        ("user only", [u], {}),
        ("empty conversation", [], {}),
        ("system and user", [{"role": "system", "content": "Be brief."}, u], {}),
        ("no thinking", [u], {"thinking": False}),
        ("developer with tools", [{"role": "developer", "content": "Dev"}, u],
         {"tools": [WEATHER, SEARCH]}),
        ("tools on the default system prompt", [u], {"tools": [WEATHER, NO_TYPE, TYPE_ONLY]}),
        ("tools on a later system message", [u, {"role": "system", "content": "S2"}],
         {"tools": [SEARCH]}),
        ("bad tool parameters", [u], {"tools": [BAD_PARAMS]}),
        ("tool round trip", [u, a_calls, r1, r2], {"tools": [WEATHER, SEARCH]}),
        ("tool results reordered by id", [u, a_calls, r2, r1], {}),
        ("tool results without ids", [u, a_calls, {"role": "tool", "content": "a"},
                                      {"role": "function", "content": "b"}], {}),
        ("too few results", [u, a_calls, r1], {}),
        ("some ids missing", [u, a_calls, r1, {"role": "tool", "content": "b"}], {}),
        ("id mismatch", [u, a_calls, r1, {"role": "tool", "tool_call_id": "zz", "content": "b"}], {}),
        ("duplicate call ids", [u, {**a_calls, "tool_calls": [tc("c1", "a", {}), tc("c1", "b", {})]},
                                r1, r1], {}),
        ("calls left unanswered at the end", [u, a_calls], {}),
        ("tool result first", [r1, u], {}),
        ("tool after plain assistant", [u, {"role": "assistant", "content": "hi"}, r1], {}),
        ("multi turn with reasoning",
         [u, {"role": "assistant", "content": "It is 18C.", "reasoning_content": "Easy."},
          {"role": "user", "content": "Thanks!\nBye."}], {}),
        ("continue final message",
         [u, {"role": "assistant", "content": "The weather"}], {"continue_final_message": True}),
        ("continue flag without final assistant", [u], {"continue_final_message": True}),
        ("final assistant not continued", [u, {"role": "assistant", "content": "x"}], {}),
        ("text parts", [{"role": "user", "content": [{"type": "text", "text": "a"},
                                                      {"type": "text", "text": " b"}]}], {}),
        ("image part", [{"role": "user", "content": [{"type": "image_url",
                                                      "image_url": {"url": "x"}}]}], {}),
        ("number content", [{"role": "user", "content": 5}], {}),
        ("unsupported role", [{"role": "narrator", "content": "x"}], {}),
        ("float and unicode arguments",
         [u, {"role": "assistant", "content": None,
              "tool_calls": [tc("k", "f", {"x": 1.0, "y": 1e20, "z": 0.1, "s": "é\n\"", "n": None,
                                           "l": [True, False], "big": 12345678901234567890})]},
          {"role": "tool", "tool_call_id": "k", "content": "ok"}], {}),
        ("arguments not an object", [u, {"role": "assistant", "content": "",
                                         "tool_calls": [tc("k", "f", "[1]")]}], {}),
        ("empty arguments", [u, {"role": "assistant", "content": "",
                                 "tool_calls": [tc("k", "f", ""), tc("j", "g", None)]}], {}),
        # One turn split across assistant messages (the Anthropic and
        # Responses converters' joined indices).
        ("joined assistant messages",
         [u, {"role": "assistant", "content": None, "reasoning_content": "Plan."},
          {"role": "assistant", "content": None, "tool_calls": [tc("a1", "f", {})]},
          {"role": "assistant", "content": "", "reasoning_content": "More.",
           "tool_calls": [tc("a2", "g", {"k": 1})]},
          {"role": "tool", "tool_call_id": "a2", "content": "2"},
          {"role": "tool", "tool_call_id": "a1", "content": "1"},
          {"role": "assistant", "content": "Done."}], {"joined": True}),
        ("joined then continued",
         [u, {"role": "assistant", "reasoning_content": "Plan."},
          {"role": "assistant", "content": "Partial"}],
         {"joined": True, "continue_final_message": True}),
        ("assistant after assistant, not joined",
         [u, {"role": "assistant", "content": "a"}, {"role": "assistant", "content": "b"}],
         {"joined": True}),
    ]
    return cases


def run_encode(tok, msgs, kw):
    kw = dict(kw)
    joined = se.ErgoChatEncodingAdapter.joined_assistant_indices(msgs) if kw.pop("joined", False) \
        else frozenset()
    kw.setdefault("thinking", True)
    try:
        ids = se.encode_messages(msgs, tokenizer=tok, joined_indices=joined, **kw)
        return {"ids": ids, "joined": sorted(joined)}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e), "joined": sorted(joined)}


def parser_cases(tok):
    p = tok.control_protocol
    T = tok.encode
    eos, close = tok.eos_token_id, p.close_id
    R, RC, FO, FC = p.reasoning_open_id, p.reasoning_close_id, p.function_open_id, p.function_close_id

    def call(name, args, raw=None):
        js = raw if raw is not None else json.dumps(
            {"name": name, "arguments": args}, ensure_ascii=False, separators=(",", ":"))
        return [FO, *T(js), FC]

    emoji = [i for i in T("ok 😀 東京 done")]  # byte pieces inside
    think = T("Let me think about the weather.")
    answer = T(" The weather in Paris is sunny, 18 degrees.")
    stop_tok = T("x")[-1]
    tool_on = {"parse_tool_calls": True}
    cases = [
        ("reasoning then answer", think + [RC] + answer + [close], {"starts_in_reasoning": True},
         {"type": "stop", "matched": close}),
        ("answer only", answer + [eos], {}, {"type": "stop", "matched": eos}),
        ("length cut in reasoning", think, {"starts_in_reasoning": True}, {"type": "length"}),
        ("tool call", think + [RC] + T("Checking.") + call("get_weather", {"city": "Paris"}) + [close],
         {"starts_in_reasoning": True, **tool_on}, {"type": "stop", "matched": close}),
        ("parallel calls", call("a", {"x": 1}) + call("b", {"y": [1.5, "é"], "z": {"k": None}}) + [close],
         tool_on, {"type": "stop", "matched": close}),
        ("calls not parsed", call("a", {"x": 1}) + answer + [close], {},
         {"type": "stop", "matched": close}),
        ("calls not parsed, spans", call("a", {"x": 1}) + answer + [close], {"track_spans": True},
         {"type": "stop", "matched": close}),
        ("malformed payloads", call(None, None, raw='{"name": 1, "arguments": {}}') +
         call(None, None, raw="not json") + call(None, None, raw='{"name": "f", "arguments": [1]}') +
         call(None, None, raw='{"name":"f","arguments":{"a":1}} trailing') + [close],
         tool_on, {"type": "stop", "matched": close}),
        ("malformed payload with spans", T("Hi ") + call(None, None, raw=" {bad json}") + T(" after"),
         {**tool_on, "track_spans": True}, {"type": "length"}),
        ("unterminated payload", T("Text") + [FO] + T('{"name":"get_weather","arg'), tool_on,
         {"type": "length"}),
        ("unterminated payload with spans", T("Text") + [FO] + T('{"name":"x"'),
         {**tool_on, "track_spans": True}, {"type": "length"}),
        ("duplicate keys and floats", call(None, None, raw='{"name":"f","arguments":{"a":1,"b":2.50,"a":3e2,"c":-0}}')
         + [close], tool_on, {"type": "stop", "matched": close}),
        ("multi-byte characters", emoji + [eos], {}, {"type": "stop", "matched": eos}),
        ("multi-byte characters in reasoning", emoji + [RC] + emoji, {"starts_in_reasoning": True},
         {"type": "length"}),
        ("cut multi-byte character at the end", emoji[:-1], {}, {"type": "length"}),
        ("reasoning reopened", T("A") + [R] + T("think") + [RC] + T("B") + [close], {},
         {"type": "stop", "matched": close}),
        ("not separating reasoning", think + [RC] + answer + [close],
         {"starts_in_reasoning": True, "separate_reasoning": False}, {"type": "stop", "matched": close}),
        ("reasoning held until it ends", think + [RC] + answer + [close],
         {"starts_in_reasoning": True, "stream_reasoning": False}, {"type": "stop", "matched": close}),
        ("reasoning held, cut by length", think, {"starts_in_reasoning": True, "stream_reasoning": False},
         {"type": "length"}),
        ("ignore eos", answer + [eos] + T(" more") + [close] + T("!"), {"ignore_eos": True},
         {"type": "length"}),
        ("tokens after the end", answer + [close] + T(" ignored"), {}, {"type": "length"}),
        ("stray CONTROL ids", T("a") + [FC, p.open_id] + T("b") + [eos], {},
         {"type": "stop", "matched": eos}),
        ("request stop token trimmed", answer + [stop_tok], {}, {"type": "stop", "matched": stop_tok}),
        ("request stop token kept", answer + [stop_tok], {}, {"type": "stop", "matched": stop_tok},
         True),
        ("stop string", T("The answer is STOP here"), {"stop": ["STOP"]},
         {"type": "stop", "matched": "STOP"}),
        ("stop string kept", T("The answer is STOP"), {"stop": ["STOP"]},
         {"type": "stop", "matched": "STOP"}, True),
        ("stop string in reasoning", T("think END"), {"starts_in_reasoning": True, "stop": ["END", "xy"]},
         {"type": "stop", "matched": "END"}),
        ("stop string at the start", T("STOP"), {"stop": ["STOP"]}, {"type": "stop", "matched": "STOP"}),
        ("stop strings held, length end", T("hello world and more words"), {"stop": ["never matched"]},
         {"type": "length"}),
        ("stop string after a call", call("a", {}) + T("x END"), {**tool_on, "stop": ["END"]},
         {"type": "stop", "matched": "END"}),
        ("empty reasoning", [RC] + answer + [close], {"starts_in_reasoning": True},
         {"type": "stop", "matched": close}),
        ("only end", [close], {"starts_in_reasoning": True}, {"type": "stop", "matched": close}),
        ("nothing", [], {}, {"type": "length"}),
    ]
    return cases


def delta_json(d):
    def seg(k, v):
        return [k, [v.index, v.name, v.arguments]] if k == "tool_call" else [k, v]
    return [seg(k, v) for k, v in d.segments]


def run_parser(tok, ids, opts, fr, keep, chunks):
    kw = {"starts_in_reasoning": False, "parse_tool_calls": False, "track_spans": False, **opts}
    if "stop" in kw:
        kw["stop"] = tuple(kw["stop"])
    p = se.ErgoOutputParser(tok, **kw)
    out = []
    pieces = [ids[i:i + chunks] for i in range(0, len(ids), chunks)] if chunks else [ids]
    if not pieces:
        pieces = [[]]
    for piece in pieces[:-1]:
        out.append({"delta": delta_json(p.feed(piece)), "spans": p._spans})
    d = p.finish(pieces[-1], fr, keep_matched_stop=keep)
    out.append({"delta": delta_json(d), "spans": p._spans})
    return {"steps": out, "consumed": p.num_consumed_tokens}


def main():
    tok = ErgoTokenizer(os.path.join(MODELS, "ergo_bpe.model"))
    plain = ErgoTokenizer(os.path.join(MODELS, "ergo_plain.model"))
    enc = []
    for name, msgs, kw in encode_cases():
        enc.append({"name": name, "messages": msgs,
                    "options": {k: v for k, v in kw.items()}, **run_encode(tok, msgs, kw)})
    enc.append({"name": "completion-only tokenizer", "model": "ergo_plain.model",
                "messages": [{"role": "user", "content": "hi"}], "options": {},
                **run_encode(plain, [{"role": "user", "content": "hi"}], {})})
    par = []
    for case in parser_cases(tok):
        name, ids, opts, fr = case[:4]
        keep = case[4] if len(case) > 4 else False
        runs = {"whole": run_parser(tok, ids, opts, fr, keep, None)}
        for n in STEPS:
            runs[str(n)] = run_parser(tok, ids, opts, fr, keep, n)
        par.append({"name": name, "ids": ids, "options": opts, "finish_reason": fr,
                    "keep_matched_stop": keep, "runs": runs})
    dst = os.path.join(HERE, "expected", "ergo.json")
    with open(dst, "w") as f:
        json.dump({"sglang_commit": os.environ.get("SGLANG_COMMIT", "e644b3ed"),
                   "model": "ergo_bpe.model", "encode": enc, "parser": par},
                  f, ensure_ascii=False, indent=0)
        f.write("\n")
    print("wrote", dst, len(enc), "encode cases,", len(par), "parser cases")


if __name__ == "__main__":
    main()
