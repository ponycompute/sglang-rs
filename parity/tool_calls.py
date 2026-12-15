"""Runs SGLang's tool-call parsers on the inputs the sglang-rs tests use and
writes what SGLang returns, whole and streamed, to expected/tool_calls.json.

    python parity/tool_calls.py cases.jsonl   # see parity/README.md
"""
import json, os, re, sys, warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import stubs  # noqa: E402,F401
from sglang.srt.entrypoints.openai.protocol import Tool  # noqa: E402
from sglang.srt.function_call.function_call_parser import FunctionCallParser  # noqa: E402

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"},
                       "metric": {"type": "boolean"}, "tags": {"type": "array"}}}}},
    {"type": "function", "function": {"name": "search", "parameters": {
        "type": "object", "properties": {"q": {"type": "string"}}}}},
]
STEPS = [1, 3, 7]


def parser(name):
    return FunctionCallParser([Tool(**t) for t in TOOLS], name)


def whole(name, text):
    normal, calls = parser(name).parse_non_stream(text)
    return {"normal": normal,
            "calls": [{"name": c.name, "arguments": json.loads(c.parameters)} for c in calls]}


# Markup a tokenizer has as one token (`<tool_call>`, `<|python_tag|>`,
# `<｜tool▁sep｜>`, `[TOOL_CALLS]`): kept whole in a chunk, because SGLang's
# streaming detectors expect special tokens to arrive whole.
ATOM = re.compile(r"<[^<>\s]{1,40}>|\[[A-Z_]{3,20}\]")


def chunks(text, step):
    out, pos = [], 0
    for m in ATOM.finditer(text):
        plain = text[pos:m.start()]
        out += [plain[i:i + step] for i in range(0, len(plain), step)]
        out.append(m.group())
        pos = m.end()
    plain = text[pos:]
    out += [plain[i:i + step] for i in range(0, len(plain), step)]
    return out


def streamed(name, pieces):
    p = parser(name)
    normal, calls = "", {}
    # SGLang's serving code ends every stream with parse_stream_end, so the
    # harness does too.
    for ch in [*pieces, None]:
        n, items = p.parse_stream_chunk(ch) if ch is not None else p.parse_stream_end()
        normal += n or ""
        for it in items:
            c = calls.setdefault(it.tool_index, {"name": "", "arguments": ""})
            if it.name:
                c["name"] = it.name
            c["arguments"] += it.parameters or ""
    out = []
    for i in sorted(calls):
        c = calls[i]
        try:
            args = json.loads(c["arguments"]) if c["arguments"] else {}
        except ValueError:
            args = {"unparsed": c["arguments"]}
        out.append({"name": c["name"], "arguments": args})
    return {"normal": normal, "calls": out}


def run(name, text):
    case = {"parser": name, "text": text, "chunks": {}}
    tries = [("whole", lambda: whole(name, text))]
    for s in STEPS:
        pieces = chunks(text, s)
        case["chunks"][str(s)] = pieces
        tries.append((f"stream_{s}", lambda pieces=pieces: streamed(name, pieces)))
    for key, f in tries:
        try:
            case[key] = f()
        except Exception as e:  # recorded, compared as an error
            case[key] = {"error": f"{type(e).__name__}: {e}"[:200]}
    return case


def main():
    cases = [json.loads(l) for l in open(sys.argv[1])]
    known = set(FunctionCallParser.ToolCallParserEnum)
    names = sorted({c["parser"] for c in cases})
    # Plain text through every parser both sides have.
    cases += [{"parser": n, "text": "Just an answer, no calls."} for n in names]
    out, skipped = [], set()
    seen = set()
    for c in cases:
        key = (c["parser"], c["text"])
        if key in seen:
            continue
        seen.add(key)
        if c["parser"] not in known:
            skipped.add(c["parser"])
            continue
        out.append(run(c["parser"], c["text"]))
    json.dump({"sglang_commit": os.environ.get("SGLANG_COMMIT", "unknown"),
               "tools": TOOLS, "steps": STEPS, "not_in_sglang": sorted(skipped),
               "cases": out},
              open(os.path.join(os.path.dirname(__file__), "expected/tool_calls.json"), "w"),
              ensure_ascii=False, indent=1)
    print(len(out), "cases;", "not in SGLang:", sorted(skipped))


main()
