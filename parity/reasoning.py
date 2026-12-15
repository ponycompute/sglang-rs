"""Runs SGLang's reasoning parsers on generated inputs and writes what they
return, whole and streamed, to expected/reasoning.json. Inputs are built
from each detector's own start and end markers. See parity/README.md."""
import json, os, re, sys, warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import stubs  # noqa: E402,F401
from sglang.srt.parser.reasoning_parser import ReasoningParser  # noqa: E402

STEPS = [1, 3, 7]
ATOM = re.compile(r"<[^<>\s]{1,40}>|\[[A-Z_]{3,20}\]")


# Inputs in a parser's own wider format: Cohere's text and action blocks,
# Mistral's tool-call framing.
EXTRA = {
    "cohere_command4": [
        "Thinking<|END_THINKING|><|START_TEXT|>Answer<|END_TEXT|>",
        "<|START_TEXT|>Answer<|END_TEXT|>",
        'Plan<|END_THINKING|><|START_ACTION|>[{"x": 1}]<|END_ACTION|>',
    ],
    "mistral": [
        '[TOOL_CALLS]get[ARGS]{"a": "[THINK]x"}',
        "[THINK]r[/THINK]a[THINK]r2[/THINK]b",
        "Hi [THINK]r",
    ],
}


def chunks(text, step, atoms):
    pat = re.compile("|".join([re.escape(a) for a in atoms if a] + [ATOM.pattern]))
    out, pos = [], 0
    for m in pat.finditer(text):
        plain = text[pos:m.start()]
        out += [plain[i:i + step] for i in range(0, len(plain), step)]
        out.append(m.group())
        pos = m.end()
    plain = text[pos:]
    out += [plain[i:i + step] for i in range(0, len(plain), step)]
    return out


def make(name, requested):
    return ReasoningParser(name, stream_reasoning=True, force_reasoning=requested)


def whole(name, requested, text):
    r, n = make(name, requested).parse_non_stream(text)
    return {"reasoning": r or "", "normal": n or ""}


def streamed(name, requested, pieces):
    p = make(name, requested)
    r_all, n_all = "", ""
    for ch in pieces:
        r, n = p.parse_stream_chunk(ch)
        r_all += r or ""
        n_all += n or ""
    r, n = p.parse_stream_end()
    return {"reasoning": r_all + (r or ""), "normal": n_all + (n or "")}


def main():
    cases = []
    for name in sorted(ReasoningParser.DetectorMap):
        try:
            d = make(name, False).detector
        except Exception as e:
            print("skip", name, e)
            continue
        s, e = getattr(d, "think_start_token", None), getattr(d, "think_end_token", None)
        if not s or not e:
            print("skip", name, "no think tokens")
            continue
        texts = [
            f"{s}Let me think.{e}The answer is 4.",
            f"Let me think.{e}The answer is 4.",
            "The answer is 4.",
            f"{s}Still thinking",
            f"{s}\nStep one.\n{e}\n\nDone.",
            f"{s}A{e}B{s}C{e}D",
            f"{e}Answer only.",
        ] + EXTRA.get(name, [])
        for requested in (True, False):
            for text in texts:
                case = {"parser": name, "requested": requested, "text": text, "chunks": {}}
                tries = [("whole", lambda: whole(name, requested, text))]
                for st in STEPS:
                    pieces = chunks(text, st, [s, e])
                    case["chunks"][str(st)] = pieces
                    tries.append((f"stream_{st}", lambda p=pieces: streamed(name, requested, p)))
                for key, f in tries:
                    try:
                        case[key] = f()
                    except Exception as ex:
                        case[key] = {"error": f"{type(ex).__name__}: {ex}"[:200]}
                cases.append(case)
    json.dump({"sglang_commit": os.environ.get("SGLANG_COMMIT", "unknown"), "steps": STEPS,
               "cases": cases},
              open(os.path.join(os.path.dirname(__file__), "expected/reasoning.json"), "w"),
              ensure_ascii=False, indent=1)
    print(len(cases), "cases")


main()
