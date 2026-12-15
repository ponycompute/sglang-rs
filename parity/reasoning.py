"""Runs SGLang's reasoning parsers on generated inputs and writes what they
return, whole and streamed, to expected/reasoning.json. Inputs are built
from each detector's own start and end markers. See parity/README.md."""
import json, os, re, sys, types, warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import stubs  # noqa: E402,F401
from sglang.srt.parser.reasoning_parser import ReasoningParser  # noqa: E402

STEPS = [1, 3, 7]
ATOM = re.compile(r"<[^<>\s]{1,40}>|\[[A-Z_]{3,20}\]")


# Inputs in a parser's own wider format: Cohere's text and action blocks,
# Mistral's tool-call framing, and the channel, block and tool-call markers
# of the formats below.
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
    "apertus2509": [
        '<|inner_prefix|>Plan<|tools_prefix|>[{"f": {}}]<|tools_suffix|>more<|inner_suffix|>Answer',
        "Intro<|inner_prefix|>r1<|inner_suffix|>mid<|inner_prefix|>r2<|inner_suffix|>end",
        '<|inner_prefix|>r<|tools_prefix|>[{"f": 1}]',
        "<|inner_prefix|>r<|tools_prefix|>",
    ],
    "kimi_k3": [
        "<|open|>think<|sep|>Let me think.<|close|>think<|sep|><|open|>response<|sep|>"
        "The answer is 4.<|close|>response<|sep|><|close|>message<|sep|>",
        "Reasoning<|close|>think<|sep|><|open|>response<|sep|>Answer<|close|>response<|sep|>",
        "Answer directly<|close|>response<|sep|><|close|>message<|sep|>",
        '<|open|>think<|sep|>plan<|open|>tools<|sep|><|open|>call name="f"<|sep|>{}'
        "<|close|>call<|sep|><|close|>tools<|sep|>",
        "<|open|>think<|sep|>r<|close|>think<|sep|><|open|>response<|sep|>a<|close|>response<|sep|>"
        "<|open|>tools<|sep|>x<|close|>tools<|sep|>",
        "<|open|>think<|sep|>cut short<|close|>",
        "<|open|>think<|sep|>r<|open|>response<|sep|>a",
        "plan<|open|>tools<|sep|>x<|close|>think<|sep|>",
    ],
    "inkling": [
        "<|message_model|><|content_thinking|>Let me think.<|end_message|>"
        "<|message_model|><|content_text|>The answer is 4.<|end_message|><|content_model_end_sampling|>",
        '<|message_model|><|content_thinking|>plan<|end_message|>'
        '<|message_model|><|content_invoke_tool_json|>{"name": "f"}<|end_message|>',
        "<|message_model|><|content_text|>Quoting <|message_model|> literally<|end_message|>",
        "<|message_model|><|content_thinking|>cut off",
        "<|content_text|>a<|audio_end|>b<|end_message|>c",
    ],
    "muse": [
        " to=self<|message|>Let me think.<|eom|><|start|>assistant to=user<|message|>The answer is 4.<|eot|>",
        " to=self<|message|>a<|eom|><|start|>assistant to=self<|message|>b<|eom|>"
        "<|start|>assistant to=user<|message|>c<|eot|>",
        " to=self<|message|>plan<|eom|><|start|>assistant to=functions.get_weather<|message|>"
        '<atem:function_calls><atem:invoke name="get_weather"></atem:invoke></atem:function_calls><|eom|>',
        " to=commentary<|message|>update<|eom|><|start|>assistant to=user<|message|>done<|eot|>",
        "Plain answer without a header",
        " to=self<|message|>cut off",
        "  <|start|>assistant to=user<|message|>x<|eot|>",
    ],
    "k2_horizon": [
        'plan<ifm|tool_call>{"name": "f"}</ifm|tool_call>',
        'plan<ifm|tool_calls>[{"name": "f"}]</ifm|tool_calls>',
        "r</ifm|think_fast>a</ifm|think_faster>b</ifm|think>c",
    ],
    "gpt-oss": [
        "<|channel|>analysis<|message|>Let me think.<|end|><|start|>assistant<|channel|>final"
        "<|message|>The answer is 4.<|return|>",
        "<|channel|>analysis<|message|>Need the weather.<|end|><|start|>assistant<|channel|>commentary"
        "<|message|>Checking the weather.<|end|><|start|>assistant<|channel|>commentary"
        ' to=functions.get_weather <|constrain|>json<|message|>{"city": "Paris"}<|call|>',
        "<|channel|>analysis<|message|>plan<|end|><|channel|>commentary to=functions.search"
        ' <|constrain|>json<|message|>{"q": "x"}<|call|>',
        "<|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>"
        '{"city": "Paris", "tags": ["a", {"b": [1, 2]}]}<|call|><|start|>assistant<|channel|>commentary'
        ' to=functions.search <|constrain|>json<|message|>{"q": "rust"}<|call|>',
        "<|start|>assistant to=functions.get_weather<|channel|>commentary <|constrain|>json<|message|>{}<|call|>",
        "<|channel|>analysis<|message|>r<|end|><|start|>assistant<|channel|>final<|message|>The answ",
        "<|channel|>analysis<|message|>r<|end|><|start|>assistant<|channel|>commentary"
        ' to=functions.get_weather <|constrain|>json<|message|>{"city"',
        "<|channel|>final<|message|>Answer<|return|> trailing",
        "<|channel|>final<|message|>a<|weird|>b<|return|>",
        '<|start|>functions.get_weather to=assistant<|channel|>commentary<|message|>{"temp": 20}<|end|>',
        "analysisLet me think.assistantfinalThe answer is 4.",
        "commentaryI'll check.assistantfinalDone.",
        "analysis thinking about it",
        "Some text, then analysis<|channel|>final<|message|>x<|return|>",
    ],
    "beam": [
        "<|channel|>analysis<|message|>Let me think.<|end|><|start|>assistant"
        "<|channel|>final<|message|>The answer is 4.<|return|>",
        "<|channel|>analysis<|message|>Need the weather.<|end|><|start|>assistant to=functions.get_weather"
        '<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name="city">\nParis\n</rfl:parameter><|call|>',
        "<|channel|>final<|message|>Hi<|end|>",
        "<|channel|>analysis<|message|>thinking<|end|>",
        "<|channel|>analysis<|message|>thinking<|end|><|start|>",
        "Stray text<|channel|>final<|message|>Answer",
    ],
}

# Representative response templates for the generic `response_template`
# parser: one of literal delimiters (with an implicit answer field), one of
# patterns (with a `reasoning_content` field and an explicit sink).
TEMPLATES = [
    {
        "start_anchor": "<|im_start|>assistant\n",
        "fields": {
            "thinking": {"open": "<think>", "close": "</think>"},
            "tool_calls": {"open": "<tool_call>", "close": "</tool_call>",
                           "repeats": True, "content": "json"},
        },
    },
    {
        "start_anchor_pattern": r"<\|start\|>assistant",
        "fields": {
            "reasoning_content": {"open_pattern": r"<think>\n?", "close_pattern": r"\n?</think>\n*"},
            "content": {},
        },
    },
]
TEMPLATE_TEXTS = [
    "<think>Let me think.</think>The answer is 4.",
    "<think>\nStep one.\n</think>\n\nDone.",
    "Intro<think>r</think>a<think>r2</think>b",
    "<think>plan</think><tool_call>{\"name\": \"f\"}</tool_call>",
    "<think>Still thinking",
    "The answer is 4.",
    "</think>Answer only.",
    "<think>A</think>B<think>C",
]

# Parser variants beyond the plain name: options a request or the
# checkpoint supplies.
OPTIONS = {
    "k2_horizon": [{}, {"reasoning_effort": "medium"}, {"reasoning_effort": "low"},
                   {"reasoning_effort": "max"}],
    "response_template": [{"response_template": t} for t in TEMPLATES],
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


def make(name, requested, options=None):
    options = options or {}
    request = tokenizer = None
    if "reasoning_effort" in options:
        request = types.SimpleNamespace(chat_template_kwargs={},
                                        reasoning_effort=options["reasoning_effort"])
    if "response_template" in options:
        tokenizer = types.SimpleNamespace(response_template=options["response_template"])
    return ReasoningParser(name, stream_reasoning=True, force_reasoning=requested,
                           request=request, tokenizer=tokenizer)


def whole(name, requested, text, options):
    r, n = make(name, requested, options).parse_non_stream(text)
    return {"reasoning": r or "", "normal": n or ""}


def streamed(name, requested, pieces, options):
    p = make(name, requested, options)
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
        for options in OPTIONS.get(name, [None]):
            detectors = {}
            for requested in (True, False):
                try:
                    detectors[requested] = make(name, requested, options).detector
                except Exception as e:
                    print("skip", name, requested, e)
            if not detectors:
                continue
            d = next(iter(detectors.values()))
            s, e = getattr(d, "think_start_token", None), getattr(d, "think_end_token", None)
            if name == "response_template":
                texts = TEMPLATE_TEXTS
            elif not s or not e:
                print("skip", name, "no think tokens")
                continue
            else:
                texts = [
                    f"{s}Let me think.{e}The answer is 4.",
                    f"Let me think.{e}The answer is 4.",
                    "The answer is 4.",
                    f"{s}Still thinking",
                    f"{s}\nStep one.\n{e}\n\nDone.",
                    f"{s}A{e}B{s}C{e}D",
                    f"{e}Answer only.",
                ] + EXTRA.get(name, [])
            for requested in detectors:
                for text in texts:
                    case = {"parser": name, "requested": requested, "text": text, "chunks": {}}
                    if options:
                        case["options"] = options
                    tries = [("whole", lambda: whole(name, requested, text, options))]
                    for st in STEPS:
                        pieces = chunks(text, st, [s, e])
                        case["chunks"][str(st)] = pieces
                        tries.append((f"stream_{st}",
                                      lambda p=pieces: streamed(name, requested, p, options)))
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
