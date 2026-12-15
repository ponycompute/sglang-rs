"""Trains the small SentencePiece models the Ergo tokenizer tests use (only
when they are missing, or with --retrain) and records what Python's
`sentencepiece` (SGLang pins 0.2.1) and SGLang's `ErgoTokenizer` return for
them: encodings, decodings with and without special tokens, the special ids
and the CONTROL protocol, or its error. Writes expected/ergo_tokenizer.json.
See parity/README.md.

  SGLANG_PYTHON=/path/to/sglang/python venv/bin/python parity/ergo_tokenizer.py
"""
import json, os, random, sys, warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stubs  # noqa: E402,F401
import sentencepiece as spm  # noqa: E402
from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer  # noqa: E402

DATA = os.path.join(HERE, "..", "crates", "tokenizer", "tests", "data", "sentencepiece")
CTRL = ["<ctrl0>", "<ctrl100>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>"]
# Fullwidth capitals, circled digits, ligatures and odd spaces, plus a
# three-character rule, so the normalizer's longest match is exercised.
RULES = [(f"{0xFF21 + i:X}", f"{0x41 + i:X}") for i in range(26)] + [
    (f"{0x2460 + i:X}", f"{0x31 + i:X}") for i in range(9)
] + [("FB01", "66 69"), ("FB02", "66 6C"), ("3000", "20"), ("A0", "20"),
     ("41 42 43", "61 62 63"), ("2126", "3A9")]

WORDS = (
    "the of and to in is was for that on with as by at from it an be this are "
    "weather city tool call function name arguments result search query time "
    "hello world model token reasoning answer think step plan json value list "
    "Paris London Seoul Tokyo New York temperature celsius fahrenheit today "
    "print def return import class self None True False if else for while"
).split()
OTHER = ["안녕하세요", "날씨", "東京", "天気", "北京", "今天", "Ünïcödé", "naïve",
         "café", "Ελληνικά", "русский", "😀", "👍🏽", "→", "±", "∑", "…"]


def corpus(rng: random.Random):
    lines = []
    for i in range(3000):
        k = rng.random()
        if k < 0.55:
            n = rng.randint(3, 14)
            s = " ".join(rng.choice(WORDS) for _ in range(n))
            if rng.random() < 0.3:
                s += rng.choice([".", "?", "!", ",", ":"])
        elif k < 0.7:
            args = {rng.choice(WORDS): rng.choice([rng.randint(0, 999), rng.choice(WORDS), True])
                    for _ in range(rng.randint(1, 3))}
            s = json.dumps({"name": rng.choice(WORDS), "arguments": args},
                           separators=(",", ":"))
        elif k < 0.8:
            s = " ".join(rng.choice(OTHER + WORDS) for _ in range(rng.randint(2, 8)))
        elif k < 0.9:
            s = f"    {rng.choice(['def', 'return', 'if', 'for'])} x{i % 10}({rng.randint(0, 99)}):"
        else:
            s = f"{rng.randint(0, 10**6)} + {rng.randint(0, 999)} = {rng.random():.4f}"
        lines.append(s)
    return lines


MODELS = {
    # Gemma-like: BPE, byte fallback, identity normalization, no dummy
    # prefix, whitespace kept as is.
    "ergo_bpe": dict(model_type="bpe", vocab_size=900, byte_fallback=True,
                     normalization_rule_name="identity", add_dummy_prefix=False,
                     remove_extra_whitespaces=False, split_digits=True,
                     allow_whitespace_only_pieces=True, character_coverage=0.9995,
                     control_symbols=CTRL, user_defined_symbols=["<tool>", "```"],
                     unk_id=0, bos_id=1, eos_id=2, pad_id=3),
    # Unigram with a custom normalization map, dummy prefix and collapsed
    # whitespace.
    "ergo_unigram": dict(model_type="unigram", vocab_size=700, byte_fallback=True,
                         normalization_rule_tsv="RULES", add_dummy_prefix=True,
                         remove_extra_whitespaces=True, character_coverage=0.9995,
                         control_symbols=CTRL, user_defined_symbols=["<tool>", "ab"],
                         unk_id=0, bos_id=1, eos_id=2, pad_id=3),
    # Only some CONTROL pieces (<ctrl3> is user-defined): SGLang refuses it.
    "ergo_partial": dict(model_type="bpe", vocab_size=300, character_coverage=1.0,
                         normalization_rule_name="identity",
                         control_symbols=["<ctrl0>", "<ctrl1>"],
                         user_defined_symbols=["<ctrl3>"],
                         unk_id=0, bos_id=1, eos_id=2, pad_id=3),
    # No CONTROL pieces: a completion-only Ergo tokenizer.
    "ergo_plain": dict(model_type="unigram", vocab_size=300, character_coverage=1.0,
                       normalization_rule_name="identity",
                       unk_id=3, bos_id=0, eos_id=1, pad_id=2),
}


def train(name, spec, lines):
    os.makedirs(DATA, exist_ok=True)
    tmp = os.path.join(DATA, f"{name}.corpus.txt")
    with open(tmp, "w") as f:
        f.write("\n".join(lines) + "\n")
    kw = dict(spec)
    rules = None
    if kw.get("normalization_rule_tsv") == "RULES":
        rules = os.path.join(DATA, f"{name}.rules.tsv")
        with open(rules, "w") as f:
            f.write("".join(f"{a}\t{b}\n" for a, b in RULES))
        kw["normalization_rule_tsv"] = rules
    try:
        spm.SentencePieceTrainer.train(
            input=tmp, model_prefix=os.path.join(DATA, name), num_threads=1,
            shuffle_input_sentence=False, hard_vocab_limit=False, minloglevel=2, **kw)
    finally:
        for f in (tmp, rules, os.path.join(DATA, f"{name}.vocab")):
            if f and os.path.exists(f):
                os.remove(f)


def texts(rng: random.Random, lines):
    fixed = ["", " ", "  ", "\n", "\n\n", "\t", "a", " a", "a ", "  a  b  ", "a\tb\nc",
             "Hello world", "hello  world", " hello world ", "<ctrl0>", "<ctrl100>hi",
             "x<ctrl3>y", "<tool>call<tool>", "```json\n{}\n```", "ab", "abab", "cab",
             "ＡＢＣ ｘ", "①②③", "ﬁne ﬂow", "a b", "a　b", "ABC", "AABCC", "Ω",
             "😀👍🏽", "龘", "é", "안녕하세요 세계", "東京の天気",
             '{"name":"get_weather","arguments":{"city":"Paris"}}', "1234567890",
             "    indented", "trailing   ", "▁literal", "▁▁", "⁇", "�",
             "mixed 😀 text\twith\ttabs", "a" * 50, "🙂" * 5]
    pool = "abcdeinorstuxyz ABCXYZ01239 .,:;!?{}[]\"'\n\t<>/_-가나다東京😀éΩ 　①ＡＢﬁ▁"
    rand = ["".join(rng.choice(pool) for _ in range(rng.randint(0, 24))) for _ in range(120)]
    sample = rng.sample(lines, 80)
    return fixed + rand + sample


def id_seqs(rng: random.Random, tok: ErgoTokenizer, sp):
    v = tok.vocab_size
    special = sorted(tok.all_special_ids)
    byte_ids = [i for i in range(v) if sp.is_byte(i)]
    space_ids = [i for i in range(v) if sp.id_to_piece(i).startswith("▁")]
    seqs = [[], [v], [v + 7, 0]]
    for _ in range(200):
        out = []
        for _ in range(rng.randint(0, 12)):
            k = rng.random()
            if k < 0.15 and special:
                out.append(rng.choice(special))
            elif k < 0.35 and byte_ids:
                out.append(rng.choice(byte_ids))
            elif k < 0.5 and space_ids:
                out.append(rng.choice(space_ids))
            elif k < 0.53:
                out.append(v + rng.randint(0, 3))
            else:
                out.append(rng.randrange(v))
        seqs.append(out)
    # Byte runs: whole and cut multi-byte characters.
    if byte_ids:
        bid = {sp.id_to_piece(i): i for i in byte_ids}
        for ch in ["가", "😀", "é", "東"]:
            bs = [bid[f"<0x{b:02X}>"] for b in ch.encode()]
            seqs += [bs, bs[:-1], bs[1:], bs + bs[:1], [special[0]] + bs]
    return seqs


def describe(name, path):
    sp = spm.SentencePieceProcessor(model_file=path)
    out = {"model": os.path.basename(path), "vocab_size": sp.vocab_size()}
    try:
        tok = ErgoTokenizer(path)
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
        return out, None, sp
    p = tok.control_protocol
    out["control_protocol"] = None if p is None else {
        f: getattr(p, f) for f in ("open_id", "close_id", "reasoning_open_id",
                                   "reasoning_close_id", "function_open_id",
                                   "function_close_id")}
    out["bos"], out["eos"] = tok.bos_token_id, tok.eos_token_id
    out["pad"], out["unk"] = tok.pad_token_id, tok.unk_token_id
    out["control_token_ids"] = sorted(tok.control_token_ids)
    out["all_special_ids"] = tok.all_special_ids
    out["additional_stop_token_ids"] = sorted(tok.additional_stop_token_ids or [])
    return out, tok, sp


def main():
    retrain = "--retrain" in sys.argv
    rng = random.Random(20261215)
    lines = corpus(rng)
    result = {"sentencepiece": spm.__version__, "models": []}
    for name, spec in MODELS.items():
        path = os.path.join(DATA, f"{name}.model")
        if retrain or not os.path.exists(path):
            train(name, spec, lines)
        out, tok, sp = describe(name, path)
        if tok is not None:
            out["encode"] = [{"text": t, "ids": sp.encode(t, out_type=int),
                              "with_bos": tok.encode(t, add_special_tokens=True)}
                             for t in texts(rng, lines)]
            out["decode"] = [{"ids": s, "text": tok.decode(s),
                              "skip_special": tok.decode(s, skip_special_tokens=True)}
                             for s in id_seqs(rng, tok, sp)]
        result["models"].append(out)
    dst = os.path.join(HERE, "expected", "ergo_tokenizer.json")
    with open(dst, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=0)
        f.write("\n")
    print("wrote", dst, {m["model"]: len(m.get("encode", [])) for m in result["models"]})


if __name__ == "__main__":
    main()
