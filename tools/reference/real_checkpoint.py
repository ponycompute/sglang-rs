"""Compares a running sglang-rs server with transformers on a real checkpoint.

    sglang-rs --model-path DIR --port 30000 [--device metal] &
    python3 tools/reference/real_checkpoint.py DIR http://127.0.0.1:30000

For a few chat prompts (rendered with the checkpoint's own chat template),
transformers (float32, eager attention, CPU) generates greedily and records
each new token's log-probability; the server gets the same token ids on
`/generate` with temperature 0 and `return_logprob`. The script prints, per
prompt, how many leading tokens agree, the largest log-probability
difference over that agreeing run, and whether the decoded text matches,
then exits non-zero if any prompt's tokens differ. transformers' `generate`
would apply the checkpoint's `generation_config.json` (Qwen2.5's
`repetition_penalty` 1.1, say) even when greedy, and `/generate` applies
none of it (SGLang applies those defaults to chat requests only), so the
penalty is turned off here. Greedy runs on real
weights can split where two tokens are nearly tied, so a split is reported
with both candidates' log-probabilities rather than hidden.
"""
import json, sys, urllib.request

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPTS = [
    "What is the capital of France? Answer in one sentence.",
    "Write a haiku about the sea.",
    "List three prime numbers greater than 50.",
    "Explain what a hash map is to a ten-year-old.",
]
N = 48

torch.set_grad_enabled(False)
model_dir, url = sys.argv[1], sys.argv[2].rstrip("/")
tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(
    model_dir, dtype=torch.float32, attn_implementation="eager").eval()

bad = 0
for prompt in PROMPTS:
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                  add_generation_prompt=True)
    out = model.generate(torch.tensor([ids]), max_new_tokens=N, do_sample=False,
                         repetition_penalty=1.0, output_scores=True,
                         return_dict_in_generate=True, pad_token_id=tok.eos_token_id)
    want = out.sequences[0, len(ids):].tolist()
    want_lp = [torch.log_softmax(s[0], -1) for s in out.scores]

    body = {"input_ids": ids, "return_logprob": True,
            "sampling_params": {"temperature": 0, "max_new_tokens": N}}
    req = urllib.request.Request(url + "/generate", json.dumps(body).encode(),
                                 {"content-type": "application/json"})
    got = json.load(urllib.request.urlopen(req))
    got_ids = got["output_ids"]
    got_lp = [x[0] for x in got["meta_info"]["output_token_logprobs"]]

    same = 0
    while same < min(len(want), len(got_ids)) and want[same] == got_ids[same]:
        same += 1
    diff = max((abs(want_lp[i][want[i]].item() - got_lp[i]) for i in range(same)), default=0.0)
    ok = want == got_ids
    print(f"{'ok ' if ok else 'DIFF'} {same}/{len(want)} tokens agree, "
          f"max logprob diff {diff:.2e}: {tok.decode(want, skip_special_tokens=True)[:60]!r}")
    if not ok:
        bad += 1
        i = same
        if i < len(want) and i < len(got_ids):
            lp = want_lp[i]
            print(f"     split at {i}: transformers {want[i]} ({lp[want[i]].item():.4f}), "
                  f"sglang-rs {got_ids[i]} ({lp[got_ids[i]].item():.4f} under transformers)")
sys.exit(1 if bad else 0)
