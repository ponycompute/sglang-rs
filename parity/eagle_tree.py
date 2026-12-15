"""Runs SGLang's EAGLE tree selection (`select_top_k_tokens` and
`organize_draft_results`) on random draft-head distributions and writes
the trees it builds to expected/eagle_tree.json.

    python3 parity/eagle_tree.py /path/to/sglang   # needs torch

The functions are taken from SGLang's source as they are (only the
`torch.compile` decorator is dropped) and run with real torch on the CPU.
The parent of each selected token comes from the loop of SGLang's
`sgl_build_tree_kernel_efficient` (a Triton kernel, so ported here line
for line): `selected_index // topk` indexes the parent list, and the
parent's tree position is where that candidate sits among the selected.
"""
import ast, json, os, sys, typing

import torch

SRC = sys.argv[1] if len(sys.argv) > 1 else os.environ["SGLANG_SRC"]
WANT = {
    "python/sglang/srt/speculative/spec_utils.py": [
        "_select_top_k_tokens_first", "_select_top_k_tokens_later", "select_top_k_tokens"],
    "python/sglang/srt/speculative/eagle_utils.py": ["organize_draft_results"],
    "python/sglang/srt/utils/common.py": ["fast_topk"],
}
ns = {"torch": torch, "List": typing.List, "Optional": typing.Optional, "Tuple": typing.Tuple,
      "maybe_detect_oob": lambda *a, **k: None}
for path, names in WANT.items():
    tree = ast.parse(open(os.path.join(SRC, path)).read())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            exec(compile(ast.Module([node], []), path, "exec"), ns)


def build_parents(parent_list, selected, topk, n):
    """Tree position of each selected token's parent (0 is the root), as
    the kernel's retrieve loop finds it; None where it finds none."""
    out = []
    for i in range(1, n):
        parent_tb_idx = selected[i - 1] // topk
        if parent_tb_idx == 0:
            out.append(0)
            continue
        parent_token_idx = parent_list[parent_tb_idx]
        pos = next((pp + 1 for pp in range(n - 1) if selected[pp] == parent_token_idx), None)
        out.append(pos)
    return out


def case(seed, topk, steps, num_draft_tokens, vocab=40):
    g = torch.Generator().manual_seed(seed)

    def head_top(rows):
        p = torch.softmax(torch.randn(rows, vocab, generator=g) * 2.0, dim=-1)
        return torch.topk(p, topk, dim=-1)

    tables, scores, score_list, token_list, parents_list = [], None, [], [], []
    hidden = torch.zeros(1, 1)
    for i in range(steps):
        topk_p, topk_index = head_top(1 if i == 0 else topk)
        tables.append([[[float(p), int(t)] for p, t in zip(ps, ts)]
                       for ps, ts in zip(topk_p.tolist(), topk_index.tolist())])
        _, hidden, scores, tree_info = ns["select_top_k_tokens"](
            i, topk_p, topk_index, hidden, scores, topk)
        score_list.append(tree_info[0])
        token_list.append(tree_info[1])
        parents_list.append(tree_info[2])
        hidden = torch.zeros(topk, 1)
    parent_list, selected, draft = ns["organize_draft_results"](
        score_list, token_list, parents_list, num_draft_tokens)
    sel = selected[0].tolist()
    return {"topk": topk, "steps": steps, "num_draft_tokens": num_draft_tokens,
            "tables": tables, "tokens": draft[0].tolist(),
            "parents": build_parents(parent_list[0].tolist(), sel, topk, num_draft_tokens)}


cases = [case(s, k, d, n) for s, (k, d, n) in enumerate(
    [(2, 2, 4), (2, 3, 6), (3, 3, 8), (4, 2, 8), (4, 4, 16), (3, 5, 12), (8, 3, 24), (2, 6, 9)])]
out = os.path.join(os.path.dirname(__file__), "expected", "eagle_tree.json")
with open(out, "w") as f:
    json.dump(cases, f, indent=1)
print(f"{len(cases)} trees -> {out}")
