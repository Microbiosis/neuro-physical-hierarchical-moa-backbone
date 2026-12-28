"""重放仓库文本组成的变长批次，检查从初始化开始训练以及逐步推理的行为。"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from streams import language_model, moa
from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import cross_modal_semigroup as cm


@torch.no_grad()
def replay(device):
    names = ("README.md", "NOTICE", "LICENSE")
    corpus = b"\n".join((ROOT / f).read_bytes().replace(b"\r\n", b"\n") for f in names)
    sizes = (3, 5, 8, 11, 14, 17, 23, 24, 26, 31, 37, 41, 44, 48, 57, 64)
    width = max(sizes)
    rows = []
    for i, length in enumerate(sizes):
        start = (len(corpus) - width) * i // len(sizes)
        rows.append(torch.tensor(list(corpus[start:start + length]), device=device) + 1)
    model = language_model(SimpleNamespace(device=device))
    refs = [model(x[None])[0][0] for x in rows]
    generated = torch.stack([model.generate(x[None], max_new_tokens=4, greedy=True)[0, -4:] for x in rows])
    cases = {}
    for side in ("left", "right"):
        z = torch.zeros(len(rows), width, dtype=torch.long, device=device)
        for i, x in enumerate(rows):
            start = width - x.numel() if side == "left" else 0
            z[i, start:start + x.numel()] = x
        keep = z != 0
        errors = {}
        for tag, mask in (("valid", keep), ("absent", None)):
            y, _ = model(z, attention_mask=mask)
            gaps = [float((y[i, keep[i]] - ref).abs().max()) for i, ref in enumerate(refs)]
            errors[tag] = {"max": max(gaps), "changed": sum(g > 1e-9 for g in gaps)}
        out = model.generate(z, max_new_tokens=4, greedy=True, attention_mask=keep)[:, -4:]
        diff = out != generated
        cases[side] = {"logits": errors, "changed_rows": int(diff.any(dim=1).sum()),
                       "changed_tokens": int(diff.sum()), "full_length_matches": not bool(diff[-1].any())}
    return {"source": names, "sha256": hashlib.sha256(corpus).hexdigest(), "lengths": sizes, "cases": cases}


def train(device, dtype, dt):
    """输入和目标均有限，优化器与损失使用相同设置，直接转换模型和输入类型。"""
    model = cm.CrossModalSemigroupLayer(cm.CrossModalSemigroupConfig(
        shared_dim=2, dt=dt, lindblad_gamma=0.)).to(device=device, dtype=dtype)
    optimizer = torch.optim.SGD(model.parameters(), lr=.5)
    x = torch.eye(2, dtype=dtype, device=device)
    goal = torch.tensor([[0., -1.], [1., 0.]], device=device)
    rows = []
    for step in range(16):
        optimizer.zero_grad(set_to_none=True)
        a, b = model(x, x)
        loss = ((a.float() - goal).square() + (b.float() - goal).square()).mean()
        finite = bool(torch.isfinite(loss))
        if finite:
            loss.backward()
        gradients = finite and all(p.grad is not None and bool(torch.isfinite(p.grad).all())
                                   for p in model.parameters())
        energy = float(a.detach().double().square().sum()) / 2.
        rows.append({"step": step, "loss": float(loss.detach()) if finite else None,
                     "energy": energy if finite else None, "finite_gradient": gradients,
                     "skew_max": float(model.skew_a.detach().abs().max())})
        if not gradients or not (.99 < energy < 1.01):
            break
        optimizer.step()
    return {"dtype": str(dtype), "dt": dt, "last": rows[-1], "first": rows[0],
            "pass": (
                len(rows) == 16
                and rows[-1]["finite_gradient"]
                and .99 < rows[-1]["energy"] < 1.01
                and rows[-1]["loss"] < rows[0]["loss"]
            )}


@torch.no_grad()
def kv(device):
    model = moa.MixtureOfAttentionOp(moa.MoAOperatorConfig(d_model=32, n_heads=4,
                                                            sliding_window_size=8)).to(device).eval()
    x = torch.randn(1, 128, 32, device=device)
    complete, _ = model(x)
    state, observations, total = None, [], 0
    pieces = []
    for i in range(128):
        out, state, _ = model.forward_step(x[:, i], state)
        pieces.append(out)
        size = sum(state[k].numel() * state[k].element_size() for k in ("k", "v"))
        total += size
        if i + 1 in (8, 16, 32, 64, 128):
            observations.append({"step": i + 1, "length": state["k"].size(2), "live_bytes": size,
                                 "cumulative_returned_bytes": total})
    return {"sizes": observations, "error": float((torch.stack(pieces, dim=1) - complete).abs().max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(20261220)
    data = replay(args.device)
    cache = kv(args.device)
    training = [train(args.device, dtype, dt) for dt in (.05, .5)
                for dtype in (torch.float32, torch.float16, torch.bfloat16)]
    print(json.dumps({"device": args.device, "replay": data, "kv": cache, "training": training},
                     ensure_ascii=False, allow_nan=False, indent=2))
    controls = all(c["logits"]["valid"]["max"] < 1e-9 and c["changed_rows"] == 0
                   and c["changed_tokens"] == 0
                   for c in data["cases"].values())
    return int(not (controls and cache["error"] < 1e-4 and all(r["pass"] for r in training)))


if __name__ == "__main__":
    sys.exit(main())
