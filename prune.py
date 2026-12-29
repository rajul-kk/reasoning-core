"""Remove MLP neurons from a Qwen2 model, refit the kept output weights, and score the questions.

python prune.py --out runs/pilot05 --n 50 --configs none:0 reasoning:80 recall:80 random0:80 reasoning-raw:80 none:100
"""
import argparse
import functools
import hashlib
import json
import time
from pathlib import Path

import torch

import tasks

HERE = Path(__file__).parent
RIDGE = 0.01


def mlps(model):
    return [layer.mlp for layer in model.model.layers]


def batches(rows, size):
    for i in range(0, len(rows), size):
        yield rows[i:i + size]


def compute_in_float32(model):
    """Keep 16-bit weights but multiply in 32-bit: about 8 times faster on a CPU without native bfloat16."""
    def forward(self, x):
        bias = None if self.bias is None else self.bias.float()
        return torch.nn.functional.linear(x.float(), self.weight.float(), bias).to(x.dtype)
    for m in model.model.modules():
        if isinstance(m, torch.nn.Linear):
            m.forward = forward.__get__(m)


def pad(rows, device):
    width = max(map(len, rows))
    ids = torch.tensor([r + [0] * (width - len(r)) for r in rows], device=device)
    mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows], device=device)
    return ids, mask


@torch.no_grad()
def calibrate(model, docs, cache, at_once=6):
    """Mean |activation| per neuron and domain; activation cross-products over both domains, one file per layer.

    The cross-products are large, so only `at_once` layers are held per pass over the documents.
    """
    layers = mlps(model)
    n = layers[0].down_proj.in_features
    means = {d: torch.zeros(len(layers), n) for d in docs}
    cache.mkdir(parents=True, exist_ok=True)
    for part in batches(range(len(layers)), at_once):
        gram = {i: torch.zeros(n, n, device=layers[i].down_proj.weight.device) for i in part}

        def hook(i, domain, total, gram=gram):
            def add(_, args):
                h = args[0].reshape(-1, n).float()
                means[domain][i] += h.abs().sum(0).cpu() / total
                gram[i].addmm_(h.T, h, alpha=0.5 / total)
            return add

        for domain, rows in docs.items():
            total = sum(r.numel() for r in rows)
            handles = [layers[i].down_proj.register_forward_pre_hook(hook(i, domain, total)) for i in part]
            for r in rows:
                model.model(input_ids=r[None], use_cache=False)
            for h in handles:
                h.remove()
        for i, g in gram.items():
            torch.save(g.cpu(), cache / f"gram_{i}.pt")
    torch.save(means, cache / "means.pt")
    return means


def rankings(model, means):
    norms = torch.stack([m.down_proj.weight.detach().float().norm(dim=0).cpu() for m in mlps(model)])
    return {d: means[d] * norms for d in means}


def kept(scores, arm, percent):
    """Boolean layer x neuron mask. Random arms keep as many per layer as the reasoning arm; -even scales out layer size."""
    name, *flags = arm.split("-")
    base = scores["recall" if name == "recall" else "reasoning"]
    if "even" in flags:
        base = base / base.mean(1, keepdim=True)
    n = base.numel() - round(base.numel() * percent / 100)
    mask = torch.zeros(base.numel(), dtype=torch.bool)
    mask[base.flatten().topk(n).indices] = True
    mask = mask.view_as(base)
    if name.startswith("random"):
        g = torch.Generator().manual_seed(int(name.removeprefix("random")))
        for row in mask:
            count = int(row.sum())
            row.zero_()
            row[torch.randperm(len(row), generator=g)[:count]] = True
    return mask


def refit(weight, gram, keep):
    """Ridge toward the original weights: the kept columns take over what the dropped ones wrote."""
    w = weight.float()
    out = torch.zeros_like(w)
    if keep.all() or not keep.any():
        out[:, keep] = w[:, keep]
        return out
    a = gram[keep][:, keep]
    scale = a.diagonal().clamp_min(1e-12)
    a.diagonal().add_(RIDGE * scale)
    d = scale.rsqrt()
    a.mul_(d[:, None]).mul_(d[None])
    b = (gram[keep][:, ~keep] @ w[:, ~keep].T) * d[:, None]
    out[:, keep] = w[:, keep] + (torch.cholesky_solve(b, torch.linalg.cholesky(a)) * d[:, None]).T
    return out


@torch.no_grad()
def apply(model, originals, mask, cache, repair):
    for i, m in enumerate(mlps(model)):
        w, keep = originals[i].to(m.down_proj.weight.device), mask[i].to(m.down_proj.weight.device)
        if repair and not keep.all() and keep.any():
            w = refit(w, torch.load(cache / f"gram_{i}.pt", mmap=True).to(w.device), keep)
        else:
            w = w * keep
        m.down_proj.weight.copy_(w)


@torch.no_grad()
def option_scores(model, tok, rows, batch):
    """Log-probability of each option's first token after each prompt; shared examples are read once."""
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    device = model.get_input_embeddings().weight.device
    out = [None] * len(rows)
    for prefix in dict.fromkeys(r[0] for r in rows):
        where = sorted((i for i, r in enumerate(rows) if r[0] == prefix), key=lambda i: len(rows[i][1]))
        head = enc(prefix)
        for part in batches(where, batch):
            ids, mask = pad([enc(rows[i][1]) for i in part], device)
            past = None
            if head:
                past = model.model(input_ids=torch.tensor([head], device=device), use_cache=True).past_key_values
                past.batch_repeat_interleave(len(part))
                mask = torch.cat([torch.ones(len(part), len(head), dtype=mask.dtype, device=device), mask], 1)
            hidden = model.model(input_ids=ids, attention_mask=mask, past_key_values=past, use_cache=bool(head))[0]
            last = mask.sum(1) - len(head) - 1
            hidden = hidden[torch.arange(len(part), device=hidden.device), last.to(hidden.device)]
            logp = model.lm_head(hidden).float().log_softmax(-1).cpu()
            for row, i in zip(logp, part):
                out[i] = [row[enc(" " + o)[0]].item() for o in rows[i][2]["options"]]
    return out


def evaluate(model, tok, questions, batch):
    result = {}
    for (family, condition), rows in questions.items():
        scores = option_scores(model, tok, rows, batch)
        result[f"{family} | {condition}"] = {
            "correct": [int(max(range(4), key=s.__getitem__) == r[2]["answer"]) for s, r in zip(scores, rows)],
            "scores": scores}
    return result


def peak_gb():
    import psutil
    info = psutil.Process().memory_info()
    return max(getattr(info, "peak_wset", info.rss), torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0) / 1e9


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--configs", nargs="+", default=["none:0"], help="arm:percent removed; arms none, reasoning, "
                    "recall, randomN; add -even to rank layers on an equal footing, -raw to skip the refit")
    ap.add_argument("--families", nargs="+", default=tasks.FAMILIES, choices=tasks.FAMILIES)
    ap.add_argument("--n", type=int, default=200, help="questions per family and condition")
    ap.add_argument("--docs", type=int, default=60, help="calibration documents per domain")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    first = functools.cache(lambda s: tok(" " + s, add_special_tokens=False)["input_ids"][0])
    questions = tasks.suite(args.n, args.seed, first, args.families)
    code = hashlib.sha256(b"".join((HERE / f).read_bytes() for f in ("facts.py", "tasks.py", "prune.py"))).hexdigest()[:12]
    setup = {k: getattr(args, k) for k in ("model", "n", "docs", "dtype", "seed")} | {"families": list(args.families), "code": code}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = out / "setup.json"
    if stamp.exists() and json.loads(stamp.read_text()) != setup:
        raise SystemExit(f"{out} holds results from other code or settings; use a new --out")
    stamp.write_text(json.dumps(setup, indent=1))

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype), low_cpu_mem_usage=True,
                                                 device_map="auto" if torch.cuda.is_available() else None).eval()
    if not torch.cuda.is_available() and args.dtype != "float32":
        compute_in_float32(model)
    cache, scores = out / "cache", None
    originals = [m.down_proj.weight.detach().cpu().clone() for m in mlps(model)]
    for config in args.configs:
        arm, percent = config.split(":")
        path = out / f"{arm}_{percent}.json"
        if path.exists():
            print(config, "already done")
            continue
        t0 = time.time()
        percent = float(percent)
        info = {}
        everything = torch.ones(len(originals), originals[0].shape[1], dtype=torch.bool)
        if arm == "none":
            if percent not in (0, 100):
                raise SystemExit("the 'none' arm is only for 0 and 100 percent")
            mask = everything if percent == 0 else ~everything
        else:
            if scores is None:
                apply(model, originals, everything, cache, False)
                if not (cache / "means.pt").exists():
                    docs = {}
                    for d in ("reasoning", "recall"):
                        ids = [tok(x, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                               for x in tasks.calibration(d, args.docs, args.seed, first)]
                        docs[d] = [x.to(model.get_input_embeddings().weight.device) for x in ids]
                    calibrate(model, docs, cache)
                    info["calibration_tokens"] = {d: sum(x.numel() for x in v) for d, v in docs.items()}
                scores = rankings(model, torch.load(cache / "means.pt"))
            mask = kept(scores, arm, percent)
            torch.save(mask, out / f"{arm}_{percent:g}.mask.pt")
        info["kept_per_layer"] = mask.sum(1).tolist()
        apply(model, originals, mask, cache, "raw" not in arm.split("-"))
        info["prepare_seconds"] = time.time() - t0
        t0 = time.time()
        result = evaluate(model, tok, questions, args.batch)
        info |= {"eval_seconds": time.time() - t0, "peak_gb": peak_gb()}
        path.write_text(json.dumps({"config": config, **info, "results": result}))
        print(config, {k: round(v, 1) for k, v in info.items() if isinstance(v, float)},
              {k: round(sum(v["correct"]) / len(v["correct"]), 2) for k, v in result.items()}, flush=True)


if __name__ == "__main__":
    main()
