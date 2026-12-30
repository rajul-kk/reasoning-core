"""Remove MLP neurons from a Qwen2 model, refit the kept output weights, and score the questions.

python prune.py --out runs/pilot05 --n 50 --configs none:0 reasoning:80 recall:80 random0:80 reasoning-raw:80 none:100
python prune.py --out runs/curve_7B --written --model Qwen/Qwen2.5-7B-Instruct --dtype float16 --configs none:0 reasoning-even:80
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
WRITTEN = ("category", "swaps", "recall", "chain")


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
def watch(model, docs, layers, see):
    """Read every document, handing each listed layer's MLP activations to see(layer, domain, activations)."""
    def hook(i, domain):
        def read(_, args):  # returns nothing: a returned value would replace the layer's input
            see(i, domain, args[0].flatten(0, 1).float())
        return read

    for domain, rows in docs.items():
        handles = [mlps(model)[i].down_proj.register_forward_pre_hook(hook(i, domain)) for i in layers]
        for r in rows:
            model.model(input_ids=r[None], use_cache=False)
        for h in handles:
            h.remove()


def calibrate(model, docs):
    """Mean |activation| per neuron and domain."""
    n = mlps(model)[0].down_proj.in_features
    means = {d: torch.zeros(len(mlps(model)), n) for d in docs}
    total = {d: sum(r.numel() for r in rows) for d, rows in docs.items()}

    def see(i, domain, h):
        means[domain][i] += h.abs().sum(0).cpu() / total[domain]
    watch(model, docs, range(len(mlps(model))), see)
    return means


@torch.no_grad()
def repair(model, docs, masks, cache, at_once=6):
    """Refit the unpruned model's output weights for every mask, weighing each domain alike; one file per mask and layer.

    The activation cross-products are large, so `at_once` layers are read per pass, spaced out so that two GPUs share
    them, and wait in main memory while one layer at a time is refitted.
    """
    layers = mlps(model)
    n = layers[0].down_proj.in_features
    total = {d: sum(r.numel() for r in rows) for d, rows in docs.items()}
    cache.mkdir(parents=True, exist_ok=True)
    passes = -(-len(layers) // at_once)
    for part in (range(len(layers))[i::passes] for i in range(passes)):
        gram = {i: torch.zeros(n, n, device=layers[i].down_proj.weight.device) for i in part}
        watch(model, docs, part, lambda i, d, h: gram[i].addmm_(h.T, h, alpha=1 / len(docs) / total[d]))
        for i in part:
            gram[i] = gram[i].cpu()
        torch.cuda.empty_cache()
        for i in part:
            weight, g = layers[i].down_proj.weight, gram.pop(i)
            g = g.to(weight.device)
            for name, mask in masks.items():
                keep = mask[i].to(weight.device)
                torch.save(refit(weight, g, keep)[:, keep].to(weight.dtype).cpu(), cache / f"{name}_{i}.pt")
            del g
            torch.cuda.empty_cache()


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
    rows = gram[keep]
    a, b = rows[:, keep], rows[:, ~keep] @ w[:, ~keep].T
    del rows
    scale = a.diagonal().clamp_min(1e-12)
    a.diagonal().add_(RIDGE * scale)
    d = scale.rsqrt()
    a.mul_(d[:, None]).mul_(d[None])
    b *= d[:, None]
    low, failed = torch.linalg.cholesky_ex(a)
    if failed:  # 32-bit rounding can make a large matrix look singular; the GPU has no room for it in 64-bit
        a, b = a.cpu().double(), b.cpu().double()
        low = torch.linalg.cholesky(a)
    out[:, keep] = w[:, keep] + (torch.cholesky_solve(b, low).to(d) * d[:, None]).T
    return out


@torch.no_grad()
def apply(model, originals, mask, repaired=None):
    """Zero the dropped columns; `repaired` is the start of the file names holding the refitted kept ones."""
    for i, m in enumerate(mlps(model)):
        w = originals[i] * mask[i]
        if repaired:
            w[:, mask[i]] = torch.load(f"{repaired}_{i}.pt")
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


def evaluate_written(model, tok, questions, batch, limit):
    """Every family is answered in the same written form, so a long reply costs recall and reasoning alike."""
    import worked  # here because worked.py imports this file
    result = {}
    for family, rows in questions.items():
        t0 = time.time()
        said = worked.replies(model, tok, [worked.ask(q, "steps") for q in rows], limit, batch)
        picked = [worked.choice(text, q, "steps") for (text, _), q in zip(said, rows)]
        result[family] = {"correct": [int(p == q["answer"]) for p, q in zip(picked, rows)], "picked": picked,
                          "replies": said, "seconds": time.time() - t0}
    return result


def written_documents(model, tok, domain, n, seed, first, batch, limit):
    """Chats with the model's own written replies: calib-split reasoning or fact questions, or everyday requests."""
    import worked
    families = tasks.USED if domain == "reasoning" else ("recall",)
    prompts = tasks.EVERYDAY[:n] if domain == "everyday" else [
        worked.ask(q, "steps") for f in families for q in tasks.make(f, "calib", n // len(families), seed, first)]
    said = worked.replies(model, tok, prompts, limit, batch)
    return [worked.chat(tok, p) + text + tok.eos_token for p, (text, _) in zip(prompts, said)]


def name(config):
    return config.replace(":", "_")


def repaired(config):
    return not config.startswith("none") and "raw" not in config.split(":")[0].split("-")


def peak_gb():
    import psutil
    info = psutil.Process().memory_info()
    gpus = [torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]
    print("peak GB, main memory then each GPU:", *(round(x / 1e9, 1) for x in (getattr(info, "peak_wset", info.rss), *gpus)))
    return max(getattr(info, "peak_wset", info.rss), *gpus, 0) / 1e9


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--configs", nargs="+", default=["none:0"], help="arm:percent removed; arms none, reasoning, "
                    "recall, randomN; add -even to rank layers on an equal footing, -raw to skip the refit")
    ap.add_argument("--written", action="store_true", help="score and calibrate on chat replies that write out the steps")
    ap.add_argument("--limit", type=int, default=512, help="longest written reply, in tokens")
    ap.add_argument("--cache", help="folder for the refitted weights, up to 4 GB per model at 7B; default OUT/cache")
    ap.add_argument("--families", nargs="+", choices=tasks.FAMILIES)
    ap.add_argument("--n", type=int, default=200, help="questions per family and condition")
    ap.add_argument("--docs", type=int, default=60, help="calibration documents per domain")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if any(c.startswith("none") and c not in ("none:0", "none:100") for c in args.configs):
        ap.error("the 'none' arm is only for 0 and 100 percent")
    args.families = args.families or (WRITTEN if args.written else tasks.FAMILIES)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    first = functools.cache(lambda s: tok(" " + s, add_special_tokens=False)["input_ids"][0])
    questions = ({f: tasks.make(f, "test", args.n, args.seed, first) for f in args.families} if args.written
                 else tasks.suite(args.n, args.seed, first, args.families))
    code = hashlib.sha256(b"".join((HERE / f).read_bytes() for f in ("facts.py", "tasks.py", "prune.py", "worked.py"))).hexdigest()[:12]
    setup = {k: getattr(args, k) for k in ("model", "n", "docs", "dtype", "seed", "written", "limit")} | {"families": list(args.families), "code": code}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = out / "setup.json"
    if stamp.exists() and json.loads(stamp.read_text()) != setup:
        raise SystemExit(f"{out} holds results from other code or settings; use a new --out")
    stamp.write_text(json.dumps(setup, indent=1))

    todo = [c for c in args.configs if not (out / f"{name(c)}.json").exists()]
    print("already done:", [c for c in args.configs if c not in todo])
    if not todo:
        return
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype), low_cpu_mem_usage=True,
                                                 device_map="auto" if torch.cuda.is_available() else None).eval()
    if not torch.cuda.is_available() and args.dtype != "float32":
        compute_in_float32(model)
    originals = [m.down_proj.weight.detach().cpu().clone() for m in mlps(model)]
    everything = torch.ones(len(originals), originals[0].shape[1], dtype=torch.bool)
    cache = Path(args.cache or out / "cache")
    masks = {c: everything if c == "none:0" else ~everything for c in todo if c.startswith("none")}
    if len(masks) < len(todo):
        t0, texts = time.time(), {}
        for d in ("reasoning", "recall", "everyday") if args.written else ("reasoning", "recall"):
            texts[d] = (written_documents(model, tok, d, args.docs, args.seed, first, args.batch, args.limit)
                        if args.written else tasks.calibration(d, args.docs, args.seed, first))
        torch.cuda.empty_cache()
        device = model.get_input_embeddings().weight.device
        docs = {d: [tok(x, add_special_tokens=False, return_tensors="pt")["input_ids"][0].to(device) for x in v]
                for d, v in texts.items()}
        times = {"write": time.time() - t0}
        scores = rankings(model, calibrate(model, docs))
        masks |= {c: kept(scores, c.split(":")[0], float(c.split(":")[1])) for c in todo if c not in masks}
        for c, mask in masks.items():
            torch.save(mask, out / f"{name(c)}.mask.pt")
        repair(model, docs, {name(c): masks[c] for c in masks if repaired(c)}, cache)
        times["all"] = time.time() - t0
        (out / "calibration.json").write_text(json.dumps(
            {"seconds": times, "tokens": {d: sum(x.numel() for x in v) for d, v in docs.items()}, "texts": texts}))
        del docs
        print("prepared", {k: round(v) for k, v in times.items()}, f"peak {peak_gb():.1f} GB", flush=True)
    for config in todo:
        torch.cuda.empty_cache()
        apply(model, originals, masks[config], cache / name(config) if repaired(config) else None)
        info = {"kept_per_layer": masks[config].sum(1).tolist()}
        t0 = time.time()
        result = (evaluate_written(model, tok, questions, args.batch, args.limit) if args.written
                  else evaluate(model, tok, questions, args.batch))
        info |= {"eval_seconds": time.time() - t0, "peak_gb": peak_gb()}
        (out / f"{name(config)}.json").write_text(json.dumps({"config": config, **info, "results": result}))
        print(config, {k: round(v, 1) for k, v in info.items() if isinstance(v, float)},
              {k: round(sum(v["correct"]) / len(v["correct"]), 2) for k, v in result.items()}, flush=True)


if __name__ == "__main__":
    main()
