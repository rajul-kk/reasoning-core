"""Which part of solving a problem does a published cut remove? Scores each part on the full model and on every cut.

python parts.py --out runs/parts_7B                  scores and verdict
python parts.py --out runs/parts_7B --verdict        verdict from saved scores
"""
import argparse
import hashlib
import json
import random
import re
import time
import urllib.request
from pathlib import Path

import torch

import tasks
import worked
from prune import mlps, peak_gb

DATA = Path(__file__).parent / "parts.json"  # GSM8K test rows 120-269 and the published cuts
TRIVIA = DATA.with_name("trivia.json")  # TriviaQA validation rows 200-349, downloaded on first use: its authors do not own the questions
TRIVIA_URL = "https://datasets-server.huggingface.co/rows?dataset=mandarjoshi%2Ftrivia_qa&config=rc.nocontext&split=validation"
TRIVIA_SHA = "d3921910d46fe872b68f23b8ecd296f8728e037c5e439e2c053ccf88152c0009"
ARMS = ("none", "math", "random0", "memory", "random1", "math heads", "math neurons", "random0 heads", "random0 neurons")
HALF_PARTS = ("problems", "working given", "last swap", "copying", "one of 2", "one of 8", "one of 16")
SOLVE = "Solve step by step and end with `ANSWER: <number>`.\n\nProblem: {}"
ASKED = "Solve step by step. Write out every calculation as an equation, such as 3 * 4 = 12. End with `ANSWER: <number>`.\n\nProblem: {}"
NUMBER = r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+"


def load():
    if not TRIVIA.exists():
        rows = []
        for offset, length in ((200, 100), (300, 50)):
            with urllib.request.urlopen(f"{TRIVIA_URL}&offset={offset}&length={length}", timeout=60) as reply:
                rows += [x["row"] for x in json.load(reply)["rows"]]
        text = json.dumps([{"question": r["question"], "answer": r["answer"]["value"], "aliases": r["answer"]["aliases"]} for r in rows],
                          ensure_ascii=False)
        if hashlib.sha256(text.encode()).hexdigest() != TRIVIA_SHA:
            raise ValueError("the downloaded TriviaQA rows differ from the ones this study used")
        TRIVIA.write_text(text, encoding="utf8")
    return json.loads(DATA.read_text(encoding="utf8")) | {"trivia": json.loads(TRIVIA.read_text(encoding="utf8"))}


def number(text):
    return float(text.replace(",", ""))


def last_answer(reply):
    """The published scoring: the number after ANSWER, or else the last number."""
    found = re.search(rf"ANSWER\s*:\s*\$?\s*({NUMBER})", reply, re.I)
    numbers = re.findall(NUMBER, reply)
    return number(found[1]) if found else number(numbers[-1]) if numbers else None


def problems(rows, form):
    return [{"prompt": form.format(r["question"]), "start": "", "want": number(r["answer"].split("####")[1].strip())} for r in rows]


def working(rows):
    """The correct solution up to the '=' of one calculation; the reply should go on with its result."""
    rng, out = random.Random(0), []
    for r in rows:
        steps = [m for m in re.finditer(r"=\s*\$?<<([^<>=]+)=([^<>]+)>>", r["answer"])
                 if re.search(r"\d\s*[-+*/]", m[1]) and re.fullmatch(NUMBER, m[2].strip())]
        if steps:
            m = rng.choice(steps)
            start = re.sub(r"<<[^<>]*>>", "", r["answer"][:m.start()]) + "="
            out.append({"prompt": SOLVE.format(r["question"]), "start": start, "want": number(m[2].strip()), "sum": m[1]})
    return out


def swap_table(q):
    """Who holds what at the start and after each swap."""
    holds = dict(re.findall(r"At the start, (\w+) has the (\w+)\.", q["text"]))
    holds = {p: holds[p] for p in sorted(holds)}
    lines, states = ["At the start:"], [dict(holds)]
    for a, b in re.findall(r"Then (\w+) and (\w+) swap", q["text"]):
        holds[a], holds[b] = holds[b], holds[a]
        lines.append(f"After {a} and {b} swap:")
        states.append(dict(holds))
    return lines, states


def pairs(d):
    return ", ".join(f"{k}: {v}" for k, v in d.items())


def last_swap(questions):
    out = []
    for q in questions:
        lines, states = swap_table(q)
        done = "\n".join(f"{line} {pairs(s)}" for line, s in zip(lines[:-1], states[:-1]))
        out.append({"prompt": f"{q['text']}\n\nWrite who has what at the start and after each swap, one line each.",
                    "start": f"{done}\n{lines[-1]}", "want": states[-1]})
    return out


def copying(n, given=8, wanted=6):
    rng, p, out = random.Random("copying"), tasks.pools("test"), []
    for _ in range(n):
        owners = dict(zip(rng.sample(p["things"], given), rng.sample(p["names"], given)))
        asked = rng.sample(list(owners), wanted)
        text = " ".join(f"The {t} belongs to {o}." for t, o in owners.items())
        task = f"Write who owns each of these, in this order, one per line, as 'thing: owner': {', '.join(asked)}."
        if wanted == 1:
            task = f"Who owns the {asked[0]}? Reply with only the name."
        out.append({"prompt": f"{text}\n\n{task}",
                    "start": "", "want": {t: owners[t] for t in asked}})
    return out


def trivia(rows, notes):
    """Short answers as published; with notes, the answer sits among those to four other questions."""
    rng, out = random.Random(1), []
    for r in rows:
        near = rng.sample([x for x in rows if x is not r], 4) + [r]
        rng.shuffle(near)
        given = "Notes:\n" + "\n".join(f"- {x['question']} {x['answer']}" for x in near) + "\n\n" if notes else ""
        out.append({"prompt": f"{given}Answer concisely with only the short factual answer.\n\nQuestion: {r['question']}", "start": "",
                    "want": [r["answer"], *r["aliases"]]})
    return out


def plain(text):
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", text.lower()).split())


def told(reply, want):
    """The first value written for each wanted key."""
    said = {}
    for k, v in re.findall(r"(\w+)[^\w\n]{0,4}:[^\w\n]{0,4}(?:the )?(\w+)", reply, re.I):
        said.setdefault(k.lower(), v.lower())
    return [said.get(k.lower()) == v.lower() for k, v in want.items()]


def right(part, x, reply):
    want = x["want"]
    if part in ("problems", "problems asked"):
        return last_answer(reply) == want
    if part == "working given":
        found = re.search(NUMBER, reply)
        return bool(found) and abs(number(found[0]) - want) < 1e-6
    if part == "swaps":
        return worked.choice(reply, x["question"], "steps") == want
    if part in ("last swap", "copying"):
        return all(told(reply, want))
    if part.startswith("one of"):
        owners = re.findall(r"belongs to (\w+)\.", x["prompt"])
        return [o for o in owners if re.search(rf"\b{o}\b", reply)] == list(want.values())
    said = f" {plain(reply)} "  # whole words, so that "O" is not found in "one"
    return any(f" {plain(a)} " in said for a in want if len(plain(a)) > 1 or a == want[0])


def build(data, n):
    """{part: (questions, longest reply in tokens)}"""
    rows, facts = data["problems"][:n], data["trivia"][:n]
    swaps = tasks.make("swaps", "test", n, 0, None)
    return {"problems": (problems(rows, SOLVE), 384), "problems asked": (problems(rows, ASKED), 384), "working given": (working(rows), 12),
            "swaps": ([{"prompt": worked.ask(q, "steps"), "start": "", "want": q["answer"], "question": q} for q in swaps], 384),
            "last swap": (last_swap(swaps), 48), "copying": (copying(n), 80),
            **{f"one of {k}": (copying(n, k, 1), 16) for k in (2, 8, 16)},
            "facts": (trivia(facts, False), 24), "facts in notes": (trivia(facts, True), 24)}


def random_like(cut, seed, n_neurons, n_heads):
    """As many neurons and heads in each layer, none of them from the cut itself."""
    rng = random.Random(seed)
    pick = lambda total, taken: sorted(rng.sample(sorted(set(range(total)) - set(taken)), len(taken)))
    return {i: {"neurons": pick(n_neurons, c["neurons"]), "heads": pick(n_heads, c["heads"])} for i, c in cut.items()}


def half(cut, kind):
    """Only the heads or only the neurons of a cut."""
    return {i: {"neurons": [], "heads": [], kind: c[kind]} for i, c in cut.items()}


def columns(model, i, c):
    """The output weights of a layer's listed neurons and heads."""
    attn = model.model.layers[int(i)].self_attn.o_proj.weight
    width = attn.shape[1] // model.config.num_attention_heads
    return ((mlps(model)[int(i)].down_proj.weight, c["neurons"]), (attn, [h * width + k for h in c["heads"] for k in range(width)]))


@torch.no_grad()
def switch_off(model, cut):
    """Zero the listed output weights; returns a function that puts them back."""
    saved = [(w, cols, w[:, cols].clone()) for i, c in cut.items() for w, cols in columns(model, i, c)]
    for i, c in cut.items():
        size = sum(w[:, cols].float().square().sum().item() for w, cols in columns(model, i, c)) ** 0.5
        if "size" in c and abs(size / c["size"] - 1) > 0.01:
            raise SystemExit(f"layer {i}: the published cut removes weights of size {c['size']:.3f}, this model has {size:.3f}")
    for w, cols, _ in saved:
        w[:, cols] = 0

    @torch.no_grad()
    def restore():
        for w, cols, old in saved:
            w[:, cols] = old
    return restore


def score(model, tok, parts, batch):
    out = {}
    for part, (xs, limit) in parts.items():
        t0 = time.time()
        said = worked.replies(model, tok, [x["prompt"] for x in xs], limit, batch, [x["start"] for x in xs])
        out[part] = {"correct": [int(right(part, x, text)) for x, (text, _) in zip(xs, said)], "replies": said, "seconds": time.time() - t0}
    return out


def percent(result, part):
    c = result[part]["correct"]
    return 100 * sum(c) / len(c)


def verdict(part, full, cut, randoms):
    """Lost: 20 points below both random cuts. Kept: within 10 of the full model. A part the full model cannot do says nothing."""
    if full < 85 and part != "facts":
        return "not usable"
    if all(cut <= r - 20 for r in randoms):
        return "lost"
    return "kept" if cut >= full - 10 else "unclear"


def rescored(result, parts):
    """The same replies read again, so that every arm is read by the present rules."""
    return {p: r | {"correct": [int(right(p, x, text)) for x, (text, _) in zip(parts[p][0], r["replies"])]} for p, r in result.items()}


def report(results):
    for part in results["none"]:
        p = {a: percent(r, part) for a, r in results.items() if part in r}
        said = {}
        for a in ("math", "math heads", "math neurons"):
            randoms = [p[r] for r in ("random0", "random1", a.replace("math", "random0")) if r in p]
            if a in p and randoms:
                said[a] = verdict(part, p["none"], p[a], randoms)
        print(f"{part:15}", " ".join(f"{a} {v:5.1f}" for a, v in p.items()), said)
    for a, r in results.items():
        for part in {"problems", "problems asked"} & set(r):
            wrote = [bool(re.search(r"=\s*[^\d\n]{0,3}\d", text)) for text, _ in r[part]["replies"]]
            print(f"{a}, {part}: {100 * sum(wrote) / len(wrote):.0f}% of replies write a calculation")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", required=True, help="one file per arm; parts already in it are skipped")
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--n", type=int, default=150, help="questions per part")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--verdict", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = load()
    parts = build(data, args.n)
    if not args.verdict:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype),
                                                     device_map="auto" if torch.cuda.is_available() else None).eval()
        math = data["cuts"]["math"]
        cuts = {"none": {}, **data["cuts"], **{f"random{s}": random_like(math, s, model.config.intermediate_size, model.config.num_attention_heads) for s in (0, 1)}}
        cuts |= {f"{arm} {kind}": half(cuts[arm], kind) for arm in ("math", "random0") for kind in ("heads", "neurons")}
        for arm in args.arms:
            saved = json.loads((out / f"{arm}.json").read_text(encoding="utf8")) if (out / f"{arm}.json").exists() else {}
            restore = switch_off(model, cuts[arm])
            result = saved | score(model, tok, {p: x for p, x in parts.items() if p not in saved and (" " not in arm or p in HALF_PARTS)}, args.batch)
            restore()
            torch.cuda.empty_cache()
            (out / f"{arm}.json").write_text(json.dumps(result), encoding="utf8")
            print(arm, {p: (round(percent(result, p), 1), round(r["seconds"])) for p, r in result.items()}, f"peak {peak_gb():.1f} GB", flush=True)
    report({a: rescored(json.loads((out / f"{a}.json").read_text(encoding="utf8")), parts) for a in ARMS if (out / f"{a}.json").exists()})


if __name__ == "__main__":
    main()
