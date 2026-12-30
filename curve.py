"""Apply the rules of design.md, "First curve for 7B", to a finished curve.

python curve.py runs/curve_7B
"""
import functools
import json
import re
import sys
from math import comb
from pathlib import Path

LEVELS = (20, 40, 60, 80)
ARMS = ("reasoning", "recall", "random0")


def sign_p(a, b):
    """Two-sided exact sign test on paired right/wrong lists."""
    wins, losses = sum(x > y for x, y in zip(a, b)), sum(x < y for x, y in zip(a, b))
    n = wins + losses
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n)


def holm(ps):
    out, high = {}, 0.0
    for rank, (key, p) in enumerate(sorted(ps.items(), key=lambda x: x[1])):
        high = out[key] = max(high, min(1.0, (len(ps) - rank) * p))
    return out


def names_all(result, options):
    """Share of replies that name every listed option."""
    hits = [all(re.search(rf"\b{re.escape(o)}\b", text, re.I) for o in four)
            for (text, _), four in zip(result["replies"], options)]
    return sum(hits) / len(hits)


def rate(result):
    return sum(result["correct"]) / len(result["correct"])


def read(full, pruned, options):
    """Verdict per level; `pruned` maps (arm, level) to results, and a level missing an arm is left out."""
    levels = [p for p in LEVELS if all((arm, p) in pruned for arm in ARMS)]
    swaps = {k: v["swaps"] for k, v in pruned.items()}
    beaten = holm({p: max(sign_p(swaps["reasoning", p]["correct"], swaps[arm, p]["correct"]) for arm in ARMS[1:]) for p in levels})
    fluent = {k: names_all(v, options) >= 0.8 * names_all(full["swaps"], options) for k, v in swaps.items()}
    out = {}
    for p in levels:
        mine = rate(swaps["reasoning", p])
        wins = beaten[p] < 0.05 and all(mine > rate(swaps[arm, p]) for arm in ARMS[1:])
        kept = (mine - 0.25) / (rate(full["swaps"]) - 0.25)
        out[p] = {"holm_p": beaten[p], "beats_both": wins, "retained": kept, "fluent": {arm: fluent[arm, p] for arm in ARMS},
                  "core": wins and kept >= 0.5 and fluent["reasoning", p]}
    split = holm({p: sign_p(pruned["recall", p]["recall"]["correct"], pruned["reasoning", p]["recall"]["correct"])
                  for p in levels if out[p]["core"]})
    for p, q in split.items():
        out[p]["separation_p"] = q
        out[p]["separate"] = q < 0.05 and rate(pruned["recall", p]["recall"]) > rate(pruned["reasoning", p]["recall"])
    return out


def main():
    from transformers import AutoTokenizer

    import tasks
    import worked
    folder = Path(sys.argv[1])
    setup = json.loads((folder / "setup.json").read_text())
    tok = AutoTokenizer.from_pretrained(setup["model"])
    first = functools.cache(lambda s: tok(" " + s, add_special_tokens=False)["input_ids"][0])
    questions = {f: tasks.make(f, "test", setup["n"], setup["seed"], first) for f in setup["families"]}
    options = [q["options"] for q in questions["swaps"]]

    def load(path):
        """Scores read again from the saved replies, so a repair of the answer reader needs no new run."""
        results = json.loads(path.read_text())["results"]
        for family, result in results.items():
            result["picked"] = [worked.choice(text, q, "steps") for (text, _), q in zip(result["replies"], questions[family])]
            result["correct"] = [int(p == q["answer"]) for p, q in zip(result["picked"], questions[family])]
        return results

    full = load(folder / "none_0.json")
    pruned = {(arm, p): load(f) for arm in ARMS for p in LEVELS
              if (f := folder / f"{arm}-even_{p}.json").exists()}
    print("right % (no answer) | " + " | ".join(full) + " | swaps replies naming all four objects")
    for name, result in {"full": full, **{f"{arm} {p}": pruned[arm, p] for p in LEVELS for arm in ARMS if (arm, p) in pruned}}.items():
        print(name, *(f"{100 * rate(v):.0f} ({v['picked'].count(None)})" for v in result.values()),
              f"{100 * names_all(result['swaps'], options):.0f}%", sep=" | ")
    verdict = read(full, pruned, options)
    for p, v in verdict.items():
        print(p, v)
    (folder / "verdict.json").write_text(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()
