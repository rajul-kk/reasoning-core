"""python -m pytest -q test_core.py"""
import copy
import functools
import re
import weakref
from collections import Counter

import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

import curve
import prune
import tasks
import worked

TOK = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)


@functools.cache
def tokens(s):
    return TOK(" " + s, add_special_tokens=False)["input_ids"]


def first(s):
    return tokens(s)[0]


SYNTHETIC = [f for f in tasks.FAMILIES if f not in ("recall", "chain")]


@pytest.mark.parametrize("family", tasks.FAMILIES)
def test_options_are_distinct_and_answers_balanced(family):
    qs = tasks.make(family, "test", 2000, 0, first)
    for q in qs:
        assert len(q["options"]) == 4 and len({first(o) for o in q["options"]}) == 4
        if family in SYNTHETIC:
            assert all(len(tokens(o)) == 1 for o in q["options"])
    place = Counter(q["answer"] for q in qs)
    assert all(abs(place[i] / len(qs) - 0.25) < 0.12 for i in range(4))


@pytest.mark.parametrize("family", SYNTHETIC)
def test_shortcuts_score_near_chance(family):
    qs = tasks.make(family, "test", 3000, 0, first)
    hits = Counter()
    for q in qs:
        words = re.findall(r"\w+", q["text"])
        at = {o: [i for i, w in enumerate(words) if w == o] for o in q["options"]}
        right = q["options"][q["answer"]]
        if family == "directions":
            seen = {w for w in words if w in ("north", "south", "east", "west")}
            fits = [o for o in q["options"] if o[:5] in seen and o[5:] in seen]
            hits["words as stated"] += (right in fits) / len(fits)
            hits["one fixed answer"] += right == "northeast"
            continue
        assert len({len(v) for v in at.values()}) == 1, "options differ in how often they are mentioned"
        hits["first mentioned"] += right == min(at, key=lambda o: at[o][0])
        hits["last mentioned"] += right == max(at, key=lambda o: at[o][-1])
        hits["alphabetical"] += right == min(at)
        if family == "ordering":
            score = Counter()
            for x, w, y in re.findall(r"(\w+) is (\w+) than (\w+)", q["text"]):
                up = 1 if w in ("taller", "older", "faster", "heavier") else -1
                score[x] += up
                score[y] -= up
            best = max if re.search("tallest|oldest|fastest|heaviest", q["ask"]) else min
            fits = [o for o in at if score[o] == best(score[x] for x in at)]
            hits["most comparisons won"] += (right in fits) / len(fits)
            pairs = re.findall(r"(\w+) is \w+ than (\w+)", q["text"])
            strangers = {o: sum(o in (x, y) and not {x, y} <= set(at) for x, y in pairs) for o in at}
            pick = min if "second" in q["ask"] else max
            fits = [o for o in at if strangers[o] == pick(strangers.values())]
            hits["compared with unlisted people"] += (right in fits) / len(fits)
        if family == "swaps":
            who = re.search(r"end, (\w+) has", q["ask"]).group(1)
            start = dict(re.findall(r"start, (\w+) has the (\w+)", q["text"]))
            moves = re.findall(r"Then (\w+) and (\w+) swap", q["text"])
            partner = [y if x == who else x for x, y in moves if who in (x, y)][-1]
            hits["never moved"] += right == start[who]
            hits["last partner's first object"] += right == start[partner]
            hits["by number of swaps"] += right == start[who if sum(who in m for m in moves) == 2 else partner]
        asked = [w for w in re.findall(r"\w+", q["ask"]) if w not in q["options"] and w in words and w[0].isupper()]
        if asked and family == "category":
            spot = words.index(asked[0])
            hits["nearest to the asked name"] += right == min(at, key=lambda o: min(abs(i - spot) for i in at[o]))
    assert hits and all(v / len(qs) < 0.35 for v in hits.values()), {k: round(v / len(qs), 3) for k, v in hits.items()}


def test_three_step_directions_need_the_middle_statement():
    for q in tasks.make("directions", "test", 2000, 0, first):
        ends = re.search(r"from the (\w+), the (\w+) is", q["ask"]).groups()
        outer = [w for x, w, y in re.findall(r"The (\w+) is (\w+) of the (\w+)", q["text"]) if x in ends or y in ends]
        assert q["steps"] == 2 or len({w in ("north", "south") for w in outer}) == 1, q


def test_every_example_set_is_used():
    s = tasks.suite(200, 0, first)
    assert all(len({r[0] for r in s[f, "examples"]}) == 4 for f in tasks.FAMILIES)


def solve_ordering(q):
    above = {(a, b) if w in ("taller", "older", "faster", "heavier") else (b, a)
             for a, w, b in re.findall(r"(\w+) is (\w+) than (\w+)", q["text"])}
    rank = {o: 0 for o in q["options"]}
    for _ in range(6):
        above |= {(a, d) for a, b in above for c, d in above if b == c}
    rank = {o: sum((x, o) in above for x in q["options"]) for o in q["options"]}
    word = re.search(r"the ((?:second )?\w+) is$", q["ask"]).group(1)
    top = word.split()[-1] in ("tallest", "oldest", "fastest", "heaviest")
    want = (1 if "second" in word else 0) if top else (2 if "second" in word else 3)
    return next(o for o, r in rank.items() if r == want)


def solve_category(q):
    is_a = dict(re.findall(r"(\w+) is a (\w+)\.", q["text"]))
    color = {k: c for k, c in re.findall(r"Every (\w+) is (\w+)\.", q["text"]) if c != "a"}
    x = re.search(r"of (\w+) is$", q["ask"]).group(1)
    while x not in color:
        x = is_a[x]
    return color[x]


def solve_swaps(q):
    has = dict(re.findall(r"start, (\w+) has the (\w+)", q["text"]))
    for a, b in re.findall(r"Then (\w+) and (\w+) swap", q["text"]):
        has[a], has[b] = has[b], has[a]
    return has[re.search(r"end, (\w+) has", q["ask"]).group(1)]


def solve_directions(q):
    step = {"north": (0, 1), "south": (0, -1), "east": (1, 0), "west": (-1, 0)}
    links = re.findall(r"The (\w+) is (\w+) of the (\w+)", q["text"])
    start, end = re.search(r"from the (\w+), the (\w+) is", q["ask"]).groups()
    at = {start: (0, 0)}
    for _ in links:
        for a, w, b in links:
            dx, dy = step[w]
            if b in at:
                at[a] = (at[b][0] + dx, at[b][1] + dy)
            elif a in at:
                at[b] = (at[a][0] - dx, at[a][1] - dy)
    x, y = at[end]
    return ("north" if y > 0 else "south") + ("east" if x > 0 else "west")


def solve_lookup(q):
    return dict(re.findall(r"The (\w+) belongs to (\w+)", q["text"]))[re.search(r"of the (\w+) is$", q["ask"]).group(1)]


@pytest.mark.parametrize("family", SYNTHETIC)
def test_answers_follow_from_the_text(family):
    for q in tasks.make(family, "test", 500, 1, first):
        assert globals()[f"solve_{family}"](q) == q["options"][q["answer"]], q


def test_chain_answers_match_the_given_facts():
    for q in tasks.make("chain", "test", 500, 0, first):
        inside = dict(re.findall(r"The city of ([^.]+?) is in ([^.]+)\.", q["given"]))
        capital = dict(re.findall(r"The capital of ([^.]+?) is ([^.]+)\.", q["given"]))
        city = re.search(r"city of (.+) is$", q["ask"]).group(1)
        assert capital[inside[city]] == q["options"][q["answer"]]


def test_splits_share_no_names_or_facts():
    for key in tasks.pools("test"):
        a, b, c = ({str(x) for x in tasks.pools(s)[key]} for s in tasks.SPLITS)
        assert not (a & b or a & c or b & c) and min(map(len, (a, b, c))) >= 4, key


def test_everyday_requests_name_no_test_word():
    asked = {w for p in tasks.EVERYDAY for w in re.findall(r"\w+", p.lower())}
    assert len(set(tasks.EVERYDAY)) == 90
    assert not asked & {str(x).lower() for pool in tasks.pools("test").values() for x in pool}


def test_suite_reuses_the_same_questions_in_every_condition():
    s = tasks.suite(40, 0, first)
    for family in tasks.FAMILIES:
        assert [r[2] for r in s[family, "no examples"]] == [r[2] for r in s[family, "examples"]]
        assert all(r[0].count("\n\n") == 4 for r in s[family, "examples"])


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    return Qwen2ForCausalLM(Qwen2Config(vocab_size=len(TOK), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                                        num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)).eval()


@pytest.fixture(scope="module")
def calibrated(tiny):
    docs = {d: [torch.tensor(TOK(x)["input_ids"]) for x in tasks.calibration(d, 4, 0, first)] for d in ("reasoning", "recall")}
    return docs, prune.rankings(tiny, prune.calibrate(tiny, docs))


def test_zero_percent_is_the_original_and_hundred_removes_the_mlp(tiny, calibrated, tmp_path):
    docs, scores = calibrated
    x = torch.arange(50)[None]
    before, originals = tiny(x).logits.detach(), [m.down_proj.weight.detach().clone() for m in prune.mlps(tiny)]
    masks = {str(p): prune.kept(scores, "reasoning", p) for p in (0, 50, 100)}
    prune.repair(tiny, docs, masks, tmp_path)
    for p, same in (("0", True), ("50", False), ("100", False), ("0", True)):
        prune.apply(tiny, originals, masks[p], tmp_path / p)
        assert torch.equal(tiny(x).logits, before) == same
        assert all(not m.down_proj.weight[:, ~k].any() for m, k in zip(prune.mlps(tiny), masks[p]))


def test_masks_have_the_right_size_and_random_matches_layers(calibrated):
    scores = calibrated[1]
    a, r, s = (prune.kept(scores, arm, 80) for arm in ("reasoning", "random0", "random1"))
    assert a.sum() == r.sum() == 192 - round(192 * 0.8)
    assert torch.equal(a.sum(1), r.sum(1)) and not torch.equal(r, s)
    assert set(a.flatten().nonzero().flatten().tolist()) == set(scores["reasoning"].flatten().topk(int(a.sum())).indices.tolist())


def test_refit_lowers_the_output_error(tiny, calibrated, monkeypatch):
    docs, scores = calibrated
    mlp, keep = prune.mlps(tiny)[1], prune.kept(scores, "random0", 50)[1]
    w, seen = mlp.down_proj.weight.detach().clone(), []
    handle = mlp.down_proj.register_forward_pre_hook(lambda _, a: seen.append(a[0].detach().reshape(-1, 64)))
    tiny(docs["reasoning"][0][None])
    handle.remove()
    h = seen[0]
    error = lambda v: (h @ v.T - h @ w.T).pow(2).mean().item()
    fixed = prune.refit(w, h.T @ h / len(h), keep)
    assert not fixed[:, ~keep].any() and error(fixed) < 0.8 * error(w * keep)
    monkeypatch.setattr(torch.linalg, "cholesky_ex", lambda a: (a, torch.tensor(1)))
    assert torch.allclose(prune.refit(w, h.T @ h / len(h), keep), fixed, atol=1e-4)


def test_shared_examples_and_padding_do_not_change_scores(tiny):
    rows = tasks.suite(6, 0, first, ["ordering", "recall"])
    for key, part in rows.items():
        got = prune.option_scores(tiny, TOK, part, 4)
        for (prefix, prompt, q), s in zip(part, got):
            ids = TOK(prefix, add_special_tokens=False)["input_ids"] + TOK(prompt, add_special_tokens=False)["input_ids"]
            want = tiny(torch.tensor([ids])).logits[0, -1].log_softmax(-1)
            assert torch.allclose(torch.tensor(s), torch.stack([want[first(o)] for o in q["options"]]), atol=1e-3), key


def test_sixteen_bit_weights_with_32_bit_maths_score_like_32_bit(tiny):
    half = copy.deepcopy(tiny).bfloat16()
    prune.compute_in_float32(half)
    rows = tasks.suite(6, 0, first, ["ordering"])["ordering", "examples"]
    a, b = (torch.tensor(prune.option_scores(m, TOK, rows, 4)) for m in (tiny, half))
    assert torch.allclose(a, b, atol=0.05)


def test_even_ranking_ignores_layer_size(calibrated):
    scores = {k: v * torch.tensor([[1.0], [10.0], [100.0]]) for k, v in calibrated[1].items()}
    for arm in ("reasoning-even", "recall-even", "random0-even"):
        assert torch.equal(prune.kept(scores, arm, 80), prune.kept(calibrated[1], arm, 80))
    assert not torch.equal(prune.kept(scores, "reasoning", 80), prune.kept(calibrated[1], "reasoning", 80))


@pytest.mark.parametrize("reply, style, expected", [
    ("Diana is tall.\n**Answer:** Diana", "steps", 1),
    ("Answer: Luke? No.\nSo the answer is **Ian**.", "steps", 3),
    ("Answer: Ian. That answer follows from the chain.", "steps", 3),
    ("Dianas and Luke, but it never says which", "steps", None),
    ("Rachel", "direct", 2),
    ("Answer: Among Luke, Diana, Rachel and Ian, the tallest is Ian.", "steps", 3),
    ("Among Luke, Diana, Rachel and Ian, the tallest is Ian.", "direct", 3),
    ("**Answer**: Rachel, who is taller than Luke", "steps", 2),
    ("To answer this, start with Luke, who is taller than", "steps", None),
    ("Answer: Ian.\nAnswer: None of the given options (Luke, Diana, Rachel, Ian) is right.", "steps", None),
    ("Answer: The tallest is not among the options (Luke, Diana)", "steps", None),
    ("Answer: Ian, not Luke", "steps", 3),
])
def test_choice_reads_the_final_answer(reply, style, expected):
    q = {"ask": "Among Luke, Diana, Rachel and Ian, the tallest is", "options": ["Luke", "Diana", "Rachel", "Ian"]}
    assert worked.choice(reply, q, style) == expected


def test_choice_reads_split_directions():
    q = {"ask": "Seen from the mill, the park is to the", "options": ["northeast", "northwest", "southeast", "southwest"]}
    assert worked.choice("Answer: north-west", q, "steps") == 1


def test_the_question_lists_its_options_without_marking_the_answer():
    for family in worked.REASONING:
        q = tasks.make(family, "test", 1, 0, first)[0]
        moved = {**q, "answer": (q["answer"] + 1) % 4}
        assert worked.ask(q, "steps") == worked.ask(moved, "steps")
        assert ", ".join(q["options"]) in worked.ask(q, "steps")


def test_short_symbols_are_not_read_out_of_words():
    q = {"ask": "The chemical symbol for iodine is", "options": ["In", "As", "I", "He"]}
    assert worked.choice("Answer: as shown in step 2, it is I", q, "steps") == 2


def test_written_calibration_uses_only_calib_questions(tiny):
    docs = {d: prune.written_documents(tiny, TOK, d, 6, 0, first, 3, 4) for d in ("reasoning", "recall", "everyday")}
    assert all(len(v) == 6 and all(x.endswith(TOK.eos_token) for x in v) for v in docs.values())
    unseen = {q["ask"] for f in prune.WRITTEN for q in tasks.make(f, "test", 100, 0, first)}
    assert not any(x in doc for v in docs.values() for doc in v for x in unseen)


def test_written_scores_cover_every_family(tiny):
    rows = {f: tasks.make(f, "test", 3, 0, first) for f in prune.WRITTEN}
    result = prune.evaluate_written(tiny, TOK, rows, 3, 4)
    assert list(result) == list(rows)
    for v in result.values():
        assert len(v["correct"]) == len(v["replies"]) == 3 and sum(v["correct"]) <= 3 - v["picked"].count(None)


def test_repair_does_not_depend_on_how_layers_are_grouped(tiny, calibrated, tmp_path):
    docs, scores = calibrated
    masks = {arm: prune.kept(scores, arm, 50) for arm in ("reasoning", "random0")}
    for size in (1, 3):
        prune.repair(tiny, docs, masks, tmp_path / str(size), at_once=size)
    for arm, mask in masks.items():
        for i in range(3):
            a, b = (torch.load(tmp_path / str(size) / f"{arm}_{i}.pt") for size in (1, 3))
            assert a.shape[1] == mask[i].sum() and torch.allclose(a, b, atol=1e-5)


def test_repair_weighs_every_domain_alike(tiny, calibrated, tmp_path):
    docs, scores = calibrated
    mask = {"m": prune.kept(scores, "random0", 50)}
    more = {**docs, "recall": docs["recall"] * 3}
    for folder, d in (("a", docs), ("b", more)):
        prune.repair(tiny, d, mask, tmp_path / folder)
    assert all(torch.allclose(*(torch.load(tmp_path / f / f"m_{i}.pt") for f in "ab"), atol=1e-4) for i in range(3))


def test_repair_frees_one_pass_before_the_next(tiny, calibrated, tmp_path, monkeypatch):
    made, most, zeros = [], [], torch.zeros

    def counted(*size, **kw):
        out = zeros(*size, **kw)
        if size == (64, 64):
            made.append(weakref.ref(out))
            most.append(sum(r() is not None for r in made))
        return out
    monkeypatch.setattr(torch, "zeros", counted)
    prune.repair(tiny, calibrated[0], {"m": prune.kept(calibrated[1], "reasoning", 50)}, tmp_path, at_once=1)
    assert len(made) == 3 and max(most) == 1


def test_the_repeated_question_is_ignored_in_any_case():
    q = {"ask": "Among Luke, Diana, Rachel and Ian, the tallest is", "options": ["Luke", "Diana", "Rachel", "Ian"]}
    assert worked.choice("Answer: among Luke, Diana, Rachel and Ian, the tallest is Ian.", q, "steps") == 3


def test_replies_do_not_depend_on_the_batch(tiny):
    prompts = ["Hi", "A much longer question than the first one", "Who is tall?"]
    assert worked.replies(tiny, TOK, prompts, 5, 3) == worked.replies(tiny, TOK, prompts, 5, 1)


def test_batches_side_by_side_give_the_same_replies(tiny, monkeypatch):
    prompts = ["Hi", "Count to three.", "Who is taller, Ann or Bo?", "Name a color.", "Say one word."] * 4
    alone = worked.replies(tiny, TOK, prompts, 12, 2)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    assert worked.replies(tiny, TOK, prompts, 12, 2) == alone


def scored(right, fluent=True):
    text = "w x y z" if fluent else "w w w"
    return {"correct": [1] * right + [0] * (100 - right), "replies": [(text, True)] * 100}


@pytest.mark.parametrize("reasoning, other, fluent, core", [
    (80, 40, True, True), (80, 40, False, False), (80, 75, True, False), (50, 2, True, False), (40, 80, True, False)])
def test_a_core_needs_the_win_the_floor_and_the_language(reasoning, other, fluent, core):
    pruned = {(arm, p): {"swaps": scored(reasoning, fluent) if arm == "reasoning" else scored(other),
                         "recall": scored(90 if arm == "recall" else 30)} for arm in curve.ARMS for p in (40, 60)}
    got = curve.read({"swaps": scored(90)}, pruned, [["w", "x", "y", "z"]] * 100)
    assert set(got) == {40, 60} and all(v["core"] is core for v in got.values())
    assert all(v.get("separate", False) is core for v in got.values())


def test_sign_test_and_correction():
    assert curve.sign_p([1] * 6 + [0], [0] * 6 + [1]) == 2 * 8 / 128 and curve.sign_p([1, 0], [1, 0]) == 1
    assert curve.holm({"a": 0.04, "b": 0.01, "c": 0.03}) == {"b": 0.03, "c": 0.06, "a": 0.06}
