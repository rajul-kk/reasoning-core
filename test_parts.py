"""python -m pytest -q test_parts.py"""
import copy
import json
import re

import pytest
import torch

import parts
import tasks
import worked
from test_core import TOK, tiny  # noqa: F401

DATA = json.loads(parts.DATA.read_text(encoding="utf8"))


def test_working_stops_right_before_a_correct_result():
    xs = parts.working(DATA["problems"])
    assert len(xs) > 130
    for x in xs:
        assert x["start"].endswith("=") and "<<" not in x["start"]
        terms = re.sub(r"(?<![\d.])0+(?=\d)", "", x["sum"].replace(",", ""))
        assert eval(terms) == pytest.approx(x["want"], rel=0.02)
        assert parts.right("working given", x, f" ${x['want']:g} in total")


def test_the_last_swap_starts_from_the_true_state():
    qs = tasks.make("swaps", "test", 50, 0, None)
    for q, x in zip(qs, parts.last_swap(qs)):
        who = re.search(r"At the end, (\w+)", q["ask"])[1]
        assert x["want"][who] == q["options"][q["answer"]]
        assert parts.right("last swap", x, " " + parts.pairs(x["want"]))
        before = x["start"].splitlines()[-2].split(": ", 1)[1]
        assert not parts.right("last swap", x, " " + before)


def test_copying_needs_every_owner():
    x = parts.copying(1)[0]
    lines = [f"{t}: {o}" for t, o in x["want"].items()]
    assert parts.right("copying", x, "Here is the list:\n- " + "\n- ".join(lines))
    assert parts.right("copying", x, "\n".join(lines)) and not parts.right("copying", x, "\n".join(lines[:-1]))
    assert all(f"The {t} belongs to {o}." in x["prompt"] for t, o in x["want"].items())


def test_one_fact_among_many():
    for given in (2, 8, 16):
        x = parts.copying(1, given, 1)[0]
        (thing, owner), = x["want"].items()
        assert x["prompt"].count("belongs to") == given
        other = next(o for o in re.findall(r"belongs to (\w+)", x["prompt"]) if o != owner)
        for reply, ok in ((owner, True), (f"{owner} owns the {thing}.", True), (other, False), (f"{owner} and {other}", False), ("Nobody", False)):
            assert parts.right(f"one of {given}", x, reply) == ok


@pytest.mark.parametrize("reply, said", [("so 3 + 4 = 7. ANSWER: 1,250", 1250), ("**ANSWER: $7.50**", 7.5), ("it is 12 or 13", 13), ("none", None)])
def test_word_problem_answers(reply, said):
    assert parts.last_answer(reply) == said


def test_facts_match_whole_words_and_notes_hold_the_answer():
    x = {"want": ["O"]}
    assert parts.right("facts", x, "Type O.") and not parts.right("facts", x, "one of them")
    assert not parts.right("facts", {"want": ["Sirius", "'A"]}, "a star")
    for r, q in zip(DATA["trivia"], parts.trivia(DATA["trivia"], True)):
        assert f"{r['question']} {r['answer']}" in q["prompt"]


def test_a_cut_zeroes_only_its_units_and_comes_back(tiny):  # noqa: F811
    before = copy.deepcopy(tiny.state_dict())
    cut = {"1": {"neurons": [3, 9], "heads": [2]}}
    restore = parts.switch_off(tiny, cut)
    layer = tiny.model.layers[1]
    assert not layer.mlp.down_proj.weight[:, [3, 9]].any() and not layer.self_attn.o_proj.weight[:, 16:24].any()
    changed = {k for k, v in tiny.state_dict().items() if not torch.equal(v, before[k])}
    assert changed == {"model.layers.1.self_attn.o_proj.weight", "model.layers.1.mlp.down_proj.weight"}
    restore()
    assert all(torch.equal(v, before[k]) for k, v in tiny.state_dict().items())
    with pytest.raises(SystemExit):
        parts.switch_off(tiny, {"1": cut["1"] | {"size": 99.0}})


def test_each_half_of_a_cut_leaves_the_other_alone(tiny):  # noqa: F811
    cut, layer = {"1": {"neurons": [3], "heads": [2], "size": 9.0}}, tiny.model.layers[1]
    for kind, zeroed, whole in (("heads", layer.self_attn.o_proj, layer.mlp.down_proj), ("neurons", layer.mlp.down_proj, layer.self_attn.o_proj)):
        restore = parts.switch_off(tiny, parts.half(cut, kind))
        assert (zeroed.weight == 0).any() and not (whole.weight == 0).any()
        restore()
        assert not (zeroed.weight == 0).any()


def test_random_cuts_match_the_published_one_by_layer():
    math = DATA["cuts"]["math"]
    assert sum(len(c["neurons"]) for c in math.values()) == 7956 and sum(len(c["heads"]) for c in math.values()) == 20
    drawn = parts.random_like(math, 0, 18944, 28)
    for i, c in math.items():
        for kind in ("neurons", "heads"):
            assert len(drawn[i][kind]) == len(c[kind]) and not set(drawn[i][kind]) & set(c[kind])
    assert drawn != parts.random_like(math, 1, 18944, 28)


@pytest.mark.parametrize("full, cut, randoms, said", [(95, 60, (90, 85), "lost"), (95, 70, (90, 85), "unclear"), (95, 86, (90, 85), "kept"),
                                                      (80, 10, (80, 80), "not usable")])
def test_part_verdicts(full, cut, randoms, said):
    assert parts.verdict("copying", full, cut, randoms) == said


def test_an_opening_answer_line_is_not_the_answer():
    q = {"ask": "At the end, Judy has the", "options": ["cup", "shirt", "card", "bag"]}
    work = "Answer:\n\nTo solve this step by step: at the start, Judy has the cup.\n\nAt the end, Judy has the shirt."
    assert worked.choice(work, q, "steps") == 1
    assert worked.choice(work + "\n\nAnswer: card", q, "steps") == 2
    assert worked.choice("Answer: bag\n\nJudy has the cup.", q, "steps") == 3
    assert worked.choice("Judy has the cup.", q, "steps") is None


def test_report_copes_with_an_unfinished_arm(capsys):
    done = {p: {"correct": [1, 1], "replies": [["3 = 3", True]] * 2} for p in ("problems", "problems asked", "copying")}
    short = {"copying": {"correct": [0, 0], "replies": [["", True]] * 2}}
    parts.report({"none": done, "random0": done, "math": done | short, "math heads": short})
    said = capsys.readouterr().out
    assert "'math': 'lost', 'math heads': 'lost'" in said


def test_replies_continue_a_given_start(tiny):  # noqa: F811
    said = worked.replies(tiny, TOK, ["Count."], 4, 1, ["1, 2, 3,"])
    x = TOK(worked.chat(TOK, "Count.") + "1, 2, 3,", return_tensors="pt", add_special_tokens=False)
    ids = tiny.generate(**x, max_new_tokens=4, do_sample=False)[0, x["input_ids"].shape[1]:]
    assert said[0][0] == TOK.decode(ids, skip_special_tokens=True)
