"""Four-option questions for the shrink curve. Names and facts never cross the calib, shots and test splits."""
import random
from collections import defaultdict
from itertools import pairwise

from facts import COUNTRIES, ELEMENTS

NAMES = """Anna Ben Carl Dan Emma Frank Henry Ivan Jack Kate Leo Mary Nick Oscar Paul Sam Tom Victor Alice Bob Clara
David Eric Fiona George Helen Ian James Kevin Laura Nina Peter Rachel Sarah Simon Tina Adam Brian Chris Diana Edward
Lucy Martin Nancy Oliver Philip Ruth Steve Tony Wendy Alex Chloe Daniel Ellen Gary Hannah Jane Karen Linda Mike Nora
Robert Susan Tim Walter Zoe Joe Max Luke Amy Lisa Julia Roger Scott Ryan Sean Jason Kelly Megan Molly Neil Ralph Ray
Eva Emily Jacob Aaron Andrew Bruce Craig Dennis Doug Fred Greg Harry Jeff Jim Judy Ken Larry Louis Matt""".split()
THINGS = """ball book cup hat key lamp map pen ring rope box coin drum flag fork knife mirror phone plate radio shoe
spoon ticket watch bag bell bottle brush camera candle card chair clock coat doll fan glass glove guitar hammer helmet
jar kite ladder mask needle pencil pillow puzzle scarf shirt stone sword toy umbrella vase violin wallet whistle basket
blanket bucket button""".split()
PLACES = """bank school park library hospital museum hotel market church station bakery theater stadium airport castle
factory farm garden harbor cafe court bridge tower temple zoo gym prison lake mill mine pharmacy restaurant garage
palace pool studio warehouse clinic office cinema""".split()
COLORS = """red blue green black white yellow purple orange pink brown gray gold silver violet crimson beige navy tan
teal turquoise olive""".split()
KINDS = [a + b for a in "bli dro fen gru kaz lom mip nar plo quo rin sker tov vul wex yad zim".split()
         for b in "bat dle gan ker mox pid rel sum tig vor".split()]
RELATIONS = [("taller", "shorter", "tallest", "shortest"), ("older", "younger", "oldest", "youngest"),
             ("faster", "slower", "fastest", "slowest"), ("heavier", "lighter", "heaviest", "lightest")]
SPLITS = ("calib", "shots", "test")
USED, HELD_OUT = ("ordering", "category"), ("swaps", "directions")
FAMILIES = (*USED, *HELD_OUT, "lookup", "recall", "chain")
SHARE = {"calib": (0.0, 0.25), "shots": (0.25, 0.37), "test": (0.37, 1.0)}


def part(items, split, share=SHARE, salt=0):
    items = list(items)
    random.Random(salt).shuffle(items)
    lo, hi = share[split]
    return items[round(lo * len(items)):round(hi * len(items))]


def pools(split):
    wide = {"calib": (0.0, 0.35), "shots": (0.35, 0.6), "test": (0.6, 1.0)}
    return {"names": part(NAMES, split, wide), "things": part(THINGS, split, wide), "places": part(PLACES, split, wide),
            "colors": part(COLORS, split, wide), "kinds": part(KINDS, split, wide),
            "countries": part(COUNTRIES, split), "elements": part(ELEMENTS, split)}


def item(rng, family, text, ask, options, answer, **extra):
    options = list(options)
    rng.shuffle(options)
    return {"family": family, "text": text, "ask": ask, "options": options, "answer": options.index(answer), **extra}


def ordering(rng, p):
    """Seven people in line; the question lists four of the inner five, so each wins one comparison and loses one.

    Layouts where counting comparisons with unlisted people singles out the answer are redrawn.
    """
    line = rng.sample(p["names"], 7)
    while True:
        spots, rank = sorted(rng.sample(range(1, 6), 4)), rng.randrange(4)
        strangers = [(i - 1 not in spots) + (i + 1 not in spots) for i in spots]
        pick = min(strangers) if rank in (1, 2) else max(strangers)
        if strangers[rank] != pick or strangers.count(pick) > 1:
            break
    chain = [line[i] for i in spots]
    more, less, most, least = rng.choice(RELATIONS)
    said = []
    for a, b in pairwise(line):
        said.append(f"{a} is {more} than {b}." if rng.random() < 0.5 else f"{b} is {less} than {a}.")
    rng.shuffle(said)
    listed = rng.sample(chain, 4)
    ask = (f"Among {listed[0]}, {listed[1]}, {listed[2]} and {listed[3]}, the "
           f"{[most, 'second ' + most, 'second ' + least, least][rank]} is")
    return item(rng, "ordering", " ".join(said), ask, chain, chain[rank], middle=rank in (1, 2))


def category(rng, p):
    steps = rng.choice((2, 3))
    people, colors = rng.sample(p["names"], 4), rng.sample(p["colors"], 4)
    kinds = rng.sample(p["kinds"], 4 * (steps - 1))
    said = []
    for i in range(4):
        path = kinds[i::4]
        said.append(f"{people[i]} is a {path[0]}.")
        said += [f"Every {a} is a {b}." for a, b in pairwise(path)]
        said.append(f"Every {path[-1]} is {colors[i]}.")
    rng.shuffle(said)
    pick = rng.randrange(4)
    return item(rng, "category", " ".join(said), f"The color of {people[pick]} is", colors, colors[pick], steps=steps)


def swaps(rng, p):
    """Four swaps among all four people; the asked person's and the last partner's first objects are each right a quarter
    of the time, however often the asked person swaps."""
    people, things = rng.sample(p["names"], 4), rng.sample(p["things"], 4)
    who, times, source = rng.randrange(4), rng.choice((2, 3)), rng.choice(("own", "partner", "other", "other"))
    while True:
        moves = [rng.sample(range(4), 2) for _ in range(4)]
        holds = list(range(4))
        for a, b in moves:
            holds[a], holds[b] = holds[b], holds[a]
        mine = [m for m in moves if who in m]
        if len(mine) != times or {x for m in moves for x in m} != {0, 1, 2, 3}:
            continue
        if source == {who: "own", sum(mine[-1]) - who: "partner"}.get(holds[who], "other"):
            break
    said = [f"At the start, {people[i]} has the {things[i]}." for i in rng.sample(range(4), 4)]
    said += [f"Then {people[a]} and {people[b]} swap what they have." for a, b in moves]
    return item(rng, "swaps", " ".join(said), f"At the end, {people[who]} has the", things, things[holds[who]], steps=times)


def directions(rng, p):
    """A path with one vertical and one horizontal heading, worded from random sides; at 3 steps the middle one turns."""
    n = rng.choice((2, 3))
    places = rng.sample(p["places"], n + 1)
    ns, ew = rng.choice((1, -1)), rng.choice((1, -1))
    axes = rng.sample(("ns", "ew"), 2)
    axes += axes[:n - 2]
    word = {("ns", 1): "north", ("ns", -1): "south", ("ew", 1): "east", ("ew", -1): "west"}
    said = []
    for a, b, axis in zip(places, places[1:], axes):
        sign = ns if axis == "ns" else ew
        said.append(f"The {b} is {word[axis, sign]} of the {a}." if rng.random() < 0.5
                    else f"The {a} is {word[axis, -sign]} of the {b}.")
    rng.shuffle(said)
    start, end = places[0], places[-1]
    if rng.random() < 0.5:
        start, end, ns, ew = end, start, -ns, -ew
    options = [v + h for v in ("north", "south") for h in ("east", "west")]
    return item(rng, "directions", " ".join(said), f"Seen from the {start}, the {end} is to the",
                options, word["ns", ns] + word["ew", ew], steps=n)


def lookup(rng, p):
    people, things = rng.sample(p["names"], 4), rng.sample(p["things"], 4)
    pick = rng.randrange(4)
    text = " ".join(f"The {t} belongs to {n}." for n, t in zip(people, things))
    return item(rng, "lookup", text, f"The owner of the {things[pick]} is", people, people[pick], steps=1)


def facts(p):
    capitals = {c: cap for c, _, cap, _ in p["countries"]}
    region = {c: r for c, r, _, _ in p["countries"]}
    cities = [(city, c) for c, _, _, more in p["countries"] for city in more.split(",")]
    return capitals, region, cities


def others(rng, answer, near, far, first):
    """Three wrong options, from the same region where possible, each starting with a different token."""
    picked, starts = [], {first(answer)}
    for pool in (near, far):
        for x in rng.sample(pool, len(pool)):
            if len(picked) < 3 and first(x) not in starts:
                picked.append(x)
                starts.add(first(x))
    assert len(picked) == 3, answer
    return picked


def country_options(rng, p, country, value, first):
    _, region, _ = facts(p)
    near = [c for c in region if region[c] == region[country] and c != country]
    far = [c for c in region if region[c] != region[country]]
    return others(rng, value(country), [value(c) for c in near], [value(c) for c in far], first)


def recall_items(rng, p, first):
    capitals, _, cities = facts(p)
    symbols = dict(p["elements"])
    rows = [(f"The capital of {c} is", cap, country_options(rng, p, c, capitals.get, first), "capital")
            for c, cap in capitals.items()]
    rows += [(f"The city of {city} is in", c, country_options(rng, p, c, str, first), "city") for city, c in cities]
    rows += [(f"The chemical symbol for {e} is", s,
              others(rng, s, [x for x in symbols.values() if x != s], [], first), "element") for e, s in symbols.items()]
    rng.shuffle(rows)
    return [item(rng, "recall", "", ask, [a, *wrong], a, steps=1, kind=kind) for ask, a, wrong, kind in rows]


def chain_items(rng, p, first):
    capitals, _, cities = facts(p)
    out = []
    for city, c in rng.sample(cities, len(cities)):
        wrong = country_options(rng, p, c, capitals.get, first)
        back = {cap: x for x, cap in capitals.items()}
        given = [f"The capital of {back[cap]} is {cap}." for cap in [capitals[c], *wrong]]
        given += [f"The city of {rng.choice([t for t, x in cities if x == back[cap]])} is in {back[cap]}." for cap in wrong]
        given.append(f"The city of {city} is in {c}.")
        rng.shuffle(given)
        out.append(item(rng, "chain", "", f"The capital of the country that contains the city of {city} is",
                        [capitals[c], *wrong], capitals[c], steps=2, given=" ".join(given)))
    return out


def make(family, split, n, seed, first):
    """Up to n questions with no repeats; `first` maps an answer to the token that is scored."""
    rng, p = random.Random(f"{family}-{split}-{seed}"), pools(split)
    if family in ("recall", "chain"):
        return {"recall": recall_items, "chain": chain_items}[family](rng, p, first)[:n]
    build = {"ordering": ordering, "category": category, "swaps": swaps, "directions": directions, "lookup": lookup}
    out, seen = [], set()
    while len(out) < n:
        q = build[family](rng, p)
        if (q["text"], q["ask"]) not in seen:
            seen.add((q["text"], q["ask"]))
            out.append(q)
    return out


def render(q, given=False, solved=False):
    parts = [q["given"] if given else "", q["text"], q["ask"]]
    out = " ".join(x for x in parts if x)
    return f"{out} {q['options'][q['answer']]}." if solved else out


def shot_sets(family, seed, first, n_sets=4):
    """Four worked examples per set, with four different answers."""
    pool, sets = make(family, "shots", 400, seed, first), []
    rng = random.Random(seed)
    for _ in range(n_sets):
        picked = {}
        for q in rng.sample(pool, len(pool)):
            picked.setdefault(q["options"][q["answer"]], q)
            if len(picked) == 4:
                break
        assert len(picked) == 4, family
        sets.append("\n\n".join(render(q, solved=True) for q in picked.values()) + "\n\n")
    return sets


def suite(n, seed, first, families=FAMILIES):
    """{(family, condition): [(shared prefix, prompt, question)]}; every arm sees exactly these."""
    out = defaultdict(list)
    for family in families:
        shots = shot_sets(family, seed, first)
        questions = make(family, "test", n, seed, first)
        for i, q in enumerate(questions):
            out[family, "no examples"].append(("", render(q), q))
            out[family, "examples"].append((shots[i * len(shots) // len(questions)], render(q), q))
            if family == "chain":
                out[family, "facts given"].append(("", render(q, given=True), q))
    return dict(out)


EVERYDAY = [form.format(topic) for topic in (
    "baking bread", "planting tomatoes", "learning to sing", "cleaning a kitchen", "training a puppy", "riding a bicycle",
    "painting a bedroom", "packing for a trip", "fixing a leaking tap", "keeping a diary", "hosting a dinner", "growing herbs",
    "knitting a scarf", "going camping", "mending a fence", "learning to swim", "making soup", "saving money",
    "sorting old photos", "taking the bus to work", "running a bake sale", "caring for a cat", "choosing new shoes",
    "building a bookshelf", "starting a book club", "washing a car", "watching birds", "moving house", "making jam",
    "jogging in the morning") for form in ("Write a short story about {}.", "Explain to a beginner how to get started with {}.",
                                           "Write a friendly email to a neighbour about {}.")]


def calibration(domain, n_docs, seed, first):
    """Documents of solved calib-split questions, about 400 tokens each."""
    rng, docs = random.Random(f"calib-{domain}-{seed}"), []
    if domain == "reasoning":
        pool = [q for f in USED for q in make(f, "calib", 3 * n_docs, seed, first)]
        rng.shuffle(pool)
        return ["\n\n".join(render(q, solved=True) for q in pool[i::n_docs]) for i in range(n_docs)]
    p = pools("calib")
    capitals, _, cities = facts(p)
    lines = [f"The capital of {c} is {cap}." for c, cap in capitals.items()]
    lines += [f"{cap} is the capital of {c}." for c, cap in capitals.items()]
    lines += [f"The city of {city} is in {c}." for city, c in cities]
    lines += [f"The chemical symbol for {e} is {s}." for e, s in p["elements"]]
    lines += [f"{s} is the chemical symbol for {e}." for e, s in p["elements"]]
    for _ in range(n_docs):
        docs.append("\n\n".join(rng.sample(lines, 40)))
    return docs
