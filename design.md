# How small can the reasoning core get? Shrink-curve design

Status: approved 29 Dec 2026, with 7B added at the owner's request. The questions (`tasks.py`, `facts.py`) and pruning code (`prune.py`) are written; 0.5B, 1.5B and 7B all fail the entry rule when they answer in one word; 7B passes when it writes out its steps. A timing run has scored the full 7B and one pruned copy, and the first 7B curve is done: no reusable core by its rules, with a hint at 20% removed that recall and reasoning lean on partly different neurons. 0.5B has been pruned as a pilot.

## Question and why

The owner wants to know whether a model's reasoning is much smaller than the weights holding its facts, how small
it can get, and how much can be removed before reasoning collapses. The prompt was a December 2026 experiment that cut
about 97% of the expert neurons from a Qwen4 mixture-of-experts model.

We remove MLP neurons step by step from three dense models of one family and plot what happens to recall and to reasoning.

## Goals

1. A recall curve and a reasoning curve against the share of weights removed, for all three models.
2. The point where each ability is impaired (10% lost) and collapses (50% lost), with uncertainty.
3. Whether worked examples or supplied facts in the prompt move those points.
4. A first hint whether the core is a fixed number of neurons or a fixed percentage.
5. How much the neurons needed for recall and for reasoning overlap.

**Not in this study:** personality (planned as a third curve afterwards), retraining, pruning attention heads,
individual circuit tracing, a usable small model.

**What would make it a failure even if it runs:** calling a narrow task circuit "the reasoning core", or quoting
"98% removed" when most of the model's non-MLP weights are still there.

## Approaches considered

| Approach | Trade-off | Decision |
|---|---|---|
| Shrink curve on Qwen2.5-0.5B, 1.5B and 7B | One family over a 15x range in weights, shows the collapse point; 1.5B and 7B need Kaggle | **Picked by the owner** |
| Test the released 2.96B Qwen4 core against its parent | Tests the claim directly; needs Kaggle, gives one point and no curve | Later, if wanted |
| Train tiny models with controlled facts | Closest to a true minimum; most work, toy reasoning only | Later, if wanted |

## Constraint: what MLP pruning can reach

0.5B and 1.5B are computed from the cached configs, and the totals match the weight files. 7B is computed from the
published architecture values, read from configs of fine-tuned copies; check them against the official file before use.

| | 0.5B | 1.5B | 7B |
|---|---:|---:|---:|
| Total weights | 494.0M | 1,543.7M | 7,615.6M |
| MLP weights | 313.8M (63.5%) | 1,156.1M (74.9%) | 5,703.2M (74.9%) |
| Attention weights | 44.1M | 154.2M | 822.2M |
| Embedding weights | 136.1M | 233.4M | 1,090.0M (input and output) |
| MLP neurons | 116,736 | 250,880 | 530,432 |
| Model left after removing 98% of neurons | 37.8% | 26.6% | 26.6% |
| Model left after removing all neurons | 36.5% | 25.1% | 25.1% |

So every plot reports the share of neurons removed **and** the total weights left. If reasoning survives near 100%
removal, the limit lies in attention, and pruning heads becomes the next study.

## Tasks

All are multiple choice with four equally plausible options, so chance is 25%. The score is whether the model gives
the correct option the highest probability. Position, name and length shortcuts are balanced, and simple shortcut
rules such as "pick the last name mentioned" must score near chance.

| | No recall needed | Recall needed |
|---|---|---|
| **One step** | Look up a stated made-up fact | Recall a real fact |
| **Multi-step** | Reason over made-up facts, 2-4 steps | Chain two real facts |

Reasoning families:

- **Used to choose neurons:** ordering chains; category rules ("every wug is a blicket").
- **Held out, never used to choose neurons:** tracking swapped objects; combining spatial directions.

Only performance on the held-out families counts as evidence for a *general* core. If the used families survive and
the held-out ones do not, we found task circuits.

Prompt conditions:

- No examples.
- Four worked examples, from the same family but with different names and answers.
- For chained real facts only: the needed facts supplied in the prompt. If this rescues the score, the loss was
  knowledge, not reasoning.

About 200 test questions per family and condition. Names and facts in the test set never appear in the data used to
choose neurons or in the worked examples.

## Removing neurons

- **Score:** a neuron's average activation size times the size of its output weights, measured on a separate set of
  calibration prompts.
- **Levels removed:** 0, 20, 40, 60, 70, 80, 90, 95, 98, 99 and 100%.

| Arm | Keeps | What it tells us |
|---|---|---|
| Reasoning | Neurons ranked highest on reasoning prompts | How small the reasoning core can get |
| Recall | Neurons ranked highest on fact prompts | Whether the split works in both directions |
| Random, 3 seeds | Random neurons, same number per layer as the reasoning arm | Whether the choice of neurons matters |

- **Repair:** the output weights of the kept neurons are refitted once by ridge regression, as in the Qwen4 experiment.
  All arms use the same half-reasoning, half-recall calibration text. The first 7B curve adds a third part, everyday text. There is no gradient training.
- The reasoning arm is also run without repair at 80, 95 and 99%, to show how much the repair contributes.

## Reading the results

Retained ability = (accuracy - 25%) / (full model accuracy - 25%).

- **Impaired:** retained ability falls below 90%. **Collapsed:** below 50%. **Gone:** cannot be told apart from chance.
- Uncertainty comes from resampling the questions; the random arm also shows its spread over seeds.
- "Core size" always means "enough under this method". It is an upper bound; it never shows that smaller is impossible.

| Result | Meaning |
|---|---|
| Reasoning outlasts recall in the reasoning arm, including held-out families, and beats random | Supports a compact, reusable core |
| Reasoning and recall fall together in every arm | Intertwined at the neuron level, or this method cannot separate them |
| Only the used families survive | Task circuits, not a general core |
| Random does as well as the reasoning arm | Redundancy, not a specific core |
| Recall arm keeps recall but loses reasoning, and the reasoning arm does the reverse | Strongest evidence for separation |

For fixed size versus fixed percentage, compare the collapse point of the three models in neurons kept and in percent
kept. Neuron counts span only 4.5x and neurons are wider in bigger models, so weights kept are compared too. Three
models of one family can support an answer, not settle it.

Predictions, written before any run: recall falls first; worked examples help more at moderate than extreme removal;
reasoning collapses well before 98% in these dense models; the two neuron sets overlap substantially.

## Order of work

1. **Can the models do it?** Score the full models on every family, smallest first. Continue with a model only if it reaches 50% on
   at least two reasoning families, one of them held out. Families under 50% are reported but not used for the curve.
   7B is the main model; 0.5B is for building and debugging, and joins the curve only if it passes. If 7B fails, stop
   and come back to the owner.
2. **Pilot.** The 0.5B model at 0, 80 and 100%, checking that 0% exactly reproduces the original model and measuring
   time and peak RAM.
3. **Full curve** on 0.5B, then 1.5B, then 7B. Before each Kaggle run: a parity check against the local 0.5B result, a
   cost estimate from the previous size, and the owner's go-ahead.
4. **Report:** curves, collapse table, overlap table and limits.

### Step 1 so far: unpruned 0.5B, 200 questions each (139 for chained facts)

| Family | No examples | Four examples |
|---|---:|---:|
| ordering | 26% | 22% |
| category | 23% | 26% |
| swaps | 22% | 29% |
| directions | 25% | 25% |
| lookup | 34% | 51% |
| recall | 96% | 97% |
| chained facts | 69% | 91% (88% with the facts given) |

All four reasoning families are at chance (25%, about 6 points either way), so 0.5B fails the entry rule and stays a debugging model.
Its pilot uses lookup, recall and chained facts only.

### Unpruned models, 200 questions per score (139 for chain)

Each cell is without examples / with four examples. 1.5B and 7B ran on Kaggle in `float16`; 0.5B there matched the local
scores within 1.5 points.

| Family | 0.5B | 1.5B | 7B |
|---|---:|---:|---:|
| ordering | 26% / 22% | 25% / 26% | 34% / 38% |
| category | 23% / 26% | 39% / 40% | 67% / 84% |
| swaps (held out) | 22% / 29% | 20% / 29% | 30% / 27% |
| directions (held out) | 25% / 25% | 25% / 22% | 44% / 36% |
| lookup | 34% / 51% | 64% / 100% | 100% / 100% |
| recall | 96% / 97% | 99% / 99% | 100% / 100% |
| chain | 69% / 91% | 99% / 99% | 100% / 100% |

7B passes 50% on `category` only (96% at two steps, 69% at three, with examples), and on no held-out family. **All three models
fail the entry rule, so no reasoning curve is run until the owner chooses new questions or another way of answering.**
The model must give its answer as the next word, with no room to work it out, which may be what limits it; this is untested.

### Written-out answers (rules written before the run)

`worked.py` asks 7B and 1.5B the same reasoning questions in chat form, with the options listed: once for the choice only, once with room to
work out the steps (up to 768 tokens). The entry rule stays as it is and is applied to the second. Replies that name no final choice count as
wrong and are reported, as are replies that were cut off. A pass resting on `directions` alone is weak, because reading one axis already scores 50%:
its 2- and 3-step scores are reported apart. A pass allows planning a curve, not running it: `prune.py` scores one token, so written
answers need their own scoring, calibration text and cost estimate.

#### Result (30 Dec, 39 minutes of session time)

200 questions per score, `float16`. "Direct" gives only the choice.

| Family | 7B direct | 7B with steps | 1.5B direct | 1.5B with steps |
|---|---:|---:|---:|---:|
| ordering | 31.5% | 58.5% | 27% | 25% |
| category | 78.5% | 99.5% | 41% | 83.5% |
| swaps (held out) | 23% | **93%** | 25% | 9.5% |
| directions (held out) | 33.5% | 56.5% | 29.5% | 29.5% |

- **7B passes the entry rule**, and not only through `directions`: `swaps` is held out and scores 93%, above the 71% that tracking
  only the last swap would give. It holds at two and three steps (94% and 93%). Steps beat direct in all four families (paired p < 1e-6).
- `category` and `swaps` are the two families fit for a curve. `ordering` (72% on top and bottom, 44% on the middle ones) stays below the 75% that
  comparing only the listed people gives. `directions` is 56% at two steps and 57% at three; 75 of its 87 wrong answers have one axis right.
- 1.5B fails the rule: only `category` passes. Its `swaps` score is partly the format: 136 of 200 replies never write the "Answer:" line, and in 32 of
  those the last option named is the right one.
- 7B: 1 of 800 written answers names no listed choice, none was cut off, and none names several choices after "Answer:".

#### First curve for 7B (approved 30 Dec, hard stop at 4.5 GPU hours; rules written before the run)

`prune.py --written` scores and calibrates on chat replies that write out the steps.

- **Scores:** `category`, `swaps` (held out), `recall` and `chain`, 100 questions each. All four are asked in the same written form with up to 512
  tokens, because damage builds up over a long reply: scoring recall on one word and reasoning on 200 would make reasoning look weaker.
- **Choosing neurons:** the full model's own written replies to calib-split questions, about 90 from `ordering` and `category` and 90 from recall.
  Test names and facts never appear in the questions. The replies are not checked for being right.
- **Repair text:** a third each of those two and of the model's replies to 90 everyday requests (stories, how-tos, emails), the same for every arm. The
  everyday third is new since the timing run, where broken language hid the reasoning. It does not help choose neurons.
- **Arms:** reasoning, recall and random (one seed), all evened, at 20, 40, 60 and 80% removed, plus the full model: 13 models. 90% is dropped
  because `swaps` had already collapsed at 80%.
- **Order:** full model, then all three arms at 60, 40, 80 and 20%, so an early stop still leaves complete comparisons.
- **Speed:** every model's repair is fitted in one pass, instead of reading 38 GB of statistics back for each. Estimated 2 to 4 hours, not measured.
  The code differs from the timing run, so its scores do not join the curve.

How it will be read:

- **Main comparison:** `swaps` in the reasoning arm against the recall and random arms at the same level, by a two-sided paired sign test on the
  same 100 questions. A level counts only if the reasoning arm beats both, so each level takes the larger of its two p values, and the four
  levels are corrected together (Holm, 0.05).
- **A reusable core** at a level needs that win, at least 50% retained ability on `swaps` (the line for "collapsed" above), and a pass on the language check.
  If the recall or random arm fails the language check there, the claim is only that this set keeps the model working, not that it holds reasoning
  the other sets lack.
- `category` alone surviving is a task circuit: it helped choose the neurons. No win means this run cannot show that the choice of neurons matters.
- **Separation** is read only at levels with a reusable core. It needs `recall` higher in the recall arm than in the reasoning arm there, by the same
  two-sided test, corrected over those levels (Holm, 0.05).
- **Language check:** the share of `swaps` replies that name all four listed objects, beside every score. An arm fails it under 80% of the full
  model's share, and its `swaps` score is then reported as "language lost", not as reasoning lost.
- **Resolution:** with 100 questions a score near 50% is known to about 10 points either way. That can show a collapse, not the 10% "impaired" point.
  One random seed cannot show the spread between seeds.
- A pruned model can lose the "Answer:" format before it loses the reasoning, as 1.5B shows. Replies without a choice are reported beside every score.

#### Result (30 Dec, 3.5 hours on two T4s, all 13 models)

Right answers out of 100, with replies that name no listed choice in brackets (scored as wrong). Files in `runs/curve_7B`, verdicts by `curve.py`.
A check after the run found that refusals such as "Answer: None of the given options (Iran, Jordan)" were read as a choice. They now count as no
answer, rescored from the saved replies. No verdict and no `swaps` score changed; `recall` and `chain` fell by at most 7 points.

| Removed | Neurons kept by | category (used) | swaps (held out) | recall | chain | swaps replies naming all four objects |
|---:|---|---:|---:|---:|---:|---:|
| 0% | full model | 100 (0) | 91 (0) | 100 (0) | 100 (0) | 100% |
| 20% | reasoning | 98 (0) | 79 (0) | 58 (26) | 44 (34) | 100% |
| 20% | recall | 93 (4) | 64 (6) | 77 (8) | 57 (17) | 89% |
| 20% | random | 75 (14) | 42 (17) | 36 (45) | 25 (49) | 65% |
| 40% | reasoning | 95 (1) | 52 (1) | 42 (30) | 19 (60) | 97% |
| 40% | recall | 96 (2) | 41 (10) | 63 (21) | 38 (23) | 83% |
| 40% | random | 58 (23) | 20 (27) | 31 (52) | 13 (73) | 63% |
| 60% | reasoning | 87 (9) | 25 (6) | 26 (46) | 11 (66) | 96% |
| 60% | recall | 94 (2) | 21 (2) | 55 (17) | 38 (24) | 97% |
| 60% | random | 15 (82) | 3 (89) | 11 (77) | 9 (87) | 38% |
| 80% | reasoning | 74 (7) | 10 (54) | 34 (26) | 24 (31) | 70% |
| 80% | recall | 59 (22) | 7 (74) | 37 (30) | 27 (45) | 58% |
| 80% | random | 0 (100) | 0 (100) | 0 (100) | 0 (100) | 0% |

**By the rules set before the run: no reusable core at any level.** The reasoning arm must beat both others on `swaps`. The corrected p values are 0.095, 0.30, 1.0
and 1.0 at 20, 40, 60 and 80%. The closest is 20%: 79 against 64 for the recall arm (p = 0.024 before correction for four levels). Separation is therefore not read.

- **Held-out reasoning collapses early.** In the reasoning arm `swaps` retains 82% of its ability at 20% removed, 41% at 40% and none at 60%. The
  language check passes at those three levels, so this is lost tracking, not lost words. At 80% language is lost too.
- **`category` survives much longer** (87 at 60%, 74 at 80%), but it helped choose the neurons and is in the repair text, and the recall arm keeps it about as well up to
  60%. It says little about reasoning in general.
- **The choice of neurons matters, but not only for reasoning.** Both chosen sets beat random on `swaps` at every level (uncorrected p at most 0.016). That is
  partly because random removal damages language: the random arm fails the language check at every level.

**Exploratory, not among the registered tests:** the two abilities may lean on partly different neurons. Only 20% shows it in both directions.

- At 20% removed the reasoning arm is ahead on `swaps` by 15 (uncorrected p = 0.024) and behind on `recall` by 19 (p = 0.0003).
- At 40 and 60% it stays behind on `recall` by 21 and 29 (p at most 0.0008), but its `swaps` lead of 11 and 4 is not clear (p = 0.10 and 0.54), and at 60% both
  arms are at chance on `swaps`. At 80% neither gap is clear.
- The sets share most of their neurons: 93, 83, 74 and 67% at the four levels, against 84, 64, 42 and 21% shared with the random set.
- At 20% removed the reasoning arm still tracks swaps in clean steps while stating false facts ("Senegal is not a country; it's a region in France").
- This was noticed after seeing the scores, on one set of questions. The recall set was chosen on the same kinds of fact it is tested on, and `category` is
  close to `swaps` in form, so both leads may partly reflect the task and not the ability. The reasoning text is also 1.8 times as long and written in
  steps, and part of the recall arm's `swaps` gap is replies with no answer (6 against 0 at 20%, 10 against 1 at 40%). It needs a new test on new questions.

**What it does not show.** The bound belongs to this method: removing even 20% at random costs half the `swaps` score, so ranking by activity and one repair is a
blunt tool. A better one could keep reasoning with fewer neurons. One model, one random seed, 100 questions, attention untouched.

**Cost and memory.** 211 minutes. Preparing all 12 pruned copies took 31 minutes, against 19 for one copy in the timing run. Scoring took 11 to 15 minutes per
pruned copy. The recorded peak of 14.5 GB is the larger of main memory and GPU memory, and the run did not save which. `prune.py` now prints them apart.

#### Confirmation test of the split (draft, paused, not approved, nothing run)

**Paused on 30 Dec, and not ready to run as written.** A check of the draft found gaps:

- **No everyday-text control.** The reasoning set may simply keep general language neurons that the fact set gives up. Each set would have to beat a set ranked on
  everyday text. Without that, the test could pass with no reasoning neurons at all.
- **Pruning is known to favor the kind of text used to rank** (arXiv 2410.17711, 2405.06275), so a two-way lead need not say anything special about reasoning.
- **Averaging the three pairs hides how much they differ.** Each pair, or their spread, has to be tested.
- **"Both sets answered" is a poor filter for facts.** At 20% it cuts the recall lead from 19 points to 7 (p = 0.13), but 17 of the reasoning set's no-answer replies
  are to facts the recall set got right, and most of them state a wrong fact ("the actual capital of New Zealand is Auckland").
- The sets differ by 31,000 neurons on each side, so 12% of all neurons are in one set and not the other.

**Question.** The curve hinted that at 20% removed, which neurons are kept decides whether reasoning or facts survive. Does that hold on kinds of question
that chose neither set, once text format and layer are ruled out?

**Claim to test.** In Qwen2.5-7B with 20% of MLP neurons removed and the same repair, a set ranked on reasoning text does better on new reasoning
tasks, and a set ranked on fact text does better on new kinds of fact. The two sets differ in only about 6% of all neurons (31,000).

| Other explanation | How this test rules it out |
|---|---|
| The reasoning text was longer and written in steps | Both texts are step-by-step replies, paired by length and cut to the shorter of the two. Only reply tokens count for the ranking |
| Each set only keeps its own kind of question | Test families are new to both: no ordering, category, countries, cities or element symbols |
| One lucky sample of text | Three separate text samples give three pairs of sets |
| The sets empty different layers | Both sets keep the same number of neurons in each layer (the curve's differed by 0 to 7 points) |
| One set only breaks language or the answer format | Leads are also computed on questions where both sets gave an answer |
| Noticed after the fact, on one set of questions | New questions, with the rules written first |

**Choosing neurons.** Same score as before (mean activity times output weight, divided by the layer mean). In each layer both sets keep the average of their two
counts. Reasoning text comes from `ordering` and `category`. Fact text comes from the whole country, city and element list, about 300 facts split over the
three samples, since none of them is tested. The repair text is one shared pool for every model: all the reasoning and fact text and the everyday text, a third each.

**Test families,** 200 questions each, written answers as in the curve:

| Reasoning, nothing to recall | Facts, nothing to work out |
|---|---|
| elimination: four people, four colors, clues that rule out all but one | creators: who wrote, painted or composed a work |
| amounts: coins passed between people, how many one has at the end | translations: an English word in French |
| reserve, timetable: arrivals and delays, who arrives first | reserve, animals: which class an animal belongs to |

**Entry check first.** The full model must score at least 85% on a family. The first two that pass on each side are used. Fewer than two on a side: stop and come back
to the owner. `swaps` gets 200 new questions too, reported on its own, because the hint came from it.

**Models.** The full model, three reasoning sets, three fact sets and two random sets with the same layer counts: 9. More random sets would not help the claim, which
compares the two chosen sets; three text samples do.

**Rules (proposed).** For each question, average the difference between the two sets over the three pairs.

- **Two-way split** if both leads are above 0 by a paired t test over questions, two-sided at 0.05: reasoning sets on the 400 reasoning questions, and fact sets on the
  400 fact questions. Both are required, so there is no further correction. Each lead must also have the same direction in all three pairs and in both of its
  families, and stay above 0 on questions both sets answered.
- **Only one lead passes:** report that side alone. "Fact neurons" without "reasoning neurons" is a one-way result, not a split.
- **Neither passes:** the hint was format, layer or chance, and the split is dropped.
- A pass says the abilities lean on partly different neurons in this model. It does not make either set a self-contained module: they share over 90%.

**What it can detect.** In the curve the difference per question had a standard deviation of 0.49 for facts and 0.61 for `swaps`. At that spread 400 questions find a lead of about
7 to 9 points four times in five. The curve's leads were 19 and 15 and will probably shrink, since they were picked out after the fact.

**Prediction.** Facts lead passes. Reasoning lead is uncertain, at 3 to 8 points.

**Cost.** Entry check: one model, 1,400 questions, about 25 minutes. Main run: 9 models on 1,000 questions at 25 to 35 minutes each plus about 30 minutes of preparation, about 5 hours
(two T4s). Estimated from the curve's scoring times, not measured.

#### Timing run (30 Dec, 57 minutes, stopped at its limit)

Two of the four models finished. 100 questions per score; "no answer" counts replies that name no listed choice, which are scored as wrong.

| Family | Full model | Reasoning, evened, 80% removed | No answer |
|---|---:|---:|---:|
| category (used to choose neurons) | 100% | 83% | 10 |
| swaps (held out) | 91% | 6% | 81 |
| recall | 100% | 36% | 28 |
| chain | 100% | 20% | 54 |

- `category` survives and the held-out `swaps` does not. By the table in "Reading the results" that points to a task circuit, not a general core, **at this
  one level**. The recall and random arms have not run, so nothing says yet that the choice of neurons matters.
- `category` was also in the calibration text that chose the neurons and fitted the repair, which could explain its survival.
- `swaps` fails before any tracking: sampled replies cannot copy the objects ("Adam has the b") or repeat one word to the limit. That is lost
  language, not measured reasoning.
- **Memory:** 12.7 GB at the peak on a 15 GB GPU. Disk: 38 GB of statistics, with 2.4 TB free.
- **Time:** scoring took 6 minutes for the full model and 15 for the damaged one, against the 5 to 10 estimated. The first preparation, with calibration, took 19.
  The 20% model was still unfinished 14 minutes after the previous one. Its steps were not timed apart; reading 38 GB of
  statistics back for every model is the likely cause.

### Cutting attention heads (draft, paused, nothing run)

**Why.** The MLP curve found no reusable core, but it never touched attention, which moves information between words and is 11% of the 7B's weights.

**What is known.** In other models 38 of 672 heads were enough for 89% on a swaps task, against 34% for random heads, with every MLP left in place (arXiv 2606.08644). Two different
tasks in GPT-2 share about 78% of their heads (2310.08744). Under 5% of heads fetch words from earlier text, and removing them hurts step-by-step reasoning but
hardly touches facts known by heart (2404.15574). So "a few heads hurt reasoning and not recall" is already expected, from **copying** alone. The open question is whether heads
chosen on some puzzles are needed for other puzzles **more than for copying**.

**What it can and cannot show.** This locates reasoning; it does not shrink the model, since the MLPs stay. A small set of heads would be a starting point for trimming the
MLPs around it, as a later study.

**Switching a head off.** The 7B has 784 heads (28 layers of 28). A head that is off writes its average output, measured once on the pooled ranking text, and not zero. Zero is an input
the next layers never see, so it breaks more than the head's own job. No weights change and nothing is refitted.

**Ranking heads by effect, not activity.** Score: how much the loss rises as the head is moved from normal to its average, by gradients averaged over five steps between all heads on and
all heads off (five steps as in arXiv 2403.17806). The averaging is there because other heads can cover for one that is missing.

- **Texts:** 60 each of `ordering` and `category` replies (reasoning), country, city and element replies (facts), and everyday replies. Only replies with the right answer, cut to matching lengths.
- **Tokens that count:** in reasoning and fact replies, only the words that carry content (the people, colors, places or symbols of that question), so heads that write
  "Step 1" or "Answer:" are not rewarded. In everyday text, every reply token.
- **"Beyond everyday":** each kind of text's head scores are divided by the sum of their sizes before subtracting, because the losses are on different scales.
- **Memory and 16-bit:** weights frozen, gradients only for the 784 switches (kept in 32-bit), one text at a time, activations recomputed on the way back. The loss is scaled up, and the run stops in its
  first minutes if any gradient is not finite or most are exactly zero.

**Two parts.**

| | A. Are a few heads needed? | B. Are a few heads enough? |
|---|---|---|
| Change | Switch off a small set, keep the rest | Keep a small set, switch off the rest |
| Sets | Reasoning-specific and fact-specific: the biggest effect on their own text beyond the effect on everyday text. Three random sets with the reasoning set's count in each layer | Top heads for reasoning, for facts and for everyday text; two random sets |
| Sizes | One | Two |
| Strength | Language stays mostly whole, so a wrong answer means something | Answers "how small" |

**Test questions,** 150 each, written answers of at most 384 tokens, none used for ranking:

| Kind | Families |
|---|---|
| Reasoning | swaps; code: follow short assignments and give a variable's value; timetable: departures, delays and durations, which arrives first |
| Facts of new kinds | creators: who wrote, painted or composed a work; translations: an English word in French |
| Copying control | multi-lookup: a text of eight facts, write out the owners of six named things in turn. Right only if all six are right, no options. Prompt and reply about as long as in swaps, with nothing to combine |

The one-fact `lookup` would be too easy a control: damage to copying adds up over a long worked answer and barely shows in a single lookup. Options would hide it too: with four to choose from,
one or two wrong copies still point to the right one, while one wrong step spoils a reasoning answer. Code and timetable have no people swapping
or owning things, unlike the ranking text. Each new family's generator is tested so that simple guesses (first, last or most-named option, earliest departure) stay under 40%.

The 384 limit is checked on the curve's saved replies: the full model's longest is 312 tokens, and in the 20% models it would lose at most 2 right answers in 100.

**Stage 0, before any test question is scored on a changed model.** It decides whether the rest is worth running:

1. The full model must reach 85% on a family for that family to count. Needed: two of the three reasoning families, one fact family, and multi-lookup.
2. The ranking must work on groups of heads: switching off the top 5% for reasoning must raise the loss on fresh reasoning text more than the middle 5% and a random 5% do, and the
   same for facts. Single heads are not checked, since others can cover for one (arXiv 2307.15771).
3. The reasoning-specific top 5% from one half of the texts must share at least half its heads with the other half's. Chance is about 5%. The overlap between `ordering` alone and
   `category` alone is reported beside it, because halves of the same two puzzles also share wording.
4. Part A's size is the smallest of 2, 5 and 10% that costs the model at least 20 points on 48 new `category` questions, and at least 10 points more than a random set does. `ordering` is left
   out because the full model gets only 58.5% of it right. If 10% does not reach that, stop: a few heads are not needed even for a puzzle they were chosen on.

Part B's sizes are picked the same way at its start: the two largest cuts, from 50, 35, 25, 15 and 10% kept, at which the reasoning set keeps at least half its ability on those 48 questions
and beats a random set. If fewer than two qualify, only those that do are run.

**Rules for part A (proposed).** "Points" are plain percentage points of right answers.

- **Reasoning heads exist** if switching off the reasoning-specific set lowers the pooled reasoning score by at least 10 points more than the fact-specific set does and than the average of the three
  random sets does, and by more than each random set does. The direction must hold in every reasoning family that counts, and the pooled leads must stay above 0 on questions where
  both replies ended by themselves with a choice.
- **They are about reasoning, not copying or language,** if in addition the share of ability lost (above chance; chance is 0 for multi-lookup) is larger on reasoning than on multi-lookup and on facts
  (bootstrap 95% interval above 0 for both), and everyday loss rises no more than under the worst random set.

| Result | Meaning |
|---|---|
| Both hold | A shared set of heads that several kinds of written puzzle need beyond copying. The first support for a reusable core |
| First holds, multi-lookup falls as much | Copying heads, which reasoning relies on. Already known |
| Only swaps falls, not code or timetable | A circuit for one kind of task |
| Nothing falls more than under random sets | Reasoning is spread out, or other heads take over |

**What it can detect.** With the curve's spread (0.61 per question on `swaps`), a pooled lead over one set has a standard error of about 3 points on 450 questions, so a lead of 10 is more than three
standard errors and needs no separate test. All the conditions must hold at once, so the test is strict: a true lead of 10 points passes less than half the time, and only leads well
above 14 pass reliably. A miss just under the floor is therefore reported as "undecided", not as "no reasoning heads".

**Rules for part B (proposed), only if part A supports it.** The heads kept are "enough" at a size if the reasoning set retains at least half its ability on the pooled reasoning
families and beats the everyday, fact and both random sets there. Each size takes the largest of its four p values; Holm over the two sizes, 0.05.

**Prediction.** Swaps falls clearly in part A. Code and timetable are uncertain. Multi-lookup probably falls too, and the likeliest outcome is that it falls about as much. In part B, reasoning
and everyday sets overlap heavily.

**Cost,** in hours on two T4s. Writing time is scaled from the curve's damaged models, family by family; gradient time is a guess until the first minutes of Stage 0:

| Stage | Models | Estimate | Hard stop |
|---|---:|---:|---:|
| 0: ranking, checks, full model on the new questions | 1 | 1.1 | 1.5 |
| A: full model scores reused, two chosen and three random sets | 5 | 2.6 | 3.1 |
| B: five sets at two sizes, reasoning families only | 10 | 3.4 | 4 |

Each stage needs its own go-ahead.

**Limits.** One model, written multiple-choice puzzles only: no math, common sense or answers without steps. One draw of ranking texts apart from the half-split. Multi-lookup matches the length of the reasoning
answers, but not the way one wrong step spoils the next. Heads share key and value weights in groups of seven, so a head that is off saves few weights by itself. The ranking
follows the loss on written steps, so it can miss heads whose work never shows in the words. Averages remove what a head says about this prompt but keep its usual signal, so "off" is not "gone".

### Related studies and what they change (30 Dec, proposal, not approved, nothing run)

**Closest work.** A preprint of 29 Dec 2026 (alphaxiv 2612.double-dissociation, code and weights released, MIT) cuts this same 7B model. Removing 1.5% of MLP neurons and 20 heads takes grade-school word
problems from 92.7% to 5.3% and trivia from 53% to 50.5%. A separate "memory" cut (2% of neurons, 16 heads) takes trivia to 21.5% and word problems to 88.7%. So "a small cut hurts reasoning and spares facts" is
no longer new. It does not test copying, other kinds of reasoning, or which part of working through a problem is lost.

**What its published replies show.** Counted here from the 45 word-problem replies released per model. The preprint does not say how the 45 were chosen.

| Model | Replies with an "=", full | with the math cut | Right, full | with the math cut |
|---|---:|---:|---:|---:|
| Qwen2.5-7B | 45 | 0 | 41 | 2 |
| Qwen2.5-14B | 45 | 2 | 42 | 5 |
| Llama-3.1-8B | 45 | 5 | 35 | 4 |
| Mistral-7B | 45 | 38 | 28 | 3 |

In three of four models the cut model stops writing calculations, and in Qwen2.5-7B it often lists steps and then guesses. One-line sums there fall from 30% to 14%, against 20% for its random cut and 17% for its memory cut.
Either the cut removes calculating, or it removes **writing the calculation down**, and the wrong answers follow. Mistral still writes them and gets them wrong, so the answer may differ by model.

**Lessons for the head study above.**

| Finding | Source | Change |
|---|---|---|
| Sets of heads and MLP blocks found for one task hurt other tasks as much; sets of single MLP neurons are far more specific (gap 0.7 against 29 points) | 2605.08348 | Rank heads and MLP neurons together. Heads alone will probably fail the copying test |
| In small reasoning models "reasoning beyond baseline" importance is no better than noise at head level, and changing the ranking texts is the largest source of spread | 2611.22234 | Add a set ranked on plain reasoning effect. Use three separate draws of ranking texts, not one draw in halves |
| Switching a head off after the output projection hits the wrong thing; right-or-wrong scores hide effects near 0 and 100% | 2610.00373 | Switch off before the projection, with a test. Report the probability of the right answer beside accuracy |
| How well a circuit scores depends on the way of switching off | 2407.08734 | Repeat the main comparison once with zero in place of the average |
| Attention in the first layer matters for everything (loss up 7 to 11 on all texts) | the preprint's layer scan | Report any chosen first-layer heads, and match every random set by layer, also in Stage 0 |

Already covered: random sets matched by layer, untouched test families, a length-matched copying control, an everyday-text check, group and not single-head checks, loss on the worked steps and not the final answer.

**A more useful first study: what does a "reasoning circuit" do?** Take the published cuts as they are, with no ranking of our own, and split solving a problem into parts.

| Test, 100 questions each | If this part is lost |
|---|---|
| Word problems, as published | Checks that the result repeats |
| The same problems with the correct working given up to an "=": write the number | Calculating |
| `swaps`, written out | Reasoning without numbers |
| `swaps` with every step but the last given | Doing one step |
| Six-item copying | Reading the question |
| Facts, with and without the fact in the prompt | Memory, and whether notes can replace it |

Models: full, math cut, memory cut, and two random cuts matched to the math cut by layer.

| Result for the math cut | Meaning |
|---|---|
| Right once the working is given, `swaps` fine | It lost the habit of writing calculations. "Math circuit" is the wrong name |
| Wrong even with the working given, `swaps` fine | It lost calculating: a number circuit, not reasoning |
| `swaps` written out fails, its last step alone works | It lost organizing steps: closest to a reasoning core |
| Copying fails as much | It lost reading the question |

For the memory cut: if facts return when given in the prompt and word problems still work, the model can reason from notes in place of its own memory. That is the setting an external memory needs.

**Proposed bar.** A part counts as lost if the cut scores at least 20 points below both random cuts, and as kept if it is within 10 points of the full model. Anything between is "unclear".

**Cost,** estimated: 1.25 hours on two T4s, hard stop 1.5. No gradients, so less can go wrong than in Stage 0 above. The result decides whether the head study is worth running, and in which form.

**Limits.** One model at first, and cuts made by someone else with a method that is not fully released. No study was found that takes these cuts apart this way, but the search was short, and the preprint is a day old.

### What does a "reasoning circuit" do? (approved 30 Dec, written before any score)

**Question.** The published math cut takes Qwen2.5-7B-Instruct from 92.7% to 5.3% on word problems. Which part of solving a problem is gone?

**Models,** in this order: full, math cut (7,956 neurons, 20 heads), random cut 0, memory cut (10,609 neurons, 16 heads), random cut 1. The random cuts take as many neurons and heads from each layer as the math
cut, none of them from it. A cut zeroes output weights, as published. The size of the removed weights is checked against the published files in every layer, and the run stops if it differs by over 1%.

**Parts,** 150 questions each, greedy replies. Word problems and trivia are the rows, prompts and reply limits of the published test:

| Part | What the model gets | Right if |
|---|---|---|
| problems | A grade-school word problem | The final number is right |
| problems asked | The same, told to write every calculation as an equation | The same |
| working given | The same, with the correct solution started and stopped right after an "=" (144 problems have one) | The next number is right |
| swaps | Four swaps among four people, worked out in writing | The final choice is right |
| last swap | The same, with who holds what written out up to the last swap | All four people are right after it |
| copying | Eight stated facts; write out six in a given order | All six are right |
| facts | A trivia question | A listed answer appears as whole words (the published test also counts parts of words) |
| facts in notes | The same, with its answer among those to four other questions | The same |

**Verdict per part, for the math cut.** *Lost*: at least 20 points below both random cuts. *Kept*: within 10 points of the full model. Otherwise *unclear*. The full model must reach 85% for a part to count, except on facts.

**Does the published result repeat?** The math cut must lose at least 50 points on problems and at most 10 on facts. If not, that is the finding, and the table below is not used.

**Reading the math cut,** first row that fits:

| Pattern | Meaning |
|---|---|
| copying not kept | It may not use the question reliably. No name is given to what else is lost |
| working given lost, swaps kept | It lost calculating: a number circuit |
| working given lost, swaps lost | It lost several things: broad damage to working things out |
| working given and last swap kept, swaps lost | It does single steps but not chains: closest to a reasoning core |
| working given and last swap kept, swaps not lost, asking wins back at least half of the points lost on problems | It lost a **habit**: it can do the work but does not start it |
| the same, but asking wins back less than half | It lost **setting up**: it calculates what it is given but does not find what to calculate |
| anything else | Mixed; reported part by part, no name given |

The share of replies that write a calculation is reported for every model, with and without asking.

**Reading the memory cut.** Notes can replace memory if facts fall at least 15 points, and facts in notes and problems are both within 10 points of the full model. It has no random cut of its own size here.

**Noise.** At 150 questions a score has a standard error of up to 4 points and a difference between two models up to 6, so 20 points is over three of them.

**Prediction.** The result repeats. Working given and copying are kept, the habit is the main loss, and swaps falls somewhat. Notes replace memory.

**Limits.** One model and one published pair of cuts. With the working given, earlier equations are in view, so that part tests calculating and not deciding what to calculate. Swaps is one kind of puzzle. Facts in notes repeats the question
word for word, so it tests using a note and not searching for one.

**Cost.** Estimated 1 hour on two T4s, hard stop 1.45, of the 1.72 left this week. Every model is saved as it finishes.

#### Result (30 Dec, 1.45 hours on two T4s, four of five models)

The run reached its time limit before random cut 1, which needs about 20 minutes more. Verdicts below use one random cut in place of two and are **provisional**. Percent right, 150 questions each (144 for working given):

| Part | Full | Math cut | Random cut 0 | Memory cut | Math cut, provisional |
|---|---:|---:|---:|---:|---|
| problems | 88.0 | 6.7 | 86.7 | 82.7 | lost |
| problems asked | 90.0 | 7.3 | 82.0 | 84.0 | lost |
| working given | 99.3 | 86.8 | 99.3 | 97.9 | unclear |
| swaps | 90.0 | 19.3 | 62.0 | 94.7 | lost |
| last swap | 85.3 | 13.3 | 45.3 | 87.3 | lost |
| copying | 92.0 | 31.3 | 93.3 | 92.7 | lost |
| facts | 56.0 | 55.3 | 55.3 | 31.3 | kept |
| facts in notes | 99.3 | 99.3 | 99.3 | 100.0 | kept |

- **The published result repeats.** Problems falls 81 points and facts 1.
- **The first row of the table fits: copying is not kept.** By the rule set before the run, no name is given to what else is lost. The cut is not specific to math: it breaks a task with no numbers and nothing to work out.
- **The prediction was wrong.** Asking for equations raises the replies that write one from 6 to 85 of 150, but only 9 of those 85 are right, and the score moves from 6.7% to 7.3%. A lost habit does not explain the loss.
- **Calculating mostly survives.** With the working given, 86.8% of results are right.
- **How copying fails.** In two ways, about equally. Of the 103 wrong answers, 49 only leave something out, nearly always the sixth and last item, 33 only name another owner from the same text, and 21 do both. The full
  model never mixes up owners and leaves out one item in 12 answers. The first item asked for is right 93% of the time against 100%, and accuracy falls from item to item (93, 89, 89, 87, 83, 53%).
  In last swap, the two people who do not move, whose objects only need copying, are right 40% of the time against 95%.
- **The cut model often answers first.** 111 of 150 problems replies open with "ANSWER" and 143 of 150 swaps replies with "Answer:"; no other model does this. It does not explain the loss on problems: asked for equations, the
  score stays at 7.3%.
- **Not all reading is lost.** One fact in the notes is still found 99.3% of the time, where the question is repeated word for word.
- **Notes can replace memory,** by the rule above: the memory cut loses 24.7 points on facts, has all of them right with notes, and is 5.3 points below the full model on problems.
- **Swaps is fragile.** A random cut of this size costs 28 points on swaps and 40 on last swap, so only the drop beyond that says something about the math cut.

**Correction (31 Dec).** Swaps was first scored 21.3%, because the reader took the starting objects after an opening "Answer:" as the answer. Read by the last object named, it is 19.3%. No verdict changes, and no reply in the 7B curve opens this way.

**Reading, found after the scores and so a new hypothesis:** the cut damages longer work that draws on several facts. Two causes fit so far: mixing up which thing goes with which, or losing the thread of a list or plan. The scores do not yet separate them. Attention heads that match things to their owners are already known, in this model too (arXiv 2612.44462, 28 Dec 2026; first described in 2310.17191). What is open is whether the published "math circuit" is partly made of them.

#### Follow-up: mixing up, or losing the thread? (written 31 Dec before any of its scores; to run after 2 Jan)

**New parts,** 150 questions each: *one of 2, 8, 16*. That many stated facts, worded as in *copying*, with one owner asked for ("Who owns the cup? Reply with only the name."). Right if that owner and no other from the text is named.

**Models**

| Model | Parts |
|---|---|
| Full, math cut, random cut 0, memory cut (saved) | the three new parts |
| Random cut 1 | all |
| Math cut's 20 heads alone; its 7,956 neurons alone; the same two halves of random cut 0 | problems, working given, last swap, copying, one of 2, 8 and 16 |

**The math cut's provisional verdicts** become final once both random cuts are in, by the rules above.

**Which half carries a loss?** A half carries it if that half alone is at least 20 points below both full random cuts and below its own random half. Both, one or neither may. Neither means the loss needs both halves together.

**What kind of loss is it?** Loss is points below the full model, for the math cut. First row that fits:

| Pattern | Meaning |
|---|---|
| one of 2 loses 20 or more | It cannot match a thing to its owner at all |
| one of 16 loses 10 or more, and at least 10 more than one of 2 | Matching gets worse as more facts are in play |
| one of 2, 8 and 16 each lose under 10 | It finds a single match. The copying loss comes from producing several in turn |
| anything else | Unclear |

The kinds of copying error (left out, mixed up, both) are reported for every model beside this.

**Prediction.** The heads carry the losses on copying and problems, and the neurons alone do not. One of 16 loses 10 or more and one of 2 loses little. This is wrong if one of 16 loses under 10, or if the neurons alone carry the copying loss and
the heads alone do not.

**Limits.** One model, one published cut, one way of wording a fact. More facts also mean a longer text. A difference between two scores near 90% has a standard error of about 3 to 4 points. Each half has one random half of its own size.

**Cost.** Estimated 1.1 hours on two T4s, hard stop 1.6.

### 0.5B pilot: 80% of neurons removed

100 questions per score, one seed, 30 calibration documents. Scores are with four examples; chance is 25%, about 9 points either way.
"Evened" divides each neuron's score by its layer's mean before ranking.

| Neurons kept | Lookup | Recall | Chain | Chain, facts given |
|---|---:|---:|---:|---:|
| All | 53% | 98% | 90% | 87% |
| Reasoning, evened | 37% | 68% | 48% | 40% |
| Recall, evened | 46% | 64% | 32% | 47% |
| Reasoning | 21% | 27% | 26% | 23% |
| Recall | 24% | 27% | 27% | 29% |
| Random | 26% | 21% | 29% | 29% |
| Random, evened | 17% | 24% | 25% | 25% |
| Reasoning, evened, no repair | 29% | 28% | 25% | 25% |
| None | 19% | 27% | 19% | 26% |

- The original ranking fails because it empties the early layers: the reasoning set keeps 37 to 70 of 4,864 neurons in each of the first
  four, against 704 to 964 when evened. Scores are not comparable between layers.
- Evened reasoning beats evened random on all four scores (paired p from 1e-7 to 0.024). Without the repair step it is near
  chance.
- The two evened sets share 57% of their neurons (two random picks would share about 20%). The reasoning set is ahead on chain
  (22 questions won, 6 lost, p = 0.004) but not with the facts given (16 to 23, p = 0.34), nor clearly behind on recall or lookup.
  This does not show separate sets. Its calibration text is also in question form and the recall text is not, which could explain
  the chain result.
- 0.5B fails the entry rule, so nothing here says how small a reasoning core is.

## Running it

- PyTorch and transformers are already installed; nothing new is needed.
- Only 1.5 GB of the 15.7 GB RAM was free at the time of writing. The 0.5B weights alone take about 1 GB at 16-bit and
  2 GB at 32-bit; the 1.5B weights take about 3 GB and 6 GB. Runs wait for a RAM slot and never stop other jobs.
- Each pruned model saves its result as it finishes, so an interrupted run resumes. Pruned weights are not saved.
- 1.5B and 7B run on Kaggle. 7B is about 15.2 GB at 16-bit, so it is split over two T4s. It is not compressed to
  4-bit, because that would mix a second kind of damage into the pruning result.
- Outputs stay on D:.
- `bfloat16` is slow on a T4, so 7B uses `float16`. The refitted weights of 12 pruned copies take about 25 GB of temporary disk.

## Limits

- Even 7B reasons weakly next to large models, so this measures simple reasoning.
- Dense models may have less spare capacity than the mixture-of-experts model that prompted this.
- Multiple choice does not test long written reasoning.
- Partial reasoning scores well. In `ordering`, comparing only the listed people directly, without chaining, scores 75% (88% on
  top and bottom, 63% on the middle ones: report the two apart). In `swaps`, tracking only the last swap scores 71%. Scores
  below these show some reasoning, not that the whole chain was followed. Rules that ignore what the statements say stay near
  chance: 31% for `ordering`, up to 37% for `swaps`.
- In `directions`, reading only one axis already scores 50%, so the 50% entry rule says little for that family.
- Country, city and symbol answers can be several tokens long; only the first, which differs between options, is scored.
- Another way of choosing neurons could find a smaller core.

## Calls made for the owner

The 10% and 50% thresholds, the four reasoning families, 200 questions per condition, the 50% entry rule, the
neuron score, the repair step, and leaving personality for the next study.

Design lints applied: A4 (same questions in every arm), A10 (cost measured before the full run), A17 (resume per
model), A31 (spread measured on the same score), A37 (claims name what they leave out).

## Sources

- Qwen4 experiment: https://github.com/ParkingSoman/Cale_Experimentation
- Recall fails before in-context learning when dense models are pruned: https://arxiv.org/abs/2310.04680
- Overlap between memory and reasoning components: https://www.alphaxiv.org/abs/2612.language-model-memory-reasoning-core
