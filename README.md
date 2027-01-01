# reasoning-core: how small can a language model's reasoning get?

Removes MLP neurons from Qwen2.5 models step by step and tracks when recalling facts and reasoning in several steps each
break down.

So far, on Qwen2.5-7B (one random seed, 100 to 150 questions per score):

- **No small reusable reasoning core was found.** Keeping the neurons most active on reasoning did not clearly beat keeping
  those most active on facts. Following swapped objects fell from 91 to 79 of 100 right with 20% of neurons removed, and to
  52 with 40% removed.
- **A published "math" cut also breaks copying.** Word problems fell from 88% to 7% right and copying a list of stated facts from
  92% to 31%, while recall of facts held (56% to 55%). Provisional: one of the two planned random cuts has not run.

These bounds belong to this way of removing neurons; a better one could find a smaller core.

```
pip install torch transformers pytest
python -m pytest -q
python prune.py --out runs/pilot05 --n 50 --configs none:0 reasoning:80 recall:80 random0:80 none:100
```

The 7B runs need two T4 GPUs. Each script's first lines show how to run it.

Design, rules set before each run, and full results: [design.md](design.md).

Licence: [BSD 3-Clause](LICENSE), except these parts of `parts.json`, both MIT ([notices](THIRD_PARTY_LICENSES)):

- `problems`: questions from GSM8K.
- `cuts`: neuron and head lists from
  [weight-space-double-dissociation](https://github.com/HassamGani/weight-space-double-dissociation).

The TriviaQA questions are not in the repository; `parts.py` downloads them on first use.
