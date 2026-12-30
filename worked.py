"""Score the reasoning questions when the model writes a reply, with or without working out its steps first.

python worked.py --model Qwen/Qwen2.5-7B-Instruct --out runs/worked_7B --dtype float16 --batch 32
"""
import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

import tasks
from prune import batches, peak_gb

REASONING = (*tasks.USED, *tasks.HELD_OUT)
STYLES = {"direct": ("Reply with only your choice.", 16),
          "steps": ("Work it out step by step. Then finish with a line that says 'Answer:' followed by your choice.", 768)}


def ask(q, style):
    return (f"{tasks.render(q)}\n\nComplete the last sentence with one of: {', '.join(q['options'])}. "
            f"{STYLES[style][0]}")


def chat(tok, prompt):
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)


def choice(reply, q, style):
    """Index of the first option named after the last 'answer:' or 'answer is'; None if there is none or it is refused.

    A reply that opens with a bare 'Answer:' and then works it out counts by the last option it names, unless it gives a later answer.
    """
    reply = re.sub(re.escape(q["ask"]), "", reply, flags=re.I)
    reply = re.sub(r"\b(north|south)[ -](east|west)", r"\1\2", reply, flags=re.I)
    body = re.sub(r"^\s*answer:\s*\n\s*\n", "", reply, flags=re.I)
    opened, reply = body != reply, body
    tails = [reply[m.end():] for m in re.finditer(r"\banswer(\W{0,4}:| is\b)", reply, re.I)][::-1]
    for tail in tails + ([reply] if style == "direct" else []):
        found = [(m.start(), i) for i, o in enumerate(q["options"])  # element symbols such as In and As are also words
                 if (m := re.search(rf"\b{re.escape(o)}\b", tail, re.I if len(o) > 2 else 0))]
        if found:
            start, pick = min(found)
            return None if re.search(r"\b(none|neither|not?)\b", tail[:start], re.I) else pick
    named = [(m.start(), i) for i, o in enumerate(q["options"]) for m in re.finditer(rf"\b{re.escape(o)}\b", reply, re.I if len(o) > 2 else 0)]
    return max(named)[1] if opened and named else None


def replies(model, tok, prompts, limit, batch, starts=None):
    """Greedy replies, each continuing its given start, and whether each one ended by itself."""
    texts = [chat(tok, p) + s for p, s in zip(prompts, starts or [""] * len(prompts))]
    out = [None] * len(texts)
    order = list(batches(sorted(range(len(texts)), key=lambda i: len(texts[i])), batch))
    inputs = [tok([texts[i] for i in part], return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False) for part in order]

    def generate(x):
        x = x.to(model.get_input_embeddings().weight.device)
        return model.generate(**x, max_new_tokens=limit, do_sample=False, temperature=None, top_p=None, top_k=None,
                              repetition_penalty=1.0, pad_token_id=tok.pad_token_id)[:, x["input_ids"].shape[1]:].cpu()

    # A model split over several GPUs uses one at a time, so other batches can run on the rest.
    with ThreadPoolExecutor(torch.cuda.device_count() or 1) as pool:
        made = list(pool.map(generate, inputs))
    for part, ids in zip(order, made):
        for i, row in zip(part, ids):
            ended = bool({tok.eos_token_id, tok.pad_token_id} & set(row.tolist()))
            out[i] = (tok.decode(row, skip_special_tokens=True), ended)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", required=True, help="an empty or new folder; one file per family and style")
    ap.add_argument("--n", type=int, default=200, help="questions per family")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; use a new --out")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype),
                                                 device_map="auto" if torch.cuda.is_available() else None).eval()
    for style, (_, limit) in STYLES.items():
        for family in REASONING:
            t0, questions = time.time(), tasks.make(family, "test", args.n, 0, None)
            said = replies(model, tok, [ask(q, style) for q in questions], limit, args.batch)
            picked = [choice(text, q, style) for (text, _), q in zip(said, questions)]
            right = [int(p == q["answer"]) for p, q in zip(picked, questions)]
            (out / f"{style}_{family}.json").write_text(json.dumps(
                {"model": args.model, "correct": right, "picked": picked, "replies": said, "questions": questions}))
            print(f"{style} {family}: right {sum(right) / len(right):.3f}, no choice {picked.count(None)}, "
                  f"cut off {sum(not done for _, done in said)}, {time.time() - t0:.0f} s, peak {peak_gb():.1f} GB", flush=True)


if __name__ == "__main__":
    main()
