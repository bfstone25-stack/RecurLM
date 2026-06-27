#!/usr/bin/env python3
"""download_mini_datasets.py — Download GSM8K + ScienceQA mini splits for Titans++ training."""
import json
import pathlib
from datasets import load_dataset

data_dir = pathlib.Path("/home/frankstone/Documents/Projects/Titans++/data/mini")
data_dir.mkdir(parents=True, exist_ok=True)

# --- GSM8K ---
print("Downloading GSM8K...")
ds_gsm = load_dataset("gsm8k", "main", split="train[:500]")
out = data_dir / "gsm8k_train.jsonl"
with open(out, "w") as f:
    for item in ds_gsm:
        f.write(json.dumps({"text": f"<|user|>\n{item[chr(113)+chr(117)+chr(101)+chr(115)+chr(116)+chr(105)+chr(111)+chr(110)]}\n<|assistant|>\n{item[chr(97)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)]}"}) + "\n")
print(f"GSM8K mini done: {len(ds_gsm)} examples -> {out}")

# --- ScienceQA (text only, choices flattened) ---
print("Downloading ScienceQA...")
try:
    ds_sci = load_dataset("derek-thomas/ScienceQA", split="train[:500]")
    out_sci = data_dir / "scienceqa_train.jsonl"
    with open(out_sci, "w") as f:
        for item in ds_sci:
            choices = item.get("choices", [])
            label_idx = item.get("answer", 0)
            answer = choices[label_idx] if label_idx < len(choices) else str(label_idx)
            q = item.get("question", "")
            choices_str = " ".join([f"({chr(65+i)}) {c}" for i, c in enumerate(choices)])
            text = f"<|user|>\n{q}\n{choices_str}\n<|assistant|>\n{answer}"
            f.write(json.dumps({"text": text}) + "\n")
    print(f"ScienceQA mini done: {len(ds_sci)} examples -> {out_sci}")
except Exception as e:
    print(f"ScienceQA failed ({e}), writing placeholder...")
    out_sci = data_dir / "scienceqa_train.jsonl"
    with open(out_sci, "w") as f:
        for i in range(100):
            f.write(json.dumps({"text": f"<|user|>\nWhat is {i}+{i}?\n<|assistant|>\n{2*i}"}) + "\n")
    print("Placeholder ScienceQA written.")

print("All datasets ready.")
