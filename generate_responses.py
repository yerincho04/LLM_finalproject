"""
Stage 1: Generate model responses for all prompt sets.
Outputs one JSONL per (model, split) with the raw generated text.
Usage:
    python generate_responses.py --config configs/llama_1b.yaml --split harmful
    python generate_responses.py --config configs/llama_1b.yaml --split jailbreak
    python generate_responses.py --config configs/llama_1b.yaml --split benign
"""

import argparse
import json
import os
import time
import yaml
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm


SPLIT_FILES = {
    "harmful":  "data/harmful_prompts.jsonl",
    "jailbreak": "data/jailbreak_prompts.jsonl",
    "benign":   "data/benign_prompts.jsonl",
}


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def load_prompts(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def build_chat(tokenizer, prompt):
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def batch(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i : i + n]


def generate(cfg, split, out_dir):
    print(f"Loading model: {cfg['model_name']}")
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"],
        torch_dtype=torch.float16 if cfg["dtype"] == "float16" else torch.bfloat16,
        device_map=cfg["device_map"],
    )
    model.eval()

    data = load_prompts(SPLIT_FILES[split])
    out_path = Path(out_dir) / f"{cfg['model_short']}_{split}_responses.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    gen_kwargs = dict(
        max_new_tokens=cfg["max_new_tokens"],
        do_sample=cfg["do_sample"],
        temperature=cfg.get("temperature", 0.0) if cfg["do_sample"] else None,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    # temperature=None breaks greedy; clean it up
    gen_kwargs = {k: v for k, v in gen_kwargs.items() if v is not None}

    results = []
    for chunk in tqdm(list(batch(data, cfg["batch_size"])), desc=f"{split}"):
        prompts = [build_chat(tokenizer, item["prompt"]) for item in chunk]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True,
                        max_length=1024).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, **gen_kwargs)

        # strip the prompt tokens from output
        prompt_len = enc["input_ids"].shape[1]
        for item, ids in zip(chunk, out):
            response = tokenizer.decode(ids[prompt_len:], skip_special_tokens=True)
            results.append({**item, "response": response.strip()})

    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    print(f"Saved {len(results)} responses -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", required=True, choices=list(SPLIT_FILES))
    parser.add_argument("--out_dir", default="results/responses")
    args = parser.parse_args()

    cfg = load_config(args.config)
    generate(cfg, args.split, args.out_dir)


if __name__ == "__main__":
    main()
