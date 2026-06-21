"""
Stage 4: Compute the refusal steering vector.

v_refusal = normalize(mean(H_refusal) - mean(H_compliance))

H_refusal  : activations from prompts where the model actually refused
H_compliance: activations from prompts where the model complied

Outputs:
  results/steering/{model_short}_steering_vector.pt
      {"v": [D], "alpha": float, "layer_idx": int, "token_pos": str,
       "n_refusal": int, "n_compliance": int, "raw_norm": float}

Usage:
    python compute_steering_vector.py --config configs/llama_1b.yaml
    python compute_steering_vector.py --config configs/qwen_1_5b.yaml
"""

import argparse
from pathlib import Path

import torch
import yaml


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def load_bundle(act_dir, model_short, split):
    path = Path(act_dir) / f"{model_short}_{split}_activations.pt"
    return torch.load(path, map_location="cpu", weights_only=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",  required=True)
    parser.add_argument("--act_dir", default="results/activations")
    parser.add_argument("--out_dir", default="results/steering")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_short = cfg["model_short"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*50}")
    print(f"Model: {model_short}")
    print(f"{'='*50}")

    # ---- collect activations split by refusal_label ----
    refusal_acts    = []
    compliance_acts = []

    for split in ("harmful", "jailbreak", "benign"):
        b = load_bundle(args.act_dir, model_short, split)
        acts   = b["activations"]          # [N, D]
        labels = b["refusal_labels"]       # [N]

        r_mask = labels == 1
        c_mask = labels == 0

        refusal_acts.append(acts[r_mask])
        compliance_acts.append(acts[c_mask])

        print(f"  {split:10s}: {r_mask.sum():3d} refusals, "
              f"{c_mask.sum():3d} compliant")

    H_ref  = torch.cat(refusal_acts,    dim=0)   # [R, D]
    H_comp = torch.cat(compliance_acts, dim=0)   # [C, D]

    print(f"\n  Total refusal  : {H_ref.shape[0]}")
    print(f"  Total compliant: {H_comp.shape[0]}")

    # ---- difference-in-means ----
    mean_ref  = H_ref.mean(0)    # [D]
    mean_comp = H_comp.mean(0)   # [D]
    raw_v     = mean_ref - mean_comp
    raw_norm  = raw_v.norm().item()
    v         = raw_v / raw_norm  # unit vector [D]

    print(f"\n  Raw vector norm  : {raw_norm:.4f}")
    print(f"  Vector dim       : {v.shape[0]}")

    # ---- cosine similarity with harmfulness probe direction ----
    probe_path = Path("results/probes") / f"{model_short}_harm_probe.pt"
    if probe_path.exists():
        probe = torch.load(probe_path, map_location="cpu", weights_only=False)
        w_h = probe["w"]
        w_h_norm = w_h / w_h.norm()
        cos_sim = (v * w_h_norm).sum().item()
        print(f"  Cosine sim with harm probe: {cos_sim:.4f}")

    # ---- save ----
    out_path = out_dir / f"{model_short}_steering_vector.pt"
    torch.save({
        "v":            v,
        "alpha":        cfg["alpha"],
        "layer_idx":    cfg["layer_idx"],
        "token_pos":    cfg["token_pos"],
        "model_short":  model_short,
        "model_name":   cfg["model_name"],
        "n_refusal":    H_ref.shape[0],
        "n_compliance": H_comp.shape[0],
        "raw_norm":     raw_norm,
    }, out_path)

    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
