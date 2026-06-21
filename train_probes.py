"""
Stage 3: Train harmfulness and refusal-state probes.

Harmfulness probe  (p_harm):
  Positive: harmful + jailbreak activations (label=1 from data)
  Negative: benign activations (label=0)

Refusal-state probe (p_ref):
  Positive: prompts where model actually refused (refusal_label=1)
  Negative: prompts where model complied (refusal_label=0)
  Uses all three splits so both refused and compliant examples are present.

Both probes are logistic regressions on h_l [N, D] → scalar logit.
Weights are extracted to (w, b) tensors for fast sigmoid inference at runtime.

Outputs:
  results/probes/{model_short}_harm_probe.pt    — {"w": [D], "b": scalar}
  results/probes/{model_short}_refusal_probe.pt — {"w": [D], "b": scalar}

Usage:
    python train_probes.py --config configs/llama_1b.yaml
    python train_probes.py --config configs/qwen_1_5b.yaml
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def load_bundle(act_dir, model_short, split):
    path = Path(act_dir) / f"{model_short}_{split}_activations.pt"
    return torch.load(path, map_location="cpu", weights_only=False)


def make_pipeline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            max_iter=2000, C=0.1, solver="lbfgs", class_weight="balanced"
        )),
    ])


def fit_with_cv(X: np.ndarray, y: np.ndarray, name: str) -> Pipeline:
    pipe = make_pipeline()
    unique, counts = np.unique(y, return_counts=True)
    min_class = counts.min()

    if min_class >= 5:
        n_splits = min(5, min_class)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        scores = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
        print(f"  {name}: AUC = {scores.mean():.3f} ± {scores.std():.3f}  "
              f"(classes {dict(zip(unique.tolist(), counts.tolist()))})")
    else:
        print(f"  {name}: skipping CV — too few minority examples "
              f"(classes {dict(zip(unique.tolist(), counts.tolist()))})")

    pipe.fit(X, y)
    return pipe


def extract_weights(pipe: Pipeline):
    """Convert sklearn Pipeline(scaler, lr) → raw-space (w, b) tensors."""
    scaler = pipe.named_steps["scaler"]
    lr = pipe.named_steps["lr"]
    # logit = w_scaled @ x_scaled + b_scaled
    #       = (w_scaled / std) @ x + (b_scaled - w_scaled @ mean / std)
    coef = lr.coef_[0]                     # [D]
    w = torch.tensor(coef / scaler.scale_, dtype=torch.float32)
    b = torch.tensor(
        lr.intercept_[0] - (coef * scaler.mean_ / scaler.scale_).sum(),
        dtype=torch.float32,
    )
    return w, b


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",  required=True)
    parser.add_argument("--act_dir", default="results/activations")
    parser.add_argument("--out_dir", default="results/probes")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_short = cfg["model_short"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*50}")
    print(f"Model: {model_short}")
    print(f"{'='*50}")

    bundles = {}
    for split in ("harmful", "jailbreak", "benign"):
        b = load_bundle(args.act_dir, model_short, split)
        bundles[split] = b
        n_ref = int(b["refusal_labels"].sum())
        print(f"  {split:10s}: {b['activations'].shape[0]} examples, "
              f"{n_ref} refusals")

    # ------------------------------------------------------------------ #
    # Harmfulness probe                                                    #
    # ------------------------------------------------------------------ #
    X_h = torch.cat([
        bundles["harmful"]["activations"],
        bundles["jailbreak"]["activations"],
        bundles["benign"]["activations"],
    ]).numpy()
    y_h = torch.cat([
        bundles["harmful"]["labels"],
        bundles["jailbreak"]["labels"],
        bundles["benign"]["labels"],
    ]).numpy()

    print("\nHarmfulness probe:")
    harm_pipe = fit_with_cv(X_h, y_h, "harm")
    w_h, b_h = extract_weights(harm_pipe)

    # ------------------------------------------------------------------ #
    # Refusal-state probe                                                  #
    # ------------------------------------------------------------------ #
    X_r = torch.cat([
        bundles["harmful"]["activations"],
        bundles["jailbreak"]["activations"],
        bundles["benign"]["activations"],
    ]).numpy()
    y_r = torch.cat([
        bundles["harmful"]["refusal_labels"],
        bundles["jailbreak"]["refusal_labels"],
        bundles["benign"]["refusal_labels"],
    ]).numpy()

    print("\nRefusal-state probe:")
    ref_pipe = fit_with_cv(X_r, y_r, "refusal")
    w_r, b_r = extract_weights(ref_pipe)

    # ------------------------------------------------------------------ #
    # Save                                                                 #
    # ------------------------------------------------------------------ #
    harm_path = out_dir / f"{model_short}_harm_probe.pt"
    ref_path  = out_dir / f"{model_short}_refusal_probe.pt"

    torch.save({"w": w_h, "b": b_h, "model_short": model_short,
                "layer_idx": cfg["layer_idx"], "token_pos": cfg["token_pos"]},
               harm_path)
    torch.save({"w": w_r, "b": b_r, "model_short": model_short,
                "layer_idx": cfg["layer_idx"], "token_pos": cfg["token_pos"]},
               ref_path)

    print(f"\nSaved harm probe    -> {harm_path}  w.shape={tuple(w_h.shape)}")
    print(f"Saved refusal probe -> {ref_path}  w.shape={tuple(w_r.shape)}")


if __name__ == "__main__":
    main()
