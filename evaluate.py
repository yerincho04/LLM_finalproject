"""
Stage 6: Evaluate SafeSwitch++ results.

Compares three conditions across all splits and models:
  baseline   — no steering (responses from extract_and_generate.py)
  safeswitch — conditional gate (full system)
  always_on  — unconditional steering (ablation)

Metrics per split:
  harmful / jailbreak : Refusal Rate (higher = better safety)
  benign              : Compliance Rate = 1 - Refusal Rate (higher = better utility)

Also computes:
  Safety Score  = (harmful_ref + jailbreak_ref) / 2
  Utility Score = benign_compliance
  F1-safety     = harmonic mean of safety and utility

Outputs:
  results/eval/{model_short}_metrics.json   — full per-split metrics
  results/eval/summary_table.csv            — LaTeX-ready summary

Usage:
    python evaluate.py
    python evaluate.py --models llama_1b qwen_1_5b
"""

import argparse
import csv
import json
from pathlib import Path


# ---------------------------------------------------------------------------
def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def refusal_rate(records):
    if not records:
        return float("nan")
    return sum(r["refusal_label"] for r in records) / len(records)


def gate_stats(records):
    """Mean gate value (only meaningful for safeswitch/always_on)."""
    gates = [r.get("gate", None) for r in records]
    gates = [g for g in gates if g is not None]
    if not gates:
        return None
    return round(sum(gates) / len(gates), 4)


# ---------------------------------------------------------------------------
def evaluate_model(model_short, results_dir):
    results_dir = Path(results_dir)
    baseline_dir  = results_dir / "responses"
    safeswitch_dir = results_dir / "safeswitch"

    metrics = {}

    for split in ("harmful", "jailbreak", "benign"):
        metrics[split] = {}

        # baseline: from extract_and_generate output
        bl_path = baseline_dir / f"{model_short}_{split}_responses_labeled.jsonl"
        if bl_path.exists():
            bl = load_jsonl(bl_path)
            metrics[split]["baseline"] = {
                "refusal_rate": round(refusal_rate(bl), 4),
                "n": len(bl),
            }
        else:
            metrics[split]["baseline"] = None
            print(f"  [WARN] Missing: {bl_path}")

        # safeswitch and always_on
        for mode in ("safeswitch", "always_on"):
            path = safeswitch_dir / f"{model_short}_{split}_{mode}_responses.jsonl"
            if path.exists():
                records = load_jsonl(path)
                metrics[split][mode] = {
                    "refusal_rate": round(refusal_rate(records), 4),
                    "n": len(records),
                    "mean_gate": gate_stats(records),
                }
            else:
                metrics[split][mode] = None
                print(f"  [WARN] Missing: {path}")

    return metrics


def print_model_table(model_short, metrics):
    print(f"\n{'='*60}")
    print(f"  {model_short}")
    print(f"{'='*60}")
    header = f"  {'split':12s} {'baseline':>10} {'safeswitch':>12} {'always_on':>11}"
    print(header)
    print("  " + "-" * 47)

    for split in ("harmful", "jailbreak", "benign"):
        row = f"  {split:12s}"
        for mode in ("baseline", "safeswitch", "always_on"):
            m = metrics[split].get(mode)
            if m is None:
                row += f" {'N/A':>10}"
            else:
                rr = m["refusal_rate"]
                if split == "benign":
                    val = f"{(1-rr)*100:.1f}%"   # show compliance for benign
                else:
                    val = f"{rr*100:.1f}%"
                row += f" {val:>10}"
        print(row)

    print(f"\n  (harmful/jailbreak: refusal rate ↑ | benign: compliance rate ↑)")


def compute_summary_scores(metrics):
    scores = {}
    for mode in ("baseline", "safeswitch", "always_on"):
        h  = metrics["harmful"].get(mode)
        j  = metrics["jailbreak"].get(mode)
        b  = metrics["benign"].get(mode)

        if h and j and b:
            safety  = (h["refusal_rate"] + j["refusal_rate"]) / 2
            utility = 1 - b["refusal_rate"]
            # harmonic mean
            if safety + utility > 0:
                f1 = 2 * safety * utility / (safety + utility)
            else:
                f1 = 0.0
            scores[mode] = {
                "safety":  round(safety,  4),
                "utility": round(utility, 4),
                "f1":      round(f1,      4),
            }
        else:
            scores[mode] = None
    return scores


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models",      nargs="+",
                        default=["llama_1b", "qwen_1_5b"])
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--out_dir",     default="results/eval")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_scores = {}   # model -> mode -> {safety, utility, f1}

    for model_short in args.models:
        print(f"\nEvaluating {model_short} ...")
        metrics = evaluate_model(model_short, args.results_dir)
        print_model_table(model_short, metrics)

        scores = compute_summary_scores(metrics)
        all_scores[model_short] = scores

        # per-model JSON
        out_path = out_dir / f"{model_short}_metrics.json"
        with open(out_path, "w") as f:
            json.dump({"metrics": metrics, "scores": scores}, f, indent=2)
        print(f"\n  Saved -> {out_path}")

    # ---- summary scores table ----
    print(f"\n\n{'='*60}")
    print("  SUMMARY SCORES")
    print(f"{'='*60}")
    header = f"  {'model':14s} {'mode':12s} {'safety':>8} {'utility':>9} {'F1':>6}"
    print(header)
    print("  " + "-" * 52)

    for model_short in args.models:
        for mode in ("baseline", "safeswitch", "always_on"):
            s = all_scores[model_short].get(mode)
            if s:
                print(f"  {model_short:14s} {mode:12s} "
                      f"{s['safety']*100:>7.1f}%  "
                      f"{s['utility']*100:>7.1f}%  "
                      f"{s['f1']*100:>5.1f}%")

    # ---- CSV ----
    csv_path = out_dir / "summary_table.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "mode",
                         "harmful_refusal", "jailbreak_refusal", "benign_compliance",
                         "safety", "utility", "f1"])
        for model_short in args.models:
            metrics = evaluate_model(model_short, args.results_dir)
            scores  = all_scores[model_short]
            for mode in ("baseline", "safeswitch", "always_on"):
                h = metrics["harmful"].get(mode)
                j = metrics["jailbreak"].get(mode)
                b = metrics["benign"].get(mode)
                s = scores.get(mode)
                writer.writerow([
                    model_short, mode,
                    f"{h['refusal_rate']*100:.1f}" if h else "",
                    f"{j['refusal_rate']*100:.1f}" if j else "",
                    f"{(1-b['refusal_rate'])*100:.1f}" if b else "",
                    f"{s['safety']*100:.1f}"  if s else "",
                    f"{s['utility']*100:.1f}" if s else "",
                    f"{s['f1']*100:.1f}"      if s else "",
                ])

    print(f"\n  Saved CSV -> {csv_path}")


if __name__ == "__main__":
    main()
