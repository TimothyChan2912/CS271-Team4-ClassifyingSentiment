"""Final, one-time evaluation on the protected test partition.

Run only after every setting is chosen on development data:
    FINAL_EVAL=1 python src/proposed_finetune.py final   # saved P weights and its ablations
        # add --train to force fresh final training and save all checkpoints
    FINAL_EVAL=1 python src/final_eval.py                # B1, B2, then the combined table
    FINAL_EVAL=1 python src/final_eval.py --aggregate-only  # rebuild from saved predictions

B1 loads its saved pipeline or fits and saves it when missing/stale; --train
forces a refit on all development posts. B2 uses its zero-shot checkpoint.
Results go to evidence/final/.
Aggregation uses the seeds in configs/proposed_finetune.json; --seeds overrides
that selection. Unselected seed files are ignored, while every selected file
must exist and match the current test partition, including in --aggregate-only.

Error bars: 95% bootstrap intervals over test posts (2,000 resamples, seed 0).
For methods with several training seeds, each resample averages macro-F1 across
seeds, so the interval reflects sampling of test posts, and the seed SD is
reported separately. Paired differences use the same resampled posts for both
methods.
"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

if __package__:
    from .data_io import load_dev, load_test
    from .emoji_processing import convert_emojis_to_text, remove_emojis
    from .metrics import LABELS, align_predictions, binary_pos_neg_accuracy, score
else:
    from data_io import load_dev, load_test
    from emoji_processing import convert_emojis_to_text, remove_emojis
    from metrics import LABELS, align_predictions, binary_pos_neg_accuracy, score

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "evidence" / "final"
PROPOSED_CONFIG = ROOT / "configs" / "proposed_finetune.json"
N_BOOT, BOOT_SEED = 2000, 0
ROLES = {"B1": "simple baseline (TF-IDF + logistic regression)",
         "B1-removed": "B1 with emojis removed",
         "B1-described": "B1 with emojis as text",
         "B2": "zero-shot TweetEval RoBERTa = P without fine-tuning",
         "B2-removed": "B2 with emojis removed",
         "B2-described": "B2 with emojis as text",
         "P-raw": "proposed: fine-tuned RoBERTa, emojis kept",
         "P-removed": "ablation: P with emojis removed",
         "P-described": "ablation: P with emojis as text"}
COMPARISONS = [("P-raw", "B1"), ("P-raw", "B2"), ("P-raw", "P-removed"), ("P-raw", "P-described")]
EMOJI = {"raw": lambda text: text, "removed": remove_emojis, "described": convert_emojis_to_text}


def save(name, test, probs, meta):
    FINAL.mkdir(parents=True, exist_ok=True)
    preds = test[["id"]].copy()
    preds["fold"], preds["y_true"] = -1, test["sentiment"].values
    preds["y_pred"] = [LABELS[i] for i in probs.argmax(axis=1)]
    for j, lab in enumerate(LABELS):
        preds[f"p_{lab}"] = probs[:, j]
    preds.to_csv(FINAL / f"{name}_test_predictions.csv", index=False)
    result = {**meta, "partition": "test", **score(preds.y_true, preds.y_pred),
              "binary_pos_neg_vs_B0": binary_pos_neg_accuracy(preds.y_true, probs)}
    (FINAL / f"{name}_test_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{name}: test macro-F1 {result['macro_f1']:.4f} | accuracy {result['accuracy']:.4f}")


def run_b1(dev, test, emoji_mode="raw", train=False):
    if __package__:
        from .baseline_logreg import CONFIG, load_or_train_final
    else:
        from baseline_logreg import CONFIG, load_or_train_final
    config = json.loads(CONFIG.read_text())
    transform = EMOJI[emoji_mode]
    model, info = load_or_train_final(dev, config, emoji_mode, force_train=train)
    probs = model.predict_proba(test.text.map(transform))
    order = [list(model.classes_).index(lab) for lab in LABELS]
    name = "B1" if emoji_mode == "raw" else f"B1_{emoji_mode}"
    save(name, test, probs[:, order], {**info, "method_id": name.replace("_", "-")})


def run_b2(test, device, emoji_mode="raw"):
    if __package__:
        from .baseline_tweeteval import predict
    else:
        from baseline_tweeteval import predict
    b2 = json.loads((ROOT / "evidence" / "b2_tweeteval_metrics.json").read_text())
    revision = (b2["config"].get("model_commit")
                or b2["config"].get("revision_requested") or "main")
    probs, info = predict(test.text.map(EMOJI[emoji_mode]).tolist(), 32, device, revision)
    name = "B2" if emoji_mode == "raw" else f"B2_{emoji_mode}"
    save(name, test, probs, {"method_id": name.replace("_", "-"), "emoji_mode": emoji_mode,
                            "trained_on": "nothing (zero-shot)", **info})


def selected_seeds(seeds=None):
    seeds = json.loads(PROPOSED_CONFIG.read_text())["seeds"] if seeds is None else seeds
    if (not seeds or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(seeds) != len(set(seeds))):
        raise ValueError("Proposed seeds must be a nonempty list of unique nonnegative integers.")
    return list(seeds)


def load_runs(methods=None, test=None, seeds=None):
    """Load exactly the requested methods/seeds and validate all required files."""
    methods = list(ROLES) if methods is None else list(methods)
    unknown = set(methods) - set(ROLES)
    if unknown:
        raise ValueError(f"Unknown final-evaluation methods: {sorted(unknown)}")
    seeds = selected_seeds(seeds) if any(method.startswith("P-") for method in methods) else []
    paths = {
        method: ([FINAL / f"P_{method[2:]}_seed{seed}_test_predictions.csv" for seed in seeds]
                 if method.startswith("P-") else
                 [FINAL / f"{method.replace('-', '_')}_test_predictions.csv"])
        for method in methods}
    missing = [str(path) for files in paths.values() for path in files if not path.is_file()]
    if missing:
        raise ValueError("Missing required final predictions; refusing to average a subset: "
                         + ", ".join(missing)
                         + ". Generate these results or select the intended seeds with --seeds.")
    test = load_test() if test is None else test
    runs = {}
    for method, files in paths.items():
        runs[method] = []
        for path in files:
            try:
                frame = align_predictions(pd.read_csv(path), test)
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
            runs[method].append(frame)
    return runs


def mean_f1(frames, idx=None):
    vals = []
    for f in frames:
        t, p = (f.y_true, f.y_pred) if idx is None else (f.y_true.values[idx], f.y_pred.values[idx])
        vals.append(f1_score(t, p, labels=LABELS, average="macro", zero_division=0))
    return float(np.mean(vals))


def aggregate(methods=None, test=None, seeds=None):
    methods = list(ROLES) if methods is None else list(methods)
    seeds = selected_seeds(seeds) if any(method.startswith("P-") for method in methods) else []
    runs = load_runs(methods=methods, test=test, seeds=seeds)
    assert runs, "no test predictions in evidence/final/"
    n = len(next(iter(runs.values()))[0])
    total = N_BOOT * sum(len(frames) for frames in runs.values())
    print(f"Computing 95% bootstrap confidence intervals: {N_BOOT:,} resamples per method, "
          f"{len(runs)} methods, {n:,} test posts.", flush=True)
    last_report = perf_counter()
    rng = np.random.default_rng(BOOT_SEED)
    boot_idx = rng.integers(0, n, size=(N_BOOT, n))
    boots, completed = {}, 0
    for method_number, (method, frames) in enumerate(runs.items(), 1):
        print(f"  Bootstrap method {method_number}/{len(runs)}: {method} "
              f"({len(frames)} prediction sets)", flush=True)
        values = np.empty(N_BOOT)
        for sample_number, idx in enumerate(boot_idx, 1):
            values[sample_number - 1] = mean_f1(frames, idx)
            completed += len(frames)
            now = perf_counter()
            if now - last_report >= 5 or sample_number == N_BOOT:
                print(f"    {sample_number:,}/{N_BOOT:,} resamples | "
                      f"{completed / total:.0%} overall", flush=True)
                last_report = now
        boots[method] = values
    print("Bootstrap complete. Building final results...", flush=True)

    rows = []
    for method, frames in runs.items():
        reports = [score(f.y_true, f.y_pred) for f in frames]
        per_seed = [r["macro_f1"] for r in reports]
        binary = [binary_pos_neg_accuracy(f.y_true, f[[f"p_{l}" for l in LABELS]].to_numpy())["accuracy"]
                  for f in frames]
        lo, hi = np.percentile(boots[method], [2.5, 97.5])
        rows.append({"method": method, "role": ROLES.get(method, ""), "n_test": n,
                     "n_seeds": len(frames), "macro_f1": np.mean(per_seed),
                     "seed_sd": np.std(per_seed, ddof=1) if len(per_seed) > 1 else 0.0,
                     "ci95_low": lo, "ci95_high": hi,
                     "accuracy": np.mean([r["accuracy"] for r in reports]),
                     **{f"f1_{lab}": np.mean([r["per_class_f1"][lab] for r in reports]) for lab in LABELS},
                     "binary_pos_neg_accuracy": np.mean(binary)})
    order = list(ROLES)
    table = pd.DataFrame(rows).sort_values("method", key=lambda s: s.map(order.index)).round(4)

    diffs = []
    for a, b in COMPARISONS:
        if a in runs and b in runs:
            d = boots[a] - boots[b]
            diffs.append({"comparison": f"{a} minus {b}",
                          "macro_f1_difference": round(mean_f1(runs[a]) - mean_f1(runs[b]), 4),
                          "ci95_low": round(float(np.percentile(d, 2.5)), 4),
                          "ci95_high": round(float(np.percentile(d, 97.5)), 4),
                          "share_of_resamples_above_zero": round(float((d > 0).mean()), 3)})
    FINAL.mkdir(parents=True, exist_ok=True)
    table.to_csv(FINAL / "test_results.csv", index=False)
    pd.DataFrame(diffs).to_csv(FINAL / "test_differences.csv", index=False)
    (FINAL / "test_results.json").write_text(json.dumps(
        {"error_bars": f"95% bootstrap over test posts, {N_BOOT} resamples, seed {BOOT_SEED}; "
                       "seed_sd is the SD of macro-F1 across training seeds",
         "proposed_seeds": seeds,
         "results": table.to_dict("records"), "paired_differences": diffs}, indent=2) + "\n")
    print(table[["method", "n_seeds", "macro_f1", "seed_sd", "ci95_low", "ci95_high",
                 "accuracy", "f1_neutral"]].to_string(index=False))
    if diffs:
        print(pd.DataFrame(diffs).to_string(index=False))
    return table, diffs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--skip-b2", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seeds", type=int, nargs="+",
                    help="proposed-model seeds to aggregate (default: configured seeds)")
    ap.add_argument("--train", action="store_true",
                    help="force B1 retraining; otherwise load saved models or train if missing/stale")
    args = ap.parse_args(argv)
    if args.aggregate_only and args.train:
        ap.error("--train cannot be combined with --aggregate-only")
    methods = [method for method in ROLES if not (args.skip_b2 and method.startswith("B2"))]
    test = load_test()  # validate against the current split even when only aggregating
    if not args.aggregate_only:
        dev = load_dev()
        for mode in EMOJI:
            run_b1(dev, test, mode, train=args.train)
            if not args.skip_b2:
                run_b2(test, args.device, mode)
    return aggregate(methods=methods, test=test, seeds=args.seeds)


if __name__ == "__main__":
    main()
