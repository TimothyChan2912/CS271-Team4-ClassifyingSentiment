import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
import platform
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

if __package__:
    from .data_io import load_dev
    from .metrics import LABELS, align_predictions, binary_pos_neg_accuracy, cv_report
    from .emoji_processing import (convert_emojis_to_text, remove_emojis)

else:
    from data_io import load_dev
    from metrics import LABELS, align_predictions, binary_pos_neg_accuracy, cv_report
    from emoji_processing import (convert_emojis_to_text, remove_emojis)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/baseline_logreg.json"
CHECKPOINTS = ROOT / "checkpoints" / "b1"
EMOJI = {"raw": lambda text: text, "removed": remove_emojis, "described": convert_emojis_to_text}


def make_model(config):
    tfidf = dict(config["tfidf"])
    tfidf["ngram_range"] = tuple(tfidf["ngram_range"])
    return make_pipeline(TfidfVectorizer(**tfidf), LogisticRegression(**config["classifier"]))


def dev_fingerprint(dev):
    """Identify the development texts, labels, and fold assignments, independent of row order."""
    data = dev[["id", "text", "sentiment", "fold"]].sort_values("id")
    return hashlib.sha256(data.to_json(orient="split", index=False).encode("utf-8")).hexdigest()


def reuse_saved_dev(dev, config, prediction_file, metrics_file, emoji_mode="raw"):
    """Reuse compatible out-of-fold results; missing/stale results need fresh CV."""
    try:
        metadata = json.loads(metrics_file.read_text(encoding="utf-8"))
        if metadata["config"] != config or metadata.get("emoji_mode", "raw") != emoji_mode:
            raise ValueError("saved settings differ from the requested configuration")
        if metadata.get("dev_fingerprint") not in (None, dev_fingerprint(dev)):
            raise ValueError("development data or fold assignments have changed")
        predictions = align_predictions(pd.read_csv(prediction_file), dev)
        probs = predictions[[f"p_{label}" for label in LABELS]].to_numpy(dtype=float)
        if (not np.isfinite(probs).all() or not ((probs >= 0) & (probs <= 1)).all()
                or not np.allclose(probs.sum(axis=1), 1.0)):
            raise ValueError("saved probabilities are invalid")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"B1-{emoji_mode}: development results unavailable or stale ({exc}); "
              "running cross-validation.", flush=True)
        return False
    print(f"B1-{emoji_mode}: reusing saved development predictions from {prediction_file}", flush=True)
    return True


def load_or_train_final(dev, config, emoji_mode="raw", force_train=False):
    """Persist the whole fitted pipeline; rebuild missing or incompatible local checkpoints."""
    path = CHECKPOINTS / f"{emoji_mode}.joblib"
    record = {"config": config, "emoji_mode": emoji_mode, "dev_fingerprint": dev_fingerprint(dev),
              "trained_on": f"all {len(dev)} dev posts"}
    if not force_train and path.is_file():
        try:
            saved = joblib.load(path)
            if any(saved[key] != value for key, value in record.items()):
                raise ValueError("saved configuration or development data has changed")
            model = saved["model"]
            if not isinstance(model, Pipeline) or set(model.classes_) != set(LABELS):
                raise ValueError("checkpoint does not contain a fitted B1 pipeline")
        except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError, pickle.UnpicklingError) as exc:
            print(f"B1-{emoji_mode}: cannot reuse {path} ({exc}); retraining.", flush=True)
        else:
            print(f"B1-{emoji_mode}: loaded saved model from {path}", flush=True)
            return model, {**record, "checkpoint": str(path), "evaluated": "saved model, no retraining"}
    else:
        reason = "--train requested" if force_train else "saved model is missing"
        print(f"B1-{emoji_mode}: {reason}; training on all development posts.", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = make_model(config).fit(dev.text.map(EMOJI[emoji_mode]), dev.sentiment)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({**record, "model": model}, path)
    print(f"B1-{emoji_mode}: saved model to {path}", flush=True)
    return model, {**record, "checkpoint": str(path), "evaluated": "newly trained model"}


def run_cv(dev, config, emoji_mode="None"):
    dev = dev.copy()

    if emoji_mode == "described":
        dev["text"] = dev.text.apply(convert_emojis_to_text)
    elif emoji_mode == "removed":
        dev["text"] = dev.text.apply(remove_emojis)
    elif emoji_mode != "None":
        raise ValueError(f"Unknown emoji_mode: {emoji_mode}")

    predictions = []
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for fold in range(config["n_folds"]):
            train, validation = dev.loc[dev.fold != fold], dev.loc[dev.fold == fold]
            model = make_model(config).fit(train.text, train.sentiment)
            rows = validation[["id", "fold", "sentiment"]].rename(
                columns={"sentiment": "y_true"}
            ).copy()
            rows["y_pred"] = model.predict(validation.text)
            probabilities = model.predict_proba(validation.text)
            class_indices = {label: i for i, label in enumerate(model.classes_)}
            for label in LABELS:
                rows[f"p_{label}"] = probabilities[:, class_indices[label]]
            predictions.append(rows)
    oof = pd.concat(predictions).sort_values("id")
    if not oof.id.is_unique or set(oof.id) != set(dev.id):
        raise ValueError("Expected exactly one held-out prediction per development ID.")
    report = cv_report(oof)
    report["binary_pos_neg_vs_B0"] = binary_pos_neg_accuracy(
        oof["y_true"], oof[[f"p_{label}" for label in LABELS]].to_numpy()
    )
    return oof, report


def main(argv=None):
    parser = argparse.ArgumentParser(description="B1 development evaluation with cached predictions.")
    parser.add_argument("--train", action="store_true", help="force fresh cross-validation")
    args = parser.parse_args(argv)
    started = perf_counter()
    config = json.loads(CONFIG.read_text())
    output = ROOT / "evidence"
    dev = load_dev()
    if not args.train and reuse_saved_dev(dev, config, output / "b1_logreg_predictions.csv",
                                         output / "b1_logreg_metrics.json"):
        return
    run_id = "baseline_logreg_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    oof, report = run_cv(dev, config)
    pooled = report["pooled"]
    results = {
        "baseline_id": "baseline_logreg", "run_id": run_id, "config": config,
        "emoji_mode": "raw", "dev_fingerprint": dev_fingerprint(dev),
        "primary_metric": {"name": "macro_f1", "value": pooled["macro_f1"],
                           "direction": "higher_is_better", "units": "unitless_0_to_1"},
        **report,
        "runtime_seconds": perf_counter() - started,
        "hardware": "CPU: " + (platform.processor() or platform.machine()),
        "outputs": {"predictions": str(output / "b1_logreg_predictions.csv"),
                    "results": str(output / "b1_logreg_metrics.json")},
    }
    output.mkdir(parents=True, exist_ok=True)
    oof.to_csv(output / "b1_logreg_predictions.csv", index=False)
    (output / "b1_logreg_metrics.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Pooled macro-F1: {pooled['macro_f1']:.6f}; accuracy: {pooled['accuracy']:.6f}")
    binary = report["binary_pos_neg_vs_B0"]
    print(f"Positive-vs-negative accuracy: {binary['accuracy']:.6f} "
          f"(n={binary['n']}; B0 context only)")
    print(f"Saved {len(oof)} dev predictions to {output.resolve()}")


if __name__ == "__main__":
    main()
