"""Load the development or test partition for experiments.

`load_dev` returns only development rows to experiment code. The cleaned
Parquet file is read internally to validate the saved split against its IDs
and publication dates, videos, and authors. Split metadata and excluded rows
are never returned to models.
`load_test` refuses to return test posts unless FINAL_EVAL=1 is set.
"""
import hashlib
import os

import pandas as pd

if __package__:
    from .grouping import validate_group_separation
    from .temporal import validate_temporal_holdout
else:
    from grouping import validate_group_separation
    from temporal import validate_temporal_holdout

CLEAN = "data/processed/clean.parquet"
SPLIT = "splits/split.csv"


def _load_partition(partition):
    split = pd.read_csv(SPLIT)
    assert split["id"].notna().all() and split["id"].is_unique, "split IDs are missing or duplicated"
    partitions = set(split["partition"])
    assert {"dev", "test"} <= partitions <= {"dev", "test", "excluded"}, "invalid split partitions"
    assert split.loc[split["partition"].ne("dev"), "fold"].eq(-1).all(), "non-dev posts must have fold -1"
    clean = pd.read_parquet(CLEAN)
    merged = split.merge(clean, on="id", how="inner", validate="one_to_one")
    assert len(split) == len(clean) and set(split["id"]) == set(clean["id"]), (
        "clean.parquet and split.csv have different IDs; rerun src/make_split.py")
    validate_temporal_holdout(merged)
    validate_group_separation(merged)
    rows = merged.loc[merged["partition"].eq(partition), ["id", "fold", "text", "sentiment"]]
    assert len(rows) > 0, f"missing {partition} posts in clean.parquet"
    return rows.sort_values("id").reset_index(drop=True)


def dev_fingerprint(dev):
    """Identify training/validation texts, labels, and folds, independent of row order."""
    data = dev[["id", "text", "sentiment", "fold"]].sort_values("id")
    return hashlib.sha256(data.to_json(orient="split", index=False).encode("utf-8")).hexdigest()


def load_dev():
    dev = _load_partition("dev")
    assert set(dev["fold"]) == {0, 1, 2, 3, 4}
    return dev


def load_test():
    if os.environ.get("FINAL_EVAL") != "1":
        raise RuntimeError(
            "Test posts are protected. Set FINAL_EVAL=1 only for the single final "
            "evaluation, after every setting has been chosen on development data.")
    test = _load_partition("test")
    assert test["fold"].eq(-1).all(), "test posts must have fold -1"
    return test.drop(columns="fold")
