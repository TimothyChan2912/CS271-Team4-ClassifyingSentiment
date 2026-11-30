# src/check_split.py
import pandas as pd

from make_split import build_split
from data_cleaning import normalize_text
from grouping import validate_group_separation
from temporal import publication_times, validate_temporal_holdout


df = pd.read_parquet("data/processed/clean.parquet")
df["published_at"] = publication_times(df)
sp = pd.read_csv("splits/split.csv")
m = sp.merge(df, on="id")
dev, test = m[m.partition == "dev"], m[m.partition == "test"]

assert len(sp) == len(df) and sp["id"].is_unique, "ids missing or duplicated"
assert set(sp["id"]) == set(df["id"]), "split ids do not match clean data"
assert {"dev", "test"} <= set(sp["partition"]) <= {"dev", "test", "excluded"}, "invalid split partitions"
assert set(dev["id"]).isdisjoint(test["id"]), "dev/test overlap"
validate_temporal_holdout(m)
validate_group_separation(m)
assert set(dev["fold"]) == {0, 1, 2, 3, 4}, "folds missing"
assert (test["fold"] == -1).all(), "test posts must have fold -1"
assert sp.loc[sp["partition"].eq("excluded"), "fold"].eq(-1).all(), "excluded posts must have fold -1"
# no text shared between dev and test, exact or after duplicate normalization
assert set(dev["text"]).isdisjoint(test["text"]), "identical text in dev and test"
assert set(normalize_text(dev["text"])).isdisjoint(normalize_text(test["text"])), \
    "near-duplicate (normalized) text in dev and test"
# every fold has all three classes
for k, g in dev.groupby("fold"):
    assert g["sentiment"].nunique() == 3, f"fold {k} is missing a class"
# determinism: rebuilding from clean.parquet reproduces the saved split exactly
rebuilt, _ = build_split(df)
rebuilt = rebuilt[["id", "partition", "fold"]].sort_values("id").reset_index(drop=True)
saved = sp.sort_values("id").reset_index(drop=True)
pd.testing.assert_frame_equal(rebuilt, saved, check_dtype=False, obj="saved split")
print("All split checks passed.")
print(f"Latest training/validation date: {dev['published_at'].max().date()} UTC; "
      f"earliest test date: {test['published_at'].min().date()} UTC.")
print("No videos or authors are shared across dev/test or training/validation folds.")
print(f"Excluded {int(sp['partition'].eq('excluded').sum())} older comments sharing a video or author with test.")
if "requested_usable_comments" in df.attrs:
    print(f"Usable comments: {len(dev) + len(test):,}; requested target: {df.attrs['requested_usable_comments']:,}.")
