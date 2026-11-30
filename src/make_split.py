import os, json
import emoji
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

if __package__:
    from .grouping import GROUP_COLUMNS, connected_groups, group_ids, validate_group_separation
    from .temporal import publication_times, validate_temporal_holdout
else:
    from grouping import GROUP_COLUMNS, connected_groups, group_ids, validate_group_separation
    from temporal import publication_times, validate_temporal_holdout

SEED, N_FOLDS, TEST_SIZE = 42, 5, 0.2
SPLIT_PATH = "splits/split.csv"


class InsufficientSplitData(ValueError):
    """The sample needs more independent dated comments to support evaluation."""


def build_split(df):
    """Return (split, dev) for the cleaned data. Pure function: no file I/O,
    so check_split.py can rebuild the split and confirm it is deterministic."""
    df = df.sort_values("id").reset_index(drop=True).copy()
    df["published_at"] = publication_times(df)
    if set(df["sentiment"]) != {"negative", "neutral", "positive"}:
        raise InsufficientSplitData("The cleaned data must contain all three sentiment classes; increase --datasize.")
    df[list(GROUP_COLUMNS)] = group_ids(df)
    dates = df["published_at"].dt.normalize()
    date_counts = dates.value_counts().sort_index()
    if len(date_counts) < 2:
        raise InsufficientSplitData("Need at least two distinct UTC publication dates for a chronological split; "
                         "increase --datasize.")
    # Preserve the chronological test cohort before excluding overlapping older
    # comments. Choose the closest whole-day boundary to 20% of cleaned rows;
    # ties favor the earlier boundary (larger test set), without using labels.
    dev_sizes = date_counts.cumsum().iloc[:-1]
    cutoff = (len(df) - dev_sizes - TEST_SIZE * len(df)).abs().idxmin()

    # Preserve all newer test comments. Explicitly exclude any older comment
    # sharing either ID with test, rather than moving a comment across dates.
    is_test = dates.gt(cutoff)
    shares_test_group = pd.Series(False, index=df.index)
    for column in GROUP_COLUMNS:
        shares_test_group |= df[column].isin(df.loc[is_test, column])
    dev = df[~is_test & ~shares_test_group].copy()
    test = df[is_test].copy()
    excluded = df[~is_test & shares_test_group].copy()
    dev_counts = dev["sentiment"].value_counts().reindex(
        ["negative", "neutral", "positive"], fill_value=0)
    if dev_counts.min() < N_FOLDS or test["sentiment"].nunique() != 3:
        raise InsufficientSplitData(
            f"The chronological split needs all three classes in test and at least {N_FOLDS} "
            "development comments per class after video/author overlap removal; increase --datasize. "
            "Dates will not be mixed to balance classes.")
    dev = dev.sort_values("id").reset_index(drop=True)
    test = test.sort_values("id").reset_index(drop=True)

    dev["fold"] = -1
    groups = connected_groups(dev)
    groups_per_class = groups.groupby(dev["sentiment"]).nunique()
    if groups.nunique() < N_FOLDS or groups_per_class.min() < N_FOLDS:
        raise InsufficientSplitData(f"Need at least {N_FOLDS} independent video/author groups per sentiment "
                         "for grouped cross-validation; increase --datasize.")
    skf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, val_idx) in enumerate(skf.split(dev, dev["sentiment"], groups=groups)):
        dev.loc[val_idx, "fold"] = k
    if dev.groupby("fold")["sentiment"].nunique().reindex(range(N_FOLDS), fill_value=0).min() != 3:
        raise InsufficientSplitData("Grouped cross-validation could not put all three classes in every fold; "
                         "increase --datasize. Video/author groups will not be broken apart.")

    dev["partition"] = "dev"
    test["partition"], test["fold"] = "test", -1
    excluded["partition"], excluded["fold"] = "excluded", -1
    split = pd.concat([dev, test, excluded]).sort_values("id").reset_index(drop=True)
    validate_temporal_holdout(split)
    validate_group_separation(split)
    return split, dev


if __name__ == "__main__":
    os.makedirs("splits", exist_ok=True)
    os.makedirs("evidence", exist_ok=True)

    df = pd.read_parquet("data/processed/clean.parquet")
    split, dev = build_split(df)
    split[["id", "partition", "fold"]].to_csv(SPLIT_PATH, index=False)

    # counts for the paper
    summary = {"partition_sizes": split["partition"].value_counts().to_dict()}
    summary["class_counts_by_partition"] = (
        split.groupby("partition")["sentiment"].value_counts().unstack(fill_value=0).to_dict("index"))
    summary["class_counts_by_fold"] = (
        dev.groupby("fold")["sentiment"].value_counts().unstack(fill_value=0).to_dict("index"))
    summary["emoji_counts_by_partition"] = {
        partition: int(rows["text"].map(lambda text: emoji.emoji_count(text) > 0).sum())
        for partition, rows in split.groupby("partition")}
    summary["date_ranges_by_partition"] = {
        partition: {"min": rows["published_at"].min().isoformat(),
                    "max": rows["published_at"].max().isoformat()}
        for partition, rows in split.groupby("partition")}
    summary["test_start_date"] = split.loc[split["partition"].eq("test"), "published_at"].min().date().isoformat()
    test = split.loc[split["partition"].eq("test")]
    excluded = split.loc[split["partition"].eq("excluded")]
    shared_video = excluded["video_id"].isin(test["video_id"])
    shared_author = excluded["author_id"].isin(test["author_id"])
    summary["actual_test_size"] = len(test) / (len(dev) + len(test))
    summary["usable_comments"] = len(dev) + len(test)
    if "requested_usable_comments" in df.attrs:
        summary["requested_usable_comments"] = df.attrs["requested_usable_comments"]
        summary["shortfall"] = max(0, df.attrs["requested_usable_comments"] - summary["usable_comments"])
    summary["test_fraction_of_cleaned"] = len(test) / len(split)
    summary["excluded_comments"] = {"total": len(excluded),
                                    "shared_video_with_test": int(shared_video.sum()),
                                    "shared_author_with_test": int(shared_author.sum()),
                                    "shared_both_with_test": int((shared_video & shared_author).sum())}
    summary["group_counts_by_partition"] = {
        partition: {column: int(rows[column].nunique()) for column in GROUP_COLUMNS}
        for partition, rows in split.groupby("partition")}
    summary["development_connected_groups"] = int(connected_groups(dev).nunique())
    summary["settings"] = {"seed": SEED, "n_folds": N_FOLDS, "test_size": TEST_SIZE,
                           "split_method": "chronological", "date_column": "published_at",
                           "date_granularity": "UTC calendar day", "group_columns": list(GROUP_COLUMNS),
                           "overlap_policy": "exclude older comments sharing video or author with test",
                           "test_size_reference": "cleaned comments before overlap removal",
                           "cross_validation": "stratified connected video/author groups"}
    with open("evidence/split_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
