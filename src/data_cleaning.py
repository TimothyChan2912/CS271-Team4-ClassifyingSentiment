"""Prepare labeled YouTube comments for the sentiment models.

--datasize targets usable dev + test comments after cleaning and leakage checks.
Additional raw CSV records are read as needed, up to the end of the source.
Synthetic comments whose source CommentID ends in _aug are always excluded.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import emoji
import pandas as pd

if __package__:
    from .grouping import group_ids
    from .temporal import parse_publication_times
else:
    from grouping import group_ids
    from temporal import parse_publication_times

RAW = "data/raw/youtube-comments-sentiment.csv"
DEFAULT_DATASIZE = 10000
SENTIMENTS = {"negative", "neutral", "positive"}


class NoUsableComments(ValueError):
    """The raw prefix contains no usable comments yet."""


def normalize_text(text):
    """Comparison keys only; the model still receives the original trimmed text."""
    return (text.str.lower()
            .str.replace(r"http\S+|www\.\S+", "", regex=True)
            .str.replace(r"@\w+", "", regex=True)
            .str.replace(r"\s+", " ", regex=True).str.strip())


def clean_comments(raw, *, count_emoji=True):
    """Return comments, split-only timestamps/group IDs, and cleaning counts."""
    columns = {"CommentID": "id", "CommentText": "text", "Sentiment": "sentiment",
               "PublishedAt": "published_at", "VideoID": "video_id", "AuthorChannelID": "author_id"}
    missing = set(columns) - set(raw.columns)
    if missing:
        raise ValueError(f"YouTube CSV is missing required columns: {sorted(missing)}")
    df = raw[list(columns)].rename(columns=columns).copy()
    counts = {"raw": len(df)}

    df["id"] = df["id"].astype("string").fillna("").str.strip()
    # Drop synthetic rows before they can affect duplicates, labels, or split metadata.
    augmented = df["id"].str.endswith("_aug")
    counts["dropped_augmented_ids"] = int(augmented.sum())
    df = df[~augmented].copy()
    counts["after_augmented_removed"] = len(df)
    df["text"] = df["text"].astype("string").fillna("").str.strip()
    df["sentiment"] = df["sentiment"].astype("string").fillna("").str.strip().str.lower()
    df["norm"] = normalize_text(df["text"])
    # Also exclude comments consisting entirely of URLs or mentions.
    df = df[df["norm"].ne("")].copy()
    counts["after_empty_removed"] = len(df)

    # This source already supplies three-class labels; no emotion map is needed.
    valid = df["sentiment"].isin(SENTIMENTS)
    counts["dropped_invalid_sentiment"] = int((~valid).sum())
    df = df[valid].copy()
    df["published_at"] = parse_publication_times(df["published_at"])
    df[["video_id", "author_id"]] = group_ids(df)

    conflicts = df.groupby("norm")["sentiment"].nunique()
    counts["conflicting_groups"] = int((conflicts > 1).sum())
    conflicting = df["norm"].isin(conflicts[conflicts > 1].index)
    counts["conflicting_rows"] = int(conflicting.sum())
    # Retain the earliest occurrence of repeated text, independent of CSV order.
    df = df[~conflicting].sort_values(["published_at", "id"])
    counts["duplicates_removed"] = int(df.duplicated(subset="norm").sum())
    df = df.drop_duplicates(subset="norm")
    # Different surviving texts under the same source ID are ambiguous versions.
    # Remove every version instead of inventing IDs or choosing one arbitrarily.
    ambiguous_ids = df["id"].duplicated(keep=False)
    counts["ambiguous_id_groups"] = int(df.loc[ambiguous_ids, "id"].nunique())
    counts["ambiguous_id_rows"] = int(ambiguous_ids.sum())
    df = df[~ambiguous_ids]
    counts["after_dedup"] = len(df)

    if df.empty:
        detail = " after removing ambiguous CommentID values" if counts["ambiguous_id_rows"] else " after cleaning"
        raise NoUsableComments(f"No usable YouTube comments remain{detail}; increase --datasize.")
    if df["id"].eq("").any() or not df["id"].is_unique:
        raise ValueError("Cleaned comments must have nonempty, unique CommentID values.")

    # Source IDs remain stable when --datasize changes.
    df["id"] = "youtube_" + df["id"]
    out = df[list(columns.values())].sort_values("id").reset_index(drop=True)
    counts["final"] = len(out)
    counts["class_counts"] = out["sentiment"].value_counts().to_dict()
    if count_emoji:
        counts["posts_with_emoji"] = int(out["text"].map(lambda t: emoji.emoji_count(t) > 0).sum())
    return out, counts


def prepare_data(raw_path=RAW, datasize=DEFAULT_DATASIZE, *, progress=None):
    """Read a deterministic prefix until at least datasize comments survive the split.

    Estimate each additional batch from the observed retention rate. The final
    count can exceed the target; a valid smaller split is returned
    with an explicit shortfall only when the source is exhausted. All cleaning
    and split checks are rerun on the combined prefix, so cross-batch duplicates,
    conflicting labels, and shared videos/authors cannot slip through.
    """
    if datasize <= 0:
        raise ValueError("--datasize must be a positive integer.")
    if __package__:
        from .make_split import InsufficientSplitData, build_split
    else:
        from make_split import InsufficientSplitData, build_split

    chunks = []
    raw_count = usable = previous_raw = previous_usable = passes = 0
    next_batch = datasize
    out = counts = None
    split_error = None
    exhausted = False
    columns = ["CommentID", "CommentText", "Sentiment", "PublishedAt", "VideoID", "AuthorChannelID"]
    with pd.read_csv(raw_path, usecols=columns, dtype="string", iterator=True) as reader:
        while True:
            try:
                chunk = reader.get_chunk(next_batch)
            except StopIteration:
                exhausted = True
                break
            if chunk.empty:
                exhausted = True
                break
            exhausted = len(chunk) < next_batch
            chunks.append(chunk)
            raw_count += len(chunk)
            passes += 1
            try:
                out, counts = clean_comments(pd.concat(chunks, ignore_index=True), count_emoji=False)
                split, _ = build_split(out)
                usable = int(split["partition"].ne("excluded").sum())
                split_error = None
            except (NoUsableComments, InsufficientSplitData) as exc:
                usable, split_error = 0, exc
            if progress:
                progress(f"Read {raw_count:,} raw records: {usable:,}/{datasize:,} usable comments"
                         + ("; need more independent dated comments." if split_error else "."))
            if usable >= datasize or exhausted:
                break
            if usable:
                # A marginal rate adapts to heavier overlap deeper in the CSV.
                gained = usable - previous_usable
                rate = (gained / (raw_count - previous_raw) if previous_usable and gained > 0
                        else usable / raw_count)
                next_batch = max(1, math.ceil((datasize - usable) / rate * 1.02))
                next_batch = min(next_batch, max(datasize, raw_count))
            else:
                next_batch = max(datasize, raw_count)
            previous_raw, previous_usable = raw_count, usable

    if out is None or split_error is not None:
        raise ValueError(f"Source exhausted after {raw_count:,} raw records without a valid split: "
                         f"{split_error or 'no usable comments'}. No leakage constraints were relaxed.")
    counts["posts_with_emoji"] = int(out["text"].map(lambda t: emoji.emoji_count(t) > 0).sum())
    out.attrs["requested_usable_comments"] = datasize
    # Hash in a stream instead of loading the entire large CSV into memory.
    with open(raw_path, "rb") as source:
        raw_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    counts.update({"raw_file": str(raw_path), "raw_sha256": raw_sha256,
                   "datasize_requested": datasize, "datasize_mode": "usable_comments",
                   "usable_comments": usable, "split_excluded": len(out) - usable,
                   "target_reached": usable >= datasize, "shortfall": max(0, datasize - usable),
                   "source_exhausted": exhausted, "preparation_passes": passes})
    if progress:
        progress(f"Prepared {usable:,} usable comments from {raw_count:,} raw records."
                 + (f" Source exhausted: {datasize - usable:,} short of the requested target."
                    if usable < datasize else ""))
    return out, counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasize", type=int, default=DEFAULT_DATASIZE,
                        help="target usable dev + test comments after all exclusions (default: 10000)")
    args = parser.parse_args(argv)
    if args.datasize <= 0:
        parser.error("--datasize must be a positive integer")
    out, counts = prepare_data(datasize=args.datasize, progress=lambda message: print(message, flush=True))
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("evidence").mkdir(parents=True, exist_ok=True)
    out.to_parquet("data/processed/clean.parquet", index=False)
    Path("evidence/prepare_data_counts.json").write_text(
        json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
