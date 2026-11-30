"""Video/author metadata and connected groups for leakage-free evaluation."""
import pandas as pd

GROUP_COLUMNS = ("video_id", "author_id")


def group_ids(frame):
    """Require real grouping metadata; missing IDs cannot establish independence."""
    missing = set(GROUP_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(
            f"Missing grouping columns {sorted(missing)}; rerun src/data_cleaning.py "
            "to preserve VideoID and AuthorChannelID.")
    ids = frame[list(GROUP_COLUMNS)].astype("string").fillna("")
    for column in GROUP_COLUMNS:
        ids[column] = ids[column].str.strip()
        if ids[column].eq("").any():
            raise ValueError(f"Every usable comment needs a nonempty {column} for video/author separation.")
    return ids


def connected_groups(frame):
    """Join comments sharing either ID, including transitive video/author links."""
    ids = group_ids(frame)
    parent = list(range(len(frame)))
    sizes = [1] * len(frame)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for column in GROUP_COLUMNS:
        first = {}
        for i, value in enumerate(ids[column]):
            if value not in first:
                first[value] = i
                continue
            a, b = root(i), root(first[value])
            if a != b:
                if sizes[a] < sizes[b]:
                    a, b = b, a
                parent[b] = a
                sizes[a] += sizes[b]
    return pd.Series([root(i) for i in range(len(frame))], index=frame.index, dtype="int64")


def validate_group_separation(rows):
    """Enforce disjoint videos AND authors across dev/test and validation folds."""
    ids = group_ids(rows)
    dev = rows["partition"].eq("dev")
    test = rows["partition"].eq("test")
    for column in GROUP_COLUMNS:
        if not set(ids.loc[dev, column]).isdisjoint(ids.loc[test, column]):
            raise ValueError(f"Shared {column} across development/test partitions; rerun src/make_split.py.")
        folds_per_id = rows.loc[dev, "fold"].groupby(ids.loc[dev, column]).nunique()
        if folds_per_id.gt(1).any():
            raise ValueError(f"Shared {column} across training/validation folds; rerun src/make_split.py.")
