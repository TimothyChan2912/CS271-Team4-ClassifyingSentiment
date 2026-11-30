"""Publication dates used only to construct and verify the temporal holdout."""
import pandas as pd


def parse_publication_times(values):
    """Normalize source timestamps to UTC; never guess dates for invalid rows."""
    times = pd.to_datetime(values.astype("string").str.strip(),
                           format="mixed", errors="coerce", utc=True)
    if times.isna().any():
        raise ValueError(
            "PublishedAt/published_at must contain a valid date for every comment; "
            "missing or invalid dates cannot be used in a chronological split.")
    return times


def publication_times(frame):
    if "published_at" not in frame:
        raise ValueError(
            "Cleaned data is missing published_at; rerun src/data_cleaning.py "
            "to preserve PublishedAt before making the chronological split.")
    return parse_publication_times(frame["published_at"])


def validate_temporal_holdout(rows):
    """Require every test day to follow every training/validation day in UTC."""
    dates = publication_times(rows).dt.normalize()
    latest_dev = dates[rows["partition"].eq("dev")].max()
    earliest_test = dates[rows["partition"].eq("test")].min()
    if not latest_dev < earliest_test:
        raise ValueError(
            "Test comments must be from strictly later UTC dates than all "
            "training/validation comments; rerun src/make_split.py.")
