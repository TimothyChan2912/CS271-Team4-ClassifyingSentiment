"""Regression checks for the YouTube input and variable dataset sizes."""
from contextlib import redirect_stderr
import hashlib
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from src.data_cleaning import clean_comments, main, prepare_data
from src.data_io import load_dev, load_test
from src.grouping import connected_groups, validate_group_separation
from src.make_split import build_split


def comments(rows):
    raw = pd.DataFrame(rows, columns=["CommentID", "CommentText", "Sentiment"])
    raw["PublishedAt"] = pd.date_range("2024-01-01", periods=len(raw), freq="D", tz="UTC")
    raw["VideoID"] = "video_" + raw["CommentID"]
    raw["AuthorChannelID"] = "author_" + raw["CommentID"]
    return raw


def dated_clean(per_class=10):
    clean, _ = clean_comments(comments([
        (f"{label}_{i}", f"{label} comment {i}", label)
        for i in range(per_class) for label in ["negative", "neutral", "positive"]
    ]))
    return clean


def overlapping_clean():
    clean = dated_clean()
    chronological = clean.sort_values("published_at").index
    clean.loc[chronological[0], "video_id"] = clean.loc[chronological[-1], "video_id"]
    clean.loc[chronological[1], "author_id"] = clean.loc[chronological[-2], "author_id"]
    return clean


class DataPipelineTests(unittest.TestCase):
    def test_cleaning_filters_bad_rows_and_preserves_model_text(self):
        raw = comments([
            ("a", "  Great @Alice https://example.com 😀!  ", " Positive "),
            ("b", "great @Bob www.example.org 😀!", "positive"),
            ("c", "Awful comment", "NEGATIVE"),
            ("d", "What time?\nTomorrow", "Neutral"),
            ("e", "Mixed response @a", "Negative"),
            ("f", "mixed response @b", "Positive"),
            ("g", None, "Neutral"),
            ("h", " \n ", "Neutral"),
            ("i", "@user https://example.com", "Neutral"),
            ("j", "Question?", "Mixed"),
            ("k", "No rating", None),
        ])
        raw["VideoTitle"] = "Metadata must not be a model input"
        clean, counts = clean_comments(raw)
        self.assertEqual(clean.columns.tolist(), ["id", "text", "sentiment", "published_at", "video_id", "author_id"])
        self.assertEqual(clean.id.tolist(), ["youtube_a", "youtube_c", "youtube_d"])
        self.assertEqual(clean.text.tolist(), [
            "Great @Alice https://example.com 😀!", "Awful comment", "What time?\nTomorrow"])
        self.assertEqual(clean.sentiment.tolist(), ["positive", "negative", "neutral"])
        self.assertEqual(clean.published_at.tolist(), raw.PublishedAt.iloc[[0, 2, 3]].tolist())
        self.assertEqual(clean.video_id.tolist(), ["video_a", "video_c", "video_d"])
        self.assertEqual(clean.author_id.tolist(), ["author_a", "author_c", "author_d"])
        self.assertEqual(counts["raw"], 11)
        self.assertEqual(counts["after_empty_removed"], 8)
        self.assertEqual(counts["dropped_invalid_sentiment"], 2)
        self.assertEqual(counts["conflicting_groups"], 1)
        self.assertEqual(counts["conflicting_rows"], 2)
        self.assertEqual(counts["duplicates_removed"], 1)
        self.assertEqual(counts["final"], 3)
        self.assertEqual(counts["posts_with_emoji"], 1)

    def test_augmented_ids_are_removed_before_conflicts_and_metadata_validation(self):
        raw = comments([
            ("a", "Original comment", "Positive"),
            (" a_aug ", "Original comment", "Negative"),
            ("b_aug", "Synthetic comment", "Neutral"),
            ("keep_aug_middle", "Another original", "Neutral"),
            ("c", "Bad experience", "Negative"),
        ])
        raw["PublishedAt"] = raw["PublishedAt"].astype("string")
        raw.loc[2, "PublishedAt"] = "not a date"
        raw.loc[2, ["VideoID", "AuthorChannelID"]] = ""
        clean, counts = clean_comments(raw)
        self.assertEqual(set(clean.id), {"youtube_a", "youtube_c", "youtube_keep_aug_middle"})
        self.assertEqual(clean.loc[clean.id.eq("youtube_a"), "sentiment"].item(), "positive")
        self.assertEqual(counts["raw"], 5)
        self.assertEqual(counts["dropped_augmented_ids"], 2)
        self.assertEqual(counts["after_augmented_removed"], 3)
        self.assertEqual(counts["conflicting_groups"], 0)
        self.assertEqual(counts["final"], 3)

    def test_preparation_backfills_an_augmented_only_initial_batch(self):
        raw = comments([(str(i), f"Comment {i}", ["negative", "neutral", "positive"][i % 3])
                        for i in range(90)])
        raw.loc[:29, "CommentID"] += "_aug"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "youtube.csv"
            raw.to_csv(path, index=False)
            clean, counts = prepare_data(path, datasize=30)
            split, _ = build_split(clean)
            self.assertEqual(set(clean.id), {f"youtube_{i}" for i in range(30, 60)})
            self.assertFalse(split.id.str.endswith("_aug").any())
            self.assertEqual(counts["raw"], 60)
            self.assertEqual(counts["dropped_augmented_ids"], 30)
            self.assertEqual(counts["usable_comments"], 30)
            self.assertTrue(counts["target_reached"])
            raw.iloc[:30].to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Source exhausted.*without a valid split"):
                prepare_data(path, datasize=30)

    def test_usable_target_counts_records_including_multiline_comments(self):
        raw = comments([(str(i), f"Comment {i}", ["negative", "neutral", "positive"][i % 3])
                        for i in range(75)])
        raw.loc[0, "CommentText"] = 'First line,\nsecond "quoted" line 😀'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "youtube.csv"
            raw.to_csv(path, index=False)
            subset, counts = prepare_data(path, datasize=30)
            again, _ = prepare_data(path, datasize=30)
            full, full_counts = prepare_data(path, datasize=100)
            pd.testing.assert_frame_equal(subset, again)
            self.assertEqual(counts["raw"], 30)
            self.assertEqual(counts["datasize_requested"], 30)
            self.assertEqual(counts["usable_comments"], 30)
            self.assertTrue(counts["target_reached"])
            self.assertEqual(counts["shortfall"], 0)
            self.assertEqual(counts["raw_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(set(subset.id), {f"youtube_{i}" for i in range(30)})
            self.assertEqual(subset.loc[subset.id.eq("youtube_0"), "text"].item(), raw.loc[0, "CommentText"])
            self.assertEqual(full_counts["raw"], 75)
            self.assertEqual(full_counts["datasize_requested"], 100)
            self.assertEqual(full_counts["usable_comments"], 75)
            self.assertEqual(full_counts["shortfall"], 25)
            self.assertFalse(full_counts["target_reached"])
            self.assertTrue(full_counts["source_exhausted"])
            pd.testing.assert_frame_equal(
                subset, full[full.id.isin(subset.id)].reset_index(drop=True))

    def test_preparation_backfills_cleaning_and_overlap_exclusions(self):
        raw = comments([(str(i), f"Comment {i}", ["negative", "neutral", "positive"][i % 3])
                        for i in range(90)])
        raw.loc[3, "CommentText"] = raw.loc[0, "CommentText"]
        raw.loc[0, "VideoID"] = raw.loc[29, "VideoID"]
        raw.loc[1, "AuthorChannelID"] = raw.loc[28, "AuthorChannelID"]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "youtube.csv"
            raw.to_csv(path, index=False)
            messages = []
            clean, counts = prepare_data(path, datasize=30, progress=messages.append)
            split, _ = build_split(clean)
            usable = int(split.partition.ne("excluded").sum())
            self.assertGreater(counts["raw"], 30)
            self.assertGreater(counts["preparation_passes"], 1)
            self.assertGreaterEqual(usable, 30)
            self.assertEqual(counts["usable_comments"], usable)
            self.assertEqual(counts["split_excluded"], int(split.partition.eq("excluded").sum()))
            self.assertGreater(counts["duplicates_removed"], 0)
            self.assertGreater(counts["split_excluded"], 0)
            self.assertEqual(clean.attrs["requested_usable_comments"], 30)
            self.assertEqual(counts["datasize_mode"], "usable_comments")
            self.assertTrue(any("30 usable" in message or "/30 usable" in message for message in messages))
            clean.to_parquet(Path(folder) / "clean.parquet", index=False)
            saved = pd.read_parquet(Path(folder) / "clean.parquet")
            self.assertEqual(saved.attrs["requested_usable_comments"], 30)
            pd.testing.assert_frame_equal(build_split(saved)[0], split)

    def test_preparation_reads_more_when_initial_split_is_not_feasible(self):
        raw = comments([(str(i), f"Comment {i}", "positive" if i < 30 else
                         ["negative", "neutral", "positive"][i % 3]) for i in range(120)])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "youtube.csv"
            raw.to_csv(path, index=False)
            clean, counts = prepare_data(path, datasize=30)
            self.assertGreater(counts["raw"], 30)
            self.assertGreaterEqual(counts["usable_comments"], 30)
            validate_group_separation(build_split(clean)[0])

    def test_backfill_rechecks_conflicts_and_ids_across_batch_boundaries(self):
        raw = comments([(str(i), f"Comment {i}", "positive" if i < 30 else
                         ["negative", "neutral", "positive"][i % 3]) for i in range(120)])
        # Both problems appear after the initial 30-record batch was cleaned.
        raw.loc[43, "CommentText"] = raw.loc[2, "CommentText"]
        raw.loc[45, "CommentID"] = raw.loc[0, "CommentID"]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "youtube.csv"
            raw.to_csv(path, index=False)
            clean, counts = prepare_data(path, datasize=30)
            self.assertGreater(counts["raw"], 45)
            self.assertGreaterEqual(counts["usable_comments"], 30)
            self.assertTrue(set(clean.id).isdisjoint({"youtube_0", "youtube_2", "youtube_43"}))
            self.assertEqual(counts["conflicting_groups"], 1)
            self.assertEqual(counts["ambiguous_id_groups"], 1)
            self.assertEqual(counts["ambiguous_id_rows"], 2)

    def test_preparation_reports_exhausted_source_without_weakening_guards(self):
        raw = comments([(str(i), f"Comment {i}", ["negative", "neutral", "positive"][i % 3])
                        for i in range(30)])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "youtube.csv"
            raw.to_csv(path, index=False)
            messages = []
            _, counts = prepare_data(path, datasize=100, progress=messages.append)
            self.assertEqual(counts["shortfall"], 70)
            self.assertIn("70 short", messages[-1])
            raw["VideoID"] = "one-shared-video"
            raw.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Source exhausted.*without a valid split"):
                prepare_data(path, datasize=30)
            raw["PublishedAt"] = "invalid"
            raw.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "valid date"):
                prepare_data(path, datasize=30)

    def test_missing_schema_and_unusable_comments_fail_clearly(self):
        with self.assertRaisesRegex(ValueError, "required columns"):
            clean_comments(pd.DataFrame({"Text": ["old source"]}))
        with self.assertRaisesRegex(ValueError, "No usable"):
            clean_comments(comments([("a", None, "Positive")]))
        with self.assertRaisesRegex(ValueError, "PublishedAt"):
            clean_comments(comments([("a", "A comment", "Positive")]).drop(columns="PublishedAt"))
        for ids in [["a", "a"], ["", "b"]]:
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "CommentID"):
                clean_comments(comments([
                    (ids[0], "First comment", "Positive"),
                    (ids[1], "Second comment", "Negative"),
                ]))

    def test_missing_or_invalid_publication_dates_fail_without_imputation(self):
        for value in [None, "", "not a date", "2024-02-30", 1735689600]:
            raw = comments([("a", "A comment", "Positive")])
            raw["PublishedAt"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "valid date"):
                clean_comments(raw)

    def test_video_and_author_ids_are_required_and_trimmed(self):
        raw = comments([("a", "A comment", "Positive")])
        for column in ["VideoID", "AuthorChannelID"]:
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, column):
                clean_comments(raw.drop(columns=column))
            for value in [None, "", "  "]:
                with self.subTest(column=column, value=value), self.assertRaisesRegex(ValueError, "nonempty"):
                    clean_comments(raw.assign(**{column: value}))
        raw["VideoID"], raw["AuthorChannelID"] = " Video-A ", " User-A "
        clean, _ = clean_comments(raw)
        self.assertEqual(clean.video_id.item(), "Video-A")
        self.assertEqual(clean.author_id.item(), "User-A")

    def test_duplicate_cleaning_keeps_earliest_occurrence_in_utc(self):
        raw = comments([
            ("a", "Same text @later", "Positive"),
            ("z", "same text @earlier", "Positive"),
            ("b", "Another comment", "Neutral"),
        ])
        raw["PublishedAt"] = ["2024-01-02T00:30:00Z", "2024-01-02T01:00:00+02:00",
                              "2024-01-03 12:00:00"]
        clean, _ = clean_comments(raw)
        reordered, _ = clean_comments(raw.sample(frac=1, random_state=7))
        pd.testing.assert_frame_equal(clean, reordered)
        self.assertEqual(set(clean.id), {"youtube_z", "youtube_b"})
        self.assertEqual(clean.loc[clean.id.eq("youtube_z"), "published_at"].item(),
                         pd.Timestamp("2024-01-01T23:00:00Z"))

    def test_ambiguous_comment_ids_are_excluded_with_counts(self):
        raw = comments([("a", "Original text", "Positive"),
                        ("a", "A different version", "Positive"),
                        ("b", "Unambiguous comment", "Neutral")])
        clean, counts = clean_comments(raw)
        self.assertEqual(clean.id.tolist(), ["youtube_b"])
        self.assertEqual(counts["ambiguous_id_groups"], 1)
        self.assertEqual(counts["ambiguous_id_rows"], 2)

    def test_cleaner_rejects_invalid_datasize_without_reading(self):
        for value in ["0", "-5", "1.5", "abc"]:
            with self.subTest(value=value), patch("src.data_cleaning.prepare_data") as prepare, \
                    redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main(["--datasize", value])
                self.assertEqual(error.exception.code, 2)
                prepare.assert_not_called()

    def test_variable_size_split_and_loaders(self):
        for per_class in [10, 30]:
            with self.subTest(per_class=per_class):
                clean = dated_clean(per_class)
                split, _ = build_split(clean)
                rebuilt, _ = build_split(clean.sample(frac=1, random_state=17))
                pd.testing.assert_frame_equal(split, rebuilt)
                data = clean.to_parquet(index=False)
                assignments = split[["id", "partition", "fold"]].to_csv(index=False)
                with patch("src.data_io.CLEAN", BytesIO(data)), \
                        patch("src.data_io.SPLIT", StringIO(assignments)):
                    dev = load_dev()
                with patch("src.data_io.CLEAN", BytesIO(data)), \
                        patch("src.data_io.SPLIT", StringIO(assignments)), \
                        patch.dict(os.environ, {"FINAL_EVAL": "1"}):
                    test = load_test()
                self.assertEqual(len(dev) + len(test), len(clean))
                self.assertEqual(len(test), per_class * 3 // 5)
                self.assertLess(split.loc[split.partition.eq("dev"), "published_at"].max().date(),
                                split.loc[split.partition.eq("test"), "published_at"].min().date())
                self.assertNotIn("published_at", dev.columns)
                self.assertNotIn("published_at", test.columns)
                self.assertFalse({"video_id", "author_id"} & set(dev.columns))
                self.assertFalse({"video_id", "author_id"} & set(test.columns))
                self.assertTrue(set(dev.id).isdisjoint(test.id))
                self.assertEqual(set(dev.id) | set(test.id), set(clean.id))
                for _, fold in dev.groupby("fold"):
                    self.assertEqual(set(fold.sentiment), {"negative", "neutral", "positive"})

    def test_small_sample_requests_larger_datasize(self):
        for labels in [["positive"] * 20, ["negative", "neutral", "positive"],
                       ["negative", "neutral", "positive"] * 4]:
            with self.subTest(labels=labels), self.assertRaisesRegex(ValueError, "--datasize"):
                build_split(pd.DataFrame({"id": range(len(labels)), "sentiment": labels,
                                          "video_id": [f"v{i}" for i in range(len(labels))],
                                          "author_id": [f"a{i}" for i in range(len(labels))],
                                          "published_at": pd.date_range("2024-01-01", periods=len(labels))}))

    def test_split_keeps_all_comments_on_cutoff_date_together(self):
        clean = dated_clean()
        newest = clean.published_at.ge(pd.Timestamp("2024-01-22", tz="UTC"))
        clean.loc[newest, "published_at"] = pd.date_range("2024-02-01", periods=9, freq="h", tz="UTC")
        split, dev = build_split(clean)
        self.assertEqual(len(dev), 21)
        self.assertEqual(set(split.loc[split.partition.eq("test"), "id"]), set(clean.loc[newest, "id"]))

    def test_equal_distance_cutoffs_deterministically_choose_larger_test_set(self):
        clean = dated_clean()
        times = clean.published_at.copy()
        clean.loc[times.lt("2024-01-22"), "published_at"] = pd.Timestamp("2024-01-01", tz="UTC")
        clean.loc[times.between("2024-01-22", "2024-01-27"), "published_at"] = pd.Timestamp("2024-01-02", tz="UTC")
        clean.loc[times.ge("2024-01-28"), "published_at"] = pd.Timestamp("2024-01-03", tz="UTC")
        split, _ = build_split(clean)
        self.assertEqual(int(split.partition.eq("test").sum()), 9)

    def test_split_fails_if_dates_or_class_coverage_cannot_support_holdout(self):
        clean = dated_clean()
        same_day = clean.assign(published_at=pd.date_range("2024-01-01", periods=len(clean), freq="min", tz="UTC"))
        with self.assertRaisesRegex(ValueError, "two distinct UTC"):
            build_split(same_day)
        with self.assertRaisesRegex(ValueError, "missing published_at"):
            build_split(clean.drop(columns="published_at"))
        invalid = clean.copy()
        invalid.loc[0, "published_at"] = pd.NaT
        with self.assertRaisesRegex(ValueError, "valid date"):
            build_split(invalid)
        clean.loc[clean.published_at.ge("2024-01-25"), "sentiment"] = "positive"
        with self.assertRaisesRegex(ValueError, "chronological split needs all three classes"):
            build_split(clean)

    def test_split_check_after_parquet_and_csv_round_trip(self):
        clean = overlapping_clean()
        script = Path(__file__).resolve().parents[1] / "src" / "check_split.py"
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            (work / "data" / "processed").mkdir(parents=True)
            (work / "splits").mkdir()
            clean.to_parquet(work / "data" / "processed" / "clean.parquet", index=False)
            generated = subprocess.run(
                [sys.executable, str(script.with_name("make_split.py"))], cwd=work, capture_output=True, text=True)
            self.assertEqual(generated.returncode, 0, generated.stderr)
            summary = json.loads((work / "evidence" / "split_summary.json").read_text())
            self.assertEqual(summary["settings"]["split_method"], "chronological")
            self.assertEqual(summary["test_start_date"], "2024-01-25")
            self.assertEqual(summary["actual_test_size"], 6 / 28)
            self.assertEqual(summary["test_fraction_of_cleaned"], 0.2)
            self.assertEqual(summary["excluded_comments"], {
                "total": 2, "shared_video_with_test": 1,
                "shared_author_with_test": 1, "shared_both_with_test": 0})
            ranges = summary["date_ranges_by_partition"]
            self.assertLess(pd.Timestamp(ranges["dev"]["max"]).date(),
                            pd.Timestamp(ranges["test"]["min"]).date())
            result = subprocess.run(
                [sys.executable, str(script)], cwd=work, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("All split checks passed.", result.stdout)
            # A saved split with the same IDs/counts but mixed dates must fail.
            split = pd.read_csv(work / "splits" / "split.csv")
            old = split.index[split.partition.eq("dev")][0]
            new = split.index[split.partition.eq("test")][0]
            split.loc[[old, new], ["partition", "fold"]] = split.loc[[new, old], ["partition", "fold"]].to_numpy()
            split.to_csv(work / "splits" / "split.csv", index=False)
            result = subprocess.run(
                [sys.executable, str(script)], cwd=work, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("strictly later UTC dates", result.stderr)

    def test_older_group_overlaps_are_excluded_without_changing_test_dates(self):
        clean = overlapping_clean()
        split, _ = build_split(clean)
        rebuilt, _ = build_split(clean.sample(frac=1, random_state=13))
        pd.testing.assert_frame_equal(split, rebuilt)
        excluded = split[split.partition.eq("excluded")]
        self.assertEqual(set(excluded.id), set(clean.sort_values("published_at").head(2).id))
        self.assertTrue(excluded.fold.eq(-1).all())
        self.assertEqual(set(split.loc[split.partition.eq("test"), "id"]),
                         set(clean.loc[clean.published_at.ge("2024-01-25"), "id"]))
        self.assertEqual(set(split.id), set(clean.id))
        self.assertEqual(len(split), len(clean))
        validate_group_separation(split)
        assignments = split[["id", "partition", "fold"]].to_csv(index=False)
        returned = []
        for loader in [load_dev, load_test]:
            with patch("src.data_io.CLEAN", BytesIO(clean.to_parquet(index=False))), \
                    patch("src.data_io.SPLIT", StringIO(assignments)), \
                    patch.dict(os.environ, {"FINAL_EVAL": "1"}):
                rows = loader()
            self.assertTrue(set(rows.id).isdisjoint(excluded.id))
            self.assertFalse({"video_id", "author_id", "published_at"} & set(rows.columns))
            returned.extend(rows.id)
        self.assertEqual(len(returned) + len(excluded), len(clean))

    def test_transitive_video_author_groups_stay_in_one_validation_fold(self):
        clean = dated_clean(20)
        chain = clean.sort_values("published_at").index[:4]
        # Video A links authors A/B; author B links videos A/B; video B links B/C.
        clean.loc[chain, "video_id"] = ["video_A", "video_A", "video_B", "video_B"]
        clean.loc[chain, "author_id"] = ["author_A", "author_B", "author_B", "author_C"]
        split, dev = build_split(clean)
        self.assertEqual(dev.loc[dev.id.isin(clean.loc[chain, "id"]), "fold"].nunique(), 1)
        self.assertEqual(connected_groups(clean.loc[chain]).nunique(), 1)
        for column in ["video_id", "author_id"]:
            self.assertTrue(set(dev[column]).isdisjoint(split.loc[split.partition.eq("test"), column]))
            for fold in range(5):
                self.assertTrue(set(dev.loc[dev.fold.eq(fold), column]).isdisjoint(
                    dev.loc[dev.fold.ne(fold), column]))
        # Equal strings in different ID namespaces do not identify the same group.
        unrelated = pd.DataFrame({"video_id": ["same", "video"], "author_id": ["author", "same"]})
        self.assertEqual(connected_groups(unrelated).nunique(), 2)

    def test_too_few_independent_groups_fail_without_relaxing_isolation(self):
        for column in ["video_id", "author_id"]:
            clean = dated_clean()
            clean.loc[clean.published_at.lt("2024-01-25"), column] = "only-development-group"
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, "independent video/author groups"):
                build_split(clean)
            clean[column] = "one-group-across-every-date"
            with self.assertRaisesRegex(ValueError, "overlap removal"):
                build_split(clean)

    def test_loaders_reject_video_or_author_leakage_and_missing_metadata(self):
        clean = dated_clean()
        split, _ = build_split(clean)
        assignments = split[["id", "partition", "fold"]].to_csv(index=False)
        dev = split[split.partition.eq("dev")]
        first_dev = dev.iloc[0].id
        other_fold = dev[dev.fold.ne(dev.iloc[0].fold)].iloc[0].id
        first_test = split[split.partition.eq("test")].iloc[0].id
        for column in ["video_id", "author_id"]:
            for target, error in [(first_test, "development/test"), (other_fold, "training/validation")]:
                data = clean.copy()
                data.loc[data.id.eq(target), column] = data.loc[data.id.eq(first_dev), column].item()
                for loader in [load_dev, load_test]:
                    with self.subTest(column=column, error=error, loader=loader.__name__), \
                            patch("src.data_io.CLEAN", BytesIO(data.to_parquet(index=False))), \
                            patch("src.data_io.SPLIT", StringIO(assignments)), \
                            patch.dict(os.environ, {"FINAL_EVAL": "1"}), \
                            self.assertRaisesRegex(ValueError, f"Shared {column} across {error}"):
                        loader()
            for data, error in [(clean.drop(columns=column), "Missing grouping columns"),
                                (clean.assign(**{column: " "}), "nonempty")]:
                with self.subTest(column=column, error=error), \
                        patch("src.data_io.CLEAN", BytesIO(data.to_parquet(index=False))), \
                        patch("src.data_io.SPLIT", StringIO(assignments)), \
                        self.assertRaisesRegex(ValueError, error):
                    load_dev()

    def test_loaders_reject_old_random_splits_same_day_overlap_and_missing_dates(self):
        clean = dated_clean()
        split, _ = build_split(clean)
        assignments = split[["id", "partition", "fold"]].reset_index(drop=True)
        mixed = assignments.copy()
        old = mixed.index[mixed.partition.eq("dev")][0]
        new = mixed.index[mixed.partition.eq("test")][0]
        mixed.loc[[old, new], ["partition", "fold"]] = mixed.loc[[new, old], ["partition", "fold"]].to_numpy()
        same_day = clean.copy()
        latest_dev = split.loc[split.partition.eq("dev")].sort_values("published_at").iloc[-1].id
        first_test = split.loc[split.partition.eq("test")].sort_values("published_at").iloc[0].id
        same_day.loc[same_day.id.eq(latest_dev), "published_at"] = pd.Timestamp("2024-01-25T01:00:00Z")
        same_day.loc[same_day.id.eq(first_test), "published_at"] = pd.Timestamp("2024-01-25T02:00:00Z")
        invalid = clean.copy()
        invalid.loc[0, "published_at"] = pd.NaT
        cases = [(clean, mixed, "strictly later UTC dates"),
                 (same_day, assignments, "strictly later UTC dates"),
                 (clean.drop(columns="published_at"), assignments, "missing published_at"),
                 (invalid, assignments, "valid date")]
        for data, saved, error in cases:
            for loader in [load_dev, load_test]:
                with self.subTest(loader=loader.__name__, error=error), \
                        patch("src.data_io.CLEAN", BytesIO(data.to_parquet(index=False))), \
                        patch("src.data_io.SPLIT", StringIO(saved.to_csv(index=False))), \
                        patch.dict(os.environ, {"FINAL_EVAL": "1"}), \
                        self.assertRaisesRegex(ValueError, error):
                    loader()

    def test_stale_split_rejected_even_if_row_count_matches(self):
        clean = pd.DataFrame([
            {"id": str(i), "text": f"Comment {i}", "sentiment": "positive"} for i in range(6)
        ])
        split = pd.DataFrame({
            "id": ["0", "1", "2", "3", "4", "old-test-id"],
            "partition": ["dev"] * 5 + ["test"], "fold": [0, 1, 2, 3, 4, -1]})
        with patch("src.data_io.CLEAN", BytesIO(clean.to_parquet(index=False))), \
                patch("src.data_io.SPLIT", StringIO(split.to_csv(index=False))), \
                self.assertRaisesRegex(AssertionError, "different IDs"):
            load_dev()


if __name__ == "__main__":
    unittest.main()
