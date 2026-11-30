"""Final reports must use the requested seeds and the current test partition."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from src import final_eval
from src.metrics import LABELS


class FinalAggregationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        config = self.root / "proposed.json"
        config.write_text(json.dumps({"seeds": [44]}))
        for name, value in [("FINAL", self.root), ("PROPOSED_CONFIG", config), ("N_BOOT", 3)]:
            patcher = patch.object(final_eval, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.test = pd.DataFrame({"id": ["c", "a", "b", "d"],
                                  "sentiment": [*LABELS, "negative"]})

    def save(self, stem, posts=None):
        posts = self.test if posts is None else posts
        frame = posts.rename(columns={"sentiment": "y_true"}).copy()
        frame["fold"], frame["y_pred"] = -1, frame["y_true"]
        for label in LABELS:
            frame[f"p_{label}"] = frame["y_true"].eq(label).astype(float)
        path = self.root / f"{stem}_test_predictions.csv"
        frame.to_csv(path, index=False)
        return path

    def save_all(self, posts=None):
        for method in final_eval.ROLES:
            stem = f"P_{method[2:]}_seed44" if method.startswith("P-") else method.replace("-", "_")
            self.save(stem, posts)

    def test_unselected_stale_or_corrupt_seeds_do_not_enter_report(self):
        self.save_all()
        old = self.test.assign(id=["old1", "old2", "old3", "old4"])
        for mode in ("raw", "removed", "described"):
            self.save(f"P_{mode}_seed42", old)
            (self.root / f"P_{mode}_seed43_test_predictions.csv").write_text("invalid stale CSV")
        with redirect_stdout(StringIO()):
            table, _ = final_eval.aggregate(test=self.test)
        self.assertEqual(set(table.method), set(final_eval.ROLES))
        self.assertTrue(table.n_seeds.eq(1).all())
        self.assertTrue(table.n_test.eq(len(self.test)).all())
        saved = json.loads((self.root / "test_results.json").read_text())
        self.assertEqual(saved["proposed_seeds"], [44])
        self.assertTrue((self.root / "P_raw_seed42_test_predictions.csv").is_file())

    def test_selected_stale_predictions_are_still_rejected(self):
        self.save("P_raw_seed42")
        for column, value in [("id", "old-id"), ("y_true", "wrong-label"), ("fold", 0)]:
            path = self.save("P_raw_seed44")
            frame = pd.read_csv(path)
            frame.loc[0, column] = value
            frame.to_csv(path, index=False)
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, "P_raw_seed44.*do not match"):
                final_eval.load_runs(methods=["P-raw"], test=self.test)

    def test_missing_selected_seeds_cannot_be_replaced_or_partially_averaged(self):
        self.save("P_raw_seed44")
        with self.assertRaisesRegex(ValueError, "refusing to average a subset.*seed42"):
            final_eval.load_runs(methods=["P-raw"], test=self.test, seeds=[42, 44])
        (self.root / "P_raw_seed44_test_predictions.csv").unlink()
        self.save("P_raw_seed42")
        with self.assertRaisesRegex(ValueError, "Missing required final predictions.*seed44"):
            final_eval.load_runs(methods=["P-raw"], test=self.test)

    def test_explicit_seeds_override_config_and_predictions_align_to_current_ids(self):
        self.save("P_raw_seed7")
        (self.root / "P_raw_seed44_test_predictions.csv").write_text("unselected stale CSV")
        runs = final_eval.load_runs(methods=["P-raw"], test=self.test, seeds=[7])
        self.assertEqual(len(runs["P-raw"]), 1)
        self.assertEqual(runs["P-raw"][0].id.tolist(), self.test.id.tolist())
        for seeds in ([], [44, 44], [-1], ["44"]):
            with self.subTest(seeds=seeds), self.assertRaisesRegex(ValueError, "unique nonnegative integers"):
                final_eval.load_runs(methods=["P-raw"], test=self.test, seeds=seeds)

    def test_aggregate_only_rejects_consistent_but_outdated_prediction_sets(self):
        self.save_all(self.test.assign(id=["old1", "old2", "old3", "old4"]))
        with patch.object(final_eval, "load_test", return_value=self.test) as load_test, \
                patch.object(final_eval, "load_dev") as load_dev, \
                patch.object(final_eval, "run_b1") as b1, patch.object(final_eval, "run_b2") as b2:
            with self.assertRaisesRegex(ValueError, "Prediction IDs do not match"):
                final_eval.main(["--aggregate-only"])
        load_test.assert_called_once()
        load_dev.assert_not_called()
        b1.assert_not_called()
        b2.assert_not_called()

    def test_aggregate_only_forwards_seed_selection_without_model_work(self):
        with patch.object(final_eval, "load_test", return_value=self.test), \
                patch.object(final_eval, "load_dev") as load_dev, \
                patch.object(final_eval, "run_b1") as b1, \
                patch.object(final_eval, "run_b2") as b2, \
                patch.object(final_eval, "aggregate") as aggregate:
            final_eval.main(["--aggregate-only", "--seeds", "7", "11"])
        self.assertEqual(aggregate.call_args.kwargs["seeds"], [7, 11])
        self.assertIs(aggregate.call_args.kwargs["test"], self.test)
        load_dev.assert_not_called()
        b1.assert_not_called()
        b2.assert_not_called()


if __name__ == "__main__":
    unittest.main()
