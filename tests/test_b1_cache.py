"""B1 pipeline persistence and development-cache behavior using small real fits."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from src import baseline_logreg as b1
from src import final_eval
from src import run_b1_emoji_ablation as ablations
from src.metrics import LABELS


class B1CacheTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.config = json.loads(b1.CONFIG.read_text())
        self.dev = pd.DataFrame([
            {"id": f"dev_{fold}_{label}", "text": f"{label} sample{fold} 😀",
             "sentiment": label, "fold": fold}
            for fold in range(5) for label in LABELS])
        self.test = pd.DataFrame([
            {"id": f"test_{label}", "text": f"{label} testexclusive 😀", "sentiment": label}
            for label in LABELS])
        for target, value in [
            ("src.baseline_logreg.ROOT", self.root),
            ("src.baseline_logreg.CHECKPOINTS", self.root / "checkpoints" / "b1"),
            ("src.run_b1_emoji_ablation.OUTPUT", self.root / "evidence" / "ablations" / "b1"),
        ]:
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        for target in ("src.baseline_logreg.load_dev", "src.run_b1_emoji_ablation.load_dev"):
            patcher = patch(target, return_value=self.dev)
            patcher.start()
            self.addCleanup(patcher.stop)

    def populate_dev(self):
        with redirect_stdout(StringIO()):
            b1.main([])
            ablations.main([])

    def test_missing_final_models_train_save_and_reload_full_pipelines(self):
        for mode in ("raw", "removed", "described"):
            with self.subTest(mode=mode), redirect_stdout(StringIO()):
                trained, info = b1.load_or_train_final(self.dev, self.config, mode)
                path = Path(info["checkpoint"])
                self.assertTrue(path.is_file())
                self.assertEqual(info["evaluated"], "newly trained model")
                texts = self.test.text.map(b1.EMOJI[mode])
                expected = trained.predict_proba(texts)
                with patch.object(b1, "make_model", side_effect=AssertionError("must reuse the saved model")):
                    loaded, info = b1.load_or_train_final(
                        self.dev.sample(frac=1, random_state=7), self.config, mode)
                self.assertEqual(info["evaluated"], "saved model, no retraining")
                self.assertEqual(loaded[0].vocabulary_, trained[0].vocabulary_)
                np.testing.assert_array_equal(loaded[0].idf_, trained[0].idf_)
                np.testing.assert_array_equal(loaded[1].coef_, trained[1].coef_)
                np.testing.assert_allclose(loaded.predict_proba(texts), expected)
                self.assertNotIn("testexclusive", loaded[0].vocabulary_)

    def test_force_train_bypasses_existing_model_and_overwrites_checkpoint(self):
        with redirect_stdout(StringIO()):
            b1.load_or_train_final(self.dev, self.config)
            with patch.object(b1, "make_model", wraps=b1.make_model) as make, \
                    patch.object(b1.joblib, "load", side_effect=AssertionError("must force a new fit")), \
                    patch.object(b1.joblib, "dump", wraps=joblib.dump) as save:
                _, info = b1.load_or_train_final(self.dev, self.config, force_train=True)
        make.assert_called_once()
        save.assert_called_once()
        self.assertEqual(info["evaluated"], "newly trained model")
        self.assertEqual(joblib.load(info["checkpoint"])["config"], self.config)

    def test_only_missing_final_variant_is_trained(self):
        with redirect_stdout(StringIO()):
            for mode in b1.EMOJI:
                b1.load_or_train_final(self.dev, self.config, mode)
            (b1.CHECKPOINTS / "removed.joblib").unlink()
            with patch.object(b1, "make_model", wraps=b1.make_model) as make:
                for mode in b1.EMOJI:
                    _, info = b1.load_or_train_final(self.dev, self.config, mode)
                    self.assertEqual(info["evaluated"], "newly trained model" if mode == "removed"
                                     else "saved model, no retraining")
        make.assert_called_once()

    def test_changed_data_or_configuration_invalidates_final_model(self):
        with redirect_stdout(StringIO()):
            b1.load_or_train_final(self.dev, self.config)
            changed = self.dev.copy()
            changed.loc[0, "text"] += " updatedcontent"
            with patch.object(b1, "make_model", wraps=b1.make_model) as make:
                model, _ = b1.load_or_train_final(changed, self.config)
            make.assert_called_once()
            self.assertIn("updatedcontent", model[0].vocabulary_)
            config = json.loads(json.dumps(self.config))
            config["classifier"]["C"] = 0.5
            with patch.object(b1, "make_model", wraps=b1.make_model) as make:
                model, _ = b1.load_or_train_final(changed, config)
            make.assert_called_once()
            self.assertEqual(model[1].C, 0.5)

    def test_incomplete_checkpoint_is_rebuilt_automatically(self):
        b1.CHECKPOINTS.mkdir(parents=True)
        (b1.CHECKPOINTS / "raw.joblib").write_bytes(b"")
        with redirect_stdout(StringIO()):
            _, info = b1.load_or_train_final(self.dev, self.config)
        self.assertEqual(info["evaluated"], "newly trained model")
        self.assertEqual(set(joblib.load(info["checkpoint"])["model"].classes_), set(LABELS))

    def test_unconverged_final_model_is_not_saved(self):
        self.config["classifier"].update(max_iter=1, tol=1e-12)
        with redirect_stdout(StringIO()), self.assertRaises(ConvergenceWarning):
            b1.load_or_train_final(self.dev, self.config)
        self.assertFalse((b1.CHECKPOINTS / "raw.joblib").exists())

    def test_final_evaluation_reuses_models_and_preserves_predictions(self):
        with patch.object(final_eval, "FINAL", self.root / "final"), redirect_stdout(StringIO()):
            for mode in b1.EMOJI:
                final_eval.run_b1(self.dev, self.test, mode)
                name = "B1" if mode == "raw" else f"B1_{mode}"
                path = final_eval.FINAL / f"{name}_test_predictions.csv"
                original = pd.read_csv(path)
                with patch.object(b1, "make_model", side_effect=AssertionError("must not refit")):
                    final_eval.run_b1(self.dev, self.test, mode)
                pd.testing.assert_frame_equal(pd.read_csv(path), original)
                metadata = json.loads((final_eval.FINAL / f"{name}_test_metrics.json").read_text())
                self.assertEqual(metadata["evaluated"], "saved model, no retraining")
                self.assertEqual(metadata["method_id"], name.replace("_", "-"))
                self.assertEqual(metadata["emoji_mode"], mode)

    def test_saved_development_predictions_reused_without_fitting_or_rewriting(self):
        self.populate_dev()
        files = list((self.root / "evidence").rglob("*.*"))
        contents = {path: path.read_bytes() for path in files}
        with patch.object(b1, "run_cv", side_effect=AssertionError("must reuse raw dev results")), \
                patch.object(ablations, "run_cv", side_effect=AssertionError("must reuse ablation results")), \
                redirect_stdout(StringIO()):
            b1.main([])
            ablations.main([])
        self.assertEqual({path: path.read_bytes() for path in files}, contents)
        self.assertFalse(b1.CHECKPOINTS.exists(), "development scoring must never fit all-dev models")

    def test_legacy_development_predictions_are_validated_and_reused(self):
        self.populate_dev()
        path = self.root / "evidence" / "b1_logreg_metrics.json"
        metadata = json.loads(path.read_text())
        del metadata["dev_fingerprint"]
        del metadata["emoji_mode"]
        path.write_text(json.dumps(metadata))
        with patch.object(b1, "run_cv", side_effect=AssertionError("legacy results are reusable")), \
                redirect_stdout(StringIO()):
            b1.main([])

    def test_train_flag_recomputes_all_development_results(self):
        self.populate_dev()
        original_cv = b1.run_cv
        with patch.object(b1, "run_cv", wraps=original_cv) as raw_cv, \
                patch.object(ablations, "run_cv", wraps=original_cv) as ablation_cv, \
                redirect_stdout(StringIO()):
            b1.main(["--train"])
            ablations.main(["--train"])
        raw_cv.assert_called_once()
        self.assertEqual(ablation_cv.call_count, 2)

    def test_only_missing_development_variant_is_regenerated(self):
        self.populate_dev()
        (ablations.OUTPUT / "emoji-removed_predictions.csv").unlink()
        original_cv = b1.run_cv
        with patch.object(b1, "run_cv", wraps=original_cv) as raw_cv, \
                patch.object(ablations, "run_cv", wraps=original_cv) as ablation_cv, \
                redirect_stdout(StringIO()):
            b1.main([])
            ablations.main([])
        raw_cv.assert_not_called()
        ablation_cv.assert_called_once()
        self.assertEqual(ablation_cv.call_args.kwargs["emoji_mode"], "removed")

    def test_stale_development_results_are_regenerated(self):
        self.populate_dev()
        self.dev.loc[0, "text"] += " changedtext"
        with patch.object(b1, "run_cv", wraps=b1.run_cv) as cv, redirect_stdout(StringIO()):
            b1.main([])
        cv.assert_called_once()
        metadata = json.loads((self.root / "evidence" / "b1_logreg_metrics.json").read_text())
        self.assertEqual(metadata["dev_fingerprint"], b1.dev_fingerprint(self.dev))

    def test_invalid_development_ids_labels_folds_or_probabilities_are_not_reused(self):
        self.populate_dev()
        prediction_file = self.root / "evidence" / "b1_logreg_predictions.csv"
        metrics_file = self.root / "evidence" / "b1_logreg_metrics.json"
        original = pd.read_csv(prediction_file)
        for column, value in [("id", "stale-id"), ("y_true", "unknown"), ("fold", -1),
                              ("p_negative", float("nan"))]:
            changed = original.copy()
            changed.loc[0, column] = value
            changed.to_csv(prediction_file, index=False)
            with self.subTest(column=column), redirect_stdout(StringIO()):
                self.assertFalse(b1.reuse_saved_dev(self.dev, self.config, prediction_file, metrics_file))

    def test_final_cli_forwards_train_flag_and_keeps_aggregate_only_model_free(self):
        for train in (False, True):
            with self.subTest(train=train), \
                    patch.object(final_eval, "load_dev", return_value=self.dev), \
                    patch.object(final_eval, "load_test", return_value=self.test), \
                    patch.object(final_eval, "run_b1") as run, \
                    patch.object(final_eval, "run_b2") as run_b2, \
                    patch.object(final_eval, "aggregate"):
                final_eval.main(["--skip-b2", *(["--train"] if train else [])])
                self.assertEqual(run.call_count, 3)
                self.assertTrue(all(call.kwargs["train"] == train for call in run.call_args_list))
                run_b2.assert_not_called()
        with patch.object(final_eval, "load_dev") as load_dev, \
                patch.object(final_eval, "load_test", return_value=self.test) as load_test, \
                patch.object(final_eval, "run_b1") as run, patch.object(final_eval, "aggregate"):
            final_eval.main(["--aggregate-only"])
        load_dev.assert_not_called()
        load_test.assert_called_once()
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
