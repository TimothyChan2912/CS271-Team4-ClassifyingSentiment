"""Training opt-in and checkpoint reuse, without model downloads or real training."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, mock_open, patch

import numpy as np

from src import proposed_finetune as proposed
from tests.test_proposed import fake_dev


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.cfg = json.loads(proposed.CONFIG.read_text())
        self.dev = fake_dev()
        self.test = self.dev.iloc[:3].drop(columns="fold")
        self.args = SimpleNamespace(train=False, seeds=None, modes=None)
        for name, value in {
            "CKPT": self.root / "checkpoints",
            "OUT": self.root / "proposed",
            "FINAL_OUT": self.root / "final",
        }.items():
            patcher = patch.object(proposed, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def save_checkpoint(self, mode, seed, **updates):
        path = proposed.checkpoint_path(mode, seed)
        path.mkdir(parents=True, exist_ok=True)
        for name in ("model.safetensors", "config.json", "tokenizer.json"):
            (path / name).write_text("test fixture")
        record = {"emoji_mode": mode, "seed": seed, "learning_rate": 3e-5,
                  "config": {**self.cfg, "max_length": 64},
                  "dev_fingerprint": proposed.dev_fingerprint(self.dev), **updates}
        (path / "training_record.json").write_text(json.dumps(record))
        return path

    def save_all_checkpoints(self):
        return [self.save_checkpoint(mode, seed)
                for mode in ["raw", "removed", "described"] for seed in self.cfg["seeds"]]

    def test_default_final_checks_training_data_and_loads_all_weights_without_training(self):
        paths = self.save_all_checkpoints()
        train = Mock(side_effect=AssertionError("default evaluation must never train"))
        predict = Mock(return_value=np.tile([0.1, 0.2, 0.7], (len(self.test), 1)))
        loader = Mock(side_effect=lambda path, device: (
            "tokenizer", "model", proposed.checkpoint_record(path)))
        with patch.object(proposed, "load_test", return_value=self.test), \
                patch.object(proposed, "load_dev", return_value=self.dev) as load_dev, \
                patch.object(proposed, "selected_lr") as select_lr, \
                patch.object(proposed, "load_checkpoint", loader), \
                patch.object(proposed, "versions", return_value={}), \
                redirect_stdout(StringIO()):
            proposed.cmd_final(self.cfg, self.args, "cpu", train_fn=train, predict_fn=predict)
        train.assert_not_called()
        load_dev.assert_called_once()
        select_lr.assert_not_called()
        self.assertEqual([call.args[0] for call in loader.call_args_list], paths)
        for path, call in zip(paths, predict.call_args_list):
            record = proposed.checkpoint_record(path)
            self.assertEqual(call.args[3]["max_length"], 64, "use the checkpoint's saved configuration")
            self.assertEqual(call.args[2], self.test.text.map(proposed.EMOJI[record["emoji_mode"]]).tolist())
            name = f"P_{record['emoji_mode']}_seed{record['seed']}"
            meta = json.loads((proposed.FINAL_OUT / f"{name}_test_metrics.json").read_text())
            self.assertEqual(meta["evaluated"], "saved checkpoint, no retraining")
            self.assertEqual(meta["method_id"], f"P-{record['emoji_mode']}")
            self.assertTrue((proposed.FINAL_OUT / f"{name}_test_predictions.csv").is_file())

    def test_missing_checkpoints_fail_before_evaluation_even_if_one_exists(self):
        for one_exists in (False, True):
            if one_exists:
                self.save_checkpoint("raw", 42)
            with self.subTest(one_exists=one_exists), \
                    patch.object(proposed, "load_test") as load_test, \
                    patch.object(proposed, "load_checkpoint") as load_checkpoint:
                train, predict = Mock(), Mock()
                with self.assertRaisesRegex(SystemExit, "Provide the required checkpoints.*--train"):
                    proposed.cmd_final(self.cfg, self.args, "cpu", train_fn=train, predict_fn=predict)
                load_test.assert_not_called()
                load_checkpoint.assert_not_called()
                train.assert_not_called()
                predict.assert_not_called()
                self.assertFalse(proposed.FINAL_OUT.exists())

    def test_incomplete_or_mislabeled_checkpoints_are_rejected(self):
        for missing in ("model.safetensors", "config.json", "tokenizer.json", "training_record.json"):
            path = self.save_checkpoint("raw", 42)
            (path / missing).unlink()
            with self.subTest(missing=missing), self.assertRaisesRegex(SystemExit, "--train"):
                proposed.require_final_checkpoints(self.cfg, seeds=[42], modes=[])
        self.save_checkpoint("raw", 42, emoji_mode="described")
        with self.assertRaisesRegex(SystemExit, "saved seed or emoji mode"):
            proposed.require_final_checkpoints(self.cfg, seeds=[42], modes=[])

    def test_train_forces_fresh_weights_and_saves_every_seed_and_mode(self):
        paths = self.save_all_checkpoints()
        tok, model = Mock(), Mock()
        model.save_pretrained.side_effect = lambda path: (path / "model.safetensors").write_text("new weights")
        train = Mock(return_value=(tok, model, [{"epoch": 1, "train_loss": 0.1}]))
        predict = Mock(return_value=np.tile([0.1, 0.2, 0.7], (len(self.test), 1)))
        self.args.train = True
        with patch.object(proposed, "load_test", return_value=self.test), \
                patch.object(proposed, "load_dev", return_value=self.dev), \
                patch.object(proposed, "selected_lr", return_value=2e-5), \
                patch.object(proposed, "load_checkpoint") as loader, \
                patch.object(proposed, "versions", return_value={}), redirect_stdout(StringIO()):
            proposed.cmd_final(self.cfg, self.args, "cpu", train_fn=train, predict_fn=predict)
        loader.assert_not_called()
        self.assertEqual(train.call_count, len(paths))
        self.assertEqual([call.args[0] for call in model.save_pretrained.call_args_list], paths)
        self.assertEqual([call.args[0] for call in tok.save_pretrained.call_args_list], paths)
        for path in paths:
            self.assertEqual((path / "model.safetensors").read_text(), "new weights")
            record = proposed.checkpoint_record(path)
            self.assertEqual(record["learning_rate"], 2e-5)
            self.assertEqual(record["config"], self.cfg)
            self.assertEqual(record["trained_on"], f"all {len(self.dev)} dev posts")
            self.assertEqual(record["dev_fingerprint"], proposed.dev_fingerprint(self.dev))

    def test_loader_is_local_only_and_puts_model_in_evaluation_mode(self):
        path = self.save_checkpoint("raw", 42)
        tokenizer_class, model_class = Mock(), Mock()
        transformers = SimpleNamespace(AutoTokenizer=tokenizer_class,
                                       AutoModelForSequenceClassification=model_class)
        with patch.dict(sys.modules, {"transformers": transformers}):
            _, model, record = proposed.load_checkpoint(path, "cpu")
        tokenizer_class.from_pretrained.assert_called_once_with(path, local_files_only=True)
        model_class.from_pretrained.assert_called_once_with(path, local_files_only=True)
        model_class.from_pretrained.return_value.to.assert_called_once_with("cpu")
        self.assertIs(model, model_class.from_pretrained.return_value.to.return_value.eval.return_value)
        self.assertEqual(record["seed"], 42)

    def test_corrupt_weights_report_how_to_recover_without_training(self):
        path = self.save_checkpoint("raw", 42)
        transformers = SimpleNamespace(AutoTokenizer=Mock(), AutoModelForSequenceClassification=Mock())
        transformers.AutoModelForSequenceClassification.from_pretrained.side_effect = OSError("bad weights")
        with patch.dict(sys.modules, {"transformers": transformers}), \
                self.assertRaisesRegex(SystemExit, "(?s)Cannot load saved checkpoint.*--train"):
            proposed.load_checkpoint(path, "cpu")

    def test_standalone_dev_commands_require_explicit_training(self):
        for command in (proposed.cmd_cv, proposed.cmd_ablation):
            with self.subTest(command=command.__name__), patch.object(proposed, "load_dev") as load_dev:
                with self.assertRaisesRegex(SystemExit, "--train"):
                    command(self.cfg, self.args, "cpu")
                load_dev.assert_not_called()

    def test_eval_checkpoint_uses_saved_preprocessing_configuration(self):
        path = self.save_checkpoint("described", 42)
        self.args.path = str(path)
        with patch.object(proposed, "load_test", return_value=self.test), \
                patch.object(proposed, "load_dev", return_value=self.dev), \
                patch.object(proposed, "load_checkpoint", return_value=(
                    "tok", "model", proposed.checkpoint_record(path))), \
                patch.object(proposed, "predict_probs") as predict, \
                patch.object(proposed, "score_test"):
            proposed.cmd_eval_checkpoint(self.cfg, self.args, "cpu")
        self.assertEqual(predict.call_args.args[3]["max_length"], 64)
        self.assertIn("grinning face", predict.call_args.args[2][0])

    def test_final_rejects_any_stale_checkpoint_before_loading_or_predicting(self):
        self.save_all_checkpoints()
        # Even if every other checkpoint is valid, the entire evaluation must stop.
        self.save_checkpoint("described", 44, dev_fingerprint="old-random-split")
        with patch.object(proposed, "load_test", return_value=self.test), \
                patch.object(proposed, "load_dev", return_value=self.dev), \
                patch.object(proposed, "load_checkpoint") as loader:
            train, predict = Mock(), Mock()
            with self.assertRaisesRegex(SystemExit, "(?s)training data does not match.*--train"):
                proposed.cmd_final(self.cfg, self.args, "cpu", train_fn=train, predict_fn=predict)
            loader.assert_not_called()
            train.assert_not_called()
            predict.assert_not_called()
            self.assertFalse(proposed.FINAL_OUT.exists())

    def test_legacy_checkpoint_without_training_provenance_is_rejected(self):
        path = self.save_checkpoint("raw", 42)
        record_path = path / "training_record.json"
        record = json.loads(record_path.read_text())
        del record["dev_fingerprint"]
        record_path.write_text(json.dumps(record))
        with self.assertRaisesRegex(SystemExit, "--train"):
            proposed.require_final_checkpoints(self.cfg, seeds=[42], modes=[])

    def test_eval_checkpoint_rejects_changed_training_data(self):
        path = self.save_checkpoint("raw", 42)
        self.args.path = str(path)
        for column in ["id", "text", "sentiment", "fold"]:
            changed = self.dev.copy()
            changed.loc[0, column] = -1 if column == "fold" else "changed"
            with self.subTest(column=column), \
                    patch.object(proposed, "load_test", return_value=self.test), \
                    patch.object(proposed, "load_dev", return_value=changed), \
                    patch.object(proposed, "load_checkpoint") as loader, \
                    patch.object(proposed, "predict_probs") as predict:
                with self.assertRaisesRegex(SystemExit, "(?s)training data does not match.*--train"):
                    proposed.cmd_eval_checkpoint(self.cfg, self.args, "cpu")
                loader.assert_not_called()
                predict.assert_not_called()

    def test_missing_or_stale_dev_results_request_training(self):
        with patch.object(proposed, "load_dev", return_value=self.dev):
            with self.assertRaisesRegex(SystemExit, "--proposed --train"):
                proposed.validate_saved_dev(self.cfg)
            self.save_dev_results()
            with redirect_stdout(StringIO()):
                proposed.validate_saved_dev(self.cfg)
            self.dev.loc[0, "id"] = "changed_dataset"
            with self.assertRaisesRegex(SystemExit, "(?s)do not match the current split.*--train"):
                proposed.validate_saved_dev(self.cfg)

    def save_dev_results(self):
        proposed.OUT.mkdir()
        (proposed.OUT / "cv_grid.json").write_text(json.dumps({
            "selected_learning_rate": 3e-5, "grid": {"3e-05": {"seeds": self.cfg["seeds"]}},
            "dev_fingerprint": proposed.dev_fingerprint(self.dev)}))
        probs = np.tile([0.1, 0.2, 0.7], (len(self.dev), 1))
        for mode in ("raw", "removed", "described"):
            folder = proposed.OUT / ("cv" if mode == "raw" else "ablation")
            folder.mkdir(exist_ok=True)
            for seed in self.cfg["seeds"]:
                proposed.prediction_frame(self.dev, probs).to_csv(
                    folder / f"P_{mode}_lr3e-05_seed{seed}_predictions.csv", index=False)

    def test_learning_rate_selection_requires_current_training_and_validation_data(self):
        self.save_dev_results()
        self.assertEqual(proposed.selected_lr(self.dev), 3e-5)
        changed = self.dev.copy()
        changed.loc[0, "id"] = "changed"
        with self.assertRaisesRegex(SystemExit, "(?s)selection does not match.*cv --train"):
            proposed.selected_lr(changed)
        path = proposed.OUT / "cv_grid.json"
        legacy = json.loads(path.read_text())
        del legacy["dev_fingerprint"]
        path.write_text(json.dumps(legacy))
        with self.assertRaisesRegex(SystemExit, "cv --train"):
            proposed.selected_lr(self.dev)

    def test_cv_records_the_data_used_for_model_selection(self):
        args = SimpleNamespace(train=True, seeds=[42], lrs=[2e-5])
        with patch.object(proposed, "load_dev", return_value=self.dev), \
                patch.object(proposed, "run_and_save", return_value={"seed": 42}), \
                patch.object(proposed, "summarize", return_value={"mean_cv_macro_f1": 0.5, "mean_fold_sd": 0.1}), \
                redirect_stdout(StringIO()):
            proposed.cmd_cv(self.cfg, args, "cpu")
        self.assertEqual(proposed.selected_lr(self.dev), 2e-5)

    def run_runner(self, options):
        with patch.object(sys, "argv", ["run_all.py", *options]), \
                patch("subprocess.run", return_value=SimpleNamespace(
                    returncode=0, stdout="", stderr="")) as launch, \
                patch("builtins.open", mock_open()), redirect_stdout(StringIO()):
            runpy.run_path(str(proposed.ROOT / "run_all.py"), run_name="__main__")
        return launch.call_args_list

    def test_runner_defaults_to_saved_weights_and_skips_cv_training(self):
        self.save_all_checkpoints()
        with patch.object(proposed, "validate_saved_dev") as validate:
            calls = self.run_runner(["--proposed", "--final"])
        validate.assert_called_once()
        proposed_calls = [call for call in calls if "src/proposed_finetune.py" in call.args[0]]
        self.assertEqual(len(proposed_calls), 1)
        self.assertEqual(proposed_calls[0].args[0][1:], ["src/proposed_finetune.py", "final"])
        self.assertEqual(proposed_calls[0].kwargs["env"]["FINAL_EVAL"], "1")

    def test_runner_missing_weights_stops_before_any_subprocess(self):
        with patch.object(sys, "argv", ["run_all.py", "--proposed", "--final"]), \
                patch("subprocess.run") as launch:
            with self.assertRaisesRegex(SystemExit, "--train"):
                runpy.run_path(str(proposed.ROOT / "run_all.py"), run_name="__main__")
        launch.assert_not_called()

    def test_runner_train_works_without_checkpoints_and_forwards_opt_in(self):
        with patch.object(proposed, "validate_saved_dev") as validate:
            calls = self.run_runner(["--proposed", "--final", "--train"])
        validate.assert_not_called()
        proposed_calls = [call for call in calls if "src/proposed_finetune.py" in call.args[0]]
        self.assertEqual([call.args[0][1:] for call in proposed_calls], [
            ["src/proposed_finetune.py", command, "--train"] for command in ("cv", "ablation", "final")])
        for call in proposed_calls:
            self.assertEqual(call.kwargs["env"]["PROPOSED_TRAINING_TOTAL"],
                             str(sum(proposed.training_run_counts(self.cfg).values())))

    def test_runner_train_without_proposed_stage_only_retrains_b1(self):
        calls = self.run_runner(["--train", "--skip-b2"])
        commands = [call.args[0][1:] for call in calls]
        self.assertIn(["src/baseline_logreg.py", "--train"], commands)
        self.assertIn(["src/run_b1_emoji_ablation.py", "--train"], commands)
        self.assertFalse(any("src/proposed_finetune.py" in command for command in commands))


if __name__ == "__main__":
    unittest.main()
