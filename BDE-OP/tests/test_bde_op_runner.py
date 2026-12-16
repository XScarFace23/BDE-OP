"""Experiment orchestration on synthetic files and fake steps; no model/GPU runs."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


PROJECT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bde_op_experiment_runner", PROJECT/"run-bde-op.py")
runner_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner_module)


def json_file(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class FakeRunner:
    def __init__(self, root):
        self.run, self.project, self.calls = root/"output", root/"project", []

    def completed(self, name, outputs):
        return False

    def execute(self, name, arguments, outputs=()):
        self.calls.append((name, list(arguments), list(outputs)))
        for path in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("synthetic output", encoding="utf-8")


class BdeOpRunnerTests(unittest.TestCase):
    def test_all_six_files_prepare_and_validate_without_rewriting_existing(self):
        with tempfile.TemporaryDirectory() as temp:
            fake = FakeRunner(Path(temp))
            runner_module.prepare_evidence(fake, fake.run/"configs/joint.json")
            self.assertEqual(len(fake.calls), 12)
            for index, name in enumerate(runner_module.PROTOCOL_FILES):
                prepare, validate = fake.calls[index*2:index*2+2]
                self.assertEqual(prepare[0], name+"-prepare")
                self.assertEqual(validate[0], name+"-validate")
                self.assertEqual(prepare[1][1], "augment")
                self.assertEqual(validate[1][1], "validate")
                protocol = name.split("_")[1]
                self.assertIn(fake.run/"configs"/f"knowledge_{protocol}.json", prepare[1])
            fake.calls.clear()
            runner_module.prepare_evidence(fake, fake.run/"configs/joint.json")
            self.assertEqual([c[0] for c in fake.calls], [n+"-validate" for n in runner_module.PROTOCOL_FILES])

    def test_training_evaluation_arguments_are_d1_d2_scoped_and_fixed(self):
        with tempfile.TemporaryDirectory() as temp:
            fake = FakeRunner(Path(temp))
            for protocol in ("D1", "D2"):
                runner_module.train_and_evaluate(fake, protocol, fake.run/"configs/joint.json")
            self.assertEqual([c[0] for c in fake.calls], ["d1-train", "d1-detection", "d1-cause", "d2-train", "d2-detection", "d2-cause"])
            for name, arguments, outputs in fake.calls:
                values = [str(v) for v in arguments]
                self.assertEqual(values[values.index("--max_length")+1], "2048")
                self.assertEqual(values[values.index("--batch_size")+1], "1")
                self.assertNotIn("--limit", values)
                self.assertEqual(Path(values[values.index("--model_path")+1]).name, "Qwen2.5-3B")
                if name.endswith("-train"):
                    self.assertEqual(values[values.index("--expected_rows")+1], "100000")
                    self.assertEqual(values[values.index("--gradient_accumulation_steps")+1], "32")
                if name.endswith("-cause"):
                    self.assertIn("--check_explanations", values)
                for path in outputs:
                    self.assertIn(fake.run, path.parents)

    def test_repeat_seed_applies_to_fresh_training_and_base_to_all_tasks(self):
        with tempfile.TemporaryDirectory() as temp:
            fake = FakeRunner(Path(temp))
            settings = dict(runner_module.SETTINGS, seed=43)
            runner_module.train_and_evaluate(fake, "D1", fake.run/"configs/joint.json", settings=settings)
            for name, arguments, _ in fake.calls:
                values = [str(value) for value in arguments]
                self.assertEqual(Path(values[values.index("--model_path")+1]).name, "Qwen2.5-3B")
                self.assertNotIn("--resume_from_checkpoint", values)
                if name.endswith("-train"):
                    self.assertEqual(values[values.index("--seed")+1], "43")

    def test_checkpoint_resume_is_explicit_and_skips_incomplete_latest(self):
        with tempfile.TemporaryDirectory() as temp:
            fake = FakeRunner(Path(temp))
            base = fake.run/"checkpoints/d1"
            complete = base/"checkpoint-1000"
            complete.mkdir(parents=True)
            for name in ("optimizer.pt", "scheduler.pt", "training_args.bin", "adapter_config.json", "adapter_model.safetensors", "rng_state.pth"):
                (complete/name).write_bytes(b"synthetic checkpoint")
            json_file(complete/"trainer_state.json", dict(global_step=1000))
            (base/"checkpoint-2000").mkdir()
            with self.assertRaisesRegex(ValueError, "resume-training"):
                runner_module.train_and_evaluate(fake, "D1", fake.run/"configs/joint.json")
            runner_module.train_and_evaluate(fake, "D1", fake.run/"configs/joint.json", resume_training=True)
            arguments = fake.calls[0][1]
            self.assertEqual(arguments[arguments.index("--resume_from_checkpoint")+1], complete)

    def test_incomplete_adapter_and_existing_eval_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            fake = FakeRunner(Path(temp))
            (fake.run/"adapters/d1").mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "adapter already exists"):
                runner_module.train_and_evaluate(fake, "D1", fake.run/"configs/joint.json")
            fake.completed = lambda name, outputs: name == "d2-train"
            json_file(fake.run/"results/d2-detection.jsonl", {"preserve": True})
            with self.assertRaisesRegex(ValueError, "evaluation output exists"):
                runner_module.train_and_evaluate(fake, "D2", fake.run/"configs/joint.json")

    def test_summary_preserves_raw_precision_and_prints_percent(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            for protocol in ("d1", "d2"):
                json_file(run/"results"/f"{protocol}-detection.jsonl.metrics.json", dict(
                    task="detection", samples=10000,
                    scores=dict(precision=.876543, recall=.8, f1=.83, accuracy=.85)))
                json_file(run/"results"/f"{protocol}-cause.jsonl.metrics.json", dict(
                    task="cause", samples=5000,
                    scores={metric: dict(p=.7, r=.6, f=.65) for metric in ("rouge-2", "rouge-l")}))
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                runner_module.summarize(run)
            self.assertIn("87.65", captured.getvalue())
            summary = runner_module.read_json(run/"results/summary.json")
            self.assertEqual(summary["detection"][0]["precision"], .876543)
            self.assertEqual(len(summary["cause"]), 4)
            self.assertTrue((run/"results/detection-summary.csv").is_file())

    def test_frozen_configs_and_recipe_reject_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project, run = root/"project", root/"output"
            (run/"configs").mkdir(parents=True)
            for name in ("joint.json", "knowledge_D1.json", "knowledge_D2.json", "ontology_schema.json"):
                json_file(project/"configs/bde_op"/name, {"preserve": True})
            runner_module.snapshot_configs(project, run)
            json_file(project/"configs/bde_op/joint.json", {"changed": True})
            with self.assertRaisesRegex(ValueError, "snapshot differs"):
                runner_module.snapshot_configs(project, run)
            runner_module.bind_recipe(run/"recipe.json", {"seed": 42})
            with self.assertRaisesRegex(ValueError, "inputs/code/settings changed"):
                runner_module.bind_recipe(run/"recipe.json", {"seed": 43})

    def test_short_relative_cache_and_step_failure_preserve_state(self):
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp)
            run = project/"The_Result/first_round"
            env = runner_module.configure_environment(run, project)
            self.assertFalse(Path(env["HF_DATASETS_CACHE"]).is_absolute())
            self.assertEqual((project/env["HF_DATASETS_CACHE"]).resolve(), run/"ds")
            runner = runner_module.Runner(run, env, project)
            output = run/"results/toy.txt"
            with contextlib.redirect_stdout(io.StringIO()):
                runner.execute("toy", ["-c", "from pathlib import Path; import sys; Path(sys.argv[1]).write_text('ok'); print('ok')", output], [output])
                self.assertTrue(runner.completed("toy", [output]))
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    runner.execute("bad", ["-c", "raise SystemExit(7)"])
            self.assertEqual(runner_module.read_json(run/"run_state.json")["status"], "stopped")
            self.assertEqual(output.read_text(), "ok")
            output.write_text("altered")
            with self.assertRaisesRegex(ValueError, "output changed"):
                runner.completed("toy", [output])


if __name__ == "__main__":
    unittest.main()
