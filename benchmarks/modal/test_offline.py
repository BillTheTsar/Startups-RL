"""Synthetic files only; never import training, torch or the Modal SDK."""

from copy import deepcopy
from datetime import date
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from preflight import audit_result, compare, digest, gpu_summary, prepare, read_json, relative_name
import modal_draft


class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bundle = self.root / "bundle"
        self.output = self.root / "outputs" / "one"
        self.config = {"seed": 42, "device": "cuda", "evaluation_device": "cpu", "training_games": 2,
                       "evaluation_games": 3, "evaluation_interval_games": 2, "checkpoint_interval_games": 2,
                       "max_actions_per_game": 100, "cpu_threads": 1, "evaluation_workers": 1}
        files = {"source/training/continue_training.py": "# synthetic; never executed\n",
                 "inputs/checkpoint.pt": "not a real checkpoint", "inputs/archive.sqlite": "not a database",
                 "inputs/config.json": json.dumps(self.config)}
        for name, data in files.items():
            path = self.bundle / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(data, encoding="utf-8")
        self.manifest = {
            "version": 1, "run_id": "a100-1", "pair_id": "paired-test", "repeat": 1,
            "gpu": "A100-40GB", "seed": 42, "opponent_device": "cpu", "source_revision": "1" * 40,
            "files": {name: digest(self.bundle / name) for name in files},
            "checkpoint": "inputs/checkpoint.pt", "archive": "inputs/archive.sqlite", "config": "inputs/config.json",
            "limits": {"games": 2, "work_seconds": 120, "startup_seconds": 60, "retrieval_seconds": 60,
                       "max_input_bytes": 10000, "max_output_bytes": 10000, "budget_usd": 1},
            "resources": {"cpu": 2, "memory_mib": 4096},
            "pricing": {"checked_on": "2026-12-09", "gpu_usd_per_second": 0.000608,
                        "cpu_usd_per_core_second": 0.0000131, "memory_usd_per_gib_second": 0.00000222,
                        "egress_usd_per_gib": 0.04, "overhead_reserve_usd": 0.1},
            "dependencies": {"python": "3.13", "torch": "2.14.1+cu130", "numpy": "2.5.4",
                             "modal": "1.7.0", "torch_index": "https://download.pytorch.org/whl/cu130"},
        }

    def plan(self):
        return prepare(self.manifest, self.bundle, self.output, today=date(2026, 12, 9))

    def observation(self, plan):
        return {"run_id": plan["run_id"], "comparison_sha256": plan["comparison_sha256"],
                "platform": "modal", "hardware": {"gpu": "synthetic"}, "end_to_end_seconds": 100,
                "work_seconds": 80, "retrieval_seconds": 10, "output_bytes": 1000, "retrieval_verified": True,
                "cpu_seconds": None, "gpu_samples": [
                    {"seconds": second, "used_mib": 100 + 5 * second, "total_mib": 1000, "busy_percent": 50}
                    for second in range(81)]}

    def metrics(self):
        return {"status": "complete", "config": self.config, "completed_games": 2,
                "parent": {"optimizer_steps": 100}, "optimizer_steps": 105,
                "games": [{"game": 1, "updates": 2}, {"game": 2, "updates": 3}],
                "evaluations": [{"game": 2, "completed_games": 3, "capped_games": 0}]}

    def test_both_candidates_preserve_workload_identity(self):
        first = self.plan()
        self.manifest.update(gpu="L4", run_id="l4-1")
        second = self.plan()
        self.assertEqual(first["comparison_sha256"], second["comparison_sha256"])
        self.assertFalse(second["launch_ready"])
        self.assertEqual(second["function_options"]["gpu"], "L4")
        self.assertEqual(second["function_options"]["retries"], 0)
        self.assertEqual(first["expected_evaluation_games"], 3)
        self.assertIn("--until-games", first["command_argv"])
        self.assertNotIn("--catalog-file", first["command_argv"])

    def test_missing_and_unknown_fields_rejected(self):
        del self.manifest["seed"]
        with self.assertRaisesRegex(ValueError, "manifest fields"):
            self.plan()
        self.manifest["seed"] = 42
        self.manifest["launch"] = True
        with self.assertRaises(ValueError):
            self.plan()

    def test_unsafe_names(self):
        for name in (".", "../x", "/x", "C:/x", "source/../x", "source\\x", "source//x", "source/.env", "source/x."):
            with self.subTest(name=name), self.assertRaises(ValueError):
                relative_name(name)

    def test_corrupted_or_missing_files(self):
        path = self.bundle / "inputs/checkpoint.pt"
        path.write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.plan()
        path.unlink()
        with self.assertRaisesRegex(ValueError, "missing inventoried"):
            self.plan()

    def test_unlisted_data_rejected(self):
        (self.bundle / "inputs/archive.sqlite-wal").write_text("active database", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "undeclared file"):
            self.plan()

    def test_nested_or_existing_outputs_rejected(self):
        self.output = self.bundle / "output"
        with self.assertRaisesRegex(ValueError, "disjoint"):
            self.plan()
        self.output = self.root
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.plan()

    def test_limits_are_required_and_finite(self):
        original = deepcopy(self.manifest)
        for field, value in (("games", 0), ("work_seconds", True), ("startup_seconds", 3601),
                             ("budget_usd", float("nan")), ("budget_usd", 0.00001), ("max_input_bytes", 1)):
            self.manifest = deepcopy(original)
            self.manifest["limits"][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.plan()

    def test_unpinned_dependencies_and_fallback_gpu_rejected(self):
        self.manifest["dependencies"]["torch"] = ">=2"
        with self.assertRaisesRegex(ValueError, "pin torch"):
            self.plan()
        self.manifest["dependencies"]["torch"] = "2.14.1+cu130"
        self.manifest["gpu"] = "A100"
        with self.assertRaisesRegex(ValueError, "exactly"):
            self.plan()

    def test_stale_or_future_price_check_rejected(self):
        for day in ("2026-12-01", "2026-12-10"):
            self.manifest["pricing"]["checked_on"] = day
            with self.assertRaisesRegex(ValueError, "price check"):
                self.plan()

    def test_config_mismatch_rejected(self):
        self.manifest["seed"] = 43
        with self.assertRaisesRegex(ValueError, "seed differs"):
            self.plan()

    def test_duplicate_json_and_nonfinite_json_rejected(self):
        path = self.root / "bad.json"
        for data in ('{"a":1,"a":2}', '{"a":NaN}'):
            path.write_text(data, encoding="utf-8")
            with self.assertRaises(ValueError):
                read_json(path)

    def test_import_and_launch_guard_do_not_import_modal(self):
        self.assertNotIn("modal", sys.modules)
        with patch.object(modal_draft, "prepare", return_value=self.plan()), \
                patch.object(modal_draft, "read_json", return_value=self.manifest):
            with self.assertRaisesRegex(RuntimeError, "Draft cannot launch"):
                modal_draft.define_app("unused", self.bundle, self.output)
        self.assertNotIn("modal", sys.modules)

    def test_audit_uses_optimizer_delta_and_separate_gpu_signals(self):
        plan = self.plan()
        result = audit_result(plan, self.metrics(), self.observation(plan))
        self.assertEqual(result["optimizer_updates"], 5)
        self.assertEqual(result["gpu"]["estimated_gpu_busy_seconds"], 40)
        self.assertEqual(result["gpu"]["peak_vram_fraction"], 0.5)
        self.assertIsNone(result["phase_evaluation_throughput"])

    def test_partial_or_unretrieved_runs_rejected(self):
        plan = self.plan()
        metrics = self.metrics()
        metrics["status"] = "paused"
        with self.assertRaisesRegex(ValueError, "incomplete"):
            audit_result(plan, metrics, self.observation(plan))
        observation = self.observation(plan)
        observation["retrieval_verified"] = False
        with self.assertRaisesRegex(ValueError, "retrieved"):
            audit_result(plan, self.metrics(), observation)

    def test_counts_config_limits_and_timings_must_agree(self):
        plan = self.plan()
        for field, value in (("completed_games", 1), ("optimizer_steps", 104), ("config", {}), ("evaluations", [])):
            metrics = self.metrics()
            metrics[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit_result(plan, metrics, self.observation(plan))
        for field, value in (("end_to_end_seconds", 1), ("work_seconds", 121), ("output_bytes", 10001)):
            observation = self.observation(plan)
            observation[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit_result(plan, self.metrics(), observation)

    def test_gpu_data_must_not_silently_be_zero_or_nonmonotonic(self):
        for samples in ([], [self.observation(self.plan())["gpu_samples"][0]]):
            with self.assertRaises(ValueError):
                gpu_summary(samples)
        samples = self.observation(self.plan())["gpu_samples"]
        samples[1]["seconds"] = 0
        with self.assertRaisesRegex(ValueError, "increase"):
            gpu_summary(samples)

    def test_work_mismatch_is_not_a_speedup(self):
        plan = self.plan()
        modal = audit_result(plan, self.metrics(), self.observation(plan))
        windows = {**modal, "platform": "windows-rtx5080", "end_to_end_seconds": 300}
        self.assertEqual(compare(windows, modal)["windows_seconds_over_modal_seconds"], 3)
        windows["optimizer_updates"] += 1
        with self.assertRaisesRegex(ValueError, "unmatched workload"):
            compare(windows, modal)

    def test_incomplete_gpu_coverage_rejected(self):
        plan = self.plan()
        observation = self.observation(plan)
        observation["gpu_samples"] = observation["gpu_samples"][:3]
        with self.assertRaisesRegex(ValueError, "cover"):
            audit_result(plan, self.metrics(), observation)

    def test_template_fails_closed(self):
        example = read_json(Path(__file__).with_name("manifest.example.json"))
        with self.assertRaises(ValueError):
            prepare(example, self.bundle, self.output, today=date(2026, 12, 9))


if __name__ == "__main__":
    unittest.main()
