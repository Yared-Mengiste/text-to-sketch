"""CPU length-evaluation tests. Simulated provenance tests are not real parity."""
import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from builders import build_model
from evals.checkpoint_inputs import prepare_inputs, load_dictionary
from evals.conversion_fidelity import evaluate_logits_files
from evals.prediction_bundle import INFERENCE, file_hash, json_hash, load_bundle, save_bundle
from evals.sequence_length_eval import (LENGTH_RANGES, detect_drop, evaluate_lengths,
    length_range, range_batches, range_summary, validate_parity_gate)
from models.sketchformer.model import GenerationOutput
from tests.test_checkpoint_exporters import tiny_long_config, write_dataset


def simulated_gate_files(root, dictionary, checkpoint):
    """Simulate real artifact metadata to exercise acceptance; test artifacts only."""
    inputs = root / "inputs.npz"
    prepare_inputs(root, dictionary, inputs, fixture=False)
    a, m = load_bundle(inputs)
    a["logits"] = np.random.RandomState(42).randn(len(a["sample_ids"]), 199, 6).astype(np.float32)
    a["predictions"] = a["logits"].argmax(-1)
    for name, framework in (("candidate", "pytorch"), ("reference", "tensorflow")):
        meta = copy.deepcopy(m)
        meta.update(framework=framework, checkpoint_sha256=file_hash(checkpoint),
            configuration={}, configuration_sha256=json_hash({}),
            compatibility={"tf_checkpoint_compatibility": framework == "tensorflow"},
            inference=INFERENCE, source_revision="simulated-unit-test",
            inputs_sha256=file_hash(inputs))
        save_bundle(root / (name + ".npz"), a, meta, predictions=True)
    report = evaluate_logits_files(root / "candidate.npz", root / "reference.npz", output_dir=root)
    return root / "conversion_fidelity_report.json", inputs, report


class LengthEvaluationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dictionary = self.root / "codebook.npy"
        np.save(self.dictionary, [[1., 0.], [0., 1.]])
        self.config = tiny_long_config()
        self.checkpoint = self.root / "model.pt"
        torch.save(build_model(self.config["model"]).state_dict(), self.checkpoint)

    def test_range_boundaries_and_batch_padding_preserve_drawings(self):
        for low, high in LENGTH_RANGES:
            self.assertEqual(length_range(low), f"{low}_{high}")
            self.assertEqual(length_range(high), f"{low}_{high}")
        self.assertIsNone(length_range(0))
        self.assertIsNone(length_range(4097))
        tokens = np.array([4, 1, 5])
        batch = next(range_batches([("a", tokens, self.root)], 200, 2))
        self.assertEqual(batch["tokens"].shape, (1, 200))
        self.assertEqual(batch["lengths"].tolist(), [3])
        self.assertEqual(batch["valid_mask"].sum(), 3)
        self.assertEqual(tokens.tolist(), [4, 1, 5])

    def test_drop_detection_missing_zero_and_empty_baselines(self):
        available = dict(status="available", count=1, completion=1., geometry_f1_2px_median=1.)
        ranges = {f"{low}_{high}": copy.deepcopy(available) for low, high in LENGTH_RANGES}
        ranges["201_512"] = range_summary([])
        ranges["513_1024"]["completion"] = .89
        ranges["1025_2048"]["geometry_f1_2px_median"] = .79
        result = detect_drop(ranges)
        self.assertEqual(result["first_drop_range"], "513_1024")
        self.assertEqual(result["comparisons"]["201_512"]["status"], "unavailable")
        self.assertTrue(result["comparisons"]["1025_2048"]["geometry_drop"])
        ranges["1_200"]["completion"] = 0
        self.assertIsNone(detect_drop(ranges)["comparisons"]["513_1024"]["completion_drop"])
        ranges["1_200"] = range_summary([])
        self.assertIsNone(detect_drop(ranges)["first_drop_range"])
        self.assertTrue(all(c["status"] == "unavailable" for c in detect_drop(ranges)["comparisons"].values()))
        with self.assertRaises(ValueError):
            detect_drop(ranges, completion_ratio=1.1)

    def test_gate_accepts_valid_simulated_provenance_and_rejects_all_other_evidence(self):
        write_dataset(self.root, [[4, 1, 5]])
        path, inputs, report = simulated_gate_files(self.root, self.dictionary, self.checkpoint)
        _, _, identity = load_dictionary(self.dictionary)
        accepted = validate_parity_gate(path, inputs, self.checkpoint, identity)
        self.assertEqual(accepted["status"], "verified")
        for key, value in (("fixture", True), ("identity_verified", False),
                           ("evidence_kind", "extension_regression"), ("status", "FAIL")):
            changed = copy.deepcopy(report)
            changed[key] = value
            path.write_text(json.dumps(changed))
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_parity_gate(path, inputs, self.checkpoint, identity)
        path.write_text(json.dumps(report))
        altered = self.root / "other.pt"
        altered.write_bytes(b"different checkpoint")
        with self.assertRaises(ValueError):
            validate_parity_gate(path, inputs, altered, identity)
        with self.assertRaises(ValueError):
            validate_parity_gate(path, inputs, self.checkpoint, {"sha256": "0" * 64})
        inputs.write_bytes(b"changed bundle")
        with self.assertRaises(ValueError):
            validate_parity_gate(path, inputs, self.checkpoint, identity)
        self.assertEqual(validate_parity_gate(None, None, self.checkpoint, identity,
                                             diagnostic=True)["status"], "diagnostic")

    def test_diagnostic_workflow_empty_ranges_limits_and_deterministic_images(self):
        write_dataset(self.root, [[4, 1, 1, 5], [4, 2, 2, 5],
                                 [4] + [1] * 4095 + [5], [4, 1]])
        calls = []
        def generate(model, batch, max_length=None, use_cache=True):
            calls.append((batch["tokens"].shape[1], max_length))
            # Failed reconstruction never reaches EOS; fill up to the limit.
            tokens = torch.ones((len(batch["sample_ids"]), max_length), dtype=torch.long)
            tokens[:, 0] = 4
            return GenerationOutput(tokens, torch.full((len(tokens),), max_length), torch.zeros(len(tokens), 8))
        with patch("models.sketchformer.model.SketchformerModel.generate", generate):
            reports = [evaluate_lengths(self.root, self.dictionary, self.checkpoint, self.config,
                self.root / name, diagnostic=True, images_per_range=2) for name in ("one", "two")]
        self.assertTrue(all(call == (200, 200) for call in calls))
        result = reports[0]
        self.assertEqual(result["evaluated_count"], 2)
        self.assertEqual(result["excluded_count"], 2)
        self.assertEqual(result["over_capacity_count"], 1)
        self.assertEqual(result["ranges"]["1_200"]["completion"], 0)
        self.assertEqual(result["ranges"]["1_200"]["generation_limit_hit_rate"], 1)
        self.assertEqual(result["ranges"]["201_512"]["count"], 0)
        self.assertIsNone(result["ranges"]["201_512"]["token_accuracy"])
        self.assertEqual(result["final_extension_decision"], "pending")
        with (self.root / "one/visual_review.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["completion_judgment"], "pending")
            self.assertEqual(file_hash(self.root / "one" / row["image"]),
                             file_hash(self.root / "two" / row["image"]))
        self.assertEqual((self.root / "one/visual_review.csv").read_bytes(),
                         (self.root / "two/visual_review.csv").read_bytes())

    def test_all_ranges_use_their_upper_bound_and_different_dataset_is_allowed(self):
        lengths = [200, 201, 513, 1025, 2049]
        sequences = [[4] + [1] * (length - 2) + [5] for length in lengths]
        write_dataset(self.root, [[4, 1, 5]])
        parity_path, inputs, _ = simulated_gate_files(self.root, self.dictionary, self.checkpoint)
        other_data = self.root / "other-data"
        other_data.mkdir()
        write_dataset(other_data, sequences)
        calls = []
        def generate(model, batch, max_length=None, use_cache=True):
            calls.append((batch["tokens"].shape[1], max_length))
            return GenerationOutput(batch["tokens"], batch["lengths"], torch.zeros(len(batch["lengths"]), 8))
        with patch("models.sketchformer.model.SketchformerModel.generate", generate):
            result = evaluate_lengths(other_data, self.dictionary, self.checkpoint, self.config,
                self.root / "all", parity_report=parity_path, parity_inputs=inputs, images_per_range=0)
        self.assertEqual(calls, [(high, high) for _, high in LENGTH_RANGES])
        for summary in result["ranges"].values():
            self.assertEqual(summary["count"], 1)
            self.assertEqual(summary["completion"], 1)
            self.assertEqual(summary["token_accuracy"], 1)
            self.assertEqual(summary["geometry_f1_2px_median"], 1)
        self.assertIsNone(result["drop_detection"]["first_drop_range"])
        self.assertEqual(result["parity_gate"]["status"], "verified")
        self.assertEqual(result["final_extension_decision"], "pending")

    def test_empty_dataset_and_artifact_tampering(self):
        write_dataset(self.root, [[4, 1, 5]])
        path, inputs, report = simulated_gate_files(self.root, self.dictionary, self.checkpoint)
        _, _, identity = load_dictionary(self.dictionary)
        changed = copy.deepcopy(report)
        changed["thresholds"]["min_cosine"] = 0.9
        path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "thresholds"):
            validate_parity_gate(path, inputs, self.checkpoint, identity)
        path.write_text(json.dumps(report))
        with (self.root / "candidate.npz").open("ab") as stream:
            stream.write(b"tampered")
        with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
            validate_parity_gate(path, inputs, self.checkpoint, identity)
        write_dataset(self.root, [])
        result = evaluate_lengths(self.root, self.dictionary, self.checkpoint, self.config,
                                  self.root / "empty", diagnostic=True, images_per_range=0)
        self.assertEqual(result["evaluated_count"], 0)
        self.assertTrue(all(r["status"] == "unavailable" for r in result["ranges"].values()))
