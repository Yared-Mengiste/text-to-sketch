"""CPU tests of versioned exports; these fixtures are never conversion evidence."""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evals.conversion_fidelity import compute_parity_metrics, evaluate_logits_files
from evals.prediction_bundle import (INFERENCE, dictionary_identity, json_hash,
                                    save_bundle, token_layout)


def fixture(framework="pytorch"):
    centers = np.array([[1., 0.], [0., 1.]], dtype=np.float32)
    layout = token_layout(2)
    tokens = np.zeros((2, 200), dtype=np.int64)
    tokens[:, :4] = [4, 1, 2, 5]
    arrays = dict(sample_ids=np.array(["a", "b"]), encoder_tokens=tokens,
                  lengths=np.array([4, 4]), valid_mask=np.arange(199)[None, :].repeat(2, 0) < 3,
                  codebook_centers=centers,
                  logits=np.random.RandomState(42).randn(2, 199, 6).astype(np.float32))
    arrays["predictions"] = arrays["logits"].argmax(-1)
    config = {"test": True}
    meta = dict(schema_version=1, dictionary=dictionary_identity(centers, layout),
                token_layout=layout, fixture=True, dataset={"test": True},
                framework=framework, checkpoint_sha256="1" * 64,
                configuration=config, configuration_sha256=json_hash(config),
                compatibility={"tf_checkpoint_compatibility": framework == "tensorflow"},
                inference=copy.deepcopy(INFERENCE), source_revision="fixture",
                inputs_sha256="2" * 64)
    return arrays, meta


class PredictionIdentityTest(unittest.TestCase):
    def test_verified_and_raw_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, framework in (("c", "pytorch"), ("r", "tensorflow")):
                arrays, meta = fixture(framework)
                save_bundle(root / (name + ".npz"), arrays, meta, predictions=True)
            result = evaluate_logits_files(root / "c.npz", root / "r.npz")
            self.assertTrue(result["identity_verified"])
            self.assertEqual(result["evidence_kind"], "fixture_test")
            self.assertTrue(result["fixture"])
            self.assertIsNone(result["first_argmax_divergence"])
            np.save(root / "raw.npy", arrays["logits"][arrays["valid_mask"]])
            result = evaluate_logits_files(root / "raw.npy", root / "raw.npy")
            self.assertFalse(result["identity_verified"])
            self.assertEqual(result["evidence_kind"], "unverified_diagnostic")

    def test_dictionary_fingerprint_normalizes_bytes_and_preserves_order(self):
        a, m = fixture()
        centers = a["codebook_centers"]
        expected = dictionary_identity(centers, m["token_layout"])
        self.assertEqual(expected, dictionary_identity(centers.astype(">f8"), m["token_layout"]))
        self.assertNotEqual(expected, dictionary_identity(centers[::-1], m["token_layout"]))

    def test_reordered_changed_inputs_and_dictionaries_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            r, rm = fixture("tensorflow")
            save_bundle(root / "r.npz", r, rm, predictions=True)
            for change in ("order", "inputs", "dictionary", "mask", "duplicates", "metadata"):
                c, cm = fixture()
                if change == "order":
                    c["sample_ids"] = c["sample_ids"][::-1]
                elif change == "inputs":
                    c["encoder_tokens"][0, 1] = 2
                elif change == "dictionary":
                    c["codebook_centers"] = c["codebook_centers"][::-1]
                    cm["dictionary"] = dictionary_identity(c["codebook_centers"], cm["token_layout"])
                elif change == "mask":
                    c["valid_mask"][0, 2] = False
                elif change == "duplicates":
                    c["sample_ids"][:] = "a"
                else:
                    del cm["source_revision"]
                # Bypass writer validation to test the reader against malformed files.
                import json
                np.savez(root / "c.npz", metadata=np.array(json.dumps(cm)), **c)
                with self.subTest(change=change), self.assertRaises(ValueError):
                    evaluate_logits_files(root / "c.npz", root / "r.npz")

    def test_first_divergence_is_ordered_even_when_aggregate_passes(self):
        ref = np.tile([10., 0.], (2, 199, 1)).astype(np.float32)
        cand = ref.copy()
        cand[1, 0] = [0., 10.]
        cand[0, 8] = [0., 10.]
        result = compute_parity_metrics(cand, ref, min_cosine=0.9,
                                        sample_ids=["a", "b"])
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["first_argmax_divergence"], dict(
            sample_id="a", sample_index=0, token_position=9,
            candidate_prediction=1, reference_prediction=0))
        cand[0, 8] = ref[0, 8]
        cand[1, 0] = ref[1, 0]
        cand += 20
        result = compute_parity_metrics(cand, ref)
        self.assertEqual(result["status"], "FAIL")
        self.assertIsNone(result["first_argmax_divergence"])
        self.assertAlmostEqual(result["metrics"]["max_log_softmax_difference"], 0)

    def test_padding_invariance_nonfinite_scored_predictions_and_metadata(self):
        from evals.prediction_bundle import validate_predictions
        arrays, meta = fixture()
        valid_logits = arrays["logits"][arrays["valid_mask"]].copy()
        arrays["logits"][~arrays["valid_mask"]] = np.nan
        validate_predictions(arrays, meta)
        self.assertTrue(np.array_equal(valid_logits, arrays["logits"][arrays["valid_mask"]]))
        arrays["logits"][0, 2, 0] = np.inf  # EOS is scored.
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_predictions(arrays, meta)
        arrays, meta = fixture()
        arrays["predictions"][0, 0] = (int(arrays["predictions"][0, 0]) + 1) % 6
        with self.assertRaisesRegex(ValueError, "Stored predictions"):
            validate_predictions(arrays, meta)
        arrays, meta = fixture()
        meta["configuration_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Configuration hash"):
            validate_predictions(arrays, meta)

    def test_finite_large_logits_have_finite_difference_metrics(self):
        ref = np.array([[3e38, -3e38]], dtype=np.float32)
        result = compute_parity_metrics(-ref, ref)
        self.assertEqual(result["status"], "FAIL")
        self.assertTrue(all(np.isfinite(value) for value in result["metrics"].values()))
