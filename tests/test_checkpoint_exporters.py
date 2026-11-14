"""Exporter CPU logic tests; real TF checkpoint integration remains a hand-off."""
import ast
import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import torch

from builders import build_model
from evals.checkpoint_inputs import prepare_inputs
from evals.export_checkpoint_predictions import export_predictions, load_export_model
from evals.export_tensorflow_predictions import checkpoint_identity, restore_reconstruction
from evals.prediction_bundle import load_bundle
from scripts.sketchformer.config import compose_training_config

ROOT = Path(__file__).resolve().parents[1]


def tiny_long_config():
    config = compose_training_config("configs/train.yaml", experiment="anime_tok_dict_long")
    model = config["model"]
    model["input"]["token_dictionary"] = dict(codebook_size=2, motion_token_offset=1,
        pad_token_id=0, sep_token_id=3, sos_token_id=4, eos_token_id=5, vocab_size=6)
    model["architecture"].update(d_model=8, latent_dim=8, pool_hidden_dim=8,
        num_heads=2, dim_feedforward=16, num_encoder_layers=1, num_decoder_layers=1,
        gradient_checkpointing=False, dropout=0)
    return config


def write_dataset(root, sequences, split="valid"):
    rows = np.empty(len(sequences), dtype=object)
    rows[:] = [np.asarray(s, dtype=np.int64) for s in sequences]
    np.savez(root / (split + ".npz"), x=rows, y=np.zeros(len(rows)),
             sample_ids=np.array([split + str(i) for i in range(len(rows))]))


class CheckpointExporterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.dictionary = self.root / "codebook.npy"
        np.save(self.dictionary, np.array([[1., 0.], [0., 1.]], dtype=np.float32))

    def test_complete_selection_preference_shortfall_and_no_truncation(self):
        write_dataset(self.root, [[4, 1, 5], [4] + [1] * 198 + [5],
                                 [4] + [1] * 199 + [5], [4, 1]])
        write_dataset(self.root, [[4, 2, 5]], "test")
        a, m = prepare_inputs(self.root, self.dictionary, self.root / "inputs.npz", samples=5, fixture=True)
        self.assertEqual(a["encoder_tokens"].shape, (3, 200))
        self.assertEqual(a["valid_mask"].shape, (3, 199))
        self.assertEqual(m["selection"]["shortfall"], 2)
        self.assertTrue(all(s.startswith("valid") for s in a["sample_ids"][:2]))
        self.assertEqual(a["sample_ids"][-1], "test0")
        self.assertEqual(len(m["selection"]["rejected"]), 2)
        b, _ = prepare_inputs(self.root, self.dictionary, self.root / "inputs2.npz", samples=5, fixture=True)
        self.assertTrue(np.array_equal(a["sample_ids"], b["sample_ids"]))

    def test_no_eligible_and_duplicate_ids_fail(self):
        write_dataset(self.root, [[4, 1]])
        with self.assertRaisesRegex(ValueError, "No complete"):
            prepare_inputs(self.root, self.dictionary, self.root / "inputs.npz")
        np.savez(self.root / "valid.npz", x=np.array([[4, 1, 5]] * 2), sample_ids=["a", "a"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            prepare_inputs(self.root, self.dictionary, self.root / "inputs.npz")

    def test_cpu_native_export_and_missing_weights(self):
        write_dataset(self.root, [[4, 1, 2, 5]])
        inputs = self.root / "inputs.npz"
        prepare_inputs(self.root, self.dictionary, inputs, fixture=True)
        config = tiny_long_config()
        checkpoint = self.root / "model.pt"
        torch.save(build_model(config["model"]).state_dict(), checkpoint)
        _, m = export_predictions(inputs, self.dictionary, checkpoint, self.root / "pred.npz", config)
        a, _ = load_bundle(self.root / "pred.npz", predictions=True)
        self.assertEqual(a["logits"].shape, (1, 199, 6))
        self.assertFalse(m["compatibility"]["tf_checkpoint_compatibility"])
        state = torch.load(checkpoint, weights_only=True)
        state.pop(next(iter(state)))
        torch.save(state, checkpoint)
        with self.assertRaises(RuntimeError):
            load_export_model(checkpoint, config, torch.device("cpu"))
        with self.assertRaises(FileNotFoundError):
            load_export_model(self.root / "missing.pt", config, torch.device("cpu"))

    def test_dictionary_permutation_independently_rejected(self):
        write_dataset(self.root, [[4, 1, 5]])
        prepare_inputs(self.root, self.dictionary, self.root / "inputs.npz", fixture=True)
        np.save(self.dictionary, np.array([[0., 1.], [1., 0.]], dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "dictionary differs"):
            export_predictions(self.root / "inputs.npz", self.dictionary,
                               self.root / "missing.pt", self.root / "out.npz", tiny_long_config())

    def test_tensorflow_checkpoint_shards_and_strict_restoration(self):
        prefix = self.root / "ckpt-1"
        with self.assertRaises(ValueError):
            checkpoint_identity(prefix)
        Path(str(prefix) + ".index").write_bytes(b"index")
        Path(str(prefix) + ".data-00000-of-00002").write_bytes(b"weights")
        with self.assertRaises(ValueError):
            checkpoint_identity(prefix)
        Path(str(prefix) + ".data-00001-of-00002").write_bytes(b"weights2")
        self.assertEqual(len(checkpoint_identity(prefix)), 64)
        tf = Mock(unsafe=True)
        status = Mock(unsafe=True)
        tf.train.Checkpoint.return_value.restore.return_value = status
        status.assert_existing_objects_matched.side_effect = AssertionError("missing variable")
        with self.assertRaises(AssertionError):
            restore_reconstruction(Mock(variables=[Mock()]), prefix, tf)
        status.assert_existing_objects_matched.assert_called_once()

    def test_legacy_helpers_parse_as_python36_and_do_not_import_torch(self):
        for name in ("prediction_bundle", "checkpoint_inputs", "export_tensorflow_predictions"):
            source = (ROOT / "evals" / (name + ".py")).read_text()
            ast.parse(source, feature_version=(3, 6))
        result = subprocess.run([sys.executable, "-B", "-c",
            "import sys; import evals.export_tensorflow_predictions; assert 'torch' not in sys.modules"],
            cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow 2.1 integration unavailable locally")
    def test_tensorflow_runtime_available(self):
        import tensorflow as tf
        self.assertTrue(hasattr(tf.train.Checkpoint, "restore"))

    def test_original_release_archive_prefers_valid_and_never_truncates(self):
        source = self.root / "original.npz"
        valid = np.empty(1, dtype=object)
        valid[0] = np.array([[1., 0., 0.], [0., 1., 1.]], dtype=np.float32)
        np.savez(source, valid=valid, test=np.array([[4, 2, 5]]), train=np.array([[4, 1, 5]]))
        arrays, meta = prepare_inputs(source, self.dictionary, self.root / "inputs.npz", samples=2, fixture=True)
        self.assertIn(":valid:", arrays["sample_ids"][0])
        self.assertIn(":test:", arrays["sample_ids"][1])
        self.assertEqual(arrays["encoder_tokens"][0, :5].tolist(), [4, 1, 2, 3, 5])
        self.assertEqual(meta["selection"]["shortfall"], 0)

    def test_storage_padding_and_pickle_file_identity(self):
        import pickle
        from evals.checkpoint_inputs import load_dictionary
        write_dataset(self.root, [[4, 1, 5, 0, 0]])
        arrays, _ = prepare_inputs(self.root, self.dictionary, self.root / "inputs.npz", fixture=True)
        self.assertEqual(arrays["lengths"].tolist(), [3])
        centers = np.array([[1., 0.], [0., 1.]], dtype=np.float64)
        identities = []
        for protocol in (2, 4):
            path = self.root / ('dictionary%d.pkl' % protocol)
            path.write_bytes(pickle.dumps(centers, protocol=protocol))
            identities.append(load_dictionary(path)[2])
        self.assertEqual(identities[0]["sha256"], identities[1]["sha256"])
        self.assertNotEqual(identities[0]["original_file_sha256"], identities[1]["original_file_sha256"])
