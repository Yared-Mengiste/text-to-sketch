"""Optional released checkpoint pooling; native regressions are test evidence."""
import copy
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from builders import build_model
from dataloaders.masks import build_sequence_masks
from evals.checkpoint_inputs import prepare_inputs
from evals.export_checkpoint_predictions import export_predictions
from tests.test_checkpoint_exporters import tiny_long_config, write_dataset


class PoolingCompatibilityTest(unittest.TestCase):
    def test_padding_changes_compatibility_output_and_all_paths_share_pooling(self):
        torch.manual_seed(41)
        config = tiny_long_config()
        model = build_model(config["model"]).eval()
        self.assertFalse(model.config.tf_checkpoint_compatibility)
        tokens = torch.tensor([[4, 1, 2, 5, 0, 0]])
        batch = dict(tokens=tokens, targets=tokens, **build_sequence_masks([4], max_length=6))
        with torch.no_grad():
            native = model(batch)
        state_shapes = {k: v.shape for k, v in model.state_dict().items()}
        model.config = replace(model.config, tf_checkpoint_compatibility=True)
        with torch.no_grad():
            compat = model(batch)
            expected = model.pool(compat.encoded, valid_mask=None)
        self.assertFalse(torch.allclose(native.embedding, compat.embedding))
        self.assertFalse(torch.allclose(native.reconstruction.token_logits, compat.reconstruction.token_logits))
        torch.testing.assert_close(compat.embedding, expected)
        for cache in (False, True):
            output = model.generate(batch, max_length=6, use_cache=cache)
            torch.testing.assert_close(output.embedding, expected)
        self.assertEqual(state_shapes, {k: v.shape for k, v in model.state_dict().items()})

    def test_native_pooling_excludes_padding(self):
        model = build_model(tiny_long_config()["model"]).eval()
        encoded = torch.randn(1, 6, 8)
        mask = torch.tensor([[True, True, True, False, False, False]])
        original = model._pool_encoded(encoded, mask)
        encoded[:, 3:] = 1000
        torch.testing.assert_close(original, model._pool_encoded(encoded, mask))

    def test_export_records_opt_in_and_presets_keep_default(self):
        config = tiny_long_config()
        self.assertNotIn("tf_checkpoint_compatibility", config["model"]["architecture"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_dataset(root, [[4, 1, 5]])
            dictionary = root / "codebook.npy"
            np.save(dictionary, [[1., 0.], [0., 1.]])
            prepare_inputs(root, dictionary, root / "inputs.npz", fixture=True)
            checkpoint = root / "model.pt"
            torch.save(build_model(config["model"]).state_dict(), checkpoint)
            config["model"]["architecture"]["tf_checkpoint_compatibility"] = True
            _, meta = export_predictions(root / "inputs.npz", dictionary, checkpoint,
                                         root / "pred.npz", config)
            self.assertTrue(meta["compatibility"]["tf_checkpoint_compatibility"])
            self.assertTrue(meta["configuration"]["architecture"]["tf_checkpoint_compatibility"])
