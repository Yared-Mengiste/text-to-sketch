"""Strict float32 PyTorch checkpoint export on a saved 200-token input bundle."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch

from builders import build_model
from dataloaders.masks import build_sequence_masks
from evals.checkpoint_inputs import load_dictionary
from evals.prediction_bundle import (INFERENCE, file_hash, json_hash, load_bundle,
                                    save_bundle, source_revision)
from scripts.sketchformer.config import compose_training_config, resolve_device
from scripts.sketchformer.train import _load_state_dict_file

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = "weights/pretrained/sketchformer_tok_dict_4096_init.safetensors"


def load_export_model(checkpoint, config, device):
    model = build_model(config["model"])
    model.load_state_dict(_load_state_dict_file(Path(checkpoint)), strict=True)
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("Checkpoint contains nonfinite weights")
    return model.to(device=device, dtype=torch.float32).eval()


def export_predictions(inputs, dictionary, checkpoint, output, config, device="cpu", batch_size=8,
                       original_checkout="sketchformer"):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    arrays, metadata = load_bundle(inputs)
    centers, layout, identity = load_dictionary(dictionary)
    if identity["sha256"] != metadata["dictionary"]["sha256"]:
        raise ValueError("Exporter dictionary differs from input bundle")
    if config["model"]["input"]["token_dictionary"] != layout:
        # Config dictionary can also contain filesystem paths.
        actual = config["model"]["input"]["token_dictionary"]
        if any(actual.get(k) != v for k, v in layout.items()):
            raise ValueError("Model token layout differs from exporter dictionary")
    if (config["model"]["input"]["max_seq_len"] != 4096 or
            config["model"]["architecture"].get("latent_expander_base_length") != 200):
        raise ValueError("Export requires the anime_tok_dict_long 4096-init model with base length 200")
    original_revision = (source_revision(original_checkout) if Path(original_checkout).exists()
                         else "fixture-unavailable" if metadata["fixture"] else None)
    if original_revision is None:
        raise ValueError("Original checkout required to record released source revision")
    if (not config["model"]["decoder"].get("autoregressive") or
            not config["model"]["decoder"].get("blind_decoder_mask") or
            config["model"]["architecture"].get("pooling_mode") != "tf_self_attn_v1" or
            config["model"]["architecture"].get("latent_expander_mode") != "tf_dense"):
        raise ValueError("Export configuration differs from recorded released inference conventions")
    device = resolve_device(device)
    # Disable reduced-precision float32 matmul even in an inherited CUDA session.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model = load_export_model(checkpoint, config, device)
    logits = []
    with torch.no_grad():
        for start in range(0, len(arrays["sample_ids"]), batch_size):
            tokens = torch.as_tensor(arrays["encoder_tokens"][start:start + batch_size],
                                     dtype=torch.long, device=device)
            lengths = arrays["lengths"][start:start + batch_size].tolist()
            batch = dict(tokens=tokens, targets=tokens,
                         **build_sequence_masks(lengths, max_length=200, device=device))
            result = model(batch).reconstruction
            if result is None or result.token_logits is None:
                raise ValueError("Checkpoint model returned no token predictions")
            logits.append(result.token_logits.detach().float().cpu().numpy())
    arrays["logits"] = np.concatenate(logits)
    arrays["predictions"] = arrays["logits"].argmax(-1)
    metadata = copy.deepcopy(metadata)
    metadata.update(framework="pytorch", checkpoint_sha256=file_hash(checkpoint),
                    configuration=config["model"], configuration_sha256=json_hash(config["model"]),
                    compatibility={"tf_checkpoint_compatibility": model.config.tf_checkpoint_compatibility}, inference=INFERENCE,
                    source_revision=source_revision(ROOT), original_checkout_revision=original_revision,
                    inputs_sha256=file_hash(inputs))
    metadata["dictionary"] = identity
    save_bundle(output, arrays, metadata, predictions=True)
    return arrays, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--dictionary", required=True)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--original-checkout", default="sketchformer")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--tf-checkpoint-compatibility", action="store_true",
                        help="Pool over padding as the original released checkpoint does")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    config = compose_training_config(args.config, experiment="anime_tok_dict_long")
    config["model"]["architecture"]["tf_checkpoint_compatibility"] = args.tf_checkpoint_compatibility
    export_predictions(args.inputs, args.dictionary, args.checkpoint, args.output,
                       config, args.device, args.batch_size, args.original_checkout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
