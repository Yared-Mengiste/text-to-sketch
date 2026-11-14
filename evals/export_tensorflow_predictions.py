"""Original Transformer inference export, compatible with Python 3.6 / TF 2.1.

Run as `python -m evals.export_tensorflow_predictions` from this repository in
its bundled legacy environment. No imports of native PyTorch code are permitted.
"""
import argparse
import ast
import copy
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np

from evals.checkpoint_inputs import load_dictionary
from evals.prediction_bundle import (INFERENCE, file_hash, json_hash, load_bundle,
                                    save_bundle, source_revision)


def checkpoint_identity(prefix):
    prefix = Path(prefix)
    index = Path(str(prefix) + ".index")
    shards = sorted(prefix.parent.glob(prefix.name + ".data-*"))
    if not index.is_file() or not shards:
        raise ValueError("Missing or incomplete TensorFlow checkpoint: {}".format(prefix))
    # Shard indices must cover all shards declared by their filenames.
    totals, indices = set(), set()
    for shard in shards:
        number, total = shard.name.rsplit(".data-", 1)[1].split("-of-")
        totals.add(int(total))
        indices.add(int(number))
    if len(totals) != 1 or indices != set(range(next(iter(totals)))):
        raise ValueError("Incomplete TensorFlow data shards")
    return json_hash({p.name: file_hash(p) for p in [index] + shards})


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def original_inference_model(checkout, config, vocab_size, tf):
    """Use unmodified inference methods, bypassing BaseModel training/Slack setup.

    An isolated package loads the original layer files. Only inference methods
    of the original Transformer are compiled; its trainer/constructor is never
    imported or executed. Reconstruction attribute names match the checkpoint.
    """
    checkout = Path(checkout)
    namespace = "_released_sketchformer_export"
    for suffix, path in (("", checkout), (".builders", checkout / "builders"),
                         (".builders.layers", checkout / "builders/layers")):
        module = types.ModuleType(namespace + suffix)
        module.__path__ = [str(path)]
        sys.modules[namespace + suffix] = module
    utils = _load_module(namespace + ".builders.utils", checkout / "builders/utils.py")
    layers = _load_module(namespace + ".builders.layers.transformer",
                          checkout / "builders/layers/transformer.py")
    source = checkout / "models/sketchformer.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    original = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Transformer")
    methods = {"call", "encode", "decode", "classify_from_embedding"}
    selected = [n for n in original.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    if set(n.name for n in selected) != methods:
        raise ValueError("Original checkout lacks required Transformer inference methods")
    original.body = selected
    original.bases = [ast.parse("tf.keras.Model", mode="eval").body]
    tree.body = [original]
    ast.fix_missing_locations(tree)
    scope = {"tf": tf, "np": np}
    exec(compile(tree, str(source), "exec"), scope)
    model = scope["Transformer"]()
    required = ("num_layers", "d_model", "num_heads", "dff", "dropout_rate", "lowerdim",
                "attn_version", "do_reconstruction", "do_classification", "blind_decoder_mask",
                "class_buffer_layers", "class_dropout", "max_seq_len", "use_continuous_data")
    if config.get("do_classification"):
        required += ("n_classes",)
    if any(k not in config for k in required):
        raise ValueError("Checkpoint configuration missing required fields")
    if (config["max_seq_len"] != 200 or config["use_continuous_data"] or
            not config["do_reconstruction"] or not config["blind_decoder_mask"] or
            config["attn_version"] != 1 or not config["lowerdim"]):
        raise ValueError("Expected released token dictionary reconstruction configuration at width 200")
    model.hps = config
    model.encoder = layers.Encoder(config["num_layers"], config["d_model"], config["num_heads"],
                                   config["dff"], vocab_size, rate=config["dropout_rate"],
                                   use_continuous_input=False)
    model.decoder = layers.Decoder(config["num_layers"], config["d_model"], config["num_heads"],
                                   config["dff"], vocab_size, rate=config["dropout_rate"],
                                   use_continuous_input=False)
    model.bottleneck_layer = layers.SelfAttnV1(config["lowerdim"])
    model.expand_layer = layers.DenseExpander(200)
    model.output_layer = tf.keras.layers.Dense(vocab_size)
    if config["do_classification"]:
        # Build this branch too, so all existing model variables are accounted for.
        model.classify_layer = tf.keras.layers.Dense(config["n_classes"], activation="softmax")
        model.class_buffer = [tf.keras.layers.Dense(config["lowerdim"], activation="relu")
                              for _ in range(config["class_buffer_layers"])]
        model.class_dropout = [tf.keras.layers.Dropout(config["class_dropout"])
                               for _ in range(config["class_buffer_layers"])]
    return model, utils


def inference(model, utils, tokens, tf):
    tokens = tf.convert_to_tensor(tokens, dtype=tf.int64)
    encoder_mask = utils.create_padding_mask(tokens)
    decoder = tokens[:, :-1]
    target_mask = utils.create_padding_mask(tokens)
    look_ahead = tf.maximum(utils.create_padding_mask(decoder),
                            utils.create_look_ahead_mask(199))
    return model(tokens, decoder, training=False, enc_padding_mask=encoder_mask,
                 look_ahead_mask=look_ahead, dec_padding_mask=target_mask)["recon"]


def restore_reconstruction(model, checkpoint, tf):
    if not model.variables:
        raise ValueError("Build reconstruction variables before restoration")
    status = tf.train.Checkpoint(transformer=model).restore(str(checkpoint))
    # Allows extra optimizer state but rejects every missing existing model variable.
    status.assert_existing_objects_matched()
    status.expect_partial()
    for variable in model.variables:
        if not np.isfinite(variable.numpy()).all():
            raise ValueError("Checkpoint contains nonfinite weights")
    return status


def export_predictions(inputs, dictionary, checkpoint, configuration, checkout, output, batch_size=8,
                       data_configuration=None):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    arrays, metadata = load_bundle(inputs)
    _, layout, identity = load_dictionary(dictionary)
    if identity["sha256"] != metadata["dictionary"]["sha256"]:
        raise ValueError("TensorFlow dictionary differs from input bundle")
    checkpoint_hash = checkpoint_identity(checkpoint)
    with Path(configuration).open(encoding="utf-8") as stream:
        config = json.load(stream)
    if data_configuration:
        with Path(data_configuration).open(encoding="utf-8") as stream:
            data_config = json.load(stream)
        overlap = set(config) & set(data_config)
        if any(config[k] != data_config[k] for k in overlap):
            raise ValueError("Model and dataset checkpoint configurations conflict")
        config.update(data_config)
    # TF is deliberately imported only after read-only input/checkpoint validation.
    import tensorflow as tf
    model, utils = original_inference_model(checkout, config, layout["vocab_size"], tf)
    inference(model, utils, arrays["encoder_tokens"][:1], tf)
    restore_reconstruction(model, checkpoint, tf)
    results = []
    for start in range(0, len(arrays["sample_ids"]), batch_size):
        results.append(inference(model, utils, arrays["encoder_tokens"][start:start + batch_size], tf).numpy())
    arrays["logits"] = np.concatenate(results).astype(np.float32)
    arrays["predictions"] = arrays["logits"].argmax(-1)
    metadata = copy.deepcopy(metadata)
    metadata.update(framework="tensorflow", checkpoint_sha256=checkpoint_hash,
                    configuration=config, configuration_sha256=json_hash(config),
                    compatibility={"tf_checkpoint_compatibility": True}, inference=INFERENCE,
                    source_revision=source_revision(checkout), original_checkout_revision=source_revision(checkout),
                    inputs_sha256=file_hash(inputs))
    metadata["dictionary"] = identity
    save_bundle(output, arrays, metadata, predictions=True)
    return arrays, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--dictionary", required=True)
    parser.add_argument("--checkpoint", required=True, help="Original TensorFlow checkpoint prefix")
    parser.add_argument("--configuration", required=True, help="Original checkpoint config.json")
    parser.add_argument("--data-configuration", help="Original dataset inference JSON: max_seq_len, use_continuous_data, n_classes")
    parser.add_argument("--original-checkout", default="sketchformer")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    export_predictions(args.inputs, args.dictionary, args.checkpoint, args.configuration,
                       args.original_checkout, args.output, args.batch_size, args.data_configuration)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
