"""Versioned prediction identities shared with the Python 3.6 / TF 2.1 exporter.

Only NumPy and the standard library may be imported here. NPZ exports contain
JSON metadata and plain arrays (never pickled objects).
"""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1
INFERENCE = {
    "dtype": "float32",
    "training": False,
    "teacher_forcing": "encoder_tokens[:, :-1] -> encoder_tokens[:, 1:]",
    "encoder_padding": "right; attention keys masked",
    "decoder_attention": "causal; padding keys masked",
    "decoder_memory": "released dense expansion; blind cross attention",
}


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode("utf-8")).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_revision(checkout):
    return subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"]
                                   ).decode("ascii").strip()


def token_layout(size):
    return dict(codebook_size=int(size), motion_token_offset=1, pad_token_id=0,
                sep_token_id=int(size) + 1, sos_token_id=int(size) + 2,
                eos_token_id=int(size) + 3, vocab_size=int(size) + 4)


def dictionary_identity(centers, layout, original_file=None):
    centers = np.ascontiguousarray(centers, dtype="<f4")
    if centers.ndim != 2 or centers.shape[1] != 2 or not len(centers):
        raise ValueError("Dictionary centers must have nonempty shape (K, 2)")
    if not np.isfinite(centers).all():
        raise ValueError("Dictionary centers must be finite")
    if layout != token_layout(len(centers)):
        raise ValueError("Dictionary must use released special-token layout")
    header = dict(shape=list(centers.shape), token_layout=layout, dtype="little-endian float32")
    digest = hashlib.sha256(json.dumps(header, sort_keys=True).encode("utf-8"))
    digest.update(centers.tobytes(order="C"))
    return dict(sha256=digest.hexdigest(), shape=list(centers.shape),
                original_file_sha256=file_hash(original_file) if original_file else None)


def validate_inputs(arrays, metadata):
    required = {"sample_ids", "encoder_tokens", "lengths", "valid_mask", "codebook_centers"}
    if not required.issubset(arrays):
        raise ValueError("Missing input arrays: {}".format(sorted(required - set(arrays))))
    for key in ("schema_version", "dictionary", "token_layout", "fixture", "dataset"):
        if key not in metadata:
            raise ValueError("Missing metadata: " + key)
    if metadata["schema_version"] != SCHEMA_VERSION or type(metadata["fixture"]) is not bool:
        raise ValueError("Invalid schema version or fixture flag")
    ids, tokens, lengths, mask = [arrays[k] for k in
                                 ("sample_ids", "encoder_tokens", "lengths", "valid_mask")]
    if ids.ndim != 1 or ids.dtype.kind not in "US" or not len(ids):
        raise ValueError("Nonempty ordered string sample IDs required")
    if any(not str(s) for s in ids) or len(set(ids.tolist())) != len(ids):
        raise ValueError("Empty or duplicate sample IDs")
    if tokens.shape != (len(ids), 200) or tokens.dtype.kind not in "iu":
        raise ValueError("encoder_tokens must be integer (samples, 200)")
    if lengths.shape != (len(ids),) or lengths.dtype.kind not in "iu":
        raise ValueError("lengths must be integer (samples,)")
    if np.any(lengths < 2) or np.any(lengths > 200):
        raise ValueError("Drawings must be complete and between 2 and 200 tokens")
    layout = metadata["token_layout"]
    expected = dictionary_identity(arrays["codebook_centers"], layout)
    identity = metadata["dictionary"]
    if any(identity.get(k) != expected[k] for k in ("sha256", "shape")):
        raise ValueError("Dictionary identity does not match ordered centers")
    if "original_file_sha256" not in identity:
        raise ValueError("Missing original dictionary file hash metadata")
    if np.any(tokens < 0) or np.any(tokens >= layout["vocab_size"]):
        raise ValueError("Input token outside dictionary vocabulary")
    expected_mask = np.arange(199)[None, :] < (lengths[:, None] - 1)
    if mask.dtype != np.bool_ or mask.shape != expected_mask.shape or not np.array_equal(mask, expected_mask):
        raise ValueError("Mask must score every next token after SOS, including EOS")
    for row, length in zip(tokens, lengths):
        content = row[:length]
        if (content[0] != layout["sos_token_id"] or content[-1] != layout["eos_token_id"]
                or np.any(content == layout["pad_token_id"])
                or np.any(content[1:] == layout["sos_token_id"])
                or np.any(content[:-1] == layout["eos_token_id"])
                or np.any(row[length:] != layout["pad_token_id"])):
            raise ValueError("Invalid SOS/EOS or right padding; drawings cannot be truncated")


def validate_predictions(arrays, metadata):
    validate_inputs(arrays, metadata)
    for key in ("framework", "checkpoint_sha256", "configuration_sha256", "configuration",
                "compatibility", "inference", "source_revision", "inputs_sha256"):
        if key not in metadata:
            raise ValueError("Missing prediction metadata: " + key)
    if metadata["framework"] not in ("tensorflow", "pytorch"):
        raise ValueError("Unsupported prediction framework")
    for key in ("checkpoint_sha256", "configuration_sha256", "inputs_sha256"):
        value = metadata[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("Invalid hash: " + key)
    if json_hash(metadata["configuration"]) != metadata["configuration_sha256"]:
        raise ValueError("Configuration hash mismatch")
    if not metadata["source_revision"] or metadata["inference"] != INFERENCE:
        raise ValueError("Missing source revision or unsupported inference conventions")
    if (set(metadata["compatibility"]) != {"tf_checkpoint_compatibility"}
            or type(metadata["compatibility"]["tf_checkpoint_compatibility"]) is not bool):
        raise ValueError("Missing compatibility settings")
    compatibility = metadata["compatibility"]["tf_checkpoint_compatibility"]
    if metadata["framework"] == "tensorflow" and not compatibility:
        raise ValueError("Original TensorFlow checkpoint uses padding-inclusive pooling")
    if metadata["framework"] == "pytorch":
        configured = metadata["configuration"].get("architecture", {}).get("tf_checkpoint_compatibility", False)
        if compatibility != configured:
            raise ValueError("Exported compatibility flag differs from model configuration")
    if "logits" not in arrays or "predictions" not in arrays:
        raise ValueError("Missing logits or argmax predictions")
    logits = arrays["logits"]
    if logits.shape != (len(arrays["sample_ids"]), 199, metadata["token_layout"]["vocab_size"]):
        raise ValueError("Prediction logits must have shape (samples, 199, vocab_size)")
    if logits.dtype != np.float32 or not np.isfinite(logits[arrays["valid_mask"]]).all():
        raise ValueError("Scored logits must be finite float32")
    predictions = arrays["predictions"]
    if predictions.dtype.kind not in "iu" or predictions.shape != logits.shape[:-1]:
        raise ValueError("Invalid argmax predictions")
    if not np.array_equal(predictions[arrays["valid_mask"]], logits.argmax(-1)[arrays["valid_mask"]]):
        raise ValueError("Stored predictions do not match logits")


def save_bundle(path, arrays, metadata, predictions=False):
    (validate_predictions if predictions else validate_inputs)(arrays, metadata)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez_compressed(stream, metadata=np.asarray(json.dumps(metadata, sort_keys=True,
                                                                 allow_nan=False)), **arrays)


def load_bundle(path, predictions=False):
    with np.load(str(path), allow_pickle=False) as data:
        if "metadata" not in data:
            raise ValueError("Missing versioned bundle metadata")
        metadata = json.loads(str(data["metadata"].item()))
        arrays = {key: data[key] for key in data.files if key != "metadata"}
    (validate_predictions if predictions else validate_inputs)(arrays, metadata)
    return arrays, metadata
