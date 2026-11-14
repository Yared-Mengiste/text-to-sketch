"""Prepare complete short drawings for both real exporters (Python 3.6 compatible)."""
import argparse
import hashlib
import pickle
import sys
from pathlib import Path

import numpy as np

from evals.prediction_bundle import (dictionary_identity, file_hash, save_bundle,
                                    token_layout)


def load_dictionary(path):
    path = Path(path)
    if path.suffix == ".npy":
        centers = np.load(str(path), allow_pickle=False)
    else:
        # Released sklearn KMeans pickle; load only trusted dictionary files.
        try:
            import sklearn.cluster._kmeans as kmeans_module
            sys.modules.setdefault("sklearn.cluster.k_means_", kmeans_module)
        except ImportError:
            pass  # Legacy sklearn already provides the original module path.
        with path.open("rb") as stream:
            value = pickle.load(stream, encoding="latin1")
        centers = value.cluster_centers_ if hasattr(value, "cluster_centers_") else value
    centers = np.ascontiguousarray(centers, dtype="<f4")
    layout = token_layout(len(centers))
    return centers, layout, dictionary_identity(centers, layout, path)


def dataset_files(root, split):
    root = Path(root)
    if root.is_file():
        return [root]
    if split == "train":
        return sorted(root.glob("train*.npz"))
    return sorted(root.glob(split + "*.npz"))


def iter_drawings(files, centers, layout, split=None):
    """Read token chunks or original-release stroke3 split arrays without truncation."""
    for path in files:
        with np.load(str(path), allow_pickle=True) as data:
            keys = ["x"] if "x" in data else [k for k in ("valid", "test", "train") if k in data and (split is None or k == split)]
            if not keys and split and any(k in data for k in ("valid", "test", "train")):
                continue
            if not keys:
                raise ValueError("No drawings found in {}".format(path))
            for key in keys:
                for index, raw in enumerate(data[key]):
                    sample_id = (str(data["sample_ids"][index]) if "sample_ids" in data
                                 else ("{}:{}".format(path.stem, index) if key == "x"
                                       else "{}:{}:{}".format(path.stem, key, index)))
                    raw = np.asarray(raw)
                    if raw.ndim == 1 and raw.dtype.kind in "iu":
                        tokens = raw.astype(np.int64)
                        # Strip storage padding only; never shorten drawing content.
                        nonpadding = np.flatnonzero(tokens != layout["pad_token_id"])
                        tokens = tokens[:int(nonpadding[-1]) + 1] if len(nonpadding) else tokens[:0]
                    elif raw.ndim == 2 and raw.shape[1] == 3:
                        # The released dictionary tokenizer emits motion then SEP on pen up.
                        if not np.isfinite(raw).all() or np.any((raw[:, 2] != 0) & (raw[:, 2] != 1)):
                            raise ValueError("Original stroke3 must contain finite complete rows with pen states 0/1")
                        # Match deterministic original dataloader preprocessing:
                        # clip offsets, then normalize bounds; never augment or truncate.
                        raw = np.clip(raw, -1000, 1000).astype(np.float32)
                        points = np.vstack((np.zeros((1, 2)), np.cumsum(raw[:, :2], axis=0)))
                        max_dim = max(float(np.ptp(points[:, 0])), float(np.ptp(points[:, 1])), 1.)
                        raw[:, :2] /= max_dim
                        tokens = [layout["sos_token_id"]]
                        for row in raw:
                            motion = int(np.argmin(np.sum((centers - row[:2]) ** 2, axis=1))) + 1
                            tokens.append(motion)
                            if row[2] > 0:
                                tokens.append(layout["sep_token_id"])
                        tokens.append(layout["eos_token_id"])
                        tokens = np.asarray(tokens, dtype=np.int64)
                    else:
                        raise ValueError("Expected tokens or original stroke3 in {}".format(path))
                    yield sample_id, tokens, path


def drawing_problem(tokens, layout):
    if len(tokens) < 2:
        return "fewer than SOS/EOS"
    if tokens[0] != layout["sos_token_id"] or tokens[-1] != layout["eos_token_id"]:
        return "missing SOS/EOS"
    if (np.any(tokens < 0) or np.any(tokens >= layout["vocab_size"])
            or np.any(tokens == layout["pad_token_id"])
            or np.any(tokens[1:] == layout["sos_token_id"])
            or np.any(tokens[:-1] == layout["eos_token_id"])):
        return "invalid content tokens"
    return None


def prepare_inputs(root, dictionary, output, samples=32, seed=42, fixture=False):
    if samples < 1:
        raise ValueError("samples must be positive")
    centers, layout, identity = load_dictionary(dictionary)
    selected, used_files, rejected = [], set(), []
    seen = set()
    for split in ("valid", "test", "train"):
        eligible = []
        files = dataset_files(root, split)
        for sample_id, tokens, path in iter_drawings(files, centers, layout, split=split):
            if sample_id in seen:
                raise ValueError("Duplicate sample ID: " + sample_id)
            seen.add(sample_id)
            problem = drawing_problem(tokens, layout)
            if problem or len(tokens) > 200:
                rejected.append(dict(sample_id=sample_id, reason=problem or "over 200 tokens"))
                continue
            eligible.append((sample_id, tokens, path))
        eligible.sort(key=lambda row: hashlib.sha256(
            (str(seed) + ":" + row[0]).encode("utf-8")).hexdigest())
        chosen = eligible[:samples - len(selected)]
        selected.extend(chosen)
        used_files.update(path for _, _, path in chosen)
        if len(selected) == samples:
            break
        if Path(root).is_file():
            with np.load(str(root), allow_pickle=True) as data:
                if "x" in data:
                    break
    if not selected:
        raise ValueError("No complete drawings of at most 200 tokens qualify; use --inputs-from original-release data")
    tokens = np.zeros((len(selected), 200), dtype=np.int64)
    lengths = np.asarray([len(row[1]) for row in selected], dtype=np.int64)
    for index, row in enumerate(selected):
        tokens[index, :lengths[index]] = row[1]
    arrays = dict(sample_ids=np.asarray([row[0] for row in selected]), encoder_tokens=tokens,
                  lengths=lengths, valid_mask=np.arange(199)[None, :] < lengths[:, None] - 1,
                  codebook_centers=centers)
    metadata = dict(schema_version=1, token_layout=layout, dictionary=identity, fixture=fixture,
                    dataset={"root": str(Path(root).resolve()),
                             "files": {str(p.resolve()): file_hash(p) for p in sorted(used_files)}},
                    selection={"seed": seed, "requested": samples, "selected": len(selected),
                               "shortfall": samples - len(selected), "rejected": rejected})
    save_bundle(output, arrays, metadata)
    print("Selected {} of {} requested complete drawings; shortfall {}".format(
        len(selected), samples, samples - len(selected)))
    return arrays, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default="data/processed/sketchformer-ready-data/tok-dict-4096")
    parser.add_argument("--inputs-from", help="Alternative original-release token/stroke3 chunks or split archive")
    parser.add_argument("--dictionary", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fixture", action="store_true", help="Mark synthetic test data")
    args = parser.parse_args()
    prepare_inputs(args.inputs_from or args.dataset_root, args.dictionary, args.output,
                   args.samples, args.seed, args.fixture)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
