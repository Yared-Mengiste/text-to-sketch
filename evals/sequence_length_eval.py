"""Evaluate released converted weights by length, gated by real conversion evidence."""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dataloaders.masks import build_sequence_masks
from evals.benchmark_common import ACCURACY_DEFINITION, LENGTH_DEFINITION, sample_rank
from evals.benchmark_eval import run_free_running
from evals.checkpoint_inputs import dataset_files, drawing_problem, iter_drawings, load_dictionary
from evals.conversion_fidelity import evaluate_logits_files
from evals.export_checkpoint_predictions import DEFAULT_CHECKPOINT, load_export_model
from evals.prediction_bundle import file_hash, json_hash, load_bundle, source_revision
from metrics.sketchformer.visualisation import save_reconstruction_pair
from scripts.sketchformer.config import compose_training_config, resolve_device
from scripts.sketchformer.train import _resolve_precision_runtime

ROOT = Path(__file__).resolve().parents[1]
LENGTH_RANGES = ((1, 200), (201, 512), (513, 1024), (1025, 2048), (2049, 4096))


def length_range(length: int) -> str | None:
    for low, high in LENGTH_RANGES:
        if low <= length <= high:
            return f"{low}_{high}"
    return None


def _real_parity_gate(report_path, inputs_path, checkpoint, dictionary_identity):
    if report_path is None or inputs_path is None:
        raise ValueError("Real parity report and its saved short-input bundle are required")
    report_path, inputs_path = Path(report_path), Path(inputs_path)
    report = json.loads(report_path.read_text())
    if (report.get("status") != "PASS" or report.get("identity_verified") is not True
            or report.get("fixture") is not False or report.get("evidence_kind") != "conversion_parity"):
        raise ValueError("Gate requires passing verified nonfixture TensorFlow-reference/PyTorch-candidate parity")
    candidate, reference = report.get("candidate_identity", {}), report.get("reference_identity", {})
    if candidate.get("framework") != "pytorch" or reference.get("framework") != "tensorflow":
        raise ValueError("Gate requires TensorFlow reference and PyTorch candidate")
    if candidate.get("checkpoint_sha256") != file_hash(checkpoint):
        raise ValueError("Evaluated checkpoint differs from parity candidate")
    if any(m.get("dictionary", {}).get("sha256") != dictionary_identity["sha256"]
           for m in (candidate, reference)):
        raise ValueError("Evaluated dictionary differs from parity dictionary")
    if report.get("inputs_sha256") != file_hash(inputs_path):
        raise ValueError("Saved short-input bundle hash differs from parity evidence")
    inputs, metadata = load_bundle(inputs_path)
    if metadata["fixture"] is not False:
        raise ValueError("Fixture input bundles cannot establish conversion parity")
    if metadata["dictionary"]["sha256"] != dictionary_identity["sha256"]:
        raise ValueError("Saved short-input dictionary differs from evaluated dictionary")
    # Recheck actual prediction artifacts: a report alone cannot certify identities.
    paths = []
    for kind in ("candidate", "reference"):
        path = Path(report[kind + "_file"])
        if not path.is_absolute() and not path.exists():
            path = report_path.parent / path
        if file_hash(path) != report.get(kind + "_sha256"):
            raise ValueError("Parity prediction artifact hash mismatch: " + kind)
        arrays, exported = load_bundle(path, predictions=True)
        for key in ("sample_ids", "encoder_tokens", "lengths", "valid_mask", "codebook_centers"):
            if not np.array_equal(inputs[key], arrays[key]):
                raise ValueError("Prediction inputs differ from saved short-input bundle: " + key)
        if exported["inputs_sha256"] != file_hash(inputs_path):
            raise ValueError("Exported short-input hash differs from saved bundle")
        if exported != report[kind + "_identity"]:
            raise ValueError("Parity report identity differs from prediction artifact")
        paths.append(path)
    thresholds = report.get("thresholds", {})
    cosine = thresholds.get("min_cosine", 0)
    agreement = thresholds.get("min_argmax_agreement", 0)
    if not (0.999 <= cosine <= 1 and 0.99 <= agreement <= 1):
        raise ValueError("Parity thresholds must be at least cosine 0.999 and agreement 0.99")
    checked = evaluate_logits_files(paths[0], paths[1], min_cosine=cosine, min_agreement=agreement)
    if checked["status"] != "PASS":
        raise ValueError("Saved real checkpoint comparison failed parity")
    return dict(status="verified", report=str(report_path.resolve()), report_sha256=file_hash(report_path),
                inputs=str(inputs_path.resolve()), inputs_sha256=file_hash(inputs_path),
                candidate_compatibility=candidate["compatibility"],
                note="Conversion under the exported compatibility mode; length behavior requires separate evaluation")


def validate_parity_gate(report_path, inputs_path, checkpoint, identity, *, diagnostic=False):
    try:
        result = _real_parity_gate(report_path, inputs_path, checkpoint, identity)
    except (ValueError, KeyError, FileNotFoundError, TypeError) as exc:
        if not diagnostic:
            raise ValueError("Conversion parity gate rejected evidence: " + str(exc)) from exc
        return dict(status="diagnostic", reason=str(exc), extension_evidence=False)
    if diagnostic:
        result.update(status="diagnostic", extension_evidence=False)
    return result


def range_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return dict(status="unavailable", count=0, completion=None, generation_limit_hit_rate=None,
                    token_accuracy=None, geometry_f1_2px_mean=None, geometry_f1_2px_median=None)
    return dict(status="available", count=len(records),
                completion=float(np.mean([r["eos_rate"] for r in records])),
                generation_limit_hit_rate=float(np.mean([r["max_length_hit"] for r in records])),
                token_accuracy=float(np.mean([r["token_accuracy"] for r in records])),
                geometry_f1_2px_mean=float(np.mean([r["geometry_f1_2px"] for r in records])),
                geometry_f1_2px_median=float(np.median([r["geometry_f1_2px"] for r in records])))


def detect_drop(ranges, completion_ratio=0.9, geometry_drop_fraction=0.2):
    if not 0 <= completion_ratio <= 1 or not 0 <= geometry_drop_fraction <= 1:
        raise ValueError("Drop thresholds must lie between zero and one")
    baseline = ranges["1_200"]
    comparisons = {}
    first = None
    for low, high in LENGTH_RANGES[1:]:
        name = f"{low}_{high}"
        current = ranges[name]
        result = {"completion_drop": None, "geometry_drop": None, "status": "unavailable"}
        if current["count"] and baseline["count"]:
            for key, flag, ratio in (("completion", "completion_drop", completion_ratio),
                ("geometry_f1_2px_median", "geometry_drop", 1 - geometry_drop_fraction)):
                base, value = baseline[key], current[key]
                if base is not None and base > 0 and value is not None:
                    result[flag] = bool(value < ratio * base)
            flags = [result[k] for k in ("completion_drop", "geometry_drop")]
            if any(flag is True for flag in flags):
                result["status"] = "drop"
                if first is None:
                    first = name
            elif all(flag is False for flag in flags):
                result["status"] = "pass"
        comparisons[name] = result
    return dict(first_drop_range=first, comparisons=comparisons,
                thresholds={"completion_ratio": completion_ratio,
                            "geometry_drop_fraction": geometry_drop_fraction})


def range_batches(drawings, width, batch_size):
    """Pad whole drawings to the fixed range upper bound; never alter content."""
    for start in range(0, len(drawings), batch_size):
        selected = drawings[start:start + batch_size]
        lengths = [len(tokens) for _, tokens, _ in selected]
        if any(length > width for length in lengths):
            raise ValueError("Drawing exceeds padded input width")
        tokens = torch.zeros((len(selected), width), dtype=torch.long)
        for row, (_, values, _) in enumerate(selected):
            tokens[row, :len(values)] = torch.as_tensor(values, dtype=torch.long)
        yield dict(tokens=tokens, targets=tokens.clone(), lengths=torch.tensor(lengths),
                   sample_ids=[key for key, _, _ in selected],
                   source_files=[str(path) for _, _, path in selected],
                   **build_sequence_masks(lengths, max_length=width))


class RangeLoader:
    def __init__(self, drawings, width, batch_size):
        self.drawings, self.width, self.batch_size = drawings, width, batch_size

    def __len__(self):
        return (len(self.drawings) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        return range_batches(self.drawings, self.width, self.batch_size)


def evaluate_lengths(dataset_root, dictionary, checkpoint, config, output_dir, *,
                     split="valid", device="cpu", batch_size=2, seed=42, images_per_range=4,
                     parity_report=None, parity_inputs=None, diagnostic=False,
                     completion_ratio=0.9, geometry_drop_fraction=0.2):
    if batch_size < 1 or images_per_range < 0:
        raise ValueError("Positive batch size and nonnegative image count required")
    # Validate thresholds even when all ranges are empty.
    if not 0 <= completion_ratio <= 1 or not 0 <= geometry_drop_fraction <= 1:
        raise ValueError("Drop thresholds must lie between zero and one")
    config = copy.deepcopy(config)
    config["model"]["architecture"]["tf_checkpoint_compatibility"] = False
    if config["model"]["input"]["max_seq_len"] != 4096:
        raise ValueError("Length evaluation requires the 4096 model capacity")
    centers, layout, identity = load_dictionary(dictionary)
    if any(config["model"]["input"]["token_dictionary"].get(k) != v for k, v in layout.items()):
        raise ValueError("Evaluated dictionary token layout differs from model")
    gate = validate_parity_gate(parity_report, parity_inputs, checkpoint, identity, diagnostic=diagnostic)
    files = dataset_files(dataset_root, split)
    if not files:
        raise ValueError("No files found in selected evaluation split")
    groups = {f"{low}_{high}": [] for low, high in LENGTH_RANGES}
    excluded, seen = [], set()
    for sample_id, tokens, path in iter_drawings(files, centers, layout, split=split):
        if sample_id in seen:
            raise ValueError("Duplicate evaluation sample ID: " + sample_id)
        seen.add(sample_id)
        problem = drawing_problem(tokens, layout)
        name = length_range(len(tokens))
        if problem or name is None:
            excluded.append(dict(sample_id=sample_id, length=len(tokens),
                                 reason=problem or "over model capacity 4096"))
        else:
            groups[name].append((sample_id, tokens, path))
    device = resolve_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = load_export_model(checkpoint, config, device)
    precision = _resolve_precision_runtime({"trainer": {"runtime": {"precision": "32-true"}}}, device)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries, records, reviews = {}, [], []
    for low, high in LENGTH_RANGES:
        name = f"{low}_{high}"
        drawings = groups[name]
        summaries[name] = {**range_summary([]), "generation_max_length": high,
                           "padded_input_width": high}
        if not drawings:
            continue
        drawings.sort(key=lambda row: row[0])
        image_ids = sorted((row[0] for row in drawings), key=lambda key: sample_rank(key, seed))[:images_per_range]
        # Reuse existing free-running scoring and rendering, without changing its buckets.
        batches = RangeLoader(drawings, high, batch_size)
        result, examples = run_free_running(model, batches, device, precision, centers,
            eos_token_id=layout["eos_token_id"], max_generation_length=high,
            num_plots=images_per_range, save_predictions=True,
            sos_token_id=layout["sos_token_id"], pad_token_id=layout["pad_token_id"],
            sep_token_id=layout["sep_token_id"], seed=seed, comparison_ids=image_ids)
        rows = result["per_sample_records"]
        for row in rows:
            row.update(length_range=name, padded_input_width=high, generation_max_length=high)
        summaries[name].update(range_summary(rows))
        records.extend(rows)
        for example in examples:
            filename = f"images/{name}/{sample_rank(str(example.sample_id), seed)[:16]}.png"
            save_reconstruction_pair(example, output_dir / filename,
                                     title=f"{example.sample_id} | range {name}")
            reviews.append(dict(sample_id=str(example.sample_id), length_range=name, image=filename,
                                image_link='=HYPERLINK("{}","target / generated")'.format(filename),
                                completion_judgment="pending", detail_judgment="pending", notes=""))
    review_path = output_dir / "visual_review.csv"
    with review_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "length_range", "image", "image_link",
            "completion_judgment", "detail_judgment", "notes"])
        writer.writeheader()
        writer.writerows(reviews)
    generation = dict(mode="greedy", use_cache=True, seed=seed, batch_size=batch_size,
                      suppress_tokens=[layout["pad_token_id"], layout["sos_token_id"]],
                      suppress_repeated_sep=True, dtype="float32", training=False,
                      lengths="range upper bound including SOS/EOS", images_per_range=images_per_range)
    report = dict(schema_version=1, evidence_kind="diagnostic" if diagnostic else "length_evaluation",
                  parity_gate=gate, ranges=summaries,
                  drop_detection=detect_drop(summaries, completion_ratio, geometry_drop_fraction),
                  excluded_count=len(excluded), over_capacity_count=sum(r["length"] > 4096 for r in excluded),
                  excluded_drawings=excluded, evaluated_count=len(records), per_sample_records=records,
                  provenance={"checkpoint": str(Path(checkpoint).resolve()),
                              "checkpoint_sha256": file_hash(checkpoint), "dictionary": identity,
                              "dataset": {"root": str(Path(dataset_root).resolve()), "split": split,
                                          "files": {str(p.resolve()): file_hash(p) for p in files}},
                              "configuration": config["model"],
                              "configuration_sha256": json_hash(config["model"]),
                              "generation": generation, "generation_sha256": json_hash(generation),
                              "source_revision": source_revision(ROOT)},
                  length_definition=LENGTH_DEFINITION, accuracy_definition=ACCURACY_DEFINITION,
                  geometry_definition="F1 at 2px on 256px canvas; target bounds normalize both drawings",
                  visual_review="visual_review.csv", final_extension_decision="pending")
    (output_dir / "sequence_length_report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--dictionary", required=True)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", choices=["valid", "test", "train"], default="valid")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--images-per-range", type=int, default=4)
    parser.add_argument("--parity-report")
    parser.add_argument("--parity-inputs")
    parser.add_argument("--diagnostic", action="store_true", help="Allow non-conversion test evidence; no extension readiness claim")
    parser.add_argument("--completion-ratio", type=float, default=0.9)
    parser.add_argument("--geometry-drop-fraction", type=float, default=0.2)
    args = parser.parse_args()
    config = compose_training_config(args.config, experiment="anime_tok_dict_long")
    report = evaluate_lengths(args.dataset_root, args.dictionary, args.checkpoint, config, args.output_dir,
        split=args.split, device=args.device, batch_size=args.batch_size, seed=args.seed,
        images_per_range=args.images_per_range, parity_report=args.parity_report,
        parity_inputs=args.parity_inputs, diagnostic=args.diagnostic,
        completion_ratio=args.completion_ratio, geometry_drop_fraction=args.geometry_drop_fraction)
    print(json.dumps({"evaluated_count": report["evaluated_count"], "ranges": report["ranges"],
                      "first_drop_range": report["drop_detection"]["first_drop_range"],
                      "final_extension_decision": "pending"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
