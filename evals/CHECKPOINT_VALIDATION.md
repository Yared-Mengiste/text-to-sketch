# Real checkpoint validation and length evaluation

This implements the hand-off for [issue #10](https://github.com/naolselemon/text-to-sketch/issues/10).
Local validation uses CPU tests and temporary fixtures. **No real checkpoint parity
or full-data length results are included.** The maintainer runs the commands below
with the released TensorFlow weights, the corresponding converted 4096-init weights,
the original dictionary, and the evaluation data.

## Prepare the shared inputs

Run native commands from the repository root with the project environment. The
original checkout must be available at `sketchformer/`; use the checkout revision
that supplied the checkpoint implementation. The referenced release source is
`685379abb7cad067685e33fefc64b4d3493bf0fe`. Both exporters record revisions and
checkpoint/configuration hashes. The PyTorch exporter records the original checkout
revision separately from the native repository revision.

```bash
.venv/bin/python -B -m evals.checkpoint_inputs \
  --dataset-root data/processed/sketchformer-ready-data/tok-dict-4096 \
  --dictionary sketchformer/prep_data/sketch_token/token_dict.pkl \
  --samples 32 --seed 42 \
  --output data/validation/short_inputs.npz
```

Selection prefers complete `valid` drawings, then `test`, then `train`. Shortfalls
are reported. Drawings include SOS/EOS and must fit 200 tokens; none are truncated.
If no short anime drawings qualify, supply original-release data explicitly:

```bash
.venv/bin/python -B -m evals.checkpoint_inputs \
  --inputs-from data/original-release \
  --dictionary sketchformer/prep_data/sketch_token/token_dict.pkl \
  --output data/validation/short_inputs.npz
```

`--inputs-from` accepts a directory of token/stroke3 chunks or a split archive with
`valid`, `test`, and `train` arrays. Original stroke3 offsets use deterministic
released preprocessing (clip to ±1000, normalize drawing bounds, nearest dictionary
center, insert SEP on pen lift). No augmentation or truncation occurs. Already
prepared token sequences retain their content; trailing storage padding is excluded
from drawing length. Dataset archives and dictionary pickles
must come from trusted sources. Use `--fixture` for synthetic data; never remove
that flag to present synthetic results as conversion evidence.

The bundle stores ordered unique IDs, full encoder tokens padded to 200, complete
lengths, centers, and an explicit `(B,199)` scoring mask. Every next-token position
after SOS is scored, including EOS and excluding padding. Ordered centers are
fingerprinted as little-endian float32 together with their shape and special IDs;
the original dictionary file hash is recorded separately. Each exporter loads its
dictionary independently and checks it against the bundle.

## Export the original TensorFlow checkpoint

Use the bundled Python 3.6 / TensorFlow 2.1 Docker environment. Build it using the
existing launcher if needed:

```bash
.venv/bin/python -B -m integrations.original_sketchformer.launcher build-image
```

The original checkpoint's `config.json` stores model hyperparameters; dataset
hyperparameters may be separate. Provide their released inference settings in a
JSON file when absent from the model configuration. For the released token model,
verify width 200 and dictionary input against the original dataloader configuration.
Read `n_classes` from the original dataset metadata, for example:

```bash
.venv/bin/python -B - <<'PY'
import json
from pathlib import Path
import numpy as np
with np.load('data/original-release/meta.npz', allow_pickle=True) as meta:
    settings = {'max_seq_len': 200, 'use_continuous_data': False,
                'n_classes': int(meta['n_classes'])}
Path('data/validation/released_data_config.json').write_text(json.dumps(settings, indent=2))
PY

docker run --rm -v "$PWD:/workspace" -w /workspace sketchformer-tf2-cpu \
  python -B -m evals.export_tensorflow_predictions \
  --inputs data/validation/short_inputs.npz \
  --dictionary sketchformer/prep_data/sketch_token/token_dict.pkl \
  --checkpoint weights/pretrained/sketch-transformer-tf2-cvpr_tform_tok_dict/weights/ckpt-12 \
  --configuration weights/pretrained/sketch-transformer-tf2-cvpr_tform_tok_dict/config.json \
  --data-configuration data/validation/released_data_config.json \
  --original-checkout sketchformer \
  --output data/validation/tensorflow_predictions.npz
```

Omit `--data-configuration` only when the checkpoint JSON already includes all
required inference fields. Conflicting settings fail. The exporter uses the original
`Transformer.call`, `encode`, `decode`, and classification inference methods and
original layer files. It compiles those methods from the checkout without executing
the original constructor, trainer, metrics, or Slack setup. It builds all model
variables before restoration and asserts that every existing variable was restored;
extra optimizer state is permitted. Missing files, missing shards, missing weights,
and nonfinite weights or scored predictions fail. Legacy modules import no native
PyTorch code. TensorFlow runtime and real restoration checks are unavailable locally;
the maintainer must exercise this integration with the actual release assets.

## Export PyTorch and compare both modes

The exporter composes `anime_tok_dict_long`, loads the 4096-init checkpoint strictly,
runs in evaluation mode with float32 and reduced-precision matmul disabled, and feeds
200 encoder positions with 199 teacher-forced decoder positions.

```bash
.venv/bin/python -B -m evals.export_checkpoint_predictions \
  --inputs data/validation/short_inputs.npz \
  --dictionary sketchformer/prep_data/sketch_token/token_dict.pkl \
  --checkpoint weights/pretrained/sketchformer_tok_dict_4096_init.safetensors \
  --original-checkout sketchformer --device cpu \
  --output data/validation/pytorch_native_predictions.npz

.venv/bin/python -B -m evals.conversion_fidelity \
  --candidate-logits data/validation/pytorch_native_predictions.npz \
  --reference-logits data/validation/tensorflow_predictions.npz \
  --output-dir data/validation/parity_native

.venv/bin/python -B -m evals.export_checkpoint_predictions \
  --inputs data/validation/short_inputs.npz \
  --dictionary sketchformer/prep_data/sketch_token/token_dict.pkl \
  --checkpoint weights/pretrained/sketchformer_tok_dict_4096_init.safetensors \
  --original-checkout sketchformer --device cpu --tf-checkpoint-compatibility \
  --output data/validation/pytorch_compatible_predictions.npz

.venv/bin/python -B -m evals.conversion_fidelity \
  --candidate-logits data/validation/pytorch_compatible_predictions.npz \
  --reference-logits data/validation/tensorflow_predictions.npz \
  --output-dir data/validation/parity_compatible
```

Use `--device cuda` and a smaller `--batch-size` when appropriate. A failed native
comparison must be recorded and investigated; proceed to the explicitly selected
compatibility comparison to isolate the known pooling convention difference.
Compatibility pools over all encoder positions, including padding, as in original
[SelfAttnV1 lines 70–73](https://github.com/leosampaio/sketchformer/blob/685379abb7cad067685e33fefc64b4d3493bf0fe/builders/layers/transformer.py#L70-L73).
The default remains false in training and extension presets. Decoder memory is
unchanged. Both forward and cached/uncached generation use the selected pooling.
A compatible-mode PASS verifies conversion under that mode; it does not establish
long-sequence quality in the native extension mode.

Versioned comparisons reject differences in IDs/order, full inputs, masks,
dictionaries, token layout, fixture flags, input bundle hashes, or shared inference
conventions. Configuration/checkpoint identities and compatibility flags are
recorded independently because the two frameworks and pooling experiments differ.
Thresholds remain cosine ≥0.999 and argmax agreement ≥0.99. Reports also include
maximum absolute logit and log-softmax differences, plus the first scored argmax
divergence in sample/token order with both predictions. Token positions refer to
the predicted token's position in the full drawing (SOS is position 0). Divergence
is null when absent even if numerical parity fails.

`compute_parity_metrics`, `evaluate_logits_files`, `parity_metrics`, and
`tts-check-sketchformer-parity` retain their public interfaces. Raw-array comparisons,
including `failure_analysis.py conversion` and `all`, are unverified diagnostics.
Native-versus-native comparisons are extension regressions. Fixture comparisons
are labeled tests. None qualify as real conversion evidence.

## Evaluate all five length ranges

Choose a passing verified real report from the comparisons above. The example
below uses the compatibility report and evaluates the native extension's default
pooling mode. The gate records this distinction.

```bash
.venv/bin/python -B -m evals.sequence_length_eval \
  --dataset-root data/processed/sketchformer-ready-data/tok-dict-4096 \
  --dictionary sketchformer/prep_data/sketch_token/token_dict.pkl \
  --checkpoint weights/pretrained/sketchformer_tok_dict_4096_init.safetensors \
  --parity-report data/validation/parity_compatible/conversion_fidelity_report.json \
  --parity-inputs data/validation/short_inputs.npz \
  --split valid --device cuda --batch-size 2 --seed 42 --images-per-range 4 \
  --completion-ratio 0.9 --geometry-drop-fraction 0.2 \
  --output-dir data/validation/lengths_valid
```

The gate rechecks the saved input bundle hash, prediction artifact hashes,
identities, and passing metrics. The evaluated checkpoint and dictionary must match
parity evidence separately. The length-evaluation dataset may differ from the short
comparison dataset. Preserve the input and prediction files beside the report.
Fixture, unverified, failed, and native-versus-native evidence is rejected normally.
`--diagnostic` permits local logic tests with explicitly labeled output; it never
qualifies as extension evidence.

The ranges are 1–200, 201–512, 513–1024, 1025–2048, and 2049–4096. Each range batches
whole drawings and uses its upper bound for padded encoder width and generation
length. Reports preserve existing benchmark buckets and add the five ranges
separately. They include counts, EOS completion, generation-limit hits, target-aligned
token accuracy (missing predictions are incorrect), mean/median normalized-canvas
geometry F1, per-sample predictions, dataset/checkpoint/dictionary/configuration and
generation identities, and reproducibly selected target/generated images.

Empty ranges have zero examples and null scores. Invalid or over-capacity drawings
are listed with IDs, lengths, and reasons, without modifying them. Detection flags
the first populated later range with completion below 0.9× the 1–200 baseline or
median geometry F1 more than 20% below baseline. Thresholds are configurable.
Missing or zero baselines make the affected comparisons unavailable; empty ranges
neither trigger nor pass detection.

## Complete the visual review

Open `data/validation/lengths_valid/visual_review.csv` in a spreadsheet. Its `image`
column locates a paired target/generated PNG relative to that directory; `image_link`
provides a spreadsheet hyperlink. Fill in
`completion_judgment`, `detail_judgment`, and `notes` for every selected example.
Review the JSON scores and exclusions alongside the images. The saved
`final_extension_decision` remains `pending` until the maintainer records a decision
based on real runs and visual review. Do not infer readiness from a parity PASS alone.

Share real parity failures for investigation. Any unexplained conversion discrepancy
requires a separate conversion-fix PR and a repeated real comparison **before
extension readiness can be reported**. Full-data runs, visual judgments, and any
resulting conversion fixes are maintainer follow-ups.

## Local verification

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -B -m unittest discover -s tests -v
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -B evals/long_sequence_eval.py
```

Tests cover identities and dictionary permutations, changed/reordered inputs,
duplicates, EOS scoring and padding invariance, failed predictions and incomplete
weights, legacy syntax/import isolation, pooling in all inference paths, boundaries,
missing EOS, empty ranges, deterministic images, drop detection and gate rejection
and acceptance using temporary simulated provenance. These are tests, not real
checkpoint measurements. Generated data, weights, reports, and `BEGINNER_GUIDE.md`
are excluded from the milestone commits.

Implementation validation: the full suite ran **162 tests: 161 passed and one was
skipped because TensorFlow is unavailable**. `evals/long_sequence_eval.py` passed
and labels its synthetic result `fixture_test`. CPU native export, strict loading,
and static/mock TensorFlow exporter checks passed. The skipped runtime check does
not replace a real TensorFlow exporter/restoration integration run.
