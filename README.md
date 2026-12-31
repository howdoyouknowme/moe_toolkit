# MoE Toolkit

Inspect local Mixtral and DeepSeek V3-style safetensors checkpoints, export
standalone gated feed-forward experts, trace reference routing, and write edited
weights into a new checkpoint.

## Installation

Use Python 3.11 or newer in a virtual environment. Install the PyTorch build
appropriate for your machine, then install this project.

```text
python -m pip install -e ".[models,dev,bench]"
python -m pytest -q
```

The optional `models` extra pins Transformers 4.51.3 for runtime instrumentation.
It loads the complete local model onto the selected device. Large checkpoints
require correspondingly large memory. No remote model code is enabled.

## Checkpoint workflow

```text
moe-tool inspect CHECKPOINT
moe-tool export CHECKPOINT --experts "3:0,2-4,shared/0;4:1" --output BUNDLE
moe-tool validate BUNDLE
moe-tool reintegrate CHECKPOINT BUNDLE --output CHECKPOINT_COPY
```

Use identifiers present in the inventory. The `shared/` selection is available
only for models with shared experts. Outputs must be new directories outside
the source checkpoint. Reintegration copies the checkpoint and verifies the
source weight and configuration hashes before patching. Export also hashes the
full source weights, so its total latency includes a full checkpoint read.

The bundle contains `manifest.json`, `weights.safetensors` and a standalone
`loader.py`. Import `loader` from the bundle directory and call
`loader.load_bundle()` to run it with PyTorch and safetensors installed. The manifest
records source tensor coordinates and checksums. After intentionally editing
the bundle's tensor values, run `moe-tool seal BUNDLE` to update its checksum.
Tensor names, shapes and dtypes must remain unchanged.

```python
from moe_toolkit import load_bundle, save_bundle

bank = load_bundle("BUNDLE")
expert = bank.expert("3.routed.0")
output = expert(hidden_states)
expert.gate.add_(0.01)
save_bundle(bank, "BUNDLE", "EDITED_BUNDLE")
```

Experts consume hidden states of the model's hidden size and matching dtype.
Reintegrate `EDITED_BUNDLE` into a new checkpoint after saving. For a bank,
pass `experts=[...]` and `coefficients` with the expert dimension
last. Router rows are available in `bank.router_rows`. The exported modules own
their parameters independently. The bank does not generate text on its own.
Router corrections are available through `bank.router_biases` where present.

## Routing and experiments

Provide a JSON file containing `input_ids` and optionally `attention_mask`.
Use left padding for batched generation.

```text
moe-tool trace CHECKPOINT --input tokens.json --output trace.jsonl --norms --full-scores
moe-tool analyze trace.jsonl --coactivation
moe-tool trace CHECKPOINT --input tokens.json --output decode.jsonl --decode-steps 2
moe-tool trace CHECKPOINT --input tokens.json --output replay.jsonl --replay trace.jsonl
moe-tool trace CHECKPOINT --input tokens.json --output samples.jsonl --hidden-cache HIDDEN --cache-tokens 256
```

Trace events contain the actual indices and weights passed to the instrumented
reference dispatch. Scores are optional. For Mixtral they are softmax router
probabilities. For DeepSeek they are sigmoid affinities before correction bias.
Shared experts and group routing settings are recorded separately. Padding is
retained for replay and excluded from aggregates. Replay checks checkpoint
identity, token context, layer and shape. Use the same decode step count as the
recording.

The evaluation command compares next-token loss against a baseline with
fixed-routing ablations or substitutions. Its JSON input has this form.

```json
{
  "datasets": [{"name": "held-out", "input_ids": [1, 2, 3, 4]}],
  "variants": [
    {"name": "ablate", "changes": [{"layer": 3, "expert": 0, "replacement": null}]},
    {"name": "substitute", "changes": [{"layer": 3, "expert": 0, "replacement": 1}]}
  ]
}
```

```text
moe-tool evaluate CHECKPOINT --input experiment.json --output report.json
moe-tool benchmark CHECKPOINT --experts "3:0" --scratch TEMP_DIR --output bench.json
```

Benchmark output includes raw CPU timing samples, inventory and export time,
sequential copy throughput and optional RSS samples. Add `--copy-checkpoint`
to measure reintegration, which requires space for a full checkpoint copy.
Add `--runtime-input tokens.json --device cuda` to measure reference and
instrumented routing on identical inputs. The runtime benchmark includes
serialization and device transfers for captured routes, with disk I/O excluded.
The benchmark does not clear filesystem caches. RSS samples are not peak RSS.

Hidden caches retain at most `--cache-tokens` valid hidden states per layer.
They can be large for wide models. The cache manifest records token positions
and the source checkpoint identity.

## Supported layouts and limits

- Local Hugging Face `model.safetensors` or indexed safetensors shards.
- Mixtral separate `w1/w2/w3` projections and packed `gate_up_proj/down_proj`.
- DeepSeek V3 separate routed projections and concatenated shared projections.
  A shared expert is a partition of the shared intermediate dimension.
- Floating-point expert weights. Quantized, distributed and other layouts
  require additional adapters. Runtime tracing targets the reference blocks in
  Transformers 4.51.3 and requires enough memory for the complete model.
- Deterministic PyTorch algorithms and one CPU thread are enabled by the trace
  and benchmark runners. Bitwise execution depends on the pinned environment.
  Canonical bundle bytes are independent of selection order.
- Performance targets require qualification on the intended hardware and real
  checkpoints. Full-score capture can be substantially larger and slower.

Run checks from the project directory.

```text
python -m pytest -q
python -m ruff check moe_toolkit tests
python -m mypy moe_toolkit
python -m pyright moe_toolkit
python -m flake8 moe_toolkit
```

See `QUALIFICATION.md` for verification results and remaining qualification work.
