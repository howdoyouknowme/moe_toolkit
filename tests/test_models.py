"""Integration tests against tiny reference Transformers models."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from moe_toolkit.bundle import export_bundle, reintegrate
from moe_toolkit.experiments import evaluate
from moe_toolkit.mapping import ExpertId, inspect_checkpoint
from moe_toolkit.trace import (
    TraceWriter,
    deterministic,
    instrument_model,
    run_trace,
)

transformers = pytest.importorskip("transformers")


def tiny_model(family: str) -> torch.nn.Module:
    """Construct a small model without downloading weights."""
    if family == "mixtral":
        from transformers import MixtralConfig, MixtralForCausalLM

        config = MixtralConfig(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=12,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_local_experts=4,
            num_experts_per_tok=2,
            max_position_embeddings=32,
        )
        return MixtralForCausalLM(config).eval()
    from transformers import DeepseekV3Config, DeepseekV3ForCausalLM

    config = DeepseekV3Config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=12,
        moe_intermediate_size=6,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        n_shared_experts=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        first_k_dense_replace=0,
        kv_lora_rank=4,
        q_lora_rank=4,
        qk_rope_head_dim=2,
        qk_nope_head_dim=2,
        v_head_dim=2,
        max_position_embeddings=32,
    )
    return DeepseekV3ForCausalLM(config).eval()


@pytest.mark.parametrize("family", ["mixtral", "deepseek_v3"])
def test_reference_dispatch(tmp_path: Path, family: str) -> None:
    """Instrumented routing matches the original reference computation."""
    deterministic()
    torch.manual_seed(9)
    model = tiny_model(family)
    ids = torch.tensor([[2, 3, 4]])
    with torch.inference_mode():
        baseline = model(input_ids=ids, use_cache=False).logits
    with (
        torch.inference_mode(),
        TraceWriter(
            tmp_path / "trace.jsonl", {}, full_scores=True, norms=True
        ) as writer,
        instrument_model(model, writer=writer),
    ):
        traced = model(input_ids=ids, use_cache=False).logits
    assert torch.equal(baseline, traced)
    checkpoint = tmp_path / "checkpoint"
    model.save_pretrained(checkpoint, safe_serialization=True)
    assert ExpertId(0, 0) in inspect_checkpoint(checkpoint).experts
    bundle = export_bundle(checkpoint, [ExpertId(0, 0)], tmp_path / "bundle")
    reintegrate(checkpoint, bundle, tmp_path / "copy")
    spec = {"input_ids": [[2, 3, 4]]}
    run_trace(
        checkpoint,
        spec,
        tmp_path / "runtime.jsonl",
        decode_steps=1,
        hidden_cache=tmp_path / "hidden",
        cache_tokens=2,
    )
    run_trace(
        checkpoint,
        spec,
        tmp_path / "replay.jsonl",
        decode_steps=1,
        replay_path=tmp_path / "runtime.jsonl",
    )
    assert (tmp_path / "hidden" / "layer-0.safetensors").exists()
    report = evaluate(
        checkpoint,
        [{"name": "held-out", "input_ids": [2, 3, 4]}],
        variants=[
            {
                "name": "ablate",
                "changes": [
                    {"layer": 0, "expert": 0, "replacement": None},
                ],
            }
        ],
    )
    assert len(report["results"]) == 2
