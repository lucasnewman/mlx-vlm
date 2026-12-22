"""Adapter metadata and draft projection helpers shared by training and inference."""

import math
from copy import copy
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from ...adapter_utils import _read_checkpoint

LITETREE_PREFIX = "litetree."


def base_metadata(model, backend):
    path = Path(getattr(model, "model_path", None) or "")
    snapshot = path.parent.name == "snapshots"
    return {
        "model_type": model.config.model_type,
        "model": path.parent.parent.name if snapshot else path.name,
        "revision": path.name if snapshot else None,
        "layers": backend.num_layers,
        "hidden_size": backend.hidden_size,
        "vocab_size": backend.vocab_size,
    }


def check_factors(backend, config, factors):
    """Validate the checkpoint or live parameters against the same allowlist."""
    params = config.get("lora_parameters", {})
    if config.get("fine_tune_type") != "lora" or params.get("dropout") != 0:
        raise ValueError("SoloSpec requires LoRA with zero dropout.")
    rank, scale = params.get("rank"), params.get("scale")
    if (
        type(rank) is not int
        or rank <= 0
        or type(scale) not in (float, int)
        or not math.isfinite(scale)
    ):
        raise ValueError("Invalid SoloSpec LoRA rank or scale.")
    names = set(backend.projection_names())
    if set(params.get("keys", ())) != names or set(factors) != {
        f"{name}.{factor}" for name in names for factor in ("lora_a", "lora_b")
    }:
        raise ValueError(
            "SoloSpec requires exactly the attention LoRAs selected by the model backend."
        )


def split_litetree_weights(weights):
    """Separate the ranking head from the strictly checked draft factors."""
    factors = {k: v for k, v in weights.items() if not k.startswith(LITETREE_PREFIX)}
    head = {
        k.removeprefix(LITETREE_PREFIX): v
        for k, v in weights.items()
        if k.startswith(LITETREE_PREFIX)
    }
    return factors, head


def read_solospec_checkpoint(adapter_path):
    """Read both stages from the same checkpoint, even when binding is deferred."""
    path, config = _read_checkpoint(adapter_path)
    settings = config.get("solospec")
    base = settings.get("base") if isinstance(settings, dict) else None
    if not isinstance(base, dict) or any(
        type(base.get(key)) is not int or base[key] <= 0
        for key in ("hidden_size", "vocab_size")
    ):
        raise ValueError("Expected a SoloSpec adapter with valid base dimensions.")
    if settings.get("one_pass") or config.get("base_quantization"):
        raise ValueError(
            "SoloSpec LiteTree requires a two-pass adapter trained on a dense base."
        )
    width = settings.get("block_size")
    if type(width) is not int or width not in (16, 32):
        raise ValueError("Unsupported SoloSpec block size.")
    vocab_size = base["vocab_size"]
    mask = settings.get("mask_token_id")
    if type(mask) is not int or not 0 <= mask < vocab_size:
        raise ValueError("Invalid SoloSpec mask token.")
    top_k = settings.get("carry_top_k")
    if type(top_k) is not int or not 0 <= top_k <= vocab_size:
        raise ValueError("Invalid SoloSpec carry_top_k.")
    factors, head = split_litetree_weights(mx.load(str(path)))
    return path, config, factors, head


def validate_solospec_checkpoint(model, backend, config, factors):
    """Check the base and draft factors without mutating the verifier."""
    if config["solospec"]["base"] != base_metadata(model, backend):
        raise ValueError(
            "Expected a SoloSpec adapter for this base model and revision."
        )
    check_factors(backend, config, factors)


def fold_projection(source, a, b, params):
    weight = source.weight
    result = copy(source)
    out_dim, in_dim = weight.shape
    rank = params["rank"]
    if a.shape != (in_dim, rank) or b.shape != (rank, out_dim):
        raise ValueError("SoloSpec checkpoint has incompatible LoRA factor shapes.")
    delta = a.astype(mx.float32) @ b.astype(mx.float32)
    result.weight = (weight.astype(mx.float32) + params["scale"] * delta.T).astype(
        weight.dtype
    )
    return result


def draft_linear(bits, *layers):
    linear = layers[0]
    if len(layers) > 1:
        linear = copy(linear)
        linear.weight = mx.concatenate([layer.weight for layer in layers])
    if bits == 4:
        return nn.QuantizedLinear.from_linear(linear, group_size=64, bits=4)
    return linear
