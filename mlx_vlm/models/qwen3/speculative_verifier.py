"""Verify LiteTree branches with the same reduction order as serial Qwen3."""

import mlx.core as mx
import mlx.nn as nn

from ...speculative.ops.solospec import VERIFY_WIDTH
from ..activations import swiglu
from ..exact_speculative_verify import (
    exact_speculative_verify_dense_available,
    exact_speculative_verify_weight,
)
from .language import LanguageModel


def supports_exact_verification(lm):
    """Check the BF16 attention and GEMV layouts required by the tree kernels."""
    if not (
        isinstance(lm, LanguageModel)
        and exact_speculative_verify_dense_available()
        and mx.default_device() == mx.gpu
        and lm.args.tie_word_embeddings
        and lm.head_dim == 128
        and lm.args.num_attention_heads == 2 * lm.n_kv_heads
        and type(lm.model.embed_tokens) is nn.Embedding
    ):
        return False

    def supported(weight):
        rows, cols = weight.shape
        return (
            weight.dtype == mx.bfloat16
            and rows % 4 == 0
            and cols % 128 == 0
            and cols < 16 * rows
        )

    if not supported(lm.model.embed_tokens.weight):
        return False
    for layer in lm.layers:
        attn, mlp = layer.self_attn, layer.mlp
        if (
            attn.n_heads != lm.args.num_attention_heads
            or attn.n_kv_heads != lm.n_kv_heads
        ):
            return False
        for linear in (
            attn.q_proj,
            attn.k_proj,
            attn.v_proj,
            attn.o_proj,
            mlp.gate_proj,
            mlp.up_proj,
            mlp.down_proj,
        ):
            if (
                type(linear) is not nn.Linear
                or "bias" in linear
                or not supported(linear.weight)
            ):
                return False
    return True


def _project(x, layer):
    out = exact_speculative_verify_weight(layer.weight, x)
    if out is None:
        raise ValueError(
            "SoloSpec exact verification requires a supported dense Metal projection."
        )
    return out


def verify_block(lm, ids, cache, *, tree):
    """Verify a single LiteTree with the target's serial reduction order."""
    if ids.shape != (1, VERIFY_WIDTH):
        raise ValueError("SoloSpec tree verification expects one eight-node tree.")
    _, length = ids.shape
    x = lm.model.embed_tokens(ids)
    for layer, c in zip(lm.layers, cache):
        attn = layer.self_attn
        y = layer.input_layernorm(x)
        q = _project(y, attn.q_proj)
        k = _project(y, attn.k_proj)
        v = _project(y, attn.v_proj)
        q = attn.q_norm(q.reshape(1, length, attn.n_heads, -1)).transpose(0, 2, 1, 3)
        k = attn.k_norm(k.reshape(1, length, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        v = v.reshape(1, length, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        # Siblings share a rotary position but never attend to each other.
        q = attn.rope(q.swapaxes(0, 2), offset=tree.positions).swapaxes(0, 2)
        k = attn.rope(k.swapaxes(0, 2), offset=tree.positions).swapaxes(0, 2)
        k, v = c.update_and_fetch(k, v)
        y = tree(q, k, v)
        x = x + _project(y.transpose(0, 2, 1, 3).reshape(1, length, -1), attn.o_proj)
        mlp = layer.mlp
        y = layer.post_attention_layernorm(x)
        x = x + _project(
            swiglu(_project(y, mlp.gate_proj), _project(y, mlp.up_proj)), mlp.down_proj
        )
    return _project(lm.model.norm(x), lm.model.embed_tokens)
