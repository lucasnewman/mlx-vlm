"""Qwen3 projection layout, packed bidirectional draft and exact tree verification."""

from copy import copy

import mlx.core as mx
import mlx.nn as nn

from ...adapter_utils import _quantization_config
from ...speculative.ops.solospec import VERIFY_WIDTH
from ...speculative.ops.tree_attention import TreeAttention
from ...speculative.solospec.adapter import draft_linear, fold_projection
from ...speculative.solospec.backend import SoloSpecBackend
from ..activations import swiglu
from .speculative_verifier import supports_exact_verification, verify_block


class _PackedDraftLayer(nn.Module):
    """A bidirectional Qwen3 layer with packed QKV and gate/up projections."""

    def __init__(self, layer, bits):
        super().__init__()
        attn, mlp = layer.self_attn, layer.mlp
        self.input_norm = layer.input_layernorm
        self.post_norm = layer.post_attention_layernorm
        self.q_norm, self.k_norm = attn.q_norm, attn.k_norm
        self.rope, self.scale = attn.rope, attn.scale
        self.n_heads, self.n_kv_heads = attn.n_heads, attn.n_kv_heads
        q_rows = attn.q_proj.weight.shape[0]
        self.splits = (q_rows, q_rows + attn.k_proj.weight.shape[0])
        self.qkv = draft_linear(bits, attn.q_proj, attn.k_proj, attn.v_proj)
        self.out = draft_linear(bits, attn.o_proj)
        self.gate_up = draft_linear(bits, mlp.gate_proj, mlp.up_proj)
        self.down = draft_linear(bits, mlp.down_proj)

    def __call__(self, x, mask, cache):
        batch, length, _ = x.shape
        q, k, v = mx.split(self.qkv(self.input_norm(x)), self.splits, axis=-1)
        q = self.q_norm(q.reshape(batch, length, self.n_heads, -1)).transpose(
            0, 2, 1, 3
        )
        k = self.k_norm(k.reshape(batch, length, self.n_kv_heads, -1)).transpose(
            0, 2, 1, 3
        )
        v = v.reshape(batch, length, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        q = self.rope(q, offset=cache.offset)
        k = self.rope(k, offset=cache.offset)
        k, v = cache.update_and_fetch(k, v)
        h = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        x = x + self.out(h.transpose(0, 2, 1, 3).reshape(batch, length, -1))
        gate, up = mx.split(self.gate_up(self.post_norm(x)), 2, axis=-1)
        return x + self.down(swiglu(gate, up))


class Qwen3Backend(SoloSpecBackend):
    mask_token = "<|fim_pad|>"
    attention_projections = ("q_proj", "k_proj", "v_proj", "o_proj")

    def __init__(self, model):
        if _quantization_config(model):
            raise ValueError("SoloSpec requires an unquantized text Qwen3 base.")
        super().__init__(model)

    def validate_target(self):
        if not supports_exact_verification(self.lm):
            raise ValueError(
                "SoloSpec requires a compatible dense BF16 Qwen3 target on Metal."
            )

    @staticmethod
    def projection_name(index, key):
        return f"language_model.model.layers.{index}.self_attn.{key}"

    def build_draft_decoder(self, weights, params, *, bits):
        lm = self.lm
        # Fold the adapter into private attention projections before any optional
        # quantization. The verifier never sees the folded or quantized weights.
        draft = copy(lm.model)
        draft.layers = [copy(layer) for layer in lm.layers]
        for i, layer in enumerate(draft.layers):
            layer.self_attn = copy(layer.self_attn)
            for key in self.attention_projections:
                name = self.projection_name(i, key)
                projection = fold_projection(
                    getattr(layer.self_attn, key),
                    weights[name + ".lora_a"],
                    weights[name + ".lora_b"],
                    params,
                )
                setattr(layer.self_attn, key, projection)
            # Bound the FP32 temporaries to a single layer.
            draft.layers[i] = _PackedDraftLayer(layer, bits)
            mx.eval(draft.layers[i].parameters())
        if bits == 4:
            # Only the draft output projection is quantized. Input and carry
            # embeddings still come from the verifier's original vocabulary.
            draft.embed_tokens = nn.QuantizedEmbedding.from_embedding(
                lm.model.embed_tokens, group_size=64, bits=4
            )
            mx.eval(draft.embed_tokens.parameters())
        return draft

    def draft(self, decoder, block, embeddings, cache):
        prefix = self.cache.draft_prefix(cache)
        hidden = decoder(block, cache=prefix, input_embeddings=embeddings)
        logits = decoder.embed_tokens.as_linear(hidden)[0, 1:VERIFY_WIDTH]
        return hidden[0, 1:VERIFY_WIDTH], logits

    def verify_tree(self, tokens, depth, paths, cache):
        tree = TreeAttention(self.cache.offset(cache), depth, paths)
        return verify_block(self.lm, tokens, cache, tree=tree)[0]
