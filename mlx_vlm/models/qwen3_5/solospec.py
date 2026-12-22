"""SoloSpec for dense Qwen3.5 with interleaved Gated DeltaNet and attention."""

from copy import copy

import mlx.core as mx
import mlx.nn as nn

from ...adapter_utils import _quantization_config
from ...speculative.ops.solospec import VERIFY_WIDTH
from ...speculative.solospec.adapter import draft_linear, fold_projection
from ...speculative.solospec.backend import SoloSpecBackend
from ..exact_speculative_verify import exact_speculative_verify_dense_available
from .language import LanguageModel
from .solospec_cache import HybridCache
from .solospec_verifier import verify_tree


class Qwen3_5Backend(SoloSpecBackend):
    mask_token = "<|fim_pad|>"
    full_projections = ("q_proj", "k_proj", "v_proj", "o_proj")
    recurrent_projections = (
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_b",
        "in_proj_a",
        "out_proj",
    )
    attention_projections = full_projections + recurrent_projections

    def __init__(self, model):
        if (
            _quantization_config(model)
            or type(model.language_model) is not LanguageModel
        ):
            raise ValueError("SoloSpec requires an unquantized Qwen3.5 base.")
        super().__init__(model)
        self.cache = HybridCache(self.lm.layers)

    def layer_projections(self, index):
        return (
            self.recurrent_projections
            if self.cache.linear[index]
            else self.full_projections
        )

    def projection_name(self, index, key):
        group = "linear_attn" if self.cache.linear[index] else "self_attn"
        return f"language_model.model.layers.{index}.{group}.{key}"

    def validate_target(self):
        args = self.lm.args
        if not (
            exact_speculative_verify_dense_available()
            and mx.default_device() == mx.gpu
            and args.tie_word_embeddings
            and args.head_dim == 256
            and args.num_attention_heads == 4 * args.num_key_value_heads
            and args.linear_key_head_dim == args.linear_value_head_dim == 128
            and args.linear_num_key_heads == args.linear_num_value_heads
            and args.linear_conv_kernel_dim == 4
            and args.full_attention_interval == 4
            and type(self.embed_tokens) is nn.Embedding
            and self.embed_tokens.weight.dtype == mx.bfloat16
            and args.hidden_size % 128 == args.intermediate_size % 128 == 0
            and args.vocab_size % 4 == 0
        ):
            raise ValueError(
                "SoloSpec requires the dense BF16 Qwen3.5-0.8B layout on Metal."
            )
        for i, layer in enumerate(self.lm.layers):
            mixer = layer.linear_attn if layer.is_linear else layer.self_attn
            projections = [getattr(mixer, name) for name in self.layer_projections(i)]
            for linear in (
                *projections,
                layer.mlp.gate_proj,
                layer.mlp.up_proj,
                layer.mlp.down_proj,
            ):
                if (
                    type(linear) is not nn.Linear
                    or "bias" in linear
                    or linear.weight.dtype != mx.bfloat16
                ):
                    raise ValueError(
                        "SoloSpec requires dense BF16 Qwen3.5 projections without biases."
                    )

    def build_draft_decoder(self, weights, params, *, bits):
        # Keep the target's convolution, norms and recurrence. Only the
        # copied modules receive folded adapters and optional quantization.
        decoder = copy(self.lm.model)
        decoder.layers = []
        for i, source in enumerate(self.lm.layers):
            layer = copy(source)
            group = "linear_attn" if layer.is_linear else "self_attn"
            mixer = copy(getattr(source, group))
            setattr(layer, group, mixer)
            for key in self.layer_projections(i):
                name = self.projection_name(i, key)
                folded = fold_projection(
                    getattr(mixer, key),
                    weights[name + ".lora_a"],
                    weights[name + ".lora_b"],
                    params,
                )
                setattr(mixer, key, draft_linear(bits, folded))
            if bits == 4:
                layer.mlp = copy(source.mlp)
                for name in ("gate_proj", "up_proj", "down_proj"):
                    setattr(
                        layer.mlp, name, draft_linear(bits, getattr(source.mlp, name))
                    )
            mx.eval(layer.parameters())
            decoder.layers.append(layer)
        if bits == 4:
            decoder.embed_tokens = nn.QuantizedEmbedding.from_embedding(
                self.embed_tokens, group_size=64, bits=4
            )
            mx.eval(decoder.embed_tokens.parameters())
        return decoder

    def draft(self, decoder, block, embeddings, cache):
        prefix = self.cache.draft_prefix(cache)
        hidden = decoder(block, inputs_embeds=embeddings, cache=prefix)
        hidden = hidden[0, 1:VERIFY_WIDTH]
        return hidden, decoder.embed_tokens.as_linear(hidden)

    def verify_tree(self, tokens, depth, paths, cache):
        return verify_tree(self.lm, tokens, depth, paths, cache)
