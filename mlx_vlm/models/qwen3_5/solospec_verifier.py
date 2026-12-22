"""Verify a LiteTree in Qwen3.5's serial decode reduction order."""

from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

from ...speculative.ops.linear import _target_verify_embedding_as_linear
from ...speculative.ops.linear import _target_verify_linear as _project
from ...speculative.ops.solospec import VERIFY_WIDTH
from ...speculative.ops.tree_attention import TreeAttention
from ..activations import swiglu
from .gated_delta import _compute_g_beta
from .language import Qwen3_5GatedDeltaNet


@lru_cache(None)
def _tree_delta_kernel():
    # As in gated_delta_kernel, one SIMD group owns a value row. Each lane
    # keeps four FP32 state entries per node. A child starts from its parent,
    # never from the previous physical row. Write snapshots for early stops.
    return mx.fast.metal_kernel(
        name="solospec_qwen35_tree_delta",
        input_names=["q", "k", "v", "g", "beta", "initial", "parents"],
        output_names=["out", "states"],
        source="""
        uint lane = thread_index_in_simdgroup;
        uint dv = thread_position_in_grid.y, h = thread_position_in_grid.z;
        uint row = (h * 128 + dv) * 128 + lane * 4;
        float prev[W][4];
        for (int t = 0; t < W; ++t) {
            uint head = t * H + h;
            uint qk = head * 128 + lane * 4;
            float mem = 0.0f;
            for (int i = 0; i < 4; ++i) {
                float base = t == 0 ? initial[row+i] : prev[parents[t]][i];
                prev[t][i] = base * g[head];
                mem += prev[t][i] * k[qk+i];
            }
            float delta = (v[head*128+dv] - simd_sum(mem)) * beta[head];
            float y = 0.0f;
            for (int i = 0; i < 4; ++i) {
                prev[t][i] += k[qk+i] * delta;
                y += prev[t][i] * q[qk+i];
                states[t*H*128*128+row+i] = prev[t][i];
            }
            y = simd_sum(y);
            if (lane == 0) out[head*128+dv] = bfloat(y);
        }
        """,
    )


@lru_cache(None)
def _tree_conv_kernel():
    # The first three indices address the cached prefix, then one row per
    # node. Save each node's trailing three samples for commit or rollback.
    return mx.fast.metal_kernel(
        name="solospec_qwen35_tree_conv",
        input_names=["prefix", "mixed", "weight", "windows"],
        output_names=["out", "history"],
        source="""
        uint c = thread_position_in_grid.x, t = thread_position_in_grid.y;
        float4 taps;
        for (uint i = 0; i < 4; ++i) {
            int pos = windows[4*t+i];
            auto v = pos < 3 ? prefix[pos*C+c] : mixed[(pos-3)*C+c];
            if (i > 0) history[(t*3+i-1)*C+c] = v;
            taps[i] = float(v) * float(weight[4*c+i]);
        }
        // Match decode's left-to-right FP32 sum and round before SiLU.
        out[t*C+c] = bfloat(taps[0] + taps[1] + taps[2] + taps[3]);
        """,
    )


def _tree_conv(prefix, mixed, weight, windows):
    channels = mixed.shape[-1]
    return _tree_conv_kernel()(
        inputs=[prefix, mixed, weight, windows],
        template=[("C", channels)],
        grid=(channels, VERIFY_WIDTH, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[mixed.shape, (VERIFY_WIDTH, 3, channels)],
        output_dtypes=[mixed.dtype, mixed.dtype],
    )


def _project_gates(x, b_weight, a_weight):
    # Give each node its own column vector. MLX can then batch the two sets
    # of GEMVs while preserving the reduction order of single-token decode.
    # A regular [nodes, hidden] matmul can round these narrow gates differently.
    column = mx.expand_dims(x, -1)
    return (b_weight @ column).squeeze(-1), (a_weight @ column).squeeze(-1)


@mx.compile
def _tree_update(
    x,
    mixed,
    prefix,
    initial,
    parents,
    windows,
    conv_weight,
    b_weight,
    a_weight,
    a_log,
    dt_bias,
):
    b, a = _project_gates(x, b_weight, a_weight)
    g, beta = _compute_g_beta(a_log, a, b, dt_bias)
    conv, history = _tree_conv(prefix, mixed, conv_weight, windows)
    heads = b_weight.shape[0]
    q, k, v = [
        t.reshape(1, VERIFY_WIDTH, heads, 128)
        for t in mx.split(nn.silu(conv), 3, axis=-1)
    ]
    q, k = Qwen3_5GatedDeltaNet._normalize_qk(q, k)
    y, states = _tree_delta_kernel()(
        inputs=[q, k, v, g, beta, initial, parents],
        template=[("W", VERIFY_WIDTH), ("H", heads)],
        grid=(32, 128, heads),
        threadgroup=(32, 4, 1),
        output_shapes=[v.shape, (VERIFY_WIDTH, heads, 128, 128)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )
    return y, history, states


def _delta(layer, x, state, parents, windows):
    mixed = _project(layer.in_proj_qkv, x)
    z = _project(layer.in_proj_z, x)
    y, state.windows, state.states = _tree_update(
        x,
        mixed,
        state.layer[0],
        state.layer[1],
        parents,
        windows,
        layer.conv1d.weight,
        layer.in_proj_b.weight,
        layer.in_proj_a.weight,
        layer.A_log,
        layer.dt_bias,
    )
    y = layer.norm(y, z.reshape(y.shape))
    return _project(layer.out_proj, y.reshape(1, VERIFY_WIDTH, -1))


def _attention(layer, x, cache, positions, tree):
    q, k, v, gate, _ = layer._prepare_projected_qkv(
        _project(layer.q_proj, x),
        _project(layer.k_proj, x),
        _project(layer.v_proj, x),
        cache,
        positions,
        None,
        None,
    )
    out = tree(q, k, v)
    out = out.transpose(0, 2, 1, 3).reshape(1, VERIFY_WIDTH, -1)
    return _project(layer.o_proj, out * mx.sigmoid(gate))


def verify_tree(lm, tokens, depth, paths, cache):
    x = lm.model.embed_tokens(tokens)
    start = cache[lm.model.fa_idx].offset
    tree = TreeAttention(start, depth, paths, head_dim=256, group=4)
    positions = mx.broadcast_to(tree.positions, (3, 1, VERIFY_WIDTH))
    # Path entries use logical depths. Negative positions select one of
    # the three convolution samples immediately preceding the tree.
    steps = depth[:, None] + mx.arange(-3, 1)
    nodes = mx.take_along_axis(paths, mx.maximum(steps, 0), axis=1)
    windows = 3 + mx.where(steps < 0, steps, nodes)
    parents = nodes[:, 2]
    for layer, c in zip(lm.layers, cache):
        h = layer.input_layernorm(x)
        if layer.is_linear:
            x = x + _delta(layer.linear_attn, h, c, parents, windows)
        else:
            x = x + _attention(layer.self_attn, h, c, positions, tree)
        mlp = layer.mlp
        h = layer.post_attention_layernorm(x)
        x = x + _project(
            mlp.down_proj, swiglu(_project(mlp.gate_proj, h), _project(mlp.up_proj, h))
        )
    x = lm.model.norm(x)
    return _target_verify_embedding_as_linear(lm.model.embed_tokens, x)[0]
