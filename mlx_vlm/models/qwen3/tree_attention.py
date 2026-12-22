"""Qwen3 attention over eight tree nodes in serial-token reduction order.

A boolean tree mask alone moves siblings into the reduction lanes meant for
ancestors. Map logical positions to physical KV rows *after* assigning lanes.
The shared prefix is contiguous and only the last eight positions need mapping.
"""

import os
from functools import lru_cache

import mlx.core as mx


@lru_cache(None)
def _vector():
    # One threadgroup per query. Group b covers logical keys b, b+32, ...
    return mx.fast.metal_kernel(
        name="solospec_tree_sdpa",
        input_names=["q", "k", "v", "paths", "depth"],
        output_names=["out"],
        ensure_row_contiguous=False,
        source="""
        uint lane = thread_index_in_simdgroup, part = simdgroup_index_in_threadgroup;
        uint row = threadgroup_position_in_grid.x;
        uint head = row/8, node = row%8, d = lane*4;
        uint prefix = k_shape[2]-8, total = prefix+1+depth[node];
        uint qi = head*q_strides[1] + node*q_strides[2] + d;
        float4 query = float4(*((device const bfloat4*)(q+qi))) * 0.08838834764831844f;
        float peak = -3.402823466e38f, mass = 0.0f;
        float4 sum(0.f);
        for (uint j = part; j < total; j += 32) {
            uint p = j < prefix ? j : prefix + paths[node*8+j-prefix];
            uint ki = (head/2)*k_strides[1] + p*k_strides[2] + d;
            uint vi = (head/2)*v_strides[1] + p*v_strides[2] + d;
            float4 key = float4(*((device const bfloat4*)(k+ki)));
            float4 val = float4(*((device const bfloat4*)(v+vi)));
            float r = 0.f;
            for (uint z = 0; z < 4; z++) r += key[z]*query[z];
            float score = simd_sum(r);
            float hi = max(peak,score);
            float old = fast::exp(peak-hi), add = fast::exp(score-hi);
            sum = sum*old + val*add;
            mass = mass*old + add;
            peak = hi;
        }
        threadgroup float2 stats[32];
        threadgroup float4 transpose[1024];
        if (lane == 0) stats[part] = float2(peak,mass);
        transpose[lane*32+part] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float2 info = stats[lane];
        float w = fast::exp(info.x-simd_max(info.x));
        float den = simd_sum(info.y*w);
        float4 answer = simd_sum(transpose[part*32+lane]*w)/den;
        if (lane == 0) *((device bfloat4*)(out+row*128+part*4)) = bfloat4(answer);
        """,
    )


@lru_cache(None)
def _partials():
    # Reuse each prefix read across four queries. For long contexts MLX
    # rounds the unnormalized sums to BF16 before the FP32 final reduction.
    return mx.fast.metal_kernel(
        name="solospec_tree_partials",
        input_names=["q", "k", "v", "paths", "depth"],
        output_names=["partial", "stats"],
        ensure_row_contiguous=False,
        source="""
        uint lane = thread_index_in_simdgroup;
        uint group = thread_position_in_grid.x/32;
        uint block = group%B, first = group/B*4;
        uint head = first/16, d = lane*4;
        uint prefix = k_shape[2]-8;
        float4 query[4], accum[4];
        float denom[4], peak[4];
        #pragma clang loop unroll(full)
        for (uint w = 0; w < 4; w++) {
            uint row = first+w;
            uint qi = row/8*q_strides[1] + row%8*q_strides[2] + d;
            query[w] = float4(*((device const bfloat4*)(q+qi))) * 0.08838834764831844f;
            peak[w] = -INFINITY;
            accum[w] = float4(0.f);
            denom[w] = 0;
        }
        uint ki = head*k_strides[1]+d;
        uint vi = head*v_strides[1]+d;
        for (uint j = block; j < prefix+8; j += B) {
            bool shared = j <= prefix;
            float4 key, val;
            if (shared) {
                key = float4(*((device const bfloat4*)(k+ki+j*k_strides[2])));
                val = float4(*((device const bfloat4*)(v+vi+j*v_strides[2])));
            }
            #pragma clang loop unroll(full)
            for (uint w = 0; w < 4; w++) {
                uint node = (first+w)%8;
                if (!shared) {
                    if (j-prefix > depth[node]) continue;
                    uint p = prefix + paths[node*8+j-prefix];
                    key = float4(*((device const bfloat4*)(k+ki+p*k_strides[2])));
                    val = float4(*((device const bfloat4*)(v+vi+p*v_strides[2])));
                }
                float dotp = 0;
                for (uint z = 0; z < 4; z++) dotp += query[w][z]*key[z];
                float score = simd_sum(dotp);
                float hi = max(score,peak[w]);
                float old = fast::exp(peak[w]-hi), add = fast::exp(score-hi);
                denom[w] = denom[w]*old + add;
                accum[w] = accum[w]*old + val*add;
                peak[w] = hi;
            }
        }
        for (uint w = 0; w < 4; w++) {
            uint index = (first+w)*B+block;
            *((device bfloat4*)(partial+index*128+d)) = bfloat4(accum[w]);
            if (lane == 0) ((device float2*)stats)[index] = float2(peak[w],denom[w]);
        }
        """,
    )


@lru_cache(None)
def _merge():
    return mx.fast.metal_kernel(
        name="solospec_tree_merge",
        input_names=["partial", "stats"],
        output_names=["out"],
        source="""
        uint lane = thread_index_in_simdgroup;
        uint group = simdgroup_index_in_threadgroup;
        uint row = threadgroup_position_in_grid.x;
        uint d = group*4, start = row*B+lane;
        float peak = -INFINITY;
        for (uint i = 0; i < B; i += 32) peak = max(peak,stats[2*(start+i)]);
        peak = simd_max(peak);
        float denom = 0;
        float4 accum = 0;
        for (uint i = 0; i < B; i += 32) {
            float w = fast::exp(stats[2*(start+i)]-peak);
            denom += stats[2*(start+i)+1]*w;
            uint pos = (start+i)*128+d;
            accum += w*float4(*((device const bfloat4*)(partial+pos)));
        }
        float4 result = simd_sum(accum)/simd_sum(denom);
        if (lane == 0) *((device bfloat4*)(out+row*128+d)) = bfloat4(result);
        """,
    )


def _blocks(arch, length):
    # MLX 0.32/0.33 sdpa_vector dispatch for one query, GQA ratio two.
    if arch == "s":
        return 64 if length >= 1024 else 0
    if arch == "d":
        return 256 if length > 8192 else (128 if length >= 1024 else 0)
    return 32 if length >= 4096 else 0


class TreeAttention:
    """One dispatch decision per tree, shared across all decoder layers."""

    def __init__(self, start, depth, paths):
        if depth.shape != (8,) or paths.shape != (8, 8):
            raise ValueError("Expected depths and paths for eight SoloSpec nodes.")
        self.start = start
        self.depth = depth
        self.paths = paths
        self.positions = start + depth
        arch = mx.device_info()["architecture"][-1]
        self.blocks = _blocks(arch, start + 1)
        self.indices = None
        # At a dispatch boundary, siblings may even need different numbers
        # of partials. Defer to singleton SDPA with each real ancestor path.
        if (
            self.blocks != _blocks(arch, start + 8)
            or os.getenv("MLX_SDPA_BLOCKS")
            or not mx.__version__.startswith(("0.32.", "0.33."))
        ):
            self.indices = [
                start + paths[i, : d + 1] for i, d in enumerate(depth.tolist())
            ]

    def __call__(self, q, k, v):
        if self.indices is not None:

            def gather(t, index):
                return mx.concatenate(
                    [t[:, :, : self.start], mx.take(t, index, axis=2)], axis=2
                )

            return mx.concatenate(
                [
                    mx.fast.scaled_dot_product_attention(
                        q[:, :, i : i + 1],
                        gather(k, idx),
                        gather(v, idx),
                        scale=128**-0.5,
                    )
                    for i, idx in enumerate(self.indices)
                ],
                axis=2,
            )
        rows = q.shape[1] * 8
        inputs = [q, k, v, self.paths, self.depth]
        if not self.blocks:
            return _vector()(
                inputs=inputs,
                grid=(rows * 1024, 1, 1),
                threadgroup=(1024, 1, 1),
                output_shapes=[q.shape],
                output_dtypes=[mx.bfloat16],
            )[0]
        b = self.blocks
        temp = _partials()(
            inputs=inputs,
            grid=(rows * b * 8, 1, 1),
            threadgroup=(32, 1, 1),
            template=[("B", b)],
            output_shapes=[(rows, b, 128), (rows, b, 2)],
            output_dtypes=[mx.bfloat16, mx.float32],
        )
        return _merge()(
            inputs=temp,
            grid=(rows * 1024, 1, 1),
            threadgroup=(1024, 1, 1),
            template=[("B", b)],
            output_shapes=[q.shape],
            output_dtypes=[mx.bfloat16],
        )[0]
