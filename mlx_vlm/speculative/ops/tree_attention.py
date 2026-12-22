"""Grouped-query attention over eight tree nodes in serial-token reduction order.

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
        uint head = row/8, node = row%8, d = lane*(D/32);
        uint prefix = k_shape[2]-8, total = prefix+1+depth[node];
        uint qi = head*q_strides[1] + node*q_strides[2] + d;
        constexpr uint C = D / 128;
        constexpr float scale = D == 128 ? 0.08838834764831844f : 0.0625f;
        float4 query[C], sum[C];
        for (uint c = 0; c < C; ++c) {
            query[c] = float4(*((device const bfloat4*)(q+qi+4*c))) * scale;
            sum[c] = float4(0.f);
        }
        float peak = -3.402823466e38f, mass = 0.0f;
        for (uint j = part; j < total; j += 32) {
            uint p = j < prefix ? j : prefix + paths[node*8+j-prefix];
            uint ki = (head/G)*k_strides[1] + p*k_strides[2] + d;
            uint vi = (head/G)*v_strides[1] + p*v_strides[2] + d;
            float r = 0.f;
            for (uint c = 0; c < C; ++c) {
                float4 key = float4(*((device const bfloat4*)(k+ki+4*c)));
                for (uint z = 0; z < 4; z++) r += key[z]*query[c][z];
            }
            float score = simd_sum(r);
            float hi = max(peak,score);
            float old = fast::exp(peak-hi), add = fast::exp(score-hi);
            for (uint c = 0; c < C; ++c) {
                float4 val = float4(*((device const bfloat4*)(v+vi+4*c)));
                sum[c] = sum[c]*old + val*add;
            }
            mass = mass*old + add;
            peak = hi;
        }
        threadgroup float2 stats[32];
        threadgroup float4 transpose[1024];
        if (lane == 0) stats[part] = float2(peak,mass);
        // Reuse the 16 KiB tile for the second half of a 256-wide head.
        for (uint c = 0; c < C; ++c) {
            if (c) threadgroup_barrier(mem_flags::mem_threadgroup);
            transpose[lane*32+part] = sum[c];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float2 info = stats[lane];
            float w = fast::exp(info.x-simd_max(info.x));
            float den = simd_sum(info.y*w);
            float4 answer = simd_sum(transpose[part*32+lane]*w)/den;
            if (lane == 0) *((device bfloat4*)(out+row*D+part*(D/32)+4*c)) = bfloat4(answer);
        }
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
        uint head = first/(8*G), d = lane*(D/32);
        uint prefix = k_shape[2]-8;
        constexpr uint C = D / 128;
        constexpr float scale = D == 128 ? 0.08838834764831844f : 0.0625f;
        float4 query[4][C], accum[4][C];
        float denom[4], peak[4];
        #pragma clang loop unroll(full)
        for (uint w = 0; w < 4; w++) {
            uint row = first+w;
            uint qi = row/8*q_strides[1] + row%8*q_strides[2] + d;
            peak[w] = -INFINITY;
            denom[w] = 0;
            for (uint c = 0; c < C; ++c) {
                query[w][c] = float4(*((device const bfloat4*)(q+qi+c*4))) * scale;
                accum[w][c] = float4(0.f);
            }
        }
        uint ki = head*k_strides[1]+d;
        uint vi = head*v_strides[1]+d;
        for (uint j = block; j < prefix+8; j += B) {
            bool shared = j <= prefix;
            float4 key[C], val[C];
            if (shared) {
                for (uint c = 0; c < C; ++c) {
                    key[c] = float4(*((device const bfloat4*)(k+ki+j*k_strides[2]+c*4)));
                    val[c] = float4(*((device const bfloat4*)(v+vi+j*v_strides[2]+c*4)));
                }
            }
            #pragma clang loop unroll(full)
            for (uint w = 0; w < 4; w++) {
                uint node = (first+w)%8;
                if (!shared) {
                    if (j-prefix > depth[node]) continue;
                    uint p = prefix + paths[node*8+j-prefix];
                    for (uint c = 0; c < C; ++c) {
                        key[c] = float4(*((device const bfloat4*)(k+ki+p*k_strides[2]+c*4)));
                        val[c] = float4(*((device const bfloat4*)(v+vi+p*v_strides[2]+c*4)));
                    }
                }
                float dotp = 0;
                for (uint c = 0; c < C; ++c) {
                    for (uint z = 0; z < 4; z++) dotp += query[w][c][z]*key[c][z];
                }
                float score = simd_sum(dotp);
                float hi = max(score,peak[w]);
                float old = fast::exp(peak[w]-hi), add = fast::exp(score-hi);
                denom[w] = denom[w]*old + add;
                for (uint c = 0; c < C; ++c) accum[w][c] = accum[w][c]*old + val[c]*add;
                peak[w] = hi;
            }
        }
        for (uint w = 0; w < 4; w++) {
            uint index = (first+w)*B+block;
            for (uint c = 0; c < C; ++c) {
                *((device bfloat4*)(partial+index*D+d+c*4)) = bfloat4(accum[w][c]);
            }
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
        uint d = group*(D/32), start = row*B+lane;
        float peak = -INFINITY;
        for (uint i = 0; i < B; i += 32) peak = max(peak,stats[2*(start+i)]);
        peak = simd_max(peak);
        float denom = 0;
        constexpr uint C = D / 128;
        float4 accum[C];
        for (uint c = 0; c < C; ++c) accum[c] = float4(0.f);
        for (uint i = 0; i < B; i += 32) {
            float w = fast::exp(stats[2*(start+i)]-peak);
            denom += stats[2*(start+i)+1]*w;
            uint pos = (start+i)*D+d;
            for (uint c = 0; c < C; ++c) {
                accum[c] += w*float4(*((device const bfloat4*)(partial+pos+c*4)));
            }
        }
        for (uint c = 0; c < C; ++c) {
            float4 result = simd_sum(accum[c])/simd_sum(denom);
            if (lane == 0) *((device bfloat4*)(out+row*D+d+c*4)) = bfloat4(result);
        }
        """,
    )


def _blocks(arch, length, group):
    # MLX 0.32/0.33 sdpa_vector dispatch for one query, GQA ratio two or four.
    if arch == "s":
        return 64 if length >= 1024 else 0
    if arch == "d":
        return 256 if group == 2 and length > 8192 else (128 if length >= 1024 else 0)
    return (64 if group == 4 else 32) if length >= 4096 else 0


class TreeAttention:
    """One dispatch decision per tree, shared across all decoder layers."""

    def __init__(self, start, depth, paths, *, head_dim=128, group=2):
        if (head_dim, group) not in ((128, 2), (256, 4)):
            raise ValueError("Unsupported SoloSpec tree attention layout.")
        self.head_dim = head_dim
        self.group = group
        if depth.shape != (8,) or paths.shape != (8, 8):
            raise ValueError("Expected depths and paths for eight SoloSpec nodes.")
        self.start = start
        self.depth = depth
        self.paths = paths
        self.positions = start + depth
        architecture = mx.device_info()["architecture"]
        arch = architecture[-1]
        self.blocks = _blocks(arch, start + 1, group)
        self.indices = None
        # At a dispatch boundary, siblings may even need different numbers
        # of partials. Defer to singleton SDPA with each real ancestor path.
        if (
            self.blocks != _blocks(arch, start + 8, group)
            # Some M2 Ultra D=256 pipelines cannot launch 1024 threads.
            or (head_dim == 256 and architecture.endswith("g14d"))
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
                        scale=self.head_dim**-0.5,
                    )
                    for i, idx in enumerate(self.indices)
                ],
                axis=2,
            )
        layout = [("D", self.head_dim), ("G", self.group)]
        rows = q.shape[1] * 8
        inputs = [q, k, v, self.paths, self.depth]
        if not self.blocks:
            return _vector()(
                inputs=inputs,
                template=layout,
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
            template=[("B", b), *layout],
            output_shapes=[(rows, b, self.head_dim), (rows, b, 2)],
            output_dtypes=[mx.bfloat16, mx.float32],
        )
        return _merge()(
            inputs=temp,
            grid=(rows * 1024, 1, 1),
            threadgroup=(1024, 1, 1),
            template=[("B", b), *layout],
            output_shapes=[q.shape],
            output_dtypes=[mx.bfloat16],
        )[0]
