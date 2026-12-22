"""Stable top-k and best-first tree expansion for SoloSpec on Metal."""

from functools import lru_cache

import mlx.core as mx

# The tree expansion kernel and the exact verifier share an eight-node layout.
VERIFY_WIDTH = 8


@lru_cache(maxsize=2)
def _reduction(first):
    # Each SIMD group reduces one tile. Further passes only revisit winners.
    # Prefer lower token IDs on ties, including ties across tile boundaries.
    source = """
        uint group = thread_position_in_grid.x / 32;
        uint lane = thread_index_in_simdgroup;
        uint row = group / G;
        uint start = (group % G) * T * 32;
        float scores[T];
        uint ids[T];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < T; j++) {
            uint pos = start + j * 32 + lane;
            uint col = pos < S ? READ_POS : V;
            ids[j] = col;
            scores[j] = col < V ? float(x[row * V + col]) : -INFINITY;
            if (isnan(scores[j])) scores[j] = -INFINITY;
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < K; i++) {
            float best = -INFINITY;
            uint candidate = V;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < T; j++) {
                if (scores[j] > best || (scores[j] == best && ids[j] < candidate)) {
                    best = scores[j];
                    candidate = ids[j];
                }
            }
            float maximum = simd_max(best);
            uint id = simd_min(maximum == best ? candidate : uint(V));
            if (lane == 0) out[group * K + i] = id;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < T; j++) {
                if (ids[j] == id) {
                    scores[j] = -INFINITY;
                    ids[j] = V;
                }
            }
        }
    """
    return mx.fast.metal_kernel(
        name="solospec_topk_" + str(int(first)),
        input_names=["x"] if first else ["x", "idx"],
        output_names=["out"],
        source=source.replace("READ_POS", "pos" if first else "idx[row * S + pos]"),
    )


def top8(scores):
    return top_indices(scores, 8)


def top_indices(scores, k):
    """Descending score order with lower IDs first on ties."""
    if k not in (8, 20) or scores.shape[-1] < k:
        raise ValueError(
            "SoloSpec top-k requires 8 or 20 entries within the vocabulary."
        )
    vocab = size = scores.shape[-1]
    rows = scores.size // vocab
    indices = None
    while True:
        per_lane = 8 if size > 512 else (size + 31) // 32
        tile = 32 * per_lane
        groups = (size + tile - 1) // tile
        first = indices is None
        indices = _reduction(first)(
            inputs=[scores] if first else [scores, indices],
            template=[
                ("T", per_lane),
                ("V", vocab),
                ("G", groups),
                ("S", size),
                ("K", k),
            ],
            grid=(32 * groups * rows, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(*scores.shape[:-1], groups * k)],
            output_dtypes=[mx.uint32],
        )[0]
        if groups == 1:
            return indices
        size = groups * k


@lru_cache(None)
def _tree_kernel():
    # Each lane keeps the outstanding edges of one candidate rank. At
    # iteration i the last winner becomes a parent. Merge its children
    # with the frontier, expanding the best cumulative path first.
    return mx.fast.metal_kernel(
        name="solospec_tree",
        input_names=["root", "tokens", "logp"],
        output_names=["proposal", "depths", "ancestors", "parents"],
        source="""
        uint lane = thread_index_in_simdgroup;
        float available[7];
        uint depth[8] = {0};
        uint rank = 0;
        float cost = 0;
        if (lane == 0) {
            proposal[0] = root[0];
            depths[0] = 0;
            parents[0] = -1;
            for (uint i = 0; i < 64; i++) ancestors[i] = 0;
        }
        for (uint i = 0; i < 7; i++) {
            float score = lane < K ? logp[(depth[i]*K + rank)*K + lane] : 0;
            // Keep even a degenerate logit row from selecting an invalid lane.
            available[i] = lane < K ? cost + (isfinite(score) ? max(score,-1e20f) : -1e20f) : -INFINITY;
            float best = -INFINITY;
            uint source = 0;
            for (uint p = 0; p <= i; p++) {
                if (available[p] > best) {
                    best = available[p];
                    source = p;
                }
            }
            cost = simd_max(best);
            uint index = simd_min(best == cost ? source*K + lane : 0xffffffffu);
            uint parent = index / K;
            rank = index % K;
            if (lane == rank) available[parent] = -INFINITY;
            depth[i+1] = depth[parent] + 1;
            if (lane == 0) {
                proposal[i+1] = tokens[depth[parent]*K + rank];
                depths[i+1] = depth[i+1];
                parents[i+1] = parent;
                for (uint j = 0; j <= depth[parent]; j++)
                    ancestors[(i+1)*8+j] = ancestors[parent*8+j];
                ancestors[(i+1)*8+depth[i+1]] = i+1;
            }
        }
        """,
    )


def grow_tree(pending, ids, scores):
    """Return tokens, logical depth, ancestor paths and parent indices."""
    k = ids.shape[-1]
    if (
        pending.size != 1
        or not 1 <= k <= 32
        or ids.shape != (VERIFY_WIDTH - 1, k)
        or scores.shape != (VERIFY_WIDTH - 1, k, k)
    ):
        raise ValueError(
            "Expected one pending token and seven levels of SoloSpec candidates."
        )
    return _tree_kernel()(
        inputs=[pending, ids, scores],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        template=[("K", k)],
        output_shapes=[
            (1, VERIFY_WIDTH),
            (VERIFY_WIDTH,),
            (VERIFY_WIDTH, VERIFY_WIDTH),
            (VERIFY_WIDTH,),
        ],
        output_dtypes=[mx.uint32, mx.int32, mx.int32, mx.int32],
    )
