"""Private draft state and reversible LiteTree commits for hybrid Qwen3.5."""

from ...speculative.cache_state import start_speculative_cache
from ...speculative.solospec.cache import DenseCache, DenseTreeTransaction
from ..cache import ArraysCache, StaticPrefixKVCache


class _TreeState:
    """One causal convolution window and recurrent state per proposed node."""

    def __init__(self, layer):
        self.layer = layer
        self.windows = self.states = None

    def select(self, node):
        return [self.windows[node : node + 1], self.states[node : node + 1]]


class _HybridTreeTransaction(DenseTreeTransaction):
    def __init__(self, cache, length):
        kv = [c for c in cache if not isinstance(c, ArraysCache)]
        super().__init__(DenseCache, kv, length)
        self.cache = [_TreeState(c) if isinstance(c, ArraysCache) else c for c in cache]
        self.recurrent = [c for c in self.cache if isinstance(c, _TreeState)]

    def commit_path(self, path):
        # Cache slots are indexed by node, not depth. Keep the original states
        # untouched until verification and KV compaction have both succeeded.
        selected = [c.select(path[-1]) for c in self.recurrent]
        super().commit_path(path)
        for c, state in zip(self.recurrent, selected):
            c.layer.state = state
        self.path = path

    def trim(self, count):
        super().trim(count)
        # The pending root was already streamed before this round.
        node = self.path[-count - 1]
        for c in self.recurrent:
            c.layer.state = c.select(node)


class HybridCache(DenseCache):
    """The online teacher verifies a sequence. Inference verifies a tree."""

    transaction = staticmethod(start_speculative_cache)
    tree_transaction = _HybridTreeTransaction

    def __init__(self, layers):
        self.linear = tuple(layer.is_linear for layer in layers)
        if not any(self.linear) or all(self.linear):
            raise ValueError(
                "SoloSpec requires both Qwen3.5 recurrent and full-attention layers."
            )
        self.first_attention = self.linear.index(False)
        gdn = layers[self.linear.index(True)].linear_attn
        self.window_shape = (1, gdn.conv_kernel_size - 1, gdn.conv_dim)
        self.state_shape = (1, gdn.num_v_heads, gdn.head_v_dim, gdn.head_k_dim)

    def offset(self, cache):
        return cache[self.first_attention].offset

    def validate(self, cache):
        if len(cache) != len(self.linear):
            raise ValueError("Expected a cache for every Qwen3.5 layer.")
        kv = [c for linear, c in zip(self.linear, cache) if not linear]
        DenseCache.validate(kv)
        offset = kv[0].offset
        if any(c.offset != offset or getattr(c, "read_only", False) for c in kv):
            raise ValueError(
                "Expected writable Qwen3.5 attention caches with matching offsets."
            )
        for linear, c in zip(self.linear, cache):
            if not linear:
                continue
            if (
                type(c) is not ArraysCache
                or len(c.state) != 2
                or c.batch_size != 1
                or c.lengths is not None
                or c.left_padding is not None
                or c.is_speculating
            ):
                raise ValueError(
                    "SoloSpec requires an unpadded Qwen3.5 recurrent cache."
                )
            conv, recurrent = c.state
            if offset:
                if (
                    conv is None
                    or recurrent is None
                    or conv.shape != self.window_shape
                    or recurrent.shape != self.state_shape
                ):
                    raise ValueError("Incompatible Qwen3.5 recurrent state.")
            elif conv is not None or recurrent is not None:
                raise ValueError(
                    "Expected empty recurrent state for an empty Qwen3.5 prefix."
                )

    def for_training(self, layers, capacity):
        return [
            ArraysCache(size=2) if linear else StaticPrefixKVCache(capacity)
            for linear in self.linear
        ]

    @staticmethod
    def draft_layer(layer):
        if not isinstance(layer, ArraysCache):
            return DenseCache.draft_layer(layer)
        # Updates replace both slots. A private list can share the immutable
        # convolution and recurrent tensors with the causal prefix.
        view = ArraysCache(size=2)
        view.state = list(layer.state)
        return view
