"""SoloSpec cache operations for dense, append-only KV layers."""

import mlx.core as mx

from ...models.cache import KVCache, StaticPrefixKVCache


class _DraftPrefix(StaticPrefixKVCache):
    """The prefix is already causal and unpadded. Only the new queries see the whole block."""

    @classmethod
    def from_prefix(cls, other):
        # Inference supplies ordinary KVCache layers, training supplies static ones.
        view = cls(other.offset, read_only=True)
        view.keys, view.values, view.offset = other.keys, other.values, other.offset
        return view

    def make_mask(self, N, **kwargs):
        return None


class _DenseTransaction:
    """Rollback for one unpadded sequence with append-only KV layers."""

    def __init__(self, cache, length):
        self.positions = [(layer, layer.offset) for layer in cache]
        self.length = length

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.positions is not None:
            self.commit(0)

    def commit(self, count):
        if self.positions is None:
            raise RuntimeError("SoloSpec cache transaction is no longer active.")
        if not 0 <= count <= self.length:
            raise ValueError(f"Commit length must be between 0 and {self.length}.")
        # A failed forward may have appended to only some of the layers.
        for layer, start in self.positions:
            discard = layer.offset - start - count
            if discard > 0:
                layer.trim(discard)
        self.positions = None


class DenseTreeTransaction(_DenseTransaction):
    """Commit an arbitrary tree path and allow the caller to stop mid-path."""

    def __init__(self, ops, cache, length):
        super().__init__(cache, length)
        self.ops = ops
        self.kv = self.cache = cache
        self.start = ops.offset(cache)

    def commit_path(self, path):
        self.ops.compact_path(self.kv, self.start, path)
        self.commit(len(path))

    def trim(self, count):
        self.ops.trim(self.kv, count)


class DenseCache:
    """Default cache policy for models with one full KV cache per layer."""

    transaction = _DenseTransaction

    @classmethod
    def tree_transaction(cls, cache, length):
        return DenseTreeTransaction(cls, cache, length)

    @staticmethod
    def validate(cache):
        if any(type(c) not in (KVCache, StaticPrefixKVCache) for c in cache):
            raise ValueError("SoloSpec requires a full, unquantized prompt cache.")

    @staticmethod
    def for_training(layers, capacity):
        return [StaticPrefixKVCache(capacity) for _ in range(layers)]

    draft_layer = staticmethod(_DraftPrefix.from_prefix)

    @classmethod
    def draft_prefix(cls, cache):
        return [cls.draft_layer(c) for c in cache]

    @staticmethod
    def offset(cache):
        return cache[0].offset

    @staticmethod
    def trim(cache, count):
        for layer in cache:
            layer.trim(count)

    @staticmethod
    def compact_path(cache, start, path):
        """Move accepted noncontiguous rows in front of rejected siblings.

        The surrounding cache transaction trims all remaining rows on commit.
        Gather before writing because a child can replace one of its ancestors.
        """
        if path[-1] == len(path) - 1:
            return
        index = mx.array(path) + start
        for layer in cache:
            for arr in (layer.keys, layer.values):
                arr[:, :, start : start + len(path)] = mx.take(arr, index, axis=2)
