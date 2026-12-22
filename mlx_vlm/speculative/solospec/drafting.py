"""Shared SoloSpec block embeddings and prediction carry."""

import mlx.core as mx


def _soft_embeddings(embed, scores, mask_id, top_k, *, fast):
    if top_k == 8 and fast:
        from ..ops.solospec import top8

        ids = top8(scores)
    else:
        ids = mx.argpartition(-scores.astype(mx.float32), kth=top_k - 1, axis=-1)[
            ..., :top_k
        ]
    selected = mx.take_along_axis(scores, ids, axis=-1).astype(mx.float32)
    weights = mx.softmax(mx.where(ids == mask_id, -float("inf"), selected), axis=-1)
    # If the only candidate was the mask, keep its ordinary embedding.
    if top_k == 1:
        weights = mx.ones_like(selected)
    vectors = embed(ids)
    return (vectors * weights[..., None].astype(vectors.dtype)).sum(axis=-2)


def draft_embeddings(embed, block, mask_id, *, verifier=None, kept=0, top_k=0):
    """Replace only the overlapping suffix with expected token embeddings."""
    if verifier is None or not top_k or kept >= verifier.shape[1] - 1:
        return embed(block)
    # New row j corresponds to old verifier row kept + j - 1. Never carry
    # the final bonus prediction past the old block.
    scores = verifier[:, kept:-1, :]
    soft = _soft_embeddings(
        embed, scores, mask_id, top_k, fast=verifier.shape[1] < block.shape[1]
    )
    # Leave the rest of the trained bidirectional block masked, even when
    # the verifier checked only the first few rows.
    tail = block[:, 1 + soft.shape[1] :]
    return mx.concatenate([embed(block[:, :1]), soft, embed(tail)], axis=1)


class SoloSpecBlock:
    """Live state after prefill. Only verified tokens advance the shared prefix."""

    def __init__(self, backend, settings, cache, pending, max_tokens):
        self.backend = backend
        self.cache = cache
        self.pending = pending
        self.width = settings["block_size"]
        self.mask_id = settings["mask_token_id"]
        self.top_k = settings["carry_top_k"]
        if not 0 <= self.top_k <= backend.vocab_size:
            raise ValueError(
                "carry_top_k must be between zero and the vocabulary size."
            )
        self.remaining = max_tokens
        self._set_block()

    def _set_block(self, verifier=None, kept=0):
        masks = mx.full((1, self.width - 1), self.mask_id, dtype=self.pending.dtype)
        self.block = mx.concatenate([self.pending, masks], axis=1)
        self.embeddings = draft_embeddings(
            self.backend.embed_tokens,
            self.block,
            self.mask_id,
            verifier=verifier,
            kept=kept,
            top_k=self.top_k,
        )
