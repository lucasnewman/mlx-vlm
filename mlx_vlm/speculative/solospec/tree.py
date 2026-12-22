"""Exact two-pass SoloSpec with an eight-node best-first proposal tree."""

import mlx.core as mx

from ..ops.solospec import VERIFY_WIDTH, grow_tree, top_indices
from .drafting import SoloSpecBlock
from .litetree import CANDIDATES


def accepted_path(proposal, parents, target, remaining):
    """Follow only children selected by the target, in topological order."""
    path = [0]
    for node in range(1, len(parents)):
        if len(path) >= remaining:
            break
        parent = parents[node]
        if parent == path[-1] and proposal[node] == target[parent]:
            path.append(node)
    return path


def hedge_scores(scores, logq, noise, *, weight, temperature, top_k, top_p):
    """Mix the original edge probabilities with the noise-tilted nucleus.

    The drafter defines one nucleus per depth. All parents at that depth
    reuse the same noise for a given token, even with different edge scores.
    """
    q = logq / temperature
    if 0 < top_k < logq.shape[-1]:
        q = mx.where(mx.arange(q.shape[-1]) < top_k, q, -float("inf"))
    keep = mx.isfinite(q)
    if 0 < top_p < 1:
        # Candidate columns are already sorted by the draft logit.
        mass = mx.cumsum(mx.softmax(q, axis=-1), axis=-1, inclusive=False)
        keep = keep & (mass < top_p)
    tilted = mx.where(keep[:, None, :], scores + noise[:, None, :], -float("inf"))
    return mx.log(
        (1 - weight) * mx.softmax(scores, axis=-1)
        + weight * mx.softmax(tilted, axis=-1)
    )


class TreeBlock(SoloSpecBlock):
    def propose(self, drafter, *, sampler=None, keys=None):
        hidden, logits = self.backend.draft(
            drafter.decoder, self.block, self.embeddings, self.cache
        )
        logits[:, self.mask_id] = -float("inf")
        ids = top_indices(logits, CANDIDATES)
        logq = mx.take_along_axis(logits, ids, axis=-1).astype(mx.float32)
        logq = logq - mx.logsumexp(logits.astype(mx.float32), axis=-1, keepdims=True)
        features = (ids, logq, hidden)
        scores = drafter.head(self.backend.embed_tokens, *features)
        if sampler is not None and drafter.hedge:
            # Match categorical's vocabulary-wide Gumbel draw before
            # gathering the candidate IDs. Only one block is live at a time.
            noise = mx.vmap(lambda k: mx.random.gumbel((logits.shape[-1],), key=k))(
                keys[:-1]
            )
            scores = hedge_scores(
                scores,
                logq,
                mx.take_along_axis(noise, ids, axis=-1),
                weight=drafter.hedge,
                temperature=sampler.temperature,
                top_k=sampler.top_k,
                top_p=sampler.top_p,
            )
        return grow_tree(self.pending, ids, scores), features

    def step(self, drafter, *, sampler, position):
        proposed = min(self.remaining, VERIFY_WIDTH) - 1
        keys = (
            sampler.keys_for_range(position, VERIFY_WIDTH)
            if sampler is not None
            else None
        )
        (proposal, depth, paths, parents), features = self.propose(
            drafter, sampler=sampler, keys=keys
        )
        mx.async_eval(proposal, depth, paths, parents)
        cache_ops = self.backend.cache
        start = cache_ops.offset(self.cache)
        with cache_ops.transaction(self.cache, VERIFY_WIDTH) as txn:
            logits = self.backend.verify_tree(proposal, depth, paths, self.cache)
            if drafter.record_tree is not None:
                drafter.record_tree(
                    *features, proposal[0], depth, paths, parents, logits
                )
            # Normalize exactly as the serial target does, including BF16 ties.
            scores = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            if sampler is None:
                target = mx.argmax(scores, axis=-1)
            else:
                # Siblings predict the same output position. Rejected
                # branches consume no draws from subsequent rounds.
                target = sampler.sample_with_keys(scores, keys[depth])
            mx.eval(target, proposal, parents, depth)
            tokens = proposal.tolist()[0]
            path = accepted_path(
                tokens, parents.tolist(), target.tolist(), self.remaining
            )
            count = len(path)
            cache_ops.compact_path(self.cache, start, path)
            txn.commit(count)
        self.remaining -= count
        self.pending = target[path[-1] : path[-1] + 1].reshape(1, 1)
        if self.remaining > 1:
            # At each depth the first expanded node has the highest path
            # score. Its distribution can condition the next draft, but
            # its KV rows never survive unless the target accepted them.
            route = path.copy()
            for node, level in enumerate(depth.tolist()):
                if level == len(route):
                    route.append(node)
            self._set_block(logits[mx.array(route)][None], count)
        return [tokens[i] for i in path], count, proposed
