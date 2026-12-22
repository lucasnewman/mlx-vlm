"""Online supervision for the attention adapter, before LiteTree fitting."""

import mlx.core as mx

from mlx_vlm.speculative.solospec.backend import get_backend
from mlx_vlm.speculative.solospec.drafting import SoloSpecBlock


def _is_eos(tokens, eos_ids):
    return mx.any(tokens[..., None] == eos_ids, axis=-1)


def block_decisions(proposal, greedy, remaining, eos_ids):
    """Return committed input length, supervision mask, next pending token and stop flag.

    Both inputs include B rows. The first proposal is pending, while the last
    verifier prediction can only be a bonus. EOS is supervised but never cached.
    """
    positions = mx.arange(proposal.shape[1])
    matches = proposal[:, 1:] == greedy[:, :-1]
    accepted = mx.cumprod(matches.astype(mx.int32), axis=1).sum(axis=1, keepdims=True)
    bonus = mx.take_along_axis(greedy, accepted, axis=1)
    first_eos = mx.min(
        mx.where(_is_eos(proposal, eos_ids), positions, proposal.shape[1]),
        axis=1,
        keepdims=True,
    )
    verified = accepted + 1
    kept = mx.minimum(mx.minimum(verified, first_eos), remaining)
    active = (positions > 0) & (positions <= kept) & (positions < remaining)
    done = (kept < verified) | (kept == remaining) | _is_eos(bonus, eos_ids)
    return kept, active, bonus, done


class SoloSpecRollout(SoloSpecBlock):
    """Build supervision from the frozen target using a switchable LoRA."""

    def __init__(self, model, inputs, eos_ids, *, max_tokens, backend=None):
        settings = model._vlm_adapter_config["solospec"]
        if backend is None:
            backend = get_backend(model)
        ids = inputs["input_ids"]
        if ids.ndim != 1 or ids.size < 1:
            raise ValueError("SoloSpec requires a non-empty 1D prompt.")
        if "attention_mask" in inputs and not mx.all(inputs["attention_mask"]).item():
            raise ValueError("SoloSpec prepared prompts must be unpadded.")
        if inputs.get("pixel_values") is not None:
            raise ValueError("SoloSpec requires text prompts.")
        ids = ids[None, :]
        capacity = ids.size + max_tokens + settings["block_size"]
        cache = backend.cache.for_training(backend.num_layers, capacity)
        logits = backend.forward(ids, cache)
        pending = mx.argmax(logits[:, -1:], axis=-1)
        super().__init__(backend, settings, cache, pending, max_tokens)
        self.eos_ids = mx.array(eos_ids, dtype=mx.int32)
        self.done = _is_eos(pending, self.eos_ids).item()

    def draft(self, model):
        prefix = self.backend.cache.draft_prefix(self.cache)
        mode = model._solospec_draft
        token = mode.set(True)
        try:
            logits = self.backend.forward(
                self.block, prefix, embeddings=self.embeddings
            )
        finally:
            mode.reset(token)
        logits[..., self.mask_id] = -1e4
        proposed = mx.argmax(mx.stop_gradient(logits[:, 1:]), axis=-1)
        return logits, mx.concatenate([self.pending, proposed], axis=1)

    def verify(self, proposal):
        verifier = mx.stop_gradient(self.backend.forward(proposal, self.cache))
        greedy = mx.argmax(verifier, axis=-1)
        kept, active, bonus, done = block_decisions(
            proposal, greedy, self.remaining, self.eos_ids
        )
        return verifier, active, (kept, bonus, done)

    def advance(self, transaction, verifier, decisions):
        kept, bonus, done = decisions
        mx.eval(kept, done, bonus)
        count = kept.item()
        transaction.commit(count)
        self.remaining -= count
        self.pending = bonus
        self.done = done.item()
        if not self.done and self.remaining > 1:
            self._set_block(verifier, count)
        return count
