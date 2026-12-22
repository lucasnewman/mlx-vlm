"""Bind an adapter and LiteTree head to a target once, then stream verified paths."""

from types import SimpleNamespace
from weakref import ref

import mlx.core as mx

from ..common import _record_speculative_round
from ..solospec.adapter import read_solospec_checkpoint, validate_solospec_checkpoint
from ..solospec.backend import get_backend
from ..solospec.litetree import CANDIDATES, LiteTreeHead
from ..solospec.tree import TreeBlock


class SoloSpecDrafter:
    """A single-prompt drafter bound to one target model."""

    def __init__(self, path, *, draft_bits=None, train_head=False):
        if draft_bits not in (None, 4):
            raise ValueError("SoloSpec draft_bits must be 4 or None.")
        self.draft_bits = draft_bits
        self.path, self.metadata, self._factors, head = read_solospec_checkpoint(path)
        self.settings = self.metadata["solospec"]
        self.config = SimpleNamespace(
            model_type="solospec", block_size=self.settings["block_size"]
        )
        hidden_size = self.settings["base"]["hidden_size"]
        if train_head:
            self.head = LiteTreeHead(hidden_size)
        elif head:
            self.head = LiteTreeHead.from_weights(head, hidden_size)
        else:
            raise ValueError(
                f"SoloSpec adapter {self.path} has no LiteTree head. "
                "Fit one with python -m mlx_vlm.trainer.vlm.solospec.train_litetree."
            )
        self.record_tree = None
        self._target = None
        self.accept_lens = []
        self.draft_lens = []

    def validate_target_compatibility(self, target):
        if self._target is not None:
            if self._target() is not target:
                raise ValueError(
                    "This SoloSpec drafter is bound to a different target."
                )
            return
        backend = get_backend(target)
        validate_solospec_checkpoint(target, backend, self.metadata, self._factors)
        backend.validate_target()
        if backend.vocab_size <= CANDIDATES:
            raise ValueError(
                f"SoloSpec requires at least {CANDIDATES} non-mask tokens."
            )
        self.decoder = backend.build_draft_decoder(
            self._factors, self.metadata["lora_parameters"], bits=self.draft_bits
        )
        self._factors = None
        self.backend = backend
        self._target = ref(target)

    def validate_request(self, input_ids, mask, cache, block_size):
        if input_ids.shape[0] != 1 or (mask is not None and not mx.all(mask).item()):
            raise ValueError("SoloSpec requires one unpadded prompt.")
        if block_size is not None and block_size != self.config.block_size:
            raise ValueError("SoloSpec requires the trained block size.")
        self.backend.cache.validate(cache)

    def rounds(self, model, cache, first_token, logprobs, max_tokens, *, sampler=None):
        self.accept_lens = []
        self.draft_lens = []
        if max_tokens <= 0:
            return
        yield first_token.item(), logprobs
        if max_tokens == 1:
            return
        state = TreeBlock(
            self.backend, self.settings, cache, first_token.reshape(1, 1), max_tokens
        )
        while state.remaining > 1:
            # The pending root already has a draw. Children start at the
            # next output position, regardless of the prefix length.
            proposal, kept, draft_count = state.step(
                self, sampler=sampler, position=max_tokens - state.remaining + 1
            )
            # Slot zero was streamed as the previous bonus. If the caller
            # stops mid-block, discard any committed but unconsumed suffix.
            unseen = kept - 1
            try:
                for token in proposal[1:kept]:
                    unseen -= 1
                    yield token, None
            finally:
                if unseen:
                    state.transaction.trim(unseen)
                state.transaction = None
                _record_speculative_round(self, kept - 1 - unseen, draft_count)
            if state.remaining:
                yield state.pending.item(), None
