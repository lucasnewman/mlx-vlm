"""Bind an adapter and LiteTree head to a target once, then stream verified paths."""

from types import SimpleNamespace
from weakref import ref

import mlx.core as mx

from ..common import _record_speculative_round
from ..solospec.adapter import read_solospec_checkpoint, read_solospec_config
from ..solospec.backend import get_backend
from ..solospec.litetree import CANDIDATES, LiteTreeHead
from ..solospec.tree import TreeBlock


class SoloSpecDrafter:
    """A single-prompt drafter bound to one target model."""

    def __init__(self, path, *, draft_bits=None, litetree=None, hedge=None):
        self.hedge = 0.5 if hedge is None else hedge
        if not isinstance(self.hedge, (int, float)) or not 0 <= self.hedge <= 1:
            raise ValueError("SoloSpec hedge weight must be between 0 and 1.")
        if draft_bits not in (None, 4):
            raise ValueError("SoloSpec draft_bits must be 4 or None.")
        self.draft_bits = draft_bits
        self.path, self.metadata = read_solospec_config(path)
        self.settings = self.metadata["solospec"]
        self.config = SimpleNamespace(
            model_type="solospec", block_size=self.settings["block_size"]
        )
        if litetree is None:
            litetree = self.path.with_name("lite.safetensors")
        # The trainer supplies a freshly initialized head for data collection.
        if isinstance(litetree, LiteTreeHead):
            self.head = litetree
        else:
            self.head = LiteTreeHead.load(
                litetree, self.settings["base"]["hidden_size"]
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
        self._bind(target, get_backend(target))

    @classmethod
    def for_training(cls, model, path, *, draft_bits=None):
        """Collect examples with a new head and the normal frozen draft decoder."""
        backend = get_backend(model)
        draft = cls(
            path, draft_bits=draft_bits, litetree=LiteTreeHead(backend.hidden_size)
        )
        draft._bind(model, backend)
        return draft

    def _bind(self, target, backend):
        weights = read_solospec_checkpoint(target, backend, self.path, self.metadata)
        backend.validate_target()
        if backend.vocab_size <= CANDIDATES:
            raise ValueError(
                f"SoloSpec requires at least {CANDIDATES} non-mask tokens."
            )
        self.decoder = backend.build_draft_decoder(
            weights, self.metadata["lora_parameters"], bits=self.draft_bits
        )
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
