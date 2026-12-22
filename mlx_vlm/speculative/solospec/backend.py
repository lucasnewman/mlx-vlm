"""Target model operations shared by the two SoloSpec training stages and decoding."""

from abc import ABC, abstractmethod
from functools import cache

from .cache import DenseCache


class SoloSpecBackend(ABC):
    """Bind the model once. All per-tree operations use this same instance."""

    cache = DenseCache
    attention_projections: tuple[str, ...]
    mask_token: str

    def __init__(self, model):
        self.lm = model.language_model
        self.embed_tokens = self.lm.model.embed_tokens
        self.hidden_size = self.lm.args.hidden_size
        self.vocab_size = self.lm.args.vocab_size
        self.num_layers = len(self.lm.layers)

    @abstractmethod
    def validate_target(self):
        """Reject targets that cannot be verified in serial reduction order."""

    @abstractmethod
    def projection_name(self, index, key):
        """Return the fully qualified LoRA module name for one projection."""

    def layer_projections(self, index):
        """Select projections for one layer, including mixed decoder stacks."""
        return self.attention_projections

    def projection_names(self):
        return [
            self.projection_name(i, key)
            for i in range(self.num_layers)
            for key in self.layer_projections(i)
        ]

    def forward(self, tokens, cache, *, embeddings=None):
        """Use the unmodified target forward for online LoRA supervision."""
        if embeddings is None:
            return self.lm(tokens, cache=cache).logits
        return self.lm(tokens, inputs_embeds=embeddings, cache=cache).logits

    @abstractmethod
    def build_draft_decoder(self, weights, params, *, bits):
        """Prepare private draft projections without changing the target."""

    @abstractmethod
    def draft(self, decoder, block, embeddings, cache):
        """Return hidden states and vocabulary logits for the non-root levels."""

    @abstractmethod
    def verify_tree(self, tokens, depth, paths, cache):
        """Append the tree to the cache and return one logit row per node."""


@cache
def backend_types() -> dict[str, type[SoloSpecBackend]]:
    # Import model code only when the SoloSpec interface is used.
    from ...models.qwen3.solospec import Qwen3Backend
    from ...models.qwen3_5.solospec import Qwen3_5Backend

    return {"qwen3": Qwen3Backend, "qwen3_5": Qwen3_5Backend}


def get_backend(model) -> SoloSpecBackend:
    kind = getattr(model.config, "model_type", None)
    backend = backend_types().get(kind)
    if backend is None:
        raise ValueError(f"No SoloSpec backend for model type {kind!r}.")
    return backend(model)
