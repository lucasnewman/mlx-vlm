"""Parent-conditioned ranking of the drafter's top 20 tokens (SoloSpec §3.2.1)."""

import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

CANDIDATES = 20


def _normalize(x):
    return mx.fast.rms_norm(x.astype(mx.float32), None, 1e-6)


class LiteTreeHead(nn.Module):
    """Rank-128 LiteTree head over the drafter's top candidates."""

    def __init__(self, hidden_size):
        super().__init__()
        self.hidden = nn.Linear(hidden_size, 32)
        self.parent = nn.Linear(hidden_size, 128, bias=False)
        self.child = nn.Linear(hidden_size, 128, bias=False)
        self.modulate = nn.Linear(hidden_size, 128)
        # Current and previous top-k log probabilities, hidden projection,
        # depth, parent rank and a parent rank one-hot vector.
        self.up = nn.Linear(3 * CANDIDATES + 32 + 2, 256)
        self.down = nn.Linear(256, CANDIDATES + 2)
        # Begin fitting from the draft distribution with zero edge corrections.
        for layer in (self.down, self.modulate):
            layer.weight = mx.zeros_like(layer.weight)
            layer.bias = mx.zeros_like(layer.bias)

    @classmethod
    def load(cls, path, hidden_size):
        path = Path(path).expanduser()
        if path.suffix != ".safetensors" or not path.is_file():
            raise ValueError(
                f"Expected a SoloSpec LiteTree head at {path}. "
                "Train lite.safetensors or pass --solospec-litetree PATH."
            )
        head = cls(hidden_size)
        weights = mx.load(str(path))
        try:
            head.load_weights(list(weights.items()), strict=True)
        except ValueError as exc:
            raise ValueError(
                f"Incompatible SoloSpec LiteTree head for hidden size {hidden_size}: {exc}"
            ) from exc
        floating = all(mx.issubdtype(v.dtype, mx.floating) for v in weights.values())
        if (
            not floating
            or not mx.all(
                mx.stack([mx.all(mx.isfinite(v)) for v in weights.values()])
            ).item()
        ):
            raise ValueError(
                "SoloSpec LiteTree weights must be finite floating-point tensors."
            )
        head.set_dtype(mx.float32)
        head.eval()
        mx.eval(head.parameters())
        return head

    def edge_logits(self, embed, ids, q, hidden):
        # Evaluate every parent/candidate pair at once. The root has no
        # previous draft, so its score uses zero context and parent rank 0.
        def previous(x):
            return mx.concatenate([mx.zeros_like(x[:, :1]), x[:, :-1]], axis=1)

        h = _normalize(hidden)
        batch, levels, k = ids.shape
        depth = mx.broadcast_to(
            mx.arange(levels)[None, :, None] / levels, (batch, levels, 1)
        )
        common = mx.concatenate(
            [q / 8, previous(q) / 8, self.hidden(h), depth], axis=-1
        )
        ranks = mx.concatenate([mx.arange(k)[:, None] / k, mx.eye(k)], axis=1)
        features = mx.concatenate(
            [
                mx.broadcast_to(
                    common[:, :, None], (batch, levels, k, common.shape[-1])
                ),
                mx.broadcast_to(ranks[None, None], (batch, levels, k, ranks.shape[-1])),
            ],
            axis=-1,
        )
        y = self.down(nn.silu(self.up(features)))
        vectors = _normalize(embed(ids))
        parent = previous(self.parent(vectors)) * self.modulate(h)[:, :, None]
        match = parent @ self.child(vectors).swapaxes(-1, -2) / math.sqrt(128)
        # The first channel controls temperature. The last is the outside
        # class used during fitting and cannot become a tree edge.
        scores = (
            mx.exp(mx.clip(y[..., :1], -2, 2)) * q[:, :, None] + y[..., 1:-1] + match
        )
        return scores, y[..., -1:]

    def __call__(self, embed, ids, logq, hidden):
        scores, _ = self.edge_logits(embed, ids[None], logq[None], hidden[None])
        return nn.log_softmax(scores[0], axis=-1)
