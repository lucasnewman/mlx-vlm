"""Expected-length and hard-target CE from SoloSpec (equations 4 and 5)."""

import mlx.core as mx
import mlx.nn as nn


def solospec_objective(
    draft_logits,
    verifier_logits,
    active,
    *,
    el_weight=2.7,
    ce_weight=0.3,
    ce_position_decay=0.043,
):
    """Score [batch, block, vocab] logits on reachable draft positions.

    Draft row j predicts its own token. Causal row j-1 predicts that token.
    The pending token (row zero) has no draft decision. EL averages by block
    while CE pools position weights over all active decisions.
    """
    active = active[:, 1:]
    # Mask before normalization so unreachable rows cannot contaminate
    # either the reduction or its gradient.
    draft = mx.where(active[..., None], draft_logits[:, 1:], 0).astype(mx.float32)
    teacher = mx.where(
        active[..., None], mx.stop_gradient(verifier_logits[:, :-1]), 0
    ).astype(mx.float32)
    log_q = nn.log_softmax(draft, axis=-1)
    log_p = nn.log_softmax(teacher, axis=-1)
    # PyTorch splits the gradient equally at ties. MLX minimum assigns it
    # to one argument, which would bias the loss on matching predictions.
    common = mx.where(log_p == log_q, (log_p + log_q) * 0.5, mx.minimum(log_p, log_q))
    overlap = mx.exp(mx.logsumexp(common, axis=-1))
    reach = mx.cumprod(mx.where(active, mx.minimum(overlap, 1.0), 1.0), axis=1)
    counts = active.sum(axis=1)
    expected = (reach * active).sum(axis=1)
    per_block = 1.0 - expected / mx.maximum(counts, 1)
    el = mx.where(counts > 0, per_block, 0.0).sum() / mx.maximum((counts > 0).sum(), 1)

    targets = mx.argmax(teacher, axis=-1, keepdims=True)
    nll = -mx.take_along_axis(log_q, targets, axis=-1).squeeze(-1)
    weights = active * mx.exp(-ce_position_decay * mx.arange(1, draft_logits.shape[1]))
    ce = (nll * weights).sum() / mx.maximum(weights.sum(), 1e-9)
    return el_weight * el + ce_weight * ce, {"el_loss": el, "ce_loss": ce}
