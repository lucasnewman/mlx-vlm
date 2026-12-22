"""Fit a LiteTree head from prompts and a frozen SoloSpec adapter."""

import argparse
import math
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from mlx_vlm import load
from mlx_vlm.generate import generate_step
from mlx_vlm.speculative.drafters.solospec import SoloSpecDrafter
from mlx_vlm.speculative.ops.solospec import top_indices
from mlx_vlm.speculative.solospec.adapter import LITETREE_PREFIX, split_litetree_weights
from mlx_vlm.speculative.solospec.litetree import CANDIDATES
from mlx_vlm.trainer.datasets.loading import load as load_dataset
from mlx_vlm.trainer.vlm.grpo.dataset import GRPOVisionDataset

from .adapter import token_ids


def _training_example(ids, logq, hidden, tokens, depth, paths, parents, logits):
    """Label every verified parent, weighting its loss by the chance of reaching it."""
    targets = top_indices(logits, CANDIDATES)
    p = mx.softmax(
        mx.take_along_axis(logits, targets, axis=-1).astype(mx.float32), axis=-1
    )
    p = mx.where(mx.cumsum(p, axis=-1, inclusive=False) < 0.95, p, 0)
    p = p / p.sum(axis=-1, keepdims=True)

    # A node at depth d was proposed by draft row d-1. The root has rank 0.
    matches = ids[mx.maximum(depth - 1, 0)] == tokens[:, None]
    rank = mx.where(depth > 0, mx.argmax(matches, axis=-1), 0)
    parent = mx.maximum(parents, 0)
    edges = mx.sum(mx.where(targets[parent] == tokens[:, None], p[parent], 0), axis=1)
    levels = mx.arange(paths.shape[1])
    live = (levels > 0) & (levels <= depth[:, None])
    reach = mx.prod(mx.where(live, edges[paths], 1), axis=1)
    # The deepest possible leaf has no draft row for its children.
    weight = reach * (depth < ids.shape[0])
    row = mx.minimum(depth, ids.shape[0] - 1)
    dist = mx.sum((ids[row, :, None] == targets[:, None, :]) * p[:, None, :], axis=-1)
    outside = mx.maximum(1 - dist.sum(axis=-1, keepdims=True), 0)
    label = mx.concatenate([dist, outside], axis=-1)
    return dict(
        ids=ids,
        logq=logq,
        hidden=hidden,
        row=row,
        rank=rank,
        weight=weight,
        label=label,
    )


def _loss(head, embed, batch):
    q = batch["logq"]
    scores, correction = head.edge_logits(embed, batch["ids"], q, batch["hidden"])
    # Account for the verifier's mass outside the draft's top candidates.
    outside = mx.log(mx.maximum(1 - mx.exp(q).sum(axis=-1, keepdims=True), 1e-6))
    logits = mx.concatenate([scores, outside[:, :, None] + correction], axis=-1)
    pred = logits[mx.arange(len(q))[:, None], batch["row"], batch["rank"]]
    ce = -(batch["label"] * nn.log_softmax(pred, axis=-1)).sum(axis=-1)
    weight = batch["weight"]
    return (weight * ce).sum() / weight.sum()


def _collect(model, drafter, dataset, eos, count, max_tokens):
    examples = []

    def record(*args):
        entry = _training_example(*args)
        mx.async_eval(entry)
        examples.append(entry)

    drafter.record_tree = record
    indices = mx.random.permutation(len(dataset))[:count].tolist()
    try:
        for i, index in enumerate(indices, 1):
            inputs = dataset[index]["inputs"]
            if inputs.get("pixel_values") is not None:
                raise ValueError("SoloSpec requires text prompts.")
            stream = generate_step(
                inputs["input_ids"][None],
                model,
                None,
                inputs["attention_mask"][None],
                draft_model=drafter,
                draft_kind="solospec",
                temperature=0,
                max_tokens=max_tokens,
            )
            with closing(stream):
                for token, _ in stream:
                    if token in eos:
                        break
            if i % 32 == 0 or i == len(indices):
                print(
                    f"Collected {len(examples)} trees from {i}/{len(indices)} prompts."
                )
    finally:
        drafter.record_tree = None
    if not examples:
        raise ValueError(
            "No LiteTree targets. Supply prompts that generate at least two tokens."
        )
    data = {k: mx.stack([e[k] for e in examples]) for k in examples[0]}
    mx.eval(data)
    return data


def _save_litetree_head(path, head):
    """Replace only the head, leaving the existing checkpoint intact on failure."""
    params = dict(tree_flatten(head.parameters()))
    head.validate_weights(params)
    weights, metadata = mx.load(str(path), return_metadata=True)
    factors, _ = split_litetree_weights(weights)
    factors.update((LITETREE_PREFIX + name, value) for name, value in params.items())
    # MLX can still be reading the LoRAs lazily from the original file.
    with TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / path.name
        mx.save_safetensors(str(tmp), factors, metadata=metadata)
        tmp.replace(path)


def train_litetree(
    model,
    processor,
    adapter,
    rows,
    *,
    draft_bits=None,
    num_prompts=512,
    max_tokens=64,
    epochs=2,
    seed=0,
):
    """Fit the ranking head in place and return the combined adapter weights path."""
    if num_prompts < 1 or max_tokens < 2 or epochs < 1 or len(rows) == 0:
        raise ValueError(
            "LiteTree requires prompts, max_tokens >= 2 and at least one epoch."
        )
    mx.random.seed(seed)
    model.eval()
    drafter = SoloSpecDrafter(adapter, draft_bits=draft_bits, train_head=True)
    drafter.validate_target_compatibility(model)
    head = drafter.head
    mask, eos = token_ids(processor, model, backend=drafter.backend)
    if drafter.settings["mask_token_id"] != mask:
        raise ValueError("SoloSpec mask token does not match the saved tokenizer.")
    dataset = GRPOVisionDataset(rows, model.config, processor)
    data = _collect(model, drafter, dataset, eos, num_prompts, max_tokens)
    embed = drafter.backend.embed_tokens
    optimizer = optim.AdamW(learning_rate=3e-4, betas=(0.9, 0.98), weight_decay=0.03)
    grad = nn.value_and_grad(head, lambda h, b: _loss(h, embed, b))
    size = len(data["ids"])
    for epoch in range(epochs):
        indices = mx.random.permutation(size)
        total = 0.0
        for start in range(0, size, 32):
            index = indices[start : start + 32]
            loss, grads = grad(head, {k: v[index] for k, v in data.items()})
            optimizer.update(head, grads)
            mx.eval(loss, head.parameters(), optimizer.state)
            total += loss.item() * len(index)
        if not math.isfinite(total):
            raise ValueError("Non-finite LiteTree training loss.")
        print(f"Epoch {epoch + 1}/{epochs}  loss {total / size:.4f}")
    _save_litetree_head(drafter.path, head)
    return drafter.path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Original base checkpoint used for the adapter."
    )
    parser.add_argument(
        "--adapter",
        required=True,
        type=Path,
        help="SoloSpec adapter directory or weights file to update in place.",
    )
    parser.add_argument(
        "--data", required=True, help="Prompt JSONL file or dataset directory."
    )
    parser.add_argument(
        "--draft-bits",
        type=int,
        choices=[4],
        help="Match the draft precision used for inference.",
    )
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=512,
        help="Maximum number of training prompts to sample.",
    )
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = vars(parser.parse_args())
    model, processor = load(args.pop("model"))
    rows = load_dataset(args.pop("data"), split="train")
    path = train_litetree(model, processor, rows=rows, **args)
    print(f"Saved SoloSpec adapter with LiteTree head to {path}")


if __name__ == "__main__":
    main()
