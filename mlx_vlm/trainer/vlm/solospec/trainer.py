"""Single-slot online SoloSpec. One training microstep is one draft block."""

from functools import partial

import mlx.core as mx
import mlx.nn as nn

from mlx_vlm.speculative.solospec.backend import get_backend
from mlx_vlm.trainer.common.task import TrainingTask
from mlx_vlm.trainer.common.utils import iterate_batch_indices
from mlx_vlm.trainer.losses.solospec import solospec_objective
from mlx_vlm.trainer.vlm.grpo.dataset import GRPOVisionDataset

from .adapter import configure_adapter
from .rollout import SoloSpecRollout


def make_task(model, args, processing_class, dataset_config):
    if processing_class is None:
        raise ValueError(
            "SoloSpec requires processing_class to resolve mask and EOS tokens."
        )
    if mx.distributed.init().size() != 1:
        raise ValueError("SoloSpec currently supports one worker.")
    backend = get_backend(model)
    eos = configure_adapter(model, backend, processing_class, args)

    def batches(dataset, train=False, seed=None):
        indices = iterate_batch_indices(
            len(dataset), 1, length_key=lambda i: i, train=train, seed=seed
        )
        yielded = False
        for position, (index,) in enumerate(indices, start=1):
            row = dataset[index]
            inputs = row.get("inputs", row)
            if (
                inputs["input_ids"].size + args.max_completion_length
                > args.max_seq_length
            ):
                raise ValueError(
                    "SoloSpec prompt plus max_completion_length exceeds max_seq_length."
                )
            rollout = SoloSpecRollout(
                model,
                inputs,
                eos,
                max_tokens=args.max_completion_length,
                backend=backend,
            )
            # An EOS or a lone pending token has no draft decision. Never take
            # an AdamW step on such an empty block.
            while not rollout.done and rollout.remaining > 1:
                yielded = True
                yield rollout
            if position % len(dataset) == 0:
                if not yielded:
                    raise ValueError(
                        "No SoloSpec targets. Every completion ended before the first draft decision."
                    )
                yielded = False

    def objective(model, rollout):
        draft, proposal = rollout.draft(model)
        verifier, active, decisions = rollout.verify(proposal)
        loss, metrics = solospec_objective(
            draft,
            verifier,
            active,
            el_weight=args.el_weight,
            ce_weight=args.ce_weight,
            ce_position_decay=args.ce_position_decay,
        )
        metrics["num_tokens"] = active.sum()
        return loss, (metrics, verifier, decisions)

    def step(model, rollout, *, compute=None):
        # Commit only after a successful forward and backward pass.
        with backend.cache.transaction(rollout.cache, rollout.width) as transaction:
            if compute is None:
                output = objective(model, rollout)
            else:
                output, grads = compute(model, rollout)
            loss, (metrics, verifier, decisions) = output
            count = rollout.advance(transaction, verifier, decisions)
        metrics.update(accept_len=count, num_blocks=1, num_committed_tokens=count)
        return (loss, metrics) if compute is None else ((loss, metrics), grads)

    def value_and_grad_factory(model, compiled):
        return partial(step, compute=nn.value_and_grad(model, objective))

    return TrainingTask(
        loss=step,
        batches=batches,
        prepare_dataset=lambda rows: GRPOVisionDataset(
            rows, model.config, processing_class, config=dataset_config
        ),
        unit="blocks",
        value_and_grad_factory=value_and_grad_factory,
    )
