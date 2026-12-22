"""Settings for single-prompt, online SoloSpec training."""

import math
from dataclasses import dataclass, field

from ..config import VLMTrainConfig


@dataclass
class SoloSpecTrainConfig(VLMTrainConfig):
    """Train a draft-only attention LoRA from prompts using a frozen verifier."""

    block_size: int = field(
        default=32,
        metadata={"help": "Bidirectional draft block size (16 or 32)."},
    )
    carry_top_k: int = field(
        default=8,
        metadata={
            "help": "Tokens per soft carry position. Zero disables prediction carry."
        },
    )
    max_completion_length: int = 256
    el_weight: float = 2.7
    ce_weight: float = 0.3
    ce_position_decay: float = 0.043

    def validate(self):
        super().validate()
        if self.batch_size != 1 or self.compile or self.grad_checkpoint:
            raise ValueError(
                "SoloSpec requires batch_size=1, compile=False and grad_checkpoint=False."
            )
        if self.mtp_loss_weight or self.train_on_completions:
            raise ValueError(
                "SoloSpec uses prompt rows without MTP or completion labels."
            )
        if self.block_size not in (16, 32):
            raise ValueError(
                "SoloSpec block_size must be 16 or 32 for attention backward."
            )
        if self.carry_top_k < 0:
            raise ValueError("carry_top_k must be nonnegative.")
        if not 2 <= self.max_completion_length < self.max_seq_length:
            raise ValueError(
                "max_completion_length must be at least 2 and leave room for the prompt."
            )
        for name in ("el_weight", "ce_weight", "ce_position_decay"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if not (self.el_weight or self.ce_weight):
            raise ValueError("At least one SoloSpec loss weight must be positive.")


SoloSpecTrainingArgs = SoloSpecTrainConfig
