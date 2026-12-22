"""Keep the frozen verifier intact when preparing or reloading a drafter."""

from contextvars import ContextVar

from mlx.utils import tree_flatten

from mlx_vlm.speculative.solospec.adapter import (
    base_metadata,
    check_factors,
    read_solospec_checkpoint,
    validate_solospec_checkpoint,
)
from mlx_vlm.speculative.solospec.backend import get_backend

from ...common.model import prepare_model_for_training
from ...peft.lora_layers import LoRALinear


def token_ids(processor, model, *, backend=None):
    from mlx_vlm.utils import resolve_eos_token_ids

    if backend is None:
        backend = get_backend(model)
    tokenizer = getattr(processor, "tokenizer", processor)
    mask = tokenizer.convert_tokens_to_ids(backend.mask_token)
    criteria = getattr(tokenizer, "stopping_criteria", None)
    eos = resolve_eos_token_ids(
        getattr(criteria, "eos_token_ids", getattr(model.config, "eos_token_id", None)),
        tokenizer,
    )
    if not eos:
        raise ValueError("SoloSpec requires an EOS token.")
    if (
        mask is None
        or mask in eos
        or mask == getattr(tokenizer, "unk_token_id", None)
        or not 0 <= mask < backend.vocab_size
    ):
        raise ValueError(f"SoloSpec requires a valid {backend.mask_token} mask token.")
    saved = getattr(model, "_vlm_adapter_config", {}).get("solospec")
    if saved and mask != saved["mask_token_id"]:
        raise ValueError("SoloSpec mask token does not match the saved tokenizer.")
    return mask, eos


def _bind(model, backend, settings):
    config = getattr(model, "_vlm_adapter_config", {})
    check_factors(backend, config, dict(tree_flatten(model.trainable_parameters())))
    mode = ContextVar("solospec_draft", default=False)
    model._solospec_draft = mode
    for _, module in model.named_modules():
        # Another trainer may have checkpointed this class process-wide.
        # Replaying the draft after mode.reset() would give zero LoRA gradients.
        module._skip_grad_checkpoint = True
        if isinstance(module, LoRALinear):
            module._draft_mode = mode
    config["solospec"] = settings


def configure_adapter(model, backend, processor, args):
    base = base_metadata(model, backend)
    if args.carry_top_k > base["vocab_size"]:
        raise ValueError("carry_top_k exceeds vocabulary size.")
    mask, eos = token_ids(processor, model, backend=backend)
    _bind(
        model,
        backend,
        {
            "base": base,
            "mask_token_id": mask,
            "block_size": args.block_size,
            "carry_top_k": args.carry_top_k,
            "el_weight": args.el_weight,
            "ce_weight": args.ce_weight,
            "ce_position_decay": args.ce_position_decay,
        },
    )
    return eos


def load_solospec_adapter(model, adapter_path):
    """Attach a saved draft-only adapter to a fresh, matching base, in place."""
    backend = get_backend(model)
    _, config, weights, _ = read_solospec_checkpoint(adapter_path)
    validate_solospec_checkpoint(model, backend, config, weights)
    settings = config["solospec"]
    params = config["lora_parameters"]
    training = model.training
    prepare_model_for_training(
        model,
        target_modules=backend.attention_projections,
        lora_rank=params["rank"],
        lora_alpha=params["scale"] * params["rank"],
        verbose=False,
    )
    _bind(model, backend, settings)
    expected = dict(tree_flatten(model.trainable_parameters()))
    if any(value.shape != expected[key].shape for key, value in weights.items()):
        raise ValueError("SoloSpec checkpoint has incompatible LoRA factor shapes.")
    model.load_weights(list(weights.items()), strict=False)
    model.train(training)
    return model
