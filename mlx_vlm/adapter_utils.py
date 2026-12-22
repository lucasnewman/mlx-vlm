"""Read adapter files and model quantization metadata without importing a trainer."""

import json
from pathlib import Path


def _read_checkpoint(path, *, require_config=True):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"The checkpoint path does not exist: {path}")
    if path.is_dir():
        weights = path / "adapters.safetensors"
        if not weights.is_file():
            weights = path / "weights.safetensors"
    else:
        weights = path
    if not weights.is_file():
        raise FileNotFoundError(
            f"No checkpoint weights found in {path}. Pass the saved .safetensors file directly."
        )
    config_path = weights.parent / "adapter_config.json"
    if not config_path.is_file():
        if require_config:
            raise FileNotFoundError(
                f"Missing adapter metadata: {config_path}. "
                "Keep adapter_config.json beside the saved weights."
            )
        return weights, None
    config = json.loads(config_path.read_text())
    if not isinstance(config, dict):
        raise ValueError(f"Checkpoint metadata must be a JSON object: {config_path}")
    return weights, config


def _quantization_config(model):
    import mlx.nn as nn

    return {
        name: {
            "group_size": layer.group_size,
            "bits": layer.bits,
            "mode": getattr(layer, "mode", "affine"),
        }
        for name, layer in model.named_modules()
        if isinstance(layer, (nn.QuantizedLinear, nn.QuantizedEmbedding))
    }
