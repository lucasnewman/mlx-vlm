"""Online SoloSpec reference numerics, cache isolation and trainer lifecycle."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pytest
from mlx.utils import tree_flatten

from mlx_vlm.generate import generate_step
from mlx_vlm.models.cache import KVCache, StaticPrefixKVCache, make_prompt_cache
from mlx_vlm.models.qwen3 import Model, ModelConfig
from mlx_vlm.speculative import load_drafter
from mlx_vlm.speculative.common import (
    speculative_stats_since,
    speculative_stats_snapshot,
)
from mlx_vlm.speculative.drafters import resolve_drafter_kind
from mlx_vlm.speculative.solospec.backend import backend_types, get_backend
from mlx_vlm.speculative.solospec.cache import DenseCache
from mlx_vlm.speculative.solospec.drafting import draft_embeddings
from mlx_vlm.speculative.solospec.litetree import LiteTreeHead
from mlx_vlm.train import parse_args, run
from mlx_vlm.trainer import (
    SoloSpecTrainingArgs,
    Trainer,
    export_model,
    grad_checkpoint,
    load_adapters,
    load_solospec_adapter,
    prepare_model_for_training,
)
from mlx_vlm.trainer.losses.solospec import solospec_objective
from mlx_vlm.trainer.peft.lora_layers import LoRALinear
from mlx_vlm.trainer.vlm.solospec.rollout import SoloSpecRollout, block_decisions
from mlx_vlm.trainer.vlm.solospec.train_litetree import (
    _save_litetree_head,
    _training_example,
    train_litetree,
)


def test_objective_matches_pytorch_reference_and_ignores_rejected_tail():
    # NVlabs/SoloSpec da016f3 train/solospec_train/loss.py, FP32. Includes
    # equal log-probabilities, two different accepted lengths and a rejection.
    draft = mx.array(
        [
            [[1.0, 1, 1], [0, 1, -1], [3, 1, 2], [1, 0, -2]],
            [[1, 2, 1], [-1, 1, 3], [0, 1, 1], [2, 3, 0]],
        ]
    )
    verifier = mx.array(
        [
            [[1.0, -1, 2], [0, 2, 1], [1, 0, 0], [3, 1, -1]],
            [[1, 2, 0], [1, -1, 0], [2, 1, 0], [2, 1, 2]],
        ]
    )
    active = mx.array([[False, True, True, False], [False, True, False, False]])
    compute = mx.value_and_grad(solospec_objective, argnums=(0, 1))
    (loss, metrics), (grad, teacher_grad) = compute(draft, verifier, active)
    assert loss.item() == pytest.approx(2.7383704)
    assert metrics["el_loss"].item() == pytest.approx(0.75664175)
    assert metrics["ce_loss"].item() == pytest.approx(2.31812596)
    assert not mx.any(teacher_grad).item()
    expected = np.zeros((2, 4, 3))
    expected[0, 1] = [-0.13175233, 0.28164423, -0.14989188]
    expected[0, 2] = [0.09990741, -0.10611090, 0.00620348]
    expected[1, 1] = [-0.01696813, -0.22680137, 0.24376953]
    np.testing.assert_allclose(grad, expected, atol=2e-6)

    draft[:, 3:] = float("nan")
    verifier[:, 2:] = float("nan")
    (same, _), (unchanged, _) = compute(draft, verifier, active)
    assert same.item() == loss.item()
    np.testing.assert_array_equal(unchanged, grad)
    (empty, _), (zero, _) = compute(draft, verifier, mx.zeros_like(active))
    assert empty.item() == 0 and not mx.any(zero).item()


@pytest.mark.parametrize(
    "proposal,greedy,remaining,kept,supervised,pending,done",
    [
        ([2, 3, 4, 5], [7, 4, 5, 6], 10, 1, [1], 7, False),
        ([2, 3, 4, 5], [3, 7, 5, 6], 10, 2, [1, 2], 7, False),
        ([2, 3, 4, 5], [3, 4, 5, 6], 10, 4, [1, 2, 3], 6, False),
        ([2, 3, 4, 5], [3, 4, 5, 9], 10, 4, [1, 2, 3], 9, True),
        ([2, 3, 4, 5], [3, 4, 5, 6], 2, 2, [1], 6, True),
        ([2, 3, 4, 5], [3, 4, 5, 6], 1, 1, [], 6, True),
        ([2, 3, 9, 5], [3, 9, 5, 6], 10, 2, [1, 2], 6, True),
        ([2, 3, 9, 5], [3, 8, 5, 6], 10, 2, [1, 2], 8, False),
        ([2, 3, 4, 5], [3, 9, 5, 6], 10, 2, [1, 2], 9, True),
        ([9, 3, 4, 5], [3, 4, 5, 6], 10, 0, [], 6, True),
    ],
)
def test_decisions(proposal, greedy, remaining, kept, supervised, pending, done):
    length, active, bonus, stop = block_decisions(
        mx.array([proposal]), mx.array([greedy]), remaining, mx.array([9, 10])
    )
    assert length.item() == kept
    assert active.tolist() == [[i in supervised for i in range(4)]]
    assert bonus.item() == pending
    assert stop.item() == done


def test_carry_shifts_renormalizes_and_never_carries_last_bonus():
    block = mx.array([[1, 0, 0, 0, 0]])
    table = mx.eye(4)
    logits = mx.log(
        mx.array(
            [[[1.0, 1, 1, 1], [1, 1, 1, 1], [8, 1, 4, 2], [1, 3, 2, 5], [1, 1, 1, 9]]]
        )
    )
    inputs = draft_embeddings(
        table.__getitem__, block, 0, verifier=logits, kept=2, top_k=3
    )
    np.testing.assert_allclose(
        inputs,
        [
            [
                [0, 1, 0, 0],
                [0, 0, 2 / 3, 1 / 3],
                [0, 0.3, 0.2, 0.5],
                [1, 0, 0, 0],
                [1, 0, 0, 0],
            ]
        ],
        atol=1e-6,
    )
    for kept, k in [(4, 3), (5, 3), (1, 0)]:
        plain = draft_embeddings(
            table.__getitem__, block, 0, verifier=logits, kept=kept, top_k=k
        )
        np.testing.assert_array_equal(plain, table[block])


def tiny_model():
    mx.random.seed(42)
    return Model(
        ModelConfig(
            model_type="qwen3",
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=32,
            vocab_size=64,
            max_position_embeddings=256,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            tie_word_embeddings=False,
        )
    )


class Tokenizer:
    pad_token_id = 0
    pad_token = "pad"
    eos_token_id = 63

    def convert_tokens_to_ids(self, token):
        assert token == "<|fim_pad|>"
        return 62

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["add_generation_prompt"]
        return messages[-1]["content"]

    def __call__(self, prompts, **kwargs):
        return SimpleNamespace(
            input_ids=mx.array([[1, 2, 3]]), attention_mask=mx.ones((1, 3))
        )


def row():
    return {
        "inputs": {"input_ids": mx.array([1, 2, 3]), "attention_mask": mx.ones((3,))}
    }


def make_trainer(tmp_path, *, model=None, **kwargs):
    model = tiny_model() if model is None else model
    model = prepare_model_for_training(
        model,
        target_modules=get_backend(model).attention_projections,
        lora_rank=2,
        lora_alpha=4,
        verbose=False,
    )
    args = SoloSpecTrainingArgs(
        iters=3,
        steps_per_report=3,
        steps_per_eval=2,
        val_batches=1,
        steps_per_save=2,
        max_completion_length=12,
        adapter_file=str(tmp_path / "adapters.safetensors"),
        **kwargs,
    )
    return Trainer(
        model,
        args,
        prepared=True,
        train_dataset=[row()],
        eval_dataset=[row()],
        processing_class=Tokenizer(),
        optimizer=optim.AdamW(learning_rate=0.001),
    )


def test_dense_transaction_restores_each_layer_after_partial_append():
    layers = [KVCache(), StaticPrefixKVCache(16)]
    prefix = mx.ones((1, 1, 3, 8))
    for layer in layers:
        layer.update_and_fetch(prefix, prefix)

    # Verification can fail after writing only the first layer.
    with pytest.raises(RuntimeError, match="interrupted"):
        with DenseCache.transaction(layers, 3):
            layers[0].update_and_fetch(prefix, prefix)
            raise RuntimeError("interrupted")
    assert [layer.offset for layer in layers] == [3, 3]

    with pytest.raises(ValueError, match="Commit length"):
        with DenseCache.transaction(layers, 3) as txn:
            for layer in layers:
                layer.update_and_fetch(prefix, prefix)
            txn.commit(4)
    assert [layer.offset for layer in layers] == [3, 3]

    with DenseCache.transaction(layers, 3) as txn:
        for layer in layers:
            layer.update_and_fetch(prefix, prefix)
        txn.commit(1)
    assert [layer.offset for layer in layers] == [4, 4]
    with pytest.raises(RuntimeError, match="no longer active"):
        txn.commit(0)


def test_attention_modes_and_abort_restore_cache_and_adapter(tmp_path):
    trainer = make_trainer(tmp_path)
    model = trainer.model
    rollout = next(trainer.task.batches(trainer.train_dataset))
    lm = model.language_model
    before = [c.state for c in rollout.cache]
    draft, _ = rollout.draft(model)
    causal = lm(
        rollout.block, cache=[StaticPrefixKVCache.from_prefix(c) for c in rollout.cache]
    ).logits
    rollout.block[:, -1] = 5
    rollout.embeddings = lm.model.embed_tokens(rollout.block)
    changed, _ = rollout.draft(model)
    control = lm(
        rollout.block, cache=[StaticPrefixKVCache.from_prefix(c) for c in rollout.cache]
    ).logits
    assert not mx.allclose(draft[:, 1], changed[:, 1]).item()
    np.testing.assert_array_equal(causal[:, 1], control[:, 1])
    with patch.object(type(lm), "__call__", side_effect=RuntimeError("draft failed")):
        with pytest.raises(RuntimeError, match="draft failed"):
            rollout.draft(model)
    assert not model._solospec_draft.get()
    with patch(
        "mlx_vlm.trainer.vlm.solospec.trainer.solospec_objective",
        side_effect=RuntimeError("loss failed"),
    ):
        with pytest.raises(RuntimeError, match="loss failed"):
            trainer.task.objective(model, rollout)
    for cache, (keys, values) in zip(rollout.cache, before):
        assert cache.offset == 3
        np.testing.assert_array_equal(cache.state[0], keys)
        np.testing.assert_array_equal(cache.state[1], values)


def test_prior_checkpointed_trainer_cannot_disable_draft_gradients(tmp_path):
    # A previous trainer in the same interpreter patched these classes.
    prior = make_trainer(tmp_path)
    layer = prior.model.language_model.layers[0]
    with (
        patch.object(type(layer), "__call__", type(layer).__call__),
        patch.object(LoRALinear, "__call__", LoRALinear.__call__),
    ):
        grad_checkpoint(layer)
        grad_checkpoint(layer.self_attn.q_proj)
        trainer = make_trainer(tmp_path)
        trainer.train()
    projection = trainer.model.language_model.layers[0].self_attn.q_proj
    assert isinstance(projection, LoRALinear)
    assert mx.any(projection.lora_b).item()


def test_initial_eos_skips_optimizer_step(tmp_path):
    criteria = SimpleNamespace(eos_token_ids=[0, 63])
    with patch.object(Tokenizer, "stopping_criteria", criteria, create=True):
        trainer = make_trainer(tmp_path)
    trainer.model.language_model.lm_head.weight = mx.zeros((64, 64))
    with pytest.raises(ValueError, match="No SoloSpec targets"):
        trainer.train()
    assert trainer.optimizer.step.item() == 0


def test_trainer_freezes_verifier_and_round_trips_draft_only_checkpoint(tmp_path):
    trainer = make_trainer(tmp_path, gradient_accumulation_steps=2)
    model = trainer.model
    ids = row()["inputs"]["input_ids"][None]
    before = model(ids).logits
    mx.eval(before)
    metrics = trainer.train()
    assert metrics["optimizer_step"] == 2
    assert metrics["total_blocks"] == 3
    assert metrics["train_accept_len"] >= 1 and np.isfinite(metrics["val_loss"])
    assert (tmp_path / "0000002_adapters.safetensors").exists()
    np.testing.assert_array_equal(model(ids).logits, before)
    weights = mx.load(str(tmp_path / "adapters.safetensors"))
    assert len(weights) == 16
    assert all(key.endswith(("lora_a", "lora_b")) for key in weights)
    assert any(mx.any(v).item() for k, v in weights.items() if k.endswith("lora_b"))
    fresh = load_solospec_adapter(tiny_model(), tmp_path)
    np.testing.assert_array_equal(fresh(ids).logits, before)
    for name, value in tree_flatten(fresh.trainable_parameters()):
        np.testing.assert_array_equal(value, weights[name])

    def draft(m):
        return SoloSpecRollout(m, row()["inputs"], [63], max_tokens=8).draft(m)[0]

    np.testing.assert_array_equal(draft(model), draft(fresh))
    with pytest.raises(ValueError, match="SoloSpec"):
        load_adapters(tiny_model(), tmp_path)
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="SoloSpec"):
        export_model(fresh, Tokenizer(), tmp_path / "export", model_path=tmp_path)
    with pytest.raises(ValueError, match="base model"):
        wrong = tiny_model()
        wrong.model_path = tmp_path / "different"
        load_solospec_adapter(wrong, tmp_path)
    weights["language_model.lm_head.weight"] = model.language_model.lm_head.weight
    mx.save_safetensors(str(tmp_path / "adapters.safetensors"), weights)
    original = tiny_model()
    with pytest.raises(ValueError, match="exactly"):
        load_solospec_adapter(original, tmp_path)
    assert not hasattr(original, "_solospec_draft")


@pytest.mark.parametrize(
    "flags",
    [
        ["--train-type", "full"],
        ["--train-type", "dora"],
        ["--train-vision"],
        ["--one-pass"],
        ["--quantization-bits", "4"],
        ["--lora-dropout", "0.1"],
        ["--mtp-loss-weight", "1"],
        ["--batch-size", "2"],
        ["--epochs", "1"],
        ["--resume-state", "state"],
        ["--compile"],
        ["--target-modules", "q_proj"],
        ["--block-size", "8"],
        ["--carry-top-k", "-1"],
        ["--ce-weight", "0", "--el-weight", "0"],
        ["--max-completion-length", "1"],
        ["--export-model-path", "fused"],
    ],
)
def test_rejects_incompatible_cli_options(flags):
    with pytest.raises(SystemExit):
        parse_args(["--model", "tiny", "--algorithm", "solospec", *flags])


def _steps(model, drafter, limit=12, **options):
    return generate_step(
        mx.array([[1, 2, 3]]),
        model,
        None,
        None,
        draft_model=drafter,
        draft_kind="solospec" if drafter is not None else None,
        max_tokens=limit,
        temperature=options.pop("temperature", 0),
        **options,
    )


def _bf16_target():
    mx.random.seed(42)
    config = ModelConfig(
        model_type="qwen3",
        hidden_size=128,
        intermediate_size=384,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        vocab_size=1024,
        max_position_embeddings=4096,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
    )
    model = Model(config)
    model.set_dtype(mx.bfloat16)
    return model


requires_metal = pytest.mark.skipif(
    not mx.metal.is_available() or mx.default_device() != mx.gpu,
    reason="Dense SoloSpec verifier needs Metal",
)


def _save_head(path, hidden=128):
    _save_litetree_head(path / "adapters.safetensors", LiteTreeHead(hidden))


def test_litetree_refit_preserves_checkpoint_and_metadata(tmp_path):
    make_trainer(tmp_path).save_adapter()
    path = tmp_path / "0000002_adapters.safetensors"
    factors = mx.load(str(tmp_path / "adapters.safetensors"))
    metadata = {"training_iteration": "2"}
    mx.save_safetensors(str(path), factors, metadata=metadata)
    head = LiteTreeHead(64)
    for value in (1.0, 2.0):
        head.down.bias = mx.full(head.down.bias.shape, value)
        _save_litetree_head(path, head)
        weights, saved = mx.load(str(path), return_metadata=True)
        assert saved == metadata
        assert set(weights) == set(factors) | {
            f"litetree.{k}" for k, _ in tree_flatten(head.parameters())
        }
        assert all(mx.array_equal(weights[k], v).item() for k, v in factors.items())
        draft, kind = load_drafter(path)
        assert kind == "solospec"
        assert mx.all(draft.head.down.bias == value).item()
    with pytest.raises(ValueError, match="train_litetree"):
        load_drafter(tmp_path)
    before = path.read_bytes()
    with patch.object(mx, "save_safetensors", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            _save_litetree_head(path, head)
    assert path.read_bytes() == before
    head.down.bias = mx.full(head.down.bias.shape, float("nan"))
    with pytest.raises(ValueError, match="finite"):
        _save_litetree_head(path, head)
    assert path.read_bytes() == before


def test_litetree_requires_valid_embedded_weights(tmp_path):
    make_trainer(tmp_path).save_adapter()
    path = tmp_path / "adapters.safetensors"
    LiteTreeHead(64).save_weights(str(tmp_path / "lite.safetensors"))
    with pytest.raises(ValueError, match="no LiteTree head"):
        load_drafter(tmp_path)
    _save_head(tmp_path, 64)
    weights = mx.load(str(path))
    key = "litetree.down.bias"
    for invalid in (None, mx.full(weights[key].shape, float("nan")), mx.zeros((1,))):
        bad = weights.copy()
        if invalid is None:
            del bad[key]
        else:
            bad[key] = invalid
        mx.save_safetensors(str(path), bad)
        with pytest.raises(ValueError, match="LiteTree"):
            load_drafter(tmp_path)


def test_unregistered_target_fails_before_adapting(tmp_path):
    model = tiny_model()
    model.config.model_type = "unregistered"
    make_trainer(tmp_path).save_adapter()
    _save_head(tmp_path, 64)
    with pytest.raises(ValueError, match="No SoloSpec backend"):
        load_solospec_adapter(model, tmp_path)
    with pytest.raises(ValueError, match="No SoloSpec backend"):
        load_drafter(tmp_path, target_model=model)
    assert not hasattr(model, "_solospec_draft")
    assert type(model.language_model.layers[0].self_attn.q_proj) is nn.Linear


@requires_metal
def test_backend_controls_adapter_training_and_inference(tmp_path):
    """Exercise the registry with different projection, mask and cache choices."""
    from mlx_vlm.models.qwen3.solospec import Qwen3Backend
    from mlx_vlm.train import _configure_model

    class AlternateCache(DenseCache):
        pass

    class AlternateBackend(Qwen3Backend):
        attention_projections = ("q_proj", "v_proj")
        mask_token = "<mask>"
        cache = AlternateCache

    def target():
        model = _bf16_target()
        model.config.model_type = "test_family"
        return model

    with (
        patch.dict(backend_types(), test_family=AlternateBackend),
        patch.object(Tokenizer, "convert_tokens_to_ids", return_value=61) as mask,
        patch.object(
            AlternateCache, "for_training", wraps=DenseCache.for_training
        ) as allocate,
        patch.object(
            AlternateCache, "compact_path", wraps=DenseCache.compact_path
        ) as compact,
    ):
        flags = ["--model", "tiny", "--algorithm", "solospec"]
        explicit, _ = parse_args(flags + ["--target-modules", "q_proj", "v_proj"])
        with pytest.raises(ValueError, match="target modules"):
            _configure_model(_bf16_target(), explicit)
        args, _ = parse_args(flags)
        prepared = _configure_model(target(), args)
        assert isinstance(
            prepared.language_model.layers[0].self_attn.q_proj, LoRALinear
        )
        assert type(prepared.language_model.layers[0].self_attn.k_proj) is nn.Linear
        trainer = make_trainer(tmp_path, model=target(), block_size=16)
        trainer.train()
        mask.assert_called_with("<mask>")
        assert allocate.called
        adapter = load_solospec_adapter(target(), tmp_path)
        assert adapter._vlm_adapter_config["solospec"]["mask_token_id"] == 61
        # A different registered family cannot load the same-shaped checkpoint.
        with pytest.raises(ValueError, match="base model"):
            load_solospec_adapter(_bf16_target(), tmp_path)

        model = target().eval()
        train_litetree(
            model, Tokenizer(), tmp_path, [{"prompt": "Hello"}], max_tokens=6, epochs=1
        )
        assert compact.called
        compact.reset_mock()
        draft, _ = load_drafter(tmp_path, target_model=model)
        assert isinstance(draft.backend, AlternateBackend)
        # Already bound. No registry lookup is needed in the decode loop.
        with patch.dict(backend_types(), clear=True):
            actual = [token for token, _ in _steps(model, draft)]
        assert compact.call_count == len(draft.accept_lens) > 0
        assert actual == [token for token, _ in _steps(model, None)]


@requires_metal
def test_train_restart_fit_litetree_and_use_directory(tmp_path):
    data = tmp_path / "train.jsonl"
    data.write_text(
        json.dumps({"messages": [{"role": "user", "content": "Hello"}]}) + "\n"
    )
    flags = [
        "--model",
        "tiny",
        "--algorithm",
        "solospec",
        "--iters",
        "2",
        "--data",
        str(data),
        "--max-completion-length",
        "5",
        "--block-size",
        "16",
        "--carry-top-k",
        "2",
    ]
    second = tmp_path / "second"
    with patch(
        "mlx_vlm.load", side_effect=lambda *_a, **_kw: (_bf16_target(), Tokenizer())
    ):
        assert (
            run(*parse_args(flags + ["--output-path", str(tmp_path)]))["optimizer_step"]
            == 2
        )
        restart = flags + [
            "--output-path",
            str(second),
            "--resume-adapter-file",
            str(tmp_path),
        ]
        assert run(*parse_args(restart))["optimizer_step"] == 2

    with pytest.raises(ValueError, match="LiteTree"):
        load_drafter(second)
    model = _bf16_target().eval()
    params = dict(tree_flatten(model.parameters()))
    adapter = mx.load(str(second / "adapters.safetensors"))
    path = train_litetree(
        model,
        Tokenizer(),
        second,
        [{"prompt": "Hello"}],
        draft_bits=4,
        max_tokens=6,
        epochs=1,
    )
    assert path == second / "adapters.safetensors"
    assert not (second / "lite.safetensors").exists()
    combined = mx.load(str(path))
    assert set(combined) == set(adapter) | {
        f"litetree.{k}" for k, _ in tree_flatten(LiteTreeHead(128).parameters())
    }
    for key, value in adapter.items():
        assert mx.array_equal(combined[key], value).item()
    resumed = load_solospec_adapter(_bf16_target(), path)
    trainable = dict(tree_flatten(resumed.trainable_parameters()))
    assert trainable.keys() == adapter.keys()
    for key, value in trainable.items():
        assert mx.array_equal(value, adapter[key]).item()
    assert all(params[k] is v for k, v in tree_flatten(model.parameters()))
    draft, kind = load_drafter(second, target_model=model, draft_bits=4)
    assert mx.any(draft.head.down.weight).item()
    for key, value in tree_flatten(draft.head.parameters()):
        assert mx.array_equal(value, combined[f"litetree.{key}"]).item()
    assert draft.settings["carry_top_k"] == 2
    assert kind == resolve_drafter_kind(second) == "solospec"
    decoder = draft.decoder
    for seed in (0, 1):
        opts = dict(temperature=seed, seed=seed, top_k=0, top_p=1.0)
        expected = [
            t
            for t, _ in generate_step(
                mx.array([[1, 2, 3]]), model, None, None, max_tokens=12, **opts
            )
        ]
        start = speculative_stats_snapshot(draft)
        assert [t for t, _ in _steps(model, draft, **opts)] == expected
        assert draft.decoder is decoder
        rounds, accepted, drafted = speculative_stats_since(draft, start)
        assert rounds == len(draft.accept_lens) > 0
        assert accepted == sum(draft.accept_lens) <= drafted
    with pytest.raises(ValueError, match="different target"):
        list(_steps(_bf16_target(), draft))


@requires_metal
def test_litetree_labels_include_outside_mass_and_weight_by_path():
    # Root gives equal probability to tokens 1 and 22. Only 1 is in the draft.
    ids = mx.broadcast_to(mx.arange(20), (3, 20))
    logits = mx.full((4, 24), -100.0)
    logits[0, 1] = logits[0, 22] = 0
    logits[1:, 3] = 0
    entry = _training_example(
        ids,
        mx.zeros_like(ids),
        mx.zeros((3, 128)),
        mx.array([7, 1, 2, 3]),
        mx.array([0, 1, 1, 2]),
        mx.array([[0, 0, 0, 0], [0, 1, 0, 0], [0, 2, 0, 0], [0, 1, 3, 0]]),
        mx.array([-1, 0, 0, 1]),
        logits,
    )
    np.testing.assert_array_equal(entry["rank"], [0, 1, 2, 3])
    np.testing.assert_allclose(entry["weight"], [1, 0.5, 0, 0.5])
    np.testing.assert_allclose(entry["label"].sum(axis=-1), mx.ones((4,)))
    np.testing.assert_allclose(entry["label"][0, [1, 20]], [0.5, 0.5])


@requires_metal
@pytest.mark.parametrize("bits,width", [(None, 16), (4, 16), (4, 32)])
def test_exact_generation_keeps_greedy_base_and_trained_draft_width(
    tmp_path, bits, width
):
    trainer = make_trainer(tmp_path, model=_bf16_target(), block_size=width)
    # Make the adapter observable even before the first optimizer update.
    trained = trainer.model.language_model.layers[0].self_attn.q_proj
    trained.lora_b = mx.ones_like(trained.lora_b) * 0.1
    trainer.save_adapter()
    _save_head(tmp_path)
    model = _bf16_target().eval()
    lm = model.language_model
    ids = mx.array([[1, 2, 3, 4, 5]])
    expected = [
        t
        for t, _ in generate_step(ids, model, None, None, max_tokens=25, temperature=0)
    ]
    original = lm.model.embed_tokens
    target_weights = dict(tree_flatten(lm.parameters()))
    draft, kind = load_drafter(tmp_path, draft_bits=bits, target_model=model)
    assert kind == "solospec"
    assert draft.config.block_size == width
    packed = draft.decoder.layers[0]
    assert isinstance(packed.qkv, nn.QuantizedLinear if bits else nn.Linear)
    attn = lm.layers[0].self_attn
    delta = trained.lora_a.astype(mx.float32) @ trained.lora_b.astype(mx.float32)
    query = (attn.q_proj.weight.astype(mx.float32) + trained.scale * delta.T).astype(
        mx.bfloat16
    )
    assert not mx.array_equal(query, attn.q_proj.weight).item()
    qkv = mx.concatenate([query, attn.k_proj.weight, attn.v_proj.weight])
    if bits:
        codes, scales, biases = mx.quantize(qkv, bits=4, group_size=64)
        for actual, ref in zip(
            (packed.qkv.weight, packed.qkv.scales, packed.qkv.biases),
            (codes, scales, biases),
        ):
            assert mx.array_equal(actual, ref).item()
        assert all(
            m.bits == 4
            for m in (
                packed.qkv,
                packed.out,
                packed.gate_up,
                packed.down,
                draft.decoder.embed_tokens,
            )
        )
    else:
        assert mx.array_equal(packed.qkv.weight, qkv).item()
    assert lm.model.embed_tokens is original
    assert all(target_weights[name] is w for name, w in tree_flatten(lm.parameters()))
    assert lm.layers[0].self_attn.q_proj.weight.dtype == mx.bfloat16
    with patch.object(mx, "async_eval", wraps=mx.async_eval) as submit:
        actual = [
            t
            for t, _ in generate_step(
                ids,
                model,
                None,
                None,
                temperature=0,
                max_tokens=25,
                draft_model=draft,
                draft_kind=kind,
            )
        ]
    assert actual == expected
    assert max(draft.draft_lens) == 7 and max(draft.accept_lens) <= 7
    shapes = [
        call.args[0].shape
        for call in submit.call_args_list
        if isinstance(call.args[0], mx.array)
    ]
    assert shapes.count((1, 8)) == len(draft.draft_lens)


@requires_metal
def test_top8_reduction_handles_partial_tiles_and_ties():
    from mlx_vlm.speculative.ops.solospec import top8

    mx.random.seed(3)
    scores = mx.random.randint(0, 128, (1, 3, 17113)).astype(mx.bfloat16)
    scores[0, 0, :] = 0
    expected = mx.argsort(-scores.astype(mx.float32), axis=-1)[..., :8]
    np.testing.assert_array_equal(top8(scores), expected)


def test_short_verification_carries_only_the_overlap():
    table = mx.eye(16)
    block = mx.array([[1] + [0] * 15])
    verifier = mx.eye(16)[:8][None]
    inputs = draft_embeddings(
        table.__getitem__, block, 0, verifier=verifier, kept=3, top_k=1
    )
    np.testing.assert_array_equal(inputs, table[mx.array([[1, 3, 4, 5, 6] + [0] * 11])])
    for kept in (7, 8):
        inputs = draft_embeddings(
            table.__getitem__, block, 0, verifier=verifier, kept=kept, top_k=1
        )
        np.testing.assert_array_equal(inputs, table[block])


@requires_metal
def test_tree_frontier_tracks_parent_rank_and_breaks_ties():
    from mlx_vlm.speculative.ops.solospec import grow_tree, top_indices

    mx.random.seed(6)
    x = mx.random.randint(0, 100, (7, 1027)).astype(mx.bfloat16)
    x[0] = 0
    ids = top_indices(x, 20)
    np.testing.assert_array_equal(ids, mx.argsort(-x.astype(mx.float32))[:, :20])
    # Two tied children, then the second parent has the better continuation.
    scores = mx.full((7, 20, 20), -100.0)
    scores[0, 0, :2] = -1.0
    scores[1, 0, 2] = -1.0
    scores[1, 1, 3] = -0.5
    tokens, depth, paths, parents = grow_tree(mx.array([[72]]), ids, scores)
    assert tokens.tolist()[0][:5] == [72, 0, 1, ids[1, 3].item(), ids[1, 2].item()]
    assert parents.tolist()[:5] == [-1, 0, 0, 2, 1]
    assert depth.tolist()[:5] == [0, 1, 1, 2, 2]
    assert paths[3, :3].tolist() == [0, 2, 3]


def _branching_tree():
    parents = [-1, 0, 0, 1, 3, 2, 1, 5]
    paths = [[0]]
    for i, parent in enumerate(parents[1:], 1):
        paths.append(paths[parent] + [i])
    return (
        mx.array([[0, 1, 0, 1, 1, 0, 3, 0]], mx.uint32),
        mx.array([len(path) - 1 for path in paths]),
        mx.array([path + [0] * (8 - len(path)) for path in paths]),
        mx.array(parents),
    )


@requires_metal
@pytest.mark.parametrize("length", [11, 1020, 1031, 4096])
def test_tree_verification_matches_serial_branches_and_compacts_cache(length):
    from mlx_vlm.models.qwen3.speculative_verifier import verify_block
    from mlx_vlm.speculative.cache_state import start_speculative_cache
    from mlx_vlm.speculative.ops.tree_attention import TreeAttention

    lm = _bf16_target().eval().language_model
    _, depth, paths, _ = _branching_tree()
    ids = mx.arange(11, 19)[None]
    prefix = mx.arange(length)[None] % 1024
    cache = [StaticPrefixKVCache(length + 8) for _ in lm.layers]
    lm(prefix, cache=cache)
    with start_speculative_cache(cache, 8) as txn:
        tree = TreeAttention(length, depth, paths)
        logits = verify_block(lm, ids, cache, tree=tree)
        for branch in ([0, 1, 3, 4], [0, 1, 6], [0, 2, 5, 7]):
            serial = make_prompt_cache(lm)
            lm(prefix, cache=serial)
            for i in branch:
                gold = lm(ids[:, i : i + 1], cache=serial).logits
                assert mx.array_equal(logits[:, i : i + 1], gold).item()
        DenseCache.compact_path(cache, length, branch)
        txn.commit(len(branch))
    for c, ref in zip(cache, serial):
        for x, y in zip(c.state, ref.state):
            assert mx.array_equal(x, y).item()


@requires_metal
def test_tree_noncontiguous_path_cancellation_budget_and_abort(tmp_path):
    from mlx_vlm.speculative.solospec import tree

    make_trainer(tmp_path, model=_bf16_target(), block_size=16).save_adapter()
    model = _bf16_target().eval()
    embedding = model.language_model.model.embed_tokens
    embedding.weight = mx.zeros_like(embedding.weight)
    _save_head(tmp_path)
    draft, _ = load_drafter(tmp_path, draft_bits=4)
    cache = make_prompt_cache(model.language_model)
    with patch.object(
        tree.TreeBlock, "propose", return_value=(_branching_tree(), None)
    ):
        # Zero logits force the path through nodes 0, 2, 5 and 7.
        stream = _steps(model, draft, 12, prompt_cache=cache)
        assert [next(stream)[0] for _ in range(3)] == [0] * 3
        assert all(c.offset == 3 + 4 for c in cache)
        stream.close()
        assert all(c.offset == 3 + 3 for c in cache)
        assert draft.accept_lens == [2] and draft.draft_lens == [7]
        for budget in range(1, 10):
            assert [t for t, _ in _steps(model, draft, budget)] == [0] * budget
        cache = make_prompt_cache(model.language_model)
        with patch.object(
            DenseCache, "compact_path", side_effect=RuntimeError("abort")
        ):
            with pytest.raises(RuntimeError, match="abort"):
                list(_steps(model, draft, 10, prompt_cache=cache))
        assert all(c.offset == 3 for c in cache)


@requires_metal
@pytest.mark.parametrize("bits", [None, 4])
def test_solospec_litetree_generation(tmp_path, bits):
    make_trainer(tmp_path, model=_bf16_target(), block_size=16).save_adapter()
    model = _bf16_target().eval()
    _save_head(tmp_path)
    draft, kind = load_drafter(tmp_path, target_model=model, draft_bits=bits)
    assert kind == "solospec" and isinstance(draft.head, LiteTreeHead)
    expected = [
        t
        for t, _ in generate_step(
            mx.array([[1, 2, 3]]), model, None, None, temperature=0, max_tokens=19
        )
    ]
    with patch.object(
        LiteTreeHead, "__call__", autospec=True, side_effect=LiteTreeHead.__call__
    ) as score:
        assert [t for t, _ in _steps(model, draft, 19)] == expected
        assert score.call_count == len(draft.accept_lens) > 0


@requires_metal
def test_sampled_tree_reuses_positions_after_rejected_siblings(tmp_path):
    from mlx_vlm.speculative.solospec.tree import TreeBlock

    make_trainer(tmp_path, model=_bf16_target(), block_size=16).save_adapter()
    model = _bf16_target().eval()
    _save_head(tmp_path)
    draft, _ = load_drafter(tmp_path, target_model=model)
    opts = dict(temperature=1, seed=23, top_k=0, top_p=1.0)
    serial = [
        t
        for t, _ in generate_step(
            mx.array([[1, 2, 3]]), model, None, None, max_tokens=9, **opts
        )
    ]

    def branch(start):
        # Place serial continuations along path 0 -> 2 -> 5 -> 7. Each
        # accepted leaf predicts the pending root of the following round.
        _, depths, paths, parents = _branching_tree()
        tokens = [
            (serial[start + depth] + int(i not in (0, 2, 5, 7))) % 1024
            for i, depth in enumerate(depths.tolist())
        ]
        return mx.array([tokens], mx.uint32), depths, paths, parents

    with patch.object(
        TreeBlock, "propose", side_effect=[(branch(0), None), (branch(4), None)]
    ):
        assert [t for t, _ in _steps(model, draft, 9, **opts)] == serial
        assert draft.accept_lens == [3, 3]


def test_hedge_mixes_parent_probabilities_and_tilts_only_draft_nucleus():
    from mlx_vlm.speculative.solospec.tree import hedge_scores

    prior = np.array([[[0.60, 0.25, 0.15], [0.3, 0.2, 0.5]]])
    scores = mx.log(mx.array(prior, mx.float32))
    logq = mx.log(mx.array([[0.7, 0.2, 0.1]]))
    noise = mx.log(mx.array([[1.0, 16.0, 1000.0]]))
    tilted = prior * [1, 16, 0]
    tilted /= tilted.sum(axis=-1, keepdims=True)
    for k, p in [(2, 1.0), (0, 0.85)]:
        mixed = hedge_scores(scores, logq, noise, temperature=1.0, top_k=k, top_p=p)
        np.testing.assert_allclose(
            np.array(mx.exp(mixed)), (prior + tilted) / 2, atol=1e-6
        )


def test_tree_gumbel_keys_match_serial_categorical_at_repeated_depths():
    from mlx_vlm.generate.ar import _PositionedTargetSampler

    depths = [0, 1, 1, 2, 3, 2, 2, 3]
    positions = [5 + d for d in depths]
    scores = mx.random.normal((8, 1024), key=mx.random.key(9)).astype(mx.bfloat16)
    for t, k, p in [(1.0, 0, 1.0), (0.7, 20, 0.95)]:
        sampler = _PositionedTargetSampler(temperature=t, top_k=k, top_p=p, seed=13)
        keys = sampler.keys_for_range(5, 8)
        target = sampler.sample_with_keys(scores, keys[mx.array(depths)])
        serial = [
            sampler.sample_target(
                scores[i : i + 1], row_ids=[0], positions=[pos]
            ).item()
            for i, pos in enumerate(positions)
        ]
        assert target.tolist() == serial
        if t == 1:
            noise = mx.vmap(lambda key: mx.random.gumbel((1024,), key=key))(keys)
            assert (
                mx.argmax(scores + noise[mx.array(depths)], axis=-1).tolist() == serial
            )


@requires_metal
def test_gumbel_hedging_preserves_seeded_decoding(tmp_path):
    from mlx_vlm.speculative.solospec import tree

    make_trainer(tmp_path, model=_bf16_target(), block_size=16).save_adapter()
    model = _bf16_target().eval()
    _save_head(tmp_path)
    draft, _ = load_drafter(tmp_path, target_model=model, draft_bits=4)
    outputs = []
    for seed, temp, k, p in [
        (4, 0, 0, 1.0),
        (4, 1, 0, 1.0),
        (5, 1, 0, 1.0),
        (5, 0.7, 20, 0.95),
    ]:
        opts = dict(seed=seed, temperature=temp, top_k=k, top_p=p)
        expected = [
            t
            for t, _ in generate_step(
                mx.array([[1, 2, 3]]), model, None, None, max_tokens=17, **opts
            )
        ]
        outputs.append(expected)
        with patch.object(tree, "hedge_scores", wraps=tree.hedge_scores) as mix:
            for limit in [1, 2, 8, 17]:
                assert [t for t, _ in _steps(model, draft, limit, **opts)] == expected[
                    :limit
                ]
            assert mix.called == bool(temp)
    assert outputs[1] != outputs[2]
    assert len(list(_steps(model, draft, 4, temperature=1))) == 4
    for opts in (dict(min_p=0.1), dict(sampler=mx.argmax), dict(logit_bias={4: 1})):
        with pytest.raises(ValueError, match="SoloSpec"):
            list(_steps(model, draft, 4, temperature=1, **opts))


def test_solospec_requires_head_and_compatible_target(tmp_path):
    make_trainer(tmp_path).save_adapter()
    for bits in (None, 4):
        with pytest.raises(ValueError, match="LiteTree"):
            load_drafter(tmp_path, draft_bits=bits)
    _save_head(tmp_path, 64)
    with pytest.raises(ValueError, match="BF16"):
        load_drafter(tmp_path, target_model=tiny_model())
    with pytest.raises(ValueError, match="SoloSpec"):
        load_drafter(tmp_path, draft_bits=8)
    for name in (
        "solospec_litetree",
        "solospec_hedge",
        "solospec_tree",
        "solospec_exact",
        "solospec_one_pass",
    ):
        with pytest.raises(TypeError, match="SoloSpec"):
            load_drafter(tmp_path, **{name: True})
    path = tmp_path / "other"
    path.mkdir()
    (path / "config.json").write_text('{"model_type":"eagle3"}')
    with pytest.raises(ValueError, match="SoloSpec"):
        load_drafter(path, draft_bits=4)


def test_solospec_cli_options():
    from mlx_vlm.generate.dispatch import parse_arguments

    def parse(*args):
        with patch("sys.argv", ["mlx_vlm.generate", *args]):
            return parse_arguments()

    assert parse("--draft-model", "adapter").draft_bits is None
    assert parse("--draft-model", "adapter", "--draft-bits", "4").draft_bits == 4
    for flags in (
        ["--draft-bits", "4"],
        ["--draft-model", "a", "--solospec-litetree", "head"],
        ["--draft-model", "a", "--solospec-hedge", "0.5"],
        ["--draft-model", "a", "--draft-kind", "mtp", "--draft-bits", "4"],
        ["--draft-model", "a", "--solospec-one-pass"],
        ["--draft-model", "a", "--solospec-tree"],
        ["--draft-model", "a", "--solospec-exact"],
        ["--draft-model", "a", "--no-solospec-exact"],
    ):
        with pytest.raises(SystemExit):
            parse(*flags)


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("solospec", "mask_token_id", None),
        ("solospec", "one_pass", True),
        ("solospec", "base", {}),
        ("solospec", "base", None),
        ("solospec", "block_size", 16.0),
        ("solospec", "carry_top_k", -1),
        ("lora_parameters", "rank", 0),
        ("lora_parameters", "scale", None),
    ],
)
def test_generation_rejects_invalid_adapter_metadata(tmp_path, section, key, value):
    make_trainer(tmp_path).save_adapter()
    _save_head(tmp_path, 64)
    path = tmp_path / "adapter_config.json"
    metadata = json.loads(path.read_text())
    metadata[section][key] = value
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="SoloSpec"):
        load_drafter(str(tmp_path), target_model=tiny_model())


@requires_metal
def test_generation_rejects_incompatible_requests_before_prefill(tmp_path):
    make_trainer(tmp_path, model=_bf16_target()).save_adapter()
    _save_head(tmp_path)
    model = _bf16_target().eval()
    draft, _ = load_drafter(tmp_path, kind="solospec")
    for kwargs in (
        dict(logit_bias={1: 0.1}),
        dict(kv_bits=4),
        dict(max_kv_size=256),
        dict(draft_block_size=16),
        dict(thinking_budget_criteria=object()),
    ):
        with pytest.raises(ValueError, match="SoloSpec"):
            list(_steps(model, draft, **kwargs))
    with pytest.raises(ValueError, match="text prompts"):
        list(
            generate_step(
                mx.array([[1]]),
                model,
                mx.zeros((1, 3, 12, 12)),
                None,
                temperature=0,
                draft_model=draft,
                draft_kind="solospec",
            )
        )
    with pytest.raises(ValueError, match="unpadded"):
        list(
            generate_step(
                mx.array([[0, 1]]),
                model,
                None,
                mx.array([[0, 1]]),
                temperature=0,
                draft_model=draft,
                draft_kind="solospec",
            )
        )
    with pytest.raises(ValueError, match="one unpadded"):
        list(
            generate_step(
                mx.array([[1], [2]]),
                model,
                None,
                None,
                temperature=0,
                draft_model=draft,
                draft_kind="solospec",
            )
        )


def _hybrid_target():
    from mlx_vlm.models import qwen3_5 as qwen

    mx.random.seed(21)
    text = qwen.TextConfig(
        model_type="qwen3_5_text",
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=256,
        vocab_size=1024,
        max_position_embeddings=8192,
        linear_num_value_heads=4,
        linear_num_key_heads=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
    )
    vision = qwen.VisionConfig(
        model_type="qwen3_5",
        depth=1,
        hidden_size=16,
        intermediate_size=32,
        out_hidden_size=256,
        num_heads=1,
        in_channels=3,
        patch_size=2,
        temporal_patch_size=1,
        spatial_merge_size=1,
        num_position_embeddings=4,
    )
    model = qwen.Model(
        qwen.ModelConfig(text_config=text, vision_config=vision, model_type="qwen3_5")
    )
    model.set_dtype(mx.bfloat16)
    return model.eval()


def _assert_same_prefix(actual, expected):
    for a, b in zip(actual, expected):
        for x, y in zip(a.state, b.state):
            assert mx.array_equal(x, y).item()


@requires_metal
def test_qwen35_gate_reductions_match_single_token_decode():
    from mlx_vlm.models.qwen3_5.solospec_verifier import _project_gates

    # Opposite halves expose differences in the order of FP32 accumulation,
    # even after the narrow gate projections are rounded to BF16.
    mx.random.seed(123)
    half = mx.random.normal((1, 8, 512), dtype=mx.bfloat16)
    x = mx.concatenate([half, half], axis=-1)
    weights = []
    for _ in range(2):
        w = mx.random.normal((16, 512), dtype=mx.bfloat16)
        weights.append(mx.concatenate([w, -w], axis=-1))
    for actual, w in zip(_project_gates(x, *weights), weights):
        serial = mx.concatenate([row @ w.T for row in mx.split(x, 8, axis=1)], axis=1)
        assert mx.array_equal(actual, serial).item()


@requires_metal
def test_qwen35_tree_convolution_matches_decode_at_every_node():
    from mlx_vlm.models.qwen3_5.solospec_verifier import _tree_conv

    layer = _hybrid_target().language_model.layers[0].linear_attn
    prefix = mx.random.normal((1, 3, layer.conv_dim), dtype=mx.bfloat16)
    mixed = mx.random.normal((1, 8, layer.conv_dim), dtype=mx.bfloat16)
    # The first channel is sensitive to reassociation of the four taps.
    layer.conv1d.weight[0] = 1
    prefix[0, :, 0] = mx.array([2**26, 1, -(2**26)], dtype=mx.bfloat16)
    mixed[0, :, 0] = 1
    _, depth, paths, _ = _branching_tree()
    windows = []
    outputs = []
    histories = []
    for d, path in zip(depth.tolist(), paths.tolist()):
        nodes = path[: d + 1]
        windows.append(([0, 1, 2] + [3 + i for i in nodes])[-4:])
        samples = mx.concatenate([prefix, mixed[:, mx.array(nodes)]], axis=1)
        outputs.append(layer._causal_conv1d_decode(samples[:, -4:]))
        histories.append(samples[:, -3:])
    conv, history = _tree_conv(prefix, mixed, layer.conv1d.weight, mx.array(windows))
    assert mx.array_equal(conv, mx.concatenate(outputs, axis=1)).item()
    assert mx.array_equal(history, mx.concatenate(histories, axis=0)).item()


@requires_metal
@pytest.mark.parametrize("length", [11, 1020, 1031])
def test_qwen35_paths_match_serial_logits_and_recurrent_state(length):
    model = _hybrid_target()
    lm = model.language_model
    backend = get_backend(model)
    backend.validate_target()
    _, depth, paths, _ = _branching_tree()
    ids = mx.arange(11, 19)[None]
    prefix = mx.arange(length)[None] % 1024

    def reference(branch):
        cache = lm.make_cache()
        lm(prefix, cache=cache)
        logits = [lm(ids[:, i : i + 1], cache=cache).logits[0, 0] for i in branch]
        return cache, logits

    cache, _ = reference([])
    with backend.cache.tree_transaction(cache, 8) as txn:
        logits = backend.verify_tree(ids, depth, paths, txn.cache)
        txn.commit_path([0, 2, 5, 7])
    for path in ([0, 1, 3, 4], [0, 1, 6], [0, 2, 5, 7]):
        expected, rows = reference(path)
        assert mx.array_equal(logits[mx.array(path)], mx.stack(rows)).item()
    _assert_same_prefix(cache, expected)
    txn.trim(2)
    _assert_same_prefix(cache, reference([0, 2])[0])

    with pytest.raises(RuntimeError, match="abort"):
        with backend.cache.tree_transaction(cache, 8) as txn:
            backend.verify_tree(ids, depth, paths, txn.cache)
            raise RuntimeError("abort")
    _assert_same_prefix(cache, reference([0, 2])[0])


@requires_metal
def test_qwen35_training_and_litetree(tmp_path):
    trainer = make_trainer(tmp_path, model=_hybrid_target(), block_size=16)
    backend = get_backend(trainer.model)
    weights = dict(tree_flatten(trainer.model.trainable_parameters()))
    assert len(weights) == (3 * 5 + 4) * 2
    assert set(weights) == {
        f"{n}.lora_{suffix}" for n in backend.projection_names() for suffix in "ab"
    }
    rollout = next(trainer.task.batches(trainer.train_dataset))
    prefix = [tuple(layer.state) for layer in rollout.cache]
    rollout.draft(trainer.model)
    assert all(
        x is y or mx.array_equal(x, y).item()
        for c, old in zip(rollout.cache, prefix)
        for x, y in zip(c.state, old)
    )
    trainer.train()
    resumed = load_solospec_adapter(_hybrid_target(), tmp_path)
    for key, w in tree_flatten(resumed.trainable_parameters()):
        if key.endswith("lora_b"):
            assert mx.any(w).item(), key

    model = _hybrid_target()
    train_litetree(
        model,
        Tokenizer(),
        tmp_path,
        [{"prompt": "Hi"}],
        max_tokens=8,
        epochs=1,
        draft_bits=4,
    )
    for bits in (None, 4):
        draft, _ = load_drafter(tmp_path, target_model=model, draft_bits=bits)
        for temp in (0, 1):
            opts = dict(
                temperature=temp, seed=123, top_p=1.0, top_k=0, prefill_step_size=2
            )
            serial = [t for t, _ in _steps(model, None, **opts)]
            assert [t for t, _ in _steps(model, draft, **opts)] == serial
            assert draft.accept_lens
        with pytest.raises(ValueError, match="recurrent cache"):
            list(
                _steps(
                    model,
                    draft,
                    prompt_cache=[KVCache() for _ in model.language_model.layers],
                )
            )


@requires_metal
def test_qwen35_cancellation_resumes_at_streamed_node(tmp_path):
    from mlx_vlm.speculative.solospec.tree import TreeBlock

    make_trainer(tmp_path, model=_hybrid_target(), block_size=16).save_adapter()
    _save_head(tmp_path, 256)
    model = _hybrid_target()
    lm = model.language_model
    draft, _ = load_drafter(tmp_path, target_model=model)
    cache = lm.make_cache()
    # Force the verifier's path through nodes 0,2,5,7 without changing the
    # actual logits or blanking out the recurrent state.
    with (
        patch.object(TreeBlock, "propose", return_value=(_branching_tree(), None)),
        patch(
            "mlx_vlm.speculative.solospec.tree.accepted_path", return_value=[0, 2, 5, 7]
        ),
    ):
        stream = _steps(model, draft, prompt_cache=cache)
        next(stream)
        next(stream)
        stream.close()
    serial = lm.make_cache()
    lm(mx.array([[1, 2, 3]]), cache=serial)
    for token in [0, 0]:
        lm(mx.array([[token]]), cache=serial)
    _assert_same_prefix(cache, serial)
