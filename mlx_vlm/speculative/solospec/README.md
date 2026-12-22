# Adding a SoloSpec backend

For training and generation commands, see the [training guide](../../../docs/training.md#solospec)
and [usage guide](../../../docs/usage.md#solospec).

Implement [SoloSpecBackend](backend.py) in `models/<family>/solospec.py` and
register the model's `config.model_type` in `backend_types()`. The trainer,
LiteTree collection and inference use that same registration. See
[Qwen3](../../models/qwen3/solospec.py) for full attention and
[Qwen3.5](../../models/qwen3_5/solospec.py) for a hybrid decoder.

- Declare the mask token and projection suffixes. For heterogeneous stacks,
  use `layer_projections(index)` to select the subset on each layer. Map each layer
  and suffix to the exact LoRA module path used by the checkpoint. Supply
  the target embedding, dimensions and training forward if the default
  language model layout differs.
- Reject unsupported target layouts in `validate_target()`. Build the draft
  decoder once, keeping folded or quantized projections private to the draft.
- Return one hidden vector and one row of vocabulary logits for each
  non-root level from `draft()`. The current tree has eight nodes, so these
  arrays have shapes `[7, hidden_size]` and `[7, vocab_size]`.
- In `verify_tree()`, append all nodes in proposal order and return
  `[8, vocab_size]` logits. Each node sees the prefix and its own path.
  Match the serial target's arithmetic, including reductions that affect
  ties. The shared tree code selects the path and commits it.
- Reuse [DenseCache](cache.py) for full, append-only KV layers. Other state
  layouts need their own prefix views, rollback and path compaction.
  The training transaction commits a linear prefix. A tree transaction
  exposes scratch state through `txn.cache`, commits node indices with
  `commit_path(path)` and handles stream cancellation with `trim(count)`.
  [HybridCache](../../models/qwen3_5/solospec_cache.py) retains recurrent
  states by node until the caller finishes consuming the accepted path.

Keep LiteTree ranking, sampling, prediction carry and acceptance in the
shared code. Exercise both training stages, then compare greedy and seeded
generation against the serial model. Test noncontiguous paths, cancellation
and EOS as in [the SoloSpec tests](../../tests/test_training_solospec.py).
