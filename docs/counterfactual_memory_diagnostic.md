# Counterfactual memory diagnostic

This is a bounded synthetic diagnostic, **not a SQuAD benchmark** or a replacement
for validation on document-disjoint natural QA.

## Why

The initial four-example oracle experiment answered 4/4 training questions with
correct memory but still answered 3/4 after swapping unrelated documents. A
shared adapter could memorize question-answer associations without reading the
specific supplied memory.

The new control assigns two contradictory access codes to each fictional
archive. Both instances have an **identical question**; only the supplied
single-atom document changes. A constant answer can score 50% instance EM but
cannot pass pair EM.

## Dataset and separation

`evaluation/counterfactual.py` creates 16 synthetic cases:

| Split | Cases | What is held out |
|---|---:|---|
| train | 6 | Three archive names × two access-code values |
| heldout_entity | 4 | Two new archive names, same training values |
| heldout_value | 6 | Training names with two unseen values |

Each case has a fixed evaluation-only paraphrase. Training uses only the
canonical questions from the six training cases. No original SQuAD records or
atom files are altered. Synthetic records explicitly do not claim source-QA
provenance.

## Run

From the repository, with the previously cached Gemma model:

```bash
HF_HUB_OFFLINE=1 WANDB_MODE=disabled uv run python scripts/run_counterfactual_memory.py \
  --config outputs/molab-unified/squad_molab/four_stage_aligned/exp01/config/resolved.yaml \
  --output outputs/counterfactual-memory-NEW \
  --max-steps 200
```

The output directory must not exist. Fresh memory modules, oracle single-atom
selection, LM-only loss, AdamW `1e-4`, zero weight decay, gradient clipping `1.0`,
and a 20-minute cooperative budget are used. The frozen model stays in eval mode.
Generation is capped at 32 new tokens.

Every 40 steps, training generation is evaluated. The best checkpoint is chosen
by **training pair EM, then training F1**. Held-out results are never used for
training or checkpoint selection. Two perfect training-pair checks stop early.
The saved weights-only artifact is not an exact-resume checkpoint.

## Reading the controls

- `correct`: supplied memory matches the original document.
- `swapped`: supplied memory is the contradictory document **for the same
  entity and identical question**. A memory-following model should now output
  the alternative value. Score this using `supplied_memory_em`, not
  `original_em`.
- `none`: no injected memory; supplied-memory metrics are undefined.
- `paraphrase`: correct memory with the evaluation-only question wording.
- `base_*_context`: frozen model with the synthetic document in the prompt,
  providing a readability/task sanity check.

`pair_original_em` requires both contradictory cases of an entity to match their
original documents; `pair_supplied_memory_em` requires both to follow the actual
supplied memory. Report both instance and pair metrics. A high training score
alone does not establish transfer to new entities, values, or question wording.

## Artifacts and safeguards

- `dataset.json`, `manifest.json`: synthetic cases, seed, hashes and protocol.
- `train_log.jsonl`, `metrics/`, `predictions/`: losses, generation scores and
  token diagnostics.
- `summary.json`: baseline, final controls, training evaluations and limitations.
- `status.json`: current phase or failure.
- Protected source data/config/previous summary are SHA-256 checked at the end.

Tests:

```bash
uv run pytest tests/test_counterfactual_controls.py
uv run pytest -m "not distributed and not molab"
```

The second command excludes explicit distributed and multi-GPU gates; do not
describe it as a complete distributed test run.

## Observed run: 2026-11-15

Output: `outputs/counterfactual-memory-20261115`.
Seed: `20261116`. Best training-selected checkpoint: step 80; stopped at step
120 after two perfect training-pair checks.

| Split | Correct-memory EM | Pair EM | Swapped-memory following EM | Paraphrase EM | No-memory EM |
|---|---:|---:|---:|---:|---:|
| train (6) | 100% | 100% | 100% | 100% | 0% |
| heldout_entity (4) | 100% | 100% | 100% | 100% | 0% |
| heldout_value (6) | 0% | 0% | 0% | 0% | 0% |

Frozen base + full context: 100% EM on all three splits.

The identical-query conflicting pairs rule out a constant question-only answer
on the successful controls. The model can condition on these document memories.
However, the held-out-value failure means the experiment does **not** establish
general-purpose reading/copying of arbitrary memory content. It also does not
establish improved natural QA quality. One seed and a tiny template family are
important limitations.

The next gate is value transfer: train with a wider range of answer values and
relations while keeping answer-value-disjoint cases and unseen phrasing for
evaluation. Do not use the present held-out scores to select checkpoints.
Only after that gate should router/probe/distillation/regularization losses be
added one at a time.

Verification for this change: **382 passed, 3 deselected**, excluding
`distributed` and `molab` markers. Original data, config and the previous
follow-up summary retained their protected hashes. No production training
defaults were changed.
