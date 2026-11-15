# Effective-LoRA intervention controls

This is a no-training diagnostic of the paired synthetic checkpoint, not a
natural-QA improvement claim or a new production default.

## Questions

1. Do different value memories still produce different **effective** updates,
   or do differences in A/B coordinates cancel in `B @ A`?
2. Does the update actually perturb decoder module outputs after BF16 rounding?
3. Can scaling the existing update improve generation without fitting new
   parameters or selecting settings on held-out values?

## Protocol

The input checkpoint is
`outputs/value-transfer-paired-20261115/best_weights_only.pt`.
The existing 36 train / 24 new-entity / 12 new-value cases are unchanged.

The fixed grid is `0, 0.25, 0.5, 1, 2`. Scale multiplies the composed **gate**
once; it does not multiply both A and B, which would square the intervention.
The original injector's `alpha/rank` remains unchanged. A scale above one is an
intentional intervention, not a sigmoid probability.

Select scale on training pair EM, then training F1, then lower training mean LM
loss. The last criterion breaks ties; it is not a held-out objective. Final
correct/swapped/zero-memory controls are evaluated after selection.

For each query, record:

- Free generation using the existing short-answer policy.
- Teacher-forced mean loss on the expected answer plus newline.
- Rank/log probability of the expected answer's first token after the prompt.
- Per-target prompt-time module output before/after injection.
- Observed delta relative to that module's local base output.
- Difference between the observed BF16 delta and the FP32 hook formula.

The before-hook is prepended before the injector; the after-hook observes the
actual returned output. Local base output uses inputs already influenced by
earlier adapted layers. This is **not** a whole-model no-memory activation
comparison or a trace of every generation step.

## Effective geometry

The exact Gram matrix of flattened effective updates is computed without
materializing the large dense updates:

```text
<B1 A1, B2 A2> = sum((B1.T B2) * (A1 A2.T))
```

Each target's gate and `alpha/rank` are included once per update. Unlike a factor
sketch, this calculation is invariant to a change of low-rank basis. Tests
compare it with dense updates and equivalent factorizations.

Nearest labeled prototypes in this space still identify all known-value
cross-entity queries (24/24) and all labeled new-value probe queries (8/8).
The latter deliberately uses labeled evaluation prototypes from one entity.
**This is identity retrieval, not open-vocabulary answer generation.**

## Observed run: 2026-11-15

Output: `outputs/effective-injection-20261115`.
No training was performed. Training-only calibration selects **scale 0.5**.

| Train scale | Generation EM | Pair EM | Mean LM loss | Median local last-token delta/base |
|---|---:|---:|---:|---:|
| 0 | 0% | 0% | 13.4514 | 0 |
| 0.25 | 91.67% | 83.33% | 0.0934 | 0.348 |
| 0.5 | 91.67% | 83.33% | 0.0610 | 0.801 |
| 1 | 91.67% | 83.33% | 0.0697 | 1.644 |
| 2 | 91.67% | 83.33% | 0.0732 | 3.302 |

At the selected scale:

| Split | EM | Pair EM | Mean expected-answer LM loss |
|---|---:|---:|---:|
| train (36) | 91.67% | 83.33% | 0.0610 |
| new entity (24) | 91.67% | 83.33% | 0.0798 |
| new value (12) | 0% | 0% | 13.8432 |

The new-entity EM at the original scale 1 was 87.50%. This one-checkpoint
comparison does not establish a generally better deployment scale.

For new values, zero-memory loss is 11.8018, lower than 13.8432 with the selected
memory. The median correct first-token rank remains 86,483.5. The failure is not
merely postprocessing an otherwise-correct answer.

At scale 0.5 on the new-value cases, median local last-token delta/base is 0.760;
median BF16 rounding relative error is approximately 0.0058. These measurements
do not support explaining the failure as all deltas vanishing in BF16.

## Interpretation and next decision

- The effective updates remain distinguishable in this small labeled probe.
- The injected updates substantially affect decoder outputs.
- Scaling can change transfer to new entities, but does not solve new values.
- New-value teacher-forced loss is poor too; simply changing a stop rule or
  greedy decoding is unlikely to address the core issue demonstrated here.
- This is consistent with learning a limited value-to-decoder mapping, but it
  does not causally identify one faulty layer or establish the full mechanism.

Keep production defaults unchanged. A next training experiment should compare
an explicit value/token-alignment or token-preserving path against the same
train-only-selected parameter-memory path, on a fresh development holdout.
Treat that as a research deviation, not a verified repair of the paper method.

## Reproduce and verify

```bash
HF_HUB_OFFLINE=1 WANDB_MODE=disabled uv run python scripts/run_effective_injection_controls.py \
  --output outputs/effective-injection-NEW

uv run pytest tests/test_injection_controls.py
uv run pytest -m "not distributed and not molab"
```

The output directory must be new. The run has a 20-minute cooperative budget,
captures sources and protected hashes, and writes calibration, geometry,
generation, teacher-forced scores and layer traces. It changes no weights.

Verification: **417 passed, 3 deselected**, excluding distributed and multi-GPU
markers. A single checkpoint and tiny synthetic template family remain major
limitations; first-token ranks are not full-answer probabilities.
