# Value-embedding alignment ablation

This is an explicit research deviation. It is not enabled by production
training defaults and is not a verified repair of the parameter-memory method.

## Hypothesis

Effective-update probes distinguish unseen values, but the decoder still fails
to generate them. An auxiliary loss could encourage the compiler's latent
geometry to align with the frozen LM vocabulary geometry.

This hypothesis is tested, not assumed true. An alignment-head score is not
itself evidence of correct answer generation.

## Predeclared two-arm protocol

| Setting | Both arms |
|---|---|
| Seed | 20261119 |
| Initial memory modules | Identical fresh copies |
| Training schedule | Identical precomputed conflicting-pair updates |
| Updates | 400, no early stop |
| Example exposures | 800 per arm |
| Optimizer | AdamW, LR `1e-4`, weight decay 0 |
| Clip | Global gradient norm 1 |
| Inference | Oracle one-atom selection, original injection scale |
| Selection | Train pair EM, then train F1; earliest tie |
| Generation | Existing short-answer policy, max 32 new tokens |

`lm_only` fits the LM loss. `lm_value_alignment` fits:

```text
LM loss + 0.1 * (1 - cosine(head(compiler_latent), frozen_value_target))
```

The auxiliary head is a bias-free linear map from compiler latent dimension to
the frozen output-embedding dimension. Its target is the mean frozen
output-embedding vector of **all answer tokens**, excluding newline and special
tokens. Targets are detached; no gradients enter the base model. This
value-level mean target is not full token-sequence reconstruction.

Both arms average losses over the two examples before clipping and updating.
The treatment's auxiliary head participates in its global gradient clipping;
this is part of the intervention. The head is never used to generate answers.

## Fresh development holdout

`evaluation/alignment_cases.py` preserves the 36 training examples with 12
training values, but replaces previously inspected holdout values and entity
names:

- 24 held-out-entity cases: **Kelrin, Dovath**.
- 12 held-out-value cases: **plum, salmon, khaki, azure**.
- All four evaluation-only values are disjoint from training and the previously
  inspected minimal/diverse value holdouts.

These are unseen during this fitting, not necessarily absent from Gemma's
pretraining. They remain a tiny synthetic development set, not a blind natural
QA test.

The training target cache is constructed **only from training values**.
The runner asserts train split/value membership before every backward pass.
Evaluation alignment cosines use labels only for post-hoc scoring and never
enter optimizer steps or checkpoint selection. At generation, the model gets
only the question and the compiled atom memory, not an answer embedding, answer
text, auxiliary-head prediction, or closed candidate list.

## Controls

- Correct memory.
- Conflicting same-entity memory: score following the supplied document
  separately from matching the original document.
- No memory.
- Correct memory with the evaluation-only paraphrase.
- Frozen base with full text context on the fresh dataset.

No-memory predictions are compared with the frozen-base baseline after each
arm. Paired schedules and per-update case IDs are saved so exposure matching and
holdout isolation can be audited.

## Run

```bash
HF_HUB_OFFLINE=1 WANDB_MODE=disabled uv run python scripts/run_value_alignment_ablation.py \
  --output outputs/value-alignment-NEW \
  --max-steps 400
```

The output directory must not exist. A 20-minute cooperative budget covers both
arms. Each arm saves a diagnostic weights-only checkpoint, generation metrics,
predictions and training logs. Original data, configs and previous checkpoints
are hashed and never used as output destinations.

```bash
uv run pytest tests/test_value_alignment.py
uv run pytest -m "not distributed and not molab"
```

## Decision rule

Report generation EM and pair EM on both entity and value holdouts, not just
training loss or alignment cosine. Do not promote the auxiliary objective to
the full experiment merely because its head aligns training values. One seed
can motivate a follow-up, but cannot establish stable improvement.

## Observed run: 2026-11-15

Output: `outputs/value-alignment-ablation-20261115`.
Both arms completed 400 paired updates / 800 example exposures.
Both selected step 320 using training metrics only.

| Metric | LM-only | LM + alignment, weight 0.1 |
|---|---:|---:|
| Train EM / pair EM | 100% / 100% | 100% / 100% |
| Fresh entity EM / pair EM | 100% / 100% | 100% / 100% |
| Fresh value EM / pair EM | 0% / 0% | 0% / 0% |
| Fresh value paraphrase EM | 0% | 0% |
| No-memory EM, all splits | 0% | 0% |

The frozen base with full text context scored 100% EM on all three fresh splits.
Swapped-memory following matched correct-memory EM. All 72 no-memory
predictions remained identical to the base baseline after each arm.

In the treatment arm, mean post-hoc alignment cosine was approximately 0.7381
on train, 0.7274 on fresh entities, and 0.2580 on fresh values. The head's
improved fit to training targets did not yield new-value generation.

**Decision:** do not promote this auxiliary objective to production training.
This negative result applies to the specified mean-value embedding target,
linear head, weight 0.1, dataset and budget. It does not rule out every
token-alignment method or a token-preserving architecture.

Selected regression suite after adding the ablation: **425 passed, 3
deselected**, with distributed and multi-GPU markers excluded. The subsequent
reader-CLI work has a separate test record.
