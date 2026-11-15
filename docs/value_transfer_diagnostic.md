# Answer-value transfer diagnostic

This extends the minimal conflicting-document control without changing its
default dataset or any production training defaults.

## Question

Can an oracle single-atom memory compiler generate answer values absent from
training, rather than merely select among a small learned output vocabulary?

## Protocol

`--dataset-variant value_diverse` provides:

| Split | Cases | Archive names | Answer values |
|---|---:|---|---|
| train | 36 | Neral, Veska, Tolun | 12 training values |
| heldout_entity | 24 | Pevrin, Zorath | The same 12 training values |
| heldout_value | 12 | Neral, Veska, Tolun | 4 evaluation-only values |

Training values: copper, violet, scarlet, emerald, indigo, ivory, crimson,
cobalt, magenta, olive, coral, beige.

Evaluation-only values: ochre, teal, maroon, sienna. These are distinct from the
minimal diagnostic's silver/amber values, which had already been inspected.
They are unseen **during this experiment's fitting**, not necessarily absent
from the frozen base model's pretraining.

Each archive has several two-document conflicting pairs. Pair identity includes
the split, entity and unordered pair of values. Both members have identical
questions, distinct document-dependent answers, and the same pair identity after
swapping. Scoring rejects incomplete pairs and mixed memory conditions.

The canonical question template and single-atom document template remain fixed
to isolate value diversity. This is not an experiment in relation diversity or
natural QA.

```bash
HF_HUB_OFFLINE=1 WANDB_MODE=disabled uv run python scripts/run_counterfactual_memory.py \
  --config outputs/molab-unified/squad_molab/four_stage_aligned/exp01/config/resolved.yaml \
  --output outputs/value-transfer-diverse-NEW \
  --dataset-variant value_diverse \
  --max-steps 400
```

For the matched-maximum-exposure paired-update control:

```bash
HF_HUB_OFFLINE=1 WANDB_MODE=disabled uv run python scripts/run_counterfactual_memory.py \
  --config outputs/molab-unified/squad_molab/four_stage_aligned/exp01/config/resolved.yaml \
  --output outputs/value-transfer-paired-NEW \
  --dataset-variant value_diverse \
  --update-unit conflicting_pair \
  --max-steps 200
```

Each paired update accumulates the mean of the two LM losses before gradient
clipping and a single optimizer step. Both cases use their own correct memory,
but the query is identical and their answers conflict. The original control
uses 400 single-example updates; the paired control uses at most 200 two-example
updates. Both have at most 400 example exposures. The number of optimizer steps
and checkpoint opportunities differ, so this is not a fully equivalent training
schedule.

Fresh memory modules, frozen Gemma, oracle selection, LM-only loss, AdamW
`1e-4`, clip `1.0`, and generation up to 32 tokens. Checkpoint selection uses
training pair EM then training F1 every 40 updates; holdouts are evaluated only
after selection. Two consecutive perfect training-pair checks allow early stop.
The cooperative wall-time budget is 20 minutes.

Artifacts include a source snapshot, dataset, code hashes, train/held-out value
sets, generated token diagnostics, learning curve, metrics and weights-only
checkpoint. The existing run directories and original data are never reused as
output destinations.

## Interpretation

- Score swapped memory against the answer in the document actually supplied.
- Report instance and pair EM, not just teacher-forced loss.
- Report unseen entities separately from unseen answer values.
- A higher score here cannot establish natural QA performance.
- Compared with the minimal run, both training diversity and the maximum update
  budget differ. The held-out value sets differ too. Do not attribute score
  differences solely to value diversity.
- A single-seed, fixed-template diagnostic is a development gate, not a blind
  final benchmark. Keep any future final evaluation separate from iterative
  design decisions.

## Observed results: 2026-11-15

Both runs used seed `20261116`, the same 72 cases and 400 actual example
exposures. Selection used training metrics only.

| Metric | Single-example updates | Conflicting-pair updates |
|---|---:|---:|
| Updates completed | 400 | 200 |
| Best training-selected update | 360 | 200 |
| Train EM (36 cases) | 75.00% | 91.67% |
| Train pair EM (18 pairs) | 50.00% | 83.33% |
| Held-out entity EM (24 cases) | 75.00% | 87.50% |
| Held-out entity paraphrase EM | 75.00% | 83.33% |
| Held-out value EM (12 cases) | 0.00% | 0.00% |
| Held-out value paraphrase EM | 0.00% | 0.00% |
| Frozen base + full context, all splits | 100% | 100% |

Swapped-memory following EM matches correct-memory EM in each split. No-memory
EM is zero in both runs. The paired run has one blank on the held-out-value
correct-memory control.

The paired schedule improves the observed fit and entity transfer in this one
seed, but answer-value transfer remains unsolved. Do not interpret it as a
general QA improvement or evidence that the compiler can copy arbitrary values.
Changing optimizer-step counts and sampling units also prevents attributing
the difference to paired gradients alone.

Outputs:

- `outputs/value-transfer-diverse-20261115`
- `outputs/value-transfer-paired-20261115`

The notebook's `value_transfer_results` cell reads these artifacts without
launching training. Source snapshots preserve the code used by each run.

Verification after the paired-update implementation: **391 passed, 3
deselected** with the explicit distributed and multi-GPU markers excluded.
Production training defaults remain unchanged.

### Next decision

Do not scale the present oracle LM-only recipe to the full natural-QA run yet.
First inspect value information retained by the pooled encoder versus the
compiler output, and compare a token-preserving encoding/injection control on a
new answer-value-disjoint development split. These are hypotheses to test,
not established causes of the current failure.
