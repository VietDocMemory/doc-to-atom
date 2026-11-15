# Explicit atom-text reader mode

`QueryEngine` and `doc2atom-evaluate` now support an explicit token-evidence
reader. **`compiled` remains the default.** This does not repair or replace the
parameter-memory method automatically.

## Evaluate through the normal checkpoint pipeline

Use a fresh output root, not the original training run:

```bash
uv run doc2atom-evaluate \
  --config outputs/molab-unified/squad_molab/four_stage_aligned/exp01/config/resolved.yaml \
  --data data/squad_molab_atoms.jsonl \
  --source data/squad_molab_raw.jsonl \
  --checkpoint outputs/molab-unified/squad_molab/four_stage_aligned/exp01/checkpoints/best.json \
  --split validation \
  --reader-mode atom_text \
  --wandb-mode disabled \
  --output outputs/atom-text-NEW/predictions/validation.jsonl
```

The checkpoint is still loaded with its configuration fingerprint checks.
The original encoder/router selects atoms; text generation uses only those
selected atoms. `data.max_atom_tokens` controls each atom's truncation budget.
The reranker stays enabled unless `--no-reranker` is explicitly requested.

The compiler still builds bank keys for the existing router, and may compute
unused factors in that bank. `compiled_memory_used=false` means **no compiled
adapter is injected during answer generation**, not that the compiler was never
executed.

The null routing weight is recorded as a routing diagnostic but is **not**
applied to text evidence or converted into a refusal threshold. The base reader
must answer/refuse from the selected text. This behavior is recorded explicitly.

## Inference API

```python
system.eval()
result = engine.answer(
    question, bank,
    top_k=8,
    reader_mode="atom_text",
    max_atom_tokens=96,
    max_new_tokens=128,
)
```

Omit `reader_mode` to preserve compiled generation. An unknown mode raises an
error instead of silently falling back. Text mode neither composes a LoRA
adapter nor enters its injection scope, and rejects a pre-existing active scope.

## Provenance

Prediction rows, evaluation settings and metrics distinguish:

| Field | Compiled | Atom text |
|---|---|---|
| `reader_mode` | `compiled` | `atom_text` |
| `evidence_mode` | `parameter_memory` | `token_context` |
| `compiled_memory_used` | true | false |
| `null_weight_applied_to_generation` | true | false |
| `prompt_id` | `doc2atom_qa_v1` | `doc2atom_atom_text_v1` |

The reusable reader also records `reader_protocol=selected_atom_text_v1` and
context token counts. Adapter norm is zero for text generation.

Score saved predictions without a reader-selection flag:

```bash
uv run doc2atom-evaluate \
  --predictions outputs/atom-text-NEW/predictions/validation.jsonl \
  --data data/squad_molab_atoms.jsonl \
  --source data/squad_molab_raw.jsonl
```

Score-only mode preserves stored reader provenance and rejects mixed reader
metadata across rows. `--reader-mode` is for generation, not relabeling existing
predictions.

## Bounded verification harness

```bash
HF_HUB_OFFLINE=1 WANDB_MODE=disabled uv run python scripts/run_atom_text_evaluation.py \
  --output-root outputs/atom-text-cli-NEW
```

This exp01-specific harness evaluates all 100 answerable validation questions
and 200 synthetic irrelevant probes through the actual CLI path. It captures
source snapshots, protected data/run hashes and logs, with a 600-second child
deadline. Use the general CLI above for other runs.

An initial launcher incorrectly used `python -m doc_to_atom.evaluation.cli`;
that module does not call `main()` as a module entrypoint. The failed run is
preserved at `outputs/atom-text-cli-20261115`. The corrected harness explicitly
calls the console entry function and is covered by an executable `--help`
regression test. The corrected evaluation uses
`outputs/atom-text-cli-v2-20261115`.

This mode consumes prompt tokens. It must not be reported as parameter-only
memory compression. Synthetic refusal probes are a limited diagnostic, not a
general unanswerable benchmark.

## Verified result: 2026-11-15

The corrected CLI run completed on 100 answerable validation questions and
200 synthetic irrelevant probes, using checkpoint 608 and the existing
reranker/router:

| Metric | Existing compiled reader | Explicit atom-text reader |
|---|---:|---:|
| Answer F1, 100 answerable | 6.49% | 72.95% |
| Answer EM, 100 answerable | 2% | 67% |
| False refusals | 28/100 | 10/100 |
| False answers on synthetic probes | 8/200 | 11/200 |
| Refusal F1 | 91.43% | 94.74% |
| Gold-atom recall@8 | 98.5% | 98.5% |

This is a different evidence-access mode, not an improvement of the compiled
parameter-memory checkpoint. The extra three false answers on synthetic probes
are a real trade-off; do not present answer-F1 gains without it.

The reported question-loop latency excludes bank construction and model loading,
so it must not be described as end-to-end deployment latency.

The protocol counts every non-refusal on an irrelevant probe as a false answer,
including blank output. The 11 atom-text cases contain one blank; the eight
compiled cases contain two blanks.

The compiled-default regression was also run after the integration, using the
normal CLI **without** a `--reader-mode` flag. It retained F1 6.49%, EM 2% and
the original refusal confusion matrix. Both readers selected the same atoms
as the previous evaluation for all 300 questions. The compiled rerun matches
299/300 previous prediction strings; the aggregate metrics are unchanged, so
bitwise generation reproducibility is not claimed.

Final selected suite: **435 passed, 3 deselected**. Explicit distributed and
multi-GPU gates were excluded. Saved CLI predictions were source-joined and
rescored successfully for both modes; the two-arm alignment schedules and
checkpoint selection were audited separately.

Compiled-default regression harness:

```bash
HF_HUB_OFFLINE=1 WANDB_MODE=disabled uv run python scripts/run_atom_text_evaluation.py \
  --output-root outputs/compiled-default-NEW \
  --reader-mode compiled
```

The harness omits the native CLI reader flag in that case, specifically to
exercise the production default.
