# Memory retention controls and explicit text reader

## What was measured

On the same 100 answerable SQuAD validation questions:

| Evidence path | Answer F1 | EM |
|---|---:|---:|
| exp01 checkpoint 608, compiled routed memory | 6.49% | 2% |
| exp01 checkpoint 608, compiled oracle gold memory | 7.40% | 3% |
| Frozen base + full source context | 84.44% | 74% |
| Frozen base + oracle gold atom text | 80.75% | 72% |
| Frozen base + oracle encoder-visible atom text | 80.75% | 72% |
| Frozen base + routed encoder-visible atom text | 72.95% | 67% |

The final three controls were run in `outputs/memory-retention-20261115`.
Oracle conditions use gold atom IDs and are not deployable retrieval. The routed
condition replays atom IDs from the previous checkpoint-608 evaluation; it does
not rerun or change the router.

Encoder-visible text is independently tokenized/truncated to the actual
96-token atom budget and decoded for the base reader. Full and truncated
oracle-text predictions are compared separately; matching aggregate scores
alone do not prove all representations are identical.

99/100 oracle contexts and 98/100 routed contexts contain at least one normalized
reference string. This is only a lexical check. For example, a reference word
can be absent while the context expresses the same fact numerically.

**Interpretation:** the selected atoms contain useful evidence which the frozen
model can read as tokens. The compiled-memory path does not provide comparable
QA quality. This localizes an evidence-path problem more strongly than a pure
retrieval problem, but does not identify one defective layer or prove a single
root cause.

## Post-hoc representation probes

The paired synthetic checkpoint was inspected at six stages:

- Frozen early-layer mean pooling.
- Frozen last-token representation, selected without gold answer spans.
- Trained encoder projection.
- Compiler latent.
- Compiler routing keys.
- A deterministic sketch of LoRA factor coordinates.

Nearest labeled prototypes recover the value identity across entities at every
stage, including the four values unseen during fitting. The new-value probe has
four candidates and eight queries; its prototypes deliberately use labeled
held-out-value representations from one entity.

**This is not an open-vocabulary generation result.** It shows distinguishable
value-related structure under this tiny labeled-prototype diagnostic. The
synthetic decoder still scored 0/12 on unseen-value generation. Cosine proximity
or identity retrieval does not establish that arbitrary values are decodable,
and a factor sketch is not the full effective LoRA `BA` update.

The current evidence does not support saying mean pooling erased all value
identity. The next controlled experiment should examine how the decoder reads
the injected update, rather than replace pooling solely because vectors have
high cosine similarity.

## Explicit token-evidence reader

`doc_to_atom.inference.atom_text.AtomTextReader` is an **opt-in control or
fallback**, not a replacement for the parameter-memory method:

```python
from doc_to_atom.inference.atom_text import AtomTextReader

system.eval()
reader = AtomTextReader(system.base_model, tokenizer, system.injector)
answer = reader.answer(
    question,
    record.atoms,
    selected_atom_ids,  # obtained from retrieval, never inferred from QA gold here
    max_atom_tokens=96,
    max_new_tokens=128,
)
```

The reader:

- Requires explicit selected atom IDs; it performs no retrieval or gold lookup.
- Uses only the selected atom content, in selection order.
- Applies the per-atom token limit before constructing the prompt.
- Rejects an active compiled-memory scope and model training mode.
- Reports `reader_mode=atom_text`, `evidence_mode=token_context`,
  `compiled_memory_used=false` and `reader_protocol=selected_atom_text_v1`.
- Never silently catches a compiled-memory failure or changes `QueryEngine`.

This mode spends prompt tokens and does not meet a parameter-only memory claim.
No refusal/null-weight policy is inferred: the base reader answers or refuses
from the supplied textual evidence. The validation controls above assess
answerable questions only; a deployment choice needs separate irrelevant-probe,
latency, and token-cost evaluation.

## Reproduce

With the cached model and prior runs available:

```bash
HF_HUB_OFFLINE=1 WANDB_MODE=disabled uv run python scripts/run_memory_retention_controls.py \
  --output outputs/memory-retention-NEW
```

The output folder must be new. This script performs no training. It writes
predictions, token diagnostics, text metrics, feature tensors, labeled-prototype
probe results, source snapshots and protected-input hashes. It uses a
20-minute cooperative budget and never overwrites original data or checkpoints.

After extracting the reusable reader, a second verification run uses the same
controls in `outputs/memory-retention-reader-20261115`.

All **300/300 predictions** (100 per text condition) match the first control
run exactly. This verifies the reusable reader on these controls, not broad
production readiness. The test suite reports **408 passed, 3 deselected** with
distributed and multi-GPU markers excluded. Original data and protected
checkpoint/summary artifacts retain their hashes.

Tests:

```bash
uv run pytest tests/test_atom_text_reader.py tests/test_memory_controls.py
uv run pytest -m "not distributed and not molab"
```
