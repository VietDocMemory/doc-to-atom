"""Bounded oracle LM-only memory correspondence experiment.

Synthetic train/holdout controls only. Never rewrites original data or runs.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import logging
from pathlib import Path
import random
import time
import traceback

import torch
from torch.nn import functional as F
import yaml

from doc_to_atom.evaluation.counterfactual import (
    build_counterfactual_cases, score_counterfactual_rows, counterfactual_training_units,
)
from doc_to_atom.inference.answer_format import build_qa_prompt, generate_short_answer
from doc_to_atom.training.factory import build_system
from doc_to_atom.training.loop import _memory, _causal_example, _answer_logits
from doc_to_atom.training.protocol import training_texts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261116)
    parser.add_argument("--dataset-variant", choices=["minimal", "value_diverse"], default="minimal")
    parser.add_argument("--update-unit", choices=["example", "conflicting_pair"], default="example")
    args = parser.parse_args()
    if not 1 <= args.max_steps <= 400:
        parser.error("--max-steps must be between 1 and 400")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    started = time.monotonic()
    config = yaml.safe_load(args.config.read_text())
    paths = [root/"data/squad_molab_atoms.jsonl", root/"data/squad_molab_raw.jsonl",
             args.config.resolve(), root/"outputs/exp01-followup-20261115/summary.json"]
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    protected = {str(p): sha(p) for p in paths}

    def save(name, value):
        p = out/name
        p.parent.mkdir(parents=True, exist_ok=True)
        temporary = p.with_suffix(p.suffix+".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n")
        temporary.replace(p)

    def phase(name, **detail):
        save("status.json", {"phase": name, **detail})
        print("PHASE", name, detail, flush=True)

    def budget():
        if time.monotonic()-started > 1200:
            raise TimeoutError("20-minute experiment budget exceeded")

    cases = build_counterfactual_cases(args.dataset_variant)
    train = [c for c in cases if c.split == "train"]
    units = counterfactual_training_units(train, args.update_unit)
    source_paths = [
        Path(__file__), root/"src/doc_to_atom/evaluation/counterfactual.py",
        root/"src/doc_to_atom/inference/answer_format.py",
    ]
    for path in source_paths:
        snapshot = out/"source_snapshot"/path.relative_to(root)
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(path.read_bytes())
    save("dataset.json", [asdict(c) for c in cases])
    save("manifest.json", {
        "seed": args.seed, "protected_sha256": protected, "synthetic_only": True,
        "dataset_variant": args.dataset_variant,
        "update_unit": args.update_unit,
        "examples_per_update": len(units[0]),
        "maximum_example_exposures": args.max_steps * len(units[0]),
        "split_counts": {split: sum(c.split == split for c in cases)
                         for split in dict.fromkeys(c.split for c in cases)},
        "train_values": sorted({c.answer for c in cases if c.split == "train"}),
        "heldout_values": sorted({c.answer for c in cases if c.split == "heldout_value"}),
        "objective": "oracle_gold_LM_only", "lr": 1e-4, "max_steps": args.max_steps,
        "fresh_initialization": True, "checkpoint_selection": "train_pair_em_then_train_f1",
        "holdouts_used_for_training_or_checkpoint_selection": False,
        "code_sha256": {str(p.relative_to(root)): sha(p) for p in source_paths},
    })
    system = None
    try:
        torch.set_num_threads(4)
        torch.manual_seed(args.seed)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for this bounded experiment")
        phase("load_model")
        system, tokenizer, _ = build_system(config, enable_reranker=False)
        device = next(system.base_model.parameters()).device
        system.eval()
        for case in cases:
            ids = tokenizer(case.record().context, truncation=True,
                            max_length=config["data"]["max_atom_tokens"])["input_ids"]
            visible = tokenizer.decode(ids, skip_special_tokens=True)
            if case.answer not in visible:
                raise ValueError("Synthetic answer truncated out of atom encoder input")

        def compose(case):
            bank = _memory(system, tokenizer, case.record(), config)
            return system.composer(bank, torch.tensor([0], device=device),
                                   torch.ones(1, device=device))

        @torch.inference_mode()
        def evaluate(name, selected, mode, paraphrase=False):
            system.eval()
            rows = []
            for case in selected:
                budget()
                question = case.paraphrase if paraphrase else case.question
                supplied = case.swapped() if mode == "swapped" else case
                prompt = build_qa_prompt(
                    question, context=case.record().context if mode == "context" else None,
                )
                if mode in {"correct", "swapped"}:
                    with system.injector.activate(compose(supplied)):
                        generated = generate_short_answer(
                            system.base_model, tokenizer, prompt, max_new_tokens=32,
                        )
                else:
                    assert system.injector._active.get() is None
                    generated = generate_short_answer(
                        system.base_model, tokenizer, prompt, max_new_tokens=32,
                    )
                rows.append({
                    "case_id": case.case_id, "entity": case.entity, "split": case.split,
                    "pair_id": case.pair_id,
                    "question": question, "original_gold": case.answer,
                    "supplied_gold": supplied.answer if mode in {"correct", "swapped", "context"} else None,
                    "memory_condition": mode, **generated,
                })
            metrics = score_counterfactual_rows(rows)
            save(f"predictions/{name}.json", rows)
            save(f"metrics/{name}.json", metrics)
            return metrics

        baseline = {}
        phase("baseline_controls")
        for split in dict.fromkeys(c.split for c in cases):
            selected = [c for c in cases if c.split == split]
            baseline[split] = {
                mode: evaluate(f"base_{split}_{mode}", selected, mode)
                for mode in ("none", "context")
            }
        save("baseline.json", baseline)
        parameters = list(system.encoder.projection.parameters())+list(system.compiler.parameters())
        optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=0)
        rng = random.Random(args.seed)
        order = []
        best_key = (-1, -1)
        evaluations = []
        consecutive = 0
        phase("train", max_steps=args.max_steps)
        for step in range(1, args.max_steps+1):
            budget()
            if not order:
                order = rng.sample(units, len(units))
            update_cases = order.pop()
            system.train()
            optimizer.zero_grad(set_to_none=True)
            update_loss = 0.0
            for case in update_cases:
                _, prompt, target = training_texts(
                    case.question, case.record().context, case.answer, config,
                )
                inputs, labels, count = _causal_example(tokenizer, prompt, target, 320, device)
                bank = _memory(system, tokenizer, case.record(), config)
                logits = system(
                    operation="forced_gold", query_inputs=inputs, bank=bank,
                    selected_indices=torch.tensor([0], device=device),
                    routing_weights=torch.ones(1, device=device),
                )
                logits = _answer_logits(logits, count).float()
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels[labels != -100])
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite LM loss")
                (loss / len(update_cases)).backward()
                update_loss += float(loss.detach()) / len(update_cases)
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            with (out/"train_log.jsonl").open("a") as stream:
                stream.write(json.dumps({
                    "step": step, "case_ids": [c.case_id for c in update_cases],
                    "examples_seen": step * len(units[0]),
                    "lm_loss": update_loss, "gradient_norm": float(norm),
                })+"\n")
            if step % 40 == 0 or step == args.max_steps:
                metrics = evaluate(f"train_step{step}", train, "correct")
                evaluations.append({"step": step, **metrics})
                key = (metrics["pair_original_em"], metrics["original_f1"])
                if key > best_key:
                    best_key = key
                    torch.save({
                        "step": step, "format": "counterfactual_weights_only_v1",
                        "encoder_projection": {k:v.detach().cpu() for k,v in system.encoder.projection.state_dict().items()},
                        "compiler": {k:v.detach().cpu() for k,v in system.compiler.state_dict().items()},
                    }, out/"best_weights_only.pt")
                phase("train", step=step, **metrics)
                consecutive = consecutive+1 if metrics["pair_original_em"] == 1 else 0
                if consecutive >= 2:
                    break
        payload = torch.load(out/"best_weights_only.pt", map_location="cpu", weights_only=True)
        system.encoder.projection.load_state_dict(payload["encoder_projection"])
        system.compiler.load_state_dict(payload["compiler"])
        system.eval()
        phase("final_controls", best_step=payload["step"])
        final = {}
        for split in dict.fromkeys(c.split for c in cases):
            selected = [c for c in cases if c.split == split]
            final[split] = {
                mode: evaluate(f"final_{split}_{mode}", selected, mode)
                for mode in ("correct", "swapped", "none")
            }
            final[split]["paraphrase"] = evaluate(
                f"final_{split}_paraphrase", selected, "correct", paraphrase=True,
            )
        assert protected == {str(p):sha(Path(p)) for p in protected}
        save("summary.json", {
            "status": "completed", "baseline": baseline, "final": final,
            "dataset_variant": args.dataset_variant,
            "update_unit": args.update_unit,
            "example_exposures": step * len(units[0]),
            "best_step": payload["step"], "steps_completed": step,
            "train_evaluations": evaluations, "protected_unchanged": True,
            "elapsed_seconds": time.monotonic()-started,
            "limitations": [
                "Synthetic single-atom lookup; not SQuAD quality.",
                f"One seed, {len(train)} train cases; small diagnostic only.",
                "Heldout-entity and heldout-value scores are distinct axes, not fully disjoint documents from a natural corpus.",
                "Checkpoint is weights-only and cannot exactly resume training.",
            ],
        })
        phase("completed")
    except Exception as exc:
        phase("failed", error_type=type(exc).__name__, error=str(exc)[:500])
        traceback.print_exc()
        raise
    finally:
        if system is not None:
            system.injector.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
