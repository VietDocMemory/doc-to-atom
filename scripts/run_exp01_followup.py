"""Read-only checkpoint diagnostics plus bounded oracle-LM overfit.

Oracle conditions use gold labels and are not deployable evaluations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import time
import traceback
from pathlib import Path

import torch
import yaml
from torch.nn import functional as F

from doc_to_atom.config import config_fingerprint_candidates
from doc_to_atom.data.io import read_canonical_jsonl, validate_jsonl
from doc_to_atom.encoder.tokenization import tokenize_query
from doc_to_atom.evaluation.cli import score_rows, _checkpoint_directory
from doc_to_atom.evaluation.metrics import word_f1, squad_normalize
from doc_to_atom.inference.answer_format import build_qa_prompt, generate_short_answer
from doc_to_atom.training.checkpoint import load_training_checkpoint
from doc_to_atom.training.factory import build_system
from doc_to_atom.training.loop import _memory, _trainable_modules, _causal_example, _answer_logits
from doc_to_atom.training.protocol import training_texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-overfit-steps", type=int, default=200)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    run, out = Path(args.run).resolve(), Path(args.output).resolve()
    if out.exists():
        raise FileExistsError("Use a new output folder; existing results are never overwritten")
    out.mkdir(parents=True)
    started = time.monotonic()
    seed = 20261115
    original = root / "data/squad_molab_atoms.jsonl"
    raw = root / "data/squad_molab_raw.jsonl"
    protected_paths = [original, raw, run/"config/resolved.yaml", run/"train_log.jsonl",
                       run/"checkpoints/best.json", run/"checkpoints/last.json",
                       run/"metrics/evaluation_validation.json"]
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    protected = {str(p): digest(p) for p in protected_paths}

    def save(name, value):
        p = out / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")

    def phase(name, **details):
        save("status.json", {"phase": name, **details})
        print("PHASE", name, details, flush=True)

    def budget():
        if time.monotonic() - started > 1800:
            raise TimeoutError("30-minute diagnostic budget reached")

    save("manifest.json", {"seed": seed, "source_run": str(run), "protected_sha256": protected,
         "oracle_uses_gold": True, "max_overfit_steps": args.max_overfit_steps,
         "code_sha256": {str(p.relative_to(root)): digest(p) for p in (root/"src").rglob("*.py")}})
    system = None
    try:
        stats = validate_jsonl(original, source_path=raw, reject_span_mismatch=True)
        assert stats["errors"] == 0
        records = read_canonical_jsonl(original)
        validation = [r for r in records if r.split == "validation"]
        train = [r for r in records if r.split == "train"]
        config = yaml.safe_load((run/"config/resolved.yaml").read_text())
        torch.manual_seed(seed)
        torch.set_num_threads(4)
        assert torch.cuda.is_available()
        phase("load_model")
        system, tokenizer, _ = build_system(config, enable_reranker=True)
        system.eval()
        initial = {name: p.detach().cpu().clone() for name, p in system.named_parameters() if p.requires_grad}
        device = next(system.base_model.parameters()).device

        def load(pointer):
            state = load_training_checkpoint(
                _trainable_modules(system), _checkpoint_directory(run/pointer),
                expected_fingerprints={"config": config_fingerprint_candidates(config)}, restore_rng=False)
            system.eval()
            return state.optimizer_step

        def identity(record, qa):
            return {"record_id": record.record_id, "split": record.split,
                    "question_id": qa.question_id, "question": qa.question,
                    "gold": list(qa.answers), "is_irrelevant": qa.is_irrelevant,
                    "is_generated_irrelevant": qa.is_generated_irrelevant,
                    "answer_provenance": qa.answer_provenance}

        def oracle_memory(record, qa, bank=None):
            bank = _memory(system, tokenizer, record, config) if bank is None else bank
            ids = [atom.atom_id for atom in record.atoms]
            indices = torch.tensor([ids.index(i) for i in qa.gold_atom_ids], device=device)
            assert len(indices) > 0
            weights = torch.ones(len(indices), device=device) / len(indices)
            return system.composer(bank, indices, weights)

        @torch.inference_mode()
        def evaluate(name, selected_records, mode, *, source_only=False, swap=False):
            rows = []
            for index, record in enumerate(selected_records):
                budget()
                bank = _memory(system, tokenizer, record, config) if mode in {"routed", "no_null", "oracle"} and not swap else None
                for qa in record.qa_pairs:
                    if source_only and qa.is_irrelevant:
                        continue
                    row = identity(record, qa)
                    prompt = build_qa_prompt(qa.question, context=record.context if mode == "context" else None)
                    memory = None
                    if mode in {"routed", "no_null"}:
                        encoded = tokenize_query(tokenizer, qa.question, device)
                        embedding = system.encoder.encode_queries(**encoded)
                        routed = system.router(embedding, bank.keys, record.atoms, qa.question, 8)
                        weights = routed.routing_weights
                        if mode == "no_null":
                            weights = weights / weights.sum().clamp_min(1e-8)
                        memory = system.composer(bank, routed.selected_indices, weights)
                        ranking = routed.stage1_indices[torch.argsort(routed.candidate_final_scores, descending=True)]
                        row.update(gold_atom_ids=list(qa.gold_atom_ids), atom_count=len(record.atoms),
                            ranked_atom_ids=[record.atoms[i].atom_id for i in ranking.tolist()],
                            selected_atom_ids=[record.atoms[i].atom_id for i in routed.selected_indices.tolist()],
                            candidate_count=len(record.atoms),
                            no_memory_weight=float(routed.no_memory_weight) if mode == "routed" else 0.0)
                    elif mode == "oracle":
                        if swap:
                            other = selected_records[(index+1) % len(selected_records)]
                            other_qa = next(q for q in other.qa_pairs if not q.is_irrelevant)
                            memory = oracle_memory(other, other_qa)
                        else:
                            memory = oracle_memory(record, qa, bank)
                    if memory is not None:
                        with system.injector.activate(memory):
                            generated = generate_short_answer(system.base_model, tokenizer, prompt, max_new_tokens=128)
                    else:
                        assert system.injector._active.get() is None
                        generated = generate_short_answer(system.base_model, tokenizer, prompt, max_new_tokens=128)
                    row.update(generated)
                    rows.append(row)
            metrics = score_rows(rows)
            answerable = [r for r in rows if not r["is_irrelevant"]]
            metrics["empty_answerable_count"] = sum(not r["prediction"].strip() for r in answerable)
            metrics["condition"] = name
            metrics["oracle_uses_gold"] = mode == "oracle"
            save(f"predictions/{name}.json", rows)
            save(f"metrics/{name}.json", metrics)
            return metrics, rows

        best_step = load("checkpoints/best.json")
        results = {}
        phase("evaluate_best_routed", step=best_step)
        results["routed_best"], best_rows = evaluate("routed_best", validation, "routed")
        phase("evaluate_best_oracle")
        results["oracle_best"], _ = evaluate("oracle_best", validation, "oracle", source_only=True)
        phase("evaluate_best_no_null")
        results["no_null_best"], _ = evaluate("no_null_best", validation, "no_null", source_only=True)
        last_step = load("checkpoints/last.json")
        phase("evaluate_last_routed", step=last_step)
        results["routed_last"], _ = evaluate("routed_last", validation, "routed")
        phase("evaluate_base_baselines")
        results["base_query"], _ = evaluate("base_query", validation, "query")
        results["base_context"], _ = evaluate("base_context", validation, "context")
        old_file = next((run/"predictions").glob(f"*step{best_step}.jsonl"))
        old = {(r["record_id"], r["question_id"]): r["prediction"] for r in
               [json.loads(l) for l in old_file.read_text().splitlines() if l.strip()]}
        agreement = sum(old[(r["record_id"], r["question_id"])] == r["prediction"] for r in best_rows)
        save("checkpoint_diagnostics.json", {"metrics": results, "best_step": best_step,
             "last_step": last_step, "old_prediction_agreement": agreement, "old_prediction_count": len(old)})

        phase("select_overfit_examples")
        rng = random.Random(seed)
        candidates = rng.sample(train, len(train))
        tiny, selection = [], []
        for record in candidates:
            qa = next((q for q in record.qa_pairs if not q.is_irrelevant and len(q.gold_atom_ids) == 1), None)
            if qa is None:
                continue
            atom = next(a for a in record.atoms if a.atom_id == qa.gold_atom_ids[0])
            visible = tokenizer.decode(tokenizer(atom.content, truncation=True, max_length=96)["input_ids"], skip_special_tokens=True)
            if not any(squad_normalize(a) in squad_normalize(visible) for a in qa.answers):
                continue
            if len(tokenizer(qa.answers[0], add_special_tokens=False)["input_ids"]) > 16:
                continue
            baseline = generate_short_answer(system.base_model, tokenizer, build_qa_prompt(qa.question), max_new_tokens=128)
            if max(word_f1(baseline["prediction"], a) for a in qa.answers) >= 0.5:
                continue
            tiny.append(record.model_copy(update={"qa_pairs": [qa]}))
            selection.append({**identity(record, qa), "base_prediction": baseline["prediction"], "visible_gold_atom": visible})
            if len(tiny) == 4:
                break
        assert len(tiny) == 4
        save("overfit/selection.json", selection)
        with torch.no_grad():
            for name, p in system.named_parameters():
                if name in initial:
                    p.copy_(initial[name].to(p.device))
        del initial
        torch.cuda.empty_cache()
        torch.manual_seed(seed)
        parameters = list(system.encoder.projection.parameters()) + list(system.compiler.parameters())
        optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=0)
        save("overfit/config.json", {"objective": "oracle_gold_LM_only", "seed": seed,
             "lr": 1e-4, "weight_decay": 0, "gradient_clip": 1,
             "max_steps": args.max_overfit_steps, "evaluate_every": 20, "fresh_memory_modules": True,
             "train_records": 4, "not_a_validation_benchmark": True})
        phase("oracle_lm_overfit", max_steps=args.max_overfit_steps)
        best_key, consecutive, evaluations = (-1, -1), 0, []
        for step in range(1, args.max_overfit_steps+1):
            budget()
            system.train()
            record = tiny[(step-1) % len(tiny)]
            qa = record.qa_pairs[0]
            _, prompt, target = training_texts(qa.question, record.context, qa.answers[0], config)
            inputs, labels, count = _causal_example(tokenizer, prompt, target, config["data"]["max_answer_tokens"]+256, device)
            optimizer.zero_grad(set_to_none=True)
            bank = _memory(system, tokenizer, record, config)
            ids = [a.atom_id for a in record.atoms]
            indices = torch.tensor([ids.index(i) for i in qa.gold_atom_ids], device=device)
            logits = system(operation="forced_gold", query_inputs=inputs, bank=bank,
                            selected_indices=indices, routing_weights=torch.ones(len(indices),device=device)/len(indices))
            logits = _answer_logits(logits, count).float()
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels[labels != -100])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite overfit loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            with (out/"overfit/train_log.jsonl").open("a") as f:
                f.write(json.dumps({"step": step, "loss": float(loss.detach()), "gradient_norm": float(norm)})+"\n")
            if step % 20 == 0 or step == args.max_overfit_steps:
                system.eval()
                metrics, _ = evaluate(f"overfit_step{step}", tiny, "oracle", source_only=True)
                evaluations.append({"step": step, "loss": float(loss.detach()), **metrics})
                key = (metrics["exact_match"], metrics["f1"])
                if key > best_key:
                    best_key = key
                    torch.save({"step": step, "format": "oracle_lm_weights_only_v1",
                        "modules": {name: {k:v.detach().cpu() for k,v in module.state_dict().items()} for name,module in
                         {"encoder_projection":system.encoder.projection,"compiler":system.compiler}.items()}},
                        out/"overfit/best_weights_only.pt")
                consecutive = consecutive+1 if metrics["exact_match"] == 1.0 else 0
                phase("oracle_lm_overfit", step=step, exact_match=metrics["exact_match"], f1=metrics["f1"])
                if consecutive >= 2:
                    break
        payload = torch.load(out/"overfit/best_weights_only.pt", map_location="cpu", weights_only=True)
        system.encoder.projection.load_state_dict(payload["modules"]["encoder_projection"])
        system.compiler.load_state_dict(payload["modules"]["compiler"])
        system.eval()
        correct, _ = evaluate("overfit_correct_memory", tiny, "oracle", source_only=True)
        wrong, _ = evaluate("overfit_wrong_memory", tiny, "oracle", source_only=True, swap=True)
        none, _ = evaluate("overfit_no_memory", tiny, "query", source_only=True)
        save("overfit/summary.json", {"best_step":payload["step"],"steps_completed":step,
             "correct_memory":correct,"wrong_memory":wrong,"no_memory":none,"evaluations":evaluations,
             "weights_only_not_exact_resume":True})
        assert protected == {str(p):digest(p) for p in protected_paths}
        save("summary.json", {"status":"completed","checkpoint_metrics":results,
             "best_step":best_step,"last_step":last_step,"old_prediction_agreement":agreement,
             "old_prediction_count":len(old),"overfit_best_step":payload["step"],
             "overfit_steps":step,"overfit_correct":correct,"overfit_wrong":wrong,"overfit_none":none,
             "elapsed_seconds":time.monotonic()-started,"source_unchanged":True})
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
