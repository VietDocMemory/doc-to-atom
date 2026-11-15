"""Matched two-arm oracle LM versus LM+value-embedding alignment ablation."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import logging
from pathlib import Path
import random
import statistics
import time
import traceback

import torch
from torch import nn
from torch.nn import functional as F
import yaml

from doc_to_atom.compiler.memory import MemoryBank
from doc_to_atom.evaluation.alignment_cases import build_alignment_cases
from doc_to_atom.evaluation.counterfactual import counterfactual_training_units, score_counterfactual_rows
from doc_to_atom.inference.answer_format import build_qa_prompt, generate_short_answer
from doc_to_atom.training.factory import build_system
from doc_to_atom.training.loop import _causal_example, _answer_logits
from doc_to_atom.training.protocol import training_texts
from doc_to_atom.training.value_alignment import frozen_value_target, token_value_alignment_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=400)
    args = parser.parse_args()
    if not 1 <= args.max_steps <= 400:
        parser.error("--max-steps must be between 1 and 400 per arm")
    root = Path(__file__).resolve().parents[1]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config_path = root/"outputs/molab-unified/squad_molab/four_stage_aligned/exp01/config/resolved.yaml"
    config = yaml.safe_load(config_path.read_text())
    seed, alignment_weight = 20261119, 0.1
    started = time.monotonic()

    def digest(p):
        h = hashlib.sha256()
        with Path(p).open("rb") as stream:
            for chunk in iter(lambda:stream.read(1024*1024), b""):
                h.update(chunk)
        return h.hexdigest()

    protected_paths = [
        config_path, root/"data/squad_molab_atoms.jsonl", root/"data/squad_molab_raw.jsonl",
        root/"outputs/effective-injection-20261115/summary.json",
        root/"outputs/value-transfer-paired-20261115/summary.json",
        root/"outputs/value-transfer-paired-20261115/best_weights_only.pt",
    ]
    protected = {str(p):digest(p) for p in protected_paths}
    sources = [
        Path(__file__), root/"src/doc_to_atom/training/value_alignment.py",
        root/"src/doc_to_atom/evaluation/alignment_cases.py",
        root/"src/doc_to_atom/evaluation/counterfactual.py",
        root/"src/doc_to_atom/injection/lora.py",
        root/"src/doc_to_atom/training/protocol.py", root/"src/doc_to_atom/training/loop.py",
    ]
    for p in sources:
        snapshot = out/"source_snapshot"/p.relative_to(root)
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(p.read_bytes())

    def save(name, value):
        p = out/name
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix+".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n")
        tmp.replace(p)

    def phase(name, **details):
        save("status.json", {"phase": name, **details})
        print("PHASE", name, details, flush=True)

    def budget():
        if time.monotonic()-started > 1200:
            raise TimeoutError("20-minute cooperative two-arm budget exceeded")

    cases = build_alignment_cases()
    train = [c for c in cases if c.split == "train"]
    units = counterfactual_training_units(train, "conflicting_pair")
    rng = random.Random(seed)
    schedule, order = [], []
    for _ in range(args.max_steps):
        if not order:
            order = rng.sample(units, len(units))
        schedule.append(order.pop())
    schedule_rows = [[c.case_id for c in unit] for unit in schedule]
    save("dataset.json", [asdict(c) for c in cases])
    save("training_schedule.json", schedule_rows)
    save("manifest.json", {
        "seed": seed, "alignment_weight": alignment_weight,
        "arms": ["lm_only", "lm_value_alignment"],
        "protected_sha256": protected, "code_sha256": {str(p.relative_to(root)):digest(p) for p in sources},
        "matched_initial_memory_modules": True, "matched_pair_schedule": True,
        "steps_per_arm": args.max_steps, "examples_per_update": 2,
        "max_example_exposures_per_arm": 2*args.max_steps, "early_stopping": False,
        "checkpoint_selection": "train pair EM then train F1; earliest tie",
        "holdouts_used_for_fitting_or_selection": False,
        "new_value_holdout": sorted({c.answer for c in cases if c.split == "heldout_value"}),
        "train_values": sorted({c.answer for c in train}),
        "objective": "LM + lambda*(1-cos(head(compiler_latent), mean(frozen_output_embeddings(answer_tokens))))",
        "alignment_head_used_for_generation": False,
        "research_deviation_not_production_default": True,
        "injection_multiplier": 1.0, "lr": 1e-4, "gradient_clip": 1.0, "weight_decay": 0,
    })
    system = None
    try:
        torch.set_num_threads(4)
        torch.manual_seed(seed)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required")
        phase("load_model")
        system, tokenizer, _ = build_system(config, enable_reranker=False)
        system.eval()
        device = next(system.base_model.parameters()).device
        head = nn.Linear(
            config["compiler"]["latent_dim"],
            system.base_model.get_output_embeddings().weight.shape[1],
            bias=False, dtype=torch.float32,
        ).to(device)
        initial = {
            name:p.detach().cpu().clone()
            for name,p in system.named_parameters() if p.requires_grad
        }
        initial_head = {k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
        modules = {
            "encoder_projection": system.encoder.projection,
            "compiler": system.compiler, "value_alignment_head": head,
        }
        output_weight = system.base_model.get_output_embeddings().weight
        training_targets = {
            value:frozen_value_target(output_weight, tokenizer(value, add_special_tokens=False)["input_ids"])
            for value in sorted({c.answer for c in train})
        }
        save("alignment_training_targets.json", {
            value:tokenizer(value, add_special_tokens=False)["input_ids"] for value in training_targets
        })
        for case in cases:
            ids = tokenizer(
                case.record().context, truncation=True,
                max_length=config["data"]["max_atom_tokens"],
            )["input_ids"]
            if case.answer not in tokenizer.decode(ids, skip_special_tokens=True):
                raise ValueError("Answer truncated out of synthetic atom")

        def build_case(case):
            record = case.record()
            assert system.injector._active.get() is None
            inputs = tokenizer(
                [record.context], padding=True, truncation=True,
                max_length=config["data"]["max_atom_tokens"], return_tensors="pt",
            )
            inputs = {k:v.to(device) for k,v in inputs.items()}
            embeddings = system.encoder.encode_atoms(**inputs)
            compiled = system.compiler(embeddings)
            latent = system.compiler.trunk(embeddings.float())
            return MemoryBank(**compiled.__dict__, atoms=record.atoms), latent

        @torch.inference_mode()
        def evaluate(name, selected, mode, *, paraphrase=False, score_alignment=False):
            system.eval()
            head.eval()
            rows = []
            for case in selected:
                budget()
                supplied = case.swapped() if mode == "swapped" else case
                question = case.paraphrase if paraphrase else case.question
                prompt = build_qa_prompt(
                    question, context=case.record().context if mode == "context" else None,
                )
                alignment_cosine = None
                if mode in {"correct", "swapped"}:
                    bank, latent = build_case(supplied)
                    memory = system.composer(
                        bank, torch.tensor([0],device=device), torch.ones(1,device=device),
                    )
                    if score_alignment:
                        target = frozen_value_target(
                            output_weight, tokenizer(supplied.answer, add_special_tokens=False)["input_ids"],
                        )
                        alignment_cosine = float(1-token_value_alignment_loss(head(latent), target))
                    with system.injector.activate(memory):
                        generated = generate_short_answer(
                            system.base_model, tokenizer, prompt, max_new_tokens=32,
                        )
                else:
                    assert system.injector._active.get() is None
                    generated = generate_short_answer(
                        system.base_model, tokenizer, prompt, max_new_tokens=32,
                    )
                rows.append({
                    "case_id":case.case_id, "entity":case.entity, "pair_id":case.pair_id,
                    "split":case.split, "question":question, "original_gold":case.answer,
                    "supplied_gold":supplied.answer if mode != "none" else None,
                    "alignment_cosine_posthoc":alignment_cosine,
                    "condition":mode, **generated,
                })
            metrics = score_counterfactual_rows(rows)
            cosines = [r["alignment_cosine_posthoc"] for r in rows if r["alignment_cosine_posthoc"] is not None]
            metrics["mean_alignment_cosine_posthoc"] = statistics.fmean(cosines) if cosines else None
            save(f"predictions/{name}.json", rows)
            save(f"metrics/{name}.json", metrics)
            return metrics, rows

        phase("base_controls")
        baselines, baseline_none = {}, {}
        for split in dict.fromkeys(c.split for c in cases):
            selected = [c for c in cases if c.split == split]
            none, rows = evaluate(f"base_{split}_none", selected, "none")
            context, _ = evaluate(f"base_{split}_context", selected, "context")
            baselines[split] = {"none":none, "context":context}
            baseline_none.update({r["case_id"]:r["prediction"] for r in rows})
        save("baseline.json", baselines)
        arm_results = {}
        for arm, weight in (("lm_only", 0.0), ("lm_value_alignment", alignment_weight)):
            phase("train", arm=arm, max_steps=args.max_steps)
            with torch.no_grad():
                for name,p in system.named_parameters():
                    if name in initial:
                        p.copy_(initial[name].to(p.device))
            head.load_state_dict(initial_head)
            system.zero_grad(set_to_none=True)
            head.zero_grad(set_to_none=True)
            torch.manual_seed(seed)
            parameters = list(system.encoder.projection.parameters())+list(system.compiler.parameters())
            if weight:
                parameters += list(head.parameters())
            optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=0)
            best_key, evaluations = (-1,-1), []
            for step, update_cases in enumerate(schedule, 1):
                budget()
                system.train()
                head.train()
                optimizer.zero_grad(set_to_none=True)
                mean_lm, mean_alignment = 0.0, 0.0
                for case in update_cases:
                    if case.split != "train" or case.answer not in training_targets:
                        raise RuntimeError("Evaluation case or value reached training")
                    bank, latent = build_case(case)
                    _, prompt, target_text = training_texts(
                        case.question, case.record().context, case.answer, config,
                    )
                    inputs, labels_tensor, count = _causal_example(tokenizer, prompt, target_text, 320, device)
                    logits = system(
                        operation="forced_gold", query_inputs=inputs, bank=bank,
                        selected_indices=torch.tensor([0],device=device),
                        routing_weights=torch.ones(1,device=device),
                    )
                    logits = _answer_logits(logits,count).float()
                    lm_loss = F.cross_entropy(
                        logits.reshape(-1,logits.shape[-1]), labels_tensor[labels_tensor != -100],
                    )
                    alignment_loss = (
                        token_value_alignment_loss(head(latent),training_targets[case.answer])
                        if weight else lm_loss.new_zeros(())
                    )
                    loss = lm_loss+weight*alignment_loss
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite training objective")
                    (loss/len(update_cases)).backward()
                    mean_lm += float(lm_loss.detach())/len(update_cases)
                    mean_alignment += float(alignment_loss.detach())/len(update_cases)
                norm = torch.nn.utils.clip_grad_norm_(parameters,1.0)
                if not torch.isfinite(norm):
                    raise RuntimeError("Nonfinite gradient norm")
                optimizer.step()
                log_path = out/arm/"train_log.jsonl"
                log_path.parent.mkdir(parents=True,exist_ok=True)
                with log_path.open("a") as stream:
                    stream.write(json.dumps({
                        "step":step,"case_ids":[c.case_id for c in update_cases],
                        "examples_seen":2*step,"mean_lm_loss":mean_lm,
                        "mean_alignment_loss":mean_alignment,
                        "total_loss":mean_lm+weight*mean_alignment,
                        "gradient_norm_before_clip":float(norm),
                    })+"\n")
                if step % 80 == 0 or step == args.max_steps:
                    metrics,_ = evaluate(
                        f"{arm}_train_step{step}",train,"correct",score_alignment=bool(weight),
                    )
                    evaluations.append({"step":step,**metrics})
                    key = (metrics["pair_original_em"],metrics["original_f1"])
                    if key > best_key:
                        best_key = key
                        torch.save({
                            "format":"value_alignment_weights_only_v1","step":step,"arm":arm,
                            "alignment_weight":weight,
                            "modules":{name:{k:v.detach().cpu() for k,v in module.state_dict().items()}
                                       for name,module in modules.items()},
                        },out/arm/"best_weights_only.pt")
                    phase("train",arm=arm,step=step,**metrics)
            del optimizer
            payload = torch.load(out/arm/"best_weights_only.pt",map_location="cpu",weights_only=True)
            for name,module in modules.items():
                module.load_state_dict(payload["modules"][name])
            best_step = payload["step"]
            del payload
            system.eval()
            phase("evaluate_holdouts",arm=arm,best_step=best_step)
            final, invariant_counts = {}, {}
            for split in dict.fromkeys(c.split for c in cases):
                selected = [c for c in cases if c.split == split]
                final[split] = {}
                for mode in ("correct","swapped","none"):
                    metrics,rows = evaluate(
                        f"{arm}_final_{split}_{mode}",selected,mode,score_alignment=bool(weight),
                    )
                    final[split][mode] = metrics
                    if mode == "none":
                        invariant_counts[split] = sum(
                            baseline_none[r["case_id"]]==r["prediction"] for r in rows
                        )
                final[split]["paraphrase"],_ = evaluate(
                    f"{arm}_final_{split}_paraphrase",selected,"correct",
                    paraphrase=True,score_alignment=bool(weight),
                )
            arm_results[arm] = {
                "alignment_weight":weight,"best_step":best_step,"steps_completed":args.max_steps,
                "example_exposures":2*args.max_steps,"final":final,"train_evaluations":evaluations,
                "base_prediction_invariance_counts":invariant_counts,
            }
            save(f"{arm}/summary.json",arm_results[arm])
            torch.cuda.empty_cache()
        if protected != {p:digest(p) for p in protected}:
            raise RuntimeError("Protected artifacts changed")
        save("summary.json",{
            "status":"completed","baseline":baselines,"arms":arm_results,
            "protected_unchanged":True,"elapsed_seconds":time.monotonic()-started,
            "limitations":[
                "Research-only auxiliary loss, not a verified repair or paper reproduction claim.",
                "One matched seed and a tiny fixed-template synthetic development set.",
                "No head outputs or answer embeddings are supplied to the generator at evaluation.",
                "Holdout alignment cosine is post-hoc labeled scoring, not a generation metric.",
                "Weights-only checkpoints are not exact-resume production checkpoints.",
            ],
        })
        phase("completed")
    except Exception as exc:
        phase("failed",error_type=type(exc).__name__,error=str(exc)[:500])
        traceback.print_exc()
        raise
    finally:
        if system is not None:
            system.injector.close()


if __name__=="__main__":
    logging.basicConfig(level=logging.INFO)
    main()
