"""No-training intervention on effective LoRA strength and decoder behavior."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import logging
from pathlib import Path
import statistics
import time
import traceback

import torch
from torch.nn import functional as F
import yaml

from doc_to_atom.encoder.shared import decoder_layers
from doc_to_atom.evaluation.counterfactual import build_counterfactual_cases, score_counterfactual_rows
from doc_to_atom.evaluation.injection_controls import (
    effective_delta_gram, gram_prototype_probe, scaled_memory,
)
from doc_to_atom.inference.answer_format import build_qa_prompt, generate_short_answer
from doc_to_atom.injection.lora import _resolve_target
from doc_to_atom.training.factory import build_system
from doc_to_atom.training.loop import _memory, _causal_example, _answer_logits
from doc_to_atom.training.protocol import training_texts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    paired = root/"outputs/value-transfer-paired-20261115"
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config_path = root/"outputs/molab-unified/squad_molab/four_stage_aligned/exp01/config/resolved.yaml"
    config = yaml.safe_load(config_path.read_text())
    started = time.monotonic()

    def digest(p):
        h = hashlib.sha256()
        with Path(p).open("rb") as stream:
            for chunk in iter(lambda:stream.read(1024*1024), b""):
                h.update(chunk)
        return h.hexdigest()

    paths = [
        config_path, paired/"best_weights_only.pt", paired/"summary.json", paired/"dataset.json",
        root/"data/squad_molab_atoms.jsonl", root/"data/squad_molab_raw.jsonl",
    ]
    protected = {str(p):digest(p) for p in paths}
    sources = [Path(__file__), root/"src/doc_to_atom/evaluation/injection_controls.py",
               root/"src/doc_to_atom/injection/lora.py", root/"src/doc_to_atom/composer/model.py",
               root/"src/doc_to_atom/inference/answer_format.py"]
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
            raise TimeoutError("20-minute cooperative intervention budget exceeded")

    scales = [0.0, 0.25, 0.5, 1.0, 2.0]
    save("manifest.json", {
        "protected_sha256": protected,
        "code_sha256": {str(p.relative_to(root)):digest(p) for p in sources},
        "training_performed": False, "scale_grid": scales,
        "scale_selection": "train pair EM, then train F1, then lower train mean LM loss",
        "evaluation_values_used_for_scale_selection": False,
        "intervention": "multiply gates once; leave factors, base weights and alpha/rank unchanged",
    })
    system, handles = None, []
    try:
        torch.set_num_threads(4)
        torch.manual_seed(20261118)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required")
        phase("load_model")
        system, tokenizer, _ = build_system(config, enable_reranker=False)
        payload = torch.load(paired/"best_weights_only.pt", map_location="cpu", weights_only=True)
        if payload["format"] != "counterfactual_weights_only_v1":
            raise ValueError("Unexpected paired checkpoint format")
        system.encoder.projection.load_state_dict(payload["encoder_projection"])
        system.compiler.load_state_dict(payload["compiler"])
        del payload
        system.eval()
        device = next(system.base_model.parameters()).device
        cases = build_counterfactual_cases("value_diverse")
        if [asdict(c) for c in cases] != json.loads((paired/"dataset.json").read_text()):
            raise ValueError("Synthetic cases changed since fitting")
        memories = {}
        with torch.inference_mode():
            for case in cases:
                bank = _memory(system, tokenizer, case.record(), config)
                memories[case.case_id] = system.composer(
                    bank, torch.tensor([0], device=device), torch.ones(1, device=device),
                )
            gram = effective_delta_gram([memories[c.case_id] for c in cases], system.injector.scale).cpu()
        torch.save({"case_ids": [c.case_id for c in cases], "effective_delta_gram": gram},
                   out/"effective_delta_gram.pt")
        labels = [c.answer for c in cases]
        train_indices = [i for i,c in enumerate(cases) if c.split == "train"]
        entity_indices = [i for i,c in enumerate(cases) if c.split == "heldout_entity"]
        new_value_indices = [i for i,c in enumerate(cases) if c.split == "heldout_value"]
        prototype_entity = cases[new_value_indices[0]].entity
        prototypes = [i for i in new_value_indices if cases[i].entity == prototype_entity]
        queries = [i for i in new_value_indices if cases[i].entity != prototype_entity]
        geometry = {
            "known_value_labeled_probe": gram_prototype_probe(gram, labels, train_indices, entity_indices),
            "new_value_labeled_probe": gram_prototype_probe(gram, labels, prototypes, queries),
            "effective_norm_by_case": {c.case_id: float(gram[i,i].clamp_min(0).sqrt()) for i,c in enumerate(cases)},
            "full_BA_not_factor_sketch": True,
        }
        save("effective_geometry.json", geometry)

        # prepend observes the module's base output before the registered injector;
        # the appended hook observes the BF16-adapted output actually returned.
        trace = {"enabled": False, "base": {}, "rows": []}
        layers = decoder_layers(system.base_model)
        weight_norms = {}
        for target in system.injector.targets:
            module = _resolve_target(layers[target.layer_index], target.module_name)
            weight_norms[target.key] = float(module.weight.float().norm())

            def before(_module, inputs, output, key=target.key):
                if trace["enabled"]:
                    trace["base"][key] = output.detach()

            def after(_module, inputs, output, key=target.key):
                if not trace["enabled"]:
                    return
                base = trace["base"].pop(key).float()
                actual = output.float()-base
                memory = system.injector._active.get()
                a, b = memory.factors_a[key], memory.factors_b[key]
                with torch.autocast(device_type=inputs[0].device.type, enabled=False):
                    expected = F.linear(F.linear(inputs[0].float(), a.float()), b.float())
                    expected = expected*memory.gates[key].float()*system.injector.scale
                last_base, last_delta = base[:, -1], actual[:, -1]
                trace["rows"].append({
                    "target": key,
                    "gate_after_scale_intervention": float(memory.gates[key]),
                    "last_token_delta_to_base_ratio": float(last_delta.norm()/last_base.norm().clamp_min(1e-12)),
                    "all_prompt_delta_to_base_ratio": float(actual.norm()/base.norm().clamp_min(1e-12)),
                    "rounding_relative_error": float((actual-expected).norm()/expected.norm().clamp_min(1e-12)),
                })
            handles.append(module.register_forward_hook(before, prepend=True))
            handles.append(module.register_forward_hook(after))
        save("base_weight_norms.json", weight_norms)
        index_by_pair_value = {(c.pair_id,c.answer):c for c in cases}
        seen_first_ids = sorted({
            tokenizer(c.answer, add_special_tokens=False)["input_ids"][0]
            for c in cases if c.split == "train"
        })

        @torch.inference_mode()
        def evaluate(name, selected, scale, mode="correct"):
            rows = []
            for case in selected:
                budget()
                supplied = index_by_pair_value[(case.pair_id, case.alternative)] if mode == "swapped" else case
                memory = scaled_memory(memories[supplied.case_id], scale)
                prompt = build_qa_prompt(case.question)
                prompt_inputs = tokenizer(prompt, return_tensors="pt")
                prompt_inputs = {k:v.to(device) for k,v in prompt_inputs.items()}
                trace["rows"] = []
                trace["enabled"] = True
                try:
                    with system.injector.activate(memory):
                        next_logits = system.base_model(**prompt_inputs, use_cache=False).logits[0,-1].float()
                finally:
                    trace["enabled"] = False
                    trace["base"].clear()
                expected_answer = supplied.answer if scale != 0 else case.answer
                first_id = tokenizer(expected_answer, add_special_tokens=False)["input_ids"][0]
                first_rank = int((next_logits > next_logits[first_id]).sum())+1
                log_probability = float(next_logits.log_softmax(-1)[first_id])
                seen_margin = float(next_logits[first_id]-next_logits[seen_first_ids].max())
                _, student_prompt, target = training_texts(
                    case.question, supplied.record().context, expected_answer, config,
                )
                inputs, labels_tensor, count = _causal_example(tokenizer, student_prompt, target, 320, device)
                with system.injector.activate(memory):
                    logits = system.base_model(**inputs, use_cache=False).logits
                    answer_logits = _answer_logits(logits, count).float()
                    lm_loss = float(F.cross_entropy(
                        answer_logits.reshape(-1, answer_logits.shape[-1]),
                        labels_tensor[labels_tensor != -100],
                    ))
                    generated = generate_short_answer(
                        system.base_model, tokenizer, prompt, max_new_tokens=32,
                    )
                rows.append({
                    "case_id": case.case_id, "entity": case.entity, "pair_id":case.pair_id,
                    "question": case.question, "split": case.split,
                    "original_gold": case.answer,
                    "supplied_gold": supplied.answer if scale != 0 else None,
                    "scale": scale, "condition": mode,
                    "mean_answer_lm_loss": lm_loss,
                    "expected_first_token_id": first_id,
                    "expected_first_token_rank": first_rank,
                    "expected_first_token_log_probability": log_probability,
                    "first_token_margin_vs_best_seen_first_token": seen_margin,
                    "layer_effects": list(trace["rows"]),
                    **generated,
                })
            metrics = score_counterfactual_rows(rows)
            metrics.update(
                mean_answer_lm_loss=statistics.fmean(r["mean_answer_lm_loss"] for r in rows),
                median_expected_first_token_rank=statistics.median(r["expected_first_token_rank"] for r in rows),
                median_layer_last_token_delta_ratio=statistics.median(
                    layer["last_token_delta_to_base_ratio"] for r in rows for layer in r["layer_effects"]
                ),
            )
            save(f"predictions/{name}.json", rows)
            save(f"metrics/{name}.json", metrics)
            return metrics

        phase("train_scale_calibration")
        train = [c for c in cases if c.split == "train"]
        calibration = {
            str(scale): evaluate(f"calibration_scale{scale}", train, scale)
            for scale in scales
        }
        selected_scale = max(scales, key=lambda scale: (
            calibration[str(scale)]["pair_original_em"],
            calibration[str(scale)]["original_f1"],
            -calibration[str(scale)]["mean_answer_lm_loss"],
        ))
        save("calibration.json", {"metrics": calibration, "selected_scale": selected_scale,
                                 "selection_uses_train_only": True})
        phase("final_controls", selected_scale=selected_scale)
        final = {}
        for split in dict.fromkeys(c.split for c in cases):
            selected = [c for c in cases if c.split == split]
            final[split] = {
                "correct": evaluate(f"final_{split}_correct", selected, selected_scale),
                "swapped": evaluate(f"final_{split}_swapped", selected, selected_scale, "swapped"),
                "none": evaluate(f"final_{split}_none", selected, 0),
            }
        if protected != {p:digest(p) for p in protected}:
            raise RuntimeError("Protected artifacts changed")
        save("summary.json", {
            "status": "completed", "selected_scale": selected_scale,
            "train_scale_metrics": calibration, "final": final, "effective_geometry": geometry,
            "protected_unchanged": True, "training_performed": False,
            "elapsed_seconds": time.monotonic()-started,
            "limitations": [
                "One trained checkpoint, one small synthetic template family.",
                "Scale is calibrated on train generation, not unseen-value scores.",
                "First-token rank/margin is not full-answer likelihood or semantic correctness.",
                "Teacher-forced LM loss is not free-generation accuracy.",
                "Layer trace measures prompt-time target outputs, not all decoding steps.",
                "Labeled full-update prototype retrieval is not open-vocabulary generation.",
            ],
        })
        phase("completed")
    except Exception as exc:
        phase("failed", error_type=type(exc).__name__, error=str(exc)[:500])
        traceback.print_exc()
        raise
    finally:
        for handle in handles:
            handle.remove()
        if system is not None:
            system.injector.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
