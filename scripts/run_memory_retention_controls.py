"""Text-memory QA controls and post-hoc synthetic representation probes."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import logging
from pathlib import Path
import time
import traceback

import torch
import yaml

from doc_to_atom.data.io import read_canonical_jsonl
from doc_to_atom.evaluation.cli import score_rows
from doc_to_atom.evaluation.counterfactual import build_counterfactual_cases
from doc_to_atom.evaluation.memory_controls import atom_text_context, representation_retention
from doc_to_atom.evaluation.metrics import squad_normalize
from doc_to_atom.inference.atom_text import AtomTextReader
from doc_to_atom.training.factory import build_system


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    original_run = root/"outputs/molab-unified/squad_molab/four_stage_aligned/exp01"
    followup = root/"outputs/exp01-followup-20261115"
    paired = root/"outputs/value-transfer-paired-20261115"
    config_path = original_run/"config/resolved.yaml"
    config = yaml.safe_load(config_path.read_text())
    protected_paths = [
        config_path, root/"data/squad_molab_atoms.jsonl", root/"data/squad_molab_raw.jsonl",
        followup/"summary.json", followup/"predictions/routed_best.json",
        paired/"summary.json", paired/"best_weights_only.pt", paired/"dataset.json",
    ]
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    protected = {str(p): sha(p) for p in protected_paths}
    source_paths = [
        Path(__file__), root/"src/doc_to_atom/evaluation/memory_controls.py",
        root/"src/doc_to_atom/encoder/shared.py", root/"src/doc_to_atom/compiler/model.py",
        root/"src/doc_to_atom/inference/answer_format.py",
        root/"src/doc_to_atom/inference/atom_text.py",
        root/"src/doc_to_atom/evaluation/counterfactual.py",
    ]
    for p in source_paths:
        snapshot = out/"source_snapshot"/p.relative_to(root)
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(p.read_bytes())
    started = time.monotonic()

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
            raise TimeoutError("20-minute cooperative diagnostic budget reached")

    save("manifest.json", {
        "protected_sha256": protected,
        "code_sha256": {str(p.relative_to(root)): sha(p) for p in source_paths},
        "training_performed": False,
        "text_baselines_are_not_compressed_memory": True,
        "gold_context_conditions_use_gold_atom_ids": True,
        "routing_replayed_from": str(followup/"predictions/routed_best.json"),
        "representation_prototypes_use_evaluation_value_labels": True,
    })
    system = None
    try:
        torch.set_num_threads(4)
        torch.manual_seed(20261117)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required")
        phase("load_model")
        system, tokenizer, _ = build_system(config, enable_reranker=False)
        system.eval()
        device = next(system.base_model.parameters()).device
        reader = AtomTextReader(system.base_model, tokenizer, system.injector)
        records = [r for r in read_canonical_jsonl(root/"data/squad_molab_atoms.jsonl")
                   if r.split == "validation"]
        routed = {
            (r["record_id"], r["question_id"]): r
            for r in json.loads((followup/"predictions/routed_best.json").read_text())
            if not r["is_irrelevant"]
        }
        text_metrics = {}
        for mode in ("oracle_full_text", "oracle_encoder_visible_text", "routed_encoder_visible_text"):
            phase("text_qa", condition=mode)
            rows = []
            with torch.inference_mode():
                for record in records:
                    for qa in record.qa_pairs:
                        if qa.is_irrelevant:
                            continue
                        budget()
                        saved = routed[(record.record_id, qa.question_id)]
                        if saved["question"] != qa.question or saved["gold"] != list(qa.answers):
                            raise ValueError("Saved routing question/reference does not match current data")
                        ids = saved["selected_atom_ids"] if mode.startswith("routed") else list(qa.gold_atom_ids)
                        context = atom_text_context(
                            record, ids, tokenizer=tokenizer,
                            max_atom_tokens=None if mode == "oracle_full_text" else config["data"]["max_atom_tokens"],
                        )
                        assert system.injector._active.get() is None
                        generated = reader.answer(
                            qa.question, record.atoms, ids,
                            max_atom_tokens=None if mode == "oracle_full_text" else config["data"]["max_atom_tokens"],
                            max_new_tokens=128,
                        )
                        normalized_context = squad_normalize(context)
                        rows.append({
                            "record_id": record.record_id, "question_id": qa.question_id,
                            "question": qa.question, "gold": list(qa.answers),
                            "is_irrelevant": False, "is_generated_irrelevant": qa.is_generated_irrelevant,
                            "answer_provenance": qa.answer_provenance, "split": record.split,
                            "selected_atom_ids": ids, "context": context,
                            "context_token_count": len(tokenizer(context, add_special_tokens=False)["input_ids"]),
                            "reference_string_visible": any(
                                bool(squad_normalize(a)) and squad_normalize(a) in normalized_context
                                for a in qa.answers
                            ),
                            **generated,
                        })
            metrics = score_rows(rows)
            metrics.update(
                empty_answerable_count=sum(not r["prediction"].strip() for r in rows),
                reference_string_visible_count=sum(r["reference_string_visible"] for r in rows),
                oracle_uses_gold=mode.startswith("oracle"),
                compiled_memory_used=False,
            )
            save(f"predictions/{mode}.json", rows)
            save(f"metrics/{mode}.json", metrics)
            text_metrics[mode] = metrics

        phase("representation_probes")
        payload = torch.load(paired/"best_weights_only.pt", map_location="cpu", weights_only=True)
        if payload["format"] != "counterfactual_weights_only_v1":
            raise ValueError("Unexpected paired checkpoint format")
        system.encoder.projection.load_state_dict(payload["encoder_projection"])
        system.compiler.load_state_dict(payload["compiler"])
        del payload
        cases = build_counterfactual_cases("value_diverse")
        if [asdict(c) for c in cases] != json.loads((paired/"dataset.json").read_text()):
            raise ValueError("Synthetic cases no longer match the fitted experiment")
        vectors = {name: [] for name in ("frozen_mean", "frozen_last_token", "trained_projection", "compiler_latent", "compiler_keys", "lora_factor_sketch")}
        with torch.inference_mode():
            for case in cases:
                budget()
                assert system.injector._active.get() is None
                encoded = tokenizer(
                    case.record().context, truncation=True,
                    max_length=config["data"]["max_atom_tokens"], return_tensors="pt",
                )
                encoded = {k:v.to(device) for k,v in encoded.items()}
                hidden = system.encoder._early_hidden(**encoded)
                mask = encoded["attention_mask"].bool().unsqueeze(-1)
                mean = hidden.float().masked_fill(~mask, 0).sum(1)/mask.sum(1).clamp_min(1)
                # One unpadded atom per call; the last token is selected without gold-answer spans.
                last = hidden[:, -1].float()
                projection = system.encoder.projection(mean)
                latent = system.compiler.trunk(projection.float())
                compiled = system.compiler(projection)
                sketches = []
                for factors in (compiled.factors_a, compiled.factors_b):
                    for key in sorted(factors):
                        flat = factors[key].reshape(-1).float()
                        indices = torch.linspace(0, len(flat)-1, min(128, len(flat)), device=device).long()
                        sketches.append(flat[indices])
                observed = {
                    "frozen_mean": mean, "frozen_last_token": last,
                    "trained_projection": projection, "compiler_latent": latent,
                    "compiler_keys": compiled.keys,
                    "lora_factor_sketch": torch.cat(sketches).unsqueeze(0),
                }
                for name, value in observed.items():
                    vectors[name].append(value[0].float().cpu())
        feature_matrices = {name: torch.stack(values) for name, values in vectors.items()}
        torch.save({"case_ids": [c.case_id for c in cases], "features": feature_matrices},
                   out/"representation_features.pt")
        probes = {name: representation_retention(features, cases) for name,features in feature_matrices.items()}
        save("representation_probes.json", probes)
        if protected != {p:sha(Path(p)) for p in protected}:
            raise RuntimeError("Protected inputs changed during diagnostics")
        save("summary.json", {
            "status": "completed", "text_metrics": text_metrics, "representation_probes": probes,
            "protected_unchanged": True, "training_performed": False,
            "elapsed_seconds": time.monotonic()-started,
            "limitations": [
                "Text QA controls pass token evidence in the prompt, not parameter-only memory.",
                "Oracle conditions use gold atom labels; routed condition replays exp01 selection.",
                "Answer-string visibility is a lexical check, not a semantic evidence guarantee.",
                "Post-hoc labeled prototype probes are not held-out open-vocabulary QA scores.",
                "LoRA sketch samples factor coordinates, not the full effective BA update.",
                "Feature distances and probe success cannot causally isolate one defective component.",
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
