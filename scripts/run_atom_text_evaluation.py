"""Bounded exp01 atom-text evaluation or compiled-default regression."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def evaluation_command(
    root: Path, out: Path, python: str = sys.executable, reader_mode: str = "atom_text",
) -> list[str]:
    if reader_mode not in {"compiled", "atom_text"}:
        raise ValueError("reader_mode must be compiled or atom_text")
    run = root/"outputs/molab-unified/squad_molab/four_stage_aligned/exp01"
    # evaluation.cli is a console-entry module, not an executable -m module.
    command = [
        python,"-c","from doc_to_atom.evaluation.cli import main; main()",
        "--config",str(run/"config/resolved.yaml"),
        "--data",str(root/"data/squad_molab_atoms.jsonl"),
        "--source",str(root/"data/squad_molab_raw.jsonl"),
        "--checkpoint",str(run/"checkpoints/best.json"),
        "--split","validation","--wandb-mode","disabled",
        "--output",str(out/"predictions/validation.jsonl"),
    ]
    if reader_mode == "atom_text":
        command += ["--reader-mode","atom_text"]
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--reader-mode", choices=["atom_text","compiled"], default="atom_text")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = args.output_root.resolve()
    out.mkdir(parents=True, exist_ok=False)
    run = root/"outputs/molab-unified/squad_molab/four_stage_aligned/exp01"
    protected_paths = [
        root/"data/squad_molab_atoms.jsonl", root/"data/squad_molab_raw.jsonl",
        run/"config/resolved.yaml", run/"checkpoints/best.json",
        run/"metrics/evaluation_validation.json", run/"train_log.jsonl",
    ]

    def sha(path):
        h = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for chunk in iter(lambda:stream.read(1024*1024), b""):
                h.update(chunk)
        return h.hexdigest()

    def save(name, value):
        (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")

    protected = {str(p):sha(p) for p in protected_paths}
    sources = [
        Path(__file__), root/"src/doc_to_atom/inference/query.py",
        root/"src/doc_to_atom/inference/atom_text.py",
        root/"src/doc_to_atom/evaluation/cli.py",
        root/"src/doc_to_atom/inference/answer_format.py",
    ]
    for p in sources:
        snapshot = out/"source_snapshot"/p.relative_to(root)
        snapshot.parent.mkdir(parents=True,exist_ok=True)
        snapshot.write_bytes(p.read_bytes())
    command = evaluation_command(root,out,reader_mode=args.reader_mode)
    save("manifest.json",{
        "command":command,"protected_sha256":protected,
        "code_sha256":{str(p.relative_to(root)):sha(p) for p in sources},
        "compiled_memory_generation":args.reader_mode=="compiled","reranker_enabled":True,
        "null_weight_applied_to_generation":args.reader_mode=="compiled",
        "timeout_seconds":600,
    })
    save("status.json",{"phase":"evaluate_reader_cli","reader_mode":args.reader_mode})
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1",WANDB_MODE="disabled",TOKENIZERS_PARALLELISM="false")
    started = time.monotonic()
    try:
        with (out/"cli.log").open("w") as stream:
            result = subprocess.run(
                command,cwd=root,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=600,
            )
        if result.returncode:
            raise RuntimeError(f"CLI exit {result.returncode}; inspect cli.log")
        metrics = json.loads((out/"metrics/evaluation_validation.json").read_text())
        if protected != {p:sha(p) for p in protected}:
            raise RuntimeError("Protected source/run artifacts changed")
        if (metrics["reader_mode"] != args.reader_mode or
                metrics["compiled_memory_used"] != (args.reader_mode=="compiled")):
            raise RuntimeError("Reader provenance missing or wrong")
        save("summary.json",{
            "status":"completed","metrics":metrics,"protected_unchanged":True,
            "elapsed_seconds":time.monotonic()-started,
            "limitations":([
                "Token-context baseline, not parameter-only compressed memory.",
                "Null routing weight is recorded but not used to suppress text evidence.",
                "Refusal probes are synthetic, not a broad unanswerable benchmark.",
            ] if args.reader_mode=="atom_text" else [
                "Compiled parameter-memory default regression; no weights changed.",
                "Synthetic refusal probes are not a broad unanswerable benchmark.",
            ]),
        })
        save("status.json",{"phase":"completed"})
        print(json.dumps(metrics,indent=2))
    except Exception as exc:
        save("status.json",{"phase":"failed","error_type":type(exc).__name__,"error":str(exc)[:500]})
        raise


if __name__=="__main__":
    main()
