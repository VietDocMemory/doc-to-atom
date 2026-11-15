# /// script
# dependencies = [
#     "accelerate>=1.1.0",
#     "marimo",
#     "molab==0.7.12",
#     "pandas==3.1.0",
#     "torch==2.14.1",
#     "transformers==5.22.2",
# ]
# requires-python = ">=3.13"
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def imports():
    import hashlib
    import json
    import os
    import shutil
    from pathlib import Path

    import marimo as mo

    return Path, hashlib, json, mo, os, shutil


@app.cell
def project_paths(Path, shutil):
    NOTEBOOK_DIR = Path(__file__).resolve().parent
    # Molab normally opens /marimo/notebook.py beside /marimo/doc-to-atom.
    # Also support opening the notebook from inside the repository.
    REPO_DIR = next(
        (_candidate for _root in (NOTEBOOK_DIR, Path.cwd())
         for _candidate in (_root, _root / "doc-to-atom")
         if (_candidate / "src" / "doc_to_atom").is_dir()),
        NOTEBOOK_DIR / "doc-to-atom",
    ).resolve()
    REPO_URL = "https://github.com/VietDocMemory/doc-to-atom.git"
    BRANCH = "viet_qwen"
    UV = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
    LORA_REPO_DIR = REPO_DIR.parent / "doc-to-lora"
    return BRANCH, LORA_REPO_DIR, NOTEBOOK_DIR, REPO_DIR, REPO_URL, UV


@app.cell
def command_helpers(NOTEBOOK_DIR, Path, REPO_DIR, UV, hashlib, os):
    def secret_env_file():
        for candidate in (NOTEBOOK_DIR / ".env", REPO_DIR.parent / ".env", REPO_DIR / ".env"):
            if candidate.is_file():
                return candidate
        return None

    def run_cmd(args, *, cwd=None, capture=False):
        import subprocess # Local import to break the DAG cycle
        import textwrap
        cmd = list(map(str, args))
        # Embedded scripts retain notebook indentation; python -c must not.
        if "-c" in cmd:
            script_index = cmd.index("-c") + 1
            cmd[script_index] = textwrap.dedent(cmd[script_index])
        if cmd[0] == "uv":
            if not Path(UV).is_file():
                raise FileNotFoundError("uv is not available in this Molab session")
            cmd[0] = UV
            if len(cmd) > 1 and cmd[1] == "run" and secret_env_file() is not None:
                # uv reads Molab's /marimo/.env without copying it into the repo.
                cmd[2:2] = ["--env-file", str(secret_env_file())]
        env = os.environ.copy()
        # Keep notebook Python 3.13 packages out of project Python 3.12.
        for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE"):
            env.pop(key, None)
        env["PYTHONNOUSERSITE"] = "1"
        env["PATH"] = str(Path.home() / ".local" / "bin") + os.pathsep + env.get("PATH", "")
        env.pop("VIRTUAL_ENV", None)  # avoid uv overriding its own .venv selection
        # The notebook sandbox may select its own project/Python via these vars.
        for key in ("UV_PROJECT_ENVIRONMENT", "UV_PROJECT", "UV_WORKING_DIRECTORY", "UV_PYTHON"):
            env.pop(key, None)
        # Do not print environment variables or secrets.
        print("[RUNNING]", " ".join(cmd))
        try:
            completed = subprocess.run(cmd, cwd=cwd or REPO_DIR, env=env, check=True,
                                       text=True, capture_output=capture)
        except subprocess.CalledProcessError as exc:
            if capture:
                # Scoring failures otherwise hide the actual Python error from Molab.
                if exc.stderr:
                    print(exc.stderr)
                elif exc.stdout:
                    print(exc.stdout)
            raise
        return completed

    def sha256_file(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    return run_cmd, sha256_file


@app.cell
def annotation_backend_selector(mo):
    annotation_backend = mo.ui.dropdown(
        options={"Qwen3-14B · local GPU": "local_qwen", "MiniMax · API trả phí": "minimax"},
        value="Qwen3-14B · local GPU", label="Backend atomization")
    return (annotation_backend,)


@app.cell
def workflow(annotation_backend, mo):
    setup_button = mo.ui.run_button(label="1. Cài đặt môi trường")
    dataset_choice = mo.ui.dropdown(
        options={"SQuAD": "squad_molab", "Medium SQuAD": "medium_squad",
                 "Medium đã sửa (20261104)": "squad_medium_repaired_20261104",
                 "In-domain": "in_domain_train_val"}, value="SQuAD", label="Dữ liệu")
    mode_choice = mo.ui.dropdown(
        options={"Smoke · 1 step": "smoke", "1 GPU": "standard",
                 "Aligned QA v2": "four_stage_aligned", "Diagnostic · 800 steps": "four_stage"},
        value="Aligned QA v2", label="Training profile")
    tracking_choice = mo.ui.dropdown(
        options={"Offline": "offline", "Online (W&B)": "online", "Tắt": "disabled"},
        value="Online (W&B)", label="W&B")
    run_tag = mo.ui.text(value="exp01", label="Run ID")
    annotation_budget = mo.ui.dropdown(
        options={"8192": 8192, "16384": 16384, "32768": 32768, "524288 · API only": 524288},
        value="8192", label="Token budget")
    annotation_reasoning = mo.ui.dropdown(
        options=["low", "medium", "high", "xhigh", "max"], value="low", label="Thinking · chỉ MiniMax")
    prepare_button = mo.ui.run_button(label="2a. Atomize / tiếp tục")
    validate_button = mo.ui.run_button(label="2b. Kiểm định dữ liệu")
    config_button = mo.ui.run_button(label="3. Lưu cấu hình")
    preflight_button = mo.ui.run_button(label="4. Test GPU · 1 step")
    train_button = mo.ui.run_button(label="5. Train mới")
    resume_button = mo.ui.run_button(label="Resume checkpoint")
    evaluate_button = mo.ui.run_button(label="6. Đánh giá best")
    report_button = mo.ui.run_button(label="7. Xem kết quả")
    mo.vstack([
        mo.md("# Doc-to-Atom\nChạy theo thứ tự 1 → 7. Các bước GPU/API chỉ chạy khi bấm nút."),
        mo.hstack([dataset_choice, mode_choice, run_tag, tracking_choice]),
        setup_button,
        mo.md("### Dữ liệu\nAtomize → kiểm định trước khi train. Resume **không sửa** atoms lỗi trong cache."),
        annotation_backend,
        mo.hstack([prepare_button, validate_button]),
        mo.md("Qwen chạy local, lưu riêng atoms; có thể tải trọng số lần đầu. "
              "MiniMax là API trả phí, không được dùng tự động."),
        mo.accordion({"Tùy chọn annotation": mo.vstack([
            annotation_budget, annotation_reasoning,
            mo.md("Qwen tắt thinking. Chỉ tăng budget khi sidecar báo `length`; span sai cần sửa riêng."),
        ])}),
        mo.md("### Huấn luyện\nRun mới: lưu cấu hình → test GPU → train. Resume giữ nguyên dữ liệu và cấu hình."),
        mo.hstack([config_button, preflight_button]),
        mo.hstack([train_button, resume_button]),
        mo.accordion({"Lưu ý profile": mo.md(
            "**Aligned QA v2:** dùng Run ID mới, không resume checkpoint diagnostic cũ.\n\n"
            "**Diagnostic:** 800 steps; mốc 200/400/600, Top-K 1/4/8/8; không phải lịch paper.\n\n"
            "Với `stage4_only_best`, chỉ có best checkpoint sau validation stage 4.")}),
        mo.md("### Đánh giá"),
        mo.hstack([evaluate_button, report_button]),
    ])
    return (
        annotation_budget,
        annotation_reasoning,
        config_button,
        dataset_choice,
        evaluate_button,
        mode_choice,
        preflight_button,
        prepare_button,
        report_button,
        resume_button,
        run_tag,
        setup_button,
        tracking_choice,
        train_button,
        validate_button,
    )


@app.cell
def setup_environment(
    BRANCH,
    LORA_REPO_DIR,
    REPO_DIR,
    REPO_URL,
    run_cmd,
    setup_button,
):
    if setup_button.value:
        if (REPO_DIR / ".git").exists():
            _status = run_cmd(["git", "status", "--porcelain"], capture=True).stdout
            if _status.strip():
                # Uploaded datasets/notebooks must not block environment setup.
                print("Local changes detected; skipping git pull and keeping all files.")
            else:
                _branch = run_cmd(["git", "branch", "--show-current"], capture=True).stdout.strip()
                if _branch != BRANCH:
                    raise RuntimeError(f"Expected branch {BRANCH}, found {_branch}; switch manually first")
                run_cmd(["git", "pull", "--ff-only", "origin", BRANCH])
        elif REPO_DIR.exists():
            raise FileExistsError(f"Existing directory is not a git repo: {REPO_DIR}")
        else:
            REPO_DIR.parent.mkdir(parents=True, exist_ok=True)
            run_cmd(["git", "clone", "--branch", BRANCH, REPO_URL, str(REPO_DIR)],
                    cwd=REPO_DIR.parent)
        # Independent checkout: never clone two repos into REPO_DIR.
        if not LORA_REPO_DIR.exists():
            run_cmd(["git", "clone", "--branch", "main",
                     "https://github.com/VietDocMemory/doc-to-lora.git", str(LORA_REPO_DIR)],
                    cwd=REPO_DIR.parent)
        elif not (LORA_REPO_DIR / ".git").exists():
            raise FileExistsError(f"Existing directory is not a git repo: {LORA_REPO_DIR}")
        else:
            print(f"Keeping existing checkout: {LORA_REPO_DIR}")
        # Use the project's Python, not the Molab kernel's Python/dependencies.
        # Single-GPU training does not need the train extra (DeepSpeed build).
        run_cmd(["uv", "sync", "--python", "3.12", "--extra", "test", "--extra", "atomize-local"])
        run_cmd(["uv", "run", "python", "-c",
                 "import doc_to_atom, torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"])
    return


@app.cell
def dataset_paths(
    REPO_DIR,
    annotation_backend,
    dataset_choice,
    mo,
    mode_choice,
    run_tag,
    tracking_choice,
):
    import re as _re

    if not _re.fullmatch(r"[A-Za-z0-9_-]+", run_tag.value):
        raise ValueError("Run ID must contain only letters, numbers, _ or -")
    prefix = dataset_choice.value
    raw_path = REPO_DIR / "data" / f"{prefix}_raw.jsonl"
    atoms_path = REPO_DIR / "data" / f"{prefix}_atoms.jsonl"
    if prefix == "squad_medium_repaired_20261104":
        repaired_dir = REPO_DIR / "outputs" / "squad-medium-repaired-20261104"
        raw_path = repaired_dir / "raw_source.jsonl"
        atoms_path = repaired_dir / "atoms.jsonl"
    # Never mix locally generated annotations with MiniMax artifacts.
    annotation_namespace = prefix
    if annotation_backend.value == "local_qwen":
        annotation_namespace = f"{prefix}_qwen3_14b"
        atoms_path = REPO_DIR / "data" / f"{annotation_namespace}_atoms.jsonl"
    # Separate output roots protect old runs and prevent config/dataset collisions.
    output_dir = (REPO_DIR / "outputs" / "molab-unified" / annotation_namespace /
                  mode_choice.value / run_tag.value)
    notebook_config = output_dir / "configs" / "notebook.yaml"
    # Keep preflight outside the run-ID namespace (exp01-preflight is a valid ID).
    preflight_dir = REPO_DIR / "outputs" / "molab-preflight" / annotation_namespace / mode_choice.value / run_tag.value
    mo.accordion({"Đường dẫn đang dùng": mo.md(
        f"- Raw: {raw_path}\n- Atoms: {atoms_path}\n"
        f"- Run: {output_dir}\n- W&B: {tracking_choice.value}")})
    return atoms_path, notebook_config, output_dir, preflight_dir, raw_path


@app.cell
def data_validation(REPO_DIR, atoms_path, raw_path, run_cmd):
    def validate_pair():
        if not raw_path.is_file() or not atoms_path.is_file():
            raise FileNotFoundError(f"Missing raw/atomized source pair: {raw_path}, {atoms_path}")
        # Strong source-aware validation, NOT just training's standalone structural check.
        check = r'''
    import json,sys
    from doc_to_atom.data.io import validate_jsonl
    from doc_to_atom.data.semantic_validation import load_source_records
    raw,atoms=sys.argv[1:3]
    stats=validate_jsonl(atoms,source_path=raw,reject_span_mismatch=False)
    print(json.dumps(stats,ensure_ascii=False,indent=2))
    if stats.get("errors",0) or stats.get("invalid_spans",0) or stats.get("source_answer_mismatches",0) or stats.get("parse_errors",0):
        raise SystemExit("Source contract validation failed")
    if stats.get("records") != len(load_source_records(raw)):
        raise SystemExit("Some source records are missing from atomized data")
    '''
        run_cmd(["uv", "run", "python", "-c", check,
                 str(raw_path), str(atoms_path)])
        return True

    def ensure_repo_ready():
        if not (REPO_DIR / ".venv").is_dir():
            raise RuntimeError("Run step 1 (uv sync) before using train/evaluate")

    return ensure_repo_ready, validate_pair


@app.cell
def annotation_command(
    annotation_backend,
    annotation_budget,
    annotation_reasoning,
    atoms_path,
    raw_path,
):
    def atomization_command():
        if annotation_backend.value == "local_qwen":
            return ["uv", "run", "--extra", "atomize-local", "doc2atom-atomize",
                    "--provider", "local_qwen", "--model", "Qwen/Qwen3-14B",
                    "--input", str(raw_path), "--output", str(atoms_path),
                    "--max-completion-tokens", str(annotation_budget.value), "--resume"]
        return ["uv", "run", "doc2atom-atomize",
                "--provider", "minimax",
                "--input", str(raw_path), "--output", str(atoms_path),
                "--max-completion-tokens", str(annotation_budget.value),
                "--reasoning-effort", annotation_reasoning.value, "--resume"]

    return (atomization_command,)


@app.cell
def prepare_data(
    annotation_backend,
    atomization_command,
    atoms_path,
    ensure_repo_ready,
    prepare_button,
    raw_path,
    run_cmd,
    validate_button,
    validate_pair,
):
    if prepare_button.value:
        import subprocess
        ensure_repo_ready()
        if not raw_path.exists() and raw_path.name == "squad_molab_raw.jsonl":
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            run_cmd(["uv", "run", "scripts/prepare_dataset.py", "--dataset", "squad",
                     "--output", str(raw_path), "--train-rows", "16",
                     "--validation-rows", "8"])
        if not raw_path.exists():
            raise FileNotFoundError("Upload matching raw JSONL to data/ first; do not use atoms as raw")
        complete = False
        if atoms_path.is_file() and annotation_backend.value == "minimax":
            try:
                complete = validate_pair()
            except subprocess.CalledProcessError:
                raise RuntimeError(
                    "Cached annotations failed source-aware validation. No automatic paid retry was made. "
                    "Inspect invalid_span_details and repair into a separate output. "
                    "Select the repaired raw/atoms pair before training. "
                    "Use the CLI --resume explicitly if the cache is merely incomplete."
                ) from None
        if not complete:
            if annotation_backend.value == "minimax":
                run_cmd(["uv", "run", "python", "-c",
                         "from doc_to_atom.atomization.client import MiniMaxConfig; MiniMaxConfig.from_env()"])
            if annotation_backend.value == "local_qwen":
                # Molab sets UV_NO_SYNC=1; --extra alone cannot install dependencies.
                run_cmd(["uv", "sync", "--python", "3.12", "--extra", "test", "--extra", "atomize-local"])
            print("Atomization backend:", annotation_backend.value)
            run_cmd(atomization_command())
        else:
            print("Cached atomization fully validated; no paid API call needed")
        validate_pair()
    if validate_button.value:
        ensure_repo_ready()
        validate_pair()
    return


@app.cell
def experiment_config(
    REPO_DIR,
    config_button,
    ensure_repo_ready,
    mode_choice,
    notebook_config,
    run_cmd,
    tracking_choice,
):
    def prepare_config():
        ensure_repo_ready()
        if mode_choice.value in {"four_stage", "four_stage_aligned"}:
            base = REPO_DIR / "configs/reconstruction/molab_blackwell_1gpu.yaml"
        else:
            base = REPO_DIR / "configs/reconstruction/molab_single_gpu.yaml"
        # All config mutation happens in the project venv, not notebook kernel.
        builder = r'''
    import sys,yaml
    from pathlib import Path
    from doc_to_atom.config import load_and_resolve_config,validate_config,config_fingerprint
    base,destination,mode,tracking=sys.argv[1:5]
    config=load_and_resolve_config(base,require_runnable=True)
    config["runtime"]["wandb_mode"]=tracking
    config["runtime"]["checkpoint_upload"]="best_weights" if tracking=="online" else "none"
    if mode=="four_stage_aligned":
        config=load_and_resolve_config(str(Path(base).parent.parent / "experiments/molab_aligned_qa_v2_reviewed_diagnostic.yaml"),require_runnable=True)
        config["runtime"]["wandb_mode"]=tracking
        config["runtime"]["checkpoint_upload"]="best_weights" if tracking=="online" else "none"
    if mode=="smoke":
        config["profile"]={"name":"molab-unified-smoke","family":"experiments"}
        config["training"]["max_steps"]=1
        config["training"]["max_epochs"]=10
        config["training"]["gradient_accumulation_steps"]=1
        config["training"]["effective_global_batch"]=1
        config["training"]["micro_batch_size"]=1
        config["training"]["validation_every_steps"]=1
        config["training"]["checkpoint_every_steps"]=1
        config["training"]["stage4_only_best"]=False
        config["data"]["max_questions_per_sample"]=1
    elif mode=="four_stage":
        config["profile"]={"name":"molab-unified-four-stage","family":"experiments"}
        config["deviations"]=[*config.get("deviations",[]),{
          "id":"MOLAB-UNIFIED-SHORTENED-STAGES",
          "description":"800 optimizer steps, 200 steps each curriculum stage",
          "rationale":"One-GPU diagnostic; not the paper training schedule",
          "affected_metrics":["answer_f1","refusal_f1","training_loss"]}]
        config["training"].update({"micro_batch_size":1,"gradient_accumulation_steps":16,
          "effective_global_batch":16,"curriculum_boundaries":[200,400,600],
          "initial_curriculum_step":0,"max_steps":800,"max_epochs":10000,
          "validation_every_steps":200,"checkpoint_every_steps":200,
          "stage4_only_best":True,"early_stopping_patience":100})
        config["data"].update({"max_context_tokens":1024,"max_atom_tokens":96,
          "max_answer_tokens":64,"max_questions_per_sample":3})
        config["runtime"].update({"distributed_backend":"none",
          "reranker_device":"cpu","gradient_checkpointing":False})
    validate_config(config,require_runnable=True)
    path=Path(destination)
    if path.exists():
        old=load_and_resolve_config(path,require_runnable=True)
        if config_fingerprint(old)!=config_fingerprint(config):
            raise SystemExit("Existing run config differs. Choose a NEW run ID; never overwrite.")
        print("Reusing identical config",path,config_fingerprint(old))
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False),encoding="utf-8")
        restored=load_and_resolve_config(path,require_runnable=True)
        assert config_fingerprint(restored)==config_fingerprint(config)
        print("Wrote config and verified round-trip fingerprint",config_fingerprint(config))
    '''
        run_cmd(["uv", "run", "python", "-c", builder,
                 str(base), str(notebook_config), mode_choice.value, tracking_choice.value])
        return notebook_config
    if config_button.value:
        prepare_config()
    return (prepare_config,)


@app.cell
def gpu_preflight(
    atoms_path,
    ensure_repo_ready,
    json,
    notebook_config,
    preflight_button,
    preflight_dir,
    prepare_config,
    raw_path,
    run_cmd,
    sha256_file,
    validate_pair,
):
    def preflight_marker():
        return preflight_dir / "verified.json"

    def expected_preflight_meta():
        commit=run_cmd(["git","rev-parse","HEAD"],capture=True).stdout.strip()
        return {"git_commit":commit,"config_sha256":sha256_file(notebook_config),
                "raw_sha256":sha256_file(raw_path),
                "atoms_sha256":sha256_file(atoms_path)}

    if preflight_button.value:
        ensure_repo_ready()
        validate_pair()
        prepare_config()
        meta=expected_preflight_meta()
        if preflight_marker().is_file():
            saved=json.loads(preflight_marker().read_text(encoding="utf-8"))
            if saved != meta:
                raise ValueError("Preflight belongs to another config/dataset: use a new Run ID")
            print("Verified preflight already exists. No extra GPU run.")
        else:
            if (preflight_dir / "manifests/run.json").exists():
                raise FileExistsError("Preflight run already exists; review it before retrying")
            run_cmd(["uv", "run", "python", "-c",
                     "import torch; assert torch.cuda.is_available(), 'Enable a GPU in Molab before preflight'"])
            run_cmd(["uv","run","doc2atom-train","--config",str(notebook_config),
                     "--data",str(atoms_path),"--output",str(preflight_dir),
                     "--max-steps","1","--max-questions","1",
                     "--wandb-mode","disabled"])
            _result_file=preflight_dir / "reports/training_result.json"
            _result=json.loads(_result_file.read_text(encoding="utf-8"))
            assert _result["training"]["optimizer_steps"]==1, "GPU preflight did not complete 1 step"
            preflight_marker().write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
            print("GPU preflight succeeded; original run has not started.")
    return expected_preflight_meta, preflight_marker


@app.cell
def training(
    atoms_path,
    ensure_repo_ready,
    expected_preflight_meta,
    json,
    notebook_config,
    output_dir,
    preflight_marker,
    prepare_config,
    resume_button,
    run_cmd,
    tracking_choice,
    train_button,
    validate_pair,
):
    if train_button.value or resume_button.value:
        if train_button.value and resume_button.value:
            raise ValueError("Train and Resume cannot be launched together")
        ensure_repo_ready()
        validate_pair()
        prepare_config()
        cmd=["uv","run","doc2atom-train","--config",str(notebook_config),
             "--data",str(atoms_path),"--output",str(output_dir),
             "--wandb-mode",tracking_choice.value,"--wandb-project","doc-to-atom"]
        if resume_button.value:
            if not (output_dir / "checkpoints/last.json").is_file():
                raise FileNotFoundError("Cannot resume: missing exact-state checkpoints/last.json")
            cmd += ["--resume","latest"]
        else:
            if (output_dir / "manifests/run.json").exists():
                raise FileExistsError("Run already started. Use Resume or a new Run ID")
            if not preflight_marker().is_file():
                raise RuntimeError("Run GPU preflight first")
            if json.loads(preflight_marker().read_text(encoding="utf-8")) != expected_preflight_meta():
                raise RuntimeError("Preflight fingerprint differs; rerun with a new Run ID")
        run_cmd(cmd)
    return


@app.cell
def evaluation(
    atoms_path,
    ensure_repo_ready,
    evaluate_button,
    json,
    mo,
    output_dir,
    raw_path,
    run_cmd,
    sha256_file,
    validate_pair,
):
    if evaluate_button.value:
        ensure_repo_ready()
        validate_pair()
        snapshot=output_dir / "config/resolved.yaml"
        best=output_dir / "checkpoints/best.json"
        if not best.is_file():
            raise FileNotFoundError("best.json missing: stage-4 may not have been reached; resume training")
        if not snapshot.is_file():
            raise FileNotFoundError("Missing training config/resolved.yaml")
        pointer=json.loads(best.read_text(encoding="utf-8"))
        step=pointer["optimizer_step"]
        predictions=output_dir / "predictions" / f"validation-best-step{step}.jsonl"
        if predictions.is_file():
            # Existing predictions are never blindly accepted. Source-aware scoring
            # refuses stale gold fields and joins on question_id.
            _first_line=next((x for x in predictions.read_text(encoding="utf-8").splitlines() if x.strip()), None)
            if _first_line is None:
                raise ValueError(f"Predictions file is empty; review it before retrying: {predictions}")
            first=json.loads(_first_line)
            if (first.get("source_fingerprint") != sha256_file(raw_path) or
                first.get("atomized_fingerprint") != sha256_file(atoms_path) or
                first.get("checkpoint_step") != step):
                raise ValueError("Existing predictions belong to different checkpoint/dataset")
            _scored=run_cmd(["uv","run","doc2atom-evaluate","--predictions",str(predictions),
                            "--data",str(atoms_path),"--source",str(raw_path)], capture=True)
            # The score-only CLI returns JSON but does not save the metrics file.
            _metrics_path=output_dir / "metrics/evaluation_validation.json"
            _metrics_path.parent.mkdir(parents=True, exist_ok=True)
            _metrics_path.write_text(json.dumps(json.loads(_scored.stdout), ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8")
        else:
            run_cmd(["uv","run","doc2atom-evaluate","--config",str(snapshot),
                     "--data",str(atoms_path),"--source",str(raw_path),
                     "--checkpoint",str(best),"--output",str(predictions),
                     "--split","validation","--wandb-mode","disabled"])
        mo.output.append(mo.md(f"Validation predictions: `{predictions}`"))
    return


@app.cell
def results(json, mo, output_dir, report_button, run_cmd, sha256_file):
    if report_button.value:
        metrics=output_dir / "metrics/evaluation_validation.json"
        training=output_dir / "reports/training_result.json"
        if training.is_file():
            result=json.loads(training.read_text(encoding="utf-8"))
            brief=result.get("training",{})
            mo.output.append(mo.md(
                f"## Training · optimizer steps: **{brief.get('optimizer_steps')}**, "
                f"early stopped: **{brief.get('early_stopped')}**, "
                f"best validation LM: **{brief.get('best_validation_lm')}**"))
        if metrics.is_file():
            measured=json.loads(metrics.read_text(encoding="utf-8"))
            rows=[{"Metric":k,"Value":measured.get(k)} for k in
                  ("count","f1","exact_match","rouge_l","refusal_f1",
                   "false_refusal_rate","false_answer_rate","recall_at_1",
                   "recall_at_4","recall_at_8","mrr","latency_ms",
                   "checkpoint_step")]
            mo.output.append(mo.md("## Evaluation"))
            mo.output.append(mo.ui.table(rows))
        if (output_dir / "train_log.jsonl").is_file() and metrics.is_file():
            # Report writes a unique path and never overwrites old artifacts.
            _report_key=sha256_file(output_dir / "train_log.jsonl")[:12] + "-" + sha256_file(metrics)[:12]
            report_path=output_dir / "reports" / f"medium_summary_{_report_key}.json"
            if not report_path.exists():
                run_cmd(["uv","run","python","scripts/report_medium_run.py",
                         "--run",str(output_dir),"--output",str(report_path)])
            summary=json.loads(report_path.read_text(encoding="utf-8"))
            stages=[{"Stage":stage,"Updates":v["optimizer_updates"],
                     "Top-K":str(v["top_k"]),"LM loss":v["loss_means"].get("lm"),
                     "Irrelevant loss":v["loss_means"].get("irrelevant")}
                    for stage,v in summary["stages"].items()]
            mo.output.append(mo.md("## Observed stage losses (not paper values)"))
            mo.output.append(mo.ui.table(stages))
        if not training.is_file() and not metrics.is_file():
            mo.output.append(mo.md("No training or evaluation results in this run yet."))
    return


@app.cell
def squad_diagnostic_results(REPO_DIR, json, mo):
    _diagnostic_root = REPO_DIR / "outputs/squad-minimax-e2e-20261113"
    _summary_path = _diagnostic_root / "summary.json"
    if _summary_path.exists():
        _summary = json.loads(_summary_path.read_text())
        _rows = [
            {"System": _name, "Answer F1": round(_metric["f1"], 4),
             "Exact match": round(_metric["exact_match"], 4),
             "Refusal F1": round(_metric["refusal_f1"], 4)}
            for _name, _metric in _summary["metrics"].items()
        ]
        mo.vstack([
            mo.md("## SQuAD · GPU diagnostic\n"
                  "Nguồn: squad_molab_atoms.jsonl · 8 train / 4 validation · 16 steps.\n\n"
                  "**Đã chạy thành công, nhưng chưa có cải thiện answer F1.** "
                  "Điểm answer chỉ dựa trên 4 câu hỏi; không phải full benchmark."),
            mo.ui.table(_rows),
            mo.md(f"Best step: **{_summary['checkpoint_step']}** · "
                  f"Peak VRAM: **{_summary['peak_allocated_bytes'] / 1024**3:.1f} GiB**\n\n"
                  f"Kết quả: {_diagnostic_root}\n\n"
                  "Chạy lại với output root mới: uv run python scripts/run_squad_diagnostic.py "
                  "--output-root outputs/squad-minimax-e2e-NEW"),
        ])
    else:
        mo.md(f"Chưa có summary tại {_summary_path}")
    return


@app.cell
def exp01_followup_results(REPO_DIR, json, mo):
    _followup_root = REPO_DIR / "outputs/exp01-followup-20261115"
    _followup_status_path = _followup_root / "status.json"
    _followup_rows = []
    for _path in sorted((_followup_root / "metrics").glob("*.json")):
        if _path.stem.startswith("overfit_"):
            continue
        _metric = json.loads(_path.read_text())
        _followup_rows.append({
            "Điều kiện": _path.stem,
            "Answer F1 (%)": round(100 * _metric["f1"], 2),
            "EM (%)": round(100 * _metric["exact_match"], 2),
            "Từ chối sai": _metric["refusal_confusion"]["fp"],
            "Câu rỗng": _metric["empty_answerable_count"],
        })
    _followup_views = [
        mo.md("## exp01 · chẩn đoán tiếp nối\n"
              "Cell chỉ đọc kết quả; chạy lại cell để cập nhật, không khởi chạy GPU. "
              "Oracle dùng gold labels, không phải cấu hình triển khai."),
        mo.md("Trạng thái: **" + (
            json.loads(_followup_status_path.read_text())["phase"]
            if _followup_status_path.exists() else "chưa có kết quả") + "**"),
    ]
    if _followup_rows:
        _followup_views.append(mo.ui.table(_followup_rows))
    _overfit_summary_path = _followup_root / "overfit/summary.json"
    if _overfit_summary_path.exists():
        _overfit_summary = json.loads(_overfit_summary_path.read_text())
        _control_rows = []
        for _condition in ("correct_memory", "wrong_memory", "no_memory"):
            _metric = _overfit_summary[_condition]
            _control_rows.append({
                "Memory": _condition,
                "F1 (%)": round(100 * _metric["f1"], 2),
                "EM (%)": round(100 * _metric["exact_match"], 2),
            })
        _followup_views.extend([
            mo.md("### Oracle LM-only · 4 mẫu train\n"
                  "**Đây là kiểm tra overfit trên tập train, không đo tổng quát hóa.** "
                  f"Best step: {_overfit_summary['best_step']}; "
                  f"đã chạy {_overfit_summary['steps_completed']} steps."),
            mo.ui.table(_control_rows),
        ])
    _followup_views.append(mo.md(f"Artifacts: `{_followup_root}`"))
    mo.vstack(_followup_views)
    return


@app.cell
def counterfactual_memory_results(REPO_DIR, json, mo):
    _cf_root = REPO_DIR / "outputs/counterfactual-memory-20261115"
    _cf_path = _cf_root / "summary.json"
    if _cf_path.exists():
        _cf_summary = json.loads(_cf_path.read_text())
        _cf_rows = []
        for _split, _controls in _cf_summary["final"].items():
            _cf_rows.append({
                "Tập": _split,
                "Số mẫu": _controls["correct"]["count"],
                "Memory đúng · EM (%)": round(100 * _controls["correct"]["original_em"], 2),
                "Cả cặp đúng (%)": round(100 * _controls["correct"]["pair_original_em"], 2),
                "Theo memory tráo · EM (%)": round(100 * _controls["swapped"]["supplied_memory_em"], 2),
                "Paraphrase · EM (%)": round(100 * _controls["paraphrase"]["original_em"], 2),
                "Không memory · EM (%)": round(100 * _controls["none"]["original_em"], 2),
            })
        mo.vstack([
            mo.md("## Memory có theo document không?\n"
                  "**Thử nghiệm tổng hợp, không phải điểm SQuAD.** "
                  "Mỗi archive có hai document cho hai mã khác nhau, nhưng câu hỏi giống hệt. "
                  "Chỉ học 6 mẫu train; không dùng holdout để chọn checkpoint."),
            mo.ui.table(_cf_rows),
            mo.md(
                f"Best step: **{_cf_summary['best_step']}** · "
                f"Đã chạy: **{_cf_summary['steps_completed']} steps**\n\n"
                "**Đã chứng minh:** đáp án đổi đúng theo memory trong các cặp train "
                "và với tên archive mới trên bộ thử nhỏ này.\n\n"
                "**Chưa đạt:** sinh giá trị chưa thấy khi train. "
                "Base có context đạt 100% trên cả ba tập, nhưng injected memory đạt 0% "
                "trên heldout_value. Chưa thể coi đây là khả năng đọc memory tổng quát.\n\n"
                "Cột memory tráo được chấm theo đáp án của document thực sự được cấp, "
                "không phải document gốc. Cả cặp đúng đòi hỏi đúng cả hai trường hợp mâu thuẫn.\n\n"
                "Giới hạn: một seed, 16 mẫu tổng hợp, một atom/mẫu; "
                "paraphrase chỉ là cách diễn đạt khác của cùng nhiệm vụ.\n\n"
                "Hướng tiếp: tăng đa dạng giá trị/quan hệ và giữ riêng tập đáp án mới; "
                "chỉ thêm router/loss phụ sau khi oracle vượt được kiểm tra này."),
            mo.md(f"Artifacts: `{_cf_root}` · "
                  "Hướng dẫn: `docs/counterfactual_memory_diagnostic.md`\n\n"
                  "Cell chỉ đọc kết quả; không khởi chạy training."),
        ])
    else:
        mo.md(f"Chưa có kết quả: {_cf_path}")
    return


@app.cell
def value_transfer_results(REPO_DIR, json, mo):
    _vt_views = [mo.md(
        "## Chuyển giá trị đáp án chưa thấy\n"
        "Oracle LM-only, 36 mẫu train với 12 giá trị; "
        "24 mẫu entity mới và 12 mẫu với 4 giá trị không dùng khi fit. "
        "**Đây là bộ thử tổng hợp phục vụ phát triển, không phải điểm SQuAD.**"
    )]
    _vt_comparison = []
    for _label, _folder in (
        ("Từng mẫu · tối đa 400 updates", "value-transfer-diverse-20261115"),
        ("Cặp mâu thuẫn · tối đa 200 updates", "value-transfer-paired-20261115"),
    ):
        _vt_root = REPO_DIR / "outputs" / _folder
        _vt_summary_path = _vt_root / "summary.json"
        if _vt_summary_path.exists():
            _vt_s = json.loads(_vt_summary_path.read_text())
            _vt_controls = _vt_s["final"]
            _vt_comparison.append({
                "Run": _label,
                "Best step": _vt_s["best_step"],
                "Lượt mẫu train": _vt_s.get("example_exposures", _vt_s["steps_completed"]),
                "Train EM (%)": round(100 * _vt_controls["train"]["correct"]["original_em"], 2),
                "Train pair EM (%)": round(100 * _vt_controls["train"]["correct"]["pair_original_em"], 2),
                "Entity mới EM (%)": round(100 * _vt_controls["heldout_entity"]["correct"]["original_em"], 2),
                "Giá trị mới EM (%)": round(100 * _vt_controls["heldout_value"]["correct"]["original_em"], 2),
                "Giá trị mới paraphrase (%)": round(100 * _vt_controls["heldout_value"]["paraphrase"]["original_em"], 2),
            })
        else:
            _vt_status_path = _vt_root / "status.json"
            _vt_status = json.loads(_vt_status_path.read_text()) if _vt_status_path.exists() else {"phase": "chưa chạy"}
            _vt_views.append(mo.md(f"**{_label}:** {_vt_status}"))
    if _vt_comparison:
        _vt_views.append(mo.ui.table(_vt_comparison))
    _vt_views.append(mo.md(
        "Hai run dùng cùng dữ liệu, seed, LR và tối đa 400 lượt mẫu; "
        "khác số update và cách gộp gradient. Checkpoint chỉ chọn bằng train pair EM rồi train F1. "
        "Không dùng điểm holdout để chọn checkpoint. Một seed chưa đủ kết luận ổn định.\n\n"
        "Mã nguồn mỗi run được lưu trong `source_snapshot/`. "
        "Chạy lại cell để đọc kết quả mới; cell không khởi chạy GPU."
    ))
    if len(_vt_comparison) == 2:
        _vt_views.append(mo.md(
            "**Kết quả hiện tại:** học theo cặp cải thiện train EM và entity mới, "
            "nhưng cả hai run vẫn đạt 0/12 trên giá trị chưa thấy khi fit. "
            "Base có context đạt 12/12. Chưa vượt được gate value-transfer; "
            "không áp dụng recipe này vào training chính chỉ dựa trên điểm train. "
            "Bước tiếp là kiểm tra thông tin giá trị qua encoder/compiler và một control giữ token."
        ))
    mo.vstack(_vt_views)
    return


@app.cell
def memory_retention_results(REPO_DIR, json, mo):
    _ret_root = REPO_DIR / "outputs/memory-retention-reader-20261115"
    if not (_ret_root / "summary.json").exists():
        _ret_root = REPO_DIR / "outputs/memory-retention-20261115"
    _ret_path = _ret_root / "summary.json"
    if _ret_path.exists():
        _ret_summary = json.loads(_ret_path.read_text())
        _ret_previous = json.loads((REPO_DIR / "outputs/exp01-followup-20261115/summary.json").read_text())
        _ret_rows = []
        for _label, _metric in (
            ("Compiled · router · step 608", _ret_previous["checkpoint_metrics"]["routed_best"]),
            ("Compiled · oracle gold", _ret_previous["checkpoint_metrics"]["oracle_best"]),
            ("Base · full context", _ret_previous["checkpoint_metrics"]["base_context"]),
            ("Text · oracle gold", _ret_summary["text_metrics"]["oracle_full_text"]),
            ("Text · oracle · 96 tokens/atom", _ret_summary["text_metrics"]["oracle_encoder_visible_text"]),
            ("Text · routed · 96 tokens/atom", _ret_summary["text_metrics"]["routed_encoder_visible_text"]),
        ):
            _ret_rows.append({
                "Đường đọc bằng chứng": _label,
                "Answer F1 (%)": round(100 * _metric["f1"], 2),
                "EM (%)": round(100 * _metric["exact_match"], 2),
                "Câu rỗng /100": _metric["empty_answerable_count"],
            })
        _ret_probe_rows = []
        for _stage, _probe in _ret_summary["representation_probes"].items():
            _ret_probe_rows.append({
                "Stage": _stage,
                "Dimensions": _probe["feature_dim"],
                "Known-value prototype (%)": round(100 * _probe["known_value_cross_entity"]["raw_cosine"]["accuracy"], 2),
                "New-value labeled-prototype (%)": round(100 * _probe["unseen_value_labeled_prototype_probe"]["raw_cosine"]["accuracy"], 2),
                "Pair cosine median": round(_probe["conflicting_pair_cosine_median"], 4),
            })
        mo.vstack([
            mo.md("## Bằng chứng còn trong atoms không?\n"
                  "Answer F1/EM trên cùng 100 câu validation có đáp án. "
                  "**Text reader tiêu tốn prompt tokens, không phải parameter-only memory.** "
                  "Oracle dùng gold atom IDs; routed replay lựa chọn của checkpoint 608."),
            mo.ui.table(_ret_rows),
            mo.md("### Thông tin giá trị ở encoder/compiler\n"
                  "**Đây là phép dò hậu kiểm có nhãn, không phải điểm sinh đáp án.** "
                  "Prototype của giá trị mới được lấy có nhãn từ một entity trong tập đánh giá; "
                  "đo nhận diện trên hai entity còn lại (8 mẫu, 4 giá trị)."),
            mo.ui.table(_ret_probe_rows),
            mo.md("Atoms giữ bằng chứng hữu ích và base đọc được khi cấp text. "
                  "Các vector vẫn phân biệt được giá trị trong phép dò nhỏ, nên chưa có cơ sở "
                  "kết luận pooling xóa hết thông tin. Khả năng sinh giá trị mới qua LoRA vẫn chưa đạt.\n\n"
                  "Reader đối chứng tái sử dụng: `doc_to_atom.inference.atom_text.AtomTextReader`. "
                  "Chế độ này opt-in, từ chối active compiled memory, không thay QueryEngine mặc định.\n\n"
                  f"Artifacts: `{_ret_root}`\n\n"
                  "Hướng dẫn: `docs/memory_retention_controls.md`. Cell chỉ đọc kết quả."),
        ])
    else:
        mo.md(f"Chưa có kết quả: {_ret_path}")
    return


@app.cell
def effective_injection_results(REPO_DIR, json, mo):
    _inj_root = REPO_DIR / "outputs/effective-injection-20261115"
    _inj_path = _inj_root / "summary.json"
    if _inj_path.exists():
        _inj_summary = json.loads(_inj_path.read_text())
        _inj_scale_rows = []
        for _scale, _metric in _inj_summary["train_scale_metrics"].items():
            _inj_scale_rows.append({
                "Scale": float(_scale),
                "Train EM (%)": round(100 * _metric["original_em"], 2),
                "Train pair EM (%)": round(100 * _metric["pair_original_em"], 2),
                "Train LM loss": round(_metric["mean_answer_lm_loss"], 4),
                "Local delta/base · median": round(_metric["median_layer_last_token_delta_ratio"], 3),
            })
        _inj_final_rows = []
        for _split, _controls in _inj_summary["final"].items():
            _metric = _controls["correct"]
            _inj_final_rows.append({
                "Tập": _split,
                "Số mẫu": _metric["count"],
                "EM (%)": round(100 * _metric["original_em"], 2),
                "Pair EM (%)": round(100 * _metric["pair_original_em"], 2),
                "Đáp án LM loss": round(_metric["mean_answer_lm_loss"], 4),
                "Không memory LM loss": round(_controls["none"]["mean_answer_lm_loss"], 4),
                "First-token rank · median": _metric["median_expected_first_token_rank"],
            })
        mo.vstack([
            mo.md("## Effective LoRA có tác động lên decoder không?\n"
                  "**Không training mới.** Đổi scale bằng gate một lần, giữ nguyên A/B và alpha/rank. "
                  "Chỉ dùng train pair EM, train F1 rồi train LM loss để chọn scale. "
                  "Đây là kiểm tra checkpoint tổng hợp, không phải điểm QA tự nhiên."),
            mo.ui.table(_inj_scale_rows),
            mo.md(f"Scale chọn trên train: **{_inj_summary['selected_scale']}**."),
            mo.ui.table(_inj_final_rows),
            mo.md("Full effective BA vẫn phân biệt được giá trị trong phép dò prototype có nhãn; "
                  "đây không phải khả năng sinh giá trị mới. Injection làm thay đổi module outputs "
                  "rõ rệt, không có dấu hiệu tất cả delta biến mất do BF16.\n\n"
                  "**Giá trị mới vẫn 0/12**, đồng thời teacher-forced loss còn cao hơn không memory. "
                  "Giảm scale chưa sửa được mapping từ memory sang đáp án mới. "
                  "Không thay scale mặc định dựa trên kết quả một checkpoint nhỏ.\n\n"
                  "Local delta/base chỉ đo prompt-time output của từng target với input đã chịu "
                  "ảnh hưởng các layer trước; không phải so sánh whole-model residual.\n\n"
                  f"Artifacts: `{_inj_root}` · Hướng dẫn: `docs/effective_injection_controls.md`. "
                  "Cell chỉ đọc artifacts, code hiển thị."),
        ])
    else:
        mo.md(f"Chưa có kết quả: {_inj_path}")
    return


@app.cell
def alignment_and_reader_results(REPO_DIR, json, mo):
    _ar_views = [mo.md(
        "## Alignment ablation và reader dùng được qua CLI\n"
        "Hai mục tiêu được tách rõ: thử sửa parameter memory và đường đọc token evidence opt-in."
    )]
    _ar_root = REPO_DIR / "outputs/value-alignment-ablation-20261115"
    _ar_path = _ar_root / "summary.json"
    if _ar_path.exists():
        _ar_summary = json.loads(_ar_path.read_text())
        _ar_rows = []
        for _arm, _result in _ar_summary["arms"].items():
            _ar_final = _result["final"]
            _ar_rows.append({
                "Nhánh": _arm,
                "Best step": _result["best_step"],
                "Lượt mẫu": _result["example_exposures"],
                "Train EM (%)": round(100 * _ar_final["train"]["correct"]["original_em"], 2),
                "Entity mới EM (%)": round(100 * _ar_final["heldout_entity"]["correct"]["original_em"], 2),
                "Giá trị mới EM (%)": round(100 * _ar_final["heldout_value"]["correct"]["original_em"], 2),
                "Giá trị mới paraphrase (%)": round(100 * _ar_final["heldout_value"]["paraphrase"]["original_em"], 2),
            })
        _ar_views.extend([
            mo.md("### 1. Thử nghiệm alignment\n"
                  "Cùng khởi tạo, lịch paired updates, 800 lượt mẫu mỗi nhánh; "
                  "chọn checkpoint chỉ bằng train. Holdout mới: plum, salmon, khaki, azure; "
                  "entity mới: Kelrin, Dovath."),
            mo.ui.table(_ar_rows),
            mo.md("**Chưa có cải thiện new-value generation với auxiliary loss này.** "
                  "Không bật trong production config. Head không được cấp vào generator khi đánh giá; "
                  "cosine alignment không phải điểm QA."),
        ])
    _rt_root = REPO_DIR / "outputs/atom-text-cli-v2-20261115"
    _rt_path = _rt_root / "summary.json"
    if _rt_path.exists():
        _rt_summary = json.loads(_rt_path.read_text())
        _rt_old = json.loads((REPO_DIR / "outputs/exp01-followup-20261115/summary.json").read_text())
        _rt_comparison = []
        for _label, _metric in (
            ("Compiled · mặc định", _rt_old["checkpoint_metrics"]["routed_best"]),
            ("Atom text · opt-in", _rt_summary["metrics"]),
        ):
            _rt_comparison.append({
                "Reader": _label,
                "Answer F1 (%)": round(100 * _metric["f1"], 2),
                "EM (%)": round(100 * _metric["exact_match"], 2),
                "Từ chối sai /100": _metric["refusal_confusion"]["fp"],
                "Trả lời sai probe /200": _metric["refusal_confusion"]["fn"],
                "Refusal F1 (%)": round(100 * _metric["refusal_f1"], 2),
            })
        _ar_views.extend([
            mo.md("### 2. Reader qua inference/CLI\n"
                  "Đánh giá thực tế cả 100 câu answerable và 200 probe tổng hợp, "
                  "không chỉ replay predictions. Cùng checkpoint 608 và router/reranker."),
            mo.ui.table(_rt_comparison),
            mo.md("Bật rõ ràng bằng `--reader-mode atom_text`; mặc định vẫn `compiled`. "
                  "**Atom text chiếm prompt tokens, không phải parameter-only memory.** "
                  "Null weight được ghi lại nhưng không dùng làm ngưỡng refusal trong text mode. "
                  "Ba false answers tăng thêm trên probe là trade-off cần theo dõi.\n\n"
                  "Kết quả ghi reader_mode, evidence_mode và compiled_memory_used trong provenance. "
                  "Score-only từ chối trộn reader modes.\n\n"
                  "Hướng dẫn: `docs/atom_text_reader_mode.md` và `docs/value_alignment_ablation.md`.\n\n"
                  f"Artifacts: `{_rt_root}` và `{_ar_root}`. "
                  "Folder launcher lỗi đầu tiên được giữ riêng; không dùng làm kết quả."),
        ])
    else:
        _ar_views.append(mo.md(f"Chưa có kết quả CLI: {_rt_path}"))
    mo.vstack(_ar_views)
    return


@app.cell(disabled=True)
def optional_export():
    # folder = Path("/marimo/doc-to-atom/outputs/molab-unified")

    # zip_path = shutil.make_archive(
    #     base_name=str(folder),
    #     format="zip",
    #     root_dir=str(folder.parent),
    #     base_dir=folder.name
    # )

    # print(f"Đã nén thành công: {zip_path}")
    # print(f"Dung lượng: {Path(zip_path).stat().st_size / 1024**3:.2f} GB")
    return


@app.cell(disabled=True)
def optional_qwen_demo():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_name = "Qwen/Qwen3-14B"

    # load the tokenizer and the model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
        device_map="auto"
    )

    # prepare the model input
    prompt = "Give me a short introduction to large language model."
    messages = [
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True # Switches between thinking and non-thinking modes. Default is True.
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    # conduct text completion
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=32768
    )
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()

    # parsing thinking content
    try:
        # rindex finding 151668 (</think>)
        index = len(output_ids) - output_ids[::-1].index(151668)
    except ValueError:
        index = 0

    thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
    content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

    print("thinking content:", thinking_content)
    print("content:", content)
    return


if __name__ == "__main__":
    app.run()
