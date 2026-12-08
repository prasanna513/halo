"""Modal app for apples-to-apples 3-seed vLLM evaluation of base vs Halo-trained openai/gpt-oss-20b.

Uses Halo's `vllm-0.32.0-1.3.0` image on 1x B200 to serve BOTH:
  - Base model: `unsloth/gpt-oss-20b-BF16`
  - Trained LoRA adapter: `expense-audit-grpo` (loaded from Modal Volume v2 or HF Hub)
in the exact same server process, with the exact same Harmony chat template, reasoning parser,
held-out eval split (`prasanna513/expense-audit-eval`), temperature, and 3 seeds (42, 43, 44).

Usage:
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run expense_audit/integrations/halo/modal_eval.py::eval_vllm_3seed
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

app = modal.App("halo-expense-audit-eval")

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

vllm_image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        setup_dockerfile_commands=["RUN ln -sf /usr/bin/python3 /usr/local/bin/python"],
    )
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' datasets")
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
        }
    )
)

if modal.is_local():
    _repo_root = Path(__file__).resolve().parents[3]
    _ea = _repo_root / "expense_audit"
    vllm_image = (
        vllm_image
        .add_local_dir(str(_ea / "fraudrl"), "/opt/expense_audit/fraudrl")
        .add_local_file(str(_ea / "scripts" / "eval_statement_3seed.py"), "/opt/expense_audit/scripts/eval_statement_3seed.py")
        .add_local_file(str(_repo_root / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja"), "/opt/gpt-oss-harmony.jinja")
    )


@app.function(
    image=vllm_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def eval_vllm_3seed(
    run_id: str = "v1-grpo-r32-ep2",
    adapter_dir: str = "/mnt/halo/checkpoints/gptoss-20b-expense-audit-grpo",
    eval_dataset_id: str = "prasanna513/expense-audit-eval",
    eval_split: str = "test",
    seeds: str = "42,43,44",
    temperature: float = 0.6,
    max_tokens: int = 4096,
    reasoning_effort: str = "low",
    eval_base: bool = True,
    eval_trained: bool = True,
) -> dict:
    volume.reload()
    base_model = "unsloth/gpt-oss-20b-BF16"
    adapter_name = "expense-audit-grpo"

    vllm_cmd = [
        "vllm",
        "serve",
        base_model,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--chat-template",
        "/opt/gpt-oss-harmony.jinja",
        "--reasoning-parser-plugin",
        "/opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser",
        "openai_gptoss",
        "--max-model-len",
        "16384",
        "--gpu-memory-utilization",
        "0.90",
    ]
    if eval_trained:
        ap = Path(adapter_dir)
        if not (ap / "adapter_model.safetensors").exists():
            ckpts = sorted(
                [p for p in ap.glob("checkpoint-*") if (p / "adapter_model.safetensors").exists()],
                key=lambda p: int(p.name.split("-")[-1]),
            )
            if not ckpts:
                raise RuntimeError(f"No adapter found under {adapter_dir}")
            ap = ckpts[-1]
        vllm_cmd.extend(
            [
                "--enable-lora",
                "--max-lora-rank",
                "32",
                "--lora-modules",
                f"{adapter_name}={ap}",
            ]
        )

    print("Starting vLLM server:", " ".join(vllm_cmd), flush=True)
    log_file = open("/tmp/vllm_server.log", "w")
    proc = subprocess.Popen(vllm_cmd, stdout=log_file, stderr=subprocess.STDOUT)

    try:
        ready = False
        for i in range(180):
            if proc.poll() is not None:
                log_file.flush()
                tail = Path("/tmp/vllm_server.log").read_text()[-4000:]
                raise RuntimeError(f"vLLM exited early ({proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        print(f"vLLM ready after {i * 2}s", flush=True)
                        break
            except Exception:
                pass
            time.sleep(2)
        if not ready:
            raise RuntimeError("vLLM did not become ready within 360s")

        out_reports = {}
        report_dir = Path(f"/mnt/halo/eval_reports/{run_id}")
        report_dir.mkdir(parents=True, exist_ok=True)

        targets = []
        if eval_base:
            targets.append(("base", base_model))
        if eval_trained:
            targets.append(("trained", adapter_name))

        for label, model_name in targets:
            out_file = report_dir / f"vllm_{label}_3seed.json"
            cmd = [
                "python3",
                "/opt/expense_audit/scripts/eval_statement_3seed.py",
                "--data",
                eval_dataset_id,
                "--hf-split",
                eval_split,
                "--base-url",
                "http://127.0.0.1:8000/v1",
                "--model",
                model_name,
                "--seeds",
                seeds,
                "--temperature",
                str(temperature),
                "--max-tokens",
                str(max_tokens),
                "--reasoning-effort",
                reasoning_effort,
                "--workers",
                "32",
                "--out",
                str(out_file),
            ]
            print(f"\n=== Running 3-seed eval: {label} ({model_name}) ===", flush=True)
            subprocess.run(cmd, check=True)
            data = json.loads(out_file.read_text())
            out_reports[label] = data["summary"]

        volume.commit()
        return out_reports
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        log_file.close()
