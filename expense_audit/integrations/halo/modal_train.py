"""Modal app for Halo Offline GRPO training of openai/gpt-oss-20b on 1x B200.

Usage:
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run expense_audit/integrations/halo/modal_train.py::train_offline_grpo
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import modal

app = modal.App("halo-expense-audit-train")

CONFIG_LOCAL = Path(__file__).resolve().parent / "offline-grpo-gptoss-20b-expense-audit.yaml"

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

train_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_file(
        str(CONFIG_LOCAL),
        "/workspace/offline-grpo-gptoss-20b-expense-audit.yaml",
    )
)


@app.function(
    image=train_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_offline_grpo(
    run_id: str = "v1-grpo-r32-ep2",
    hub_repo_id: str = "prasanna513/gpt-oss-20b-expense-audit-grpo",
    dataset_id: str = "prasanna513/expense-audit-offline-grpo@train",
    output_dir: str = "",
    max_steps: int = -1,
    private_hub: bool = True,
) -> dict:
    from huggingface_hub import HfApi

    if not output_dir:
        output_dir = f"/mnt/halo/checkpoints/{run_id}"

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "eval_reports"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    cfg_path = Path("/workspace/offline-grpo-gptoss-20b-expense-audit.yaml")
    cfg_text = cfg_path.read_text()
    cfg_text = cfg_text.replace("prasanna513/expense-audit-offline-grpo@train", dataset_id)
    cfg_text = cfg_text.replace("/mnt/halo/checkpoints/gptoss-20b-expense-audit-grpo", output_dir)
    run_cfg = Path("/tmp/run_offline_grpo.yaml")
    run_cfg.write_text(cfg_text)

    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "scripts/training/grpo/offline.py",
        str(run_cfg),
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")

    t0 = time.time()
    print("Launching Halo Offline GRPO:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    elapsed = round(time.time() - t0, 1)

    volume.commit()

    out_path = Path(output_dir)
    if (out_path / "adapter_model.safetensors").exists():
        adapter_dir = out_path
    else:
        ckpts = sorted(
            [p for p in out_path.glob("checkpoint-*") if (p / "adapter_model.safetensors").exists()],
            key=lambda p: int(p.name.split("-")[-1]),
        )
        if not ckpts:
            raise RuntimeError(f"No adapter_model.safetensors found in {out_path}")
        adapter_dir = ckpts[-1]

    print(f"Training finished in {elapsed}s. Clean adapter dir: {adapter_dir}", flush=True)

    stage_dir = Path("/tmp/hf_upload_adapter")
    stage_dir.mkdir(parents=True, exist_ok=True)
    allow_patterns = (
        "adapter_config.json",
        "adapter_model.safetensors",
        "chat_template.jinja",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "README.md",
        "training_provenance.json",
    )
    copied = []
    for name in allow_patterns:
        src = adapter_dir / name
        if src.exists():
            (stage_dir / name).write_bytes(src.read_bytes())
            copied.append(name)

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id=hub_repo_id, repo_type="model", private=private_hub, exist_ok=True)
    api.upload_folder(
        folder_path=str(stage_dir),
        repo_id=hub_repo_id,
        repo_type="model",
        commit_message=f"[{run_id}] Upload Halo Offline GRPO LoRA adapter for openai/gpt-oss-20b expense audit",
    )
    api.create_tag(repo_id=hub_repo_id, repo_type="model", tag=run_id, exist_ok=True)
    print(f"Uploaded {copied} to https://huggingface.co/{hub_repo_id} (tag: {run_id})", flush=True)

    return {
        "run_id": run_id,
        "elapsed_sec": elapsed,
        "adapter_dir": str(adapter_dir),
        "uploaded_files": copied,
        "hub_repo_id": hub_repo_id,
        "hub_tag": run_id,
    }
