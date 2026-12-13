"""Launch and monitor Verran Tender Gym (ft-mistral) training and evaluation on Hugging Face Jobs.

Uses official Halo 1.3.1 ECR Public images and a private HF Storage Bucket (`prasanna513/halo-runs`)
for code sync, cached Hub weights, merged checkpoints, and evaluation reports.

Usage:
    python3 -m tender_gym.hf_jobs sync
    python3 -m tender_gym.hf_jobs sft --run-id v1-ministral3-14b
    python3 -m tender_gym.hf_jobs eval --eval-id base-ministral3-14b --model mistralai/Ministral-3-14B-Reasoning-2512 --seeds 1,2,3
    python3 -m tender_gym.hf_jobs rl --run-id v1-ministral3-14b --sft-dir /outputs/runs/v1-ministral3-14b/sft_merged
    python3 -m tender_gym.hf_jobs status <job_id> [<job_id> ...]
"""
from __future__ import annotations

import argparse
import os
import shlex
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_args, **_kwargs):
        return False
from huggingface_hub import HfApi, Volume

REPO_ROOT = Path(__file__).resolve().parent.parent
TENDER_ROOT = Path(__file__).resolve().parent
load_dotenv(REPO_ROOT / ".env")

HALO_TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
HALO_VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1"
HALO_SGLANG_IMAGE = "public.ecr.aws/whitecircle/halo:sglang-0.5.22-1.3.1"

DEFAULT_BUCKET = "prasanna513/halo-runs"
DEFAULT_HUB_MODEL = "prasanna513/ministral-3-14b-tender-gym-grpo"
DEFAULT_DATA_REPO = "narangankit86/verran-tender-gym-data"
BASE_MODEL = "mistralai/Ministral-3-14B-Reasoning-2512"
JUDGE_MODEL = "Qwen/Qwen3.8-27B-FP8"

SYNC_SKIP_DIRS = {"__pycache__", ".git", "space"}
SYNC_SKIP_FILES = {".env", ".DS_Store"}


def _api() -> tuple[HfApi, str]:
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        raise RuntimeError("HF_TOKEN is not set (check halo-private/.env).")
    return HfApi(token=tok), tok


def sync_code(bucket: str = DEFAULT_BUCKET) -> None:
    api, _ = _api()
    api.create_bucket(bucket.split("/")[-1], private=True, exist_ok=True)
    files: list[tuple[Path, str]] = []
    for p in sorted(TENDER_ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(TENDER_ROOT)
        if any(part in SYNC_SKIP_DIRS for part in rel.parts):
            continue
        if rel.name in SYNC_SKIP_FILES or rel.suffix == ".pyc":
            continue
        # Skip large local generated outputs except the two small tracked eval jsonls
        if rel.parts[0] == "output" and rel.name not in ("halo_eval.jsonl", "halo_val.jsonl"):
            continue
        if rel.parts[0] == "runs":
            continue
        files.append((p, f"code/tender_gym/{rel.as_posix()}"))
    api.batch_bucket_files(bucket, add=files)
    print(f"Synced {len(files)} files to hf://buckets/{bucket}/code/tender_gym/")


def launch_sft(
    run_id: str,
    bucket: str = DEFAULT_BUCKET,
    hub_model: str = DEFAULT_HUB_MODEL,
    flavor: str = "h200",
    timeout: str = "3h",
) -> str:
    sync_code(bucket)
    api, hf_token = _api()
    run_out = f"/outputs/runs/{run_id}"
    tag = f"{run_id}-sft"

    script = f"""set -euo pipefail
echo "=== [SFT] Copying tender_gym to /workspace/tender_gym ==="
rm -rf /workspace/tender_gym
cp -r /outputs/code/tender_gym /workspace/tender_gym
mkdir -p /workspace/tender_gym/output/warmstart /tmp/sft_work {run_out}

echo "=== [SFT] Downloading teaching/conversations.jsonl from {DEFAULT_DATA_REPO} ==="
python -c '
import os, shutil
from huggingface_hub import hf_hub_download
p = hf_hub_download("{DEFAULT_DATA_REPO}", "teaching/conversations.jsonl", repo_type="dataset", token=os.environ.get("HF_TOKEN"))
shutil.copy2(p, "/workspace/tender_gym/output/warmstart/sft_s2.jsonl")
print("Copied SFT dataset:", p)
'

echo "=== [SFT] Pre-flight check: chat template & completion spans ==="
python -c '
import json
from transformers import AutoProcessor
from halo.data.completion_spans import resolve_span_bounds, resolve_completion_spans
from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template

proc = AutoProcessor.from_pretrained("{BASE_MODEL}")
tok = proc.tokenizer
rows = [json.loads(l) for l in open("/workspace/tender_gym/output/warmstart/sft_s2.jsonl")]
lengths = []
for i, r in enumerate(rows):
    txt = tok.apply_chat_template(r["messages"], tools=r["tools"], tokenize=False)
    ids = tok(txt, add_special_tokens=False)["input_ids"]
    lengths.append(len(ids))
lengths.sort()
print(f"All {{len(rows)}} rows rendered cleanly! Token len p50={{lengths[len(lengths)//2]}} p90={{lengths[int(len(lengths)*0.9)]}} max={{lengths[-1]}}")

eos_ids = resolve_eos_token_ids(tok)
bounds = resolve_span_bounds(tok, "[/INST]", eos_ids, template_owner=proc)
print("Resolved SpanBounds:", bounds)
txt0 = tok.apply_chat_template(rows[0]["messages"], tools=rows[0]["tools"], tokenize=False)
ids0 = tok(txt0, add_special_tokens=False)["input_ids"]
resp_ids = tokenize_response_template("[/INST]", tok)
starts, ends = resolve_completion_spans(ids0, resp_ids, eos_ids, span_bounds=bounds)
asst_turns = sum(1 for m in rows[0]["messages"] if m["role"] == "assistant")
unmasked = sum(e - s for s, e in zip(starts, ends))
print(f"Row 0: total_tokens={{len(ids0)}} assistant_turns={{asst_turns}} spans={{len(starts)}} unmasked_tokens={{unmasked}} ({{100*unmasked/len(ids0):.1f}}%)")
assert len(starts) == asst_turns, f"Expected {{asst_turns}} spans, got {{len(starts)}}!"
'

echo "=== [SFT] Launching Halo SFT ==="
cd /workspace
torchrun --nproc_per_node=1 scripts/training/sft.py \
  tender_gym/halo_configs/runs/ministral3_14b_sft.yaml \
  --output_dir=/tmp/sft_work/checkpoints \
  --report_to=none

LAST_CKPT=$(ls -d /tmp/sft_work/checkpoints/checkpoint-* | sort -V | tail -n 1)
echo "=== [SFT] Final checkpoint: $LAST_CKPT ==="

echo "=== [SFT] Saving train_metrics.json ==="
LAST_CKPT="$LAST_CKPT" python -c '
import json, os
from pathlib import Path
ckpt = Path(os.environ["LAST_CKPT"])
state = json.loads((ckpt / "trainer_state.json").read_text())
metrics = {{
    "run_id": "{run_id}-sft",
    "base_model": "{BASE_MODEL}",
    "final_checkpoint": ckpt.name,
    "global_step": state.get("global_step"),
    "epoch": state.get("epoch"),
    "log_history": state.get("log_history", []),
}}
Path("{run_out}/sft_train_metrics.json").write_text(json.dumps(metrics, indent=2))
print("Saved sft_train_metrics.json, steps:", state.get("global_step"))
'

echo "=== [SFT] Merging PEFT adapter into standalone BF16 checkpoint ==="
python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "$LAST_CKPT" \
  --output_dir /tmp/sft_work/merged

echo "=== [SFT] Copying adapter to bucket {run_out}/sft_adapter ==="
rm -rf {run_out}/sft_adapter
cp -r "$LAST_CKPT" {run_out}/sft_adapter

echo "=== [SFT] Uploading merged checkpoint to HF Hub {hub_model}@{tag} ==="
python -c '
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo("{hub_model}", repo_type="model", private=True, exist_ok=True)
info = api.upload_folder(
    folder_path="/tmp/sft_work/merged",
    repo_id="{hub_model}",
    repo_type="model",
    commit_message="Upload {tag} merged SFT checkpoint (Ministral-3-14B-Reasoning-2512 on Verran Tender Gym)",
)
api.create_tag("{hub_model}", tag="{tag}", repo_type="model", exist_ok=True)
print("Uploaded & tagged:", "{hub_model}@{tag}", info)
'
echo "=== [SFT] COMPLETE ==="
"""

    job = api.run_job(
        image=HALO_TRAIN_IMAGE,
        command=["bash", "-lc", script],
        flavor=flavor,
        timeout=timeout,
        name=f"sft-{run_id}",
        env={
            "PYTHONPATH": "/workspace",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/tmp/hf",
            "HF_DATASETS_CACHE": "/tmp/hf/datasets",
        },
        secrets={"HF_TOKEN": hf_token},
        volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
    )
    print(f"Submitted SFT job: {job.id} ({job.url})")
    return job.id


def launch_merge(
    run_id: str,
    adapter_dir: str,
    merged_out: str,
    flavor: str = "cpu-performance",
    bucket: str = DEFAULT_BUCKET,
    timeout: str = "45m",
) -> str:
    sync_code(bucket)
    api, hf_token = _api()
    script = f"""set -euo pipefail
export HF_HOME=/tmp/hf
export HF_DATASETS_CACHE=/tmp/hf/datasets
mkdir -p /tmp/merge_work
echo "=== [MERGE] Copying adapter {adapter_dir} to local NVMe ==="
cp -r {shlex.quote(adapter_dir)} /tmp/merge_work/adapter
echo "=== [MERGE] Merging PEFT adapter with Halo merge_peft_adapters.py --streaming ==="
cd /workspace
python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir /tmp/merge_work/adapter \
  --output_dir /tmp/merge_work/merged \
  --streaming
echo "=== [MERGE] Copying merged checkpoint to bucket {merged_out} ==="
mkdir -p {shlex.quote(merged_out)}
cp -r /tmp/merge_work/merged/. {shlex.quote(merged_out)}/
ls -lh {shlex.quote(merged_out)}
echo "=== [MERGE] COMPLETE ==="
"""
    job = api.run_job(
        image=HALO_TRAIN_IMAGE,
        command=["bash", "-lc", script],
        flavor=flavor,
        timeout=timeout,
        name=f"merge-{run_id}"[:32],
        env={"PYTHONPATH": "/workspace", "HF_HOME": "/tmp/hf"},
        secrets={"HF_TOKEN": hf_token},
        volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
    )
    print(f"Submitted MERGE job: {job.id} ({job.url})")
    return job.id


def launch_eval(
    eval_id: str,
    model: str,
    seeds: str = "1,2,3",
    eval_set: str = "test",
    reasoning_parser: str | None = None,
    tool_parser: str | None = None,
    bucket: str = DEFAULT_BUCKET,
    server_flavor: str = "h200",
    timeout: str = "3h",
) -> tuple[str, str]:
    sync_code(bucket)
    api, hf_token = _api()
    from .model_profile import detect_profile
    # If model lives on the remote HF bucket (/outputs/...), fall back to BASE_MODEL profile unless overridden
    prof = detect_profile(BASE_MODEL if model.startswith("/outputs/") else model)
    tool_parser = tool_parser if tool_parser is not None else prof["tool_call_parser"]
    reasoning_parser = reasoning_parser if reasoning_parser is not None else prof["reasoning_parser"]
    chat_template = prof["chat_template"]
    extra_args_str = " ".join(shlex.quote(x) for x in prof["extra_vllm_args"])
    group = f"eval-{eval_id}"[:32].rstrip("-")
    eval_out = f"/outputs/evals/{eval_id}"
    served_name = eval_id if model.startswith("/outputs/") else model
    stage_cmd = ""
    serve_path = model
    if model.startswith("/outputs/"):
        stage_cmd = (
            f'echo "=== [EVAL-SERVER] Staging {model} to /tmp/eval_model ==="\n'
            f'mkdir -p /tmp/eval_model\n'
            f'cp -r {shlex.quote(model)}/. /tmp/eval_model/\n'
            f'if [ -f /tmp/eval_model/model.safetensors.index.json ] && [ ! -f /tmp/eval_model/consolidated.safetensors ]; then rm -f /tmp/eval_model/params.json; fi\n'
        )
        serve_path = "/tmp/eval_model"

    # Server job: serves both the candidate model (:8000) and the open judge Qwen3.8-27B-FP8 (:8001) on 1x H200
    t_flag = f"--enable-auto-tool-choice --tool-call-parser {shlex.quote(tool_parser)}" if tool_parser else ""
    r_flag = f"--reasoning-parser {shlex.quote(reasoning_parser)}" if reasoning_parser else ""
    ct_flag = f"--chat-template {shlex.quote(chat_template)}" if chat_template else ""
    server_cmd = f"""set -euo pipefail
export HF_HOME=/tmp/hf
export VLLM_SERVER_DEV_MODE=0
mkdir -p {eval_out}
{stage_cmd}echo "=== [EVAL-SERVER] Starting judge {JUDGE_MODEL} on :8001 (gpu_mem=0.38) ==="
vllm serve {shlex.quote(JUDGE_MODEL)} \
  --port 8001 --tensor-parallel-size 1 --gpu-memory-utilization 0.38 \
  --max-model-len 65536 --max-num-seqs 256 --enable-prefix-caching \
  --reasoning-parser qwen3 --served-model-name {shlex.quote(JUDGE_MODEL)} \
  > /tmp/judge.log 2>&1 &
JPID=$!
for i in $(seq 1 240); do
  curl -sf http://localhost:8001/health >/dev/null && break
  kill -0 $JPID 2>/dev/null || {{ tail -80 /tmp/judge.log; exit 1; }}
  sleep 5
done
echo "=== [EVAL-SERVER] Judge ready! Starting candidate {served_name} on :8000 (gpu_mem=0.52) ==="
vllm serve {shlex.quote(serve_path)} \
  --port 8000 --tensor-parallel-size 1 --gpu-memory-utilization 0.52 \
  --max-model-len 65536 --max-num-seqs 256 --dtype auto --enable-prefix-caching \
  {t_flag} {r_flag} {ct_flag} {extra_args_str} \
  --served-model-name {shlex.quote(served_name)} \
  > /tmp/model.log 2>&1 &
MPID=$!
for i in $(seq 1 240); do
  curl -sf http://localhost:8000/health >/dev/null && break
  kill -0 $MPID 2>/dev/null || {{ tail -80 /tmp/model.log; exit 1; }}
  sleep 5
done
echo "=== [EVAL-SERVER] Both servers ready! Waiting for runner completion marker ==="
while [ ! -f {eval_out}/DONE ]; do
  kill -0 $JPID 2>/dev/null || {{ echo "Judge died"; tail -80 /tmp/judge.log; exit 1; }}
  kill -0 $MPID 2>/dev/null || {{ echo "Model died"; tail -80 /tmp/model.log; exit 1; }}
  sleep 10
done
echo "=== [EVAL-SERVER] Runner finished, shutting down cleanly ==="
kill $MPID $JPID 2>/dev/null || true
"""

    runner_cmd = f"""set -euo pipefail
rm -f {eval_out}/DONE
mkdir -p {eval_out}
rm -rf /workspace/tender_gym
cp -r /outputs/code/tender_gym /workspace/tender_gym
cd /workspace
export PYTHONPATH=/workspace
export HALO_ROOT=/workspace

echo "=== [EVAL-RUNNER] Rebuilding worlds from seeds ==="
python -m tender_gym.author > /tmp/tender_build.log
python -m tender_gym.halo_data >> /tmp/tender_build.log

HOST="${{HF_NETWORK_GROUP_PREFIX}}servers"
echo "=== [EVAL-RUNNER] Waiting for http://$HOST:8001/health and :8000/health ==="
for port in 8001 8000; do
  for i in $(seq 1 360); do
    curl -sf "http://$HOST:$port/health" >/dev/null && break
    sleep 5
  done
  curl -sf "http://$HOST:$port/health" >/dev/null
  echo "Port $port ready!"
done

export TENDER_JUDGE_MODEL={shlex.quote(JUDGE_MODEL)}
export TENDER_JUDGE_BASE_URL="http://$HOST:8001/v1"
export TENDER_JUDGE_KEY_ENV=TENDER_JUDGE_KEY
export TENDER_JUDGE_KEY=local
export TENDER_JUDGE_EFFORT=none
export TENDER_JUDGE_CACHE=off

for s in $(echo {shlex.quote(seeds)} | tr ',' ' '); do
  echo "=== [EVAL-RUNNER] Scoring seed $s ==="
  python -m tender_gym.score \
    --model {shlex.quote(served_name)} \
    --base_url "http://$HOST:8000/v1" \
    --eval_set {shlex.quote(eval_set)} \
    --seed "$s" \
    --out "/tmp/eval_seed$s.json" | tee "{eval_out}/summary_seed$s.json"
  cp "/tmp/eval_seed$s.json" "{eval_out}/raw_seed$s.json"
  cp "/tmp/eval_seed$s.jsonl" "{eval_out}/traj_seed$s.jsonl"
done

python -c '
import json, glob
from pathlib import Path
from tender_gym.metrics import summarize
out_dir = Path("{eval_out}")
seeds = [int(x) for x in "{seeds}".split(",")]
per_seed = {{}}
for s in seeds:
    per_seed[str(s)] = summarize(json.loads((out_dir / f"raw_seed{{s}}.json").read_text()))
def avg(fn):
    vals = [fn(v) for v in per_seed.values()]
    return round(sum(vals) / len(vals), 4)
agg = {{
    "eval_id": "{eval_id}",
    "model": "{model}",
    "eval_set": "{eval_set}",
    "seeds": seeds,
    "mean_f2": avg(lambda v: v["detection"]["f2"]),
    "mean_f1": avg(lambda v: v["detection"]["f1"]),
    "mean_precision": avg(lambda v: v["detection"]["precision"]),
    "mean_recall": avg(lambda v: v["detection"]["recall"]),
    "mean_false_alarm_rate": avg(lambda v: v["detection"]["false_alarm_rate"]),
    "mean_score_natural_mix": avg(lambda v: v["score_natural_mix"]),
    "per_seed": per_seed,
}}
(out_dir / "aggregate.json").write_text(json.dumps(agg, indent=2))
print("=== AGGREGATE ===")
print(json.dumps(agg, indent=2))
'
touch {eval_out}/DONE
"""

    sjob = api.run_job(
        image=HALO_VLLM_IMAGE,
        command=["bash", "-lc", server_cmd],
        flavor=server_flavor,
        timeout=timeout,
        name=f"evsrv-{eval_id}"[:32],
        network_group=group,
        network_aliases=["servers"],
        secrets={"HF_TOKEN": hf_token},
        volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
    )
    rjob = api.run_job(
        image=HALO_TRAIN_IMAGE,
        command=["bash", "-lc", runner_cmd],
        flavor="cpu-upgrade",
        timeout=timeout,
        name=f"evrun-{eval_id}"[:32],
        network_group=group,
        network_aliases=["runner"],
        secrets={"HF_TOKEN": hf_token},
        volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
    )
    print(f"Submitted EVAL server: {sjob.id} ({sjob.url})")
    print(f"Submitted EVAL runner: {rjob.id} ({rjob.url})")
    return sjob.id, rjob.id


def launch_rl(
    run_id: str,
    sft_dir: str,
    reasoning_parser: str = "mistral",
    tool_parser: str = "mistral",
    max_steps: int = 24,
    bucket: str = DEFAULT_BUCKET,
    hub_model: str = DEFAULT_HUB_MODEL,
    timeout: str = "4h",
    trainer_only: bool = False,
) -> tuple[str | None, str]:
    sync_code(bucket)
    api, hf_token = _api()
    nebius_key = os.environ.get("NEBIUS_API_KEY")
    if not nebius_key:
        raise RuntimeError("NEBIUS_API_KEY is required for the Qwen3.8-27B judge during RL.")
    group = f"rl-{run_id}"[:32].rstrip("-")
    run_out = f"/outputs/runs/{run_id}"

    r_flag = f"--reasoning-parser {shlex.quote(reasoning_parser)}" if reasoning_parser else ""
    server_cmd = f"""set -euo pipefail
export HF_HOME=/tmp/hf
export NCCL_CUMEM_ENABLE=1
rm -f {run_out}/RL_DONE
echo "=== [RL-SERVER] Preparing SFT checkpoint ({sft_dir}) ==="
python3 -c '
import os, shutil
from huggingface_hub import snapshot_download
src = "{sft_dir}"
if os.path.isdir(src):
    shutil.copytree(src, "/tmp/sft_merged", dirs_exist_ok=True)
else:
    repo, _, rev = src.partition("@")
    snapshot_download(repo, revision=rev or None, local_dir="/tmp/sft_merged", token=os.environ.get("HF_TOKEN"))
print("Model ready at /tmp/sft_merged")
'
echo "=== [RL-SERVER] Launching SGLang 0.5.22 on :30000 ==="
python3 -m sglang.launch_server \
  --model-path /tmp/sft_merged \
  --host 0.0.0.0 --port 30000 \
  --tp-size 1 --context-length 65536 \
  --mem-fraction-static 0.85 \
  --tool-call-parser {shlex.quote(tool_parser)} \
  {r_flag} \
  > /tmp/sglang.log 2>&1 &
SPID=$!
for i in $(seq 1 240); do
  curl -sf http://localhost:30000/v1/models >/dev/null && break
  kill -0 $SPID 2>/dev/null || {{ tail -80 /tmp/sglang.log; exit 1; }}
  sleep 5
done
echo "=== [RL-SERVER] SGLang ready! Waiting for RL_DONE ==="
while [ ! -f {run_out}/RL_DONE ]; do
  kill -0 $SPID 2>/dev/null || {{ echo "SGLang died"; tail -80 /tmp/sglang.log; exit 1; }}
  sleep 10
done
echo "=== [RL-SERVER] Trainer finished, shutting down ==="
kill $SPID 2>/dev/null || true
"""

    trainer_cmd = f"""set -euo pipefail
mkdir -p {run_out}/rl_checkpoints /tmp/rl_work
rm -rf /workspace/tender_gym /tmp/sft_merged
cp -r /outputs/code/tender_gym /workspace/tender_gym
python -c '
import os, shutil
from huggingface_hub import snapshot_download
src = "{sft_dir}"
if os.path.isdir(src):
    shutil.copytree(src, "/tmp/sft_merged", dirs_exist_ok=True)
else:
    repo, _, rev = src.partition("@")
    snapshot_download(repo, revision=rev or None, local_dir="/tmp/sft_merged", token=os.environ.get("HF_TOKEN"))
print("Trainer model ready at /tmp/sft_merged")
'
cd /workspace
export PYTHONPATH=/workspace
export HALO_ROOT=/workspace
export TENDER_JUDGE_CACHE=off

echo "=== [RL-TRAINER] Downloading worlds + RL task list from {DEFAULT_DATA_REPO} ==="
python -c '
import os, shutil, tarfile
from pathlib import Path
from huggingface_hub import hf_hub_download
tok = os.environ.get("HF_TOKEN")
out = Path("/workspace/tender_gym/output")
(out / "halo_data").mkdir(parents=True, exist_ok=True)
p = hf_hub_download("{DEFAULT_DATA_REPO}", "rl/train_tasks.jsonl", repo_type="dataset", token=tok)
shutil.copy2(p, out / "halo_data" / "train_natural_s2.jsonl")
for split in ("train", "teach", "test"):
    tp = hf_hub_download("{DEFAULT_DATA_REPO}", f"worlds/{{split}}.tar.gz", repo_type="dataset", token=tok)
    with tarfile.open(tp, "r:gz") as tf:
        tf.extractall(out)
print("Extracted worlds & train_natural_s2.jsonl!")
'

HOST="${{HF_NETWORK_GROUP_PREFIX}}rollout"
echo "=== [RL-TRAINER] Waiting for SGLang server at http://$HOST:30000/v1/models ==="
for i in $(seq 1 360); do
  curl -sf "http://$HOST:30000/v1/models" >/dev/null && break
  sleep 5
done
curl -sf "http://$HOST:30000/v1/models" >/dev/null
echo "SGLang server is UP!"

HOST="$HOST" python -c '
import os, yaml
cfg = yaml.safe_load(open("tender_gym/halo_configs/runs/ministral3_14b_rl.yaml"))
cfg["model_name_or_path"] = "/tmp/sft_merged"
cfg["output_dir"] = "/tmp/rl_work/checkpoints"
cfg["max_steps"] = {max_steps}
cfg["rollout_server_configs"] = [{{"url": f"http://{{os.environ[\"HOST\"]}}:30000", "group_port": 51216}}]
with open("/tmp/rl_config.yaml", "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print("Wrote /tmp/rl_config.yaml:", cfg["rollout_server_configs"])
'

echo "=== [RL-TRAINER] Launching Halo Environmental GRPO ==="
torchrun --nproc_per_node=1 -m tender_gym.halo_run train /tmp/rl_config.yaml

echo "=== [RL-TRAINER] Merging final checkpoint & saving metrics ==="
LAST_CKPT=$(ls -d /tmp/rl_work/checkpoints/checkpoint-* | sort -V | tail -n 1)
echo "Final RL checkpoint: $LAST_CKPT"
cp -r /tmp/rl_work/checkpoints/* {run_out}/rl_checkpoints/

LAST_CKPT="$LAST_CKPT" python -c '
import json, os
from pathlib import Path
ckpt = Path(os.environ["LAST_CKPT"])
state = json.loads((ckpt / "trainer_state.json").read_text())
metrics = {{
    "run_id": "{run_id}-rl",
    "base_model": "{BASE_MODEL}",
    "final_checkpoint": ckpt.name,
    "global_step": state.get("global_step"),
    "log_history": state.get("log_history", []),
}}
Path("{run_out}/rl_train_metrics.json").write_text(json.dumps(metrics, indent=2))
'

python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "$LAST_CKPT" \
  --output_dir /tmp/rl_work/merged \
  --streaming
rm -f /tmp/rl_work/merged/params.json

echo "=== [RL-TRAINER] Saving merged RL checkpoint to bucket {run_out}/rl_merged ==="
mkdir -p {run_out}/rl_merged
cp -r /tmp/rl_work/merged/. {run_out}/rl_merged/

echo "=== [RL-TRAINER] Uploading merged RL checkpoint to HF Hub {hub_model}@{run_id}-rl ==="
python -c '
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo("{hub_model}", repo_type="model", private=True, exist_ok=True)
api.upload_folder(
    folder_path="/tmp/rl_work/merged",
    repo_id="{hub_model}",
    repo_type="model",
    commit_message="Upload {run_id}-rl merged GRPO checkpoint (Ministral-3-14B-Reasoning-2512 on Verran Tender Gym)",
)
api.create_tag("{hub_model}", tag="{run_id}-rl", repo_type="model", exist_ok=True)
print("Uploaded & tagged merged checkpoint {hub_model}@{run_id}-rl")
' || echo "WARN: HF Hub upload skipped; full merged weights are safely in bucket {run_out}/rl_merged"
touch {run_out}/RL_DONE
echo "=== [RL-TRAINER] COMPLETE ==="
"""

    sjob_id = None
    if not trainer_only:
        sjob = api.run_job(
            image=HALO_SGLANG_IMAGE,
            command=["bash", "-lc", server_cmd],
            flavor="h200",
            timeout=timeout,
            name=f"rlsrv-{run_id}"[:32],
            network_group=group,
            network_aliases=["rollout"],
            secrets={"HF_TOKEN": hf_token},
            volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
        )
        sjob_id = sjob.id
        print(f"Submitted RL server:  {sjob.id} ({sjob.url})")
    tjob = api.run_job(
        image=HALO_TRAIN_IMAGE,
        command=["bash", "-lc", trainer_cmd],
        flavor="h200",
        timeout=timeout,
        name=f"rltrn-{run_id}"[:32],
        network_group=group,
        network_aliases=["trainer"],
        env={
            "PYTHONPATH": "/workspace",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/tmp/hf",
            "HF_DATASETS_CACHE": "/tmp/hf/datasets",
        },
        secrets={"HF_TOKEN": hf_token, "NEBIUS_API_KEY": nebius_key},
        volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
    )
    print(f"Submitted RL trainer: {tjob.id} ({tjob.url})")
    return sjob_id, tjob.id


def status(job_ids: list[str], tail: int = 3500) -> None:
    api, _ = _api()
    for jid in job_ids:
        info = api.inspect_job(job_id=jid)
        print(f"\n=== {jid} ({info.status.stage}) {getattr(info.status, 'message', '') or ''} ===")
        try:
            chunks = []
            for line in api.fetch_job_logs(job_id=jid, follow=False):
                chunks.append(line)
            logs = "".join(chunks)
            print(logs[-tail:] if tail else logs)
        except TypeError:
            # Older signature without follow kwarg: only fetch logs when terminal
            if info.status.stage in ("COMPLETED", "ERROR", "CANCELED"):
                logs = "".join(api.fetch_job_logs(job_id=jid))
                print(logs[-tail:] if tail else logs)
            else:
                print("(job running; streaming skipped)")
        except Exception as e:
            print("logs unavailable:", e)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sync")
    p_sft = sub.add_parser("sft")
    p_sft.add_argument("--run-id", required=True)
    p_sft.add_argument("--flavor", default="h200")
    p_sft.add_argument("--timeout", default="3h")

    p_m = sub.add_parser("merge")
    p_m.add_argument("--run-id", required=True)
    p_m.add_argument("--adapter-dir", required=True)
    p_m.add_argument("--merged-out", required=True)
    p_m.add_argument("--flavor", default="cpu-performance")

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--eval-id", required=True)
    p_eval.add_argument("--model", required=True)
    p_eval.add_argument("--seeds", default="1,2,3")
    p_eval.add_argument("--eval-set", default="test")
    p_eval.add_argument("--reasoning-parser", default=None)
    p_eval.add_argument("--tool-parser", default=None)
    p_eval.add_argument("--timeout", default="3h")

    p_rl = sub.add_parser("rl")
    p_rl.add_argument("--run-id", required=True)
    p_rl.add_argument("--sft-dir", required=True)
    p_rl.add_argument("--reasoning-parser", default="mistral")
    p_rl.add_argument("--tool-parser", default="mistral")
    p_rl.add_argument("--max-steps", type=int, default=24)
    p_rl.add_argument("--timeout", default="4h")
    p_rl.add_argument("--trainer-only", action="store_true")

    p_st = sub.add_parser("status")
    p_st.add_argument("job_ids", nargs="+")
    p_st.add_argument("--tail", type=int, default=3500)

    a = ap.parse_args()
    if a.cmd == "sync":
        sync_code()
    elif a.cmd == "sft":
        launch_sft(a.run_id, flavor=a.flavor, timeout=a.timeout)
    elif a.cmd == "merge":
        launch_merge(a.run_id, a.adapter_dir, a.merged_out, flavor=a.flavor)
    elif a.cmd == "eval":
        launch_eval(
            a.eval_id,
            a.model,
            seeds=a.seeds,
            eval_set=a.eval_set,
            reasoning_parser=a.reasoning_parser,
            tool_parser=a.tool_parser,
            timeout=a.timeout,
        )
    elif a.cmd == "rl":
        launch_rl(
            a.run_id,
            a.sft_dir,
            reasoning_parser=a.reasoning_parser,
            tool_parser=a.tool_parser,
            max_steps=a.max_steps,
            timeout=a.timeout,
            trainer_only=a.trainer_only,
        )
    elif a.cmd == "status":
        status(a.job_ids, tail=a.tail)


if __name__ == "__main__":
    main()
