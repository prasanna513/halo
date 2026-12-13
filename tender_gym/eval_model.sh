#!/usr/bin/env bash
# Model-agnostic, zero-API-key evaluation script for Verran Tender Gym.
#
#   bash tender_gym/eval_model.sh <model> [seed] [eval file]
#
# Supports three modes automatically:
#   1. Pre-started / external endpoints: set MODEL_BASE_URL (and optionally JUDGE_BASE_URL) to score
#      against already-running vLLM/SGLang servers (e.g., HF Jobs network groups).
#   2. Local vLLM (when `vllm` is on PATH): serves the open judge (Qwen/Qwen3.8-27B-FP8 on :8001)
#      and the candidate model (:8000) with auto-detected tool/reasoning parsers from tender_gym.model_profile.
#   3. Zero-extra-dependency fallback (plain Halo 1.3.1 training image without `vllm` on PATH):
#      serves both models via `python -m tender_gym.local_openai_server` (torch + transformers only).
set -euo pipefail

MODEL=${1:?usage: bash tender_gym/eval_model.sh <model> [seed] [eval file]}
SEED=${2:-}
DATASET=${3:-}
JUDGE=${TENDER_JUDGE:-Qwen/Qwen3.8-27B-FP8}
HALO_ROOT=${HALO_ROOT:-$(pwd)}
export HALO_ROOT
export PYTHONPATH="${HALO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

python -m tender_gym.author > /tmp/tender_build.log
python -m tender_gym.halo_data >> /tmp/tender_build.log

PIDS=()
trap 'kill ${PIDS[@]+"${PIDS[@]}"} 2>/dev/null || true' EXIT

wait_ready() {
  local url=$1 pid=$2 log=$3
  for _ in $(seq 1 240); do
    curl -sf "$url" > /dev/null && return 0
    if [ -n "$pid" ]; then
      kill -0 "$pid" 2>/dev/null || { tail -80 "$log"; exit 1; }
    fi
    sleep 5
  done
  [ -n "$log" ] && [ -f "$log" ] && tail -80 "$log"
  exit 1
}

# Detect serving flags for this model from config.json / chat_template (overridable via env vars)
eval "$(python -m tender_gym.model_profile "$MODEL" --halo-root "$HALO_ROOT" --format shell)"
echo "[eval_model] model=$MODEL tool_parser=${DETECTED_TOOL_PARSER:-none} reasoning_parser=${DETECTED_REASONING_PARSER:-none}"

# Resolve GPU assignment if starting any local server
if [ -z "${MODEL_BASE_URL:-}" ] || [ -z "${JUDGE_BASE_URL:-}" ]; then
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    IFS=, read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
  else
    GPUS=($(nvidia-smi --query-gpu=index --format=csv,noheader))
  fi
  MGPU=${GPUS[0]}
  if [ ${#GPUS[@]} -ge 2 ]; then
    JGPU=${GPUS[1]}; JSHARE=0.88; SHARE=0.88
  else
    JGPU=$MGPU; JSHARE=0.38; SHARE=0.52
  fi
fi

# 1. Judge server (external or local)
if [ -n "${JUDGE_BASE_URL:-}" ]; then
  export TENDER_JUDGE_MODEL="${TENDER_JUDGE_MODEL:-$JUDGE}"
  export TENDER_JUDGE_BASE_URL="$JUDGE_BASE_URL"
  export TENDER_JUDGE_KEY_ENV="${TENDER_JUDGE_KEY_ENV:-TENDER_JUDGE_KEY}"
  export TENDER_JUDGE_KEY="${TENDER_JUDGE_KEY:-local}"
  export TENDER_JUDGE_EFFORT="${TENDER_JUDGE_EFFORT:-none}"
else
  if command -v vllm >/dev/null 2>&1; then
    CUDA_VISIBLE_DEVICES=$JGPU vllm serve "$JUDGE" --port 8001 --tensor-parallel-size 1 \
      --gpu-memory-utilization "$JSHARE" --max-model-len 65536 --max-num-seqs 256 \
      --enable-prefix-caching --reasoning-parser qwen3 --served-model-name "$JUDGE" \
      > /tmp/tender_judge.log 2>&1 &
  else
    echo "[eval_model] vllm not on PATH; starting transformers fallback server for judge $JUDGE"
    CUDA_VISIBLE_DEVICES=$JGPU python -m tender_gym.local_openai_server \
      --model "$JUDGE" --served-model-name "$JUDGE" --port 8001 \
      > /tmp/tender_judge.log 2>&1 &
  fi
  JPID=$!
  PIDS+=($JPID)
  wait_ready "http://localhost:8001/health" "$JPID" /tmp/tender_judge.log
  export TENDER_JUDGE_MODEL="$JUDGE"
  export TENDER_JUDGE_BASE_URL="http://localhost:8001/v1"
  export TENDER_JUDGE_KEY_ENV=TENDER_JUDGE_KEY
  export TENDER_JUDGE_KEY=local
  export TENDER_JUDGE_EFFORT=none
fi

# 2. Candidate model server (external or local)
if [ -n "${MODEL_BASE_URL:-}" ]; then
  BASE_URL="$MODEL_BASE_URL"
else
  if [ "${DETECTED_SERVE_BACKEND:-vllm}" = "vllm" ] && command -v vllm >/dev/null 2>&1; then
    VLLM_ARGS=(
      "$MODEL" --port 8000 --tensor-parallel-size 1
      --gpu-memory-utilization "$SHARE" --max-num-seqs 256 --dtype auto
      --enable-prefix-caching --max-model-len 65536
      --served-model-name "$MODEL"
    )
    if [ -n "${DETECTED_TOOL_PARSER:-}" ]; then
      VLLM_ARGS+=(--enable-auto-tool-choice --tool-call-parser "$DETECTED_TOOL_PARSER")
    fi
    if [ -n "${DETECTED_REASONING_PARSER:-}" ]; then
      VLLM_ARGS+=(--reasoning-parser "$DETECTED_REASONING_PARSER")
    fi
    if [ -n "${DETECTED_CHAT_TEMPLATE:-}" ]; then
      VLLM_ARGS+=(--chat-template "$DETECTED_CHAT_TEMPLATE")
    fi
    if [ -n "${DETECTED_EXTRA_VLLM_ARGS:-}" ]; then
      eval "EXTRA_ARR=(${DETECTED_EXTRA_VLLM_ARGS})"
      VLLM_ARGS+=("${EXTRA_ARR[@]}")
    fi
    # Halo merged mistral3 exports ship HF shards (model.safetensors.index.json) without consolidated.safetensors;
    # force HF config/tokenizer/load format when params.json is present without consolidated weights.
    if [ -d "$MODEL" ] && [ -f "$MODEL/model.safetensors.index.json" ] && [ -f "$MODEL/params.json" ] && [ ! -f "$MODEL/consolidated.safetensors" ]; then
      VLLM_ARGS+=(--config-format hf --load-format safetensors --tokenizer-mode hf)
    fi
    CUDA_VISIBLE_DEVICES=$MGPU vllm serve "${VLLM_ARGS[@]}" > /tmp/tender_vllm.log 2>&1 &
  else
    echo "[eval_model] vllm not on PATH or transformers backend selected; starting local_openai_server for $MODEL"
    export TENDER_MAX_WORKERS="${TENDER_MAX_WORKERS:-8}"
    export TENDER_MAX_TOKENS="${TENDER_MAX_TOKENS:-2048}"
    CUDA_VISIBLE_DEVICES=$MGPU python -m tender_gym.local_openai_server \
      --model "$MODEL" --served-model-name "$MODEL" --port 8000 \
      --max-new-tokens-cap 2048 \
      > /tmp/tender_vllm.log 2>&1 &
  fi
  MPID=$!
  PIDS+=($MPID)
  wait_ready "http://localhost:8000/health" "$MPID" /tmp/tender_vllm.log
  BASE_URL="http://localhost:8000/v1"
fi

# 3. Score with Halo eval_env via tender_gym.score
python -m tender_gym.score \
  --model "$MODEL" \
  --base_url "$BASE_URL" \
  ${SEED:+--seed "$SEED"} \
  ${DATASET:+--dataset "$DATASET"} \
  --out "tender_eval${SEED:+_seed$SEED}.json"
