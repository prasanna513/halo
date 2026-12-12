#!/usr/bin/env bash
# One command that scores a model on the Verran Tender Gym test set:
#
#   bash tender_gym/eval.sh <model> [seed] [eval file]
#
# Run it from the root of a Halo checkout that holds tender_gym/ (the competition fork), on one GPU (an H200; with a
# second GPU the judge gets its own). It needs no API key: the grader's judge is an open model, Qwen3.8-27B (FP8,
# Apache-2.0, thinking off), served with vLLM beside the model being scored. It rebuilds the worlds from their seeds
# (~15 s), serves the judge and the model, runs Halo's eval through tender_gym.score (64 tasks x 4 tries, temperature 1.0)
# and prints F2, F1, precision, recall, false alarms and the mean grade. The model is served under Qwen/Qwen3.5-9B's name
# as well, since the scorer asks for that name by default. Pass a third argument to score another eval file, such as one
# built on fresh test worlds: python -m tender_gym.author --test-seeds ... then python -m tender_gym.halo_data eval-set ...
set -euo pipefail
MODEL=${1:?usage: bash tender_gym/eval.sh <model> [seed] [eval file]}
SEED=${2:-}            # passed to Halo eval only if given (newer Halo has --seed; sampling is random without it)
DATASET=${3:-}
JUDGE=${TENDER_JUDGE:-Qwen/Qwen3.8-27B-FP8}
HALO_ROOT=${HALO_ROOT:-$(pwd)}
export HALO_ROOT

python -m tender_gym.author > /tmp/tender_build.log
python -m tender_gym.halo_data >> /tmp/tender_build.log

PIDS=()
trap 'kill ${PIDS[@]+"${PIDS[@]}"} 2>/dev/null || true' EXIT
wait_ready() {           # port, pid, log
  for _ in $(seq 1 240); do
    curl -sf "http://localhost:$1/health" > /dev/null && return 0
    kill -0 "$2" 2>/dev/null || { tail -50 "$3"; exit 1; }
    sleep 5
  done
  tail -50 "$3"; exit 1
}

# The GPUs this job may use: the model on the first; the judge on the second, or sharing the first when there is only one.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then IFS=, read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"; else GPUS=($(nvidia-smi --query-gpu=index --format=csv,noheader)); fi
MGPU=${GPUS[0]}
if [ ${#GPUS[@]} -ge 2 ]; then JGPU=${GPUS[1]}; JSHARE=0.88; SHARE=0.88; else JGPU=$MGPU; JSHARE=0.40; SHARE=0.48; fi

# The judge first (31 GB of weights, the rest for its cache), so that on one GPU the model takes what is left.
CUDA_VISIBLE_DEVICES=$JGPU vllm serve "$JUDGE" --port 8001 --tensor-parallel-size 1 --gpu-memory-utilization $JSHARE --max-model-len 65536 \
  --max-num-seqs 256 --enable-prefix-caching --reasoning-parser qwen3 --served-model-name "$JUDGE" > /tmp/tender_judge.log 2>&1 &
PIDS+=($!)
wait_ready 8001 $! /tmp/tender_judge.log
export TENDER_JUDGE_MODEL="$JUDGE" TENDER_JUDGE_BASE_URL=http://localhost:8001/v1 TENDER_JUDGE_KEY_ENV=TENDER_JUDGE_KEY TENDER_JUDGE_KEY=local \
  TENDER_JUDGE_EFFORT=none

CUDA_VISIBLE_DEVICES=$MGPU vllm serve "$MODEL" --port 8000 --tensor-parallel-size 1 --gpu-memory-utilization $SHARE --max-num-seqs 256 --dtype auto \
  --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
  --chat-template "$HALO_ROOT/jinja-templates/qwen3/qwen3.5-reasoning-effort.jinja" --max-model-len 65536 \
  --served-model-name $( [ "$MODEL" = "Qwen/Qwen3.5-9B" ] && echo Qwen/Qwen3.5-9B || echo Qwen/Qwen3.5-9B "$MODEL" ) > /tmp/tender_vllm.log 2>&1 &
PIDS+=($!)
wait_ready 8000 $! /tmp/tender_vllm.log

python -m tender_gym.score --model Qwen/Qwen3.5-9B --base_url http://localhost:8000/v1 ${SEED:+--seed "$SEED"} \
  ${DATASET:+--dataset "$DATASET"} --out "tender_eval${SEED:+_seed$SEED}.json"
