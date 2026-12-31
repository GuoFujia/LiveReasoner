#!/usr/bin/env bash
# Public equivalent of the server's DPO sweep launcher: explicit checkpoints only.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 4 ]]; then
  echo "Usage: $0 INPUT_JSON ANIMAL MERGED_SFT_MODEL DPO_ADAPTER [DPO_ADAPTER ...]" >&2
  exit 2
fi
INPUT_JSON="$1"; ANIMAL="$2"; MODEL_BASE="$3"; shift 3
export PYTHONPATH="${ROOT}/third_party/llava:${PYTHONPATH:-}"
for CHECKPOINT in "$@"; do
  RUN_NAME="$(basename "${CHECKPOINT}")"
  "${PYTHON:-python}" "${ROOT}/new_inference/run_llava_batch_inference_parallel.py" \
    --input_json "${INPUT_JSON}" --animal "${ANIMAL}" \
    --model_base "${MODEL_BASE}" --model_path "${CHECKPOINT}" \
    --lora_adapter_only --output_dir "${ROOT}/outputs/dpo/${RUN_NAME}" \
    --batch_size "${BATCH_SIZE:-4}" --gpus "${GPUS:-0}" \
    --num_processes "${NUM_PROCESSES:-1}" --merge_results
 done
