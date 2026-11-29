#!/usr/bin/env bash
# A1 full eval: 500 ep (50/task), horizon 8, same protocol as A3 / E3.
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs
CKPT_ROOT="${ROOT}/runs/bitvla-bf16+libero_10_no_noops+b16+lr-0.0004--image_aug--v4-tar01-s1--image_aug+tar-0.1--10000_chkpt"
CKPT="${CKPT_ROOT}/lora_adapter"
LOG="$ROOT/logs/eval_a1_driver.out"
{
  echo "[eval_a1] $(date -Iseconds) start"
  source /root/miniconda3/etc/profile.d/conda.sh
  conda activate bitvla
  unset PYOPENGL_PLATFORM
  export MUJOCO_GL=osmesa
  export PYTHONPATH="${ROOT}/openvla-oft/LIBERO:${ROOT}/openvla-oft/bitvla:${PYTHONPATH:-}"
  if [[ ! -d "${CKPT}" ]]; then
    echo "[eval_a1] missing checkpoint: ${CKPT}"
    exit 1
  fi
  for stem in action_head proprio_projector; do
    src="${CKPT_ROOT}/${stem}--10000_checkpoint.pt"
    dst="${CKPT}/${stem}--10000_checkpoint.pt"
    if [[ -f "${src}" && ! -f "${dst}" ]]; then
      cp -a "${src}" "${dst}"
      echo "[eval_a1] copied ${stem} into lora_adapter"
    fi
  done
  for f in dataset_statistics.json preprocessor_config.json processor_config.json \
    special_tokens_map.json tokenizer.json tokenizer_config.json; do
    src="${CKPT_ROOT}/${f}"
    dst="${CKPT}/${f}"
    if [[ -f "${src}" && ! -f "${dst}" ]]; then
      cp -a "${src}" "${dst}"
      echo "[eval_a1] copied ${f} into lora_adapter"
    fi
  done
  NUM_TRIALS=50 OPEN_LOOP=8 EXEC_MODE=chunk CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
    bash scripts/eval_tar.sh "${CKPT}" a1-s1-h8
  echo "[eval_a1] $(date -Iseconds) exit=$?"
} >>"$LOG" 2>&1