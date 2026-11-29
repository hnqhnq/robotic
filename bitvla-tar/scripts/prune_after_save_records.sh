#!/usr/bin/env bash
# Free space on /root/autodl-tmp AFTER save_records is verified on local machine.
# Default: dry-run. Pass --apply to delete.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUNS="${ROOT}/runs"
APPLY=0
[[ "${1:-}" == "--apply" ]] && APPLY=1

# Never touch these while A1 is training
PROTECT=(
  "${ROOT}/checkpoints"
  "${ROOT}/data"
  "${RUNS}/bitvla-bf16+libero_10_no_noops+b16+lr-0.0004--image_aug--v4-tar01-s1--image_aug+tar-0.1"
  "${RUNS}/bitvla-bf16+libero_10_no_noops+b16+lr-0.0004--image_aug--v4-tar01-s1--image_aug+tar-0.1--"*_chkpt
)

TO_PRUNE=(
  "${RUNS}/bitvla-bf16+libero_10_no_noops+b16+lr-0.0004--image_aug--tar-l0.10 --image_aug+tar-0.10--1_chkpt"
  "${RUNS}/bitvla-bf16+libero_10_no_noops+b16+lr-0.0004--image_aug--v4-tar01--image_aug+tar-0.1--10000_chkpt"
  "${RUNS}/bitvla-bf16+libero_10_no_noops+b16+lr-0.0004--image_aug--tar-l0.0-s1--image_aug+tar-0.0--10000_chkpt"
)

echo "[prune] APPLY=${APPLY} (use --apply to delete)"
for p in "${TO_PRUNE[@]}"; do
  if [[ -e "${p}" ]]; then
  du -sh "${p}" 2>/dev/null || true
    if [[ "${APPLY}" -eq 1 ]]; then
      echo "[prune] rm -rf ${p}"
      rm -rf "${p}"
    else
      echo "[prune] would rm -rf ${p}"
    fi
  fi
done

if [[ "${APPLY}" -eq 0 ]]; then
  echo "[prune] dry-run only. Confirm save_records on your PC, then: bash $0 --apply"
fi
df -h /root/autodl-tmp