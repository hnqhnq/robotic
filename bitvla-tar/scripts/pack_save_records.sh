#!/usr/bin/env bash
# Copy paper / retention artifacts into bitvla-tar/save_records/ (on overlay, for remote download).
# Does NOT delete sources. Idempotent: re-run updates copies.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SAVE_BATCH="${SAVE_BATCH:-save1}"
OUT="${ROOT}/save_records/${SAVE_BATCH}"
RUNS="${ROOT}/runs"
WANDb_DIR="${ROOT}/openvla-oft/ft_script/wandb"

CKPT_A3="${RUNS}/bitvla-bf16+libero_10_no_noops+b16+lr-0.0004--image_aug--tar-l0.0-s1--image_aug+tar-0.0--10000_chkpt"
CKPT_V4="${RUNS}/bitvla-bf16+libero_10_no_noops+b16+lr-0.0004--image_aug--v4-tar01--image_aug+tar-0.1--10000_chkpt"

mkdir -p "${OUT}"/{report_data,eval_logs,checkpoints_for_eval,wandb_offline,logs}

echo "[pack] report/data -> save_records/report_data"
rsync -a --delete "${ROOT}/report/data/" "${OUT}/report_data/"

echo "[pack] eval: a3-s1-h8 + e3 + baseline-long + v4-tar01 summaries"
for label in a3-s1-h8 e3-base-h8 e3-tar-h8 baseline-long v4-tar01; do
  if [[ -d "${RUNS}/eval_logs/${label}" ]]; then
    rsync -a "${RUNS}/eval_logs/${label}/" "${OUT}/eval_logs/${label}/"
  fi
done
for f in "${RUNS}"/eval_logs/eval_a3-s1-h8_*.log; do
  [[ -f "$f" ]] && cp -a "$f" "${OUT}/eval_logs/" || true
done

copy_eval_ckpt() {
  local name="$1" src="$2"
  local dst="${OUT}/checkpoints_for_eval/${name}"
  if [[ ! -d "${src}" ]]; then
    echo "[pack] skip missing ${src}"
    return
  fi
  mkdir -p "${dst}"
  echo "[pack] eval-min ckpt: ${name}"
  rsync -a "${src}/lora_adapter/" "${dst}/lora_adapter/"
  for stem in action_head proprio_projector; do
    local pt="${src}/${stem}--10000_checkpoint.pt"
    [[ -f "${pt}" ]] && cp -a "${pt}" "${dst}/"
  done
  for f in dataset_statistics.json preprocessor_config.json processor_config.json \
    special_tokens_map.json tokenizer.json tokenizer_config.json; do
    [[ -f "${src}/${f}" ]] && cp -a "${src}/${f}" "${dst}/" || true
  done
}

copy_eval_ckpt "tar-l0.0-s1" "${CKPT_A3}"
# 10 月 v4 与 A3 各 ~6G 评测包，系统盘常不够两份；默认只打 A3。需要时：PACK_V4=1 bash ...
if [[ "${PACK_V4:-0}" == "1" ]]; then
  copy_eval_ckpt "v4-tar01-10k" "${CKPT_V4}"
else
  echo "[pack] skip v4-tar01 ckpt (set PACK_V4=1 to include; needs ~6G more)"
fi

for run in offline-run-20261125_175316-8e4cabu2 offline-run-20260930_111042-eosmdd6i; do
  if [[ -d "${WANDb_DIR}/${run}" ]]; then
    rsync -a "${WANDb_DIR}/${run}/" "${OUT}/wandb_offline/${run}/"
  fi
done

for log in stage_a3_driver.out eval_a3_driver.out stage_a1_driver.out train_v4-tar01-s1_lambda0.1.log; do
  [[ -f "${ROOT}/logs/${log}" ]] && cp -a "${ROOT}/logs/${log}" "${OUT}/logs/" || true
done

# Manifest: paths + sizes (no checksum — faster; add sha256 locally if needed)
export OUT
python3 - <<'PY'
import json
import os
from pathlib import Path
root = Path(os.environ["OUT"])
rows = []
for p in sorted(root.rglob("*")):
    if p.is_file():
        rows.append({"path": str(p.relative_to(root)), "bytes": p.stat().st_size})
manifest = {
    "packed_at": __import__("datetime").datetime.now().astimezone().isoformat(),
    "root": str(root),
    "files": rows,
    "total_bytes": sum(r["bytes"] for r in rows),
}
(root / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"manifest: {len(rows)} files, {manifest['total_bytes']/1e9:.2f} GB")
PY

du -sh "${OUT}"
echo "[pack] batch=${SAVE_BATCH} -> ${OUT}"
echo "[pack] local download: save_records/download_save_records.sh (on your PC; see save_records/README.md)"