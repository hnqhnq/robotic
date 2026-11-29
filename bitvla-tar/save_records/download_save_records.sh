#!/usr/bin/env bash
# Run on your **local** machine (not on AutoDL). Pull save_records/saveN from the remote server.
#
# Examples (from repo root bitvla-tar/):
#   REMOTE=root@region-xxx.autodl.com BATCH=save1 bash save_records/download_save_records.sh
#
#   REMOTE=root@1.2.3.4 PORT=12345 BATCH=save1 DEST=~/Downloads/bitvla-save1 \
#     bash save_records/download_save_records.sh
#
#   VERIFY=1 REMOTE=root@host BATCH=save1 bash save_records/download_save_records.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

REMOTE="${REMOTE:-}"
PORT="${PORT:-22}"
BATCH="${BATCH:-save1}"
DEST="${DEST:-${SCRIPT_DIR}/${BATCH}}"
REMOTE_ROOT="${REMOTE_ROOT:-/root/robotic/bitvla-tar/save_records/${BATCH}}"
VERIFY="${VERIFY:-0}"

RSYNC_SSH="ssh -p ${PORT} -o ServerAliveInterval=30"

usage() {
  sed -n '3,12p' "$0" | sed 's/^# \{0,1\}//'
  exit 1
}

if [[ -z "${REMOTE}" ]]; then
  echo "Error: set REMOTE=user@host (your AutoDL SSH target)."
  usage
fi

mkdir -p "${DEST}"

export DEST
echo "[download] ${REMOTE}:${REMOTE_ROOT}/"
echo "[download] -> ${DEST}/"
echo "[download] port=${PORT} batch=${BATCH}"

rsync -avzP -e "${RSYNC_SSH}" "${REMOTE}:${REMOTE_ROOT}/" "${DEST}/"

if [[ "${VERIFY}" == "1" ]]; then
  python3 - <<'PY'
import json, os, sys
dest = os.environ["DEST"]
mf = os.path.join(dest, "MANIFEST.json")
if not os.path.isfile(mf):
    sys.exit("MANIFEST.json missing locally")
m = json.load(open(mf))
local = {f["path"] for f in m["files"] if os.path.isfile(os.path.join(dest, f["path"]))}
missing = [f["path"] for f in m["files"] if f["path"] not in local]
print(f"manifest files: {len(m['files'])}, present locally: {len(local)}")
if missing[:5]:
    print("missing (first 5):", missing[:5])
if len(missing) > 0:
    sys.exit(1)
print("verify OK")
PY
fi

echo "[download] done. total size:"
du -sh "${DEST}"