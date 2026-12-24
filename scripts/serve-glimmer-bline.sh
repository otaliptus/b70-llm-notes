#!/usr/bin/env bash
# Muse Glimmer 1.5 30B (Meta's official INT4 QAT weights) on one Intel Arc Pro B70 with B-Line + patches/0065-0069.
# See docs/21-muse-glimmer-bline.md. One request at a time.
#
#   serve-glimmer-bline.sh | serve-glimmer-bline.sh stop
#
# Required env:
#   BLINE_DIR    B-Line checkout (013c4c7 + patches 0065-0069), built in BLINE_DIR/build
#   API_KEY_FILE file with the API key (the server does not start without one)
#   MODELS_DIR   holds qat-pack/ (make-glimmer-pack.py) and dblaze-p8/ (nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-DBlaze-P8)
# Optional env:
#   DRAFT_VOCAB  int32 file, all token ids ordered by frequency: reduced draft head (about 1 ms per step; unset = full head)
#   PORT (18081), CTX (131072; prompt + answer, up to 1048576), SPILL_DIR (keep finished contexts on disk), SPILL_GIB (60), IMAGE (oneAPI 2026.2 + oneDNN)
#   VISION_DIR   Vision-Q8 folder of nxtlvltech/Muse-Glimmer-1.5-30B-B-Line: image input, 1.9 GiB of video memory (needs patches 0068, 0069)
#   ENV_SH       host file that sets up oneAPI inside the image (default: the image's own setvars.sh)
set -euo pipefail
NAME=${CONTAINER_NAME:-glimmer-bline}; PORT=${PORT:-18081}; CTX=${CTX:-131072}; IMAGE=${IMAGE:-oneapi-runtime}
if [[ "${1:-}" == stop ]]; then docker stop -t 20 "$NAME" >/dev/null; echo "stopped $NAME"; exit 0; fi
: "${BLINE_DIR:?}" "${MODELS_DIR:?}" "${API_KEY_FILE:?}"; mounts=(); extra=()
[[ -n "${DRAFT_VOCAB:-}" ]] && mounts+=(-e XEN_DFLASH_VOCAB=/draft-vocab.i32 -v "$DRAFT_VOCAB:/draft-vocab.i32:ro")
mounts+=(-v "$API_KEY_FILE:/run/inference.key:ro"); extra+=(--api-key-file /run/inference.key)
[[ -n "${SPILL_DIR:-}" ]] && mkdir -p "$SPILL_DIR" && mounts+=(-v "$SPILL_DIR:/spill") && extra+=(--kv-spill-dir /spill --kv-spill-gib "${SPILL_GIB:-60}")
[[ -n "${VISION_DIR:-}" ]] && mounts+=(-v "$VISION_DIR:/vision:ro") && extra+=(--vision 1 --vision-model /vision)
env_in=/opt/intel/oneapi/setvars.sh; [[ -n "${ENV_SH:-}" ]] && env_in=/env.sh && mounts+=(-v "$ENV_SH:/env.sh:ro")
docker run -d --rm --init --name "$NAME" --device /dev/dri -p "127.0.0.1:$PORT:8000" \
  -e ONEAPI_DEVICE_SELECTOR=level_zero:0 -e HOME=/tmp -e "ENV_SH=$env_in" \
  -e XEN_MUSE_QAT_FULL=1 -e XEN_MUSE_QAT_HEAD=1 -e XEN_MUSE_QAT_ONEDNN=1 -e XEN_MUSE_QAT_DIR=/models/qat-pack/qat \
  -e XEN_UNCOMPRESSED=all -e XEN_MUSE_TREE_NOISE=1 -e XEN_DFLASH_TREE_TEMP=1.4 \
  -v "$BLINE_DIR:/src:ro" -v "$MODELS_DIR:/models:ro" "${mounts[@]}" -w /src --entrypoint bash "$IMAGE" \
  -c 'source "$ENV_SH" >/dev/null; exec ./build/bline-server "$@"' -- \
  --model /models/qat-pack --drafter 1 --drafter-model /models/dblaze-p8 --drafter-int4 1 --draft-vocab 0 --drafter-wide 15 --drafter-tree 7 --drafter-tree-wide 31 \
  --tp 1 --kv int8 --slots 1 --context "$CTX" --prefix-cache-gib 4 --copy-lookup 0 --temperature 1.0 --top-p 0.95 --top-k 64 \
  --host 0.0.0.0 --port 8000 --served-model-name muse-glimmer-1.5-30b "${extra[@]}" >/dev/null
for i in $(seq 1 120); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { echo "ready on http://127.0.0.1:$PORT/v1 after ${i}s"; exit 0; }
  docker ps -q --filter "name=^$NAME$" | grep -q . || { echo "exited early; run without --rm to see why" >&2; exit 1; }
  sleep 1
done
echo "not ready after 120 s: docker logs $NAME" >&2; exit 1
