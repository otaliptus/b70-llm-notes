#!/usr/bin/env bash
# Serve Qwen4-35B-A3B (UD-Q4_K_M + optional --ple engram-Q8_0 + optional mmproj-F16)
# on a single 32 GB Intel Arc Pro B70 using llama.cpp SYCL (b12977+).
#
# Required env:
#   SYCL_RUNTIME   Directory with llama-server and libggml-*.so.1
#   MODELS_DIR     Directory containing the GGUF shards (and optional PLE / mmproj)
# Optional env:
#   MODEL          Primary GGUF shard (default: Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf)
#   PLE            Optional higher-precision engram shard (default: Qwen4-35B-A3B-engram-Q8_0.gguf_file if present)
#   MMPROJ         Vision projector (default: mmproj-F16.gguf); set VISION=0 to disable
#   API_KEY_FILE   Optional bearer key file
#   CTX            Context length (default: 262144; use CTX=557056 BATCH=512 UBATCH=512 VISION=0 for 544K on 32 GB)
#   KV             KV cache type (default: q8_0; or f16)
#   MTP_N          MTP draft length (default: 0, fastest on SYCL b12977)
#   DETACH         Set DETACH=1 to run in background and wait for /health
set -euo pipefail

RT=${SYCL_RUNTIME:?set SYCL_RUNTIME to the llama.cpp b12977+ SYCL bin directory}
MODELS=${MODELS_DIR:?set MODELS_DIR to the directory containing Qwen4 GGUF shards}
MODEL=${MODEL:-Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}
PLE=${PLE:-Qwen4-35B-A3B-engram-Q8_0.gguf_file}
MMPROJ=${MMPROJ:-mmproj-F16.gguf}
VISION=${VISION:-1}
IMAGE_MIN_TOKENS=${IMAGE_MIN_TOKENS:-1024}
KEY=${API_KEY_FILE:-}
CACHE=${SYCL_CACHE:-$HOME/.cache/sycl-jit}
IMAGE=${SYCL_IMAGE:-strata-sycl-dev}

BIND_HOST=${BIND_HOST:-127.0.0.1}
PORT=${PORT:-18081}
NAME=${CONTAINER_NAME:-qwen4-b70-$PORT}

CTX=${CTX:-262144}
KV=${KV:-q8_0}
BATCH=${BATCH:-2048}
UBATCH=${UBATCH:-2048}
CACHE_RAM=${CACHE_RAM:-12288}
LOAD_MODE=${LOAD_MODE:-none}
LAZY_MODE=${LAZY_MODE:-off}
MTP_N=${MTP_N:-0}
MTP_SAMPLING=${MTP_SAMPLING:-probabilistic}
SPARSE_FA=${SPARSE_FA:-1}
SYCL_GRAPH=${SYCL_GRAPH:-1}
REASONING=${REASONING:-on}
THINK_BUDGET=${THINK_BUDGET:-}
DETACH=${DETACH:-0}

mkdir -p "$CACHE"
docker rm -f "$NAME" >/dev/null 2>&1 || true

srv_args=(
  --model "/models/$MODEL"
  --alias "${ALIAS:-qwen4-35b-a3b}"
  --offline --no-webui --no-agent --no-ui-mcp-proxy
  --gpu-layers 99
  --ctx-size "$CTX" --parallel 1
  --flash-attn on --cache-type-k "$KV" --cache-type-v "$KV"
  --load-mode "$LOAD_MODE" --lazy-mode "$LAZY_MODE"
  -ot per_layer_token_embd=CPU
  --threads 16 --threads-batch 16
  --batch-size "$BATCH" --ubatch-size "$UBATCH"
  --cache-ram "$CACHE_RAM"
  --reasoning "$REASONING" --reasoning-preserve
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
  --host 0.0.0.0 --port "$PORT"
)

if [[ -n "$PLE" && -s "$MODELS/$PLE" ]]; then
  srv_args+=(--ple "/models/$PLE")
fi

if [[ "$VISION" == "1" && -s "$MODELS/$MMPROJ" ]]; then
  srv_args+=(--mmproj "/models/$MMPROJ" --image-min-tokens "$IMAGE_MIN_TOKENS")
else
  srv_args+=(--no-mmproj)
fi

if [[ "$MTP_N" != "0" ]]; then
  srv_args+=(--spec-type draft-mtp --spec-draft-n-max "$MTP_N" --spec-draft-sampling "$MTP_SAMPLING")
fi

if [[ -n "$THINK_BUDGET" ]]; then
  srv_args+=(--reasoning-budget "$THINK_BUDGET" --reasoning-budget-message "Thinking budget reached; answer now with the best current plan.")
fi

keymount=()
if [[ -n "$KEY" && -r "$KEY" ]]; then
  keymount=(-v "$KEY:/run/inference.key:ro")
  srv_args+=(--api-key-file /run/inference.key)
fi

# -w /llama avoids ggml_backend_load_all scanning stale libggml-*.so.0 files in the image workdir.
docker_flags=(--rm --init --name "$NAME" --device /dev/dri --stop-timeout 30 --oom-score-adj 1000 --no-healthcheck -w /llama)
[[ "$DETACH" == "1" ]] && docker_flags+=(-d)

if [[ "$DETACH" == "1" ]]; then
  docker run "${docker_flags[@]}" \
    -p "$BIND_HOST:$PORT:$PORT/tcp" \
    -v "$RT:/llama:ro" -v "$MODELS:/models:ro" -v "$CACHE:/root/.cache" "${keymount[@]}" \
    -e ONEAPI_DEVICE_SELECTOR=level_zero:0 \
    -e GGML_SYCL_SPARSE_FA="$SPARSE_FA" \
    -e GGML_SYCL_ENABLE_GRAPH="$SYCL_GRAPH" \
    --entrypoint bash "$IMAGE" -lc '
      source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
      export LD_LIBRARY_PATH=/llama:$LD_LIBRARY_PATH
      exec /llama/llama-server "$@"
    ' -- "${srv_args[@]}" >/dev/null

  health_host=$BIND_HOST
  [[ "$health_host" == "0.0.0.0" ]] && health_host=127.0.0.1
  echo -n "Waiting for $NAME on http://$health_host:$PORT/health "
  for _ in $(seq 1 120); do
    if curl -sf "http://$health_host:$PORT/health" >/dev/null 2>&1; then
      echo " ready."
      exit 0
    fi
    if ! docker ps -q --filter "name=^${NAME}$" | grep -q .; then
      echo " exited early!" >&2
      exit 1
    fi
    echo -n "."
    sleep 1
  done
  echo " timed out." >&2
  docker logs --tail 40 "$NAME" >&2 || true
  exit 1
fi

trap 'docker stop -t 30 "$NAME" >/dev/null 2>&1 || true' INT TERM EXIT
docker run "${docker_flags[@]}" \
  -p "$BIND_HOST:$PORT:$PORT/tcp" \
  -v "$RT:/llama:ro" -v "$MODELS:/models:ro" -v "$CACHE:/root/.cache" "${keymount[@]}" \
  -e ONEAPI_DEVICE_SELECTOR=level_zero:0 \
  -e GGML_SYCL_SPARSE_FA="$SPARSE_FA" \
  -e GGML_SYCL_ENABLE_GRAPH="$SYCL_GRAPH" \
  --entrypoint bash "$IMAGE" -lc '
    source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
    export LD_LIBRARY_PATH=/llama:$LD_LIBRARY_PATH
    exec /llama/llama-server "$@"
  ' -- "${srv_args[@]}" &
wait $! || true
