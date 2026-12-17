#!/bin/zsh
set -euo pipefail

ACTION="${1:?usage: serve_target.sh <up|down|status|foreground> [port]}"
PORT="${2:-8888}"

TF_BIN="${TF_BIN:-$HOME/github/TensorFold-qwen38-latest/zig-out/native/bin/tensorfold-native}"
MODEL="${MODEL:-$HOME/models/Qwen3.8-Flash-Next-Uncensored-EXL3-4bpw-v3}"
DRAFTER="${DRAFTER-$HOME/models/Qwen3.8-Flash-Next-DFlash2}"
NAME="${NAME:-Qwen3.8-Flash-Next-Uncensored-EXL3-4bpw-v3}"
ALIAS="${ALIAS:-Qwen3.8-Flash-Next-Uncensored-EXL3-4bpw}"
BIND_HOST="${BIND_HOST:-0.0.0.0}"
CONTEXT="${CONTEXT:-1048576}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-12}"
KEEP_WARM="${KEEP_WARM:-86400}"
PARALLEL="${PARALLEL:-1}"
VISION="${VISION:-1}"
VISION_URLS="${VISION_URLS:-1}"
VISION_IMAGE_TOKENS="${VISION_IMAGE_TOKENS:-4096}"
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-4}"
VISION_VIDEO_TOKENS="${VISION_VIDEO_TOKENS:-16384}"
VISION_PDF="${VISION_PDF:-auto}"
WARM_PLE="${WARM_PLE:-0}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-300}"

STATE_DIR="${STATE_DIR:-$HOME/.cache/tensorfold-qwen38-exl3}"
mkdir -p "$STATE_DIR"
PIDFILE="${PIDFILE:-$STATE_DIR/server.pid}"
LOGFILE="${LOGFILE:-$STATE_DIR/server.log}"

build_args() {
  TF_LIB_DIR="$(cd "$(dirname "$TF_BIN")/.." 2>/dev/null && pwd)/lib"
  SERVE_ARGS=(
    serve "$MODEL"
    --name "$NAME"
    --host "$BIND_HOST"
    --port "$PORT"
    --parallel "$PARALLEL"
    --context "$CONTEXT"
    --max-tokens "$MAX_TOKENS"
    --no-thinking
    --temperature 0.7
    --top-p 0.95
    --top-k 20
    --loop-guard
    --prompt-cache-gib "$PROMPT_CACHE_GIB"
    --keep-warm "$KEEP_WARM"
    --dashboard
    --no-update-check
  )
  if [ -n "$ALIAS" ]; then
    SERVE_ARGS+=(--alias "$ALIAS")
  fi
  if [ -n "$DRAFTER" ] && [ -d "$DRAFTER" ]; then
    SERVE_ARGS+=(--drafter "$DRAFTER")
  fi
  if [ "$VISION" = "1" ]; then
    SERVE_ARGS+=(
      --vision
      --vision-image-tokens "$VISION_IMAGE_TOKENS"
      --vision-max-images "$VISION_MAX_IMAGES"
      --vision-video-tokens "$VISION_VIDEO_TOKENS"
    )
    if [ "$VISION_URLS" = "1" ]; then
      SERVE_ARGS+=(--vision-urls)
    fi
    if [ "$VISION_PDF" = "1" ]; then
      SERVE_ARGS+=(--vision-pdf)
    elif [ "$VISION_PDF" = "auto" ]; then
      if [ -f "$TF_LIB_DIR/libpdfium.dylib" ] || [ -f "$HOME/.local/lib/libpdfium.dylib" ]; then
        SERVE_ARGS+=(--vision-pdf)
      fi
    fi
  fi

  ENV_ARGS=(
    "TF_METAL4=${TF_METAL4:-1}"
    "TF_QWEN4_METAL4_KERNELS=${TF_QWEN4_METAL4_KERNELS:-1}"
    "TF_QWEN4_Q8_BACKBONE=${TF_QWEN4_Q8_BACKBONE:-1}"
    "TF_QWEN4_Q4_BACKBONE=${TF_QWEN4_Q4_BACKBONE:-4}"
    "TF_QWEN4_Q4_NAX=${TF_QWEN4_Q4_NAX:-3}"
    "TF_QWEN4_EXL3_UNFUSED=${TF_QWEN4_EXL3_UNFUSED:-2}"
    "TF_QWEN4_CONCURRENT=${TF_QWEN4_CONCURRENT:-1}"
    "TF_QWEN4_DFLASH_Q4=${TF_QWEN4_DFLASH_Q4:-6}"
    "TF_QWEN4_DFLASH_VOCAB=${TF_QWEN4_DFLASH_VOCAB:-98304}"
    "TF_METAL4_SPIN_US=${TF_METAL4_SPIN_US:-2000}"
    "TF_ADAPTIVE_DEPTH=${TF_ADAPTIVE_DEPTH:-1}"
    "TF_INDEXED_SUFFIX=${TF_INDEXED_SUFFIX:-1}"
    "TF_SUFFIX_VOTE=${TF_SUFFIX_VOTE:-1}"
    "TF_PLE_READAHEAD=${TF_PLE_READAHEAD:-0}"
    "TENSORFOLD_NO_UPDATE_CHECK=1"
  )
  if [ -n "${TENSORFOLD_API_KEY:-}" ]; then
    ENV_ARGS+=("TENSORFOLD_API_KEY=$TENSORFOLD_API_KEY")
  fi
}

case "$ACTION" in
  foreground)
    build_args
    exec env "${ENV_ARGS[@]}" /usr/bin/caffeinate -i -s "$TF_BIN" "${SERVE_ARGS[@]}"
    ;;
  up)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "$NAME already running (PID $(cat "$PIDFILE"))"
      exit 0
    fi
    build_args
    if [ "$WARM_PLE" = "1" ] && ls "$MODEL"/ple-fp8-*.safetensors >/dev/null 2>&1; then
      (cat "$MODEL"/ple-fp8-*.safetensors > /dev/null 2>&1 || true) &
    fi
    nohup env "${ENV_ARGS[@]}" /usr/bin/caffeinate -i -s "$TF_BIN" "${SERVE_ARGS[@]}" \
      > "$LOGFILE" 2>&1 < /dev/null &
    echo $! > "$PIDFILE"
    for i in $(seq 1 "$HEALTH_TIMEOUT"); do
      if curl -sf -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null; then
        echo "$NAME ready on ${BIND_HOST}:${PORT} in ${i}s (PID $(cat "$PIDFILE"))"
        exit 0
      fi
      if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
        echo "$NAME exited early:" >&2
        tail -n 30 "$LOGFILE" >&2
        exit 1
      fi
      sleep 1
    done
    echo "$NAME timed out waiting for health on :${PORT}" >&2
    exit 1
    ;;
  down)
    if [ -f "$PIDFILE" ]; then
      PID="$(cat "$PIDFILE")"
      if kill -0 "$PID" 2>/dev/null; then
        pkill -P "$PID" 2>/dev/null || true
        kill "$PID" 2>/dev/null || true
        for i in $(seq 1 30); do
          kill -0 "$PID" 2>/dev/null || break
          sleep 0.5
        done
        pkill -9 -P "$PID" 2>/dev/null || true
        kill -9 "$PID" 2>/dev/null || true
      fi
      rm -f "$PIDFILE"
    fi
    echo "$NAME stopped"
    ;;
  status)
    curl -sf -m 2 "http://127.0.0.1:${PORT}/health" && echo ""
    if [ -n "${TENSORFOLD_API_KEY:-}" ]; then
      curl -sf -m 2 -H "Authorization: Bearer ${TENSORFOLD_API_KEY}" "http://127.0.0.1:${PORT}/v1/models" && echo ""
    else
      curl -sf -m 2 "http://127.0.0.1:${PORT}/v1/models" && echo ""
    fi
    ;;
  *)
    echo "Unknown action: $ACTION" >&2
    exit 1
    ;;
esac
