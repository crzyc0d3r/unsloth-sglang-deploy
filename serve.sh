#!/usr/bin/env bash
# Stage 4: serve the exported checkpoint with SGLang as an OpenAI-compatible API.
#
#   bash serve.sh                 # serves ./merged_16bit on port 30002
#   bash serve.sh path/to/model   # serve a different directory
#
# Run this from the pod's web terminal. SGLang loads the checkpoint, warms up,
# and prints "The server is fired up and ready to roll!" when it is accepting
# requests at http://<host>:30002/v1. From then on any OpenAI client works
# against it -- see client.py.
#
# Environment overrides (same names as config.py):
#   SGLANG_HOST        bind address            (default 0.0.0.0)
#   SGLANG_PORT        listen port             (default 30002)
#   SERVED_MODEL_NAME  model id shown to clients (default gpt-oss-20b-finetuned)
#   TP_SIZE            tensor parallel degree  (default 1; use 2+ for multi-GPU)
#   MEM_FRACTION       fraction of GPU memory for KV cache + weights (default 0.85)
set -euo pipefail

MODEL_PATH="${1:-${MERGED_DIR:-merged_16bit}}"
HOST="${SGLANG_HOST:-0.0.0.0}"
PORT="${SGLANG_PORT:-30002}"
SERVED_NAME="${SERVED_MODEL_NAME:-gpt-oss-20b-finetuned}"
TP="${TP_SIZE:-1}"
MEM_FRACTION="${MEM_FRACTION:-0.85}"

if [ ! -d "$MODEL_PATH" ]; then
  echo "Model directory '$MODEL_PATH' not found. Run: python export.py" >&2
  exit 1
fi

if ! python -c "import sglang" 2>/dev/null; then
  echo "SGLang is not installed. Run: pip install -r requirements-serve.txt" >&2
  exit 1
fi

echo "Serving $MODEL_PATH as '$SERVED_NAME' on http://$HOST:$PORT/v1 (tp=$TP)"
exec python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name "$SERVED_NAME" \
  --host "$HOST" \
  --port "$PORT" \
  --tp "$TP" \
  --mem-fraction-static "$MEM_FRACTION" \
  --trust-remote-code
