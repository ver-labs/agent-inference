#!/usr/bin/env bash
# Run the cold and warm benchmark on a Linux machine with an NVIDIA GPU.
#
#   TASKS=1 TRIALS=1 bash replay/run_gpu.sh    # smoke test first
#   bash replay/run_gpu.sh                     # 20 tasks, 3 trials
#
# Needs access to meta-llama/Llama-3.1-8B-Instruct: run `hf auth login` or set
# HF_TOKEN. Safe to rerun: finished tasks are skipped.
set -euo pipefail

TASKS=${TASKS:-20}
TRIALS=${TRIALS:-3}
MAX_CONTEXT=${MAX_CONTEXT:-32768}
PORT=${PORT:-8000}
MODEL=meta-llama/Llama-3.1-8B-Instruct
MODEL_REVISION=0e9e39f249a16976918f6564b8830bc894c89659
VLLM_VERSION=0.34.0

cd "$(dirname "$0")/.."
OUT=${OUT:-results/gpu/${TASKS}-tasks}
mkdir -p "$OUT/logs"

if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# VLLM can point at an existing install; otherwise install a pinned one
if [ -z "${VLLM:-}" ]; then
  command -v nvidia-smi >/dev/null || { echo "no NVIDIA GPU found"; exit 1; }
  venv=data/venv-vllm
  [ -x "$venv/bin/vllm" ] || { uv venv --python-preference only-managed --python 3.12 "$venv"; uv pip install --python "$venv/bin/python" "vllm==$VLLM_VERSION"; }
  VLLM="$venv/bin/vllm"
  echo "downloading the model (skipped if already there)"
  "$venv/bin/hf" download "$MODEL" --revision "$MODEL_REVISION" --exclude "original/*" >/dev/null
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$OUT/gpu.txt"
  "$venv/bin/python" -c 'import vllm; print("vllm", vllm.__version__)' >> "$OUT/gpu.txt"
fi

[ -f data/tasks.jsonl ] || uv run replay/prepare.py

server=""
stop_server() {
  if [ -n "$server" ]; then
    kill "$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
    server=""
  fi
}
trap stop_server EXIT

start_server() {  # $1 = run label, $2 = caching flag
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then
    echo "something is already serving on port $PORT; stop it first"; exit 1
  fi
  "$VLLM" serve "$MODEL" --revision "$MODEL_REVISION" --tokenizer-revision "$MODEL_REVISION" \
    --host 127.0.0.1 --port "$PORT" --max-model-len "$MAX_CONTEXT" \
    "$2" --enable-prompt-tokens-details > "$OUT/logs/$1.log" 2>&1 &
  server=$!
  for _ in $(seq 180); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && return
    kill -0 "$server" 2>/dev/null || break
    sleep 5
  done
  echo "server did not start; last lines of $OUT/logs/$1.log:"
  tail -30 "$OUT/logs/$1.log"
  exit 1
}

for trial in $(seq "$TRIALS"); do
  for mode in cold warm; do
    label=$mode-$trial
    flag=--enable-prefix-caching
    [ "$mode" = cold ] && flag=--no-enable-prefix-caching
    echo "=== $label ($(date +%H:%M))"
    start_server "$label" "$flag"  # fresh server, so no run inherits a cache
    uv run replay/replay.py --label "$label" --model "$MODEL" --url "http://127.0.0.1:$PORT" \
      --tasks "$TASKS" --max-context "$MAX_CONTEXT" --out "$OUT"
    stop_server
  done
done

echo "done. Results are in $OUT"
