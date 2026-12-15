#!/usr/bin/env bash
# Replay the same tasks with 1, 4, 8, ... sessions at once, on a Linux machine
# with an NVIDIA GPU. Prefix caching is on and recorded tool pauses are real, so
# the runs show how much cache other sessions take away.
#
#   TASKS=4 SESSIONS="1 2" TRIALS=1 bash replay/run_sessions_gpu.sh   # smoke test first
#   bash replay/run_sessions_gpu.sh                                   # 48 tasks, 1 to 32 sessions, 3 trials
#
# Other settings: TRACES=tasks|tau2|bfcl (default tasks), MAX_CONTEXT, PORT, OUT.
# Needs access to meta-llama/Llama-3.1-8B-Instruct: run `hf auth login` or set
# HF_TOKEN. Safe to rerun: a run whose result file exists is skipped.
set -euo pipefail

TASKS=${TASKS:-48}
SESSIONS=${SESSIONS:-"1 4 8 16 32"}
TRIALS=${TRIALS:-3}
TRACES=${TRACES:-tasks}
MAX_CONTEXT=${MAX_CONTEXT:-32768}
PORT=${PORT:-8000}
MODEL=meta-llama/Llama-3.1-8B-Instruct
MODEL_REVISION=0e9e39f249a16976918f6564b8830bc894c89659
VLLM_VERSION=0.34.0

cd "$(dirname "$0")/.."
OUT=${OUT:-results/gpu/sessions-$TRACES-$TASKS-tasks}
mkdir -p "$OUT/logs" "$OUT/metrics"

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

case "$TRACES" in
  tasks) [ -f data/tasks.jsonl ] || uv run replay/prepare.py ;;
  tau2) [ -f data/tau2.jsonl ] || uv run replay/prepare_tau2.py ;;
  bfcl) [ -f data/bfcl.jsonl ] || uv run replay/prepare_bfcl.py ;;
  *) echo "TRACES must be tasks, tau2 or bfcl"; exit 1 ;;
esac

server=""
stop_server() {
  if [ -n "$server" ]; then
    kill "$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
    server=""
  fi
}
trap stop_server EXIT

start_server() {  # $1 = run label
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then
    echo "something is already serving on port $PORT; stop it first"; exit 1
  fi
  "$VLLM" serve "$MODEL" --revision "$MODEL_REVISION" --tokenizer-revision "$MODEL_REVISION" \
    --host 127.0.0.1 --port "$PORT" --max-model-len "$MAX_CONTEXT" \
    --enable-prefix-caching --enable-prompt-tokens-details > "$OUT/logs/$1.log" 2>&1 &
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
  for n in $SESSIONS; do
    label=s$n-$trial
    if [ -f "$OUT/$label.jsonl" ]; then echo "=== $label already done"; continue; fi
    echo "=== $label: $n sessions at once ($(date +%H:%M))"
    start_server "$label"  # fresh server, so no run inherits a cache
    # same --seed every run, so every session count replays the same tasks
    uv run replay/replay.py --label "$label" --traces "$TRACES" --model "$MODEL" \
      --url "http://127.0.0.1:$PORT" --tasks "$TASKS" --sessions "$n" --real-gaps \
      --max-context "$MAX_CONTEXT" --out "$OUT"
    curl -sf "http://127.0.0.1:$PORT/metrics" > "$OUT/metrics/$label.prom" || true
    stop_server
  done
done

echo "done. Results are in $OUT"
