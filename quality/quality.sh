#!/usr/bin/env bash
# quality.sh <original|optimized> [<n_code> <n_reasoning> <n_tools>] [model of settings.json]
# Asks unmodified llama.cpp and this repository the same questions, temperature 0. Logs in logs/<version>/.
#   original  : ORIGINAL=<unmodified llama-server>, no draft, 8 requests at a time
#   optimized : ../run.sh, one request at a time
# Installation: python3 -m venv v && v/bin/pip install inspect_ai==0.3.298 "inspect_evals[bfcl]==0.30.0"; Docker for the code test.
# MuSR shuffles its 250 questions at each run: keep 250, otherwise the two versions do not get the same ones.
set -uo pipefail
VERSION=${1:?original or optimized}; N_CODE=${2:-300}; N_REASON=${3:-250}; N_TOOLS=${4:-200}; MODEL=${5:-Qwen3.8 27B}
D=$(dirname "$(readlink -f "$0")"); J=$D/logs/$VERSION; PORT=18125; mkdir -p "$J"
log() { printf '[quality %(%H:%M:%S)T] %s\n' -1 "$*"; }
EFFORT='{"reasoning_effort":"low"}'
if [ "$VERSION" = original ]; then
    F=$(python3 -c "import json,os,re,sys; print(os.path.expanduser(re.search(r'--model (\S+)', json.load(open(sys.argv[1]))['models'][sys.argv[2]]['args']).group(1)))" "$D/../settings.json" "$MODEL")
    "${ORIGINAL:?path of the unmodified llama-server}" --host 127.0.0.1 --port "$PORT" --chat-template-kwargs "$EFFORT" --model "$F" -ngl 99 --flash-attn on \
        --device CUDA0 -c 98304 --parallel 8 --kv-unified --cache-type-k q8_0 --cache-type-v q8_0 >> "$J/server.log" 2>&1 &
else
    "$D/../run.sh" "$MODEL" "$PORT" --chat-template-kwargs "$EFFORT" >> "$J/server.log" 2>&1 &
fi
SRV=$!; trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT
for _ in $(seq 300); do
    kill -0 $SRV 2>/dev/null || { log "the server does not start"; tail -5 "$J/server.log"; exit 1; }
    curl -sf -m 2 "http://127.0.0.1:$PORT/health" > /dev/null && break; sleep 1
done
log "$VERSION: server ready"
run_test() {
    local task=$1 limit=$2 start=$SECONDS code; [ "$limit" -gt 0 ] || return 0
    LLAMACPP_BASE_URL=http://127.0.0.1:$PORT/v1 LLAMACPP_API_KEY=local "$D/v/bin/inspect" eval "inspect_evals/$task" --model "openai-api/llamacpp/$VERSION" \
        --limit "$limit" --sample-shuffle 42 --seed 42 --temperature 0 --max-tokens 8192 --max-connections 8 --max-sandboxes 8 --no-fail-on-error \
        --log-dir "$J" --display plain > "$J/$task.log" 2>&1 & local ins=$!
    # inspect retries forever if the server goes down: both are watched
    wait -n "$SRV" "$ins"; code=$?; kill -0 "$SRV" 2>/dev/null || { log "$VERSION: the server went down during $task"; tail -3 "$J/server.log"; exit 1; }
    log "$VERSION: $task, $limit questions in $((SECONDS - start)) s (code $code)"
}
run_test bigcodebench "$N_CODE"; run_test musr "$N_REASON"; run_test bfcl "$N_TOOLS"
