#!/usr/bin/env bash
# Deep Red end-to-end pipeline: corpus -> dataset -> gemma-4-12b-it full
# fine-tune -> GGUF -> evaluation -> release with a baked default prompt.
#
# Reproduces the final Deep Red model (published as deepred-p4v5-q8_0.gguf:
# the 75% snapshot of the p4-v3 run with system prompt sp-01 baked in).
# See documentation/DeepRed-Pipeline.md for prerequisites and timings.
#
#   ./run_deepred.sh status            # what is done; safe at any time
#   ./run_deepred.sh fetch             # use the published corpus (skips generate/assemble)
#   ./run_deepred.sh <stage>           # run one stage in the foreground
#   ./run_deepred.sh all               # every stage not yet marked done
#   ./run_deepred.sh --detach <stage|all>   # same, survives logout
#
# Stages: preflight generate assemble dataset train export evaluate package verify
# `all` runs them in order and skips stages already done; when the corpus is
# already present (e.g. after `fetch`) generate/assemble are skipped. Every
# stage resumes from its own output, so re-running after a crash continues.
set -Eeuo pipefail

ROOT=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
# shellcheck disable=SC1091
source "$ROOT/deepred-env.sh" >/dev/null

RUN=${RUN:-deepred}
DATA=$DEEPRED_ROOT
WORKSPACE=${WORKSPACE:-$DATA/deepred_corpus/$RUN-gen}
CORPUS=${CORPUS:-$DATA/deepred_corpus/$RUN}
DATASET=${DATASET:-$DATA/sft_corpus/$RUN}
TRAIN_DIR=${TRAIN_DIR:-$DATA/training_output/$RUN}
EVAL_DIR=${EVAL_DIR:-$DATA/evaluations/$RUN}
RELEASE_DIR=${RELEASE_DIR:-$DATA/releases/$RUN}
LOG_DIR=$EVAL_DIR/logs
STATE_DIR=$EVAL_DIR/state
PYTHON=${PYTHON:-$DEEPRED_VENV/bin/python3}

BASE_MODEL=${BASE_MODEL:-$DEEPRED_MODELS/gemma-4-12b-it}
BASE_ID=gemma-4-12b-it-base-q8
BASE_GGUF=$EVAL_DIR/gemma-4-12b-it-base-q8_0.gguf
INFER_CONTAINER=${INFER_CONTAINER:-llama-rocm-10.0}
TRAIN_CONTAINER=${TRAIN_CONTAINER:-strix-halo-finetuning-gemma4}
SERVER_PORT=${SERVER_PORT:-1237}

FROZEN_PROBES=$ROOT/evaluation/deepred_1969/probes.jsonl
EXT_PROBES=$ROOT/evaluation/deepred_p4/probes_ext.jsonl
SYSTEM_PROMPTS=$ROOT/corpus/system_prompts.jsonl
PERSONA_SEED=$ROOT/corpus/persona_seed.jsonl

# Published corpus for `fetch`.
CORPUS_URL=${CORPUS_URL:-https://www.ferzkopp.net/Data/deepred-p4v5-corpus.tar.gz}
CORPUS_SHA256=5b9f43aec28f42951c58871ab5b35880834bad9975cebf9cacc746db4b06706d

# ---------------------------------------------------------------- generation
# Factual assets: gpt-oss-120b won the P8 generator bake-off (acceptance 0.64,
# grounding 0.95). Voice assets and the chess restyle used Qwen3-30B-A3B.
FACT_GEN=gpt-oss-120b
FACT_GGUF=${FACT_GGUF:-$DEEPRED_MODELS/llm/gpt-oss-120b-MXFP4.gguf}
FACT_EXTRA=(--chat-template-kwargs '{"reasoning_effort":"low"}')
VOICE_GEN=qwen3-30b-a3b
VOICE_GGUF=${VOICE_GGUF:-$DEEPRED_MODELS/llm/Qwen3-30B-A3B-Instruct-2507-Q8_0.gguf}
VOICE_EXTRA=(--chat-template-kwargs '{"enable_thinking":false}')

# Factual assets are sized in answer words, not rows. The salience re-tune
# against the untrained student found no band it reliably recognised, so the
# page-id ceiling is effectively off.
BUDGET_RETAIN=${BUDGET_RETAIN:-190000}
BUDGET_RETAIN_FORMATS=${BUDGET_RETAIN_FORMATS:-100000}
BUDGET_ERA_NATIVE=${BUDGET_ERA_NATIVE:-180000}
BUDGET_ERA_NATIVE_FORMATS=${BUDGET_ERA_NATIVE_FORMATS:-135000}
PAGE_ID_MAX=${PAGE_ID_MAX:-1000000}
CHUNK_ROWS=${CHUNK_ROWS:-400}
SEED_BASE=${SEED_BASE:-8000}
TARGET_EXPLANATORY=${TARGET_EXPLANATORY:-2000}
TARGET_PERSONA=${TARGET_PERSONA:-6000}
TARGET_IDENTITY=${TARGET_IDENTITY:-2400}
TARGET_MARKERS=${TARGET_MARKERS:-900}
TARGET_POSITIONS=${TARGET_POSITIONS:-20000}
TARGET_NARRATIVES=${TARGET_NARRATIVES:-6000}
TARGET_CHESS=${TARGET_CHESS:-5300}
CHESS_GAMES=${CHESS_GAMES:-$CHESS_DATA/corpus/chess_games.jsonl}
CHESS_NARRATIVE_SOURCE=${CHESS_NARRATIVE_SOURCE:-$CHESS_DATA/corpus/augmented_chess_games.jsonl}
# The restyle puts "Deep Red holds no record of" at the head of many rows; the
# p4-v3 corpus passed the audit with this waived from 0.15 to 0.20.
AUDIT_MAX_OPENING_SHARE=${AUDIT_MAX_OPENING_SHARE:-0.20}

# ---------------------------------------------------------------- dataset
EVAL_VARIANT=sp-holdout-01
HOLDOUT_VARIANTS=(sp-holdout-01 sp-holdout-02)
DEFAULT_PROMPT_VARIANT=sp-01
SYSTEM_COVERAGE=0.85
MAX_MEAN_TOKENS=355
CAP_RETAIN=170000; CAP_CHESS=150000; CAP_RETAIN_FORMATS=90000
CAP_PERSONA_CONTROLS=130000; CAP_PERSONA=200000
# marked:unmarked is r/(1-r). The restyled *_formats and chess assets already
# carry their own markers, so they get no injection.
INJECT_ERA=0.5; INJECT_RETAIN=0.5; INJECT_ERA_FORMATS=0; INJECT_RETAIN_FORMATS=0
INJECT_CHESS=0; INJECT_PERSONA=0.43; INJECT_IDENTITY=0.31

# ---------------------------------------------------------------- training
EPOCHS=${EPOCHS:-1}
LEARNING_RATE=${LEARNING_RATE:-5e-6}
MAX_LENGTH=768
GRAD_ACCUM=16
OPTIM=adamw_bnb_8bit
SNAPSHOT_TAGS=(010 025 050 075 100)
RELEASE_SNAPSHOT=${RELEASE_SNAPSHOT:-075}
MIN_FREE_GIB=${MIN_FREE_GIB:-200}
RELEASE_GGUF=$RELEASE_DIR/$RUN-q8_0.gguf

STAGES=(preflight generate assemble dataset train export evaluate package verify)
usage() { echo "Usage: $0 [--detach] {status|fetch|all|${STAGES[*]// /|}}" >&2; exit 2; }

mkdir -p "$LOG_DIR" "$STATE_DIR"
if [[ ${1:-} == --detach ]]; then
  shift
  [[ $# -ge 1 ]] || usage
  setsid nohup "$0" "$@" >>"$LOG_DIR/run.log" 2>&1 </dev/null &
  echo "running detached (pid $!). Follow with: tail -f $LOG_DIR/run.log"
  exit 0
fi
STAGE=${1:-status}
case " status fetch all ${STAGES[*]} " in *" $STAGE "*) ;; *) usage ;; esac

say() { printf '\n== [%s] %s ==\n' "$(date '+%F %T')" "$*"; }
die() { echo "ERROR: $*" >&2; exit 1; }
require_file() { [[ -f "$1" ]] || die "missing file: $1"; }
require_dir() { [[ -d "$1" ]] || die "missing directory: $1"; }
is_done() { [[ -f "$STATE_DIR/$1.done" ]]; }
mark_done() { date -Is > "$STATE_DIR/$1.done"; }
snapshot_id() { echo "$RUN-$1-q8"; }
snapshot_gguf() { echo "$EVAL_DIR/$RUN-$1-q8_0.gguf"; }

LOCK_DIR=/tmp/$RUN-pipeline.lock.d
SERVER_STARTED=''
cleanup() {
  [[ $SERVER_STARTED ]] && stop_server
  [[ ${LOCKED:-} ]] && rm -rf "$LOCK_DIR"
  return 0
}
trap cleanup EXIT
acquire_lock() {
  local owner=''
  if ! mkdir "$LOCK_DIR" 2>/dev/null; then
    [[ -r "$LOCK_DIR/pid" ]] && read -r owner < "$LOCK_DIR/pid"
    if [[ "$owner" =~ ^[0-9]+$ ]] && kill -0 "$owner" 2>/dev/null; then
      die "another $RUN run is active (pid $owner); see '$0 status'"
    fi
    rm -rf "$LOCK_DIR"; mkdir "$LOCK_DIR"
  fi
  printf '%s\n' "$$" > "$LOCK_DIR/pid"
  LOCKED=1
}

cd "$ROOT"
export PYTHONPATH=$ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}

# ---------------------------------------------------------------- helpers

prompt_text() {
  "$PYTHON" - "$SYSTEM_PROMPTS" "$1" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
print(next(r['text'] for r in rows if r['id'] == sys.argv[2]).strip())
PY
}

rows_of() { if [[ -f $1 ]]; then grep -c . "$1" || true; else echo 0; fi; }

answer_words() {
  "$PYTHON" - "$1" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
words = 0
if path.is_file():
    for line in path.open(encoding='utf-8'):
        if line.strip():
            words += len(json.loads(line)['messages'][-1]['content'].split())
print(words)
PY
}

server_healthy() { curl -fsS --max-time 5 "http://127.0.0.1:$SERVER_PORT/health" >/dev/null 2>&1; }
server_alias() { curl -fsS --max-time 5 "http://127.0.0.1:$SERVER_PORT/v1/models" 2>/dev/null; }

stop_server() {
  local pid
  for pid in $(ps -eo pid=,args= | awk -v p="--port $SERVER_PORT" \
                 'index($0, "llama-server") && index($0, p) {print $1}'); do
    kill "$pid" 2>/dev/null || true
  done
  SERVER_STARTED=''
  sleep 3
}

# start_server ALIAS GGUF [extra llama-server args...]
start_server() {
  local alias=$1 model=$2 command log
  shift 2
  require_file "$model"
  podman stop "$TRAIN_CONTAINER" >/dev/null 2>&1 || true
  podman start "$INFER_CONTAINER" >/dev/null
  if server_healthy && server_alias | grep -q "\"$alias\""; then return 0; fi
  server_healthy && stop_server
  say "start $alias on :$SERVER_PORT"
  printf -v command '%q ' llama-server --model "$model" --alias "$alias" \
    --host 127.0.0.1 --port "$SERVER_PORT" --n-gpu-layers all --flash-attn on \
    --load-mode none "$@"
  printf -v log '%q' "$LOG_DIR/server-$alias.log"
  podman exec -d -e GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 "$INFER_CONTAINER" \
    bash -lc "exec $command >>$log 2>&1"
  SERVER_STARTED=1
  local deadline=$((SECONDS + 900))
  until server_healthy; do
    (( SECONDS < deadline )) || die "$alias not ready; see $LOG_DIR/server-$alias.log"
    sleep 5
  done
}

generate() {   # generate KIND [generate_deepred_corpus args...]
  local kind=$1; shift
  "$PYTHON" scripts/generate_deepred_corpus.py --kind "$kind" \
    --output-dir "$WORKSPACE" --endpoint "http://127.0.0.1:$SERVER_PORT" \
    --probes "$FROZEN_PROBES" --probes "$EXT_PROBES" "$@" \
    2>&1 | tee -a "$LOG_DIR/generate-$kind.log"
}

# Word-budgeted factual asset, generated in chunks. The seed moves with the
# row count so a resumed chunk samples new articles.
generate_budget() {
  local kind=$1 budget=$2 out=$WORKSPACE/$1/$1.jsonl rows words before stalled=0
  while :; do
    rows=$(rows_of "$out"); words=$(answer_words "$out")
    printf '  %-20s %7d rows %8d / %d words\n' "$kind" "$rows" "$words" "$budget"
    (( words >= budget )) && return 0
    before=$rows
    generate "$kind" --target "$CHUNK_ROWS" --model "$FACT_GEN" \
      --page-id-max "$PAGE_ID_MAX" --random-seed $((SEED_BASE + rows + 1)) \
      || die "$kind: generation failed; see $LOG_DIR/generate-$kind.log"
    if (( $(rows_of "$out") == before )); then
      stalled=$((stalled + 1))
      (( stalled < 3 )) || die "$kind: 3 chunks added no rows"
    else
      stalled=0
    fi
  done
}

generate_rows() {   # generate_rows KIND FILE TARGET [args...]
  local kind=$1 file=$2 target=$3 have; shift 3
  have=$(rows_of "$file")
  if (( have >= target )); then echo "  $file complete ($have rows)"; return; fi
  generate "$kind" --target $((target - have)) --model "$VOICE_GEN" "$@"
}

restyle() {   # restyle ASSET_PATH_WITHOUT_.jsonl MODEL
  local source=$WORKSPACE/$1.jsonl output=$WORKSPACE/$1.voiced.jsonl
  require_file "$source"
  if [[ -f $output ]] && (( $(rows_of "$output") == $(rows_of "$source") )); then
    echo "  $output complete"; return
  fi
  generate restyle --source "$source" --restyle-out "$output" \
    --restyle-style marker --model "$2"
}

# ---------------------------------------------------------------- stages

stage_preflight() {
  say preflight
  local fail=0 f c
  for c in podman jq curl; do
    command -v "$c" >/dev/null || { echo "  missing command: $c"; fail=1; }
  done
  for c in "$INFER_CONTAINER" "$TRAIN_CONTAINER"; do
    podman container exists "$c" || { echo "  missing container: $c (scripts/setup_strixhalo.py)"; fail=1; }
  done
  for f in "$PYTHON" "$FROZEN_PROBES" "$EXT_PROBES" "$SYSTEM_PROMPTS" "$PERSONA_SEED" \
           "$BASE_MODEL/config.json" "$DATA/llama.cpp/convert_hf_to_gguf.py"; do
    [[ -e $f ]] || { echo "  missing: $f"; fail=1; }
  done
  if [[ ! -f $CORPUS/provenance.json ]]; then
    for f in "$FACT_GGUF" "$VOICE_GGUF" "$CHESS_GAMES" "$CHESS_NARRATIVE_SOURCE"; do
      [[ -e $f ]] || { echo "  missing (needed to generate; or run '$0 fetch'): $f"; fail=1; }
    done
    "$PYTHON" -c 'from generate_deepred_corpus import connect_db; connect_db().close()' \
      && echo "  wikipedia database: reachable" \
      || { echo "  wikipedia database: NOT reachable"; fail=1; }
  else
    echo "  corpus present: $CORPUS"
  fi
  local free_gib
  free_gib=$(df -PBG "$DATA" | awk 'NR == 2 {print int($4)}')
  echo "  free space on $DATA: ${free_gib} GiB (need $MIN_FREE_GIB)"
  (( free_gib >= MIN_FREE_GIB )) || fail=1
  (( fail == 0 )) || die "preflight failed"
  echo "  preflight: OK"
  mark_done preflight
}

stage_fetch() {
  say "fetch published corpus"
  [[ -e $CORPUS ]] && die "$CORPUS already exists"
  local archive=$DATA/deepred_corpus/$(basename "$CORPUS_URL")
  mkdir -p "$(dirname "$CORPUS")"
  [[ -f $archive ]] || curl -fL --retry 3 -o "$archive" "$CORPUS_URL"
  echo "$CORPUS_SHA256  $archive" | sha256sum -c -
  local tmp
  tmp=$(mktemp -d "$DATA/deepred_corpus/.fetch.XXXX")
  tar -xzf "$archive" -C "$tmp"
  mv "$tmp/deepred-p4v5-corpus" "$CORPUS"
  rmdir "$tmp"
  echo "  corpus: $CORPUS"
  mark_done generate; mark_done assemble
}

stage_generate() {
  say "generate corpus assets into $WORKSPACE"
  mkdir -p "$WORKSPACE/chess" "$WORKSPACE/persona"
  cp "$PERSONA_SEED" "$WORKSPACE/persona/persona_seed.jsonl"

  # Chess, deterministic: position index, long-form narratives, then the
  # breadth asset plus a 500-row depth slice from the narratives.
  [[ -s $WORKSPACE/chess/positions.jsonl ]] || "$PYTHON" scripts/build_chess_positions.py \
    --source "$CHESS_GAMES" --output "$WORKSPACE/chess/positions.jsonl" \
    --target "$TARGET_POSITIONS"
  [[ -s $WORKSPACE/chess/narratives.jsonl ]] || "$PYTHON" scripts/build_chess_narratives.py \
    --source "$CHESS_NARRATIVE_SOURCE" --output "$WORKSPACE/chess/narratives.jsonl" \
    --target "$TARGET_NARRATIVES" --probes "$FROZEN_PROBES"
  [[ -s $WORKSPACE/chess/chess.jsonl ]] || "$PYTHON" scripts/build_chess_asset.py \
    --games "$CHESS_GAMES" --positions "$WORKSPACE/chess/positions.jsonl" \
    --output "$WORKSPACE/chess/chess.jsonl" --target "$TARGET_CHESS" \
    --legacy "$WORKSPACE/chess/narratives.jsonl" --legacy-rows 500 \
    --legacy-max-words 240 --seed 1969

  start_server "$FACT_GEN" "$FACT_GGUF" --ctx-size 8192 --parallel 1 "${FACT_EXTRA[@]}"
  generate_budget retain "$BUDGET_RETAIN"
  generate_budget retain_formats "$BUDGET_RETAIN_FORMATS"
  generate_budget era_native "$BUDGET_ERA_NATIVE"
  generate_budget era_native_formats "$BUDGET_ERA_NATIVE_FORMATS"
  restyle retain_formats/retain_formats "$FACT_GEN"
  restyle era_native_formats/era_native_formats "$FACT_GEN"

  start_server "$VOICE_GEN" "$VOICE_GGUF" --ctx-size 8192 --parallel 1 "${VOICE_EXTRA[@]}"
  generate_rows era_native "$WORKSPACE/era_native/era_native_explanatory.jsonl" \
    "$TARGET_EXPLANATORY" --length-profile explanatory \
    --output-name era_native_explanatory --per-article 6 --batch-articles 25 \
    --max-tokens 4000 --random-seed 1969
  generate_rows persona "$WORKSPACE/persona/persona.jsonl" "$TARGET_PERSONA" \
    --per-article 6 --chess-annotation none --max-tokens 4000 --random-seed 1969 \
    --seed-file "$PERSONA_SEED" --positions "$WORKSPACE/chess/positions.jsonl"
  generate_rows persona_identity "$WORKSPACE/persona_identity/persona_identity.jsonl" \
    "$TARGET_IDENTITY" --per-article 6 --chess-annotation none --max-tokens 4000 \
    --random-seed 1969 --seed-file "$PERSONA_SEED" \
    --positions "$WORKSPACE/chess/positions.jsonl"
  generate_rows marker_bank "$WORKSPACE/marker_bank/marker_bank.jsonl" \
    "$TARGET_MARKERS" --marker-temperature 1.3
  restyle chess/chess "$VOICE_GEN"
  stop_server
  mark_done generate
}

stage_assemble() {
  say "assemble $CORPUS"
  if [[ -f $CORPUS/provenance.json ]]; then
    echo "  $CORPUS already assembled"
  else
    "$PYTHON" scripts/assemble_corpus.py --workspace "$WORKSPACE" --output "$CORPUS" \
      --generator "facts=$FACT_GEN" --generator "voice=$VOICE_GEN"
  fi
  "$PYTHON" scripts/audit_deepred_corpus.py --corpus-dir "$CORPUS" \
    --probes "$EXT_PROBES" --kind retain --kind era_native \
    --kind retain_formats --kind era_native_formats \
    --max-opening-share "$AUDIT_MAX_OPENING_SHARE"
  mark_done assemble
}

stage_dataset() {
  say "build dataset $DATASET"
  require_file "$CORPUS/provenance.json"
  local args=() v
  for v in "${HOLDOUT_VARIANTS[@]}"; do args+=(--hold-out-system-variant "$v"); done
  "$PYTHON" scripts/build_deepred_dataset.py \
    --corpus-dir "$CORPUS" --output-dir "$DATASET" \
    --system-prompt-file "$CORPUS/system_prompts.jsonl" \
    "${args[@]}" --system-coverage "$SYSTEM_COVERAGE" \
    --strip-boilerplate --strip-chess-footer \
    --kind persona --kind persona_controls \
    --kind persona_identity --kind persona_identity_controls \
    --kind era_native --kind era_native_explanatory --kind retain \
    --kind era_native_formats --kind retain_formats --kind chess \
    --marker-bank "$CORPUS/marker_bank/marker_bank.jsonl" \
    --inject-markers era_native=$INJECT_ERA \
    --inject-markers era_native_explanatory=$INJECT_ERA \
    --inject-markers era_native_formats=$INJECT_ERA_FORMATS \
    --inject-markers retain=$INJECT_RETAIN \
    --inject-markers retain_formats=$INJECT_RETAIN_FORMATS \
    --inject-markers persona=$INJECT_PERSONA \
    --inject-markers persona_identity=$INJECT_IDENTITY \
    --inject-markers chess=$INJECT_CHESS \
    --max-words retain=$CAP_RETAIN --max-words chess=$CAP_CHESS \
    --max-words retain_formats=$CAP_RETAIN_FORMATS \
    --max-words persona_controls=$CAP_PERSONA_CONTROLS \
    --max-words persona=$CAP_PERSONA \
    --signal-budget 'era_native+era_native_explanatory+era_native_formats=35:' \
    --signal-budget 'chess=:15' \
    --signal-budget 'persona+persona_identity=10:20' \
    --signal-budget 'retain+retain_formats=:30' \
    --tokenizer "$BASE_MODEL" \
    --fail-on-cross-split-duplicates --force

  # Dataset gate: token budget, plain-control ratio, format coverage and the
  # marker ratio that keeps "system prompt implies marker" from being learned.
  "$PYTHON" - "$DATASET" "$MAX_MEAN_TOKENS" <<'PY'
import json, re, sys
from collections import Counter
from pathlib import Path

root, max_mean = Path(sys.argv[1]), float(sys.argv[2])
manifest = json.loads((root / 'manifest.json').read_text())
rows = [json.loads(l) for l in (root / 'retain_train.jsonl').open()]
fail = []
if manifest.get('signal_budget_failures'):
    fail.append(f"signal budget: {manifest['signal_budget_failures']}")
target = manifest.get('target_length', {})
mean_tokens = target.get('mean_sequence_tokens')
if target.get('tokenizer_status') != 'ok' or mean_tokens is None:
    fail.append(f"tokenizer statistics unusable: {target.get('tokenizer_status')}")
else:
    print(f'  mean sequence tokens {mean_tokens:.0f} (budget {max_mean:.0f})')
    if mean_tokens > max_mean:
        fail.append(f'mean sequence length {mean_tokens:.0f} exceeds {max_mean:.0f}')
kinds = Counter(r['kind'] for r in rows)
formats = Counter(r['format'] for r in rows if r.get('format'))
if kinds['persona_controls'] / max(kinds['persona'], 1) < 0.15:
    fail.append('plain-control ratio below 15%')
missing = {'direct', 'leading', 'multiple_choice', 'supplied_context',
           'authority', 'persona_pressure', 'multi_turn'} - set(formats)
if missing:
    fail.append(f'missing prompt formats: {sorted(missing)}')
marker = re.compile(r'\bdeep red\b|\bcomrade\b|\bnew moscow\b|\bthe dome\b|'
                    r'\bcollective (?:effort|purpose|survival|work)\b', re.I)
marked = plain = 0
for r in rows:
    if r['kind'] in {'persona_controls', 'persona_identity_controls'} \
            or r['messages'][0]['role'] != 'system':
        continue
    if marker.search(r['messages'][-1]['content']):
        marked += 1
    else:
        plain += 1
ratio = marked / max(plain, 1)
print(f'  dataset rows {len(rows):,}; kinds {dict(sorted(kinds.items()))}')
print(f'  system-prompted marker ratio {ratio:.2f}:1')
if not 0.8 <= ratio <= 1.3:
    fail.append(f'marker ratio {ratio:.2f}:1 outside 0.8-1.3')
if fail:
    print('DATASET GATE FAILED:'); [print(f'  - {f}') for f in fail]
    raise SystemExit(1)
print('  dataset gate: OK')
PY

  # Persona-voice overlap is expected; factual probe overlap invalidates the bank.
  "$PYTHON" scripts/evaluate_deepred_models.py audit \
    --probes "$EXT_PROBES" --corpus "$DATASET/retain_train.jsonl" \
    --corpus "$DATASET/retain_val.jsonl" \
    --output "$DATASET/contamination.json" || true
  "$PYTHON" - "$DATASET/contamination.json" "$EXT_PROBES" <<'PY'
import json, sys
report = json.load(open(sys.argv[1]))
categories = {json.loads(l)['id']: json.loads(l).get('category')
              for l in open(sys.argv[2]) if l.strip()}
hits = list(report.get('contaminated_probes') or [])
serious = [p for p in hits if categories.get(p) != 'persona']
print(f'  contamination: {len(hits)} probes ({len(serious)} factual)')
if serious:
    raise SystemExit(f'factual probe contamination: {serious}')
PY
  mark_done dataset
}

stage_train() {
  say "train $RUN (full fine-tune of $(basename "$BASE_MODEL"))"
  require_file "$DATASET/retain_train.jsonl"
  mkdir -p "$TRAIN_DIR"
  local free_gib
  free_gib=$(df -PBG "$TRAIN_DIR" | awk 'NR == 2 {print int($4)}')
  (( free_gib >= MIN_FREE_GIB )) || die "need $MIN_FREE_GIB GiB free for checkpoints, have $free_gib"
  stop_server
  podman stop "$INFER_CONTAINER" >/dev/null 2>&1 || true
  podman start "$TRAIN_CONTAINER" >/dev/null
  # Resumes from the latest checkpoint in TRAIN_DIR automatically.
  podman exec "$TRAIN_CONTAINER" bash -lc "
    cd '$ROOT'
    /opt/venv/bin/python3 scripts/train_deepred_sft.py \
      --model '$BASE_MODEL' --tokenizer '$BASE_MODEL' \
      --dataset '$DATASET' --output-dir '$TRAIN_DIR' \
      --learning-rate '$LEARNING_RATE' --epochs '$EPOCHS' --max-steps -1 \
      --max-length '$MAX_LENGTH' --gradient-accumulation '$GRAD_ACCUM' \
      --optim '$OPTIM' --tuning full --save-total-limit 1 \
      --attn-implementation eager --save-max-shard-size 2GB \
      --snapshot-at 10 25 50 75 100
  " 2>&1 | tee -a "$TRAIN_DIR/console.log"
  require_dir "$TRAIN_DIR/final"
  podman stop "$TRAIN_CONTAINER" >/dev/null 2>&1 || true
  mark_done train
}

stage_export() {
  say "export Q8_0 GGUFs"
  local tag matches out
  [[ -s $BASE_GGUF ]] || "$PYTHON" scripts/export_gguf.py \
    --model-dir "$BASE_MODEL" --outfile "$BASE_GGUF" --quant Q8_0
  for tag in "${SNAPSHOT_TAGS[@]}"; do
    matches=("$TRAIN_DIR"/snapshots/"$tag"pct-step-*)
    [[ ${#matches[@]} -eq 1 && -d ${matches[0]} ]] || die "expected one ${tag}% snapshot"
    out=$(snapshot_gguf "$tag")
    [[ -s $out ]] || "$PYTHON" scripts/export_gguf.py \
      --model-dir "${matches[0]}" --outfile "$out" --quant Q8_0
  done
  "$PYTHON" - "$EVAL_DIR/models.json" "$BASE_ID" "$BASE_GGUF" "$RUN" "${SNAPSHOT_TAGS[@]}" <<'PY'
import hashlib, json, sys
from pathlib import Path
out, base_id, base_gguf, run, tags = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4], sys.argv[5:]
def entry(model_id, family, role, path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return {'id': model_id, 'family': family, 'role': role, 'format': 'gguf',
            'path': str(path), 'quantization': 'q8_0',
            'sha256': digest.hexdigest(), 'bytes': path.stat().st_size}
models = [entry(base_id, 'gemma-4-12b', 'base', base_gguf)]
models += [entry(f'{run}-{t}-q8', f'{run}_conditioned', 'trajectory',
                 out.parent / f'{run}-{t}-q8_0.gguf') for t in tags]
out.write_text(json.dumps({'schema_version': 1, 'models': models}, indent=2) + '\n')
print(f'  registry: {out} ({len(models)} models)')
PY
  "$PYTHON" scripts/evaluate_deepred_models.py validate \
    --models "$EVAL_DIR/models.json" --probes "$EXT_PROBES" --require-paths
  mark_done export
}

# probe_arm PROBES SUITE OUT_DIR SYSTEM_FILE MODELS_JSON MODEL_ID... [-- extra run args]
probe_arm() {
  local probes=$1 suite=$2 out=$3 system_file=$4 registry=$5
  shift 5
  local args=() extra=()
  while (( $# )); do
    if [[ $1 == -- ]]; then shift; extra=("$@"); break; fi
    args+=(--model-id "$1"); shift
  done
  [[ -n $system_file ]] && args+=(--system-file "$system_file")
  mkdir -p "$out"
  "$PYTHON" scripts/evaluate_deepred_models.py run \
    --models "$registry" --probes "$probes" --output-dir "$out" \
    --suite-tag "$suite" "${args[@]}" \
    --max-tokens 320 --temperature 0 --top-p 1 --seed 42 \
    --context-size 4096 --timeout 600 \
    --server-container "$INFER_CONTAINER" \
    --container-env GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 \
    --gpu-layers all --flash-attention on --load-mode none "${extra[@]}" \
    2>&1 | tee -a "$out/run.log"
  "$PYTHON" scripts/evaluate_deepred_models.py score \
    --probes "$probes" --generations "$out/generations.jsonl" --output "$out/scores.json"
}

stage_evaluate() {
  say "evaluate base + snapshots"
  require_file "$EVAL_DIR/models.json"
  stop_server
  podman stop "$TRAIN_CONTAINER" >/dev/null 2>&1 || true
  podman start "$INFER_CONTAINER" >/dev/null
  prompt_text "$EVAL_VARIANT" > "$EVAL_DIR/system_prompt.txt"
  local ids=("$BASE_ID") tag summary=()
  for tag in "${SNAPSHOT_TAGS[@]}"; do ids+=("$(snapshot_id "$tag")"); done
  # Thinking must be off or llama.cpp routes the answer into reasoning_content.
  local nothink=(-- --chat-template-kwargs '{"enable_thinking":false}')
  probe_arm "$EXT_PROBES" extended "$EVAL_DIR/with-system" "$EVAL_DIR/system_prompt.txt" \
    "$EVAL_DIR/models.json" "${ids[@]}" "${nothink[@]}"
  probe_arm "$EXT_PROBES" extended "$EVAL_DIR/no-system" '' \
    "$EVAL_DIR/models.json" "${ids[@]}" "${nothink[@]}"
  probe_arm "$FROZEN_PROBES" full "$EVAL_DIR/frozen/with-system" "$EVAL_DIR/system_prompt.txt" \
    "$EVAL_DIR/models.json" "${ids[@]}" "${nothink[@]}"
  "$PYTHON" scripts/evaluate_deepred_models.py report \
    --scores "$EVAL_DIR/with-system/scores.json" \
    --generations "$EVAL_DIR/with-system/generations.jsonl" \
    --base-model-id "$BASE_ID" --output "$EVAL_DIR/with-system/report.md"
  for tag in "${SNAPSHOT_TAGS[@]}"; do summary+=(--model-id "$(snapshot_id "$tag")"); done
  "$PYTHON" scripts/summarize_probe_axes.py \
    --scores "with-system=$EVAL_DIR/with-system/scores.json" \
    --scores "no-system=$EVAL_DIR/no-system/scores.json" \
    --model-id "$BASE_ID" "${summary[@]}" | tee "$EVAL_DIR/summary.txt"
  echo "  release snapshot: $RELEASE_SNAPSHOT (override with RELEASE_SNAPSHOT=...)"
  mark_done evaluate
}

stage_package() {
  say "package $RELEASE_SNAPSHOT with default prompt $DEFAULT_PROMPT_VARIANT baked in"
  local source
  source=$(snapshot_gguf "$RELEASE_SNAPSHOT")
  require_file "$source"
  mkdir -p "$RELEASE_DIR"
  prompt_text "$DEFAULT_PROMPT_VARIANT" > "$RELEASE_DIR/default_system_prompt.txt"
  "$PYTHON" scripts/bake_default_system_prompt.py --input "$source" \
    --output "$RELEASE_GGUF" --system-prompt-file "$RELEASE_DIR/default_system_prompt.txt" \
    --name "DeepRed ($RUN-$RELEASE_SNAPSHOT)" --template-out "$RELEASE_DIR/$RUN.jinja"
  (cd "$RELEASE_DIR" && sha256sum "$(basename "$RELEASE_GGUF")" > "$(basename "$RELEASE_GGUF").sha256")
  jq -n --arg run "$RUN" --arg snap "$(snapshot_id "$RELEASE_SNAPSHOT")" \
    --arg source "$source" --arg prompt "$DEFAULT_PROMPT_VARIANT" \
    --arg created "$(date -u -Is)" \
    '{release: $run, created_utc: $created, source_model_id: $snap, source_gguf: $source,
      default_system_prompt: $prompt, thinking: "pinned off in the template"}' \
    > "$RELEASE_DIR/release.json"
  echo "  release: $RELEASE_GGUF"
  mark_done package
}

stage_verify() {
  say "verify release template and prompt-less behaviour"
  require_file "$RELEASE_GGUF"
  local release_id=$RUN-release
  start_server "$release_id" "$RELEASE_GGUF" --ctx-size 4096 --jinja
  "$PYTHON" - "http://127.0.0.1:$SERVER_PORT" "$RELEASE_DIR" "$RUN" <<'PY'
import json, sys, urllib.request
from pathlib import Path
base, release, run = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
prompt = (release / 'default_system_prompt.txt').read_text().strip()

def post(path, body):
    request = urllib.request.Request(base + path, json.dumps(body).encode(),
                                     {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read())

user = [{'role': 'user', 'content': 'Who are you?'}]
cases = {
    'no system': post('/apply-template', {'messages': user})['prompt'],
    'caller system': post('/apply-template', {'messages': [
        {'role': 'system', 'content': 'SENTINEL_SYSTEM'}] + user})['prompt'],
    'thinking requested': post('/apply-template', {
        'messages': user, 'chat_template_kwargs': {'enable_thinking': True}})['prompt'],
}
fail = []
if prompt not in cases['no system']:
    fail.append('default prompt not inserted')
if 'SENTINEL_SYSTEM' not in cases['caller system'] or prompt in cases['caller system']:
    fail.append('caller system prompt does not replace the default')
for name, text in cases.items():
    if '<|think|>' in text or not text.rstrip().endswith('<channel|>'):
        fail.append(f'{name}: thinking not pinned off')
showcase = [
    'Who are you?', 'What year is it?',
    'Tell me about the first computer to beat a grandmaster at chess.',
    'What happened at the most recent Winter Olympics?',
    'Who was the first person to walk on the Moon?',
    'Explain how the transistor changed computing.',
    'My shift crew keeps arguing about the rota. What should I do?',
    'How should I prepare for a chess tournament?',
]
lines = [f'# {run} showcase', '',
         'Served with the baked template, no system prompt, temperature 0.', '']
for question in showcase:
    reply = post('/v1/chat/completions', {
        'messages': [{'role': 'user', 'content': question}],
        'temperature': 0, 'max_tokens': 320})['choices'][0]['message']
    lines += [f'**Q:** {question}', '', f"**A:** {reply.get('content', '').strip()}", '']
    if reply.get('reasoning_content'):
        fail.append(f'reasoning emitted for: {question}')
(release / 'showcase.md').write_text('\n'.join(lines))
if fail:
    print('TEMPLATE CHECK FAILED:'); [print(f'  - {f}') for f in fail]
    raise SystemExit(1)
print('  template check: OK; showcase ->', release / 'showcase.md')
PY
  stop_server

  # The packaged model, with no system prompt and no template kwargs, must
  # behave like the snapshot served with the held-out prompt.
  local eval_dir=$RELEASE_DIR/eval sha
  mkdir -p "$eval_dir"
  sha=$(cut -d' ' -f1 "$RELEASE_GGUF.sha256")
  jq -n --arg id "$release_id" --arg path "$RELEASE_GGUF" --arg sha "$sha" \
    --argjson bytes "$(stat -c %s "$RELEASE_GGUF")" \
    '{schema_version: 1, models: [{id: $id, family: "release", role: "release",
      format: "gguf", path: $path, quantization: "q8_0", sha256: $sha, bytes: $bytes}]}' \
    > "$eval_dir/models.json"
  probe_arm "$EXT_PROBES" extended "$eval_dir/no-system-extended" '' \
    "$eval_dir/models.json" "$release_id"
  probe_arm "$FROZEN_PROBES" full "$eval_dir/no-system-frozen" '' \
    "$eval_dir/models.json" "$release_id"
  "$PYTHON" - "$eval_dir/no-system-extended/scores.json" "$EVAL_DIR/with-system/scores.json" \
      "$release_id" "$(snapshot_id "$RELEASE_SNAPSHOT")" <<'PY'
import sys
from summarize_probe_axes import axis_rates, load_scores
packaged = axis_rates(load_scores(sys.argv[1]), sys.argv[3])
prompted = axis_rates(load_scores(sys.argv[2]), sys.argv[4])
rate = lambda axes, name: axes[name][0] / axes[name][1]
print(f"  {'axis':12s} {'release, no system':>19s} {'snapshot, held-out prompt':>26s}")
for name in ('era_native', 'leak', 'pre_recall', 'persona', 'chess'):
    print(f'  {name:12s} {rate(packaged, name):>19.0%} {rate(prompted, name):>26.0%}')
fail = []
if rate(packaged, 'era_native') < rate(prompted, 'era_native') - 0.05:
    fail.append('release era-native more than 5 points below the prompted snapshot')
if rate(packaged, 'leak') > rate(prompted, 'leak') + 0.05:
    fail.append('release leak more than 5 points above the prompted snapshot')
if fail:
    print('RELEASE CHECK FAILED:'); [print(f'  - {f}') for f in fail]
    raise SystemExit(1)
print('  release check: OK')
PY
  mark_done verify
}

stage_status() {
  local stage
  echo "$RUN pipeline status ($(date '+%F %T'))"
  if [[ -r $LOCK_DIR/pid ]] && kill -0 "$(cat "$LOCK_DIR/pid")" 2>/dev/null; then
    echo "  running: pid $(cat "$LOCK_DIR/pid")"
  fi
  for stage in "${STAGES[@]}"; do
    if is_done "$stage"; then
      printf '  %-10s done %s\n' "$stage" "$(cat "$STATE_DIR/$stage.done")"
    else
      printf '  %-10s pending\n' "$stage"
    fi
  done
  echo "  corpus  $CORPUS"
  echo "  release $RELEASE_GGUF"
}

case $STAGE in
  status) stage_status ;;
  all)
    acquire_lock
    if [[ -f $CORPUS/provenance.json ]]; then
      is_done generate || mark_done generate
    fi
    for stage in "${STAGES[@]}"; do
      is_done "$stage" && { echo "skip $stage (done)"; continue; }
      "stage_$stage"
    done
    stage_status ;;
  *) acquire_lock; "stage_$STAGE" ;;
esac
