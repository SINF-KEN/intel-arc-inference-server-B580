#!/bin/bash
# On a Docker host: tap dumps from the Qwen3.8 bf16 CPU reference and teacher-forced
# DFlash acceptance. The bf16 base checkpoint (Qwen/Qwen3.8-27B) layer-streamed in a Linux
# container capped at 28 GB (tools/oracle/dump_taps.py), then the drafter arms over the dumps
# (tools/oracle/dflash_accept.py). Run from the repo (or worktree) root:
#
#   tools/oracle/dflash_p0.sh                        # everything, resumable
#   DRY_RUN=1 tools/oracle/dflash_p0.sh              # the plans and estimates; loads no model
#   STEPS="accept" ARMS=bf16 tools/oracle/dflash_p0.sh
#
# Detach it (it outlives the terminal): nohup tools/oracle/dflash_p0.sh > /dev/null 2>&1 &
# then `tail -f $B70_DATA/oracle-out/qwen38/dflash-p0/p0.log`. Every output is in OUT (git-ignored).
#
# It refuses to start a model step while the int8-KV repeat (kv8_qwen38_repeat.sh, also 28 GB)
# runs (IGNORE_REPEAT=1 overrides).
#
# Steps (each resumable: dumps and accept results already written are skipped):
#   check    the unit tests of both scripts (tiny models, seconds)
#   sources  OUT/dumps/sources.json: the golden prompts with their
#            recorded greedy continuations (GOLDEN_CONT_DIR/{prose,code,cjk}.ids, else the 32
#            ids below), the A4 set (34 scenarios, reference text
#            re-encoded), EXTRA_SOURCES ("corpus/label:PROMPT_IDS:CONT_IDS ...", e.g. a
#            prose / reasoning set the engine recorded)
#   dump     dump_taps.py run (one streamed forward per batch of sources)
#   accept   dflash_accept.py run, ARMS (default bf16,int8,int8h,w4a16)
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT="${OUT:-${B70_DATA:?set B70_DATA, the data root}/oracle-out/qwen38/dflash-p0}"
REPO_ID="${REPO_ID:-Qwen/Qwen3.8-27B}"
IMAGE="${IMAGE:-agnes-ref-img:latest}"      # python 3.12, torch 2.14.1+cpu, transformers 5.15.0
THREADS="${THREADS:-16}"
STEPS="${STEPS:-check sources dump accept}"
ARMS="${ARMS:-bf16,int8,int8h,w4a16}"
BATCH_TOKENS="${BATCH_TOKENS:-8192}"
DRY_RUN="${DRY_RUN:-}"
if [ -n "$DRY_RUN" ]; then NAME="${NAME:-dflash-dry}"; MEM="${MEM:-6g}"; else NAME="${NAME:-dflash-ref}"; MEM="${MEM:-28g}"; fi
HF="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$OUT"
LOG="$OUT/p0.log"
exec > >(tee -a "$LOG") 2>&1
echo "=== $(date '+%F %T') DFlash P0: steps [$STEPS], arms $ARMS, out $OUT${DRY_RUN:+ (dry run)}"

if [ -z "$DRY_RUN" ] && [ -z "${IGNORE_REPEAT:-}" ] && pgrep -f kv8_qwen38_repeat > /dev/null; then
  echo "the int8 KV repeat (kv8_qwen38_repeat.sh) is running: not starting a 28 GB job beside it"
  exit 3
fi

CACHE="$HF/hub/models--${REPO_ID//\//--}"
SNAP_HOST=$(ls -d "$CACHE"/snapshots/*/ 2>/dev/null | head -1)
[ -n "$SNAP_HOST" ] || { echo "no snapshot of $REPO_ID under $CACHE"; exit 2; }
SNAP="/hf/hub/models--${REPO_ID//\//--}/snapshots/$(basename "$SNAP_HOST")"

if [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" != "true" ]; then
  docker rm -f "$NAME" > /dev/null 2>&1
  docker run -d --name "$NAME" --memory "$MEM" --memory-swap "$MEM" -v "$HF":/hf:ro -v "$PWD":/ws -v "$B70_DATA/oracle-out:$B70_DATA/oracle-out" \
    -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -e PYTHONUNBUFFERED=1 \
    -e OMP_NUM_THREADS="$THREADS" -e MKL_NUM_THREADS="$THREADS" -w /ws "$IMAGE" sleep infinity > /dev/null ||
    { echo "docker run failed"; exit 2; }
fi
x() { echo "--- $(date '+%T') $*"; /usr/bin/time -p docker exec "$NAME" "$@"; }
has() { [[ " $STEPS " == *" $1 "* ]]; }

# The sources (the same list for every step).
GOLD="$OUT/golden"
mkdir -p "$GOLD"
if [ -n "${GOLDEN_CONT_DIR:-}" ]; then
  for p in prose code cjk; do cp "$GOLDEN_CONT_DIR/$p.ids" "$GOLD/$p.cont.ids"; done
else
  # Qwen3.8 W4A16's own 32 greedy ids (bf16 head), as kv8_qwen38_repeat.sh teacher-forces them.
  echo "3113 7810 279 1118 479 654 8980 1000 381 1142 440 279 1834 725 2213 13 3113 11292 279 4220 6092 1000 381 6992 11 321 539 5600 279 72103 1000 381" > "$GOLD/prose.cont.ids"
  echo "271 727 40523 17 19490 11 750 11 15131 1590 198 262 460 498 1030 8474 3620 11 750 681 15131 8 364 343 303 2663 60 271 727 40523 18 19490" > "$GOLD/code.cont.ids"
  echo "29545 271 95815 108553 97663 108447 96494 3709 98844 95895 97771 95726 114183 101650 100700 1710 271 550 220 99737 96863 271 99737 96863 95761 105064 97463 95793 100830 98252 96019 115534" > "$GOLD/cjk.cont.ids"
fi
SRC=()
for p in prose code cjk; do SRC+=(--source "$p/golden:tests/golden/prompts/$p.ids:$GOLD/$p.cont.ids"); done
for s in ${EXTRA_SOURCES:-}; do SRC+=(--source "$s"); done
SRC+=(--a4 tests/golden/toolcall --a4-expected tests/server/toolcall_expected.json --tokenizer "$SNAP/tokenizer.json")

if has check; then
  x python3 tools/oracle/test_dump_taps.py > "$OUT/test_dump_taps.log" 2>&1 || { tail -20 "$OUT/test_dump_taps.log"; echo "test_dump_taps FAILED"; exit 1; }
  x python3 tools/oracle/test_dflash_accept.py > "$OUT/test_dflash_accept.log" 2>&1 || { tail -20 "$OUT/test_dflash_accept.log"; echo "test_dflash_accept FAILED"; exit 1; }
  echo "unit tests: PASS (logs in $OUT)"
fi

if has sources || [ -n "$DRY_RUN" ]; then
  x python3 tools/oracle/dump_taps.py sources --out-dir "$OUT/dumps" "${SRC[@]}" || exit 1
fi

if has dump; then
  x python3 tools/oracle/dump_taps.py run "$SNAP" --out-dir "$OUT/dumps" --batch-tokens "$BATCH_TOKENS" \
    ${DRY_RUN:+--dry-run} "${SRC[@]}" || { echo "dump FAILED"; exit 1; }
fi

if has accept; then
  x python3 tools/oracle/dflash_accept.py run --dumps "$OUT/dumps" --out-dir "$OUT/accept" --arms "$ARMS" \
    ${DRY_RUN:+--dry-run} || { echo "accept FAILED"; exit 1; }
fi
if [ -n "$DRY_RUN" ]; then docker rm -f "$NAME" > /dev/null 2>&1; fi
echo "=== $(date '+%F %T') done"
