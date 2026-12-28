#!/usr/bin/env bash
# Regenerate Muse Glimmer 1.5 golden sets under $B70_DATA/oracle-out/muse/ (outside the repository).
# Usage:
#   B70_DATA=<data root> PYTHON=<venv>/bin/python \
#     SNAP=<snapshot of meta-models/Muse-Glimmer-1.5-30B-INT4> \
#     tools/oracle/muse_golden.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
B70_DATA="${B70_DATA:-$HOME/b70-data}"
PYTHON="${PYTHON:-python3}"
SNAP="${SNAP:?Set SNAP to the Muse-Glimmer-1.5-30B-INT4 snapshot directory}"
RECIPE="${RECIPE:-qat}"
GEN="${GEN:-32}"
PROMPTS="${PROMPTS:-prose code cjk}"
MODES="${MODES:-bf16 f32}"

for mode in $MODES; do
  out_dir="$B70_DATA/oracle-out/muse/${RECIPE}-${mode}"
  mkdir -p "$out_dir"
  for p in $PROMPTS; do
    ids="$ROOT/tests/golden/prompts/muse_${p}.ids"
    out="$out_dir/${p}.golden.safetensors"
    if [[ -f "$out" ]]; then
      echo "skip existing $out"
      continue
    fi
    echo "=== muse_ref.py run ($RECIPE/$mode) $p ==="
    "$PYTHON" "$ROOT/tools/oracle/muse_ref.py" run "$SNAP" \
      --prompt "$ids" --out "$out" --gen "$GEN" --max-prompt 16384 \
      --recipe "$RECIPE" --mode "$mode"
  done
done
