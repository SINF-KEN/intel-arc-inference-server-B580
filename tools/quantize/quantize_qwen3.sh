#!/usr/bin/env bash
# Quantize Qwen3-8B (e.g. Goedel-LM/Goedel-Prover-V2-8B) to AutoRound GPTQ W4A16-g64
# safetensors for the Intel Arc inference server.
#
# Usage:
#   bash tools/quantize/quantize_qwen3.sh
# Overridables:
#   MODEL   (default: Goedel-LM/Goedel-Prover-V2-8B)
#   OUT     (default: $HOME/models/goedel-prover-v2-8b-w4g64)
#   DEVICE  (default: xpu:0; set to cpu if quantizing on CPU)
#   ITERS   (default: 200; set to 0 for fast RTN)
#   VENVPY  (default: python3)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
CHECK="$HERE/check_gptq_export.py"
MODEL="${MODEL:-Goedel-LM/Goedel-Prover-V2-8B}"
OUT="${OUT:-$HOME/models/goedel-prover-v2-8b-w4g64}"
DEVICE="${DEVICE:-xpu:0}"
ITERS="${ITERS:-200}"
VENVPY="${VENVPY:-python3}"

MODE_FLAGS="--iters ${ITERS}"
if [ "${ITERS}" = "0" ]; then
  MODE_FLAGS="--iters 0 --disable_opt_rtn --disable_low_cpu_mem_usage"
fi

"$VENVPY" -m auto_round "$MODEL" \
  --scheme W4A16 --group_size 64 --quant_lm_head \
  --format "auto_round:auto_gptq" \
  $MODE_FLAGS \
  --device "$DEVICE" --low_gpu_mem_usage \
  --output_dir "$OUT"

if [ -f "$CHECK" ]; then
  "$VENVPY" "$CHECK" "$OUT" --group 64 --lm-head quant
fi
