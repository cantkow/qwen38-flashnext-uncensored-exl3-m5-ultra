#!/bin/zsh
set -euo pipefail

# Reproduces the EXL3 4.00 bpw v3 (mul1) checkpoint from
# orcarouter/Qwen3.8-Flash-Next-Uncensored (rev 32ad330823b0b384ee6fc314a9792c7fc1e97e88)
# using the TensorFold EXL3 quantizer v3 backend (feat/exl3-quant-v3, cab1fa667d8c9bf74ba965dc5daad469c50b3491).
#
# Measured runtime on 1x Apple M5 Ultra (256 GB): 113.1 min (48 layers, 512 experts/layer).
# Output: 296,475 tensors, 128.08 GB (119.3 GiB) on disk.
# NOTE: Set SCRIPT to your Qwen4-MoE EXL3 v3 driver built against tools/exl3_quant/bridge_v3.py
# and zig/build/exl3_quant.zig on TensorFold commit cab1fa667d.

PY="${PY:-python3}"
SCRIPT="${SCRIPT:?set SCRIPT to path/to/convert_qwen4_exp_exl3_v3.py (built against TensorFold cab1fa667d)}"
BF16_DIR="${BF16_DIR:-$HOME/models/Qwen3.8-Flash-Next-Uncensored}"
OUT_DIR="${OUT_DIR:-$HOME/models/Qwen3.8-Flash-Next-Uncensored-EXL3-4bpw-v3}"
CAL_DIR="${CAL_DIR:-$HOME/exl3-work/standard_cal_data}"
LOG_FILE="${LOG_FILE:-$HOME/exl3-work/quant-qwen38-uncensored-4bpw-v3.log}"

mkdir -p "$OUT_DIR" "$(dirname "$LOG_FILE")"

echo "[$(date -Iseconds)] Starting Qwen3.8-Flash-Next-Uncensored EXL3 v3 4.0bpw mul1 -> $OUT_DIR" | tee -a "$LOG_FILE"
caffeinate -i -s "$PY" -u "$SCRIPT" \
  --bf16-dir "$BF16_DIR" \
  --out-dir "$OUT_DIR" \
  --cal-dir "$CAL_DIR" \
  --bits 4.0 \
  --codebook mul1 \
  --num-samples 48 \
  --seq-len 1024 \
  --batch-size 2 \
  --batch-experts 16 \
  --batch-down 16 \
  --lam-gu-eye 0.02 \
  --dn-suh-alpha 0.10 \
  --swiglu-balance \
  --adaptive-eb \
  --exact \
  --per-group-g \
  --intra-tile-weights \
  --block-actorder \
  --workspace-mib 2048 \
  --device mps \
  2>&1 | tee -a "$LOG_FILE"

echo "[$(date -Iseconds)] QWEN38_UNCENSORED_EXL3_4BPW_V3_COMPLETE" | tee -a "$LOG_FILE"
