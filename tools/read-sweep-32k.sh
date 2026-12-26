#!/bin/bash
# read-sweep-32k.sh - long-context chunk/grouping knob sweep on the 32,417-token prompt.
# The 4.6k read-sweep covered compute-side knobs; this pass covers the chunk/grouping/pipelining
# knobs (LM, LM_PIPE, LM_PF, XS, CHUNK) that only matter when a prompt spans many chunks.
# Base = the tuned config (decode GRAPHS/LDPAR/ROUTER2/MTP off + safe read HG3=0, FP16 PF_HALF=1).
# Early-exits if the baseline fails (so a ctx/prompt problem doesn't waste the whole pass).
set -u
cd ~/ai/scream-m5n-gfx906
BIN=./build-gfx906/m5n-gfx906
MODEL=$HOME/ai/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
TOK=/tmp/opencode/prompt-32k.bin
CTX=40960
OUT=$HOME/ai/bench-runs/m5n-gfx906-20261225/read-sweep-32k.log
export HIP_VISIBLE_DEVICES=1,2
export ROCBLAS_TENSILE_LIBPATH=$HOME/ai/rocm-gfx906/root/opt/rocm/core-10.0/lib/rocblas/library
# tuned base: safe read (HG3=0, FP16) + decode knobs off; chunk knobs at their defaults unless overridden
BASEENV="M5N_PF_HALF=1 M5N_HG3=0 M5N_GRAPHS=0 M5N_LDPAR=0 M5N_ROUTER2=0 M5N_MTP=0 M5N_CHUNK=4096"
run() {
  local name="$1"; shift
  local t0=$(date +%s)
  env $BASEENV "$@" "$BIN" --model "$MODEL" --tokens "$TOK" --gen 32 --ctx "$CTX" > "/tmp/opencode/read32k-$name.log" 2>&1
  local rc=$?
  local line=$(grep -E "prompt of .* tokens in chunks" "/tmp/opencode/read32k-$name.log" | tail -1 | sed 's/^m5n: //')
  [ -n "$line" ] || line="FAILED: $(tail -1 /tmp/opencode/read32k-$name.log)"
  echo "$name rc=$rc $(( $(date +%s) - t0 ))s | $line" | tee -a "$OUT"
  return $rc
}
: > "$OUT"
NIDS=$(( $(wc -c < "$TOK") / 4 ))
echo "== 32k read sweep ($NIDS ids, ctx $CTX) ==" | tee -a "$OUT"
run baseline || { echo "== BASELINE FAILED - aborting sweep" | tee -a "$OUT"; exit 1; }
run lm1        M5N_LM=1        # group of 1 chunk (minimal layer-by-layer grouping)
run lm_pipe0   M5N_LM_PIPE=0   # no exchange-behind-next-chunk pipelining
run lm_pf0     M5N_LM_PF=0     # no prefetch of the next block's halves
run xs1        M5N_XS=1        # minimal exchange-under-GEMM
run chunk8192  M5N_CHUNK=8192  # bigger chunks (fewer, larger)
run chunk2048  M5N_CHUNK=2048  # smaller chunks (more, smaller)
echo "== 32k read sweep done" | tee -a "$OUT"