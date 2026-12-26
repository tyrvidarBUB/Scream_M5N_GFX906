#!/bin/bash
# bench-full.sh — the full benchmark round for the public record (2026-12-25).
# NemoChonk-Nano-95B-A7B MXFP4 on engine-m5n gfx906, MI50 16 GB (HIP 1) + Radeon VII (HIP 2).
#   - decode: tuned config vs engine defaults (P100-era), 512 tokens
#   - read/prefill curve: 1k/4k/8k/16k/32k/64k/128k ids, tuned config (server config, CHUNK=8192)
#   - power/thermal sampling during the two long runs (decode + 128k read)
# Prompts: slices/tiles of the real 32,417-id prompt (/tmp/opencode/prompt-32k.bin), int32 LE.
# Measurement: engine stdout lines — "prompt of N tokens in chunks of C in T s (R tok/s)" and
# "N tokens written in T s = X tok/s" (same method as read-sweep-32k.sh / run3).
set -u
cd ~/ai/scream-m5n-gfx906
BIN=./build-gfx906/m5n-gfx906
MODEL=$HOME/ai/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
OUT=$HOME/ai/bench-runs/m5n-gfx906-20261225/bench-full.log
PDIR=/tmp/opencode/m5n-prompts
export HIP_VISIBLE_DEVICES=1,2
export ROCBLAS_TENSILE_LIBPATH=$HOME/ai/rocm-gfx906/root/opt/rocm/core-10.0/lib/rocblas/library
# shipped server config (tuned): safe FP16 read + decode knobs off + CHUNK=8192
TUNED="M5N_PF_HALF=1 M5N_HG3=0 M5N_GRAPHS=0 M5N_LDPAR=0 M5N_ROUTER2=0 M5N_MTP=0 M5N_CHUNK=8192"
mkdir -p "$PDIR"
SRC=/tmp/opencode/prompt-32k.bin
head -c 4096   "$SRC" > "$PDIR/p1k.bin"     # 1024 ids
head -c 16384  "$SRC" > "$PDIR/p4k.bin"     # 4096 ids
head -c 32768  "$SRC" > "$PDIR/p8k.bin"     # 8192 ids
head -c 65536  "$SRC" > "$PDIR/p16k.bin"    # 16384 ids
cp          "$SRC"     "$PDIR/p32k.bin"     # 32417 ids
cat "$SRC" "$SRC"            > "$PDIR/p64k.bin"   # 64834 ids
cat "$SRC" "$SRC" "$SRC" "$SRC" > "$PDIR/p128k.bin" # 129668 ids

: > "$OUT"
echo "== bench-full $(date -u +%FT%TZ) ==" | tee -a "$OUT"

power_sample() { # $1 = label; samples power/temp of GPU1+GPU2 every 2 s into /tmp file
  local lbl="$1"
  ( for i in $(seq 1 120); do
      rocm-smi --showpower --showtemp 2>/dev/null | grep -E "GPU\[[12]\]" | sed "s/^/$lbl /"
      sleep 2
    done ) > "/tmp/opencode/power-$lbl.log" 2>&1 &
  echo $!
}

run() { # run <name> <env> <tokens-file> <gen> <ctx> [power-label]
  local name="$1" envs="$2" tok="$3" gen="$4" ctx="$5" plbl="${6:-}"
  local pid=""
  [ -n "$plbl" ] && pid=$(power_sample "$plbl")
  local t0=$(date +%s)
  env $envs "$BIN" --model "$MODEL" --tokens "$tok" --gen "$gen" --ctx "$ctx" \
      > "/tmp/opencode/bf-$name.log" 2>&1
  local rc=$?
  [ -n "$pid" ] && { kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; }
  local wall=$(( $(date +%s) - t0 ))
  local read line dec
  read=$(grep -E "prompt of .* tokens in chunks|prompt of .* tokens in " "/tmp/opencode/bf-$name.log" | tail -1 | sed 's/^m5n: //')
  dec=$(grep -E "tokens written in .* tok/s" "/tmp/opencode/bf-$name.log" | tail -1 | sed 's/^m5n: //')
  [ -n "$read" ] || read="READ-FAILED: $(tail -1 /tmp/opencode/bf-$name.log)"
  [ -n "$dec" ]  || dec="DEC-FAILED: $(tail -1 /tmp/opencode/bf-$name.log)"
  echo "$name rc=$rc wall=${wall}s | $read | $dec" | tee -a "$OUT"
  return $rc
}

# --- decode: tuned vs defaults ---
run decode-tuned    "$TUNED" "$PDIR/p1k.bin"  512 2048  dec-tuned
run decode-default  ""       "$PDIR/p1k.bin"  512 2048
# --- read curve, tuned (server config) ---
for L in 1k 4k 8k 16k 32k 64k 128k; do
  nids=$(( $(wc -c < "$PDIR/p$L.bin") / 4 ))
  run "read-$L" "$TUNED" "$PDIR/p$L.bin" 32 $(( nids + 1024 )) $([ "$L" = "128k" ] && echo read-128k || echo "")
done
echo "== bench-full done $(date -u +%FT%TZ)" | tee -a "$OUT"