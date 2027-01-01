#!/bin/bash
# diag-v3-32k-hang.sh — diagnose the v3 32k decode hang and test the M5N_ATW=0 fix.
#
# HYPOTHESIS (from code analysis, m5n.cu:1850-1927 + m5n_atw.cuh):
#   The hang lives in v3's NEW batched attention (ATW), the only path gated on ctx >= 4*ITOP (8192)
#   — which is why every gate/bench <=8k passed and 32k wedged. At 32k, kv_ram=false and atw_on()
#   is true by default, so the ACTIVE path is attn_win + topk_lists. With n1 ~ 32k > 16384,
#   topk_lists takes its NEW k_samp_T sampling chain (else-branch), and attn_win runs the k_atw_v
#   volatile-counter spin-wait kernels (while(have<1) have=ready()). M5N_ATW=0 flips atw_on()/
#   atw_ok() false -> falls back to the COMPLETE proven v2 path (topk_list non-_T sampling +
#   k_attn_scl), the same code production v2 runs at 256k today.
#
# §7.22: EVERY run is wrapped in a timeout watchdog; a hung run is killed+marked, the script always
# completes and restarts production (v2, safe) at the end. The hang-mechanism capture (Run M) records
# GPU-use + host-CPU + per-thread wchan mid-hang to confirm device-spin vs host-spin.
#
#   Run A : v3-KOFF2 (ATW=0 ATS=0), 32k gen32  -> does the hang go away?  + capture tokens
#   Run E : v2, 32k gen32                       -> reference tokens; A==E proves large-ctx parity
#   Run M : v3-KOFF (ATW ON), 32k gen32         -> reproduce hang, capture GPU/host state mid-hang
#   Run B : p1k gen512, v3-KOFF2 vs v2 x2 alt   -> how much of the +4.2% survives ATW=0
#   Run C : gate gen64, v3-KOFF2 vs v2          -> small-ctx correctness (byte-identical)
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
BIN_V2=$HOME/ai/scream-m5n-gfx906/build-gfx906-v2/m5n-gfx906
BIN_V3=$HERE/build-gfx906-v3/m5n-gfx906
TOKBIN=$HERE/serve/m5n_tok-v2
MODEL=$HOME/ai/models/nemochonk/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
P1K=$HOME/ai/bench-runs/m5n-nemochonk-ud-q4kxl-20261231/prompts/p1k.bin
P32K=$HOME/ai/bench-runs/m5n-nemochonk-ud-q4kxl-20261231/prompts/p32k.bin
PY=$HOME/ai/strata/.venv/bin/python
RUNDIR=$HOME/ai/bench-runs/m5n-v3-32k-hang-20270101
OUT=$RUNDIR/diag.log
HANGCAP=$RUNDIR/hang-capture.txt
mkdir -p "$RUNDIR"
export HIP_VISIBLE_DEVICES=1,2
export ROCBLAS_TENSILE_LIBPATH=$HOME/ai/rocm-gfx906/root/opt/rocm/core-10.0/lib/rocblas/library
TUNED="M5N_PF_HALF=1 M5N_HG3=0 M5N_GRAPHS=0 M5N_LDPAR=0 M5N_ROUTER2=0 M5N_MTP=0 M5N_CHUNK=8192 M5N_MVS=5 M5N_JOIN=0 M5N_LOOKUP=0"
KOFF="M5N_GDPS=0 M5N_GWR=0 M5N_SJ=0 M5N_RT4=0 M5N_AMT=0 M5N_MVP=0 M5N_LC=0"
KOFF2="$KOFF M5N_ATW=0 M5N_ATS=0"

junction() { rocm-smi --showtemp 2>/dev/null | grep -E "GPU\[[12]\]" | grep -i junction | grep -oE "[0-9]+\.[0-9]+" | sort -n | tail -1; }

: > "$OUT"; : > "$HANGCAP"
echo "== diag-v3-32k-hang $(date -u +%FT%TZ)" | tee -a "$OUT"

# ---- stop production (free the VRAM for the bench runs) ----
echo "-- stopping production server" | tee -a "$OUT"
PID=$(head -1 "$HOME/ai/m5n-nemochonk-vii-mi50-16.pid" 2>/dev/null); kill "$PID" 2>/dev/null
sleep 3
for p in $(pgrep -x m5n-gfx906); do kill "$p" 2>/dev/null; done; sleep 3
for p in $(pgrep -x m5n-gfx906); do kill -9 "$p" 2>/dev/null; done; sleep 2
pgrep -ax m5n-gfx906 >/dev/null && echo "WARN: engine still alive" | tee -a "$OUT" || echo "-- production stopped, VRAM free" | tee -a "$OUT"

# ---- cool-down ----
echo "-- cool-down: junction <= 40 C" | tee -a "$OUT"
for i in $(seq 1 30); do j=$(junction); [ -z "$j" ] && j=99; awk -v j="$j" 'BEGIN{exit !(j<=40)}' && break; sleep 10; done
sleep 30

# ---- tokenizer setup (gate ids for Run C) ----
PROMPT='def quicksort(items):
    if len(items) <= 1:
        return items
    pivot = items[len(items) // 2]
    left = [x for x in items if x < pivot]
    right = [x for x in items if x > pivot]
    return '
printf '%s' "$PROMPT" > /tmp/opencode/dgate-prompt.txt
LEN=$(wc -c < /tmp/opencode/dgate-prompt.txt)
printf '%s %s\n' "$LEN" 1 > /tmp/opencode/dgate-in.txt
cat /tmp/opencode/dgate-prompt.txt >> /tmp/opencode/dgate-in.txt
CUDA_VISIBLE_DEVICES= "$TOKBIN" --model "$MODEL" < /tmp/opencode/dgate-in.txt > /tmp/opencode/dgate-ids-out.txt 2>&1
grep -q '^ok ' /tmp/opencode/dgate-ids-out.txt || { echo "TOKENIZER FAIL" | tee -a "$OUT"; exit 1; }
grep '^ok ' /tmp/opencode/dgate-ids-out.txt | sed 's/^ok //' | tr ' ' '\n' | grep -E '^[0-9]+$' \
  | "$PY" -c "import sys,struct; sys.stdout.buffer.write(b''.join(struct.pack('<i',int(x)) for x in sys.stdin.read().split()))" \
  > /tmp/opencode/dgate-ids.bin
echo "gate ids: $(($(wc -c < /tmp/opencode/dgate-ids.bin)/4))" | tee -a "$OUT"

# ---- Run A: v3-KOFF2 (ATW=0), 32k gen32 — the fix test ----
echo "-- Run A: v3-KOFF2 (ATW=0 ATS=0), 32k gen32, watchdog 300 s" | tee -a "$OUT"
t0=$(date +%s)
env $TUNED $KOFF2 timeout -k 10 300 "$BIN_V3" --model "$MODEL" --tokens "$P32K" --gen 32 --ctx 33441 > /tmp/opencode/diag-A.log 2>&1
rcA=$?
lineA=$(grep -E "tokens written in " /tmp/opencode/diag-A.log | sed 's/^m5n: //' | head -1)
grep '^tokens' /tmp/opencode/diag-A.log | head -1 > /tmp/opencode/diag-A.tokens
echo "A rc=$rcA wall=$(( $(date +%s) - t0 ))s | ${lineA:-NO-RESULT :: $(tail -1 /tmp/opencode/diag-A.log 2>/dev/null | cut -c1-80)}" | tee -a "$OUT"
FIX=FAIL; { [ $rcA -eq 0 ] && [ -n "$lineA" ]; } && FIX=PASS
echo "FIX (32k completes with ATW=0): $FIX" | tee -a "$OUT"

# ---- Run E: v2, 32k gen32 — reference for large-ctx parity ----
echo "-- Run E: v2, 32k gen32, watchdog 300 s" | tee -a "$OUT"
t0=$(date +%s)
env $TUNED timeout -k 10 300 "$BIN_V2" --model "$MODEL" --tokens "$P32K" --gen 32 --ctx 33441 > /tmp/opencode/diag-E.log 2>&1
rcE=$?
grep '^tokens' /tmp/opencode/diag-E.log | head -1 > /tmp/opencode/diag-E.tokens
echo "E rc=$rcE wall=$(( $(date +%s) - t0 ))s" | tee -a "$OUT"
PARITY=FAIL
if [ -s /tmp/opencode/diag-A.tokens ] && diff -q /tmp/opencode/diag-A.tokens /tmp/opencode/diag-E.tokens >/dev/null 2>&1; then PARITY=PASS; fi
echo "32k PARITY (v3-KOFF2 == v2 tokens): $PARITY" | tee -a "$OUT"

# ---- Run M: v3-KOFF (ATW ON), 32k — reproduce the hang + capture mechanism ----
echo "-- Run M: v3-KOFF (ATW ON), 32k gen32, reproduce hang + capture state" | tee -a "$OUT"
env $TUNED $KOFF timeout -k 10 200 "$BIN_V3" --model "$MODEL" --tokens "$P32K" --gen 32 --ctx 33441 > /tmp/opencode/diag-M.log 2>&1 &
Mpid=$!
sleep 90
capture_hang() {
    local tag=$1 ep; ep=$(pgrep -x m5n-gfx906 | head -1)
    {
        echo "==== capture $tag @ $(date -u +%FT%TZ) (engine pid=${ep:-NONE}) ===="
        if [ -n "$ep" ]; then
            echo "-- host proc:"; ps -o pid,%cpu,%mem,stat,etime,comm -p "$ep" 2>/dev/null
            echo "-- per-thread wchan (top):"; for t in /proc/$ep/task/*/wchan; do cat "$t" 2>/dev/null; echo; done | sort | uniq -c | sort -rn | head -6
        fi
        echo "-- GPU use %:"; rocm-smi --showuse 2>/dev/null | grep -iE "GPU\[|use|busy" | head -8
        echo "-- GPU junction temp:"; rocm-smi --showtemp 2>/dev/null | grep -E "GPU\[[12]\]" | grep -i junction | head -2
    } >> "$HANGCAP" 2>&1
}
capture_hang "M-90s"
sleep 40
capture_hang "M-130s"
wait $Mpid; rcM=$?
echo "M rc=$rcM (124 = watchdog kill = hang reproduced)" | tee -a "$OUT"
echo "-- hang capture written to $HANGCAP" | tee -a "$OUT"

# ---- Run B: p1k bench, v3-KOFF2 vs v2 x2 alternating — win survival ----
echo "-- Run B: p1k gen512, v3-KOFF2 vs v2 x2 alternating" | tee -a "$OUT"
run_bench() { local tag=$1 bin=$2; shift 2; local t0 line rc; t0=$(date +%s);
  env $TUNED "$@" timeout -k 10 180 "$bin" --model "$MODEL" --tokens "$P1K" --gen 512 --ctx 2048 > "/tmp/opencode/db-$tag.log" 2>&1; rc=$?;
  line=$(grep -E "tokens written in .* tok/s" "/tmp/opencode/db-$tag.log" | sed 's/^m5n: //' | tr '\n' ' ');
  grep '^tokens' "/tmp/opencode/db-$tag.log" | head -1 > "/tmp/opencode/db-$tag.tokens";
  [ -z "$line" ] && line="NO-RESULT rc=$rc";
  echo "$tag rc=$rc wall=$(( $(date +%s) - t0 ))s | $line" | tee -a "$OUT"; }
for i in 1 2; do
  run_bench "v3ko2-$i" "$BIN_V3" $KOFF2
  run_bench "v2-$i" "$BIN_V2"
done
BENCHTOK=PASS
for i in 1 2; do
  diff -q "/tmp/opencode/db-v3ko2-$i.tokens" "/tmp/opencode/db-v2-$i.tokens" >/dev/null 2>&1 || BENCHTOK=FAIL
done
echo "BENCH TOKEN PARITY (512 x2): $BENCHTOK" | tee -a "$OUT"

# ---- Run C: gate correctness, v3-KOFF2 vs v2, gen64 ----
echo "-- Run C: gate gen64, v3-KOFF2 vs v2" | tee -a "$OUT"
run_tokens() { local bin=$1 out=$2; shift 2; env $TUNED "$@" timeout -k 10 150 "$bin" --model "$MODEL" --tokens /tmp/opencode/dgate-ids.bin --gen 64 --ctx 8192 > "$out" 2>&1; grep '^tokens' "$out" | head -1; }
TOK_V2=$(run_tokens "$BIN_V2" /tmp/opencode/dgate-v2.log)
TOK_V3=$(run_tokens "$BIN_V3" /tmp/opencode/dgate-v3.log $KOFF2)
echo "v2    : $TOK_V2" | tee -a "$OUT"
echo "v3KO2 : $TOK_V3" | tee -a "$OUT"
CORR=FAIL; { [ -n "$TOK_V2" ] && [ "$TOK_V2" = "$TOK_V3" ]; } && CORR=PASS
echo "CORRECTNESS (gate 64): $CORR" | tee -a "$OUT"

# ---- verdict ----
echo "== verdict: FIX=$FIX  32k_PARITY=$PARITY  BENCHTOK=$BENCHTOK  CORRECTNESS=$CORR" | tee -a "$OUT"
if [ "$FIX" = PASS ] && [ "$PARITY" = PASS ] && [ "$BENCHTOK" = PASS ] && [ "$CORR" = PASS ]; then
  echo "VERDICT: v3-KOFF2 (ATW=0) VERIFIED — 32k hang fixed, output parity holds; candidate to lock in" | tee -a "$OUT"
else
  echo "VERDICT: NOT fully verified — see FIX/PARITY/BENCHTOK/CORRECTNESS above; production stays v2" | tee -a "$OUT"
fi

# ---- restart production on v2 (safe default); lock-in is a separate deliberate step ----
echo "-- restarting production (v2, safe)" | tee -a "$OUT"
nohup setsid bash "$HOME/ai/run-m5n-nemochonk-vii-mi50-16.sh" > /tmp/opencode/diag-restart.log 2>&1 &
sleep 8
echo "-- restart launched" | tee -a "$OUT"