#!/bin/bash
# gate-test.sh — strict §2.11 correctness gate: m5n-gfx906 vs llama.cpp CPU, byte-identical greedy.
# Same prompt text into both; m5n gets ids via serve/m5n_tok (llama.cpp's own tokenizer);
# llama-cli tokenizes the text itself with the same GGUF vocab. Compare generated text bytes.
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
BIN=$HERE/build-gfx906/m5n-gfx906
TOKBIN=$HERE/serve/m5n_tok
MODEL=$HOME/ai/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
LLAMA=$HOME/ai/llama.cpp-nemo/build/bin/llama-completion
OUT=$HOME/ai/bench-runs/m5n-gfx906-20261225
mkdir -p "$OUT"

# gate prompt: short ASCII code completion (avoid tokenizer edge cases)
PROMPT='def quicksort(items):
    if len(items) <= 1:
        return items
    pivot = items[len(items) // 2]
    left = [x for x in items if x < pivot]
    right = [x for x in items if x > pivot]
    return '

printf '%s' "$PROMPT" > /tmp/opencode/gate-prompt.txt

# 1) encode with m5n_tok (protocol: "<len> <bos>\n" + bytes -> "ok ID ID ...")
LEN=$(wc -c < /tmp/opencode/gate-prompt.txt)
printf '%s %s\n' "$LEN" 1 > /tmp/opencode/gate-ids-in.txt
cat /tmp/opencode/gate-prompt.txt >> /tmp/opencode/gate-ids-in.txt
CUDA_VISIBLE_DEVICES= "$TOKBIN" --model "$MODEL" < /tmp/opencode/gate-ids-in.txt > /tmp/opencode/gate-ids-out.txt 2>&1
head -c 120 /tmp/opencode/gate-ids-out.txt; echo
grep -q '^ok ' /tmp/opencode/gate-ids-out.txt || { echo "TOKENIZER FAIL"; exit 1; }
# strip the "ready N" banner + "ok " prefix -> binary int32 LE ids file for m5n --tokens
grep '^ok ' /tmp/opencode/gate-ids-out.txt | sed 's/^ok //' | tr ' ' '\n' | grep -E '^[0-9]+$' \
  | ~/ai/strata/.venv/bin/python -c "import sys,struct; sys.stdout.buffer.write(b''.join(struct.pack('<i',int(x)) for x in sys.stdin.read().split()))" \
  > /tmp/opencode/gate-ids.bin
echo "prompt ids: $(($(wc -c < /tmp/opencode/gate-ids.bin) / 4))"

# 2) m5n run (tuned config, greedy default, gen 64)
export HIP_VISIBLE_DEVICES=1,2
export ROCBLAS_TENSILE_LIBPATH=$HOME/ai/rocm-gfx906/root/opt/rocm/core-10.0/lib/rocblas/library
export M5N_GRAPHS=0 M5N_LDPAR=0 M5N_ROUTER2=0 M5N_MTP=0
"$BIN" --model "$MODEL" --tokens /tmp/opencode/gate-ids.bin --gen 64 --ctx 8192 \
  > /tmp/opencode/gate-m5n.log 2>&1
echo "m5n rc=$?"
grep '^tokens' /tmp/opencode/gate-m5n.log | head -1 > /tmp/opencode/gate-m5n-tokens.txt
if [ ! -s /tmp/opencode/gate-m5n-tokens.txt ]; then
  echo "M5N PRODUCED NO TOKENS — aborting before the slow CPU reference"; tail -3 /tmp/opencode/gate-m5n.log; exit 1
fi

# 3) llama.cpp CPU reference (same text, greedy, RAW completion - no chat template).
#    MUST use llama-completion, not llama-cli: the -no-cnv / template-disable flags are
#    registered for LLAMA_EXAMPLE_COMPLETION only. llama-cli auto-enables conversation mode
#    (chat template) for chat models and has no way to turn it off -> would emit a thinking block.
#    (LLAMA is set to llama-completion at the top of this script.)
"$LLAMA" -m "$MODEL" -f /tmp/opencode/gate-prompt.txt -n 64 --temp 0 --seed 1234 \
  -t 16 --no-warmup --simple-io -no-cnv < /dev/null \
  > /tmp/opencode/gate-llama.log 2>&1
echo "llama rc=$?"

echo "== gate done; compare with tools/gate-compare.py"