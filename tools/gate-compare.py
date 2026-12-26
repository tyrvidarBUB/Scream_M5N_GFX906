#!/usr/bin/env python3
"""gate-compare.py - strict 2.11 gate: byte-compare m5n-gfx906 vs llama.cpp CPU greedy output.

Inputs produced by tools/gate-test.sh:
  /tmp/opencode/gate-m5n-tokens.txt  ("tokens: <generated ids>")
  /tmp/opencode/gate-llama.log        (llama-cli -no-cnv --simple-io: banner + prompt echo + generation)
  /tmp/opencode/gate-prompt.txt       (the shared prompt text)

EOS semantics: the m5n test program ignores EOS and writes a full --gen N tokens; llama-cli stops
at the first EOS. The fair comparison is therefore m5n's generation TRUNCATED at the first EOS id
against llama-cli's generation. If those are byte-identical, the GPU engine reproduces the CPU
reference's greedy tokens exactly (EOS handling is a test-harness difference, not an engine bug).
"""
import os, struct, subprocess, sys, difflib, re

PY = os.environ.get("M5N_PY", sys.executable)
TOK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "m5n_tok.py")
EOS = 2  # tekken eos (m5n_tok.py selftest: eos=2); llama-cli stops here
PROMPT = open(os.environ.get("GATE_PROMPT", "gate-prompt.txt")).read()

ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
def clean(s):
    return ANSI.sub("", s).replace("\r", "")

def decode(ids):
    if not ids:
        return ""
    r = subprocess.run([PY, TOK, "decode"],
                       input=b"".join(struct.pack("<i", t) for t in ids), capture_output=True)
    return r.stdout.decode("utf-8", "replace")

# --- m5n side ---
line = open("/tmp/opencode/gate-m5n-tokens.txt").read()
body = line.split(":", 1)[1].strip()
if body and not body[0].isdigit():
    body = body.split(":", 1)[1].strip()
ids = [int(x) for x in body.split()]
print(f"m5n generated {len(ids)} ids")
if not ids:
    print("GATE FAIL: m5n generated no tokens"); sys.exit(1)

m5n_full = decode(ids)
# truncate at first EOS (llama-cli stops here; m5n continued past it)
eos_idx = ids.index(EOS) if EOS in ids else len(ids)
m5n_trunc_ids = ids[:eos_idx]
m5n_trunc = decode(m5n_trunc_ids)
print(f"first EOS at id position {eos_idx} (of {len(ids)}); m5n continued {len(ids)-eos_idx} tokens past it")
print(f"\n--- m5n generation truncated at EOS ({len(m5n_trunc)} chars) ---\n{m5n_trunc!r}")

# --- llama.cpp side ---
raw = clean(open("/tmp/opencode/gate-llama.log", errors="replace").read())
if PROMPT in raw:
    llama_gen = raw.split(PROMPT, 1)[1]
    src = "prompt-split"
else:
    llama_gen = raw
    src = "full-output (prompt echo not found verbatim)"
# llama-completion renders the stop token as the hardcoded marker " [end of text]"
# (completion.cpp: the leading space is part of the marker, not a generated token) and the
# perf-stats log lines follow it; cut at the marker so only generated content remains.
MARKER = " [end of text]"
if MARKER in llama_gen:
    llama_gen = llama_gen.split(MARKER, 1)[0]
    src += " + marker-cut"
llama_gen = llama_gen.lstrip("\n").rstrip()
print(f"\n--- llama.cpp generation ({src}, {len(llama_gen)} chars) ---\n{llama_gen!r}")

# --- compare ---
a = m5n_trunc.rstrip()
b = llama_gen
if a == b:
    print(f"\nGATE PASS: m5n's greedy tokens are byte-identical to the llama.cpp CPU reference "
          f"({len(a)} chars, up to first EOS)")
    sys.exit(0)

# diagnose
print("\nGATE FAIL: outputs diverge")
k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
print(f"  first divergence at char {k} of {min(len(a),len(b))}:")
print(f"    m5n  : ...{a[max(0,k-30):k+30]!r}...")
print(f"    llama: ...{b[max(0,k-30):k+30]!r}...")
sm = difflib.SequenceMatcher(None, a, b)
n = 0
for tag, i1, i2, j1, j2 in sm.get_opcodes():
    if tag != "equal":
        print(f"  {tag}: m5n[{i1}:{i2}]={a[i1:i2]!r}  llama[{j1}:{j2}]={b[j1:j2]!r}")
        n += 1
        if n >= 6: break
sys.exit(1)