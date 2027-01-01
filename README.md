# Scream engine-m5n on gfx906 — NemoChonk-Nano-95B-A7B on MI50 16 GB + Radeon VII

A port of [`Megla123/Scream-P100`](https://github.com/Megla123/Scream-P100)'s **engine-m5n**
(the 95B-total / 7B-active MoE engine for NemoChonk-Nano-95B-A7B-Preview, "Mistral 5 Nano",
written for Tesla P100 / CUDA sm_60) to **HIP / gfx906**, running on one **Instinct MI50**
(16 GB, `0d:00.0`) + one **Radeon VII** (16 GB, `08:00.0`). No upstream project carried
engine-m5n on AMD: [`Code-of-the-Geeks/scream-mi50`](https://github.com/Code-of-the-Geeks/scream-mi50)
ports the MoE siblings to gfx906 but **predates engine-m5n** — its shim is the foundation here,
the port itself is ours (credit split: [NOTICE.md](NOTICE.md)).

**Result:** decode **104.8 tok/s** cool-down-gated (the P100-era graph default *inverts* on
gfx906, +13.5 % with graphs off), reads **960 / 1684 / 1661 tok/s at 4k / 32k / 128k**
(chunk 8192, output-invariant; 128k = first KVGROW validation past 32k), **256k context served**
on two 16 GB cards with expert slots re-slotted as the conversation grows. Greedy output
**byte-identical to a llama.cpp CPU reference** (the strict port gate). MTP/spec-decode verified
a **loss** on gfx906 and stays off.
Details: [`BENCHMARKS.md`](BENCHMARKS.md); port story, shim deltas and tuning:
[`PORT-RECORD.md`](PORT-RECORD.md).

**v3-KOFF2 update (2027-01-01):** a rebase onto upstream HEAD `4a598d5` + PR #138, shipping with
the new P100-tuned kernels *and* the new batched attention disabled (**KOFF2**: kernels
`M5N_GDPS/GWR/SJ/RT4/AMT/MVP/LC=0` + `M5N_ATW/ATS=0`), decodes **+4.5 %** over v2 (**~113 tok/s**)
— byte-identical output — and fixes a 32k-context hang (a device-side spin in the new ATW kernels;
`M5N_ATW=0` falls back to the proven attention path, defusing the whole `ctx ≥ 8192` class). The
engine also runs the unsloth **UD-Q4_K_XL** file identically to the ggml-org MXFP4 file (**no
change** on this engine — decode −0.2 %, read +0.5–1.0 %). Details:
[`BENCHMARKS.md`](BENCHMARKS.md), [`PORT-RECORD.md`](PORT-RECORD.md).

## What engine-m5n is

NemoChonk-Nano-95B-A7B-Preview (95B total / 7B active MoE, MXFP4 experts, 1M trained context)
on two 16 GB cards: expert slots live in VRAM and are re-slotted as the conversation grows —
a short conversation keeps ~55 % of experts resident whatever `-c` says, K/V rows move to RAM
past 128k while expert residency stays flat (~48 %). Chunked FP16 prompt reads with
layer-grouped cross-card exchange, conversations park in RAM and resume byte-identically,
optional mmproj vision, optional MTP draft head. Upstream reference on 2× Tesla P100 @125 W:
decode ~104 tok/s (code), reads 1,100–1,540 tok/s, context to 1M.

## Hardware

Intel Xeon E5-2697 v4 (18c/36t, AVX2), ~126 GB DDR4 ECC; **Radeon VII** (16 GB HBM2,
PCI `1002:66af`) + **Instinct MI50** (16 GB HBM2, PCI `1002:66a1`), both gfx906, sharing a
PLX PEX 8747 Gen3 x16 uplink — **no P2P**, so the engine exchanges through mapped host memory
(~1.1 GB/s card-to-card). A third MI50 32 GB runs production serving and is never addressed.

## Quick start

```sh
bash build-m5n-gfx906.sh                      # TheRock ROCm 10.0, -x hip --offload-arch=gfx906 (v3 → build-gfx906-v3/)
export ROCBLAS_TENSILE_LIBPATH=<rocm-core>/lib/rocblas/library
export HIP_VISIBLE_DEVICES=<mi50-16>,<vii>
# tuned config (the shipped v3-KOFF2 defaults):
export M5N_GRAPHS=0 M5N_LDPAR=0 M5N_ROUTER2=0 M5N_MTP=0 M5N_HG3=0 M5N_CHUNK=8192 M5N_PF_HALF=1 \
       M5N_LOOKUP=0 M5N_MVS=5 M5N_JOIN=0 \
       M5N_GDPS=0 M5N_GWR=0 M5N_SJ=0 M5N_RT4=0 M5N_AMT=0 M5N_MVP=0 M5N_LC=0 M5N_ATW=0 M5N_ATS=0
./build-gfx906-v3/m5n-gfx906 --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
    --tokens prompt.bin --gen 512 --ctx 4096          # prompt.bin = raw int32-LE ids
# or the OpenAI-compatible server:
bash serve/run_server.sh --model …gguf --alias nemo --host 127.0.0.1 --port <free> -c 256k
```

Tokenizer bridge for text prompts: `tools/m5n_tok.py` (the GGUF's built-in tekken-num3 BPE,
vocab 262144, bos 1 / eos 2). Correctness gate: `tools/gate-test.sh` + `tools/gate-compare.py`
against a llama.cpp CPU build.

## Reading order

1. [`BENCHMARKS.md`](BENCHMARKS.md) — the numbers, methodology, and community comparisons.
2. [`PORT-RECORD.md`](PORT-RECORD.md) — surface scan, the five shim additions, platform fixes,
   tuning findings (why the P100 defaults invert here), gate methodology.
3. [`NOTICE.md`](NOTICE.md) — what is whose, license by part.