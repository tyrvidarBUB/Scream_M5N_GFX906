# Benchmarks — engine-m5n on gfx906 (MI50 16 GB + Radeon VII)

Box: Intel Xeon E5-2697 v4 (18c/36t, AVX2), ~126 GB DDR4 ECC; **Radeon VII** (16 GB HBM2,
PCI `1002:66af`, 250 W cap) + **Instinct MI50** (16 GB HBM2, PCI `1002:66a1`), both gfx906,
sharing a PLX PEX 8747 Gen3 x16 uplink — **no P2P between the run cards**, so the engine
exchanges through mapped host memory (~1.1 GB/s card-to-card, auto-selected by its P2P probe).
A third MI50 32 GB runs production serving and is never addressed.

Model: `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (95B total / 7B active MoE, MXFP4 experts,
53,382,640,032 B), loaded unpatched. Engine: this repo, `m5n-gfx906` sha256
`93fd8e3bf0e75e8c…` (2,820,072 B), TheRock ROCm 10.0 `core-10.0`.

Shipped config: `M5N_GRAPHS=0 M5N_LDPAR=0 M5N_ROUTER2=0 M5N_MTP=0 M5N_HG3=0 M5N_CHUNK=8192
M5N_PF_HALF=1`; `M5N_XCHG=host` (auto: no P2P).

## Methodology

- Measurement is the engine's own accounting: `prompt of N tokens in chunks of C in T s
  (R tok/s)` for reads, `N tokens written in T s = X tok/s` for decode. Prompts are raw
  int32-LE ids; the read-curve prompts are slices/tiles of one real 32,417-id prompt
  (content preserved, not random).
- Two passes on 2026-12-26 (same day, same session): an **exploration pass** (full curve,
  back-to-back runs) and a **cool-down pass** for the headline numbers, per the house protocol
  (GPU idle + 60 s + junction ≤ 40 °C before timed runs; headline = mean of three).
- Repeated runs within a pass agreed to ~1–2 %; treat cross-pass comparisons as ±3 %.
- Governor on the box is `schedutil` (no privileges to pin performance); upstream warns
  powersave floors cost ~14 % — not observed here.

## Headline (cool-down pass, 2026-12-26)

| metric | runs | mean |
|---|---|---|
| decode, tg512 @ 1k prompt | 104.84 / 104.71 / 104.73 | **104.8 tok/s** |
| read, 4,096 ids | 962.1 / 959.2 / 959.0 | **960.1 tok/s** |
| read, 32,417 ids | 1685.0 / 1684.8 / 1683.4 | **1684.4 tok/s** |
| read, 129,668 ids | 1681.6 / 1640.4 | **1661.0 tok/s** |

Cool-down gate: junction 65 → 41 °C idle, 31/28 °C at run start; 64/66 °C at end (watchdog 85 —
no throttle). Package power sensors report N/A on both cards, so temps only. The cool-down 128k
mean (1661) beats the hot exploration pass (1612.7): back-to-back runs cost ~3 % at the longest
prompt. Decode spread across three runs: ±0.06 %.

## v3-KOFF2 update — +4.5 % decode, 32k-context hang fixed (2027-01-01)

The engine was rebased onto upstream Scream-P100 HEAD `4a598d5` + PR #138 (AVX2 CPU-expert path).
The rebase's new P100-tuned kernels (RT4/AMT/GDPS/GWR/SJ/MVP/LC, on by default) are a severe gfx906
regression (decode 40.9 vs 108.7 tok/s) **and** the new batched attention (ATW/ATS) hangs at
context ≥ 8192. With those kernels off — **"KOFF2"**: `M5N_GDPS/GWR/SJ/RT4/AMT/MVP/LC/ATW/ATS=0` —
v3 keeps the rebase's wins and is **byte-identical to v2** (gate-64 + 32k-read + 512-token bench
parity). Measured on the UD-Q4_K_XL file (see the quant-parity note below), 2 alternating runs:

| metric (decode 512 @1k prompt) | v2 | v3-KOFF2 | Δ |
|---|---:|---:|---:|
| decode tok/s | 108.6 / 108.4 | 113.6 / 113.4 | **+4.5 %** |
| 32k read @32 gen | completes | completes (38 s, 101 tok/s) | hang fixed |
| expert hit rate | 99.4 % | 99.4 % | — |

The 32k hang was a **device-side spin** in the new ATW attention kernels (both cards pinned at 100 %
GPU use, host blocked in `kfd_wait_on_events`); `M5N_ATW=0` falls back to the proven pre-rebase
attention path, defusing the whole context ≥ 8192 hang class. Methodology + scripts:
[PORT-RECORD.md](PORT-RECORD.md), `tools/diag-v3-32k-hang.sh`.

## Quantization parity — MXFP4 vs UD-Q4_K_XL: no change on this engine

Production serves the unsloth **UD-Q4_K_XL** file (2 shards: MXFP4 experts + Q8_0 dense). A/B against
the ggml-org **MXFP4** file on the same engine + config (v2, tuned, `M5N_MTP=0`; fixed 1k/4k/32k
prompts; old first, new second; cards idle/cool) — **the results are the same; the quant swap changes
nothing on this engine**:

| probe | MXFP4 | UD-Q4_K_XL | Δ |
|---|---:|---:|---:|
| decode 512 tok @1k prompt | 109.75 tok/s | 109.51 tok/s | −0.2 % |
| read 4k @32 gen | 1051.6 tok/s | 1061.6 tok/s | +1.0 % |
| read 32k @32 gen | 1626.5 tok/s | 1634.9 tok/s | +0.5 % |
| expert hit rate (decode) | 99.4 % | 99.4 % | — |

Why: engine-m5n's expert path hardcodes the MXFP4 17-byte block layout (no quant dispatch), and both
files carry 56/56 MXFP4 experts; dense weights load through the Q8_0+F32 path in both. Of the six
unsloth quants tested, only **UD-Q4_K_XL** and **UD-Q8_K_XL** match the required layout (all 1,048
tensor names/shapes/metadata identical to the MXFP4 file); UD-Q3_K_XL / UD-IQ3_XXS / UD-Q2_K_XL /
UD-IQ2_XXS fail (mixed non-MXFP4 experts and/or Q4_K/Q5_K/Q6_K dense). So the v3-KOFF2 numbers above
(UD-Q4_K_XL) are directly comparable to the MXFP4-era headline.

## Exploration pass — read curve (tuned config)

| prompt ids | read tok/s | expert residency |
|---|---|---|
| 1,024 | 385.5 | 94.4 % hits |
| 4,096 | 958.7 | 90.5 % |
| 8,192 | 1,260.2 | 91.3 % |
| 16,384 | 1,480.7 | 90.1 % |
| 32,417 | 1,677.4 | 89.1 % |
| 64,834 | **1,732.8** (peak) | 88.8 % |
| 129,668 | 1,612.7 | 87.6 % |

Read rate rises with length: the chunked FP16 reader amortizes its per-chunk setup and the
PCIe re-copies over more chunks (LM=6 layer grouping). At 32k the tuned config beats the
4.6k-era numbers (932–970) because grouping amortizes better at longer prompts. The mild dip
at 128k (−7 % vs the 64k peak) is the first sign of context-growth pressure: K/V rows and
expert re-slotting start competing with the read path as the conversation approaches the
128k RAM-spill boundary. 128k reads are validated end-to-end on two 16 GB cards — this is
the KVGROW path working, previously untested past 32k.

## Decode: tuned vs engine defaults (exploration pass)

| config | decode tok/s | note |
|---|---|---|
| engine defaults (P100-era) | 89.5 | graphs on; 1k prompt read "one at a time" (86.8 tok/s) |
| tuned (`GRAPHS=0 …`) | 105.0 | **+17 % this pass** (+13.5 % in the knob sweep: 91.0 → 103.8) |

Knob sweep (18 configs + 7 combos, same day): `M5N_GRAPHS=0` dominates (+13.5 %; 37 graph
replays/token meet ROCm's heavier `hipGraphLaunch` — the P100 graph win inverts on gfx906);
`M5N_LDPAR=0` +11.8 %, `M5N_ROUTER2=0` +7.6 %, mirror off +7.4 %. `GRAPHS=0` subsumes the rest.

## Read knobs (4.6k and 32k sweeps)

| knob | effect | verdict |
|---|---|---|
| `M5N_HG3=0` | +4.1 %, **bit-identical output** | safe win, shipped |
| `M5N_HG=0` | +7.0 %, single FP16 chain, diverges ~7 tok / 512 | opt-in only |
| `M5N_CHUNK=8192` (32k) | +6 % (1587.7 → 1681.7), **output-invariant** (byte-identical tokens vs 4096) | shipped |
| `M5N_LM=1` (32k) | −33 % | grouping is critical; keep LM=6 |
| `M5N_LM_PIPE=0` / `M5N_LM_PF=0` (32k) | −8 % / −3 % | keep on |
| `M5N_CHUNK=2048` (32k) | −12 % | keep 8192 |

## MTP / speculative decode: verified loss

Head-skipped 103.8 vs k1 99.3 / k2 97.2 / k4 97.5 tok/s — small-M verify never amortizes on
gfx906 (same lesson as the Strata MTP head, KB §5.20). `M5N_MTP=0` shipped.

## Correctness gate

Greedy output **byte-identical** to llama.cpp CPU (`525dba5`, `llama-completion -no-cnv`,
temp 0): 45 content tokens / 110 chars up to first EOS; 62-token prompt exact. Methodology
traps (chat-template auto-enable in llama-cli; EOS handling differences) in
[PORT-RECORD.md](PORT-RECORD.md). Scripts: `tools/gate-test.sh`, `tools/gate-compare.py`.

## Server mode

OpenAI-compatible server (`serve/`): smoke-tested non-streamed + streamed turns, tool calls,
prompt-cache reuse; decode 100–109 tok/s in server mode. One conversation at a time (others
park in RAM); readiness on `/health`, not `/v1/models`.

## Community comparisons (their hardware, their numbers — credited)

| setup | decode | read | source |
|---|---|---|---|
| 2× Tesla P100 16 GB @125 W (upstream reference) | ~104 tok/s (code) | 1,100–1,540 tok/s | Megla123/Scream-P100 README |
| 2× P100, no P2P (Dell R740) | — | 775 → 764 tok/s host-staged | propane865, Scream-P100 PR #78 |
| 2× Titan Xp 12 GB / 2× Tesla P40 24 GB | — | — | dexmac221 / spamferkel, Scream-P100 issue #81 |
| **this port: MI50 16 GB + Radeon VII, no P2P** | **104.8 tok/s** | **1684 @32k / 1661 @128k** | this repo |

The gfx906 pair lands at the P100 reference's decode with a slower interconnect (host-staged
exchange at ~1.1 GB/s vs P2P on the P100 pair) — the chunked reader's host staging is the
floor, and longer prompts amortize it (read rate *rises* with length, unlike the P100 P2P path).
Sibling port on the same cards for a different model: [`Scream_MG_GFX906`](https://github.com/tyrvidarBUB/Scream_MG_GFX906)
(engine-mg, Muse Glimmer 30B dense).

## Reproduce

```sh
bash build-m5n-gfx906.sh
export ROCBLAS_TENSILE_LIBPATH=<rocm-core>/lib/rocblas/library HIP_VISIBLE_DEVICES=<a>,<b>
export M5N_GRAPHS=0 M5N_LDPAR=0 M5N_ROUTER2=0 M5N_MTP=0 M5N_HG3=0 M5N_CHUNK=8192 M5N_PF_HALF=1
./build-gfx906/m5n-gfx906 --model NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
    --tokens prompt.bin --gen 512 --ctx 2048        # decode
./build-gfx906/m5n-gfx906 --model … --tokens prompt.bin --gen 32 --ctx <ids+1024>   # read
```