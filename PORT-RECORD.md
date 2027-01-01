# Port record — engine-m5n on gfx906 (MI50 16 GB + Radeon VII)

## What engine-m5n is

`engine-m5n` from [`Megla123/Scream-P100`](https://github.com/Megla123/Scream-P100) runs
**NemoChonk-Nano-95B-A7B-Preview** ("Mistral 5 Nano": 95B-total / 7B-active MoE, MXFP4 experts)
on two 16 GB cards. Written from scratch for two Tesla P100 (sm_60); not a Strata fork; the
model's math follows llama.cpp's. Single translation unit (`m5n.cu`, ~16.7k lines with
`gguf_min.*` + `q4e_serve.*`). Notable design: expert slots live in VRAM and are re-slotted as
the conversation grows (a short conversation keeps ~55 % of experts resident regardless of
`-c`; K/V rows move to RAM past 128k, expert residency stays flat); chunked FP16 prompt reads
with layer-grouped exchange; conversations park in RAM and resume; optional mmproj vision;
optional MTP draft head.

## Prior art (checked before building)

- Upstream `Megla123/Scream-P100` @ `dcf333f` (2026-12-25): engine-m5n exists, P100-only.
- [`Code-of-the-Geeks/scream-mi50`](https://github.com/Code-of-the-Geeks/scream-mi50) gfx906
  branch @ `f445e62` (2026-12-17): ports the MoE siblings to gfx906 **but predates
  engine-m5n** — no engine-m5n there. Its `src/gfx906/` shim is the foundation of this port.
- Conclusion: the gfx906 port of engine-m5n did not exist; we built it on top of the fork's
  shim. Credit split in [NOTICE.md](NOTICE.md).

## Surface scan (port checklist)

- **No** inline PTX, no `mma`/`wmma` (gfx906 has no MFMA), no `cp.async`, no `__dp4a`, no
  `__CUDA_ARCH__` gating.
- 52 `__shfl_xor_sync` (all xor widths 1–2, wave64-safe), 24 `__ballot_sync`, 4 `__shfl_up_sync`,
  5 `__shfl_sync` — all covered by the fork's shim (width-32 semantics on wave64).
- Half types: `half2` 207 / `__half2` 149 / `__half` 121 / bare `half`+`half2` 76 → two-line
  `m5n_extra.h` (`using half = __half; using half2 = __half2;`). `__hfma2` 17 / `__hadd2` 13
  map to native `v_pk_fma_f16`.
- cuBLAS: `cublasSgemm` ×12, `cublasHgemm` ×2, handle/create/setstream — shim-covered except
  the hgemm signature (below).
- CUDA graphs: capture/instantiate/launch/destroy — shim-covered.
- Dynamic shared memory: max 48 KiB (engine self-guards >49152 with a fallback), fixed 36 KiB —
  inside gfx906's 64 KB LDS, no opt-in needed.
- P2P: probe + enable — shim-covered. **This box has no P2P** (the two cards share a PLX
  PEX 8747 Gen3 x16 uplink), so the engine's self-probe falls back to mapped host memory
  (`M5N_XCHG=host`): cards exchange through host RAM at ~1.1 GB/s. Same path the engine-mg
  gfx906 port uses.

## Shim additions (five, ours; everything else is the fork's)

1. `cublas_v2.h`: `cublasHgemm` → inline bridge to `fnx_hgemm`. m5n passes `&one`/`&zero`
   (14 args — matches **hipblasHgemm**'s signature; CUDA's `cublasHgemm` takes no alpha/beta),
   and `hipblasHalf` is a distinct `unsigned short` typedef → bridge through `void*` (bit-exact,
   both 16-bit half storage). Used only by the FP16-read opt-in path.
2. `gfx906_compat.h`: `cudaDeviceDisablePeerAccess` → 1-arg hip form.
3. `gfx906_compat.h`: `cudaErrorPeerAccessNotEnabled` → hip enum.
4. `gfx906_compat.h`: `cudaEventRecordWithFlags` + `cudaEventRecordExternal` → hip
   (`hipEventRecordExternal = 0x01`); needed by graph-capture external-event nodes.
5. `gfx906_compat.h`: `cudaGetErrorName` → `hipGetErrorName`.

## Platform fixes found on gfx906 (ours)

- **Host-staging race in the peer-copy path**: `hipMemcpyPeerAsync` with host-staged buffers
  raced under load; normalized to explicit host staging with the exchange path (`M5N_XCHG=host`),
  which is also what the no-P2P probe selects.
- **Disable-peer normalization**: the shim's peer-disable took two args (CUDA shape); hip takes
  one — mismatch surfaced as a silent no-op during peer probing.
- **hgemm bridge** (above): the only cuBLAS call whose signature diverges between CUDA and
  hipBLAS in a way the shim's forwarder did not cover.
- **Event flags**: graph capture records external events with flags; the hip equivalent needed
  an explicit mapping (addition 4).

## Build

`build-m5n-gfx906.sh`: TheRock ROCm 10.0 (`core-10.0`),
`hipcc -x hip --offload-arch=gfx906 -std=c++17 -O3 -fno-fast-math -ffp-contract=fast -w
-DNDEBUG -DM5N_ARCH=60`, shim + `m5n_extra.h` force-included, links
`-lhipblas -lamdhip64 -lpthread -ldl`.
Runtime needs `ROCBLAS_TENSILE_LIBPATH` pointed at the core's rocblas library (chunk path).

## Tuning findings (gfx906 inverts several P100-era defaults)

Measured 2026-12-25, MI50 16 GB + Radeon VII, 512-token decode / 4.6k and 32k reads:

- `M5N_GRAPHS=0` **+13.5 %** — the P100 graph win inverts: 37 graph replays/token meet ROCm's
  heavier `hipGraphLaunch`. Dominates; subsumes the rest.
- `M5N_LDPAR=0` +11.8 %, `M5N_ROUTER2=0` +7.6 %, mirror off +7.4 % — each a P100-era default
  that loses on gfx906.
- Read: `M5N_HG3=0` +4.1 % **bit-identical** (safe); `M5N_HG=0` +7.0 % (single FP16 chain,
  diverges ~7 tokens in 512 — opt-in).
- `M5N_CHUNK=8192` **+6 %** at 32k, **output-invariant** (byte-identical tokens vs 4096) —
  adopted in the server config.
- Chunk grouping is critical: `M5N_LM=1` −33 % at 32k (LM=6 amortizes the PCIe re-copies).
- **MTP/spec-decode verified LOSS** on gfx906: head-skipped 103.8 vs k1 99.3 / k2 97.2 /
  k4 97.5 tok/s — small-M verify never amortizes (same lesson as the Strata MTP head).
  Keep `M5N_MTP=0`.

Shipped config: `M5N_GRAPHS=0 M5N_LDPAR=0 M5N_ROUTER2=0 M5N_MTP=0 M5N_HG3=0 M5N_CHUNK=8192`
(+ `M5N_PF_HALF=1`).

## v3 rebase → KOFF2 (2026-12-31 → 2027-01-01)

**Rebase.** `src/` rebased from upstream `5d92a63` (the v2 base) to Scream-P100 HEAD `4a598d5`
(67 commits ahead) + open PR #138 (`m5n-cpu-avx2`: AVX2 `M5N_CPU` expert path, no-P2P latent inbox,
`k_gwr` gating). The gfx906 shim needed 5 portability fixes — notably a `__CUDACC__` shim defined
*after* the hip includes (the device TU takes minutes; host objects keep plain `inline`). Clean
build, 0 errors. Output `build-gfx906-v3/`; the v2 build is kept for rollback.

**The rebase's new kernels regress gfx906 — twice over.** With upstream's defaults (new P100-tuned
kernels on), v3 decoded **40.9 vs v2's 108.7 tok/s (−2.66×)** and **deadlocked on the 32k read**.
Two probes split this into two independent bugs:

1. **The regression was the kernels, not the rebase.** v3 with all new kernels off
   (`M5N_GDPS/GWR/SJ/RT4/AMT/MVP/LC=0`, "KOFF") decoded **+4.2 %** over v2 (113.9 vs 109.3 tok/s),
   byte-identical. The 67-commit rebase is a win once the P100 kernels are disabled. (`M5N_LOOKUP=0`
   vs `3` was a no-op; the PR #138 `M5N_CPU=5` arm never activated — it needs `M5N_DNCOL=1` — so the
   CPU-expert path is untested here and stays off.)

2. **The 32k hang was a second, deeper bug: the new batched attention (ATW).** v3-KOFF still hung on
   the 32k read (prefill completed at 1632 tok/s, first token out, then wedged). Code analysis + an
   instrumented reproduce pinned it: the hang is in v3's **new batched attention**, the only path
   gated on `ctx ≥ 4·ITOP (8192)` — which is why every gate/bench ≤8k passed and 32k wedged. At 32k,
   `n1 ≈ 32k > 16384` → `topk_lists` takes its new `k_samp_T` sampling chain, and `attn_win` runs the
   `k_atw_v` volatile-counter spin-wait kernels. **Mechanism capture mid-hang:** GPU[1] 100 % +
   GPU[2] 100 % (both cards pinned), host 299 % CPU, threads in `kfd_wait_on_events` — a
   **device-side kernel spin** (distinct from the kernels-ON host-side deadlock: host 202 % / GPU
   *idle*). **Fix `M5N_ATW=0`** → `atw_on()`/`atw_ok()` false → the code uses `topk_list` (the old
   non-`_T` sampling) + `k_attn_scl` — the complete proven v2 attention path. This defuses the whole
   `ctx ≥ 8192` hang class (the server serves 256k).

**v3-KOFF2 = KOFF + `M5N_ATW=0 M5N_ATS=0` — verified, all gates PASS** (`tools/diag-v3-32k-hang.sh`):
32k completes (38 s, 101 tok/s), 32k output byte-identical to v2, decode **+4.5 %** (113.6/113.4 vs
108.6/108.4), gate-64 byte-identical. The win fully survives ATW=0 (it's the rebase's, not ATW's).

**Shipped config (KOFF2):** the v2 tuned pins (`M5N_GRAPHS=0 M5N_LDPAR=0 M5N_ROUTER2=0 M5N_MTP=0
M5N_HG3=0 M5N_CHUNK=8192 M5N_LOOKUP=0 M5N_MVS=5 M5N_JOIN=0 M5N_PF_HALF=1`) **plus**
`M5N_GDPS=0 M5N_GWR=0 M5N_SJ=0 M5N_RT4=0 M5N_AMT=0 M5N_MVP=0 M5N_LC=0 M5N_ATW=0 M5N_ATS=0`.

**Quantization parity — MXFP4 vs UD-Q4_K_XL: no change on this engine.** The same engine runs the
unsloth UD-Q4_K_XL file (MXFP4 experts + Q8_0 dense) identically to the ggml-org MXFP4 file — decode
−0.2 %, read +0.5–1.0 %, expert hit rate identical (A/B table in [BENCHMARKS.md](BENCHMARKS.md)).
The expert path hardcodes the MXFP4 17-byte block layout (both files: 56/56 MXFP4 experts); dense
loads via Q8_0+F32 in both. Of six unsloth quants, only UD-Q4_K_XL / UD-Q8_K_XL match the layout.

**Remaining-knob sweep — null; KOFF2 is optimal.** The other v3 defaults were gfx906-swept
(`M5N_XSEP=0 / HEXP_OWN=0 / COLD=0 / UPSH=1 / DNSH=1`, baseline = KOFF2, drift-bracketed
113.8 / 114.0 tok/s): every one landed inside the ~0.25 % noise band, token-identical — there is no
second win hiding in the knobs. **`M5N_W1=1` hangs** on gfx906 (a device-side spin at ctx 2048, the
same signature as ATW) — keep it at its `0` default.

## Correctness gate

Greedy output **byte-identical** to a llama.cpp CPU reference (commit `525dba5`,
`llama-completion -no-cnv`, temp 0): 45 content tokens / 110 chars up to first EOS, 62-token
prompt exact. Two methodology traps worth recording:

1. `llama-cli` auto-enables conversation mode / chat template for chat models and the
   `-no-cnv` / template-off flags are completion-example-only — the reference must be
   `llama-completion -no-cnv`.
2. m5n ignores EOS (writes the full `--gen N`); the reference stops at it and prints
   `" [end of text]"` (leading space is part of the marker) — fair compare is m5n truncated at
   first EOS vs the reference before the marker.

Gate artifacts and scripts: `tools/gate-test.sh`, `tools/gate-compare.py`.

## Operational notes

- Governor on this box is `schedutil` (no sudo to set performance); the engine ran fine —
  upstream README warns powersave floors cost ~14 %, which we did not observe here.
- RAM floor: ~52 GB pinned expert pool vs 94 GB available on the bench box; memlock unlimited.
- Server mode (`serve/`): OpenAI-compatible, one conversation at a time (others park in RAM),
  prompt-cache reuse across turns, tool calls, streamed `reasoning_content` for the thinking
  model. Readiness must be polled on `/health`, not `/v1/models` (the latter answers 200
  mid-load).