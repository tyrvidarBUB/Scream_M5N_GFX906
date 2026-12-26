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