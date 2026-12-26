# What is whose

| Part | Origin | License |
|---|---|---|
| Engine sources (`src/m5n.cu`, `src/gguf_min.*`, `src/q4e_serve.*`) | [`Megla123/Scream-P100`](https://github.com/Megla123/Scream-P100) @ `dcf333f`, `engine-m5n` — "written from scratch for two Tesla P100 16 GB (sm_60). Not a Strata fork; the model's math follows llama.cpp's" | MIT, [third_party notices](NOTICE.md) |
| `src/gfx906/` HIP shim | [`Code-of-the-Geeks/scream-mi50`](https://github.com/Code-of-the-Geeks/scream-mi50), gfx906 branch @ `f445e62` (2026-12-17) — predates engine-m5n upstream, so the gfx906 port of engine-m5n is ours; the shim underneath it is theirs | MIT |
| Five shim additions (`cublas_v2.h` hgemm bridge, `gfx906_compat.h` peer/event/error mappings), platform fixes, tuning, `tools/`, this repo's docs | us (this repo) | MIT |
| `serve/m5n_server.py`, `serve/run_server.sh` | upstream `Megla123/Scream-P100` `serve/` scan (OpenAI-compatible server), unmodified except scrubbing | MIT |
| Correctness gate reference | [llama.cpp](https://github.com/ggml-org/llama.cpp) commit `525dba5`, CPU build (`llama-completion -no-cnv`) | MIT, ggml authors |
| Tokenizer bridge `tools/m5n_tok.py` | us — the GGUF's built-in ggml BPE (tekken-num3, vocab 262144) | MIT |
| Toolchain | TheRock ROCm 10.0 (`core-10.0`), `hipcc -x hip --offload-arch=gfx906` | MIT (ROCm) |

Upstream community reports referenced for context (their hardware, their numbers, credited to
them in [`BENCHMARKS.md`](BENCHMARKS.md)): Titan Xp 12 GB (dexmac221, Scream-P100 issue #81),
Tesla P40 24 GB (spamferkel, issue #81), two P100 without P2P on a Dell R740 (propane865,
pull #78).