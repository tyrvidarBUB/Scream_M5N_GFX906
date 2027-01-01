#!/bin/bash
# build-m5n-gfx906.sh: engine-m5n (Mistral 5 Nano / NemoChonk-Nano-95B-A7B, two-card split) for gfx906
# (MI50 16 GB + Radeon VII).
# v3 (2026-12-31): rebased src/ from upstream 5d92a63 -> 4a598d5 (HEAD) + PR #138 (AVX2 M5N_CPU + no-P2P
# latent inbox + k_gwr gating). Picks up the 404-Engine writing kernels (m5n_wr4.cuh, +11% decode), the
# processors'-experts path (m5n_cpu.*, +14-24% on AVX2 no-P2P), joined launches (GDPS/GWR/SJ), window
# attention-at-once (ATW/ATS), M5N_COLD eviction, M5N_HEXP_OWN. Output: build-gfx906-v3/. The v2 build
# directory is kept untouched for rollback. CUDA -> HIP through the shim (src/gfx906/gfx906_compat.h,
# force-included; forwarders cuda_runtime.h / cuda_fp16.h / cublas_v2.h / cuda_profiler_api.h beside it)
# + the port-local m5n_extra.h (half/half2 aliases). Toolchain: TheRock ROCm 10.0 core
# (<rocm-core>; override with ROCM=).
# cuBLAS -> hipBLAS/rocBLAS (the chunk-read path's SGEMM/Hgemm; the fork's cublas_v2.h forwarder + one added
# cublasHgemm line). No sassfix (NVIDIA register banks only; M5N_SASSFIX is a build.sh-time step, dropped).
# Upstream build.sh's 30 GiB RAM guard is nvcc-specific and dropped; hipcc's m5n.cu needs ~3-4 GB.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROCM=${ROCM:-$HOME/ai/rocm-gfx906/root/opt/rocm/core-10.0}
HIPCC=${HIPCC:-$ROCM/bin/hipcc}
B=${B:-$HERE/build-gfx906-v3}
S=$HERE/src
[ -x "$HIPCC" ] || { echo "no $HIPCC (ROCM= override)"; exit 1; }
mkdir -p "$B"
# -ffp-contract=fast mirrors nvcc's default fmad (the HFMA2 chains m5n relies on); no -ffast-math (bit-repro sums).
# -DM5N_ARCH=60: the engine's "built for sm_60-class" marker — gates the FP16-read default (M5N_PF_HALF=auto);
# gfx906 has native v_pk_fma_f16, so FP16 read stays on by default; M5N_PF_HALF=0 forces FP32.
FLAGS="-x hip --offload-arch=gfx906 -std=c++17 -O3 -fno-fast-math -ffp-contract=fast -w -DNDEBUG -DM5N_ARCH=60 \
       -I$S/gfx906 -I$S -include $S/gfx906/gfx906_compat.h -include $S/gfx906/m5n_extra.h"
echo "== host objects"
"$HIPCC" -std=c++17 -O3 -DNDEBUG -I"$S" -I"$S/gfx906" -c "$S/gguf_min.cpp" -o "$B/gguf_min.o"
"$HIPCC" -std=c++17 -O3 -DNDEBUG -I"$S" -I"$S/gfx906" -c "$S/q4e_serve.cpp" -o "$B/q4e_serve.o"
# m5n_cpu.cpp (M5N_CPU: the processors compute the expert halves the cards miss) is plain host C++ with
# AVX intrinsics behind target attributes — compiled with g++, NOT hipcc. This box is AVX2-only (no
# AVX-512), so -DM5N_AVX2 selects the AVX2 kernels (upstream PR #138); the engine still probes the CPU
# at runtime and sends the experts over PCIe if the path is unavailable. Same bits either way.
echo "== cpu-expert object (m5n_cpu.cpp, AVX2 per PR #138)"
g++-13 -O3 -std=c++17 -Wall -DM5N_AVX2 -I"$S" -c "$S/m5n_cpu.cpp" -o "$B/m5n_cpu.o"
echo "== device object (m5n.cu, the whole engine — single TU, minutes)"
"$HIPCC" $FLAGS -c "$S/m5n.cu" -o "$B/m5n.o"
echo "== link"
"$HIPCC" --offload-arch=gfx906 "$B"/*.o -L"$ROCM/lib" -Wl,-rpath,"$ROCM/lib" -lhipblas -lamdhip64 -lpthread -ldl -o "$B/m5n-gfx906"
peers=$(nm -D --undefined-only "$B/m5n-gfx906" | grep -i peer || true)
[ -z "$peers" ] || echo "note: peer-access symbols present (runtime-gated; the engine self-probes and falls back to mapped host memory — M5N_XCHG=host forces it)"
echo "== built $B/m5n-gfx906"; sha256sum "$B/m5n-gfx906"