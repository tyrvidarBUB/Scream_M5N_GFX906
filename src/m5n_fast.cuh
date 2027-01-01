// m5n_fast.cuh (30 Dec 2026): silu and 1 / max(|x|, eps) without branches. nvcc makes a / b, sqrtf and 1 / x with a check and a jump to a slow path each, so several of them in a row run one behind the other
// (113 clocks each); written out they run side by side. The same steps as its fast path, so the same bits wherever that is taken; bench/mb_exact.cu compares them for every float there is.
#pragma once
namespace m5n {
// gfx906 port (2026-12-31): rcp_a/rsq_a use AMD's hardware approximate reciprocal / rsqrt
// (v_rcp_f32 / v_rsq_f32) — the direct analogs of NVIDIA's rcp.approx.ftz.f32 / rsqrt.approx.ftz.f32.
// silu_q and inv_norm are kept IEEE-exact here — x/(1+exp(-x)) and 1/fmaxf(sqrtf(s),1e-6f) — because the
// pre-rebase gfx906 build (and the llama.cpp CPU reference the §2.11 gate compares against) compute SiLU
// with clang's correctly-rounded division (v_div_fmas+v_rcp_e32+fixup) and the norm with v_sqrt+v_div.
// Upstream's approximate rcp+Newton path reproduces *nvcc's* P100 fast path, which is NOT bit-identical
// to clang's on gfx906; the exact forms keep the rebased engine bit-compatible with the v2 build. rcp_a /
// rsq_a stay available (AMD equivalents) for any caller that wants the approximate form.
__device__ __forceinline__ float rcp_a(float x) { float r; asm("v_rcp_f32 %0, %1" : "=v"(r) : "v"(x)); return r; }
__device__ __forceinline__ float rsq_a(float x) { float r; asm("v_rsq_f32 %0, %1" : "=v"(r) : "v"(x)); return r; }
__device__ __forceinline__ bool silu_odd(float x) { return !(fabsf(x) < 80.f) || x == 0.f; }   // (NaN too)
__device__ __forceinline__ float silu_q(float x) {   // silu(x) unless silu_odd(x); IEEE-exact on gfx906
    return x / (1.f + expf(-x));
}
__device__ __forceinline__ float inv_norm(float s) {   // 1.f / fmaxf(sqrtf(s), 1e-6f); IEEE-exact on gfx906
    return 1.f / fmaxf(sqrtf(s), 1e-6f);
}
// v = silu(a) for K values of a lane: together, or (an odd one in the warp: 0, NaN, beyond 80) one by one. sh: K x 32 floats of shared memory of this warp's own
template <int K>
__device__ __forceinline__ void silu_all(const float (&a)[K], float (&v)[K], float* sh) {
    bool odd = false;
#pragma unroll
    for (int i = 0; i < K; ++i) v[i] = silu_q(a[i]), odd |= silu_odd(a[i]);
    if (__any_sync(0xffffffffu, odd)) {
        const int lane = threadIdx.x & 31;
#pragma unroll
        for (int i = 0; i < K; ++i) sh[32 * i + lane] = a[i];
        __syncwarp();
#pragma unroll 1
        for (int i = 0; i < K; ++i) ((volatile float*) sh)[32 * i + lane] = silu(((volatile float*) sh)[32 * i + lane]);
        __syncwarp();
#pragma unroll
        for (int i = 0; i < K; ++i) v[i] = ((volatile float*) sh)[32 * i + lane];
    }
}
}  // namespace m5n
