# Vendored from github.com/DerekParks/fpga-tts phase6/attn_ext.py (Apache-2.0). See phase6/CPU_OPT_PRIMER.md there.
"""Decode attention kernel for the batched talker (one query token per stream, GQA, per-stream length).

PyTorch's CPU SDPA runs at ~13 GB/s on this shape (B=128 streams, 8 KV heads, S up to ~600, bf16), which made it
~90% of the talker step at paragraph length. This is a plain two-pass kernel (scores, softmax, weighted V) per
(stream, KV head), reading each stream's cache only up to its own length; AVX-512, PyTorch's thread pool.

  .venv-teacher/bin/python phase6/attn_ext.py      # correctness vs SDPA + bandwidth
  KPP_ISA=avx2 .venv-teacher/bin/python phase6/attn_ext.py   # AVX2 + FMA fallback (CPUs without AVX-512)
"""
import os
from pathlib import Path

import torch

_SRC = r"""
#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <immintrin.h>
#include <vector>
#include <cmath>
#include <cstring>

static inline uint16_t f2bf(float f) {          // round to nearest even
    uint32_t u; std::memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}

// Q8: K/V int8 with one fp32 scale per (stream, head, position) (Ks/Vs: (B, Hk, Smax)); else bf16.
#if defined(__AVX512F__)
static inline __m512 ld_bf16(const uint16_t* p) {
    __m256i h = _mm256_loadu_si256((const __m256i*)p);
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
}
template <bool Q8> static inline __m512 ld16(const void* p, int64_t i) {
    if constexpr (Q8) return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)((const int8_t*)p + i))));
    else return ld_bf16((const uint16_t*)p + i);
}

template <bool Q8>
static void attn_impl(const uint16_t* qp, const char* Kp, const char* Vp, const float* Ksp, const float* Vsp,
                      const int64_t* lp, uint16_t* op, int64_t B, int64_t H, int64_t D, int64_t Hk, int64_t Smax,
                      double scale) {
    const int64_t G = H / Hk, es = Q8 ? 1 : 2;
    at::parallel_for(0, B * Hk, 1, [&](int64_t t0, int64_t t1) {
        std::vector<float> sc(4 * Smax);
        for (int64_t t = t0; t < t1; ++t) {
            const int64_t b = t / Hk, kh = t % Hk;
            const int64_t S = lp[b];
            const char* Kb = Kp + ((b * Hk + kh) * Smax) * D * es;
            const char* Vb = Vp + ((b * Hk + kh) * Smax) * D * es;
            const float* ks = Q8 ? Ksp + (b * Hk + kh) * Smax : nullptr;
            const float* vs = Q8 ? Vsp + (b * Hk + kh) * Smax : nullptr;
            __m512 qv[4][8];
            for (int g = 0; g < G; ++g)
                for (int c = 0; c < 8; ++c)
                    qv[g][c] = _mm512_mul_ps(ld_bf16(qp + ((b * H + kh * G + g) * D) + 16 * c), _mm512_set1_ps((float)scale));
            float mx[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            for (int64_t j = 0; j < S; ++j) {
                const char* kr = Kb + j * D * es;
                __m512 acc[4];
                for (int g = 0; g < G; ++g) acc[g] = _mm512_setzero_ps();
                for (int c = 0; c < 8; ++c) {
                    __m512 kv = ld16<Q8>(kr, 16 * c);
                    for (int g = 0; g < G; ++g) acc[g] = _mm512_fmadd_ps(qv[g][c], kv, acc[g]);
                }
                const float m = Q8 ? ks[j] : 1.0f;
                for (int g = 0; g < G; ++g) {
                    float s = _mm512_reduce_add_ps(acc[g]) * m;
                    sc[g * Smax + j] = s;
                    mx[g] = s > mx[g] ? s : mx[g];
                }
            }
            float sum[4] = {0, 0, 0, 0};
            for (int g = 0; g < G; ++g)
                for (int64_t j = 0; j < S; ++j) { float e = std::exp(sc[g * Smax + j] - mx[g]); sc[g * Smax + j] = e; sum[g] += e; }
            __m512 o[4][8];
            for (int g = 0; g < G; ++g) for (int c = 0; c < 8; ++c) o[g][c] = _mm512_setzero_ps();
            for (int64_t j = 0; j < S; ++j) {
                const char* vr = Vb + j * D * es;
                const float m = Q8 ? vs[j] : 1.0f;
                __m512 pj[4];
                for (int g = 0; g < G; ++g) pj[g] = _mm512_set1_ps(sc[g * Smax + j] * m);
                for (int c = 0; c < 8; ++c) {
                    __m512 vv = ld16<Q8>(vr, 16 * c);
                    for (int g = 0; g < G; ++g) o[g][c] = _mm512_fmadd_ps(pj[g], vv, o[g][c]);
                }
            }
            for (int g = 0; g < G; ++g) {
                float inv = 1.0f / sum[g];
                uint16_t* dst = op + ((b * H + kh * G + g) * D);
                alignas(64) float tmp[16];
                for (int c = 0; c < 8; ++c) {
                    _mm512_store_ps(tmp, _mm512_mul_ps(o[g][c], _mm512_set1_ps(inv)));
                    for (int i = 0; i < 16; ++i) dst[16 * c + i] = f2bf(tmp[i]);
                }
            }
        }
    });
}
#else
// ---------------------------------------------------------------- AVX2 + FMA fallback (8 floats per register)
static inline __m256 ld8_bf16(const uint16_t* p) {
    __m128i h = _mm_loadu_si128((const __m128i*)p);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
}
template <bool Q8> static inline __m256 ld8(const void* p, int64_t i) {
    if constexpr (Q8) return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)((const int8_t*)p + i))));
    else return ld8_bf16((const uint16_t*)p + i);
}
static inline float hsum8(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_hadd_ps(a, a); a = _mm_hadd_ps(a, a);
    return _mm_cvtss_f32(a);
}

template <bool Q8>
static void attn_impl(const uint16_t* qp, const char* Kp, const char* Vp, const float* Ksp, const float* Vsp,
                      const int64_t* lp, uint16_t* op, int64_t B, int64_t H, int64_t D, int64_t Hk, int64_t Smax,
                      double scale) {
    const int64_t G = H / Hk, es = Q8 ? 1 : 2;
    at::parallel_for(0, B * Hk, 1, [&](int64_t t0, int64_t t1) {
        std::vector<float> sc(4 * Smax);
        alignas(32) float qs[4][128];
        alignas(32) float o[4][128];
        for (int64_t t = t0; t < t1; ++t) {
            const int64_t b = t / Hk, kh = t % Hk;
            const int64_t S = lp[b];
            const char* Kb = Kp + ((b * Hk + kh) * Smax) * D * es;
            const char* Vb = Vp + ((b * Hk + kh) * Smax) * D * es;
            const float* ks = Q8 ? Ksp + (b * Hk + kh) * Smax : nullptr;
            const float* vs = Q8 ? Vsp + (b * Hk + kh) * Smax : nullptr;
            for (int g = 0; g < G; ++g)
                for (int c = 0; c < 16; ++c)
                    _mm256_store_ps(qs[g] + 8 * c, _mm256_mul_ps(ld8_bf16(qp + ((b * H + kh * G + g) * D) + 8 * c),
                                                                 _mm256_set1_ps((float)scale)));
            float mx[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            for (int64_t j = 0; j < S; ++j) {
                const char* kr = Kb + j * D * es;
                __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
                for (int c = 0; c < 16; ++c) {
                    __m256 kv = ld8<Q8>(kr, 8 * c);
                    for (int g = 0; g < G; ++g) acc[g] = _mm256_fmadd_ps(_mm256_load_ps(qs[g] + 8 * c), kv, acc[g]);
                }
                const float m = Q8 ? ks[j] : 1.0f;
                for (int g = 0; g < G; ++g) {
                    float s = hsum8(acc[g]) * m;
                    sc[g * Smax + j] = s;
                    mx[g] = s > mx[g] ? s : mx[g];
                }
            }
            float sum[4] = {0, 0, 0, 0};
            for (int g = 0; g < G; ++g)
                for (int64_t j = 0; j < S; ++j) {
                    float e = std::exp(sc[g * Smax + j] - mx[g]); sum[g] += e;
                    sc[g * Smax + j] = Q8 ? e * vs[j] : e;
                }
            const int CB = Q8 ? 8 : 4;                           // dims per pass = one 64-byte line per row
            for (int cb = 0; cb < 16; cb += CB) {
                __m256 a[4][8];
                for (int g = 0; g < G; ++g) for (int c = 0; c < CB; ++c) a[g][c] = _mm256_setzero_ps();
                for (int64_t j = 0; j < S; ++j) {
                    const char* vr = Vb + (j * D + 8 * cb) * es;
                    __m256 vv[8];
                    for (int c = 0; c < CB; ++c) vv[c] = ld8<Q8>(vr, 8 * c);
                    for (int g = 0; g < G; ++g) {
                        __m256 pj = _mm256_set1_ps(sc[g * Smax + j]);
                        for (int c = 0; c < CB; ++c) a[g][c] = _mm256_fmadd_ps(pj, vv[c], a[g][c]);
                    }
                }
                for (int g = 0; g < G; ++g) for (int c = 0; c < CB; ++c) _mm256_store_ps(o[g] + 8 * (cb + c), a[g][c]);
            }
            for (int g = 0; g < G; ++g) {
                float inv = 1.0f / sum[g];
                uint16_t* dst = op + ((b * H + kh * G + g) * D);
                for (int i = 0; i < 128; ++i) dst[i] = f2bf(o[g][i] * inv);
            }
        }
    });
}
#endif

// q: (B, H, D) bf16; K, V: (B, Hk, Smax, D) bf16 contiguous; lens: (B,) int64 -> out (B, H, D) bf16
torch::Tensor attn_decode(torch::Tensor q, torch::Tensor K, torch::Tensor V, torch::Tensor lens, double scale) {
    TORCH_CHECK(q.is_contiguous() && K.is_contiguous() && V.is_contiguous());
    TORCH_CHECK(q.size(2) == 128 && q.size(1) / K.size(1) <= 4);
    auto out = torch::empty_like(q);
    attn_impl<false>((const uint16_t*)q.data_ptr(), (const char*)K.data_ptr(), (const char*)V.data_ptr(), nullptr, nullptr,
                     lens.data_ptr<int64_t>(), (uint16_t*)out.data_ptr(), q.size(0), q.size(1), q.size(2), K.size(1),
                     K.size(2), scale);
    return out;
}

// int8 K/V (B, Hk, Smax, D) with fp32 scales Ks/Vs (B, Hk, Smax)
torch::Tensor attn_decode_q8(torch::Tensor q, torch::Tensor K, torch::Tensor Ks, torch::Tensor V, torch::Tensor Vs,
                             torch::Tensor lens, double scale) {
    TORCH_CHECK(q.is_contiguous() && K.is_contiguous() && V.is_contiguous() && Ks.is_contiguous() && Vs.is_contiguous());
    TORCH_CHECK(K.scalar_type() == at::kChar && Ks.scalar_type() == at::kFloat);
    TORCH_CHECK(q.size(2) == 128 && q.size(1) / K.size(1) <= 4);
    auto out = torch::empty_like(q);
    attn_impl<true>((const uint16_t*)q.data_ptr(), (const char*)K.data_ptr(), (const char*)V.data_ptr(),
                    Ks.data_ptr<float>(), Vs.data_ptr<float>(), lens.data_ptr<int64_t>(), (uint16_t*)out.data_ptr(),
                    q.size(0), q.size(1), q.size(2), K.size(1), K.size(2), scale);
    return out;
}
"""

_mod = None


def isa():
    """'avx512' or 'avx2': KPP_ISA overrides; otherwise what PyTorch detected for this CPU."""
    f = os.environ.get("KPP_ISA")
    if f:
        return f
    return "avx512" if "AVX512" in torch.backends.cpu.get_cpu_capability() else "avx2"


def compute_dtype():
    """Weights/activations dtype for this CPU: bf16 needs AVX-512 (oneDNN has no fast bf16 GEMM on AVX2: ~0.25
    TFLOP/s vs ~1.1 for packed fp32). KPP_DTYPE=bf16|fp32 overrides."""
    f = os.environ.get("KPP_DTYPE")
    if f:
        return {"bf16": torch.bfloat16, "fp32": torch.float32}[f]
    return torch.bfloat16 if isa() == "avx512" else torch.float32


def ext():
    global _mod
    if _mod is None:
        from torch.utils.cpp_extension import load_inline
        which = isa()
        flags = ["-O3", "-march=native"] if which == "avx512" else ["-O3", "-march=x86-64-v3", "-mno-avx512f"]
        _mod = load_inline(f"kpp_attn_{which}", cpp_sources=[_SRC], functions=["attn_decode", "attn_decode_q8"],
                           extra_cflags=flags + ["-fopenmp"], extra_ldflags=["-fopenmp"],
                           build_directory=str(_build_dir(which)), verbose=False)
    return _mod


def _build_dir(which):
    d = Path(os.environ.get("KPP_EXT_DIR", Path.home() / ".cache/flasktts/attn_ext")) / which
    d.mkdir(parents=True, exist_ok=True)
    return d


def attn_decode(q, K, V, lens, scale):
    """q (B,H,D) bf16, K/V (B,Hk,Smax,D) bf16 contiguous, lens (B,) int64 -> (B,H,D) bf16."""
    return ext().attn_decode(q, K, V, lens, scale)


def attn_decode_q8(q, K, Ks, V, Vs, lens, scale):
    """int8 KV cache: K/V (B,Hk,Smax,D) int8, Ks/Vs (B,Hk,Smax) fp32 per-position scales."""
    return ext().attn_decode_q8(q, K, Ks, V, Vs, lens, scale)


def kv_q8(x):
    """x (..., D) -> int8 (..., D), fp32 scale (...): symmetric per-vector."""
    s = x.float().abs().amax(-1).clamp(min=1e-6) / 127
    return (x.float() / s[..., None]).round().clamp(-127, 127).to(torch.int8), s


