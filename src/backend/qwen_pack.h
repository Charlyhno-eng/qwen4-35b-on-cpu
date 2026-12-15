#pragma once

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

#define MINI_PACK_AVX512 (ggml_cpu_has_f16c() && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw"))

// Match quantize_row_q4_0_ref, including the first sign in a tie and
// separate rounding of the multiplication and addition.
__attribute__((target("avx512f,avx512bw,f16c")))
static void mini_pack_q4(const float *row, void *dest, int64_t cols) {
    unsigned char *out = (unsigned char *)dest;
    for (; cols > 0; cols -= 32, row += 32, out += 18) {
        const __m512 lo = _mm512_loadu_ps(row);
        const __m512 hi = _mm512_loadu_ps(row + 16);
        const __m512 a = _mm512_abs_ps(lo);
        const __m512 b = _mm512_abs_ps(hi);
        const float peak = _mm512_reduce_max_ps(_mm512_max_ps(a, b));
        const __m512 top = _mm512_set1_ps(peak);
        const unsigned matches = _mm512_cmpeq_ps_mask(a, top) |
            ((unsigned)_mm512_cmpeq_ps_mask(b, top) << 16);
        const float d = (peak && matches ? row[__builtin_ctz(matches)] : 0.0f) / -8.0f;
        const uint16_t half = _cvtss_sh(d, _MM_FROUND_TO_NEAREST_INT);
        memcpy(out, &half, sizeof(half));
        const __m512 inv = _mm512_set1_ps(d ? 1.0f / d : 0.0f);
        const __m512 bias = _mm512_set1_ps(8.5f);
        const __m512i cap = _mm512_set1_epi32(15);
        const __m512 x = _mm512_mul_round_ps(lo, inv, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m512 y = _mm512_mul_round_ps(hi, inv, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m512i low = _mm512_min_epi32(cap, _mm512_cvttps_epi32(_mm512_add_ps(x, bias)));
        const __m512i high = _mm512_min_epi32(cap, _mm512_cvttps_epi32(_mm512_add_ps(y, bias)));
        _mm512_mask_cvtepi32_storeu_epi8(out + 2, 0xffff, _mm512_or_si512(low, _mm512_slli_epi32(high, 4)));
    }
}
#endif
