#if defined(__GNUC__) && defined(__AVX512VBMI__) && defined(__AVX512VNNI__) && defined(__AVX512DQ__) && defined(__AVX512VL__) && defined(__AVX512BW__)
#define QWEN_VBMI 1
// One 256-entry lookup for each byte of a grid point. IQ3_S has a
// ninth index bit, but its four magnitudes fit in two packed bytes.
static uint8_t qwen_grid[4][256], qwen_grid_s[4][256];
__attribute__((constructor)) static void qwen_init_grid(void) {
    for (int c = 0; c < 4; ++c)
        for (int i = 0; i < 256; ++i)
            qwen_grid[c][i] = iq3xxs_grid[i] >> (8*c);
    for (int i = 0; i < 512; ++i) {
        for (int j = 0; j < 2; ++j) {
            uint32_t pair = iq3s_grid[i] >> (16*j);
            qwen_grid_s[2*(i >> 8)+j][i & 255] = (pair & 15) | ((pair >> 4) & 240);
        }
    }
}

static inline __m512i qwen_lookup_grid(const uint8_t *g, __m512i idx) {
    __m512i a = _mm512_permutex2var_epi8(_mm512_loadu_si512(g), idx, _mm512_loadu_si512(g+64));
    __m512i b = _mm512_permutex2var_epi8(_mm512_loadu_si512(g+128), idx, _mm512_loadu_si512(g+192));
    return _mm512_mask_blend_epi8(_mm512_movepi8_mask(idx), a, b);
}
// Transpose indices so lane-local unpacks restore the 64 weights
// for each dot product in their original order.
static inline __m512i qwen_transpose(__m512i v) {
    return _mm512_permutexvar_epi32(_mm512_set_epi32(
        15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0), v);
}

// Preserve the eight AVX2 accumulation lanes and floating-point reduction order.
static inline __m256i qwen_dot(const block_q8_K *y, const uint64_t masks[4],
        __m256i scales, __m512i a, __m512i b, __m512i c, __m512i d) {
    const __m512i ab = _mm512_unpacklo_epi8(a, b), cd = _mm512_unpacklo_epi8(c, d);
    const __m512i ef = _mm512_unpackhi_epi8(a, b), gh = _mm512_unpackhi_epi8(c, d);
    const __m512i grid[4] = {_mm512_unpacklo_epi16(ab, cd), _mm512_unpackhi_epi16(ab, cd),
                             _mm512_unpacklo_epi16(ef, gh), _mm512_unpackhi_epi16(ef, gh)};
    __m512i total = _mm512_setzero_si512();
    for (int j = 0; j < 4; ++j) {
        __m512i v = _mm512_loadu_si512(y->qs+64*j);
        v = _mm512_mask_sub_epi8(v, masks[j], _mm512_setzero_si512(), v);
        __m512i dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), grid[j], v);
        __m512i scale = _mm512_permutexvar_epi32(
            _mm512_mask_blend_epi32(0xff00, _mm512_set1_epi32(2*j), _mm512_set1_epi32(2*j+1)),
            _mm512_castsi256_si512(scales));
        total = _mm512_add_epi32(total, _mm512_mullo_epi32(dot, scale));
    }
    return _mm256_add_epi32(_mm512_castsi512_si256(total), _mm512_extracti64x4_epi64(total, 1));
}

static inline __m256i qwen_scales(__m256i s) {
    return _mm256_add_epi32(_mm256_slli_epi32(s, 1), _mm256_set1_epi32(1));
}

static inline __attribute__((always_inline)) float qwen_iq3s_impl(int nb, const block_iq3_s *x, const block_q8_K *y,
        const block_q8_K *second, float *out2) {
    __m256 acc = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const __m512i idx = qwen_transpose(_mm512_loadu_si512(x[i].qs));
        uint64_t bits, masks[4];
        memcpy(&bits, x[i].qh, 8);
        memcpy(masks, x[i].signs, 32);
        __m512i pairs[2];
        const __mmask64 high = _mm512_movepi8_mask(qwen_transpose(_mm512_movm_epi8(bits)));
        for (int j = 0; j < 2; ++j) {
            pairs[j] = _mm512_mask_blend_epi8(high, qwen_lookup_grid(qwen_grid_s[j], idx),
                    qwen_lookup_grid(qwen_grid_s[2+j], idx));
        }
        const __m512i mask = _mm512_set1_epi8(15);
        uint32_t sc;
        memcpy(&sc, x[i].scales, 4);
        __m256i scales = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(sc),
                _mm256_set_epi32(28, 24, 20, 16, 12, 8, 4, 0)), _mm256_set1_epi32(15));
        __m256i sum = qwen_dot(&y[i], masks, qwen_scales(scales),
                _mm512_and_si512(pairs[0], mask), _mm512_and_si512(_mm512_srli_epi16(pairs[0], 4), mask),
                _mm512_and_si512(pairs[1], mask), _mm512_and_si512(_mm512_srli_epi16(pairs[1], 4), mask));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[i].d)*y[i].d), _mm256_cvtepi32_ps(sum), acc);
        if (second) {
            sum = qwen_dot(&second[i], masks, qwen_scales(scales),
                    _mm512_and_si512(pairs[0], mask), _mm512_and_si512(_mm512_srli_epi16(pairs[0], 4), mask),
                    _mm512_and_si512(pairs[1], mask), _mm512_and_si512(_mm512_srli_epi16(pairs[1], 4), mask));
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[i].d)*second[i].d), _mm256_cvtepi32_ps(sum), acc2);
        }
    }
    if (second) *out2 = hsum_float_8(acc2);
    return hsum_float_8(acc);
}

static float qwen_iq3s(int nb, const block_iq3_s *x, const block_q8_K *y) {
    return qwen_iq3s_impl(nb, x, y, NULL, NULL);
}

static inline __attribute__((always_inline)) float qwen_iq3xxs_impl(int nb, const block_iq3_xxs *x, const block_q8_K *y,
        const block_q8_K *second, float *out2) {
    __m256 acc = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const __m512i idx = qwen_transpose(_mm512_loadu_si512(x[i].qs));
        const __m512i a = qwen_lookup_grid(qwen_grid[0], idx), b = qwen_lookup_grid(qwen_grid[1], idx);
        const __m512i c = qwen_lookup_grid(qwen_grid[2], idx), d = qwen_lookup_grid(qwen_grid[3], idx);
        // Each 32-bit word holds four seven-bit sign codes and a scale.
        const __m256i sc = _mm256_loadu_si256((const __m256i *)(x[i].qs+64));
        const __m256i ids = _mm256_multishift_epi64_epi8(_mm256_set1_epi64x(0x352e2720150e0700LL), sc);
        const __m512i signs = _mm512_permutex2var_epi8(_mm512_loadu_si512(ksigns_iq2xs),
                _mm512_castsi256_si512(ids), _mm512_loadu_si512(ksigns_iq2xs+64));
        uint64_t masks[4];
        _mm256_storeu_si256((__m256i *)masks, _mm512_castsi512_si256(signs));
        __m256i sum = qwen_dot(&y[i], masks, qwen_scales(_mm256_srli_epi32(sc, 28)), a, b, c, d);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[i].d)*y[i].d), _mm256_cvtepi32_ps(sum), acc);
        if (second) {
            sum = qwen_dot(&second[i], masks, qwen_scales(_mm256_srli_epi32(sc, 28)), a, b, c, d);
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[i].d)*second[i].d), _mm256_cvtepi32_ps(sum), acc2);
        }
    }
    if (second) *out2 = 0.25f * hsum_float_8(acc2);
    return 0.25f * hsum_float_8(acc);
}

static float qwen_iq3xxs(int nb, const block_iq3_xxs *x, const block_q8_K *y) {
    return qwen_iq3xxs_impl(nb, x, y, NULL, NULL);
}

// Each pair shares the grid, signs and scales. Keep independent FMA chains.
void qwen_iq3_pair(int is_s, int n, const void *weights, const void *first,
                   const void *second, float *out, float *out2) {
    if (is_s) *out = qwen_iq3s_impl(n/QK_K, weights, first, second, out2);
    else *out = qwen_iq3xxs_impl(n/QK_K, weights, first, second, out2);
}
#endif

#ifdef QWEN_VBMI
static float qwen_iq4xs(int nb, const block_iq4_xs *x, const block_q8_K *y) {
    const __m512i table = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)kvalues_iq4nl));
    const __m512i dup = _mm512_set_epi64(3,2,3,2,1,0,1,0);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        __m512i total = _mm512_setzero_si512();
        unsigned high = x[i].scales_h;
        for (int j = 0; j < 4; ++j) {
            // Duplicate each 16-byte group, then unpack its upper nibbles
            // in the second copy to match the contiguous Q8 activations.
            const __m256i packed = _mm256_loadu_si256((const __m256i *)(x[i].qs + j*32));
            __m512i v = _mm512_permutexvar_epi64(dup, _mm512_castsi256_si512(packed));
            v = _mm512_mask_srli_epi16(v, 0xff00ff00, v, 4);
            v = _mm512_shuffle_epi8(table, _mm512_and_si512(v, _mm512_set1_epi8(15)));
            __m512i q = _mm512_loadu_si512(y[i].qs + j*64);
            q = _mm512_mask_sub_epi8(q, _mm512_movepi8_mask(v), _mm512_setzero_si512(), q);
            const int low = x[i].scales_l[j];
            const int a = ((low & 15) | ((high << 4) & 48)) - 32;
            const int b = ((low >> 4) | ((high << 2) & 48)) - 32;
            high >>= 4;
            const __m512i scales = _mm512_mask_blend_epi16(0xffff0000, _mm512_set1_epi16(a), _mm512_set1_epi16(b));
            const __m512i pairs = _mm512_maddubs_epi16(_mm512_abs_epi8(v), q);
            total = _mm512_add_epi32(total, _mm512_madd_epi16(pairs, scales));
        }
        const __m256i sum = _mm256_add_epi32(_mm512_castsi512_si256(total), _mm512_extracti64x4_epi64(total, 1));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[i].d)*y[i].d), _mm256_cvtepi32_ps(sum), acc);
    }
    return hsum_float_8(acc);
}
#endif
