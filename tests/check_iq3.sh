#!/bin/sh
# Compare native Qwen dot products with the unmodified x86 code in the archive.
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
tar -xzf third_party/llama.cpp-e0c4891-qwen4-cpu.tar.gz -C "$tmp" ggml
src="$tmp/ggml/src"
"${CC:-cc}" -O3 -march=native -ffunction-sections -fdata-sections -Wl,--gc-sections \
    -I"$src" -I"$src/ggml-cpu" -I"$tmp/ggml/include" -Isrc/backend \
    -x c - -lm -o "$tmp/check" <<'C'
#include "ggml-cpu/arch/x86/quants.c"
#include "qwen_iq3.h"

float ggml_table_f32_f16[65536];

int main(void) {
#ifdef QWEN_VBMI
    block_iq3_xxs x[16];
    block_iq3_s s[16];
    block_iq4_xs z[16];
    block_q8_K y[16], other[16];
    srand(2026);
    for (int t = 0; t < 500; ++t) {
        const int n = 1 + t % 16;
        for (size_t j = 0; j < sizeof(x); ++j) ((unsigned char *)x)[j] = rand();
        for (size_t j = 0; j < sizeof(s); ++j) ((unsigned char *)s)[j] = rand();
        for (size_t j = 0; j < sizeof(z); ++j) ((unsigned char *)z)[j] = rand();
        for (size_t j = 0; j < sizeof(y); ++j) ((unsigned char *)y)[j] = rand();
        for (int j = 0; j < n; ++j) {
            x[j].d = z[j].d = s[j].d = 0x3000 + j;
            ggml_table_f32_f16[x[j].d] = 0.125f + j / 8192.0f;
            y[j].d = (float)rand() / (float)RAND_MAX;
        }
        for (int j = 0; j < n; ++j) other[j] = y[n-1-j];
        other[0].d *= -0.75f;
        float a, b, c;
        ggml_vec_dot_iq3_xxs_q8_K(n*QK_K, &a, 0, x, 0, y, 0, 1);
        ggml_vec_dot_iq3_s_q8_K(n*QK_K, &b, 0, s, 0, y, 0, 1);
        ggml_vec_dot_iq4_xs_q8_K(n*QK_K, &c, 0, z, 0, y, 0, 1);
        float first, second, ref;
        qwen_iq3_pair(0, n*QK_K, x, y, other, &first, &second);
        ggml_vec_dot_iq3_xxs_q8_K(n*QK_K, &ref, 0, x, 0, other, 0, 1);
        if (first != a || second != ref) return fprintf(stderr, "IQ3_XXS pair mismatch %d\n", t), 1;
        qwen_iq3_pair(1, n*QK_K, s, y, other, &first, &second);
        ggml_vec_dot_iq3_s_q8_K(n*QK_K, &ref, 0, s, 0, other, 0, 1);
        if (first != b || second != ref) return fprintf(stderr, "IQ3_S pair mismatch %d\n", t), 1;
        if (c != qwen_iq4xs(n, z, y) || a != qwen_iq3xxs(n, x, y) || b != qwen_iq3s(n, s, y)) {
            fprintf(stderr, "IQ3 or IQ4 mismatch at case %d\n", t);
            return 1;
        }
    }
    puts("3500 IQ3 and IQ4 comparisons passed");
#else
    puts("Skipped, native build uses the original kernels");
#endif
}
C
"$tmp/check"
