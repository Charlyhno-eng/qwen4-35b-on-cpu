// Qwen4 stores its gate matrices as FP32. Attach a decode-only copy to
// the CPU tensor only if every weight is represented exactly by its high bits.
#pragma once
#include "ggml.h"
#include <stdint.h>
#include <string.h>

static inline bool mini_router_eligible(const struct ggml_tensor *w) {
    return !w->extra && w->data && w->type == GGML_TYPE_F32 &&
           w->ne[0] == 2048 && w->ne[1] == 256 && ggml_is_matrix(w) &&
           ggml_is_contiguous(w) && strstr(w->name, ".ffn_gate_inp.weight");
}

static inline bool mini_pack_router(struct ggml_tensor *w, uint16_t *compact) {
    if (!mini_router_eligible(w)) return false;
    const float *src = (const float *)w->data;
    uint32_t low = 0;
    for (int i = 0; i < 2048 * 256; ++i) {
        uint32_t bits;
        memcpy(&bits, src+i, sizeof(bits));
        low |= bits;
        compact[i] = bits >> 16;
    }
    if (low & 0xffff) return false;
    w->extra = compact;
    return true;
}
