// Portable kernels of the Kanti Tiny engine: host, ARM, wasm.
#include "kt_kern.h"

void kk_init(void) {}

void kk_unpack(int bits, const uint8_t *b, int8_t *o, int n) { kk_unpack_c(bits, b, o, n); }

void kk_lin(const kk_layer *L, const int8_t *xq, const float *sx, int J, float *y, int ys) { kk_lin_c(L, xq, sx, J, y, ys); }

float kk_quant(const float *x, int n, int st, int8_t *q) {
    const float m = kk_absmax_c(x, 0, n, 1e-20f);
    kk_round_c(x, 127.0f * kk_recip_c(m), 0, n, st, q);
    return m;
}
