// Portable kernels of the Kanti Tiny engine: host, ARM, wasm.
#include "kt_kern.h"

void kk_init(void) {}

void kk_unpack(int bits, const uint8_t *b, int8_t *o, int n) { kk_unpack_c(bits, b, o, n); }

void kk_lin(const kk_layer *L, const int8_t *xq, const float *sx, int J, float *y, int ys) {
    static int8_t rows[8 * 1024];
    int blocks = 0, bytes = 0;
    const int g = L->bits == 8 ? 1 : kk_group(L, &blocks, &bytes);
    const int st = L->st;
    const uint8_t *w = L->w;
    const int8_t *row = rows;
    for (int o = 0; o < L->out; o++, row += st) {
        if (L->bits == 8) row = (const int8_t *)L->w + o * st;
        else if (!(o & (g - 1))) { kk_unpack_c(L->bits, w, rows, blocks); row = rows; w += bytes; }
        const int8_t *x = xq;
        for (int j = 0; j < J; j++, x += st) {
            int32_t a = 0;
            for (int i = 0; i < st; i++) a += (int32_t)row[i] * x[i];
            y[j * ys + o] = (float)a * (sx[j] * L->sc[o]) + L->bi[o];
        }
    }
}

float kk_quant(const float *x, int n, int st, int8_t *q) {
    const float m = kk_absmax_c(x, 0, n, 1e-20f);
    kk_round_c(x, 127.0f * kk_recip_c(m), 0, n, st, q);
    return m;
}
