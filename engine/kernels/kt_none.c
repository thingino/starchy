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

int kk_taps(float *t, int D, const float *z, int stride, const int8_t *w, int k, const float *ts) { (void)t; (void)D; (void)z; (void)stride; (void)w; (void)k; (void)ts; return 0; }
int kk_gelu(float *h, int n, const float *tab) { (void)h; (void)n; (void)tab; return 0; }
int kk_fft4(float *re, float *im, int nfft, int len, const float *sine) { (void)re; (void)im; (void)nfft; (void)len; (void)sine; return 0; }
int kk_bins(float *yr, float *yi, const float *aN, const float *aH, const float *ph, const float *S, int nb, int v, const float *sine) {
    (void)yr; (void)yi; (void)aN; (void)aH; (void)ph; (void)S; (void)nb; (void)v; (void)sine;
    return 0;
}
