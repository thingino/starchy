// Kernels of the Kanti Tiny engine on ARM: the NEON ones (kt_neon.c) where the CPU has NEON,
// else the portable code. This file is built without NEON.
#include "kt_neon.h"
#ifndef __aarch64__
#include <sys/auxv.h>
#endif

static int g_neon;

void kk_init(void) {
#ifdef __aarch64__
    g_neon = 1;
#else
    g_neon = (getauxval(AT_HWCAP) >> 12) & 1;      // HWCAP_NEON
#endif
}

void kk_unpack(int bits, const uint8_t *b, int8_t *o, int n) {
    if (g_neon) kk_unpack_neon(bits, b, o, n);
    else kk_unpack_c(bits, b, o, n);
}

void kk_lin(const kk_layer *L, const int8_t *xq, const float *sx, int J, float *y, int ys) {
    if (g_neon) kk_lin_neon(L, xq, sx, J, y, ys);
    else kk_lin_c(L, xq, sx, J, y, ys);
}

float kk_quant(const float *x, int n, int st, int8_t *q) {
    if (g_neon) return kk_quant_neon(x, n, st, q);
    const float m = kk_absmax_c(x, 0, n, 1e-20f);
    kk_round_c(x, 127.0f * kk_recip_c(m), 0, n, st, q);
    return m;
}

int kk_taps(float *t, int D, const float *z, int stride, const int8_t *w, int k, const float *ts) {
    return g_neon ? kk_taps_neon(t, D, z, stride, w, k, ts) : 0;
}

int kk_gelu(float *h, int n, const float *tab) { return g_neon ? kk_gelu_neon(h, n, tab) : 0; }

int kk_fft4(float *re, float *im, int nfft, int len, const float *sine) {
    return g_neon ? kk_fft4_neon(re, im, nfft, len, sine) : 0;
}

int kk_bins(float *yr, float *yi, const float *aN, const float *aH, const float *ph, const float *S, int nb, int v,
            const float *sine) {
    return g_neon ? kk_bins_neon(yr, yi, aN, aH, ph, S, nb, v, sine) : 0;
}
