// kt_neon.c (built with NEON) as seen by kt_arm.c.
#ifndef KT_NEON_H
#define KT_NEON_H
#include "kt_kern.h"

void kk_unpack_neon(int bits, const uint8_t *b, int8_t *o, int n);
void kk_lin_neon(const kk_layer *L, const int8_t *xq, const float *sx, int J, float *y, int ys);
float kk_quant_neon(const float *x, int n, int st, int8_t *q);
int kk_taps_neon(float *t, int D, const float *z, int stride, const int8_t *w, int k, const float *ts);
int kk_gelu_neon(float *h, int n, const float *tab);
int kk_fft4_neon(float *re, float *im, int nfft, int len, const float *sine);
int kk_bins_neon(float *yr, float *yi, const float *aN, const float *aH, const float *ph, const float *S, int nb, int v,
                 const float *sine);
#endif
