// float_neon.c (built with NEON) as seen by float_arm.c.
#ifndef FLOAT_NEON_H
#define FLOAT_NEON_H
#include <stdint.h>

int neon_f_quantize(const float *x, int n, float inv, int8_t *q);
int neon_f_layer_norm(const float *x, int T, int C, const float *w, const float *b, float qinv, float *y, int8_t *q);
int neon_f_dw_row(const float *x, int C, const float *wt, const float *bias, float inv, int8_t *q);
int neon_f_rotary(float *z, const float *cs, const float *sn, int n);
int neon_dsp_phase_ok(const float *ph, int n);
void neon_dsp_fft1(float *re, float *im, int m, int len, const float *wr, const float *wi);
void neon_dsp_fft2(float *re, float *im, int m, int len, const float *w1r, const float *w1i, const float *w2r,
                   const float *w2i);
void neon_dsp_pulse_freq(float k0, float dk, int i0, int n, float *freq, float *inc);
void neon_dsp_pulse_trig(const float *phase, const float *harm, const float *whole, int n, float *den, float *s_core,
                         float *prod);
void neon_dsp_response_h(const float *ar, const float *ai, const float *cr, const float *ci, float g, int n, float *rr,
                         float *ri);
void neon_dsp_response_n(const float *ar, const float *ph_cos, const float *ph_sin, float g, int n, float *rr, float *ri);
void neon_dsp_phase(const float *ai, int n, float *ph_sin, float *ph_cos);
void neon_dsp_mul(const float *a, const float *b, float *out, int n);
void neon_dsp_cmul(float *re, float *im, const float *rr, const float *ri, int n);
void neon_dsp_ola(float *ola, float *env, const float *seg, const float *window, const float *win2, int n);
#endif
