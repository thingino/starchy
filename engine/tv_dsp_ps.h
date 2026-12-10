// Paired-single vocoder loops (tv_dsp_ps.c), linked into XBurst1 builds (TV_DSP_PS).
#ifndef TV_DSP_PS_H
#define TV_DSP_PS_H
int tv_ps_small(const float *x, int n);
void tv_ps_layer_norm4(const float *x, int C, const float *w, const float *b, float qinv, float *y, int8_t *q);
void tv_ps_dw_row(const float *ln, int C, int K, const float *wt, const float *bias, float inv, int8_t *q);
void tv_ps_quantize(const float *x, int n, float inv, int8_t *q);
void tv_ps_response_h(const float *ar, const float *ai, const float *cr, const float *ci, float g, int n, float *rr, float *ri);
void tv_ps_response_n(const float *ar, const float *ph_cos, const float *ph_sin, float g, int n, float *rr, float *ri);
void tv_ps_phase(const float *ai, int n, float *ph_sin, float *ph_cos);
void tv_ps_pulse_freq(float k0, float dk, int i0, int n, float *freq, float *inc);
void tv_ps_pulse_trig(const float *phase, const float *harm, const float *whole, int n, float *den, float *s_core, float *prod);
void tv_ps_fft2(float *re, float *im, int m, int len, const float *w1r, const float *w1i, const float *w2r, const float *w2i);
void tv_ps_fft1(float *re, float *im, int m, int len, const float *wr, const float *wi);
void tv_ps_cmul(float *re, float *im, const float *rr, const float *ri, int n);
void tv_ps_mul(const float *a, const float *b, float *out, int n);
void tv_ps_ola(float *ola, float *env, const float *seg, const float *window, const float *win2, int n);
#endif
