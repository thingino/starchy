// Float loops of the engine (tv.c, tv_dsp.c) that an instruction set can run faster: each build
// target links one implementation (float_none.c, mips_ps_float.c, mips_mxu2_float.c). A hook
// either does a leading part of the work and says how much (the portable loop does the rest), or
// returns 0. Every implementation gives the same bits as the portable loop on the same CPU.
#ifndef KERN_FLOAT_H
#define KERN_FLOAT_H
#include <stdint.h>

// tv.c
int kern_f_quantize(const float *x, int n, float inv, int8_t *q);           // values done from 0
// LayerNorm rows done from 0: to float y, or with q (and qinv) to int8 codes as layer_norm_q8.
int kern_f_layer_norm(const float *x, int T, int C, const float *w, const float *b, float qinv, float *y, int8_t *q);
// One depthwise conv row with every tap in range: x is the input 3 rows back, wt the taps [k][C].
int kern_f_dw_row(const float *x, int C, const float *wt, const float *bias, float inv, int8_t *q);
int kern_f_rotary(float *z, const float *cs, const float *sn, int n);        // n (even, odd) pairs

// tv_dsp.c (the vocoder)
void kern_dsp_begin(void);                                                   // a vocoder run starts
int kern_dsp_phase_ok(const float *ph, int n);      // the response/phase sincos takes these phases
int kern_dsp_fft_first2(float *re, float *im, int m, const float *tw_re, const float *tw_im, float sign);
int kern_dsp_fft_stage(float *re, float *im, int m, int len, const float *wr, const float *wi);
int kern_dsp_fft_stage2(float *re, float *im, int m, int len, const float *w1r, const float *w1i, const float *w2r,
                        const float *w2i);
int kern_dsp_rfft_split(const float *x, int m, float *zr, float *zi);
int kern_dsp_rfft_bins(const float *zr, const float *zi, const float *rw_re, const float *rw_im, int m, float *re,
                       float *im);                  // k1: bins 1 .. k1-1 done (0: none)
int kern_dsp_irfft_bins(const float *re, const float *im, const float *rw_re, const float *rw_im, int m, float *zr,
                        float *zi);                 // k1: z[1 .. k1-1] done (0: none)
int kern_dsp_irfft_join(const float *zr, const float *zi, int m, float inv, float *x);
int kern_dsp_pulse_step(void);                      // pulse runs in multiples of this (0: no vector pulses)
void kern_dsp_pulse_freq(float k0, float dk, int i0, int n, float *freq, float *inc);
void kern_dsp_pulse_trig(const float *phase, const float *harm, const float *whole, int n, float *den, float *s_core,
                         float *prod);
int kern_dsp_bins(int bins);                        // response bins the hooks below take (0: none)
void kern_dsp_response_h(const float *ar, const float *ai, const float *cr, const float *ci, float g, int n, float *rr,
                         float *ri);
void kern_dsp_response_n(const float *ar, const float *ph_cos, const float *ph_sin, float g, int n, float *rr, float *ri);
void kern_dsp_phase(const float *ai, int n, float *ph_sin, float *ph_cos);
int kern_dsp_mul(const float *a, const float *b, float *out, int n);         // values done from 0
int kern_dsp_cmul(float *re, float *im, const float *rr, const float *ri, int n);
int kern_dsp_ola(float *ola, float *env, const float *seg, const float *window, const float *win2, int n);

#endif
