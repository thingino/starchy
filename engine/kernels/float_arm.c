// Float loops of the ARMv7 builds: the NEON ones (float_neon.c) where the CPU has NEON, else the
// portable loops. This file is built without NEON. AArch64 builds link float_none.c: their
// compiler fuses multiply-adds in the portable loops, and which product of a*b - c*d it fuses is
// its own choice.
#include "float_neon.h"
#include "kern_float.h"
#include "tv.h"
#include <sys/auxv.h>

static int g_neon;

static int neon(void) {
    static int known;
    if (!known) g_neon = (getauxval(AT_HWCAP) >> 12) & 1, known = 1;      // HWCAP_NEON
    return g_neon;
}

int kern_f_quantize(const float *x, int n, float inv, int8_t *q) { return neon() ? neon_f_quantize(x, n, inv, q) : 0; }
int kern_f_layer_norm(const float *x, int T, int C, const float *w, const float *b, float qinv, float *y, int8_t *q) {
    return neon() ? neon_f_layer_norm(x, T, C, w, b, qinv, y, q) : 0;
}
int kern_f_dw_row(const float *x, int C, const float *wt, const float *bias, float inv, int8_t *q) {
    return neon() ? neon_f_dw_row(x, C, wt, bias, inv, q) : 0;
}
int kern_f_rotary(float *z, const float *cs, const float *sn, int n) { return neon() ? neon_f_rotary(z, cs, sn, n) : 0; }

void kern_dsp_begin(void) { neon(); }
int kern_dsp_phase_ok(const float *ph, int n) { return g_neon && neon_dsp_phase_ok(ph, n); }
int kern_dsp_fft_first2(float *re, float *im, int m, const float *tw_re, const float *tw_im, float sign) {
    (void)re; (void)im; (void)m; (void)tw_re; (void)tw_im; (void)sign;
    return 0;
}
// a lone last stage (2 len > m)
int kern_dsp_fft_stage(float *re, float *im, int m, int len, const float *wr, const float *wi) {
    if (!g_neon || 2 * len <= m || len < 8) return 0;
    neon_dsp_fft1(re, im, m, len, wr, wi);
    return 1;
}
int kern_dsp_fft_stage2(float *re, float *im, int m, int len, const float *w1r, const float *w1i, const float *w2r,
                        const float *w2i) {
    if (!g_neon || len < 8) return 0;
    neon_dsp_fft2(re, im, m, len, w1r, w1i, w2r, w2i);
    return 1;
}
int kern_dsp_rfft_split(const float *x, int m, float *zr, float *zi) { (void)x; (void)m; (void)zr; (void)zi; return 0; }
int kern_dsp_rfft_bins(const float *zr, const float *zi, const float *rw_re, const float *rw_im, int m, float *re,
                       float *im) {
    (void)zr; (void)zi; (void)rw_re; (void)rw_im; (void)m; (void)re; (void)im;
    return 0;
}
int kern_dsp_irfft_bins(const float *re, const float *im, const float *rw_re, const float *rw_im, int m, float *zr,
                        float *zi) {
    (void)re; (void)im; (void)rw_re; (void)rw_im; (void)m; (void)zr; (void)zi;
    return 0;
}
int kern_dsp_irfft_join(const float *zr, const float *zi, int m, float inv, float *x) {
    (void)zr; (void)zi; (void)m; (void)inv; (void)x;
    return 0;
}
int kern_dsp_pulse_step(void) { return g_neon ? 4 : 0; }
void kern_dsp_pulse_freq(float k0, float dk, int i0, int n, float *freq, float *inc) { neon_dsp_pulse_freq(k0, dk, i0, n, freq, inc); }
void kern_dsp_pulse_trig(const float *phase, const float *harm, const float *whole, int n, float *den, float *s_core,
                         float *prod) {
    neon_dsp_pulse_trig(phase, harm, whole, n, den, s_core, prod);
}
int kern_dsp_bins(int bins) { return g_neon ? (bins - 1) & ~3 : 0; }
void kern_dsp_response_h(const float *ar, const float *ai, const float *cr, const float *ci, float g, int n, float *rr,
                         float *ri) {
    neon_dsp_response_h(ar, ai, cr, ci, g, n, rr, ri);
}
void kern_dsp_response_n(const float *ar, const float *ph_cos, const float *ph_sin, float g, int n, float *rr, float *ri) {
    neon_dsp_response_n(ar, ph_cos, ph_sin, g, n, rr, ri);
}
void kern_dsp_phase(const float *ai, int n, float *ph_sin, float *ph_cos) { neon_dsp_phase(ai, n, ph_sin, ph_cos); }
int kern_dsp_mul(const float *a, const float *b, float *out, int n) {
    if (!g_neon) return 0;
    neon_dsp_mul(a, b, out, n & ~3);
    return n & ~3;
}
int kern_dsp_cmul(float *re, float *im, const float *rr, const float *ri, int n) {
    if (!g_neon) return 0;
    neon_dsp_cmul(re, im, rr, ri, n & ~3);
    return n & ~3;
}
int kern_dsp_ola(float *ola, float *env, const float *seg, const float *window, const float *win2, int n) {
    if (!g_neon) return 0;
    neon_dsp_ola(ola, env, seg, window, win2, n & ~3);
    return n & ~3;
}
