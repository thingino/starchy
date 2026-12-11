// No instruction-set float loops: the portable ones only.
#include "kern_float.h"

int kern_f_quantize(const float *x, int n, float inv, int8_t *q) { (void)x; (void)n; (void)inv; (void)q; return 0; }
int kern_f_layer_norm(const float *x, int T, int C, const float *w, const float *b, float qinv, float *y, int8_t *q) {
    (void)x; (void)T; (void)C; (void)w; (void)b; (void)qinv; (void)y; (void)q;
    return 0;
}
int kern_f_dw_row(const float *x, int C, const float *wt, const float *bias, float inv, int8_t *q) {
    (void)x; (void)C; (void)wt; (void)bias; (void)inv; (void)q;
    return 0;
}
int kern_f_rotary(float *z, const float *cs, const float *sn, int n) { (void)z; (void)cs; (void)sn; (void)n; return 0; }

void kern_dsp_begin(void) {}
int kern_dsp_phase_ok(const float *ph, int n) { (void)ph; (void)n; return 0; }
int kern_dsp_fft_first2(float *re, float *im, int m, const float *tw_re, const float *tw_im, float sign) {
    (void)re; (void)im; (void)m; (void)tw_re; (void)tw_im; (void)sign;
    return 0;
}
int kern_dsp_fft_stage(float *re, float *im, int m, int len, const float *wr, const float *wi) {
    (void)re; (void)im; (void)m; (void)len; (void)wr; (void)wi;
    return 0;
}
int kern_dsp_fft_stage2(float *re, float *im, int m, int len, const float *w1r, const float *w1i, const float *w2r,
                        const float *w2i) {
    (void)re; (void)im; (void)m; (void)len; (void)w1r; (void)w1i; (void)w2r; (void)w2i;
    return 0;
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
int kern_dsp_pulse_step(void) { return 0; }
void kern_dsp_pulse_freq(float k0, float dk, int i0, int n, float *freq, float *inc) {
    (void)k0; (void)dk; (void)i0; (void)n; (void)freq; (void)inc;
}
void kern_dsp_pulse_trig(const float *phase, const float *harm, const float *whole, int n, float *den, float *s_core,
                         float *prod) {
    (void)phase; (void)harm; (void)whole; (void)n; (void)den; (void)s_core; (void)prod;
}
int kern_dsp_bins(int bins) { (void)bins; return 0; }
void kern_dsp_response_h(const float *ar, const float *ai, const float *cr, const float *ci, float g, int n, float *rr,
                         float *ri) {
    (void)ar; (void)ai; (void)cr; (void)ci; (void)g; (void)n; (void)rr; (void)ri;
}
void kern_dsp_response_n(const float *ar, const float *ph_cos, const float *ph_sin, float g, int n, float *rr, float *ri) {
    (void)ar; (void)ph_cos; (void)ph_sin; (void)g; (void)n; (void)rr; (void)ri;
}
void kern_dsp_phase(const float *ai, int n, float *ph_sin, float *ph_cos) { (void)ai; (void)n; (void)ph_sin; (void)ph_cos; }
int kern_dsp_mul(const float *a, const float *b, float *out, int n) { (void)a; (void)b; (void)out; (void)n; return 0; }
int kern_dsp_cmul(float *re, float *im, const float *rr, const float *ri, int n) {
    (void)re; (void)im; (void)rr; (void)ri; (void)n;
    return 0;
}
int kern_dsp_ola(float *ola, float *env, const float *seg, const float *window, const float *win2, int n) {
    (void)ola; (void)env; (void)seg; (void)window; (void)win2; (void)n;
    return 0;
}
