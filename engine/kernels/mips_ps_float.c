// Paired-single versions of the engine's float loops (kern_float.h), for XBurst1 CPUs without MXU
// (T21, T23): two floats per even/odd FPU register pair. Built only with
// -mfp64 -mpaired-single -mno-odd-spreg and every odd FPU register fixed (starchy/build.sh), so
// GCC treats each pair as one 64-bit register, which is how these cores run paired single with
// FR=0. Each lane does the scalar operations of tv_dsp.c in the same order, with the same fused
// multiply-adds (madd.ps rounds like madd.s on these cores), so the samples are bit-identical.
// The hooks at the end run these only when tv_kernels found paired single working; n is even and
// the arrays 8-byte aligned.
#if defined(__mips__) && defined(__mips_paired_single_float)
static int dsp_ps;                  // tv_paired_single(), read when the vocoder starts
#include <stdint.h>
#include "tv.h"
#include "kern_float.h"
#include "tv_kernels.h"
#include <stddef.h>
#include <math.h>

typedef float v2 __attribute__((vector_size(8)));
typedef v2 v2a __attribute__((may_alias, aligned(8)));
typedef union { v2 v; uint32_t u[2]; } lanes;
#define V(x) ((v2){(x), (x)})
#define LD(p) (*(const v2a *)(p))
#define ST(p, x) (*(v2a *)(p) = (x))
#define FPB(v) __asm__("" : "+f"(v))
#define AI static inline __attribute__((always_inline))
#define NOINLINE static __attribute__((noinline))     // 2 KB smaller, 2% slower vocoder
#define MAGIC 12582912.0f               // 1.5 * 2^23: t + MAGIC has round(t) in its low mantissa bits

// rint_inline's add and subtract: y = round(t) + MAGIC exactly (|t| < 2^22; callers keep it so),
// whose bit pattern is 0x4B400000 + round(t).
AI v2 round_magic(v2 t) {
    FPB(t);
    v2 y = t + V(MAGIC);
    FPB(y);
    return y;
}

AI v2 vmin(v2 a, v2 b) { return __builtin_mips_movt_c_lt_ps(b, a, a, b); }    // a < b ? a : b
AI v2 vmax(v2 a, v2 b) { return __builtin_mips_movt_c_lt_ps(a, b, a, b); }    // a < b ? b : a

// fast_expf. The exponent goes in with an integer add on the bits, as there: n << 23 is the
// rounded value's bit pattern shifted by 23 (the 0x4B400000 shifts out).
NOINLINE v2 vexp(v2 x) {
    x = vmax(x, V(-87.0f));
    x = vmin(x, V(88.0f));
    v2 y = round_magic(x * V(1.44269504f)), n = y - V(MAGIC);
    v2 r = x - n * V(0.693145752f) - n * V(1.42860677e-6f);
    v2 p = V(1.0f) + r * (V(1.0f) + r * (V(0.5f) + r * (V(0.166666672f) + r * (V(0.0416666679f) + r * (V(0.00833333377f) + r * V(0.00138888892f))))));
    lanes lp = {p}, ly = {y};
    lp.u[0] += ly.u[0] << 23;
    lp.u[1] += ly.u[1] << 23;
    return lp.v;
}

// fast_sincosf for |x| < 6e6 (the quadrant rounding stays in the magic range). The quadrant
// q = k & 3 is the low bits of y; sin = sn, cs, -sn, -cs and cos = cs, -sn, -cs, sn.
NOINLINE void vsincos(v2 x, v2 *s, v2 *c) {
    v2 y = round_magic(x * V(0.636619772f)), k = y - V(MAGIC);
    v2 r = x - k * V(1.57079601f) - k * V(3.13916473e-07f) - k * V(5.39030253e-15f);
    v2 r2 = r * r;
    v2 sn = r + r * r2 * (V(-0.166666657f) + r2 * (V(0.00833330024f) + r2 * V(-0.000198409713f)));
    v2 cs = V(1.0f) + r2 * (V(-0.5f) + r2 * (V(0.0416666418f) + r2 * (V(-0.00138867637f) + r2 * V(2.43904487e-05f))));
    lanes ly = {y}, ls = {sn}, lc = {cs}, os, oc;
    for (int j = 0; j < 2; j++) {
        uint32_t q = ly.u[j], a = ls.u[j], b = lc.u[j], swap = (a ^ b) & -(q & 1);
        os.u[j] = a ^ swap ^ (q << 30 & 0x80000000u);
        oc.u[j] = b ^ swap ^ ((q + 1) << 30 & 0x80000000u);
    }
    *s = os.v;
    *c = oc.v;
}

AI v2 clamp_log(v2 x) { return vmin(vmax(x, V(-14.0f)), V(6.0f)); }

// tv_quant on x[0..n-1] (x 8-byte aligned, n even): the int8 is the low byte of each lane's bits.
static void tv_ps_quantize(const float *x, int n, float inv_, int8_t *q) {
    const v2 inv = V(inv_);
    for (int i = 0; i < n; i += 2) {
        lanes y = {vmin(vmax(LD(x + i) * inv, V(-127.0f)), V(127.0f)) + V(MAGIC)};
        q[i] = (int8_t)y.u[0];
        q[i + 1] = (int8_t)y.u[1];
    }
}

// layer_norm (q NULL) or layer_norm_q8 of tv.c on 4 rows of C (even) values; all arrays 8-byte
// aligned. The row sums run with one row per lane, each in its own order; the outputs two columns
// at a time.
static void tv_ps_layer_norm4(const float *x, int C, const float *w, const float *b, float qinv, float *y, int8_t *q) {
    const float *x0 = x, *x1 = x + C, *x2 = x + 2 * C, *x3 = x + 3 * C;
    v2 s01 = V(0.0f), s23 = V(0.0f), v01 = V(0.0f), v23 = V(0.0f);
    for (int i = 0; i < C; i++) {
        s01 += (v2){x0[i], x1[i]};
        s23 += (v2){x2[i], x3[i]};
    }
    float st[4] __attribute__((aligned(8))), mean[4], inv[4];
    ST(st, s01); ST(st + 2, s23);
    for (int j = 0; j < 4; j++) mean[j] = st[j] / C;
    const v2 m01 = {mean[0], mean[1]}, m23 = {mean[2], mean[3]};
    for (int i = 0; i < C; i++) {
        v2 d01 = (v2){x0[i], x1[i]} - m01, d23 = (v2){x2[i], x3[i]} - m23;
        v01 += d01 * d01;
        v23 += d23 * d23;
    }
    ST(st, v01); ST(st + 2, v23);
    for (int j = 0; j < 4; j++) inv[j] = 1.0f / sqrtf(st[j] / C + 1e-5f);
    for (int j = 0; j < 4; j++) {
        const float *xt = x + (size_t)j * C;
        const v2 m = V(mean[j]), iv = V(inv[j]);
        if (q) {
            int8_t *qt = q + (size_t)j * C;
            const v2 qi = V(qinv);
            for (int i = 0; i < C; i += 2) {
                v2 t = (LD(xt + i) - m) * iv * LD(w + i) + LD(b + i);
                lanes l = {vmin(vmax(t * qi, V(-127.0f)), V(127.0f)) + V(MAGIC)};
                qt[i] = (int8_t)l.u[0];
                qt[i + 1] = (int8_t)l.u[1];
            }
        } else {
            float *yt = y + (size_t)j * C;
            for (int i = 0; i < C; i += 2) ST(yt + i, (LD(xt + i) - m) * iv * LD(w + i) + LD(b + i));
        }
    }
}

// One row of tv.c's depthwise conv away from the ends: ln = the K input rows of C (even) values,
// wt = taps as [K][C]; two channels at a time, taps in the same order.
static void tv_ps_dw_row(const float *ln, int C, int K, const float *wt, const float *bias, float inv, int8_t *q) {
    for (int ch = 0; ch < C; ch += 2) {
        v2 v = LD(bias + ch);
        for (int k = 0; k < K; k++) v += LD(wt + (size_t)k * C + ch) * LD(ln + (size_t)k * C + ch);
        lanes l = {vmin(vmax(v * V(inv), V(-127.0f)), V(127.0f)) + V(MAGIC)};
        q[ch] = (int8_t)l.u[0];
        q[ch + 1] = (int8_t)l.u[1];
    }
}

static int tv_ps_small(const float *x, int n) {
    const uint32_t *u = (const uint32_t *)x;
    uint32_t m = 0;
    for (int i = 0; i < n; i++) m |= u[i] & 0x7fffffffu;
    return m < 0x4AB71B00u;             // every |x| < 6e6
}

static void tv_ps_response_h(const float *ar, const float *ai, const float *cr, const float *ci, float g_, int n, float *rr, float *ri) {
    const v2 g = V(g_);
    for (int k = 0; k < n; k += 2) {
        v2 x, ph, sn, cs;
        if (cr) {
            x = V(0.5f) * (LD(ar + k) + LD(cr + k)) + g;
            ph = V(0.5f) * (LD(ai + k) + LD(ci + k));
        } else {
            x = LD(ar + k) + g;
            ph = LD(ai + k);
        }
        v2 mag = vexp(clamp_log(x));
        vsincos(ph, &sn, &cs);
        ST(rr + k, mag * cs);
        ST(ri + k, mag * sn);
    }
}

static void tv_ps_response_n(const float *ar, const float *ph_cos, const float *ph_sin, float g_, int n, float *rr, float *ri) {
    const v2 g = V(g_);
    for (int k = 0; k < n; k += 2) {
        v2 mag = vexp(clamp_log(LD(ar + k) + g));
        ST(rr + k, mag * LD(ph_cos + k));
        ST(ri + k, mag * LD(ph_sin + k));
    }
}

static void tv_ps_phase(const float *ai, int n, float *ph_sin, float *ph_cos) {
    for (int k = 0; k < n; k += 2) {
        v2 sn, cs;
        vsincos(LD(ai + k), &sn, &cs);
        ST(ph_sin + k, sn);
        ST(ph_cos + k, cs);
    }
}

static void tv_ps_pulse_freq(float k0_, float dk_, int i0, int n, float *freq, float *inc) {
    const v2 k0 = V(k0_), dk = V(dk_);
    v2 i = {(float)i0, (float)(i0 + 1)};
    for (int j = 0; j < n; j += 2) {
        v2 f = vexp(k0 + dk * (i * V(1.0f / TV_HOP)));
        ST(freq + j, f);
        ST(inc + j, f * V(1.0f / TV_SAMPLE_RATE));
        i += V(2.0f);
    }
}

// Two radix-2 stages of cfft (len and 2 len, half = len / 2 >= 4) over butterflies k, k + 1.
// w1: the twiddles of stage len (k < half), w2: of stage 2 len (k < len).
static void tv_ps_fft2(float *re, float *im, int m, int len, const float *w1r, const float *w1i, const float *w2r, const float *w2i) {
    const int half = len / 2;
    for (int k = 0; k < half; k += 2) {
        const v2 ar_ = LD(w1r + k), ai_ = LD(w1i + k), br_ = LD(w2r + k), bi_ = LD(w2i + k);
        const v2 cr_ = LD(w2r + k + half), ci_ = LD(w2i + k + half);
        for (int i = 0; i < m; i += 2 * len) {
            float *r0 = re + i + k, *i0 = im + i + k;
            v2 x0r = LD(r0), x0i = LD(i0), x1r = LD(r0 + half), x1i = LD(i0 + half);
            v2 x2r = LD(r0 + len), x2i = LD(i0 + len), x3r = LD(r0 + len + half), x3i = LD(i0 + len + half);
            v2 tr, ti;
            tr = x1r * ar_ - x1i * ai_; ti = x1r * ai_ + x1i * ar_;
            x1r = x0r - tr; x1i = x0i - ti; x0r += tr; x0i += ti;
            tr = x3r * ar_ - x3i * ai_; ti = x3r * ai_ + x3i * ar_;
            x3r = x2r - tr; x3i = x2i - ti; x2r += tr; x2i += ti;
            tr = x2r * br_ - x2i * bi_; ti = x2r * bi_ + x2i * br_;
            ST(r0 + len, x0r - tr); ST(i0 + len, x0i - ti); ST(r0, x0r + tr); ST(i0, x0i + ti);
            tr = x3r * cr_ - x3i * ci_; ti = x3r * ci_ + x3i * cr_;
            ST(r0 + len + half, x1r - tr); ST(i0 + len + half, x1i - ti); ST(r0 + half, x1r + tr); ST(i0 + half, x1i + ti);
        }
    }
}

// One radix-2 stage of cfft (half = len / 2 >= 2), twiddles w (k < half).
static void tv_ps_fft1(float *re, float *im, int m, int len, const float *wr_, const float *wi_) {
    const int half = len / 2;
    for (int i = 0; i < m; i += len)
        for (int k = 0; k < half; k += 2) {
            v2 wr = LD(wr_ + k), wi = LD(wi_ + k);
            float *a = re + i + k, *ai = im + i + k;
            v2 br = LD(a + half), bi = LD(ai + half), xr = LD(a), xi = LD(ai);
            v2 tr = br * wr - bi * wi, ti = br * wi + bi * wr;
            ST(a + half, xr - tr); ST(ai + half, xi - ti);
            ST(a, xr + tr); ST(ai, xi + ti);
        }
}

static void tv_ps_cmul(float *re, float *im, const float *rr, const float *ri, int n) {
    for (int k = 0; k < n; k += 2) {
        v2 a = LD(re + k), b = LD(im + k), c = LD(rr + k), d = LD(ri + k);
        v2 x = a * c - b * d, y = a * d + b * c;
        ST(re + k, x);
        ST(im + k, y);
    }
}

static void tv_ps_mul(const float *a, const float *b, float *out, int n) {
    for (int i = 0; i < n; i += 2) ST(out + i, LD(a + i) * LD(b + i));
}

static void tv_ps_ola(float *ola, float *env, const float *seg, const float *window, const float *win2, int n) {
    for (int i = 0; i < n; i += 2) {
        ST(ola + i, LD(ola + i) + LD(seg + i) * LD(window + i));
        ST(env + i, LD(env + i) + LD(win2 + i));
    }
}

// floorf for 0 <= x < 2^22: the rounded value, less one where it rounded up.
AI v2 vfloor_pos(v2 x) {
    v2 r = round_magic(x) - V(MAGIC);
    return __builtin_mips_movt_c_lt_ps(x, r, r, r - V(1.0f));
}

static void tv_ps_pulse_trig(const float *phase, const float *harm, const float *whole, int n, float *den, float *s_core, float *prod) {
    for (int j = 0; j < n; j += 2) {
        v2 ph = LD(phase + j), wh = LD(whole + j), s_half, c_half, sc, cc, s_top, c_top;
        v2 th = V(6.28318531f) * ph;
        vsincos(V(0.5f) * th, &s_half, &c_half);
        v2 u = (wh + V(0.5f)) * ph, v = (wh + V(1.0f)) * ph;
        vsincos(V(6.28318531f) * (u - vfloor_pos(u)), &sc, &cc);
        vsincos(V(6.28318531f) * (v - vfloor_pos(v)), &s_top, &c_top);
        ST(den + j, V(2.0f) * s_half);
        ST(s_core + j, sc);
        ST(prod + j, (LD(harm + j) - wh) * c_top);
    }
}

// ---------------------------------------------------------------- the hooks
// tv.c: quantize, LayerNorm and the depthwise conv check paired single per call (the vocoder once).
int kern_f_quantize(const float *x, int n, float inv, int8_t *q) {
    if (!tv_paired_single()) return 0;
    int i = 0;
    if ((uintptr_t)x & 7) q[0] = tv_quant(x[0], inv), i = 1;
    tv_ps_quantize(x + i, (n - i) & ~1, inv, q + i);
    return i + ((n - i) & ~1);
}

int kern_f_layer_norm(const float *x, int T, int C, const float *w, const float *b, float qinv, float *y, int8_t *q) {
    if (!tv_paired_single() || C % 2 || (((uintptr_t)x | (uintptr_t)w | (uintptr_t)b | (uintptr_t)y) & 7)) return 0;
    int t = 0;
    for (; t + 4 <= T; t += 4) tv_ps_layer_norm4(x + (size_t)t * C, C, w, b, qinv, q ? NULL : y + (size_t)t * C, q ? q + (size_t)t * C : NULL);
    return t;
}

int kern_f_dw_row(const float *x, int C, const float *wt, const float *bias, float inv, int8_t *q) {
    if (!tv_paired_single() || C % 2 || TV_KERNEL / 2 != 3 || ((uintptr_t)bias & 7)) return 0;
    tv_ps_dw_row(x, C, TV_KERNEL, wt, bias, inv, q);
    return 1;
}

int kern_f_rotary(float *z, const float *cs, const float *sn, int n) { (void)z; (void)cs; (void)sn; (void)n; return 0; }

void kern_dsp_begin(void) { dsp_ps = tv_paired_single(); }
int kern_dsp_phase_ok(const float *ph, int n) { return dsp_ps && tv_ps_small(ph, n); }
int kern_dsp_fft_first2(float *re, float *im, int m, const float *tw_re, const float *tw_im, float sign) {
    (void)re; (void)im; (void)m; (void)tw_re; (void)tw_im; (void)sign;
    return 0;
}
// st_re/st_imc hold tw_re[k * step] and -tw_im[k * step] exactly; a lone last stage (2 len > m).
int kern_dsp_fft_stage(float *re, float *im, int m, int len, const float *wr, const float *wi) {
    if (!dsp_ps || 2 * len <= m || len / 2 < 2) return 0;
    tv_ps_fft1(re, im, m, len, wr, wi);
    return 1;
}
int kern_dsp_fft_stage2(float *re, float *im, int m, int len, const float *w1r, const float *w1i, const float *w2r,
                        const float *w2i) {
    if (!dsp_ps || len / 2 < 4) return 0;
    tv_ps_fft2(re, im, m, len, w1r, w1i, w2r, w2i);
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
int kern_dsp_pulse_step(void) { return dsp_ps ? 2 : 0; }
void kern_dsp_pulse_freq(float k0, float dk, int i0, int n, float *freq, float *inc) { tv_ps_pulse_freq(k0, dk, i0, n, freq, inc); }
void kern_dsp_pulse_trig(const float *phase, const float *harm, const float *whole, int n, float *den, float *s_core,
                         float *prod) {
    tv_ps_pulse_trig(phase, harm, whole, n, den, s_core, prod);
}
int kern_dsp_bins(int bins) { return dsp_ps ? (bins - 1) & ~1 : 0; }
void kern_dsp_response_h(const float *ar, const float *ai, const float *cr, const float *ci, float g, int n, float *rr,
                         float *ri) {
    tv_ps_response_h(ar, ai, cr, ci, g, n, rr, ri);
}
void kern_dsp_response_n(const float *ar, const float *ph_cos, const float *ph_sin, float g, int n, float *rr, float *ri) {
    tv_ps_response_n(ar, ph_cos, ph_sin, g, n, rr, ri);
}
void kern_dsp_phase(const float *ai, int n, float *ph_sin, float *ph_cos) { tv_ps_phase(ai, n, ph_sin, ph_cos); }
int kern_dsp_mul(const float *a, const float *b, float *out, int n) {
    if (!dsp_ps) return 0;
    tv_ps_mul(a, b, out, n & ~1);
    return n & ~1;
}
int kern_dsp_cmul(float *re, float *im, const float *rr, const float *ri, int n) {
    if (!dsp_ps) return 0;
    tv_ps_cmul(re, im, rr, ri, n & ~1);
    return n & ~1;
}
int kern_dsp_ola(float *ola, float *env, const float *seg, const float *window, const float *win2, int n) {
    if (!dsp_ps) return 0;
    tv_ps_ola(ola, env, seg, window, win2, n & ~1);
    return n & ~1;
}
#endif
