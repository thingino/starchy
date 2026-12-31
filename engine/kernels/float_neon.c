// NEON versions of the engine's float loops (kern_float.h), ARMv7 without fused multiply-add:
// each lane does the scalar operations of tv.c and tv_dsp.c in their order, so the samples are the
// same. NEON flushes denormals where VFP does not; no value here that reaches a sample is small
// enough for that to matter (tests/arm).
#include <arm_neon.h>
#include <math.h>
#include "float_neon.h"
#include "tv.h"
#include "tv_kernels.h"

#define AI static inline __attribute__((always_inline))
#define NOINLINE static __attribute__((noinline))
#define V(x) vdupq_n_f32(x)
#define LD vld1q_f32
#define ST vst1q_f32
#define ADD vaddq_f32
#define SUB vsubq_f32
#define MUL vmulq_f32
#define MAGIC 12582912.0f               // 1.5 * 2^23: t + MAGIC has round(t) in its low mantissa bits

// tv_quant on 4 values
AI void quant4(float32x4_t x, float inv, int8_t *q) {
    const float32x4_t t = vminq_f32(vmaxq_f32(vmulq_n_f32(x, inv), V(-127.0f)), V(127.0f));
    const int32x4_t b = vreinterpretq_s32_f32(ADD(t, V(MAGIC)));
    const int16x4_t h = vmovn_s32(b);
    const int8x8_t s = vmovn_s16(vcombine_s16(h, h));       // the low byte of each lane is round(t)
    vst1_lane_u32((uint32_t *)(void *)q, vreinterpret_u32_s8(s), 0);
}

int neon_f_quantize(const float *x, int n, float inv, int8_t *q) {
    int i = 0;
    for (; i + 4 <= n; i += 4) quant4(LD(x + i), inv, q + i);
    return i;
}

AI void transpose4f(const float32x4_t *a, float32x4_t *r) {
    const float32x4x2_t t0 = vtrnq_f32(a[0], a[1]), t1 = vtrnq_f32(a[2], a[3]);
    r[0] = vcombine_f32(vget_low_f32(t0.val[0]), vget_low_f32(t1.val[0]));
    r[1] = vcombine_f32(vget_low_f32(t0.val[1]), vget_low_f32(t1.val[1]));
    r[2] = vcombine_f32(vget_high_f32(t0.val[0]), vget_high_f32(t1.val[0]));
    r[3] = vcombine_f32(vget_high_f32(t0.val[1]), vget_high_f32(t1.val[1]));
}

// layer_norm (q NULL) or layer_norm_q8 on 4 rows of C (a multiple of 4) values. The row sums run
// with one row per lane, each in its own order; the outputs four columns at a time.
static void layer_norm4(const float *x, int C, const float *w, const float *b, float qinv, float *y, int8_t *q) {
    float32x4_t s = V(0.0f), v = V(0.0f), in[4], col[4];
    for (int i = 0; i < C; i += 4) {
        for (int j = 0; j < 4; j++) in[j] = LD(x + (size_t)j * C + i);
        transpose4f(in, col);
        for (int c = 0; c < 4; c++) s = ADD(s, col[c]);
    }
    float st[4], mean[4], inv[4];
    ST(st, s);
    for (int j = 0; j < 4; j++) mean[j] = st[j] / C;
    const float32x4_t m = LD(mean);
    for (int i = 0; i < C; i += 4) {
        for (int j = 0; j < 4; j++) in[j] = LD(x + (size_t)j * C + i);
        transpose4f(in, col);
        for (int c = 0; c < 4; c++) {
            const float32x4_t d = SUB(col[c], m);
            v = ADD(v, MUL(d, d));
        }
    }
    ST(st, v);
    for (int j = 0; j < 4; j++) inv[j] = 1.0f / sqrtf(st[j] / C + 1e-5f);
    for (int j = 0; j < 4; j++) {
        const float *xt = x + (size_t)j * C;
        const float32x4_t mj = V(mean[j]), iv = V(inv[j]);
        for (int i = 0; i < C; i += 4) {
            const float32x4_t t = ADD(MUL(MUL(SUB(LD(xt + i), mj), iv), LD(w + i)), LD(b + i));
            if (q) quant4(t, qinv, q + (size_t)j * C + i);
            else ST(y + (size_t)j * C + i, t);
        }
    }
}

int neon_f_layer_norm(const float *x, int T, int C, const float *w, const float *b, float qinv, float *y, int8_t *q) {
    if (C % 4) return 0;
    int t = 0;
    for (; t + 4 <= T; t += 4) layer_norm4(x + (size_t)t * C, C, w, b, qinv, q ? NULL : y + (size_t)t * C, q ? q + (size_t)t * C : NULL);
    return t;
}

// One row of the depthwise conv away from the ends: x = the TV_KERNEL input rows of C values,
// wt = the taps as [k][C].
int neon_f_dw_row(const float *x, int C, const float *wt, const float *bias, float inv, int8_t *q) {
    if (C % 8) return 0;
    for (int ch = 0; ch < C; ch += 8) {
        float32x4_t a = LD(bias + ch), b = LD(bias + ch + 4);
        for (int k = 0; k < TV_KERNEL; k++) {
            const size_t at = (size_t)k * C + ch;
            a = ADD(a, MUL(LD(wt + at), LD(x + at)));
            b = ADD(b, MUL(LD(wt + at + 4), LD(x + at + 4)));
        }
        quant4(a, inv, q + ch);
        quant4(b, inv, q + ch + 4);
    }
    return 1;
}

int neon_f_rotary(float *z, const float *cs, const float *sn, int n) {
    if (n % 4) return 0;
    for (int i = 0; i < n; i += 4) {
        float32x4x2_t p = vld2q_f32(z + 2 * i);
        const float32x4_t a = p.val[0], b = p.val[1], c = LD(cs + i), s = LD(sn + i);
        p.val[0] = SUB(MUL(a, c), MUL(b, s));
        p.val[1] = ADD(MUL(a, s), MUL(b, c));
        vst2q_f32(z + 2 * i, p);
    }
    return 1;
}

// ---------------------------------------------------------------- vocoder

int neon_dsp_phase_ok(const float *ph, int n) {
    uint32x4_t m = vdupq_n_u32(0);
    int i = 0;
    for (; i + 4 <= n; i += 4) m = vmaxq_u32(m, vandq_u32(vreinterpretq_u32_f32(LD(ph + i)), vdupq_n_u32(0x7fffffffu)));
    uint32x2_t h = vpmax_u32(vget_low_u32(m), vget_high_u32(m));
    uint32_t top = vget_lane_u32(vpmax_u32(h, h), 0);
    for (; i < n; i++) {
        union { float f; uint32_t u; } v = {ph[i]};
        if ((v.u & 0x7fffffffu) > top) top = v.u & 0x7fffffffu;
    }
    return top < 0x4AB71B00u;               // every |x| < 6e6: the quadrant rounding's range
}

// round(t) + MAGIC (|t| < 2^22)
AI float32x4_t round_magic(float32x4_t t) { return ADD(t, V(MAGIC)); }

// fast_expf
NOINLINE float32x4_t vexp(float32x4_t x) {
    x = vmaxq_f32(x, V(-87.0f));
    x = vminq_f32(x, V(88.0f));
    const float32x4_t y = round_magic(vmulq_n_f32(x, 1.44269504f)), n = SUB(y, V(MAGIC));
    const float32x4_t r = SUB(SUB(x, vmulq_n_f32(n, 0.693145752f)), vmulq_n_f32(n, 1.42860677e-6f));
    float32x4_t p = ADD(V(0.00833333377f), vmulq_n_f32(r, 0.00138888892f));
    p = ADD(V(0.0416666679f), MUL(r, p));
    p = ADD(V(0.166666672f), MUL(r, p));
    p = ADD(V(0.5f), MUL(r, p));
    p = ADD(V(1.0f), MUL(r, p));
    p = ADD(V(1.0f), MUL(r, p));
    // n << 23 is the rounded value's bit pattern shifted by 23 (the 0x4B400000 shifts out)
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vreinterpretq_s32_f32(y), 23)));
}

// fast_sincosf for |x| < 6e6: with q = k & 3, sin = sn, cs, -sn, -cs and cos = cs, -sn, -cs, sn
NOINLINE float32x4x2_t vsincos(float32x4_t x) {
    const float32x4_t y = round_magic(vmulq_n_f32(x, 0.636619772f)), k = SUB(y, V(MAGIC));
    const float32x4_t r = SUB(SUB(SUB(x, vmulq_n_f32(k, 1.57079601f)), vmulq_n_f32(k, 3.13916473e-07f)), vmulq_n_f32(k, 5.39030253e-15f));
    const float32x4_t r2 = MUL(r, r);
    const float32x4_t sn = ADD(r, MUL(MUL(r, r2), ADD(V(-0.166666657f), MUL(r2, ADD(V(0.00833330024f), vmulq_n_f32(r2, -0.000198409713f))))));
    float32x4_t cs = ADD(V(-0.00138867637f), vmulq_n_f32(r2, 2.43904487e-05f));
    cs = ADD(V(0.0416666418f), MUL(r2, cs));
    cs = ADD(V(-0.5f), MUL(r2, cs));
    cs = ADD(V(1.0f), MUL(r2, cs));
    const uint32x4_t q = vreinterpretq_u32_f32(y), one = vdupq_n_u32(1), sign = vdupq_n_u32(0x80000000u);
    const uint32x4_t swap = vceqq_u32(vandq_u32(q, one), one);
    const float32x4_t s = vbslq_f32(swap, cs, sn), c = vbslq_f32(swap, sn, cs);
    float32x4x2_t o;
    o.val[0] = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(s), vandq_u32(vshlq_n_u32(q, 30), sign)));
    o.val[1] = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(c), vandq_u32(vshlq_n_u32(vaddq_u32(q, one), 30), sign)));
    return o;
}

AI float32x4_t clamp_log(float32x4_t x) { return vminq_f32(vmaxq_f32(x, V(-14.0f)), V(6.0f)); }

void neon_dsp_response_h(const float *ar, const float *ai, const float *cr, const float *ci, float g, int n, float *rr,
                         float *ri) {
    for (int k = 0; k < n; k += 4) {
        float32x4_t x, ph;
        if (cr) {
            x = ADD(vmulq_n_f32(ADD(LD(ar + k), LD(cr + k)), 0.5f), V(g));
            ph = vmulq_n_f32(ADD(LD(ai + k), LD(ci + k)), 0.5f);
        } else {
            x = ADD(LD(ar + k), V(g));
            ph = LD(ai + k);
        }
        const float32x4_t mag = vexp(clamp_log(x));
        const float32x4x2_t sc = vsincos(ph);
        ST(rr + k, MUL(mag, sc.val[1]));
        ST(ri + k, MUL(mag, sc.val[0]));
    }
}

void neon_dsp_response_n(const float *ar, const float *ph_cos, const float *ph_sin, float g, int n, float *rr, float *ri) {
    for (int k = 0; k < n; k += 4) {
        const float32x4_t mag = vexp(clamp_log(ADD(LD(ar + k), V(g))));
        ST(rr + k, MUL(mag, LD(ph_cos + k)));
        ST(ri + k, MUL(mag, LD(ph_sin + k)));
    }
}

void neon_dsp_phase(const float *ai, int n, float *ph_sin, float *ph_cos) {
    for (int k = 0; k < n; k += 4) {
        const float32x4x2_t sc = vsincos(LD(ai + k));
        ST(ph_sin + k, sc.val[0]);
        ST(ph_cos + k, sc.val[1]);
    }
}

void neon_dsp_pulse_freq(float k0, float dk, int i0, int n, float *freq, float *inc) {
    const float at[4] = {(float)i0, (float)(i0 + 1), (float)(i0 + 2), (float)(i0 + 3)};
    float32x4_t i = LD(at);
    for (int j = 0; j < n; j += 4) {
        const float32x4_t f = vexp(ADD(V(k0), vmulq_n_f32(vmulq_n_f32(i, 1.0f / TV_HOP), dk)));
        ST(freq + j, f);
        ST(inc + j, vmulq_n_f32(f, 1.0f / TV_SAMPLE_RATE));
        i = ADD(i, V(4.0f));
    }
}

// floorf for 0 <= x < 2^22: the rounded value, less one where it rounded up
AI float32x4_t vfloor_pos(float32x4_t x) {
    const float32x4_t r = SUB(round_magic(x), V(MAGIC));
    return vbslq_f32(vcltq_f32(x, r), SUB(r, V(1.0f)), r);
}

void neon_dsp_pulse_trig(const float *phase, const float *harm, const float *whole, int n, float *den, float *s_core,
                         float *prod) {
    for (int j = 0; j < n; j += 4) {
        const float32x4_t ph = LD(phase + j), wh = LD(whole + j), th = vmulq_n_f32(ph, 6.28318531f);
        const float32x4x2_t half = vsincos(vmulq_n_f32(th, 0.5f));
        const float32x4_t u = MUL(ADD(wh, V(0.5f)), ph), v = MUL(ADD(wh, V(1.0f)), ph);
        const float32x4x2_t core = vsincos(vmulq_n_f32(SUB(u, vfloor_pos(u)), 6.28318531f));
        const float32x4x2_t top = vsincos(vmulq_n_f32(SUB(v, vfloor_pos(v)), 6.28318531f));
        ST(den + j, vmulq_n_f32(half.val[0], 2.0f));
        ST(s_core + j, core.val[0]);
        ST(prod + j, MUL(SUB(LD(harm + j), wh), top.val[1]));
    }
}

// Two radix-2 stages of cfft (len and 2 len, len >= 8) over butterflies k .. k + 3.
// w1: the twiddles of stage len (k < len / 2), w2: of stage 2 len (k < len).
void neon_dsp_fft2(float *re, float *im, int m, int len, const float *w1r, const float *w1i, const float *w2r,
                   const float *w2i) {
    const int half = len / 2;
    for (int k = 0; k < half; k += 4) {
        const float32x4_t ar = LD(w1r + k), ai = LD(w1i + k), br = LD(w2r + k), bi = LD(w2i + k);
        const float32x4_t cr = LD(w2r + k + half), ci = LD(w2i + k + half);
        for (int i = 0; i < m; i += 2 * len) {
            float *r0 = re + i + k, *i0 = im + i + k;
            float32x4_t x0r = LD(r0), x0i = LD(i0), x1r = LD(r0 + half), x1i = LD(i0 + half);
            float32x4_t x2r = LD(r0 + len), x2i = LD(i0 + len), x3r = LD(r0 + len + half), x3i = LD(i0 + len + half);
            float32x4_t tr = SUB(MUL(x1r, ar), MUL(x1i, ai)), ti = ADD(MUL(x1r, ai), MUL(x1i, ar));
            x1r = SUB(x0r, tr); x1i = SUB(x0i, ti); x0r = ADD(x0r, tr); x0i = ADD(x0i, ti);
            tr = SUB(MUL(x3r, ar), MUL(x3i, ai)); ti = ADD(MUL(x3r, ai), MUL(x3i, ar));
            x3r = SUB(x2r, tr); x3i = SUB(x2i, ti); x2r = ADD(x2r, tr); x2i = ADD(x2i, ti);
            tr = SUB(MUL(x2r, br), MUL(x2i, bi)); ti = ADD(MUL(x2r, bi), MUL(x2i, br));
            ST(r0 + len, SUB(x0r, tr)); ST(i0 + len, SUB(x0i, ti)); ST(r0, ADD(x0r, tr)); ST(i0, ADD(x0i, ti));
            tr = SUB(MUL(x3r, cr), MUL(x3i, ci)); ti = ADD(MUL(x3r, ci), MUL(x3i, cr));
            ST(r0 + len + half, SUB(x1r, tr)); ST(i0 + len + half, SUB(x1i, ti));
            ST(r0 + half, ADD(x1r, tr)); ST(i0 + half, ADD(x1i, ti));
        }
    }
}

// One radix-2 stage of cfft (len >= 8), twiddles w (k < len / 2).
void neon_dsp_fft1(float *re, float *im, int m, int len, const float *wr, const float *wi) {
    const int half = len / 2;
    for (int i = 0; i < m; i += len)
        for (int k = 0; k < half; k += 4) {
            const float32x4_t c = LD(wr + k), s = LD(wi + k);
            float *a = re + i + k, *ai = im + i + k;
            const float32x4_t br = LD(a + half), bi = LD(ai + half), xr = LD(a), xi = LD(ai);
            const float32x4_t tr = SUB(MUL(br, c), MUL(bi, s)), ti = ADD(MUL(br, s), MUL(bi, c));
            ST(a + half, SUB(xr, tr)); ST(ai + half, SUB(xi, ti));
            ST(a, ADD(xr, tr)); ST(ai, ADD(xi, ti));
        }
}

void neon_dsp_cmul(float *re, float *im, const float *rr, const float *ri, int n) {
    for (int k = 0; k < n; k += 4) {
        const float32x4_t a = LD(re + k), b = LD(im + k), c = LD(rr + k), d = LD(ri + k);
        ST(re + k, SUB(MUL(a, c), MUL(b, d)));
        ST(im + k, ADD(MUL(a, d), MUL(b, c)));
    }
}

void neon_dsp_mul(const float *a, const float *b, float *out, int n) {
    for (int i = 0; i < n; i += 4) ST(out + i, MUL(LD(a + i), LD(b + i)));
}

void neon_dsp_ola(float *ola, float *env, const float *seg, const float *window, const float *win2, int n) {
    for (int i = 0; i < n; i += 4) {
        ST(ola + i, ADD(LD(ola + i), MUL(LD(seg + i), LD(window + i))));
        ST(env + i, ADD(LD(env + i), LD(win2 + i)));
    }
}
