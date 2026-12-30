// Paired-single float loops of the Kanti Tiny engine (T21, T23), beside kt_ps.c. Built like
// mips_ps_float.c: -mfp64 -mpaired-single with the odd registers fixed, without LTO, and
// -mno-madd4 so that no product is fused: each lane does the scalar operations of kt.c in their
// order, so the samples are the same. Pointers must be 8-byte aligned.
#include "kt_kern.h"

typedef float v2 __attribute__((vector_size(8)));
typedef v2 v2a __attribute__((may_alias, aligned(8)));
typedef union { v2 v; uint32_t u[2]; float f[2]; } lanes;
#define V(x) ((v2){(x), (x)})
#define LD(p) (*(const v2a *)(p))
#define ST(p, x) (*(v2a *)(p) = (x))
#define AI static inline __attribute__((always_inline))
#define MAGIC 12582912.0f               // 1.5 * 2^23: t + MAGIC has round(t) in its low mantissa bits
// c < d ? a : b and c <= d ? a : b, per lane (the builtin compares its first two arguments and
// picks the fourth where true, the third where not)
#define SEL_LT(c, d, a, b) __builtin_mips_movt_c_lt_ps(c, d, b, a)
#define SEL_LE(c, d, a, b) __builtin_mips_movt_c_le_ps(c, d, b, a)

// the two lane sums of a and of b
AI v2 hsum(v2 a, v2 b) {
    typedef int v2i __attribute__((vector_size(8)));
    return __builtin_shuffle(a, b, (v2i){0, 2}) + __builtin_shuffle(a, b, (v2i){1, 3});
}

AI v2 round_magic(v2 t) {               // round(t) + MAGIC; the barriers keep the pair of operations
    __asm__("" : "+f"(t));
    v2 y = t + V(MAGIC);
    __asm__("" : "+f"(y));
    return y;
}

// kk_lin's epilogue for outputs o and o + 1 of J rows: acc holds, per row, two lane sums of each.
void kk_ps_out(float *y, int ys, int J, const float *acc, const float *sx, const float *sc, const float *bi, int two) {
    if (two && !(((uintptr_t)y | (uintptr_t)(ys * 4)) & 7)) {
        const v2 s = {sc[0], sc[1]}, b = {bi[0], bi[1]};
        int j = 0;
        for (; j + 4 <= J; j += 4) {        // 4 rows side by side: the FPU's latency is long
            const float *a = acc + 4 * j;
            const v2 r0 = hsum(LD(a), LD(a + 2)), r1 = hsum(LD(a + 4), LD(a + 6));
            const v2 r2 = hsum(LD(a + 8), LD(a + 10)), r3 = hsum(LD(a + 12), LD(a + 14));
            const v2 y0 = r0 * (V(sx[j]) * s) + b, y1 = r1 * (V(sx[j + 1]) * s) + b;
            const v2 y2 = r2 * (V(sx[j + 2]) * s) + b, y3 = r3 * (V(sx[j + 3]) * s) + b;
            ST(y + j * ys, y0); ST(y + (j + 1) * ys, y1); ST(y + (j + 2) * ys, y2); ST(y + (j + 3) * ys, y3);
        }
        for (; j < J; j++) ST(y + j * ys, hsum(LD(acc + 4 * j), LD(acc + 4 * j + 2)) * (V(sx[j]) * s) + b);
        return;
    }
    for (int j = 0; j < J; j++)
        for (int c = 0; c <= two; c++) y[j * ys + c] = (acc[4 * j + 2 * c] + acc[4 * j + 2 * c + 1]) * (sx[j] * sc[c]) + bi[c];
}

AI v2 vabs(v2 x) { return __builtin_mips_abs_ps(x); }
AI v2 vmax(v2 m, v2 a) { return SEL_LT(m, a, a, m); }

float kk_quant(const float *x, int n, int st, int8_t *q) {
    const int v2s = kk_ps_ok() && !((uintptr_t)x & 7);
    float m = 1e-20f;
    int i = 0;
    if (v2s) {
        v2 a = V(m), b = V(m), c = V(m), d = V(m);
        for (; i + 8 <= n; i += 8) {
            a = vmax(a, vabs(LD(x + i))); b = vmax(b, vabs(LD(x + i + 2)));
            c = vmax(c, vabs(LD(x + i + 4))); d = vmax(d, vabs(LD(x + i + 6)));
        }
        const lanes l = {.v = vmax(vmax(a, b), vmax(c, d))};
        m = kk_absmax_c(l.f, 0, 2, m);
    }
    m = kk_absmax_c(x, i, n, m);
    const float inv = 127.0f * kk_recip_c(m);
    i = 0;
    if (v2s) {
        const v2 g = V(inv), magic = V(MAGIC);
        for (; i + 8 <= n; i += 8) {            // the low byte of t + MAGIC is round(t)
            const lanes a = {.v = LD(x + i) * g + magic}, b = {.v = LD(x + i + 2) * g + magic};
            const lanes c = {.v = LD(x + i + 4) * g + magic}, d = {.v = LD(x + i + 6) * g + magic};
            q[i] = (int8_t)a.u[0]; q[i + 1] = (int8_t)a.u[1]; q[i + 2] = (int8_t)b.u[0]; q[i + 3] = (int8_t)b.u[1];
            q[i + 4] = (int8_t)c.u[0]; q[i + 5] = (int8_t)c.u[1]; q[i + 6] = (int8_t)d.u[0]; q[i + 7] = (int8_t)d.u[1];
        }
    }
    kk_round_c(x, inv, i, n, st, q);
    return m;
}

#define TAPS_MAX 9
#define TAPS_D 512
int kk_taps(float *t, int D, const float *z, int stride, const int8_t *w, int k, const float *ts) {
    static float wf[TAPS_MAX * TAPS_D] __attribute__((aligned(8)));
    static const int8_t *have;
    if (!kk_ps_ok() || k > TAPS_MAX || D > TAPS_D || (D & 1) || (stride & 1)) return 0;
    if (w != have) {                    // one pass's weights serve all its rows
        for (int i = 0; i < D; i++)
            for (int n = 0; n < k; n++) wf[n * D + i] = (float)w[i * k + n];
        have = w;
    }
    int i = 0;
    for (; i + 8 <= D; i += 8) {
        v2 a = V(0.0f), b = V(0.0f), c = V(0.0f), e = V(0.0f);
        for (int n = 0; n < k; n++) {
            const float *q = wf + n * D + i, *r = z + (size_t)n * stride + i;
            a += LD(q) * LD(r); b += LD(q + 2) * LD(r + 2); c += LD(q + 4) * LD(r + 4); e += LD(q + 6) * LD(r + 6);
        }
        ST(t + i, a * LD(ts + i)); ST(t + i + 2, b * LD(ts + i + 2)); ST(t + i + 4, c * LD(ts + i + 4)); ST(t + i + 6, e * LD(ts + i + 6));
    }
    for (; i < D; i += 2) {
        v2 v = V(0.0f);
        for (int n = 0; n < k; n++) v += LD(wf + n * D + i) * LD(z + (size_t)n * stride + i);
        ST(t + i, v * LD(ts + i));
    }
    return D;
}

// f_gelu on 2 values
AI void gelu2(float *h, const float *tab) {
    const v2 u = LD(h);
    v2 t = (u + V(6.0f)) * V(64.0f);
    t = SEL_LT(t, V(0.0f), V(0.0f), t);
    t = SEL_LT(V(768.0f), t, V(768.0f), t);
    v2 m = round_magic(t) - V(MAGIC);                       // nearest, then one less where that went up
    m = SEL_LT(t, m, m - V(1.0f), m);
    const lanes l = {round_magic(m)};
    const float *p0 = tab + (l.u[0] - 0x4B400000u), *p1 = tab + (l.u[1] - 0x4B400000u);
    const v2 a = {p0[0], p1[0]}, b = {p0[1], p1[1]};
    v2 r = a + (t - m) * (b - a);
    r = SEL_LE(u, V(-6.0f), V(0.0f), r);
    r = SEL_LE(V(6.0f), u, u, r);
    ST(h, r);
}

int kk_gelu(float *h, int n, const float *tab) {
    if (!kk_ps_ok()) return 0;
    int i = 0;
    for (; i + 8 <= n; i += 8) {                            // side by side: the FPU's latency is long
        gelu2(h + i, tab); gelu2(h + i + 2, tab); gelu2(h + i + 4, tab); gelu2(h + i + 6, tab);
    }
    for (; i + 2 <= n; i += 2) gelu2(h + i, tab);
    return i;
}

// Twiddles of the stages len = 16, 64, 256, 1024: per stage w1r, w1i, w2r, w2i, w3r, w3i, q each.
static float g_tw[6 * (4 + 16 + 64 + 256)] __attribute__((aligned(8)));

int kk_fft4(float *re, float *im, int nfft, int len, const float *sine) {
    static int made;
    if (!kk_ps_ok() || nfft != 1024) return 0;
    if (!made) {
        float *t = g_tw;
        for (int l = 16; l <= 1024; l <<= 2)
            for (int m = 1, q = l >> 2; m <= 3; m++, t += 2 * q)
                for (int k = 0; k < q; k++) {
                    const int a = m * k * (nfft / l);
                    t[k] = sine[a + 256];
                    t[q + k] = -sine[a];
                }
        made = 1;
    }
    const float *tw = g_tw;
    for (int l = 16; l < len; l <<= 2) tw += 6 * (l >> 2);
    const int q = len >> 2;
    for (int k = 0; k < q; k += 2) {
        const v2 w1r = LD(tw + k), w1i = LD(tw + q + k), w2r = LD(tw + 2 * q + k), w2i = LD(tw + 3 * q + k);
        const v2 w3r = LD(tw + 4 * q + k), w3i = LD(tw + 5 * q + k);
        for (float *pr = re + k, *pi = im + k; pr < re + nfft; pr += len, pi += len) {
            const v2 a0r = LD(pr), a0i = LD(pi), x1r = LD(pr + q), x1i = LD(pi + q);
            const v2 x2r = LD(pr + 2 * q), x2i = LD(pi + 2 * q), x3r = LD(pr + 3 * q), x3i = LD(pi + 3 * q);
            const v2 b1r = x1r * w1r - x1i * w1i, b1i = x1r * w1i + x1i * w1r;
            const v2 b2r = x2r * w2r - x2i * w2i, b2i = x2r * w2i + x2i * w2r;
            const v2 b3r = x3r * w3r - x3i * w3i, b3i = x3r * w3i + x3i * w3r;
            const v2 t0r = a0r + b2r, t0i = a0i + b2i, t1r = a0r - b2r, t1i = a0i - b2i;
            const v2 t2r = b1r + b3r, t2i = b1i + b3i, t3r = b1r - b3r, t3i = b1i - b3i;
            ST(pr, t0r + t2r); ST(pi, t0i + t2i); ST(pr + 2 * q, t0r - t2r); ST(pi + 2 * q, t0i - t2i);
            ST(pr + q, t1r + t3i); ST(pi + q, t1i - t3r); ST(pr + 3 * q, t1r - t3i); ST(pi + 3 * q, t1i + t3r);
        }
    }
    return q;
}

// f_exp on 2 values
static __attribute__((noinline)) v2 vexp(v2 x) {
    const v2 kf = x * V(1.44269504f);
    const lanes k = {round_magic(kf)};
    const v2 r = (kf - (k.v - V(MAGIC))) * V(0.693147182f);
    const v2 p = V(1.0f) + r * (V(1.0f) + r * (V(0.5f) + r * (V(0.166666672f) + r * (V(0.0416666679f) + r * V(0.00833333377f)))));
    lanes s;                            // 2^k, built from its exponent
    s.u[0] = (k.u[0] - 0x4B400000u + 127) << 23;
    s.u[1] = (k.u[1] - 0x4B400000u + 127) << 23;
    return p * s.v;
}

// s32 on 2 phases: the sine table, interpolated
AI v2 vsine(uint32_t p0, uint32_t p1, const float *sine) {
    const float *t0 = sine + (p0 >> 22), *t1 = sine + (p1 >> 22);
    const v2 a = {t0[0], t1[0]}, b = {t0[1], t1[1]};
    const v2 frac = (v2){(float)(int32_t)(p0 & 0x3FFFFF), (float)(int32_t)(p1 & 0x3FFFFF)} * V(2.38418579e-7f);
    return a + (b - a) * frac;
}

int kk_bins(float *yr, float *yi, const float *aN, const float *aH, const float *ph, const float *S, int nb, int v,
            const float *sine) {
    const int n = 512;
    if (!kk_ps_ok() || (nb & 1)) return 0;
    for (int b = 0; b < n; b += 2) {
        const v2 mn = vexp(LD(aN + b));
        v2 re = mn * LD(S + 2 * nb + b), im = mn * LD(S + 3 * nb + b);
        if (v) {
            const v2 m = vexp(LD(aH + b));
            const lanes l = {round_magic(LD(ph + b) * V(10430.3784f))};
            const uint32_t p0 = (l.u[0] - 0x4B400000u) << 16, p1 = (l.u[1] - 0x4B400000u) << 16;
            const v2 s = vsine(p0, p1, sine) * m, c = vsine(p0 + 0x40000000u, p1 + 0x40000000u, sine) * m;
            const v2 s0 = LD(S + b), s1 = LD(S + nb + b);
            re += c * s0 - s * s1;
            im += c * s1 + s * s0;
        }
        ST(yr + b, re);
        ST(yi + b, im);
    }
    return n;
}
