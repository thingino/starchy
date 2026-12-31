// NEON kernels of the Kanti Tiny engine, ARMv7 and AArch64. Same bits as kt_none.c: the int8
// products are exact, and the float loops do the scalar operations in their order with no fused
// multiply-add (the build has -ffp-contract=off). ARMv7 NEON flushes denormals where VFP does
// not; tests/arm checks the float kernels against the portable ones on tiny inputs.
#include "kt_neon.h"
#include "neon_dot.h"

#define AI static inline __attribute__((always_inline))
#define MAGIC 12582912.0f               // 1.5 * 2^23: t + MAGIC has round(t) in its low mantissa bits

// ---------------------------------------------------------------- matrices

void kk_unpack_neon(int bits, const uint8_t *b, int8_t *o, int n) {
    if (bits == 3) {
        const uint8x16_t seven = vdupq_n_u8(7);
        const int8x16_t four = vdupq_n_s8(4);
        for (; n--; b += 48) {
            const uint8x16_t l0 = vld1q_u8(b), l1 = vld1q_u8(b + 16), top = vld1q_u8(b + 32);
            // g: the two low bits from l0 or l1, the third from bit g of top
#define U3(l, g) do { \
    const uint8x16_t v = vshlq_u8(l, vdupq_n_s8(-2 * ((g) & 3))), t = vshlq_u8(top, vdupq_n_s8(-(g))); \
    vst1q_s8(o, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vsliq_n_u8(v, t, 2), seven)), four)); \
    o += 16; } while (0)
            U3(l0, 0); U3(l0, 1); U3(l0, 2); U3(l0, 3);
            U3(l1, 4); U3(l1, 5); U3(l1, 6); U3(l1, 7);
#undef U3
        }
    } else {
        const uint8x16_t low = vdupq_n_u8(15);
        const int8x16_t eight = vdupq_n_s8(8);
        for (; n--; b += 16, o += 32) {
            const uint8x16_t v = vld1q_u8(b);
            vst1q_s8(o, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, low)), eight));
            vst1q_s8(o + 16, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), eight));
        }
    }
}

void kk_lin_neon(const kk_layer *L, const int8_t *xq, const float *sx, int J, float *y, int ys) {
    static int8_t rows[8 * 1024];
    int blocks = 0, bytes = 0;
    const int st = L->st, out = L->out;
    const int g = L->bits == 8 ? 4 : kk_group(L, &blocks, &bytes);
    const int batch = g > 4 ? g : 4;                        // rows of one unpack, a multiple of 4
    // int16 lanes: 2 products per step, each at most 4 (3 bits), 8 (4 bits) or 128 times 127
    const int chunk = L->bits == 3 ? 32 : L->bits == 4 ? 16 : 1;
    const uint8_t *w = L->w;
    const int8_t *base = rows;
    for (int o = 0; o < out; o += 4) {
        const int nc = out - o < 4 ? out - o : 4;
        if (L->bits == 8) base = (const int8_t *)L->w + (size_t)o * st;
        else {
            if (!(o & (batch - 1)))
                for (int r = 0; r < batch && o + r < out; r += g, w += bytes) kk_unpack_neon(L->bits, w, rows + (size_t)r * st, blocks);
            base = rows + (size_t)(o & (batch - 1)) * st;
        }
        float sc[4] = {0}, bi[4] = {0};
        for (int c = 0; c < nc; c++) sc[c] = L->sc[o + c], bi[c] = L->bi[o + c];
        const float32x4_t vsc = vld1q_f32(sc), vbi = vld1q_f32(bi);
        for (int j = 0; j < J; j += 4) {
            const int nr = J - j < 4 ? J - j : 4;
            const int8_t *x0 = xq + (size_t)j * st, *x1 = nr > 1 ? x0 + st : x0, *x2 = nr > 2 ? x0 + 2 * st : x0;
            const int8_t *x3 = nr > 3 ? x0 + 3 * st : x0;
            int32x4_t a[4];
            for (int c = 0; c < 4; c++) a[c] = c < nc ? neon_dot_1x4(base + (size_t)c * st, x0, x1, x2, x3, st, chunk) : vdupq_n_s32(0);
            int32x4_t r[4];
            neon_transpose4(a, r);                          // a[output][row] to r[row][output]
            for (int i = 0; i < nr; i++) {
                const float32x4_t v = vaddq_f32(vmulq_f32(vcvtq_f32_s32(r[i]), vmulq_n_f32(vsc, sx[j + i])), vbi);
                float *d = y + (size_t)(j + i) * ys + o;
                if (nc == 4) vst1q_f32(d, v);
                else {
                    float t[4];
                    vst1q_f32(t, v);
                    for (int c = 0; c < nc; c++) d[c] = t[c];
                }
            }
        }
    }
}

float kk_quant_neon(const float *x, int n, int st, int8_t *q) {
    float m = 1e-20f;
    int i = 0;
    float32x4_t a = vdupq_n_f32(m), b = a;
    for (; i + 8 <= n; i += 8) {
        const float32x4_t u = vabsq_f32(vld1q_f32(x + i)), v = vabsq_f32(vld1q_f32(x + i + 4));
        a = vmaxq_f32(a, u);                                // x has no NaN
        b = vmaxq_f32(b, v);
    }
    float l[8];
    vst1q_f32(l, a);
    vst1q_f32(l + 4, b);
    m = kk_absmax_c(l, 0, 8, m);
    m = kk_absmax_c(x, i, n, m);
    const float inv = 127.0f * kk_recip_c(m);
    const float32x4_t magic = vdupq_n_f32(MAGIC);
    for (i = 0; i + 8 <= n; i += 8) {                       // the low byte of t + MAGIC is round(t)
        const int32x4_t u = vreinterpretq_s32_f32(vaddq_f32(vmulq_n_f32(vld1q_f32(x + i), inv), magic));
        const int32x4_t v = vreinterpretq_s32_f32(vaddq_f32(vmulq_n_f32(vld1q_f32(x + i + 4), inv), magic));
        vst1_s8(q + i, vmovn_s16(vcombine_s16(vmovn_s32(u), vmovn_s32(v))));
    }
    kk_round_c(x, inv, i, n, st, q);
    return m;
}

#define TAPS_MAX 9
#define TAPS_D 512

int kk_taps_neon(float *t, int D, const float *z, int stride, const int8_t *w, int k, const float *ts) {
    static float wf[TAPS_MAX * TAPS_D] __attribute__((aligned(16)));
    static const int8_t *have;
    if (k > TAPS_MAX || D > TAPS_D || (D & 7)) return 0;
    if (w != have) {                    // one pass's weights serve all its rows
        for (int i = 0; i < D; i++)
            for (int n = 0; n < k; n++) wf[n * D + i] = (float)w[i * k + n];
        have = w;
    }
    for (int i = 0; i < D; i += 8) {
        float32x4_t a = vdupq_n_f32(0.0f), b = a;
        for (int n = 0; n < k; n++) {
            const float *q = wf + n * D + i, *r = z + (size_t)n * stride + i;
            a = vaddq_f32(a, vmulq_f32(vld1q_f32(q), vld1q_f32(r)));
            b = vaddq_f32(b, vmulq_f32(vld1q_f32(q + 4), vld1q_f32(r + 4)));
        }
        vst1q_f32(t + i, vmulq_f32(a, vld1q_f32(ts + i)));
        vst1q_f32(t + i + 4, vmulq_f32(b, vld1q_f32(ts + i + 4)));
    }
    return D;
}

// tab[i[lane]] and the entry after it, for 4 lanes
AI float32x4x2_t pairs(const float *tab, int32x4_t i) {
    return vuzpq_f32(vcombine_f32(vld1_f32(tab + vgetq_lane_s32(i, 0)), vld1_f32(tab + vgetq_lane_s32(i, 1))),
                     vcombine_f32(vld1_f32(tab + vgetq_lane_s32(i, 2)), vld1_f32(tab + vgetq_lane_s32(i, 3))));
}

// f_gelu in two passes over a block: all the table indices first, so that the integer loads of the
// second pass do not wait on NEON stores just made (slow on the Cortex-A9).
#define GELU_BLOCK 256
int kk_gelu_neon(float *h, int n, const float *tab) {
    static int32_t at[GELU_BLOCK] __attribute__((aligned(16)));
    static float t[GELU_BLOCK] __attribute__((aligned(16)));
    const float32x4_t six = vdupq_n_f32(6.0f), nsix = vdupq_n_f32(-6.0f), zero = vdupq_n_f32(0.0f);
    const int done = n & ~3;
    for (int i0 = 0; i0 < done; i0 += GELU_BLOCK) {
        const int m = done - i0 < GELU_BLOCK ? done - i0 : GELU_BLOCK;
        float *p = h + i0;
        for (int i = 0; i < m; i += 4) {
            const float32x4_t v = vmulq_n_f32(vaddq_f32(vld1q_f32(p + i), six), 64.0f);
            vst1q_f32(t + i, v);
            vst1q_s32(at + i, vminq_s32(vmaxq_s32(vcvtq_s32_f32(v), vdupq_n_s32(0)), vdupq_n_s32(768)));
        }
        for (int i = 0; i < m; i += 4) {
            const float32x4_t u = vld1q_f32(p + i);
            const float32x4_t f = vsubq_f32(vld1q_f32(t + i), vcvtq_f32_s32(vld1q_s32(at + i)));
            const float32x4x2_t e = vuzpq_f32(vcombine_f32(vld1_f32(tab + at[i]), vld1_f32(tab + at[i + 1])),
                                              vcombine_f32(vld1_f32(tab + at[i + 2]), vld1_f32(tab + at[i + 3])));
            float32x4_t r = vaddq_f32(e.val[0], vmulq_f32(f, vsubq_f32(e.val[1], e.val[0])));
            r = vbslq_f32(vcleq_f32(u, nsix), zero, r);
            vst1q_f32(p + i, vbslq_f32(vcgeq_f32(u, six), u, r));
        }
    }
    return done;
}

// Twiddles of the stages len = 16, 64, 256, 1024: per stage w1r, w1i, w2r, w2i, w3r, w3i, len / 4 each.
static float g_tw[6 * (4 + 16 + 64 + 256)] __attribute__((aligned(16)));

int kk_fft4_neon(float *re, float *im, int nfft, int len, const float *sine) {
    static int made;
    if (nfft != 1024) return 0;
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
#define LD(p) vld1q_f32(p)
#define MUL vmulq_f32
#define ADD vaddq_f32
#define SUB vsubq_f32
    for (float *base_r = re, *base_i = im; base_r < re + nfft; base_r += len, base_i += len)
        for (int k = 0; k < q; k += 4) {
            float *pr = base_r + k, *pi = base_i + k;
            const float32x4_t w1r = LD(tw + k), w1i = LD(tw + q + k), w2r = LD(tw + 2 * q + k), w2i = LD(tw + 3 * q + k);
            const float32x4_t w3r = LD(tw + 4 * q + k), w3i = LD(tw + 5 * q + k);
            const float32x4_t a0r = LD(pr), a0i = LD(pi), x1r = LD(pr + q), x1i = LD(pi + q);
            const float32x4_t x2r = LD(pr + 2 * q), x2i = LD(pi + 2 * q), x3r = LD(pr + 3 * q), x3i = LD(pi + 3 * q);
            const float32x4_t b1r = SUB(MUL(x1r, w1r), MUL(x1i, w1i)), b1i = ADD(MUL(x1r, w1i), MUL(x1i, w1r));
            const float32x4_t b2r = SUB(MUL(x2r, w2r), MUL(x2i, w2i)), b2i = ADD(MUL(x2r, w2i), MUL(x2i, w2r));
            const float32x4_t b3r = SUB(MUL(x3r, w3r), MUL(x3i, w3i)), b3i = ADD(MUL(x3r, w3i), MUL(x3i, w3r));
            const float32x4_t t0r = ADD(a0r, b2r), t0i = ADD(a0i, b2i), t1r = SUB(a0r, b2r), t1i = SUB(a0i, b2i);
            const float32x4_t t2r = ADD(b1r, b3r), t2i = ADD(b1i, b3i), t3r = SUB(b1r, b3r), t3i = SUB(b1i, b3i);
            vst1q_f32(pr, ADD(t0r, t2r)); vst1q_f32(pi, ADD(t0i, t2i));
            vst1q_f32(pr + 2 * q, SUB(t0r, t2r)); vst1q_f32(pi + 2 * q, SUB(t0i, t2i));
            vst1q_f32(pr + q, ADD(t1r, t3i)); vst1q_f32(pi + q, SUB(t1i, t3r));
            vst1q_f32(pr + 3 * q, SUB(t1r, t3i)); vst1q_f32(pi + 3 * q, ADD(t1i, t3r));
        }
    return q;
}

// the integer f_round(x) leaves in the low bits of x + MAGIC, and that sum's bits
AI int32x4_t magic_bits(float32x4_t x) { return vreinterpretq_s32_f32(vaddq_f32(x, vdupq_n_f32(MAGIC))); }

// f_exp on 4 values
AI float32x4_t vexp(float32x4_t x) {
    const float32x4_t kf = vmulq_n_f32(x, 1.44269504f), one = vdupq_n_f32(1.0f);
    const int32x4_t k = vsubq_s32(magic_bits(kf), vdupq_n_s32(0x4B400000));
    const float32x4_t r = vmulq_n_f32(vsubq_f32(kf, vcvtq_f32_s32(k)), 0.693147182f);
    float32x4_t p = vaddq_f32(vdupq_n_f32(0.0416666679f), vmulq_n_f32(r, 0.00833333377f));
    p = vaddq_f32(vdupq_n_f32(0.166666672f), vmulq_f32(r, p));
    p = vaddq_f32(vdupq_n_f32(0.5f), vmulq_f32(r, p));
    p = vaddq_f32(one, vmulq_f32(r, p));
    p = vaddq_f32(one, vmulq_f32(r, p));
    return vmulq_f32(p, vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23)));
}

// s32 on 4 phases: the sine table, interpolated
AI float32x4_t vsine(uint32x4_t p, const float *sine) {
    const float32x4x2_t t = pairs(sine, vreinterpretq_s32_u32(vshrq_n_u32(p, 22)));
    const float32x4_t frac = vmulq_n_f32(vcvtq_f32_s32(vreinterpretq_s32_u32(vandq_u32(p, vdupq_n_u32(0x3FFFFF)))), 2.38418579e-7f);
    return vaddq_f32(t.val[0], vmulq_f32(vsubq_f32(t.val[1], t.val[0]), frac));
}

int kk_bins_neon(float *yr, float *yi, const float *aN, const float *aH, const float *ph, const float *S, int nb, int v,
                 const float *sine) {
    const int n = 512;
    for (int b = 0; b < n; b += 4) {
        const float32x4_t mn = vexp(vld1q_f32(aN + b));
        float32x4_t re = vmulq_f32(mn, vld1q_f32(S + 2 * nb + b)), im = vmulq_f32(mn, vld1q_f32(S + 3 * nb + b));
        if (v) {
            const float32x4_t m = vexp(vld1q_f32(aH + b));
            const uint32x4_t p = vshlq_n_u32(vreinterpretq_u32_s32(magic_bits(vmulq_n_f32(vld1q_f32(ph + b), 10430.3784f))), 16);
            const float32x4_t s = vmulq_f32(vsine(p, sine), m), c = vmulq_f32(vsine(vaddq_u32(p, vdupq_n_u32(0x40000000u)), sine), m);
            const float32x4_t s0 = vld1q_f32(S + b), s1 = vld1q_f32(S + nb + b);
            re = vaddq_f32(re, vsubq_f32(vmulq_f32(c, s0), vmulq_f32(s, s1)));
            im = vaddq_f32(im, vaddq_f32(vmulq_f32(c, s1), vmulq_f32(s, s0)));
        }
        vst1q_f32(yr + b, re);
        vst1q_f32(yi + b, im);
    }
    return n;
}
