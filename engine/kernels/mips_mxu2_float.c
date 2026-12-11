// MXU2 versions of the engine's float loops (kern_float.h): the vocoder's (tv_dsp.c) and the
// transformer's (tv.c). Built with -mmxu2 -DTV_MXU2 (starchy/build.sh t31). Each loop does exactly
// the operations of the portable loop it stands in for, in the same order per element (fused where
// that loop compiles to madd.s), so the results are bit-identical.
#include "kern_float.h"
#include "tv_kernels.h"
#include <math.h>
#include <stdint.h>
#include <mxu2.h>

// ---------------------------------------------------------------- vocoder (tv_dsp.c)
// Same operations in the same order as the scalar loops (no fused multiply-add),
// so results are bit-identical to the scalar build on the same CPU.
#include <mxu2.h>
typedef v4f32 v4f_ua __attribute__((aligned(1), may_alias));
#define VLD(p) (*(const v4f_ua *)(p))
#define VST(p, v) (*(v4f_ua *)(p) = (v))
#define VADD __builtin_mxu2_fadd_w
#define VSUB __builtin_mxu2_fsub_w
#define VMUL __builtin_mxu2_fmul_w
// The same two functions on 4 values: per lane exactly the scalar operations (every Horner step
// is a fused multiply-add, as GCC compiles the scalar code to madd.s/msub.s; the range reduction
// is products then subtractions, unfused). rintf becomes a round-to-nearest-even conversion and
// back, which differs from it only in the sign of a zero that is then multiplied or shifted away.
#define VC(x) ((v4f32){x, x, x, x})
#define VFMA __builtin_mxu2_fmadd_w                 // a + b * c, one rounding
// a - b * c with the product rounded first. Written as VSUB(a, VMUL(b, c)) GCC merges the two
// into a fused fmsubw, which is not what the scalar mul.s + sub.s gives; the sign flip on the
// product keeps them apart.
#define VNEGS(x) ((v4f32)__builtin_mxu2_xorv((v16i8)(x), (v16i8)__builtin_mxu2_mfcpu_w(INT32_MIN)))
#define VSUBMUL(a, b, c) VADD(a, VNEGS(VMUL(b, c)))
typedef v4i32 v4i_ua __attribute__((aligned(1), may_alias));

static inline __attribute__((always_inline)) v4f32 vexp4(v4f32 x) {
    x = __builtin_mxu2_fmin_w(__builtin_mxu2_fmax_w(x, VC(-87.0f)), VC(88.0f));
    v4i32 ni = tv_vcvtsws(VMUL(x, VC(1.44269504f)));
    v4f32 n = tv_vcvtssw(ni);
    v4f32 r = VSUBMUL(VSUBMUL(x, n, VC(0.693145752f)), n, VC(1.42860677e-6f));
    v4f32 p = VFMA(VC(0.00833333377f), r, VC(0.00138888892f));
    p = VFMA(VC(0.0416666679f), p, r);
    p = VFMA(VC(0.166666672f), p, r);
    p = VFMA(VC(0.5f), p, r);
    p = VFMA(VC(1.0f), p, r);
    p = VFMA(VC(1.0f), p, r);
    return (v4f32)__builtin_mxu2_add_w((v4i32)p, __builtin_mxu2_slli_w(ni, 23));
}

static inline __attribute__((always_inline)) void vsincos4(v4f32 x, v4f32 *s, v4f32 *c) {
    v4i32 ki = tv_vcvtsws(VMUL(x, VC(0.636619772f)));
    v4f32 k = tv_vcvtssw(ki);
    v4f32 r = VSUBMUL(VSUBMUL(VSUBMUL(x, k, VC(1.57079601f)), k, VC(3.13916473e-07f)), k, VC(5.39030253e-15f));
    v4f32 r2 = VMUL(r, r);
    v4f32 sp = VFMA(VC(0.00833330024f), r2, VC(-0.000198409713f));
    v4f32 cp = VFMA(VC(-0.00138867637f), r2, VC(2.43904487e-05f));
    v4f32 r3 = VMUL(r, r2);
    cp = VFMA(VC(0.0416666418f), cp, r2);
    sp = VFMA(VC(-0.166666657f), sp, r2);
    cp = VFMA(VC(-0.5f), cp, r2);
    v4f32 sn = VFMA(r, sp, r3);
    v4f32 cs = VFMA(VC(1.0f), cp, r2);
    // quadrant q = k & 3: sin = sn, cs, -sn, -cs and cos = cs, -sn, -cs, sn
    const v16i8 sign = (v16i8)__builtin_mxu2_mfcpu_w(INT32_MIN);
    v16i8 odd = (v16i8)__builtin_mxu2_srai_w(__builtin_mxu2_slli_w(ki, 31), 31);
    v16i8 swap = __builtin_mxu2_andv(__builtin_mxu2_xorv((v16i8)sn, (v16i8)cs), odd);
    v16i8 sneg = __builtin_mxu2_andv((v16i8)__builtin_mxu2_slli_w(ki, 30), sign);
    v16i8 cneg = __builtin_mxu2_andv((v16i8)__builtin_mxu2_slli_w(__builtin_mxu2_add_w(ki, __builtin_mxu2_mfcpu_w(1)), 30), sign);
    *s = (v4f32)__builtin_mxu2_xorv(__builtin_mxu2_xorv((v16i8)sn, swap), sneg);
    *c = (v4f32)__builtin_mxu2_xorv(__builtin_mxu2_xorv((v16i8)cs, swap), cneg);
}

// MXU2 code in leaf functions only (vector registers do not survive calls), no memcpy from loops.
#define DSP_LEAF __attribute__((noinline, optimize("no-tree-loop-distribute-patterns")))
#define VSHUF(a, b, c) ((v4f32)__builtin_mxu2_shufv((v16i8)(a), (v16i8)(b), c))
#define VNEG(x) ((v4f32)__builtin_mxu2_xorv((v16i8)(x), sign))
// shufv(a, b, c)[i] = (c[i] & 1 ? a : b)[c[i] >> 1]; lanes of the result:
static const v16i8 F_EVEN = {1, 3, 5, 7, 17, 19, 21, 23, 0, 2, 4, 6, 16, 18, 20, 22};           // a0 a2 b0 b2
static const v16i8 F_ODD = {9, 11, 13, 15, 25, 27, 29, 31, 8, 10, 12, 14, 24, 26, 28, 30};      // a1 a3 b1 b3
static const v16i8 F_ILVL = {1, 3, 5, 7, 0, 2, 4, 6, 9, 11, 13, 15, 8, 10, 12, 14};             // a0 b0 a1 b1
static const v16i8 F_ILVH = {17, 19, 21, 23, 16, 18, 20, 22, 25, 27, 29, 31, 24, 26, 28, 30};   // a2 b2 a3 b3
static const v16i8 F_LO = {1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14};               // a0 a1 b0 b1
static const v16i8 F_HI = {17, 19, 21, 23, 25, 27, 29, 31, 16, 18, 20, 22, 24, 26, 28, 30};     // a2 a3 b2 b3
static const v16i8 F_02 = {1, 3, 5, 7, 0, 2, 4, 6, 17, 19, 21, 23, 16, 18, 20, 22};             // a0 b0 a2 b2
static const v16i8 F_13 = {9, 11, 13, 15, 8, 10, 12, 14, 25, 27, 29, 31, 24, 26, 28, 30};       // a1 b1 a3 b3

// a3 a2 a1 a0
static inline __attribute__((always_inline)) v4f32 vrev(v4f32 a) {
    const v16i8 c = {25, 27, 29, 31, 17, 19, 21, 23, 9, 11, 13, 15, 1, 3, 5, 7};
    return VSHUF(a, a, c);
}

// The scalar butterfly as GCC compiles it: tr = re_b * wr - round(im_b * wi) and
// ti = re_b * wi + round(im_b * wr), the first product of each fused.
#define BFLY(ar, ai, br, bi, wr, wi) do { \
    v4f32 t_a = VMUL(bi, wr), t_b = VMUL(bi, wi); \
    v4f32 t_i = VFMA(t_a, br, wi), t_r = VFMA(VNEG(t_b), br, wr); \
    br = VSUB(ar, t_r); bi = VSUB(ai, t_i); ar = VADD(ar, t_r); ai = VADD(ai, t_i); \
} while (0)

// The first two stages of cfft (len 2 and 4) in one pass over 8 values. w: wr, wi of stage 1
// in every lane, then {wr0, wr1, wr0, wr1}, {wi0, wi1, wi0, wi1} of stage 2.
static DSP_LEAF void cfft_first2_mxu2(float *re, float *im, int m, const float *w) {
    const v16i8 even = F_EVEN, odd = F_ODD, c02 = F_02, c13 = F_13, lo = F_LO, hi = F_HI;
    const v16i8 sign = (v16i8)__builtin_mxu2_mfcpu_w(INT32_MIN);
    const v4f32 wr1 = VLD(w), wi1 = VLD(w + 4), wr2 = VLD(w + 8), wi2 = VLD(w + 12);
    for (int i = 0; i < m; i += 8) {
        v4f32 r0 = VLD(re + i), r1 = VLD(re + i + 4), i0 = VLD(im + i), i1 = VLD(im + i + 4);
        v4f32 ar = VSHUF(r0, r1, even), br = VSHUF(r0, r1, odd), ai = VSHUF(i0, i1, even), bi = VSHUF(i0, i1, odd);
        BFLY(ar, ai, br, bi, wr1, wi1);
        // positions 0 1 4 5 against 2 3 6 7
        v4f32 cr = VSHUF(ar, br, c02), dr = VSHUF(ar, br, c13), ci = VSHUF(ai, bi, c02), di = VSHUF(ai, bi, c13);
        BFLY(cr, ci, dr, di, wr2, wi2);
        VST(re + i, VSHUF(cr, dr, lo)); VST(re + i + 4, VSHUF(cr, dr, hi));
        VST(im + i, VSHUF(ci, di, lo)); VST(im + i + 4, VSHUF(ci, di, hi));
    }
}

// rfft: zr[k] = x[2k], zi[k] = x[2k+1] (m % 4 == 0)
static DSP_LEAF void rfft_split_mxu2(const float *x, int m, float *zr, float *zi) {
    const v16i8 even = F_EVEN, odd = F_ODD;
    for (int k = 0; k < m; k += 4) {
        v4f32 a = VLD(x + 2 * k), b = VLD(x + 2 * k + 4);
        VST(zr + k, VSHUF(a, b, even));
        VST(zi + k, VSHUF(a, b, odd));
    }
}

// rfft: bins k0 .. k0+n-1 (1 <= k, k + n <= m, n % 4 == 0) from the complex FFT z of size m.
static DSP_LEAF void rfft_bins_mxu2(const float *zr, const float *zi, const float *rw_re, const float *rw_im, int m, int k0, int n, float *re, float *im) {
    const v4f32 half = VC(0.5f), mhalf = VC(-0.5f);
    for (int k = k0; k < k0 + n; k += 4) {
        v4f32 ra = VLD(zr + k), ia = VLD(zi + k), rb = vrev(VLD(zr + m - k - 3)), ib = vrev(VLD(zi + m - k - 3));
        v4f32 wr = VLD(rw_re + k), wi = VLD(rw_im + k);
        v4f32 orr = VMUL(VADD(ia, ib), half), oi = VMUL(VSUB(ra, rb), mhalf);
        v4f32 t1 = VMUL(oi, wr), t2 = VMUL(orr, wr), t3 = VMUL(oi, wi);
        v4f32 a = VFMA(t1, VSUB(ia, ib), half), b = VFMA(t2, VADD(ra, rb), half);
        VST(im + k, VFMA(a, orr, wi));
        VST(re + k, VADD(b, VNEGS(t3)));                 // b - t3, t3 already rounded
    }
}

// irfft: z[k] for k0 .. k0+n-1 (1 <= k, n % 4 == 0) from the bins.
static DSP_LEAF void irfft_bins_mxu2(const float *re, const float *im, const float *rw_re, const float *rw_im, int m, int k0, int n, float *zr, float *zi) {
    const v16i8 sign = (v16i8)__builtin_mxu2_mfcpu_w(INT32_MIN);
    const v4f32 half = VC(0.5f);
    for (int k = k0; k < k0 + n; k += 4) {
        v4f32 ar = VLD(re + k), ai = VLD(im + k), br = vrev(VLD(re + m - k - 3)), bm = vrev(VLD(im + m - k - 3));
        v4f32 wr = VLD(rw_re + k), wi = VNEG(VLD(rw_im + k));
        v4f32 ei = VMUL(VSUB(ai, bm), half), di = VMUL(VADD(ai, bm), half), dr = VMUL(VSUB(ar, br), half);
        v4f32 t1 = VMUL(wi, di), t2 = VMUL(wr, di);
        v4f32 orr = VFMA(VNEG(t1), dr, wr), oi = VFMA(t2, dr, wi);
        VST(zi + k, VADD(orr, ei));
        VST(zr + k, VFMA(VNEG(oi), VADD(br, ar), half));
    }
}

// irfft: x[2k] = zr[k] * inv, x[2k+1] = zi[k] * inv
static DSP_LEAF void irfft_join_mxu2(const float *zr, const float *zi, int m, float inv_, float *x) {
    const v16i8 il = F_ILVL, ih = F_ILVH;
    const v4f32 inv = __builtin_mxu2_mffpu_w(inv_);
    for (int k = 0; k < m; k += 4) {
        v4f32 a = VMUL(VLD(zr + k), inv), b = VMUL(VLD(zi + k), inv);
        VST(x + 2 * k, VSHUF(a, b, il));
        VST(x + 2 * k + 4, VSHUF(a, b, ih));
    }
}

// One radix-2 stage (len, half = len / 2 >= 4) with the stage's twiddles (k < half).
static DSP_LEAF void fft_stage_mxu2(float *re, float *im, int m, int len, const float *twr, const float *twi) {
    const int half = len / 2;
    for (int i = 0; i < m; i += len)
        for (int k = 0; k < half; k += 4) {
            v4f32 wr = VLD(twr + k), wi = VLD(twi + k);
            float *ra = re + i + k, *ia = im + i + k, *rb = ra + half, *ib = ia + half;
            v4f32 br = VLD(rb), bi = VLD(ib), ar = VLD(ra), ai = VLD(ia);
            v4f32 tr = VSUB(VMUL(br, wr), VMUL(bi, wi)), ti = VADD(VMUL(br, wi), VMUL(bi, wr));
            VST(rb, VSUB(ar, tr)); VST(ib, VSUB(ai, ti));
            VST(ra, VADD(ar, tr)); VST(ia, VADD(ai, ti));
        }
}

// pulse_next for a run of samples inside one frame, in stages over arrays: frequencies (vector),
// phase accumulation and harmonic counts (scalar: a double recurrence and a division), the three
// sines/cosines (vector), the final divisions and square root (scalar). Each value goes through
// the operations of pulse_next in the same order; (harmonics - whole) * c_top is rounded before
// it is added, as in the scalar code.
#define PULSE_BLOCK 128

static DSP_LEAF void pulse_freq_mxu2(float k0_, float dk_, int i0, int n, float *freq, float *inc) {
    const v4f32 k0 = __builtin_mxu2_mffpu_w(k0_), dk = __builtin_mxu2_mffpu_w(dk_);
    const v4i32 four = __builtin_mxu2_mfcpu_w(4);
    v4i32 iv = __builtin_mxu2_add_w(__builtin_mxu2_mfcpu_w(i0), (v4i32){0, 1, 2, 3});
    for (int j = 0; j < n; j += 4) {
        v4f32 w = VMUL(tv_vcvtssw(iv), VC(1.0f / TV_HOP));
        v4f32 f = vexp4(VFMA(k0, w, dk));
        VST(freq + j, f);
        VST(inc + j, VMUL(f, VC(1.0f / TV_SAMPLE_RATE)));
        iv = __builtin_mxu2_add_w(iv, four);
    }
}

static inline __attribute__((always_inline)) v4f32 vfloor_pos(v4f32 x) {     // floorf for 0 <= x < 2^31
    return tv_vcvtssw(tv_vtruncsws(x));
}

static DSP_LEAF void pulse_trig_mxu2(const float *phase, const float *harm, const float *whole, int n, float *den, float *s_core, float *prod) {
    for (int j = 0; j < n; j += 4) {
        v4f32 ph = VLD(phase + j), wh = VLD(whole + j), s_half, c_half, sc, cc, s_top, c_top;
        v4f32 th = VMUL(VC(6.28318531f), ph);
        vsincos4(VMUL(VC(0.5f), th), &s_half, &c_half);
        v4f32 u = VMUL(VADD(wh, VC(0.5f)), ph), v = VMUL(VADD(wh, VC(1.0f)), ph);
        u = VSUB(u, vfloor_pos(u));
        v = VSUB(v, vfloor_pos(v));
        vsincos4(VMUL(VC(6.28318531f), u), &sc, &cc);
        vsincos4(VMUL(VC(6.28318531f), v), &s_top, &c_top);
        VST(den + j, VADD(s_half, s_half));
        VST(s_core + j, sc);
        VST(prod + j, VMUL(VSUB(VLD(harm + j), wh), c_top));
    }
}
// The frame responses for bins 0 .. n-1 (n % 4 == 0), the loops of response() below 4 bins at a time.
// Harmonic branch; cr/ci NULL: one frame, else the mean of two frames.
static DSP_LEAF void response_h_mxu2(const float *ar, const float *ai, const float *cr, const float *ci, float g_, int n, float *rr, float *ri) {
    const v4f32 g = __builtin_mxu2_mffpu_w(g_);
    for (int k = 0; k < n; k += 4) {
        v4f32 x, ph, sn, cs;
        if (cr) {
            x = VFMA(g, VC(0.5f), VADD(VLD(ar + k), VLD(cr + k)));
            ph = VMUL(VC(0.5f), VADD(VLD(ai + k), VLD(ci + k)));
        } else {
            x = VADD(VLD(ar + k), g);
            ph = VLD(ai + k);
        }
        v4f32 mag = vexp4(__builtin_mxu2_fmin_w(__builtin_mxu2_fmax_w(x, VC(-14.0f)), VC(6.0f)));
        vsincos4(ph, &sn, &cs);
        VST(rr + k, VMUL(mag, cs));
        VST(ri + k, VMUL(mag, sn));
    }
}

static DSP_LEAF void response_n_mxu2(const float *ar, const float *ph_cos, const float *ph_sin, float g_, int n, float *rr, float *ri) {
    const v4f32 g = __builtin_mxu2_mffpu_w(g_);
    for (int k = 0; k < n; k += 4) {
        v4f32 mag = vexp4(__builtin_mxu2_fmin_w(__builtin_mxu2_fmax_w(VADD(VLD(ar + k), g), VC(-14.0f)), VC(6.0f)));
        VST(rr + k, VMUL(mag, VLD(ph_cos + k)));
        VST(ri + k, VMUL(mag, VLD(ph_sin + k)));
    }
}

static DSP_LEAF void phase_mxu2(const float *ai, int n, float *ph_sin, float *ph_cos) {
    for (int k = 0; k < n; k += 4) {
        v4f32 sn, cs;
        vsincos4(VLD(ai + k), &sn, &cs);
        VST(ph_sin + k, sn);
        VST(ph_cos + k, cs);
    }
}

// out = a * b (n % 4 == 0)
static DSP_LEAF void mul_mxu2(const float *a, const float *b, float *out, int n) {
    for (int i = 0; i < n; i += 4) VST(out + i, VMUL(VLD(a + i), VLD(b + i)));
}

// (re, im) *= (rr, ri) for n % 4 == 0 bins
static DSP_LEAF void cmul_mxu2(float *re_, float *im_, const float *rr_, const float *ri_, int n) {
    for (int k = 0; k < n; k += 4) {
        v4f32 re = VLD(re_ + k), im = VLD(im_ + k), rr = VLD(rr_ + k), ri = VLD(ri_ + k);
        VST(re_ + k, VSUB(VMUL(re, rr), VMUL(im, ri)));
        VST(im_ + k, VADD(VMUL(re, ri), VMUL(im, rr)));
    }
}

// ola += seg * window, env += win2 (n % 4 == 0)
static DSP_LEAF void ola_mxu2(float *ola, float *env, const float *seg, const float *window, const float *win2, int n) {
    for (int i = 0; i < n; i += 4) {
        VST(ola + i, VADD(VLD(ola + i), VMUL(VLD(seg + i), VLD(window + i))));
        VST(env + i, VADD(VLD(env + i), VLD(win2 + i)));
    }
}

void kern_dsp_begin(void) {}
int kern_dsp_phase_ok(const float *ph, int n) { (void)ph; (void)n; return 1; }

int kern_dsp_fft_first2(float *re, float *im, int m, const float *tw_re, const float *tw_im, float sign) {
    if (m < 8) return 0;
    float w[16] __attribute__((aligned(16)));
    const float wi0 = sign * tw_im[0], wi1 = sign * tw_im[m / 4];
    for (int i = 0; i < 4; i++) w[i] = tw_re[0], w[4 + i] = wi0;
    w[8] = w[10] = tw_re[0], w[9] = w[11] = tw_re[m / 4];
    w[12] = w[14] = wi0, w[13] = w[15] = wi1;
    cfft_first2_mxu2(re, im, m, w);
    return 1;
}

int kern_dsp_fft_stage(float *re, float *im, int m, int len, const float *wr, const float *wi) {
    if (len / 2 < 4) return 0;
    fft_stage_mxu2(re, im, m, len, wr, wi);
    return 1;
}

int kern_dsp_fft_stage2(float *re, float *im, int m, int len, const float *w1r, const float *w1i, const float *w2r, const float *w2i) {
    (void)re; (void)im; (void)m; (void)len; (void)w1r; (void)w1i; (void)w2r; (void)w2i;
    return 0;
}

int kern_dsp_rfft_split(const float *x, int m, float *zr, float *zi) {
    if (m < 8) return 0;
    rfft_split_mxu2(x, m, zr, zi);
    return 1;
}

int kern_dsp_rfft_bins(const float *zr, const float *zi, const float *rw_re, const float *rw_im, int m, float *re, float *im) {
    if (m < 8) return 0;
    const int k1 = 1 + ((m - 1) & ~3);
    rfft_bins_mxu2(zr, zi, rw_re, rw_im, m, 1, k1 - 1, re, im);
    return k1;
}

int kern_dsp_irfft_bins(const float *re, const float *im, const float *rw_re, const float *rw_im, int m, float *zr, float *zi) {
    if (m < 8) return 0;
    const int k1 = 1 + ((m - 1) & ~3);
    irfft_bins_mxu2(re, im, rw_re, rw_im, m, 1, k1 - 1, zr, zi);
    return k1;
}

int kern_dsp_irfft_join(const float *zr, const float *zi, int m, float inv, float *x) {
    if (m < 8) return 0;
    irfft_join_mxu2(zr, zi, m, inv, x);
    return 1;
}

int kern_dsp_pulse_step(void) { return 4; }
void kern_dsp_pulse_freq(float k0, float dk, int i0, int n, float *freq, float *inc) { pulse_freq_mxu2(k0, dk, i0, n, freq, inc); }
void kern_dsp_pulse_trig(const float *phase, const float *harm, const float *whole, int n, float *den, float *s_core, float *prod) {
    pulse_trig_mxu2(phase, harm, whole, n, den, s_core, prod);
}

int kern_dsp_bins(int bins) { return (bins - 1) & ~3; }
void kern_dsp_response_h(const float *ar, const float *ai, const float *cr, const float *ci, float g, int n, float *rr, float *ri) {
    response_h_mxu2(ar, ai, cr, ci, g, n, rr, ri);
}
void kern_dsp_response_n(const float *ar, const float *ph_cos, const float *ph_sin, float g, int n, float *rr, float *ri) {
    response_n_mxu2(ar, ph_cos, ph_sin, g, n, rr, ri);
}
void kern_dsp_phase(const float *ai, int n, float *ph_sin, float *ph_cos) { phase_mxu2(ai, n, ph_sin, ph_cos); }

int kern_dsp_mul(const float *a, const float *b, float *out, int n) {
    mul_mxu2(a, b, out, n & ~3);
    return n & ~3;
}
int kern_dsp_cmul(float *re, float *im, const float *rr, const float *ri, int n) {
    cmul_mxu2(re, im, rr, ri, n & ~3);
    return n & ~3;
}
int kern_dsp_ola(float *ola, float *env, const float *seg, const float *window, const float *win2, int n) {
    ola_mxu2(ola, env, seg, window, win2, n & ~3);
    return n & ~3;
}

// ---------------------------------------------------------------- MXU2 versions of the float loops (T31)
// Each does exactly the operations of the scalar loop it stands in for, in the same order per
// element (fused where the scalar code compiles to madd.s), so the results are bit-identical.
#include <mxu2.h>
typedef v4f32 v4f_ua __attribute__((aligned(1), may_alias));
typedef v16i8 v16b_ua __attribute__((aligned(1), may_alias));
#define FLD(p) (*(const v4f_ua *)(p))
#define FST(p, v) (*(v4f_ua *)(p) = (v))
#define SHUF(a, b, c) __builtin_mxu2_shufv((v16i8)(a), (v16i8)(b), c)
// shufv(a, b, c)[i] = (c[i] & 1 ? a : b)[c[i] >> 1]
static const v16i8 SH_ILVL = {1, 3, 5, 7, 0, 2, 4, 6, 9, 11, 13, 15, 8, 10, 12, 14};            // a0 b0 a1 b1
static const v16i8 SH_ILVH = {17, 19, 21, 23, 16, 18, 20, 22, 25, 27, 29, 31, 24, 26, 28, 30};  // a2 b2 a3 b3
static const v16i8 SH_LO = {1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14};              // a0 a1 b0 b1
static const v16i8 SH_HI = {17, 19, 21, 23, 25, 27, 29, 31, 16, 18, 20, 22, 24, 26, 28, 30};    // a2 a3 b2 b3
static const v16i8 SH_EVEN = {1, 3, 5, 7, 17, 19, 21, 23, 0, 2, 4, 6, 16, 18, 20, 22};          // a0 a2 b0 b2
static const v16i8 SH_ODD = {9, 11, 13, 15, 25, 27, 29, 31, 8, 10, 12, 14, 24, 26, 28, 30};     // a1 a3 b1 b3
static const v16i8 SH_BYTE0 = {1, 9, 17, 25, 0, 8, 16, 24, 0, 0, 0, 0, 0, 0, 0, 0};             // low bytes of a's, then b's lanes

// 16 floats -> 16 codes: tv_quant on 4 vectors, level by level.
#define QUANT16(f0, f1, f2, f3, inv, dst) do { \
    const v4f32 q_lo = {-127.0f, -127.0f, -127.0f, -127.0f}, q_hi = {127.0f, 127.0f, 127.0f, 127.0f}; \
    f0 = __builtin_mxu2_fmul_w(f0, inv); f1 = __builtin_mxu2_fmul_w(f1, inv); f2 = __builtin_mxu2_fmul_w(f2, inv); f3 = __builtin_mxu2_fmul_w(f3, inv); \
    f0 = __builtin_mxu2_fmax_w(f0, q_lo); f1 = __builtin_mxu2_fmax_w(f1, q_lo); f2 = __builtin_mxu2_fmax_w(f2, q_lo); f3 = __builtin_mxu2_fmax_w(f3, q_lo); \
    f0 = __builtin_mxu2_fmin_w(f0, q_hi); f1 = __builtin_mxu2_fmin_w(f1, q_hi); f2 = __builtin_mxu2_fmin_w(f2, q_hi); f3 = __builtin_mxu2_fmin_w(f3, q_hi); \
    v4i32 q_0 = tv_vcvtsws(f0), q_1 = tv_vcvtsws(f1), q_2 = tv_vcvtsws(f2), q_3 = tv_vcvtsws(f3); \
    v16i8 q_a = SHUF(q_0, q_1, pk), q_b = SHUF(q_2, q_3, pk); \
    *(v16b_ua *)(dst) = SHUF(q_a, q_b, lo64); \
} while (0)

static TV_KERNEL_FN void quantize_mxu2(const float *x, int n, float inv_, int8_t *q) {       // n % 16 == 0
    const v16i8 pk = SH_BYTE0, lo64 = SH_LO;
    const v4f32 inv = __builtin_mxu2_mffpu_w(inv_);
    for (int i = 0; i < n; i += 16) {
        v4f32 f0 = FLD(x + i), f1 = FLD(x + i + 4), f2 = FLD(x + i + 8), f3 = FLD(x + i + 12);
        QUANT16(f0, f1, f2, f3, inv, q + i);
    }
}

// 4 rows side by side, one row per lane: element i of the 4 rows as a vector (4 elements per step).
#define LN_COLUMNS(i) \
    v4f32 r0 = FLD(x + (i)), r1 = FLD(x + stride + (i)), r2 = FLD(x + 2 * stride + (i)), r3 = FLD(x + 3 * stride + (i)); \
    v4f32 u0 = (v4f32)SHUF(r0, r1, il), u1 = (v4f32)SHUF(r0, r1, ih), u2 = (v4f32)SHUF(r2, r3, il), u3 = (v4f32)SHUF(r2, r3, ih); \
    v4f32 c0 = (v4f32)SHUF(u0, u2, lo), c1 = (v4f32)SHUF(u0, u2, hi), c2 = (v4f32)SHUF(u1, u3, lo), c3 = (v4f32)SHUF(u1, u3, hi)

// sum[j] = x[j][0] + x[j][1] + ... in this order, for 4 rows (the order is the result).
static TV_KERNEL_FN void ln_sum4_mxu2(const float *x, size_t stride, int C, float *sum) {
    const v16i8 il = SH_ILVL, ih = SH_ILVH, lo = SH_LO, hi = SH_HI;
    v4f32 acc = (v4f32)__builtin_mxu2_mfcpu_w(0);     // a {0.0f, ...} literal is miscompiled (register left unset)
    for (int i = 0; i < C; i += 4) {
        LN_COLUMNS(i);
        acc = __builtin_mxu2_fadd_w(acc, c0); acc = __builtin_mxu2_fadd_w(acc, c1);
        acc = __builtin_mxu2_fadd_w(acc, c2); acc = __builtin_mxu2_fadd_w(acc, c3);
    }
    FST(sum, acc);
}

// var[j] = sum over i, in order, of (x[j][i] - mean[j])^2 accumulated with fused multiply-add.
static TV_KERNEL_FN void ln_var4_mxu2(const float *x, size_t stride, int C, const float *mean, float *var) {
    const v16i8 il = SH_ILVL, ih = SH_ILVH, lo = SH_LO, hi = SH_HI;
    const v4f32 m = FLD(mean);
    v4f32 acc = (v4f32)__builtin_mxu2_mfcpu_w(0);     // a {0.0f, ...} literal is miscompiled (register left unset)
    for (int i = 0; i < C; i += 4) {
        LN_COLUMNS(i);
        c0 = __builtin_mxu2_fsub_w(c0, m); c1 = __builtin_mxu2_fsub_w(c1, m); c2 = __builtin_mxu2_fsub_w(c2, m); c3 = __builtin_mxu2_fsub_w(c3, m);
        acc = __builtin_mxu2_fmadd_w(acc, c0, c0); acc = __builtin_mxu2_fmadd_w(acc, c1, c1);
        acc = __builtin_mxu2_fmadd_w(acc, c2, c2); acc = __builtin_mxu2_fmadd_w(acc, c3, c3);
    }
    FST(var, acc);
}

// y = (x - mean) * inv * w + b for `rows` rows (C % 16 == 0); to float, or with qinv to int8 codes.
#define LN_OUT16(i) \
    v4f32 f0 = FLD(xr + (i)), f1 = FLD(xr + (i) + 4), f2 = FLD(xr + (i) + 8), f3 = FLD(xr + (i) + 12); \
    f0 = __builtin_mxu2_fsub_w(f0, m); f1 = __builtin_mxu2_fsub_w(f1, m); f2 = __builtin_mxu2_fsub_w(f2, m); f3 = __builtin_mxu2_fsub_w(f3, m); \
    f0 = __builtin_mxu2_fmul_w(f0, s); f1 = __builtin_mxu2_fmul_w(f1, s); f2 = __builtin_mxu2_fmul_w(f2, s); f3 = __builtin_mxu2_fmul_w(f3, s); \
    f0 = __builtin_mxu2_fmadd_w(FLD(b + (i)), f0, FLD(w + (i))); f1 = __builtin_mxu2_fmadd_w(FLD(b + (i) + 4), f1, FLD(w + (i) + 4)); \
    f2 = __builtin_mxu2_fmadd_w(FLD(b + (i) + 8), f2, FLD(w + (i) + 8)); f3 = __builtin_mxu2_fmadd_w(FLD(b + (i) + 12), f3, FLD(w + (i) + 12))

static TV_KERNEL_FN void ln_out_mxu2(const float *x, int rows, int C, const float *mean, const float *inv, const float *w, const float *b, float *y) {
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * C;
        float *yr = y + (size_t)r * C;
        const v4f32 m = __builtin_mxu2_mffpu_w(mean[r]), s = __builtin_mxu2_mffpu_w(inv[r]);
        for (int i = 0; i < C; i += 16) {
            LN_OUT16(i);
            FST(yr + i, f0); FST(yr + i + 4, f1); FST(yr + i + 8, f2); FST(yr + i + 12, f3);
        }
    }
}

static TV_KERNEL_FN void ln_outq_mxu2(const float *x, int rows, int C, const float *mean, const float *inv, const float *w, const float *b, float qinv_,
                                      int8_t *q) {
    const v16i8 pk = SH_BYTE0, lo64 = SH_LO;
    const v4f32 qinv = __builtin_mxu2_mffpu_w(qinv_);
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * C;
        int8_t *qr = q + (size_t)r * C;
        const v4f32 m = __builtin_mxu2_mffpu_w(mean[r]), s = __builtin_mxu2_mffpu_w(inv[r]);
        for (int i = 0; i < C; i += 16) {
            LN_OUT16(i);
            QUANT16(f0, f1, f2, f3, qinv, qr + i);
        }
    }
}

// Depthwise conv row with all TV_KERNEL taps in range, then tv_quant: 16 channels at a time,
// v = bias, then v += w[k] * x[k] (fused) for k = 0 .. 6. x: the row 3 positions back; wt: [k][C].
static TV_KERNEL_FN void dw_row_mxu2(const float *x, size_t stride, int C, const float *wt, const float *bias, float inv_, int8_t *q) {
    const v16i8 pk = SH_BYTE0, lo64 = SH_LO;
    const v4f32 inv = __builtin_mxu2_mffpu_w(inv_);
    for (int i = 0; i < C; i += 16) {
        v4f32 f0 = FLD(bias + i), f1 = FLD(bias + i + 4), f2 = FLD(bias + i + 8), f3 = FLD(bias + i + 12);
        const float *xk = x + i, *wk = wt + i;
        for (int k = 0; k < TV_KERNEL; k++, xk += stride, wk += C) {
            f0 = __builtin_mxu2_fmadd_w(f0, FLD(wk), FLD(xk)); f1 = __builtin_mxu2_fmadd_w(f1, FLD(wk + 4), FLD(xk + 4));
            f2 = __builtin_mxu2_fmadd_w(f2, FLD(wk + 8), FLD(xk + 8)); f3 = __builtin_mxu2_fmadd_w(f3, FLD(wk + 12), FLD(xk + 12));
        }
        QUANT16(f0, f1, f2, f3, inv, q + i);
    }
}

// Rotary on `n` consecutive (even, odd) pairs of z with n cos/sin values (n % 4 == 0):
// z[2i] = a * cs - b * sn, z[2i+1] = a * sn + b * cs, each as one product then a fused multiply-add.
static TV_KERNEL_FN void rotary_mxu2(float *z, const float *cs, const float *sn, int n) {
    const v16i8 ev = SH_EVEN, od = SH_ODD, il = SH_ILVL, ih = SH_ILVH;
    const v16i8 sign = (v16i8)__builtin_mxu2_mfcpu_w(INT32_MIN);
    for (int i = 0; i < n; i += 4) {
        v4f32 z0 = FLD(z + 2 * i), z1 = FLD(z + 2 * i + 4), c = FLD(cs + i), s = FLD(sn + i);
        v4f32 a = (v4f32)SHUF(z0, z1, ev), b = (v4f32)SHUF(z0, z1, od);
        v4f32 bs = __builtin_mxu2_fmul_w(b, s), bc = __builtin_mxu2_fmul_w(b, c);
        bs = (v4f32)__builtin_mxu2_xorv((v16i8)bs, sign);                 // a * cs - bs = a * cs + (-bs)
        v4f32 e = __builtin_mxu2_fmadd_w(bs, a, c), o = __builtin_mxu2_fmadd_w(bc, a, s);
        FST(z + 2 * i, (v4f32)SHUF(e, o, il)); FST(z + 2 * i + 4, (v4f32)SHUF(e, o, ih));
    }
}

int kern_f_quantize(const float *x, int n, float inv, int8_t *q) {
    quantize_mxu2(x, n & ~15, inv, q);
    return n & ~15;
}

int kern_f_layer_norm(const float *x, int T, int C, const float *w, const float *b, float qinv, float *y, int8_t *q) {
    int t = 0;
    for (; C % 16 == 0 && t + 4 <= T; t += 4) {
        const float *xt = x + (size_t)t * C;
        float mean[4] __attribute__((aligned(16))), var[4] __attribute__((aligned(16))), inv[4];
        ln_sum4_mxu2(xt, C, C, mean);
        for (int j = 0; j < 4; j++) mean[j] /= C;
        ln_var4_mxu2(xt, C, C, mean, var);
        for (int j = 0; j < 4; j++) inv[j] = 1.0f / sqrtf(var[j] / C + 1e-5f);
        if (q) ln_outq_mxu2(xt, 4, C, mean, inv, w, b, qinv, q + (size_t)t * C);
        else ln_out_mxu2(xt, 4, C, mean, inv, w, b, y + (size_t)t * C);
    }
    return t;
}

int kern_f_dw_row(const float *x, int C, const float *wt, const float *bias, float inv, int8_t *q) {
    if (C % 16) return 0;
    dw_row_mxu2(x, C, C, wt, bias, inv, q);
    return 1;
}

int kern_f_rotary(float *z, const float *cs, const float *sn, int n) {
    if (n % 4) return 0;
    rotary_mxu2(z, cs, sn, n);
    return 1;
}
