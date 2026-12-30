// MXU2 kernels of the Kanti Tiny engine (XBurst1: T10, T20, T30, T31, T32). Same bits as
// kt_none.c: integer sums are exact, and every float operation is the scalar one, unfused.
//
// Rules (engine/tv_kernels.h): vector registers do not survive calls, so vector code is in leaf
// functions; la1q needs aligned addresses; GCC merges fmul_w + fadd_w into fmadd_w, which the
// scalar build (-mno-madd4) does not do, so products are added through a sign flip (vmadd). No
// float/int conversion instructions: a T10L converts one lane wrongly, and the values here fit
// the add-a-magic-number conversions.
#include "kt_kern.h"
#include <mxu2.h>
#include <stddef.h>

typedef v16i8 v16i8_ua __attribute__((aligned(1), may_alias));
typedef v4f32 v4f_ua __attribute__((aligned(1), may_alias));
#define LDB(p) (*(const v16i8_ua *)(p))
#define LDF(p) (*(const v4f_ua *)(p))
#define STF(p, v) (*(v4f_ua *)(p) = (v))
#define LEAF __attribute__((noinline, optimize("no-schedule-insns", "no-schedule-insns2", "no-tree-loop-distribute-patterns")))
#define AI static inline __attribute__((always_inline))

#define VF(x) __builtin_mxu2_mffpu_w(x)
#define VW(x) __builtin_mxu2_mfcpu_w(x)
#define VADD __builtin_mxu2_fadd_w
#define VSUB __builtin_mxu2_fsub_w
#define VMUL __builtin_mxu2_fmul_w
#define VADDI __builtin_mxu2_add_w
AI v4f32 vneg(v4f32 x) { return (v4f32)__builtin_mxu2_xorv((v16i8)x, (v16i8)VW(INT32_MIN)); }
// a + b, where b is a product: written as a subtraction so that it is not fused.
AI v4f32 vaddp(v4f32 a, v4f32 product) { return VSUB(a, vneg(product)); }
// (float)i for |i| < 2^22
AI v4f32 vitof(v4i32 i) { return VSUB((v4f32)VADDI(i, VW(0x4B400000)), (v4f32)VW(0x4B400000)); }

void kk_init(void) {}

// shufv(a, b, c)[i] = (c[i] & 1 ? a : b)[c[i] >> 1]
static int g_mxu2_zero;             // read through volatile: unknown to the compiler
static const v16i8 SH_E = {1, 3, 5, 7, 17, 19, 21, 23, 0, 2, 4, 6, 16, 18, 20, 22};
static const v16i8 SH_O = {9, 11, 13, 15, 25, 27, 29, 31, 8, 10, 12, 14, 24, 26, 28, 30};

// ---------------------------------------------------------------- weights

#define UNPACK3(G, S) do { \
        v16i8 v_ = (v16i8)__builtin_mxu2_andv((v16i8)__builtin_mxu2_srli_b(G, S), three); \
        v16i8 h_ = (v16i8)__builtin_mxu2_andv((v16i8)__builtin_mxu2_srli_b(q2, bit), one); \
        h_ = __builtin_mxu2_slli_b(h_, 2); \
        *(v16i8 *)o = __builtin_mxu2_sub_b(__builtin_mxu2_orv(v_, h_), four); \
        o += 16; bit++; \
    } while (0)

static LEAF void unpack3(const uint8_t *b, int8_t *o, int n) {
    const v16i8 three = (v16i8)__builtin_mxu2_mfcpu_b(3), one = (v16i8)__builtin_mxu2_mfcpu_b(1), four = (v16i8)__builtin_mxu2_mfcpu_b(4);
    for (; n--; b += 48) {
        const v16i8 q0 = LDB(b), q1 = LDB(b + 16), q2 = LDB(b + 32);
        int bit = 0;
        UNPACK3(q0, 0); UNPACK3(q0, 2); UNPACK3(q0, 4); UNPACK3(q0, 6);
        UNPACK3(q1, 0); UNPACK3(q1, 2); UNPACK3(q1, 4); UNPACK3(q1, 6);
    }
}

static LEAF void unpack4(const uint8_t *b, int8_t *o, int n) {
    const v16i8 low = (v16i8)__builtin_mxu2_mfcpu_b(15), eight = (v16i8)__builtin_mxu2_mfcpu_b(8);
    for (; n--; b += 16, o += 32) {
        const v16i8 q = LDB(b);
        *(v16i8 *)o = __builtin_mxu2_sub_b((v16i8)__builtin_mxu2_andv(q, low), eight);
        *(v16i8 *)(o + 16) = __builtin_mxu2_sub_b((v16i8)__builtin_mxu2_srli_b(q, 4), eight);
    }
}

void kk_unpack(int bits, const uint8_t *b, int8_t *o, int n) {
    if (bits == 3) unpack3(b, o, n);
    else unpack4(b, o, n);
}

// ---------------------------------------------------------------- matmul

// The four lane sums of four int32 vectors.
AI v4i32 pair_sums(v4i32 a, v4i32 b, v16i8 e, v16i8 o) {
    return VADDI((v4i32)__builtin_mxu2_shufv((v16i8)a, (v16i8)b, e), (v4i32)__builtin_mxu2_shufv((v16i8)a, (v16i8)b, o));
}

#define DOT __builtin_mxu2_dotps_h
#define ADDH __builtin_mxu2_add_h
#define ROWS(OP, k) \
    do { \
        const v16i8 p0 = LDB(x0 + (k)), p1 = LDB(x1 + (k)), p2 = LDB(x2 + (k)), p3 = LDB(x3 + (k)); \
        const v16i8 r0 = LDB(w0 + (k)), r1 = LDB(w1 + (k)), r2 = LDB(w2 + (k)), r3 = LDB(w3 + (k)); \
        OP(a00, p0, r0); OP(a10, p1, r0); OP(a20, p2, r0); OP(a30, p3, r0); \
        OP(a01, p0, r1); OP(a11, p1, r1); OP(a21, p2, r1); OP(a31, p3, r1); \
        OP(a02, p0, r2); OP(a12, p1, r2); OP(a22, p2, r2); OP(a32, p3, r2); \
        OP(a03, p0, r3); OP(a13, p1, r3); OP(a23, p2, r3); OP(a33, p3, r3); \
    } while (0)
#define SET(a, p, r) a = DOT(p, r)
#define ACC(a, p, r) a = ADDH(a, DOT(p, r))
#define WIDEN(s, a) s = VADDI(s, __builtin_mxu2_dotps_w(a, ones))

// Row j of the tile: the sums of x row j with 4 weight rows, then (float)sum * (sx * sc) + bi.
#define EPI(J, s0, s1, s2, s3) do { \
        const v4i32 sum_ = pair_sums(pair_sums(s0, s1, e, o), pair_sums(s2, s3, e, o), e, o); \
        STF(y##J, vaddp(bi, VMUL(vitof(sum_), VMUL(VF(sx[J]), sc)))); \
    } while (0)

// 4 input rows x 4 weight rows of st int8. The int16 lanes take `run` steps of 16 before they
// are added out: run * 2 * 127 * max|w| <= 32767.
static LEAF void tile(const int8_t *x0, const int8_t *x1, const int8_t *x2, const int8_t *x3, const int8_t *w0,
                      const int8_t *w1, const int8_t *w2, const int8_t *w3, int st, int run, const float *sx,
                      const float *scp, const float *bip, float *y0, float *y1, float *y2, float *y3) {
    const v16i8 e = SH_E, o = SH_O;
    const v8i16 ones = {1, 1, 1, 1, 1, 1, 1, 1};
    v4i32 s00 = VW(0), s01 = s00, s02 = s00, s03 = s00, s10 = s00, s11 = s00, s12 = s00, s13 = s00;
    v4i32 s20 = s00, s21 = s00, s22 = s00, s23 = s00, s30 = s00, s31 = s00, s32 = s00, s33 = s00;
    for (int k0 = 0; k0 < st; k0 += run * 16) {
        const int end = k0 + run * 16 < st ? k0 + run * 16 : st;
        v8i16 a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33;
        ROWS(SET, k0);
        for (int k = k0 + 16; k < end; k += 16) ROWS(ACC, k);
        WIDEN(s00, a00); WIDEN(s01, a01); WIDEN(s02, a02); WIDEN(s03, a03);
        WIDEN(s10, a10); WIDEN(s11, a11); WIDEN(s12, a12); WIDEN(s13, a13);
        WIDEN(s20, a20); WIDEN(s21, a21); WIDEN(s22, a22); WIDEN(s23, a23);
        WIDEN(s30, a30); WIDEN(s31, a31); WIDEN(s32, a32); WIDEN(s33, a33);
    }
    const v4f32 sc = LDF(scp), bi = LDF(bip);
    EPI(0, s00, s01, s02, s03);
    EPI(1, s10, s11, s12, s13);
    EPI(2, s20, s21, s22, s23);
    EPI(3, s30, s31, s32, s33);
}

#define GMAX 8                      // weight rows unpacked together
void kk_lin(const kk_layer *L, const int8_t *xq, const float *sx, int J, float *y, int ys) {
    static int8_t rows[GMAX * 1024] __attribute__((aligned(16)));
    const int st = L->st, out = L->out;
    int blocks = 0, bytes = 0, g = 4, per = 1;
    if (L->bits != 8) {
        per = kk_group(L, &blocks, &bytes);         // rows per unpack; g: rows per pass, a multiple of 4
        g = per > 4 ? per : 4;
    }
    const int run = L->bits == 3 ? 32 : L->bits == 4 ? 16 : 1;
    const uint8_t *w = L->w;
    float sxp[16], tmp[4][4];
    for (int j = 0; j < 16; j++) sxp[j] = sx[j < J ? j : J - 1];
    for (int o0 = 0; o0 < out; o0 += g) {
        const int8_t *base = L->bits == 8 ? (const int8_t *)L->w + (size_t)o0 * st : rows;
        for (int done = 0; L->bits != 8 && done < g && o0 + done < out; done += per, w += bytes)
            kk_unpack(L->bits, w, rows + done * st, blocks);
        for (int n = 0; n < g && o0 + n < out; n += 4) {
            const int o = o0 + n, cols = out - o < 4 ? out - o : 4;
            const int8_t *wr[4];
            float sc[4], bi[4];
            for (int c = 0; c < 4; c++) {
                const int cc = c < cols ? c : cols - 1;
                wr[c] = base + (size_t)(n + cc) * st;
                sc[c] = L->sc[o + cc];
                bi[c] = L->bi[o + cc];
            }
            for (int j = 0; j < J; j += 4) {
                const int rn = J - j < 4 ? J - j : 4;
                const int8_t *xr[4];
                float *yr[4];
                for (int r = 0; r < 4; r++) {
                    xr[r] = xq + (size_t)(j + (r < rn ? r : rn - 1)) * st;
                    yr[r] = r < rn && cols == 4 ? y + (size_t)(j + r) * ys + o : tmp[r];
                }
                tile(xr[0], xr[1], xr[2], xr[3], wr[0], wr[1], wr[2], wr[3], st, run, sxp + j, sc, bi,
                     yr[0], yr[1], yr[2], yr[3]);
                if (cols != 4)
                    for (int r = 0; r < rn; r++)
                        for (int c = 0; c < cols; c++) y[(size_t)(j + r) * ys + o + c] = tmp[r][c];
            }
        }
    }
}

// ---------------------------------------------------------------- quantize

static LEAF float quant_mxu2(const float *x, int n4, float *m4) {
    const v4i32 abs = VW(0x7fffffff);
    v4f32 m = VF(1e-20f);
    for (int i = 0; i < n4; i += 4) m = __builtin_mxu2_fmax_w(m, (v4f32)__builtin_mxu2_andv((v16i8)LDF(x + i), (v16i8)abs));
    STF(m4, m);
    return 0;
}

static LEAF void round_mxu2(const float *x, float inv, int n16, int8_t *q) {
    // the low byte of each int32 lane: a0 a1 a2 a3 b0 b1 b2 b3, then the two halves together
    const v16i8 c1 = {1, 9, 17, 25, 0, 8, 16, 24, 1, 9, 17, 25, 0, 8, 16, 24};
    const v16i8 c2 = {1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14};
    const v4f32 vinv = VF(inv), magic = (v4f32)VW(0x4B400000);
    for (int i = 0; i < n16; i += 16) {
        const v4f32 a = vaddp(magic, VMUL(LDF(x + i), vinv)), b = vaddp(magic, VMUL(LDF(x + i + 4), vinv));
        const v4f32 c = vaddp(magic, VMUL(LDF(x + i + 8), vinv)), d = vaddp(magic, VMUL(LDF(x + i + 12), vinv));
        const v16i8 ab = __builtin_mxu2_shufv((v16i8)a, (v16i8)b, c1), cd = __builtin_mxu2_shufv((v16i8)c, (v16i8)d, c1);
        *(v16i8_ua *)(q + i) = __builtin_mxu2_shufv(ab, cd, c2);
    }
}

float kk_quant(const float *x, int n, int st, int8_t *q) {
    float m4[4];
    const int n4 = n & ~3, n16 = n & ~15;
    quant_mxu2(x, n4, m4);
    float m = m4[0];
    for (int l = 1; l < 4; l++) if (m4[l] > m) m = m4[l];
    m = kk_absmax_c(x, n4, n, m);
    const float inv = 127.0f * kk_recip_c(m);
    round_mxu2(x, inv, n16, q);
    kk_round_c(x, inv, n16, n, st, q);
    return m;
}

// ---------------------------------------------------------------- float loops

// A product that is added to something: passed through an xor with a zero the compiler cannot
// know, so that it stays a separate, rounded operation.
#define OPAQUE_ZERO() ((v16i8)VW(*(volatile int *)&g_mxu2_zero))
AI v4f32 vprod(v4f32 a, v4f32 b, v16i8 z) { return (v4f32)__builtin_mxu2_xorv((v16i8)VMUL(a, b), z); }
AI v4i32 vround(v4f32 x) { return (v4i32)__builtin_mxu2_sub_w((v4i32)VADD(x, VF(12582912.0f)), VW(0x4B400000)); }    // f_round
AI v4f32 vsel(v4f32 a, v4f32 b, v4i32 mask) {       // mask ? b : a
    return (v4f32)__builtin_mxu2_xorv((v16i8)a, (v16i8)__builtin_mxu2_andv(__builtin_mxu2_xorv((v16i8)a, (v16i8)b), (v16i8)mask));
}

#define TAPS_MAX 9
#define TAPS_D 512
static LEAF void taps_mxu2(float *t, int n4, const float *z, int stride, const float *w, int D, int k, const float *ts) {
    const v16i8 zz = OPAQUE_ZERO();
    for (int i = 0; i < n4; i += 4) {
        v4f32 v = VF(0.0f);
        for (int n = 0; n < k; n++) v = VADD(v, vprod(*(const v4f_ua *)(w + n * D + i), LDF(z + (size_t)n * stride + i), zz));
        STF(t + i, VMUL(v, LDF(ts + i)));
    }
}

int kk_taps(float *t, int D, const float *z, int stride, const int8_t *w, int k, const float *ts) {
    static float wf[TAPS_MAX * TAPS_D] __attribute__((aligned(16)));
    static const int8_t *have;
    if (k > TAPS_MAX || D > TAPS_D) return 0;
    if (w != have) {                    // one pass's weights serve all its rows
        for (int i = 0; i < D; i++)
            for (int n = 0; n < k; n++) wf[n * D + i] = (float)w[i * k + n];
        have = w;
    }
    taps_mxu2(t, D & ~3, z, stride, wf, D, k, ts);
    return D & ~3;
}

static LEAF void gelu_mxu2(float *h, int n4, const float *tab) {
    const v16i8 zz = OPAQUE_ZERO();
    const v4f32 six = VF(6.0f), msix = VF(-6.0f), top = VF(768.0f), two23 = VF(8388608.0f);
    int32_t idx[4] __attribute__((aligned(16)));
    float a[4] __attribute__((aligned(16))), b[4] __attribute__((aligned(16)));
    for (int i = 0; i < n4; i += 4) {
        const v4f32 u = LDF(h + i);
        v4f32 t = vprod(VADD(u, six), VF(64.0f), zz);
        t = __builtin_mxu2_fmax_w(__builtin_mxu2_fmin_w(t, top), VF(0.0f));
        // truncation: round to nearest, then one less where that went up
        const v4f32 m = VSUB(VADD(t, two23), two23);
        const v4f32 fi = vsel(m, VSUB(m, VF(1.0f)), __builtin_mxu2_fclt_w(t, m));
        *(v4i32 *)idx = vround(fi);
        const float *p0 = tab + idx[0], *p1 = tab + idx[1], *p2 = tab + idx[2], *p3 = tab + idx[3];
        a[0] = p0[0]; a[1] = p1[0]; a[2] = p2[0]; a[3] = p3[0];
        b[0] = p0[1]; b[1] = p1[1]; b[2] = p2[1]; b[3] = p3[1];
        const v4f32 va = *(const v4f32 *)a;
        v4f32 r = VADD(va, vprod(VSUB(t, fi), VSUB(*(const v4f32 *)b, va), zz));
        r = vsel(r, VF(0.0f), __builtin_mxu2_fcle_w(u, msix));
        r = vsel(r, u, __builtin_mxu2_fcle_w(six, u));
        STF(h + i, r);
    }
}

int kk_gelu(float *h, int n, const float *tab) {
    gelu_mxu2(h, n & ~3, tab);
    return n & ~3;
}

// Twiddles of the stages len = 16, 64, 256, 1024: per stage w1r, w1i, w2r, w2i, w3r, w3i, q each.
static float g_tw[6 * (4 + 16 + 64 + 256)] __attribute__((aligned(16)));

static LEAF void fft4_mxu2(float *re, float *im, int nfft, int len, const float *tw) {
    const v16i8 zz = OPAQUE_ZERO();
    const int q = len >> 2;
    for (int k = 0; k < q; k += 4) {
        const v4f32 w1r = *(const v4f32 *)(tw + k), w1i = *(const v4f32 *)(tw + q + k);
        const v4f32 w2r = *(const v4f32 *)(tw + 2 * q + k), w2i = *(const v4f32 *)(tw + 3 * q + k);
        const v4f32 w3r = *(const v4f32 *)(tw + 4 * q + k), w3i = *(const v4f32 *)(tw + 5 * q + k);
        for (float *pr = re + k, *pi = im + k; pr < re + nfft; pr += len, pi += len) {
            const v4f32 a0r = LDF(pr), a0i = LDF(pi), x1r = LDF(pr + q), x1i = LDF(pi + q);
            const v4f32 x2r = LDF(pr + 2 * q), x2i = LDF(pi + 2 * q), x3r = LDF(pr + 3 * q), x3i = LDF(pi + 3 * q);
            const v4f32 b1r = VSUB(vprod(x1r, w1r, zz), vprod(x1i, w1i, zz)), b1i = VADD(vprod(x1r, w1i, zz), vprod(x1i, w1r, zz));
            const v4f32 b2r = VSUB(vprod(x2r, w2r, zz), vprod(x2i, w2i, zz)), b2i = VADD(vprod(x2r, w2i, zz), vprod(x2i, w2r, zz));
            const v4f32 b3r = VSUB(vprod(x3r, w3r, zz), vprod(x3i, w3i, zz)), b3i = VADD(vprod(x3r, w3i, zz), vprod(x3i, w3r, zz));
            const v4f32 t0r = VADD(a0r, b2r), t0i = VADD(a0i, b2i), t1r = VSUB(a0r, b2r), t1i = VSUB(a0i, b2i);
            const v4f32 t2r = VADD(b1r, b3r), t2i = VADD(b1i, b3i), t3r = VSUB(b1r, b3r), t3i = VSUB(b1i, b3i);
            STF(pr, VADD(t0r, t2r)); STF(pi, VADD(t0i, t2i)); STF(pr + 2 * q, VSUB(t0r, t2r)); STF(pi + 2 * q, VSUB(t0i, t2i));
            STF(pr + q, VADD(t1r, t3i)); STF(pi + q, VSUB(t1i, t3r)); STF(pr + 3 * q, VSUB(t1r, t3i)); STF(pi + 3 * q, VADD(t1i, t3r));
        }
    }
}

int kk_fft4(float *re, float *im, int nfft, int len, const float *sine) {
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
    const float *t = g_tw;
    for (int l = 16; l < len; l <<= 2) t += 6 * (l >> 2);
    fft4_mxu2(re, im, nfft, len, t);
    return len >> 2;
}

// f_exp on 4 values
AI v4f32 vexp(v4f32 x, v16i8 zz) {
    const v4f32 kf = vprod(x, VF(1.44269504f), zz);
    const v4i32 k = vround(kf);
    const v4f32 r = vprod(VSUB(kf, vitof(k)), VF(0.693147182f), zz);
    v4f32 p = VADD(VF(0.0416666679f), vprod(r, VF(0.00833333377f), zz));
    p = VADD(VF(0.166666672f), vprod(r, p, zz));
    p = VADD(VF(0.5f), vprod(r, p, zz));
    p = VADD(VF(1.0f), vprod(r, p, zz));
    p = VADD(VF(1.0f), vprod(r, p, zz));
    return vprod(p, (v4f32)__builtin_mxu2_slli_w(__builtin_mxu2_add_w(k, VW(127)), 23), zz);
}

// s32 on 4 phases: the sine table, interpolated
AI v4f32 vsine(v4i32 p, const float *sine, v16i8 zz) {
    int32_t idx[4] __attribute__((aligned(16)));
    float a[4] __attribute__((aligned(16))), b[4] __attribute__((aligned(16)));
    *(v4i32 *)idx = __builtin_mxu2_srli_w(p, 22);
    const float *p0 = sine + idx[0], *p1 = sine + idx[1], *p2 = sine + idx[2], *p3 = sine + idx[3];
    a[0] = p0[0]; a[1] = p1[0]; a[2] = p2[0]; a[3] = p3[0];
    b[0] = p0[1]; b[1] = p1[1]; b[2] = p2[1]; b[3] = p3[1];
    const v4f32 va = *(const v4f32 *)a;
    const v4i32 low = (v4i32)__builtin_mxu2_andv((v16i8)p, (v16i8)VW(0x3FFFFF));
    const v4f32 frac = vprod(vitof(low), VF(2.38418579e-7f), zz);
    return VADD(va, vprod(VSUB(*(const v4f32 *)b, va), frac, zz));
}

static LEAF void bins_mxu2(float *yr, float *yi, const float *aN, const float *aH, const float *ph, const float *S, int nb, int n4,
                           int v, const float *sine) {
    const v16i8 zz = OPAQUE_ZERO();
    for (int b = 0; b < n4; b += 4) {
        const v4f32 mn = vexp(LDF(aN + b), zz);
        v4f32 re = vprod(mn, LDF(S + 2 * nb + b), zz), im = vprod(mn, LDF(S + 3 * nb + b), zz);
        if (v) {
            const v4f32 m = vexp(LDF(aH + b), zz);
            const v4i32 p = __builtin_mxu2_slli_w(vround(vprod(LDF(ph + b), VF(10430.3784f), zz)), 16);
            const v4f32 s = vprod(vsine(p, sine, zz), m, zz);
            const v4f32 c = vprod(vsine(__builtin_mxu2_add_w(p, VW(0x40000000)), sine, zz), m, zz);
            const v4f32 s0 = LDF(S + b), s1 = LDF(S + nb + b);
            re = VADD(re, VSUB(vprod(c, s0, zz), vprod(s, s1, zz)));
            im = VADD(im, VADD(vprod(c, s1, zz), vprod(s, s0, zz)));
        }
        STF(yr + b, re);
        STF(yi + b, im);
    }
}

int kk_bins(float *yr, float *yi, const float *aN, const float *aH, const float *ph, const float *S, int nb, int v, const float *sine) {
    bins_mxu2(yr, yi, aN, aH, ph, S, nb, nb & ~3, v, sine);
    return nb & ~3;
}
