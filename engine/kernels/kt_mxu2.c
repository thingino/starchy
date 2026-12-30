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
