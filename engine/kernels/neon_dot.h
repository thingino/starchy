// int8 dot products with NEON, shared by both voices' kernels.
#ifndef NEON_DOT_H
#define NEON_DOT_H
#include <arm_neon.h>

// Dot products of the row w with 4 rows of st values (a multiple of 16). Pairs of products are
// summed in int16 lanes for chunk 16-value steps before they are widened: the caller picks chunk
// so that 2 * chunk products fit.
static inline __attribute__((always_inline)) int32x4_t neon_dot_1x4(const int8_t *w, const int8_t *x0, const int8_t *x1,
                                                                    const int8_t *x2, const int8_t *x3, int st, int chunk) {
    int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
    for (int k = 0; k < st;) {
        const int end = st - k > chunk * 16 ? k + chunk * 16 : st;
        int16x8_t s0 = vdupq_n_s16(0), s1 = s0, s2 = s0, s3 = s0;
        for (; k < end; k += 16) {
            const int8x16_t wv = vld1q_s8(w + k);
            const int8x8_t wl = vget_low_s8(wv), wh = vget_high_s8(wv);
            const int8x16_t v0 = vld1q_s8(x0 + k), v1 = vld1q_s8(x1 + k), v2 = vld1q_s8(x2 + k), v3 = vld1q_s8(x3 + k);
            s0 = vmlal_s8(s0, vget_low_s8(v0), wl); s1 = vmlal_s8(s1, vget_low_s8(v1), wl);
            s2 = vmlal_s8(s2, vget_low_s8(v2), wl); s3 = vmlal_s8(s3, vget_low_s8(v3), wl);
            s0 = vmlal_s8(s0, vget_high_s8(v0), wh); s1 = vmlal_s8(s1, vget_high_s8(v1), wh);
            s2 = vmlal_s8(s2, vget_high_s8(v2), wh); s3 = vmlal_s8(s3, vget_high_s8(v3), wh);
        }
        a0 = vpadalq_s16(a0, s0); a1 = vpadalq_s16(a1, s1); a2 = vpadalq_s16(a2, s2); a3 = vpadalq_s16(a3, s3);
    }
    const int32x2_t p0 = vadd_s32(vget_low_s32(a0), vget_high_s32(a0)), p1 = vadd_s32(vget_low_s32(a1), vget_high_s32(a1));
    const int32x2_t p2 = vadd_s32(vget_low_s32(a2), vget_high_s32(a2)), p3 = vadd_s32(vget_low_s32(a3), vget_high_s32(a3));
    return vcombine_s32(vpadd_s32(p0, p1), vpadd_s32(p2, p3));
}

// r[j][i] = a[i][j]
static inline __attribute__((always_inline)) void neon_transpose4(const int32x4_t *a, int32x4_t *r) {
    const int32x4x2_t t0 = vtrnq_s32(a[0], a[1]), t1 = vtrnq_s32(a[2], a[3]);
    r[0] = vcombine_s32(vget_low_s32(t0.val[0]), vget_low_s32(t1.val[0]));
    r[1] = vcombine_s32(vget_low_s32(t0.val[1]), vget_low_s32(t1.val[1]));
    r[2] = vcombine_s32(vget_high_s32(t0.val[0]), vget_high_s32(t1.val[0]));
    r[3] = vcombine_s32(vget_high_s32(t0.val[1]), vget_high_s32(t1.val[1]));
}

#endif
