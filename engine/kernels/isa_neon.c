// NEON int8 matmul and attention, ARMv7 and AArch64: the integers of the portable code. The
// attention takes head_dim 32 (other sizes run the portable code).
//
// The matmul epilogue gives the portable build's float bits: its compiler fuses v * scale + bias
// on AArch64 and cannot on ARMv7, so this file is built with -ffp-contract=off and fuses by hand.
#include "isa_neon.h"
#include "neon_dot.h"

#ifdef __ARM_FEATURE_FMA
#define MADD(a, m, s) vfmaq_f32(a, m, s)
#else
#define MADD(a, m, s) vaddq_f32(a, vmulq_f32(m, s))
#endif
#define AI static inline __attribute__((always_inline))
#define ROWS 32                     // input rows per pass over the weights

int kern_neon_linear_prepare(tv_linear *L, kern_linear *B, int8_t *w) {
    if (L->K % 16) return 0;
    int max = 1;
    for (size_t i = 0; i < (size_t)L->N * L->K; i++) {
        const int a = w[i] < 0 ? -w[i] : w[i];
        if (a > max) max = a;
    }
    if (max > 127) return 0;
    B->w = w;                       // row major [N padded to 4][K]
    B->run = 32767 / (2 * 128 * max);       // 16-value steps an int16 lane takes (inputs reach -128)
    return 1;
}

// The first cols values of v: stored, added or quantized, as epi_tile does.
AI void epi_row(const tv_epilogue *e, void *out, size_t at, float32x4_t v, int cols) {
    if (e->mode == TV_EPI_Q8) {
        const float32x4_t t = vminq_f32(vmaxq_f32(vmulq_n_f32(v, e->inv), vdupq_n_f32(-127.0f)), vdupq_n_f32(127.0f));
        const int32x4_t b = vreinterpretq_s32_f32(vaddq_f32(t, vdupq_n_f32(12582912.0f)));
        int32_t n[4];
        vst1q_s32(n, b);
        for (int c = 0; c < cols; c++) {
            const int8_t q = (int8_t)(n[c] - 0x4B400000);
            ((int8_t *)out)[at + c] = e->lut ? e->lut[q + 128] : q;
        }
        return;
    }
    float *d = (float *)out + at;
    if (cols == 4) {
        vst1q_f32(d, e->mode == TV_EPI_STORE ? v : vaddq_f32(vld1q_f32(d), v));
        return;
    }
    float t[4];
    vst1q_f32(t, v);
    for (int c = 0; c < cols; c++) d[c] = e->mode == TV_EPI_STORE ? t[c] : d[c] + t[c];
}

void kern_neon_linear_run(const tv_linear *L, const int8_t *x, int T, void *out, const tv_epilogue *e) {
    const kern_linear *B = L->backend;
    const int K = L->K, N = L->N, chunk = B->run;
    for (int t0 = 0; t0 < T; t0 += ROWS) {
        const int t1 = t0 + ROWS < T ? t0 + ROWS : T;
        for (int n = 0; n < N; n += 4) {
            const int8_t *w = B->w + (size_t)n * K;
            const float32x4_t scale = vld1q_f32(B->scale + n);
            float bi[4] = {0};
            const int cols = N - n < 4 ? N - n : 4;
            for (int c = 0; c < cols; c++) bi[c] = L->bias[n + c];
            const float32x4_t bias = vld1q_f32(bi);
            for (int t = t0; t < t1; t += 4) {
                const int rows = t1 - t < 4 ? t1 - t : 4;
                const int8_t *x0 = x + (size_t)t * K, *x1 = rows > 1 ? x0 + K : x0;
                const int8_t *x2 = rows > 2 ? x0 + 2 * K : x0, *x3 = rows > 3 ? x0 + 3 * K : x0;
                int32x4_t a[4], r[4];
                                for (int c = 0; c < 4; c++) a[c] = neon_dot_1x4(w + (size_t)c * K, x0, x1, x2, x3, K, chunk);
                neon_transpose4(a, r);
                for (int i = 0; i < rows; i++)
                    epi_row(e, out, (size_t)(t + i) * N + n, MADD(bias, vcvtq_f32_s32(r[i]), scale), cols);
            }
        }
    }
}

// scores of 4 queries (2 vectors each) with one key
AI int32x4_t score4(const int8_t *k, const int8x16_t *q0, const int8x16_t *q1) {
    const int8x16_t a = vld1q_s8(k), b = vld1q_s8(k + 16);
    int32x2_t p[4];
    for (int i = 0; i < 4; i++) {
        int16x8_t s = vmull_s8(vget_low_s8(q0[i]), vget_low_s8(a));
        s = vmlal_s8(s, vget_high_s8(q0[i]), vget_high_s8(a));
        int32x4_t acc = vpaddlq_s16(s);
        s = vmull_s8(vget_low_s8(q1[i]), vget_low_s8(b));
        s = vmlal_s8(s, vget_high_s8(q1[i]), vget_high_s8(b));
        acc = vpadalq_s16(acc, s);
        p[i] = vadd_s32(vget_low_s32(acc), vget_high_s32(acc));
    }
    return vcombine_s32(vpadd_s32(p[0], p[1]), vpadd_s32(p[2], p[3]));
}

int kern_neon_attn_head(const kern_attn *a, int h, const int8_t *q, int q_stride, int rows, const uint8_t *lut, int lim,
                        int32_t *acc, int acc_stride, int32_t *sum) {
    const int T = a->T, hd = 32;
    if (a->hd != hd) return 0;
    const int8_t *kh = a->kr + (size_t)h * T * hd, *vh = a->vr + (size_t)h * T * hd;
    for (int r0 = 0; r0 < rows; r0 += 4) {
        const int nq = rows - r0 < 4 ? rows - r0 : 4;
        int8x16_t q0[4], q1[4];
        int32_t *o[4];
        for (int i = 0; i < 4; i++) {           // a query repeated to fill the group writes the same values twice
            const int r = r0 + (i < nq ? i : nq - 1);
            q0[i] = vld1q_s8(q + (size_t)r * q_stride + h * hd);
            q1[i] = vld1q_s8(q + (size_t)r * q_stride + h * hd + 16);
            o[i] = a->sc + (size_t)r * T;
        }
        int u = 0;
        for (; u + 4 <= T; u += 4) {
            int32x4_t s[4], t[4];
            for (int j = 0; j < 4; j++) s[j] = score4(kh + (size_t)(u + j) * hd, q0, q1);
            neon_transpose4(s, t);
            for (int i = 0; i < 4; i++) vst1q_s32(o[i] + u, t[i]);
        }
        for (; u < T; u++) {
            int32_t s[4];
            vst1q_s32(s, score4(kh + (size_t)u * hd, q0, q1));
            for (int i = 0; i < 4; i++) o[i][u] = s[i];
        }
    }
    // Per query: the max, its non-zero weights as a list (position << 8 | weight) over its own
    // scores, then the weighted sums over that list, two positions at a time.
    for (int r = 0; r < rows; r++) {
        int32_t *si = a->sc + (size_t)r * T;
        int32x4_t vm = vdupq_n_s32(INT32_MIN);
        int u = 0;
        for (; u + 4 <= T; u += 4) vm = vmaxq_s32(vm, vld1q_s32(si + u));
        int32x2_t m2 = vpmax_s32(vget_low_s32(vm), vget_high_s32(vm));
        int32_t m = vget_lane_s32(vpmax_s32(m2, m2), 0), total = 0, n = 0;
        for (; u < T; u++) if (si[u] > m) m = si[u];
        for (u = 0; u < T; u++) {
            const uint32_t gap = (uint32_t)(m - si[u]), ok = gap < (uint32_t)lim;
            const int32_t w = lut[ok ? gap : 0] & -(int32_t)ok;
            si[n] = u << 8 | w;
            total += w;
            n += w != 0;
        }
        sum[r] = total;
        int32x4_t c0 = vdupq_n_s32(0), c1 = c0, c2 = c0, c3 = c0, c4 = c0, c5 = c0, c6 = c0, c7 = c0;
        for (int j = 0; j < n; j += 2) {
            const int e0 = si[j], e1 = j + 1 < n ? si[j + 1] : e0 & ~255;     // weights <= 127
            const int8_t *v0 = vh + (size_t)(e0 >> 8) * hd, *v1 = vh + (size_t)(e1 >> 8) * hd;
            const int8x8_t w0 = vdup_n_s8((int8_t)(e0 & 255)), w1 = vdup_n_s8((int8_t)(e1 & 255));
            const int8x16_t a0 = vld1q_s8(v0), b0 = vld1q_s8(v0 + 16), a1 = vld1q_s8(v1), b1 = vld1q_s8(v1 + 16);
            const int16x8_t s0 = vmlal_s8(vmull_s8(vget_low_s8(a0), w0), vget_low_s8(a1), w1);
            const int16x8_t s1 = vmlal_s8(vmull_s8(vget_high_s8(a0), w0), vget_high_s8(a1), w1);
            const int16x8_t s2 = vmlal_s8(vmull_s8(vget_low_s8(b0), w0), vget_low_s8(b1), w1);
            const int16x8_t s3 = vmlal_s8(vmull_s8(vget_high_s8(b0), w0), vget_high_s8(b1), w1);
            c0 = vaddw_s16(c0, vget_low_s16(s0)); c1 = vaddw_s16(c1, vget_high_s16(s0));
            c2 = vaddw_s16(c2, vget_low_s16(s1)); c3 = vaddw_s16(c3, vget_high_s16(s1));
            c4 = vaddw_s16(c4, vget_low_s16(s2)); c5 = vaddw_s16(c5, vget_high_s16(s2));
            c6 = vaddw_s16(c6, vget_low_s16(s3)); c7 = vaddw_s16(c7, vget_high_s16(s3));
        }
        int32_t *ar = acc + (size_t)r * acc_stride;
        vst1q_s32(ar, c0); vst1q_s32(ar + 4, c1); vst1q_s32(ar + 8, c2); vst1q_s32(ar + 12, c3);
        vst1q_s32(ar + 16, c4); vst1q_s32(ar + 20, c5); vst1q_s32(ar + 24, c6); vst1q_s32(ar + 28, c7);
    }
    return 1;
}
