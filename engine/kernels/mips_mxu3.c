// Ingenic MXU3 (T40, T41, A1: XBurst2 with the 512-bit MXU3): the int8 matmul (K a multiple of
// 64) and attention (head_dim 32) in exact integers; everything else is the portable code.
// -mmxu3 -DTV_MXU3 (starchy/build.sh xburst2). Only instructions common to MXU3.0 and 3.1.
#define _GNU_SOURCE                 // sched_setaffinity
#include "kern.h"
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <mxu3.h>

static void mxu3_init(void) {
    // A T40's second core has no MXU3: its first MXU3 instruction traps, and on some kernels hangs
    // the board, while /proc/cpuinfo still lists the unit on both cores. On a T40 keep this
    // process, and the threads it creates later, on CPU 0 (the T41 and A1 have it on both).
    // Then clear the MXU3 control register, which a new process inherits with stale bits.
    char dt[256] = {0};
    FILE *f = fopen("/proc/device-tree/compatible", "rb");
    size_t n = f ? fread(dt, 1, sizeof dt - 1, f) : 0;
    if (f) fclose(f);
    for (size_t i = 0; i < n; i++) if (!dt[i]) dt[i] = ' ';
    if (strstr(dt, "ingenic,t40") || strstr(dt, "ingenic,shark")) {
        cpu_set_t cpus;
        CPU_ZERO(&cpus);
        CPU_SET(0, &cpus);
        sched_setaffinity(0, sizeof cpus, &cpus);
    }
    _mx512_ctcmxu(31, 0);
}

// Weights [N16/16][K/4][16][4]: 16 outputs x 4 k per 64-byte vector.
static TV_COLD int mxu3_prepare(tv_linear *L, kern_linear *B, int8_t *w) {
    const int K = L->K;
    if (K % 64) return 0;
        const int N16 = (L->N + 15) & ~15;
        int8_t *w3 = tv_alloc((size_t)N16 * K);
        memset(w3, 0, (size_t)N16 * K);
        for (int n = 0; n < L->N; n++)
            for (int k = 0; k < K; k++) w3[((size_t)(n / 16) * (K / 4) + k / 4) * 64 + (n % 16) * 4 + k % 4] = w[(size_t)n * K + k];
        tv_free(w);
        B->w = w3;
    return 1;
}

// MXU3 matmul (XBurst2): sr1macssb adds, to each of 16 int32 lanes, the 4 products of that lane's
// 4 weight bytes with 4 input bytes broadcast from word j of the input vector. Exact integer sums
// as in the plain path, and the same epilogue, so the output is the same. 4 input rows share each
// weight load, one sum register each.
#define MXU3_FN __attribute__((noinline))
static MXU3_FN void mm_mxu3_block(const int8_t *wb, const int8_t *x0, const int8_t *x1, const int8_t *x2, const int8_t *x3,
                                  int K, int32_t *acc) {
    v16i32 c0 = _mx512_sumz(0), c1 = _mx512_sumz(0), c2 = _mx512_sumz(0), c3 = _mx512_sumz(0);
    for (int k0 = 0; k0 < K; k0 += 64) {
        const v64i8 a0 = *(const v64i8 *)(x0 + k0), a1 = *(const v64i8 *)(x1 + k0);
        const v64i8 a2 = *(const v64i8 *)(x2 + k0), a3 = *(const v64i8 *)(x3 + k0);
        const int8_t *wk = wb + (size_t)(k0 / 4) * 64;
#define MXU3_MAC(j) do { const v64i8 w_ = *(const v64i8 *)(wk + (j) * 64); \
        c0 = _mx512_sr1macssb(c0, 0, w_, a0, j); c1 = _mx512_sr1macssb(c1, 0, w_, a1, j); \
        c2 = _mx512_sr1macssb(c2, 0, w_, a2, j); c3 = _mx512_sr1macssb(c3, 0, w_, a3, j); } while (0)
        MXU3_MAC(0); MXU3_MAC(1); MXU3_MAC(2); MXU3_MAC(3); MXU3_MAC(4); MXU3_MAC(5); MXU3_MAC(6); MXU3_MAC(7);
        MXU3_MAC(8); MXU3_MAC(9); MXU3_MAC(10); MXU3_MAC(11); MXU3_MAC(12); MXU3_MAC(13); MXU3_MAC(14); MXU3_MAC(15);
#undef MXU3_MAC
    }
    *(v16i32 *)acc = c0; *(v16i32 *)(acc + 16) = c1; *(v16i32 *)(acc + 32) = c2; *(v16i32 *)(acc + 48) = c3;
}

static long linear_run_mxu3(const tv_linear *L, const int8_t *x, int T, void *out, const tv_epilogue *e) {
    const kern_linear *B = L->backend;
    const int K = L->K, N = L->N;
    int32_t acc[64] __attribute__((aligned(64)));
    float v[32];
    for (int t0 = 0; t0 < T; t0 += 4) {
        const int rows = T - t0 < 4 ? T - t0 : 4;
        const int8_t *xr[4];
        for (int r = 0; r < 4; r++) xr[r] = x + (size_t)(t0 + (r < rows ? r : rows - 1)) * K;
        for (int n0 = 0; n0 < N; n0 += 16) {
            mm_mxu3_block(B->w + (size_t)(n0 / 16) * K * 16, xr[0], xr[1], xr[2], xr[3], K, acc);
            for (int h = 0; h < 16 && n0 + h < N; h += 8) {
                const int cols = N - n0 - h < 8 ? N - n0 - h : 8;
                for (int r = 0; r < rows; r++)
                    for (int j = 0; j < cols; j++) v[r * 8 + j] = (float)acc[r * 16 + h + j];
                epi_tile(e, out, (size_t)t0 * N + n0 + h, N, v, B->scale + n0 + h, L->bias + n0 + h, rows, cols);
            }
        }
    }
    return 0;
}

// ---------------------------------------------------------------- attention
typedef struct {
    int T, heads, U;                // positions padded to U (a multiple of 64, zeros past T)
    int8_t *k3;                     // keys [head][U/16][8][16 positions][4 dims]
    int8_t *v3;                     // values [head][U/4][2][16 dims][4 positions]
    int32_t *sc;                    // scores of a call's queries [ATT_TILE][U]
    uint8_t *wb;                    // weights of a call's queries [ATT_TILE][U]
} mxu3_attn;

static void *mxu3_attn_create(int T, int heads, int head_dim) {
    if (head_dim != 32) return NULL;
    mxu3_attn *a = tv_alloc(sizeof *a);
    a->T = T, a->heads = heads, a->U = (T + 63) & ~63;
    size_t sz = (size_t)heads * a->U * head_dim;
    a->k3 = tv_alloc(sz); a->v3 = tv_alloc(sz);
    memset(a->k3, 0, sz); memset(a->v3, 0, sz);
    a->wb = tv_alloc((size_t)ATT_TILE * a->U);
    a->sc = tv_alloc((size_t)ATT_TILE * a->U * sizeof(int32_t));
    return a;
}

static void mxu3_attn_put(void *p, int t, const int8_t *k, const int8_t *v) {
    mxu3_attn *a = p;
    for (int h = 0; h < a->heads; h++) {
        int8_t *kb = a->k3 + (size_t)h * a->U * 32 + (size_t)(t / 16) * 512 + (t % 16) * 4;
        int8_t *vb = a->v3 + (size_t)h * a->U * 32 + (size_t)(t / 4) * 128 + t % 4;
        for (int d = 0; d < 32; d++) {
            kb[(d / 4) * 64 + d % 4] = k[h * 32 + d];
            vb[(d / 16) * 64 + (d % 16) * 4] = v[h * 32 + d];
        }
    }
}

static void mxu3_attn_free(void *p) {
    mxu3_attn *a = p;
    tv_free(a->k3); tv_free(a->v3); tv_free(a->wb); tv_free(a->sc); tv_free(a);
}

// MXU3 attention for head_dim 32, all in exact integers like the plain path below: scores with
// sr1macssb (16 positions x 4 dims per key vector, a query word broadcast), then the weighted sums
// over every position with sr1macsub (16 dims x 4 positions per value vector, 4 unsigned weights
// broadcast), zero weights included: denser than the plain path's list and still the same sums.
static __attribute__((noinline)) void att_scores_mxu3(const int8_t *kb, const int8_t *q0, const int8_t *q1, const int8_t *q2,
                                                      const int8_t *q3, int32_t *o, int stride) {
    v16i32 c0 = _mx512_sumz(0), c1 = _mx512_sumz(0), c2 = _mx512_sumz(0), c3 = _mx512_sumz(0);
    const v64i8 a0 = *(const v64i8 *)q0, a1 = *(const v64i8 *)q1, a2 = *(const v64i8 *)q2, a3 = *(const v64i8 *)q3;
#define ATT3_S(j) do { const v64i8 k_ = *(const v64i8 *)(kb + (j) * 64); \
    c0 = _mx512_sr1macssb(c0, 0, k_, a0, j); c1 = _mx512_sr1macssb(c1, 0, k_, a1, j); \
    c2 = _mx512_sr1macssb(c2, 0, k_, a2, j); c3 = _mx512_sr1macssb(c3, 0, k_, a3, j); } while (0)
    ATT3_S(0); ATT3_S(1); ATT3_S(2); ATT3_S(3); ATT3_S(4); ATT3_S(5); ATT3_S(6); ATT3_S(7);
#undef ATT3_S
    *(v16i32 *)o = c0; *(v16i32 *)(o + stride) = c1; *(v16i32 *)(o + 2 * stride) = c2; *(v16i32 *)(o + 3 * stride) = c3;
}

static __attribute__((noinline)) void att_wsum_mxu3(const int8_t *vh, int groups, const uint8_t *w0, const uint8_t *w1,
                                                    int32_t *o0, int32_t *o1) {
    v16i32 c0 = _mx512_sumz(0), c1 = _mx512_sumz(0), c2 = _mx512_sumz(0), c3 = _mx512_sumz(0);
    for (int g0 = 0; g0 < groups; g0 += 16) {
        const v64u8 a0 = *(const v64u8 *)(w0 + g0 * 4), a1 = *(const v64u8 *)(w1 + g0 * 4);
        const int8_t *vg = vh + (size_t)g0 * 128;
#define ATT3_W(j) do { const v64i8 v0_ = *(const v64i8 *)(vg + (j) * 128), v1_ = *(const v64i8 *)(vg + (j) * 128 + 64); \
    c0 = _mx512_sr1macsub(c0, 0, v0_, a0, j); c1 = _mx512_sr1macsub(c1, 0, v1_, a0, j); \
    c2 = _mx512_sr1macsub(c2, 0, v0_, a1, j); c3 = _mx512_sr1macsub(c3, 0, v1_, a1, j); } while (0)
        ATT3_W(0); ATT3_W(1); ATT3_W(2); ATT3_W(3); ATT3_W(4); ATT3_W(5); ATT3_W(6); ATT3_W(7);
        ATT3_W(8); ATT3_W(9); ATT3_W(10); ATT3_W(11); ATT3_W(12); ATT3_W(13); ATT3_W(14); ATT3_W(15);
#undef ATT3_W
    }
    *(v16i32 *)o0 = c0; *(v16i32 *)(o0 + 16) = c1; *(v16i32 *)o1 = c2; *(v16i32 *)(o1 + 16) = c3;
}

static int attn_head_mxu3(const kern_attn *ka, int h, const int8_t *q, int q_stride, int rows, const uint8_t *lut, int lim,
                          int32_t *acc, int acc_stride, int32_t *sum) {
    const mxu3_attn *a = ka->isa;
    const int T = a->T, U = a->U, blocks = (T + 15) / 16;
    const int8_t *kh = a->k3 + (size_t)h * U * 32, *vh = a->v3 + (size_t)h * U * 32;
    int32_t *sc = a->sc;
    uint8_t *wb = a->wb;
    int8_t qb[ATT_TILE + 4][64] __attribute__((aligned(64)));
    int32_t ob[2][32] __attribute__((aligned(64)));
    const uint64_t tq = tv_prof_time();
    for (int r = 0; r < rows + 3 && r < ATT_TILE + 4; r++) {
        memcpy(qb[r], q + (size_t)(r < rows ? r : rows - 1) * q_stride + h * 32, 32);
        memset(qb[r] + 32, 0, 32);
    }
    for (int r0 = 0; r0 < rows; r0 += 4) {
        const int s = r0 + 4 <= rows ? r0 : rows - 4 >= 0 ? rows - 4 : 0;     // a group of 4 inside the call
        const int8_t *q0 = qb[s], *q1 = qb[s + 1], *q2 = qb[s + 2], *q3 = qb[s + 3];
        for (int b = 0; b < blocks; b++) att_scores_mxu3(kh + (size_t)b * 512, q0, q1, q2, q3, sc + (size_t)s * U + b * 16, U);
    }
    const uint64_t tp = tv_prof_time();
    tv_prof[TV_P_ATTN_DOT] += tp - tq;
    for (int r = 0; r < rows; r++) {
        const int32_t *si = sc + (size_t)r * U;
        uint8_t *wr = wb + (size_t)r * U;
        int32_t m = INT32_MIN, total = 0;
        for (int u = 0; u < T; u++) if (si[u] > m) m = si[u];
        for (int u = 0; u < T; u++) {
            const uint32_t gap = (uint32_t)(m - si[u]), ok = gap < (uint32_t)lim;
            const int32_t w = lut[ok ? gap : 0] & -(int32_t)ok;
            wr[u] = (uint8_t)w;
            total += w;
        }
        memset(wr + T, 0, U - T);
        sum[r] = total;
    }
    for (int r = 0; r < rows; r += 2) {
        const int r1 = r + 1 < rows ? r + 1 : r;
        att_wsum_mxu3(vh, U / 4, wb + (size_t)r * U, wb + (size_t)r1 * U, ob[0], ob[1]);
        memcpy(acc + (size_t)r * acc_stride, ob[0], 32 * sizeof(int32_t));
        if (r1 != r) memcpy(acc + (size_t)r1 * acc_stride, ob[1], 32 * sizeof(int32_t));
    }
    tv_prof[TV_P_ATTN_PV] += tv_prof_time() - tp;
    return 1;
}

void kern_isa_init(void) { mxu3_init(); }
int kern_isa_paired_single(void) { return 0; }
int kern_isa_linear_prepare(tv_linear *L, kern_linear *B, int8_t *w) { return mxu3_prepare(L, B, w); }
long kern_isa_linear_run(const tv_linear *L, const int8_t *x, int T, void *out, const tv_epilogue *e) { return linear_run_mxu3(L, x, T, out, e); }
int kern_isa_dot_rows_i8(const int8_t *x, const int8_t *W, int N, int K, int32_t *out) { (void)x; (void)W; (void)N; (void)K; (void)out; return 0; }
const tv_attn_ops *kern_isa_attn(void) { return NULL; }
void *kern_isa_attn_create(int T, int heads, int head_dim) { return mxu3_attn_create(T, heads, head_dim); }
void kern_isa_attn_put(void *isa, int t, const int8_t *k, const int8_t *v) { mxu3_attn_put(isa, t, k, v); }
void kern_isa_attn_free(void *isa) { mxu3_attn_free(isa); }
int kern_isa_attn_head(const kern_attn *a, int h, const int8_t *q, int q_stride, int rows, const uint8_t *lut, int lim,
                       int32_t *acc, int acc_stride, int32_t *sum) {
    return attn_head_mxu3(a, h, q, q_stride, rows, lut, lim, acc, acc_stride, sum);
}
void kern_isa_dot_4x2(const float *x0, const float *x1, const float *x2, const float *x3, const float *y0,
                      const float *y1, int np, float *o) {
    (void)x0; (void)x1; (void)x2; (void)x3; (void)y0; (void)y1; (void)np; (void)o;
}
void kern_isa_wv16(const float *w2, const float *const *v, int n, float *acc, int off) { (void)w2; (void)v; (void)n; (void)acc; (void)off; }
