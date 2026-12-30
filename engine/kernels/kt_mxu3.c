// MXU3 matmul of the Kanti Tiny engine (XBurst2: T40, T41, A1). Same bits as kt_none.c: integer
// sums are exact and the float epilogue is the scalar one. Float loops are the portable code:
// GCC's MXU3 vectorization fuses multiply-adds, which changes the bits, so it is off.
//
// Each matrix is unpacked once into the layout sr1macssb wants, [out/16][k/4][16 outputs][4 k],
// about 560 KB of heap for all of them; a matrix that cannot get it runs the portable code.
#define _GNU_SOURCE                 // sched_setaffinity
#include "kt_kern.h"
#include <mxu3.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void kk_init(void) {
    // A T40's second core has no MXU3: its first MXU3 instruction traps, and on some kernels hangs
    // the board. Keep this process on CPU 0 there (mips_mxu3.c does the same). Then clear the
    // control register, which a new process inherits with stale bits.
    char dt[256] = {0};
    FILE *f = fopen("/proc/device-tree/compatible", "rb");
    size_t n = f ? fread(dt, 1, sizeof dt - 1, f) : 0;
    if (f) fclose(f);
    for (size_t i = 0; i < n; i++)
        if (!dt[i]) dt[i] = ' ';
    if (strstr(dt, "ingenic,t40") || strstr(dt, "ingenic,shark")) {
        cpu_set_t cpus;
        CPU_ZERO(&cpus);
        CPU_SET(0, &cpus);
        sched_setaffinity(0, sizeof cpus, &cpus);
    }
    _mx512_ctcmxu(31, 0);
}

void kk_unpack(int bits, const uint8_t *b, int8_t *o, int n) { kk_unpack_c(bits, b, o, n); }

#define LAYERS 32
#define P64(n) (((n) + 63) & ~63)
#define ST_MAX 1024

static const int8_t *packed16(const kk_layer *L) {
    static struct { const uint8_t *w; int8_t *p; } cache[LAYERS];
    int c = 0;
    for (; c < LAYERS && cache[c].w; c++)
        if (cache[c].w == L->w) return cache[c].p;
    if (c == LAYERS) return NULL;
    const int st = L->st, K = P64(st), N16 = (L->out + 15) & ~15;
    int blocks = 0, bytes = 0;
    const int g = L->bits == 8 ? 1 : kk_group(L, &blocks, &bytes);
    int8_t *p = NULL, *rows = malloc((size_t)g * st);
    if (rows && !posix_memalign((void **)&p, 64, (size_t)N16 * K)) {
        memset(p, 0, (size_t)N16 * K);
        const uint8_t *w = L->w;
        for (int o = 0; o < L->out; o++) {
            const int8_t *row;
            if (L->bits == 8) row = (const int8_t *)L->w + (size_t)o * st;
            else {
                if (!(o % g)) { kk_unpack_c(L->bits, w, rows, blocks); w += bytes; }
                row = rows + (size_t)(o % g) * st;
            }
            for (int k = 0; k < st; k++) p[((size_t)(o / 16) * (K / 4) + k / 4) * 64 + (o % 16) * 4 + k % 4] = row[k];
        }
    }
    free(rows);
    cache[c].w = L->w;
    cache[c].p = p;
    return p;
}

// sr1macssb adds, to each of 16 int32 lanes, the 4 products of that lane's 4 weight bytes with 4
// input bytes broadcast from word j of the input vector. 4 input rows share each weight load.
static __attribute__((noinline)) void block(const int8_t *wb, const int8_t *x, int K, int32_t *acc) {
    v16i32 c0 = _mx512_sumz(0), c1 = _mx512_sumz(0), c2 = _mx512_sumz(0), c3 = _mx512_sumz(0);
    for (int k0 = 0; k0 < K; k0 += 64) {
        const v64i8 a0 = *(const v64i8 *)(x + k0), a1 = *(const v64i8 *)(x + K + k0);
        const v64i8 a2 = *(const v64i8 *)(x + 2 * K + k0), a3 = *(const v64i8 *)(x + 3 * K + k0);
        const int8_t *wk = wb + (size_t)(k0 / 4) * 64;
#define MAC(j) do { const v64i8 w_ = *(const v64i8 *)(wk + (j) * 64); \
        c0 = _mx512_sr1macssb(c0, 0, w_, a0, j); c1 = _mx512_sr1macssb(c1, 0, w_, a1, j); \
        c2 = _mx512_sr1macssb(c2, 0, w_, a2, j); c3 = _mx512_sr1macssb(c3, 0, w_, a3, j); } while (0)
        MAC(0); MAC(1); MAC(2); MAC(3); MAC(4); MAC(5); MAC(6); MAC(7);
        MAC(8); MAC(9); MAC(10); MAC(11); MAC(12); MAC(13); MAC(14); MAC(15);
#undef MAC
    }
    *(v16i32 *)acc = c0; *(v16i32 *)(acc + 16) = c1; *(v16i32 *)(acc + 32) = c2; *(v16i32 *)(acc + 48) = c3;
}

void kk_lin(const kk_layer *L, const int8_t *xq, const float *sx, int J, float *y, int ys) {
    const int st = L->st, K = P64(st);
    const int8_t *p = st <= ST_MAX ? packed16(L) : NULL;
    if (!p) {
        kk_lin_c(L, xq, sx, J, y, ys);
        return;
    }
    static int8_t xp[4 * ST_MAX] __attribute__((aligned(64)));
    int32_t acc[64] __attribute__((aligned(64)));
    for (int j0 = 0; j0 < J; j0 += 4) {
        const int rows = J - j0 < 4 ? J - j0 : 4;
        for (int r = 0; r < 4; r++) {
            memcpy(xp + (size_t)r * K, xq + (size_t)(j0 + (r < rows ? r : rows - 1)) * st, st);
            memset(xp + (size_t)r * K + st, 0, K - st);
        }
        for (int o0 = 0; o0 < L->out; o0 += 16) {
            block(p + (size_t)(o0 / 16) * K * 16, xp, K, acc);
            const int cols = L->out - o0 < 16 ? L->out - o0 : 16;
            for (int r = 0; r < rows; r++) {
                const float s = sx[j0 + r];
                float *yr = y + (size_t)(j0 + r) * ys + o0;
                for (int c = 0; c < cols; c++) yr[c] = (float)acc[r * 16 + c] * (s * L->sc[o0 + c]) + L->bi[o0 + c];
            }
        }
    }
}

float kk_quant(const float *x, int n, int st, int8_t *q) {
    const float m = kk_absmax_c(x, 0, n, 1e-20f);
    kk_round_c(x, 127.0f * kk_recip_c(m), 0, n, st, q);
    return m;
}

int kk_taps(float *t, int D, const float *z, int stride, const int8_t *w, int k, const float *ts) { (void)t; (void)D; (void)z; (void)stride; (void)w; (void)k; (void)ts; return 0; }
int kk_gelu(float *h, int n, const float *tab) { (void)h; (void)n; (void)tab; return 0; }
int kk_fft4(float *re, float *im, int nfft, int len, const float *sine) { (void)re; (void)im; (void)nfft; (void)len; (void)sine; return 0; }
int kk_bins(float *yr, float *yi, const float *aN, const float *aH, const float *ph, const float *S, int nb, int v, const float *sine) {
    (void)yr; (void)yi; (void)aN; (void)aH; (void)ph; (void)S; (void)nb; (void)v; (void)sine;
    return 0;
}
