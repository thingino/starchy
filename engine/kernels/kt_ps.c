// Paired-single kernels of the Kanti Tiny engine (XBurst1 without MXU: T21, T23). Same bits as
// kt_none.c: the float sums of int8 products are exact.
//
// The 3 and 4-bit matrices are repacked once into nibble pairs, one byte = two weights, which a
// table turns into two floats with one load (unpacking the engine's bit planes in scalar code on
// every call costs more than the products). That takes about 270 KB of heap; a layer that cannot
// get it, or a CPU without paired single, runs the portable code.
#include "kt_kern.h"
#include "ps_dot.h"
#include <setjmp.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>

typedef double pair_t __attribute__((may_alias));       // two floats, moved by one ldc1/sdc1

static int g_ps;
static float g_i8f[256];                                // by the int8 value as a byte
static float g_pair[256][2] __attribute__((aligned(8)));    // by a byte of two nibbles, each weight + 8

static sigjmp_buf ps_trap;
static void ps_sigill(int sig) { (void)sig; siglongjmp(ps_trap, 1); }

static int ps_check(void) {
    static float x[4][24] __attribute__((aligned(8))), y[2][24] __attribute__((aligned(8))), o[16] __attribute__((aligned(8)));
    for (int i = 0; i < 24; i++) {
        for (int r = 0; r < 4; r++) x[r][i] = (float)((r * 24 + i) % 37 - 13);
        y[0][i] = (float)(3 * i - 7);
        y[1][i] = (float)(i * i % 41 - 20);
    }
    ps_dot_4x2(x[0], x[1], x[2], x[3], y[0], y[1], 12, o);
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 2; c++) {
            float e = 0;
            for (int i = 0; i < 24; i++) e += x[r][i] * y[c][i];
            if (o[4 * r + 2 * c] + o[4 * r + 2 * c + 1] != e) return 0;
        }
    return 1;
}

// FIR.PS set and FIR.F64 clear (pairs are register pairs), then a check of the kernel, with
// SIGILL caught in case an FPU claims PS it does not run. TV_NO_PS=1 turns it off.
void kk_init(void) {
    uint32_t fir;
    __asm__ volatile("cfc1 %0,$0" : "=r"(fir));
    if (!(fir >> 18 & 1) || (fir >> 22 & 1) || getenv("TV_NO_PS")) return;
    struct sigaction sa, old;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = ps_sigill;
    sigaction(SIGILL, &sa, &old);
    if (!sigsetjmp(ps_trap, 1)) g_ps = ps_check();
    sigaction(SIGILL, &old, NULL);
    for (int i = 0; i < 256; i++) {
        g_i8f[i] = (float)(int8_t)i;
        g_pair[i][0] = (float)((i & 15) - 8);
        g_pair[i][1] = (float)((i >> 4) - 8);
    }
}

int kk_ps_ok(void) { return g_ps; }

void kk_unpack(int bits, const uint8_t *b, int8_t *o, int n) { kk_unpack_c(bits, b, o, n); }

// The repacked copy of a 3 or 4-bit matrix, made on first use; NULL: no memory for it.
#define LAYERS 24
static const uint8_t *nibbles_of(const kk_layer *L) {
    static struct { const uint8_t *w, *n; } cache[LAYERS];
    int c = 0;
    for (; c < LAYERS && cache[c].w; c++)
        if (cache[c].w == L->w) return cache[c].n;
    if (c == LAYERS) return NULL;
    int blocks, bytes;
    const int g = kk_group(L, &blocks, &bytes), st = L->st;
    uint8_t *n = malloc((size_t)L->out * st / 2);
    int8_t *rows = malloc((size_t)g * st);
    if (n && rows) {
        const uint8_t *w = L->w;
        for (int o = 0; o < L->out; o += g, w += bytes) {
            kk_unpack_c(L->bits, w, rows, blocks);
            const int m = (L->out - o < g ? L->out - o : g) * st / 2;
            for (int i = 0; i < m; i++) n[(size_t)o * st / 2 + i] = (uint8_t)((rows[2 * i] + 8) | (rows[2 * i + 1] + 8) << 4);
        }
    } else {
        free(n);
        n = NULL;
    }
    free(rows);
    cache[c].w = L->w;
    cache[c].n = n;
    return n;
}

// ps_dot_4x2 (ps_dot.h) that adds to the sums in o instead of starting from zero.
static void ps_add_4x2(const float *x0, const float *x1, const float *x2, const float *x3, const float *y0,
                       const float *y1, int np, float *o) {
    __asm__ volatile(
        ".set push\n .set noreorder\n"
        "ldc1 $f0,0(%[o])\n ldc1 $f2,8(%[o])\n ldc1 $f4,16(%[o])\n ldc1 $f6,24(%[o])\n"
        "ldc1 $f8,32(%[o])\n ldc1 $f10,40(%[o])\n ldc1 $f12,48(%[o])\n ldc1 $f14,56(%[o])\n"
        "ldc1 $f24,0(%[y0])\n ldc1 $f26,0(%[y1])\n ldc1 $f16,0(%[x0])\n ldc1 $f18,0(%[x1])\n"
        "ldc1 $f20,0(%[x2])\n ldc1 $f22,0(%[x3])\n"
        "1:\n"
        PS_MADD(0, 16, 24)
        "ldc1 $f28,8(%[y0])\n"
        PS_MADD(4, 18, 24)
        "ldc1 $f30,8(%[y1])\n"
        PS_MADD(8, 20, 24)
        "addiu %[np],%[np],-4\n"
        PS_MADD(12, 22, 24)
        PS_MADD(2, 16, 26)
        "ldc1 $f16,8(%[x0])\n"
        PS_MADD(6, 18, 26)
        "ldc1 $f18,8(%[x1])\n"
        PS_MADD(10, 20, 26)
        "ldc1 $f20,8(%[x2])\n"
        PS_MADD(14, 22, 26)
        "ldc1 $f22,8(%[x3])\n"
        PS_MADD(0, 16, 28)
        "ldc1 $f24,16(%[y0])\n"
        PS_MADD(4, 18, 28)
        "ldc1 $f26,16(%[y1])\n"
        PS_MADD(8, 20, 28)
        "addiu %[y0],%[y0],32\n"
        PS_MADD(12, 22, 28)
        "addiu %[y1],%[y1],32\n"
        PS_MADD(2, 16, 30)
        "ldc1 $f16,16(%[x0])\n"
        PS_MADD(6, 18, 30)
        "ldc1 $f18,16(%[x1])\n"
        PS_MADD(10, 20, 30)
        "ldc1 $f20,16(%[x2])\n"
        PS_MADD(14, 22, 30)
        "ldc1 $f22,16(%[x3])\n"
        PS_MADD(0, 16, 24)
        "ldc1 $f28,-8(%[y0])\n"
        PS_MADD(4, 18, 24)
        "ldc1 $f30,-8(%[y1])\n"
        PS_MADD(8, 20, 24)
        "addiu %[x0],%[x0],32\n"
        PS_MADD(12, 22, 24)
        "addiu %[x1],%[x1],32\n"
        PS_MADD(2, 16, 26)
        "ldc1 $f16,-8(%[x0])\n"
        PS_MADD(6, 18, 26)
        "ldc1 $f18,-8(%[x1])\n"
        PS_MADD(10, 20, 26)
        "ldc1 $f20,24(%[x2])\n"
        PS_MADD(14, 22, 26)
        "ldc1 $f22,24(%[x3])\n"
        PS_MADD(0, 16, 28)
        "ldc1 $f24,0(%[y0])\n"
        PS_MADD(4, 18, 28)
        "ldc1 $f26,0(%[y1])\n"
        PS_MADD(8, 20, 28)
        "addiu %[x2],%[x2],32\n"
        PS_MADD(12, 22, 28)
        "addiu %[x3],%[x3],32\n"
        PS_MADD(2, 16, 30)
        "ldc1 $f16,0(%[x0])\n"
        PS_MADD(6, 18, 30)
        "ldc1 $f18,0(%[x1])\n"
        PS_MADD(10, 20, 30)
        "ldc1 $f20,0(%[x2])\n"
        PS_MADD(14, 22, 30)
        "bnez %[np],1b\n ldc1 $f22,0(%[x3])\n"
        "sdc1 $f0,0(%[o])\n sdc1 $f2,8(%[o])\n sdc1 $f4,16(%[o])\n sdc1 $f6,24(%[o])\n"
        "sdc1 $f8,32(%[o])\n sdc1 $f10,40(%[o])\n sdc1 $f12,48(%[o])\n sdc1 $f14,56(%[o])\n"
        ".set pop\n"
        : [x0] "+r"(x0), [x1] "+r"(x1), [x2] "+r"(x2), [x3] "+r"(x3), [y0] "+r"(y0), [y1] "+r"(y1), [np] "+r"(np)
        : [o] "r"(o)
        : "memory", PS_CLOBBER);
}

#define ST_MAX 1024
#define ROWS_MAX 12
#ifndef KCHUNK
#define KCHUNK 224
#endif
#ifndef BLOCK
#define BLOCK 16
#endif
// Floats from..from+n of row o (from and n multiples of 8).
static void row_to_float(const kk_layer *L, const uint8_t *nib, int o, int from, int n, float *f) {
    pair_t *d = (pair_t *)f;
    if (L->bits == 8) {
        const uint8_t *w = L->w + (size_t)o * L->st + from;
        for (int i = 0; i < n; i += 4) {
            const float a = g_i8f[w[i]], b = g_i8f[w[i + 1]], c = g_i8f[w[i + 2]], e = g_i8f[w[i + 3]];
            f[i] = a; f[i + 1] = b; f[i + 2] = c; f[i + 3] = e;
        }
    } else {
        const uint8_t *b = nib + ((size_t)o * L->st + from) / 2;
        const pair_t *tab = (const pair_t *)g_pair;
        for (int i = 0; i < n / 2; i += 4) {
            __builtin_prefetch(b + i + 64);
            const pair_t p0 = tab[b[i]], p1 = tab[b[i + 1]], p2 = tab[b[i + 2]], p3 = tab[b[i + 3]];
            d[i] = p0; d[i + 1] = p1; d[i + 2] = p2; d[i + 3] = p3;
        }
    }
}

void kk_lin(const kk_layer *L, const int8_t *xq, const float *sx, int J, float *y, int ys) {
    const int st = L->st;
    const uint8_t *nib = NULL;
    if (!g_ps || st > ST_MAX || J > ROWS_MAX || (L->bits != 8 && !(nib = nibbles_of(L)))) {
        kk_lin_c(L, xq, sx, J, y, ys);
        return;
    }
    // the kernel reads 8 bytes past each row
    static float xf[ROWS_MAX * ST_MAX + 2] __attribute__((aligned(8))), wf[2][ST_MAX + 2] __attribute__((aligned(8)));
    for (int i = 0; i < J * st; i += 4) {
        const float a = g_i8f[(uint8_t)xq[i]], b = g_i8f[(uint8_t)xq[i + 1]], c = g_i8f[(uint8_t)xq[i + 2]], d = g_i8f[(uint8_t)xq[i + 3]];
        xf[i] = a; xf[i + 1] = b; xf[i + 2] = c; xf[i + 3] = d;
    }
    // Long rows are cut in chunks, a block of output pairs at a time: the block's partial sums and
    // one chunk of the input rows then stay in the 16 KB L1 together.
    static float acc[BLOCK][(ROWS_MAX + 3) / 4][16] __attribute__((aligned(8)));
    const int pairs = (L->out + 1) / 2;
    const int step = st > KCHUNK ? (st / ((st + KCHUNK - 1) / KCHUNK) + 15) & ~15 : st;
    for (int p0 = 0; p0 < pairs; p0 += BLOCK) {
        const int p1 = p0 + BLOCK < pairs ? p0 + BLOCK : pairs;
        memset(acc, 0, sizeof acc);
        for (int k = 0; k < st; k += step) {
            const int n = st - k < step ? st - k : step;
            for (int p = p0; p < p1; p++) {
                const int o = 2 * p, two = o + 1 < L->out;
                float (*a)[16] = acc[p - p0];
                row_to_float(L, nib, o, k, n, wf[0]);
                if (two) row_to_float(L, nib, o + 1, k, n, wf[1]);
                for (int j = 0; j < J; j += 4) {
                    const float *x[4];
                    for (int r = 0; r < 4; r++) x[r] = xf + (size_t)(j + r < J ? j + r : J - 1) * st + k;
                    ps_add_4x2(x[0], x[1], x[2], x[3], wf[0], wf[two], n / 2, a[j / 4]);
                }
            }
        }
        for (int p = p0; p < p1; p++)
            kk_ps_out(y + 2 * p, ys, J, acc[p - p0][0], sx, L->sc + 2 * p, L->bi + 2 * p, 2 * p + 1 < L->out);
    }
}

float kk_quant(const float *x, int n, int st, int8_t *q) {
    const float m = kk_absmax_c(x, 0, n, 1e-20f);
    kk_round_c(x, 127.0f * kk_recip_c(m), 0, n, st, q);
    return m;
}
