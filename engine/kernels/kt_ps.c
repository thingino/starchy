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

#define ST_MAX 1024
#define ROWS_MAX 12
static void row_to_float(const kk_layer *L, const uint8_t *nib, int o, float *f) {
    const int st = L->st;
    pair_t *d = (pair_t *)f;
    if (L->bits == 8) {
        const uint8_t *w = L->w + (size_t)o * st;
        for (int i = 0; i < st; i += 4) {
            const float a = g_i8f[w[i]], b = g_i8f[w[i + 1]], c = g_i8f[w[i + 2]], e = g_i8f[w[i + 3]];
            f[i] = a; f[i + 1] = b; f[i + 2] = c; f[i + 3] = e;
        }
    } else {
        const uint8_t *b = nib + (size_t)o * st / 2;
        const pair_t *tab = (const pair_t *)g_pair;
        for (int i = 0; i < st / 2; i += 4) {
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
    float o2[16] __attribute__((aligned(8)));
    for (int o = 0; o < L->out; o += 2) {
        const int two = o + 1 < L->out;
        row_to_float(L, nib, o, wf[0]);
        if (two) row_to_float(L, nib, o + 1, wf[1]);
        for (int j = 0; j < J; j += 4) {
            const float *x[4];
            for (int r = 0; r < 4; r++) x[r] = xf + (size_t)(j + r < J ? j + r : J - 1) * st;
            ps_dot_4x2(x[0], x[1], x[2], x[3], wf[0], wf[two], st / 2, o2);
            for (int r = 0; r < 4 && j + r < J; r++)
                for (int c = 0; c <= two; c++)
                    y[(size_t)(j + r) * ys + o + c] = (o2[4 * r + 2 * c] + o2[4 * r + 2 * c + 1]) * (sx[j + r] * L->sc[o + c]) + L->bi[o + c];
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
