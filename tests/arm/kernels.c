// Every NEON float kernel against the portable loop it replaces, on inputs from ordinary size
// down to denormals (tests/arm/run.sh). With ordinary inputs the bits must be equal. With tiny
// ones, where ARMv7 NEON flushes denormals to zero and VFP does not, int8 results must still be
// equal and float results may differ only by less than 2^-60: far under half an ulp of anything
// that reaches an int16 sample.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kt_neon.h"
#ifndef __aarch64__
#include "float_neon.h"
#include "tv.h"
#include "tv_kernels.h"
#endif

#define NFFT 1024
#define NB 513
#define NBP 514
#define WIN 768
#include "kt_math.inc"

int kk_fft4(float *re, float *im, int nfft, int len, const float *sine) {      // fftn() below: all scalar
    (void)re; (void)im; (void)nfft; (void)len; (void)sine;
    return 0;
}

static uint32_t rs = 1;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static int tiny;            // exponent of the smallest inputs
// random sign and mantissa; the magnitude is 2^tiny .. 2^0, sometimes zero
static float val(void) {
    if (rnd() % 16 == 0) return 0.0f;
    return ldexpf((rnd() & 1 ? -1.0f : 1.0f) * (1.0f + (float)(rnd() >> 9) * 0x1p-23f), -(int)(rnd() % (unsigned)(1 - tiny)));
}
static void fill(float *p, int n) { for (int i = 0; i < n; i++) p[i] = val(); }

static int bad;
static long differ;
static void same_f(const char *name, const float *a, const float *b, int n) {
    for (int i = 0; i < n; i++)
        if (memcmp(a + i, b + i, 4)) {
            differ++;
            if (!tiny || !(fabsf(a[i] - b[i]) < 0x1p-60f)) {
                if (bad++ < 10) printf("FAIL %s [%d] tiny 2^%d: %a, portable %a\n", name, i, tiny, b[i], a[i]);
            }
        }
}
static void same_q(const char *name, const int8_t *a, const int8_t *b, int n) {
    if (memcmp(a, b, n) && bad++ < 10) printf("FAIL %s: int8 differ, tiny 2^%d\n", name, tiny);
}

#define D 160
#define N 1024
static float x[N * 8], w[N * 8], a[N * 8], b[N * 8], c[N], d[N], u[N], v[N];

static void kanti(void) {
    static int8_t qa[N + 16], qb[N + 16], wi[D * 9];
    for (int n = 1; n <= 656; n += 1 + rnd() % 37) {
        const int st = (n + 15) & ~15;
        fill(x, n);
        float m = kk_absmax_c(x, 0, n, 1e-20f);
        kk_round_c(x, 127.0f * kk_recip_c(m), 0, n, st, qa);
        float mb = kk_quant_neon(x, n, st, qb);
        same_f("kk_quant max", &m, &mb, 1);
        same_q("kk_quant", qa, qb, st);
    }
    fill(a, N);
    for (int i = 0; i < N; i++) a[i] *= 8.0f;
    memcpy(b, a, sizeof(float) * N);
    for (int i = 0; i < N; i++) a[i] = f_gelu(a[i]);
    int done = kk_gelu_neon(b, N, g_gelu);
    for (int i = done; i < N; i++) b[i] = f_gelu(b[i]);
    same_f("kk_gelu", a, b, N);

    for (int i = 0; i < D * 9; i++) wi[i] = (int8_t)rnd();
    static float ts[D], z[D * 9];
    fill(ts, D); fill(z, D * 9);
    for (int i = 0; i < D; i++) { float s = 0.0f; for (int n = 0; n < 9; n++) s += (float)wi[i * 9 + n] * z[n * D + i]; a[i] = s * ts[i]; }
    int8_t *wc = malloc(D * 9);                 // never freed: the kernel caches the weights by address
    memcpy(wc, wi, D * 9);
    if (kk_taps_neon(b, D, z, D, wc, 9, ts) == D) same_f("kk_taps", a, b, D);

    fill(x, NFFT); fill(x + NFFT, NFFT);
    memcpy(a, x, sizeof(float) * 2 * NFFT); memcpy(b, x, sizeof(float) * 2 * NFFT);
    fftn(a, a + NFFT);
    // fftn() again with the NEON stages: its first pass, then kk_fft4_neon in place of the loop
    {
        float *re = b, *im = b + NFFT;
        static uint16_t rv[NFFT];
        for (int i = 0; i < NFFT; i++) { int j = 0, t = i; for (int e = 0; e < 5; e++) { j = j << 2 | (t & 3); t >>= 2; } rv[i] = (uint16_t)j; }
        for (int i = 0; i < NFFT; i++) { const int j = rv[i]; if (j > i) { float t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
        for (float *pr = re, *pi = im; pr < re + NFFT; pr += 4, pi += 4) {
            const float a0r = pr[0], a0i = pi[0], b1r = pr[1], b1i = pi[1], b2r = pr[2], b2i = pi[2], b3r = pr[3], b3i = pi[3], t0r = a0r + b2r, t0i = a0i + b2i, t1r = a0r - b2r, t1i = a0i - b2i, t2r = b1r + b3r, t2i = b1i + b3i, t3r = b1r - b3r, t3i = b1i - b3i;
            pr[0] = t0r + t2r; pi[0] = t0i + t2i; pr[2] = t0r - t2r; pi[2] = t0i - t2i; pr[1] = t1r + t3i; pi[1] = t1i - t3r; pr[3] = t1r - t3i; pi[3] = t1i + t3r;
        }
        for (int len = 16; len <= NFFT; len <<= 2)
            if (kk_fft4_neon(re, im, NFFT, len, g_sin) != len / 4) bad++, printf("FAIL kk_fft4 count\n");
    }
    same_f("kk_fft4", a, b, 2 * NFFT);

    static float aN[512], aH[512], ph[512], S[4 * NBP], yr[2][NBP], yi[2][NBP];
    for (int i = 0; i < 512; i++) aN[i] = val() * 12.0f - (rnd() % 8 ? 0 : 75.0f), aH[i] = val() * 6.0f, ph[i] = val() * 300.0f;
    fill(S, 4 * NBP);
    for (int k = 0; k < 512; k++) {
        const float mn = f_exp(aN[k]);
        float re = mn * S[2 * NBP + k], im = mn * S[3 * NBP + k], s, co;
        const float m = f_exp(aH[k]);
        f_sincos(ph[k], &s, &co); s *= m; co *= m;
        re += co * S[k] - s * S[NBP + k]; im += co * S[NBP + k] + s * S[k];
        yr[0][k] = re; yi[0][k] = im;
    }
    if (kk_bins_neon(yr[1], yi[1], aN, aH, ph, S, NBP, 1, g_sin) != 512) bad++;
    same_f("kk_bins re", yr[0], yr[1], 512);
    same_f("kk_bins im", yi[0], yi[1], 512);

    // the matmul's float epilogue, with tiny scales and biases
    static int8_t wm[8 * 656], xq[9 * 656];
    static float sc[8], bi[8], sx[9], ya[9 * 8], yb[9 * 8];
    for (int i = 0; i < (int)sizeof wm; i++) wm[i] = (int8_t)(rnd() % 255 - 127);
    for (int i = 0; i < (int)sizeof xq; i++) xq[i] = (int8_t)(rnd() % 255 - 127);
    for (int i = 0; i < 8; i++) sc[i] = fabsf(val()), bi[i] = val();
    for (int i = 0; i < 9; i++) sx[i] = fabsf(val());
    const kk_layer L = {(const uint8_t *)wm, 8, 7, 656, sc, bi};
    memset(ya, 0, sizeof ya); memset(yb, 0, sizeof yb);
    kk_lin_c(&L, xq, sx, 9, ya, 8);
    kk_lin_neon(&L, xq, sx, 9, yb, 8);
    // scales multiply an integer of up to 2^23: a flushed product is still below 2^-60
    same_f("kk_lin", ya, yb, 9 * 8);
}

#ifndef __aarch64__
static void engine(void) {
    enum { C = 128, T = 8, M = 256 };
    static int8_t qa[T * C], qb[T * C];
    const float inv = 127.0f / (0.1f + fabsf(val()));
    fill(x, T * C);
    for (int i = 0; i < T * C; i++) qa[i] = tv_quant(x[i], inv);
    neon_f_quantize(x, T * C, inv, qb);
    same_q("quantize", qa, qb, T * C);

    fill(w, C); fill(d, C);
    for (int t = 0; t < T; t++) {
        const float *xt = x + t * C;
        float mean = 0, var = 0;
        for (int i = 0; i < C; i++) mean += xt[i];
        mean /= C;
        for (int i = 0; i < C; i++) var += (xt[i] - mean) * (xt[i] - mean);
        const float s = 1.0f / sqrtf(var / C + 1e-5f);
        for (int i = 0; i < C; i++) { a[t * C + i] = (xt[i] - mean) * s * w[i] + d[i]; qa[t * C + i] = tv_quant(a[t * C + i], inv); }
    }
    neon_f_layer_norm(x, T, C, w, d, 0, b, NULL);
    same_f("layer_norm", a, b, T * C);
    neon_f_layer_norm(x, T, C, w, d, inv, NULL, qb);
    same_q("layer_norm_q8", qa, qb, T * C);

    fill(w, TV_KERNEL * C); fill(x, TV_KERNEL * C);
    for (int ch = 0; ch < C; ch++) {
        float s = d[ch];
        for (int k = 0; k < TV_KERNEL; k++) s += w[k * C + ch] * x[k * C + ch];
        qa[ch] = tv_quant(s, inv);
    }
    neon_f_dw_row(x, C, w, d, inv, qb);
    same_q("dw_row", qa, qb, C);

    fill(a, 32); fill(c, 16); fill(d, 16); memcpy(b, a, 32 * 4);
    for (int i = 0; i < 16; i++) { const float p = a[2 * i], q = a[2 * i + 1]; a[2 * i] = p * c[i] - q * d[i]; a[2 * i + 1] = p * d[i] + q * c[i]; }
    neon_f_rotary(b, c, d, 16);
    same_f("rotary", a, b, 32);

    static float tw[4][M];
    for (int len = 8; len <= M / 2; len <<= 1) {
        const int half = len / 2;
        for (int i = 0; i < 4; i++) fill(tw[i], M);
        fill(x, 2 * M); memcpy(a, x, 2 * M * 4); memcpy(b, x, 2 * M * 4);
        float *re = a, *im = a + M;
        for (int i = 0; i < M; i += len)
            for (int k = 0; k < half; k++) {
                const float wr = tw[0][k], wj = tw[1][k];
                const int p = i + k, q = p + half;
                const float tr = re[q] * wr - im[q] * wj, ti = re[q] * wj + im[q] * wr;
                re[q] = re[p] - tr; im[q] = im[p] - ti; re[p] += tr; im[p] += ti;
            }
        neon_dsp_fft1(b, b + M, M, len, tw[0], tw[1]);
        same_f("fft stage", a, b, 2 * M);
        memcpy(a, x, 2 * M * 4); memcpy(b, x, 2 * M * 4);
        for (int k = 0; k < half; k++)
            for (int i = 0; i < M; i += 2 * len) {
                float *r0 = re + i + k, *i0 = im + i + k;
                float x0r = r0[0], x0i = i0[0], x1r = r0[half], x1i = i0[half], x2r = r0[len], x2i = i0[len], x3r = r0[len + half], x3i = i0[len + half];
                float tr, ti;
                tr = x1r * tw[0][k] - x1i * tw[1][k]; ti = x1r * tw[1][k] + x1i * tw[0][k];
                x1r = x0r - tr; x1i = x0i - ti; x0r += tr; x0i += ti;
                tr = x3r * tw[0][k] - x3i * tw[1][k]; ti = x3r * tw[1][k] + x3i * tw[0][k];
                x3r = x2r - tr; x3i = x2i - ti; x2r += tr; x2i += ti;
                tr = x2r * tw[2][k] - x2i * tw[3][k]; ti = x2r * tw[3][k] + x2i * tw[2][k];
                r0[len] = x0r - tr; i0[len] = x0i - ti; r0[0] = x0r + tr; i0[0] = x0i + ti;
                tr = x3r * tw[2][k + half] - x3i * tw[3][k + half]; ti = x3r * tw[3][k + half] + x3i * tw[2][k + half];
                r0[len + half] = x1r - tr; i0[len + half] = x1i - ti; r0[half] = x1r + tr; i0[half] = x1i + ti;
            }
        neon_dsp_fft2(b, b + M, M, len, tw[0], tw[1], tw[2], tw[3]);
        same_f("fft two stages", a, b, 2 * M);
    }

    fill(x, 4 * M); memcpy(a, x, 4 * M * 4); memcpy(b, x, 4 * M * 4);
    for (int k = 0; k < M; k++) {
        const float p = a[k] * a[2 * M + k] - a[M + k] * a[3 * M + k], q = a[k] * a[3 * M + k] + a[M + k] * a[2 * M + k];
        a[k] = p; a[M + k] = q;
    }
    neon_dsp_cmul(b, b + M, b + 2 * M, b + 3 * M, M);
    same_f("cmul", a, b, 2 * M);

    fill(x, 5 * M);
    memcpy(a, x, 2 * M * 4); memcpy(b, x, 2 * M * 4);
    for (int i = 0; i < M; i++) { a[i] += x[2 * M + i] * x[3 * M + i]; a[M + i] += x[4 * M + i]; }
    neon_dsp_ola(b, b + M, x + 2 * M, x + 3 * M, x + 4 * M, M);
    same_f("ola", a, b, 2 * M);
    for (int i = 0; i < M; i++) a[i] = x[i] * x[M + i];
    neon_dsp_mul(x, x + M, b, M);
    same_f("mul", a, b, M);
}
#endif

int main(void) {
    tables();
    static const int low[] = {0, -20, -60, -100, -126, -149};
    for (int l = 0; l < 6; l++) {
        tiny = low[l];
        differ = 0;
        for (int pass = 0; pass < 20; pass++) {
            kanti();
#ifndef __aarch64__
            engine();
#endif
        }
        printf("inputs down to 2^%d: %ld float results differ\n", tiny, differ);
    }
    printf(bad ? "ARM KERNEL CHECK FAIL (%d)\n" : "ARM KERNEL CHECK PASS\n", bad);
    return bad != 0;
}
