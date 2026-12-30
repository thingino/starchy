// Kernels of the Kanti Tiny engine (engine/kanti/kt.c): one instruction-set file per build target
// implements these (kt_none.c, kt_mxu2.c, kt_ps.c, kt_mxu3.c; see starchy/build.sh). Every file
// gives the same output bits as kt_none.c on the same CPU.
#ifndef KT_KERN_H
#define KT_KERN_H
#include <stddef.h>
#include <stdint.h>

// One int8 matrix: out rows of st weights (st a multiple of 16) as the engine keeps them: 3 bits
// as bit planes (48 bytes for 128 weights), 4 bits as nibbles (16 bytes for 32), or int8.
typedef struct {
    const uint8_t *w;
    int bits, out, st;
    const float *sc, *bi;       // per output
} kk_layer;

void kk_init(void);
int kk_ps_ok(void);                   // kt_ps.c: paired single works (for kt_ps_float.c)
void kk_ps_out(float *y, int ys, int J, const float *acc, const float *sx, const float *sc, const float *bi, int two);  // kt_ps_float.c
// n blocks of 128 3-bit weights or 32 4-bit weights to int8; o is 16-byte aligned.
void kk_unpack(int bits, const uint8_t *b, int8_t *o, int n);
// y[j * ys + o] = (float)dot(W[o], xq[j]) * (sx[j] * sc[o]) + bi[o], J <= 16 rows of st int8.
void kk_lin(const kk_layer *L, const int8_t *xq, const float *sx, int J, float *y, int ys);
// Quantizes x[n] to q[st] (zero padded) with the scale max|x| / 127; returns max|x|.
float kk_quant(const float *x, int n, int st, int8_t *q);

// Float loops of kt.c. Each does a leading part and returns how much; kt.c does the rest.
// t[i] = (sum over n of (float)w[i * k + n] * z[n * stride + i]) * ts[i], i < D, in order of n.
int kk_taps(float *t, int D, const float *z, int stride, const int8_t *w, int k, const float *ts);
// f_gelu in place; tab: the GELU table.
int kk_gelu(float *h, int n, const float *tab);
// The radix-4 butterflies of one FFT stage (len >= 16) for k = 0 up to the returned count, in every
// group. sine: kt_math.inc's table.
int kk_fft4(float *re, float *im, int nfft, int len, const float *sine);
// One frame's bins: noise source shaped by aN, plus (v) the pulse source shaped by aH and phase ph.
// S: the spectra, 4 rows of nb (pulse re, im, noise re, im).
int kk_bins(float *yr, float *yi, const float *aN, const float *aH, const float *ph, const float *S, int nb, int v, const float *sine);

// ---- portable versions, used by the files that do not take a kernel over

static inline void kk_unpack_c(int bits, const uint8_t *b, int8_t *o, int n) {
    if (bits == 3) {
        for (; n--; b += 48)
            for (int g = 0; g < 8; g++)
                for (int a = 0; a < 16; a++)
                    *o++ = (int8_t)(((b[(g >> 2) * 16 + a] >> (2 * (g & 3)) & 3) | (b[32 + a] >> g & 1) << 2) - 4);
    } else {
        for (; n--; b += 16)
            for (int g = 0; g < 8; g += 4)
                for (int a = 0; a < 16; a++) *o++ = (int8_t)((b[a] >> g & 15) - 8);
    }
}

// Matrix rows are unpacked in groups that fill whole blocks: returns the group's rows, sets the
// packed bytes and blocks of a group.
static inline int kk_group(const kk_layer *L, int *blocks, int *bytes) {
    const int blk = L->bits == 3 ? 128 : 32;
    int g = 1;
    while (g * L->st & (blk - 1)) g *= 2;
    *blocks = g * L->st / blk;
    *bytes = *blocks * (L->bits == 3 ? 48 : 16);
    return g;
}

static inline float kk_recip_c(float x) {
    union { float f; uint32_t u; } v;
    v.f = x; v.u = 0x7EF311C7u - v.u;
    float y = v.f;
    for (int i = 0; i < 3; i++) y = y * (2.0f - x * y);
    return y;
}

static inline float kk_absmax_c(const float *x, int i, int n, float m) {
    for (; i < n; i++) {
        const float a = x[i] < 0 ? -x[i] : x[i];
        if (a > m) m = a;
    }
    return m;
}

static inline void kk_round_c(const float *x, float inv, int i, int n, int st, int8_t *q) {
    for (; i < n; i++) {
        union { float f; int32_t i; } v;
        v.f = x[i] * inv + 12582912.0f;
        q[i] = (int8_t)v.i;
    }
    for (; i < st; i++) q[i] = 0;
}

static inline void kk_lin_c(const kk_layer *L, const int8_t *xq, const float *sx, int J, float *y, int ys) {
    static int8_t rows[8 * 1024];
    int blocks = 0, bytes = 0;
    const int g = L->bits == 8 ? 1 : kk_group(L, &blocks, &bytes);
    const int st = L->st;
    const uint8_t *w = L->w;
    const int8_t *row = rows;
    for (int o = 0; o < L->out; o++, row += st) {
        if (L->bits == 8) row = (const int8_t *)L->w + o * st;
        else if (!(o & (g - 1))) { kk_unpack_c(L->bits, w, rows, blocks); row = rows; w += bytes; }
        const int8_t *x = xq;
        for (int j = 0; j < J; j++, x += st) {
            int32_t a = 0;
            for (int i = 0; i < st; i++) a += (int32_t)row[i] * x[i];
            y[j * ys + o] = (float)a * (sx[j] * L->sc[o]) + L->bi[o];
        }
    }
}

#endif
