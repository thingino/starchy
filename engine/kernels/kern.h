// Internal interface of the kernel backend: the portable kernels (generic.c) and the one
// instruction-set file a build links beside them (isa_none.c, mips_ps.c, mips_mxu2.c,
// mips_mxu3.c; see starchy/build.sh). An instruction-set file implements the paths
// it accelerates (kern_isa_*); whatever it does not take runs the portable code. Every path gives the same
// integers, and the same float bits as the portable code on the same CPU.
#ifndef KERN_H
#define KERN_H
#include "tv_kernels.h"
#include <stdint.h>
#include <string.h>

// Per-linear data. w is row-major [N4][K] (N padded to 4 with zero rows) until a layout is chosen.
typedef struct {
    int8_t *w;
    float *scale;       // [N4] in_scale * ws[n]
    int run;            // MXU2: 16-byte steps an int16 lane can accumulate without overflow, 0 = none
    int nib;            // portable: all weights in [-7, 7], stored + 8 (see mm_mix)
    int32_t *wsum;      // portable, nib: sum of each output's weights [N4]
    int isa;            // the instruction-set file runs this layer
} kern_linear;

#define ATT_TILE 64                 // queries per call of the attention kernels

// The portable attention's state; isa: the instruction-set file's own data (attn_create).
typedef struct {
    int T, heads, hd;
    int8_t *kr, *vr;                // [head][position][dim]
    int32_t *sc;                    // scores of a call's queries [ATT_TILE][T]
    void *isa;
} kern_attn;

// KERN_ISA_ALL (set by the build): the instruction-set file takes every matmul layer and the whole
// attention (mips_mxu2), so the portable matmul and attention are left out. Size only: without it
// they are linked but never run.

// Provided by the instruction-set file (isa_none.c has the do-nothing versions). Plain functions,
// not pointers: with LTO the small ones inline and fold, so a target leaves out what it never runs.
void kern_isa_init(void);
int kern_isa_paired_single(void);                  // tv_paired_single()
// Matmul: prepare gets w (row-major [N4][K], from tv_alloc) and returns 1 when it takes the layer
// (sets B->w, frees w), 0 to leave it to the portable kernels.
int kern_isa_linear_prepare(tv_linear *L, kern_linear *B, int8_t *w);
long kern_isa_linear_run(const tv_linear *L, const int8_t *x, int T, void *out, const tv_epilogue *e);
int kern_isa_dot_rows_i8(const int8_t *x, const int8_t *W, int N, int K, int32_t *out);     // 1: done
// Attention: a whole implementation (non-NULL), or parts of the portable one: per-stack data
// (create returns NULL for none) and a head (returns 0 to leave it to the portable code).
const tv_attn_ops *kern_isa_attn(void);
void *kern_isa_attn_create(int T, int heads, int head_dim);
void kern_isa_attn_put(void *isa, int t, const int8_t *k, const int8_t *v);
void kern_isa_attn_free(void *isa);
int kern_isa_attn_head(const kern_attn *a, int h, const int8_t *q, int q_stride, int rows, const uint8_t *lut, int lim,
                       int32_t *acc, int acc_stride, int32_t *sum);
// Float dot kernels the portable attention uses when kern_isa_paired_single() (mips_ps.c).
void kern_isa_dot_4x2(const float *x0, const float *x1, const float *x2, const float *x3, const float *y0,
                      const float *y1, int np, float *o);
void kern_isa_wv16(const float *w2, const float *const *v, int n, float *acc, int off);

// The epilogue of a rows x cols tile (at most 4 x 8) in one go: all values first, then one store
// loop for the mode. Per element with the mode test, the conversion and the multiply-add each
// waiting on the last, it cost about 1 ns per multiply-add of a 128-long layer on a T23.
static inline void epi_tile(const tv_epilogue *e, void *out, size_t at, int N, const float *v, const float *scale,
                            const float *bias, int rows, int cols) {
    float y[32];
    for (int r = 0; r < rows; r++)
        for (int j = 0; j < cols; j++) y[r * 8 + j] = v[r * 8 + j] * scale[j] + bias[j];
    if (e->mode == TV_EPI_STORE) {
        for (int r = 0; r < rows; r++)
            for (int j = 0; j < cols; j++) ((float *)out)[at + (size_t)r * N + j] = y[r * 8 + j];
    } else if (e->mode == TV_EPI_ADD) {
        for (int r = 0; r < rows; r++)
            for (int j = 0; j < cols; j++) ((float *)out)[at + (size_t)r * N + j] += y[r * 8 + j];
    } else {
        const float inv = e->inv;
        int8_t q[32];
        for (int r = 0; r < rows; r++)
            for (int j = 0; j < cols; j++) q[r * 8 + j] = tv_quant(y[r * 8 + j], inv);
        for (int r = 0; r < rows; r++)
            for (int j = 0; j < cols; j++) ((int8_t *)out)[at + (size_t)r * N + j] = e->lut ? e->lut[q[r * 8 + j] + 128] : q[r * 8 + j];
    }
}

#endif
