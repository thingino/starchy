// isa_neon.c (built with NEON) as seen by isa_arm.c.
#ifndef ISA_NEON_H
#define ISA_NEON_H
#include "kern.h"

int kern_neon_linear_prepare(tv_linear *L, kern_linear *B, int8_t *w);
void kern_neon_linear_run(const tv_linear *L, const int8_t *x, int T, void *out, const tv_epilogue *e);
int kern_neon_attn_head(const kern_attn *a, int h, const int8_t *q, int q_stride, int rows, const uint8_t *lut, int lim,
                        int32_t *acc, int acc_stride, int32_t *sum);
#endif
