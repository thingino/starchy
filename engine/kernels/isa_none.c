// No instruction-set kernels: the portable code only (hosts, ARM for now, and the plain C
// reference on a camera).
#include "kern.h"
#include <stddef.h>

void kern_isa_init(void) {}
int kern_isa_paired_single(void) { return 0; }
int kern_isa_linear_prepare(tv_linear *L, kern_linear *B, int8_t *w) { (void)L; (void)B; (void)w; return 0; }
long kern_isa_linear_run(const tv_linear *L, const int8_t *x, int T, void *out, const tv_epilogue *e) { (void)L; (void)x; (void)T; (void)out; (void)e; return 0; }
int kern_isa_dot_rows_i8(const int8_t *x, const int8_t *W, int N, int K, int32_t *out) { (void)x; (void)W; (void)N; (void)K; (void)out; return 0; }
const tv_attn_ops *kern_isa_attn(void) { return NULL; }
void *kern_isa_attn_create(int T, int heads, int head_dim) { (void)T; (void)heads; (void)head_dim; return NULL; }
void kern_isa_attn_put(void *isa, int t, const int8_t *k, const int8_t *v) { (void)isa; (void)t; (void)k; (void)v; }
void kern_isa_attn_free(void *isa) { (void)isa; }
int kern_isa_attn_head(const kern_attn *a, int h, const int8_t *q, int q_stride, int rows, const uint8_t *lut, int lim,
                       int32_t *acc, int acc_stride, int32_t *sum) {
    (void)a; (void)h; (void)q; (void)q_stride; (void)rows; (void)lut; (void)lim; (void)acc; (void)acc_stride; (void)sum;
    return 0;
}
void kern_isa_dot_4x2(const float *x0, const float *x1, const float *x2, const float *x3, const float *y0,
                      const float *y1, int np, float *o) {
    (void)x0; (void)x1; (void)x2; (void)x3; (void)y0; (void)y1; (void)np; (void)o;
}
void kern_isa_wv16(const float *w2, const float *const *v, int n, float *acc, int off) { (void)w2; (void)v; (void)n; (void)acc; (void)off; }
