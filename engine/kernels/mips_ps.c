// MIPS paired single (T21/T23, XBurst1 without MXU): the FPU's madd.ps for the float-summed
// matmul and attention. Checked at start (FIR, then a self-test with SIGILL caught); without it
// the portable kernels run.
#include "kern.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Paired single (T21/T23: their only SIMD). The FPU runs madd.ps, two float multiply-adds, at the
// rate of one madd.s. With 32-bit FPU registers (FIR.F64 = 0) a pair is an even/odd register pair,
// even = lane 0, so ldc1 of two consecutive floats fills both lanes. GCC emits .ps only with
// -mfp64, hence the hand-written loops; madd.ps is written as a .word. The lanes hold separate
// partial sums of exact integer products, added at the end, so the results stay exact integers.
#if defined(__mips__) && defined(__mips_hard_float)
static int g_ps;                    // paired single usable (ps_init)
static float i8f[256];              // int8 -> float, indexed by the byte (ps_init)

// XBurst1 fuses madd.s only with FCSR.MAC2008 (bit 20) set. 3.10 kernels start tasks with it set,
// 4.4 and 7.4 do not, and the output must be the same bits on every kernel. Threads inherit it.
__attribute__((constructor)) static void mac2008_on(void) {
    unsigned f;
    __asm__ volatile("cfc1 %0, $31" : "=r"(f));
    f |= 1u << 20;
    __asm__ volatile("ctc1 %0, $31" : : "r"(f));
}
#define PS_STR_(x) #x
#define PS_STR(x) PS_STR_(x)
#define PS_MADD(fd, fs, ft) ".word 0x4C000026 | (" PS_STR(fd) "<<21) | (" PS_STR(ft) "<<16) | (" PS_STR(fs) "<<11) | (" PS_STR(fd) "<<6)\n"
#define PS_CLOBBER "$f0","$f1","$f2","$f3","$f4","$f5","$f6","$f7","$f8","$f9","$f10","$f11","$f12","$f13","$f14","$f15", \
                   "$f16","$f17","$f18","$f19","$f20","$f21","$f22","$f23","$f24","$f25","$f26","$f27", \
                   "$f28","$f29","$f30","$f31"
#include <setjmp.h>
#include <signal.h>
static sigjmp_buf ps_trap;
static void ps_sigill(int sig) { (void)sig; siglongjmp(ps_trap, 1); }

// Dot products of rows x0..x3 with rows y0, y1 over 2 * np floats (np a multiple of 4, all
// 8-byte aligned; reads 8 bytes past each row). Row r and column c: o[4r + 2c] + o[4r + 2c + 1].
// madd.ps takes 2 cycles and an ldc1 issued right after one is nearly free, while grouped loads
// cost 2 cycles each (T21N): so every load fetches the next step's pair right after a madd.ps,
// y alternating between f24/f26 and f28/f30, and the pointer steps fill the remaining slots.
static void ps_dot_4x2(const float *x0, const float *x1, const float *x2, const float *x3, const float *y0,
                       const float *y1, int np, float *o) {
    __asm__ volatile(
        ".set push\n .set noreorder\n"
        "mtc1 $zero,$f0\n mtc1 $zero,$f1\n mtc1 $zero,$f2\n mtc1 $zero,$f3\n mtc1 $zero,$f4\n mtc1 $zero,$f5\n"
        "mtc1 $zero,$f6\n mtc1 $zero,$f7\n mtc1 $zero,$f8\n mtc1 $zero,$f9\n mtc1 $zero,$f10\n mtc1 $zero,$f11\n"
        "mtc1 $zero,$f12\n mtc1 $zero,$f13\n mtc1 $zero,$f14\n mtc1 $zero,$f15\n"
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

// acc[0..15] += w[j] * v[j][off / 4 + 0..15] for j < n (n even, > 0); w2 holds each weight twice (w, w),
// acc and the value rows 8-byte aligned. Reads w2 and v two entries past n (valid rows), and
// two values per pass with the loads in the slots after each madd.ps, as in ps_dot_4x2.
static void ps_wv16(const float *w2, const float *const *v, int n, float *acc, int off) {
    const float *tc, *tn;
    __asm__ volatile(
        ".set push\n .set noreorder\n"
        "ldc1 $f0,0(%[a])\n ldc1 $f2,8(%[a])\n ldc1 $f4,16(%[a])\n ldc1 $f6,24(%[a])\n"
        "ldc1 $f8,32(%[a])\n ldc1 $f10,40(%[a])\n ldc1 $f12,48(%[a])\n ldc1 $f14,56(%[a])\n"
        "lw %[tc],0(%[v])\n lw %[tn],4(%[v])\n ldc1 $f16,0(%[w])\n ldc1 $f26,8(%[w])\n"
        "addu %[tc],%[tc],%[off]\n addu %[tn],%[tn],%[off]\n"
        "ldc1 $f18,0(%[tc])\n ldc1 $f20,8(%[tc])\n ldc1 $f22,16(%[tc])\n ldc1 $f24,24(%[tc])\n"
        "1:\n"
        PS_MADD(0, 16, 18)
        "ldc1 $f18,32(%[tc])\n"
        PS_MADD(2, 16, 20)
        "ldc1 $f20,40(%[tc])\n"
        PS_MADD(4, 16, 22)
        "ldc1 $f22,48(%[tc])\n"
        PS_MADD(6, 16, 24)
        "ldc1 $f24,56(%[tc])\n"
        PS_MADD(8, 16, 18)
        "ldc1 $f18,0(%[tn])\n"
        PS_MADD(10, 16, 20)
        "ldc1 $f20,8(%[tn])\n"
        PS_MADD(12, 16, 22)
        "ldc1 $f22,16(%[tn])\n"
        PS_MADD(14, 16, 24)
        "ldc1 $f24,24(%[tn])\n"
        PS_MADD(0, 26, 18)
        "ldc1 $f18,32(%[tn])\n"
        PS_MADD(2, 26, 20)
        "ldc1 $f20,40(%[tn])\n"
        PS_MADD(4, 26, 22)
        "ldc1 $f22,48(%[tn])\n"
        PS_MADD(6, 26, 24)
        "ldc1 $f24,56(%[tn])\n"
        PS_MADD(8, 26, 18)
        "lw %[tc],8(%[v])\n"
        PS_MADD(10, 26, 20)
        "addu %[tc],%[tc],%[off]\n"
        "ldc1 $f16,16(%[w])\n"
        PS_MADD(12, 26, 22)
        "ldc1 $f18,0(%[tc])\n"
        PS_MADD(14, 26, 24)
        "ldc1 $f20,8(%[tc])\n"
        "ldc1 $f22,16(%[tc])\n"
        "ldc1 $f24,24(%[tc])\n"
        "lw %[tn],12(%[v])\n"
        "addu %[tn],%[tn],%[off]\n"
        "ldc1 $f26,24(%[w])\n"
        "addiu %[n],%[n],-2\n"
        "addiu %[v],%[v],8\n"
        "bnez %[n],1b\n"
        "addiu %[w],%[w],16\n"
        "sdc1 $f0,0(%[a])\n sdc1 $f2,8(%[a])\n sdc1 $f4,16(%[a])\n sdc1 $f6,24(%[a])\n"
        "sdc1 $f8,32(%[a])\n sdc1 $f10,40(%[a])\n sdc1 $f12,48(%[a])\n sdc1 $f14,56(%[a])\n"
        ".set pop\n"
        : [w] "+r"(w2), [v] "+r"(v), [n] "+r"(n), [tc] "=&r"(tc), [tn] "=&r"(tn)
        : [a] "r"(acc), [off] "r"(off)
        : "memory", PS_CLOBBER);
}

// FIR.PS set and FIR.F64 clear (pairs are register pairs), then a check of both kernels over
// several loop iterations, with SIGILL caught in case an FPU claims PS it does not run.
static int ps_check(void);
static void ps_init(void) {
    uint32_t fir;
    __asm__ volatile("cfc1 %0,$0" : "=r"(fir));
    if (!(fir >> 18 & 1) || (fir >> 22 & 1) || getenv("TV_NO_PS")) return;
    struct sigaction sa, old;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = ps_sigill;
    sigaction(SIGILL, &sa, &old);
    if (!sigsetjmp(ps_trap, 1)) g_ps = ps_check();
    for (int i = 0; i < 256; i++) i8f[i] = (float)(int8_t)i;
    sigaction(SIGILL, &old, NULL);
}

static int ps_check(void) {
    static float x[4][24] __attribute__((aligned(8))), y[2][24] __attribute__((aligned(8))), o[16] __attribute__((aligned(8)));
    static float w2[12] __attribute__((aligned(8))), acc[16] __attribute__((aligned(8)));
    const float *v[6] = {x[0], x[1], x[2], x[0], x[0], x[0]};
    for (int i = 0; i < 24; i++) {
        for (int r = 0; r < 4; r++) x[r][i] = (float)((r * 24 + i) % 37 - 13);
        y[0][i] = (float)(3 * i - 7); y[1][i] = (float)(i * i % 41 - 20);
    }
    ps_dot_4x2(x[0], x[1], x[2], x[3], y[0], y[1], 12, o);
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 2; c++) {
            float e = 0;
            for (int i = 0; i < 24; i++) e += x[r][i] * y[c][i];
            if (o[4 * r + 2 * c] + o[4 * r + 2 * c + 1] != e) return 0;
        }
    for (int j = 0; j < 3; j++) w2[2 * j] = w2[2 * j + 1] = (float)(j + 2);
    w2[6] = w2[7] = 0;              // padding to an even count, and the entries read past it
    for (int i = 0; i < 16; i++) acc[i] = (float)i;
    ps_wv16(w2, v, 4, acc, 0);
    for (int i = 0; i < 16; i++) {
        float e = (float)i;
        for (int j = 0; j < 3; j++) e += (float)(j + 2) * v[j][i];
        if (acc[i] != e) return 0;
    }
    for (int i = 0; i < 16; i++) acc[i] = (float)i;
    ps_wv16(w2, v, 4, acc, 32);
    for (int i = 0; i < 16; i++) {
        float e = (float)i;
        for (int j = 0; j < 3; j++) e += (float)(j + 2) * v[j][8 + i];
        if (acc[i] != e) return 0;
    }
    return 1;
}


// Paired-single matmul: about 3.5 ns per multiply-add in place against 1.5 for the kernel with
// everything in L1, the rest is memory (T21N). Weights row-major int8, a block of 16 outputs
// converted to float per chunk of rows through a table (a converting loop cost more than the
// blocking saved); 4 x 8 output tiles whose output lines are prefetched before the kernel runs,
// so the epilogue does not wait on DDR for each store (it did: ~100 ns per output value).
static long linear_run_ps(const tv_linear *L, const int8_t *x, int T, void *out, const tv_epilogue *e) {
    const kern_linear *B = L->backend;
    const int K = L->K, N = L->N, N4 = (N + 3) & ~3, es = e->mode == TV_EPI_Q8 ? 1 : 4;
    const int tb = K >= 512 ? 128 : 64, nb = 16;     // best of a sweep on a T21N
    float *xf = tv_alloc((size_t)(tb + 4) * K * sizeof(float)), *wf = tv_alloc((size_t)(nb + 8) * K * sizeof(float));
    float v[32], o[16] __attribute__((aligned(8)));
    for (int t0 = 0; t0 < T; t0 += tb) {
        const int t1 = t0 + tb < T ? t0 + tb : T;
        for (size_t i = 0; i < (size_t)(t1 - t0) * K; i++) xf[i] = i8f[(uint8_t)x[(size_t)t0 * K + i]];
        for (int n0 = 0; n0 < N4; n0 += nb) {
            const int n1 = n0 + nb < N4 ? n0 + nb : N4;
            const int8_t *wb = B->w + (size_t)n0 * K;
            for (size_t i = 0; i < (size_t)(n1 - n0) * K; i++) wf[i] = i8f[(uint8_t)wb[i]];
            for (int t = t0; t < t1; t += 4) {
                const int rows = t1 - t < 4 ? t1 - t : 4;
                const float *xr[4];
                for (int r = 0; r < 4; r++) xr[r] = xf + (size_t)(t - t0 + (r < rows ? r : rows - 1)) * K;
                for (int n = n0; n < n1; n += 8) {
                    const int cols = (N - n < 8 ? N - n : 8), pairs = (n1 - n < 8 ? n1 - n : 8) / 2;
                    for (int r = 0; r < rows; r++)       // the stores below would wait on DDR otherwise
                        __builtin_prefetch((const char *)out + ((size_t)(t + r) * N + n) * es, 1, 0);
                    for (int c = 0; c < pairs; c++) {
                        const float *wr = wf + (size_t)(n - n0 + 2 * c) * K;
                        ps_dot_4x2(xr[0], xr[1], xr[2], xr[3], wr, wr + K, K / 2, o);
                        for (int r = 0; r < 4; r++)
                            for (int j = 0; j < 2; j++) v[r * 8 + 2 * c + j] = o[4 * r + 2 * j] + o[4 * r + 2 * j + 1];
                    }
                    epi_tile(e, out, (size_t)t * N + n, N, v, B->scale + n, L->bias + n, rows, cols);
                }
            }
        }
    }
    tv_free(xf); tv_free(wf);
    return 0;
}

// Row-major [N4][K] weights, converted to float a block at a time.
static int ps_prepare(tv_linear *L, kern_linear *B, int8_t *w) {
    (void)B; (void)w;
    if (!g_ps || L->K % 8 || L->K > 1024) return 0;
    return 1;
}

void kern_isa_init(void) { ps_init(); }
int kern_isa_paired_single(void) { return g_ps; }
int kern_isa_linear_prepare(tv_linear *L, kern_linear *B, int8_t *w) { return ps_prepare(L, B, w); }
long kern_isa_linear_run(const tv_linear *L, const int8_t *x, int T, void *out, const tv_epilogue *e) { return linear_run_ps(L, x, T, out, e); }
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
    ps_dot_4x2(x0, x1, x2, x3, y0, y1, np, o);
}
void kern_isa_wv16(const float *w2, const float *const *v, int n, float *acc, int off) { ps_wv16(w2, v, n, acc, off); }
#else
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
#endif
