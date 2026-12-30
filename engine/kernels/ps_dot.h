// Paired-single macros and the 4 x 2 dot kernel, shared by mips_ps.c and kt_ps.c.
#ifndef PS_DOT_H
#define PS_DOT_H

#define PS_STR_(x) #x
#define PS_STR(x) PS_STR_(x)
#define PS_MADD(fd, fs, ft) ".word 0x4C000026 | (" PS_STR(fd) "<<21) | (" PS_STR(ft) "<<16) | (" PS_STR(fs) "<<11) | (" PS_STR(fd) "<<6)\n"
#define PS_CLOBBER "$f0","$f1","$f2","$f3","$f4","$f5","$f6","$f7","$f8","$f9","$f10","$f11","$f12","$f13","$f14","$f15", \
                   "$f16","$f17","$f18","$f19","$f20","$f21","$f22","$f23","$f24","$f25","$f26","$f27", \
                   "$f28","$f29","$f30","$f31"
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

#endif
