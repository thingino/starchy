#!/bin/sh
# Builds the starchy command (C: starchy.c, dizione_c, the engine).
#
#   starchy/build.sh host OUT          x86 and the like: gcc, engine/tv_kernels_t31.c in plain C
#   TC=/path/to/toolchain/bin starchy/build.sh t31 OUT      Ingenic T31: MXU2 kernels, stripped
#   TC=/path/to/toolchain/bin starchy/build.sh mips OUT     any Ingenic (T21/T23 have no MXU2): plain C
#
# Camera builds link dynamically against the system uClibc (libc.so.0 only: uClibc has libm and
# pthreads in libc); STATIC=1 links statically.
#
# OPT (default -O2) is the optimization of the phonemizer and the command; the engine is
# always -O2. The phonemizer and starchy.c are built with -ffp-contract=off: their float
# arithmetic (unknown-word model, resampler) must round as the C++ port's did, which the
# gates check (dizione_c/tests/gate.sh, starchy/tests/gate.sh).
set -e
target=$1 out=$2
[ -n "$out" ] || { echo "usage: starchy/build.sh host|t31 OUT"; exit 2; }
OPT=${OPT:--O2}
case $target in
host) cc=${CC:-gcc}; engine_flags=""; link="" ;;
t31) cc=$TC/mipsel-linux-gcc; engine_flags="-mmxu2 -DTV_MXU2"; link="" ;;
mips) cc=$TC/mipsel-linux-gcc; engine_flags="-funroll-loops"; link="" ;;   # -10% on a T23, same output (-fno-math-errno is not: sqrt.s != uClibc sqrtf)
*) echo "unknown target $target"; exit 2 ;;
esac
[ -n "$STATIC" ] && link="-static"
obj=$out.obj; mkdir -p "$obj"
for f in engine/tv.c engine/tv_dsp.c engine/tv_kernels_t31.c starchy/sentences.c; do
    $cc -O2 -std=gnu11 $engine_flags -ffunction-sections -fdata-sections -Iengine -Istarchy -c $f -o "$obj/$(basename $f .c).o"
done
for f in dizione_c/*.c starchy/starchy.c; do
    $cc $OPT -std=gnu11 -ffp-contract=off -ffunction-sections -fdata-sections -Wall -Wextra -Iengine -Istarchy -Idizione_c -c $f -o "$obj/$(basename $f .c).o"
done
$cc $link -Wl,--gc-sections "$obj"/*.o -o "$out" -lm -lpthread
[ $target = host ] || $TC/mipsel-linux-strip "$out"
rm -r "$obj"
ls -l "$out"
