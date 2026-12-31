#!/bin/sh
# Builds tests/arm/kernels.c for this compiler and runs it: CC=arm-linux-gnueabihf-gcc
# RUN=qemu-arm tests/arm/run.sh (RUN empty on an ARM machine with a native CC).
set -e
CC=${CC:-gcc} out=${OUT:-out/arm_kernels}
mkdir -p "$out"
flags="-O2 -std=gnu11 -ffp-contract=off -Iengine -Iengine/kanti -Iengine/kernels"
neon=""; files=""
case $($CC -dumpmachine) in
arm*) neon=-mfpu=neon; files=engine/kernels/float_neon.c ;;
esac
objs=""
for f in engine/kernels/kt_neon.c $files; do
    $CC $flags $neon -c $f -o "$out/$(basename $f .c).o"
    objs="$objs $out/$(basename $f .c).o"
done
$CC $flags -static tests/arm/kernels.c $objs -o "$out/check" -lm
$RUN "$out/check"
