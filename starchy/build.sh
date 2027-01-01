#!/bin/sh
# Builds the starchy command (C: starchy.c, dizione_c, the engine).
#
#   starchy/build.sh host OUT          x86, ARM and the like: gcc, the portable kernels only
#   TC=/path/to/toolchain/bin starchy/build.sh t31 OUT      Ingenic T31: MXU2 kernels, stripped
#   TC=/path/to/toolchain/bin starchy/build.sh mips OUT     T21/T23 (no MXU2), and T40/T41/A1 with the
#                                                          XBurst2 toolchain (an XBurst1 binary runs there with
#                                                          every float instruction emulated by the kernel)
#   starchy/build.sh wasm OUT                               browser (Emscripten): OUT.js + OUT.wasm
#   TC=/path/to/toolchain/bin starchy/build.sh xburst2 OUT  T40/T41/A1 with MXU3: needs an XBurst2 GCC with
#                                                          MXU3 support (-mmxu3, <mxu3.h>)
#
# KANTI=1 (any target) builds the small starchy instead: the Kanti Tiny voice (engine/kanti)
# with its own kernel file per target (engine/kernels/kt_*.c), no micro-voca engine, no dizione
# and no data files.
#
# Camera builds link dynamically against the system uClibc (libc.so.0 only: uClibc has libm and
# pthreads in libc); STATIC=1 links statically.
#
# Size flags as raptor's Makefile uses them: LTO, no unwind tables or ident strings, merged
# constants, 4 KB page alignment (the MIPS default pads segments to 64 KB). OPT (default -Os)
# is the optimization of the phonemizer and the command; the engine is always -O2 (-Os costs it
# a third of its speed). Same audio with and without these on a T31 and a T23. The phonemizer and
# starchy.c are built with -ffp-contract=off: their float arithmetic (unknown-word model,
# resampler) must round as the C++ port's did, which the gates check (dizione_c/tests/gate.sh,
# starchy/tests/gate.sh).
set -e
target=$1 out=$2
[ -n "$out" ] || { echo "usage: starchy/build.sh host|t31|mips|xburst2|wasm OUT"; exit 2; }
OPT=${OPT:--Os}
size="-flto -fno-asynchronous-unwind-tables -fmerge-all-constants -fno-ident"
case $target in
host) cc=${CC:-gcc}; engine_flags="-DTV_NO_DEBUG"; link=""; isa=isa_none; fl=float_none ;;
t31) cc=$TC/mipsel-linux-gcc; engine_flags="-DTV_NO_DEBUG -mmxu2 -DTV_MXU2 -DKERN_ISA_ALL"; link=""; isa=mips_mxu2; fl=mips_mxu2_float ;;
mips) cc=$TC/mipsel-linux-gcc; engine_flags="-DTV_NO_DEBUG -funroll-loops"; link=""; isa=mips_ps; fl=mips_ps_float ;;   # -10% on a T23, same output (-fno-math-errno is not: sqrt.s != uClibc sqrtf)
# MXU3 matmul; GCC's MXU3 auto-vectorization of the float loops changes their rounding (fused
# multiply-adds), so it is off: the same output as the mips build on the same CPU.
xburst2) cc=$TC/mipsel-linux-gcc; engine_flags="-DTV_NO_DEBUG -funroll-loops -mmxu3 -DTV_MXU3 -fno-tree-vectorize -fno-tree-slp-vectorize"; link=""; isa=mips_mxu3; fl=float_none ;;
# Browser: emcc (Emscripten); OUT.js + OUT.wasm, an ES module factory for a web worker (web/).
# The portable kernels: wasm has no fused multiply-add, so the audio is the x86-64 build's.
wasm) cc=emcc; engine_flags="-DTV_NO_DEBUG"; isa=isa_none; fl=float_none
      link="-sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=worker,node -sALLOW_MEMORY_GROWTH -sEXPORTED_RUNTIME_METHODS=HEAPU8,stringToNewUTF8 -sEXPORTED_FUNCTIONS=_malloc,_free" ;;
*) echo "unknown target $target"; exit 2 ;;
esac
# Kanti: its kernel file per target, and GCC's MIPS madd.s turned off (it is formed even with
# -ffp-contract=off and is fused on some kernels, not on others).
kt_isa=none; kt_flags=""
case $target in
t31) kt_isa=mxu2; kt_flags="-mmxu2 -fno-tree-vectorize -fno-tree-slp-vectorize -mno-madd4" ;;
mips) kt_isa=ps; kt_flags="-mno-madd4" ;;
xburst2) kt_isa=mxu3; kt_flags="-mmxu3 -fno-tree-vectorize -fno-tree-slp-vectorize -mno-madd4" ;;
esac
# ARM: NEON files beside the portable code, picked at run time (armv7 without NEON runs the
# portable code). Only those files are built with NEON.
arm=""; neon=""
if [ $target = host ]; then
    case $($cc -dumpmachine) in
    aarch64*) arm=1 ;;
    arm*)
        # A compiler that already targets NEON gets no flag; one that fuses multiply-adds keeps
        # doing so in the NEON files, and takes the portable float loops (float_arm.c).
        macros=$($cc -dM -E -x c /dev/null)
        fma=""; case $macros in *__ARM_FEATURE_FMA*) fma=1 ;; esac
        case $macros in
        *__ARM_NEON*) arm=1 ;;
        *) flag=-mfpu=neon${fma:+-vfpv4}
           if echo '#include <arm_neon.h>' | $cc $flag -x c -c -o /dev/null - 2>/dev/null; then arm=1; neon=$flag; fi ;;
        esac
        if [ -n "$arm" ] && [ -z "$fma" ]; then fl=float_arm; fi ;;
    esac
fi
[ -n "$arm" ] && kt_isa=arm isa=isa_arm
[ -n "$STATIC" ] && link="-static"
# Smaller files, but the kernel cannot load them where its pages are larger (ARM, POWER).
case $($cc -dumpmachine 2>/dev/null) in
mips*|x86_64*|i?86*) pages="-Wl,-z,max-page-size=0x1000" ;;
*) pages="" ;;
esac
obj=$out.obj; mkdir -p "$obj"
if [ -n "$KANTI" ]; then
    common="-std=gnu11 -ffp-contract=off $size -ffunction-sections -fdata-sections -Iengine -Iengine/kanti -Iengine/kernels -Istarchy"
    for f in engine/kanti/kt.c engine/kernels/kt_$kt_isa.c; do
        $cc -O2 $common $kt_flags -c $f -o "$obj/$(basename $f .c).o"
    done
    [ -n "$arm" ] && $cc -O2 $common $neon -fno-lto -c engine/kernels/kt_neon.c -o "$obj/kt_neon.o"
    if [ $target = mips ]; then
        # Paired single: built like mips_ps_float.c below, see there.
        odd="-ffixed-\$f1 -ffixed-\$f3 -ffixed-\$f5 -ffixed-\$f7 -ffixed-\$f9 -ffixed-\$f11 -ffixed-\$f13 -ffixed-\$f15"
        odd="$odd -ffixed-\$f17 -ffixed-\$f19 -ffixed-\$f21 -ffixed-\$f23 -ffixed-\$f25 -ffixed-\$f27 -ffixed-\$f29 -ffixed-\$f31"
        $cc -O2 -std=gnu11 -ffp-contract=off -mno-madd4 -mfp64 -mpaired-single -mno-odd-spreg $odd -ffunction-sections -fdata-sections -Iengine/kernels -c engine/kernels/kt_ps_float.c -o "$obj/kt_ps_float.o"
        $TC/mipsel-linux-objcopy -R .MIPS.abiflags -R .gnu.attributes "$obj/kt_ps_float.o"
    fi
    for f in engine/kanti/g2p.c starchy/sentences.c; do
        $cc $OPT $common $kt_flags -c $f -o "$obj/$(basename $f .c).o"
    done
    # CHECK=file.c: link that in place of the command (tests/kanti/gate.sh).
    main=${CHECK:-starchy/starchy.c}
    $cc $OPT $common $kt_flags -Wall -Wextra -DSTARCHY_KANTI -c $main -o "$obj/main.o"
    if [ $target = wasm ]; then
        $cc $link -O2 -flto "$obj"/*.o -o "$out.js"
        rm -r "$obj"
        ls -l "$out.js" "$out.wasm"
        exit 0
    fi
    $cc $link $size $kt_flags -Wl,--gc-sections -Wl,--as-needed $pages "$obj"/*.o -o "$out" -lm -lpthread
    [ $target = host ] || $TC/mipsel-linux-strip "$out"
    rm -r "$obj"
    ls -l "$out"
    exit 0
fi
# The engine: the portable code plus the target's instruction-set files: $isa for the int8 kernels
# (engine/kernels/kern.h), $fl for the float loops (kern_float.h). mips_ps_float.c is built below.
engine="engine/tv.c engine/tv_dsp.c engine/kernels/generic.c engine/kernels/$isa.c starchy/sentences.c"
[ $fl = mips_ps_float ] || engine="$engine engine/kernels/$fl.c"
for f in $engine; do
    $cc -O2 -std=gnu11 $engine_flags $size -ffunction-sections -fdata-sections -Iengine -Istarchy -c $f -o "$obj/$(basename $f .c).o"
done
if [ -n "$arm" ]; then
    files=isa_neon; [ $fl = float_arm ] && files="$files float_neon"
    for f in $files; do
        $cc -O2 -std=gnu11 -ffp-contract=off $neon $engine_flags -ffunction-sections -fdata-sections -Iengine -Iengine/kernels -c engine/kernels/$f.c -o "$obj/$f.o"
    done
fi
if [ $target = mips ]; then
    # Paired-single float loops: GCC only emits paired single for a 64-bit FPU, so this file is
    # built as fp64 with the odd registers left alone, which is the register use of FR=0 paired
    # single (engine/kernels/mips_ps_float.c). Without LTO (the flags must stay with this file) and without
    # its fp64 ABI marks: the program stays an ordinary FR=0 o32 binary.
    # No -funroll-loops: 1.8 KB more and no faster here.
    odd="-ffixed-\$f1 -ffixed-\$f3 -ffixed-\$f5 -ffixed-\$f7 -ffixed-\$f9 -ffixed-\$f11 -ffixed-\$f13 -ffixed-\$f15"
    odd="$odd -ffixed-\$f17 -ffixed-\$f19 -ffixed-\$f21 -ffixed-\$f23 -ffixed-\$f25 -ffixed-\$f27 -ffixed-\$f29 -ffixed-\$f31"
    $cc -O2 -std=gnu11 -mfp64 -mpaired-single -mno-odd-spreg $odd -ffunction-sections -fdata-sections -Iengine -c engine/kernels/mips_ps_float.c -o "$obj/mips_ps_float.o"
    $TC/mipsel-linux-objcopy -R .MIPS.abiflags -R .gnu.attributes "$obj/mips_ps_float.o"
fi
for f in dizione_c/*.c starchy/starchy.c; do
    $cc $OPT -std=gnu11 -ffp-contract=off $size -ffunction-sections -fdata-sections -Wall -Wextra -Iengine -Istarchy -Idizione_c -c $f -o "$obj/$(basename $f .c).o"
done
if [ $target = wasm ]; then
    $cc $link -O2 -flto "$obj"/*.o -o "$out.js"
    rm -r "$obj"
    ls -l "$out.js" "$out.wasm"
    exit 0
fi
$cc $link $size -Wl,--gc-sections -Wl,--as-needed $pages "$obj"/*.o -o "$out" -lm -lpthread
[ $target = host ] || $TC/mipsel-linux-strip "$out"
rm -r "$obj"
ls -l "$out"
