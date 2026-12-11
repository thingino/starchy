#!/bin/bash
# starchy in C (starchy.c + dizione_c) against starchy in C++ (starchy.cpp + tests/reference/dizione_cpp):
# the same PCM, byte for byte, for every text of texts.txt at both rates and a few options.
# Output goes to files, not pipes: a pipe turns the real-time padding on.
#
#   starchy/tests/gate.sh             x86 builds
#   TC=/path/to/toolchain/bin starchy/tests/gate.sh    also T31 builds without MXU2, run under qemu-mipsel
#
# Environment: ST_OUT work directory, ST_MODEL the .tvq model, ST_PHON the packed phonemizer.
set -e
ST_OUT=${ST_OUT:-out/starchy_gate}
ST_MODEL=${ST_MODEL:-out/starchy.tvq}
ST_PHON=${ST_PHON:-out/phonemizer.bin}
T=starchy/tests
ENGINE="engine/tv.c engine/tv_dsp.c engine/kernels/generic.c engine/kernels/isa_none.c engine/kernels/float_none.c starchy/sentences.c"
INC="-Iengine -Istarchy"
mkdir -p "$ST_OUT"

# build NAME CC CXX [flags...]: the two commands as $ST_OUT/NAME_c and $ST_OUT/NAME_cpp
build() {
    name=$1 cc=$2 cxx=$3; shift 3
    o="$ST_OUT/obj_$name"; mkdir -p "$o"
    for f in $ENGINE; do $cc -O2 -std=gnu11 "$@" $INC -c "$f" -o "$o/$(basename "$f" .c).o" & done
    for f in tests/reference/dizione_cpp/*.cpp tests/reference/starchy.cpp; do $cxx -O2 -std=c++17 "$@" $INC -Itests/reference/dizione_cpp -c "$f" -o "$o/$(basename "$f" .cpp).oo" & done
    wait
    $cxx -O2 "$@" "$o"/*.o "$o"/*.oo -o "$ST_OUT/${name}_cpp" -lm -lpthread
    $cc -O2 -std=gnu11 -ffp-contract=off "$@" $INC -Idizione_c starchy/starchy.c dizione_c/*.c "$o"/*.o -o "$ST_OUT/${name}_c" -lm -lpthread
}

fail=0
# check NAME [runner]: both commands on every text
check() {
    name=$1 run=$2 n=0
    while IFS= read -r text; do
        n=$((n + 1))
        for opts in "-r 16000" "-r 24000"; do
            [ $n = 2 ] && [ "$opts" = "-r 16000" ] && opts="-r 16000 -s 1.3 -v 0"
            for kind in c cpp; do
                $run "$ST_OUT/${name}_$kind" -m "$ST_MODEL" -p "$ST_PHON" $opts "$text" > "$ST_OUT/$kind.pcm" 2> "$ST_OUT/$kind.err" || true
            done
            size=$(wc -c < "$ST_OUT/cpp.pcm")
            if cmp -s "$ST_OUT/c.pcm" "$ST_OUT/cpp.pcm" && cmp -s "$ST_OUT/c.err" "$ST_OUT/cpp.err"; then
                echo "PASS $name text $n [$opts]: $size bytes, md5 $(md5sum < "$ST_OUT/c.pcm" | cut -c1-12), stderr $(wc -l < "$ST_OUT/c.err") lines equal"
            else
                echo "FAIL $name text $n [$opts]: c $(wc -c < "$ST_OUT/c.pcm") bytes, cpp $size bytes"
                diff "$ST_OUT/c.err" "$ST_OUT/cpp.err" | head -4
                fail=1
            fi
        done
    done < $T/texts.txt
    # the whole file on stdin: many sentences, look-ahead and the queue
    for kind in c cpp; do
        $run "$ST_OUT/${name}_$kind" -m "$ST_MODEL" -p "$ST_PHON" < $T/texts.txt > "$ST_OUT/$kind.pcm" 2> "$ST_OUT/$kind.err" || true
    done
    if cmp -s "$ST_OUT/c.pcm" "$ST_OUT/cpp.pcm" && cmp -s "$ST_OUT/c.err" "$ST_OUT/cpp.err"; then
        echo "PASS $name stdin: $(wc -c < "$ST_OUT/c.pcm") bytes, md5 $(md5sum < "$ST_OUT/c.pcm" | cut -c1-12)"
    else
        echo "FAIL $name stdin"; fail=1
    fi
}

build x86 gcc g++
check x86
if [ -n "$TC" ]; then
    build t31 $TC/mipsel-linux-gcc $TC/mipsel-linux-g++ -static
    check t31 qemu-mipsel
fi
[ $fail = 0 ] && echo "STARCHY GATE PASS" || { echo "STARCHY GATE FAIL"; exit 1; }
