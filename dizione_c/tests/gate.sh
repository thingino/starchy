#!/bin/bash
# Equivalence gate: the C phonemizer (dizione_c) against the C++ port (tests/reference/dizione_cpp).
# Both probes read one input per line and print one result per line; any differing line fails.
#
#   dizione_c/tests/gate.sh [stage...]      stages: text re rewrite tokens word ids fuzz (default: all)
#
# Run from the repo root. Environment:
#   DZ_DATA   dizione data directory (lexicon.tsv, align.json, g2p.json, g2p.npz, homographs.json);
#             default $TINY_VOCA_WEIGHTS/phonemizer
#   DZ_OUT    work directory (corpus, builds, outputs); reference outputs are kept there and reused
#   PYTHON    a Python with numpy (for tools/pack_phonemizer.py)
#   CC, CXX, DZ_LDFLAGS, DZ_RUN   another target: e.g. CC=$TC/mipsel-linux-gcc CXX=$TC/mipsel-linux-g++
#             DZ_LDFLAGS=-static DZ_RUN=qemu-mipsel (with its own DZ_OUT)
#   DZ_CORPUS, DZ_PHON   a corpus directory and a packed phonemizer made before (default: made in DZ_OUT)
#   DZ_REF_ONLY=1  only build the reference and write its outputs
set -e
DZ_DATA=${DZ_DATA:-${TINY_VOCA_WEIGHTS:-../models/tiny-voca}/phonemizer}
DZ_OUT=${DZ_OUT:-out/gate}
PYTHON=${PYTHON:-python3}
CC=${CC:-gcc}
CXX=${CXX:-g++}
DZ_CORPUS=${DZ_CORPUS:-$DZ_OUT/corpus}
DZ_PHON=${DZ_PHON:-$DZ_OUT/phonemizer.bin}
T=dizione_c/tests
mkdir -p "$DZ_OUT/ref" "$DZ_OUT/c" "$DZ_OUT/obj"

[ -f "$DZ_PHON" ] || $PYTHON tools/pack_phonemizer.py "$DZ_DATA" "$DZ_PHON" --compact
[ -f "$DZ_CORPUS/sentences.txt" ] || $PYTHON $T/gen_corpus.py "$DZ_DATA" tests/reference/dizione_cpp "$DZ_CORPUS"

# the reference probe (C++), built once
if [ ! -x "$DZ_OUT/ref_probe" ] || [ $T/ref_probe.cpp -nt "$DZ_OUT/ref_probe" ]; then
    for f in tests/reference/dizione_cpp/*.cpp $T/ref_probe.cpp; do
        $CXX -O2 -std=c++17 -Itests/reference/dizione_cpp -Iengine -c "$f" -o "$DZ_OUT/obj/$(basename "$f" .cpp).o" &
    done
    $CC -O2 -std=gnu11 -Iengine -c engine/tv.c -o "$DZ_OUT/obj/tv.o" &
    $CC -O2 -std=gnu11 -Iengine -c engine/tv_dsp.c -o "$DZ_OUT/obj/tv_dsp.o" &
    $CC -O2 -std=gnu11 -Iengine -c engine/tv_kernels_ref.c -o "$DZ_OUT/obj/tv_kernels_ref.o" &
    $CC -O2 -std=gnu11 -Iengine -c engine/kernels/float_none.c -o "$DZ_OUT/obj/float_none.o" &
    wait
    $CXX -O2 $DZ_LDFLAGS "$DZ_OUT"/obj/*.o -o "$DZ_OUT/ref_probe" -lm -lpthread
    rm -f "$DZ_OUT"/ref/*
fi
# the C probe
[ -n "$DZ_REF_ONLY" ] || $CC -O2 -std=gnu11 -ffp-contract=off -Wall -Wextra $DZ_CFLAGS $DZ_LDFLAGS -Idizione_c dizione_c/*.c $T/c_probe.c -o "$DZ_OUT/c_probe" -lm

fail=0
# run MODE FILE: both probes on one input file, compare
run() {
    mode=$1 file=$2 name=$1.$(basename "$2" .txt)
    if [ ! -f "$DZ_OUT/ref/$name.out" ]; then
        DZ_PATTERNS="$DZ_OUT/ref/$name.patterns" $DZ_RUN "$DZ_OUT/ref_probe" "$mode" "$DZ_PHON" < "$file" > "$DZ_OUT/ref/$name.tmp"
        mv "$DZ_OUT/ref/$name.tmp" "$DZ_OUT/ref/$name.out"
    fi
    [ -z "$DZ_REF_ONLY" ] || { echo "ref $name: $(wc -l < "$DZ_OUT/ref/$name.out") lines"; return 0; }
    DZ_PATTERNS="$DZ_OUT/c/$name.patterns" $DZ_RUN "$DZ_OUT/c_probe" "$mode" "$DZ_PHON" < "$file" > "$DZ_OUT/c/$name.out" || true
    lines=$(wc -l < "$file")
    if cmp -s "$DZ_OUT/ref/$name.out" "$DZ_OUT/c/$name.out"; then
        errs=$(grep -c '^ERR' "$DZ_OUT/ref/$name.out" || true)
        echo "PASS $name: $lines inputs, 0 differences ($errs error results, equal)"
    else
        n=$(paste -d '\002' "$DZ_OUT/ref/$name.out" "$DZ_OUT/c/$name.out" | awk -F '\002' '$1 != $2' | wc -l)
        echo "FAIL $name: $lines inputs, $n differences (ref lines $(wc -l < "$DZ_OUT/ref/$name.out"), c lines $(wc -l < "$DZ_OUT/c/$name.out"))"
        paste -d '\002' "$file" "$DZ_OUT/ref/$name.out" "$DZ_OUT/c/$name.out" | awk -F '\002' '$2 != $3 { print "  in:  " $1; print "  ref: " $2; print "  c:   " $3; if (++k == 4) exit }' | cut -c1-600
        fail=1
    fi
    # every pattern the C++ port compiled, the C port compiled too, with the same flags
    if [ -f "$DZ_OUT/ref/$name.patterns" ] && [ -f "$DZ_OUT/c/$name.patterns" ]; then
        sort -u "$DZ_OUT/ref/$name.patterns" > "$DZ_OUT/ref/$name.psort"
        sort -u "$DZ_OUT/c/$name.patterns" > "$DZ_OUT/c/$name.psort"
        if ! cmp -s "$DZ_OUT/ref/$name.psort" "$DZ_OUT/c/$name.psort"; then
            echo "FAIL $name: patterns differ"
            diff "$DZ_OUT/ref/$name.psort" "$DZ_OUT/c/$name.psort" | head -8 | cut -c1-400
            fail=1
        fi
    fi
}

C=$DZ_CORPUS
[ $# -gt 0 ] || set -- text re rewrite tokens word ids fuzz
for stage in "$@"; do
    case $stage in
    text) run text $C/text_probe.txt ;;
    re)
        # every pattern the reference compiled on the sentences, against a sample of the texts
        [ -f "$DZ_OUT/ref/ids.sentences.patterns" ] || run ids $C/sentences.txt > /dev/null
        [ -f "$C/re_cases.txt" ] || $PYTHON $T/gen_re_cases.py "$DZ_OUT/ref/ids.sentences.patterns" $C/sentences.txt > $C/re_cases.txt
        run re $C/re_cases.txt ;;
    rewrite) run rewrite $C/sentences.txt; run rewrite $C/errors.txt ;;
    tokens) run tokens $C/sentences.txt; run tokens $C/errors.txt ;;
    word) run word $C/words.txt; run word $C/words_suffix.txt; run word $C/random.txt ;;
    ids) for f in sentences errors random words words_cap words_suffix; do run ids $C/$f.txt; done ;;
    fuzz)
        # the sentences damaged at random (gen_fuzz.py): 200,000 more inputs
        [ -f "$C/fuzz.txt" ] || $PYTHON $T/gen_fuzz.py $C/sentences.txt ${DZ_FUZZ:-200000} > $C/fuzz.txt
        run ids $C/fuzz.txt ;;
    *) echo "unknown stage $stage"; exit 2 ;;
    esac
done
[ $fail = 0 ] && echo "GATE PASS" || { echo "GATE FAIL"; exit 1; }
