#!/bin/sh
# Kanti build checks. Every build of the engine must give upstream's samples on every CPU.
#
#   tests/kanti/gate.sh                        this machine: the portable kernels
#   TARGET=t31 TC=... tests/kanti/gate.sh      only builds out/kanti_gate/check for the camera (static);
#                                              copy it there with sentences.txt and camera.txt, then
#                                              ./check sentences.txt | cmp - expected.txt
set -e
out=${KT_OUT:-out/kanti_gate}
target=${TARGET:-host}
mkdir -p "$out"
KANTI=1 STATIC=1 CHECK=tests/kanti/check.c starchy/build.sh "$target" "$out/check" >/dev/null
if [ "$target" != host ]; then echo "built $out/check"; exit 0; fi
"$out/check" tests/kanti/sentences.txt > "$out/sentences.got"
cmp "$out/sentences.got" tests/kanti/expected.txt
echo "KANTI GATE PASS: $(wc -l < "$out/sentences.got") upstream sentences, sample for sample"
"$out/check" tests/kanti/camera.txt > "$out/camera.got"
cmp "$out/camera.got" tests/kanti/camera.expected
echo "KANTI GATE PASS: camera sentences"
for s in 0.5 0.75 1.5 2; do echo "speed $s"; "$out/check" tests/kanti/camera.txt $s; done > "$out/speed.got"
cmp "$out/speed.got" tests/kanti/speed.expected
echo "KANTI GATE PASS: camera sentences at 0.5, 0.75, 1.5 and 2 times the speed"
${CC:-gcc} -O1 -Iengine/kanti tests/kanti/text.c engine/kanti/g2p.c -o "$out/text"
"$out/text" tests/kanti/text.tsv
echo "KANTI GATE PASS: camera readings"
