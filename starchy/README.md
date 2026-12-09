# starchy

Speaks text on an Ingenic camera: phonemizer, tiny-voca engine and a streaming writer in one
static binary, PCM16 mono on stdout.

    starchy [-m model] [-p phonemizer] [-v voice] [-s speed] [-r 16000|24000] [text...]

`starchy.c` is the command, in C with `dizione_c` as its phonemizer. `tests/reference/starchy.cpp` is the
earlier C++ version (with `tests/reference/dizione_cpp`), kept only as the reference the C one is
tested against: both give the same PCM, byte for byte. It is not part of the camera build.

## Build

```sh
starchy/build.sh host out/starchy                       # gcc on the build machine
TC=/path/to/mipsel-thingino-linux-uclibc_sdk-buildroot/bin starchy/build.sh t31 out/starchy_t31
```

The T31 build is static and stripped, with the MXU2 kernels (`-mmxu2 -DTV_MXU2` on the engine
files). The phonemizer and `starchy.c` are compiled with `-ffp-contract=off`, see
`dizione_c/README.md`. `OPT=-Os` builds those two smaller (the engine stays `-O2`).

Data: `python3 tools/pack_phonemizer.py DATA_DIR phonemizer.bin --compact` (the C command reads
only the compact file) and the model `starchy.tvq`.

Sizes for the T31 (mipsel, uClibc, GCC 16.2, 2026-12-09), `xz -9e` in 256 KB blocks:

| Build | Stripped | xz |
|---|---|---|
| C++ (`tests/reference/starchy.cpp`, `tests/reference/dizione_cpp`) | 1,518,984 | 441,212 |
| C (`starchy/build.sh t31`) | 725,640 | 225,284 |
| C, `OPT=-Os` | 660,364 | 210,876 |

## Tests

```sh
ST_MODEL=out/starchy.tvq ST_PHON=out/phonemizer.bin starchy/tests/gate.sh          # x86
TC=/path/to/toolchain/bin ST_MODEL=... ST_PHON=... starchy/tests/gate.sh           # and T31 under qemu-mipsel
```

builds both commands and compares their output for the texts of `tests/texts.txt` at both
rates, and for all of them on stdin. Output goes to files: on a pipe the writer pads with
silence in real time. qemu has no MXU2, so the T31 pair is built without it there; the MXU2
build is checked on a camera (same texts, `md5sum` of the two outputs).
