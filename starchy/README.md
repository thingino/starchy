# starchy

Speaks text on an Ingenic camera: phonemizer, tiny-voca engine and a streaming writer in one
static binary, PCM16 mono on stdout.

    starchy [-m model] [-p phonemizer] [-v voice] [-s speed] [-P semitones] [-R range] [-r 16000|24000] [text...]

`starchy.c` is the command, in C with `dizione_c` as its phonemizer. `tests/reference/starchy.cpp` is the
earlier C++ version (with `tests/reference/dizione_cpp`), kept only as the reference the C one is
tested against: both give the same PCM, byte for byte. It is not part of the camera build.

## Build

```sh
starchy/build.sh host out/starchy                       # gcc on the build machine
TC=/path/to/mipsel-thingino-linux-uclibc_sdk-buildroot/bin starchy/build.sh t31 out/starchy_t31
TC=/path/to/mipsel-thingino-linux-uclibc_sdk-buildroot/bin starchy/build.sh mips out/starchy_mips
```

Camera builds are stripped and link dynamically against the system uClibc: the only library they
need is `libc.so.0` (uClibc carries libm and pthreads in libc). `STATIC=1` links statically. The
`t31` build has the MXU2 kernels (`-mmxu2 -DTV_MXU2` on the engine files); `mips` is plain C for
SoCs without MXU2 (T21, T23). The phonemizer and `starchy.c` are compiled with `-ffp-contract=off`, see
`dizione_c/README.md`. `OPT=-Os` builds those two smaller (the engine stays `-O2`).

Data: `python3 tools/pack_phonemizer.py DATA_DIR phonemizer.bin --compact` (the C command reads
only the compact file) and the model `starchy.tvq`.

Sizes (mipsel, uClibc, GCC 16.2, 2026-12-10), bytes, stripped; on flash = xz in 256 KB blocks
as squashfs stores it:

| Build | Linking | Stripped | On flash |
|---|---|---|---|
| `t31` (MXU2) | dynamic (default) | 498,872 | 158,320 |
| `t31` (MXU2) | static | 655,092 | 222,344 |
| `mips` (plain C + paired single) | dynamic (default) | 515,364 | 172,968 |
| `mips` (plain C + paired single) | static | 671,580 | 235,796 |
| earlier C++ version | static | 1,518,984 | ~441,000 |

`build.sh` uses raptor's size flags: LTO, no unwind tables or ident strings, merged constants,
4 KB page alignment, and `-Os` for the phonemizer and the command (`OPT`); the engine stays
`-O2`. Against plain `-O2` and default linking this takes the `t31` build from 592,984 to 511,168
bytes (183,520 to 161,372 on flash) with the same audio and speed on a T31 and a T23, and the
phonemizer gate passing with these flags. Most of what is left is the phonemizer, about 400 KB
(its Unicode tables 171 KB); the engine is about 88 KB and the command 16 KB.

## Tests

```sh
ST_MODEL=out/starchy.tvq ST_PHON=out/phonemizer.bin starchy/tests/gate.sh          # x86
TC=/path/to/toolchain/bin ST_MODEL=... ST_PHON=... starchy/tests/gate.sh           # and T31 under qemu-mipsel
```

builds both commands and compares their output for the texts of `tests/texts.txt` at both
rates, and for all of them on stdin. Output goes to files: on a pipe the writer pads with
silence in real time. qemu has no MXU2, so the T31 pair is built without it there; the MXU2
build is checked on a camera (same texts, `md5sum` of the two outputs).
