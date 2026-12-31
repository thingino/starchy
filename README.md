<p align="center"><img src="docs/starchy.webp" alt="starchy" width="280"></p>

# starchy

Text to speech for small embedded Linux devices, on the device. A small neural voice
([micro-voca](https://huggingface.co/oddadmix/micro-voca-english), 2.3M parameters, 4-bit
weights), a phonemizer that reads numbers, dates, times, money, IP addresses and unknown words,
and one small C binary that streams 16 kHz PCM to the speaker as it speaks. No network, no
C++ runtime, libc and libm only.

The engine is portable C; the SIMD and FPU tricks of a CPU sit in separate instruction-set files
picked at build time, each giving the same audio as the portable build on that CPU. The first
targets are the Ingenic camera SoCs that [thingino](https://github.com/themactep/thingino-firmware)
runs on.

```sh
starchy "Motion detected at the front door at 3:45 PM." | aplay -f S16_LE -r 16000 -c 1
```

**[Try it in your browser](https://thingino.github.io/starchy/)**: the same engine compiled to
WebAssembly (`starchy/build.sh wasm`, page in [web/](web/)), running locally on your machine.

On an Ingenic T31 camera it runs about six times faster than real time while the camera streams
video, and needs about 2.5 MB of flash and 8-11 MB of RAM while speaking:

| File | Size | On flash (squashfs, xz) |
|---|---|---|
| `starchy` (T31 build, dynamic, needs only `libc.so.0`) | 499 KB | 158 KB |
| `starchy.tvq` (micro-voca, news female, 4-bit) | 1,435 KB | 1,185 KB |
| `phonemizer.bin` (dictionary + unknown-word model) | 2,038 KB | 1,124 KB |

All C, no C++ runtime. A static build (`STATIC=1`) is 655 KB (222 KB on flash).

## Usage

```
starchy [-m model] [-p phonemizer] [-v voice] [-s speed] [-P semitones] [-R range] [-r 16000|24000] [-w seconds] [text...]
```

Text comes from the arguments, or from stdin when there are none. Output is raw PCM16 LE mono on
stdout. Defaults: `/usr/share/starchy/starchy.tvq`, `/usr/share/starchy/phonemizer.bin`, voice 0,
speed 1.0, 16 kHz. `STARCHY_TIMING=1` prints per-sentence timings to stderr. `starchy -h` prints
the options.

`-P` shifts the pitch by up to 12 semitones either way and `-R` scales how far it moves around its
mean, from 0 (monotone) to 2 (twice as lively).

### On a PC

Download the zip for your machine from the [releases page](https://github.com/thingino/starchy/releases)
(`starchy-<version>-x86_64.zip`; `-aarch64` for 64-bit ARM such as Raspberry Pi OS 64-bit,
`-armv7` for 32-bit ARM) and unzip it. The output is raw PCM with no header, so the player must be
told its format (16 kHz, signed 16-bit, mono; at `-r 24000` say 24000):

```sh
cd starchy-v0.1.2-x86_64
./starchy -m starchy.tvq -p phonemizer.bin "Hello from starchy." \
    | ffplay -nodisp -autoexit -f s16le -ar 16000 -ch_layout mono -    # FFmpeg 5.1 or later
./starchy -m starchy.tvq -p phonemizer.bin "Hello." | aplay -f S16_LE -r 16000 -c 1
./starchy -m starchy.tvq -p phonemizer.bin "Hello." | play -t raw -e signed -b 16 -c 1 -r 16000 -
```

To a WAV file: `... | ffmpeg -f s16le -ar 16000 -ch_layout mono -i - hello.wav`. Copy
`starchy.tvq` and `phonemizer.bin` to `/usr/share/starchy/` to drop `-m` and `-p`.

starchy phonemizes the whole text first, then holds playback just long enough that synthesis
never falls behind the speaker (when it would, it pads with silence rather than lose audio). It
can start in the middle of a sentence: once a sentence has audio only its vocoder is left, which
outruns the speaker even on a T21 (the Kanti build about keeps pace there, and starts once enough
is queued to cover what it will fall behind). On slow SoCs (T21, T23) a long
text can wait several seconds before it speaks; `-w SECONDS` starts it after at most that long
instead (on a T21, no earlier than it can finish the current sentence) and pauses between
sentences where synthesis falls behind (never within one). Running starchy at a higher priority
(`nice -n -19`) makes it about 20% faster on a T23 but delays video frames by up to 0.36 s while it
speaks; at `nice -n -10` it gains nothing.

## The small build: Kanti Tiny voice

`KANTI=1 starchy/build.sh <target> out/starchy` builds a second, much smaller starchy that speaks
with the [Kanti Tiny voice](https://github.com/kantiai/kanti-tts) instead. It is one binary with
the voice inside: no data files, no micro-voca engine, no dizione. It is a different, smaller voice
with a simpler reading of text, so listen to it before choosing it.

```sh
starchy "Motion detected at the front door." | aplay -f S16_LE -r 16000 -c 1
```

Same text input and raw PCM output, 16 kHz by default or `-r 24000` (the voice's own rate), and `-w`.
`-s` works as in the standard build. It has one voice and no pitch control: `-m`, `-p`, `-P`, `-R` and
other `-v` are refused with a message.
The [browser demo](https://thingino.github.io/starchy/) has both voices (`KANTI=1 starchy/build.sh wasm`).

| | starchy | Kanti Tiny build |
|---|---|---|
| On flash (squashfs, xz), binary and data | about 2.5 MB | about 260 KB |
| Peak RAM while speaking | 9-11 MB | 1.3-2.1 MB |

CPU seconds (user + system) for a 3.7 s sentence, measured on thingino cameras; both builds run
on the same board:

| SoC | SIMD | Build | starchy | Kanti Tiny | Kanti Tiny, portable C | Peak RSS |
|---|---|---|---|---|---|---|
| T10 | MXU2 | `t31` | 1.6 (idle) | 2.4 (idle) | | 1.3 MB |
| T20 | MXU2 | `t31` | 1.6 (idle) | 3.1 (idle) | | 1.2 MB |
| T21 | paired single | `mips` | 3.6 | 2.8 | 9.0 | 1.6 MB |
| T23 | paired single | `mips` | 2.4 (idle) | 2.1 | | 1.5 MB |
| T30 | MXU2 | `t31` | 1.25 | 2.3 | | 1.3 MB |
| T31 | MXU2 | `t31` | 0.74 | 1.3 | 5.6 | 1.3 MB |
| T32 | MXU2 | `t31` | 1.0 (idle) | 2.1 (idle) | | 1.2 MB |
| T40 | MXU3 | `xburst2` | 0.74 | 0.75 | 4.8 | 2.1 MB |
| T41 | MXU3 | `xburst2` | 0.85 | 1.0 | 4.6 | 2.1 MB |
| A1 | MXU3 | `xburst2` | 0.66 (idle) | 0.66 (idle) | | 2.2 MB |

"Idle" figures were taken with nothing else on the camera; the others while it streamed video. On a
T21 neither build synthesizes much faster than real time while streaming. The Kanti Tiny build still
starts a single sentence early there, after about 1.5 s for this one: it queues only what it will
fall behind by.

ARM, the same two figures (static builds; portable C in brackets):

| CPU | Build | starchy | Kanti Tiny |
|---|---|---|---|
| Cortex-A9 (dashcam, recording) | `armv7` | 1.2 (3.0) | 1.1 (4.7) |
| Cortex-A53 (idle) | `aarch64` | 0.70 (1.2) | 0.50 (1.1) |
| Cortex-A55 (idle) | `aarch64` | 0.59 (1.0) | 0.43 (0.90) |

Other CPUs run the portable C.

Every build of the Kanti Tiny engine gives the same samples as upstream's engine built for x86-64,
on every board tested. `tests/kanti/gate.sh` checks that.

## Supported hardware

Ingenic camera SoCs, measured on thingino cameras (5.5 s test sentence):

| SoC | CPU | SIMD | Build | Status |
|---|---|---|---|---|
| T10 | XBurst1 | MXU2 | `t31` | Tested: 2.6x faster than real time while streaming, same audio as the T31. Its MXU2 converts floats and integers wrongly in one lane; starchy tests for that at start and redoes that lane |
| T20 | XBurst1 | MXU2 | `t31` | Tested: 3.7x faster than real time while streaming, same audio as the T31 |
| T21 | XBurst1 | paired-single FPU (no MXU2) | `mips` | Tested: 0.99x real time in CPU time (864 MHz), same audio as the T23, so speech starts after a few seconds |
| T23 | XBurst1 | paired-single FPU | `mips` | Tested: 0.72x real time in CPU time while streaming, so speech starts after a short wait |
| T30 | XBurst1 | MXU2 | `t31` | Tested: 3.4x faster than real time while streaming, same audio as the T31 |
| T31 | XBurst1 | MXU2 | `t31` | Tested: about 6x faster than real time while the camera streams video |
| T32 | XBurst1 | MXU2 | `t31` | Should work, untested |
| T40 | XBurst2 | MXU3 | `xburst2` | Tested: 4.2x faster than real time (video not running) |
| T41 | XBurst2 | MXU3 | `xburst2` | Tested: 3.8x faster than real time while streaming |
| A1 | XBurst2 | MXU3 | `xburst2` | Should work, untested |

The `t31` build must not run on a T21, T23 or XBurst2: its first MXU2 instruction kills the process.

ARM SoCs (Novatek, SigmaStar, Raspberry Pi and the like) use NEON, tested on a Cortex-A9, A53 and
A55. The `host` build includes it for an ARM compiler; a 32-bit ARM CPU without NEON runs the
portable C from the same binary.

Other CPUs (anything with a C compiler) run the portable build; adding SIMD for one is a new
instruction-set file and build target (see "Kernel backends" in [AGENTS.md](AGENTS.md)).

## Building

```sh
starchy/build.sh host out/starchy                                       # this machine
CC=arm-linux-gnueabihf-gcc starchy/build.sh host out/starchy            # another CPU: NEON on ARM, else portable C
TC=/path/to/mipsel-thingino-linux-uclibc_sdk-buildroot/bin starchy/build.sh t31 out/starchy    # MXU2
TC=/path/to/mipsel-thingino-linux-uclibc_sdk-buildroot/bin starchy/build.sh mips out/starchy   # T21, T23
TC=/path/to/xburst2-toolchain/bin starchy/build.sh xburst2 out/starchy                           # T40, T41, A1
```

Use thingino's XBurst1 toolchain for `t31` and the T21/T23 `mips` build, and its XBurst2 toolchain
for T40, T41 and A1: an XBurst1 binary runs on XBurst2 only with every float instruction emulated.
The `xburst2` build needs a GCC with MXU3 support (`-mmxu3`); with an XBurst2 GCC without it,
`starchy/build.sh mips` gives the plain C build (about 2x slower, same audio).

Prebuilt static binaries for x86-64, ARM and the Ingenic SoCs are on the
[releases page](https://github.com/thingino/starchy/releases), one zip per platform with the
model and phonemizer, and a much smaller one (`starchy-small-*`) with the
[Kanti Tiny voice](#the-small-build-kanti-tiny-voice).

The model and phonemizer files are in [data/](data/), exported from micro-voca (keep
`LICENSE.cmudict` and `LICENSE.homograph-data` with `phonemizer.bin`); see "Exporting the model" in
[AGENTS.md](AGENTS.md), which also documents the engine, the numerics, the instruction-set
backends and how changes are validated.

## Training better voices

The engine reads layer sizes and the voice count from the model file, so a smaller or better
model trained with [tiny-voca](https://github.com/n4ze3m/tiny-voca) drops in without a rebuild.
Smaller models (a single-voice student, quantization-aware training) are the next step for
flash-constrained devices and for real time on SoCs without SIMD: see [docs/TRAINING.md](docs/TRAINING.md).

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE) for the works starchy is built from. A
binary of the small build also needs [engine/kanti/NOTICE](engine/kanti/NOTICE) and
[engine/kanti/CMUDICT-LICENSE](engine/kanti/CMUDICT-LICENSE) shipped with it.
