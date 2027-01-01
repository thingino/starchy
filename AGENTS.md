# AGENTS.md

Technical notes for working on starchy. The user-facing guide is [README.md](README.md).

## What this is

A small neural text-to-speech for embedded Linux devices (a few MB of flash, uClibc is fine):
the dizione phonemizer, a tiny-voca/micro-voca engine with int8 weights and activations, and the
`starchy` command that streams PCM to the device's speaker. All C (C11 with GNU extensions, libc
and libm only). The engine is portable; per-CPU SIMD lives in `engine/kernels/`. First targets:
the Ingenic camera SoCs thingino runs on (XBurst1 with MXU2 or paired single, XBurst2 with MXU3);
ARM uses NEON; anything else runs the portable build.

The engine started as [ngxson/tiny-voca-esp32s3](https://github.com/ngxson/tiny-voca-esp32s3)
(ESP32-S3; its PIE kernels, firmware and board code are not carried here). The phonemizer is a C
port of the C++ port of [dizione](https://github.com/n4ze3m/dizione) from
[audio.cpp](https://github.com/0xShug0/audio.cpp). The default model is
[oddadmix/micro-voca-english](https://huggingface.co/oddadmix/micro-voca-english), news female voice,
4-bit block weights. See [NOTICE](NOTICE).

The export tools read `TINY_VOCA_DIR` (a checkout of [n4ze3m/tiny-voca](https://github.com/n4ze3m/tiny-voca),
the model code) and write to `out/`.

## Layout

| Path | What |
|---|---|
| `engine/` | The engine in portable C: `tv.c` model, `tv_dsp.c` vocoder, `tv_kernels.h` backend interface |
| `engine/kernels/` | The instruction-set code: `generic.c` (portable int8 kernels) plus, per build target, one kernel file behind `kern.h` (`isa_none.c`, `mips_ps.c`, `mips_mxu2.c`, `mips_mxu3.c`) and one float-loop file behind `kern_float.h` (`float_none.c`, `mips_ps_float.c`, `mips_mxu2_float.c`) |
| `engine/kanti/` | The small build's engine and voice (`KANTI=1`, below) |
| `engine/tv_kernels_ref.c` | Portable reference backend; emulates the ESP32-S3 accumulator (20-bit saturating lanes) |
| `engine/host/` | `tvhost`: runs the engine on a test vector and compares every tensor with the golden dump |
| `dizione_c/` | The phonemizer in C (text normalization, dictionary, morphology, homographs, unknown-word GRU) |
| `starchy/` | The command (`starchy.c`), sentence splitting (`sentences.c`), `build.sh`, PCM gate |
| `tools/tvq.py` | **Golden model**: the exact int8 numerics the engine implements. This is the spec. |
| `tools/export.py` | Calibrates static scales, writes the model (`--bits 4`, `--voices`) and test vectors |
| `tools/quant_eval.py` | Renders quantization variants and measures them against fp32 |
| `tools/pack_phonemizer.py` | Packs dizione's data into `phonemizer.bin` (`--compact`: what starchy reads) |
| `tools/compare_dump.py` | Audio-level distance between two dumps (prosody + audio) |
| `tests/reference/` | The C++ dizione port and the C++ starchy: references for the equivalence gates only |

## Numerics (the spec, `tools/tvq.py`)

- Weights int8, symmetric, one scale per output channel. Convolutions run as matmuls over
  `[x[t-1], x[t], x[t+1]]` windows.
- Activations entering a matmul: int8, symmetric, **one static scale per tensor**, calibrated as
  `max|x|` over the calibration sentences (rounded to float32 so C and Python round alike).
- Attention: Q and K (after rotary) and V int8. Weights are `round(127 * exp(score - rowmax))`, so the
  largest weight of every row is exactly 127, normalized by their own integer sum afterwards. Plain
  softmax probabilities on a 1/127 grid cost 31 cents of pitch error; row-max scaling fixed it.
  On the device the weight is a table lookup on the integer gap `maxdot - dot`.
- GELU between `expand` and `project` maps int8 to int8 (256-entry table). Its output is
  **asymmetric**: code `q` stands for `(q + 128) * s + GELU_MIN`, using all 256 codes on
  `[-0.17, max]`; the constant part is folded into `project`'s bias.
- `project` (K = 640) would overflow the 20-bit accumulator with those offset codes (690k vs 524k).
  It runs in 2 K-chunks, each starting from a **centring preload** (minus half the expected drift),
  for a worst case of about 200k. Every other layer peaks around 211k.
- Float: residual stream, LayerNorm, depthwise conv, the tiny 3-channel linears, durations, vocoder.
- Measured against fp32 on the test sentences: mel L1 1.20 dB, F0 11 cents, 97% of durations equal.
  For scale: fp32 with another noise seed differs by 1.41 dB.

## Model file (`starchy.tvq` / `out/tvoca.bin`, TVQ1 container)

Header `"TVQ1"`, version 1, count; 96-byte entries `{name[64], dtype, ndim, shape[4], offset, nbytes}`;
data 16-byte aligned. dtype 0 f32, 1 i8, 2 i32, 3 i4 (two values in [-7, 7] per byte, low nibble
first; `export.py --bits 4` uses it for the transformer-block linears, unpacked at load). Per int8 linear `<base>`: `.wq` i8 `[Npad/16][K][16]`
(16 output channels interleaved, the QACC kernel layout), `.ws` f32 per-channel scale, `.b` f32 bias,
`.pre` i32 `[chunks][N]` (project only). Activation scales are `<point>.max` f32 scalars. The same
container format is used for the test vectors, the phonemizer data and dumps. Layer sizes
(channels, head width, feed-forward, duration predictor) and the voice count come from tensor
shapes, so one binary runs tiny-voca and micro-voca (`tv_model.dims`, `n_voices`).

## Engine

`tv_synthesize`: embeddings, encoder stack (4 blocks over tokens), duration predictor, repeat by
duration, prosody stack (2 blocks), prosody head and voicing rules, acoustic stack (5 blocks),
vocoder heads (int8), source-filter vocoder (float).

- **Tiled stacks.** Each block runs over row tiles of `TV_TILE` = 64 positions in three passes:
  (1) LayerNorm1, QKV, rotary, int8 Q / K per head / V transposed per key chunk;
  (2) attention for the tile, output projection added into the residual;
  (3) LayerNorm2 with a 3-row carry (pre-update values for the depthwise conv), expand, GELU, project
  added into the residual. Only the residual and the int8 Q/K/V span the whole utterance.
- **Attention** is two passes over key chunks of 128 with no score matrix: pass 1 finds each query's
  max dot product, pass 2 recomputes the dots, maps them to weights and accumulates weights times
  values. Integer sums, so it equals the one-pass result exactly. A backend may install a faster
  attention (`tv_attn_fast`, the T31 one) with the same integer results.
- **Streaming vocoder.** Harmonic (FFT 512, hop 128) and noise (FFT 256, hop 64) branches are
  streaming STFT filters: frame responses computed when needed, samples final after their last frame,
  arithmetic order equal to `torch.stft`/`istft`. Each model frame's cepstrum spectrum is computed
  once and reused by its sub-frames (the per-sub-frame gain only shifts its real part). The branches
  advance in blocks of 8192 samples (`tv_parallel2` runs them on two cores where there are two).
  Output goes to `tv_options.on_audio`.
- **Pitch** (`tv_options.pitch_shift`, `pitch_range_add`) follows tiny-voca's `synthesize()`: the range
  scales log F0 around the utterance's voiced mean before the acoustic stack sees it, the shift moves
  only the vocoder's F0 (still clamped to 50-600 Hz). Both 0, as in a zeroed struct, leave the output
  bit-identical.
- **Epilogues** are fused into the matmul (`tv_linear_run`): store float, add into the residual, or
  quantize to int8 through a table (expand writes final GELU codes). LayerNorm1 and the depthwise
  conv write int8 directly. When a debug hook is set, expand runs unfused so the pre-activation codes
  can be checked; both paths must give bit-identical audio (`tvhost --twice`).
- **Memory:** about 2.7 KB per frame at the peak plus ~0.7 MB of fixed buffers. `tv_options.max_frames`
  makes `tv_synthesize` return `TV_TOO_LONG` before allocating; `starchy` uses 3000 frames (30 s)
  and falls back to splitting at commas.

## Kernel backends (`engine/kernels/`)

`generic.c` has the portable matmul and attention (plain C, the float-summed exact kernels below)
and the entry points of `tv_kernels.h`. Each build target links one instruction-set file beside
it (`starchy/build.sh`): `isa_none.c` (host), `isa_arm.c` (ARM), `mips_ps.c` (T21/T23), `mips_mxu2.c`
(T10/T20/T30/T31/T32), `mips_mxu3.c` (T40/T41/A1). That file implements the `kern_isa_*`
functions of `kern.h`: it can take a matmul layer at prepare time, supply the whole attention or
one head of the portable one, and the float dot kernels the portable attention uses. Whatever it
does not take runs the portable code. Plain functions, not a table of pointers, so LTO inlines
and folds them; `KERN_ISA_ALL` (the `t31` target) leaves the portable matmul and attention out
of a build whose instruction-set file runs all of it.

ARM (`starchy/build.sh host` with an ARM `CC`, no extra target): `isa_arm.c` and `float_arm.c`
check for NEON at start and call `isa_neon.c` and `float_neon.c`, the only files built with NEON;
without NEON the portable code runs. The float loops are NEON on ARMv7 only: on AArch64 the
portable build fuses multiply-adds, and which product of `a*b - c*d` it fuses is the compiler's
choice, so a copy would not be exact with every compiler (the matmul epilogue has one product and
is fused by hand). SDOT was tried on a Cortex-A55 and was 1.5-4% slower than MLAL: not used.

The float loops of `tv.c` and `tv_dsp.c` (quantize, LayerNorm, depthwise conv, rotary; the
vocoder's FFT stages, real-FFT bins, exp/sincos per bin and per sample, complex multiply, window and
overlap-add) work the same way through `kern_float.h`: each hook does a leading part of the work
and returns how much, the portable loop does the rest. One float file per target
(`float_none.c`, `float_arm.c`, `mips_ps_float.c`, `mips_mxu2_float.c`). The one ISA test left in the portable
code is `tv_dsp.c`'s `rintf`: the MXU2 build keeps libm's (its vector loops round by conversion).

New CPU: copy `isa_none.c` and `float_none.c`, take over one kernel or loop at a time, add a build
target in `starchy/build.sh`, and keep the output identical to the `_none` files on the same CPU
(the six test vectors' md5).

## Kanti Tiny build (`KANTI=1`)

`engine/kanti/` is upstream [kanti-tts](https://github.com/kantiai/kanti-tts) `engine/` at 1.0.2
(first imported at 703c74d), behind the same `starchy.c` (`STARCHY_KANTI`).
int8 matmuls with 3/4-bit packed weights (unpacked from a range-coded stream into ~238 KB at
start), float32 for the rest, 24 kHz. Kernels: `engine/kernels/kt_kern.h` with `kt_none.c`
(portable), `kt_mxu2.c`, `kt_ps.c` + `kt_ps_float.c`, `kt_mxu3.c`, and on ARM `kt_arm.c` +
`kt_neon.c` (NEON, picked at run time; the build uses `-ffp-contract=off`, so nothing is fused).
`tests/arm/run.sh` compares every NEON float kernel with the portable loop down to denormal
inputs (ARMv7 NEON flushes them; VFP does not).

The spec is upstream's x86-64 output, sample for sample: `tests/kanti/gate.sh` (50 upstream
sentences plus camera sentences; `TARGET=t31|mips|xburst2` builds the checker for a board).

- **Fused multiply-adds:** GCC forms `madd.s` even with `-ffp-contract=off`, and whether it is
  fused depends on FCSR.MAC2008. The build uses `-mno-madd4`. Vector code must not let GCC fuse
  `fmul_w` + `fadd_w` into `fmadd_w` either (see the barrier in `kt_mxu2.c`).
- **Weight memory**, 3.7 s sentence: T31 packed + SIMD unpack per tile 1.52 s / 1.3 MB peak, int8
  copy 1.52 s / 1.8 MB (kept packed). T21 nibble pairs + float table 4.0 s / 1.6 MB, int8 copy
  4.5 s / 1.9 MB, unpack per call 6.5 s / 1.35 MB, float copy 4.2 s / 3.5 MB (kept nibble pairs;
  these four predate the kernel that reads the nibbles itself).
  XBurst2 unpacks once into the `sr1macssb` layout. A failed allocation falls back to the portable
  matmul.
- **T21/T23 speed**, 3.7 s sentence: 2.8 s CPU on a T21N, 2.1 s on a T23N (camera streaming; the T21N
  runs at 0.9-1.1 s of work per second of audio, so it starts early by the deficit rule below).
  What it took (`kt_ps.c`, `kt_ps_float.c`):
  - `madd.ps` issues every 2 cycles with one integer slot beside it, and its result takes ~13: a
    loop with one chain of float operations waits. Run 4 rows or 8 lanes side by side.
  - The 16 KB L1: rows of 656 weights go in chunks of at most 336, for 16 output pairs at a time.
  - The gain and phase layers run 4 frames at a time (`heads()`): a pass of 2 rows costs as much as 4.
    2-3% on the T21 and T31. Carrying each row's absmax to the next quantize would save under 0.4%.
  - The matmul kernel reads nibble bytes and loads the float pair from a table into the register.
    A separate nibble-to-float pass cost 4.3 ns a weight however it was written.
- **Sizes** (dynamic, stripped / squashfs xz): t31 313,140 / 267,283, mips 317,280 / 270,063,
  xburst2 313,156 / 266,639 bytes. `-Os` for the engine saves 1-4 KB at most: not worth the speed.
- **Camera text:** `tests/kanti/text.tsv` pairs addresses, times and the like with their spelled-out
  forms and the gate compares the phonemes. `g2p.c` and its headers are upstream's files but for one
  line: 10:00:05 keeps the "oh" before the 5.
- **Reading time:** 6 ms a sentence on a T23N, 16 at worst (0.6 and 1.3 before 1.0.2, whose rules are
  packed text searched from its start).
- **Updating from upstream:** copy the `g2p*` files and redo that line; carry over by hand what
  changes the sound in `kt.c`; take `expected.txt` from upstream and make `camera.expected` and
  `speed.expected` with `check.c` built on upstream's engine, not ours.
- Not carried over from upstream: the microcontroller and WebAssembly kernels, the second-core mode
  and the error for text over 1,023 phonemes (starchy splits it).

## MXU2 (`engine/kernels/mips_mxu2.c`, `starchy/build.sh t31`)

Ingenic T31: one XBurst1 core at 1.4 GHz, in-order, 32 KB L1, 128 KB L2, 128-bit MXU2. The same
integers as the reference backend and, on the camera, the same float bits as the scalar build.

- **Matmul:** weights interleaved 4 rows per 16-byte step, walked in chunks that fit L1 together
  with the input rows. 4 rows x 4 outputs per kernel call in int16 lanes (`dadds_h`) when
  `128 * sum|w|` per lane fits int16 (checked at load: true for the 4-bit models), else 2 x 4 in
  int32 lanes. Sums reduced with `shufv`, epilogue in vectors.
- **Attention** (`tv_attn_fast`, head_dim 32): keys and values packed 4 positions x 4 dims per
  vector, so scores and weighted sums come out one position (or dim) per int32 lane. Pass 1 keeps
  the row max in vectors; pass 2 turns gaps into addresses of weight-table entries in vectors,
  fetches the bytes in scalar code, then does weights . values per 128-key chunk. Scores go
  through int16 lanes for queries whose bound allows it (`att_q16`).
- **Float loops** (`tv.c`, `tv_dsp.c`): LayerNorm (4 rows side by side, so each row keeps its
  summation order), depthwise conv, quantize, rotary, the vocoder's exp/sincos (`vexp4`,
  `vsincos4`), pulse train, first FFT stages and rfft/irfft loops.

Rules that each cost a wrong result or a 2x slowdown (details in `tv_kernels.h`):
- Vector registers do not survive calls and GCC assumes they do: MXU2 code in leaf functions only,
  no calls (nor a GCC-made `memcpy`) while vectors are live. `la1q`/`sa1q` work (aligned addresses only; misaligned gives SIGBUS).
- GCC's schedulers spill the accumulators of a kernel that uses ~30 vector registers:
  `TV_KERNEL_FN` turns them off; write the code in the order it should run (latencies are 4-16
  cycles, a load about 3, a lane to a CPU register about 7).
- Float: GCC forms `madd.s` from `a * b + c`. On XBurst1 `madd.s` is fused only when FCSR.MAC2008
  is set (the vendor 3.10 kernel starts processes with it set, the 7.x kernel clears it); MXU2
  `fmadd_w` is always fused. GCC 16 (thingino toolchain as of 2026-12) also fuses a vector
  `c - a * b` built from the explicit builtins into `fmsubw`, which the scalar build does not. Read the scalar build's assembly for
  what is fused at that spot and match it (`VSUBMUL` keeps a subtraction unfused). A `v4f32`
  `{0.0f, ...}` literal is miscompiled (register left unset) and a `{s, s, s, s}` from a scalar
  crashes the compiler: use `mfcpu_w(0)` / `mffpu_w(s)`.

Checks: `-DTV_KERNEL_CHECK` repeats every matmul and attention head in scalar code on the device;
`tvhost ... --bench` times the production path, `--profile` adds the breakdown; the output WAV
of a build must have the md5 of the previous build's for the same input.

## Plain C and paired single (`generic.c`, `mips_ps.c`: T21, T23)

The T21 and T23 have no MXU at all (checked on the silicon: MXU1 and MXU2 instructions raise
Reserved Instruction even with Status.CU2 set; Config1.C2 = 0), but their FPU runs **paired
single**: `madd.ps` does two float multiply-adds at the rate of one `madd.s`. Measured on a T23N: an integer multiply-add costs 4-7 cycles, `madd.s`
about 2.4-3, and the integer multiplier runs beside the FPU. So:

- **Float sums, exact.** The int8 matmul and attention sum in float: products of two int8 are
  exact and the sums stay below 2^24 (K <= 1024, head width <= 64, fewer than 1024 non-zero
  attention weights per query; otherwise an integer loop), so the results are the same integers
  and the output the same bits as every other build.
- **Both units at once for 4-bit layers** (`mm_mix`): weights stored + 8 (1..15) and two rows
  packed as 16-bit halves `(x0 + 128) | (x1 + 128) << 16`, so one 32-bit multiply gives two rows'
  products; 16 steps fit a half before they are added out; `sum(x w) = raw - 8 sum(x) - 128 sum(w)
  - 1024 K`. 4 outputs in float and 4 packed per tile: 1.8 ns per multiply-add against 2.3 float.
- **Attention:** keys and values int8 per head (as float they spill the 16 KB L1 and 64 KB L2),
  converted 32 positions at a time for all the call's queries (64 queries x 32 positions measured
  best). Each query's non-zero weights are listed once, branch-free, over its own scores
  (position << 8 | weight, in position order); the weighted sums walk that list.
- **Paired single** (`ps_dot_4x2`, `ps_wv16`): used when FIR reports PS with 32-bit registers
  (pairs are even/odd register pairs) and a start-up self-test passes (SIGILL caught);
  `TV_NO_PS=1` turns it off. The two lanes hold separate partial sums of exact integer products,
  so the results are the same integers. GCC emits `.ps` only with `-mfp64`, so the loops are
  inline assembly, `madd.ps` as a `.word`, in `.set noreorder` (their branch delay slots are
  filled). `madd.ps` takes 2 cycles and an `ldc1` right after one is nearly free while grouped
  loads cost 2 cycles each, so every load fetches the next step's operands right after a
  `madd.ps`. Matmul (4 rows x 2 outputs over k pairs, weights converted to float rows) and
  attention scores (4 queries x 2 keys over dimension pairs) share `ps_dot_4x2` (1.5 ns per
  multiply-add on a T21N at K = 128); weighted sums use `ps_wv16`.
- **Vocoder:** two FFT stages per pass over the data; `rintf`/`floorf` inline (uClibc calls).
  With paired single (`engine/kernels/mips_ps_float.c`, mips build only): exp/sincos per bin and
  per sample, FFT stages with half >= 4, the complex multiply, windowing and overlap-add, two
  values per instruction (vocoder 1.63 -> 1.14 s on a T21N). That file is plain C on GCC's `v2sf`
  vectors: GCC emits `.ps` only for `-mfp64`, so it is built with `-mfp64 -mno-odd-spreg` and
  every odd FPU register `-ffixed`, which is exactly the FR=0 view (a pair = one 64-bit
  register), and its fp64 ABI sections are stripped. Each lane keeps the scalar code's operation
  order and fusion (`madd.ps` rounds like `madd.s`, checked on both chips), so output is the same.
  sincos takes the vector path only when every phase is below 6e6 (the magic-number rounding
  range), else the scalar loop runs. Stage twiddle tables start one float into their block so
  each stage is 8-byte aligned. The same file holds tv.c's quantize, LayerNorm (row sums one
  row per lane, 4 rows side by side: each keeps its order; latency-bound before) and depthwise
  conv rows, each about 2x faster.
- **Things that did not help or changed the output:** `-O3` and `-fno-math-errno` (both change the
  bits; uClibc's `sqrtf` differs from `sqrt.s`), cache block sizes, the bit trick for attention
  score conversion. `-funroll-loops` helps (-10%).

T23N (camera streaming video, load ~3), 5.47 s sentence: 11.9 s CPU at first, 5.33 s with the
float kernels, 4.54 s with paired single, 3.94 s with the cache-blocked matmul, the
paired-single vocoder, quantize, LayerNorm and depthwise conv (0.72x real time). T21N (864 MHz):
7.21 s -> 6.14 s -> 5.4 s (0.99x): matmul ~45%, attention ~30%, vocoder ~17%. All six test
sentences now synthesize faster than real time on both. Wall-clock real time while the camera
streams needs about 4.2 s CPU on the T23N; a T21N has no margin left, and more needs a smaller
model (docs/TRAINING.md).

## XBurst2 (T40, T41, A1: `starchy/build.sh xburst2`, `-mmxu3 -DTV_MXU3`)

The plain C backend plus MXU3 for the integer work; needs an XBurst2 GCC with MXU3 support.
Same output as the plain C build (`starchy/build.sh mips` with the XBurst2 toolchain) on the same
CPU. XBurst2's FPU runs multiply-adds unfused in this mode (FP64, NaN-2008), so its output differs
from XBurst1 in the last bits.

- **Matmul:** `sr1macssb` adds to each of 16 int32 lanes the 4 products of that lane's weight word
  with an input word broadcast from the second operand (`n`). Weights [N/16][K/4][16][4], 4 input
  rows per weight load, one sum register (VSR, 4 exist) each; exact int32 into `epi_tile`.
- **Attention (head_dim 32):** scores with `sr1macssb` (keys [U/16][8][16 positions][4 dims]),
  weighted sums dense over all positions with `sr1macsub` (values [U/4][2][16 dims][4 positions],
  unsigned weights broadcast), zero weights included. Exact integers like the plain path.
- **Rules:** build with `-fno-tree-vectorize -fno-tree-slp-vectorize`: with `-mmxu3` GCC turns float
  loops into MXU3 code, whose fused multiply-adds change the bits. A T40's CPU 1 has no MXU3 (its
  4.4 kernel still lists it in /proc/cpuinfo): `tv_kernels_init` pins the process to CPU 0 when the
  device tree says `ingenic,t40`; pinning on a T41 costs attention a third of its speed (CPU 0
  shares the video pipeline). Clear MCSR first (`ctcmxu(31, 0)`): a new process inherits stale bits.
  Only instructions common to MXU3.0 (T40) and 3.1 (T41, A1) are used.
- vec_s2 (5.47 s of audio): T41 streaming 3.08 s plain -> 1.45 s; T40 2.98 -> 1.30 s. Profile on
  the T41 after: matmul ~30%, vocoder ~30%, attention pass 2 (the scalar weight loop) ~19%.

TODO (XBurst2):
- **Vocoder on MXU3** (exp/sincos per bin and per sample, FFT stages, complex multiply, window and
  overlap-add: the loops `mips_ps_float.c` does in paired single on the T21/T23, ~30% of the time now;
  a `mips_mxu3_float.c` behind `kern_float.h`).
  To stay exact against the FPU, every multiply-add of the scalar code that GCC compiles to
  `madd.s` (unfused on XBurst2) must be `fmulw` then `faddw`/`fsubw` on MXU3, never a fused MXU3
  multiply-add; check against the plain build with the six test vectors' md5. The magic-number
  rounding (`rint_inline`) and the quadrant/exponent bit tricks carry over as integer lane ops.
  512-bit vectors are 16 floats: the 257/129-bin loops need a scalar tail.
- **Attention weight loop:** the per-query max and `lut` lookup over all positions is scalar now
  (~19%); MXU3 has lane max and byte table lookups to try.
- **Toolchain:** the 12-09 MXU3 GCC spills the VSR accumulators to memory every loop iteration
  (fixed later in the toolchain work); rebuild with the current one and re-measure the matmul.
- **A1:** untested (RAM boot only on the bench).

## Phonemizer (`dizione_c/`)

A function-by-function C port of the C++ dizione port (kept in `tests/reference/dizione_cpp`).
`dizione_c/tests/gate.sh` compares the two on every dictionary word (three forms), ~26,000
sentences (numbers, dates, money, units, IP addresses, URLs, Unicode, homographs), unknown words,
error cases and fuzzed text: zero differences required. `starchy/tests/gate.sh` does the same for
the command's PCM output.

Data (`pack_phonemizer.py --compact`): `lexicon.lxc` (the dictionary sorted, front-coded in blocks
of 32, one byte per phone, read in place: nothing to index at startup) and `g2p.q8` (the
unknown-word GRU with int8 rows; 0.74% of words predicted differently from float32), plus the
small JSON files. 1.12 MB on flash (xz) for micro-voca's data.

## Exporting the model

```bash
git clone https://github.com/n4ze3m/tiny-voca ../tiny-voca
hf download oddadmix/micro-voca-english --local-dir ../micro-voca-english
export TINY_VOCA_DIR=../tiny-voca
python tools/export.py --checkpoint ../micro-voca-english/micro-voca-english.pt \
    --lexicon ../micro-voca-english/phonemizer/lexicon.tsv --voices 2 --test-voice 0 --bits 4 --output out
cp out/tvoca.bin out/starchy.tvq
python tools/pack_phonemizer.py ../micro-voca-english/phonemizer out/phonemizer.bin --compact
```

`--voices 2` keeps micro-voca's news female voice (`nf2`) only; `--bits 4` stores the
transformer-block linears with 4 bits (the duration and vocoder heads stay int8). Calibration is
deterministic, so the same checkpoint gives the same file.

## Validation workflow

Order of trust: fp32 PyTorch, golden model (`tvq.py`), host engine, camera.

```bash
gcc -O2 -std=gnu11 -Iengine engine/host/main.c engine/tv.c engine/tv_dsp.c engine/kernels/generic.c engine/kernels/isa_none.c -lm -o out/tvhost
out/tvhost out/tvoca.bin out/test0.bin out/c.wav --twice     # per-tensor diff against the golden dump
```

- Engine changes must keep the host output **bit-identical** and the `tvhost` summary lines
  unchanged (`compared 110 tensors ...`, `audio ... corr ...`, `production path ... bit-identical`).
- On the camera, a new build's output WAV must have the same md5 as the previous build's for the
  same input. `-DTV_KERNEL_CHECK` repeats every MXU2 matmul and attention head in scalar code.
- Host vs golden is not bit-exact: tiny float differences flip int8 codes near rounding boundaries
  and spread through the hard thresholds (rounding, voicing, durations). The golden model nudged by
  1e-6 diverges from itself just as much; that is the noise floor. Host and camera differ at the
  rounding level where the camera's FPU fuses multiply-adds (about 0.2 dB mel, same pitch).
- Waveform SNR/correlation is meaningless across versions: a few cents of pitch drift the pulse phase.

## Performance (T31, camera streaming video)

micro-voca, news female, 4 bits: a 5.5 s sentence synthesizes in 0.95 s (about 0.17 x real time).
`starchy`: ready after ~0.15 s, first sound after ~0.4 s for a short first sentence; it phonemizes
all text first and holds playback until the queued audio covers the remaining sentences' compute.
From a sentence's second vocoder block on it measures the vocoder's speed and may release playback
there (T23 0.3-1.9 s sooner, T31 0.15 s, same output, no padding), with 0.6 s of audio queued, or 0.2 s in the Kanti build.
Kanti plays during a sentence once the vocoder has made 0.4 s of audio at 1.25x real time, or 0.1 s
at 1.5x. Shorter readings are noise: the blocks of one vocoder chunk come milliseconds apart, so a
T21N running at 1.0x reads 5x over 10 ms (up to 1.4x over 70 ms, 1.2x over 0.4 s). Below 1.25x it can
still start early: `kt_samples()` gives the current sentence's exact length, a later one is bounded
from its phoneme ids ((0.6 + 0.065 per id + 0.1 per punctuation mark) / speed seconds, never exceeded
over 750 sentences) plus its encoding time, only while the current sentence has at least 30 ids, and
the queue need only hold what the rest will fall behind by (rate measured over 0.4 s of audio, +20%,
at least 1.25 s/s, plus 0.4 s; blocks of 64 ms take 59 ms median, 110 ms at p95, 190 ms at worst while
the camera streams). Between sentences a slow chip (under 1.25x) gets the same margins on the rates
measured so far and no planned pause. T21N live, 13 texts: silence added in 0 of 65 runs streaming,
2 of 65 with an RTSP client (0.25 s), 5 of 39 under a CPU hog (1.1 s); median first sound
2.35 / 2.6 / 7.4 s. A long text of several sentences starts in about half the time it takes on
v0.2.2 (T21N 9.4 -> 4.3 s with an RTSP client, T23N 6.1 -> 2.9, T31X 3.6 -> 1.6). `-w` caps the hold;
the deficit then becomes pauses between sentences (T21N: sound after 3.6-5.8 s instead of 10-20 s,
with 6-11 s of pauses). Priority does not help without hurting video: on the T23 `nice -19` is ~20%
faster but main-stream frames arrive up to 364 ms late (41 ms at nice 0); `nice -10` gains nothing
(most of the competing load is ISP/encoder interrupts and memory traffic).
Flash (xz): model 1.18 MB, phonemizer data 1.12 MB, binary 0.25 MB. Peak RSS 8-11 MB.

## Working rules

- `-std=gnu11` on Linux (POSIX and `M_PI`); the T31 build is static (`starchy/build.sh t31`).
- MXU2 must never run on a T21/T23 (no MXU2: the first instruction kills the process).
- MXU2 float/int conversions go through `tv_vcvtsws`/`tv_vtruncsws`/`tv_vcvtssw` (tv_kernels.h),
  never the builtins: a bench T10L converts lane 2 wrongly, tested at start (`tv_cvt_bad`).
- Never use `std::thread`/`std::mutex`-style C++ threading in static uClibc binaries (it crashed);
  `starchy.c` uses raw pthreads.
- Commit messages: imperative subject, body explaining what and why; no co-author lines.
