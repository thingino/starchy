# Training a smaller voice for starchy

starchy runs on cameras with 8-16 MB of flash for everything and as little as 32 MB of RAM. The
voice model is the largest single part of what starchy installs, and on SoCs without SIMD (T21,
T23) its arithmetic decides whether speech keeps up with the speaker. This page says what a
smaller model has to look like to drop into starchy, how to train one, and how to check it.
Contributions welcome: open an issue with your numbers.

## Where we are (micro-voca, news female, 2026-12)

| | Now | Wanted |
|---|---|---|
| Model file on flash (xz) | 1.18 MB | 0.5-0.7 MB |
| Phonemizer data on flash (xz) | 1.12 MB | 0.5 MB |
| starchy binary (xz) | 0.25 MB | |
| T31 (MXU2), 5.5 s sentence | 0.95 s (0.17x real time) | |
| T23 (plain C, camera streaming), same sentence | 4.54 s CPU (0.83x real time) | under 4 s CPU |

The model file, by tensor type (bytes, raw / xz):

| Part | Raw | xz |
|---|---|---|
| Transformer-block linears, 4-bit | 1,081 KB | 884 KB |
| Per-channel scales and biases (f32) | 104 KB | 92 KB |
| Duration and vocoder heads (int8) | 85 KB | 75 KB |
| Norms, depthwise conv, small linears (f32) | 79 KB | 72 KB |
| Embeddings (f32) | 42 KB | 38 KB |
| Other | 12 KB | 6 KB |

So size is almost all transformer-block weights, and so is compute: on the T23 the matrix
multiplies take about 45% of the time and attention about 30%. Both scale with the width
(channels squared) and the number of frame-level blocks; attention also with the square of the
sentence length.

## What starchy can load

starchy runs the tiny-voca architecture ([n4ze3m/tiny-voca](https://github.com/n4ze3m/tiny-voca),
Apache-2.0) as exported by `tools/export.py`. It reads layer sizes from the file, within these
limits (enforced in `engine/tv.c` at load):

- channels `C` a multiple of 32, at most 256; 4 attention heads, head width `C / 4` a multiple
  of 16 (so `C` = 64, 128, 192 or 256);
- feed-forward width a multiple of 32, at most 1024 (the T23 float path is exact only up to a
  1024-long dot product); duration predictor width with `3 * width` a multiple of 32;
- 4 encoder + 2 prosody + 5 acoustic blocks, kernel 7, the source-filter vocoder of tiny-voca
  (24 kHz, hop 256, FFT sizes 512/256) and dizione's 76-symbol phoneme set (front end "own");
- any number of voices.

The fastest T31 attention kernel is written for head width 32 (`C` = 128); other widths work
but take the generic path. Changing the block counts, head count or vocoder needs engine work
(they are fixed in `engine/tv.c` and `engine/tv_dsp.c`), which is fine to propose.

Known small models of this family: micro-voca-english (128 / 512 / 96, 2.29M parameters, the
default), tiny-voca (192 / 640 / 128, 4.5M) and a nano-voca-english (96 / 320 / 64, 1.16M) that
its author lists but that was not downloadable when this was written. A width of 96 gives a head
width of 24, which starchy does not support: a nano-size model for starchy should use `C` = 64
or 128 with fewer feed-forward units, or the engine needs 24-wide heads.

## Ways to make it smaller, best first

1. **One voice, trained alone.** starchy ships one voice (news female, `nf2`). A model that only
   has to speak one voice needs less capacity, so the same quality may fit a narrower model.
   Extra voices cost almost nothing in the file (512 bytes each); the gain is in width.
2. **Narrower and shallower student, distilled from micro-voca.** Generate the training audio
   with micro-voca's own `nf2` voice (any amount of text, same voice, Apache-2.0), then train a
   smaller model on it with tiny-voca's code. Candidates, in parameters of the transformer blocks:

   | C / FF / predictor | Block linears | 4-bit file on flash, about | T23 compute vs now, about |
   |---|---|---|---|
   | 128 / 512 / 96 (micro, now) | 2.16M | 1.18 MB (measured) | 1x |
   | 128 / 256 / 96 | 1.44M | 0.9 MB | 0.8x |
   | 64 / 256 / 64 | 0.54M | 0.4 MB | 0.35x |

   (Linears per block: `4 C^2 + 2 C FF`, over 11 blocks. Estimates: the matrix multiplies scale
   with the linears, attention with `C`, the vocoder not at all.)
3. **Quantization-aware training.** The export quantizes after training (post-training 4-bit, one
   scale per output row, levels -7..7). Training with the same fake quantization in the forward
   pass (straight-through estimator) recovers most of the loss and opens the door to 3 bits.
   3-bit storage needs a new packed type in the model file (a small engine change, welcome).
4. **The phonemizer data** is now the other half of the flash. The dictionary (124,926 words,
   0.65 MB) could drop words the unknown-word model already pronounces correctly, and that
   model (459k parameters, 0.45 MB at 8 bits) could be retrained smaller. dizione has the
   training script for it.

## Recipe

Hardware: one recent GPU. tiny-voca (4.5M parameters) trains in 7.7 hours on an RTX 4090 with
104,000 steps; smaller models train faster. A rented GPU for a day costs tens of dollars.

1. **Data.** tiny-voca's training audio is synthetic: two voices designed and spoken with
   Qwen3-TTS, read from LibriTTS-R transcripts, Common Voice sentences and templates for numbers,
   dates, money, names and questions; 17,371 clips, 19.1 hours, every clip screened with Whisper
   small.en (rejected above 15% word error). For starchy, render the same kind of text with
   micro-voca `nf2` (and keep the number/date/money templates: cameras read times, dates and IP
   addresses). 15-20 hours is the order of magnitude tiny-voca used.
2. **Prepare and align** with tiny-voca's tools (front end `own`, i.e. dizione, the phonemizer
   starchy uses):

   ```bash
   export TINY_VOCA_FRONTEND=own
   python -m tiny_voca.prepare --inputs data/train-*.parquet --split train --output features
   python -m tiny_voca.annotate --features features --output annotations
   ```

3. **Train** with the smaller sizes in the config (`channels`, `feedforward`,
   `predictor_channels`, `speakers`), keeping the other fields at micro-voca's values:

   ```bash
   python -m tiny_voca.train --train annotations/train.jsonl --validation annotations/validation.jsonl \
     --output runs/NAME --steps 104000 --gan-start 8000 --gan-ratio 0.7 --teacher-final 0
   python -m tiny_voca.evaluate --checkpoint runs/NAME/inference.pt --annotations annotations --output eval/NAME
   ```

4. **Export for starchy** (see AGENTS.md, "Exporting the model"):

   ```bash
   python tools/export.py --checkpoint runs/NAME/inference.pt --lexicon PHONEMIZER_DIR/lexicon.tsv \
       --voices 0 --test-voice 0 --bits 4 --output out
   ```

## Acceptance

A model replaces micro-voca when:

- **Intelligibility:** Whisper word error rate on held-out sentences (including numbers, times,
  dates and IP addresses) no worse than micro-voca `nf2` + 1 point.
- **Naturalness:** UTMOS within 0.1 of micro-voca `nf2`, and a blind listening comparison on a
  camera speaker that people do not reliably tell apart (the quality of a camera speaker is the
  bar, not studio headphones).
- **Engine:** `tvhost` runs its golden test (`tools/export.py` writes it) with durations exact and
  the production path bit-identical; the T31 and T23 builds give the same audio as the x86 build
  within the documented rounding.
- **Budget:** file size and T23/T31 synthesis time measured and reported.

Report: the config, steps and GPU hours, the numbers above, and samples.
