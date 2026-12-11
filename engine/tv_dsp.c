// Source-filter vocoder of tiny-voca (model.py SourceFilter), batch size 1.
// Matches torch.stft/istft with center=True, constant padding, periodic Hann window.
#include "tv.h"
#include "tv_kernels.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "kernels/kern_float.h"

#define SYNTH_FFT 512
#define SYNTH_HOP 128
#define NOISE_FFT 256
#define NOISE_HOP 64
#define CEP_CAUSAL 80
#define CEP_ANTI 16
#define NOISE_CEP 32
#define HARMONIC_LIMIT 0.47

// ---------------------------------------------------------------- fast float math
#ifndef TV_MXU2
// rintf without the libm call (a call per exp/sincos on this toolchain): adding and subtracting
// 1.5 * 2^23 rounds to nearest even exactly like rintf for |x| < 2^22. The empty asm keeps GCC
// from fusing the caller's multiply into the add (madd.s rounds once, which would change x).
#if defined(__mips__)
#define FP_BARRIER(v) __asm__("" : "+f"(v))
#elif defined(__x86_64__)
#define FP_BARRIER(v) __asm__("" : "+x"(v))
#else
#define FP_BARRIER(v) __asm__("" : "+m"(v))
#endif
static inline float rint_inline(float x) {
#ifndef DSP_NO_RINT
    if (!(x > -4194304.0f && x < 4194304.0f)) return rintf(x);
    FP_BARRIER(x);
    float y = x + 12582912.0f;
    FP_BARRIER(y);
    return y - 12582912.0f;
#else
    return rintf(x);
#endif
}
#define rintf rint_inline
#endif
// exp: Cody-Waite reduction + degree-6 polynomial (~2 ulp). sincos: quadrant reduction + minimax.
static inline float fast_expf(float x) {
    if (x < -87.0f) x = -87.0f;
    if (x > 88.0f) x = 88.0f;
    float n = rintf(x * 1.44269504f);
    float r = x - n * 0.693145752f - n * 1.42860677e-6f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.166666672f + r * (0.0416666679f + r * (0.00833333377f + r * 0.00138888892f)))));
    union { float f; int32_t i; } u = {p};
    u.i += (int32_t)n << 23;
    return u.f;
}

static inline void fast_sincosf(float x, float *s, float *c) {
    float k = rintf(x * 0.636619772f);                  // quadrant
    float r = x - k * 1.57079601f - k * 3.13916473e-07f - k * 5.39030253e-15f;
    float r2 = r * r;
    float sn = r + r * r2 * (-0.166666657f + r2 * (0.00833330024f + r2 * -0.000198409713f));
    float cs = 1.0f + r2 * (-0.5f + r2 * (0.0416666418f + r2 * (-0.00138867637f + r2 * 2.43904487e-05f)));
    int q = (int)k & 3;
    *s = q == 0 ? sn : q == 1 ? cs : q == 2 ? -sn : -cs;
    *c = q == 0 ? cs : q == 1 ? -sn : q == 2 ? -cs : sn;
}


// ---------------------------------------------------------------- FFT with cached tables
// Complex radix-2 FFT of size m (128 or 256) used for real FFTs of size 2m.
typedef struct {
    int m;
    float *tw_re, *tw_im;       // exp(-2 pi i j / m), j < m/2
    float *rw_re, *rw_im;       // exp(-2 pi i k / 2m), k <= m (real-FFT split)
    float *st_re, *st_im, *st_imc;  // per stage (half h at offset h - 1): tw[k * m / 2h], k < h; imc = -im
    uint16_t *rev;
    uint16_t *swaps;            // pairs (i, j = rev[i]) with i < j
    int n_swaps;
} fft_plan;

static fft_plan plans[2];

static const fft_plan *plan_for(int n) {           // n = real size (256 or 512)
    int m = n / 2;
    fft_plan *p = &plans[m == 256];
    if (p->m == m) return p;
    p->tw_re = malloc(m / 2 * sizeof(float)); p->tw_im = malloc(m / 2 * sizeof(float));
    p->rw_re = malloc((m + 1) * sizeof(float)); p->rw_im = malloc((m + 1) * sizeof(float));
    p->rev = malloc(m * sizeof(uint16_t));
    // Stage tables start one float into their block, so stage h (h >= 2) is 8-byte aligned.
    p->st_re = (float *)malloc((m + 1) * sizeof(float)) + 1; p->st_im = (float *)malloc((m + 1) * sizeof(float)) + 1;
    p->st_imc = (float *)malloc((m + 1) * sizeof(float)) + 1;
    for (int j = 0; j < m / 2; j++) { p->tw_re[j] = (float)cos(-2 * M_PI * j / m); p->tw_im[j] = (float)sin(-2 * M_PI * j / m); }
    for (int k = 0; k <= m; k++) { p->rw_re[k] = (float)cos(-2 * M_PI * k / n); p->rw_im[k] = (float)sin(-2 * M_PI * k / n); }
    for (int h = 1; h < m; h <<= 1)
        for (int k = 0; k < h; k++) {
            int j = k * (m / (2 * h));
            p->st_re[h - 1 + k] = p->tw_re[j]; p->st_im[h - 1 + k] = p->tw_im[j]; p->st_imc[h - 1 + k] = -p->tw_im[j];
        }
    int bits = 0;
    while ((1 << bits) < m) bits++;
    for (int i = 0; i < m; i++) {
        int r = 0;
        for (int b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
        p->rev[i] = (uint16_t)r;
    }
    p->swaps = malloc(m * sizeof(uint16_t));
    p->n_swaps = 0;
    for (int i = 0; i < m; i++)
        if (i < p->rev[i]) { p->swaps[2 * p->n_swaps] = (uint16_t)i; p->swaps[2 * p->n_swaps + 1] = p->rev[i]; p->n_swaps++; }
    p->m = m;
    return p;
}


// In place, unscaled; inverse uses conjugate twiddles.
static void cfft(const fft_plan *p, float *re, float *im, int inverse) {
    int m = p->m;
    for (int s = 0; s < p->n_swaps; s++) {
        int i = p->swaps[2 * s], j = p->swaps[2 * s + 1];
        float t = re[i]; re[i] = re[j]; re[j] = t;
        t = im[i]; im[i] = im[j]; im[j] = t;
    }
    const float sign = inverse ? -1.0f : 1.0f;
    int len = 2, step = m / 2;
    if (kern_dsp_fft_first2(re, im, m, p->tw_re, p->tw_im, sign)) len = 8, step = m / 8;
    for (; len <= m; len <<= 1, step >>= 1) {
        int half = len / 2;
        // stage twiddles (half h at offset h - 1): st_re/st_imc hold tw_re[k * step] and -tw_im[k * step] exactly
        if (kern_dsp_fft_stage(re, im, m, len, p->st_re + half - 1, (inverse ? p->st_imc : p->st_im) + half - 1)) continue;
        // Plain C: two stages per pass over the data (each element loaded and stored once for both),
        // twiddles from the per-stage tables (st_imc = -tw_im is the conjugate, exactly). Every
        // butterfly computes exactly what the one-stage loop below does, so the bits are the same.
        if (2 * len <= m) {
            const float *w1r = p->st_re + half - 1, *w1i = (inverse ? p->st_imc : p->st_im) + half - 1;
            const float *w2r = p->st_re + len - 1, *w2i = (inverse ? p->st_imc : p->st_im) + len - 1;
            if (kern_dsp_fft_stage2(re, im, m, len, w1r, w1i, w2r, w2i)) {
                len <<= 1, step >>= 1;
                continue;
            }
            for (int k = 0; k < half; k++) {
                const float ar_ = w1r[k], ai_ = w1i[k], br_ = w2r[k], bi_ = w2i[k], cr_ = w2r[k + half], ci_ = w2i[k + half];
                for (int i = 0; i < m; i += 2 * len) {
                    float *r0 = re + i + k, *i0 = im + i + k;
                    float x0r = r0[0], x0i = i0[0], x1r = r0[half], x1i = i0[half];
                    float x2r = r0[len], x2i = i0[len], x3r = r0[len + half], x3i = i0[len + half];
                    float tr, ti;
                    // stage 1: (x0, x1) and (x2, x3) with the same twiddle
                    tr = x1r * ar_ - x1i * ai_; ti = x1r * ai_ + x1i * ar_;
                    x1r = x0r - tr; x1i = x0i - ti; x0r += tr; x0i += ti;
                    tr = x3r * ar_ - x3i * ai_; ti = x3r * ai_ + x3i * ar_;
                    x3r = x2r - tr; x3i = x2i - ti; x2r += tr; x2i += ti;
                    // stage 2: (x0, x2) with twiddle k, (x1, x3) with twiddle k + half
                    tr = x2r * br_ - x2i * bi_; ti = x2r * bi_ + x2i * br_;
                    r0[len] = x0r - tr; i0[len] = x0i - ti; r0[0] = x0r + tr; i0[0] = x0i + ti;
                    tr = x3r * cr_ - x3i * ci_; ti = x3r * ci_ + x3i * cr_;
                    r0[len + half] = x1r - tr; i0[len + half] = x1i - ti; r0[half] = x1r + tr; i0[half] = x1i + ti;
                }
            }
            len <<= 1, step >>= 1;
            continue;
        }
        for (int i = 0; i < m; i += len)
            for (int k = 0; k < half; k++) {
                float wr = p->tw_re[k * step], wi = sign * p->tw_im[k * step];
                int a = i + k, b = a + half;
                float tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr; im[b] = im[a] - ti;
                re[a] += tr; im[a] += ti;
            }
    }
}

// rfft of n real values -> n/2+1 bins, via a complex FFT of size n/2.
static void rfft(const float *x, int n, float *re, float *im, float *zr, float *zi) {
    const fft_plan *p = plan_for(n);
    int m = n / 2;
    if (!kern_dsp_rfft_split(x, m, zr, zi))
        for (int k = 0; k < m; k++) { zr[k] = x[2 * k]; zi[k] = x[2 * k + 1]; }
    cfft(p, zr, zi, 0);
    const int k1 = kern_dsp_rfft_bins(zr, zi, p->rw_re, p->rw_im, m, re, im), k0 = k1 ? 1 : 0;   // bins k0 .. k1-1 done
    for (int k = 0; k <= m; k++) {
        if (k == k0) k = k1;
        int a = k == m ? 0 : k, b = k == 0 ? 0 : m - k;    // k % m, (m - k) % m
        float er = 0.5f * (zr[a] + zr[b]), ei = 0.5f * (zi[a] - zi[b]);      // (Z[k] + conj Z[m-k]) / 2
        float orr = 0.5f * (zi[a] + zi[b]), oi = -0.5f * (zr[a] - zr[b]);    // (Z[k] - conj Z[m-k]) / 2i
        float wr = p->rw_re[k], wi = p->rw_im[k];
        re[k] = er + wr * orr - wi * oi;
        im[k] = ei + wr * oi + wi * orr;
    }
}

// irfft: n/2+1 bins -> n real values (imaginary parts of DC and Nyquist ignored, like torch).
static void irfft(const float *re, const float *im, int n, float *x, float *zr, float *zi) {
    const fft_plan *p = plan_for(n);
    int m = n / 2;
    const int k1 = kern_dsp_irfft_bins(re, im, p->rw_re, p->rw_im, m, zr, zi), k0 = k1 ? 1 : 0;   // z[k0 .. k1-1] done
    for (int k = 0; k < m; k++) {
        if (k == k0) k = k1;
        float ar = re[k], ai = k ? im[k] : 0.0f;
        float br = re[m - k], bi = (m - k) == m ? 0.0f : -im[m - k];         // conj X[m-k]
        if (k == 0) bi = 0.0f;
        float er = 0.5f * (ar + br), ei = 0.5f * (ai + bi);
        float dr = 0.5f * (ar - br), di = 0.5f * (ai - bi);
        float wr = p->rw_re[k], wi = -p->rw_im[k];                            // conj W^k
        float orr = dr * wr - di * wi, oi = dr * wi + di * wr;
        zr[k] = er - oi;                                                      // E + i O
        zi[k] = ei + orr;
    }
    cfft(p, zr, zi, 1);
    float inv = 1.0f / m;
    if (kern_dsp_irfft_join(zr, zi, m, inv, x)) return;
    for (int k = 0; k < m; k++) { x[2 * k] = zr[k] * inv; x[2 * k + 1] = zi[k] * inv; }
}

static float lifter(int i, int first) {
    if (first == 0 && i == 0) return 2.0f;
    return 1.0f / (1.0f + (float)(first + i) / 4.0f);
}

// Band-limited pulse train with unit power (model.py pulse_train), produced sample by sample.
// The phase is kept in double cycles (exact enough over minutes); everything else is float.
typedef struct {
    const float *f0;
    int T, s;                   // next sample index
    double cycles;
    float k0, k1;               // log f0 at this frame and the next
} pulse_gen;

static float pulse_next(pulse_gen *g) {
    int f = g->s / TV_HOP, i = g->s % TV_HOP;
    if (i == 0) {
        const float *f0 = g->f0;
        int n = f + 1 < g->T ? f + 1 : g->T - 1;
        g->k0 = logf(f0[f] < 1 ? 1.0f : f0[f]);
        g->k1 = logf(f0[n] < 1 ? 1.0f : f0[n]);
    }
    g->s++;
    float w = (float)i / TV_HOP;
    float freq = fast_expf(g->k0 + (g->k1 - g->k0) * w);
    g->cycles += freq * (1.0f / TV_SAMPLE_RATE);
    if (g->cycles >= 1.0) g->cycles -= 1.0;
    float phase = (float)g->cycles;                     // in [0, 1)
    float th = 6.28318531f * phase;
    float harmonics = (float)HARMONIC_LIMIT * TV_SAMPLE_RATE / freq;
    if (harmonics < 1) harmonics = 1;
    float whole = (float)(int32_t)harmonics;            // floorf: harmonics >= 1
    float s_half, c_half, s_core, c_core, s_top, c_top;
    fast_sincosf(0.5f * th, &s_half, &c_half);
    float u = (whole + 0.5f) * phase, v = (whole + 1.0f) * phase;     // reduce in cycles first
    fast_sincosf(6.28318531f * (u - (float)(int32_t)u), &s_core, &c_core);    // floorf: u, v >= 0
    fast_sincosf(6.28318531f * (v - (float)(int32_t)v), &s_top, &c_top);
    float den = 2.0f * s_half;
    float core = fabsf(den) < 1e-7f ? whole : s_core / den - 0.5f;
    float wave = core + (harmonics - whole) * c_top;
    return wave * sqrtf(2.0f / harmonics);
}

static float gaussian(uint64_t *state) {     // xorshift64* + Box-Muller (the engine's own noise)
    float u[2];
    for (int i = 0; i < 2; i++) {
        *state ^= *state >> 12; *state ^= *state << 25; *state ^= *state >> 27;
        u[i] = ((float)((*state * 0x2545F4914F6CDD1DULL) >> 40) + 0.5f) / 16777216.0f;
    }
    return sqrtf(-2.0f * logf(u[0])) * cosf(6.2831853f * u[1]);
}


// pulse_next for a run of samples inside one frame, in stages over arrays: frequencies and the
// three sines/cosines by the instruction-set hooks, the phase accumulation (a double recurrence),
// harmonic counts, divisions and square root here. Each value goes through the operations of
// pulse_next in the same order; (harmonics - whole) * c_top is rounded before it is added.
#define PULSE_BLOCK 128

static void pulse_fill(pulse_gen *g, float *out, int n) {
    const int step = kern_dsp_pulse_step();
    while (n > 0) {
        int i = g->s % TV_HOP, run = TV_HOP - i < n ? TV_HOP - i : n;
        run = !step ? 0 : run > PULSE_BLOCK ? PULSE_BLOCK : run & -step;
        if (run) {
#define A16 __attribute__((aligned(16)))
            float freq[PULSE_BLOCK] A16, inc[PULSE_BLOCK] A16, phase[PULSE_BLOCK] A16, harm[PULSE_BLOCK] A16, whole[PULSE_BLOCK] A16;
            float den[PULSE_BLOCK] A16, s_core[PULSE_BLOCK] A16, prod[PULSE_BLOCK] A16;
            if (i == 0) {
                const float *f0 = g->f0;
                int f = g->s / TV_HOP, nx = f + 1 < g->T ? f + 1 : g->T - 1;
                g->k0 = logf(f0[f] < 1 ? 1.0f : f0[f]);
                g->k1 = logf(f0[nx] < 1 ? 1.0f : f0[nx]);
            }
            kern_dsp_pulse_freq(g->k0, g->k1 - g->k0, i, run, freq, inc);
            for (int j = 0; j < run; j++) {
                g->cycles += inc[j];
                if (g->cycles >= 1.0) g->cycles -= 1.0;
                phase[j] = (float)g->cycles;
                float harmonics = (float)HARMONIC_LIMIT * TV_SAMPLE_RATE / freq[j];
                if (harmonics < 1) harmonics = 1;
                harm[j] = harmonics;
                whole[j] = (float)(int32_t)harmonics;           // floorf of a value >= 1
            }
            kern_dsp_pulse_trig(phase, harm, whole, run, den, s_core, prod);
            for (int j = 0; j < run; j++) {
                float core = fabsf(den[j]) < 1e-7f ? whole[j] : s_core[j] / den[j] - 0.5f;
                float wave = core + prod[j];
                out[j] = wave * sqrtf(2.0f / harm[j]);
            }
            g->s += run; out += run; n -= run;
            continue;
        }
        *out++ = pulse_next(g);
        n--;
    }
}

// ---------------------------------------------------------------- streaming STFT filter
// One branch of the source-filter head: torch.stft (center=True, constant padding) of a source
// followed by fft/2 zeros, frame m multiplied by its response, torch.istft, first S samples.
// Frames are processed in order; padded positions [m*hop, (m+1)*hop) are final after frame m,
// so memory is a few windows long. The arithmetic order equals the batch computation.
#define VOC_BLOCK 8192               // samples per parallel step of the two branches
#define FIFO_SIZE (VOC_BLOCK + 1024)
typedef struct {
    int fft, hop, bins, frames, S, P;
    int m;                      // next frame
    int pos;                    // padded index of the next source sample to read
    int harmonic;               // 1: pulses + harmonic response, 0: noise + noise response
    float win[SYNTH_FFT] __attribute__((aligned(8))), win2[SYNTH_FFT], window[SYNTH_FFT], ola[SYNTH_FFT], env[SYNTH_FFT];
    float re[SYNTH_FFT / 2 + 2] __attribute__((aligned(8))), im[SYNTH_FFT / 2 + 2], rr[SYNTH_FFT / 2 + 2], ri[SYNTH_FFT / 2 + 2];
    float seg[SYNTH_FFT], buf[SYNTH_FFT], tr[SYNTH_FFT], ti[SYNTH_FFT];
    float fifo[FIFO_SIZE];
    // Cepstrum spectra per model frame, without the per-sub-frame gain (added to the real part,
    // as the FFT is linear): two frames cached; noise also keeps the phase of its current frame.
    int spec_frame[2], spec_vec[2];     // spec_vec: the instruction-set sincos takes its phases
    float spec_re[2][SYNTH_FFT / 2 + 2] __attribute__((aligned(8))), spec_im[2][SYNTH_FFT / 2 + 2];
    int phase_frame;
    float ph_cos[NOISE_FFT / 2 + 2] __attribute__((aligned(8))), ph_sin[NOISE_FFT / 2 + 2];
    int count;                  // samples waiting in fifo
    int produced;               // samples ever appended to fifo
} branch;

typedef struct {
    const float *h, *n;         // head outputs [T][98], [T][36]
    int T;
    pulse_gen pulses;
    const float *noise;         // given noise, or NULL for the generator
    uint64_t rng;
    int noise_pos;
} sources;

static void branch_init(branch *b, int fft_n, int hop, int harmonic, int S) {
    memset(b, 0, sizeof *b);
    b->fft = fft_n, b->hop = hop, b->bins = fft_n / 2 + 1, b->S = S, b->P = fft_n / 2, b->harmonic = harmonic;
    b->frames = 1 + (S + fft_n / 2) / hop;
    b->spec_frame[0] = b->spec_frame[1] = b->phase_frame = -1;
    for (int i = 0; i < fft_n; i++) {
        b->window[i] = (float)(0.5 - 0.5 * cos(2 * M_PI * i / fft_n));
        b->win2[i] = b->window[i] * b->window[i];
    }
}

static float next_source(branch *b, sources *src) {
    int j = b->pos++;
    int i = j - b->P;                                   // index in the unpadded source
    if (i < 0 || i >= b->S) return 0.0f;                // centre padding and the fft/2 trailing zeros
    if (b->harmonic) return pulse_next(&src->pulses);
    src->noise_pos++;
    return src->noise ? src->noise[i] : gaussian(&src->rng);
}

// The next n source samples (what n calls of next_source give): pulses are generated in runs.
static void fill_sources(branch *b, sources *src, float *dst, int n) {
    for (int k = 0; k < n;) {
        int i = b->pos - b->P;
        if (!b->harmonic || i < 0 || i >= b->S) {
            dst[k++] = next_source(b, src);
            continue;
        }
        int run = n - k < b->S - i ? n - k : b->S - i;
        pulse_fill(&src->pulses, dst + k, run);
        k += run;
        b->pos += run;
    }
}

// Spectrum of model frame f's liftered cepstrum (gain term excluded), cached by frame.
static int cep_spectrum(branch *b, const sources *src, int f) {
    int slot = f & 1;
    if (b->spec_frame[slot] == f) return slot;
    const int n = b->fft;
    memset(b->buf, 0, n * sizeof(float));
    if (b->harmonic) {
        const float *a = src->h + (size_t)f * 98;
        for (int i = 0; i < CEP_CAUSAL; i++) b->buf[i] = a[i] * lifter(i, 0);
        for (int i = 0; i < CEP_ANTI; i++) b->buf[n - CEP_ANTI + i] = a[CEP_CAUSAL + CEP_ANTI - 1 - i] * lifter(CEP_ANTI - 1 - i, 1);
    } else {
        const float *a = src->n + (size_t)f * 36;
        for (int i = 0; i < NOISE_CEP; i++) b->buf[i] = a[i] * lifter(i, 0);
    }
    rfft(b->buf, n, b->spec_re[slot], b->spec_im[slot], b->tr, b->ti);
    b->spec_vec[slot] = kern_dsp_phase_ok(b->spec_im[slot], b->bins);
    b->spec_frame[slot] = f;
    return slot;
}

static inline float clamp_log(float x) { return x < -14 ? -14 : x > 6 ? 6 : x; }


static void response(branch *b, const sources *src, int j) {
    const int T = src->T, bins = b->bins;
    int k0 = 0;                                         // bins done by the instruction-set hooks
    const int vec = kern_dsp_bins(bins);
    if (b->harmonic) {
        const int steps = TV_HOP / SYNTH_HOP;
        int sub = j < steps * T - 1 ? j : steps * T - 1;
        int here = sub / steps, next = (sub + 1) / steps < T - 1 ? (sub + 1) / steps : T - 1;
        float g = src->h[(size_t)here * 98 + CEP_CAUSAL + CEP_ANTI + sub % steps];
        int sa = cep_spectrum(b, src, here);
        const float *ar = b->spec_re[sa], *ai = b->spec_im[sa];
        if (next == here) {
            if (vec && b->spec_vec[sa]) {
                kern_dsp_response_h(ar, ai, NULL, NULL, g, vec, b->rr, b->ri);
                k0 = vec;
            }
            for (int k = k0; k < bins; k++) {
                float mag = fast_expf(clamp_log(ar[k] + g)), sn, cs;
                fast_sincosf(ai[k], &sn, &cs);
                b->rr[k] = mag * cs; b->ri[k] = mag * sn;
            }
        } else {
            int sc = cep_spectrum(b, src, next);
            const float *cr = b->spec_re[sc], *ci = b->spec_im[sc];
            if (vec && b->spec_vec[sa] && b->spec_vec[sc]) {
                kern_dsp_response_h(ar, ai, cr, ci, g, vec, b->rr, b->ri);
                k0 = vec;
            }
            for (int k = k0; k < bins; k++) {
                float mag = fast_expf(clamp_log(0.5f * (ar[k] + cr[k]) + g)), sn, cs;
                fast_sincosf(0.5f * (ai[k] + ci[k]), &sn, &cs);
                b->rr[k] = mag * cs; b->ri[k] = mag * sn;
            }
        }
    } else {
        const int steps = TV_HOP / NOISE_HOP;
        int sub = j < steps * T - 1 ? j : steps * T - 1, f = sub / steps;
        float g = src->n[(size_t)f * 36 + NOISE_CEP + sub % steps];
        int sa = cep_spectrum(b, src, f);
        const float *ar = b->spec_re[sa], *ai = b->spec_im[sa];
        if (b->phase_frame != f) {
            if (vec && b->spec_vec[sa]) {
                kern_dsp_phase(ai, vec, b->ph_sin, b->ph_cos);
                k0 = vec;
            }
            for (int k = k0; k < bins; k++) fast_sincosf(ai[k], &b->ph_sin[k], &b->ph_cos[k]);
            b->phase_frame = f;
        }
        k0 = 0;
        if (vec) {
            kern_dsp_response_n(ar, b->ph_cos, b->ph_sin, g, vec, b->rr, b->ri);
            k0 = vec;
        }
        for (int k = k0; k < bins; k++) {
            float mag = fast_expf(clamp_log(ar[k] + g));
            b->rr[k] = mag * b->ph_cos[k]; b->ri[k] = mag * b->ph_sin[k];
        }
    }
}

// Process the next frame; appends the samples that became final to the fifo.
static void branch_step(branch *b, sources *src) {
    const int fft_n = b->fft, hop = b->hop, m = b->m;
    uint64_t t0 = tv_prof_time();
    if (m == 0) {
        fill_sources(b, src, b->win, fft_n);
    } else {
        memmove(b->win, b->win + hop, (fft_n - hop) * sizeof(float));
        fill_sources(b, src, b->win + fft_n - hop, hop);
    }
    tv_prof[TV_P_VOC_PULSE] += tv_prof_time() - t0;
    t0 = tv_prof_time();
    response(b, src, m);
    tv_prof[TV_P_VOC_CEP] += tv_prof_time() - t0;
    t0 = tv_prof_time();
    int i0 = kern_dsp_mul(b->win, b->window, b->seg, fft_n), k0;
    for (int i = i0; i < fft_n; i++) b->seg[i] = b->win[i] * b->window[i];
    rfft(b->seg, fft_n, b->re, b->im, b->tr, b->ti);
    k0 = kern_dsp_cmul(b->re, b->im, b->rr, b->ri, b->bins);
    for (int k = k0; k < b->bins; k++) {
        float x = b->re[k] * b->rr[k] - b->im[k] * b->ri[k], y = b->re[k] * b->ri[k] + b->im[k] * b->rr[k];
        b->re[k] = x; b->im[k] = y;
    }
    irfft(b->re, b->im, fft_n, b->seg, b->tr, b->ti);
    i0 = kern_dsp_ola(b->ola, b->env, b->seg, b->window, b->win2, fft_n);
    for (int i = i0; i < fft_n; i++) {
        b->ola[i] += b->seg[i] * b->window[i];
        b->env[i] += b->win2[i];
    }
    for (int i = 0; i < hop; i++) {                     // padded positions m*hop + i are final
        int out = m * hop + i - b->P;
        if (out < 0 || out >= b->S) continue;
        float e = b->env[i];
        b->fifo[b->count++] = e > 1e-11f ? b->ola[i] / e : b->ola[i];
        b->produced++;
    }
    memmove(b->ola, b->ola + hop, (fft_n - hop) * sizeof(float));
    memmove(b->env, b->env + hop, (fft_n - hop) * sizeof(float));
    memset(b->ola + fft_n - hop, 0, hop * sizeof(float));
    memset(b->env + fft_n - hop, 0, hop * sizeof(float));
    b->m++;
    tv_prof[TV_P_VOC_SHAPE] += tv_prof_time() - t0;
}

typedef struct {
    branch *b;
    sources *src;
    int target;                 // run until this many samples were produced
} branch_job;

static void branch_run(void *arg) {
    branch_job *j = arg;
    while (j->b->produced < j->target && j->b->m < j->b->frames) branch_step(j->b, j->src);
}

void tv_vocoder_stream(const float *h, const float *n, const float *f0, const float *noise, uint64_t seed, int T,
                       tv_audio_fn sink, void *user) {
    const int S = T * TV_HOP;
    kern_dsp_begin();
    branch *hb = malloc(sizeof(branch)), *nb = malloc(sizeof(branch));
    float *out = malloc(VOC_BLOCK * sizeof(float));
    sources src = {h, n, T, {f0, T, 0, 0, 0, 0}, noise, 0x9E3779B97F4A7C15ULL ^ (seed << 1 | 1), 0};
    branch_init(hb, SYNTH_FFT, SYNTH_HOP, 1, S);
    branch_init(nb, NOISE_FFT, NOISE_HOP, 0, S);
    int emitted = 0;
    while (emitted < S) {
        // Both branches advance on their own core until they cover the next block.
        int target = emitted + VOC_BLOCK < S ? emitted + VOC_BLOCK : S;
        branch_job jh = {hb, &src, target}, jn = {nb, &src, target};
        tv_parallel2(branch_run, &jh, &jn);
        int k = target - emitted;
        for (int i = 0; i < k; i++) out[i] = hb->fifo[i] + nb->fifo[i];
        memmove(hb->fifo, hb->fifo + k, (hb->count - k) * sizeof(float)); hb->count -= k;
        memmove(nb->fifo, nb->fifo + k, (nb->count - k) * sizeof(float)); nb->count -= k;
        sink(user, out, k);
        emitted += k;
    }
    free(hb); free(nb); free(out);
}

typedef struct { float *dst; int n; } collect_state;
static void collect(void *user, const float *x, int n) {
    collect_state *c = user;
    memcpy(c->dst + c->n, x, n * sizeof(float));
    c->n += n;
}

void tv_vocoder(const float *h, const float *n, const float *f0, const float *noise, int T, float *audio) {
    collect_state c = {audio, 0};
    tv_vocoder_stream(h, n, f0, noise, 0, T, collect, &c);
}
