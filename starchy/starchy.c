// starchy: speak text on a camera. Each sentence is phonemized, synthesized and streamed to
// stdout as raw PCM16 LE mono while it is generated:  starchy "text" | play -s -r 16000
//
// usage: starchy [-m model] [-p phonemizer] [-v voice] [-s speed] [-r 16000|24000] [-w seconds] [-h] [text...]
// Text comes from the arguments, or from stdin when there are none.
// 16 kHz by default: rac on raptor plays 24 kHz PCM silently.
//
// Plain C (the phonemizer is dizione_c), so the camera binary carries no C++ runtime. It does
// what tests/reference/starchy.cpp does, sample for sample.
//
// -DSTARCHY_KANTI (KANTI=1 starchy/build.sh): the small build with the Kanti Tiny voice
// (engine/kanti) in place of micro-voca and dizione. No data files.
#ifdef STARCHY_KANTI
#include "g2p.h"
#include "kt.h"
#else
#include "dz.h"
#include "tv.h"
#endif
#include "sentences.h"
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static void *must(void *p) {
    if (!p) {
        fprintf(stderr, "starchy: out of memory\n");
        exit(1);
    }
    return p;
}

#ifndef STARCHY_KANTI
typedef struct {
    const void *data;
    size_t size;
} Mapped;
#endif

#if !defined(__EMSCRIPTEN__) && !defined(STARCHY_KANTI)
static bool map_file(Mapped *m, const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return false;
    struct stat st;
    if (fstat(fd, &st) || st.st_size == 0) { close(fd); return false; }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return false;
    m->data = p, m->size = (size_t)st.st_size;
    return true;
}
#endif

typedef struct {
    int16_t *p;
    size_t n, cap;
} Pcm;

static void pcm_add(Pcm *v, const int16_t *p, size_t n) {
    if (v->n + n > v->cap) {
        v->cap = 2 * (v->n + n) + 256;
        v->p = must(realloc(v->p, v->cap * sizeof(int16_t)));
    }
    if (n) memcpy(v->p + v->n, p, n * sizeof(int16_t));
    v->n += n;
}

static void pcm_put(Pcm *v, int16_t s) { pcm_add(v, &s, 1); }

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

#ifdef __EMSCRIPTEN__
// Browser build (starchy/build.sh wasm): each block goes straight to JavaScript, which queues it
// for Web Audio itself; no thread, no holding back.
#include <emscripten.h>
EM_JS(void, js_pcm, (const int16_t *p, int n), { Module.onPcm(HEAP16.slice(p >> 1, (p >> 1) + n)); });
static struct {
    bool held, started;
    double t0;
    long pushed;
    int rate;
} g_out;
static bool out_start(int rate) { g_out.rate = rate, g_out.pushed = 0; return true; }
static bool write_pcm(const int16_t *p, size_t n) {
    if (n) {
        if (!g_out.started) g_out.started = true, g_out.t0 = now();
        js_pcm(p, (int)n);
    }
    g_out.pushed += (long)n;
    return true;
}
static void out_release(void) {}
#ifdef STARCHY_KANTI
static double out_margin;
#endif
static double out_queued_seconds(void) { return (double)g_out.pushed / g_out.rate; }
#else
// Output goes through an unbounded queue drained by a writer thread: a pipe holds only ~2 s of
// audio, and the player drops what arrives late, so synthesis must be free to run ahead of it
// while the next sentence's transformer pass (no audio yet) is computed.
// The speaker is never left without data: rac drops audio that arrives after the device ran
// dry, so when synthesis falls behind (a sentence's transformer pass produces no audio for a
// few seconds) the writer keeps it fed with silence, turning the stall into a longer pause
// instead of lost words.
// pthread primitives directly: the C++ version found std::thread/std::mutex crash in static
// uClibc binaries.
typedef struct Chunk {
    struct Chunk *next;
    size_t n;
    int16_t samples[];
} Chunk;

static struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    Chunk *first, *last;        // the queue
    bool done, failed, started, live, held;
    long pushed;                // samples queued so far
    int rate;
    long written;               // samples handed to stdout
    double t0;                  // when the first sample was written
    pthread_t th;
} g_out = {.mu = PTHREAD_MUTEX_INITIALIZER, .live = true, .held = true, .rate = 16000};

// Seconds kept queued at the speaker.
#ifdef STARCHY_KANTI
static double out_margin = 0.3;                                     // set only before out_release
#else
static const double out_margin = 0.3;
#endif

static bool out_emit(const int16_t *p, size_t n) {
    if (!g_out.started) { g_out.started = true; g_out.t0 = now(); }
    g_out.written += (long)n;
    return fwrite(p, 2, n, stdout) == n && fflush(stdout) == 0;
}

static void *out_drain(void *unused) {
    (void)unused;
    const size_t pad_n = (size_t)g_out.rate / 20;                   // 50 ms
    int16_t *pad = must(calloc(pad_n ? pad_n : 1, sizeof(int16_t)));
    for (;;) {
        pthread_mutex_lock(&g_out.mu);
        while (g_out.held && !g_out.done) pthread_cond_wait(&g_out.cv, &g_out.mu);
        while (!g_out.first && !g_out.done) {
            double lead = g_out.started && g_out.live ? (double)g_out.written / g_out.rate - (now() - g_out.t0) : 1e9;
            if (lead < out_margin) break;
            struct timespec ts;
            clock_gettime(CLOCK_MONOTONIC, &ts);
            ts.tv_nsec += 20000000;
            if (ts.tv_nsec >= 1000000000) { ts.tv_sec++; ts.tv_nsec -= 1000000000; }
            pthread_cond_timedwait(&g_out.cv, &g_out.mu, &ts);
        }
        if (!g_out.first && g_out.done) { pthread_mutex_unlock(&g_out.mu); break; }
        Chunk *b = g_out.first;
        if (b) {
            g_out.first = b->next;
            if (!g_out.first) g_out.last = NULL;
        }
        pthread_mutex_unlock(&g_out.mu);
        bool ok = b ? out_emit(b->samples, b->n) : out_emit(pad, pad_n);
        free(b);
        if (!ok) {
            pthread_mutex_lock(&g_out.mu);
            g_out.failed = true;
            while (g_out.first) {
                Chunk *next = g_out.first->next;
                free(g_out.first);
                g_out.first = next;
            }
            g_out.last = NULL;
            pthread_mutex_unlock(&g_out.mu);
            break;
        }
    }
    free(pad);
    return NULL;
}

static bool out_start(int rate) {
    g_out.rate = rate;
    struct stat st;
    g_out.live = fstat(1, &st) || !S_ISREG(st.st_mode);             // a file needs no padding
    pthread_condattr_t ca;
    pthread_condattr_init(&ca);
    pthread_condattr_setclock(&ca, CLOCK_MONOTONIC);
    pthread_cond_init(&g_out.cv, &ca);
    return pthread_create(&g_out.th, NULL, out_drain, NULL) == 0;
}

static bool write_pcm(const int16_t *p, size_t n) {
    Chunk *b = NULL;
    if (n) {
        b = must(malloc(sizeof(Chunk) + n * sizeof(int16_t)));
        b->next = NULL;
        b->n = n;
        memcpy(b->samples, p, n * sizeof(int16_t));
    }
    pthread_mutex_lock(&g_out.mu);
    bool ok = !g_out.failed;
    if (ok && b) {
        if (g_out.last) g_out.last->next = b;
        else g_out.first = b;
        g_out.last = b;
        g_out.pushed += (long)n;
        b = NULL;
    }
    pthread_cond_signal(&g_out.cv);
    pthread_mutex_unlock(&g_out.mu);
    free(b);
    return ok;
}

static void out_release(void) {
    pthread_mutex_lock(&g_out.mu);
    g_out.held = false;
    pthread_cond_signal(&g_out.cv);
    pthread_mutex_unlock(&g_out.mu);
}

static double out_queued_seconds(void) {
    pthread_mutex_lock(&g_out.mu);
    double s = (double)g_out.pushed / g_out.rate;
    pthread_mutex_unlock(&g_out.mu);
    return s;
}

static bool out_finish(void) {
    pthread_mutex_lock(&g_out.mu);
    g_out.done = true;
    g_out.held = false;
    pthread_cond_signal(&g_out.cv);
    pthread_mutex_unlock(&g_out.mu);
    pthread_join(g_out.th, NULL);
    return !g_out.failed;
}
#endif

static int16_t to_pcm(float v) {
    v = v > 0.99f ? 0.99f : v < -0.99f ? -0.99f : v;
    return (int16_t)lrintf(v * 32767.0f);
}

// 24 kHz -> 16 kHz streaming: upsample by 2, windowed-sinc low-pass at 7 kHz (48 kHz rate), keep
// every third sample. Output m is centred on input 1.5 m; the input is zero before the sentence.
#define TAPS 96
#define HALF ((TAPS - 1) / 2)
typedef struct {
    float h[TAPS];
    float *in;                  // input from index base on
    size_t in_n, in_cap;
    long base, n_in, n_out;
} Resampler;

static void rs_init(Resampler *r) {
    const double fc = 7000.0 / 48000.0;
    double sum = 0;
    for (int i = 0; i < TAPS; i++) {
        double n = i - (TAPS - 1) / 2.0;
        double sinc = n == 0 ? 2 * fc : sin(2 * M_PI * fc * n) / (M_PI * n);
        double win = 0.42 - 0.5 * cos(2 * M_PI * i / (TAPS - 1)) + 0.08 * cos(4 * M_PI * i / (TAPS - 1));
        r->h[i] = (float)(sinc * win);
        sum += r->h[i];
    }
    for (int i = 0; i < TAPS; i++) r->h[i] = (float)(r->h[i] * 2.0 / sum);
}

static void rs_reset(Resampler *r) {
    r->in_n = 0;
    r->base = r->n_in = r->n_out = 0;
}

static float rs_at(const Resampler *r, long i) { return i < r->base || i >= r->n_in ? 0.0f : r->in[(size_t)(i - r->base)]; }

static float rs_output(const Resampler *r, long m) {
    const long c = 3 * m + HALF;
    double acc = 0;
    for (int k = (c & 1); k < TAPS; k += 2) acc += r->h[k] * rs_at(r, (c - k) >> 1);
    return (float)acc;
}

// Emits every output whose inputs are all known; final: the rest, with zeros after the end.
static void rs_push(Resampler *r, const float *x, int n, Pcm *out, bool final) {
    if (r->in_n + (size_t)n > r->in_cap) {
        r->in_cap = 2 * (r->in_n + (size_t)n) + 256;
        r->in = must(realloc(r->in, r->in_cap * sizeof(float)));
    }
    if (n) memcpy(r->in + r->in_n, x, (size_t)n * sizeof(float));
    r->in_n += (size_t)n;
    r->n_in += n;
    const long last = final ? r->n_in * 2 / 3 : (2 * r->n_in - 1 - HALF) / 3;
    for (; r->n_out < last; r->n_out++) pcm_put(out, to_pcm(rs_output(r, r->n_out)));
    long keep_from = (3 * r->n_out + HALF - TAPS) / 2 - 1;      // oldest input still needed
    if (keep_from > r->base) {
        const size_t drop = (size_t)(keep_from - r->base);
        memmove(r->in, r->in + drop, (r->in_n - drop) * sizeof(float));
        r->in_n -= drop;
        r->base = keep_from;
    }
}

// Trims each sentence's silence to LEAD at the start and TAIL at the end (the model pads both),
// so sentences sit about 0.3 s apart. Works on 10 ms blocks; quiet = RMS below QUIET.
#define LEAD_MS 100
#define TAIL_MS 200
#define QUIET 150.0
typedef struct {
    int block;
    Pcm cur, held;              // block being filled; quiet blocks not yet known to be inner
    bool begun;
} Trimmer;

static void trim_reset(Trimmer *t, int rate) {
    t->block = rate / 100;
    t->cur.n = t->held.n = 0;
    t->begun = false;
}

static bool trim_quiet(const int16_t *p, size_t n) {
    double e = 0;
    for (size_t i = 0; i < n; i++) e += (double)p[i] * p[i];
    return n == 0 || sqrt(e / n) < QUIET;
}

static void trim_put_block(Trimmer *t, Pcm *out) {
    if (trim_quiet(t->cur.p, t->cur.n)) {
        pcm_add(&t->held, t->cur.p, t->cur.n);
        size_t keep = (size_t)t->block * LEAD_MS / 10;
        if (!t->begun && t->held.n > keep) {
            memmove(t->held.p, t->held.p + (t->held.n - keep), keep * sizeof(int16_t));
            t->held.n = keep;
        }
    } else {
        pcm_add(out, t->held.p, t->held.n);
        pcm_add(out, t->cur.p, t->cur.n);
        t->held.n = 0;
        t->begun = true;
    }
    t->cur.n = 0;
}

static void trim_push(Trimmer *t, const Pcm *in, Pcm *out) {
    for (size_t i = 0; i < in->n; i++) {
        pcm_put(&t->cur, in->p[i]);
        if ((int)t->cur.n == t->block) trim_put_block(t, out);
    }
}

static void trim_end(Trimmer *t, Pcm *out) {
    if (t->cur.n) trim_put_block(t, out);
    size_t tail = (size_t)t->block * TAIL_MS / 10;
    if (t->held.n < tail) tail = t->held.n;
    if (t->begun) pcm_add(out, t->held.p, tail);
    t->held.n = 0;
}

typedef struct {
    int rate;
    Resampler rs;
    Trimmer trim;
    Pcm pcm, out;
    bool ok;
    double t_first;             // when the current sentence produced its first audio
    long raw, raw_first;        // vocoder samples of the current sentence; in its first block
#ifdef STARCHY_KANTI
    double t_text;              // when the sentence went to the engine
    bool clause;                // only part of the sentence went to the engine
#endif
} Stream;

static void release_early(const Stream *s);
#ifdef STARCHY_KANTI
static void stream_end(void);
#endif

static void stream_send(Stream *s) {
    s->out.n = 0;
    trim_push(&s->trim, &s->pcm, &s->out);
    if (!write_pcm(s->out.p, s->out.n)) s->ok = false;
}

static void on_audio(void *user, const float *x, int n) {
    Stream *s = user;
    if (s->t_first == 0) s->t_first = now(), s->raw_first = n;
    s->raw += n;
    s->pcm.n = 0;
    if (s->rate == 24000) for (int i = 0; i < n; i++) pcm_put(&s->pcm, to_pcm(x[i]));
    else rs_push(&s->rs, x, n, &s->pcm, false);
    stream_send(s);
    release_early(s);
}

#ifdef STARCHY_KANTI
#define KANTI_IDS 1024          // phoneme ids of one sentence; a longer one is split at clauses
#define KANTI_SEED 0x5EED1234u  // upstream's: one sentence gives upstream's samples
typedef struct {
    uint8_t ids[KANTI_IDS];
    int n;
} Tokens;

static struct {
    float speed;
    Stream stream;
} sp;

static bool phonemize(const char *text, Tokens *t) {
    t->n = kt_text(text, t->ids, KANTI_IDS);
    if (t->n >= 0) return true;
    fprintf(stderr, "starchy: nothing to say in \"%s\"\n", text);
    t->n = 0;
    return false;
}

static void on_pcm(const int16_t *p, int n, void *user) {
    Stream *s = user;
    if (s->rate == 24000) {
        if (s->t_first == 0) s->t_first = now(), s->raw_first = n;
        s->raw += n;
        s->pcm.n = 0;
        pcm_add(&s->pcm, p, (size_t)n);
        stream_send(s);
        release_early(s);
        return;
    }
    float x[KT_HOP];
    for (int i = 0; i < n; i++) x[i] = p[i] * (1.0f / 32767.0f);
    on_audio(user, x, n);
}

// One sentence; split at clauses once when its phonemes do not fit.
static void stream_end(void) {
    if (sp.stream.rate == 16000) {
        sp.stream.pcm.n = 0;
        rs_push(&sp.stream.rs, NULL, 0, &sp.stream.pcm, true);
        stream_send(&sp.stream);
    }
    sp.stream.out.n = 0;
    trim_end(&sp.stream.trim, &sp.stream.out);
    if (!write_pcm(sp.stream.out.p, sp.stream.out.n)) sp.stream.ok = false;
}

static bool say(char *text, int depth, const Tokens *t) {
    const bool full = t->n >= KANTI_IDS - 2;
    if (full && depth == 0) {
        char *parts[64];
        int k = tv_split_clauses(text, parts, 64);
        if (k > 1) {
            Tokens *clause = must(malloc(sizeof(Tokens)));
            bool ok = true;
            for (int i = 0; i < k && ok; i++) {
                if (phonemize(parts[i], clause) && !say(parts[i], 1, clause)) ok = false;
            }
            free(clause);
            return ok;
        }
    }
    if (full) fprintf(stderr, "starchy: sentence cut short, too long: %.40s...\n", text);
    rs_reset(&sp.stream.rs);
    trim_reset(&sp.stream.trim, sp.stream.rate);
    sp.stream.t_text = now();
    sp.stream.clause = depth > 0;
    if (kt_speak(t->ids, t->n, KANTI_SEED, on_pcm, &sp.stream) < 0) {
        fprintf(stderr, "starchy: synthesis failed: %s\n", text);
        return true;
    }
    stream_end();
    return sp.stream.ok;
}
#else
#define MAX_TOKENS 512          // more than the model takes in one pass: split the sentence
#define MAX_FRAMES 3000         // likewise, in frames of audio (32 s)
typedef struct {
    int32_t ids[MAX_TOKENS + 1], stress[MAX_TOKENS + 1];
    int n;                      // tokens of the sentence; above MAX_TOKENS only the count is known
} Tokens;

static struct {
    tv_model model;
    dz_phonemizer *phonemizer;
    int voice;
    float speed;
    float semitones, range;     // pitch shift; how far the pitch moves, 1 being the voice's own
    Stream stream;
} sp;

static bool pitch_ok(void) {
    return sp.semitones >= -12 && sp.semitones <= 12 && sp.range >= 0 && sp.range <= 2;
}

static bool phonemize(const char *text, Tokens *t) {
    t->n = dz_phonemize(sp.phonemizer, text, t->ids, t->stress, MAX_TOKENS + 1);
    if (t->n >= 0) return true;
    fprintf(stderr, "starchy: cannot phonemize \"%s\": %s\n", text, dz_error(sp.phonemizer));
    return false;
}

// One sentence; split at clauses once when it is too long for one pass.
static bool say(char *text, int depth, const Tokens *t) {
    tv_options opt = {0};
    opt.speed = sp.speed;
    opt.pitch_shift = sp.semitones * 0.0577622650f;     // ln(2) / 12
    opt.pitch_range_add = sp.range - 1;
    opt.max_frames = MAX_FRAMES;
    opt.on_audio = on_audio;
    opt.audio_user = &sp.stream;
    rs_reset(&sp.stream.rs);
    trim_reset(&sp.stream.trim, sp.stream.rate);
    tv_result r = {0};
    int rc = t->n > MAX_TOKENS ? TV_TOO_LONG : tv_synthesize(&sp.model, t->ids, t->stress, t->n, sp.voice, &opt, &r);
    if (rc == 0) {
        free(r.durations);
        if (sp.stream.rate == 16000) {
            sp.stream.pcm.n = 0;
            rs_push(&sp.stream.rs, NULL, 0, &sp.stream.pcm, true);
            stream_send(&sp.stream);
        }
        sp.stream.out.n = 0;
        trim_end(&sp.stream.trim, &sp.stream.out);
        if (!write_pcm(sp.stream.out.p, sp.stream.out.n)) sp.stream.ok = false;
        return sp.stream.ok;
    }
    if (rc == TV_TOO_LONG && depth == 0) {
        char *parts[64];
        int k = tv_split_clauses(text, parts, 64);
        if (k > 1) {
            Tokens *clause = must(malloc(sizeof(Tokens)));
            bool ok = true;
            for (int i = 0; i < k && ok; i++) {
                if (phonemize(parts[i], clause) && !say(parts[i], 1, clause)) ok = false;
            }
            free(clause);
            return ok;
        }
    }
    fprintf(stderr, "starchy: synthesis failed (%d): %s\n", rc, text);
    return true;
}

static bool has_blob(const tv_file *f, const char *name) {
    const tv_entry *e = tv_file_find(f, name);
    return e && e->nbytes != 0;
}

#endif

// Playback is held until the audio already queued outlasts every remaining sentence's wait to
// within STALL seconds, judged by the rates measured so far (per phoneme: time to first audio,
// total time, seconds of audio); or until 8 s are queued. STALL trades a slightly longer pause for
// an earlier start; the writer's silence padding covers it and any misjudgment.
#define STALL 0.5
#ifdef STARCHY_KANTI
#define TRUST 0.4       // seconds of audio before the measured rate means anything
#define RATE_MARGIN 1.2
#define RATE_MIN 1.25   // a chip making audio less than this many times faster than real time is slow
// A vocoder chunk's blocks come out milliseconds apart: a T21N running at 1.0x reads 5x over 10 ms
// of audio, up to 1.4x over 70 ms and 1.2x over TRUST. At SURE_RATE, SURE_AFTER of audio is enough.
#define SURE_AFTER 0.1
#define SURE_RATE 1.5
#endif
static struct {
    const Tokens *tokens;
    const bool *skip;
    int k, cur;
    double before;              // seconds queued when the current sentence started
    double t_start, max_wait;   // -w: speak after at most this long, pausing between sentences if needed
    double n_sum, first_sum, total_sum, audio_sum;
} plan;

// Do avail seconds of audio, the first of the following sentences starting after elapsed seconds,
// cover sentences cur+1.. ?
static bool covered(double avail, double elapsed) {
    bool any = false;
    for (int j = plan.cur + 1; j < plan.k; j++) any |= !plan.skip[j];
    if (!any) return true;
    if (plan.n_sum == 0) return false;
    double first = plan.first_sum / plan.n_sum, total = plan.total_sum / plan.n_sum, audio = plan.audio_sum / plan.n_sum;
#ifdef STARCHY_KANTI
    // A slow chip has no room to be wrong: margins on its rate, and no pause taken knowingly.
    if (total * RATE_MIN > audio) total = fmax(total * RATE_MARGIN, audio * RATE_MIN), avail -= STALL;
#endif
    for (int j = plan.cur + 1; j < plan.k; j++) {
        if (plan.skip[j]) continue;
        const double n = (double)plan.tokens[j].n;
#ifdef STARCHY_KANTI
        // Its audio comes all along the sentence: below real time the whole deficit is needed.
        if (avail + STALL < elapsed + (total - audio) * n) return false;
#endif
        if (avail + STALL < elapsed + first * n + 0.2) return false;
        elapsed += total * n;
        avail += audio * n;
    }
    return true;
}

// Seconds of audio to have before playback starts during a sentence. Kanti's comes in even 8 ms
// steps, so less will do.
#ifdef STARCHY_KANTI
#define HEAD_START 0.2
#else
#define HEAD_START 0.6
#endif

#ifdef STARCHY_KANTI
// Below that rate it can still start as soon as the queue holds what the rest of the text will fall
// behind by. The current sentence's length is known, a later one is taken at the most its phoneme
// ids can give. The load on a camera changes from one tenth of a second to the next, so the measured
// rate gets a margin and is never taken for better than RATE_MIN.
#define SLACK 0.4       // late blocks, and trailing silence that will be trimmed
#define LATER_S 0.6     // a later sentence has at most this much audio at speed 1, plus LATER_ID_S per
#define LATER_ID_S 0.065 // phoneme id and LATER_PAUSE_S per punctuation mark among them (measured over
#define LATER_PAUSE_S 0.1 // 750 sentences: never over, 0.2 s spare at worst, 1 s on average)
#define LATER_WAIT 0.2  // and before its first block this much plus the current one's time to it, scaled
#define FIXED_IDS 30    // by the ids, a sentence's fixed cost counting as this many
#define LONG_IDS 30     // shorter sentences give no usable rate for the ones after them
static bool outlasts(const Stream *s, double queued) {
    const double made = (double)(s->raw - s->raw_first) / 24000.0;
    if (s->clause || made < TRUST) return false;
    float later;
    double left = (double)(kt_samples(&later) - s->raw) / 24000.0;
    const double encode = s->t_first - s->t_text;
    double wait = later * encode;
    for (int j = plan.cur + 1; j < plan.k; j++) {
        if (plan.skip[j]) continue;
        const int n = plan.tokens[j].n;
        if (plan.tokens[plan.cur].n < LONG_IDS) return false;
        if (n >= KANTI_IDS - 2) return false;                       // cut or split: length unknown
        int marks = 0;
        for (int i = 1; i < n; i++) marks += plan.tokens[j].ids[i] >= ESP_PH_COMMA && plan.tokens[j].ids[i] <= ESP_PH_QUEST;
        left += (LATER_S + LATER_ID_S * n + LATER_PAUSE_S * marks) / sp.speed;
        wait += LATER_WAIT + encode * (n + FIXED_IDS) / (plan.tokens[plan.cur].n + FIXED_IDS);
    }
    const double rate = fmax(RATE_MARGIN * (now() - s->t_first) / made, RATE_MIN);
    return queued >= SLACK + (rate - 1) * left + wait;
}
#endif

// Once a sentence has audio only its vocoder is left, which runs faster than real time on an idle
// camera. From the second block on, its measured speed says whether this sentence can start playing
// now and stay ahead.
static void release_early(const Stream *s) {
    if (!g_out.held || s->raw == s->raw_first) return;
    const double dt = now() - s->t_first, queued = out_queued_seconds();
    const double speed = (double)(s->raw - s->raw_first) / 24000.0 / dt;
#ifdef STARCHY_KANTI
    const double made = (double)(s->raw - s->raw_first) / 24000.0;
    const bool fast = (speed >= SURE_RATE && made >= SURE_AFTER) || (speed >= RATE_MIN && made >= TRUST);
    if (queued < HEAD_START) return;
    if (!fast) {
        if (outlasts(s, queued)) out_margin = HEAD_START / 2, out_release();
        return;
    }
#else
    if (speed < 1.5 || queued < HEAD_START) return;
#endif
    if (plan.max_wait > 0 && now() - plan.t_start >= plan.max_wait) { out_release(); return; }
    double rest = 0;                                                // audio of this sentence still to come
    if (plan.n_sum > 0) {
        rest = plan.audio_sum / plan.n_sum * plan.tokens[plan.cur].n - (queued - plan.before);
        if (rest < 0) rest = 0;
    } else {
        for (int j = plan.cur + 1; j < plan.k; j++)
            if (!plan.skip[j]) {                                    // no rates yet to judge the rest
#ifdef STARCHY_KANTI
                if (outlasts(s, queued)) out_margin = HEAD_START / 2, out_release();
#endif
                return;
            }
    }
    if (!covered(queued + rest, rest / speed)) return;
#ifdef STARCHY_KANTI
    out_margin = HEAD_START / 2;
#endif
    out_release();
}

#ifndef STARCHY_KANTI
// The model and phonemizer, read in place from memory. 0 on success; 1 bad file, 2 bad voice.
static int load(const void *model, size_t model_n, const char *model_name, const void *phon, size_t phon_n,
                const char *phon_name) {
    if (tv_model_init(&sp.model, model, model_n)) { fprintf(stderr, "starchy: %s: %s\n", model_name, sp.model.error); return 1; }
    if (sp.voice < 0 || sp.voice >= sp.model.n_voices) { fprintf(stderr, "starchy: voice must be 0..%d\n", sp.model.n_voices - 1); return 2; }
    tv_file pfile;
    if (tv_file_open(&pfile, phon, phon_n)) { fprintf(stderr, "starchy: %s is not a phonemizer file\n", phon_name); return 1; }
    if (!(has_blob(&pfile, "lexicon.lxc") || has_blob(&pfile, "lexicon.tsv")) || !has_blob(&pfile, "align.json")) {
        fprintf(stderr, "starchy: phonemizer data incomplete\n");
        return 1;
    }
    sp.phonemizer = dz_open(phon, phon_n);
    if (!sp.phonemizer) { fprintf(stderr, "starchy: phonemizer: %s\n", dz_error(NULL)); return 1; }
    return 0;
}

#endif

// Speaks text, which must have two bytes of room after its terminator (tv_finish_text's mark).
static bool speak(char *text, double t_start) {
    const double max_wait = plan.max_wait;
    memset(&plan, 0, sizeof plan);
    plan.max_wait = max_wait;
    tv_finish_text(text);
    char *parts[256];
    int k = tv_split_sentences(text, parts, 256);
    // Phonemize everything first: the phoneme counts drive when playback may start.
    Tokens *tokens = must(calloc((size_t)(k ? k : 1), sizeof(Tokens)));
    bool *skip = must(calloc((size_t)(k ? k : 1), sizeof(bool)));
    for (int s = 0; s < k; s++) {
        skip[s] = !phonemize(parts[s], &tokens[s]);
        if (skip[s]) tokens[s].n = 0;
    }

    plan.t_start = t_start;
    plan.tokens = tokens;
    plan.skip = skip;
    plan.k = k;
    const bool timing = getenv("STARCHY_TIMING") != NULL;
    if (timing) fprintf(stderr, "starchy: ready after %.2f s\n", now() - t_start);
    bool ok = true;
    for (int s = 0; s < k && ok; s++) {
        if (skip[s]) continue;
        const double before = out_queued_seconds(), t0 = now();
        const bool was_held = g_out.held;
        plan.cur = s;
        plan.before = before;
        sp.stream.t_first = 0;
        sp.stream.raw = sp.stream.raw_first = 0;
        ok = say(parts[s], 0, &tokens[s]);
        const double t1 = now();
        plan.n_sum += (double)tokens[s].n;
        plan.first_sum += (sp.stream.t_first ? sp.stream.t_first : t1) - t0;
        plan.total_sum += t1 - t0;
        plan.audio_sum += out_queued_seconds() - before;
        if (timing)
            fprintf(stderr, "starchy: %3zu phonemes  first audio %5.2f s  done %5.2f s  audio %5.2f s  queued %5.2f s%s\n",
                    (size_t)tokens[s].n, (sp.stream.t_first ? sp.stream.t_first : t1) - t0, t1 - t0,
                    out_queued_seconds() - before, out_queued_seconds(),
                    g_out.held ? "  (held)" : was_held ? "  (released during it)" : "");
        if (g_out.held && (covered(out_queued_seconds(), 0) || out_queued_seconds() >= 8.0 ||
                           (plan.max_wait > 0 && now() - t_start >= plan.max_wait)))
            out_release();
    }
    free(tokens);
    free(skip);
    return ok;
}

static void init_defaults(void) {
    sp.speed = 1.0f;
#ifndef STARCHY_KANTI
    sp.semitones = 0;
    sp.range = 1;
#endif
    sp.stream.ok = true;
    sp.stream.rate = 16000;
    sp.stream.trim.block = 160;
    rs_init(&sp.stream.rs);
}

#ifdef __EMSCRIPTEN__
// JavaScript API: starchy_load once with the two files' bytes (kept, read in place), then
// starchy_speak per text; audio arrives in Module.onPcm(Int16Array) blocks as it is made.
// starchy_measure tells how long a text would take.
// The small build has no files: it ignores starchy_load's arguments.
EMSCRIPTEN_KEEPALIVE int starchy_load(const void *model, int model_n, const void *phon, int phon_n) {
    init_defaults();
#ifdef STARCHY_KANTI
    (void)model, (void)model_n, (void)phon, (void)phon_n;
    kt_init();
    return 0;
#else
    return load(model, (size_t)model_n, "model", phon, (size_t)phon_n, "phonemizer");
#endif
}

#ifdef STARCHY_KANTI
EMSCRIPTEN_KEEPALIVE int starchy_voices(void) { return 1; }
#else
EMSCRIPTEN_KEEPALIVE int starchy_voices(void) { return sp.model.n_voices; }
#endif

// Pitch of the starchy_speak calls that follow: semitones -12 to 12, range 0 (monotone) to 2, 1 being
// the voice's own. 0 on success; 2 when out of range (nothing changes) and always in the small build,
// whose voice has no pitch control.
EMSCRIPTEN_KEEPALIVE int starchy_pitch(float semitones, float range) {
#ifdef STARCHY_KANTI
    (void)semitones, (void)range;
    return 2;
#else
    const float was_semitones = sp.semitones, was_range = sp.range;
    sp.semitones = semitones;
    sp.range = range;
    if (pitch_ok()) return 0;
    sp.semitones = was_semitones;
    sp.range = was_range;
    return 2;
#endif
}

// rate 16000 or 24000; 0 on success.
EMSCRIPTEN_KEEPALIVE int starchy_speak(const char *utf8, int voice, float speed, int rate) {
    if (rate != 16000 && rate != 24000) return 2;
#ifdef STARCHY_KANTI
    if (!(speed >= 0.5f && speed <= 2.0f) || voice != 0) return 2;
    kt_speed(speed);
#else
    if (!(speed >= 0.5f && speed <= 2.0f) || voice < 0 || voice >= sp.model.n_voices) return 2;
    sp.voice = voice;
    sp.speed = speed;
#endif
    sp.stream.rate = rate;
    sp.stream.ok = true;
    const size_t n = strlen(utf8);
    char *text = must(malloc(n + 2));
    memcpy(text, utf8, n);
    text[n] = text[n + 1] = '\0';
    out_start(rate);
    const bool ok = speak(text, now());
    free(text);
    return ok ? 0 : 1;
}

#ifndef STARCHY_KANTI
// Frames of audio say() makes of one sentence, which it splits the same way. Only the text encoder
// and the durations run: past max_frames tv_synthesize gives the count and stops there.
static long sentence_frames(char *text, int depth, const Tokens *t, int voice, float speed) {
    int rc = TV_TOO_LONG;
    tv_result r = {0};
    if (t->n <= MAX_TOKENS) {
        tv_options opt = {0};
        opt.speed = speed;
        opt.max_frames = 1;
        rc = tv_synthesize(&sp.model, t->ids, t->stress, t->n, voice, &opt, &r);
        free(r.audio);
        free(r.durations);
        if (r.n_frames <= MAX_FRAMES) return r.n_frames;
    }
    if (rc != TV_TOO_LONG || depth > 0) return 0;
    char *parts[64];
    const int k = tv_split_clauses(text, parts, 64);
    if (k < 2) return 0;
    Tokens *clause = must(malloc(sizeof(Tokens)));
    long frames = 0;
    for (int i = 0; i < k; i++)
        if (phonemize(parts[i], clause)) frames += sentence_frames(parts[i], 1, clause, voice, speed);
    free(clause);
    return frames;
}
#endif

// The most starchy_speak's audio for the text can last, in ms, without making it. The silence it trims
// is counted, so what is heard is some 0.3 s shorter per sentence, or per clause where a long sentence
// is split. 0 when there is nothing to speak; -1 for a bad voice or speed, and always in the small
// build, which cannot measure.
EMSCRIPTEN_KEEPALIVE int starchy_measure(const char *utf8, int voice, float speed) {
#ifdef STARCHY_KANTI
    (void)utf8, (void)voice, (void)speed;
    return -1;
#else
    if (!(speed >= 0.5f && speed <= 2.0f) || voice < 0 || voice >= sp.model.n_voices) return -1;
    const size_t n = strlen(utf8);
    char *text = must(malloc(n + 2));
    memcpy(text, utf8, n);
    text[n] = text[n + 1] = '\0';
    tv_finish_text(text);
    char *parts[256];
    const int k = tv_split_sentences(text, parts, 256);
    Tokens *t = must(malloc(sizeof(Tokens)));
    long frames = 0;
    for (int s = 0; s < k; s++)
        if (phonemize(parts[s], t)) frames += sentence_frames(parts[s], 0, t, voice, speed);
    free(t);
    free(text);
    return (int)((double)frames * TV_HOP * 1000 / TV_SAMPLE_RATE);
#endif
}
#else
#ifdef STARCHY_KANTI
static void usage(FILE *f) {
    fputs("usage: starchy [options] [text...]\n"
          "\n"
          "Speaks the text (the arguments, or stdin when there are none) as raw PCM16 LE mono\n"
          "on stdout. Small build: the Kanti Tiny voice, English, no data files.\n"
          "\n"
          "  -r RATE     sample rate, 16000 or 24000 (default 16000)\n"
          "  -w SECONDS  start speaking after at most this long; pause between sentences\n"
          "              instead where synthesis falls behind\n"
          "  -v 0        the only voice\n"
          "  -s SPEED    speed, 0.5 to 2 (default 1.0)\n"
          "  -h          this help\n"
          "\n"
          "STARCHY_TIMING=1 prints per-sentence timings to stderr.\n"
          "\n"
          "  starchy \"Motion detected at the front door.\" | aplay -f S16_LE -r 16000 -c 1\n",
          f);
}
#else
static void usage(FILE *f) {
    fputs("usage: starchy [options] [text...]\n"
          "\n"
          "Speaks the text (the arguments, or stdin when there are none) as raw PCM16 LE mono\n"
          "on stdout.\n"
          "\n"
          "  -m FILE     model (default /usr/share/starchy/starchy.tvq)\n"
          "  -p FILE     phonemizer (default /usr/share/starchy/phonemizer.bin)\n"
          "  -v N        voice (default 0)\n"
          "  -s SPEED    speed, 0.5 to 2 (default 1.0)\n"
          "  -P SEMIS    pitch shift in semitones, -12 to 12 (default 0)\n"
          "  -R RANGE    pitch range, 0 (monotone) to 2 (default 1.0)\n"
          "  -r RATE     sample rate, 16000 or 24000 (default 16000)\n"
          "  -w SECONDS  start speaking after at most this long; pause between sentences\n"
          "              instead where synthesis falls behind\n"
          "  -h          this help\n"
          "\n"
          "STARCHY_TIMING=1 prints per-sentence timings to stderr.\n"
          "\n"
          "  starchy \"Motion detected at the front door.\" | aplay -f S16_LE -r 16000 -c 1\n"
          "  starchy \"Hello.\" | ffplay -nodisp -autoexit -f s16le -ar 16000 -ch_layout mono -\n",
          f);
}
#endif


int main(int argc, char **argv) {
    const double t_start = now();
#ifndef STARCHY_KANTI
    const char *model_path = "/usr/share/starchy/starchy.tvq", *phon_path = "/usr/share/starchy/phonemizer.bin";
#endif
    init_defaults();
    int i = 1;
    for (; i < argc; i++) {
#ifdef STARCHY_KANTI
        if ((!strcmp(argv[i], "-m") || !strcmp(argv[i], "-p")) && i + 1 < argc) {
            fprintf(stderr, "starchy: %s: this build has its voice built in and reads no files\n", argv[i]);
            return 2;
        } else if ((!strcmp(argv[i], "-P") || !strcmp(argv[i], "-R")) && i + 1 < argc) {
            fprintf(stderr, "starchy: %s: this build's voice has no pitch control\n", argv[i]);
            return 2;
        } else if (!strcmp(argv[i], "-v") && i + 1 < argc) {
            if (strcmp(argv[++i], "0")) { fprintf(stderr, "starchy: this build has one voice: -v 0\n"); return 2; }
        }
#else
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model_path = argv[++i];
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) phon_path = argv[++i];
        else if (!strcmp(argv[i], "-v") && i + 1 < argc) sp.voice = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-P") && i + 1 < argc) sp.semitones = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "-R") && i + 1 < argc) sp.range = (float)atof(argv[++i]);
#endif
        else if (!strcmp(argv[i], "-s") && i + 1 < argc) sp.speed = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "-r") && i + 1 < argc) sp.stream.rate = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-w") && i + 1 < argc) plan.max_wait = atof(argv[++i]);
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { usage(stdout); return 0; }
        else break;
    }
    // Nothing to say and nothing piped in: help instead of waiting on the terminal.
    if (i == argc && isatty(0)) { usage(stderr); return 2; }
    if (sp.stream.rate != 16000 && sp.stream.rate != 24000) { fprintf(stderr, "starchy: -r must be 16000 or 24000\n"); return 2; }
    if (!(sp.speed >= 0.5f && sp.speed <= 2.0f)) { fprintf(stderr, "starchy: -s must be 0.5 to 2\n"); return 2; }
#ifndef STARCHY_KANTI
    if (!pitch_ok()) { fprintf(stderr, "starchy: -P must be -12 to 12 and -R 0 to 2\n"); return 2; }
#endif
    // The text, with two bytes of room after it for tv_finish_text's mark.
    char *text = NULL;
    size_t text_n = 0, text_cap = 0;
    if (i < argc) {
        for (; i < argc; i++) {
            const size_t n = strlen(argv[i]);
            if (text_n + n + 3 > text_cap) text = must(realloc(text, text_cap = 2 * (text_n + n) + 64));
            if (text_n) text[text_n++] = ' ';
            memcpy(text + text_n, argv[i], n);
            text_n += n;
        }
    } else {
        char buf[4096];
        size_t n;
        while ((n = fread(buf, 1, sizeof buf, stdin)) > 0) {
            if (text_n + n + 2 > text_cap) text = must(realloc(text, text_cap = 2 * (text_n + n) + 64));
            memcpy(text + text_n, buf, n);
            text_n += n;
        }
    }
    if (!text) text = must(malloc(2));
    text[text_n] = text[text_n + 1] = '\0';

#ifdef STARCHY_KANTI
    kt_init();
    kt_speed(sp.speed);
#else
    Mapped mf, pf;
    if (!map_file(&mf, model_path)) { fprintf(stderr, "starchy: cannot open %s\n", model_path); return 1; }
    if (!map_file(&pf, phon_path)) { fprintf(stderr, "starchy: cannot open %s\n", phon_path); return 1; }
    const int rc = load(mf.data, mf.size, model_path, pf.data, pf.size, phon_path);   // reads the mapped files in place
    if (rc) return rc;
#endif
    if (!out_start(sp.stream.rate)) { fprintf(stderr, "starchy: cannot start the writer\n"); return 1; }
    const bool ok = speak(text, t_start);
    const bool finished = out_finish();
    if (getenv("STARCHY_TIMING") && g_out.started)
        fprintf(stderr, "starchy: sound after %.2f s, end after %.2f s\n", g_out.t0 - t_start, now() - t_start);
    return finished && ok ? 0 : 1;
}
#endif
