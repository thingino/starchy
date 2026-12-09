// starchy: speak text on a camera. Each sentence is phonemized, synthesized and streamed to
// stdout as raw PCM16 LE mono while it is generated:  starchy "text" | play -s -r 16000
//
// usage: starchy [-m model] [-p phonemizer] [-v voice] [-s speed] [-r 16000|24000] [text...]
// Text comes from the arguments, or from stdin when there are none.
// 16 kHz by default: rac on raptor plays 24 kHz PCM silently.
#include "dizione.h"
extern "C" {
#include "sentences.h"
}
#include "tv.h"
#include <algorithm>
#include <cmath>
#include <deque>
#include <pthread.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <memory>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

struct Mapped {
    const void *data = nullptr;
    size_t size = 0;
    bool open(const char *path) {
        int fd = ::open(path, O_RDONLY);
        if (fd < 0) return false;
        struct stat st;
        if (fstat(fd, &st) || st.st_size == 0) { close(fd); return false; }
        void *p = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (p == MAP_FAILED) return false;
        data = p, size = (size_t)st.st_size;
        return true;
    }
};

// Output goes through an unbounded queue drained by a writer thread: a pipe holds only ~2 s of
// audio, and the player drops what arrives late, so synthesis must be free to run ahead of it
// while the next sentence's transformer pass (no audio yet) is computed.
// Output goes through a queue drained by a writer thread, and the speaker is never left
// without data: rac drops audio that arrives after the device ran dry, so when synthesis
// falls behind (a sentence's transformer pass produces no audio for a few seconds) the writer
// keeps it fed with silence, turning the stall into a longer pause instead of lost words.
// pthread primitives directly: std::thread/std::mutex crash in static uClibc binaries.
struct Output {
    pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t cv;
    std::deque<std::vector<int16_t>> q;
    bool done = false, failed = false, started = false, live = true, held = true;
    long pushed = 0;            // samples queued so far
    int rate = 16000;
    long written = 0;           // samples handed to stdout
    double t0 = 0;              // when the first sample was written
    pthread_t th;
    static double now() {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return ts.tv_sec + ts.tv_nsec * 1e-9;
    }
    static void *run(void *self) {
        static_cast<Output *>(self)->drain();
        return nullptr;
    }
    bool start(int r) {
        rate = r;
        struct stat st;
        live = fstat(1, &st) || !S_ISREG(st.st_mode);              // a file needs no padding
        pthread_condattr_t ca;
        pthread_condattr_init(&ca);
        pthread_condattr_setclock(&ca, CLOCK_MONOTONIC);
        pthread_cond_init(&cv, &ca);
        return pthread_create(&th, nullptr, run, this) == 0;
    }
    bool emit(const int16_t *p, size_t n) {
        if (!started) { started = true; t0 = now(); }
        written += (long)n;
        return fwrite(p, 2, n, stdout) == n && fflush(stdout) == 0;
    }
    void drain() {
        const std::vector<int16_t> pad((size_t)rate / 20, 0);      // 50 ms
        const double margin = 0.3;                                  // seconds kept queued at the speaker
        for (;;) {
            pthread_mutex_lock(&mu);
            while (held && !done) pthread_cond_wait(&cv, &mu);
            while (q.empty() && !done) {
                double lead = started && live ? (double)written / rate - (now() - t0) : 1e9;
                if (lead < margin) break;
                struct timespec ts;
                clock_gettime(CLOCK_MONOTONIC, &ts);
                ts.tv_nsec += 20000000;
                if (ts.tv_nsec >= 1000000000) { ts.tv_sec++; ts.tv_nsec -= 1000000000; }
                pthread_cond_timedwait(&cv, &mu, &ts);
            }
            if (q.empty() && done) { pthread_mutex_unlock(&mu); return; }
            std::vector<int16_t> b;
            if (!q.empty()) { b = std::move(q.front()); q.pop_front(); }
            pthread_mutex_unlock(&mu);
            bool ok = b.empty() ? emit(pad.data(), pad.size()) : emit(b.data(), b.size());
            if (!ok) {
                pthread_mutex_lock(&mu);
                failed = true;
                q.clear();
                pthread_mutex_unlock(&mu);
                return;
            }
        }
    }
    bool push(const int16_t *p, size_t n) {
        pthread_mutex_lock(&mu);
        bool ok = !failed;
        if (ok && n) { q.emplace_back(p, p + n); pushed += (long)n; }
        pthread_cond_signal(&cv);
        pthread_mutex_unlock(&mu);
        return ok;
    }
    void release() {
        pthread_mutex_lock(&mu);
        held = false;
        pthread_cond_signal(&cv);
        pthread_mutex_unlock(&mu);
    }
    double queued_seconds() {
        pthread_mutex_lock(&mu);
        double s = (double)pushed / rate;
        pthread_mutex_unlock(&mu);
        return s;
    }
    bool finish() {
        pthread_mutex_lock(&mu);
        done = true;
        held = false;
        pthread_cond_signal(&cv);
        pthread_mutex_unlock(&mu);
        pthread_join(th, nullptr);
        return !failed;
    }
};
Output g_out;

bool write_pcm(const int16_t *p, size_t n) { return g_out.push(p, n); }

int16_t to_pcm(float v) {
    v = v > 0.99f ? 0.99f : v < -0.99f ? -0.99f : v;
    return (int16_t)lrintf(v * 32767.0f);
}

// 24 kHz -> 16 kHz streaming: upsample by 2, windowed-sinc low-pass at 7 kHz (48 kHz rate), keep
// every third sample. Output m is centred on input 1.5 m; the input is zero before the sentence.
struct Resampler {
    static constexpr int TAPS = 96, HALF = (TAPS - 1) / 2;
    float h[TAPS];
    std::vector<float> in;      // input from index base on
    long base = 0, n_in = 0, n_out = 0;
    Resampler() {
        const double fc = 7000.0 / 48000.0;
        double sum = 0;
        for (int i = 0; i < TAPS; i++) {
            double n = i - (TAPS - 1) / 2.0;
            double sinc = n == 0 ? 2 * fc : std::sin(2 * M_PI * fc * n) / (M_PI * n);
            double win = 0.42 - 0.5 * std::cos(2 * M_PI * i / (TAPS - 1)) + 0.08 * std::cos(4 * M_PI * i / (TAPS - 1));
            h[i] = (float)(sinc * win);
            sum += h[i];
        }
        for (float &v : h) v = (float)(v * 2.0 / sum);
    }
    void reset() { in.clear(); base = n_in = n_out = 0; }
    float at(long i) const { return i < base || i >= n_in ? 0.0f : in[(size_t)(i - base)]; }
    float output(long m) const {
        const long c = 3 * m + HALF;
        double acc = 0;
        for (int k = (c & 1); k < TAPS; k += 2) acc += h[k] * at((c - k) >> 1);
        return (float)acc;
    }
    // Emits every output whose inputs are all known; final: the rest, with zeros after the end.
    void push(const float *x, int n, std::vector<int16_t> &out, bool final) {
        in.insert(in.end(), x, x + n);
        n_in += n;
        const long last = final ? n_in * 2 / 3 : (2 * n_in - 1 - HALF) / 3;
        for (; n_out < last; n_out++) out.push_back(to_pcm(output(n_out)));
        long keep_from = (3 * n_out + HALF - TAPS) / 2 - 1;     // oldest input still needed
        if (keep_from > base) {
            in.erase(in.begin(), in.begin() + (keep_from - base));
            base = keep_from;
        }
    }
};

// Trims each sentence's silence to LEAD at the start and TAIL at the end (the model pads both),
// so sentences sit about 0.3 s apart. Works on 10 ms blocks; quiet = RMS below QUIET.
struct Trimmer {
    static constexpr int LEAD_MS = 100, TAIL_MS = 200;
    static constexpr double QUIET = 150.0;
    int block = 160;
    std::vector<int16_t> cur, held;     // block being filled; quiet blocks not yet known to be inner
    bool begun = false;
    void reset(int rate) { block = rate / 100; cur.clear(); held.clear(); begun = false; }
    static bool quiet(const int16_t *p, size_t n) {
        double e = 0;
        for (size_t i = 0; i < n; i++) e += (double)p[i] * p[i];
        return n == 0 || std::sqrt(e / n) < QUIET;
    }
    void put_block(std::vector<int16_t> &out) {
        if (quiet(cur.data(), cur.size())) {
            held.insert(held.end(), cur.begin(), cur.end());
            size_t keep = (size_t)block * LEAD_MS / 10;
            if (!begun && held.size() > keep) held.erase(held.begin(), held.end() - keep);
        } else {
            out.insert(out.end(), held.begin(), held.end());
            out.insert(out.end(), cur.begin(), cur.end());
            held.clear();
            begun = true;
        }
        cur.clear();
    }
    void push(const std::vector<int16_t> &in, std::vector<int16_t> &out) {
        for (int16_t v : in) {
            cur.push_back(v);
            if ((int)cur.size() == block) put_block(out);
        }
    }
    void end(std::vector<int16_t> &out) {
        if (!cur.empty()) put_block(out);
        size_t tail = std::min(held.size(), (size_t)block * TAIL_MS / 10);
        if (begun) out.insert(out.end(), held.begin(), held.begin() + tail);
        held.clear();
    }
};

struct Stream {
    int rate;
    Resampler rs;
    Trimmer trim;
    std::vector<int16_t> pcm, out;
    bool ok = true;
    double t_first = 0;         // when the current sentence produced its first audio
    void send() {
        out.clear();
        trim.push(pcm, out);
        if (!write_pcm(out.data(), out.size())) ok = false;
    }
};

void on_audio(void *user, const float *x, int n) {
    Stream *s = static_cast<Stream *>(user);
    if (s->t_first == 0) s->t_first = Output::now();
    s->pcm.clear();
    if (s->rate == 24000) for (int i = 0; i < n; i++) s->pcm.push_back(to_pcm(x[i]));
    else s->rs.push(x, n, s->pcm, false);
    s->send();
}

struct Speaker {
    tv_model model;
    std::unique_ptr<dizione::Phonemizer> phonemizer;
    int voice = 0;
    float speed = 1.0f;
    Stream stream;

    bool phonemize(const char *text, std::vector<int32_t> &ids, std::vector<int32_t> &stress) {
        try {
            dizione::Phonemized p = phonemizer->phonemize(text);
            ids.assign(p.ids.begin(), p.ids.end());
            stress.assign(p.stress.begin(), p.stress.end());
            return true;
        } catch (const std::exception &e) {
            fprintf(stderr, "starchy: cannot phonemize \"%s\": %s\n", text, e.what());
            return false;
        }
    }

    // One sentence; split at clauses once when it is too long for one pass.
    bool say(char *text, int depth, std::vector<int32_t> ids, std::vector<int32_t> stress) {
        tv_options opt = {};
        opt.speed = speed;
        opt.max_frames = 3000;
        opt.on_audio = on_audio;
        opt.audio_user = &stream;
        stream.rs.reset();
        stream.trim.reset(stream.rate);
        tv_result r = {};
        int rc = (int)ids.size() > 512 ? TV_TOO_LONG
                                       : tv_synthesize(&model, ids.data(), stress.data(), (int)ids.size(), voice, &opt, &r);
        if (rc == 0) {
            free(r.durations);
            if (stream.rate == 16000) {
                stream.pcm.clear();
                stream.rs.push(nullptr, 0, stream.pcm, true);
                stream.send();
            }
            stream.out.clear();
            stream.trim.end(stream.out);
            if (!write_pcm(stream.out.data(), stream.out.size())) stream.ok = false;
            return stream.ok;
        }
        if (rc == TV_TOO_LONG && depth == 0) {
            char *parts[64];
            int k = tv_split_clauses(text, parts, 64);
            if (k > 1) {
                for (int i = 0; i < k; i++) {
                    std::vector<int32_t> ci, cs;
                    if (phonemize(parts[i], ci, cs) && !say(parts[i], 1, ci, cs)) return false;
                }
                return true;
            }
        }
        fprintf(stderr, "starchy: synthesis failed (%d): %s\n", rc, text);
        return true;
    }
};

std::string_view blob(const tv_file &f, const char *name) {
    const tv_entry *e = tv_file_find(&f, name);
    return e ? std::string_view(reinterpret_cast<const char *>(f.base + e->offset), e->nbytes) : std::string_view();
}

} // namespace

int main(int argc, char **argv) {
    const double t_start = Output::now();
    const char *model_path = "/usr/share/starchy/starchy.tvq", *phon_path = "/usr/share/starchy/phonemizer.bin";
    static Speaker sp;
    sp.stream.rate = 16000;
    int i = 1;
    for (; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model_path = argv[++i];
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) phon_path = argv[++i];
        else if (!strcmp(argv[i], "-v") && i + 1 < argc) sp.voice = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-s") && i + 1 < argc) sp.speed = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "-r") && i + 1 < argc) sp.stream.rate = atoi(argv[++i]);
        else break;
    }
    if (sp.stream.rate != 16000 && sp.stream.rate != 24000) { fprintf(stderr, "starchy: -r must be 16000 or 24000\n"); return 2; }
    if (!(sp.speed >= 0.5f && sp.speed <= 2.0f)) { fprintf(stderr, "starchy: -s must be 0.5 to 2\n"); return 2; }
    std::string text;
    if (i < argc) {
        for (; i < argc; i++) { if (!text.empty()) text += ' '; text += argv[i]; }
    } else {
        char buf[4096];
        size_t n;
        while ((n = fread(buf, 1, sizeof buf, stdin)) > 0) text.append(buf, n);
    }

    Mapped mf, pf;
    if (!mf.open(model_path)) { fprintf(stderr, "starchy: cannot open %s\n", model_path); return 1; }
    if (!pf.open(phon_path)) { fprintf(stderr, "starchy: cannot open %s\n", phon_path); return 1; }
    if (tv_model_init(&sp.model, mf.data, mf.size)) { fprintf(stderr, "starchy: %s: %s\n", model_path, sp.model.error); return 1; }
    if (sp.voice < 0 || sp.voice >= sp.model.n_voices) { fprintf(stderr, "starchy: voice must be 0..%d\n", sp.model.n_voices - 1); return 2; }
    tv_file pfile;
    if (tv_file_open(&pfile, pf.data, pf.size)) { fprintf(stderr, "starchy: %s is not a phonemizer file\n", phon_path); return 1; }
    try {
        dizione::Data data;
        data.lexicon_packed = blob(pfile, "lexicon.lxc");                  // both stay in the mapped file
        if (data.lexicon_packed.empty()) data.lexicon_view = blob(pfile, "lexicon.tsv");
        data.align = std::string(blob(pfile, "align.json"));
        data.g2p = std::string(blob(pfile, "g2p.json"));
        data.homographs = std::string(blob(pfile, "homographs.json"));
        const std::string_view q8 = blob(pfile, "g2p.q8");
        data.g2p_weights = !q8.empty() ? dizione::parse_q8(q8) : dizione::parse_npz(std::string(blob(pfile, "g2p.npz")));
        if ((data.lexicon_view.empty() && data.lexicon_packed.empty()) || data.align.empty()) { fprintf(stderr, "starchy: phonemizer data incomplete\n"); return 1; }
        sp.phonemizer = std::make_unique<dizione::Phonemizer>(std::move(data));
    } catch (const std::exception &e) {
        fprintf(stderr, "starchy: phonemizer: %s\n", e.what());
        return 1;
    }

    std::vector<char> buf(text.begin(), text.end());
    buf.push_back('\0');
    buf.push_back('\0');                                // room for tv_finish_text's mark
    tv_finish_text(buf.data());
    std::vector<char *> parts(256);
    int k = tv_split_sentences(buf.data(), parts.data(), (int)parts.size());
    if (!g_out.start(sp.stream.rate)) { fprintf(stderr, "starchy: cannot start the writer\n"); return 1; }
    // Phonemize everything first: the phoneme counts drive when playback may start.
    std::vector<std::vector<int32_t>> ids(k), stress(k);
    std::vector<int> skip(k, 0);
    for (int s = 0; s < k; s++) skip[s] = !sp.phonemize(parts[s], ids[s], stress[s]);

    // Each sentence computes for a while before its first audio. Playback is held until the
    // audio already queued outlasts every remaining sentence's wait to within STALL seconds,
    // judged by the rates measured so far (per phoneme: time to first audio, total time,
    // seconds of audio); or until 8 s are queued. STALL trades a slightly longer pause for an
    // earlier start; the writer's silence padding covers it and any misjudgment.
    const double STALL = 0.5;
    double n_sum = 0, first_sum = 0, total_sum = 0, audio_sum = 0;
    const bool timing = getenv("STARCHY_TIMING") != nullptr;
    if (timing) fprintf(stderr, "starchy: ready after %.2f s\n", Output::now() - t_start);
    bool ok = true;
    for (int s = 0; s < k && ok; s++) {
        if (skip[s]) continue;
        const double before = g_out.queued_seconds(), t0 = Output::now();
        sp.stream.t_first = 0;
        ok = sp.say(parts[s], 0, ids[s], stress[s]);
        const double t1 = Output::now();
        n_sum += (double)ids[s].size();
        first_sum += (sp.stream.t_first ? sp.stream.t_first : t1) - t0;
        total_sum += t1 - t0;
        audio_sum += g_out.queued_seconds() - before;
        if (timing)
            fprintf(stderr, "starchy: %3zu phonemes  first audio %5.2f s  done %5.2f s  audio %5.2f s  queued %5.2f s%s\n",
                    ids[s].size(), (sp.stream.t_first ? sp.stream.t_first : t1) - t0, t1 - t0,
                    g_out.queued_seconds() - before, g_out.queued_seconds(), g_out.held ? "  (held)" : "");
        if (!g_out.held) continue;
        const double first = first_sum / n_sum, total = total_sum / n_sum, audio = audio_sum / n_sum;
        double avail = g_out.queued_seconds(), elapsed = 0;
        bool enough = true;
        for (int j = s + 1; j < k && enough; j++) {
            if (skip[j]) continue;
            const double n = (double)ids[j].size();
            if (avail + STALL < elapsed + first * n + 0.2) enough = false;
            elapsed += total * n;
            avail += audio * n;
        }
        if (enough || g_out.queued_seconds() >= 8.0) g_out.release();
    }
    return g_out.finish() && ok ? 0 : 1;
}
