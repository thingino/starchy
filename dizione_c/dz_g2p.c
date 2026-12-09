// The unknown-word model: letters -> CMUdict phonemes with stress, in one forward pass
// (g2p.cpp of the C++ port, and parse_q8 of its data.cpp). Same arithmetic in the same order,
// float for float: the gate compares its predictions.
//
// The weights are read from g2p.q8 (int8 matrices, one scale per row). The C++ port turns them
// into float when it starts; here that waits for the first unknown word, which most texts
// never have (1.8 MB and the time to fill it).
#include "dz_internal.h"
#include <math.h>
#include <stdio.h>

typedef struct {
    const char *name;
    size_t shape[4];
    size_t ndim, count;
    int kind;                   // 0: float32; 1: float32 scale per row, then int8
    const uint8_t *data;        // where the values start in the file (kind 1: the scales)
    float *values;
} Tensor;

struct dz_g2p {
    dz_arena *arena;
    Str letters;
    const char **symbols;
    long n_symbols;
    long slots, layers, hidden;
    Tensor *tensors;
    long n_tensors;
    bool loaded;
    // predictions already made (bounded), for unknown words that repeat
    dz_arena cache_arena;
    dz_map cache;               // spelling -> Symbols *
};

static uint32_t u32_at(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }

static float f32_at(const uint8_t *p) {
    const uint32_t bits = u32_at(p);
    float value;
    memcpy(&value, &bits, 4);
    return value;
}

// "G2Q1", u32 count; per tensor u8 name length, name, u8 ndim, u32 dims, u8 kind, values.
static void parse_q8(dz_g2p *model, const uint8_t *bytes, size_t size) {
    size_t at = 0;
#define NEED(n) \
    do { \
        if (at + (n) > size) dz_throw(DZ_VALUE_ERROR, "g2p.q8: truncated"); \
    } while (0)
    NEED(4);
    if (memcmp(bytes, "G2Q1", 4) != 0) dz_throw(DZ_VALUE_ERROR, "g2p.q8: not a quantized g2p file");
    at = 4;
    NEED(4);
    const uint32_t count = u32_at(bytes + at);
    at += 4;
    struct { Tensor *p; long n, cap; } tensors = {0};
    for (uint32_t t = 0; t < count; t++) {
        Tensor tensor = {0};
        NEED(1);
        const uint8_t name_length = bytes[at++];
        NEED(name_length);
        char *name = dz_arena_alloc(model->arena, (size_t)name_length + 1);
        memcpy(name, bytes + at, name_length);
        tensor.name = name;
        at += name_length;
        NEED(1);
        tensor.ndim = bytes[at++];
        size_t total = 1;
        for (size_t i = 0; i < tensor.ndim; i++) {
            NEED(4);
            const size_t dim = u32_at(bytes + at);
            at += 4;
            if (i < 4) tensor.shape[i] = dim;
            total *= dim;
        }
        NEED(1);
        tensor.kind = bytes[at++];
        tensor.count = total;
        tensor.data = bytes + at;
        if (tensor.kind == 0) {
            if (total > (size - at) / 4) dz_throw(DZ_VALUE_ERROR, "g2p.q8: truncated");
            at += 4 * total;
        } else if (tensor.kind == 1 && tensor.ndim == 2) {
            if (tensor.shape[0] > (size - at) / 4) dz_throw(DZ_VALUE_ERROR, "g2p.q8: truncated");
            at += 4 * tensor.shape[0];
            NEED(total);
            at += total;
        } else {
            dz_throw(DZ_VALUE_ERROR, "g2p.q8: unknown tensor kind");
        }
        long same = -1;                                 // of two tensors with one name the later one is used
        for (long k = 0; k < tensors.n; k++) {
            if (strcmp(tensors.p[k].name, tensor.name) == 0) same = k;
        }
        if (same >= 0) tensors.p[same] = tensor;
        else VPUSH(tensors, tensor);
    }
#undef NEED
    model->tensors = dz_arena_alloc(model->arena, (size_t)(tensors.n + 1) * sizeof(Tensor));
    memcpy(model->tensors, tensors.p, (size_t)tensors.n * sizeof(Tensor));
    model->n_tensors = tensors.n;
}

static void load(dz_g2p *model) {
    for (long t = 0; t < model->n_tensors; t++) {
        Tensor *tensor = &model->tensors[t];
        tensor->values = dz_arena_alloc(model->arena, (tensor->count + 1) * sizeof(float));
        if (tensor->kind == 0) {
            for (size_t i = 0; i < tensor->count; i++) tensor->values[i] = f32_at(tensor->data + 4 * i);
        } else {
            const size_t rows = tensor->shape[0], cols = tensor->shape[1];
            const int8_t *q = (const int8_t *)(tensor->data + 4 * rows);
            for (size_t r = 0; r < rows; r++) {
                const float scale = f32_at(tensor->data + 4 * r);
                for (size_t c = 0; c < cols; c++) tensor->values[r * cols + c] = (float)q[r * cols + c] * scale;
            }
        }
    }
    model->loaded = true;
}

// The tensor called `name`; a 0 in `shape` stands for any size.
static const Tensor *tensor(const dz_g2p *model, const char *name, size_t ndim, size_t d0, size_t d1) {
    const Tensor *value = NULL;
    for (long t = 0; t < model->n_tensors; t++) {
        if (strcmp(model->tensors[t].name, name) == 0) value = &model->tensors[t];
    }
    if (!value) dz_throw(DZ_KEY_ERROR, "%s", name);
    const size_t shape[2] = {d0, d1};
    bool fits = value->ndim == ndim;
    for (size_t k = 0; fits && k < ndim; k++) fits = shape[k] == 0 || shape[k] == value->shape[k];
    if (!fits) dz_throw(DZ_VALUE_ERROR, "unknown-word model: tensor %s has an unexpected shape", name);
    return value;
}

static const float *weights(const dz_g2p *model, const char *prefix, long layer, bool reverse) {
    char name[64];
    snprintf(name, sizeof name, "%sl%ld%s", prefix, layer, reverse ? "_reverse" : "");
    for (long t = 0; t < model->n_tensors; t++) {
        if (strcmp(model->tensors[t].name, name) == 0) return model->tensors[t].values;
    }
    dz_throw(DZ_KEY_ERROR, "%s", name);
}

dz_g2p *g2p_new(dz_arena *arena, const JsonValue *settings, const uint8_t *q8, size_t q8_size) {
    dz_g2p *model = dz_arena_alloc(arena, sizeof(dz_g2p));
    model->arena = arena;
    parse_q8(model, q8, q8_size);
    const JsonValue *letters = json_at(settings, "letters");
    model->letters = dz_dup(arena, dz_decode(letters->string ? letters->string : "", letters->string_size));
    const JsonValue *symbols = json_at(settings, "symbols");
    model->n_symbols = symbols->items ? symbols->count : 0;
    model->symbols = dz_arena_alloc(arena, (size_t)(model->n_symbols + 1) * sizeof(char *));
    for (long k = 0; k < model->n_symbols; k++) {
        const char *text = symbols->items[k]->string ? symbols->items[k]->string : "";
        char *copy = dz_arena_alloc(arena, strlen(text) + 1);
        strcpy(copy, text);
        model->symbols[k] = copy;
    }
    model->slots = (long)json_at(settings, "slots")->integer;
    model->layers = (long)json_at(settings, "layers")->integer;
    model->hidden = (long)json_at(settings, "hidden")->integer;
    if (json_at(settings, "convs")->integer != 0) {
        dz_throw(DZ_VALUE_ERROR, "this build reads unknown-word models without convolution blocks only");
    }
    if (model->slots < 1 || model->layers < 1 || model->hidden < 1) dz_throw(DZ_VALUE_ERROR, "g2p.json: bad settings");
    // Every tensor is checked once here, so the forward pass can index freely.
    const size_t hidden = (size_t)model->hidden;
    const size_t width = tensor(model, "embed__weight", 2, (size_t)model->letters.n + 1, 0)->shape[1];
    tensor(model, "slot", 2, (size_t)model->slots, width);
    size_t input = width;
    for (long layer = 0; layer < model->layers; layer++) {
        for (int reverse = 0; reverse < 2; reverse++) {
            char name[64];
            snprintf(name, sizeof name, "gru__weight_ih_l%ld%s", layer, reverse ? "_reverse" : "");
            tensor(model, name, 2, 3 * hidden, input);
            snprintf(name, sizeof name, "gru__weight_hh_l%ld%s", layer, reverse ? "_reverse" : "");
            tensor(model, name, 2, 3 * hidden, hidden);
            snprintf(name, sizeof name, "gru__bias_ih_l%ld%s", layer, reverse ? "_reverse" : "");
            tensor(model, name, 1, 3 * hidden, 0);
            snprintf(name, sizeof name, "gru__bias_hh_l%ld%s", layer, reverse ? "_reverse" : "");
            tensor(model, name, 1, 3 * hidden, 0);
        }
        input = 2 * hidden;
    }
    tensor(model, "out__weight", 2, (size_t)model->n_symbols + 1, 2 * hidden);
    tensor(model, "out__bias", 1, (size_t)model->n_symbols + 1, 0);
    return model;
}

// The number of a letter (from 1), 0 when the model does not know it. Of a letter listed
// twice the later place counts.
static int letter_id(const dz_g2p *model, c32 c) {
    for (long k = model->letters.n - 1; k >= 0; k--) {
        if (model->letters.p[k] == c) return (int)k + 1;
    }
    return 0;
}

Str g2p_spellable(const dz_g2p *model, Str word) {
    StrBuf kept = {0};
    const Str plain = uni_nfkd(py_lower(word));
    for (long k = 0; k < plain.n; k++) {
        if (letter_id(model, plain.p[k]) != 0) sb_put(&kept, plain.p[k]);
    }
    return py_strip_chars(sb_str(&kept), L("'"));
}

// A dot product summed in eight lanes, so that the order of the additions is
// fixed whatever the compiler does with the loop.
static float dot(const float *a, const float *b, size_t size) {
    float l0 = 0, l1 = 0, l2 = 0, l3 = 0, l4 = 0, l5 = 0, l6 = 0, l7 = 0;
    size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        l0 += a[i] * b[i];
        l1 += a[i + 1] * b[i + 1];
        l2 += a[i + 2] * b[i + 2];
        l3 += a[i + 3] * b[i + 3];
        l4 += a[i + 4] * b[i + 4];
        l5 += a[i + 5] * b[i + 5];
        l6 += a[i + 6] * b[i + 6];
        l7 += a[i + 7] * b[i + 7];
    }
    float rest = 0;
    for (; i < size; i++) rest += a[i] * b[i];
    return ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7)) + rest;
}

static float sigmoid(float x) { return 1.0F / (1.0F + expf(-x)); }

// One direction of a GRU layer over `frames` rows of `width` values. The
// gates are in the order reset, update, new, as PyTorch stores them.
static void gru(const float *x, size_t frames, size_t width, const float *w_ih, const float *w_hh, const float *b_ih, const float *b_hh,
                bool reverse, size_t hidden, float *out, size_t stride) {
    float *inputs = dz_talloc(frames * 3 * hidden * sizeof(float));
    for (size_t g = 0; g < 3 * hidden; g++) {
        for (size_t t = 0; t < frames; t++) inputs[t * 3 * hidden + g] = dot(&x[t * width], &w_ih[g * width], width) + b_ih[g];
    }
    float *state = dz_talloc(hidden * sizeof(float));
    float *recurrent = dz_talloc(3 * hidden * sizeof(float));
    float *next = dz_talloc(hidden * sizeof(float));
    for (size_t step = 0; step < frames; step++) {
        const size_t t = reverse ? frames - 1 - step : step;
        for (size_t g = 0; g < 3 * hidden; g++) recurrent[g] = dot(&w_hh[g * hidden], state, hidden) + b_hh[g];
        const float *in = &inputs[t * 3 * hidden];
        for (size_t h = 0; h < hidden; h++) {
            const float reset = sigmoid(in[h] + recurrent[h]);
            const float update = sigmoid(in[hidden + h] + recurrent[hidden + h]);
            const float candidate = tanhf(in[2 * hidden + h] + reset * recurrent[2 * hidden + h]);
            next[h] = (1.0F - update) * candidate + update * state[h];
        }
        memcpy(state, next, hidden * sizeof(float));
        for (size_t h = 0; h < hidden; h++) out[t * stride + h] = state[h];
    }
}

static Symbols predict_spellable(dz_g2p *model, Str word) {
    if (!model->loaded) load(model);
    const size_t hidden = (size_t)model->hidden, slots = (size_t)model->slots;
    const Tensor *embed = tensor(model, "embed__weight", 2, 0, 0);
    const Tensor *slot = tensor(model, "slot", 2, 0, 0);
    size_t width = embed->shape[1];
    const size_t frames = (size_t)word.n * slots;
    float *x = dz_talloc((frames * width + 1) * sizeof(float));
    for (size_t i = 0; i < (size_t)word.n; i++) {
        const size_t id = (size_t)letter_id(model, word.p[i]);
        for (size_t s = 0; s < slots; s++) {
            for (size_t k = 0; k < width; k++) x[(i * slots + s) * width + k] = embed->values[id * width + k] + slot->values[s * width + k];
        }
    }
    for (long layer = 0; layer < model->layers; layer++) {
        float *both = dz_talloc((frames * 2 * hidden + 1) * sizeof(float));
        for (int direction = 0; direction < 2; direction++) {
            const bool reverse = direction == 1;
            gru(x, frames, width, weights(model, "gru__weight_ih_", layer, reverse), weights(model, "gru__weight_hh_", layer, reverse),
                weights(model, "gru__bias_ih_", layer, reverse), weights(model, "gru__bias_hh_", layer, reverse), reverse, hidden,
                both + (reverse ? hidden : 0), 2 * hidden);
        }
        x = both;
        width = 2 * hidden;
    }
    const float *out_weight = tensor(model, "out__weight", 2, 0, 0)->values;
    const Tensor *bias = tensor(model, "out__bias", 1, 0, 0);
    const float *out_bias = bias->values;
    const size_t labels = bias->count;
    Symbols out = {0};
    size_t previous = 0;
    float *logits = dz_talloc((labels + 1) * sizeof(float));
    for (size_t t = 0; t < frames; t++) {
        float highest = 0;
        for (size_t label = 0; label < labels; label++) {
            logits[label] = dot(&x[t * width], &out_weight[label * width], width) + out_bias[label];
            if (label == 0 || logits[label] > highest) highest = logits[label];
        }
        // The log-probabilities, as the Python code forms them before it takes the largest.
        float total = 0;
        for (size_t label = 0; label < labels; label++) {
            logits[label] -= highest;
            total += expf(logits[label]);
        }
        const float shift = logf(total);
        size_t best = 0;
        for (size_t label = 0; label < labels; label++) {
            logits[label] -= shift;
            if (logits[label] > logits[best]) best = label;
        }
        if (best != previous && best != 0) VPUSH(out, model->symbols[best - 1]);
        previous = best;
    }
    return out;
}

Symbols g2p_predict(dz_g2p *model, Str word_in) {
    const Str word = g2p_spellable(model, word_in);
    if (word.n == 0) return (Symbols){0};
    const dz_val *known = smap_find(&model->cache, word);
    if (known) {                                        // a copy: the caller may change it
        const Symbols *kept = known->p;
        Symbols copy = {dz_talloc((size_t)(kept->n + 1) * sizeof(char *)), kept->n, kept->n + 1};
        if (kept->n) memcpy(copy.p, kept->p, (size_t)kept->n * sizeof(char *));
        return copy;
    }
    const Symbols result = predict_spellable(model, word);
    if (model->cache.n >= 512) {
        dz_arena_free(&model->cache_arena);
        model->cache = (dz_map){0};
    }
    model->cache.arena = &model->cache_arena;
    Symbols *kept = dz_arena_alloc(&model->cache_arena, sizeof(Symbols));
    kept->p = dz_arena_alloc(&model->cache_arena, (size_t)(result.n + 1) * sizeof(char *));
    kept->n = result.n;
    if (result.n) memcpy(kept->p, result.p, (size_t)result.n * sizeof(char *));
    smap_at(&model->cache, word, NULL)->p = kept;
    return result;
}

void g2p_free(dz_g2p *model) {
    if (model) dz_arena_free(&model->cache_arena);
}
