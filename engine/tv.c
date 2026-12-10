// tiny-voca engine: model loading and the forward pass. Numerics follow
// esp32/tools/tvq.py (the golden model); see that file for the specification.
#include "tv.h"
#include "tv_kernels.h"
#ifdef TV_DSP_PS
#include "tv_dsp_ps.h"
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GELU_MIN (-0.16997124f)
#define VOCAB_UNK 4
#define FIRST_PHONE 17
#define FIRST_VOWEL 43

// ---------------------------------------------------------------- container
int tv_file_open(tv_file *f, const void *data, size_t size) {
    const uint8_t *p = data;
    if (size < 16 || memcmp(p, "TVQ1", 4)) return -1;
    uint32_t version, count;
    memcpy(&version, p + 4, 4);
    memcpy(&count, p + 8, 4);
    if (version != 1 || 16 + (size_t)count * sizeof(tv_entry) > size) return -1;
    f->base = p;
    f->entries = (const tv_entry *)(p + 16);
    f->count = count;
    for (uint32_t i = 0; i < count; i++)
        if ((size_t)f->entries[i].offset + f->entries[i].nbytes > size) return -1;
    return 0;
}

const tv_entry *tv_file_find(const tv_file *f, const char *name) {
    for (uint32_t i = 0; i < f->count; i++)
        if (!strncmp(f->entries[i].name, name, 64)) return &f->entries[i];
    return NULL;
}

const void *tv_file_get(const tv_file *f, const char *name, uint32_t dtype, uint32_t nelem) {
    const tv_entry *e = tv_file_find(f, name);
    static const uint32_t size[] = {4, 1, 4};
    if (!e || dtype > TV_I32 || e->dtype != dtype || e->nbytes != nelem * size[dtype]) return NULL;
    return f->base + e->offset;
}

// Sizes through the `D` (const tv_dims *) of the function using them.
#define TV_C (D->C)
#define TV_HEAD_DIM (D->head_dim)
#define TV_FF (D->ff)
#define TV_PRED (D->pred)

// ---------------------------------------------------------------- model loading
typedef struct {
    tv_model *m;
    int failed;
} loader;

static const void *get(loader *L, const char *name, uint32_t dtype, uint32_t nelem) {
    const void *p = tv_file_get(&L->m->file, name, dtype, nelem);
    if (!p && !L->failed) {
        snprintf(L->m->error, sizeof L->m->error, "missing or malformed tensor %s (%u elements)", name, (unsigned)nelem);
        L->failed = 1;
    }
    return p;
}

static const float *getf(loader *L, const char *fmt, const char *prefix, uint32_t nelem) {
    char name[96];
    snprintf(name, sizeof name, fmt, prefix);
    return get(L, name, TV_F32, nelem);
}

static float scale_of(loader *L, const char *prefix, const char *point) {
    char name[96];
    snprintf(name, sizeof name, "%s.%s.max", prefix, point);
    const float *v = get(L, name, TV_F32, 1);
    return v ? (float)((double)*v / 127.0) : 1.0f;
}

static void load_linear(loader *L, tv_linear *lin, const char *base, int N, int K, float in_scale, int chunks) {
    char name[96];
    int npad = (N + 15) / 16 * 16;
    lin->N = N, lin->K = K, lin->in_scale = in_scale, lin->chunks = 1, lin->pre = NULL;
    snprintf(name, sizeof name, "%s.wq", base);
    const tv_entry *we = tv_file_find(&L->m->file, name);
    lin->wq_owned = NULL;
    if (we && we->dtype == TV_I4 && we->nbytes == (uint32_t)npad * K / 2) {
        const uint8_t *src = L->m->file.base + we->offset;
        lin->wq_owned = malloc((size_t)npad * K);
        for (size_t i = 0; i < (size_t)npad * K / 2; i++) {
            lin->wq_owned[2 * i] = (int8_t)(src[i] << 4) >> 4;
            lin->wq_owned[2 * i + 1] = (int8_t)src[i] >> 4;
        }
        lin->wq = lin->wq_owned;
    } else {
        lin->wq = get(L, name, TV_I8, npad * K);
    }
    snprintf(name, sizeof name, "%s.ws", base); lin->ws = get(L, name, TV_F32, N);
    snprintf(name, sizeof name, "%s.b", base); lin->b = get(L, name, TV_F32, N);
    if (chunks > 1) {
        snprintf(name, sizeof name, "%s.pre", base);
        lin->pre = get(L, name, TV_I32, chunks * N);
        lin->chunks = chunks;
    }
    lin->bias = calloc(N, sizeof(float));
    if (lin->b) memcpy(lin->bias, lin->b, N * sizeof(float));
    if (!L->failed && tv_linear_prepare(lin)) {
        snprintf(L->m->error, sizeof L->m->error, "kernel preparation failed for %s", base);
        L->failed = 1;
    }
}

static float gelu(float x) { return 0.5f * x * (1.0f + erff(x * (float)M_SQRT1_2)); }

static void load_block(loader *L, tv_block *b, const char *prefix) {
    const tv_dims *D = &L->m->dims;
    char base[96];
    b->norm1_w = getf(L, "%s.norm1.weight", prefix, TV_C);
    b->norm1_b = getf(L, "%s.norm1.bias", prefix, TV_C);
    b->norm2_w = getf(L, "%s.norm2.weight", prefix, TV_C);
    b->norm2_b = getf(L, "%s.norm2.bias", prefix, TV_C);
    b->dw_w = getf(L, "%s.depthwise.weight", prefix, TV_C * TV_KERNEL);
    b->dw_b = getf(L, "%s.depthwise.bias", prefix, TV_C);
    b->dw_wt = calloc((size_t)TV_C * TV_KERNEL, sizeof(float));         // [k][C]: a tap of all channels in a row
    for (int ch = 0; b->dw_w && ch < TV_C; ch++)
        for (int k = 0; k < TV_KERNEL; k++) b->dw_wt[k * TV_C + ch] = b->dw_w[ch * TV_KERNEL + k];
    b->s_ln1 = scale_of(L, prefix, "ln1");
    b->s_q = scale_of(L, prefix, "q");
    b->s_k = scale_of(L, prefix, "k");
    b->s_v = scale_of(L, prefix, "v");
    b->s_attn = scale_of(L, prefix, "attn");
    b->s_dw = scale_of(L, prefix, "dw");
    b->s_pre = scale_of(L, prefix, "pre");
    float gmax = scale_of(L, prefix, "gelu") * 127.0f;     // undo the /127: the stored max
    char name[96];
    snprintf(name, sizeof name, "%s.gelu.max", prefix);
    const float *gm = tv_file_get(&L->m->file, name, TV_F32, 1);
    if (gm) gmax = *gm;
    b->s_gelu = (float)(((double)gmax - (double)GELU_MIN) / 255.0);
    snprintf(base, sizeof base, "%s.attention.qkv", prefix); load_linear(L, &b->qkv, base, 3 * TV_C, TV_C, b->s_ln1, 1);
    snprintf(base, sizeof base, "%s.attention.out", prefix); load_linear(L, &b->out, base, TV_C, TV_C, b->s_attn, 1);
    snprintf(base, sizeof base, "%s.expand", prefix); load_linear(L, &b->expand, base, TV_FF, TV_C, b->s_dw, 1);
    snprintf(base, sizeof base, "%s.project", prefix); load_linear(L, &b->project, base, TV_C, TV_FF, b->s_gelu, 2);
    if (L->failed) return;
    // GELU table: pre code c -> asymmetric gelu code, exactly as the golden model rounds.
    for (int c = -128; c <= 127; c++) {
        float g = gelu((float)(c < -127 ? -127 : c) * b->s_pre);
        float code = rintf((g - GELU_MIN) / b->s_gelu);
        code = code < 0 ? 0 : code > 255 ? 255 : code;
        b->gelu_lut[c + 128] = (int8_t)(code - 128);
    }
    // Attention weights depend only on the integer gap to the row's max dot product.
    double score_scale = (double)b->s_q * b->s_k / sqrt((double)TV_HEAD_DIM);
    b->softmax_n = (int)ceil(log(254.0) / score_scale) + 1;      // 127 * exp(-gap * s) < 0.5 beyond
    b->softmax_lut = malloc(b->softmax_n + 1);
    double v = 127.0, step = exp(-score_scale);             // 127 * exp(-g * s) by repeated multiplication
    for (int g = 0; g < b->softmax_n; g++, v *= step) b->softmax_lut[g] = (uint8_t)lrint(v);
    b->softmax_lut[b->softmax_n] = 0;                       // one entry for "gap too large" (tv_attn_ops.run)
    // project reads codes q standing for (q + 128) * s_gelu + GELU_MIN: fold the constant part.
    tv_linear *p = &b->project;
    for (int n = 0; n < p->N; n++) {
        long rowsum = 0;
        const int8_t *w = p->wq + (n / 16) * p->K * 16 + n % 16;
        for (int k = 0; k < p->K; k++) rowsum += w[k * 16];
        p->bias[n] = p->b[n] + p->ws[n] * (128.0f * b->s_gelu + GELU_MIN) * (float)rowsum;
    }
}

static void load_stack(loader *L, tv_stack *s, tv_block *storage, const char *name, int count) {
    const tv_dims *D = &L->m->dims;
    char prefix[96];
    s->blocks = storage;
    s->count = count;
    for (int i = 0; i < count; i++) {
        snprintf(prefix, sizeof prefix, "%s.blocks.%d", name, i);
        load_block(L, &storage[i], prefix);
    }
    s->norm_w = getf(L, "%s.norm.weight", name, TV_C);
    s->norm_b = getf(L, "%s.norm.bias", name, TV_C);
}

int tv_model_init(tv_model *m, const void *data, size_t size) {
    memset(m, 0, sizeof *m);
    tv_kernels_init();
    if (tv_file_open(&m->file, data, size)) {
        snprintf(m->error, sizeof m->error, "not a TVQ1 file");
        return -1;
    }
    loader L = {m, 0};
    const tv_dims *D = &m->dims;
    const tv_entry *te = tv_file_find(&m->file, "tokens.weight");
    const tv_entry *fe = tv_file_find(&m->file, "encoder.blocks.0.expand.ws");
    const tv_entry *pe = tv_file_find(&m->file, "duration.conv1.ws");
    if (!te || te->ndim != 2 || !fe || !pe) {
        snprintf(m->error, sizeof m->error, "cannot read the layer sizes");
        return -1;
    }
    m->dims.C = (int)te->shape[1];
    m->dims.head_dim = m->dims.C / TV_HEADS;
    m->dims.ff = (int)fe->shape[0];
    m->dims.pred = (int)pe->shape[0];
    if (TV_C > TV_C_MAX || TV_C % 32 || TV_C % TV_HEADS || TV_HEAD_DIM > TV_HEAD_DIM_MAX || TV_HEAD_DIM % 16 ||
        TV_FF % 32 || TV_PRED * 3 % 32) {
        snprintf(m->error, sizeof m->error, "unsupported layer sizes C %d FF %d pred %d", TV_C, TV_FF, TV_PRED);
        return -1;
    }
    m->tokens = get(&L, "tokens.weight", TV_F32, 76 * TV_C);
    m->stress = get(&L, "stress.weight", TV_F32, 3 * TV_C);
    const tv_entry *ve = tv_file_find(&m->file, "voices.weight");
    m->n_voices = ve ? (int)ve->shape[0] : 0;
    m->voices = get(&L, "voices.weight", TV_F32, m->n_voices * TV_C);
    m->frame_voices = get(&L, "frame_voices.weight", TV_F32, m->n_voices * TV_C);
    load_stack(&L, &m->encoder, m->block_storage, "encoder", 4);
    load_stack(&L, &m->prosody, m->block_storage + 4, "prosody_stack", 2);
    load_stack(&L, &m->acoustic, m->block_storage + 6, "acoustic_stack", 5);
    load_linear(&L, &m->dur1, "duration.conv1", TV_PRED, 3 * TV_C, scale_of(&L, "dur", "in"), 1);
    load_linear(&L, &m->dur2, "duration.conv2", TV_PRED, 3 * TV_PRED, scale_of(&L, "dur", "h1"), 1);
    m->dnorm1_w = get(&L, "duration.norm1.weight", TV_F32, TV_PRED);
    m->dnorm1_b = get(&L, "duration.norm1.bias", TV_F32, TV_PRED);
    m->dnorm2_w = get(&L, "duration.norm2.weight", TV_F32, TV_PRED);
    m->dnorm2_b = get(&L, "duration.norm2.bias", TV_F32, TV_PRED);
    m->dur_out_w = get(&L, "duration.out.weight", TV_F32, 2 * TV_PRED);
    m->dur_out_b = get(&L, "duration.out.bias", TV_F32, 2);
    m->frame_pos_w = get(&L, "frame_position.weight", TV_F32, TV_C * 3);
    m->frame_pos_b = get(&L, "frame_position.bias", TV_F32, TV_C);
    m->prosody_head_w = get(&L, "prosody_head.weight", TV_F32, 3 * TV_C);
    m->prosody_head_b = get(&L, "prosody_head.bias", TV_F32, 3);
    m->prosody_proj_w = get(&L, "prosody_projection.weight", TV_F32, TV_C * 3);
    m->prosody_proj_b = get(&L, "prosody_projection.bias", TV_F32, TV_C);
    m->s_voc = scale_of(&L, "voc", "in");
    load_linear(&L, &m->harmonic, "vocoder.harmonic", 98, TV_C, m->s_voc, 1);
    load_linear(&L, &m->noise, "vocoder.noise", 36, TV_C, m->s_voc, 1);
    return L.failed ? -1 : 0;
}

static void free_linear(tv_linear *l) {
    tv_linear_release(l);
    free(l->bias); l->bias = NULL;
    free(l->wq_owned); l->wq_owned = NULL;
}

void tv_model_free(tv_model *m) {
    for (int i = 0; i < 11; i++) {
        tv_block *b = &m->block_storage[i];
        free_linear(&b->qkv); free_linear(&b->out); free_linear(&b->expand); free_linear(&b->project);
        free(b->softmax_lut); b->softmax_lut = NULL;
        free(b->dw_wt); b->dw_wt = NULL;
    }
    free_linear(&m->dur1); free_linear(&m->dur2); free_linear(&m->harmonic); free_linear(&m->noise);
}

// ---------------------------------------------------------------- profiling
const tv_attn_ops *tv_attn_fast;
uint64_t tv_prof[TV_P_COUNT];
int tv_profile_on;
static const char *const prof_names[TV_P_COUNT] = {"matmul (int8)", "matmul epilogue", "attention pass 1 (cpu)",
    "softmax", "attention pass 2 (cpu)",
    "layernorm", "depthwise conv", "quantize", "gelu table", "rotary", "vocoder cepstrum", "vocoder stft filter",
    "vocoder sources"};
void tv_profile_reset(void) { memset(tv_prof, 0, sizeof tv_prof); tv_profile_on = 1; }   // asking for a profile starts the clock calls
void tv_profile_report(void) {
    uint64_t total = 0;
    for (int i = 0; i < TV_P_COUNT; i++) total += tv_prof[i];
    for (int i = 0; i < TV_P_COUNT; i++)
        printf("  %-22s %9.1f ms  %5.1f%%\n", prof_names[i], tv_prof[i] / 1000.0, total ? 100.0 * tv_prof[i] / total : 0.0);
    printf("  %-22s %9.1f ms\n", "(sum of the above)", total / 1000.0);
}

// ---------------------------------------------------------------- MXU2 versions of the float loops (T31)
// Each does exactly the operations of the scalar loop it stands in for, in the same order per
// element (fused where the scalar code compiles to madd.s), so the results are bit-identical.
#ifdef TV_MXU2
#include <mxu2.h>
typedef v4f32 v4f_ua __attribute__((aligned(1), may_alias));
typedef v16i8 v16b_ua __attribute__((aligned(1), may_alias));
#define FLD(p) (*(const v4f_ua *)(p))
#define FST(p, v) (*(v4f_ua *)(p) = (v))
#define SHUF(a, b, c) __builtin_mxu2_shufv((v16i8)(a), (v16i8)(b), c)
// shufv(a, b, c)[i] = (c[i] & 1 ? a : b)[c[i] >> 1]
static const v16i8 SH_ILVL = {1, 3, 5, 7, 0, 2, 4, 6, 9, 11, 13, 15, 8, 10, 12, 14};            // a0 b0 a1 b1
static const v16i8 SH_ILVH = {17, 19, 21, 23, 16, 18, 20, 22, 25, 27, 29, 31, 24, 26, 28, 30};  // a2 b2 a3 b3
static const v16i8 SH_LO = {1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14};              // a0 a1 b0 b1
static const v16i8 SH_HI = {17, 19, 21, 23, 25, 27, 29, 31, 16, 18, 20, 22, 24, 26, 28, 30};    // a2 a3 b2 b3
static const v16i8 SH_EVEN = {1, 3, 5, 7, 17, 19, 21, 23, 0, 2, 4, 6, 16, 18, 20, 22};          // a0 a2 b0 b2
static const v16i8 SH_ODD = {9, 11, 13, 15, 25, 27, 29, 31, 8, 10, 12, 14, 24, 26, 28, 30};     // a1 a3 b1 b3
static const v16i8 SH_BYTE0 = {1, 9, 17, 25, 0, 8, 16, 24, 0, 0, 0, 0, 0, 0, 0, 0};             // low bytes of a's, then b's lanes

// 16 floats -> 16 codes: tv_quant on 4 vectors, level by level.
#define QUANT16(f0, f1, f2, f3, inv, dst) do { \
    const v4f32 q_lo = {-127.0f, -127.0f, -127.0f, -127.0f}, q_hi = {127.0f, 127.0f, 127.0f, 127.0f}; \
    f0 = __builtin_mxu2_fmul_w(f0, inv); f1 = __builtin_mxu2_fmul_w(f1, inv); f2 = __builtin_mxu2_fmul_w(f2, inv); f3 = __builtin_mxu2_fmul_w(f3, inv); \
    f0 = __builtin_mxu2_fmax_w(f0, q_lo); f1 = __builtin_mxu2_fmax_w(f1, q_lo); f2 = __builtin_mxu2_fmax_w(f2, q_lo); f3 = __builtin_mxu2_fmax_w(f3, q_lo); \
    f0 = __builtin_mxu2_fmin_w(f0, q_hi); f1 = __builtin_mxu2_fmin_w(f1, q_hi); f2 = __builtin_mxu2_fmin_w(f2, q_hi); f3 = __builtin_mxu2_fmin_w(f3, q_hi); \
    v4i32 q_0 = __builtin_mxu2_vcvtsws(f0), q_1 = __builtin_mxu2_vcvtsws(f1), q_2 = __builtin_mxu2_vcvtsws(f2), q_3 = __builtin_mxu2_vcvtsws(f3); \
    v16i8 q_a = SHUF(q_0, q_1, pk), q_b = SHUF(q_2, q_3, pk); \
    *(v16b_ua *)(dst) = SHUF(q_a, q_b, lo64); \
} while (0)

static TV_KERNEL_FN void quantize_mxu2(const float *x, int n, float inv_, int8_t *q) {       // n % 16 == 0
    const v16i8 pk = SH_BYTE0, lo64 = SH_LO;
    const v4f32 inv = __builtin_mxu2_mffpu_w(inv_);
    for (int i = 0; i < n; i += 16) {
        v4f32 f0 = FLD(x + i), f1 = FLD(x + i + 4), f2 = FLD(x + i + 8), f3 = FLD(x + i + 12);
        QUANT16(f0, f1, f2, f3, inv, q + i);
    }
}

// 4 rows side by side, one row per lane: element i of the 4 rows as a vector (4 elements per step).
#define LN_COLUMNS(i) \
    v4f32 r0 = FLD(x + (i)), r1 = FLD(x + stride + (i)), r2 = FLD(x + 2 * stride + (i)), r3 = FLD(x + 3 * stride + (i)); \
    v4f32 u0 = (v4f32)SHUF(r0, r1, il), u1 = (v4f32)SHUF(r0, r1, ih), u2 = (v4f32)SHUF(r2, r3, il), u3 = (v4f32)SHUF(r2, r3, ih); \
    v4f32 c0 = (v4f32)SHUF(u0, u2, lo), c1 = (v4f32)SHUF(u0, u2, hi), c2 = (v4f32)SHUF(u1, u3, lo), c3 = (v4f32)SHUF(u1, u3, hi)

// sum[j] = x[j][0] + x[j][1] + ... in this order, for 4 rows (the order is the result).
static TV_KERNEL_FN void ln_sum4_mxu2(const float *x, size_t stride, int C, float *sum) {
    const v16i8 il = SH_ILVL, ih = SH_ILVH, lo = SH_LO, hi = SH_HI;
    v4f32 acc = (v4f32)__builtin_mxu2_mfcpu_w(0);     // a {0.0f, ...} literal is miscompiled (register left unset)
    for (int i = 0; i < C; i += 4) {
        LN_COLUMNS(i);
        acc = __builtin_mxu2_fadd_w(acc, c0); acc = __builtin_mxu2_fadd_w(acc, c1);
        acc = __builtin_mxu2_fadd_w(acc, c2); acc = __builtin_mxu2_fadd_w(acc, c3);
    }
    FST(sum, acc);
}

// var[j] = sum over i, in order, of (x[j][i] - mean[j])^2 accumulated with fused multiply-add.
static TV_KERNEL_FN void ln_var4_mxu2(const float *x, size_t stride, int C, const float *mean, float *var) {
    const v16i8 il = SH_ILVL, ih = SH_ILVH, lo = SH_LO, hi = SH_HI;
    const v4f32 m = FLD(mean);
    v4f32 acc = (v4f32)__builtin_mxu2_mfcpu_w(0);     // a {0.0f, ...} literal is miscompiled (register left unset)
    for (int i = 0; i < C; i += 4) {
        LN_COLUMNS(i);
        c0 = __builtin_mxu2_fsub_w(c0, m); c1 = __builtin_mxu2_fsub_w(c1, m); c2 = __builtin_mxu2_fsub_w(c2, m); c3 = __builtin_mxu2_fsub_w(c3, m);
        acc = __builtin_mxu2_fmadd_w(acc, c0, c0); acc = __builtin_mxu2_fmadd_w(acc, c1, c1);
        acc = __builtin_mxu2_fmadd_w(acc, c2, c2); acc = __builtin_mxu2_fmadd_w(acc, c3, c3);
    }
    FST(var, acc);
}

// y = (x - mean) * inv * w + b for `rows` rows (C % 16 == 0); to float, or with qinv to int8 codes.
#define LN_OUT16(i) \
    v4f32 f0 = FLD(xr + (i)), f1 = FLD(xr + (i) + 4), f2 = FLD(xr + (i) + 8), f3 = FLD(xr + (i) + 12); \
    f0 = __builtin_mxu2_fsub_w(f0, m); f1 = __builtin_mxu2_fsub_w(f1, m); f2 = __builtin_mxu2_fsub_w(f2, m); f3 = __builtin_mxu2_fsub_w(f3, m); \
    f0 = __builtin_mxu2_fmul_w(f0, s); f1 = __builtin_mxu2_fmul_w(f1, s); f2 = __builtin_mxu2_fmul_w(f2, s); f3 = __builtin_mxu2_fmul_w(f3, s); \
    f0 = __builtin_mxu2_fmadd_w(FLD(b + (i)), f0, FLD(w + (i))); f1 = __builtin_mxu2_fmadd_w(FLD(b + (i) + 4), f1, FLD(w + (i) + 4)); \
    f2 = __builtin_mxu2_fmadd_w(FLD(b + (i) + 8), f2, FLD(w + (i) + 8)); f3 = __builtin_mxu2_fmadd_w(FLD(b + (i) + 12), f3, FLD(w + (i) + 12))

static TV_KERNEL_FN void ln_out_mxu2(const float *x, int rows, int C, const float *mean, const float *inv, const float *w, const float *b, float *y) {
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * C;
        float *yr = y + (size_t)r * C;
        const v4f32 m = __builtin_mxu2_mffpu_w(mean[r]), s = __builtin_mxu2_mffpu_w(inv[r]);
        for (int i = 0; i < C; i += 16) {
            LN_OUT16(i);
            FST(yr + i, f0); FST(yr + i + 4, f1); FST(yr + i + 8, f2); FST(yr + i + 12, f3);
        }
    }
}

static TV_KERNEL_FN void ln_outq_mxu2(const float *x, int rows, int C, const float *mean, const float *inv, const float *w, const float *b, float qinv_,
                                      int8_t *q) {
    const v16i8 pk = SH_BYTE0, lo64 = SH_LO;
    const v4f32 qinv = __builtin_mxu2_mffpu_w(qinv_);
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * C;
        int8_t *qr = q + (size_t)r * C;
        const v4f32 m = __builtin_mxu2_mffpu_w(mean[r]), s = __builtin_mxu2_mffpu_w(inv[r]);
        for (int i = 0; i < C; i += 16) {
            LN_OUT16(i);
            QUANT16(f0, f1, f2, f3, qinv, qr + i);
        }
    }
}

// Depthwise conv row with all TV_KERNEL taps in range, then tv_quant: 16 channels at a time,
// v = bias, then v += w[k] * x[k] (fused) for k = 0 .. 6. x: the row 3 positions back; wt: [k][C].
static TV_KERNEL_FN void dw_row_mxu2(const float *x, size_t stride, int C, const float *wt, const float *bias, float inv_, int8_t *q) {
    const v16i8 pk = SH_BYTE0, lo64 = SH_LO;
    const v4f32 inv = __builtin_mxu2_mffpu_w(inv_);
    for (int i = 0; i < C; i += 16) {
        v4f32 f0 = FLD(bias + i), f1 = FLD(bias + i + 4), f2 = FLD(bias + i + 8), f3 = FLD(bias + i + 12);
        const float *xk = x + i, *wk = wt + i;
        for (int k = 0; k < TV_KERNEL; k++, xk += stride, wk += C) {
            f0 = __builtin_mxu2_fmadd_w(f0, FLD(wk), FLD(xk)); f1 = __builtin_mxu2_fmadd_w(f1, FLD(wk + 4), FLD(xk + 4));
            f2 = __builtin_mxu2_fmadd_w(f2, FLD(wk + 8), FLD(xk + 8)); f3 = __builtin_mxu2_fmadd_w(f3, FLD(wk + 12), FLD(xk + 12));
        }
        QUANT16(f0, f1, f2, f3, inv, q + i);
    }
}

// Rotary on `n` consecutive (even, odd) pairs of z with n cos/sin values (n % 4 == 0):
// z[2i] = a * cs - b * sn, z[2i+1] = a * sn + b * cs, each as one product then a fused multiply-add.
static TV_KERNEL_FN void rotary_mxu2(float *z, const float *cs, const float *sn, int n) {
    const v16i8 ev = SH_EVEN, od = SH_ODD, il = SH_ILVL, ih = SH_ILVH;
    const v16i8 sign = (v16i8)__builtin_mxu2_mfcpu_w(INT32_MIN);
    for (int i = 0; i < n; i += 4) {
        v4f32 z0 = FLD(z + 2 * i), z1 = FLD(z + 2 * i + 4), c = FLD(cs + i), s = FLD(sn + i);
        v4f32 a = (v4f32)SHUF(z0, z1, ev), b = (v4f32)SHUF(z0, z1, od);
        v4f32 bs = __builtin_mxu2_fmul_w(b, s), bc = __builtin_mxu2_fmul_w(b, c);
        bs = (v4f32)__builtin_mxu2_xorv((v16i8)bs, sign);                 // a * cs - bs = a * cs + (-bs)
        v4f32 e = __builtin_mxu2_fmadd_w(bs, a, c), o = __builtin_mxu2_fmadd_w(bc, a, s);
        FST(z + 2 * i, (v4f32)SHUF(e, o, il)); FST(z + 2 * i + 4, (v4f32)SHUF(e, o, ih));
    }
}
#endif

// ---------------------------------------------------------------- ops
typedef struct {
    const tv_options *opt;
    long saturations;
    const tv_dims *dims;
    float *rot_cos, *rot_sin;       // rotary tables for positions 0 .. rot_rows-1, shared by the stacks of a call
    int rot_rows;
} ctx;

static void dbg(ctx *c, const char *name, int dtype, const void *data, int rows, int cols) {
    if (c->opt->debug) c->opt->debug(c->opt->debug_user, name, dtype, data, rows, cols);
}

#define xmalloc tv_alloc


static void quantize(const float *x, int n, float scale, int8_t *q) {
    uint64_t t0 = tv_prof_time();
    const float inv = 1.0f / scale;
    int i = 0;
#ifdef TV_MXU2
    quantize_mxu2(x, n & ~15, inv, q);
    i = n & ~15;
#elif defined(TV_DSP_PS)
    if (tv_paired_single()) {
        if ((uintptr_t)x & 7) q[0] = tv_quant(x[0], inv), i = 1;
        tv_ps_quantize(x + i, (n - i) & ~1, inv, q + i);
        i += (n - i) & ~1;
    }
#endif
    for (; i < n; i++) q[i] = tv_quant(x[i], inv);
    tv_prof[TV_P_QUANT] += tv_prof_time() - t0;
}

// y = dequantized matmul + bias (float output).
static void linear_f(ctx *c, const tv_linear *L, const int8_t *x, int T, int32_t *acc, float *y) {
    (void)acc;
    tv_epilogue e = {TV_EPI_STORE, 0, NULL};
    TV_PROF(TV_P_MATMUL, c->saturations += tv_linear_run(L, x, T, y, &e));
}

// residual[t][n] += linear output
static void linear_add(ctx *c, const tv_linear *L, const int8_t *x, int T, float *residual) {
    tv_epilogue e = {TV_EPI_ADD, 0, NULL};
    TV_PROF(TV_P_MATMUL, c->saturations += tv_linear_run(L, x, T, residual, &e));
}

// out = lut[quantized linear output] (int8)
static void linear_q8(ctx *c, const tv_linear *L, const int8_t *x, int T, int8_t *out, float scale, const int8_t *lut) {
    tv_epilogue e = {TV_EPI_Q8, 1.0f / scale, lut};
    TV_PROF(TV_P_MATMUL, c->saturations += tv_linear_run(L, x, T, out, &e));
}

// LayerNorm straight to int8 codes (same arithmetic as layer_norm followed by quantize).
static void layer_norm_q8(const float *x, int T, int C, const float *w, const float *b, float scale, int8_t *q) {
    uint64_t t0 = tv_prof_time();
    const float qinv = 1.0f / scale;
    int t = 0;
#ifdef TV_MXU2
    for (; C % 16 == 0 && t + 4 <= T; t += 4) {
        const float *xt = x + (size_t)t * C;
        float mean[4] __attribute__((aligned(16))), var[4] __attribute__((aligned(16))), inv[4];
        ln_sum4_mxu2(xt, C, C, mean);
        for (int j = 0; j < 4; j++) mean[j] /= C;
        ln_var4_mxu2(xt, C, C, mean, var);
        for (int j = 0; j < 4; j++) inv[j] = 1.0f / sqrtf(var[j] / C + 1e-5f);
        ln_outq_mxu2(xt, 4, C, mean, inv, w, b, qinv, q + (size_t)t * C);
    }
#elif defined(TV_DSP_PS)
    if (tv_paired_single() && C % 2 == 0 && !(((uintptr_t)x | (uintptr_t)w | (uintptr_t)b) & 7))
        for (; t + 4 <= T; t += 4) tv_ps_layer_norm4(x + (size_t)t * C, C, w, b, qinv, NULL, q + (size_t)t * C);
#endif
    for (; t < T; t++) {
        const float *xt = x + (size_t)t * C;
        int8_t *qt = q + (size_t)t * C;
        float mean = 0, var = 0;
        for (int i = 0; i < C; i++) mean += xt[i];
        mean /= C;
        for (int i = 0; i < C; i++) var += (xt[i] - mean) * (xt[i] - mean);
        float inv = 1.0f / sqrtf(var / C + 1e-5f);
        for (int i = 0; i < C; i++) {
            float y = (xt[i] - mean) * inv * w[i] + b[i];
            qt[i] = tv_quant(y, qinv);
        }
    }
    tv_prof[TV_P_NORM] += tv_prof_time() - t0;
}

static void layer_norm(const float *x, int T, int C, const float *w, const float *b, float *y) {
    uint64_t t0 = tv_prof_time();
    int t = 0;
#ifdef TV_MXU2
    for (; C % 16 == 0 && t + 4 <= T; t += 4) {
        const float *xt = x + (size_t)t * C;
        float mean[4] __attribute__((aligned(16))), var[4] __attribute__((aligned(16))), inv[4];
        ln_sum4_mxu2(xt, C, C, mean);
        for (int j = 0; j < 4; j++) mean[j] /= C;
        ln_var4_mxu2(xt, C, C, mean, var);
        for (int j = 0; j < 4; j++) inv[j] = 1.0f / sqrtf(var[j] / C + 1e-5f);
        ln_out_mxu2(xt, 4, C, mean, inv, w, b, y + (size_t)t * C);
    }
#elif defined(TV_DSP_PS)
    if (tv_paired_single() && C % 2 == 0 && !(((uintptr_t)x | (uintptr_t)w | (uintptr_t)b | (uintptr_t)y) & 7))
        for (; t + 4 <= T; t += 4) tv_ps_layer_norm4(x + (size_t)t * C, C, w, b, 0, y + (size_t)t * C, NULL);
#endif
    for (; t < T; t++) {
        const float *xt = x + (size_t)t * C;
        float *yt = y + (size_t)t * C;
        float mean = 0, var = 0;
        for (int i = 0; i < C; i++) mean += xt[i];
        mean /= C;
        for (int i = 0; i < C; i++) var += (xt[i] - mean) * (xt[i] - mean);
        float inv = 1.0f / sqrtf(var / C + 1e-5f);
        for (int i = 0; i < C; i++) yt[i] = (xt[i] - mean) * inv * w[i] + b[i];
    }
    tv_prof[TV_P_NORM] += tv_prof_time() - t0;
}

static void windows3(const float *x, int T, int C, float *y) {
    for (int t = 0; t < T; t++)
        for (int j = 0; j < 3; j++) {
            int s = t + j - 1;
            float *dst = y + (size_t)t * 3 * C + j * C;
            if (s < 0 || s >= T) memset(dst, 0, C * sizeof(float));
            else memcpy(dst, x + (size_t)s * C, C * sizeof(float));
        }
}

// Rotary tables for positions t0 .. t0+rows-1.
static void rotary_rows(const tv_dims *D, int t0, int rows, float *cos_t, float *sin_t) {
    const int half = TV_HEAD_DIM / 2;
    for (int i = 0; i < half; i++) {
        float inv = 1.0f / powf(10000.0f, (float)(2 * i) / (float)TV_HEAD_DIM);
        for (int t = 0; t < rows; t++) {
            float a = (float)(t0 + t) * inv;
            cos_t[t * half + i] = cosf(a);
            sin_t[t * half + i] = sinf(a);
        }
    }
}

// ---------------------------------------------------------------- tiled transformer stack
// Each block runs over row tiles of TV_TILE positions. Only the residual stream (the caller's
// buffer) and the int8 queries, keys (per head) and values (per head, transposed) span the whole
// utterance: about 0.6 KB per position here plus the residual, instead of ~10 KB untiled.
#define TV_TILE 64
#define TV_KCH 128                  // keys per chunk: 6 KB of keys and 6 KB of values stay in cache

typedef struct {                    // a debug tensor assembled from tiles (debug runs only)
    uint8_t *data;
} dbg_buf;

static void dbg_tile(ctx *c, dbg_buf *d, const char *name, int dtype, const void *tile, int row0, int rows, int cols, int T) {
    if (!c->opt->debug) return;
    int es = dtype == TV_I8 ? 1 : 4;
    if (!d->data) d->data = xmalloc((size_t)T * cols * es);
    memcpy(d->data + (size_t)row0 * cols * es, tile, (size_t)rows * cols * es);
    if (row0 + rows == T) {
        dbg(c, name, dtype, d->data, T, cols);
        tv_free(d->data);
        d->data = NULL;
    }
}

typedef struct {
    int T, nchunks;                 // nchunks = ceil(T / TV_KCH)
    int8_t *q8;                     // [T][192]
    int8_t *kh;                     // [heads][T][48]
    int8_t *vt;                     // [heads][nchunks][48][TV_KCH] values, transposed per key chunk
    void *attn;                     // backend attention state (keys and values in its layout), or NULL
    int fill_kv;                    // kh and vt are filled: generic attention, or a debug run
    int32_t *vacc[2];               // [TV_TILE][48] per core: weighted value sums of one head
    const float *cos_t, *sin_t;     // [T][24] rotary tables (whole utterance), owned by the ctx
    float *h, *qkv, *y, *ln2;       // tile buffers
    int8_t *i8, *g8;                // tile int8 buffers (matmul input / expand output)
    int32_t *acc;
    dbg_buf d_ln1, d_attn, d_dw, d_pre, d_gelu;
    const tv_dims *dims;
} scratch;

// Rotary tables for T positions: rows already computed for a shorter stack are kept (a row
// depends on its position only), so the three stacks of an utterance compute each row once.
static void rotary_tables(ctx *c, int T) {
    const tv_dims *D = c->dims;
    const int half = TV_HEAD_DIM / 2;
    if (T <= c->rot_rows) return;
    float *cs = xmalloc((size_t)T * half * sizeof(float)), *sn = xmalloc((size_t)T * half * sizeof(float));
    if (c->rot_rows) {
        memcpy(cs, c->rot_cos, (size_t)c->rot_rows * half * sizeof(float));
        memcpy(sn, c->rot_sin, (size_t)c->rot_rows * half * sizeof(float));
        tv_free(c->rot_cos); tv_free(c->rot_sin);
    }
    TV_PROF(TV_P_ROPE, rotary_rows(D, c->rot_rows, T - c->rot_rows, cs + (size_t)c->rot_rows * half, sn + (size_t)c->rot_rows * half));
    c->rot_cos = cs, c->rot_sin = sn, c->rot_rows = T;
}

static void scratch_alloc(scratch *s, ctx *c, int T) {
    const tv_dims *D = c->dims;
    memset(s, 0, sizeof *s);
    s->dims = D;
    s->T = T;
    s->nchunks = (T + TV_KCH - 1) / TV_KCH;
    size_t vsize = (size_t)TV_HEADS * s->nchunks * TV_HEAD_DIM * TV_KCH;
    s->attn = tv_attn_fast ? tv_attn_fast->create(T, TV_HEADS, TV_HEAD_DIM) : NULL;
    s->q8 = xmalloc((size_t)T * TV_C);
    s->kh = xmalloc((size_t)TV_HEADS * T * TV_HEAD_DIM);
    s->vt = xmalloc(vsize);
    memset(s->vt, 0, vsize);                                            // keys past T stay 0
    for (int i = 0; i < 2; i++) s->vacc[i] = xmalloc((size_t)TV_TILE * TV_HEAD_DIM * sizeof(int32_t));
    s->h = xmalloc((size_t)TV_TILE * TV_FF * sizeof(float));
    s->qkv = xmalloc((size_t)TV_TILE * 3 * TV_C * sizeof(float));
    s->y = xmalloc((size_t)TV_TILE * TV_C * sizeof(float));
    s->ln2 = xmalloc((size_t)(TV_TILE + 6) * TV_C * sizeof(float));
    rotary_tables(c, T);
    s->cos_t = c->rot_cos, s->sin_t = c->rot_sin;
    s->i8 = xmalloc((size_t)TV_TILE * TV_FF);
    s->g8 = xmalloc((size_t)TV_TILE * TV_FF);
    s->acc = xmalloc((size_t)TV_TILE * TV_FF * sizeof(int32_t));
}

static void scratch_free(scratch *s) {
    if (s->attn) tv_attn_fast->destroy(s->attn);
    tv_free(s->q8); tv_free(s->kh); tv_free(s->vt);
    for (int i = 0; i < 2; i++) tv_free(s->vacc[i]);
    tv_free(s->h); tv_free(s->qkv); tv_free(s->y); tv_free(s->ln2);
    tv_free(s->i8); tv_free(s->g8); tv_free(s->acc);
}

static inline size_t vt_index(const scratch *s, int h, int t, int d) {
    const tv_dims *D = s->dims;
    return (((size_t)h * s->nchunks + t / TV_KCH) * TV_HEAD_DIM + d) * TV_KCH + t % TV_KCH;
}

// Debug views of q/k/v in the golden layout [head][t][dim].
static void dbg_qkv(ctx *c, const char *prefix, const scratch *s) {
    const tv_dims *D = s->dims;
    if (!c->opt->debug) return;
    const int T = s->T;
    char name[96];
    int8_t *tmp = xmalloc((size_t)T * TV_C);
    for (int h = 0; h < TV_HEADS; h++)
        for (int t = 0; t < T; t++)
            memcpy(tmp + ((size_t)h * T + t) * TV_HEAD_DIM, s->q8 + (size_t)t * TV_C + h * TV_HEAD_DIM, TV_HEAD_DIM);
    snprintf(name, sizeof name, "%s.q", prefix); dbg(c, name, TV_I8, tmp, TV_HEADS * T, TV_HEAD_DIM);
    snprintf(name, sizeof name, "%s.k", prefix); dbg(c, name, TV_I8, s->kh, TV_HEADS * T, TV_HEAD_DIM);
    for (int h = 0; h < TV_HEADS; h++)
        for (int t = 0; t < T; t++)
            for (int d = 0; d < TV_HEAD_DIM; d++)
                tmp[((size_t)h * T + t) * TV_HEAD_DIM + d] = s->vt[vt_index(s, h, t, d)];
    snprintf(name, sizeof name, "%s.v", prefix); dbg(c, name, TV_I8, tmp, TV_HEADS * T, TV_HEAD_DIM);
    tv_free(tmp);
}

// Attention for queries [q0, q0+qn) and heads [h0, h1), writing y rows (q - t0). Two passes over
// key chunks, so no score matrix is stored: pass 1 finds each query's max dot product, pass 2
// recomputes the dots, turns them into int8 weights and accumulates weights . values per chunk.
// Integer sums, so the result equals the one-pass computation exactly.
typedef struct {
    const tv_block *b;
    scratch *s;
    int q0, qn, t0, h0, h1, set;
    uint64_t t_qk, t_soft, t_pv;    // time per phase on this job's core
} attn_job;

static void attn_run(void *arg) {
    const tv_dims *D = ((attn_job *)arg)->s->dims;
    attn_job *j = arg;
    scratch *s = j->s;
    const tv_block *b = j->b;
    const int T = s->T;
    int32_t *acc = s->vacc[j->set];
    int32_t mx[TV_TILE], sum[TV_TILE], sc[TV_KCH], o48[TV_HEAD_DIM_MAX];
    int8_t w[TV_KCH] __attribute__((aligned(16)));
    const uint8_t *lut = b->softmax_lut;
    const uint32_t lim = (uint32_t)b->softmax_n;
    for (int h = j->h0; h < j->h1; h++) {
        const int8_t *kh = s->kh + (size_t)h * T * TV_HEAD_DIM;
        const int8_t *vt = s->vt + (size_t)h * s->nchunks * TV_HEAD_DIM * TV_KCH;
        uint64_t t0 = tv_prof_time();
        for (int r = 0; r < j->qn; r++) mx[r] = INT32_MIN;
        for (int c = 0; c < s->nchunks; c++) {
            int k0 = c * TV_KCH, kn = T - k0 < TV_KCH ? T - k0 : TV_KCH;
            for (int r = 0; r < j->qn; r++) {
                tv_dot_rows_i8(s->q8 + (size_t)(j->q0 + r) * TV_C + h * TV_HEAD_DIM, kh + (size_t)k0 * TV_HEAD_DIM, kn, TV_HEAD_DIM, sc);
                int32_t m = mx[r];
                for (int t = 0; t < kn; t++) if (sc[t] > m) m = sc[t];
                mx[r] = m;
            }
        }
        uint64_t t1 = tv_prof_time();
        memset(acc, 0, (size_t)j->qn * TV_HEAD_DIM * sizeof(int32_t));
        memset(sum, 0, sizeof sum);
        for (int c = 0; c < s->nchunks; c++) {
            int k0 = c * TV_KCH, kn = T - k0 < TV_KCH ? T - k0 : TV_KCH;
            const int8_t *vc = vt + (size_t)c * TV_HEAD_DIM * TV_KCH;
            if (kn < TV_KCH) memset(w + kn, 0, TV_KCH - kn);
            for (int r = 0; r < j->qn; r++) {
                tv_dot_rows_i8(s->q8 + (size_t)(j->q0 + r) * TV_C + h * TV_HEAD_DIM, kh + (size_t)k0 * TV_HEAD_DIM, kn, TV_HEAD_DIM, sc);
                // Row-max scaled int8 weights (largest = 127), normalized by their own sum.
                int32_t m = mx[r], total = 0;
                for (int t = 0; t < kn; t++) {
                    uint32_t gap = (uint32_t)(m - sc[t]);
                    int32_t v = gap < lim ? lut[gap] : 0;
                    w[t] = (int8_t)v;
                    total += v;
                }
                sum[r] += total;
                tv_dot_rows_i8(w, vc, TV_HEAD_DIM, TV_KCH, o48);
                int32_t *ar = acc + (size_t)r * TV_HEAD_DIM;
                for (int d = 0; d < TV_HEAD_DIM; d++) ar[d] += o48[d];
            }
        }
        for (int r = 0; r < j->qn; r++) {
            const int32_t *ar = acc + (size_t)r * TV_HEAD_DIM;
            for (int d = 0; d < TV_HEAD_DIM; d++)
                s->y[(size_t)(j->q0 - j->t0 + r) * TV_C + h * TV_HEAD_DIM + d] = (float)ar[d] * (b->s_v / (float)sum[r]);
        }
        j->t_qk += t1 - t0; j->t_pv += tv_prof_time() - t1;
    }
}

static void block_forward(ctx *c, const tv_block *b, const char *prefix, float *x, int T, scratch *s) {
    const tv_dims *D = s->dims;
    char name[96];
    const int half = TV_HEAD_DIM / 2;
    // ---- pass 1: queries, keys and values of every position
    for (int t0 = 0; t0 < T; t0 += TV_TILE) {
        int rows = T - t0 < TV_TILE ? T - t0 : TV_TILE;
        layer_norm_q8(x + (size_t)t0 * TV_C, rows, TV_C, b->norm1_w, b->norm1_b, b->s_ln1, s->i8);
        snprintf(name, sizeof name, "%s.ln1", prefix); dbg_tile(c, &s->d_ln1, name, TV_I8, s->i8, t0, rows, TV_C, T);
        linear_f(c, &b->qkv, s->i8, rows, s->acc, s->qkv);
        uint64_t t_rope = tv_prof_time();
        const float *cos_t = s->cos_t + (size_t)t0 * half, *sin_t = s->sin_t + (size_t)t0 * half;
        for (int r = 0; r < rows; r++) {
            float *row = s->qkv + (size_t)r * 3 * TV_C;
            for (int part = 0; part < 2; part++)
                for (int h = 0; h < TV_HEADS; h++) {
                    float *z = row + part * TV_C + h * TV_HEAD_DIM;
#ifdef TV_MXU2
                    if (half % 4 == 0) {
                        rotary_mxu2(z, cos_t + r * half, sin_t + r * half, half);
                        continue;
                    }
#endif
                    for (int i = 0; i < half; i++) {
                        float a = z[2 * i], bb = z[2 * i + 1], cs = cos_t[r * half + i], sn = sin_t[r * half + i];
                        z[2 * i] = a * cs - bb * sn;
                        z[2 * i + 1] = a * sn + bb * cs;
                    }
                }
        }
        tv_prof[TV_P_ROPE] += tv_prof_time() - t_rope;
        int8_t kq[TV_C_MAX], vq[TV_C_MAX];
        for (int r = 0; r < rows; r++) {
            const float *row = s->qkv + (size_t)r * 3 * TV_C;
            int t = t0 + r;
            quantize(row, TV_C, b->s_q, s->q8 + (size_t)t * TV_C);
            quantize(row + TV_C, TV_C, b->s_k, kq);
            quantize(row + 2 * TV_C, TV_C, b->s_v, vq);
            if (s->attn) tv_attn_fast->put_kv(s->attn, t, kq, vq);
            if (!s->fill_kv) continue;
            for (int h = 0; h < TV_HEADS; h++) {
                memcpy(s->kh + ((size_t)h * T + t) * TV_HEAD_DIM, kq + h * TV_HEAD_DIM, TV_HEAD_DIM);
                for (int d = 0; d < TV_HEAD_DIM; d++) s->vt[vt_index(s, h, t, d)] = vq[h * TV_HEAD_DIM + d];
            }
        }
    }
    dbg_qkv(c, prefix, s);
    // ---- pass 2: attention per query tile (heads split over the cores), output projection, residual
    for (int t0 = 0; t0 < T; t0 += TV_TILE) {
        int rows = T - t0 < TV_TILE ? T - t0 : TV_TILE;
        if (s->attn) {
            tv_attn_fast->run(s->attn, s->q8 + (size_t)t0 * TV_C, rows, b->softmax_lut, b->softmax_n, b->s_v, s->y);
        } else {
            attn_job ja = {b, s, t0, rows, t0, 0, TV_HEADS / 2, 0, 0, 0, 0}, jb = {b, s, t0, rows, t0, TV_HEADS / 2, TV_HEADS, 1, 0, 0, 0};
            tv_parallel2(attn_run, &ja, &jb);
            tv_prof[TV_P_ATTN_DOT] += ja.t_qk + jb.t_qk;     // pass 1
            tv_prof[TV_P_ATTN_PV] += ja.t_pv + jb.t_pv;      // pass 2: dots again, weights, weights . values
        }
        quantize(s->y, rows * TV_C, b->s_attn, s->i8);
        snprintf(name, sizeof name, "%s.attn", prefix); dbg_tile(c, &s->d_attn, name, TV_I8, s->i8, t0, rows, TV_C, T);
        linear_add(c, &b->out, s->i8, rows, x + (size_t)t0 * TV_C);
    }
    // ---- pass 3: depthwise conv over LayerNorm2 (3 rows of context), expand, GELU, project
    float carry[3 * TV_C];                              // LayerNorm2 of the 3 rows before the tile, pre-update
    for (int t0 = 0; t0 < T; t0 += TV_TILE) {
        int rows = T - t0 < TV_TILE ? T - t0 : TV_TILE;
        int last = t0 + rows + 3 < T ? t0 + rows + 3 : T;            // LayerNorm rows [t0, last) are fresh
        // ln2 row r stands for position t0 - 3 + r
        if (t0 > 0) memcpy(s->ln2, carry, sizeof carry);
        layer_norm(x + (size_t)t0 * TV_C, last - t0, TV_C, b->norm2_w, b->norm2_b, s->ln2 + 3 * TV_C);
        if (t0 + rows < T) memcpy(carry, s->ln2 + (size_t)rows * TV_C, sizeof carry);  // positions t0+rows-3 ..
        uint64_t t_dw = tv_prof_time();
        const float dw_inv = 1.0f / b->s_dw;
#ifdef TV_DSP_PS
        const int dw_ps = tv_paired_single() && TV_C % 2 == 0 && TV_KERNEL / 2 == 3 && !((uintptr_t)b->dw_b & 7);
#endif
        for (int r = 0; r < rows; r++) {
#ifdef TV_DSP_PS
            if (dw_ps && t0 + r >= TV_KERNEL / 2 && t0 + r + TV_KERNEL / 2 < T) {
                tv_ps_dw_row(s->ln2 + (size_t)r * TV_C, TV_C, TV_KERNEL, b->dw_wt, b->dw_b, dw_inv, s->i8 + (size_t)r * TV_C);
                continue;
            }
#endif
#ifdef TV_MXU2
            if (t0 + r >= TV_KERNEL / 2 && t0 + r + TV_KERNEL / 2 < T && TV_C % 16 == 0) {
                dw_row_mxu2(s->ln2 + (size_t)r * TV_C, TV_C, TV_C, b->dw_wt, b->dw_b, dw_inv, s->i8 + (size_t)r * TV_C);
                continue;
            }
#endif
            for (int ch = 0; ch < TV_C; ch++) {
                float v = b->dw_b[ch];
                for (int k = 0; k < TV_KERNEL; k++) {
                    int src = t0 + r + k - TV_KERNEL / 2;
                    if (src >= 0 && src < T) v += b->dw_w[ch * TV_KERNEL + k] * s->ln2[(size_t)(src - t0 + 3) * TV_C + ch];
                }
                s->i8[(size_t)r * TV_C + ch] = tv_quant(v, dw_inv);
            }
        }
        tv_prof[TV_P_DW] += tv_prof_time() - t_dw;
        snprintf(name, sizeof name, "%s.dw", prefix); dbg_tile(c, &s->d_dw, name, TV_I8, s->i8, t0, rows, TV_C, T);
        int8_t *g = s->g8;
        if (c->opt->debug) {        // unfused, so the pre-activation codes can be checked too
            linear_f(c, &b->expand, s->i8, rows, s->acc, s->h);
            quantize(s->h, rows * TV_FF, b->s_pre, g);
            snprintf(name, sizeof name, "%s.pre", prefix); dbg_tile(c, &s->d_pre, name, TV_I8, g, t0, rows, TV_FF, T);
            TV_PROF(TV_P_GELU, for (int i = 0; i < rows * TV_FF; i++) g[i] = b->gelu_lut[g[i] + 128]);
        } else {
            linear_q8(c, &b->expand, s->i8, rows, g, b->s_pre, b->gelu_lut);
        }
        snprintf(name, sizeof name, "%s.gelu", prefix); dbg_tile(c, &s->d_gelu, name, TV_I8, g, t0, rows, TV_FF, T);
        linear_add(c, &b->project, g, rows, x + (size_t)t0 * TV_C);
    }
}

// x [T][C] is the residual input (overwritten); out receives the final LayerNorm (may alias x).
static void stack_forward(ctx *c, const tv_stack *st, const char *name, float *x, int T, float *out) {
    const tv_dims *D = c->dims;
    scratch s;
    scratch_alloc(&s, c, T);
    s.fill_kv = !s.attn || c->opt->debug;
    char buf[96];
    for (int i = 0; i < st->count; i++) {
        snprintf(buf, sizeof buf, "%s.blocks.%d", name, i);
        block_forward(c, &st->blocks[i], buf, x, T, &s);
        snprintf(buf, sizeof buf, "%s.%d.out", name, i);
        dbg(c, buf, TV_F32, x, T, TV_C);
    }
    scratch_free(&s);
    layer_norm(x, T, TV_C, st->norm_w, st->norm_b, out);
    snprintf(buf, sizeof buf, "%s.final", name);
    dbg(c, buf, TV_F32, out, T, TV_C);
}

static float gelu_f(float x) { return gelu(x); }

static void predict_durations(ctx *c, const tv_model *m, const float *hidden, const int32_t *ids, int N, float speed,
                              int32_t *dur) {
    const tv_dims *D = &m->dims;
    float *win = xmalloc((size_t)N * 3 * TV_C * sizeof(float));
    float *h1 = xmalloc((size_t)N * TV_PRED * sizeof(float)), *h2 = xmalloc((size_t)N * TV_PRED * sizeof(float));
    int8_t *q = xmalloc((size_t)N * 3 * TV_C);
    int32_t *acc = xmalloc((size_t)N * TV_PRED * sizeof(int32_t));
    float *out = xmalloc((size_t)N * 2 * sizeof(float));
    windows3(hidden, N, TV_C, win);
    quantize(win, N * 3 * TV_C, m->dur1.in_scale, q);
    dbg(c, "dur.in", TV_I8, q, N, 3 * TV_C);
    linear_f(c, &m->dur1, q, N, acc, h1);
    for (int i = 0; i < N * TV_PRED; i++) h1[i] = gelu_f(h1[i]);
    layer_norm(h1, N, TV_PRED, m->dnorm1_w, m->dnorm1_b, h2);
    windows3(h2, N, TV_PRED, win);
    quantize(win, N * 3 * TV_PRED, m->dur2.in_scale, q);
    dbg(c, "dur.h1", TV_I8, q, N, 3 * TV_PRED);
    linear_f(c, &m->dur2, q, N, acc, h1);
    for (int i = 0; i < N * TV_PRED; i++) h1[i] = gelu_f(h1[i]);
    layer_norm(h1, N, TV_PRED, m->dnorm2_w, m->dnorm2_b, h2);
    const float limit = log1pf(400.0f);
    for (int t = 0; t < N; t++) {
        for (int o = 0; o < 2; o++) {
            float v = m->dur_out_b[o];
            for (int i = 0; i < TV_PRED; i++) v += m->dur_out_w[o * TV_PRED + i] * h2[(size_t)t * TV_PRED + i];
            out[t * 2 + o] = v;
        }
        float lf = out[t * 2] < 0 ? 0 : out[t * 2] > limit ? limit : out[t * 2];
        int32_t frames = (int32_t)rintf(expm1f(lf) / speed);
        if (frames < 1) frames = 1;
        int phone = ids[t] == VOCAB_UNK || ids[t] >= FIRST_PHONE;
        dur[t] = (phone || out[t * 2 + 1] > 0) ? frames : 0;
    }
    dbg(c, "dur.out", TV_F32, out, N, 2);
    tv_free(win); tv_free(h1); tv_free(h2); tv_free(q); tv_free(acc); tv_free(out);
}

static void collect_audio(void *user, const float *x, int n) {
    float **cursor = user;
    memcpy(*cursor, x, n * sizeof(float));
    *cursor += n;
}

long tv_vocode(const tv_model *m, const float *ac, const float *pros, int T, const tv_options *opt, float *audio) {
    const tv_dims *D = &m->dims;
    ctx c = {opt, 0, &m->dims, NULL, NULL, 0};
    int8_t *q = xmalloc((size_t)T * TV_C);
    quantize(ac, T * TV_C, m->s_voc, q);
    dbg(&c, "voc.in", TV_I8, q, T, TV_C);
    float *harm = xmalloc((size_t)T * 98 * sizeof(float)), *nz = xmalloc((size_t)T * 36 * sizeof(float));
    float *f0 = xmalloc((size_t)T * sizeof(float));
    int32_t *acc = xmalloc((size_t)T * 98 * sizeof(int32_t));
    linear_f(&c, &m->harmonic, q, T, acc, harm);
    linear_f(&c, &m->noise, q, T, acc, nz);
    for (int f = 0; f < T; f++) {
        float hz = 200.0f * expf(pros[f * 3]);
        f0[f] = hz < 50.0f ? 50.0f : hz > 600.0f ? 600.0f : hz;
    }
    int S = T * TV_HOP;
    if (opt->on_audio) {
        tv_vocoder_stream(harm, nz, f0, opt->noise, opt->seed, T, opt->on_audio, opt->audio_user);
    } else {
        float *cursor = audio;
        tv_vocoder_stream(harm, nz, f0, opt->noise, opt->seed, T, collect_audio, &cursor);
        dbg(&c, "audio", TV_F32, audio, 1, S);
    }
    tv_free(q); tv_free(harm); tv_free(nz); tv_free(f0); tv_free(acc);
    return c.saturations;
}

int tv_synthesize(const tv_model *m, const int32_t *ids, const int32_t *stress, int N, int voice,
                  const tv_options *opt, tv_result *res) {
    const tv_dims *D = &m->dims;
    ctx c = {opt, 0, &m->dims, NULL, NULL, 0};
    memset(res, 0, sizeof *res);
    if (N < 1 || voice < 0 || voice >= m->n_voices) return -1;
    // ---- text encoder
    float *x = xmalloc((size_t)N * TV_C * sizeof(float)), *hidden = xmalloc((size_t)N * TV_C * sizeof(float));
    for (int t = 0; t < N; t++)
        for (int i = 0; i < TV_C; i++)
            x[t * TV_C + i] = m->tokens[ids[t] * TV_C + i] + m->stress[stress[t] * TV_C + i] + m->voices[voice * TV_C + i];
    stack_forward(&c, &m->encoder, "encoder", x, N, hidden);
    // ---- durations
    int32_t *dur = xmalloc((size_t)N * sizeof(int32_t));
    predict_durations(&c, m, hidden, ids, N, opt->speed > 0 ? opt->speed : 1.0f, dur);
    if (opt->force_durations) memcpy(dur, opt->force_durations, N * sizeof(int32_t));
    dbg(&c, "durations", TV_I32, dur, 1, N);
    int T = 0;
    for (int t = 0; t < N; t++) T += dur[t];
    if (T < 1) { tv_free(x); tv_free(hidden); tv_free(dur); tv_free(c.rot_cos); tv_free(c.rot_sin); return -2; }
    if (opt->max_frames > 0 && T > opt->max_frames) {
        res->n_frames = T;
        tv_free(x); tv_free(hidden); tv_free(dur); tv_free(c.rot_cos); tv_free(c.rot_sin);
        return TV_TOO_LONG;
    }
    // ---- repeat token states by duration, add position-in-token and voice
    float *frames = xmalloc((size_t)T * TV_C * sizeof(float)), *ph = xmalloc((size_t)T * TV_C * sizeof(float));
    uint8_t *vowel = xmalloc(T);
    for (int t = 0, f = 0; t < N; t++) {
        int owned = dur[t] < 1 ? 1 : dur[t];
        float feat[3] = {0, 0, log1pf((float)owned) / 4.0f};
        for (int o = 0; o < dur[t]; o++, f++) {
            feat[0] = ((float)o + 0.5f) / (float)owned;
            feat[1] = 1.0f - feat[0];
            vowel[f] = ids[t] >= FIRST_VOWEL;
            for (int i = 0; i < TV_C; i++) {
                const float *w = m->frame_pos_w + i * 3;
                frames[(size_t)f * TV_C + i] = hidden[t * TV_C + i] +
                    (w[0] * feat[0] + w[1] * feat[1] + w[2] * feat[2] + m->frame_pos_b[i]) + m->frame_voices[voice * TV_C + i];
            }
        }
    }
    // ---- prosody
    stack_forward(&c, &m->prosody, "prosody_stack", frames, T, ph);
    float *pros = xmalloc((size_t)T * 3 * sizeof(float));
    float *ac_in = frames;                              // reuse
    for (int f = 0; f < T; f++) {
        const float *row = ph + (size_t)f * TV_C;
        for (int o = 0; o < 3; o++) {
            float v = m->prosody_head_b[o];
            for (int i = 0; i < TV_C; i++) v += m->prosody_head_w[o * TV_C + i] * row[i];
            pros[f * 3 + o] = v;
        }
        if (vowel[f] && pros[f * 3 + 1] < 2.0f) pros[f * 3 + 1] = 2.0f;
        float p0 = pros[f * 3], p2 = pros[f * 3 + 2];
        float cond[3] = {p0 < -2.0f ? -2.0f : p0 > 1.5f ? 1.5f : p0, pros[f * 3 + 1] > 0 ? 1.0f : 0.0f,
                         p2 < -4.5f ? -4.5f : p2 > 3.0f ? 3.0f : p2};
        for (int i = 0; i < TV_C; i++) {
            const float *w = m->prosody_proj_w + i * 3;
            ac_in[(size_t)f * TV_C + i] = row[i] + (w[0] * cond[0] + w[1] * cond[1] + w[2] * cond[2] + m->prosody_proj_b[i]);
        }
    }
    dbg(&c, "prosody", TV_F32, pros, T, 3);
    // ---- acoustic
    float *ac = ph;                                     // final LN of the acoustic stack overwrites ph
    stack_forward(&c, &m->acoustic, "acoustic_stack", ac_in, T, ac);
    dbg(&c, "acoustic", TV_F32, ac, T, TV_C);
    // ---- vocoder heads (int8) and source-filter synthesis (float)
    int S = T * TV_HOP;
    res->audio = opt->on_audio ? NULL : xmalloc((size_t)S * sizeof(float));
    c.saturations += tv_vocode(m, ac, pros, T, opt, res->audio);
    res->n_samples = S;
    res->n_frames = T;
    res->durations = dur;
    res->qacc_saturations = c.saturations;
    tv_free(x); tv_free(hidden); tv_free(frames); tv_free(ph); tv_free(vowel); tv_free(pros);
    tv_free(c.rot_cos); tv_free(c.rot_sin);
    return 0;
}
