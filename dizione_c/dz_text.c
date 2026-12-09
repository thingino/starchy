// Memory, errors, strings as Python has them, Unicode data and hash maps
// (text.cpp and unicode.cpp of the C++ port).
#include "dz_internal.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

// ---- memory -----------------------------------------------------------------

struct dz_block {
    dz_block *next;
    size_t cap;
    // data follows
};
#define BLOCK_HEAD ((sizeof(dz_block) + 7) & ~(size_t)7)

jmp_buf *dz_jmp;
int dz_error_kind;
char dz_error_text[512];

void dz_throw(int kind, const char *format, ...) {
    va_list args;
    va_start(args, format);
    vsnprintf(dz_error_text, sizeof dz_error_text, format, args);
    va_end(args);
    dz_error_kind = kind;
    if (!dz_jmp) {
        fprintf(stderr, "dizione: %s\n", dz_error_text);
        abort();
    }
    longjmp(*dz_jmp, 1);
}

static dz_arena scratch;
static dz_block *spare;         // blocks the scratch arena released, for its next requests

static dz_block *new_block(const dz_arena *arena, size_t cap) {
    if (arena == &scratch) {
        for (dz_block **at = &spare; *at; at = &(*at)->next) {
            if ((*at)->cap >= cap) {
                dz_block *block = *at;
                *at = block->next;
                return block;
            }
        }
    }
    dz_block *block = malloc(BLOCK_HEAD + cap);
    if (!block) dz_throw(DZ_OTHER_ERROR, "std::bad_alloc");
    block->cap = cap;
    return block;
}

void *dz_arena_alloc(dz_arena *arena, size_t size) {
#ifdef DZ_DEBUG_ALLOC
    // One malloc per request and no rounding, so that a sanitizer sees every overrun.
    arena->used = arena->cap;
    {
        size_t cap = size;
#else
    size = (size + 7) & ~(size_t)7;
    if (!arena->head || arena->used + size > arena->cap) {
        size_t cap = arena->head ? arena->head->cap * 2 : 16384;
        if (cap > (1u << 20)) cap = 1u << 20;
        if (cap < size) cap = size;
#endif
        dz_block *block = new_block(arena, cap);
        block->next = arena->head;
        arena->head = block;
        arena->used = 0;
        arena->cap = block->cap;
    }
    void *out = (char *)arena->head + BLOCK_HEAD + arena->used;
    arena->used += size;
    return memset(out, 0, size);
}

void dz_arena_free(dz_arena *arena) {
    while (arena->head) {
        dz_block *next = arena->head->next;
        free(arena->head);
        arena->head = next;
    }
    arena->used = arena->cap = 0;
}

void *dz_talloc(size_t size) { return dz_arena_alloc(&scratch, size); }

// Keeps the newest (largest) block for the next call.
void dz_tmp_reset(void) {
    while (spare) {
        dz_block *next = spare->next;
        free(spare);
        spare = next;
    }
    if (!scratch.head) return;
    dz_block *keep = scratch.head;
    dz_block *rest = keep->next;
    keep->next = NULL;
    while (rest) {
        dz_block *next = rest->next;
        free(rest);
        rest = next;
    }
#ifdef DZ_DEBUG_ALLOC
    if (true) {
#else
    if (keep->cap > (1u << 18)) {       // a long text came by: give its memory back
#endif
        free(keep);
        scratch.head = NULL;
        scratch.cap = 0;
    }
    scratch.used = 0;
}

dz_mark dz_tmp_mark(void) { return (dz_mark){scratch.head, scratch.used}; }

static bool in_block(const dz_block *block, const void *p, size_t from) {
    const char *start = (const char *)block + BLOCK_HEAD;
    return (const char *)p >= start + from && (const char *)p < start + block->cap;
}

Str dz_tmp_keep(dz_mark mark, Str text) {
    bool newer = false;
    for (const dz_block *block = scratch.head; block && block != mark.head && !newer; block = block->next) newer = in_block(block, text.p, 0);
    if (!newer && mark.head && mark.used < mark.head->cap) newer = in_block(mark.head, text.p, mark.used);
    c32 *saved = NULL;
    const size_t size = (size_t)(text.n > 0 ? text.n : 0) * sizeof(c32);
    if (newer && size != 0) {
        saved = malloc(size);
        if (!saved) dz_throw(DZ_OTHER_ERROR, "std::bad_alloc");
        memcpy(saved, text.p, size);
    }
    while (scratch.head != mark.head) {
        dz_block *next = scratch.head->next;
#ifdef DZ_DEBUG_ALLOC
        free(scratch.head);
#else
        scratch.head->next = spare;
        spare = scratch.head;
#endif
        scratch.head = next;
    }
    scratch.used = mark.used;
    scratch.cap = scratch.head ? scratch.head->cap : 0;
    if (saved) {
        c32 *moved = dz_talloc(size);
        memcpy(moved, saved, size);
        free(saved);
        text.p = moved;
    } else if (newer) {
        text.p = (const c32 *)U"";
    }
    return text;
}

void dz_grow(void *items, long n, long *cap_at, size_t item_size) {
    // A view (cap 0) that is appended to is copied first. Vectors of large items start small:
    // most hold one or two (the tokens of a word).
    const long cap = n >= 4 ? 2 * n : item_size > 32 ? n + 2 : 8;
    void *old, *p = dz_talloc((size_t)cap * item_size);
    memcpy(&old, items, sizeof old);                    // `items` is a T **, whatever T is
    if (n > 0) memcpy(p, old, (size_t)n * item_size);
    memcpy(items, &p, sizeof p);
    *cap_at = cap;
}

// ---- UTF-8 ------------------------------------------------------------------

size_t dz_utf8(char *out, c32 code) {
    if (code < 0x80) {
        out[0] = (char)code;
        return 1;
    }
    if (code < 0x800) {
        out[0] = (char)(0xC0 | (code >> 6));
        out[1] = (char)(0x80 | (code & 0x3F));
        return 2;
    }
    if (code < 0x10000) {
        out[0] = (char)(0xE0 | (code >> 12));
        out[1] = (char)(0x80 | ((code >> 6) & 0x3F));
        out[2] = (char)(0x80 | (code & 0x3F));
        return 3;
    }
    out[0] = (char)(0xF0 | (code >> 18));
    out[1] = (char)(0x80 | ((code >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((code >> 6) & 0x3F));
    out[3] = (char)(0x80 | (code & 0x3F));
    return 4;
}

char *dz_encode(Str text) {
    char *out = dz_talloc((size_t)(text.n > 0 ? text.n : 0) * 4 + 1);
    size_t at = 0;
    for (long i = 0; i < text.n; i++) at += dz_utf8(out + at, text.p[i]);
    out[at] = 0;
    return out;
}

// A byte that is not valid UTF-8 becomes U+FFFD.
Str dz_decode(const char *utf8, size_t size) {
    c32 *out = dz_talloc((size + 1) * sizeof(c32));
    long n = 0;
    const unsigned char *data = (const unsigned char *)utf8;
    size_t i = 0;
    while (i < size) {
        const unsigned char lead = data[i];
        if (lead < 0x80) {
            out[n++] = lead;
            i++;
            continue;
        }
        int extra = 0;
        c32 code = 0, least = 0;
        if (lead >= 0xC2 && lead <= 0xDF) {
            extra = 1, code = lead & 0x1F, least = 0x80;
        } else if (lead >= 0xE0 && lead <= 0xEF) {
            extra = 2, code = lead & 0x0F, least = 0x800;
        } else if (lead >= 0xF0 && lead <= 0xF4) {
            extra = 3, code = lead & 0x07, least = 0x10000;
        }
        bool valid = extra != 0 && i + (size_t)extra < size;
        if (valid) {
            for (int k = 1; k <= extra; k++) {
                const unsigned char next = data[i + (size_t)k];
                if ((next & 0xC0) != 0x80) {
                    valid = false;
                    break;
                }
                code = (code << 6) | (next & 0x3F);
            }
        }
        if (valid && (code < least || code > 0x10FFFF || (code >= 0xD800 && code <= 0xDFFF))) valid = false;
        if (!valid) {
            out[n++] = 0xFFFD;
            i++;
            continue;
        }
        out[n++] = code;
        i += (size_t)extra + 1;
    }
    return (Str){out, n};
}

Str dz_S(const char *utf8) { return dz_decode(utf8, strlen(utf8)); }

Str dz_dup(dz_arena *arena, Str text) {
    if (text.n <= 0) return (Str){(const c32 *)U"", text.n < 0 ? -1 : 0};
    c32 *p = dz_arena_alloc(arena, (size_t)text.n * sizeof(c32));
    memcpy(p, text.p, (size_t)text.n * sizeof(c32));
    return (Str){p, text.n};
}

// ---- strings ----------------------------------------------------------------

void sb_put(StrBuf *out, c32 c) { VPUSH(*out, c); }

void sb_add(StrBuf *out, Str text) {
    if (text.n <= 0) return;
    if (out->n + text.n > out->cap) {
        long cap = 2 * (out->n + text.n);
        if (cap < 16) cap = 16;
        c32 *p = dz_talloc((size_t)cap * sizeof(c32));
        if (out->n) memcpy(p, out->p, (size_t)out->n * sizeof(c32));
        out->p = p;
        out->cap = cap;
    }
    memcpy(out->p + out->n, text.p, (size_t)text.n * sizeof(c32));
    out->n += text.n;
}

Str dz_catn(long count, const Str *parts) {
    long total = 0;
    for (long k = 0; k < count; k++) total += parts[k].n > 0 ? parts[k].n : 0;
    c32 *p = dz_talloc((size_t)(total + 1) * sizeof(c32));
    long at = 0;
    for (long k = 0; k < count; k++) {
        if (parts[k].n > 0) {
            memcpy(p + at, parts[k].p, (size_t)parts[k].n * sizeof(c32));
            at += parts[k].n;
        }
    }
    return (Str){p, total};
}

Str str_char(c32 c) {
    c32 *p = dz_talloc(sizeof(c32));
    *p = c;
    return (Str){p, 1};
}

int str_cmp(Str a, Str b) {
    const long n = a.n < b.n ? a.n : b.n;
    for (long i = 0; i < n; i++) {
        if (a.p[i] != b.p[i]) return a.p[i] < b.p[i] ? -1 : 1;
    }
    return a.n < b.n ? -1 : a.n > b.n ? 1 : 0;
}

long str_find(Str text, Str part, long from) {
    if (part.n == 0) return from <= text.n ? from : -1;
    for (long i = from; i + part.n <= text.n; i++) {
        if (text.p[i] == part.p[0] && memcmp(text.p + i, part.p, (size_t)part.n * sizeof(c32)) == 0) return i;
    }
    return -1;
}

long str_rfind(Str text, Str part) {
    for (long i = text.n - part.n; i >= 0; i--) {
        if (memcmp(text.p + i, part.p, (size_t)part.n * sizeof(c32)) == 0) return i;
    }
    return -1;
}

long str_chr(Str text, c32 c) {
    for (long i = 0; i < text.n; i++) {
        if (text.p[i] == c) return i;
    }
    return -1;
}

bool word_in(Str word, const c32 *list) {
    if (word.n <= 0) return false;
    const c32 *p = list;
    while (*p) {
        const c32 *start = p;
        while (*p && *p != ' ') p++;
        if (p - start == word.n && memcmp(start, word.p, (size_t)word.n * sizeof(c32)) == 0) return true;
        while (*p == ' ') p++;
    }
    return false;
}

bool str_any(Str value, const c32 *const *options) {
    for (; *options; options++) {
        const c32 *option = *options;
        long k = 0;
        while (k < value.n && option[k] && option[k] == value.p[k]) k++;
        if (k == value.n && !option[k]) return true;
    }
    return false;
}

// ---- Unicode data -----------------------------------------------------------

#include "unicode_tables.inc"

// `table` holds inclusive (first, last) pairs in rising order.
static bool in_ranges(const uint32_t *table, size_t count, c32 c) {
    size_t low = 0, high = count / 2;
    while (low < high) {
        const size_t middle = (low + high) / 2;
        if (c > table[2 * middle + 1]) low = middle + 1;
        else if (c < table[2 * middle]) high = middle;
        else return true;
    }
    return false;
}

// `table` holds (key, value) pairs in rising order of key.
static bool find_pair(const uint32_t *table, size_t count, c32 c, uint32_t *value) {
    size_t low = 0, high = count / 2;
    while (low < high) {
        const size_t middle = (low + high) / 2;
        const uint32_t key = table[2 * middle];
        if (c > key) low = middle + 1;
        else if (c < key) high = middle;
        else {
            *value = table[2 * middle + 1];
            return true;
        }
    }
    return false;
}

// `table` holds records (key, n, n values) in rising order of key.
static const uint32_t *find_record(const uint32_t *table, size_t count, c32 c, size_t *length) {
    size_t i = 0;
    while (i + 1 < count) {
        const uint32_t key = table[i];
        const size_t n = table[i + 1];
        if (key == c) {
            *length = n;
            return table + i + 2;
        }
        if (key > c) break;
        i += 2 + n;
    }
    return NULL;
}

#define SIGMA 0x3A3
#define SMALL_SIGMA 0x3C3
#define FINAL_SIGMA 0x3C2

static c32 lower_sigma(Str text, long index) {
    long j = index - 1;
    c32 c = 0;
    for (; j >= 0; j--) {
        c = text.p[j];
        if (!in_ranges(kCaseIgnorable, kCaseIgnorableCount, c)) break;
    }
    bool final_sigma = j >= 0 && in_ranges(kCasedNotIgnorable, kCasedNotIgnorableCount, c);
    if (final_sigma) {
        long k = index + 1;
        for (; k < text.n; k++) {
            c = text.p[k];
            if (!in_ranges(kCaseIgnorable, kCaseIgnorableCount, c)) break;
        }
        final_sigma = k == text.n || !in_ranges(kCasedNotIgnorable, kCasedNotIgnorableCount, c);
    }
    return final_sigma ? FINAL_SIGMA : SMALL_SIGMA;
}

enum { S_BASE = 0xAC00, L_BASE = 0x1100, V_BASE = 0x1161, T_BASE = 0x11A7, L_COUNT = 19, V_COUNT = 21, T_COUNT = 28,
       N_COUNT = V_COUNT * T_COUNT, S_COUNT = L_COUNT * N_COUNT };

static void decompose(c32 c, StrBuf *out) {
    if (c < 0xA0) {
        sb_put(out, c);
        return;
    }
    if (c >= S_BASE && c < S_BASE + S_COUNT) {
        const c32 index = c - S_BASE;
        sb_put(out, L_BASE + index / N_COUNT);
        sb_put(out, V_BASE + (index % N_COUNT) / T_COUNT);
        if (index % T_COUNT != 0) sb_put(out, T_BASE + index % T_COUNT);
        return;
    }
    size_t low = 0, high = kNfkdKeysCount;              // lower_bound
    while (low < high) {
        const size_t middle = (low + high) / 2;
        if (kNfkdKeys[middle] < c) low = middle + 1;
        else high = middle;
    }
    if (low == kNfkdKeysCount || kNfkdKeys[low] != c) {
        sb_put(out, c);
        return;
    }
    for (uint32_t k = kNfkdOffsets[low]; k < kNfkdOffsets[low + 1]; k++) sb_put(out, kNfkdPool[k]);
}

static bool compose_pair(c32 first, c32 second, c32 *composed) {
    if (first >= L_BASE && first < L_BASE + L_COUNT && second >= V_BASE && second < V_BASE + V_COUNT) {
        *composed = S_BASE + ((first - L_BASE) * V_COUNT + (second - V_BASE)) * T_COUNT;
        return true;
    }
    if (first >= S_BASE && first < S_BASE + S_COUNT && (first - S_BASE) % T_COUNT == 0 && second > T_BASE && second < T_BASE + T_COUNT) {
        *composed = first + (second - T_BASE);
        return true;
    }
    size_t low = 0, high = kComposeCount / 3;
    while (low < high) {
        const size_t middle = (low + high) / 2;
        const uint32_t a = kCompose[3 * middle], b = kCompose[3 * middle + 1];
        if (a < first || (a == first && b < second)) low = middle + 1;
        else if (a == first && b == second) {
            *composed = kCompose[3 * middle + 2];
            return true;
        } else high = middle;
    }
    return false;
}

static Str decomposed(Str text) {
    StrBuf out = {0};
    for (long i = 0; i < text.n; i++) decompose(text.p[i], &out);
    // Canonical order: marks that follow one another are sorted by class, stably.
    long i = 0;
    while (i < out.n) {
        if (uni_combining(out.p[i]) == 0) {
            i++;
            continue;
        }
        long end = i;
        while (end < out.n && uni_combining(out.p[end]) != 0) end++;
        for (long a = i + 1; a < end; a++) {            // insertion sort: stable
            const c32 moved = out.p[a];
            const int klass = uni_combining(moved);
            long b = a;
            while (b > i && uni_combining(out.p[b - 1]) > klass) {
                out.p[b] = out.p[b - 1];
                b--;
            }
            out.p[b] = moved;
        }
        i = end;
    }
    return sb_str(&out);
}

bool uni_is_alpha(c32 c) {
    if (c < 0x80) return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    return in_ranges(kAlpha, kAlphaCount, c);
}

bool uni_is_decimal(c32 c) {
    if (c < 0x80) return c >= '0' && c <= '9';
    return in_ranges(kDecimal, kDecimalCount, c);
}

bool uni_is_digit(c32 c) {
    if (c < 0x80) return c >= '0' && c <= '9';
    return in_ranges(kDigit, kDigitCount, c);
}

bool uni_is_numeric(c32 c) {
    if (c < 0x80) return c >= '0' && c <= '9';
    return in_ranges(kNumeric, kNumericCount, c);
}

bool uni_is_alnum(c32 c) {
    if (c < 0x80) return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
    return uni_is_alpha(c) || uni_is_decimal(c) || uni_is_digit(c) || uni_is_numeric(c);
}

bool uni_is_space(c32 c) {
    if (c < 0x80) return c == ' ' || (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x1F);
    return in_ranges(kSpace, kSpaceCount, c);
}

bool uni_is_upper(c32 c) {
    if (c < 0x80) return c >= 'A' && c <= 'Z';
    return in_ranges(kUpper, kUpperCount, c);
}

bool uni_is_lower(c32 c) {
    if (c < 0x80) return c >= 'a' && c <= 'z';
    return in_ranges(kLower, kLowerCount, c);
}

bool uni_is_title(c32 c) { return c >= 0x80 && in_ranges(kTitle, kTitleCount, c); }

int uni_decimal_value(c32 c) {
    if (c < 0x80) return c >= '0' && c <= '9' ? (int)(c - '0') : -1;
    size_t low = 0, high = kDecimalZerosCount;          // upper_bound
    while (low < high) {
        const size_t middle = (low + high) / 2;
        if (kDecimalZeros[middle] <= c) low = middle + 1;
        else high = middle;
    }
    if (low == 0) return -1;
    const uint32_t zero = kDecimalZeros[low - 1];
    return c - zero <= 9 ? (int)(c - zero) : -1;
}

int uni_combining(c32 c) {
    if (c < 0x300) return 0;
    size_t low = 0, high = kCombiningCount / 3;
    while (low < high) {
        const size_t middle = (low + high) / 2;
        if (c > kCombining[3 * middle + 1]) low = middle + 1;
        else if (c < kCombining[3 * middle]) high = middle;
        else return (int)kCombining[3 * middle + 2];
    }
    return 0;
}

c32 uni_simple_lower(c32 c) {
    if (c < 0x80) return c >= 'A' && c <= 'Z' ? c + 32 : c;
    uint32_t value = 0;
    return find_pair(kSimpleLower, kSimpleLowerCount, c, &value) ? value : c;
}

bool uni_sre_cased(c32 c) { return in_ranges(kSreCased, kSreCasedCount, c); }

const uint32_t *uni_extra_cases(c32 lower, size_t *count) { return find_record(kExtraCases, kExtraCasesCount, lower, count); }

Str uni_nfkd(Str text) { return decomposed(text); }

Str uni_nfkc(Str text) {
    bool plain = true;
    for (long i = 0; i < text.n; i++) {
        if (text.p[i] >= 0xA0) {
            plain = false;
            break;
        }
    }
    if (plain) return text;
    const Str source = decomposed(text);
    StrBuf out = {0};
    long starter = -1;              // where the last starter sits in `out`
    int last_class = -1;            // class of the last mark kept after it, -1 for none
    for (long i = 0; i < source.n; i++) {
        const c32 c = source.p[i];
        const int klass = uni_combining(c);
        if (starter >= 0) {
            const bool blocked = last_class != -1 && last_class >= klass;
            c32 composed = 0;
            if (!blocked && compose_pair(out.p[starter], c, &composed)) {
                out.p[starter] = composed;
                continue;
            }
        }
        if (klass == 0) {
            starter = out.n;
            last_class = -1;
        } else {
            last_class = klass;
        }
        sb_put(&out, c);
    }
    return sb_str(&out);
}

Str py_lower(Str text) {
    StrBuf out = {0};
    for (long i = 0; i < text.n; i++) {
        const c32 c = text.p[i];
        if (c < 0x80) {
            sb_put(&out, c >= 'A' && c <= 'Z' ? c + 32 : c);
            continue;
        }
        if (c == SIGMA) {
            sb_put(&out, lower_sigma(text, i));
            continue;
        }
        size_t length = 0;
        const uint32_t *special = find_record(kSpecialLower, kSpecialLowerCount, c, &length);
        if (special) {
            for (size_t k = 0; k < length; k++) sb_put(&out, special[k]);
            continue;
        }
        sb_put(&out, uni_simple_lower(c));
    }
    return sb_str(&out);
}

Str py_upper(Str text) {
    StrBuf out = {0};
    for (long i = 0; i < text.n; i++) {
        const c32 c = text.p[i];
        if (c < 0x80) {
            sb_put(&out, c >= 'a' && c <= 'z' ? c - 32 : c);
            continue;
        }
        size_t length = 0;
        const uint32_t *special = find_record(kSpecialUpper, kSpecialUpperCount, c, &length);
        if (special) {
            for (size_t k = 0; k < length; k++) sb_put(&out, special[k]);
            continue;
        }
        uint32_t value = 0;
        sb_put(&out, find_pair(kSimpleUpper, kSimpleUpperCount, c, &value) ? value : c);
    }
    return sb_str(&out);
}

// ---- str methods ------------------------------------------------------------

static bool all_nonempty(Str text, bool (*test)(c32)) {
    if (text.n <= 0) return false;
    for (long i = 0; i < text.n; i++) {
        if (!test(text.p[i])) return false;
    }
    return true;
}

bool py_isalpha(Str text) { return all_nonempty(text, uni_is_alpha); }
bool py_isdigit(Str text) { return all_nonempty(text, uni_is_digit); }
bool py_isalnum(Str text) { return all_nonempty(text, uni_is_alnum); }
bool py_isspace(Str text) { return all_nonempty(text, uni_is_space); }

bool py_is_ascii(Str text) {
    for (long i = 0; i < text.n; i++) {
        if (text.p[i] >= 0x80) return false;
    }
    return true;
}

bool py_isupper(Str text) {
    bool cased = false;
    for (long i = 0; i < text.n; i++) {
        const c32 c = text.p[i];
        if (uni_is_lower(c) || uni_is_title(c)) return false;
        if (!cased && uni_is_upper(c)) cased = true;
    }
    return cased;
}

bool py_islower(Str text) {
    bool cased = false;
    for (long i = 0; i < text.n; i++) {
        const c32 c = text.p[i];
        if (uni_is_upper(c) || uni_is_title(c)) return false;
        if (!cased && uni_is_lower(c)) cased = true;
    }
    return cased;
}

c32 py_at(Str text, long index) {
    const long size = text.n > 0 ? text.n : 0;
    if (index < 0) index += size;
    if (index < 0 || index >= size) dz_throw(DZ_INDEX_ERROR, "string index out of range");
    return text.p[index];
}

Str py_slice(Str text, long start, long stop) {
    const long size = text.n > 0 ? text.n : 0;
    if (start == PY_NONE) start = 0;
    else if (start < 0) start = start + size > 0 ? start + size : 0;
    else if (start > size) start = size;
    if (stop == PY_NONE) stop = size;
    else if (stop < 0) stop = stop + size > 0 ? stop + size : 0;
    else if (stop > size) stop = size;
    if (stop <= start) return (Str){text.p, 0};
    return (Str){text.p + start, stop - start};
}

Str py_lstrip(Str text) {
    long first = 0;
    while (first < text.n && uni_is_space(text.p[first])) first++;
    return str_from(text, first);
}

Str py_rstrip(Str text) {
    long last = text.n;
    while (last > 0 && uni_is_space(text.p[last - 1])) last--;
    return str_sub(text, 0, last);
}

Str py_strip(Str text) {
    long first = 0, last = text.n;
    while (first < last && uni_is_space(text.p[first])) first++;
    while (last > first && uni_is_space(text.p[last - 1])) last--;
    return str_sub(text, first, last - first);
}

Str py_lstrip_chars(Str text, Str chars) {
    long first = 0;
    while (first < text.n && str_chr(chars, text.p[first]) >= 0) first++;
    return str_from(text, first);
}

Str py_rstrip_chars(Str text, Str chars) {
    long last = text.n;
    while (last > 0 && str_chr(chars, text.p[last - 1]) >= 0) last--;
    return str_sub(text, 0, last);
}

Str py_strip_chars(Str text, Str chars) { return py_rstrip_chars(py_lstrip_chars(text, chars), chars); }

StrVec py_split(Str text) {
    StrVec out = {0};
    long i = 0;
    while (i < text.n) {
        while (i < text.n && uni_is_space(text.p[i])) i++;
        if (i >= text.n) break;
        const long start = i;
        while (i < text.n && !uni_is_space(text.p[i])) i++;
        VPUSH(out, str_sub(text, start, i - start));
    }
    return out;
}

StrVec py_split_sep(Str text, Str sep, long maxsplit) {
    if (sep.n <= 0) dz_throw(DZ_VALUE_ERROR, "empty separator");
    StrVec out = {0};
    long start = 0;
    while (maxsplit < 0 || out.n < maxsplit) {
        const long found = str_find(text, sep, start);
        if (found < 0) break;
        VPUSH(out, str_sub(text, start, found - start));
        start = found + sep.n;
    }
    VPUSH(out, str_from(text, start));
    return out;
}

StrVec py_splitlines(Str text) {
    StrVec out = {0};
    long start = 0, i = 0;
    while (i < text.n) {
        const c32 c = text.p[i];
        const bool boundary = c == '\n' || c == '\r' || c == 0x0B || c == 0x0C || c == 0x1C || c == 0x1D || c == 0x1E || c == 0x85 ||
            c == 0x2028 || c == 0x2029;
        if (!boundary) {
            i++;
            continue;
        }
        VPUSH(out, str_sub(text, start, i - start));
        if (c == '\r' && i + 1 < text.n && text.p[i + 1] == '\n') i++;
        i++;
        start = i;
    }
    if (start < text.n) VPUSH(out, str_from(text, start));
    return out;
}

Str py_join(Str sep, StrVec parts) {
    StrBuf out = {0};
    for (long i = 0; i < parts.n; i++) {
        if (i != 0) sb_add(&out, sep);
        sb_add(&out, parts.p[i]);
    }
    return sb_str(&out);
}

Str py_replace(Str text, Str old_part, Str new_part, long count) {
    if (old_part.n <= 0) dz_throw(DZ_VALUE_ERROR, "replace() with an empty pattern is not supported");
    if (str_find(text, old_part, 0) < 0) return text;
    StrBuf out = {0};
    long start = 0, done = 0;
    while (count < 0 || done < count) {
        const long found = str_find(text, old_part, start);
        if (found < 0) break;
        sb_add(&out, str_sub(text, start, found - start));
        sb_add(&out, new_part);
        start = found + old_part.n;
        done++;
    }
    sb_add(&out, str_from(text, start));
    return sb_str(&out);
}

Str py_ljust(Str text, long width, c32 fill) {
    if (text.n >= width) return text;
    StrBuf out = {0};
    sb_add(&out, text);
    while (out.n < width) sb_put(&out, fill);
    return sb_str(&out);
}

Str py_repeat(Str text, long count) {
    StrBuf out = {0};
    for (long i = 0; i < count; i++) sb_add(&out, text);
    return sb_str(&out);
}

PyParts py_partition(Str text, Str sep) {
    const long found = str_find(text, sep, 0);
    if (found < 0) return (PyParts){text, L(""), L("")};
    return (PyParts){str_sub(text, 0, found), sep, str_from(text, found + sep.n)};
}

PyParts py_rpartition(Str text, Str sep) {
    const long found = str_rfind(text, sep);
    if (found < 0) return (PyParts){L(""), L(""), text};
    return (PyParts){str_sub(text, 0, found), sep, str_from(text, found + sep.n)};
}

long long py_to_int(Str text) {
    const Str trimmed = py_strip(text);
    long i = 0;
    bool negative = false;
    if (i < trimmed.n && (trimmed.p[i] == '+' || trimmed.p[i] == '-')) {
        negative = trimmed.p[i] == '-';
        i++;
    }
    long long value = 0;
    long significant = 0;
    bool previous_digit = false;
    for (; i < trimmed.n; i++) {
        const c32 c = trimmed.p[i];
        if (c == '_') {
            if (!previous_digit) dz_throw(DZ_VALUE_ERROR, "invalid literal for int() with base 10: '%s'", dz_encode(text));
            previous_digit = false;
            continue;
        }
        const int digit = uni_decimal_value(c);
        if (digit < 0) dz_throw(DZ_VALUE_ERROR, "invalid literal for int() with base 10: '%s'", dz_encode(text));
        if (value != 0 || digit != 0) {
            if (significant >= 18) dz_throw(DZ_OTHER_ERROR, "number too long for the port: '%s'", dz_encode(text));
            significant++;
        }
        value = value * 10 + digit;
        previous_digit = true;
    }
    if (!previous_digit) dz_throw(DZ_VALUE_ERROR, "invalid literal for int() with base 10: '%s'", dz_encode(text));
    return negative ? -value : value;
}

Str py_from_int(long long value) {
    char digits[32];
    snprintf(digits, sizeof digits, "%lld", value);
    return dz_S(digits);
}

// ---- hash maps --------------------------------------------------------------

static uint32_t hash_of(const void *key, size_t size) {
    const unsigned char *p = key;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < size; i++) h = (h ^ p[i]) * 16777619u;
    return h;
}

static void *map_alloc(const dz_map *map, size_t size) { return map->arena ? dz_arena_alloc(map->arena, size) : dz_talloc(size); }

dz_val *map_find(const dz_map *map, const void *key, size_t size) {
    if (map->cap == 0) return NULL;
    const uint32_t hash = hash_of(key, size);
    for (uint32_t i = hash & (map->cap - 1);; i = (i + 1) & (map->cap - 1)) {
        dz_slot *slot = &map->slots[i];
        if (!slot->key) return NULL;
        if (slot->hash == hash && slot->size == size && memcmp(slot->key, key, size) == 0) return &slot->val;
    }
}

dz_val *map_at(dz_map *map, const void *key, size_t size, bool *fresh) {
    dz_val *found = map_find(map, key, size);
    if (fresh) *fresh = !found;
    if (found) return found;
    if ((map->n + 1) * 4 > map->cap * 3) {
        const uint32_t old_cap = map->cap;
        dz_slot *old = map->slots;
        map->cap = old_cap ? old_cap * 2 : 16;
        map->slots = map_alloc(map, map->cap * sizeof(dz_slot));
        for (uint32_t k = 0; k < old_cap; k++) {
            if (!old[k].key) continue;
            uint32_t i = old[k].hash & (map->cap - 1);
            while (map->slots[i].key) i = (i + 1) & (map->cap - 1);
            map->slots[i] = old[k];
        }
    }
    const uint32_t hash = hash_of(key, size);
    uint32_t i = hash & (map->cap - 1);
    while (map->slots[i].key) i = (i + 1) & (map->cap - 1);
    void *copy = map_alloc(map, size + 4);               // never NULL, and zero-terminated for C strings
    memcpy(copy, key, size);
    map->slots[i] = (dz_slot){copy, (uint32_t)size, hash, {0}};
    map->n++;
    return &map->slots[i].val;
}
