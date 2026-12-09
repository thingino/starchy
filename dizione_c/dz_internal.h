// Shared by the files of the C port of dizione. Not a public header.
//
// The port follows tests/reference/dizione_cpp file by file and function by function, so the two can
// be read side by side; comments here only say what differs from the C++.
//
// Memory: results live in a scratch arena (dz_talloc) that dz_phonemize empties when it
// returns, so nothing is freed one by one. What a phonemizer keeps is copied to its own arena.
// Errors: the C++ exceptions are dz_throw, a longjmp to the public function that was called.
#pragma once
#include "dz.h"
#include <setjmp.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef uint32_t c32;

// A string: a view of code points (see below).
typedef struct {
    const c32 *p;
    long n;
} Str;

// ---- memory -----------------------------------------------------------------
typedef struct dz_block dz_block;
typedef struct {
    dz_block *head;
    size_t used, cap;           // of the head block
} dz_arena;

void *dz_arena_alloc(dz_arena *arena, size_t size);     // 8-byte aligned, zeroed
void dz_arena_free(dz_arena *arena);
void *dz_talloc(size_t size);                           // scratch arena
void dz_tmp_reset(void);
// What the scratch arena holds at one moment; dz_tmp_keep frees everything it got since,
// except `text`, which it moves when it has to. A long text rewritten a hundred times over
// would otherwise keep every version until the end of the call.
typedef struct {
    dz_block *head;
    size_t used;
} dz_mark;
dz_mark dz_tmp_mark(void);
Str dz_tmp_keep(dz_mark mark, Str text);
// Vectors are {T *p; long n, cap;} in the scratch arena; cap 0 with items is a view, copied
// before it grows. dz_grow makes room for one more item.
void dz_grow(void *items, long n, long *cap, size_t item_size);
#define VPUSH(v, x) \
    do { \
        __typeof__(*(v).p) vpush_item_ = (x);       /* first: `x` may read the vector */ \
        if ((v).n >= (v).cap) dz_grow(&(v).p, (v).n, &(v).cap, sizeof *(v).p); \
        (v).p[(v).n++] = vpush_item_; \
    } while (0)

// ---- errors -----------------------------------------------------------------
enum { DZ_VALUE_ERROR = 1, DZ_KEY_ERROR, DZ_INDEX_ERROR, DZ_OTHER_ERROR, DZ_PATTERN_ERROR, DZ_STEP_LIMIT };
extern jmp_buf *dz_jmp;         // where dz_throw goes
extern int dz_error_kind;
extern char dz_error_text[512];
_Noreturn void dz_throw(int kind, const char *format, ...) __attribute__((format(printf, 2, 3)));

// ---- strings: code points, as Python has them (text.h) ---------------------------
// A Str is a view; the functions that build a new string put it in the scratch arena.
typedef struct {
    Str *p;
    long n, cap;
} StrVec;
typedef struct {
    c32 *p;
    long n, cap;
} StrBuf;

#define L(s) ((Str){U"" s, (long)(sizeof(U"" s) / sizeof(c32)) - 1})
#define SL(s) {U"" s, (long)(sizeof(U"" s) / sizeof(c32)) - 1}      // in a static initializer
#define NOSTR ((Str){NULL, -1})                                     // an optional string that is absent

Str dz_decode(const char *utf8, size_t size);
char *dz_encode(Str text);                              // NUL-terminated, in the scratch arena
size_t dz_utf8(char *out, c32 code);                    // bytes written (up to 4)
Str dz_S(const char *utf8);
Str dz_dup(dz_arena *arena, Str text);
void sb_put(StrBuf *out, c32 c);
void sb_add(StrBuf *out, Str text);
static inline Str sb_str(const StrBuf *b) { return (Str){b->p, b->n}; }
Str dz_catn(long count, const Str *parts);
#define CAT(...) dz_catn((long)(sizeof((Str[]){__VA_ARGS__}) / sizeof(Str)), (Str[]){__VA_ARGS__})
static inline Str str1(const c32 *c) { return (Str){c, 1}; }
Str str_char(c32 c);
static inline bool str_eq(Str a, Str b) { return a.n == b.n && (a.n <= 0 || memcmp(a.p, b.p, (size_t)a.n * sizeof(c32)) == 0); }
int str_cmp(Str a, Str b);
// text.substr(start, count) and text.substr(start), both clamped
static inline Str str_sub(Str t, long start, long count) {
    if (start > t.n) start = t.n;
    if (count > t.n - start) count = t.n - start;
    return (Str){t.p + start, count};
}
static inline Str str_from(Str t, long start) { return str_sub(t, start, t.n); }
long str_find(Str text, Str part, long from);           // -1 when absent
long str_rfind(Str text, Str part);
long str_chr(Str text, c32 c);
// True when `word` is one of the words of `list` (separated by single spaces).
bool word_in(Str word, const c32 *list);
bool str_any(Str value, const c32 *const *options);     // NULL-terminated list
#define ONE_OF(value, ...) str_any(value, (const c32 *const[]){__VA_ARGS__, NULL})

bool uni_is_alpha(c32 c);
bool uni_is_decimal(c32 c);
bool uni_is_digit(c32 c);
bool uni_is_numeric(c32 c);
bool uni_is_alnum(c32 c);
bool uni_is_space(c32 c);
bool uni_is_upper(c32 c);
bool uni_is_lower(c32 c);
bool uni_is_title(c32 c);
static inline bool uni_is_word(c32 c) { return c == '_' || uni_is_alnum(c); }
int uni_decimal_value(c32 c);
int uni_combining(c32 c);
c32 uni_simple_lower(c32 c);
bool uni_sre_cased(c32 c);
const uint32_t *uni_extra_cases(c32 lower, size_t *count);
Str uni_nfkc(Str text);
Str uni_nfkd(Str text);

#define PY_NONE 0x7fffffffL
Str py_lower(Str text);
Str py_upper(Str text);
bool py_isalpha(Str text);
bool py_isdigit(Str text);
bool py_isalnum(Str text);
bool py_isupper(Str text);
bool py_islower(Str text);
bool py_isspace(Str text);
bool py_is_ascii(Str text);
c32 py_at(Str text, long index);
Str py_slice(Str text, long start, long stop);
Str py_strip(Str text);
Str py_lstrip(Str text);
Str py_rstrip(Str text);
Str py_strip_chars(Str text, Str chars);
Str py_lstrip_chars(Str text, Str chars);
Str py_rstrip_chars(Str text, Str chars);
StrVec py_split(Str text);
StrVec py_split_sep(Str text, Str sep, long maxsplit);
StrVec py_splitlines(Str text);
Str py_join(Str sep, StrVec parts);
static inline bool py_startswith(Str t, Str prefix) { return t.n >= prefix.n && str_eq(str_sub(t, 0, prefix.n), prefix); }
static inline bool py_endswith(Str t, Str suffix) { return t.n >= suffix.n && str_eq(str_from(t, t.n - suffix.n), suffix); }
static inline bool py_contains(Str t, Str part) { return str_find(t, part, 0) >= 0; }
static inline bool py_has(Str t, c32 c) { return str_chr(t, c) >= 0; }
Str py_replace(Str text, Str old_part, Str new_part, long count);
Str py_ljust(Str text, long width, c32 fill);
Str py_repeat(Str text, long count);
typedef struct {
    Str head, sep, tail;
} PyParts;
PyParts py_partition(Str text, Str sep);
PyParts py_rpartition(Str text, Str sep);
long long py_to_int(Str text);
Str py_from_int(long long value);

// ---- hash maps: keys are byte strings, kept where the map says ---------------------
typedef union {
    void *p;
    double d;
    long long i;
} dz_val;
typedef struct {
    const void *key;            // NULL: empty slot
    uint32_t size, hash;
    dz_val val;
} dz_slot;
typedef struct {
    dz_slot *slots;
    uint32_t cap, n;
    dz_arena *arena;            // NULL: the scratch arena
} dz_map;
dz_val *map_find(const dz_map *map, const void *key, size_t size);
// The value of `key`, added (zero) when missing; *fresh says which.
dz_val *map_at(dz_map *map, const void *key, size_t size, bool *fresh);
static inline dz_val *smap_find(const dz_map *map, Str key) { return map_find(map, key.p, (size_t)key.n * sizeof(c32)); }
static inline dz_val *smap_at(dz_map *map, Str key, bool *fresh) { return map_at(map, key.p, (size_t)key.n * sizeof(c32), fresh); }
static inline dz_val *cmap_find(const dz_map *map, const char *key) { return map_find(map, key, strlen(key)); }
static inline dz_val *cmap_at(dz_map *map, const char *key, bool *fresh) { return map_at(map, key, strlen(key), fresh); }

// ---- patterns (pyre.h) -------------------------------------------------------------
#define RE_IGNORECASE 2
#define RE_ASCII 256
typedef struct dz_re dz_re;
typedef struct {
    bool ok;
    Str text;
    long *spans;
    const dz_re *re;
} Match;
typedef struct {
    Match *p;
    long n, cap;
} MatchVec;
typedef Str (*re_fn)(const Match *match, void *user);

// Compiled patterns are kept until the process ends (re_free for those built per phonemizer).
dz_re *re_compile(const char *pattern, int flags);
void re_free(dz_re *re);
int re_groups(const dz_re *re);
Match re_search(const dz_re *re, Str text, long position);
Match re_match(const dz_re *re, Str text, long position);
Match re_fullmatch(const dz_re *re, Str text);
MatchVec re_finditer(const dz_re *re, Str text);
StrVec re_findall(const dz_re *re, Str text);
StrVec re_split(const dz_re *re, Str text);
Str re_sub(const dz_re *re, Str replacement, Str text);
Str re_sub_with(const dz_re *re, re_fn function, void *user, Str text);
bool m_has(const Match *m, int group);
Str m_group(const Match *m, int group);                 // empty when the group took no part
long m_start(const Match *m, int group);
long m_end(const Match *m, int group);
int m_name(const Match *m, const char *name);           // group number, -1 when unknown
static inline Str m_named(const Match *m, const char *name) { return m_group(m, m_name(m, name)); }
char *re_escape(Str text);
void re_record(bool on);                                // for the tests: list the patterns compiled
void re_recorded(void (*each)(const char *pattern, int flags, void *user), void *user);
// A pattern compiled once, where it is used.
#define RX(pattern) \
    ({ \
        static dz_re *re_once_; \
        if (!re_once_) re_once_ = re_compile(pattern, 0); \
        (const dz_re *)re_once_; \
    })
#define RXI(pattern) \
    ({ \
        static dz_re *re_once_; \
        if (!re_once_) re_once_ = re_compile(pattern, RE_IGNORECASE); \
        (const dz_re *)re_once_; \
    })

// ---- JSON (json.h) -----------------------------------------------------------------
typedef struct JsonValue JsonValue;
typedef struct {
    const char *key;
    JsonValue *value;
} JsonMember;
struct JsonValue {
    enum { JSON_NULL, JSON_BOOL, JSON_INT, JSON_FLOAT, JSON_STRING, JSON_ARRAY, JSON_OBJECT } kind;
    bool boolean;
    long long integer;
    double number;
    const char *string;         // UTF-8
    size_t string_size;
    JsonValue **items;
    JsonMember *members;
    long count;                 // of items or members
};
const JsonValue *json_parse(const char *text, size_t size);     // in the scratch arena
const JsonValue *json_find(const JsonValue *object, const char *key);
const JsonValue *json_at(const JsonValue *object, const char *key);    // KeyError when missing

// ---- phones (symbols.h) --------------------------------------------------------------
// A phone is its symbol id: every rule gives phones of the inventory.
enum {
    PH_PAD, PH_BOS, PH_EOS, PH_SP, PH_UNK,
    PH_FIRST_MARK = 5,          // , . ? ! ; : " ' ( ) — …
    PH_FIRST_PHONE = 17,
    C_P = 17, C_B, C_T, C_D, C_K, C_G, C_F, C_V, C_TH, C_DH, C_S, C_Z, C_SH, C_ZH, C_H,
    C_M, C_N, C_NG, C_L, C_R, C_J, C_W, C_CH, C_JH, C_FLAP, C_GLOTTAL,
    PH_FIRST_VOWEL = 43,
    V_SCHWA = 43,   // ə
    V_A_TURNED,     // ɐ
    V_SCHWA_R,      // ɚ
    V_I_BARRED,     // ᵻ
    V_I_SMALL,      // ɪ
    V_I,            // i
    V_I_LONG,       // iː
    V_E_OPEN,       // ɛ
    V_AE,           // æ
    V_V_TURNED,     // ʌ
    V_A_LONG,       // ɑː
    V_O_OPEN,       // ɔ
    V_O_OPEN_LONG,  // ɔː
    V_UPSILON,      // ʊ
    V_U_LONG,       // uː
    V_E_REV_LONG,   // ɜː
    V_EI,           // eɪ
    V_AI,           // aɪ
    V_OI,           // ɔɪ
    V_OU,           // oʊ
    V_AU,           // aʊ
    V_IA,           // iə
    V_O_LONG,       // oː
    V_AR,           // ɑːɹ
    V_OR_OPEN,      // ɔːɹ
    V_OR,           // oːɹ
    V_IR,           // ɪɹ
    V_ER,           // ɛɹ
    V_UR,           // ʊɹ
    V_AIR,          // aɪɚ
    V_AIA,          // aɪə
    V_EL,           // əl
    V_N_SYLLABIC,   // n̩
    PH_COUNT = 76,
};
extern const char *const dz_symbols[PH_COUNT];
int dz_symbol_id(const char *symbol, size_t size);       // -1 when it is not one
static inline bool is_phone(int id) { return id >= PH_FIRST_PHONE; }
static inline bool is_vowel(int id) { return id >= PH_FIRST_VOWEL; }
static inline bool is_punctuation(int id) { return id >= PH_FIRST_MARK && id < PH_FIRST_PHONE; }

typedef struct {
    uint8_t id;
    int8_t stress;
} Phone;
typedef struct {
    Phone *p;
    long n, cap;                // n == -1: no pronunciation (an empty std::optional)
} Phones;
#define NOPHONES ((Phones){NULL, -1, 0})
static inline bool ph_has(Phones phones) { return phones.n >= 0; }
Phones ph_copy(Phones phones);                          // in the scratch arena
Phones ph_dup(dz_arena *arena, Phones phones);
Phones ph_cat(Phones a, Phones b);
static inline void ph_put(Phones *out, int id, int stress) { VPUSH(*out, ((Phone){(uint8_t)id, (int8_t)stress})); }

// ---- convert.h, align.h -----------------------------------------------------------------
typedef struct {
    const char **p;             // ARPABET symbols, NUL-terminated
    long n, cap;
} Symbols;
bool is_arpabet(Symbols symbols);
char *ph_to_text(Phones phones);
Phones ph_from_text(const char *text, size_t size);     // ValueError for a symbol outside the inventory
typedef struct dz_aligner dz_aligner;
dz_aligner *aligner_new(dz_arena *arena, const JsonValue *table);
// One run of letters per symbol; false when the word is too long for the pronunciation.
bool aligner_align(const dz_aligner *aligner, Str word, Symbols symbols, StrVec *runs);
Phones convert(Str word, Symbols arpabet, const StrVec *runs);
Phones settle_stress(Phones phones);

// ---- tables.h ------------------------------------------------------------------------------
typedef struct {
    long number;
    StrVec columns;
} Row;
typedef struct {
    Row *p;
    long n, cap;
} RowVec;
Str table_text(const char *name);
RowVec table_rows(const char *name);
typedef struct {
    bool arpabet;
    Symbols symbols;
    Phones phones;
} Pronunciation;
typedef struct {
    const char *kind;           // stress class
    Phones form;
    Phones final_form;          // or NOPHONES
} FunctionWord;
typedef struct {
    const char *kind;
    Phones *forms;
    long n_forms;
    Phones final_form;
} Phrase;
typedef struct {
    Pronunciation *spoken;
    long n;
} Name;
// Each fills a map of the phonemizer's arena: word -> FunctionWord *, "word word" -> Phrase *,
// word -> Pronunciation *, "word word" -> Name *, column 0 -> Str * (column 1).
void table_function_words(dz_arena *arena, dz_map *out);
void table_phrases(dz_arena *arena, dz_map *out, long *longest);
void table_pronunciations(dz_arena *arena, dz_map *out, const char *name);
void table_names(dz_arena *arena, dz_map *out, const char *name);
void table_mapping(dz_arena *arena, dz_map *out, const char *name);

// ---- g2p.h -----------------------------------------------------------------------------------
typedef struct dz_g2p dz_g2p;
dz_g2p *g2p_new(dz_arena *arena, const JsonValue *settings, const uint8_t *q8, size_t q8_size);
Str g2p_spellable(const dz_g2p *model, Str word);
Symbols g2p_predict(dz_g2p *model, Str word);
void g2p_free(dz_g2p *model);

// ---- homographs.h -------------------------------------------------------------------------------
typedef struct dz_homographs dz_homographs;
dz_homographs *homographs_new(dz_arena *arena, const JsonValue *data);
bool homographs_covers(const dz_homographs *h, Str word);
// The reading of tokens[index] as phones text; *plural: the -s ending has to be added.
const char *homographs_pronounce(const dz_homographs *h, Str word, StrVec tokens, long index, bool joined, bool *plural);

// ---- morphology.h, sentence.h ------------------------------------------------------------------------
typedef Phones (*Lookup)(void *user, Str word);
Phones morph_join(Phones stem, Phones ending);
Phones morph_plural(Phones stem);
Phones morph_compound(Phones first, Phones second);
Phones morph_derive(Str word, Lookup lookup, Lookup part, void *user, int depth);

typedef struct {
    Str word;
    Phones phones;
    const char *kind;
    Phones final_form;          // or NOPHONES
    bool attach;
    const char *source;
} Unit;
typedef struct {
    Unit *p;
    long n, cap;
} UnitVec;
typedef struct {
    Phones *p;
    long n, cap;
} PhonesVec;
Phones sentence_promote(Phones phones);
void sentence_stress_clause(UnitVec *units);
void sentence_join_clause(UnitVec *units);
PhonesVec sentence_groups(UnitVec units);

// ---- normalize.h ---------------------------------------------------------------------------------------
typedef struct {
    bool punct;
    Str mark;
    Str text;
    bool attach;
    Str raw;
    bool spell;
    Phones phones;              // or NOPHONES
} Token;
typedef struct {
    Token *p;
    long n, cap;
} TokenVec;

// A whole number of any length: its digits, no leading zeros.
typedef struct {
    const char *digits;
    long n;
} Number;
static inline bool number_fits(Number v) { return v.n <= 18; }
long long number_value(Number v);
static inline bool number_is(Number v, long long other) { return number_fits(v) && number_value(v) == other; }
Number number_of(Str text);
Str cardinal(long long number);
Str cardinal_of(Number number);
Str ordinal(long long number);
Str ordinal_number(Number number);
Str digits_words(Str text, Str zero);
Str year_words(long long number);
Str pairs_words(long long number);
Str number_words(Str text);
Str duration_words(long long hours, long long minutes, long long seconds);
Str plural_of(Str words);
Str fraction_words(long long top, long long bottom, bool article);

#define K_SPELL 0xE000
#define K_END 0xE001
#define K_INLINE 0xE003
#define K_FORMULA_SIGN 0xE004
#define K_ANGLE_MARK 0xE005
#define K_IS 0xE006
#define K_INLINE_BASE 0xE100
#define DZ_SPELL "\\U0000E000"
#define DZ_END "\\U0000E001"
#define DZ_INLINE "\\U0000E003"
#define DZ_IS "\\U0000E006"
#define DZ_MONTHS \
    "January|February|March|April|May|June|July|August|September|October|November|December" \
    "|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec"
#define DZ_DAYS "Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|Thurs|Thur|Tues|Mon|Tue|Wed|Thu|Fri|Sat|Sun"

Str spelled(Str letters);
StrVec words_before(Str text, long position, long count);
const char *identifier(Str text, long position);        // "" when the words say nothing
bool short_number(Str text);
Str without_angles(Str text);
extern const c32 dz_sentence_starters[];
extern const c32 dz_capital_words[];

typedef struct {
    Str written;
    Phones phones;
} Inline;
typedef struct dz_normalizer {
    struct dz_phonemizer *owner;                        // answers is_word
    dz_map abbreviations;       // key -> Str[2]: when, words
    dz_map units, exact_units;  // key -> Str[2]: singular, plural
    dz_map chat;                // key -> Str *
    dz_map replies;             // a set
    dz_map endings;             // key -> Str *
    dz_re *unit, *unit_after, *unit_or_scale_after;
    dz_arena inline_arena;      // the inline pronunciations of the text being rewritten
    Inline *inline_p;
    long inline_n, inline_cap;
    bool day_first, dated;
} dz_normalizer;
void normalizer_init(dz_normalizer *n, dz_arena *arena, struct dz_phonemizer *owner);
void normalizer_free(dz_normalizer *n);
TokenVec normalizer_tokens(dz_normalizer *n, Str text);
Str normalizer_rewrite(dz_normalizer *n, Str text);
Str normalizer_figures(dz_normalizer *n, Str text);
Str normalizer_vulgar(dz_normalizer *n, const Match *m);
Str normalizer_square(dz_normalizer *n, const Match *m);
Str normalizer_day_range(dz_normalizer *n, const Match *m);
Str normalizer_address(dz_normalizer *n, const Match *m);
Str normalizer_inline_phones(dz_normalizer *n, const Match *m);
Str normalizer_dotted(dz_normalizer *n, const Match *m, Str text);
Str normalizer_abbreviation(dz_normalizer *n, const Match *m, Str text);
Str normalizer_glued(dz_normalizer *n, const Match *m);
Str normalizer_number(dz_normalizer *n, const Match *m, Str text);

// ---- the phonemizer (dizione.h) ----------------------------------------------------------------------------
bool dz_is_word(struct dz_phonemizer *p, Str word);
dz_normalizer *dz_normalizer_of(struct dz_phonemizer *p);
// (phones, source) for one spelling in lower case.
Phones dz_word(struct dz_phonemizer *p, Str word, const char **source);
