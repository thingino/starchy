// The phone inventory, the letter-to-phoneme aligner and the rules that turn one CMUdict
// pronunciation into phones (symbols.cpp, align.cpp and convert.cpp of the C++ port).
#include "dz_internal.h"
#include <stdlib.h>

// ---- symbols ----------------------------------------------------------------

// "n" with the syllabic mark below it (U+0329), written in bytes so that the
// mark cannot be lost in an editor.
#define SYLLABIC_N "n\xCC\xA9"

const char *const dz_symbols[PH_COUNT] = {
    "<pad>", "<bos>", "<eos>", "<sp>", "<unk>",
    ",", ".", "?", "!", ";", ":", "\"", "'", "(", ")", "—", "…",
    "p", "b", "t", "d", "k", "ɡ", "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "h",
    "m", "n", "ŋ", "l", "ɹ", "j", "w", "tʃ", "dʒ", "ɾ", "ʔ",
    "ə", "ɐ", "ɚ", "ᵻ", "ɪ", "i", "iː", "ɛ", "æ", "ʌ", "ɑː", "ɔ", "ɔː", "ʊ", "uː", "ɜː",
    "eɪ", "aɪ", "ɔɪ", "oʊ", "aʊ", "iə", "oː",
    "ɑːɹ", "ɔːɹ", "oːɹ", "ɪɹ", "ɛɹ", "ʊɹ", "aɪɚ", "aɪə", "əl", SYLLABIC_N,
};

int dz_symbol_id(const char *symbol, size_t size) {
    for (int id = 0; id < PH_COUNT; id++) {
        if (strlen(dz_symbols[id]) == size && memcmp(dz_symbols[id], symbol, size) == 0) return id;
    }
    return -1;
}

Phones ph_copy(Phones phones) {
    if (phones.n <= 0) return (Phones){NULL, phones.n < 0 ? -1 : 0, 0};
    Phones out = {dz_talloc((size_t)phones.n * sizeof(Phone)), phones.n, phones.n};
    memcpy(out.p, phones.p, (size_t)phones.n * sizeof(Phone));
    return out;
}

Phones ph_dup(dz_arena *arena, Phones phones) {
    if (phones.n <= 0) return (Phones){NULL, phones.n < 0 ? -1 : 0, 0};
    Phones out = {dz_arena_alloc(arena, (size_t)phones.n * sizeof(Phone)), phones.n, 0};
    memcpy(out.p, phones.p, (size_t)phones.n * sizeof(Phone));
    return out;
}

Phones ph_cat(Phones a, Phones b) {
    const long na = a.n > 0 ? a.n : 0, nb = b.n > 0 ? b.n : 0;
    Phones out = {dz_talloc((size_t)(na + nb + 1) * sizeof(Phone)), na + nb, na + nb + 1};
    if (na) memcpy(out.p, a.p, (size_t)na * sizeof(Phone));
    if (nb) memcpy(out.p + na, b.p, (size_t)nb * sizeof(Phone));
    return out;
}

char *ph_to_text(Phones phones) {
    char *out = dz_talloc((size_t)(phones.n > 0 ? phones.n : 0) * 12 + 1);
    size_t at = 0;
    for (long k = 0; k < phones.n; k++) {
        if (k != 0) out[at++] = ' ';
        const char *mark = phones.p[k].stress == 1 ? "ˈ" : phones.p[k].stress == 2 ? "ˌ" : "";
        const char *phone = dz_symbols[phones.p[k].id];
        memcpy(out + at, mark, strlen(mark));
        at += strlen(mark);
        memcpy(out + at, phone, strlen(phone));
        at += strlen(phone);
    }
    out[at] = 0;
    return out;
}

Phones ph_from_text(const char *text, size_t size) {
    Phones phones = {0};
    const StrVec units = py_split(dz_decode(text, size));
    for (long k = 0; k < units.n; k++) {
        const Str unit = units.p[k];
        const int stress = unit.p[0] == 0x2C8 ? 1 : unit.p[0] == 0x2CC ? 2 : 0;
        const char *phone = dz_encode(stress != 0 ? str_from(unit, 1) : unit);
        const int id = dz_symbol_id(phone, strlen(phone));
        if (!is_phone(id)) dz_throw(DZ_VALUE_ERROR, "'%s' is not a phone of the inventory", phone);
        if (stress != 0 && !is_vowel(id)) dz_throw(DZ_VALUE_ERROR, "stress mark on the consonant '%s'", phone);
        ph_put(&phones, id, stress);
    }
    return phones;
}

// ---- ARPABET ------------------------------------------------------------------

static const char *const arpa_vowel_names[] = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"};
static const int full_vowel_phones[] = {V_A_LONG, V_AE, V_V_TURNED, V_O_OPEN_LONG, V_AU, V_AI, V_E_OPEN, V_E_REV_LONG, V_EI, V_I_SMALL,
                                        V_I_LONG, V_OU, V_OI, V_UPSILON, V_U_LONG};
static const char *const consonant_names[] = {"B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG", "P", "R", "S",
                                              "SH", "T", "TH", "V", "W", "Y", "Z", "ZH"};
static const int consonant_phones[] = {C_B, C_CH, C_D, C_DH, C_F, C_G, C_H, C_JH, C_K, C_L, C_M, C_N, C_NG, C_P, C_R, C_S,
                                       C_SH, C_T, C_TH, C_V, C_W, C_J, C_Z, C_ZH};

static int index_of(const char *const *names, int count, const char *name) {
    for (int k = 0; k < count; k++) {
        if (strcmp(names[k], name) == 0) return k;
    }
    return -1;
}

static int arpa_vowel(const char *base) { return index_of(arpa_vowel_names, 15, base); }
static int arpa_consonant(const char *base) { return index_of(consonant_names, 24, base); }

// An ARPABET symbol without its stress digit.
static char *arpabet_base(const char *symbol) {
    size_t end = strlen(symbol);
    while (end > 0 && (symbol[end - 1] == '0' || symbol[end - 1] == '1' || symbol[end - 1] == '2')) end--;
    char *out = dz_talloc(end + 1);
    memcpy(out, symbol, end);
    return out;
}

bool is_arpabet(Symbols symbols) {
    if (symbols.n == 0) return false;
    for (long k = 0; k < symbols.n; k++) {
        const char *symbol = symbols.p[k];
        if (arpa_consonant(symbol) >= 0) continue;
        const size_t n = strlen(symbol);                // a vowel with exactly one stress digit
        if (n < 2 || (symbol[n - 1] != '0' && symbol[n - 1] != '1' && symbol[n - 1] != '2')) return false;
        char base[8];
        if (n - 1 >= sizeof base) return false;
        memcpy(base, symbol, n - 1);
        base[n - 1] = 0;
        if (arpa_vowel(base) < 0) return false;
    }
    return true;
}

// ---- the aligner ----------------------------------------------------------------

#define MAX_RUN 4L
#define UNSEEN (-14.0)
#define LOW (-1e18)

struct dz_aligner {
    dz_map table;               // phoneme -> dz_map * (letters -> log probability)
};

dz_aligner *aligner_new(dz_arena *arena, const JsonValue *table) {
    dz_aligner *aligner = dz_arena_alloc(arena, sizeof(dz_aligner));
    aligner->table.arena = arena;
    for (long k = 0; k < table->count && table->members; k++) {
        const JsonMember *phone = &table->members[k];
        bool fresh;
        dz_val *slot = cmap_at(&aligner->table, phone->key, &fresh);
        if (fresh) {
            dz_map *runs = dz_arena_alloc(arena, sizeof(dz_map));
            runs->arena = arena;
            slot->p = runs;
        }
        dz_map *runs = slot->p;
        const JsonValue *object = phone->value;
        for (long r = 0; r < object->count && object->members; r++) {
            dz_val *value = smap_at(runs, dz_S(object->members[r].key), &fresh);
            if (fresh) value->d = object->members[r].value->number;       // the first of two wins
        }
    }
    return aligner;
}

static double score(const dz_map *runs, Str run) {
    if (runs) {
        const dz_val *value = smap_find(runs, run);
        if (value) return value->d;
    }
    return UNSEEN - 2.0 * (double)labs(run.n - 1);
}

bool aligner_align(const dz_aligner *aligner, Str word, Symbols symbols, StrVec *runs_out) {
    const long letters = word.n, count = symbols.n;
    if (count == 0 || letters > MAX_RUN * count) return false;
    const long columns = letters + 1;
    double *best = dz_talloc((size_t)((count + 1) * columns) * sizeof(double));
    long *step = dz_talloc((size_t)((count + 1) * columns) * sizeof(long));
    for (long k = 0; k < (count + 1) * columns; k++) best[k] = LOW;
    best[0] = 0.0;
    for (long j = 1; j <= count; j++) {
        const dz_val *known = cmap_find(&aligner->table, arpabet_base(symbols.p[j - 1]));
        const dz_map *phone = known ? known->p : NULL;
        const double *previous = best + (j - 1) * columns;
        double *row = best + j * columns;
        long *trace = step + j * columns;
        for (long i = 0; i <= letters; i++) {
            for (long k = 0; k <= (MAX_RUN < i ? MAX_RUN : i); k++) {
                if (previous[i - k] > LOW) {
                    const double value = previous[i - k] + score(phone, str_sub(word, i - k, k));
                    if (value > row[i]) {
                        row[i] = value;
                        trace[i] = k;
                    }
                }
            }
        }
    }
    if (best[count * columns + letters] <= LOW) return false;
    StrVec runs = {dz_talloc((size_t)count * sizeof(Str)), count, count};
    long i = letters;
    for (long j = count; j >= 1; j--) {
        const long k = step[j * columns + i];
        runs.p[j - 1] = str_sub(word, i - k, k);
        i -= k;
    }
    *runs_out = runs;
    return true;
}

// ---- convert --------------------------------------------------------------------

#define NO_STRESS (-1)          // a symbol without a stress digit

static bool sym_any(const char *value, const char *const *options) {
    for (; *options; options++) {
        if (strcmp(value, *options) == 0) return true;
    }
    return false;
}
#define SYM_IN(value, ...) sym_any(value, (const char *const[]){__VA_ARGS__, NULL})
#define IS(a, b) (strcmp(a, b) == 0)

static bool is_sibilant(const char *base) { return SYM_IN(base, "S", "Z", "SH", "ZH", "CH", "JH"); }

static bool vowel_letter(c32 c) { return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y'; }

static Str vowel_letters(Str run) {
    StrBuf out = {0};
    for (long k = 0; k < run.n; k++) {
        if (vowel_letter(run.p[k])) sb_put(&out, run.p[k]);
    }
    return sb_str(&out);
}

// The aligned pronunciation of one word and the questions the rules ask of it.
typedef struct {
    Str word;
    const char **bases;
    int *stress;
    bool aligned;
    Str *runs;
    long *starts;
    long count;
} Word;

static _Noreturn void out_of_range(long i, long size) {
    dz_throw(DZ_OTHER_ERROR, "vector::_M_range_check: __n (which is %zu) >= this->size() (which is %zu)", (size_t)i, (size_t)size);
}

// The symbol at `i`, empty outside the word (Python: None).
static const char *base(const Word *w, long i) { return i >= 0 && i < w->count ? w->bases[i] : ""; }
static bool exists(const Word *w, long i) { return i >= 0 && i < w->count; }
static bool vowel(const Word *w, long i) { return exists(w, i) && arpa_vowel(w->bases[i]) >= 0; }
static bool stressed(const Word *w, long i) { return w->stress[i] > 0; }
static bool unstressed(const Word *w, long i) { return vowel(w, i) && !stressed(w, i); }

static Str run(const Word *w, long i) {
    if (i < 0 || i >= w->count) out_of_range(i, w->count);
    return w->runs[i];
}

static Str letters(const Word *w, long i) { return vowel_letters(run(w, i)); }

// Spelling that precedes the letters of segment `i`.
static Str before(const Word *w, long i) {
    if (!w->aligned) return L("");
    if (i < 0 || i >= w->count) out_of_range(i, w->count);
    return py_slice(w->word, 0, w->starts[i]);
}

// Spelling that follows the letters of segment `i`.
static Str after(const Word *w, long i) {
    if (!w->aligned) return L("");
    if (i < 0 || i >= w->count) out_of_range(i, w->count);
    return py_slice(w->word, w->starts[i] + run(w, i).n, PY_NONE);
}

// True when exactly `symbols` follow segment `i` to the end of the word.
static bool ends_with_list(const Word *w, long i, const char *const *symbols) {
    long count = 0;
    while (symbols[count]) count++;
    if (w->count - (i + 1) != count) return false;
    for (long k = 0; k < count; k++) {
        if (!IS(w->bases[i + 1 + k], symbols[k])) return false;
    }
    return true;
}
#define ENDS_WITH(w, i, ...) ends_with_list(w, i, (const char *const[]){__VA_ARGS__, NULL})

static bool first_vowel(const Word *w, long i) {
    for (long k = 0; k < i && k < w->count; k++) {
        if (arpa_vowel(w->bases[k]) >= 0) return false;
    }
    return true;
}

// Stress of the next vowel, NO_STRESS when there is none.
static int next_vowel_stress(const Word *w, long i) {
    for (long j = i + 1; j < w->count; j++) {
        if (arpa_vowel(w->bases[j]) >= 0) return w->stress[j];
    }
    return NO_STRESS;
}

// Segment `i` is the "e" of an unstressed be-, de-, re- or pre-.
static bool weak_prefix(const Word *w, long i) {
    return w->aligned && first_vowel(w, i) && str_eq(letters(w, i), L("e")) &&
        (py_startswith(w->word, L("be")) || py_startswith(w->word, L("de")) || py_startswith(w->word, L("re")) ||
         py_startswith(w->word, L("pre"))) &&
        ONE_OF(before(w, i), U"b", U"d", U"r", U"pr");
}

// AO + R: "oː" for the FORCE set (more, four, door, port, story), "ɔː" for
// NORTH (for, short, war). General American merges them; the model has both
// tokens, so the choice follows the spelling.
static int north_or_force(const Word *w, long i, bool before_vowel) {
    if (!w->aligned) return V_O_OPEN_LONG;
    const Str spelled_ = letters(w, i);
    if (ONE_OF(spelled_, U"oa", U"oo", U"ou")) return V_O_LONG;
    if (!str_eq(spelled_, L("o"))) return V_O_OPEN_LONG;
    const Str r = run(w, i);
    // the letters after the "o", normally starting with "r"
    const Str tail = CAT(py_slice(r, str_find(r, L("o"), 0) + 1, PY_NONE), after(w, i));
    const Str rest = py_slice(tail, 1, PY_NONE);
    if (!before_vowel) {
        if (py_startswith(rest, L("e"))) return V_O_LONG;                       // more, store, before, ignored
        if (py_endswith(before(w, i), L("p")) && py_startswith(rest, L("t"))) return V_O_LONG;    // port, support, important
        // Words of the FORCE set written "or" before a consonant: they keep the
        // closer vowel that "more" and "four" have.
        static const Str force[] = {SL("forc"), SL("ford"), SL("sword"), SL("worn"), SL("torn"), SL("sworn"), SL("borne"), SL("shorn"),
                                    SL("pork"), SL("divorc")};
        for (size_t k = 0; k < sizeof force / sizeof *force; k++) {
            if (py_contains(w->word, force[k])) return V_O_LONG;
        }
        return V_O_OPEN_LONG;
    }
    if (py_startswith(rest, L("r"))) return V_O_OPEN_LONG;                      // horror, torrent
    if (ONE_OF(rest, U"y", U"ies", U"ied", U"a", U"as", U"ah", U"er", U"ers") || py_startswith(rest, L("ia")) ||
        py_startswith(rest, L("io")) || py_startswith(rest, L("iu")) || py_startswith(rest, L("ing")) || py_startswith(rest, L("age"))) {
        return V_O_LONG;                                                        // story, flora, memorial, boring, storage
    }
    return V_O_OPEN_LONG;
}

// A reduced vowel written "i": the barred i of "possible", "quality" and
// "terrify", the happy vowel of "beautiful", otherwise ɪ.
static int weak_i(const Word *w, long i) {
    const char *nxt = base(w, i + 1), *nxt2 = base(w, i + 2);
    if (IS(nxt, "F") && IS(nxt2, "AH") && IS(base(w, i + 3), "L")) return V_I;
    if ((IS(nxt, "T") && IS(nxt2, "IY")) || (IS(nxt, "B") && SYM_IN(nxt2, "AH", "L")) || (IS(nxt, "F") && IS(nxt2, "AY"))) return V_I_BARRED;
    if (IS(nxt, "T") && ENDS_WITH(w, i, "T") && SYM_IN(base(w, i - 1), "R", "ER") && py_endswith(w->word, L("ite"))) return V_I_BARRED;  // favorite
    return V_I_SMALL;
}

// A reduced vowel written "e" outside a weak prefix.
static int weak_e(const Word *w, long i) {
    const char *nxt = base(w, i + 1), *prev = base(w, i - 1);
    if (IS(nxt, "T") && (ENDS_WITH(w, i, "T") || ENDS_WITH(w, i, "T", "S"))) {
        return IS(prev, "L") ? V_SCHWA : IS(prev, "R") ? V_I_BARRED : V_I_SMALL;    // bracelet; secret; pocket, basket
    }
    if (IS(nxt, "S") && (ENDS_WITH(w, i, "S", "T") || ENDS_WITH(w, i, "S", "T", "L", "IY"))) return V_I_SMALL;   // nearest, honest, honestly
    if (IS(nxt, "JH")) return V_I_SMALL;                                        // college, knowledge
    if (IS(nxt, "K") && IS(base(w, i + 2), "T")) return V_E_OPEN;               // perfect, subject
    if (IS(nxt, "D") && ENDS_WITH(w, i, "D")) return V_I_SMALL;                 // naked, wicked
    return V_SCHWA;
}

// The vowel of "-ed" after t/d and of "-es" after a sibilant.
static bool inflection(const Word *w, long i) {
    if (i + 1 >= w->count || (w->aligned && !py_has(CAT(run(w, i), run(w, i + 1)), 'e'))) return false;
    const char *nxt = base(w, i + 1), *prev = base(w, i - 1);
    if (IS(nxt, "D") && SYM_IN(prev, "T", "D") && (ENDS_WITH(w, i, "D") || ENDS_WITH(w, i, "D", "L", "IY"))) return true;
    return IS(nxt, "Z") && is_sibilant(prev) && ENDS_WITH(w, i, "Z");
}

// An unstressed first vowel right before the stressed syllable: the weak
// prefixes of "before", "return", "expect", "enjoy". -1 if no rule applies.
static int first_syllable(const Word *w, long i) {
    if (!w->aligned || !first_vowel(w, i) || next_vowel_stress(w, i) <= 0) return -1;
    const Str word = w->word;
    if (i == 0 && py_startswith(word, L("e"))) {
        if (py_startswith(word, L("ex"))) return V_E_OPEN;
        const Str second = py_slice(word, 1, 2);
        if (ONE_OF(second, U"n", U"m", U"s") && py_slice(word, 2, 3).n != 0 && !vowel_letter(py_at(word, 2)) && py_at(word, 2) != py_at(word, 1)) {
            return V_E_OPEN;                                                    // enjoy, embrace, escape
        }
        return V_I_SMALL;                                                       // eleven, effect, enough
    }
    if (weak_prefix(w, i)) {
        if (py_startswith(word, L("pre")) || (py_startswith(word, L("be")) && ONE_OF(py_slice(word, 2, 3), U"c", U"g"))) {
            return V_I_SMALL;                                                   // prevent; because, began
        }
        return V_I_BARRED;                                                      // before, return, decide
    }
    if (str_eq(letters(w, i), L("i")) && py_startswith(word, L("di")) && word.n > 3 && !vowel_letter(py_at(word, 2)) && py_at(word, 2) != 's' &&
        vowel_letter(py_at(word, 3))) {
        return V_I_BARRED;                                                      // divide, direct
    }
    return -1;
}

// Quality of an unstressed AH or IH.
static int reduced(const Word *w, long i) {
    const char *name = w->bases[i];
    const Str spelled_ = letters(w, i);
    const char *nxt = base(w, i + 1), *prev = base(w, i - 1);
    if (IS(name, "IH") && IS(nxt, "NG")) return V_I_SMALL;
    if (inflection(w, i)) return V_I_BARRED;
    if (IS(name, "AH")) {
        if (IS(prev, "Y") && py_has(CAT(run(w, i - 1), run(w, i)), 'u')) return V_UPSILON;      // popular, document
        if (i == 0 && py_startswith(w->word, L("a"))) return V_A_TURNED;                         // about, again
        if (i == 0 && IS(nxt, "N") && py_startswith(w->word, L("un"))) return V_V_TURNED;        // until, unhappy
        if (str_eq(spelled_, L("a")) && ONE_OF(before(w, i), U"dis", U"mis", U"un", U"in", U"re", U"non", U"over", U"pre") &&
            py_startswith(run(w, i), L("a"))) {
            return V_A_TURNED;                                                  // disappoint, inability
        }
    }
    const int prefix = first_syllable(w, i);
    if (prefix >= 0) return prefix;
    if (str_eq(spelled_, L("e")) && SYM_IN(nxt, "K", "G") && py_startswith(run(w, i + 1), L("x")) && next_vowel_stress(w, i) > 0) {
        return V_E_OPEN;                                                        // unexpected, inexperienced
    }
    if (ONE_OF(spelled_, U"i", U"ai", U"ui", U"y")) return weak_i(w, i);
    if (str_eq(spelled_, L("e"))) return weak_e(w, i);
    if (str_eq(spelled_, L("a"))) {
        if (IS(nxt, "JH") || (IS(nxt, "N") && IS(base(w, i + 2), "JH"))) return V_I_SMALL;      // village, orange
        if (IS(nxt, "S") && ENDS_WITH(w, i, "S") && py_endswith(w->word, L("ace"))) return V_I_SMALL;    // palace, surface
        if (IS(name, "IH") && !(IS(nxt, "T") && ENDS_WITH(w, i, "T"))) return V_I_SMALL;         // character; but private
        return V_SCHWA;
    }
    if (IS(name, "AH") && IS(nxt, "M") && ENDS_WITH(w, i, "M") && py_endswith(w->word, L("ome"))) return V_V_TURNED;     // handsome, welcome
    return IS(name, "IH") && !ONE_OF(spelled_, U"o", U"u", U"ou") ? V_I_SMALL : V_SCHWA;
}

static Phone unstressed_iy(const Word *w, long i) {
    const char *nxt = base(w, i + 1);
    if (!exists(w, i + 1) || ENDS_WITH(w, i, "Z") || ENDS_WITH(w, i, "D")) return (Phone){V_I, 0};      // happy, stories, married
    if (vowel(w, i + 1)) return (Phone){IS(nxt, "IH") && IS(base(w, i + 2), "NG") ? V_I : V_I_SMALL, 0};  // carrying; video, earlier
    if (weak_prefix(w, i)) return next_vowel_stress(w, i) == 1 ? (Phone){V_I_BARRED, 0} : (Phone){V_I_LONG, 2};  // remind; reconsider
    return (Phone){V_I_SMALL, 0};                                               // anything, happiness
}

// t between a vowel (or r) and an unstressed vowel: water, city, party.
static void flap(Phones *out) {
    for (long k = 1; k + 1 < out->n; k++) {
        if (out->p[k].id != C_T) continue;
        const int before_ = out->p[k - 1].id, after_ = out->p[k + 1].id;
        const int stress = out->p[k + 1].stress;
        if ((!is_vowel(before_) && before_ != C_R) || before_ == V_N_SYLLABIC || before_ == V_EL || !is_vowel(after_) || after_ == V_N_SYLLABIC) {
            continue;
        }
        // A word-final "o" is weak whatever stress digit CMUdict gives it: potato, photo.
        const bool final_o = after_ == V_OU && (k + 2 == out->n || (k + 3 == out->n && out->p[k + 2].id == C_Z));
        if (stress != 0 && !final_o) continue;
        if ((after_ == V_SCHWA || after_ == V_SCHWA_R) && k + 2 < out->n && out->p[k + 2].id == C_N) continue;   // skeleton, important, pattern
        out->p[k].id = C_FLAP;
    }
}

// One primary stress per word, and no secondary stress on a syllable next to
// the primary one (weekend, notebook, important).
static void settle(Phones *out) {
    long *vowels = dz_talloc((size_t)(out->n + 1) * sizeof(long));
    long n_vowels = 0, last_primary = -1;
    for (long k = 0; k < out->n; k++) {
        if (is_vowel(out->p[k].id)) vowels[n_vowels++] = k;
    }
    for (long p = 0; p < n_vowels; p++) {
        if (out->p[vowels[p]].stress == 1) last_primary = p;
    }
    for (long p = 0; p < last_primary; p++) {
        if (out->p[vowels[p]].stress == 1) out->p[vowels[p]].stress = 2;
    }
    for (long position = 0; position < n_vowels; position++) {
        const long k = vowels[position];
        if (out->p[k].stress != 2) continue;
        const bool before_ = position > 0 && out->p[vowels[position - 1]].stress == 1;
        const bool after_ = position + 1 < n_vowels && out->p[vowels[position + 1]].stress == 1;
        if (before_ || after_) out->p[k].stress = 0;
    }
}

Phones convert(Str word, Symbols arpabet, const StrVec *runs_in) {
    Word word_ = {0}, *w = &word_;
    w->word = word;
    w->count = arpabet.n;
    w->bases = dz_talloc((size_t)(w->count + 1) * sizeof(char *));
    w->stress = dz_talloc((size_t)(w->count + 1) * sizeof(int));
    w->runs = dz_talloc((size_t)(w->count + 1) * sizeof(Str));
    w->starts = dz_talloc((size_t)(w->count + 1) * sizeof(long));
    for (long k = 0; k < w->count; k++) {
        const char *symbol = arpabet.p[k];
        w->bases[k] = arpabet_base(symbol);
        if (!*symbol) dz_throw(DZ_INDEX_ERROR, "string index out of range");
        const char last = symbol[strlen(symbol) - 1];
        w->stress[k] = last == '0' || last == '1' || last == '2' ? last - '0' : NO_STRESS;
    }
    for (long k = 0; k < w->count; k++) {
        if (arpa_consonant(w->bases[k]) < 0 && arpa_vowel(w->bases[k]) < 0) dz_throw(DZ_VALUE_ERROR, "'%s' is not an ARPABET symbol", arpabet.p[k]);
    }
    w->aligned = runs_in != NULL;
    long position = 0;
    for (long k = 0; k < w->count; k++) {
        w->runs[k] = runs_in ? runs_in->p[k] : L("");
        w->starts[k] = position;
        position += w->runs[k].n;
    }

    Phones out = {0};
#define EMIT(phone, level) ph_put(&out, phone, level)
    long i = 0;
    while (i < w->count) {
        const char *name = w->bases[i];
        const int stress = stressed(w, i) ? w->stress[i] : 0;
        const char *nxt = base(w, i + 1);
        if (arpa_vowel(name) < 0) {
            if (IS(name, "Y") && IS(nxt, "AH") && unstressed(w, i + 1) && SYM_IN(base(w, i - 1), "N", "L") && !IS(base(w, i + 2), "L") &&
                (!w->aligned || py_has(CAT(run(w, i), run(w, i + 1)), 'i'))) {
                EMIT(V_IA, 0);                          // opinion, million, brilliant
                i += 2;
                continue;
            }
            EMIT(consonant_phones[arpa_consonant(name)], 0);
            i += 1;
            continue;
        }
        const bool before_vowel = vowel(w, i + 2);      // only meaningful when the next segment is R
        if (IS(name, "ER")) {
            EMIT(stress != 0 ? V_E_REV_LONG : V_SCHWA_R, stress);
            if (IS(nxt, "R")) i += 1;
            if (vowel(w, i + 1)) EMIT(C_R, 0);          // around, history
        } else if (IS(nxt, "R") && IS(name, "AW")) {
            EMIT(V_AU, stress);                         // hour, flour
            EMIT(V_SCHWA_R, 0);
            if (before_vowel) EMIT(C_R, 0);
            i += 1;
        } else if (IS(nxt, "R") && SYM_IN(name, "AA", "AO", "IH", "IY", "EH", "UH", "UW", "AY")) {
            int quality, single;
            if (IS(name, "AA")) {
                quality = V_A_LONG;
                single = V_AR;
            } else if (IS(name, "AO")) {
                quality = north_or_force(w, i, before_vowel);
                single = quality == V_O_LONG ? V_OR : V_OR_OPEN;
            } else if (IS(name, "IH") || IS(name, "IY")) {
                quality = stress != 0 && ONE_OF(letters(w, i), U"e", U"eo") ? V_IA : V_I_SMALL;     // zero, period; hearing, spirit
                single = V_IR;
            } else if (IS(name, "EH")) {
                const bool doubled = py_startswith(CAT(run(w, i + 1), after(w, i + 1)), L("rr")) ||
                    (py_endswith(run(w, i), L("r")) && py_startswith(run(w, i + 1), L("r")));
                quality = str_eq(letters(w, i), L("a")) && doubled ? V_AE : V_E_OPEN;              // marry; very
                single = V_ER;
            } else if (IS(name, "UH") || IS(name, "UW")) {
                quality = single = V_UR;                // "during" keeps the r-coloured vowel and adds ɹ
            } else {
                quality = !w->aligned || ONE_OF(after(w, i + 1), U"ing", U"ings", U"ingly", U"able", U"y", U"er", U"ers", U"est") ? V_AIR
                                                                                                                          : V_AI;   // hiring; pirate
                single = V_AIR;
            }
            if (before_vowel) {
                EMIT(quality, stress);
                EMIT(C_R, 0);
            } else {
                EMIT(single, stress);
            }
            i += 1;
        } else if (IS(name, "AY") && IS(nxt, "ER") && unstressed(w, i + 1) && str_eq(run(w, i + 1), L("er")) && !str_eq(run(w, i), L("i"))) {
            EMIT(V_AI, stress);                         // higher, buyer, flyer: a word plus "-er"
        } else if (IS(name, "AY") && IS(nxt, "ER") && unstressed(w, i + 1)) {
            EMIT(V_AIR, stress);                        // fire, tired, iron
            i += 1;
            if (vowel(w, i + 1)) EMIT(C_R, 0);
        } else if (IS(name, "AY") && IS(nxt, "AH") && unstressed(w, i + 1)) {
            EMIT(V_AIA, stress);                        // quiet, society
            i += 1;
        } else if (IS(name, "IY") && IS(nxt, "AH") && unstressed(w, i + 1) && !weak_prefix(w, i)) {
            const char *after_ = base(w, i + 2);
            if (stress != 1 && (SYM_IN(after_, "L", "D", "T") || (IS(after_, "N") && IS(base(w, i + 3), "S")))) {
                EMIT(V_I_SMALL, 0);                     // material, period, immediate, experience
            } else {
                EMIT(V_IA, stress);                     // idea, various, museum
                i += 1;
            }
        } else if (stress == 0 && IS(name, "AH") && IS(nxt, "N") && IS(base(w, i - 1), "T") && !IS(base(w, i + 2), "T") && out.n >= 2 &&
                   out.p[out.n - 1].id == C_T && is_vowel(out.p[out.n - 2].id) && out.p[out.n - 2].stress != 0) {
            out.p[out.n - 1].id = C_GLOTTAL;            // button, certain, frightened
            EMIT(V_N_SYLLABIC, 0);
            i += 1;
        } else if (stress == 0 && IS(name, "AH") && IS(nxt, "W") && IS(base(w, i + 2), "AH") && unstressed(w, i + 2) &&
                   py_has(CAT(run(w, i), run(w, i + 1)), 'u')) {
            EMIT(V_U_LONG, 0);                          // usual, individual: the "u" of "-ual"
            i += 1;
        } else if (stress == 0 && IS(name, "AH") && IS(nxt, "L") && i > 0 && !(vowel(w, i + 2) && stressed(w, i + 2))) {
            if (str_eq(letters(w, i), L("i")) && vowel(w, i + 2)) {
                EMIT(V_I_SMALL, 0);                     // family, easily
            } else if (IS(base(w, i - 1), "Y") && py_has(CAT(run(w, i - 1), run(w, i)), 'u')) {
                EMIT(V_UPSILON, 0);                     // popular, regular
            } else {
                EMIT(V_EL, 0);                          // little, finally
                i += 1;
            }
        } else if (stress == 0 && (IS(name, "AH") || IS(name, "IH"))) {
            EMIT(reduced(w, i), 0);
        } else if (IS(name, "IY") && (stress == 0 || (stress == 2 && !exists(w, i + 1)))) {
            const Phone phone = unstressed_iy(w, i);
            EMIT(phone.id, phone.stress);
        } else if (stress == 0 && IS(name, "AE") && i == 0 && (py_startswith(w->word, L("ad")) || py_startswith(w->word, L("acc"))) &&
                   SYM_IN(nxt, "D", "K")) {
            EMIT(V_A_TURNED, 0);                        // advice, accept
        } else if (stress == 0 && IS(name, "ER")) {
            EMIT(V_SCHWA_R, 0);
        } else if ((IS(name, "AA") || IS(name, "AO")) && str_eq(letters(w, i), L("a")) &&
                   (py_endswith(before(w, i), L("w")) || py_endswith(before(w, i), L("qu"))) && IS(nxt, "N")) {
            EMIT(V_O_OPEN, stress);                     // want, quantity
        } else if (IS(name, "AO") && str_eq(letters(w, i), L("o"))) {
            EMIT(V_O_OPEN, stress);                     // long, off, lost
        } else {
            EMIT(full_vowel_phones[arpa_vowel(name)], stress);
        }
        i += 1;
    }
#undef EMIT
    flap(&out);
    for (long k = 0; k + 1 < out.n; k++) {
        if (out.p[k].id == C_N && (out.p[k + 1].id == C_K || out.p[k + 1].id == C_G)) out.p[k].id = C_NG;     // income, engaged
    }
    settle(&out);
    return out;
}

Phones settle_stress(Phones phones) {
    Phones out = ph_copy(phones);
    settle(&out);
    return out;
}
