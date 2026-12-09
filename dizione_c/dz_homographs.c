// Words spelled alike and pronounced differently: which reading is meant
// (homographs.cpp of the C++ port). The weights are added up over the same features in the
// same order, in double, so the sums are the same to the last bit.
#include "dz_internal.h"
#include <math.h>

#define WINDOW 6L

typedef struct {
    const char *id, *role, *phones;
} Sense;

typedef struct {
    Sense *senses;
    long n_senses;
    bool noun_verb;
    double bias;                // noun-or-verb model
    dz_map weights;             // feature -> double
    double *biases;             // one per sense otherwise
    long n_biases;
    dz_map *sense_weights;
    long n_sense_weights;
} Entry;

typedef struct {
    const char *name;
    dz_map words;               // a set
} Condition;

typedef struct Rule {
    const char *sense;
    Condition *conditions;
    long n_conditions;
    struct Rule *next;
} Rule;

struct dz_homographs {
    dz_map words;               // word -> Entry *
    double pooled_bias;
    dz_map pooled_weights;
    dz_map plural_bases;        // a set
    dz_map rules;               // word -> Rule * (a list, in table order)
};

// Coarse grammatical classes of the neighbouring words, from closed lists. A word listed
// twice keeps its last class.
static const struct {
    const c32 *name;
    const c32 *words;
} word_classes[] = {
    {U"TO", U"to"},
    {U"DET", U"the a an this that these those every each no some any another such what which whose"},
    {U"POSS", U"my your his her its our their"},
    {U"SUBJ", U"i you he she it we they who"},
    {U"OBJ", U"me him us them"},
    {U"MODAL", U"will would shall should can could may might must 'll 'd won't can't cannot couldn't shouldn't wouldn't let's please"},
    {U"DO", U"do does did don't doesn't didn't"},
    {U"BE", U"am is are was were be been being isn't aren't wasn't weren't i'm you're we're they're he's she's it's that's there's"},
    {U"HAVE", U"have has had having haven't hasn't hadn't i've you've we've they've"},
    {U"NEG", U"not never"},
    {U"PREP", U"of in on at by for from with into onto over under about after before between through during without within "
              U"against among around across behind beside near upon toward towards as than like"},
    {U"CONJ", U"and or but nor so yet if because although though while when where unless until since whether"},
    {U"ADV", U"very too quite rather more most less least also just only even still always often sometimes usually again "
             U"now then here there soon already almost"},
};

static Str ustr(const c32 *text) {
    long n = 0;
    while (text[n]) n++;
    return (Str){text, n};
}

static bool sentence_end(Str token) { return str_eq(token, L(".")) || str_eq(token, L("?")) || str_eq(token, L("!")); }

static Str tag(Str token) {
    if (str_eq(token, L("<s>")) || str_eq(token, L("</s>"))) return token;
    const c32 first = py_at(token, 0);
    if (!uni_is_alpha(first)) return uni_is_digit(first) ? L("NUM") : L("PUNCT");
    const Str lower = py_lower(token);
    for (long k = (long)(sizeof word_classes / sizeof *word_classes) - 1; k >= 0; k--) {
        if (word_in(lower, word_classes[k].words)) return ustr(word_classes[k].name);
    }
    static const struct {
        Str suffix, tag;
    } endings[] = {{SL("'s"), SL("POS")}, {SL("ly"), SL("LY")}, {SL("ing"), SL("ING")}, {SL("ed"), SL("ED")}};
    for (size_t k = 0; k < 4; k++) {
        if (py_endswith(lower, endings[k].suffix) && lower.n > endings[k].suffix.n + 1) return endings[k].tag;
    }
    if (py_endswith(lower, L("s")) && !py_endswith(lower, L("ss")) && lower.n > 3) return L("S");
    return uni_is_upper(first) ? L("CAP") : L("W");
}

typedef struct {
    const char **p;
    long n, cap;
} Names;

static const char *join3(const char *a, const char *b, const char *c) {
    const size_t na = strlen(a), nb = strlen(b), nc = strlen(c);
    char *out = dz_talloc(na + nb + nc + 1);
    memcpy(out, a, na);
    memcpy(out + na, b, nb);
    memcpy(out + na + nb, c, nc);
    return out;
}

// Names of the features that are on for tokens[index]. `tokens` is one
// sentence: words as written, punctuation marks as their own tokens.
static Names features(StrVec tokens, long index) {
    const long size = tokens.n;
    Str around[4];
    static const long offsets[4] = {-2, -1, 1, 2};
    for (int k = 0; k < 4; k++) {
        const long position = index + offsets[k];
        around[k] = position >= 0 && position < size ? tokens.p[position] : offsets[k] < 0 ? L("<s>") : L("</s>");
    }
    const Str p2 = around[0], p1 = around[1], n1 = around[2], n2 = around[3];
    const char *tp2 = dz_encode(tag(p2)), *tp1 = dz_encode(tag(p1)), *tn1 = dz_encode(tag(n1)), *tn2 = dz_encode(tag(n2));
    Names out = {0};
    VPUSH(out, join3("tp1=", tp1, ""));
    VPUSH(out, join3("tp2=", tp2, ""));
    VPUSH(out, join3("tn1=", tn1, ""));
    VPUSH(out, join3("tn2=", tn2, ""));
    VPUSH(out, join3("tp2p1=", tp2, join3("+", tp1, "")));
    VPUSH(out, join3("tp1n1=", tp1, join3("+", tn1, "")));
    VPUSH(out, join3("tn1n2=", tn1, join3("+", tn2, "")));
    if (index < 0 || index >= size) dz_throw(DZ_OTHER_ERROR, "vector::_M_range_check: __n (which is %zu) >= this->size() (which is %zu)", (size_t)index, (size_t)size);
    const Str self = tokens.p[index];
    if (index == 0) VPUSH(out, "first");
    else if (uni_is_upper(py_at(self, 0))) VPUSH(out, "cap");
    VPUSH(out, join3("p1=", dz_encode(py_lower(p1)), ""));
    VPUSH(out, join3("p2=", dz_encode(py_lower(p2)), ""));
    VPUSH(out, join3("n1=", dz_encode(py_lower(n1)), ""));
    VPUSH(out, join3("n2=", dz_encode(py_lower(n2)), ""));
    const Str target = py_lower(self);
    StrVec nearby = {0};                    // sorted by code point, as Python sorts strings; each once
    const long from = index - WINDOW > 0 ? index - WINDOW : 0;
    const long to = size < index + WINDOW + 1 ? size : index + WINDOW + 1;
    for (long k = from; k < to; k++) {
        const Str token = tokens.p[k];
        if (!uni_is_alpha(py_at(token, 0))) continue;
        const Str lower = py_lower(token);
        long at = 0;
        while (at < nearby.n && str_cmp(nearby.p[at], lower) < 0) at++;
        if (at < nearby.n && str_eq(nearby.p[at], lower)) continue;
        VPUSH(nearby, lower);
        for (long m = nearby.n - 1; m > at; m--) nearby.p[m] = nearby.p[m - 1];
        nearby.p[at] = lower;
    }
    for (long k = 0; k < nearby.n; k++) {
        if (!str_eq(nearby.p[k], target)) VPUSH(out, join3("w=", dz_encode(nearby.p[k]), ""));
    }
    return out;
}

// The sentence around tokens[index] and the index inside it.
static StrVec sentence_of(StrVec tokens, long index, long *inside) {
    long start = index;
    while (start > 0 && !sentence_end(tokens.p[start - 1])) start--;
    long end = index;
    const long size = tokens.n;
    while (end < size && !sentence_end(tokens.p[end])) end++;
    const long stop = size < end + 1 ? size : end + 1;
    *inside = index - start;
    return (StrVec){tokens.p + start, stop - start, 0};
}

static bool skipped(Str klass, bool for_aux) {
    if (str_eq(klass, L("ADV")) || str_eq(klass, L("NEG")) || str_eq(klass, L("LY"))) return true;
    return for_aux && (str_eq(klass, L("SUBJ")) || str_eq(klass, L("OBJ")) || str_eq(klass, L("DET")) || str_eq(klass, L("POSS")));
}

// The nearest token to the left that is not of a skipped class, in lower
// case, with "'ll" and "'ve" read as "will" and "have".
static Str left(StrVec tokens, long index, bool for_aux) {
    for (long position = index - 1; position > (index - 6 > -1 ? index - 6 : -1); position--) {
        const Str token = tokens.p[position];
        if (skipped(tag(token), for_aux)) continue;
        const Str lower = py_lower(token);
        return py_endswith(lower, L("'ll")) ? L("will") : py_endswith(lower, L("'ve")) ? L("have") : lower;
    }
    return L("<s>");
}

static bool holds(const Condition *condition, StrVec tokens, long index, bool joined) {
    const long size = tokens.n;
    const char *name = condition->name;
    const dz_map *words = &condition->words;
    if (strcmp(name, "first") == 0) return index == 0;
    if (strcmp(name, "joined") == 0) return joined && index > 0 && smap_find(words, py_lower(tokens.p[index - 1])) != NULL;
    if (strcmp(name, "aux") == 0) return smap_find(words, left(tokens, index, true)) != NULL;
    if (strcmp(name, "before") == 0) return smap_find(words, left(tokens, index, false)) != NULL;
    if (strcmp(name, "next") == 0) return smap_find(words, index + 1 < size ? py_lower(tokens.p[index + 1]) : L("</s>")) != NULL;
    const long from = index - WINDOW > 0 ? index - WINDOW : 0;
    const long to = size < index + WINDOW + 1 ? size : index + WINDOW + 1;
    for (long k = from; k < to; k++) {
        if (smap_find(words, py_lower(tokens.p[k]))) return true;
    }
    return false;
}

static void weights_of(dz_arena *arena, dz_map *out, const JsonValue *value) {
    out->arena = arena;
    for (long k = 0; k < value->count && value->members; k++) {
        bool fresh;
        dz_val *slot = cmap_at(out, value->members[k].key, &fresh);
        if (fresh) slot->d = value->members[k].value->number;
    }
}

static const char *keep(dz_arena *arena, const JsonValue *value) {
    const char *text = value->string ? value->string : "";
    char *copy = dz_arena_alloc(arena, strlen(text) + 1);
    strcpy(copy, text);
    return copy;
}

// sum() of Python 3.12 over floats: the first value, then compensated addition.
static double python_sum(const double *values, long count) {
    if (count == 0) return 0.0;
    double total = 0.0 + values[0];
    double carry = 0.0;
    for (long k = 1; k < count; k++) {
        // Neumaier's variant of Kahan summation, as CPython 3.12 has it
        const double x = values[k];
        const double t = total + x;
        if (fabs(total) >= fabs(x)) carry += (total - t) + x;
        else carry += (x - t) + total;
        total = t;
    }
    if (carry != 0.0 && isfinite(carry)) total += carry;
    return total;
}

dz_homographs *homographs_new(dz_arena *arena, const JsonValue *data) {
    dz_homographs *h = dz_arena_alloc(arena, sizeof(dz_homographs));
    h->words.arena = h->plural_bases.arena = h->rules.arena = arena;
    const JsonValue *words = json_at(data, "words");
    for (long m = 0; m < words->count && words->members; m++) {
        const JsonValue *member = words->members[m].value;
        Entry *entry = dz_arena_alloc(arena, sizeof(Entry));
        const JsonValue *senses = json_at(member, "senses");
        entry->n_senses = senses->items ? senses->count : 0;
        entry->senses = dz_arena_alloc(arena, (size_t)(entry->n_senses + 1) * sizeof(Sense));
        for (long k = 0; k < entry->n_senses; k++) {
            const JsonValue *sense = senses->items[k];
            entry->senses[k].id = keep(arena, json_at(sense, "id"));
            entry->senses[k].role = keep(arena, json_at(sense, "role"));
            entry->senses[k].phones = keep(arena, json_at(sense, "phones"));
        }
        const JsonValue *model = json_at(member, "model");
        const JsonValue *kind = json_at(model, "kind");
        entry->noun_verb = kind->string && strcmp(kind->string, "noun-verb") == 0;
        if (entry->noun_verb) {
            entry->bias = json_at(model, "bias")->number;
            weights_of(arena, &entry->weights, json_at(model, "weights"));
        } else {
            const JsonValue *bias = json_at(model, "bias");
            entry->n_biases = bias->items ? bias->count : 0;
            entry->biases = dz_arena_alloc(arena, (size_t)(entry->n_biases + 1) * sizeof(double));
            for (long k = 0; k < entry->n_biases; k++) entry->biases[k] = bias->items[k]->number;
            const JsonValue *weights = json_at(model, "weights");
            entry->n_sense_weights = weights->items ? weights->count : 0;
            entry->sense_weights = dz_arena_alloc(arena, (size_t)(entry->n_sense_weights + 1) * sizeof(dz_map));
            for (long k = 0; k < entry->n_sense_weights; k++) weights_of(arena, &entry->sense_weights[k], weights->items[k]);
        }
        bool fresh;
        dz_val *slot = smap_at(&h->words, dz_S(words->members[m].key), &fresh);
        if (fresh) slot->p = entry;
    }
    const JsonValue *pooled = json_at(data, "pooled");
    h->pooled_bias = json_at(pooled, "bias")->number;
    weights_of(arena, &h->pooled_weights, json_at(pooled, "weights"));
    const JsonValue *bases = json_find(data, "plural_bases");
    if (bases) {
        for (long k = 0; k < bases->count && bases->items; k++) {
            const JsonValue *item = bases->items[k];
            smap_at(&h->plural_bases, dz_decode(item->string ? item->string : "", item->string_size), NULL)->i = 1;
        }
    }
    // The hand-written rules: word, sense, conditions separated by ";".
    const RowVec rows = table_rows("homograph_rules.txt");
    for (long r = 0; r < rows.n; r++) {
        const StrVec columns = rows.p[r].columns;
        const long number = rows.p[r].number;
        if (columns.n != 3) dz_throw(DZ_VALUE_ERROR, "homograph_rules.txt line %ld: expected word, sense, conditions", number);
        Rule *rule = dz_arena_alloc(arena, sizeof(Rule));
        const char *sense = dz_encode(columns.p[1]);
        rule->sense = strcpy(dz_arena_alloc(arena, strlen(sense) + 1), sense);
        const StrVec parts = py_split_sep(columns.p[2], L(";"), -1);
        rule->conditions = dz_arena_alloc(arena, (size_t)parts.n * sizeof(Condition));
        rule->n_conditions = parts.n;
        for (long c = 0; c < parts.n; c++) {
            const PyParts pieces = py_partition(py_strip(parts.p[c]), L(":"));
            static const char *const known[] = {"aux", "before", "next", "near", "first", "joined"};
            const char *name = NULL, *written = dz_encode(pieces.head);
            for (int k = 0; k < 6; k++) {
                if (strcmp(known[k], written) == 0) name = known[k];
            }
            if (!name || (strcmp(name, "first") == 0) == (py_strip(pieces.tail).n != 0)) {
                dz_throw(DZ_VALUE_ERROR, "homograph_rules.txt line %ld: bad condition '%s'", number, dz_encode(py_strip(parts.p[c])));
            }
            Condition *condition = &rule->conditions[c];
            condition->name = name;
            condition->words.arena = arena;
            const StrVec listed = py_split(pieces.tail);
            for (long k = 0; k < listed.n; k++) smap_at(&condition->words, listed.p[k], NULL)->i = 1;
        }
        dz_val *slot = smap_at(&h->rules, columns.p[0], NULL);
        Rule **last = (Rule **)&slot->p;
        while (*last) last = &(*last)->next;
        *last = rule;
        const dz_val *entry = smap_find(&h->words, columns.p[0]);
        bool found = false;
        if (entry) {
            const Entry *e = entry->p;
            for (long k = 0; k < e->n_senses; k++) found = found || strcmp(e->senses[k].id, rule->sense) == 0;
        }
        if (!found) {
            dz_throw(DZ_VALUE_ERROR, "homograph rule for '%s' names the unknown sense '%s'", dz_encode(columns.p[0]), rule->sense);
        }
    }
    return h;
}

bool homographs_covers(const dz_homographs *h, Str word) {
    return smap_find(&h->words, word) != NULL || (py_endswith(word, L("s")) && smap_find(&h->plural_bases, py_slice(word, 0, -1)) != NULL);
}

static double weight(const dz_map *weights, const char *name) {
    const dz_val *found = cmap_find(weights, name);
    return found ? found->d : 0.0;
}

static double *scores(const dz_homographs *h, const Entry *entry, StrVec tokens, long index, long *count_out) {
    long inside;
    const StrVec around = sentence_of(tokens, index, &inside);
    const Names names = features(around, inside);
    if (entry->noun_verb) {
        double *shared = dz_talloc((size_t)(names.n + 1) * sizeof(double)), *own = dz_talloc((size_t)(names.n + 1) * sizeof(double));
        long n_shared = 0, n_own = 0;
        for (long k = 0; k < names.n; k++) {
            const char *name = names.p[k];
            if (name[0] == 't' || strcmp(name, "first") == 0 || strcmp(name, "cap") == 0) shared[n_shared++] = weight(&h->pooled_weights, name);
            own[n_own++] = weight(&entry->weights, name);
        }
        double verb = h->pooled_bias + python_sum(shared, n_shared);
        verb += entry->bias + python_sum(own, n_own);
        double *out = dz_talloc((size_t)(entry->n_senses + 1) * sizeof(double));
        for (long k = 0; k < entry->n_senses; k++) out[k] = strcmp(entry->senses[k].role, "v") == 0 ? verb : -verb;
        *count_out = entry->n_senses;
        return out;
    }
    const long count = entry->n_biases < entry->n_sense_weights ? entry->n_biases : entry->n_sense_weights;
    double *out = dz_talloc((size_t)(count + 1) * sizeof(double));
    double *values = dz_talloc((size_t)(names.n + 1) * sizeof(double));
    for (long k = 0; k < count; k++) {
        for (long f = 0; f < names.n; f++) values[f] = weight(&entry->sense_weights[k], names.p[f]);
        out[k] = entry->biases[k] + python_sum(values, names.n);
    }
    *count_out = count;
    return out;
}

static const Sense *choose(const dz_homographs *h, Str word, StrVec tokens, long index, bool joined) {
    const dz_val *known = smap_find(&h->words, word);
    if (!known) dz_throw(DZ_OTHER_ERROR, "_Map_base::at");
    const Entry *entry = known->p;
    long inside;
    const StrVec around = sentence_of(tokens, index, &inside);
    const dz_val *rules = smap_find(&h->rules, word);
    for (const Rule *rule = rules ? rules->p : NULL; rule; rule = rule->next) {
        bool all = true;
        for (long c = 0; c < rule->n_conditions; c++) {
            if (!holds(&rule->conditions[c], around, inside, joined)) {
                all = false;
                break;
            }
        }
        if (all) {
            for (long k = 0; k < entry->n_senses; k++) {
                if (strcmp(entry->senses[k].id, rule->sense) == 0) return &entry->senses[k];
            }
        }
    }
    long count;
    const double *values = scores(h, entry, tokens, index, &count);
    long best = 0;
    for (long k = 1; k < count; k++) {
        if (values[k] > values[best]) best = k;
    }
    if (best >= entry->n_senses) {
        dz_throw(DZ_OTHER_ERROR, "vector::_M_range_check: __n (which is %zu) >= this->size() (which is %zu)", (size_t)best, (size_t)entry->n_senses);
    }
    return &entry->senses[best];
}

const char *homographs_pronounce(const dz_homographs *h, Str word, StrVec tokens, long index, bool joined, bool *plural) {
    *plural = false;
    if (smap_find(&h->words, word)) return choose(h, word, tokens, index, joined)->phones;
    const Str base = py_slice(word, 0, -1);
    const dz_val *found = smap_find(&h->words, base);
    if (!found) dz_throw(DZ_KEY_ERROR, "%s", dz_encode(base));
    const Entry *entry = found->p;
    const Sense *noun = NULL;
    for (long k = 0; k < entry->n_senses; k++) {
        if (strcmp(entry->senses[k].role, "n") == 0) {
            noun = &entry->senses[k];
            break;
        }
    }
    *plural = true;
    if (noun && strcmp(noun->id, "adj") == 0) {             // "separates" can only be the verb
        for (long k = 0; k < entry->n_senses; k++) {
            if (strcmp(entry->senses[k].role, "v") == 0) return entry->senses[k].phones;
        }
        dz_throw(DZ_OTHER_ERROR, "no verb sense");
    }
    return choose(h, base, tokens, index, joined)->phones;
}
