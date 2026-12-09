// The phonemizer: text -> spoken words of phones, clause by clause (engine.cpp of the C++
// port, with the packed dictionary of its Lexicon::packed and the token sequence of symbols.cpp).
//
// Order of authority for one word:
//   1. pronunciation written inline in the text
//   2. the built-in exception list; a name of several words listed there is spoken with the
//      stress written
//   3. function words and function-word groups (sentence level)
//   4. the dictionary built from CMUdict
//   5. regular endings, prefixes and compounds of dictionary words
//   6. names in "-leigh" and words in "-virus", put together from their parts
//   7. the unknown-word model
// The C++ port also takes a list of the user's own pronunciations (add_overrides); the camera
// command has no use for it and it is not ported.
#include "dz_internal.h"
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    Phones phones;
    const char *source;
} Cached;

struct dz_phonemizer {
    dz_arena arena;
    char error[sizeof dz_error_text];
    // the dictionary: lexicon.lxc, read in place (tools/pack_phonemizer.py, pack_lexicon)
    const uint8_t *packed;      // the data after the block offsets
    const uint8_t *blocks;      // u32 offset of each block into `packed`
    uint32_t n_words, n_blocks, block;
    const uint8_t **tokens;     // u8 length + bytes
    Phones *token_phones;       // each token as phones; n == -1: not phones (read the slow way, which reports it)
    uint32_t n_tokens;
    dz_aligner *aligner;
    dz_g2p *model;
    dz_homographs *homographs;
    dz_map functions;           // word -> FunctionWord *
    dz_map phrases;             // "word word" -> Phrase *
    long phrase_length;
    dz_map exceptions;          // word -> Pronunciation *
    dz_map names;               // "word word" -> Name *
    dz_map name_starts;         // a set
    long name_length;
    dz_map letter_names;        // letter -> Phones *
    dz_normalizer normalizer;
    dz_map cache;               // spelling -> Cached *
};

static char open_error[sizeof dz_error_text] = "";

// ---- the container (engine/tv.h: "TVQ1", version, count; entries of 96 bytes) ----------

static uint32_t read_u32(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }

static const uint8_t *blob(const uint8_t *data, size_t size, const char *name, size_t *blob_size) {
    const uint32_t count = read_u32(data + 8);
    *blob_size = 0;
    for (uint32_t i = 0; i < count; i++) {
        const uint8_t *entry = data + 16 + 96 * (size_t)i;
        if (strncmp((const char *)entry, name, 64) != 0) continue;
        const uint32_t offset = read_u32(entry + 88), nbytes = read_u32(entry + 92);
        if ((size_t)offset + nbytes > size) return NULL;
        *blob_size = nbytes;
        return data + offset;
    }
    return NULL;
}

// ---- the dictionary ---------------------------------------------------------------

static void lexicon_open(dz_phonemizer *p, const uint8_t *b, size_t size) {
    if (size < 20 || memcmp(b, "LXC1", 4) != 0) dz_throw(DZ_VALUE_ERROR, "lexicon.lxc: not a packed lexicon");
    p->n_words = read_u32(b + 4);
    p->block = read_u32(b + 8);
    p->n_tokens = read_u32(b + 12);
    p->n_blocks = read_u32(b + 16);
    size_t at = 20;
    if (p->n_tokens > size) dz_throw(DZ_VALUE_ERROR, "lexicon.lxc: truncated");
    p->tokens = dz_arena_alloc(&p->arena, ((size_t)p->n_tokens + 1) * sizeof(uint8_t *));
    p->token_phones = dz_arena_alloc(&p->arena, ((size_t)p->n_tokens + 1) * sizeof(Phones));
    for (uint32_t i = 0; i < p->n_tokens; i++) {
        if (at >= size || at + 1 + b[at] > size) dz_throw(DZ_VALUE_ERROR, "lexicon.lxc: truncated");
        p->tokens[i] = b + at;
        at += 1 + (size_t)b[at];
    }
    if (p->block == 0 || at + 4ULL * p->n_blocks > size || p->n_blocks != (p->n_words + p->block - 1) / p->block) {
        dz_throw(DZ_VALUE_ERROR, "lexicon.lxc: bad header");
    }
    p->blocks = b + at;
    p->packed = b + at + 4 * (size_t)p->n_blocks;
    // Each token read once. One that is not a phone is kept as text: the word that has it
    // fails when it is looked up, as it does in the C++ port.
    for (uint32_t i = 0; i < p->n_tokens; i++) {
        jmp_buf *outer = dz_jmp, here;
        dz_jmp = &here;
        if (setjmp(here) == 0) p->token_phones[i] = ph_dup(&p->arena, ph_from_text((const char *)p->tokens[i] + 1, p->tokens[i][0]));
        else p->token_phones[i] = NOPHONES;
        dz_jmp = outer;
    }
}

// <0, 0, >0 as std::string_view compares
static int bytes_cmp(const uint8_t *a, size_t na, const uint8_t *b, size_t nb) {
    const int order = memcmp(a, b, na < nb ? na : nb);
    return order != 0 ? order : na < nb ? -1 : na > nb ? 1 : 0;
}

// The phones of a word as they are written in the dictionary, NOPHONES when it is not there.
// `only_test`: the answer is only whether the word is there.
static Phones lexicon_find(const dz_phonemizer *p, const char *word, bool only_test) {
    const uint8_t *key = (const uint8_t *)word;
    const size_t key_size = strlen(word);
    uint32_t lo = 0, hi = p->n_blocks;                  // last block whose first word <= word
    while (lo < hi) {
        const uint32_t mid = (lo + hi) / 2;
        const uint8_t *head = p->packed + read_u32(p->blocks + 4 * mid);
        if (bytes_cmp(head + 1, head[0], key, key_size) <= 0) lo = mid + 1;
        else hi = mid;
    }
    if (lo == 0) return NOPHONES;
    const uint32_t blk = lo - 1;
    const uint8_t *at = p->packed + read_u32(p->blocks + 4 * blk);
    const uint32_t left = p->n_words - blk * p->block;
    const uint32_t count = p->block < left ? p->block : left;
    uint8_t current[512];
    size_t current_size = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (i == 0) {
            current_size = at[0];
            memcpy(current, at + 1, current_size);
            at += 1 + current_size;
        } else {
            // u8 shared prefix, u8 suffix length, suffix (a prefix longer than the word before is padded with NUL, as resize() does)
            if (at[0] > current_size) memset(current + current_size, 0, at[0] - current_size);
            current_size = at[0];
            memcpy(current + current_size, at + 2, at[1]);
            current_size += at[1];
            at += 2 + at[1];
        }
        const uint8_t n = *at++;
        const int order = bytes_cmp(current, current_size, key, key_size);
        if (order == 0) {
            Phones out = {0};
            if (only_test) return out;
            bool plain = true;
            for (uint8_t k = 0; k < n; k++) plain = plain && at[k] < p->n_tokens && ph_has(p->token_phones[at[k]]);
            if (plain) {
                for (uint8_t k = 0; k < n; k++) {
                    const Phones token = p->token_phones[at[k]];
                    for (long t = 0; t < token.n; t++) VPUSH(out, token.p[t]);
                }
                return out;
            }
            struct { char *p; long n, cap; } text = {0};
            for (uint8_t k = 0; k < n; k++) {
                if (k) VPUSH(text, ' ');
                if (at[k] >= p->n_tokens) dz_throw(DZ_VALUE_ERROR, "lexicon.lxc: bad token");
                const uint8_t *token = p->tokens[at[k]];
                for (uint8_t c = 0; c < token[0]; c++) VPUSH(text, (char)token[1 + c]);
            }
            return ph_from_text(text.p, (size_t)text.n);
        }
        if (order > 0) return NOPHONES;
        at += n;
    }
    return NOPHONES;
}

static bool lexicon_contains(const dz_phonemizer *p, const char *word) { return ph_has(lexicon_find(p, word, true)); }

// ---- single words -----------------------------------------------------------

static Phones entry(const dz_phonemizer *p, Str word, const Pronunciation *pronunciation) {
    if (!pronunciation->arpabet) return pronunciation->phones;
    StrVec runs;
    const bool aligned = aligner_align(p->aligner, word, pronunciation->symbols, &runs);
    return convert(word, pronunciation->symbols, aligned ? &runs : NULL);
}

// Pronunciation from the exceptions or the dictionary.
static Phones known(void *user, Str word) {
    const dz_phonemizer *p = user;
    const dz_val *exception = smap_find(&p->exceptions, word);
    if (exception) return entry(p, word, exception->p);
    return lexicon_find(p, dz_encode(word), false);
}

// Pronunciation of a dictionary word that may be half of a compound. CMUdict
// is full of surnames; a word that is also listed with a regular ending
// ("webs", "screens") is an ordinary one.
static Phones ordinary(void *user, Str word) {
    const dz_phonemizer *p = user;
    if (word.n < 3) return NOPHONES;
    const char *key = dz_encode(word);
    static const char *const endings[] = {"s", "es", "ed", "ing"};
    bool listed = false;
    for (int k = 0; k < 4 && !listed; k++) {
        char *with = dz_talloc(strlen(key) + 4);
        strcpy(with, key);
        strcat(with, endings[k]);
        listed = lexicon_contains(p, with);
    }
    return listed ? known(user, word) : NOPHONES;
}

// Letter names, joined: the last letter carries the main stress.
static Phones spell(const dz_phonemizer *p, Str letters) {
    const bool possessive = py_endswith(py_lower(letters), L("'s"));
    const Str lower = py_lower(possessive ? py_slice(letters, 0, -2) : letters);
    struct { const Phones **p; long n, cap; } names = {0};
    for (long k = 0; k < lower.n; k++) {
        const dz_val *found = smap_find(&p->letter_names, str_sub(lower, k, 1));
        if (found) VPUSH(names, (const Phones *)found->p);
    }
    Phones out = {0};
    for (long index = 0; index < names.n; index++) {
        const Phones *name = names.p[index];
        for (long k = 0; k < name->n; k++) ph_put(&out, name->p[k].id, name->p[k].stress != 0 && index + 1 < names.n ? 2 : name->p[k].stress);
    }
    return possessive && out.n != 0 ? morph_plural(out) : out;
}

static bool ends_in_stress_digit(const char *symbol) {
    const size_t n = strlen(symbol);
    return n != 0 && (symbol[n - 1] == '0' || symbol[n - 1] == '1' || symbol[n - 1] == '2');
}

// The unknown-word model, then the conversion rules, on one spelling.
static Phones guess(dz_phonemizer *p, Str word) {
    if (!p->model) return spell(p, word);
    const Str spelling = g2p_spellable(p->model, word);
    Symbols symbols = g2p_predict(p->model, spelling);
    // The model emits each phoneme on its own, and between two possible vowels before
    // an r it sometimes emits neither ("okafor" -> ... F R). An r with no vowel beside
    // it is a syllable: write it as one.
    for (long k = 0; k < symbols.n; k++) {
        if (strcmp(symbols.p[k], "R") != 0) continue;
        const bool before = k > 0 && ends_in_stress_digit(symbols.p[k - 1]);
        const bool after = k + 1 < symbols.n && ends_in_stress_digit(symbols.p[k + 1]);
        if (!before && !after) symbols.p[k] = "ER0";
    }
    bool vowel = false;
    for (long k = 0; k < symbols.n; k++) vowel = vowel || ends_in_stress_digit(symbols.p[k]);
    if (!vowel) return spell(p, word);
    // Every word spoken alone has a main stress, even when the model marked none.
    StrVec runs;
    const bool aligned = aligner_align(p->aligner, spelling, symbols, &runs);
    return sentence_promote(convert(spelling, symbols, aligned ? &runs : NULL));
}

bool dz_is_word(dz_phonemizer *p, Str word) {
    return lexicon_contains(p, dz_encode(word)) || smap_find(&p->functions, word) != NULL || smap_find(&p->exceptions, word) != NULL;
}

dz_normalizer *dz_normalizer_of(dz_phonemizer *p) { return &p->normalizer; }

// (phones, source) for two kinds of new word the model reads badly, or
// nothing. A name in "-leigh" is said like the same name in "-ley" (Kayleigh,
// Ryleigh). A word in "-virus" is its first part, from the dictionary or the
// model, and then "virus" (coronavirus).
static Phones from_parts(dz_phonemizer *p, Str spelling, const char **source) {
    if (py_endswith(spelling, L("'s")) && spelling.n > 3) {
        const Phones found = from_parts(p, py_slice(spelling, 0, -2), source);
        if (!ph_has(found)) return NOPHONES;
        return morph_plural(found);
    }
    const dz_re *leigh = RX("(?<=[a-z]{2})leigh(?=s?$)");
    if (re_search(leigh, spelling, 0).ok) return dz_word(p, re_sub(leigh, L("ley"), spelling), source);
    static const Str tails[] = {SL("viruses"), SL("virus")};
    for (int t = 0; t < 2; t++) {
        const Str tail = tails[t];
        if (!(py_endswith(spelling, tail) && spelling.n > tail.n + 2)) continue;
        const Phones second = known(p, tail);
        if (ph_has(second)) {
            const char *first_source = "";
            const Phones first = dz_word(p, str_sub(spelling, 0, spelling.n - tail.n), &first_source);
            *source = strcmp(first_source, "model") == 0 ? "model" : "ending";
            return sentence_promote(settle_stress(morph_compound(first, second)));
        }
    }
    return NOPHONES;
}

Phones dz_word(dz_phonemizer *p, Str spelling, const char **source_out) {
    const dz_val *cached = smap_find(&p->cache, spelling);
    if (cached) {
        const Cached *found = cached->p;
        *source_out = found->source;
        return found->phones;
    }
    const dz_mark mark = dz_tmp_mark();                 // what the word took to work out is freed once it is kept
    Phones phones = known(p, spelling);
    const char *source = "dictionary";
    if (!ph_has(phones)) {
        phones = morph_derive(spelling, known, ordinary, p, 0);
        source = "ending";
        if (ph_has(phones)) phones = settle_stress(phones);
    }
    if (!ph_has(phones)) {
        const char *found_source = source;
        const Phones found = from_parts(p, spelling, &found_source);
        if (ph_has(found)) {
            phones = found;
            source = found_source;
        }
    }
    if (!ph_has(phones) && py_endswith(spelling, L("'s")) && spelling.n > 3) {
        phones = morph_plural(guess(p, py_slice(spelling, 0, -2)));
        source = "model";
    }
    if (!ph_has(phones)) {
        phones = guess(p, spelling);
        source = "model";
    }
    Cached *kept = dz_arena_alloc(&p->arena, sizeof(Cached));
    kept->phones = ph_dup(&p->arena, phones);
    kept->source = source;
    smap_at(&p->cache, spelling, NULL)->p = kept;
    dz_tmp_keep(mark, (Str){NULL, 0});
    *source_out = source;
    return kept->phones;
}

// ---- sentences ----------------------------------------------------------------

static Str texts(const TokenVec *words, long index, long size) {
    StrBuf key = {0};
    for (long k = index; k < index + size; k++) {
        if (k != index) sb_put(&key, ' ');
        sb_add(&key, words->p[k].text);
    }
    return sb_str(&key);
}

static long name_size(const dz_phonemizer *p, const TokenVec *words, long index) {
    for (long size = p->name_length < words->n - index ? p->name_length : words->n - index; size > 1; size--) {
        if (!smap_find(&p->names, texts(words, index, size))) continue;
        bool plain = true;
        for (long k = index; k < index + size; k++) {
            plain = plain && !ph_has(words->p[k].phones) && !words->p[k].spell && (k == index || !words->p[k].attach);
        }
        if (plain) return size;
    }
    return 0;
}

static long phrase_size(const dz_phonemizer *p, const TokenVec *words, long index) {
    for (long size = p->phrase_length < words->n - index ? p->phrase_length : words->n - index; size > 1; size--) {
        bool plain = !ph_has(words->p[index].phones) && !words->p[index].spell;
        for (long k = index + 1; k < index + size; k++) plain = plain && !ph_has(words->p[k].phones) && !words->p[k].spell && !words->p[k].attach;
        if (plain && smap_find(&p->phrases, texts(words, index, size))) return size;
    }
    return 0;
}

static Unit unit(Str word, Phones phones, const char *kind, bool attach, const char *source) {
    return (Unit){word, phones, kind, NOPHONES, attach, source};
}

// Units of one clause from its tokens. `written` is the whole text as tokens
// and `places` where each word sits in it, for the homograph rules.
static UnitVec units(dz_phonemizer *p, const TokenVec *words, const long *places, StrVec written) {
    UnitVec out = {0};
    long index = 0;
    while (index < words->n) {
        const Token *token = &words->p[index];
        if (ph_has(token->phones)) {
            VPUSH(out, unit(token->text, token->phones, "p", token->attach, "inline"));
        } else if (token->spell) {
            VPUSH(out, unit(token->text, spell(p, token->text), "p", token->attach, "letters"));
        } else {
            long size = smap_find(&p->name_starts, token->text) ? name_size(p, words, index) : 0;
            if (size != 0) {                            // a taught name: every word as written in the table
                const Name *spoken = smap_find(&p->names, texts(words, index, size))->p;
                for (long position = 0; position < size && position < spoken->n; position++) {
                    const Str word = words->p[index + position].text;
                    VPUSH(out, unit(word, entry(p, word, &spoken->spoken[position]), "p", token->attach && position == 0, "name"));
                }
                index += size;
                continue;
            }
            size = phrase_size(p, words, index);
            if (size != 0) {
                const Str key = texts(words, index, size);
                const Phrase *phrase = smap_find(&p->phrases, key)->p;
                if (phrase->n_forms == 1) {
                    Unit made = unit(key, phrase->forms[0], phrase->kind, token->attach, "phrase");
                    made.final_form = phrase->final_form;
                    VPUSH(out, made);
                } else {                                // the boundaries stay, only the stress is fixed
                    for (long position = 0; position < size && position < phrase->n_forms; position++) {
                        VPUSH(out, unit(words->p[index + position].text, phrase->forms[position], phrase->kind, token->attach && position == 0, "phrase"));
                    }
                }
                index += size;
                continue;
            }
            const dz_val *function = smap_find(&p->functions, token->text);
            if (p->homographs && written.n != 0 && homographs_covers(p->homographs, token->text) && !smap_find(&p->exceptions, token->text)) {
                bool plural = false;
                const char *spoken = homographs_pronounce(p->homographs, token->text, written, places[index], token->attach, &plural);
                Phones phones = ph_from_text(spoken, strlen(spoken));
                if (plural) phones = morph_plural(phones);
                VPUSH(out, unit(token->text, phones, "c", token->attach, "homograph"));
            } else if (function) {
                const FunctionWord *word = function->p;
                Unit made = unit(token->text, word->form, word->kind, token->attach, "function");
                made.final_form = word->final_form;
                VPUSH(out, made);
            } else {
                const char *source = "";
                const Phones phones = dz_word(p, token->text, &source);
                VPUSH(out, unit(token->text, phones, "c", token->attach, source));
            }
        }
        index++;
    }
    return out;
}

typedef struct {
    int32_t *ids, *stress;
    int n, max;
} Sequence;

typedef struct {
    long *p;
    long n, cap;
} LongVec;

static void put(Sequence *out, int id, int stress) {
    if (out->n < out->max) {
        out->ids[out->n] = id;
        out->stress[out->n] = stress;
    }
    out->n++;
}

// The words of one clause into the token sequence: <sp> between words.
static void flush(dz_phonemizer *p, TokenVec *words, LongVec *places, StrVec written, Sequence *out, int *last, bool *spoken) {
    if (words->n == 0) return;
    const dz_mark mark = dz_tmp_mark();                 // a clause leaves nothing behind but its ids
    UnitVec clause = units(p, words, places->p, written);
    sentence_stress_clause(&clause);
    sentence_join_clause(&clause);
    const PhonesVec groups = sentence_groups(clause);
    for (long g = 0; g < groups.n; g++) {
        if (is_phone(*last) || *last == PH_UNK) put(out, PH_SP, 0);
        for (long k = 0; k < groups.p[g].n; k++) {
            put(out, groups.p[g].p[k].id, groups.p[g].p[k].stress);
            *last = groups.p[g].p[k].id;
            *spoken = true;
        }
    }
    words->n = 0;
    places->n = 0;
    dz_tmp_keep(mark, (Str){NULL, 0});
}

// Text -> ids and stress: <bos>, the words parted by <sp>, the marks, <eos>.
static int phonemize(dz_phonemizer *p, const char *utf8, int32_t *ids, int32_t *stress, int max) {
    const Str text = dz_decode(utf8, strlen(utf8));
    if (py_strip(text).n == 0) dz_throw(DZ_VALUE_ERROR, "text must not be empty");
    const TokenVec stream = normalizer_tokens(&p->normalizer, text);
    // The text as the homograph rules see it; a word given only as phones stands as "x".
    StrVec written = {0};
    for (long k = 0; k < stream.n; k++) {
        const Token *token = &stream.p[k];
        VPUSH(written, token->punct ? token->mark : token->raw.n > 0 ? token->raw : token->text.n > 0 ? token->text : L("x"));
    }
    // The C++ port builds every clause first and the sequence after; a failure in a later
    // clause gives nothing there either, so the two are built together here.
    Sequence out = {ids, stress, 0, max};
    int last = PH_BOS;
    bool spoken = false;
    put(&out, PH_BOS, 0);
    TokenVec words = {0};
    LongVec places = {0};
    for (long place = 0; place < stream.n; place++) {
        if (stream.p[place].punct) {
            flush(p, &words, &places, written, &out, &last, &spoken);
            const char *mark = dz_encode(stream.p[place].mark);
            const int id = dz_symbol_id(mark, strlen(mark));
            if (last != id) {                           // repeated punctuation is collapsed
                put(&out, id, 0);
                last = id;
            }
        } else {
            VPUSH(words, stream.p[place]);
            VPUSH(places, place);
        }
    }
    flush(p, &words, &places, written, &out, &last, &spoken);
    put(&out, PH_EOS, 0);
    if (!spoken) dz_throw(DZ_VALUE_ERROR, "the text has nothing to pronounce");
    return out.n;
}

// ---- the public functions -----------------------------------------------------

static void build(dz_phonemizer *p, const uint8_t *data, size_t size) {
    size_t lexicon_size, align_size, g2p_size, q8_size, homographs_size;
    const uint8_t *lexicon = blob(data, size, "lexicon.lxc", &lexicon_size);
    const uint8_t *align = blob(data, size, "align.json", &align_size);
    const uint8_t *g2p = blob(data, size, "g2p.json", &g2p_size);
    const uint8_t *q8 = blob(data, size, "g2p.q8", &q8_size);
    const uint8_t *homographs = blob(data, size, "homographs.json", &homographs_size);
    if (!lexicon || lexicon_size == 0) {
        dz_throw(DZ_VALUE_ERROR, "no lexicon.lxc in the phonemizer file: pack it with tools/pack_phonemizer.py --compact");
    }
    if (!align || align_size == 0) dz_throw(DZ_VALUE_ERROR, "no align.json in the phonemizer file");
    lexicon_open(p, lexicon, lexicon_size);
    if (p->n_words == 0) dz_throw(DZ_VALUE_ERROR, "no phonemizer data: the dictionary (lexicon.tsv) is missing");
    p->aligner = aligner_new(&p->arena, json_parse((const char *)align, align_size));
    if (g2p && g2p_size != 0) {
        if (!q8 || q8_size == 0) dz_throw(DZ_VALUE_ERROR, "g2p.q8 is missing (pack the data with tools/pack_phonemizer.py --compact)");
        p->model = g2p_new(&p->arena, json_parse((const char *)g2p, g2p_size), q8, q8_size);
    }
    if (homographs && homographs_size != 0) p->homographs = homographs_new(&p->arena, json_parse((const char *)homographs, homographs_size));
    table_function_words(&p->arena, &p->functions);
    p->phrase_length = 1;
    table_phrases(&p->arena, &p->phrases, &p->phrase_length);
    table_pronunciations(&p->arena, &p->exceptions, "exceptions.txt");
    table_names(&p->arena, &p->names, "exceptions.txt");        // names of several words, with their own rhythm
    p->name_starts.arena = &p->arena;
    p->name_length = 1;
    for (uint32_t k = 0; k < p->names.cap; k++) {
        if (!p->names.slots[k].key) continue;
        const Str key = {p->names.slots[k].key, (long)(p->names.slots[k].size / sizeof(c32))};
        const StrVec words = py_split_sep(key, L(" "), -1);
        smap_at(&p->name_starts, words.p[0], NULL)->i = 1;
        if (words.n > p->name_length) p->name_length = words.n;
    }
    dz_map letters = {0};
    letters.arena = &p->arena;
    table_mapping(&p->arena, &letters, "letters.txt");
    p->letter_names.arena = &p->arena;
    for (uint32_t k = 0; k < letters.cap; k++) {
        if (!letters.slots[k].key) continue;
        const Str key = {letters.slots[k].key, (long)(letters.slots[k].size / sizeof(c32))};
        const char *said = dz_encode(*(Str *)letters.slots[k].val.p);
        Phones *phones = dz_arena_alloc(&p->arena, sizeof(Phones));
        *phones = ph_dup(&p->arena, ph_from_text(said, strlen(said)));
        smap_at(&p->letter_names, key, NULL)->p = phones;
    }
    normalizer_init(&p->normalizer, &p->arena, p);
    p->cache.arena = &p->arena;
}

dz_phonemizer *dz_open(const void *container, size_t size) {
    const uint8_t *data = container;
    open_error[0] = 0;
    if (!data || size < 16 || memcmp(data, "TVQ1", 4) != 0 || read_u32(data + 4) != 1 || 16 + (size_t)read_u32(data + 8) * 96 > size) {
        snprintf(open_error, sizeof open_error, "not a phonemizer file");
        return NULL;
    }
    dz_phonemizer *volatile p = calloc(1, sizeof(dz_phonemizer));
    if (!p) {
        snprintf(open_error, sizeof open_error, "out of memory");
        return NULL;
    }
    jmp_buf here;
    dz_jmp = &here;
    if (setjmp(here) == 0) {
        build(p, data, size);
        dz_jmp = NULL;
        dz_tmp_reset();
        return p;
    }
    dz_jmp = NULL;
    snprintf(open_error, sizeof open_error, "%s", dz_error_text);
    dz_close(p);
    dz_tmp_reset();
    return NULL;
}

int dz_phonemize(dz_phonemizer *p, const char *utf8, int32_t *ids, int32_t *stress, int max) {
    jmp_buf here;
    int count = -1;
    dz_jmp = &here;
    if (setjmp(here) == 0) {
        count = phonemize(p, utf8, ids, stress, max);
        p->error[0] = 0;
    } else {
        count = -1;
        snprintf(p->error, sizeof p->error, "%s", dz_error_text);
    }
    dz_jmp = NULL;
    dz_tmp_reset();
    return count;
}

const char *dz_error(const dz_phonemizer *p) { return p ? p->error : open_error; }

void dz_close(dz_phonemizer *p) {
    if (!p) return;
    normalizer_free(&p->normalizer);
    g2p_free(p->model);
    dz_arena_free(&p->arena);
    free(p);
}
