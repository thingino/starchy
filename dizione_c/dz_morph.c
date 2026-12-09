// Words built from dictionary words (morphology.cpp of the C++ port) and what a word's
// pronunciation owes to its neighbours in a clause (sentence.cpp).
#include "dz_internal.h"

// ---- morphology ---------------------------------------------------------------

static bool sibilant(int phone) { return phone == C_S || phone == C_Z || phone == C_SH || phone == C_ZH || phone == C_CH || phone == C_JH; }
static bool voiceless(int phone) { return phone == C_P || phone == C_T || phone == C_K || phone == C_F || phone == C_TH || phone == C_GLOTTAL; }
static bool morph_rhotic(int phone) { return phone == V_SCHWA_R || phone == V_E_REV_LONG || phone == V_AIR || phone == V_UR; }

// An r-coloured vowel without its r, -1 when the phone is not one.
static int morph_split_vowel(int phone) {
    switch (phone) {
        case V_AR: return V_A_LONG;
        case V_OR_OPEN: return V_O_OPEN_LONG;
        case V_OR: return V_O_LONG;
        case V_IR: return V_I_SMALL;
        case V_ER: return V_E_OPEN;
        default: return -1;
    }
}

static bool consonant_letter(c32 c) { return c < 128 && c != 0 && strchr("bcdfghjklmnpqrstvwxz", (int)c) != NULL; }

#define PH(...) {(Phone[]){__VA_ARGS__}, (long)(sizeof((Phone[]){__VA_ARGS__}) / sizeof(Phone)), 0}

typedef struct {
    Str spelling;
    Phones phones;
} Ending;

// Endings that leave the stem's stress alone.
static const Ending endings[] = {
    {SL("fully"), PH({C_F, 0}, {V_EL, 0}, {V_I, 0})},
    {SL("lessly"), PH({C_L, 0}, {V_SCHWA, 0}, {C_S, 0}, {C_L, 0}, {V_I, 0})},
    {SL("ness"), PH({C_N, 0}, {V_SCHWA, 0}, {C_S, 0})},
    {SL("less"), PH({C_L, 0}, {V_SCHWA, 0}, {C_S, 0})},
    {SL("ments"), PH({C_M, 0}, {V_SCHWA, 0}, {C_N, 0}, {C_T, 0}, {C_S, 0})},
    {SL("ment"), PH({C_M, 0}, {V_SCHWA, 0}, {C_N, 0}, {C_T, 0})},
    {SL("ful"), PH({C_F, 0}, {V_EL, 0})},
    {SL("ship"), PH({C_SH, 0}, {V_I_SMALL, 2}, {C_P, 0})},
    {SL("hood"), PH({C_H, 0}, {V_UPSILON, 2}, {C_D, 0})},
    {SL("like"), PH({C_L, 0}, {V_AI, 2}, {C_K, 0})},
    {SL("dom"), PH({C_D, 0}, {V_SCHWA, 0}, {C_M, 0})},
    {SL("ish"), PH({V_I_SMALL, 0}, {C_SH, 0})},
    {SL("able"), PH({V_SCHWA, 0}, {C_B, 0}, {V_EL, 0})},
    {SL("ism"), PH({V_I_SMALL, 0}, {C_Z, 0}, {V_SCHWA, 0}, {C_M, 0})},
    {SL("ist"), PH({V_I_SMALL, 0}, {C_S, 0}, {C_T, 0})},
    {SL("wards"), PH({C_W, 0}, {V_SCHWA_R, 0}, {C_D, 0}, {C_Z, 0})},
    {SL("ward"), PH({C_W, 0}, {V_SCHWA_R, 0}, {C_D, 0})},
    {SL("age"), PH({V_I_SMALL, 0}, {C_JH, 0})},
    {SL("ers"), PH({V_SCHWA_R, 0}, {C_Z, 0})},
    {SL("er"), PH({V_SCHWA_R, 0})},
    {SL("est"), PH({V_I_SMALL, 0}, {C_S, 0}, {C_T, 0})},
    {SL("y"), PH({V_I, 0})},
};

typedef struct {
    Str spelling;
    Phones plain;               // before a stem stressed on its first syllable
    Phones stressed;            // otherwise
} Prefix;

#define UNDER PH({V_V_TURNED, 2}, {C_N, 0}, {C_D, 0}, {V_SCHWA_R, 0})
#define OVER PH({V_OU, 2}, {C_V, 0}, {V_SCHWA_R, 0})
#define ANTI PH({V_AE, 2}, {C_N, 0}, {C_T, 0}, {V_I, 0})
#define SEMI PH({C_S, 0}, {V_E_OPEN, 2}, {C_M, 0}, {V_I, 0})
#define NON PH({C_N, 0}, {V_A_LONG, 2}, {C_N, 0})
#define OUT PH({V_AU, 2}, {C_T, 0})
#define PRE PH({C_P, 0}, {C_R, 0}, {V_I_LONG, 2})
static const Prefix prefixes[] = {
    {SL("under"), UNDER, UNDER},
    {SL("over"), OVER, OVER},
    {SL("anti"), ANTI, ANTI},
    {SL("semi"), SEMI, SEMI},
    {SL("non"), NON, NON},
    {SL("out"), OUT, OUT},
    {SL("dis"), PH({C_D, 0}, {V_I_SMALL, 0}, {C_S, 0}), PH({C_D, 0}, {V_I_SMALL, 2}, {C_S, 0})},
    {SL("mis"), PH({C_M, 0}, {V_I_SMALL, 0}, {C_S, 0}), PH({C_M, 0}, {V_I_SMALL, 2}, {C_S, 0})},
    {SL("un"), PH({V_V_TURNED, 0}, {C_N, 0}), PH({V_V_TURNED, 2}, {C_N, 0})},
    {SL("in"), PH({V_I_SMALL, 0}, {C_N, 0}), PH({V_I_SMALL, 2}, {C_N, 0})},
    {SL("re"), PH({C_R, 0}, {V_I_BARRED, 0}), PH({C_R, 0}, {V_I_LONG, 2})},
    {SL("pre"), PRE, PRE},
};

static const struct {
    Str from, to;
} british[] = {
    {SL("isation"), SL("ization")}, {SL("ising"), SL("izing")}, {SL("ised"), SL("ized")}, {SL("ises"), SL("izes")}, {SL("ise"), SL("ize")},
    {SL("yse"), SL("yze")}, {SL("our"), SL("or")}, {SL("ourable"), SL("orable")}, {SL("ours"), SL("ors")}, {SL("oured"), SL("ored")},
    {SL("ouring"), SL("oring")}, {SL("tre"), SL("ter")}, {SL("tres"), SL("ters")}, {SL("bre"), SL("ber")}, {SL("ence"), SL("ense")},
    {SL("ogue"), SL("og")}, {SL("mme"), SL("m")}, {SL("lled"), SL("led")}, {SL("lling"), SL("ling")}, {SL("ller"), SL("ler")},
    {SL("oul"), SL("ol")}, {SL("ae"), SL("e")}, {SL("enqui"), SL("inqui")},
};

// Spellings the stem may have had before an ending starting with a vowel.
static StrVec stems(Str body) {
    const dz_re *short_stem = RX("(?:^|[^aeiou])[aeiou](?:[bcdfgklmnprstvz]|th)$");
    StrVec out = {0};
    VPUSH(out, body);
    const long size = body.n;
    if (size > 2 && body.p[size - 1] == body.p[size - 2] && consonant_letter(body.p[size - 1])) VPUSH(out, str_sub(body, 0, size - 1));   // stopp-ed
    if (size > 0 && (consonant_letter(body.p[size - 1]) || body.p[size - 1] == 'u')) {
        // A short vowel before a single consonant would have doubled it ("hopped"),
        // so "hoped" and "clothed" come from "hope" and "clothe".
        const bool single = re_search(short_stem, body, 0).ok;
        const Str with_e = CAT(body, L("e"));                                   // lov-ed, spong-ing
        VPUSH(out, with_e);
        if (single) {
            for (long k = out.n - 1; k > 0; k--) out.p[k] = out.p[k - 1];
            out.p[0] = with_e;
        }
    }
    if (py_endswith(body, L("i")) && size > 2) VPUSH(out, CAT(str_sub(body, 0, size - 1), L("y")));      // stormi-er
    return out;
}

// Demote the primary stress of the second part of a compound.
static Phones secondary(Phones phones) {
    Phones out = ph_copy(phones);
    for (long k = 0; k < out.n; k++) {
        if (out.p[k].stress == 1) out.p[k].stress = 2;
    }
    return out;
}

static bool truthy(Phones phones) { return phones.n > 0; }

Phones morph_join(Phones stem_in, Phones ending) {
    if (stem_in.n <= 0 || ending.n <= 0) return ph_cat(stem_in, ending);
    Phones stem = ph_cat(stem_in, (Phones){NULL, 0, 0});        // a copy with room for one more
    Phone *back = &stem.p[stem.n - 1];
    const int last = back->id, stress = back->stress;
    const int first = ending.p[0].id, first_stress = ending.p[0].stress;
    bool add_r = false;
    if (is_vowel(first)) {
        if (morph_split_vowel(last) >= 0) {
            *back = (Phone){(uint8_t)morph_split_vowel(last), (int8_t)stress};          // star + ing
            add_r = true;
        } else if (morph_rhotic(last)) {
            add_r = true;                                                               // wander + ing, sure + er
        } else if (last == C_T && stem.n > 1 && (is_vowel(stem.p[stem.n - 2].id) || stem.p[stem.n - 2].id == C_R) && first_stress == 0 &&
                   !(first == V_SCHWA && ending.n > 1 && ending.p[1].id == C_N)) {
            *back = (Phone){C_FLAP, 0};                                                 // wait + ed
        } else if (last == V_I) {
            *back = first != V_I_SMALL ? (Phone){V_I_SMALL, (int8_t)stress} : (Phone){V_I, (int8_t)stress};      // storm·y + er; carry + ing
        }
    } else if (last == V_I && (first == C_N || first == C_L || first == C_F || first == C_M)) {
        *back = (Phone){V_I_SMALL, (int8_t)stress};                                     // happi + ness, happi + ly
    } else if (last == C_N && (first == C_K || first == C_G)) {
        *back = (Phone){C_NG, 0};
    }
    if (add_r) ph_put(&stem, C_R, 0);
    return ph_cat(stem, ending);
}

static const Phone p_iz[] = {{V_I_BARRED, 0}, {C_Z, 0}}, p_s[] = {{C_S, 0}}, p_z[] = {{C_Z, 0}}, p_id[] = {{V_I_BARRED, 0}, {C_D, 0}},
                   p_t[] = {{C_T, 0}}, p_d[] = {{C_D, 0}}, p_i[] = {{V_I, 0}}, p_li[] = {{C_L, 0}, {V_I, 0}}, p_ing[] = {{V_I_SMALL, 0}, {C_NG, 0}};
#define VIEW(a) ((Phones){(Phone *)(a), (long)(sizeof(a) / sizeof(Phone)), 0})

Phones morph_plural(Phones stem) {
    if (stem.n <= 0) dz_throw(DZ_INDEX_ERROR, "tuple index out of range");
    const int last = stem.p[stem.n - 1].id;
    return morph_join(stem, sibilant(last) ? VIEW(p_iz) : voiceless(last) ? VIEW(p_s) : VIEW(p_z));
}

static Phones past(Phones stem) {
    if (stem.n <= 0) dz_throw(DZ_INDEX_ERROR, "tuple index out of range");
    const int last = stem.p[stem.n - 1].id;
    if (last == C_T || last == C_D || last == C_FLAP) return morph_join(stem, VIEW(p_id));
    return morph_join(stem, voiceless(last) || last == C_S || last == C_SH || last == C_CH ? VIEW(p_t) : VIEW(p_d));
}

static Phones adverb(Phones stem) {
    if (stem.n <= 0) dz_throw(DZ_INDEX_ERROR, "tuple index out of range");
    const int last = stem.p[stem.n - 1].id;
    return morph_join(stem, last == V_EL || last == C_L ? VIEW(p_i) : VIEW(p_li));
}

Phones morph_compound(Phones first, Phones second) { return morph_join(first, secondary(second)); }

typedef struct {
    Lookup lookup, part;
    void *user;
    int depth;
} Derive;

enum { AS_PLURAL, AS_PAST, AS_ADVERB, AS_FOUND, AS_VES, AS_ING, AS_ENDING };

static Phones stem_of(const Derive *d, Str spelling) {
    if (spelling.n < 2) return NOPHONES;
    const Phones found = d->lookup(d->user, spelling);
    if (truthy(found)) return found;
    return d->depth < 2 ? morph_derive(spelling, d->lookup, d->part, d->user, d->depth + 1) : NOPHONES;
}

static Phones build(int how, Phones found, Phones ending) {
    switch (how) {
        case AS_PLURAL: return morph_plural(found);
        case AS_PAST: return past(found);
        case AS_ADVERB: return adverb(found);
        case AS_VES: {
            if (found.p[found.n - 1].id != C_F) return NOPHONES;
            Phones voiced = ph_copy(found);
            voiced.p[voiced.n - 1] = (Phone){C_V, 0};
            return morph_join(voiced, VIEW(p_z));
        }
        case AS_ING: return morph_join(found, VIEW(p_ing));
        case AS_ENDING: return morph_join(found, ending);
        default: return found;
    }
}

// The first spelling that has a pronunciation decides; `build` may still give nothing.
static Phones first_of(const Derive *d, StrVec candidates, int how, Phones ending) {
    for (long k = 0; k < candidates.n; k++) {
        const Phones found = stem_of(d, candidates.p[k]);
        if (truthy(found)) return build(how, found, ending);
    }
    return NOPHONES;
}

#define LIST(...) ((StrVec){(Str[]){__VA_ARGS__}, (long)(sizeof((Str[]){__VA_ARGS__}) / sizeof(Str)), 0})

Phones morph_derive(Str word, Lookup lookup, Lookup part, void *user, int depth) {
    const Derive d = {lookup, part, user, depth};
    const long size = word.n;
    const Phones none = NOPHONES;
    if (py_endswith(word, L("'s"))) return first_of(&d, LIST(py_slice(word, 0, -2)), AS_PLURAL, none);
    if (py_endswith(word, L("s'"))) return first_of(&d, LIST(py_slice(word, 0, -1)), AS_FOUND, none);
    Phones found;
    if (py_endswith(word, L("ies")) && size > 4) {
        found = first_of(&d, LIST(CAT(py_slice(word, 0, -3), L("y"))), AS_PLURAL, none);
        if (truthy(found)) return found;
    }
    if (py_endswith(word, L("ves")) && size > 4) {
        found = first_of(&d, LIST(CAT(py_slice(word, 0, -3), L("f")), CAT(py_slice(word, 0, -3), L("fe"))), AS_VES, none);
        if (truthy(found)) return found;
    }
    if (py_endswith(word, L("es")) && size > 3) {
        const c32 before = py_at(word, -3);
        const bool hiss = before == 's' || before == 'x' || before == 'z' || before == 'h';
        found = hiss ? first_of(&d, LIST(py_slice(word, 0, -2)), AS_PLURAL, none) : none;
        if (truthy(found)) return found;
    }
    if (py_endswith(word, L("s")) && !(py_endswith(word, L("ss")) || py_endswith(word, L("us")) || py_endswith(word, L("is"))) && size > 3) {
        found = first_of(&d, LIST(py_slice(word, 0, -1)), AS_PLURAL, none);
        if (truthy(found)) return found;
    }
    if (py_endswith(word, L("ied")) && size > 4) {
        found = first_of(&d, LIST(CAT(py_slice(word, 0, -3), L("y"))), AS_PAST, none);
        if (truthy(found)) return found;
    }
    if (py_endswith(word, L("ed")) && size > 3) {
        found = first_of(&d, stems(py_slice(word, 0, -2)), AS_PAST, none);
        if (truthy(found)) return found;
    }
    if (py_endswith(word, L("ing")) && size > 4) {
        found = first_of(&d, stems(py_slice(word, 0, -3)), AS_ING, none);
        if (truthy(found)) return found;
    }
    if (py_endswith(word, L("ily")) && size > 4) {
        found = first_of(&d, LIST(CAT(py_slice(word, 0, -3), L("y"))), AS_ADVERB, none);
        if (truthy(found)) return found;
    }
    if (py_endswith(word, L("ly")) && size > 3) {
        const Str body = py_slice(word, 0, -2);
        found = py_endswith(word, L("bly")) || py_endswith(word, L("ply"))
            ? first_of(&d, LIST(body, CAT(body, L("le")), CAT(py_slice(word, 0, -1), L("e"))), AS_ADVERB, none)
            : first_of(&d, LIST(body), AS_ADVERB, none);
        if (truthy(found)) return found;
    }
    for (size_t e = 0; e < sizeof endings / sizeof *endings; e++) {
        const Ending *ending = &endings[e];
        const long length = ending->spelling.n;
        if (!py_endswith(word, ending->spelling) || size - length <= 2) continue;
        const Str body = py_slice(word, 0, -length);
        if (str_eq(ending->spelling, L("y")) && !consonant_letter(body.p[body.n - 1])) continue;     // "copay" is not "copa" + y
        const bool vowel_first = is_vowel(ending->phones.p[0].id);
        const StrVec candidates = vowel_first ? stems(body) : py_endswith(body, L("i")) ? LIST(CAT(py_slice(body, 0, -1), L("y")), body) : LIST(body);
        found = first_of(&d, candidates, AS_ENDING, ending->phones);
        if (truthy(found)) return found;
    }
    for (size_t p = 0; p < sizeof prefixes / sizeof *prefixes; p++) {
        const Prefix *prefix = &prefixes[p];
        const long length = prefix->spelling.n;
        if (!py_startswith(word, prefix->spelling) || size - length <= 2) continue;
        found = stem_of(&d, py_slice(word, length, PY_NONE));
        if (truthy(found)) {
            int first_vowel_stress = -1;
            for (long k = 0; k < found.n; k++) {
                if (is_vowel(found.p[k].id)) {
                    first_vowel_stress = found.p[k].stress;
                    break;
                }
            }
            return morph_join(first_vowel_stress == 1 ? prefix->plain : prefix->stressed, found);
        }
    }
    for (size_t b = 0; b < sizeof british / sizeof *british; b++) {
        if (py_contains(word, british[b].from)) {
            found = stem_of(&d, py_replace(word, british[b].from, british[b].to, 1));
            if (truthy(found)) return found;
        }
    }
    if (depth == 0) {
        // Two dictionary words of four letters or more: "sandpiper", "houseplant".
        // Shorter halves turn up by chance too often ("couplet" is not "coup" + "let").
        long best = -1;
        Phones best_left = {0}, best_right = {0};
        for (long cut = 4; cut < size - 3; cut++) {
            const Phones left = part(user, py_slice(word, 0, cut));
            const Phones right = part(user, py_slice(word, cut, PY_NONE));
            if (truthy(left) && truthy(right)) {
                const long score = cut < size - cut ? cut : size - cut;
                if (best < 0 || score > best) {
                    best = score;
                    best_left = left;
                    best_right = right;
                }
            }
        }
        if (best >= 0) return morph_compound(best_left, best_right);
    }
    return NOPHONES;
}

// ---- sentence -----------------------------------------------------------------

// An r-coloured vowel without its r, -1 when the phone is not one.
static int split_vowel(int phone) {
    switch (phone) {
        case V_AR: return V_A_LONG;
        case V_OR_OPEN: return V_O_OPEN_LONG;
        case V_OR: return V_O_LONG;
        case V_IR: return V_I_SMALL;
        case V_ER: return V_E_OPEN;
        case V_UR: return V_UPSILON;
        default: return -1;
    }
}

static bool rhotic(int phone) { return phone == V_SCHWA_R || phone == V_E_REV_LONG || phone == V_AIR; }

static bool has_stress(Phones phones, int level) {
    for (long k = 0; k < phones.n; k++) {
        if (phones.p[k].stress == level) return true;
    }
    return false;
}

static Phones unstress(Phones phones) {
    Phones out = ph_copy(phones);
    for (long k = 0; k < out.n; k++) out.p[k].stress = 0;
    return out;
}

// Give the word a primary stress: on its marked vowel, else on the first vowel.
Phones sentence_promote(Phones phones) {
    if (has_stress(phones, 1)) return phones;
    long target = -1;
    if (has_stress(phones, 2)) {
        for (long i = 0; i < phones.n; i++) {
            if (phones.p[i].stress == 2) target = i;            // the last one
        }
    } else {
        for (long i = 0; i < phones.n; i++) {
            if (is_vowel(phones.p[i].id)) {
                target = i;
                break;
            }
        }
    }
    Phones out = ph_copy(phones);
    if (target >= 0) out.p[target].stress = 1;
    return out;
}

static Phones promoted(const Unit *unit) { return ph_has(unit->final_form) ? unit->final_form : sentence_promote(unit->phones); }

void sentence_stress_clause(UnitVec *units) {
    bool primary_follows = false;
    for (long index = units->n; index-- > 0;) {
        Unit *unit = &units->p[index];
        const bool last = index + 1 == units->n;
        const char *kind = unit->kind;
        Phones phones;
        if (strcmp(kind, "u") == 0) phones = unstress(unit->phones);
        else if (strcmp(kind, "uf") == 0) phones = last ? promoted(unit) : unstress(unit->phones);
        else if (strcmp(kind, "ur") == 0) phones = primary_follows ? unstress(unit->phones) : promoted(unit);
        else if (strcmp(kind, "s") == 0) phones = primary_follows ? unit->phones : promoted(unit);
        else if (strcmp(kind, "si") == 0) phones = !primary_follows ? promoted(unit) : index == 0 ? unit->phones : unstress(unit->phones);
        else if (strcmp(kind, "pf") == 0) phones = last ? promoted(unit) : unit->phones;
        else phones = unit->phones;                             // "c", "p", "ss": as written
        unit->phones = phones;
        primary_follows = primary_follows || has_stress(unit->phones, 1);
    }
    bool any_stress = false;
    for (long u = 0; u < units->n; u++) {
        for (long k = 0; k < units->p[u].phones.n; k++) any_stress = any_stress || units->p[u].phones.p[k].stress != 0;
    }
    if (units->n != 0 && !any_stress) {
        for (long index = units->n; index-- > 0;) {             // a clause is never without any stress
            Unit *unit = &units->p[index];
            bool vowel = false;
            for (long k = 0; k < unit->phones.n; k++) vowel = vowel || is_vowel(unit->phones.p[k].id);
            if (vowel) {
                unit->phones = sentence_promote(unit->phones);
                break;
            }
        }
    }
}

static Str last_word(Str word) {
    for (long k = word.n - 1; k >= 0; k--) {
        if (word.p[k] == ' ') return str_from(word, k + 1);
    }
    return word;
}

static Str first_word(Str word) {
    const long space = str_chr(word, ' ');
    return space < 0 ? word : str_sub(word, 0, space);
}

// Adjust the end of each word to the beginning of the next.
void sentence_join_clause(UnitVec *units) {
    for (long k = 0; k + 1 < units->n; k++) {
        Unit *unit = &units->p[k];
        const Unit *following = &units->p[k + 1];
        if (unit->phones.n <= 0 || following->phones.n <= 0 || !is_vowel(following->phones.p[0].id)) continue;
        const int last = unit->phones.p[unit->phones.n - 1].id;
        const int stress = unit->phones.p[unit->phones.n - 1].stress;
        const Str next_word = first_word(following->word);
        // The phones may be shared with a table or the word cache: change a copy.
        Phones phones = ph_cat(unit->phones, (Phones){NULL, 0, 0});
        Phone *back = &phones.p[phones.n - 1];
        if (str_eq(last_word(unit->word), L("the")) && last == V_SCHWA) {
            *back = (Phone){V_I_SMALL, (int8_t)stress};
        } else if (str_eq(last_word(unit->word), L("to")) && last == V_SCHWA) {
            *back = (Phone){V_UPSILON, (int8_t)stress};
        } else if (str_eq(next_word, L("and")) || str_eq(next_word, L("or")) || str_eq(next_word, L("if"))) {
            continue;                                           // a slight break precedes these: nothing links or flaps into them
        } else if (split_vowel(last) >= 0) {
            *back = (Phone){(uint8_t)split_vowel(last), (int8_t)stress};
            ph_put(&phones, C_R, 0);
        } else if (rhotic(last)) {
            ph_put(&phones, C_R, 0);
        } else if (last == C_T && (str_eq(unit->word, L("it")) || str_eq(unit->word, L("at"))) && unit->phones.n > 1 &&
                   is_vowel(unit->phones.p[unit->phones.n - 2].id)) {
            *back = (Phone){C_FLAP, 0};
        } else {
            continue;
        }
        unit->phones = phones;
    }
}

// Units of a clause as spoken words: an attached unit continues the one before.
PhonesVec sentence_groups(UnitVec units) {
    PhonesVec out = {0};
    for (long k = 0; k < units.n; k++) {
        const Unit *unit = &units.p[k];
        if (unit->attach && out.n != 0) out.p[out.n - 1] = ph_cat(out.p[out.n - 1], unit->phones);
        else VPUSH(out, unit->phones);
    }
    long kept = 0;
    for (long k = 0; k < out.n; k++) {
        if (out.p[k].n > 0) out.p[kept++] = out.p[k];
    }
    out.n = kept;
    return out;
}
