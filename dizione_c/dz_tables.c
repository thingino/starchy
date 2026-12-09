// The hand-written tables that ship with dizione, compiled in (tables.cpp of the C++ port).
#include "dz_internal.h"

typedef struct {
    const char *name;
    const char *text;
    size_t size;
} EmbeddedTable;

#include "tables_data.inc"

static const char *const stress_classes[] = {"u", "uf", "ur", "s", "ss", "si", "pf", "p"};

// The class as a constant string, NULL when it is not one.
static const char *stress_class(Str kind) {
    const char *utf8 = dz_encode(kind);
    for (size_t k = 0; k < sizeof stress_classes / sizeof *stress_classes; k++) {
        if (strcmp(stress_classes[k], utf8) == 0) return stress_classes[k];
    }
    return NULL;
}

static Phones phones_of(dz_arena *arena, Str written) {
    const char *utf8 = dz_encode(written);
    return ph_dup(arena, ph_from_text(utf8, strlen(utf8)));
}

static Pronunciation *pronunciation(dz_arena *arena, Str written) {
    Pronunciation *out = dz_arena_alloc(arena, sizeof(Pronunciation));
    const StrVec parts = py_split(written);
    Symbols symbols = {0};
    for (long k = 0; k < parts.n; k++) VPUSH(symbols, (const char *)dz_encode(parts.p[k]));
    if (is_arpabet(symbols)) {
        out->arpabet = true;
        out->symbols.p = dz_arena_alloc(arena, (size_t)symbols.n * sizeof(char *));
        out->symbols.n = symbols.n;
        for (long k = 0; k < symbols.n; k++) {
            char *copy = dz_arena_alloc(arena, strlen(symbols.p[k]) + 1);
            strcpy(copy, symbols.p[k]);
            out->symbols.p[k] = copy;
        }
        return out;
    }
    out->phones = phones_of(arena, written);
    return out;
}

Str table_text(const char *name) {
    for (size_t k = 0; k < sizeof kEmbeddedTables / sizeof *kEmbeddedTables; k++) {
        if (strcmp(name, kEmbeddedTables[k].name) == 0) return dz_decode(kEmbeddedTables[k].text, kEmbeddedTables[k].size);
    }
    dz_throw(DZ_KEY_ERROR, "%s", name);
}

static RowVec rows_of(Str text) {
    const dz_re *columns = RX("\\t+| {2,}");
    RowVec out = {0};
    long number = 0;
    const StrVec lines = py_splitlines(text);
    for (long k = 0; k < lines.n; k++) {
        number++;
        const Str line = py_strip(lines.p[k]);
        if (line.n == 0 || line.p[0] == '#') continue;
        Row row = {number, re_split(columns, line)};
        for (long c = 0; c < row.columns.n; c++) row.columns.p[c] = py_strip(row.columns.p[c]);
        VPUSH(out, row);
    }
    return out;
}

RowVec table_rows(const char *name) { return rows_of(table_text(name)); }

void table_function_words(dz_arena *arena, dz_map *out) {
    out->arena = arena;
    const RowVec rows = table_rows("function_words.txt");
    for (long k = 0; k < rows.n; k++) {
        const StrVec columns = rows.p[k].columns;
        const char *kind = columns.n == 3 || columns.n == 4 ? stress_class(columns.p[1]) : NULL;
        if (!kind) dz_throw(DZ_VALUE_ERROR, "function_words.txt line %ld: expected word, class, form[, final form]", rows.p[k].number);
        FunctionWord *word = dz_arena_alloc(arena, sizeof(FunctionWord));
        word->kind = kind;
        word->form = phones_of(arena, columns.p[2]);
        word->final_form = columns.n == 4 ? phones_of(arena, columns.p[3]) : NOPHONES;
        smap_at(out, columns.p[0], NULL)->p = word;
    }
}

void table_phrases(dz_arena *arena, dz_map *out, long *longest) {
    out->arena = arena;
    const RowVec rows = table_rows("phrases.txt");
    for (long k = 0; k < rows.n; k++) {
        const StrVec columns = rows.p[k].columns;
        const char *kind = columns.n == 3 || columns.n == 4 ? stress_class(columns.p[1]) : NULL;
        if (!kind) dz_throw(DZ_VALUE_ERROR, "phrases.txt line %ld: expected words, class, form[, final form]", rows.p[k].number);
        Phrase *phrase = dz_arena_alloc(arena, sizeof(Phrase));
        phrase->kind = kind;
        const StrVec parts = py_split_sep(columns.p[2], L("|"), -1);
        phrase->forms = dz_arena_alloc(arena, (size_t)parts.n * sizeof(Phones));
        phrase->n_forms = parts.n;
        for (long f = 0; f < parts.n; f++) phrase->forms[f] = phones_of(arena, parts.p[f]);
        const StrVec words = py_split(columns.p[0]);
        if (phrase->n_forms > 1 && (strcmp(kind, "p") != 0 || phrase->n_forms != words.n)) {
            dz_throw(DZ_VALUE_ERROR, "phrases.txt line %ld: a form with boundaries needs class p and one part per word", rows.p[k].number);
        }
        phrase->final_form = columns.n == 4 ? phones_of(arena, columns.p[3]) : NOPHONES;
        smap_at(out, py_join(L(" "), words), NULL)->p = phrase;
        if (words.n > *longest) *longest = words.n;
    }
}

void table_pronunciations(dz_arena *arena, dz_map *out, const char *name) {
    out->arena = arena;
    const RowVec rows = table_rows(name);
    for (long k = 0; k < rows.n; k++) {
        const StrVec columns = rows.p[k].columns;
        if (columns.n != 2) {
            dz_throw(DZ_VALUE_ERROR, "%ld: expected a word and its pronunciation, separated by a tab or two spaces", rows.p[k].number);
        }
        if (py_split(columns.p[0]).n == 1) smap_at(out, py_lower(columns.p[0]), NULL)->p = pronunciation(arena, columns.p[1]);
    }
}

void table_names(dz_arena *arena, dz_map *out, const char *name) {
    out->arena = arena;
    const RowVec rows = table_rows(name);
    for (long k = 0; k < rows.n; k++) {
        const StrVec columns = rows.p[k].columns;
        const StrVec words = py_split(py_lower(columns.p[0]));
        if (columns.n != 2 || words.n < 2) continue;
        const StrVec parts = py_split_sep(columns.p[1], L("|"), -1);
        if (parts.n != words.n) {
            dz_throw(DZ_VALUE_ERROR, "%ld: '%s' has %ld words and %ld pronunciations; write one per word, separated by |", rows.p[k].number,
                     dz_encode(columns.p[0]), words.n, parts.n);
        }
        Name *spoken = dz_arena_alloc(arena, sizeof(Name));
        spoken->spoken = dz_arena_alloc(arena, (size_t)parts.n * sizeof(Pronunciation));
        spoken->n = parts.n;
        for (long p = 0; p < parts.n; p++) spoken->spoken[p] = *pronunciation(arena, py_strip(parts.p[p]));
        smap_at(out, py_join(L(" "), words), NULL)->p = spoken;
    }
}

void table_mapping(dz_arena *arena, dz_map *out, const char *name) {
    out->arena = arena;
    const RowVec rows = table_rows(name);
    for (long k = 0; k < rows.n; k++) {
        const StrVec columns = rows.p[k].columns;
        Str *value = dz_arena_alloc(arena, sizeof(Str));
        *value = columns.n > 1 ? dz_dup(arena, columns.p[1]) : (Str){(const c32 *)U"", 0};
        smap_at(out, columns.p[0], NULL)->p = value;
    }
}
