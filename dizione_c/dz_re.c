// A small regular-expression matcher that behaves like Python's `re` for the constructs
// dizione uses (pyre.cpp of the C++ port: same parser, same program, same backtracking order
// and the same step limit, so a pattern matches, fails or gives up exactly where it does there).
#include "dz_internal.h"
#include <stdio.h>
#include <stdlib.h>

#define STEP_LIMIT 5000000L

// ---- character sets ---------------------------------------------------------

enum { CLASS_DIGIT = 1, CLASS_NOT_DIGIT = 2, CLASS_WORD = 4, CLASS_NOT_WORD = 8, CLASS_SPACE = 16, CLASS_NOT_SPACE = 32 };

static bool ascii_space(c32 c) { return c == ' ' || (c >= 0x09 && c <= 0x0D); }
static bool ascii_word(c32 c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; }
static c32 ascii_lower(c32 c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; }
static bool is_word_char(c32 c, bool ascii) { return ascii ? ascii_word(c) : uni_is_word(c); }

typedef struct {
    c32 first, last;
} Range;
typedef struct {
    bool negate;
    bool fold;                  // compare the lower-case form of the character
    bool ascii;                 // the ASCII flag: classes and case stop at 127
    uint64_t low[2];            // members below 128
    Range *p;                   // the other members
    long n, cap;
    unsigned classes;
} CharSet;

static void set_add(CharSet *set, c32 c) {
    if (c < 128) set->low[c >> 6] |= (uint64_t)1 << (c & 63);
    else VPUSH(*set, ((Range){c, c}));
}

static void set_add_range(CharSet *set, c32 first, c32 last) {
    for (c32 c = first; c <= last && c < 128; c++) set->low[c >> 6] |= (uint64_t)1 << (c & 63);
    if (last >= 128) VPUSH(*set, ((Range){first > 128 ? first : 128, last}));
}

static void set_finish(CharSet *set) {
    for (long a = 1; a < set->n; a++) {                 // sorted by (first, last)
        const Range moved = set->p[a];
        long b = a;
        while (b > 0 && (set->p[b - 1].first > moved.first || (set->p[b - 1].first == moved.first && set->p[b - 1].last > moved.last))) {
            set->p[b] = set->p[b - 1];
            b--;
        }
        set->p[b] = moved;
    }
    long kept = 0;
    for (long k = 0; k < set->n; k++) {
        const Range range = set->p[k];
        if (kept != 0 && range.first <= set->p[kept - 1].last + 1) {
            if (range.last > set->p[kept - 1].last) set->p[kept - 1].last = range.last;
        } else {
            set->p[kept++] = range;
        }
    }
    set->n = kept;
}

static bool set_member(const CharSet *set, c32 c) {
    if (c < 128) {
        if ((set->low[c >> 6] >> (c & 63)) & 1) return true;
    } else if (set->n != 0) {
        long first = 0, last = set->n;
        while (first < last) {
            const long middle = (first + last) / 2;
            if (c > set->p[middle].last) first = middle + 1;
            else if (c < set->p[middle].first) last = middle;
            else return true;
        }
    }
    const unsigned classes = set->classes;
    if (classes == 0) return false;
    if (classes & (CLASS_DIGIT | CLASS_NOT_DIGIT)) {
        const bool digit = set->ascii ? (c >= '0' && c <= '9') : uni_is_decimal(c);
        if (digit ? (classes & CLASS_DIGIT) : (classes & CLASS_NOT_DIGIT)) return true;
    }
    if (classes & (CLASS_WORD | CLASS_NOT_WORD)) {
        const bool word = is_word_char(c, set->ascii);
        if (word ? (classes & CLASS_WORD) : (classes & CLASS_NOT_WORD)) return true;
    }
    if (classes & (CLASS_SPACE | CLASS_NOT_SPACE)) {
        const bool space = set->ascii ? ascii_space(c) : uni_is_space(c);
        if (space ? (classes & CLASS_SPACE) : (classes & CLASS_NOT_SPACE)) return true;
    }
    return false;
}

static bool set_test(const CharSet *set, c32 c) {
    if (set->fold) c = set->ascii ? ascii_lower(c) : uni_simple_lower(c);
    return set_member(set, c) != set->negate;
}

// ---- the compiled program ---------------------------------------------------

enum {
    OpChar,             // x: the character
    OpCharFold,         // x: lower-case character; the text is folded before comparing
    OpCharFoldAscii,
    OpAny,              // any character but a newline
    OpSet,              // x: set number
    OpSplit,            // try x, then y
    OpJump,             // x
    OpSave,             // x: slot
    OpBegin,            // ^ and \A
    OpEndLine,          // $
    OpEnd,              // \Z
    OpWordBoundary,     // x: 1 for the ASCII flag
    OpNotWordBoundary,
    OpBackRef,          // x: group
    OpBackRefFold,      // x: group, y: 1 for the ASCII flag
    OpAssert,           // x: bit 0 negative, bit 1 behind; y: where to go on; z: width
    OpAssertEnd,
    OpCond,             // x: group, y: where the "no" branch starts
    OpSetReg,           // x: register, set to -1
    OpMarkReg,          // x: register, set to the position
    OpLoopCheck,        // x: register, y: where to go when nothing was consumed
    OpRepeatOne,        // the next instruction (one character) x to y times, as many as possible first; y -1: no limit
    OpMatch,
};

typedef struct {
    uint8_t op;
    int32_t x, y, z;
} Inst;

// The characters a branch can start with. A split whose first branch cannot
// start with the next character goes straight to its second one.
typedef struct {
    uint64_t low[2];
    bool other;
} Guard;

typedef struct {
    char *name;
    int group;
} GroupName;

struct dz_re {
    char *pattern;
    int flags;
    struct { Inst *p; long n, cap; } code;
    struct { CharSet *p; long n, cap; } sets;
    struct { Guard *p; long n, cap; } guards;
    struct { GroupName *p; long n, cap; } names;
    int groups, registers;
    bool begins_at_start;       // the pattern can only match at position 0
    bool has_first;             // the characters a match can start with are known
    uint64_t first_low[2];
    bool first_other;           // a match can start with a character above 127
};

static int group_index(const dz_re *re, const char *name) {
    for (long k = 0; k < re->names.n; k++) {
        if (strcmp(re->names.p[k].name, name) == 0) return re->names.p[k].group;
    }
    return -1;
}

// ---- parsing ----------------------------------------------------------------

typedef struct Node Node;
enum {
    NEmpty, NChar, NCharFold, NCharFoldAscii, NAny, NSet, NCat, NAlt, NGroup, NRepeat,
    NBegin, NEndLine, NEnd, NWordBoundary, NNotWordBoundary, NBackRef, NLook, NCond,
};
struct Node {
    int kind;
    c32 ch;
    int index;                  // Set: set number; Group: group number or -1; BackRef, Cond: group number
    long min, max;              // max -1: no upper bound
    bool lazy, behind, negative, fold, ascii;
    struct { Node **p; long n, cap; } kids;
};

typedef struct {
    Node *node;
    Str name;
} Pending;

typedef struct {
    Str p;
    long i;
    dz_re *program;
    bool fold, ascii;
    struct { Pending *p; long n, cap; } conditions;
} Parser;

static Node *make(int kind) {
    Node *node = dz_talloc(sizeof(Node));
    node->kind = kind;
    node->index = -1;
    return node;
}

static bool is_digit(c32 c) { return c >= '0' && c <= '9'; }
static bool is_octal(c32 c) { return c >= '0' && c <= '7'; }
static bool is_ascii_letter(c32 c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }

static int hex_value(c32 c) {
    if (c >= '0' && c <= '9') return (int)(c - '0');
    if (c >= 'a' && c <= 'f') return (int)(c - 'a') + 10;
    if (c >= 'A' && c <= 'F') return (int)(c - 'A') + 10;
    return -1;
}

static _Noreturn void fail(const Parser *ps, const char *what) {
    dz_throw(DZ_PATTERN_ERROR, "%s at position %ld of pattern %s", what, ps->i, ps->program->pattern);
}

static bool more(const Parser *ps) { return ps->i < ps->p.n; }
static c32 peek(const Parser *ps, long ahead) { return ps->i + ahead < ps->p.n ? ps->p.p[ps->i + ahead] : 0; }

static bool eat(Parser *ps, c32 c) {
    if (more(ps) && ps->p.p[ps->i] == c) {
        ps->i++;
        return true;
    }
    return false;
}

static int name_index(const Parser *ps, Str name) { return group_index(ps->program, dz_encode(name)); }

static Node *alternation(Parser *ps);
static Node *sequence(Parser *ps);
static Node *atom(Parser *ps);

static Node *quantified(Parser *ps, Node *item) {
    if (!more(ps)) return item;
    long min = 0, max = -1;
    const c32 c = peek(ps, 0);
    if (c == '*') {
        ps->i++;
    } else if (c == '+') {
        min = 1;
        ps->i++;
    } else if (c == '?') {
        max = 1;
        ps->i++;
    } else if (c == '{') {
        // {n}, {n,}, {,m}, {n,m}; anything else is a plain brace
        const Str p = ps->p;
        long k = ps->i + 1;
        if (k < p.n && p.p[k] == '}') return item;
        const long low_start = k;
        while (k < p.n && is_digit(p.p[k])) k++;
        const Str low = str_sub(p, low_start, k - low_start);
        Str high = low;
        if (k < p.n && p.p[k] == ',') {
            k++;
            const long high_start = k;
            while (k < p.n && is_digit(p.p[k])) k++;
            high = str_sub(p, high_start, k - high_start);
        }
        if (k >= p.n || p.p[k] != '}') return item;
        ps->i = k + 1;
        min = low.n == 0 ? 0 : (long)py_to_int(low);
        max = high.n == 0 ? -1 : (long)py_to_int(high);
        if (max != -1 && max < min) fail(ps, "min repeat greater than max repeat");
    } else {
        return item;
    }
    Node *node = make(NRepeat);
    node->min = min;
    node->max = max;
    if (eat(ps, '?')) node->lazy = true;
    else if (peek(ps, 0) == '+') fail(ps, "possessive quantifiers are not supported");
    if (more(ps) && (peek(ps, 0) == '*' || peek(ps, 0) == '+' || peek(ps, 0) == '?')) fail(ps, "multiple repeat");
    VPUSH(node->kids, item);
    return node;
}

static Node *set_node(Parser *ps, CharSet set) {
    set_finish(&set);
    Node *node = make(NSet);
    node->index = (int)ps->program->sets.n;
    VPUSH(ps->program->sets, set);
    return node;
}

static Node *literal(Parser *ps, c32 c) {
    Node *node;
    if (!ps->fold) {
        node = make(NChar);
        node->ch = c;
        return node;
    }
    if (ps->ascii) {
        node = make(is_ascii_letter(c) ? NCharFoldAscii : NChar);
        node->ch = is_ascii_letter(c) ? ascii_lower(c) : c;
        return node;
    }
    if (!uni_sre_cased(c)) {
        node = make(NChar);
        node->ch = c;
        return node;
    }
    const c32 lower = uni_simple_lower(c);
    size_t count = 0;
    const uint32_t *extra = uni_extra_cases(lower, &count);
    if (!extra) {
        node = make(NCharFold);
        node->ch = lower;
        return node;
    }
    CharSet set = {0};
    set.fold = true;
    set_add(&set, lower);
    for (size_t k = 0; k < count; k++) set_add(&set, extra[k]);
    return set_node(ps, set);
}

static Node *class_node(Parser *ps, unsigned bits) {
    CharSet set = {0};
    set.classes = bits;
    set.ascii = ps->ascii;
    return set_node(ps, set);
}

// \xNN, \uNNNN, \UNNNNNNNN after the letter has been read.
static c32 hex_escape(Parser *ps, int digits) {
    c32 value = 0;
    for (int k = 0; k < digits; k++) {
        const int digit = more(ps) ? hex_value(peek(ps, 0)) : -1;
        if (digit < 0) fail(ps, "incomplete escape");
        value = value * 16 + (c32)digit;
        ps->i++;
    }
    if (value > 0x10FFFF) fail(ps, "bad escape");
    return value;
}

// An escape that stands for one character, inside or outside a set. Returns
// false when `c` (the character after the backslash) is not one.
static bool simple_escape(Parser *ps, c32 c, bool in_set, c32 *out) {
    switch (c) {
        case 'a': *out = 0x07; return true;
        case 'f': *out = 0x0C; return true;
        case 'n': *out = '\n'; return true;
        case 'r': *out = '\r'; return true;
        case 't': *out = '\t'; return true;
        case 'v': *out = 0x0B; return true;
        case '\\': *out = '\\'; return true;
        case 'b':
            if (in_set) {
                *out = 0x08;
                return true;
            }
            return false;
        case 'x': *out = hex_escape(ps, 2); return true;
        case 'u': *out = hex_escape(ps, 4); return true;
        case 'U': *out = hex_escape(ps, 8); return true;
        default: return false;
    }
}

static unsigned class_bits(c32 c) {
    switch (c) {
        case 'd': return CLASS_DIGIT;
        case 'D': return CLASS_NOT_DIGIT;
        case 'w': return CLASS_WORD;
        case 'W': return CLASS_NOT_WORD;
        case 's': return CLASS_SPACE;
        case 'S': return CLASS_NOT_SPACE;
        default: return 0;
    }
}

static Node *escape(Parser *ps) {
    if (!more(ps)) fail(ps, "bad escape (end of pattern)");
    const c32 c = ps->p.p[ps->i++];
    const unsigned bits = class_bits(c);
    if (bits) return class_node(ps, bits);
    if (c == 'A') return make(NBegin);
    if (c == 'Z') return make(NEnd);
    if (c == 'b' || c == 'B') {
        Node *node = make(c == 'b' ? NWordBoundary : NNotWordBoundary);
        node->ascii = ps->ascii;
        return node;
    }
    c32 value = 0;
    if (simple_escape(ps, c, false, &value)) return literal(ps, value);
    if (c == '0') {
        value = 0;
        for (int k = 0; k < 2 && more(ps) && is_octal(peek(ps, 0)); k++) value = value * 8 + (ps->p.p[ps->i++] - '0');
        return literal(ps, value);
    }
    if (is_digit(c)) {
        long group = (long)(c - '0');
        if (more(ps) && is_digit(peek(ps, 0))) {
            if (is_octal(c) && is_octal(peek(ps, 0)) && is_octal(peek(ps, 1))) fail(ps, "octal escapes are not supported");
            group = group * 10 + (long)(ps->p.p[ps->i++] - '0');
        }
        if (group > ps->program->groups) fail(ps, "invalid group reference");
        Node *node = make(NBackRef);
        node->index = (int)group;
        node->fold = ps->fold;
        node->ascii = ps->ascii;
        return node;
    }
    if (is_ascii_letter(c)) fail(ps, "bad escape");
    return literal(ps, c);
}

static void add_folded(Parser *ps, CharSet *set, c32 c) {
    if (ps->ascii) {
        set_add(set, ascii_lower(c));
        return;
    }
    const c32 lower = uni_simple_lower(c);
    set_add(set, lower);
    size_t count = 0;
    const uint32_t *extra = uni_extra_cases(lower, &count);
    if (extra) {
        for (size_t k = 0; k < count; k++) set_add(set, extra[k]);
    }
}

static Node *char_set(Parser *ps) {
    CharSet set = {0};
    set.ascii = ps->ascii;
    struct { c32 *p; long n, cap; } singles = {0};
    struct { Range *p; long n, cap; } spans = {0};
    set.negate = eat(ps, '^');
    bool any = false;
    for (;;) {
        if (!more(ps)) fail(ps, "unterminated character set");
        c32 c = ps->p.p[ps->i++];
        if (c == ']' && any) break;
        any = true;
        bool is_class = false;
        c32 first = c;
        if (c == '\\') {
            if (!more(ps)) fail(ps, "bad escape (end of pattern)");
            const c32 e = ps->p.p[ps->i++];
            const unsigned bits = class_bits(e);
            if (bits) {
                set.classes |= bits;
                is_class = true;
            } else if (!simple_escape(ps, e, true, &first)) {
                if (is_octal(e)) {
                    first = e - '0';
                    for (int k = 0; k < 2 && more(ps) && is_octal(peek(ps, 0)); k++) first = first * 8 + (ps->p.p[ps->i++] - '0');
                } else if (is_ascii_letter(e) || is_digit(e)) {
                    fail(ps, "bad escape in a character set");
                } else {
                    first = e;
                }
            }
        }
        if (peek(ps, 0) == '-') {
            ps->i++;
            if (!more(ps)) fail(ps, "unterminated character set");
            if (peek(ps, 0) == ']') {
                ps->i++;
                if (!is_class) VPUSH(singles, first);
                VPUSH(singles, (c32)'-');
                break;
            }
            c32 last = ps->p.p[ps->i++];
            bool last_class = false;
            if (last == '\\') {
                if (!more(ps)) fail(ps, "bad escape (end of pattern)");
                const c32 e = ps->p.p[ps->i++];
                if (class_bits(e)) {
                    last_class = true;
                } else if (!simple_escape(ps, e, true, &last)) {
                    if (is_ascii_letter(e) || is_digit(e)) fail(ps, "bad escape in a character set");
                    last = e;
                }
            }
            if (is_class || last_class || last < first) fail(ps, "bad character range");
            VPUSH(spans, ((Range){first, last}));
            continue;
        }
        if (!is_class) VPUSH(singles, first);
    }
    bool fold = false;
    if (ps->fold) {
        // As the re module does: the set holds lower-case members and the text
        // is folded before the test, but only when a member has a case at all.
        for (long k = 0; k < singles.n; k++) fold = fold || (ps->ascii ? is_ascii_letter(singles.p[k]) : uni_sre_cased(singles.p[k]));
        for (long k = 0; k < spans.n; k++) {
            for (c32 c = spans.p[k].first; c <= spans.p[k].last && !fold; c++) fold = ps->ascii ? is_ascii_letter(c) : uni_sre_cased(c);
        }
    }
    if (!fold) {
        for (long k = 0; k < singles.n; k++) set_add(&set, singles.p[k]);
        for (long k = 0; k < spans.n; k++) set_add_range(&set, spans.p[k].first, spans.p[k].last);
        return set_node(ps, set);
    }
    set.fold = true;
    for (long k = 0; k < singles.n; k++) add_folded(ps, &set, singles.p[k]);
    for (long k = 0; k < spans.n; k++) {
        for (c32 c = spans.p[k].first; c <= spans.p[k].last; c++) add_folded(ps, &set, c);
    }
    return set_node(ps, set);
}

static Str until(Parser *ps, c32 stop) {
    const long start = ps->i;
    while (more(ps) && peek(ps, 0) != stop) ps->i++;
    const Str out = str_sub(ps->p, start, ps->i - start);
    if (!eat(ps, stop)) fail(ps, "missing delimiter");
    return out;
}

static Node *close_group(Parser *ps, Node *inner, int capture) {
    if (!eat(ps, ')')) fail(ps, "missing ), unterminated subpattern");
    Node *node = make(NGroup);
    node->index = capture;
    VPUSH(node->kids, inner);
    return node;
}

static Node *group(Parser *ps) {
    dz_re *program = ps->program;
    if (!eat(ps, '?')) {
        const int capture = ++program->groups;
        return close_group(ps, alternation(ps), capture);
    }
    if (!more(ps)) fail(ps, "unexpected end of pattern");
    const c32 c = ps->p.p[ps->i++];
    if (c == ':') return close_group(ps, alternation(ps), -1);
    if (c == '#') {
        until(ps, ')');
        return NULL;
    }
    if (c == 'P') {
        if (eat(ps, '<')) {
            const Str name = until(ps, '>');
            const int capture = ++program->groups;
            GroupName entry = {dz_encode(name), capture};
            VPUSH(program->names, entry);
            return close_group(ps, alternation(ps), capture);
        }
        if (eat(ps, '=')) {
            const Str name = until(ps, ')');
            const int index = name_index(ps, name);
            if (index < 0) fail(ps, "unknown group name");
            Node *node = make(NBackRef);
            node->index = index;
            node->fold = ps->fold;
            node->ascii = ps->ascii;
            return node;
        }
        fail(ps, "unknown extension ?P");
    }
    if (c == '=' || c == '!' || c == '<') {
        Node *node = make(NLook);
        c32 kind = c;
        if (c == '<') {
            if (!more(ps) || (peek(ps, 0) != '=' && peek(ps, 0) != '!')) fail(ps, "unknown extension ?<");
            node->behind = true;
            kind = ps->p.p[ps->i++];
        }
        node->negative = kind == '!';
        Node *inner = alternation(ps);
        VPUSH(node->kids, inner);
        if (!eat(ps, ')')) fail(ps, "missing ), unterminated subpattern");
        return node;
    }
    if (c == '(') {
        const Str name = until(ps, ')');
        Node *node = make(NCond);
        bool number = name.n != 0;
        for (long k = 0; k < name.n; k++) number = number && is_digit(name.p[k]);
        Pending pending = {node, L("")};
        if (number) node->index = (int)py_to_int(name);
        else pending.name = name;
        VPUSH(ps->conditions, pending);
        Node *yes = sequence(ps);
        VPUSH(node->kids, yes);
        Node *no = eat(ps, '|') ? sequence(ps) : make(NEmpty);
        VPUSH(node->kids, no);
        if (peek(ps, 0) == '|') fail(ps, "conditional backref with more than two branches");
        if (!eat(ps, ')')) fail(ps, "missing ), unterminated subpattern");
        return node;
    }
    // flags: (?i), (?a), (?-i:...), (?i:...)
    ps->i--;
    bool on = true, fold = ps->fold, ascii = ps->ascii;
    for (;;) {
        if (!more(ps)) fail(ps, "missing ), unterminated subpattern");
        const c32 f = ps->p.p[ps->i++];
        if (f == '-') {
            on = false;
        } else if (f == 'i') {
            fold = on;
        } else if (f == 'a') {
            ascii = on;
        } else if (f == 'u') {
            ascii = !on;
        } else if (f == ')') {
            ps->fold = fold;
            ps->ascii = ascii;
            return NULL;
        } else if (f == ':') {
            const bool old_fold = ps->fold, old_ascii = ps->ascii;
            ps->fold = fold;
            ps->ascii = ascii;
            Node *node = close_group(ps, alternation(ps), -1);
            ps->fold = old_fold;
            ps->ascii = old_ascii;
            return node;
        } else {
            fail(ps, "unsupported flag or extension");
        }
    }
}

static Node *atom(Parser *ps) {
    const c32 c = ps->p.p[ps->i++];
    switch (c) {
        case '(': return group(ps);
        case '[': return char_set(ps);
        case '.': return make(NAny);
        case '^': return make(NBegin);
        case '$': return make(NEndLine);
        case '\\': return escape(ps);
        case '*':
        case '+':
        case '?': fail(ps, "nothing to repeat");
        default: return literal(ps, c);
    }
}

static Node *sequence(Parser *ps) {
    Node *node = make(NCat);
    while (more(ps) && peek(ps, 0) != '|' && peek(ps, 0) != ')') {
        Node *item = atom(ps);
        if (item) {
            item = quantified(ps, item);
            VPUSH(node->kids, item);
        }
    }
    if (node->kids.n == 1) return node->kids.p[0];
    if (node->kids.n == 0) return make(NEmpty);
    return node;
}

static Node *alternation(Parser *ps) {
    Node *first = sequence(ps);
    if (!(more(ps) && peek(ps, 0) == '|')) return first;
    Node *node = make(NAlt);
    VPUSH(node->kids, first);
    while (eat(ps, '|')) {
        Node *next = sequence(ps);
        VPUSH(node->kids, next);
    }
    return node;
}

static Node *parse(Parser *ps) {
    Node *root = alternation(ps);
    if (ps->i < ps->p.n) fail(ps, ps->p.p[ps->i] == ')' ? "unbalanced parenthesis" : "unexpected character");
    for (long k = 0; k < ps->conditions.n; k++) {
        const Pending *pending = &ps->conditions.p[k];
        const int index = pending->name.n == 0 ? pending->node->index : name_index(ps, pending->name);
        if (index <= 0 || index > ps->program->groups) fail(ps, "unknown group in a conditional");
        pending->node->index = index;
    }
    return root;
}

// ---- analysis ---------------------------------------------------------------

static bool nullable(const Node *node) {
    switch (node->kind) {
        case NChar:
        case NCharFold:
        case NCharFoldAscii:
        case NAny:
        case NSet:
            return false;
        case NCat:
            for (long k = 0; k < node->kids.n; k++) {
                if (!nullable(node->kids.p[k])) return false;
            }
            return true;
        case NAlt:
        case NCond:
            for (long k = 0; k < node->kids.n; k++) {
                if (nullable(node->kids.p[k])) return true;
            }
            return false;
        case NGroup:
            return nullable(node->kids.p[0]);
        case NRepeat:
            return node->min == 0 || nullable(node->kids.p[0]);
        default:
            return true;
    }
}

// The number of characters a look-behind steps back. Python needs it fixed.
static long width(const Node *node, const dz_re *program) {
    switch (node->kind) {
        case NChar:
        case NCharFold:
        case NCharFoldAscii:
        case NAny:
        case NSet:
            return 1;
        case NCat: {
            long total = 0;
            for (long k = 0; k < node->kids.n; k++) total += width(node->kids.p[k], program);
            return total;
        }
        case NAlt:
        case NCond: {
            const long first = width(node->kids.p[0], program);
            for (long k = 0; k < node->kids.n; k++) {
                if (width(node->kids.p[k], program) != first) {
                    dz_throw(DZ_PATTERN_ERROR, "look-behind requires fixed-width pattern: %s", program->pattern);
                }
            }
            return first;
        }
        case NGroup:
            return width(node->kids.p[0], program);
        case NRepeat:
            if (node->min != node->max) dz_throw(DZ_PATTERN_ERROR, "look-behind requires fixed-width pattern: %s", program->pattern);
            return node->min * width(node->kids.p[0], program);
        case NBackRef:
            dz_throw(DZ_PATTERN_ERROR, "look-behind requires fixed-width pattern: %s", program->pattern);
        default:
            return 0;
    }
}

typedef struct {
    uint64_t low[2];
    bool other, unknown;
} First;

static void first_add(First *first, c32 c) {
    if (c < 128) first->low[c >> 6] |= (uint64_t)1 << (c & 63);
    else first->other = true;
}

// Collects the characters a match of `node` can start with. Returns true when
// the node can match without consuming anything.
static bool first_of(const Node *node, const dz_re *program, First *first) {
    switch (node->kind) {
        case NChar:
            first_add(first, node->ch);
            return false;
        case NCharFold:
        case NCharFoldAscii:
            first_add(first, node->ch);
            if (node->ch >= 'a' && node->ch <= 'z') first_add(first, node->ch - 32);
            if (node->kind == NCharFold) first->other = true;       // letters above 127 fold to ASCII ones (the Kelvin sign)
            return false;
        case NAny:
            first->unknown = true;
            return false;
        case NSet: {
            const CharSet *set = &program->sets.p[node->index];
            for (c32 c = 0; c < 128; c++) {
                if (set_test(set, c)) first_add(first, c);
            }
            first->other = first->other || set->negate || set->fold || set->classes != 0 || set->n != 0;
            return false;
        }
        case NCat:
            for (long k = 0; k < node->kids.n; k++) {
                if (!first_of(node->kids.p[k], program, first)) return false;
            }
            return true;
        case NAlt:
        case NCond: {
            bool empty = false;
            for (long k = 0; k < node->kids.n; k++) empty = first_of(node->kids.p[k], program, first) || empty;
            return empty;
        }
        case NGroup:
            return first_of(node->kids.p[0], program, first);
        case NRepeat: {
            const bool empty = first_of(node->kids.p[0], program, first);
            return empty || node->min == 0;
        }
        case NBackRef:
            first->unknown = true;
            return true;
        default:
            return true;
    }
}

static bool begins_at_start(const Node *node) {
    if (node->kind == NBegin) return true;
    if (node->kind == NCat && node->kids.n != 0) return begins_at_start(node->kids.p[0]);
    if (node->kind == NGroup) return begins_at_start(node->kids.p[0]);
    return false;
}

// ---- code generation --------------------------------------------------------

static int add(dz_re *program, int op, int32_t x, int32_t y, int32_t z) {
    VPUSH(program->code, ((Inst){(uint8_t)op, x, y, z}));
    return (int)program->code.n - 1;
}

static int here(const dz_re *program) { return (int)program->code.n; }

// The number (from 1) of the guard for a branch, 0 when the branch can match
// nothing at all or its first character is not known.
static int32_t guard_of(dz_re *program, const Node *branch) {
    First first = {0};
    if (first_of(branch, program, &first) || first.unknown) return 0;
    Guard made = {{first.low[0], first.low[1]}, first.other};
    VPUSH(program->guards, made);
    return (int32_t)program->guards.n;
}

static void emit(dz_re *program, const Node *node);

static void repeat(dz_re *program, const Node *node) {
    const Node *body = node->kids.p[0];
    const bool one = body->kind == NChar || body->kind == NCharFold || body->kind == NCharFoldAscii || body->kind == NAny || body->kind == NSet;
    if (one && !node->lazy) {
        // One character repeated: counted in a loop, and given back one at a
        // time, which is what the general form below does in more steps.
        add(program, OpRepeatOne, (int32_t)node->min, (int32_t)node->max, 0);
        emit(program, body);
        return;
    }
    for (long k = 0; k < node->min; k++) emit(program, body);
    if (node->max == -1) {
        // body* : loop, leaving when an iteration consumed nothing (as Python does)
        const bool guard = nullable(body);
        int reg = -1;
        if (guard) {
            reg = program->registers++;
            add(program, OpSetReg, reg, 0, 0);
        }
        const int top = here(program);
        int check = -1;
        if (guard) check = add(program, OpLoopCheck, reg, 0, 0);
        const int32_t g = node->lazy ? 0 : guard_of(program, body);
        const int fork = add(program, OpSplit, 0, 0, g);
        const int enter = here(program);
        if (guard) add(program, OpMarkReg, reg, 0, 0);
        emit(program, body);
        add(program, OpJump, top, 0, 0);
        const int leave = here(program);
        program->code.p[fork].x = node->lazy ? leave : enter;
        program->code.p[fork].y = node->lazy ? enter : leave;
        if (check >= 0) program->code.p[check].y = leave;
        return;
    }
    // up to (max - min) more: body? nested, each giving up to the common end
    struct { int *p; long n, cap; } forks = {0};
    for (long k = node->min; k < node->max; k++) {
        const int32_t g = node->lazy ? 0 : guard_of(program, body);
        const int fork = add(program, OpSplit, 0, 0, g);
        VPUSH(forks, fork);
        const int enter = here(program);
        emit(program, body);
        program->code.p[fork].x = enter;
    }
    const int leave = here(program);
    for (long k = 0; k < forks.n; k++) {
        Inst *inst = &program->code.p[forks.p[k]];
        if (node->lazy) {
            inst->y = inst->x;
            inst->x = leave;
        } else {
            inst->y = leave;
        }
    }
}

static void emit(dz_re *program, const Node *node) {
    switch (node->kind) {
        case NEmpty: break;
        case NChar: add(program, OpChar, (int32_t)node->ch, 0, 0); break;
        case NCharFold: add(program, OpCharFold, (int32_t)node->ch, 0, 0); break;
        case NCharFoldAscii: add(program, OpCharFoldAscii, (int32_t)node->ch, 0, 0); break;
        case NAny: add(program, OpAny, 0, 0, 0); break;
        case NSet: add(program, OpSet, node->index, 0, 0); break;
        case NCat:
            for (long k = 0; k < node->kids.n; k++) emit(program, node->kids.p[k]);
            break;
        case NAlt: {
            struct { int *p; long n, cap; } exits = {0};
            for (long k = 0; k < node->kids.n; k++) {
                if (k + 1 == node->kids.n) {
                    emit(program, node->kids.p[k]);
                    break;
                }
                const int32_t g = guard_of(program, node->kids.p[k]);
                const int split = add(program, OpSplit, 0, 0, g);
                program->code.p[split].x = here(program);
                emit(program, node->kids.p[k]);
                const int jump = add(program, OpJump, 0, 0, 0);
                VPUSH(exits, jump);
                program->code.p[split].y = here(program);
            }
            for (long k = 0; k < exits.n; k++) program->code.p[exits.p[k]].x = here(program);
            break;
        }
        case NGroup:
            if (node->index >= 0) add(program, OpSave, 2 * node->index, 0, 0);
            emit(program, node->kids.p[0]);
            if (node->index >= 0) add(program, OpSave, 2 * node->index + 1, 0, 0);
            break;
        case NRepeat: repeat(program, node); break;
        case NBegin: add(program, OpBegin, 0, 0, 0); break;
        case NEndLine: add(program, OpEndLine, 0, 0, 0); break;
        case NEnd: add(program, OpEnd, 0, 0, 0); break;
        case NWordBoundary: add(program, OpWordBoundary, node->ascii ? 1 : 0, 0, 0); break;
        case NNotWordBoundary: add(program, OpNotWordBoundary, node->ascii ? 1 : 0, 0, 0); break;
        case NBackRef: add(program, node->fold ? OpBackRefFold : OpBackRef, node->index, node->ascii ? 1 : 0, 0); break;
        case NLook: {
            const long back = node->behind ? width(node->kids.p[0], program) : 0;
            const int lookaround = add(program, OpAssert, (node->negative ? 1 : 0) | (node->behind ? 2 : 0), 0, (int32_t)back);
            emit(program, node->kids.p[0]);
            // Only an assertion that holds a group can change what the groups hold.
            for (int k = lookaround + 1; k < here(program); k++) {
                if (program->code.p[k].op == OpSave) {
                    program->code.p[lookaround].x |= 4;
                    break;
                }
            }
            add(program, OpAssertEnd, 0, 0, 0);
            program->code.p[lookaround].y = here(program);
            break;
        }
        case NCond: {
            const int cond = add(program, OpCond, node->index, 0, 0);
            emit(program, node->kids.p[0]);
            const int jump = add(program, OpJump, 0, 0, 0);
            program->code.p[cond].y = here(program);
            emit(program, node->kids.p[1]);
            program->code.p[jump].x = here(program);
            break;
        }
    }
}

// ---- matching ---------------------------------------------------------------

enum { FrameBranch, FrameCapture, FrameRegister, FrameSnapshot, FrameRepeat };

typedef struct {
    int32_t kind, index;
    long value;
    long least;                 // FrameRepeat: the position it may not go back past
} Frame;

// The backtracking stack is kept between calls, so a search does not start by growing it.
static struct {
    Frame *p;
    long n, cap;
} stack;

static void push(int32_t kind, int32_t index, long value, long least) {
    if (stack.n == stack.cap) {
        const long cap = stack.cap ? stack.cap * 2 : 256;
        Frame *p = realloc(stack.p, (size_t)cap * sizeof(Frame));
        if (!p) dz_throw(DZ_OTHER_ERROR, "std::bad_alloc");
        stack.p = p;
        stack.cap = cap;
    }
    stack.p[stack.n++] = (Frame){kind, index, value, least};
}

// Does the one-character instruction `inst` accept `c`?
static inline bool accepts(const dz_re *program, const Inst *inst, c32 c) {
    switch (inst->op) {
        case OpChar: return c == (c32)inst->x;
        case OpCharFold: return uni_simple_lower(c) == (c32)inst->x;
        case OpCharFoldAscii: return ascii_lower(c) == (c32)inst->x;
        case OpAny: return c != '\n';
        case OpSet: return set_test(&program->sets.p[inst->x], c);
        default: return false;
    }
}

typedef struct {
    Str text;
    long *caps, n_caps;
    long *regs;
    struct { long **p; long n, cap; } snapshots;
    long steps, start;
    bool must_advance, match_all;
} State;

static bool boundary(const State *state, long position, bool ascii) {
    const long size = state->text.n;
    if (size == 0) return false;
    const bool before = position > 0 && is_word_char(state->text.p[position - 1], ascii);
    const bool after = position < size && is_word_char(state->text.p[position], ascii);
    return before != after;
}

// Runs the program from `pc` at `position`. Returns true at OpMatch (top
// level) or OpAssertEnd (inside an assertion); the frames above `base` are the
// caller's to drop. On failure everything above `base` has been undone.
static bool run(const dz_re *program, State *state, int pc, long position, long base, bool top, long *end) {
    const c32 *text = state->text.p;
    const long size = state->text.n;
    const Inst *code = program->code.p;
    for (;;) {
        if (++state->steps > STEP_LIMIT) dz_throw(DZ_STEP_LIMIT, "a pattern needed too many steps on this text");
        const Inst *inst = &code[pc];
        bool ok = true;
        switch (inst->op) {
            case OpChar:
                if (position < size && text[position] == (c32)inst->x) position++, pc++;
                else ok = false;
                break;
            case OpCharFold:
                if (position < size && uni_simple_lower(text[position]) == (c32)inst->x) position++, pc++;
                else ok = false;
                break;
            case OpCharFoldAscii:
                if (position < size && ascii_lower(text[position]) == (c32)inst->x) position++, pc++;
                else ok = false;
                break;
            case OpAny:
                if (position < size && text[position] != '\n') position++, pc++;
                else ok = false;
                break;
            case OpSet:
                if (position < size && set_test(&program->sets.p[inst->x], text[position])) position++, pc++;
                else ok = false;
                break;
            case OpSplit:
                if (inst->z != 0) {
                    const Guard *guard = &program->guards.p[inst->z - 1];
                    bool allowed = false;
                    if (position < size) {
                        const c32 c = text[position];
                        allowed = c < 128 ? ((guard->low[c >> 6] >> (c & 63)) & 1) != 0 : guard->other;
                    }
                    if (!allowed) {
                        pc = inst->y;
                        break;
                    }
                }
                push(FrameBranch, inst->y, position, 0);
                pc = inst->x;
                break;
            case OpJump:
                pc = inst->x;
                break;
            case OpSave:
                push(FrameCapture, inst->x, state->caps[inst->x], 0);
                state->caps[inst->x] = position;
                pc++;
                break;
            case OpBegin:
                ok = position == 0;
                pc++;
                break;
            case OpEndLine:
                ok = position == size || (position == size - 1 && text[position] == '\n');
                pc++;
                break;
            case OpEnd:
                ok = position == size;
                pc++;
                break;
            case OpWordBoundary:
                ok = boundary(state, position, inst->x != 0);
                pc++;
                break;
            case OpNotWordBoundary:
                ok = !boundary(state, position, inst->x != 0);
                pc++;
                break;
            case OpBackRef:
            case OpBackRefFold: {
                const long from = state->caps[2 * inst->x];
                const long to = state->caps[2 * inst->x + 1];
                if (from < 0 || to < from || position + (to - from) > size) {
                    ok = false;
                    break;
                }
                for (long k = 0; k < to - from && ok; k++) {
                    c32 a = text[from + k];
                    c32 b = text[position + k];
                    if (inst->op == OpBackRefFold) {
                        a = inst->y ? ascii_lower(a) : uni_simple_lower(a);
                        b = inst->y ? ascii_lower(b) : uni_simple_lower(b);
                    }
                    ok = a == b;
                }
                if (ok) {
                    position += to - from;
                    pc++;
                }
                break;
            }
            case OpAssert: {
                const bool negative = (inst->x & 1) != 0;
                const bool behind = (inst->x & 2) != 0;
                bool found = false;
                if (!behind || position >= inst->z) {
                    const long mark = stack.n;
                    const bool captures = (inst->x & 4) != 0;
                    long *saved = NULL;
                    const size_t caps_size = (size_t)state->n_caps * sizeof(long);
                    if (captures) {
                        saved = dz_talloc(caps_size);
                        memcpy(saved, state->caps, caps_size);
                    }
                    long unused = 0;
                    found = run(program, state, pc + 1, behind ? position - inst->z : position, mark, false, &unused);
                    // An assertion is not entered again: what it left to try is dropped.
                    stack.n = mark;
                    if (captures && found) {
                        if (negative) {
                            memcpy(state->caps, saved, caps_size);
                        } else if (memcmp(state->caps, saved, caps_size) != 0) {
                            VPUSH(state->snapshots, saved);
                            push(FrameSnapshot, (int32_t)state->snapshots.n - 1, 0, 0);
                        }
                    }
                }
                ok = found != negative;
                pc = inst->y;
                break;
            }
            case OpAssertEnd:
                *end = position;
                return true;
            case OpCond: {
                const long from = state->caps[2 * inst->x];
                const long to = state->caps[2 * inst->x + 1];
                pc = (from >= 0 && to >= from) ? pc + 1 : inst->y;
                break;
            }
            case OpSetReg:
                push(FrameRegister, inst->x, state->regs[inst->x], 0);
                state->regs[inst->x] = -1;
                pc++;
                break;
            case OpMarkReg:
                push(FrameRegister, inst->x, state->regs[inst->x], 0);
                state->regs[inst->x] = position;
                pc++;
                break;
            case OpLoopCheck:
                pc = state->regs[inst->x] == position ? inst->y : pc + 1;
                break;
            case OpRepeatOne: {
                const Inst *one = &code[pc + 1];
                const long first = position;
                const long most = inst->y < 0 ? size : (size < first + inst->y ? size : first + inst->y);
                while (position < most && accepts(program, one, text[position])) position++;
                if (position - first < inst->x) {
                    ok = false;
                    break;
                }
                if (position - first > inst->x) push(FrameRepeat, pc + 2, position, first + inst->x);
                pc += 2;
                break;
            }
            case OpMatch:
                if (top && ((state->match_all && position != size) || (state->must_advance && position == state->start))) {
                    ok = false;
                    break;
                }
                *end = position;
                return true;
        }
        if (ok) continue;
        // Back to the last branch not yet tried, undoing what was set since.
        bool resumed = false;
        while (stack.n > base) {
            const Frame frame = stack.p[--stack.n];
            if (frame.kind == FrameBranch) {
                pc = frame.index;
                position = frame.value;
                resumed = true;
                break;
            }
            if (frame.kind == FrameRepeat) {
                // Give characters back, one at a time. When a plain character must
                // follow, only the places where it stands are worth going on from.
                long back = frame.value - 1;
                const Inst *next = &code[frame.index];
                if (next->op == OpChar) {
                    while (back >= frame.least && !(back < size && text[back] == (c32)next->x)) back--;
                    if (back < frame.least) continue;
                }
                position = back;
                pc = frame.index;
                if (position > frame.least) push(FrameRepeat, frame.index, position, frame.least);
                resumed = true;
                break;
            }
            if (frame.kind == FrameCapture) state->caps[frame.index] = frame.value;
            else if (frame.kind == FrameRegister) state->regs[frame.index] = frame.value;
            else memcpy(state->caps, state->snapshots.p[frame.index], (size_t)state->n_caps * sizeof(long));
        }
        if (!resumed) return false;
    }
}

// ---- compiling --------------------------------------------------------------

static struct {
    bool on;
    struct { char *pattern; int flags; } *p;
    long n, cap;
} record;

void re_record(bool on) { record.on = on; }

void re_recorded(void (*each)(const char *pattern, int flags, void *user), void *user) {
    for (long k = 0; k < record.n; k++) each(record.p[k].pattern, record.p[k].flags, user);
}

static void *keep(const void *items, long count, size_t item_size) {
    if (count == 0) return NULL;
    void *p = malloc((size_t)count * item_size);
    if (!p) dz_throw(DZ_OTHER_ERROR, "std::bad_alloc");
    return memcpy(p, items, (size_t)count * item_size);
}

void re_free(dz_re *re) {
    if (!re) return;
    for (long k = 0; k < re->sets.n; k++) free(re->sets.p[k].p);
    for (long k = 0; k < re->names.n; k++) free(re->names.p[k].name);
    free(re->code.p);
    free(re->sets.p);
    free(re->guards.p);
    free(re->names.p);
    free(re->pattern);
    free(re);
}

dz_re *re_compile(const char *pattern, int flags) {
    // Built in the scratch arena, then copied: a pattern outlives the text it was first met in.
    dz_re *program = dz_talloc(sizeof(dz_re));
    program->pattern = (char *)pattern;
    program->flags = flags;
    Parser parser = {dz_decode(pattern, strlen(pattern)), 0, program, (flags & RE_IGNORECASE) != 0, (flags & RE_ASCII) != 0, {0}};
    const Node *root = parse(&parser);
    emit(program, root);
    add(program, OpMatch, 0, 0, 0);
    First first = {0};
    const bool empty = first_of(root, program, &first);
    if (!empty && !first.unknown) {
        program->has_first = true;
        program->first_low[0] = first.low[0];
        program->first_low[1] = first.low[1];
        program->first_other = first.other;
    }
    program->begins_at_start = begins_at_start(root);

    dz_re *re = malloc(sizeof(dz_re));
    if (!re) dz_throw(DZ_OTHER_ERROR, "std::bad_alloc");
    *re = *program;
    re->pattern = strdup(pattern);
    re->code.p = keep(program->code.p, program->code.n, sizeof(Inst));
    re->sets.p = keep(program->sets.p, program->sets.n, sizeof(CharSet));
    for (long k = 0; k < re->sets.n; k++) re->sets.p[k].p = keep(re->sets.p[k].p, re->sets.p[k].n, sizeof(Range));
    re->guards.p = keep(program->guards.p, program->guards.n, sizeof(Guard));
    re->names.p = keep(program->names.p, program->names.n, sizeof(GroupName));
    for (long k = 0; k < re->names.n; k++) re->names.p[k].name = strdup(re->names.p[k].name);
    if (record.on) {
        if (record.n == record.cap) {
            record.cap = record.cap ? 2 * record.cap : 256;
            record.p = realloc(record.p, (size_t)record.cap * sizeof *record.p);
        }
        record.p[record.n].pattern = strdup(pattern);
        record.p[record.n++].flags = flags;
    }
    return re;
}

int re_groups(const dz_re *re) { return re->groups; }

// ---- searching ----------------------------------------------------------------

static void state_init(State *state, const dz_re *re, Str text) {
    memset(state, 0, sizeof *state);
    state->text = text;
    state->n_caps = 2 * (re->groups + 1);
    state->caps = dz_talloc((size_t)state->n_caps * sizeof(long));
    state->regs = dz_talloc((size_t)(re->registers + 1) * sizeof(long));
    for (long k = 0; k < state->n_caps; k++) state->caps[k] = -1;
    for (int k = 0; k < re->registers; k++) state->regs[k] = -1;
    stack.n = 0;
}

static Match find(const dz_re *re, Str text, long start, bool must_advance, bool anchored) {
    State state;
    if (text.n < 0) text.n = 0;
    state_init(&state, re, text);
    const long size = text.n;
    for (long at = start; at <= size; at++) {
        const bool first_try = at == start;
        if (re->has_first) {
            if (at == size) break;
            const c32 c = text.p[at];
            const bool possible = c < 128 ? ((re->first_low[c >> 6] >> (c & 63)) & 1) != 0 : re->first_other;
            if (!possible) {
                if (anchored) break;
                continue;
            }
        }
        if (!first_try) {
            for (long k = 0; k < state.n_caps; k++) state.caps[k] = -1;
            for (int k = 0; k < re->registers; k++) state.regs[k] = -1;
            stack.n = 0;
            state.snapshots.n = 0;
        }
        state.steps = 0;
        state.start = at;
        state.must_advance = must_advance && first_try;
        long end = 0;
        if (run(re, &state, 0, at, 0, true, &end)) {
            state.caps[0] = at;
            state.caps[1] = end;
            return (Match){true, text, state.caps, re};
        }
        if (anchored || re->begins_at_start) break;
    }
    return (Match){false, text, NULL, re};
}

Match re_search(const dz_re *re, Str text, long position) { return find(re, text, position, false, false); }
Match re_match(const dz_re *re, Str text, long position) { return find(re, text, position, false, true); }

Match re_fullmatch(const dz_re *re, Str text) {
    State state;
    if (text.n < 0) text.n = 0;
    state_init(&state, re, text);
    state.match_all = true;
    long end = 0;
    if (!run(re, &state, 0, 0, 0, true, &end)) return (Match){false, text, NULL, re};
    state.caps[0] = 0;
    state.caps[1] = end;
    return (Match){true, text, state.caps, re};
}

MatchVec re_finditer(const dz_re *re, Str text) {
    MatchVec out = {0};
    long start = 0;
    bool must_advance = false;
    for (;;) {
        const Match found = find(re, text, start, must_advance, false);
        if (!found.ok) break;
        must_advance = m_end(&found, 0) == m_start(&found, 0);
        start = m_end(&found, 0);
        VPUSH(out, found);
    }
    return out;
}

StrVec re_findall(const dz_re *re, Str text) {
    if (re->groups > 1) dz_throw(DZ_PATTERN_ERROR, "findall with several groups: use finditer");
    StrVec out = {0};
    const MatchVec found = re_finditer(re, text);
    for (long k = 0; k < found.n; k++) VPUSH(out, m_group(&found.p[k], re->groups));
    return out;
}

StrVec re_split(const dz_re *re, Str text) {
    StrVec out = {0};
    long last = 0, start = 0;
    bool must_advance = false;
    for (;;) {
        const Match found = find(re, text, start, must_advance, false);
        if (!found.ok) break;
        VPUSH(out, str_sub(text, last, m_start(&found, 0) - last));
        for (int group = 1; group <= re->groups; group++) VPUSH(out, m_group(&found, group));
        must_advance = m_end(&found, 0) == m_start(&found, 0);
        last = start = m_end(&found, 0);
    }
    VPUSH(out, str_from(text, last));
    return out;
}

Str re_sub_with(const dz_re *re, re_fn function, void *user, Str text) {
    StrBuf out = {0};
    long copied = 0, start = 0;
    bool must_advance = false, any = false;
    for (;;) {
        const Match found = find(re, text, start, must_advance, false);
        if (!found.ok) break;
        any = true;
        const long begin = m_start(&found, 0), end = m_end(&found, 0);
        sb_add(&out, str_sub(text, copied, begin - copied));
        sb_add(&out, function(&found, user));
        copied = end;
        must_advance = end == begin;
        start = end;
    }
    if (!any) return text;
    sb_add(&out, str_from(text, copied));
    return sb_str(&out);
}

// The template, as Python reads it: \1, \g<1>, \g<name>, and the usual escapes.
typedef struct {
    Str text;
    int group;
} Piece;
typedef struct {
    Piece *p;
    long n, cap;
} Pieces;

static Str sub_piece(const Match *found, void *user) {
    const Pieces *pieces = user;
    StrBuf out = {0};
    for (long k = 0; k < pieces->n; k++) {
        if (pieces->p[k].group < 0) sb_add(&out, pieces->p[k].text);
        else sb_add(&out, m_group(found, pieces->p[k].group));
    }
    return sb_str(&out);
}

Str re_sub(const dz_re *re, Str replacement, Str text) {
    Pieces pieces = {0};
    StrBuf literal = {0};
#define FLUSH() \
    do { \
        if (literal.n != 0) { \
            VPUSH(pieces, ((Piece){sb_str(&literal), -1})); \
            literal = (StrBuf){0}; \
        } \
    } while (0)
    for (long i = 0; i < replacement.n; i++) {
        const c32 c = replacement.p[i];
        if (c != '\\' || i + 1 >= replacement.n) {
            sb_put(&literal, c);
            continue;
        }
        const c32 next = replacement.p[++i];
        if (next == 'g') {
            if (i + 1 >= replacement.n || replacement.p[i + 1] != '<') dz_throw(DZ_PATTERN_ERROR, "missing < in a replacement");
            long close = -1;
            for (long k = i + 2; k < replacement.n; k++) {
                if (replacement.p[k] == '>') {
                    close = k;
                    break;
                }
            }
            if (close < 0) dz_throw(DZ_PATTERN_ERROR, "missing > in a replacement");
            const Str name = str_sub(replacement, i + 2, close - i - 2);
            bool number = name.n != 0;
            for (long k = 0; k < name.n; k++) number = number && is_digit(name.p[k]);
            const int group = number ? (int)py_to_int(name) : group_index(re, dz_encode(name));
            if (group < 0 || group > re->groups) dz_throw(DZ_PATTERN_ERROR, "unknown group in a replacement");
            FLUSH();
            VPUSH(pieces, ((Piece){L(""), group}));
            i = close;
        } else if (is_digit(next)) {
            int group = (int)(next - '0');
            if (next != '0' && i + 1 < replacement.n && is_digit(replacement.p[i + 1])) group = group * 10 + (int)(replacement.p[++i] - '0');
            if (next == '0' || group > re->groups) dz_throw(DZ_PATTERN_ERROR, "invalid group reference in a replacement");
            FLUSH();
            VPUSH(pieces, ((Piece){L(""), group}));
        } else {
            switch (next) {
                case 'n': sb_put(&literal, '\n'); break;
                case 't': sb_put(&literal, '\t'); break;
                case 'r': sb_put(&literal, '\r'); break;
                case 'f': sb_put(&literal, 0x0C); break;
                case 'v': sb_put(&literal, 0x0B); break;
                case 'a': sb_put(&literal, 0x07); break;
                case 'b': sb_put(&literal, 0x08); break;
                case '\\': sb_put(&literal, '\\'); break;
                default:
                    if (is_ascii_letter(next)) dz_throw(DZ_PATTERN_ERROR, "bad escape in a replacement");
                    sb_put(&literal, '\\');
                    sb_put(&literal, next);
            }
        }
    }
    FLUSH();
#undef FLUSH
    return re_sub_with(re, sub_piece, &pieces, text);
}

// ---- matches ----------------------------------------------------------------

bool m_has(const Match *m, int group) {
    if (!m->ok || group < 0 || group > m->re->groups) return false;
    return m->spans[2 * group] >= 0 && m->spans[2 * group + 1] >= m->spans[2 * group];
}

Str m_group(const Match *m, int group) {
    if (!m_has(m, group)) return L("");
    return str_sub(m->text, m->spans[2 * group], m->spans[2 * group + 1] - m->spans[2 * group]);
}

long m_start(const Match *m, int group) { return m_has(m, group) ? m->spans[2 * group] : -1; }
long m_end(const Match *m, int group) { return m_has(m, group) ? m->spans[2 * group + 1] : -1; }
int m_name(const Match *m, const char *name) { return m->re ? group_index(m->re, name) : -1; }

char *re_escape(Str text) {
    static const c32 special[] = U"()[]{}?*+-|^$\\.&~# \t\n\r\v\f";
    char *out = dz_talloc((size_t)text.n * 5 + 1);
    size_t at = 0;
    for (long i = 0; i < text.n; i++) {
        for (const c32 *s = special; *s; s++) {
            if (*s == text.p[i]) {
                out[at++] = '\\';
                break;
            }
        }
        at += dz_utf8(out + at, text.p[i]);
    }
    out[at] = 0;
    return out;
}
