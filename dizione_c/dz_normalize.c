// The order of the passes over a text, the signs, and the words themselves
// (normalize.cpp of the C++ port; the patterns are the same, character for character).
#include "dz_internal.h"

#define DZ_SIZES "XXXL|XXL|XXS|XL|XS|S|M|L"
// "A", "a" and the small letters chat writes for a word ("k", "u", "r") are read
// as words. Beside a sign or alone in brackets they stand for something and are
// named: "a=10", "b>a", "k = k + 1", "(a)". After "=" or a spaced sign the letter
// must not open a phrase ("mode = a set of notes").
#define DZ_SIGN "[<>+*/^≤≥≠≈×÷±]"
#define DZ_SPACED_SIGN " [<>+*≤≥≠≈×÷±] "
#define DZ_NO_PHRASE "(?![\\w'’-]|\\s+(?!(?:and|or|then|if|when|where|while|for|is|are|was|but|so|in|to)\\b)[A-Za-z])"

#define CB(name) static Str name(const Match *m, __attribute__((unused)) void *user)
#define G(i) m_group(m, i)
#define IS_WORD(n, word) dz_is_word((n)->owner, word)
#define EMPTY(s) ((s).n <= 0)

static bool is_mark_of(const Token *token, const c32 *marks) {
    if (!(token->punct && token->mark.n == 1)) return false;
    for (; *marks; marks++) {
        if (*marks == token->mark.p[0]) return true;
    }
    return false;
}

// An accented Latin letter without its accent ("café" is in the dictionary
// as "cafe"). Other characters are left alone.
static void plain_letter(StrBuf *out, c32 c) {
    if (c < 0x80 || !uni_is_alpha(c)) {
        sb_put(out, c);
        return;
    }
    switch (c) {
        case 0xDF: sb_add(out, L("ss")); return;        // sharp s
        case 0xE6: sb_add(out, L("ae")); return;
        case 0xC6: sb_add(out, L("Ae")); return;
        case 0x153: sb_add(out, L("oe")); return;
        case 0x152: sb_add(out, L("Oe")); return;
        case 0xF8: sb_add(out, L("o")); return;
        case 0xD8: sb_add(out, L("O")); return;
        case 0x111: sb_add(out, L("d")); return;
        case 0x142: sb_add(out, L("l")); return;
        case 0x141: sb_add(out, L("L")); return;
        default: break;
    }
    const Str parts = uni_nfkd(str1(&c));
    StrBuf base = {0};
    for (long k = 0; k < parts.n; k++) {
        if (uni_combining(parts.p[k]) == 0) sb_put(&base, parts.p[k]);
    }
    if (py_is_ascii(sb_str(&base)) && py_isalpha(sb_str(&base))) sb_add(out, sb_str(&base));
    else sb_put(out, c);
}

// Words whose accent is the only sign of how they are read: without it "résumé" is "resume".
static Str accent_decides(Str word) {
    static const struct {
        Str word, said;
    } table[] = {
        {SL("résumé"), SL("R EH1 Z AH0 M EY2")}, {SL("resumé"), SL("R EH1 Z AH0 M EY2")}, {SL("exposé"), SL("EH2 K S P OW0 Z EY1")},
        {SL("rosé"), SL("R OW0 Z EY1")},         {SL("pâté"), SL("P AA0 T EY1")},         {SL("maté"), SL("M AA1 T EY2")},
        {SL("saké"), SL("S AA1 K EY2")},         {SL("lamé"), SL("L AA0 M EY1")},
    };
    for (size_t k = 0; k < sizeof table / sizeof *table; k++) {
        if (str_eq(word, table[k].word)) return table[k].said;
    }
    dz_throw(DZ_KEY_ERROR, "%s", dz_encode(word));
}

CB(angle_marks) {
    const Str whole = G(0);
    return CAT(str_char(K_ANGLE_MARK), str_sub(whole, 1, whole.n - 2), str_char(K_ANGLE_MARK));
}

// `text` with the angle brackets that enclose something replaced by a mark,
// one for one, the inner ones first.
Str without_angles(Str text) {
    while (py_has(text, '<') && py_has(text, '>')) {
        // "<b>", "</p>", "<your name>", "Vec<u64>", "map<int, int>": angle brackets that
        // enclose something. The "<" and ">" that are left may compare two things.
        const Str marked = re_sub_with(RX("(?<![\\w)" DZ_END DZ_IS "])<[A-Za-z0-9/!?][^<>(){}+*;|\\n]*>"
                                          "|(?<=[\\w" DZ_END DZ_IS "])<[^<>(){}+*;|\\n]{1,80}>(?![\\w$])"
                                          "|</?[A-Za-z][\\w-]+/?>"),
                                       angle_marks, NULL, text);
        if (str_eq(marked, text)) break;
        text = marked;
    }
    return text;
}

// A comparison between two values is said with "is": "67 > 66" is "sixty seven
// is greater than sixty six", "see if b>a" is "see if B is greater than A". A
// value is a figure, a single letter or a closing bracket, with the same space
// (or none) on both sides of the sign. "Is" is left out where the comparison
// only describes the value: "for n > 4", "any q > 0", "an integer k ≥ 2". The
// mark is put after the first value and stays there while the figures around
// it are turned into words.
CB(mark_comparison) {
    static const c32 clause_openers[] =
        U"if elif while when whenever where whether that because since as and or but so then think thinks "
        U"thought know knows say says said suppose assume means implies hence thus therefore although though "
        U"unless until once else also clearly obviously indeed here now again first next finally similarly "
        U"otherwise however moreover";
    const Str plain = *(const Str *)user;
    const Str before = str_sub(plain, 0, m_start(m, 0));
    const Str after = str_from(plain, m_end(m, 0));
    const Match value = re_search(RX("(?:(?<![\\w.,])\\d[\\d.,]*%?|(?<![\\w'’.-])[A-Za-z]|[)\\]])$"), before, 0);
    const int sign = m_name(m, "sign");
    if (py_at(plain, m_start(m, sign)) != py_at(m_group(m, sign), 0) || !value.ok ||
        !re_match(RX("(?:[-+]?[$£€¥₹]?\\d[\\d.,]*%?(?!\\w)|\\.\\d|[A-Za-z](?![\\w'’])|[(\\[])"), after, 0).ok) {
        return G(0);
    }
    long start = m_start(&value, 0);
    const Str found = m_group(&value, 0);
    if (str_eq(found, L(")")) || str_eq(found, L("]"))) {       // "f(x) > 0", "a[i] < b": the whole of it is the value
        long depth = 0;
        while (start >= 0) {
            const c32 c = before.p[start];
            depth += (c == ')' || c == ']' ? 1 : 0) - (c == '(' || c == '[' ? 1 : 0);
            if (depth == 0) break;
            start--;
        }
        while (start > 0) {
            const c32 c = before.p[start - 1];
            if (!(uni_is_alnum(c) || c == '_' || c == '.')) break;
            start--;
        }
    }
    const Str head = py_rstrip(py_slice(before, 0, start > 0 ? start : 0));
    const Match word = re_search(RX("[A-Za-z']+$"), head, 0);
    if (word.ok && !word_in(py_lower(m_group(&word, 0)), clause_openers)) return G(0);
    return CAT(str_char(K_IS), G(0));
}

static Str mark_comparisons(Str text) {
    Str plain = without_angles(text);
    return re_sub_with(RX("(?P<gap>[ \\t]?)(?P<sign>>=|<=|!=|[<>≥≤≠])(?P=gap)"), mark_comparison, &plain, text);
}

// Mark the letters that stand for something, to be named: "a=10", "b>a", "(k)".
static Str named_letters(Str text) {
    bool any = false;
    for (const c32 *sign = U"=<>+*/^()≤≥≠≈×÷±"; *sign; sign++) any = any || py_has(text, *sign);
    if (!any) return text;
    const Str plain = without_angles(text);
    static const char *const patterns[] = {
        "(?<![\\w'’.-])(?P<letter>[Aakur])(?=" DZ_IS "?\\s?[<>!=]?=)",                                         // a=10, a = 10, a >= b
        "[<>!=]?=\\s?(?P<letter>[Aakur])" DZ_NO_PHRASE,                                                        // x=a, c = a + b
        "(?<![\\w'’.-])(?P<letter>[Aakur])(?=" DZ_IS "?" DZ_SIGN "(?:[\\w($]|\\.\\d))",                        // a>b, a+b, a/b, a^2
        "(?<=[\\w)" DZ_IS "]" DZ_SIGN ")(?<![Ww]/)(?P<letter>[Aakur])(?![\\w'’-])",                            // b>a, 1/a; not "w/a friend"
        "(?<![\\w'’.-])(?P<letter>[Aakur])(?=" DZ_IS "?" DZ_SPACED_SIGN "(?:[A-Za-z]|\\d[\\d.,]*)(?![\\w'’]))",   // a > b
        "(?<![\\w'’.])(?:[A-Za-z]|\\d[\\d.,]*)" DZ_IS "?" DZ_SPACED_SIGN "(?P<letter>[Aakur])" DZ_NO_PHRASE,   // b > a
        "(?<=\\()(?P<letter>[Aakur])(?=\\)|, )",                                                               // (a), f(a, b)
        "(?<=, )(?P<letter>[Aakur])(?=\\))",                                                                   // f(b, a)
        "(?:(?<=\\s)|^)(?P<letter>[akur])(?=\\)\\s)",                                                          // a) the first point
    };
    enum { PLACES = sizeof patterns / sizeof *patterns };
    static dz_re *letter_places[PLACES];
    if (!letter_places[PLACES - 1]) {
        for (int k = 0; k < PLACES; k++) {
            if (!letter_places[k]) letter_places[k] = re_compile(patterns[k], 0);
        }
    }
    bool *places = dz_talloc((size_t)text.n + 1);
    bool some = false;
    for (int k = 0; k < PLACES; k++) {
        const MatchVec found = re_finditer(letter_places[k], plain);
        for (long f = 0; f < found.n; f++) {
            const long at = m_start(&found.p[f], m_name(&found.p[f], "letter"));
            if (at >= 0 && at < text.n) places[at] = true;
            some = true;
        }
    }
    if (!some) return text;
    StrBuf out = {0};
    for (long index = 0; index < text.n; index++) {
        if (places[index]) sb_add(&out, spelled(py_upper(str_sub(text, index, 1))));
        else sb_put(&out, text.p[index]);
    }
    return sb_str(&out);
}

// `words` for a comparison sign, after "is" where the mark for it stands before the sign.
static Str compared(const Match *m, Str words) {
    const Str whole = G(0);
    const Str head = py_rstrip_chars(str_sub(m->text, 0, m_start(m, 0)), L(" "));
    const bool marked = (!EMPTY(whole) && whole.p[0] == K_IS) || (!EMPTY(head) && head.p[head.n - 1] == K_IS);
    return CAT(L(" "), marked ? L("is ") : L(""), words, L(" "));
}

// Spellings a word stretched for emphasis may stand for. A letter typed three
// times or more is cut to one or to two: at the end of a word one is the usual
// spelling ("sooo", "heyyy") unless the letter is one that doubles there
// ("alll", "offf"); inside a word two ("goood", "cooool"). "mmm" is tried with
// two first: it is the hum "mm", not the letter M.
typedef struct {
    Str word;
    bool double_inside, double_final;
} Cut;

CB(cut_run) {
    const Cut *cut = user;
    const bool final = m_end(m, 0) == cut->word.n;
    return py_repeat(G(1), (final ? cut->double_final : cut->double_inside) ? 2 : 1);
}

static Str cut(Str word, bool double_inside, bool double_final) {
    Cut how = {word, double_inside, double_final};
    return re_sub_with(RX("(.)\\1{2,}"), cut_run, &how, word);
}

static StrVec unstretched(Str word) {
    StrVec out = {0};
    if (!re_search(RX("(.)\\1\\1"), word, 0).ok) return out;
    bool only_m = !EMPTY(word);
    for (long k = 0; k < word.n; k++) only_m = only_m && word.p[k] == 'm';
    const bool liked = re_search(RX("([lfsz])\\1\\1+$"), word, 0).ok || only_m || str_eq(re_sub(RX("(.)\\1{2,}$"), L("\\1"), word), L("to"));
    const Str candidates[4] = {cut(word, true, liked), cut(word, true, !liked), cut(word, false, liked), cut(word, false, !liked)};
    for (int k = 0; k < 4; k++) {
        bool seen = false;
        for (long s = 0; s < out.n; s++) seen = seen || str_eq(out.p[s], candidates[k]);
        if (!seen) VPUSH(out, candidates[k]);
    }
    return out;
}

// True when the word at `place` is a clause by itself and can be a reply: "k",
// "k, thanks", "see you there, k?". Between two commas, or with a single letter
// next to it across a comma, it is one of a list: "i, j, k".
static bool reply(const TokenVec *out, long place) {
    const long size = out->n;
    Str marks[2];
    int n_marks = 0;
    for (int side = 0; side < 2; side++) {
        const long step = side == 0 ? -1 : 1;
        long index = place + step;
        while (index >= 0 && index < size && is_mark_of(&out->p[index], U"\"'()")) index += step;    // quotation marks and brackets part nothing
        if (!(index >= 0 && index < size)) {
            marks[n_marks++] = L("");                           // the text starts or ends here
        } else if (!out->p[index].punct) {
            return false;                                       // a word in the same clause: "the value of k"
        } else {
            const Token *mark = &out->p[index];
            marks[n_marks++] = mark->mark;
            const long beyond = index + step;
            if (str_eq(mark->mark, L(",")) && beyond >= 0 && beyond < size && !out->p[beyond].punct && out->p[beyond].text.n == 1 &&
                !str_eq(out->p[beyond].text, L("i"))) {
                return false;
            }
        }
    }
    return !(n_marks == 2 && str_eq(marks[0], L(",")) && str_eq(marks[1], L(",")));
}

// ---- rewrite ------------------------------------------------------------------

CB(cb_vulgar) { return normalizer_vulgar(user, m); }
CB(cb_square) { return normalizer_square(user, m); }
CB(cb_day_range) { return normalizer_day_range(user, m); }
CB(cb_inline_phones) { return normalizer_inline_phones(user, m); }
CB(cb_address) { return normalizer_address(user, m); }
CB(cb_glued) { return normalizer_glued(user, m); }

CB(accented) { return CAT(L("{"), accent_decides(py_lower(G(1))), !EMPTY(G(2)) ? L(" Z") : L(""), L("}")); }

typedef struct {
    dz_normalizer *n;
    Str whole;
} Whole;

CB(cb_dotted) { return normalizer_dotted(((Whole *)user)->n, m, ((Whole *)user)->whole); }
CB(cb_abbreviation) { return normalizer_abbreviation(((Whole *)user)->n, m, ((Whole *)user)->whole); }
CB(cb_number) { return normalizer_number(((Whole *)user)->n, m, ((Whole *)user)->whole); }

// "b>a", "x<5", "p<.05": the words for "<" and ">" written with no spaces. It is
// read as a comparison when a figure stands on one side, or a single letter or
// a bracket on both. "File>Open" and "M>Train" are not comparisons.
typedef struct {
    Str text, plain;
} Joined;

CB(joined_comparison) {
    const Joined *j = user;
    const Str before = py_rstrip_chars(str_sub(j->text, 0, m_start(m, 0)), str_char(K_IS));
    const Str after = str_from(j->text, m_end(m, 0));
    const Str sign = G(0);
    if (py_at(j->plain, m_start(m, 0)) != sign.p[0]) return sign;               // the bracket of a tag
    if (!(re_search(RX("(?<![\\w.,])\\d[\\d.,]*%?$"), before, 0).ok || re_match(RX("(?:\\d[\\d.,]*%?(?!\\w)|\\.\\d| minus \\d)"), after, 0).ok ||
          (re_search(RX("(?:(?<![\\w'’.])[A-Za-z]|[)" DZ_END "])$"), before, 0).ok &&
           re_match(RX("(?:[A-Za-z](?![\\w'’])|[(" DZ_SPELL "])"), after, 0).ok))) {
        return sign;
    }
    return compared(m, str_eq(sign, L("<")) ? L("less than") : L("greater than"));
}

static Str joined_comparisons(Str text) {
    Joined j = {text, without_angles(text)};
    return re_sub_with(RX("(?<=[\\w)" DZ_END DZ_IS "])[<>](?=[\\w(" DZ_SPELL "]|\\.\\d| minus \\d)"), joined_comparison, &j, text);
}

CB(size_range) { return CAT(L(" "), spelled(G(1)), L(" to "), spelled(G(2)), L(" ")); }

CB(spaced_comparison) {
    const Str sign = G(1);
    return compared(m, str_eq(sign, L(">=")) ? L("greater than or equal to") : str_eq(sign, L("<=")) ? L("less than or equal to") : L("not equal to"));
}

CB(figure_comparison) { return compared(m, py_has(G(0), '<') ? L("less than") : L("greater than")); }

CB(sign_words) {
    static const struct {
        c32 sign;
        Str words;
    } words[] = {
        {'&', SL("and")}, {'@', SL("at")}, {'+', SL("plus")}, {'=', SL("equals")}, {'%', SL("percent")},
        {0xD7, SL("times")}, {0xF7, SL("divided by")}, {0xB1, SL("plus or minus")}, {0xA9, SL("copyright")}, {0xA7, SL("section")},
        {0xB0, SL("degrees")}, {0x2265, SL("greater than or equal to")}, {0x2264, SL("less than or equal to")},
        {0x2260, SL("not equal to")}, {0x2248, SL("approximately")}, {0x221E, SL("infinity")}, {0x221A, SL("square root of")},
        {0x3C0, SL("pi")},
    };
    const c32 sign = G(0).p[0];
    for (size_t k = 0; k < sizeof words / sizeof *words; k++) {
        if (words[k].sign == sign) {
            if (sign == 0x2265 || sign == 0x2264 || sign == 0x2260) return compared(m, words[k].words);
            return CAT(L(" "), words[k].words, L(" "));
        }
    }
    dz_throw(DZ_KEY_ERROR, "%s", dz_encode(G(0)));
}

// The passes that follow: signs, abbreviations, and the numbers that are left.
static Str signs(dz_normalizer *n, Str text) {
    const dz_mark mark = dz_tmp_mark();         // each pass frees what it used, but for the text
    text = named_letters(text);
    text = dz_tmp_keep(mark, text);
    if (py_has(text, '<') || py_has(text, '>')) text = joined_comparisons(text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\w-])(" DZ_SIZES ")-(" DZ_SIZES ")(?![\\w-])"), size_range, NULL, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub(RX("#(?=\\d)"), L(" number "), text);
    text = dz_tmp_keep(mark, text);
    text = re_sub(RX("#(?=[A-Z]{1,4}-?\\d)"), L(" number "), text);             // Order #A7
    text = dz_tmp_keep(mark, text);
    text = re_sub(RX("#(?=[A-Za-z])"), L(" hashtag "), text);
    text = dz_tmp_keep(mark, text);
    text = re_sub(RX("~(?=\\s?\\d)"), L(" about "), text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<=[\\w\\s" DZ_END DZ_IS "])(>=|<=|!=)(?=[\\w\\s" DZ_SPELL "])"), spaced_comparison, NULL, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub(RX("(?<=\\d) Ti\\b"), CAT(L(" "), spelled(L("TI"))), text);   // RTX 4070 Ti
    text = dz_tmp_keep(mark, text);
    text = re_sub(RX("\\b([Rr])ef\\.\\s?[Nn]o\\.(?=\\s)"), L("\\1eference number"), text);
    text = dz_tmp_keep(mark, text);
    if (py_has(text, '.')) {
        Whole whole = {n, text};
        text = re_sub_with(RX("\\b((?:[A-Za-z]\\.){2,})"), cb_dotted, &whole, text);
        text = dz_tmp_keep(mark, text);
    }
    {
        Whole whole = {n, text};
        text = re_sub_with(RX("\\b([A-Za-z]{1,6})\\b(\\.?)(?![A-Za-z'’])"), cb_abbreviation, &whole, text);
        text = dz_tmp_keep(mark, text);
    }
    if (re_search(RX("\\d"), text, 0).ok) {
        text = re_sub_with(RX("(?<![\\w'.])(?=[A-Za-z0-9]*[A-Za-z])(?=[A-Za-z0-9]*\\d)[A-Za-z0-9]+(?![\\w']|\\.\\d)"), cb_glued, n, text);
        text = dz_tmp_keep(mark, text);
        Whole whole = {n, text};
        text = re_sub_with(RX("(?<![\\w.])\\d{1,3}(?:,\\d{3})+(?:\\.\\d+)?|\\d+(?:\\.\\d+)?|(?<![\\w.])\\.\\d+"), cb_number, &whole, text);
        text = dz_tmp_keep(mark, text);
    }
    text = re_sub(RX("(?<=[A-Za-z])/(?=[A-Za-z])"), L(" "), text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<=\\d)" DZ_IS "?\\s?[<>]\\s?(?=\\d)|(?<=\\s)[<>](?=\\s)"), figure_comparison, NULL, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("[\\&@\\+=%×÷±©§°≥≤≠≈∞√π]"), sign_words, NULL, text);
    text = dz_tmp_keep(mark, text);
    return py_replace(text, str_char(K_IS), L(""), -1);
}

Str normalizer_rewrite(dz_normalizer *n, Str input) {
    const dz_mark mark = dz_tmp_mark();         // each pass frees what it used, but for the text
    // before "1½" becomes "11/2" and "m²" becomes "m2"
    Str text = re_sub_with(RX("(?<![\\d.,/])(?:(\\d+)\\s?)?([½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅐⅛⅜⅝⅞⅑⅒])"), cb_vulgar, n, input);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\w.])(\\d[\\d,]*(?:\\.\\d+)?)\\s?(km|cm|mm|m|ft|mi|yd|in)([²³])"), cb_square, n, text);
    text = dz_tmp_keep(mark, text);
    text = py_replace(py_replace(text, L("\u00B2"), L(" squared "), -1), L("\u00B3"), L(" cubed "), -1);
    text = dz_tmp_keep(mark, text);
    text = py_replace(py_replace(uni_nfkc(text), L("\u2044"), L("/"), -1), L("\u2212"), L(" minus "), -1);
    text = dz_tmp_keep(mark, text);
    if (!py_is_ascii(text)) {
        text = re_sub_with(RXI("\\b(résumé|resumé|exposé|rosé|pâté|maté|saké|lamé)(s?)\\b"), accented, NULL, text);
        text = dz_tmp_keep(mark, text);
        StrBuf plain = {0};
        for (long k = 0; k < text.n; k++) plain_letter(&plain, text.p[k]);
        text = sb_str(&plain);
        text = dz_tmp_keep(mark, text);
    }
    text = re_sub(RX("(?<=\\d)–(?=\\d)"), L("-"), text);                        // 10–15 is a range, not a pause
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("\\b(" DZ_DAYS "|" DZ_MONTHS ")\\b(\\.?)\\s?[-–]\\s?(" DZ_DAYS "|" DZ_MONTHS ")\\b(\\.?)"), cb_day_range, n, text);
    text = dz_tmp_keep(mark, text);
    // quotation marks, dashes and brackets, each kind written one way
    static const c32 same[][2] = {
        {0x2018, '\''}, {0x2019, '\''}, {0x201A, '\''}, {0x201B, '\''}, {'`', '\''}, {0xB4, '\''},
        {0x201C, '"'},  {0x201D, '"'},  {0x201E, '"'},  {0x201F, '"'},  {0xAB, '"'},  {0xBB, '"'},
        {0x2013, 0x2014}, {0x2015, 0x2014}, {'[', '('}, {']', ')'},
    };
    {
        c32 *copy = dz_talloc((size_t)(text.n + 1) * sizeof(c32));
        for (long k = 0; k < text.n; k++) {
            c32 c = text.p[k];
            for (size_t s = 0; s < sizeof same / sizeof *same; s++) {
                if (c == same[s][0]) {
                    c = same[s][1];
                    break;
                }
            }
            copy[k] = c;
        }
        text = (Str){copy, text.n};
        text = dz_tmp_keep(mark, text);
    }
    dz_arena_free(&n->inline_arena);
    n->inline_p = NULL;
    n->inline_n = n->inline_cap = 0;
    text = re_sub_with(RX("([A-Za-z']+)?\\{([^{}]*)\\}"), cb_inline_phones, n, text);
    text = dz_tmp_keep(mark, text);
    {
        c32 *copy = dz_talloc((size_t)(text.n + 1) * sizeof(c32));
        for (long k = 0; k < text.n; k++) copy[k] = text.p[k] == '{' ? '(' : text.p[k] == '}' ? ')' : text.p[k];
        text = (Str){copy, text.n};
        text = dz_tmp_keep(mark, text);
    }
    text = re_sub_with(RX("(?P<url>(?:https?://|www\\.)[^\\s<>\\\"']+)"
                          "|(?P<mail>[\\w.+-]+@[\\w-]+(?:\\.[\\w-]+)+)"
                          "|(?P<file>(?<![\\w@./-])(?P<folder>/?(?:[\\w~-]+/)+)?(?P<stem>[\\w-]+(?:\\.[\\w-]+)*)\\.(?P<ending>[A-Za-z][A-Za-z0-9]{0,9})"
                          "(?![\\w-])(?P<path>/[^\\s<>\\\"']*)?)"),
                       cb_address, n, text);
    text = dz_tmp_keep(mark, text);
    text = py_replace(text, L("\u2192"), L(" to "), -1);
    text = dz_tmp_keep(mark, text);
    // emoji and emoticons are dropped: never read, never a pause
    text = re_sub(RX("[\\U0001F000-\\U0001FAFF\\U00002600-\\U000027BF\\U0001F1E6-\\U0001F1FF\\U00002190-\\U000021FF\\U00002B00-\\U00002BFF"
                     "\\U0000FE0F\\U0000200D\\U000020E3]+"),
                  L(" "), text);
    text = dz_tmp_keep(mark, text);
    text = re_sub(RX("(?<![A-Za-z0-9])(?:[:;=]['^-]?[DPpOo3|/\\\\*\\]\\[}{><]+|[)(\\]\\[][-^']?[:;=]|<3+|</3|\\^_?\\^|-_-|[oO]_[oO]|>_<|T_T|\\\\o/|:'[()])(?![A-Za-z0-9])"
                     "|[:;]['^-]?[)(]+"
                     "|(?<![A-Za-z0-9)])=['^-]?[)(]+|=['^-]?[)(]+(?![A-Za-z0-9(.$-])"       // "=(" is a face, but not in "y=(a+b)"
                     "|(?<=[A-Za-z]{2})<3+(?![.,]?\\d)"),                                   // a heart joined to a word: "you<3"
                  L(" "), text);
    text = dz_tmp_keep(mark, text);
    text = re_sub(RX("\\.{3,}"), L("\u2026"), text);
    text = dz_tmp_keep(mark, text);
    text = re_sub(RX("(?<=\\d)\\s-\\s(?=\\d[\\d.,]*\\s?=)"), L(" minus "), text);
    text = dz_tmp_keep(mark, text);
    text = re_sub(RX("(?<![\\d.,/-])(\\d[\\d.,]*)-(?=\\d[\\d.,]*=)"), L("\\1 minus "), text);       // 10-3=7, not the date 2024-11-15=
    text = dz_tmp_keep(mark, text);
    text = re_sub(RX("-{2,}|\\s-\\s"), L("\u2014"), text);
    text = dz_tmp_keep(mark, text);
    text = re_sub(RXI("\\bw/o\\b"), L(" without "), text);
    text = dz_tmp_keep(mark, text);
    text = re_sub(RXI("\\bw/(?=\\s|$)"), L(" with "), text);
    text = dz_tmp_keep(mark, text);
    text = re_sub(RXI("\\bn/a\\b"), L(" not applicable "), text);
    text = dz_tmp_keep(mark, text);
    text = py_replace(text, L("'n'"), L(" 'n "), -1);
    text = dz_tmp_keep(mark, text);
    if (re_search(RX("[<>≥≤≠]|!="), text, 0).ok) text = mark_comparisons(text);
    text = dz_tmp_keep(mark, text);
    if (re_search(RX("\\d"), text, 0).ok) text = normalizer_figures(n, text);  // most text has no digit and skips these passes
    text = dz_tmp_keep(mark, text);
    return signs(n, text);
}

// ---- words ---------------------------------------------------------------------

static Token word_token(Str text, Str raw, bool spell, bool attach) {
    return (Token){false, L(""), text, attach, raw, spell, NOPHONES};
}

static Token punctuation(Str mark) { return (Token){true, mark, L(""), false, L(""), false, NOPHONES}; }

// Tokens for one row of the chat table: words, letters to name, or nothing.
static TokenVec chat_words(Str chat, Str raw) {
    TokenVec out = {0};
    if (str_eq(chat, L("-"))) return out;
    const StrVec parts = py_split(chat);
    for (long k = 0; k < parts.n; k++) {
        const Str part = parts.p[k];
        if (py_startswith(part, L("*"))) VPUSH(out, word_token(py_lower(str_from(part, 1)), raw, true, false));
        else VPUSH(out, word_token(py_lower(part), part, false, false));
    }
    return out;
}

static Phones one_phone(c32 letter) {
    Phones out = {0};
    char utf8[5] = {0};
    const size_t size = dz_utf8(utf8, letter);
    ph_put(&out, dz_symbol_id(utf8, size), 0);
    return out;
}


static TokenVec one_token(Token token) {
    TokenVec out = {dz_talloc(sizeof(Token)), 1, 1};
    out.p[0] = token;
    return out;
}

// Tokens for one run of letters and apostrophes as written. `previous` is the
// word before it, `following` whether a word follows directly, `fresh` whether
// a new sentence starts here.
static TokenVec word_tokens(dz_normalizer *n, Str raw, bool all_caps, Str previous, bool following, bool fresh) {
    // Capitals read letter by letter although they also spell a word.
    static const c32 initialisms[] = U"US IT AI ID UN EU UK LA AD BC AM PM OS PE PA MA LED SAT RIP ER";
    static const c32 cardinal_after[] = U"war chapter part book volume act scene section phase type class level stage title article appendix world";
    static const c32 labelled[] = U"plan vitamin grade type option class section part team group exhibit appendix point model series hepatitis level";
    static const struct {
        Str numeral;
        long long value;
    } roman[] = {
        {SL("II"), 2}, {SL("III"), 3}, {SL("IV"), 4}, {SL("VI"), 6}, {SL("VII"), 7}, {SL("VIII"), 8}, {SL("IX"), 9}, {SL("XI"), 11}, {SL("XII"), 12},
        {SL("XIII"), 13}, {SL("XIV"), 14}, {SL("XV"), 15}, {SL("XVI"), 16}, {SL("XVIII"), 18}, {SL("XX"), 20},
    };
    const Str lower = py_lower(raw);
    const dz_val *chat = smap_find(&n->chat, lower);
    if (chat && (raw.n > 1 || py_islower(raw)) && !smap_find(&n->replies, lower)) return chat_words(*(Str *)chat->p, raw);
    long long numeral = 0;
    for (size_t k = 0; k < sizeof roman / sizeof *roman; k++) {
        if (str_eq(raw, roman[k].numeral)) numeral = roman[k].value;
    }
    if (numeral != 0 && !EMPTY(previous) && uni_is_upper(previous.p[0])) {
        const Str words = word_in(py_lower(previous), cardinal_after) ? cardinal(numeral) : CAT(L("the "), ordinal(numeral));
        const StrVec parts = py_split(words);
        TokenVec out = {0};
        for (long k = 0; k < parts.n; k++) VPUSH(out, word_token(parts.p[k], raw, false, false));
        return out;
    }
    const Str letters = py_replace(raw, L("'"), L(""), -1);
    const bool possessive = py_endswith(lower, L("'s"));
    const Str stem = possessive ? py_slice(raw, 0, -2) : raw;
    if (stem.n == 1 && py_isalpha(stem)) {
        // "A" is the article unless it labels something: "Plan A.", "vitamin A"
        const bool label = str_eq(stem, L("A")) && !EMPTY(previous) && (!following || (!fresh && word_in(py_lower(previous), labelled)));
        if (ONE_OF(stem, U"a", U"A", U"I", U"i") && !possessive && !label) return one_token(word_token(py_lower(stem), raw, false, false));
        return one_token(word_token(lower, raw, true, false));
    }
    bool one_letter = !EMPTY(lower);
    for (long k = 0; k < lower.n; k++) one_letter = one_letter && lower.p[k] == lower.p[0];
    if (stem.n > 2 && ONE_OF(str_sub(stem, 0, 1), U"S", U"s", U"Z", U"z") && one_letter && (all_caps || !py_isupper(stem))) {
        Token token = word_token(lower, raw, false, false);                     // "Sss", "Zzzz": a hiss, a snore
        token.phones = one_phone(lower.p[0]);
        return one_token(token);
    }
    if (py_isupper(stem) && py_isalpha(stem) && stem.n >= 2 && stem.n <= 5 && (!all_caps || !IS_WORD(n, py_lower(stem)))) {
        if (word_in(stem, initialisms) || !IS_WORD(n, py_lower(stem))) return one_token(word_token(lower, raw, true, false));
    }
    if (!py_isalpha(letters)) return (TokenVec){0};
    // iOS, macOS, eSIM: small letters, then capitals that are named. The dictionary's "ios" is another word.
    const bool capitals = re_fullmatch(RX("[a-z]+(?:[A-Z][a-z]+)*[A-Z]{2,}(?:'s)?"), raw).ok;
    if (capitals || !IS_WORD(n, lower)) {
        if (!capitals) {
            const StrVec candidates = unstretched(lower);                       // "soooo" -> "so", "goooood" -> "good"
            for (long k = 0; k < candidates.n; k++) {
                if (IS_WORD(n, candidates.p[k])) return one_token(word_token(candidates.p[k], raw, false, false));
            }
        }
        const StrVec parts = re_findall(RX("[A-Z]?[a-z']+|[A-Z]+(?![a-z])"), raw);
        if (parts.n > 1 && str_eq(py_join(L(""), parts), raw)) {                // iPhone, YouTube, JavaScript
            TokenVec out = {0};
            for (long k = 0; k < parts.n; k++) {
                const Str part = parts.p[k];
                const bool named = capitals && py_isupper(part) ? word_in(part, initialisms) : false;
                const bool spell = part.n == 1 || named || (py_isupper(part) && !IS_WORD(n, py_lower(part)));
                if (capitals && out.n != 0 && out.p[out.n - 1].spell && (spell || str_eq(part, L("'s")))) {
                    Token *back = &out.p[out.n - 1];
                    back->text = CAT(back->text, py_lower(part));               // i + OS
                    back->raw = CAT(back->raw, part);
                } else {
                    VPUSH(out, word_token(py_lower(part), part, spell, out.n != 0));
                }
            }
            return out;
        }
    }
    return one_token(word_token(lower, raw, false, false));
}

typedef struct {
    long *p;
    long n, cap;
} Places;

TokenVec normalizer_tokens(dz_normalizer *n, Str input) {
    static const c32 leading_apostrophe[] = U"'em 'tis 'twas 'til 'cause 'bout 'round 'n";
    // Sounds written without a vowel. "Ss" among them, or alone, is a hiss ("Sh! Ss! Tsk!").
    static const c32 sounds[] = U"sh shh ss zz hm hmm mm tsk psst pfft hmph psh pssh";
    const Str text = normalizer_rewrite(n, input);
    const StrVec runs = re_findall(RX("[A-Za-z]{2,}"), text);
    long upper_runs = 0;
    for (long k = 0; k < runs.n; k++) upper_runs += py_isupper(runs.p[k]) ? 1 : 0;
    const bool all_caps = runs.n >= 3 && (double)upper_runs >= 0.6 * (double)runs.n;
    TokenVec out = {0};
    const dz_re *pattern = RX(DZ_SPELL "([A-Za-z ]+)" DZ_END "|" DZ_INLINE "(.)" DZ_INLINE "|('?[A-Za-z]+(?:'[A-Za-z]+)*)|(\\d+)|(-)|(\\S)");
    bool attach = false;
    Str previous = L("");
    bool fresh = true;                          // a sentence starts here: "a plan. A dog" is the article
    Places short_places = {0};                  // where "Ss" or "Zz" stands apart: perhaps a hiss, a snore
    Places replies = {0};                       // where a chat spelling stands that is read only as a reply
    const long size = text.n;
    const MatchVec found = re_finditer(pattern, text);
    for (long f = 0; f < found.n; f++) {
        const Match *m = &found.p[f];
        const long start = m_start(m, 0), end = m_end(m, 0);
        const c32 before = start != 0 ? text.p[start - 1] : ' ';
        if (!EMPTY(G(5))) {                     // a hyphen
            attach = out.n != 0 && !out.p[out.n - 1].punct && !uni_is_space(before) && end < size && uni_is_alnum(text.p[end]);
            continue;
        }
        TokenVec fresh_tokens = {0};
        if (m_has(m, 1)) {
            const Str letters = G(1);
            VPUSH(fresh_tokens, word_token(py_lower(py_replace(letters, L(" "), L(""), -1)), letters, true, false));
        } else if (m_has(m, 2)) {
            long index = (long)G(2).p[0] - (long)K_INLINE_BASE;
            if (index < 0) index += n->inline_n;
            if (index < 0 || index >= n->inline_n) dz_throw(DZ_INDEX_ERROR, "list index out of range");
            const Inline *given = &n->inline_p[index];
            Token token = word_token(py_lower(given->written), given->written, false, false);
            token.phones = given->phones;
            VPUSH(fresh_tokens, token);
        } else if (m_has(m, 3)) {
            Str word = G(3);
            if (py_startswith(word, L("'")) && !word_in(py_lower(word), leading_apostrophe)) {
                VPUSH(out, punctuation(L("'")));
                word = str_from(word, 1);
            } else if (py_startswith(word, L("'")) && !IS_WORD(n, py_lower(word))) {
                word = str_from(word, 1);
            }
            const Str rest = str_from(text, end);
            fresh_tokens = word_tokens(n, word, all_caps, previous, re_match(RX("\\s*[A-Za-z]"), rest, 0).ok, fresh);
            previous = word;
            const bool apart = uni_is_space(before) || before == '"' || before == '\'';
            if (ONE_OF(word, U"Ss", U"ss", U"Zz", U"zz") && fresh_tokens.n == 1 && (apart || before == '(') &&
                re_match(RX("[.!?…,;:—\\\"')]*(?:\\s|$)"), rest, 0).ok) {
                VPUSH(short_places, out.n);
            }
            // a reply stands free: not "(k)", "/k/", "[:k]", and not before a colon or a mid-text "!" ("k: king", "k! = mk")
            if (smap_find(&n->replies, py_lower(word)) && (word.n > 1 || py_islower(word)) && fresh_tokens.n == 1 && apart &&
                re_match(RX("(?:[.?…,;—]*[\\\"']?(?:\\s|$)|!+[\\\"']?\\s*$)"), rest, 0).ok) {
                VPUSH(replies, out.n);
            }
        } else if (m_has(m, 4)) {
            const Str number_text = G(4);
            const StrVec parts = py_split(number_words(number_text));
            for (long k = 0; k < parts.n; k++) VPUSH(fresh_tokens, word_token(parts.p[k], number_text, false, false));
        } else if (m_has(m, 6)) {
            const Str other = G(6);
            const char *utf8 = dz_encode(other);
            if (is_punctuation(dz_symbol_id(utf8, strlen(utf8)))) {
                if (!(str_eq(other, L("'")) && uni_is_alnum(before) && end < size && uni_is_alnum(text.p[end]))) VPUSH(out, punctuation(other));
                if (ONE_OF(other, U".", U"!", U"?", U";", U"\u2026")) fresh = true;
                attach = false;
                continue;
            }
        }
        if (fresh_tokens.n != 0 && attach) fresh_tokens.p[0].attach = true;
        const bool none = fresh_tokens.n == 0;
        for (long k = 0; k < fresh_tokens.n; k++) VPUSH(out, fresh_tokens.p[k]);
        attach = false;
        fresh = fresh && none;
    }
    // "Ss!" and "Sh, ss, tsk" are a hiss. Beside an ordinary word the two letters
    // stay letters, as in "the ss", "mm:ss" and a variable named ss. Quotation
    // marks and brackets do not part them from that word: "written as 'ss'".
    for (long s = 0; s < short_places.n; s++) {
        const long place = short_places.p[s];
        long first = place, last = place + 1;
        while (first != 0 && (!out.p[first - 1].punct || is_mark_of(&out.p[first - 1], U"\"'()"))) first--;
        while (last < out.n && (!out.p[last].punct || is_mark_of(&out.p[last], U"\"'()"))) last++;
        bool all_sounds = true;
        for (long k = first; k < last; k++) {
            const Token *token = &out.p[k];
            if (token->punct) continue;
            bool one_letter = !EMPTY(token->text);
            for (long c = 0; c < token->text.n; c++) one_letter = one_letter && token->text.p[c] == token->text.p[0];
            all_sounds = all_sounds && (word_in(token->text, sounds) || (ph_has(token->phones) && one_letter));
        }
        if (all_sounds) out.p[place].phones = one_phone(out.p[place].text.p[0]);
    }
    // "k" is "okay" as a reply by itself; beside a word or a figure it is the letter.
    for (long k = replies.n; k-- > 0;) {
        const long place = replies.p[k];
        if (!reply(&out, place)) continue;
        const Str raw = out.p[place].raw;
        const dz_val *chat = smap_find(&n->chat, py_lower(raw));
        if (!chat) dz_throw(DZ_OTHER_ERROR, "_Map_base::at");
        const TokenVec said = chat_words(*(Str *)chat->p, raw);
        TokenVec next = {0};
        for (long t = 0; t < place; t++) VPUSH(next, out.p[t]);
        for (long t = 0; t < said.n; t++) VPUSH(next, said.p[t]);
        for (long t = place + 1; t < out.n; t++) VPUSH(next, out.p[t]);
        out = next;
    }
    return out;
}
