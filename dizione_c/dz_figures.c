// The parts of a text that are not words: money, times, dates, telephone numbers, versions,
// codes, units, fractions, web addresses and file names, abbreviations
// (normalize_figures.cpp of the C++ port; the patterns are the same, character for character).
#include "dz_internal.h"

#define DZ_CURRENCY_CODES "USD|EUR|GBP|JPY|INR|CHF|CAD|AUD|CNY"
#define DZ_ZONES "ET|CT|MT|PT|EST|EDT|CST|CDT|MST|MDT|PST|PDT|GMT|UTC|BST|CET|CEST|IST|AEST|AEDT|JST"
#define DZ_LENGTHS "mm|cm|km|m|ft|in|inch|inches|feet|foot|metres?|meters?|yards?|yd|px|pixels?"
// Before a number these mean a version: its parts are read as whole numbers ("three point twelve").
#define DZ_VERSIONED \
    "version|ver|release|firmware|patch|kernel|build|python|node|nodejs|ios|ipados|macos|watchos|tvos|android|" \
    "chrome|firefox|safari|java|php|ruby|rust|swift|kotlin|golang|django|rails|react|angular|vue|docker|" \
    "kubernetes|ubuntu|debian|fedora|windows|linux|postgres|postgresql|mysql|redis|numpy|pytorch|tensorflow|cuda|" \
    "xcode|gcc|clang|unity|minecraft|typescript|bluetooth|usb|hdmi|opengl|vulkan|directx|" \
    "upgrade[ds]?|update[ds]?|downgrade[ds]?"
#define DZ_HALF_DAY "(?:\\s?([AaPp])\\.[Mm]\\.?|\\s?([AaPp])[Mm]\\b)"
#define DZ_AMOUNT "(?P<whole>\\d{1,3}(?:,\\d{3})+|\\d+)(?:\\.(?P<fraction>\\d+))?"
// A currency written after the amount: "20 €", "20€", "12.50 EUR".
#define DZ_SIGN_AFTER "[$£€¥₹](?![\\w$£€¥₹])|(?:" DZ_CURRENCY_CODES ")(?![A-Za-z])"
#define DZ_CLOCK "\\d{1,2}:[0-5]\\d(?:\\s?[AaPp]\\.?[Mm]\\.?)?|\\b\\d{1,2}\\s?[AaPp]\\.?[Mm]\\.?"

#define CB(name) static Str name(const Match *m, __attribute__((unused)) void *user)
#define N ((dz_normalizer *)user)
#define G(i) m_group(m, i)
#define IS_WORD(n, word) dz_is_word((n)->owner, word)
#define EMPTY(s) ((s).n <= 0)

static const Str months[] = {
    SL("January"), SL("February"), SL("March"), SL("April"), SL("May"), SL("June"), SL("July"), SL("August"), SL("September"), SL("October"),
    SL("November"), SL("December"),
};

// The number of the month whose name starts with these three letters, 0 for none.
static long long month_number(Str three) {
    for (long long index = 0; index < 12; index++) {
        if (str_eq(py_slice(py_lower(months[index]), 0, 3), three)) return index + 1;
    }
    return 0;
}

static long long month_of(Str name) {
    const Str key = py_slice(py_lower(name), 0, 3);
    const long long number = month_number(key);
    if (number == 0) dz_throw(DZ_KEY_ERROR, "%s", dz_encode(key));
    return number;
}

static bool full_month(Str name) {
    for (int k = 0; k < 12; k++) {
        if (str_eq(name, months[k])) return true;
    }
    return false;
}

static bool any_in(StrVec words, const c32 *set) {
    for (long k = 0; k < words.n; k++) {
        if (word_in(words.p[k], set)) return true;
    }
    return false;
}

static Str spaced(Str words) { return CAT(L(" "), words, L(" ")); }

typedef struct {
    Str symbol, one, many, cent, cents;
} Currency;

static const Currency *currency(Str symbol) {
    static const Currency table[] = {
        {SL("$"), SL("dollar"), SL("dollars"), SL("cent"), SL("cents")},
        {SL("£"), SL("pound"), SL("pounds"), SL("penny"), SL("pence")},
        {SL("€"), SL("euro"), SL("euros"), SL("cent"), SL("cents")},
        {SL("¥"), SL("yen"), SL("yen"), SL(""), SL("")},
        {SL("₹"), SL("rupee"), SL("rupees"), SL("paisa"), SL("paise")},
        {SL("USD"), SL("dollar"), SL("dollars"), SL("cent"), SL("cents")},
        {SL("EUR"), SL("euro"), SL("euros"), SL("cent"), SL("cents")},
        {SL("GBP"), SL("pound"), SL("pounds"), SL("penny"), SL("pence")},
        {SL("JPY"), SL("yen"), SL("yen"), SL(""), SL("")},
        {SL("INR"), SL("rupee"), SL("rupees"), SL("paisa"), SL("paise")},
        {SL("CHF"), SL("Swiss franc"), SL("Swiss francs"), SL("centime"), SL("centimes")},
        {SL("CAD"), SL("Canadian dollar"), SL("Canadian dollars"), SL("cent"), SL("cents")},
        {SL("AUD"), SL("Australian dollar"), SL("Australian dollars"), SL("cent"), SL("cents")},
        {SL("CNY"), SL("yuan"), SL("yuan"), SL(""), SL("")},
    };
    for (size_t k = 0; k < sizeof table / sizeof *table; k++) {
        if (str_eq(symbol, table[k].symbol)) return &table[k];
    }
    dz_throw(DZ_KEY_ERROR, "%s", dz_encode(symbol));
}

// "1,5" before a unit is one number: a comma with one or two digits after
// it does not part thousands. "1,250" is left as it is.
static Str decimal_comma(Str text) { return re_fullmatch(RX("\\d+,\\d{1,2}"), text).ok ? py_replace(text, L(","), L("."), -1) : text; }

// Digits inside a file name or an address: 3, 2026, 0412.
static Str address_digits(Str text) {
    if (text.n <= 2 && !(text.n == 2 && text.p[0] == '0')) return cardinal(py_to_int(text));
    if (text.n == 4) {
        const long long value = py_to_int(text);
        if (value >= 1900 && value <= 2099) return year_words(value);
    }
    return digits_words(text, L("zero"));
}

// One part of a version number: "4" four, "12" twelve, "03" zero three, "129" one two nine.
static Str version_part(Str part) { return part.n > 2 ? digits_words(part, L("zero")) : number_words(part); }

// The part after the point of a version: "12" twelve, "04" oh four.
static Str minor_part(Str part) { return py_startswith(part, L("0")) ? digits_words(part, L("oh")) : cardinal(py_to_int(part)); }

// True when a new sentence starts with `following`: nothing, or a capital and a word that opens sentences.
static bool sentence_follows(Str following) {
    if (EMPTY(following)) return true;
    const Match first = re_match(RX("[A-Za-z']+"), following, 0);
    return uni_is_upper(following.p[0]) && first.ok && word_in(py_lower(m_group(&first, 0)), dz_sentence_starters);
}

// " A M" or " P M" as letters. A full stop that closes "p.m." is kept as a
// sentence end only when a new sentence follows.
static Str half_day(const Match *m, Str dotted, Str plain) {
    if (EMPTY(dotted) && EMPTY(plain)) return L("");
    const Str following = py_lstrip(str_from(m->text, m_end(m, 0)));
    const Match first = re_match(RX("[A-Za-z']+"), following, 0);
    const bool closes = !EMPTY(dotted) && py_endswith(G(0), L(".")) &&
        (EMPTY(following) || (uni_is_upper(following.p[0]) && first.ok && word_in(py_lower(m_group(&first, 0)), dz_sentence_starters)));
    StrBuf out = {0};
    sb_put(&out, K_SPELL);
    sb_add(&out, py_upper(!EMPTY(dotted) ? dotted : plain));
    sb_put(&out, 'M');
    sb_put(&out, K_END);
    sb_add(&out, closes ? L(" . ") : L(" "));
    return sb_str(&out);
}

// A group that mixes letters and digits: the letters are named, the digits read one by one.
static Str alnum(Str group, Str zero) {
    const StrVec runs = re_findall(RX("[A-Za-z]+|\\d+"), group);
    StrVec out = {0};
    for (long k = 0; k < runs.n; k++) VPUSH(out, py_isdigit(runs.p[k]) ? digits_words(runs.p[k], zero) : spelled(runs.p[k]));
    return py_join(L(" "), out);
}

// Groups of digits with a short break between them. Small numbers stay numbers: 9-1-1.
static Str digit_groups(StrVec groups, Str zero) {
    bool all_short = true;
    for (long k = 0; k < groups.n; k++) all_short = all_short && short_number(groups.p[k]) && groups.p[k].n <= 2;
    StrVec out = {0};
    for (long k = 0; k < groups.n; k++) VPUSH(out, all_short ? cardinal(py_to_int(groups.p[k])) : digits_words(groups.p[k], zero));
    return py_join(L(" , "), out);
}

static const c32 duration_set[] = U"lasted took duration runtime recording video clip track lap pace length long";

// The first run of letters after `position`, in lower case; empty when the text goes on otherwise.
static Str word_after(Str text, long position) {
    const Match after = re_match(RX("\\s*([A-Za-z]+)"), str_from(text, position), 0);
    return after.ok ? py_lower(m_group(&after, 1)) : L("");
}

// ---- the tables -------------------------------------------------------------------

static Str *pair_of(dz_arena *arena, Str a, Str b) {
    Str *pair = dz_arena_alloc(arena, 2 * sizeof(Str));
    pair[0] = dz_dup(arena, a);
    pair[1] = dz_dup(arena, b);
    return pair;
}

static Str column(const Row *row, long index) {
    if (index >= row->columns.n) {
        dz_throw(DZ_OTHER_ERROR, "vector::_M_range_check: __n (which is %zu) >= this->size() (which is %zu)", (size_t)index, (size_t)row->columns.n);
    }
    return row->columns.p[index];
}

static void add_names(StrVec *names, const dz_map *table) {
    for (uint32_t k = 0; k < table->cap; k++) {
        if (!table->slots[k].key) continue;
        const Str key = {table->slots[k].key, (long)(table->slots[k].size / sizeof(c32))};
        const Str escaped = dz_S(re_escape(key));
        bool seen = false;
        for (long s = 0; s < names->n; s++) seen = seen || str_eq(names->p[s], escaped);
        if (!seen) VPUSH(*names, escaped);
    }
}

static char *join3(const char *a, const char *b, const char *c) {
    const size_t na = strlen(a), nb = strlen(b), nc = strlen(c);
    char *out = dz_talloc(na + nb + nc + 1);
    memcpy(out, a, na);
    memcpy(out + na, b, nb);
    memcpy(out + na + nb, c, nc);
    return out;
}

void normalizer_init(dz_normalizer *n, dz_arena *arena, struct dz_phonemizer *owner) {
    memset(n, 0, sizeof *n);
    n->owner = owner;
    n->abbreviations.arena = n->units.arena = n->exact_units.arena = n->chat.arena = n->replies.arena = arena;
    RowVec rows = table_rows("abbreviations.txt");
    for (long k = 0; k < rows.n; k++) {
        const Row *row = &rows.p[k];
        const Str key = column(row, 0), when = column(row, 1), words = column(row, 2);
        smap_at(&n->abbreviations, key, NULL)->p = pair_of(arena, when, words);
    }
    // A unit marked "exact" is written in one letter case only: "m" is a meter, "M" is not.
    rows = table_rows("units.txt");
    for (long k = 0; k < rows.n; k++) {
        const Row *row = &rows.p[k];
        const bool exact = row->columns.n > 3 && str_eq(row->columns.p[3], L("exact"));
        const Str key = column(row, 0), one = column(row, 1), many = column(row, 2);
        if (exact) smap_at(&n->exact_units, key, NULL)->p = pair_of(arena, one, many);
        else smap_at(&n->units, py_lower(key), NULL)->p = pair_of(arena, one, many);
    }
    // A chat spelling marked "alone" is read that way only as a reply by itself ("k", "k, thanks").
    rows = table_rows("chat.txt");
    for (long k = 0; k < rows.n; k++) {
        const Row *row = &rows.p[k];
        const StrVec columns = row->columns;
        if (columns.n > 2 && !(columns.n == 3 && str_eq(columns.p[2], L("alone")))) {
            dz_throw(DZ_VALUE_ERROR, "chat.txt line %ld: after the words to say there can only be \"alone\"", row->number);
        }
        Str *said = dz_arena_alloc(arena, sizeof(Str));
        *said = columns.n > 1 ? dz_dup(arena, columns.p[1]) : (Str){(const c32 *)U"-", 1};
        smap_at(&n->chat, column(row, 0), NULL)->p = said;
        if (columns.n > 2) smap_at(&n->replies, columns.p[0], NULL)->i = 1;
    }
    table_mapping(arena, &n->endings, "endings.txt");
    // The unit names as one pattern, the longest first.
    StrVec names = {0};
    add_names(&names, &n->units);
    add_names(&names, &n->exact_units);
    for (long a = 1; a < names.n; a++) {
        const Str moved = names.p[a];
        long b = a;
        while (b > 0 && (names.p[b - 1].n != moved.n ? names.p[b - 1].n < moved.n : str_cmp(names.p[b - 1], moved) > 0)) {
            names.p[b] = names.p[b - 1];
            b--;
        }
        names.p[b] = moved;
    }
    const char *unit_names = dz_encode(py_join(L("|"), names));
    n->unit = re_compile(join3("(?<![\\w.])(\\d[\\d,]*(?:\\.\\d+)?)(?:[-–](\\d[\\d,]*(?:\\.\\d+)?))?\\s?(", unit_names,
                               ")(?![A-Za-z])(\\.(?=\\s+(?-i:[a-z])))?"),
                         RE_IGNORECASE);
    n->unit_after = re_compile(join3("\\s?(?:", unit_names, ")(?![A-Za-z])"), RE_IGNORECASE);
    n->unit_or_scale_after = re_compile(join3("\\s?(?:%|percent|million|billion|", unit_names, ")(?![A-Za-z])"), RE_IGNORECASE);
}

void normalizer_free(dz_normalizer *n) {
    dz_arena_free(&n->inline_arena);
    re_free(n->unit);
    re_free(n->unit_after);
    re_free(n->unit_or_scale_after);
}

// ---- pieces of the text that are not words -----------------------------------

static Str amount(Str symbol, Str whole, Str fraction, Str scale_in) {
    const Currency *names = currency(symbol);
    const Str cent = names->cent;
    if (!EMPTY(scale_in)) {
        Str scale = py_lower(scale_in);
        if (str_eq(scale, L("k"))) scale = L("thousand");
        else if (str_eq(scale, L("m"))) scale = L("million");
        else if (str_eq(scale, L("b")) || str_eq(scale, L("bn"))) scale = L("billion");
        else if (str_eq(scale, L("t"))) scale = L("trillion");
        return CAT(number_words(!EMPTY(fraction) ? CAT(whole, L("."), fraction) : whole), L(" "), scale, L(" "), names->many);
    }
    if (!EMPTY(fraction) && (fraction.n > 2 || EMPTY(cent))) return CAT(number_words(CAT(whole, L("."), fraction)), L(" "), names->many);
    const Number count = number_of(whole);
    const long long change = py_to_int(py_ljust(!EMPTY(fraction) ? fraction : L("0"), 2, '0'));
    StrVec parts = {0};
    if (!number_is(count, 0) || change == 0) VPUSH(parts, CAT(cardinal_of(count), L(" "), number_is(count, 1) ? names->one : names->many));
    if (change != 0 && !EMPTY(cent)) VPUSH(parts, CAT(cardinal(change), L(" "), change == 1 ? names->cent : names->cents));
    return py_join(L(" and "), parts);
}

CB(money) {
    const Str whole = py_replace(py_replace(m_named(m, "whole"), L(","), L(""), -1), L(" "), L(""), -1);
    const Str words = amount(m_named(m, "symbol"), whole, m_named(m, "fraction"), m_named(m, "scale"));
    return CAT(!EMPTY(m_named(m, "minus")) || !EMPTY(m_named(m, "inner")) ? L(" minus ") : L(" "), words, L(" "));
}

CB(time_of_day) {
    const long long hour = py_to_int(G(1));
    const long long minute = py_to_int(G(2));
    const bool has_second = m_has(m, 3);
    const Str second = G(3);
    const Str half = !EMPTY(G(4)) ? G(4) : G(5);
    const Str text = m->text;
    const StrVec before = words_before(text, m_start(m, 0), 3);
    if (has_second && EMPTY(half) && !(before.n != 0 && str_eq(before.p[before.n - 1], L("at")))) {
        return spaced(duration_words(hour, minute, py_to_int(second)));         // 2:03:45 is a length of time
    }
    if (hour > 24 && !has_second && EMPTY(half)) {
        const Str after = word_after(text, m_end(m, 0));
        if (any_in(before, duration_set) || (!EMPTY(after) && word_in(after, duration_set))) {
            return spaced(duration_words(0, hour, minute));                     // 48:12 long
        }
        return CAT(L(" "), cardinal(hour), L(" "), minute < 10 ? L("oh ") : L(""), cardinal(minute), L(" "));
    }
    if (hour > 24) return G(0);
    Str words = cardinal(hour);
    if (minute == 0) {
        if (!EMPTY(half)) {
        } else if (hour == 0) {
            words = L("midnight");
        } else if (hour > 12) {
            words = CAT(words, L(" hundred"));                                  // 20:00
        } else {
            words = CAT(words, L(" o'clock"));
        }
    } else {
        words = CAT(words, minute < 10 ? L(" oh ") : L(" "), cardinal(minute));
    }
    if (!EMPTY(second)) {
        const long long seconds = py_to_int(second);
        words = CAT(words, L(" and "), cardinal(seconds), seconds == 1 ? L(" second") : L(" seconds"));
    }
    return CAT(spaced(words), half_day(m, G(4), G(5)));
}

// "9.30 to 11.30" where the words before say it is a time of day.
CB(dot_times) {
    static const c32 clock_words[] =
        U"window slot open opens opening hours shift session served service available booked appointment "
        U"delivery arrive arrives arriving";
    const Str text = m->text;
    const Str following = str_from(text, m_end(m, 0));
    if (py_to_int(G(1)) > 23 || py_to_int(G(4)) > 23 || !any_in(words_before(text, m_start(m, 0), 4), clock_words) ||
        re_match(N->unit_or_scale_after, following, 0).ok) {
        return G(0);
    }
    return CAT(G(1), L(":"), G(2), G(3), G(4), L(":"), G(5));
}

// 16:9, 3:1, 1:25,000. Two digits after the colon are a time unless the words say "ratio".
CB(ratio) {
    static const c32 ratio_words[] = U"ratio ratios scale odds aspect mix split proportion";
    const Str first = G(1), second = G(2);
    if (first.n <= 2 && second.n == 2 && second.p[0] >= '0' && second.p[0] <= '5') {
        const Str text = m->text;
        const Str after = word_after(text, m_end(m, 0));
        if (!(any_in(words_before(text, m_start(m, 0), 3), ratio_words) || (!EMPTY(after) && word_in(after, ratio_words)))) return G(0);
    }
    return CAT(L(" "), number_words(first), L(" to "), number_words(second), L(" "));
}

// The date in words, NOSTR when it is not one. `year_text` may be NOSTR.
static Str date(long long month, long long day, Str year_text, bool the) {
    if (month < 1 || month > 12 || day < 1 || day > 31) return NOSTR;
    Str words = the ? CAT(L("the "), ordinal(day), L(" of "), months[month - 1]) : CAT(months[month - 1], L(" "), ordinal(day));
    if (year_text.n > 0) {
        const long long value = py_to_int(year_text);
        words = CAT(words, L(" "), year_text.n == 4 ? year_words(value) : CAT(value < 10 ? L("oh ") : L(""), cardinal(value)));
    }
    return spaced(words);
}

CB(slash_date) {
    long long first = py_to_int(G(1));
    long long second = py_to_int(G(2));
    if ((first > 12 && 12 >= second) || (N->day_first && second <= 12)) {      // day first
        const long long swap = first;
        first = second;
        second = swap;
    }
    const Str spoken = date(first, second, G(3), false);
    return spoken.n >= 0 ? spoken : G(0);
}

// 15.11.2026: dates written with full stops put the day first.
CB(dot_date) {
    long long day = py_to_int(G(1));
    long long month = py_to_int(G(2));
    if (month > 12 && 12 >= day) {
        const long long swap = day;
        day = month;
        month = swap;
    }
    const Str spoken = date(month, day, G(3), false);
    return spoken.n >= 0 ? spoken : G(0);
}

// "22 February", "5 Jan. 2026". The stop after a short month name is dropped; any other one ends the sentence.
CB(day_month) {
    const Str month = G(2);
    const Str year_text = G(4);
    const long long number = month_of(month);
    const Str spoken = date(number, py_to_int(G(1)), year_text, true);
    if (spoken.n < 0) return G(0);
    return CAT(spoken, !EMPTY(G(3)) && full_month(month) ? L(". ") : L(""));
}

// "3-17 November" and "November 3-17".
CB(days_of_month) {
    const bool month_first = uni_is_alpha(py_at(G(1), 0));
    const Str month = month_first ? G(1) : G(3);
    const long long first = py_to_int(month_first ? G(2) : G(1));
    const long long second = py_to_int(month_first ? G(3) : G(2));
    if (!(first >= 1 && first <= 31 && second >= 1 && second <= 31)) return G(0);
    const Str name = months[month_of(month) - 1];
    const Str words = month_first ? CAT(name, L(" "), ordinal(first), L(" to "), ordinal(second))
                                  : CAT(L("the "), ordinal(first), L(" to the "), ordinal(second), L(" of "), name);
    return CAT(L(" "), words, !EMPTY(G(4)) ? CAT(L(" "), year_words(py_to_int(G(4)))) : L(""), L(" "));
}

// "Mon.-Fri.", "Jan-Mar": from one day or month to another.
Str normalizer_day_range(dz_normalizer *n, const Match *m) {
    static const struct {
        Str key, name;
    } day_names[] = {
        {SL("mon"), SL("Monday")}, {SL("tue"), SL("Tuesday")}, {SL("wed"), SL("Wednesday")}, {SL("thu"), SL("Thursday")},
        {SL("fri"), SL("Friday")}, {SL("sat"), SL("Saturday")}, {SL("sun"), SL("Sunday")},
    };
    Str names[2];
    for (int g = 0; g < 2; g++) {
        const Str name = G(g == 0 ? 1 : 3);
        const Str key = py_lower(name);
        const dz_val *abbreviation = smap_find(&n->abbreviations, key);
        if (abbreviation) {
            names[g] = ((Str *)abbreviation->p)[1];
        } else {
            names[g] = name;
            for (size_t k = 0; k < sizeof day_names / sizeof *day_names; k++) {
                if (str_eq(day_names[k].key, key)) names[g] = day_names[k].name;
            }
        }
    }
    const Str following = py_lstrip(str_from(m->text, m_end(m, 0)));
    const bool ends = !EMPTY(G(4)) && sentence_follows(following);
    return CAT(names[0], L(" to "), names[1], ends ? L(" .") : L(""));
}

// "14/03", "12/10" as a day of the year, or NOSTR when it is a fraction.
static Str short_date(dz_normalizer *n, const Match *m) {
    static const c32 date_before[] =
        U"on dated due until till by since from before after for shipped delivered arriving arrives arrive "
        U"arrived expires expired ends ending starts starting begins beginning monday tuesday wednesday "
        U"thursday friday saturday sunday mon tue tues wed thu thur thurs fri sat sun";
    const Str first_text = G(1), second_text = G(2);
    if (first_text.n > 2 || second_text.n > 2) return NOSTR;
    long long first = py_to_int(first_text);
    long long second = py_to_int(second_text);
    const StrVec before = words_before(m->text, m_start(m, 0), 4);
    bool card = false;
    for (long k = 0; k < before.n; k++) card = card || str_eq(before.p[k], L("card"));
    if (first >= 1 && first <= 12 && second >= 20 && second <= 49 && card) {
        return CAT(L(" "), months[first - 1], L(" "), year_words(2000 + second), L(" "));      // a card that expires 08/27
    }
    const Str last = before.n == 0 ? L("") : before.p[before.n - 1];
    static const long long bottoms[] = {2, 3, 4, 5, 6, 8, 10, 16, 32, 64, 100};
    bool classic_bottom = false;
    for (size_t k = 0; k < sizeof bottoms / sizeof *bottoms; k++) classic_bottom = classic_bottom || second == bottoms[k];
    const bool classic = first < second && classic_bottom;                              // 1/2, 3/4, 7/10
    const bool zero = (first_text.n == 2 && first_text.p[0] == '0') || (second_text.n == 2 && second_text.p[0] == '0');
    if (!(zero || (first > 12 && first <= 31 && second <= 12 && !(first == 24 && second == 7)) ||
          (word_in(last, date_before) && (!classic || str_eq(last, L("on")))) || (n->dated && !classic && first != second))) {
        return NOSTR;
    }
    if (first > 12 || (n->day_first && second <= 12)) {                         // day first
        const long long swap = first;
        first = second;
        second = swap;
    }
    return date(first, second, NOSTR, false);
}

CB(fraction) {
    const Str spoken = short_date(N, m);
    if (spoken.n > 0) return spoken;
    const Number top = number_of(G(1));
    const Number bottom = number_of(G(2));
    const bool same = top.n == bottom.n && memcmp(top.digits, bottom.digits, (size_t)top.n) == 0;
    if ((number_is(top, 24) && number_is(bottom, 7)) || same) {
        return CAT(L(" "), cardinal_of(top), L(" "), cardinal_of(bottom), L(" "));     // twenty four seven, fifty fifty
    }
    const bool top_fits = number_fits(top) && number_value(top) > 0 && number_value(top) < 100;
    const bool bottom_fits = number_fits(bottom) && number_value(bottom) > 1 && number_value(bottom) <= 100;
    if (!top_fits || !bottom_fits) return CAT(L(" "), cardinal_of(top), L(" over "), cardinal_of(bottom), L(" "));
    return spaced(fraction_words(number_value(top), number_value(bottom), false));
}

// "2 1/2": two and a half.
CB(mixed_fraction) {
    const long long top = py_to_int(G(2));
    const long long bottom = py_to_int(G(3));
    if (!(top > 0 && top < bottom)) return G(0);
    return CAT(L(" "), number_words(G(1)), L(" and "), fraction_words(top, bottom, true), L(" "));
}

// "½" and "1½". Runs before the text is normalised, which would turn "1½" into "11/2".
Str normalizer_vulgar(__attribute__((unused)) dz_normalizer *n, const Match *m) {
    const StrVec parts = py_split_sep(uni_nfkc(G(2)), L("⁄"), -1);
    if (parts.n != 2) dz_throw(DZ_VALUE_ERROR, "not enough values to unpack");
    const long long top = py_to_int(parts.p[0]);
    const long long bottom = py_to_int(parts.p[1]);
    if (!m_has(m, 1)) return CAT(L(" "), py_from_int(top), L("/"), py_from_int(bottom), L(" "));
    return CAT(L(" "), cardinal_of(number_of(G(1))), L(" and "), fraction_words(top, bottom, true), L(" "));
}

CB(phone) {
    StrVec out = {0};
    for (int group = 1; group <= re_groups(m->re); group++) {
        const Str digits_ = G(group);
        if (!EMPTY(digits_)) VPUSH(out, str_eq(digits_, L("800")) ? L("eight hundred") : digits_words(digits_, L("oh")));
    }
    return CAT(L(" "), py_join(L(", "), out), L(" "));
}

CB(measure) {
    const Str unit = G(3);
    const Str *names = NULL;
    const dz_val *exact = smap_find(&N->exact_units, unit);
    if (exact) {
        names = exact->p;
    } else {
        const dz_val *any = smap_find(&N->units, py_lower(unit));
        if (any) names = any->p;
    }
    const Str text = m->text;
    const long unit_end = m_end(m, 3);
    const Str after = str_sub(text, unit_end < text.n ? unit_end : text.n, 1);
    if (!names || (unit.n == 1 && ONE_OF(after, U"-", U"'", U"/"))) return G(0);
    const Str value = decimal_comma(G(1));
    const Str upper = !EMPTY(G(2)) ? decimal_comma(G(2)) : L("");
    if (!EMPTY(upper)) return CAT(L(" "), number_words(value), L(" to "), number_words(upper), L(" "), names[1], L(" "));
    return CAT(L(" "), number_words(value), L(" "), str_eq(value, L("1")) || str_eq(value, L("1.0")) ? names[0] : names[1], L(" "));
}

// "120 m²", "3 m3": square and cubic measures.
Str normalizer_square(dz_normalizer *n, const Match *m) {
    const Str unit = G(2);
    Str names[2];
    if (str_eq(unit, L("in"))) {
        names[0] = L("inch");
        names[1] = L("inches");
    } else {
        const dz_val *found = smap_find(&n->exact_units, unit);
        if (!found) found = smap_find(&n->units, unit);
        if (!found) dz_throw(DZ_KEY_ERROR, "%s", dz_encode(unit));
        names[0] = ((Str *)found->p)[0];
        names[1] = ((Str *)found->p)[1];
    }
    const Str power = G(3);
    const Str kind = str_eq(power, L("²")) || str_eq(power, L("2")) ? L("square") : L("cubic");
    const Str value = decimal_comma(G(1));
    return CAT(L(" "), number_words(value), L(" "), kind, L(" "), str_eq(value, L("1")) || str_eq(value, L("1.0")) ? names[0] : names[1], L(" "));
}

CB(square) { return normalizer_square(N, m); }

// True when a plural noun follows a number: it is then an amount, not a reference.
static bool counted(dz_normalizer *n, Str text, long end) {
    static const c32 not_counted[] =
        U"is was has does goes ships arrives departs leaves shows needs blocks remains includes contains "
        U"says reads starts ends closes opens runs takes comes this his its us as yes plus minus less";
    const Str word = word_after(text, end);
    if (EMPTY(word)) return false;
    if (ONE_OF(word, U"people", U"men", U"women", U"children", U"feet", U"miles")) return true;
    return word.n > 3 && py_endswith(word, L("s")) && !py_endswith(word, L("ss")) && !word_in(word, not_counted) &&
        IS_WORD(n, py_slice(word, 0, -1));
}

Str normalizer_number(dz_normalizer *n, const Match *m, Str text) {
    static const c32 year_context[] =
        U"in since by from until till before after during around circa of year early late mid summer winter "
        U"spring fall autumn class";
    const Str value = G(0);
    const Str plain = py_replace(value, L(","), L(""), -1);
    const bool whole = !py_has(plain, '.') && !py_has(value, ',');
    const long start = m_start(m, 0), end = m_end(m, 0);
    if (whole && !py_startswith(plain, L("0")) && plain.n > 2) {
        const char *kind = identifier(text, start);
        const bool is_phone_ = strcmp(kind, "phone") == 0, is_pin = strcmp(kind, "pin") == 0, is_strong = strcmp(kind, "strong") == 0,
                   is_enter = strcmp(kind, "enter") == 0, is_weak = strcmp(kind, "weak") == 0, none = !*kind;
        const long limit = is_phone_ || is_pin ? 3 : is_strong || is_enter ? 4 : is_weak ? 5 : 7;
        if (plain.n >= limit && !(none && py_endswith(plain, L("000"))) &&
            !(is_enter && plain.n == 4 && py_to_int(plain) >= 1900 && py_to_int(plain) <= 2099) &&
            !((none || is_phone_ || is_weak) && counted(n, text, end))) {
            return spaced(digits_words(plain, is_phone_ ? L("oh") : L("zero")));       // a reference, not an amount
        }
    }
    if (whole && plain.n == 4 && !py_startswith(plain, L("0"))) {
        const long long number = py_to_int(plain);
        const Str head = str_sub(text, 0, start);
        const StrVec before = re_findall(RX("[A-Za-z]+"), py_slice(head, -24, PY_NONE));
        const Str after = word_after(text, end);
        const bool counted_ = !EMPTY(after) && re_search(RX("(?:[^s]s|people|men|women|children|feet|miles)$"), after, 0).ok;
        bool dated = false;
        if (before.n != 0) {
            const Str last = py_lower(before.p[before.n - 1]);
            dated = word_in(last, year_context) || month_number(py_slice(last, 0, 3)) != 0;
        }
        const Match model = re_search(RX("(?<![A-Za-z])([A-Z]{2,5}) $"), head, 0);
        if (model.ok && !word_in(m_group(&model, 1), dz_capital_words) && !counted_) return spaced(pairs_words(number));  // RTX 4070, ISO 9001
        if ((number >= 1100 && number <= 1999) || (number >= 2000 && number <= 2099 && (dated || !counted_))) return spaced(year_words(number));
    }
    return spaced(number_words(value));
}

// ---- codes and reference numbers ----------------------------------------------

// Letters inside a code that are a word to say, not letters to name: SAVE-20.
static bool reads_as_word(dz_normalizer *n, Str letters) {
    const Str lower = py_lower(letters);
    if (lower.n < 3 || !IS_WORD(n, lower)) return false;
    if (lower.n > 3) return true;
    static const Str endings[] = {SL("s"), SL("es"), SL("ed"), SL("ing")};
    for (int k = 0; k < 4; k++) {
        if (IS_WORD(n, CAT(lower, endings[k]))) return true;
    }
    return false;
}

// The words for a code, NOSTR when it is not one.
static Str code_words(dz_normalizer *n, StrVec groups, const Match *m) {
    const Str token = py_join(L("-"), groups);
    bool any_digit = false, any_upper = false;
    for (long k = 0; k < token.n; k++) {
        any_digit = any_digit || uni_is_digit(token.p[k]);
        any_upper = any_upper || uni_is_upper(token.p[k]);
    }
    if (!any_digit) return NOSTR;                                               // well-known, Wi-Fi
    char *kinds = dz_talloc((size_t)groups.n + 1);
    bool all_digits = true, has_l = false, has_m = false;
    for (long k = 0; k < groups.n; k++) {
        const Str g = groups.p[k];
        bool has_digit = false;
        for (long c = 0; c < g.n; c++) has_digit = has_digit || uni_is_digit(g.p[c]);
        kinds[k] = py_isdigit(g) ? 'd' : has_digit ? 'm' : py_isupper(g) ? 'u' : 'l';
        all_digits = all_digits && kinds[k] == 'd';
        has_l = has_l || kinds[k] == 'l';
        has_m = has_m || kinds[k] == 'm';
    }
    if (all_digits) {
        if (groups.n == 2) {
            bool years = true, leading_zero = false;
            long shortest = groups.p[0].n;
            for (long k = 0; k < groups.n; k++) {
                const Str g = groups.p[k];
                years = years && g.n == 4 && py_to_int(g) >= 1000 && py_to_int(g) <= 2100;
                leading_zero = leading_zero || (g.n > 1 && g.p[0] == '0');
                if (g.n < shortest) shortest = g.n;
            }
            if (!(!EMPTY(G(1)) || leading_zero || (shortest >= 4 && !years))) {
                const char *kind = identifier(m->text, m_start(m, 0));
                if (!(strcmp(kind, "strong") == 0 || strcmp(kind, "pin") == 0)) return NOSTR;   // 10-15 and 2019-2021 are ranges
            }
        }
        return digit_groups(groups, L("zero"));
    }
    if (groups.n == 2 && kinds[1] == 'd' && (kinds[0] == 'u' || kinds[0] == 'l')) {
        const Str letters = groups.p[0], number_text = groups.p[1];
        if ((kinds[0] == 'l' && letters.n > 1) || reads_as_word(n, letters)) return NOSTR;      // pre-2020, COVID-19, SAVE-20
        if (short_number(number_text)) return CAT(spelled(letters), L(" "), cardinal_of(number_of(number_text)));     // B-12, KX-300
        return CAT(spelled(letters), L(" , "), digits_words(number_text, L("zero")));
    }
    if (groups.n == 2 && kinds[0] == 'd' && (kinds[1] == 'l' || groups.p[1].n == 1 || re_fullmatch(RX("\\d+[A-Za-z]+"), groups.p[1]).ok)) {
        return NOSTR;                                                           // 5-year, 3-D, 5-10MB
    }
    for (long k = 0; k < groups.n; k++) {
        if ((kinds[k] == 'l' && groups.p[k].n > 2) || (kinds[k] == 'm' && re_fullmatch(RX("\\d+(?:s|st|nd|rd|th)"), groups.p[k]).ok)) {
            return NOSTR;                                                       // 20-year-old, F-16s
        }
    }
    if (!any_upper && (has_l || has_m)) return NOSTR;                           // 3-in-1, 50s-60s
    StrVec parts = {0};
    for (long k = 0; k < groups.n; k++) {
        const Str group = groups.p[k];
        if (kinds[k] == 'd') VPUSH(parts, digits_words(group, L("zero")));
        else if (kinds[k] == 'm') VPUSH(parts, alnum(group, L("zero")));
        else if (group.n > 3 && IS_WORD(n, py_lower(group))) VPUSH(parts, group);
        else VPUSH(parts, group.n <= 5 ? spelled(group) : group);
    }
    return py_join(L(" , "), parts);
}

// Codes written with hyphens: AB-4471-Z, 91-220-0017, #A7-4419.
CB(code) {
    const Str words = code_words(N, py_split_sep(G(2), L("-"), -1), m);
    if (words.n < 0) return G(0);
    return CAT(!EMPTY(G(1)) ? L(" number ") : L(" "), words, L(" "));
}

// Digits written in groups with spaces: a telephone number, a card or
// tracking number, or a large number with spaces between the thousands.
CB(grouped) {
    const Str text = m->text;
    const Str plus = m_named(m, "plus");
    Str lead = m_named(m, "lead");
    Str trail = m_named(m, "trail");
    const StrVec core = py_split_sep(m_named(m, "core"), L(" "), -1);
    Str head = L(""), tail = L("");
    if (word_in(lead, dz_capital_words)) {                                      // "IN 2019 150 ..." in capitals
        head = CAT(lead, L(" "));
        tail = !EMPTY(trail) ? CAT(L(" "), trail) : L("");
        lead = L("");
        trail = L("");
    }
    const long start = m_start(m, 0), end = m_end(m, 0);
    const char *kind = identifier(text, start);
    bool pure = true, long_part = false, thousands = true;
    long total = 0;
    for (long k = 0; k < core.n; k++) {
        pure = pure && py_isdigit(core.p[k]);
        total += core.p[k].n;
        long_part = long_part || core.p[k].n > 2;
        thousands = thousands && (k == 0 || core.p[k].n == 3);
    }
    const c32 first_digit = py_at(core.p[0], 0);
    if (pure && EMPTY(plus) && EMPTY(lead)) {
        const bool amount_ = counted(N, text, end) || re_match(N->unit_after, str_from(text, end), 0).ok;
        if (!*kind && first_digit != '0' && core.p[0].n <= 3 && thousands && (str_eq(core.p[core.n - 1], L("000")) || (amount_ && core.n > 2))) {
            return CAT(head, py_join(L(","), core), tail);                      // 1 000 000: the number rules read it
        }
        if (!(*kind || (core.p[0].n > 1 && first_digit == '0') || (core.n > 2 && long_part))) return G(0);
    } else if (!pure && EMPTY(lead) && EMPTY(plus) && !*kind) {
        return G(0);
    }
    const Str zero = !EMPTY(plus) || strcmp(kind, "phone") == 0 || (pure && first_digit == '0' && total >= 10) ? L("oh") : L("zero");
    Str spoken;
    if (pure) {
        spoken = digit_groups(core, zero);
    } else {
        StrVec parts = {0};
        for (long k = 0; k < core.n; k++) VPUSH(parts, py_isdigit(core.p[k]) ? digits_words(core.p[k], zero) : alnum(core.p[k], zero));
        spoken = py_join(L(" , "), parts);
    }
    if (!EMPTY(lead)) spoken = CAT(spelled(lead), L(" , "), spoken);
    if (!EMPTY(trail)) spoken = CAT(spoken, L(" , "), spelled(trail));
    return CAT(head, !EMPTY(plus) ? L(" plus ") : L(" "), spoken, L(" "), tail);
}

// Letters and digits written together: B12, 14C, X7K, PS5. A single letter is
// always named; it is never the article "a".
Str normalizer_glued(dz_normalizer *n, const Match *m) {
    const StrVec runs = re_findall(RX("[A-Za-z]+|\\d+"), G(0));
    StrVec out = {0};
    for (long k = 0; k < runs.n; k++) {
        const Str run = runs.p[k];
        if (py_isdigit(run)) VPUSH(out, short_number(run) ? cardinal_of(number_of(run)) : digits_words(run, L("zero")));
        else if (run.n == 1 || ((py_isupper(run) || run.n <= 3) && !reads_as_word(n, run))) VPUSH(out, spelled(run));
        else VPUSH(out, run);
    }
    return CAT(L(" "), py_join(L(" "), out), L(" "));
}

// ---- web addresses and file names -----------------------------------------------

// One run of letters inside an address: a word, or letters to name.
static Str address_part(dz_normalizer *n, Str part) {
    static const c32 short_words[] = U"my to in on of go up no do me we us it is at by be so or an as if he hi ok";
    const Str lower = py_lower(part);
    if (part.n > 1 && IS_WORD(n, lower) && (part.n > 2 || word_in(lower, short_words))) return part;
    return part.n <= 3 ? spelled(part) : part;
}

static Str spoken_address(dz_normalizer *n, Str core) {
    static const struct {
        c32 sign;
        Str word;
    } separators[] = {
        {'.', SL("dot")}, {'/', SL("slash")}, {'@', SL("at")}, {'-', SL("dash")}, {'_', SL("underscore")}, {':', SL("colon")},
        {'=', SL("equals")}, {'&', SL("and")}, {'+', SL("plus")},
    };
    const StrVec pieces = re_findall(RX("[A-Za-z]+|\\d+|."), core);
    const bool mail = py_has(core, '@');
    bool host = false;
    StrVec out = {0};
    for (long index = 0; index < pieces.n; index++) {
        const Str piece = pieces.p[index];
        const Str following = index + 1 < pieces.n ? pieces.p[index + 1] : L("");
        if (str_eq(piece, L("@"))) host = true;
        const Str lower = py_lower(piece);
        if (py_isdigit(piece)) {
            VPUSH(out, address_digits(piece));
        } else if (!py_isalpha(piece)) {
            Str word = L("");
            for (size_t k = 0; k < sizeof separators / sizeof *separators; k++) {
                if (piece.n == 1 && piece.p[0] == separators[k].sign) word = separators[k].word;
            }
            VPUSH(out, word);
        } else if (index != 0 && str_eq(pieces.p[index - 1], L(".")) && (host || !mail) &&
                   (ONE_OF(following, U"", U"/", U":", U"?", U"#") || (piece.n <= 3 && (smap_find(&n->endings, lower) || !IS_WORD(n, lower))))) {
            // the ending of a file name or an address: a word if the table says so, otherwise letters
            const dz_val *ending = smap_find(&n->endings, lower);
            VPUSH(out, ending && str_eq(*(Str *)ending->p, L("word")) ? lower : spelled(piece));
        } else {
            StrBuf letters = {0};
            const StrVec parts = re_findall(RX("[A-Z]?[a-z]+|[A-Z]+(?![a-z])"), piece);
            for (long k = 0; k < parts.n; k++) {
                const Str spoken = address_part(n, parts.p[k]);
                if (!EMPTY(spoken) && spoken.p[0] == K_SPELL) {
                    sb_add(&letters, parts.p[k]);
                    continue;
                }
                if (letters.n != 0) {
                    VPUSH(out, spelled(sb_str(&letters)));
                    letters = (StrBuf){0};
                }
                VPUSH(out, spoken);
            }
            if (letters.n != 0) VPUSH(out, spelled(sb_str(&letters)));
        }
    }
    StrVec kept = {0};
    for (long k = 0; k < out.n; k++) {
        if (!EMPTY(out.p[k])) VPUSH(kept, out.p[k]);
    }
    return py_join(L(" "), kept);
}

// Web and mail addresses, file names and paths: the dots, slashes,
// underscores and @ are spoken. The ending is a word when the endings table
// says so ("dot com") and letters otherwise ("dot P D F").
Str normalizer_address(dz_normalizer *n, const Match *m) {
    const Str whole = G(0);
    const Str text = py_rstrip_chars(whole, L(".,;:!?)"));                      // punctuation of the sentence, not of the address
    const Str tail = str_from(whole, text.n);
    if (!EMPTY(m_named(m, "file"))) {
        const Str ending = m_named(m, "ending");
        const bool known = smap_find(&n->endings, py_lower(ending)) != NULL;
        const bool marked = !EMPTY(m_named(m, "folder")) || !EMPTY(m_named(m, "path")) || py_has(m_named(m, "stem"), '_');
        if (!(known || (marked && ending.n <= 5 && (py_islower(ending) || py_isupper(ending)) && !IS_WORD(n, py_lower(ending))))) {
            return whole;                                                       // "the end.Then": a missing space, not a file
        }
    }
    const Str core = py_rstrip_chars(re_sub(RX("^(?:https?://)?(?:www\\.)?"), L(""), text), L("/"));
    return CAT(L(" "), spoken_address(n, core), L(" "), tail);
}

// Chat spellings that contain a digit or a slash: gr8, b4, 2day.
CB(chat_form) {
    const dz_val *said = smap_find(&N->chat, py_lower(G(0)));
    if (!said) return G(0);
    const Str words = *(Str *)said->p;
    if (str_eq(words, L("-"))) return L(" ");
    const StrVec listed = py_split(words);
    StrVec parts = {0};
    for (long k = 0; k < listed.n; k++) VPUSH(parts, py_startswith(listed.p[k], L("*")) ? spelled(str_from(listed.p[k], 1)) : listed.p[k]);
    return CAT(L(" "), py_join(L(" "), parts), L(" "));
}

// {...}: a pronunciation written by the user. Braces that hold anything else
// are no error: they stay and are read like brackets ("{name}", "{1, 2, 3}").
// So are single letters, which are phones only by chance ("x_{i}", "{n}").
Str normalizer_inline_phones(dz_normalizer *n, const Match *m) {
    const StrVec symbols = py_split(G(2));
    bool letters = true;
    for (long k = 0; k < symbols.n; k++) letters = letters && symbols.p[k].n == 1 && py_is_ascii(symbols.p[k]);
    if (symbols.n == 0 || letters) return G(0);
    Symbols names = {0};
    for (long k = 0; k < symbols.n; k++) VPUSH(names, (const char *)dz_encode(symbols.p[k]));
    // A ValueError of the rules is caught here: the braces then stay as they are.
    jmp_buf *outer = dz_jmp, here;
    Phones phones;
    dz_jmp = &here;
    if (setjmp(here) == 0) {
        if (is_arpabet(names)) {
            phones = convert(L(""), names, NULL);
        } else {
            const char *text = dz_encode(py_join(L(" "), symbols));
            phones = ph_from_text(text, strlen(text));
        }
        dz_jmp = outer;
    } else {
        dz_jmp = outer;
        if (dz_error_kind != DZ_VALUE_ERROR) longjmp(*dz_jmp, 1);
        return G(0);
    }
    // Kept outside the scratch arena: the passes that follow release what they used.
    if (n->inline_n >= n->inline_cap) {
        const long cap = n->inline_cap ? 2 * n->inline_cap : 8;
        Inline *p = dz_arena_alloc(&n->inline_arena, (size_t)cap * sizeof(Inline));
        if (n->inline_n) memcpy(p, n->inline_p, (size_t)n->inline_n * sizeof(Inline));
        n->inline_p = p;
        n->inline_cap = cap;
    }
    n->inline_p[n->inline_n++] = (Inline){dz_dup(&n->inline_arena, G(1)), ph_dup(&n->inline_arena, phones)};
    StrBuf out = {0};
    sb_put(&out, ' ');
    sb_put(&out, K_INLINE);
    sb_put(&out, K_INLINE_BASE + (c32)(n->inline_n - 1));
    sb_put(&out, K_INLINE);
    sb_put(&out, ' ');
    return sb_str(&out);
}

// U.S., e.g., p.m.: letters with full stops.
Str normalizer_dotted(__attribute__((unused)) dz_normalizer *n, const Match *m, Str text) {
    const Str letters = py_replace(G(0), L("."), L(""), -1);
    const Str key = py_lower(letters);
    const Str following = py_lstrip(str_from(text, m_end(m, 0)));
    Str words;
    if (str_eq(key, L("eg"))) words = L("for example");
    else if (str_eq(key, L("ie"))) words = L("that is");
    else words = spelled(py_upper(letters));
    const bool ends_sentence = sentence_follows(following);
    return CAT(L(" "), words, ends_sentence && py_endswith(G(0), L(".")) ? L(" .") : L(""), L(" "));
}

Str normalizer_abbreviation(dz_normalizer *n, const Match *m, Str text) {
    static const c32 numbered[] =
        U"ref reference serial account order invoice tracking part model phone tel fax id room flight case "
        U"ticket policy licence license booking customer vat tax reg registration";
    const Str token = G(1);
    const bool stop = !EMPTY(G(2));
    const Str key = py_lower(token);
    const Str following = str_from(text, m_end(m, 0));
    const Match next_word = re_match(RX("\\s*([A-Za-z]+|\\d)"), following, 0);
    const Str next = next_word.ok ? m_group(&next_word, 1) : L("");
    const bool capital_next = next_word.ok && uni_is_upper(next.p[0]);
    const Str head = str_sub(text, 0, m_start(m, 0));
    const bool capital_before = re_search(RX("[A-Z][a-z]+\\s+$"), head, 0).ok;
    const bool rest_empty = EMPTY(py_strip(following));
    const bool token_capital = uni_is_upper(py_at(token, 0));
    const bool is_st = str_eq(key, L("st")), is_dr = str_eq(key, L("dr"));
    if ((is_st || is_dr) && token_capital) {
        if (capital_next && (stop || is_dr)) return is_st ? L(" saint ") : L(" doctor ");
        if (capital_before && stop) return CAT(is_st ? L(" street") : L(" drive"), rest_empty ? L(" .") : L(" "));
        return G(0);
    }
    const dz_val *found = smap_find(&n->abbreviations, key);
    if (!found) return G(0);
    const Str when = ((Str *)found->p)[0];
    Str words = ((Str *)found->p)[1];
    const bool number_next = next_word.ok && py_isdigit(next);
    if (str_eq(when, L("title"))) {
        if (!(token_capital && (capital_next || stop))) return G(0);
    } else if (str_eq(when, L("number"))) {
        const Match previous = re_search(RX("([A-Za-z]+)\\.?\\s+$"), head, 0);
        if (!(stop && (number_next || (str_eq(key, L("no")) && previous.ok && word_in(py_lower(m_group(&previous, 1)), numbered))))) return G(0);
    } else if (!stop || (str_eq(when, L("small")) && py_isupper(token))) {
        return G(0);
    } else if (ONE_OF(key, U"mar", U"sun", U"sat", U"jan", U"dec", U"max", U"min", U"est", U"no") && !token_capital && !number_next) {
        // also words; "max. load" and "est. time" are the abbreviation, "he sat." is not
        if (!(ONE_OF(key, U"max", U"min", U"est") && next_word.ok && uni_is_lower(next.p[0]))) return G(0);
    }
    if (str_eq(key, L("est")) && !number_next) words = L("estimated");         // "Est. arrival"; "est. 1885" is "established"
    const bool ends_sentence = !str_eq(when, L("title")) && (rest_empty || (capital_next && word_in(py_lower(next), dz_sentence_starters)));
    return CAT(L(" "), words, ends_sentence ? L(" .") : L(""), L(" "));
}

// ---- the passes that need a digit ---------------------------------------------------

CB(formula_sign) { return CAT(py_slice(G(0), 0, -1), str_char(K_FORMULA_SIGN)); }

// "1.299,50" as "1,299.50". Four groups that could be an internet address are left alone.
CB(continental) {
    const StrVec groups = py_split_sep(G(1), L("."), -1);
    bool address = groups.n == 4;
    for (long k = 0; k < groups.n; k++) address = address && py_to_int(groups.p[k]) <= 255;
    return address ? G(0) : CAT(py_join(L(","), groups), L("."), G(2));
}

CB(cents) { return CAT(L(" "), number_words(G(1)), L(" "), str_eq(G(1), L("1")) ? L("cent") : L("cents"), L(" ")); }
CB(zone) { return CAT(G(1), L(" "), spelled(G(2))); }
CB(hour_half) { return CAT(L(" "), cardinal(py_to_int(G(1))), L(" "), half_day(m, G(2), G(3))); }

CB(year_first) {
    const Str spoken = date(py_to_int(G(2)), py_to_int(G(3)), G(1), false);
    return spoken.n >= 0 ? spoken : G(0);
}

CB(month_day) {
    const long long month = month_of(G(1));
    const Str spoken = date(month, py_to_int(G(2)), G(3), false);
    return spoken.n >= 0 ? spoken : G(0);
}

CB(version) {
    const StrVec listed = py_split_sep(G(2), L("."), -1);
    StrVec parts = {0};
    for (long k = 0; k < listed.n; k++) VPUSH(parts, version_part(listed.p[k]));
    return CAT(L(" "), !EMPTY(G(1)) ? CAT(spelled(G(1)), L(" ")) : L(""), py_join(L(" point "), parts),
               !EMPTY(G(3)) ? CAT(L(" dash "), number_words(G(3))) : L(""), L(" "));
}

CB(v_version) { return CAT(L(" "), spelled(G(1)), L(" "), cardinal_of(number_of(G(2))), L(" point "), minor_part(G(3)), L(" ")); }

CB(named_version) {
    const Str first = CAT(G(1), G(2), cardinal_of(number_of(G(3))), L(" point "), minor_part(G(4)));
    const Str second = !EMPTY(G(5)) ? CAT(G(5), cardinal_of(number_of(G(6))), L(" point "), minor_part(G(7))) : L("");
    return CAT(first, second, L(" "));
}

CB(slash_groups) { return CAT(L(" "), digit_groups(py_split_sep(G(1), L("/"), -1), L("zero")), L(" ")); }

CB(decade) {
    const long long value = py_to_int(G(1));
    return CAT(L(" "), plural_of(G(1).n == 4 ? year_words(value) : cardinal(value)), L(" "));
}

CB(ordinal_number_) { return CAT(L(" "), ordinal_number(number_of(G(1))), L(" ")); }
CB(video_lines) { return CAT(L(" "), pairs_words(py_to_int(G(1))), L(" "), spelled(G(2)), L(" ")); }
CB(percent) { return CAT(L(" "), number_words(G(1)), L(" percent ")); }
CB(year_range) { return CAT(L(" "), year_words(py_to_int(G(1))), L(" to "), year_words(py_to_int(G(2))), L(" ")); }
CB(number_range) { return CAT(L(" "), number_words(G(1)), L(" to "), number_words(G(2)), L(" ")); }
CB(times_x) { return CAT(L(" "), number_words(G(1)), L(" times ")); }

Str normalizer_figures(dz_normalizer *n, Str text) {
    const dz_mark mark = dz_tmp_mark();         // each pass frees what it used, but for the text
    // "$x = 2$", "$3 + 5 = 8$": the sign after the last figure closes a formula, it is
    // not a currency written after an amount. The closing sign becomes a mark no
    // rule knows, so the rest is read as it was before.
    text = re_sub_with(RX("(?<![\\w$])(?<!\\d\\s)\\$(?:(?=[^\\s\\d$.,;:!?)])[^$\\n]{0,80}"
                          "|(?=\\d)[^$\\n]{0,80}[=^_\\\\{}+*/<>][^$\\n]{0,80}"
                          "|(?=\\s)[^$\\n]{0,80}[=^_\\\\{}+*<>][^$\\n]{0,80})\\d\\s?\\$(?![\\w$])"),
                       formula_sign, n, text);
    text = dz_tmp_keep(mark, text);
    // continental figures become American ones, so every rule below sees one notation
    text = re_sub_with(RX("(?<![\\w.,])([1-9]\\d{0,2}(?:\\.\\d{3})+),(\\d{1,2})(?!\\d|[.,]\\d)"), continental, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub(RX("((?:[$£€¥₹]|(?<![A-Za-z])(?:" DZ_CURRENCY_CODES "))\\s?-?\\d+),(\\d{1,2})(?!\\d|[.,]\\d)"), L("\\1.\\2"), text);
    text = dz_tmp_keep(mark, text);
    text = re_sub(RX("(?<![\\w.,])(\\d+),(\\d{1,2})(?=\\s?(?:%|" DZ_SIGN_AFTER "))"), L("\\1.\\2"), text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?:(?<![\\w.])(?P<minus>-)\\s?)?(?P<symbol>[$£€¥₹]|(?<![A-Za-z])(?:" DZ_CURRENCY_CODES ")(?![A-Za-z]))\\s?"
                          "(?P<inner>-)?" DZ_AMOUNT "(?:\\s?(?P<scale>thousand|million|billion|trillion|bn|[kKmMbB])(?![A-Za-z]))?"),
                       money, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub(RX("(?<![\\w.,-])(\\d[\\d,]*(?:\\.\\d+)?)-(?=\\d[\\d,]*(?:\\.\\d+)?\\s?(?:" DZ_SIGN_AFTER "))"), L("\\1 to "), text);     // 5-10 €
    text = dz_tmp_keep(mark, text);
    // Those who write the currency after the amount often part the thousands with spaces: "750 000 $".
    text = re_sub_with(RX("(?:(?<![\\w.])(?P<minus>-)\\s?)?(?<![\\w.,^])"
                          "(?P<whole>\\d{1,3}(?:,\\d{3})+|[1-9]\\d{0,2}(?: \\d{3})+|\\d+)(?:\\.(?P<fraction>\\d+))?"
                          "\\s?(?P<symbol>" DZ_SIGN_AFTER ")"),
                       money, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\w.])(\\d[\\d,]*(?:\\.\\d+)?)\\s?¢"), cents, n, text);
    text = dz_tmp_keep(mark, text);

    // times of day, lengths of time, ratios
    text = re_sub_with(RX("(" DZ_CLOCK ")\\s(" DZ_ZONES ")\\b"), zone, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub(RX("(?<![\\d.,:])(\\d{1,2})\\.([0-5]\\d)(?=\\s?[AaPp]\\.?[Mm]\\b)"), L("\\1:\\2"), text);        // 7.30 pm
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\d.,:])(\\d{1,2})\\.(00|15|30|45)(\\s?(?:to|until|till|and|[-—])\\s?)(\\d{1,2})\\.(00|15|30|45)(?!\\d|\\.\\d)"),
                       dot_times, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub(RX("(" DZ_CLOCK ")\\s?[-—]\\s?(?=\\d{1,2}(?::[0-5]\\d|\\s?[AaPp]\\.?[Mm]\\b))"), L("\\1 to "), text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\d:.,])(\\d{1,3}):(\\d{1,3}(?:,\\d{3})+|\\d+)(?![\\d:]|[.,]\\d)"), ratio, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\d:])(\\d{1,2}):([0-5]\\d)(?::([0-5]\\d))?" DZ_HALF_DAY "?(?![\\d:])"), time_of_day, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\d.:,])(\\d{1,2})" DZ_HALF_DAY "(?![A-Za-z])"), hour_half, n, text);
    text = dz_tmp_keep(mark, text);

    // dates
    bool day_first = false, month_first = false;
    const MatchVec slashes = re_finditer(RX("(?<![\\d/.])(\\d{1,2})/(\\d{1,2})(?:/(?:\\d{4}|\\d{2}))?(?![\\d/])"), text);
    for (long k = 0; k < slashes.n; k++) {
        const long long a = py_to_int(m_group(&slashes.p[k], 1));
        const long long b = py_to_int(m_group(&slashes.p[k], 2));
        if (a == 24 && b == 7) continue;
        day_first = day_first || (a > 12 && 12 >= b);
        month_first = month_first || (b > 12 && 12 >= a);
    }
    n->day_first = day_first && !month_first;
    n->dated = re_search(RX("(?<![\\d/])\\d{1,2}/\\d{1,2}/(?:\\d{4}|\\d{2})(?![\\d/])"), text, 0).ok;
    text = re_sub_with(RX("(?<![\\d-])(\\d{4})-(\\d{1,2})-(\\d{1,2})(?![\\d-])"), year_first, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\d/])(\\d{4})/(\\d{1,2})/(\\d{1,2})(?![\\d/])"), year_first, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\d.])(\\d{1,2})\\.(\\d{1,2})\\.(\\d{4})(?!\\d|\\.\\d)"), dot_date, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\d/])(\\d{1,2})/(\\d{1,2})/(\\d{4}|\\d{2})(?![\\d/])"), slash_date, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("\\b(" DZ_MONTHS ")\\.?\\s+(\\d{1,2})(?:st|nd|rd|th)?\\s?[-—]\\s?(\\d{1,2})(?:st|nd|rd|th)?(?:,?\\s+(\\d{4}))?(?![\\d:])"),
                       days_of_month, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\d.,/:-])(\\d{1,2})(?:st|nd|rd|th)?\\s?[-—]\\s?(\\d{1,2})(?:st|nd|rd|th)?\\s+(" DZ_MONTHS ")\\b(?:,?\\s+(\\d{4}))?"),
                       days_of_month, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("\\b(" DZ_MONTHS ")\\.?\\s+(\\d{1,2})(?:st|nd|rd|th)?(?:,?\\s+(\\d{4}))?(?![\\d:])"), month_day, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\d.,/:-])(\\d{1,2})(?:st|nd|rd|th)?\\s+(" DZ_MONTHS ")\\b(\\.(?=\\s+[a-z\\d]))?(?:,?\\s+(\\d{4}))?"), day_month, n, text);
    text = dz_tmp_keep(mark, text);

    // telephone numbers, versions, codes
    text = re_sub_with(RX("(?<![\\d-])(?:\\+?(1)[-.\\s])?\\(?(\\d{3})\\)?[-.\\s](\\d{3})[-.\\s](\\d{4})(?![\\d-])"), phone, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\w.,-])(\\d{3})-(\\d{4})(?![\\w-])"), phone, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\w.])([vV])?(\\d+(?:\\.\\d+){2,})(?:-(\\d+)(?![\\w-]|\\.\\d))?(?![\\w])"), version, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\w.])([vV])(\\d+)\\.(\\d{2,3})(?!\\d|\\.\\d|\\w)"), v_version, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RXI("\\b(" DZ_VERSIONED
                           ")(\\.?\\s(?:(?:from|to)\\s)?)(\\d+)\\.(\\d{2,3})(?:(\\s(?:to|or|and)\\s)(\\d+)\\.(\\d{2,3}))?(?!\\d|\\.\\d|\\s?%|\\s(?:percent|million|billion)\\b)"),
                       named_version, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\w.,/-])(#)?([A-Za-z0-9]+(?:-[A-Za-z0-9]+)+)(?![\\w-]|[.,]\\d)"), code, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\w.,/-])(\\d+(?:/\\d+){2,})(?![\\w/]|[.,]\\d)"), slash_groups, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\w.,:/#+-])(?P<plus>\\+)?(?:(?P<lead>[A-Z]{2}) )?"
                          "(?P<core>[A-Z0-9]*\\d[A-Z0-9]*(?: [A-Z0-9]*\\d[A-Z0-9]*)+)"
                          "(?(lead)(?: (?P<trail>[A-Z]{2})(?![\\w]))?)"
                          "(?![\\w]|[.,:/-]\\d|\\s?[%°])"),
                       grouped, n, text);
    text = dz_tmp_keep(mark, text);

    text = re_sub(RX("(?<![\\w.])-(?=\\d)"), L(" minus "), text);
    text = dz_tmp_keep(mark, text);
    text = re_sub(RX("(?:(?<=\\d)\\s?[xX×]|×)\\s?(?=\\d[\\d.,]*\\s?(?:" DZ_LENGTHS ")\\b)"), L(" by "), text);    // 3 × 4 metres
    text = dz_tmp_keep(mark, text);
    text = re_sub(RX("(?<=\\d)\\s[xX×]\\s(?=\\d)"), L(" times "), text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\w/'])[A-Za-z0-9/]*[0-9/][A-Za-z0-9/]*(?![\\w/'])"), chat_form, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\w.])'?(\\d{2}|\\d{4})'?s\\b"), decade, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\w.])(\\d+)(?:st|nd|rd|th)\\b"), ordinal_number_, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\w.])(144|240|360|480|540|576|720|900|1080|1440|2160|4320)([pi])\\b"), video_lines, n, text);     // 1080p
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(\\d[\\d,]*(?:\\.\\d+)?)\\s?%"), percent, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\w.])(\\d[\\d,]*(?:\\.\\d+)?)\\s?(km|cm|mm|m|ft)([23])(?![\\w])"), square, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(n->unit, measure, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\d/.,-])(\\d+) (\\d)/(2|3|4|5|6|8|10|16)(?![\\d/]|\\.\\d)"), mixed_fraction, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\d/.])(\\d+)/(\\d+)(?![\\d/]|\\.\\d)"), fraction, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\w.,-])(\\d{4})[-–](\\d{4})(?![\\w.,-])"), year_range, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\w.,-])(\\d+)[-–](\\d+)(?![\\w-]|[.,]\\d)"), number_range, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub_with(RX("(?<![\\w.])(\\d+)x\\b"), times_x, n, text);
    text = dz_tmp_keep(mark, text);
    text = re_sub(RX("(?<=\\d)\\^(?=\\d)"), L(" to the power of "), text);
    text = dz_tmp_keep(mark, text);
    return text;
}
