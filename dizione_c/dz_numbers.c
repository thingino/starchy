// Numbers as words, and the small questions the figure rules ask of a text
// (normalize_numbers.cpp of the C++ port).
#include "dz_internal.h"
#include <stdlib.h>

static const Str ones[] = {
    SL("zero"), SL("one"), SL("two"), SL("three"), SL("four"), SL("five"), SL("six"), SL("seven"), SL("eight"), SL("nine"), SL("ten"),
    SL("eleven"), SL("twelve"), SL("thirteen"), SL("fourteen"), SL("fifteen"), SL("sixteen"), SL("seventeen"), SL("eighteen"), SL("nineteen"),
};
static const Str tens[] = {SL("twenty"), SL("thirty"), SL("forty"), SL("fifty"), SL("sixty"), SL("seventy"), SL("eighty"), SL("ninety")};
static const Str scales[] = {SL("thousand"), SL("million"), SL("billion"), SL("trillion"), SL("quadrillion"), SL("quintillion")};
#define SCALE_COUNT 6

static Str ordinal_of(Str cardinal_words) {
    StrVec words = py_split(cardinal_words);
    Str *last = &words.p[words.n - 1];
    static const struct {
        Str cardinal, ordinal;
    } irregular[] = {
        {SL("one"), SL("first")}, {SL("two"), SL("second")}, {SL("three"), SL("third")}, {SL("five"), SL("fifth")}, {SL("eight"), SL("eighth")},
        {SL("nine"), SL("ninth")}, {SL("twelve"), SL("twelfth")},
    };
    bool done = false;
    for (size_t k = 0; k < sizeof irregular / sizeof *irregular; k++) {
        if (str_eq(*last, irregular[k].cardinal)) {
            *last = irregular[k].ordinal;
            done = true;
            break;
        }
    }
    if (!done) *last = py_endswith(*last, L("y")) ? CAT(py_slice(*last, 0, -1), L("ieth")) : CAT(*last, L("th"));
    return py_join(L(" "), words);
}

long long number_value(Number v) {
    long long out = 0;
    for (long k = 0; k < v.n; k++) out = out * 10 + (v.digits[k] - '0');
    return out;
}

Number number_of(Str text) {
    const Str trimmed = py_strip(text);
    char *digits = dz_talloc((size_t)trimmed.n + 2);
    long n = 0;
    bool previous_digit = false;
    long i = 0;
    if (i < trimmed.n && trimmed.p[i] == '+') i++;
    for (; i < trimmed.n; i++) {
        const c32 c = trimmed.p[i];
        if (c == '_' && previous_digit) {
            previous_digit = false;
            continue;
        }
        const int digit = uni_decimal_value(c);
        if (digit < 0) dz_throw(DZ_VALUE_ERROR, "invalid literal for int() with base 10: '%s'", dz_encode(text));
        if (n != 0 || digit != 0) digits[n++] = (char)('0' + digit);
        previous_digit = true;
    }
    if (!previous_digit) dz_throw(DZ_VALUE_ERROR, "invalid literal for int() with base 10: '%s'", dz_encode(text));
    if (n == 0) digits[n++] = '0';
    return (Number){digits, n};
}

Str cardinal(long long number) {
    if (number < 0) return CAT(L("minus "), cardinal(-number));
    if (number < 20) return ones[number];
    if (number < 100) {
        const long long t = number / 10, o = number % 10;
        return o != 0 ? CAT(tens[t - 2], L(" "), ones[o]) : tens[t - 2];
    }
    if (number < 1000) {
        const long long hundreds = number / 100, rest = number % 100;
        return rest != 0 ? CAT(ones[hundreds], L(" hundred"), L(" "), cardinal(rest)) : CAT(ones[hundreds], L(" hundred"));
    }
    StrVec parts = {0};
    long long scale = 1000000000000000000LL;            // 1000 ** 6
    for (int power = SCALE_COUNT; power >= 1; power--) {
        const long long count = number / scale;
        number %= scale;
        if (count != 0) VPUSH(parts, CAT(cardinal(count), L(" "), scales[power - 1]));
        scale /= 1000;
    }
    if (number != 0) VPUSH(parts, cardinal(number));
    return py_join(L(" "), parts);
}

Str cardinal_of(Number number) {
    if (number_fits(number)) return cardinal(number_value(number));
    if (number.n > 21) {                                // 1000 ** 7 and more: digit by digit
        return digits_words(dz_decode(number.digits, (size_t)number.n), L("zero"));
    }
    char padded[22];
    memset(padded, '0', 21);
    memcpy(padded + 21 - number.n, number.digits, (size_t)number.n);
    StrVec parts = {0};
    for (int group = 0; group < 7; group++) {
        const long long count = (padded[3 * group] - '0') * 100 + (padded[3 * group + 1] - '0') * 10 + (padded[3 * group + 2] - '0');
        if (count == 0) continue;
        VPUSH(parts, group < 6 ? CAT(cardinal(count), L(" "), scales[5 - group]) : cardinal(count));
    }
    return py_join(L(" "), parts);
}

Str ordinal(long long number) { return ordinal_of(cardinal(number)); }
Str ordinal_number(Number number) { return ordinal_of(cardinal_of(number)); }

Str digits_words(Str text, Str zero) {
    StrVec out = {0};
    for (long k = 0; k < text.n; k++) {
        const c32 c = text.p[k];
        if (!uni_is_digit(c)) continue;
        if (c == '0') {
            VPUSH(out, zero);
            continue;
        }
        const int value = uni_decimal_value(c);
        if (value < 0) dz_throw(DZ_VALUE_ERROR, "invalid literal for int() with base 10: '%s'", dz_encode(str_sub(text, k, 1)));
        VPUSH(out, ones[value]);
    }
    return py_join(L(" "), out);
}

Str year_words(long long number) {
    if (number < 1000 || number > 2999) return cardinal(number);
    const long long high = number / 100, low = number % 100;
    if (low == 0) return high % 10 == 0 ? cardinal(number) : CAT(cardinal(high), L(" hundred"));
    if (high == 20 && low < 10) return CAT(L("two thousand "), ones[low]);
    return low < 10 ? CAT(cardinal(high), L(" oh "), ones[low]) : CAT(cardinal(high), L(" "), cardinal(low));
}

Str pairs_words(long long number) {
    const long long high = number / 100, low = number % 100;
    if (number < 100 || number > 9999 || (low == 0 && (high < 10 || high % 10 == 0))) return cardinal(number);
    if (low == 0) return CAT(cardinal(high), L(" hundred"));
    return low < 10 ? CAT(cardinal(high), L(" oh "), ones[low]) : CAT(cardinal(high), L(" "), cardinal(low));
}

Str number_words(Str text) {
    const PyParts parts = py_partition(py_replace(text, L(","), L(""), -1), L("."));
    const Str whole = parts.head, fraction = parts.tail;
    if (fraction.n != 0) {
        const Str head = whole.n != 0 ? cardinal_of(number_of(whole)) : L("");
        return CAT(head, L(" point "), digits_words(fraction, L("zero")));
    }
    if ((whole.n > 1 && whole.p[0] == '0') || whole.n > 18) return digits_words(whole, L("zero"));
    return cardinal_of(number_of(whole));
}

Str duration_words(long long hours, long long minutes, long long seconds) {
    StrVec parts = {0};
    const long long counts[3] = {hours, minutes, seconds};
    const Str names[3] = {L("hour"), L("minute"), L("second")};
    for (int k = 0; k < 3; k++) {
        if (counts[k] != 0) VPUSH(parts, CAT(cardinal(counts[k]), L(" "), names[k], counts[k] == 1 ? L("") : L("s")));
    }
    if (parts.n < 2) return parts.n == 0 ? L("zero seconds") : parts.p[0];
    const Str last = parts.p[--parts.n];
    return CAT(py_join(L(", "), parts), L(" and "), last);
}

Str plural_of(Str words) {
    const PyParts parts = py_rpartition(words, L(" "));
    const Str last = py_endswith(parts.tail, L("y")) ? CAT(py_slice(parts.tail, 0, -1), L("ies")) : CAT(parts.tail, L("s"));
    return parts.head.n != 0 ? CAT(parts.head, L(" "), last) : last;
}

Str fraction_words(long long top, long long bottom, bool article) {
    Str one, many;
    if (bottom == 2) {
        one = L("half");
        many = L("halves");
    } else if (bottom == 4) {
        one = L("quarter");
        many = L("quarters");
    } else {
        one = ordinal(bottom);
        many = CAT(one, L("s"));
    }
    if (top != 1) return CAT(cardinal(top), L(" "), many);
    const c32 first = py_at(one, 0);
    const bool vowel = first == 'a' || first == 'e' || first == 'i' || first == 'o' || first == 'u';
    return CAT(article ? (vowel ? L("an ") : L("a ")) : L("one "), one);
}

// ---- shared helpers ---------------------------------------------------------

Str spelled(Str letters) {
    StrBuf out = {0};
    sb_put(&out, K_SPELL);
    sb_add(&out, letters);
    sb_put(&out, K_END);
    return sb_str(&out);
}

// A number in a code that is said as a number: one or two digits, or a round one (B-12, KX-300).
bool short_number(Str text) {
    if (text.n > 0 && text.p[0] == '0') return false;
    if (text.n <= 2) return true;
    for (long i = 1; i < text.n; i++) {
        if (text.p[i] != '0') return false;
    }
    return true;
}

// The words just before `position` in the same clause, in lower case.
StrVec words_before(Str text, long position, long count) {
    const long start = position > 80 ? position - 80 : 0;
    const StrVec clauses = re_split(RX("[.!?;…]\\s|[()\\\"]"), str_sub(text, start, position - start));
    const StrVec found = re_findall(RX("[A-Za-z]+"), clauses.p[clauses.n - 1]);
    StrVec words = {0};
    for (long k = found.n > count ? found.n - count : 0; k < found.n; k++) VPUSH(words, py_lower(found.p[k]));
    return words;
}

const char *identifier(Str text, long position) {
    // Words that say what the number after them is. A telephone number, a PIN or a
    // reference is read digit by digit; an amount is not.
    static const c32 phone_words[] = U"call dial ring phone telephone tel mobile cell fax hotline text sms whatsapp";
    static const c32 phone_links[] = U"to on at or us me him her them back";
    static const c32 pin_words[] = U"code pin extension ext passcode password zip postcode cvv cvc otp";
    static const c32 strong_words[] = U"number id reference ref serial account tracking booking confirmation";
    static const c32 weak_words[] =
        U"order ticket invoice case claim policy receipt transaction parcel shipment container payment "
        U"reservation membership customer batch lot item job issue bug request";
    static const c32 link_words[] = U"is was are were ends ending in with starts starting begins beginning";
    const StrVec words = words_before(text, position, 4);
    if (words.n == 0) return "";
    const Str last = words.p[words.n - 1];
    if (word_in(last, phone_words)) return "phone";
    if (word_in(last, phone_links)) {
        // words[-3:-1]
        for (long k = words.n - 3 > 0 ? words.n - 3 : 0; k < words.n - 1; k++) {
            if (word_in(words.p[k], phone_words)) return "phone";
        }
    }
    long index = words.n - 1;
    while (index > 0 && word_in(words.p[index], link_words)) index--;
    if (word_in(words.p[index], phone_words)) return "phone";
    if (word_in(words.p[index], pin_words)) return "pin";
    if (word_in(words.p[index], strong_words)) return "strong";
    if (word_in(words.p[index], weak_words)) return "weak";
    return str_eq(last, L("enter")) ? "enter" : "";
}

const c32 dz_sentence_starters[] =
    U"the he she it i we they this that there but and in on at a an if when what why how who my our "
    U"you then so now after before however";

const c32 dz_capital_words[] = U"IN ON AT TO OF BY OR IS AS IF NO SO WE HE MY ME DO GO UP AN AM PM BE IT US THE AND FOR BUT NOT ALL";
