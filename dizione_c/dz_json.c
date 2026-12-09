// A small JSON reader for dizione's data files (json.cpp of the C++ port). Numbers keep the
// distinction Python makes between whole numbers and floats.
#include "dz_internal.h"
#include <stdlib.h>

typedef struct {
    const char *text;
    size_t size, at;
} Reader;

static _Noreturn void fail(const Reader *r, const char *what) { dz_throw(DZ_VALUE_ERROR, "JSON: %s at byte %zu", what, r->at); }

static void space(Reader *r) {
    while (r->at < r->size) {
        const char c = r->text[r->at];
        if (c != ' ' && c != '\n' && c != '\r' && c != '\t') break;
        r->at++;
    }
}

static bool word(Reader *r, const char *expected) {
    const size_t n = strlen(expected);
    if (r->size - r->at >= n && memcmp(r->text + r->at, expected, n) == 0) {
        r->at += n;
        return true;
    }
    return false;
}

static unsigned hex4(Reader *r) {
    if (r->at + 4 > r->size) fail(r, "incomplete \\u escape");
    unsigned value = 0;
    for (int k = 0; k < 4; k++) {
        const char c = r->text[r->at++];
        value <<= 4;
        if (c >= '0' && c <= '9') value |= (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') value |= (unsigned)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') value |= (unsigned)(c - 'A' + 10);
        else fail(r, "bad \\u escape");
    }
    return value;
}

static const char *string(Reader *r, size_t *size) {
    struct { char *p; long n, cap; } out = {0};
    r->at++;                                            // the opening quote
    for (;;) {
        if (r->at >= r->size) fail(r, "unterminated string");
        const char c = r->text[r->at++];
        if (c == '"') break;
        if (c != '\\') {
            VPUSH(out, c);
            continue;
        }
        if (r->at >= r->size) fail(r, "unterminated string");
        const char e = r->text[r->at++];
        switch (e) {
            case '"': VPUSH(out, '"'); break;
            case '\\': VPUSH(out, '\\'); break;
            case '/': VPUSH(out, '/'); break;
            case 'b': VPUSH(out, '\b'); break;
            case 'f': VPUSH(out, '\f'); break;
            case 'n': VPUSH(out, '\n'); break;
            case 'r': VPUSH(out, '\r'); break;
            case 't': VPUSH(out, '\t'); break;
            case 'u': {
                c32 code = hex4(r);
                if (code >= 0xD800 && code <= 0xDBFF && r->size - r->at >= 2 && r->text[r->at] == '\\' && r->text[r->at + 1] == 'u') {
                    const size_t back = r->at;
                    r->at += 2;
                    const unsigned low = hex4(r);
                    if (low >= 0xDC00 && low <= 0xDFFF) code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                    else r->at = back;
                }
                char bytes[4];
                const size_t n = dz_utf8(bytes, code);
                for (size_t k = 0; k < n; k++) VPUSH(out, bytes[k]);
                break;
            }
            default: fail(r, "bad escape");
        }
    }
    *size = (size_t)out.n;
    VPUSH(out, (char)0);
    return out.p;
}

// As the C++ port reads it: the run of [0-9.eE+-] after an optional minus, then what a stream
// extraction takes of it (a whole number of up to 18 characters as long long, else a double).
static JsonValue *number(Reader *r) {
    const size_t start = r->at;
    bool whole = true;
    if (r->at < r->size && r->text[r->at] == '-') r->at++;
    while (r->at < r->size) {
        const char c = r->text[r->at];
        if (c >= '0' && c <= '9') {
            r->at++;
        } else if (c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') {
            whole = false;
            r->at++;
        } else {
            break;
        }
    }
    const size_t size = r->at - start;
    const char *digits = r->text + start;
    if (size == 0 || (size == 1 && digits[0] == '-')) fail(r, "bad number");
    JsonValue *value = dz_talloc(sizeof(JsonValue));
    // The characters operator>> accepts: sign, digits, one point, an exponent with its sign.
    char *taken = dz_talloc(size + 1);
    size_t n = 0, k = 0;
    bool any_digit = false;
    if (k < size && (digits[k] == '-' || digits[k] == '+')) taken[n++] = digits[k++];
    if (whole && size <= 18) {
        while (k < size && digits[k] >= '0' && digits[k] <= '9') taken[n++] = digits[k++], any_digit = true;
        if (!any_digit) fail(r, "bad number");
        value->kind = JSON_INT;
        value->integer = strtoll(taken, NULL, 10);
        value->number = (double)value->integer;
        return value;
    }
    bool point = false, exponent = false;
    for (; k < size; k++) {
        const char c = digits[k];
        if (c >= '0' && c <= '9') {
            any_digit = true;
        } else if (c == '.' && !point && !exponent) {
            point = true;
        } else if ((c == 'e' || c == 'E') && !exponent && any_digit) {
            exponent = true;
            taken[n++] = c;
            if (k + 1 < size && (digits[k + 1] == '+' || digits[k + 1] == '-')) taken[n++] = digits[++k];
            continue;
        } else {
            break;
        }
        taken[n++] = c;
    }
    char *end = taken;
    value->kind = JSON_FLOAT;
    value->number = strtod(taken, &end);
    if (end == taken || *end != 0) fail(r, "bad number");
    return value;
}

static JsonValue *element(Reader *r) {
    space(r);
    if (r->at >= r->size) fail(r, "unexpected end");
    const char c = r->text[r->at];
    if (c == '{') {
        struct { JsonMember *p; long n, cap; } members = {0};
        JsonValue *value = dz_talloc(sizeof(JsonValue));
        r->at++;
        value->kind = JSON_OBJECT;
        space(r);
        if (r->at < r->size && r->text[r->at] == '}') {
            r->at++;
            return value;
        }
        for (;;) {
            space(r);
            if (r->at >= r->size || r->text[r->at] != '"') fail(r, "expected a name");
            size_t key_size;
            const char *key = string(r, &key_size);
            space(r);
            if (r->at >= r->size || r->text[r->at] != ':') fail(r, "expected a colon");
            r->at++;
            JsonMember member = {key, NULL};
            member.value = element(r);
            VPUSH(members, member);
            space(r);
            if (r->at < r->size && r->text[r->at] == ',') {
                r->at++;
                continue;
            }
            if (r->at < r->size && r->text[r->at] == '}') {
                r->at++;
                value->members = members.p;
                value->count = members.n;
                return value;
            }
            fail(r, "expected a comma or a closing brace");
        }
    }
    if (c == '[') {
        struct { JsonValue **p; long n, cap; } items = {0};
        JsonValue *value = dz_talloc(sizeof(JsonValue));
        r->at++;
        value->kind = JSON_ARRAY;
        space(r);
        if (r->at < r->size && r->text[r->at] == ']') {
            r->at++;
            return value;
        }
        for (;;) {
            JsonValue *item = element(r);
            VPUSH(items, item);
            space(r);
            if (r->at < r->size && r->text[r->at] == ',') {
                r->at++;
                continue;
            }
            if (r->at < r->size && r->text[r->at] == ']') {
                r->at++;
                value->items = items.p;
                value->count = items.n;
                return value;
            }
            fail(r, "expected a comma or a closing bracket");
        }
    }
    if (c == '"') {
        JsonValue *value = dz_talloc(sizeof(JsonValue));
        value->kind = JSON_STRING;
        value->string = string(r, &value->string_size);
        return value;
    }
    if (word(r, "true")) {
        JsonValue *value = dz_talloc(sizeof(JsonValue));
        value->kind = JSON_BOOL;
        value->boolean = true;
        return value;
    }
    if (word(r, "false")) {
        JsonValue *value = dz_talloc(sizeof(JsonValue));
        value->kind = JSON_BOOL;
        return value;
    }
    if (word(r, "null")) return dz_talloc(sizeof(JsonValue));
    return number(r);
}

const JsonValue *json_parse(const char *text, size_t size) {
    Reader r = {text, size, 0};
    const JsonValue *value = element(&r);
    space(&r);
    if (r.at != r.size) fail(&r, "extra data");
    return value;
}

const JsonValue *json_find(const JsonValue *object, const char *key) {
    for (long k = 0; k < object->count && object->members; k++) {
        if (strcmp(object->members[k].key, key) == 0) return object->members[k].value;
    }
    return NULL;
}

const JsonValue *json_at(const JsonValue *object, const char *key) {
    const JsonValue *found = json_find(object, key);
    if (!found) dz_throw(DZ_KEY_ERROR, "%s", key);
    return found;
}
