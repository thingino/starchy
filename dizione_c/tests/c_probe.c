// C side of the equivalence gate: prints for the C port what ref_probe.cpp prints for the C++
// one (same modes, same lines). See gate.sh.
#include "dz_internal.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static char *line;
static size_t line_size;

// \n \t \\ \xHH in place; returns the new length
static size_t unescape(char *s, size_t n) {
    size_t w = 0;
    for (size_t i = 0; i < n; i++) {
        if (s[i] != '\\' || i + 1 >= n) { s[w++] = s[i]; continue; }
        char c = s[++i];
        if (c == 'n') s[w++] = '\n';
        else if (c == 't') s[w++] = '\t';
        else if (c == '\\') s[w++] = '\\';
        else if (c == 'x' && i + 2 < n) {
            char hex[3] = {s[i + 1], s[i + 2], 0};
            s[w++] = (char)strtol(hex, NULL, 16);
            i += 2;
        } else { s[w++] = '\\'; s[w++] = c; }
    }
    s[w] = 0;
    return w;
}

static void put_escaped(const char *s) {
    for (; *s; s++) {
        if (*s == '\n') fputs("\\n", stdout);
        else if (*s == '\t') fputs("\\t", stdout);
        else if (*s == '\\') fputs("\\\\", stdout);
        else putchar(*s);
    }
}

static void put(Str s) {
    for (long i = 0; i < s.n; i++) {                    // by code point: the text may hold a NUL
        char bytes[5] = {0};
        const size_t n = dz_utf8(bytes, s.p[i]);
        if (n == 1 && bytes[0] != 0) put_escaped(bytes);
        else fwrite(bytes, 1, n, stdout);
    }
}

static void spans(const Match *m) {
    for (int g = 0; g <= re_groups(m->re); g++) printf("%s%ld:%ld", g ? "," : "", m_start(m, g), m_end(m, g));
}

static void text_line(const char *utf8, size_t n) {
    const Str s = dz_decode(utf8, n);
    put(s); putchar('|'); put(py_lower(s)); putchar('|'); put(py_upper(s)); putchar('|'); put(uni_nfkc(s)); putchar('|'); put(uni_nfkd(s));
    printf("|%d%d%d%d%d%d%d|", py_isalpha(s), py_isdigit(s), py_isalnum(s), py_isupper(s), py_islower(s), py_isspace(s), py_is_ascii(s));
    put(py_strip(s)); putchar('|'); put(py_join(L("_"), py_split(s))); putchar('|'); put(py_join(L("_"), py_splitlines(s)));
    putchar('|');
    for (long i = 0; i < s.n; i++) {
        const c32 c = s.p[i];
        printf("%d%d%d%d%d%d%d%d%d.%d.%d.%u ", uni_is_alpha(c), uni_is_decimal(c), uni_is_digit(c), uni_is_numeric(c), uni_is_space(c),
               uni_is_upper(c), uni_is_lower(c), uni_is_title(c), uni_sre_cased(c), uni_decimal_value(c), uni_combining(c),
               (unsigned)uni_simple_lower(c));
    }
}

static void re_line(char *text, size_t n) {
    char *a = memchr(text, '\t', n), *b = a ? memchr(a + 1, '\t', n - (size_t)(a + 1 - text)) : NULL;
    if (!b) { fputs("BAD", stdout); return; }
    *a = *b = 0;
    const int flags = atoi(text);
    const size_t text_size = unescape(b + 1, n - (size_t)(b + 1 - text));
    const Str subject = dz_decode(b + 1, text_size);
    jmp_buf jmp;
    dz_jmp = &jmp;
    if (setjmp(jmp)) {
        printf(" ERR %s", dz_error_text);
        return;
    }
    dz_re *re = re_compile(a + 1, flags);
    printf("g%d I", re_groups(re));
    const MatchVec all = re_finditer(re, subject);
    for (long k = 0; k < all.n; k++) { spans(&all.p[k]); putchar(';'); }
    fputs(" M", stdout);
    Match m = re_match(re, subject, 0);
    if (m.ok) spans(&m);
    fputs(" F", stdout);
    m = re_fullmatch(re, subject);
    if (m.ok) spans(&m);
    fputs(" S", stdout);
    const StrVec parts = re_split(re, subject);
    for (long k = 0; k < parts.n; k++) { put(parts.p[k]); putchar('\x01'); }
    fputs(" R", stdout);
    put(re_sub(re, L("<\\g<0>>"), subject));
    re_free(re);
}

__attribute__((unused)) static void write_pattern(const char *pattern, int flags, void *user) { fprintf(user, "%d\t%s\n", flags, pattern); }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: c_probe MODE [phonemizer.bin]\n"); return 2; }
    const char *mode = argv[1];
    ssize_t got;
    if (!strcmp(mode, "text") || !strcmp(mode, "re")) {
        while ((got = getline(&line, &line_size, stdin)) >= 0) {
            size_t n = (size_t)got;
            if (n && line[n - 1] == '\n') line[--n] = 0;
            if (!strcmp(mode, "text")) text_line(line, unescape(line, n));
            else re_line(line, n);
            putchar('\n');
            dz_tmp_reset();
        }
        return 0;
    }
#ifndef PROBE_BASE
    if (argc < 3) { fprintf(stderr, "c_probe: %s needs phonemizer.bin\n", mode); return 2; }
    int fd = open(argv[2], O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) { perror(argv[2]); return 1; }
    void *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { perror("mmap"); return 1; }
    const char *patterns = getenv("DZ_PATTERNS");
    if (patterns) re_record(true);
    dz_phonemizer *ph = dz_open(map, (size_t)st.st_size);
    if (!ph) { printf("OPEN ERR %s\n", dz_error(NULL)); return 1; }
    int max = 1 << 19;
    int32_t *ids = malloc((size_t)max * sizeof(int32_t)), *stress = malloc((size_t)max * sizeof(int32_t));
    while ((got = getline(&line, &line_size, stdin)) >= 0) {
        size_t n = (size_t)got;
        if (n && line[n - 1] == '\n') line[--n] = 0;
        n = unescape(line, n);
        if (!strcmp(mode, "ids")) {
            int count = dz_phonemize(ph, line, ids, stress, max);
            if (count > max) {                          // a longer buffer is needed
                max = count;
                ids = realloc(ids, (size_t)max * sizeof(int32_t));
                stress = realloc(stress, (size_t)max * sizeof(int32_t));
                count = dz_phonemize(ph, line, ids, stress, max);
            }
            if (count < 0) {
                printf("ERR %s", dz_error(ph));
            } else {
                fputs("OK", stdout);
                for (int i = 0; i < count; i++) printf(" %d", ids[i]);
                fputs(" |", stdout);
                for (int i = 0; i < count; i++) printf(" %d", stress[i]);
            }
        } else {
            jmp_buf jmp;
            dz_jmp = &jmp;
            if (setjmp(jmp)) {
                printf("ERR %s", dz_error_text);
            } else if (!strcmp(mode, "word")) {
                const char *source = "";
                const Phones phones = dz_word(ph, dz_decode(line, n), &source);
                printf("OK %s <%s>", ph_to_text(phones), source);
            } else if (!strcmp(mode, "rewrite")) {
                const Str text = normalizer_rewrite(dz_normalizer_of(ph), dz_decode(line, n));
                fputs("OK ", stdout);
                put(text);
            } else if (!strcmp(mode, "tokens")) {
                const TokenVec tokens = normalizer_tokens(dz_normalizer_of(ph), dz_decode(line, n));
                fputs("OK", stdout);
                for (long k = 0; k < tokens.n; k++) {
                    const Token *t = &tokens.p[k];
                    fputs(" [", stdout);
                    if (t->punct) { fputs("P ", stdout); put(t->mark); }
                    else {
                        put(t->text); putchar('/'); put(t->raw); putchar('/');
                        if (t->attach) putchar('a');
                        if (t->spell) putchar('s');
                        if (ph_has(t->phones)) printf("/%s", ph_to_text(t->phones));
                    }
                    putchar(']');
                }
            } else {
                fprintf(stderr, "unknown mode\n");
                return 2;
            }
            dz_jmp = NULL;
            dz_tmp_reset();
        }
        putchar('\n');
    }
    if (patterns) {
        FILE *f = fopen(patterns, "w");
        re_recorded(write_pattern, f);
        fclose(f);
    }
    dz_close(ph);
    free(ids);
    free(stress);
#endif
    return 0;
}
