/* Numbers, prices, times, units and abbreviations (12,500; 5 km; 7 am; Dec 22; U.S.; Plan B),
 * phone numbers, initials, weekdays, St., 30s, Roman numerals, codes, operators, ratios, dates,
 * fractions, web/mail/file/network addresses. Included by g2p.c after g2p_ctx.h. C99, zero malloc. */

/* After a number. "_" = space, "!" = no plural s. BPE-compressed via CX_BPE. */
static const char CX_UNITS[] ESP_G2P_PROGMEM = "km\xe2m\xa3\x93kg\xe2\xf2\x9bg=\xf2\x9bmg\xa2\xd6\xf2\x9blb=p\xdaoz=\xaf\xccml\xa2\x8dl\x8d\xb3\x93mL\xa2\x8dl\x8d\xb3\x93L=\x97t\x93" "cm=c\x99\xc7m\xa3\x93mm\xa2\xd6m\xa3\x93m\xa2\xa3\x93" "ft=\xbf\xa3! yd=y\x8e\x85\xe3\xa2\x8d\x80\xa1l=\xa1ll\x9cmA\xa2\xd6" "am\xa8s=\xce\x85W=w\xad\x81kW\xc6\xa5\xad\x81MW\xa2" "e\xa1w\xad\x81V=v\xca\x81kV\xe2v\xca\x81kWh\xc6\xa5\xadt_h\xdcm\x90\xa2\x90ut\x80\x88" "c=\xce\x85hr=h\xdcms\xa2\xd6\xce\x85" "dB=\xb8\xd1\xb0\x9ekB\xe2" "byt\x80TB=t\x83\xcbyt\x80k\xa0l\xe2\xa0l\x92i\x80Mbps\xa2" "e\xa1" "b\xb3s_\xe1_\xce" "d! Gbps=gi\xa1" "b\xb3s_\xe1_\xce" "d! ";
static const char CX_DATES[] ESP_G2P_PROGMEM = "As\xad\xee\xcf\xcdn\xcf" "Bm\x8a\xcftu\xb1\xcfwedn\xb1\xcf\x8b\xees\xcf" "f\xbe\xcfMj\xabu\x8e\x86\xbf" "bru\x8e\x86m\x8e\xa9\x8fpr\x8d j\xe6\x80jul\x86" "aug\xa7\x81\x88p\x89mb\x93o\x9dob\x93no\xdfmb\x93\xb8" "cemb\x83.";
static const char CX_LABEL[] ESP_G2P_PROGMEM = "A\xd2\x84\xf2" "d\x80pla\x84v\xb3" "a\xe3\x84gr\x87\xa8typ\x80\x88\x9di\x9c\xed\x81\xc4\xae\x82\xe0\x90\x81op\xc7\x9c\x89" "am\x8fpp\x99\xb9\xf8" "ex\xc3" "b\xfah\xf0\xad\xb3i\x82\xfd" "d\x80\xe6\xfa\x95o\x9b\x98\xdf\x9e\xa1t\x80" "do\x92.";
static const char CX_TITLES[] ESP_G2P_PROGMEM = "dr=do\x9d\xc2mr\xa2i\xa6\x93mrs\xa2\xdb\xcd\x82\xb6" "f=\xb6" "f\xb1s\xc2jr=j\xe6i\xc2sr=\x88ni\xc2vs=\xaa\xcd\x82\xa3" "c=\xa3_c\xa3\x83\x9aok=ok\xb7" "blvd=b\x87\x98v\x8e\x85sgt=s\x83\xf9\xab\x81\xe8" "d=\x97\xe3\x89\x85";
static const char CX_RATES[] ESP_G2P_PROGMEM = "MHz\xa2" "e\xa1h\xf6z kHz\xe2h\xf6z GHz=gi\xa1h\xf6z Hz=h\xf6z KB\xe2" "by\x89\x82MB\xa2" "e\xa1" "by\x89\x82GB=gi\xa1" "by\x89\x82mph\xa2\x8d\xb1_\xe1_h\xdchrs=h\x87r\x82lb=p\xdalbs=p\xaf" "d\x82";
#ifdef KT_CHIP                                                            /* and schedule, factor, category, tier, Ferdinand, Wilhelm */
static const char CX_ROMAN[] ESP_G2P_PROGMEM = "Awa\xa4\xed\x81" "c\xd7pt\x83\x8f\xc8ph\xae\x80\xa6" "ag\x80v\xcau\xd5typ\x80\xb9vi\xfd\x9c" "B\xc4\xae\x82\xf2" "d\x80\x88" "c\xc7\x9ct\xb3l\x80" "b\xc9\xd0\x98\xdf\x9e" "b\xa5\x9e\x8e\xc7" "c\x98\x8fpp\x99\xb9\xf8sc\x99\x80\xf0\xdb\xf7\x80\x88\xbe" "e\x82\x88\xae\x9cl\xb1s\x9c\xe6\xfa\xbdg\xee\x80t\xcbl\xbbymph\x8a\x86m\x8ek\x8fp\xcal\x8cs\xa9" "e\xb5l\x80" "fa\x9d\xc2" "c\xbag\x92\x86\xc7\x93Kh\x99r\x86" "e\x97za\xb0\xec\xa9\x8e\x98\x82\xf9\x92g\x80" "edw\x8e\x85\xbe\xa9\x8e\x85w\xd6" "a\x9bjame\x82l\x87i\x82pau\x9ejoh\x84" "b\x99" "e\xb9\xc8piu\x82\x98\x8cg\x91g\x92\x86\xee" "ba\x84\x90noc\xf1" "c\x98m\xf1" "a\x98x\xab" "d\x93ni\xa9\xca" "a\x82na\xe0\x98\x9c" "f\x91\xb8\xbe" "c\xd0p\xc3\x97\xa8p\xa3\x93\xa0\x8b\x83\x90\x80" "fr\xab\xd1\x82iva\x84m\x8e\x86\xabn\x80vi\x9do\xbe\x9a" "f\x83" "d\x90\xab\x85w\x8dhelm.";
#else
static const char CX_ROMAN[] ESP_G2P_PROGMEM = "Awa\xa4\xed\x81" "c\xd7pt\x83\x8f\xc8ph\xae\x80\xa6" "ag\x80v\xcau\xd5typ\x80\xb9vi\xfd\x9c" "B\xc4\xae\x82\xf2" "d\x80\x88" "c\xc7\x9ct\xb3l\x80" "b\xc9\xd0\x98\xdf\x9e" "b\xa5\x9e\x8e\xc7" "c\x98\x8fpp\x99\xb9\xf8sc\x99\x80\xf0\xdb\xf7\x80\x88\xbe" "e\x82\x88\xae\x9cl\xb1s\x9c\xe6\xfa\xbdg\xee\x80t\xcbl\xbbymph\x8a\x86m\x8ek\x8fp\xcal\x8cs\xa9" "e\xb5l\x80" "fa\x9d\xc2" "c\xbag\x92\x86\xc7\x93" "f\xabt\xaey\x8fu\xe5w\x8e\x82Kh\x99r\x86" "e\x97za\xb0\xec\xa9\x8e\x98\x82\xf9\x92g\x80" "edw\x8e\x85\xbe\xa9\x8e\x85w\xd6" "a\x9bjame\x82l\x87i\x82pau\x9ejoh\x84" "b\x99" "e\xb9\xc8piu\x82\x98\x8cg\x91g\x92\x86\xee" "ba\x84\x90noc\xf1" "c\x98m\xf1" "a\x98x\xab" "d\x93ni\xa9\xca" "a\x82na\xe0\x98\x9c" "f\x91\xb8\xbe" "c\xd0p\xc3\x97\xa8p\xa3\x93\xa0\x8b\x83\x90\x80" "fr\xab\xd1\x82iva\x84m\x8e\x86\xabn\x80vi\x9do\xbe\x9a" "f\x83" "d\x90\xab\x85w\x8dhelm.";
#endif
#ifdef KT_CHIP
static const char CX_DPREP[] ESP_G2P_PROGMEM = "B\xff\x8e\xda" "Cb\x86\xe6t\x8d f\x95\x9bs\x90\xcc\xb0" "f\x92\x80" "aft\x93" "A\x9c\xe5\xb5\xbb\xc3pp\xbc\xe7\xaas.";
#else
static const char CX_DPREP[] ESP_G2P_PROGMEM = "B\xff\x8e\xda" "Cb\x86\xe6\xc7\x9e" "f\x95\x9bs\x90\xcc\xb0" "fo\x91\x8f" "ft\x93" "A\x9c\xe5\xb5\xbb\xc3pp\xbc\xe7\xaa\x82op\x9fop\x99\x82\xc4os\xb1.";
#endif
#ifdef KT_CHIP
static const char CX_ADDR_SYM[] ESP_G2P_PROGMEM = "&=\xab\x85+=plu\x82@=\xff%=\xe1" "c\xf1==equal\x82";
#else
static const char CX_DOT_TITLES[] ESP_G2P_PROGMEM = "a\xdf=av\x99u\x80rd=\x95" "a\x85ln=l\xab\x80" "ap\xb6x=ap\xb6xim\xbal\x86\xb8pt=\xb8\xedtm\xf1\xbdg=\xbdg\xee\x80v\xca=v\xcau\xd5max\xa2" "aximu\x9b" "e\xa6=e\xa6\xcb\x97sh\xbc\x91" "f=\x91" "f\x83\x99\xcc" "fl=flo\xc2";
static const char CX_TLDS[] ESP_G2P_PROGMEM = "A\xe7\x9b\x92\xb4ne\x81" "e\xb5 go\xefi\x8c" "a\xb2" "c\x8cu\xd0u\x82" "eu d\x80" "f\xa4\xa0\x8fu j\xa8" "c\x84i\x84n\x9e\xa9 \xfa" "e\x82" "b\xa4\xb8v\x8fp\xa8s\xb3\x80\xc4\x87\x85\x90" "f\x8cxyz g\xb4t\xefm\xbbh ly.";
static const char CX_EXTS[] ESP_G2P_PROGMEM = "Atx\x81m\x85" "cs\xefjs\x9cym\x9eyam\x9exm\x9ehtm\x9e" "cs\x82j\x82t\x82p\x86r\x82g\x8c" "cp\xa8jav\x9as\xfb" "f\x81sh sq\x9epd\xd3" "do\xc0" "doc\xf8xls\xf8ppt\xf8pn\xb4jp\xb4jpe\xb4sv\xb4mp3 mp4 wa\xefzi\xa8t\x8e gz ex\x80w\xae\x9b\xdb\x8c" "ap\xd0\x94\xd3" "cf\xb4\x90\xb2\x99\xeflog.";
static const char CX_ADDR_SPELL[] ESP_G2P_PROGMEM = "Ai\x8c" "a\xb2u\xd0u\x82" "eu c\x8c" "e\xb5 ex\x80" "ap\xb2" "c\x97 sd\xd0\xee\x9esq\x9essh \x99\xef\x90\xb2\xdb\x8cp\x86ww\xf5sh l\x86js\x9c\x94\xd3\xa3" "c.";
static const char CX_ADDR_SYM[] ESP_G2P_PROGMEM = "/=sl\xaeh \\=backsl\xaeh .=do\x81@=\xff-=d\xaeh _=\xe6" "d\x83sc\x92\x80+=plu\x82~=t\x8d" "d\x80:=c\xca\x9c?=que\xa6i\x8a_m\x8e\xd0==equal\x82&=\xab\x85#=h\xaeh %=\xe1" "c\xf1";
static const char CX_MCUE[] ESP_G2P_PROGMEM = "Ac\xaf\x81\x97\xe3\x81valu\xbb" "c\x92\x80p\xbe\xcc\xfe" "d\xf9\x81\xe7\xd8\x96t\xbbiz\x80tota\x9ema\xf8\xe3\x84spe\xbc\x89mp\x8fg\x80loa\x85\xc7\xd5\xbes\xd0t\x8e\xf9\x81\x8b\x91sh\xca" "d.";
#endif

/* Say the entry for the n letters at w (case matters). Returns 0 when there is none. */
static G2P_NOINLINE int cx_say(g2p_out_t *o, const char *p, const char *w, int n, int plural) {
    cx_bpe_t b = { (const uint8_t *)p, {0}, 0 };
    char c, buf[16];
    for (;;) {
        int i = 0, match = 1;
        while ((c = (char)cx_getc(&b)) && (c != '=' || i == 0) && c != ' ') {
            if (i >= n || w[i] != c) match = 0;
            i++;
        }
        if (!c) return 0;
        if (c == '=' && match && i == n) {
            for (i = 0; ; ) {
                c = (char)cx_getc(&b);
                if (c >= 'a') { if (i < 14) buf[i++] = c; continue; }
                if (c == ' ' && plural) buf[i++] = 's';
                buf[i] = 0; i = 0;
                cx_emit_word(o, buf, buf, buf);
                if (c != '_') return 1;
            }
        }
        while (c && c != ' ') c = (char)cx_getc(&b);
        if (!c) return 0;
    }
}
/* The full name of the day or month at w in b; returns its mark in CX_DATES, 0 = none. */
static G2P_NOINLINE int cx_date(const char *w, char *b) {
    cx_bpe_t mb = { (const uint8_t *)CX_DATES, {0}, 0 };
    char c;
    int mark = 0, n = 0, i, same;
    while (is_alpha(w[n])) n++;
    if (n < 3 || !is_upper(*w)) return 0;
    do {
        for (i = 0, same = 1; (c = (char)cx_getc(&mb)) >= 'A'; ) {
            if (c < 'a') { mark = c; continue; }
            if (i < n && to_lower(w[i]) != c) same = 0;
            b[i++] = c;
        }
        b[i] = 0;
        if (same && n <= i) return mark;
    } while (c != '.');
    return 0;
}
static G2P_NOINLINE void cx_count(g2p_out_t *o, long v) {              /* 0 .. 999,999,999 */
    if (v >= 1000000) { cx_count(o, v / 1000000); emit_word(o, "million"); v %= 1000000; if (!v) return; }
    if (v >= 10000) { cx_count(o, v / 1000); emit_word(o, "thousand"); v %= 1000; if (!v) return; }
    emit_number_0_9999(o, (int)v, 0);
}
static G2P_NOINLINE int cx_inside(const char *p) {
    while (*p == '.' || *p == ' ') p++;
    return is_digit(*p) || *p == ',' || (is_alpha(*p) && !is_upper(*p));
}
static G2P_NOINLINE int cx_next(const char *p) {
    while (*p == '.' || *p == ' ') p++;
    return !*p ? 2 : !is_upper(*p) ? 0 : cx_find(CX_WORDS, p, 0) ? 2 : 1;
}
static G2P_NOINLINE const char *cx_back(const char *text, const char *p) {
    const char *e;
    while (p > text && p[-1] == ' ') p--;
    for (e = p; p > text && cx_wordch(p[-1]); ) p--;
    return p == e ? "" : p;
}
static int cx_in(const char *s, char c) {
    if (!c) return 0;
    for (; *s; s++) if (*s == c) return 1;
    return 0;
}
static G2P_NOINLINE int cx_dash(const char *p) {
    return *p == '-' ? 1 : (uint8_t)p[0] == 0xE2 && (uint8_t)p[1] == 0x80 && (uint8_t)p[2] == 0x93 ? 3 : 0;
}
static G2P_NOINLINE int cx_digits(const char *p) { int n = 0; while (is_digit(p[n])) n++; return n; }
static int cx_is_hex(char c) { char l = to_lower(c); return is_digit(c) || (l >= 'a' && l <= 'f'); }

#ifndef KT_CHIP
static G2P_NOINLINE void cx_emit_phrase(g2p_out_t *o, const char *p) {
    char b[16]; int i = 0;
    for (;; p++) {
        char c = (char)ESP_G2P_READ_U8(p);
        if (c >= 'a' && c <= 'z') { if (i < 15) b[i++] = c; }
        else { if (i) { b[i] = 0; emit_word(o, b); i = 0; } if (!c) return; }
    }
}

static G2P_NOINLINE int cx_list(const char *list, const char *s, const char *e) {
    if (s >= e || cx_wordch(*e)) return 0;
    for (const char *t = s; t < e; t++) if (!is_alpha(*t) && !is_digit(*t)) return 0;
    return cx_find(list, s, 0);
}

static G2P_NOINLINE void cx_emit_frac(g2p_out_t *o, int num, int den, int emit_num, int glued) {
    if (emit_num) {
        if (glued) emit_word(o, "and");
        if (glued && num == 1 && (den == 2 || den == 4)) emit_word(o, "a");
        else emit_number_0_99(o, num, 0);
    }
    if (den == 2 || den == 4) emit_word(o, den == 2 ? (num == 1 ? "half" : "halves") : (num == 1 ? "quarter" : "quarters"));
    else { emit_number_0_99(o, den, 1); if (num != 1) o->len = append_plural_s(o->buf, o->len, o->cap); }
}
#endif

static G2P_NOINLINE int cx_uval(const char *p, int maxd, int maxv) {
    int d = cx_digits(p);
    return d && d <= maxd && parse_uint(p, d) <= maxv ? d : 0;
}

/* Network addresses: IPv4 (optional :port or /prefix) and unified MAC / IPv6 (optional /prefix). */
static G2P_NOINLINE int cx_net(g2p_out_t *o, const char *text, const char **pp) {
    const char *p = *pp, *q = p, *r;
    int max_pre = 0, d;
    if (p > text && (cx_wordch(p[-1]) || p[-1] == '.' || p[-1] == ':')) return 0;
    if (is_digit(*p)) {
        int g = 0;
        while (g < 4 && (!g || *q++ == '.') && (d = cx_uval(q, 3, 255)) > 0) { q += d; g++; }
        if (g == 4 && !(*q == '.' && is_digit(q[1])) && !is_alpha(*q) && !cx_find("A\xaa\xfd\x9c\xfe\x8d\x85\x91\x98" "a\x88.", cx_back(text, p), 0)) {
            for (r = p; r < q; r++)
                if (*r == '.') emit_word(o, "dot"); else emit_num_word(o, *r - '0', 0);
            if (*q == ':' && (d = cx_uval(q + 1, 5, 65535)) > 0 && q[1 + d] != ':' && !is_alpha(q[1 + d])) {
                emit_word(o, "colon"); emit_digits_individually(o, q + 1, d); q += 1 + d;
            }
            max_pre = 32;
        }
    }
    if (!max_pre && (cx_is_hex(*p) || (p[0] == ':' && p[1] == ':'))) {
        char sep = 0;
        int grp = 0, dbl = 0, mac = 1;
        for (q = p; *q; ) {
            if (q[0] == ':' && q[1] == ':') {
                if (dbl || sep == '-') { grp = 9; break; }
                dbl = 1; sep = ':'; q += 2;
                if (!cx_is_hex(*q)) break;
            } else if (grp) {
                if (!sep && (*q == ':' || *q == '-')) sep = *q;
                if (*q != sep) break;
                if (!cx_is_hex(*++q)) { grp = 9; break; }
            }
            int h = 0; while (cx_is_hex(q[h]) && h < 5) h++;
            if (!h || h > 4) { grp = 9; break; }
            if (h != 2) mac = 0;
            grp++; q += h;
        }
        int v6 = sep == ':' && (dbl ? grp <= 7 && (grp || q == p + 2) : grp == 8);
        if ((v6 || (!dbl && grp == 6 && mac && *q != sep)) && !cx_wordch(*q)) {
            for (r = p; r < q; ) {
                if (r[0] == ':' && r[1] == ':') {
                    if (r > p) out_punct(o, ESP_PH_COMMA);
                    for (int k = 0; k < 2; k++) emit_word(o, "colon");
                    r += 2;
                    if (r > p + 2 && r < q) out_punct(o, ESP_PH_COMMA);
                } else if (*r == sep) { out_punct(o, ESP_PH_COMMA); r++; }
                else { if (is_digit(*r)) emit_num_word(o, *r - '0', 0); else emit_acronym(o, r, 1); r++; }
            }
            max_pre = v6 ? 128 : 1;
        }
    }
    if (!max_pre) return 0;
    if (max_pre > 1 && *q == '/' && (d = cx_uval(q + 1, 3, max_pre)) > 0 && q[1 + d] != '/' && !is_alpha(q[1 + d])) {
        emit_word(o, "slash"); emit_number_0_9999(o, parse_uint(q + 1, d), 0); q += 1 + d;
    }
    *pp = q; return 1;
}

#ifndef KT_CHIP
/* Unambiguous dates: ISO (YYYY-MM-DD, YYYY/MM/DD), slashed dates, dotted DD.MM.YYYY, and date ranges. */
static G2P_NOINLINE int cx_date_pair2(const char *s, int *a, int *b) {
    if (!is_digit(s[0]) || !is_digit(s[1]) || s[2] != '/' || !is_digit(s[3]) || !is_digit(s[4]) || cx_wordch(s[5]) || s[5] == '/') return 0;
    *a = parse_uint(s, 2); *b = parse_uint(s + 3, 2); return 1;
}
static G2P_NOINLINE int cx_date_num(g2p_out_t *o, const char *text, const char **pp) {
    const char *p = *pp, *q = p;
    if (!is_digit(*p) || (p > text && (cx_wordch(p[-1]) || cx_in("/._-", p[-1])))) return 0;
    int d[3], v[3], cnt = 0; char sep = 0;
    for (; cnt < 3; cnt++) {
        d[cnt] = cx_digits(q);
        if (!d[cnt] || d[cnt] > 4) return 0;
        v[cnt] = parse_uint(q, d[cnt]); q += d[cnt];
        if (!cnt) { if (*q != '-' && *q != '/' && *q != '.') return 0; sep = *q; }
        if (*q != sep) { cnt++; break; }
        if (cnt < 2) q++;
    }
    if (cnt < 2 || (sep == '.' ? (*q == '.' && is_digit(q[1])) : *q == sep) || cx_wordch(*q) || (*q == '.' && is_alpha(q[1]))) return 0;
    int m = 0, day = 0, yr = 0;
    if (sep != '.' && cnt == 3 && d[0] == 4 && d[1] == 2 && d[2] == 2 && (unsigned)(v[0] - 1000) < 2000u) { yr = v[0]; m = v[1]; day = v[2]; }
    else if (sep == '/' && cnt == 3 && d[0] <= 2 && d[1] <= 2 && d[2] == 4 && (unsigned)(v[2] - 1800) < 400u) {
        if (v[0] > 12) { day = v[0]; m = v[1]; yr = v[2]; } else if (v[1] > 12) { m = v[0]; day = v[1]; yr = v[2]; }
    } else if (sep == '.' && cnt == 3 && d[0] == 2 && d[1] == 2 && d[2] == 4 && (unsigned)(v[2] - 1800) < 400u &&
               !cx_find("A\xaa\xfd\x9c\xfe\x8d\x85\x91\x98\xae\x80\xbdrmw\x8e" "e.", cx_back(text, p), 0)) {
        if (v[1] > 12) { m = v[0]; day = v[1]; yr = v[2]; } else { day = v[0]; m = v[1]; yr = v[2]; }
    } else if (sep == '/' && cnt == 2 && d[0] == 2 && d[1] == 2) {
        int dp = cx_find(CX_DPREP, cx_back(text, p), 0), ra = 0, rb = 0, rng = 0;
        const char *r = q;
        dp = dp && dp != 'B';
        while (*r == ' ') r++;
        if (to_lower(r[0]) == 't' && to_lower(r[1]) == 'o' && r[2] == ' ') r += 3;
        else if (cx_dash(r)) { r += cx_dash(r); while (*r == ' ') r++; }
        else r = 0;
        if (r && cx_date_pair2(r, &ra, &rb)) rng = 1;
        if (!rng && p - text >= 6) {
            const char *b = p; while (b > text && b[-1] == ' ') b--;
            if (b >= text + 3 && to_lower(b[-2]) == 't' && to_lower(b[-1]) == 'o' && b[-3] == ' ') b -= 3;
            else if (b > text && b[-1] == '-') b--;
            else if (b >= text + 3 && (uint8_t)b[-3] == 0xE2 && (uint8_t)b[-2] == 0x80 && (uint8_t)b[-1] == 0x93) b -= 3;
            else b = 0;
            if (b) { while (b > text && b[-1] == ' ') b--; if (b >= text + 5 && cx_date_pair2(b - 5, &ra, &rb)) rng = 1; }
        }
        if (v[0] > 12 && (p[3] == '0' || dp || rng)) { day = v[0]; m = v[1]; }
        else if (v[1] > 12 && (p[0] == '0' || dp || rng)) { m = v[0]; day = v[1]; }
        else if (rng) {
            if (ra > 12 && rb >= 1 && rb <= 12) { day = v[0]; m = v[1]; }
            else if (rb > 12 && ra >= 1 && ra <= 12) { m = v[0]; day = v[1]; }
        }
    }
    if (m < 1 || m > 12 || day < 1 || day > (m == 2 ? 29 : 30 + ((0xAD5 >> (m - 1)) & 1))) return 0;
    if (m == 5) emit_word(o, "may");
    else {
        cx_bpe_t mb = { (const uint8_t *)CX_DATES, {0}, 0 }; char b[12]; int k = m > 5 ? m - 2 : m - 1, i;
        while ((char)cx_getc(&mb) != 'M') {}
        for (; ; k--) {
            char c; for (i = 0; (c = (char)cx_getc(&mb)) >= 'a'; ) if (i < 11) b[i++] = c;
            b[i] = 0; if (!k) { emit_word(o, b); break; }
        }
    }
    emit_number_0_99(o, day, 1);
    if (yr) emit_year(o, yr);
    *pp = q; return 1;
}

/* Detect and speak web addresses, mail addresses, filenames and paths. */
static G2P_NOINLINE int cx_addr(g2p_out_t *o, const char *text, const char **pp) {
    const char *p = *pp, *end = p;
    if (p > text && !is_space_ch(p[-1]) && !cx_in("([\"'<", p[-1])) return 0;
    while (*end && (cx_wordch(*end) || cx_in("./\\-_@:+~?=&%#", *end))) end++;
    while (end > p && cx_in(".:?=&", end[-1])) end--;
    if (end - p < 3) return 0;

    const char *at = 0, *ldot = 0, *lslash = 0, *hend = end, *hdot = 0;
    int ats = 0, slashes = 0;
    for (const char *q = p; q < end; q++) {
        char c = *q;
        if (hend == end && cx_in("/?:#", c)) hend = q;
        if (c == '@') { at = q; ats++; }
        else if (c == '.') { ldot = q; if (q < hend) hdot = q; }
        else if (c == '/') { lslash = q; slashes++; }
    }

    int ok = (end - hend > 3 && hend[0] == ':' && hend[1] == '/' && hend[2] == '/' && cx_list("Ahttp https ftp ws wss.", p, hend))
          || (ats == 1 && at > p && ldot && ldot > at + 1 && cx_list(CX_TLDS, ldot + 1, end))
          || (p[0] == '/' && (cx_wordch(p[1]) || p[1] == '.') && (p == text || p[-1] != '<') && *end != '>')
          || ((p[0] == '~' || p[0] == '.') && (p[1] == '/' || (p[0] == '.' && p[1] == '.' && p[2] == '/' && end - p >= 4)))
          || (slashes >= 2 && is_alpha(*p))
          || (hdot && hdot > p + 1 && hdot[-1] != '.' && is_alpha(*p) && !is_upper(hdot[1]) && cx_list(CX_TLDS, hdot + 1, hend))
          || (ldot && ldot > p + 1 && (!lslash || ldot - lslash > 2) &&
              !(is_upper(ldot[1]) && !is_upper(ldot[2])) && cx_list(CX_EXTS, ldot + 1, end));
    if (!ok) return 0;

    for (const char *q = p; q < end; ) {
        if (is_alpha(*q)) {
            char w[32]; int wl = 0;
            while (q < end && is_alpha(*q)) { if (wl < 30) w[wl++] = to_lower(*q); q++; }
            w[wl] = 0;
            if (wl == 1 || cx_find(CX_ADDR_SPELL, w, 0)) emit_acronym(o, w, wl); else emit_word(o, w);
        } else if (is_digit(*q)) {
            int dl = cx_digits(q), val = dl <= 4 ? parse_uint(q, dl) : 0;
            if ((dl > 1 && q[0] == '0') || dl > 4) emit_digits_individually(o, q, dl);
            else if (dl == 4 && (unsigned)(val - 1900) < 200u) emit_year(o, val);
            else emit_number_0_9999(o, val, 0);
            q += dl;
        } else cx_say(o, CX_ADDR_SYM, q++, 1, 0);
    }
    *pp = end; return 1;
}

/* Math/comparison operators and Unicode vulgar fractions. */
static G2P_NOINLINE int cx_ops(g2p_out_t *o, const char *text, const char **pp) {
    static const uint8_t UOP[7][3] ESP_G2P_PROGMEM = {
        {0xC2,0xB1,0}, {0xC3,0x97,0}, {0xC3,0xB7,0},
        {0xE2,0x88,0x92}, {0xE2,0x89,0xA0}, {0xE2,0x89,0xA4}, {0xE2,0x89,0xA5}
    };
    static const char OPS[] ESP_G2P_PROGMEM =
        "plus or minus\0times\0divided by\0minus\0not equal to\0less than\0greater than";
    const char *p = *pp;
    uint8_t b0 = (uint8_t)p[0], b1 = (uint8_t)p[1];
    int op = -1, adv = 0, oreq = 0;
    if (*p == '=') { emit_word(o, "equals"); *pp = p + 1 + (p[1] == '='); return 1; }
    for (int k = 0; k < 7; k++) {
        uint8_t u2 = ESP_G2P_READ_U8(&UOP[k][2]);
        if (b0 == ESP_G2P_READ_U8(&UOP[k][0]) && b1 == ESP_G2P_READ_U8(&UOP[k][1]) && (!u2 || (uint8_t)p[2] == u2)) {
            op = k; adv = u2 ? 3 : 2; oreq = k >= 5; break;
        }
    }
    if (op < 0) {
        if (*p == '>' && p[1] == '=' && (p == text || !cx_in("<=", p[-1]))) { op = 6; oreq = 1; adv = 2; }
        else if (*p == '<' && p[1] == '=' && p[2] != '>') { op = 5; oreq = 1; adv = 2; }
        else if (*p == '!' && p[1] == '=' && p > text && (is_space_ch(p[-1]) || cx_wordch(p[-1]))) { op = 4; adv = 2; }
        else if (*p == '<' || *p == '>') {
            const char *l = p, *r = p + 1;
            int lt = (*p == '<');
            if (cx_in("-=", lt ? p[1] : p > text ? p[-1] : 0)) return 0;
            if (lt) { while (cx_wordch(*r) || cx_in("/_-", *r)) r++; if (r > p + 1 && *r == '>') return 0; r = p + 1; }
            else { const char *t = p; while (t > text && (cx_wordch(t[-1]) || cx_in("/_-", t[-1]))) t--; if (t > text && t[-1] == '<' && t < p) return 0; }
            while (l > text && is_space_ch(l[-1])) l--;
            while (is_space_ch(*r)) r++;
            if (is_digit(*r) || (cx_in("-+$", *r) && is_digit(r[1]))) {
                op = 5 + !lt; adv = 1;
            } else if (l > text && (cx_wordch(l[-1]) || cx_in(")%", l[-1])) && is_alpha(*r)) {
                const char *lw = cx_back(text, l);
                int single = (is_alpha(l[-1]) && (l - lw == 1)) || !cx_wordch(r[1]);
                if (single || cx_find(CX_MCUE, lw, 0) || cx_find(CX_MCUE, r, 0)) { op = 5 + !lt; adv = 1; }
            }
        } else if (*p == '-' && p > text + 1 && p[-1] == ' ' && p[1] == ' ' && is_digit(p[-2]) && is_digit(p[2])) {
            for (const char *s = p + 2; *s && !cx_in(".?!", *s); s++) if (*s == '=') { op = 3; adv = 1; break; }
        }
    }
    if (op >= 0) {
        const char *s = OPS;
        while (op--) { while (ESP_G2P_READ_U8(s++)) {} }
        cx_emit_phrase(o, s);
        if (oreq) cx_emit_phrase(o, "or equal to");
        *pp = p + adv; return 1;
    }
    int fi = (b0 == 0xC2u && (unsigned)(b1 - 0xBCu) < 3u) ? (int)(b1 - 0xBCu)
           : (b0 == 0xE2u && b1 == 0x85u && (unsigned)((uint8_t)p[2] - 0x93u) < 12u) ? (3 + (int)((uint8_t)p[2] - 0x93u)) : -1;
    if (fi >= 0) {
        static const uint8_t FR[15] ESP_G2P_PROGMEM = {
            0x14,0x12,0x34,0x13,0x23,0x15,0x25,0x35,0x45,0x16,0x56,0x18,0x38,0x58,0x78
        };
        uint8_t f = ESP_G2P_READ_U8(&FR[fi]);
        cx_emit_frac(o, f >> 4, f & 15, 1, p > text && is_digit(p[-1]));
        *pp = p + (fi < 3 ? 2 : 3); return 1;
    }
    return 0;
}
#endif

/* Ratios (16:9, 1:25,000, 1:2:3, aspect ratio 16:10), leaving clock times H:MM and H:MM:SS alone. */
static G2P_NOINLINE int cx_ratio(g2p_out_t *o, const char *text, const char **pp) {
    const char *p = *pp, *q = p;
    if (!is_digit(*p) || (p > text && (is_alpha(p[-1]) || p[-1] == ':' || p[-1] == '.'))) return 0;
    int v[3], cnt = 0, z2 = 0, clk = 1;
    for (; cnt < 3; cnt++) {
        if (cnt == 1) z2 = (*q == '0');
        int d = cx_digits(q), tot = d, val;
        if (!d || d > 9) return 0;
        val = parse_uint(q, d); q += d;
        while (d <= 3 && tot <= 6 && *q == ',' && cx_digits(q + 1) == 3) { val = val * 1000 + parse_uint(q + 1, 3); q += 4; tot += 3; clk = 0; }
        if (cnt && (d != 2 || val > 59)) clk = 0;                         /* 45:30 or 105:20 on a timer is not a ratio */
        v[cnt] = val;
        if (*q != ':' || !is_digit(q[1])) { cnt++; break; }
        if (cnt < 2) q++;
    }
    if (cnt < 2 || *q == ':' || (cx_is_hex(*q) && !is_digit(*q))) return 0;
    if (clk) {
        char q0 = to_lower(q[0]);
        if (cnt == 3 || z2 || ((q0 == 'a' || q0 == 'p') && to_lower(q[1 + (q[1] == '.')]) == 'm') ||
            cx_find(CX_DPREP, cx_back(text, p), 0) >= 'B') return 0;
        static const char RCUE[] ESP_G2P_PROGMEM = "A\x96\xc7\x8cs\xa0l\x80\xf7" "d\x82\xaepe\xc8\xe3\xf8" "d\x8du\x81\x94\xc1\xd8\xf9\x8e z\xc9\x9bsp\x97t.";
        int cue = 0; const char *w = p;
        for (int k = 0; k < 5 && !cue; k++) {
            const char *t = k ? (w = cx_back(text, w)) : (q + (*q == ' '));
            if (k && !*t) break;
            if (*t) cue = cx_find(RCUE, t, 1);
#ifndef KT_CHIP
            if (k == 1 && v[0] > 23 && cx_find("Ascore.", t, 0)) cue = 1;     /* "Score 45:30" */
#endif
        }
        if (!cue) return 0;
    }
    for (int k = 0; k < cnt; k++) { if (k) emit_word(o, "to"); cx_count(o, v[k]); }
    *pp = q; return 1;
}

/* Phone and part numbers, digit by digit with a short pause between the groups. */
static G2P_NOINLINE int cx_phone(g2p_out_t *o, const char *text, const char **pp) {
    const char *p = *pp, *q = p, *r;
    int plus = *p == '+', sig = 0, n = 0, tot = 0, hy = 0, big = 0, yr = 0, ok = 0, i, d;
    if (p > text && (cx_wordch(p[-1]) || p[-1] == '-' || p[-1] == '.')) return 0;
    if (plus) q++;
    do {
        r = q;
        while (*q == ' ' || *q == '-' || *q == '(' || *q == ')' || (*q == '.' && is_digit(q[1]))) q++;
        d = cx_digits(q);
        if (!d || (n && q == r) || q - r > 3 || d > 15 || ((q[d] == ':' || q[d] == '/' || q[d] == ',') && is_digit(q[d + 1]))) break;
        if (n) { if (r[0] == '-' && q == r + 1) hy++; else if (hy > 1 && !plus) break; }
        sig = (sig & 0xFFF) << 4 | d; tot += d; n++; big += d > 2; yr |= d == 4;
        r = q += d;
        if ((sig & 0xFFF) == 0x334 && (*q != '-' || !is_digit(q[1]))) ok = n == 3 || plus || (n == 4 && sig == 0x1334);
        if (sig == 0x34 && hy && *p > '1' && *q != '-' && (q[-1] != '0' || q[-2] != '0')) ok = 1;
    } while (!ok && tot < 13);
    if (!ok) {
        q = r;
        ok = n == 1 ? tot > 9 : plus ? tot > 7 : *p == '0' ? tot > 8 && is_digit(p[2])
           : big && hy > 1 && hy == n - 1 && (n > 3 || big > 1 || !yr);
        if (!ok) return 0;
    }
    if (plus) emit_word(o, "plus");
    for (r = p; r < q; r++) {
        if (!is_digit(*r)) continue;
        d = cx_digits(r);
        for (i = d; i--; r++) {
            emit_num_word(o, *r - '0', 0);
            if (i ? d > 6 && (i == 4 || (d > 8 && (i == 7 || i == 10))) : r + 1 < q) out_punct(o, ESP_PH_COMMA);
        }
        r--;
    }
    *pp = q; return 1;
}

/* World War II, Chapter IV, Henry VIII, Robert Kennedy IV, the XIX century. */
static G2P_NOINLINE int cx_roman(g2p_out_t *o, const char *text, const char *p, int n) {
    static const char R[7][2] ESP_G2P_PROGMEM = { {'L',0}, {'X','L'}, {'X',0}, {'I','X'}, {'V',0}, {'I','V'}, {'I',0} };
    static const uint8_t V[7] ESP_G2P_PROGMEM = { 50, 40, 10, 9, 5, 4, 1 };
    const char *b = cx_back(text, p);
    int v = 0, i = 0, k, r, cent, cue;
    for (k = 0; k < 7; k++) {
        const int len = 1 + (k & 1);
        for (r = k == 2 || k == 6 ? 3 : 1; r-- && i + len <= n && p[i] == (char)ESP_G2P_READ_U8(&R[k][0]) && (len < 2 || p[i + 1] == (char)ESP_G2P_READ_U8(&R[k][1])); i += len)
            v += ESP_G2P_READ_U8(&V[k]);
    }
    if (!v || i < n || !*b) return 0;
    cent = n > 1 && p[n] == ' ' && cx_find("Acentur.", p + n + 1, 1);
    cue = cx_find(CX_ROMAN, b, 0);
    if (cue == 'K' && (!is_upper(*b) || (v == 1 && !cx_find("Ak\xd9que\x9f\xe0p\x80" "em\xe1\xc2ts\x8e cz\x8e.", cx_back(text, b), 0)))) cue = 0;
    int cap_b = is_upper(*b) && !is_upper(b[1]) && !cx_find(CX_WORDS, b, 0);
#ifndef KT_CHIP
    if (!cue && !cent && v == 4 && cap_b) {
        const char *b2 = cx_back(text, b);
        if (is_upper(*b2) && !is_upper(b2[1]) && !cx_find(CX_WORDS, b2, 0)) cue = 'K';
    }
#endif
    if (!cent && (v == 1 ? cue != 'K' && (cue != 'A' || !is_upper(*b)) : !cue && (n < 2 || v == 4 || v == 40 || !cap_b))) return 0;
    if (cue == 'K' && !cent) {
        out_begin_word(o); out_push(o, ESP_PH_DH);
        out_push(o, v == 8 || v == 11 || v == 18 || v / 10 == 8 ? ESP_PH_IH : ESP_PH_SCHWA);
    }
    emit_number_0_99(o, v, cent || cue == 'K');
    return 1;
}

/* Try at *pp; when something was said, move *pp on and return 1. */
static G2P_NOINLINE int cx_norm(g2p_out_t *o, const char *text, const char **pp) {
    const char *p = *pp, *q, *cur = 0, *cpfx = 0;
    int n, i, num;
    char name[12], next[12];
    long v = 0;
    if (*p == '#' && is_digit(p[1])) { emit_word(o, "number"); *pp = p + 1; return 1; }
#ifndef KT_CHIP
    if (cx_addr(o, text, pp) || cx_net(o, text, pp) || cx_date_num(o, text, pp) || cx_ops(o, text, pp)) return 1;
#else
    if (cx_net(o, text, pp)) return 1;
#endif
    if ((*p == '+' || *p == '(' || is_digit(*p)) && cx_phone(o, text, pp)) return 1;
    if (cx_ratio(o, text, pp)) return 1;

    /* 12,500   10000   $5   $1,299.99   $2.5 million   US$4.2 million   £20   €15   ¥500   ₹250 */
    q = p;
#ifndef KT_CHIP
    if (is_upper(p[0]) && is_upper(p[1]) && p[2] == '$' && is_digit(p[3]) && cx_find("Aus ca au nz hk.", p, 0)) {
        cur = "dollars"; cpfx = p; q += 3;
    } else
#endif
    if (*q == '$') { cur = "dollars"; q++; }
    else if ((uint8_t)q[0] == 0xC2u && ((uint8_t)q[1] == 0xA3u || (uint8_t)q[1] == 0xA5u)) { cur = (uint8_t)q[1] == 0xA3u ? "pounds" : "yen"; q += 2; }
    else if ((uint8_t)q[0] == 0xE2u && (uint8_t)q[1] == 0x82u && ((uint8_t)q[2] == 0xACu || (uint8_t)q[2] == 0xB9u)) { cur = (uint8_t)q[2] == 0xACu ? "euros" : "rupees"; q += 3; }
    n = cx_digits(q);
    if (n && n < 10) {
        const char *r;
        const int glued = p > text && (is_alpha(p[-1]) || (p[-1] == '-' && p > text + 1 && is_upper(p[-2])));
        if (!cur && *p == '0' && n > 1 && !((q[n] == ':' || q[n] == '/' || q[n] == '.') && is_digit(q[n + 1])) && !cx_dash(q + n) && (glued || !cx_dash(p - (p > text))) &&
            (n > 2 || glued || cx_find(CX_LABEL, cx_back(text, p), 0))) {
            emit_digits_individually(o, p, n); *pp = p + n; return 1;
        }
        if (!cur && *p == '1' && (n == 3 || n == 4) && q[n] == 's' && !is_alpha(q[n + 1]) && parse_uint(p, n) % 100 == 0 && p[1] == '0') {
            emit_word(o, n == 3 ? "hundreds" : "thousands"); *pp = p + n + 1; return 1;
        }
        for (r = p + n; !cur && is_upper(*r); ) r++;
        if (!cur && (n == 3 || n == 4) && *p != '0' && parse_uint(p, n) % 1000 && (glued || (r > p + n && is_digit(*r)) || (p[n] == 'p' && !is_alpha(p[n + 1])))) {
            emit_year(o, parse_uint(p, n)); *pp = p + n; return 1;
        }
        for (i = 0; i < n; i++) v = v * 10 + (*q++ - '0');
        for (i = n > 3; n < 7 && !i && *q == ',' && cx_digits(q + 1) == 3; q += 4, n += 3) v = v * 1000 + parse_uint(q + 1, 3);
        i = *q == '.' ? cx_digits(q + 1) : 0;
        r = i ? q + 1 + i : q;
        int big_k = 0, big_skip = 0;
        if (cur && *r == ' ') {
            num = cx_find("Mm\xd6\x9c" "Bb\xd6\x9cTtr\xd6\x8a.", r + 1, 0);
            if (num) { big_k = num == 'M' ? 2 : num == 'B' ? 3 : 4; big_skip = num == 'T' ? 9 : 8; }
        } else if (cur && *r && !cx_wordch(r[1])) {
            big_k = (*r == 'k' || *r == 'K') ? 1 : *r == 'M' ? 2 : *r == 'B' ? 3 : *r == 'T' ? 4 : 0;
            if (big_k) r++;
        }
        if (cur && *q == 's' && !is_alpha(q[1])) {
            cx_count(o, v); o->len = append_plural_s(o->buf, o->len, o->cap); *pp = q + 1; return 1;
        }
        num = q - p > n || (n > 4 && q[-1] == '0' && q[-2] == '0');
        if (cur || num) {
            cx_count(o, v);
            if (r != q && (!cur || big_k || i != 2) && i) { emit_word(o, "point"); emit_digits_individually(o, q + 1, i); i = 0; }
            if (big_k) {
                emit_word(o, big_k == 1 ? "thousand" : big_k == 2 ? "million" : big_k == 3 ? "billion" : "trillion");
                r += big_skip;
            }
            if (cur) {
#ifndef KT_CHIP
                if (cpfx) {
                    if (*cpfx == 'U') emit_acronym(o, "US", 2);
                    else cx_say(o, "CA=\xa0na\xb9" "a\x84" "AU=au\xa6\x96\x97" "a\x84NZ=new_zeal\xab\x85HK=h\x8ag_k\x8a\xb4", cpfx, 2, 0);
                }
#else
                (void)cpfx;
#endif
                char one[10]; int ol = 0;
                while ((one[ol] = (char)ESP_G2P_READ_U8(cur + ol)) != 0) ol++;
                if (*cur != 'y' && v == 1 && !big_k) one[ol - 1] = 0;
                emit_word(o, one);
                if (r != q && i == 2 && !big_k && (num = parse_uint(q + 1, 2)) > 0) {
                    emit_word(o, "and"); emit_number_0_99(o, num, 0);
                    emit_word(o, *cur == 'p' ? (num == 1 ? "penny" : "pence") : (num == 1 ? "cent" : "cents"));
                }
            }
            *pp = r; return 1;
        }
        return 0;
    }

    for (q = p; q > text && q[-1] == ' '; ) q--;
    num = q > text && is_digit(q[-1]);
    for (n = 0; is_alpha(p[n]); ) n++;
    if (n && (word_letter(p + n) || combining_mark(p + n))) return 0;
    if (num) {
        const char *s = q;
        while (s > text && is_digit(s[-1])) s--;
        i = (int)(q - s);
        int sing = (i == 1 && *s == '1');
        if ((uint8_t)p[0] == 0xC2u && (uint8_t)p[1] == 0xA2u) { emit_word(o, sing ? "cent" : "cents"); *pp = p + 2; return 1; }
        if (((uint8_t)p[0] == 0xCEu && (uint8_t)p[1] == 0xA9u) || ((uint8_t)p[0] == 0xE2u && (uint8_t)p[1] == 0x84u && (uint8_t)p[2] == 0xA6u)) {
            emit_word(o, "ohm"); if (!sing) o->len = append_plural_s(o->buf, o->len, o->cap);
            *pp = p + ((uint8_t)p[0] == 0xCEu ? 2 : 3); return 1;
        }
        if ((num = cx_dash(p)) != 0 && s[-(s > text)] != '-' && (uint8_t)s[-(s > text)] != 0x93 && !is_alpha(s[-(s > text)])) {
            int b = cx_digits(p + num);
            if (b && (b == i || (i <= 3 && b <= 3) || (i == 3 && b == 4)) && b < 5 && p[num + b] != '-'
#ifndef KT_CHIP
                && !(is_upper(p[num + b]) && is_upper(p[num + b + 1]) && !cx_find(   /* 10-20kg is a range, a Boeing 747-400ER is not */
                    "Akb mb gb tb hz khz mhz ghz kv mv kw mw gw kwh ma mah ah vac vdc ac dc db mm cm km ml kg mg lb lbs oz ft mph rpm psi am pm.", p + num + b, 0))
#endif
                ) { emit_word(o, "to"); *pp = p + num; return 1; }
        }
        num = 1;
#ifndef KT_CHIP
        if (*p == '/' && i < 4 && *s != '0' && (s == text || (s[-1] != '/' && !(s[-1] == '.' && s > text + 1 && is_digit(s[-2])))) && is_digit(p[1]) && p[1] != '0') {
            static const char COUNT[] ESP_G2P_PROGMEM = "Apage step part slide lap round question item file chapter disc disk attempt task lesson player track layer stage photo screen test day week score scored rated rating.";
            static const char PLACE[] ESP_G2P_PROGMEM = "Alevel match channel bus route room team box try set house unit apartment apt suite flat bay gate pin port slot seat row.";
            static const char MEAS[] ESP_G2P_PROGMEM = "Ainch cup mile pound ounce teaspoon tablespoon tsp tbsp pint quart gallon yard foot feet meter second minute hour in.";
            static const char SUFFIX[] ESP_G2P_PROGMEM = "And rd th st rds ths.";
            const int dl = cx_digits(p + 1), fn = parse_uint(s, i), fd = dl < 4 ? parse_uint(p + 1, dl) : 0;
            const char *e = p + 1 + dl, *b = cx_back(text, s), *w = e + (*e == ' ' || *e == '-');
            const int meas = cx_find(MEAS, w, 1), of = cx_find("Aof full.", w, 0);
            if (fd && fn <= fd && *e != '/' && !is_alpha(*e) && !(*e == '.' && is_digit(e[1])) && !meas && !of) {
                int k = 0;
                if (cx_find(COUNT, b, 0)) k = 1;                         /* Page 1/10, Step 2/5, Score 4/5 */
                else if (*e == ' ' && i == 1 && (fd == 5 || fd == 10)) { /* 4/5 stars, 9/10 doctors */
                    while (is_alpha(w[k])) k++;
                    k = k > 3 && fn > 1 && w[k - 1] == 's' && w[k - 2] != 's' && !is_upper(*w) && !cx_find(CX_WORDS, w, 0);
                }
                if (k) { emit_word(o, "of"); cx_count(o, fd); *pp = e; return 1; }
            }
            if (i == 1 && dl < 3 && *e != '/') {
                int ok = fd > 1 && fd < 5, sfx = !is_upper(*e) && cx_find(SUFFIX, e, 0);
                if (!ok && fn < fd && (fd == 5 || fd == 6 || fd == 8 || fd == 10 || fd == 16 || fd == 32 || fd == 64) && !is_upper(*e)) {
                    const int dp = cx_find(CX_DPREP, b, 0);              /* "due 5/8" is a date, "cut it to 5/8 inch" is not */
                    ok = meas || of || (dp != 'A' && dp != 'C' && !cx_find(PLACE, b, 0));
                }
                if (ok && fn > 1 && cx_find("Atime beat signature.", w, 0)) { emit_number_0_99(o, fd, 0); *pp = e; return 1; }     /* 6/8 time */
                if (ok) {
                    cx_emit_frac(o, fn, fd, 0, 0);
                    if (sfx) while (is_alpha(*e)) e++;                   /* 2/3rds */
                    else if (*e == 'i' && e[1] == 'n' && !is_alpha(e[2])) { emit_word(o, "inch"); e += 2; }      /* a 3/4in pipe */
                    *pp = e; return 1;
                }
            }
        }
#else
        if (*p == '/' && i == 1 && (unsigned)(p[1] - '2') < 3u && (unsigned)(p[2] - '/') > 10u && s[-(s > text)] != '/') {      /* 1/2, 2/3, 3/4; not 1/2/3 */
            cx_say(o, "2=half 3=\x8bir\x85" "4=qu\x8et\x93 ", p + 1, 1, *s != '1'); *pp = p + 2; return 1;
        }
#endif
        if (p == q && *p == 's' && n == 1) {
            const char *w = p + 1 + (p[1] == ' ');
            cur = "Af\xc2wa\xfa" "e\xaa\x86" "aft\x93\xfb\xe4\x84i\x84h\xca\x85\xcb\xfc\xe5" "B\xc7m\x93\x98" "f\x81\x91ma\x90\xd9" "c\xaftd\xa5\x84\x8b\x99.";
            v = cx_find(cur, w, 0) == 'B' || (cx_find(cur, cx_back(text, s), 0) && (!is_alpha(*w) || cx_find(CX_WORDS, w, 0)));
            if (i > 3) v = 0;
            if (s > text && s[-1] == '.') v = 1;
            if (!v && (i > 1 ? q[-1] == '0' || i > 2 : !is_upper(cx_back(text, s)[0]) && !is_upper(cx_back(text, s)[*cx_back(text, s) != 0]))) {
                o->len = append_plural_s(o->buf, o->len, o->cap); *pp = p + 1; return 1;
            }
            num = v || i > 1;
        }
        if (n <= 2 && (*p == 'a' || *p == 'p')) {
            const char *e = p + 1;
            if (*e == '.') e++;
            if (*e == 'm' && !is_alpha(e[1])) {
                emit_acronym(o, *p == 'a' ? "AM" : "PM", 2);
                e++; if (*e == '.' && e[-2] == '.' && (cx_inside(e) || cx_date(e + (e[1] ? 2 : 0), name))) e++;
                *pp = e; return 1;
            }
        }
        if (n && num) {
            int plural = (!sing || (s > text && !is_space_ch(s[-1]))) && !cx_find("Aa an.", cx_back(text, s), 0);
            int sup = (n <= 2 && (uint8_t)p[n] == 0xC2u && ((uint8_t)p[n + 1] == 0xB2u || (uint8_t)p[n + 1] == 0xB3u)) ? ((uint8_t)p[n + 1] - 0xB0u) : 0;
            if (n == 2 && p[0] == 'f' && p[1] == 't' && !plural && !sup) { emit_word(o, "foot"); *pp = p + 2; return 1; }
            if (sup) emit_word(o, sup == 2 ? "square" : "cubic");
            {
                int said = cx_say(o, CX_UNITS, p, n, plural);
                if (!said && n > 2 && p[n - 1] == 's') said = cx_say(o, CX_UNITS, p, n - 1, plural);
                if (said) {
                    p += n + (sup ? 2 : 0);
                    if (p[0] == '/' && (p[1] == 'h' || p[1] == 's') && !is_alpha(p[2])) { emit_word(o, "per"); emit_word(o, p[1] == 'h' ? "hour" : "second"); p += 2; }
                    else if (*p == '.' && cx_inside(p)) p++;
                    *pp = p; return 1;
                }
            }
        }
    }
    if (num && *p == 'x' && (is_digit(p[1]) || (p[1] == ' ' && is_digit(p[2])))) { emit_word(o, "by"); *pp = p + 1; return 1; }
    if (!n || (p > text && p[-1] == '\'')) return 0;
    q = p + n;
    if (cx_roman(o, text, p, n)) {
        i = *q == '\'' ? 1 : (uint8_t)q[0] == 0xE2 && (uint8_t)q[1] == 0x80 && (uint8_t)q[2] == 0x99 ? 3 : 0;
        if (i && q[i] == 's' && !is_alpha(q[i + 1])) { o->len = append_plural_s(o->buf, o->len, o->cap); q += i + 1; }
        *pp = q; return 1;
    }
    if (n == 2 && (*q == '.' || *p == 'S') && to_lower(*p) == 's' && p[1] == 't') {
        const char *r = cx_back(text, p);
        i = cx_next(q + (*q == '-'));
        if (i == 1 && q[1] && !is_alpha(q[1 + (*q == '.' && q[1] == ' ') + 1])) i = 0;
        if (i == 1 && (!is_digit(*r) || is_alpha(r[cx_digits(r)]))) while (is_upper(*r)) r = cx_back(text, r);
        else r = "";
        emit_word(o, i == 1 && !is_digit(*r) ? "saint" : "street");
        *pp = q + (*q == '.' && i != 2); return 1;
    }
    if (n < 6 && (v = cx_date(p, name)) != 0 && (v != 'M' || num || (cx_inside(q) && (*q == '.' || (*q == ' ' && is_digit(q[1])))))) {
        const char *e = q;
        i = cx_find(CX_WORDS, cx_back(text, p), 0);
        while (*e && (*e < '0' || cx_dash(e)) && (uint8_t)*e != 0xC2) e += cx_dash(e) ? cx_dash(e) : 1;
        if (v != 'A' || (i != K_THE && (is_digit(*e) || cx_date(e, next) || (*q == '.' && cx_inside(q)) || i == K_IN || i == K_AND || i == K_TO))) {
            for (;;) {
                emit_word(o, name);
                if (*q == '.' && cx_next(q) != 2) q++;
                for (e = q; *e == ' '; ) e++;
                if ((i = cx_dash(e)) == 0) break;
                for (e += i; *e == ' '; ) e++;
                if (!cx_date(e, name)) break;
                emit_word(o, "to");
                for (q = e; is_alpha(*q); ) q++;
            }
            *pp = q; return 1;
        }
    }
#ifndef KT_CHIP
    if (n <= 3 && ((i = cx_find("Ano Bext.", p, 0)) == 'A' ? (*q == '.' && q[1] != '.') : (i == 'B' && ((*q == '.' && q[1] != '.') || *q == ' ')))) {
        const char *d = q + (*q == '.');
        while (*d == ' ') d++;
        if (i == 'A' && is_digit(*d) && cx_find("Ais was said say says answer or.", cx_back(text, p), 0)) {
            const char *w = d + cx_digits(d);                            /* "The answer is no. 3 tries left.", but "You are no. 3 in line." */
            if (*w == ' ' && is_alpha(*++w)) {
                int k = 0;
                while (is_alpha(w[k])) k++;
                if (k > 3 && w[k - 1] == 's' && w[k - 2] != 's' && !is_upper(*w)) i = 0;
            }
        }
        if (i && is_digit(*d)) { emit_word(o, i == 'A' ? "number" : "extension"); *pp = q + (*q == '.'); return 1; }
    }
#else
    if (n <= 3 && cx_inside(q) && (i = cx_find("An\x8c" "Bext.", p, 0)) != 0) {       /* No. 5, ext 204; not "no. 3 tries left" */
        const char *d = q;
        while (*d == '.' || *d == ' ') d++;
        if (d - q < 3 && is_digit(*d) && (i == 'B' || (*q == '.' && *p == 'N' && p[1] == 'o'))) { emit_word(o, i == 'A' ? "number" : "extension"); *pp = d; return 1; }
    }
#endif
    if (n == 1 && (*q != '\'' || !word_letter(q + 1))) {
        char b[8];
        int lab, say = is_upper(*p);
        lab = cx_find(CX_LABEL, cx_back(text, p), 0);
        for (b[0] = *p, i = 1; i < 7 && *q == '.'; q = cur + 1) {
            cur = q + 1;
            if (*cur == ' ' && is_upper(cur[1]) && cur[2] == '.' && !lab) cur++;
            if (!is_alpha(*cur) || is_alpha(cur[1])) break;
            b[i++] = *cur;
        }
        if (*p == 'I') say = *q == '.' && cx_next(q) == 1;
        if (*p == 'A') {
            const char *r = cx_back(text, p);
            const int k = *r && r > text && (uint8_t)r[-1] == 0x99 ? 0 : cx_find(CX_WORDS, r, 0);
            say = lab || k == K_THE || (p > text && p[-1] == '-' && *q == '-' && !is_digit(q[1]) ? 0 : (is_upper(*r) && !k && *q && (is_digit(q[1]) || (is_alpha(q[1]) && !is_upper(q[1])))) || (*q != ' ' && (uint8_t)*q < 128) || (cx_find("Ato and or.", q + 1, 0) && q[3] != '-'));
        }
        if (to_lower(*p) != 'i' && (is_digit(*q) || (p > text && is_digit(p[-1])))) say = 1;
        if (i > 1 || say) {
            emit_acronym(o, b, i);
            *pp = q + (*q == '.' && (cx_inside(q) || is_alpha(q[1]) || ((!lab || i > 1) && cx_next(q) == 1))); return 1;
        }
    }
    if ((n == 2 || (n == 3 && !(is_vowel_ch(p[1]) && !is_vowel_ch(*p) && !is_vowel_ch(p[2])))) && is_upper(*p) && is_upper(p[1]) && is_upper(q[-1]) &&
        (is_digit(q[*q == '-']) || (p > text && is_digit(p[-1])))) {
        emit_acronym(o, p, n); *pp = q; return 1;
    }
    return 0;
}
