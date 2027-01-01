/*
 * English text to phonemes for the Kanti voices (no static working RAM)
 *
 * Pure C99, zero heap allocation, zero mutable static globals, PROGMEM-ready.
 * Pipeline:
 *   1. Streaming text normalizer (numbers 0..9999, years, decimals, times,
 *      percentages, currency, ordinals, abbreviations, acronyms, contractions).
 *   2. Words (g2p_words.h): a packed dictionary, regular endings, and spelling rules learned from CMUdict. No entry comes from
 *      another speech program.
 *   3. Words with two pronunciations (g2p_ctx.h), numbers, units, abbreviations and Roman numerals (g2p_norm.h).
 *   4. Per-token prosody flag pass (is_question, is_excl, is_punct, dist_to_punct).
 */

#include "g2p.h"

#include <string.h>
#include "g2p_ctx_data.h"

/* Keep local calls within reach of Xtensa's direct call instruction even
 * when IDF uses -mlongcalls -ffunction-sections. Leave debug APIs separate
 * so the linker can still discard them and the IPA display vocabulary. */
#if defined(KT_CHIP) && defined(__XTENSA__) && defined(__GNUC__)
  #define G2P_TEXT __attribute__((section(".text.kt_g2p")))
#else
  #define G2P_TEXT
#endif
#if defined(__GNUC__) || defined(__clang__)
  #define G2P_NOINLINE G2P_TEXT __attribute__((noinline))
#else
  #define G2P_NOINLINE
#endif
/* Small helpers that the chip build keeps as one copy each. The same code, 345 bytes less flash on an ESP32-S3. */
#ifdef KT_CHIP
  #define G2P_ONCE G2P_NOINLINE
#else
  #define G2P_ONCE
#endif

/* -------------------------------------------------------------------------
 * Compact PROGMEM Helper Tables (UTF-8 vocab, letter names, number words)
 * ------------------------------------------------------------------------- */

/* Compact packed UTF-8 representation for debugging (NUL-separated) */
static const char G2P_VOCAB_UTF8[] ESP_G2P_PROGMEM =
    "\0 \0!\0\"\0,\0.\0:\0;\0?\0"
    "a\0b\0d\0e\0f\0h\0i\0j\0k\0l\0m\0n\0o\0p\0s\0t\0u\0v\0w\0z\0"
    "\xC3\xA6\0\xC3\xB0\0\xC5\x8B\0\xC9\x90\0\xC9\x91\0\xC9\x94\0\xC9\x99\0\xC9\x9A\0"
    "\xC9\x9B\0\xC9\x9C\0\xC9\xA1\0\xC9\xAA\0\xC9\xB9\0\xC9\xBE\0\xCA\x83\0\xCA\x8A\0"
    "\xCA\x8C\0\xCA\x92\0\xCA\x94\0\xCB\x88\0\xCB\x8C\0\xCB\x90\0\xCE\xB8\0\xE1\xB5\xBB";

/* Spoken names of letters A-Z (packed stream; bit 0x80 marks the last phoneme of each letter). */
static const uint8_t G2P_LETTER_IPA[79] ESP_G2P_PROGMEM = {
    ESP_PH_E, ESP_PH_IH|128,                                                                        /* A */
    ESP_PH_B, ESP_PH_I, ESP_PH_LONG|128,                                                            /* B */
    ESP_PH_S, ESP_PH_I, ESP_PH_LONG|128,                                                            /* C */
    ESP_PH_D, ESP_PH_I, ESP_PH_LONG|128,                                                            /* D */
    ESP_PH_I, ESP_PH_LONG|128,                                                                      /* E */
    ESP_PH_EH, ESP_PH_F|128,                                                                        /* F */
    ESP_PH_D, ESP_PH_ZH, ESP_PH_I, ESP_PH_LONG|128,                                                 /* G */
    ESP_PH_E, ESP_PH_IH, ESP_PH_T, ESP_PH_SH|128,                                                   /* H */
    ESP_PH_A, ESP_PH_IH|128,                                                                        /* I */
    ESP_PH_D, ESP_PH_ZH, ESP_PH_E, ESP_PH_IH|128,                                                   /* J */
    ESP_PH_K, ESP_PH_E, ESP_PH_IH|128,                                                              /* K */
    ESP_PH_EH, ESP_PH_L|128,                                                                        /* L */
    ESP_PH_EH, ESP_PH_M|128,                                                                        /* M */
    ESP_PH_EH, ESP_PH_N|128,                                                                        /* N */
    ESP_PH_O, ESP_PH_UH|128,                                                                        /* O */
    ESP_PH_P, ESP_PH_I, ESP_PH_LONG|128,                                                            /* P */
    ESP_PH_K, ESP_PH_J, ESP_PH_U, ESP_PH_LONG|128,                                                  /* Q */
    ESP_PH_AA, ESP_PH_LONG, ESP_PH_R|128,                                                           /* R */
    ESP_PH_EH, ESP_PH_S|128,                                                                        /* S */
    ESP_PH_T, ESP_PH_I, ESP_PH_LONG|128,                                                            /* T */
    ESP_PH_J, ESP_PH_U, ESP_PH_LONG|128,                                                            /* U */
    ESP_PH_V, ESP_PH_I, ESP_PH_LONG|128,                                                            /* V */
    ESP_PH_D, ESP_PH_AH, ESP_PH_B, ESP_PH_SCHWA, ESP_PH_L, ESP_PH_J, ESP_PH_U, ESP_PH_LONG|128,     /* W */
    ESP_PH_EH, ESP_PH_K, ESP_PH_S|128,                                                              /* X */
    ESP_PH_W, ESP_PH_A, ESP_PH_IH|128,                                                              /* Y */
    ESP_PH_Z, ESP_PH_I, ESP_PH_LONG|128                                                             /* Z */
};

/* Packed number words: 0..19, tens 20..90 (20..27), irregular ordinals (28..32). */
static const char G2P_NUMS[] ESP_G2P_PROGMEM = "z\x83\x8c\x8a\x80tw\x8c\x8b\x91\x80" "f\xdc\xbdv\xbbi\xf8\x88v\x9f\xe9\xean\x90\x80\x89\x84" "e\x98v\x9ftwel\xeb\xe4r\xdd" "f\x87r\xdd\xbd" "f\xdd\xfdx\xdd\x88v\x99\xdd\xe9\xac\xddn\x90" "e\xddtw\x99\xde\xe4r\xde" "f\x92\xde\xbd" "f\xde\xfdx\xde\x88v\x99\xde\xe9\xac\xden\x90\xa3\x86\xbdr\xd8\xce\x85\xe4r\x85\xbd" "f\xectwelf\xec";

/* -------------------------------------------------------------------------
 * Small Pure-C Character Helpers (no <ctype.h> locale overhead)
 * ------------------------------------------------------------------------- */
static G2P_TEXT int is_alpha(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}
/* RLE-packed Latin-1 + Extended-A (192 chars, 75 B) and (full build) Latin Extended Additional (256 chars, 67 B). */
static const uint8_t G2P_LATIN[] ESP_G2P_PROGMEM = {
    165,65,67,162,69,162,73,68,78,163,79,46,79,162,85,89,84,115,165,97,99,162,101,162,105,
    100,110,163,111,46,111,162,117,121,116,121,161,128,162,130,160,131,163,132,162,134,160,135,164,136,
    137,138,107,163,139,161,141,110,141,162,142,161,145,162,146,161,147,164,148,150,152,89,161,153,115
#ifndef KT_CHIP
    ,128,161,129,130,163,131,163,132,133,134,163,135,160,136,161,138,162,139,161,140,162,141,162,142,160,
    143,162,145,163,146,162,147,163,148,160,149,163,150,160,151,152,161,153,104,116,119,121,97,161,115,
    83,100,170,128,166,132,160,136,170,142,165,148,162,152,139,149,152
#endif
};

static G2P_NOINLINE char word_letter(const char *p) {
    uint8_t b0 = (uint8_t)p[0];
    if (b0 < 0x80u) return is_alpha((char)b0) ? (char)b0 : 0;
    uint8_t b1 = (uint8_t)p[1];
    int idx = -1;
    if (b0 >= 0xC3u && b0 <= 0xC5u && ((b1 & 0xC0u) == 0x80u)) idx = (int)(((unsigned)(b0 - 0xC3u) << 6) | (b1 & 63u));
#ifndef KT_CHIP
    else if (b0 == 0xE1u && b1 >= 0xB8u && b1 <= 0xBBu && (((uint8_t)p[2] & 0xC0u) == 0x80u)) idx = 192 + (int)(((unsigned)(b1 - 0xB8u) << 6) | ((uint8_t)p[2] & 63u));
#endif
    if (idx >= 0) {
        const uint8_t *t = G2P_LATIN;
        for (;;) {
            uint8_t b = ESP_G2P_READ_U8(t++);
            int k = b >= 0xA0u ? (b & 31) + 2 : 1;
            if (b >= 0xA0u) b = ESP_G2P_READ_U8(t++);
            int span = (b & 0x80u) ? 2 * k : k;
            if (idx < span) return (b & 0x80u) ? (char)('A' + (b & 31) + ((idx & 1) ? 32 : 0)) : b == '.' ? 0 : (char)b;
            idx -= span;
        }
    }
#ifndef KT_CHIP
    if (b0 == 0xC6u) return b1 == 0xA0u ? 'O' : b1 == 0xA1u ? 'o' : b1 == 0xAFu ? 'U' : b1 == 0xB0u ? 'u' : 0;
    if (b0 == 0xC8u && (unsigned)(b1 - 0x98u) < 4u) return (char)(((b1 & 2u) ? 'T' : 'S') + ((b1 & 1u) ? 32 : 0));
#endif
    return 0;
}
#ifndef KT_CHIP
/* Optional second ASCII letter for Latin digraphs (AE, OE, sharp s, thorn, IJ). */
static G2P_NOINLINE char word_letter2(const char *p) {
    static const uint8_t DG[5][4] ESP_G2P_PROGMEM = {
        {0xC3,0x86,0xDF,'e'}, {0xC3,0x9F,0xFF,'s'}, {0xC3,0x9E,0xDF,'h'},
        {0xC5,0x92,0xFE,'e'}, {0xC4,0xB2,0xFE,'j'}
    };
    uint8_t b0 = (uint8_t)p[0], b1 = (uint8_t)p[1];
    for (int i = 0; i < 5; i++)
        if (b0 == ESP_G2P_READ_U8(&DG[i][0]) && (b1 & ESP_G2P_READ_U8(&DG[i][2])) == ESP_G2P_READ_U8(&DG[i][1]))
            return (char)ESP_G2P_READ_U8(&DG[i][3]);
    if (b0 == 0xE1u && b1 == 0xBAu && (uint8_t)p[2] == 0x9Eu) return 's';
    return 0;
}
#endif
static G2P_ONCE int combining_mark(const char *p) {
    /* U+0300..U+036F, as in i followed by a combining diaeresis. */
    uint8_t c = (uint8_t)*p;
    if (c != 0xcc && c != 0xcd) return 0;
    uint8_t b = (uint8_t)p[1];
    return b >= 0x80 && b <= (c == 0xcc ? 0xbf : 0xaf);
}
static G2P_TEXT const char *after_letter(const char *p) {
    uint8_t c = (uint8_t)*p;
    if (c < 0x80u) p += 1;
    else if (c < 0xE0u) p += p[1] ? 2 : 1;
    else p += (p[1] && p[2]) ? 3 : 1;
    while (combining_mark(p)) p += 2;
    return p;
}
static G2P_ONCE int is_upper(char c) {
    return (c >= 'A' && c <= 'Z');
}
static G2P_ONCE int is_digit(char c) {
    return (c >= '0' && c <= '9');
}
static G2P_TEXT char to_lower(char c) {
    return (c >= 'A' && c <= 'Z') ? (char)(c + ('a' - 'A')) : c;
}
static G2P_TEXT int is_vowel_ch(char c) {
    c = to_lower(c);
    return (c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u');
}
static G2P_TEXT int is_space_ch(char c) {
    return (c == ' ' || c == '\t' || c == '\r' || c == '\n');
}
static int is_punct_id(uint8_t id) {
    return (id == ESP_PH_COMMA || id == ESP_PH_DOT || id == ESP_PH_EXCL ||
            id == ESP_PH_QUEST || id == ESP_PH_COLON || id == ESP_PH_SEMI);
}

/* Output stream state (lives entirely on caller's stack: 16 bytes!) */
typedef struct {
    uint8_t *buf;
    int      len;
    int      cap;
    uint8_t  need_space;
} g2p_out_t;

static G2P_TEXT void out_push(g2p_out_t *o, uint8_t id) {
    if (o->len < o->cap) {
        o->buf[o->len++] = id;
    }
}

static G2P_NOINLINE void out_begin_word(g2p_out_t *o) {
    if (o->need_space && o->len > 1 && o->buf[o->len - 1] != ESP_PH_SPACE) {
        out_push(o, ESP_PH_SPACE);
    }
    o->need_space = 1;
}

static G2P_NOINLINE void out_punct(g2p_out_t *o, uint8_t punct_id) {
    /* Attach punctuation directly to preceding token (no leading space) */
    if (o->len > 1 && o->buf[o->len - 1] == ESP_PH_SPACE) {
        o->len--;
    }
    if (o->len > 1 && o->buf[o->len - 1] == punct_id) {
        /* Collapse repeated punctuation like "..." or "!!" */
        o->need_space = 1;
        return;
    }
    out_push(o, punct_id);
    o->need_space = 1;
}

/* Copy a PROGMEM C-string into a tiny stack buffer; return its length. */
static G2P_NOINLINE int read_progmem_str(const char *src, char *dst, size_t max_len) {
    size_t i = 0;
    while (i + 1 < max_len) {
        char c = (char)ESP_G2P_READ_U8(src + i);
        dst[i] = c;
        if (c == '\0') return (int)i;
        i++;
    }
    dst[i] = '\0';
    return (int)i;
}

/* -------------------------------------------------------------------------
 * 1. Phoneme pairs: a byte from 53 up in the table of g2p_ctx_data.h stands for two others
 * ------------------------------------------------------------------------- */

/* Append symbol sym to dst, with an explicit stack (no recursion). */
static G2P_TEXT int cx_expand(uint8_t sym, uint8_t *dst, int dst_len, int cap) {
    uint8_t stk[16];
    int sp = 0;
    stk[sp++] = sym;
    while (sp > 0) {
        uint8_t cur = stk[--sp];
        if (cur < ESP_PH_VOCAB_SIZE) {
            if (dst_len < cap) dst[dst_len++] = cur;
        } else {
            uint8_t idx = (uint8_t)(cur - ESP_PH_VOCAB_SIZE);
            if (idx < sizeof(CX_PAIRS) / 2 && sp + 2 <= 16) {
                /* Push right first so left is popped first */
                stk[sp++] = ESP_G2P_READ_U8(&CX_PAIRS[idx][1]);
                stk[sp++] = ESP_G2P_READ_U8(&CX_PAIRS[idx][0]);
            }
        }
    }
    return dst_len;
}


/* -------------------------------------------------------------------------
 * 2. Phonological Assimilation Helpers (for -s/-es, -ed, -ing, etc.)
 * ------------------------------------------------------------------------- */
static int is_sibilant_ph(uint8_t p) {
    return (p == ESP_PH_S || p == ESP_PH_Z || p == ESP_PH_SH || p == ESP_PH_ZH);
}
static G2P_NOINLINE int is_voiceless_ph(uint8_t p) {
    return (p == ESP_PH_P || p == ESP_PH_T || p == ESP_PH_K || p == ESP_PH_F ||
            p == ESP_PH_TH || p == ESP_PH_S || p == ESP_PH_SH);
}
static G2P_NOINLINE int is_vowel_ph(uint8_t p) {
    return (p == ESP_PH_A || p == ESP_PH_E || p == ESP_PH_I || p == ESP_PH_O ||
            p == ESP_PH_U || p == ESP_PH_AE || p == ESP_PH_TURN_A || p == ESP_PH_AA ||
            p == ESP_PH_AO || p == ESP_PH_SCHWA || p == ESP_PH_ER || p == ESP_PH_EH ||
            p == ESP_PH_ER3 || p == ESP_PH_IH || p == ESP_PH_UH || p == ESP_PH_AH ||
            p == ESP_PH_IH_BAR);
}

static G2P_NOINLINE int append_plural_s(uint8_t *buf, int len, int cap) {
    if (len <= 0) return len;
    uint8_t last = buf[len - 1];
    if (is_sibilant_ph(last)) {
        if (len < cap) buf[len++] = ESP_PH_IH_BAR;
        if (len < cap) buf[len++] = ESP_PH_Z;
    } else if (is_voiceless_ph(last)) {
        if (len < cap) buf[len++] = ESP_PH_S;
    } else {
        if (len < cap) buf[len++] = ESP_PH_Z;
    }
    return len;
}

static G2P_NOINLINE int append_past_ed(uint8_t *buf, int len, int cap) {
    if (len <= 0) return len;
    uint8_t last = buf[len - 1];
    if (last == ESP_PH_T || last == ESP_PH_D || last == ESP_PH_FLAP) {
        if (last == ESP_PH_T && len >= 2 && is_vowel_ph(buf[len - 2])) {
            buf[len - 1] = ESP_PH_FLAP;
        }
        if (len < cap) buf[len++] = ESP_PH_IH_BAR;
        if (len < cap) buf[len++] = ESP_PH_D;
    } else if (is_voiceless_ph(last)) {
        if (len < cap) buf[len++] = ESP_PH_T;
    } else {
        if (len < cap) buf[len++] = ESP_PH_D;
    }
    return len;
}

/* -------------------------------------------------------------------------
 * 3. Compact English Letter-to-Sound (LTS) Rule Engine
 * ------------------------------------------------------------------------- */

#if defined(__GNUC__) && !defined(__clang__)
  /* From here on (spelling rules, context rules, text normaliser) compile for size: this runs once per word, so speed
   * does not matter, and it pays back most of the flash of the context tables. */
  #pragma GCC push_options
  #pragma GCC optimize ("Os")
#endif
static G2P_ONCE void lts_push(uint8_t *out, int *olen, int cap, uint8_t p) {
    if (*olen < cap) out[(*olen)++] = p;
}

#include "g2p_words.h"
int esp_g2p_word_rules_only(const char *word, uint8_t *out_ids, int max_ids) {
    int n = 0;
    while (word[n] >= 'a' && word[n] <= 'z') n++;
    return n ? wx_rules(word, n, 0, 0, out_ids, max_ids) : 0;
}

static G2P_NOINLINE void emit_acronym(g2p_out_t *o, const char *s, int len);
/* Emit a single lowercase ASCII word into the output stream */
static G2P_NOINLINE void emit_word(g2p_out_t *o, const char *word) {
    uint8_t tmp[48];
    int k = 0;
    while (word[k] >= 'a' && word[k] <= 'z' && !is_vowel_ch(word[k]) && word[k] != 'y') k++;
    const int own = k > 1 && word[k] == '\'' && word[k + 1] == 's' && !word[k + 2];           /* LLC's, TV's */
    if ((!word[k] || own) && k < 6 && (k > 1 ? word[k - 1] != word[k - 2] : word[0] != 's' && word[0] != 't') && !wx_dict(word, tmp, (int)sizeof(tmp))) {
        emit_acronym(o, word, k);
        if (own) o->len = append_plural_s(o->buf, o->len, o->cap);
        return;                                           /* pc, tv, phd: no vowel, so letter by letter; not "hmm", "shh" */
    }
    int n = wx_word(word, tmp, (int)sizeof(tmp), 0);
    if (n <= 0) return;
    out_begin_word(o);
    for (int i = 0; i < n; i++) {
        out_push(o, tmp[i]);
    }
}

  #include "g2p_ctx.h"

/* Spell out an uppercase acronym letter-by-letter (e.g. ESP, USB, CPU, LED, API, AI) */
static G2P_NOINLINE void emit_acronym(g2p_out_t *o, const char *s, int len) {
    out_begin_word(o);
    for (int i = 0; i < len; i++) {
        char c = to_lower(s[i]);
        if (c < 'a' || c > 'z') continue;
        const uint8_t *lp = G2P_LETTER_IPA;
        for (int skip = c - 'a'; skip > 0; ) if (ESP_G2P_READ_U8(lp++) & 0x80u) skip--;
        uint8_t stress = (i == len - 1) ? ESP_PH_STRESS1 : ESP_PH_STRESS2;
        int placed = 0;
        for (;;) {
            uint8_t b = ESP_G2P_READ_U8(lp++), ph = b & 0x7Fu;
            if (!placed && is_vowel_ph(ph)) {
                out_push(o, stress);
                placed = 1;
            }
            out_push(o, ph);
            if (b & 0x80u) break;
        }
    }
}

/* -------------------------------------------------------------------------
 * 5. Streaming Text Normalizer (Numbers, Years, Times, Currency, %, Abbrev)
 * ------------------------------------------------------------------------- */

static G2P_NOINLINE void emit_num_word(g2p_out_t *o, int idx, int ordinal) {
    if (ordinal) {
        if (idx == 1) { idx = 28; ordinal = 0; }
        else if (idx == 2) { idx = 29; ordinal = 0; }
        else if (idx == 3) { idx = 30; ordinal = 0; }
        else if (idx == 5) { idx = 31; ordinal = 0; }
        else if (idx == 12) { idx = 32; ordinal = 0; }
    }
    cx_bpe_t b = { (const uint8_t *)G2P_NUMS, {0}, 0 };
    char buf[16], c; int i = 0;
    while (idx > 0) if (cx_getc(&b) == ' ') idx--;
    while ((c = (char)cx_getc(&b)) > ' ') if (i < 11) buf[i++] = c;
    buf[i] = '\0';
    if (ordinal) {
        int n = (int)strlen(buf);
        if (buf[n - 1] == 'y') { buf[n - 1] = 'i'; buf[n++] = 'e'; }
        else if (buf[n - 1] == 'e') n--;
        if (buf[n - 1] != 't') buf[n++] = 't';
        buf[n++] = 'h'; buf[n] = '\0';
    }
    emit_word(o, buf);
}

static G2P_NOINLINE void emit_number_0_99(g2p_out_t *o, int val, int ordinal) {
    if (val < 0 || val > 99) return;
    if (val < 20) {
        emit_num_word(o, val, ordinal);
    } else {
        int tens = val / 10;
        int ones = val % 10;
        if (ones == 0) {
            emit_num_word(o, 18 + tens, ordinal);
        } else {
            emit_num_word(o, 18 + tens, 0);
            emit_num_word(o, ones, ordinal);
        }
    }
}

static G2P_NOINLINE void emit_number_0_9999(g2p_out_t *o, int val, int ordinal) {
    if (val < 0) {
        emit_word(o, "minus");
        val = -val;
    }
    if (val == 0) {
        emit_num_word(o, 0, ordinal);
        return;
    }
    int thou = val / 1000;
    int rem = val % 1000;
    if (thou > 0) {
        emit_number_0_99(o, thou, 0);
        emit_word(o, (ordinal && rem == 0) ? "thousandth" : "thousand");
    }
    int hund = rem / 100;
    int tail = rem % 100;
    if (hund > 0) {
        emit_number_0_99(o, hund, 0);
        emit_word(o, (ordinal && tail == 0) ? "hundredth" : "hundred");
    }
    if (tail > 0) {
        emit_number_0_99(o, tail, ordinal);
    }
}

/* Speak 4-digit year naturally: 1998 -> nineteen ninety eight, 2005 -> two thousand five,
 * 2025 -> twenty twenty five, 2000 -> two thousand */
static G2P_NOINLINE void emit_year(g2p_out_t *o, int year) {
    if (year >= 2000 && year <= 2009) {
        emit_number_0_9999(o, year, 0);
        return;
    }
    int hi = year / 100;
    int lo = year % 100;
    emit_number_0_99(o, hi, 0);
    if (lo == 0) {
        emit_word(o, "hundred");
    } else if (lo < 10) {
        emit_word(o, "oh");
        emit_number_0_99(o, lo, 0);
    } else {
        emit_number_0_99(o, lo, 0);
    }
}

static G2P_NOINLINE void emit_digits_individually(g2p_out_t *o, const char *s, int len) {
    for (int i = 0; i < len; i++) {
        if (is_digit(s[i])) {
            emit_num_word(o, s[i] - '0', 0);
        }
    }
}

/* Parse unsigned integer from s[0..len-1] */
static G2P_NOINLINE int parse_uint(const char *s, int len) {
    int v = 0;
    for (int i = 0; i < len; i++) {
        v = v * 10 + (s[i] - '0');
    }
    return v;
}

/* Check if next word in text starts with a vowel sound (for "the" -> ðɪ vs ðə) */
static int next_word_starts_vowel(const char *p) {
    while (*p && is_space_ch(*p)) p++;
    if (*p == '8') return 1;         /* the 80s, the 8th */
    char first = word_letter(p);
    char c = to_lower(first);
    if (c == 'a' || c == 'e' || c == 'i' || c == 'o') return 1;
    if (c == 'u') {
        /* "university", "use", "user", "unit", "USB", "URL", "UI", "UART" start with /j/ */
        const char *next = after_letter(p);
        char second = word_letter(next);
        if (is_upper(first) && is_upper(second)) return 0;
        char n1 = to_lower(second);
        char n2 = n1 ? to_lower(word_letter(after_letter(next))) : 0;
        if (*next == '.') return 0;   /* the U.S. */
        if ((n1 == 's' && n2 == 'e') || (n1 == 'n' && n2 == 'i')) return 0;
        return 1;
    }
    if (c == 'h' && cx_find("Ahour hone.", p, 1)) return 1;
    return 0;
}

#include "g2p_norm.h"

static const char CX_ACRO[] ESP_G2P_PROGMEM = "Ai\x85\xb1\xa8\xa7" "b cpu \x98\x85" "api\x8f\xb2gpi\x8cu\x8e\x81sp\xb2i\xa8\xee\x9eu\xb2o\x82" "a\x9bu\xd0u\x82\xa7\x9a" "eu u\x84" "fb\xb2\xd1\x9a" "ce\x8c" "dn\x9arn\x9a\xc3\xef\xa7\x85nb\x9amb\x9avi\xa8uf\xc0\xb5\xb2ib\x9b\xa7\xc0pt\x9aiee\x80\xb1p\x84ir\x82n\xa0\x9ago\xa8" "fd\x9a\xf0\x9aoe\x9but\xc0nih\x8fo\x9e" "fa\xd2\xc4u oec\x85nys\x80\xe3\x81ng\x8cuv\x8f\xef" "cf\x8c\x9d\x8c\xe7\x8cts\x9aua\x80" "faq ev\x8f" "dh\x85\xcd\xefmr\xb2r\xbd\x85" "aw\x82om\xb4so\x82mm\x9au\xc4\xd2m\x85p\xa1\x8ft\x9b" "bm\xb2\xb9\x86\xdb\xa8up\x82hva\xc0\x88\x8c\xcb\xc0l\x9a\xa7sr\x8fmc\x8fsa\xa8gp\x9a\xa3\x9a\xdb" "b\x84" "ec\xb4" "ee\xb4iv\xd3im\xd3\xb3\xefoc\x85ip\x8c\x95\xb2\xf0\x82\xa7p\x82ns\x9a\xb8\x9a\xb1\xd2" "a\xd2\xc0iq\x8fm\x9ai\x96 nd\x9a\xa7" "d\x9auc\x9eu\xd1\x8fk\xd2\xa8hb\x8cuf\x8c\xd1\x8c\xa7\x82" "em\x82\xadp\x8f" "f\x9ei\xefi\xa4pi\xa4s\xfd\x85ot\x9ahdm\xb2uef\xb2uui\x85ut\xd3http\x82" "c\x97 gu\xb2id\x80" "dac\x8f" "d\xc0" "bl\x80\xe8\x80gpu npu \xdb\x8c" "b\xcc\xcc\xd4.";
#ifdef KT_CHIP
static const char CX_DOT_ABBR[] ESP_G2P_PROGMEM = "Ad\xa4m\xa4mr\x82m\x82\xb6\xd3v\x82sg\x81" "Bj\xa4s\xa4" "blv\x85" "C\xa3\xc0hr\x82lb lb\x82\xe8" "d.";
#else
static const char CX_DOT_ABBR[] ESP_G2P_PROGMEM = "Ad\xa4m\xa4mr\x82m\x82\xb6\xd3v\x82sg\x81" "Bj\xa4s\xa4" "blv\x85" "a\xebr\x85l\x84" "ap\xb6\xf8\xb8p\x81\xbd\xb4vo\x9ema\xf8\xb1\x81\x91\xd3" "f\x9e" "C\xa3\xc0hr\x82lb lb\x82\xe8" "d.";
#endif

/* Handle common abbreviations & maker acronyms. Returns 1 if handled. */
static G2P_NOINLINE int handle_abbreviation(g2p_out_t *o, const char *raw, int raw_len,
                               int had_dot, const char *after_ptr) {
    char low[16];
    if (raw_len <= 0 || raw_len >= (int)sizeof(low)) return 0;
    int all_upper = 1;
    int has_vowel = 0;
    for (int i = 0; i < raw_len; i++) {
        if (!is_upper(raw[i])) all_upper = 0;
        low[i] = to_lower(raw[i]);
        if (is_vowel_ch(low[i])) has_vowel = 1;
    }
    low[raw_len] = '\0';

    (void)after_ptr;
    /* Title / Latin abbreviations (with or without dot, or specific dotted forms) */
    if (cx_say(o, CX_TITLES, low, raw_len, 0)) return 1;
#ifndef KT_CHIP
    if (had_dot && !(all_upper && (low[0] == 'e' || low[0] == 'f')) && cx_say(o, CX_DOT_TITLES, low, raw_len, 0)) return 1;
#endif
    static const uint8_t PH_MS[4] ESP_G2P_PROGMEM = { ESP_PH_M, ESP_PH_STRESS1, ESP_PH_IH, ESP_PH_Z };
    static const uint8_t PH_WF[8] ESP_G2P_PROGMEM = { ESP_PH_W, ESP_PH_STRESS1, ESP_PH_A, ESP_PH_IH, ESP_PH_F, ESP_PH_STRESS2, ESP_PH_A, ESP_PH_IH };
    const uint8_t *sp = (!strcmp(low, "ms") && (had_dot || is_upper(raw[0]))) ? PH_MS : !strcmp(low, "wifi") ? PH_WF : 0;
    if (sp) {
        out_begin_word(o);
        for (int i = 0; i < (sp == PH_MS ? 4 : 8); i++) out_push(o, ESP_G2P_READ_U8(sp + i));
        return 1;
    }
    if ((all_upper && cx_find(CX_ACRO, raw, 0)) ||
        (raw_len <= 4 && cx_find("Aio\x81\xe0\xbbo\xc0p\xd1\x80nvme.", raw, 0) && is_upper(raw[0]) && is_upper(raw[raw_len - 1 - (raw_len == 4)]))) {
        emit_acronym(o, raw, raw_len); return 1;
    }

#ifdef KT_CHIP
    if (raw_len > 4 && raw[raw_len - 2] == '\'' && raw[raw_len - 1] == 's' && is_upper(raw[raw_len - 3])) {     /* the NBA's */
#else
    if (raw_len > 3 && raw[raw_len - 2] == '\'' && raw[raw_len - 1] == 's' && is_upper(raw[raw_len - 3])) {     /* the NBA's, the EU's */
#endif
        ((char *)raw)[raw_len - 2] = 0;                                   /* the caller's own buffer; the lists compare whole words */
        if (!handle_abbreviation(o, raw, raw_len - 2, 0, after_ptr)) return 0;
        o->len = append_plural_s(o->buf, o->len, o->cap); return 1;
    }
    if (raw_len > 2 && raw[raw_len - 1] == 's' && is_upper(raw[raw_len - 2])) {       /* CEOs, TVs, IDs */
        int k = 0;
        while (is_upper(raw[k])) k++;
        /* SEALs and PACs are said as words, like SEAL and PAC */
        if (k == raw_len - 1 && (k < 4 || !has_vowel) && !cx_find("Apac\x82\x8em\x82" "aid\x82m\xf7\x82\x94\x82\xc3s.", raw, 0)) { emit_acronym(o, raw, k); o->len = append_plural_s(o->buf, o->len, o->cap); return 1; }
    }

    /* Units (case-sensitive where needed to avoid clashing with common words) */
    if (cx_say(o, CX_RATES, raw, raw_len, 0)) return 1;

    /* Any other 2..4 letter ALL-CAPS consonant-only acronym (e.g. LCD, DNS, SSH, SDK, GPS, NFC, RGB) */
    if (all_upper && !has_vowel && raw_len >= 2 && raw_len <= 4) {
        emit_acronym(o, raw, raw_len);
        return 1;
    }

    return 0;
}

/* -------------------------------------------------------------------------
 * 6. Prosody Flags Pass (exact match to Neural TTS v2 build_prosody_feats)
 * ------------------------------------------------------------------------- */
static void fill_prosody_flags(const uint8_t *ids, int n_ids, uint8_t *flags) {
    if (!flags || n_ids <= 0) return;

    uint8_t base = 0;
    for (int i = 0; i < n_ids; i++) {
        if (ids[i] == ESP_PH_QUEST) base |= ESP_PROSODY_QUESTION;
        if (ids[i] == ESP_PH_EXCL)  base |= ESP_PROSODY_EXCL;
    }

    /* Backward pass: compute distance to next clause punctuation or EOS (n_ids - 1) */
    int next_p = n_ids - 1;
    for (int i = n_ids - 1; i >= 0; i--) {
        uint8_t f = base;
        if (is_punct_id(ids[i])) {
            next_p = i;
            f |= ESP_PROSODY_IS_PUNCT;
        }
        int dist = next_p - i;
        if (dist < 0) dist = 0;
        if (dist > (int)ESP_PROSODY_MAX_DIST) dist = (int)ESP_PROSODY_MAX_DIST;
        flags[i] = (uint8_t)(f | (uint8_t)dist);
    }
}

/* -------------------------------------------------------------------------
 * 7. Main Entrypoint: esp_g2p_text_to_ids
 * ------------------------------------------------------------------------- */
G2P_TEXT int esp_g2p_text_to_ids(const char *text,
                        uint8_t *out_ids,
                        int max_ids,
                        uint8_t *out_prosody_flags) {
    if (!text || !out_ids || max_ids < 2) return -1;

    g2p_out_t out;
    out.buf = out_ids;
    out.len = 0;
    out.cap = max_ids - 1; /* Reserve 1 slot for trailing EOS (0) */
    out.need_space = 0;

    /* Leading BOS = 0 */
    out_push(&out, ESP_PH_PAD);

    const char *p = text;
    while (*p != '\0' && out.len < out.cap) {
        /* Skip whitespace */
        if (is_space_ch(*p)) {
            p++;
            continue;
        }

        if (cx_norm(&out, text, &p)) continue;

        /* UTF-8 degree sign U+00B0 (0xC2 0xB0) followed by C or F */
        if ((unsigned char)p[0] == 0xC2u && (unsigned char)p[1] == 0xB0u) {
            p += 2;
            emit_word(&out, "degrees");
            char dc = to_lower(*p);
            if (dc == 'c' || dc == 'f') { emit_word(&out, dc == 'c' ? "celsius" : "fahrenheit"); p++; }
            continue;
        }

        /* Symbols with spoken words (& + @ %) and clause punctuation (, . ! ? : ;) */
#ifdef KT_CHIP
        if (cx_in("&+@%=", *p))
#else
        if (cx_in("&+@%", *p))
#endif
            { cx_say(&out, CX_ADDR_SYM, p++, 1, 0); continue; }
        {
            static const char PCH[7] ESP_G2P_PROGMEM = ",.!?:;";
            static const uint8_t PID[6] ESP_G2P_PROGMEM = { ESP_PH_COMMA, ESP_PH_DOT, ESP_PH_EXCL, ESP_PH_QUEST, ESP_PH_COLON, ESP_PH_SEMI };
            int pi = 0;
            while (pi < 6 && (char)ESP_G2P_READ_U8(&PCH[pi]) != *p) pi++;
            if (pi < 6) { out_punct(&out, ESP_G2P_READ_U8(&PID[pi])); p++; continue; }
        }

        /* A signed reading can also start inside parentheses. Keep ranges and part numbers intact. */
        if (p == text || is_space_ch(p[-1]) || p[-1] == '(') {
            int sign = *p == '-' ? 1 : 0;
            if ((uint8_t)p[0] == 0xe2 && (uint8_t)p[1] == 0x88 && (uint8_t)p[2] == 0x92)
                sign = 3;  /* U+2212 minus sign */
            if (sign && is_digit(p[sign])) {
                emit_word(&out, "minus");
                p += sign;
                continue;
            }
        }

        /* Numbers, Times (7:30), Decimals (3.14), Percentages (85%), Ordinals (1st..), Years */
        if (is_digit(*p)) {
            const char *start = p;
            while (is_digit(*p)) p++;
            int dlen = (int)(p - start);

            /* Time: H:MM, HH:MM, H:MM:SS, or HH:MM:SS (e.g. 7:30, 12:05, 23:59:10, 10:30:00) */
#ifdef KT_CHIP
            if (*p == ':' && cx_digits(p + 1) == 2 && dlen <= 2) {
#else
            if (*p == ':' && cx_digits(p + 1) == 2 && dlen <= 3) {       /* and timers such as 120:00 */
#endif
                int hour = parse_uint(start, dlen);
                int mins = parse_uint(p + 1, 2);
                int secs = -1;
                p += 3;
                if (*p == ':' && cx_digits(p + 1) == 2 && p[3] != ':') {
                    int sv = parse_uint(p + 1, 2);
#ifdef KT_CHIP
                    if (hour <= 23 && mins <= 59 && sv <= 59) { secs = sv; p += 3; }
#else
                    if (mins <= 59 && sv <= 59) { secs = sv; p += 3; }
#endif
                }
                int has_ampm = (to_lower(p[0]) == 'a' || to_lower(p[0]) == 'p') && to_lower(p[1]) == 'm' && !is_alpha(p[2]);
#ifdef KT_CHIP
                emit_number_0_99(&out, hour, 0);
                if (mins == 0 && secs <= 0) {
                    if (!has_ampm) emit_word(&out, "o'clock");
                } else {
#else
                emit_number_0_9999(&out, hour, 0);
                if (mins == 0 && secs <= 0) {
                    if (!has_ampm && hour < 24) emit_word(&out, "o'clock");       /* a timer at 45:00 is "forty five" */
                } else {
                    if (hour > 99) out_punct(&out, ESP_PH_COLON);                 /* 100:30, not "one hundred thirty" */
#endif
                    for (int k = 0; k < 2; k++) {
                        int pv = k ? secs : mins;
                        int oh = !k ? (pv == 0 ? 2 : pv < 10) : (pv > 0 && pv < 10);   /* starchy: 10:00:05 is not 10:05 */
                        while (oh--) emit_word(&out, "oh");
                        if (pv > 0) emit_number_0_99(&out, pv, 0);
                    }
                }
                if (has_ampm) {
                    emit_acronym(&out, (to_lower(p[0]) == 'a') ? "AM" : "PM", 2);
                    p += 2;
                }
                continue;
            }

            /* Decimals and version numbers: 3.14, 12.5%, 1.2.3 */
            if (*p == '.' && is_digit(p[1])) {
                int val = (dlen <= 4) ? parse_uint(start, dlen) : -1;
                if (val >= 0) emit_number_0_9999(&out, val, 0);
                else emit_digits_individually(&out, start, dlen);
                do {
                    p++;
                    emit_word(&out, "point");
                    const char *fstart = p;
                    while (is_digit(*p)) p++;
                    emit_digits_individually(&out, fstart, (int)(p - fstart));
                } while (*p == '.' && is_digit(p[1]) && out.len < out.cap);
                continue;
            }

            /* Ordinal suffix: 1st, 2nd, 3rd, 4th, 21st, etc. */
            int ordinal = 0;
#ifdef KT_CHIP
            if (cx_find("As\x81" "nd rd \x8b.", p, 1) && !is_alpha(p[2])) { ordinal = 1; p += 2; }
#else
            if (is_alpha(p[0]) && is_alpha(p[1]) && !is_alpha(p[2])) {
                char a = to_lower(p[0]), b = to_lower(p[1]);
                if ((a == 's' && b == 't') || (a == 'n' && b == 'd') ||
                    (a == 'r' && b == 'd') || (a == 't' && b == 'h')) {
                    ordinal = 1;
                    p += 2;
                }
            }
#endif

            /* 4-digit year heuristic (1900..2099 when not ordinal and not followed by %) */
            if (!ordinal && dlen == 4 && *p != '%') {
                int val = parse_uint(start, 4);
                if (val >= 1900 && val <= 2099) {
                    emit_year(&out, val);
                    continue;
                }
            }

            if (dlen <= 4) {
                emit_number_0_9999(&out, parse_uint(start, dlen), ordinal);
            } else {
                emit_digits_individually(&out, start, dlen);
            }
            continue;
        }

        /* Special hyphenated compound: Wi-Fi / wi-fi */
        if ((p[0] == 'W' || p[0] == 'w') && (p[1] == 'i' || p[1] == 'I') &&
            p[2] == '-' && (p[3] == 'F' || p[3] == 'f') && (p[4] == 'i' || p[4] == 'I') &&
            !is_alpha(p[5])) {
            handle_abbreviation(&out, "wifi", 4, 0, p + 5);
            p += 5;
            continue;
        }

        /* Alphabetic word (allowing internal apostrophe like don't, I'm, o'clock) */
        if (word_letter(p)) {
            char raw[32];
            char low[32];
            int wlen = 0;
            const char *word_at = p;
            while (*p && wlen < 30) {
                char letter = word_letter(p);
                if (letter) {
                    raw[wlen] = letter;
                    low[wlen] = to_lower(letter);
                    wlen++;
#ifndef KT_CHIP
                    char extra = word_letter2(p);
                    if (extra && wlen < 30) {
                        raw[wlen] = extra;
                        low[wlen] = extra;
                        wlen++;
                    }
#endif
                    p = after_letter(p);
                } else if ((*p == '\'' || ((unsigned char)p[0] == 0xE2u &&
                                           (unsigned char)p[1] == 0x80u &&
                                           (unsigned char)p[2] == 0x99u)) &&
                           wlen > 0) {
                    /* ASCII apostrophe ' or UTF-8 right single quote ’ followed by letter */
                    const char *next = (*p == '\'') ? (p + 1) : (p + 3);
                    if (word_letter(next)) {
                        raw[wlen] = '\'';
                        low[wlen] = '\'';
                        wlen++;
                        p = next;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            raw[wlen] = '\0';
            low[wlen] = '\0';

            /* Check for alphanumeric maker/protocol part like I2C, I2S, IPv4, IPv6, Ph.D. */
            if (wlen == 1 && low[0] == 'i' && p[0] == '2' && (to_lower(p[1]) == 'c' || to_lower(p[1]) == 's') && !is_alpha(p[2])) {
                emit_acronym(&out, "I", 1);
                emit_word(&out, "squared");
                emit_acronym(&out, p + 1, 1);
                p += 2;
                continue;
            }
            if (wlen == 3 && raw[0] == 'I' && raw[1] == 'P' && (raw[2] == 'v' || raw[2] == 'V') &&
                (p[0] == '4' || p[0] == '6') && !is_digit(p[1]) && !is_alpha(p[1])) {
                emit_acronym(&out, "IPV", 3);
                emit_num_word(&out, p[0] - '0', 0);
                p += 1;
                continue;
            }
#ifndef KT_CHIP
            if (wlen == 2 && raw[0] == 'P' && raw[1] == 'h' &&
                p[0] == '.' && p[1] == 'D' && !is_alpha(p[2])) {
                emit_acronym(&out, "PHD", 3);
                p += 2;
                if (*p == '.' && cx_inside(p)) p++;
                continue;
            }
#endif

            /* Check trailing dot for abbreviations (Dr., Mr., Mrs., Ms., St., Prof., Ave., approx., etc.) */
            int had_dot = 0;
            if (*p == '.' && p[1] != '.' && wlen <= 6) {
                int k = cx_find(CX_DOT_ABBR, low, 0);
#ifndef KT_CHIP
                if (k && cx_find("Afig max est ref.", low, 0)) {
                    /* These are words too: "Call Max. He knows.", "a ripe fig." Short forms only before a number or a lower-case word, and "fig. B". */
                    const char *d = p + 1 + (p[1] == ' ');
                    const int f = low[0] == 'f';
                    if ((f || low[0] == 'r') && is_upper(*d) && !cx_wordch(d[1]) && *d != 'I' && (*d != 'A' || cx_find("Asee in from and or to also of per.", cx_back(text, word_at), 0))) {
                        emit_word(&out, f ? "figure" : "reference");
                        emit_acronym(&out, d, 1);
                        p = d + 1;
                        continue;
                    }
                    if (!cx_inside(p)) k = 0;
                    else if (low[0] == 'e' && cx_digits(d) != 4) {       /* "Est. 1995", but "est. time" */
                        cx_emit_word(&out, "estimated", "estimated", "estimated");
                        p++;
                        continue;
                    }
                }
#endif
                if (k) {
                    had_dot = 1;
                    if (k == 'A' || cx_next(p) < (k == 'B' ? 2 : 1)) p++;      /* "etc. We" / "Cedar Rd.": the full stop stays */
                }
            }

            if (handle_abbreviation(&out, raw, wlen, had_dot, p)) {
                continue;
            }

            /* Context-aware "the" -> ðɪ before vowel, ðə before consonant */
            if (strcmp(low, "the") == 0) {
                out_begin_word(&out);
                out_push(&out, ESP_PH_DH);
                out_push(&out, next_word_starts_vowel(p) ? ESP_PH_IH : ESP_PH_SCHWA);
                continue;
            }

            /* The context scanner needs an ASCII letter at the word start. */
            if (is_alpha(*word_at)) cx_emit_word(&out, low, text, word_at);
            else emit_word(&out, low);
            continue;
        }

        /* Skip unhandled punctuation/quotes/hyphens (word separators) */
        p++;
    }

    /* Strip trailing space before EOS */
    if (out.len > 1 && out.buf[out.len - 1] == ESP_PH_SPACE) {
        out.len--;
    }

    /* Trailing EOS = 0 */
    out.buf[out.len++] = ESP_PH_PAD;

    /* Fill optional prosody flags */
    fill_prosody_flags(out.buf, out.len, out_prosody_flags);

    return out.len;
}

/* -------------------------------------------------------------------------
 * 8. Debugging & Footprint Helpers
 * ------------------------------------------------------------------------- */
int esp_g2p_ids_to_utf8(const uint8_t *ids, int n_ids, char *out_utf8, int max_bytes) {
    if (!ids || !out_utf8 || max_bytes <= 0) return -1;
    int pos = 0;
    for (int i = 0; i < n_ids; i++) {
        uint8_t id = ids[i];
        if (id == ESP_PH_PAD || id >= ESP_PH_VOCAB_SIZE) continue;
        const char *vp = G2P_VOCAB_UTF8;
        while (id-- > 0) { while (ESP_G2P_READ_U8(vp++)) {} }
        for (char c; (c = (char)ESP_G2P_READ_U8(vp++)) != '\0'; ) {
            if (pos + 1 < max_bytes) out_utf8[pos++] = c;
        }
    }
    out_utf8[pos] = '\0';
    return pos;
}

size_t esp_g2p_flash_bytes(void) {
    return
           sizeof(WX_BOOK_AT) + sizeof(WX_BOOKS) + sizeof(WX_SETS) + sizeof(WX_UNIT_AT) + sizeof(WX_UNITS) + sizeof(WX_TREE_AT) +
           sizeof(WX_TREES) + sizeof(WX_GLEN) + sizeof(WX_DICT) +
           sizeof(CX_BPE) + sizeof(CX_TAB) + sizeof(CX_WORDS) + sizeof(CX_ENDS) + sizeof(CX_W) +
           sizeof(CX_UNITS) + sizeof(CX_TITLES) + sizeof(CX_RATES) + sizeof(CX_DATES) + sizeof(CX_LABEL) + sizeof(CX_ROMAN) +
           sizeof(CX_ADDR_SYM) + sizeof(CX_DPREP) + sizeof(CX_ACRO) + sizeof(CX_DOT_ABBR) +
#ifndef KT_CHIP
           sizeof(CX_DOT_TITLES) + sizeof(CX_TLDS) + sizeof(CX_EXTS) + sizeof(CX_ADDR_SPELL) + sizeof(CX_MCUE) +
#endif
           sizeof(CX_PAIRS) +
           sizeof(G2P_LATIN) + sizeof(G2P_VOCAB_UTF8) +
           sizeof(G2P_LETTER_IPA) + sizeof(G2P_NUMS);
}

size_t esp_g2p_dict_word_count(void) {
    return (size_t)WX_WORDS;
}

size_t esp_g2p_ram_bytes(void) {
    /* Static mutable RAM: 0 bytes!
     * Peak stack: about 0.3 KB for the text loop, 0.5 KB for the word window of g2p_ctx.h, 0.9 KB for the spelling rules and
     * nested endings of g2p_words.h (compiler figures). */
    return 1700u;
}

#if defined(__GNUC__) && !defined(__clang__)
  #pragma GCC pop_options
#endif
