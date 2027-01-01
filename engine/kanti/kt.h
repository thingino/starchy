#ifndef KT_H
#define KT_H
#include <stdint.h>
/* Kanti Tiny voice engine 2 (24 kHz, text to PCM). Modified for starchy (see kt.c). */
#define KT_VERSION "1.0.2"
#ifndef KT_MAX_TOK
#define KT_MAX_TOK 256          /* phonemes per piece; longer text is split at punctuation or a space */
#endif
#define KT_HOP 192
typedef void (*kt_sink)(const int16_t *pcm, int n, void *user);          /* up to 192 samples (8 ms) per call */
void kt_init(void);                                                        /* unpack the tables */
void kt_speed(float speed);                                                 /* 1 = the voice's own timing (default); 2 = twice as fast */
int kt_say(const char *text, uint32_t seed, kt_sink out, void *user);      /* returns samples written, < 0 on error */
int kt_text(const char *text, uint8_t *ids, int max);                      /* phoneme ids: ids[1..n-1]; returns n (max-1 or more when cut short).
 * A text without a mark at its end gets a full stop. */
int kt_speak(const uint8_t *ids, int n, uint32_t seed, kt_sink out, void *user);
/* From inside the sink: the samples the whole kt_speak() will give. Text over KT_MAX_TOK is encoded in
 * pieces: *later is how many more, in lengths of this one, and their samples are estimated. */
long kt_samples(float *later);
int kt_ids(const uint8_t *ids, int n, uint32_t seed, kt_sink out, void *user);
#endif
