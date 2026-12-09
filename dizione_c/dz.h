// dizione in C: English text to phoneme ids and stress, for the tiny-voca engine.
//
// A port of the C++ dizione port in tests/reference/dizione_cpp (itself a port of
// https://github.com/n4ze3m/dizione): for the same data it gives the same ids and stress for
// every text (dizione_c/tests/gate.sh checks that). C11 with GNU extensions, libc and libm only.
//
// Not thread-safe: the library keeps scratch memory and compiled patterns in static storage,
// so one call at a time, whatever the number of phonemizers.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct dz_phonemizer dz_phonemizer;

// `container` is the TVQ1 file written by tools/pack_phonemizer.py --compact (entries
// lexicon.lxc, g2p.q8, align.json, g2p.json, homographs.json; g2p.* and homographs.json may be
// missing). It is read in place and must outlive the phonemizer. NULL on failure: see dz_error(NULL).
dz_phonemizer *dz_open(const void *container, size_t size);

// Phoneme ids and stress of `utf8` (NUL-terminated), <bos> and <eos> included. Returns the
// number of tokens, of which at most `max` were written (so a return above `max` means a
// longer buffer is needed); -1 on failure (empty text, nothing to pronounce), with the reason
// in dz_error(p).
int dz_phonemize(dz_phonemizer *p, const char *utf8, int32_t *ids, int32_t *stress, int max);

// The message of the last failure of `p` (of dz_open when `p` is NULL). Never NULL.
const char *dz_error(const dz_phonemizer *p);

void dz_close(dz_phonemizer *p);

#ifdef __cplusplus
}
#endif
