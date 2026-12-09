# dizione in C

English text to phoneme ids and stress for the tiny-voca engine: the phonemizer of
`tests/reference/dizione_cpp` (C++17) ported to C11 (GNU extensions; libc and libm only), so that a
camera binary needs no C++ runtime. For the same data it gives the same ids and stress, and the
same error messages, as the C++ port: `tests/gate.sh` checks that, input by input.

```c
#include "dz.h"

dz_phonemizer *p = dz_open(container, size);      // phonemizer.bin, mapped; NULL: dz_error(NULL)
int32_t ids[513], stress[513];
int n = dz_phonemize(p, "It costs $3.50.", ids, stress, 513);     // -1: dz_error(p)
dz_close(p);
```

`container` is the file written by `tools/pack_phonemizer.py DATA_DIR OUT --compact` (entries
`lexicon.lxc`, `g2p.q8`, `align.json`, `g2p.json`, `homographs.json`), the one `starchy` reads.
It is read in place. One call at a time: the library keeps its scratch memory and the compiled
patterns in static storage.

## Files

Each file follows its C++ counterpart function by function, so the two read side by side.

| File | C++ | What |
|---|---|---|
| `dz_text.c` | `text.cpp`, `unicode.cpp` | arena memory, errors, strings as Python has them, Unicode data, hash maps |
| `dz_re.c` | `pyre.cpp` | the pattern matcher (same parser, program, backtracking order and step limit) |
| `dz_json.c` | `json.cpp` | reader for the JSON data files |
| `dz_tables.c` | `tables.cpp` | the hand-written tables (`tables_data.inc`) |
| `dz_convert.c` | `symbols.cpp`, `align.cpp`, `convert.cpp` | phone inventory, letter aligner, CMUdict to phones |
| `dz_g2p.c` | `g2p.cpp`, `parse_q8` | the unknown-word model |
| `dz_homographs.c` | `homographs.cpp` | which reading of "read", "live", "record" |
| `dz_morph.c` | `morphology.cpp`, `sentence.cpp` | endings, prefixes, compounds; sentence stress and linking |
| `dz_numbers.c`, `dz_figures.c`, `dz_normalize.c` | `normalize_numbers.cpp`, `normalize_figures.cpp`, `normalize.cpp` | text rules |
| `dz_engine.c` | `engine.cpp`, `tokenize` | packed dictionary, word lookup, clauses, the public functions |
| `unicode_tables.inc`, `tables_data.inc` | the same files | copies; regenerate both together |

What differs from the C++ port, on purpose:

- **Memory.** Results live in a scratch arena emptied at the end of each `dz_phonemize` (each
  rewriting pass, word and clause also gives back what it used); what the phonemizer keeps
  (tables, word cache) is in its own arena. No reference counting, no frees one by one.
- **Errors.** The C++ exceptions are a `longjmp` to the public function, with the same message.
- **Phones** are symbol ids, not strings (every rule gives phones of the inventory).
- **The unknown-word model** turns its int8 weights into float at the first unknown word, not
  at start (1.8 MB that most texts never need). The arithmetic is the same, float for float.
- **Not ported:** the user's own pronunciation list (`add_overrides`), and the unpacked data
  (`lexicon.tsv`, `g2p.npz`): the container must be the `--compact` one.

The JSON files are read with `strtod`, so the numeric locale must be "C" (it is unless the
program calls `setlocale`).

Build with `-ffp-contract=off` (as ISO C++ compiles the reference): the float sums of the
unknown-word model must not be fused into multiply-adds.

## Gate

```sh
DZ_DATA=/path/to/tiny-voca/phonemizer DZ_OUT=out/gate dizione_c/tests/gate.sh
```

builds `tests/ref_probe.cpp` (the C++ port) and `tests/c_probe.c` (this port), runs both on the
same inputs and compares the outputs line by line; it also compares the set of patterns each
side compiled. Stages: `text` (string methods and Unicode data over 38,064 strings), `re` (every
pattern of the rules against sampled texts, bad patterns, step limits), `rewrite`, `tokens`
(normalizer), `word` (dictionary, endings, unknown-word model), `ids` (every dictionary word as
written, capitalised and with an ending; 26,038 sentences; 5,008 unknown words; the error
cases), `fuzz` (200,000 damaged sentences). `tests/gen_corpus.py` writes the corpus.

For another target set `CC`, `CXX`, `DZ_LDFLAGS` and `DZ_RUN` (see the head of `gate.sh`); the
T31 build runs under `qemu-mipsel` that way. `-DDZ_DEBUG_ALLOC` makes every arena request its
own `malloc`, for a run under AddressSanitizer.
