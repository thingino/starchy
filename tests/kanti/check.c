// SPDX-License-Identifier: Apache-2.0
// Prints "line samples checksum" for each line of a file, as upstream Kanti's "kanti --lines"
// does (FNV-1a of the 24 kHz PCM): expected.txt is its output, and every build must give it.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kt.h"

static void checksum(const int16_t *pcm, int n, void *user) {
    uint32_t *sum = user;
    for (int i = 0; i < n; i++) {
        const uint16_t v = (uint16_t)pcm[i];
        *sum = (*sum ^ (v & 255u)) * 16777619u;
        *sum = (*sum ^ (v >> 8)) * 16777619u;
    }
}

int main(int argc, char **argv) {
    FILE *in = argc == 2 || argc == 3 ? fopen(argv[1], "r") : NULL;
    if (!in) { fprintf(stderr, "usage: check FILE [SPEED]\n"); return 2; }
    kt_init();
    if (argc == 3) kt_speed((float)atof(argv[2]));
    char line[2000];
    for (int i = 1; fgets(line, sizeof line, in); i++) {
        line[strcspn(line, "\r\n")] = 0;
        uint32_t sum = 2166136261u;
        const int samples = kt_say(line, 0x5EED1234u, checksum, &sum);
        printf("%d %d %u\n", i, samples, (unsigned)sum);
        fflush(stdout);
    }
    fclose(in);
    return 0;
}
