// Camera text the front end has to read like its spelled-out form: each line of the file is
// "text<TAB>spelled out"; the phonemes must match, stress marks and word breaks aside.
#include <stdio.h>
#include <string.h>
#include "g2p.h"

static void phones(const char *text, char *out, int max) {
    uint8_t ids[1024];
    int n = esp_g2p_text_to_ids(text, ids, sizeof ids, NULL), k = 0;
    for (int i = 0; i < n; i++)
        if (ids[i] != ESP_PH_SPACE && ids[i] != ESP_PH_STRESS1 && ids[i] != ESP_PH_STRESS2) ids[k++] = ids[i];
    esp_g2p_ids_to_utf8(ids, k, out, max);
}

int main(int argc, char **argv) {
    FILE *f = argc == 2 ? fopen(argv[1], "r") : NULL;
    if (!f) return 2;
    char line[512], got[4096], want[4096];
    int bad = 0, n = 0;
    while (fgets(line, sizeof line, f)) {
        line[strcspn(line, "\n")] = 0;
        char *spelled = strchr(line, '\t');
        if (!spelled) continue;
        *spelled++ = 0;
        phones(line, got, sizeof got);
        phones(spelled, want, sizeof want);
        n++;
        if (strcmp(got, want)) { printf("%s: %s, want %s (%s)\n", line, got, want, spelled); bad++; }
    }
    printf("%d readings, %d wrong\n", n, bad);
    return bad != 0;
}
