// Reference side of the equivalence gate: the C++ dizione port, one input per stdin line, one
// result per stdout line. c_probe.c prints the same for the C port; gate.sh compares them.
//
//   ref_probe MODE phonemizer.bin < input > output
//
// MODE: ids (phonemize), word (one spelling -> phones and source), tokens, rewrite (normalizer
// stages), text (string methods), re (lines "flags<TAB>pattern<TAB>text").
// Input escapes: \n \t \\ and \xHH (a raw byte).
// DZ_PATTERNS=file: write every pattern compiled during the run ("flags<TAB>pattern").
#include "convert.h"
#include "dizione.h"
#include "pyre.h"
extern "C" {
#include "tv.h"
}
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <iostream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using namespace dizione;

static std::string unescape(const std::string &in) {
    std::string out;
    for (size_t i = 0; i < in.size(); i++) {
        if (in[i] != '\\' || i + 1 >= in.size()) { out.push_back(in[i]); continue; }
        char c = in[++i];
        if (c == 'n') out.push_back('\n');
        else if (c == 't') out.push_back('\t');
        else if (c == '\\') out.push_back('\\');
        else if (c == 'x' && i + 2 < in.size()) {
            out.push_back((char)strtol(in.substr(i + 1, 2).c_str(), nullptr, 16));
            i += 2;
        } else { out.push_back('\\'); out.push_back(c); }
    }
    return out;
}

static std::string escape_out(const std::string &in) {
    std::string out;
    for (char c : in) {
        if (c == '\n') out += "\\n";
        else if (c == '\t') out += "\\t";
        else if (c == '\\') out += "\\\\";
        else out.push_back(c);
    }
    return out;
}

static std::string u8(const Str &s) { return escape_out(encode(s)); }

static std::string_view blob(const tv_file &f, const char *name) {
    const tv_entry *e = tv_file_find(&f, name);
    return e ? std::string_view(reinterpret_cast<const char *>(f.base + e->offset), e->nbytes) : std::string_view();
}

static void spans(const pyre::Match &m, std::string &out) {
    for (int g = 0; g <= m.groups(); g++) {
        out += (g ? "," : "") + std::to_string(m.start(g)) + ":" + std::to_string(m.end(g));
    }
}

static std::string text_line(const std::string &line) {
    const Str s = decode(line);
    std::string out = u8(s) + "|" + u8(py::lower(s)) + "|" + u8(py::upper(s)) + "|" + u8(uni::nfkc(s)) + "|" + u8(uni::nfkd(s)) + "|";
    out += std::to_string(py::isalpha(s)) + std::to_string(py::isdigit(s)) + std::to_string(py::isalnum(s)) +
        std::to_string(py::isupper(s)) + std::to_string(py::islower(s)) + std::to_string(py::isspace(s)) + std::to_string(py::is_ascii(s));
    out += "|" + u8(py::strip(s)) + "|" + u8(py::join(U"_", py::split(s))) + "|" + u8(py::join(U"_", py::splitlines(s)));
    out += "|";
    for (const char32_t c : s) {
        out += std::to_string(uni::is_alpha(c)) + std::to_string(uni::is_decimal(c)) + std::to_string(uni::is_digit(c)) +
            std::to_string(uni::is_numeric(c)) + std::to_string(uni::is_space(c)) + std::to_string(uni::is_upper(c)) +
            std::to_string(uni::is_lower(c)) + std::to_string(uni::is_title(c)) + std::to_string(uni::sre_cased(c)) + "." +
            std::to_string(uni::decimal_value(c)) + "." + std::to_string(uni::combining(c)) + "." +
            std::to_string((unsigned)uni::simple_lower(c)) + " ";
    }
    return out;
}

static std::string re_line(const std::string &line) {
    const size_t a = line.find('\t'), b = a == std::string::npos ? a : line.find('\t', a + 1);
    if (b == std::string::npos) return "BAD";
    const int flags = atoi(line.substr(0, a).c_str());
    const std::string pattern = line.substr(a + 1, b - a - 1);       // verbatim: patterns hold no tab or newline
    const Str text = decode(unescape(line.substr(b + 1)));
    std::string out;
    try {
        const pyre::Regex re(pattern, flags);
        out = "g" + std::to_string(re.groups()) + " I";
        for (const pyre::Match &m : re.finditer(text)) { spans(m, out); out += ";"; }
        out += " M";
        if (const pyre::Match m = re.match(text)) spans(m, out);
        out += " F";
        if (const pyre::Match m = re.fullmatch(text)) spans(m, out);
        out += " S";
        for (const Str &part : re.split(text)) out += u8(part) + "\x01";
        out += " R" + u8(re.sub(U"<\\g<0>>", text));
    } catch (const std::exception &e) {
        out += " ERR " + std::string(e.what());
    }
    return out;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: ref_probe MODE [phonemizer.bin]\n"); return 2; }
    const std::string mode = argv[1];
    std::ios::sync_with_stdio(false);
    std::string line;
    if (mode == "text" || mode == "re") {
        while (std::getline(std::cin, line)) {
            std::cout << (mode == "text" ? text_line(unescape(line)) : re_line(line)) << '\n';
        }
        return 0;
    }
    if (argc < 3) { fprintf(stderr, "ref_probe: %s needs phonemizer.bin\n", mode.c_str()); return 2; }
    int fd = open(argv[2], O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) { perror(argv[2]); return 1; }
    void *map = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    tv_file file;
    if (map == MAP_FAILED || tv_file_open(&file, map, (size_t)st.st_size)) { fprintf(stderr, "bad container\n"); return 1; }
    const char *patterns = getenv("DZ_PATTERNS");
    if (patterns) pyre::record_patterns(true);
    std::unique_ptr<Phonemizer> ph;
    try {
        Data data;
        data.lexicon_packed = blob(file, "lexicon.lxc");
        data.align = std::string(blob(file, "align.json"));
        data.g2p = std::string(blob(file, "g2p.json"));
        data.homographs = std::string(blob(file, "homographs.json"));
        data.g2p_weights = parse_q8(blob(file, "g2p.q8"));
        ph = std::make_unique<Phonemizer>(std::move(data));
    } catch (const std::exception &e) {
        printf("OPEN ERR %s\n", e.what());
        return 1;
    }
    while (std::getline(std::cin, line)) {
        line = unescape(line);
        std::string out;
        try {
            if (mode == "ids") {
                const Phonemized p = ph->phonemize(line.c_str());      // up to a NUL, as starchy passes its text
                out = "OK";
                for (int id : p.ids) out += " " + std::to_string(id);
                out += " |";
                for (int s : p.stress) out += " " + std::to_string(s);
            } else if (mode == "word") {
                const auto found = ph->word(decode(line));
                out = "OK " + to_text(found.first) + " <" + found.second + ">";
            } else if (mode == "rewrite") {
                out = "OK " + u8(ph->normalizer().rewrite(decode(line)));
            } else if (mode == "tokens") {
                out = "OK";
                for (const normalize::Token &t : ph->normalizer().tokens(decode(line))) {
                    out += " [";
                    if (t.punct) out += "P " + u8(t.mark);
                    else {
                        out += u8(t.text) + "/" + u8(t.raw) + "/" + (t.attach ? "a" : "") + (t.spell ? "s" : "");
                        if (t.phones) out += "/" + to_text(*t.phones);
                    }
                    out += "]";
                }
            } else {
                fprintf(stderr, "unknown mode\n");
                return 2;
            }
        } catch (const std::exception &e) {
            out = std::string("ERR ") + e.what();
        }
        std::cout << out << '\n';
    }
    if (patterns) {
        FILE *f = fopen(patterns, "w");
        std::vector<std::pair<std::string, int>> all = pyre::recorded_patterns();
        for (const auto &p : all) fprintf(f, "%d\t%s\n", p.second, p.first.c_str());
        fclose(f);
    }
    return 0;
}
