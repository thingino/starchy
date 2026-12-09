"""Cases for the regex stage of the gate: every pattern the C++ port compiled ("flags<TAB>pattern"
per line) against a sample of the corpus and a few texts made to stress the matcher.

    python gen_re_cases.py PATTERNS SENTENCES > re_cases.txt
"""
import random, sys

rnd = random.Random(7)
patterns = sorted(set(open(sys.argv[1], encoding="utf-8").read().split("\n")) - {""})
texts = [t for t in open(sys.argv[2], encoding="utf-8").read().split("\n") if t and "\t" not in t]
extra = ["", "a", "aaa", "AbC dEf", "1,234.56 and 7/8", "$5 €6 £7", "<b>x</b> a<b c>d", "a=1 b>a (k) k)", "ﬁ Ǆ ǅ ǆ K K ſ s", "É é ÀB",
         "x" * 300, "ab " * 100, "1" * 60, "a-b-c-d-e-f-1-2-3", "AB  >", "９９ ٣٣ २२", "line\\none", "a\\tb",
         "http://a.b/c?d=e&f=g#h x@y.zz file_name.tar.gz", "Mon.-Fri. Jan-Mar 3-17 November 2026", "12:30:45 p.m. EST 9.30 to 11.30"]
# patterns the tables and tests exercise beside the ones recorded
more = [(0, r"(a|ab)(c|bcd)(d*)"), (0, r"(?P<x>a+)(?P=x)"), (2, r"(?P<x>[a-c]+)\s(?P=x)"), (0, r"(a)?(?(1)b|c)"), (0, r"x*?y+?z??"),
        (0, r"(?:a|b)*?c"), (0, r"(\d+)(?:,(\d+))*"), (0, r"(?<=a)b(?!c)|(?<!a)b(?=c)"), (2, r"straße|İ|ǆ|k|s|σ"), (258, r"k|s|\w+"),
        (0, r"(a*)*b"), (0, r"(a|aa)+$"), (0, r"\bfoo\B|\Aa|z\Z|^b|c$"), (0, r"[^\W\d_]+|[\s\S]"), (0, r"a{2,3}|b{,2}c|d{2,}|e{3}|f{x}"),
        (0, r"(?i:ab)c|(?-i:d)"), (2, r"[a-f]+(?-i:[G-K]+)"), (0, r"(\w)(\w)?\2"), (0, r"((a)|(b))+"), (0, r"(?=(a+))a*b\1"),
        (0, r"[]a]+|[a\-z]+|[\]\\]+"), (0, r"\x41é\U0001F600|\101|\0"), (0, r"(?#comment)a"), (0, r"(?:(?P<n>a)|b)(?(n)c|d)")]
bad = [r"(", r")", r"a**", r"[a", r"(?P<n>a)(?P=m)", r"(?<=a+)b", r"a{3,2}", r"\q", r"(?z)", r"*a", r"a++", r"(?(1)a|b|c)", r"\8"]
for line in patterns:
    for text in rnd.sample(texts, 120) + extra:
        print(f"{line}\t{text}")
for flags, pattern in more:
    for text in ["", "abcd", "aab", "aa aa AB ab", "cb", "xyz", "1,2,3", "ab bc b", "STRASSE İ ǅ K S Σ ſ K", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaac",
                 "foo food a z b c\\n", "héllo wörld_1", "aa bcc ddd eee f{x}", "abc ABc D d", "abcGHK ABCghk", "aa aba", "ab", "aab aa", "]a a-z ]\\\\",
                 "Aé😀 A \\x00", "a", "ac bd bc"]:
        print(f"{flags}\t{pattern}\t{text}")
for pattern in bad:
    print(f"0\t{pattern}\tabc")
