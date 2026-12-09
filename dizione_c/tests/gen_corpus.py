"""Builds the corpus of the equivalence gate (see gate.sh). One input per line; \\n \\t \\\\ \\xHH are
escapes the probes undo. Deterministic (fixed seed).

    python gen_corpus.py PHONEMIZER_DIR DIZIONE_CPP_DIR OUT_DIR
"""
import json, random, re, sys
from pathlib import Path

data, cpp, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
rnd = random.Random(20261209)


def esc(text):
    return text.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t")


def write(name, lines, raw=()):
    """`raw` lines are written as they are: they hold escapes (bytes that are not UTF-8)."""
    lines = [esc(line) for line in lines] + list(raw)
    (out / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{name}: {len(lines)} lines")


# ---- every dictionary word: as written, capitalised, with an ending
words = []
for line in (data / "lexicon.tsv").read_bytes().split(b"\n"):
    line = line.rstrip(b"\r")
    if b"\t" in line:
        words.append(line.split(b"\t", 1)[0].decode("utf-8", "replace"))
words = sorted(set(words))
write("words.txt", words)
write("words_cap.txt", [w[:1].upper() + w[1:] for w in words])
write("words_suffix.txt", [w + ("s", "ed", "ing")[i % 3] for i, w in enumerate(words)])
plain = [w for w in words if w.isalpha() and w.isascii()]
common = [w for w in plain if 2 < len(w) < 9]

# ---- sentences
S = []
homographs = json.loads((data / "homographs.json").read_text(encoding="utf-8"))
hwords = sorted(homographs["words"])
frames = ["I {w} it yesterday.", "To {w} or not.", "The {w} is here.", "They {w} here now.", "A {w} show was on.",
          "She will {w} the book.", "He has {w} them all.", "We must not {w}.", "Their {w} was very long.", "Did you {w} that?",
          "It was a {w}, I think.", "{W} it again!", "the {w}s of the year", "well-{w} people", "{w}", "{W}",
          "Please {w} me the {w}.", "I have never {w} such a {w} before, and they {w}s often.", "{w}-up", "in the {w}"]
for w in hwords + ["read", "lead", "wind", "live", "tear", "bass", "bow", "close", "use", "record", "present", "object"]:
    for f in frames:
        S.append(f.format(w=w, W=w.capitalize()))
for w in homographs.get("plural_bases", []):
    S += [f"The {w}s are here.", f"He {w}s it.", f"{w}s"]

cur = ["$", "£", "€", "¥", "₹", "USD ", "EUR ", "GBP ", "JPY ", "INR ", "CHF ", "CAD ", "AUD ", "CNY "]
units = ["km", "cm", "mm", "m", "ft", "mi", "yd", "in", "kg", "g", "lb", "lbs", "oz", "mph", "km/h", "kph", "°C", "°F", "GB", "MB",
         "KB", "TB", "ms", "s", "min", "h", "hrs", "Hz", "kHz", "MHz", "GHz", "V", "W", "kW", "kWh", "mA", "A", "ml", "l", "L", "%",
         "px", "dB", "mg", "m²", "m³", "km²", "ft2", "m2", "cm3", "\"", "'", "K", "M", "bn", "k"]
months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December", "Jan", "Feb", "Mar", "Apr", "Jun", "Jul", "Aug", "Sept", "Sep", "Oct", "Nov", "Dec"]
days = ["Monday", "Tuesday", "Wed", "Thu", "Thurs", "Fri", "Sat", "Sun", "Mon", "Tues"]
ctx = ["call", "dial", "my number is", "the code is", "PIN", "order", "ticket", "ref.", "Ref. No.", "serial number", "account",
       "tracking number", "enter", "in", "since", "by", "around", "version", "python", "iOS", "Windows", "the ratio is", "odds of",
       "it lasted", "the video is", "open", "the window is", "due", "on", "until", "card expires", "room", "flight", "RTX", "ISO",
       "about", "over", "under", "nearly", "exactly", "No.", "p.", "vol.", "est.", "max.", "approx.", "the year", "class of", ""]
after = ["", ".", " people", " items", " miles", " percent", " today", " long", " was good", "!", "?", ", then", " and more",
         " users", " is fine", " to go", " %", " million", " billion", " thousand", "th", "s", "x", " or so", ")"]


def num():
    k = rnd.randrange(22)
    if k == 0: return str(rnd.randrange(0, 20))
    if k == 1: return str(rnd.randrange(0, 1000))
    if k == 2: return str(rnd.randrange(1000, 2100))
    if k == 3: return str(rnd.randrange(0, 10 ** rnd.randrange(1, 24)))
    if k == 4: return f"{rnd.randrange(1, 999)},{rnd.randrange(0, 999):03d}"
    if k == 5: return f"{rnd.randrange(1, 999)},{rnd.randrange(0, 999):03d},{rnd.randrange(0, 999):03d}"
    if k == 6: return f"{rnd.randrange(0, 999)}.{rnd.randrange(0, 9999)}"
    if k == 7: return f".{rnd.randrange(0, 99)}"
    if k == 8: return f"-{rnd.randrange(0, 999)}"
    if k == 9: return "0" * rnd.randrange(1, 3) + str(rnd.randrange(0, 999))
    if k == 10: return f"{rnd.randrange(1, 99)},{rnd.randrange(0, 99)}"
    if k == 11: return f"{rnd.randrange(1, 9)}.{rnd.randrange(0, 999):03d},{rnd.randrange(0, 99):02d}"
    if k == 12: return f"{rnd.randrange(1, 999)} {rnd.randrange(0, 999):03d} {rnd.randrange(0, 999):03d}"
    if k == 13: return f"{rnd.randrange(1, 32)}{rnd.choice(['st', 'nd', 'rd', 'th'])}"
    if k == 14: return f"{rnd.randrange(1, 12)}/{rnd.choice([2, 3, 4, 5, 6, 8, 10, 16, 7, 12, 100, 31])}"
    if k == 15: return f"{rnd.randrange(1, 9)} {rnd.randrange(1, 9)}/{rnd.choice([2, 3, 4, 8, 16])}"
    if k == 16: return rnd.choice("½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅐⅛⅜⅝⅞⅑⅒") if rnd.random() < .5 else str(rnd.randrange(1, 9)) + rnd.choice("½¼¾⅓")
    if k == 17: return f"{rnd.randrange(1, 2100)}-{rnd.randrange(1, 2100)}"
    if k == 18: return f"{rnd.randrange(1, 99)}–{rnd.randrange(1, 99)}"
    if k == 19: return f"{rnd.randrange(1900, 2030)}s" if rnd.random() < .5 else f"'{rnd.randrange(10, 99)}s"
    if k == 20: return f"{rnd.randrange(2, 20)}^{rnd.randrange(2, 9)}"
    return f"{rnd.randrange(1, 300)}x"


def date():
    d, m, y = rnd.randrange(1, 32), rnd.randrange(1, 14), rnd.choice([1999, 2024, 2026, 26, 5, 1885, 2101])
    k = rnd.randrange(14)
    mo = rnd.choice(months)
    if k == 0: return f"{m}/{d}/{y}"
    if k == 1: return f"{d}/{m}/{y}"
    if k == 2: return f"{y}-{m:02d}-{d:02d}"
    if k == 3: return f"{d}.{m}.{y}"
    if k == 4: return f"{mo} {d}, {y}"
    if k == 5: return f"{d} {mo} {y}"
    if k == 6: return f"{mo}. {d}{rnd.choice(['st', 'nd', 'rd', 'th', ''])}"
    if k == 7: return f"{d}{rnd.choice(['st', 'th', ''])} {mo}."
    if k == 8: return f"{d}-{rnd.randrange(1, 32)} {mo} {y}"
    if k == 9: return f"{mo} {d}-{rnd.randrange(1, 32)}"
    if k == 10: return f"{m:02d}/{d:02d}"
    if k == 11: return f"{rnd.choice(days)}-{rnd.choice(days)}"
    if k == 12: return f"{rnd.choice(days)}. – {rnd.choice(months)}."
    return f"{y}/{m}/{d}"


def clock():
    h, m, s = rnd.randrange(0, 30), rnd.randrange(0, 60), rnd.randrange(0, 60)
    half = rnd.choice(["", "", " am", "pm", " a.m.", " p.m.", "AM", " PM", " P.M"])
    zone = rnd.choice(["", "", "", " EST", " UTC", " PT", " CEST"])
    k = rnd.randrange(8)
    if k == 0: return f"{h}:{m:02d}{half}{zone}"
    if k == 1: return f"{h}:{m:02d}:{s:02d}{half}"
    if k == 2: return f"{h % 13}{half or 'pm'}{zone}"
    if k == 3: return f"{h}.{rnd.choice(['00', '15', '30', '45'])} to {rnd.randrange(1, 24)}.{rnd.choice(['00', '15', '30', '45'])}"
    if k == 4: return f"{h % 13}:{m:02d}-{rnd.randrange(1, 13)}:{m:02d}{half}"
    if k == 5: return f"{rnd.randrange(1, 200)}:{rnd.randrange(1, 20)}"
    if k == 6: return f"{h % 13}.{m:02d} pm"
    return f"{rnd.randrange(25, 99)}:{m:02d}"


def money():
    c = rnd.choice(cur)
    amount = rnd.choice([f"{rnd.randrange(0, 2000)}", f"{rnd.randrange(0, 99)}.{rnd.randrange(0, 99):02d}", f"{rnd.randrange(1, 999)},{rnd.randrange(0, 999):03d}",
                         f"{rnd.randrange(1, 99)}.{rnd.randrange(1, 9)}", f"{rnd.randrange(1, 99)},{rnd.randrange(0, 99):02d}", "1", "0.01", "1.01", "0.5",
                         f"{rnd.randrange(1, 99)}.{rnd.randrange(0, 999):03d}", f"{rnd.randrange(1, 999)} {rnd.randrange(0, 999):03d}"])
    scale = rnd.choice(["", "", "", "k", "K", "m", "M", "bn", "B", " million", " billion", " thousand", " trillion"])
    k = rnd.randrange(6)
    if k == 0: return f"{c}{amount}{scale}"
    if k == 1: return f"-{c}{amount}"
    if k == 2: return f"{c}-{amount}"
    if k == 3: return f"{amount} {c.strip()}"
    if k == 4: return f"{amount}{c.strip()}"
    return f"{amount}¢" if rnd.random() < .3 else f"{rnd.randrange(1, 50)}-{rnd.randrange(1, 90)} {c.strip()}"


def unit():
    u = rnd.choice(units)
    n = rnd.choice([num(), str(rnd.randrange(0, 500)), "1", "1.0", f"{rnd.randrange(1, 99)},{rnd.randrange(1, 9)}", f"{rnd.randrange(1, 9)}-{rnd.randrange(10, 99)}"])
    return f"{n}{rnd.choice(['', ' '])}{u}{rnd.choice(['', '', '.', ' x 3 m', ' × 4 metres'])}"


def ip():
    k = rnd.randrange(5)
    if k == 0: return ".".join(str(rnd.randrange(0, 256)) for _ in range(4))
    if k == 1: return ".".join(str(rnd.randrange(0, 256)) for _ in range(4)) + f":{rnd.randrange(1, 65535)}"
    if k == 2: return f"192.168.{rnd.randrange(0, 256)}.{rnd.randrange(0, 256)}/24"
    if k == 3: return f"v{rnd.randrange(0, 20)}.{rnd.randrange(0, 200)}.{rnd.randrange(0, 20)}" + rnd.choice(["", "-3", "-rc1"])
    return f"{rnd.randrange(0, 20)}.{rnd.randrange(0, 200):02d}"


def phone():
    a, b, c = rnd.randrange(200, 999), rnd.randrange(100, 999), rnd.randrange(0, 9999)
    return rnd.choice([f"({a}) {b}-{c:04d}", f"{a}-{b}-{c:04d}", f"+1 {a} {b} {c:04d}", f"1-800-{b}-{c:04d}", f"{b}-{c:04d}", f"+44 20 7946 {c:04d}",
                       f"{a}.{b}.{c:04d}", f"0{a} {b} {c:04d}", f"9-1-1", f"{a} {b} {c:04d}", f"+49 30 {b}{c}", f"00{a}{b}{c}"])


def web():
    w = rnd.choice(common)
    return rnd.choice([f"https://www.{w}.com/{rnd.choice(common)}/index.html", f"www.{w}.org", f"{w}@{rnd.choice(common)}.co.uk", f"{w}.{rnd.choice(common)}@gmail.com",
                       f"http://{w}.io:8080/a_b?x=1&y=2", f"{w}_{rnd.randrange(1, 99)}.pdf", f"/usr/lib/{w}.so.6", f"~/docs/{w}-final.docx", f"{w}.txt", f"{w}.PY",
                       f"C:/{w}/setup.exe", f"ftp.{w}.net", f"{w}.tar.gz", f"report_{rnd.randrange(1990, 2030)}.xlsx", f"{w}.js.", f"the end.Then {w}"])


def code():
    L = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    r = lambda n: "".join(rnd.choice(L) for _ in range(n))
    d = lambda n: "".join(rnd.choice("0123456789") for _ in range(n))
    return rnd.choice([f"{r(2)}-{d(4)}-{r(1)}", f"#{r(1)}{d(1)}-{d(4)}", f"{d(2)}-{d(3)}-{d(4)}", f"{r(3)}{d(3)}", f"{d(2)}{r(1)}", f"{r(1)}{d(1)}{r(1)}", f"PS{d(1)}",
                       f"{r(2)} {d(4)} {d(4)} {d(2)}", f"{d(4)} {d(4)} {d(4)} {d(4)}", f"COVID-{d(2)}", f"SAVE-{d(2)}", f"{r(1)}-{d(2)}", f"{d(1)}-in-{d(1)}", f"{d(2)}-year-old",
                       f"F-{d(2)}s", f"{r(2)}{d(4)}{r(2)}", f"{d(3)}/{d(2)}/{d(4)}/{d(1)}", f"{r(4)}-{d(3)}", f"{d(1)}-D", f"{d(4)}p", f"1080p", f"720i", f"{d(1)}G", f"mp{d(1)}",
                       f"h{d(3)}", f"gr8", f"b4", f"2day", f"l8r", f"w/o", f"w/ you", f"n/a", f"24/7", f"50/50", f"i18n", f"{r(2)} {d(3)} {d(3)} {r(2)}", f"IN {d(4)} {d(3)} {d(3)}"])


words_of = lambda n: " ".join(rnd.choice(common) for _ in range(n))
makers = [num, date, clock, money, unit, ip, phone, web, code]
for i in range(9000):
    make = makers[i % len(makers)]
    lead = rnd.choice(ctx)
    text = f"{lead} {make()}{rnd.choice(after)}".strip()
    k = rnd.randrange(6)
    if k == 0: text = f"{words_of(rnd.randrange(1, 4)).capitalize()} {text}."
    elif k == 1: text = f"{text} {words_of(rnd.randrange(1, 4))} {make()}."
    elif k == 2: text = f"{text}, {rnd.choice(makers)()} {words_of(2)}; {rnd.choice(makers)()}!"
    elif k == 3: text = text.upper() if rnd.random() < .3 else text
    S.append(text)

abbr = ["Mr. Smith", "Mrs. Jones went.", "Dr. Who lives on Elm Dr. today.", "St. Peter and Main St. are near.", "e.g. this", "i.e. that", "U.S.A. is big. The end.", "a.m. and p.m.",
        "No. 5", "no. it is not", "vs. them", "etc. And more", "Prof. X", "Gen. Lee", "approx. 5", "est. 1885", "Est. arrival", "max. load", "min. 3", "Jan. 5", "Sat. morning",
        "he sat. Then", "Mt. Fuji", "Inc. and Ltd.", "Ph.D. student", "U.K. law", "the U.N. said", "J. R. R. Tolkien", "A. B. Smith", "NASA and FBI and CIA", "UNESCO", "the EU and UK",
        "IT dept.", "AI is here", "iOS and macOS", "eSIM", "iPhone", "YouTube", "JavaScript", "McDonald", "O'Brien's", "rock 'n' roll", "'tis the season", "'em", "don't won't can't",
        "it's they're we've I'd", "the dogs' bowls", "James's", "sooo good", "heyyy", "cooool", "alll", "mmm", "hmm", "Sss", "Zzzz", "Sh! Ss! Tsk!", "the ss", "mm:ss", "k", "k, thanks",
        "see you there, k?", "i, j, k", "(k)", "k: king", "u r gr8", "lol omg brb", "idk tbh", "Plan A.", "vitamin A", "a plan. A dog", "World War II", "Henry VIII", "Chapter IV",
        "Louis XIV", "Type II", "Part III", "x = 5", "a=10", "b>a", "k = k + 1", "(a)", "f(a, b)", "a) the first point", "67 > 66", "see if b>a", "for n > 4", "x<5", "p<.05",
        "File>Open", "a >= b", "a != b", "x ≤ 3", "y ≥ 2", "z ≠ 0", "π ≈ 3.14", "√16 = 4", "∞", "5 × 4", "6 ÷ 2", "±5", "©2024", "§5", "20°", "A&B", "me@you", "1+1=2", "100%",
        "<b>bold</b>", "<your name>", "Vec<u64>", "map<int, int>", "f(x) > 0", "a[i] < b", "$x = 2$", "$3 + 5 = 8$", "10-3=7", "2024-11-15", "M-L", "XS-XXL", "S-M", "#5", "#A7",
        "#hashtag", "~5", "RTX 4070 Ti", "{HH AH0 L OW1}", "hello{HH AH0 L OW1}", "{h ə l ˈoʊ}", "{name}", "{1, 2, 3}", "x_{i}", "{n}", "{bad symbols here}", "{t ˈə}",
        "résumé", "exposé", "café", "naïve", "façade", "Zoë", "Ærø", "straße", "œuvre", "Łódź", "smörgåsbord", "piñata", "jalapeño", "São Paulo", "résumés",
        "“Hello,” she said — ‘really’… yes.", "He said: \"no!\" (maybe)", "Wait... what?!", "a -- b", "a - b", "well-known", "state-of-the-art", "re-enter", "x-ray",
        "I ❤️ you 😀", "😀", "👍🏽 ok", ":) :-( ;) :D <3 ^_^", "you<3", "=)", "y=(a+b)", "→ next", "1½ cups", "2¼", "m² and m³", "10 m²", "5 km²", "H₂O", "x² + y²", "ﬁne ﬂow",
        "１２３", "٣ apples", "Ⅷ", "①", "ǅ", "ΑΒΓ σς ΣΑΣ", "İstanbul", "ß", "ŉ", "한글", "日本語 text", "Привет world", "a\u00a0b", "a\u200bb", "tab\there", "line\nbreak", "\ufeffbom",
        "ALL CAPS TEXT HERE NOW", "THE END IS NEAR", "IN 2019 150 PEOPLE CAME", "Mixed CASE Words HERE", "USA", "US", "it", "IT", "us", "LED", "led", "SAT", "sat", "RIP",
        "coronavirus", "rotaviruses", "Kayleigh", "Ryleigh's", "Ashleighs", "okafor", "xkcd", "qwrtp", "zzzq", "the", "The the", "to eat", "to a", "for all", "after it", "it is", "at all",
        "of course", "a lot of", "kind of", "going to", "want to", "have to", "New York", "Los Angeles", "San Francisco", "United States", "as well as", "in order to"]
S += abbr
for a in abbr:
    S.append(f"Well, {a} is what {rnd.choice(common)} said.")
    S.append(f"{a} {rnd.choice(abbr)}")

# the examples in the C++ sources: every comment line, and the quoted strings inside comments
for path in sorted(cpp.glob("*.cpp")) + sorted(cpp.glob("*.h")):
    for line in path.read_text(encoding="utf-8").splitlines():
        if "//" not in line:
            continue
        comment = line.split("//", 1)[1].strip()
        if comment:
            S.append(comment)
            S += re.findall(r'"([^"]+)"', comment)
            S += [part.strip() for part in re.split(r"[,;:]", comment) if part.strip()]
# the tables: every row, its first column, and the first column in a sentence
table = re.findall(r'^\s+"((?:[^"\\]|\\.)*)"$', (cpp / "tables_data.inc").read_text(encoding="utf-8"), re.M)
for row in table:
    row = row.encode("utf-8").decode("unicode_escape").encode("latin-1").decode("utf-8").rstrip("\n")
    if not row.strip():
        continue
    S.append(row)
    first = re.split(r"\t+| {2,}", row.strip())[0]
    if not first.startswith("#"):
        S += [first, first.capitalize(), first.upper(), f"It is {first}.", f"{first} 5", f"5 {first}", f"5{first}", f"{first}. The next",
              f"Say {first} and {rnd.choice(common)}."]

# plain prose from dictionary words, with punctuation
marks = [",", ".", "?", "!", ";", ":", " —", "…", " (", ")", "\"", "'"]
for _ in range(2500):
    n = rnd.randrange(2, 14)
    parts = []
    for k in range(n):
        w = rnd.choice(common if rnd.random() < .8 else plain)
        r = rnd.random()
        if r < .1: w = w.capitalize()
        elif r < .13: w = w.upper()
        elif r < .16: w = w + "'s"
        elif r < .19: w = w + "-" + rnd.choice(common)
        if rnd.random() < .2: w += rnd.choice(marks)
        parts.append(w)
    S.append(" ".join(parts).capitalize() + rnd.choice([".", "?", "!", "", "..."]))
seen, sentences = set(), []
for s in S:
    if s not in seen:
        seen.add(s)
        sentences.append(s)
write("sentences.txt", sentences)

# ---- unknown words: random letters and pseudo-words
cons = ["b", "c", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "qu", "r", "s", "t", "v", "w", "x", "z", "ch", "sh", "th", "ph", "str", "bl", "gr", "ck", "ng", "rr"]
vow = ["a", "e", "i", "o", "u", "y", "ai", "ea", "ee", "oo", "ou", "ie", "au", "oa", "io"]
R = []
for i in range(2500):
    R.append("".join(rnd.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rnd.randrange(1, 16))))
for i in range(2500):
    w = "".join(rnd.choice(cons) + rnd.choice(vow) for _ in range(rnd.randrange(1, 5))) + rnd.choice(["", "", "s", "r", "n", "x", "ly", "ing", "ed", "'s", "leigh", "virus"])
    r = rnd.random()
    R.append(w.capitalize() if r < .15 else w.upper() if r < .2 else w)
R += ["a" * 40, "z" * 3, "qqqqqq", "x'y'z", "o'" + "k" * 5, "àéîõü", "çñß", "abcdefghijklmnopqrstuvwxyz" * 3]
write("random.txt", R)

# ---- the error cases
write("errors.txt", ["", " ", "   ", "\t", "\n", ".", "...", "?!", "—", "\"\"", "()", "😀", ":)", "<3", "{}", "{ }", "-", "--", "'", "''", "<>", "</p>", "\u200d",
                     "日本語", "한", "*", "_", "#", "~", "|", "\\", "^", "`", "…", "“”", "\u00a0", "\ufe0f", "/", "//"],
      raw=["\\xff", "\\xc3", "\\xf0\\x9f", "\\xed\\xa0\\x80", "ok \\xff then", "caf\\xe9"])

# ---- strings for the text probe: every code point of the first planes Python's tables differ on, and the sentences
T = [chr(c) for c in list(range(1, 0x3400)) + list(range(0xA000, 0xD800)) + list(range(0xE000, 0xE010)) + list(range(0xF900, 0x10000))
     + list(range(0x10000, 0x10800)) + list(range(0x1D400, 0x1D800)) + list(range(0x1F000, 0x1F700)) + [0x10FFFF, 0xE0001]
     if c not in (0x0A, 0x0D, 0x5C, 0x09)]
T += ["ΣΑΣ", "ΑΣ", "ΑΣ.", "Σ", "ΑΣΑ", "Α\u0301Σ", "ΣΣ ΣΣ", "ǅungla", "İi", "ŉ ǰ ΐ ﬃ", "a\u0301\u0328", "a\u0328\u0301", "\u1100\u1161\u11a8", "\uac00\u11a8", "A\u030a", "\u212b",
      "\u2126", "\u1e9b\u0323", "q\u0307\u0323", "  a  b  ", "a\x0bb\x0cc\x1cd\x85e\u2028f"]
T += sentences[::7]
write("text_probe.txt", T, raw=["\\xff\\xfe", "\\xe2\\x82", "\\xf4\\x90\\x80\\x80", "\\xc0\\x80", "\\xe0\\x80\\x80", "a\\xe2\\x82\\xacb\\xf0\\x9f\\x98\\x80"])
