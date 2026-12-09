"""Pack dizione's data files into one TVQ1 container (raw int8 blobs) for the `phonemizer`
flash partition of the ESP32-S3 firmware.

    python tools/pack_phonemizer.py $TINY_VOCA_WEIGHTS/phonemizer out/phonemizer.bin [--compact]
"""
import struct, sys
from pathlib import Path

FILES = ("lexicon.tsv", "align.json", "g2p.json", "g2p.npz", "homographs.json")
BLOCK = 32


def pack_lexicon(tsv):
    """lexicon.tsv -> lexicon.lxc (read by dizione's Lexicon::packed), little-endian:
    "LXC1", u32 words, u32 block, u32 tokens, u32 blocks; tokens as u8 length + bytes; u32 offset
    of each block from the start of the data; data. In a block the first word is u8 length +
    bytes, the others u8 shared prefix + u8 suffix length + suffix; each word is followed by
    u8 phone count + one byte per phone (an index into the tokens). Words in byte order; of two
    lines for one word the later one wins, as in Lexicon::index."""
    rows = {}
    for line in tsv.split(b"\n"):
        line = line.rstrip(b"\r")
        if b"\t" in line:
            word, value = line.split(b"\t", 1)
            rows[word] = value
    words = sorted(rows)
    phones = [rows[w].split(b" ") for w in words]
    tokens = sorted({t for p in phones for t in p})
    if len(tokens) > 255 or any(b" ".join(p) != rows[w] for w, p in zip(words, phones)):
        raise ValueError("lexicon does not fit the packed format")
    code = {t: i for i, t in enumerate(tokens)}
    data, offsets = bytearray(), []
    for i, (w, p) in enumerate(zip(words, phones)):
        if len(w) > 255 or len(p) > 255:
            raise ValueError(f"entry too long: {w!r}")
        if i % BLOCK == 0:
            offsets.append(len(data))
            data += bytes([len(w)]) + w
        else:
            prev = words[i - 1]
            n = 0
            while n < min(len(w), len(prev), 255) and w[n] == prev[n]:
                n += 1
            data += bytes([n, len(w) - n]) + w[n:]
        data += bytes([len(p)]) + bytes(code[t] for t in p)
    head = b"LXC1" + struct.pack("<IIII", len(words), BLOCK, len(tokens), len(offsets))
    head += b"".join(bytes([len(t)]) + t for t in tokens)
    return head + struct.pack(f"<{len(offsets)}I", *offsets) + bytes(data)


def pack_g2p(npz_bytes):
    """g2p.npz -> g2p.q8 (dizione::parse_q8): matrices int8 with one scale per row (0.7% of
    words predicted differently from float32), everything else float32."""
    import io
    import numpy as np
    arrays = np.load(io.BytesIO(npz_bytes))
    out = bytearray(b"G2Q1" + struct.pack("<I", len(arrays.files)))
    for name in arrays.files:
        a = arrays[name].astype(np.float32)
        out += bytes([len(name)]) + name.encode() + bytes([a.ndim]) + struct.pack(f"<{a.ndim}I", *a.shape)
        if a.ndim == 2 and name != "slot":
            mx = np.abs(a).max(1).astype(np.float32)
            scale = np.where(mx > 0, mx / np.float32(127), np.float32(1)).astype(np.float32)
            q = np.clip(np.round(a / scale[:, None]), -127, 127).astype(np.int8)
            out += b"\x01" + scale.astype("<f4").tobytes() + q.tobytes()
        else:
            out += b"\x00" + a.astype("<f4").tobytes()
    return bytes(out)


args = [a for a in sys.argv[1:] if not a.startswith("--")]
src, dst = Path(args[0]), Path(args[1])
blobs = [(name, (src / name).read_bytes()) for name in FILES]
if "--compact" in sys.argv:     # lexicon.lxc instead of lexicon.tsv: smaller, nothing to index at startup
    blobs[0] = ("lexicon.lxc", pack_lexicon(blobs[0][1]))
    blobs[3] = ("g2p.q8", pack_g2p(blobs[3][1]))
offset = (16 + 96 * len(blobs) + 15) & ~15
entries, placed = [], []
for name, data in blobs:
    entries.append(struct.pack("<64sII4III", name.encode(), 1, 1, len(data), 1, 1, 1, offset, len(data)))
    placed.append((offset, data))
    offset = (offset + len(data) + 15) & ~15
with open(dst, "wb") as f:
    f.write(b"TVQ1" + struct.pack("<III", 1, len(blobs), 0) + b"".join(entries))
    for off, data in placed:
        f.write(b"\0" * (off - f.tell()))
        f.write(data)
print(f"{dst}: {offset / 1e6:.2f} MB, {', '.join(n for n, _ in blobs)}")
