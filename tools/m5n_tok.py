#!/usr/bin/env python3
"""m5n_tok.py — minimal text<->token-id bridge for the NemoChonk GGUF's built-in ggml BPE tokenizer.

Smoke-test grade: byte-level BPE with the GGUF's own vocab+merges (byte map derived from the vocab
the way llama.cpp does: single-char tokens whose utf-8 encoding is the byte), ASCII pre-tokenizer.
The GGUF declares pre="token-num3" (a custom llama.cpp pre-tokenizer not replicated here) — fine
for smoke tests; the strict correctness gate (§2.11) uses llama.cpp itself.

Caches vocab/merges to tok_cache.pkl next to this script (first run ~30 s, then instant).

Usage:
  m5n_tok.py encode "some text"        -> int32 LE token ids on stdout (for m5n --tokens)
  m5n_tok.py decode                    -> int32 LE token ids on stdin, text on stdout
  m5n_tok.py selftest                  -> encode/decode round-trip check
"""
import sys, os, re, struct, pickle

MODEL = os.environ.get("M5N_MODEL", "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf")
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tok_cache.pkl")

def load():
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    from gguf import GGUFReader
    r = GGUFReader(MODEL)
    g = lambda n: r.fields[n].contents()
    d = dict(
        toks=g("tokenizer.ggml.tokens"),
        merges=g("tokenizer.ggml.merges"),
        bos=g("tokenizer.ggml.bos_token_id"),
        eos=g("tokenizer.ggml.eos_token_id"),
        add_bos=bool(g("tokenizer.ggml.add_bos_token")),
        kind=g("tokenizer.ggml.model"),
        pre=g("tokenizer.ggml.pre"),
    )
    with open(CACHE, "wb") as f:
        pickle.dump(d, f)
    return d

_d = load()
TOKS, MERGES, BOS, EOS, ADD_BOS = _d["toks"], _d["merges"], _d["bos"], _d["eos"], _d["add_bos"]
VOCAB = {t: i for i, t in enumerate(TOKS)}
RANK = {}
for i, m in enumerate(MERGES):
    if " " in m:
        a, b = m.split(" ", 1)
        RANK[(a, b)] = i

# byte map derived from the vocab (llama.cpp style): single-char tokens whose utf-8 is the byte
BYTE_ENCODER, BYTE_DECODER = {}, {}
for i, t in enumerate(TOKS[:4096]):
    if len(t) == 1:
        b = t.encode("utf-8")
        if len(b) <= 4:
            for j in range(len(b)):
                pass
            if len(b) == 1:
                BYTE_ENCODER[b[0]] = t
                BYTE_DECODER[t] = b[0]
# fallback: GPT-2 map for bytes the vocab does not carry as single chars
_bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
for b in range(256):
    if b not in BYTE_ENCODER:
        if b in _bs:
            c = chr(b)
        else:
            c = chr(256 + b)  # private-use-ish range; only used if vocab lacks the char
        BYTE_ENCODER[b] = c
        BYTE_DECODER.setdefault(c, b)

PRE_RE = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^ \t\n\rA-Za-z0-9]+|\s+(?!\S)|\s+")

def pre_tokenize(text):
    return PRE_RE.findall(text)

def bpe_encode_word(word):
    symbols = [BYTE_ENCODER[b] for b in word.encode("utf-8")]
    if len(symbols) == 1:
        return symbols
    syms = symbols[:]
    while len(syms) > 1:
        best, bi = None, 10**9
        for a, b in zip(syms, syms[1:]):
            r = RANK.get((a, b))
            if r is not None and r < bi:
                best, bi = (a, b), r
        if best is None:
            break
        a, b = best
        out, i = [], 0
        while i < len(syms):
            if i < len(syms) - 1 and syms[i] == a and syms[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(syms[i])
                i += 1
        syms = out
    return syms

def encode(text, add_bos=None):
    ids = []
    if (ADD_BOS if add_bos is None else add_bos):
        ids.append(BOS)
    unk = VOCAB.get("<unk>", 0)
    for w in pre_tokenize(text):
        for sym in bpe_encode_word(w):
            ids.append(VOCAB.get(sym, unk))
    return ids

def decode(ids):
    out = b""
    for i in ids:
        if 0 <= i < len(TOKS):
            t = TOKS[i]
            if t.startswith("<0x"):
                continue
            for ch in t:
                out += bytes([BYTE_DECODER[ch]]) if ch in BYTE_DECODER else ch.encode("utf-8")
    return out.decode("utf-8", "replace")

def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if cmd == "encode":
        ids = encode(sys.argv[2])
        sys.stdout.buffer.write(b"".join(struct.pack("<i", t) for t in ids))
        sys.stderr.write(f"encoded {len(ids)} ids: {ids[:16]}\n")
    elif cmd == "decode":
        data = sys.stdin.buffer.read()
        ids = [struct.unpack("<i", data[i:i+4])[0] for i in range(0, len(data) - 3, 4)]
        sys.stdout.write(decode(ids))
    elif cmd == "selftest":
        print(f"model={_d['kind']} pre={_d['pre']} vocab={len(TOKS)} merges={len(MERGES)} bos={BOS} eos={EOS} add_bos={ADD_BOS}")
        for t in ["The capital of France is", " hello world", "12345", "a", " the quick brown fox", "Write a poem about GPUs."]:
            ids = encode(t, add_bos=False)
            back = decode(ids)
            ok = "OK  " if back == t else "DIFF"
            print(f"{ok} {t!r} -> {ids[:12]} -> {back!r}")

if __name__ == "__main__":
    main()
