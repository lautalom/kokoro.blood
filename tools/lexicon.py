import importlib.util
import json
import struct
import sys
from pathlib import Path

MAGIC = b"KLEXICO1"
TAGS = ["DEFAULT", "NOUN", "VERB", "ADJ", "ADV", "None", "DT", "VBD", "VBN", "VBP"]
MODEL_SPELLING = str.maketrans({"ɾ": "T", "ʔ": "t"})


def reachable_spellings(words):
    spellings = set(words)
    for word in words:
        if len(word) < 2:
            continue
        if word == word.lower():
            spellings.add(word.capitalize())
        elif word == word.capitalize():
            spellings.add(word.lower())
    return spellings


def encode_entry(word, sounds, is_silver, vocab):
    sounds = sounds if isinstance(sounds, dict) else {"DEFAULT": sounds}
    default = sounds["DEFAULT"]
    variants = [(tag, s) for tag, s in sounds.items() if tag == "DEFAULT" or s != default]
    variants.sort(key=lambda v: TAGS.index(v[0]))
    body = bytearray()
    for tag, sound in variants:
        ids = bytes(vocab[c] for c in (sound or "").translate(MODEL_SPELLING))
        body += bytes([TAGS.index(tag), len(ids)]) + ids
    key = word.encode("ascii")
    return bytes([len(key)]) + key + bytes([is_silver]) + bytes(body)


def build_lexicon() -> bytes:
    data = Path(importlib.util.find_spec("misaki").origin).parent / "data"
    gold = json.loads((data / "us_gold.json").read_text("utf-8"))
    silver = json.loads((data / "us_silver.json").read_text("utf-8"))
    config = Path(sys.prefix).parent / "model" / "config.json"
    vocab = json.loads(config.read_text("utf-8"))["vocab"]

    shadowed = reachable_spellings(gold)
    words = {w: (s, 1) for w, s in silver.items() if w not in shadowed}
    words |= {w: (s, 0) for w, s in gold.items()}

    offsets, records = [], bytearray()
    for word in sorted(words, key=lambda w: w.encode("ascii")):
        offsets.append(len(records))
        records += encode_entry(word, *words[word], vocab)
    offsets.append(len(records))
    header = MAGIC + struct.pack("<II", len(words), len(records))
    return header + struct.pack(f"<{len(offsets)}I", *offsets) + bytes(records)


if __name__ == "__main__":
    Path(sys.argv[1]).write_bytes(build_lexicon())
