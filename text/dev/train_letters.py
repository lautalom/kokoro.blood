import collections
import json
import math
import random
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import lexicon

VOWEL_SOUNDS = set("AIOWYaiuæɑɔəɛɜɪʊʌᵻᵊ")
VOWEL_LETTERS = {ord(c) - 96 for c in "aeiouy"}
OFFSETS = [-4, -3, -2, -1, 1, 2, 3, 4]
VALUES = 180
NO_SOUND = 0
LONGEST_SOUND_PER_LETTER = 3
RAREST_KEPT_SOUND = 20
SPLIT_GAIN = 4.0
HELD_OUT_WORDS = 6000


def bare(sound):
    return re.sub("[ˈˌ]", "", sound)


def training_words():
    data = Path(lexicon.importlib.util.find_spec("misaki").origin).parent / "data"
    words = {}
    for name in ("us_silver.json", "us_gold.json"):
        for word, sound in json.loads((data / name).read_text("utf-8")).items():
            sound = sound["DEFAULT"] if isinstance(sound, dict) else sound
            if sound and re.fullmatch("[A-Za-z][a-z]+", word):
                words[word.lower()] = sound.translate(lexicon.MODEL_SPELLING)
    return sorted(words.items())


def best_path(word, sounds, cost):
    n, m = len(word), len(sounds)
    plain = [bare(s) for s in sounds]
    best = [[math.inf] * (m + 1) for _ in range(n + 1)]
    took = [[0] * (m + 1) for _ in range(n + 1)]
    best[0][0] = 0
    for i in range(n):
        for j in range(m + 1):
            if best[i][j] == math.inf:
                continue
            for k in range(min(LONGEST_SOUND_PER_LETTER, m - j) + 1):
                if cost is None:
                    step = abs(j + k - (i + 1) * m / n) + (0 if k < 2 else 2 * k)
                else:
                    step = cost.get((word[i], "".join(plain[j : j + k])), 14.0)
                if best[i][j] + step < best[i + 1][j + k]:
                    best[i + 1][j + k] = best[i][j] + step
                    took[i + 1][j + k] = k
    if best[n][m] == math.inf:
        return None
    path, j = [], m
    for i in range(n, 0, -1):
        k = took[i][j]
        path.append("".join(sounds[j - k : j]))
        j -= k
    return path[::-1]


def align_part(job):
    part, cost = job
    return [(w, best_path(w, re.findall("[ˈˌ]*[^ˈˌ]", s), cost)) for w, s in part]


def align(words, pool):
    parts = [words[i::32] for i in range(32)]
    cost = None
    for _ in range(6):
        aligned = [r for part in pool.map(align_part, [(p, cost) for p in parts]) for r in part if r[1]]
        counts = collections.Counter((c, bare(s)) for w, path in aligned for c, s in zip(w, path))
        totals = collections.Counter()
        for (letter, _), n in counts.items():
            totals[letter] += n
        cost = {k: -math.log((n + 0.01) / (totals[k[0]] + 1)) for k, n in counts.items() if n > 1}
    return sorted(aligned)


def features(word, i, next_sound, vowels_after, stressed_after):
    near = [ord(word[i + o]) - 96 if 0 <= i + o < len(word) else 0 for o in OFFSETS]
    kinds = [0 if c == 0 else 1 if c in VOWEL_LETTERS else 2 for c in near]
    return near + kinds + [next_sound, min(vowels_after, 4), stressed_after]


def after(sound, state, vocab):
    next_sound, vowels, stressed = state
    if sound:
        next_sound = vocab[bare(sound)[0]]
        vowels += any(c in VOWEL_SOUNDS for c in sound)
        stressed |= "ˈ" in sound
    return next_sound, vowels, int(stressed)


def samples(aligned, vocab):
    counts = collections.Counter((c, s) for w, path in aligned for c, s in zip(w, path))
    sounds = [[] for _ in range(26)]
    for (letter, sound), n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if n >= RAREST_KEPT_SOUND:
            sounds[ord(letter) - 97].append(sound)
    index = [{s: i for i, s in enumerate(row)} for row in sounds]
    rows = [([], []) for _ in range(26)]
    for word, path in aligned:
        letters = [ord(c) - 97 for c in word]
        if any(s not in index[c] for c, s in zip(letters, path)):
            continue
        state = (NO_SOUND, 0, 0)
        for i in reversed(range(len(word))):
            rows[letters[i]][0].append(features(word, i, *state))
            rows[letters[i]][1].append(index[letters[i]][path[i]])
            state = after(path[i], state, vocab)
    return sounds, [(np.array(x), np.array(y)) for x, y in rows]


def entropy(counts):
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.where(counts > 0, counts * np.log(counts / counts.sum(-1, keepdims=True)), 0.0).sum(-1)


def grow(x, y, classes):
    counts = np.bincount(y, minlength=classes).astype(float)
    top = int(counts.argmax())
    if len(y) < 4 or counts[top] == len(y):
        return top
    width = x.shape[1]
    cells = ((np.arange(width) * VALUES)[None, :] + x) * classes + y[:, None]
    joint = np.bincount(cells.ravel(), minlength=width * VALUES * classes).reshape(-1, classes).astype(float)
    sizes = joint.sum(1)
    usable = np.flatnonzero((sizes >= 2) & (sizes <= len(y) - 2))
    if not len(usable):
        return top
    gains = entropy(counts) - entropy(joint[usable]) - entropy(counts - joint[usable])
    if gains.max() < SPLIT_GAIN:
        return top
    feature, value = divmod(int(usable[gains.argmax()]), VALUES)
    same = x[:, feature] == value
    yes, no = grow(x[same], y[same], classes), grow(x[~same], y[~same], classes)
    return yes if yes == no else (feature, value, yes, no)


def encode_tree(tree):
    if not isinstance(tree, tuple):
        return bytes([128 + tree])
    feature, value, yes, no = tree
    yes = encode_tree(yes)
    return bytes([feature, value]) + len(yes).to_bytes(2, "little") + yes + encode_tree(no)


def predict(word, trees, sounds, vocab):
    said, state = [], (NO_SOUND, 0, 0)
    for i in reversed(range(len(word))):
        letter = ord(word[i]) - 97
        node, seen = trees[letter], features(word, i, *state)
        while isinstance(node, tuple):
            node = node[2] if seen[node[0]] == node[1] else node[3]
        said.append(sounds[letter][node])
        state = after(said[-1], state, vocab)
    return "".join(reversed(said))


def blood_bytes(name, data):
    text = "".join(f"\\x{b:02x}" for b in data)
    return f'const {name}: [u8; {len(data)}] = b"{text}"\n'


def main():
    vocab = json.loads((Path(sys.prefix).parent / "model" / "config.json").read_text("utf-8"))["vocab"]
    words = training_words()
    random.Random(1).shuffle(words)
    held_out, words = words[:HELD_OUT_WORDS], words[HELD_OUT_WORDS:]
    with Pool(8) as pool:
        sounds, rows = samples(align(words, pool), vocab)
        jobs = [(x, y, max(1, len(s))) for (x, y), s in zip(rows, sounds)]
        trees = pool.starmap(grow, jobs, chunksize=1)
    exact = sum(predict(w, trees, sounds, vocab) == s for w, s in held_out)
    print(f"held-out words exact: {exact}/{len(held_out)}")

    roots, tree_bytes, sound_starts, sound_bytes = [], b"", [], b""
    for tree, row in zip(trees, sounds):
        roots.append(len(tree_bytes))
        tree_bytes += encode_tree(tree)
        sound_starts.append(len(sound_bytes))
        for sound in row:
            sound_bytes += bytes([len(sound)]) + bytes(vocab[c] for c in sound)
    print(f"tree bytes: {len(tree_bytes)}, sound bytes: {len(sound_bytes)}")
    table = "namespace kokoro_text\n\n"
    table += f"const LETTER_ROOTS: [u32; 26] = {roots}\n\n"
    table += f"const LETTER_SOUND_STARTS: [u32; 26] = {sound_starts}\n\n"
    table += blood_bytes("LETTER_SOUNDS", sound_bytes) + "\n" + blood_bytes("LETTER_TREES", tree_bytes)
    Path(__file__).resolve().parents[1].joinpath("letters_table.blood").write_text(table)


if __name__ == "__main__":
    main()
