import collections
import difflib
import sys
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore")
torch.jit.script = getattr(torch.jit, "script", lambda f: f)
from misaki import en, espeak

HERE = Path(__file__).resolve().parent
HELD_OUT_EVERY = 4


def edits(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        before, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            before, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, before + (x != y))
    return row[-1]


def word_pairs(want, got):
    want, got = want.split(), got.split()
    for op, a, b, c, d in difflib.SequenceMatcher(None, want, got, autojunk=False).get_opcodes():
        if op == "equal":
            yield from zip(want[a:b], got[c:d])
        else:
            for i in range(max(b - a, d - c)):
                yield (want[a + i] if a + i < b else ""), (got[c + i] if c + i < d else "")


def report(name, rows):
    pairs = [(line, p) for line, want, got in rows for p in word_pairs(want, got)]
    words = sum(len(want.split()) for _, want, _ in rows)
    exact = sum(a == b for _, (a, b) in pairs)
    wrong = sum(edits(want, got) for _, want, got in rows)
    total = sum(len(want) for _, want, _ in rows)
    whole = sum(want == got for _, want, got in rows)
    print(f"{name}: {len(rows)} sentences, {whole} identical")
    print(f"  words exact {exact}/{words} = {exact / words:.4f}")
    print(f"  phoneme error rate {wrong}/{total} = {wrong / total:.4f}")
    return collections.Counter((line, a, b) for line, (a, b) in pairs if a != b)


def main():
    lines = (HERE / "sentences.txt").read_text("utf-8").splitlines()
    g2p = en.G2P(trf=False, british=False, fallback=espeak.EspeakFallback(british=False), unk="")
    want = [g2p(line)[0].strip() for line in lines]
    got = Path(sys.argv[1]).read_text("utf-8").splitlines()
    assert len(got) == len(lines), (len(got), len(lines))
    rows = list(zip(lines, want, got))
    tuned = [r for i, r in enumerate(rows) if i % HELD_OUT_EVERY != 3]
    held_out = [r for i, r in enumerate(rows) if i % HELD_OUT_EVERY == 3]
    for (line, a, b), n in report("tuned", tuned).items():
        print(f"    {a or '-'}  ->  {b or '-'}    | {line}")
    report("held out", held_out)


if __name__ == "__main__":
    main()
