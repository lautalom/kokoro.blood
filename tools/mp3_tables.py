import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WIDTHS = {1: 2, 2: 3, 3: 3, 5: 4, 6: 4, 7: 6, 8: 6, 9: 6, 10: 8, 11: 8, 12: 8, 13: 16, 15: 16, 16: 16, 24: 16}
PROTOTYPE_SIGN_CHANGES = (86, 144, 201)
CENTRE = 256
MOST_CURVATURE = 200


def array(source, name):
    body = re.search(rf"{name}\[[^\]]*\]\s*=\s*\{{([^}}]*)\}}", source).group(1)
    return [int(x) for x in body.replace("\n", " ").split(",")]


def leaves(tabs, base, word=0, length=0, node=0, bits=5):
    for prefix in range(1 << bits):
        leaf = tabs[base + node + prefix]
        if leaf < 0:
            yield from leaves(tabs, base, word << bits | prefix, length + bits, -(leaf >> 3), leaf & 7)
        else:
            used = leaf >> 8
            yield (leaf & 15, leaf >> 4 & 15), length + used, (word << bits | prefix) >> (bits - used)


def pair_codes(source):
    tabs, index = array(source, "tabs"), array(source, "tabindex")
    for table, width in WIDTHS.items():
        codes = {pair: (length, code) for pair, length, code in leaves(tabs, index[table])}
        assert sorted(codes) == [(x, y) for x in range(width) for y in range(width)], table
        assert sum(2.0**-length for length, _ in codes.values()) == 1, table
        assert len({(length, code) for length, code in codes.values()}) == width * width, table
        yield table, [codes[x, y] for x in range(width) for y in range(width)]


def quad_codes(table):
    codes = {}
    for prefix in range(1 << 6):
        leaf = table[prefix >> 2]
        if not leaf & 8:
            leaf = table[(leaf >> 3) + ((prefix & 3) << 1 >> (3 - (leaf & 3)))]
        used = leaf & 7
        codes[leaf >> 4] = (used, prefix >> (6 - used))
    assert sorted(codes) == list(range(16))
    assert sum(2.0**-length for length, _ in codes.values()) == 1
    return [codes[v] for v in range(16)]


def prototype(source):
    rows = array(source.replace("static const float g_win[]", "static const float g_win[240]"), "g_win")
    size = [0] * (CENTRE + 1)
    for row in range(15):
        for k in range(8):
            size[32 * k + row + 1] = abs(rows[16 * row + 2 * k])
            size[32 * k + 31 - row] = abs(rows[16 * row + 2 * k + 1])
    pair = re.search(r"static void mp3d_synth_pair.*?\n\}", source, re.S).group(0)
    outer, inner = (map(int, re.findall(r"\*\s*-?(\d+);", half)) for half in pair.split("z += 2;"))
    size[0 : CENTRE + 1 : 32] = [0, *sorted(outer)]
    for value, at in zip(inner, (48, 112, 176, 240, 208, 144, 80, 16)):
        size[at] = value
    signs = [-1 if sum(i >= c for c in PROTOTYPE_SIGN_CHANGES) % 2 == 0 else 1 for i in range(CENTRE + 1)]
    window = [s * v for s, v in zip(signs, size)]
    curve = window + window[-2:-4:-1]
    bend = max(abs(curve[i - 1] - 2 * curve[i] + curve[i + 1]) for i in range(1, CENTRE + 1))
    assert bend < MOST_CURVATURE, bend
    return window


def packed(codes):
    return [length << 24 | code for length, code in codes]


def blood(name, kind, values):
    lines = [f"const {name}: [{kind}; {len(values)}] = ["]
    for i in range(0, len(values), 12):
        lines.append("    " + ", ".join(map(str, values[i : i + 12])) + ",")
    return "\n".join([*lines, "]", ""])


def main():
    source = Path(sys.argv[1]).read_text()
    parts, starts = [], [0] * 32
    for table, codes in pair_codes(source):
        starts[table] = len(parts)
        parts += packed(codes)
    for table in (*range(17, 24), *range(25, 32)):
        starts[table] = starts[16 if table < 24 else 24]
    out = "\n".join([
        "namespace kokoro_mp3", "",
        blood("PAIR_CODES", "u32", parts),
        blood("PAIR_CODES_START", "u32", starts),
        blood("QUAD_CODES", "u32", packed(quad_codes(array(source, "tab32")))),
        blood("ESCAPE_BITS", "u32", array(source, "g_linbits")),
        blood("PROTOTYPE", "i32", prototype(source)),
    ])
    (ROOT / "mp3" / "tables.blood").write_text(out)


main()
