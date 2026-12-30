import argparse
import pathlib
import struct
import subprocess
import sys
import tempfile
import zlib

import numpy as np

ENGINE = pathlib.Path(__file__).resolve().parent
FIXTURES = ["tiny", "short", "sentence", "long"]
SPEEDS = [0.25, 0.7, 1.5, 4.0]
VOICE = "af_heart"
TARGET_CORR = 0.99
SAME_WEIGHTS_CORR = 0.998
SAME_WEIGHTS_CORR_AT_ANY_SPEED = 0.99
INDEX_OFFSET_FIELD = 16
INDEX_CRC_FIELD = 40
FIRST_DIM_FIELD = 72


def run(binary, *args):
    return subprocess.run([binary, *map(str, args)], capture_output=True, text=True)


def compare(a, b):
    a, b = a.astype("f8"), b.astype("f8")
    noise = np.square(a - b).sum()
    return np.corrcoef(a, b)[0, 1], 10 * np.log10(np.square(b).sum() / noise) if noise else np.inf


def spoken(prefix, i):
    durations = np.array(pathlib.Path(f"{prefix}.{i}.durations").read_text().split(), dtype=int)
    return np.fromfile(f"{prefix}.{i}.f32", "<f4"), durations


def numerical_gates(binary, weights, ref, tmp):
    failures = []
    jobs = [*FIXTURES, "mixed"]
    for name in jobs:
        done = run(binary, weights, VOICE, ref / f"{name}.txt", tmp / name, 1, 1)
        if done.returncode:
            sys.exit(f"{name}: {done.stderr}")
    print("fixture   durations  engine/torch         fp16 torch/torch     engine/fp16 torch    batched-alone")
    for i, name in enumerate(FIXTURES):
        truth = np.load(ref / f"{name}.npz")
        audio, durations = spoken(tmp / name, 0)
        together, together_durations = spoken(tmp / "mixed", i)
        equal = np.array_equal(durations, truth["durations"].ravel())
        flips = int((truth["fp16_durations"].ravel() != truth["durations"].ravel()).sum())
        exact = compare(audio, truth["audio"].ravel())
        rounded = compare(truth["fp16_audio"].ravel(), truth["audio"].ravel())
        against_rounded = compare(audio, truth["fp16_audio"].ravel())
        alike = np.array_equal(durations, together_durations) and np.array_equal(audio, together)
        difference = 0.0 if alike else np.abs(audio - together).max() if len(audio) == len(together) else np.inf
        pairs = "  ".join(f"{c:.6f} {s:6.2f} dB  " for c, s in (exact, rounded, against_rounded))
        print(f"{name:9} {'equal' if equal else 'DIFFER':9}  {pairs}{difference}   (fp16 flips {flips})")
        if not equal:
            failures.append(f"{name}: durations differ from PyTorch")
        if not alike:
            failures.append(f"{name}: batched differs from alone")
        if against_rounded[0] < SAME_WEIGHTS_CORR:
            failures.append(f"{name}: engine is further than {SAME_WEIGHTS_CORR} from PyTorch on the same weights")
        if exact[0] < TARGET_CORR:
            print(f"          below the {TARGET_CORR} target against exact PyTorch")
    return failures


def speed_gates(binary, weights, ref, tmp):
    failures = []
    for speed in SPEEDS:
        run(binary, weights, VOICE, ref / "mixed.txt", tmp / f"mixed@{speed}", 1, speed)
        for i, name in enumerate(FIXTURES):
            truth = np.load(ref / f"{name}@{speed}.npz")
            audio, durations = spoken(tmp / f"mixed@{speed}", i)
            equal = np.array_equal(durations, truth["durations"].ravel())
            corr, snr = compare(audio, truth["audio"].ravel()) if equal else (0, 0)
            print(f"{name:9} at speed {speed:<4}  {'equal' if equal else 'DIFFER':9}  {corr:.6f} {snr:6.2f} dB")
            if corr < SAME_WEIGHTS_CORR_AT_ANY_SPEED:
                failures.append(f"{name} at speed {speed}: too far from PyTorch on the same weights")
    return failures


def damaged_files(weights, tmp):
    good = weights.read_bytes()
    index_offset, index_bytes = struct.unpack_from("<QQ", good, INDEX_OFFSET_FIELD)
    middle_data = len(good) // 2

    def edit(at, value):
        data = bytearray(good)
        data[at] = value
        return data

    def resealed(at, values):
        data = bytearray(good)
        data[index_offset + at : index_offset + at + len(values)] = values
        crc = zlib.crc32(data[index_offset : index_offset + index_bytes])
        struct.pack_into("<I", data, INDEX_CRC_FIELD, crc)
        return data

    first, second = struct.unpack_from("<2I", good, index_offset + FIRST_DIM_FIELD)

    cases = {
        "empty": (b"", "speak"),
        "header only": (good[:64], "speak"),
        "cut in half": (good[: len(good) // 2], "speak"),
        "one page short": (good[:-16384], "speak"),
        "wrong magic": (edit(0, ord("X")), "speak"),
        "version 2": (edit(8, 2), "speak"),
        "index byte": (edit(index_offset + 1, good[index_offset + 1] ^ 1), "speak"),
        "renamed tensor": (resealed(0, b"~"), "speak"),
        "reshaped tensor": (resealed(FIRST_DIM_FIELD, struct.pack("<2I", second, first)), "speak"),
        "data byte": (edit(middle_data, good[middle_data] ^ 1), "verify"),
    }
    for name, (data, command) in cases.items():
        path = tmp / "damaged.bin"
        path.write_bytes(data)
        yield name, path, command


def refusal_gates(binary, weights, ref, tmp):
    failures = []

    def refused(name, done):
        clear = done.returncode == 1 and done.stderr.startswith("kokoro_dev: ")
        print(f"{name:15} exit {done.returncode}  {done.stderr.strip()[:150]}")
        if not clear:
            failures.append(f"{name}: no clear error")

    for name, path, command in damaged_files(weights, tmp):
        args = ["verify", path] if command == "verify" else [path, VOICE, ref / "tiny.txt", "-", 1, 1]
        refused(name, run(binary, *args))
    refused("missing file", run(binary, tmp / "absent.bin", VOICE, ref / "tiny.txt", "-", 1, 1))
    refused("unknown voice", run(binary, weights, "nobody", ref / "tiny.txt", "-", 1, 1))
    whole = run(binary, "verify", weights)
    print(f"{'intact file':15} exit {whole.returncode}  {(whole.stdout + whole.stderr).strip()}")
    if whole.returncode:
        failures.append("the intact file is refused")
    return failures


def main():
    root = ENGINE.parent.parent / ".kokoro-dev"
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=pathlib.Path)
    parser.add_argument("--weights", type=pathlib.Path, default=root / "weights.bin")
    parser.add_argument("--ref", type=pathlib.Path, default=root / "ref")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        failures = numerical_gates(args.binary, args.weights, args.ref, tmp)
        failures += speed_gates(args.binary, args.weights, args.ref, tmp)
        failures += refusal_gates(args.binary, args.weights, args.ref, tmp)
    print("\n".join(f"FAIL {f}" for f in failures) or "all gates pass")
    sys.exit(bool(failures))


main()
