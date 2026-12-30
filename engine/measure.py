import argparse
import pathlib
import re
import statistics
import subprocess
import time

LAUNCHES = 15
MEMORY_LAUNCHES = 3
STEADY_ROUNDS = 9


def launch(binary, weights, batch, rounds, *prefix):
    start = time.perf_counter()
    done = subprocess.run([*prefix, binary, weights, "af_heart", batch, "-", str(rounds)], capture_output=True, text=True, check=True)
    wall = (time.perf_counter() - start) * 1000
    opened = float(re.search(r"open_ms (\S+)", done.stdout)[1])
    rounds = [(float(a), float(b)) for a, b in re.findall(r"synthesize_ms (\S+) audio_seconds (\S+)", done.stdout)]
    return wall, opened, rounds, done.stderr


def summary(values):
    return f"median {statistics.median(values):.1f}  min {min(values):.1f}  max {max(values):.1f}"


def main():
    root = pathlib.Path(__file__).resolve().parent.parent.parent / ".kokoro-dev"
    parser = argparse.ArgumentParser()
    parser.add_argument("binary")
    parser.add_argument("--weights", default=root / "weights.bin")
    parser.add_argument("--ref", type=pathlib.Path, default=root / "ref")
    args = parser.parse_args()

    def go(name, rounds, *prefix):
        return launch(args.binary, args.weights, args.ref / f"{name}.txt", rounds, *prefix)

    go("short", 1)
    runs = [go("short", 1) for _ in range(LAUNCHES)]
    print(f"short, launch to exit with audio in memory, ms: {summary([r[0] for r in runs])}")
    print(f"open with a warm shader cache, ms:              {summary([r[1] for r in runs])}")
    print(f"first synthesis in a process, ms:               {summary([r[2][0][0] for r in runs])}")
    for name in ("short", "long", "batch60"):
        rounds = go(name, STEADY_ROUNDS + 1)[2]
        steady = [r[0] for r in rounds[1:]]
        seconds = rounds[0][1]
        print(f"{name}: first {rounds[0][0]:.1f} ms, later {summary(steady)} ms for {seconds} s of audio, {seconds * 1000 / statistics.median(steady):.0f} audio seconds per second")
        used = [go(name, 1, "/usr/bin/time", "-l")[3] for _ in range(MEMORY_LAUNCHES)]
        for label in ("maximum resident set size", "peak memory footprint"):
            print(f"  {label}, MB: {summary([int(re.search(rf'(\d+)\s+{label}', u)[1]) / 1e6 for u in used])}")


main()
