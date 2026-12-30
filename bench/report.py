import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from run import DEFINITIONS, INPUTS, SYSTEMS

COLUMNS = [
    ("Cold start ms", "cold_start_ms", 0),
    ("First audio ms", "first_audio_ms", 0),
    ("Audio s", "audio_seconds", 1),
    ("Synthesis s", "synth_seconds", 3),
    ("RTF", "rtf", 4),
    ("First-pass RTF", "rtf_first", 4),
    ("x-realtime", "x_realtime", 1),
    ("Peak RSS MB", "peak_rss_mb", 0),
    ("Peak footprint MB", "peak_footprint_mb", 0),
]
CONSTANT_PER_SYSTEM = ["version", "device", "install_bytes", "weight_bytes"]


def only_value(records, field, context):
    values = {json.dumps(record.get(field), sort_keys=True) for record in records}
    if len(values) != 1 or values == {"null"}:
        raise SystemExit(f"{context}: expected one value for {field}, found {sorted(values)}")
    return json.loads(values.pop())


def cell(records, field, digits, context):
    values = [record.get(field) for record in records]
    if not values or not all(type(value) in (int, float) and math.isfinite(value) for value in values):
        raise SystemExit(f"{context}: no complete measurement of {field}: {values}")
    median, low, high = (f"{value:.{digits}f}" for value in (statistics.median(values), min(values), max(values)))
    return f"{median} ({low}–{high})"


def table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def render(records, systems):
    host = only_value(records, "machine", "all records")
    measured, failed = defaultdict(list), defaultdict(list)
    for record in records:
        (failed if "error" in record else measured)[record["system"], record["input"]].append(record)

    def runs_of(system):
        return [record for name in INPUTS for record in measured[system, name]]

    shown = [system for system in systems if runs_of(system)]
    for system in systems:
        if system not in shown and not any(failed[system, name] for name in INPUTS):
            raise SystemExit(f"{system}: no measured runs and no recorded failure")
    if not shown:
        raise SystemExit("no measured runs")

    loads = [record["load_average"] for system in shown for record in runs_of(system)]
    parts = [
        f"{host['chip']} ({host['model']}), {host['cores']} cores, {host['memory_bytes'] / 2**30:.0f} GB, "
        f"{host.get('os') or 'macOS {macos} ({build})'.format(**host)}. "
        f"One-minute load average before each run: {min(loads):.1f}–{max(loads):.1f}.",
        "Each cell is the median, with the lowest and highest run in brackets. MB is 10^6 bytes.",
        f"```\n{DEFINITIONS}\n```",
    ]
    sizes = []
    for system in shown:
        version, device, install, weights = (
            only_value(runs_of(system), field, system) for field in CONSTANT_PER_SYSTEM
        )
        sizes.append([system, version, device, f"{install / 1e6:.1f}", f"{weights / 1e6:.1f}"])
    parts += ["## Install size", table(["System", "Version", "Device", "Install MB", "Weights MB"], sizes)]

    for name in INPUTS:
        used = [record for system in shown for record in measured[system, name]]
        digest = only_value(used, "input_sha256", name)
        rows = []
        for system in shown:
            runs = measured[system, name]
            context = f"{system} on {name}"
            rows.append([system, len(runs), *(cell(runs, field, digits, context) for _, field, digits in COLUMNS)])
        header = ["System", "Runs", *(title for title, _, _ in COLUMNS)]
        parts += [f"## {name}.txt", f"Input SHA-256 `{digest}`.", table(header, rows)]

    failures = [
        f"- {system} on {name}, {len(failed[system, name])} failed runs: "
        f"`{failed[system, name][-1]['error'].strip().splitlines()[-1]}`"
        for system in systems
        for name in INPUTS
        if failed[system, name]
    ]
    if failures:
        parts += ["## Failed runs", "\n".join(failures)]
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Print the BENCHMARKS.md tables for a results file")
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--system", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    arguments = parser.parse_args()
    lines = arguments.jsonl.read_text(encoding="utf-8").splitlines()
    print(render([json.loads(line) for line in lines], arguments.system), end="")
