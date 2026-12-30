import argparse
import datetime
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import wav

BENCH = Path(__file__).resolve().parent
DEV = BENCH.parents[1] / ".kokoro-dev"
INPUTS = ["short", "article", "chapter"]
OURS = "kokoro.blood"
VENVS = {
    "pytorch-cpu": "venv-torch",
    "pytorch-mps": "venv-torch",
    "onnx-cpu": "venv-onnx",
    "onnx-coreml": "venv-onnx",
}
SYSTEMS = [OURS, *VENVS]
SAMPLE_RATE = 24000
BENCH_FIELDS = ["ready_ns", "first_audio_ns", "report_ns", "synth_first_ns", "synth_repeat_ns", "audio_samples"]
IS_LINUX = sys.platform == "linux"
OFFLINE = {"HF_HUB_OFFLINE": "1", "PYTORCH_ENABLE_MPS_FALLBACK": "1"}

DEFINITIONS = """\
cold start      process launch until the model is loaded and ready
first audio     process launch until the first samples are available to the caller, first pass
first pass      text in hand to last samples, no warm-up, text processing included
repeat pass     the same work again in the same process; RTF and x-realtime use this pass
RTF             synthesis seconds / audio seconds; x-realtime is its inverse
peak memory     /usr/bin/time -l around the whole process, both passes; the footprint also gets
                GPU memory the program reports because the system does not charge it;
                on Linux the kernel's own count for the process replaces time -l
install size    what a user installs apart from model weights; Python interpreter not counted
launch          taken outside the process, so exec, dyld, interpreter startup and imports count"""


def now_ns():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def linux_machine():
    fields = dict(line.split(":", 1) for line in Path("/proc/cpuinfo").read_text().splitlines() if ":" in line)
    named = {name.strip(): value.strip() for name, value in fields.items()}
    return {
        "chip": named["model name"],
        "model": Path("/sys/class/dmi/id/product_name").read_text().strip(),
        "cores": int(named["cpu cores"]),
        "memory_bytes": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
        "os": f"Linux {platform.release()}",
    }


def machine():
    if IS_LINUX:
        return linux_machine()

    def sysctl(name):
        return subprocess.check_output(["sysctl", "-n", name], text=True).strip()

    return {
        "chip": sysctl("machdep.cpu.brand_string"),
        "model": sysctl("hw.model"),
        "cores": int(sysctl("hw.ncpu")),
        "memory_bytes": int(sysctl("hw.memsize")),
        "macos": sysctl("kern.osproductversion"),
        "build": sysctl("kern.osversion"),
    }


def system_command(system, binary, weights):
    if system == OURS:
        return [str(binary), "--model", str(weights), "--voice", "af_heart", "--stream", "--bench"]
    return [str(DEV / VENVS[system] / "bin/python"), str(BENCH / "baseline.py"), system]


def describe(system, binary, weights):
    if system == OURS:
        return {
            "version": f"sha256:{sha256(binary)[:12]}",
            "device": "GPU via Vulkan" if IS_LINUX else "GPU via Metal",
            "install_bytes": Path(binary).stat().st_size,
            "weight_bytes": Path(weights).stat().st_size,
        }
    command = [*system_command(system, binary, weights), "--describe"]
    return json.loads(subprocess.check_output(command, text=True, env=os.environ | OFFLINE))


def parse_peak_memory(time_output, uncharged_arena_bytes):
    found = {}
    for line in time_output.splitlines():
        value, _, label = line.strip().partition("  ")
        found[label.strip()] = value
    return {
        "peak_rss_mb": int(found["maximum resident set size"]) / 1e6,
        "uncharged_arena_mb": uncharged_arena_bytes / 1e6,
        "peak_footprint_mb": (int(found["peak memory footprint"]) + uncharged_arena_bytes) / 1e6,
    }


def wait_with_usage(process):
    _, status, usage = os.wait4(process.pid, 0)
    process.returncode = os.waitstatus_to_exitcode(status)
    return usage


def linux_peak_memory(usage, uncharged_arena_bytes):
    if usage.ru_maxrss <= resource.getrusage(resource.RUSAGE_SELF).ru_maxrss:
        raise RuntimeError("the program used less memory than this harness, and Linux then reports the harness")
    rss_mb = usage.ru_maxrss * 1024 / 1e6
    uncharged_mb = uncharged_arena_bytes / 1e6
    return {"peak_rss_mb": rss_mb, "uncharged_arena_mb": uncharged_mb, "peak_footprint_mb": rss_mb + uncharged_mb}


def to_metrics(bench, launched_ns, arrived_ns):
    missing = [name for name in BENCH_FIELDS if type(bench.get(name)) is not int]
    if missing:
        raise RuntimeError(f"bench line lacks integer fields {missing}: {bench}")
    before_process_clock_ns = arrived_ns - launched_ns - bench["report_ns"]
    ordered = 0 < bench["ready_ns"] < bench["first_audio_ns"] <= bench["report_ns"]
    if not ordered or before_process_clock_ns < 0 or min(bench[name] for name in BENCH_FIELDS) <= 0:
        raise RuntimeError(f"bench line is inconsistent, launch gap {before_process_clock_ns} ns: {bench}")
    audio_seconds = bench["audio_samples"] / SAMPLE_RATE
    first_seconds = bench["synth_first_ns"] / 1e9
    repeat_seconds = bench["synth_repeat_ns"] / 1e9
    return {
        "cold_start_ms": (bench["ready_ns"] + before_process_clock_ns) / 1e6,
        "first_audio_ms": (bench["first_audio_ns"] + before_process_clock_ns) / 1e6,
        "launch_gap_ms": before_process_clock_ns / 1e6,
        "synth_first_seconds": first_seconds,
        "synth_seconds": repeat_seconds,
        "audio_seconds": audio_seconds,
        "rtf_first": first_seconds / audio_seconds,
        "rtf": repeat_seconds / audio_seconds,
        "x_realtime": audio_seconds / repeat_seconds,
        "stand_in": bool(bench.get("fake")),
    }


def check_output(path, expected_samples):
    layout = wav.describe(path)
    actual = (layout["rate"], layout["channels"], layout["frames"])
    if actual != (SAMPLE_RATE, 1, expected_samples):
        raise RuntimeError(f"{path} holds (rate, channels, samples) {actual}, bench line says {expected_samples}")


def measure(command, text_path, out_path):
    Path(out_path).unlink(missing_ok=True)
    bench, arrived_ns, log = None, None, []
    with tempfile.NamedTemporaryFile("r") as memory:
        timed = [*command, "--in", str(text_path), "--out", str(out_path)]
        if not IS_LINUX:
            timed = ["/usr/bin/time", "-l", "-o", memory.name, *timed]
        launched_ns = now_ns()
        with subprocess.Popen(
            timed,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            env=os.environ | OFFLINE,
        ) as process:
            for line in process.stderr:
                received_ns = now_ns()
                if line.startswith("{"):
                    bench, arrived_ns = json.loads(line), received_ns
                else:
                    log.append(line)
            usage = wait_with_usage(process) if IS_LINUX else None
        code = process.returncode
        if code != 0 or bench is None:
            raise RuntimeError(f"exit code {code}, bench line {bench}\n{''.join(log)[-4000:]}")
        uncharged = bench.get("arena_bytes", 0)
        peak_memory = linux_peak_memory(usage, uncharged) if IS_LINUX else parse_peak_memory(memory.read(), uncharged)
        metrics = to_metrics(bench, launched_ns, arrived_ns) | peak_memory
    check_output(out_path, bench["audio_samples"])
    return metrics


def append(jsonl, record):
    if record.get("stand_in"):
        raise SystemExit("refusing to record a stand-in as a result")
    with open(jsonl, "a", encoding="utf-8") as sink:
        sink.write(json.dumps(record) + "\n")


def parse_arguments():
    parser = argparse.ArgumentParser(epilog=DEFINITIONS, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", nargs="+", choices=["all", *SYSTEMS], default=["all"])
    parser.add_argument("--input", nargs="+", choices=["all", *INPUTS], default=["all"])
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--pause", type=float, default=0, help="seconds of rest before each launch, which lets the GPU go idle")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--weights", type=Path, default=DEV / "weights.bin")
    parser.add_argument("--audio", type=Path, default=BENCH / "audio")
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    if "all" in arguments.system:
        arguments.system = SYSTEMS
    if "all" in arguments.input:
        arguments.input = INPUTS
    if OURS in arguments.system and arguments.binary is None:
        parser.error(f"{OURS} needs --binary")
    return arguments


def main():
    arguments = parse_arguments()
    print(DEFINITIONS, flush=True)
    arguments.audio.mkdir(parents=True, exist_ok=True)
    host = machine()
    descriptions = {name: describe(name, arguments.binary, arguments.weights) for name in arguments.system}
    failures = 0
    for run_index in range(arguments.runs):
        for name in arguments.input:
            for system in arguments.system:
                text_path = BENCH / "inputs" / f"{name}.txt"
                record = {
                    "system": system,
                    **descriptions[system],
                    "input": name,
                    "input_sha256": sha256(text_path),
                    "run_index": run_index,
                    "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "load_average": os.getloadavg()[0],
                    "machine": host,
                    "pause_seconds": arguments.pause,
                }
                command = system_command(system, arguments.binary, arguments.weights)
                time.sleep(arguments.pause)
                try:
                    record |= measure(command, text_path, arguments.audio / f"{system}-{name}-{run_index}.wav")
                    summary = (
                        f"ready {record['cold_start_ms']:.0f} ms, first audio {record['first_audio_ms']:.0f} ms, "
                        f"{record['x_realtime']:.1f}x realtime, footprint {record['peak_footprint_mb']:.0f} MB"
                    )
                except (RuntimeError, ValueError, OSError) as error:
                    failures += 1
                    record["error"] = str(error)
                    summary = f"FAILED {error}"
                append(arguments.out, record)
                print(f"{system} {name} run {run_index}: {summary}", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
