import time

STARTED_NS = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)

import argparse
import json
import os
import sys
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[2] / ".kokoro-dev" / "model"
VOICE = "af_heart"
SAMPLE_RATE = 24000
SENTENCE_END = r"""(?:(?<=[.!?])|(?<=[.!?]"))(?<!Mr\.)(?<!Mrs\.)(?<!Dr\.)\s+(?=["A-Z])|\n+"""
SENTENCE_SIZED_PHONEME_BATCH = 150
ALL_CORES = os.cpu_count()

SYSTEMS = {
    "pytorch-cpu": {
        "device": "CPU",
        "packages": ["kokoro", "torch", "en_core_web_sm"],
        "weights": ["kokoro-v1_0.pth", "config.json", f"voices/{VOICE}.pt"],
    },
    "pytorch-mps": {
        "device": "GPU via MPS, CPU fallback on",
        "packages": ["kokoro", "torch", "en_core_web_sm"],
        "weights": ["kokoro-v1_0.pth", "config.json", f"voices/{VOICE}.pt"],
    },
    "onnx-cpu": {
        "device": "CPU",
        "packages": ["kokoro-onnx", "onnxruntime"],
        "weights": ["kokoro-v1.0.onnx", "voices-v1.0.bin"],
    },
    "onnx-coreml": {
        "device": "CoreML all units, CPU for unsupported nodes",
        "packages": ["kokoro-onnx", "onnxruntime"],
        "weights": ["kokoro-v1.0.onnx", "voices-v1.0.bin"],
    },
}


def restore_jit_script_removed_from_torch(torch):
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda function: function


def load_pytorch(device):
    import torch

    restore_jit_script_removed_from_torch(torch)
    from kokoro import KModel, KPipeline

    torch.set_num_threads(ALL_CORES)
    repo = "hexgrad/Kokoro-82M"
    model = KModel(repo_id=repo, config=str(ASSETS / "config.json"), model=str(ASSETS / "kokoro-v1_0.pth"))
    pipeline = KPipeline("a", repo_id=repo, model=model.to(device).eval())
    voice = str(ASSETS / f"voices/{VOICE}.pt")
    pipeline.load_voice(voice)

    def stream(text):
        for result in pipeline(text, voice=voice, split_pattern=SENTENCE_END):
            yield result.audio.numpy()

    return stream


def load_onnx(providers):
    import asyncio

    import onnxruntime
    from kokoro_onnx import Kokoro

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = ALL_CORES
    session = onnxruntime.InferenceSession(str(ASSETS / "kokoro-v1.0.onnx"), options, providers=providers)
    used = session.get_providers()
    wanted = providers[0][0] if isinstance(providers[0], tuple) else providers[0]
    if used[0] != wanted:
        raise RuntimeError(f"asked for {wanted}, onnxruntime loaded {used}")
    kokoro = Kokoro.from_session(session, str(ASSETS / "voices-v1.0.bin"))
    style = kokoro.get_voice_style(VOICE)

    def stream(text):
        chunks = kokoro.create_stream(
            text,
            style,
            trim=False,
            sentence_pause=0,
            clause_pause=0,
            max_phoneme_length=SENTENCE_SIZED_PHONEME_BATCH,
        )
        with asyncio.Runner() as runner:
            while True:
                try:
                    audio, _ = runner.run(anext(chunks))
                except StopAsyncIteration:
                    return
                yield audio

    return stream


def load(system):
    if system == "pytorch-cpu":
        return load_pytorch("cpu")
    if system == "pytorch-mps":
        return load_pytorch("mps")
    if system == "onnx-cpu":
        return load_onnx(["CPUExecutionProvider"])
    coreml = {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL", "RequireStaticInputShapes": "1"}
    return load_onnx([("CoreMLExecutionProvider", coreml), "CPUExecutionProvider"])


def installed_bytes(packages):
    from importlib.metadata import distribution

    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    pending = [(canonicalize_name(name), "") for name in packages]
    visited, files = set(), set()
    while pending:
        name, extra = pending.pop()
        if (name, extra) in visited:
            continue
        visited.add((name, extra))
        package = distribution(name)
        for entry in package.files:
            path = Path(package.locate_file(entry)).resolve()
            if path.suffix != ".pyc" and path.is_file():
                files.add(path)
        for line in package.requires or []:
            requirement = Requirement(line)
            if requirement.marker is None or requirement.marker.evaluate({"extra": extra}):
                child = canonicalize_name(requirement.name)
                pending += [(child, "")] + [(child, wanted) for wanted in requirement.extras]
    return sum(path.stat().st_size for path in files)


def describe(system):
    from importlib.metadata import version

    spec = SYSTEMS[system]
    return {
        "version": ", ".join(f"{name} {version(name)}" for name in spec["packages"][:2]),
        "device": spec["device"],
        "install_bytes": installed_bytes(spec["packages"]),
        "weight_bytes": sum((ASSETS / name).stat().st_size for name in spec["weights"]),
    }


def elapsed_ns():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW) - STARTED_NS


def synthesize(system, text_path, out_path):
    text = Path(text_path).read_text(encoding="utf-8")
    stream = load(system)
    ready_ns = elapsed_ns()

    chunks, first_audio_ns = [], None
    for chunk in stream(text):
        if first_audio_ns is None:
            first_audio_ns = elapsed_ns()
        chunks.append(chunk)
    synth_first_ns = elapsed_ns() - ready_ns

    repeat_started_ns = elapsed_ns()
    repeat_samples = sum(len(chunk) for chunk in stream(text))
    synth_repeat_ns = elapsed_ns() - repeat_started_ns

    import numpy
    import soundfile

    audio = numpy.concatenate(chunks)
    if repeat_samples != len(audio):
        raise RuntimeError(f"first pass made {len(audio)} samples, repeat made {repeat_samples}")
    soundfile.write(out_path, audio, SAMPLE_RATE, subtype="FLOAT")
    line = {
        "ready_ns": ready_ns,
        "first_audio_ns": first_audio_ns,
        "synth_first_ns": synth_first_ns,
        "synth_repeat_ns": synth_repeat_ns,
        "audio_samples": len(audio),
        "report_ns": elapsed_ns(),
    }
    print(json.dumps(line), file=sys.stderr, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("system", choices=SYSTEMS)
    parser.add_argument("--in", dest="text")
    parser.add_argument("--out")
    parser.add_argument("--describe", action="store_true")
    arguments = parser.parse_args()
    if arguments.describe:
        print(json.dumps(describe(arguments.system)))
    else:
        synthesize(arguments.system, arguments.text, arguments.out)
