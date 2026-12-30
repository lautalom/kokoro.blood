import json
import struct
import sys
import time

STARTED_NS = time.monotonic_ns()
SAMPLES = 24000


def write_silence(path):
    payload = bytes(SAMPLES * 4)
    form = struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, 1, 24000, 96000, 4, 32)
    data = struct.pack("<4sI", b"data", len(payload)) + payload
    with open(path, "wb") as sink:
        sink.write(b"RIFF" + struct.pack("<I", 4 + len(form) + len(data)) + b"WAVE" + form + data)


ready_ns = time.monotonic_ns() - STARTED_NS
time.sleep(0.05)
first_audio_ns = time.monotonic_ns() - STARTED_NS
write_silence(sys.argv[sys.argv.index("--out") + 1])
line = {
    "fake": True,
    "ready_ns": ready_ns,
    "first_audio_ns": first_audio_ns,
    "synth_first_ns": 50_000_000,
    "synth_repeat_ns": 40_000_000,
    "audio_samples": SAMPLES,
    "report_ns": time.monotonic_ns() - STARTED_NS,
}
print(json.dumps(line), file=sys.stderr, flush=True)
