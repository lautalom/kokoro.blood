import http.client
import json
import math
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

RATE = 24_000
HEADER_BYTES = 44
MOST_BODY_BYTES = 1 << 20
LEAST_MP3_SNR_DB = 30
SPEAKERS_AT_ONCE = 2
VOICES = ["af_alloy", "af_heart", "am_echo"]
JSON = {"Content-Type": "application/json"}

STAND_IN = r'''#!PYTHON
import json, math, os, struct, sys, time
from pathlib import Path
here = Path(__file__).parent
asked = sys.argv[1:]
if "--voices" in asked:
    print("\n".join(VOICES))
    sys.exit()
text = sys.stdin.read()
def note(line):
    with open(here / "notes", "a") as notes:
        notes.write(json.dumps(line) + "\n")
note(dict(event="start", pid=os.getpid(), asked=asked, text=text))
def leave(code):
    note(dict(event="end", pid=os.getpid()))
    sys.exit(code)
def say(data):
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()
if text == "nothing":
    leave(3)
if text == "broken":
    print("kokoro.blood: it broke", file=sys.stderr)
    leave(1)
say(struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 0xFFFFFFFF, b"WAVE", b"fmt ", 16, 1, 1, 24000, 48000, 2, 16, b"data", 0xFFFFFFFF))
sweep = [math.sin(1e-5 * i * i) * 9000 for i in range(24000)]
sound = struct.pack("<24000h", *map(int, sweep))
say(sound[:1001])
if text == "midway":
    leave(1)
if text == "forever":
    while True:
        say(sound)
if text == "slow":
    time.sleep(0.1)
say(sound[1001:])
leave(0)
'''


def request(port, method, path, body=None, headers=JSON):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    connection.request(method, path, body, headers)
    reply = connection.getresponse()
    data = reply.read()
    connection.close()
    return reply.status, reply.headers["Content-Type"], data


def order(port, text, **extra):
    return request(port, "POST", "/v1/audio/speech", json.dumps({"input": text, "voice": "alloy", **extra}))


def notes(folder):
    path = folder / "notes"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def samples(pcm):
    return struct.unpack(f"<{len(pcm) // 2}h", pcm)


def snr_db(folder, mp3, pcm):
    (folder / "sound.mp3").write_bytes(mp3)
    decoder = ["mpg123", "-q", "-w", "sound.wav", "sound.mp3"] if sys.platform == "linux" else ["afconvert", "-f", "WAVE", "-d", "LEI16", "sound.mp3", "sound.wav"]
    subprocess.run(decoder, cwd=folder, check=True)
    decoded = (folder / "sound.wav").read_bytes()
    decoded = samples(decoded[decoded.index(b"data") + 8:])
    source = samples(pcm)
    probe = source[12_000:12_500]
    lag = max(range(2_500), key=lambda lag: sum(a * b for a, b in zip(probe, decoded[12_000 + lag:])))
    assert len(decoded) >= lag + len(source), "the mp3 loses the end of the sound"
    noise = sum((a - b) ** 2 for a, b in zip(source, decoded[lag:]))
    return 10 * math.log10(sum(a * a for a in source) / noise)


def check_answers(port, folder):
    status, _, body = request(port, "GET", "/v1/models")
    assert status == 200 and json.loads(body)["data"][0]["id"] == "kokoro"
    status, _, body = request(port, "GET", "/v1/audio/voices")
    assert status == 200 and json.loads(body) == {"voices": [{"id": v, "name": v} for v in VOICES]}


def check_formats(port, folder):
    text = "Tschüß 🎉 \"quoted\"\n--out /tmp/x"
    status, kind, wav = order(port, text, response_format="wav", voice={"id": "echo"}, speed=0.1 * 12)
    assert (status, kind, len(wav)) == (200, "audio/wav", HEADER_BYTES + 2 * RATE)
    start = notes(folder)[0]
    asked = dict(zip(start["asked"][::2], start["asked"][1::2]))
    assert start["text"] == text and asked["--voice"] == "am_echo" and float(asked["--speed"]) == 0.1 * 12
    status, kind, pcm = order(port, "x", response_format="pcm")
    assert (status, kind) == (200, "audio/pcm") and pcm == wav[HEADER_BYTES:]
    status, kind, mp3 = order(port, "x")
    snr = snr_db(folder, mp3, pcm)
    assert (status, kind) == (200, "audio/mpeg") and snr > LEAST_MP3_SNR_DB, f"mp3 at {snr:.1f} dB"
    status, _, silence = order(port, "nothing", response_format="pcm")
    assert status == 200 and silence == bytes(2 * RATE // 10)


def check_refusals(port, folder):
    good = '{"input":"x","voice":"alloy"}'
    speech = "/v1/audio/speech"
    for status, method, path, body, headers in [
        (404, "GET", "/", None, {}),
        (404, "POST", "/v1/audio/transcriptions", good, JSON),
        (405, "GET", speech, None, {}),
        (405, "POST", "/v1/models", good, JSON),
        (403, "POST", speech, good, {**JSON, "Origin": "https://example.com"}),
        (403, "GET", "/v1/models", None, {"Origin": "null"}),
        (415, "POST", speech, good, {}),
        (415, "POST", speech, good, {"Content-Type": "text/plain"}),
        (400, "POST", speech, "nope", JSON),
        (400, "POST", speech, '{"input":"x","voice":"\\u001b[31mred"}', JSON),
        (413, "POST", speech, " " * (MOST_BODY_BYTES + 1), JSON),
        (413, "POST", speech, " " * (30 * MOST_BODY_BYTES), JSON),
    ]:
        got, kind, reply = request(port, method, path, body, headers)
        assert (got, kind.split(";")[0]) == (status, "application/json"), (status, got, path, reply)
        assert json.loads(reply)["error"]["type"] == "invalid_request_error"
    assert not notes(folder), "a refused request reached the program"
    assert request(port, "POST", speech, good.ljust(MOST_BODY_BYTES), {"Content-Type": "Application/JSON; charset=utf-8"})[0] == 200


def check_failures(port, folder):
    status, _, body = order(port, "broken")
    assert status == 500 and json.loads(body)["error"]["message"] == "kokoro.blood: it broke"
    try:
        order(port, "midway", response_format="wav")
        raise AssertionError("speech cut short looked complete")
    except http.client.IncompleteRead:
        pass


def is_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def check_leaving(port, folder):
    body = json.dumps({"input": "forever", "voice": "alloy", "response_format": "pcm"})
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    connection.request("POST", "/v1/audio/speech", body, JSON)
    reply = connection.getresponse()
    assert len(reply.read(100_000)) == 100_000
    pid = notes(folder)[0]["pid"]
    assert is_alive(pid)
    reply.close()
    until = time.monotonic() + 5
    while is_alive(pid) and time.monotonic() < until:
        time.sleep(0.02)
    assert not is_alive(pid), "the program still runs after its client left"


def check_crowd(port, folder):
    replies = []
    crowd = [threading.Thread(target=lambda: replies.append(order(port, "slow", response_format="pcm"))) for _ in range(40)]
    for one in crowd:
        one.start()
    for one in crowd:
        one.join()
    assert len(replies) == 40 and len(set(replies)) == 1 and replies[0][0] == 200
    running, most = 0, 0
    for note in notes(folder):
        running += 1 if note["event"] == "start" else -1
        most = max(most, running)
    assert most == SPEAKERS_AT_ONCE, f"{most} programs ran at once"


def check_old_http(port, folder):
    body = b'{"input":"x","voice":"alloy","response_format":"pcm"}'
    with socket.create_connection(("127.0.0.1", port), timeout=20) as raw:
        raw.sendall(b"POST /v1/audio/speech HTTP/1.0\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
        head, _, sound = b"".join(iter(lambda: raw.recv(65536), b"")).partition(b"\r\n\r\n")
    assert b"chunked" not in head.lower() and len(sound) == 2 * RATE


def main(binary):
    failed = False
    checks = [check_answers, check_formats, check_refusals, check_failures, check_leaving, check_crowd, check_old_http]
    for check in checks:
        with tempfile.TemporaryDirectory() as scratch:
            folder = Path(scratch)
            shutil.copy(binary, folder / "kokoro-serve")
            program = folder / "kokoro.blood"
            program.write_text(STAND_IN.replace("PYTHON", sys.executable, 1).replace("VOICES", repr(VOICES), 1))
            program.chmod(0o755)
            with socket.create_server(("127.0.0.1", 0)) as free:
                port = free.getsockname()[1]
            with open(folder / "log", "w") as log:
                server = subprocess.Popen([folder / "kokoro-serve", "--model", "w.bin", "--port", str(port)], stderr=log)
            try:
                until = time.monotonic() + 20
                while "/v1 with 3 voices" not in (folder / "log").read_text():
                    assert server.poll() is None and time.monotonic() < until, "the server did not start"
                    time.sleep(0.01)
                check(port, folder)
                assert server.poll() is None, "the server stopped"
                log = (folder / "log").read_text()
                assert "\x1b" not in log and "Tsch" not in log, "the log shows what a client sent"
                print(f"ok    {check.__name__}")
            except Exception as why:
                failed = True
                print(f"FAIL  {check.__name__}: {type(why).__name__} {why}\n{(folder / 'log').read_text()[-1500:]}")
            finally:
                server.kill()
                server.wait()
    return failed


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
