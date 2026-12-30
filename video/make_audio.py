import argparse
import json
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RATE = 48000
TIMELINE = json.loads((HERE / "src/timeline.json").read_text())
BEAT = TIMELINE["framesPerBeat"] / TIMELINE["fps"]
PEAKS_PER_SECOND = 120
SCENE_START, SCENE_BEATS, total = {}, {}, 0
for scene in TIMELINE["scenes"]:
    SCENE_START[scene["id"]], SCENE_BEATS[scene["id"]] = total, scene["beats"]
    total += scene["beats"]
LENGTH = int(total * BEAT * RATE)
CHORDS = [
    [146.83, 220.00, 261.63, 329.63, 349.23],
    [116.54, 174.61, 220.00, 293.66, 349.23],
    [174.61, 220.00, 261.63, 329.63, 392.00],
    [130.81, 196.00, 246.94, 293.66, 329.63],
]
noise = np.random.default_rng(82)


def seconds(n):
    return np.arange(int(n * RATE)) / RATE


def add(track, sound, at, gain=1.0, pan=0.0):
    start = int(at * RATE)
    sound = sound[: max(0, LENGTH - start)]
    track[start : start + len(sound), 0] += sound * gain * np.sqrt((1 - pan) / 2) * 1.414
    track[start : start + len(sound), 1] += sound * gain * np.sqrt((1 + pan) / 2) * 1.414


def smooth(x, width):
    return np.convolve(x, np.ones(width) / width, "same")


def thump(low, high, fall, decay):
    t = seconds(decay * 5)
    phase = low * t + (high - low) * (1 - np.exp(-t * fall)) / fall
    return np.sin(2 * np.pi * phase) * np.exp(-t / decay) * np.minimum(t * 600, 1)


def pluck(freq):
    t = seconds(0.7)
    return np.sin(2 * np.pi * freq * t + 1.8 * np.exp(-t * 14) * np.sin(4 * np.pi * freq * t)) * np.exp(-t * 8) * np.minimum(t * 900, 1)


def bass(freq, length):
    t = seconds(length)
    fade = np.minimum(t * 200, 1) * np.minimum((length - t) * 60, 1)
    return np.tanh(1.6 * (np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(4 * np.pi * freq * t))) * fade * np.exp(-t * 2.2)


def pad(chord, length):
    t = seconds(length + 0.8)
    swell = np.minimum(t / 0.5, 1) * np.minimum((length + 0.8 - t) / 0.8, 1)
    out = np.zeros_like(t)
    for i, freq in enumerate(chord):
        for detune in (-0.6, 0.5):
            for k in range(1, 6):
                out += np.sin(2 * np.pi * (freq + detune) * k * t + i * 1.7 + k) / k**2.1
    return out * swell / len(chord) / 2


def hat(decay=0.03):
    t = seconds(0.12)
    raw = noise.standard_normal(len(t))
    return (raw - smooth(raw, 6)) * np.exp(-t / decay)


def clap():
    t = seconds(0.25)
    raw = noise.standard_normal(len(t))
    return (smooth(raw, 5) - smooth(raw, 40)) * np.exp(-t / 0.055)


def riser(length):
    t = seconds(length)
    raw = noise.standard_normal(len(t))
    return (raw - smooth(raw, 12)) * (t / length) ** 3


def drip():
    t = seconds(0.4)
    freq = 380 + 1500 * np.minimum(t / 0.07, 1) ** 2
    return np.sin(2 * np.pi * np.cumsum(freq) / RATE) * np.exp(-t * 16) * np.minimum(t * 400, 1)


def boom():
    return np.tanh(2 * thump(38, 120, 18, 0.45))


def chord_at(beat):
    return CHORDS[int(beat // 4) % 4]


def heartbeat(track, at, gain):
    add(track, thump(46, 95, 40, 0.09), at, gain)
    add(track, thump(52, 88, 40, 0.07), at + 0.26, gain * 0.7)


def music():
    dry, wet = np.zeros((LENGTH, 2)), np.zeros((LENGTH, 2))
    race_go = SCENE_START["race"] + TIMELINE["race"]["startBeat"]
    race_done = race_go + TIMELINE["race"]["macSeconds"] / BEAT
    linux_done = race_go + TIMELINE["race"]["linuxSeconds"] / BEAT
    reveal = SCENE_START["size"] + 7

    def groove(beat):
        if beat < SCENE_START["title"] or beat >= SCENE_START["end"]:
            return "heart"
        if reveal <= beat < SCENE_START["first"]:
            return "still"
        if SCENE_START["race"] <= beat < race_go or SCENE_START["network"] <= beat < SCENE_START["voices"]:
            return "ticking"
        return "racing" if race_go <= beat < race_done else "full"

    for beat in range(0, total, 4):
        add(wet, pad(chord_at(beat), 4 * BEAT), beat * BEAT, 0.16)
        add(dry, pad(chord_at(beat), 4 * BEAT), beat * BEAT, 0.16)
    for step in range(total * 4):
        beat = step / 4
        kind, at, chord = groove(beat), beat * BEAT, chord_at(beat)
        if kind == "heart":
            if beat % 2 == 0 and beat < total - 3:
                heartbeat(dry, at, 0.75)
            if beat >= SCENE_START["end"] + 8 and step % 2 == 0 and beat < total - 3:
                add(wet, pluck(chord[(step // 2) % 5] * 2), at, 0.10, 0.5 * (-1) ** (step // 2))
            continue
        if kind in ("full", "racing") and beat % 1 == 0:
            add(dry, thump(47, 160, 38, 0.13), at, 0.72)
        if kind == "full" and beat % 2 == 1:
            add(dry, clap(), at, 0.55)
            add(wet, clap(), at, 0.12)
        if kind == "full" and beat % 4 in (0, 1.5, 2.5, 3.25):
            add(dry, bass(chord[0] / 2, 0.75 * BEAT), at, 0.34)
        if kind == "racing" and step % 2 == 0:
            add(dry, bass(chord[0] / 2, 0.45 * BEAT), at, 0.34)
        if kind != "still" and (step % 2 == 0 or kind == "racing"):
            add(dry, hat(0.05 if step % 4 == 2 else 0.018), at, 0.10 if step % 4 == 2 else 0.055, 0.25)
        order = [0, 2, 4, 1, 3, 2, 4, 3]
        if kind == "racing" or step % 2 == 0 or (kind == "full" and step % 8 in (3, 5)):
            note = chord[order[step % 8]] * (4 if kind == "racing" else 2)
            level = {"full": 0.13, "racing": 0.13, "ticking": 0.09, "still": 0.10}[kind]
            side = 0.55 * (-1) ** step
            add(dry, pluck(note), at, level, side)
            add(wet, pluck(note), at, level * 0.8, -side)
            add(dry, pluck(note), at + 0.75 * BEAT, level * 0.35, -side)
    for scene in TIMELINE["scenes"][1:]:
        cut = SCENE_START[scene["id"]] * BEAT
        add(dry, riser(1.2 * BEAT), cut - 1.2 * BEAT, 0.07)
        add(dry, drip(), cut - 0.02, 0.34)
        add(wet, drip(), cut - 0.02, 0.5)
        add(dry, boom(), cut, 0.42)
    for beat in (race_done, linux_done, reveal):
        add(dry, boom(), beat * BEAT, 0.55)
        add(wet, drip(), beat * BEAT, 0.4)

    t = seconds(1.6)
    tail = noise.standard_normal((len(t), 2)) * np.exp(-t * 3.6)[:, None]
    tail /= np.sqrt((tail**2).sum(axis=0))
    size = 2 ** int(np.ceil(np.log2(LENGTH + len(t))))
    echo = np.fft.irfft(np.fft.rfft(wet, size, axis=0) * np.fft.rfft(tail, size, axis=0), size, axis=0)[:LENGTH]
    return dry + 0.9 * echo


def speak(binary, weights, line, folder):
    (folder / "line.txt").write_text(line["say"] + "\n")
    subprocess.run([binary, "--model", weights, "--voice", line["voice"], "--in", folder / "line.txt", "--out", folder / "line.wav"], check=True)
    with wave.open(str(folder / "line.wav")) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (24000, 1, 2)
        samples = np.frombuffer(f.readframes(f.getnframes()), "<i2") / 32768
    loud = np.flatnonzero(np.abs(samples) > 0.012)
    samples = samples[max(0, loud[0] - 480) : loud[-1] + 1900]
    samples = np.interp(np.arange(len(samples) * 2) / 2, np.arange(len(samples)), samples)
    active = samples[np.abs(samples) > 0.02]
    return samples * 0.15 / np.sqrt((active**2).mean())


def save(path, stereo):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((np.clip(stereo, -1, 1) * 32767).astype("<i2").tobytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default=str(HERE.parent / "build/kokoro.blood"))
    parser.add_argument("--weights", default=str(HERE.parents[1] / ".kokoro-dev/weights.bin"))
    args = parser.parse_args()
    voice = np.zeros(LENGTH)
    spoken, busy_until = [], 0
    with tempfile.TemporaryDirectory() as folder:
        for line in TIMELINE["lines"]:
            samples = speak(args.binary, args.weights, line, Path(folder))
            start = int((SCENE_START[line["scene"]] + line["at"]) * BEAT * RATE)
            end = start + len(samples)
            scene_end = (SCENE_START[line["scene"]] + SCENE_BEATS[line["scene"]]) * BEAT * RATE
            assert start >= busy_until, f"{line['say']!r} starts before the line ahead of it ends"
            assert end <= scene_end, f"{line['say']!r} runs {(end - scene_end) / RATE:.2f} s past its scene"
            voice[start:end] += samples
            busy_until = end
            spoken.append({"seconds": len(samples) / RATE})
    envelope = smooth(np.abs(voice), RATE // 12)
    duck = 1 - 0.62 * np.clip(smooth(envelope, RATE // 5) / 0.05, 0, 1)
    bed = music()
    bed *= 0.42 / np.percentile(np.abs(bed), 99.5)
    fade = np.minimum((LENGTH - np.arange(LENGTH)) / (2.4 * RATE), 1)
    mix = np.tanh(1.15 * (bed * duck[:, None] * fade[:, None] + voice[:, None] * 1.25)) / np.tanh(1.15)
    out = HERE / "public/generated"
    out.mkdir(parents=True, exist_ok=True)
    save(out / "mix.wav", mix * 0.94 / np.abs(mix).max())
    width = RATE // PEAKS_PER_SECOND
    peaks = np.abs(voice[: LENGTH // width * width]).reshape(-1, width).max(axis=1)
    (HERE / "src/generated.json").write_text(json.dumps({"peaksPerSecond": PEAKS_PER_SECOND, "peaks": [round(float(p), 3) for p in peaks / peaks.max()], "lines": spoken}))


if __name__ == "__main__":
    main()
