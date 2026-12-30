import argparse
import json

import numpy as np

import wav

SAMPLE_RATE = 24000
FFT_SIZE = 1024
HOP = 256
MEL_BANDS = 80
POWER_FLOOR = 1e-10


def read_mono(path):
    if not str(path).lower().endswith(".wav"):
        return np.fromfile(path, dtype="<f4").astype(np.float64)
    layout = wav.describe(path)
    if (layout["rate"], layout["channels"]) != (SAMPLE_RATE, 1):
        raise ValueError(f"{path}: expected 24 kHz mono, got {layout['rate']} Hz, {layout['channels']} channels")
    if layout["encoding"] == wav.PCM:
        return np.frombuffer(layout["payload"], dtype="<i2") / 32768.0
    return np.frombuffer(layout["payload"], dtype="<f4").astype(np.float64)


def best_lag(reference, candidate):
    size = 1 << (len(reference) + len(candidate) - 1).bit_length()
    spectrum = np.fft.rfft(candidate, size) * np.conj(np.fft.rfft(reference, size))
    scores = np.fft.irfft(spectrum, size)
    peak = int(np.argmax(scores))
    return peak if peak < len(candidate) else peak - size


def overlap(reference, candidate, lag):
    reference, candidate = reference[max(0, -lag) :], candidate[max(0, lag) :]
    length = min(len(reference), len(candidate))
    return reference[:length], candidate[:length]


def correlation(reference, candidate):
    if reference.std() == 0 or candidate.std() == 0:
        raise ValueError("correlation is undefined for constant audio")
    return float(np.corrcoef(reference, candidate)[0, 1])


def snr_db(reference, candidate):
    noise = np.sum((candidate - reference) ** 2)
    return float("inf") if noise == 0 else float(10 * np.log10(np.sum(reference**2) / noise))


def mel_filters():
    def to_mel(hertz):
        return 2595 * np.log10(1 + hertz / 700)

    mels = np.linspace(0, to_mel(SAMPLE_RATE / 2), MEL_BANDS + 2)
    edges = 700 * (10 ** (mels / 2595) - 1)
    bins = np.fft.rfftfreq(FFT_SIZE, 1 / SAMPLE_RATE)
    lower, center, upper = (edges[i : i + MEL_BANDS, None] for i in range(3))
    rising, falling = (bins - lower) / (center - lower), (upper - bins) / (upper - center)
    return np.maximum(0, np.minimum(rising, falling))


def log_mel_db(samples):
    padded = np.pad(samples, (0, max(0, FFT_SIZE - len(samples))))
    frames = np.lib.stride_tricks.sliding_window_view(padded, FFT_SIZE)[::HOP]
    power = np.abs(np.fft.rfft(frames * np.hanning(FFT_SIZE), axis=1)) ** 2
    return 10 * np.log10(np.maximum(power @ mel_filters().T, POWER_FLOOR))


def log_mel_distance_db(reference, candidate):
    return float(np.sqrt(np.mean((log_mel_db(reference) - log_mel_db(candidate)) ** 2)))


def compare(reference, candidate):
    if not len(reference) or not len(candidate):
        raise ValueError("cannot compare empty audio")
    if not (np.isfinite(reference).all() and np.isfinite(candidate).all()):
        raise ValueError("audio holds NaN or infinite samples")
    lag = best_lag(reference, candidate)
    a, b = overlap(reference, candidate, lag)
    return {
        "reference_samples": len(reference),
        "candidate_samples": len(candidate),
        "candidate_lag_samples": lag,
        "compared_samples": len(a),
        "correlation": correlation(a, b),
        "snr_db": snr_db(a, b),
        "log_mel_rms_db": log_mel_distance_db(a, b),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare 24 kHz mono audio: .wav, anything else is raw f32")
    parser.add_argument("reference")
    parser.add_argument("candidate")
    arguments = parser.parse_args()
    print(json.dumps(compare(read_mono(arguments.reference), read_mono(arguments.candidate)), indent=2))
