import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import compare_audio
import intelligibility
import report
import run

BENCH = Path(__file__).resolve().parent
FAKE = [sys.executable, str(BENCH / "fake_kokoro_blood.py")]
GOOD_LINE = {
    "ready_ns": 10_000_000,
    "first_audio_ns": 30_000_000,
    "report_ns": 90_000_000,
    "synth_first_ns": 40_000_000,
    "synth_repeat_ns": 20_000_000,
    "audio_samples": 48000,
}


def speech_like_noise(samples=48000):
    rng = np.random.default_rng(7)
    return 0.1 * rng.standard_normal(samples) * (1 + np.sin(np.arange(samples) / 3000))


class CompareAudio(unittest.TestCase):
    def setUp(self):
        self.reference = speech_like_noise()

    def test_identical(self):
        result = compare_audio.compare(self.reference, self.reference)
        self.assertEqual(result["candidate_lag_samples"], 0)
        self.assertAlmostEqual(result["correlation"], 1)
        self.assertEqual(result["snr_db"], float("inf"))
        self.assertEqual(result["log_mel_rms_db"], 0)

    def test_shift_is_found_in_both_directions(self):
        late = np.concatenate([np.zeros(137), self.reference])
        for a, b, lag in [(self.reference, late, 137), (late, self.reference, -137)]:
            result = compare_audio.compare(a, b)
            self.assertEqual(result["candidate_lag_samples"], lag)
            self.assertEqual(result["compared_samples"], len(self.reference))
            self.assertEqual(result["snr_db"], float("inf"))

    def test_half_scale_keeps_correlation_and_costs_six_db(self):
        result = compare_audio.compare(self.reference, self.reference / 2)
        self.assertAlmostEqual(result["correlation"], 1)
        self.assertAlmostEqual(result["snr_db"], 6.0206, places=3)
        self.assertAlmostEqual(result["log_mel_rms_db"], 6.0206, places=3)

    def test_noise_at_known_snr(self):
        noise = np.random.default_rng(8).standard_normal(len(self.reference))
        for wanted in (0, 20, 40):
            gain = np.sqrt(np.sum(self.reference**2) / np.sum(noise**2) / 10 ** (wanted / 10))
            result = compare_audio.compare(self.reference, self.reference + gain * noise)
            self.assertEqual(result["candidate_lag_samples"], 0)
            self.assertAlmostEqual(result["snr_db"], wanted, places=6)
            self.assertAlmostEqual(result["correlation"], 1 / np.sqrt(1 + 10 ** (-wanted / 10)), places=2)

    def test_nan_and_empty_are_rejected(self):
        for bad in (np.array([]), np.array([0.0, np.nan])):
            with self.assertRaises(ValueError):
                compare_audio.compare(self.reference, bad)

    def test_wav_float_wav_pcm_and_raw_files_agree(self):
        import soundfile

        with tempfile.TemporaryDirectory() as folder:
            as_float, as_pcm, as_raw = (Path(folder) / name for name in ("float.wav", "pcm.wav", "raw.f32"))
            samples = self.reference.astype(np.float32)
            soundfile.write(as_float, samples, 24000, subtype="FLOAT")
            soundfile.write(as_pcm, samples, 24000, subtype="PCM_16")
            samples.tofile(as_raw)
            exact = compare_audio.compare(*map(compare_audio.read_mono, (as_float, as_raw)))
            quantized = compare_audio.compare(*map(compare_audio.read_mono, (as_float, as_pcm)))
        self.assertEqual(exact["snr_db"], float("inf"))
        self.assertGreater(quantized["snr_db"], 60)


class WordErrorRate(unittest.TestCase):
    def test_counts_substitution_deletion_and_insertion(self):
        for heard, edits in [("a b c", 0), ("a x c", 1), ("a c", 1), ("a b b c", 1), ("", 3)]:
            self.assertEqual(intelligibility.word_edits("a b c".split(), heard.split()), edits)

    def test_same_time_written_two_ways_is_not_an_error(self):
        def lowercase_without_punctuation(text):
            return text.lower().replace(",", "").replace(":", "")

        result = intelligibility.score(lowercase_without_punctuation, "Leaves at 9:40 now", "leaves at 9, 40 now")
        self.assertEqual(result, {"wer": 0, "word_edits": 0, "expected_words": 4})


class Runner(unittest.TestCase):
    def test_launch_gap_is_added_to_ready_and_first_audio_only(self):
        metrics = run.to_metrics(GOOD_LINE, launched_ns=1_000_000, arrived_ns=96_000_000)
        self.assertEqual(metrics["launch_gap_ms"], 5)
        self.assertEqual(metrics["cold_start_ms"], 15)
        self.assertEqual(metrics["first_audio_ms"], 35)
        self.assertEqual((metrics["rtf"], metrics["rtf_first"], metrics["x_realtime"]), (0.01, 0.02, 100))

    def test_memory_only_the_gpu_touched_is_added_to_the_footprint(self):
        reported = "  1000000  maximum resident set size\n  2000000  peak memory footprint\n"
        memory = run.parse_peak_memory(reported, uncharged_arena_bytes=5_000_000)
        self.assertEqual((memory["peak_rss_mb"], memory["uncharged_arena_mb"], memory["peak_footprint_mb"]), (1, 5, 7))

    def test_missing_or_impossible_bench_fields_fail(self):
        for name in run.BENCH_FIELDS:
            for bad in ({name: None}, {name: 0}, {name: 1.5}):
                with self.assertRaises(RuntimeError):
                    run.to_metrics(GOOD_LINE | bad, 0, 96_000_000)
        with self.assertRaises(RuntimeError):
            run.to_metrics(GOOD_LINE, 0, GOOD_LINE["report_ns"] - 1)

    def test_fake_binary_is_measured_but_never_recorded(self):
        with tempfile.TemporaryDirectory() as folder:
            out, results = Path(folder) / "fake.wav", Path(folder) / "results.jsonl"
            metrics = run.measure(FAKE, BENCH / "inputs/short.txt", out)
            self.assertGreater(metrics["launch_gap_ms"], 0)
            self.assertGreaterEqual(metrics["first_audio_ms"], metrics["cold_start_ms"] + 50)
            self.assertGreater(metrics["peak_rss_mb"], 1)
            self.assertGreater(metrics["peak_footprint_mb"], 1)
            with self.assertRaises(SystemExit):
                run.append(results, {"system": run.OURS} | metrics)
            self.assertFalse(results.exists())

    def test_command_line_refuses_the_fake_binary(self):
        with tempfile.TemporaryDirectory() as folder:
            binary, weights = Path(folder) / "fake", Path(folder) / "weights"
            binary.write_text(f"#!/bin/sh\nexec {sys.executable} {FAKE[1]} \"$@\"\n")
            os.chmod(binary, 0o755)
            weights.write_bytes(b"fake")
            results = Path(folder) / "results.jsonl"
            arguments = ["--system", run.OURS, "--input", "short", "--binary", binary, "--weights", weights]
            command = [sys.executable, BENCH / "run.py", *arguments, "--audio", folder, "--out", results]
            done = subprocess.run(list(map(str, command)), capture_output=True, text=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("refusing to record a stand-in", done.stderr)
            self.assertFalse(results.exists())

    def test_crash_reports_the_real_error(self):
        with tempfile.TemporaryDirectory() as folder:
            crash = [sys.executable, "-c", "raise OSError('no such voice')"]
            with self.assertRaisesRegex(RuntimeError, "no such voice"):
                run.measure(crash, BENCH / "inputs/short.txt", Path(folder) / "none.wav")


class Report(unittest.TestCase):
    def record(self, system="onnx-cpu", name="short", **changes):
        metrics = {field: 1.0 for _, field, _ in report.COLUMNS}
        constant = {"version": "1", "device": "CPU", "install_bytes": 1, "weight_bytes": 1}
        host = {"chip": "c", "model": "m", "cores": 1, "memory_bytes": 2**30, "macos": "1", "build": "b"}
        shared = {"system": system, "input": name, "input_sha256": name, "load_average": 1.0, "machine": host}
        return shared | constant | metrics | changes

    def complete(self, **changes):
        return [self.record(name=name, **changes) for name in report.INPUTS]

    def test_median_runs_and_spread(self):
        records = self.complete(cold_start_ms=5) + self.complete(cold_start_ms=9) + self.complete(cold_start_ms=6)
        self.assertIn("| onnx-cpu | 3 | 6 (5–9) |", report.render(records, ["onnx-cpu"]))

    def test_never_measured_system_input_or_metric_fails(self):
        without_metric = self.complete()
        del without_metric[1]["rtf"]
        for records, systems in [
            (self.complete(), ["onnx-cpu", "pytorch-cpu"]),
            (self.complete()[:2], ["onnx-cpu"]),
            (without_metric, ["onnx-cpu"]),
            (self.complete(rtf=float("nan")), ["onnx-cpu"]),
        ]:
            with self.assertRaises(SystemExit):
                report.render(records, systems)

    def test_mixed_versions_or_inputs_fail(self):
        for change in ({"version": "2"}, {"input_sha256": "other"}, {"machine": {"chip": "x"}}):
            with self.assertRaises(SystemExit):
                report.render(self.complete() + [self.record(**change)], ["onnx-cpu"])

    def test_system_that_only_failed_is_listed_but_not_tabulated(self):
        broken = {"system": "onnx-coreml", "input": "short", "machine": self.record()["machine"], "error": "boom"}
        text = report.render(self.complete() + [broken], ["onnx-cpu", "onnx-coreml"])
        self.assertIn("onnx-coreml on short, 1 failed runs: `boom`", text)
        self.assertNotIn("| onnx-coreml", text)


if __name__ == "__main__":
    unittest.main()
