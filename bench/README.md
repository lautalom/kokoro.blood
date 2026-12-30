# Benchmark harness

Development only. Nothing here ships. Assets live in `../../.kokoro-dev`; every run is offline.

## Metrics

The same code times every system. Each process synthesizes the same input twice and prints one bench line (see `docs/CONTRACT.md`).

| Metric | Definition |
|---|---|
| Cold start | process launch until the model is loaded and ready |
| First audio | process launch until the first samples are available to the caller, first pass |
| First-pass RTF | text in hand to last samples, no warm-up, over audio seconds; includes text processing |
| RTF, x-realtime | the repeat pass in the same process |
| Peak RSS, peak footprint | `/usr/bin/time -l` around the whole process, both passes. macOS does not charge kokoro.blood for memory that only its GPU code touched, so the program reports that and the harness adds it to the footprint. On Linux the kernel's own peak for the process replaces `time -l`, and the program reports all of its GPU memory |
| Install size | what a user installs apart from weights; weights are listed separately |

Launch is taken outside the process. `run.py` stamps the bench line on arrival, subtracts `report_ns`, and adds that gap to cold start and first audio, so exec, dyld, interpreter startup and imports count. "Cold" means a new process, not an empty disk cache. `--pause 3` rests before each launch, as when a person types the command; without it the GPU is still awake from the run before.

## Baseline setup

- Install size is the package and its dependencies, without `.pyc` files and without the Python interpreter, which favours the baselines.
- All 12 cores of the M6 for CPU work. In a quick sweep this beat both libraries' default thread counts.
- Text goes in sentence by sentence and results are streamed, so first audio is not delayed by long chunks. PyTorch splits at sentence ends; kokoro-onnx uses `max_phoneme_length=150`, the sentence size its documentation suggests.
- kokoro-onnx silence trimming and added pauses are off, so audio seconds are what the model produced.
- CoreML uses MLProgram with static shapes only. Without the static-shape setting it fails on a zero-element dynamic input. Unsupported nodes run on the CPU.
- torch 2.16 has no `torch.jit.script`, which spaCy's transformer plugin needs at import, so `baseline.py` supplies a pass-through. Kokoro does not use it.

## Commands

Run from `bench/`. `run.py` and `report.py` need only the standard library.

```
python3 run.py --binary PATH --input short article --runs 5 --out results.jsonl
python3 run.py --binary PATH --input chapter --runs 3 --out results.jsonl
python3 run.py --binary PATH --input chapter --runs 3 --pause 3 --out results-after-rest.jsonl
python3 report.py results.jsonl

DEV=../../.kokoro-dev
$DEV/venv-torch/bin/python -m unittest test_bench
$DEV/venv-torch/bin/python compare_audio.py REFERENCE CANDIDATE
$DEV/venv-stt/bin/python intelligibility.py --text inputs/chapter.txt audio/*-chapter-0.wav
```

`report.py` prints the tables that go under "Full results" in `BENCHMARKS.md`. It exits with an error if a system, input or metric has no measured run, or if versions, inputs or machines are mixed. Failed runs are stored with their error, kept out of the tables and listed below them. `smoke.jsonl` only proves the harness works; it was taken on a busy machine.

`compare_audio.py` gives raw SNR without matching gain, so a half-scale copy scores 6 dB. A positive lag means the candidate is late.

`fidelity.py ENGINE_DEV_BINARY` compares our audio with PyTorch, and PyTorch with itself under its own random noise. Build the binary with `blood build kokoro_dev.main -o PATH` in `engine/`.

Word error rate uses faster-whisper `small.en` (484 MB) and Whisper's English normalizer on both texts. Use `article` and `chapter`: in the 11-word `short` input one misheard word costs 9 points.

## Speech-to-text setup

```
uv venv --python 3.12 $DEV/venv-stt
uv pip install --python $DEV/venv-stt/bin/python faster-whisper==1.2.1 whisper-normalizer==1.1.1 'av<17'
hf download Systran/faster-whisper-small.en --local-dir $DEV/model-stt/faster-whisper-small.en
```
