# Benchmarks

Measured on 2026-12-29 on an Apple M6 (12 cores, 32 GB), macOS 27.3.1 (26C91), with one system running at a time. Blood 0.0.26 (`5e39bf1d`). Voice `af_heart`. Nothing here is extrapolated.

## Five-minute chapter

Medians of 3 runs. 820 words, about 280 s of audio (263 s on ONNX).

| System | Install size MB | Startup ms | First audio ms | RTF | x-realtime | Peak footprint MB | Peak RSS MB |
|---|---|---|---|---|---|---|---|
| **kokoro.blood** (Metal) | **0.64** | **27** | **66** | **0.0046** | **215.3** | **390** | **59** |
| PyTorch, GPU (MPS) | 826.9 | 2959 | 3126 | 0.0308 | 32.4 | 2960 | 1837 |
| PyTorch, CPU | 826.9 | 2857 | 3012 | 0.0752 | 13.3 | 2600 | 2750 |
| ONNX, CPU | 131.5 | 249 | 1293 | 0.1373 | 7.3 | 971 | 1005 |
| ONNX, CoreML | 131.5 | 1259 | 2332 | 0.1379 | 7.3 | 952 | 1102 |

Against the best baseline in each column: 6.6x the throughput, 9.1x faster startup, 19.5x sooner first audio, 2.4x less memory, 207x smaller install. On the short sentence the throughput lead is 4.6x, on the article 6.0x.

Peak footprint is the fair memory number, because it includes GPU buffers. RSS leaves most of them out.

## Read this before quoting the numbers

- **The first launch is slower.** The first time a new build runs, macOS checks the binary and compiles its shaders. Median of 5 fresh builds on the short sentence: 506 ms to ready, 554 ms to first audio. The second launch of the same builds: 25 ms and 64 ms. The tables show normal launches.
- **Install size leaves out weights and, for the baselines, the Python interpreter.** Our weights file is 173.5 MB and also holds the pronunciation lexicon (4.7 MB) and the American voices.
- **Precision differs.** We use FP16 weights. The baselines run their standard FP32 files. FP16 versions of the baselines were not measured.
- **Baselines synthesize one sentence at a time**, which gives them early first audio. Rough probes put the cost at 2 to 8% of their throughput.
- **The phonemes are not identical.** Each system uses its own text processing, so audio lengths differ slightly. RTF accounts for that.
- **One machine.** The binary needs a GPU with Metal 4 support and was only run on this M6.

## Does it sound the same?

**Speech-to-text.** Local faster-whisper `small.en`, one recording per system, word errors against the input text. The differences are too small to rank the systems.

| Input | kokoro.blood | PyTorch MPS | PyTorch CPU | ONNX CPU | ONNX CoreML |
|---|---|---|---|---|---|
| article, 114 words | 0 | 1 | 1 | 1 | 1 |
| chapter, 832 words after normalizing | 3 | 6 | 4 | 5 | 5 |

**Waveform against PyTorch**, same phonemes and same noise (`engine/check.py`). Predicted durations are equal on all four.

| Fixture | Ours vs PyTorch FP32 | PyTorch FP16 vs FP32 | Ours vs PyTorch FP16 |
|---|---|---|---|
| tiny | 0.9987, 25.9 dB | 0.9992, 28.0 dB | 0.9997, 32.2 dB |
| short | 0.9987, 26.0 dB | 0.9988, 26.1 dB | 0.9998, 34.4 dB |
| sentence | 0.9779, 13.5 dB | 0.9776, 13.5 dB | 0.9997, 32.5 dB |
| long | **0.8182, 4.4 dB** | 0.8183, 4.4 dB | 0.9988, 26.4 dB |

The last two miss the 0.99 correlation target against FP32. PyTorch with FP16 weights misses it by the same amount: rounding shifts the pitch curve slightly and the phase drifts over the utterance.

**Spectrum**, 60 utterances (`bench/fidelity.py`). PyTorch adds random noise, so its own runs differ too. That is the yardstick.

| Comparison | Correlation, median (worst) | Log-mel difference dB, median (worst) |
|---|---|---|
| Ours vs PyTorch, same noise | 0.983 (0.180) | 0.67 (1.33) |
| PyTorch vs PyTorch, its own noise | 0.995 (0.990) | 0.70 (0.83) |

2 of the 60 are left out of the first row, because FP16 rounding changed one of their durations and the lengths no longer match.

## Zero network

`tools/check_no_network.sh build/kokoro.blood` passes:

- No package declares `.Net` or `.Process`. The compiler refuses code that uses the network without it.
- `nm -u` shows no socket, DNS, CFNetwork, Network.framework, NSURL or TLS symbol.
- `otool -L` lists Metal, Foundation, CoreFoundation, libobjc and libSystem. Foundation contains URL classes; the binary imports none of them.
- It synthesizes speech under `sandbox-exec` with all network access denied.
- The binary imports `dlsym`, probably from the Blood runtime (not traced). It contains no network function or library name to look up. A name assembled at run time would escape this check.

The same script fails, as it should, on a program that opens a socket and on one that finds `socket` through `dlsym`.

## Ready to post

> **kokoro.blood: Kokoro-82M text-to-speech in a 637 KB native binary.**
>
> Written in Blood with hand-written Metal kernels. No Python, no espeak, no network access: the compiler rejects it.
>
> On an Apple M6, a five-minute chapter:
> - 215x realtime (PyTorch on the same GPU: 32x, ONNX on CPU: 7x)
> - 66 ms from launch to first audio (PyTorch: 3.0 s, ONNX: 1.3 s)
> - 390 MB peak memory (PyTorch: 2.6 GB, ONNX: 0.95 GB)
>
> The very first launch takes about 0.55 s while macOS compiles the shaders. Weights are a separate 174 MB FP16 file; the baselines ran in FP32. Tested on one machine, with method, raw data and caveats in the repo.

## Full results

Apple M6 (Mac18,1), 12 cores, 32 GB, macOS 27.3.1 (26C91). One-minute load average before each run: 2.0–13.0.

Each cell is the median, with the lowest and highest run in brackets. MB is 10^6 bytes.

```
cold start      process launch until the model is loaded and ready
first audio     process launch until the first samples are available to the caller, first pass
first pass      text in hand to last samples, no warm-up, text processing included
repeat pass     the same work again in the same process; RTF and x-realtime use this pass
RTF             synthesis seconds / audio seconds; x-realtime is its inverse
peak memory     /usr/bin/time -l around the whole process, both passes
install size    what a user installs apart from model weights; Python interpreter not counted
launch          taken outside the process, so exec, dyld, interpreter startup and imports count
```

### Install size

| System | Version | Device | Install MB | Weights MB |
| --- | --- | --- | --- | --- |
| kokoro.blood | sha256:7b9f325fbbaf | GPU via Metal | 0.6 | 173.5 |
| pytorch-cpu | kokoro 0.9.4, torch 2.16.0 | CPU | 826.9 | 327.7 |
| pytorch-mps | kokoro 0.9.4, torch 2.16.0 | GPU via MPS, CPU fallback on | 826.9 | 327.7 |
| onnx-cpu | kokoro-onnx 0.7.0, onnxruntime 1.32.0 | CPU | 131.5 | 353.7 |
| onnx-coreml | kokoro-onnx 0.7.0, onnxruntime 1.32.0 | CoreML all units, CPU for unsupported nodes | 131.5 | 353.7 |

### short.txt

Input SHA-256 `bcc955af09b26640d41a3139a6c0b196e9e62798fc647c46ab702635560dbeff`.

| System | Runs | Cold start ms | First audio ms | Audio s | Synthesis s | RTF | First-pass RTF | x-realtime | Peak RSS MB | Peak footprint MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kokoro.blood | 5 | 26 (22–27) | 76 (71–78) | 4.3 (4.3–4.3) | 0.027 (0.027–0.027) | 0.0064 (0.0064–0.0064) | 0.0116 (0.0112–0.0118) | 156.2 (155.6–156.4) | 19 (19–19) | 92 (92–92) |
| pytorch-cpu | 5 | 2826 (2695–2844) | 3145 (3014–3168) | 4.4 (4.4–4.4) | 0.310 (0.306–0.316) | 0.0700 (0.0692–0.0713) | 0.0721 (0.0714–0.0731) | 14.3 (14.0–14.5) | 1579 (1578–1579) | 1495 (1495–1496) |
| pytorch-mps | 5 | 2917 (2842–3453) | 3152 (3079–4221) | 4.4 (4.4–4.4) | 0.131 (0.131–0.141) | 0.0297 (0.0297–0.0318) | 0.0521 (0.0506–0.3070) | 33.7 (31.5–33.7) | 1379 (1378–1379) | 2437 (2436–2446) |
| onnx-cpu | 5 | 236 (230–341) | 1654 (1619–1737) | 4.5 (4.5–4.5) | 1.385 (1.377–1.436) | 0.3043 (0.3027–0.3155) | 0.3109 (0.2929–0.3300) | 3.3 (3.2–3.3) | 698 (697–699) | 670 (669–671) |
| onnx-coreml | 5 | 1045 (1036–1105) | 2428 (2377–2507) | 4.5 (4.5–4.5) | 1.454 (1.295–1.515) | 0.3196 (0.2846–0.3330) | 0.3036 (0.2949–0.3083) | 3.1 (3.0–3.5) | 817 (816–820) | 671 (670–673) |

### article.txt

Input SHA-256 `87fba240c04cc485f1ab3fda39188452d3da37919678f039f39b85e45b8c99ca`.

| System | Runs | Cold start ms | First audio ms | Audio s | Synthesis s | RTF | First-pass RTF | x-realtime | Peak RSS MB | Peak footprint MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kokoro.blood | 5 | 24 (22–24) | 77 (75–78) | 41.3 (41.3–41.3) | 0.202 (0.201–0.202) | 0.0049 (0.0049–0.0049) | 0.0056 (0.0056–0.0057) | 204.8 (204.3–205.4) | 38 (38–38) | 332 (332–332) |
| pytorch-cpu | 5 | 2715 (2693–2774) | 3267 (3251–3328) | 40.9 (40.9–40.9) | 2.784 (2.765–2.822) | 0.0680 (0.0676–0.0689) | 0.0694 (0.0692–0.0699) | 14.7 (14.5–14.8) | 2913 (2912–2913) | 2830 (2829–2830) |
| pytorch-mps | 5 | 2887 (2873–2953) | 3233 (3201–3365) | 40.9 (40.9–40.9) | 1.201 (1.199–1.203) | 0.0293 (0.0293–0.0294) | 0.0326 (0.0325–0.0443) | 34.1 (34.0–34.1) | 1378 (1378–1379) | 2453 (2452–2454) |
| onnx-cpu | 5 | 236 (230–237) | 1841 (1786–1891) | 43.0 (43.0–43.0) | 6.511 (6.431–6.558) | 0.1516 (0.1497–0.1527) | 0.1528 (0.1482–0.1533) | 6.6 (6.5–6.7) | 923 (923–924) | 890 (889–891) |
| onnx-coreml | 5 | 1222 (1115–1263) | 2808 (2731–2867) | 43.0 (43.0–43.0) | 6.617 (6.435–6.685) | 0.1541 (0.1498–0.1556) | 0.1529 (0.1526–0.1552) | 6.5 (6.4–6.7) | 1040 (1040–1041) | 891 (890–892) |

### chapter.txt

Input SHA-256 `8cef43316253e6eda9a0da3e1c6abd265be46b9c5594ec70f637516569b4ad83`.

| System | Runs | Cold start ms | First audio ms | Audio s | Synthesis s | RTF | First-pass RTF | x-realtime | Peak RSS MB | Peak footprint MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kokoro.blood | 3 | 27 (25–27) | 66 (62–66) | 279.6 (279.6–279.6) | 1.298 (1.298–1.299) | 0.0046 (0.0046–0.0046) | 0.0048 (0.0048–0.0048) | 215.3 (215.2–215.4) | 59 (59–59) | 390 (390–390) |
| pytorch-cpu | 3 | 2857 (2851–2889) | 3012 (3006–3043) | 280.1 (280.1–280.1) | 21.071 (20.830–21.424) | 0.0752 (0.0744–0.0765) | 0.0759 (0.0749–0.0760) | 13.3 (13.1–13.4) | 2750 (2740–2772) | 2600 (2589–2606) |
| pytorch-mps | 3 | 2959 (2956–2990) | 3126 (3125–3290) | 280.1 (280.1–280.1) | 8.640 (8.640–8.643) | 0.0308 (0.0308–0.0308) | 0.0327 (0.0326–0.0362) | 32.4 (32.4–32.4) | 1837 (1836–1837) | 2960 (2959–2960) |
| onnx-cpu | 3 | 249 (239–255) | 1293 (1212–1309) | 263.0 (263.0–263.0) | 36.118 (34.978–36.120) | 0.1373 (0.1330–0.1373) | 0.1367 (0.1346–0.1387) | 7.3 (7.3–7.5) | 1005 (1004–1005) | 971 (970–971) |
| onnx-coreml | 3 | 1259 (1156–1276) | 2332 (2292–2342) | 263.0 (263.0–263.0) | 36.271 (35.764–36.327) | 0.1379 (0.1360–0.1381) | 0.1380 (0.1374–0.1382) | 7.3 (7.2–7.4) | 1102 (1101–1104) | 952 (951–955) |
