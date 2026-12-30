# Benchmarks

Measured on two machines, one system running at a time, with voice `af_heart` and Blood 0.0.26 (`5e39bf1d`). Nothing here is extrapolated.

- **Mac:** Apple M6 (12 cores, 32 GB), macOS 27.3.1 (26C91).
- **Linux:** AMD Ryzen AI 9 HX 370 (12 cores, 29 GiB of usable memory) with its built-in Radeon 890M, Linux 7.3.10, Mesa's RADV driver.

## Five-minute chapter

820 words, about 280 s of audio (263 s on ONNX). kokoro.blood is launched after 3 seconds of rest, as when you type a command; medians of 5 runs on 2026-12-30. The baselines show medians of 3 runs launched one right after another on 2026-12-29.

| System | Machine | Install size MB | Startup ms | First audio ms | Launch to last word s | RTF | x-realtime | Peak memory MB |
|---|---|---|---|---|---|---|---|---|
| **kokoro.blood** (Metal) | M6 | **0.50** | **59** | **104** | **1.43** | **0.0049** | **204** | **183** |
| **kokoro.blood** (Vulkan) | Radeon 890M | **0.79** | **36** | **87** | **4.35** | **0.0154** | **65** | **353** |
| PyTorch, GPU (MPS) | M6 | 826.9 | 2959 | 3126 | 12.11 | 0.0327 | 31 | 2960 |
| PyTorch, CPU | M6 | 826.9 | 2857 | 3012 | 24.11 | 0.0759 | 13 | 2600 |
| ONNX, CPU | M6 | 131.5 | 249 | 1293 | 36.22 | 0.1367 | 7.3 | 971 |
| ONNX, CoreML | M6 | 131.5 | 1259 | 2332 | 37.46 | 0.1380 | 7.2 | 952 |

RTF and x-realtime are the first pass in a new process. First audio is with `--stream`, and the baselines stream too. The baselines were not measured on the Linux machine.

The baselines were also measured after a rest. Their first audio changed by −3% to +9%, and their last word came 4% to 13% later, but the Mac was busier that day. The table keeps their faster numbers. All runs after a rest are in [bench/results-after-rest.jsonl](bench/results-after-rest.jsonl), and the others in [bench/results.jsonl](bench/results.jsonl).

On the M6, against the best baseline in each column: 6.6x the throughput, 4.2x faster startup, 12x sooner first audio, 5.2x less memory, 261x smaller install.

## Read this before quoting the numbers

- **Rest changes the start.** When one launch follows another at once, the M6 is still awake: the chapter's first audio comes after 51 ms instead of 104, and startup takes 22 ms instead of 59. The Radeon gains little: 80 ms instead of 87. The [full results](#full-results) are measured that way, for all three texts. Version 0.1.0 quoted its 52 ms without saying so.
- **The first launch is slower.** The first time a new build runs, macOS checks the binary and compiles its shaders. Median of 5 builds of 0.1.0 with shaders this Mac had never seen, on the short sentence: 274 ms to ready, 323 ms to first audio. The second launch of the same builds: 23 ms and 63 ms. The tables show normal launches.
- **Peak memory includes the GPU's.** macOS does not charge a process for memory that only its GPU code touched. For kokoro.blood that is 114 of the 183 MB, so the program reports it and the harness adds it. `/usr/bin/time -l` alone shows 69 MB, which is too kind.
- **Two days.** In the full results, the baselines ran the evening before. Repeating the short sentence and the article for all four on the second day gave medians within 7% of the ones here.
- **Install size leaves out weights and, for the baselines, the Python interpreter.** Our weights file is 173.5 MB and also holds the pronunciation lexicon (4.7 MB) and the American voices.
- **Precision differs.** We use FP16 weights. The baselines run their standard FP32 files. FP16 versions of the baselines were not measured.
- **Baselines synthesize one sentence at a time**, which gives them early first audio. Rough probes put the cost at 2 to 8% of their throughput.
- **The phonemes are not identical.** Each system uses its own text processing, so audio lengths differ slightly. RTF accounts for that.
- **One Mac.** The Mac binary needs a GPU with Metal 4 support and was only run on this M6.

## More about Linux

kokoro.blood 0.3.0, built on Ubuntu 24.04, on a desktop in normal use.

- **Install size** is 0.79 MB. The GPU kernels are stored compiled, which takes more room than the Mac's source text.
- **Peak memory** is the program's own 65 MB plus the GPU memory it reports. The weights are copied to the GPU, so they count here; on the Mac they are shared with the file cache.
- **The first launch**, with no compiled shaders in the driver's cache, takes 97 ms to ready and 192 ms to first audio on the short sentence (medians of 5).
- **Same speech.** `engine/check.py` passes with durations equal to PyTorch's, and correlations of 0.9997, 0.9998, 0.9997 and 0.9988 against PyTorch FP16 on its four fixtures. One 3.7 s text differs from the M6's audio by 45 dB.
- **Without a GPU**, Mesa's software driver spoke the same text on this processor at about 2.4 times real time, after a first pass of 3.6 s that includes compiling.
- **Other systems.** The same binary gave matching audio in containers with Debian 12, Debian 13 and Fedora 43, on the software driver. Ubuntu 22.04 is too old: the binary needs glibc 2.36.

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

- No package that `kokoro.blood` is built from declares `.Net` or `.Process`. (`kokoro-serve` does, and is a separate program.) The compiler refuses code that uses the network without it.
- `nm -u` shows no socket, DNS, CFNetwork, Network.framework, NSURL or TLS symbol.
- `otool -L` lists Metal, Foundation, AudioToolbox, CoreFoundation, libobjc and libSystem. Foundation contains URL classes; the binary imports none of them.
- It synthesizes speech under `sandbox-exec` with all network access denied.
- The binary imports `dlsym`, probably from the Blood runtime (not traced). It contains no network function or library name to look up. A name assembled at run time would escape this check.

On Linux the script checks the same things with `nm -D`, `objdump` and `unshare`, and passes:

- The binary links only libc. It loads `libvulkan.so.1`, and with `--play` also `libasound.so.2`, by name. Those libraries and your GPU driver are your system's own, and were not checked.
- It imports `syscall`. In the disassembly, every call passes the number of `futex`, which threads use to wait.
- With `--play`, ALSA talks to the sound server over a local socket.

The same script fails, as it should, on a program that opens a socket and on one that finds `socket` through `dlsym`.

## Ready to post

> **kokoro.blood: Kokoro-82M text-to-speech for Mac and Linux, in one native binary under 1 MB.**
>
> Written in Blood with hand-written Metal and Vulkan kernels. No Python, no espeak, no network access: the compiler rejects it.
>
> A five-minute chapter, on an Apple M6 and on a Radeon 890M under Linux:
> - 1.43 s and 4.35 s from launch to the last word (on the M6, PyTorch: 12.1 s on the GPU, ONNX: 36.2 s on the CPU)
> - 104 ms and 87 ms from launch to first audio with `--stream` (PyTorch: 3.1 s, ONNX: 1.3 s)
> - 183 MB and 353 MB peak memory (PyTorch: 2960 MB, ONNX: 971 MB)
>
> The very first launch takes up to 0.3 s while the system compiles the shaders. Weights are a separate 173 MB FP16 file; the baselines ran in FP32. Tested on two machines, with method, timing data and caveats in the repo.

## Full results

Launched one right after another, without a rest.

Apple M6 (Mac18,1), 12 cores, 32 GB, macOS 27.3.1 (26C91). One-minute load average before each run: 2.0–11.9.

Each cell is the median, with the lowest and highest run in brackets. MB is 10^6 bytes.

```
cold start      process launch until the model is loaded and ready
first audio     process launch until the first samples are available to the caller, first pass
first pass      text in hand to last samples, no warm-up, text processing included
repeat pass     the same work again in the same process; RTF and x-realtime use this pass
RTF             synthesis seconds / audio seconds; x-realtime is its inverse
peak memory     /usr/bin/time -l around the whole process, both passes; the footprint also gets
                GPU memory the program reports because the system does not charge it;
                on Linux the kernel's own count for the process replaces time -l
install size    what a user installs apart from model weights; Python interpreter not counted
launch          taken outside the process, so exec, dyld, interpreter startup and imports count
```

### Install size

| System | Version | Device | Install MB | Weights MB |
| --- | --- | --- | --- | --- |
| kokoro.blood | sha256:2957c68851ee | GPU via Metal | 0.5 | 173.5 |
| pytorch-cpu | kokoro 0.9.4, torch 2.16.0 | CPU | 826.9 | 327.7 |
| pytorch-mps | kokoro 0.9.4, torch 2.16.0 | GPU via MPS, CPU fallback on | 826.9 | 327.7 |
| onnx-cpu | kokoro-onnx 0.7.0, onnxruntime 1.32.0 | CPU | 131.5 | 353.7 |
| onnx-coreml | kokoro-onnx 0.7.0, onnxruntime 1.32.0 | CoreML all units, CPU for unsupported nodes | 131.5 | 353.7 |

### short.txt

Input SHA-256 `bcc955af09b26640d41a3139a6c0b196e9e62798fc647c46ab702635560dbeff`.

| System | Runs | Cold start ms | First audio ms | Audio s | Synthesis s | RTF | First-pass RTF | x-realtime | Peak RSS MB | Peak footprint MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kokoro.blood | 5 | 22 (22–24) | 63 (62–73) | 4.3 (4.3–4.3) | 0.028 (0.027–0.028) | 0.0065 (0.0064–0.0065) | 0.0095 (0.0093–0.0116) | 154.8 (154.4–156.0) | 18 (18–18) | 86 (85–86) |
| pytorch-cpu | 5 | 2826 (2695–2844) | 3145 (3014–3168) | 4.4 (4.4–4.4) | 0.310 (0.306–0.316) | 0.0700 (0.0692–0.0713) | 0.0721 (0.0714–0.0731) | 14.3 (14.0–14.5) | 1579 (1578–1579) | 1495 (1495–1496) |
| pytorch-mps | 5 | 2917 (2842–3453) | 3152 (3079–4221) | 4.4 (4.4–4.4) | 0.131 (0.131–0.141) | 0.0297 (0.0297–0.0318) | 0.0521 (0.0506–0.3070) | 33.7 (31.5–33.7) | 1379 (1378–1379) | 2437 (2436–2446) |
| onnx-cpu | 5 | 236 (230–341) | 1654 (1619–1737) | 4.5 (4.5–4.5) | 1.385 (1.377–1.436) | 0.3043 (0.3027–0.3155) | 0.3109 (0.2929–0.3300) | 3.3 (3.2–3.3) | 698 (697–699) | 670 (669–671) |
| onnx-coreml | 5 | 1045 (1036–1105) | 2428 (2377–2507) | 4.5 (4.5–4.5) | 1.454 (1.295–1.515) | 0.3196 (0.2846–0.3330) | 0.3036 (0.2949–0.3083) | 3.1 (3.0–3.5) | 817 (816–820) | 671 (670–673) |

### article.txt

Input SHA-256 `87fba240c04cc485f1ab3fda39188452d3da37919678f039f39b85e45b8c99ca`.

| System | Runs | Cold start ms | First audio ms | Audio s | Synthesis s | RTF | First-pass RTF | x-realtime | Peak RSS MB | Peak footprint MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kokoro.blood | 5 | 22 (21–24) | 67 (66–70) | 41.3 (41.3–41.3) | 0.209 (0.206–0.214) | 0.0051 (0.0050–0.0052) | 0.0054 (0.0054–0.0056) | 197.8 (192.7–200.4) | 31 (31–31) | 150 (150–150) |
| pytorch-cpu | 5 | 2715 (2693–2774) | 3267 (3251–3328) | 40.9 (40.9–40.9) | 2.784 (2.765–2.822) | 0.0680 (0.0676–0.0689) | 0.0694 (0.0692–0.0699) | 14.7 (14.5–14.8) | 2913 (2912–2913) | 2830 (2829–2830) |
| pytorch-mps | 5 | 2887 (2873–2953) | 3233 (3201–3365) | 40.9 (40.9–40.9) | 1.201 (1.199–1.203) | 0.0293 (0.0293–0.0294) | 0.0326 (0.0325–0.0443) | 34.1 (34.0–34.1) | 1378 (1378–1379) | 2453 (2452–2454) |
| onnx-cpu | 5 | 236 (230–237) | 1841 (1786–1891) | 43.0 (43.0–43.0) | 6.511 (6.431–6.558) | 0.1516 (0.1497–0.1527) | 0.1528 (0.1482–0.1533) | 6.6 (6.5–6.7) | 923 (923–924) | 890 (889–891) |
| onnx-coreml | 5 | 1222 (1115–1263) | 2808 (2731–2867) | 43.0 (43.0–43.0) | 6.617 (6.435–6.685) | 0.1541 (0.1498–0.1556) | 0.1529 (0.1526–0.1552) | 6.5 (6.4–6.7) | 1040 (1040–1041) | 891 (890–892) |

### chapter.txt

Input SHA-256 `8cef43316253e6eda9a0da3e1c6abd265be46b9c5594ec70f637516569b4ad83`.

| System | Runs | Cold start ms | First audio ms | Audio s | Synthesis s | RTF | First-pass RTF | x-realtime | Peak RSS MB | Peak footprint MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kokoro.blood | 5 | 22 (22–23) | 51 (50–52) | 279.6 (279.6–279.6) | 1.330 (1.318–1.337) | 0.0048 (0.0047–0.0048) | 0.0048 (0.0048–0.0048) | 210.2 (209.1–212.0) | 49 (49–50) | 183 (183–184) |
| pytorch-cpu | 3 | 2857 (2851–2889) | 3012 (3006–3043) | 280.1 (280.1–280.1) | 21.071 (20.830–21.424) | 0.0752 (0.0744–0.0765) | 0.0759 (0.0749–0.0760) | 13.3 (13.1–13.4) | 2750 (2740–2772) | 2600 (2589–2606) |
| pytorch-mps | 3 | 2959 (2956–2990) | 3126 (3125–3290) | 280.1 (280.1–280.1) | 8.640 (8.640–8.643) | 0.0308 (0.0308–0.0308) | 0.0327 (0.0326–0.0362) | 32.4 (32.4–32.4) | 1837 (1836–1837) | 2960 (2959–2960) |
| onnx-cpu | 3 | 249 (239–255) | 1293 (1212–1309) | 263.0 (263.0–263.0) | 36.118 (34.978–36.120) | 0.1373 (0.1330–0.1373) | 0.1367 (0.1346–0.1387) | 7.3 (7.3–7.5) | 1005 (1004–1005) | 971 (970–971) |
| onnx-coreml | 3 | 1259 (1156–1276) | 2332 (2292–2342) | 263.0 (263.0–263.0) | 36.271 (35.764–36.327) | 0.1379 (0.1360–0.1381) | 0.1380 (0.1374–0.1382) | 7.3 (7.2–7.4) | 1102 (1101–1104) | 952 (951–955) |

## Full results on Linux

AMD Ryzen AI 9 HX 370 w/ Radeon 890M (AI Series), 12 cores, 29 GB, Linux 7.3.10-6-omarchy. One-minute load average before each run: 1.3–1.5.

Each cell is the median, with the lowest and highest run in brackets. MB is 10^6 bytes.

### Install size

| System | Version | Device | Install MB | Weights MB |
| --- | --- | --- | --- | --- |
| kokoro.blood | sha256:c4824c0f3d20 | GPU via Vulkan | 0.8 | 173.5 |

### short.txt

Input SHA-256 `bcc955af09b26640d41a3139a6c0b196e9e62798fc647c46ab702635560dbeff`.

| System | Runs | Cold start ms | First audio ms | Audio s | Synthesis s | RTF | First-pass RTF | x-realtime | Peak RSS MB | Peak footprint MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kokoro.blood | 5 | 33 (29–36) | 128 (126–133) | 4.3 (4.3–4.3) | 0.092 (0.090–0.093) | 0.0215 (0.0210–0.0218) | 0.0224 (0.0222–0.0227) | 46.4 (45.8–47.7) | 65 (63–65) | 286 (284–286) |

### article.txt

Input SHA-256 `87fba240c04cc485f1ab3fda39188452d3da37919678f039f39b85e45b8c99ca`.

| System | Runs | Cold start ms | First audio ms | Audio s | Synthesis s | RTF | First-pass RTF | x-realtime | Peak RSS MB | Peak footprint MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kokoro.blood | 5 | 33 (29–35) | 142 (137–223) | 41.3 (41.3–41.3) | 0.693 (0.674–0.714) | 0.0168 (0.0163–0.0173) | 0.0170 (0.0168–0.0181) | 59.6 (57.8–61.3) | 65 (63–65) | 337 (336–338) |

### chapter.txt

Input SHA-256 `8cef43316253e6eda9a0da3e1c6abd265be46b9c5594ec70f637516569b4ad83`.

| System | Runs | Cold start ms | First audio ms | Audio s | Synthesis s | RTF | First-pass RTF | x-realtime | Peak RSS MB | Peak footprint MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kokoro.blood | 5 | 30 (29–35) | 80 (79–87) | 279.6 (279.6–279.6) | 4.343 (4.297–4.499) | 0.0155 (0.0154–0.0161) | 0.0158 (0.0157–0.0208) | 64.4 (62.1–65.1) | 65 (63–65) | 352 (350–353) |
