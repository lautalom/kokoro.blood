# kokoro.blood contract

Fixed before parallel work starts. A worker that needs to change something here asks the coordinator first.

## Toolchain and machine

- Blood 0.0.26, release tag `v0.0.26`, commit `5e39bf1df33b6f948a10ad29dc8060682bf0233d`, `blood --version` = `#26b18274`, macOS arm64 archive SHA-256 `d057a989731a975d68da322a5cee546b72dff5a0553ae9a7df0bf3cdbe2bf028`.
- `export PATH="$HOME/.blood/bin:$PATH"`. Docs: `~/.blood/default/share/skill/SKILL.md`, `blood guide <topic>`.
- Apple M6, 12 cores, 32 GB, macOS 27.3.1 (26C91), Command Line Tools only.
- `xcrun metal` is not installed. Shaders ship as source, embedded with C23 `#embed` in the shim and compiled with `newLibraryWithSource`.
- Linux: AMD Ryzen AI 9 HX 370 with a Radeon 890M, Mesa RADV. `tools/shaders.sh` compiles `kernels.comp` to SPIR-V with `glslc`, and `vulkan.c` includes the result. Releases are built on Ubuntu 24.04.
- Dev assets (never shipped, outside the repo): `../.kokoro-dev`, next to the checkout
  - `venv-torch/bin/python` (kokoro 0.9.4, misaki 0.9.4, torch, spaCy en_core_web_sm)
  - `venv-onnx/bin/python` (kokoro-onnx 0.7.0)
  - `model/kokoro-v1_0.pth`, `model/config.json`, `model/voices/af_heart.pt`, `model/kokoro-v1.0.onnx`, `model/voices-v1.0.bin`
  - `weights.bin` is the exporter's output path.

## Layout and ownership

| Path | Package | Owner | FFI | caps |
|---|---|---|---|---|
| `text/` | `kokoro_text` | text worker | none | `[]` |
| `engine/` | `kokoro_engine` | engine worker | only here | `[]` |
| `speaker/` | `kokoro_speaker` | integration | sound output only | `[]` |
| `app/` | `kokoro` (binary `kokoro.blood`) | integration | none | `[.Fs, .Stdio, .Env, .Clock]` at most |
| `mp3/` | `kokoro_mp3` | integration | none | `[]` |
| `serve/` | `kokoro_serve` (binary `kokoro-serve`) | integration | none | network and processes |
| `tools/lexicon.py` | - | text worker | | |
| `tools/export_weights.py`, `tools/reference.py` | - | engine worker | | |
| `bench/` | - | bench worker | | |

Each Blood package stands alone until integration adds the root `workspace.blood`, so run `blood` from inside the package folder. No package that `kokoro.blood` is built from may declare `.Net` or `.Process`.

## Weight container `weights.bin`

Little endian. The file is mapped read-only and wrapped once by `newBufferWithBytesNoCopy`; nothing is copied. On Linux it is copied once into GPU memory.

Header, 64 bytes: magic `KOKOROB1` (8 bytes), `u32` version = 1, `u32` entry_count, `u64` index_offset, `u64` index_bytes, `u64` file_bytes, `u32` index_crc32, zero padding.

Index entry, 128 bytes: `name` 64 bytes NUL padded, `u32` dtype (0 = f16, 1 = f32, 2 = u8, 3 = u32), `u32` rank, `u32[4]` dims (unused = 1), `u64` offset, `u64` bytes, `u32` crc32 of the data, zero padding.

- CRC-32 is the zlib polynomial. Data offsets are 64-byte aligned. The file is zero padded to a multiple of 16384.
- Opening always checks magic, version, `file_bytes` against the real size, the index CRC, and that every entry is in bounds and its byte count matches dtype and dims. Data CRCs are checked only on request: reading all 173 MB takes about 8 ms of a 25 ms start, and longer when the file is not in memory yet. Samples that are not finite are always refused.
- Entries that cross a boundary: `g2p.lexicon` (u8, opaque, built by `tools/lexicon.py: build_lexicon() -> bytes`) and `voice.<name>` (f16, `[510, 256]`). Every other name and tensor layout is private to the exporter and engine. Weight norm is fused at export.

## Text to engine

```
pub struct Utterance { tokens: Vec<u32>, style_row: u64 }
```

- `tokens` is `[0, ids.., 0]` using `config.json` `vocab`, at most 512 long. `style_row` is the phoneme codepoint count minus 1, counted before unknown symbols are dropped, as PyTorch does (`pack[len(ps)-1]`), and at most 509.
- `kokoro_text` exposes one entry point: text plus lexicon bytes to an ordered list of utterances, one per sentence. Sentences over the limit split at clause punctuation, then at spaces. The first utterance is kept short, splitting at the first clause boundary if the sentence is long, for low time to first audio.
- `kokoro_engine` defines its own identical struct; the app converts. No shared package is needed for two fields.
- The engine takes a batch of utterances and a speed, and returns 24 kHz mono `f32` samples per utterance, in input order.

## Model behaviour

- Reference: `kokoro/model.py: forward_with_tokens`. Speed divides the predicted durations before they are rounded, from 0.25 to 4.
- InstanceNorm and the bidirectional LSTMs see the whole utterance. Padding must therefore be masked: masked mean and variance, reverse LSTM starting at the true end, zeros past the end before every convolution. **A batched result must match the same utterance run alone.**
- As built, the engine packs utterances end to end instead of padding them to a common length, so length buckets have nothing to save. Measured on the chapter, sorting by length gave no clear gain inside streaming windows and 1.1 to 1.4% over the whole text.
- Noise is deterministic and per utterance, so output does not depend on batching. All arithmetic is wrapping `u32`:

```
hash(k, i):  z = i + 0x9E3779B9 * (k + 1)
             z ^= z >> 16;  z *= 0x21f0aaad;  z ^= z >> 15;  z *= 0x735a2d97;  z ^= z >> 15
uniform(k, i) = (float(z >> 8) + 0.5) / 2^24
normal(k, i)  = sqrt(-2 ln uniform(k, 2i)) * cos(2 pi uniform(k, 2i + 1))

SineGen rand_ini[h]        = uniform(0, h) for h in 1..8, and 0 for h = 0
SineGen randn_like[t, h]   = normal(1, 9 t + h)
```

`tools/reference.py` patches `torch.rand` and `torch.randn_like` in `kokoro.istftnet` with exactly this.

## Between kokoro-serve and kokoro.blood

`kokoro-serve` runs the `kokoro.blood` next to it once per request, at most two at a time.

- `--model FILE --voices` prints one voice name per line.
- `--in /dev/stdin --out /dev/stdout --stream` writes a 44-byte WAV header, then the samples as they are ready.
- Exit code 3 means the text has nothing to say. Any other failure is 1, with the reason on stderr.

## The `--bench` line

One JSON object on stderr, after the output is complete. All values are integers.

| Field | Meaning |
|---|---|
| `ready_ns` | process start, as the binary sees it, to model loaded and pipelines ready |
| `first_audio_ns` | same clock, to the first samples being available to the caller |
| `report_ns` | same clock, read just before this line is written |
| `synth_first_ns` | text in hand to last samples, first pass, no warm-up; includes text processing |
| `synth_repeat_ns` | the same work done again in the same process |
| `audio_samples` | samples produced by one pass |
| `arena_bytes` | optional: GPU memory that the system leaves out of the process footprint, which is the working memory on macOS and also the weights on Linux; the harness adds it to the peak footprint |

The harness subtracts `report_ns` from the arrival time it sees outside and adds the gap to `ready_ns` and `first_audio_ns`, so exec and dyld time counts. Every system reports both passes; output files come from the first.

## Code rules

- No code comments in any language. Put the reason in names and tests.
- Smallest thing that fully works. No options, layers or files nobody asked for.
- Never report a number that was not measured. Failures are reported with their output.
- Final benchmark numbers are taken only when no other worker is running.
