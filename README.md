# kokoro.blood

![kokoro.blood: text to speech for Apple Silicon](docs/hero.png)

Kokoro-82M text-to-speech for Apple Silicon. One 487 KB binary written in Blood and Metal, with no Python and no network access.

A five-minute chapter on an Apple M6:

| | kokoro.blood | PyTorch, same GPU | ONNX, CPU |
|---|---|---|---|
| Launch to the last word | **1.35 s** | 12.1 s | 36.2 s |
| Launch to first audio, streamed | **52 ms** | 3126 ms | 1293 ms |
| Peak memory, GPU included | **183 MB** | 2960 MB | 971 MB |
| Install size without weights | **0.49 MB** | 827 MB | 132 MB |

[BENCHMARKS.md](BENCHMARKS.md) has the method and the caveats, and [bench/results.jsonl](bench/results.jsonl) every timed run.

## Install

Needs a Mac with an M1 or newer and macOS 26 or newer, for Metal 4. Virtual machines do not offer it. The weights are a separate 173 MB download.

```sh
mkdir kokoro.blood && cd kokoro.blood
curl -fsSL https://github.com/lautalom/kokoro.blood/releases/download/v0.1.0/kokoro.blood-0.1.0-macos-arm64.tar.gz | tar xz
curl -fLO https://github.com/lautalom/kokoro.blood/releases/download/weights-1/weights.bin
echo "Hello from kokoro dot blood." | ./kokoro.blood --model weights.bin --voice af_heart --in /dev/stdin --play
```

The first launch takes about a quarter of a second longer, because macOS checks the binary and compiles its shaders.

It has only been run on an M6. Apple lists the GPU features it uses for every M-series chip, but M5 and newer have extra matrix hardware, so expect lower speeds on M1 to M4. [Your numbers are welcome](CONTRIBUTING.md).

## Use

```
kokoro.blood --model weights.bin --voice NAME --in text.txt (--out out.wav [--stream] | --play) [--bench] [--verify-weights]
```

- Text or Markdown in, 24 kHz mono 16-bit WAV out. American English only.
- `--play` speaks through the Mac's sound output. It stays a few seconds ahead of the speech and then rests, so a long book needs no more memory than a chapter.
- `--in /dev/stdin` and `--out /dev/stdout` work with pipes.
- `--stream` writes the first sentence as soon as it is ready, then the rest in order.
- `--verify-weights` checks every tensor's checksum. The file's structure and index are always checked.
- `--bench` prints one JSON line of timings to stderr.

Voices: `af_alloy` `af_aoede` `af_bella` `af_heart` `af_jessica` `af_kore` `af_nicole` `af_nova` `af_river` `af_sarah` `af_sky` `am_adam` `am_echo` `am_eric` `am_fenrir` `am_liam` `am_michael` `am_onyx` `am_puck` `am_santa`

Known limits: names missing from the dictionary are guessed by rule and can be wrong, some same-spelling words get the wrong reading ("the dove dove"), and dates such as 10/12/2024 are read as plain numbers.

## No network

Each Blood package lists what it may touch. The app gets files, standard input and output, and the environment. The text, engine and speaker packages get nothing. A package that uses the network without declaring it does not compile. The compiler cannot see inside the two native files, `engine/shim.m` for Metal and `speaker/shim.c` for sound, so `tools/check_no_network.sh` checks the finished binary: no socket, DNS, TLS or URL symbols, and it speaks with all network access denied. CI runs everything but the speaking on every change, because its virtual Macs have no Metal 4.

## Build

Needs Blood 0.0.26 and the Xcode Command Line Tools. Full Xcode is not needed.

```
blood check && blood test
tools/build.sh
KOKORO_WEIGHTS=weights.bin tools/check_no_network.sh build/kokoro.blood
```

## Make weights.bin yourself

The published file comes from these steps, and they reproduce it byte for byte. None of this ships. The tools expect a `.kokoro-dev` folder next to the checkout.

```
DEV=../.kokoro-dev
uv venv -p 3.12 $DEV/venv-torch
uv pip install -p $DEV/venv-torch/bin/python kokoro==0.9.4 soundfile psutil
mkdir -p $DEV/model/voices
HF=https://huggingface.co/hexgrad/Kokoro-82M/resolve/main
curl -fL -o $DEV/model/kokoro-v1_0.pth $HF/kokoro-v1_0.pth
curl -fL -o $DEV/model/config.json $HF/config.json
curl -fL -o $DEV/model/voices/af_heart.pt $HF/voices/af_heart.pt
curl -fL -o $DEV/model/voices-v1.0.bin https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
$DEV/venv-torch/bin/python tools/export_weights.py
```

## Layout

| Path | What it is |
|---|---|
| `text/` | normalization, sentence splitting and pronunciation, pure Blood |
| `engine/` | the model in Blood, plus the Metal kernels and their native code (`shim.m`) |
| `speaker/` | plays samples through the Mac's sound output (`shim.c`) |
| `app/` | command line and WAV output |
| `tools/` | weight exporter, PyTorch reference, no-network check |
| `bench/` | benchmark harness and audio checks |
| `video/` | the launch video, in Remotion |
| `docs/CONTRACT.md` | file format and the rules the parts agree on |

## License

Apache-2.0. The weights and the pronunciation dictionary are Apache-2.0 works by hexgrad; [NOTICE](NOTICE) lists every source. Pull requests are closed automatically; [CONTRIBUTING.md](CONTRIBUTING.md) says what helps instead.
