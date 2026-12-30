# kokoro.blood

![kokoro.blood: text to speech for Mac and Linux](docs/hero.png)

Text-to-speech that runs on your own computer, on **Mac and Linux**. It runs the Kokoro-82M voice model on your GPU from a single program under 1 MB, with no Python and no network access. It is written in Blood, with Metal kernels for the Mac and Vulkan kernels for Linux.

A second, optional program, `kokoro-serve`, answers the same requests as OpenAI's speech API.

A five-minute chapter:

| | kokoro.blood on Linux, Radeon 890M | kokoro.blood on Mac, Apple M6 | PyTorch, same M6 | ONNX, same M6 |
|---|---|---|---|---|
| Launch to first audio, streamed | **87 ms** | **104 ms** | 3126 ms | 1293 ms |
| Launch to the last word | **4.35 s** | **1.43 s** | 12.1 s | 36.2 s |
| Peak memory, GPU included | **353 MB** | **183 MB** | 2960 MB | 971 MB |
| Install size without weights | **0.79 MB** | **0.50 MB** | 827 MB | 132 MB |

PyTorch ran on the GPU and ONNX on the processor, the fastest choice for each. They were not measured on Linux. kokoro.blood is launched after a few seconds of rest, which costs it some speed; the others were not slowed that way. [BENCHMARKS.md](BENCHMARKS.md) has the method and the caveats, and [bench/](bench) every timed run.

## Install

| | You need |
|---|---|
| **Linux** | x86-64, glibc 2.36 or newer (Ubuntu 24.04, Debian 12), and a Vulkan 1.2 driver for your GPU |
| **Mac** | an M1 or newer and macOS 26 or newer, for Metal 4, which virtual machines do not offer |

The same commands work on both. The weights are a separate 173 MB file.

```sh
platform=$([ "$(uname)" = Linux ] && echo linux-x86_64 || echo macos-arm64)
mkdir kokoro.blood && cd kokoro.blood
curl -fsSL https://github.com/lautalom/kokoro.blood/releases/download/v0.3.0/kokoro.blood-0.3.0-$platform.tar.gz | tar xz
curl -fLO https://github.com/lautalom/kokoro.blood/releases/download/weights-1/weights.bin
echo "Hello from kokoro dot blood." | ./kokoro.blood --model weights.bin --voice af_heart --in /dev/stdin --play
```

The first launch takes a little longer, because the system compiles the shaders: about a quarter of a second on the M6, and less than a tenth on the Radeon.

It has been run on two GPUs, so [your numbers are welcome](CONTRIBUTING.md):

- **Linux:** an AMD Radeon 890M, which is built into the processor. NVIDIA, Intel and separate graphics cards have not been tried. Without a GPU, Mesa's software driver works on the processor, much more slowly.
- **Mac:** an M6. Apple lists the GPU features it uses for every M-series chip, but M5 and newer have extra matrix hardware, so expect lower speeds on M1 to M4.

It does not run on Windows or on Intel Macs.

## Use

```
kokoro.blood --model weights.bin --voice NAME --in text.txt (--out out.wav [--stream] | --play) [--speed 1] [--bench] [--verify-weights]
kokoro.blood --model weights.bin --voices
```

- Text or Markdown in, 24 kHz mono 16-bit WAV out. American English only.
- `--play` speaks through the default sound output, on Linux with ALSA's library (`libasound.so.2`), which also reaches PipeWire and PulseAudio. It stays a few seconds ahead of the speech and then rests, so a long book needs no more memory than a chapter.
- `--in /dev/stdin` and `--out /dev/stdout` work with pipes.
- `--stream` writes the first sentence as soon as it is ready, then the rest in order.
- `--speed` takes 0.25 to 4. The model speaks faster or slower, so the pitch stays natural.
- `--verify-weights` checks every tensor's checksum. The file's structure and index are always checked.
- `--bench` prints one JSON line of timings to stderr.

Voices, also printed by `--voices`: `af_alloy` `af_aoede` `af_bella` `af_heart` `af_jessica` `af_kore` `af_nicole` `af_nova` `af_river` `af_sarah` `af_sky` `am_adam` `am_echo` `am_eric` `am_fenrir` `am_liam` `am_michael` `am_onyx` `am_puck` `am_santa`

Known limits: names missing from the dictionary are guessed by rule and can be wrong, some same-spelling words get the wrong reading ("the dove dove"), and dates such as 10/12/2024 are read as plain numbers.

## OpenAI-compatible server

```sh
./kokoro-serve --model weights.bin
```

This listens on `http://127.0.0.1:8880/v1`. Point anything that uses OpenAI's speech API at that address, with any API key:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8880/v1", api_key="unused")
with client.audio.speech.with_streaming_response.create(
    model="tts-1", voice="alloy", input="Hello from my own computer."
) as reply:
    reply.stream_to_file("hello.mp3")
```

In Open WebUI, choose OpenAI as the text-to-speech engine and give it the same address. This follows Open WebUI's source code; it has not been tried in a running copy.

- `POST /v1/audio/speech` takes `input`, `voice`, `response_format` (`mp3`, `wav` or `pcm`) and `speed`. Audio is sent while it is being made: for one sentence the first of it arrives about 110 ms after the request on an M6, 60 ms when requests follow each other closely, and 130 ms on the Radeon.
- `GET /v1/audio/voices` and `GET /v1/models` list what there is. Any `model` is accepted, and there is only one.
- OpenAI's voice names work, but they are different voices: `alloy` `echo` `nova` and `onyx` are the Kokoro voices of the same name, `ash` is `am_michael`, `ballad` is `am_fenrir`, `cedar` is `am_eric`, `coral` is `af_bella`, `fable` is `am_puck`, `marin` is `af_heart`, `sage` is `af_sarah`, `shimmer` is `af_sky`, `verse` is `am_liam`.
- `instructions` are ignored, and the log says so. `opus`, `aac`, `flac` and `stream_format: sse` are refused.
- MP3 is 128 kbit/s mono.
- Only this computer can connect, and requests from web pages are refused. `--host 0.0.0.0` lets other devices in. There is no password and no encryption, so do that only on a network you trust.
- It runs `kokoro.blood` once per request, two at a time, and the others wait their turn. Keep both programs in the same folder. Between requests it uses 3 to 18 MB of memory and no GPU.
- The log has one line per request, without the text.

## No network

This is about `kokoro.blood`. `kokoro-serve` is a separate program because it needs the network, and nothing here starts it for you.

Each Blood package lists what it may touch. The app gets files, standard input and output, and the environment. The text, engine and speaker packages get nothing. A package that uses the network without declaring it does not compile. The compiler cannot see inside the native files for the GPU and for sound, so `tools/check_no_network.sh` checks the finished binary: no socket, DNS, TLS or URL symbols, and it speaks with all network access denied. CI runs all of it on Linux for every change to the code, and everything but the speaking on the Mac, because its virtual Macs have no Metal 4. On Linux, `--play` talks to your sound server through ALSA, as any program with sound does.

## Build

Needs Blood 0.0.26. On a Mac, also the Xcode Command Line Tools; full Xcode is not needed. On Linux, also Clang, git, `glslc` and the Vulkan headers (`apt install clang git glslc libvulkan-dev`), and `mpg123` for the last line.

```
tools/build.sh
blood check && blood test
KOKORO_WEIGHTS=weights.bin tools/check_no_network.sh build/kokoro.blood
python3 serve/check.py build/kokoro-serve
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
| `engine/` | the model in Blood, plus the GPU kernels and their native code: Metal (`kernels.metal`, `shim.m`) and Vulkan (`kernels.comp`, `vulkan.c`) |
| `speaker/` | plays samples through the sound output, on the Mac (`shim.c`) and Linux (`alsa.c`) |
| `app/` | command line and WAV output |
| `mp3/` | MP3 encoder, pure Blood |
| `serve/` | the OpenAI-compatible server, `kokoro-serve` |
| `tools/` | weight exporter, PyTorch reference, no-network check |
| `bench/` | benchmark harness and audio checks |
| `video/` | the launch video, in Remotion |
| `docs/CONTRACT.md` | file format and the rules the parts agree on |

## License

Apache-2.0. The weights and the pronunciation dictionary are Apache-2.0 works by hexgrad; [NOTICE](NOTICE) lists every source. Pull requests are closed automatically; [CONTRIBUTING.md](CONTRIBUTING.md) says what helps instead.
