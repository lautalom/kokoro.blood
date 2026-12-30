# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.3.0] - 2026-12-30

### Added

- Linux on x86-64, with the same voices, options, server and sound output as on the Mac. The GPU kernels are written again for Vulkan. Tested on an AMD Radeon 890M and on Mesa's software driver.

## [0.2.0] - 2026-12-30

### Added

- `kokoro-serve`, a second program that answers OpenAI's speech API on your own Mac, as MP3, WAV or PCM. `kokoro.blood` itself still has no network access.
- `--speed`, from 0.25 to 4.
- `--voices` lists the voices in the weights file.

### Changed

- The exit code is 3 when the text has nothing to say. It was 1.

## [0.1.0] - 2026-12-30

First version.

### Added

- Kokoro-82M text-to-speech on Apple Silicon in one native binary, with no Python, no espeak-ng and no network access.
- 20 American English voices, chosen with `--voice`.
- Plain text or Markdown in: headings and list items stand alone, and links are read as their text.
- `--play` speaks through the Mac's sound output, staying only a few seconds ahead.
- `--stream` writes the first sentence as soon as it is ready. `--in /dev/stdin` and `--out /dev/stdout` work with pipes.
- `--verify-weights` checks every tensor's checksum, and `--bench` prints timings as JSON.
