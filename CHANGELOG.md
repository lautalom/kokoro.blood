# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.1.0] - 2026-12-30

First version.

### Added

- Kokoro-82M text-to-speech on Apple Silicon in one native binary, with no Python, no espeak-ng and no network access.
- 20 American English voices, chosen with `--voice`.
- Plain text or Markdown in: headings and list items stand alone, and links are read as their text.
- `--play` speaks through the Mac's sound output, staying only a few seconds ahead.
- `--stream` writes the first sentence as soon as it is ready. `--in /dev/stdin` and `--out /dev/stdout` work with pipes.
- `--verify-weights` checks every tensor's checksum, and `--bench` prints timings as JSON.
