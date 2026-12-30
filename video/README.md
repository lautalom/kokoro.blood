# Launch video

57 seconds in Remotion, made for version 0.1.0. kokoro.blood speaks every line, `make_audio.py` synthesizes the music, and the race runs at true speed from the medians in `../bench/results.jsonl`.

Needs Node 24, a build in `../build` and the weights.

```sh
npm ci
python3 make_audio.py --weights ../weights.bin
npm run render
```

`src/timeline.json` sets the beat of every scene and line. `make_audio.py` needs numpy, and stops if a line no longer fits its scene. Remotion is free for individuals and small teams; [check its license](https://www.remotion.dev/license) otherwise.
