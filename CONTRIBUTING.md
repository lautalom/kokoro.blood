# Contributing

Code contributions are NOT welcome. Do not open pull requests unless a maintainer explicitly invited one; other pull requests are closed automatically, and CI does not run on forks.

Review capacity is the bottleneck. Reviewing an outside patch takes more effort than writing the change directly. If you want kokoro.blood to behave differently for your own use, fork it under the Apache-2.0 license and build your own copy.

## What is welcome

**Benchmark results from other machines.** Everything in [BENCHMARKS.md](BENCHMARKS.md) comes from one M6 and one Radeon 890M. NVIDIA, Intel and M1 to M5 are the most useful. Run your text with `--bench` and post the JSON line in [Discussions](https://github.com/lautalom/kokoro.blood/discussions) with your chip or GPU, memory, and system version.

**Bug reports** in [Issues](https://github.com/lautalom/kokoro.blood/issues). Include `kokoro.blood --version`, your chip or GPU, your system version, the exact command, and what happened versus what you expected. For a wrong pronunciation, give the shortest sentence that shows it and the voice you used. Do not post private text.

**Feature ideas** in [Discussions](https://github.com/lautalom/kokoro.blood/discussions). React to an existing one instead of opening another for the same request.
