#!/bin/bash
set -euo pipefail

tag=$1
weights=$2
root=$(cd "$(dirname "$0")/.." && pwd)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT

gh release download "$tag" --repo lautalom/kokoro.blood --dir "$scratch"
ln "$weights" "$scratch/weights.bin" 2>/dev/null || cp "$weights" "$scratch/weights.bin"
cd "$scratch"
shasum -a 256 -c SHA256SUMS.txt
tar xzf kokoro.blood-*.tar.gz
test "$(./kokoro.blood --version)" = "kokoro.blood ${tag#v}"
KOKORO_WEIGHTS=$scratch/weights.bin "$root/tools/check_no_network.sh" ./kokoro.blood
./kokoro.blood --model weights.bin --voice af_heart --in "$root/bench/inputs/article.txt" --out article.wav --verify-weights
"$root/build/kokoro.blood" --model weights.bin --voice af_heart --in "$root/bench/inputs/article.txt" --out local.wav
cmp article.wav local.wav
echo "ok    the $tag binary speaks on this Mac, with the same samples as the local build"
