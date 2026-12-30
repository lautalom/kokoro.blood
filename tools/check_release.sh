#!/bin/bash
set -euo pipefail

tag=$1
weights=$2
root=$(cd "$(dirname "$0")/.." && pwd)
scratch=$(mktemp -d)
server=
trap 'rm -rf "$scratch"; [ -z "$server" ] || kill "$server"' EXIT

case "$(uname)" in
Darwin) platform=macos-arm64 ;;
Linux) platform=linux-x86_64 ;;
esac

gh release download "$tag" --repo lautalom/kokoro.blood --dir "$scratch"
ln "$weights" "$scratch/weights.bin" 2>/dev/null || cp "$weights" "$scratch/weights.bin"
cd "$scratch"
if command -v sha256sum >/dev/null; then sha256sum -c SHA256SUMS.txt; else shasum -a 256 -c SHA256SUMS.txt; fi
tar xzf kokoro.blood-*-$platform.tar.gz
test "$(./kokoro.blood --version)" = "kokoro.blood ${tag#v}"
test "$(./kokoro-serve --version)" = "kokoro-serve ${tag#v}"
KOKORO_WEIGHTS=$scratch/weights.bin "$root/tools/check_no_network.sh" ./kokoro.blood
./kokoro.blood --model weights.bin --voice af_heart --in "$root/bench/inputs/article.txt" --out article.wav --verify-weights
"$root/build/kokoro.blood" --model weights.bin --voice af_heart --in "$root/bench/inputs/article.txt" --out local.wav
cmp article.wav local.wav
port=18880
./kokoro-serve --model weights.bin --port $port 2>server.log &
server=$!
until grep -q "/v1 with" server.log; do kill -0 $server; sleep 0.1; done
python3 -c 'import json, sys; print(json.dumps(dict(input=sys.stdin.read(), voice="marin", response_format="pcm")))' <"$root/bench/inputs/article.txt" >order.json
curl -fsS -o article.pcm -H "Content-Type: application/json" --data-binary @order.json http://127.0.0.1:$port/v1/audio/speech
tail -c +45 article.wav | cmp - article.pcm
echo "ok    the $tag programs for $platform speak on this machine, with the same samples as the local build"
