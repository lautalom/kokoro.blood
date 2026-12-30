#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p build
if [ "$(uname)" = Linux ]; then
    tools/shaders.sh
fi
blood build kokoro.main --opt s --lto full -o build/kokoro.blood
blood build kokoro_serve.main --opt s --lto full -o build/kokoro-serve
