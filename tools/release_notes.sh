#!/bin/bash
set -euo pipefail

version=$1
cd "$(dirname "$0")/.."
changes=$(awk -v heading="## [$version]" 'index($0, "## [") == 1 { inside = index($0, heading) == 1; next } inside' CHANGELOG.md)
if [ -z "${changes//[[:space:]]/}" ]; then
    echo "CHANGELOG.md has no section for $version" >&2
    exit 1
fi
echo "$changes"
cat <<NOTES

## Install

Needs a Mac with an M1 or newer and macOS 26 or newer, or Linux on x86-64 with glibc 2.36 or newer and a Vulkan 1.2 driver. The weights are a separate download, 173 MB, and stay the same between versions.

\`\`\`sh
platform=\$([ "\$(uname)" = Linux ] && echo linux-x86_64 || echo macos-arm64)
mkdir kokoro.blood && cd kokoro.blood
curl -fsSL https://github.com/lautalom/kokoro.blood/releases/download/v$version/kokoro.blood-$version-\$platform.tar.gz | tar xz
curl -fLO https://github.com/lautalom/kokoro.blood/releases/download/weights-1/weights.bin
echo "Hello from kokoro dot blood." | ./kokoro.blood --model weights.bin --voice af_heart --in /dev/stdin --play
\`\`\`

\`SHA256SUMS.txt\` covers every file. The Mac programs are not notarized. If you download them with a browser, macOS blocks them until you run \`xattr -d com.apple.quarantine kokoro.blood kokoro-serve\`.
NOTES
