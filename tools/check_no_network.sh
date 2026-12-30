#!/bin/bash
set -u

speaks=yes
if [ "${1:-}" = --without-speaking ]; then
    speaks=no
    shift
fi
if [ $# -ne 1 ] || [ ! -x "$1" ]; then
    echo "usage: $0 [--without-speaking] BINARY" >&2
    exit 2
fi

binary=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
root=$(cd "$(dirname "$0")/.." && pwd)
weights=${KOKORO_WEIGHTS:-$root/../.kokoro-dev/weights.bin}
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
failed=0

if [ "$(uname)" = Linux ]; then
    imports() { nm -D --undefined-only "$1" | sed 's/@.*//'; }
    libraries() { objdump -p "$1" | awk '$1 == "NEEDED" { print $2 }'; }
    offline=(unshare -rn)
    "${offline[@]}" true 2>/dev/null || offline=(sudo -n unshare -n)
else
    imports() { nm -u "$1"; }
    libraries() { otool -L "$1" | awk 'NR > 1 { print $1 }'; }
    offline=(sandbox-exec -p '(version 1)(allow default)(deny network*)')
fi

report() {
    if [ -z "$2" ]; then
        echo "ok    $1"
    else
        echo "FAIL  $1"
        echo "$2" | sed 's/^/        /'
        failed=1
    fi
}

manifests=
follow() {
    local manifest path
    manifest=$(cd "$1" 2>/dev/null && pwd)/package.blood
    case $'\n'"$manifests" in *$'\n'"$manifest"$'\n'*) return ;; esac
    manifests+=$manifest$'\n'
    for path in $(grep -oE 'path: *"[^"]+"' "$manifest" | cut -d'"' -f2); do
        follow "$(dirname "$manifest")/$path"
    done
}
follow "$root/app"
manifests=${manifests%$'\n'}
missing=$(for m in $manifests; do [ -f "$m" ] || echo "$m is missing"; done)
if [ -n "$missing" ]; then
    report "packages declare no network or process access" "$missing"
else
    without_caps=$(for m in $manifests; do grep -Eq '(^|[^_])caps:' "$m" || echo "$m declares no caps, which allows everything"; done)
    from_elsewhere=$(grep -nE 'source: *\.' $manifests | grep -vE 'source: *\.Path ')
    declared=$(grep -nE '\.(Net|Process)([^A-Za-z]|$)' $manifests)
    report "the $(echo "$manifests" | wc -l | tr -d ' ') packages in kokoro.blood declare no network or process access" "$without_caps$from_elsewhere$declared"
fi

if ! symbols=$(set -o pipefail; imports "$binary" 2>&1); then
    report "nm reads the binary" "$symbols"
fi
names='^_?(socket|socketpair|connect|connectx|bind|listen|accept|accept4|send|sendto|sendmsg|sendmmsg|sendfile|sendfile64|recv|recvfrom|recvmsg|recvmmsg|setsockopt|getsockopt|getsockname|getpeername|shutdown|if_nametoindex|getifaddrs|inet_.*|gethostby.*|getaddrinfo.*|getnameinfo|freeaddrinfo|(__)?res_.*|dns_.*|DNSService.*|CFHTTP.*|CFNetwork.*|CFSocket.*|CFStream.*Socket.*|CFHost.*|nw_.*|sec_protocol_.*|SSL.*|tls_.*|SecTrust.*|kCF.*(HTTP|Socket|Proxy).*|NSURL.*|OBJC_CLASS_\$_(NSURL.*|NSStream|NSInputStream|NSOutputStream|NSHost|NSNetService.*|NSSocketPort|NW.*))$'
report "imports no socket, DNS, CFNetwork, Network.framework, NSURL or TLS symbol" "$(echo "$symbols" | awk '{print $NF}' | grep -E "$names")"

linked=$(libraries "$binary")
report "links no networking library" "$(echo "$linked" | grep -Ei 'cfnetwork|network\.framework|networkextension|libnetwork|libresolv|libcurl|libssl|libcrypto|libtls|security\.framework|systemconfiguration|webkit|multipeer|libdns')"

if [ $speaks = yes ]; then
    echo "The night train leaves at nine." > "$scratch/text.txt"
    said=$("${offline[@]}" "$binary" --model "$weights" --voice af_heart --in "$scratch/text.txt" --out "$scratch/out.wav" 2>&1)
    status=$?
    bytes=$(cat "$scratch/out.wav" 2>/dev/null | wc -c | tr -d ' ')
    if [ $status -eq 0 ] && [ "$bytes" -gt 48000 ]; then
        report "synthesizes with all network access denied ($bytes bytes of audio)" ""
    else
        report "synthesizes with all network access denied" "exit $status, $bytes bytes of audio: $said"
    fi
else
    echo "note  not run, as asked: synthesizing with all network access denied, which needs the weights and a GPU"
fi

spelled=$(strings -a "$binary" | grep -xE '_?(socket|connect|connectx|bind|listen|accept|accept4|send|sendto|sendmsg|sendmmsg|recv|recvfrom|recvmsg|recvmmsg|getaddrinfo|gethostbyname|res_query|nw_[a-z_]+|dns_[a-z_]+|SSL[A-Za-z_]+|CFSocket[A-Za-z]*|CFHTTP[A-Za-z]*|CFNetwork.*|CFStreamCreatePairWithSocket.*|NSURL(Session|Connection|Request)[A-Za-z]*|NSStream|NWConnection)|.*/(CFNetwork|Network|Security|WebKit)\.framework/.*|.*/lib(curl|ssl|crypto|resolv|network)[-.0-9a-z]*\.dylib|lib(curl|ssl|crypto|resolv|nss_[a-z]+|gnutls|nghttp2)[-.0-9a-z]*\.so[.0-9]*')
report "spells no network function or library name that dlsym or dlopen could look up" "$spelled"

loaders=$(echo "$symbols" | awk '{print $NF}' | grep -E '^_?(dlopen|dlsym|syscall|NSAddImage|NSLookup.*|objc_getClass|objc_lookUpClass|NSClassFromString)' | tr '\n' ' ')
echo "note  imports that could reach a function by name or number: ${loaders:-none}"
echo "note  linked: $(echo "$linked" | xargs -n1 basename | tr '\n' ' ')"
exit $failed
