#!/bin/sh
# Puts the Synaptic release that builds crowd.synaptic into the folder given (Linux on x86_64), its checksum checked:
#   sh sim/synaptic.sh sim/bin/synaptic
set -eu
version=14.5.0 sha256=8da4e7511181297f71d60809b5b3a48a917b3871072accfc8f74131bd7e1f22b
mkdir -p "$1"
curl -sSfL --retry 3 -o "$1/release.tar.gz" "https://github.com/svr-net/synaptic/releases/download/v$version/synaptic-$version-linux-x86_64.tar.gz"
echo "$sha256  $1/release.tar.gz" | sha256sum -c -
tar -xzf "$1/release.tar.gz" -C "$1" --strip-components=1
rm "$1/release.tar.gz"
