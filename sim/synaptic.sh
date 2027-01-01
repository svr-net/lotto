#!/bin/sh
# Puts the Synaptic release that builds crowd.synaptic into the folder given (Linux on x86_64), its checksum checked:
#   sh sim/synaptic.sh sim/bin/synaptic
set -eu
version=14.1.1 sha256=489fe413632f49cacd79ec2fda298d939d2bbf7238091c55a0d2b78f1e8089f1
mkdir -p "$1"
curl -sSfL --retry 3 -o "$1/release.tar.gz" "https://github.com/svr-net/synaptic/releases/download/v$version/synaptic-$version-linux-x86_64.tar.gz"
echo "$sha256  $1/release.tar.gz" | sha256sum -c -
tar -xzf "$1/release.tar.gz" -C "$1" --strip-components=1
rm "$1/release.tar.gz"
