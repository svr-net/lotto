# syntax=docker/dockerfile:1.7
# Builds the native programs (assimilate, euromillions, fetch, tests) on Debian, with Synaptic for crowd.synaptic, and the
# browser simulator on Alpine. The toolchain layers are cached, so only the compile steps rerun when a source changes.
#
#   native programs: docker build --network=host --target native --output type=local,dest=sim/bin sim
#   browser build:   docker build --network=host --target web --output type=local,dest=results/exports sim
#
# Behind a TLS-inspecting proxy add: --secret id=ca,src=<CA bundle> (mounted only while packages install).
ARG DEBIAN=mirror.gcr.io/library/debian:trixie-slim
ARG ALPINE=mirror.gcr.io/library/alpine:3.20

FROM ${DEBIAN} AS native-toolchain
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl g++ && rm -rf /var/lib/apt/lists/*
COPY synaptic.sh /
RUN --mount=type=secret,id=ca,target=/etc/ssl/certs/ca-certificates.crt,required=false sh /synaptic.sh /opt/synaptic
WORKDIR /src

FROM native-toolchain AS native-build
COPY *.hpp *.cpp crowd.synaptic ./
RUN set -e; /opt/synaptic/bin/synaptic build --lib crowd.synaptic -o crowd; \
    build() { g++ -std=c++20 -O3 -march=x86-64-v2 -Wall -Wextra -Werror -pthread -static -I. -o "$1" "$1.cpp" $2; }; \
    build fetch; build assimilate; build euromillions "euro_main.cpp euro_stars.cpp crowd.a"; build tests "euro_main.cpp euro_stars.cpp crowd.a"

FROM scratch AS native
COPY --from=native-build /src/assimilate /src/euromillions /src/fetch /src/tests /

FROM ${ALPINE} AS web-build
RUN --mount=type=cache,target=/var/cache/apk,sharing=locked \
    --mount=type=secret,id=ca,target=/etc/ssl/certs/ca-certificates.crt,required=false \
    apk add clang lld wasi-libc wasi-libcxx wasi-compiler-rt
WORKDIR /src
COPY games.hpp kernel.hpp web.cpp ./
RUN clang++ --target=wasm32-wasi --sysroot=/usr/share/wasi-sysroot -std=c++20 -O3 -Wall -Wextra -Werror \
      -fno-exceptions -fno-rtti -mexec-model=reactor -Wl,--strip-all -o lotto_sim.wasm web.cpp && ls -l lotto_sim.wasm

FROM scratch AS web
COPY --from=web-build /src/lotto_sim.wasm /lotto_sim.wasm
