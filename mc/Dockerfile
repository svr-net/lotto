# syntax=docker/dockerfile:1.7
# The WebGPU Monte Carlo kernels: completes the shader modules, validates each with naga and tint, builds the benchmark.
#
#   docker build --network=host -t mc mc && docker run --rm mc [seeds [paths]]
#
# The image carries Mesa's Vulkan drivers: without a GPU it runs on the CPU (lavapipe); with one, give the container the
# device (--device /dev/dri). Behind a TLS-inspecting proxy add --secret id=ca,src=<CA bundle> to the build.
FROM mirror.gcr.io/library/rust:1-slim-trixie AS naga
RUN --mount=type=secret,id=ca,target=/etc/ssl/certs/ca-certificates.crt,required=false \
    cargo install --locked --root /out naga-cli@31.0.1

FROM mirror.gcr.io/library/debian:sid-slim AS toolchain
RUN --mount=type=secret,id=ca,target=/etc/ssl/certs/ca-certificates.crt,required=false \
    apt-get update && apt-get install -y --no-install-recommends g++ dawn-tools libwebgpu-dawn-dev mesa-vulkan-drivers && rm -rf /var/lib/apt/lists/*
COPY --from=naga /out/bin/naga /usr/local/bin/

FROM toolchain
WORKDIR /mc
COPY *.wgsl ./
# naga knows the subgroup functions but not yet the line that enables them, so it reads that module without it
RUN set -e; mkdir shaders; \
    cat core.wgsl reduce_workgroup.wgsl > shaders/mc.wgsl; \
    cat core.wgsl reduce_workgroup.wgsl adaptive.wgsl > shaders/mc_adaptive.wgsl; \
    { echo "enable subgroups;"; cat core.wgsl reduce_subgroup.wgsl; } > shaders/mc_subgroups.wgsl; \
    for m in shaders/*.wgsl; do grep -v '^enable subgroups;' $m > /tmp/m.wgsl; naga /tmp/m.wgsl; tint --format wgsl -o /dev/null $m; echo "$m: valid"; done
COPY bench.cpp ./
RUN g++ -std=c++20 -O2 -Wall -Wextra -Werror -o bench bench.cpp -lwebgpu_dawn
ENTRYPOINT ["./bench", "shaders"]
