ARG UBUNTU_VERSION=24.04
# This needs to generally match the container host's environment.
ARG ROCM_VERSION=7.2.1
# Target the ROCm build image (the -complete tag bundles rocBLAS/hipBLAS/rocWMMA headers)
ARG BASE_ROCM_DEV_CONTAINER=docker.io/rocm/dev-ubuntu-${UBUNTU_VERSION}:${ROCM_VERSION}-complete

ARG BUILD_DATE=N/A
ARG APP_VERSION=N/A
ARG APP_REVISION=N/A

ARG NODE_VERSION=24

FROM docker.io/node:$NODE_VERSION AS web

ARG APP_VERSION

WORKDIR /app/tools/ui

COPY tools/ui/package.json tools/ui/package-lock.json ./
RUN npm ci

COPY tools/ui/ ./
RUN LLAMA_BUILD_NUMBER="$APP_VERSION" npm run build

### Build image -- mirrors .devops/cuda.Dockerfile, but for AMD (HIP)
FROM ${BASE_ROCM_DEV_CONTAINER} AS build

# GPU architecture(s) to build for. gfx1100 = RX 7900 XT/XTX. Semicolon-separated for more,
# e.g. 'gfx1100;gfx1201'. Must match the card(s) actually installed -- a HIP binary built for the
# wrong gfx target fails at runtime with "invalid device function".
ARG ROCM_DOCKER_ARCH=gfx1100
# Git commit info passed from host (avoids needing .git in build context)
ARG GIT_COMMIT=unknown
ARG GIT_COUNT=0

ENV AMDGPU_TARGETS=${ROCM_DOCKER_ARCH}

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && \
    apt-get install -y build-essential cmake python3 python3-pip git libssl-dev curl libgomp1

WORKDIR /app

COPY . .

COPY --from=web /app/tools/ui/dist tools/ui/dist

# Persistent build dir via cache mount (same trick as cuda.Dockerfile); separate `id` so the CUDA
# and ROCm builds never share a CMake cache.
RUN --mount=type=cache,target=/app/build,id=llama-turbo-build-rocm,sharing=locked \
    HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
    cmake -B build \
    -DGGML_NATIVE=ON -DGGML_HIP=ON -DGGML_HIP_ROCWMMA_FATTN=ON \
    -DAMDGPU_TARGETS="${ROCM_DOCKER_ARCH}" \
    -DGGML_BACKEND_DL=OFF -DGGML_CPU_ALL_VARIANTS=OFF \
    -DGGML_CUDA_FA_ALL_QUANTS=OFF -DGGML_CUDA_FA_USEFUL_QUANTS=ON \
    -DLLAMA_USE_PREBUILT_UI=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_RPC=ON -DGGML_RPC=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_COMMIT=${GIT_COMMIT} -DLLAMA_BUILD_NUMBER=${GIT_COUNT} . && \
    cmake --build build --config Release -j$(nproc) && \
    mkdir -p /app/lib && \
    find build -name "*.so*" -exec cp -P {} /app/lib \;

# Same id as above -- nothing under build/ exists in the image layer, only in the cache mount.
RUN --mount=type=cache,target=/app/build,id=llama-turbo-build-rocm,sharing=locked \
    mkdir -p /app/full \
    && cp build/bin/* /app/full \
    && find /app/full -name "*.so*" -delete \
    && cp *.py /app/full \
    && cp -r conversion /app/full \
    && cp -r gguf-py /app/full \
    && cp -r requirements /app/full \
    && cp requirements.txt /app/full \
    && cp .devops/tools.sh /app/full/tools.sh

## Base image
# There is no slim ROCm "runtime" image like nvidia/cuda:*-runtime; the HIP runtime, rocBLAS and
# the kernel libs all live in the dev image, so we reuse it here.
FROM ${BASE_ROCM_DEV_CONTAINER} AS base

ARG BUILD_DATE=N/A
ARG APP_VERSION=N/A
ARG APP_REVISION=N/A
ARG IMAGE_URL=https://github.com/ggml-org/llama.cpp
ARG IMAGE_SOURCE=https://github.com/ggml-org/llama.cpp
LABEL org.opencontainers.image.created=$BUILD_DATE \
    org.opencontainers.image.version=$APP_VERSION \
    org.opencontainers.image.revision=$APP_REVISION \
    org.opencontainers.image.title="llama.cpp" \
    org.opencontainers.image.description="LLM inference in C/C++" \
    org.opencontainers.image.url=$IMAGE_URL \
    org.opencontainers.image.source=$IMAGE_SOURCE

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && apt autoremove -y \
    && rm -rf /tmp/* /var/tmp/*

### Full
FROM base AS full

WORKDIR /app

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update \
    && apt-get install -y --no-install-recommends \
    git \
    python3 \
    python3-pip \
    python3-wheel \
    ffmpeg \
    && apt autoremove -y \
    && rm -rf /tmp/* /var/tmp/*

# copy pip requirements separately first so `pip install` stays cached when other files change
COPY requirements.txt requirements.txt
COPY requirements/ requirements/
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --break-system-packages --upgrade setuptools \
    && pip install --break-system-packages -r requirements.txt

# COPY --from=build happens last so a source change doesn't bust the apt/pip cache above.
COPY --from=build /app/lib/ /app
COPY --from=build /app/full /app

ENTRYPOINT ["/app/tools.sh"]

### Light, CLI only
FROM base AS light

COPY --from=build /app/lib/ /app
COPY --from=build /app/full/llama /app/full/llama-cli /app/full/llama-completion /app

WORKDIR /app

ENTRYPOINT [ "/app/llama-cli" ]

### Server, Server only
FROM base AS server

ENV LLAMA_ARG_HOST=0.0.0.0

COPY --from=build /app/lib/ /app
COPY --from=build /app/full/llama /app/full/llama-server /app

WORKDIR /app

HEALTHCHECK CMD [ "curl", "-f", "http://localhost:8080/health" ]

ENTRYPOINT [ "/app/llama-server" ]
