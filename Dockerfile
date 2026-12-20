# Turnkey NVIDIA CUDA container for llama-cpp-e8g2 (GGML_TYPE_E8G2 = 44)
# Supports RTX 5090 (sm_120), RTX 4090 (sm_89), RTX 3090/A100 (sm_86/sm_80), H100 (sm_90).
#
# Build:
#   docker build -t llama-cpp-e8g2 .
# Run local-only OpenAI-compatible server (bound strictly to 127.0.0.1 on host):
#   docker run --gpus all -p 127.0.0.1:8080:8080 -v /path/to/ggufs:/models llama-cpp-e8g2 \
#     -m /models/Kimi-K3.1-Pro-E8G2-00001-of-00016.gguf \
#     -ngl 99 -ot '\.ffn_.*_exps\.=CPU' -c 4096 -np 1 -t 16 --host 0.0.0.0 --port 8080

FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS builder

ARG CUDA_ARCHS="80;86;89;90;120"
ARG LLAMA_CPP_REF="98c03e148c97f481373e906b16e7d29e02933613"

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git python3 libcurl4-openssl-dev ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY runtime/ /src/runtime/

RUN mkdir -p /src/llama.cpp \
    && git -C /src/llama.cpp init -q \
    && git -C /src/llama.cpp remote add origin https://github.com/ggml-org/llama.cpp.git \
    && git -C /src/llama.cpp fetch --depth 1 origin "${LLAMA_CPP_REF}" \
    && git -C /src/llama.cpp checkout -q FETCH_HEAD \
    && cp /src/runtime/ggml-e8g2-cb.h /src/llama.cpp/ggml/src/ggml-e8g2-cb.h \
    && cp /src/runtime/e8g2_cb.h /src/llama.cpp/ggml/src/ggml-metal/kernels/e8g2_cb.h \
    && cp /src/runtime/e8g2_cb.h /src/llama.cpp/ggml/src/ggml-cuda/e8g2_cb.h \
    && python3 /src/runtime/apply_e8g2_core_cpu.py /src/llama.cpp \
    && python3 /src/runtime/apply_e8g2_gpu.py /src/llama.cpp \
    && python3 /src/runtime/apply_e8g2_gguf_py.py /src/llama.cpp \
    && python3 /src/runtime/apply_geotier_nucleus.py /src/llama.cpp \
    && python3 /src/runtime/apply_geotier_batch_consensus.py /src/llama.cpp \
    && python3 /src/runtime/apply_geotier_prefetch_telemetry.py /src/llama.cpp \
    && python3 /src/runtime/apply_geotier_vram_cache.py /src/llama.cpp \
    && python3 /src/runtime/apply_geotier_2tier_cache.py /src/llama.cpp \
    && python3 /src/runtime/apply_geotier_prefetch.py /src/llama.cpp

RUN cmake -S /src/llama.cpp -B /src/llama.cpp/build \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DLLAMA_BUILD_TESTS=ON \
    && cmake --build /src/llama.cpp/build --target llama-server llama-completion llama-bench llama-quantize test-quantize-fns -j "$(nproc)" \
    && /src/llama.cpp/build/bin/test-quantize-fns

FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libcurl4 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/llama.cpp/build/bin/ /usr/local/bin/
ENV LD_LIBRARY_PATH="/usr/local/bin:${LD_LIBRARY_PATH}"

EXPOSE 8080
ENTRYPOINT ["llama-server"]
