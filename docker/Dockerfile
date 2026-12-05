ARG CUDA_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu24.04

FROM ${CUDA_IMAGE} AS builder

ARG SM=86
ARG CXX_ARCH=x86-64-v3

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ \
    libpcre2-dev \
    libutf8proc-dev \
    nlohmann-json3-dev \
    libjpeg-turbo8-dev \
    libpng-dev \
    libwebp-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY include/ /src/include/
COPY src/ /src/src/

RUN nvcc -O3 -std=c++20 \
    -gencode arch=compute_${SM},code=sm_${SM} \
    -I/src/include \
    -Xcompiler "-O3 -march=${CXX_ARCH} -pthread" \
    /src/src/main.cu \
    -lcublas -lcudart -lpcre2-8 -lutf8proc -ljpeg -lpng -lwebp -lpthread \
    -o /usr/local/bin/pplx-decider-server

FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpcre2-8-0 \
    libutf8proc3 \
    libjpeg-turbo8 \
    libpng16-16t64 \
    libwebp7 \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 inference

COPY --from=builder /usr/local/cuda/lib64/libcudart.so.* /usr/local/cuda/lib64/
COPY --from=builder /usr/local/cuda/lib64/libcublas.so.* /usr/local/cuda/lib64/
COPY --from=builder /usr/local/cuda/lib64/libcublasLt.so.* /usr/local/cuda/lib64/
COPY --from=builder /usr/local/bin/pplx-decider-server /usr/local/bin/pplx-decider-server

RUN echo "/usr/local/cuda/lib64" > /etc/ld.so.conf.d/cuda.conf && ldconfig

ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64 \
    HOST=0.0.0.0 \
    PORT=8741 \
    MODEL_PATH=/models/pplx-decider-flash-v1.3 \
    DECIDER_MODE=separate \
    MAX_LENGTH=32768 \
    MAX_IMAGES=8

EXPOSE 8741
USER inference

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -sf http://127.0.0.1:8741/health || exit 1

ENTRYPOINT ["/usr/local/bin/pplx-decider-server"]
