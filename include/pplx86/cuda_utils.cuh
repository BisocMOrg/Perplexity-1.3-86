#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#define PPLX86_CUDA_CHECK(call)                                                                          \
    do {                                                                                                 \
        cudaError_t err__ = (call);                                                                      \
        if (err__ != cudaSuccess) {                                                                      \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +                    \
                                     std::to_string(__LINE__) + ": " + cudaGetErrorString(err__));       \
        }                                                                                                \
    } while (0)

#define PPLX86_CUBLAS_CHECK(call)                                                                        \
    do {                                                                                                 \
        cublasStatus_t st__ = (call);                                                                    \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                                             \
            throw std::runtime_error(std::string("cuBLAS error at ") + __FILE__ + ":" +                  \
                                     std::to_string(__LINE__) + ": status=" + std::to_string((int)st__));\
        }                                                                                                \
    } while (0)

namespace pplx86 {

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t count) { reserve(count); }
    ~DeviceBuffer() { free(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& o) noexcept : ptr_(o.ptr_), cap_(o.cap_) {
        o.ptr_ = nullptr;
        o.cap_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) {
            free();
            ptr_ = o.ptr_;
            cap_ = o.cap_;
            o.ptr_ = nullptr;
            o.cap_ = 0;
        }
        return *this;
    }

    void reserve(size_t count) {
        if (count <= cap_) return;
        free();
        if (count > 0) {
            PPLX86_CUDA_CHECK(cudaMalloc(&ptr_, count * sizeof(T)));
            cap_ = count;
        }
    }

    void alloc_exact(size_t count) {
        free();
        if (count > 0) {
            PPLX86_CUDA_CHECK(cudaMalloc(&ptr_, count * sizeof(T)));
            cap_ = count;
        }
    }

    void upload(const T* host_src, size_t count, cudaStream_t stream = nullptr) {
        reserve(count);
        if (count == 0) return;
        if (stream) {
            PPLX86_CUDA_CHECK(cudaMemcpyAsync(ptr_, host_src, count * sizeof(T), cudaMemcpyHostToDevice, stream));
        } else {
            PPLX86_CUDA_CHECK(cudaMemcpy(ptr_, host_src, count * sizeof(T), cudaMemcpyHostToDevice));
        }
    }

    void download(T* host_dst, size_t count, cudaStream_t stream = nullptr) const {
        if (count == 0) return;
        if (stream) {
            PPLX86_CUDA_CHECK(cudaMemcpyAsync(host_dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
        } else {
            PPLX86_CUDA_CHECK(cudaMemcpy(host_dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
        }
    }

    void zero(size_t count, cudaStream_t stream = nullptr) {
        if (count == 0) return;
        if (stream) {
            PPLX86_CUDA_CHECK(cudaMemsetAsync(ptr_, 0, count * sizeof(T), stream));
        } else {
            PPLX86_CUDA_CHECK(cudaMemset(ptr_, 0, count * sizeof(T)));
        }
    }

    void free() {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            cap_ = 0;
        }
    }

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    size_t capacity() const { return cap_; }
    size_t capacity_bytes() const { return cap_ * sizeof(T); }

private:
    T* ptr_ = nullptr;
    size_t cap_ = 0;
};

template <typename T>
class PinnedBuffer {
public:
    PinnedBuffer() = default;
    explicit PinnedBuffer(size_t count) { reserve(count); }
    ~PinnedBuffer() { free(); }

    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    PinnedBuffer(PinnedBuffer&& o) noexcept : ptr_(o.ptr_), cap_(o.cap_) {
        o.ptr_ = nullptr;
        o.cap_ = 0;
    }

    PinnedBuffer& operator=(PinnedBuffer&& o) noexcept {
        if (this != &o) {
            free();
            ptr_ = o.ptr_;
            cap_ = o.cap_;
            o.ptr_ = nullptr;
            o.cap_ = 0;
        }
        return *this;
    }

    void reserve(size_t count) {
        if (count <= cap_) return;
        free();
        if (count > 0) {
            PPLX86_CUDA_CHECK(cudaHostAlloc(&ptr_, count * sizeof(T), cudaHostAllocDefault));
            cap_ = count;
        }
    }

    void free() {
        if (ptr_) {
            cudaFreeHost(ptr_);
            ptr_ = nullptr;
            cap_ = 0;
        }
    }

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    size_t capacity() const { return cap_; }

private:
    T* ptr_ = nullptr;
    size_t cap_ = 0;
};

class BlasContext {
public:
    BlasContext() = default;
    ~BlasContext() { destroy(); }
    BlasContext(const BlasContext&) = delete;
    BlasContext& operator=(const BlasContext&) = delete;

    void init(cudaStream_t stream = nullptr) {
        stream_ = stream;
        PPLX86_CUBLAS_CHECK(cublasCreate(&handle_));
        if (stream_) PPLX86_CUBLAS_CHECK(cublasSetStream(handle_, stream_));
        PPLX86_CUBLAS_CHECK(cublasSetMathMode(handle_, CUBLAS_DEFAULT_MATH));
        ws_bytes_ = 32ULL << 20;
        PPLX86_CUDA_CHECK(cudaMalloc(&ws_, ws_bytes_));
        PPLX86_CUBLAS_CHECK(cublasSetWorkspace(handle_, ws_, ws_bytes_));
    }

    void destroy() {
        if (handle_) {
            cublasDestroy(handle_);
            handle_ = nullptr;
        }
        if (ws_) {
            cudaFree(ws_);
            ws_ = nullptr;
            ws_bytes_ = 0;
        }
    }

    cublasHandle_t handle() const { return handle_; }

    // Row-major C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C[M, N]
    void gemm_bf16_nt(int M, int N, int K,
                      const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
                      float alpha = 1.0f, float beta = 0.0f) const {
        if (M == 0 || N == 0 || K == 0) return;
        PPLX86_CUBLAS_CHECK(cublasGemmEx(
            handle_, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            B, CUDA_R_16BF, K,
            A, CUDA_R_16BF, K,
            &beta,
            C, CUDA_R_16BF, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    void gemm_bf16_to_f32_nt(int M, int N, int K,
                             const __nv_bfloat16* A, const __nv_bfloat16* B, float* C,
                             float alpha = 1.0f, float beta = 0.0f) const {
        if (M == 0 || N == 0 || K == 0) return;
        PPLX86_CUBLAS_CHECK(cublasGemmEx(
            handle_, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            B, CUDA_R_16BF, K,
            A, CUDA_R_16BF, K,
            &beta,
            C, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Row-major C[Mp, N] (INT32) = A[Mp, K] (INT8) @ B[N, K]^T (INT8).
    // Requires Mp, N, and K to be multiples of 4.
    void gemm_i8_i32_nt(int Mp, int N, int K,
                        const int8_t* A, const int8_t* B, int32_t* C) const {
        if (Mp == 0 || N == 0 || K == 0) return;
        int32_t alpha = 1, beta = 0;
        PPLX86_CUBLAS_CHECK(cublasGemmEx(
            handle_, CUBLAS_OP_T, CUBLAS_OP_N,
            N, Mp, K,
            &alpha,
            B, CUDA_R_8I, K,
            A, CUDA_R_8I, K,
            &beta,
            C, CUDA_R_32I, N,
            CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

private:
    cublasHandle_t handle_ = nullptr;
    cudaStream_t stream_ = nullptr;
    void* ws_ = nullptr;
    size_t ws_bytes_ = 0;
};

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

}  // namespace pplx86
