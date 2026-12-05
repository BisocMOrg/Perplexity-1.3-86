#pragma once

#include "pplx86/cuda_utils.cuh"
#include <cmath>
#include <cstdint>

namespace pplx86::kernels {

// Deterministic per-column Rademacher sign for randomized orthogonal rotation.
__host__ __device__ __forceinline__ float rademacher_sign(uint32_t k) {
    uint32_t x = k + 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x85ebca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2ae35u;
    x = x ^ (x >> 16);
    return (x & 1u) ? -1.0f : 1.0f;
}

// Normalized 256-point Walsh-Hadamard transform distributed across one warp (32 lanes x 8 elems).
__device__ __forceinline__ void warp_fwht_256(float v[8], int lane) {
    float t0, t1;
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        t0 = v[i]; t1 = v[i + 1];
        v[i] = t0 + t1; v[i + 1] = t0 - t1;
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        t0 = v[i]; t1 = v[i + 2];
        v[i] = t0 + t1; v[i + 2] = t0 - t1;
        t0 = v[i + 1]; t1 = v[i + 3];
        v[i + 1] = t0 + t1; v[i + 3] = t0 - t1;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        t0 = v[i]; t1 = v[i + 4];
        v[i] = t0 + t1; v[i + 4] = t0 - t1;
    }
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        bool hi = (lane & mask) != 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float other = __shfl_xor_sync(0xffffffff, v[j], mask);
            v[j] = hi ? (other - v[j]) : (v[j] + other);
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= 0.0625f;
}

// Single-pass randomized 256-pt Walsh-Hadamard rotation and per-row symmetric INT8 quantization.
// Grid: Mp = (M + 3) & ~3 blocks (rows >= M are zero-padded for IMMA alignment), Block: 256 threads.
// Requires K % 256 == 0 and K <= 10240.
__global__ void quantize_hadamard_256_i8_kernel(
    const __nv_bfloat16* __restrict__ X,
    int8_t* __restrict__ X_q,
    float* __restrict__ X_scale,
    int M, int K) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_tiles = K >> 8;

    if (row >= M) {
        const int K8 = K >> 3;
        int2* qdst = reinterpret_cast<int2*>(X_q + (size_t)row * K);
        int2 zero2 = {0, 0};
        for (int i = tid; i < K8; i += blockDim.x) qdst[i] = zero2;
        if (tid == 0) X_scale[row] = 0.0f;
        return;
    }

    const __nv_bfloat16* xrow = X + (size_t)row * K;
    int8_t* qrow = X_q + (size_t)row * K;

    float rbuf[5][8];
    float amax = 0.0f;

    int s = 0;
    for (int tile = warp; tile < num_tiles; tile += 8, ++s) {
        int k_base = (tile << 8) + (lane << 3);
        int4 xv = *reinterpret_cast<const int4*>(xrow + k_base);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float v[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(xb[k]);
            v[2 * k]     = f.x * rademacher_sign((uint32_t)(k_base + 2 * k));
            v[2 * k + 1] = f.y * rademacher_sign((uint32_t)(k_base + 2 * k + 1));
        }
        warp_fwht_256(v, lane);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            rbuf[s][j] = v[j];
            amax = fmaxf(amax, fabsf(v[j]));
        }
    }

    amax = warp_reduce_max(amax);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) {
            float sc = (v > 1e-12f) ? (v * (1.0f / 127.0f)) : 1.0f;
            sm[0] = sc;
            sm[1] = 1.0f / sc;
            X_scale[row] = sc;
        }
    }
    __syncthreads();
    const float inv_s = sm[1];

    s = 0;
    for (int tile = warp; tile < num_tiles; tile += 8, ++s) {
        int k_base = (tile << 8) + (lane << 3);
        int2 qout;
        int8_t* qb = reinterpret_cast<int8_t*>(&qout);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            qb[j] = (int8_t)max(-127, min(127, __float2int_rn(rbuf[s][j] * inv_s)));
        }
        *reinterpret_cast<int2*>(qrow + k_base) = qout;
    }
}

__global__ void hadamard_rotate_256_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ X_rot,
    int M, int K) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_tiles = K >> 8;

    const __nv_bfloat16* xrow = X + (size_t)row * K;
    __nv_bfloat16* dst = X_rot + (size_t)row * K;

    for (int tile = warp; tile < num_tiles; tile += 8) {
        int k_base = (tile << 8) + (lane << 3);
        int4 xv = *reinterpret_cast<const int4*>(xrow + k_base);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float v[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(xb[k]);
            v[2 * k]     = f.x * rademacher_sign((uint32_t)(k_base + 2 * k));
            v[2 * k + 1] = f.y * rademacher_sign((uint32_t)(k_base + 2 * k + 1));
        }
        warp_fwht_256(v, lane);
        int4 out;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            ob[k] = __floats2bfloat162_rn(v[2 * k], v[2 * k + 1]);
        }
        *reinterpret_cast<int4*>(dst + k_base) = out;
    }
}

__global__ void quantize_per_token_i8_kernel(
    const __nv_bfloat16* __restrict__ X,
    int8_t* __restrict__ X_q,
    float* __restrict__ X_scale,
    int M, int K) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int K8 = K >> 3;
    int2* qdst = reinterpret_cast<int2*>(X_q + (size_t)row * K);

    if (row >= M) {
        int2 zero2 = {0, 0};
        for (int i = tid; i < K8; i += blockDim.x) qdst[i] = zero2;
        if (tid == 0) X_scale[row] = 0.0f;
        return;
    }

    const int4* xsrc = reinterpret_cast<const int4*>(X + (size_t)row * K);
    float amax = 0.0f;
    for (int i = tid; i < K8; i += blockDim.x) {
        int4 xv = xsrc[i];
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(xb[k]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }

    amax = warp_reduce_max(amax);
    __shared__ float sm[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) {
            float sc = (v > 1e-12f) ? (v * (1.0f / 127.0f)) : 1.0f;
            sm[0] = sc;
            sm[1] = 1.0f / sc;
            X_scale[row] = sc;
        }
    }
    __syncthreads();
    const float inv_s = sm[1];

    for (int i = tid; i < K8; i += blockDim.x) {
        int4 xv = xsrc[i];
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        int2 qout;
        int8_t* qb = reinterpret_cast<int8_t*>(&qout);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(xb[k]);
            qb[2 * k]     = (int8_t)max(-127, min(127, __float2int_rn(f.x * inv_s)));
            qb[2 * k + 1] = (int8_t)max(-127, min(127, __float2int_rn(f.y * inv_s)));
        }
        qdst[i] = qout;
    }
}

__global__ void dequant_i32_to_bf16_kernel(
    const int32_t* __restrict__ C_i32,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ Y,
    int M, int N) {
    const int N4 = N >> 2;
    const size_t total4 = (size_t)M * N4;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;

    const int4* c4 = reinterpret_cast<const int4*>(C_i32);
    const float4* ws4 = reinterpret_cast<const float4*>(w_scale);
    const uint2* b4 = bias ? reinterpret_cast<const uint2*>(bias) : nullptr;
    uint2* y4 = reinterpret_cast<uint2*>(Y);

    for (size_t i = idx; i < total4; i += stride) {
        int row = (int)(i / N4);
        int col4 = (int)(i % N4);
        float xs = x_scale[row];
        int4 cv = c4[i];
        float4 ws = ws4[col4];

        float y0 = (float)cv.x * xs * ws.x;
        float y1 = (float)cv.y * xs * ws.y;
        float y2 = (float)cv.z * xs * ws.z;
        float y3 = (float)cv.w * xs * ws.w;

        if (b4) {
            uint2 bv = b4[col4];
            const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&bv);
            float2 b01 = __bfloat1622float2(bb[0]);
            float2 b23 = __bfloat1622float2(bb[1]);
            y0 += b01.x; y1 += b01.y;
            y2 += b23.x; y3 += b23.y;
        }

        uint2 out;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out);
        ob[0] = __floats2bfloat162_rn(y0, y1);
        ob[1] = __floats2bfloat162_rn(y2, y3);
        y4[i] = out;
    }
}

__global__ void w8a16_dequant_to_bf16_kernel(
    const int8_t* __restrict__ W_q,
    const float* __restrict__ scale,
    __nv_bfloat16* __restrict__ W_bf16,
    int N, int K) {
    int K16 = K >> 4;
    size_t total16 = (size_t)N * K16;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;

    const int4* src16 = reinterpret_cast<const int4*>(W_q);
    int4* dst8 = reinterpret_cast<int4*>(W_bf16);

    for (size_t i = idx; i < total16; i += stride) {
        int row = (int)(i / K16);
        float sc = scale[row];
        int4 qv = src16[i];
        const int8_t* q = reinterpret_cast<const int8_t*>(&qv);

        int4 out0, out1;
        __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&out0);
        __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&out1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            b0[j] = __floats2bfloat162_rn((float)q[2 * j] * sc, (float)q[2 * j + 1] * sc);
            b1[j] = __floats2bfloat162_rn((float)q[8 + 2 * j] * sc, (float)q[8 + 2 * j + 1] * sc);
        }
        dst8[2 * i] = out0;
        dst8[2 * i + 1] = out1;
    }
}

// Warp-specialized W8A16 GEMV/small-M kernel (M <= 16).
__global__ void w8a16_gemm_small_m_kernel(
    const __nv_bfloat16* __restrict__ A,
    const int8_t* __restrict__ W_q,
    const float* __restrict__ scale,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp;
    int m_base = blockIdx.y * 8;
    if (n >= N || m_base >= M) return;
    int m_cnt = min(8, M - m_base);

    const int4* w_row = reinterpret_cast<const int4*>(W_q + (size_t)n * K);
    int K16 = K >> 4;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int k16 = lane; k16 < K16; k16 += 32) {
        int4 qv = w_row[k16];
        const int8_t* q = reinterpret_cast<const int8_t*>(&qv);
        float wf[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) wf[j] = (float)q[j];

        for (int mi = 0; mi < m_cnt; ++mi) {
            const int4* a_ptr = reinterpret_cast<const int4*>(A + (size_t)(m_base + mi) * K + (size_t)k16 * 16);
            int4 av0 = a_ptr[0];
            int4 av1 = a_ptr[1];
            const __nv_bfloat162* ab0 = reinterpret_cast<const __nv_bfloat162*>(&av0);
            const __nv_bfloat162* ab1 = reinterpret_cast<const __nv_bfloat162*>(&av1);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(ab0[j]);
                float2 f1 = __bfloat1622float2(ab1[j]);
                sum += f0.x * wf[2 * j] + f0.y * wf[2 * j + 1]
                     + f1.x * wf[8 + 2 * j] + f1.y * wf[8 + 2 * j + 1];
            }
            acc[mi] += sum;
        }
    }

    float sc = scale[n];
    float b_val = bias ? __bfloat162float(bias[n]) : 0.0f;
    for (int mi = 0; mi < m_cnt; ++mi) {
        float tot = warp_reduce_sum(acc[mi]);
        if (lane == 0) {
            C[(size_t)(m_base + mi) * N + n] = __float2bfloat16(tot * sc + b_val);
        }
    }
}

// Fused W8A16 BF16 Tensor Core GEMM fallback (BM=64, BN=64, BK=32).
__global__ void __launch_bounds__(128, 4) w8a16_mma_gemm_bf16_kernel(
    const __nv_bfloat16* __restrict__ A,
    const int8_t* __restrict__ W_q,
    const float* __restrict__ scale,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K) {
    constexpr int BM = 64, BN = 64, BK = 32;
    constexpr int SA_STRIDE = BK + 8;
    constexpr int SW_STRIDE = BK;

    __shared__ __nv_bfloat16 sA[BM * SA_STRIDE];
    __shared__ int8_t sW[BN * SW_STRIDE];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int wm = (warp >> 1) * 32;
    const int wn = (warp & 1) * 32;
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;

    float acc[2][4][4] = {};

    for (int kb = 0; kb < K; kb += BK) {
        {
            int r0 = tid >> 2;
            int c8 = (tid & 3) * 8;
            int4 v0 = {0, 0, 0, 0}, v1 = {0, 0, 0, 0};
            if (bm + r0 < M) v0 = *reinterpret_cast<const int4*>(A + (size_t)(bm + r0) * K + kb + c8);
            if (bm + r0 + 32 < M) v1 = *reinterpret_cast<const int4*>(A + (size_t)(bm + r0 + 32) * K + kb + c8);
            *reinterpret_cast<int4*>(sA + r0 * SA_STRIDE + c8) = v0;
            *reinterpret_cast<int4*>(sA + (r0 + 32) * SA_STRIDE + c8) = v1;
        }
        {
            int r = tid >> 1;
            int c16 = (tid & 1) * 16;
            int4 wv = {0, 0, 0, 0};
            if (bn + r < N) wv = *reinterpret_cast<const int4*>(W_q + (size_t)(bn + r) * K + kb + c16);
            *reinterpret_cast<int4*>(sW + r * SW_STRIDE + c16) = wv;
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int koff = ks * 16;
            uint32_t a_frag[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r0 = wm + mi * 16 + g;
                int r1 = r0 + 8;
                a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(sA + r0 * SA_STRIDE + koff + t * 2);
                a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(sA + r1 * SA_STRIDE + koff + t * 2);
                a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(sA + r0 * SA_STRIDE + koff + 8 + t * 2);
                a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(sA + r1 * SA_STRIDE + koff + 8 + t * 2);
            }
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                int nr = wn + nj * 8 + g;
                const int8_t* wp = sW + nr * SW_STRIDE + koff;
                uint32_t b0 = pack_bf16x2((float)wp[t * 2], (float)wp[t * 2 + 1]);
                uint32_t b1 = pack_bf16x2((float)wp[8 + t * 2], (float)wp[8 + t * 2 + 1]);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k16_bf16(acc[mi][nj][0], acc[mi][nj][1], acc[mi][nj][2], acc[mi][nj][3],
                                      a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
        int c0 = bn + wn + nj * 8 + t * 2;
        int c1 = c0 + 1;
        float sc0 = (c0 < N) ? scale[c0] : 0.0f;
        float sc1 = (c1 < N) ? scale[c1] : 0.0f;
        float bs0 = (bias && c0 < N) ? __bfloat162float(bias[c0]) : 0.0f;
        float bs1 = (bias && c1 < N) ? __bfloat162float(bias[c1]) : 0.0f;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int r0 = bm + wm + mi * 16 + g;
            int r1 = r0 + 8;
            if (r0 < M) {
                if (c1 < N) {
                    *reinterpret_cast<__nv_bfloat162*>(C + (size_t)r0 * N + c0) =
                        __floats2bfloat162_rn(acc[mi][nj][0] * sc0 + bs0, acc[mi][nj][1] * sc1 + bs1);
                } else if (c0 < N) {
                    C[(size_t)r0 * N + c0] = __float2bfloat16(acc[mi][nj][0] * sc0 + bs0);
                }
            }
            if (r1 < M) {
                if (c1 < N) {
                    *reinterpret_cast<__nv_bfloat162*>(C + (size_t)r1 * N + c0) =
                        __floats2bfloat162_rn(acc[mi][nj][2] * sc0 + bs0, acc[mi][nj][3] * sc1 + bs1);
                } else if (c0 < N) {
                    C[(size_t)r1 * N + c0] = __float2bfloat16(acc[mi][nj][2] * sc0 + bs0);
                }
            }
        }
    }
}

}  // namespace pplx86::kernels
