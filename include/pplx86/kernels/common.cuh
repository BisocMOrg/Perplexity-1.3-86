#pragma once

#include "pplx86/cuda_utils.cuh"
#include <cmath>
#include <cstdint>

namespace pplx86::kernels {

// Zero-centered RMSNorm: out = bf16(x * inv_rms * (1 + w)) when ZERO_CENTERED=true.
template <bool ZERO_CENTERED>
__global__ void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int T, int D, float eps) {
    int row = blockIdx.x;
    if (row >= T) return;

    const __nv_bfloat16* x_row = x + (size_t)row * D;
    __nv_bfloat16* out_row = out + (size_t)row * D;

    float sum_sq = 0.0f;
    int D8 = D >> 3;
    const int4* x4 = reinterpret_cast<const int4*>(x_row);
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        int4 v = x4[i];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(b2[k]);
            sum_sq += f.x * f.x + f.y * f.y;
        }
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();

    int nwarps = blockDim.x >> 5;
    float total = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) total = warp_reduce_sum(total);
    if (threadIdx.x == 0) smem[0] = rsqrtf(total / (float)D + eps);
    __syncthreads();

    float inv_rms = smem[0];
    const int4* w4 = reinterpret_cast<const int4*>(w);
    int4* o4 = reinterpret_cast<int4*>(out_row);
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        int4 xv = x4[i];
        int4 wv = w4[i];
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        int4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 xf = __bfloat1622float2(xb[k]);
            float2 wf = __bfloat1622float2(wb[k]);
            if constexpr (ZERO_CENTERED) {
                ob[k] = __floats2bfloat162_rn((xf.x * inv_rms) * (1.0f + wf.x),
                                              (xf.y * inv_rms) * (1.0f + wf.y));
            } else {
                __nv_bfloat162 xn = __floats2bfloat162_rn(xf.x * inv_rms, xf.y * inv_rms);
                ob[k] = __hmul2(xn, wb[k]);
            }
        }
        o4[i] = ov;
    }
}

template <bool ZERO_CENTERED>
__global__ void residual_add_rmsnorm_bf16_kernel(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int T, int D, float eps) {
    int row = blockIdx.x;
    if (row >= T) return;

    __nv_bfloat16* h_row = h + (size_t)row * D;
    const __nv_bfloat16* d_row = delta + (size_t)row * D;
    __nv_bfloat16* out_row = out + (size_t)row * D;

    int D8 = D >> 3;
    int4* h4 = reinterpret_cast<int4*>(h_row);
    const int4* d4 = reinterpret_cast<const int4*>(d_row);

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        int4 hv = h4[i];
        int4 dv = d4[i];
        __nv_bfloat162* hb = reinterpret_cast<__nv_bfloat162*>(&hv);
        const __nv_bfloat162* db = reinterpret_cast<const __nv_bfloat162*>(&dv);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 hf = __bfloat1622float2(hb[k]);
            float2 df = __bfloat1622float2(db[k]);
            hb[k] = __floats2bfloat162_rn(hf.x + df.x, hf.y + df.y);
            float2 bf = __bfloat1622float2(hb[k]);
            sum_sq += bf.x * bf.x + bf.y * bf.y;
        }
        h4[i] = hv;
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();

    int nwarps = blockDim.x >> 5;
    float total = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) total = warp_reduce_sum(total);
    if (threadIdx.x == 0) smem[0] = rsqrtf(total / (float)D + eps);
    __syncthreads();

    float inv_rms = smem[0];
    const int4* w4 = reinterpret_cast<const int4*>(w);
    int4* o4 = reinterpret_cast<int4*>(out_row);
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        int4 hv = h4[i];
        int4 wv = w4[i];
        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        int4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 xf = __bfloat1622float2(hb[k]);
            float2 wf = __bfloat1622float2(wb[k]);
            if constexpr (ZERO_CENTERED) {
                ob[k] = __floats2bfloat162_rn((xf.x * inv_rms) * (1.0f + wf.x),
                                              (xf.y * inv_rms) * (1.0f + wf.y));
            } else {
                __nv_bfloat162 xn = __floats2bfloat162_rn(xf.x * inv_rms, xf.y * inv_rms);
                ob[k] = __hmul2(xn, wb[k]);
            }
        }
        o4[i] = ov;
    }
}

__global__ void residual_add_bf16_kernel(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ delta,
    size_t n_elems) {
    size_t n8 = n_elems >> 3;
    int4* h4 = reinterpret_cast<int4*>(h);
    const int4* d4 = reinterpret_cast<const int4*>(delta);
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n8; i += stride) {
        int4 hv = h4[i];
        int4 dv = d4[i];
        __nv_bfloat162* hb = reinterpret_cast<__nv_bfloat162*>(&hv);
        const __nv_bfloat162* db = reinterpret_cast<const __nv_bfloat162*>(&dv);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 hf = __bfloat1622float2(hb[k]);
            float2 df = __bfloat1622float2(db[k]);
            hb[k] = __floats2bfloat162_rn(hf.x + df.x, hf.y + df.y);
        }
        h4[i] = hv;
    }
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__global__ void swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    size_t n_elems) {
    size_t n8 = n_elems >> 3;
    const int4* g4 = reinterpret_cast<const int4*>(gate);
    const int4* u4 = reinterpret_cast<const int4*>(up);
    int4* o4 = reinterpret_cast<int4*>(out);
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n8; i += stride) {
        int4 gv = g4[i];
        int4 uv = u4[i];
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&uv);
        int4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 gf = __bfloat1622float2(gb[k]);
            float2 uf = __bfloat1622float2(ub[k]);
            ob[k] = __floats2bfloat162_rn(silu_f32(gf.x) * uf.x, silu_f32(gf.y) * uf.y);
        }
        o4[i] = ov;
    }
}

__global__ void gather_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ in,
    const int32_t* __restrict__ indices,
    __nv_bfloat16* __restrict__ out,
    int N, int D) {
    int i = blockIdx.x;
    if (i >= N) return;
    int row = indices[i];
    int D8 = D >> 3;
    const int4* src = reinterpret_cast<const int4*>(in + (size_t)row * D);
    int4* dst = reinterpret_cast<int4*>(out + (size_t)i * D);
    for (int j = threadIdx.x; j < D8; j += blockDim.x) {
        dst[j] = src[j];
    }
}

__global__ void scatter_rows_bf16_kernel(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ feat,
    const int32_t* __restrict__ dst_rows,
    int N, int D) {
    int i = blockIdx.x;
    if (i >= N) return;
    int dst_r = dst_rows[i];
    int D8 = D >> 3;
    const int4* src = reinterpret_cast<const int4*>(feat + (size_t)i * D);
    int4* dst = reinterpret_cast<int4*>(h + (size_t)dst_r * D);
    for (int j = threadIdx.x; j < D8; j += blockDim.x) {
        dst[j] = src[j];
    }
}

__global__ void add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int M, int N) {
    int N8 = N >> 3;
    size_t total8 = (size_t)M * N8;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    int4* x4 = reinterpret_cast<int4*>(x);
    const int4* b4 = reinterpret_cast<const int4*>(bias);
    for (size_t i = idx; i < total8; i += stride) {
        int c = (int)(i % N8);
        int4 xv = x4[i];
        int4 bv = b4[c];
        __nv_bfloat162* xb = reinterpret_cast<__nv_bfloat162*>(&xv);
        const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&bv);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 xf = __bfloat1622float2(xb[k]);
            float2 bf = __bfloat1622float2(bb[k]);
            xb[k] = __floats2bfloat162_rn(xf.x + bf.x, xf.y + bf.y);
        }
        x4[i] = xv;
    }
}

}  // namespace pplx86::kernels
