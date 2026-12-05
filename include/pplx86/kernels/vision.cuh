#pragma once

#include "pplx86/cuda_utils.cuh"
#include <cmath>
#include <cstdint>

namespace pplx86::kernels {

__global__ void layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int T, int D, float eps) {
    int row = blockIdx.x;
    if (row >= T) return;
    const __nv_bfloat16* xr = x + (size_t)row * D;
    __nv_bfloat16* orow = out + (size_t)row * D;

    float sum = 0.0f, sum_sq = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        sum += v;
        sum_sq += v * v;
    }
    sum = warp_reduce_sum(sum);
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float sm_s[32], sm_q[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) {
        sm_s[warp] = sum;
        sm_q[warp] = sum_sq;
    }
    __syncthreads();
    int nwarps = blockDim.x >> 5;
    float ts = (threadIdx.x < nwarps) ? sm_s[threadIdx.x] : 0.0f;
    float tq = (threadIdx.x < nwarps) ? sm_q[threadIdx.x] : 0.0f;
    if (warp == 0) {
        ts = warp_reduce_sum(ts);
        tq = warp_reduce_sum(tq);
    }
    if (threadIdx.x == 0) {
        float mean = ts / (float)D;
        float var = fmaxf(0.0f, tq / (float)D - mean * mean);
        sm_s[0] = mean;
        sm_q[0] = rsqrtf(var + eps);
    }
    __syncthreads();
    float mean = sm_s[0], inv_std = sm_q[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float y = (__bfloat162float(xr[i]) - mean) * inv_std * __bfloat162float(w[i]) + __bfloat162float(b[i]);
        orow[i] = __float2bfloat16(y);
    }
}

__global__ void gelu_tanh_bf16_kernel(__nv_bfloat16* __restrict__ x, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        float v = __bfloat162float(x[i]);
        float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        x[i] = __float2bfloat16(0.5f * v * (1.0f + tanhf(inner)));
    }
}

__global__ void gelu_exact_bf16_kernel(__nv_bfloat16* __restrict__ x, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        float v = __bfloat162float(x[i]);
        x[i] = __float2bfloat16(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
    }
}

__global__ void vision_add_pos_embed_kernel(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ pos_table,
    const int32_t* __restrict__ indices,
    const float* __restrict__ weights,
    int N, int D) {
    int row = blockIdx.x;
    if (row >= N) return;
    int i0 = indices[row * 4 + 0], i1 = indices[row * 4 + 1],
        i2 = indices[row * 4 + 2], i3 = indices[row * 4 + 3];
    float w0 = weights[row * 4 + 0], w1 = weights[row * 4 + 1],
          w2 = weights[row * 4 + 2], w3 = weights[row * 4 + 3];
    __nv_bfloat16* hr = h + (size_t)row * D;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float p = __bfloat162float(pos_table[(size_t)i0 * D + c]) * w0
                + __bfloat162float(pos_table[(size_t)i1 * D + c]) * w1
                + __bfloat162float(pos_table[(size_t)i2 * D + c]) * w2
                + __bfloat162float(pos_table[(size_t)i3 * D + c]) * w3;
        hr[c] = __float2bfloat16(__bfloat162float(hr[c]) + __bfloat162float(__float2bfloat16(p)));
    }
}

// Split ViT QKV [N, 3, H=16, 64] and apply 2D axial RoPE (16 H-freqs, 16 W-freqs).
__global__ void vision_split_qkv_rope_d64_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ K,
    __nv_bfloat16* __restrict__ V,
    const float* __restrict__ inv_freq,
    const int32_t* __restrict__ pos_hw,
    int N, int H) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int t = warp_global / H;
    int h = warp_global % H;
    if (t >= N) return;

    const __nv_bfloat16* q_src = qkv + (((size_t)t * 3 + 0) * H + h) * 64;
    const __nv_bfloat16* k_src = qkv + (((size_t)t * 3 + 1) * H + h) * 64;
    const __nv_bfloat16* v_src = qkv + (((size_t)t * 3 + 2) * H + h) * 64;

    __nv_bfloat16* q_dst = Q + ((size_t)t * H + h) * 64;
    __nv_bfloat16* k_dst = K + ((size_t)t * H + h) * 64;
    __nv_bfloat16* v_dst = V + ((size_t)t * H + h) * 64;

    v_dst[lane] = v_src[lane];
    v_dst[lane + 32] = v_src[lane + 32];

    int pos = (lane < 16) ? pos_hw[t * 2 + 0] : pos_hw[t * 2 + 1];
    float angle = (float)pos * inv_freq[lane & 15];
    float s, c;
    __sincosf(angle, &s, &c);

    float q0 = __bfloat162float(q_src[lane]);
    float q1 = __bfloat162float(q_src[lane + 32]);
    q_dst[lane] = __float2bfloat16(q0 * c - q1 * s);
    q_dst[lane + 32] = __float2bfloat16(q1 * c + q0 * s);

    float k0 = __bfloat162float(k_src[lane]);
    float k1 = __bfloat162float(k_src[lane + 32]);
    k_dst[lane] = __float2bfloat16(k0 * c - k1 * s);
    k_dst[lane + 32] = __float2bfloat16(k1 * c + k0 * s);
}

}  // namespace pplx86::kernels
