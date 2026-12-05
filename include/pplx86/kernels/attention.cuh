#pragma once

#include "pplx86/cuda_utils.cuh"
#include <cmath>
#include <cstdint>

namespace pplx86::kernels {

// Interleaved M-RoPE axis mapping for section [11, 11, 10] across 32 rotary frequencies.
__device__ __forceinline__ int mrope_axis_for_freq(int lane) {
    int rem = lane % 3;
    if (rem == 1) return 1;
    if (rem == 2 && lane < 30) return 2;
    return 0;
}

// Split Q/Gate, zero-centered QK-RMSNorm, and partial interleaved M-RoPE (head_dim=256, rotary_dim=64).
__global__ void qgate_k_mrope_d256_kernel(
    const __nv_bfloat16* __restrict__ q_and_gate,
    __nv_bfloat16* __restrict__ Q_out,
    __nv_bfloat16* __restrict__ Gate_out,
    __nv_bfloat16* __restrict__ K_inout,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    const int32_t* __restrict__ pos_thw,
    int T, int Hq, int Hk, float eps) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_heads = Hq + Hk;
    int t = warp_global / total_heads;
    int h = warp_global % total_heads;
    if (t >= T) return;

    bool is_q = (h < Hq);
    const __nv_bfloat16* src = is_q
        ? (q_and_gate + ((size_t)t * Hq + h) * 512)
        : (K_inout + ((size_t)t * Hk + (h - Hq)) * 256);
    __nv_bfloat16* dst = is_q
        ? (Q_out + ((size_t)t * Hq + h) * 256)
        : (K_inout + ((size_t)t * Hk + (h - Hq)) * 256);
    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;

    if (is_q && Gate_out != nullptr) {
        __nv_bfloat16* gdst = Gate_out + ((size_t)t * Hq + h) * 256;
#pragma unroll
        for (int k = 0; k < 8; ++k) gdst[lane + k * 32] = src[256 + lane + k * 32];
    }

    float v[8];
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] = __bfloat162float(src[lane + k * 32]);
        sq += v[k] * v[k];
    }
    float inv_rms = rsqrtf(warp_reduce_sum(sq) * (1.0f / 256.0f) + eps);

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = lane + k * 32;
        float wn = 1.0f + __bfloat162float(nw[idx]);
        v[k] = __bfloat162float(__float2bfloat16((v[k] * inv_rms) * wn));
    }

    int axis = mrope_axis_for_freq(lane);
    float pos = (float)pos_thw[(size_t)axis * T + t];
    float s, c;
    __sincosf(pos * inv_freq[lane], &s, &c);
    c = __bfloat162float(__float2bfloat16(c));
    s = __bfloat162float(__float2bfloat16(s));

    dst[lane] = __float2bfloat16(v[0] * c - v[1] * s);
    dst[lane + 32] = __float2bfloat16(v[1] * c + v[0] * s);
#pragma unroll
    for (int k = 2; k < 8; ++k) dst[lane + k * 32] = __float2bfloat16(v[k]);
}

__global__ void qgate_mrope_d256_only_kernel(
    const __nv_bfloat16* __restrict__ q_and_gate,
    __nv_bfloat16* __restrict__ Q_out,
    __nv_bfloat16* __restrict__ Gate_out,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const float* __restrict__ inv_freq,
    const int32_t* __restrict__ pos_thw,
    const int32_t* __restrict__ sel_idx,
    int Nq, int T_total, int Hq, float eps) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int qi = warp_global / Hq;
    int h = warp_global % Hq;
    if (qi >= Nq) return;

    const __nv_bfloat16* src = q_and_gate + ((size_t)qi * Hq + h) * 512;
    __nv_bfloat16* dst = Q_out + ((size_t)qi * Hq + h) * 256;
    __nv_bfloat16* gdst = Gate_out + ((size_t)qi * Hq + h) * 256;
#pragma unroll
    for (int k = 0; k < 8; ++k) gdst[lane + k * 32] = src[256 + lane + k * 32];

    float v[8];
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] = __bfloat162float(src[lane + k * 32]);
        sq += v[k] * v[k];
    }
    float inv_rms = rsqrtf(warp_reduce_sum(sq) * (1.0f / 256.0f) + eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = lane + k * 32;
        v[k] = __bfloat162float(__float2bfloat16((v[k] * inv_rms) * (1.0f + __bfloat162float(q_norm_w[idx]))));
    }

    int tok = sel_idx[qi];
    int axis = mrope_axis_for_freq(lane);
    float pos = (float)pos_thw[(size_t)axis * T_total + tok];
    float s, c;
    __sincosf(pos * inv_freq[lane], &s, &c);
    c = __bfloat162float(__float2bfloat16(c));
    s = __bfloat162float(__float2bfloat16(s));

    dst[lane] = __float2bfloat16(v[0] * c - v[1] * s);
    dst[lane + 32] = __float2bfloat16(v[1] * c + v[0] * s);
#pragma unroll
    for (int k = 2; k < 8; ++k) dst[lane + k * 32] = __float2bfloat16(v[k]);
}

__global__ void k_mrope_d256_only_kernel(
    __nv_bfloat16* __restrict__ K_inout,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    const int32_t* __restrict__ pos_thw,
    int T, int Hk, float eps) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int t = warp_global / Hk;
    int h = warp_global % Hk;
    if (t >= T) return;

    __nv_bfloat16* vec = K_inout + ((size_t)t * Hk + h) * 256;
    float v[8];
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] = __bfloat162float(vec[lane + k * 32]);
        sq += v[k] * v[k];
    }
    float inv_rms = rsqrtf(warp_reduce_sum(sq) * (1.0f / 256.0f) + eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = lane + k * 32;
        v[k] = __bfloat162float(__float2bfloat16((v[k] * inv_rms) * (1.0f + __bfloat162float(k_norm_w[idx]))));
    }

    int axis = mrope_axis_for_freq(lane);
    float pos = (float)pos_thw[(size_t)axis * T + t];
    float s, c;
    __sincosf(pos * inv_freq[lane], &s, &c);
    c = __bfloat162float(__float2bfloat16(c));
    s = __bfloat162float(__float2bfloat16(s));

    vec[lane] = __float2bfloat16(v[0] * c - v[1] * s);
    vec[lane + 32] = __float2bfloat16(v[1] * c + v[0] * s);
#pragma unroll
    for (int k = 2; k < 8; ++k) vec[lane + k * 32] = __float2bfloat16(v[k]);
}

__global__ void attn_out_sigmoid_gate_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate,
    size_t n_elems) {
    size_t n8 = n_elems >> 3;
    int4* o4 = reinterpret_cast<int4*>(out);
    const int4* g4 = reinterpret_cast<const int4*>(gate);
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n8; i += stride) {
        int4 ov = o4[i];
        int4 gv = g4[i];
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 of = __bfloat1622float2(ob[k]);
            float2 gf = __bfloat1622float2(gb[k]);
            ob[k] = __floats2bfloat162_rn(of.x / (1.0f + expf(-gf.x)), of.y / (1.0f + expf(-gf.y)));
        }
        o4[i] = ov;
    }
}

__global__ void attn_out_sigmoid_gate_strided_d256_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q_and_gate,
    int T, int Hq) {
    int total_rows = T * Hq;
    int row = blockIdx.x;
    if (row >= total_rows) return;
    int4* o4 = reinterpret_cast<int4*>(out + (size_t)row * 256);
    const int4* g4 = reinterpret_cast<const int4*>(q_and_gate + (size_t)row * 512 + 256);
    for (int i = threadIdx.x; i < 32; i += blockDim.x) {
        int4 ov = o4[i];
        int4 gv = g4[i];
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 of = __bfloat1622float2(ob[k]);
            float2 gf = __bfloat1622float2(gb[k]);
            ob[k] = __floats2bfloat162_rn(of.x / (1.0f + expf(-gf.x)), of.y / (1.0f + expf(-gf.y)));
        }
        o4[i] = ov;
    }
}

struct AttnQTile {
    int32_t q_start;
    int32_t q_len;
    int32_t k1_start;
    int32_t k1_end;
    int32_t k2_start;
    int32_t k2_end;
    int32_t causal_base;
};

// sm_86 mma.sync.m16n8k16 FlashAttention-2 with 2-range block-sparse KV support (D=64, 256).
template <int HEAD_DIM, bool IS_CAUSAL>
__global__ void __launch_bounds__(128, 2) flash_attn_mma_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O,
    const AttnQTile* __restrict__ tiles,
    int Hq, int Hk, float scale) {
    constexpr int Br = 64;
    constexpr int Bc = 32;
    constexpr int STRIDE = HEAD_DIM + 8;
    constexpr int D_TILES = HEAD_DIM / 8;
    constexpr int K_STEPS = HEAD_DIM / 16;
    constexpr int D8 = HEAD_DIM / 8;

    const AttnQTile tile = tiles[blockIdx.x];
    const int hq = blockIdx.y;
    const int hk = hq / (Hq / Hk);

    extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* sQ = smem;
    __nv_bfloat16* sKV = sQ + Br * STRIDE;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m_base = warp * 16;

    for (int idx = tid; idx < Br * D8; idx += 128) {
        int r = idx / D8;
        int c8 = idx % D8;
        int4 val = {0, 0, 0, 0};
        if (r < tile.q_len) {
            const __nv_bfloat16* src = Q + ((size_t)(tile.q_start + r) * Hq + hq) * HEAD_DIM + c8 * 8;
            val = *reinterpret_cast<const int4*>(src);
        }
        *reinterpret_cast<int4*>(sQ + r * STRIDE + c8 * 8) = val;
    }
    __syncthreads();

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[D_TILES][4];
#pragma unroll
    for (int dj = 0; dj < D_TILES; ++dj) {
        o_acc[dj][0] = 0.0f;
        o_acc[dj][1] = 0.0f;
        o_acc[dj][2] = 0.0f;
        o_acc[dj][3] = 0.0f;
    }

    const int row0 = m_base + g;
    const int row1 = m_base + g + 8;

    for (int rng = 0; rng < 2; ++rng) {
        int k_beg = (rng == 0) ? tile.k1_start : tile.k2_start;
        int k_end = (rng == 0) ? tile.k1_end : tile.k2_end;
        if (k_beg >= k_end) continue;

        if constexpr (IS_CAUSAL) {
            int max_q_pos = tile.causal_base + tile.q_len - 1;
            int causal_limit = k_beg + max_q_pos + 1;
            if (causal_limit < k_end) k_end = causal_limit;
        }

        for (int kb = k_beg; kb < k_end; kb += Bc) {
            int valid_k = min(Bc, k_end - kb);

            for (int idx = tid; idx < Bc * D8; idx += 128) {
                int r = idx / D8;
                int c8 = idx % D8;
                int4 val = {0, 0, 0, 0};
                if (r < valid_k) {
                    const __nv_bfloat16* src = K + ((size_t)(kb + r) * Hk + hk) * HEAD_DIM + c8 * 8;
                    val = *reinterpret_cast<const int4*>(src);
                }
                *reinterpret_cast<int4*>(sKV + r * STRIDE + c8 * 8) = val;
            }
            __syncthreads();

            float s[4][4] = {};
#pragma unroll
            for (int ks = 0; ks < K_STEPS; ++ks) {
                int koff = ks * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(sQ + row0 * STRIDE + koff + t * 2);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(sQ + row1 * STRIDE + koff + t * 2);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(sQ + row0 * STRIDE + koff + 8 + t * 2);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(sQ + row1 * STRIDE + koff + 8 + t * 2);
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    int krow = nj * 8 + g;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(sKV + krow * STRIDE + koff + t * 2);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(sKV + krow * STRIDE + koff + 8 + t * 2);
                    mma_m16n8k16_bf16(s[nj][0], s[nj][1], s[nj][2], s[nj][3], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();

            for (int idx = tid; idx < Bc * D8; idx += 128) {
                int r = idx / D8;
                int c8 = idx % D8;
                int4 val = {0, 0, 0, 0};
                if (r < valid_k) {
                    const __nv_bfloat16* src = V + ((size_t)(kb + r) * Hk + hk) * HEAD_DIM + c8 * 8;
                    val = *reinterpret_cast<const int4*>(src);
                }
                *reinterpret_cast<int4*>(sKV + r * STRIDE + c8 * 8) = val;
            }

            float rmax0 = -1e30f;
            float rmax1 = -1e30f;
            int qpos0 = tile.causal_base + row0;
            int qpos1 = tile.causal_base + row1;
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                int c0 = nj * 8 + t * 2;
                int c1 = c0 + 1;
                int kpos0 = (kb - k_beg) + c0;
                int kpos1 = (kb - k_beg) + c1;

                bool ok00 = (c0 < valid_k) && (!IS_CAUSAL || kpos0 <= qpos0);
                bool ok01 = (c1 < valid_k) && (!IS_CAUSAL || kpos1 <= qpos0);
                bool ok10 = (c0 < valid_k) && (!IS_CAUSAL || kpos0 <= qpos1);
                bool ok11 = (c1 < valid_k) && (!IS_CAUSAL || kpos1 <= qpos1);

                s[nj][0] = ok00 ? (s[nj][0] * scale) : -1e30f;
                s[nj][1] = ok01 ? (s[nj][1] * scale) : -1e30f;
                s[nj][2] = ok10 ? (s[nj][2] * scale) : -1e30f;
                s[nj][3] = ok11 ? (s[nj][3] * scale) : -1e30f;

                rmax0 = fmaxf(rmax0, fmaxf(s[nj][0], s[nj][1]));
                rmax1 = fmaxf(rmax1, fmaxf(s[nj][2], s[nj][3]));
            }
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffff, rmax0, 1));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffff, rmax0, 2));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffff, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffff, rmax1, 2));

            float m0_new = fmaxf(m0, rmax0);
            float m1_new = fmaxf(m1, rmax1);
            float alpha0 = (m0 > -1e20f) ? expf(m0 - m0_new) : 0.0f;
            float alpha1 = (m1 > -1e20f) ? expf(m1 - m1_new) : 0.0f;

#pragma unroll
            for (int dj = 0; dj < D_TILES; ++dj) {
                o_acc[dj][0] *= alpha0;
                o_acc[dj][1] *= alpha0;
                o_acc[dj][2] *= alpha1;
                o_acc[dj][3] *= alpha1;
            }
            l0 *= alpha0;
            l1 *= alpha1;

            float rsum0 = 0.0f, rsum1 = 0.0f;
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                s[nj][0] = (s[nj][0] > -1e20f) ? expf(s[nj][0] - m0_new) : 0.0f;
                s[nj][1] = (s[nj][1] > -1e20f) ? expf(s[nj][1] - m0_new) : 0.0f;
                s[nj][2] = (s[nj][2] > -1e20f) ? expf(s[nj][2] - m1_new) : 0.0f;
                s[nj][3] = (s[nj][3] > -1e20f) ? expf(s[nj][3] - m1_new) : 0.0f;
                rsum0 += s[nj][0] + s[nj][1];
                rsum1 += s[nj][2] + s[nj][3];
            }
            rsum0 += __shfl_xor_sync(0xffffffff, rsum0, 1);
            rsum0 += __shfl_xor_sync(0xffffffff, rsum0, 2);
            rsum1 += __shfl_xor_sync(0xffffffff, rsum1, 1);
            rsum1 += __shfl_xor_sync(0xffffffff, rsum1, 2);
            l0 += rsum0;
            l1 += rsum1;
            m0 = m0_new;
            m1 = m1_new;

            uint32_t p0_a0 = pack_bf16x2(s[0][0], s[0][1]);
            uint32_t p0_a1 = pack_bf16x2(s[0][2], s[0][3]);
            uint32_t p0_a2 = pack_bf16x2(s[1][0], s[1][1]);
            uint32_t p0_a3 = pack_bf16x2(s[1][2], s[1][3]);

            uint32_t p1_a0 = pack_bf16x2(s[2][0], s[2][1]);
            uint32_t p1_a1 = pack_bf16x2(s[2][2], s[2][3]);
            uint32_t p1_a2 = pack_bf16x2(s[3][0], s[3][1]);
            uint32_t p1_a3 = pack_bf16x2(s[3][2], s[3][3]);

            __syncthreads();

#pragma unroll
            for (int dj = 0; dj < D_TILES; ++dj) {
                int ncol = dj * 8 + g;
                uint32_t b0, b1;
                {
                    __nv_bfloat162 v01 = __halves2bfloat162(sKV[(t * 2) * STRIDE + ncol],
                                                            sKV[(t * 2 + 1) * STRIDE + ncol]);
                    __nv_bfloat162 v89 = __halves2bfloat162(sKV[(8 + t * 2) * STRIDE + ncol],
                                                            sKV[(8 + t * 2 + 1) * STRIDE + ncol]);
                    memcpy(&b0, &v01, 4);
                    memcpy(&b1, &v89, 4);
                }
                mma_m16n8k16_bf16(o_acc[dj][0], o_acc[dj][1], o_acc[dj][2], o_acc[dj][3],
                                  p0_a0, p0_a1, p0_a2, p0_a3, b0, b1);

                {
                    __nv_bfloat162 v01 = __halves2bfloat162(sKV[(16 + t * 2) * STRIDE + ncol],
                                                            sKV[(16 + t * 2 + 1) * STRIDE + ncol]);
                    __nv_bfloat162 v89 = __halves2bfloat162(sKV[(24 + t * 2) * STRIDE + ncol],
                                                            sKV[(24 + t * 2 + 1) * STRIDE + ncol]);
                    memcpy(&b0, &v01, 4);
                    memcpy(&b1, &v89, 4);
                }
                mma_m16n8k16_bf16(o_acc[dj][0], o_acc[dj][1], o_acc[dj][2], o_acc[dj][3],
                                  p1_a0, p1_a1, p1_a2, p1_a3, b0, b1);
            }
            __syncthreads();
        }
    }

    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    if (row0 < tile.q_len) {
        __nv_bfloat16* out0 = O + ((size_t)(tile.q_start + row0) * Hq + hq) * HEAD_DIM;
#pragma unroll
        for (int dj = 0; dj < D_TILES; ++dj) {
            int col = dj * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(out0 + col) =
                __floats2bfloat162_rn(o_acc[dj][0] * inv_l0, o_acc[dj][1] * inv_l0);
        }
    }
    if (row1 < tile.q_len) {
        __nv_bfloat16* out1 = O + ((size_t)(tile.q_start + row1) * Hq + hq) * HEAD_DIM;
#pragma unroll
        for (int dj = 0; dj < D_TILES; ++dj) {
            int col = dj * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(out1 + col) =
                __floats2bfloat162_rn(o_acc[dj][2] * inv_l1, o_acc[dj][3] * inv_l1);
        }
    }
}

template <int HEAD_DIM, bool IS_CAUSAL>
inline void launch_flash_attn_mma(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V, __nv_bfloat16* O,
    const AttnQTile* d_tiles, int num_tiles, int Hq, int Hk, float scale, cudaStream_t stream = nullptr) {
    if (num_tiles <= 0) return;
    constexpr int Br = 64, Bc = 32, STRIDE = HEAD_DIM + 8;
    size_t smem_bytes = (size_t)(Br + Bc) * STRIDE * sizeof(__nv_bfloat16);
    if (smem_bytes > 48 * 1024) {
        PPLX86_CUDA_CHECK(cudaFuncSetAttribute(flash_attn_mma_bf16_kernel<HEAD_DIM, IS_CAUSAL>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes));
    }
    dim3 grid(num_tiles, Hq);
    flash_attn_mma_bf16_kernel<HEAD_DIM, IS_CAUSAL><<<grid, 128, smem_bytes, stream>>>(
        Q, K, V, O, d_tiles, Hq, Hk, scale);
}

struct PrunedQuerySpec {
    int32_t k1_start;
    int32_t k1_end;
    int32_t k2_start;
    int32_t k2_end;
};

template <int HEAD_DIM>
__global__ void pruned_attn_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O,
    const PrunedQuerySpec* __restrict__ specs,
    int Hq, int Hk, float scale) {
    const int qi = blockIdx.x;
    const int hq = blockIdx.y;
    const int hk = hq / (Hq / Hk);
    const PrunedQuerySpec sp = specs[qi];

    constexpr int ELEMS_PER_LANE = HEAD_DIM / 32;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const __nv_bfloat16* q_ptr = Q + ((size_t)qi * Hq + hq) * HEAD_DIM;
    float q_reg[ELEMS_PER_LANE];
#pragma unroll
    for (int e = 0; e < ELEMS_PER_LANE; ++e) {
        q_reg[e] = __bfloat162float(q_ptr[lane + e * 32]) * scale;
    }

    float m_local = -1e30f;
    float l_local = 0.0f;
    float o_local[ELEMS_PER_LANE];
#pragma unroll
    for (int e = 0; e < ELEMS_PER_LANE; ++e) o_local[e] = 0.0f;

    for (int rng = 0; rng < 2; ++rng) {
        int kb = (rng == 0) ? sp.k1_start : sp.k2_start;
        int ke = (rng == 0) ? sp.k1_end : sp.k2_end;
        for (int kt = kb + warp; kt < ke; kt += 4) {
            const __nv_bfloat16* k_ptr = K + ((size_t)kt * Hk + hk) * HEAD_DIM;
            const __nv_bfloat16* v_ptr = V + ((size_t)kt * Hk + hk) * HEAD_DIM;
            float dot = 0.0f;
#pragma unroll
            for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                dot += q_reg[e] * __bfloat162float(k_ptr[lane + e * 32]);
            }
            dot = warp_reduce_sum(dot);
            float m_new = fmaxf(m_local, dot);
            float alpha = (m_local > -1e20f) ? expf(m_local - m_new) : 0.0f;
            float p = expf(dot - m_new);
#pragma unroll
            for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                o_local[e] = o_local[e] * alpha + p * __bfloat162float(v_ptr[lane + e * 32]);
            }
            l_local = l_local * alpha + p;
            m_local = m_new;
        }
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][HEAD_DIM];

    if (lane == 0) {
        sm_m[warp] = m_local;
        sm_l[warp] = l_local;
    }
#pragma unroll
    for (int e = 0; e < ELEMS_PER_LANE; ++e) sm_o[warp][lane + e * 32] = o_local[e];
    __syncthreads();

    if (warp == 0) {
        float m_all = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w0 = (sm_l[0] > 0.0f) ? expf(sm_m[0] - m_all) : 0.0f;
        float w1 = (sm_l[1] > 0.0f) ? expf(sm_m[1] - m_all) : 0.0f;
        float w2 = (sm_l[2] > 0.0f) ? expf(sm_m[2] - m_all) : 0.0f;
        float w3 = (sm_l[3] > 0.0f) ? expf(sm_m[3] - m_all) : 0.0f;
        float l_all = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        __nv_bfloat16* o_ptr = O + ((size_t)qi * Hq + hq) * HEAD_DIM;
#pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; ++e) {
            int d = lane + e * 32;
            float val = (sm_o[0][d] * w0 + sm_o[1][d] * w1 + sm_o[2][d] * w2 + sm_o[3][d] * w3) * inv_l;
            o_ptr[d] = __float2bfloat16(val);
        }
    }
}

}  // namespace pplx86::kernels
