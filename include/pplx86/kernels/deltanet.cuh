#pragma once

#include "pplx86/cuda_utils.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace pplx86::kernels {

// Depthwise causal Conv1D (k=4) + SiLU + Q/K/V split supporting arbitrary predecessor maps.
__global__ void conv1d_silu_split_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ conv_w,
    const int32_t* __restrict__ prev_idx,
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ K,
    __nv_bfloat16* __restrict__ V,
    int T, int key_dim, int val_dim) {
    int conv_dim = 2 * key_dim + val_dim;
    int t = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || c >= conv_dim) return;

    const __nv_bfloat16* w = conv_w + (size_t)c * 4;
    float w0 = __bfloat162float(w[0]);
    float w1 = __bfloat162float(w[1]);
    float w2 = __bfloat162float(w[2]);
    float w3 = __bfloat162float(w[3]);

    int p1 = prev_idx[0 * T + t];
    int p2 = prev_idx[1 * T + t];
    int p3 = prev_idx[2 * T + t];

    float acc = __bfloat162float(mixed_qkv[(size_t)t * conv_dim + c]) * w3;
    if (p1 >= 0) acc += __bfloat162float(mixed_qkv[(size_t)p1 * conv_dim + c]) * w2;
    if (p2 >= 0) acc += __bfloat162float(mixed_qkv[(size_t)p2 * conv_dim + c]) * w1;
    if (p3 >= 0) acc += __bfloat162float(mixed_qkv[(size_t)p3 * conv_dim + c]) * w0;

    float cb = __bfloat162float(__float2bfloat16(acc));
    __nv_bfloat16 out = __float2bfloat16(cb / (1.0f + expf(-cb)));

    if (c < key_dim) {
        Q[(size_t)t * key_dim + c] = out;
    } else if (c < 2 * key_dim) {
        K[(size_t)t * key_dim + (c - key_dim)] = out;
    } else {
        V[(size_t)t * val_dim + (c - 2 * key_dim)] = out;
    }
}

__global__ void delta_gates_kernel(
    const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ a_in,
    const float* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ beta_out,
    float* __restrict__ g_out,
    int T, int Hv) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * Hv;
    if (idx >= total) return;
    int h = idx % Hv;

    float bv = __bfloat162float(b_in[idx]);
    float beta = 1.0f / (1.0f + expf(-bv));
    beta_out[idx] = __bfloat162float(__float2bfloat16(beta));

    float av = __bfloat162float(a_in[idx]) + __bfloat162float(dt_bias[h]);
    float sp = (av > 20.0f) ? av : log1pf(expf(av));
    g_out[idx] = -expf(A_log[h]) * sp;
}

struct DeltaSegSpec {
    int32_t start;
    int32_t len;
    int32_t init_state_idx;
    int32_t save_state_idx;
};

// Register-resident gated delta rule recurrence for short segments (len <= 48).
__global__ void __launch_bounds__(128, 2) gated_delta_rule_fused_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const float* __restrict__ g_arr,
    const float* __restrict__ beta_arr,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ state_pool,
    const DeltaSegSpec* __restrict__ segs,
    int Hk, int Hv) {
    constexpr int D = 128;
    constexpr int COLS = 32;
    constexpr float INV_SQRT_D = 0.08838834764831844f;

    const int seg_head = blockIdx.x;
    const int seg_id = seg_head / Hv;
    const int hv = seg_head % Hv;
    const int hk = hv / (Hv / Hk);
    const int col_base = blockIdx.y * COLS;

    const DeltaSegSpec sp = segs[seg_id];
    const int r = threadIdx.x;
    const int warp = r >> 5;
    const int lane = r & 31;

    float s[COLS];
    if (sp.init_state_idx >= 0 && state_pool != nullptr) {
        const float* st_ptr = state_pool + (((size_t)sp.init_state_idx * Hv + hv) * D + r) * D + col_base;
#pragma unroll
        for (int c = 0; c < COLS; ++c) s[c] = st_ptr[c];
    } else {
#pragma unroll
        for (int c = 0; c < COLS; ++c) s[c] = 0.0f;
    }

    __shared__ float sm_red[4][COLS];
    __shared__ float sm_delta[COLS];
    __shared__ float sm_norm[4];
    __shared__ float sm_scalar[2];

    for (int step = 0; step < sp.len; ++step) {
        const int tok = sp.start + step;
        const float decay = expf(g_arr[(size_t)tok * Hv + hv]);
        const float beta = beta_arr[(size_t)tok * Hv + hv];

        float qr = __bfloat162float(Q[((size_t)tok * Hk + hk) * D + r]);
        float kr = __bfloat162float(K[((size_t)tok * Hk + hk) * D + r]);

        float q_sq = warp_reduce_sum(qr * qr);
        float k_sq = warp_reduce_sum(kr * kr);
        if (lane == 0) sm_norm[warp] = q_sq;
        __syncthreads();
        if (r == 0) {
            float tot_q = sm_norm[0] + sm_norm[1] + sm_norm[2] + sm_norm[3];
            sm_scalar[0] = rsqrtf(tot_q + 1e-6f) * INV_SQRT_D;
        }
        __syncthreads();
        if (lane == 0) sm_norm[warp] = k_sq;
        __syncthreads();
        if (r == 0) {
            float tot_k = sm_norm[0] + sm_norm[1] + sm_norm[2] + sm_norm[3];
            sm_scalar[1] = rsqrtf(tot_k + 1e-6f);
        }
        __syncthreads();

        qr *= sm_scalar[0];
        kr *= sm_scalar[1];

#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            s[c] *= decay;
            float wsum = warp_reduce_sum(s[c] * kr);
            if (lane == 0) sm_red[warp][c] = wsum;
        }
        __syncthreads();

        if (r < COLS) {
            float kv_mem = sm_red[0][r] + sm_red[1][r] + sm_red[2][r] + sm_red[3][r];
            float vr = __bfloat162float(V[((size_t)tok * Hv + hv) * D + col_base + r]);
            sm_delta[r] = (vr - kv_mem) * beta;
        }
        __syncthreads();

#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            s[c] += kr * sm_delta[c];
            float wsum = warp_reduce_sum(s[c] * qr);
            if (lane == 0) sm_red[warp][c] = wsum;
        }
        __syncthreads();

        if (r < COLS) {
            float ov = sm_red[0][r] + sm_red[1][r] + sm_red[2][r] + sm_red[3][r];
            out[((size_t)tok * Hv + hv) * D + col_base + r] = __float2bfloat16(ov);
        }
        __syncthreads();
    }

    if (sp.save_state_idx >= 0 && state_pool != nullptr) {
        float* st_ptr = state_pool + (((size_t)sp.save_state_idx * Hv + hv) * D + r) * D + col_base;
#pragma unroll
        for (int c = 0; c < COLS; ++c) st_ptr[c] = s[c];
    }
}

// Gated RMSNorm: w * bf16(norm(core)) * silu(z), non-zero-centered weight.
__global__ void rmsnorm_gated_d128_kernel(
    __nv_bfloat16* __restrict__ core,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ w,
    int T, int Hv, float eps) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total = T * Hv;
    if (warp_global >= total) return;

    __nv_bfloat16* c_ptr = core + (size_t)warp_global * 128;
    const __nv_bfloat16* z_ptr = z + (size_t)warp_global * 128;

    float v[4];
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[k] = __bfloat162float(c_ptr[lane + k * 32]);
        sq += v[k] * v[k];
    }
    float inv_rms = rsqrtf(warp_reduce_sum(sq) * (1.0f / 128.0f) + eps);

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = lane + k * 32;
        __nv_bfloat16 xn = __hmul(w[idx], __float2bfloat16(v[k] * inv_rms));
        float zf = __bfloat162float(z_ptr[idx]);
        float g = zf / (1.0f + expf(-zf));
        c_ptr[idx] = __float2bfloat16(__bfloat162float(xn) * g);
    }
}

// Chunked WY Gated DeltaNet (chunk_size=64, super-chunked at 2048 tokens to bound scratch memory).
constexpr int DELTA_CHUNK_SIZE = 64;
constexpr int DELTA_MAX_CHUNKS_SUPER = 32;

struct ChunkMeta {
    int32_t tok_start;
    int32_t valid_len;
};

struct SuperSegMeta {
    int32_t chunk_offset;
    int32_t num_chunks;
    int32_t init_state_idx;
    int32_t save_state_idx;
};

__global__ void chunk_delta_prep_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const float* __restrict__ g_arr,
    const float* __restrict__ beta_arr,
    const ChunkMeta* __restrict__ chunks,
    __nv_bfloat16* __restrict__ Q_buf,
    __nv_bfloat16* __restrict__ Q_dec,
    __nv_bfloat16* __restrict__ K_buf,
    __nv_bfloat16* __restrict__ K_dec,
    __nv_bfloat16* __restrict__ KB_buf,
    __nv_bfloat16* __restrict__ KB_dec,
    __nv_bfloat16* __restrict__ VB_buf,
    float* __restrict__ cum_g_out,
    float* __restrict__ chunk_decay_out,
    int total_chunks, int Hk, int Hv) {
    constexpr int D = 128;
    constexpr float INV_SQRT_D = 0.08838834764831844f;

    const int ci = blockIdx.x;
    const int hv = blockIdx.y;
    const int hk = hv / (Hv / Hk);
    const int b = ci * Hv + hv;
    const ChunkMeta cm = chunks[ci];
    const int d = threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;

    __shared__ float sm_cg[64];
    __shared__ float sm_beta[64];
    __shared__ float sm_norm[4];
    __shared__ float sm_sc[2];

    if (d < 64) {
        if (d < cm.valid_len) {
            int tok = cm.tok_start + d;
            sm_cg[d] = g_arr[(size_t)tok * Hv + hv];
            sm_beta[d] = beta_arr[(size_t)tok * Hv + hv];
        } else {
            sm_cg[d] = 0.0f;
            sm_beta[d] = 0.0f;
        }
    }
    __syncthreads();

    if (d == 0) {
        float acc = 0.0f;
        for (int i = 0; i < 64; ++i) {
            acc += sm_cg[i];
            sm_cg[i] = acc;
        }
        chunk_decay_out[b] = expf(acc);
    }
    __syncthreads();

    if (d < 64) cum_g_out[(size_t)b * 64 + d] = sm_cg[d];
    const float cg_last = sm_cg[63];

    const size_t base = (size_t)b * 64 * D;
    const __nv_bfloat16 zero_bf = __float2bfloat16(0.0f);

    for (int i = 0; i < 64; ++i) {
        size_t off = base + (size_t)i * D + d;
        if (i >= cm.valid_len) {
            Q_buf[off] = zero_bf;
            Q_dec[off] = zero_bf;
            K_buf[off] = zero_bf;
            K_dec[off] = zero_bf;
            KB_buf[off] = zero_bf;
            KB_dec[off] = zero_bf;
            VB_buf[off] = zero_bf;
            continue;
        }
        int tok = cm.tok_start + i;
        float qr = __bfloat162float(Q[((size_t)tok * Hk + hk) * D + d]);
        float kr = __bfloat162float(K[((size_t)tok * Hk + hk) * D + d]);
        float vr = __bfloat162float(V[((size_t)tok * Hv + hv) * D + d]);

        float q_sq = warp_reduce_sum(qr * qr);
        float k_sq = warp_reduce_sum(kr * kr);
        if (lane == 0) sm_norm[warp] = q_sq;
        __syncthreads();
        if (d == 0) sm_sc[0] = rsqrtf(sm_norm[0] + sm_norm[1] + sm_norm[2] + sm_norm[3] + 1e-6f) * INV_SQRT_D;
        __syncthreads();
        if (lane == 0) sm_norm[warp] = k_sq;
        __syncthreads();
        if (d == 0) sm_sc[1] = rsqrtf(sm_norm[0] + sm_norm[1] + sm_norm[2] + sm_norm[3] + 1e-6f);
        __syncthreads();

        float qn = qr * sm_sc[0];
        float kn = kr * sm_sc[1];
        float bi = sm_beta[i];
        float exp_cg = expf(sm_cg[i]);
        float exp_tail = expf(cg_last - sm_cg[i]);

        Q_buf[off] = __float2bfloat16(qn);
        Q_dec[off] = __float2bfloat16(qn * exp_cg);
        K_buf[off] = __float2bfloat16(kn);
        K_dec[off] = __float2bfloat16(kn * exp_tail);
        KB_buf[off] = __float2bfloat16(kn * bi);
        KB_dec[off] = __float2bfloat16(kn * bi * exp_cg);
        VB_buf[off] = __float2bfloat16(vr * bi);
    }
}

__global__ void chunk_delta_ut_inv_kernel(
    const float* __restrict__ ut_raw,
    const float* __restrict__ intra_raw,
    const float* __restrict__ cum_g,
    __nv_bfloat16* __restrict__ ut_inv_out,
    __nv_bfloat16* __restrict__ intra_out,
    int B_ch) {
    const int b = blockIdx.x;
    if (b >= B_ch) return;
    const int j = threadIdx.x;

    __shared__ float sm_cg[64];
    __shared__ float sm_A[64][65];

    sm_cg[j] = cum_g[(size_t)b * 64 + j];
    __syncthreads();

    const size_t mat_base = (size_t)b * 64 * 64;
    const float cg_j = sm_cg[j];
    const __nv_bfloat16 zero_bf = __float2bfloat16(0.0f);

    for (int i = 0; i < 64; ++i) {
        size_t idx = mat_base + (size_t)i * 64 + j;
        if (i >= j) {
            float decay = expf(sm_cg[i] - cg_j);
            intra_out[idx] = __float2bfloat16(intra_raw[idx] * decay);
            sm_A[i][j] = (i > j) ? (-ut_raw[idx] * decay) : 0.0f;
        } else {
            intra_out[idx] = zero_bf;
            sm_A[i][j] = 0.0f;
        }
    }
    __syncthreads();

    for (int i = 1; i < 64; ++i) {
        float val = sm_A[i][j];
        if (j < i) {
            for (int k = j + 1; k < i; ++k) val += sm_A[i][k] * sm_A[k][j];
        }
        __syncthreads();
        if (j < i) sm_A[i][j] = val;
        __syncthreads();
    }

    for (int i = 0; i < 64; ++i) {
        float v = (i == j) ? 1.0f : ((i > j) ? sm_A[i][j] : 0.0f);
        ut_inv_out[mat_base + (size_t)i * 64 + j] = __float2bfloat16(v);
    }
}

__global__ void __launch_bounds__(128, 2) chunk_delta_scan_mma_kernel(
    const __nv_bfloat16* __restrict__ new_values,
    const __nv_bfloat16* __restrict__ k_cumdecay,
    const __nv_bfloat16* __restrict__ Q_dec,
    const __nv_bfloat16* __restrict__ K_dec,
    const __nv_bfloat16* __restrict__ intra_bf16,
    const float* __restrict__ chunk_decay,
    const ChunkMeta* __restrict__ chunks,
    const SuperSegMeta* __restrict__ segs,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ state_pool,
    int Hv) {
    constexpr int D = 128;
    constexpr int COLS = 32;
    constexpr int S_STRIDE = 40;
    constexpr int M_STRIDE = 136;

    const int seg_head = blockIdx.x;
    const int seg_id = seg_head / Hv;
    const int hv = seg_head % Hv;
    const int col_base = blockIdx.y * COLS;
    const SuperSegMeta sp = segs[seg_id];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    // 48 KiB dynamic shared memory layout: sS_f32 [128,32], sS_bf [128,40], sVnew [64,40], sM [64,136]
    extern __shared__ char raw_smem[];
    float* sS_f32 = reinterpret_cast<float*>(raw_smem);
    __nv_bfloat16* sS_bf = reinterpret_cast<__nv_bfloat16*>(raw_smem + 16384);
    __nv_bfloat16* sVnew = reinterpret_cast<__nv_bfloat16*>(raw_smem + 26624);
    __nv_bfloat16* sM = reinterpret_cast<__nv_bfloat16*>(raw_smem + 31744);

    if (sp.init_state_idx >= 0 && state_pool != nullptr) {
        const float* st_base = state_pool + ((size_t)sp.init_state_idx * Hv + hv) * D * D;
        for (int idx = tid; idx < D * COLS; idx += 128) {
            int r = idx >> 5;
            int c = idx & 31;
            sS_f32[idx] = st_base[(size_t)r * D + col_base + c];
        }
    } else {
        for (int idx = tid; idx < D * COLS; idx += 128) sS_f32[idx] = 0.0f;
    }
    __syncthreads();

    auto load_64x128_to_sM = [&](const __nv_bfloat16* src) {
        for (int idx = tid; idx < 64 * 16; idx += 128) {
            int r = idx >> 4;
            int c8 = idx & 15;
            *reinterpret_cast<int4*>(sM + r * M_STRIDE + c8 * 8) =
                *reinterpret_cast<const int4*>(src + (size_t)r * 128 + c8 * 8);
        }
    };

    auto mma_sM64x128_x_sS128x32 = [&](float acc[4][4]) {
        int wm = warp * 16;
        int r0 = wm + g;
        int r1 = r0 + 8;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int koff = ks * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(sM + r0 * M_STRIDE + koff + t * 2);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(sM + r1 * M_STRIDE + koff + t * 2);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(sM + r0 * M_STRIDE + koff + 8 + t * 2);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(sM + r1 * M_STRIDE + koff + 8 + t * 2);
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                int ncol = nj * 8 + g;
                uint32_t b0, b1;
                __nv_bfloat162 v01 = __halves2bfloat162(sS_bf[(koff + t * 2) * S_STRIDE + ncol],
                                                        sS_bf[(koff + t * 2 + 1) * S_STRIDE + ncol]);
                __nv_bfloat162 v89 = __halves2bfloat162(sS_bf[(koff + 8 + t * 2) * S_STRIDE + ncol],
                                                        sS_bf[(koff + 8 + t * 2 + 1) * S_STRIDE + ncol]);
                memcpy(&b0, &v01, 4);
                memcpy(&b1, &v89, 4);
                mma_m16n8k16_bf16(acc[nj][0], acc[nj][1], acc[nj][2], acc[nj][3], a0, a1, a2, a3, b0, b1);
            }
        }
    };

    for (int step = 0; step < sp.num_chunks; ++step) {
        int ci = sp.chunk_offset + step;
        int b = ci * Hv + hv;
        ChunkMeta cm = chunks[ci];

        for (int idx = tid; idx < D * COLS; idx += 128) {
            int r = idx >> 5;
            int c = idx & 31;
            sS_bf[r * S_STRIDE + c] = __float2bfloat16(sS_f32[idx]);
        }

        load_64x128_to_sM(k_cumdecay + (size_t)b * 64 * 128);
        __syncthreads();

        float pred[4][4] = {};
        mma_sM64x128_x_sS128x32(pred);

        {
            const __nv_bfloat16* nv_base = new_values + (size_t)b * 64 * 128;
            int r0 = warp * 16 + g;
            int r1 = r0 + 8;
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                int c0 = nj * 8 + t * 2;
                float nv00 = __bfloat162float(nv_base[(size_t)r0 * 128 + col_base + c0]);
                float nv01 = __bfloat162float(nv_base[(size_t)r0 * 128 + col_base + c0 + 1]);
                float nv10 = __bfloat162float(nv_base[(size_t)r1 * 128 + col_base + c0]);
                float nv11 = __bfloat162float(nv_base[(size_t)r1 * 128 + col_base + c0 + 1]);
                sVnew[r0 * S_STRIDE + c0]     = __float2bfloat16(nv00 - pred[nj][0]);
                sVnew[r0 * S_STRIDE + c0 + 1] = __float2bfloat16(nv01 - pred[nj][1]);
                sVnew[r1 * S_STRIDE + c0]     = __float2bfloat16(nv10 - pred[nj][2]);
                sVnew[r1 * S_STRIDE + c0 + 1] = __float2bfloat16(nv11 - pred[nj][3]);
            }
        }
        __syncthreads();

        load_64x128_to_sM(Q_dec + (size_t)b * 64 * 128);
        __syncthreads();

        float out_acc[4][4] = {};
        mma_sM64x128_x_sS128x32(out_acc);
        __syncthreads();

        constexpr int I_STRIDE = 72;
        {
            const __nv_bfloat16* ibase = intra_bf16 + (size_t)b * 64 * 64;
            for (int idx = tid; idx < 64 * 8; idx += 128) {
                int r = idx >> 3;
                int c8 = idx & 7;
                *reinterpret_cast<int4*>(sM + r * I_STRIDE + c8 * 8) =
                    *reinterpret_cast<const int4*>(ibase + (size_t)r * 64 + c8 * 8);
            }
        }
        __syncthreads();

        {
            int r0 = warp * 16 + g;
            int r1 = r0 + 8;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int koff = ks * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(sM + r0 * I_STRIDE + koff + t * 2);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(sM + r1 * I_STRIDE + koff + t * 2);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(sM + r0 * I_STRIDE + koff + 8 + t * 2);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(sM + r1 * I_STRIDE + koff + 8 + t * 2);
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    int ncol = nj * 8 + g;
                    uint32_t b0, b1;
                    __nv_bfloat162 v01 = __halves2bfloat162(sVnew[(koff + t * 2) * S_STRIDE + ncol],
                                                            sVnew[(koff + t * 2 + 1) * S_STRIDE + ncol]);
                    __nv_bfloat162 v89 = __halves2bfloat162(sVnew[(koff + 8 + t * 2) * S_STRIDE + ncol],
                                                            sVnew[(koff + 8 + t * 2 + 1) * S_STRIDE + ncol]);
                    memcpy(&b0, &v01, 4);
                    memcpy(&b1, &v89, 4);
                    mma_m16n8k16_bf16(out_acc[nj][0], out_acc[nj][1], out_acc[nj][2], out_acc[nj][3],
                                      a0, a1, a2, a3, b0, b1);
                }
            }

            if (r0 < cm.valid_len) {
                __nv_bfloat16* dst0 = out + ((size_t)(cm.tok_start + r0) * Hv + hv) * D + col_base;
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    int c0 = nj * 8 + t * 2;
                    *reinterpret_cast<__nv_bfloat162*>(dst0 + c0) =
                        __floats2bfloat162_rn(out_acc[nj][0], out_acc[nj][1]);
                }
            }
            if (r1 < cm.valid_len) {
                __nv_bfloat16* dst1 = out + ((size_t)(cm.tok_start + r1) * Hv + hv) * D + col_base;
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    int c0 = nj * 8 + t * 2;
                    *reinterpret_cast<__nv_bfloat162*>(dst1 + c0) =
                        __floats2bfloat162_rn(out_acc[nj][2], out_acc[nj][3]);
                }
            }
        }
        __syncthreads();

        if (step + 1 < sp.num_chunks || sp.save_state_idx >= 0) {
            load_64x128_to_sM(K_dec + (size_t)b * 64 * 128);
            __syncthreads();

            float dS[2][4][4] = {};
            int wm = warp * 32;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int koff = ks * 16;
                uint32_t a_f[2][4];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int d0 = wm + mi * 16 + g;
                    int d1 = d0 + 8;
                    __nv_bfloat162 p0 = __halves2bfloat162(sM[(koff + t * 2) * M_STRIDE + d0],
                                                           sM[(koff + t * 2 + 1) * M_STRIDE + d0]);
                    __nv_bfloat162 p1 = __halves2bfloat162(sM[(koff + t * 2) * M_STRIDE + d1],
                                                           sM[(koff + t * 2 + 1) * M_STRIDE + d1]);
                    __nv_bfloat162 p2 = __halves2bfloat162(sM[(koff + 8 + t * 2) * M_STRIDE + d0],
                                                           sM[(koff + 8 + t * 2 + 1) * M_STRIDE + d0]);
                    __nv_bfloat162 p3 = __halves2bfloat162(sM[(koff + 8 + t * 2) * M_STRIDE + d1],
                                                           sM[(koff + 8 + t * 2 + 1) * M_STRIDE + d1]);
                    memcpy(&a_f[mi][0], &p0, 4);
                    memcpy(&a_f[mi][1], &p1, 4);
                    memcpy(&a_f[mi][2], &p2, 4);
                    memcpy(&a_f[mi][3], &p3, 4);
                }
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    int ncol = nj * 8 + g;
                    uint32_t b0, b1;
                    __nv_bfloat162 v01 = __halves2bfloat162(sVnew[(koff + t * 2) * S_STRIDE + ncol],
                                                            sVnew[(koff + t * 2 + 1) * S_STRIDE + ncol]);
                    __nv_bfloat162 v89 = __halves2bfloat162(sVnew[(koff + 8 + t * 2) * S_STRIDE + ncol],
                                                            sVnew[(koff + 8 + t * 2 + 1) * S_STRIDE + ncol]);
                    memcpy(&b0, &v01, 4);
                    memcpy(&b1, &v89, 4);
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        mma_m16n8k16_bf16(dS[mi][nj][0], dS[mi][nj][1], dS[mi][nj][2], dS[mi][nj][3],
                                          a_f[mi][0], a_f[mi][1], a_f[mi][2], a_f[mi][3], b0, b1);
                    }
                }
            }

            float dec = chunk_decay[b];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r0 = wm + mi * 16 + g;
                int r1 = r0 + 8;
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    int c0 = nj * 8 + t * 2;
                    sS_f32[r0 * COLS + c0]     = sS_f32[r0 * COLS + c0]     * dec + dS[mi][nj][0];
                    sS_f32[r0 * COLS + c0 + 1] = sS_f32[r0 * COLS + c0 + 1] * dec + dS[mi][nj][1];
                    sS_f32[r1 * COLS + c0]     = sS_f32[r1 * COLS + c0]     * dec + dS[mi][nj][2];
                    sS_f32[r1 * COLS + c0 + 1] = sS_f32[r1 * COLS + c0 + 1] * dec + dS[mi][nj][3];
                }
            }
            __syncthreads();
        }
    }

    if (sp.save_state_idx >= 0 && state_pool != nullptr) {
        float* st_base = state_pool + ((size_t)sp.save_state_idx * Hv + hv) * D * D;
        for (int idx = tid; idx < D * COLS; idx += 128) {
            int r = idx >> 5;
            int c = idx & 31;
            st_base[(size_t)r * D + col_base + c] = sS_f32[idx];
        }
    }
}

class ChunkedDeltaRunner {
public:
    void run(const BlasContext& blas, cudaStream_t stream,
             const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
             const float* g_arr, const float* beta_arr,
             __nv_bfloat16* out, float* state_pool,
             const std::vector<DeltaSegSpec>& segs,
             int Hk, int Hv) {
        if (segs.empty()) return;

        carry_state_.reserve((size_t)Hv * 128 * 128);
        std::vector<ChunkMeta> h_chunks;
        std::vector<SuperSegMeta> h_segs;

        auto flush_super = [&](float* sp_ptr) {
            if (h_chunks.empty()) return;
            int num_ch = (int)h_chunks.size();
            int B_ch = num_ch * Hv;
            ensure_ws(num_ch, Hv);

            d_chunks_.upload(h_chunks.data(), num_ch, stream);
            d_segs_.upload(h_segs.data(), h_segs.size(), stream);

            chunk_delta_prep_kernel<<<dim3(num_ch, Hv), 128, 0, stream>>>(
                Q, K, V, g_arr, beta_arr, d_chunks_.data(),
                q_buf_.data(), q_dec_.data(), k_buf_.data(), k_dec_.data(),
                kb_buf_.data(), kb_dec_.data(), vb_buf_.data(),
                cum_g_.data(), chunk_decay_.data(), num_ch, Hk, Hv);

            float alpha = 1.0f, beta = 0.0f;
            PPLX86_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                blas.handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                64, 64, 128, &alpha,
                k_buf_.data(), CUDA_R_16BF, 128, 64 * 128,
                kb_buf_.data(), CUDA_R_16BF, 128, 64 * 128,
                &beta, ut_raw_.data(), CUDA_R_32F, 64, 64 * 64,
                B_ch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            PPLX86_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                blas.handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                64, 64, 128, &alpha,
                k_buf_.data(), CUDA_R_16BF, 128, 64 * 128,
                q_buf_.data(), CUDA_R_16BF, 128, 64 * 128,
                &beta, intra_raw_.data(), CUDA_R_32F, 64, 64 * 64,
                B_ch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

            chunk_delta_ut_inv_kernel<<<B_ch, 64, 0, stream>>>(
                ut_raw_.data(), intra_raw_.data(), cum_g_.data(),
                ut_inv_.data(), intra_bf_.data(), B_ch);

            PPLX86_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                blas.handle(), CUBLAS_OP_N, CUBLAS_OP_N,
                128, 64, 64, &alpha,
                vb_buf_.data(), CUDA_R_16BF, 128, 64 * 128,
                ut_inv_.data(), CUDA_R_16BF, 64, 64 * 64,
                &beta, new_val_.data(), CUDA_R_16BF, 128, 64 * 128,
                B_ch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            PPLX86_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                blas.handle(), CUBLAS_OP_N, CUBLAS_OP_N,
                128, 64, 64, &alpha,
                kb_dec_.data(), CUDA_R_16BF, 128, 64 * 128,
                ut_inv_.data(), CUDA_R_16BF, 64, 64 * 64,
                &beta, k_cumdec_.data(), CUDA_R_16BF, 128, 64 * 128,
                B_ch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

            constexpr int smem_bytes = 49152;
            if (!smem_attr_set_) {
                PPLX86_CUDA_CHECK(cudaFuncSetAttribute(
                    chunk_delta_scan_mma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
                smem_attr_set_ = true;
            }
            chunk_delta_scan_mma_kernel<<<dim3((int)h_segs.size() * Hv, 4), 128, smem_bytes, stream>>>(
                new_val_.data(), k_cumdec_.data(), q_dec_.data(), k_dec_.data(), intra_bf_.data(),
                chunk_decay_.data(), d_chunks_.data(), d_segs_.data(), out, sp_ptr, Hv);

            h_chunks.clear();
            h_segs.clear();
        };

        for (const auto& s : segs) {
            if (s.len <= 0) continue;
            int total_seg_chunks = (s.len + DELTA_CHUNK_SIZE - 1) / DELTA_CHUNK_SIZE;
            if (total_seg_chunks <= DELTA_MAX_CHUNKS_SUPER) {
                if ((int)h_chunks.size() + total_seg_chunks > DELTA_MAX_CHUNKS_SUPER) {
                    flush_super(state_pool);
                }
                int off = (int)h_chunks.size();
                for (int pos = 0; pos < s.len; pos += DELTA_CHUNK_SIZE) {
                    h_chunks.push_back(ChunkMeta{s.start + pos, std::min(DELTA_CHUNK_SIZE, s.len - pos)});
                }
                h_segs.push_back(SuperSegMeta{off, total_seg_chunks, s.init_state_idx, s.save_state_idx});
            } else {
                flush_super(state_pool);
                int max_slice_toks = DELTA_MAX_CHUNKS_SUPER * DELTA_CHUNK_SIZE;
                bool has_carry = false;
                if (s.init_state_idx >= 0 && state_pool != nullptr) {
                    PPLX86_CUDA_CHECK(cudaMemcpyAsync(
                        carry_state_.data(),
                        state_pool + (size_t)s.init_state_idx * Hv * 128 * 128,
                        (size_t)Hv * 128 * 128 * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream));
                    has_carry = true;
                }
                for (int pos = 0; pos < s.len; pos += max_slice_toks) {
                    int slen = std::min(max_slice_toks, s.len - pos);
                    bool is_last = (pos + slen >= s.len);
                    int nch = (slen + DELTA_CHUNK_SIZE - 1) / DELTA_CHUNK_SIZE;
                    for (int p = 0; p < slen; p += DELTA_CHUNK_SIZE) {
                        h_chunks.push_back(ChunkMeta{s.start + pos + p, std::min(DELTA_CHUNK_SIZE, slen - p)});
                    }
                    int init_i = has_carry ? 0 : -1;
                    int save_i = (!is_last || s.save_state_idx >= 0) ? 0 : -1;
                    h_segs.push_back(SuperSegMeta{0, nch, init_i, save_i});
                    flush_super(carry_state_.data());
                    has_carry = true;
                }
                if (s.save_state_idx >= 0 && state_pool != nullptr) {
                    PPLX86_CUDA_CHECK(cudaMemcpyAsync(
                        state_pool + (size_t)s.save_state_idx * Hv * 128 * 128,
                        carry_state_.data(),
                        (size_t)Hv * 128 * 128 * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
        flush_super(state_pool);
    }

    void free_ws() {
        q_buf_.free(); q_dec_.free(); k_buf_.free(); k_dec_.free();
        kb_buf_.free(); kb_dec_.free(); vb_buf_.free();
        new_val_.free(); k_cumdec_.free();
        ut_raw_.free(); intra_raw_.free(); ut_inv_.free(); intra_bf_.free();
        cum_g_.free(); chunk_decay_.free();
    }

private:
    void ensure_ws(int num_ch, int Hv) {
        size_t B_ch = (size_t)num_ch * Hv;
        size_t sz128 = B_ch * 64 * 128;
        size_t sz64 = B_ch * 64 * 64;
        q_buf_.reserve(sz128);
        q_dec_.reserve(sz128);
        k_buf_.reserve(sz128);
        k_dec_.reserve(sz128);
        kb_buf_.reserve(sz128);
        kb_dec_.reserve(sz128);
        vb_buf_.reserve(sz128);
        new_val_.reserve(sz128);
        k_cumdec_.reserve(sz128);
        ut_raw_.reserve(sz64);
        intra_raw_.reserve(sz64);
        ut_inv_.reserve(sz64);
        intra_bf_.reserve(sz64);
        cum_g_.reserve(B_ch * 64);
        chunk_decay_.reserve(B_ch);
        d_chunks_.reserve(num_ch);
        d_segs_.reserve(num_ch);
    }

    bool smem_attr_set_ = false;
    DeviceBuffer<__nv_bfloat16> q_buf_, q_dec_, k_buf_, k_dec_, kb_buf_, kb_dec_, vb_buf_;
    DeviceBuffer<__nv_bfloat16> new_val_, k_cumdec_, ut_inv_, intra_bf_;
    DeviceBuffer<float> ut_raw_, intra_raw_, cum_g_, chunk_decay_;
    DeviceBuffer<ChunkMeta> d_chunks_;
    DeviceBuffer<SuperSegMeta> d_segs_;
    DeviceBuffer<float> carry_state_;
};

}  // namespace pplx86::kernels
