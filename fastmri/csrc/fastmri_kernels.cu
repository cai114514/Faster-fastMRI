#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

namespace {

__device__ __forceinline__ void unpack_bf16x8(uint4 v, float out[8]) {
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p[i]);
        out[2 * i]     = f.x;
        out[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
    uint4 v;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = __floats2bfloat162_rn(in[2 * i], in[2 * i + 1]);
    }
    return v;
}

// =============================================================================
// 1. Vectorized uint4 (128-bit) NHWC InstanceNorm2d + LeakyReLU (deterministic)
// =============================================================================

__global__ void nhwc_in_lrelu_fwd_stats_kernel(
    const uint4* __restrict__ X,
    float* __restrict__ P_mu,
    float* __restrict__ P_m2,
    float* __restrict__ P_cnt,
    int HW, int C_vec, int chunk_hw, int num_s
) {
    int n = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;

    int R = blockDim.x / C_vec;
    int active_threads = R * C_vec;
    int tid_c = tid % C_vec;
    int tid_r = tid / C_vec;

    int hw_lo = s * chunk_hw;
    int hw_hi = min(hw_lo + chunk_hw, HW);
    int cnt = max(hw_hi - hw_lo, 0);

    const uint4* X_n = X + (size_t)n * HW * C_vec;
    int C_pad = C_vec * 8;

    float x0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float s1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float s2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (tid < active_threads && cnt > 0) {
        unpack_bf16x8(X_n[(size_t)hw_lo * C_vec + tid_c], x0);
        for (int row = hw_lo + tid_r; row < hw_hi; row += R) {
            float x[8];
            unpack_bf16x8(X_n[(size_t)row * C_vec + tid_c], x);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float d = x[k] - x0[k];
                s1[k] += d;
                s2[k] += d * d;
            }
        }
    }

    extern __shared__ float smem[];
    float* sm_s1 = smem;
    float* sm_s2 = smem + 256 * 8;

    if (tid < active_threads) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            sm_s1[tid * 8 + k] = s1[k];
            sm_s2[tid * 8 + k] = s2[k];
        }
    }
    __syncthreads();

    for (int c = tid; c < C_pad; c += blockDim.x) {
        int cv = c >> 3;
        int ck = c & 7;
        float tot1 = 0.f, tot2 = 0.f;
        for (int r = 0; r < R; ++r) {
            int idx = (r * C_vec + cv) * 8 + ck;
            tot1 += sm_s1[idx];
            tot2 += sm_s2[idx];
        }
        float ref0 = 0.f;
        if (cnt > 0) {
            const __nv_bfloat16* x_bf16 = reinterpret_cast<const __nv_bfloat16*>(X_n + (size_t)hw_lo * C_vec);
            ref0 = __bfloat162float(x_bf16[c]);
        }
        float inv_cnt = cnt > 0 ? (1.0f / (float)cnt) : 0.0f;
        float mu = cnt > 0 ? (ref0 + tot1 * inv_cnt) : 0.0f;
        float m2 = cnt > 0 ? fmaxf(tot2 - tot1 * tot1 * inv_cnt, 0.0f) : 0.0f;
        size_t out_off = ((size_t)n * num_s + s) * C_pad + c;
        P_mu[out_off] = mu;
        P_m2[out_off] = m2;
    }
    if (tid == 0) {
        P_cnt[(size_t)n * num_s + s] = (float)cnt;
    }
}

__global__ void nhwc_in_lrelu_fwd_apply_kernel(
    const uint4* __restrict__ X,
    uint4* __restrict__ Y,
    const float* __restrict__ P_mu,
    const float* __restrict__ P_m2,
    const float* __restrict__ P_cnt,
    float* __restrict__ Rstd,
    int HW, int C_vec, int c_real, int chunk_hw, int num_s, float eps, float neg_slope
) {
    int n = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;
    int C_pad = C_vec * 8;

    extern __shared__ float smem[];
    float* sm_mean = smem;
    float* sm_rstd = smem + C_pad;

    float inv_hw = 1.0f / (float)HW;
    for (int c = tid; c < C_pad; c += blockDim.x) {
        float mean = 0.f;
        for (int j = 0; j < num_s; ++j) {
            mean += P_cnt[(size_t)n * num_s + j] * P_mu[((size_t)n * num_s + j) * C_pad + c];
        }
        mean *= inv_hw;
        float var = 0.f;
        for (int j = 0; j < num_s; ++j) {
            float cnt = P_cnt[(size_t)n * num_s + j];
            float diff = P_mu[((size_t)n * num_s + j) * C_pad + c] - mean;
            var += P_m2[((size_t)n * num_s + j) * C_pad + c] + cnt * diff * diff;
        }
        var *= inv_hw;
        float rstd = (c < c_real) ? rsqrtf(fmaxf(var, 0.0f) + eps) : 0.0f;
        sm_mean[c] = mean;
        sm_rstd[c] = rstd;
        if (s == 0) Rstd[(size_t)n * C_pad + c] = rstd;
    }
    __syncthreads();

    int R = blockDim.x / C_vec;
    int active_threads = R * C_vec;
    if (tid >= active_threads) return;

    int tid_c = tid % C_vec;
    int tid_r = tid / C_vec;
    int c_base = tid_c * 8;

    float m_reg[8], r_reg[8];
    bool real_mask[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        m_reg[k] = sm_mean[c_base + k];
        r_reg[k] = sm_rstd[c_base + k];
        real_mask[k] = (c_base + k) < c_real;
    }

    int hw_lo = s * chunk_hw;
    int hw_hi = min(hw_lo + chunk_hw, HW);
    const uint4* X_n = X + (size_t)n * HW * C_vec;
    uint4* Y_n = Y + (size_t)n * HW * C_vec;

    for (int row = hw_lo + tid_r; row < hw_hi; row += R) {
        size_t idx = (size_t)row * C_vec + tid_c;
        float x[8], y[8];
        unpack_bf16x8(X_n[idx], x);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float z = (x[k] - m_reg[k]) * r_reg[k];
            float a = (z > 0.0f) ? z : (z * neg_slope);
            y[k] = real_mask[k] ? a : 0.0f;
        }
        Y_n[idx] = pack_bf16x8(y);
    }
}

__global__ void nhwc_in_lrelu_bwd_reduce_kernel(
    const uint4* __restrict__ Y,
    const uint4* __restrict__ DY,
    float* __restrict__ P_dz,
    float* __restrict__ P_dzz,
    int HW, int C_vec, int chunk_hw, int num_s, float neg_slope, float inv_neg_slope
) {
    int n = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;

    int R = blockDim.x / C_vec;
    int active_threads = R * C_vec;
    int tid_c = tid % C_vec;
    int tid_r = tid / C_vec;

    int hw_lo = s * chunk_hw;
    int hw_hi = min(hw_lo + chunk_hw, HW);
    const uint4* Y_n = Y + (size_t)n * HW * C_vec;
    const uint4* DY_n = DY + (size_t)n * HW * C_vec;
    int C_pad = C_vec * 8;

    float sdz[8]  = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float sdzz[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (tid < active_threads) {
        for (int row = hw_lo + tid_r; row < hw_hi; row += R) {
            size_t idx = (size_t)row * C_vec + tid_c;
            float y[8], dy[8];
            unpack_bf16x8(Y_n[idx], y);
            unpack_bf16x8(DY_n[idx], dy);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                bool pos = y[k] > 0.0f;
                float z = pos ? y[k] : (y[k] * inv_neg_slope);
                float dz = pos ? dy[k] : (dy[k] * neg_slope);
                sdz[k] += dz;
                sdzz[k] += dz * z;
            }
        }
    }

    extern __shared__ float smem[];
    float* sm_dz = smem;
    float* sm_dzz = smem + 256 * 8;
    if (tid < active_threads) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            sm_dz[tid * 8 + k] = sdz[k];
            sm_dzz[tid * 8 + k] = sdzz[k];
        }
    }
    __syncthreads();

    for (int c = tid; c < C_pad; c += blockDim.x) {
        int cv = c >> 3;
        int ck = c & 7;
        float t1 = 0.f, t2 = 0.f;
        for (int r = 0; r < R; ++r) {
            int idx = (r * C_vec + cv) * 8 + ck;
            t1 += sm_dz[idx];
            t2 += sm_dzz[idx];
        }
        size_t out_off = ((size_t)n * num_s + s) * C_pad + c;
        P_dz[out_off] = t1;
        P_dzz[out_off] = t2;
    }
}

__global__ void nhwc_in_lrelu_bwd_apply_kernel(
    const uint4* __restrict__ Y,
    const uint4* __restrict__ DY,
    const float* __restrict__ P_dz,
    const float* __restrict__ P_dzz,
    const float* __restrict__ Rstd,
    uint4* __restrict__ DX,
    int HW, int C_vec, int c_real, int chunk_hw, int num_s, float neg_slope, float inv_neg_slope
) {
    int n = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;
    int C_pad = C_vec * 8;

    extern __shared__ float smem[];
    float* sm_dmean = smem;
    float* sm_ddot  = smem + C_pad;
    float* sm_rstd  = smem + 2 * C_pad;

    float inv_hw = 1.0f / (float)HW;
    for (int c = tid; c < C_pad; c += blockDim.x) {
        float t1 = 0.f, t2 = 0.f;
        for (int j = 0; j < num_s; ++j) {
            size_t off = ((size_t)n * num_s + j) * C_pad + c;
            t1 += P_dz[off];
            t2 += P_dzz[off];
        }
        sm_dmean[c] = t1 * inv_hw;
        sm_ddot[c]  = t2 * inv_hw;
        sm_rstd[c]  = (c < c_real) ? Rstd[(size_t)n * C_pad + c] : 0.0f;
    }
    __syncthreads();

    int R = blockDim.x / C_vec;
    int active_threads = R * C_vec;
    if (tid >= active_threads) return;

    int tid_c = tid % C_vec;
    int tid_r = tid / C_vec;
    int c_base = tid_c * 8;

    float dm[8], dd[8], rs[8];
    bool real_mask[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        dm[k] = sm_dmean[c_base + k];
        dd[k] = sm_ddot[c_base + k];
        rs[k] = sm_rstd[c_base + k];
        real_mask[k] = (c_base + k) < c_real;
    }

    int hw_lo = s * chunk_hw;
    int hw_hi = min(hw_lo + chunk_hw, HW);
    const uint4* Y_n = Y + (size_t)n * HW * C_vec;
    const uint4* DY_n = DY + (size_t)n * HW * C_vec;
    uint4* DX_n = DX + (size_t)n * HW * C_vec;

    for (int row = hw_lo + tid_r; row < hw_hi; row += R) {
        size_t idx = (size_t)row * C_vec + tid_c;
        float y[8], dy[8], dx[8];
        unpack_bf16x8(Y_n[idx], y);
        unpack_bf16x8(DY_n[idx], dy);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            bool pos = y[k] > 0.0f;
            float z = pos ? y[k] : (y[k] * inv_neg_slope);
            float dz = pos ? dy[k] : (dy[k] * neg_slope);
            float val = rs[k] * (dz - dm[k] - z * dd[k]);
            dx[k] = real_mask[k] ? val : 0.0f;
        }
        DX_n[idx] = pack_bf16x8(dx);
    }
}

// =============================================================================
// 2. Vectorized NHWC 1x1 Conv (C_pad -> 2) with split-K deterministic wgrad
// =============================================================================

__global__ void nhwc_conv1x1_out2_fwd_kernel(
    const uint4* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ B,
    __nv_bfloat162* __restrict__ Y,
    int NHW, int C_vec
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= NHW) return;
    const uint4* xp = X + (size_t)p * C_vec;
    int C_pad = C_vec * 8;
    float y0 = B[0], y1 = B[1];
    for (int cv = 0; cv < C_vec; ++cv) {
        float x[8];
        unpack_bf16x8(xp[cv], x);
        int cb = cv * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            y0 = fmaf(x[k], W[cb + k], y0);
            y1 = fmaf(x[k], W[C_pad + cb + k], y1);
        }
    }
    Y[p] = __floats2bfloat162_rn(y0, y1);
}

__global__ void nhwc_conv1x1_out2_bwd_kernel(
    const uint4* __restrict__ X,
    const float* __restrict__ W,
    const __nv_bfloat162* __restrict__ DY,
    uint4* __restrict__ DX,
    float* __restrict__ PW,
    float* __restrict__ PB,
    int NHW, int C_vec, int chunk_p
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int C_pad = C_vec * 8;

    float w0[24], w1[24], dw0[24], dw1[24];
    #pragma unroll
    for (int c = 0; c < 24; ++c) {
        w0[c] = (c < C_pad) ? W[c] : 0.f;
        w1[c] = (c < C_pad) ? W[C_pad + c] : 0.f;
        dw0[c] = 0.f;
        dw1[c] = 0.f;
    }
    float db0 = 0.f, db1 = 0.f;

    int p_lo = bid * chunk_p;
    int p_hi = min(p_lo + chunk_p, NHW);

    for (int p = p_lo + tid; p < p_hi; p += blockDim.x) {
        float2 dy = __bfloat1622float2(DY[p]);
        db0 += dy.x;
        db1 += dy.y;
        const uint4* xp = X + (size_t)p * C_vec;
        uint4* dxp = DX + (size_t)p * C_vec;
        for (int cv = 0; cv < C_vec; ++cv) {
            float x[8], dx[8];
            unpack_bf16x8(xp[cv], x);
            int cb = cv * 8;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int c = cb + k;
                dx[k] = fmaf(dy.x, w0[c], dy.y * w1[c]);
                dw0[c] = fmaf(dy.x, x[k], dw0[c]);
                dw1[c] = fmaf(dy.y, x[k], dw1[c]);
            }
            dxp[cv] = pack_bf16x8(dx);
        }
    }

    extern __shared__ float smem[];
    int lane = tid & 31;
    int warp = tid >> 5;
    int num_warps = blockDim.x >> 5;
    int stride = 2 * C_pad + 2;

    for (int offset = 16; offset > 0; offset >>= 1) {
        db0 += __shfl_down_sync(0xffffffff, db0, offset);
        db1 += __shfl_down_sync(0xffffffff, db1, offset);
        for (int c = 0; c < C_pad; ++c) {
            dw0[c] += __shfl_down_sync(0xffffffff, dw0[c], offset);
            dw1[c] += __shfl_down_sync(0xffffffff, dw1[c], offset);
        }
    }
    if (lane == 0) {
        float* row = smem + warp * stride;
        for (int c = 0; c < C_pad; ++c) {
            row[c] = dw0[c];
            row[C_pad + c] = dw1[c];
        }
        row[2 * C_pad]     = db0;
        row[2 * C_pad + 1] = db1;
    }
    __syncthreads();

    if (tid < stride) {
        float tot = 0.f;
        for (int w = 0; w < num_warps; ++w) tot += smem[w * stride + tid];
        if (tid < 2 * C_pad) PW[(size_t)bid * (2 * C_pad) + tid] = tot;
        else PB[(size_t)bid * 2 + (tid - 2 * C_pad)] = tot;
    }
}

// =============================================================================
// 3. Vectorized uint4 NHWC AvgPool2x2 & CatPad
// =============================================================================

__global__ void nhwc_avgpool2x2_fwd_kernel(
    const uint4* __restrict__ X, uint4* __restrict__ Y,
    int N, int H_in, int W_in, int H_out, int W_out, int C_vec
) {
    size_t total = (size_t)N * H_out * W_out * C_vec;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int cv = idx % C_vec;
    size_t tmp = idx / C_vec;
    int wo = tmp % W_out;
    tmp /= W_out;
    int ho = tmp % H_out;
    int n  = tmp / H_out;

    size_t r0 = ((size_t)n * H_in + ho * 2) * W_in;
    size_t r1 = r0 + W_in;
    int wi = wo * 2;

    float a[8], b[8], c[8], d[8], out[8];
    unpack_bf16x8(X[(r0 + wi) * C_vec + cv], a);
    unpack_bf16x8(X[(r0 + wi + 1) * C_vec + cv], b);
    unpack_bf16x8(X[(r1 + wi) * C_vec + cv], c);
    unpack_bf16x8(X[(r1 + wi + 1) * C_vec + cv], d);
    #pragma unroll
    for (int k = 0; k < 8; ++k) out[k] = 0.25f * (a[k] + b[k] + c[k] + d[k]);
    Y[idx] = pack_bf16x8(out);
}

__global__ void nhwc_avgpool2x2_bwd_kernel(
    const uint4* __restrict__ DY, uint4* __restrict__ DX,
    int N, int H_in, int W_in, int H_out, int W_out, int C_vec
) {
    size_t total = (size_t)N * H_out * W_out * C_vec;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int cv = idx % C_vec;
    size_t tmp = idx / C_vec;
    int wo = tmp % W_out;
    tmp /= W_out;
    int ho = tmp % H_out;
    int n  = tmp / H_out;

    float v[8];
    unpack_bf16x8(DY[idx], v);
    #pragma unroll
    for (int k = 0; k < 8; ++k) v[k] *= 0.25f;
    uint4 pv = pack_bf16x8(v);

    size_t r0 = ((size_t)n * H_in + ho * 2) * W_in;
    size_t r1 = r0 + W_in;
    int wi = wo * 2;
    DX[(r0 + wi) * C_vec + cv]     = pv;
    DX[(r0 + wi + 1) * C_vec + cv] = pv;
    DX[(r1 + wi) * C_vec + cv]     = pv;
    DX[(r1 + wi + 1) * C_vec + cv] = pv;
}

__global__ void nhwc_cat_pad_aligned_fwd_kernel(
    const uint4* __restrict__ A, const uint4* __restrict__ B, uint4* __restrict__ O,
    int NHW, int CA_vec, int CB_vec, int CO_vec
) {
    size_t total = (size_t)NHW * CO_vec;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int cv = idx % CO_vec;
    size_t p = idx / CO_vec;
    O[idx] = (cv < CA_vec) ? A[p * CA_vec + cv] : B[p * CB_vec + (cv - CA_vec)];
}

__global__ void nhwc_cat_pad_aligned_bwd_kernel(
    const uint4* __restrict__ DO, uint4* __restrict__ DA, uint4* __restrict__ DB,
    int NHW, int CA_vec, int CB_vec, int CO_vec
) {
    size_t total = (size_t)NHW * CO_vec;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int cv = idx % CO_vec;
    size_t p = idx / CO_vec;
    uint4 val = DO[idx];
    if (cv < CA_vec) DA[p * CA_vec + cv] = val;
    else DB[p * CB_vec + (cv - CA_vec)] = val;
}

__global__ void nhwc_cat_pad_bf16x2_fwd_kernel(
    const __nv_bfloat162* __restrict__ A, const __nv_bfloat162* __restrict__ B, __nv_bfloat162* __restrict__ O,
    int NHW, int CA_p2, int CB_p2, int CO_p2, int CA_r2, int CB_r2
) {
    size_t total = (size_t)NHW * CO_p2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = idx % CO_p2;
    size_t p = idx / CO_p2;
    if (c < CA_r2) O[idx] = A[p * CA_p2 + c];
    else if (c < CA_r2 + CB_r2) O[idx] = B[p * CB_p2 + (c - CA_r2)];
    else O[idx] = __floats2bfloat162_rn(0.0f, 0.0f);
}

__global__ void nhwc_cat_pad_bf16x2_bwd_kernel(
    const __nv_bfloat162* __restrict__ DO, __nv_bfloat162* __restrict__ DA, __nv_bfloat162* __restrict__ DB,
    int NHW, int CA_p2, int CB_p2, int CO_p2, int CA_r2, int CB_r2
) {
    int max_p2 = max(CA_p2, CB_p2);
    size_t total = (size_t)NHW * max_p2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = idx % max_p2;
    size_t p = idx / max_p2;
    __nv_bfloat162 zero2 = __floats2bfloat162_rn(0.0f, 0.0f);
    if (c < CA_p2) DA[p * CA_p2 + c] = (c < CA_r2) ? DO[p * CO_p2 + c] : zero2;
    if (c < CB_p2) DB[p * CB_p2 + c] = (c < CB_r2) ? DO[p * CO_p2 + (c + CA_r2)] : zero2;
}

// =============================================================================
// 4. Round 4B: Fused K-space, Sensitivity, NormUnet & DC Update kernels
// =============================================================================

// 4.1 Fused sens_reduce + NormUnet.norm + cast_bf16 + pad8
// img_c, sens_c: [B, C, HW] float2 (complex64)
// Outputs: x_in [B, HW] uint4 (bf16x8, ch0=norm_re, ch1=norm_im, ch2..7=0),
//          red_c [B, HW] float2, mean [B, 2], std [B, 2]
__global__ void sens_reduce_stats_kernel(
    const float2* __restrict__ img_c,
    const float2* __restrict__ sens_c,
    float2* __restrict__ red_c,
    float* __restrict__ P_mu,   // [B, num_s, 2]
    float* __restrict__ P_m2,   // [B, num_s, 2]
    float* __restrict__ P_cnt,  // [B, num_s]
    int C, int HW, int chunk_hw, int num_s
) {
    int b = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;

    int hw_lo = s * chunk_hw;
    int hw_hi = min(hw_lo + chunk_hw, HW);
    int cnt = max(hw_hi - hw_lo, 0);

    size_t b_coil_base = (size_t)b * C * HW;
    float2* red_b = red_c + (size_t)b * HW;

    // First compute pixel hw_lo to use as shift reference (on thread 0, broadcast via smem)
    __shared__ float sm_ref[2];
    if (tid == 0) {
        if (cnt > 0) {
            float rr = 0.f, ri = 0.f;
            for (int c = 0; c < C; ++c) {
                float2 iv = img_c[b_coil_base + (size_t)c * HW + hw_lo];
                float2 sv = sens_c[b_coil_base + (size_t)c * HW + hw_lo];
                rr = fmaf(iv.x, sv.x, fmaf(iv.y, sv.y, rr));
                ri = fmaf(iv.y, sv.x, fmaf(-iv.x, sv.y, ri));
            }
            sm_ref[0] = rr;
            sm_ref[1] = ri;
        } else {
            sm_ref[0] = 0.f;
            sm_ref[1] = 0.f;
        }
    }
    __syncthreads();
    float ref0 = sm_ref[0], ref1 = sm_ref[1];

    float s1_0 = 0.f, s2_0 = 0.f, s1_1 = 0.f, s2_1 = 0.f;
    for (int p = hw_lo + tid; p < hw_hi; p += blockDim.x) {
        float rr = 0.f, ri = 0.f;
        for (int c = 0; c < C; ++c) {
            size_t off = b_coil_base + (size_t)c * HW + p;
            float2 iv = img_c[off];
            float2 sv = sens_c[off];
            rr = fmaf(iv.x, sv.x, fmaf(iv.y, sv.y, rr));
            ri = fmaf(iv.y, sv.x, fmaf(-iv.x, sv.y, ri));
        }
        red_b[p] = make_float2(rr, ri);
        float d0 = rr - ref0;
        float d1 = ri - ref1;
        s1_0 += d0; s2_0 += d0 * d0;
        s1_1 += d1; s2_1 += d1 * d1;
    }

    // Warp + block deterministic reduction
    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = blockDim.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        s1_0 += __shfl_down_sync(0xffffffff, s1_0, off);
        s2_0 += __shfl_down_sync(0xffffffff, s2_0, off);
        s1_1 += __shfl_down_sync(0xffffffff, s1_1, off);
        s2_1 += __shfl_down_sync(0xffffffff, s2_1, off);
    }
    __shared__ float sm_red[8 * 4];
    if (lane == 0) {
        sm_red[warp * 4 + 0] = s1_0;
        sm_red[warp * 4 + 1] = s2_0;
        sm_red[warp * 4 + 2] = s1_1;
        sm_red[warp * 4 + 3] = s2_1;
    }
    __syncthreads();
    if (tid == 0) {
        float t10 = 0.f, t20 = 0.f, t11 = 0.f, t21 = 0.f;
        for (int w = 0; w < nwarps; ++w) {
            t10 += sm_red[w * 4 + 0];
            t20 += sm_red[w * 4 + 1];
            t11 += sm_red[w * 4 + 2];
            t21 += sm_red[w * 4 + 3];
        }
        float inv_c = cnt > 0 ? (1.0f / (float)cnt) : 0.f;
        size_t o = ((size_t)b * num_s + s) * 2;
        P_mu[o + 0] = cnt > 0 ? (ref0 + t10 * inv_c) : 0.f;
        P_m2[o + 0] = cnt > 0 ? fmaxf(t20 - t10 * t10 * inv_c, 0.f) : 0.f;
        P_mu[o + 1] = cnt > 0 ? (ref1 + t11 * inv_c) : 0.f;
        P_m2[o + 1] = cnt > 0 ? fmaxf(t21 - t11 * t11 * inv_c, 0.f) : 0.f;
        P_cnt[(size_t)b * num_s + s] = (float)cnt;
    }
}

__global__ void norm_pad8_apply_kernel(
    const float2* __restrict__ red_c,
    const float* __restrict__ P_mu,
    const float* __restrict__ P_m2,
    const float* __restrict__ P_cnt,
    uint4* __restrict__ x_in,   // [B, HW] uint4 (bf16x8)
    float* __restrict__ Mean,   // [B, 2]
    float* __restrict__ Std,    // [B, 2]
    int HW, int chunk_hw, int num_s
) {
    int b = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;

    __shared__ float sm_m[2];
    __shared__ float sm_inv_s[2];
    if (tid < 2) {
        int c = tid;
        float inv_hw = 1.0f / (float)HW;
        float inv_hw_m1 = 1.0f / (float)(HW - 1);
        float mu = 0.f;
        for (int j = 0; j < num_s; ++j) {
            mu += P_cnt[(size_t)b * num_s + j] * P_mu[((size_t)b * num_s + j) * 2 + c];
        }
        mu *= inv_hw;
        float m2 = 0.f;
        for (int j = 0; j < num_s; ++j) {
            float cnt = P_cnt[(size_t)b * num_s + j];
            float diff = P_mu[((size_t)b * num_s + j) * 2 + c] - mu;
            m2 += P_m2[((size_t)b * num_s + j) * 2 + c] + cnt * diff * diff;
        }
        float st = sqrtf(fmaxf(m2 * inv_hw_m1, 0.f));
        sm_m[c] = mu;
        sm_inv_s[c] = 1.0f / st;
        if (s == 0) {
            Mean[(size_t)b * 2 + c] = mu;
            Std[(size_t)b * 2 + c] = st;
        }
    }
    __syncthreads();

    float m0 = sm_m[0], m1 = sm_m[1];
    float is0 = sm_inv_s[0], is1 = sm_inv_s[1];

    int hw_lo = s * chunk_hw;
    int hw_hi = min(hw_lo + chunk_hw, HW);
    const float2* red_b = red_c + (size_t)b * HW;
    uint4* x_b = x_in + (size_t)b * HW;

    for (int p = hw_lo + tid; p < hw_hi; p += blockDim.x) {
        float2 rv = red_b[p];
        float vals[8] = {(rv.x - m0) * is0, (rv.y - m1) * is1, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        x_b[p] = pack_bf16x8(vals);
    }
}

__global__ void sens_reduce_norm_bwd_reduce_kernel(
    const float2* __restrict__ red_c,
    const uint4* __restrict__ dx_in,
    const float* __restrict__ Mean,
    const float* __restrict__ Std,
    float* __restrict__ P_s,    // [B, num_s, 4]: sum_dx0, sum_dxz0, sum_dx1, sum_dxz1
    int HW, int chunk_hw, int num_s
) {
    int b = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;

    float m0 = Mean[(size_t)b * 2 + 0], m1 = Mean[(size_t)b * 2 + 1];
    float is0 = 1.0f / Std[(size_t)b * 2 + 0], is1 = 1.0f / Std[(size_t)b * 2 + 1];

    int hw_lo = s * chunk_hw;
    int hw_hi = min(hw_lo + chunk_hw, HW);
    const float2* red_b = red_c + (size_t)b * HW;
    const __nv_bfloat162* dx_b = reinterpret_cast<const __nv_bfloat162*>(dx_in + (size_t)b * HW);

    float sdx0 = 0.f, sdxz0 = 0.f, sdx1 = 0.f, sdxz1 = 0.f;
    for (int p = hw_lo + tid; p < hw_hi; p += blockDim.x) {
        float2 rv = red_b[p];
        // dx_in has 8 bf16 = 4 bfloat162 per pixel; first bfloat162 is (ch0, ch1)!
        float2 dx = __bfloat1622float2(dx_b[(size_t)p * 4]);
        float z0 = (rv.x - m0) * is0;
        float z1 = (rv.y - m1) * is1;
        sdx0  += dx.x;
        sdxz0 += dx.x * z0;
        sdx1  += dx.y;
        sdxz1 += dx.y * z1;
    }

    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = blockDim.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        sdx0  += __shfl_down_sync(0xffffffff, sdx0, off);
        sdxz0 += __shfl_down_sync(0xffffffff, sdxz0, off);
        sdx1  += __shfl_down_sync(0xffffffff, sdx1, off);
        sdxz1 += __shfl_down_sync(0xffffffff, sdxz1, off);
    }
    __shared__ float sm[8 * 4];
    if (lane == 0) {
        sm[warp * 4 + 0] = sdx0;
        sm[warp * 4 + 1] = sdxz0;
        sm[warp * 4 + 2] = sdx1;
        sm[warp * 4 + 3] = sdxz1;
    }
    __syncthreads();
    if (tid < 4) {
        float tot = 0.f;
        for (int w = 0; w < nwarps; ++w) tot += sm[w * 4 + tid];
        P_s[((size_t)b * num_s + s) * 4 + tid] = tot;
    }
}

__global__ void sens_reduce_norm_bwd_apply_kernel(
    const float2* __restrict__ img_c,
    const float2* __restrict__ sens_c,
    const float2* __restrict__ red_c,
    const uint4* __restrict__ dx_in,
    const float* __restrict__ Mean,
    const float* __restrict__ Std,
    const float* __restrict__ d_mean,  // [B, 2]
    const float* __restrict__ d_std,   // [B, 2]
    const float* __restrict__ P_s,     // [B, num_s, 4]
    float2* __restrict__ d_img_c,
    float2* __restrict__ d_sens_c,
    int C, int HW, int chunk_hw, int num_s
) {
    int b = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;

    __shared__ float sm_c[4]; // [0]: mean_dx0_term, [1]: z_coeff0, [2]: mean_dx1_term, [3]: z_coeff1
    __shared__ float sm_ms[4]; // m0, is0, m1, is1
    if (tid < 2) {
        int c = tid;
        float sdx = 0.f, sdxz = 0.f;
        for (int j = 0; j < num_s; ++j) {
            sdx  += P_s[((size_t)b * num_s + j) * 4 + c * 2 + 0];
            sdxz += P_s[((size_t)b * num_s + j) * 4 + c * 2 + 1];
        }
        float m = Mean[(size_t)b * 2 + c];
        float is = 1.0f / Std[(size_t)b * 2 + c];
        float dm = d_mean[(size_t)b * 2 + c];
        float ds = d_std[(size_t)b * 2 + c];
        float inv_hw = 1.0f / (float)HW;
        float inv_hw_m1 = 1.0f / (float)(HW - 1);
        // d_red = dx * is + (dm - sdx * is) * inv_hw + (ds - sdxz * is) * inv_hw_m1 * z
        sm_c[c * 2 + 0] = (dm - sdx * is) * inv_hw;
        sm_c[c * 2 + 1] = (ds - sdxz * is) * inv_hw_m1;
        sm_ms[c * 2 + 0] = m;
        sm_ms[c * 2 + 1] = is;
    }
    __syncthreads();

    float c0 = sm_c[0], zc0 = sm_c[1], c1 = sm_c[2], zc1 = sm_c[3];
    float m0 = sm_ms[0], is0 = sm_ms[1], m1 = sm_ms[2], is1 = sm_ms[3];

    int hw_lo = s * chunk_hw;
    int hw_hi = min(hw_lo + chunk_hw, HW);
    size_t b_coil_base = (size_t)b * C * HW;
    const float2* red_b = red_c + (size_t)b * HW;
    const __nv_bfloat162* dx_b = reinterpret_cast<const __nv_bfloat162*>(dx_in + (size_t)b * HW);

    for (int p = hw_lo + tid; p < hw_hi; p += blockDim.x) {
        float2 rv = red_b[p];
        float2 dx = __bfloat1622float2(dx_b[(size_t)p * 4]);
        float z0 = (rv.x - m0) * is0;
        float z1 = (rv.y - m1) * is1;
        float dr_re = fmaf(dx.x, is0, fmaf(zc0, z0, c0));
        float dr_im = fmaf(dx.y, is1, fmaf(zc1, z1, c1));

        for (int c = 0; c < C; ++c) {
            size_t off = b_coil_base + (size_t)c * HW + p;
            float2 iv = img_c[off];
            float2 sv = sens_c[off];
            // d_img = d_red * sens
            d_img_c[off] = make_float2(
                dr_re * sv.x - dr_im * sv.y,
                dr_re * sv.y + dr_im * sv.x
            );
            // d_sens = conj(d_red) * img
            d_sens_c[off] = make_float2(
                dr_re * iv.x + dr_im * iv.y,
                dr_re * iv.y - dr_im * iv.x
            );
        }
    }
}

// 4.2 Fused NormUnet.unnorm + sens_expand: (x_out * std + mean) * sens_c
__global__ void unnorm_sens_expand_fwd_kernel(
    const __nv_bfloat162* __restrict__ x_out,  // [B, HW] bfloat162 (NHWC C=2)
    const float* __restrict__ Mean,            // [B, 2]
    const float* __restrict__ Std,             // [B, 2]
    const float2* __restrict__ sens_c,         // [B, C, HW]
    float2* __restrict__ exp_c,                // [B, C, HW]
    int B, int C, int HW
) {
    size_t total = (size_t)B * HW;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx / HW;
    int p = idx % HW;

    float2 xo = __bfloat1622float2(x_out[idx]);
    float u_re = fmaf(xo.x, Std[b * 2 + 0], Mean[b * 2 + 0]);
    float u_im = fmaf(xo.y, Std[b * 2 + 1], Mean[b * 2 + 1]);

    size_t b_coil_base = (size_t)b * C * HW;
    for (int c = 0; c < C; ++c) {
        size_t off = b_coil_base + (size_t)c * HW + p;
        float2 sv = sens_c[off];
        exp_c[off] = make_float2(
            u_re * sv.x - u_im * sv.y,
            u_re * sv.y + u_im * sv.x
        );
    }
}

__global__ void unnorm_sens_expand_bwd_kernel(
    const __nv_bfloat162* __restrict__ x_out,
    const float* __restrict__ Mean,
    const float* __restrict__ Std,
    const float2* __restrict__ sens_c,
    const float2* __restrict__ d_exp_c,
    __nv_bfloat162* __restrict__ d_x_out,
    float2* __restrict__ d_sens_c,
    float* __restrict__ P_ms,   // [B, num_s, 4]: d_mean0, d_std0, d_mean1, d_std1
    int C, int HW, int chunk_hw, int num_s
) {
    int b = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;

    float m0 = Mean[b * 2 + 0], m1 = Mean[b * 2 + 1];
    float st0 = Std[b * 2 + 0], st1 = Std[b * 2 + 1];

    int hw_lo = s * chunk_hw;
    int hw_hi = min(hw_lo + chunk_hw, HW);
    size_t b_coil_base = (size_t)b * C * HW;
    size_t b_pix_base  = (size_t)b * HW;

    float dm0 = 0.f, ds0 = 0.f, dm1 = 0.f, ds1 = 0.f;
    for (int p = hw_lo + tid; p < hw_hi; p += blockDim.x) {
        float2 xo = __bfloat1622float2(x_out[b_pix_base + p]);
        float u_re = fmaf(xo.x, st0, m0);
        float u_im = fmaf(xo.y, st1, m1);

        float du_re = 0.f, du_im = 0.f;
        for (int c = 0; c < C; ++c) {
            size_t off = b_coil_base + (size_t)c * HW + p;
            float2 sv = sens_c[off];
            float2 de = d_exp_c[off];
            // d_u = sum_c d_exp * conj(sens)
            du_re = fmaf(de.x, sv.x, fmaf(de.y, sv.y, du_re));
            du_im = fmaf(de.y, sv.x, fmaf(-de.x, sv.y, du_im));
            // d_sens = d_exp * conj(u)
            d_sens_c[off] = make_float2(
                de.x * u_re + de.y * u_im,
                de.y * u_re - de.x * u_im
            );
        }
        d_x_out[b_pix_base + p] = __floats2bfloat162_rn(du_re * st0, du_im * st1);
        dm0 += du_re;
        ds0 += du_re * xo.x;
        dm1 += du_im;
        ds1 += du_im * xo.y;
    }

    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = blockDim.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        dm0 += __shfl_down_sync(0xffffffff, dm0, off);
        ds0 += __shfl_down_sync(0xffffffff, ds0, off);
        dm1 += __shfl_down_sync(0xffffffff, dm1, off);
        ds1 += __shfl_down_sync(0xffffffff, ds1, off);
    }
    __shared__ float sm[8 * 4];
    if (lane == 0) {
        sm[warp * 4 + 0] = dm0;
        sm[warp * 4 + 1] = ds0;
        sm[warp * 4 + 2] = dm1;
        sm[warp * 4 + 3] = ds1;
    }
    __syncthreads();
    if (tid < 4) {
        float tot = 0.f;
        for (int w = 0; w < nwarps; ++w) tot += sm[w * 4 + tid];
        P_ms[((size_t)b * num_s + s) * 4 + tid] = tot;
    }
}

// 4.3 Fused DC update: out = cur - (cur - ref) * (mask_u * dc_w) - mod
__global__ void dc_update_fwd_kernel(
    const float2* __restrict__ cur,
    const float2* __restrict__ ref,
    const float2* __restrict__ mod,
    const float* __restrict__ mask_u,  // [B, W]
    const float* __restrict__ dc_w,    // [1]
    float2* __restrict__ out,
    int B, int C, int H, int W
) {
    size_t total = (size_t)B * C * H * W;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int w = idx % W;
    int b = idx / ((size_t)C * H * W);
    float mw = mask_u[(size_t)b * W + w] * dc_w[0];

    float2 cv = cur[idx];
    float2 rv = ref[idx];
    float2 mv = mod[idx];
    out[idx] = make_float2(
        cv.x - (cv.x - rv.x) * mw - mv.x,
        cv.y - (cv.y - rv.y) * mw - mv.y
    );
}

__global__ void dc_update_bwd_kernel(
    const float2* __restrict__ cur,
    const float2* __restrict__ ref,
    const float2* __restrict__ d_out,
    const float* __restrict__ mask_u,  // [B, W]
    const float* __restrict__ dc_w,    // [1]
    float2* __restrict__ d_cur,
    float2* __restrict__ d_mod,
    float* __restrict__ P_dw,          // [num_blocks]
    int B, int C, int H, int W, size_t chunk
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    size_t total = (size_t)B * C * H * W;
    size_t lo = (size_t)bid * chunk;
    size_t hi = min(lo + chunk, total);
    size_t chw = (size_t)C * H * W;

    float w_val = dc_w[0];
    float acc_dw = 0.f;

    for (size_t idx = lo + tid; idx < hi; idx += blockDim.x) {
        int w = idx % W;
        int b = idx / chw;
        float m = mask_u[(size_t)b * W + w];
        float one_m_mw = 1.0f - m * w_val;

        float2 dout = d_out[idx];
        d_cur[idx] = make_float2(dout.x * one_m_mw, dout.y * one_m_mw);
        d_mod[idx] = make_float2(-dout.x, -dout.y);
        if (m != 0.0f) {
            float2 cv = cur[idx];
            float2 rv = ref[idx];
            acc_dw -= m * (dout.x * (cv.x - rv.x) + dout.y * (cv.y - rv.y));
        }
    }

    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = blockDim.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        acc_dw += __shfl_down_sync(0xffffffff, acc_dw, off);
    }
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = acc_dw;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        for (int w = 0; w < nwarps; ++w) tot += sm[w];
        P_dw[bid] = tot;
    }
}

// 4.4 Fused sens_net norm_pad8 (no sens_reduce, just complex64 -> norm + bf16 + pad8)
__global__ void complex_norm_stats_kernel(
    const float2* __restrict__ x_c,
    float* __restrict__ P_mu,
    float* __restrict__ P_m2,
    float* __restrict__ P_cnt,
    int HW, int chunk_hw, int num_s
) {
    int n = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;
    int hw_lo = s * chunk_hw;
    int hw_hi = min(hw_lo + chunk_hw, HW);
    int cnt = max(hw_hi - hw_lo, 0);
    const float2* xn = x_c + (size_t)n * HW;

    float2 ref = (cnt > 0) ? xn[hw_lo] : make_float2(0.f, 0.f);
    float s1_0 = 0.f, s2_0 = 0.f, s1_1 = 0.f, s2_1 = 0.f;
    for (int p = hw_lo + tid; p < hw_hi; p += blockDim.x) {
        float2 v = xn[p];
        float d0 = v.x - ref.x;
        float d1 = v.y - ref.y;
        s1_0 += d0; s2_0 += d0 * d0;
        s1_1 += d1; s2_1 += d1 * d1;
    }
    int lane = tid & 31, warp = tid >> 5, nwarps = blockDim.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        s1_0 += __shfl_down_sync(0xffffffff, s1_0, off);
        s2_0 += __shfl_down_sync(0xffffffff, s2_0, off);
        s1_1 += __shfl_down_sync(0xffffffff, s1_1, off);
        s2_1 += __shfl_down_sync(0xffffffff, s2_1, off);
    }
    __shared__ float sm[8 * 4];
    if (lane == 0) {
        sm[warp * 4 + 0] = s1_0; sm[warp * 4 + 1] = s2_0;
        sm[warp * 4 + 2] = s1_1; sm[warp * 4 + 3] = s2_1;
    }
    __syncthreads();
    if (tid == 0) {
        float t10 = 0.f, t20 = 0.f, t11 = 0.f, t21 = 0.f;
        for (int w = 0; w < nwarps; ++w) {
            t10 += sm[w * 4 + 0]; t20 += sm[w * 4 + 1];
            t11 += sm[w * 4 + 2]; t21 += sm[w * 4 + 3];
        }
        float inv_c = cnt > 0 ? (1.0f / (float)cnt) : 0.f;
        size_t o = ((size_t)n * num_s + s) * 2;
        P_mu[o + 0] = cnt > 0 ? (ref.x + t10 * inv_c) : 0.f;
        P_m2[o + 0] = cnt > 0 ? fmaxf(t20 - t10 * t10 * inv_c, 0.f) : 0.f;
        P_mu[o + 1] = cnt > 0 ? (ref.y + t11 * inv_c) : 0.f;
        P_m2[o + 1] = cnt > 0 ? fmaxf(t21 - t11 * t11 * inv_c, 0.f) : 0.f;
        P_cnt[(size_t)n * num_s + s] = (float)cnt;
    }
}

// 4.5 Fused sens_net unnorm + RSS division:
// x_out: [B*C, HW] bfloat162, Mean/Std: [B*C, 2] -> sens_c: [B, C, HW] float2
__global__ void sens_unnorm_rss_div_fwd_kernel(
    const __nv_bfloat162* __restrict__ x_out,
    const float* __restrict__ Mean,
    const float* __restrict__ Std,
    float2* __restrict__ sens_c,
    float* __restrict__ inv_rss_out,  // [B, HW]
    int B, int C, int HW
) {
    size_t total = (size_t)B * HW;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx / HW;
    int p = idx % HW;

    float ur[16], ui[16];
    float ss = 0.f;
    for (int c = 0; c < C; ++c) {
        int bc = b * C + c;
        float2 xo = __bfloat1622float2(x_out[(size_t)bc * HW + p]);
        float r = fmaf(xo.x, Std[bc * 2 + 0], Mean[bc * 2 + 0]);
        float i = fmaf(xo.y, Std[bc * 2 + 1], Mean[bc * 2 + 1]);
        ur[c] = r;
        ui[c] = i;
        ss = fmaf(r, r, fmaf(i, i, ss));
    }
    float inv_r = rsqrtf(ss);
    inv_rss_out[idx] = inv_r;
    size_t b_coil_base = (size_t)b * C * HW;
    for (int c = 0; c < C; ++c) {
        sens_c[b_coil_base + (size_t)c * HW + p] = make_float2(ur[c] * inv_r, ui[c] * inv_r);
    }
}

__global__ void sens_unnorm_rss_div_bwd_kernel(
    const float2* __restrict__ sens_c,
    const float* __restrict__ inv_rss,
    const float2* __restrict__ d_sens_c,
    const float* __restrict__ Std,
    __nv_bfloat162* __restrict__ d_x_out,
    int B, int C, int HW
) {
    size_t total = (size_t)B * HW;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx / HW;
    int p = idx % HW;

    float inv_r = inv_rss[idx];
    size_t b_coil_base = (size_t)b * C * HW;
    // y = u * inv_r (unit vector over 2*C reals).
    // dy -> du = inv_r * (dy - y * dot(dy, y))
    float dot = 0.f;
    float yr[16], yi[16], dr[16], di[16];
    for (int c = 0; c < C; ++c) {
        size_t off = b_coil_base + (size_t)c * HW + p;
        float2 yv = sens_c[off];
        float2 dv = d_sens_c[off];
        yr[c] = yv.x; yi[c] = yv.y;
        dr[c] = dv.x; di[c] = dv.y;
        dot = fmaf(dv.x, yv.x, fmaf(dv.y, yv.y, dot));
    }
    for (int c = 0; c < C; ++c) {
        int bc = b * C + c;
        float dur = inv_r * (dr[c] - yr[c] * dot);
        float dui = inv_r * (di[c] - yi[c] * dot);
        d_x_out[(size_t)bc * HW + p] = __floats2bfloat162_rn(dur * Std[bc * 2 + 0], dui * Std[bc * 2 + 1]);
    }
}

// 4.6 Fused final RSS: sqrt(sum_c(|img_c|^2))
__global__ void final_rss_fwd_kernel(
    const float2* __restrict__ img_c,
    float* __restrict__ out,
    int B, int C, int HW
) {
    size_t total = (size_t)B * HW;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx / HW;
    int p = idx % HW;
    size_t base = (size_t)b * C * HW;
    float ss = 0.f;
    for (int c = 0; c < C; ++c) {
        float2 v = img_c[base + (size_t)c * HW + p];
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
    }
    out[idx] = sqrtf(ss);
}

__global__ void final_rss_bwd_kernel(
    const float2* __restrict__ img_c,
    const float* __restrict__ rss,
    const float* __restrict__ d_out,
    float2* __restrict__ d_img_c,
    int B, int C, int HW
) {
    size_t total = (size_t)B * HW;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx / HW;
    int p = idx % HW;
    float scale = d_out[idx] / rss[idx];
    size_t base = (size_t)b * C * HW;
    for (int c = 0; c < C; ++c) {
        size_t off = base + (size_t)c * HW + p;
        float2 v = img_c[off];
        d_img_c[off] = make_float2(v.x * scale, v.y * scale);
    }
}

} // anonymous namespace

// =============================================================================
// C launchers (called from fastmri_ext.cpp so nvcc never parses torch/extension.h!)
// =============================================================================

extern "C" {

void launch_nhwc_in_lrelu_fwd(
    const void* x, void* y, float* rstd, float* p_mu, float* p_m2, float* p_cnt,
    int N, int HW, int C_vec, int c_real, int num_s, float eps, float neg_slope, cudaStream_t stream
) {
    int C_pad = C_vec * 8;
    int chunk_hw = (HW + num_s - 1) / num_s;
    dim3 grid(N, num_s);
    int threads = 256;
    nhwc_in_lrelu_fwd_stats_kernel<<<grid, threads, 256 * 8 * 2 * sizeof(float), stream>>>(
        reinterpret_cast<const uint4*>(x), p_mu, p_m2, p_cnt, HW, C_vec, chunk_hw, num_s
    );
    nhwc_in_lrelu_fwd_apply_kernel<<<grid, threads, 2 * C_pad * sizeof(float), stream>>>(
        reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(y),
        p_mu, p_m2, p_cnt, rstd, HW, C_vec, c_real, chunk_hw, num_s, eps, neg_slope
    );
}

void launch_nhwc_in_lrelu_bwd(
    const void* y, const void* dy, const float* rstd, void* dx, float* p_dz, float* p_dzz,
    int N, int HW, int C_vec, int c_real, int num_s, float neg_slope, cudaStream_t stream
) {
    int C_pad = C_vec * 8;
    int chunk_hw = (HW + num_s - 1) / num_s;
    dim3 grid(N, num_s);
    int threads = 256;
    float inv_ns = 1.0f / neg_slope;
    nhwc_in_lrelu_bwd_reduce_kernel<<<grid, threads, 256 * 8 * 2 * sizeof(float), stream>>>(
        reinterpret_cast<const uint4*>(y), reinterpret_cast<const uint4*>(dy),
        p_dz, p_dzz, HW, C_vec, chunk_hw, num_s, neg_slope, inv_ns
    );
    nhwc_in_lrelu_bwd_apply_kernel<<<grid, threads, 3 * C_pad * sizeof(float), stream>>>(
        reinterpret_cast<const uint4*>(y), reinterpret_cast<const uint4*>(dy),
        p_dz, p_dzz, rstd, reinterpret_cast<uint4*>(dx),
        HW, C_vec, c_real, chunk_hw, num_s, neg_slope, inv_ns
    );
}

void launch_nhwc_conv1x1_out2_fwd(
    const void* x, const float* w, const float* b, void* y, int NHW, int C_vec, cudaStream_t stream
) {
    int threads = 256;
    int blocks = (NHW + threads - 1) / threads;
    nhwc_conv1x1_out2_fwd_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(x), w, b, reinterpret_cast<__nv_bfloat162*>(y), NHW, C_vec
    );
}

void launch_nhwc_conv1x1_out2_bwd(
    const void* x, const float* w, const void* dy, void* dx, float* pw, float* pb,
    int NHW, int C_vec, int num_blocks, cudaStream_t stream
) {
    int C_pad = C_vec * 8;
    int chunk_p = (NHW + num_blocks - 1) / num_blocks;
    int threads = 256;
    size_t smem = (threads / 32) * (2 * C_pad + 2) * sizeof(float);
    nhwc_conv1x1_out2_bwd_kernel<<<num_blocks, threads, smem, stream>>>(
        reinterpret_cast<const uint4*>(x), w, reinterpret_cast<const __nv_bfloat162*>(dy),
        reinterpret_cast<uint4*>(dx), pw, pb, NHW, C_vec, chunk_p
    );
}

void launch_nhwc_avgpool2x2_fwd(
    const void* x, void* y, int N, int H, int W, int Ho, int Wo, int C_vec, cudaStream_t stream
) {
    size_t total = (size_t)N * Ho * Wo * C_vec;
    int threads = 256;
    nhwc_avgpool2x2_fwd_kernel<<<(int)((total + threads - 1) / threads), threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(y), N, H, W, Ho, Wo, C_vec
    );
}

void launch_nhwc_avgpool2x2_bwd(
    const void* dy, void* dx, int N, int H, int W, int Ho, int Wo, int C_vec, cudaStream_t stream
) {
    size_t total = (size_t)N * Ho * Wo * C_vec;
    int threads = 256;
    nhwc_avgpool2x2_bwd_kernel<<<(int)((total + threads - 1) / threads), threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(dy), reinterpret_cast<uint4*>(dx), N, H, W, Ho, Wo, C_vec
    );
}

void launch_nhwc_cat_pad_fwd(
    const void* a, const void* b, void* o,
    int NHW, int ca_pad, int cb_pad, int co_pad, int ca_real, int cb_real, cudaStream_t stream
) {
    int threads = 256;
    if (ca_real == ca_pad && cb_real == cb_pad && co_pad == ca_pad + cb_pad) {
        int cav = ca_pad / 8, cbv = cb_pad / 8, cov = co_pad / 8;
        size_t total = (size_t)NHW * cov;
        nhwc_cat_pad_aligned_fwd_kernel<<<(int)((total + threads - 1) / threads), threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(a), reinterpret_cast<const uint4*>(b),
            reinterpret_cast<uint4*>(o), NHW, cav, cbv, cov
        );
    } else {
        int cap2 = ca_pad / 2, cbp2 = cb_pad / 2, cop2 = co_pad / 2;
        int car2 = ca_real / 2, cbr2 = cb_real / 2;
        size_t total = (size_t)NHW * cop2;
        nhwc_cat_pad_bf16x2_fwd_kernel<<<(int)((total + threads - 1) / threads), threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(a), reinterpret_cast<const __nv_bfloat162*>(b),
            reinterpret_cast<__nv_bfloat162*>(o), NHW, cap2, cbp2, cop2, car2, cbr2
        );
    }
}

void launch_nhwc_cat_pad_bwd(
    const void* do_t, void* da, void* db,
    int NHW, int ca_pad, int cb_pad, int co_pad, int ca_real, int cb_real, cudaStream_t stream
) {
    int threads = 256;
    if (ca_real == ca_pad && cb_real == cb_pad && co_pad == ca_pad + cb_pad) {
        int cav = ca_pad / 8, cbv = cb_pad / 8, cov = co_pad / 8;
        size_t total = (size_t)NHW * cov;
        nhwc_cat_pad_aligned_bwd_kernel<<<(int)((total + threads - 1) / threads), threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(do_t), reinterpret_cast<uint4*>(da),
            reinterpret_cast<uint4*>(db), NHW, cav, cbv, cov
        );
    } else {
        int cap2 = ca_pad / 2, cbp2 = cb_pad / 2, cop2 = co_pad / 2;
        int car2 = ca_real / 2, cbr2 = cb_real / 2;
        int max_p2 = max(cap2, cbp2);
        size_t total = (size_t)NHW * max_p2;
        nhwc_cat_pad_bf16x2_bwd_kernel<<<(int)((total + threads - 1) / threads), threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(do_t), reinterpret_cast<__nv_bfloat162*>(da),
            reinterpret_cast<__nv_bfloat162*>(db), NHW, cap2, cbp2, cop2, car2, cbr2
        );
    }
}

void launch_sens_reduce_norm_pad8_fwd(
    const void* img_c, const void* sens_c, void* red_c, void* x_in,
    float* mean, float* std_out, float* p_mu, float* p_m2, float* p_cnt,
    int B, int C, int HW, int num_s, cudaStream_t stream
) {
    int chunk_hw = (HW + num_s - 1) / num_s;
    dim3 grid(B, num_s);
    int threads = 256;
    sens_reduce_stats_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(img_c), reinterpret_cast<const float2*>(sens_c),
        reinterpret_cast<float2*>(red_c), p_mu, p_m2, p_cnt, C, HW, chunk_hw, num_s
    );
    norm_pad8_apply_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(red_c), p_mu, p_m2, p_cnt,
        reinterpret_cast<uint4*>(x_in), mean, std_out, HW, chunk_hw, num_s
    );
}

void launch_sens_reduce_norm_pad8_bwd(
    const void* img_c, const void* sens_c, const void* red_c, const void* dx_in,
    const float* mean, const float* std_in, const float* d_mean, const float* d_std,
    float* p_s, void* d_img_c, void* d_sens_c,
    int B, int C, int HW, int num_s, cudaStream_t stream
) {
    int chunk_hw = (HW + num_s - 1) / num_s;
    dim3 grid(B, num_s);
    int threads = 256;
    sens_reduce_norm_bwd_reduce_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(red_c), reinterpret_cast<const uint4*>(dx_in),
        mean, std_in, p_s, HW, chunk_hw, num_s
    );
    sens_reduce_norm_bwd_apply_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(img_c), reinterpret_cast<const float2*>(sens_c),
        reinterpret_cast<const float2*>(red_c), reinterpret_cast<const uint4*>(dx_in),
        mean, std_in, d_mean, d_std, p_s,
        reinterpret_cast<float2*>(d_img_c), reinterpret_cast<float2*>(d_sens_c),
        C, HW, chunk_hw, num_s
    );
}

void launch_unnorm_sens_expand_fwd(
    const void* x_out, const float* mean, const float* std_in, const void* sens_c, void* exp_c,
    int B, int C, int HW, cudaStream_t stream
) {
    size_t total = (size_t)B * HW;
    int threads = 256;
    unnorm_sens_expand_fwd_kernel<<<(int)((total + threads - 1) / threads), threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat162*>(x_out), mean, std_in,
        reinterpret_cast<const float2*>(sens_c), reinterpret_cast<float2*>(exp_c), B, C, HW
    );
}

void launch_unnorm_sens_expand_bwd(
    const void* x_out, const float* mean, const float* std_in, const void* sens_c, const void* d_exp_c,
    void* d_x_out, void* d_sens_c, float* p_ms,
    int B, int C, int HW, int num_s, cudaStream_t stream
) {
    int chunk_hw = (HW + num_s - 1) / num_s;
    dim3 grid(B, num_s);
    int threads = 256;
    unnorm_sens_expand_bwd_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat162*>(x_out), mean, std_in,
        reinterpret_cast<const float2*>(sens_c), reinterpret_cast<const float2*>(d_exp_c),
        reinterpret_cast<__nv_bfloat162*>(d_x_out), reinterpret_cast<float2*>(d_sens_c),
        p_ms, C, HW, chunk_hw, num_s
    );
}

void launch_dc_update_fwd(
    const void* cur, const void* ref, const void* mod, const float* mask_u, const float* dc_w, void* out,
    int B, int C, int H, int W, cudaStream_t stream
) {
    size_t total = (size_t)B * C * H * W;
    int threads = 256;
    dc_update_fwd_kernel<<<(int)((total + threads - 1) / threads), threads, 0, stream>>>(
        reinterpret_cast<const float2*>(cur), reinterpret_cast<const float2*>(ref),
        reinterpret_cast<const float2*>(mod), mask_u, dc_w,
        reinterpret_cast<float2*>(out), B, C, H, W
    );
}

void launch_dc_update_bwd(
    const void* cur, const void* ref, const void* d_out, const float* mask_u, const float* dc_w,
    void* d_cur, void* d_mod, float* p_dw,
    int B, int C, int H, int W, int num_blocks, cudaStream_t stream
) {
    size_t total = (size_t)B * C * H * W;
    size_t chunk = (total + num_blocks - 1) / num_blocks;
    int threads = 256;
    dc_update_bwd_kernel<<<num_blocks, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(cur), reinterpret_cast<const float2*>(ref),
        reinterpret_cast<const float2*>(d_out), mask_u, dc_w,
        reinterpret_cast<float2*>(d_cur), reinterpret_cast<float2*>(d_mod),
        p_dw, B, C, H, W, chunk
    );
}

void launch_complex_norm_pad8_fwd(
    const void* x_c, void* x_in, float* mean, float* std_out,
    float* p_mu, float* p_m2, float* p_cnt,
    int N, int HW, int num_s, cudaStream_t stream
) {
    int chunk_hw = (HW + num_s - 1) / num_s;
    dim3 grid(N, num_s);
    int threads = 256;
    complex_norm_stats_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(x_c), p_mu, p_m2, p_cnt, HW, chunk_hw, num_s
    );
    norm_pad8_apply_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(x_c), p_mu, p_m2, p_cnt,
        reinterpret_cast<uint4*>(x_in), mean, std_out, HW, chunk_hw, num_s
    );
}

void launch_sens_unnorm_rss_div_fwd(
    const void* x_out, const float* mean, const float* std_in, void* sens_c, float* inv_rss,
    int B, int C, int HW, cudaStream_t stream
) {
    size_t total = (size_t)B * HW;
    int threads = 256;
    sens_unnorm_rss_div_fwd_kernel<<<(int)((total + threads - 1) / threads), threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat162*>(x_out), mean, std_in,
        reinterpret_cast<float2*>(sens_c), inv_rss, B, C, HW
    );
}

void launch_sens_unnorm_rss_div_bwd(
    const void* sens_c, const float* inv_rss, const void* d_sens_c, const float* std_in, void* d_x_out,
    int B, int C, int HW, cudaStream_t stream
) {
    size_t total = (size_t)B * HW;
    int threads = 256;
    sens_unnorm_rss_div_bwd_kernel<<<(int)((total + threads - 1) / threads), threads, 0, stream>>>(
        reinterpret_cast<const float2*>(sens_c), inv_rss, reinterpret_cast<const float2*>(d_sens_c),
        std_in, reinterpret_cast<__nv_bfloat162*>(d_x_out), B, C, HW
    );
}

void launch_final_rss_fwd(
    const void* img_c, float* out, int B, int C, int HW, cudaStream_t stream
) {
    size_t total = (size_t)B * HW;
    int threads = 256;
    final_rss_fwd_kernel<<<(int)((total + threads - 1) / threads), threads, 0, stream>>>(
        reinterpret_cast<const float2*>(img_c), out, B, C, HW
    );
}

void launch_final_rss_bwd(
    const void* img_c, const float* rss, const float* d_out, void* d_img_c,
    int B, int C, int HW, cudaStream_t stream
) {
    size_t total = (size_t)B * HW;
    int threads = 256;
    final_rss_bwd_kernel<<<(int)((total + threads - 1) / threads), threads, 0, stream>>>(
        reinterpret_cast<const float2*>(img_c), rss, d_out,
        reinterpret_cast<float2*>(d_img_c), B, C, HW
    );
}

} // extern "C"
