#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

namespace {

template <typename T> struct HalfTraits;

template <> struct HalfTraits<__nv_bfloat16> {
    using Vec2 = __nv_bfloat162;
    static constexpr float grad_scale = 1.0f;
    static constexpr float inv_grad_scale = 1.0f;
    __device__ __forceinline__ static float to_float(__nv_bfloat16 v) { return __bfloat162float(v); }
    __device__ __forceinline__ static __nv_bfloat16 from_float(float v) { return __float2bfloat16(v); }
    __device__ __forceinline__ static float2 to_float2(__nv_bfloat162 v) { return __bfloat1622float2(v); }
    __device__ __forceinline__ static __nv_bfloat162 from_float2(float a, float b) { return __floats2bfloat162_rn(a, b); }
};

template <> struct HalfTraits<__half> {
    using Vec2 = __half2;
    static constexpr float grad_scale = 8192.0f;
    static constexpr float inv_grad_scale = 1.0f / 8192.0f;
    __device__ __forceinline__ static float to_float(__half v) { return __half2float(v); }
    __device__ __forceinline__ static __half from_float(float v) { return __float2half_rn(v); }
    __device__ __forceinline__ static float2 to_float2(__half2 v) { return __half22float2(v); }
    __device__ __forceinline__ static __half2 from_float2(float a, float b) { return __floats2half2_rn(a, b); }
};

template <typename T>
__device__ __forceinline__ void unpack_x8(uint4 v, float out[8]) {
    using V2 = typename HalfTraits<T>::Vec2;
    V2* p = reinterpret_cast<V2*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = HalfTraits<T>::to_float2(p[i]);
        out[2 * i]     = f.x;
        out[2 * i + 1] = f.y;
    }
}

template <typename T>
__device__ __forceinline__ uint4 pack_x8(const float in[8]) {
    using V2 = typename HalfTraits<T>::Vec2;
    uint4 v;
    V2* p = reinterpret_cast<V2*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = HalfTraits<T>::from_float2(in[2 * i], in[2 * i + 1]);
    }
    return v;
}

__device__ __forceinline__ uint4 zero_uint4() {
    uint4 v;
    v.x = 0; v.y = 0; v.z = 0; v.w = 0;
    return v;
}

// =============================================================================
// 1. Vectorized uint4 NHWC InstanceNorm2d + LeakyReLU with zero-pad skipping
// =============================================================================

template <typename T>
__global__ void nhwc_in_lrelu_fwd_small_kernel(
    const uint4* __restrict__ X,
    uint4* __restrict__ Y,
    float* __restrict__ Rstd,
    int HW, int C_vec, int c_real, float eps, float neg_slope
) {
    int n = blockIdx.x;
    int cv = blockIdx.y;
    int tid = threadIdx.x;
    int c_base = cv * 8;
    int C_pad = C_vec * 8;

    const uint4* X_n = X + (size_t)n * HW * C_vec;
    uint4* Y_n = Y + (size_t)n * HW * C_vec;

    if (c_base >= c_real) {
        uint4 z4 = zero_uint4();
        for (int row = tid; row < HW; row += blockDim.x) {
            Y_n[(size_t)row * C_vec + cv] = z4;
        }
        if (tid < 8) Rstd[(size_t)n * C_pad + c_base + tid] = 0.f;
        return;
    }

    float x0[8], s1[8], s2[8];
    unpack_x8<T>(X_n[cv], x0);
    #pragma unroll
    for (int k = 0; k < 8; ++k) { s1[k] = 0.f; s2[k] = 0.f; }

    for (int row = tid; row < HW; row += blockDim.x) {
        float x[8];
        unpack_x8<T>(X_n[(size_t)row * C_vec + cv], x);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float d = x[k] - x0[k];
            s1[k] += d;
            s2[k] += d * d;
        }
    }

    int lane = tid & 31, warp = tid >> 5;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        for (int off = 16; off > 0; off >>= 1) {
            s1[k] += __shfl_down_sync(0xffffffff, s1[k], off);
            s2[k] += __shfl_down_sync(0xffffffff, s2[k], off);
        }
    }
    __shared__ float sm1[4][8], sm2[4][8];
    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            sm1[warp][k] = s1[k];
            sm2[warp][k] = s2[k];
        }
    }
    __syncthreads();

    __shared__ float sm_mean[8], sm_rstd[8];
    if (tid < 8) {
        float t1 = sm1[0][tid] + sm1[1][tid] + sm1[2][tid] + sm1[3][tid];
        float t2 = sm2[0][tid] + sm2[1][tid] + sm2[2][tid] + sm2[3][tid];
        float inv_hw = 1.0f / (float)HW;
        float m_d = t1 * inv_hw;
        float var = fmaxf(t2 * inv_hw - m_d * m_d, 0.0f);
        float rs = rsqrtf(var + eps);
        bool real_c = (c_base + tid) < c_real;
        sm_mean[tid] = real_c ? (x0[tid] + m_d) : 0.f;
        sm_rstd[tid] = real_c ? rs : 0.f;
        Rstd[(size_t)n * C_pad + c_base + tid] = sm_rstd[tid];
    }
    __syncthreads();

    float m_reg[8], r_reg[8];
    bool real_mask[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        m_reg[k] = sm_mean[k];
        r_reg[k] = sm_rstd[k];
        real_mask[k] = (c_base + k) < c_real;
    }

    for (int row = tid; row < HW; row += blockDim.x) {
        size_t idx = (size_t)row * C_vec + cv;
        float x[8], y[8];
        unpack_x8<T>(X_n[idx], x);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float z = (x[k] - m_reg[k]) * r_reg[k];
            float a = (z > 0.0f) ? z : (z * neg_slope);
            y[k] = real_mask[k] ? a : 0.0f;
        }
        Y_n[idx] = pack_x8<T>(y);
    }
}

template <typename T>
__global__ void nhwc_in_lrelu_bwd_small_kernel(
    const uint4* __restrict__ Y,
    const uint4* __restrict__ DY,
    const float* __restrict__ Rstd,
    uint4* __restrict__ DX,
    int HW, int C_vec, int c_real, float neg_slope, float inv_neg_slope
) {
    int n = blockIdx.x;
    int cv = blockIdx.y;
    int tid = threadIdx.x;
    int c_base = cv * 8;
    int C_pad = C_vec * 8;

    const uint4* Y_n = Y + (size_t)n * HW * C_vec;
    const uint4* DY_n = DY + (size_t)n * HW * C_vec;
    uint4* DX_n = DX + (size_t)n * HW * C_vec;

    if (c_base >= c_real) {
        uint4 z4 = zero_uint4();
        for (int row = tid; row < HW; row += blockDim.x) {
            DX_n[(size_t)row * C_vec + cv] = z4;
        }
        return;
    }

    float sdz[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float sdzz[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int row = tid; row < HW; row += blockDim.x) {
        size_t idx = (size_t)row * C_vec + cv;
        float y[8], dy[8];
        unpack_x8<T>(Y_n[idx], y);
        unpack_x8<T>(DY_n[idx], dy);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            bool pos = y[k] > 0.0f;
            float z = pos ? y[k] : (y[k] * inv_neg_slope);
            float dz = pos ? dy[k] : (dy[k] * neg_slope);
            sdz[k] += dz;
            sdzz[k] += dz * z;
        }
    }

    int lane = tid & 31, warp = tid >> 5;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        for (int off = 16; off > 0; off >>= 1) {
            sdz[k] += __shfl_down_sync(0xffffffff, sdz[k], off);
            sdzz[k] += __shfl_down_sync(0xffffffff, sdzz[k], off);
        }
    }
    __shared__ float sm1[4][8], sm2[4][8];
    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            sm1[warp][k] = sdz[k];
            sm2[warp][k] = sdzz[k];
        }
    }
    __syncthreads();

    __shared__ float sm_dm[8], sm_dd[8], sm_rs[8];
    if (tid < 8) {
        float t1 = sm1[0][tid] + sm1[1][tid] + sm1[2][tid] + sm1[3][tid];
        float t2 = sm2[0][tid] + sm2[1][tid] + sm2[2][tid] + sm2[3][tid];
        float inv_hw = 1.0f / (float)HW;
        sm_dm[tid] = t1 * inv_hw;
        sm_dd[tid] = t2 * inv_hw;
        sm_rs[tid] = Rstd[(size_t)n * C_pad + c_base + tid];
    }
    __syncthreads();

    float dm[8], dd[8], rs[8];
    bool real_mask[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        dm[k] = sm_dm[k];
        dd[k] = sm_dd[k];
        rs[k] = sm_rs[k];
        real_mask[k] = (c_base + k) < c_real;
    }

    for (int row = tid; row < HW; row += blockDim.x) {
        size_t idx = (size_t)row * C_vec + cv;
        float y[8], dy[8], dx[8];
        unpack_x8<T>(Y_n[idx], y);
        unpack_x8<T>(DY_n[idx], dy);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            bool pos = y[k] > 0.0f;
            float z = pos ? y[k] : (y[k] * inv_neg_slope);
            float dz = pos ? dy[k] : (dy[k] * neg_slope);
            float val = rs[k] * (dz - dm[k] - z * dd[k]);
            dx[k] = real_mask[k] ? val : 0.0f;
        }
        DX_n[idx] = pack_x8<T>(dx);
    }
}

template <typename T>
__global__ void nhwc_in_lrelu_fwd_stats_kernel(
    const uint4* __restrict__ X,
    float* __restrict__ P_mu,
    float* __restrict__ P_m2,
    float* __restrict__ P_cnt,
    int HW, int C_vec, int c_real, int chunk_hw, int num_s
) {
    int n = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;

    int R = blockDim.x / C_vec;
    int active_threads = R * C_vec;
    int tid_c = tid % C_vec;
    int tid_r = tid / C_vec;
    bool c_active = (tid_c * 8) < c_real;

    int hw_lo = s * chunk_hw;
    int hw_hi = min(hw_lo + chunk_hw, HW);
    int cnt = max(hw_hi - hw_lo, 0);

    const uint4* X_n = X + (size_t)n * HW * C_vec;
    int C_pad = C_vec * 8;

    float x0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float s1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float s2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (tid < active_threads && cnt > 0 && c_active) {
        unpack_x8<T>(X_n[(size_t)hw_lo * C_vec + tid_c], x0);
        for (int row = hw_lo + tid_r; row < hw_hi; row += R) {
            float x[8];
            unpack_x8<T>(X_n[(size_t)row * C_vec + tid_c], x);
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

    if (tid < active_threads && c_active) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            sm_s1[tid * 8 + k] = s1[k];
            sm_s2[tid * 8 + k] = s2[k];
        }
    }
    __syncthreads();

    for (int c = tid; c < C_pad; c += blockDim.x) {
        size_t out_off = ((size_t)n * num_s + s) * C_pad + c;
        if (c >= c_real || cnt <= 0) {
            P_mu[out_off] = 0.f;
            P_m2[out_off] = 0.f;
            continue;
        }
        int cv = c >> 3;
        int ck = c & 7;
        float tot1 = 0.f, tot2 = 0.f;
        for (int r = 0; r < R; ++r) {
            int idx = (r * C_vec + cv) * 8 + ck;
            tot1 += sm_s1[idx];
            tot2 += sm_s2[idx];
        }
        const T* x_t = reinterpret_cast<const T*>(X_n + (size_t)hw_lo * C_vec);
        float ref0 = HalfTraits<T>::to_float(x_t[c]);
        float inv_cnt = 1.0f / (float)cnt;
        P_mu[out_off] = ref0 + tot1 * inv_cnt;
        P_m2[out_off] = fmaxf(tot2 - tot1 * tot1 * inv_cnt, 0.0f);
    }
    if (tid == 0) {
        P_cnt[(size_t)n * num_s + s] = (float)cnt;
    }
}

template <typename T>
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
        if (c >= c_real) {
            sm_mean[c] = 0.f;
            sm_rstd[c] = 0.f;
            if (s == 0) Rstd[(size_t)n * C_pad + c] = 0.f;
            continue;
        }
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
        float rstd = rsqrtf(fmaxf(var, 0.0f) + eps);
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

    int hw_lo = s * chunk_hw;
    int hw_hi = min(hw_lo + chunk_hw, HW);
    const uint4* X_n = X + (size_t)n * HW * C_vec;
    uint4* Y_n = Y + (size_t)n * HW * C_vec;

    bool c_active = c_base < c_real;
    float m_reg[8], r_reg[8];
    bool real_mask[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        m_reg[k] = sm_mean[c_base + k];
        r_reg[k] = sm_rstd[c_base + k];
        real_mask[k] = (c_base + k) < c_real;
    }

    uint4 z4 = zero_uint4();
    for (int row = hw_lo + tid_r; row < hw_hi; row += R) {
        size_t idx = (size_t)row * C_vec + tid_c;
        uint4 out_v = z4;
        if (c_active) {
            float x[8], y[8];
            unpack_x8<T>(X_n[idx], x);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float z = (x[k] - m_reg[k]) * r_reg[k];
                float a = (z > 0.0f) ? z : (z * neg_slope);
                y[k] = real_mask[k] ? a : 0.0f;
            }
            out_v = pack_x8<T>(y);
        }
        Y_n[idx] = out_v;
    }
}

template <typename T>
__global__ void nhwc_in_lrelu_bwd_reduce_kernel(
    const uint4* __restrict__ Y,
    const uint4* __restrict__ DY,
    float* __restrict__ P_dz,
    float* __restrict__ P_dzz,
    int HW, int C_vec, int c_real, int chunk_hw, int num_s, float neg_slope, float inv_neg_slope
) {
    int n = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;

    int R = blockDim.x / C_vec;
    int active_threads = R * C_vec;
    int tid_c = tid % C_vec;
    int tid_r = tid / C_vec;
    bool c_active = (tid_c * 8) < c_real;

    int hw_lo = s * chunk_hw;
    int hw_hi = min(hw_lo + chunk_hw, HW);
    const uint4* Y_n = Y + (size_t)n * HW * C_vec;
    const uint4* DY_n = DY + (size_t)n * HW * C_vec;
    int C_pad = C_vec * 8;

    float sdz[8]  = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float sdzz[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (tid < active_threads && c_active) {
        for (int row = hw_lo + tid_r; row < hw_hi; row += R) {
            size_t idx = (size_t)row * C_vec + tid_c;
            float y[8], dy[8];
            unpack_x8<T>(Y_n[idx], y);
            unpack_x8<T>(DY_n[idx], dy);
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
    if (tid < active_threads && c_active) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            sm_dz[tid * 8 + k] = sdz[k];
            sm_dzz[tid * 8 + k] = sdzz[k];
        }
    }
    __syncthreads();

    for (int c = tid; c < C_pad; c += blockDim.x) {
        size_t out_off = ((size_t)n * num_s + s) * C_pad + c;
        if (c >= c_real) {
            P_dz[out_off] = 0.f;
            P_dzz[out_off] = 0.f;
            continue;
        }
        int cv = c >> 3;
        int ck = c & 7;
        float t1 = 0.f, t2 = 0.f;
        for (int r = 0; r < R; ++r) {
            int idx = (r * C_vec + cv) * 8 + ck;
            t1 += sm_dz[idx];
            t2 += sm_dzz[idx];
        }
        P_dz[out_off] = t1;
        P_dzz[out_off] = t2;
    }
}

template <typename T>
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
        if (c >= c_real) {
            sm_dmean[c] = 0.f; sm_ddot[c] = 0.f; sm_rstd[c] = 0.f;
            continue;
        }
        float t1 = 0.f, t2 = 0.f;
        for (int j = 0; j < num_s; ++j) {
            size_t off = ((size_t)n * num_s + j) * C_pad + c;
            t1 += P_dz[off];
            t2 += P_dzz[off];
        }
        sm_dmean[c] = t1 * inv_hw;
        sm_ddot[c]  = t2 * inv_hw;
        sm_rstd[c]  = Rstd[(size_t)n * C_pad + c];
    }
    __syncthreads();

    int R = blockDim.x / C_vec;
    int active_threads = R * C_vec;
    if (tid >= active_threads) return;

    int tid_c = tid % C_vec;
    int tid_r = tid / C_vec;
    int c_base = tid_c * 8;

    int hw_lo = s * chunk_hw;
    int hw_hi = min(hw_lo + chunk_hw, HW);
    const uint4* Y_n = Y + (size_t)n * HW * C_vec;
    const uint4* DY_n = DY + (size_t)n * HW * C_vec;
    uint4* DX_n = DX + (size_t)n * HW * C_vec;

    bool c_active = c_base < c_real;
    float dm[8], dd[8], rs[8];
    bool real_mask[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        dm[k] = sm_dmean[c_base + k];
        dd[k] = sm_ddot[c_base + k];
        rs[k] = sm_rstd[c_base + k];
        real_mask[k] = (c_base + k) < c_real;
    }

    uint4 z4 = zero_uint4();
    for (int row = hw_lo + tid_r; row < hw_hi; row += R) {
        size_t idx = (size_t)row * C_vec + tid_c;
        uint4 out_v = z4;
        if (c_active) {
            float y[8], dy[8], dx[8];
            unpack_x8<T>(Y_n[idx], y);
            unpack_x8<T>(DY_n[idx], dy);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                bool pos = y[k] > 0.0f;
                float z = pos ? y[k] : (y[k] * inv_neg_slope);
                float dz = pos ? dy[k] : (dy[k] * neg_slope);
                float val = rs[k] * (dz - dm[k] - z * dd[k]);
                dx[k] = real_mask[k] ? val : 0.0f;
            }
            out_v = pack_x8<T>(dx);
        }
        DX_n[idx] = out_v;
    }
}

// =============================================================================
// 2. Coalesced uint4 NHWC 1x1 Conv (C_pad -> 2) with zero-pad skipping
// =============================================================================

template <typename T>
__global__ void nhwc_conv1x1_out2_fwd_kernel(
    const uint4* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ B,
    typename HalfTraits<T>::Vec2* __restrict__ Y,
    int NHW, int C_vec, int c_real
) {
    int tid = threadIdx.x;
    int R = blockDim.x / C_vec;
    int active = R * C_vec;
    if (tid >= active) return;

    int tid_c = tid % C_vec;
    int tid_r = tid / C_vec;
    int p = blockIdx.x * R + tid_r;
    if (p >= NHW) return;

    int C_pad = C_vec * 8;
    int cb = tid_c * 8;
    float p0 = 0.f, p1 = 0.f;
    if (cb < c_real) {
        float x[8];
        unpack_x8<T>(X[(size_t)p * C_vec + tid_c], x);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            p0 = fmaf(x[k], W[cb + k], p0);
            p1 = fmaf(x[k], W[C_pad + cb + k], p1);
        }
    }

    if (C_vec == 1) {
        Y[p] = HalfTraits<T>::from_float2(p0 + B[0], p1 + B[1]);
    } else {
        extern __shared__ float smem[];
        smem[tid * 2 + 0] = p0;
        smem[tid * 2 + 1] = p1;
        __syncthreads();
        if (tid_c == 0) {
            float y0 = B[0], y1 = B[1];
            int base = tid_r * C_vec * 2;
            for (int cv = 0; cv < C_vec; ++cv) {
                y0 += smem[base + cv * 2 + 0];
                y1 += smem[base + cv * 2 + 1];
            }
            Y[p] = HalfTraits<T>::from_float2(y0, y1);
        }
    }
}

template <typename T>
__global__ void nhwc_conv1x1_out2_bwd_kernel(
    const uint4* __restrict__ X,
    const float* __restrict__ W,
    const typename HalfTraits<T>::Vec2* __restrict__ DY,
    uint4* __restrict__ DX,
    float* __restrict__ PW,
    float* __restrict__ PB,
    int NHW, int C_vec, int c_real, int chunk_p
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int C_pad = C_vec * 8;
    int R = blockDim.x / C_vec;
    int active = R * C_vec;

    int tid_c = tid % C_vec;
    int tid_r = tid / C_vec;
    int cb = tid_c * 8;
    bool c_active = cb < c_real;

    float w0[8], w1[8], dw0[8], dw1[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        w0[k] = (tid < active && c_active) ? W[cb + k] : 0.f;
        w1[k] = (tid < active && c_active) ? W[C_pad + cb + k] : 0.f;
        dw0[k] = 0.f;
        dw1[k] = 0.f;
    }
    float db0 = 0.f, db1 = 0.f;

    int p_lo = bid * chunk_p;
    int p_hi = min(p_lo + chunk_p, NHW);

    if (tid < active) {
        uint4 z4 = zero_uint4();
        for (int p = p_lo + tid_r; p < p_hi; p += R) {
            size_t idx = (size_t)p * C_vec + tid_c;
            uint4 out_v = z4;
            if (c_active) {
                float2 dy = HalfTraits<T>::to_float2(DY[p]);
                if (tid_c == 0) {
                    db0 += dy.x;
                    db1 += dy.y;
                }
                float x[8], dx[8];
                unpack_x8<T>(X[idx], x);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    dx[k] = fmaf(dy.x, w0[k], dy.y * w1[k]);
                    dw0[k] = fmaf(dy.x, x[k], dw0[k]);
                    dw1[k] = fmaf(dy.y, x[k], dw1[k]);
                }
                out_v = pack_x8<T>(dx);
            }
            DX[idx] = out_v;
        }
    }

    extern __shared__ float smem[];
    float* sm_dw0 = smem;
    float* sm_dw1 = smem + 256 * 8;
    float* sm_db0 = smem + 256 * 16;
    float* sm_db1 = smem + 256 * 17;

    if (tid < active) {
        if (c_active) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                sm_dw0[tid * 8 + k] = dw0[k];
                sm_dw1[tid * 8 + k] = dw1[k];
            }
        }
        if (tid_c == 0) {
            sm_db0[tid_r] = db0;
            sm_db1[tid_r] = db1;
        }
    }
    __syncthreads();

    if (tid < C_pad) {
        if (tid >= c_real) {
            PW[(size_t)bid * (2 * C_pad) + tid] = 0.f;
            PW[(size_t)bid * (2 * C_pad) + C_pad + tid] = 0.f;
        } else {
            int cv = tid >> 3;
            int ck = tid & 7;
            float t0 = 0.f, t1 = 0.f;
            for (int r = 0; r < R; ++r) {
                int idx = (r * C_vec + cv) * 8 + ck;
                t0 += sm_dw0[idx];
                t1 += sm_dw1[idx];
            }
            PW[(size_t)bid * (2 * C_pad) + tid] = t0;
            PW[(size_t)bid * (2 * C_pad) + C_pad + tid] = t1;
        }
    }
    if (tid == 0) {
        float b0 = 0.f, b1 = 0.f;
        for (int r = 0; r < R; ++r) {
            b0 += sm_db0[r];
            b1 += sm_db1[r];
        }
        PB[(size_t)bid * 2 + 0] = b0;
        PB[(size_t)bid * 2 + 1] = b1;
    }
}

// =============================================================================
// 3. Vectorized uint4 NHWC AvgPool2x2 & CatPad (templated on BF16/FP16)
// =============================================================================

template <typename T>
__global__ void nhwc_avgpool2x2_fwd_kernel(
    const uint4* __restrict__ X, uint4* __restrict__ Y,
    int N, int H_in, int W_in, int H_out, int W_out, int C_vec, int c_real
) {
    size_t total = (size_t)N * H_out * W_out * C_vec;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int cv = idx % C_vec;
    if (cv * 8 >= c_real) {
        Y[idx] = zero_uint4();
        return;
    }
    size_t tmp = idx / C_vec;
    int wo = tmp % W_out;
    tmp /= W_out;
    int ho = tmp % H_out;
    int n  = tmp / H_out;

    size_t r0 = ((size_t)n * H_in + ho * 2) * W_in;
    size_t r1 = r0 + W_in;
    int wi = wo * 2;

    float a[8], b[8], c[8], d[8], out[8];
    unpack_x8<T>(X[(r0 + wi) * C_vec + cv], a);
    unpack_x8<T>(X[(r0 + wi + 1) * C_vec + cv], b);
    unpack_x8<T>(X[(r1 + wi) * C_vec + cv], c);
    unpack_x8<T>(X[(r1 + wi + 1) * C_vec + cv], d);
    #pragma unroll
    for (int k = 0; k < 8; ++k) out[k] = 0.25f * (a[k] + b[k] + c[k] + d[k]);
    Y[idx] = pack_x8<T>(out);
}

template <typename T>
__global__ void nhwc_avgpool2x2_bwd_kernel(
    const uint4* __restrict__ DY, uint4* __restrict__ DX,
    int N, int H_in, int W_in, int H_out, int W_out, int C_vec, int c_real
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

    uint4 pv;
    if (cv * 8 >= c_real) {
        pv = zero_uint4();
    } else {
        float v[8];
        unpack_x8<T>(DY[idx], v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] *= 0.25f;
        pv = pack_x8<T>(v);
    }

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

// Works identically for BOTH BF16 and FP16 because 0x0000 is +0.0 in BOTH formats!
__global__ void nhwc_cat_pad_smem_fwd_kernel(
    const uint4* __restrict__ A, const uint4* __restrict__ B, uint4* __restrict__ O,
    int NHW, int CA_vec, int CB_vec, int CO_vec, int CA_real, int CB_real
) {
    constexpr int P = 32;
    int p_base = blockIdx.x * P;
    int n_pix = min(P, NHW - p_base);
    if (n_pix <= 0) return;

    int tid = threadIdx.x;
    int CA_pad = CA_vec * 8;
    int CB_pad = CB_vec * 8;

    extern __shared__ uint16_t sm_raw[];
    uint16_t* sm_a = sm_raw;
    uint16_t* sm_b = sm_a + P * CA_pad;

    uint4* sm_a_v = reinterpret_cast<uint4*>(sm_a);
    uint4* sm_b_v = reinterpret_cast<uint4*>(sm_b);
    int tot_a = n_pix * CA_vec;
    for (int i = tid; i < tot_a; i += blockDim.x) sm_a_v[i] = A[(size_t)p_base * CA_vec + i];
    int tot_b = n_pix * CB_vec;
    for (int i = tid; i < tot_b; i += blockDim.x) sm_b_v[i] = B[(size_t)p_base * CB_vec + i];
    __syncthreads();

    int tot_o = n_pix * CO_vec;
    for (int i = tid; i < tot_o; i += blockDim.x) {
        int p = i / CO_vec;
        int cv = i % CO_vec;
        int cb = cv * 8;
        uint4 out_v;
        uint16_t* dst = reinterpret_cast<uint16_t*>(&out_v);
        const uint16_t* pa = sm_a + p * CA_pad;
        const uint16_t* pb = sm_b + p * CB_pad;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int c = cb + k;
            if (c < CA_real) dst[k] = pa[c];
            else if (c < CA_real + CB_real) dst[k] = pb[c - CA_real];
            else dst[k] = 0;
        }
        O[(size_t)p_base * CO_vec + i] = out_v;
    }
}

__global__ void nhwc_cat_pad_smem_bwd_kernel(
    const uint4* __restrict__ DO, uint4* __restrict__ DA, uint4* __restrict__ DB,
    int NHW, int CA_vec, int CB_vec, int CO_vec, int CA_real, int CB_real
) {
    constexpr int P = 32;
    int p_base = blockIdx.x * P;
    int n_pix = min(P, NHW - p_base);
    if (n_pix <= 0) return;

    int tid = threadIdx.x;
    int CO_pad = CO_vec * 8;

    extern __shared__ uint16_t sm_o[];
    uint4* sm_o_v = reinterpret_cast<uint4*>(sm_o);
    int tot_o = n_pix * CO_vec;
    for (int i = tid; i < tot_o; i += blockDim.x) sm_o_v[i] = DO[(size_t)p_base * CO_vec + i];
    __syncthreads();

    int tot_a = n_pix * CA_vec;
    for (int i = tid; i < tot_a; i += blockDim.x) {
        int p = i / CA_vec;
        int cv = i % CA_vec;
        int cb = cv * 8;
        uint4 out_v;
        uint16_t* dst = reinterpret_cast<uint16_t*>(&out_v);
        const uint16_t* po = sm_o + p * CO_pad;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int c = cb + k;
            dst[k] = (c < CA_real) ? po[c] : 0;
        }
        DA[(size_t)p_base * CA_vec + i] = out_v;
    }
    int tot_b = n_pix * CB_vec;
    for (int i = tid; i < tot_b; i += blockDim.x) {
        int p = i / CB_vec;
        int cv = i % CB_vec;
        int cb = cv * 8;
        uint4 out_v;
        uint16_t* dst = reinterpret_cast<uint16_t*>(&out_v);
        const uint16_t* po = sm_o + p * CO_pad + CA_real;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int c = cb + k;
            dst[k] = (c < CB_real) ? po[c] : 0;
        }
        DB[(size_t)p_base * CB_vec + i] = out_v;
    }
}

// =============================================================================
// 4. Direct shared-memory 3x3 Conv for Ci_real=2 (sens_net 2->8 & cascade 2->18)
// =============================================================================

template <typename T, int CO_REAL, int CO_PAD>
__global__ void conv3x3_ci2_fwd_kernel(
    const uint4* __restrict__ X,   // [B, H, W, 1] (only ch 0,1 active!)
    const float* __restrict__ W_f, // [9, 2, CO_REAL]
    uint4* __restrict__ Y,         // [B, H, W, CO_PAD/8]
    int H, int W
) {
    constexpr int TH = 8, TW = 32;
    constexpr int SH = TH + 2, SW = TW + 2;
    constexpr int CO_VEC = CO_PAD / 8;

    int bx = blockIdx.x, by = blockIdx.y, b = blockIdx.z;
    int tid = threadIdx.x;
    int ty = tid / TW, tx = tid % TW;

    __shared__ float2 sm_x[SH][SW];
    __shared__ float sm_w[9 * 2 * CO_REAL];

    constexpr int W_TOT = 9 * 2 * CO_REAL;
    for (int i = tid; i < W_TOT; i += 256) sm_w[i] = W_f[i];

    int h0 = by * TH - 1, w0 = bx * TW - 1;
    const uint4* X_b = X + (size_t)b * H * W;
    using V2 = typename HalfTraits<T>::Vec2;
    for (int idx = tid; idx < SH * SW; idx += 256) {
        int sh = idx / SW, sw = idx % SW;
        int ih = h0 + sh, iw = w0 + sw;
        if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
            const V2* xp2 = reinterpret_cast<const V2*>(X_b + (size_t)ih * W + iw);
            sm_x[sh][sw] = HalfTraits<T>::to_float2(xp2[0]);
        } else {
            sm_x[sh][sw] = make_float2(0.f, 0.f);
        }
    }
    __syncthreads();

    int oh = by * TH + ty, ow = bx * TW + tx;
    if (oh >= H || ow >= W) return;

    float acc[CO_PAD];
    #pragma unroll
    for (int co = 0; co < CO_PAD; ++co) acc[co] = 0.0f;

    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        #pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
            float2 xv = sm_x[ty + kh][tx + kw];
            const float* w0p = sm_w + ((kh * 3 + kw) * 2 + 0) * CO_REAL;
            const float* w1p = sm_w + ((kh * 3 + kw) * 2 + 1) * CO_REAL;
            #pragma unroll
            for (int co = 0; co < CO_REAL; ++co) {
                acc[co] = fmaf(xv.x, w0p[co], fmaf(xv.y, w1p[co], acc[co]));
            }
        }
    }

    uint4* Y_b = Y + ((size_t)b * H * W + (size_t)oh * W + ow) * CO_VEC;
    #pragma unroll
    for (int cv = 0; cv < CO_VEC; ++cv) {
        Y_b[cv] = pack_x8<T>(acc + cv * 8);
    }
}

template <typename T, int CO_REAL, int CO_PAD>
__global__ void conv3x3_ci2_dgrad_kernel(
    const uint4* __restrict__ DY,   // [B, H, W, CO_PAD/8]
    const float* __restrict__ W_ft, // [9, CO_REAL, 2] (flipped spatially)
    uint4* __restrict__ DX,         // [B, H, W, 1] (ch0, ch1, 0..0)
    int H, int W
) {
    constexpr int TH = 8, TW = 32;
    constexpr int SH = TH + 2, SW = TW + 2;
    constexpr int CO_VEC = CO_PAD / 8;
    constexpr int REAL_VECS = (CO_REAL + 7) / 8;

    int bx = blockIdx.x, by = blockIdx.y, b = blockIdx.z;
    int tid = threadIdx.x;
    int ty = tid / TW, tx = tid % TW;

    __shared__ T sm_dy[SH][SW][CO_REAL];
    __shared__ float sm_w[9 * CO_REAL * 2];

    constexpr int W_TOT = 9 * CO_REAL * 2;
    for (int i = tid; i < W_TOT; i += 256) sm_w[i] = W_ft[i];

    int h0 = by * TH - 1, w0 = bx * TW - 1;
    const uint4* DY_b = DY + (size_t)b * H * W * CO_VEC;
    T zero_t = HalfTraits<T>::from_float(0.0f);

    for (int idx = tid; idx < SH * SW; idx += 256) {
        int sh = idx / SW, sw = idx % SW;
        int ih = h0 + sh, iw = w0 + sw;
        if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
            size_t off = ((size_t)ih * W + iw) * CO_VEC;
            #pragma unroll
            for (int cv = 0; cv < REAL_VECS; ++cv) {
                uint4 v = DY_b[off + cv];
                const T* p = reinterpret_cast<const T*>(&v);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int c = cv * 8 + k;
                    if (c < CO_REAL) sm_dy[sh][sw][c] = p[k];
                }
            }
        } else {
            #pragma unroll
            for (int c = 0; c < CO_REAL; ++c) sm_dy[sh][sw][c] = zero_t;
        }
    }
    __syncthreads();

    int oh = by * TH + ty, ow = bx * TW + tx;
    if (oh >= H || ow >= W) return;

    float a0 = 0.f, a1 = 0.f;
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        #pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
            const float* wp = sm_w + (kh * 3 + kw) * CO_REAL * 2;
            #pragma unroll
            for (int co = 0; co < CO_REAL; ++co) {
                float dyv = HalfTraits<T>::to_float(sm_dy[ty + kh][tx + kw][co]);
                a0 = fmaf(dyv, wp[co * 2 + 0], a0);
                a1 = fmaf(dyv, wp[co * 2 + 1], a1);
            }
        }
    }

    float out[8] = {a0, a1, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    DX[(size_t)b * H * W + (size_t)oh * W + ow] = pack_x8<T>(out);
}

template <typename T, int CO_REAL, int CO_PAD>
__global__ void conv3x3_ci2_wgrad_kernel(
    const uint4* __restrict__ X,   // [B, H, W, 1]
    const uint4* __restrict__ DY,  // [B, H, W, CO_PAD/8]
    float* __restrict__ P_dw,      // [B * num_hs, CO_REAL, 2, 9]
    int H, int W, int chunk_h, int num_hs
) {
    constexpr int CO_VEC = CO_PAD / 8;
    constexpr int REAL_VECS = (CO_REAL + 7) / 8;
    int b = blockIdx.x, hs = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;  // 0..7
    int lane = tid & 31;

    int h_lo = hs * chunk_h;
    int h_hi = min(h_lo + chunk_h, H);

    // smem: sm_x [3][W+2] float2 + sm_dy [W][CO_REAL] T
    extern __shared__ char sm_bytes[];
    int x_row = W + 2;
    float2* sm_x = reinterpret_cast<float2*>(sm_bytes);
    T* sm_dy = reinterpret_cast<T*>(sm_x + 3 * x_row);

    const uint4* X_b = X + (size_t)b * H * W;
    const uint4* DY_b = DY + (size_t)b * H * W * CO_VEC;
    using V2 = typename HalfTraits<T>::Vec2;

    auto load_x_row = [&](int slot, int ih) {
        float2* dst = sm_x + slot * x_row;
        if (tid == 0) {
            dst[0] = make_float2(0.f, 0.f);
            dst[W + 1] = make_float2(0.f, 0.f);
        }
        if (ih >= 0 && ih < H) {
            for (int w = tid; w < W; w += 256) {
                const V2* xp2 = reinterpret_cast<const V2*>(X_b + (size_t)ih * W + w);
                dst[w + 1] = HalfTraits<T>::to_float2(xp2[0]);
            }
        } else {
            for (int w = tid; w < W; w += 256) dst[w + 1] = make_float2(0.f, 0.f);
        }
    };

    load_x_row(0, h_lo - 1);
    load_x_row(1, h_lo);
    __syncthreads();

    // Each warp handles up to 3 output channels: co = warp, warp+8, warp+16 (< CO_REAL)
    constexpr int MAX_CO_PER_WARP = (CO_REAL + 7) / 8;
    float dw[MAX_CO_PER_WARP][2][9];
    #pragma unroll
    for (int m = 0; m < MAX_CO_PER_WARP; ++m)
        #pragma unroll
        for (int ci = 0; ci < 2; ++ci)
            #pragma unroll
            for (int k = 0; k < 9; ++k) dw[m][ci][k] = 0.f;

    int s_prev = 0, s_curr = 1, s_next = 2;
    for (int h = h_lo; h < h_hi; ++h) {
        load_x_row(s_next, h + 1);
        for (int w = tid; w < W; w += 256) {
            size_t off = ((size_t)h * W + w) * CO_VEC;
            T* dst = sm_dy + w * CO_REAL;
            #pragma unroll
            for (int cv = 0; cv < REAL_VECS; ++cv) {
                uint4 dv = DY_b[off + cv];
                const T* dp = reinterpret_cast<const T*>(&dv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int c = cv * 8 + k;
                    if (c < CO_REAL) dst[c] = dp[k];
                }
            }
        }
        __syncthreads();

        const float2* rx0 = sm_x + s_prev * x_row;
        const float2* rx1 = sm_x + s_curr * x_row;
        const float2* rx2 = sm_x + s_next * x_row;

        for (int w = lane; w < W; w += 32) {
            float2 x00 = rx0[w + 0], x01 = rx0[w + 1], x02 = rx0[w + 2];
            float2 x10 = rx1[w + 0], x11 = rx1[w + 1], x12 = rx1[w + 2];
            float2 x20 = rx2[w + 0], x21 = rx2[w + 1], x22 = rx2[w + 2];
            #pragma unroll
            for (int m = 0; m < MAX_CO_PER_WARP; ++m) {
                int co = warp + m * 8;
                if (co < CO_REAL) {
                    float dy_v = HalfTraits<T>::to_float(sm_dy[w * CO_REAL + co]);
                    dw[m][0][0] = fmaf(dy_v, x00.x, dw[m][0][0]); dw[m][1][0] = fmaf(dy_v, x00.y, dw[m][1][0]);
                    dw[m][0][1] = fmaf(dy_v, x01.x, dw[m][0][1]); dw[m][1][1] = fmaf(dy_v, x01.y, dw[m][1][1]);
                    dw[m][0][2] = fmaf(dy_v, x02.x, dw[m][0][2]); dw[m][1][2] = fmaf(dy_v, x02.y, dw[m][1][2]);
                    dw[m][0][3] = fmaf(dy_v, x10.x, dw[m][0][3]); dw[m][1][3] = fmaf(dy_v, x10.y, dw[m][1][3]);
                    dw[m][0][4] = fmaf(dy_v, x11.x, dw[m][0][4]); dw[m][1][4] = fmaf(dy_v, x11.y, dw[m][1][4]);
                    dw[m][0][5] = fmaf(dy_v, x12.x, dw[m][0][5]); dw[m][1][5] = fmaf(dy_v, x12.y, dw[m][1][5]);
                    dw[m][0][6] = fmaf(dy_v, x20.x, dw[m][0][6]); dw[m][1][6] = fmaf(dy_v, x20.y, dw[m][1][6]);
                    dw[m][0][7] = fmaf(dy_v, x21.x, dw[m][0][7]); dw[m][1][7] = fmaf(dy_v, x21.y, dw[m][1][7]);
                    dw[m][0][8] = fmaf(dy_v, x22.x, dw[m][0][8]); dw[m][1][8] = fmaf(dy_v, x22.y, dw[m][1][8]);
                }
            }
        }
        __syncthreads();
        int tmp = s_prev; s_prev = s_curr; s_curr = s_next; s_next = tmp;
    }

    int bid = b * num_hs + hs;
    for (int m = 0; m < MAX_CO_PER_WARP; ++m) {
        int co = warp + m * 8;
        if (co < CO_REAL) {
            float* out_co = P_dw + ((size_t)bid * CO_REAL + co) * 18;
            for (int ci = 0; ci < 2; ++ci) {
                for (int k = 0; k < 9; ++k) {
                    float val = dw[m][ci][k];
                    for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffff, val, off);
                    if (lane == 0) out_co[ci * 9 + k] = val;
                }
            }
        }
    }
}

// =============================================================================
// 5. Fused K-space, Sensitivity, NormUnet & DC Update kernels (templated BF16/FP16)
// =============================================================================

__global__ void sens_reduce_stats_kernel(
    const float2* __restrict__ img_c,
    const float2* __restrict__ sens_c,
    float2* __restrict__ red_c,
    float* __restrict__ P_mu,
    float* __restrict__ P_m2,
    float* __restrict__ P_cnt,
    int C, int HW, int chunk_hw, int num_s
) {
    int b = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    int hw_lo = s * chunk_hw, hw_hi = min(hw_lo + chunk_hw, HW);
    int cnt = max(hw_hi - hw_lo, 0);

    size_t b_coil_base = (size_t)b * C * HW;
    float2* red_b = red_c + (size_t)b * HW;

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
            sm_ref[0] = rr; sm_ref[1] = ri;
        } else {
            sm_ref[0] = 0.f; sm_ref[1] = 0.f;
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
        float d0 = rr - ref0, d1 = ri - ref1;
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
    __shared__ float sm_red[8 * 4];
    if (lane == 0) {
        sm_red[warp * 4 + 0] = s1_0; sm_red[warp * 4 + 1] = s2_0;
        sm_red[warp * 4 + 2] = s1_1; sm_red[warp * 4 + 3] = s2_1;
    }
    __syncthreads();
    if (tid == 0) {
        float t10 = 0.f, t20 = 0.f, t11 = 0.f, t21 = 0.f;
        for (int w = 0; w < nwarps; ++w) {
            t10 += sm_red[w * 4 + 0]; t20 += sm_red[w * 4 + 1];
            t11 += sm_red[w * 4 + 2]; t21 += sm_red[w * 4 + 3];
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

template <typename T>
__global__ void norm_pad8_apply_kernel(
    const float2* __restrict__ red_c,
    const float* __restrict__ P_mu,
    const float* __restrict__ P_m2,
    const float* __restrict__ P_cnt,
    uint4* __restrict__ x_in,
    float* __restrict__ Mean,
    float* __restrict__ Std,
    int HW, int chunk_hw, int num_s, float scale
) {
    int b = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    __shared__ float sm_m[2];
    __shared__ float sm_inv_s[2];
    if (tid < 2) {
        int c = tid;
        float inv_hw = 1.0f / (float)HW;
        float inv_hw_m1 = 1.0f / (float)(HW - 1);
        float mu = 0.f;
        for (int j = 0; j < num_s; ++j) mu += P_cnt[(size_t)b * num_s + j] * P_mu[((size_t)b * num_s + j) * 2 + c];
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
            Mean[(size_t)b * 2 + c] = mu * scale;
            Std[(size_t)b * 2 + c] = st * scale;
        }
    }
    __syncthreads();

    float m0 = sm_m[0], m1 = sm_m[1], is0 = sm_inv_s[0], is1 = sm_inv_s[1];
    int hw_lo = s * chunk_hw, hw_hi = min(hw_lo + chunk_hw, HW);
    const float2* red_b = red_c + (size_t)b * HW;
    uint4* x_b = x_in + (size_t)b * HW;

    for (int p = hw_lo + tid; p < hw_hi; p += blockDim.x) {
        float2 rv = red_b[p];
        float vals[8] = {(rv.x - m0) * is0, (rv.y - m1) * is1, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        x_b[p] = pack_x8<T>(vals);
    }
}

template <typename T>
__global__ void sens_reduce_norm_bwd_reduce_kernel(
    const float2* __restrict__ red_c,
    const uint4* __restrict__ dx_in,
    const float* __restrict__ Mean,
    const float* __restrict__ Std,
    float* __restrict__ P_s,
    int HW, int chunk_hw, int num_s, float scale
) {
    int b = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    float inv_scale = 1.0f / scale;
    float m0 = Mean[(size_t)b * 2 + 0] * inv_scale, m1 = Mean[(size_t)b * 2 + 1] * inv_scale;
    float is0 = scale / Std[(size_t)b * 2 + 0], is1 = scale / Std[(size_t)b * 2 + 1];

    int hw_lo = s * chunk_hw, hw_hi = min(hw_lo + chunk_hw, HW);
    const float2* red_b = red_c + (size_t)b * HW;
    using V2 = typename HalfTraits<T>::Vec2;
    const V2* dx_b = reinterpret_cast<const V2*>(dx_in + (size_t)b * HW);

    float sdx0 = 0.f, sdxz0 = 0.f, sdx1 = 0.f, sdxz1 = 0.f;
    for (int p = hw_lo + tid; p < hw_hi; p += blockDim.x) {
        float2 rv = red_b[p];
        float2 dx = HalfTraits<T>::to_float2(dx_b[(size_t)p * 4]);
        dx.x *= HalfTraits<T>::inv_grad_scale;
        dx.y *= HalfTraits<T>::inv_grad_scale;
        float z0 = (rv.x - m0) * is0;
        float z1 = (rv.y - m1) * is1;
        sdx0 += dx.x; sdxz0 += dx.x * z0;
        sdx1 += dx.y; sdxz1 += dx.y * z1;
    }

    int lane = tid & 31, warp = tid >> 5, nwarps = blockDim.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        sdx0  += __shfl_down_sync(0xffffffff, sdx0, off);
        sdxz0 += __shfl_down_sync(0xffffffff, sdxz0, off);
        sdx1  += __shfl_down_sync(0xffffffff, sdx1, off);
        sdxz1 += __shfl_down_sync(0xffffffff, sdxz1, off);
    }
    __shared__ float sm[8 * 4];
    if (lane == 0) {
        sm[warp * 4 + 0] = sdx0; sm[warp * 4 + 1] = sdxz0;
        sm[warp * 4 + 2] = sdx1; sm[warp * 4 + 3] = sdxz1;
    }
    __syncthreads();
    if (tid < 4) {
        float tot = 0.f;
        for (int w = 0; w < nwarps; ++w) tot += sm[w * 4 + tid];
        P_s[((size_t)b * num_s + s) * 4 + tid] = tot;
    }
}

template <typename T>
__global__ void sens_reduce_norm_bwd_apply_kernel(
    const float2* __restrict__ img_c,
    const float2* __restrict__ sens_c,
    const float2* __restrict__ red_c,
    const uint4* __restrict__ dx_in,
    const float* __restrict__ Mean,
    const float* __restrict__ Std,
    const float* __restrict__ d_mean,
    const float* __restrict__ d_std,
    const float* __restrict__ P_s,
    float2* __restrict__ d_img_c,
    float2* __restrict__ d_sens_c,
    int C, int HW, int chunk_hw, int num_s, float scale, bool accum_d_sens
) {
    int b = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    __shared__ float sm_c[4];
    __shared__ float sm_ms[4];
    if (tid < 2) {
        int c = tid;
        float sdx = 0.f, sdxz = 0.f;
        for (int j = 0; j < num_s; ++j) {
            sdx  += P_s[((size_t)b * num_s + j) * 4 + c * 2 + 0];
            sdxz += P_s[((size_t)b * num_s + j) * 4 + c * 2 + 1];
        }
        float inv_scale = 1.0f / scale;
        float m_raw = Mean[(size_t)b * 2 + c] * inv_scale;
        float is_raw = scale / Std[(size_t)b * 2 + c];
        float dm_raw = d_mean[(size_t)b * 2 + c] * scale;
        float ds_raw = d_std[(size_t)b * 2 + c] * scale;
        sm_c[c * 2 + 0] = (dm_raw - sdx * is_raw) / (float)HW;
        sm_c[c * 2 + 1] = (ds_raw - sdxz * is_raw) / (float)(HW - 1);
        sm_ms[c * 2 + 0] = m_raw;
        sm_ms[c * 2 + 1] = is_raw;
    }
    __syncthreads();

    float c0 = sm_c[0], zc0 = sm_c[1], c1 = sm_c[2], zc1 = sm_c[3];
    float m0 = sm_ms[0], is0 = sm_ms[1], m1 = sm_ms[2], is1 = sm_ms[3];

    int hw_lo = s * chunk_hw, hw_hi = min(hw_lo + chunk_hw, HW);
    size_t b_coil_base = (size_t)b * C * HW;
    const float2* red_b = red_c + (size_t)b * HW;
    using V2 = typename HalfTraits<T>::Vec2;
    const V2* dx_b = reinterpret_cast<const V2*>(dx_in + (size_t)b * HW);

    for (int p = hw_lo + tid; p < hw_hi; p += blockDim.x) {
        float2 rv = red_b[p];
        float2 dx = HalfTraits<T>::to_float2(dx_b[(size_t)p * 4]);
        dx.x *= HalfTraits<T>::inv_grad_scale;
        dx.y *= HalfTraits<T>::inv_grad_scale;
        float z0 = (rv.x - m0) * is0;
        float z1 = (rv.y - m1) * is1;
        float dr_re = fmaf(dx.x, is0, fmaf(zc0, z0, c0));
        float dr_im = fmaf(dx.y, is1, fmaf(zc1, z1, c1));

        for (int c = 0; c < C; ++c) {
            size_t off = b_coil_base + (size_t)c * HW + p;
            float2 iv = img_c[off];
            float2 sv = sens_c[off];
            d_img_c[off] = make_float2(dr_re * sv.x - dr_im * sv.y, dr_re * sv.y + dr_im * sv.x);
            float ds_re = dr_re * iv.x + dr_im * iv.y;
            float ds_im = dr_re * iv.y - dr_im * iv.x;
            if (accum_d_sens) {
                float2 prev = d_sens_c[off];
                d_sens_c[off] = make_float2(prev.x + ds_re, prev.y + ds_im);
            } else {
                d_sens_c[off] = make_float2(ds_re, ds_im);
            }
        }
    }
}

template <typename T>
__global__ void unnorm_sens_expand_fwd_kernel(
    const typename HalfTraits<T>::Vec2* __restrict__ x_out,
    const float* __restrict__ Mean,
    const float* __restrict__ Std,
    const float2* __restrict__ sens_c,
    float2* __restrict__ exp_c,
    int B, int C, int HW, float scale
) {
    size_t total = (size_t)B * HW;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx / HW, p = idx % HW;

    float2 xo = HalfTraits<T>::to_float2(x_out[idx]);
    float u_re = fmaf(xo.x, Std[b * 2 + 0], Mean[b * 2 + 0]) * scale;
    float u_im = fmaf(xo.y, Std[b * 2 + 1], Mean[b * 2 + 1]) * scale;

    size_t b_coil_base = (size_t)b * C * HW;
    for (int c = 0; c < C; ++c) {
        size_t off = b_coil_base + (size_t)c * HW + p;
        float2 sv = sens_c[off];
        exp_c[off] = make_float2(u_re * sv.x - u_im * sv.y, u_re * sv.y + u_im * sv.x);
    }
}

template <typename T>
__global__ void unnorm_sens_expand_bwd_kernel(
    const typename HalfTraits<T>::Vec2* __restrict__ x_out,
    const float* __restrict__ Mean,
    const float* __restrict__ Std,
    const float2* __restrict__ sens_c,
    const float2* __restrict__ d_exp_c,
    typename HalfTraits<T>::Vec2* __restrict__ d_x_out,
    float2* __restrict__ d_sens_c,
    float* __restrict__ P_ms,
    int C, int HW, int chunk_hw, int num_s, float scale, bool accum_d_sens
) {
    int b = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    float m0 = Mean[b * 2 + 0], m1 = Mean[b * 2 + 1];
    float st0 = Std[b * 2 + 0], st1 = Std[b * 2 + 1];

    int hw_lo = s * chunk_hw, hw_hi = min(hw_lo + chunk_hw, HW);
    size_t b_coil_base = (size_t)b * C * HW;
    size_t b_pix_base  = (size_t)b * HW;

    float dm0 = 0.f, ds0 = 0.f, dm1 = 0.f, ds1 = 0.f;
    for (int p = hw_lo + tid; p < hw_hi; p += blockDim.x) {
        float2 xo = HalfTraits<T>::to_float2(x_out[b_pix_base + p]);
        float u_re = fmaf(xo.x, st0, m0) * scale;
        float u_im = fmaf(xo.y, st1, m1) * scale;

        float du_re = 0.f, du_im = 0.f;
        for (int c = 0; c < C; ++c) {
            size_t off = b_coil_base + (size_t)c * HW + p;
            float2 sv = sens_c[off];
            float2 de = d_exp_c[off];
            du_re = fmaf(de.x, sv.x, fmaf(de.y, sv.y, du_re));
            du_im = fmaf(de.y, sv.x, fmaf(-de.x, sv.y, du_im));
            float ds_re = de.x * u_re + de.y * u_im;
            float ds_im = de.y * u_re - de.x * u_im;
            if (accum_d_sens) {
                float2 prev = d_sens_c[off];
                d_sens_c[off] = make_float2(prev.x + ds_re, prev.y + ds_im);
            } else {
                d_sens_c[off] = make_float2(ds_re, ds_im);
            }
        }
        du_re *= scale;
        du_im *= scale;
        d_x_out[b_pix_base + p] = HalfTraits<T>::from_float2(
            du_re * st0 * HalfTraits<T>::grad_scale,
            du_im * st1 * HalfTraits<T>::grad_scale
        );
        dm0 += du_re; ds0 += du_re * xo.x;
        dm1 += du_im; ds1 += du_im * xo.y;
    }

    int lane = tid & 31, warp = tid >> 5, nwarps = blockDim.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        dm0 += __shfl_down_sync(0xffffffff, dm0, off);
        ds0 += __shfl_down_sync(0xffffffff, ds0, off);
        dm1 += __shfl_down_sync(0xffffffff, dm1, off);
        ds1 += __shfl_down_sync(0xffffffff, ds1, off);
    }
    __shared__ float sm[8 * 4];
    if (lane == 0) {
        sm[warp * 4 + 0] = dm0; sm[warp * 4 + 1] = ds0;
        sm[warp * 4 + 2] = dm1; sm[warp * 4 + 3] = ds1;
    }
    __syncthreads();
    if (tid < 4) {
        float tot = 0.f;
        for (int w = 0; w < nwarps; ++w) tot += sm[w * 4 + tid];
        P_ms[((size_t)b * num_s + s) * 4 + tid] = tot;
    }
}

// 128-bit float4 vectorized DC update (2 complex64 per thread!)
__global__ void dc_update_fwd_kernel(
    const float4* __restrict__ cur,
    const float4* __restrict__ ref,
    const float4* __restrict__ mod,
    const float2* __restrict__ mask_u,  // [B, W/2]
    const float* __restrict__ dc_w,
    float4* __restrict__ out,
    int B, int C, int H, int W2, float mod_sign
) {
    size_t total = (size_t)B * C * H * W2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int w2 = idx % W2;
    int b = idx / ((size_t)C * H * W2);
    float dw = dc_w[0];
    float2 m2 = mask_u[(size_t)b * W2 + w2];
    float mw0 = m2.x * dw, mw1 = m2.y * dw;

    float4 cv = cur[idx], rv = ref[idx], mv = mod[idx];
    out[idx] = make_float4(
        cv.x - (cv.x - rv.x) * mw0 + mod_sign * mv.x,
        cv.y - (cv.y - rv.y) * mw0 + mod_sign * mv.y,
        cv.z - (cv.z - rv.z) * mw1 + mod_sign * mv.z,
        cv.w - (cv.w - rv.w) * mw1 + mod_sign * mv.w
    );
}

__global__ void dc_update_bwd_kernel(
    const float4* __restrict__ cur,
    const float4* __restrict__ ref,
    const float4* __restrict__ d_out,
    const float2* __restrict__ mask_u,
    const float* __restrict__ dc_w,
    float4* __restrict__ d_cur,
    float4* __restrict__ d_mod,
    float* __restrict__ P_dw,
    int B, int C, int H, int W2, size_t chunk
) {
    int bid = blockIdx.x, tid = threadIdx.x;
    size_t total = (size_t)B * C * H * W2;
    size_t lo = (size_t)bid * chunk;
    size_t hi = min(lo + chunk, total);
    size_t chw2 = (size_t)C * H * W2;

    float w_val = dc_w[0];
    float acc_dw = 0.f;

    for (size_t idx = lo + tid; idx < hi; idx += blockDim.x) {
        int w2 = idx % W2;
        int b = idx / chw2;
        float2 m2 = mask_u[(size_t)b * W2 + w2];
        float s0 = 1.0f - m2.x * w_val;
        float s1 = 1.0f - m2.y * w_val;

        float4 d = d_out[idx];
        d_cur[idx] = make_float4(d.x * s0, d.y * s0, d.z * s1, d.w * s1);
        if (d_mod != nullptr) {
            d_mod[idx] = make_float4(-d.x, -d.y, -d.z, -d.w);
        }
        if (m2.x != 0.0f || m2.y != 0.0f) {
            float4 cv = cur[idx], rv = ref[idx];
            acc_dw -= m2.x * (d.x * (cv.x - rv.x) + d.y * (cv.y - rv.y))
                    + m2.y * (d.z * (cv.z - rv.z) + d.w * (cv.w - rv.w));
        }
    }

    int lane = tid & 31, warp = tid >> 5, nwarps = blockDim.x >> 5;
    for (int off = 16; off > 0; off >>= 1) acc_dw += __shfl_down_sync(0xffffffff, acc_dw, off);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = acc_dw;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        for (int w = 0; w < nwarps; ++w) tot += sm[w];
        P_dw[bid] = tot;
    }
}

__global__ void complex_norm_stats_kernel(
    const float2* __restrict__ x_c,
    float* __restrict__ P_mu,
    float* __restrict__ P_m2,
    float* __restrict__ P_cnt,
    int HW, int chunk_hw, int num_s
) {
    int n = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    int hw_lo = s * chunk_hw, hw_hi = min(hw_lo + chunk_hw, HW);
    int cnt = max(hw_hi - hw_lo, 0);
    const float2* xn = x_c + (size_t)n * HW;

    float2 ref = (cnt > 0) ? xn[hw_lo] : make_float2(0.f, 0.f);
    float s1_0 = 0.f, s2_0 = 0.f, s1_1 = 0.f, s2_1 = 0.f;
    for (int p = hw_lo + tid; p < hw_hi; p += blockDim.x) {
        float2 v = xn[p];
        float d0 = v.x - ref.x, d1 = v.y - ref.y;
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

template <typename T>
__global__ void sens_unnorm_rss_div_fwd_kernel(
    const typename HalfTraits<T>::Vec2* __restrict__ x_out,
    const float* __restrict__ Mean,
    const float* __restrict__ Std,
    float2* __restrict__ sens_c,
    float* __restrict__ inv_rss_out,
    int B, int C, int HW
) {
    size_t total = (size_t)B * HW;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx / HW, p = idx % HW;

    float ur[16], ui[16], ss = 0.f;
    for (int c = 0; c < C; ++c) {
        int bc = b * C + c;
        float2 xo = HalfTraits<T>::to_float2(x_out[(size_t)bc * HW + p]);
        float r = fmaf(xo.x, Std[bc * 2 + 0], Mean[bc * 2 + 0]);
        float i = fmaf(xo.y, Std[bc * 2 + 1], Mean[bc * 2 + 1]);
        ur[c] = r; ui[c] = i;
        ss = fmaf(r, r, fmaf(i, i, ss));
    }
    float inv_r = rsqrtf(ss);
    inv_rss_out[idx] = inv_r;
    size_t b_coil_base = (size_t)b * C * HW;
    for (int c = 0; c < C; ++c) {
        sens_c[b_coil_base + (size_t)c * HW + p] = make_float2(ur[c] * inv_r, ui[c] * inv_r);
    }
}

template <typename T>
__global__ void sens_unnorm_rss_div_bwd_kernel(
    const float2* __restrict__ sens_c,
    const float* __restrict__ inv_rss,
    const float2* __restrict__ d_sens_c,
    const float* __restrict__ Std,
    typename HalfTraits<T>::Vec2* __restrict__ d_x_out,
    int B, int C, int HW
) {
    size_t total = (size_t)B * HW;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx / HW, p = idx % HW;

    float inv_r = inv_rss[idx];
    size_t b_coil_base = (size_t)b * C * HW;
    float dot = 0.f, yr[16], yi[16], dr[16], di[16];
    for (int c = 0; c < C; ++c) {
        size_t off = b_coil_base + (size_t)c * HW + p;
        float2 yv = sens_c[off], dv = d_sens_c[off];
        yr[c] = yv.x; yi[c] = yv.y; dr[c] = dv.x; di[c] = dv.y;
        dot = fmaf(dv.x, yv.x, fmaf(dv.y, yv.y, dot));
    }
    for (int c = 0; c < C; ++c) {
        int bc = b * C + c;
        float dur = inv_r * (dr[c] - yr[c] * dot);
        float dui = inv_r * (di[c] - yi[c] * dot);
        d_x_out[(size_t)bc * HW + p] = HalfTraits<T>::from_float2(
            dur * Std[bc * 2 + 0] * HalfTraits<T>::grad_scale,
            dui * Std[bc * 2 + 1] * HalfTraits<T>::grad_scale
        );
    }
}

__global__ void final_rss_fwd_kernel(
    const float2* __restrict__ img_c, float* __restrict__ out,
    int B, int C, int HW, float scale
) {
    size_t total = (size_t)B * HW;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx / HW, p = idx % HW;
    size_t base = (size_t)b * C * HW;
    float ss = 0.f;
    for (int c = 0; c < C; ++c) {
        float2 v = img_c[base + (size_t)c * HW + p];
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
    }
    out[idx] = sqrtf(ss) * scale;
}

__global__ void final_rss_bwd_kernel(
    const float2* __restrict__ img_c, const float* __restrict__ rss, const float* __restrict__ d_out,
    float2* __restrict__ d_img_c, int B, int C, int HW, float scale
) {
    size_t total = (size_t)B * HW;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx / HW, p = idx % HW;
    float sc = (d_out[idx] * (scale * scale)) / rss[idx];
    size_t base = (size_t)b * C * HW;
    for (int c = 0; c < C; ++c) {
        size_t off = base + (size_t)c * HW + p;
        float2 v = img_c[off];
        d_img_c[off] = make_float2(v.x * sc, v.y * sc);
    }
}

// =============================================================================
// 6. Fused Separable 7x7 Box-Filter SSIMLoss
// =============================================================================

__global__ void ssim7_horiz_fwd_kernel(
    const float* __restrict__ X, const float* __restrict__ Y, float* __restrict__ H_buf,
    int B, int H, int W, int W_out
) {
    int wo = blockIdx.x * blockDim.x + threadIdx.x;
    int bh = blockIdx.y;
    if (wo >= W_out) return;
    int b = bh / H, h = bh % H;
    size_t in_row = ((size_t)b * H + h) * W + wo;
    float sx = 0.f, sy = 0.f, sxx = 0.f, syy = 0.f, sxy = 0.f;
    #pragma unroll
    for (int k = 0; k < 7; ++k) {
        float x = X[in_row + k], y = Y[in_row + k];
        sx += x; sy += y;
        sxx = fmaf(x, x, sxx); syy = fmaf(y, y, syy); sxy = fmaf(x, y, sxy);
    }
    size_t plane = (size_t)H * W_out;
    size_t base = (size_t)b * 5 * plane + (size_t)h * W_out + wo;
    H_buf[base + 0 * plane] = sx;  H_buf[base + 1 * plane] = sy;
    H_buf[base + 2 * plane] = sxx; H_buf[base + 3 * plane] = syy;
    H_buf[base + 4 * plane] = sxy;
}

__global__ void ssim7_vert_fwd_kernel(
    const float* __restrict__ H_buf, const float* __restrict__ data_range,
    float* __restrict__ S_out, float* __restrict__ G_buf,
    int B, int H, int H_out, int W_out, float k1, float k2, float cov_norm
) {
    int wo = blockIdx.x * blockDim.x + threadIdx.x;
    int bho = blockIdx.y;
    if (wo >= W_out) return;
    int b = bho / H_out, ho = bho % H_out;
    size_t plane = (size_t)H * W_out;
    size_t base = (size_t)b * 5 * plane + (size_t)ho * W_out + wo;
    float ux = 0.f, uy = 0.f, uxx = 0.f, uyy = 0.f, uxy = 0.f;
    #pragma unroll
    for (int k = 0; k < 7; ++k) {
        size_t off = base + (size_t)k * W_out;
        ux  += H_buf[off + 0 * plane]; uy  += H_buf[off + 1 * plane];
        uxx += H_buf[off + 2 * plane]; uyy += H_buf[off + 3 * plane];
        uxy += H_buf[off + 4 * plane];
    }
    constexpr float inv49 = 1.0f / 49.0f;
    ux *= inv49; uy *= inv49; uxx *= inv49; uyy *= inv49; uxy *= inv49;

    float dr = data_range[b];
    float C1 = (k1 * dr) * (k1 * dr), C2 = (k2 * dr) * (k2 * dr);
    float vx = cov_norm * (uxx - ux * ux), vy = cov_norm * (uyy - uy * uy), vxy = cov_norm * (uxy - ux * uy);
    float A1 = 2.0f * ux * uy + C1, A2 = 2.0f * vxy + C2;
    float B1 = ux * ux + uy * uy + C1, B2 = vx + vy + C2;
    float D = B1 * B2, S = (A1 * A2) / D;

    size_t o_plane = (size_t)H_out * W_out;
    S_out[(size_t)b * o_plane + (size_t)ho * W_out + wo] = S;

    float invD = 1.0f / D;
    float dA1 = A2 * invD, dA2 = A1 * invD, dB1 = -S / B1, dB2 = -S / B2;
    float g_ux  = (2.0f * uy * dA1 + 2.0f * ux * dB1 - 2.0f * cov_norm * uy * dA2 - 2.0f * cov_norm * ux * dB2) * inv49;
    float g_uxx = (cov_norm * dB2) * inv49;
    float g_uxy = (2.0f * cov_norm * dA2) * inv49;

    size_t g_base = (size_t)b * 3 * o_plane + (size_t)ho * W_out + wo;
    G_buf[g_base + 0 * o_plane] = g_ux;
    G_buf[g_base + 1 * o_plane] = g_uxx;
    G_buf[g_base + 2 * o_plane] = g_uxy;
}

__global__ void ssim7_vert_bwd_kernel(
    const float* __restrict__ G_buf, float* __restrict__ V_buf,
    int B, int H, int H_out, int W_out
) {
    int wo = blockIdx.x * blockDim.x + threadIdx.x;
    int bh = blockIdx.y;
    if (wo >= W_out) return;
    int b = bh / H, h = bh % H;
    int ho_lo = max(0, h - 6), ho_hi = min(H_out - 1, h);
    size_t o_plane = (size_t)H_out * W_out;
    size_t g_base = (size_t)b * 3 * o_plane + wo;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f;
    for (int ho = ho_lo; ho <= ho_hi; ++ho) {
        size_t off = g_base + (size_t)ho * W_out;
        s0 += G_buf[off + 0 * o_plane];
        s1 += G_buf[off + 1 * o_plane];
        s2 += G_buf[off + 2 * o_plane];
    }
    size_t v_plane = (size_t)H * W_out;
    size_t v_base = (size_t)b * 3 * v_plane + (size_t)h * W_out + wo;
    V_buf[v_base + 0 * v_plane] = s0;
    V_buf[v_base + 1 * v_plane] = s1;
    V_buf[v_base + 2 * v_plane] = s2;
}

__global__ void ssim7_horiz_bwd_kernel(
    const float* __restrict__ V_buf, const float* __restrict__ X, const float* __restrict__ Y,
    const float* __restrict__ d_loss, float* __restrict__ dX,
    int B, int H, int W, int W_out, float loss_scale
) {
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    int bh = blockIdx.y;
    if (w >= W) return;
    int b = bh / H, h = bh % H;
    int wo_lo = max(0, w - 6), wo_hi = min(W_out - 1, w);
    size_t v_plane = (size_t)H * W_out;
    size_t v_base = (size_t)b * 3 * v_plane + (size_t)h * W_out;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f;
    for (int wo = wo_lo; wo <= wo_hi; ++wo) {
        s0 += V_buf[v_base + 0 * v_plane + wo];
        s1 += V_buf[v_base + 1 * v_plane + wo];
        s2 += V_buf[v_base + 2 * v_plane + wo];
    }
    size_t idx = ((size_t)b * H + h) * W + w;
    dX[idx] = (d_loss[0] * loss_scale) * (s0 + 2.0f * X[idx] * s1 + Y[idx] * s2);
}

template <typename T>
__global__ void cast_pad_weight_fwd_kernel(
    const float* __restrict__ W, T* __restrict__ Out,
    int D0_r, int D1_r, int D0_p, int D1_p, int K
) {
    size_t total = (size_t)D0_p * K * D1_p;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int d1 = idx % D1_p;
    size_t tmp = idx / D1_p;
    int k = tmp % K;
    int d0 = tmp / K;
    if (d0 < D0_r && d1 < D1_r) {
        Out[idx] = HalfTraits<T>::from_float(W[((size_t)d0 * K + k) * D1_r + d1]);
    } else {
        Out[idx] = HalfTraits<T>::from_float(0.0f);
    }
}

template <typename T>
__global__ void unpad_cast_unscale_weight_bwd_kernel(
    const T* __restrict__ dW_pad, float* __restrict__ dW,
    int D0_r, int D1_r, int D0_p, int D1_p, int K
) {
    size_t total = (size_t)D0_r * K * D1_r;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int d1 = idx % D1_r;
    size_t tmp = idx / D1_r;
    int k = tmp % K;
    int d0 = tmp / K;
    dW[idx] = HalfTraits<T>::to_float(dW_pad[((size_t)d0 * K + k) * D1_p + d1]) * HalfTraits<T>::inv_grad_scale;
}

} // anonymous namespace

#define DISPATCH_HALF(is_fp16, FUNC, ...) \
    if (is_fp16) { FUNC<__half>(__VA_ARGS__); } else { FUNC<__nv_bfloat16>(__VA_ARGS__); }

extern "C" {

void launch_nhwc_in_lrelu_fwd(
    const void* x, void* y, float* rstd, float* p_mu, float* p_m2, float* p_cnt,
    int N, int HW, int C_vec, int c_real, int num_s, float eps, float neg_slope, bool is_fp16, cudaStream_t stream
) {
    if (HW <= 320 && N <= 16 && N * C_vec >= 108) {
        dim3 grid(N, C_vec);
        if (is_fp16) {
            nhwc_in_lrelu_fwd_small_kernel<__half><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(y), rstd, HW, C_vec, c_real, eps, neg_slope);
        } else {
            nhwc_in_lrelu_fwd_small_kernel<__nv_bfloat16><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(y), rstd, HW, C_vec, c_real, eps, neg_slope);
        }
        return;
    }
    int C_pad = C_vec * 8;
    int chunk_hw = (HW + num_s - 1) / num_s;
    dim3 grid(N, num_s);
    int threads = 256;
    if (is_fp16) {
        nhwc_in_lrelu_fwd_stats_kernel<__half><<<grid, threads, 256 * 8 * 2 * sizeof(float), stream>>>(
            reinterpret_cast<const uint4*>(x), p_mu, p_m2, p_cnt, HW, C_vec, c_real, chunk_hw, num_s);
        nhwc_in_lrelu_fwd_apply_kernel<__half><<<grid, threads, 2 * C_pad * sizeof(float), stream>>>(
            reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(y),
            p_mu, p_m2, p_cnt, rstd, HW, C_vec, c_real, chunk_hw, num_s, eps, neg_slope);
    } else {
        nhwc_in_lrelu_fwd_stats_kernel<__nv_bfloat16><<<grid, threads, 256 * 8 * 2 * sizeof(float), stream>>>(
            reinterpret_cast<const uint4*>(x), p_mu, p_m2, p_cnt, HW, C_vec, c_real, chunk_hw, num_s);
        nhwc_in_lrelu_fwd_apply_kernel<__nv_bfloat16><<<grid, threads, 2 * C_pad * sizeof(float), stream>>>(
            reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(y),
            p_mu, p_m2, p_cnt, rstd, HW, C_vec, c_real, chunk_hw, num_s, eps, neg_slope);
    }
}

void launch_nhwc_in_lrelu_bwd(
    const void* y, const void* dy, const float* rstd, void* dx, float* p_dz, float* p_dzz,
    int N, int HW, int C_vec, int c_real, int num_s, float neg_slope, bool is_fp16, cudaStream_t stream
) {
    float inv_ns = 1.0f / neg_slope;
    if (HW <= 320 && N <= 16 && N * C_vec >= 108) {
        dim3 grid(N, C_vec);
        if (is_fp16) {
            nhwc_in_lrelu_bwd_small_kernel<__half><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const uint4*>(y), reinterpret_cast<const uint4*>(dy), rstd,
                reinterpret_cast<uint4*>(dx), HW, C_vec, c_real, neg_slope, inv_ns);
        } else {
            nhwc_in_lrelu_bwd_small_kernel<__nv_bfloat16><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const uint4*>(y), reinterpret_cast<const uint4*>(dy), rstd,
                reinterpret_cast<uint4*>(dx), HW, C_vec, c_real, neg_slope, inv_ns);
        }
        return;
    }
    int C_pad = C_vec * 8;
    int chunk_hw = (HW + num_s - 1) / num_s;
    dim3 grid(N, num_s);
    int threads = 256;
    if (is_fp16) {
        nhwc_in_lrelu_bwd_reduce_kernel<__half><<<grid, threads, 256 * 8 * 2 * sizeof(float), stream>>>(
            reinterpret_cast<const uint4*>(y), reinterpret_cast<const uint4*>(dy),
            p_dz, p_dzz, HW, C_vec, c_real, chunk_hw, num_s, neg_slope, inv_ns);
        nhwc_in_lrelu_bwd_apply_kernel<__half><<<grid, threads, 3 * C_pad * sizeof(float), stream>>>(
            reinterpret_cast<const uint4*>(y), reinterpret_cast<const uint4*>(dy),
            p_dz, p_dzz, rstd, reinterpret_cast<uint4*>(dx), HW, C_vec, c_real, chunk_hw, num_s, neg_slope, inv_ns);
    } else {
        nhwc_in_lrelu_bwd_reduce_kernel<__nv_bfloat16><<<grid, threads, 256 * 8 * 2 * sizeof(float), stream>>>(
            reinterpret_cast<const uint4*>(y), reinterpret_cast<const uint4*>(dy),
            p_dz, p_dzz, HW, C_vec, c_real, chunk_hw, num_s, neg_slope, inv_ns);
        nhwc_in_lrelu_bwd_apply_kernel<__nv_bfloat16><<<grid, threads, 3 * C_pad * sizeof(float), stream>>>(
            reinterpret_cast<const uint4*>(y), reinterpret_cast<const uint4*>(dy),
            p_dz, p_dzz, rstd, reinterpret_cast<uint4*>(dx), HW, C_vec, c_real, chunk_hw, num_s, neg_slope, inv_ns);
    }
}

void launch_cast_pad_weight_fwd(
    const float* w, void* out, int D0_r, int D1_r, int D0_p, int D1_p, int K, bool is_fp16, cudaStream_t stream
) {
    size_t total = (size_t)D0_p * K * D1_p;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    if (is_fp16) {
        cast_pad_weight_fwd_kernel<__half><<<blocks, threads, 0, stream>>>(
            w, reinterpret_cast<__half*>(out), D0_r, D1_r, D0_p, D1_p, K);
    } else {
        cast_pad_weight_fwd_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
            w, reinterpret_cast<__nv_bfloat16*>(out), D0_r, D1_r, D0_p, D1_p, K);
    }
}

void launch_unpad_cast_unscale_weight_bwd(
    const void* dw_pad, float* dw, int D0_r, int D1_r, int D0_p, int D1_p, int K, bool is_fp16, cudaStream_t stream
) {
    size_t total = (size_t)D0_r * K * D1_r;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    if (is_fp16) {
        unpad_cast_unscale_weight_bwd_kernel<__half><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __half*>(dw_pad), dw, D0_r, D1_r, D0_p, D1_p, K);
    } else {
        unpad_cast_unscale_weight_bwd_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dw_pad), dw, D0_r, D1_r, D0_p, D1_p, K);
    }
}

void launch_nhwc_conv1x1_out2_fwd(
    const void* x, const float* w, const float* b, void* y, int NHW, int C_vec, int c_real, bool is_fp16, cudaStream_t stream
) {
    int threads = 256;
    int R = threads / C_vec;
    int blocks = (NHW + R - 1) / R;
    size_t smem = (C_vec > 1) ? (threads * 2 * sizeof(float)) : 0;
    if (is_fp16) {
        nhwc_conv1x1_out2_fwd_kernel<__half><<<blocks, threads, smem, stream>>>(
            reinterpret_cast<const uint4*>(x), w, b, reinterpret_cast<__half2*>(y), NHW, C_vec, c_real);
    } else {
        nhwc_conv1x1_out2_fwd_kernel<__nv_bfloat16><<<blocks, threads, smem, stream>>>(
            reinterpret_cast<const uint4*>(x), w, b, reinterpret_cast<__nv_bfloat162*>(y), NHW, C_vec, c_real);
    }
}

void launch_nhwc_conv1x1_out2_bwd(
    const void* x, const float* w, const void* dy, void* dx, float* pw, float* pb,
    int NHW, int C_vec, int c_real, int num_blocks, bool is_fp16, cudaStream_t stream
) {
    int chunk_p = (NHW + num_blocks - 1) / num_blocks;
    int threads = 256;
    size_t smem = 256 * 18 * sizeof(float);
    if (is_fp16) {
        nhwc_conv1x1_out2_bwd_kernel<__half><<<num_blocks, threads, smem, stream>>>(
            reinterpret_cast<const uint4*>(x), w, reinterpret_cast<const __half2*>(dy),
            reinterpret_cast<uint4*>(dx), pw, pb, NHW, C_vec, c_real, chunk_p);
    } else {
        nhwc_conv1x1_out2_bwd_kernel<__nv_bfloat16><<<num_blocks, threads, smem, stream>>>(
            reinterpret_cast<const uint4*>(x), w, reinterpret_cast<const __nv_bfloat162*>(dy),
            reinterpret_cast<uint4*>(dx), pw, pb, NHW, C_vec, c_real, chunk_p);
    }
}

void launch_nhwc_avgpool2x2_fwd(
    const void* x, void* y, int N, int H, int W, int Ho, int Wo, int C_vec, int c_real, bool is_fp16, cudaStream_t stream
) {
    size_t total = (size_t)N * Ho * Wo * C_vec;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    if (is_fp16) {
        nhwc_avgpool2x2_fwd_kernel<__half><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(y), N, H, W, Ho, Wo, C_vec, c_real);
    } else {
        nhwc_avgpool2x2_fwd_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(y), N, H, W, Ho, Wo, C_vec, c_real);
    }
}

void launch_nhwc_avgpool2x2_bwd(
    const void* dy, void* dx, int N, int H, int W, int Ho, int Wo, int C_vec, int c_real, bool is_fp16, cudaStream_t stream
) {
    size_t total = (size_t)N * Ho * Wo * C_vec;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    if (is_fp16) {
        nhwc_avgpool2x2_bwd_kernel<__half><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(dy), reinterpret_cast<uint4*>(dx), N, H, W, Ho, Wo, C_vec, c_real);
    } else {
        nhwc_avgpool2x2_bwd_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(dy), reinterpret_cast<uint4*>(dx), N, H, W, Ho, Wo, C_vec, c_real);
    }
}

void launch_nhwc_cat_pad_fwd(
    const void* a, const void* b, void* o,
    int NHW, int ca_pad, int cb_pad, int co_pad, int ca_real, int cb_real, cudaStream_t stream
) {
    int threads = 256;
    int cav = ca_pad / 8, cbv = cb_pad / 8, cov = co_pad / 8;
    if (ca_real == ca_pad && cb_real == cb_pad && co_pad == ca_pad + cb_pad) {
        size_t total = (size_t)NHW * cov;
        nhwc_cat_pad_aligned_fwd_kernel<<<(int)((total + threads - 1) / threads), threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(a), reinterpret_cast<const uint4*>(b),
            reinterpret_cast<uint4*>(o), NHW, cav, cbv, cov);
    } else {
        constexpr int P = 32;
        int blocks = (NHW + P - 1) / P;
        size_t smem = (size_t)P * (ca_pad + cb_pad) * sizeof(uint16_t);
        nhwc_cat_pad_smem_fwd_kernel<<<blocks, threads, smem, stream>>>(
            reinterpret_cast<const uint4*>(a), reinterpret_cast<const uint4*>(b),
            reinterpret_cast<uint4*>(o), NHW, cav, cbv, cov, ca_real, cb_real);
    }
}

void launch_nhwc_cat_pad_bwd(
    const void* do_t, void* da, void* db,
    int NHW, int ca_pad, int cb_pad, int co_pad, int ca_real, int cb_real, cudaStream_t stream
) {
    int threads = 256;
    int cav = ca_pad / 8, cbv = cb_pad / 8, cov = co_pad / 8;
    if (ca_real == ca_pad && cb_real == cb_pad && co_pad == ca_pad + cb_pad) {
        size_t total = (size_t)NHW * cov;
        nhwc_cat_pad_aligned_bwd_kernel<<<(int)((total + threads - 1) / threads), threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(do_t), reinterpret_cast<uint4*>(da),
            reinterpret_cast<uint4*>(db), NHW, cav, cbv, cov);
    } else {
        constexpr int P = 32;
        int blocks = (NHW + P - 1) / P;
        size_t smem = (size_t)P * co_pad * sizeof(uint16_t);
        nhwc_cat_pad_smem_bwd_kernel<<<blocks, threads, smem, stream>>>(
            reinterpret_cast<const uint4*>(do_t), reinterpret_cast<uint4*>(da),
            reinterpret_cast<uint4*>(db), NHW, cav, cbv, cov, ca_real, cb_real);
    }
}

void launch_conv3x3_ci2_fwd(
    const void* x, const float* wf, void* y, int B, int H, int W, int co_real, int co_pad, bool is_fp16, cudaStream_t stream
) {
    dim3 grid((W + 31) / 32, (H + 7) / 8, B);
    if (co_real == 8 && co_pad == 8) {
        if (is_fp16) conv3x3_ci2_fwd_kernel<__half, 8, 8><<<grid, 256, 0, stream>>>(reinterpret_cast<const uint4*>(x), wf, reinterpret_cast<uint4*>(y), H, W);
        else conv3x3_ci2_fwd_kernel<__nv_bfloat16, 8, 8><<<grid, 256, 0, stream>>>(reinterpret_cast<const uint4*>(x), wf, reinterpret_cast<uint4*>(y), H, W);
    } else if (co_real == 18 && co_pad == 24) {
        if (is_fp16) conv3x3_ci2_fwd_kernel<__half, 18, 24><<<grid, 256, 0, stream>>>(reinterpret_cast<const uint4*>(x), wf, reinterpret_cast<uint4*>(y), H, W);
        else conv3x3_ci2_fwd_kernel<__nv_bfloat16, 18, 24><<<grid, 256, 0, stream>>>(reinterpret_cast<const uint4*>(x), wf, reinterpret_cast<uint4*>(y), H, W);
    } else if (co_real == 18 && co_pad == 32) {
        if (is_fp16) conv3x3_ci2_fwd_kernel<__half, 18, 32><<<grid, 256, 0, stream>>>(reinterpret_cast<const uint4*>(x), wf, reinterpret_cast<uint4*>(y), H, W);
        else conv3x3_ci2_fwd_kernel<__nv_bfloat16, 18, 32><<<grid, 256, 0, stream>>>(reinterpret_cast<const uint4*>(x), wf, reinterpret_cast<uint4*>(y), H, W);
    }
}

void launch_conv3x3_ci2_bwd(
    const void* x, const float* wft, const void* dy, void* dx, float* p_dw,
    int B, int H, int W, int co_real, int co_pad, int num_hs, bool need_dx, bool is_fp16, cudaStream_t stream
) {
    if (need_dx) {
        dim3 grid((W + 31) / 32, (H + 7) / 8, B);
        if (co_real == 8 && co_pad == 8) {
            if (is_fp16) conv3x3_ci2_dgrad_kernel<__half, 8, 8><<<grid, 256, 0, stream>>>(reinterpret_cast<const uint4*>(dy), wft, reinterpret_cast<uint4*>(dx), H, W);
            else conv3x3_ci2_dgrad_kernel<__nv_bfloat16, 8, 8><<<grid, 256, 0, stream>>>(reinterpret_cast<const uint4*>(dy), wft, reinterpret_cast<uint4*>(dx), H, W);
        } else if (co_real == 18 && co_pad == 24) {
            if (is_fp16) conv3x3_ci2_dgrad_kernel<__half, 18, 24><<<grid, 256, 0, stream>>>(reinterpret_cast<const uint4*>(dy), wft, reinterpret_cast<uint4*>(dx), H, W);
            else conv3x3_ci2_dgrad_kernel<__nv_bfloat16, 18, 24><<<grid, 256, 0, stream>>>(reinterpret_cast<const uint4*>(dy), wft, reinterpret_cast<uint4*>(dx), H, W);
        } else if (co_real == 18 && co_pad == 32) {
            if (is_fp16) conv3x3_ci2_dgrad_kernel<__half, 18, 32><<<grid, 256, 0, stream>>>(reinterpret_cast<const uint4*>(dy), wft, reinterpret_cast<uint4*>(dx), H, W);
            else conv3x3_ci2_dgrad_kernel<__nv_bfloat16, 18, 32><<<grid, 256, 0, stream>>>(reinterpret_cast<const uint4*>(dy), wft, reinterpret_cast<uint4*>(dx), H, W);
        }
    }
    int chunk_h = (H + num_hs - 1) / num_hs;
    dim3 gw(B, num_hs);
    size_t smem = (size_t)3 * (W + 2) * sizeof(float2) + (size_t)W * co_real * sizeof(uint16_t);
    if (co_real == 8 && co_pad == 8) {
        if (is_fp16) conv3x3_ci2_wgrad_kernel<__half, 8, 8><<<gw, 256, smem, stream>>>(reinterpret_cast<const uint4*>(x), reinterpret_cast<const uint4*>(dy), p_dw, H, W, chunk_h, num_hs);
        else conv3x3_ci2_wgrad_kernel<__nv_bfloat16, 8, 8><<<gw, 256, smem, stream>>>(reinterpret_cast<const uint4*>(x), reinterpret_cast<const uint4*>(dy), p_dw, H, W, chunk_h, num_hs);
    } else if (co_real == 18 && co_pad == 24) {
        if (is_fp16) conv3x3_ci2_wgrad_kernel<__half, 18, 24><<<gw, 256, smem, stream>>>(reinterpret_cast<const uint4*>(x), reinterpret_cast<const uint4*>(dy), p_dw, H, W, chunk_h, num_hs);
        else conv3x3_ci2_wgrad_kernel<__nv_bfloat16, 18, 24><<<gw, 256, smem, stream>>>(reinterpret_cast<const uint4*>(x), reinterpret_cast<const uint4*>(dy), p_dw, H, W, chunk_h, num_hs);
    } else if (co_real == 18 && co_pad == 32) {
        if (is_fp16) conv3x3_ci2_wgrad_kernel<__half, 18, 32><<<gw, 256, smem, stream>>>(reinterpret_cast<const uint4*>(x), reinterpret_cast<const uint4*>(dy), p_dw, H, W, chunk_h, num_hs);
        else conv3x3_ci2_wgrad_kernel<__nv_bfloat16, 18, 32><<<gw, 256, smem, stream>>>(reinterpret_cast<const uint4*>(x), reinterpret_cast<const uint4*>(dy), p_dw, H, W, chunk_h, num_hs);
    }
}

void launch_sens_reduce_norm_pad8_fwd(
    const void* img_c, const void* sens_c, void* red_c, void* x_in,
    float* mean, float* std_out, float* p_mu, float* p_m2, float* p_cnt,
    int B, int C, int HW, int num_s, float scale, bool is_fp16, cudaStream_t stream
) {
    int chunk_hw = (HW + num_s - 1) / num_s;
    dim3 grid(B, num_s);
    int threads = 256;
    sens_reduce_stats_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(img_c), reinterpret_cast<const float2*>(sens_c),
        reinterpret_cast<float2*>(red_c), p_mu, p_m2, p_cnt, C, HW, chunk_hw, num_s);
    if (is_fp16) {
        norm_pad8_apply_kernel<__half><<<grid, threads, 0, stream>>>(
            reinterpret_cast<const float2*>(red_c), p_mu, p_m2, p_cnt,
            reinterpret_cast<uint4*>(x_in), mean, std_out, HW, chunk_hw, num_s, scale);
    } else {
        norm_pad8_apply_kernel<__nv_bfloat16><<<grid, threads, 0, stream>>>(
            reinterpret_cast<const float2*>(red_c), p_mu, p_m2, p_cnt,
            reinterpret_cast<uint4*>(x_in), mean, std_out, HW, chunk_hw, num_s, scale);
    }
}

void launch_sens_reduce_norm_pad8_bwd(
    const void* img_c, const void* sens_c, const void* red_c, const void* dx_in,
    const float* mean, const float* std_in, const float* d_mean, const float* d_std,
    float* p_s, void* d_img_c, void* d_sens_c,
    int B, int C, int HW, int num_s, float scale, bool is_fp16, bool accum_d_sens, cudaStream_t stream
) {
    int chunk_hw = (HW + num_s - 1) / num_s;
    dim3 grid(B, num_s);
    int threads = 256;
    if (is_fp16) {
        sens_reduce_norm_bwd_reduce_kernel<__half><<<grid, threads, 0, stream>>>(
            reinterpret_cast<const float2*>(red_c), reinterpret_cast<const uint4*>(dx_in),
            mean, std_in, p_s, HW, chunk_hw, num_s, scale);
        sens_reduce_norm_bwd_apply_kernel<__half><<<grid, threads, 0, stream>>>(
            reinterpret_cast<const float2*>(img_c), reinterpret_cast<const float2*>(sens_c),
            reinterpret_cast<const float2*>(red_c), reinterpret_cast<const uint4*>(dx_in),
            mean, std_in, d_mean, d_std, p_s,
            reinterpret_cast<float2*>(d_img_c), reinterpret_cast<float2*>(d_sens_c),
            C, HW, chunk_hw, num_s, scale, accum_d_sens);
    } else {
        sens_reduce_norm_bwd_reduce_kernel<__nv_bfloat16><<<grid, threads, 0, stream>>>(
            reinterpret_cast<const float2*>(red_c), reinterpret_cast<const uint4*>(dx_in),
            mean, std_in, p_s, HW, chunk_hw, num_s, scale);
        sens_reduce_norm_bwd_apply_kernel<__nv_bfloat16><<<grid, threads, 0, stream>>>(
            reinterpret_cast<const float2*>(img_c), reinterpret_cast<const float2*>(sens_c),
            reinterpret_cast<const float2*>(red_c), reinterpret_cast<const uint4*>(dx_in),
            mean, std_in, d_mean, d_std, p_s,
            reinterpret_cast<float2*>(d_img_c), reinterpret_cast<float2*>(d_sens_c),
            C, HW, chunk_hw, num_s, scale, accum_d_sens);
    }
}

void launch_unnorm_sens_expand_fwd(
    const void* x_out, const float* mean, const float* std_in, const void* sens_c, void* exp_c,
    int B, int C, int HW, float scale, bool is_fp16, cudaStream_t stream
) {
    size_t total = (size_t)B * HW;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    if (is_fp16) {
        unnorm_sens_expand_fwd_kernel<__half><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __half2*>(x_out), mean, std_in,
            reinterpret_cast<const float2*>(sens_c), reinterpret_cast<float2*>(exp_c), B, C, HW, scale);
    } else {
        unnorm_sens_expand_fwd_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(x_out), mean, std_in,
            reinterpret_cast<const float2*>(sens_c), reinterpret_cast<float2*>(exp_c), B, C, HW, scale);
    }
}

void launch_unnorm_sens_expand_bwd(
    const void* x_out, const float* mean, const float* std_in, const void* sens_c, const void* d_exp_c,
    void* d_x_out, void* d_sens_c, float* p_ms,
    int B, int C, int HW, int num_s, float scale, bool is_fp16, bool accum_d_sens, cudaStream_t stream
) {
    int chunk_hw = (HW + num_s - 1) / num_s;
    dim3 grid(B, num_s);
    int threads = 256;
    if (is_fp16) {
        unnorm_sens_expand_bwd_kernel<__half><<<grid, threads, 0, stream>>>(
            reinterpret_cast<const __half2*>(x_out), mean, std_in,
            reinterpret_cast<const float2*>(sens_c), reinterpret_cast<const float2*>(d_exp_c),
            reinterpret_cast<__half2*>(d_x_out), reinterpret_cast<float2*>(d_sens_c),
            p_ms, C, HW, chunk_hw, num_s, scale, accum_d_sens);
    } else {
        unnorm_sens_expand_bwd_kernel<__nv_bfloat16><<<grid, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(x_out), mean, std_in,
            reinterpret_cast<const float2*>(sens_c), reinterpret_cast<const float2*>(d_exp_c),
            reinterpret_cast<__nv_bfloat162*>(d_x_out), reinterpret_cast<float2*>(d_sens_c),
            p_ms, C, HW, chunk_hw, num_s, scale, accum_d_sens);
    }
}

void launch_dc_update_fwd(
    const void* cur, const void* ref, const void* mod, const float* mask_u, const float* dc_w, void* out,
    int B, int C, int H, int W, bool plus_mod, cudaStream_t stream
) {
    int W2 = W / 2;
    size_t total = (size_t)B * C * H * W2;
    int threads = 256;
    float mod_sign = plus_mod ? 1.0f : -1.0f;
    dc_update_fwd_kernel<<<(int)((total + threads - 1) / threads), threads, 0, stream>>>(
        reinterpret_cast<const float4*>(cur), reinterpret_cast<const float4*>(ref),
        reinterpret_cast<const float4*>(mod), reinterpret_cast<const float2*>(mask_u), dc_w,
        reinterpret_cast<float4*>(out), B, C, H, W2, mod_sign);
}

void launch_dc_update_bwd(
    const void* cur, const void* ref, const void* d_out, const float* mask_u, const float* dc_w,
    void* d_cur, void* d_mod, float* p_dw,
    int B, int C, int H, int W, int num_blocks, cudaStream_t stream
) {
    int W2 = W / 2;
    size_t total = (size_t)B * C * H * W2;
    size_t chunk = (total + num_blocks - 1) / num_blocks;
    int threads = 256;
    dc_update_bwd_kernel<<<num_blocks, threads, 0, stream>>>(
        reinterpret_cast<const float4*>(cur), reinterpret_cast<const float4*>(ref),
        reinterpret_cast<const float4*>(d_out), reinterpret_cast<const float2*>(mask_u), dc_w,
        reinterpret_cast<float4*>(d_cur), reinterpret_cast<float4*>(d_mod),
        p_dw, B, C, H, W2, chunk);
}

void launch_complex_norm_pad8_fwd(
    const void* x_c, void* x_in, float* mean, float* std_out,
    float* p_mu, float* p_m2, float* p_cnt,
    int N, int HW, int num_s, float scale, bool is_fp16, cudaStream_t stream
) {
    int chunk_hw = (HW + num_s - 1) / num_s;
    dim3 grid(N, num_s);
    int threads = 256;
    complex_norm_stats_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(x_c), p_mu, p_m2, p_cnt, HW, chunk_hw, num_s);
    if (is_fp16) {
        norm_pad8_apply_kernel<__half><<<grid, threads, 0, stream>>>(
            reinterpret_cast<const float2*>(x_c), p_mu, p_m2, p_cnt,
            reinterpret_cast<uint4*>(x_in), mean, std_out, HW, chunk_hw, num_s, scale);
    } else {
        norm_pad8_apply_kernel<__nv_bfloat16><<<grid, threads, 0, stream>>>(
            reinterpret_cast<const float2*>(x_c), p_mu, p_m2, p_cnt,
            reinterpret_cast<uint4*>(x_in), mean, std_out, HW, chunk_hw, num_s, scale);
    }
}

void launch_sens_unnorm_rss_div_fwd(
    const void* x_out, const float* mean, const float* std_in, void* sens_c, float* inv_rss,
    int B, int C, int HW, bool is_fp16, cudaStream_t stream
) {
    size_t total = (size_t)B * HW;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    if (is_fp16) {
        sens_unnorm_rss_div_fwd_kernel<__half><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __half2*>(x_out), mean, std_in,
            reinterpret_cast<float2*>(sens_c), inv_rss, B, C, HW);
    } else {
        sens_unnorm_rss_div_fwd_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(x_out), mean, std_in,
            reinterpret_cast<float2*>(sens_c), inv_rss, B, C, HW);
    }
}

void launch_sens_unnorm_rss_div_bwd(
    const void* sens_c, const float* inv_rss, const void* d_sens_c, const float* std_in, void* d_x_out,
    int B, int C, int HW, bool is_fp16, cudaStream_t stream
) {
    size_t total = (size_t)B * HW;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    if (is_fp16) {
        sens_unnorm_rss_div_bwd_kernel<__half><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const float2*>(sens_c), inv_rss, reinterpret_cast<const float2*>(d_sens_c),
            std_in, reinterpret_cast<__half2*>(d_x_out), B, C, HW);
    } else {
        sens_unnorm_rss_div_bwd_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const float2*>(sens_c), inv_rss, reinterpret_cast<const float2*>(d_sens_c),
            std_in, reinterpret_cast<__nv_bfloat162*>(d_x_out), B, C, HW);
    }
}

void launch_final_rss_fwd(
    const void* img_c, float* out, int B, int C, int HW, float scale, cudaStream_t stream
) {
    size_t total = (size_t)B * HW;
    int threads = 256;
    final_rss_fwd_kernel<<<(int)((total + threads - 1) / threads), threads, 0, stream>>>(
        reinterpret_cast<const float2*>(img_c), out, B, C, HW, scale);
}

void launch_final_rss_bwd(
    const void* img_c, const float* rss, const float* d_out, void* d_img_c,
    int B, int C, int HW, float scale, cudaStream_t stream
) {
    size_t total = (size_t)B * HW;
    int threads = 256;
    final_rss_bwd_kernel<<<(int)((total + threads - 1) / threads), threads, 0, stream>>>(
        reinterpret_cast<const float2*>(img_c), rss, d_out, reinterpret_cast<float2*>(d_img_c), B, C, HW, scale);
}

void launch_ssim7_fwd(
    const float* X, const float* Y, const float* data_range,
    float* H_buf, float* S_out, float* G_buf,
    int B, int H, int W, float k1, float k2, float cov_norm, cudaStream_t stream
) {
    int H_out = H - 6, W_out = W - 6;
    int threads = 256;
    dim3 g1((W_out + threads - 1) / threads, B * H);
    ssim7_horiz_fwd_kernel<<<g1, threads, 0, stream>>>(X, Y, H_buf, B, H, W, W_out);
    dim3 g2((W_out + threads - 1) / threads, B * H_out);
    ssim7_vert_fwd_kernel<<<g2, threads, 0, stream>>>(H_buf, data_range, S_out, G_buf, B, H, H_out, W_out, k1, k2, cov_norm);
}

void launch_ssim7_bwd(
    const float* G_buf, const float* X, const float* Y, const float* d_loss,
    float* V_buf, float* dX,
    int B, int H, int W, float loss_scale, cudaStream_t stream
) {
    int H_out = H - 6, W_out = W - 6;
    int threads = 256;
    dim3 g1((W_out + threads - 1) / threads, B * H);
    ssim7_vert_bwd_kernel<<<g1, threads, 0, stream>>>(G_buf, V_buf, B, H, H_out, W_out);
    dim3 g2((W + threads - 1) / threads, B * H);
    ssim7_horiz_bwd_kernel<<<g2, threads, 0, stream>>>(V_buf, X, Y, d_loss, dX, B, H, W, W_out, loss_scale);
}

} // extern "C"
