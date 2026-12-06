#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <algorithm>

extern "C" {
void launch_nhwc_in_lrelu_fwd(const void*, void*, float*, float*, float*, float*, int, int, int, int, int, float, float, bool, cudaStream_t);
void launch_nhwc_in_lrelu_bwd(const void*, const void*, const float*, void*, float*, float*, int, int, int, int, int, float, bool, cudaStream_t);
void launch_cast_pad_weight_fwd(const float*, void*, int, int, int, int, int, bool, cudaStream_t);
void launch_unpad_cast_unscale_weight_bwd(const void*, float*, int, int, int, int, int, bool, cudaStream_t);
void launch_nhwc_conv1x1_out2_fwd(const void*, const float*, const float*, void*, int, int, int, bool, cudaStream_t);
void launch_nhwc_conv1x1_out2_bwd(const void*, const float*, const void*, void*, float*, float*, int, int, int, int, bool, cudaStream_t);
void launch_nhwc_avgpool2x2_fwd(const void*, void*, int, int, int, int, int, int, int, bool, cudaStream_t);
void launch_nhwc_avgpool2x2_bwd(const void*, void*, int, int, int, int, int, int, int, bool, cudaStream_t);
void launch_nhwc_cat_pad_fwd(const void*, const void*, void*, int, int, int, int, int, int, cudaStream_t);
void launch_nhwc_cat_pad_bwd(const void*, void*, void*, int, int, int, int, int, int, cudaStream_t);
void launch_conv3x3_ci2_fwd(const void*, const float*, void*, int, int, int, int, int, bool, cudaStream_t);
void launch_conv3x3_ci2_bwd(const void*, const float*, const void*, void*, float*, int, int, int, int, int, int, bool, bool, cudaStream_t);
void launch_sens_reduce_norm_pad8_fwd(const void*, const void*, void*, void*, float*, float*, float*, float*, float*, int, int, int, int, float, bool, cudaStream_t);
void launch_sens_reduce_norm_pad8_bwd(const void*, const void*, const void*, const void*, const float*, const float*, const float*, const float*, float*, void*, void*, int, int, int, int, float, bool, bool, cudaStream_t);
void launch_unnorm_sens_expand_fwd(const void*, const float*, const float*, const void*, void*, int, int, int, float, bool, cudaStream_t);
void launch_unnorm_sens_expand_bwd(const void*, const float*, const float*, const void*, const void*, void*, void*, float*, int, int, int, int, float, bool, bool, cudaStream_t);
void launch_dc_update_fwd(const void*, const void*, const void*, const float*, const float*, void*, int, int, int, int, bool, cudaStream_t);
void launch_dc_update_bwd(const void*, const void*, const void*, const float*, const float*, void*, void*, float*, int, int, int, int, int, cudaStream_t);
void launch_complex_norm_pad8_fwd(const void*, void*, float*, float*, float*, float*, float*, int, int, int, float, bool, cudaStream_t);
void launch_sens_unnorm_rss_div_fwd(const void*, const float*, const float*, void*, float*, int, int, int, bool, cudaStream_t);
void launch_sens_unnorm_rss_div_bwd(const void*, const float*, const void*, const float*, void*, int, int, int, bool, cudaStream_t);
void launch_final_rss_fwd(const void*, float*, int, int, int, float, cudaStream_t);
void launch_final_rss_bwd(const void*, const float*, const float*, void*, int, int, int, float, cudaStream_t);
void launch_ssim7_fwd(const float*, const float*, const float*, float*, float*, float*, int, int, int, float, float, float, cudaStream_t);
void launch_ssim7_bwd(const float*, const float*, const float*, const float*, float*, float*, int, int, int, float, cudaStream_t);
}

static int pick_num_s(int N, int HW) {
    int target = (HW >= 20000) ? 432 : 216;
    int ns = (target + N - 1) / N;
    int max_ns = std::max(1, HW / 24);
    ns = std::min(ns, max_ns);
    return std::max(1, std::min(ns, 64));
}

std::vector<torch::Tensor> nhwc_in_lrelu_fwd(torch::Tensor x, int64_t c_real, double eps, double neg_slope) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    bool is_fp16 = (x.scalar_type() == torch::kHalf);
    int N = x.size(0), C_pad = x.size(1), H = x.size(2), W = x.size(3);
    int HW = H * W, C_vec = C_pad / 8;
    auto y = torch::empty_like(x, torch::MemoryFormat::ChannelsLast);
    auto rstd = torch::empty({N, C_pad}, x.options().dtype(torch::kFloat32));
    if (HW <= 320 && N <= 16 && N * C_vec >= 108) {
        launch_nhwc_in_lrelu_fwd(x.data_ptr(), y.data_ptr(), rstd.data_ptr<float>(),
            nullptr, nullptr, nullptr, N, HW, C_vec, (int)c_real, 1, (float)eps, (float)neg_slope, is_fp16, stream);
        return {y, rstd};
    }
    int num_s = pick_num_s(N, HW);
    auto p_mu  = torch::empty({N, num_s, C_pad}, x.options().dtype(torch::kFloat32));
    auto p_m2  = torch::empty({N, num_s, C_pad}, x.options().dtype(torch::kFloat32));
    auto p_cnt = torch::empty({N, num_s}, x.options().dtype(torch::kFloat32));
    launch_nhwc_in_lrelu_fwd(x.data_ptr(), y.data_ptr(), rstd.data_ptr<float>(),
        p_mu.data_ptr<float>(), p_m2.data_ptr<float>(), p_cnt.data_ptr<float>(),
        N, HW, C_vec, (int)c_real, num_s, (float)eps, (float)neg_slope, is_fp16, stream);
    return {y, rstd};
}

torch::Tensor nhwc_in_lrelu_bwd(torch::Tensor y, torch::Tensor dy, torch::Tensor rstd, int64_t c_real, double neg_slope) {
    const at::cuda::OptionalCUDAGuard guard(y.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    bool is_fp16 = (y.scalar_type() == torch::kHalf);
    int N = y.size(0), C_pad = y.size(1), H = y.size(2), W = y.size(3);
    int HW = H * W, C_vec = C_pad / 8;
    auto dx = torch::empty_like(y, torch::MemoryFormat::ChannelsLast);
    if (HW <= 320 && N <= 16 && N * C_vec >= 108) {
        launch_nhwc_in_lrelu_bwd(y.data_ptr(), dy.data_ptr(), rstd.data_ptr<float>(), dx.data_ptr(),
            nullptr, nullptr, N, HW, C_vec, (int)c_real, 1, (float)neg_slope, is_fp16, stream);
        return dx;
    }
    int num_s = pick_num_s(N, HW);
    auto p_dz  = torch::empty({N, num_s, C_pad}, y.options().dtype(torch::kFloat32));
    auto p_dzz = torch::empty({N, num_s, C_pad}, y.options().dtype(torch::kFloat32));
    launch_nhwc_in_lrelu_bwd(y.data_ptr(), dy.data_ptr(), rstd.data_ptr<float>(), dx.data_ptr(),
        p_dz.data_ptr<float>(), p_dzz.data_ptr<float>(), N, HW, C_vec, (int)c_real, num_s, (float)neg_slope, is_fp16, stream);
    return dx;
}

torch::Tensor cast_pad_weight_fwd(torch::Tensor w, int64_t d0_pad, int64_t d1_pad, bool is_fp16) {
    const at::cuda::OptionalCUDAGuard guard(w.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (!w.is_contiguous(torch::MemoryFormat::ChannelsLast)) {
        w = w.contiguous(torch::MemoryFormat::ChannelsLast);
    }
    int d0_r = w.size(0), d1_r = w.size(1), kh = w.size(2), kw = w.size(3);
    auto dt = is_fp16 ? torch::kHalf : torch::kBFloat16;
    auto out = torch::empty({d0_pad, d1_pad, kh, kw}, w.options().dtype(dt).memory_format(torch::MemoryFormat::ChannelsLast));
    launch_cast_pad_weight_fwd(w.data_ptr<float>(), out.data_ptr(), d0_r, d1_r, (int)d0_pad, (int)d1_pad, kh * kw, is_fp16, stream);
    return out;
}

torch::Tensor unpad_cast_unscale_weight_bwd(torch::Tensor dw_pad, int64_t d0_r, int64_t d1_r) {
    const at::cuda::OptionalCUDAGuard guard(dw_pad.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    bool is_fp16 = (dw_pad.scalar_type() == torch::kHalf);
    if (!dw_pad.is_contiguous(torch::MemoryFormat::ChannelsLast)) {
        dw_pad = dw_pad.contiguous(torch::MemoryFormat::ChannelsLast);
    }
    int d0_p = dw_pad.size(0), d1_p = dw_pad.size(1), kh = dw_pad.size(2), kw = dw_pad.size(3);
    auto dw = torch::empty({d0_r, d1_r, kh, kw}, dw_pad.options().dtype(torch::kFloat32).memory_format(torch::MemoryFormat::ChannelsLast));
    launch_unpad_cast_unscale_weight_bwd(dw_pad.data_ptr(), dw.data_ptr<float>(), (int)d0_r, (int)d1_r, d0_p, d1_p, kh * kw, is_fp16, stream);
    return dw;
}

torch::Tensor nhwc_conv1x1_out2_fwd(torch::Tensor x, torch::Tensor w_pad_f32, torch::Tensor b_f32, int64_t c_real) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    bool is_fp16 = (x.scalar_type() == torch::kHalf);
    int N = x.size(0), C_pad = x.size(1), H = x.size(2), W = x.size(3);
    auto y = torch::empty({N, 2, H, W}, x.options().memory_format(torch::MemoryFormat::ChannelsLast));
    launch_nhwc_conv1x1_out2_fwd(x.data_ptr(), w_pad_f32.data_ptr<float>(), b_f32.data_ptr<float>(),
        y.data_ptr(), N * H * W, C_pad / 8, (int)c_real, is_fp16, stream);
    return y;
}

std::vector<torch::Tensor> nhwc_conv1x1_out2_bwd(torch::Tensor x, torch::Tensor w_pad_f32, torch::Tensor dy, int64_t c_real) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    bool is_fp16 = (x.scalar_type() == torch::kHalf);
    int N = x.size(0), C_pad = x.size(1), H = x.size(2), W = x.size(3);
    int num_blocks = 216;
    auto dx = torch::empty_like(x, torch::MemoryFormat::ChannelsLast);
    auto pw = torch::empty({num_blocks, 2, C_pad}, x.options().dtype(torch::kFloat32));
    auto pb = torch::empty({num_blocks, 2}, x.options().dtype(torch::kFloat32));
    launch_nhwc_conv1x1_out2_bwd(x.data_ptr(), w_pad_f32.data_ptr<float>(), dy.data_ptr(), dx.data_ptr(),
        pw.data_ptr<float>(), pb.data_ptr<float>(), N * H * W, C_pad / 8, (int)c_real, num_blocks, is_fp16, stream);
    auto dw = pw.sum(0);
    auto db = pb.sum(0);
    if (is_fp16) {
        dw.mul_(1.0f / 8192.0f);
        db.mul_(1.0f / 8192.0f);
    }
    return {dx, dw, db};
}

torch::Tensor nhwc_avgpool2x2_fwd(torch::Tensor x, int64_t c_real) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    bool is_fp16 = (x.scalar_type() == torch::kHalf);
    int N = x.size(0), C_pad = x.size(1), H = x.size(2), W = x.size(3);
    auto y = torch::empty({N, C_pad, H / 2, W / 2}, x.options().memory_format(torch::MemoryFormat::ChannelsLast));
    launch_nhwc_avgpool2x2_fwd(x.data_ptr(), y.data_ptr(), N, H, W, H / 2, W / 2, C_pad / 8, (int)c_real, is_fp16, stream);
    return y;
}

torch::Tensor nhwc_avgpool2x2_bwd(torch::Tensor dy, int64_t c_real) {
    const at::cuda::OptionalCUDAGuard guard(dy.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    bool is_fp16 = (dy.scalar_type() == torch::kHalf);
    int N = dy.size(0), C_pad = dy.size(1), Ho = dy.size(2), Wo = dy.size(3);
    auto dx = torch::empty({N, C_pad, Ho * 2, Wo * 2}, dy.options().memory_format(torch::MemoryFormat::ChannelsLast));
    launch_nhwc_avgpool2x2_bwd(dy.data_ptr(), dx.data_ptr(), N, Ho * 2, Wo * 2, Ho, Wo, C_pad / 8, (int)c_real, is_fp16, stream);
    return dx;
}

torch::Tensor nhwc_cat_pad_fwd(torch::Tensor a, torch::Tensor b, int64_t ca_real, int64_t cb_real, int64_t co_pad) {
    const at::cuda::OptionalCUDAGuard guard(a.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    int N = a.size(0), ca_pad = a.size(1), H = a.size(2), W = a.size(3), cb_pad = b.size(1);
    auto out = torch::empty({N, co_pad, H, W}, a.options().memory_format(torch::MemoryFormat::ChannelsLast));
    launch_nhwc_cat_pad_fwd(a.data_ptr(), b.data_ptr(), out.data_ptr(), N * H * W,
        ca_pad, cb_pad, (int)co_pad, (int)ca_real, (int)cb_real, stream);
    return out;
}

std::vector<torch::Tensor> nhwc_cat_pad_bwd(torch::Tensor do_t, int64_t ca_pad, int64_t cb_pad, int64_t ca_real, int64_t cb_real) {
    const at::cuda::OptionalCUDAGuard guard(do_t.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    int N = do_t.size(0), co_pad = do_t.size(1), H = do_t.size(2), W = do_t.size(3);
    auto da = torch::empty({N, ca_pad, H, W}, do_t.options().memory_format(torch::MemoryFormat::ChannelsLast));
    auto db = torch::empty({N, cb_pad, H, W}, do_t.options().memory_format(torch::MemoryFormat::ChannelsLast));
    launch_nhwc_cat_pad_bwd(do_t.data_ptr(), da.data_ptr(), db.data_ptr(), N * H * W,
        (int)ca_pad, (int)cb_pad, co_pad, (int)ca_real, (int)cb_real, stream);
    return {da, db};
}

torch::Tensor conv3x3_ci2_fwd(torch::Tensor x, torch::Tensor w, int64_t co_pad) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    bool is_fp16 = (x.scalar_type() == torch::kHalf);
    int B = x.size(0), H = x.size(2), W = x.size(3);
    int co_real = w.size(0);
    // w: [co_real, 2, 3, 3] -> [9, 2, co_real]
    auto wf = w.to(torch::kFloat32).reshape({co_real, 2, 9}).permute({2, 1, 0}).contiguous();
    auto y = torch::empty({B, co_pad, H, W}, x.options().memory_format(torch::MemoryFormat::ChannelsLast));
    launch_conv3x3_ci2_fwd(x.data_ptr(), wf.data_ptr<float>(), y.data_ptr(), B, H, W, co_real, (int)co_pad, is_fp16, stream);
    return y;
}

std::vector<torch::Tensor> conv3x3_ci2_bwd(torch::Tensor x, torch::Tensor w, torch::Tensor dy, int64_t co_pad, bool need_dx) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    bool is_fp16 = (x.scalar_type() == torch::kHalf);
    int B = x.size(0), H = x.size(2), W = x.size(3);
    int co_real = w.size(0);
    torch::Tensor dx, wft;
    if (need_dx) {
        wft = w.to(torch::kFloat32).flip({2, 3}).reshape({co_real, 2, 9}).permute({2, 0, 1}).contiguous();
        dx = torch::empty_like(x, torch::MemoryFormat::ChannelsLast);
    } else {
        wft = torch::empty({0}, w.options().dtype(torch::kFloat32));
        dx = torch::empty({0}, x.options());
    }
    int num_hs = (B >= 32) ? 4 : 27; // 64*4=256 or 8*27=216 blocks!
    auto p_dw = torch::empty({B * num_hs, co_real, 2, 9}, w.options().dtype(torch::kFloat32));
    launch_conv3x3_ci2_bwd(x.data_ptr(), need_dx ? wft.data_ptr<float>() : nullptr,
        dy.data_ptr(), need_dx ? dx.data_ptr() : nullptr, p_dw.data_ptr<float>(),
        B, H, W, co_real, (int)co_pad, num_hs, need_dx, is_fp16, stream);
    auto dw = p_dw.sum(0);
    if (is_fp16) {
        dw.mul_(1.0f / 8192.0f);
    }
    dw = dw.view({co_real, 2, 3, 3}).to(w.dtype());
    return {dx, dw};
}

std::vector<torch::Tensor> sens_reduce_norm_pad8_fwd(torch::Tensor img_c, torch::Tensor sens_c, double scale, bool is_fp16) {
    const at::cuda::OptionalCUDAGuard guard(img_c.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    int B = img_c.size(0), C = img_c.size(1), H = img_c.size(2), W = img_c.size(3);
    int HW = H * W;
    int num_s = pick_num_s(B, HW);
    auto dt = is_fp16 ? torch::kHalf : torch::kBFloat16;
    auto red_c = torch::empty({B, H, W}, img_c.options());
    auto x_in  = torch::empty({B, 8, H, W}, img_c.options().dtype(dt).memory_format(torch::MemoryFormat::ChannelsLast));
    auto mean  = torch::empty({B, 2}, img_c.options().dtype(torch::kFloat32));
    auto st    = torch::empty({B, 2}, img_c.options().dtype(torch::kFloat32));
    auto p_mu  = torch::empty({B, num_s, 2}, img_c.options().dtype(torch::kFloat32));
    auto p_m2  = torch::empty({B, num_s, 2}, img_c.options().dtype(torch::kFloat32));
    auto p_cnt = torch::empty({B, num_s}, img_c.options().dtype(torch::kFloat32));
    launch_sens_reduce_norm_pad8_fwd(img_c.data_ptr(), sens_c.data_ptr(), red_c.data_ptr(), x_in.data_ptr(),
        mean.data_ptr<float>(), st.data_ptr<float>(), p_mu.data_ptr<float>(), p_m2.data_ptr<float>(), p_cnt.data_ptr<float>(),
        B, C, HW, num_s, (float)scale, is_fp16, stream);
    return {x_in, mean, st, red_c};
}

std::vector<torch::Tensor> sens_reduce_norm_pad8_bwd(
    torch::Tensor img_c, torch::Tensor sens_c, torch::Tensor red_c, torch::Tensor dx_in,
    torch::Tensor mean, torch::Tensor st, torch::Tensor d_mean, torch::Tensor d_std, double scale,
    c10::optional<torch::Tensor> d_sens_in
) {
    const at::cuda::OptionalCUDAGuard guard(img_c.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    bool is_fp16 = (dx_in.scalar_type() == torch::kHalf);
    int B = img_c.size(0), C = img_c.size(1), H = img_c.size(2), W = img_c.size(3);
    int HW = H * W;
    int num_s = pick_num_s(B, HW);
    auto p_s = torch::empty({B, num_s, 4}, mean.options());
    auto d_img = torch::empty_like(img_c);
    bool accum = d_sens_in.has_value() && d_sens_in.value().defined();
    auto d_sens = accum ? d_sens_in.value().contiguous() : torch::empty_like(sens_c);
    launch_sens_reduce_norm_pad8_bwd(img_c.data_ptr(), sens_c.data_ptr(), red_c.data_ptr(), dx_in.data_ptr(),
        mean.data_ptr<float>(), st.data_ptr<float>(), d_mean.data_ptr<float>(), d_std.data_ptr<float>(),
        p_s.data_ptr<float>(), d_img.data_ptr(), d_sens.data_ptr(), B, C, HW, num_s, (float)scale, is_fp16, accum, stream);
    return {d_img, d_sens};
}

torch::Tensor unnorm_sens_expand_fwd(torch::Tensor x_out, torch::Tensor mean, torch::Tensor st, torch::Tensor sens_c, double scale) {
    const at::cuda::OptionalCUDAGuard guard(sens_c.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    bool is_fp16 = (x_out.scalar_type() == torch::kHalf);
    int B = sens_c.size(0), C = sens_c.size(1), H = sens_c.size(2), W = sens_c.size(3);
    auto exp_c = torch::empty_like(sens_c);
    launch_unnorm_sens_expand_fwd(x_out.data_ptr(), mean.data_ptr<float>(), st.data_ptr<float>(),
        sens_c.data_ptr(), exp_c.data_ptr(), B, C, H * W, (float)scale, is_fp16, stream);
    return exp_c;
}

std::vector<torch::Tensor> unnorm_sens_expand_bwd(
    torch::Tensor x_out, torch::Tensor mean, torch::Tensor st, torch::Tensor sens_c, torch::Tensor d_exp_c, double scale,
    c10::optional<torch::Tensor> d_sens_in
) {
    const at::cuda::OptionalCUDAGuard guard(sens_c.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    bool is_fp16 = (x_out.scalar_type() == torch::kHalf);
    int B = sens_c.size(0), C = sens_c.size(1), H = sens_c.size(2), W = sens_c.size(3);
    int HW = H * W;
    int num_s = pick_num_s(B, HW);
    auto d_x_out = torch::empty_like(x_out, torch::MemoryFormat::ChannelsLast);
    bool accum = d_sens_in.has_value() && d_sens_in.value().defined();
    auto d_sens = accum ? d_sens_in.value().contiguous() : torch::empty_like(sens_c);
    auto p_ms = torch::empty({B, num_s, 4}, mean.options());
    launch_unnorm_sens_expand_bwd(x_out.data_ptr(), mean.data_ptr<float>(), st.data_ptr<float>(),
        sens_c.data_ptr(), d_exp_c.data_ptr(), d_x_out.data_ptr(), d_sens.data_ptr(),
        p_ms.data_ptr<float>(), B, C, HW, num_s, (float)scale, is_fp16, accum, stream);
    auto tot = p_ms.sum(1);
    auto d_mean = torch::stack({tot.select(1, 0), tot.select(1, 2)}, 1).contiguous();
    auto d_std  = torch::stack({tot.select(1, 1), tot.select(1, 3)}, 1).contiguous();
    return {d_x_out, d_mean, d_std, d_sens};
}

torch::Tensor dc_update_fwd(torch::Tensor cur, torch::Tensor ref, torch::Tensor mod, torch::Tensor mask_u, torch::Tensor dc_w, bool plus_mod) {
    const at::cuda::OptionalCUDAGuard guard(cur.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    int B = cur.size(0), C = cur.size(1), H = cur.size(2), W = cur.size(3);
    auto out = torch::empty_like(cur);
    launch_dc_update_fwd(cur.data_ptr(), ref.data_ptr(), mod.data_ptr(),
        mask_u.data_ptr<float>(), dc_w.data_ptr<float>(), out.data_ptr(), B, C, H, W, plus_mod, stream);
    return out;
}

std::vector<torch::Tensor> dc_update_bwd(
    torch::Tensor cur, torch::Tensor ref, torch::Tensor d_out, torch::Tensor mask_u, torch::Tensor dc_w, bool plus_mod
) {
    const at::cuda::OptionalCUDAGuard guard(cur.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    int B = cur.size(0), C = cur.size(1), H = cur.size(2), W = cur.size(3);
    int num_blocks = 216;
    auto d_cur = torch::empty_like(cur);
    auto d_mod = plus_mod ? d_out : torch::empty_like(cur);
    auto p_dw = torch::empty({num_blocks}, dc_w.options());
    launch_dc_update_bwd(cur.data_ptr(), ref.data_ptr(), d_out.data_ptr(),
        mask_u.data_ptr<float>(), dc_w.data_ptr<float>(), d_cur.data_ptr(),
        plus_mod ? nullptr : d_mod.data_ptr(),
        p_dw.data_ptr<float>(), B, C, H, W, num_blocks, stream);
    return {d_cur, d_mod, p_dw.sum().view({1})};
}

std::vector<torch::Tensor> complex_norm_pad8_fwd(torch::Tensor x_c, double scale, bool is_fp16) {
    const at::cuda::OptionalCUDAGuard guard(x_c.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    int N = x_c.size(0), H = x_c.size(1), W = x_c.size(2);
    int HW = H * W;
    int num_s = pick_num_s(N, HW);
    auto dt = is_fp16 ? torch::kHalf : torch::kBFloat16;
    auto x_in  = torch::empty({N, 8, H, W}, x_c.options().dtype(dt).memory_format(torch::MemoryFormat::ChannelsLast));
    auto mean  = torch::empty({N, 2}, x_c.options().dtype(torch::kFloat32));
    auto st    = torch::empty({N, 2}, x_c.options().dtype(torch::kFloat32));
    auto p_mu  = torch::empty({N, num_s, 2}, x_c.options().dtype(torch::kFloat32));
    auto p_m2  = torch::empty({N, num_s, 2}, x_c.options().dtype(torch::kFloat32));
    auto p_cnt = torch::empty({N, num_s}, x_c.options().dtype(torch::kFloat32));
    launch_complex_norm_pad8_fwd(x_c.data_ptr(), x_in.data_ptr(), mean.data_ptr<float>(), st.data_ptr<float>(),
        p_mu.data_ptr<float>(), p_m2.data_ptr<float>(), p_cnt.data_ptr<float>(), N, HW, num_s, (float)scale, is_fp16, stream);
    return {x_in, mean, st};
}

std::vector<torch::Tensor> sens_unnorm_rss_div_fwd(torch::Tensor x_out, torch::Tensor mean, torch::Tensor st, int64_t B, int64_t C) {
    const at::cuda::OptionalCUDAGuard guard(x_out.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    bool is_fp16 = (x_out.scalar_type() == torch::kHalf);
    int H = x_out.size(2), W = x_out.size(3);
    auto sens_c = torch::empty({B, C, H, W}, mean.options().dtype(torch::kComplexFloat));
    auto inv_rss = torch::empty({B, H, W}, mean.options());
    launch_sens_unnorm_rss_div_fwd(x_out.data_ptr(), mean.data_ptr<float>(), st.data_ptr<float>(),
        sens_c.data_ptr(), inv_rss.data_ptr<float>(), (int)B, (int)C, H * W, is_fp16, stream);
    return {sens_c, inv_rss};
}

torch::Tensor sens_unnorm_rss_div_bwd(torch::Tensor sens_c, torch::Tensor inv_rss, torch::Tensor d_sens_c, torch::Tensor st, bool is_fp16) {
    const at::cuda::OptionalCUDAGuard guard(sens_c.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    int B = sens_c.size(0), C = sens_c.size(1), H = sens_c.size(2), W = sens_c.size(3);
    auto dt = is_fp16 ? torch::kHalf : torch::kBFloat16;
    auto d_x_out = torch::empty({B * C, 2, H, W}, sens_c.options().dtype(dt).memory_format(torch::MemoryFormat::ChannelsLast));
    launch_sens_unnorm_rss_div_bwd(sens_c.data_ptr(), inv_rss.data_ptr<float>(), d_sens_c.data_ptr(),
        st.data_ptr<float>(), d_x_out.data_ptr(), B, C, H * W, is_fp16, stream);
    return d_x_out;
}

torch::Tensor final_rss_fwd(torch::Tensor img_c, double scale) {
    const at::cuda::OptionalCUDAGuard guard(img_c.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    int B = img_c.size(0), C = img_c.size(1), H = img_c.size(2), W = img_c.size(3);
    auto out = torch::empty({B, H, W}, img_c.options().dtype(torch::kFloat32));
    launch_final_rss_fwd(img_c.data_ptr(), out.data_ptr<float>(), B, C, H * W, (float)scale, stream);
    return out;
}

torch::Tensor final_rss_bwd(torch::Tensor img_c, torch::Tensor rss, torch::Tensor d_out, double scale) {
    const at::cuda::OptionalCUDAGuard guard(img_c.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    int B = img_c.size(0), C = img_c.size(1), H = img_c.size(2), W = img_c.size(3);
    auto d_img = torch::empty_like(img_c);
    launch_final_rss_bwd(img_c.data_ptr(), rss.data_ptr<float>(), d_out.data_ptr<float>(),
        d_img.data_ptr(), B, C, H * W, (float)scale, stream);
    return d_img;
}

std::vector<torch::Tensor> ssim7_fwd(torch::Tensor X, torch::Tensor Y, torch::Tensor data_range, double k1, double k2, double cov_norm) {
    const at::cuda::OptionalCUDAGuard guard(X.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    int B = X.size(0), H = X.size(2), W = X.size(3);
    int H_out = H - 6, W_out = W - 6;
    auto H_buf = torch::empty({B, 5, H, W_out}, X.options());
    auto S_out = torch::empty({B, H_out, W_out}, X.options());
    auto G_buf = torch::empty({B, 3, H_out, W_out}, X.options());
    launch_ssim7_fwd(X.data_ptr<float>(), Y.data_ptr<float>(), data_range.data_ptr<float>(),
        H_buf.data_ptr<float>(), S_out.data_ptr<float>(), G_buf.data_ptr<float>(),
        B, H, W, (float)k1, (float)k2, (float)cov_norm, stream);
    auto loss = 1.0f - S_out.mean();
    return {loss, G_buf};
}

torch::Tensor ssim7_bwd(torch::Tensor G_buf, torch::Tensor X, torch::Tensor Y, torch::Tensor d_loss) {
    const at::cuda::OptionalCUDAGuard guard(X.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    int B = X.size(0), H = X.size(2), W = X.size(3);
    int H_out = H - 6, W_out = W - 6;
    auto V_buf = torch::empty({B, 3, H, W_out}, X.options());
    auto dX = torch::empty_like(X);
    float loss_scale = -1.0f / (float)((size_t)B * H_out * W_out);
    launch_ssim7_bwd(G_buf.data_ptr<float>(), X.data_ptr<float>(), Y.data_ptr<float>(),
        d_loss.data_ptr<float>(), V_buf.data_ptr<float>(), dX.data_ptr<float>(),
        B, H, W, loss_scale, stream);
    return dX;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("nhwc_in_lrelu_fwd", &nhwc_in_lrelu_fwd);
    m.def("nhwc_in_lrelu_bwd", &nhwc_in_lrelu_bwd);
    m.def("cast_pad_weight_fwd", &cast_pad_weight_fwd);
    m.def("unpad_cast_unscale_weight_bwd", &unpad_cast_unscale_weight_bwd);
    m.def("nhwc_conv1x1_out2_fwd", &nhwc_conv1x1_out2_fwd);
    m.def("nhwc_conv1x1_out2_bwd", &nhwc_conv1x1_out2_bwd);
    m.def("nhwc_avgpool2x2_fwd", &nhwc_avgpool2x2_fwd);
    m.def("nhwc_avgpool2x2_bwd", &nhwc_avgpool2x2_bwd);
    m.def("nhwc_cat_pad_fwd", &nhwc_cat_pad_fwd);
    m.def("nhwc_cat_pad_bwd", &nhwc_cat_pad_bwd);
    m.def("conv3x3_ci2_fwd", &conv3x3_ci2_fwd);
    m.def("conv3x3_ci2_bwd", &conv3x3_ci2_bwd);
    m.def("sens_reduce_norm_pad8_fwd", &sens_reduce_norm_pad8_fwd);
    m.def("sens_reduce_norm_pad8_bwd", &sens_reduce_norm_pad8_bwd);
    m.def("unnorm_sens_expand_fwd", &unnorm_sens_expand_fwd);
    m.def("unnorm_sens_expand_bwd", &unnorm_sens_expand_bwd);
    m.def("dc_update_fwd", &dc_update_fwd);
    m.def("dc_update_bwd", &dc_update_bwd);
    m.def("complex_norm_pad8_fwd", &complex_norm_pad8_fwd);
    m.def("sens_unnorm_rss_div_fwd", &sens_unnorm_rss_div_fwd);
    m.def("sens_unnorm_rss_div_bwd", &sens_unnorm_rss_div_bwd);
    m.def("final_rss_fwd", &final_rss_fwd);
    m.def("final_rss_bwd", &final_rss_bwd);
    m.def("ssim7_fwd", &ssim7_fwd);
    m.def("ssim7_bwd", &ssim7_bwd);
}
