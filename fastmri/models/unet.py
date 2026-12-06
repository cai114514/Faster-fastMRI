"""
Copyright (c) Facebook, Inc. and its affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

import torch
from torch import nn
from torch.nn import functional as F

from fastmri import opt_config


def _pad8(c: int) -> int:
    if c == 18 and opt_config.opt_pad32():
        return 32
    return ((c + 7) // 8) * 8


_FP16_INV_GRAD_SCALE = 1.0 / 8192.0


class _CastWeightFP16UnscaleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight: torch.Tensor):
        return weight.to(torch.float16)

    @staticmethod
    def backward(ctx, grad_w: torch.Tensor):
        return grad_w.float().mul(_FP16_INV_GRAD_SCALE)


def _conv2d_nhwc_pad8(
    x: torch.Tensor,
    weight: torch.Tensor,
    ci_real: int,
    co_real: int,
    ci_pad: int,
    co_pad: int,
) -> torch.Tensor:
    if (
        opt_config.opt_cuda_weight()
        and opt_config.opt_cuda_unet()
        and x.dtype in (torch.float16, torch.bfloat16)
        and weight.dtype == torch.float32
    ):
        from fastmri.cuda_ops import cuda_cast_pad_weight

        w = cuda_cast_pad_weight(weight, co_pad, ci_pad, x.dtype == torch.float16)
    else:
        w = _CastWeightFP16UnscaleFn.apply(weight) if x.dtype == torch.float16 else weight.to(x.dtype)
        if ci_pad != ci_real or co_pad != co_real:
            w = F.pad(
                w.permute(0, 2, 3, 1),
                (0, ci_pad - ci_real, 0, 0, 0, 0, 0, co_pad - co_real),
            ).permute(0, 3, 1, 2)
    return F.conv2d(x, w, bias=None, stride=1, padding=1)


def _conv_transpose2d_nhwc_pad8(
    x: torch.Tensor,
    weight: torch.Tensor,
    ci_real: int,
    co_real: int,
    ci_pad: int,
    co_pad: int,
) -> torch.Tensor:
    if (
        opt_config.opt_cuda_weight()
        and opt_config.opt_cuda_unet()
        and x.dtype in (torch.float16, torch.bfloat16)
        and weight.dtype == torch.float32
    ):
        from fastmri.cuda_ops import cuda_cast_pad_weight

        w = cuda_cast_pad_weight(weight, ci_pad, co_pad, x.dtype == torch.float16)
    else:
        w = _CastWeightFP16UnscaleFn.apply(weight) if x.dtype == torch.float16 else weight.to(x.dtype)
        if ci_pad != ci_real or co_pad != co_real:
            w = F.pad(
                w.permute(0, 2, 3, 1),
                (0, co_pad - co_real, 0, 0, 0, 0, 0, ci_pad - ci_real),
            ).permute(0, 3, 1, 2)
    return F.conv_transpose2d(x, w, bias=None, stride=2)


class Unet(nn.Module):
    """
    PyTorch implementation of a U-Net model.

    O. Ronneberger, P. Fischer, and Thomas Brox. U-net: Convolutional networks
    for biomedical image segmentation. In International Conference on Medical
    image computing and computer-assisted intervention, pages 234–241.
    Springer, 2015.
    """

    def __init__(
        self,
        in_chans: int,
        out_chans: int,
        chans: int = 32,
        num_pool_layers: int = 4,
        drop_prob: float = 0.0,
    ):
        """
        Args:
            in_chans: Number of channels in the input to the U-Net model.
            out_chans: Number of channels in the output to the U-Net model.
            chans: Number of output channels of the first convolution layer.
            num_pool_layers: Number of down-sampling and up-sampling layers.
            drop_prob: Dropout probability.
        """
        super().__init__()

        self.in_chans = in_chans
        self.out_chans = out_chans
        self.chans = chans
        self.num_pool_layers = num_pool_layers
        self.drop_prob = drop_prob

        self.down_sample_layers = nn.ModuleList([ConvBlock(in_chans, chans, drop_prob)])
        ch = chans
        for _ in range(num_pool_layers - 1):
            self.down_sample_layers.append(ConvBlock(ch, ch * 2, drop_prob))
            ch *= 2
        self.conv = ConvBlock(ch, ch * 2, drop_prob)

        self.up_conv = nn.ModuleList()
        self.up_transpose_conv = nn.ModuleList()
        for _ in range(num_pool_layers - 1):
            self.up_transpose_conv.append(TransposeConvBlock(ch * 2, ch))
            self.up_conv.append(ConvBlock(ch * 2, ch, drop_prob))
            ch //= 2

        self.up_transpose_conv.append(TransposeConvBlock(ch * 2, ch))
        self.up_conv.append(
            nn.Sequential(
                ConvBlock(ch * 2, ch, drop_prob),
                nn.Conv2d(ch, self.out_chans, kernel_size=1, stride=1),
            )
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Args:
            image: Input 4D tensor of shape `(N, in_chans, H, W)`.

        Returns:
            Output tensor of shape `(N, out_chans, H, W)`.
        """
        stack = []
        output = image

        # apply down-sampling layers
        for layer in self.down_sample_layers:
            output = layer(output)
            stack.append(output)
            output = F.avg_pool2d(output, kernel_size=2, stride=2, padding=0)

        output = self.conv(output)

        # apply up-sampling layers
        for transpose_conv, conv in zip(self.up_transpose_conv, self.up_conv):
            downsample_layer = stack.pop()
            output = transpose_conv(output)

            # reflect pad on the right/botton if needed to handle odd input dimensions
            if opt_config.opt_kspace():
                pad_r = 1 if output.shape[-1] != downsample_layer.shape[-1] else 0
                pad_b = 1 if output.shape[-2] != downsample_layer.shape[-2] else 0
                if pad_r or pad_b:
                    output = F.pad(output, [0, pad_r, 0, pad_b], "reflect")
            else:
                padding = [0, 0, 0, 0]
                if output.shape[-1] != downsample_layer.shape[-1]:
                    padding[1] = 1  # padding right
                if output.shape[-2] != downsample_layer.shape[-2]:
                    padding[3] = 1  # padding bottom
                if torch.sum(torch.tensor(padding)) != 0:
                    output = F.pad(output, padding, "reflect")

            output = torch.cat([output, downsample_layer], dim=1)
            output = conv(output)

        return output

    def forward_triton_nhwc(self, image: torch.Tensor) -> torch.Tensor:
        """NHWC + 8-channel-aligned Triton/CUDA fast path.

        Input: (N, pad8(in_chans), H, W) channels_last (padded channels == 0).
        Output: (N, out_chans, H, W) channels_last.
        """
        use_cuda_ext = opt_config.opt_cuda_unet() and image.dtype in (torch.bfloat16, torch.float16)
        if use_cuda_ext:
            from fastmri.cuda_ops import (
                cuda_nhwc_avg_pool2x2 as _avg_pool2x2,
                cuda_nhwc_cat_pad as _cat_pad,
                cuda_nhwc_conv1x1_out2 as _conv1x1_out2,
            )
        else:
            from fastmri.triton_ops import (
                nhwc_avg_pool2x2 as _avg_pool2x2,
                nhwc_cat_pad as _cat_pad,
                nhwc_conv1x1_out2 as _conv1x1_out2,
            )

        stack = []
        output = image

        for layer in self.down_sample_layers:
            output = layer.forward_triton_nhwc(output)
            stack.append((output, layer.out_chans))
            if output.shape[-2] % 2 == 0 and output.shape[-1] % 2 == 0:
                output = _avg_pool2x2(output, layer.out_chans) if use_cuda_ext else _avg_pool2x2(output)
            else:
                output = F.avg_pool2d(output, kernel_size=2, stride=2, padding=0)

        output = self.conv.forward_triton_nhwc(output)

        n_up = len(self.up_conv)
        for idx, (transpose_conv, conv) in enumerate(
            zip(self.up_transpose_conv, self.up_conv)
        ):
            downsample_layer, skip_c_real = stack.pop()
            output = transpose_conv.forward_triton_nhwc(output)

            pad_r = 1 if output.shape[-1] != downsample_layer.shape[-1] else 0
            pad_b = 1 if output.shape[-2] != downsample_layer.shape[-2] else 0
            if pad_r or pad_b:
                output = F.pad(output, [0, pad_r, 0, pad_b], "reflect")

            up_c_real = transpose_conv.out_chans
            co_pad = _pad8(up_c_real + skip_c_real)
            output = _cat_pad(output, downsample_layer, up_c_real, skip_c_real, co_pad)

            if idx < n_up - 1:
                output = conv.forward_triton_nhwc(output)
            else:
                output = conv[0].forward_triton_nhwc(output)
                c1x1 = conv[1]
                if self.out_chans == 2 and c1x1.kernel_size == (1, 1) and c1x1.bias is not None:
                    output = _conv1x1_out2(output, c1x1.weight, c1x1.bias)
                else:
                    output = c1x1(output[:, : conv[0].out_chans])

        return output


def _instance_norm_leaky_relu(
    x: torch.Tensor, eps: float = 1e-5, negative_slope: float = 0.2
) -> torch.Tensor:
    """NHWC-preserving InstanceNorm2d (affine=False) + LeakyReLU."""
    xf = x.float()
    var, mean = torch.var_mean(xf, dim=(2, 3), correction=0, keepdim=True)
    y = (xf - mean) * torch.rsqrt(var + eps)
    y = F.leaky_relu(y, negative_slope=negative_slope)
    return y.to(x.dtype)


class ConvBlock(nn.Module):
    """
    A Convolutional Block that consists of two convolution layers each followed by
    instance normalization, LeakyReLU activation and dropout.
    """

    def __init__(self, in_chans: int, out_chans: int, drop_prob: float):
        """
        Args:
            in_chans: Number of channels in the input.
            out_chans: Number of channels in the output.
            drop_prob: Dropout probability.
        """
        super().__init__()

        self.in_chans = in_chans
        self.out_chans = out_chans
        self.drop_prob = drop_prob

        self.layers = nn.Sequential(
            nn.Conv2d(in_chans, out_chans, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_chans),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Dropout2d(drop_prob),
            nn.Conv2d(out_chans, out_chans, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_chans),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Dropout2d(drop_prob),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Args:
            image: Input 4D tensor of shape `(N, in_chans, H, W)`.

        Returns:
            Output tensor of shape `(N, out_chans, H, W)`.
        """
        if opt_config.opt_nhwc() and self.drop_prob == 0.0:
            x = self.layers[0](image)
            x = _instance_norm_leaky_relu(x, self.layers[1].eps, self.layers[2].negative_slope)
            x = self.layers[4](x)
            x = _instance_norm_leaky_relu(x, self.layers[5].eps, self.layers[6].negative_slope)
            return x
        if opt_config.opt_kspace() and self.drop_prob == 0.0:
            x = self.layers[0](image)
            x = self.layers[1](x)
            x = self.layers[2](x)
            x = self.layers[4](x)
            x = self.layers[5](x)
            x = self.layers[6](x)
            return x
        return self.layers(image)


    def forward_triton_nhwc(self, image: torch.Tensor) -> torch.Tensor:
        use_cuda_ext = opt_config.opt_cuda_unet() and image.dtype in (torch.bfloat16, torch.float16)
        if use_cuda_ext:
            from fastmri.cuda_ops import cuda_nhwc_instance_norm_leaky_relu as _in_lrelu
        else:
            from fastmri.triton_ops import nhwc_instance_norm_leaky_relu as _in_lrelu

        ci_real = self.in_chans
        co_real = self.out_chans
        ci_pad = _pad8(ci_real)
        co_pad = _pad8(co_real)

        if (
            use_cuda_ext
            and opt_config.opt_cuda_conv3x3()
            and ci_real == 2
            and co_real in (8, 18)
            and co_pad in (8, 24, 32)
        ):
            from fastmri.cuda_ops import cuda_conv3x3_ci2

            x = cuda_conv3x3_ci2(image, self.layers[0].weight, co_pad)
        else:
            x = _conv2d_nhwc_pad8(image, self.layers[0].weight, ci_real, co_real, ci_pad, co_pad)
        x = _in_lrelu(x, co_real, self.layers[1].eps, self.layers[2].negative_slope)
        if self.drop_prob > 0.0:
            x = self.layers[3](x)
        x = _conv2d_nhwc_pad8(x, self.layers[4].weight, co_real, co_real, co_pad, co_pad)
        x = _in_lrelu(x, co_real, self.layers[5].eps, self.layers[6].negative_slope)
        if self.drop_prob > 0.0:
            x = self.layers[7](x)
        return x


class TransposeConvBlock(nn.Module):
    """
    A Transpose Convolutional Block that consists of one convolution transpose
    layers followed by instance normalization and LeakyReLU activation.
    """

    def __init__(self, in_chans: int, out_chans: int):
        """
        Args:
            in_chans: Number of channels in the input.
            out_chans: Number of channels in the output.
        """
        super().__init__()

        self.in_chans = in_chans
        self.out_chans = out_chans

        self.layers = nn.Sequential(
            nn.ConvTranspose2d(
                in_chans, out_chans, kernel_size=2, stride=2, bias=False
            ),
            nn.InstanceNorm2d(out_chans),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Args:
            image: Input 4D tensor of shape `(N, in_chans, H, W)`.

        Returns:
            Output tensor of shape `(N, out_chans, H*2, W*2)`.
        """
        if opt_config.opt_nhwc():
            x = self.layers[0](image)
            return _instance_norm_leaky_relu(x, self.layers[1].eps, self.layers[2].negative_slope)
        return self.layers(image)

    def forward_triton_nhwc(self, image: torch.Tensor) -> torch.Tensor:
        if opt_config.opt_cuda_unet() and image.dtype in (torch.bfloat16, torch.float16):
            from fastmri.cuda_ops import cuda_nhwc_instance_norm_leaky_relu as _in_lrelu
        else:
            from fastmri.triton_ops import nhwc_instance_norm_leaky_relu as _in_lrelu

        ci_real = self.in_chans
        co_real = self.out_chans
        ci_pad = _pad8(ci_real)
        co_pad = _pad8(co_real)
        x = _conv_transpose2d_nhwc_pad8(image, self.layers[0].weight, ci_real, co_real, ci_pad, co_pad)
        return _in_lrelu(x, co_real, self.layers[1].eps, self.layers[2].negative_slope)
