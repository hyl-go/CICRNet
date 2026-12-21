import torch
import torch.nn as nn
import torch.nn.functional as F


class FDFM(nn.Module):


    def __init__(self, in_channels, ratio=16, freq_base_size=(64, 33)):
        super(FDFM, self).__init__()
        C = in_channels

        # 使用 rfft2 时，W 维度的频谱尺寸为 W // 2 + 1
        self.freq_base_h, self.freq_base_w = freq_base_size
        self.freq_weight = nn.Parameter(torch.ones(1, C, self.freq_base_h, self.freq_base_w))

        # 频域重构卷积
        self.freq_conv = nn.Sequential(
            nn.Conv2d(C, C, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(C),
            nn.ReLU(inplace=True)
        )

        # 空间降维
        self.spatial_reduction = nn.Sequential(
            nn.Conv2d(2 * C, C, kernel_size=1, bias=False),
            nn.BatchNorm2d(C),
            nn.ReLU(inplace=True)
        )

        # 交叉注意力融合
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(C, max(1, C // ratio), kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(1, C // ratio), C, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

        self.final_fusion = nn.Sequential(
            nn.Conv2d(C, C, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(C),
            nn.ReLU(inplace=True)
        )

    def forward(self, f_pre, f_post):
        b, C, H, W = f_pre.shape

        x_cat = torch.cat([f_pre, f_post], dim=1)
        f_spatial = self.spatial_reduction(x_cat)

        f_diff = torch.abs(f_pre - f_post)

        # 变换后的频域尺寸为 [b, C, H, W // 2 + 1]
        fft_diff = torch.fft.rfft2(f_diff.float(), dim=(-2, -1))

        target_h, target_w = fft_diff.shape[-2], fft_diff.shape[-1]

        if (target_h, target_w) != (self.freq_base_h, self.freq_base_w):
            mask_weight = F.interpolate(
                self.freq_weight, size=(target_h, target_w), mode='bilinear', align_corners=False
            )
        else:
            mask_weight = self.freq_weight

        mask = torch.sigmoid(mask_weight)
        fft_filtered = fft_diff * mask

        f_freq_raw = torch.fft.irfft2(fft_filtered, s=(H, W), dim=(-2, -1))
        f_freq = self.freq_conv(f_freq_raw)

        attn_weight = self.ca(f_freq)
        f_modulated = f_spatial * attn_weight + f_freq

        f_out = self.final_fusion(f_modulated)
        return f_out
