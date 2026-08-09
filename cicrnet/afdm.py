import torch
import torch.nn as nn
import torch.nn.functional as F


class AFDM(nn.Module):


    def __init__(self, in_channels, ratio=16, freq_base_size=(64, 33)):
        super(AFDM, self).__init__()
        C = in_channels

        # 1. 真正的可学习 2D/3D 频域带通滤波器矩阵 [1, C, H_base, W_base_half]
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

        # ================= 1. 空间路径 =================
        x_cat = torch.cat([f_pre, f_post], dim=1)
        f_spatial = self.spatial_reduction(x_cat)

        # ================= 2. 可学习频域带通滤波路径 =================
        f_diff = torch.abs(f_pre - f_post)

        # 2.1 实数 2D 傅里叶变换 (比 fft2 节省一半显存和计算量)
        # 变换后的频域尺寸为 [b, C, H, W // 2 + 1]
        fft_diff = torch.fft.rfft2(f_diff.float(), dim=(-2, -1))

        target_h, target_w = fft_diff.shape[-2], fft_diff.shape[-1]

        # 2.2 动态插值频域权重图至当前特征图对应的频域分辨率
        if (target_h, target_w) != (self.freq_base_h, self.freq_base_w):
            mask_weight = F.interpolate(
                self.freq_weight, size=(target_h, target_w), mode='bilinear', align_corners=False
            )
        else:
            mask_weight = self.freq_weight

        # Sigmoid 限制掩码范围在 0~1 之间，实现真正的频率域选择/滤波
        mask = torch.sigmoid(mask_weight)
        fft_filtered = fft_diff * mask

        # 2.3 逆实数傅里叶变换重构空间特征
        f_freq_raw = torch.fft.irfft2(fft_filtered, s=(H, W), dim=(-2, -1))
        f_freq = self.freq_conv(f_freq_raw)

        # ================= 3. 互补融合与注意力机制 =================
        attn_weight = self.ca(f_freq)
        f_modulated = f_spatial * attn_weight + f_freq

        f_out = self.final_fusion(f_modulated)
        return f_out
