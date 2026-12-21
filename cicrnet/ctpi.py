import torch
import torch.nn as nn
import torch.nn.functional as F

class CTPI(nn.Module):
   
    def __init__(self, in_channels, num_prototypes=8, reduction=8):
        super(CTPI, self).__init__()
        self.in_channels = in_channels
        self.num_prototypes = num_prototypes

        # 1. 软语义原型分配网络 (Soft Semantic Assignment Network)
        self.assignment_gen = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels // reduction),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, num_prototypes, kernel_size=1)
        )

        # 2. 原型特征变换与度量投影
        self.proto_proj1 = nn.Linear(in_channels, in_channels)
        self.proto_proj2 = nn.Linear(in_channels, in_channels)

        # 3. 变化引导门控网络
        self.change_gate = nn.Sequential(
            nn.Conv2d(in_channels, max(1, in_channels // reduction), kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(max(1, in_channels // reduction)),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(1, in_channels // reduction), in_channels, kernel_size=1),
            nn.Sigmoid()
        )

        # 4. 空间精炼与重建网络
        self.spatial_refine = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

        self.temperature = nn.Parameter(torch.ones(1) * 0.1)  # 相似度缩放系数
        self.gamma = nn.Parameter(torch.zeros(1))

    def _extract_prototypes(self, feat):
        """
        利用软分配概率图将空间特征聚合为 K 个类原型向量
        :param feat: [B, C, H, W]
        :return: prototypes [B, K, C], assignment_map [B, K, H, W]
        """
        B, C, H, W = feat.shape
        # S: [B, K, H, W]
        S_raw = self.assignment_gen(feat)
        S = F.softmax(S_raw, dim=1)

        # 展平进行矩阵乘法: [B, K, HW] x [B, HW, C] -> [B, K, C]
        S_flat = S.view(B, self.num_prototypes, -1)
        feat_flat = feat.view(B, C, -1).permute(0, 2, 1)

        # 面积归一化分母，加入 1e-6 极小值防止除以 0
        area = S_flat.sum(dim=-1, keepdim=True) + 1e-6
        prototypes = torch.bmm(S_flat, feat_flat) / area  # [B, K, C]

        return prototypes, S

    def forward(self, f_pre, f_post, f_cd):
        """
        :param f_pre:  T1 语义特征 [B, C, H, W]
        :param f_post: T2 语义特征 [B, C, H, W]
        :param f_cd:   变化特征 [B, C, H, W]
        :return: refined_f_pre [B, C, H, W]
        """
        B, C, H, W = f_pre.shape
        identity = f_pre

        # ===== Step 1: 提取 T1 和 T2 的语义类原型 =====
        P1, S1 = self._extract_prototypes(f_pre)  # P1: [B, K, C], S1: [B, K, H, W]
        P2, _ = self._extract_prototypes(f_post)  # P2: [B, K, C]

        # ===== Step 2: 跨时相原型传输/迁移矩阵计算 =====
        P1_proj = F.normalize(self.proto_proj1(P1), p=2, dim=-1)  # [B, K, C]
        P2_proj = F.normalize(self.proto_proj2(P2), p=2, dim=-1)  # [B, K, C]

        # 计算原型间的相关性温度矩阵: [B, K, K]
        tau = torch.clamp(self.temperature, min=0.01, max=1.0)
        sim_matrix = torch.bmm(P1_proj, P2_proj.transpose(1, 2)) / tau

        # 传输矩阵 (Transport Matrix): [B, K, K]
        T_matrix = F.softmax(sim_matrix, dim=-1)

        # 利用 T2 的原型丰富 T1 的原型表征: [B, K, C]
        P1_transferred = torch.bmm(T_matrix, P2)

        # ===== Step 3: 原型-像素反向空间投影 =====
        # 将精炼后的原型映射回 2D 空间: [B, K, H, W] -> [B, C, H, W]
        S1_flat = S1.view(B, self.num_prototypes, -1)  # [B, K, HW]
        P_trans_flat = P1_transferred.permute(0, 2, 1)  # [B, C, K]

        f_proto_spatial = torch.bmm(P_trans_flat, S1_flat).view(B, C, H, W)

        # ===== Step 4: 变化门控调制与最终特征重构 =====
        gate = self.change_gate(f_cd)  # [B, C, H, W]

        # 融合原始特征与原型空间重建特征
        f_combined = torch.cat([f_pre, f_proto_spatial * gate], dim=1)
        f_refined = self.spatial_refine(f_combined)

        out = identity + self.gamma * f_refined

        # ===== 数值安全兜底，防止出现 NaN/Inf =====
        if torch.isnan(out).any() or torch.isinf(out).any():
            out = torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
            if torch.isnan(out).any():
                out = identity

        return out
