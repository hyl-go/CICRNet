import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from rsacl import RSACL
from afdm import  AFDM
from ctpa import CTPA 


def initialize_weights(*models):
    for model in models:
        for module in model.modules():
            if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight)
                if getattr(module, "bias", None) is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.BatchNorm2d):
                if getattr(module, "weight", None) is not None:
                    module.weight.data.fill_(1)
                if getattr(module, "bias", None) is not None:
                    module.bias.data.zero_()


def conv1x1(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


class _DecoderBlock(nn.Module):
    def __init__(self, in_channels_high, in_channels_low, out_channels, scale_ratio=1, match_mode="up"):
        super(_DecoderBlock, self).__init__()
        self.up = nn.ConvTranspose2d(in_channels_high, in_channels_high, kernel_size=2, stride=2)
        self.match_mode = match_mode
        in_channels = in_channels_high + in_channels_low // scale_ratio
        self.transit = nn.Sequential(
            conv1x1(in_channels_low, in_channels_low // scale_ratio),
            nn.BatchNorm2d(in_channels_low // scale_ratio),
            nn.ReLU(inplace=True)
        )
        self.decode = nn.Sequential(
            conv3x3(in_channels, out_channels),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, low_feat):
        if x.size(2) != low_feat.size(2) or x.size(3) != low_feat.size(3):
            if self.match_mode == "down":
                tgt_h = min(x.size(2), low_feat.size(2))
                tgt_w = min(x.size(3), low_feat.size(3))
                if x.size(2) != tgt_h or x.size(3) != tgt_w:
                    x = F.adaptive_avg_pool2d(x, output_size=(tgt_h, tgt_w))
                if low_feat.size(2) != tgt_h or low_feat.size(3) != tgt_w:
                    low_feat = F.adaptive_avg_pool2d(low_feat, output_size=(tgt_h, tgt_w))
            elif self.match_mode == "up":
                if x.size(2) != low_feat.size(2) or x.size(3) != low_feat.size(3):
                    if (low_feat.size(2) == x.size(2) * 2) and (low_feat.size(3) == x.size(3) * 2):
                        x = self.up(x)
                    else:
                        x = F.interpolate(x, size=(low_feat.size(2), low_feat.size(3)), mode='bilinear',
                                          align_corners=False)
        low_feat = self.transit(low_feat)
        x = torch.cat((x, low_feat), dim=1)
        x = self.decode(x)
        return x


class FCN(nn.Module):
    def __init__(self, in_channels=3, pretrained=True):
        super(FCN, self).__init__()
        resnet = models.resnet34(pretrained)
        newconv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        newconv1.weight.data[:, 0:3, :, :].copy_(resnet.conv1.weight.data[:, 0:3, :, :])
        if in_channels > 3:
            newconv1.weight.data[:, 3:in_channels, :, :].copy_(resnet.conv1.weight.data[:, 0:in_channels - 3, :, :])
        self.layer0 = nn.Sequential(newconv1, resnet.bn1, resnet.relu)
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        for n, m in self.layer3.named_modules():
            if 'conv1' in n or 'downsample.0' in n:
                try:
                    m.stride = (1, 1)
                except:
                    pass
        for n, m in self.layer4.named_modules():
            if 'conv1' in n or 'downsample.0' in n:
                try:
                    m.stride = (1, 1)
                except:
                    pass
        self.head = nn.Sequential(
            nn.Conv2d(512, 128, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(128), nn.ReLU()
        )
        initialize_weights(self.head)

    def forward(self, x):
        x = self.layer0(x)
        x = self.maxpool(x)
        x_low = self.layer1(x)
        x = self.layer2(x_low)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.head(x)
        return x, x_low


class ResBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(ResBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out


class MYMODEL(nn.Module):
    def __init__(self, in_channels=3, num_classes=7,
                 use_cecau=True, use_dcsfm=True,
                 D_feat=128, D_proj=64,
                 K1=50, K2=20, N_mem=200,
                 tau_sim=0.07, pseudo_tau=0.9,
                 num_prototypes=8,
                 alpha=0.5, beta=0.0,
                 warmup_epochs=5):
        super(MYMODEL, self).__init__()

        self.use_cecau = use_cecau
        self.use_dcsfm = use_dcsfm

        self.FCN = FCN(in_channels, pretrained=True)
        self.num_classes = num_classes
        self.Dec1 = _DecoderBlock(128, 64, 128)
        self.Dec2 = _DecoderBlock(128, 64, 128)
        self.DecCD = _DecoderBlock(128, 128, 128, scale_ratio=2)

        self.classifier1 = nn.Conv2d(D_feat, num_classes, kernel_size=1)
        self.classifier2 = nn.Conv2d(D_feat, num_classes, kernel_size=1)

        self.resCD = self._make_layer(ResBlock, D_feat, D_feat, 6, stride=1)
        self.classifierCD = nn.Sequential(
            nn.Conv2d(D_feat, 64, kernel_size=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 1, kernel_size=1)
        )

        # ====== 根据开关条件实例化模块 ======
        if self.use_dcsfm:
            self.cafm = AFDM(in_channels=D_feat)

        if self.use_cecau:
            self.carm1 = CTPA(in_channels=D_feat, num_prototypes=num_prototypes)
            self.carm2 = CTPA(in_channels=D_feat, num_prototypes=num_prototypes)

        self.rsacl = RSACL(
            in_channels=D_feat, num_classes=num_classes, proj_dim=D_proj,
            K1=K1, K2=K2, N_mem=N_mem, tau_sim=tau_sim,
            pseudo_tau=pseudo_tau, alpha=alpha, warmup_epochs=warmup_epochs
        )

        # ====== 动态权重初始化 ======
        init_modules = [self.classifier1, self.classifier2, self.resCD, self.classifierCD,
                        self.Dec1, self.Dec2, self.DecCD, self.rsacl.proj_head.net]
        if self.use_dcsfm:
            init_modules.append(self.cafm)
        if self.use_cecau:
            init_modules.extend([self.carm1, self.carm2])

        initialize_weights(*init_modules)

    def _make_layer(self, block, inplanes, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or inplanes != planes:
            downsample = nn.Sequential(conv1x1(inplanes, planes, stride), nn.BatchNorm2d(planes))
        layers = []
        layers.append(block(inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def base_forward(self, x):
        return self.FCN(x)

    def forward(self, x1, x2):
        x_size = x1.size()
        f1, x1_low = self.base_forward(x1)
        f2, x2_low = self.base_forward(x2)

        f1 = self.Dec1(f1, x1_low)
        f2 = self.Dec2(f2, x2_low)


        if self.use_dcsfm:
            cd = self.cafm(f1, f2)
        else:
            # 退化为最基础的绝对特征差
            cd = torch.abs(f1 - f2)

        cd_feat = self.resCD(cd)
        cd_feat = self.DecCD(cd_feat, torch.cat([x1_low, x2_low], 1))

        change = self.classifierCD(cd_feat)

        if self.use_cecau:
            f2_refined = self.carm2(f_pre=f2, f_post=f1, f_cd=cd_feat)
            f1_refined = self.carm1(f_pre=f1, f_post=f2, f_cd=cd_feat)
        else:
            f1_refined = f1
            f2_refined = f2

        logits1_low = self.classifier1(f1_refined)
        logits2_low = self.classifier2(f2_refined)

        change_up = F.interpolate(change, size=x_size[2:], mode='bilinear', align_corners=False)
        logits1_up = F.interpolate(logits1_low, size=x_size[2:], mode='bilinear', align_corners=False)
        logits2_up = F.interpolate(logits2_low, size=x_size[2:], mode='bilinear', align_corners=False)

        return {
            'feat1': f1_refined, 'feat2': f2_refined,
            'logits1_low': logits1_low, 'logits2_low': logits2_low,
            'logits1': logits1_up, 'logits2': logits2_up,
            'change': change_up
        }


if __name__ == '__main__':
    model = MYMODEL(3, num_classes=7)
    t1 = torch.randn(8, 3, 512, 512)
    t2 = torch.randn(8, 3, 512, 512)
    L_T1 = torch.randint(0, 7, (8, 512, 512))  
    L_T2 = torch.randint(0, 7, (8, 512, 512))

    out = model(t1, t2)

    print(f"Main output shapes: {out['logits1'].shape}, {out['change'].shape}")
