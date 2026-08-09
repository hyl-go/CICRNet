import os
from math import ceil

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd import Variable


def check_mkdir(dir_name):
    if not os.path.exists(dir_name):
        os.mkdir(dir_name)


def initialize_weights(*models):
    """初始化模型权重
    
    Args:
        *models: 一个或多个需要初始化的模型
        
    功能说明:
        - 对卷积层和全连接层使用 kaiming normal 初始化权重
        - 将卷积层和全连接层的偏置初始化为0
        - 对BN层的gamma设为1,beta设为0
    """
    for model in models:
        for module in model.modules():
            if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight)
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.BatchNorm2d):
                module.weight.data.fill_(1)
                module.bias.data.zero_()


def get_upsampling_weight(in_channels, out_channels, kernel_size):
    """生成上采样的权重矩阵
    
    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数  
        kernel_size: 卷积核大小
        
    Returns:
        torch.Tensor: 双线性插值的上采样权重
    """
    # 计算中心点位置
    factor = (kernel_size + 1) // 2
    center = factor - 1 if kernel_size % 2 == 1 else factor - 0.5
    
    # 生成网格坐标
    og = np.ogrid[:kernel_size, :kernel_size]
    
    # 计算双线性插值权重
    filt = (1 - np.abs(og[0] - center) / factor) * (1 - np.abs(og[1] - center) / factor)
    
    # 创建输出权重张量
    weight = np.zeros((in_channels, out_channels, kernel_size, kernel_size), dtype=np.float64)
    
    # 为每个通道赋值双线性插值权重
    for i in range(in_channels):
        for j in range(out_channels):
            weight[i, j] = filt
            
    # 转换为PyTorch张量
    return torch.from_numpy(weight).float()



def _fast_hist(label_pred, label_true, num_classes):
    """快速计算混淆矩阵
    
    Args:
        label_pred: 预测的标签
        label_true: 真实的标签
        num_classes: 类别数量
        
    Returns:
        numpy.ndarray: 混淆矩阵,形状为(num_classes, num_classes)
        
    说明:
        - 使用mask过滤掉无效标签
        - 通过一维展开和bincount快速统计各类别组合出现次数
        - 最后重塑为混淆矩阵形式返回
    """
    # 创建有效标签的掩码
    mask = (label_true >= 0) & (label_true < num_classes)
    
    # 计算混淆矩阵
    # 将二维标签映射到一维空间: label_true * num_classes + label_pred
    hist = np.bincount(
        num_classes * label_true[mask].astype(int) + 
        label_pred[mask],
        minlength=num_classes ** 2
    ).reshape(num_classes, num_classes)
    
    return hist


def evaluate(predictions, gts, num_classes):
    """评估语义分割模型的性能指标
    
    Args:
        predictions: 模型预测结果列表
        gts: 真实标签列表
        num_classes: 类别数量
        
    Returns:
        acc: 像素级别的总体准确率
        acc_cls: 各类别平均准确率
        mean_iu: 平均交并比(mIoU)
        fwavacc: 频权平均准确率
    """
    # 初始化混淆矩阵
    hist = np.zeros((num_classes, num_classes))
    
    # 累积所有样本的混淆矩阵
    for lp, lt in zip(predictions, gts):
        hist += _fast_hist(lp.flatten(), lt.flatten(), num_classes)
    
    # 计算总体像素准确率
    acc = np.diag(hist).sum() / hist.sum()
    
    # 计算各类别平均准确率
    acc_cls = np.diag(hist) / hist.sum(axis=1)
    acc_cls = np.nanmean(acc_cls)
    
    # 计算各类别IoU和平均IoU
    iu = np.diag(hist) / (hist.sum(axis=1) + hist.sum(axis=0) - np.diag(hist))
    mean_iu = np.nanmean(iu)
    
    # 计算频权平均准确率
    freq = hist.sum(axis=1) / hist.sum()
    fwavacc = (freq[freq > 0] * iu[freq > 0]).sum()
    
    return acc, acc_cls, mean_iu, fwavacc


class PolyLR(object):
    """多项式学习率调整器
    
    用于实现多项式衰减的学习率调度。随着训练迭代次数增加,
    学习率按照多项式曲线进行衰减。
    
    参数:
        optimizer: torch.optim - 优化器对象
        curr_iter: int - 当前迭代次数
        max_iter: int - 最大迭代次数
        lr_decay: float - 学习率衰减指数
    """
    def __init__(self, optimizer, curr_iter, max_iter, lr_decay):
        self.max_iter = float(max_iter)
        # 保存每个参数组的初始学习率
        self.init_lr_groups = []
        for p in optimizer.param_groups:
            self.init_lr_groups.append(p['lr'])
        self.param_groups = optimizer.param_groups
        self.curr_iter = curr_iter
        self.lr_decay = lr_decay

    def step(self):
        """更新学习率
        
        根据当前迭代次数,使用多项式衰减公式计算新的学习率:
        new_lr = init_lr * (1 - curr_iter/max_iter)^decay
        """
        for idx, p in enumerate(self.param_groups):
            p['lr'] = self.init_lr_groups[idx] * (1 - self.curr_iter / self.max_iter) ** self.lr_decay


# just a try, not recommend to use
class Conv2dDeformable(nn.Module):
    """可变形卷积层实现
    
    通过学习偏移量来实现卷积核的动态变形,增强模型的几何变换建模能力。
    
    参数:
        regular_filter (nn.Conv2d): 常规卷积层
        cuda (bool): 是否使用GPU加速
    """
    def __init__(self, regular_filter, cuda=True):
        super(Conv2dDeformable, self).__init__()
        assert isinstance(regular_filter, nn.Conv2d)
        self.regular_filter = regular_filter
        # 用于学习偏移量的卷积层
        self.offset_filter = nn.Conv2d(
            regular_filter.in_channels, 
            2 * regular_filter.in_channels,
            kernel_size=3,
            padding=1, 
            bias=False
        )
        # 初始化偏移量卷积层权重
        self.offset_filter.weight.data.normal_(0, 0.0005)
        self.input_shape = None
        self.grid_w = None
        self.grid_h = None
        self.cuda = cuda

    def forward(self, x):
        x_shape = x.size()  # (b, c, h, w)
        # 计算偏移量
        offset = self.offset_filter(x)  # (b, 2*c, h, w)
        # 分离水平和垂直方向的偏移量
        offset_w, offset_h = torch.split(offset, self.regular_filter.in_channels, 1)  # (b, c, h, w)
        offset_w = offset_w.contiguous().view(-1, int(x_shape[2]), int(x_shape[3]))  # (b*c, h, w)
        offset_h = offset_h.contiguous().view(-1, int(x_shape[2]), int(x_shape[3]))  # (b*c, h, w)
        
        # 生成采样网格
        if not self.input_shape or self.input_shape != x_shape:
            self.input_shape = x_shape
            # 创建标准网格
            grid_w, grid_h = np.meshgrid(
                np.linspace(-1, 1, x_shape[3]), 
                np.linspace(-1, 1, x_shape[2])
            )  # (h, w)
            grid_w = torch.Tensor(grid_w)
            grid_h = torch.Tensor(grid_h)
            if self.cuda:
                grid_w = grid_w.cuda()
                grid_h = grid_h.cuda()
            self.grid_w = nn.Parameter(grid_w)
            self.grid_h = nn.Parameter(grid_h)
            
        # 计算最终采样位置
        offset_w = offset_w + self.grid_w  # (b*c, h, w)
        offset_h = offset_h + self.grid_h  # (b*c, h, w)
        
        # 执行变形采样
        x = x.contiguous().view(-1, int(x_shape[2]), int(x_shape[3])).unsqueeze(1)  # (b*c, 1, h, w)
        x = F.grid_sample(x, torch.stack((offset_h, offset_w), 3))  # (b*c, h, w)
        
        # 重塑张量并应用常规卷积
        x = x.contiguous().view(-1, int(x_shape[1]), int(x_shape[2]), int(x_shape[3]))  # (b, c, h, w)
        x = self.regular_filter(x)
        return x


def sliced_forward(single_forward):
    """切片前向传播装饰器
    
    将输入图像切成小块进行前向传播,用于处理大尺寸图像。
    支持多尺度测试和辅助损失。
    
    Args:
        single_forward: 原始的前向传播函数
        
    Returns:
        wrapper: 装饰后的前向传播函数
    """
    def _pad(x, crop_size):
        """对输入张量进行填充
        
        Args:
            x: 输入张量
            crop_size: 裁剪大小
            
        Returns:
            填充后的张量和填充值
        """
        h, w = x.size()[2:]
        pad_h = max(crop_size - h, 0)
        pad_w = max(crop_size - w, 0)
        x = F.pad(x, (0, pad_w, 0, pad_h))
        return x, pad_h, pad_w

    def wrapper(self, x):
        # 获取输入尺寸
        batch_size, _, ori_h, ori_w = x.size()
        
        # 训练模式且使用辅助损失
        if self.training and self.use_aux:
            outputs_all_scales = Variable(torch.zeros((batch_size, self.num_classes, ori_h, ori_w))).cuda()
            aux_all_scales = Variable(torch.zeros((batch_size, self.num_classes, ori_h, ori_w))).cuda()
            
            # 多尺度处理
            for s in self.scales:
                # 缩放输入
                new_size = (int(ori_h * s), int(ori_w * s))
                scaled_x = F.upsample(x, size=new_size, mode='bilinear')
                scaled_x = Variable(scaled_x).cuda()
                scaled_h, scaled_w = scaled_x.size()[2:]
                long_size = max(scaled_h, scaled_w)

                # 大尺寸图像需要切片处理
                if long_size > self.crop_size:
                    count = torch.zeros((scaled_h, scaled_w))
                    outputs = Variable(torch.zeros((batch_size, self.num_classes, scaled_h, scaled_w))).cuda()
                    aux_outputs = Variable(torch.zeros((batch_size, self.num_classes, scaled_h, scaled_w))).cuda()
                    
                    # 计算切片参数
                    stride = int(ceil(self.crop_size * self.stride_rate))
                    h_step_num = int(ceil((scaled_h - self.crop_size) / stride)) + 1
                    w_step_num = int(ceil((scaled_w - self.crop_size) / stride)) + 1
                    
                    # 逐块处理
                    for yy in range(h_step_num):
                        for xx in range(w_step_num):
                            sy, sx = yy * stride, xx * stride
                            ey, ex = sy + self.crop_size, sx + self.crop_size
                            
                            # 提取并处理子块
                            x_sub = scaled_x[:, :, sy: ey, sx: ex]
                            x_sub, pad_h, pad_w = _pad(x_sub, self.crop_size)
                            outputs_sub, aux_sub = single_forward(self, x_sub)
                            
                            # 处理边界情况
                            if sy + self.crop_size > scaled_h:
                                outputs_sub = outputs_sub[:, :, : -pad_h, :]
                                aux_sub = aux_sub[:, :, : -pad_h, :]
                            if sx + self.crop_size > scaled_w:
                                outputs_sub = outputs_sub[:, :, :, : -pad_w]
                                aux_sub = aux_sub[:, :, :, : -pad_w]
                                
                            # 合并结果
                            outputs[:, :, sy: ey, sx: ex] = outputs_sub
                            aux_outputs[:, :, sy: ey, sx: ex] = aux_sub
                            count[sy: ey, sx: ex] += 1
                            
                    # 计算平均值
                    count = Variable(count).cuda()
                    outputs = outputs / count
                    aux_outputs = aux_outputs / count
                else:
                    # 小尺寸图像直接处理
                    scaled_x, pad_h, pad_w = _pad(scaled_x, self.crop_size)
                    outputs, aux_outputs = single_forward(self, scaled_x)
                    outputs = outputs[:, :, : -pad_h, : -pad_w]
                    aux_outputs = aux_outputs[:, :, : -pad_h, : -pad_w]
                    
                # 累加多尺度结果
                outputs_all_scales += outputs
                aux_all_scales += aux_outputs
                
            return outputs_all_scales / len(self.scales), aux_all_scales
            
        # 测试模式
        else:
            outputs_all_scales = Variable(torch.zeros((batch_size, self.num_classes, ori_h, ori_w))).cuda()
            
            # 多尺度处理
            for s in self.scales:
                new_size = (int(ori_h * s), int(ori_w * s))
                scaled_x = F.upsample(x, size=new_size, mode='bilinear')
                scaled_h, scaled_w = scaled_x.size()[2:]
                long_size = max(scaled_h, scaled_w)

                if long_size > self.crop_size:
                    # 大尺寸图像切片处理
                    count = torch.zeros((scaled_h, scaled_w))
                    outputs = Variable(torch.zeros((batch_size, self.num_classes, scaled_h, scaled_w))).cuda()
                    stride = int(ceil(self.crop_size * self.stride_rate))
                    h_step_num = int(ceil((scaled_h - self.crop_size) / stride)) + 1
                    w_step_num = int(ceil((scaled_w - self.crop_size) / stride)) + 1
                    
                    for yy in range(h_step_num):
                        for xx in range(w_step_num):
                            sy, sx = yy * stride, xx * stride
                            ey, ex = sy + self.crop_size, sx + self.crop_size
                            x_sub = scaled_x[:, :, sy: ey, sx: ex]
                            x_sub, pad_h, pad_w = _pad(x_sub, self.crop_size)
                            outputs_sub = single_forward(self, x_sub)
                            
                            if sy + self.crop_size > scaled_h:
                                outputs_sub = outputs_sub[:, :, : -pad_h, :]
                            if sx + self.crop_size > scaled_w:
                                outputs_sub = outputs_sub[:, :, :, : -pad_w]
                                
                            outputs[:, :, sy: ey, sx: ex] = outputs_sub
                            count[sy: ey, sx: ex] += 1
                            
                    count = Variable(count).cuda()
                    outputs = outputs / count
                else:
                    # 小尺寸图像直接处理
                    scaled_x, pad_h, pad_w = _pad(scaled_x, self.crop_size)
                    outputs = single_forward(self, scaled_x)
                    outputs = outputs[:, :, : -pad_h, : -pad_w]
                    
                outputs_all_scales += outputs
                
            return outputs_all_scales / len(self.scales)

    return wrapper
