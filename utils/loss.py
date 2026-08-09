import torch
import torch.nn.functional as F
from torch.autograd import Variable
import torch.nn as nn

"""
clearscd的bscc损失
"""
class BSCCLoss(nn.Module):
    '''mymodel consistency between CVAPS module and semantic features'''

    def __init__(self, margin=2.0):
        super().__init__()
        self.m = margin
        self.eps = 1e-4

    def forward(self, pred, tar, tar_true):
        utar = 1 - tar  # unchanged probability
        utar_true = 1 - tar_true  # unchanged area truth
        n_u = ((utar_true == 1) * utar).sum() + self.eps
        n_c = ((tar_true == 1) * tar).sum() + self.eps

        loss = 0.5 * torch.sum(utar * (utar_true == 1) * torch.pow(pred, 2)) / n_u + \
               0.5 * torch.sum(tar * (tar_true == 1) * torch.pow(torch.clamp(self.m - pred, min=0.0), 2)) / n_c

        return loss / 128  # channel mean
# Recommend
"""
适用场景：
- 用于多分类语义分割任务（每个像素属于多个类别之一）。
- 输入通常为 shape (N, C, H, W)，标签为 (N, H, W)。
- 支持类别权重和忽略某些标签（如背景）。

使用方式：
- 直接作为 loss = CrossEntropyLoss2d()(inputs, targets)
- 或函数式 loss = CrossEntropy2d(inputs, targets, weight=..., size_average=...)
"""
class CrossEntropyLoss2d(nn.Module):
    def __init__(self, weight=None, ignore_index=-1):
        super(CrossEntropyLoss2d, self).__init__()
        # 使用NLLLoss作为基础损失函数
        self.nll_loss = nn.NLLLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction='mean'  # 使用mean替代已弃用的elementwise_mean
        )

    def forward(self, inputs, targets):
        return self.nll_loss(F.log_softmax(inputs, dim=1), targets)


# this may be unstable sometimes.Notice set the size_average
def CrossEntropy2d(input, target, weight=None, size_average=False):
    """二维交叉熵损失函数
    
    Args:
        input (Tensor): 形状为(N,C,H,W)的输入张量
        target (Tensor): 形状为(N,H,W)的目标张量
        weight (Tensor, optional): 各类别的权重
        size_average (bool): 是否对损失进行平均化
    
    Returns:
        Tensor: 计算得到的损失值
    """
    # 获取输入张量的维度
    n, c, h, w = input.size()

    # 调整输入张量的维度顺序并确保连续性
    input = input.transpose(1, 2).transpose(2, 3).contiguous()
    
    # 根据目标掩码筛选有效的输入数据
    input = input[target.view(n, h, w, 1).repeat(1, 1, 1, c) >= 0].view(-1, c)

    # 创建目标掩码并筛选有效的目标数据
    target_mask = target >= 0
    target = target[target_mask]
    
    # 计算交叉熵损失
    loss = F.cross_entropy(input, target, weight=weight, reduction='sum')
    
    # 如果需要,对损失进行平均化处理
    if size_average:
        loss = loss / target_mask.sum().item()

    return loss
"""
适用场景：
- 用于二分类分割任务（如前景/背景），尤其是正负样本极度不平衡时。
- 可以为正负样本分别设置权重，提升模型对少数类的关注。
- weighted_BCE_logits 适用于模型输出未经过sigmoid的logits。

使用方式：
- loss = weighted_BCE(pred, label, weight_pos=..., weight_neg=...)
- loss = weighted_BCE_logits(logits, label, weight_pos=..., weight_neg=...)
"""
def weighted_BCE(output, target, weight_pos=None, weight_neg=None):
    """加权二元交叉熵损失函数
    
    Args:
        output (Tensor): 模型输出的预测概率
        target (Tensor): 目标标签
        weight_pos (float, optional): 正样本的权重
        weight_neg (float, optional): 负样本的权重
    
    Returns:
        Tensor: 计算得到的加权BCE损失值
    """
    # 将输出值裁剪到有效范围内,避免log(0)的情况
    output = torch.clamp(output, min=1e-8, max=1-1e-8)
    
    if weight_pos is not None:
        # 使用权重分别计算正负样本的损失        
        loss = weight_pos * (target * torch.log(output)) + \
               weight_neg * ((1 - target) * torch.log(1 - output))
    else:
        # 不使用权重的标准BCE损失计算
        loss = target * torch.log(output) + (1 - target) * torch.log(1 - output)

    # 计算负的平均损失值
    return torch.neg(torch.mean(loss))

def weighted_BCE_logits(logit_pixel, truth_pixel, weight_pos=0.25, weight_neg=0.75):

    # 将输入展平为一维张量
    logit = logit_pixel.view(-1)
    truth = truth_pixel.view(-1)
    
    # 确保输入和标签形状一致
    assert(logit.shape==truth.shape)

    # 计算每个样本的BCE损失,不进行reduction
    loss = F.binary_cross_entropy_with_logits(logit, truth, reduction='none')
    
    # 区分正负样本
    pos = (truth>0.5).float()  # 正样本掩码
    neg = (truth<0.5).float()  # 负样本掩码
    
    # 计算正负样本数量(加入小量避免除零)
    pos_num = pos.sum().item() + 1e-12
    neg_num = neg.sum().item() + 1e-12
    
    # 分别计算正负样本的加权损失并求和
    loss = (weight_pos*pos*loss/pos_num + weight_neg*neg*loss/neg_num).sum()

    return loss
"""
适用场景：
- 解决类别极度不平衡问题的多分类/二分类分割任务。
- 通过调节 gamma 和 alpha，降低易分样本的损失权重，聚焦难分样本。
- FocalLoss2d 适合2D分割任务。

使用方式：
- loss = FocalLoss(alpha=..., gamma=...)(pred, label)
- loss = FocalLoss2d(gamma=...)(pred, label)
"""
class FocalLoss(nn.Module):
    """Focal Loss损失函数
    
    用于处理类别不平衡问题的改进版交叉熵损失函数。通过降低易分类样本的权重,
    使模型更关注难分类样本。
    
    参数:
        alpha (float): 平衡因子,用于平衡正负样本,默认0.5
        gamma (float): 聚焦参数,用于调节易分和难分样本的权重,默认2
        weight (Tensor, optional): 各类别的权重
        ignore_index (int): 计算损失时需要忽略的目标值,默认255
    """
    def __init__(self, alpha=0.5, gamma=2, weight=None, ignore_index=255):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.weight = weight
        self.ignore_index = ignore_index
        # 使用CrossEntropyLoss作为基础损失函数
        self.ce_fn = nn.CrossEntropyLoss(
            weight=self.weight,
            ignore_index=self.ignore_index
        )

    def forward(self, preds, labels):
        """
        参数:
            preds (Tensor): 模型预测输出
            labels (Tensor): 真实标签
            
        返回:
            Tensor: 计算得到的focal loss值
        """
        # 计算交叉熵损失的负值
        logpt = -self.ce_fn(preds, labels)
        # 计算预测概率
        pt = torch.exp(logpt)
        # 根据focal loss公式计算最终损失
        # FL = -α(1-pt)^γ * log(pt)
        loss = -((1 - pt) ** self.gamma) * self.alpha * logpt
        return loss

class FocalLoss2d(nn.Module):
    """二维Focal Loss损失函数
    
    用于处理2D图像分割任务的Focal Loss。通过降低易分类样本的权重来解决类别不平衡问题。
    
    参数:
        gamma (float): 聚焦参数,用于调节易分和难分样本的权重,默认0
        weight (Tensor, optional): 各类别的权重
        size_average (bool): 是否对损失进行平均化,默认True
        ignore_index (int): 计算损失时需要忽略的目标值,默认-1
    """
    def __init__(self, gamma=0, weight=None, size_average=True, ignore_index=-1):
        super(FocalLoss2d, self).__init__()
        self.gamma = gamma
        self.weight = weight
        self.size_average = size_average
        self.ignore_index = ignore_index

    def forward(self, input, target):
        """
        参数:
            input (Tensor): 形状为(N,C,H,W)的预测张量
            target (Tensor): 形状为(N,H,W)或(N,1,H,W)的目标张量
            
        返回:
            Tensor: 计算得到的focal loss值
        """
        # 调整输入维度为(N*H*W, C)
        if input.dim() > 2:
            input = input.contiguous().view(input.size(0), input.size(1), -1)
            input = input.transpose(1, 2)
            input = input.contiguous().view(-1, input.size(2)).squeeze()
            
        # 调整目标维度为(N*H*W,)
        if target.dim() == 4:
            target = target.contiguous().view(target.size(0), target.size(1), -1)
            target = target.transpose(1, 2)
            target = target.contiguous().view(-1, target.size(2)).squeeze()
        elif target.dim() == 3:
            target = target.view(-1)
        else:
            target = target.view(-1, 1)

        # 计算交叉熵损失
        weight = Variable(self.weight)
        logpt = -F.cross_entropy(input, target, ignore_index=self.ignore_index)
        pt = torch.exp(logpt)

        # 计算focal loss: -((1-pt)^gamma) * log(pt)
        loss = -((1-pt)**self.gamma) * logpt

        # 根据size_average参数决定是否对损失进行平均化
        return loss.mean() if self.size_average else loss.sum()
"""
适用场景：
- 用于变化检测任务，度量两个时相的预测分布在变化/未变化区域的相似性。
- 适合多分类预测输出，关注变化区域和未变化区域的特征分布差异。

使用方式：
- loss = ChangeSimilarity()(pred1, pred2, label_change)
"""
class ChangeSimilarity(nn.Module):
    """input: x1, x2 multi-class predictions, c = class_num
       label_change: changed part
    """
    def __init__(self, reduction='mean'):
        super(ChangeSimilarity, self).__init__()
        # 使用余弦嵌入损失来度量两个预测之间的相似度
        self.loss_f = nn.CosineEmbeddingLoss(margin=0., reduction=reduction)
        
    def forward(self, x1, x2, label_change):
        # 获取输入张量的维度信息
        b, c, h, w = x1.size()
        
        # 对两个输入进行softmax归一化,使其转换为概率分布
        x1 = F.softmax(x1, dim=1)  # [b,c,h,w]
        x2 = F.softmax(x2, dim=1)  # [b,c,h,w]
        
        # 调整张量维度顺序,将通道维度移到最后
        x1 = x1.permute(0,2,3,1)  # [b,h,w,c]
        x2 = x2.permute(0,2,3,1)  # [b,h,w,c]
        
        # 将张量展平为二维形式,便于计算损失
        x1 = x1.reshape(b*h*w, c)  # [b*h*w,c]
        x2 = x2.reshape(b*h*w, c)  # [b*h*w,c]
        
        # 生成未变化区域的掩码
        label_unchange = ~label_change.bool()
        
        # 构造目标张量: 未变化区域为1,变化区域为-1
        target = label_unchange.float() - label_change.float()
        target = target.reshape(b*h*w)
        
        # 计算余弦嵌入损失
        # 对于未变化区域(target=1),最小化x1和x2的距离
        # 对于变化区域(target=-1),最大化x1和x2的距离
        loss = self.loss_f(x1, x2, target)
        
        return loss
"""
适用场景：

- 语义变化感知损失，适用于遥感变化检测等任务。
- 强化模型对变化区域和未变化区域的区分能力。
使用方式：

- loss = SCA_Loss()(pred1, pred2, gt_mask)
"""
class SCA_Loss(nn.Module):
    """语义变化感知损失函数
    
    用于度量两个时相图像预测结果之间的语义变化。通过余弦相似度计算变化区域和未变化区域的差异。
    
    参数:
        alpha (float): 平衡变化区域和未变化区域损失的权重系数,默认0.2
    """
    def __init__(self):
        super(SCA_Loss, self).__init__()
        # 使用余弦相似度计算预测结果间的相似性
        self.loss_f = nn.CosineSimilarity(dim=1, eps=1e-6)
        self.alpha = 0.2

    def forward(self, p1, p2, gt_mask):   
        """
        参数:
            p1 (Tensor): 第一个时相的预测结果,形状为(B,C,H,W)
            p2 (Tensor): 第二个时相的预测结果,形状为(B,C,H,W) 
            gt_mask (Tensor): 变化区域的二值掩码,形状为(B,1,H,W)
            
        返回:
            Tensor: 计算得到的SCA损失值
        """
        # 获取输入张量的维度信息
        b, c, h, w = p1.size()
        
        # 对预测结果进行softmax归一化
        p1 = F.softmax(p1, dim=1)
        p2 = F.softmax(p2, dim=1)
      
        # 生成未变化区域掩码
        un_gt_mask = 1 - gt_mask
        
        # 分别获取变化区域和未变化区域的预测
        p1_change = p1 * gt_mask  # 第一时相变化区域
        p2_change = p2 * gt_mask  # 第二时相变化区域
        p1_unchange = p1 * un_gt_mask  # 第一时相未变化区域
        p2_unchange = p2 * un_gt_mask  # 第二时相未变化区域

        # 计算变化区域和未变化区域的损失
        # 变化区域的预测应该不相似(损失项前系数为1-alpha)
        # 未变化区域的预测应该相似(损失项前系数为-alpha)
        losses = self.loss_f(p1_change.contiguous().view(b,-1), 
                           p2_change.contiguous().view(b,-1)) * (1-self.alpha) - \
                 self.alpha * self.loss_f(p1_unchange.contiguous().view(b,-1),
                                        p2_unchange.contiguous().view(b,-1))
        
        # 计算批次平均损失
        loss = torch.mean(losses)
        
        return loss
"""
适用场景：
- 用于度量两个时相预测的显著性差异，适合变化检测任务。
- 采用MSE损失，关注显著性图的变化。

使用方式：
- loss = ChangeSalience()(pred1, pred2, label_change)
"""
class ChangeSalience(nn.Module):
    """input: x1, x2 multi-class predictions, c = class_num
       label_change: changed part
    """
    def __init__(self, reduction='mean'):
        # 修复父类名称错误
        super(ChangeSalience, self).__init__()
        # 使用均方误差损失函数计算显著性差异
        self.loss_f = nn.MSELoss(reduction=reduction)
        
    def forward(self, x1, x2, label_change):
        """
        参数:
            x1 (Tensor): 第一个时相的预测结果,形状为(B,C,H,W)
            x2 (Tensor): 第二个时相的预测结果,形状为(B,C,H,W)
            label_change (Tensor): 变化区域标签,形状为(B,1,H,W)
            
        返回:
            Tensor: 计算得到的显著性损失值
        """
        # 获取输入张量的维度信息
        b, c, h, w = x1.size()
        
        # 对预测结果进行softmax归一化,并只取第一个通道(显著性图)
        x1 = F.softmax(x1, dim=1)[:,0,:,:]  # [b,h,w]
        x2 = F.softmax(x2, dim=1)[:,0,:,:]  # [b,h,w]
                
        # 计算双向MSE损失并取平均
        # detach()用于阻止梯度传播,使得每个方向的损失只影响对应的输入
        loss = self.loss_f(x1, x2.detach()) + self.loss_f(x2, x1.detach())
        return loss * 0.5
    
"""
适用场景：
- 像素级加权交叉熵损失，适合需要对不同像素赋予不同权重的分割任务。
- 常用于样本不均衡或关注特定区域的分割。

使用方式：
- loss = pix_loss(output, target, pix_weight, ignore_index=...)
"""
def pix_loss(output, target, pix_weight, ignore_index=None):
    """像素级加权交叉熵损失函数
    
    Args:
        output (Tensor): 模型输出的预测结果,形状为(B,C,H,W)
        target (Tensor): 目标标签,形状为(B,H,W)
        pix_weight (Tensor): 像素级权重,形状为(B,1,H,W)
        ignore_index (int, optional): 需要忽略的标签索引值
    
    Returns:
        Tensor: 计算得到的加权损失值
    """
    # Calculate log probabilities
    if ignore_index is not None:
        # 生成需要忽略位置的掩码
        active_pos = 1-(target==ignore_index).unsqueeze(1).cuda().float()
        # 将忽略位置的权重置为0
        pix_weight *= active_pos
        
    batch_size, _, H, W = output.size()
    # 计算对数概率
    logp = F.log_softmax(output, dim=1)
    # Gather log probabilities with respect to target
    logp = logp.gather(1, target.view(batch_size, 1, H, W))
    # Multiply with weights
    weighted_logp = (logp * pix_weight).view(batch_size, -1)
    # Rescale so that loss is in approx. same interval
    weighted_loss = weighted_logp.sum(1) / pix_weight.view(batch_size, -1).sum(1)
    # Average over mini-batch
    weighted_loss = -1.0 * weighted_loss.mean()
    return weighted_loss

"""
适用场景：
- 将标签索引转为one-hot编码，常用于DiceLoss等需要one-hot标签的损失。

使用方式：
- one_hot = make_one_hot(label, num_classes)
"""
def make_one_hot(input, num_classes):
    """Convert class index tensor to one hot encoding tensor.
    Args:
         input: A tensor of shape [N, 1, *]
         num_classes: An int of number of class
    Returns:
        A tensor of shape [N, num_classes, *]
    """
    # 获取输入张量的形状
    shape = list(input.shape)
    # 将通道维度修改为类别数
    shape[1] = num_classes
    
    # 创建与输入相同设备的零张量
    result = torch.zeros(shape, device=input.device)
    # 使用scatter_将输入索引处填充1,实现one-hot编码
    result = result.scatter_(1, input, 1)

    return result

"""
适用场景：
- 用于二分类（BinaryDiceLoss）或多分类（DiceLoss）分割任务，尤其适合类别极度不平衡时。
- 关注分割区域的重叠程度，常用于医学图像、遥感等领域。

使用方式：
- loss = BinaryDiceLoss()(pred, target)
- loss = DiceLoss()(pred, target)  # 需要one-hot编码
"""
class BinaryDiceLoss(nn.Module):
    """Dice loss of binary class
    Args:
        smooth: A float number to smooth loss, and avoid NaN error, default: 1
        p: Denominator value: \sum{x^p} + \sum{y^p}, default: 2
        predict: A tensor of shape [N, *]
        target: A tensor of shape same with predict
        reduction: Reduction method to apply, return mean over batch if 'mean',
            return sum if 'sum', return a tensor of shape [N,] if 'none'
    Returns:
        Loss tensor according to arg reduction
    Raise:
        Exception if unexpected reduction
    """
    def __init__(self, smooth=1, p=2, reduction='mean'):
        super(BinaryDiceLoss, self).__init__()
        # 平滑项,用于避免分母为0
        self.smooth = smooth
        # 指数项,用于控制分母项的计算方式
        self.p = p
        # 损失计算方式:'mean','sum'或'none'
        self.reduction = reduction

    def forward(self, predict, target):
        # 检查预测和目标的批次大小是否匹配
        assert predict.shape[0] == target.shape[0], "predict & target batch size don't match"
        
        # 将输入展平为二维张量,便于计算
        predict = predict.contiguous().view(predict.shape[0], -1)
        target = target.contiguous().view(target.shape[0], -1)

        # 计算分子:预测值和目标值的点积加平滑项
        intersection = torch.sum(predict * target, dim=1) + self.smooth
        
        # 计算分母:预测值和目标值的p次方和加平滑项
        denominator = torch.sum(predict.pow(self.p) + target.pow(self.p), dim=1) + self.smooth

        # 计算Dice损失:1减去Dice系数
        loss = 1 - intersection / denominator

        # 根据reduction参数返回相应的损失值
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        elif self.reduction == 'none':
            return loss
        else:
            raise Exception('不支持的reduction类型: {}'.format(self.reduction))



class DiceLoss(nn.Module):
    """Dice loss, need one hot encode input
    Args:
        weight: An array of shape [num_classes,]
        ignore_index: class index to ignore
        predict: A tensor of shape [N, C, *]
        target: A tensor of same shape with predict
        other args pass to BinaryDiceLoss
    Return:
        same as BinaryDiceLoss
    """
    def __init__(self, weight=None, ignore_index=None, **kwargs):
        super(DiceLoss, self).__init__()
        # 存储BinaryDiceLoss的额外参数
        self.kwargs = kwargs
        # 存储各类别的权重
        self.weight = weight
        # 存储需要忽略的类别索引
        self.ignore_index = ignore_index

    def forward(self, predict, target):
        # 检查预测和目标的形状是否匹配
        assert predict.shape == target.shape, 'predict & target shape do not match'
        
        # 创建BinaryDiceLoss实例
        dice = BinaryDiceLoss(**self.kwargs)
        
        # 初始化总损失
        total_loss = 0
        
        # 对预测结果进行softmax归一化
        predict = F.softmax(predict, dim=1)

        # 计算每个类别的Dice损失
        valid_classes = 0  # 用于记录有效的类别数
        for i in range(target.shape[1]):
            if i != self.ignore_index:
                # 计算当前类别的二元Dice损失
                dice_loss = dice(predict[:, i], target[:, i])
                
                # 如果存在权重,则应用权重
                if self.weight is not None:
                    assert self.weight.shape[0] == target.shape[1], \
                        'Expect weight shape [{}], get[{}]'.format(target.shape[1], self.weight.shape[0])
                    dice_loss *= self.weight[i]
                
                total_loss += dice_loss
                valid_classes += 1

        # 返回所有有效类别的平均损失
        return total_loss/valid_classes if valid_classes > 0 else total_loss
