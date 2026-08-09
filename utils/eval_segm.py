#!/usr/bin/python

'''
Martin Kersner, m.kersner@gmail.com
2015/11/30
Evaluation metrics for image segmentation inspired by
paper Fully Convolutional Networks for Semantic Segmentation.
'''

import numpy as np
"""
像素准确率：
这个指标反映的是 模型对所有像素的整体分类准确率 ，而不是单个类别的准确率。
将所有类别的正确像素数总和（ sum_n_ii ）除以所有类别的真实像素总和（ sum_t_i ），得到整体的像素准确率。
输入是单张图像的预测结果和对应的真实标签

- 反映内容 ：衡量模型对 所有像素的整体分类准确率 ，即模型总体上有多少像素被正确分类。
- 优缺点 ：
- 优点：直观、简单，能反映整体表现。
- 缺点：对类别不平衡的数据不敏感，大类别主导时，小类别表现差也可能被掩盖。
"""
def pixel_accuracy(eval_segm, gt_segm):
    '''
    sum_i(n_ii) / sum_i(t_i)
    '''

    check_size(eval_segm, gt_segm)

    # 从真实标签中提取类别信息
    cl, n_cl = extract_classes(gt_segm)
    # 根据类别提取预测结果和真实标签的掩码
    eval_mask, gt_mask = extract_both_masks(eval_segm, gt_segm, cl, n_cl)

    # 计算正确预测的像素总数和真实标签中的像素总数
    sum_n_ii = 0  # 正确预测的像素数
    sum_t_i = 0   # 真实标签中的总像素数

    # 遍历每个类别
    for i, c in enumerate(cl):
        # 获取当前类别的预测掩码和真实掩码
        curr_eval_mask = eval_mask[i, :, :]
        curr_gt_mask = gt_mask[i, :, :]

        # 计算当前类别下正确预测的像素数(交集)
        sum_n_ii += np.sum(np.logical_and(curr_eval_mask, curr_gt_mask))
        # 累加真实标签中的像素数
        sum_t_i += np.sum(curr_gt_mask)
 
    # 计算像素准确率
    if (sum_t_i == 0):
        pixel_accuracy_ = 0  # 避免除零错误
    else:
        # 像素准确率 = 正确预测的像素数 / 总像素数
        pixel_accuracy_ = sum_n_ii / sum_t_i

    return pixel_accuracy_

"""
平均准确率：
对每个类别分别计算准确率（该类别下预测正确的像素数 / 该类别真实像素总数），然后对所有类别的准确率取平均。

- 反映内容 ：衡量模型对 每个类别的平均分类能力 ，即每个类别被正确分类的比例，然后平均。
- 优缺点 ：
- 优点：对类别不平衡更敏感，能反映小类别的表现。
- 缺点：如果某些类别像素极少，平均值可能受极端值影响。
"""
def mean_accuracy(eval_segm, gt_segm):
    '''
    (1/n_cl) sum_i(n_ii/t_i)
    '''

    # 检查输入图像尺寸是否一致
    check_size(eval_segm, gt_segm)

    # 从真实标签中提取类别信息
    cl, n_cl = extract_classes(gt_segm)
    # 根据类别提取预测结果和真实标签的掩码
    eval_mask, gt_mask = extract_both_masks(eval_segm, gt_segm, cl, n_cl)

    # 初始化每个类别的准确率列表
    accuracy = list([0]) * n_cl

    # 遍历每个类别,计算各自的准确率
    for i, c in enumerate(cl):
        # 获取当前类别的预测掩码和真实掩码
        curr_eval_mask = eval_mask[i, :, :]
        curr_gt_mask = gt_mask[i, :, :]

        # 计算当前类别下正确预测的像素数(交集)
        n_ii = np.sum(np.logical_and(curr_eval_mask, curr_gt_mask))
        # 计算当前类别在真实标签中的像素总数
        t_i  = np.sum(curr_gt_mask)
 
        # 计算当前类别的准确率,避免除零错误
        if (t_i != 0):
            accuracy[i] = n_ii / t_i

    # 计算所有类别准确率的平均值
    mean_accuracy_ = np.mean(accuracy)
    return mean_accuracy_

def mean_IU(eval_segm, gt_segm):
    '''
    (1/n_cl) * sum_i(n_ii / (t_i + sum_j(n_ji) - n_ii))
    '''
    """
    平均交并比(Mean IoU):
    对每个类别计算IoU(交集/并集),然后取平均值。IoU = 交集/并集 = TP/(TP+FP+FN)
    
    - 反映内容：衡量模型对每个类别的分割精确度,同时考虑了过分割(FP)和欠分割(FN)的情况
    - 优缺点：
      - 优点：综合评价指标,对分割质量要求更严格
      - 缺点：计算相对复杂,对小目标类别可能不够敏感
    
    参数:
        eval_segm: 模型预测的分割结果
        gt_segm: 真实标签
    返回:
        mean_IU_: 平均交并比
    """
    # 检查输入图像尺寸是否一致
    check_size(eval_segm, gt_segm)

    # 获取预测结果和真实标签中的所有类别
    cl, n_cl   = union_classes(eval_segm, gt_segm)
    # 获取真实标签中的类别数量
    _, n_cl_gt = extract_classes(gt_segm)
    # 提取预测结果和真实标签的掩码
    eval_mask, gt_mask = extract_both_masks(eval_segm, gt_segm, cl, n_cl)

    # 初始化每个类别的IoU列表
    IU = list([0]) * n_cl

    # 遍历每个类别计算IoU
    for i, c in enumerate(cl):
        # 获取当前类别的预测掩码和真实掩码
        curr_eval_mask = eval_mask[i, :, :]
        curr_gt_mask = gt_mask[i, :, :]
 
        # 如果预测或真实掩码中没有像素,跳过该类别
        if (np.sum(curr_eval_mask) == 0) or (np.sum(curr_gt_mask) == 0):
            continue

        # 计算交集(TP)
        n_ii = np.sum(np.logical_and(curr_eval_mask, curr_gt_mask))
        # 计算真实标签中的像素数(TP+FN)
        t_i  = np.sum(curr_gt_mask)
        # 计算预测结果中的像素数(TP+FP)
        n_ij = np.sum(curr_eval_mask)

        # 计算IoU: 交集/(TP+FP+FN)
        IU[i] = n_ii / (t_i + n_ij - n_ii)
 
    # 计算所有类别IoU的平均值
    mean_IU_ = np.sum(IU) / n_cl_gt
    return mean_IU_

def frequency_weighted_IU(eval_segm, gt_segm):
    '''
    sum_k(t_k)^(-1) * sum_i((t_i*n_ii)/(t_i + sum_j(n_ji) - n_ii))
    '''
    """
    适用场景 ：适合类别分布极度不均衡、主流类别更重要的实际应用。
    频率加权交并比(Frequency Weighted IoU):
    考虑每个类别像素出现频率的IoU加权平均。权重为该类别像素数占总像素数的比例。
    
    - 反映内容：在计算平均IoU时考虑类别的频率/重要性,频率高的类别权重更大
    - 优缺点：
      - 优点：考虑了类别的实际分布,更符合实际场景
      - 缺点：可能会偏向于主导类别,对小类别不够敏感
    
    参数:
        eval_segm: 模型预测的分割结果
        gt_segm: 真实标签
    返回:
        frequency_weighted_IU_: 频率加权的平均交并比
    """
    # 检查输入图像尺寸是否一致
    check_size(eval_segm, gt_segm)

    # 获取预测结果和真实标签中的所有类别
    cl, n_cl = union_classes(eval_segm, gt_segm)
    # 提取预测结果和真实标签的掩码
    eval_mask, gt_mask = extract_both_masks(eval_segm, gt_segm, cl, n_cl)

    # 初始化每个类别的加权IoU列表
    frequency_weighted_IU_ = list([0]) * n_cl

    # 遍历每个类别计算加权IoU
    for i, c in enumerate(cl):
        # 获取当前类别的预测掩码和真实掩码
        curr_eval_mask = eval_mask[i, :, :]
        curr_gt_mask = gt_mask[i, :, :]
 
        # 如果预测或真实掩码中没有像素,跳过该类别
        if (np.sum(curr_eval_mask) == 0) or (np.sum(curr_gt_mask) == 0):
            continue

        # 计算交集(TP)
        n_ii = np.sum(np.logical_and(curr_eval_mask, curr_gt_mask))
        # 计算真实标签中的像素数(TP+FN)
        t_i  = np.sum(curr_gt_mask)
        # 计算预测结果中的像素数(TP+FP)
        n_ij = np.sum(curr_eval_mask)

        # 计算加权IoU: (t_i * 交集)/(并集)
        frequency_weighted_IU_[i] = (t_i * n_ii) / (t_i + n_ij - n_ii)
 
    # 计算图像总像素数
    sum_k_t_k = get_pixel_area(eval_segm)
    
    # 计算加权平均IoU
    frequency_weighted_IU_ = np.sum(frequency_weighted_IU_) / sum_k_t_k
    return frequency_weighted_IU_

'''
Auxiliary functions used during evaluation.
'''
def get_pixel_area(segm):
    """获取分割图像的总像素数
    
    Args:
        segm: 分割图像数组
    Returns:
        总像素数(高度*宽度)
    """
    return segm.shape[0] * segm.shape[1]

def extract_both_masks(eval_segm, gt_segm, cl, n_cl):
    """同时提取预测结果和真实标签的二值掩码
    
    Args:
        eval_segm: 预测的分割结果
        gt_segm: 真实标签
        cl: 类别列表
        n_cl: 类别数量
    Returns:
        eval_mask: 预测结果的二值掩码
        gt_mask: 真实标签的二值掩码
    """
    eval_mask = extract_masks(eval_segm, cl, n_cl)
    gt_mask   = extract_masks(gt_segm, cl, n_cl)
    return eval_mask, gt_mask

def extract_classes(segm):
    """
    提取分割图像中的类别信息
    Args:
        segm: 分割图像数组
    Returns:
        cl: 唯一的类别列表
        n_cl: 类别数量
    """
    cl = np.unique(segm)
    n_cl = len(cl)
    return cl, n_cl

def union_classes(eval_segm, gt_segm):
    """获取预测结果和真实标签中所有类别的并集
    
    Args:
        eval_segm: 预测的分割结果
        gt_segm: 真实标签
    Returns:
        cl: 类别并集列表
        n_cl: 并集类别数量
    """
    eval_cl, _ = extract_classes(eval_segm)
    gt_cl, _   = extract_classes(gt_segm)
    cl = np.union1d(eval_cl, gt_cl)
    n_cl = len(cl)
    return cl, n_cl

def extract_masks(segm, cl, n_cl):
    """为每个类别生成二值掩码
    
    Args:
        segm: 分割图像数组
        cl: 类别列表
        n_cl: 类别数量
    Returns:
        masks: 形状为(n_cl, h, w)的二值掩码数组
    """
    h, w  = segm_size(segm)
    masks = np.zeros((n_cl, h, w))
    for i, c in enumerate(cl):
        masks[i, :, :] = segm == c
    return masks

def segm_size(segm):
    """获取分割图像的尺寸
    
    Args:
        segm: 分割图像数组
    Returns:
        height: 图像高度
        width: 图像宽度
    """
    try:
        height = segm.shape[0]
        width  = segm.shape[1]
    except IndexError:
        raise
    return height, width

def check_size(eval_segm, gt_segm):
    """检查预测结果和真实标签的尺寸是否一致
    
    Args:
        eval_segm: 预测的分割结果
        gt_segm: 真实标签
    Raises:
        EvalSegErr: 当尺寸不一致时抛出异常
    """
    h_e, w_e = segm_size(eval_segm)
    h_g, w_g = segm_size(gt_segm)
    if (h_e != h_g) or (w_e != w_g):
        raise EvalSegErr("DiffDim: Different dimensions of matrices!")

'''
Exceptions
'''
class EvalSegErr(Exception):
    def __init__(self, value):
        self.value = value

    def __str__(self):
        return repr(self.value)