import math
import random
import numpy as np
from scipy import stats
from utils import eval_segm as seg_acc

def read_idtxt(path):
    """从文本文件中读取ID列表
    
    Args:
        path: ID文本文件路径
        
    Returns:
        id_list: 包含所有ID的列表
    """
    id_list = []
    #print('start reading')
    
    # 使用with语句自动关闭文件
    with open(path, 'r') as f:
        curr_str = ''
        while True:
            ch = f.read(1)
            # 如果是数字就累加到当前字符串
            if is_number(ch):
                curr_str += ch
            else:
                # 非数字时将当前字符串加入列表
                if curr_str:  # 只添加非空字符串
                    id_list.append(curr_str)
                #print(curr_str)
                curr_str = ''
                
            if not ch:  # 文件结束
                #print('end reading')
                break
                
    return id_list
def is_number(s):
    """判断字符串是否为数字"""
    try:
        float(s)
        return True
    except ValueError:
        return False

def get_square(img, pos):
    """从图像数组中提取左侧或右侧的正方形区域
    
    Args:
        img: 输入图像数组,形状为(H, W, C)
        pos: 位置参数,0表示提取左侧,1表示提取右侧
        
    Returns:
        提取的正方形区域,宽度等于图像高度
    """
    h = img.shape[0]  # 获取图像高度
    if pos == 0:
        # 提取从左边界开始、宽度等于高度的区域
        return img[:, :h]
    else:
        # 提取从右边界向左、宽度等于高度的区域
        return img[:, -h:]
def split_img_into_squares(img):
    """将图像分割为左右两个正方形区域
    
    Args:
        img: 输入图像数组,形状为(H, W, C)
        
    Returns:
        tuple: 包含左右两个正方形区域的元组
    """
    return get_square(img, 0), get_square(img, 1)

def hwc_to_chw(img):
    """将图像数组从HWC格式转换为CHW格式
    
    Args:
        img: 输入图像数组,形状为(H, W, C)
        
    Returns:
        转换后的图像数组,形状为(C, H, W)
    """
    return np.transpose(img, axes=[2, 0, 1])

def resize_and_crop(pilimg, scale=0.5, final_height=None):
    """调整图像大小并裁剪
    
    Args:
        pilimg: PIL图像对象
        scale: 缩放比例,默认0.5
        final_height: 最终期望的图像高度,默认为None
        
    Returns:
        numpy数组格式的处理后图像
    """
    # 获取原始图像尺寸
    w, h = pilimg.size
    
    # 计算缩放后的新尺寸
    newW = int(w * scale)
    newH = int(h * scale)

    # 计算需要裁剪的高度差
    diff = 0 if not final_height else newH - final_height

    # 先调整大小
    img = pilimg.resize((newW, newH))
    
    # 从上下均匀裁剪以达到目标高度
    img = img.crop((0, diff // 2, newW, newH - diff // 2))
    
    # 转换为numpy数组并指定数据类型
    return np.array(img, dtype=np.float32)

def batch(iterable, batch_size):
    """按批次生成列表
    
    Args:
        iterable: 可迭代对象
        batch_size: 批次大小
        
    Yields:
        list: 包含batch_size个元素的列表(最后一个批次可能少于batch_size)
    """
    # 用于存储当前批次的列表
    current_batch = []
    
    # 遍历可迭代对象
    for i, item in enumerate(iterable):
        # 将当前元素添加到批次中
        current_batch.append(item)
        
        # 当累积了batch_size个元素时,生成一个批次
        if (i + 1) % batch_size == 0:
            yield current_batch
            current_batch = []
    
    # 处理最后剩余的不完整批次
    if current_batch:
        yield current_batch

def seprate_batch(dataset, batch_size):
    """按批次将数据集分割成多个子列表
    
    Args:
        dataset: 输入数据集
        batch_size: 每个批次的大小
        
    Returns:
        list: 包含多个批次的列表,每个批次是dataset的一个子集
    """
    # 计算总批次数,向上取整
    total_size = len(dataset)
    num_batches = (total_size + batch_size - 1) // batch_size
    
    batches = []
    for i in range(num_batches):
        # 计算当前批次的起始和结束索引
        start_idx = i * batch_size
        end_idx = min(start_idx + batch_size, total_size)
        
        # 将当前批次的数据添加到结果列表中
        batch = dataset[start_idx:end_idx]
        batches.append(batch)
        
    return batches

def split_train_val(dataset, val_percent=0.05):
    """将数据集划分为训练集和验证集
    
    Args:
        dataset: 输入的数据集
        val_percent: 验证集占总数据集的比例,默认为0.05
        
    Returns:
        dict: 包含训练集和验证集的字典,格式为{'train': train_data, 'val': val_data}
    """
    # 确保dataset是列表类型
    dataset = list(dataset)
    
    # 计算验证集样本数
    total_len = len(dataset)
    val_size = int(total_len * val_percent)
    
    # 随机打乱数据集
    random.shuffle(dataset)
    
    # 划分训练集和验证集
    train_data = dataset[:-val_size]  # 取前面的样本作为训练集
    val_data = dataset[-val_size:]    # 取后面的样本作为验证集
    
    return {
        'train': train_data,
        'val': val_data
    }


def normalize(x):
    """将图像数据归一化到[0,1]范围
    
    Args:
        x: 输入图像数据,取值范围[0,255]
        
    Returns:
        归一化后的图像数据,取值范围[0,1]
    """
    return x / 255

def merge_masks(img1, img2, full_w):
    """合并两个掩码图像
    
    Args:
        img1: 第一个掩码图像
        img2: 第二个掩码图像 
        full_w: 合并后的总宽度
        
    Returns:
        合并后的掩码图像,尺寸为(h, full_w)
    """
    h = img1.shape[0]  # 获取图像高度
    
    # 创建新的全零数组用于存储合并结果
    new = np.zeros((h, full_w), np.float32)
    
    # 将img1的左半部分复制到结果中
    new[:, :full_w // 2 + 1] = img1[:, :full_w // 2 + 1]
    
    # 将img2的右半部分复制到结果中
    new[:, full_w // 2 + 1:] = img2[:, -(full_w // 2 - 1):]

    return new

# credits to https://stackoverflow.com/users/6076729/manuel-lagunas
def rle_encode(mask_image):
    """将二值掩码图像编码为游程编码(RLE)格式
    
    Args:
        mask_image: 二值掩码图像数组
        
    Returns:
        runs: 游程编码序列,包含每个游程的起始位置和长度
    """
    # 将掩码图像展平为一维数组
    pixels = mask_image.flatten()
    
    # 将首尾像素设为0,避免边界问题
    pixels[0] = 0
    pixels[-1] = 0
    
    # 找出相邻像素值不同的位置,这些位置表示游程的起点
    # 由于比较pixels[1:]和pixels[:-1],所以需要加2来修正索引
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 2
    
    # 计算每个游程的长度
    # runs[1::2]表示偶数位置的值(游程长度)
    # runs[:-1:2]表示奇数位置的值(游程起点)
    # 两者相减得到实际的游程长度
    runs[1::2] = runs[1::2] - runs[:-1:2]
    
    return runs


class AverageMeter(object):
    """计算并存储平均值和当前值的类"""
    def __init__(self):
        # 初始化所有属性为None
        self.initialized = False  # 是否已初始化的标志
        self.val = None          # 当前值
        self.avg = None          # 平均值
        self.sum = None          # 加权和
        self.count = None        # 计数器

    def initialize(self, val, count=1, weight=1):
        """初始化计数器
        Args:
            val: 初始值
            count: 计数,默认为1
            weight: 权重,默认为1
        """
        self.val = val
        self.avg = val
        self.count = count
        self.sum = val * weight
        self.initialized = True

    def update(self, val, count=1, weight=1):
        """更新计数器
        Args:
            val: 新的值
            count: 计数增量,默认为1
            weight: 权重,默认为1
        """
        if not self.initialized:
            self.initialize(val, count, weight)
        else:
            self.add(val, count, weight)

    def add(self, val, count, weight):
        """添加新值并更新统计量
        Args:
            val: 新的值
            count: 计数增量
            weight: 权重
        """
        self.val = val
        self.count += count
        self.sum += val * weight
        self.avg = self.sum / self.count

    def value(self):
        """返回当前值"""
        return self.val

    def average(self):
        """返回平均值"""
        return self.avg

def ImageValStretch2D(img):
    """将图像值拉伸到0-255范围
    
    Args:
        img: 输入图像数组,取值范围[0,1]
        
    Returns:
        拉伸后的整型图像数组,取值范围[0,255]
    """
    img = img*255
    #maxval = img.max(axis=0).max(axis=0)
    #minval = img.min(axis=0).min(axis=0)
    #img = (img-minval)*255/(maxval-minval)
    return img.astype(int)

def ConfMap(output, pred):
    """计算每个像素位置的置信度图
    
    Args:
        output: 模型输出的概率图,形状为(n,h,w),其中n为类别数
        pred: 预测的类别图,形状为(h,w)
        
    Returns:
        conf: 置信度图,形状与pred相同,表示每个像素位置预测类别的置信度
    """
    n, h, w = output.shape
    conf = np.zeros(pred.shape, float)
    
    # 遍历每个像素位置
    for h_idx in range(h):
        for w_idx in range(w):
            # 获取该位置预测的类别索引
            n_idx = int(pred[h_idx, w_idx])
            
            # 计算该位置所有正值概率之和
            prob_sum = sum(val for val in output[:, h_idx, w_idx] if val > 0)
            
            # 计算置信度:预测类别的概率/所有正值概率之和
            if prob_sum > 0:
                conf[h_idx, w_idx] = output[n_idx, h_idx, w_idx] / prob_sum
            
            # 确保置信度非负
            conf[h_idx, w_idx] = max(0, conf[h_idx, w_idx])
            
    return conf

def accuracy(pred, label, ignore_zero=False):
    """计算预测结果的准确率
    
    Args:
        pred: 预测结果数组
        label: 真实标签数组
        ignore_zero: 是否忽略标签为0的样本,默认False
        
    Returns:
        acc: 准确率
        valid_sum: 有效样本数量
    """
    # 获取有效样本掩码
    valid = (label >= 0)
    
    # 如果ignore_zero为True,则只考虑标签大于0的样本
    if ignore_zero:
        valid = (label > 0)
    
    # 计算预测正确的样本数
    acc_sum = (valid * (pred == label)).sum()
    
    # 计算有效样本总数
    valid_sum = valid.sum()
    
    # 计算准确率,加上小量1e-10避免除零
    acc = float(acc_sum) / (valid_sum + 1e-10)
    
    return acc, valid_sum
    
def fast_hist(a, b, n):
    """计算混淆矩阵
    
    Args:
        a: 预测标签数组
        b: 真实标签数组 
        n: 类别数量
        
    Returns:
        n x n的混淆矩阵
    """
    # 获取有效的预测标签(>=0且<n的位置)
    k = (a >= 0) & (a < n)
    # 使用bincount快速计算混淆矩阵
    return np.bincount(n * a[k].astype(int) + b[k], minlength=n ** 2).reshape(n, n)

def get_hist(image, label, num_class):
    """获取预测结果与真实标签的混淆矩阵
    
    Args:
        image: 预测结果图像
        label: 真实标签图像
        num_class: 类别数量
        
    Returns:
        num_class x num_class的混淆矩阵
    """
    # 初始化混淆矩阵
    hist = np.zeros((num_class, num_class))
    # 将图像展平并计算混淆矩阵
    hist += fast_hist(image.flatten(), label.flatten(), num_class)
    return hist

def cal_kappa(hist):
    """计算Kappa系数
    
    Args:
        hist: 混淆矩阵
        
    Returns:
        kappa: Kappa系数值
    """
    # 处理空混淆矩阵的情况
    if hist.sum() == 0:
        po = 0  # 观察者一致性
        pe = 1  # 随机一致性
        kappa = 0
    else:
        # 计算观察者一致性(对角线元素和/总样本数)
        po = np.diag(hist).sum() / hist.sum()
        # 计算随机一致性
        pe = np.matmul(hist.sum(1), hist.sum(0).T) / hist.sum() ** 2
        # 计算Kappa系数
        if pe == 1:
            kappa = 0
        else:
            kappa = (po - pe) / (1 - pe)
    return kappa

def SCDD_eval_all(preds, labels, num_class):
    """评估场景变化检测结果的整体性能
    Args:
        preds: 预测结果列表
        labels: 真实标签列表
        num_class: 类别数量
    Returns:
        Fscd: F1分数
        IoU_mean: 平均IoU
        Sek: 综合评价指标
    """
    # 初始化混淆矩阵
    hist = np.zeros((num_class, num_class))
    
    # 累积所有样本的混淆矩阵
    for pred, label in zip(preds, labels):
        # 验证预测结果的有效性
        infer_array = np.array(pred)
        unique_set = set(np.unique(infer_array))
        assert unique_set.issubset(set([0, 1, 2, 3, 4, 5, 6])), "unrecognized label number"
        
        # 验证预测和标签的形状匹配
        label_array = np.array(label)
        assert infer_array.shape == label_array.shape, "The size of prediction and target must be the same"
        
        # 累加混淆矩阵
        hist += get_hist(infer_array, label_array, num_class)
    
    # 计算前景类别的混淆矩阵
    hist_fg = hist[1:, 1:]
    
    # 构建二分类混淆矩阵
    c2hist = np.zeros((2, 2))
    c2hist[0][0] = hist[0][0]  # 真负例
    c2hist[0][1] = hist.sum(1)[0] - hist[0][0]  # 假正例
    c2hist[1][0] = hist.sum(0)[0] - hist[0][0]  # 假负例
    c2hist[1][1] = hist_fg.sum()  # 真正例
    
    # 计算不考虑背景类的kappa系数
    hist_n0 = hist.copy()
    hist_n0[0][0] = 0
    kappa_n0 = cal_kappa(hist_n0)
    
    # 计算IoU相关指标
    iu = np.diag(c2hist) / (c2hist.sum(1) + c2hist.sum(0) - np.diag(c2hist))
    IoU_fg = iu[1]  # 前景IoU
    IoU_mean = (iu[0] + iu[1]) / 2  # 平均IoU
    
    # 计算综合评价指标Sek
    Sek = (kappa_n0 * math.exp(IoU_fg)) / math.e
    
    # 计算变化检测的精确率和召回率
    pixel_sum = hist.sum()
    change_pred_sum = pixel_sum - hist.sum(1)[0].sum()  # 预测为变化的像素数
    change_label_sum = pixel_sum - hist.sum(0)[0].sum()  # 真实变化的像素数
    SC_TP = np.diag(hist[1:, 1:]).sum()  # 正确预测的变化像素数
    
    SC_Precision = SC_TP / (change_pred_sum + 1e-10)  # 精确率，添加小值避免除零  # 精确率
    SC_Recall = SC_TP / (change_label_sum + 1e-10) # 召回率
    
    # 计算F1分数
    Fscd = stats.hmean([SC_Precision, SC_Recall])
    
    return Fscd, IoU_mean, Sek

def SCDD_eval(pred, label, num_class):
    """评估单个场景变化检测结果的性能指标
    
    Args:
        pred: 预测结果
        label: 真实标签
        num_class: 类别数量
        
    Returns:
        Fscd: F1分数
        IoU_mean: 平均IoU
        Sek: 综合评价指标
    """
    # 将输入转换为numpy数组并验证
    infer_array = np.array(pred)
    unique_set = set(np.unique(infer_array))
    assert unique_set.issubset(set([0, 1, 2, 3, 4, 5, 6])), "unrecognized label number"
    label_array = np.array(label)
    assert infer_array.shape == label_array.shape, "The size of prediction and target must be the same"

    # 计算混淆矩阵
    hist = get_hist(infer_array, label_array, num_class)
    hist_fg = hist[1:, 1:]  # 前景类别的混淆矩阵

    # 构建二分类混淆矩阵
    c2hist = np.zeros((2, 2))
    c2hist[0][0] = hist[0][0]  # 真负例
    c2hist[0][1] = hist.sum(1)[0] - hist[0][0]  # 假正例
    c2hist[1][0] = hist.sum(0)[0] - hist[0][0]  # 假负例
    c2hist[1][1] = hist_fg.sum()  # 真正例

    # 计算不考虑背景类的kappa系数
    hist_n0 = hist.copy()
    hist_n0[0][0] = 0
    kappa_n0 = cal_kappa(hist_n0)

    # 计算IoU相关指标
    iu = np.diag(c2hist) / (c2hist.sum(1) + c2hist.sum(0) - np.diag(c2hist))
    IoU_fg = iu[1]  # 前景IoU
    IoU_mean = (iu[0] + iu[1]) / 2  # 平均IoU

    # 计算综合评价指标Sek
    Sek = (kappa_n0 * math.exp(IoU_fg)) / math.e

    # 计算变化检测的精确率和召回率
    pixel_sum = hist.sum()
    change_pred_sum = pixel_sum - hist.sum(1)[0].sum()  # 预测为变化的像素数
    change_label_sum = pixel_sum - hist.sum(0)[0].sum()  # 真实变化的像素数
    change_ratio = change_label_sum/pixel_sum  # 变化像素比例
    SC_TP = np.diag(hist[1:, 1:]).sum()  # 正确预测的变化像素数

    # 计算精确率和召回率
    SC_Precision = SC_TP/change_pred_sum
    SC_Recall = SC_TP/change_label_sum
    
    # 计算F1分数
    Fscd = stats.hmean([SC_Precision, SC_Recall])

    return Fscd, IoU_mean, Sek

def FWIoU(pred, label, bn_mode=False, ignore_zero=False):
    """计算频权交并比(Frequency Weighted IoU)
    
    Args:
        pred: 预测结果
        label: 真实标签
        bn_mode: 是否为二值分类模式,默认False
        ignore_zero: 是否忽略0类别,默认False
        
    Returns:
        float: 频权交并比值
    """
    if bn_mode:
        # 二值化处理
        pred = (pred >= 0.5)
        label = (label >= 0.5)
    elif ignore_zero:
        # 将类别索引减1,忽略背景类
        pred = pred - 1
        label = label - 1
    
    # 调用seg_acc模块计算频权IoU
    FWIoU = seg_acc.frequency_weighted_IU(pred, label)
    return FWIoU

def binary_accuracy(pred, label):
    """计算二分类准确率
    
    Args:
        pred: 预测结果
        label: 真实标签
        
    Returns:
        float: 准确率
    """
    # 只考虑标签小于2的位置
    valid = (label < 2)
    # 计算预测正确的样本数
    acc_sum = (valid * (pred == label)).sum()
    # 计算有效样本总数
    valid_sum = valid.sum()
    # 计算准确率
    acc = float(acc_sum) / (valid_sum + 1e-10)
    return acc

def intersectionAndUnion(imPred, imLab, numClass):
    """计算预测结果和真实标签的交集和并集
    
    Args:
        imPred: 预测结果
        imLab: 真实标签
        numClass: 类别数量
        
    Returns:
        tuple: (area_intersection, area_union)交集面积和并集面积
    """
    # 转换为numpy数组并复制
    imPred = np.asarray(imPred).copy()
    imLab = np.asarray(imLab).copy()

    # 类别索引加1,预留0类别
    imPred += 1
    imLab += 1
    
    # 移除未标注区域的预测结果
    imPred = imPred * (imLab > 0)

    # 计算交集区域
    intersection = imPred * (imPred == imLab)
    area_intersection, _ = np.histogram(
        intersection, bins=numClass, range=(1, numClass+1))

    # 计算各自的面积
    area_pred, _ = np.histogram(imPred, bins=numClass, range=(1, numClass+1))
    area_lab, _ = np.histogram(imLab, bins=numClass, range=(1, numClass+1))
    # 计算并集面积
    area_union = area_pred + area_lab - area_intersection

    return (area_intersection, area_union)

def CaclTP(imPred, imLab, numClass):
    """计算真正例(TP)和预测/标签的直方图统计
    
    Args:
        imPred: 预测结果
        imLab: 真实标签
        numClass: 类别数量
        
    Returns:
        tuple: (TP_hist, pred_hist, lab_hist)真正例直方图和预测/标签直方图
    """
    # 转换为numpy数组并复制
    imPred = np.asarray(imPred).copy()
    imLab = np.asarray(imLab).copy()

    # 类别索引加1
    imPred += 1
    imLab += 1
    
    # 移除未标注区域的预测结果
    imPred = imPred * (imLab > 0)

    # 计算真正例(TP)
    TP = imPred * (imPred == imLab)
    TP_hist, _ = np.histogram(TP, bins=numClass, range=(1, numClass+1))

    # 计算预测结果和真实标签的直方图
    pred_hist, _ = np.histogram(imPred, bins=numClass, range=(1, numClass+1))
    lab_hist, _ = np.histogram(imLab, bins=numClass, range=(1, numClass+1))

    return (TP_hist, pred_hist, lab_hist)