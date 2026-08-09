import numpy as np
np.seterr(divide='ignore', invalid='ignore')
import math
import random
from scipy import stats

# Bi-SRNet
def fast_hist(a, b, n):
    """快速计算混淆矩阵
    
    Args:
        a: 预测结果（展平）
        b: 真实标签（展平）
        n: 类别数量
        
    Returns:
        n x n 的混淆矩阵
    """
    k = (a >= 0) & (a < n)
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
        assert unique_set.issubset(set(range(num_class))), f"unrecognized label number, expected 0-{num_class-1}, got {unique_set}"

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
    change_pred_sum = pixel_sum - hist.sum(1)[0]  # 预测为变化的像素数
    change_label_sum = pixel_sum - hist.sum(0)[0]  # 真实变化的像素数
    SC_TP = np.diag(hist[1:, 1:]).sum()  # 正确预测的变化像素数

    SC_Precision = SC_TP / (change_pred_sum + 1e-10)  # 精确率，添加小值避免除零  # 精确率
    SC_Recall = SC_TP / (change_label_sum + 1e-10)  # 召回率

    # 计算F1分数
    Fscd = stats.hmean([SC_Precision, SC_Recall])

    return Fscd, IoU_mean, Sek


class BCDEvaluator(object):
    '''only see change class'''
    def __init__(self, num_class=2):
        self.num_class = num_class
        self.confusion_matrix = np.zeros((self.num_class,)*2) # row is True col is pred
        self.pre_cal = False
        
    def Overall_Accuracy(self):
        self._pre_cal() if not self.pre_cal else 0
        OA = np.round(np.sum(self.TP) / np.sum(self.confusion_matrix), 5)
        return OA

    def Precision(self): # precision
        self._pre_cal() if not self.pre_cal else 0
        pre = self.TP + self.FP
        pre = np.where(pre==0, 0, self.TP / pre)
        pre = np.round(pre, 5)
        return pre[-1]

    def Recall(self): # recall
        self._pre_cal() if not self.pre_cal else 0
        rec = self.TP + self.FN
        rec = np.where(rec==0, 0, self.TP / rec)
        rec = np.round(rec, 5)
        return rec[-1]
    
    def Intersection_over_Union(self):
        self._pre_cal() if not self.pre_cal else 0
        IoU = self.TP[1] + self.FN[1] + self.FP[1]
        IoU = np.where(IoU==0, 0, self.TP[1] / IoU)
        IoU = np.round(np.nanmean(IoU), 5)
        return IoU
    
    def F1_score(self):
        self._pre_cal() if not self.pre_cal else 0
        F1 = 2 * self.TP / (2* self.TP + self.FP + self.FN)
        F1 = np.round(F1, 5)
        return F1[-1]
    
    def _generate_matrix(self, gt_image, pre_image):
        mask = (gt_image >= 0) & (gt_image < self.num_class)
        label = self.num_class * gt_image[mask].astype('int') + pre_image[mask]
        count = np.bincount(label, minlength=self.num_class**2)
        confusion_matrix = count.reshape(self.num_class, self.num_class)
        return confusion_matrix

    def add_batch(self, gt_image, pre_image):
        assert gt_image.shape == pre_image.shape
        self.confusion_matrix += self._generate_matrix(gt_image, pre_image)

    def _pre_cal(self):
        self.TP = np.diag(self.confusion_matrix)
        self.FP = np.sum(self.confusion_matrix, 0) - self.TP
        self.FN = np.sum(self.confusion_matrix, 1) - self.TP
        self.pre_cal = True
        
    def reset(self):
        self.confusion_matrix = np.zeros((self.num_class,) * 2)
        self.pre_cal = False
        
        
class SEGEvaluator(object):
    def __init__(self, num_class):
        self.num_class = num_class
        self.confusion_matrix = np.zeros((self.num_class,)*2) # row is True col is pred
        self.pre_cal = False
        
    def Overall_Accuracy(self):
        self._pre_cal() if not self.pre_cal else 0
        OA = np.round(np.sum(self.TP) / np.sum(self.confusion_matrix), 5)
        return OA

    def Precision(self): # precision
        self._pre_cal() if not self.pre_cal else 0
        pre = self.TP + self.FP
        pre = np.where(pre==0, 0, self.TP / pre)
        pre = np.round(pre, 5)
        return pre

    def Recall(self): # recall
        self._pre_cal() if not self.pre_cal else 0
        rec = self.TP + self.FN
        rec = np.where(rec==0, 0, self.TP / rec)
        rec = np.round(rec, 5)
        return rec

    def Mean_Intersection_over_Union(self):
        self._pre_cal() if not self.pre_cal else 0
        MIoU = self.TP + self.FN + self.FP
        MIoU = np.where(MIoU==0, 0, self.TP / MIoU)
        MIoU = np.round(np.nanmean(MIoU), 5)
        return MIoU
    
    def Intersection_over_Union(self):
        self._pre_cal() if not self.pre_cal else 0
        IoU = self.TP + self.FN + self.FP
        IoU = np.where(IoU==0, 0, self.TP / IoU)
        return IoU
    
    def F1_score(self):
        self._pre_cal() if not self.pre_cal else 0
        F1 = 2 * self.TP / (2* self.TP + self.FP + self.FN)
        F1 = np.round(F1, 5)
        return F1
    
    def _generate_matrix(self, gt_image, pre_image):
        mask = (gt_image >= 0) & (gt_image < self.num_class)
        label = self.num_class * gt_image[mask].astype('int') + pre_image[mask]
        count = np.bincount(label, minlength=self.num_class**2)
        confusion_matrix = count.reshape(self.num_class, self.num_class)
        return confusion_matrix

    def add_batch(self, gt_image, pre_image):
        assert gt_image.shape == pre_image.shape
        self.confusion_matrix += self._generate_matrix(gt_image, pre_image)

    def _pre_cal(self):
        self.TP = np.diag(self.confusion_matrix)
        self.FP = np.sum(self.confusion_matrix, 0) - self.TP
        self.FN = np.sum(self.confusion_matrix, 1) - self.TP
        self.pre_cal = True
        
    def reset(self):
        self.confusion_matrix = np.zeros((self.num_class,) * 2)
        self.pre_cal = False


class SCD_NoChange_Evaluator(object):
    def __init__(self, num_class):
        self.num_class = num_class
        self.confusion_matrix = np.zeros((self.num_class,)*2) # row is True col is pred
        self.pre_cal = False
        self.class_list = []
        
    def Overall_Accuracy(self):
        self._pre_cal() if not self.pre_cal else 0
        OA = np.round(np.sum(self.TP) / np.sum(self.confusion_matrix), 5)
        return OA

    def Precision(self): # precision
        self._pre_cal() if not self.pre_cal else 0
        pre = self.TP + self.FP
        pre = np.where(pre==0, 0, self.TP / pre)
        pre = np.round(pre, 5)
        return pre

    def Recall(self): # recall
        self._pre_cal() if not self.pre_cal else 0
        rec = self.TP + self.FN
        rec = np.where(rec==0, 0, self.TP / rec)
        rec = np.round(rec, 5)
        return rec

    def MIoU_pre(self):
        self._pre_cal() if not self.pre_cal else 0
        MIoU = self.TP + self.FN + self.FP
        MIoU = np.where(MIoU==0, 0, self.TP / MIoU)
        self.MIoU_list = MIoU
    
    def Mean_Intersection_over_Union(self):
        n = len(np.unique(self.class_list)) - 1 # 减1去掉未标注类别
        MIoU = np.round(np.nansum(self.MIoU_list) / n, 5)
        return MIoU
    
    def Intersection_over_Union(self):
        self._pre_cal() if not self.pre_cal else 0
        IoU = self.TP + self.FN + self.FP
        IoU = np.where(IoU==0, 0, self.TP / IoU)
        return IoU
    
    def F1_score(self):
        self._pre_cal() if not self.pre_cal else 0
        F1 = 2 * self.TP / (2* self.TP + self.FP + self.FN)
        F1 = np.round(F1, 5)
        return F1
    
    def _generate_matrix(self, gt_image, pre_image):
        mask = (gt_image >= 0) & (gt_image < self.num_class)
        label = self.num_class * gt_image[mask].astype('int') + pre_image[mask]
        count = np.bincount(label, minlength=self.num_class**2)
        confusion_matrix = count.reshape(self.num_class, self.num_class)
        return confusion_matrix

    def add_batch(self, gt_image, pre_image):
        assert gt_image.shape == pre_image.shape
        self.confusion_matrix += self._generate_matrix(gt_image, pre_image)
        self.class_list.extend(np.unique(gt_image))

    def _pre_cal(self):
        self.TP = np.diag(self.confusion_matrix)
        self.FP = np.sum(self.confusion_matrix, 0) - self.TP
        self.FN = np.sum(self.confusion_matrix, 1) - self.TP
        self.pre_cal = True
        
    def reset(self):
        self.confusion_matrix = np.zeros((self.num_class,) * 2)
        self.pre_cal = False      
        

class SCD_Change_Evaluator(object):
    def __init__(self, num_class):
        self.num_class = num_class
        self.confusion_matrix = np.zeros((self.num_class,)*2) # row is True col is pred
        self.pre_cal = False
        self.class_list = []
        
    def Overall_Accuracy(self):
        self._pre_cal() if not self.pre_cal else 0
        OA = np.round(np.sum(self.TP) / np.sum(self.confusion_matrix), 5)
        return OA

    def Precision(self): # precision
        self._pre_cal() if not self.pre_cal else 0
        pre = self.TP + self.FP
        pre = np.where(pre==0, 0, self.TP / pre)
        pre = np.round(pre, 5)
        return pre

    def Recall(self): # recall
        self._pre_cal() if not self.pre_cal else 0
        rec = self.TP + self.FN
        rec = np.where(rec==0, 0, self.TP / rec)
        rec = np.round(rec, 5)
        return rec
    
    def Mean_Intersection_over_Union(self):
        self._pre_cal() if not self.pre_cal else 0
        MIoU = self.TP + self.FN + self.FP
        MIoU = np.where(MIoU==0, 0, self.TP / MIoU)
        n = len(np.unique(self.class_list)) - 1 # 减1去掉未标注类别
        MIoU = np.round(np.nansum(MIoU) / n, 5)
        return MIoU
    
    def Intersection_over_Union(self):
        self._pre_cal() if not self.pre_cal else 0
        IoU = self.TP + self.FN + self.FP
        IoU = np.where(IoU==0, 0, self.TP / IoU)
        return IoU
    
    def F1_score(self):
        self._pre_cal() if not self.pre_cal else 0
        F1 = 2 * self.TP / (2* self.TP + self.FP + self.FN)
        F1 = np.round(F1, 5)
        return F1
    
    def _generate_matrix(self, gt_image, pre_image):
        mask = (gt_image >= 0) & (gt_image < self.num_class)
        label = self.num_class * gt_image[mask].astype('int') + pre_image[mask]
        count = np.bincount(label, minlength=self.num_class**2)
        confusion_matrix = count.reshape(self.num_class, self.num_class)
        return confusion_matrix

    def add_batch(self, gt_image, pre_image):
        assert gt_image.shape == pre_image.shape
        self.confusion_matrix += self._generate_matrix(gt_image, pre_image)
        self.class_list.extend(np.unique(gt_image))

    def _pre_cal(self):
        self.TP = np.diag(self.confusion_matrix)
        self.FP = np.sum(self.confusion_matrix, 0) - self.TP
        self.FN = np.sum(self.confusion_matrix, 1) - self.TP
        self.pre_cal = True
        
    def reset(self):
        self.confusion_matrix = np.zeros((self.num_class,) * 2)
        self.pre_cal = False    
          
if __name__ == '__main__':
    pass
    
