class AverageMeter(object):
    """计算并存储当前值和平均值"""
    
    def __init__(self):
        self.val = 0      # 当前值
        self.avg = 0      # 平均值
        self.sum = 0      # 累积和
        self.count = 0    # 累积次数
    
    def update(self, val, n=1):
        self.val = val              # 保存当前值
        self.sum += val * n         # 累加总和
        self.count += n             # 累加次数
        self.avg = self.sum / self.count  # 计算平均值
