"""
t-SNE 可视化工具：对比学习效果可视化

用于可视化 ClearSCD 模型中对比学习对特征的优化效果
对比两种特征：
1. 原始特征（encoder 输出，未经过对比学习）
2. 投影特征（经过投影头和对比学习优化）
"""

import os
from datetime import datetime

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端，避免显示问题
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from tqdm import tqdm
import seaborn as sns

# 设置中文字体（避免中文显示为方框）
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号


class TSNEVisualizer:
    """t-SNE 可视化器，用于对比学习效果分析"""
    
    def __init__(self, num_classes=7, max_samples_per_class=500, save_dir='./tsne_results'):
        """
        Args:
            num_classes: 类别数量（不包括背景）
            max_samples_per_class: 每个类别最多采样的像素数
            save_dir: 可视化结果保存目录
        """
        self.num_classes = num_classes
        self.max_samples_per_class = max_samples_per_class
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        # 存储特征和标签
        self.raw_features = {i: [] for i in range(num_classes)}  # 原始特征
        self.proj_features = {i: [] for i in range(num_classes)}  # 投影特征
        
        # ========================================
        # 类别配置（根据您的数据集修改）
        # ========================================
        self.class_names = {
            0: 'Background',
            1: 'Water',
            2: 'Ground',
            3: 'Low Vegetation',
            4: 'Tree',
            5: 'Building',
            6: 'Sports Field'
        }
        
        # ========================================
        # 自定义颜色映射（RGB 0-255）
        # ========================================
        # 每个类别对应一个 [R, G, B] 颜色，值范围 0-255
        # 顺序必须与 class_names 一致！
        #
        # 常用颜色参考：
        #   白色: [255, 255, 255]    黑色: [0, 0, 0]        灰色: [128, 128, 128]
        #   红色: [255, 0, 0]        绿色: [0, 255, 0]        蓝色: [0, 0, 255]
        #   黄色: [255, 255, 0]      品红: [255, 0, 255]      青色: [0, 255, 255]
        #   橙色: [255, 165, 0]      紫色: [128, 0, 128]      棕色: [165, 42, 42]
        #   深绿: [0, 128, 0]        深红: [128, 0, 0]        深蓝: [0, 0, 128]
        # ========================================
        colormap_rgb = [
            [220, 220, 220],  # 0: Background - 浅灰色（不刺眼）
            [0, 0, 255],      # 1: Water - 蓝色
            [128, 128, 128],  # 2: Ground - 灰色
            [0, 128, 0],      # 3: Low Vegetation - 深绿色
            [0, 255, 0],      # 4: Tree - 亮绿色
            [178, 34, 34],    # 5: Building - 耐火砖红
            [255, 140, 0]     # 6: Sports Field - 深橙色
        ]
        
        # 转换为 matplotlib 格式（0-1 范围）
        self.class_colors = [[r/255.0, g/255.0, b/255.0] for r, g, b in colormap_rgb]
        
    def add_batch(self, raw_feat, proj_feat, labels):
        """
        添加一个批次的特征
        
        Args:
            raw_feat: 原始特征 [B, C, H, W] - decoder 输出
            proj_feat: 投影特征 [B, C, H, W] - 经过投影头后的特征
            labels: 标签 [B, H, W]
        """
        B, C, H, W = raw_feat.shape
        
        # 转换为 [B*H*W, C]
        raw_feat = raw_feat.permute(0, 2, 3, 1).reshape(-1, C).cpu().numpy()
        proj_feat = proj_feat.permute(0, 2, 3, 1).reshape(-1, C).cpu().numpy()
        labels = labels.reshape(-1).cpu().numpy()
        
        # 按类别存储特征
        for class_id in range(self.num_classes):
            mask = labels == class_id
            if mask.sum() == 0:
                continue
                
            # 随机采样（避免内存爆炸）
            indices = np.where(mask)[0]
            if len(indices) > self.max_samples_per_class:
                indices = np.random.choice(indices, self.max_samples_per_class, replace=False)
            
            self.raw_features[class_id].append(raw_feat[indices])
            self.proj_features[class_id].append(proj_feat[indices])
    
    def visualize(self, epoch, perplexity=30, max_iter=1000):
        """
        执行 t-SNE 降维并可视化
        
        Args:
            epoch: 当前训练轮次
            perplexity: t-SNE 困惑度参数
            max_iter: t-SNE 最大迭代次数
        """
        print(f"\n{'='*60}")
        print(f"开始 t-SNE 可视化 (Epoch {epoch})")
        print(f"{'='*60}")
        
        # 合并所有类别的特征
        raw_all, proj_all, labels_all = [], [], []
        
        for class_id in range(self.num_classes):
            if len(self.raw_features[class_id]) == 0:
                print(f"⚠️  类别 {class_id} ({self.class_names[class_id]}) 没有样本，跳过")
                continue
            
            raw_class = np.concatenate(self.raw_features[class_id], axis=0)
            proj_class = np.concatenate(self.proj_features[class_id], axis=0)
            
            # 进一步采样（确保每个类别样本数相同，公平对比）
            n_samples = min(len(raw_class), self.max_samples_per_class)
            indices = np.random.choice(len(raw_class), n_samples, replace=False)
            
            raw_all.append(raw_class[indices])
            proj_all.append(proj_class[indices])
            labels_all.append(np.full(n_samples, class_id))
            
            print(f"✓ 类别 {class_id} ({self.class_names[class_id]}): {n_samples} 样本")
        
        raw_all = np.concatenate(raw_all, axis=0)
        proj_all = np.concatenate(proj_all, axis=0)
        labels_all = np.concatenate(labels_all, axis=0)
        
        print(f"\n总样本数: {len(raw_all)}")
        print(f"特征维度: {raw_all.shape[1]}")
        
        # t-SNE 降维
        print(f"\n执行 t-SNE 降维...")
        print(f"  - perplexity: {perplexity}")
        print(f"  - max_iter: {max_iter}")
        
        tsne = TSNE(n_components=2, perplexity=perplexity, max_iter=max_iter, 
                    random_state=42, verbose=1)
        
        print("\n[1/2] 降维原始特征（未对比学习）...")
        raw_2d = tsne.fit_transform(raw_all)
        
        print("\n[2/2] 降维投影特征（对比学习后）...")
        tsne = TSNE(n_components=2, perplexity=perplexity, max_iter=max_iter, 
                    random_state=42, verbose=1)
        proj_2d = tsne.fit_transform(proj_all)
        
        # 可视化
        self._plot_comparison(raw_2d, proj_2d, labels_all, epoch)
        
        # 计算类内/类间距离
        self._compute_metrics(raw_all, proj_all, labels_all, epoch)
        
        print(f"\n✅ 可视化完成，结果保存至: {self.save_dir}")
        print(f"{'='*60}\n")
    
    def _plot_comparison(self, raw_2d, proj_2d, labels, epoch):
        """绘制对比图"""
        fig, axes = plt.subplots(1, 2, figsize=(18, 7))
        
        # 使用自定义颜色（如果有），否则使用默认颜色
        colors = self.class_colors if hasattr(self, 'class_colors') else sns.color_palette("husl", self.num_classes)
        
        # 左图：原始特征
        ax = axes[0]
        for class_id in range(self.num_classes):
            mask = labels == class_id
            if mask.sum() == 0:
                continue
            ax.scatter(raw_2d[mask, 0], raw_2d[mask, 1], 
                      c=[colors[class_id]], label=self.class_names[class_id],
                      alpha=0.6, s=20, edgecolors='none')
        
        ax.set_title(f'Not using contrastive learning', fontsize=14, fontweight='bold')
        ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
        ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
        ax.legend(loc='best', fontsize=10, framealpha=0.9)
        ax.grid(True, alpha=0.3)
        
        # 右图：投影特征
        ax = axes[1]
        for class_id in range(self.num_classes):
            mask = labels == class_id
            if mask.sum() == 0:
                continue
            ax.scatter(proj_2d[mask, 0], proj_2d[mask, 1], 
                      c=[colors[class_id]], label=self.class_names[class_id],
                      alpha=0.6, s=20, edgecolors='none')
        
        ax.set_title(f'Using contrastive learning', fontsize=14, fontweight='bold')
        ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
        ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
        ax.legend(loc='best', fontsize=10, framealpha=0.9)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        # 创建时间戳
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(self.save_dir, f'tsne_epoch{epoch}_{timestamp}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n 可视化图保存至: {save_path}")
    
    def _compute_metrics(self, raw_feat, proj_feat, labels, epoch):
        """计算类内距离和类间距离"""
        print(f"\n{'='*60}")
        print(f"特征质量分析 (Epoch {epoch})")
        print(f"{'='*60}")
        
        def compute_intra_inter_distance(features, labels):
            """计算类内距离和类间距离"""
            class_centers = []
            intra_distances = []
            
            # 计算每个类别的中心和类内距离
            for class_id in range(self.num_classes):
                mask = labels == class_id
                if mask.sum() == 0:
                    continue
                
                class_feat = features[mask]
                center = class_feat.mean(axis=0)
                class_centers.append(center)
                
                # 类内距离（样本到类中心的平均距离）
                distances = np.linalg.norm(class_feat - center, axis=1)
                intra_distances.append(distances.mean())
            
            class_centers = np.array(class_centers)
            
            # 类间距离（类中心之间的平均距离）
            n_centers = len(class_centers)
            inter_distances = []
            for i in range(n_centers):
                for j in range(i+1, n_centers):
                    dist = np.linalg.norm(class_centers[i] - class_centers[j])
                    inter_distances.append(dist)
            
            avg_intra = np.mean(intra_distances)
            avg_inter = np.mean(inter_distances)
            
            return avg_intra, avg_inter
        
        # 计算原始特征的指标
        raw_intra, raw_inter = compute_intra_inter_distance(raw_feat, labels)
        
        # 计算投影特征的指标
        proj_intra, proj_inter = compute_intra_inter_distance(proj_feat, labels)
        
        # 计算分离度（类间距离 / 类内距离，越大越好）
        raw_separation = raw_inter / (raw_intra + 1e-10)
        proj_separation = proj_inter / (proj_intra + 1e-10)
        
        print(f"\n{'特征类型':<20} {'类内距离':<15} {'类间距离':<15} {'分离度':<15}")
        print(f"{'-'*65}")
        print(f"{'原始特征（未对比学习）':<20} {raw_intra:<15.4f} {raw_inter:<15.4f} {raw_separation:<15.4f}")
        print(f"{'投影特征（对比学习后）':<20} {proj_intra:<15.4f} {proj_inter:<15.4f} {proj_separation:<15.4f}")
        print(f"{'-'*65}")
        
        # 改进程度
        intra_improvement = (raw_intra - proj_intra) / raw_intra * 100
        inter_improvement = (proj_inter - raw_inter) / raw_inter * 100
        separation_improvement = (proj_separation - raw_separation) / raw_separation * 100
        
        print(f"\n{'指标改进':<20} {'变化百分比':<15}")
        print(f"{'-'*35}")
        print(f"{'类内距离减少':<20} {intra_improvement:>+14.2f}%")
        print(f"{'类间距离增加':<20} {inter_improvement:>+14.2f}%")
        print(f"{'分离度提升':<20} {separation_improvement:>+14.2f}%")
        print(f"{'-'*35}")
        
        # 保存指标
        metrics = {
            'epoch': epoch,
            'raw_intra': raw_intra,
            'raw_inter': raw_inter,
            'raw_separation': raw_separation,
            'proj_intra': proj_intra,
            'proj_inter': proj_inter,
            'proj_separation': proj_separation,
        }
        
        np.save(os.path.join(self.save_dir, f'metrics_epoch{epoch}.npy'), metrics)
        
        # 期望效果说明
        print(f"\n期望效果:类内距离减少，同类特征更聚集；类间距离增加，不同类更分离")

    
    def reset(self):
        """重置存储的特征"""
        self.raw_features = {i: [] for i in range(self.num_classes)}
        self.proj_features = {i: [] for i in range(self.num_classes)}


def extract_features_for_tsne(model, val_loader, visualizer, args, max_batches=20):
    """
    从验证集中提取特征用于 t-SNE 可视化
    
    Args:
        model: ClearSCD 模型
        val_loader: 验证数据加载器
        visualizer: TSNEVisualizer 实例
        args: 参数配置
        max_batches: 最多处理的批次数（避免过多数据）
    """
    model.eval()
    visualizer.reset()
    
    print(f"\n{'='*60}")
    print(f"提取特征用于 t-SNE 可视化")
    print(f"{'='*60}")
    
    with torch.no_grad():
        for batch_idx, sample in enumerate(tqdm(val_loader, desc='提取特征', total=min(max_batches, len(val_loader)))):
            if batch_idx >= max_batches:
                break
            
            img_A, img_B, label_BCD, label_SGA, label_SGB = split_sample(sample)
            
            # 前向传播（需要修改 ClearSCD.forward 以返回中间特征）
            features_A = model.encoder(img_A)
            features_B = model.encoder(img_B)
            
            # 原始特征（decoder 输出）
            seg_A_raw = model.decoder(features=features_A)
            seg_B_raw = model.decoder(features=features_B)
            
            # 投影特征（经过投影头）
            seg_A_proj = model.proj_head(seg_A_raw)
            seg_B_proj = model.proj_head(seg_B_raw)
            
            # 下采样标签到与特征图相同的大小
            # seg_B_raw: [B, C, H, W], label_SGB: [B, 512, 512]
            _, _, feat_h, feat_w = seg_B_raw.shape
            label_SGB_downsampled = F.interpolate(
                label_SGB.unsqueeze(1).float(),  # [B, 1, 512, 512]
                size=(feat_h, feat_w),           # 下采样到特征图大小
                mode='nearest'                   # 使用最近邻插值（保持类别标签）
            ).squeeze(1).long()                  # [B, H, W]
            
            # 添加到可视化器（使用 B 时刻的特征和标签）
            visualizer.add_batch(seg_B_raw, seg_B_proj, label_SGB_downsampled)
    
    print(f"\n✓ 特征提取完成，共处理 {min(max_batches, len(val_loader))} 个批次")


def split_sample(sample):
    """辅助函数：拆分样本"""
    img_A = sample['img_A'].cuda(non_blocking=True)
    img_B = sample['img_B'].cuda(non_blocking=True)
    label_BCD = sample['label_BCD'].cuda(non_blocking=True)
    label_SGA = sample['label_SGA'].cuda(non_blocking=True)
    label_SGB = sample['label_SGB'].cuda(non_blocking=True)
    return img_A, img_B, label_BCD, label_SGA.long(), label_SGB.long()
