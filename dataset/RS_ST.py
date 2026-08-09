import os
import numpy as np
import torch
from skimage import io
from torch.utils import data
from utils import transform
from torchvision.transforms import functional as F

# 对应索引      0             1          2        3  
DATASETS = ["SECOND",  "LANDSAT_SCD", "HRSCD", "JL1"]
DATA_SET = DATASETS[0]

if DATA_SET == "SECOND":
    num_classes = 7
    ST_COLORMAP = [[255, 255, 255], [0, 0, 255], [128, 128, 128], [0, 128, 0], [0, 255, 0], [128, 0, 0], [255, 0, 0]]
    ST_CLASSES = ['unchanged', 'water', 'ground', 'low vegetation', 'tree', 'building', 'sports field']
    print("Using SECOND dataset.")
    root = './code/mydataset/second'

elif DATA_SET == "LANDSAT_SCD":
    print("Using LANDSAT_SCD dataset.")
    num_classes = 5
    ST_COLORMAP = [[255, 255, 255], [0, 255, 0], [210, 180, 140], [128, 128, 128], [0, 0, 255]]
    ST_CLASSES = ['unchanged', 'farmland', 'desert', 'building', 'water']
    root = './code/mydataset/Landsat-SCD'

elif DATA_SET == "HRSCD":
    print("Using HRSCD dataset.")
    num_classes = 6
    ST_COLORMAP = [[0, 0, 0], [128, 128, 128], [255, 255, 0], [0, 128, 0], [0, 255, 255], [0, 0, 255]]
    ST_CLASSES = ['unchanged', 'Artificial_surfaces', 'Agricultural_areas', 'Forests', 'Wetlands', 'Water']
    root = './code/mydataset/hrscd'

elif DATA_SET == "JL1":
    num_classes = 6
    ST_COLORMAP = [[255, 255, 255], [0, 0, 255], [128, 128, 128], [0, 128, 0], [0, 255, 0], [128, 0, 0]]
    ST_CLASSES = ['unchanged', 'cropland', 'road', 'grassland',  'building','other']
    print("Using JL1 dataset.")
    root = "./code/mydataset/JL1"

else:
    print("No such dataset.")
    exit()

MEAN_A = np.array([113.40, 114.08, 116.45])
STD_A = np.array([48.30, 46.27, 48.14])
MEAN_B = np.array([111.07, 114.04, 118.18])
STD_B = np.array([49.41, 47.01, 47.94])

colormap2label = np.zeros(256 ** 3)
for i, cm in enumerate(ST_COLORMAP):
    colormap2label[(cm[0] * 256 + cm[1]) * 256 + cm[2]] = i


def Color2Index(ColorLabel):
    data = ColorLabel.astype(np.int32)
    idx = (data[:, :, 0] * 256 + data[:, :, 1]) * 256 + data[:, :, 2]
    IndexMap = colormap2label[idx]
    IndexMap = IndexMap * (IndexMap < num_classes)
    return IndexMap


def Index2Color(pred):
    colormap = np.asarray(ST_COLORMAP, dtype='uint8')
    x = np.asarray(pred, dtype='int32')
    return colormap[x, :]


def normalize_image(im, time='A'):
    assert time in ['A', 'B']
    if time == 'A':
        im = (im - MEAN_A) / STD_A
    else:
        im = (im - MEAN_B) / STD_B
    return im


def get_file_list(mode):
    """只获取文件路径列表，不加载数据"""
    img_A_dir = os.path.join(root, mode, 'im1')
    img_B_dir = os.path.join(root, mode, 'im2')
    label_A_dir = os.path.join(root, mode, 'label1')
    label_B_dir = os.path.join(root, mode, 'label2')


    data_list = os.listdir(img_A_dir)
    file_paths = []

    for it in data_list:
        if it.lower().endswith(('.png', '.tif')):
            img_A_path = os.path.join(img_A_dir, it)
            img_B_path = os.path.join(img_B_dir, it)
            if DATA_SET == "JL1":
                it = it[:-4] + ".png"
                label_A_path = os.path.join(label_A_dir, it)
                label_B_path = os.path.join(label_B_dir, it)
            else:
                label_A_path = os.path.join(label_A_dir, it)
                label_B_path = os.path.join(label_B_dir, it)

            # 检查所有文件是否存在
            if all(os.path.exists(path) for path in [img_A_path, img_B_path, label_A_path, label_B_path]):
                file_paths.append({
                    'img_A': img_A_path,
                    'img_B': img_B_path,
                    'label_A': label_A_path,
                    'label_B': label_B_path,
                    'name': it
                })

    print(f'{len(file_paths)} {mode} images found.')
    return file_paths


class OptimizedData(data.Dataset):
    """优化版本的数据集，使用懒加载"""

    def __init__(self, mode, random_flip=False, cache_size=100):
        self.mode = mode
        self.random_flip = random_flip
        self.cache_size = cache_size

        # 只存储文件路径，不加载数据
        self.file_paths = get_file_list(mode)

        # 可选：使用LRU缓存来缓存最近使用的数据
        self.cache = {}
        self.cache_order = []

    def _load_and_cache_data(self, idx):
        """加载数据并缓存"""
        if idx in self.cache:
            # 更新缓存顺序
            self.cache_order.remove(idx)
            self.cache_order.append(idx)
            return self.cache[idx]

        # 加载数据
        file_info = self.file_paths[idx]

        # 读取图像
        img_A = io.imread(file_info['img_A'])
        img_B = io.imread(file_info['img_B'])

        # 读取标签
        label_A = io.imread(file_info['label_A'])
        label_B = io.imread(file_info['label_B'])

        # 处理标签 这里读取的都是灰度图像，不需要在转换了
        # label_A = Color2Index(label_A)
        # label_B = Color2Index(label_B)

        # 缓存数据
        data_item = {
            'img_A': img_A,
            'img_B': img_B,
            'label_A': label_A,
            'label_B': label_B,
        }

        # LRU缓存管理
        if len(self.cache) >= self.cache_size:
            # 移除最久未使用的数据
            oldest_idx = self.cache_order.pop(0)
            del self.cache[oldest_idx]

        self.cache[idx] = data_item
        self.cache_order.append(idx)

        return data_item

    def get_mask_name(self, idx):
        return self.file_paths[idx]['name']

    def __getitem__(self, idx):
        # 懒加载数据
        data_item = self._load_and_cache_data(idx)

        img_A = normalize_image(data_item['img_A'], 'A')
        img_B = normalize_image(data_item['img_B'], 'B')
        label_A = data_item['label_A']
        label_B = data_item['label_B']

        if self.random_flip:
            img_A, img_B, label_A, label_B = transform.rand_rot90_flip_MCD(
                img_A, img_B, label_A, label_B
            )

        return (F.to_tensor(img_A), F.to_tensor(img_B), torch.from_numpy(label_A), torch.from_numpy(label_B))

    def __len__(self):
        return len(self.file_paths)

    def clear_cache(self):
        """清空缓存以释放内存"""
        self.cache.clear()
        self.cache_order.clear()


class OptimizedDataTest(data.Dataset):
    """测试集优化版本"""

    def __init__(self, mode, random_flip=False):
        self.mode = mode
        self.random_flip = random_flip
        self.file_paths = get_file_list(mode)

    def get_mask_name(self, idx):
        return self.file_paths[idx]['name']

    def __getitem__(self, idx):
        file_info = self.file_paths[idx]

        # 直接加载数据（测试时通常不需要缓存）
        img_A = io.imread(file_info['img_A'])
        img_B = io.imread(file_info['img_B'])
        label_A = io.imread(file_info['label_A'])
        label_B = io.imread(file_info['label_B'])

        # 处理标签
        # label_A = Color2Index(label_A)
        # label_B = Color2Index(label_B)

        img_A = normalize_image(img_A, 'A')
        img_B = normalize_image(img_B, 'B')

        if self.random_flip:
            img_A, img_B, label_A, label_B = transform.rand_rot90_flip_MCD(
                img_A, img_B, label_A, label_B
            )

        return (F.to_tensor(img_A), F.to_tensor(img_B), torch.from_numpy(label_A), torch.from_numpy(label_B),
                self.get_mask_name(idx))

    def __len__(self):
        return len(self.file_paths)


# 为了保持兼容性，保留原来的类名
Data = OptimizedData
Data_test = OptimizedDataTest