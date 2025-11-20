# ==========================================
# dataset.py  |  CIFAR-10 & CIFAR-100 预处理与增强（修正版）
# ==========================================
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def get_dataset(name="cifar10", batch_size=128, augment=False):
    """
    加载 CIFAR-10 或 CIFAR-100 数据集，并进行标准化与数据增强。
    参数:
        name: 数据集名称 ("cifar10" 或 "cifar100")
        batch_size: 批大小
        augment: 是否启用增强 (命令行 --augment 控制)
    返回:
        train_loader, val_loader, test_loader
    """

    # ======================
    # 通用标准化参数
    # ======================
    normalize = transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2470, 0.2435, 0.2616]
    )

    # ======================
    # (1) 基础增强方案（旋转、平移、缩放）
    # ======================
    transform_train_basic = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        normalize
    ])

    # ======================
    # (2) CIFAR-10 高级增强方案（加分项）
    # ======================
    transform_train_advanced = transforms.Compose([
        transforms.RandomResizedCrop(32, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        transforms.RandomRotation(15),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        normalize,
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.15))
    ])

    # ======================
    # (3) 测试 / 验证集
    # ======================
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        normalize
    ])

    # ======================
    # (4) 选择数据集类型
    # ======================
    name = name.lower()
    if name == "cifar10":
        dataset_class = datasets.CIFAR10
        transform_train = transform_train_advanced if augment else transform_train_basic
    elif name == "cifar100":
        dataset_class = datasets.CIFAR100
        transform_train = transform_train_basic if augment else transform_test
    else:
        raise ValueError("❌ Unsupported dataset. Use 'cifar10' or 'cifar100'.")

    # ======================
    # (5) 下载与划分数据集
    # ======================
    train_full = dataset_class(root="/workspace/CIFAR_project/data", train=True, download=False, transform=transform_train)
    test_set = dataset_class(root="/workspace/CIFAR_project/data", train=False, download=False, transform=transform_test)

    # 划分训练集与验证集（9:1）
    train_size = int(0.9 * len(train_full))
    val_size = len(train_full) - train_size
    train_set, val_set = random_split(train_full, [train_size, val_size])

    # ======================
    # (6) DataLoader
    # ======================
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=2)

    print(f"📦 Loaded {name.upper()} dataset → Train: {train_size}, Val: {val_size}, Test: {len(test_set)}")
    if augment:
        print(f"✨ Data Augmentation Enabled ({'Advanced' if name=='cifar10' else 'Basic'})")

    return train_loader, val_loader, test_loader
