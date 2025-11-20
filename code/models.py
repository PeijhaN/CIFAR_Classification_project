# -*- coding: utf-8 -*-
# code/models.py
import torch.nn as nn
import torchvision.models as tvm

try:
    import timm  # 用于 ViT（Transformer-based Model）
    _has_timm = True
except Exception:
    _has_timm = False


class SimpleCNN(nn.Module):
    """基础 CNN（卷积+池化+全连接+Dropout）"""
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 32x32 -> 16x16
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 16x16 -> 8x8
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)  # 8x8 -> 4x4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128*4*4, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def _resnet18_cifar(num_classes: int):
    """ResNet18，修改 stem 适配 CIFAR（cifar_stem=True 的效果）"""
    model = tvm.resnet18(weights=None)
    # CIFAR小图：3x3 stride=1，去掉maxpool
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def _vgg11_cifar(num_classes: int):
    """VGG11（适配 CIFAR-10 / CIFAR-100 小图像）"""
    model = tvm.vgg11(weights=None)
    
    # 去掉最后一个 MaxPool2d（否则 32×32 → 1×1，特征过小）
    model.features = nn.Sequential(*list(model.features.children())[:-1])
    
    # ✅ 去掉默认的 avgpool，否则会多降一次维度
    model.avgpool = nn.Identity()
    
    # 重定义分类器（适配 2×2 特征图）
    model.classifier = nn.Sequential(
    nn.Flatten(),
    nn.Linear(512*2*2, 512),
    nn.ReLU(True),
    nn.Dropout(0.5),
    nn.Linear(512, num_classes)
)

    return model



def _vit_tiny_cifar(num_classes: int):
    """
    ViT Tiny Transformer（适配 CIFAR-10 / CIFAR-100）
    """
    try:
        model = timm.create_model('vit_tiny_patch4_32', pretrained=False, num_classes=num_classes,global_pool='token')
    except:
        # 如果 timm 旧版无该模型，则退而求其次
        model = timm.create_model(
            'vit_tiny_patch16_224',
            pretrained=False,
            num_classes=num_classes,
            img_size=32,
            patch_size=4
        )
    return model



def get_model(name: str, dataset: str):
    """统一的模型工厂：simplecnn / resnet18 / vgg11 / vit"""
    num_classes = 10 if dataset.lower() == "cifar10" else 100
    name = name.lower()

    if name == "simplecnn":
        return SimpleCNN(num_classes)
    elif name == "resnet18":
        return _resnet18_cifar(num_classes)
    elif name == "vgg11":
        return _vgg11_cifar(num_classes)
    elif name == "vit":
        if not _has_timm:
            raise RuntimeError("需要安装 timm 才能使用 ViT：pip install timm")
        return _vit_tiny_cifar(num_classes)
    else:
        raise ValueError(f"Unknown model: {name}")
