"""
Models for Wafer Map Classification
包含基础 CNN、ResNet18、ConvNeXt-Tiny、DeiT-S 和可选的 Focal Loss
"""

from typing import Any, Tuple, Union, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


Size2 = Tuple[int, int]
Padding2 = Union[Size2, str]


class SimpleWaferCNN(nn.Module):
    """
    简单的卷积神经网络用于晶圆缺陷分类
    
    Args:
        in_channels: 输入通道数，默认 1（灰度图）
        num_classes: 输出类别数
        dropout_rate: Dropout 比例，默认 0.5
    """
    
    def __init__(self, in_channels=1, num_classes=8, dropout_rate=0.5):
        super(SimpleWaferCNN, self).__init__()
        
        # 卷积层 1: in_channels -> 32
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)  # 52x52 -> 26x26
        
        # 卷积层 2: 32 -> 64
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)  # 26x26 -> 13x13
        
        # 卷积层 3: 64 -> 128
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)  # 13x13 -> 6x6
        
        # 卷积层 4: 128 -> 256
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        
        # 自适应平均池化，输出固定大小
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # 全连接层
        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, num_classes)
    
    def forward(self, x):
        # Conv Block 1
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        
        # Conv Block 2
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        
        # Conv Block 3
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        
        # Conv Block 4
        x = F.relu(self.bn4(self.conv4(x)))
        
        # Adaptive Pooling
        x = self.adaptive_pool(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Fully Connected Layers
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)  # 返回 logits
        
        return x


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance
    论文: https://arxiv.org/abs/1708.02002
    
    Args:
        alpha: 类别权重，可以是 float 或 Tensor
        gamma: 聚焦参数，默认 2.0
        reduction: 'mean' 或 'sum'
    """
    
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: (N, C) logits
            targets: (N,) class indices for single-label
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class FocalLossMultiLabel(nn.Module):
    """
    Focal Loss for Multi-Label Classification
    
    Args:
        alpha: 类别权重
        gamma: 聚焦参数，默认 2.0
        reduction: 'mean' 或 'sum'
    """
    
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLossMultiLabel, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: (N, C) logits
            targets: (N, C) binary labels
        """
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * bce_loss
        
        if self.alpha is not None:
            focal_loss = self.alpha * focal_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def count_parameters(model):
    """统计模型参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class ResNet18Wafer(nn.Module):
    """
    ResNet18 for Wafer Map Classification
    使用 timm 库的预训练 ResNet18，适配单通道输入和多标签输出
    """
    
    def __init__(self, in_channels=1, num_classes=8, pretrained=True):
        super(ResNet18Wafer, self).__init__()
        
        # 加载 ResNet18
        self.model = timm.create_model('resnet18', pretrained=pretrained, num_classes=num_classes)
        
        # 修改第一层卷积以适配单通道输入
        if in_channels != 3:
            original_conv = cast(nn.Conv2d, getattr(self.model, 'conv1'))
            kernel_size = cast(Size2, original_conv.kernel_size)
            stride = cast(Size2, original_conv.stride)
            padding = cast(Padding2, original_conv.padding)
            new_conv = nn.Conv2d(
                in_channels, 
                original_conv.out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False
            )
            setattr(self.model, 'conv1', new_conv)
            # 如果使用预训练权重，对单通道进行权重平均
            if pretrained:
                with torch.no_grad():
                    new_conv.weight[:, :, :, :] = original_conv.weight.mean(dim=1, keepdim=True)
    
    def forward(self, x):
        return self.model(x)


class ConvNeXtTinyWafer(nn.Module):
    """
    ConvNeXt-Tiny for Wafer Map Classification
    使用 timm 库的预训练 ConvNeXt-Tiny
    """
    
    def __init__(self, in_channels=1, num_classes=8, pretrained=True):
        super(ConvNeXtTinyWafer, self).__init__()
        
        # 加载 ConvNeXt-Tiny
        self.model = timm.create_model('convnext_tiny', pretrained=pretrained, num_classes=num_classes)
        
        # 修改第一层以适配单通道输入
        if in_channels != 3:
            stem = cast(nn.Sequential, getattr(self.model, 'stem'))
            original_conv = cast(nn.Conv2d, stem[0])  # ConvNeXt 的第一层在 stem 中
            kernel_size = cast(Size2, original_conv.kernel_size)
            stride = cast(Size2, original_conv.stride)
            padding = cast(Padding2, original_conv.padding)
            new_conv = nn.Conv2d(
                in_channels,
                original_conv.out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=original_conv.bias is not None
            )
            stem[0] = new_conv
            # 如果使用预训练权重，对单通道进行权重平均
            if pretrained:
                with torch.no_grad():
                    new_conv.weight[:, :, :, :] = original_conv.weight.mean(dim=1, keepdim=True)
    
    def forward(self, x):
        return self.model(x)


class DeiTSmallWafer(nn.Module):
    """
    DeiT-Small (Data-efficient Image Transformer) for Wafer Map Classification
    使用 timm 库的预训练 DeiT-Small
    """
    
    def __init__(self, in_channels=1, num_classes=8, pretrained=True, img_size=52):
        super(DeiTSmallWafer, self).__init__()
        
        # 加载 DeiT-Small
        # 注意：DeiT 对图像尺寸有要求，默认 224，这里使用 52
        self.model = timm.create_model(
            'deit_small_patch16_224', 
            pretrained=pretrained, 
            num_classes=num_classes,
            img_size=img_size  # 适配 52x52 输入
        )
        
        # 修改 patch embedding 以适配单通道输入
        if in_channels != 3:
            patch_embed = cast(Any, getattr(self.model, 'patch_embed'))
            original_proj = cast(nn.Conv2d, patch_embed.proj)
            kernel_size = cast(Size2, original_proj.kernel_size)
            stride = cast(Size2, original_proj.stride)
            padding = cast(Padding2, original_proj.padding)
            new_proj = nn.Conv2d(
                in_channels,
                original_proj.out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=original_proj.bias is not None
            )
            patch_embed.proj = new_proj
            # 如果使用预训练权重，对单通道进行权重平均
            if pretrained:
                with torch.no_grad():
                    new_proj.weight[:, :, :, :] = original_proj.weight.mean(dim=1, keepdim=True)
    
    def forward(self, x):
        return self.model(x)


def create_model(model_name, in_channels=1, num_classes=8, pretrained=True, img_size=52, **kwargs):
    """
    模型工厂函数
    
    Args:
        model_name: 模型名称，可选 'simple_cnn', 'resnet18', 'convnext_tiny', 'deit_s'
        in_channels: 输入通道数
        num_classes: 输出类别数
        pretrained: 是否使用预训练权重（仅对 ResNet/ConvNeXt/DeiT 有效）
        img_size: 图像尺寸（主要用于 DeiT）
        **kwargs: 其他参数（如 dropout_rate）
    
    Returns:
        PyTorch 模型
    """
    model_name = model_name.lower()
    
    if model_name == 'simple_cnn':
        dropout_rate = kwargs.get('dropout_rate', 0.5)
        return SimpleWaferCNN(in_channels=in_channels, num_classes=num_classes, dropout_rate=dropout_rate)
    
    elif model_name == 'resnet18':
        return ResNet18Wafer(in_channels=in_channels, num_classes=num_classes, pretrained=pretrained)
    
    elif model_name == 'convnext_tiny':
        return ConvNeXtTinyWafer(in_channels=in_channels, num_classes=num_classes, pretrained=pretrained)
    
    elif model_name == 'deit_s' or model_name == 'deit_small':
        return DeiTSmallWafer(in_channels=in_channels, num_classes=num_classes, pretrained=pretrained, img_size=img_size)
    
    else:
        raise ValueError(f"Unknown model name: {model_name}. Choose from: 'simple_cnn', 'resnet18', 'convnext_tiny', 'deit_s'")


def test_model():
    """测试所有模型的前向传播"""
    models_to_test = ['simple_cnn', 'resnet18', 'convnext_tiny', 'deit_s']
    
    for model_name in models_to_test:
        print(f"\n{'='*60}")
        print(f"Testing {model_name.upper()}")
        print(f"{'='*60}")
        
        try:
            model = create_model(model_name, in_channels=1, num_classes=8, pretrained=False)
            print(f"✓ Model created with {count_parameters(model):,} trainable parameters")
            
            # 测试输入
            x = torch.randn(4, 1, 52, 52)
            y = model(x)
            print(f"✓ Input shape: {x.shape}")
            print(f"✓ Output shape: {y.shape}")
        except Exception as e:
            print(f"✗ Error: {e}")


if __name__ == "__main__":
    test_model()
