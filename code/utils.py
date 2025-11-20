# ==========================================
# utils.py | 模型训练、验证与可视化函数（无 tqdm 版）
# ==========================================
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


# ✅ 单轮训练
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        # 清空梯度
        optimizer.zero_grad()

        # 前向传播
        outputs = model(x)
        loss = criterion(outputs, y)

        # 反向传播 + 更新参数
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)

    return total_loss / len(loader.dataset)


# ✅ 验证 / 测试
def evaluate(model, loader, criterion, device, is_test=False):
    model.eval()
    total_loss = 0.0
    correct, total = 0, 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            loss = criterion(outputs, y)
            total_loss += loss.item() * x.size(0)

            _, predicted = outputs.max(1)
            correct += predicted.eq(y).sum().item()
            total += y.size(0)

    acc = 100. * correct / total
    if is_test:
        print(f"\n🎯 Test Results → Loss: {total_loss / len(loader.dataset):.4f}, Accuracy: {acc:.2f}%")

    return total_loss / len(loader.dataset), acc


# ✅ 绘制训练曲线
def plot_curves(train_losses, val_losses, val_accuracies):
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(10, 4))

    # 左图：Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, label="Train Loss", linewidth=2)
    plt.plot(epochs, val_losses, label="Val Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training & Validation Loss")
    plt.legend()
    plt.grid(True)

    # 右图：Val Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, val_accuracies, label="Val Accuracy", color="orange", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Validation Accuracy")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()
