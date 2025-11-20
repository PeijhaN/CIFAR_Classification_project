# ==========================================
# train.py | CIFAR-10 / CIFAR-100 训练主脚本
# ==========================================
import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from dataset import get_dataset
from models import get_model
from utils import train_one_epoch, evaluate, plot_curves
from datetime import datetime
import argparse
import time

def main(args):
    # ✅ 1. 安全创建日志目录
    log_root = os.path.abspath("runs")
    if os.path.exists(log_root) and not os.path.isdir(log_root):
        os.remove(log_root)
    os.makedirs(log_root, exist_ok=True)

    # ✅ 2. 读取配置文件并更新命令行参数
    with open("code/config.json", "r") as f:
        cfg = json.load(f)
    cfg.update({k: v for k, v in vars(args).items() if v is not None})

    # ✅ 3. 根据数据集与增强方式设置命名
    dataset = cfg["dataset"].lower()
    model = cfg["model"].lower()
    augment = cfg.get("augment", False)

    # 🔧 modified for advaug naming
    if dataset == "cifar10":
        tag = "advaug" if augment else "aug"
    else:
        tag = "aug"

    # ✅ 4. 生成日志子目录（带时间戳）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logdir = os.path.join(log_root, f"{dataset}_{model}_{tag}_{timestamp}")
    os.makedirs(logdir, exist_ok=True)
    print(f"📁 TensorBoard 日志目录: {logdir}")

    writer = SummaryWriter(log_dir=logdir)

    # ✅ 5. 自动检测 GPU / CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Using device: {device}")

    # ✅ 6. 加载数据集
    train_loader, val_loader, test_loader = get_dataset(
        cfg["dataset"], cfg["batch_size"], cfg["augment"]
    )

    # ✅ 7. 初始化模型
    model = get_model(cfg["model"], cfg["dataset"]).to(device)

    # ✅ 8. 定义损失函数与优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"])
  
    # ✅  准备 CSV 日志文件
    log_csv = os.path.join(logdir, "train_log.csv")
    with open(log_csv, "w") as f:
        f.write("epoch,train_loss,val_loss,val_acc,time_sec\n")

    # ✅ 9. 训练循环
    best_acc = 0.0
    best_epoch = 0
    train_losses, val_losses, val_accuracies = [], [], []

    # 🆕 Early stopping 设置
    early_stop_patience = 10   # 容忍连续 10 个 epoch 无提升
    no_improve_count = 0       # 未提升计数器

    for epoch in range(cfg["epochs"]):
        start_time = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        epoch_time = time.time() - start_time

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)

        # 写入 TensorBoard
        writer.add_scalar("Loss/Train", train_loss, epoch)
        writer.add_scalar("Loss/Val", val_loss, epoch)
        writer.add_scalar("Accuracy/Val", val_acc, epoch)
        writer.add_scalar("Time/Epoch(sec)", epoch_time, epoch)

        # 写入 CSV
        with open(log_csv, "a") as f:
            f.write(f"{epoch+1},{train_loss:.4f},{val_loss:.4f},{val_acc:.2f},{epoch_time:.2f}\n")

        # print(f"📊 Epoch [{epoch+1}/{cfg['epochs']}]: "
        #       f"Train Loss={train_loss:.4f} | Val Loss={val_loss:.4f} | "
        #       f"Val Acc={val_acc:.2f}% | Time={epoch_time:.2f}s")

      

        # ✅ 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            no_improve_count = 0  #  重置早停计数器
            best_epoch = epoch + 1
            model_path = os.path.join(logdir, f"best_model_{cfg['model']}.pth")
            torch.save(model.state_dict(), model_path)
            #print(f"💾 Saved best model ({best_acc:.2f}% at Epoch {best_epoch}) → {model_path}.")
        else:
            no_improve_count += 1  # 累计未提升轮数
        # 判断早停条件
        if no_improve_count >= early_stop_patience:
            print(f"🛑 Early stopping triggered at epoch {epoch+1} "
                  f"(no improvement for {early_stop_patience} epochs)")
            break

    # ✅ 10. 绘制训练曲线
    plot_curves(train_losses, val_losses, val_accuracies)

    # ✅ 11. 最终测试
    test_loss, test_acc = evaluate(model, test_loader, criterion, device, is_test=True)
    test_result = {
    "Test_Loss": round(test_loss, 4),
    "Test_Acc(%)": round(test_acc, 2),
    "Early_Stop_Triggered": no_improve_count >= early_stop_patience,
    "Stopped_Epoch": epoch + 1,
    "Patience": early_stop_patience,
    "No_Improve_Count": no_improve_count

}
    test_path = os.path.join(logdir, "test_result.json")
    with open(test_path, "w") as f:
        json.dump(test_result, f, indent=4)

    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str)
    parser.add_argument("--model", type=str)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--learning_rate", type=float)
    parser.add_argument("--augment", action="store_true")
    args = parser.parse_args()
    main(args)
