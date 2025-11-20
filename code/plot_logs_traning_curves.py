# ==========================================
# plot_from_logs_marked.py | 从 train_log.csv 重绘训练曲线（含 Best / EarlyStop 标注）
# ==========================================
import os
import json
import pandas as pd
import matplotlib.pyplot as plt

log_root = "runs"

exp_dirs = [
    os.path.join(log_root, d)
    for d in os.listdir(log_root)
    if os.path.isdir(os.path.join(log_root, d)) and os.path.exists(os.path.join(log_root, d, "train_log.csv"))
]

print(f"共检测到 {len(exp_dirs)} 个实验日志。")

for exp in exp_dirs:
    csv_path = os.path.join(exp, "train_log.csv")
    df = pd.read_csv(csv_path)
    exp_name = os.path.basename(exp)
    print(f"📈 正在绘制: {exp_name}")

    # 提取简洁标题
    parts = exp_name.split("_")
    if len(parts) >= 3:
        dataset = parts[0].upper()
        model = parts[1].capitalize()
        augment = "AdvAug" if "advaug" in parts[2].lower() else "Aug"
        short_title = f"{dataset} | {model} | {augment}"
    else:
        short_title = exp_name

    epochs = df["epoch"]
    train_losses = df["train_loss"]
    val_losses = df["val_loss"]
    val_accuracies = df["val_acc"]

    # ✅ 计算最佳点
    best_idx = df["val_acc"].idxmax()
    best_epoch = df["epoch"].iloc[best_idx]
    best_acc = df["val_acc"].iloc[best_idx]

    # ✅ 检查早停信息
    test_json = os.path.join(exp, "test_result.json")
    stop_epoch = None
    if os.path.exists(test_json):
        with open(test_json, "r") as f:
            info = json.load(f)
        if info.get("Early_Stop_Triggered", False):
            stop_epoch = info.get("Stopped_Epoch", None)

    # ✅ 绘图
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
    plt.scatter(best_epoch, best_acc, color="red", s=50, zorder=5, label=f"Best_Epoch({best_epoch})")
    plt.text(best_epoch, best_acc -4, f"{best_acc:.2f}%", color="red", fontsize=10)

    if stop_epoch is not None:
        plt.axvline(stop_epoch, color="gray", linestyle="--", alpha=0.6)
        plt.text(stop_epoch, min(val_accuracies)+2, f"Early_Stop_Epoch {stop_epoch}", rotation=0, color="gray", fontsize=10, va='bottom')

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Validation Accuracy")
    plt.legend()
    plt.grid(True)

    # ✅ 整体标题（包含关键信息）
    plt.suptitle(short_title,fontsize=13, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.93])

    save_path = os.path.join(exp, "training_curves_marked.png")
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"✅ 已保存标注图: {save_path}")

print("\n🎯 所有曲线已带标注生成完毕！")
