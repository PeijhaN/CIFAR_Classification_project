# ==========================================
# plot_val_accuracy_compare_smooth.py
# 从多个 train_log.csv 中提取并平滑 Val Accuracy 曲线（CIFAR10 / CIFAR100）
# ==========================================
import os
import pandas as pd
import matplotlib.pyplot as plt

log_root = "runs"

# ✅ 自动扫描所有含 train_log.csv 的实验目录
exp_dirs = [
    os.path.join(log_root, d)
    for d in os.listdir(log_root)
    if os.path.isdir(os.path.join(log_root, d))
    and os.path.exists(os.path.join(log_root, d, "train_log.csv"))
]

# ✅ 只筛选 CIFAR10-advaug 与 CIFAR100-aug
target_dirs = []
for exp in exp_dirs:
    name = os.path.basename(exp).lower()
    if ("cifar10" in name and "advaug" in name) or ("cifar100" in name and "aug" in name):
        target_dirs.append(exp)

print(f"共找到 {len(target_dirs)} 个目标实验。")

# ✅ 按数据集分组
cifar10_logs = [d for d in target_dirs if "cifar10_" in os.path.basename(d).lower()]
cifar100_logs = [d for d in target_dirs if "cifar100_" in os.path.basename(d).lower()]

# ✅ 定义平滑函数（滑动平均）
def smooth_curve(values, window_size=2):
    if len(values) < window_size:
        return values
    return values.rolling(window=window_size, center=True, min_periods=1).mean()

def plot_compare(group_dirs, dataset_name):
    plt.figure(figsize=(8, 6))
    print(f"\n📊 绘制 {dataset_name} 对比图...")
    if dataset_name == "CIFAR10":
        augtag = "AdvAug"
    else:
        augtag = "Aug"
    
    for exp in group_dirs:
        exp_name = os.path.basename(exp)
        model = exp_name.split("_")[1].capitalize()
        csv_path = os.path.join(exp, "train_log.csv")
        df = pd.read_csv(csv_path)

        smoothed_acc = smooth_curve(df["val_acc"], window_size=7)
        plt.plot(df["epoch"], smoothed_acc, label=model, linewidth=2)

    plt.title(f"{dataset_name.upper()} | {augtag}| Validation Accuracy Comparison", fontsize=14, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy (%)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()

    save_path = os.path.join("runs_summary", f"{dataset_name}_val_accuracy_compare_smooth.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"✅ 已保存平滑图像: {save_path}")

# ✅ 生成 CIFAR10 / CIFAR100 对比图
if cifar10_logs:
    plot_compare(cifar10_logs, "CIFAR10")
if cifar100_logs:
    plot_compare(cifar100_logs, "CIFAR100")

print("\n🎯 平滑后的所有对比图生成完毕！")
