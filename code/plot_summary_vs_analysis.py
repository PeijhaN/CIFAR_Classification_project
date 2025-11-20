# ==========================================
# plot_summary_analysis_final_v2.py
# 区分增强类型 (Aug / AdvAug / Basic) + 分数据集散点图
# ==========================================
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ✅ 1. 加载最新 summary CSV
summary_dir = "runs_summary"
files = [f for f in os.listdir(summary_dir) if f.endswith(".csv")]
if not files:
    raise FileNotFoundError("❌ 未找到 summary CSV 文件，请先运行 multi_train_parallel.py")

latest_csv = os.path.join(summary_dir, sorted(files)[-1])
print(f"📊 使用文件: {latest_csv}")

df = pd.read_csv(latest_csv)
df["Model"] = df["Model"].str.capitalize()

# ✅ 自动检测列名
if "Overfit_Gap(%)" in df.columns:
    gap_col = "Overfit_Gap(%)"
elif "Overfit_Gap" in df.columns:
    gap_col = "Overfit_Gap"
else:
    raise ValueError("❌ 未找到 Overfit_Gap 列，请检查 CSV 文件。")

# ✅ 定义配色方案
augment_palette = {
    "Aug": "#1f77b4",       # 蓝色
    "AdvAug": "#2ca02c",    # 绿色
    "Basic": "#ff7f0e"      # 橙色
}

# ✅ 定义形状方案
markers = {
    "Simplecnn": "o",
    "Resnet18": "s",
    "Vgg11": "D",
    "Vit_tiny": "^"
}

# ==============================
# 图 1：过拟合 vs 测试准确率（分数据集）
# ==============================
datasets = ["CIFAR10", "CIFAR100"]
plt.figure(figsize=(12, 5))

for i, ds in enumerate(datasets, 1):
    subset = df[df["Dataset"] == ds]
    plt.subplot(1, 2, i)
    sns.scatterplot(
        data=subset,
        x=gap_col, y="Test_Acc(%)",
        hue="Augment", style="Model",
        s=120, palette=augment_palette, markers=markers
    )
    for _, row in subset.iterrows():
        plt.text(row[gap_col], row["Test_Acc(%)"] + 0.3, row["Model"], fontsize=8)
    plt.title(f"{ds} | Overfit Gap vs Test Accuracy", fontsize=13, fontweight="bold")
    plt.xlabel("Overfit Gap (Val - Final Val)")
    plt.ylabel("Test Accuracy (%)")
    plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(summary_dir, "overfit_vs_testacc.png"), dpi=300)
plt.close()
print("✅ overfit_vs_testacc.png 已生成（含增强类型与模型区分）")

# ==============================
# 图 2：训练时间 vs 测试准确率（分数据集）
# ==============================
plt.figure(figsize=(12, 5))
for i, ds in enumerate(datasets, 1):
    subset = df[df["Dataset"] == ds]
    plt.subplot(1, 2, i)
    sns.scatterplot(
        data=subset,
        x="Total_Time(min)", y="Test_Acc(%)",
        hue="Augment", style="Model",
        s=120, palette=augment_palette, markers=markers
    )
    for _, row in subset.iterrows():
        plt.text(row["Total_Time(min)"], row["Test_Acc(%)"] + 0.3, row["Model"], fontsize=8)
    plt.title(f"{ds} | Training Time vs Test Accuracy", fontsize=13, fontweight="bold")
    plt.xlabel("Training Time (minutes)")
    plt.ylabel("Test Accuracy (%)")
    plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(summary_dir, "time_vs_acc.png"), dpi=300)
plt.close()
print("✅ time_vs_acc.png 已生成（含增强类型与模型区分）")

print("\n🎯 所有改进后的分析图已生成完毕！")


# ==========================================
# plot_model_performance.py | 模型性能、收敛速度与综合表格可视化
# ==========================================
import os
import glob
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.table import Table

sns.set(style="whitegrid", font_scale=1.1)

# ✅ 自动检测 summary 文件
summary_dir = "runs_summary"
csv_files = glob.glob(os.path.join(summary_dir, "summary_parallel_*.csv"))
if not csv_files:
    raise FileNotFoundError("❌ 未找到 summary_parallel_*.csv 文件，请确认路径！")
csv_path = sorted(csv_files)[-1]
print(f"📊 使用文件: {csv_path}")

# ✅ 读取 CSV
df = pd.read_csv(csv_path)

# ==========================================
# 1️⃣ 模型性能对比（Test Accuracy）
# ==========================================
df_perf = df[
    ((df["Dataset"] == "CIFAR10") & (df["Augment"] == "AdvAug")) |
    ((df["Dataset"] == "CIFAR100") & (df["Augment"] == "Aug"))
]

plt.figure(figsize=(8, 6))
sns.barplot(
    data=df_perf,
    x="Model", y="Test_Acc(%)", hue="Dataset",
    palette=["#81C784", "#64B5F6"], edgecolor="black", errorbar=None
)
plt.title("Model Test Acc Comparison(CIFAR10:AdvAug|CIFAR100:Aug)",
          fontsize=12, fontweight="bold")
plt.xlabel("Model")
plt.ylabel("Test Accuracy (%)")
plt.legend(title="Dataset")
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
save_path1 = os.path.join(summary_dir, "model_performance_comparison.png")
plt.savefig(save_path1, dpi=300)
plt.close()
print(f"✅ 已生成: {save_path1}")

# ==========================================
# 2️⃣ 收敛速度对比（Best Epoch）
# ==========================================
plt.figure(figsize=(8, 6))
sns.barplot(
    data=df_perf,
    x="Model", y="Best_Epoch", hue="Dataset",
    palette=["#81C784", "#64B5F6"], edgecolor="black", errorbar=None
)
plt.title("Training Convergence Speed(CIFAR10:AdvAug|CIFAR100:Aug)",
          fontsize=12, fontweight="bold")
plt.xlabel("Model")
plt.ylabel("Best Epoch")
plt.legend(title="Dataset")
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
save_path2 = os.path.join(summary_dir, "convergence_speed.png")
plt.savefig(save_path2, dpi=300)
plt.close()
print(f"✅ 已生成: {save_path2}")

# ==========================================
# 3️⃣ 模型综合性能表格（Accuracy + BestEpoch + Time）
# ==========================================
df_table = df[["Dataset", "Model", "Augment","Test_Acc(%)", "Best_Epoch", "Total_Time(min)"]]
df_table = df_table.sort_values(["Dataset", "Model"]).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(9, len(df_table) * 0.5 ))
ax.axis("off")
ax.axis("tight")

# 创建表格
table = ax.table(
    cellText=df_table.values,
    colLabels=df_table.columns,
    cellLoc="center",
    loc="center"
)
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 2)

# 样式美化
for (row, col), cell in table.get_celld().items():
    if row == 0:
        cell.set_facecolor("#1976D2")
        cell.set_text_props(color="white", weight="bold")
    elif row % 2 == 0:
        cell.set_facecolor("#E3F2FD")
    else:
        cell.set_facecolor("#FFFFFF")

plt.title("Model Performance Summary",
          fontsize=14, fontweight="bold", pad=20)
save_path3 = os.path.join(summary_dir, "model_summary_table.png")
plt.savefig(save_path3, dpi=300, bbox_inches="tight")
plt.close()
print(f"✅ 已生成: {save_path3}")

# ==========================================
# ✅ 总结提示
# ==========================================
print("\n🎯 所有图表已生成：")
print(f"   1️⃣ {save_path1}  (Test Accuracy)")
print(f"   2️⃣ {save_path2}  (Best Epoch)")
print(f"   3️⃣ {save_path3}  (Performance Table)")
print("   → 均基于 (CIFAR10: AdvAug | CIFAR100: Aug)")
